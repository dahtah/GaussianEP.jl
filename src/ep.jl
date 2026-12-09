# General EP approximation for an EPModel.
# Natural parameters: Q = Q0 + Σ_i A_i' Qi A_i,  r = r0 + Σ_i A_i' ri,
# with Qi a d×d site precision and ri a d-vector. The Gaussian state
# (Q, r, Σ = Q⁻¹, μ = Σr, logdet Q) lives in an AbstractEPState backend
# (src/state.jl): DenseState keeps a full Q and maintains Σ, μ, logdetQ by
# rank-d Woodbury updates — no per-cycle re-inversion, online log_ml.
#
# Site offsets: site i is f_i(η_i) with η_i = A_i x + offset_i. Its natural
# parameters (Qi, ri) are stored in ξ_i = A_i x space, so the state updates
# (apply_site!, Woodbury, rebuild-from-sites) are unchanged; the offset
# enters only where the likelihood is evaluated — the tilted moments are
# computed at the cavity mean shifted by the offset, m + offset, with the
# same cavity variance (analytic shift), and μt is shifted back by -offset.

# Preallocated workspace threaded through `fit!` and the fused rank-1 hot
# path: the per-site `Sa = Σa` matvec result and the Δμ convergence buffer
# are reused across sites and cycles, so the sequential hot path allocates
# ~nothing per site (perf_alloc.md §3).
# Reusable buffers for one mini-batch (size B) of rank-1 sites: the per-cycle
# proposal vector `ups`, the stacked site matrix A (p×B), δq/δr, and the
# temporaries of the fused rank-B apply (apply_sites!). `fit!` resizes once
# per (p, B) change instead of allocating per batch/cycle (perf_profile.md §3).
mutable struct BatchWS{T}
    ups :: Vector{NamedTuple{(:dQ, :dr, :lz), Tuple{Matrix{T}, Vector{T}, T}}}
    hups :: Vector{NamedTuple{(:δq, :δr, :lz, :δs, :sa2), Tuple{T,T,T,T,T}}}   # hot-path proposals
    Sas :: Vector{Vector{T}}    # per-thread Σa buffers for the threaded hot compute
    A :: Matrix{T}
    δq :: Vector{T}
    δr :: Vector{T}
    SA :: Matrix{T}
    AJ :: Matrix{T}
    SAJ :: Matrix{T}
    AJ2 :: Matrix{T}
    Σt :: Matrix{T}
    SAA :: Matrix{T}
    SAAJ :: Matrix{T}
    M :: Matrix{T}
    Minv :: Matrix{T}
    t :: Vector{T}
    u :: Vector{T}
    tmp :: Vector{T}
    μv :: Vector{T}
    Ib :: Matrix{T}    # b×b identity RHS buffer for ldiv!(Minv, C, Ib)
end

function BatchWS{T}() where T
    z = zeros(T, 0, 0)
    return BatchWS{T}(NamedTuple{(:dQ, :dr, :lz), Tuple{Matrix{T}, Vector{T}, T}}[],
        NamedTuple{(:δq, :δr, :lz, :δs, :sa2), Tuple{T,T,T,T,T}}[], Vector{Vector{T}}(),
        z, T[], T[], z, z, z, z, z, z, z, z, z, T[], T[], T[], T[], z)
end

# grow buffers to (p, B) if needed; returns the buffers
function _fit_batchws!(w::BatchWS{T}, p::Int, B::Int) where T
    length(w.ups) < B && resize!(w.ups, B)
    length(w.hups) < B && resize!(w.hups, B)
    # NB: maxthreadid(), not nthreads() — the :dynamic @threads scheduler can
    # run tasks on interactive-pool threads, so threadid() can exceed
    # nthreads(:default) (BoundsError at batch ≥ thread threshold otherwise)
    nth = Threads.maxthreadid()
    if length(w.Sas) < nth
        resize!(w.Sas, nth)
        # NB: one FRESH buffer per slot — `fill!(w.Sas, T[])` would put THE
        # SAME vector in every slot, so all threads would share one Σa
        # buffer: a data race in the threaded batch compute (racy Σa →
        # spurious degenerate-cavity markers → per-batch sync!+serial retry)
        # that also collapses the threaded compute to ~3× the serial cost
        # (cache-line ping-pong). Verified on the n=4000, p=500 GLM: batch=128
        # 0.81× → 5.8× vs sequential, alloc 2.9 GB → 144 MB per fit.
        for k in eachindex(w.Sas)
            w.Sas[k] = T[]
        end
    end
    for k in eachindex(w.Sas)
        length(w.Sas[k]) < p && resize!(w.Sas[k], p)
    end
    for f in (:A, :SA, :AJ, :SAJ, :AJ2)
        m = getfield(w, f)
        (size(m, 1) == p && size(m, 2) >= B) || setfield!(w, f, zeros(T, p, B))
    end
    m = w.Σt
    (size(m, 1) >= B && size(m, 2) == p) || setfield!(w, :Σt, zeros(T, B, p))
    for f in (:SAA, :SAAJ, :M, :Minv)
        m = getfield(w, f)
        size(m, 1) >= B || setfield!(w, f, zeros(T, B, B))
    end
    size(w.Ib, 1) >= B || setfield!(w, :Ib, Matrix{T}(I, B, B))
    length(w.δq) < B && resize!(w.δq, B)
    length(w.δr) < B && resize!(w.δr, B)
    length(w.t) < B && resize!(w.t, B)
    length(w.u) < B && resize!(w.u, B)
    length(w.tmp) < B && resize!(w.tmp, B)
    length(w.μv) < p && resize!(w.μv, p)
    return w
end

mutable struct EPWorkspace{T}
    Sa :: Vector{T}    # buffer for Sa = Σa (one matvec per site, shared cavity/apply)
    dμ :: Vector{T}    # buffer for Δμ in the convergence check
    marg_m :: Vector{T}   # cached per-site marginals m_i = a_i'μ (refresh mode)
    marg_s :: Vector{T}   # cached per-site marginal variances s_i = a_i'Σa_i
    marg_ess :: Vector{T} # per-site ESS of the reweighted quadrature (drift detector)
    sd :: Vector{T}       # posterior std devs sqrt(diag Σ), for crit=:rel (refreshed at syncs)
    cache_on :: Bool      # true while the marginal cache is in use
    drift0 :: T           # post-sync roundoff floor of the ΣQ = I probe (adaptive resync)
    ups :: Vector{NamedTuple{(:δq, :δr, :lz, :δs, :sa2), Tuple{T,T,T,T,T}}}  # per-site proposals (threaded cache sweep)
    bws :: BatchWS{T}     # reusable buffers for the mini-batch sweep (ups, A, δq, δr, apply_sites! temps)
    # --- per-cycle state-health guard (DECONV_EP.md §7) ----------------------
    # Per-site companion rules for the robust=:adaptive SHAPE-mismatch
    # cross-check (DECONV_EP.md §8), aligned with the per-site rules of the fit:
    # `qrcs` for rank-1 sites (k÷2 nodes per dimension), `qrds` for rank ≥ 2
    # (k-1 nodes per dimension). Built ONCE PER FIT by `_prep_shape_rule!` (they
    # only depend on the resolved rules and the robust mode), so the per-site
    # check costs no rule construction and is safe to read from the threaded
    # batch compute. Both EMPTY when the mode is off — that is the "no shape
    # check" signal; an individual entry is `nothing` when that site has no
    # cheap companion (sparse grid). The small `Union{Nothing,QuadRule}` lives
    # only here and in the local `_qrc_at` / `_qrd_at` reads (union-split).
    qrcs :: Vector{Union{Nothing,QuadRule}}
    qrds :: Vector{Union{Nothing,QuadRule}}
    # Cycle-start snapshot of the site parameters, for the rollback of a
    # REJECTED cycle (`_snapshot_sites!` / `_restore_sites!`): O(Σ d²) = O(p)
    # for rank-1 sites per cycle, allocated once and reused.
    snapQi :: Vector{Matrix{T}}
    snapRi :: Vector{Vector{T}}
    snaplogz :: Vector{T}
    snaplogZi :: Vector{T}
end

"""
    EPApprox(M::EPModel; qr=QuadRule(20), stein=false, power=1.0, moments=:quadrature, init=:parallel)

EP approximation of an `EPModel`: natural parameters `Q = Q0 + Σᵢ Aᵢ'QᵢAᵢ`,
`r = r0 + Σᵢ Aᵢ'rᵢ` with per-site precisions `Qi`, plus the Gaussian state
`Σ = Q⁻¹`, `μ = Σr` held in `G.state` (an `AbstractEPState`, `DenseState` for
a full `Q`, `SparseState` for a sparse `Q0`). Constructed empty; run `fit!`
(or `ep`) to converge. The `backend` keyword selects the state backend
(`:auto` default; `:sparse` requires a sparse or `Diagonal` `Q0` — a dense
`Q0` with `backend=:sparse` throws an `ArgumentError`, use `:auto`/`:dense`).
`qr` is the quadrature rule used by the site-initialisation pass and by every
later `fit!` that does not override it: a single `QuadRule` (all sites) or a
`Dict{Int,QuadRule}` keyed by site RANK (`size(A, 1)`), with the reserved key
`0` as the fallback rule for ranks absent from the map — see [`ep`](@ref).
`power` is the fractional-EP exponent used by that same init pass: a scalar
(all sites) or a per-site `AbstractVector{<:Real}` of length `nsites` (see
[`ep`](@ref)).
`moments=:quadratic` selects the quadratic site moments
(`cavity_quadratic_moments`, src/moments.jl: 2nd-order Taylor expansion of the
log-tilted density at the cavity mean) for the site initialisation (any rank)
instead of the quadrature moments.
`init` selects the SITE-INITIALISATION heuristic run once at construction
(see [`ep`](@ref) for the semantics; `init=:parallel` — the default — is the
legacy behaviour: one parallel EP step per site at the fixed unit cavity
`N(0, I)`, bit-identical to previous versions):

- `init=:parallel` — default: per site, the exact tilted moments at the unit
  cavity (quadrature, or quadratic when `moments=:quadratic`) projected onto
  the PSD cone;
- `init=:zero` — `Qi = ri = 0` for every site: start from the bare base
  measure `N(μ0, Σ0)` and let the first EP cycles build the sites up;
- `init=:quadratic` — per site, at the unit cavity, `Qi`/`ri` from the local
  gradient/Hessian of the site log-likelihood at the cavity mean
  (`cavity_quadratic_moments` applied once at init, any rank): a quasi-Newton
  starting point, independent of the `moments` mode used in the EP loop.
  Sites whose log-likelihood is not twice differentiable at the cavity mean
  (kinks, holes) fall back to a no-op (`Qi = ri = 0`) for that site.

The fields `logz` (per-site EP evidence terms, entering [`log_ml`](@ref)) and
`logZi` (per-site LOO log normalizers `log Z_i`, entering [`loo_logp`](@ref) —
src/loo.jl) are refreshed on every site update during `fit!`.

`site_ess` / `site_degenerate` / `ndegenerate` / `ndegenerate_total` are the
per-site quadrature-quality diagnostics (DECONV_EP.md §5, §6): the ESS of the
nodes that produced each site's last tilted moments (`NaN` when the moments are
not from nodes), whether that update was a degenerate no-op that silently
dropped the factor, and how many such no-ops the last sweep / the whole last
`fit!` produced. See [`min_ess`](@ref); a model with `ndegenerate > 0` has no
trustworthy `log_ml`.
"""
mutable struct EPApprox{T,M<:EPModel,S<:AbstractEPState}
    model :: M
    state :: S   # concrete state type as a parameter: every G.state read in
                 # generic code (cavity/apply_site!/accessors) then infers
                 # concretely instead of dispatching on AbstractEPState
    Qi :: Vector{Matrix{T}}
    ri :: Vector{Vector{T}}
    # (logz, logZi below: per-site evidence terms and LOO log normalizers)
    logz :: Vector{T}
    # Per-site LOO log normalizers log Z_i = log ∫ f_i(A_i x + off_i) q_{-i}(x) dx
    # (the tilted log-normalizer `lzt` against the FULL power=1 cavity), stored
    # by the sweep paths on every site update alongside logz — see src/loo.jl
    # (loo_logp / loo_pred / loo_loss). Refreshed each sweep; at the fixed point
    # they are the fixed-point cavities' log Z_i.
    logZi :: Vector{T}
    # --- per-site quadrature-quality diagnostics (DECONV_EP.md §5, §6) --------
    # ESS of the fixed-node rule (Gauss–Hermite for rank 1, tensor / Smolyak for
    # rank ≥ 2) that produced the site's LAST tilted moments, i.e. the effective
    # sample size of the nodes that actually carry the integral. `NaN` when the
    # moments did not come from nodes (analytic moment rule, moments=:quadratic,
    # a site that is never updated). When an adaptive fallback replaced the node
    # moments the ESS of the rule it replaced is kept — it says WHY the ladder
    # fired, which is exactly the per-site quadrature-quality signal.
    # Refreshed on every site update, so it describes the current fixed point;
    # [`min_ess`](@ref) summarizes it.
    site_ess :: Vector{T}
    # Per-site flag: the site's LAST update was a DEGENERATE no-op — the tilted
    # integrand was ≈ 0 on every node, or a single node carried all the weight
    # (`_quad_noop`, src/moments.jl), so the update was `dQ = dr = 0` and the
    # factor was silently ignored. Persistently true => that factor is missing
    # from `logz`, so `log_ml(G)` is NOT a valid evidence (see `log_ml`).
    site_degenerate :: Vector{Bool}
    # Degenerate (no-op) site updates in the LAST sweep of the last `fit!`
    # (== count(G.site_degenerate)) ...
    ndegenerate :: Int
    # ...and summed over ALL sweeps of that `fit!` (0 ⇒ the fit never saw one).
    ndegenerate_total :: Int
    logZ0 :: T    # log partition of the base measure, cached at construction
    lastδ :: T    # final convergence residual of the last fit! call
    status :: Symbol  # :unfit | :converged | :maxcycles | :spurious | :diverged — set by fit!
    ws :: EPWorkspace{T}   # preallocated buffers for the fit! hot path (perf_alloc.md)
    # Cycle rejections by the state-health guard in the LAST fit! (DECONV_EP.md
    # §7): number of sweeps thrown away because the state exploded / lost PD,
    # each rolled back to the cycle-start site parameters and retried with
    # stronger damping. 0 ⇒ the guard never fired (healthy fit, unchanged
    # trajectory). > 0 with a converged status ⇒ the guard rescued the fit.
    nreject :: Int
end

# compat: G.Q, G.Σ, G.μ, G.r forward to the state (read-only use)
function Base.getproperty(G::EPApprox, s::Symbol)
    if s === :Q || s === :Σ || s === :μ || s === :r
        return getproperty(getfield(G, :state), s)
    end
    return getfield(G, s)
end

Statistics.mean(G::EPApprox) = mean(G.state)

"""
    cov(G::EPApprox)

Posterior covariance matrix `Σ = Q⁻¹` of the EP approximation.

On the `:dense` and `:cholesky` backends this returns the `Matrix` `Σ` directly.
On the **sparse** backend (`G.state isa SparseState`) `cov(G)` throws an
`ArgumentError`: the state keeps a CHOLMOD factor of `Q`, not a dense `Σ`, and
silently materializing the full inverse costs O(p³) time and O(p²) memory —
the very thing the sparse backend exists to avoid. Use instead

- `var(G)` / `se(G)` — marginal variances / standard errors, cheap on every
  backend (on sparse: Takahashi selected inversion on the cached factor, no
  dense inverse);
- `Matrix(cov(G.state))` (equivalently `G.Σ`) — if you really need the full
  `p×p` covariance, materialize it explicitly from the state accessor
  (`Statistics.cov(st::SparseState)` still works and serves `Σ` from the
  factor).
"""
Statistics.cov(G::EPApprox) = _cov_approx(G.state)
_cov_approx(st::AbstractEPState) = cov(st)   # DenseState / CholeskyState: the Matrix Σ
function _cov_approx(st::SparseState)        # sparse backend: never materialize Σ silently
    throw(ArgumentError(
        "cov(G) on the sparse backend (G.state isa SparseState): the state keeps a CHOLMOD " *
        "factor of Q, not a dense Σ — materializing the full covariance Q⁻¹ densely costs " *
        "O(p³) time and O(p²) memory. Use var(G) or se(G) for the cheap marginal variances / " *
        "standard errors (Takahashi selected inversion), or Matrix(cov(G.state)) (≡ G.Σ) to " *
        "explicitly materialize the full p×p covariance matrix."))
end

"""
    var(G::EPApprox)

Marginal variances `diag(Σ)` of the EP approximation — cheap on every backend:
on the sparse backend they come from Takahashi selected inversion
(`takahashi_diag` on the cached CHOLMOD factor), not from a dense inverse.
For the full covariance matrix see `cov(G)` (on the sparse backend that means
`Matrix(cov(G.state))`).
"""
Statistics.var(G::EPApprox) = marginal_variances(G.state)
marginal_variances(G::EPApprox) = marginal_variances(G.state)
"""
    se(G::EPApprox)

Standard errors of the posterior mean: `sqrt.(marginal_variances(G))`. On the
sparse backend the marginal variances come from Takahashi selected inversion
(`takahashi_diag`), not from a dense inverse — so `se(G)` (like `var(G)`) is
cheap there, while `cov(G)` throws an `ArgumentError` (materialize the full
matrix explicitly with `Matrix(cov(G.state))` if you really need it).
"""
se(G::EPApprox) = sqrt.(marginal_variances(G))

"""
    safe_se(G::EPApprox) -> Vector{Float64}

Like [`se`](@ref) but never throws: entries are `NaN` wherever a marginal
variance is negative or non-finite — which happens at spurious fixed points
(check `G.status` / [`log_ml_ub`](@ref)). For sweep code that must not abort
at a single bad grid point; `ep_grid` uses guarded per-point extraction
internally and records such points as failed (`status=:error`, NaN fields)
instead of calling this.
"""
function safe_se(G::EPApprox)
    v = try
        marginal_variances(G)
    catch
        return fill(NaN, dim(G))
    end
    return map(x -> (isfinite(x) && x > 0) ? sqrt(x) : NaN, v)
end
dim(G::EPApprox) = dim(G.state)
nsites(G::EPApprox) = nsites(G.model)

function Base.show(io::IO, G::EPApprox)
    deg = G.ndegenerate > 0 ? ", ndegenerate=$(G.ndegenerate)" : ""
    rej = G.nreject > 0 ? ", nreject=$(G.nreject)" : ""
    print(io, "EPApprox in dim $(dim(G)) with $(nsites(G)) sites, lastδ=$(G.lastδ), status=$(G.status)$deg$rej, state: ")
    show(io, G.state)   # compact one-line show of the state backend (src/state.jl)
end

# project a symmetric matrix onto the PSD cone
function psd_project(S::Symmetric)
    F = eigen(S)
    Symmetric(F.vectors * Diagonal(clamp.(F.values, 0, Inf)) * F.vectors')
end

# inverse of a symmetric matrix, clamped to stay PD
function pd_inv(S::Symmetric)
    F = eigen(S)
    Symmetric(F.vectors * Diagonal(1 ./ clamp.(F.values, 1e-12, Inf)) * F.vectors')
end

# log ∫ exp(-.5 η'Λη + λ'η) dη, robust to indefinite Λ (bookkeeping only)
function safe_log_partition(Λ::AbstractMatrix, λ::AbstractVector)
    d = length(λ)
    F = eigen(Symmetric(Λ))
    v = clamp.(F.values, 1e-300, Inf)
    .5*(d*log(2π) - sum(log, v) + sum((F.vectors'λ).^2 ./ v))
end

# --- base-measure log-partition, pseudo-determinant convention for PSD-singular
# Q0 (intrinsic GMRFs — src/intrinsic.jl) ---
# Returns (logZ0, isPD). PD base → the ordinary partition. PSD-singular base
# (null eigenvalues |λ| ≤ tol) → pseudo-determinant convention: null eigenvalues
# are EXCLUDED from the logdet and the quadform is taken with the Moore–Penrose
# pseudo-inverse; r0 must be ⟂ null(Q0), otherwise the ε-regularised partition
# ½(p log2π − logdet(Q0+εI) + r0'(Q0+εI)⁻¹r0) diverges and the constrained model
# is improper (for constraint-spanning null spaces this is exactly C'r0 ≠ 0 —
# see check_constraints, src/intrinsic.jl) → ArgumentError. Genuinely indefinite
# base → legacy clamped bookkeeping (unchanged behavior).
# With this convention the EP identity log_ml = logZ(Q,r) − logZ0 + Σᵢ logzᵢ
# extends verbatim to intrinsic models: as the constraint-site σ → 0,
# log_ml(G) converges to the intrinsic (pseudo-determinant) evidence.
function _base_logZ0(Q0::AbstractMatrix, r0::AbstractVector)
    Q = Matrix{Float64}(Q0)
    r = Vector{Float64}(r0)
    F = eigen(Symmetric(Q))
    λ = F.values
    tol = 100*eps()*max(maximum(λ), 1e-300)
    rn = F.vectors' * r
    if minimum(λ) > tol                       # PD: ordinary partition
        return (0.5*(length(r)*log(2π) - sum(log, λ) + sum(rn.^2 ./ λ)), true)
    elseif minimum(λ) >= -tol                # PSD-singular: pseudo convention
        null = λ .<= tol
        if any(abs.(rn[null]) .> 1e-8*max(1.0, norm(r)))
            throw(ArgumentError(
                "improper base measure: r0 has a component in null(Q0) (for a constraint " *
                "matrix C spanning null(Q0) this is C'r0 ≠ 0) — the constrained posterior is " *
                "improper. Project r0 onto the constraint set (EPModel(...; constraints=C, " *
                "project_r0=true)) or fix the model."))
        end
        return (0.5*(length(r)*log(2π) - sum(log, λ[.!null]) + sum(rn[.!null].^2 ./ λ[.!null])), false)
    else                                      # indefinite: legacy clamped bookkeeping
        v = clamp.(λ, 1e-300, Inf)
        return (0.5*(length(r)*log(2π) - sum(log, v) + sum(rn.^2 ./ v)), false)
    end
end
# sparse Q0: CHOLMOD fast path when PD (never densified); dense eigen fallback
# when singular. NB: CHOLMOD's ldlt can SUCCEED on a PSD-singular matrix (zero
# pivot is allowed in LDL') — detected via a non-finite logdet — so the PD test
# is `isfinite(logdet(F))`, not just "did not throw".
function _base_logZ0(Q0::SparseMatrixCSC, r0::AbstractVector)
    F = try
        ldlt(Symmetric(Q0))
    catch e
        (e isa PosDefException || e isa ZeroPivotException) || rethrow()
        return _base_logZ0(Matrix(Q0), Vector{Float64}(r0))
    end
    ld = logdet(F)
    if isfinite(ld)
        return (0.5*(length(r0)*log(2π) - ld + dot(r0, F \ r0)), true)
    end
    return _base_logZ0(Matrix(Q0), Vector{Float64}(r0))
end
_base_logZ0_val(Q0, r0) = first(_base_logZ0(Q0, r0))

# is Q0 positive definite? (cheap cholesky/ldlt probe; used to decide whether the
# post-init PD check of the EPApprox constructor applies)
function _Q0_is_pd(Q0::SparseMatrixCSC)
    F = try
        ldlt(Symmetric(Q0))
    catch e
        (e isa PosDefException || e isa ZeroPivotException) || rethrow()
        return false
    end
    return isfinite(logdet(F))
end
_Q0_is_pd(Q0::AbstractMatrix) = isposdef(Symmetric(Matrix{Float64}(Q0)))

# is the state's accumulated Q = Q0 + Σᵢ Aᵢ'QᵢAᵢ positive definite? Checked on the
# RAW Q (before any projecting sync!) — a plain cholesky/ldlt probe, so a singular
# Q is not masked by sync!'s PSD-clamp projection
function _raw_Q_pd(st::DenseState)
    try
        cholesky(Symmetric(st.Q)); return true
    catch e
        e isa PosDefException || rethrow()
        return false
    end
end
function _raw_Q_pd(st::SparseState)
    Q = getfield(st, :Q)
    F = try
        ldlt(Symmetric(Q))
    catch e
        (e isa PosDefException || e isa ZeroPivotException) || rethrow()
        return false
    end
    return isfinite(logdet(F))
end
_raw_Q_pd(st::CholeskyState) = true   # factor-based: the placeholder shift masks it; best-effort

# Initialise with one parallel EP step at a FIXED UNIT cavity (m=0, S=I) per
# site — exactly like the legacy GLMApprox (src/gaussian_posterior.jl:44,
# hybrid_moments(S,i,0,1)) — projecting each site's natural-parameter change
# onto the PSD cone so Q stays PD.
#
# NB: initialising from the PRIOR cavity N(A*μ0, A*Σ0*A') diverges with a weak
# prior (Σ0 = τ⁻¹I, τ small): the cavity variance ‖A‖²/τ is so large that
# Gauss–Hermite nodes are too coarsely spaced to resolve the tilted density
# (e.g. Poisson: peak at log y, width 1/√y); the quadrature collapses onto a
# single node, the tilted variance underflows, and the 1e-12 clamp turned it
# into site precision Qp = 1e12, poisoning Q and diverging EP (status.md open
# question 8; root cause in pois_stability.md). The unit cavity keeps the init
# nodes within ±7.6·√d with spacing ~0.7·√d. The init is only a starting
# point — the EP fixed point is unchanged.
# Validate the site-init heuristic selector shared by EPApprox / ep / fit!.
_check_init(init::Symbol) =
    init in (:parallel, :zero, :quadratic) || throw(ArgumentError(
        "init must be :parallel (default: one parallel EP step per site at the fixed " *
        "unit cavity), :zero (Qi = ri = 0 — start from the bare base measure), or " *
        ":quadratic (per site, at the unit cavity, Qi/ri from the local gradient and " *
        "Hessian of the site log-likelihood at the cavity mean, i.e. one " *
        "cavity_quadratic_moments pass at init), got :$init"))

# --- per-site / per-rank quadrature rules (DECONV_EP.md §2) -----------------
# `qr` may be either
#   * a single `QuadRule` — every site uses it (rank-generic GH/trap rules are
#     tensored on demand, so this is the historical behaviour), or
#   * a `Dict{Int,QuadRule}` keyed by site RANK (`rank = size(A, 1)`, the number
#     of rows of the site's projection matrix), which lets a mixed-rank model
#     give e.g. its rank-2 data sites a rich rule (`QuadRule(40)`) and its rank-4
#     repulsion walls a sparse grid (`smolyak_rule(level, 4)`). The reserved key
#     `0` is the FALLBACK rule for ranks absent from the map; if a rank is
#     missing and there is no key 0, resolution throws a descriptive
#     `ArgumentError` (silently using someone else's rule would be a bug).
# A SPARSE grid (`qr.grid !== nothing`) is rank-specific (`d × npts` nodes), so
# resolution validates `size(grid, 1) == rank` of every site it is applied to.
#
# Resolution happens ONCE per fit into a `Vector{QuadRule}` with one (shared)
# rule reference per site — `O(nsites)` and type-stable (`Dict{Int,QuadRule}`
# lookups infer to `QuadRule`), while everything downstream keeps its concrete
# `qr::QuadRule` signature: the hot path is untouched, so a scalar `qr` behaves
# bit-identically to previous versions.

"""
    _resolve_rules(qr, M::EPModel) -> Vector{QuadRule}

Per-site quadrature rules of `M`: one entry per site, from either a single
`QuadRule` (all sites) or a `Dict{Int,QuadRule}` keyed by site rank (`0` = the
fallback rule). Validates rank-specific sparse grids and throws a descriptive
`ArgumentError` when a rank has neither an entry nor a fallback.
"""
_resolve_rules(qr::QuadRule, M::EPModel) = fill(qr, nsites(M))

# --- per-site fractional-EP power -------------------------------------------
# `power` may be a single Real (α for every site — the historical behaviour,
# bit-identical) or an `AbstractVector{<:Real}` with ONE entry per site:
# fractional EP (Seeger 2008, §3.5) with a different α per factor, e.g. α = 1
# on the Gaussian factors and α < 1 on the sharp ones. Resolved ONCE per fit
# into a `Vector{Float64}` (exactly like the per-site rules), so the sweeps
# index it directly and every downstream `power` argument stays a Float64.
_resolve_powers(p::Real, n::Int) = fill(Float64(p), n)
function _resolve_powers(p::AbstractVector{<:Real}, n::Int)
    length(p) == n || throw(ArgumentError(
        "power: a per-site power vector must have one entry per site " *
        "(nsites = $n), got $(length(p)) entries"))
    for (i, x) in enumerate(p)
        (isfinite(x) && x > 0) || throw(ArgumentError(
            "power: per-site powers must be finite and > 0 (fractional EP removes the " *
            "fraction α of the site from the cavity), but power[$i] = $x"))
    end
    return Float64.(p)
end

# all sites at α = 1 ⇒ the fused power == 1 hot paths are valid
_all_one(powers::Vector{Float64}) = all(p -> p == 1.0, powers)

# anything else that looks like a map gets a descriptive error instead of a
# MethodError (a `Dict{Int,Any}` of rules is the likely mistake)
_resolve_rules(qr::AbstractDict, M::EPModel) = throw(ArgumentError(
    "qr: a quadrature-rule map must be an AbstractDict{Int,QuadRule} keyed by site rank " *
    "(the reserved key 0 is the fallback rule), got a $(typeof(qr)) — e.g. " *
    "Dict(2 => QuadRule(40), 4 => smolyak_rule(5, 4))."))

function _resolve_rules(qr::AbstractDict{Int,<:QuadRule}, M::EPModel)
    out = Vector{QuadRule}(undef, nsites(M))
    fallback = get(qr, 0, nothing)
    havemap = isempty(qr) ? "the map is empty" : "the map has rank(s) $(sort!([k for k in keys(qr) if k != 0]))"
    for (i, s) in enumerate(M.sites)
        d = size(s.A, 1)
        r = get(qr, d, nothing)
        if r === nothing
            r = fallback
            r === nothing && throw(ArgumentError(
                "qr: no rule for site $i of rank $d, and no fallback (key 0) — $havemap. " *
                "Add a rule for rank $d, a fallback under key 0, or pass a single QuadRule."))
        end
        if r.grid !== nothing && size(r.grid, 1) != d
            throw(ArgumentError(
                "qr: the rule for rank $d has a SPARSE grid with $(size(r.grid, 1)) rows, but " *
                "site $i has rank $d — a sparse grid is rank-specific (d × npts nodes in " *
                "standard-normal coordinates); build it with smolyak_rule(level, $d), or use a " *
                "rank-generic Gauss-Hermite / trap rule for this entry."))
        end
        out[i] = r
    end
    return out
end

# Allocate the EPApprox shell (state + workspace + empty site parameters)
# WITHOUT running the site init — used by `warm_start` (src/regpath.jl) to
# transplant the site parameters of a (converged) approximation onto a new
# model, e.g. the next point of a hyperparameter grid. With init=:zero the
# site parameters are allocated ZERO-FILLED (the :zero init leaves them at
# zero and skips the init pass entirely — see _init_sites!).
function _alloc_approx(M::EPModel, ::Type{T}, backend::Symbol, init::Symbol=:parallel) where T
    _check_init(init)
    n = nsites(M)
    st = EPState(M.Q0, M.r0; backend=backend)
    Qi = init === :zero ? [zeros(T, size(s.A, 1), size(s.A, 1)) for s in M.sites] :
                          Vector{Matrix{T}}(undef, n)
    ri = init === :zero ? [zeros(T, size(s.A, 1)) for s in M.sites] :
                          Vector{Vector{T}}(undef, n)
    ws = EPWorkspace{T}(zeros(T, dim(st)), zeros(T, dim(st)), zeros(T, n), zeros(T, n), zeros(T, n), ones(T, dim(st)), false, zero(T), [(δq=zero(T), δr=zero(T), lz=zero(T), δs=zero(T), sa2=zero(T)) for _ in 1:n], BatchWS{T}(),
                        Union{Nothing,QuadRule}[], Union{Nothing,QuadRule}[],
                        Vector{Matrix{T}}(), Vector{Vector{T}}(), T[], T[])
    logZ0 = T(_base_logZ0_val(M.Q0, M.r0))   # cached: log_ml is O(p) (perf_gap.md §7.4); sparse Q0 via CHOLMOD, not densified; PSD-singular Q0 → pseudo-determinant convention (src/intrinsic.jl)
    return EPApprox{T,typeof(M),typeof(st)}(M, st, Qi, ri, zeros(T, n), zeros(T, n),
        fill(T(NaN), n), falses(n), 0, 0, logZ0, T(Inf), :unfit, ws, 0)
end

function EPApprox(M::EPModel; qr=QuadRule(20), T=Float64, stein::Bool=false, power=1.0, backend::Symbol=:auto, moments::Symbol=:quadrature, init::Symbol=:parallel)
    _check_init(init)
    qrs = _resolve_rules(qr, M)      # per-site rules, resolved once (DECONV_EP.md §2)
    powers = _resolve_powers(power, nsites(M))   # per-site α, resolved once
    G = _alloc_approx(M, T, backend, init)
    st = G.state
    # function barrier: inside _init_sites! the state is concretely typed
    # (dispatch on the runtime type), so apply_site!/Σa are static and the
    # per-site init does not box through the abstract AbstractEPState field
    # (perf_alloc.md §3)
    # SparseState: freeze the factor for the whole init — one refactorization
    # instead of one per site (each rank-1 update marks the factor stale, and
    # ensure_fresh! would refactor per site otherwise: O(n) refactors, the
    # dominant cost of ep() at large p). Init updates are PSD-projected
    # (qi >= 0), so the frozen 4-arg apply skips the per-site solve entirely.
    if st isa SparseState
        sync!(st)
        st.jacobi = true
        freeze!(st)
    end
    q0_pd = _Q0_is_pd(M.Q0)          # computed once, shared with _init_sites! (drop guard)
    _init_sites!(st, M, qrs, stein, powers, G.Qi, G.ri, G.ws, T, moments, q0_pd; init=init)
    if st isa SparseState
        thaw!(st)                    # folds all init updates in: one refactor
        st.jacobi = false
    end
    # improper-posterior guard: with a singular (intrinsic) Q0 the state starts
    # from a pseudo/shifted factor; after the site init, Q must be PD — otherwise
    # neither the constraint sites nor the likelihood sites pin null(Q0).
    # Checked on the raw accumulated Q BEFORE sync! (whose PSD-clamp projection
    # would mask a singular Q).
    if !q0_pd && !_raw_Q_pd(st)
        throw(ArgumentError(
            "improper posterior: Q0 is singular and the sites (incl. constraint sites from " *
            "add_constraint!) do not pin its null space — Q = Q0 + Σᵢ Aᵢ'QᵢAᵢ is not positive " *
            "definite. Add constraints spanning null(Q0) (EPModel(...; constraints=C)) or " *
            "likelihood sites that pin the remaining directions."))
    end
    sync!(st)
    return G
end

# Loud handling of a DROPPED init-phase site update (see Q0_INIT_GUARD.md at the
# repo root): apply_site! returned nothing (PD backtracking exhausted, a'Σa <= 0,
# or LU failure) while the site parameters Qi[i]/ri[i] KEEP their proposed values —
# the accumulated Q then lacks A'QiA, so every later cavity (which removes Qi from
# Q) is inconsistent and the posterior is silently wrong. With a near-singular
# but cholesky-PD Q0 on the dense backend this happens when an up-site along a
# near-null direction deflates a'Σa to <= 0 through Woodbury cancellation
# (Σ -= (δq/K)(Σa)(Σa)' with s·δq >> 1), so later sites in that direction are
# dropped. Throw when the result would be wrong (Q0 passes the PD probe — no
# placeholder, nothing pins the lost direction); @warn in the intrinsic
# placeholder regime (singular Q0, src/intrinsic.jl), where a constraint site
# pins null(Q0) at the post-init sync and EP re-estimates the site — the EPApprox
# constructor's post-init PD guard still throws if nothing pins null(Q0).
function _init_update_dropped!(M::EPModel, i::Int, s::Float64, singular_Q0::Bool)
    site = M.sites[i]
    what = "site $i (likelihood $(typeof(site.lik)), A of size $(size(site.A)))"
    why = isfinite(s) ? "a'Σa = $s (state not PD in the site's row direction)" :
                        "rank-$(size(site.A,1)) PD backtracking exhausted (|δr| too large or K not PD)"
    if singular_Q0
        @warn "EP init dropped the site update for $what — $why. The placeholder state of a " *
              "singular Q0 lost PD in the site's row direction; the site parameters were kept " *
              "but NOT applied to Q. Benign when the accumulated Q is still PD (e.g. a " *
              "constraint site pins null(Q0) at the post-init sync and EP re-estimates the " *
              "dropped site in the first cycles); otherwise the EPApprox constructor throws " *
              "an improper-posterior ArgumentError." maxlog=1
    else
        throw(ArgumentError(
            "EP init dropped the site update for $what — $why. Q0 is near-singular (it passes " *
            "the PD probe, but the state lost PD in the site's row direction, typically after " *
            "Woodbury cancellation along a near-null direction of Q0), and the site parameters " *
            "were kept while NOT being applied to Q — the posterior would be silently wrong. " *
            "Regularize Q0 (add a small ridge) or pin its near-null directions with constraint " *
            "sites (EPModel(...; constraints=C), src/intrinsic.jl)."))
    end
    return nothing
end

function _init_sites!(st::ST, M::EPModel, qrs::Vector{QuadRule}, stein::Bool, powers::Vector{Float64}, Qi, ri, ws::EPWorkspace, ::Type{T}, moments::Symbol=:quadrature, q0_pd::Union{Bool,Nothing}=nothing; init::Symbol=:parallel) where {ST<:AbstractEPState, T}
    _check_init(init)
    # init=:zero — Qi/ri stay zero (allocated zero-filled by _alloc_approx) and
    # the state stays at the bare base measure; nothing to apply
    init === :zero && return nothing
    # init=:quadratic forces the quadratic (local grad/Hessian at the cavity
    # mean) site moments for THIS init pass, independent of the `moments` mode
    # used later in the EP loop; init=:parallel keeps the legacy selection
    # (moments === :quadratic ? quadratic : quadrature) — bit-identical
    moms = init === :quadratic ? :quadratic : moments
    singular_Q0 = q0_pd === nothing ? !_Q0_is_pd(M.Q0) : !q0_pd   # placeholder regime (singular Q0)
    # constraint sites (TightConstraintLik, src/intrinsic.jl) are initialised
    # FIRST: with a singular Q0 the state holds a pseudo-inverse placeholder, and
    # the constraint ridge is what makes Q PD — applying it first keeps the
    # subsequent Woodbury updates well-conditioned
    order = vcat(findall(s -> s.lik isa TightConstraintLik, M.sites),
                 findall(s -> !(s.lik isa TightConstraintLik), M.sites))
    for i in order
        s = M.sites[i]
        A = s.A
        d = size(A, 1)
        qr = qrs[i]                    # per-site rule (per-rank map, DECONV_EP.md §2)
        pw = powers[i]                 # per-site fractional-EP α
        off = s.offset                 # η = A*x + off; site params live in ξ = A*x space
        if d == 1
            # scalar init at the fixed unit cavity (m=0, S=I) in ξ-space, i.e.
            # at (m=off, S=I) in η-space — algebraically
            # identical to the generic path below (Λc = pd_inv(I) = 1, λc = 0,
            # Qp = pd_inv(Σt) = 1/clamp(σ2,1e-12,Inf), psd_project of the 1×1
            # Qp-Λc = clamp(Qp-1, 0, Inf)) but without per-site small matrices
            # and 1×1 eigen decompositions (perf_alloc.md §2)
            _, μt, σ2t = moms === :quadratic ?
                _quadratic_moments_scalar(s.lik, s.y, off, one(T), pw) :
                _tilted_moments_scalar(s.lik, s.y, off, one(T), qr, stein, pw)
            Qp = 1 / max(σ2t, 1e-12)
            rp = Qp * (μt - off)       # back to ξ-space: μt is the η-space tilted mean
            qi = max(Qp - 1, zero(T))
            ri_i = rp
            Qi[i] = fill(qi, 1, 1)
            ri[i] = [ri_i]
            a = _rowvec(A)
            s = NaN
            if st isa SparseState
                # frozen during init: qi >= 0 (PSD-projected) hits the
                # up-site fast path — no per-site solve (see EPApprox ctor)
                applied = apply_site!(st, a, qi, ri_i)
            else
                Sa = _Σa_into!(ws.Sa, st, a)      # buffered matvec (perf_alloc.md §3)
                s = dot(a, Sa)
                applied = apply_site!(st, a, qi, ri_i, Sa, s)
            end
            if applied !== nothing             # backtracked init: keep what was applied
                Qi[i][1, 1], ri[i][1] = applied
            else                               # dropped init update: make it loud (Q0_INIT_GUARD.md)
                _init_update_dropped!(M, i, s, singular_Q0)
            end
        else
            S = Symmetric(Matrix{T}(I, d, d))   # fixed unit cavity in ξ-space ...
            mv = zeros(T, d)                    # ... at m = 0 (η-space mean = off)
            z, lzt, μt, Σt = moms === :quadratic ?
                cavity_quadratic_moments(s.lik, s.y, mv .+ off, S; power=pw) :
                tilted_moments(s.lik, s.y, mv .+ off, S, qr, stein=stein, power=pw)
            Λc = pd_inv(S)
            λc = Λc * mv
            Qp = pd_inv(Symmetric(Σt))
            rp = Qp * (μt .- off)               # back to ξ-space (μt is the η-space tilted mean)
            # site natural params are tilted minus cavity (absolute, not incremental)
            Qi[i] = psd_project(Symmetric(Qp - Λc))
            ri[i] = rp - λc
            applied = apply_site!(st, A, Qi[i], ri[i])
            if applied !== nothing
                Qi[i], ri[i] = applied
            else                               # dropped init update: make it loud (Q0_INIT_GUARD.md)
                _init_update_dropped!(M, i, NaN, singular_Q0)
            end
        end
    end
    return nothing
end

# Re-initialise the site parameters of an EXISTING approximation from scratch:
# state reset to the base measure (τ·Q0, r0), Qi/ri/logz zeroed, then one
# _init_sites! pass with the chosen heuristic (same freeze/thaw + PD-guard
# sequence as the EPApprox constructor). init=:parallel (the default) is a
# NO-OP — the sites keep the initialisation the constructor applied, so the
# default fit! is bit-identical to previous versions. Used by
# `fit!(G; init=:zero)` / `fit!(G; init=:quadratic)`.
function _reinit_sites!(G::EPApprox; init::Symbol, qr, stein::Bool, power, moments::Symbol)
    _check_init(init)
    init === :parallel && return G
    M = G.model
    qrs = _resolve_rules(qr, M)
    powers = _resolve_powers(power, nsites(M))
    st = G.state
    T = eltype(G.logz)
    reset!(st, st.τ .* M.Q0, M.r0)
    for i in eachindex(G.Qi)
        fill!(G.Qi[i], zero(T))
        fill!(G.ri[i], zero(T))
    end
    fill!(G.logz, zero(T))
    fill!(G.logZi, zero(T))
    if st isa SparseState
        sync!(st)
        st.jacobi = true
        freeze!(st)
    end
    q0_pd = _Q0_is_pd(M.Q0)
    _init_sites!(st, M, qrs, stein, powers, G.Qi, G.ri, G.ws, T, moments, q0_pd; init=init)
    if st isa SparseState
        thaw!(st)                    # folds all init updates in: one refactor
        st.jacobi = false
    end
    if !q0_pd && !_raw_Q_pd(st)
        throw(ArgumentError(
            "improper posterior after re-init with init=$(init): Q0 is singular and the sites " *
            "(incl. constraint sites from add_constraint!) do not pin its null space — " *
            "Q = Q0 + Σᵢ Aᵢ'QᵢAᵢ is not positive definite."))
    end
    sync!(st)
    G.lastδ = T(Inf)
    G.status = :unfit
    return G
end

# row vector of a rank-1 site: a view for dense A, a SparseVector for sparse A
# (SparseState / GMRF models — views of sparse rows are slow SubArrays)
_rowvec(A::AbstractMatrix) = @view(A[1, :])
_rowvec(A::AbstractSparseMatrix) = A[1, :]

# cavity parameters of η_i = A_i x, in moment form — delegated to the state
# backend. Fractional EP (Seeger 2008, Sec. 3.5): the cavity removes only a
# fraction `power` of the site approximation, Q\\i ∝ Q / t̃_i^power; the removed
# fraction t is shrunk adaptively until the cavity precision S⁻¹ - t·Qi is PD.
function cavity(G::EPApprox, i, power::Float64=1.0)
    A = G.model.sites[i].A
    if size(A, 1) == 1                        # rank-1 fast path: scalar cavity
        return cavity(G.state, _rowvec(A), G.Qi[i][1, 1], G.ri[i][1], power)
    end
    cavity(G.state, A, G.Qi[i], G.ri[i], power)
end

# Normalize the tilted-moments return to a concrete type: the generic
# quadrature method mixes rank paths behind a runtime Val, so its inferred
# type has Any fields (and rank>1 paths return Σ::Symmetric). This barrier
# keeps dQ/dr/lz concrete in the EP loop.
function _concrete_tm(tm)::NamedTuple{(:z, :lz, :μ, :Σ), Tuple{Float64, Float64, Vector{Float64}, Matrix{Float64}}}
    (z=Float64(tm.z), lz=Float64(tm.lz), μ=Vector{Float64}(tm.μ), Σ=Matrix{Float64}(tm.Σ))
end

# scalar log ∫ exp(-.5 q η² + r η) dη  (rank-1 safe_log_partition)
_logpart1(q::Real, r::Real) = 0.5*(log(2π) - log(q) + r^2/q)

# likelihoods with an analytic tilted-moment rule (never need quadrature,
# so the GH-vs-trap disagreement check does not apply to them)
_has_analytic_rule(::GLik, power) = true
_has_analytic_rule(::IsingLik, power) = true
_has_analytic_rule(::SpikeSlabLik, power) = true
_has_analytic_rule(::GaussLik, power) = true
_has_analytic_rule(::HardSphere, power) = true
_has_analytic_rule(::ProbitLik, power) = power == 1.0
# Laplace: f^α is again Laplace-shaped, so the closed form holds for any α > 0
# (fractional EP included) — see _tm1_analytic(::LaplaceLik, ...) in moments.jl
_has_analytic_rule(::LaplaceLik, power) = power > 0
# QuantileLik: f^α is again piecewise exponential (asymmetric Laplace)
_has_analytic_rule(::QuantileLik, power) = power > 0
_has_analytic_rule(lik, power) = false

# likelihoods whose `tilted_moments` is NOT the generic tensor / Smolyak
# quadrature (`_tilted_quad` → `_tilted_quad_diag`, src/moments.jl): either a
# closed-form tilted rule (the `_has_analytic_rule` set above) or a bespoke
# rank-d dispatch (TightConstraintLik, NonEdgeLik, HyperLik — src/intrinsic.jl,
# src/lgm.jl, src/derivs.jl). Only the sites for which the generic quadrature
# IS the moment rule can report node diagnostics (`site_ess`), so the sweep
# paths use this trait to decide whether to call the diagnostic variants of the
# moment routines (identical numbers, plus ess/amax/reff/grange). Kept separate
# from `_has_analytic_rule` because that one is `power`-dependent (ProbitLik and
# NonEdgeLik are analytic at power = 1 only) while the moment RULE is not.
_special_moment_rule(::GLik) = true
_special_moment_rule(::IsingLik) = true
_special_moment_rule(::SpikeSlabLik) = true
_special_moment_rule(::GaussLik) = true
_special_moment_rule(::HardSphere) = true
_special_moment_rule(::ProbitLik) = true
_special_moment_rule(::LaplaceLik) = true
_special_moment_rule(::QuantileLik) = true
_special_moment_rule(lik) = false

# --- per-site quadrature-quality diagnostics (DECONV_EP.md §5, §6) -----------
# Every site-update path records, per site, the ESS of the nodes that produced
# the tilted moments and whether the applied update was a degenerate no-op
# (`_quad_noop`, src/moments.jl). Two O(1) stores per site, no allocation —
# the diagnostics come out of the moment loops that already computed them
# (the rank-1 core `_tm1_scalar_d` and rank-d `_tilted_quad_diag`).
#
# `from_nodes`: did the APPLIED moments come from those nodes? False when an
# adaptive fallback replaced them — then a low `ess` only says WHY the ladder
# fired, and the no-op flag must follow the final `lz` alone.
@inline function _set_site_diag!(G::EPApprox, i::Int, ess::Real, lz::Real; from_nodes::Bool=true)
    G.site_ess[i] = ess
    G.site_degenerate[i] = _quad_noop(lz, from_nodes ? ess : NaN)
    return nothing
end

# Site update skipped entirely (no usable cavity: `a'Σa ≤ 0` after a Woodbury
# drift, or a threaded compute that must not sync) — a silent no-op exactly
# like a degenerate quadrature, so it is counted as one.
@inline function _mark_site_noop!(G::EPApprox, i::Int)
    G.site_ess[i] = NaN
    G.site_degenerate[i] = true
    return nothing
end

# Per-sweep bookkeeping: the number of degenerate updates in the sweep just run
# (each site is updated once per sweep) and the running total for the fit.
@inline function _note_sweep_degeneracy!(G::EPApprox)
    nd = 0
    @inbounds for b in G.site_degenerate
        nd += b
    end
    G.ndegenerate = nd
    G.ndegenerate_total += nd
    return nothing
end

@inline function _reset_quad_diag!(G::EPApprox)
    fill!(G.site_ess, NaN)
    fill!(G.site_degenerate, false)
    G.ndegenerate = 0
    G.ndegenerate_total = 0
    return nothing
end

"""
    min_ess(G::EPApprox) -> Float64

Worst per-site quadrature quality of the last sweep: the smallest ESS of the
fixed-node rules (Gauss–Hermite for rank-1 sites, tensor / Smolyak grids for
rank ≥ 2) that produced the sites' tilted moments — `NaN` when no site's
moments came from nodes (all-analytic model, `moments=:quadratic`, or an unfit
`G`). This is the per-site counterpart of `G.site_ess`, and the quickest
validity check on [`log_ml`](@ref): a healthy fit has every site comfortably
resolved, while `min_ess(G) ≲ 1` means a site's integral is carried by a single
node (see `_gh_underresolved`, src/moments.jl — raise the quadrature degree,
use `robust=:adaptive`, or reparameterize).

Pair it with `G.ndegenerate` / `G.site_degenerate`, which flag the updates that
actually collapsed to a no-op: `min_ess` is a *quality* indicator (a low value
that the `robust=:adaptive` ladder repaired is harmless), `ndegenerate` is the
*hard failure* (the factor was silently dropped, so `log_ml` is invalid).
"""
function min_ess(G::EPApprox)
    m = Inf
    @inbounds for e in G.site_ess
        isfinite(e) && e < m && (m = e)
    end
    return isfinite(m) ? m : NaN
end

# normalize the public `robust` keyword to a mode symbol:
#   false/:off  — no fallback (default)
#   true/:trap  — legacy behavior: moment_disagreement vs a trap_rule(8,801),
#                 recompute with trap_rule(8,3201) when it exceeds robust_tol
#   :adaptive   — one-pass detector on the quadrature nodes (_gh_underresolved
#                 rank 1 / _gh_underresolved_d rank d, free) + cheap fallback
#                 ladder (_adaptive_fallback_1d rank 1: quadgk / mode-centered
#                 grid / quadratic; _adaptive_fallback_d rank d=2,3: tilted
#                 mode by safeguarded Newton / mode-centered refined tensor
#                 trapezoid / Smolyak base=:trap / quadratic moments)
_robust_mode(r::Bool) = r ? :trap : :off
function _robust_mode(r::Symbol)
    r === :off || r === :trap || r === :adaptive ||
        throw(ArgumentError("robust must be a Bool or one of :off, :trap, :adaptive (got :$r)"))
    return r
end

# Prepare the coarse companion rule of the shape-mismatch cross-check
# (DECONV_EP.md §8) once per sweep, so the per-site check in _hot1d_compute! /
# _site_update_1d / _site_tilted_rankd costs no rule construction (and is safe
# to read from the threaded batch compute: it is written before the sweep
# starts, read-only afterwards). Outside robust=:adaptive — and for sparse
# grids, where `_shape_rule` has no cheap coarse companion — it is cleared.
function _prep_shape_rule!(ws::EPWorkspace, qrs::Vector{QuadRule}, rmode::Symbol)
    if rmode === :adaptive
        n = length(qrs)
        length(ws.qrcs) == n || resize!(ws.qrcs, n)
        length(ws.qrds) == n || resize!(ws.qrds, n)
        @inbounds for i in 1:n
            ws.qrcs[i] = _shape_rule(qrs[i], true)     # rank-1 companion: k÷2 nodes/dim
            ws.qrds[i] = _shape_rule(qrs[i], false)    # rank ≥ 2 companion: k-1 nodes/dim
        end
    else
        isempty(ws.qrcs) || empty!(ws.qrcs)
        isempty(ws.qrds) || empty!(ws.qrds)
    end
    return nothing
end

# companion rule of site `i` (nothing when the shape check is off)
@inline _qrc_at(ws::EPWorkspace, i::Int, ::Val{true}) = isempty(ws.qrcs) ? nothing : @inbounds ws.qrcs[i]
@inline _qrd_at(ws::EPWorkspace, i::Int, ::Val{false}) = isempty(ws.qrds) ? nothing : @inbounds ws.qrds[i]

# rank-1 fast path: scalar cavity arithmetic, no small-matrix allocations.
# rmode=:trap: if the GH rule and the trapezoid rule disagree on the tilted
# moments by more than robust_tol (under-resolved cavity: kinked/bounded/
# strongly informative factor), recompute with the trapezoid rule.
# rmode=:adaptive: one-pass under-resolution detector on the GH nodes (free —
# the node values are already computed); on a flag, recompute with the cheap
# adaptive ladder (quadgk / mode-centered grid / quadratic moments, tens of
# evals instead of 3201 nodes). moments=:quadratic: quadratic site update —
# moments of the 2nd-order Taylor expansion of the tilted log-density at the
# CAVITY MEAN (cavity_quadratic_moments, src/moments.jl; site precision
# −α·∇²log fᵢ(m), quasi-Newton), no quadrature involved.
function _site_update_1d(G::EPApprox, i, qr::QuadRule, stein::Bool, power::Float64, rmode::Symbol, robust_tol::Float64, moments::Symbol=:quadrature, qrc::Union{Nothing,QuadRule}=nothing)
    s = G.model.sites[i]
    off = s.offset                   # η = a'x + off; tilted moments at cavity mean m+off (same variance)
    cv = cavity(G, i, power)
    m1 = cv.m[1]; s2 = cv.S[1, 1]
    # NB: go through the tilted_moments dispatcher so analytic rules
    # (GLik, IsingLik, SpikeSlabLik, GaussLik) are used when available.
    # `ess`/`from_nodes` collect the quadrature-quality diagnostics of whatever
    # rule was used (DECONV_EP.md §5–6): the *_diag variants return the SAME
    # numbers as their plain counterparts (they are the same computation, plus
    # the node statistics), so switching on `_special_moment_rule` here is
    # numerically inert — it only decides whether diagnostics are available.
    ess = NaN
    from_nodes = false
    if moments === :quadratic
        z, lzt, μt, Σt = cavity_quadratic_moments(s.lik, s.y, m1 + off, s2; power=power)
    elseif rmode === :adaptive && !_has_analytic_rule(s.lik, power) && degree(qr) <= 128
        tm = _tilted_moments_1d_diag(s.lik, s.y, m1 + off, s2, qr, stein, power)
        z, lzt, μt, Σt = (tm.z, tm.lz, tm.μ, tm.Σ)
        ess = tm.ess; from_nodes = true
        if _gh_underresolved(tm.ess, tm.amax, tm.reff, tm.grange, degree(qr)) ||
           _shape_mismatch_1d(s.lik, s.y, m1 + off, s2, qrc, tm.lz, tm.μ[1], tm.Σ[1, 1], power)
            lzt, μt1, σ2t = _adaptive_fallback_1d(s.lik, s.y, m1 + off, s2, power)
            z, lzt, μt, Σt = (exp(lzt), lzt, [μt1], reshape([σ2t], 1, 1))
            from_nodes = false             # the ladder replaced the node moments
        end
    elseif !_special_moment_rule(s.lik)
        tm = _tilted_moments_1d_diag(s.lik, s.y, m1 + off, s2, qr, stein, power)
        z, lzt, μt, Σt = (tm.z, tm.lz, tm.μ, tm.Σ)
        ess = tm.ess; from_nodes = true
        if rmode === :trap && moment_disagreement(s.lik, s.y, m1 + off, s2, qr) > robust_tol
            tm = _tilted_moments_1d_diag(s.lik, s.y, m1 + off, s2, trap_rule(8.0, 3201), stein, power)
            z, lzt, μt, Σt = (tm.z, tm.lz, tm.μ, tm.Σ)
            ess = tm.ess
        end
    else
        z, lzt, μt, Σt = tilted_moments(s.lik, s.y, [m1 + off], [s2;;], qr, stein=stein, power=power)
        if rmode === :trap && !_has_analytic_rule(s.lik, power) && moment_disagreement(s.lik, s.y, m1 + off, s2, qr) > robust_tol
            z, lzt, μt, Σt = tilted_moments(s.lik, s.y, [m1 + off], [s2;;], trap_rule(8.0, 3201), stein=stein, power=power)
        end
    end
    _set_site_diag!(G, i, ess, lzt; from_nodes=from_nodes)
    Qp = 1 / Σt[1, 1]; rp = Qp * (μt[1] - off)   # ξ-space natural param (μt is the η-space mean)
    Λc = 1 / s2; λc = Λc * m1
    if s.lik isa TightConstraintLik
        # cancellation-free closed form for the Gaussian constraint kernel
        # (see _hot1d_compute!): Qp − Λc = power/σ², rp − λc = power·y/σ²
        dQ = fill(power / s.lik.σ^2, 1, 1)
        dr = [power * s.y / s.lik.σ^2]
    else
        dQ = [Qp - Λc;;]; dr = [rp - λc]
    end
    if power == 1.0
        lz = lzt + _logpart1(Λc, λc) - _logpart1(Qp, rp)
    else
        cv1 = cavity(G, i, 1.0)
        if moments === :quadratic
            _, lzt1, μt1, Σt1 = cavity_quadratic_moments(s.lik, s.y, cv1.m[1] + off, cv1.S[1, 1]; power=1.0)
        else
            _, lzt1, μt1, Σt1 = tilted_moments(s.lik, s.y, [cv1.m[1] + off], cv1.S, qr, stein=stein, power=1.0)
        end
        Qp1 = 1 / Σt1[1, 1]; rp1 = Qp1 * (μt1[1] - off)
        Λc1 = 1 / cv1.S[1, 1]; λc1 = Λc1 * cv1.m[1]
        lz = lzt1 + _logpart1(Λc1, λc1) - _logpart1(Qp1, rp1)
    end
    isfinite(lz) || (lz = 0.0)
    # LOO: store the tilted log-normalizer against the FULL (power=1) cavity —
    # log Z_i = log ∫ f_i(η) q_{-i}(η) dη (src/loo.jl). Under fractional EP the
    # evidence path above already recomputes lzt1 at the full cavity with the
    # true factor; store that (the leave-one-out cavity, not the α-shrunk one).
    G.logZi[i] = power == 1.0 ? lzt : lzt1
    (dQ=dQ, dr=dr, lz=lz)
end

# Σa into a preallocated buffer (hot path): DenseState has an explicit Σ,
# CholeskyState solves with the factor; the generic fallback copies Σa(st, a).
# Returns the buffer.
_Σa_into!(buf::Vector{Float64}, st::DenseState, a::AbstractVector) = mul!(buf, st.Σ, a)
_Σa_into!(buf::Vector{Float64}, st::DenseState, a::AbstractSparseVector) = copyto!(buf, st.Σ * a)
function _Σa_into!(buf::Vector{Float64}, st::CholeskyState, a::AbstractVector)
    LinearAlgebra.ldiv!(buf, st.C, a)
    return buf
end
_Σa_into!(buf::Vector{Float64}, st::CholeskyState, a::AbstractSparseVector) = copyto!(buf, st.C \ a)
_Σa_into!(buf::Vector{Float64}, st::AbstractEPState, a::AbstractVector) = copyto!(buf, Σa(st, a))
# SparseState: one CHOLMOD solve directly into the buffer (refreshes the factor
# if stale), routed through the state's reusable per-thread dense workspaces —
# plain ldiv! would let cholmod_l_solve2 allocate two dense p-vectors per call
# (~32 kB/site at p=1000, 56% of the sparse GLM cycle; #7a of perf_profile_v2.md).
# Sparse site rows (and non-contiguous views) are densified into the workspace
# scratch first (solve2 needs a dense RHS) — reused across sites, no per-site
# p-allocation.
function _Σa_into!(buf::Vector{Float64}, st::SparseState, a::AbstractVector)
    ensure_fresh!(st)
    return _solve_a_into!(buf, st, a)
end

# Fused rank-1 site update + apply (hot path, power == 1): scalar cavity
# inline, ONE Σ*a matvec shared between cavity and apply (into the workspace
# buffer G.ws.Sa), scalar tilted moments, no small-matrix allocations
# (perf_gap.md §7.1/§7.3; perf_alloc.md §3). `a` is the site's row view, passed
# in by fit! (precomputed once per fit! when all sites are rank-1).
# Returns the proposed site-param change max(|dQ-Qi|, |dr-ri|) for the
# convergence check.
function _site_update_apply_1d!(G::EPApprox, i, a::AV, qr::QuadRule, stein::Bool, damp::Float64, rmode::Symbol, robust_tol::Float64, qrc::Union{Nothing,QuadRule}=nothing) where AV<:AbstractVector
    # function barrier: G.state is abstractly typed (AbstractEPState field), so
    # the body is dispatched on the concrete state type — inside _hot1d! every
    # state access is statically typed and nothing boxes (perf_alloc.md §3)
    _hot1d!(G, i, a, G.state, qr, stein, damp, rmode, robust_tol, false, false, qrc)
end

# state-passing variant: when the caller already holds the state in a
# concretely-typed local (fit! → _fit_impl! barrier), the call below is a
# static dispatch and allocates nothing (perf_alloc.md §3)
function _site_update_apply_1d!(G::EPApprox, i, a::AV, st::ST, qr::QuadRule, stein::Bool, damp::Float64, rmode::Symbol, robust_tol::Float64, use_cache::Bool=false, qrc::Union{Nothing,QuadRule}=nothing) where {AV<:AbstractVector, ST<:AbstractEPState}
    _hot1d!(G, i, a, st, qr, stein, damp, rmode, robust_tol, use_cache, false, qrc)
end

function _hot1d!(G::EPApprox, i, a::AV, st::ST, qr::QuadRule, stein::Bool, damp::Float64, rmode::Symbol, robust_tol::Float64, use_cache::Bool=false, want_ess::Bool=false, qrc::Union{Nothing,QuadRule}=nothing) where {AV<:AbstractVector, ST<:AbstractEPState}
    δq, δr, lz, δs, sa2 = _hot1d_compute!(G, i, a, st, qr, stein, damp, rmode, robust_tol, use_cache, want_ess, nothing, false, qrc)
    _hot1d_apply!(G, i, a, st, δq, δr, lz, sa2, use_cache)
    return δs
end

# compute part of the rank-1 hot path: read-only w.r.t. the state and the
# marginal cache (safe to thread in cache mode); returns the damped proposal
function _hot1d_compute!(G::EPApprox, i, a::AV, st::ST, qr::QuadRule, stein::Bool, damp::Float64, rmode::Symbol, robust_tol::Float64, use_cache::Bool=false, want_ess::Bool=false, Sabuf=nothing, nosync::Bool=false, qrc::Union{Nothing,QuadRule}=nothing) where {AV<:AbstractVector, ST<:AbstractEPState}
    s = G.model.sites[i]
    ws = G.ws
    off = s.offset                   # η = a'x + off: tilted moments at cavity mean m+off, same variance
    if use_cache
        # cached-marginal mode (refresh > 0): the per-site marginal (m_i, s_i)
        # was computed at the last refresh — no solve per site, and the
        # quadrature reweights from the cached marginal to the current cavity
        sa2 = ws.marg_s[i]
        ma = ws.marg_m[i]
        Sa = ws.Sa                    # unused by the 6-arg apply in this mode
        if !(sa2 > 0) || !isfinite(sa2)
            G.logz[i] = 0.0
            G.logZi[i] = -Inf         # no cavity → no LOO normalizer (src/loo.jl)
            _mark_site_noop!(G, i)    # stale/singular marginal: silent no-op update
            return (zero(sa2), zero(sa2), zero(sa2), zero(sa2), zero(sa2))
        end
    else
    Sa = _Σa_into!(Sabuf === nothing ? ws.Sa : Sabuf, st, a)
    sa2 = dot(a, Sa)                 # cavity marginal variance s = a'Σa
    ma = dot(a, st.μ)                # cavity mean m = a'μ
    if !(sa2 > 0) || !isfinite(sa2)
        # Σ lost PD-ness in direction a (Woodbury drift). Serial: resync from Q
        # once, skip the site if still bad — never enter the cavity loop with
        # Si ≤ 0 (t_min would be negative and the halving loop would not
        # terminate). THREADED compute (mini-batch, nosync=true): a sync! would
        # race on the state — skip the site (no-op update) instead.
        if nosync
            # threaded batch compute: a sync! here would race — mark the site
            # (sa2 = -1) for a serial resync-and-retry by the sweep (below)
            G.logz[i] = 0.0
            G.logZi[i] = -Inf
            _mark_site_noop!(G, i)    # marked; the sweep resyncs and recomputes
            return (zero(sa2), zero(sa2), zero(sa2), zero(sa2), -1.0)
        end
        sync!(st)
        Sa = _Σa_into!(Sabuf === nothing ? G.ws.Sa : Sabuf, st, a)
        sa2 = dot(a, Sa)
        ma = dot(a, st.μ)
        if !(sa2 > 0) || !isfinite(sa2)
            G.logz[i] = 0.0
            G.logZi[i] = -Inf         # no cavity → no LOO normalizer (src/loo.jl)
            _mark_site_noop!(G, i)    # state lost PD in this direction: no-op
            return (zero(sa2), zero(sa2), zero(sa2), zero(sa2), -1.0)
        end
    end
    end
    qi = G.Qi[i][1, 1]; ri = G.ri[i][1]
    Si = 1 / sa2
    t_min = qi > 0 ? max(0.99 * Si / qi, 0.0) : 0.0
    t = 1.0
    Λc = Si - qi                     # power = 1: remove the full site
    while Λc <= 0 && t > t_min
        t /= 2
        Λc = Si - t * qi
    end
    λc = Si * ma - t * ri
    s2 = 1 / Λc
    m1 = s2 * λc
    # Quadrature nodes are remapped to the cavity (m1, s2) — free for GH rules
    # and strictly more accurate than reweighting fixed nodes at the cached
    # marginal g when the cavity is much narrower than g (dense-X GLM: SNIS
    # reweighting from g shifted the EP fixed point by O(1) in logml). The
    # cache saves the solve/matvec per site, not the node remapping.
    # quadrature-quality diagnostics of this update (DECONV_EP.md §5–§6): the
    # *_diag variant is the SAME computation as `_tilted_moments_scalar` (both
    # go through `_tm1_scalar_d`), it just keeps the node statistics — so this
    # costs 2 stores and no extra log_dens evals.
    ess = NaN
    from_nodes = false
    if rmode === :adaptive && !_has_analytic_rule(s.lik, 1.0) && degree(qr) <= 128
        # one-pass detector on the GH nodes (the node values are computed
        # anyway — the diagnostics cost ~nothing, no second quadrature)
        lzt, μt, σ2t, ess, amax, reff, grange = _tilted_moments_scalar_diag(s.lik, s.y, m1 + off, s2, qr, stein, 1.0)
        from_nodes = true
        if _gh_underresolved(ess, amax, reff, grange, degree(qr)) ||
           _shape_mismatch_1d(s.lik, s.y, m1 + off, s2, qrc, lzt, μt, σ2t, 1.0)
            # cheap adaptive ladder: quadgk / mode-centered grid / quadratic
            # moments — tens of log_dens evals instead of a 3201-node trap
            lzt, μt, σ2t = _adaptive_fallback_1d(s.lik, s.y, m1 + off, s2, 1.0)
            from_nodes = false         # the ladder replaced the node moments
        end
    else
        lzt, μt, σ2t, ess, amax, reff, grange = _tilted_moments_scalar_diag(s.lik, s.y, m1 + off, s2, qr, stein, 1.0)
        from_nodes = isfinite(ess)     # NaN ⇒ analytic rule, no nodes involved
        if rmode === :trap && !_has_analytic_rule(s.lik, 1.0) && moment_disagreement(s.lik, s.y, m1 + off, s2, qr) > robust_tol
            lzt, μt, σ2t, ess, amax, reff, grange = _tilted_moments_scalar_diag(s.lik, s.y, m1 + off, s2, trap_rule(8.0, 3201), stein, 1.0)
            from_nodes = isfinite(ess)
        end
    end
    _set_site_diag!(G, i, ess, lzt; from_nodes=from_nodes)
    # LOO (src/loo.jl): lzt is log Z_i = log ∫ f_i(η) N(η; m1+off, s2) dη — the
    # tilted normalizer against the FULL cavity (hot path runs at power=1; the
    # robust modes above already replaced lzt by the best computation when the
    # detector fired). Store it per site, refreshed on every sweep.
    G.logZi[i] = lzt
    if use_cache
        # diagnostic only (ess_min > 0): ESS of the SNIS reweighting c/g at the
        # cached marginal — low ESS flags a strong-site / stale-cache regime
        # (nodes and reference marginal are both shifted to η-space by off)
        ws.marg_ess[i] = want_ess ? _tilted_moments_scalar_rw(s.lik, s.y, m1 + off, s2, qr, ma + off, sa2, 1.0)[4] : NaN
    end
    Qp = 1 / σ2t; rp = Qp * (μt - off)   # ξ-space natural param (μt is the η-space tilted mean)
    dq = Qp - Λc; dr = rp - λc
    if s.lik isa TightConstraintLik
        # Gaussian kernel (src/intrinsic.jl): the inclusion–deletion update is
        # exact and cancellation-free in closed form — Qp − Λc = 1/σ² and
        # rp − λc = y/σ² identically (hot path has power = 1). Forming them as
        # differences of the ~1/σ² cavity quantities loses all precision at
        # σ ≲ 1e-7·scale; lz below keeps the cavity computation (evidence only).
        dq = 1 / s.lik.σ^2
        dr = s.y / s.lik.σ^2
    end
    lz = lzt + _logpart1(Λc, λc) - _logpart1(Qp, rp)
    isfinite(lz) || (lz = 0.0)
    δq = damp * (dq - qi)
    δr = damp * (dr - ri)
    return (δq, δr, lz, max(abs(dq - qi), abs(dr - ri)), sa2)
end

# apply a proposal computed by _hot1d_compute! (serial; per-site state writes).
# In cache mode on the dense/cholesky backends the apply is DEFERRED: only the
# site params (G.Qi, G.ri) change and (Q, r) are rebuilt from the sites at the
# next refresh — the PD pre-check runs against the cached s (O(1), same
# approx_check semantics as the sparse frozen factor).
function _hot1d_apply!(G::EPApprox, i, a::AV, st::ST, δq, δr, lz, sa2, use_cache::Bool=false) where {AV<:AbstractVector, ST<:AbstractEPState}
    if use_cache && !(st isa SparseState)
        isfinite(δq) || (δq = 0.0)
        isfinite(δr) || (δr = 0.0)
        if sa2 > 0 && isfinite(sa2)
            K = 1 + sa2*δq
            while (K <= 0 || abs(δr) > 1e12) && (abs(δq) > 1e-14 || abs(δr) > 1e12)
                δq /= 2; δr /= 2
                K = 1 + sa2*δq
            end
            (K > 0 && abs(δr) <= 1e12) || (δq = 0.0; δr = 0.0)
        else
            δq = 0.0; δr = 0.0
        end
        G.Qi[i][1, 1] += δq
        G.ri[i][1] += δr
        G.logz[i] = lz
        return
    end
    applied = apply_site!(st, a, δq, δr, G.ws.Sa, sa2)
    if applied === nothing
        G.logz[i] = lz
        return
    end
    δqa, δra = applied
    G.Qi[i][1, 1] += δqa
    G.ri[i][1] += δra
    G.logz[i] = lz
    return
end

# rank-d tilted moments with the robust=:adaptive detector + fallback ladder
# (or moments=:quadratic), normalized to a concrete (z, lz, μ, Σ) tuple, plus
# the node diagnostics (ess, nodes) of the rule used (DECONV_EP.md §5–§6).
# rmode=:adaptive: one-pass detector on the nodes already evaluated by
# _tilted_quad_diag (free — no second quadrature); when it fires
# (_gh_underresolved_d), recompute with the rank-d ladder
# (_adaptive_fallback_d: tilted mode by safeguarded Newton → mode-centered
# refined tensor trapezoid → Smolyak base=:trap → quadratic moments), with
# lz from the best computation. Analytic-rule likelihoods (GaussLik) never
# need it. rmode=:off/:trap: plain quadrature (legacy :trap is rank-1 only,
# unchanged).
#
# `nodes` reports whether the RETURNED moments come from the grid: false for
# moments=:quadratic, for a likelihood with a closed-form / bespoke rank-d rule
# (`_special_moment_rule` — those never touch nodes, so their ess is NaN), and
# after an adaptive fallback replaced the grid moments. Whenever the generic
# tensor / Smolyak quadrature IS the rule, the diagnostic variant
# `_tilted_quad_diag` is called instead of `tilted_moments`: the values are
# identical (`_tilted_quad` delegates to it) and the node statistics are free.
function _site_tilted_rankd(lik, y, m, S, qr::QuadRule, stein::Bool, power::Float64, rmode::Symbol, moments::Symbol,
                            qrc::Union{Nothing,QuadRule}=nothing)
    d = length(m)
    if moments === :quadratic
        t = _concrete_tm(cavity_quadratic_moments(lik, y, m, S; power=power))
        return (z=t.z, lz=t.lz, μ=t.μ, Σ=t.Σ, ess=NaN, nodes=false)
    end
    adaptive = rmode === :adaptive && !_has_analytic_rule(lik, power) && d <= 3
    if adaptive || !_special_moment_rule(lik)
        t = _tilted_quad_diag(Val(d), lik, y, m, S, qr, stein, power)
        if adaptive
            k1 = qr.grid === nothing ? length(qr.x) : length(qr.w)
            npts = qr.grid === nothing ? k1^d : length(qr.w)
            if _gh_underresolved_d(t.ess, t.amax, t.reff, t.grange, k1, npts, d) ||
               _shape_mismatch_d(lik, y, m, S, qrc, t.lz, t.μ, t.Σ, power)
                lz, μ, Σ = _adaptive_fallback_d(lik, y, m, S, power)
                return (z=exp(lz), lz=Float64(lz), μ=Vector{Float64}(μ), Σ=Matrix{Float64}(Σ),
                        ess=Float64(t.ess), nodes=false)
            end
        end
        return (z=Float64(t.z), lz=Float64(t.lz), μ=Vector{Float64}(t.μ),
                Σ=Matrix{Float64}(t.Σ), ess=Float64(t.ess), nodes=true)
    end
    t = _concrete_tm(tilted_moments(lik, y, m, S, qr, stein=stein, power=power))
    (z=t.z, lz=t.lz, μ=t.μ, Σ=t.Σ, ess=NaN, nodes=false)
end

function site_update(G::EPApprox, i, qr::QuadRule; stein::Bool=false, power::Float64=1.0, robust::Union{Bool,Symbol}=false, robust_tol::Float64=1e-6, moments::Symbol=:quadrature)
    rmode = _robust_mode(robust)
    if size(G.model.sites[i].A, 1) == 1
        return _site_update_1d(G, i, qr, stein, power, rmode, robust_tol, moments,
                               _qrc_at(G.ws, i, Val(true)))
    end
    s = G.model.sites[i]
    off = s.offset                   # η = A*x + off: tilted moments at cavity mean m+off (same variance)
    cv = cavity(G, i, power)
    tm = _site_tilted_rankd(s.lik, s.y, cv.m .+ off, cv.S, qr, stein, power, rmode, moments,
                            _qrd_at(G.ws, i, Val(false)))
    z, lzt, μt, Σt = tm.z, tm.lz, tm.μ, tm.Σ
    if !isfinite(lzt) || !all(isfinite, μt) || !all(isfinite, Σt) || !all(isfinite, cv.m) || !all(isfinite, cv.S)
        # degenerate quadrature / drifted state: no-op site update (dQ = dr = 0,
        # lz = 0) instead of poisoning Q with garbage natural parameters
        d = size(s.A, 1)
        G.logZi[i] = lzt           # degenerate LOO normalizer (-Inf/NaN), src/loo.jl
        _set_site_diag!(G, i, tm.ess, lzt; from_nodes=false)   # counted as a no-op
        return (dQ=zeros(d, d), dr=zeros(d), lz=0.0)
    end
    _set_site_diag!(G, i, tm.ess, lzt; from_nodes=tm.nodes)
    Qp = pd_inv(Symmetric(Σt))
    rp = Qp * (μt .- off)            # ξ-space natural param (μt is the η-space tilted mean)
    Λc = pd_inv(Symmetric(cv.S))
    λc = Λc * cv.m
    if s.lik isa TightConstraintLik
        # cancellation-free closed form for the Gaussian constraint kernel
        # (rank-d, see _hot1d_compute!): Qp − Λc = power/σ²·I, rp − λc = power·y/σ²
        d = size(s.A, 1)
        dQ = (power / s.lik.σ^2) * Matrix{Float64}(I, d, d)
        dr = power .* Vector{Float64}(s.y) ./ s.lik.σ^2
    else
        dQ = Qp - Λc
        dr = rp - λc
    end
    # evidence term: always computed with the true factor against the full
    # cavity (power=1), so log_ml estimates the evidence of the unchanged
    # target even under fractional EP
    if power == 1.0
        lz = lzt + safe_log_partition(Λc, λc) - safe_log_partition(Qp, rp)
    else
        cv1 = cavity(G, i, 1.0)
        _, lzt1, μt1, Σt1 = _site_tilted_rankd(s.lik, s.y, cv1.m .+ off, cv1.S, qr, stein, 1.0, rmode, :quadrature,
                                              _qrd_at(G.ws, i, Val(false)))
        Qp1 = pd_inv(Symmetric(Σt1))
        rp1 = Qp1 * (μt1 .- off)
        Λc1 = pd_inv(Symmetric(cv1.S))
        λc1 = Λc1 * cv1.m
        lz = lzt1 + safe_log_partition(Λc1, λc1) - safe_log_partition(Qp1, rp1)
    end
    # robust evidence term (pois_stability.md §5d): if the quadrature fell back
    # (lzt = -Inf) or the safe_log_partition difference cancels catastrophically,
    # don't write -Inf/NaN into logz — fall back to 0 (no-op site update)
    isfinite(lz) || (lz = 0.0)
    # LOO (src/loo.jl): store the tilted log-normalizer against the FULL
    # (power=1) cavity — log Z_i (lzt at power=1, or the full-cavity lzt1
    # recomputed for the evidence term under fractional EP)
    G.logZi[i] = power == 1.0 ? lzt : lzt1
    (dQ=dQ, dr=dr, lz=lz)
end

# Apply a batch of rank-1 proposals (ups[k] for sites b0..b1) to the state.
# DenseState + uniform rank-1 sites + blen ≥ 8: ONE fused rank-B Woodbury
# apply (apply_sites!, O(p²) traffic on Σ/Q instead of O(B p²) for B gers),
# with fallback to per-site update_site! (PD backtracking) when the combined
# K is not PD. Other backends: per-site applies (CholeskyState's
# lowrankupdate! is rank-1 only; SparseState refactors once per batch already).
function _apply_batch!(G::EPApprox, st::DenseState, avs, b0::Int, b1::Int, ups, damp::Float64, powers::Vector{Float64})
    blen = b1 - b0 + 1
    if avs !== nothing && blen >= 8
        p = dim(st)
        w = _fit_batchws!(G.ws.bws, p, blen)          # reuse per-batch buffers
        A = view(w.A, :, 1:blen)                      # columns = site rows a_i
        δq = view(w.δq, 1:blen)
        δr = view(w.δr, 1:blen)
        for k in 1:blen
            i = b0 + k - 1
            A[:, k] .= avs[i]
            pw = powers[i]
            δq[k] = damp * (ups[k].dQ[1, 1] - pw * G.Qi[i][1, 1])
            δr[k] = damp * (ups[k].dr[1] - pw * G.ri[i][1])
        end
        applied = apply_sites!(st, A, δq, δr; w=w)
        if applied !== nothing
            δqa, δra = applied
            for k in 1:blen
                i = b0 + k - 1
                G.Qi[i][1, 1] += δqa[k]
                G.ri[i][1] += δra[k]
                G.logz[i] = ups[k].lz
            end
            return
        end
    end
    for k in 1:blen
        i = b0 + k - 1
        update_site!(G, i, ups[k].dQ, ups[k].dr, ups[k].lz, damp, powers[i])
    end
    return
end

# Apply a batch of HOT-path proposals (hups[k] from _hot1d_compute!, already
# DAMPED: δq = damp·(dq − qi) — do not damp again). DenseState + blen ≥ 8:
# the same fused rank-B apply_sites! as _apply_batch!; fallback per site via
# the sequential hot-path apply (_hot1d_apply!, PD halving inside). Other
# backends: per-site applies.
function _apply_batch_hot!(G::EPApprox, st::DenseState, avs, b0::Int, b1::Int, hups)
    blen = b1 - b0 + 1
    if blen >= 8
        p = dim(st)
        w = _fit_batchws!(G.ws.bws, p, blen)
        A = view(w.A, :, 1:blen)
        δq = view(w.δq, 1:blen)
        δr = view(w.δr, 1:blen)
        for k in 1:blen
            i = b0 + k - 1
            A[:, k] .= avs[i]
            δq[k] = hups[k].δq
            δr[k] = hups[k].δr
        end
        applied = apply_sites!(st, A, δq, δr; w=w)
        if applied !== nothing
            δqa, δra = applied
            for k in 1:blen
                i = b0 + k - 1
                G.Qi[i][1, 1] += δqa[k]
                G.ri[i][1] += δra[k]
                G.logz[i] = hups[k].lz
            end
            return
        end
    end
    for k in 1:blen
        i = b0 + k - 1
        # refill the SHARED Σa buffer for this site: the batch compute used the
        # per-thread Sas buffer, so G.ws.Sa is stale here (the sequential hot
        # path relies on it having been just filled by _hot1d_compute!)
        _Σa_into!(G.ws.Sa, st, avs[i])
        _hot1d_apply!(G, i, avs[i], st, hups[k].δq, hups[k].δr, hups[k].lz, hups[k].sa2, false)
    end
    return
end

function _apply_batch_hot!(G::EPApprox, st::AbstractEPState, avs, b0::Int, b1::Int, hups)
    for k in 1:(b1 - b0 + 1)
        i = b0 + k - 1
        _Σa_into!(G.ws.Sa, st, avs[i])   # stale in the batch path (see above)
        _hot1d_apply!(G, i, avs[i], st, hups[k].δq, hups[k].δr, hups[k].lz, hups[k].sa2, false)
    end
    return
end

function _apply_batch!(G::EPApprox, st::AbstractEPState, avs, b0::Int, b1::Int, ups, damp::Float64, powers::Vector{Float64})
    for k in 1:(b1 - b0 + 1)
        i = b0 + k - 1
        update_site!(G, i, ups[k].dQ, ups[k].dr, ups[k].lz, damp, powers[i])
    end
    return
end

function update_site!(G::EPApprox, i, dQ, dr, lz, α=1.0, power::Float64=1.0)
    A = G.model.sites[i].A
    if size(A, 1) == 1                        # rank-1 fast path: scalar ger! update
        δq = α * (dQ[1, 1] - power * G.Qi[i][1, 1])
        δr = α * (dr[1] - power * G.ri[i][1])
        applied = apply_site!(G.state, _rowvec(A), δq, δr)
        if applied === nothing
            G.logz[i] = lz
            return
        end
        δqa, δra = applied
        G.Qi[i][1, 1] += δqa
        G.ri[i][1] += δra
        G.logz[i] = lz
        return
    end
    # dQ, dr are the proposed new absolute site natural params (tilted minus
    # fractional cavity). Fractional EP (Seeger 2008, Sec. 3.5) updates the
    # site by the convex combination  Q_i ← (1-power) Q_i + dQ,  i.e. the
    # applied change is δ = α (dQ - power·Q_i); the target is unchanged —
    # for Gaussian factors the fixed point is the exact factor for any power.
    δQ = α .* (dQ .- power .* G.Qi[i])
    δr = α .* (dr .- power .* G.ri[i])
    # rank-d Woodbury update of the state (PD backtracking inside apply_site!);
    # returns the applied δ, or nothing if the update was skipped
    applied = apply_site!(G.state, A, δQ, δr)
    if applied === nothing
        G.logz[i] = lz
        return
    end
    δQa, δra = applied
    G.Qi[i] .+= δQa
    G.ri[i] .+= δra
    G.logz[i] = lz
    return
end

"""
    fit!(G::EPApprox; qr=QuadRule(20), maxcycles=50, tol=1e-6, damp=1.0,
         stein=false, parallel=false, power=1.0, resync=10, robust=false,
         robust_tol=1e-6, crit=:rel, refresh=1, ess_min=0.0, batch=0,
         moments=:quadrature, init=:parallel, verbose=true)

Run expectation propagation on `G` in place until convergence (or
`maxcycles`), and return `G`. Same keyword semantics as [`ep`](@ref):
`damp` ∈ (0,1] damps the site updates, `parallel=true` uses damped Jacobi
(parallel) updates — equivalent to `batch=n` (full mini-batch), `stein=true`
uses Stein/autodiff moments for rank-1
sites, `power=α` is fractional EP (target unchanged) with α either a scalar
(all sites) or a per-site `AbstractVector{<:Real}` of length `nsites` — the
cavity removes the fraction αᵢ of site i, the tilted moments use `f_i^{αᵢ}`
and the site is recombined as `Qᵢ ← (1-αᵢ)Qᵢ + dQᵢ`; `log_ml` stays the honest
evidence of the unchanged target (the tilted normalizer is recomputed against
the full power-1 cavity, per site). With a vector, the fused `power == 1` hot
path is used only when every αᵢ = 1, `resync` is the
*maximum* interval (in cycles) between exact state resyncs from `Q` (Woodbury
drift; on the dense backend an adaptive ΣQ = I probe resyncs earlier when the
drift monitor fires), `qr` is the per-site quadrature rule: a single
`QuadRule` (all sites) or a `Dict{Int,QuadRule}` keyed by site rank, with the
reserved key `0` as the fallback rule — see [`ep`](@ref). `robust` selects
the robust integration mode for quadrature sites, rank 1 and rank d = 2, 3
alike (see [`ep`](@ref)):
`false`/`:off` = none (default), `true`/`:trap` = recompute with
`trap_rule(8,3201)` when `moment_disagreement` against `qr` exceeds
`robust_tol` (rank-1 legacy), `:adaptive` = free one-pass detector on the
quadrature nodes (`_gh_underresolved` / `_gh_underresolved_d`) + cheap
fallback ladder (`_adaptive_fallback_1d` / `_adaptive_fallback_d`:
adaptive quadgk / mode-centered 65-node grid / quadratic moments rank 1;
safeguarded-Newton mode / mode-centered refined tensor trapezoid / Smolyak
base=:trap / quadratic moments rank d — tens-to-hundreds of evals instead of
3201 or 401² nodes; `lz` from the best computation keeps `log_ml` honest). `moments=:quadratic` uses the quadratic site moments
(`cavity_quadratic_moments`, src/moments.jl): each site update matches
the Gaussian of the 2nd-order Taylor expansion of the log-tilted density at
the cavity mean — site precision `−α·∇²log fᵢ(m)` plus a gradient shift, a
quasi-Newton update — instead of the exact tilted moments (rank 1 and
rank d = 2, 3 alike). Exact on Gaussian
targets, useful for debugging and as an initialisation (the cached-marginal
mode is disabled in this mode). `init` re-initialises the site parameters of
`G` BEFORE the loop (see [`ep`](@ref) for the heuristics): `init=:parallel`
(the default) is a no-op — the sites keep the initialisation the `EPApprox`
constructor applied, so the default `fit!` is bit-identical to previous
versions — while `init=:zero` / `init=:quadratic` reset the state to the base
measure and run one init pass with that heuristic, so `fit!(G; init=X)` on a
fresh `EPApprox(M)` is equivalent to `ep(M; init=X)`. Convergence is measured
on both the mean and the site natural parameters. `verbose=true` (default)
prints a one-line
convergence summary (cycles run, final δ, tol, crit, sweep mode) after the
loop; the non-convergence warning is always printed, regardless of
`verbose`.
"""
function fit!(G::EPApprox; qr=QuadRule(20), maxcycles=50, tol=1e-6, damp=1.0, stein::Bool=false, parallel::Bool=false, power=1.0, resync::Int=10, robust::Union{Bool,Symbol}=false, robust_tol::Float64=1e-6, crit::Symbol=:rel, refresh::Int=1, ess_min::Float64=0.0, batch::Int=0, moments::Symbol=:quadrature, init::Symbol=:parallel, guard::Union{Bool,Symbol}=:auto, verbose::Bool=true)
    # re-init hook (no-op for the default init=:parallel — bit-identical to
    # previous versions, which never touched the sites in fit!)
    _reinit_sites!(G; init=init, qr=qr, stein=stein, power=power, moments=moments)
    # function barrier on the concrete state type: ONE dynamic dispatch per
    # fit! call instead of one per site — inside _fit_impl! the state local is
    # statically typed, so the hot path allocates nothing per site
    # (perf_alloc.md §3)
    return _fit_impl!(G, G.state; qr=qr, maxcycles=maxcycles, tol=tol, damp=damp, stein=stein, parallel=parallel, power=power, resync=resync, rmode=_robust_mode(robust), robust_tol=robust_tol, crit=crit, refresh=refresh, ess_min=ess_min, batch=batch, moments=moments, guard=_guard_mode(guard), verbose=verbose)
end

# Fill the per-site marginal cache (m_i, s_i) = (a_i'μ, a_i'Σa_i) from the
# current (fresh, unfrozen) factor — n solves, threaded with per-thread buffers.
function _fill_marg_cache!(ws::EPWorkspace{T}, st::AbstractEPState, avs) where T
    n = length(avs)
    p = dim(st)
    nth = Threads.nthreads()
    bufs = [zeros(T, p) for _ in 1:nth]
    Threads.@threads for i in 1:n
        b = bufs[mod1(Threads.threadid(), nth)]   # threadid can exceed nthreads()
        Sa = _Σa_into!(b, st, avs[i])
        ws.marg_s[i] = dot(avs[i], Sa)
        ws.marg_m[i] = dot(avs[i], st.μ)
    end
    return ws
end

# Rebuild the state's (Q, r) from the model base measure and the current site
# natural parameters: Q = τ·Q0 + Σᵢ qᵢ aᵢaᵢ', r = r0 + Σᵢ rᵢ aᵢ. Used by the
# cached-marginal mode on the dense/cholesky backends, where the sweep applies
# are deferred (only G.Qi/G.ri change) — the state is rebuilt and refactorized
# once per refresh. O(n·p²) per refresh, threadable fill follows.
function _rebuild_state_from_sites!(st::DenseState, G::EPApprox, avs)
    M = G.model
    copyto!(st.Q, st.τ .* M.Q0)
    copyto!(st.r, M.r0)
    for i in eachindex(avs)
        qi = G.Qi[i][1, 1]; ri = G.ri[i][1]
        (qi == 0 && ri == 0) && continue
        a = avs[i]
        if a isa AbstractSparseVector
            nz = nonzeros(a); idx = rowvals(a)
            if length(nz) == 1                    # unary site: O(1) diagonal update
                j = idx[1]
                st.Q[j, j] += qi * nz[1]^2
                st.r[j] += ri * nz[1]
            else
                ad = Vector(a)
                BLAS.ger!(qi, ad, ad, st.Q)
                st.r .+= ri .* ad
            end
        else
            BLAS.ger!(qi, a, a, st.Q)
            st.r .+= ri .* a
        end
    end
    sync!(st)
    return st
end

function _rebuild_state_from_sites!(st::CholeskyState, G::EPApprox, avs)
    M = G.model
    Q = Matrix{Float64}(st.τ .* M.Q0)
    r = Vector{Float64}(M.r0)
    for i in eachindex(avs)
        qi = G.Qi[i][1, 1]; ri = G.ri[i][1]
        (qi == 0 && ri == 0) && continue
        a = avs[i]
        if a isa AbstractSparseVector
            nz = nonzeros(a); idx = rowvals(a)
            if length(nz) == 1
                j = idx[1]
                Q[j, j] += qi * nz[1]^2
                r[j] += ri * nz[1]
            else
                ad = Vector(a)
                BLAS.ger!(qi, ad, ad, Q)
                r .+= ri .* ad
            end
        else
            BLAS.ger!(qi, a, a, Q)
            r .+= ri .* a
        end
    end
    # PD fallback: escalate a diagonal ridge if the accumulated sites lost PD
    # (per-site K checks make this rare; same spirit as _sparse_ldlt's shift)
    sh = 0.0
    scale = max(1.0, maximum(abs, diag(Q)))
    while true
        try
            reset!(st, sh > 0 ? Q + sh*I : Q, r)
            break
        catch
            sh = sh == 0.0 ? 1e-10*scale : 10*sh
            sh > 2*length(r)*scale && error("CholeskyState: could not factor rebuilt Q even with ridge")
        end
    end
    return st
end

# ===========================================================================
# fit! driver: normalize the sweep mode, then dispatch to one of two loops —
#   _fit_sweep_loop!   sequential (batch=0) or mini-batch (batch>0) sweeps
#   _fit_cached_loop!  EXPERIMENTAL cached-marginal loop (full sweeps only,
#                      refresh/ess_min; no measured gains yet — keep separate)
# The per-cycle state maintenance is dispatched on the state type
# (_pre_sweep!, _batch_pre!/_batch_post!, _fold_sweep!) so the loops contain
# no `st isa SparseState` conditionals.
# ===========================================================================

# Precompute the site row views once per fit! when all sites are rank-1 with a
# uniform A type (concrete eltype) — avoids a ~96 B view allocation per site
# per cycle in the hot path (perf_alloc.md §3). Falls back to per-site views.
function _site_row_views(G::EPApprox)
    all(s -> size(s.A, 1) == 1, G.model.sites) || return nothing
    cand = [_rowvec(s.A) for s in G.model.sites]
    return isconcretetype(eltype(cand)) ? cand : nothing
end

# Sweep-mode normalization — a single block-sweep engine parameterized by the
# batch size B: batch=1 is exactly sequential Gauss-Seidel (routed to the fused
# sequential hot path), parallel=true is exactly full Jacobi, i.e. B = n.
function _normalize_sweep(batch::Int, parallel::Bool, n::Int)
    batch == 1 && return (0, false)
    (parallel && batch == 0) && (batch = n)
    return (batch, batch >= n)
end

_cache_eligible(st::AbstractEPState) =
    st isa SparseState || st isa DenseState || st isa CholeskyState

# --- adaptive Woodbury-drift monitor (DenseState) -------------------------
# Between resyncs DenseState maintains Σ by rank-1/rank-B Woodbury updates;
# the downdates are cancellation-prone and Σ drifts from Q⁻¹. Drift is
# DANGEROUS, not just inaccurate: the PD halving in apply_site! validates
# K = 1 + δq·a'Σa against Σ, a valid PD test for Q only when Σ ≈ Q⁻¹ — with a
# drifted Σ a downdate can pass the guard and still push Q indefinite
# (cascade → PosDefException in sync!). So instead of a blind every-`resync`
# schedule, probe the exact identity ΣQ = I on two pseudo-random columns of Q
# each cycle plus one μ-consistency check (exact μ = Σr; the incremental O(p)
# per-site μ update drifts in the same way). Each probe is one p² gemv, ~1/n of
# a cycle's apply traffic; healthy well-conditioned runs measure ≤1e-10 between
# resyncs. `resync` remains as a BACKSTOP (maximum interval): worst case = the
# old fixed-cadence behaviour.
# CholeskyState probes the FACTOR against the exact Q = τ·Q0 + ΣᵢAᵢ'QᵢAᵢ (the
# site natural params are exact accumulators, so Q_exact is known): the exact
# identity LL'·Q_exact = I (see _drift_residual below). Its sync! only
# re-factorizes the factor's own product — it never re-anchors the factor to
# Q_exact — so on fire the repair is the REBUILD from sites, not sync!.
const _DRIFT_TOL = 1e-8      # absolute floor (healthy well-conditioned states)
const _DRIFT_FACTOR = 100.0  # fire when the residual jumps 100× above its level

# NB: the ΣQ residual floor is NOT absolute — on ill-conditioned states it is
# ~ε·κ(Q)·√p by construction (an EXACT Σ = inv(Q) still probes O(ε·κ); e.g. the
# spike-slab all-included fixed point, κ ~ 1e20+, or weak-τ near-singular
# bases), and κ GROWS during a fit, so no static threshold can separate drift
# from conditioning. The trigger is therefore RELATIVE with a running floor:
# ws.drift0 tracks max(residual) since the last exact sync (so a rising κ is
# absorbed into the floor), and the probe fires only when the residual jumps
# _DRIFT_FACTOR× above that level — ACUTE corruption (e.g. a broken fused
# apply corrupting Σ by O(1) in one batch, the batch=64 mini-batch bug), not
# slow creep, which the `resync` backstop handles (and which would otherwise
# fire spurious exact resyncs that derail fragile trajectories like the
# spike-slab spurious fixed point).

# deterministic decorrelated probe indices (no RNG state → reproducible fits)
_drift_idx(c::Int, j::Int, p::Int) = 1 + mod(6629 * c + 9473 * j, p)

# max probe residual (dimensionless): two ΣQ = I column residuals (the FULL
# column, not just the diagonal entry — same gemv, strictly more information)
# and the relative μ inconsistency ‖Σr − μ‖/‖Σr‖ (exact μ = Σr)
function _drift_residual(st::DenseState, G::EPApprox, avs, ws::EPWorkspace, c::Int)
    p = length(st.μ)
    p == 0 && return 0.0
    buf = ws.Sa                   # scratch (recomputed per site in the sweeps)
    res = 0.0
    for j in 1:2
        i = _drift_idx(c, j, p)
        mul!(buf, st.Σ, view(st.Q, :, i))
        s = 0.0
        @inbounds for k in eachindex(buf)
            d = buf[k] - (k == i ? 1.0 : 0.0)
            s += d * d
        end
        res = max(res, sqrt(s))
    end
    mul!(buf, st.Σ, st.r)
    s = 0.0
    @inbounds for k in eachindex(buf)
        d = buf[k] - st.μ[k]
        s += d * d
    end
    return max(res, sqrt(s) / max(norm(buf), 1e-300))
end

# CholeskyState: the maintained factor drifts from the EXACT
# Q = τ·Q0 + Σᵢ Aᵢ'QᵢAᵢ through cholupdate/downdate roundoff — drift that
# sync! (a re-factorization of the factor's own product) never repairs. The
# probe compares the factor's action against the exact action on one probe
# column (LL'·Q_exact = I exactly):
#   Q_F eⱼ = L·(L'eⱼ)   vs   Q_exact eⱼ = τQ0eⱼ + Σᵢ qᵢaᵢ(aᵢ'eⱼ)
# — two triangular matvecs + one Q0 matvec + the site sum: p² + p² + 2np
# flops, ≈ 1/n + 1/p of a cycle. (μ needs no probe: it is recomputed from the
# factor on every apply.) Relative residual; rank-d models (avs === nothing)
# keep the plain cadence — the site-sum rebuild is rank-1 only.
function _drift_residual(st::CholeskyState, G::EPApprox, avs, ws::EPWorkspace, c::Int)
    (avs === nothing) && return 0.0
    p = length(st.μ)
    p == 0 && return 0.0
    j = _drift_idx(c, 1, p)
    t = ws.Sa                       # scratch: L'eⱼ (recomputed per site later)
    qFv = similar(t, p); qev = similar(t, p)
    v = zeros(p); v[j] = 1.0
    mul!(t, adjoint(st.C.L), v)      # t = L'eⱼ (triangular matvec)
    mul!(qFv, st.C.L, t)             # qFv = L(L'eⱼ) = Q_F eⱼ
    mul!(qev, G.model.Q0, v)         # exact base action ...
    qev .*= st.τ
    for i in eachindex(avs)
        qi = G.Qi[i][1, 1]
        qi == 0 && continue
        a = avs[i]
        av = dot(a, v)
        qev .+= (qi * av) .* a       # ... + Σᵢ qᵢaᵢ(aᵢ'eⱼ)
    end
    s = 0.0
    @inbounds for k in eachindex(qFv)
        d = qFv[k] - qev[k]
        s += d * d
    end
    return sqrt(s) / max(maximum(abs, qFv), maximum(abs, qev), 1e-300)
end

# --- cycle-level state-health guard (DECONV_EP.md §7) ----------------------
# On genuinely nasty models (hard walls, sharp deconvolution ladders) a single
# undamped sweep can walk the state through values the Woodbury/Cholesky
# bookkeeping cannot survive: the marginal variances a'Σa go negative (the
# state lost PD in a site direction, the site update silently becomes a no-op)
# or the magnitude runs away (δ ~ 1e16, |μ| ~ 1e29 with the site parameters
# still small — the state is finite but meaningless). EP then either recovers
# by luck or produces garbage, silently. The guard makes that visible and
# recoverable:
#
#   * at the START of a cycle the site natural parameters (Qi, ri, logz, logZi)
#     are snapshotted — the sites are the EXACT accumulators of Q, r, so this is
#     all the state we need to rebuild from (O(Σ d²) = O(p) for rank-1 sites);
#   * a sweep is left UNTOUCHED and costs nothing extra while the state is fine
#     (the health probe is an O(p) scan of the maintained μ / diag Σ);
#   * when the probe fires, the cycle is REJECTED: the site parameters are
#     rolled back to the snapshot, the state is rebuilt exactly from them
#     (Q = τ·Q0 + Σᵢ Aᵢ'QᵢAᵢ, r = r0 + Σᵢ Aᵢ'rᵢ) and the cycle is retried with
#     HALF the damping (down to `_HEALTH_DAMP_MIN`) — the same
#     roll-back-and-retry style as the degenerate-cavity resync in
#     `_hot1d_compute!` / `_sweep_batch!`, at cycle granularity;
#   * after `_HEALTH_MAXRETRY` rejections in one cycle, or once the per-fit
#     budget `max(2, maxcycles ÷ 4)` is spent, the guard DISABLES itself and
#     the fit continues exactly as the legacy code would (so a fit that used to
#     recover by soldiering on still gets its chance) — with `G.nreject` ⇒ 0
#     nothing of this ever ran.
const _HEALTH_MAXRETRY = 2      # rejected attempts per cycle (before giving up on it)
const _HEALTH_DAMP_MIN = 1e-3   # damping floor for the retries
const _HEALTH_MU_GROWTH = 1e15  # |μ| runaway: × the fit's own reference magnitude
const _HEALTH_VAR_GROWTH = 1e20 # diag Σ runaway: × the fit's own reference variance

# Runaway REFERENCE of a fit: the magnitude the state legitimately lives at.
# Scale-free by construction (every model has its own — the latte instances sit
# at |μ| ~ 1e17), from the pieces that are cheap and backend-generic:
#   * |μ| and diag Σ of the state at fit start (diag Σ only on the dense backend),
#   * the posterior sd cache `ws.sd` (sqrt(diag Σ), fresh at fit entry for
#     crit=:rel — and 1s otherwise),
#   * the base-measure scale sqrt(p / min diag Q0) (an upper bound on the prior
#     sd in the weakest direction), which keeps `init=:zero` — a fit that starts
#     at μ = 0 — from looking like a runaway on its very first cycle.
# `Inf` for a singular (intrinsic) Q0: the guard then only sees finiteness / PD
# failures there, which is the safe direction.
function _health_reference(G::EPApprox, st::AbstractEPState, ws::EPWorkspace)
    μs, vs = _state_scale(st)
    sd = 0.0
    @inbounds for v in ws.sd
        (isfinite(v) && v > sd) && (sd = v)
    end
    q0min = Inf
    for v in diag(G.model.Q0)
        (v > 0 && v < q0min) && (q0min = v)
    end
    base = (isfinite(q0min) && q0min > 0) ? sqrt(dim(st) / q0min) : Inf
    refμ = max(μs, sd, base, 1e-8)
    refvar = max(vs, refμ^2, 1e-8)
    return refμ, refvar
end

# magnitude scale of the state, O(p): (max |μ|, max diag Σ). The variance part
# is only maintained on the dense backend (Σ is explicit there); the other
# backends report 0, i.e. only the mean runaway is checked.
function _state_scale(st::DenseState)
    μs = 0.0; vs = 0.0
    @inbounds for i in eachindex(st.μ)
        a = abs(st.μ[i]); a > μs && (μs = a)
        v = abs(st.Σ[i, i]); v > vs && (vs = v)
    end
    return (μs, vs)
end
function _state_scale(st::AbstractEPState)
    μs = 0.0
    @inbounds for i in eachindex(st.μ)
        a = abs(st.μ[i]); a > μs && (μs = a)
    end
    return (μs, 0.0)
end

# Is the state after a sweep still usable? O(p), no factorization, no solve.
# Only UNAMBIGUOUS corruption rejects a cycle:
#   :ok        — healthy (the sweep's work is kept)
#   :nonfinite — non-finite residual / logdet Q / μ / diag Σ
#   :runaway   — |μ| or diag Σ grew past `_HEALTH_MU_GROWTH` × the model's own
#                reference magnitude (the δ ~ 1e16 explosion class of
#                DECONV_EP.md §7 — deliberately lax, so pathological-but-intended
#                trajectories such as the spurious all-included spike-and-slab
#                collapse, whose |μ| ~ 1e12 is *documented* behaviour, are not
#                touched: they reach their fixed point as before)
# Weaker symptoms that the package already handles elsewhere deliberately do NOT
# reject a cycle: a cavity a'Σa ≤ 0 (→ the site becomes a counted no-op, see
# `G.site_degenerate` / `ndegenerate`) and a roundoff-negative diag(Σ) (→ clamped
# in `_post_sd!`, and `safe_se` reports NaN) — rejecting those would rewrite the
# trajectory of ill-conditioned-but-converging fits (measured: the spike-slab
# collapse of test/spikeslab_spurious.jl, κ(Q) ~ 1e20 by design).
function _state_health(G::EPApprox, st::AbstractEPState, ws::EPWorkspace{T}, δ::Real,
                       refμ::Real, refvar::Real; strict::Bool=true) where T
    isfinite(δ) || return :nonfinite
    _sites_finite(G) || return :nonfinite       # the sites are the source of truth
    strict || return :ok                        # non-finite states only
    μs, vs = _state_scale(st)
    μs > _HEALTH_MU_GROWTH * refμ && return :runaway
    vs > _HEALTH_VAR_GROWTH * refvar && return :runaway
    return :ok
end

# guard level: false/:off → no guard, true/:auto → reject on genuinely broken
# (non-finite) states, :strict → also reject a finite-but-runaway magnitude.
# `:auto` is the default because documented trajectories legitimately pass through
# astronomically large finite states: the spurious all-included spike-and-slab
# collapse (test/spikeslab_spurious.jl) visits |μ| ~ 1e23 before it settles, and
# only `:auto` keeps that (pre-existing, documented) behaviour bit-identical.
_guard_mode(g::Bool) = g ? :auto : :off
function _guard_mode(g::Symbol)
    g === :off || g === :auto || g === :strict ||
        throw(ArgumentError("guard must be a Bool or one of :off, :auto, :strict (got :$g)"))
    return g
end

# Are the site natural parameters still finite? They are the exact accumulators of
# (Q, r) — a non-finite Qi/ri means the approximation cannot be trusted at all,
# whereas a transient non-finite μ / Σ (huge but PD states, elided and rebuilt by
# the state backends) is a regime the package already handles and even documents
# (the spurious all-included spike-and-slab collapse, test/spikeslab_spurious.jl,
# runs through it and recovers). O(Σ d²) = O(p) for rank-1 sites.
function _sites_finite(G::EPApprox)
    @inbounds for i in eachindex(G.Qi)
        all(isfinite, G.Qi[i]) || return false
        all(isfinite, G.ri[i]) || return false
    end
    return true
end

# Cycle-start snapshot of the site parameters (the exact Q, r accumulators).
# Grows the workspace buffers once; O(Σ d²) per cycle afterwards.
function _snapshot_sites!(ws::EPWorkspace{T}, G::EPApprox) where T
    n = nsites(G)
    if length(ws.snapQi) < n
        resize!(ws.snapQi, n)
        resize!(ws.snapRi, n)
        for i in 1:n
            ws.snapQi[i] = similar(G.Qi[i])
            ws.snapRi[i] = similar(G.ri[i])
        end
    end
    length(ws.snaplogz) < n && (resize!(ws.snaplogz, n); resize!(ws.snaplogZi, n))
    @inbounds for i in 1:n
        copyto!(ws.snapQi[i], G.Qi[i])
        copyto!(ws.snapRi[i], G.ri[i])
    end
    copyto!(ws.snaplogz, G.logz)
    copyto!(ws.snaplogZi, G.logZi)
    return nothing
end

# roll the site parameters back to the cycle-start snapshot
function _restore_sites!(ws::EPWorkspace, G::EPApprox)
    n = nsites(G)
    @inbounds for i in 1:n
        copyto!(G.Qi[i], ws.snapQi[i])
        copyto!(G.ri[i], ws.snapRi[i])
    end
    copyto!(G.logz, ws.snaplogz)
    copyto!(G.logZi, ws.snaplogZi)
    return nothing
end

# Rebuild the state EXACTLY from the base measure and the site natural
# parameters — `rebuild!(G)` (src/regpath.jl: Q = τ·Q0 + A'Q_bd·A, r = r0 + A'r
# in stacked matmul form, all ranks and backends). That is the rollback target of
# a rejected cycle: the sites are the exact accumulators of Q and r, so this
# restores the cycle-start state to roundoff. Only runs on a rejection —
# O(n·p²) dense / one SuiteSparse matmul chain sparse.
_resync_from_sites!(st::AbstractEPState, G::EPApprox) = rebuild!(G)

# --- per-cycle state maintenance, dispatched on the state type -------------
# Generic (non-cache) backends: resync Σ = Q⁻¹, μ = Σr, logdetQ from Q every
# `resync` cycles (Woodbury drift; the PD backtracking in apply_site! is only
# valid when Σ ≈ Q⁻¹).
function _pre_sweep!(st::AbstractEPState, G, ws, avs, use_cache::Bool, refresh_now::Bool, c::Int, resync::Int)
    (!use_cache && c % resync == 0) && sync!(st)
    return nothing
end

# SparseState, cached mode: refactor once per refresh and freeze the factor
# for the whole sweep (one refactorization + n solves per refresh instead of
# n refactorizations); with refresh > 1 the factor and marginals stay frozen
# for `refresh` sweeps (drift accepted, quadrature reweights exactly).
function _pre_sweep!(st::SparseState, G, ws, avs, use_cache::Bool, refresh_now::Bool, c::Int, resync::Int)
    if use_cache
        if refresh_now || !getfield(st, :frozen)
            thaw!(st); sync!(st)               # fresh factor (refactor if stale)
            _fill_marg_cache!(ws, st, avs)     # n solves, once per refresh
            st.jacobi = true
            st.approx_check = true             # downdates use the cached s
            freeze!(st)
        end
    elseif c % resync == 0
        setfield!(st, :stale, true)   # force exact refactor from Q (updown drift control)
        sync!(st)
    end
    return nothing
end

# Dense/Cholesky, cached mode: DEFER the state update — rebuild (Q, r) from the
# sites and refactor once per refresh, then refill the marginal cache.
function _pre_sweep!(st::Union{DenseState,CholeskyState}, G, ws, avs, use_cache::Bool, refresh_now::Bool, c::Int, resync::Int)
    if use_cache
        if refresh_now
            _rebuild_state_from_sites!(st, G, avs)
            _fill_marg_cache!(ws, st, avs)
        end
    elseif st isa DenseState
        r = _drift_residual(st, G, avs, ws, c)
        if r > max(_DRIFT_TOL, _DRIFT_FACTOR * ws.drift0) || c % resync == 0
            # adaptive trigger (acute drift: the ΣQ = I probe jumped ≥100×
            # above its recent level) or the backstop (maximum interval)
            sync!(st)
            ws.drift0 = _drift_residual(st, G, avs, ws, c)  # exact → reset floor
        else
            # running floor: absorbs κ growth so conditioning ≠ drift
            ws.drift0 = max(ws.drift0, r)
        end
    elseif st isa CholeskyState && avs !== nothing
        r = _drift_residual(st, G, avs, ws, c)
        if r > max(_DRIFT_TOL, _DRIFT_FACTOR * ws.drift0)
            # factor vs exact-Q drift: the only exact repair is the rebuild
            # from the site parameters (sync! re-factorizes the factor's own
            # product and does not re-anchor it)
            _rebuild_state_from_sites!(st, G, avs)
            ws.drift0 = _drift_residual(st, G, avs, ws, c)
        elseif c % resync == 0
            sync!(st)            # backstop: cosmetic factor refresh
        else
            ws.drift0 = max(ws.drift0, r)
        end
    elseif c % resync == 0
        sync!(st)   # rank-d CholeskyState (no row views): plain cadence
    end
    return nothing
end

# per-batch hooks in the mini-batch loop (SparseState refactors once per batch:
# freeze for the batch, thaw after)
_batch_pre!(st::AbstractEPState) = nothing
function _batch_pre!(st::SparseState)
    thaw!(st); sync!(st)
    st.jacobi = true; st.approx_check = true
    freeze!(st)
    return nothing
end
_batch_post!(st::AbstractEPState) = nothing
function _batch_post!(st::SparseState)
    thaw!(st); st.jacobi = false; st.approx_check = false
    return nothing
end
_post_sweep!(st::AbstractEPState) = nothing
_post_sweep!(st::SparseState) = sync!(st)   # fold the sweep in for the δ check

# end-of-cycle fold-in for a frozen SparseState factor, so the convergence
# check sees the current μ (cached mode: only at refresh cycles — between
# refreshes st.μ is stale so Δμ = 0 and δ = δsite)
_fold_sweep!(st::AbstractEPState, use_cache::Bool, refresh_now::Bool) = nothing
function _fold_sweep!(st::SparseState, use_cache::Bool, refresh_now::Bool)
    if getfield(st, :frozen) && (!use_cache || refresh_now)
        thaw!(st); st.jacobi = false; st.approx_check = false
        if use_cache
            freeze!(st)                       # re-freeze for the next cached sweep
            st.jacobi = true; st.approx_check = true
        end
    end
    return nothing
end

# --- the three sweep bodies (return δsite, the max site-param change) ------

# sequential Gauss-Seidel: fused scalar hot path for rank-1 sites at power=1
# (st is concretely typed by the caller → static dispatch, 0 B/site).
# moments=:quadratic bypasses the hot path (site_update → _site_update_1d →
# cavity_quadratic_moments): it is a debugging/initialisation mode, not a
# hot path.
function _sweep_sequential!(G::EPApprox, st::AbstractEPState, avs, qrs::Vector{QuadRule}, stein::Bool, damp::Float64, powers::Vector{Float64}, rmode::Symbol, robust_tol::Float64, moments::Symbol=:quadrature)
    δsite = 0.0
    # the fused rank-1 hot path assumes power == 1 for EVERY site: with a
    # per-site α vector it is only valid when all α == 1 (checked once, O(n))
    all1 = _all_one(powers)
    for i in 1:nsites(G)
        qr = @inbounds qrs[i]                    # per-site rule (DECONV_EP.md §2)
        if all1 && size(G.model.sites[i].A, 1) == 1 && moments === :quadrature
            a = avs === nothing ? _rowvec(G.model.sites[i].A) : avs[i]
            δsite = max(δsite, _site_update_apply_1d!(G, i, a, st, qr, stein, damp, rmode, robust_tol,
                                                     false, _qrc_at(G.ws, i, Val(true))))
        else
            pw = @inbounds powers[i]             # per-site fractional-EP α
            dQ, dr, lz = site_update(G, i, qr, stein=stein, power=pw, robust=rmode, robust_tol=robust_tol, moments=moments)
            δsite = max(δsite, maximum(abs.(dQ .- pw .* G.Qi[i])), maximum(abs.(dr .- pw .* G.ri[i])))
            update_site!(G, i, dQ, dr, lz, damp, pw)
        end
    end
    _note_sweep_degeneracy!(G)       # ndegenerate / ndegenerate_total (DECONV_EP.md §5)
    return δsite
end

# scalar-rule convenience for manual sweeps (eval/ benchmarks, debugging): the
# per-site rules are resolved from the model exactly like fit! does
function _sweep_sequential!(G::EPApprox, st::AbstractEPState, avs, qr::QuadRule, stein::Bool, damp::Float64, power::Float64, rmode::Symbol, robust_tol::Float64, moments::Symbol=:quadrature)
    qrs = _resolve_rules(qr, G.model)
    _prep_shape_rule!(G.ws, qrs, rmode)
    return _sweep_sequential!(G, st, avs, qrs, stein, damp, _resolve_powers(power, nsites(G)),
                              rmode, robust_tol, moments)
end

# mini-batch (block Gauss-Seidel): sites split into batches of size
# B = min(batch, n); each batch's proposals are computed in parallel against
# the CURRENT state and applied serially, so later batches see earlier
# batches' updates. B = n recovers full Jacobi, B = 1 sequential. Fixes the
# stability of full Jacobi on GLMs (minibatch.md): B ~ sqrt(n)..n/8 at damp=1
# converges where Jacobi does not, to the same fixed point.
function _sweep_batch!(G::EPApprox, st::AbstractEPState, avs, batch::Int, qrs::Vector{QuadRule}, stein::Bool, damp::Float64, powers::Vector{Float64}, rmode::Symbol, robust_tol::Float64, moments::Symbol=:quadrature)
    n = nsites(G)
    B = min(batch, n)
    δsite = 0.0
    p = dim(st)
    w = _fit_batchws!(G.ws.bws, p, B)                # reused across cycles/batches
    # fused hot-path compute (the same one the sequential sweep uses): rank-1
    # sites at power=1 with row views, quadrature moments — 0 allocations per
    # site vs the generic site_update's ~KB (the generic path is kept for
    # rank-d sites, power≠1 and moments=:quadratic)
    hot_ok = avs !== nothing && _all_one(powers) && moments === :quadrature
    # thread the per-site compute only when there is enough work to amortize
    # the dispatch: blen ≥ 2·nthreads AND blen·p ≥ 64·10³ (at p=100, B=64 the
    # dispatch costs more than the threaded compute saves — perf_profile.md §1)
    thread_ok = B >= 2 * Threads.nthreads() && B * p >= 64_000
    for b0 in 1:B:n
        b1 = min(b0 + B - 1, n)
        _batch_pre!(st)
        blen = b1 - b0 + 1
        if hot_ok
            hups = w.hups
            Sas = w.Sas
            if thread_ok
                degen = Ref(false)
                Threads.@threads for k in 1:blen
                    # per-thread Σa buffer; nosync — a sync! would race. A
                    # degenerate cavity (sa2 ≤ 0, Woodbury drift) is MARKED
                    # (sa2 = -1) instead of skipped: the batch is then resynced
                    # from Q and recomputed serially — the same resync-and-retry
                    # semantics as the sequential hot path, without the race.
                    hups[k] = _hot1d_compute!(G, b0 + k - 1, avs[b0 + k - 1], st, qrs[b0 + k - 1],
                                              stein, damp, rmode, robust_tol,
                                              false, false, Sas[Threads.threadid()], true,
                                              _qrc_at(G.ws, b0 + k - 1, Val(true)))
                    hups[k].sa2 < 0 && (degen[] = true)
                end
                if degen[]
                    sync!(st)
                    for k in 1:blen
                        hups[k] = _hot1d_compute!(G, b0 + k - 1, avs[b0 + k - 1], st, qrs[b0 + k - 1],
                                                  stein, damp, rmode, robust_tol,
                                                  false, false, Sas[1], false,
                                                  _qrc_at(G.ws, b0 + k - 1, Val(true)))
                    end
                end
            else
                for k in 1:blen
                    hups[k] = _hot1d_compute!(G, b0 + k - 1, avs[b0 + k - 1], st, qrs[b0 + k - 1],
                                              stein, damp, rmode, robust_tol,
                                              false, false, Sas[1], false,
                                              _qrc_at(G.ws, b0 + k - 1, Val(true)))
                end
            end
            for k in 1:blen
                δsite = max(δsite, hups[k].δs)
            end
            _apply_batch_hot!(G, st, avs, b0, b1, hups)  # fused rank-B on DenseState
        else
            ups = w.ups
            if thread_ok
                Threads.@threads for k in 1:blen
                    ups[k] = site_update(G, b0 + k - 1, qrs[b0 + k - 1], stein=stein, power=powers[b0 + k - 1], robust=rmode, robust_tol=robust_tol, moments=moments)
                end
            else
                # small batch / small p: serial compute, threading overhead dominates
                for k in 1:blen
                    ups[k] = site_update(G, b0 + k - 1, qrs[b0 + k - 1], stein=stein, power=powers[b0 + k - 1], robust=rmode, robust_tol=robust_tol, moments=moments)
                end
            end
            for k in 1:blen
                i = b0 + k - 1
                # scalar loop — no broadcast temporaries per site (rank-1: 1×1 dQ)
                dQ, dQi = ups[k].dQ, G.Qi[i]
                dr, ri = ups[k].dr, G.ri[i]
                pw = powers[i]
                for j in eachindex(dQ)
                    δsite = max(δsite, abs(dQ[j] - pw * dQi[j]))
                end
                for j in eachindex(dr)
                    δsite = max(δsite, abs(dr[j] - pw * ri[j]))
                end
            end
            _apply_batch!(G, st, avs, b0, b1, ups, damp, powers)   # fused rank-B on DenseState
        end
        _batch_post!(st)
    end
    _post_sweep!(st)
    _note_sweep_degeneracy!(G)       # ndegenerate / ndegenerate_total (DECONV_EP.md §5)
    return δsite
end

# scalar-rule convenience for manual sweeps (see _sweep_sequential! above)
function _sweep_batch!(G::EPApprox, st::AbstractEPState, avs, batch::Int, qr::QuadRule, stein::Bool, damp::Float64, power::Float64, rmode::Symbol, robust_tol::Float64, moments::Symbol=:quadrature)
    qrs = _resolve_rules(qr, G.model)
    _prep_shape_rule!(G.ws, qrs, rmode)
    return _sweep_batch!(G, st, avs, batch, qrs, stein, damp, _resolve_powers(power, nsites(G)),
                         rmode, robust_tol, moments)
end

# EXPERIMENTAL cached-marginal sweep: frozen-factor sweep over the cached
# marginals — per-site work is read-only (cavity from the cache + reweighted
# quadrature, no solves), so the compute phase is threaded; the applies
# (O(1) diagonal updates for unary sites) run serially
function _sweep_cached!(G::EPApprox, st::AbstractEPState, ws::EPWorkspace, avs, qrs::Vector{QuadRule}, stein::Bool, damp::Float64, rmode::Symbol, robust_tol::Float64, want_ess::Bool)
    n = nsites(G)
    ups = ws.ups
    Threads.@threads for i in 1:n
        ups[i] = _hot1d_compute!(G, i, avs[i], st, qrs[i], stein, damp, rmode, robust_tol, true, want_ess,
                                nothing, false, _qrc_at(ws, i, Val(true)))
    end
    δsite = 0.0
    for i in 1:n
        u = ups[i]
        δsite = max(δsite, u[4])
        _hot1d_apply!(G, i, avs[i], st, u[1], u[2], u[3], u[5], true)
    end
    _note_sweep_degeneracy!(G)       # ndegenerate / ndegenerate_total (DECONV_EP.md §5)
    return δsite
end

# --- convergence criterion ---------------------------------------------------
# :strict = max|Δμ| AND max site-param change (the mean alone can be
# stationary in symmetric models); :max = max|Δμ|; :mean = mean|Δμ| (legacy
# ep_glm criterion, perf_gap.md §1); :rel = max_i |Δμ_i| / posterior sd_i
# (scale-free). In cached mode st.μ is stale between refreshes (Δμ = 0), so
# the site-param change is the only convergence signal there.
function _convergence_δ(crit::Symbol, dμ::AbstractVector, ws::EPWorkspace, δsite::Float64, use_cache::Bool)
    if crit === :mean
        return sum(abs, dμ) / length(dμ)
    elseif crit === :max
        return maximum(abs, dμ)
    elseif crit === :rel
        δμ = 0.0
        @inbounds for i in eachindex(dμ)
            δμ = max(δμ, abs(dμ[i]) / ws.sd[i])
        end
        return use_cache ? max(δμ, δsite) : δμ
    else
        return max(maximum(abs, dμ), δsite)
    end
end

# --- slow-cycle progress reporting --------------------------------------------
# Pure decision helper for progress reporting on very slow runs: returns a
# one-line message when `t_cycle` reaches `threshold` seconds, `nothing`
# otherwise. It only decides — no printing — so it can be unit-tested without
# sleeping; the fit loop prints the message via @info when verbose=true.
function _maybe_report_cycle_progress(cycle::Int, t_cycle::Real; threshold::Float64=30.0)
    t_cycle >= threshold || return nothing
    return "EP cycle $cycle took $(round(t_cycle, digits=1)) s"
end

# --- the two loops ------------------------------------------------------------

# one sweep cycle: pre-sweep state maintenance → sweep → fold → residual.
# `m` is the previous cycle's μ (the convergence reference), `dμ` the workspace
# buffer. Factored out of the loop so a REJECTED cycle (state-health guard,
# DECONV_EP.md §7) can be retried with stronger damping without duplicating it.
function _sweep_cycle!(G::EPApprox, st::AbstractEPState, ws::EPWorkspace, avs, batch::Int, m;
                       qrs::Vector{QuadRule}, damp::Float64, stein::Bool, powers::Vector{Float64}, rmode::Symbol,
                       robust_tol::Float64, crit::Symbol, resync::Int, c::Int,
                       moments::Symbol=:quadrature)
    _pre_sweep!(st, G, ws, avs, false, false, c, resync)
    crit === :rel && _post_sd!(ws.sd, st, c, resync)
    δsite = batch > 0 ?
        _sweep_batch!(G, st, avs, batch, qrs, stein, damp, powers, rmode, robust_tol, moments) :
        _sweep_sequential!(G, st, avs, qrs, stein, damp, powers, rmode, robust_tol, moments)
    _fold_sweep!(st, false, false)
    dμ = ws.dμ                       # Δμ into the workspace buffer (no alloc)
    dμ .= st.μ .- m
    return _convergence_δ(crit, dμ, ws, δsite, false)
end

# main loop: sequential (batch=0) or mini-batch (batch>0) sweeps
function _fit_sweep_loop!(G::EPApprox, st::AbstractEPState, avs, batch::Int; qrs::Vector{QuadRule}, maxcycles::Int, tol::Float64, damp::Float64, stein::Bool, powers::Vector{Float64}, rmode::Symbol, robust_tol::Float64, crit::Symbol, resync::Int, moments::Symbol=:quadrature, guard::Symbol=:auto, verbose::Bool=false)
    ws = G.ws
    if st isa Union{DenseState,CholeskyState} && (st isa DenseState || avs !== nothing)
        ws.drift0 = _drift_residual(st, G, avs, ws, 0)  # roundoff floor at fit start
    end
    m = copy(st.μ)
    δ = Inf
    ncycles = 0
    n = nsites(G)
    # state-health guard (DECONV_EP.md §7): `refμ`/`refvar` are the magnitudes the
    # state legitimately lives at (scale-free — see _health_reference), `budget`
    # caps the rejected attempts per fit.
    refμ, refvar = _health_reference(G, st, ws)
    guard_on = guard !== :off
    gstrict = guard === :strict
    budget = max(2, maxcycles ÷ 4)
    _snapshot_sites!(ws, G)              # rollback point: the fit-start state (O(p))
    for c in 1:maxcycles
        t0 = time()
        damp_c = damp
        δ = Inf                          # a fully rejected cycle achieves nothing
        for attempt in 0:_HEALTH_MAXRETRY
            δ_c = _sweep_cycle!(G, st, ws, avs, batch, m; qrs=qrs, damp=damp_c, stein=stein,
                                powers=powers, rmode=rmode, robust_tol=robust_tol, crit=crit,
                                resync=resync, c=c, moments=moments)
            h = guard_on ? _state_health(G, st, ws, δ_c, refμ, refvar; strict=gstrict) : :ok
            if h === :ok
                δ = δ_c
                _snapshot_sites!(ws, G)  # a HEALTHY cycle becomes the new rollback point
                break
            end
            # REJECT the cycle: roll the site parameters back to the cycle-start
            # snapshot, rebuild (Q, r) exactly from them (never continue from a
            # corrupted state), and retry with stronger damping while the per-fit
            # budget lasts; afterwards fall back to the legacy behaviour.
            G.nreject += 1
            verbose && _health_note(c, h, G.nreject, max(damp_c/2, _HEALTH_DAMP_MIN))
            _restore_sites!(ws, G)
            _resync_from_sites!(st, G)
            m .= st.μ                    # resumed from the restored state
            ws.drift0 = zero(ws.drift0)
            if attempt == _HEALTH_MAXRETRY || G.nreject >= budget
                # Even heavily damped retries explode: give the guard up for this
                # fit rather than changing the trajectory of a model that reaches
                # its fixed point anyway (e.g. the documented spurious all-included
                # spike-and-slab collapse). The state is left on the rolled-back,
                # self-consistent point and the legacy path takes over — reported
                # through G.nreject.
                guard_on = false
                @warn "EP state-health guard gave up at cycle $c after $(G.nreject) rejected " *
                      "cycles (the state kept exploding) — continuing without it. Reduce damp, " *
                      "sharpen the ladder in smaller steps, raise the quadrature degree, or use " *
                      "robust=:adaptive." maxlog=1
                break
            end
            damp_c = max(damp_c / 2, _HEALTH_DAMP_MIN)
        end
        ncycles = c
        if verbose                         # one-line progress on very slow cycles (> 30 s)
            msg = _maybe_report_cycle_progress(c, time() - t0)
            msg !== nothing && @info "$msg, δ=$(round(δ, sigdigits=3))"
        end
        δ < tol && break
        m .= st.μ
    end
    return δ, ncycles
end

# verbose note for a rejected cycle (the reason symbol says what the health
# probe saw; maxlog keeps a badly behaved fit from flooding the log)
function _health_note(c::Int, h::Symbol, nrej::Int, damp_next::Float64)
    @info "EP cycle $c: state health=$(h) — cycle rejected (rollback #$nrej), retrying " *
          "with damp=$(round(damp_next, sigdigits=3))" maxlog=8
    return nothing
end


# EXPERIMENTAL cached-marginal loop (full sweeps only): the per-site marginals
# (m_i, s_i) are cached and refreshed every `refresh` cycles (or early when the
# min quadrature ESS drops below `ess_min`) — between refreshes the per-site
# work is O(1) + quadrature with NO solves/matvecs. No measured gains yet;
# kept as a separate loop on purpose. The state-health guard (DECONV_EP.md §7)
# applies here too: a rejected cycle rolls the site parameters back to the
# cycle-start snapshot, resyncs the state from them and forces a refresh.
function _fit_cached_loop!(G::EPApprox, st::AbstractEPState, avs; qrs::Vector{QuadRule}, maxcycles::Int, tol::Float64, damp::Float64, stein::Bool, power::Float64, rmode::Symbol, robust_tol::Float64, crit::Symbol, refresh::Int, ess_min::Float64, resync::Int, guard::Symbol=:auto, verbose::Bool=false)
    ws = G.ws
    m = copy(st.μ)
    δ = Inf
    ncycles = 0
    force_refresh = true
    refμ, refvar = _health_reference(G, st, ws)
    guard_on = guard !== :off
    gstrict = guard === :strict
    budget = max(2, maxcycles ÷ 4)
    _snapshot_sites!(ws, G)
    for c in 1:maxcycles
        damp_c = damp
        δ = Inf
        for attempt in 0:_HEALTH_MAXRETRY
            refresh_now = force_refresh || (c - 1) % refresh == 0
            _pre_sweep!(st, G, ws, avs, true, refresh_now, c, resync)
            crit === :rel && _post_sd!(ws.sd, st, c, resync)   # sparse: no-op while stale/frozen
            δsite = _sweep_cached!(G, st, ws, avs, qrs, stein, damp_c, rmode, robust_tol, ess_min > 0)
            _fold_sweep!(st, true, refresh_now)
            dμ = ws.dμ
            dμ .= st.μ .- m
            δ_c = _convergence_δ(crit, dμ, ws, δsite, true)
            h = guard_on ? _state_health(G, st, ws, δ_c, refμ, refvar; strict=gstrict) : :ok
            if h === :ok
                δ = δ_c
                _snapshot_sites!(ws, G)
                break
            end
            G.nreject += 1
            verbose && _health_note(c, h, G.nreject, max(damp_c/2, _HEALTH_DAMP_MIN))
            _restore_sites!(ws, G)
            _resync_from_sites!(st, G)
            m .= st.μ
            ws.drift0 = zero(ws.drift0)
            force_refresh = true
            if attempt == _HEALTH_MAXRETRY || G.nreject >= budget
                guard_on = false
                @warn "EP state-health guard gave up at cycle $c after $(G.nreject) rejected " *
                      "cycles (the state kept exploding) — continuing without it." maxlog=1
                break
            end
            damp_c = max(damp_c / 2, _HEALTH_DAMP_MIN)
        end
        force_refresh = force_refresh || (ess_min > 0 && minimum(ws.marg_ess) < ess_min)
        ncycles = c
        δ < tol && break
        m .= st.μ
    end
    return δ, ncycles
end


# --- driver -------------------------------------------------------------------

function _fit_impl!(G::EPApprox, st::ST; qr=QuadRule(20), maxcycles=50, tol=1e-6, damp=1.0, stein::Bool=false, parallel::Bool=false, power=1.0, resync::Int=10, rmode::Symbol=:off, robust_tol::Float64=1e-6, crit::Symbol=:rel, refresh::Int=1, ess_min::Float64=0.0, batch::Int=0, moments::Symbol=:quadrature, guard::Symbol=:auto, verbose::Bool=true) where {ST<:AbstractEPState}
    ws = G.ws
    n = nsites(G)
    _reset_quad_diag!(G)   # per-site quadrature diagnostics describe THIS fit (DECONV_EP.md §5)
    G.nreject = 0          # state-health rejections of THIS fit (DECONV_EP.md §7)
    avs = _site_row_views(G)
    qrs = _resolve_rules(qr, G.model)   # per-site rules, ONCE per fit (DECONV_EP.md §2)
    powers = _resolve_powers(power, n)  # per-site fractional-EP α, ONCE per fit
    all1 = _all_one(powers)             # fused power==1 hot paths valid?
    _prep_shape_rule!(ws, qrs, rmode)   # coarse companions for the §8 shape check
    batch, parallel = _normalize_sweep(batch, parallel, n)
    # cached-marginal mode is a property of full sweeps (B = n): only then are
    # all proposals computed against the same state, so the marginals can be
    # cached and refreshed. The quadratic-moments mode is not supported there
    # (it bypasses the fused hot path), so it disables the cache.
    use_cache = parallel && _cache_eligible(st) && avs !== nothing && all1 && moments === :quadrature
    ws.cache_on = use_cache
    if crit === :rel
        # posterior sd scale for the relative criterion; ws.sd starts at ones
        # so a failed refresh degrades gracefully to the absolute criterion
        _post_sd!(ws.sd, st) || (sync!(st); _post_sd!(ws.sd, st))
    end
    if use_cache
        δ, ncycles = _fit_cached_loop!(G, st, avs; qrs=qrs, maxcycles=maxcycles, tol=tol, damp=damp, stein=stein, power=power, rmode=rmode, robust_tol=robust_tol, crit=crit, refresh=refresh, ess_min=ess_min, resync=resync, guard=guard, verbose=verbose)
    else
        δ, ncycles = _fit_sweep_loop!(G, st, avs, batch; qrs=qrs, maxcycles=maxcycles, tol=tol, damp=damp, stein=stein, powers=powers, rmode=rmode, robust_tol=robust_tol, crit=crit, resync=resync, moments=moments, guard=guard, verbose=verbose)
    end
    if use_cache && !(st isa SparseState)
        _rebuild_state_from_sites!(st, G, avs)   # fold the last sweeps into (Q, r)
    end
    st isa SparseState && (st.frozen = false; st.jacobi = false; st.approx_check = false)
    ws.cache_on = false
    sync!(st)
    G.lastδ = δ
    G.status = _fit_status(G, δ, tol)
    # one-line convergence summary (gated on `verbose`); the non-convergence
    # warning below is ALWAYS printed, independent of `verbose`
    mode = parallel ? (use_cache ? "parallel Jacobi (batch=$n), cache refresh=$refresh" :
                                   "parallel Jacobi (batch=$n)") :
           batch > 0 ? "batch=$batch" : "sequential"
    if verbose
        deg = G.ndegenerate > 0 ? ", ndegenerate=$(G.ndegenerate)" : ""
        rej = G.nreject > 0 ? ", nreject=$(G.nreject)" : ""
        @info "EP fit: cycles=$ncycles, δ=$(round(G.lastδ, sigdigits=3)), tol=$tol, crit=$crit, mode=$mode, converged=$(δ < tol), status=$(G.status)$deg$rej"
    end
    δ < tol || @info "EP did not reach tolerance (δ=$δ); consider damping or more quadrature nodes"
    # spike-and-slab spurious "everything included" fixed point: mean posterior
    # inclusion probability far above the prior inclusion probability 1-w
    # (spurious_inclusion_check, src/spikeslab.jl) — warn at convergence
    verbose && δ < tol && _spurious_inclusion_warning!(G)
    if G.status === :spurious
        @warn "EP reached tolerance but the fixed point looks spurious: log_ml=$(log_ml(G; warn=false)) violates the bound $(log_ml_ub(G.model)) (or has non-finite site evidence) — try robust=:adaptive, damp<1, power<1, or a warm start from a converged point (see ep_grid)"
    end
    return G
end

"""
    ep(M::EPModel; qr=QuadRule(20), maxcycles=50, tol=1e-6, damp=1.0,
       stein=false, parallel=false, power=1.0, resync=10, robust=false,
       robust_tol=1e-6, crit=:rel, moments=:quadrature, init=:parallel)

Run expectation propagation on `M` until convergence and return the
`EPApprox`. `damp` ∈ (0,1] damps the site updates, `parallel=true` uses
damped Jacobi (parallel) updates — equivalent to `batch=n`, `stein=true`
uses Stein/autodiff moments
for rank-1 sites, `power=α` is fractional EP (target unchanged), `resync`
is the *maximum* interval (in cycles) between exact state resyncs from `Q`
(Woodbury drift; on the dense backend an adaptive ΣQ = I probe resyncs
earlier when drift exceeds 1e-8).
`power` accepts a scalar α for every site (the historical behaviour,
bit-identical) or an `AbstractVector{<:Real}` with ONE entry per site, i.e.
fractional EP with a different α per factor — e.g. α = 1 on the Gaussian
factors and α < 1 on the sharp ones (`ep(M; power=[0.5, 0.5, 1.0, …])`).
Per site i the cavity removes the fraction αᵢ of the site approximation, the
tilted moments use `f_i^{αᵢ}`, and the site is recombined as
`Qᵢ ← (1-αᵢ)Qᵢ + dQᵢ`; the target is unchanged and `log_ml` stays honest (the
tilted normalizer is recomputed against the full power-1 cavity, which is a
per-site computation). The vector is resolved once per fit
(`_resolve_powers`) and validated (length = `nsites`, finite, > 0:
`ArgumentError` otherwise). The fused rank-1 `power == 1` hot path — and the
cached-marginal mode — are used only when ALL entries are 1, so a vector of
ones is bit-identical to `power=1.0`.
`qr` is the per-site quadrature rule: either a single `QuadRule` (every site
uses it — rank-generic Gauss–Hermite / [`trap_rule`](@ref) rules are tensored
on demand for rank-`d` sites), or a `Dict{Int,QuadRule}` keyed by site RANK
(`rank = size(A, 1)`, the number of rows of the site's projection matrix), so
sites of different ranks can use different rules — e.g.
`Dict(2 => QuadRule(40), 4 => smolyak_rule(5, 4))` gives the rank-2 data sites
of the deconvolution model a rich tensor rule and its rank-4 repulsion walls a
sparse grid. The reserved key `0` is the FALLBACK rule for every rank absent
from the map; a rank that is neither present nor covered by key `0` throws a
descriptive `ArgumentError`. A sparse (`smolyak_rule`) grid is rank-specific:
`size(grid, 1)` must equal the rank of each site it is applied to
(`ArgumentError` otherwise), and the per-site tensor-node budget
(`_tilted_quad_diag`, cap 50k nodes) is checked per site against that site's
own rule. The map is resolved ONCE per fit into a per-site rule vector, so the
hot path is untouched and a scalar `qr` is bit-identical to previous versions.

`robust` selects the robust integration mode (rank-1 and rank-2/3 sites;
`robust=false`/`:off` = off, default):

- `robust=true` (≡ `:trap`, legacy, rank-1 only) re-computes the tilted
  moments with `trap_rule(8,3201)` whenever `moment_disagreement` against
  `qr` exceeds `robust_tol` — accurate but expensive (3201 nodes per flagged
  site);
- `robust=:adaptive` uses a **free one-pass detector** on the quadrature
  nodes themselves (`_gh_underresolved` rank 1 / `_gh_underresolved_d` rank
  d: ESS, max node weight and log-range of the integrand at the nodes already
  evaluated — no second quadrature) and, only when it fires (under-resolved
  cavity), a **cheap fallback ladder** (`_adaptive_fallback_1d` rank 1,
  src/moments.jl): adaptive `quadgk` of the vector integrand
  `[1,η,η²]·exp(g−gmax)` over the cavity range, or — for log-concave
  likelihood-dominated cavities (weak prior: the GH nodes at the cavity mean
  miss the likelihood peak, pois_stability.md) — a 65-node trapezoid grid
  centered on the tilted **mode**, and as a last resort the quadratic
  (Taylor-at-cavity-mean) moments with precision clamped positive. Rank 2/3:
  `_adaptive_fallback_d` — tilted mode by safeguarded Newton on `∇g`,
  mode-centered refined tensor trapezoid (~41–81 nodes/dim), Smolyak
  `base=:trap`, quadratic moments. Cost scales with the actual integrand
  complexity (tens of `log_dens` evals, not 3201), and `lz` is taken from the
  best available computation so `log_ml(G)` / `G.status` stay honest. Near EP
  fixed points the detector does not fire at all.

For **rank-2/3 sites** `robust=:adaptive` runs the rank-d detector
  `_gh_underresolved_d` on the same tensor/Smolyak nodes already evaluated by
  `_tilted_quad_diag` (free) and, when it fires, the rank-d ladder
  `_adaptive_fallback_d`: (a) tilted mode by safeguarded Newton on
  `∇g` (ForwardDiff, dense `d×d`), (b) mode-centered tensor trapezoid grid
  with width from the inverse Hessian (~41–81 nodes/dim with nested
  refinement, NOT 401), (d) `smolyak_rule(level, d; base=:trap)` as an option,
  (c) rank-d quadratic moments (`cavity_quadratic_moments`, PSD-clamped) as the
  O(1) last resort. `lz` again comes from the best computation. This fixes
  e.g. the kinked rank-2 gas factors `||η||^β` where GH30 diverges but
  `trap_rule(8,401)` converges. `robust=true`/`:off` are unchanged for
  rank-d (plain quadrature).

**Stability guard (DECONV_EP.md §7).** `guard` selects how the fit loop reacts
to a broken EP state; after every sweep it probes the state (O(p), no
factorization) and REJECTS a failing cycle — the site parameters roll back to the
last healthy cycle (one O(p) copy per cycle), the state is rebuilt exactly from
them (`Q = τ·Q0 + ΣᵢAᵢ'QᵢAᵢ`) and the cycle is retried with half the damping (down
to `1e-3`), up to 2 retries per cycle and `max(2, maxcycles÷4)` rejections per fit.
If even the damped retries fail, the guard gives up for that fit with one warning
and the legacy path takes over from the rolled-back, self-consistent state (so a
model that reaches its fixed point anyway is unaffected):

- `guard=:auto` (default, ≡ `true`) — reject non-finite states only (a
  non-finite residual or non-finite site natural parameters `Qᵢ`/`rᵢ`, i.e. the
  accumulated `Q`, `r` cannot be trusted). Everything else is left to the
  package's own machinery, whose recovery behaviour is documented and must not
  change — in particular the spurious all-included spike-and-slab collapse, which
  legitimately passes through `|μ| ~ 1e23` before it settles;
- `guard=:strict` — additionally reject a *finite* runaway magnitude (`|μ|` or
  `diag Σ` beyond `1e15`/`1e20` × the model's own reference scale, i.e. the
  "δ ~ 1e16, negative marginal variances" explosions of hard models such as a
  too-steep deconvolution σ²-ladder). This rewrites the trajectory of such a fit
  (that is the point: on the deconvolution repro it keeps `|μ|` at ~1e12 instead
  of letting it reach ~1e26), so it is opt-in;
- `guard=:off` (≡ `false`) — no guard (exactly the previous behaviour).

`G.nreject` counts the rejected cycles of the last `fit!` (also in the summary
line and in `show(G)`); it is 0 whenever the guard stayed silent, and the
trajectory is then bit-identical to previous versions.

`moments=:quadratic` selects the
quadratic site moments (`cavity_quadratic_moments`, src/moments.jl):
each site update matches the Gaussian of the 2nd-order Taylor
expansion of the log-tilted density at the cavity mean (site precision
`−α·∇²log fᵢ(m)`, quasi-Newton) instead of the exact tilted moments — exact
on Gaussian targets, any rank, useful for debugging and as an initialisation
(the cached-marginal mode is disabled in this mode). `crit`
selects the convergence criterion:
`:rel` (default) = maxᵢ |Δμᵢ|/sqrt(Σᵢᵢ) (scale-free), `:strict` = max|Δμ| and max site-param change, `:max` = max|Δμ|,
`:mean` = mean|Δμ| (the legacy `ep_glm` criterion, perf_gap.md §1),
`:rel` = maxᵢ |Δμᵢ| / sqrt(Σᵢᵢ) — scale-free: the mean has stabilised to a
fraction `tol` of the posterior std dev (the posterior sd is refreshed from
the state at each sync; O(p) dense, O(p²) Cholesky recurrence, O(p·nnz L) at
sync points for sparse). Note the mean alone can be stationary in symmetric
models — use `:strict` there.
`backend=:dense` (default) uses the Woodbury `DenseState`; `backend=:cholesky`
uses `CholeskyState` — exact rank-1 `lowrankupdate!`/`lowrankdowndate!` on the
Cholesky factor of Q, no Woodbury drift (`src/state.jl`). `backend=:sparse`
uses `SparseState` (cached CHOLMOD factor + Takahashi marginal variances) and
requires a sparse or `Diagonal` `Q0`: with a dense `Q0` it throws an
`ArgumentError` (a dense `Q0` would give `Q` a full sparsity pattern) — use
`backend=:auto`/`:dense` there. On the sparse backend `cov(G)` also throws
(Σ is not kept densely); use `var(G)`/`se(G)` or `Matrix(cov(G.state))`.
`batch=B` (default 0 = off) uses mini-batch (block Gauss-Seidel) sweeps: sites
are split into batches of size `B`, each batch's proposals are computed in
parallel against the current state and applied serially before the next batch
(B = n is full Jacobi — the same as `parallel=true`, B = 1 is sequential).
Mini-batch converges reliably on GLMs where full Jacobi does not (minibatch.md);
`refresh`/`ess_min` (cached-marginal mode) apply only to full sweeps
(`batch = n` / `parallel=true`) and are disabled when `0 < batch < n`.
`init` selects the SITE-INITIALISATION heuristic run once by the `EPApprox`
constructor before the loop (INIT_HEURISTICS.md):

- `init=:parallel` (default) — legacy behaviour, bit-identical to previous
  versions: one parallel EP step per site at the fixed unit cavity `N(0, I)`
  (exact tilted moments via `qr`, or quadratic moments when
  `moments=:quadratic`), each site's natural-parameter change projected onto
  the PSD cone;
- `init=:zero` — `Qi = ri = 0` for every site: start from the bare base
  measure and let the first EP cycles build the sites up (useful baseline;
  note an intrinsic model with singular `Q0` is improper under `:zero` unless
  constraint sites pin `null(Q0)` — the constructor's PD guard throws);
- `init=:quadratic` — per site, at the unit cavity, `Qi`/`ri` from the local
  gradient/Hessian of the site log-likelihood at the cavity mean
  (`cavity_quadratic_moments` applied once at init, any rank — a quasi-Newton
  starting point, independent of the `moments` mode used in the loop). Sites
  whose log-likelihood is not twice differentiable at the cavity mean (kinks,
  holes) get a no-op (`Qi = ri = 0`) for that site. Often reaches the fixed
  point in fewer cycles than `:parallel`, and reduces the number of
  `robust=:adaptive` ladder firings on kinked/wide-cavity sites.

The init is only a starting point — the EP fixed point is unchanged (same
`log_ml` at convergence, up to roundoff). `verbose=true` (default) prints a one-line
convergence summary (cycles run, final δ, tol, crit, sweep mode) after the
loop; `verbose=false` silences it (the non-convergence warning is always
printed).
"""
function ep(M::EPModel; qr=QuadRule(20), maxcycles=50, tol=1e-6, damp=1.0, stein::Bool=false, parallel::Bool=false, power=1.0, resync::Int=10, robust::Union{Bool,Symbol}=false, robust_tol::Float64=1e-6, crit::Symbol=:rel, backend::Symbol=:auto, refresh::Int=1, ess_min::Float64=0.0, batch::Int=0, moments::Symbol=:quadrature, init::Symbol=:parallel, guard::Union{Bool,Symbol}=:auto, verbose::Bool=true)
    G = EPApprox(M, qr=qr, stein=stein, power=power, backend=backend, moments=moments, init=init)
    fit!(G, qr=qr, maxcycles=maxcycles, tol=tol, damp=damp, stein=stein, parallel=parallel, power=power, resync=resync, robust=robust, robust_tol=robust_tol, crit=crit, refresh=refresh, ess_min=ess_min, batch=batch, moments=moments, guard=guard, verbose=verbose)
end

"""
    log_ml(G::EPApprox)

EP estimate of the log marginal likelihood of the model **as written**:

    log_ml(G) = logZ(Q, r) - logZ0 + Σᵢ logzᵢ

with `logZ(Q,r) = ½(p log 2π - logdet Q + r'Q⁻¹r)` the partition function of
the Gaussian approximation `q`, `logZ0` that of the base measure
`exp(-.5 x'Q0 x + r0'x)`, and `logzᵢ = log zᵢ + logZ(Λc, λc) - logZ(Qp, rp)`
the per-site EP evidence terms (`zᵢ = ∫ fᵢ(η) N(η; cavity) dη`).

**Convention** (status.md TODO "log_ml constant bookkeeping"): there is NO
side channel for normalization constants — they live INSIDE `log_dens`. All
built-in observation likelihoods (`Logit`, `ProbitLik`, `BernLik`, `PoisLik`,
`PoisLikA`, `GaussLik`, `GLik(σ)`, `LaplaceLik`) are fully normalized in
`log_dens(lik, η, y) = log p(y | η)`, so for models built from them
`log_ml(G)` is the FULL log marginal likelihood `log m(y)`. (The factor/prior
sites `IsingLik`, `HardSphere`, `RepulseLik`, `ConfineLik`, `SpikeSlabLik` are
unnormalized by design — `log_ml` is then the evidence of the model as written,
which is what you want for those.) A custom likelihood that is deliberately
unnormalized must track its own constant: `log_ml(G)` then excludes it, and the
user adds it back to get `log m(y)`. Note a Binomial(k, n) observation expanded
into `n` Bernoulli sites drops `log C(n, k)` — that group constant is the
user's to add (a future `BinomialLik(k,n)` would carry it inside `log_dens`).

O(p) thanks to the online state bookkeeping: `logZ(Q, r)` uses the maintained
`logdet Q` and `r'Σr = r'μ` instead of fresh O(p³) factorizations.

**Validity** (DECONV_EP.md §6): `log_ml` is only an evidence if every factor
was actually integrated. A site whose quadrature collapsed (`G.ndegenerate > 0`
— the tilted integrand ≈ 0 on all nodes, or a single node carrying all the
weight, see `G.site_degenerate`) contributed `logzᵢ = 0`, i.e. it is silently
MISSING from `log_ml`, which can then be off by orders of magnitude. Such a fit
warns here (once per call site) and is not usable for σ²/hyperparameter
selection — check [`min_ess`](@ref) / `G.ndegenerate` before trusting a ladder.
Internal callers of the evidence (`_fit_status`, the spurious-fixed-point
warnings) pass `warn=false`: the warning is meant for the user-facing read,
not for every `fit!` status classification.
"""
function log_ml(G::EPApprox; warn::Bool=true)
    nd = G.ndegenerate
    if warn && nd > 0
        @warn "log_ml is not a valid evidence: $nd of $(nsites(G)) site updates in the last " *
              "sweep were DEGENERATE no-ops (the tilted integrand was ≈0 on all quadrature " *
              "nodes, or one node carried all the weight), so those factors are silently " *
              "missing from log_ml — see G.site_degenerate (indices) and min_ess(G). Raise " *
              "the quadrature degree (qr=QuadRule(k)), use robust=:adaptive, damp<1, power<1, " *
              "or reparameterize the model." maxlog=1
    end
    logZ(G.state) - G.logZ0 + sum(G.logz)
end

"""
    log_ml_ub(M::EPModel)

Hard upper bound for `log_ml` when every site factor is a proper pmf or
indicator in its observation (`_is_pmf`, src/likelihoods.jl): then each factor
is ≤ 1 pointwise, so the marginal likelihood obeys `m(y) ≤ 1` and
`log_ml ≤ 0`. Returns `Inf` when any site is density-valued (can exceed 1).
Used by `fit!` to flag spurious fixed points: a *converged* fit whose `log_ml`
exceeds the bound has garbage evidence (observed up to +1e37 with δ ≤ 1e-9 on
weak-prior Poisson grids — eval/latte/README.md §Limitations 4).
"""
# per-site log-sup of the factor: 0 for pmf/indicator sites (m(y) ≤ 1 bound), a
# finite value for tight-constraint sites (N(0; Cx, σ²) ≤ (2πσ²)^{-k/2}), Inf for
# density-valued likelihoods (GLik, GaussLik, LaplaceLik, ...) — unchanged legacy
# behavior for models without constraint sites
_log_sup(l::Likelihood) = _is_pmf(l) ? 0.0 : Inf   # TightConstraintLik adds a finite sup in src/intrinsic.jl
"""
    log_ml_ub(M::EPModel) -> Float64

Upper bound on the model's log marginal likelihood,
`log m(y) ≤ Σᵢ dᵢ · log sup_η fᵢ(η, yᵢ)` with `dᵢ = size(Aᵢ, 1)` the site
rank and the sup over the linear predictor: the sum is `0` when every site
factor is a pmf/indicator likelihood (the built-in observation pmfs are
conditional probabilities, so `m(y) ≤ 1`), a finite negative value when
tight-constraint sites are present (Gaussian sup), and `Inf` as soon as one
factor is a density in η (`GLik`, `GaussLik`, `LaplaceLik`, ...) — density
models have an unbounded marginal likelihood and the bound does not apply.

Used by the end-of-fit sanity check: a fit that reaches tolerance but whose
`log_ml` exceeds this bound (or whose per-site evidence is non-finite) is
classified `status = :spurious` — see `converged(G)` and the `fit!` warning.
"""
function log_ml_ub(M::EPModel)
    s = 0.0
    for site in M.sites
        u = _log_sup(site.lik)
        isinf(u) && return Inf
        s += size(site.A, 1) * u
    end
    return s
end

# Classify the outcome of a fit! call from the residual δ and the evidence.
# :diverged — non-finite residual; :maxcycles — δ ≥ tol; :spurious — δ < tol
# but the evidence is impossible (non-finite logz, or log_ml above log_ml_ub);
# :converged — otherwise.
function _fit_status(G::EPApprox, δ, tol)
    isfinite(δ) || return :diverged
    δ < tol || return :maxcycles
    lml = log_ml(G; warn=false)
    ok = all(isfinite, G.logz) && isfinite(lml) && lml <= log_ml_ub(G.model) + 1e-6
    return ok ? :converged : :spurious
end

"""
    converged(G::EPApprox)

True if the last `fit!` reached tolerance with sane evidence
(`G.status === :converged`). A fit can stop on the residual alone while sitting
at a spurious fixed point with garbage `log_ml` — check `G.status` (or this)
before trusting `log_ml(G)` on weak-prior / grid-corner fits.
"""
converged(G::EPApprox) = G.status === :converged
