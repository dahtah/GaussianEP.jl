# Regularisation path over the prior precision τ for GLMs on the new EP core.
# The model is built ONCE with the unscaled base measure (glm_model(X, y, lik, 1.0),
# Q0 = I); the path scale τ lives in the state (st.τ, effective base = τ·Q0) and
# is changed in place with set_tau! — Q ← Q + (τ_new − τ_old)·Q0 plus one
# refactorisation, no per-site loop, no model/EPApprox reconstruction per grid
# point. Site parameters Qi, ri are carried over between grid points (warm
# start). The path runs from the high-τ end (τ1) down to τ0: at high τ the
# sites are weak and the posterior is close to the prior, which makes the
# first fit stable (status.md TODO "start with high τ").
#
# Hyperparameter-aware warm starts (see ep_grid(...; hp=...)): a hyperparameter
# is FLAGGED by what it touches, and the cheapest in-place update path is used
# per grid point —
#   :q0_scale  — Q0(θ) changes VALUES only (pattern preserved): set_Q0!
#                (Q ← Q + Q0new − Q0old, one refactor, logZ0 resync); ERROR on
#                pattern growth (caller falls back to warm_start + rebuild!).
#   :r0        — only the base linear term changes: set_r0! (r and μ = Σr
#                resync in place, NO Q touch, no refactor, logZ0 resync).
#   :sites     — only likelihood/site parameters change: mutated in place via
#                the setters (set_w!, set_σ!, set_a!, set_k!/set_n!, set_offset!)
#                on the MUTABLE likelihoods/Site; the next fit! updates Q through
#                the EP site updates themselves — no rebuild at all.
#   :q0_pattern / :design / :structure — pattern/design/latent-dim changes:
#                warm_start + rebuild! (full state reconstruction).

# ---------------------------------------------------------------------------
# In-place base-measure / linear-term updates (set_Q0!, set_r0!, set_tau!)
# ---------------------------------------------------------------------------

# pattern(A) ⊆ pattern(B) for sparse matrices: every stored NONZERO position of
# A must occur in B's stored pattern (explicit zeros stored in A don't count).
function _pattern_within(A::SparseMatrixCSC, B::SparseMatrixCSC)
    size(A) == size(B) || return false
    for j in 1:size(A, 2)
        krA = nzrange(A, j)
        rvB = view(B.rowval, nzrange(B, j))
        for k in krA
            A.nzval[k] == 0 && continue
            pos = searchsortedfirst(rvB, A.rowval[k])
            (pos <= length(rvB) && rvB[pos] == A.rowval[k]) || return false
        end
    end
    return true
end
_pattern_within(A::AbstractSparseMatrix, B::AbstractSparseMatrix) =
    _pattern_within(SparseMatrixCSC(A), SparseMatrixCSC(B))

# Common core of set_Q0! / set_tau!: replace the effective base measure
# τ·Q0 → τnew·Q0new in place. The state's Q (which already contains the site
# contributions Σ Aᵢ'QᵢAᵢ) is updated as Q ← Q + (τnew·Q0new − τ·Q0old) and
# refactorised ONCE (reset!); r is untouched; logZ0 is recomputed. The model's
# Q0 field is swapped when Q0new differs from the current one — this requires
# the same concrete matrix type (so the EPModel type parameter is preserved);
# a type- or pattern-changing base must go through warm_start + rebuild!.
function _set_base!(G::EPApprox, Q0new::AbstractMatrix, τnew::Real)
    st = G.state
    M = G.model
    p = dim(G)
    (size(Q0new, 1) == p && size(Q0new, 2) == p) ||
        throw(DimensionMismatch("base measure: Q0new is $(size(Q0new)), expected $p×$p"))
    Q0old = M.Q0
    Q0new isa typeof(Q0old) || error(
        "set_Q0!: Q0new must have the same concrete type as G.model.Q0 ($(typeof(Q0old))), " *
        "got $(typeof(Q0new)) — for a type-changing base measure use warm_start + rebuild!")
    Qcur = st.Q                     # sparse stays sparse; CholeskyState materialises (reset! follows anyway)
    if Qcur isa AbstractSparseMatrix
        Q0s = Q0new isa AbstractSparseMatrix ? Q0new : sparse(Q0new)
        _pattern_within(Q0s, Qcur) || error(
            "set_Q0!: pattern(Q0new) is not contained in pattern(Q) (pattern growth) — " *
            "use warm_start + rebuild! for this grid point instead")
    end
    Q = Qcur .+ (τnew .* Q0new .- st.τ .* Q0old)
    reset!(st, Q, st.r)             # ONE refactorisation; r unchanged
    st.τ = Float64(τnew)
    if Q0new !== Q0old
        G.model = EPModel(Q0new, M.sites; r0=M.r0)   # same sites vector (shared), same type
    end
    G.logZ0 = safe_log_partition(st.τ .* Q0new, Vector{Float64}(M.r0))
    return G
end

"""
    set_Q0!(G::EPApprox, Q0new)

Replace the base measure `Q0` of `G`'s model by `Q0new` **in place** — for
hyperparameters that change the VALUES of the base precision but not its
sparsity pattern (scalar precision τ, ICAR precision scale, BYM2 mixing, SPDE
κ at fixed graph/order). The state's `Q` (which already contains the site
contributions `Σᵢ Aᵢ'QᵢAᵢ`) is updated as `Q ← Q + (Q0new − Q0old)` and
refactorised once — no per-site loop, no `EPModel`/`EPApprox` reconstruction —
and `G.logZ0` is recomputed, so `log_ml` stays correct. The state scale `st.τ`
is kept (Q0new replaces the *unscaled* base; `set_tau!` is the special case
`Q0new = M.Q0`, `τnew = τ`). Site parameters `Qi, ri` are kept (warm start).

Requirements / errors:
- `Q0new` must have the same concrete type as `G.model.Q0` (the `EPModel` type
  parameter is preserved by swapping the model's `Q0` field object).
- If the state's `Q` is sparse, `pattern(Q0new)` must be contained in
  `pattern(Q)` — otherwise `error` is thrown (pattern growth); the caller
  (e.g. `ep_grid` with `hp=[:q0_scale]`) then falls back to
  `warm_start + rebuild!` for that grid point.
- Works on all state backends (`:dense`, `:cholesky`, `:sparse`).
"""
set_Q0!(G::EPApprox, Q0new::AbstractMatrix) = _set_base!(G, Q0new, G.state.τ)

"""
    set_r0!(G::EPApprox, r0new)

Replace the base linear term `r0` of `G`'s model by `r0new` **in place** — for
hyperparameters that only move the base linear term (Ising field, prior mean).
The state's `r` (which already contains the site contributions `Σᵢ Aᵢ'rᵢ`) is
updated as `r ← r + (r0new − r0old)` and `μ = Σr` is resynced in place —
**no Q touch, no refactorisation** — and `G.logZ0` is recomputed, so `log_ml`
stays correct. Site parameters `Qi, ri` are kept (warm start).
"""
function set_r0!(G::EPApprox, r0new::AbstractVector)
    st = G.state
    M = G.model
    p = dim(G)
    length(r0new) == p || throw(DimensionMismatch("set_r0!: r0new has length $(length(r0new)), expected $p"))
    r0v = Vector{Float64}(r0new)
    r = st.r .+ (r0v .- M.r0)       # r = r0new + Σᵢ Aᵢ'rᵢ  (site part unchanged)
    _set_state_r!(st, r)            # μ = Σr resync only — no Q touch, no refactor
    M.r0 .= r0v                     # r0 is a Vector field: mutate in place
    G.logZ0 = safe_log_partition(st.τ .* M.Q0, r0v)
    return G
end

# resync the state's r (hence μ = Σr) in place WITHOUT touching Q (no
# refactorisation) — per-backend, following the state interface (src/state.jl)
function _set_state_r!(st::DenseState, r::AbstractVector)
    st.r .= r
    st.μ .= st.Σ * st.r
    return st
end
function _set_state_r!(st::CholeskyState, r::AbstractVector)
    st.r .= r
    LinearAlgebra.ldiv!(st.μ, st.C, st.r)     # triangular solves; factor untouched
    return st
end
function _set_state_r!(st::SparseState, r::AbstractVector)
    st.r .= r
    ensure_fresh!(st)                          # no-op when the factor is fresh
    LinearAlgebra.ldiv!(getfield(st, :μ), getfield(st, :F), getfield(st, :r))
    return st
end

"""
    rebuild!(G::EPApprox)

Recompute the state (`Q, r, Σ, μ, logdetQ`) from the model's base measure
`(G.state.τ * Q0, r0)` and the current site parameters `Qi, ri`, in matmul
form: the site matrices `Aᵢ` are stacked into one matrix `A` of size
`(Σᵢ dᵢ)×p`, the site precisions into a block-diagonal `Q_bd`, the site linear
terms into a stacked vector `r_stack`, and

    Q = τ·Q0 + A'·Q_bd·A ,   r = r0 + A'·r_stack

(sparse base + sparse sites: one chain of SuiteSparse matmuls; dense: one
`mul!`/BLAS gemm). Used to warm-start a fit across hyperparameter values
(e.g. a change of prior precision τ): `warm_start(M, G)` followed by
`rebuild!` reproduces `G`'s state to roundoff (~1e-12) when `M == G.model`.
"""
function rebuild!(G::EPApprox)
    M = G.model
    st = G.state
    sites = M.sites
    p = dim(M)
    D = sum(s -> size(s.A, 1), sites)
    if D == 0                                  # no sites: state = base measure
        Q0 = st.τ .* M.Q0
        reset!(st, Q0 isa AbstractSparseMatrix ? Q0 : Matrix(Q0), Vector{Float64}(M.r0))
        return G
    end
    allrank1 = all(s -> size(s.A, 1) == 1, sites)
    if M.Q0 isa AbstractSparseMatrix && all(s -> s.A isa AbstractSparseMatrix, sites)
        # fully sparse path: stack into sparse triplets, SuiteSparse matmuls
        I_ = Int[]; J_ = Int[]; V_ = Float64[]
        QI = Int[]; QJ = Int[]; QV = Float64[]
        r_stack = Vector{Float64}(undef, D)
        off = 0
        for (i, s) in enumerate(sites)
            d = size(s.A, 1)
            A = s.A isa SparseMatrixCSC ? s.A : sparse(s.A)
            ii, jj, vv = findnz(A)
            for k in eachindex(ii)
                push!(I_, ii[k] + off); push!(J_, jj[k]); push!(V_, vv[k])
            end
            r_stack[off+1:off+d] .= G.ri[i]
            Qim = G.Qi[i]
            for a in 1:d, b in 1:d
                push!(QI, off + a); push!(QJ, off + b); push!(QV, Qim[a, b])
            end
            off += d
        end
        A_all = sparse(I_, J_, V_, D, p)             # (Σdᵢ)×p stacked site matrix
        Q_bd = sparse(QI, QJ, QV, D, D)              # block-diagonal site precisions
        Q = sparse(st.τ .* M.Q0) .+ A_all' * (Q_bd * A_all)
        r = Vector{Float64}(M.r0) .+ A_all' * r_stack
        reset!(st, Q, r)
    else
        # dense path (dense base, or dense site rows — densify the stack once)
        A_all = Matrix{Float64}(undef, D, p)
        r_stack = Vector{Float64}(undef, D)
        off = 0
        if allrank1
            qv = Vector{Float64}(undef, D)
            for (i, s) in enumerate(sites)
                A_all[off+1, :] .= s.A isa AbstractSparseMatrix ? Vector(s.A[1, :]) : s.A[1, :]
                qv[off+1] = G.Qi[i][1, 1]
                r_stack[off+1] = G.ri[i][1]
                off += 1
            end
            Q_bd = Diagonal(qv)                      # rank-1 sites: diagonal, O(D) storage
        else
            Q_bd = zeros(D, D)
            for (i, s) in enumerate(sites)
                d = size(s.A, 1)
                A_all[off+1:off+d, :] .= s.A isa AbstractSparseMatrix ? Matrix(s.A) : s.A
                Q_bd[off+1:off+d, off+1:off+d] .= G.Qi[i]
                r_stack[off+1:off+d] .= G.ri[i]
                off += d
            end
        end
        Q = Matrix{Float64}(st.τ .* M.Q0)
        r = Vector{Float64}(M.r0)
        mul!(Q, A_all', Q_bd * A_all, 1.0, 1.0)      # Q += A' Q_bd A — one gemm
        mul!(r, A_all', r_stack, 1.0, 1.0)           # r += A' r_stack
        reset!(st, Q, r)
    end
    return G
end

"""
    set_tau!(G::EPApprox, τ)

Change the base-measure scale in place: the effective prior precision matrix
goes from `G.state.τ · Q0` to `τ · Q0`. The state's `Q` (which already contains
the site contributions `Σᵢ Aᵢ'QᵢAᵢ`) is updated as `Q ← Q + (τ − τ_old)·Q0` and
refactorised once — `O(p²)` plus one `O(p³)` factorisation, no per-site loop —
and the cached base-measure partition `G.logZ0` is recomputed, so `log_ml`
stays correct. Site parameters `Qi, ri` are kept (warm start). The model's
`Q0` is interpreted as the *unscaled* base measure; `G.state.τ` defaults to 1.

This is the special case `set_Q0!(G, G.model.Q0)` with `τnew = τ` of the
general in-place base-measure update ([`set_Q0!`](@ref)); the two compose:
after `set_Q0!(G, Q0new)`, `set_tau!(G, τ)` scales the NEW base `Q0new`.
"""
function set_tau!(G::EPApprox, τ::Real)
    G.state.τ == τ && return G
    return _set_base!(G, G.model.Q0, τ)
end

"""
    glm_regpath(X, y, lik, τ0, τ1; nsteps=10, qr=QuadRule(20), maxcycles=50,
                tol=1e-8, damp=1.0, stein=false, parallel=false, power=1.0,
                backend=:dense, batch=0, refresh=1, ess_min=0.0, crit=:rel,
                verbose=true)

Regularisation path over the prior precision τ ∈ [τ0, τ1] (log-spaced,
`nsteps` points) for a GLM `glm_model(X, y, lik, τ)` on the new EP core.
The path is traversed **from the high-τ end (τ1) down to τ0**, so the
returned `τs` are in decreasing order; each point is fitted with `fit!`,
warm-started from the previous point's site parameters. Starting at high τ
(strong prior, weakly informative sites, posterior ≈ prior) gives the most
stable first fit, and the continuation then tracks the posterior as the
prior is relaxed.

Implementation: one model (unscaled base `Q0 = I`) and one mutable `EPApprox`
are built for the whole path; the grid point τ is moved in place with
`set_tau!` (`Q ← Q + (τ_new − τ_old)·Q0`, one refactorisation — no per-site
loop, no reconstruction per grid point).

The `fit!` keywords `batch`, `refresh`, `ess_min`, `crit` and `verbose` are
accepted with the same defaults as `fit!` and forwarded to every `fit!` call
along the path (`batch=B` runs mini-batch sweeps of size B, `refresh`/`ess_min`
control the cached-marginal mode, `crit` selects the convergence criterion,
`verbose=false` silences the per-fit convergence summary).

Returns a named tuple:

- `τs` — the grid, in **decreasing** order (τ1 first, τ0 last),
- `μs` — p×nsteps matrix of posterior means, `sds` — marginal posterior sds,
- `logml` — EP log marginal likelihood per point (for hyperparameter
  selection),
- `μavg`, `sdavg` — model-averaged mean and marginal sds, with weights
  ∝ exp(logml) over the path.
"""
function glm_regpath(X, y, lik, τ0, τ1; nsteps=10, qr=QuadRule(20), maxcycles=50,
                     tol=1e-8, damp=1.0, stein::Bool=false, parallel::Bool=false,
                     power::Float64=1.0, backend::Symbol=:dense,
                     batch::Int=0, refresh::Int=1, ess_min::Float64=0.0,
                     crit::Symbol=:rel, verbose::Bool=true)
    τs = exp.(range(log(τ1), log(τ0), nsteps))   # high-τ end first (see docstring)
    p = size(X, 1)
    μs = zeros(p, nsteps)
    sds = zeros(p, nsteps)
    lml = zeros(nsteps)
    # one model (unscaled base Q0 = I) and one EPApprox for the whole path; τ is
    # carried by the state and moved with set_tau!, site params warm-start
    M = glm_model(X, y, lik, 1.0)
    G = EPApprox(M; qr=qr, stein=stein, power=power, backend=backend)
    for (k, τ) in enumerate(τs)
        set_tau!(G, τ)
        fit!(G; qr=qr, maxcycles=maxcycles, tol=tol, damp=damp, stein=stein,
             parallel=parallel, power=power, batch=batch, refresh=refresh,
             ess_min=ess_min, crit=crit, verbose=verbose)
        μs[:, k] .= mean(G)
        sds[:, k] .= se(G)
        lml[k] = log_ml(G)
    end
    w = softmax(lml)                    # model weights ∝ exp(logml)
    μavg = μs * w
    varavg = vec(sum(w' .* (sds .^ 2 .+ μs .^ 2), dims=2)) .- μavg .^ 2
    sdavg = sqrt.(max.(varavg, 0.0))
    (τs=τs, μs=μs, sds=sds, logml=lml, μavg=μavg, sdavg=sdavg)
end

"""
    glm_autotune(X, y, lik, τ0, τ1; nsteps=10, kwargs...)

Empirical-Bayes selection of the prior precision τ for a GLM on the new EP
core: runs `glm_regpath` over [τ0, τ1] (traversed from τ1 down to τ0) and
refits at the τ maximising the EP log marginal likelihood. Returns
`(τ_opt, G, path)` with `G` the fitted `EPApprox` at `τ_opt` and `path` the
full `glm_regpath` result (its `τs` in decreasing order). `kwargs` are
forwarded to both `glm_regpath` and the final `ep` refit (so `batch`,
`refresh`, `ess_min`, `crit`, `verbose`, `maxcycles`, `tol`, ... are all
understood).
"""
function glm_autotune(X, y, lik, τ0, τ1; nsteps=10, kwargs...)
    path = glm_regpath(X, y, lik, τ0, τ1; nsteps=nsteps, kwargs...)
    k = argmax(path.logml)
    τ_opt = path.τs[k]
    G = ep(glm_model(X, y, lik, τ_opt); kwargs...)
    (τ_opt=τ_opt, G=G, path=path)
end

# ---------------------------------------------------------------------------
# Warm-started hyperparameter sweeps (general regpath over θ → Q0(θ))
# ---------------------------------------------------------------------------

"""
    warm_start(M::EPModel, G::EPApprox; backend=:auto)

New `EPApprox` for model `M` that reuses the site parameters `Qi, ri` (and
`logz`) of `G` instead of re-initialising from scratch. `M` must have the same
sites as `G.model` (same order, same `Aᵢ, yᵢ, likᵢ`); only the base measure may
differ — e.g. the next grid point's `Q0(θ)`. The state is rebuilt from
`Q0 + Σᵢ Aᵢ'QᵢAᵢ` (`rebuild!`), so the transplant is exact.

Typical use: sweeping a hyperparameter grid with warm starts between points —
both faster (fewer cycles per point) and more robust at mismatched corners than
fresh fits (see [`ep_grid`](@ref)).
"""
function warm_start(M::EPModel, G::EPApprox; backend::Symbol=:auto)
    nsites(M) == nsites(G.model) || error("warm_start: M has $(nsites(M)) sites but G.model has $(nsites(G.model))")
    T = eltype(G.logz)
    G2 = _alloc_approx(M, T, backend)
    for i in eachindex(G.Qi)
        G2.Qi[i] = copy(G.Qi[i])
        G2.ri[i] = copy(G.ri[i])
        G2.logz[i] = G.logz[i]
    end
    rebuild!(G2)     # state from (τ·Q0, r0) + current site params — exact
    return G2
end

# ---------------------------------------------------------------------------
# Hyperparameter flags for ep_grid: each hp entry describes ONE component of
# the grid parameter θ and how moving it is applied to a live EPApprox G:
#   :q0_scale                    — θv indexes base_of_θ; applied as
#                                  set_Q0!(G, base_of_θ(θv)) (values-only Q0
#                                  change; on pattern growth the point falls
#                                  back to warm_start + rebuild!)
#   :r0                          — θv indexes the r0 map (`r0` must then be a
#                                  function θv -> r0 vector); applied as
#                                  set_r0!(G, r0(θv))
#   (:sites, apply!)             — apply!(G, θv) mutates likelihood/site fields
#                                  in place (set_w!, set_σ!, set_a!, set_k!/
#                                  set_n!, set_offset!, ...); the next fit!
#                                  updates Q through the EP site updates
#   :q0_pattern / :design / :structure — pattern/design/latent-dim change:
#                                  always the warm_start + rebuild! path
# ---------------------------------------------------------------------------

function _normalize_hp(hp, base_of_θ::Function, r0)
    out = NamedTuple{(:flag, :apply!)}[]
    for h in hp
        if h === :q0_scale
            push!(out, (flag=:q0_scale, apply! = (G, θv) -> set_Q0!(G, base_of_θ(θv))))
        elseif h === :r0
            r0 isa Function || error("ep_grid: hp entry :r0 needs the `r0` keyword to be a function θ -> r0 vector, got $(typeof(r0))")
            push!(out, (flag=:r0, apply! = (G, θv) -> set_r0!(G, r0(θv))))
        elseif h === :q0_pattern || h === :design || h === :structure
            push!(out, (flag=:rebuild, apply! = (G, θv) -> G))
        elseif (h isa Tuple || h isa Pair) && length(h) == 2 && h[1] === :sites && h[2] isa Function
            f = h isa Tuple ? h[2] : h.second
            push!(out, (flag=:sites, apply! = f))
        else
            error("ep_grid: cannot parse hp entry $h — use :q0_scale, :r0, " *
                  ":q0_pattern/:design/:structure, or (:sites, apply!(G, θv))")
        end
    end
    return out
end

"""
    ep_grid(θs, base_of_θ, sites; r0=nothing, hp=nothing, order=:given,
            strength=nothing, retry=true, verbose=true, backend=:auto,
            qr=QuadRule(20), fit_kwargs...)

Run EP over a grid of hyperparameter values `θs`, where `base_of_θ(θ)` returns
the base-measure matrix `Q0(θ)` (e.g. `θ -> θ*Q_base` for a scalar precision,
or an arbitrary `θ -> Q(θ)` map as for ICAR/RW2/BYM2 precisions) and `sites` is
the vector of observation sites shared by all grid points. General warm-started
analogue of `glm_regpath`: each point is fitted with `fit!` starting from the
previous point's site parameters — fewer cycles per point, and much more robust
at weak-prior / mismatched corners, where fresh fits can diverge or converge to
spurious fixed points with garbage `log_ml` (flagged by `G.status`, see
[`log_ml_ub`](@ref)).

**Hyperparameter flags (`hp`)** — with `hp=nothing` (default) every point takes
the `warm_start + rebuild!` path (a fresh `EPModel` per point, site parameters
transplanted, state rebuilt). With `hp`, each entry flags ONE component of `θ`
and the cheapest in-place update path is used per grid point (see
[`set_Q0!`](@ref), [`set_r0!`](@ref)):

- `hp=[:q0_scale]`: `base_of_θ(θ)` gives the new `Q0(θ)`; applied in place as
  `set_Q0!(G, base_of_θ(θ))` — `Q ← Q + Q0(θ) − Q0_old`, one refactor, `logZ0`
  resync, site params kept. If the pattern of `Q0(θ)` grows beyond
  `pattern(Q)`, the point falls back to `warm_start + rebuild!`.
- `hp=[:r0]`: `r0` must be a function `θ -> r0(θ)`; applied as
  `set_r0!(G, r0(θ))` — `r` and `μ = Σr` resync in place, no Q touch, no
  refactor.
- `hp=[(:sites, apply!)]`: `apply!(G, θv)` mutates the likelihood/site fields
  in place (the hyperparameter-carrying likelihoods `GLik`, `PoisLikA`,
  `SpikeSlabLik`, `BinomialLik` and `Site` are mutable; use `set_σ!`, `set_a!`,
  `set_w!`, `set_τ2!`, `set_k!`, `set_n!`, `set_offset!`), e.g.
  `(G, w) -> set_w!(G.model.sites[1].lik, w)`; the next `fit!` updates `Q`
  through the EP site updates themselves — no rebuild at all. NB the sites are
  mutated in place, so after the sweep the shared `sites` vector carries the
  LAST grid point's values.
- `hp=[:q0_pattern]` (aliases `:design`, `:structure`): pattern/design/
  latent-dimension change — always `warm_start + rebuild!`.

With several entries, `θ` must be a tuple (or vector) of components, one per
entry, in the same order — e.g. a mixed grid `θ = (τ, σ)` with
`hp=[:q0_scale, (:sites, (G,σ) -> set_σ!(G.model.sites[1].lik, σ))]`; a
single entry takes `θ` itself as the component (and `base_of_θ(θ)` is called
with the full `θ` when no `:q0_scale`/`:q0_pattern` entry is present).

Ordering — `order=:given` visits `θs` as given; `order=:strength` sorts by
`strength(θ)` **descending** (pass `strength`, e.g. `θ -> θ` for a scalar
precision: start from the strongly regularised end, then gradually weaken —
the most stable continuation); or pass an explicit permutation of `1:length(θs)`.

`retry=true` (default): a point that does not reach `status === :converged` is
re-fitted in place with escalating fallbacks — `robust=:adaptive`, then also
`damp=0.5`, then also `power=0.5` — until converged or the fallbacks run out
(`robust=:adaptive` is the cheap adaptive fallback ladder of `ep`/`fit!`: a
free one-pass under-resolution detector on the GH nodes plus a quadgk /
mode-grid / quadratic ladder, instead of the fixed 3201-node trapezoid of
`robust=true`, which costs 3201 `log_dens` evals per flagged site per cycle).
A point that throws (e.g. `PosDefException`) is recorded with `status=:error`
and the next point warm-starts from the last good one.

`fit_kwargs...` are forwarded to every `fit!` call (`maxcycles`, `tol`, `damp`,
`crit`, `power`, `parallel`, `batch`, `refresh`, ...).

Returns a named tuple `(θs, visited, logml, lastδ, status, μs, sds, tsec, paths, G)`:
per-point EP `log_ml`, residual, `status`, posterior mean/sd and wall time —
all indexed by the ORIGINAL grid index, not the visiting order — plus
`visited` (the visiting permutation), `paths` (which update path each point
took: `:fresh` for the first visited point — its `:sites`/`:r0` components are
applied in place before the site init, so it is fitted at θ₁'s values —, then
`:q0_scale`, `:r0`, `:sites`, `:mixed` (several in-place paths), or `:rebuild`
for the warm_start + rebuild! path, incl. pattern-growth fallbacks), and the
last `EPApprox` `G`.
"""
function ep_grid(θs, base_of_θ::Function, sites::Vector; r0=nothing, hp=nothing,
                 order=:given, strength=nothing, retry::Bool=true,
                 verbose::Bool=true, backend::Symbol=:auto, qr=QuadRule(20),
                 fit_kwargs...)
    nθ = length(θs)
    hps = hp === nothing ? nothing : _normalize_hp(hp, base_of_θ, r0)
    # θ components: a single hp entry takes θ itself as the component
    _comps(θ) = (hps === nothing || length(hps) == 1) ? (θ,) : (Tuple(θ)...,)
    if hps !== nothing && length(hps) > 1
        length(θs) > 0 && length(Tuple(first(θs))) == length(hps) ||
            error("ep_grid: with $(length(hps)) hp entries each θ must be a tuple of $(length(hps)) components, got $(first(θs))")
    end
    q0k = hps === nothing ? 0 : findfirst(h -> h.flag === :q0_scale || h.flag === :rebuild, hps)
    r0k = hps === nothing ? 0 : findfirst(h -> h.flag === :r0, hps)
    _base_of(θ) = (q0k === nothing || q0k === 0) ? base_of_θ(θ) : base_of_θ(_comps(θ)[q0k])
    _r0_of(θ, p) = r0 === nothing ? zeros(p) :
                   r0 isa Function ? ((r0k === nothing || r0k === 0) ? r0(θ) : r0(_comps(θ)[r0k])) :
                   Vector{Float64}(r0)
    perm = if order === :given
        collect(1:nθ)
    elseif order === :strength
        strength === nothing && error("ep_grid: order=:strength needs a `strength` function θ -> real (larger = stronger regularisation, visited first)")
        sortperm([strength(θ) for θ in θs]; rev=true)
    elseif order isa AbstractVector{<:Integer}
        collect(Int, order)
    else
        error("ep_grid: `order` must be :given, :strength, or a permutation of 1:$nθ")
    end
    (length(perm) == nθ && allunique(perm)) || error("ep_grid: `order` must be a permutation of 1:$nθ")
    p = size(_base_of(θs[perm[1]]), 1)
    logml = Vector{Float64}(undef, nθ)
    lastδ = Vector{Float64}(undef, nθ)
    status = Vector{Symbol}(undef, nθ)
    tsec = Vector{Float64}(undef, nθ)
    paths = Vector{Symbol}(undef, nθ)
    μs = Matrix{Float64}(undef, p, nθ)
    sds = Matrix{Float64}(undef, p, nθ)
    base_kw = merge((verbose=verbose,), (; fit_kwargs...))   # fit! inherits `verbose` unless overridden
    damp0 = get(base_kw, :damp, 1.0)
    G = nothing       # current approximation (warm-started across points)
    Ggood = nothing   # last point that did not throw — the warm-start source
    for j in perm
        θ = θs[j]
        Q0 = _base_of(θ)
        r0j = _r0_of(θ, p)
        if hps === nothing || Ggood === nothing
            # legacy / first point: (re)build the model and the approximation
            M = EPModel(Q0, sites; r0=r0j)
            if hps !== nothing && Ggood === nothing
                # first point with hp flags: apply the in-place :sites/:r0
                # mutations BEFORE the site init, so the first point is
                # initialised (and fitted) at θ₁'s values, not at whatever
                # values the passed `sites` happen to carry
                Gshell = _alloc_approx(M, Float64, backend)
                for (k, h) in enumerate(hps)
                    (h.flag === :q0_scale || h.flag === :rebuild) && continue  # base already at θ₁
                    h.apply!(Gshell, _comps(θ)[k])
                end
            end
            G = Ggood === nothing ? EPApprox(M; qr=qr, backend=backend) : warm_start(M, Ggood; backend=backend)
            paths[j] = Ggood === nothing ? :fresh : :rebuild
        else
            # hyperparameter-flagged point: apply each hp component in place
            cs = _comps(θ)
            flags = Symbol[]
            fallback = false
            for (k, h) in enumerate(hps)
                h.flag === :rebuild && (fallback = true; break)
                if h.flag === :q0_scale
                    try
                        h.apply!(G, cs[k])
                        push!(flags, :q0_scale)
                    catch            # pattern growth / type change → rebuild this point
                        fallback = true
                        break
                    end
                else
                    h.apply!(G, cs[k])
                    push!(flags, h.flag)
                end
            end
            if fallback
                M = EPModel(Q0, sites; r0=r0j)
                G = warm_start(M, Ggood; backend=backend)
                paths[j] = :rebuild
            else
                paths[j] = isempty(flags) ? :rebuild : (allequal(flags) ? flags[1] : :mixed)
            end
        end
        err = nothing
        tt = @elapsed begin
            try
                fit!(G; qr=qr, base_kw...)
                if retry && G.status !== :converged
                    # robust=:adaptive (cheap adaptive fallback ladder) instead
                    # of the fixed 3201-node trapezoid of robust=true — the
                    # retries are per-site, so the 3201-node rule dominated the
                    # warm-sweep wall clock at large n (eval/warmstart.md)
                    for extra in ((robust=:adaptive,),
                                  (robust=:adaptive, damp=min(damp0, 0.5)),
                                  (robust=:adaptive, damp=min(damp0, 0.5), power=0.5))
                        fit!(G; qr=qr, merge(base_kw, extra)...)
                        G.status === :converged && break
                    end
                end
            catch e
                err = e
            end
        end
        if err === nothing
            Ggood = G
            logml[j] = log_ml(G)
            lastδ[j] = G.lastδ
            status[j] = G.status
            μs[:, j] .= mean(G)
            sds[:, j] .= se(G)
        else
            logml[j] = NaN
            lastδ[j] = Inf
            status[j] = :error
            μs[:, j] .= 0.0
            sds[:, j] .= 1.0
        end
        tsec[j] = tt
        verbose && @info "  θ=$(θ)  logml=$(logml[j])  lastδ=$(lastδ[j])  status=$(status[j])  path=$(paths[j])  t=$(round(tt, digits=3))s"
    end
    return (θs=θs, visited=perm, logml=logml, lastδ=lastδ, status=status,
            μs=μs, sds=sds, tsec=tsec, paths=paths, G=G)
end

# compact show for the ep_grid result (exact key set)
function Base.show(io::IO, r::NamedTuple{(:θs, :visited, :logml, :lastδ, :status, :μs, :sds, :tsec, :paths, :G)})
    n = length(r.θs)
    nc = count(==(:converged), r.status)
    print(io, "EP grid over $n hyperparameter points: $nc/$n converged, logml range [",
          round(minimum(filter(isfinite, r.logml)), sigdigits=4), ", ",
          round(maximum(filter(isfinite, r.logml)), sigdigits=4), "]")
    return nothing
end
Base.show(io::IO, ::MIME"text/plain", r::NamedTuple{(:θs, :visited, :logml, :lastδ, :status, :μs, :sds, :tsec, :paths, :G)}) = show(io, r)

# ---------------------------------------------------------------------------
# Pretty-printing: compact summaries instead of dumping the raw arrays.
# The results of glm_regpath / glm_autotune are plain named tuples, so we
# specialise show on their exact key sets.
# ---------------------------------------------------------------------------

# compact rendering of a vector of numbers (truncate long grids)
function _compact_nums(v::AbstractVector; maxn::Int=6)
    r = round.(v, sigdigits=4)
    s = join(string.(r), ", ")
    length(v) > maxn && (s = join(string.(r[1:maxn]), ", ") * ", ...")
    return s
end

"""
    show(io, path)  # result of `glm_regpath`

Compact summary of a regularisation path: number of τ grid points, the τ
grid, the log marginal likelihood per point, and the best τ (max logml).
"""
function Base.show(io::IO, path::NamedTuple{(:τs, :μs, :sds, :logml, :μavg, :sdavg)})
    k = argmax(path.logml)
    print(io, "GLM regpath over tau: $(length(path.τs)) points in [$(minimum(path.τs)), $(maximum(path.τs))]")
    print(io, "\n  tau grid: ", _compact_nums(path.τs))
    print(io, "\n  logml:    ", _compact_nums(path.logml))
    print(io, "\n  best tau = $(path.τs[k]) with logml = $(path.logml[k])")
    return nothing
end
Base.show(io::IO, ::MIME"text/plain", path::NamedTuple{(:τs, :μs, :sds, :logml, :μavg, :sdavg)}) = show(io, path)

"""
    show(io, at)  # result of `glm_autotune`

Compact summary of an autotune result: the selected `τ_opt`, the log marginal
likelihood at the optimum, and the size of the underlying τ path.
"""
function Base.show(io::IO, at::NamedTuple{(:τ_opt, :G, :path)})
    print(io, "GLM autotune: tau_opt = $(at.τ_opt), logml at tau_opt = $(maximum(at.path.logml)) ",
          "(max over a $(length(at.path.τs))-point tau path)")
    return nothing
end
Base.show(io::IO, ::MIME"text/plain", at::NamedTuple{(:τ_opt, :G, :path)}) = show(io, at)
