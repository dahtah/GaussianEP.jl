# ===========================================================================
# Derivatives of log_ml(G) wrt hyperparameters at the EP fixed point.
#
# Theory (Seeger 2005, "Expectation Propagation for exponential families",
# pdf/seeger05.pdf, §"hyperparameters"): with L = Σᵢ log Cᵢ + Φ(θ) − Φ(θ⁽⁰⁾)
# — which is exactly the code's assembly
#     log_ml(G) = logZ(Q, r) − logZ0 + Σᵢ logzᵢ ,
#   θ = (Q, r) the total natural parameters, θ⁽⁰⁾ = (τ·Q0, r0) the base,
#   logzᵢ = log Cᵢ the per-site evidence terms — the EP fixed-point conditions
# make the implicit dependence through the site parameters θ⁽ⁱ⁾ drop out of
# the total derivative ("the site parameters can be considered fixed"):
#
#   d log_ml / dθ = E_q[∂θ log base] − E_{q0}[∂θ log base]            (base θ)
#                 + Σᵢ E_{tiltedᵢ}[∂θ log fᵢ(η; θ)]                    (site θ)
#
# where q = N(μ, Σ) is the EP approximation, q0 = N(μ0, Σ0) the base measure,
# and tiltedᵢ(η) ∝ fᵢ(η;θ)·N(η; cavityᵢ) is the tilted distribution at the
# fixed-point cavity of site i. Written out for the base natural parameters
# θ⁽⁰⁾ = (Q0_eff, r0) with log base = −½x'Q0_eff x + r0'x:
#
#   d log_ml/dθ = −½ tr((Σ + μμ' − Σ0 − μ0μ0') dQ0_eff) + (μ − μ0)' dr0
#
# (Seeger: ∇_{θ⁽⁰⁾} L = η − η⁽⁰⁾ with sufficient statistic φ(x) = (−½xx', x),
# i.e. η = (−½(Σ+μμ'), μ), η⁽⁰⁾ = (−½(Σ0+μ0μ0'), μ0)). Note the μμ' and
# base-measure terms: the naive "−½ tr(Σ dQ0) + μ' dr0" is NOT the gradient
# of log_ml (it misses −½μ'dQ0μ and the −logZ0 subtraction +½tr(Σ0 dQ0) +
# ½μ0'dQ0μ0 − μ0'dr0) — verified against finite differences (LOGML_DERIVS.md).
#
# Site hyperparameters (GLik :σ, PoisLikA :a, NonEdgeLik :τ, SpikeSlabLik
# :w/:τ2, LaplaceLik :λ, HardSphere :R, Site :offset, ...): the per-site
# contribution is ∂ logzᵢ/∂θ = E_tiltedᵢ[∂θ log fᵢ(η;θ)] (Seeger:
# ∂L/∂α = Σⱼ E_{P̂ⱼ}[∂α log tⱼ], P̂ⱼ ∝ tⱼ Q_{\j}), computed by quadrature
# at the fixed-point cavity (nodes remapped from `qr`, same machinery as
# src/moments.jl) with ∂θ log fᵢ from per-likelihood analytic methods
# (`dlog_dens_dθ`) where easy, and analytic closed forms (`_site_grad_analytic`)
# for factors that are not plain densities (SpikeSlabLik mixture, HardSphere
# indicator — there the derivative is distributional / a boundary term).
#
# VALIDATION (test/logml_derivs.jl, LOGML_DERIVS.md): central finite
# differences of log_ml over fine θ grids with warm-started fits agree with
# these formulas to rel err ~1e-9 (Poisson GMRF τ sweep, GLik σ sweep,
# LGM NonEdgeLik τ, spike-and-slab w) — the fixed-point theorem: at
# convergence the derivative with site parameters held fixed (only the
# explicit θ-dependence) equals the total derivative with site parameters
# refit.
# ===========================================================================

# --- tr(Σ dQ0) on each state backend ---------------------------------------
# Dense/cholesky keep a full Σ; the sparse backend serves Σ only on the
# Cholesky-factor pattern (selected inversion), so a sparse dQ0 whose pattern
# fits the factor pattern is traced exactly and cheaply, a Diagonal dQ0 via
# the marginal variances, and anything else falls back to materializing Σ
# (O(p³) — documented).
_tr_cov_dQ(st::DenseState, dQ0::AbstractMatrix) = dot(st.Σ, dQ0)   # = tr(Σ' dQ0) = tr(Σ dQ0), Σ symmetric
_tr_cov_dQ(st::CholeskyState, dQ0::AbstractMatrix) = dot(Matrix(getproperty(st, :Σ)), dQ0)
function _tr_cov_dQ(st::SparseState, dQ0::AbstractMatrix)
    if dQ0 isa Diagonal
        return dot(diag(dQ0), marginal_variances(st))
    end
    dQs = dQ0 isa AbstractSparseMatrix ? dQ0 : sparse(dQ0)
    Σsel = selected_inverse(st)               # Σ on the factor pattern, original order
    if _pattern_within(dQs, Σsel)             # every stored dQ0 entry is served
        return dot(Σsel, dQs)
    end
    return dot(Matrix(cov(st)), Matrix(dQ0))  # fallback: materialize Σ, O(p³)
end

# --- base-measure side: tr(Σ0 dQ0) and μ0 for the base N(μ0, Σ0) ------------
# Q0e = τ·Q0 is the EFFECTIVE base precision. PD base → ordinary inverse;
# PSD-singular base (intrinsic GMRF, src/intrinsic.jl) → Moore–Penrose pseudo
# (same convention as _base_logZ0: null eigenvalues contribute 0 to Σ0, and r0
# is required ⟂ null(Q0) there). Returns (tr(Σ0 dQ0), μ0).
function _base_grad_terms(Q0e::AbstractMatrix, r0::AbstractVector, dQ0::AbstractMatrix)
    p = size(Q0e, 1)
    if Q0e isa Diagonal
        d = diag(Q0e)
        μ0 = r0 ./ d
        return (dot(diag(dQ0), inv.(d)), μ0)   # Σ0 diagonal: only diag(dQ0) enters the trace
    end
    if Q0e isa SparseMatrixCSC
        F0 = try
            ldlt(Symmetric(Q0e))
        catch e
            (e isa PosDefException || e isa ZeroPivotException) || rethrow()
            nothing
        end
        if F0 !== nothing && isfinite(logdet(F0))
            μ0 = F0 \ r0
            dQs = dQ0 isa AbstractSparseMatrix ? dQ0 : sparse(dQ0)
            if dQ0 isa Diagonal
                return (dot(diag(dQ0), takahashi_diag(F0)), μ0)
            end
            Z, perm = takahashi_selected_inverse(F0)
            Σ0sel = Z[invperm(perm), invperm(perm)]
            if _pattern_within(dQs, Σ0sel)
                return (dot(Σ0sel, dQs), μ0)
            end
            Σ0 = Matrix(F0 \ Matrix{Float64}(I, p, p))
            return (dot(Σ0, dQ0), μ0)
        end
        # singular base: dense pseudo-inverse fallback (mirrors _base_logZ0)
        Q = Matrix{Float64}(Q0e)
        F = eigen(Symmetric(Q))
        tol = 100*eps()*max(maximum(F.values), 1e-300)
        keep = F.values .> tol
        Σ0 = Symmetric(F.vectors[:, keep] * Diagonal(1 ./ F.values[keep]) * F.vectors[:, keep]')
        μ0 = Vector(Σ0 * r0)
        return (dot(Matrix(Σ0), dQ0), μ0)
    end
    # dense base
    Q = Matrix{Float64}(Q0e)
    C = try
        cholesky(Symmetric(Q))
    catch e
        e isa PosDefException || rethrow()
        F = eigen(Symmetric(Q))
        tol = 100*eps()*max(maximum(F.values), 1e-300)
        keep = F.values .> tol
        Σ0 = Symmetric(F.vectors[:, keep] * Diagonal(1 ./ F.values[keep]) * F.vectors[:, keep]')
        μ0 = Vector(Σ0 * r0)
        return (dot(Matrix(Σ0), dQ0), μ0)
    end
    Σ0 = inv(C)
    μ0 = C \ r0
    return (dot(Σ0, dQ0), μ0)
end

"""
    logml_grad(G::EPApprox, dQ0::AbstractMatrix, dr0::AbstractVector) -> Float64
    logml_grad(G::EPApprox, dQ0::AbstractMatrix)                       -> Float64

Base-measure part of `d log_ml(G)/dθ` at the EP fixed point (Seeger 2005;
see the header of src/derivs.jl):

    d log_ml/dθ = −½ tr((Σ + μμ' − Σ0 − μ0μ0') dQ0) + (μ − μ0)' dr0

where `dQ0`, `dr0` are the derivatives of the **effective** base natural
parameters `(G.state.τ * G.model.Q0, G.model.r0)` wrt the scalar
hyperparameter θ, `Σ = Q⁻¹`, `μ = Σr` the posterior moments of the EP
approximation, and `Σ0 = (τ·Q0)⁻¹`, `μ0 = Σ0·r0` the base-measure moments
(pseudo-inverse convention for a singular `Q0`, as in `log_ml`'s `logZ0`).
The `dr0`-only form `logml_grad(G, dQ0)` takes `dr0 = 0`.

This is the full gradient contribution of a hyperparameter that enters only
through the base measure — only the EXPLICIT θ-dependence survives at the EP
fixed point (the site-parameter dependence vanishes to first order, Seeger
2005), so no refit / `dξ/dθ` is needed. Validated against central finite
differences of `log_ml` with warm-started refits to rel err ~1e-9
(test/logml_derivs.jl).

On the sparse backend `tr(Σ dQ0)` is computed from the selected inverse on the
Cholesky-factor pattern when `pattern(dQ0)` fits (and from the marginal
variances when `dQ0` is `Diagonal`); otherwise Σ is materialized once
(O(p³), documented). The base side `tr(Σ0 dQ0)` uses the same routing on a
fresh factorization of `τ·Q0`.

Example: for the common scaling `Q0_eff = τ·Q̃0` use [`logml_grad_tau`](@ref).
"""
function logml_grad(G::EPApprox, dQ0::AbstractMatrix, dr0::AbstractVector)
    st = G.state
    M = G.model
    p = dim(G)
    size(dQ0) == (p, p) || throw(DimensionMismatch("logml_grad: dQ0 is $(size(dQ0)), expected $p×$p"))
    length(dr0) == p || throw(DimensionMismatch("logml_grad: dr0 has length $(length(dr0)), expected $p"))
    μ = mean(G)
    trΣdQ0 = _tr_cov_dQ(st, dQ0)
    trΣ0dQ0, μ0 = _base_grad_terms(st.τ .* M.Q0, M.r0, dQ0)
    return -0.5*(trΣdQ0 + dot(μ, dQ0 * μ) - trΣ0dQ0 - dot(μ0, dQ0 * μ0)) + dot(μ - μ0, dr0)
end
logml_grad(G::EPApprox, dQ0::AbstractMatrix) = logml_grad(G, dQ0, zeros(dim(G)))

"""
    logml_grad_tau(G::EPApprox, Q̃0::AbstractMatrix) -> Float64

Convenience for the common base-measure scaling `Q0_eff = τ·Q̃0` (the
`glm_regpath` / `ep_grid(...; hp=[:q0_scale])` convention, with `Q̃0` the
unscaled base carried by `G.model.Q0` and `τ = G.state.τ`, or `Q̃0` any
matrix such that `Q0_eff = τ·Q̃0`): since `d(τ·Q̃0)/dτ = Q̃0` and `dr0/dτ = 0`,

    d log_ml/dτ = logml_grad(G, Q̃0, zeros(dim(G)))
            = −½ tr((Σ + μμ' − Σ0 − μ0μ0') Q̃0).
"""
logml_grad_tau(G::EPApprox, Q̃0::AbstractMatrix) = logml_grad(G, Q̃0, zeros(dim(G)))

# --- per-site likelihood-hyperparameter gradient ----------------------------
# ∂θ log_dens of the factor wrt a likelihood hyperparameter. Analytic methods
# for the built-in likelihoods (the fields are Float64 so a generic
# ForwardDiff-through-reconstruction cannot carry a Dual — custom likelihoods
# should define GaussianEP.dlog_dens_dθ(lik, name, η, y), e.g. via ForwardDiff
# on a reconstructed likelihood with a Real-typed field).

# GLik(σ): log_dens = −.5*((η−y)/σ)² − log σ − .5*log 2π  →  ∂σ = (η−y)²/σ³ − 1/σ
function dlog_dens_dθ(g::GLik, name::Symbol, η::Real, y)
    name === :σ || return _dlog_dens_dθ_error(g, name)
    return (η - y)^2 / g.σ^3 - 1 / g.σ
end
# TightConstraintLik(σ) (src/intrinsic.jl): same kernel, scalar and vector η
function dlog_dens_dθ(l::TightConstraintLik, name::Symbol, η::Real, y::Real)
    name === :σ || return _dlog_dens_dθ_error(l, name)
    return (η - y)^2 / l.σ^3 - 1 / l.σ
end
function dlog_dens_dθ(l::TightConstraintLik, name::Symbol, η::AbstractVector, y::AbstractVector)
    name === :σ || return _dlog_dens_dθ_error(l, name)
    return sum(abs2, (η .- y)) / l.σ^3 - length(η) / l.σ
end
# PoisLikA(a): log_dens = y(η + log a) − a e^η − lgamma(y+1)  →  ∂a = y/a − e^η
function dlog_dens_dθ(l::PoisLikA, name::Symbol, η::Real, y)
    name === :a || return _dlog_dens_dθ_error(l, name)
    return y / l.a - exp(η)
end
# NonEdgeLik(τ) (src/lgm.jl): log_dens = log(−expm1(−τ‖η‖²))
#   → ∂τ = ‖η‖² / expm1(τ‖η‖²)   (limit 1/τ at η = 0)
function dlog_dens_dθ(l::NonEdgeLik, name::Symbol, η, y)
    name === :τ || return _dlog_dens_dθ_error(l, name)
    r2 = dot(η, η)
    t = l.tau * r2
    return t == 0.0 ? 1 / l.tau : r2 / expm1(t)
end
# LaplaceLik(λ): log_dens = log(λ/2) − λ|η − c|  →  ∂λ = 1/λ − |η − c|
function dlog_dens_dθ(l::LaplaceLik, name::Symbol, η::Real, y)
    name === :λ || return _dlog_dens_dθ_error(l, name)
    return 1 / l.λ - abs(η - _laplace_c(y))
end
# RepulseLik(β, H; center): log_dens = −β H(‖η − center‖)  →  ∂β = −H(‖η − center‖)
function dlog_dens_dθ(r::RepulseLik, name::Symbol, η, y)
    name === :β || return _dlog_dens_dθ_error(r, name)
    return -r.H(norm(r.center === nothing ? η : η .- r.center))
end

_dlog_dens_dθ_error(lik, name) = throw(ArgumentError(
    "$(typeof(lik)): no analytic dlog_dens_dθ for :$name; supported: " *
    join((":" * string(s) for s in lik_hyperpar_names(typeof(lik))), ", ")))

# generic fallback: ForwardDiff through a reconstructed likelihood
# (works when the positional constructor accepts the Dual, e.g. user
# likelihoods with Real-typed / untyped hyperparameter fields)
function dlog_dens_dθ(lik::Likelihood, name::Symbol, η, y)
    name ∈ fieldnames(typeof(lik)) || _dlog_dens_dθ_error(lik, name)
    val = getfield(lik, name)
    val isa Real || throw(ArgumentError("$(typeof(lik)): :$name is not a real-valued field; define GaussianEP.dlog_dens_dθ(::$typeof(lik), ::Symbol, η, y)"))
    return ForwardDiff.derivative(v -> log_dens(_replace_field(lik, name, v), η, y), val)
end

# rebuild a likelihood with one field replaced (default: positional constructor)
function _replace_field(lik, name::Symbol, v)
    T = typeof(lik)
    idx = findfirst(==(name), fieldnames(T))
    idx === nothing && throw(ArgumentError("$(T) has no field :$name"))
    vals = Any[getfield(lik, i) for i in 1:fieldcount(T)]
    vals[idx] = v
    return T(vals...)
end

# site-level: :offset shifts η = A*x + offset, so ∂offset log f = ∂η log f
_dlog_dens_dθ(s::Site, name::Symbol, η::Real) =
    name === :offset ? ForwardDiff.derivative(ξ -> log_dens(s.lik, ξ, s.y), η) :
                       dlog_dens_dθ(s.lik, name, η, s.y)
function _dlog_dens_dθ(s::Site, name::Symbol, η::AbstractVector)
    name === :offset ? ForwardDiff.gradient(ξ -> log_dens(s.lik, ξ, s.y), η) :
                       dlog_dens_dθ(s.lik, name, η, s.y)
end

# --- analytic per-site gradients for non-density factors -------------------
# SpikeSlabLik: f = w δ₀ + (1−w) N(0, τ2) — the tilted normalizer is
# lz = logaddexp(lspike, lslab) with (rank 1, cavity N(m1, s2))
#   lspike = log w − .5*(m1²/s2 + log(2π s2)),
#   lslab  = log(1−w) − .5*(m1²/(s2+τ2) + log(2π(s2+τ2))),
# and ∂ lz/∂θ = (1/z)∫ (∂θ f) q_cavity (distributional derivative of the
# mixture — the quadrature path through log_dens would only see the slab).
function _site_grad_analytic(l::SpikeSlabLik, y, m::AbstractVector, S::AbstractMatrix, name::Symbol)
    (name === :w || name === :τ2) || return nothing
    length(m) == 1 || throw(ArgumentError("SpikeSlabLik logml_grad_site implemented for rank-1 sites, got rank $(length(m))"))
    m1 = m[1]; s2 = S[1, 1]
    w, τ2 = l.w, l.τ2
    lspike = log(w) - .5*(m1^2/s2 + log(2π*s2))
    lslab = log1p(-w) - .5*(m1^2/(s2+τ2) + log(2π*(s2+τ2)))
    lz = logaddexp(lspike, lslab)
    if name === :w
        return exp(lspike - lz)/w - exp(lslab - lz)/(1 - w)
    else
        return exp(lslab - lz) * 0.5*(m1^2/(s2+τ2)^2 - 1/(s2+τ2))
    end
end
# HardSphere(R): indicator of [−R, R]; lz = log(Φ(b) − Φ(a)) with
# a = (−R−m1)/s, b = (R−m1)/s — the derivative is the boundary term
#   ∂lz/∂R = (φ(a) + φ(b)) / (s (Φ(b) − Φ(a))).
function _site_grad_analytic(h::HardSphere, y, m::AbstractVector, S::AbstractMatrix, name::Symbol)
    name === :R || return nothing
    length(m) == 1 || throw(ArgumentError("HardSphere logml_grad_site implemented for rank-1 sites, got rank $(length(m))"))
    m1 = m[1]; s2 = S[1, 1]
    s = sqrt(s2); R = h.R
    a = (-R - m1)/s; b = (R - m1)/s
    Z = _normcdf(b) - _normcdf(a)
    !(Z > 0) && return NaN
    return (exp(_normlogpdf(a)) + exp(_normlogpdf(b))) / (s * Z)
end
_site_grad_analytic(lik, y, m, S, name) = nothing   # → generic quadrature path

# --- E_tilted[g] by quadrature at a Gaussian cavity -------------------------
# Nodes remapped from `qr` to the cavity N(m, S) exactly as in
# _tm1_scalar_d / _tilted_quad_diag (src/moments.jl): E = Σₙ aₙ g(ηₙ) with
# aₙ = exp(log_dens(ηₙ) + logwₙ − lz) (signed weights for Smolyak grids).
function _tilted_expect_1d(gfun, lik::Likelihood, y, m1::Real, s2::Real, qr::QuadRule)
    qr.grid === nothing || throw(ArgumentError("sparse-grid rule (smolyak_rule(level, d≥2)) used on a rank-1 site; use smolyak_rule(level, 1) for rank-1 sites"))
    k = length(qr.x)
    sq = sqrt(s2)
    lws = Vector{Float64}(undef, k)
    lz = -Inf
    @inbounds for j in 1:k
        lw = log_dens(lik, sq*qr.x[j] + m1, y) + qr.logw[j]
        lws[j] = lw
        lz = logaddexp(lz, lw)
    end
    isfinite(lz) || return NaN
    E = 0.0
    @inbounds for j in 1:k
        E += exp(lws[j] - lz) * gfun(sq*qr.x[j] + m1)
    end
    return E
end

function _tilted_expect_d(gfun, lik::Likelihood, y, m::AbstractVector, S::AbstractMatrix, qr::QuadRule)
    d = length(m)
    d <= 3 || throw(ArgumentError("tensor quadrature supports rank ≤ 3, got rank $d"))
    L = try
        cholesky(Symmetric(Matrix{Float64}(S))).L
    catch
        F = eigen(Symmetric(Matrix{Float64}(S)))
        cholesky(Symmetric(F.vectors * Diagonal(clamp.(F.values, 1e-12, Inf)) * F.vectors')).L
    end
    mv = Vector{Float64}(m)
    sgn = qr.grid === nothing ? nothing : sign.(qr.w)
    if qr.grid === nothing
        k = length(qr.x)
        npts = k^d
        lws = Vector{Float64}(undef, npts)
        ηs = Vector{Vector{Float64}}(undef, npts)
        for (n, I) in enumerate(CartesianIndices(ntuple(_ -> 1:k, d)))
            η = mv .+ L * [qr.x[I[j]] for j in 1:d]
            ηs[n] = η
            lws[n] = log_dens(lik, η, y) + sum(log(qr.w[I[j]]) for j in 1:d)
        end
        lz = logsumexp(lws)
        a = sgn === nothing ? exp.(lws .- lz) : sgn .* exp.(lws .- lz)
    else
        Z = qr.grid
        size(Z, 1) == d || throw(ArgumentError("quadrature grid has $(size(Z,1)) rows but the site has rank $d"))
        npts = size(Z, 2)
        lws = Vector{Float64}(undef, npts)
        ηs = Vector{Vector{Float64}}(undef, npts)
        for n in 1:npts
            η = mv .+ L * view(Z, :, n)
            ηs[n] = η
            lws[n] = log_dens(lik, η, y) + qr.logw[n]
        end
        lse = logsumexp(lws)
        s = 0.0
        @inbounds for n in 1:npts
            s += sign(qr.w[n]) * exp(lws[n] - lse)
        end
        isfinite(lse) && s > 0 || return NaN
        lz = lse + log(s)
        a = sgn .* exp.(lws .- lse)
    end
    isfinite(lz) || return NaN
    # gfun may return a scalar or a vector (e.g. rank-d :offset gradient)
    return mapreduce(n -> a[n] * gfun(ηs[n]), +, 1:npts)
end

_tilted_expect(gfun, lik, y, m::AbstractVector, S::AbstractMatrix, qr::QuadRule) =
    length(m) == 1 ? _tilted_expect_1d(gfun, lik, y, m[1], S[1, 1], qr) :
                     _tilted_expect_d(gfun, lik, y, m, S, qr)

"""
    logml_grad_site(G::EPApprox, i::Int, name::Symbol; qr=QuadRule(40)) -> Float64

Per-site contribution to `d log_ml(G)/dθ` for a **likelihood (or site)
hyperparameter** `name` of site `i` (names via `lik_hyperpar_names`, plus
`:offset` at the site level): at the EP fixed point

    ∂ log_ml / ∂θ ⊇ ∂ logzᵢ/∂θ = E_tiltedᵢ[∂θ log fᵢ(η; θ)],

the expectation under the **tilted** distribution `fᵢ(η;θ)·N(η; cavityᵢ)` at
the fixed-point cavity of site `i` (Seeger 2005: ∂L/∂α = Σⱼ E_{P̂ⱼ}[∂α log tⱼ]).
Computed by quadrature at the cavity (nodes remapped from `qr`, the same
machinery as `tilted_moments` in src/moments.jl) with `∂θ log fᵢ` from the
per-likelihood analytic `dlog_dens_dθ` (GLik `:σ`, TightConstraintLik `:σ`,
PoisLikA `:a`, NonEdgeLik `:τ`, LaplaceLik `:λ`, RepulseLik `:β`, generic
ForwardDiff fallback) — or, for factors that are not plain densities, from
an analytic closed form (`_site_grad_analytic`: SpikeSlabLik `:w`/`:τ2`,
HardSphere `:R` boundary term). Pass a finer `qr` (e.g. `trap_rule(8,801)`)
for kinked factors, matching the `qr` used in the fit.

Sum over sites for a shared likelihood hyperparameter (e.g. all sites of a
`glm_model` share one `GLik` object, so `sum(logml_grad_site.(Ref(G), 1:nsites, :σ))`),
or use the keyword form of [`logml_grad`](@ref) which does it for you.
"""
function logml_grad_site(G::EPApprox, i::Int, name::Symbol; qr::QuadRule=QuadRule(40))
    s = G.model.sites[i]
    if !(name === :offset || name ∈ lik_hyperpar_names(typeof(s.lik)))
        throw(ArgumentError("site $i ($(typeof(s.lik))): :$name is not a settable hyperparameter; " *
              "supported: :offset, " * join((":" * string(n) for n in lik_hyperpar_names(typeof(s.lik))), ", ")))
    end
    cv = cavity(G, i, 1.0)                    # fixed-point cavity (full site removed)
    m = Vector{Float64}(cv.m) .+ s.offset      # η-space cavity mean (offset shift)
    S = Matrix{Float64}(cv.S)
    a = _site_grad_analytic(s.lik, s.y, m, S, name)
    a !== nothing && return a
    gfun = η -> _dlog_dens_dθ(s, name, η)
    return _tilted_expect(gfun, s.lik, s.y, m, S, qr)
end

"""
    logml_grad(G::EPApprox; dQ0=nothing, dr0=nothing, site=nothing, qr=QuadRule(40)) -> Float64

Total `d log_ml(G)/dθ` at the EP fixed point for a scalar hyperparameter θ
that enters through the base measure and/or through site factors:

- `dQ0`, `dr0` — derivatives of the effective base natural parameters
  `(G.state.τ * G.model.Q0, G.model.r0)` wrt θ (base part,
  [`logml_grad(G, dQ0, dr0)`](@ref); either may be `nothing` = zero);
- `site` — a `(i, name)` pair or a vector of pairs, summing
  [`logml_grad_site`](@ref) over those sites;
- `qr` — quadrature rule for the per-site tilted expectations.

At the EP fixed point only the explicit θ-dependence survives (Seeger 2005):
the site-parameter dependence vanishes to first order, so the result equals
the total derivative of `log_ml` under refit — validated against central
finite differences with warm-started fits (test/logml_derivs.jl,
LOGML_DERIVS.md). Example: `Q0 = τ·Q̃0` plus a shared `GLik(σ)` noise:

```julia
logml_grad(G; dQ0=Q̃0)                                  # d log_ml/dτ for Q0 = τ·Q̃0  (≡ logml_grad_tau(G, Q̃0))
logml_grad(G; site=[(i, :σ) for i in 1:nsites(G)])     # d log_ml/dσ for a shared GLik(σ)
logml_grad(G; dQ0=Q̃0, site=[(i, :σ) for i in 1:nsites(G)])   # both parts at once
```
"""
function logml_grad(G::EPApprox; dQ0=nothing, dr0=nothing, site=nothing, qr::QuadRule=QuadRule(40))
    (dQ0 !== nothing || dr0 !== nothing || site !== nothing) ||
        throw(ArgumentError("logml_grad(G): give at least one of dQ0=, dr0=, site="))
    g = 0.0
    if dQ0 !== nothing || dr0 !== nothing
        g += logml_grad(G,
                        dQ0 === nothing ? zeros(dim(G), dim(G)) : dQ0,
                        dr0 === nothing ? zeros(dim(G)) : dr0)
    end
    if site !== nothing
        pairs = site isa Tuple ? (site,) : site
        for (i, name) in pairs
            g += logml_grad_site(G, Int(i), name; qr=qr)
        end
    end
    return g
end
