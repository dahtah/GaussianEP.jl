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
# QuantileLik(α, σ): log_dens = log(α(1-α)) − log σ − ρ_α(y-η)/σ, ρ_α(u) = u(α - (u<0))
#   ∂α = 1/α − 1/(1-α) − (y-η)/σ   (∂α ρ_α(u) = u a.e., the kink is α-independent)
#   ∂σ = −1/σ + ρ_α(y-η)/σ²
function dlog_dens_dθ(l::QuantileLik, name::Symbol, η::Real, y::Real)
    u = y - η
    name === :α && return 1/l.α - 1/(1-l.α) - u/l.σ
    name === :σ && return -1/l.σ + _checkloss(u, l.α)/l.σ^2
    return _dlog_dens_dθ_error(l, name)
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

**Default rule**: `QuadRule(40)` for smooth factors, but
`trap_rule(8.0, 801)` automatically for KINKED factors
(`_is_kinked`: `LaplaceLik`, `QuantileLik`) — Gauss–Hermite under-resolves
the kink in the tilted expectation (rel err ~1e-3-1e-2 with `QuadRule(40)`,
while the tilted moments themselves stay exact through the analytic rule).
An explicitly passed `qr` is always honoured as-is.

Sum over sites for a shared likelihood hyperparameter (e.g. all sites of a
`glm_model` share one `GLik` object, so `sum(logml_grad_site.(Ref(G), 1:nsites, :σ))`),
or use the keyword form of [`logml_grad`](@ref) which does it for you.
"""
function logml_grad_site(G::EPApprox, i::Int, name::Symbol; qr=nothing)
    s = G.model.sites[i]
    if !(name === :offset || name ∈ lik_hyperpar_names(typeof(s.lik)))
        throw(ArgumentError("site $i ($(typeof(s.lik))): :$name is not a settable hyperparameter; " *
              "supported: :offset, " * join((":" * string(n) for n in lik_hyperpar_names(typeof(s.lik))), ", ")))
    end
    # kinked factors (LaplaceLik, QuantileLik): GH nodes under-resolve the
    # kink in the tilted expectation of ∂θ log f — default to a trapezoid rule
    qr === nothing && (qr = _is_kinked(s.lik) ? trap_rule(8.0, 801) : QuadRule(40))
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
- `qr` — quadrature rule for the per-site tilted expectations. Default
  `nothing` = per-site smart default (`QuadRule(40)`, but
  `trap_rule(8.0, 801)` for kinked factors — see [`logml_grad_site`](@ref)).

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
function logml_grad(G::EPApprox; dQ0=nothing, dr0=nothing, site=nothing, qr=nothing)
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

# ===========================================================================
# Per-site AUTODIFF derivatives of the TILTED MOMENTS — site_moment_grad /
# site_moment_grad_θ. These are the per-site building blocks of the IFT
# site-parameter derivatives dq/dθ = −(∂H/∂q)⁻¹∂H/∂θ at the EP fixed point
# (H_i(q;θ) = dQ_i(q;θ) − q_i = 0, all sites at the common state; the chain
# rule through the cavity/state is analytic — see eval/site_param_derivs2.jl
# and SITE_PARAM_DERIVS2.md). On their own they give d(site moments)/dθ with
# NO Jacobian solve — one ForwardDiff evaluation per site — useful for
# hyperparameter sensitivity / autotune / warm-start diagnostics.
#
# Dual-safety: the rank-1 scalar moment path (_tm1_scalar_d) and all analytic
# rank-1 rules (_tm1_analytic: GLik, IsingLik, ProbitLik, HardSphere,
# SpikeSlabLik, LaplaceLik, TightConstraintLik) are ForwardDiff-dual safe as
# written (logaddexp/logsumexp/log1pexp/expm1/erfc/erfcx/tanh all have Dual
# rules; verified in eval/probe_dual.jl). Two paths needed eltype-generic
# fixes: the rank-d quadrature accumulators (_tilted_quad_diag now promotes
# the eltype instead of hardcoding Float64 — bit-identical on the Float64 hot
# path) and the NonEdgeLik analytic rule (_noneedge_analytic_τ in src/lgm.jl,
# eltype-generic, τ parameterized — bit-identical on the hot path).
#
# A likelihood hyperparameter θ cannot be carried as a Dual in the likelihood
# struct (fields are Float64), so the HyperLik wrapper below parameterizes
# log_dens (and the analytic tilted rules) in θ directly; the EXISTING
# dispatchers then run unchanged with the Dual threaded through.
# ===========================================================================

# wrapper likelihood carrying a (possibly Dual) hyperparameter value
struct HyperLik{L<:Likelihood} <: Likelihood
    lik :: L
    name :: Symbol
    θ :: Any
end

# dual-safe log_dens wrt a scalar hyperparameter θ (Val(name)), per built-in
# likelihood — mirrors log_dens with the field replaced by θ
_log_dens_θ(lik, name::Val, θ, η, y) = throw(ArgumentError(
    "_log_dens_θ: no dual-safe rule for $(typeof(lik)) :$(name) — define one " *
    "(or GaussianEP.dlog_dens_dθ-style analytic rule) for this likelihood"))
_log_dens_θ(::GLik, ::Val{:σ}, θ, η, y) = -.5*((η - y)/θ)^2 - log(θ) - .5*log(2π)
_log_dens_θ(l::TightConstraintLik, n::Val{:σ}, θ, η::Real, y::Real) = _log_dens_θ(GLik(1.0), n, θ, η, y)
function _log_dens_θ(l::TightConstraintLik, n::Val{:σ}, θ, η::AbstractVector, y::AbstractVector)
    return -.5*sum(abs2, (η .- y)/θ) - length(η)*(log(θ) + .5*log(2π))
end
_log_dens_θ(::PoisLikA, ::Val{:a}, θ, η, y) = y*(η + log(θ)) - θ*exp(η) - lgamma(1.0 + y)
function _log_dens_θ(::NonEdgeLik, ::Val{:τ}, θ, η::Real, y)
    t = -expm1(-θ*η^2)
    return t > 0 ? log(t) : -Inf
end
function _log_dens_θ(::NonEdgeLik, ::Val{:τ}, θ, η::AbstractVector, y)
    t = -expm1(-θ*dot(η, η))
    return t > 0 ? log(t) : -Inf
end
_log_dens_θ(::LaplaceLik, ::Val{:λ}, θ, η, y) = log(θ/2) - θ*abs(η - _laplace_c(y))
# QuantileLik: dual-safe log_dens with α or σ replaced by a (possibly Dual) θ
function _log_dens_θ(l::QuantileLik, ::Val{:α}, θ, η::Real, y::Real)
    return log(θ*(1-θ)) - log(l.σ) - _checkloss(y - η, θ)/l.σ
end
function _log_dens_θ(l::QuantileLik, ::Val{:σ}, θ, η::Real, y::Real)
    return log(l.α*(1-l.α)) - log(θ) - _checkloss(y - η, l.α)/θ
end
function _log_dens_θ(r::RepulseLik, ::Val{:β}, θ, η, y)
    return -θ * r.H(norm(r.center === nothing ? η : η .- r.center))
end
_log_dens_θ(l::SpikeSlabLik, ::Val{:w}, θ, η, y) = log1p(-θ) - .5*(η^2/l.τ2 + log(2π*l.τ2))
_log_dens_θ(l::SpikeSlabLik, ::Val{:τ2}, θ, η, y) = log1p(-l.w) - .5*(η^2/θ + log(2π*θ))
_log_dens_θ(::HardSphere, ::Val{:R}, θ, η, y) = abs(η) <= θ ? 0.0 : -Inf

# current value of a settable hyperparameter (NonEdgeLik's field is `tau`,
# the public name is :τ)
_lik_hyperpar_val(l::NonEdgeLik, ::Val{:τ}) = l.tau
_lik_hyperpar_val(lik, name::Val{s}) where {s} = s ∈ fieldnames(typeof(lik)) ? getfield(lik, s) :
    throw(ArgumentError("$(typeof(lik)): no field for hyperparameter :$s"))

# θ-parameterized analytic rank-1 tilted rules (mirror src/moments.jl with
# the hyperparameter as a free scalar — dual-safe arithmetic only)
_tm1_analytic_θ(lik, name::Val, θ, y, m1, s2, power) = nothing    # → quadrature with _log_dens_θ
function _tm1_analytic_θ(::GLik, ::Val{:σ}, θ, y, m1, s2, power)
    α = power
    a = α / θ^2
    Λ = 1/s2 + a
    μ = (m1/s2 + a*y)/Λ
    σ2 = 1/Λ
    lz = -.5*α*(log(2π) + 2*log(θ)) + .5*log(2π/a) - .5*(y-m1)^2/(s2+1/a) - .5*log(2π*(s2+1/a))
    (lz, μ, σ2)
end
_tm1_analytic_θ(l::TightConstraintLik, n::Val{:σ}, θ, y::Real, m1, s2, power) =
    _tm1_analytic_θ(GLik(1.0), n, θ, y, m1, s2, power)
function _tm1_analytic_θ(l::SpikeSlabLik, ::Val{:w}, θ, y, m1, s2, power)
    α = power
    τ2 = l.τ2/α
    lspike = log(θ) - .5*(m1^2/s2 + log(2π*s2))
    lslab = log1p(-θ) - .5*(m1^2/(s2+τ2) + log(2π*(s2+τ2)))
    lz = logaddexp(lspike, lslab)
    a = exp(lslab - lz)
    μs = m1*τ2/(τ2+s2); vs = τ2*s2/(τ2+s2)
    (lz, a*μs, max(a*(μs^2 + vs) - (a*μs)^2, 1e-14))
end
function _tm1_analytic_θ(l::SpikeSlabLik, ::Val{:τ2}, θ, y, m1, s2, power)
    α = power
    τ2 = θ/α
    lspike = log(l.w) - .5*(m1^2/s2 + log(2π*s2))
    lslab = log1p(-l.w) - .5*(m1^2/(s2+τ2) + log(2π*(s2+τ2)))
    lz = logaddexp(lspike, lslab)
    a = exp(lslab - lz)
    μs = m1*τ2/(τ2+s2); vs = τ2*s2/(τ2+s2)
    (lz, a*μs, max(a*(μs^2 + vs) - (a*μs)^2, 1e-14))
end
function _tm1_analytic_θ(h::HardSphere, ::Val{:R}, θ, y, m1, s2, power)
    s = sqrt(s2); R = θ
    a = (-R - m1)/s; b = (R - m1)/s
    Z = _normcdf(b) - _normcdf(a)
    !(Z > 0) && return (-Inf, m1, s2)
    φa = exp(_normlogpdf(a)); φb = exp(_normlogpdf(b))
    lz = log(Z)
    μ = m1 + s*(φa - φb)/Z
    σ2 = max(s2*(1 + (a*φa - b*φb)/Z - ((φa - φb)/Z)^2), 1e-14)
    (lz, μ, σ2)
end
function _tm1_analytic_θ(l::LaplaceLik, ::Val{:λ}, θ, y, m1, s2, power)
    power > 0 || return nothing
    λ = power * θ
    c = _laplace_c(y)
    s = sqrt(s2); d = m1 - c
    p = (d - λ*s2)/s; q = (-d - λ*s2)/s
    e = 0.5*λ^2*s2
    lA₊ = e - λ*d + _normlogcdf(p)
    lA₋ = e + λ*d + _normlogcdf(q)
    L = logaddexp(lA₊, lA₋)
    !(L > -Inf) && return (-Inf, m1, s2)
    lz = power*log(θ/2) + L
    a₊ = exp(lA₊ - L); a₋ = exp(lA₋ - L)
    u1 = 0.0; u2 = 0.0
    if isfinite(lA₊)
        r₊ = exp(_log_mills_ratio(p))
        u1 += a₊*(s*r₊ - λ*s2); u2 += a₊*s2*(1 + λ^2*s2 + q*r₊)
    end
    if isfinite(lA₋)
        r₋ = exp(_log_mills_ratio(q))
        u1 += a₋*(λ*s2 - s*r₋); u2 += a₋*s2*(1 + λ^2*s2 + p*r₋)
    end
    (isfinite(u1) && isfinite(u2)) || return (-Inf, m1, s2)
    μ = m1 + u1
    (lz, μ, max(u2 - u1^2, 1e-14))
end
# QuantileLik: θ-parameterized analytic rule — the shared piecewise-exponential
# core (src/moments.jl) with the Dual riding on α or σ (dual-safe as written)
function _tm1_analytic_θ(l::QuantileLik, ::Val{:α}, θ, y::Real, m1, s2, power)
    power > 0 || return nothing
    λL = power * θ / l.σ
    λR = power * (1 - θ) / l.σ
    lc = power * log(θ*(1-θ) / l.σ)
    _tm1_piecewise_exp(λL, λR, lc, y, m1, s2)
end
function _tm1_analytic_θ(l::QuantileLik, ::Val{:σ}, θ, y::Real, m1, s2, power)
    power > 0 || return nothing
    λL = power * l.α / θ
    λR = power * (1 - l.α) / θ
    lc = power * log(l.α*(1-l.α) / θ)
    _tm1_piecewise_exp(λL, λR, lc, y, m1, s2)
end
# NonEdgeLik rank-1: the rank-d analytic rule with dual τ (src/lgm.jl,
# _noneedge_analytic_τ — exact at power = 1, else quadrature fallback)
function _tm1_analytic_θ(l::NonEdgeLik, ::Val{:τ}, θ, y, m1, s2, power)
    power == 1.0 || return nothing
    a = _noneedge_analytic_τ(θ, [m1], reshape([s2], 1, 1))
    a === nothing && return nothing
    return (a[1], a[2][1], a[3][1, 1])
end

# HyperLik dispatch into the EXISTING moment machinery with the Dual θ
# (and not the generic tensor quadrature, so the EP loop must not swap in its
# diagnostic variant: src/ep.jl `_special_moment_rule`)
_special_moment_rule(::HyperLik) = true
log_dens(w::HyperLik, η, y) = _log_dens_θ(w.lik, Val(w.name), w.θ, η, y)
_tm1_analytic(w::HyperLik, y, m1, s2, power) = _tm1_analytic_θ(w.lik, Val(w.name), w.θ, y, m1, s2, power)
# rank-d NonEdgeLik: use the τ-parameterized analytic rule when available
function tilted_moments(w::HyperLik{<:NonEdgeLik}, y, m::AbstractVector, S::AbstractMatrix, qr::QuadRule; stein::Bool=false, power::Float64=1.0)
    if power == 1.0 && w.name === :τ
        a = _noneedge_analytic_τ(w.θ, m, S)
        a !== nothing && return (z=exp(a[1]), lz=a[1], μ=a[2], Σ=a[3])
    end
    return _tilted_quad(Val(length(m)), w, y, m, S, qr, stein, power)
end

# ∂(mc, Sc)/∂θ through the SITE REMOVAL, given ∂(m0, S0)/∂θ of the marginal
# (m0, S0) = (Aᵢμ, AᵢΣAᵢ') at fixed site params: Λc = S0⁻¹ − Qi, λc = S0⁻¹m0 − ri,
# Sc = Λc⁻¹, mc = Sc λc. Assumes power = 1 and Λc PD (no t-shrink).
function _cavity_dθ(m0, S0, dm0, dS0, Qi, ri)
    if length(m0) == 1
        s = S0[1, 1]; m = m0[1]
        Λc = 1/s - Qi[1, 1]
        Λc > 0 || throw(ArgumentError("_cavity_dθ: cavity precision Λc ≤ 0 (t-shrink active) — needs power=1 at a valid cavity"))
        λc = m/s - ri[1]; Sc = 1/Λc
        ds = dS0[1, 1]; dm = dm0[1]
        dSc = ds/(s^2*Λc^2)
        dmc = (λc/(s^2*Λc^2) - Sc*m/s^2)*ds + (Sc/s)*dm
        return ([dmc], reshape([dSc], 1, 1))
    end
    Sm = Symmetric(Matrix{Float64}(S0)); Si = inv(Sm)
    Λc = Symmetric(Si - Matrix{Float64}(Qi))
    isposdef(Λc) || throw(ArgumentError("_cavity_dθ: cavity precision not PD (t-shrink active) — needs power=1 at a valid cavity"))
    λc = Si*m0 - Vector{Float64}(ri)
    Sc = inv(Λc)
    dΛc = -Si * Matrix{Float64}(dS0) * Si
    dSc = Sc * (-dΛc) * Sc          # ∂Sc = −Sc ∂Λc Sc, ∂Λc = −Si dS0 Si
    dλc = -Si*Matrix{Float64}(dS0)*Si*m0 + Si*Vector{Float64}(dm0)
    dmc = dSc*λc + Sc*dλc
    return (Vector{Float64}(dmc), Matrix{Float64}(dSc))
end

# dual-capable tilted-moment triple, using the SAME dispatch as the EP loop
# (analytic rule when available, else quadrature) but through the internal
# dual-safe entry points (the public rank-1 `tilted_moments`→_tilted_moments_1d
# carries a Float64 return annotation for the hot path, so rank 1 goes through
# _tilted_moments_scalar directly)
function _tm_dual(lik::Likelihood, y, m::AbstractVector, S::AbstractMatrix, qr::QuadRule, power::Float64)
    d = length(m)
    if d == 1
        lz, μ, σ2 = _tilted_moments_scalar(lik, y, m[1], S[1, 1], qr, false, power)
        return (lz=lz, μ=[μ], Σ=reshape([σ2], 1, 1))
    end
    t = tilted_moments(lik, y, m, S, qr; stein=false, power=power)
    return (lz=t.lz, μ=collect(t.μ), Σ=Matrix(t.Σ))
end

"""
    site_moment_grad(G::EPApprox, i::Int; qr=QuadRule(30), power=1.0,
                     dQ0=nothing, dr0=nothing) -> (J, lz, μ, Σ, dθ)

Per-site AUTODIFF (ForwardDiff) derivative of the tilted moments of site `i`
at its current cavity `N(m, S)` (η-space: the cavity mean is shifted by the
site offset, `m = cavity(G,i,power).m .+ offset`): `J` is the Jacobian
`∂(lz, vec μ, vec Σ)/∂(m, vec S)` — rows `[lz; vec(μ); vec(Σ)]`, columns
`[m; vec(S)]` — computed by ONE ForwardDiff jacobian through the SAME
tilted-moment code the EP loop uses (analytic rule when available, else
log-space quadrature; all dual-safe). `(lz, μ, Σ)` are the tilted moments
at that cavity.

If `dQ0`/`dr0` are given (derivatives of the EFFECTIVE base natural
parameters `(G.state.τ * G.model.Q0, G.model.r0)` wrt a base hyperparameter
θ), `dθ = J * ∂(m, vec S)/∂θ` is also returned — the TOTAL derivative of the
site moments wrt θ AT FIXED site params q (transplant sensitivity, no solve):
`∂Σ/∂θ = −Σ dQ0 Σ`, `∂μ/∂θ = −Σ dQ0 μ + Σ dr0` give the marginal derivatives
`∂(Aᵢμ, AᵢΣAᵢ')/∂θ`, chained through the site removal
(`Λc = S⁻¹−Qi`, `Sc = Λc⁻¹`, `mc = Sc(S⁻¹m−ri)`) to `∂(m, S)/∂θ` of the cavity
(`power=1`, Λc PD assumed). (`cov(G.state)` is materialized — O(p²) memory; on
the sparse backend that is the documented O(p³)-class cost.)

Unexported helper — the per-site building block of the IFT site-parameter
derivatives `dq/dθ` (SITE_PARAM_DERIVS2.md, eval/site_param_derivs2.jl), and
useful on its own for hyperparameter sensitivity of the tilted moments
(autotune / warm-start diagnostics, no Jacobian solve). Validated against
finite differences to ~1e-9 (test/site_moment_derivs.jl).
"""
function site_moment_grad(G::EPApprox, i::Int; qr::QuadRule=QuadRule(30), power::Float64=1.0,
                          dQ0=nothing, dr0=nothing)
    s = G.model.sites[i]
    cv = cavity(G, i, power)
    d = length(cv.m)
    m = Vector{Float64}(cv.m) .+ s.offset
    S = Matrix{Float64}(cv.S)
    c0 = [vec(m); vec(S)]
    f(c) = begin
        t = _tm_dual(s.lik, s.y, c[1:d], reshape(c[d+1:end], d, d), qr, power)
        [t.lz; vec(t.μ); vec(t.Σ)]
    end
    J = ForwardDiff.jacobian(f, c0)
    t0 = f(c0)
    dθ = nothing
    if dQ0 !== nothing || dr0 !== nothing
        power == 1.0 || throw(ArgumentError("site_moment_grad: dQ0/dr0 need power=1 (t=1 cavity)"))
        st = G.state
        p = dim(G)
        Σ = Matrix{Float64}(cov(st)); μ = Vector{Float64}(mean(st))
        dQ0e = dQ0 === nothing ? zeros(p, p) : Matrix{Float64}(dQ0)
        dr0v = dr0 === nothing ? zeros(p) : Vector{Float64}(dr0)
        dΣ = -Σ * dQ0e * Σ
        dμ = -Σ * dQ0e * μ + Σ * dr0v
        A = s.A isa AbstractSparseMatrix ? Matrix(s.A) : Matrix{Float64}(s.A)
        # marginal (m0, S0) = (Aμ, AΣA') and its θ-derivative at fixed q ...
        m0 = A * μ; S0 = Symmetric(A * Σ * A')
        dm0 = A * dμ; dS0 = A * dΣ * A'
        # ... chained through the site removal to ∂(mc, Sc)/∂θ (J's arguments)
        dmc, dSc = _cavity_dθ(m0, Matrix(S0), dm0, dS0, G.Qi[i], G.ri[i])
        dθ = J * [vec(dmc); vec(dSc)]
    end
    return (J=J, lz=t0[1], μ=t0[2:d+1], Σ=reshape(t0[d+2:end], d, d), dθ=dθ)
end

"""
    site_moment_grad_θ(G::EPApprox, i::Int, name::Symbol; θ=nothing,
                       qr=QuadRule(30), power=1.0) -> g

`∂(lz, μ, Σ)/∂θ` of site `i`'s tilted moments wrt a **likelihood/site
hyperparameter** `name` (names via `lik_hyperpar_names`, plus `:offset` at
the site level), AT THE CURRENT cavity (the cavity does not depend on a
likelihood hyperparameter at fixed site params q): one ForwardDiff derivative
through the dual-safe hyperparameter-parameterized `log_dens` / analytic
tilted rules (the `HyperLik` wrapper above — the likelihood struct fields are
Float64 so the Dual is carried by the wrapper, not the struct). `θ` defaults
to the current value of the hyperparameter. For `:offset` (a scalar broadcast
over the η components) `g = J[:, 1:d] * ones(d)` = the mean-column block of
the cavity Jacobian. Returns the vector `[∂lz/∂θ; vec(∂μ/∂θ); vec(∂Σ/∂θ)]`.

Unexported; validated against finite differences to ~1e-9
(test/site_moment_derivs.jl).
"""
function site_moment_grad_θ(G::EPApprox, i::Int, name::Symbol; θ=nothing,
                            qr::QuadRule=QuadRule(30), power::Float64=1.0)
    s = G.model.sites[i]
    if name === :offset
        r = site_moment_grad(G, i; qr=qr, power=power)
        d = length(r.μ)
        return r.J[:, 1:d] * ones(d)
    end
    name ∈ lik_hyperpar_names(typeof(s.lik)) || throw(ArgumentError(
        "site $i ($(typeof(s.lik))): :$name is not a settable hyperparameter; " *
        "supported: " * join((":" * string(n) for n in lik_hyperpar_names(typeof(s.lik))), ", ")))
    θv = θ === nothing ? Float64(_lik_hyperpar_val(s.lik, Val(name))) : Float64(θ)
    cv = cavity(G, i, power)
    d = length(cv.m)
    m = Vector{Float64}(cv.m) .+ s.offset
    S = Matrix{Float64}(cv.S)
    return ForwardDiff.derivative(t -> begin
        tt = _tm_dual(HyperLik(s.lik, name, t), s.y, m, S, qr, power)
        [tt.lz; vec(tt.μ); vec(tt.Σ)]
    end, θv)
end
