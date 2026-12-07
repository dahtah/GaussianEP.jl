# ===========================================================================
# Latent geometric graph model (application_lgm.md) — the NON-EDGE likelihood.
#
# Model: latent positions x_1..x_n ∈ R^d iid from a confinement prior ν (the
# cube [0,1]^d here); symmetric adjacency A_ij ~ Bernoulli(k(x_i,x_j)) with
# kernel k(x,y) = exp(-τ‖x-y‖²), A_ii = 0.  Writing η = x_i − x_j:
#   A_ij = 1 (edge)     : factor k(η)  = exp(-τ‖η‖²)  — GAUSSIAN in η, absorbed
#                         into the base measure Q0 = 2τ·kron(L_A, I_d)
#                         (L_A = graph Laplacian of A), since
#                         exp(-τ‖η‖²) ∝ N(η; 0, (2τ)⁻¹ I_d);
#   A_ij = 0 (non-edge) : factor 1 − exp(-τ‖η‖²) — the NonEdgeLik below.
#
# log_ml bookkeeping: NonEdgeLik is a proper pmf factor (f ∈ [0,1]), so it
# carries NO missing constant (`_is_pmf(::NonEdgeLik) = true`, log_ml ≤ 0
# bound applies).  The EDGE factors are absorbed into Q0 as the UNNORMALIZED
# exp(-τ‖η‖²); relative to the fully normalized Bernoulli kernel
# k(η) = (τ/π)^{d/2} exp(-τ‖η‖²), each edge contributes the constant
# +(d/2)·log(π/τ) = −(d/2)·log(τ/π) that the package log_ml EXCLUDES:
#   log m(A) = log_ml(G) + n_edges·(d/2)·log(π/τ).
# ===========================================================================

"""
    NonEdgeLik(τ)

Likelihood of a NON-EDGE site of a latent geometric graph with kernel
`k(x,y) = exp(-τ‖x-y‖²)`: the factor on `η = x_i − x_j` when `A_ij = 0` is

    f(η) = 1 − exp(−τ‖η‖²) = 1 − k(η),

so `log_dens(NonEdgeLik(τ), η, y) = log(−expm1(−τ·dot(η,η)))` (−Inf at η = 0,
where f vanishes; `y` is unused, pass the observed `A_ij = false`).

`f` is a proper probability (0 ≤ f ≤ 1), so `_is_pmf` is true and the
`log_ml ≤ 0` upper bound applies to models built from these sites.  Tilted
moments against a Gaussian cavity `N(m, S)` are ANALYTIC (rank d, power = 1):
f = 1 − g with g(η) = exp(−τ‖η‖²) a Gaussian kernel, and g·N(m,S) =
w·N(μ_g, Σ_g) with

    Σ_g = (S⁻¹ + 2τI)⁻¹,   μ_g = Σ_g S⁻¹ m,
    log w = −½ logdet(I + 2τS) − τ·m'(I + 2τS)⁻¹ m,

so with `Z = 1 − w = −expm1(logw)` (cancellation-safe),

    E[f]     = Z,
    E[f η]   = m − w·μ_g           (computed as (m − μ_g + Z μ_g)/Z),
    E[f ηη'] = mm' + S − w(μ_g μ_g' + Σ_g)   (computed as (mm'+S−G + Z G)/Z),

and the tilted moments are `(log Z, E[fη]/Z, E[fηη']/Z − μμ')`.  When `Z` is
tiny (w → 1: cavity concentrated near the origin with large τS — the tilted
variance ~ 1/Z blows up and the difference-of-Gaussians formula loses
precision), the rule returns `nothing` and the caller falls back to the
generic quadrature path.  For `power ≠ 1` (fractional EP), f^α has no closed
form — generic quadrature as well.

The matching EDGE factor exp(−τ‖η‖²) is Gaussian and is absorbed into the
prior (`Q0 = 2τ·kron(L_A, I_d)`) by the model builder — see
`eval/lgm/lgm_model.jl`; its normalization constant `+(d/2)log(π/τ)` per edge
is NOT inside `log_ml` (see the header comment of this file).
"""
mutable struct NonEdgeLik <: Likelihood
    tau :: Float64
    function NonEdgeLik(τ::Real)
        τ > 0 || throw(ArgumentError("NonEdgeLik: τ must be positive, got $τ"))
        return new(Float64(τ))
    end
end

lik_hyperpar_names(::Type{<:NonEdgeLik}) = (:τ,)

# Set the inverse bandwidth `τ` **in place** (τ > 0 required) via the generic
# hyperparameter entry point, e.g. `set_lik_hyperpar!(l, :τ, 2.5)` or
# `set_lik_hyperpar!(l; τ=2.5)`; used by hyperparameter sweeps
# (`ep_grid(...; hp=[..., (:sites, (G,τ) -> set_lik_hyperpar!(s.lik, :τ, τ))])`)
# to move the kernel bandwidth without rebuilding the model — the analytic
# tilted-moment rule reads `l.tau` at every site update, so the next `fit!`
# picks up the new τ.
function set_lik_hyperpar!(l::NonEdgeLik, name::Symbol, value)
    name === :τ || _unknown_lik_hyperpar(l, name)
    τ = _as_float(value, "NonEdgeLik", :τ)
    τ > 0 || throw(ArgumentError("NonEdgeLik: τ must be positive, got $τ"))
    l.tau = τ
    return l
end

# f(η) = 1 − exp(−τ‖η‖²); t = −expm1(−τr²) is computed without cancellation
# (expm1), and t = 0 (η = 0) maps to −Inf.
function log_dens(l::NonEdgeLik, η::Real, y)
    t = -expm1(-l.tau * η^2)
    return t > 0 ? log(t) : -Inf
end
function log_dens(l::NonEdgeLik, η::AbstractVector, y)
    t = -expm1(-l.tau * dot(η, η))
    return t > 0 ? log(t) : -Inf
end

# proper pmf factor: 0 ≤ f ≤ 1 pointwise → log_ml ≤ 0 upper bound applies
_is_pmf(::NonEdgeLik) = true

# ---------------------------------------------------------------------------
# Analytic rank-d tilted moments (difference of Gaussians, cancellation-safe).
# Returns (lz, μ, Σ) or `nothing` → generic quadrature fallback.
# The core `_noneedge_analytic_τ(τ, m, S)` is eltype-GENERIC (ForwardDiff-dual
# safe: cholesky/logdet/inv/\ all work on Dual matrices) so that per-site
# autodiff derivatives (src/derivs.jl: site_moment_grad) can flow through the
# same analytic rule the EP loop uses; on the Float64 hot path
# `Matrix(S)`/`Vector(m)` are the same copies as `Matrix{Float64}(S)`/... and
# the results are bit-identical.
# ---------------------------------------------------------------------------
_noneedge_analytic(l::NonEdgeLik, m::AbstractVector, S::AbstractMatrix) =
    _noneedge_analytic_τ(l.tau, m, S)
function _noneedge_analytic_τ(τ, m::AbstractVector, S::AbstractMatrix)
    d = length(m)
    Sm = Symmetric(Matrix(S))
    mv = Vector(m)
    A = Symmetric(Matrix(I, d, d) .+ (2τ) .* Matrix(Sm))                   # I + 2τS (PD)
    logw = -0.5 * logdet(A) - τ * dot(mv, A \ mv)
    Z = -expm1(logw)                       # = 1 − w, cancellation-safe
    # Z tiny (w → 1, cavity concentrated near 0 with large τS): the tilted
    # variance ~ 1/Z blows up and the formulas below lose relative precision
    # ~ eps/Z — fall back to the generic quadrature path.
    (isfinite(Z) && Z > 1e-8) || return nothing
    w = exp(logw)
    Si = inv(Sm)
    Sigma_g = inv(Symmetric(Si .+ (2τ) .* Matrix(I, d, d)))                # (S⁻¹+2τI)⁻¹
    mu_g = Sigma_g * (Si * mv)
    G2 = mu_g * mu_g' .+ Sigma_g                                           # E_g[ηη']
    lz = log(Z)
    E1 = (mv .- mu_g .+ Z .* mu_g) ./ Z                                    # = (m − w μ_g)/Z
    E2 = (mv * mv' .+ Matrix(Sm) .- G2 .+ Z .* G2) ./ Z                     # = (mm'+S − w G2)/Z
    return (lz, E1, E2 .- E1 * E1')
end

# rank-d analytic rule, dispatched from the EP loop (_site_tilted_rankd) via
# tilted_moments(lik, y, m, S, qr); power ≠ 1 or degenerate Z → generic path
function tilted_moments(l::NonEdgeLik, y, m::AbstractVector, S::AbstractMatrix, qr::QuadRule; stein::Bool=false, power::Float64=1.0)
    if power == 1.0
        a = _noneedge_analytic(l, m, S)
        a !== nothing && return (z=exp(a[1]), lz=a[1], μ=a[2], Σ=a[3])
    end
    return _tilted_quad(Val(length(m)), l, y, m, S, qr, stein, power)
end

# rank-1 scalar mirror (rank-1 sites go through _tm1_analytic in the EP hot
# path, not through the vector method above): returns (lz, μ, σ2) or nothing
function _tm1_analytic(l::NonEdgeLik, y, m1::Real, s2::Real, power::Float64)
    power == 1.0 || return nothing
    a = _noneedge_analytic(l, [m1], reshape([s2], 1, 1))
    a === nothing && return nothing
    return (a[1], a[2][1], a[3][1, 1])
end

# analytic rule available exactly at power = 1 (robust=:adaptive machinery
# skips the detector for this likelihood then; the internal Z-tiny fallback
# still routes to quadrature inside tilted_moments above)
_has_analytic_rule(::NonEdgeLik, power) = power == 1.0
# `tilted_moments(::NonEdgeLik, ...)` above is NOT the generic tensor quadrature
# (it can return the closed form at power = 1), so the EP loop keeps the plain
# entry point for it and its sites report no node diagnostics (src/ep.jl)
_special_moment_rule(::NonEdgeLik) = true
