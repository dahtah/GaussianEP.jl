# Tilted moments. For η ~ N(m, S) with η ∈ R^d, compute under the tilted
# density ∝ f(η) N(η; m, S):
#   z = E[f(η)],   μ = E[f(η) η]/z,   Σ = Cov of η under the tilted density.
# Dispatch on the likelihood: analytic rules where available, tensor
# Gauss-Hermite quadrature (in log-space) otherwise. For rank 1, moments
# can alternatively be obtained via Stein's lemma + autodiff (stein=true):
#   E[f η]   = m Z + s² E[f (log f)']
#   E[f η²]  = (m²+s²) Z + 2 m s² E[f (log f)']
# which reuses the same quadrature nodes as Z.

# generic fallback: tensor Gauss-Hermite quadrature, rank d ≤ 3.
# power=α implements fractional EP: moments of f^α instead of f.
# The rank is dispatched on Val(length(m)) so that each path infers
# concretely (a runtime `d == 1` branch would leak the d>1 path's abstract
# `log_dens(lik::Likelihood, η::Vector, y)` call into the rank-1 return type).
# TODO: Gauss-Hermite does poorly on non-differentiable likelihoods (hard
# spheres, |η| kinks): add a robust-but-slower rule (adaptive grid /
# trapezoid on a truncated range) as an option. For hard-sphere factors in
# d=1 the tilted integrals are exact in closed form via erf — add an
# analytic rule for that case instead of quadrature.
"""
    tilted_moments(lik, y, m, S, qr; stein=false, power=1.0)

Tilted moments of the factor `f(η) = exp(log_dens(lik, η, y))` against the
Gaussian cavity `η ~ N(m, S)`: returns `(z, lz, μ, Σ)` with
`z = E[f(η)]`, `lz = log z`, `μ = E[f(η)η]/z` and `Σ` the tilted covariance.
Dispatches on the likelihood: analytic rules where available (Gaussian,
Ising, spike-and-slab), log-space Gauss–Hermite quadrature otherwise
(rank 1, or tensor rule for rank ≤ 3). For rank 2–3 a sparse grid from
`smolyak_rule(level, d)` can be passed as `qr` — it is used as-is via
`qr.grid` (signed Smolyak weights are handled). `stein=true` uses Stein's
lemma + autodiff for rank 1; `power=α` gives moments of `f^α` (fractional EP).

Sites with an offset (`Site(A, y, lik, off)`, η = A*x + off) need no special
handling here: the EP core calls this function at the shifted cavity mean
`m + off` with the same variance (analytic shift), so likelihoods with
analytic rules keep them — the shift never forces a quadrature fallback.
"""
function tilted_moments(lik::Likelihood, y, m::AbstractVector, S::AbstractMatrix, qr::QuadRule; stein::Bool=false, power::Float64=1.0)
    _tilted_quad(Val(length(m)), lik, y, m, S, qr, stein, power)
end
_tilted_quad(::Val{1}, lik, y, m::AbstractVector, S::AbstractMatrix, qr::QuadRule, stein::Bool, power::Float64) =
    _tilted_moments_1d(lik, y, m[1], S[1,1], qr, stein, power)
function _tilted_quad(::Val{d}, lik, y, m::AbstractVector, S::AbstractMatrix, qr::QuadRule, stein::Bool, power::Float64) where {d}
    d <= 3 || throw(ArgumentError("tensor quadrature supports rank ≤ 3, got rank $d; provide an analytic moment rule for this likelihood"))
    if !all(isfinite, S) || !all(isfinite, m)
        # state drifted to NaN (aggressive updates on non-log-concave targets):
        # signal degenerate quadrature — site_update turns lz=-Inf into a no-op
        return (z=0.0, lz=-Inf, μ=copy(m), Σ=Symmetric(Matrix{Float64}(I, d, d)))
    end
    # clamp the cavity covariance to the PD cone if needed (a drifted state can
    # hand us a non-PD S; better an approximate cavity than a crash)
    L = try
        cholesky(Symmetric(S)).L
    catch
        F = eigen(Symmetric(S))
        cholesky(Symmetric(F.vectors * Diagonal(clamp.(F.values, 1e-12, Inf)) * F.vectors')).L
    end
    # qr.grid === nothing: full tensor product of the 1-D rule (x, w).
    # qr.grid !== nothing (smolyak_rule(level, d)): explicit d×npts sparse
    # grid with signed weights — handled with a signed log-sum-exp below.
    sgn = qr.grid === nothing ? nothing : sign.(qr.w)
    if qr.grid === nothing
        k = length(qr.x)
        npts = k^d
        lw = Vector{Float64}(undef, npts)
        ηs = Vector{Vector{Float64}}(undef, npts)
        for (n, I) in enumerate(CartesianIndices(ntuple(_ -> 1:k, d)))
            z = [qr.x[I[j]] for j in 1:d]
            η = m + L*z
            ηs[n] = η
            lw[n] = power*log_dens(lik, η, y) + sum(log(qr.w[I[j]]) for j in 1:d)
        end
        lz = logsumexp(lw)
    else
        Z = qr.grid
        size(Z, 1) == d || throw(ArgumentError("quadrature grid has $(size(Z,1)) rows but the site has rank $d"))
        npts = size(Z, 2)
        lw = Vector{Float64}(undef, npts)
        ηs = Vector{Vector{Float64}}(undef, npts)
        for n in 1:npts
            η = m + L*view(Z, :, n)
            ηs[n] = η
            lw[n] = power*log_dens(lik, η, y) + qr.logw[n]   # logw = log|w|
        end
        # signed log-sum-exp: lz = log(Σ sgn(wₙ) exp(lwₙ)); if the signed
        # quadrature sum is non-positive (possible with Smolyak's negative
        # weights on hard factors) treat as degenerate → cavity moments below
        lse = logsumexp(lw)
        s = 0.0
        @inbounds for n in 1:npts
            s += sign(qr.w[n]) * exp(lw[n] - lse)
        end
        lz = s > 0.0 ? lse + log(s) : -Inf
    end
    if !isfinite(lz)
        # all nodes have zero weight (e.g. cavity entirely inside a hard core),
        # or the signed sparse-grid sum cancelled: no information — fall back
        # to the cavity moments
        return (z=0.0, lz=-Inf, μ=copy(m), Σ=Symmetric(S))
    end
    a = sgn === nothing ? exp.(lw .- lz) : sgn .* exp.(lw .- lz)
    if maximum(a) >= 1 - 1e-12
        # degenerate quadrature: a single node carries all the weight — no
        # information; return the cavity moments (=> dQ = dr = 0) instead of a
        # near-zero tilted covariance (pois_stability.md §5a)
        return (z=exp(lz), lz=lz, μ=copy(m), Σ=Symmetric(S))
    end
    μ = zeros(d)
    for n in 1:length(ηs)
        μ .+= a[n] * ηs[n]
    end
    Σ = zeros(d, d)
    for n in 1:length(ηs)
        δ = ηs[n] .- μ
        Σ .+= a[n] * (δ * δ')
    end
    (z=exp(lz), lz=lz, μ=μ, Σ=Symmetric(Σ))
end

# rank-1 quadrature, direct moments or via Stein's lemma.
# The return type is annotated: the stein branch calls ForwardDiff.derivative,
# whose declared return type is abstract even though the scalar API returns
# Float64 at runtime — without the annotation the Any leaks into site_update.
function _tilted_moments_1d(lik::Likelihood, y, m1::Real, s2::Real, qr::QuadRule, stein::Bool, power::Float64)::NamedTuple{(:z, :lz, :μ, :Σ), Tuple{Float64, Float64, Vector{Float64}, Matrix{Float64}}}
    qr.grid === nothing || throw(ArgumentError("sparse-grid rule (smolyak_rule(level, d≥2)) used on a rank-1 site; use smolyak_rule(level, 1) for rank-1 sites"))
    lz, μ, σ2 = _tm1_scalar(lik, y, m1, s2, qr, stein, power)
    (z=exp(lz), lz=lz, μ=[μ], Σ=reshape([σ2], 1, 1))
end

# scalar core of the rank-1 quadrature: returns (lz, μ, σ2) with no small
# arrays — this is the EP hot path (perf_gap.md §7.1). The `_d` variant also
# returns one-pass under-resolution diagnostics of the quadrature nodes
# (ess, amax, reff, grange — see `_gh_underresolved` below), computed from the
# same node values for ~zero extra cost: all Float64, no allocation.
function _tm1_scalar(lik::Likelihood, y, m1::Real, s2::Real, qr::QuadRule, stein::Bool, power::Float64)
    t = _tm1_scalar_d(lik, y, m1, s2, qr, stein, power)
    return (t[1], t[2], t[3])
end

function _tm1_scalar_d(lik::Likelihood, y, m1::Real, s2::Real, qr::QuadRule, stein::Bool, power::Float64)
    # two passes over the quadrature nodes, no intermediate arrays; pass 1
    # accumulates lz plus the log-range of the integrand g(η_k) = logw_k +
    # power*log_dens(η_k) (gmax/gmin), pass 2 the moments plus ESS/amax and the
    # range over weight-carrying nodes (a_k > 1e-8)
    sq = sqrt(s2)
    lz = -Inf; gmax = -Inf; gmin = Inf
    @inbounds for j in eachindex(qr.x)
        lw = power*log_dens(lik, sq*qr.x[j] + m1, y) + qr.logw[j]
        lz = logaddexp(lz, lw)
        lw > gmax && (gmax = lw)
        lw < gmin && (gmin = lw)
    end
    grange = gmax - gmin
    if !isfinite(lz)
        # all nodes have zero weight (e.g. cavity entirely inside a hard core):
        # no information — fall back to the cavity moments (diagnostics say
        # "degenerate": ess = 0, grange = Inf)
        return (-Inf, m1, s2, 0.0, 1.0, Inf, Inf)
    end
    if stein
        # Stein's lemma: E[f η] = m Z + s² E[f'],  E[f η²] = (m²+s²) Z + 2m s² E[f'] + s⁴ E[f''],
        # with f' = f (log f)' and f'' = f ((log f)'' + ((log f)')²), all on the same nodes
        Efg = 0.0; Efgg = 0.0; sa = 0.0; amax = 0.0; geffmin = Inf
        @inbounds for j in eachindex(qr.x)
            x = sq*qr.x[j] + m1
            lw = power*log_dens(lik, x, y) + qr.logw[j]
            a = exp(lw - lz)
            a > amax && (amax = a)
            sa += a*a
            a > 1e-8 && lw < geffmin && (geffmin = lw)
            g1 = power*ForwardDiff.derivative(η -> log_dens(lik, η, y), x)
            g2 = power*ForwardDiff.derivative(η -> ForwardDiff.derivative(ξ -> log_dens(lik, ξ, y), η), x)
            Efg += a*g1
            Efgg += a*(g2 + g1^2)
        end
        μ = m1 + s2*Efg
        σ2raw = (m1^2 + s2) + 2*m1*s2*Efg + s2^2*Efgg - μ^2
    else
        μ = 0.0; m2 = 0.0; sa = 0.0; amax = 0.0; geffmin = Inf
        @inbounds for j in eachindex(qr.x)
            x = sq*qr.x[j] + m1
            lw = power*log_dens(lik, x, y) + qr.logw[j]
            a = exp(lw - lz)
            a > amax && (amax = a)
            sa += a*a
            a > 1e-8 && lw < geffmin && (geffmin = lw)
            μ += a*x
            m2 += a*x*x
        end
        σ2raw = m2 - μ^2
    end
    ess = 1/sa
    reff = gmax - geffmin   # log-range over weight-carrying nodes (a_k > 1e-8)
    if !(σ2raw > 1e-11)
        # degenerate quadrature: a single node carries (essentially) all the
        # weight, so the raw tilted variance underflows. The quadrature then
        # carries NO information about the factor — return the CAVITY moments
        # (=> site update dQ = dr = 0) instead of letting the variance floor
        # produce σ2 = 1e-12, i.e. site precision Qp = 1e12, which poisons Q
        # (pois_stability.md §5a; status.md open question 8). The diagnostics
        # are still returned: ess ≈ 1 / amax ≈ 1 flag this case to the
        # robust=:adaptive ladder, which recomputes proper moments.
        return (lz, m1, s2, ess, amax, reff, grange)
    end
    σ2 = max(σ2raw, 1e-12)   # last-resort floor for a genuine tiny variance
    (lz, μ, σ2, ess, amax, reff, grange)
end

# --- scalar analytic tilted moments for rank-1 sites ---
# Each returns (lz, μ, σ2) or `nothing` (→ quadrature fallback). Mirrors the
# vector rules above but without any small-matrix allocation (hot path).
function _tm1_analytic(g::GLik, y::Real, m1::Real, s2::Real, power::Float64)
    α = power
    a = α / g.σ^2          # kernel precision of f^α, with f(η) = N(y; η, σ²)
    Λ = 1/s2 + a
    μ = (m1/s2 + a*y)/Λ
    σ2 = 1/Λ
    # lz = log ∫ N(y;η,σ²)^α N(η;m1,s2) dη  (carries the -α·log σ normalization;
    # for σ = 1 this reduces bit-identically to the unit-variance formula)
    lz = -.5*α*(log(2π) + 2*log(g.σ)) + .5*log(2π/a) - .5*(y-m1)^2/(s2+1/a) - .5*log(2π*(s2+1/a))
    (lz, μ, σ2)
end
_tm1_analytic(::GaussLik, y::AbstractVector, m1::Real, s2::Real, power::Float64) =
    length(y) == 1 ? _tm1_analytic(GLik(), y[1], m1, s2, power) : nothing

function _tm1_analytic(::IsingLik, y, m1::Real, s2::Real, power::Float64)
    t = tanh(m1/s2)
    σ2 = max(1 - t^2, 1e-12)
    lz = -.5*(1+m1^2)/s2 + log(2*cosh(m1/s2)) - .5*log(2π*s2)
    (lz, t, σ2)
end

function _tm1_analytic(l::ProbitLik, y, m1::Real, s2::Real, power::Float64)
    power == 1.0 || return nothing
    c = y ? 1.0 : -1.0
    γ = c * m1 / sqrt(1 + s2)
    Φγ = _normcdf(γ)
    !(Φγ > 0) && return (-Inf, m1, s2)   # cavity far in the tail: no information
    φγ = exp(_normlogpdf(γ))
    lz = _normlogcdf(γ)
    E1 = m1 * Φγ + c * s2 * φγ / sqrt(1 + s2)
    E2 = (m1^2 + s2) * Φγ + c * m1 * s2 * (2 + s2) * φγ / (1 + s2)^1.5
    μ = E1 / Φγ
    σ2 = max(E2 / Φγ - μ^2, 1e-14)
    (lz, μ, σ2)
end

function _tm1_analytic(h::HardSphere, y, m1::Real, s2::Real, power::Float64)
    s = sqrt(s2); R = h.R
    a = (-R - m1) / s
    b = (R - m1) / s
    Z = _normcdf(b) - _normcdf(a)
    !(Z > 0) && return (-Inf, m1, s2)     # cavity entirely outside the sphere
    φa = exp(_normlogpdf(a)); φb = exp(_normlogpdf(b))
    lz = log(Z)
    μ = m1 + s * (φa - φb) / Z
    σ2 = max(s2 * (1 + (a * φa - b * φb) / Z - ((φa - φb) / Z)^2), 1e-14)
    (lz, μ, σ2)
end

function _tm1_analytic(l::SpikeSlabLik, y, m1::Real, s2::Real, power::Float64)
    α = power
    τ2 = l.τ2/α
    lspike = log(l.w) - .5*(m1^2/s2 + log(2π*s2))
    lslab = log1p(-l.w) - .5*(m1^2/(s2+τ2) + log(2π*(s2+τ2)))
    lz = logaddexp(lspike, lslab)
    a = exp(lslab - lz)                     # slab weight in the tilted measure
    μs = m1*τ2/(τ2+s2)
    vs = τ2*s2/(τ2+s2)
    μ = a*μs
    σ2 = max(a*(μs^2 + vs) - μ^2, 1e-14)
    (lz, μ, σ2)
end

_tm1_analytic(lik, y, m1, s2, power) = nothing   # → quadrature fallback

# Fixed-node quadrature with exact Gaussian reweighting (augmented-EP scheme,
# see status.md / sparse_backends.md): the nodes are placed once at the
# reference marginal g = N(m_g, s_g) and each sweep reweights by
# r(η) = c(η)/g(η), c = N(m_c, s_c) the current cavity — exact identity
# E_c[f] = E_g[(c/g) f]. Returns (lz, μ, σ2, ess) with ess = 1/Σa² the effective
# sample size of the reweighted nodes (drift detector: ess drops as the cavity
# drifts from g, especially in variance).
function _tm1_scalar_reweight(lik::Likelihood, y, m_c::Real, s_c::Real, qr::QuadRule, m_g::Real, s_g::Real, power::Float64)
    sqg = sqrt(s_g)
    lz = -Inf
    @inbounds for j in eachindex(qr.x)
        η = sqg*qr.x[j] + m_g
        lr = -0.5*log(s_c/s_g) - (η-m_c)^2/(2*s_c) + (η-m_g)^2/(2*s_g)
        lz = logaddexp(lz, power*log_dens(lik, η, y) + qr.logw[j] + lr)
    end
    if !isfinite(lz)
        return (-Inf, m_c, s_c, 0.0)
    end
    μ = 0.0; m2 = 0.0; sa = 0.0
    @inbounds for j in eachindex(qr.x)
        η = sqg*qr.x[j] + m_g
        lr = -0.5*log(s_c/s_g) - (η-m_c)^2/(2*s_c) + (η-m_g)^2/(2*s_g)
        a = exp(power*log_dens(lik, η, y) + qr.logw[j] + lr - lz)
        μ += a*η; m2 += a*η*η; sa += a*a
    end
    ess = 1/sa
    σ2raw = m2 - μ^2
    if !(σ2raw > 1e-11)
        return (lz, m_c, s_c, ess)   # degenerate: no information, cavity moments
    end
    (lz, μ, max(σ2raw, 1e-12), ess)
end

# dispatcher: analytic rule when available (ess = NaN), else reweighting quadrature
function _tilted_moments_scalar_rw(lik::Likelihood, y, m_c::Real, s_c::Real, qr::QuadRule, m_g::Real, s_g::Real, power::Float64)
    qr.grid === nothing || throw(ArgumentError("sparse-grid rule (smolyak_rule(level, d≥2)) used on a rank-1 site; use smolyak_rule(level, 1) for rank-1 sites"))
    a = _tm1_analytic(lik, y, m_c, s_c, power)
    a !== nothing && return (a[1], a[2], a[3], NaN)
    _tm1_scalar_reweight(lik, y, m_c, s_c, qr, m_g, s_g, power)
end

# scalar dispatcher mirroring `tilted_moments` for rank-1 sites:
# analytic rule when available, quadrature core otherwise. Returns (lz, μ, σ2).
function _tilted_moments_scalar(lik::Likelihood, y, m1::Real, s2::Real, qr::QuadRule, stein::Bool, power::Float64)
    qr.grid === nothing || throw(ArgumentError("sparse-grid rule (smolyak_rule(level, d≥2)) used on a rank-1 site; use smolyak_rule(level, 1) for rank-1 sites"))
    a = _tm1_analytic(lik, y, m1, s2, power)
    a !== nothing && return a
    t = _tm1_scalar_d(lik, y, m1, s2, qr, stein, power)
    (t[1], t[2], t[3])
end

# same, but also returns the one-pass under-resolution diagnostics of the
# quadrature nodes: (lz, μ, σ2, ess, amax, reff, grange). Analytic rules give
# NaN diagnostics (they never need a fallback). Used by robust=:adaptive.
function _tilted_moments_scalar_diag(lik::Likelihood, y, m1::Real, s2::Real, qr::QuadRule, stein::Bool, power::Float64)
    qr.grid === nothing || throw(ArgumentError("sparse-grid rule (smolyak_rule(level, d≥2)) used on a rank-1 site; use smolyak_rule(level, 1) for rank-1 sites"))
    a = _tm1_analytic(lik, y, m1, s2, power)
    a !== nothing && return (a[1], a[2], a[3], NaN, NaN, NaN, NaN)
    _tm1_scalar_d(lik, y, m1, s2, qr, stein, power)
end

# rank-1 quadrature with diagnostics, NamedTuple form (used by _site_update_1d)
function _tilted_moments_1d_diag(lik::Likelihood, y, m1::Real, s2::Real, qr::QuadRule, stein::Bool, power::Float64)
    lz, μ, σ2, ess, amax, reff, grange = _tilted_moments_scalar_diag(lik, y, m1, s2, qr, stein, power)
    (z=exp(lz), lz=lz, μ=[μ], Σ=reshape([σ2], 1, 1), ess=ess, amax=amax, reff=reff, grange=grange)
end


# analytic: Gaussian likelihood N(y; η, σ²), rank 1. power=α gives moments of f^α.
function tilted_moments(g::GLik, y::Real, m::AbstractVector, S::AbstractMatrix, qr::QuadRule; stein::Bool=false, power::Float64=1.0)
    α = power
    m1 = m[1]; s2 = S[1,1]
    a = α / g.σ^2
    Λ = 1/s2 + a
    μ = (m1/s2 + a*y)/Λ
    σ2 = 1/Λ
    lz = -.5*α*(log(2π) + 2*log(g.σ)) + .5*log(2π/a) - .5*(y-m1)^2/(s2+1/a) - .5*log(2π*(s2+1/a))
    (z=exp(lz), lz=lz, μ=[μ], Σ=reshape([σ2], 1, 1))
end

# analytic: Ising constraint |η| = 1, rank 1 (indicator^α = indicator for α > 0).
# The tilted measure is supported on {±1}, so E[η] = tanh(m/s²), E[η²] = 1.
function tilted_moments(::IsingLik, y, m::AbstractVector, S::AbstractMatrix, qr::QuadRule; stein::Bool=false, power::Float64=1.0)
    m1 = m[1]; s2 = S[1,1]
    t = tanh(m1/s2)
    σ2 = max(1 - t^2, 1e-12)
    lz = -.5*(1+m1^2)/s2 + log(2*cosh(m1/s2)) - .5*log(2π*s2)
    (z=exp(lz), lz=lz, μ=[t], Σ=reshape([σ2], 1, 1))
end

# analytic: probit Bernoulli likelihood f(η) = Φ(cη) with c = ±1, rank 1,
# power = 1 (for power ≠ 1, Φ(cη)^α has no closed form — fall back to
# quadrature). For η ~ N(m, s²), with γ = c·m/√(1+s²):
#   Z       = E[f]   = Φ(γ)
#   E[η f]  = m Φ(γ) + c s² φ(γ)/√(1+s²)
#   E[η² f] = (m²+s²) Φ(γ) + c m s² (2+s²) φ(γ)/(1+s²)^{3/2}
# (Stein's lemma twice, using E[φ(cη)] = φ(γ)/√(1+s²) and
#  E[η φ(cη)] = m φ(γ)/(1+s²)^{3/2}).
function tilted_moments(l::ProbitLik, y, m::AbstractVector, S::AbstractMatrix, qr::QuadRule; stein::Bool=false, power::Float64=1.0)
    length(m) == 1 || throw(ArgumentError("ProbitLik sites are rank 1, got rank $(length(m))"))
    power == 1.0 || return _tilted_moments_1d(l, y, m[1], S[1, 1], qr, stein, power)
    m1 = m[1]; s2 = S[1, 1]
    c = y ? 1.0 : -1.0
    γ = c * m1 / sqrt(1 + s2)
    Φγ = _normcdf(γ)
    if !(Φγ > 0)   # cavity far in the tail: no information — cavity moments
        return (z=0.0, lz=-Inf, μ=[m1], Σ=reshape([s2], 1, 1))
    end
    φγ = exp(_normlogpdf(γ))
    lz = _normlogcdf(γ)
    E1 = m1 * Φγ + c * s2 * φγ / sqrt(1 + s2)
    E2 = (m1^2 + s2) * Φγ + c * m1 * s2 * (2 + s2) * φγ / (1 + s2)^1.5
    μ = E1 / Φγ
    σ2 = max(E2 / Φγ - μ^2, 1e-14)
    (z=Φγ, lz=lz, μ=[μ], Σ=reshape([σ2], 1, 1))
end

# analytic: hard sphere |η| ≤ R, rank 1 (indicator^α = indicator for α > 0).
# Truncated normal on [-R, R]: with a = (-R-m)/s, b = (R-m)/s, Z = Φ(b)-Φ(a):
#   E[η]  = m + s (φ(a) - φ(b))/Z
#   Var   = s² (1 + (a φ(a) - b φ(b))/Z - ((φ(a)-φ(b))/Z)²)
function tilted_moments(h::HardSphere, y, m::AbstractVector, S::AbstractMatrix, qr::QuadRule; stein::Bool=false, power::Float64=1.0)
    length(m) == 1 || throw(ArgumentError("HardSphere sites are rank 1, got rank $(length(m))"))
    m1 = m[1]; s2 = S[1, 1]
    s = sqrt(s2); R = h.R
    a = (-R - m1) / s
    b = (R - m1) / s
    Z = _normcdf(b) - _normcdf(a)
    if !(Z > 0)   # cavity entirely outside the sphere: no information
        return (z=0.0, lz=-Inf, μ=[m1], Σ=reshape([s2], 1, 1))
    end
    φa = exp(_normlogpdf(a)); φb = exp(_normlogpdf(b))
    lz = log(Z)
    μ = m1 + s * (φa - φb) / Z
    σ2 = s2 * (1 + (a * φa - b * φb) / Z - ((φa - φb) / Z)^2)
    σ2 = max(σ2, 1e-14)
    (z=Z, lz=lz, μ=[μ], Σ=reshape([σ2], 1, 1))
end

# analytic: spike-and-slab prior π δ(η) + (1-π) N(η; 0, τ²), rank 1.
# Against a cavity N(m, s²) the tilted measure is a mixture: the spike
# contributes mass π φ(m; 0, s²) at η = 0, the slab contributes
# (1-π) φ(m; 0, s²+τ²) with Gaussian moments μ_s = m τ²/(τ²+s²),
# v_s = τ² s²/(τ²+s²). power=α sharpens the factor to
# π^α δ(η) + (1-π)^α N(η; 0, τ²/α) (up to constants).
function tilted_moments(l::SpikeSlabLik, y, m::AbstractVector, S::AbstractMatrix, qr::QuadRule; stein::Bool=false, power::Float64=1.0)
    length(m) == 1 || throw(ArgumentError("SpikeSlabLik sites are rank 1, got rank $(length(m))"))
    α = power
    m1 = m[1]; s2 = S[1,1]
    τ2 = l.τ2/α
    lspike = log(l.w) - .5*(m1^2/s2 + log(2π*s2))              # log w φ(m; 0, s²)
    lslab = log1p(-l.w) - .5*(m1^2/(s2+τ2) + log(2π*(s2+τ2)))  # log (1-w) φ(m; 0, s²+τ²)
    lz = logaddexp(lspike, lslab)
    a = exp(lslab - lz)                                         # slab weight in the tilted measure
    μs = m1*τ2/(τ2+s2)
    vs = τ2*s2/(τ2+s2)
    μ = a*μs
    σ2 = max(a*(μs^2 + vs) - μ^2, 1e-14)
    (z=exp(lz), lz=lz, μ=[μ], Σ=reshape([σ2], 1, 1))
end

# analytic: Gaussian likelihood N(y; η, I_d), any rank d. power=α gives moments of f^α.
function tilted_moments(::GaussLik, y::AbstractVector, m::AbstractVector, S::AbstractMatrix, qr::QuadRule; stein::Bool=false, power::Float64=1.0)
    α = power
    d = length(y)
    Λ = inv(Symmetric(S)) + α*I
    μ = Λ \ (Symmetric(S) \ m + α*y)
    Σ = inv(Symmetric(Λ))
    C = S + I/α
    lz = -.5*α*d*log(2π) + .5*d*log(2π/α) - .5*(y-m)'*(C\(y-m)) - .5*(d*log(2π) + logdet(Symmetric(C)))
    (z=exp(lz), lz=lz, μ=μ, Σ=Σ)
end

"""
    adaptive_trap_moments_1d(lik, y, m, s2; L=8.0, N0=101, Nmax=12801, tol=1e-10)

Tilted moments of a rank-1 factor by successive trapezoid refinement:
compute with `trap_rule(L, N)` for `N = N0, 2N0-1, 4N0-3, ...` until the
`(lz, μ, σ²)` triple changes by less than `tol` (or `Nmax` is reached).
Robust "integration mode" for non-smooth or bounded factors where
Gauss–Hermite under-resolves the tilted density (status.md: numerical
stability of moment computation; open question 7).
"""
function adaptive_trap_moments_1d(lik::Likelihood, y, m::Real, s2::Real;
                                  L::Real=8.0, N0::Int=101, Nmax::Int=12801, tol::Float64=1e-10)
    prev = nothing
    N = N0
    while true
        tm = _tilted_moments_1d(lik, y, m, s2, trap_rule(L, N), false, 1.0)
        if prev !== nothing
            d = max(abs(tm.lz - prev.lz), abs(tm.μ[1] - prev.μ[1]), abs(tm.Σ[1,1] - prev.Σ[1,1]))
            d < tol && return tm
        end
        prev = tm
        N >= Nmax && return tm
        N = min(2*N - 1, Nmax)
    end
end

"""
    moment_disagreement(lik, y, m, s2, qr::QuadRule; L=8.0, N=801)

Diagnostic: max abs difference between the Gauss–Hermite tilted moments
(rule `qr`) and trapezoid-rule moments of the same tilted density. A large
value flags a cavity where GH under-resolves the factor (strongly
informative, kinked or bounded sites) — the detector suggested in
status.md ("numerical stability of moment computation").
"""
function moment_disagreement(lik::Likelihood, y, m::Real, s2::Real, qr::QuadRule;
                             L::Real=8.0, N::Int=801)
    a = _tilted_moments_1d(lik, y, m, s2, qr, false, 1.0)
    b = _tilted_moments_1d(lik, y, m, s2, trap_rule(L, N), false, 1.0)
    max(abs(a.lz - b.lz), abs(a.μ[1] - b.μ[1]), abs(a.Σ[1,1] - b.Σ[1,1]))
end

# ===========================================================================
# One-pass under-resolution detector + cheap adaptive fallback ladder
# (robust=:adaptive in ep/fit!). Principle: near an EP fixed point all tilted
# moments are computable with few Gauss–Hermite nodes, so the fallback should
# fire only on genuinely under-resolved cavities — and then cost O(tens of
# log_dens evals), not the fixed 3201-node trapezoid of robust=true.
#
# DETECTOR (free, from the node values already computed in _tm1_scalar_d):
# with log-space weights w_k ∝ exp(g_k), g_k = logw_k + α·log_dens(η_k, y):
#   ess    = (Σw)²/Σw²                effective sample size of the nodes
#   amax   = max_k w_k/Σw             single-node weight share
#   reff   = log-range of g over weight-carrying nodes (a_k > 1e-8)
#   grange = log-range of g over ALL nodes
# under-resolved iff  ess < max(2, 0.1·k)  OR  amax ≥ 0.45  OR  reff > 25
#                    OR  grange > 150·max(1, k/20)          (k = node count)
# Thresholds tuned on real cases (eval/probe_detector*.jl): on converged
# logit/Poisson GLMs at k=20 and k=40 (200–300 sites) the statistics stay at
# ess ≥ 3.3, amax ≤ 0.37, reff ≤ 18.5, grange ≤ 231 → never fires; on the
# degenerate weak-prior cavities of pois_stability.md (wide cavity, GH nodes
# miss the likelihood peak) ess ≈ 1, amax ≈ 1 and/or grange ~ 1e29+ → fires.
# ===========================================================================

"""
    _gh_underresolved(ess, amax, reff, grange, k)

One-pass under-resolution detector for a rank-1 quadrature rule with `k`
nodes, from the log-space tilted weights computed on the GH nodes (see
`_tm1_scalar_d`): `ess` = effective sample size, `amax` = largest node weight,
`reff` = log-range of the integrand over weight-carrying nodes,
`grange` = log-range over all nodes. True when the rule cannot resolve the
tilted density (single dominant node, or a peak/transition narrower than the
node spacing). See the block comment above for the threshold rationale.
"""
_gh_underresolved(ess::Real, amax::Real, reff::Real, grange::Real, k::Int) =
    (ess < max(2.0, 0.1*k)) || (amax >= 0.45) || (reff > 25.0) ||
    (grange > 150.0*max(1.0, k/20.0))

# log of the tilted integrand incl. the cavity normaliser:
#   g(η) = α·log_dens(lik, η, y) − (η−m)²/(2s2) − ½log(2π s2)
_tilted_g(lik::Likelihood, y, m::Real, s2::Real, power::Float64, η::Real) =
    power*log_dens(lik, η, y) - 0.5*((η - m)^2/s2 + log(2π*s2))

# tilted mode η* and width w = 1/√(−g''(η*)) by safeguarded Newton (Newton step
# with bisection fallback) on g'(η) = α·ℓ'(η) − (η−m)/s2 over the quadrature
# range [m−L√s2, m+L√s2]; ForwardDiff derivatives of log_dens. Returns
# (η*, w, ℓ''(η*)) or nothing (no interior mode / non-differentiable).
function _tilted_mode_1d(lik::Likelihood, y, m::Real, s2::Real, power::Float64; L::Real=8.0, tol::Float64=1e-9, maxit::Int=40)
    s = sqrt(s2); lo = m - L*s; hi = m + L*s
    ℓ1(η) = power*ForwardDiff.derivative(ξ -> log_dens(lik, ξ, y), η)
    h(η) = ℓ1(η) - (η - m)/s2
    hlo = h(lo); hhi = h(hi)
    # ±Inf is fine for the bracketing signs (e.g. Poisson: −e^η at the right
    # edge); only NaN (non-differentiable log_dens) bails
    (isnan(hlo) || isnan(hhi) || !(hlo > 0 && hhi < 0)) && return nothing
    η = clamp(m, lo, hi)
    for _ in 1:maxit
        hh = h(η)
        abs(hh) < tol && break
        ℓ2 = power*ForwardDiff.derivative(ξ -> ForwardDiff.derivative(ζ -> log_dens(lik, ζ, y), ξ), η)
        g2 = ℓ2 - 1/s2
        ηn = g2 < -1e-300 ? η - hh/g2 : NaN
        if isfinite(ηn) && lo < ηn < hi
            η = ηn
        else
            hh > 0 ? (lo = η) : (hi = η)
            η = 0.5*(lo + hi)
        end
    end
    ℓ2 = power*ForwardDiff.derivative(ξ -> ForwardDiff.derivative(ζ -> log_dens(lik, ζ, y), ξ), η)
    g2 = ℓ2 - 1/s2
    g2 < 0 || return nothing
    (η, 1/sqrt(-g2), ℓ2)
end

# rung a: adaptive quadrature (QuadGK) of the VECTOR integrand
# [1, η, η²]·exp(g(η)−gm) over the cavity range [m−L√s2, m+L√s2]. When the
# tilted mode (η*, w) is known, the range is split into [a, η*−Lw],
# [η*−Lw, η*+Lw], [η*+Lw, b] so the (possibly narrow) peak sits INSIDE a
# narrow segment where Gauss–Kronrod resolves it, instead of at a segment
# edge or buried in a wide one. One call gives z, E[η], E[η²] → (lz, μ, σ2).
# gm shifts the integrand (estimated exactly at the mode/mean — never from
# the GH nodes, which may have missed the peak). Returns nothing on failure.
function _quadgk_moments_1d(lik::Likelihood, y, m::Real, s2::Real, power::Float64, gm::Real, mode;
                            L::Real=8.0, rtol::Float64=1e-9)
    s = sqrt(s2); a = m - L*s; b = m + L*s
    gfun(η) = _tilted_g(lik, y, m, s2, power, η)
    f(η) = begin
        d = gfun(η) - gm
        d > 0.0 ? exp(min(d, 700.0)) : (d > -745.0 ? exp(d) : 0.0)
    end
    vf(η) = (e = f(η); SVector(e, e*η, e*η*η))
    pts = if mode !== nothing
        ηs, w = mode
        c1 = clamp(ηs - L*w, a, b); c2 = clamp(ηs + L*w, a, b)
        c1 < c2 ? (a, c1, c2, b) : (a, b)
    else
        (a, b)
    end
    val, err = quadgk(vf, pts...; rtol=rtol, atol=1e-300)
    I0, I1, I2 = val
    (isfinite(I0) && I0 > 0 && err[1] < 1e-6*max(1.0, abs(I0))) || return nothing
    lz = gm + log(I0); μ = I1/I0; σ2 = I2/I0 - μ*μ
    (isfinite(lz) && isfinite(μ) && σ2 > 0) || return nothing
    (lz, μ, σ2)
end

# rung b: small fixed trapezoid grid (N nodes) centered on the tilted MODE
# η*, width w from −g''(η*) — for log-concave likelihood-dominated cavities
# (wide cavity: the GH nodes at the cavity mean miss the likelihood peak,
# pois_stability.md). Trapezoid over [η*−Lw, η*+Lw] of exp(g) directly.
function _trap_moments_mode_1d(lik::Likelihood, y, m::Real, s2::Real, power::Float64, ηs::Real, w::Real;
                               L::Real=8.0, N::Int=65)
    a = ηs - L*w; b = ηs + L*w
    ηv = collect(range(a, b, N))
    h = (b - a)/(N - 1)
    g = [_tilted_g(lik, y, m, s2, power, η) for η in ηv]
    lw = g .+ log(h)
    lw[1] -= log(2); lw[N] -= log(2)      # trapezoid endpoint halving
    lz = logsumexp(lw)
    isfinite(lz) || return nothing
    a_ = exp.(lw .- lz)
    μ = dot(a_, ηv); m2 = dot(a_, ηv .^ 2)
    σ2 = m2 - μ*μ
    (isfinite(μ) && σ2 > 1e-14) || return nothing
    (lz, μ, σ2)
end

# The fallback ladder, entered only when _gh_underresolved fires. Returns
# (lz, μ, σ2) — with lz from the BEST available computation, so log_ml stays
# honest (G.status/:spurious relies on it). Rungs:
#   a. adaptive quadgk of the vector integrand [1,η,η²]·exp(g(η)−gm) over the
#      cavity range [m−L√s2, m+L√s2], SPLIT AT THE TILTED MODE when known so
#      a peak narrower than the cavity cannot be missed (general; measured
#      exact to ~1e-12 on the degenerate weak-prior Poisson cavities);
#   b. mode-centered 65-node trapezoid grid, width from −g''(η*) — the
#      deterministic backup for log-concave likelihood-dominated cavities
#      (weak prior: GH nodes at the cavity mean miss the likelihood peak,
#      pois_stability.md) when quadgk fails (e.g. non-finite error estimate);
#   c. last resort: quadratic (2nd-order Taylor at the cavity mean) moments,
#      precision clamped positive — a sane update direction, never poisons Q.
function _adaptive_fallback_1d(lik::Likelihood, y, m::Real, s2::Real, power::Float64;
                               L::Real=8.0, Ngrid::Int=65, rtol::Float64=1e-9)
    mode = _tilted_mode_1d(lik, y, m, s2, power; L=L)
    # shift estimate for quadgk: exact g at the mode and at the cavity mean
    # (never from the GH nodes — they may have missed the peak)
    gm = _tilted_g(lik, y, m, s2, power, m)
    mode !== nothing && (gm = max(gm, _tilted_g(lik, y, m, s2, power, mode[1])))
    # rung a: adaptive quadgk (segmented around the mode when known)
    if isfinite(gm)
        r = _quadgk_moments_1d(lik, y, m, s2, power, gm, mode; L=L, rtol=rtol)
        r !== nothing && return r
    end
    # rung b: mode-centered trapezoid grid
    if mode !== nothing
        r = _trap_moments_mode_1d(lik, y, m, s2, power, mode[1], mode[2]; L=L, N=Ngrid)
        r !== nothing && return r
    end
    # rung c: quadratic moments at the cavity mean (precision clamped > 0)
    lz, μ, σ2 = _quadratic_moments_scalar(lik, y, m, s2, power)
    (lz, μ, max(σ2, 1e-12))
end

# ===========================================================================
# Quadratic site moments: moments of the 2nd-order TAYLOR expansion of the
# log-tilted density AT THE CAVITY MEAN m (status.md TODO). For a rank-1
# cavity N(m, s2), with the log tilted density up to the Gaussian normaliser
#   g(η) = α·log_dens(lik, η, y) − (η−m)²/(2 s2),
# Taylor-expand at the cavity mean:
#   g(η) ≈ g(m) + g'(m)·(η−m) + ½ g''(m)·(η−m)².
# The Gaussian matching this quadratic has precision and linear term
#   Q = −g''(m) = 1/s2 − α·ℓ''(m),    r = g'(m) + Q·m = α·ℓ'(m) + Q·m,
# (ℓ = log_dens(lik, ·, y); the cavity contributes 0 to g'(m) and −1/s2 to
# g''(m)), hence moments  μ = m + g'(m)/Q,  Σ = 1/Q  (Q clamped positive) and
#   lz = g(m) + ½ g'(m)²/Q − ½ log(Q·s2)
# (Gaussian integral of the Taylor polynomial, incl. the cavity normaliser
# 1/√(2π s2)). Because the cavity's own Hessian −1/s2 cancels against cavity
# removal, the SITE natural parameters reduce to
#   Qi = Q − 1/s2 = −α·ℓ''(m),   ri = r − m/s2 = α·ℓ'(m) − α·m·ℓ''(m),
# i.e. a low-rank QUASI-NEWTON update depending only on the gradient and
# Hessian of the site log-likelihood at the cavity mean (in this mode EP is
# a quasi-Newton SGD-like algorithm). Exact on Gaussian targets (GLik /
# GaussLik: g is exactly quadratic, so the Taylor expansion at m is exact,
# err ~1e-15 incl. power=α). Selected in the EP loop with
# `ep(...; moments=:quadratic)` / `fit!(...; moments=:quadratic)`.
# ===========================================================================

# scalar core of the quadratic mode: (lz, μ, σ2) of the Gaussian matching
# the 2nd-order Taylor expansion of g at the cavity mean m1 — derivatives
# evaluated directly at m1 with ForwardDiff (Dual numbers on log_dens).
function _quadratic_moments_scalar(lik::Likelihood, y, m1::Real, s2::Real, power::Float64)
    !(s2 > 0) && return (-Inf, m1, s2)    # degenerate cavity: no information
    try
        ℓ1 = ForwardDiff.derivative(η -> log_dens(lik, η, y), m1)                          # ℓ'(m)
        ℓ2 = ForwardDiff.derivative(η -> ForwardDiff.derivative(ξ -> log_dens(lik, ξ, y), η), m1)  # ℓ''(m)
        g1 = power * ℓ1                       # g'(m)  (cavity term vanishes at η = m)
        Q = 1 / s2 - power * ℓ2               # −g''(m) = site precision + cavity precision
        Q = isfinite(Q) ? max(Q, 1e-12) : 1e-12   # clamp to stay a valid Gaussian
        μ = m1 + g1 / Q
        gv = power * log_dens(lik, m1, y)     # g(m)  (cavity term vanishes at η = m)
        lz = isfinite(gv) ? gv + 0.5 * g1^2 / Q - 0.5 * log(Q * s2) : -Inf
        return (lz, μ, 1 / Q)
    catch
        # non-differentiable log_dens (hard constraints): no quadratic
        # information — cavity moments (the site update becomes a no-op)
        return (-Inf, m1, s2)
    end
end

"""
    cavity_quadratic_moments(lik, y, m, s2; power=1.0)
    cavity_quadratic_moments(lik, y, m::AbstractVector, S::AbstractMatrix; power=1.0)

"Quadratic" site moments: moments of the 2nd-order Taylor expansion of the
log-tilted density `g(η) = α·log_dens(lik, η, y) − (η−m)²/(2s2)` **at the
cavity mean** `m` (not at its mode), for a rank-1 cavity `N(m, s2)`: returns
the same `(z, lz, μ, Σ)` tuple shape as [`tilted_moments`](@ref), with
precision `Q = −g''(m) = 1/s2 − α·d²log_dens(lik, m, y)` (clamped positive),
`μ = m + g'(m)/Q`, `Σ = 1/Q`, and `lz = g(m) + ½ g'(m)²/Q − ½ log(Q·s2)` (the
Gaussian integral of the Taylor polynomial). Since the cavity Hessian
cancels in the inclusion–deletion, the site natural parameters reduce to the
quasi-Newton update `Qi = −α·d²log_dens(lik, m, y)` and
`ri = α·dlog_dens(lik, m, y) − α·m·d²log_dens(lik, m, y)` — only the gradient
and Hessian of the site log-likelihood at the cavity mean. `power=α` gives
the expansion of `f^α` (fractional EP). Exact on Gaussian targets (`GLik`,
`GaussLik` with a scalar observation: err ~1e-15). Selected inside the EP
loop with `ep(...; moments=:quadratic)` / `fit!(...; moments=:quadratic)`.
"""
function cavity_quadratic_moments(lik::Likelihood, y, m::Real, s2::Real; power::Float64=1.0)::NamedTuple{(:z, :lz, :μ, :Σ), Tuple{Float64, Float64, Vector{Float64}, Matrix{Float64}}}
    lz, μ, σ2 = _quadratic_moments_scalar(lik, y, m, s2, power)
    (z=exp(lz), lz=lz, μ=[μ], Σ=reshape([σ2], 1, 1))
end
function cavity_quadratic_moments(lik::Likelihood, y, m::AbstractVector, S::AbstractMatrix; power::Float64=1.0)
    length(m) == 1 || throw(ArgumentError("cavity_quadratic_moments supports rank-1 cavities only, got rank $(length(m))"))
    cavity_quadratic_moments(lik, y, m[1], S[1, 1]; power=power)
end
