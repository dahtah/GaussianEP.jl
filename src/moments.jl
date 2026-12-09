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
    t = _tilted_quad_diag(Val(d), lik, y, m, S, qr, stein, power)
    (z=t.z, lz=t.lz, μ=t.μ, Σ=t.Σ)
end

# rank-d quadrature WITH one-pass under-resolution diagnostics: returns
# (z, lz, μ, Σ, ess, amax, reff, grange). The statistics are computed from the
# SAME node values the moment loop already evaluates — ess = 1/Σuₙ²,
# amax = maxₙ uₙ, reff = log-range of the integrand over weight-carrying
# nodes (uₙ > 1e-8), grange = log-range over ALL nodes, with uₙ = exp(lwₙ−lz)
# the unsigned node weights — so the detector costs no extra log_dens evals
# and no extra arrays (the four diagnostics are plain Float64s in the returned
# tuple, cf. the rank-1 `_tm1_scalar_d` / `*_diag` pattern). Used by
# robust=:adaptive on rank-2/3 sites (see `_gh_underresolved_d`).
function _tilted_quad_diag(::Val{d}, lik, y, m::AbstractVector, S::AbstractMatrix, qr::QuadRule, stein::Bool, power::Float64) where {d}
    # tensor product: k^d nodes — cost explodes with d, and the robust
    # machinery is only tuned for rank ≤ 3. Rank 4 (pairwise-factor models,
    # e.g. the atom-measure/deconvolution model in eval/) is allowed with a
    # node budget; an explicit SPARSE grid (smolyak_rule(level, d),
    # qr.grid !== nothing) is allowed at ANY rank (the sparse path below is
    # dimension-generic).
    if qr.grid === nothing
        k1 = length(qr.x)
        if d > 4 || (d > 3 && k1^d > 50_000)
            throw(ArgumentError(
                "tensor quadrature: rank $d with a $(k1)-node 1-D rule means " *
                "$(k1^d) nodes per site update (cap: rank 4, ≤ 50k nodes); use " *
                "a smaller 1-D rule, a sparse grid (smolyak_rule(level, d), " *
                "forwarded as qr=...) or an analytic moment rule for this likelihood"))
        end
    end
    if !all(isfinite, S) || !all(isfinite, m)
        # state drifted to NaN (aggressive updates on non-log-concave targets):
        # signal degenerate quadrature — site_update turns lz=-Inf into a no-op
        return (z=0.0, lz=-Inf, μ=copy(m), Σ=Symmetric(Matrix{Float64}(I, d, d)),
                ess=0.0, amax=1.0, reff=Inf, grange=Inf)
    end
    # clamp the cavity covariance to the PD cone if needed (a drifted state can
    # hand us a non-PD S; better an approximate cavity than a crash). The
    # eigen-clamped fallback can itself fail on an EXTREME state (finite
    # entries but roundoff at huge scale keeps the reconstruction non-PD) —
    # then signal "no information" (lz = -Inf → the site update is a no-op)
    # instead of crashing the whole fit.
    local L
    ok_cav = try
        L = cholesky(Symmetric(S)).L
        true
    catch
        L = try
            F = eigen(Symmetric(S))
            cholesky(Symmetric(F.vectors * Diagonal(clamp.(F.values, 1e-12, Inf)) * F.vectors')).L
        catch
            nothing
        end
        L !== nothing
    end
    if !ok_cav
        return (z=0.0, lz=-Inf, μ=copy(m), Σ=Symmetric(Matrix{Float64}(I, d, d)),
                ess=0.0, amax=1.0, reff=Inf, grange=Inf)
    end
    # qr.grid === nothing: full tensor product of the 1-D rule (x, w).
    # qr.grid !== nothing (smolyak_rule(level, d)): explicit d×npts sparse
    # grid with signed weights — handled with a signed log-sum-exp below.
    # RT = working eltype: Float64 on the EP hot path (identical code), but
    # ForwardDiff Dual when called under autodiff (src/derivs.jl
    # site_moment_grad) — cholesky/logsumexp/logaddexp and small-matrix
    # cholesky/logdet/inv/\ are all Dual-safe, so the accumulators are typed
    # with the promoted eltype instead of hardcoded Float64.
    RT = promote_type(eltype(m), eltype(S), Float64)
    sgn = qr.grid === nothing ? nothing : sign.(qr.w)
    gmax = convert(RT, -Inf); gmin = convert(RT, Inf)
    if qr.grid === nothing
        k = length(qr.x)
        npts = k^d
        lw = Vector{RT}(undef, npts)
        ηs = Vector{Vector{RT}}(undef, npts)
        for (n, I) in enumerate(CartesianIndices(ntuple(_ -> 1:k, d)))
            z = [qr.x[I[j]] for j in 1:d]
            η = m + L*z
            ηs[n] = η
            v = power*log_dens(lik, η, y) + sum(log(qr.w[I[j]]) for j in 1:d)
            lw[n] = v
            v > gmax && (gmax = v)
            v < gmin && (gmin = v)
        end
        lz = logsumexp(lw)
    else
        Z = qr.grid
        size(Z, 1) == d || throw(ArgumentError("quadrature grid has $(size(Z,1)) rows but the site has rank $d"))
        npts = size(Z, 2)
        lw = Vector{RT}(undef, npts)
        ηs = Vector{Vector{RT}}(undef, npts)
        for n in 1:npts
            η = m + L*view(Z, :, n)
            ηs[n] = η
            v = power*log_dens(lik, η, y) + qr.logw[n]   # logw = log|w|
            lw[n] = v
            v > gmax && (gmax = v)
            v < gmin && (gmin = v)
        end
        # signed log-sum-exp: lz = log(Σ sgn(wₙ) exp(lwₙ)); if the signed
        # quadrature sum is non-positive (possible with Smolyak's negative
        # weights on hard factors) treat as degenerate → cavity moments below
        lse = logsumexp(lw)
        s = convert(RT, 0.0)
        @inbounds for n in 1:npts
            s += sign(qr.w[n]) * exp(lw[n] - lse)
        end
        lz = s > 0.0 ? lse + log(s) : convert(RT, -Inf)
    end
    grange = gmax - gmin
    if !isfinite(lz)
        # all nodes have zero weight (e.g. cavity entirely inside a hard core),
        # or the signed sparse-grid sum cancelled: no information — fall back
        # to the cavity moments
        return (z=0.0, lz=-Inf, μ=copy(m), Σ=Symmetric(S),
                ess=0.0, amax=1.0, reff=Inf, grange=grange)
    end
    # one-pass statistics on the unsigned node weights uₙ = exp(lwₙ − lz)
    sa = convert(RT, 0.0); umax = convert(RT, 0.0); geffmin = convert(RT, Inf)
    @inbounds for n in 1:npts
        u = exp(lw[n] - lz)
        u > umax && (umax = u)
        sa += u*u
        u > 1e-8 && lw[n] < geffmin && (geffmin = lw[n])
    end
    ess = 1/sa
    reff = gmax - geffmin
    a = sgn === nothing ? exp.(lw .- lz) : sgn .* exp.(lw .- lz)
    if maximum(a) >= 1 - 1e-12
        # degenerate quadrature: a single node carries all the weight — no
        # information; return the cavity moments (=> dQ = dr = 0) instead of a
        # near-zero tilted covariance (pois_stability.md §5a)
        return (z=exp(lz), lz=lz, μ=copy(m), Σ=Symmetric(S),
                ess=ess, amax=umax, reff=reff, grange=grange)
    end
    μ = zeros(RT, d)
    for n in 1:length(ηs)
        μ .+= a[n] * ηs[n]
    end
    Σ = zeros(RT, d, d)
    for n in 1:length(ηs)
        δ = ηs[n] .- μ
        Σ .+= a[n] * (δ * δ')
    end
    (z=exp(lz), lz=lz, μ=μ, Σ=Symmetric(Σ), ess=ess, amax=umax, reff=reff, grange=grange)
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
# scalar y (rank-1 GaussLik sites, e.g. glm_model(X, y, GaussLik())): the factor
# is N(y; η, 1) = GLik(σ=1) (log_dens matches bit-identically), so the closed
# form applies — without this the hot path falls back to node quadrature for a
# likelihood whose tilted moments are exact.
_tm1_analytic(::GaussLik, y::Real, m1::Real, s2::Real, power::Float64) =
    _tm1_analytic(GLik(), y, m1, s2, power)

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

# analytic: Laplace factor f(η) = (λ/2)·exp(-λ|η - c|), c = _laplace_c(y), rank 1.
# f^α is again Laplace-shaped (rate αλ, constant (λ/2)^α), so the rule holds for
# ANY power α > 0 (fractional EP included). Split the tilted integral at the
# kink η = c: with s = √s2, d = m1 - c, λ' = αλ and the standardised kink
# positions p = (d - λ's2)/s, q = (-d - λ's2)/s, the two sides are the
# exponentially tilted Gaussians N(m1 ∓ λ's2, s2) truncated at c, with masses
#   A₊ = exp(λ'²s2/2 - λ'd)·Φ(p),   A₋ = exp(λ'²s2/2 + λ'd)·Φ(q),
# and, with r₊ = φ(p)/Φ(p), r₋ = φ(q)/Φ(q) the Mills ratios, the moments of
# u = η - m1 on each side follow from the truncated-normal formulas:
#   E[u 1₊] = exp(lA₊)·(s·r₊ - λ's2),     E[u 1₋] = exp(lA₋)·(λ's2 - s·r₋)
#   E[u²1₊] = exp(lA₊)·s2·(1 + λ'²s2 + q·r₊),  E[u²1₋] = exp(lA₋)·s2·(1 + λ'²s2 + p·r₋)
# Everything is kept in log-space (logaddexp / _normlogcdf, Mills ratio via
# erfcx in _log_mills_ratio) — stable for large λ'd or λ'²s2/2, mirroring the
# cancellation-safe style of NonEdgeLik (src/lgm.jl). Returns (lz, μ, σ2).
function _tm1_analytic(l::LaplaceLik, y, m1::Real, s2::Real, power::Float64)
    power > 0 || return nothing
    λ = power * l.λ                      # f^α ∝ Laplace with rate αλ
    c = _laplace_c(y)
    s = sqrt(s2)
    d = m1 - c
    p = (d - λ*s2)/s
    q = (-d - λ*s2)/s
    e = 0.5*λ^2*s2
    lA₊ = e - λ*d + _normlogcdf(p)
    lA₋ = e + λ*d + _normlogcdf(q)
    L = logaddexp(lA₊, lA₋)
    !(L > -Inf) && return (-Inf, m1, s2)    # degenerate cavity (s2 = 0): no information
    lz = power*log(l.λ/2) + L
    a₊ = exp(lA₊ - L); a₋ = exp(lA₋ - L)
    u1 = 0.0; u2 = 0.0
    if isfinite(lA₊)
        r₊ = exp(_log_mills_ratio(p))
        u1 += a₊*(s*r₊ - λ*s2)
        u2 += a₊*s2*(1 + λ^2*s2 + q*r₊)
    end
    if isfinite(lA₋)
        r₋ = exp(_log_mills_ratio(q))
        u1 += a₋*(λ*s2 - s*r₋)
        u2 += a₋*s2*(1 + λ^2*s2 + p*r₋)
    end
    (isfinite(u1) && isfinite(u2)) || return (-Inf, m1, s2)
    μ = m1 + u1
    σ2 = max(u2 - u1^2, 1e-14)
    (lz, μ, σ2)
end

_tm1_analytic(lik, y, m1, s2, power) = nothing   # → quadrature fallback

# ── piecewise-exponential tilted moments (shared core) ──
# Tilted moments of a rank-1 cavity N(m1, s2) against a piecewise-exponential
# factor with a kink at η = c:
#   f(η) ∝ exp(lc) · exp(+λL·(η-c))  for η < c,   exp(-λR·(η-c))  for η ≥ c
# (λL, λR > 0 the two slopes, lc a log-constant). Splitting at the kink, each
# side is an exponent-shifted Gaussian truncated at c — the exact same
# construction as the LaplaceLik rule above, with DIFFERENT slopes on the two
# sides (Laplace: λL = λR = λ). Used by QuantileLik (asymmetric Laplace /
# quantile regression). Dual-safe arithmetic (ForwardDiff Duals can ride on
# λL/λR/lc — the θ-parameterized rules in derivs.jl reuse this core).
# With d = m1 - c, s = √s2, standardised kink positions
#   zL = (-d - λL·s2)/s (left),  zR = (d - λR·s2)/s (right),
# the side masses are
#   lAL = λL·d + λL²·s2/2 + logΦ(zL),   lAR = -λR·d + λR²·s2/2 + logΦ(zR),
# and with Mills ratios rL = φ(zL)/Φ(zL), rR = φ(zR)/Φ(zR):
#   E[u·1L] = aL·(λL·s2 - s·rL),        E[u·1R] = aR·(s·rR - λR·s2)
#   E[u²·1L] = aL·(λL²s2² + s2 + s·rL·(d - λL·s2))
#   E[u²·1R] = aR·(λR²s2² + s2 - s·rR·(d + λR·s2))
# with u = η - m1, aL/aR the normalised side weights. Everything log-space
# (logaddexp, _normlogcdf, erfcx Mills ratios) as in the LaplaceLik rule.
# Returns (lz, μ, σ2); degenerate cavities (s2 → 0, or non-finite moments)
# return (-Inf, m1, s2) = "no information".
function _tm1_piecewise_exp(λL, λR, lc, c::Real, m1::Real, s2::Real)
    s = sqrt(s2)
    d = m1 - c
    zL = (-d - λL*s2)/s
    zR = (d - λR*s2)/s
    lAL = λL*d + λL*λL*s2/2 + _normlogcdf(zL)
    lAR = -λR*d + λR*λR*s2/2 + _normlogcdf(zR)
    L = logaddexp(lAL, lAR)
    !(L > -Inf) && return (-Inf, m1, s2)     # degenerate cavity: no information
    lz = lc + L
    aL = exp(lAL - L); aR = exp(lAR - L)
    u1 = 0.0; u2 = 0.0
    if isfinite(lAL)
        rL = exp(_log_mills_ratio(zL))
        u1 += aL*(λL*s2 - s*rL)
        u2 += aL*(λL*λL*s2*s2 + s2 + s*rL*(d - λL*s2))
    end
    if isfinite(lAR)
        rR = exp(_log_mills_ratio(zR))
        u1 += aR*(s*rR - λR*s2)
        u2 += aR*(λR*λR*s2*s2 + s2 - s*rR*(d + λR*s2))
    end
    (isfinite(u1) && isfinite(u2)) || return (-Inf, m1, s2)
    μ = m1 + u1
    σ2 = max(u2 - u1*u1, 1e-14)
    (lz, μ, σ2)
end

# analytic: asymmetric-Laplace (quantile-regression) factor, rank 1, ANY
# power p > 0. f(η) = (α(1-α)/σ)·exp(-ρ_α(y-η)/σ) is piecewise exponential
# in η with kink at c = y: left slope α/σ, right slope (1-α)/σ (f^p: slopes
# p·α/σ, p·(1-α)/σ, log-constant p·log(α(1-α)/σ)) — the QuantileLik instance
# of the shared _tm1_piecewise_exp core. At α = 1/2 it reduces to the
# LaplaceLik rule with λ = 1/(2σ).
function _tm1_analytic(l::QuantileLik, y::Real, m1::Real, s2::Real, power::Float64)
    power > 0 || return nothing
    λL = power * l.α / l.σ
    λR = power * (1 - l.α) / l.σ
    lc = power * log(l.α * (1 - l.α) / l.σ)
    _tm1_piecewise_exp(λL, λR, lc, y, m1, s2)
end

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

# analytic: Laplace factor f(η) = (λ/2)·exp(-λ|η - c|), rank 1, ANY power α > 0
# (f^α is again Laplace-shaped — closed forms via erf/erfc, see _tm1_analytic
# above; power ≤ 0 → generic quadrature fallback). sparse_lm builds rank-1
# Laplace sites only (`A_i = e_i'`), and log_dens(::LaplaceLik, ::AbstractVector)
# is undefined, so rank-d Laplace sites are not supported — rank > 1 throws.
function tilted_moments(l::LaplaceLik, y, m::AbstractVector, S::AbstractMatrix, qr::QuadRule; stein::Bool=false, power::Float64=1.0)
    length(m) == 1 || throw(ArgumentError("LaplaceLik sites are rank 1, got rank $(length(m)) (a rank-d Laplace factor would need a vector log_dens, which is not defined)"))
    a = _tm1_analytic(l, y, m[1], S[1, 1], power)
    if a !== nothing
        lz, μ, σ2 = a
        return (z=exp(lz), lz=lz, μ=[μ], Σ=reshape([σ2], 1, 1))
    end
    return _tilted_moments_1d(l, y, m[1], S[1, 1], qr, stein, power)
end

# analytic: asymmetric-Laplace (quantile-regression) factor, rank 1, any
# power p > 0 (f^p is again piecewise exponential — see _tm1_analytic above).
# Quantile-regression sites are rank 1 (A_i = x_i' or e_i'); a rank-d
# asymmetric-Laplace factor is not supported (no vector log_dens).
function tilted_moments(l::QuantileLik, y::Real, m::AbstractVector, S::AbstractMatrix, qr::QuadRule; stein::Bool=false, power::Float64=1.0)
    length(m) == 1 || throw(ArgumentError("QuantileLik sites are rank 1, got rank $(length(m)) (a rank-d asymmetric-Laplace factor would need a vector log_dens, which is not defined)"))
    a = _tm1_analytic(l, y, m[1], S[1, 1], power)
    if a !== nothing
        lz, μ, σ2 = a
        return (z=exp(lz), lz=lz, μ=[μ], Σ=reshape([σ2], 1, 1))
    end
    return _tilted_moments_1d(l, y, m[1], S[1, 1], qr, stein, power)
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

"""
    _gh_underresolved_d(ess, amax, reff, grange, k1, npts, d)

Rank-`d` generalization of the one-pass under-resolution detector
([`_gh_underresolved`](@ref)), from the same four statistics computed on the
nodes already evaluated by `_tilted_quad_diag` (tensor or Smolyak grid):
`ess` = ESS of the unsigned log-space node weights, `amax` = largest node
weight, `reff` = log-range over weight-carrying nodes, `grange` = log-range
over all nodes. `npts` is the total node count and `k1` the per-dimension
node count (`length(qr.x)` for a tensor rule, `length(qr.w)` for a Smolyak
grid); for `d == 1` this reduces to `_gh_underresolved` (`k1 = npts = k`).

For `d ≥ 2` the ESS threshold scales with the per-dimension count `k1`, not
`npts`: a healthy d-dimensional tensor grid spreads its ESS over `k1^d` nodes
(a much smaller fraction of `npts` than in 1-D), so `0.1·npts` would fire
everywhere. `amax` and `reff` are dimension-free and keep the rank-1
thresholds. The `grange` rule only counts total underflow in `d ≥ 2`
(`grange > 1e10`): exp-link factors (Poisson) give large but finite
log-ranges at the outer GH nodes of a perfectly healthy wide rank-d cavity
(~e^{8s}), so only astronomical ranges (a node at −Inf, a missed peak)
signal under-resolution there. Thresholds calibrated on real rank-2 runs
(eval/probe_detector_rankd.jl): the β=2 log-gas cavities where GH30 fails
(ess = 1, amax = 1, grange up to 1e9) and wide-cavity rank-2 Poisson
(amax = 1, grange = Inf) all fire, while converged gas (β ∈ {0.5, 1},
quadratic-H) and converged rank-2 Poisson fixed points (ess ≥ 5.4,
amax ≤ 0.43, grange ≤ 2e6) never do.
"""
function _gh_underresolved_d(ess::Real, amax::Real, reff::Real, grange::Real, k1::Int, npts::Int, d::Int)
    d == 1 && return _gh_underresolved(ess, amax, reff, grange, k1)
    (ess < max(2.0, 0.1*k1)) || (amax >= 0.45) || (reff > 25.0) || (grange > 1e10)
end

"""
    _quad_noop(lz, ess) -> Bool

True when a tilted-moment quadrature carried NO information about the site
factor, so the resulting site update is a no-op by construction
(`dQ = dr = 0`, the factor is silently ignored):

- `lz = -Inf`: the tilted integrand is ≈ 0 on every node (e.g. the cavity sits
  entirely inside a hard core, or a hard wall lies many cavity sds away) — see
  the `!isfinite(lz)` branches of `_tm1_scalar_d` / `_tilted_quad_diag`;
- `ess ≈ 1`: a single node carries (essentially) all the weight, so the tilted
  variance underflows and the routines return the CAVITY moments instead
  (the `σ2raw ≤ 1e-11` / `maximum(a) ≥ 1-1e-12` branches).

These are the two failure modes counted by `EPApprox.ndegenerate`
(DECONV_EP.md §5): they make `log_ml` silently omit the factor, and they can
disable an entire interaction (the deconvolution model's repulsion walls).
`ess = NaN` (analytic rule, quadrature-free moments) is NOT degenerate.
"""
_quad_noop(lz::Real, ess::Real) = !isfinite(lz) || (ess < 1 + 1e-6)

# ===========================================================================
# SHAPE-mismatch trigger for the adaptive ladder (DECONV_EP.md §8)
#
# `_gh_underresolved` / `_gh_underresolved_d` flag CONCENTRATION: a single node
# carrying the integral, or a log-range wider than the grid. A wall-type factor
# spread over a thin shell (a smooth barrier around ‖η‖ ≈ r, a thin annulus of
# an indicator, a hard edge straddling the nodes) fails neither: its weight is
# spread over several nodes (ess 4-5), no node dominates (amax ≤ 0.3) and the
# range over carrying nodes is small (reff ≈ 0-2) — yet the tilted moments are
# wrong by 50-500% (the shell is thinner than the node spacing, so the nodes
# sample the geometry, not the shape).
#
# The generalization of the `robust=:trap` cross-check (`moment_disagreement`:
# compute the same tilted moments with a second, independent rule and compare)
# to rank d, at a cost that stays inside the "cheap" budget: the comparison rule
# is the SAME Gauss–Hermite family a little coarser, so the two rules share their
# bias direction and any disagreement is a genuine resolution error.
#
#   rank 1:  k → max(4, k÷2)   nodes per dimension (10 vs 20 nodes)
#   rank ≥ 2: k → max(4, k-1)  nodes per dimension (a plain tensor rule at small
#            k is itself inaccurate — k÷2 disagrees by up to 2e-1 on a perfectly
#            smooth rank-2/3 tilt, which would fire everywhere; dropping a single
#            node keeps the coarse rule in its asymptotic regime: ≤ 1e-1 on the
#            smooth cases, ≥ 1.2 on thin shells)
#
# Calibration (the rank-1/rank-2/rank-3 detector tests in
# test/quad_diagnostics.jl + test/robust_adaptive_rankd.jl): on the CONVERGED
# fixed points of the whole suite (logit / Poisson GLMs at k = 20 and 40, smooth
# rank-2/3 factors, gas models) the disagreement is ≤ 1e-4 (rank 1) and ≤ 1e-1
# (rank 2/3, dominated by the coarse rule's own error at k = 7-11); on thin-shell
# wall factors it is 0.3-12. `_SHAPE_TOL = 0.3` sits between them with a ≥ 3×
# margin on BOTH sides, so well-resolved smooth factors never pay for the ladder.
# ===========================================================================

# disagreement threshold (log-normalizer / cavity-sd / cavity-variance units)
const _SHAPE_TOL = 0.3

"""
    _shape_rule(qr::QuadRule, rank1::Bool) -> Union{Nothing,QuadRule}

Companion rule of the [`robust=:adaptive`](@ref ep) SHAPE-mismatch cross-check:
the same Gauss–Hermite family, `max(4, k÷2)` nodes per dimension for rank-1
sites (`rank1 = true`) and `max(4, k-1)` for rank ≥ 2 (see the block comment
above for the calibration). `nothing` for a sparse grid (`qr.grid !== nothing`),
where a coarser companion is not defined cheaply — the concentration triggers
still apply there.
"""
_shape_rule(qr::QuadRule, rank1::Bool) =
    qr.grid === nothing ? QuadRule(rank1 ? max(4, degree(qr) ÷ 2) : max(4, degree(qr) - 1)) : nothing

# max relative disagreement of two moment computations of the SAME tilted
# density, in scale-free units: |Δlz|, |Δμ|/sd_cav and |Δσ²|/var_cav
@inline function _shape_disagreement(lza::Real, μa::AbstractVector, Σa::AbstractMatrix,
                                     lzb::Real, μb::AbstractVector, Σb::AbstractMatrix,
                                     S::AbstractMatrix)
    isfinite(lzb) || return Inf              # the coarse rule lost the integrand
    d = length(μa)
    sc = 0.0
    @inbounds for k in 1:d
        sc += S[k, k]
    end
    sc = sc / max(d, 1)                      # mean cavity variance = natural scale
    dμ = 0.0; dσ = 0.0
    @inbounds for k in 1:d
        t = abs(μa[k] - μb[k])
        t > dμ && (dμ = t)
        for l in 1:d
            t = abs(Σa[k, l] - Σb[k, l])
            t > dσ && (dσ = t)
        end
    end
    inv_scale = 1 / max(sc, 1e-300)
    return max(abs(lza - lzb), dμ * sqrt(inv_scale), dσ * inv_scale)
end

"""
    _shape_mismatch_1d(lik, y, m1, s2, qrc, lzt, μt, σ2t, power) -> Bool

Rank-1 SHAPE-mismatch check (DECONV_EP.md §8): recompute the tilted moments of
the same cavity with the coarse companion rule `qrc` ([`_shape_rule`](@ref))
and compare against the moments `(lzt, μt, σ2t)` the main rule produced — the
`robust=:adaptive` generalization of the rank-1 `moment_disagreement`
cross-check. `qrc === nothing` disables the check (sparse grid / mode off).
"""
function _shape_mismatch_1d(lik::Likelihood, y, m1::Real, s2::Real, qrc::Union{Nothing,QuadRule},
                            lzt::Real, μt::Real, σ2t::Real, power::Float64)
    qrc === nothing && return false
    lzb, μb, σ2b = _tilted_moments_scalar_diag(lik, y, m1, s2, qrc, false, power)[1:3]
    d = _shape_disagreement(lzt, [μt], reshape([σ2t], 1, 1), lzb, [μb], reshape([σ2b], 1, 1),
                            reshape([s2], 1, 1))
    return d > _SHAPE_TOL
end

"""
    _shape_mismatch_d(lik, y, m, S, qrc, lzt, μt, Σt, power) -> Bool

Rank-`d` SHAPE-mismatch check (DECONV_EP.md §8): the tensor-grid counterpart of
[`_shape_mismatch_1d`](@ref) for `robust=:adaptive` rank-2/3 sites — recompute
the rank-`d` tilted moments with the coarse companion rule and compare
log-normalizer, tilted mean and tilted covariance against the main rule's.
"""
function _shape_mismatch_d(lik::Likelihood, y, m::AbstractVector, S::AbstractMatrix,
                           qrc::Union{Nothing,QuadRule}, lzt::Real, μt::AbstractVector,
                           Σt::AbstractMatrix, power::Float64)
    qrc === nothing && return false
    d = length(m)
    t = _tilted_quad_diag(Val(d), lik, y, m, S, qrc, false, power)
    dd = _shape_disagreement(lzt, μt, Σt, t.lz, t.μ, Matrix(t.Σ), S)
    return dd > _SHAPE_TOL
end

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
# Rank-d (d = 2, 3) adaptive fallback ladder, entered only when
# _gh_underresolved_d fires on the rank-d quadrature nodes. Same principle as
# the rank-1 ladder: O(tens-to-hundreds of log_dens evals), not a 401^d tensor
# trapezoid. Rungs:
#   (a) tilted mode η* by safeguarded Newton on ∇g(η) = α·∇log_dens(lik,η,y) −
#       S⁻¹(η−m) (ForwardDiff gradient/Hessian; d ≤ 3 so dense linear algebra
#       is fine), modified-Newton step (Hessian shifted to be negative
#       definite) + backtracking line search on g, clamped to the cavity box
#       m ± L·sqrt(diag S);
#   (b) mode-centered TENSOR TRAPEZOID grid around η*, per-dim half-width
#       L·w_j with w = sqrt(diag((−g''(η*))⁻¹)) from the Hessian at the mode
#       (capped at 10·sqrt(S_jj)), nested refinement N → ~2N per dim
#       (41→81 for d=2, 11→21 for d=3) until the (lz, μ, Σ) triple
#       stabilises — NOT 401 per dim: the trapezoid rule is spectrally
#       accurate for the Gaussian×smooth factors that reach this rung, so a
#       few dozen nodes per dim over ±L·w suffice; a cavity-centered grid is
#       computed as well (log-convex factors like ||η||^β make the tilted
#       density wider than the local Hessian) and the better of the two is
#       kept (converged grids: largest lz; else the mode grid);
#   (d) Smolyak sparse grid with trapezoid base rules,
#       smolyak_rule(level, d; base=:trap), as an option for d = 2–3;
#   (c) last resort: rank-d quadratic (2nd-order Taylor at the cavity MEAN)
#       moments via cavity_quadratic_moments, Q = −g''(m) PSD-clamped,
#       μ = m + Q⁻¹g'(m) — O(1), never poisons Q.
# Each rung returns its own lz, so lz comes from the best computation and
# log_ml / G.status stay honest.
# ===========================================================================

# log of the rank-d tilted integrand incl. the cavity normaliser:
#   g(η) = α·log_dens(lik, η, y) − ½(η−m)'S⁻¹(η−m) − ½(d·log 2π + logdet S)
# (Si = S⁻¹ and ldS = logdet S precomputed by the caller). The quadratic form
# is unrolled by hand — no temporaries, this runs once per grid node.
function _tilted_g_d(lik::Likelihood, y, m::AbstractVector, Si::AbstractMatrix, ldS::Real, power::Float64, η::AbstractVector)
    d = length(m)
    q = 0.0
    @inbounds for j in 1:d, k in 1:d
        q += (η[j] - m[j]) * Si[j, k] * (η[k] - m[k])
    end
    power*log_dens(lik, η, y) - 0.5*q - 0.5*(d*log(2π) + ldS)
end

# (a) tilted mode η* and per-dim widths w = sqrt(diag((−g''(η*))⁻¹)) by
# safeguarded Newton on ∇g over the cavity box [m−L·s, m+L·s]
# (s = sqrt(diag S)). Returns (η*, w, g''(η*)) or nothing (no interior mode /
# non-differentiable log_dens / no convergence).
function _tilted_mode_d(lik::Likelihood, y, m::AbstractVector, S::AbstractMatrix, power::Float64; kwargs...)
    try
        return _tilted_mode_d_impl(lik, y, m, S, power; kwargs...)
    catch
        return nothing    # any failure (singular cavity, NaN autodiff): no mode
    end
end
function _tilted_mode_d_impl(lik::Likelihood, y, m::AbstractVector, S::AbstractMatrix, power::Float64;
                        L::Real=8.0, tol::Float64=1e-8, maxit::Int=60)
    d = length(m)
    mv = Vector{Float64}(m)                 # concrete: the closures must not box
    Sm = Symmetric(Matrix{Float64}(S))
    Si = inv(Sm)
    ldS = logdet(Sm)
    gfun(η) = _tilted_g_d(lik, y, mv, Si, ldS, power, η)
    gradf(η) = power*ForwardDiff.gradient(ξ -> log_dens(lik, ξ, y), η) - Si*(η .- mv)
    hessf(η) = Symmetric(power*ForwardDiff.hessian(ξ -> log_dens(lik, ξ, y), η) - Si)
    s = sqrt.(diag(Sm))
    lo = mv .- L.*s
    hi = mv .+ L.*s
    η = clamp.(mv, lo, hi)
    gη = gfun(η)
    isfinite(gη) || return nothing
    for _ in 1:maxit
        gr = gradf(η)
        (any(isnan, gr) || !all(isfinite, gr)) && return nothing
        norm(gr, Inf) < tol && break
        F = eigen(hessf(η))
        λ = F.values
        any(!isfinite, λ) && return nothing
        # modified Newton: shift the Hessian to be negative definite; the step
        # is applied in the eigenbasis (no factorization — robust to an
        # (almost) singular Hessian, e.g. at a hole edge)
        shift = λ[end] > -1e-10 ? λ[end] + 1e-8 : 0.0
        dinv = clamp.(1 ./ (λ .- shift), -1e12, -1e-12)   # H̃ ND: all λ−shift < 0
        Δ = -(F.vectors * Diagonal(dinv) * (F.vectors' * gr))   # ascent step: −H̃ PD
        t = 1.0
        moved = false
        for _ in 1:40               # backtracking line search on g
            ηn = clamp.(η .+ t.*Δ, lo, hi)
            gn = gfun(ηn)
            if isfinite(gn) && gn >= gη - 1e-10*max(1.0, abs(gη))
                η = ηn; gη = gn; moved = true
                break
            end
            t *= 0.5
        end
        moved || break
    end
    gr = gradf(η)
    (any(isnan, gr) || !all(isfinite, gr)) && return nothing
    norm(gr, Inf) < max(tol, 1e-6) || return nothing   # no reliable mode
    H = hessf(η)
    w = try
        sqrt.(diag(inv(Symmetric(-H))))         # sqrt(diag((−H)⁻¹)), −H PD at an interior max
    catch
        s                                       # fall back to the cavity scales
    end
    w = clamp.(w, 1e-10 .* s, 10.0 .* s)        # sane grid box
    (η, w, H)
end

# (b) tensor trapezoid grid of N nodes per dim over the box
# center ± L·w (log-space weights incl. the cavity normaliser, trapezoid
# endpoint halving per dim). Returns (lz, μ, Σ) or nothing when the grid
# did not resolve the tilted density (single dominant node / non-PD Σ).
function _trap_moments_mode_d(lik::Likelihood, y, m::AbstractVector, S::AbstractMatrix, power::Float64,
                              center::AbstractVector, w::AbstractVector; L::Real=10.0, N::Int=41)
    d = length(m)
    mv = Vector{Float64}(m); cv = Vector{Float64}(center); wv = Vector{Float64}(w)  # concrete: the per-node closure must not box
    Sm = Symmetric(Matrix{Float64}(S))
    Si = inv(Sm); ldS = logdet(Sm)
    gfun(η) = _tilted_g_d(lik, y, mv, Si, ldS, power, η)
    ax = [range(cv[j] - L*wv[j], cv[j] + L*wv[j], N) for j in 1:d]
    logh = sum(log(step(a)) for a in ax)
    npts = N^d
    lw = Vector{Float64}(undef, npts)
    ηb = Vector{Float64}(undef, d)     # reused node buffer — no per-node alloc
    n = 0
    for I in CartesianIndices(ntuple(_ -> 1:N, d))
        n += 1
        @inbounds for j in 1:d
            ηb[j] = ax[j][I[j]]
        end
        v = gfun(ηb) + logh
        for j in 1:d                       # trapezoid endpoint halving per dim
            (I[j] == 1 || I[j] == N) && (v -= log(2))
        end
        lw[n] = v
    end
    lz = logsumexp(lw)
    isfinite(lz) || return nothing
    a = exp.(lw .- lz)
    amax = maximum(a)
    amax >= 1 - 1e-12 && return nothing   # grid did not resolve the density
    LI = LinearIndices(ntuple(_ -> 1:N, d))
    μ = zeros(d)
    @inbounds for I in CartesianIndices(ntuple(_ -> 1:N, d))
        an = a[LI[I]]
        for j in 1:d
            μ[j] += an * ax[j][I[j]]
        end
    end
    Σ = zeros(d, d)
    @inbounds for I in CartesianIndices(ntuple(_ -> 1:N, d))
        an = a[LI[I]]
        for j in 1:d, k in 1:d
            Σ[j, k] += an * (ax[j][I[j]] - μ[j]) * (ax[k][I[k]] - μ[k])
        end
    end
    Σs = Symmetric(Σ)
    (all(isfinite, μ) && all(isfinite, Σ) && isposdef(Σs)) || return nothing
    (lz, μ, Σs)
end

# nested refinement of the grid over the box center ± L·w: N → 2N−1 per dim
# until the (lz, μ, Σ) triple stabilises (relative tol). Returns
# (result, converged, lastdiff): the finest triple computed (the best
# available), whether the last refinement step met tol (a converged grid
# resolves the integrand — an aliased coarse grid shows a large lastdiff), and
# the last relative difference. `nothing` if the coarsest grid already fails.
function _trap_moments_mode_d_refine(lik::Likelihood, y, m::AbstractVector, S::AbstractMatrix, power::Float64,
                                     center::AbstractVector, w::AbstractVector;
                                     L::Real=10.0, Ns=(41, 81), tol::Float64=1e-9)
    prev = nothing
    lastdiff = Inf
    for N in Ns
        r = try
            _trap_moments_mode_d(lik, y, m, S, power, center, w; L=L, N=Int(N))
        catch
            nothing
        end
        r === nothing && continue    # too coarse to resolve the peak: try finer
        if prev !== nothing
            sc = 1.0 + max(abs(prev[1]), maximum(abs, prev[2]), maximum(abs, Matrix(prev[3])))
            lastdiff = max(abs(r[1] - prev[1]), maximum(abs.(r[2] .- prev[2])), maximum(abs.(Matrix(r[3]) .- Matrix(prev[3])))) / sc
            lastdiff < tol && return (r, true, lastdiff)
        end
        prev = r
    end
    return (prev, false, lastdiff)
end

# pick among candidate trap grids (each (result, converged, lastdiff, ismode)):
# among the CONVERGED ones the largest lz (positive integrand: lz ranks the
# captured mass); if none converged, prefer the mode-centered grid (built to
# resolve the tilted peak — a coarse cavity grid can ALIAS a narrow peak and
# overestimate lz), else the cavity grid. Returns the (lz, μ, Σ) triple or
# nothing.
function _pick_trap_grid(cands)
    valid = [c for c in cands if c[1] !== nothing]
    isempty(valid) && return nothing
    conv = [c for c in valid if c[2]]
    if !isempty(conv)
        best = conv[1]
        for c in conv
            c[1][1] > best[1][1] && (best = c)
        end
        return best[1]
    end
    for c in valid                       # nothing converged: prefer the mode grid
        c[4] && return c[1]
    end
    return valid[1][1]
end

# The rank-d fallback ladder, entered only when _gh_underresolved_d fires.
# Returns (lz, μ, Σ) with lz from the best available computation (log_ml
# honesty). Rungs: (b) mode-centered tensor trapezoid (refined), then a
# cavity-centered trapezoid if the mode search failed, (d) Smolyak
# base=:trap grid, (c) quadratic moments at the cavity mean.
function _adaptive_fallback_d(lik::Likelihood, y, m::AbstractVector, S::AbstractMatrix, power::Float64;
                              L::Real=10.0, smolyak_level::Int=5)
    d = length(m)
    mv = Vector{Float64}(m)
    Sm = Symmetric(Matrix{Float64}(S))
    s = sqrt.(diag(Sm))
    # refinement sizes: 21^d nodes at the fine rung — keep (41, 81) only in
    # rank 2 (1681 / 6561 nodes); rank ≥ 3 needs the coarse pair (11, 21) or
    # the fine rung explodes (21³ ≈ 9k, 21⁴ ≈ 195k — fine; 81⁴ ≈ 43M — not)
    Ns = d <= 2 ? (41, 81) : (11, 21)
    # (a)+(b): tilted mode + mode-centered refined tensor trapezoid. The
    # mode-centered box resolves a narrow tilted peak inside a wide cavity,
    # but a log-CONVEX factor (||η||^β) can make the tilted density wider than
    # the local Hessian suggests — so also compute a cavity-centered grid.
    # Selection (_pick_trap_grid): among the grids whose nested refinement
    # CONVERGED keep the one with the largest lz; if none converged, prefer
    # the mode-centered grid (a coarse cavity grid can ALIAS a narrow peak and
    # overestimate lz).
    rmode = nothing
    mode = _tilted_mode_d(lik, y, mv, S, power; L=L)
    if mode !== nothing
        ηs, w, _ = mode
        rmode = try
            _trap_moments_mode_d_refine(lik, y, mv, S, power, ηs, w; L=L, Ns=Ns)
        catch
            (nothing, false, Inf)
        end
    end
    rcav = try
        _trap_moments_mode_d_refine(lik, y, mv, S, power, mv, s; L=L, Ns=Ns)
    catch
        (nothing, false, Inf)
    end
    cands = Tuple[]
    rmode !== nothing && push!(cands, (rmode[1], rmode[2], rmode[3], true))
    rcav !== nothing && push!(cands, (rcav[1], rcav[2], rcav[3], false))
    if !isempty(cands)
        r = _pick_trap_grid(cands)
        r !== nothing && return r
    end
    # (d): Smolyak sparse grid with trapezoid base rules (any rank ≥ 2)
    if d >= 2
        qs = smolyak_rule(max(smolyak_level, d), d; base=:trap, L=L)
        t = _tilted_quad_diag(Val(d), lik, y, mv, S, qs, false, power)
        if isfinite(t.lz) && all(isfinite, t.μ) && isposdef(Symmetric(Matrix{Float64}(t.Σ)))
            return (t.lz, Vector{Float64}(t.μ), Symmetric(Matrix{Float64}(t.Σ)))
        end
    end
    # (c): last resort — rank-d quadratic moments at the cavity mean
    tm = cavity_quadratic_moments(lik, y, mv, S; power=power)
    (tm.lz, Vector{Float64}(tm.μ), Symmetric(Matrix{Float64}(tm.Σ)))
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
log-tilted density `g(η) = α·log_dens(lik, η, y) − ½(η−m)'S⁻¹(η−m)` **at the
cavity mean** `m` (not at its mode). Rank-1 cavity `N(m, s2)`: returns the
same `(z, lz, μ, Σ)` tuple shape as [`tilted_moments`](@ref), with precision
`Q = −g''(m) = 1/s2 − α·d²log_dens(lik, m, y)` (clamped positive),
`μ = m + g'(m)/Q`, `Σ = 1/Q`, and `lz = g(m) + ½ g'(m)²/Q − ½ log(Q·s2)` (the
Gaussian integral of the Taylor polynomial). Rank-d cavity `N(m, S)`:
`Q = −g''(m) = S⁻¹ − α·∇²log_dens(lik, m, y)` (eigenvalue-clamped to the PD
cone), `μ = m + Q⁻¹g'(m)`, `Σ = Q⁻¹`,
`lz = α·log_dens(lik, m, y) + ½ g'(m)'Q⁻¹g'(m) − ½(logdet Q + logdet S)`.
Since the cavity Hessian cancels in the inclusion–deletion, the site natural
parameters reduce to the quasi-Newton update
`Qi = −α·∇²log_dens(lik, m, y)` and
`ri = α·∇log_dens(lik, m, y) − α·(∇²log_dens(lik, m, y)) m` — only the
gradient and Hessian of the site log-likelihood at the cavity mean.
`power=α` gives the expansion of `f^α` (fractional EP). Exact on Gaussian
targets (`GLik`, `GaussLik`: err ~1e-15, any rank). Selected inside the EP
loop with `ep(...; moments=:quadratic)` / `fit!(...; moments=:quadratic)`,
and used as the O(1) last-resort rung of the rank-d robust=:adaptive ladder.
"""
function cavity_quadratic_moments(lik::Likelihood, y, m::Real, s2::Real; power::Float64=1.0)::NamedTuple{(:z, :lz, :μ, :Σ), Tuple{Float64, Float64, Vector{Float64}, Matrix{Float64}}}
    lz, μ, σ2 = _quadratic_moments_scalar(lik, y, m, s2, power)
    (z=exp(lz), lz=lz, μ=[μ], Σ=reshape([σ2], 1, 1))
end

# rank-d (any d, dense d×d algebra) quadratic moments: with the log tilted
# density g(η) = α·log_dens(lik, η, y) − ½(η−m)'S⁻¹(η−m), Taylor-expand at the
# cavity mean m: precision Q = −g''(m) = S⁻¹ − α·∇²log_dens(lik, m, y)
# (eigenvalue-clamped to the PD cone), μ = m + Q⁻¹g'(m) with g'(m) =
# α·∇log_dens(lik, m, y), Σ = Q⁻¹, and lz = α·log_dens(lik, m, y) +
# ½ g'(m)'Q⁻¹g'(m) − ½(logdet Q + logdet S) (the Gaussian integral of the
# Taylor polynomial; rank-1 special case reduces to the scalar formula).
# Used as the O(1) last-resort rung of the rank-d adaptive ladder and selected
# in the EP loop with `ep(...; moments=:quadratic)`.
function cavity_quadratic_moments(lik::Likelihood, y, m::AbstractVector, S::AbstractMatrix; power::Float64=1.0)
    length(m) == 1 && return cavity_quadratic_moments(lik, y, m[1], S[1, 1]; power=power)
    Sm = Symmetric(Matrix{Float64}(S))
    mv = Vector{Float64}(m)
    try
        ℓ1 = ForwardDiff.gradient(ξ -> log_dens(lik, ξ, y), mv)
        ℓ2 = ForwardDiff.hessian(ξ -> log_dens(lik, ξ, y), mv)
        g1 = power .* Vector{Float64}(ℓ1)                      # g'(m) (cavity gradient vanishes at m)
        Q = Symmetric(inv(Sm) .- power .* Matrix{Float64}(ℓ2))  # −g''(m)
        F = eigen(Q)
        vc = clamp.(F.values, 1e-12, Inf)                      # PSD-clamp to the PD cone
        Qc = Symmetric(F.vectors * Diagonal(vc) * F.vectors')
        Qinv = Symmetric(F.vectors * Diagonal(1 ./ vc) * F.vectors')
        μ = mv .+ Qinv * g1
        gv = power*log_dens(lik, mv, y)                        # g(m) without the cavity normaliser
        lz = isfinite(gv) ? gv + 0.5*dot(g1, Qinv*g1) - 0.5*(logdet(Qc) + logdet(Sm)) : -Inf
        (z=exp(lz), lz=lz, μ=Vector{Float64}(μ), Σ=Qinv)
    catch
        # non-differentiable log_dens (hard constraints): no quadratic
        # information — cavity moments (the site update becomes a no-op)
        (z=0.0, lz=-Inf, μ=copy(mv), Σ=Sm)
    end
end
