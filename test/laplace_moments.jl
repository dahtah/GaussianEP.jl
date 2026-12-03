# Analytic tilted moments for the Laplace likelihood LaplaceLik(λ)
# (status.md TODO "Laplace sites (sparse_lm): implement analytic moments").
#
# f(η) = (λ/2)·exp(-λ|η - c|), c = y (real observation) or 0 (y = nothing, the
# sparse_lm prior factor). The tilted density against a cavity N(m, s²) is split
# at the kink η = c into two truncated exponentially-tilted Gaussians; Z, mean
# and variance have closed forms via erf/erfc, evaluated in log-space with
# erfcx-based Mills ratios (cancellation-safe, cf. NonEdgeLik in src/lgm.jl).
# f^α is again Laplace-shaped, so the rule holds for ANY power α > 0
# (fractional EP). Validated here against a machine-precision split-quadgk
# reference and fine trapezoid rules over a grid of (m, s², y, λ), plus an
# end-to-end sparse_lm run (analytic EP vs quadrature-only EP).
using Random, QuadGK, StaticArrays
import GaussianEP: _tm1_analytic, _has_analytic_rule, _laplace_c,
                   _tilted_moments_scalar_diag, _tm1_scalar_d

# machine-precision reference: quadgk of [1, η, η²]·exp(α·log_dens)·N(η; m, s²),
# SPLIT at the kink c (and at m) so every segment is smooth
function _laplace_qref(lik, y, m, s2, power)
    c = _laplace_c(y)
    gfun(η) = power*GaussianEP.log_dens(lik, η, y) - 0.5*((η-m)^2/s2 + log(2π*s2))
    gm = max(gfun(m), gfun(c))
    vf(η) = (ee = exp(gfun(η) - gm); SVector(ee, ee*η, ee*η*η))
    v1, _ = quadgk(vf, -Inf, c, m, Inf; rtol=1e-13, atol=1e-300)
    I0, I1, I2 = v1
    (lz=gm + log(I0), μ=I1/I0, σ2=I2/I0 - (I1/I0)^2)
end

# scaled relative error of a (lz, μ, σ2) triple vs a reference NamedTuple
_relerr3(a, r) = max(abs(a[1]-r.lz)/max(1, abs(r.lz)),
                     abs(a[2]-r.μ)/max(1, abs(r.μ)),
                     abs(a[3]-r.σ2)/max(1, abs(r.σ2)))

_grid_laplace() = [(m, s2, y, λ) for m in (-3.0, -0.7, 0.0, 0.2, 2.0, 5.0),
                                   s2 in (0.05, 0.3, 1.5, 10.0, 100.0),
                                   y in (nothing, 0.0, -1.5, 2.0),
                                   λ in (0.3, 1.0, 3.0, 8.0)]

function _grid_errors()
    maxe_exact = 0.0; maxe_mod = 0.0; maxe_at = 0.0; maxe_t4001 = 0.0; maxe_t100k = 0.0
    for (m, s2, y, λ) in _grid_laplace()
        lik = LaplaceLik(λ)
        a = _tm1_analytic(lik, y, m, s2, 1.0)
        r = _laplace_qref(lik, y, m, s2, 1.0)
        maxe_exact = max(maxe_exact, _relerr3(a, r))
        (λ*sqrt(s2) <= 3) && (maxe_mod = max(maxe_mod, _relerr3(a, r)))
        # raw quadrature (bypasses the analytic rule) with fine trapezoid rules
        t1 = _tm1_scalar_d(lik, y, m, s2, trap_rule(10.0, 4001), false, 1.0)
        t2 = _tm1_scalar_d(lik, y, m, s2, trap_rule(10.0, 100001), false, 1.0)
        maxe_at    = max(maxe_at,    _relerr3(a, (lz=t1[1], μ=t1[2], σ2=t1[3])))
        maxe_t4001 = max(maxe_t4001, _relerr3((t1[1], t1[2], t1[3]), r))
        maxe_t100k = max(maxe_t100k, _relerr3((t2[1], t2[2], t2[3]), r))
    end
    (exact=maxe_exact, moderate=maxe_mod, analytic_vs_trap4001=maxe_at,
     trap4001_vs_exact=maxe_t4001, trap100001_vs_exact=maxe_t100k)
end

@testset "LaplaceLik analytic rule: API, log_dens, gating" begin
    l = LaplaceLik(2.0)
    # analytic for any power > 0 (fractional EP included), not for power ≤ 0
    @test _has_analytic_rule(l, 1.0) && _has_analytic_rule(l, 0.5) && !_has_analytic_rule(l, 0.0)
    @test _tm1_analytic(l, 0.0, 0.0, 1.0, 0.0) === nothing   # power ≤ 0 → quadrature
    # log_dens: fully normalized Laplace density, centered at y (real) or 0
    @test GaussianEP.log_dens(l, 0.5, nothing) == log(1.0) - 2*abs(0.5)
    @test GaussianEP.log_dens(l, 0.5, 1.3) == log(1.0) - 2*abs(0.5 - 1.3)
    @test quadgk(η -> exp(GaussianEP.log_dens(l, η, 0.7)), -Inf, 0.7, Inf; rtol=1e-12)[1] ≈ 1 atol=1e-12
    @test quadgk(η -> exp(GaussianEP.log_dens(l, η, nothing)), -Inf, 0.0, Inf; rtol=1e-12)[1] ≈ 1 atol=1e-12
    # vector tilted_moments dispatches to the scalar rule; qr and stein bypassed
    ta = _tm1_analytic(l, -0.5, 0.3, 1.2, 1.0)
    for qr in (QuadRule(5), QuadRule(40), trap_rule(8.0, 101))
        t = tilted_moments(l, -0.5, [0.3], [1.2;;], qr)
        @test t.lz == ta[1] && t.μ == [ta[2]] && t.Σ[1, 1] == ta[3]
        ts = tilted_moments(l, -0.5, [0.3], [1.2;;], qr; stein=true)
        @test ts.lz == ta[1] && ts.μ == [ta[2]] && ts.Σ[1, 1] == ta[3]
    end
    # sparse_lm builds rank-1 Laplace sites only; rank > 1 throws a clean error
    # (log_dens(::LaplaceLik, ::AbstractVector) is not defined — no rank-d rule)
    @test_throws ArgumentError tilted_moments(l, 0.0, [0.1, 0.2], [0.5 0.1; 0.1 0.6], QuadRule(10))
    # analytic rule ⇒ NaN diagnostics: the robust machinery skips Laplace sites
    t = _tilted_moments_scalar_diag(l, 0.0, 0.0, 1000.0, QuadRule(20), false, 1.0)
    @test isnan(t[4])
    @test (t[1], t[2], t[3]) == _tm1_analytic(l, 0.0, 0.0, 1000.0, 1.0)
end

@testset "LaplaceLik analytic moments vs exact reference over a (m, s2, y, λ) grid" begin
    e = _grid_errors()
    # vs the machine-precision split-quadgk reference: accurate to the Float64
    # conditioning of the variance at extreme corners (λ²s2 = 6400: σ2 ≈ 0.03
    # against u2 ≈ 6.4e5 — confirmed identical-formula in BigFloat, see report)
    @test e.exact < 1e-9            # measured 4.8e-10
    @test e.moderate < 1e-11        # measured ~1e-13 for λ√s2 ≤ 3
    # the trapezoid rules converge to the analytic value only at their O(h²)
    # kink rate — trap(10,4001) is itself off from the exact reference by
    # e.trap4001_vs_exact, and the analytic-vs-trap disagreement e.analytic_vs_trap4001
    # is of the same size (the trap's error, not the rule's):
    @test e.trap4001_vs_exact < 5e-3        # measured 4.1e-3
    @test e.analytic_vs_trap4001 < 5e-3     # measured 4.1e-3
    @test e.analytic_vs_trap4001 <= e.trap4001_vs_exact * 1.5 + 1e-12
    @test e.trap100001_vs_exact < e.trap4001_vs_exact / 50   # O(h²), measured 6.6e-6
end

@testset "LaplaceLik analytic moments, fractional powers (f^α is Laplace-shaped)" begin
    maxe = 0.0
    for (m, s2, y, λ, α) in ((0.2, 1.5, 0.0, 3.0, 0.5), (-1.0, 0.4, -0.5, 2.0, 0.25),
                             (2.0, 10.0, 1.0, 1.0, 2.0), (0.0, 100.0, nothing, 5.0, 0.5),
                             (-3.0, 0.05, 2.0, 8.0, 0.75), (0.5, 2.0, -1.0, 0.3, 1.5),
                             (4.0, 0.3, 0.0, 6.0, 0.5))
        lik = LaplaceLik(λ)
        a = _tm1_analytic(lik, y, m, s2, α)
        r = _laplace_qref(lik, y, m, s2, α)
        maxe = max(maxe, _relerr3(a, r))
    end
    @test maxe < 1e-10      # measured 6.2e-12
end

# quadrature-only twin of a LaplaceLik model: identical log_dens, but no
# analytic rule → tilted moments go through the quadrature rule (used to
# cross-check the analytic EP run end-to-end)
struct QuadLaplace <: GaussianEP.Likelihood
    λ::Float64
end
GaussianEP.log_dens(q::QuadLaplace, η, y) = GaussianEP.log_dens(LaplaceLik(q.λ), η, y)

# exact posterior of the sparse linear model by brute-force tensor grid
function _exact_laplace_lm(X, y, λ, σ2; L=12.0, N=201)
    p = size(X, 1)
    grids = ntuple(_ -> collect(range(-L, L; length=N)), p)
    vol = (grids[1][2] - grids[1][1])^p
    npts = N^p
    A = zeros(p, npts)
    for (k, I) in enumerate(CartesianIndices(ntuple(_ -> 1:N, p)))
        A[:, k] .= ntuple(j -> grids[j][I[j]], p)
    end
    r = y .- X' * A
    ll = -vec(sum(abs2, r; dims=1)) ./ (2σ2)
    lp = vec(-λ * sum(abs, A; dims=1) .+ p * log(λ/2))
    lse(v) = (mx = maximum(v); mx + log(sum(exp.(v .- mx))))
    lZ1 = lse(ll .+ lp) + log(vol)
    lZ0 = lse(ll) + log(vol)
    w = exp.(ll .+ lp .- lse(ll .+ lp))
    μ = vec(A * w)
    Σ = zeros(p, p)
    for k in 1:npts
        δ = A[:, k] .- μ
        Σ .+= w[k] * (δ * δ')
    end
    (μ=μ, Σ=Σ, log_ml=lZ1 - lZ0)
end

@testset "sparse_lm end-to-end: analytic EP vs quadrature-only EP" begin
    Random.seed!(123)
    p, n = 3, 8
    X = randn(p, n)
    y = X' * [0.5, -1.0, 0.0] + sqrt(0.7) * randn(n)
    λ, σ2 = 2.0, 0.7
    M = sparse_lm(X, y, λ, σ2)
    @test all(s -> s.lik isa LaplaceLik && size(s.A, 1) == 1, M.sites)   # rank-1 sites only
    Ga = ep(M; qr=QuadRule(20), maxcycles=300, tol=1e-12, robust=:off)
    @test Ga.status === :converged
    # quadrature-only twin model (same Q0/r0/sites, QuadLaplace likelihood)
    Mq = EPModel(M.Q0, GaussianEP.AbstractSite[Site(s.A, s.y, QuadLaplace(s.lik.λ), s.offset)
                                               for s in M.sites]; r0=M.r0)
    Gq      = ep(Mq; qr=trap_rule(10.0, 100001), robust=:off, maxcycles=300, tol=1e-12)
    Gq4001  = ep(Mq; qr=trap_rule(10.0, 4001),   robust=:off, maxcycles=300, tol=1e-12)
    Ggh     = ep(Mq; qr=QuadRule(60),            robust=:off, maxcycles=300, tol=1e-12)
    @test Gq.status === :converged
    # analytic vs fine-trap quadrature: ~1e-8 (the trap's own O(h²) kink error
    # limits the comparison, not the analytic rule; at 40001 nodes the log_ml
    # difference is 1.1e-8, at 100001 nodes ~2e-9)
    @test abs(log_ml(Ga) - log_ml(Gq)) < 1e-8          # measured ~2e-9
    @test maximum(abs.(mean(Ga) - mean(Gq))) < 1e-8    # measured ~1e-10
    @test maximum(abs.(cov(Ga) - cov(Gq))) < 1e-7      # measured ~3e-10
    @test abs(log_ml(Ga) - log_ml(Gq4001)) < 1e-5      # measured 7.4e-7
    # GH(60) under-resolves the kink (log_ml off by ~1e-2); the analytic rule
    # is exact — the disagreement is entirely on the quadrature side
    @test abs(log_ml(Ga) - log_ml(Ggh)) > 100*abs(log_ml(Ga) - log_ml(Gq))
    # robust modes never fire on analytic-rule sites: bit-identical to :off
    Gr = ep(M; qr=QuadRule(20), robust=:adaptive, maxcycles=300, tol=1e-12)
    Gt = ep(M; qr=QuadRule(20), robust=true,     maxcycles=300, tol=1e-12)
    @test log_ml(Gr) == log_ml(Ga) && log_ml(Gt) == log_ml(Ga)
    @test mean(Gr) == mean(Ga) && mean(Gt) == mean(Ga)
    # fractional EP (power=0.5): analytic rule matches quadrature at the same power
    Gaf = ep(M;  qr=QuadRule(20),         power=0.5, maxcycles=300, tol=1e-12)
    Gqf = ep(Mq; qr=trap_rule(10.0, 100001), power=0.5, robust=:off, maxcycles=300, tol=1e-12)
    @test Gaf.status === :converged && Gqf.status === :converged
    @test abs(log_ml(Gaf) - log_ml(Gqf)) < 1e-7        # measured 1.9e-8
    @test maximum(abs.(mean(Gaf) - mean(Gqf))) < 1e-8  # measured 6.0e-10
    # sanity vs the exact brute-force posterior (EP approximation error ~1e-2
    # for the Laplace prior — same order for analytic and quadrature EP)
    ex = _exact_laplace_lm(X, y, λ, σ2)
    @test maximum(abs.(mean(Ga) - ex.μ)) < 2e-2
    @test maximum(abs.(cov(Ga) - ex.Σ)) < 2e-2
    @test abs(log_ml(Ga) - ex.log_ml) < 5e-2
end
