# QuantileLik: asymmetric-Laplace ("tilted-Laplace") likelihood for quantile
# regression. log_dens(l, η, y) = log(α(1-α)) - log(σ) - ρ_α(y-η)/σ with check
# loss ρ_α(u) = u*(α - (u<0)): a normalized density in y whose α-quantile (and
# mode) is η — the α-quantile property is tested directly below. As a factor
# in η it is piecewise exponential with a kink at η = y (left slope α/σ, right
# slope (1-α)/σ), so the tilted moments against a cavity N(m, s²) split at the
# kink into two exponent-shifted truncated Gaussians — closed forms via the
# shared _tm1_piecewise_exp core (moments.jl), the QuantileLik instance of the
# LaplaceLik construction, in log space with erfcx Mills ratios. Validated
# here against a machine-precision split-quadgk reference over a grid of
# (m, s², y, α, σ) incl. fractional powers, against LaplaceLik at α = 1/2,
# against the log_ml gradient API (logml_grad_site vs warm-started finite
# differences), and end-to-end vs the exact brute-force posterior of a small
# linear quantile regression.
using GaussianEP, Random, QuadGK, StaticArrays, ForwardDiff, Statistics
import GaussianEP: _tm1_analytic, _has_analytic_rule, _tilted_moments_scalar_diag,
                   _tm1_scalar_d

# machine-precision reference: quadgk of [1, η, η²]·exp(power·log_dens)·N(η; m, s²),
# SPLIT at the kink y (and at m) so every segment is smooth
function _quantile_qref(lik, y, m, s2, power)
    gfun(η) = power*GaussianEP.log_dens(lik, η, y) - 0.5*((η-m)^2/s2 + log(2π*s2))
    gm = max(gfun(m), gfun(y))
    vf(η) = (ee = exp(gfun(η) - gm); SVector(ee, ee*η, ee*η*η))
    v1, _ = quadgk(vf, -Inf, y, m, Inf; rtol=1e-13, atol=1e-300)
    I0, I1, I2 = v1
    (lz=gm + log(I0), μ=I1/I0, σ2=I2/I0 - (I1/I0)^2)
end

_qrelerr3(a, r) = max(abs(a[1]-r.lz)/max(1, abs(r.lz)),
                     abs(a[2]-r.μ)/max(1, abs(r.μ)),
                     abs(a[3]-r.σ2)/max(1, abs(r.σ2)))

_grid_quantile() = [(m, s2, y, α, σ) for m in (-3.0, -0.7, 0.0, 0.2, 2.0, 5.0),
                                      s2 in (0.05, 0.3, 1.5, 10.0, 100.0),
                                      y in (-2.0, 0.0, 1.5),
                                      α in (0.05, 0.25, 0.5, 0.75, 0.95),
                                      σ in (0.3, 1.0, 4.0)]

@testset "QuantileLik: API, log_dens, quantile property, gating" begin
    l = QuantileLik(0.3, 2.0)
    @test lik_hyperpar_names(QuantileLik) == (:α, :σ)
    @test l.α == 0.3 && l.σ == 2.0
    @test QuantileLik(0.25).σ == 1.0                    # σ defaults to 1
    @test_throws ArgumentError QuantileLik(0.0)         # α ∈ (0,1) enforced
    @test_throws ArgumentError QuantileLik(1.0)
    @test_throws ArgumentError QuantileLik(1.2)
    @test_throws ArgumentError QuantileLik(0.5, -1.0)   # σ > 0 enforced
    # in-place hyperparameter moves (validation mirrors the constructor)
    @test set_lik_hyperpar!(l, :σ, 0.5).σ == 0.5
    @test set_lik_hyperpar!(l; α=0.7).α == 0.7
    @test set_lik_hyperpar!(l, [:α, :σ], (0.4, 2.0)) === l
    @test l.α == 0.4 && l.σ == 2.0
    @test_throws ArgumentError set_lik_hyperpar!(l, :σ, 0.0)
    @test_throws ArgumentError set_lik_hyperpar!(l, :α, 0.0)
    @test_throws ArgumentError set_lik_hyperpar!(l, :bogus, 1.0)
    # log_dens: the two check-loss branches
    l2 = QuantileLik(0.25, 1.5); η = 0.4
    @test GaussianEP.log_dens(l2, η, 2.0) == log(0.25*0.75) - log(1.5) - 0.25*(2.0-η)/1.5
    @test GaussianEP.log_dens(l2, η, -1.0) == log(0.25*0.75) - log(1.5) - 0.75*(η-(-1.0))/1.5
    # normalized density in y, and THE quantile property: P(y ≤ η | η) = α
    @test quadgk(yy -> exp(GaussianEP.log_dens(l2, η, yy)), -Inf, η, Inf; rtol=1e-12)[1] ≈ 1 atol=1e-12
    @test quadgk(yy -> exp(GaussianEP.log_dens(l2, η, yy)), -Inf, η; rtol=1e-12)[1] ≈ 0.25 atol=1e-12
    # analytic for any power > 0 (fractional EP included), not for power ≤ 0
    @test _has_analytic_rule(l2, 1.0) && _has_analytic_rule(l2, 0.5) && !_has_analytic_rule(l2, 0.0)
    @test _tm1_analytic(l2, 0.0, 0.0, 1.0, 0.0) === nothing
    # vector tilted_moments dispatches to the scalar rule; qr and stein bypassed
    ta = _tm1_analytic(l2, -0.5, 0.3, 1.2, 1.0)
    for qr in (QuadRule(5), QuadRule(40), trap_rule(8.0, 101))
        t = tilted_moments(l2, -0.5, [0.3], [1.2;;], qr)
        @test t.lz == ta[1] && t.μ == [ta[2]] && t.Σ[1, 1] == ta[3]
        ts = tilted_moments(l2, -0.5, [0.3], [1.2;;], qr; stein=true)
        @test ts.lz == ta[1] && ts.μ == [ta[2]] && ts.Σ[1, 1] == ta[3]
    end
    # rank > 1 throws a clean error (no vector log_dens)
    @test_throws ArgumentError tilted_moments(l2, 0.0, [0.1, 0.2], [0.5 0.1; 0.1 0.6], QuadRule(10))
    # analytic rule ⇒ NaN diagnostics: the robust machinery skips QuantileLik sites
    t = _tilted_moments_scalar_diag(l2, 0.0, 0.0, 1000.0, QuadRule(20), false, 1.0)
    @test isnan(t[4])
    @test (t[1], t[2], t[3]) == _tm1_analytic(l2, 0.0, 0.0, 1000.0, 1.0)
end

@testset "QuantileLik: α = 1/2 reduces to LaplaceLik(1/(2σ))" begin
    maxe = 0.0
    for (m, s2, y, σ) in ((0.2, 1.5, 0.0, 0.7), (-1.0, 0.4, -0.5, 2.0), (2.0, 10.0, 1.0, 0.3),
                          (0.0, 100.0, 2.0, 5.0), (-3.0, 0.05, 2.0, 1.0), (4.0, 0.3, 0.0, 4.0))
        for power in (1.0, 0.5)
            a1 = _tm1_analytic(QuantileLik(0.5, σ), y, m, s2, power)
            a2 = _tm1_analytic(LaplaceLik(1/(2σ)), y, m, s2, power)
            maxe = max(maxe, maximum(abs.(a1 .- a2)))
        end
    end
    @test maxe < 1e-12
end

@testset "QuantileLik analytic moments vs exact reference over a (m, s2, y, α, σ) grid" begin
    maxe = 0.0; maxe_trap = 0.0
    for (m, s2, y, α, σ) in _grid_quantile()
        lik = QuantileLik(α, σ)
        a = _tm1_analytic(lik, y, m, s2, 1.0)
        r = _quantile_qref(lik, y, m, s2, 1.0)
        maxe = max(maxe, _qrelerr3(a, r))
        # raw quadrature (bypasses the analytic rule) with a fine trapezoid:
        # whenever the trap rule is NOT already at reference precision, the
        # analytic rule is at least as accurate (the trap's O(h²) kink error
        # dominates); per-point comparison is meaningless below ~1e-9 where
        # the quadgk reference's own conditioning is the limiting factor
        t1 = _tm1_scalar_d(lik, y, m, s2, trap_rule(10.0, 4001), false, 1.0)
        et = _qrelerr3((t1[1], t1[2], t1[3]), r)
        maxe_trap = max(maxe_trap, et)
        if et > 1e-9
            @test _qrelerr3(a, r) <= et * 1.5 + 1e-12
        end
    end
    @test maxe < 1e-9                      # measured 1.5e-11
    @test maxe_trap > 10 * maxe            # trap(4001) is kink-limited, the rule is not
end

@testset "QuantileLik analytic moments, fractional powers (f^p is again AL-shaped)" begin
    maxe = 0.0
    for (m, s2, y, α, σ, p) in ((0.2, 1.5, 0.0, 0.3, 2.0, 0.5), (-1.0, 0.4, -0.5, 0.75, 1.0, 0.25),
                                (2.0, 10.0, 1.0, 0.05, 4.0, 2.0), (0.0, 100.0, 1.5, 0.95, 0.3, 0.5),
                                (-3.0, 0.05, 2.0, 0.6, 1.0, 0.75), (0.5, 2.0, -1.0, 0.5, 4.0, 1.5))
        lik = QuantileLik(α, σ)
        a = _tm1_analytic(lik, y, m, s2, p)
        r = _quantile_qref(lik, y, m, s2, p)
        maxe = max(maxe, _qrelerr3(a, r))
    end
    @test maxe < 1e-10
end

@testset "QuantileLik: dlog_dens_dθ and the θ-parameterized analytic rule" begin
    l = QuantileLik(0.3, 1.7)
    # analytic ∂θ log_dens vs central FD through Float64 reconstructions
    # (the constructor validates+converts, so Duals cannot ride the fields),
    # and vs ForwardDiff through the dual-safe θ-parameterized _log_dens_θ
    # (the HyperLik machinery, src/derivs.jl)
    h = 1e-6
    for (η, y) in ((0.2, 1.1), (-0.5, 0.3), (2.0, -1.0))
        fdα = (GaussianEP.log_dens(QuantileLik(l.α+h, l.σ), η, y) -
               GaussianEP.log_dens(QuantileLik(l.α-h, l.σ), η, y)) / (2h)
        @test GaussianEP.dlog_dens_dθ(l, :α, η, y) ≈ fdα rtol=1e-6
        @test GaussianEP.dlog_dens_dθ(l, :α, η, y) ≈
              ForwardDiff.derivative(a -> GaussianEP._log_dens_θ(l, Val(:α), a, η, y), l.α) rtol=1e-12
        fdσ = (GaussianEP.log_dens(QuantileLik(l.α, l.σ+h), η, y) -
               GaussianEP.log_dens(QuantileLik(l.α, l.σ-h), η, y)) / (2h)
        @test GaussianEP.dlog_dens_dθ(l, :σ, η, y) ≈ fdσ rtol=1e-6
        @test GaussianEP.dlog_dens_dθ(l, :σ, η, y) ≈
              ForwardDiff.derivative(s -> GaussianEP._log_dens_θ(l, Val(:σ), s, η, y), l.σ) rtol=1e-12
    end
    @test_throws ArgumentError GaussianEP.dlog_dens_dθ(l, :bogus, 0.0, 0.0)
    # θ-parameterized analytic rule (HyperLik path, src/derivs.jl): the tilted
    # moments at θ must match _tm1_analytic at the same value, and their Dual
    # must match the central difference of the moments wrt θ
    y, m1, s2, power = 0.7, 0.1, 1.3, 1.0
    for (name, θ0) in ((:α, 0.3), (:σ, 1.7))
        w = GaussianEP.HyperLik(l, name, θ0)
        aθ = _tm1_analytic(w, y, m1, s2, power)
        a0 = _tm1_analytic(set_lik_hyperpar!(QuantileLik(0.3, 1.7), name, θ0), y, m1, s2, power)
        @test aθ[1] == a0[1] && aθ[2] == a0[2] && aθ[3] == a0[3]
        h = 1e-6 * θ0
        ap = _tm1_analytic(set_lik_hyperpar!(QuantileLik(0.3, 1.7), name, θ0 + h), y, m1, s2, power)
        am = _tm1_analytic(set_lik_hyperpar!(QuantileLik(0.3, 1.7), name, θ0 - h), y, m1, s2, power)
        # _tm1_analytic returns a (lz, μ, σ2) tuple of Duals under HyperLik —
        # differentiate one component at a time (the tuple itself is not Real)
        d = ntuple(k -> ForwardDiff.derivative(θ -> _tm1_analytic(GaussianEP.HyperLik(l, name, θ), y, m1, s2, power)[k], θ0), 3)
        @test d[1] ≈ (ap[1] - am[1])/(2h) rtol=1e-5 atol=1e-8
        @test d[2] ≈ (ap[2] - am[2])/(2h) rtol=1e-5 atol=1e-8
        @test d[3] ≈ (ap[3] - am[3])/(2h) rtol=1e-4 atol=1e-8
    end
end

@testset "QuantileLik: log_ml site gradient vs warm-started finite differences" begin
    # central FD of log_ml with warm-started refits at σ0±h (model map M(θ))
    function fd_refit(M, G, θ0, h; kw...)
        Gp = warm_start(M(θ0 + h), G); fit!(Gp; kw...)
        Gm = warm_start(M(θ0 - h), G); fit!(Gm; kw...)
        return (log_ml(Gp) - log_ml(Gm)) / (2h)
    end
    Random.seed!(3)
    p, n = 3, 30
    X = randn(p, n)
    yv = X' * [0.8, -0.4, 0.2] .+ randn(n) .- 0.7   # left-skewed residuals
    α0, σ0, τ0 = 0.3, 0.8, 0.5
    M(σ) = glm_model(X, yv, QuantileLik(α0, σ), τ0)
    kw = (tol=1e-12, maxcycles=1000, verbose=false, crit=:strict, qr=QuadRule(60))
    G = ep(M(σ0); kw...)
    @test converged(G)
    # kinked factor: logml_grad_site's DEFAULT rule is a trapezoid for kinked
    # likelihoods (_is_kinked dispatch) — Gauss–Hermite under-resolves the
    # kink (relerr ~2e-3 with QuadRule(60); the tilted MOMENTS themselves are
    # analytic and exact). Default qr ≡ explicit trap_rule:
    an = sum(logml_grad_site(G, i, :σ) for i in 1:GaussianEP.nsites(G))
    @test an == sum(logml_grad_site(G, i, :σ; qr=trap_rule(8.0, 801)) for i in 1:GaussianEP.nsites(G))
    fd = fd_refit(M, G, σ0, 1e-5; kw...)
    @test abs(an - fd) / max(abs(fd), 1e-6) < 1e-5
    @test logml_grad(G; site=[(i, :σ) for i in 1:GaussianEP.nsites(G)]) == an
    # same for α (all sites share the quantile level)
    Mα(α) = glm_model(X, yv, QuantileLik(α, σ0), τ0)
    fdα = fd_refit(Mα, G, α0, 1e-6; kw...)
    anα = sum(logml_grad_site(G, i, :α) for i in 1:GaussianEP.nsites(G))
    @test abs(anα - fdα) / max(abs(fdα), 1e-4) < 1e-4
end

# exact posterior of a small linear quantile regression by brute-force tensor grid
function _exact_quantile_lm(X, y, α, σ, τ; L=10.0, N=241)
    p = size(X, 1)
    n = size(X, 2)
    grids = ntuple(_ -> collect(range(-L, L; length=N)), p)
    vol = (grids[1][2] - grids[1][1])^p
    npts = N^p
    A = zeros(p, npts)
    for (k, I) in enumerate(CartesianIndices(ntuple(_ -> 1:N, p)))
        A[:, k] .= ntuple(j -> grids[j][I[j]], p)
    end
    U = y .- X' * A    # n × npts residuals: U[i,k] = y_i - x_i'β_k
    ρ(u) = u * (α - (u .< 0))
    ll = vec(-sum(ρ.(U); dims=1) ./ σ) .+ n * log(α*(1-α)/σ)
    lp = vec(-τ * sum(abs2, A; dims=1) / 2)
    lse(v) = (mx = maximum(v); mx + log(sum(exp.(v .- mx))))
    lZ1 = lse(ll .+ lp) + log(vol)
    lZ0 = lse(lp) + log(vol)
    w = exp.(ll .+ lp .- lse(ll .+ lp))
    μ = vec(A * w)
    Σ = zeros(p, p)
    for k in 1:npts
        δ = A[:, k] .- μ
        Σ .+= w[k] * (δ * δ')
    end
    (μ=μ, Σ=Σ, log_ml=lZ1 - lZ0)
end

@testset "QuantileLik end-to-end: linear quantile regression vs exact posterior" begin
    Random.seed!(42)
    p, n = 2, 8
    X = randn(p, n)
    yv = X' * [1.0, -0.5] .+ (randn(n) .* exp.(0.5 .* randn(n)))  # heteroscedastic
    α, σ, τ = 0.25, 1.0, 0.1
    M = glm_model(X, yv, QuantileLik(α, σ), τ)
    Ga = ep(M; qr=QuadRule(20), maxcycles=500, tol=1e-12, robust=:off)
    @test Ga.status === :converged
    # quadrature-only twin (no analytic rule → tilted moments by trapezoid)
    struct QuadQuantile <: GaussianEP.Likelihood
        α::Float64
        σ::Float64
    end
    GaussianEP.log_dens(q::QuadQuantile, η, y) = GaussianEP.log_dens(QuantileLik(q.α, q.σ), η, y)
    Mq = EPModel(M.Q0, GaussianEP.AbstractSite[Site(s.A, s.y, QuadQuantile(α, σ), s.offset)
                                                for s in M.sites]; r0=M.r0)
    Gq = ep(Mq; qr=trap_rule(10.0, 100001), robust=:off, maxcycles=500, tol=1e-12)
    @test Gq.status === :converged
    # analytic EP vs fine-trap EP: the trap's O(h²) kink error limits the match
    @test abs(log_ml(Ga) - log_ml(Gq)) < 1e-5          # measured ~1e-7
    @test maximum(abs.(mean(Ga) - mean(Gq))) < 1e-7
    # sanity vs the exact brute-force posterior (EP approximation error)
    ex = _exact_quantile_lm(X, yv, α, σ, τ)
    @test maximum(abs.(mean(Ga) - ex.μ)) < 5e-2
    @test maximum(abs.(cov(Ga) - ex.Σ)) < 5e-2
    @test abs(log_ml(Ga) - ex.log_ml) < 5e-2
    # robust modes never fire on analytic-rule sites: bit-identical to :off
    Gr = ep(M; qr=QuadRule(20), robust=:adaptive, maxcycles=500, tol=1e-12)
    Gt = ep(M; qr=QuadRule(20), robust=true, maxcycles=500, tol=1e-12)
    @test log_ml(Gr) == log_ml(Ga) && log_ml(Gt) == log_ml(Ga)
    # fractional EP (power=0.5): analytic rule matches quadrature at the same power
    Gaf = ep(M;  qr=QuadRule(20), power=0.5, maxcycles=500, tol=1e-12)
    Gqf = ep(Mq; qr=trap_rule(10.0, 100001), power=0.5, robust=:off, maxcycles=500, tol=1e-12)
    @test Gaf.status === :converged && Gqf.status === :converged
    @test abs(log_ml(Gaf) - log_ml(Gqf)) < 1e-6
    @test maximum(abs.(mean(Gaf) - mean(Gqf))) < 1e-7
end
