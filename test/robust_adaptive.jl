# robust=:adaptive — cheap adaptive fallback ladder for under-resolved GH
# cavities (one-pass detector + quadgk / mode-grid / quadratic rungs), replacing
# the fixed 3201-node trapezoid retry as the default robust mode of ep_grid.
# Tests: (i) the detector fires exactly on the known degenerate cavities and
# not near fixed points; (ii) ladder moments match fine-trap references;
# (iii) the likelihood-dominated weak-prior Poisson case; (iv) ep(...;
# robust=:adaptive) converges with sane log_ml where plain GH fails;
# (v) back-compat robust::Bool.
using GaussianEP, LinearAlgebra, SparseArrays, Statistics, Test, Random
using Distributions: Poisson
import GaussianEP: _tilted_moments_scalar_diag, _gh_underresolved, _adaptive_fallback_1d

# fine reference for the ladder tests (much finer than the default Nmax)
_ref1d(lik, y, m, s2) = GaussianEP.adaptive_trap_moments_1d(lik, y, m, s2; L=14.0, N0=401, Nmax=102401, tol=1e-12)
_errmom(a, ref) = max(abs(a[1] - ref.lz), abs(a[2] - ref.μ[1]), abs(a[3] - ref.Σ[1,1]))

@testset "robust=:adaptive detector fires on degenerate cavities only" begin
    qr = QuadRule(20)
    # (i-a) the known degenerate cases: wide cavity, GH nodes miss the Poisson
    # likelihood peak (pois_stability.md §2.1: s2=622, y=25, nodes spaced ~17)
    for (m, s2, y) in ((0.0, 600.0, 25.0), (-8.65, 622.0, 25.0), (5.0, 5000.0, 100.0),
                       (0.0, 5000.0, 0.0), (0.0, 100.0, 25.0), (-8.0, 100.0, 0.0))
        t = _tilted_moments_scalar_diag(PoisLik(), y, m, s2, qr, false, 1.0)
        @test _gh_underresolved(t[4], t[5], t[6], t[7], 20)
    end
    # Laplace kink in a wide cavity — via ConfineLik(2|η|), whose log_dens is
    # bit-identical to LaplaceLik(2.0) (log(2/2)=0) but has NO analytic rule,
    # so the quadrature path + detector are exercised (LaplaceLik itself is
    # analytic now and reports NaN diagnostics — checked in laplace_moments.jl)
    t = _tilted_moments_scalar_diag(ConfineLik(η -> 2.0*abs(η)), 0.0, 0.0, 1000.0, qr, false, 1.0)
    @test _gh_underresolved(t[4], t[5], t[6], t[7], 20)
    # (i-b) near fixed points the detector does NOT fire (converged GLMs,
    # k=20 and k=40 — thresholds tuned so these stay below, eval/probe_detector3.jl)
    Random.seed!(1)
    X = randn(50, 200); yb = rand(Bool, 200)
    Xp = randn(20, 300); betap = randn(20)/sqrt(20)
    yp = Float64.(rand.(Poisson.(exp.(Xp' * betap))))
    for (M, n) in ((glm_model(X, yb, Logit(), 1.0), 200), (glm_model(Xp, yp, PoisLik(), 1.0), 300))
        for k in (20, 40)
            qrk = QuadRule(k)
            G = ep(M; qr=qrk, verbose=false)
            @test G.status === :converged
            nfire = 0
            for i in 1:n
                cv = GaussianEP.cavity(G, i, 1.0)
                t = _tilted_moments_scalar_diag(M.sites[i].lik, M.sites[i].y, cv.m[1], cv.S[1,1], qrk, false, 1.0)
                _gh_underresolved(t[4], t[5], t[6], t[7], k) && (nfire += 1)
            end
            @test nfire == 0
        end
    end
    # analytic-rule likelihoods report NaN diagnostics (never need the ladder)
    t = _tilted_moments_scalar_diag(GaussianEP.GLik(), 1.0, 0.0, 1.0, qr, false, 1.0)
    @test isnan(t[4])
end

@testset "adaptive ladder matches fine trapezoid references (1e-8)" begin
    # (ii) general under-resolved cavities: ladder vs very fine trap reference
    cases = Any[(PoisLik(), 25.0, 0.0, 600.0), (PoisLik(), 25.0, -8.65, 622.0),
                (PoisLik(), 100.0, 5.0, 5000.0), (PoisLik(), 0.0, -8.0, 100.0),
                (PoisLikA(0.5), 3.0, 0.0, 100.0), (Logit(), true, 5.0, 100.0),
                (Logit(), false, -3.0, 30.0), (PoisLik(), 5.0, 1.6, 0.04)]
    for (lik, y, m, s2) in cases
        lad = _adaptive_fallback_1d(lik, y, m, s2, 1.0)
        @test _errmom(lad, _ref1d(lik, y, m, s2)) < 1e-8
    end
    # (iii) likelihood-dominated weak-prior Poisson: the tilted density is a
    # narrow peak at η* ≈ log y (width ≈ 1/√y) inside a wide cavity; the
    # ladder must resolve it (plain GH collapses to one node there)
    lik, y, m, s2 = PoisLik(), 25.0, 0.0, 600.0
    gh = GaussianEP._tilted_moments_scalar(lik, y, m, s2, QuadRule(20), false, 1.0)
    @test gh[3] == s2            # degenerate GH: cavity moments (no information)
    lad = _adaptive_fallback_1d(lik, y, m, s2, 1.0)
    ref = _ref1d(lik, y, m, s2)
    @test _errmom(lad, ref) < 1e-8
    @test abs(lad[2] - log(y)) < 0.05       # tilted mean at the likelihood peak
    @test abs(lad[3] - 1/y) < 0.01          # tilted variance ≈ 1/y
    # fractional EP (power=α) through the same ladder
    ladα = _adaptive_fallback_1d(lik, y, m, s2, 0.5)
    # reference for f^α: fine trap rule with power=0.5
    tmα = GaussianEP._tilted_moments_1d(lik, y, m, s2, trap_rule(14.0, 20001), false, 0.5)
    @test max(abs(ladα[1]-tmα.lz), abs(ladα[2]-tmα.μ[1]), abs(ladα[3]-tmα.Σ[1,1])) < 1e-7
end

@testset "ep robust=:adaptive on weak-prior Poisson GLM" begin
    # (iv) the spurious.jl toy fixture: fresh plain-GH fits fail at small τ
    # (maxcycles or spurious log_ml > 0); robust=:adaptive must converge with
    # log_ml ≤ 0 (pmf sites ⇒ log_ml_ub = 0) at every one of those points.
    y_toy = Float64.([3, 2, 1, 5, 2, 2, 2, 1, 1, 1, 1, 5, 1, 7, 5, 5, 2, 0, 0, 3,
                      1, 1, 3, 1, 1, 1, 5, 4, 0, 1, 2, 1, 2, 1, 2, 0, 3, 4, 2, 4,
                      1, 1, 2, 5, 1, 0, 4, 1, 3, 1])
    p = 50
    sites_toy = [Site(sparse([1], [i], [1.0], 1, p), y_toy[i], PoisLik()) for i in 1:p]
    Q0of = τ -> sparse(τ * Matrix{Float64}(I, p, p))
    τs = exp.(range(-8.0, -3.7, 60))
    kw = (qr=QuadRule(40), maxcycles=200, tol=1e-9, crit=:rel, backend=:sparse, verbose=false)
    bad_plain = Int[]
    for (j, τ) in enumerate(τs)
        G = ep(EPModel(Q0of(τ), sites_toy); kw...)
        (G.status !== :converged || log_ml(G) > 0) && push!(bad_plain, j)
    end
    @test !isempty(bad_plain)                     # the plain-GH failure mode is reproduced
    for j in bad_plain
        Ga = ep(EPModel(Q0of(τs[j]), sites_toy); kw..., robust=:adaptive)
        @test Ga.status === :converged
        @test log_ml(Ga) <= 1e-6                  # m(y) ≤ 1 bound respected
    end
    # also on a dense weak-prior Poisson GLM (pois_stability.md regime)
    Random.seed!(15045)
    X = randn(5, 200); beta = randn(5)/sqrt(5)
    y = Float64.(rand.(Poisson.(exp.(X' * beta))))
    M = glm_model(X, y, PoisLik(), 0.01)
    G0 = ep(M; qr=QuadRule(20), maxcycles=20, tol=1e-5, verbose=false)
    Ga = ep(M; qr=QuadRule(20), maxcycles=20, tol=1e-5, robust=:adaptive, verbose=false)
    @test Ga.status === :converged
    @test log_ml(Ga) <= 1e-6
    @test log_ml(Ga) ≈ log_ml(G0) atol = 1e-6    # well-conditioned: identical fixed point
    # sweep modes agree under :adaptive (sequential ≡ batch ≡ parallel on a small GLM)
    Random.seed!(7)
    Xs = randn(12, 60); ys = rand(Bool, 60)
    Ms = glm_model(Xs, ys, Logit(), 0.5)
    Gs = ep(Ms; robust=:adaptive, verbose=false)
    Gb = ep(Ms; robust=:adaptive, batch=8, verbose=false)
    Gp = ep(Ms; robust=:adaptive, parallel=true, verbose=false)
    @test Gs.status === :converged && Gb.status === :converged && Gp.status === :converged
    @test log_ml(Gs) ≈ log_ml(Gb) atol = 1e-7
    @test log_ml(Gs) ≈ log_ml(Gp) atol = 1e-7
    @test mean(Gs) ≈ mean(Gp) atol = 1e-6
end

@testset "robust keyword back-compat (Bool ≡ Symbol)" begin
    Random.seed!(3)
    X = randn(10, 40); yb = rand(Bool, 40)
    M = glm_model(X, yb, Logit(), 1.0)
    kw = (qr=QuadRule(20), maxcycles=30, verbose=false)
    G_off = ep(M; kw..., robust=false)
    G_off2 = ep(M; kw..., robust=:off)
    G_trap = ep(M; kw..., robust=true)
    G_trap2 = ep(M; kw..., robust=:trap)
    @test log_ml(G_off) == log_ml(G_off2)
    @test log_ml(G_trap) == log_ml(G_trap2)
    @test mean(G_trap) ≈ mean(G_trap2) atol = 1e-14
    # site_update accepts both forms too
    G = EPApprox(M; qr=QuadRule(20))
    fit!(G; kw..., robust=true)
    u1 = GaussianEP.site_update(G, 1, QuadRule(20); robust=true)
    u2 = GaussianEP.site_update(G, 1, QuadRule(20); robust=:trap)
    @test u1.lz == u2.lz && u1.dQ == u2.dQ && u1.dr == u2.dr
    u3 = GaussianEP.site_update(G, 1, QuadRule(20); robust=:adaptive)
    @test isfinite(u3.lz)
    @test_throws ArgumentError GaussianEP.site_update(G, 1, QuadRule(20); robust=:bogus)
    @test_throws ArgumentError ep(M; robust=:bogus, verbose=false)
end
