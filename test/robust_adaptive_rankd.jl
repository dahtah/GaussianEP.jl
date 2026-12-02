# robust=:adaptive for rank-d (d=2,3) sites — rank-d one-pass detector
# (_tilted_quad_diag + _gh_underresolved_d) + rank-d fallback ladder
# (_adaptive_fallback_d: safeguarded-Newton tilted mode → mode-centered refined
# tensor trapezoid → Smolyak base=:trap → rank-d quadratic moments), and
# moments=:quadratic for rank-d sites (cavity_quadratic_moments, any rank).
# Tests: (i) the detector fires on the β=2 gas rank-2 cavities and on
# wide-cavity rank-2/3 Poisson, and does NOT fire near fixed points;
# (ii) ladder moments match fine trap references on smooth rank-2 cavities;
# (iii) ACCEPTANCE: ep(gas_model(4,2; β=2, H=-log|r|); qr=QuadRule(30),
# robust=:adaptive, power=1, damp=0.5) converges (status=:converged,
# lastδ<1e-6, log_ml ≈ −20.69 matching trap_rule(8,401)) with fewer
# log_dens evals than trap401; (iv) moments=:quadratic rank-d: exact on
# GaussLik rank-2, works on the gas model; (v) robust=:off ≡ :trap on rank-d
# (legacy unchanged), smolyak_rule qr works with :adaptive.
using GaussianEP, LinearAlgebra, SparseArrays, Statistics, Test
using SpecialFunctions: lgamma
import GaussianEP: _tilted_quad_diag, _gh_underresolved_d, _gh_underresolved,
                   _adaptive_fallback_d, _tilted_quad, cavity_quadratic_moments,
                   log_dens, cavity, _has_analytic_rule

# rank-2 / rank-3 product-Poisson likelihoods (vector η, vector y)
struct Pois2Lik <: GaussianEP.Likelihood end
struct Pois3Lik <: GaussianEP.Likelihood end
GaussianEP.log_dens(::Pois2Lik, η, y) = sum(y .* η .- exp.(η) .- lgamma.(1.0 .+ y))
GaussianEP.log_dens(::Pois3Lik, η, y) = sum(y .* η .- exp.(η) .- lgamma.(1.0 .+ y))

# counting wrapper for node counts (log_dens evals)
struct CountLik{F} <: GaussianEP.Likelihood
    f :: F
    n :: Base.RefValue{Int}
end
GaussianEP.log_dens(l::CountLik, η, y) = (l.n[] += 1; GaussianEP.log_dens(l.f, η, y))

# rank-d diag at the current cavity of site i of G
function _diag_at(G, i, qr, power=1.0)
    s = G.model.sites[i]
    cv = cavity(G, i, power)
    d = size(s.A, 1)
    t = _tilted_quad_diag(Val(d), s.lik, s.y, cv.m .+ s.offset, cv.S, qr, false, power)
    k1 = qr.grid === nothing ? length(qr.x) : length(qr.w)
    npts = qr.grid === nothing ? k1^d : length(qr.w)
    (t, _gh_underresolved_d(t.ess, t.amax, t.reff, t.grange, k1, npts, d))
end

nfires(G, qr) = count(i -> _diag_at(G, i, qr)[2], 1:GaussianEP.nsites(G))

@testset "rank-d detector fires on bad cavities only" begin
    qr = QuadRule(30)
    # d=1 reduces to the rank-1 rule
    @test _gh_underresolved_d(1.0, 0.5, 10.0, 1e3, 20, 20, 1) == _gh_underresolved(1.0, 0.5, 10.0, 1e3, 20)
    @test _gh_underresolved_d(10.0, 0.1, 10.0, 100.0, 20, 20, 1) == _gh_underresolved(10.0, 0.1, 10.0, 100.0, 20)
    @test _gh_underresolved_d(10.0, 0.1, 10.0, 100.0, 20, 20, 1) == false
    H = r -> -log(abs(r))
    # (i-a) during the plain GH30 run on the β=2 gas (the known failure:
    # maxcycles, lastδ=8.4, log_ml=+2.5e9) the detector fires on rank-2
    # cavities already in the first cycles
    M = gas_model(4, 2; β=2.0, H=H, τ0=1e-6)
    G = EPApprox(M; qr=qr)
    fit!(G; qr=qr, maxcycles=15, tol=1e-12, damp=0.5, power=1.0, robust=:off, verbose=false)
    @test G.lastδ > 1e-6                       # still the broken plain-GH dynamics
    @test nfires(G, qr) >= 1                   # detector fires on ≥1 rank-2 cavity
    # wide-cavity rank-2 Poisson: GH nodes miss the likelihood peak
    t = _tilted_quad_diag(Val(2), Pois2Lik(), [5.0, 3.0], [0.0, 0.0], 600.0*I(2), qr, false, 1.0)
    @test _gh_underresolved_d(t.ess, t.amax, t.reff, t.grange, 30, 900, 2)
    @test t.amax >= 0.45
    # rank-3 wide cavity
    t = _tilted_quad_diag(Val(3), Pois3Lik(), [5.0, 3.0, 8.0], [0.0, 0.0, 0.0], 600.0*I(3), qr, false, 1.0)
    @test _gh_underresolved_d(t.ess, t.amax, t.reff, t.grange, 30, 27000, 3)
    # (i-b) near fixed points the detector does NOT fire: converged gas
    # β ∈ {0.5, 1} (H=-log|r|) and a converged rank-2 Poisson model
    for β in (0.5, 1.0)
        Mb = gas_model(4, 2; β=β, H=H, τ0=1e-6)
        Gb = ep(Mb; qr=qr, robust=:off, power=1.0, damp=0.5, maxcycles=300, tol=1e-6, crit=:rel, verbose=false)
        @test Gb.status === :converged
        @test nfires(Gb, qr) == 0
    end
    p = 8
    Q0 = sparse(0.5 * Matrix{Float64}(I, p, p))
    sites = GaussianEP.AbstractSite[]
    for i in 1:4
        A = zeros(2, p); A[1, 2i-1] = 1.0; A[2, 2i] = 1.0
        push!(sites, Site(sparse(A), [5.0, 3.0], Pois2Lik()))
    end
    Gp = ep(EPModel(Q0, sites); qr=qr, robust=:off, power=1.0, damp=1.0, maxcycles=100, tol=1e-8, crit=:rel, verbose=false)
    @test Gp.status === :converged
    @test nfires(Gp, qr) == 0
    # analytic-rule likelihoods never need the detector
    @test _has_analytic_rule(GaussLik(), 1.0)
end

@testset "rank-d fallback ladder matches fine references (smooth rank-2)" begin
    H = r -> -log(abs(r))
    lik = RepulseLik(2.0, H)
    qr = QuadRule(30)
    ref(m, S, L, N) = _tilted_quad(Val(2), lik, nothing, m, S, trap_rule(L, N), false, 1.0)
    # smooth rank-2 cavities (the ||η||^β factor is polynomial×Gaussian for
    # β=2): ladder vs fine tensor-trap reference
    for (m, S, L, N) in (([0.5, 0.3], [1.0 0.2; 0.2 2.0], 12.0, 1201),
                         ([0.0, 0.0], 1e4*I(2), 12.0, 1201),
                         ([2.0, -1.0], [50.0 -20.0; -20.0 100.0], 12.0, 1201))
        fb = _adaptive_fallback_d(lik, nothing, m, S, 1.0)
        rf = ref(m, S, L, N)
        err = max(abs(fb[1] - rf.lz), maximum(abs.(fb[2] .- rf.μ)), maximum(abs.(Matrix(fb[3]) .- Matrix(rf.Σ))))
        @test err < 1e-6
    end
    # wide-cavity rank-2 Poisson (the GH nodes miss the likelihood peak):
    # ladder vs converged fine trap reference
    fb = _adaptive_fallback_d(Pois2Lik(), [5.0, 3.0], [0.0, 0.0], 600.0*I(2), 1.0)
    rf = _tilted_quad(Val(2), Pois2Lik(), [5.0, 3.0], [0.0, 0.0], 600.0*I(2), trap_rule(14.0, 2401), false, 1.0)
    err = max(abs(fb[1] - rf.lz), maximum(abs.(fb[2] .- rf.μ)), maximum(abs.(Matrix(fb[3]) .- Matrix(rf.Σ))))
    @test err < 1e-4
    @test abs(fb[2][1] - log(5.0)) < 0.15        # tilted mean near the likelihood peak
    # rank-3 ladder runs and is sane (moderate cavity)
    fb3 = _adaptive_fallback_d(Pois3Lik(), [5.0, 3.0, 8.0], [1.0, 0.0, -1.0], [2.0 0.3 0.0; 0.3 3.0 0.2; 0.0 0.2 1.5], 1.0)
    @test isfinite(fb3[1]) && all(isfinite, fb3[2]) && isposdef(Symmetric(Matrix(fb3[3])))
    rf3 = _tilted_quad(Val(3), Pois3Lik(), [5.0, 3.0, 8.0], [1.0, 0.0, -1.0], [2.0 0.3 0.0; 0.3 3.0 0.2; 0.0 0.2 1.5], trap_rule(12.0, 201), false, 1.0)
    err3 = max(abs(fb3[1] - rf3.lz), maximum(abs.(fb3[2] .- rf3.μ)))
    @test err3 < 1e-4
end

@testset "ACCEPTANCE: gas(4,2) β=2 GH30 robust=:adaptive converges like trap401" begin
    H = r -> -log(abs(r))
    kw = (qr=QuadRule(30), power=1.0, damp=0.5, maxcycles=300, tol=1e-6, crit=:rel, verbose=false)
    # plain GH30 fails (the motivating bug: maxcycles, lastδ=8.4, log_ml=+2.5e9)
    M = gas_model(4, 2; β=2.0, H=H, τ0=1e-6)
    G0 = ep(M; kw..., robust=:off)
    @test G0.status !== :converged
    # :adaptive converges with sane log_ml
    Ga = ep(M; kw..., robust=:adaptive)
    @test Ga.status === :converged
    @test Ga.lastδ < 1e-6
    @test abs(log_ml(Ga) - (-20.6911)) < 0.01
    # reference: fine trapezoid tensor rule converges to the same log_ml
    Gt = ep(M; qr=trap_rule(8.0, 401), power=1.0, damp=0.5, maxcycles=300, tol=1e-6, crit=:rel, verbose=false)
    @test Gt.status === :converged
    @test abs(log_ml(Ga) - log_ml(Gt)) < 1e-4
    @test maximum(abs.(mean(Ga) .- mean(Gt))) < 1e-4
    # ... with FEWER log_dens evals (nodes) than trap401
    cnt = Ref(0)
    Mc = EPModel(M.Q0, [Site(s.A, s.y, CountLik(s.lik, cnt)) for s in M.sites])
    cnt[] = 0
    ep(Mc; kw..., robust=:adaptive)
    n_adaptive = cnt[]
    cnt[] = 0
    ep(Mc; qr=trap_rule(8.0, 401), power=1.0, damp=0.5, maxcycles=300, tol=1e-6, crit=:rel, robust=:off, verbose=false)
    n_trap = cnt[]
    @test n_adaptive < n_trap / 10
    # smolyak sparse grid as qr also works with :adaptive
    qs = GaussianEP.smolyak_rule(5, 2; base=:trap)
    Gs = ep(M; qr=qs, robust=:adaptive, power=1.0, damp=0.5, maxcycles=300, tol=1e-6, crit=:rel, verbose=false)
    @test Gs.status === :converged
    @test abs(log_ml(Gs) - (-20.6911)) < 0.05
    # β=1 unaffected (detector silent, same fixed point as plain)
    M1 = gas_model(4, 2; β=1.0, H=H, τ0=1e-6)
    G1 = ep(M1; kw..., robust=:off)
    G1a = ep(M1; kw..., robust=:adaptive)
    @test G1a.status === :converged
    @test abs(log_ml(G1a) - log_ml(G1)) < 1e-5   # same fixed point (detector may fire on early transients)
    # legacy modes unchanged on rank-d: :off ≡ :trap (plain quadrature)
    Goff = ep(M; kw..., robust=:off)
    Gtrap = ep(M; kw..., robust=:trap)
    @test Goff.lastδ == Gtrap.lastδ && log_ml(Goff) == log_ml(Gtrap)
end

@testset "moments=:quadratic rank-d (cavity_quadratic_moments)" begin
    # rank-2 GaussLik: quadratic moments are exact (g is exactly quadratic)
    p = 4
    A2 = zeros(2, p); A2[1, 1] = 1.0; A2[2, 2] = 1.0
    Q0 = Matrix(1.0*I, p, p)
    M = EPModel(Q0, [Site(A2, [1.0, -0.5], GaussLik())])
    Qstar = Matrix(1.0I, p, p) + Matrix(A2'A2)
    rstar = A2' * [1.0, -0.5]
    Gq = ep(M; qr=QuadRule(20), moments=:quadratic, maxcycles=100, tol=1e-13, verbose=false)
    @test Gq.status === :converged
    @test maximum(abs.(mean(Gq) .- Qstar \ rstar)) < 1e-10
    @test maximum(abs.(cov(Gq) .- inv(Qstar))) < 1e-10
    # cavity_quadratic_moments rank-d agrees with the analytic GaussLik rule
    m = [0.3, -0.7]; S = [1.5 0.4; 0.4 2.0]
    tm = cavity_quadratic_moments(GaussLik(), [1.0, -0.5], m, S; power=1.0)
    ta = tilted_moments(GaussLik(), [1.0, -0.5], m, S, QuadRule(20))
    @test abs(tm.lz - ta.lz) < 1e-10
    @test maximum(abs.(tm.μ .- ta.μ)) < 1e-10
    @test maximum(abs.(Matrix(tm.Σ) .- Matrix(ta.Σ))) < 1e-10
    # PSD clamp: an indefinite −g''(m) still gives a valid Gaussian
    tmc = cavity_quadratic_moments(RepulseLik(2.0, r -> -log(abs(r))), nothing, [0.0, 0.0], 1e-3*I(2); power=1.0)
    @test isfinite(tmc.lz) || tmc.lz == -Inf      # hole at the cavity mean: no info, no crash
    # works on the gas model (rank-2, kinked): finite, converges
    H = r -> -log(abs(r))
    Mg = gas_model(4, 2; β=2.0, H=H, τ0=1e-6)
    Gq2 = ep(Mg; qr=QuadRule(30), moments=:quadratic, power=1.0, damp=0.5, maxcycles=300, tol=1e-6, verbose=false)
    @test all(isfinite, mean(Gq2))
    @test Gq2.status === :converged
    # site_update rank-d with moments=:quadratic and robust=:adaptive
    G = EPApprox(Mg; qr=QuadRule(30), moments=:quadratic)
    u = GaussianEP.site_update(G, 1, QuadRule(30); robust=:adaptive, moments=:quadratic)
    @test isfinite(u.lz) && size(u.dQ) == (2, 2)
end
