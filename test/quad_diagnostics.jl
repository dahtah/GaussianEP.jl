# Per-site quadrature-quality diagnostics (DECONV_EP.md §5, §6): the ESS of the
# nodes behind each site's last tilted moments (`G.site_ess`), the flag/count of
# DEGENERATE no-op updates (tilted integrand ≈ 0 on every node, or a single node
# carrying all the weight) (`G.site_degenerate`, `G.ndegenerate`,
# `G.ndegenerate_total`), the `min_ess(G)` accessor, and the log_ml validity
# warning. Healthy fits must report nothing; collapsed factors must be counted
# and flagged.
using Random, Logging, LinearAlgebra

# custom likelihoods (the DECONV_EP.md model class: hard walls with no analytic
# moment rule, so they run through the generic tensor quadrature)
struct WallLik <: GaussianEP.Likelihood end          # hard wall: ‖η‖ ≥ 1.4
GaussianEP.log_dens(::WallLik, η, y) = norm(η) >= 1.4 ? 0.0 : -Inf

struct QuadLik <: GaussianEP.Likelihood end          # smooth, well-resolved
GaussianEP.log_dens(::QuadLik, η, y) = -0.5 * sum(abs2, η .- y)

@testset "quad diagnostics: per-site ess on a healthy rank-1 fit" begin
    rng = MersenneTwister(21)
    p, n = 6, 60
    X = randn(rng, p, n)
    y = rand(rng, n) .< 1 ./ (1 .+ exp.(-(X' * randn(rng, p))))
    M = glm_model(X, y, Logit(), 0.5)
    G = ep(M; maxcycles=200, tol=1e-10, verbose=false)
    @test G.status === :converged
    # every site was updated from GH nodes, and every one was well resolved
    @test length(G.site_ess) == GaussianEP.nsites(G)
    @test all(isfinite, G.site_ess)
    @test min_ess(G) == minimum(G.site_ess)
    @test min_ess(G) > 1.5                       # ≫ the ess ≈ 1 degenerate regime
    @test !any(G.site_degenerate)
    @test G.ndegenerate == 0
    @test G.ndegenerate_total == 0               # no sweep ever saw a no-op
    # the diagnostics must not perturb the fit
    G2 = ep(M; maxcycles=200, tol=1e-10, verbose=false)
    @test log_ml(G2) ≈ log_ml(G) atol=1e-12
    @test G2.site_ess == G.site_ess
end

@testset "quad diagnostics: analytic-rule sites carry no ess" begin
    # GaussLik has a closed-form tilted rule: no nodes, so NaN diagnostics and
    # no degeneracy (nothing to under-resolve)
    rng = MersenneTwister(12)
    X = randn(rng, 4, 10)
    y = randn(rng, 10)
    G = ep(glm_model(X, y, GaussLik()); maxcycles=100, tol=1e-10, verbose=false)
    @test all(isnan, G.site_ess)
    @test isnan(min_ess(G))
    @test !any(G.site_degenerate)
    @test G.ndegenerate == 0
    # unfit approx: same "nothing known" state, no warnings
    G0 = EPApprox(glm_model(X, y, GaussLik()))
    @test all(isnan, G0.site_ess) && !any(G0.site_degenerate)
    @test G0.ndegenerate == 0 && G0.ndegenerate_total == 0
    @test isnan(min_ess(G0))
    @test G0.status === :unfit
end

@testset "quad diagnostics: rank-d node diagnostics (rank-2 and rank-4)" begin
    # rank-2: one smooth custom factor → tensor quadrature, well resolved, and
    # the Gaussian fixed point is exact (prior N(0, 2I), likelihood N(y; x, I)).
    # NOTE degree 40, not 15: the tilted density here has variance 2/3 against a
    # cavity of variance 2 (ratio 3), and Gauss–Hermite needs ~40 nodes for the
    # 1e-8 exactness asserts below (15 leaves ~1e-3 error in Qi).
    M2 = EPModel(0.5 * Matrix{Float64}(I, 2, 2),
                 [Site(Matrix{Float64}(I, 2, 2), [1.0, -1.0], QuadLik())])
    G2 = ep(M2; qr=QuadRule(40), maxcycles=200, tol=1e-10, verbose=false)
    @test length(G2.site_ess) == 1
    @test all(isfinite, G2.site_ess)
    @test min_ess(G2) > 1.5
    @test G2.ndegenerate == 0 && G2.ndegenerate_total == 0
    @test G2.Qi[1] ≈ Matrix{Float64}(I, 2, 2) atol=1e-8   # exact site precision
    @test G2.ri[1] ≈ [1.0, -1.0] atol=1e-8                # exact site natural mean
    @test mean(G2) ≈ [2/3, -2/3] atol=1e-8                # exact posterior mean
    # rank-4 (the DECONV_EP.md pair-site geometry): cavity sd 0.01, so all 9⁴
    # nodes sit inside the wall ball → every node has zero weight
    Mw = EPModel(1e4 * Matrix{Float64}(I, 4, 4),
                 [Site(Matrix{Float64}(I, 4, 4), nothing, WallLik())])
    # (the degeneracy warning fires at the log_ml READ below, not during the
    # fit — _fit_status calls log_ml(warn=false), see src/ep.jl)
    Gw = ep(Mw; qr=QuadRule(9), maxcycles=5, verbose=false)
    @test Gw.status === :converged
    @test Gw.site_degenerate[1]
    @test Gw.ndegenerate == 1
    @test Gw.ndegenerate == count(Gw.site_degenerate)
    @test Gw.ndegenerate_total >= Gw.ndegenerate
    @test Gw.site_ess[1] == 0.0                  # the lz = -Inf branch reports ess = 0
    @test min_ess(Gw) == 0.0
    @test occursin("ndegenerate=1", sprint(show, Gw))
    # ...and the evidence is flagged at log_ml time (once per call site)
    @test_logs (:warn, r"not a valid evidence") min_level=Logging.Warn log_ml(Gw)
    # the site update really was a no-op: the factor is dropped from the
    # approximation (Qi → 0) and contributes nothing to the evidence
    @test all(abs.(Gw.Qi[1]) .< 1e-12) && all(abs.(Gw.ri[1]) .< 1e-12)
    @test Gw.logz[1] == 0.0
    @test log_ml(Gw) ≈ GaussianEP.logZ(Gw.state) - Gw.logZ0 atol=1e-10
    # a second fit! starts the counters from zero again (they are per-fit):
    # refitting the same degenerate point must not accumulate the count
    nt = Gw.ndegenerate_total
    @test nt >= 1
    fit!(Gw; qr=QuadRule(9), maxcycles=5, verbose=false)
    @test Gw.ndegenerate == 1
    @test Gw.ndegenerate_total <= nt
end

@testset "quad diagnostics: degenerate analytic rule (cavity outside a hard core)" begin
    # HardSphere(1) evaluated at η = x + 20: the cavity (sd 0.01) is entirely
    # outside [-1, 1], so the closed form returns lz = -Inf — a no-op too
    M = EPModel(1e4 * reshape([1.0], 1, 1),
                [Site(reshape([1.0], 1, 1), nothing, HardSphere(1.0), 20.0)])
    # (warning at the log_ml read, not during the fit — see the note in the
    # rank-d testset above)
    G = ep(M; maxcycles=5, verbose=false)
    @test G.site_degenerate[1]
    @test G.ndegenerate == 1
    @test isnan(G.site_ess[1])                   # analytic rule: no nodes
    @test isnan(min_ess(G))
    @test_logs (:warn, r"not a valid evidence") min_level=Logging.Warn log_ml(G)
end

@testset "quad diagnostics: sparse backend records the same diagnostics" begin
    y_toy = Float64.([3, 2, 1, 5, 2, 2, 2, 1, 1, 1, 1, 5, 1, 7, 5, 5, 2, 0, 0, 3])
    p = length(y_toy)
    sites = [Site(sparse([1], [i], [1.0], 1, p), y_toy[i], PoisLik()) for i in 1:p]
    M = EPModel(sparse(0.5 * Matrix{Float64}(I, p, p)), sites)
    G = ep(M; qr=QuadRule(40), backend=:sparse, maxcycles=100, tol=1e-9, verbose=false)
    ess1 = copy(G.site_ess)
    @test length(ess1) == p
    @test all(isfinite, ess1)                    # Poisson sites run on GH nodes
    @test min_ess(G) == minimum(ess1)
    @test G.ndegenerate == count(G.site_degenerate)
    @test G.ndegenerate_total >= G.ndegenerate
    # a second fit! refills the same per-site diagnostics (per-fit, not
    # cumulative) without changing the picture
    fit!(G; qr=QuadRule(40), maxcycles=100, tol=1e-9, verbose=false)
    @test length(G.site_ess) == p && all(isfinite, G.site_ess)
    @test G.ndegenerate == count(G.site_degenerate)
    @test min_ess(G) > 1.5
end
