# autotune_logml (src/hpmodel.jl): gradient-based maximisation of the EP
# log marginal likelihood over the DECLARED hyperparameters of an HPModel
# (nonlinear conjugate gradients in a bounds-unconstrained space, warm-started
# refits). Validated against a warm-started ep_grid: the optimum found must
# reach (≈) the grid argmax — NB the exact log_ml at the same θ can differ by
# a few tenths between EP fixed points reached via different warm-start
# paths, so comparisons carry a margin; declared bounds must hold along the
# whole optimisation; the history must be non-decreasing.
using GaussianEP, LinearAlgebra, Random, Test, Logging

@testset "autotune_logml: GLM (τ, σ) — grid argmax, monotone history" begin
    Random.seed!(42)
    p, n = 3, 60
    X = randn(p, n)
    yv = X' * randn(p) .+ 0.3 .* randn(n)
    sites = glm_model(X, yv, GLik(1.0), 1.0).sites
    Mh = @epmodel (τ: 0.05 > 0) (σ: 0.5 > 0) begin
        EPModel(τ * Matrix{Float64}(I, p, p), [Site(s.A, s.y, GLik(σ)) for s in sites])
    end
    kw = (backend=:dense, qr=QuadRule(20), maxcycles=300, tol=1e-10, verbose=false)
    # reference: fine warm-started grid over (τ, σ), log-spaced
    τs = 10.0 .^ range(-3, 1; length=13)
    σs = 10.0 .^ range(-1.2, 0.4; length=13)
    pts = vec([(t, s) for t in τs for s in σs])
    rg = ep_grid(Mh, pts; kw...)
    @test all(==(:converged), rg.status)
    ib = argmax(rg.logml)
    τg, σg = pts[ib]
    # autotune from a deliberately mediocre start
    set_hp!(Mh, (0.05, 2.0))
    r = autotune_logml(Mh; maxit=100, opttol=1e-10, kw...)
    @test length(r.θ) == 2 && r.θ isa Tuple
    # reaches (≈) the grid optimum (margin: EP fixed-point wobble)
    @test r.logml ≥ rg.logml[ib] - 0.5
    @test all(diff(r.history) .≥ -1e-6)       # history is non-decreasing
    @test r.logml > r.history[1]              # and improves on the start
    @test r.niter < 100                       # and terminates before maxit
    # the optimum is in the (log) vicinity of the grid argmax — σ is sharply
    # identified, τ only loosely (flat log_ml surface)
    @test abs(log10(r.θ[2]) - log10(σg)) < 0.3
    @test 1/4 ≤ r.θ[1] / τg ≤ 4
    # M is left AT the returned optimum
    @test Mh.values == collect(r.θ)
end

@testset "autotune_logml: spike-and-slab (w ∈ [0,1], τ2 > 0) — bounds respected" begin
    Random.seed!(7)
    p, n = 5, 40
    X = randn(p, n)
    β = zeros(p); β[[1, 3]] = [1.5, -1.0]
    yv = X' * β .+ 0.2 .* randn(n)
    # bound-only declarations take their DEFAULTS from the current scope
    w, τ2 = 0.8, 4.0
    sites = glm_model(X, yv, GaussLik(), 1.0).sites
    Mh = @epmodel (0 <= w <= 1) (τ2 > 0) begin
        EPModel(Matrix(0.01 .* Matrix{Float64}(I, p, p)),
                [Site(s.A, s.y, SpikeSlabLik(w, τ2)) for s in sites])
    end
    kw = (backend=:dense, qr=QuadRule(20), maxcycles=300, tol=1e-10, verbose=false)
    r = autotune_logml(Mh; maxit=60, opttol=1e-10, kw...)
    # declared bounds hold along the whole optimisation (logit / log-space steps)
    @test 0 < r.θ[1] < 1
    @test r.θ[2] > 0
    @test all(diff(r.history) .≥ -1e-6)
    @test r.logml ≥ r.history[1]
end

@testset "autotune_logml: tol is the EP fit tolerance (forwarded), opttol the stop criterion" begin
    Random.seed!(3)
    p, n = 3, 40
    X = randn(p, n)
    yv = X' * randn(p) .+ 0.2 .* randn(n)
    τ = 0.1
    Mh = @epmodel (τ > 0) EPModel(τ * Matrix{Float64}(I, p, p),
                                  glm_model(X, yv, GLik(1.0), 1.0).sites)
    # every inner fit! reports its tolerance in the verbose summary line:
    # tol must reach ALL of them (initial ep, line-search refits, final refit)
    summaries(logs) = [String(l.message) for l in logs
                       if l.level >= Logging.Info && occursin("EP fit:", string(l.message))]
    # fit! defaults to verbose=true, so the inner fits are captured here
    logs, r = Test.collect_test_logs() do
        autotune_logml(Mh; maxit=1, tol=1e-9, backend=:dense, maxcycles=200)
    end
    ms = summaries(logs)
    @test !isempty(ms)                            # at least the initial + final fits
    @test all(occursin("tol=1.0e-9", m) for m in ms)
    # ... and the returned refit really converged at that tolerance (a Gaussian
    # GLM is exact, so this is well below fit!'s default 1e-6)
    @test r.G.lastδ < 1e-9
    # default: fit!'s own tolerance, and opttol does NOT leak into the fits
    logs2, _ = Test.collect_test_logs() do
        autotune_logml(Mh; maxit=1, opttol=1e-2, backend=:dense, maxcycles=200)
    end
    ms2 = summaries(logs2)
    @test !isempty(ms2)
    @test all(occursin("tol=1.0e-6", m) for m in ms2)
end
