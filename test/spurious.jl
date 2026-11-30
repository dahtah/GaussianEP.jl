# Spurious fixed points at weak-prior grid corners: detection via G.status /
# log_ml_ub, and the warm-started ep_grid sweep with retries as mitigation.
# Fixture: the toy_iid_poisson counts (eval/latte) on the identity design —
# fresh EP fits fail at small τ (diverged or garbage log_ml > 0), a warm-started
# high-τ → low-τ sweep with robust retries converges everywhere.
using GaussianEP, LinearAlgebra, SparseArrays, Statistics, Test, Random
using GaussianEP: GLik

@testset "spurious fixed points" begin
    # toy Poisson counts, identity design, p = n = 50
    y_toy = Float64.([3, 2, 1, 5, 2, 2, 2, 1, 1, 1, 1, 5, 1, 7, 5, 5, 2, 0, 0, 3,
                      1, 1, 3, 1, 1, 1, 5, 4, 0, 1, 2, 1, 2, 1, 2, 0, 3, 4, 2, 4,
                      1, 1, 2, 5, 1, 0, 4, 1, 3, 1])
    p = 50
    sites_toy = [Site(sparse([1], [i], [1.0], 1, p), y_toy[i], PoisLik()) for i in 1:p]
    τs = exp.(range(-8.0, -3.7, 60))          # small-τ corner of the grid (all failures live here)
    Q0of = τ -> sparse(τ * Matrix{Float64}(I, p, p))
    kw = (qr=QuadRule(40), maxcycles=200, tol=1e-9, crit=:rel, backend=:sparse, verbose=false)

    @testset "log_ml_ub and status basics" begin
        M_pois = EPModel(Q0of(0.5), sites_toy)
        M_glik = glm_model(randn(4, 6), randn(6), GLik(), 1.0)
        @test log_ml_ub(M_pois) == 0.0            # all sites pmfs → log_ml ≤ 0
        @test log_ml_ub(M_glik) == Inf            # density-valued site → no bound
        G = EPApprox(M_pois; qr=QuadRule(20), backend=:sparse)
        @test G.status === :unfit
        fit!(G; qr=QuadRule(20), maxcycles=50, verbose=false)
        @test G.status === :converged
        @test converged(G)
        # poison the evidence of a converged fit → :spurious (unit-level check)
        G.logz[1] = 1e30
        @test GaussianEP._fit_status(G, 1e-12, 1e-6) === :spurious
        G.logz[1] = 0.0
        @test GaussianEP._fit_status(G, 1e-12, 1e-6) === :converged
        @test GaussianEP._fit_status(G, 1.0, 1e-6) === :maxcycles
        @test GaussianEP._fit_status(G, Inf, 1e-6) === :diverged
    end

    @testset "warm_start is exact" begin
        X = randn(8, 30)
        yb = rand(Bool, 30)
        M = glm_model(X, yb, Logit(), 0.5)
        G = ep(M; qr=QuadRule(20), verbose=false)
        G2 = warm_start(M, G)
        @test log_ml(G2) ≈ log_ml(G) atol = 1e-10
        @test mean(G2) ≈ mean(G) atol = 1e-10
        @test cov(G2) ≈ cov(G) atol = 1e-8
    end

    @testset "fresh fits fail at small τ, ep_grid warm sweep converges" begin
        # fresh fit per grid point (the latte-harness way): some points diverge
        # or return garbage log_ml > 0
        fresh_status = Symbol[]
        fresh_logml = Float64[]
        for τ in τs
            M = EPModel(Q0of(τ), sites_toy)
            G = ep(M; kw...)
            push!(fresh_status, G.status)
            push!(fresh_logml, log_ml(G))
        end
        nbad_fresh = count(!=(:converged), fresh_status)
        @test nbad_fresh >= 1                       # the failure mode is reproduced
        @test any(>(0.0), fresh_logml)              # spurious positive log_ml

        # warm-started sweep, strong regularisation first, robust retries on
        r = ep_grid(τs, Q0of, sites_toy; order=:strength, strength=identity,
                    retry=true, qr=kw.qr, backend=:sparse,
                    maxcycles=kw.maxcycles, tol=kw.tol, crit=:rel, verbose=false)
        @test length(r.logml) == length(τs)
        @test all(==(:converged), r.status)         # every corner recovered
        @test all(l -> l <= 1e-6, r.logml)           # m(y) ≤ 1 bound respected
        @test count(!=(:converged), r.status) < nbad_fresh
        @test r.visited == sortperm(τs; rev=true)   # high τ first
    end

    @testset "ep_grid agrees with glm_regpath on a scalar-τ GLM" begin
        Random.seed!(0)
        X = randn(8, 30)
        yb = rand(Bool, 30)
        M1 = glm_model(X, yb, Logit(), 1.0)
        path = glm_regpath(X, yb, Logit(), 0.05, 5.0; nsteps=8, qr=QuadRule(20),
                           maxcycles=50, tol=1e-8, crit=:rel, verbose=false)
        r = ep_grid(path.τs, τ -> τ * Matrix{Float64}(I, 8, 8), M1.sites;
                    order=:given, retry=false, backend=:dense, qr=QuadRule(20),
                    maxcycles=50, tol=1e-8, crit=:rel, verbose=false)
        @test r.logml ≈ path.logml atol = 1e-6
        @test r.μs ≈ path.μs atol = 1e-6
    end
end
