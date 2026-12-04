# Tests for HPModel / @epmodel (src/hpmodel.jl): declared hyperparameters,
# implicit name-matching for site likelihoods, ep_grid(M::HPModel, θs)
# bit-identical to the hand-written ep_grid(...; hp=...) form, bounds
# validation, set_hp!.
# Easy cases first: (i) GLM with a site-only hyperparameter σ (GLik),
# (ii) GLM with mixed Q0 (τ) + site (σ) hyperparameters,
# (iii) spike-and-slab with (w, τ2) site hyperparameters and interval bounds,
# (iv) a hyperparameter appearing in BOTH Q0 and the likelihood (LGM-style τ),
# (v) r0= keyword carrying a hyperparameter,
# (vi) macro mechanics: declarations/bounds, unused-name warning, set_hp!.
using GaussianEP, LinearAlgebra, SparseArrays, Statistics, Random, Test
const GP = GaussianEP

@testset "@epmodel GLM: site-only hyperparameter σ (GLik)" begin
    Random.seed!(15)
    p, n = 6, 40
    X = randn(p, n); y = randn(n)
    σ = 1.0
    M = @epmodel (σ > 0) EPModel(0.01*Matrix{Float64}(I, p, p), glm_model(X, y, GLik(σ), 1.0).sites)
    @test M isa HPModel
    @test M.names == [:σ]
    @test M.base_idx == Int[] && M.base_of_θ === nothing
    @test length(M.site_map) == 1 && M.site_map[1].first === :σ && M.site_map[1].second == collect(1:n)
    @test hyperparameters(M)[1].name === :σ && hyperparameters(M)[1].lo == 0.0 &&
          hyperparameters(M)[1].lo_strict && hyperparameters(M)[1].hi == Inf
    θs = [1.0, 0.5, 2.0]
    kw = (backend=:dense, qr=QuadRule(20), maxcycles=100, tol=1e-10, verbose=false)
    r = ep_grid(M, θs; kw...)
    @test all(==(:converged), r.status)
    # hand-written reference — bit-identical
    sites_ref = glm_model(X, y, GLik(1.0), 1.0).sites
    rref = ep_grid(θs, _ -> 0.01*Matrix{Float64}(I, p, p), sites_ref;
                   hp=[(:sites, (G, s) -> set_lik_hyperpar!(G.model.sites[1].lik, :σ, s))], kw...)
    @test r.logml == rref.logml
    @test r.μs == rref.μs && r.sds == rref.sds && r.status == rref.status && r.paths == rref.paths
    # scalar θ and 1-tuple θ forms agree
    r1 = ep_grid(M, [(s,) for s in θs]; kw...)
    @test r1.logml == r.logml
    # bounds enforced
    @test_throws ArgumentError ep_grid(M, [0.0]; kw...)
    @test_throws ArgumentError ep_grid(M, [-1.0]; kw...)
    # per-point fresh fits agree
    ref = [log_ml(ep(glm_model(X, y, GLik(s), 0.01); maxcycles=100, tol=1e-10, verbose=false)) for s in θs]
    @test maximum(abs.(r.logml .- ref)) < 1e-6
end

@testset "@epmodel GLM: mixed Q0 (τ) + site (σ) hyperparameters" begin
    Random.seed!(15)
    p, n = 6, 40
    X = randn(p, n); y = randn(n)
    τ, σ = 1.0, 1.0
    M = @epmodel (τ > 0) (σ > 0) EPModel(τ*Matrix{Float64}(I, p, p), glm_model(X, y, GLik(σ), 1.0).sites)
    @test M.names == [:τ, :σ]
    @test M.base_idx == [1]
    @test M.base_of_θ((2.5,)) == 2.5*Matrix{Float64}(I, p, p)   # rebound Q0 closure
    @test M.site_map == [:σ => collect(1:n)]
    θs = [(τv, σv) for τv in (2.0, 1.0, 0.5) for σv in (1.0, 0.5)]
    kw = (backend=:dense, qr=QuadRule(20), maxcycles=100, tol=1e-10, verbose=false)
    r = ep_grid(M, θs; order=:given, kw...)
    @test all(==(:converged), r.status)
    # hand-written reference (the epgrid_robust #5 pattern) — bit-identical
    sites_ref = glm_model(X, y, GLik(1.0), 1.0).sites
    rref = ep_grid(θs, t -> t*Matrix{Float64}(I, p, p), sites_ref;
                   hp=[:q0_scale, (:sites, (G, s) -> set_lik_hyperpar!(G.model.sites[1].lik, :σ, s))],
                   order=:given, kw...)
    @test r.logml == rref.logml
    @test r.μs == rref.μs && r.sds == rref.sds && r.paths == rref.paths && r.visited == rref.visited
    # matrix row-wise form identical
    θmat = reduce(vcat, permutedims.(collect.(θs)))
    rm = ep_grid(M, θmat; order=:given, kw...)
    @test rm.logml == r.logml && rm.μs == r.μs
    # order=:strength with strength on the FLAT declared θ (τ first component)
    rs = ep_grid(M, θs; order=:strength, strength=θ -> θ[1], kw...)
    @test rs.logml == r.logml
    @test rs.visited == sortperm([θ[1] for θ in θs]; rev=true)
    # bounds on either component
    @test_throws ArgumentError ep_grid(M, [(-1.0, 1.0)]; kw...)
    @test_throws ArgumentError ep_grid(M, [(1.0, 0.0)]; kw...)
    # wrong component count
    @test_throws ArgumentError ep_grid(M, [(1.0, 1.0, 1.0)]; kw...)
end

@testset "@epmodel spike-and-slab: (w, τ2) site hyperparameters, interval bounds" begin
    Random.seed!(7)
    p, n = 5, 30
    X = randn(p, n)
    w, τ2 = 0.8, 4.0
    sites = [Site(reshape(X[:, i], 1, p), 0.0, SpikeSlabLik(w, τ2)) for i in 1:n]
    M = @epmodel (0 <= w <= 1) (τ2 > 0) EPModel(0.01*Matrix{Float64}(I, p, p), sites)
    @test M.names == [:w, :τ2]
    @test M.base_idx == Int[]
    @test [pr.first for pr in M.site_map] == [:w, :τ2]
    @test all(pr -> pr.second == collect(1:n), M.site_map)
    hps = hyperparameters(M)
    @test hps[1].lo == 0.0 && hps[1].hi == 1.0 && !hps[1].lo_strict && !hps[1].hi_strict
    @test hps[2].lo == 0.0 && hps[2].lo_strict
    θs = [(0.9, 4.0), (0.5, 2.0), (0.2, 9.0)]
    kw = (backend=:dense, maxcycles=80, tol=1e-9, verbose=false)
    r = ep_grid(M, θs; kw...)
    @test all(==(:converged), r.status)
    # hand-written reference — bit-identical
    sites_ref = [Site(reshape(X[:, i], 1, p), 0.0, SpikeSlabLik(0.9, 4.0)) for i in 1:n]
    # NB: each site owns its SpikeSlabLik, so the reference must update ALL sites
    rref = ep_grid(θs, _ -> 0.01*Matrix{Float64}(I, p, p), sites_ref;
                   hp=[(:sites, (G, wv) -> foreach(s -> set_lik_hyperpar!(s, :w, wv), G.model.sites)),
                       (:sites, (G, tv) -> foreach(s -> set_lik_hyperpar!(s, :τ2, tv), G.model.sites))], kw...)
    @test r.logml == rref.logml
    @test r.μs == rref.μs && r.sds == rref.sds && r.status == rref.status && r.paths == rref.paths
    # (fresh per-point fits are NOT compared: warm-started EP can converge to a
    # different fixed point than a fresh fit on this model — known behaviour)
    # interval bounds enforced
    @test_throws ArgumentError ep_grid(M, [(1.2, 4.0)]; kw...)
    @test_throws ArgumentError ep_grid(M, [(-0.1, 4.0)]; kw...)
    @test_throws ArgumentError ep_grid(M, [(0.5, 0.0)]; kw...)
    # boundary values allowed (non-strict)
    rb = ep_grid(M, [(1.0, 4.0)]; kw...)
    @test rb.status == [:converged]
end

@testset "@epmodel LGM-style: one hyperparameter τ in BOTH Q0 and the sites" begin
    include(joinpath(@__DIR__, "..", "eval", "lgm", "utils.jl"))
    include(joinpath(@__DIR__, "..", "eval", "lgm", "lgm_model.jl"))
    n, d = 20, 2
    X, A = lgm_graph(n, d; tau=30.0, seed=1)
    τ = 30.0
    M = @epmodel (τ > 0) EPModel(lgm_base_Q0(A, d, τ), build_lgm_sites(A, d; tau=τ))
    @test M.names == [:τ]
    @test M.base_idx == [1]
    @test M.base_of_θ((50.0,)) == lgm_base_Q0(A, d, 50.0)
    nne = count(s -> s.lik isa NonEdgeLik, M.model.sites)
    @test length(M.site_map) == 1 && M.site_map[1].first === :τ && length(M.site_map[1].second) == nne
    θs = [30.0, 50.0, 80.0]
    kw = (backend=:dense, robust=:adaptive, maxcycles=100, tol=1e-8, damp=0.8, crit=:rel, verbose=false)
    r = ep_grid(M, θs; kw...)
    @test all(==(:converged), r.status)
    # hand-written reference — bit-identical
    sites_ref = build_lgm_sites(A, d; tau=30.0)
    # manual reference: 2 hp entries -> θ must carry 2 components (τ twice)
    rref = ep_grid([(t, t) for t in θs], t -> lgm_base_Q0(A, d, t[1]), sites_ref;
                   hp=[:q0_scale, (:sites, (G, t) -> foreach(s -> s.lik isa NonEdgeLik && set_lik_hyperpar!(s.lik, :τ, t), G.model.sites))],
                   kw...)
    @test r.logml == rref.logml
    @test r.μs == rref.μs && r.paths == rref.paths
end

@testset "@epmodel r0= keyword carrying a hyperparameter" begin
    Random.seed!(3)
    p, n = 4, 20
    X = randn(p, n); y = randn(n)
    κ = 2.0
    M = @epmodel (κ > 0) EPModel(κ*Matrix{Float64}(I, p, p), glm_model(X, y, GLik(1.0), 1.0).sites;
                                 r0 = κ .* ones(p))
    @test M.base_idx == [1] && M.r0_idx == [1]
    @test M.r0_of((3.0,)) == 3.0 .* ones(p)
    θs = [1.0, 2.0, 4.0]
    kw = (backend=:dense, qr=QuadRule(20), maxcycles=100, tol=1e-10, verbose=false)
    r = ep_grid(M, θs; kw...)
    sites_ref = glm_model(X, y, GLik(1.0), 1.0).sites
    # manual reference: 2 hp entries -> θ carries 2 components (κ twice)
    rref = ep_grid([(k, k) for k in θs], k -> k[1]*Matrix{Float64}(I, p, p), sites_ref;
                   r0 = k -> k[1] .* ones(p), hp=[:q0_scale, :r0], kw...)
    @test r.logml == rref.logml
    @test r.μs == rref.μs && r.paths == rref.paths
end

@testset "@epmodel macro mechanics: declarations, unused-name warning, set_hp!, ep" begin
    Random.seed!(15)
    p, n = 6, 40
    X = randn(p, n); y = randn(n)
    σ, γ = 1.0, 5.0
    M = @test_logs (:warn, r"hyperparameter :γ") match_mode=:any begin
        @epmodel (σ > 0) (γ > 0) EPModel(0.01*Matrix{Float64}(I, p, p), glm_model(X, y, GLik(σ), 1.0).sites)
    end
    @test M.names == [:σ, :γ]
    @test length(M.site_map) == 1            # only :σ matched a site
    # bare-name declaration (no bounds)
    M2 = @epmodel σ EPModel(0.01*Matrix{Float64}(I, p, p), glm_model(X, y, GLik(σ), 1.0).sites)
    @test hyperparameters(M2)[1].lo == -Inf && hyperparameters(M2)[1].hi == Inf
    # EPModel conversion + ep on the HPModel
    G = ep(M; backend=:dense, maxcycles=50, tol=1e-8, verbose=false)
    @test EPModel(M) === M.model
    @test G isa EPApprox && log_ml(G) == log_ml(ep(M.model; backend=:dense, maxcycles=50, tol=1e-8, verbose=false))
    # set_hp! rebuilds at the new value (bounds validated)
    set_hp!(M2, :σ, 0.5)
    @test M2.values == [0.5]
    @test M2.model.sites[1].lik.σ == 0.5
    set_hp!(M, :σ, 0.5)
    @test M.values[1] == 0.5 && M.model.sites[1].lik.σ == 0.5
    @test_throws ArgumentError set_hp!(M, :σ, 0.0)      # (σ>0) strict
    @test_throws ArgumentError set_hp!(M, :nope, 1.0)
    @test_throws ArgumentError set_hp!(M, (1.0, 2.0, 3.0))
end

@testset "@epmodel declarations with DEFAULTS (name: value [bounds]) — no scope needed" begin
    Random.seed!(15)
    p, n = 6, 40
    X = randn(p, n); y = randn(n)
    # σ, τ NOT defined in this scope — defaults must be used
    M = @epmodel (τ: 1.0 > 0) (σ: 0.8 < 2.0) EPModel(τ*Matrix{Float64}(I, p, p), glm_model(X, y, GLik(σ), 1.0).sites)
    @test M.names == [:τ, :σ]
    @test M.values == [1.0, 0.8]                       # defaults recorded
    @test M.model.Q0 == 1.0*Matrix{Float64}(I, p, p)    # default used in Q0
    @test M.model.sites[1].lik.σ == 0.8                 # default used in sites
    hps = hyperparameters(M)
    @test hps[1].lo == 0.0 && hps[1].lo_strict && hps[1].hi == Inf
    @test hps[2].hi == 2.0 && hps[2].hi_strict && hps[2].lo == -Inf
    @test M.base_of_θ((2.5,)) == 2.5*Matrix{Float64}(I, p, p)
    # plain default, no bounds
    M2 = @epmodel (σ: 1.5) EPModel(0.01*Matrix{Float64}(I, p, p), glm_model(X, y, GLik(σ), 1.0).sites)
    @test M2.values == [1.5] && hyperparameters(M2)[1].lo == -Inf
    # chain form: 0 <= w: 0.8 <= 1  -> default 0.8, bounds [0,1] non-strict
    # (sites built INLINE so the default symbols w, τ2 appear in the body and are
    # substituted; a pre-built `sites` variable would keep its own values)
    M3 = @epmodel (0 <= w: 0.8 <= 1) (τ2: 4.0 > 0) EPModel(0.01*Matrix{Float64}(I, p, p),
                [Site(reshape(X[:, i], 1, p), 0.0, SpikeSlabLik(w, τ2)) for i in 1:n])
    @test M3.values == [0.8, 4.0]
    h = hyperparameters(M3)
    @test h[1].lo == 0.0 && h[1].hi == 1.0 && !h[1].lo_strict && !h[1].hi_strict
    @test M3.model.sites[1].lik.w == 0.8 && M3.model.sites[1].lik.τ2 == 4.0
    # default violating its own bound -> construction error
    @test_throws ArgumentError @epmodel (σ: -1.0 > 0) EPModel(0.01*Matrix{Float64}(I, p, p), glm_model(X, y, GLik(σ), 1.0).sites)
    # grid works off the defaults, bit-identical to scope-based form with same values
    τ, σ = 1.0, 0.8
    Mref = @epmodel (τ > 0) (σ < 2.0) EPModel(τ*Matrix{Float64}(I, p, p), glm_model(X, y, GLik(σ), 1.0).sites)
    θs = [(2.0, 1.0), (0.5, 1.5)]
    kw = (backend=:dense, qr=QuadRule(20), maxcycles=100, tol=1e-10, verbose=false)
    r = ep_grid(M, θs; kw...)
    rref = ep_grid(Mref, θs; kw...)
    @test r.logml == rref.logml && r.μs == rref.μs
    @test_throws ArgumentError ep_grid(M, [(1.0, 2.0)]; kw...)   # σ < 2.0 violated
    # set_hp! from defaults
    set_hp!(M, :σ, 1.2)
    @test M.values == [1.0, 1.2] && M.model.sites[1].lik.σ == 1.2
end

@testset "@epmodel/ep_grid QoL: begin-block body, matrix-of-tuples grid, flat θs" begin
    Random.seed!(3)
    p, n = 3, 12
    X = randn(p, n)
    y = X' * randn(p) .+ 0.2randn(n)
    sites = glm_model(X, y, GLik(0.5), 1.0).sites
    # (1) a multi-line / begin-block body is unwrapped by the macro (a
    # line-broken EPModel(...) call parses as begin ... end)
    Mb = @epmodel (τ: 0.1 > 0) (σ: 0.5 > 0) begin
        EPModel(τ * Matrix{Float64}(I, p, p),
                [Site(s.A, s.y, GLik(σ)) for s in sites])
    end
    @test Mb.names == [:τ, :σ] && Mb.values == [0.1, 0.5]
    # (2) a matrix grid whose entries are TUPLES (as produced by a
    # multi-variable comprehension, [i,j] = (tᵢ, sⱼ) — rows are NOT points)
    # is rejected with a targeted ArgumentError, not an opaque MethodError
    θs = [(t, s) for t in (1.0, 0.1), s in (0.5, 2.0)]
    @test θs isa AbstractMatrix && !(eltype(θs) <: Real)
    @test_throws ArgumentError ep_grid(Mb, θs; backend=:dense, maxcycles=50,
                                       tol=1e-8, verbose=false)
    # the same grid, vec()'d into flat points, works
    r = ep_grid(Mb, vec(θs); backend=:dense, qr=QuadRule(20), maxcycles=100,
                tol=1e-10, verbose=false)
    @test all(==(:converged), r.status)
    # (3) the result's θs holds the FLAT declared points (declaration order),
    # not the per-entry components
    @test r.θs == vec(θs)
    @test Tuple(r.θs[argmax(r.logml)]) == vec(θs)[argmax(r.logml)]
    # scalar-entry matrix (rows = points) still supported
    θmat = reduce(vcat, permutedims.(collect.(vec(θs))))
    rm = ep_grid(Mb, θmat; backend=:dense, qr=QuadRule(20), maxcycles=100,
                 tol=1e-10, verbose=false)
    @test rm.logml == r.logml && rm.θs == [Tuple(θmat[j, :]) for j in 1:size(θmat, 1)]
end
