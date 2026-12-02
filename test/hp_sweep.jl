# Hyperparameter-aware warm-started sweeps:
#  - mutable hyperparameter-carrying likelihoods (GLik, PoisLikA, SpikeSlabLik,
#    BinomialLik, HardSphere, LaplaceLik, RepulseLik, TightConstraintLik) and
#    Site, moved in place with the ONE generic entry point set_lik_hyperpar!
#    (Symbol+value, kwargs, vector-of-names, or pairs forms; names listed by
#    lik_hyperpar_names)
#  - in-place base updates (unexported internals, called qualified):
#    GaussianEP.set_Q0! (values-only Q0 change, pattern-checked),
#    GaussianEP.set_r0! (base linear term only, no Q touch),
#    GaussianEP.set_tau! (scale of the base)
#  - GaussianEP.rebuild! in matmul form (stacked A / block-diagonal Q_bd)
#  - ep_grid(...; hp=...) per-hyperparameter flag API + `paths` record
#    (:q0_scale / :r0 / :sites / :mixed in place; :rebuild = warm_start+rebuild!,
#     incl. pattern-growth fallback; :fresh = first visited point)
using GaussianEP, LinearAlgebra, SparseArrays, Statistics, Random, Test, Distributions, SpecialFunctions
using GaussianEP: GLik, SparseState

const blogistic = x -> 1 / (1 + exp(-x))

@testset "set_lik_hyperpar! on mutable likelihoods + Site offset" begin
    g = GLik(2.0)
    @test g.σ == 2.0
    set_lik_hyperpar!(g, :σ, 0.5)
    @test g.σ == 0.5
    @test GaussianEP.log_dens(g, 1.0, 1.5) == -.5*((1.0 - 1.5)/0.5)^2 - log(0.5) - .5*log(2π)
    @test_throws ArgumentError set_lik_hyperpar!(g, :σ, 0.0)
    @test_throws ArgumentError set_lik_hyperpar!(g, :σ, -1.0)
    @test GLik().σ == 1.0                       # construction syntax unchanged

    l = PoisLikA(0.25)
    set_lik_hyperpar!(l, :a, 0.5)
    @test l.a == 0.5
    @test GaussianEP.log_dens(l, 0.3, 2.0) ≈ 2.0*(0.3 + log(0.5)) - 0.5*exp(0.3) - lgamma(3.0)
    @test_throws ArgumentError set_lik_hyperpar!(l, :a, 0.0)

    s = SpikeSlabLik(0.9, 4.0)
    set_lik_hyperpar!(s, :w, 0.3); set_lik_hyperpar!(s, :τ2, 9.0)
    @test s.w == 0.3 && s.τ2 == 9.0
    @test_throws ArgumentError set_lik_hyperpar!(s, :w, 1.5)
    @test_throws ArgumentError set_lik_hyperpar!(s, :w, -0.1)
    @test_throws ArgumentError set_lik_hyperpar!(s, :τ2, 0.0)

    b = BinomialLik(blogistic, 2, 5)
    set_lik_hyperpar!(b, :k, 5); @test b.k == 5
    set_lik_hyperpar!(b, :n, 8); @test b.n == 8 && b.k == 5
    @test_throws ArgumentError set_lik_hyperpar!(b, :k, 9)
    @test_throws ArgumentError set_lik_hyperpar!(b, :n, 0)
    @test_throws ArgumentError set_lik_hyperpar!(b, :n, 3)      # k=5 > n=3
    @test_throws ArgumentError BinomialLik(blogistic, 3, 2)   # ctor validation kept

    st = Site(reshape(collect(1.0:4.0), 1, 4), 1.0, Logit())
    @test st.offset == 0.0
    set_lik_hyperpar!(st, :offset, 0.7)
    @test st.offset == 0.7
    @test Site(reshape(zeros(2), 1, 2), true, Logit(), 0.3).offset == 0.3
end

@testset "set_lik_hyperpar!: kwargs / vector / pairs forms, Q4 likelihoods, errors, names" begin
    # kwargs form sets several hyperparameters at once
    s = SpikeSlabLik(0.9, 4.0)
    set_lik_hyperpar!(s; w=0.3, τ2=9.0)
    @test s.w == 0.3 && s.τ2 == 9.0
    @test set_lik_hyperpar!(s; w=0.4) === s
    # vector-of-names + values form (grid code carrying names/values as data)
    set_lik_hyperpar!(s, [:w, :τ2], (0.5, 2.0))
    @test s.w == 0.5 && s.τ2 == 2.0
    @test_throws DimensionMismatch set_lik_hyperpar!(s, [:w, :τ2], (0.5,))
    # pairs form
    set_lik_hyperpar!(s, :w => 0.7, :τ2 => 3.0)
    @test s.w == 0.7 && s.τ2 == 3.0

    # Q4: HardSphere :R, LaplaceLik :λ, RepulseLik :β/:center (now mutable)
    h = HardSphere(2.0)
    @test ismutabletype(HardSphere)
    set_lik_hyperpar!(h, :R, 3.5)
    @test h.R == 3.5
    @test GaussianEP.log_dens(h, 3.0, nothing) == 0.0 && GaussianEP.log_dens(h, 4.0, nothing) == -Inf
    @test_throws ArgumentError set_lik_hyperpar!(h, :R, 0.0)

    l = LaplaceLik(2.0)
    @test ismutabletype(LaplaceLik)
    set_lik_hyperpar!(l, :λ, 0.5)
    @test l.λ == 0.5 && GaussianEP.log_dens(l, 1.0, nothing) ≈ log(0.25) - 0.5
    @test_throws ArgumentError set_lik_hyperpar!(l, :λ, -1.0)

    r = RepulseLik(1.0, x -> x^2)
    @test ismutabletype(RepulseLik)
    set_lik_hyperpar!(r, :β, 2.5)
    @test r.β == 2.5
    set_lik_hyperpar!(r, :center, [1.0, 2.0])          # vector center
    @test r.center == [1.0, 2.0]
    set_lik_hyperpar!(r, :center, 0.5)                  # scalar center broadcasts
    @test r.center == 0.5
    set_lik_hyperpar!(r, :center, nothing)              # back to the origin
    @test r.center === nothing
    @test GaussianEP.log_dens(r, [1.0, 0.0], nothing) == -2.5 * 1.0
    @test_throws ArgumentError set_lik_hyperpar!(r, :center, "x")

    # function-valued fields are NOT settable (Q5): reconstruct instead
    b = BinomialLik(blogistic, 2, 5)
    err = try; set_lik_hyperpar!(b, :invlink, identity); nothing
            catch e; e; end
    @test err isa ArgumentError && occursin("not a settable hyperparameter", sprint(showerror, err))
    err = try; set_lik_hyperpar!(r, :H, x -> x); nothing
            catch e; e; end
    @test err isa ArgumentError && occursin("not a settable hyperparameter", sprint(showerror, err))

    # unknown names list the supported ones; no-hyperparameter likelihoods say so
    err = try; set_lik_hyperpar!(GLik(1.0), :w, 0.5); nothing
            catch e; e; end
    @test err isa ArgumentError && occursin(":w", sprint(showerror, err)) && occursin(":σ", sprint(showerror, err))
    @test_throws ArgumentError set_lik_hyperpar!(Logit(), :σ, 1.0)
    @test_throws ArgumentError set_lik_hyperpar!(1.0, :σ, 1.0)   # not a Likelihood/Site

    # lik_hyperpar_names introspection
    @test lik_hyperpar_names(GLik) == (:σ,)
    @test lik_hyperpar_names(SpikeSlabLik(0.9, 4.0)) == (:w, :τ2)
    @test lik_hyperpar_names(BinomialLik) == (:k, :n)
    @test lik_hyperpar_names(RepulseLik) == (:β, :center)
    @test lik_hyperpar_names(HardSphere) == (:R,)
    @test lik_hyperpar_names(LaplaceLik) == (:λ,)
    @test lik_hyperpar_names(Logit()) == ()
    @test lik_hyperpar_names(Site(reshape(zeros(2), 1, 2), true, Logit())) == (:offset,)

    # Site forwarding: :offset at site level, likelihood names forwarded to s.lik
    st = Site(reshape(collect(1.0:4.0), 1, 4), 1.0, GLik(1.0), 0.0)
    set_lik_hyperpar!(st, :σ, 0.25)
    @test st.lik.σ == 0.25 && st.offset == 0.0
    set_lik_hyperpar!(st, :offset, 0.7)
    @test st.offset == 0.7 && st.lik.σ == 0.25
    set_lik_hyperpar!(st; offset=0.1, σ=2.0)             # kwargs form on a Site
    @test st.offset == 0.1 && st.lik.σ == 2.0
end

@testset "GaussianEP.rebuild! (matmul form) reproduces the state; GaussianEP.set_Q0! ≡ GaussianEP.rebuild!" begin
    Random.seed!(11)
    for backend in (:dense, :cholesky)
        p, n = 6, 40
        X = randn(p, n); y = rand(Bool, n)
        M = glm_model(X, y, Logit(), 1.0)
        G = ep(M; backend=backend, maxcycles=80, tol=1e-10, verbose=false)
        # warm_start(M, G) + rebuild! reproduces G's state to ~1e-12
        G2 = warm_start(M, G; backend=backend)
        @test maximum(abs.(G2.state.Q .- G.state.Q)) < 1e-12
        @test maximum(abs.(G2.state.r .- G.state.r)) < 1e-12
        @test abs(log_ml(G2) - log_ml(G)) < 1e-10
        @test maximum(abs.(mean(G2) .- mean(G))) < 1e-10
        # set_Q0! ≡ warm_start + rebuild! at the new base (to 1e-12)
        Q0new = 2.5 .* M.Q0
        Gb = warm_start(EPModel(Q0new, M.sites), G; backend=backend)
        GaussianEP.set_Q0!(G, Q0new)
        @test G.state.τ == 1.0
        @test G.model.Q0 == Q0new               # model base swapped
        @test maximum(abs.(G.state.Q .- Gb.state.Q)) < 1e-12
        @test maximum(abs.(G.state.r .- Gb.state.r)) < 1e-12
        @test abs(G.state.logdetQ - Gb.state.logdetQ) < 1e-10
        @test abs(log_ml(G) - log_ml(Gb)) < 1e-10
        # set_tau! composes on top of set_Q0! (scales the NEW base)
        Gb2 = warm_start(EPModel(2.0 .* Q0new, M.sites), Gb; backend=backend)
        GaussianEP.set_tau!(G, 2.0)
        @test G.state.τ == 2.0
        @test maximum(abs.(G.state.Q .- Gb2.state.Q)) < 1e-12
        @test abs(log_ml(G) - log_ml(Gb2)) < 1e-10
    end
    # sparse backend (SparseState)
    p = 30
    yb = rand(Bool, p)
    Ms = gmrf_1d(yb, Logit(); ρ=1.0)
    Gs = ep(Ms; maxcycles=80, tol=1e-10, verbose=false)
    @test Gs.state isa SparseState
    Gs2 = warm_start(Ms, Gs)
    @test maximum(abs.(Matrix(Gs2.state.Q) .- Matrix(Gs.state.Q))) < 1e-12
    @test abs(log_ml(Gs2) - log_ml(Gs)) < 1e-10
    Q0new = 1.7 .* Ms.Q0
    Gsb = warm_start(EPModel(Q0new, Ms.sites), Gs)
    GaussianEP.set_Q0!(Gs, Q0new)
    @test maximum(abs.(Matrix(Gs.state.Q) .- Matrix(Gsb.state.Q))) < 1e-12
    @test abs(log_ml(Gs) - log_ml(Gsb)) < 1e-10
    @test Gs.model.Q0 == Q0new
    # pattern growth throws (sparse state)
    Qgrown = copy(Ms.Q0) + sparse([1], [p], [0.5], p, p)
    @test_throws ErrorException GaussianEP.set_Q0!(Gs, Qgrown)
    # a type-changing base also throws (directs to warm_start + rebuild!)
    @test_throws ErrorException GaussianEP.set_Q0!(Gs, Matrix(Q0new))
end

@testset "GaussianEP.set_r0! matches a fresh model (no Q touch, no refactor)" begin
    Random.seed!(12)
    p = 12
    H = Matrix{Float64}(I, p, p)
    f1 = zeros(p); f2 = 0.4 .* randn(p)
    M = ising_model(H; field=f1)
    G = ep(M; maxcycles=80, tol=1e-10, verbose=false)
    Qbefore = copy(G.state.Q)
    logdetQbefore = G.state.logdetQ
    GaussianEP.set_r0!(G, f2)
    @test G.state.Q == Qbefore                 # Q untouched
    @test G.state.logdetQ == logdetQbefore     # no refactor
    @test M.r0 == f2                           # model r0 updated in place
    fit!(G; maxcycles=80, tol=1e-10, verbose=false)
    Gf = ep(ising_model(H; field=f2); maxcycles=80, tol=1e-10, verbose=false)
    @test maximum(abs.(mean(G) .- mean(Gf))) < 1e-6
    @test abs(log_ml(G) - log_ml(Gf)) < 1e-6
    @test_throws DimensionMismatch GaussianEP.set_r0!(G, zeros(p + 1))
end

@testset "ep_grid hp=[:q0_scale] matches glm_regpath; paths recorded; default path unchanged" begin
    Random.seed!(13)
    p, n = 8, 40
    X = randn(p, n); yb = rand(Bool, n)
    M1 = glm_model(X, yb, Logit(), 1.0)
    path = glm_regpath(X, yb, Logit(), 0.05, 5.0; nsteps=8, qr=QuadRule(20),
                       maxcycles=100, tol=1e-10, crit=:rel, verbose=false)
    r = ep_grid(path.τs, τ -> τ * Matrix{Float64}(I, p, p), M1.sites;
                hp=[:q0_scale], order=:given, retry=false, backend=:dense, qr=QuadRule(20),
                maxcycles=100, tol=1e-10, crit=:rel, verbose=false)
    @test maximum(abs.(r.logml .- path.logml)) < 1e-8
    @test r.paths[1] === :fresh
    @test all(==(:q0_scale), r.paths[2:end])
    @test all(==(:converged), r.status)
    # without hp: today's warm_start + rebuild! path, same numbers
    r0 = ep_grid(path.τs, τ -> τ * Matrix{Float64}(I, p, p), M1.sites;
                 order=:given, retry=false, backend=:dense, qr=QuadRule(20),
                 maxcycles=100, tol=1e-10, crit=:rel, verbose=false)
    @test maximum(abs.(r0.logml .- path.logml)) < 1e-6
    @test r0.paths[1] === :fresh && all(==(:rebuild), r0.paths[2:end])
end

@testset "ep_grid hp=:sites over spike-and-slab w matches per-w rebuilds; inclusion_probs tracks w" begin
    Random.seed!(14)
    p, n = 5, 30
    X = randn(p, n); y = randn(n)
    τ2, σ2 = 4.0, 1.0
    ws = [0.9, 0.7, 0.5, 0.3, 0.1]
    M0 = spike_slab_lm(X, y, ws[1], τ2, σ2)
    r = ep_grid(ws, w -> M0.Q0, M0.sites; r0=M0.r0,
                hp=[(:sites, (G, w) -> foreach(s -> set_lik_hyperpar!(s.lik, :w, w), G.model.sites))],
                order=:given, backend=:dense, qr=QuadRule(20), maxcycles=100, tol=1e-10, verbose=false)
    ref = [log_ml(ep(spike_slab_lm(X, y, w, τ2, σ2); maxcycles=100, tol=1e-10, verbose=false)) for w in ws]
    @test maximum(abs.(r.logml .- ref)) < 1e-6
    @test r.paths[1] === :fresh && all(==(:sites), r.paths[2:end])
    @test all(==(:converged), r.status)
    # inclusion_probs tracks w: swept G (at ws[end]) vs fresh fit, then mutate w in place
    G = r.G
    pip_sw = inclusion_probs(G)
    pip_ref = inclusion_probs(ep(spike_slab_lm(X, y, ws[end], τ2, σ2); maxcycles=100, tol=1e-10, verbose=false))
    @test maximum(abs.(pip_sw .- pip_ref)) < 1e-8
    foreach(s -> set_lik_hyperpar!(s.lik, :w, ws[1]), G.model.sites)
    fit!(G; maxcycles=100, tol=1e-10, verbose=false)
    @test mean(inclusion_probs(G)) < mean(pip_sw)   # larger spike prob w → smaller PIPs
end

@testset "ep_grid hp=:sites over site offsets matches per-offset rebuilds" begin
    Random.seed!(18)
    p, n = 4, 20
    X = randn(p, n)
    y = Float64.(rand.(Poisson.(exp.(0.3 .* randn(n)))))
    os = [0.0, 0.5, -0.3]
    mk(o) = [Site(reshape(X[:, i], 1, p), y[i], PoisLik(), o) for i in 1:n]
    sites = mk(os[1])
    r = ep_grid(os, o -> 0.5 * Matrix{Float64}(I, p, p), sites;
                hp=[(:sites, (G, o) -> foreach(s -> set_lik_hyperpar!(s, :offset, o), G.model.sites))],
                order=:given, backend=:dense, qr=QuadRule(20), maxcycles=80, tol=1e-9, verbose=false)
    ref = [log_ml(ep(EPModel(0.5 * Matrix{Float64}(I, p, p), mk(o)); maxcycles=80, tol=1e-9, verbose=false)) for o in os]
    @test maximum(abs.(r.logml .- ref)) < 1e-6
    @test all(==(:sites), r.paths[2:end])
end

@testset "mixed grid (τ :q0_scale + σ :sites via GLik) matches manual per-point fits" begin
    Random.seed!(15)
    p, n = 6, 40
    X = randn(p, n); y = randn(n)
    M0 = glm_model(X, y, GLik(1.0), 1.0)     # all sites share ONE GLik object
    sites = M0.sites
    θs = [(τ, σ) for τ in (2.0, 1.0, 0.5) for σ in (1.0, 0.5)]
    r = ep_grid(θs, τ -> τ * Matrix{Float64}(I, p, p), sites;
                hp=[:q0_scale, (:sites, (G, σ) -> set_lik_hyperpar!(G.model.sites[1].lik, :σ, σ))],
                order=:given, backend=:dense, qr=QuadRule(20), maxcycles=100, tol=1e-10, verbose=false)
    ref = [log_ml(ep(glm_model(X, y, GLik(σ), τ); maxcycles=100, tol=1e-10, verbose=false)) for (τ, σ) in θs]
    @test maximum(abs.(r.logml .- ref)) < 1e-6
    @test r.paths[1] === :fresh && all(==(:mixed), r.paths[2:end])
    @test all(==(:converged), r.status)
    @test sites[1].lik.σ == θs[end][2]        # sites mutated in place (shared lik object)
end

@testset "ep_grid :q0_scale falls back to :rebuild on pattern growth" begin
    Random.seed!(16)
    p = 20
    yb = rand(Bool, p)
    L = spdiagm(-1 => -ones(p - 1), 0 => 2.0 .* ones(p), 1 => -ones(p - 1))
    Qbase = sparse(L + I)
    τs = [2.0, 1.0, 0.5]
    Q0of(k) = k == 3 ? 0.5 .* Qbase + sparse([1], [p], [0.7], p, p) : τs[k] .* Qbase
    sites = [Site(sparse([1], [i], [1.0], 1, p), yb[i], Logit()) for i in 1:p]
    r = ep_grid(1:3, Q0of, sites; hp=[:q0_scale], order=:given, backend=:auto,
                qr=QuadRule(20), maxcycles=60, tol=1e-9, verbose=false)
    @test r.paths == [:fresh, :q0_scale, :rebuild]
    @test all(==(:converged), r.status)
    ref3 = log_ml(ep(EPModel(Q0of(3), sites); maxcycles=60, tol=1e-9, verbose=false))
    @test abs(r.logml[3] - ref3) < 1e-6
end

@testset "ep_grid hp=[:r0] over an Ising field grid matches fresh fits" begin
    Random.seed!(17)
    p = 12
    H = sparse(Matrix{Float64}(I, p, p) + 0.05 .* sprand(p, p, 0.3))
    H = sparse(H + H') + 2.0I
    fs = [zeros(p), 0.4 .* randn(p), -0.3 .* randn(p)]
    sites = [Site(sparse([1], [i], [1.0], 1, p), nothing, IsingLik()) for i in 1:p]
    r = ep_grid(fs, f -> H, sites; r0=f -> f, hp=[:r0], order=:given, backend=:auto,
                qr=QuadRule(20), maxcycles=80, tol=1e-9, verbose=false)
    @test r.paths[1] === :fresh && all(==(:r0), r.paths[2:end])
    ref = [log_ml(ep(ising_model(Matrix(H); field=f); maxcycles=80, tol=1e-9, verbose=false)) for f in fs]
    @test maximum(abs.(r.logml .- ref)) < 1e-6
    @test all(==(:converged), r.status)
end

@testset "ep_grid :sites first point is fitted at θ₁ (not at the passed sites' values)" begin
    # the passed sites carry GLik(σ=2.0) but the grid starts at σ=0.5: the first
    # (fresh) point must apply the :sites mutation BEFORE the site init
    Random.seed!(19)
    p = 30
    yv = randn(p)
    Q0 = sparse(spdiagm(-1 => -ones(p - 1), 0 => 2.0 .* ones(p), 1 => -ones(p - 1)) + I)
    σs = [0.5, 0.8, 1.3]
    sites = gmrf_model(Q0, yv, GLik(2.0)).sites          # shared GLik at σ=2.0
    r = ep_grid(σs, σ -> Q0, sites;
                hp=[(:sites, (G, σ) -> set_lik_hyperpar!(G.model.sites[1].lik, :σ, σ))],
                order=:given, backend=:auto, qr=QuadRule(20), maxcycles=60, tol=1e-9, verbose=false)
    ref = [log_ml(ep(EPModel(Q0, gmrf_model(Q0, yv, GLik(σ)).sites);
                     backend=:auto, qr=QuadRule(20), maxcycles=60, tol=1e-9, verbose=false)) for σ in σs]
    @test maximum(abs.(r.logml .- ref)) < 1e-7            # incl. the first point
    @test r.paths[1] === :fresh && all(==(:sites), r.paths[2:end])
end
