# ep_grid robustness (#4: per-point failures recorded, sweep continues) and
# the theta-form API (#5: with 2+ hp entries, per-point θ may be a tuple, a
# plain vector/iterable, or a row of a matrix — all giving identical results).
#
# Fixture for #4: a small Poisson-on-RW1 model whose weak-τ grid corners fail
# under robust=:off — some points throw inside fit! (PosDefException), others
# land on spurious fixed points with NEGATIVE marginal variances where se(G)
# throws DomainError (the eval/latte/LATTE_BENCH.md bug: ep_grid used to abort
# the whole sweep there).
using GaussianEP, LinearAlgebra, SparseArrays, Statistics, Random, Test, Distributions
using GaussianEP: GLik

# proper RW1 precision (p×p dense) as the unscaled base
_rw1_Q(p, ρ=1.0) = Matrix(sparse(spdiagm(-1 => -ρ .* ones(p - 1),
                                            0 => (1 + ρ^2) .* ones(p),
                                            1 => -ρ .* ones(p - 1)) + (1 - ρ^2) * I))

# deterministic small Poisson model with weak-τ failing corners
function _failing_sites(p=30, n=40)
    Random.seed!(7)
    X = Matrix(sprand(p, n, 0.3) .* randn(p, n))
    y = Float64.(rand.(Poisson.(exp.(0.3 .* randn(n)))))
    return [Site(sparse(reshape(Vector(X[:, j]), 1, p)), y[j], PoisLik()) for j in 1:n]
end

@testset "ep_grid records per-point failures and continues (#4)" begin
    p = 30
    sites = _failing_sites()
    Qbase = _rw1_Q(p)
    τs = exp.(range(log(1e-6), log(0.2), 10))     # weak-τ corners fail, high-τ end is fine
    kw = (hp=[:q0_scale], retry=false, robust=:off, qr=QuadRule(20),
          maxcycles=150, tol=1e-9, crit=:rel, verbose=false)
    for backend in (:dense, :sparse)
        Q0of = backend === :dense ? (τ -> τ .* Qbase) : (τ -> sparse(τ .* Qbase))
        # order=:strength (high τ first, the bench configuration): the sweep
        # must NOT abort at the failing weak-τ points
        r = ep_grid(τs, Q0of, sites; order=:strength, strength=identity,
                    backend=backend, kw...)
        n = length(τs)
        @test r.visited == sortperm(τs; rev=true)
        @test length(r.status) == n && length(r.logml) == n && length(r.paths) == n
        @test size(r.μs) == (p, n) && size(r.sds) == (p, n) && length(r.tsec) == n
        conv = findall(==(:converged), r.status)
        bad = findall(!=(:converged), r.status)
        @test 1 <= length(conv) < n                       # some points fail, some don't
        @test all(j -> r.status[j] in (:error, :spurious, :maxcycles, :diverged), bad)
        if backend === :sparse
            # the #4 failure-recording behaviour: fit!-level failures recorded,
            # and the #4 bug itself — a point that fitted OK but whose
            # post-processing (se(G) → DomainError on a negative marginal
            # variance) failed → NaN sds
            @test any(==(:error), r.status)
            @test any(j -> any(isnan, r.sds[:, j]), 1:n)
            @test any(j -> r.status[j] !== :converged && any(isnan, r.sds[:, j]), 1:n)
            for j in findall(==(:error), r.status)
                @test isnan(r.logml[j]) || any(isnan, r.sds[:, j]) || r.lastδ[j] == Inf
            end
        else
            # dense: the weak-τ corners are HEALED by the adaptive ΣQ-drift
            # resync + the robust sync! PSD projection (the old failures were
            # drift-induced PosDefExceptions) — every point converges or
            # maxcycles, nothing is NaN (the failure-recording behaviour
            # itself is still exercised on the sparse backend above)
            @test count(==(:error), r.status) == 0
            @test !any(j -> any(isnan, r.sds[:, j]), 1:n)
            @test !any(isnan, r.logml)
        end
        # good points carry correct values: match a fresh ep fit at the same τ
        # — but only in the well-posed regime (τ ≥ 0.01): at weak τ the model
        # has SEVERAL EP fixed points and the warm-started sweep can land on
        # a different (finite, within-bound) one than a fresh init, whose fit
        # often does not even converge from scratch (verified: fresh fits
        # maxcycle at τ ≤ 1e-4)
        for j in conv
            τs[j] >= 0.01 || continue
            Gj = ep(EPModel(Q0of(τs[j]), sites); qr=QuadRule(20), maxcycles=150, tol=1e-9,
                    crit=:rel, robust=:off, backend=backend, verbose=false)
            if Gj.status === :converged
                @test abs(r.logml[j] - log_ml(Gj)) < 1e-5
                @test maximum(abs.(r.μs[:, j] .- mean(Gj))) < 1e-5
                @test maximum(abs.(r.sds[:, j] .- se(Gj))) < 1e-5
            end
        end
        # every converged point (any τ): finite, PD, within the evidence bound
        # — the honest-fixed-point contract even when the warm start lands on
        # a different weak-τ fixed point
        for j in conv
            @test all(isfinite, r.μs[:, j]) && all(isfinite, r.sds[:, j]) && all(>(0), r.sds[:, j])
            @test isfinite(r.logml[j]) && r.logml[j] <= log_ml_ub(EPModel(Q0of(τs[j]), sites)) + 1e-6
        end
        @test occursin("converged", sprint(show, r))      # show works despite failures
    end
    # order=:given visits the WEAK-τ points FIRST (dense backend) — with the
    # drift-resync healing they no longer error, but the weak ones still stall
    # (maxcycles); the sweep must continue past them and return the later,
    # well-posed points
    r = ep_grid(τs, τ -> τ .* Qbase, sites; order=:given, backend=:dense, kw...)
    @test r.visited == collect(1:length(τs))
    @test length(r.status) == length(τs)
    @test count(==(:error), r.status) == 0     # healed: no fit!-level failures
    @test count(==(:converged), r.status) >= 1
    mc = findall(==(:maxcycles), r.status)
    @test isempty(mc) || maximum(findall(==(:converged), r.status)) > maximum(mc)
    @test !any(j -> any(isnan, r.sds[:, j]), 1:length(τs))
end

@testset "glm_regpath records per-point failures and continues (#4)" begin
    p, n = 30, 40
    Random.seed!(7)
    X = Matrix(sprand(p, n, 0.3) .* randn(p, n))
    y = Float64.(rand.(Poisson.(exp.(0.3 .* randn(n)))))
    # weak-τ grid (dense): with the adaptive ΣQ-drift resync + robust sync!
    # the drift-induced fit! failures are HEALED — no point throws, every
    # point converges or maxcycles with finite log_ml (the failure-recording
    # behaviour itself is still exercised by the sparse ep_grid fixture above)
    path = glm_regpath(X, y, PoisLik(), 1e-6, 0.2; nsteps=10, qr=QuadRule(20),
                       maxcycles=150, tol=1e-9, crit=:rel, backend=:dense, verbose=false)
    @test length(path.τs) == 10 && size(path.μs) == (p, 10) && size(path.sds) == (p, 10)
    @test all(isfinite, path.logml)                    # healed: nothing NaN, no throw
    @test all(isfinite, path.μavg) && all(isfinite, path.sdavg)   # zero weight in the average
    # all-converged path: unchanged, finite everywhere
    path2 = glm_regpath(X, y, PoisLik(), 0.05, 0.2; nsteps=4, qr=QuadRule(20),
                        maxcycles=150, tol=1e-9, crit=:rel, backend=:dense, verbose=false)
    @test all(isfinite, path2.logml) && all(isfinite, path2.μs) && all(isfinite, path2.sds)
    @test all(path2.sdavg .> 0)
end

@testset "safe_se never throws (NaN where se would throw DomainError)" begin
    Random.seed!(1)
    X = randn(4, 20); yb = rand(Bool, 20)
    G = ep(glm_model(X, yb, Logit(), 1.0); backend=:dense, verbose=false)
    @test safe_se(G) == se(G)
    G.state.Σ[1, 1] = -1.0          # spurious fixed point: negative marginal variance
    @test_throws DomainError se(G)
    s = safe_se(G)
    @test isnan(s[1]) && all(isfinite, s[2:end]) && length(s) == 4
end

@testset "ep_grid theta forms: tuple / vector-of-vectors / matrix row-wise are identical (#5)" begin
    Random.seed!(15)
    p, n = 6, 40
    X = randn(p, n); y = randn(n)
    sites = glm_model(X, y, GLik(1.0), 1.0).sites     # all sites share ONE GLik object
    hp2 = [:q0_scale, (:sites, (G, σ) -> set_lik_hyperpar!(G.model.sites[1].lik, :σ, σ))]
    base2 = τ -> τ * Matrix{Float64}(I, p, p)
    θs_tup = [(τ, σ) for τ in (2.0, 1.0, 0.5) for σ in (1.0, 0.5)]
    θs_vec = [collect(θ) for θ in θs_tup]             # plain vectors per point
    θs_mat = reduce(vcat, permutedims.(θs_vec))        # 6×2 matrix, ROWS are the points
    kw = (order=:given, backend=:dense, qr=QuadRule(20), maxcycles=100, tol=1e-10, verbose=false)
    r_tup = ep_grid(θs_tup, base2, sites; hp=hp2, kw...)
    r_vec = ep_grid(θs_vec, base2, sites; hp=hp2, kw...)
    r_mat = ep_grid(θs_mat, base2, sites; hp=hp2, kw...)
    @test all(==(:converged), r_tup.status)
    for r in (r_vec, r_mat)
        @test r.logml == r_tup.logml                   # bit-identical, not just ≈
        @test r.μs == r_tup.μs
        @test r.sds == r_tup.sds
        @test r.status == r_tup.status
        @test r.paths == r_tup.paths
        @test r.visited == r_tup.visited
        @test r.lastδ == r_tup.lastδ
    end
    # values agree with per-point fresh fits
    ref = [log_ml(ep(glm_model(X, y, GLik(σ), τ); maxcycles=100, tol=1e-10, verbose=false))
           for (τ, σ) in θs_tup]
    @test maximum(abs.(r_tup.logml .- ref)) < 1e-6
    # matrix row-wise also with order=:strength
    r_mat_s = ep_grid(θs_mat, base2, sites; hp=hp2, order=:strength,
                      strength=θ -> θ[1], kw...)
    @test r_mat_s.logml == r_tup.logml
    @test r_mat_s.visited == sortperm([θ[1] for θ in θs_tup]; rev=true)
    # a vector-of-vectors grid with order=:strength too
    r_vec_s = ep_grid(θs_vec, base2, sites; hp=hp2, order=:strength,
                      strength=θ -> θ[1], kw...)
    @test r_vec_s.logml == r_tup.logml
    # wrong component count still errors clearly (scalar θ with 2 hp entries)
    @test_throws ErrorException ep_grid([1.0, 2.0], base2, sites; hp=hp2, kw...)
    err = try ep_grid([1.0, 2.0], base2, sites; hp=hp2, kw...); nothing catch e; e end
    @test occursin("tuple/vector of 2 components", sprint(showerror, err))
    # single hp entry still takes θ itself (scalar grid unchanged)
    r1 = ep_grid([2.0, 1.0, 0.5], base2, sites; hp=[:q0_scale], order=:given, backend=:dense,
                 qr=QuadRule(20), maxcycles=100, tol=1e-10, verbose=false)
    @test all(==(:converged), r1.status)
end
