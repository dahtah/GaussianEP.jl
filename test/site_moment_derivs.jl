# Tests for the per-site AUTODIFF tilted-moment derivatives in src/derivs.jl:
#   site_moment_grad(G, i; qr, power, dQ0, dr0)  — Jacobian J = ∂(lz, μ, Σ)/∂(m, S)
#     of the tilted moments at the site's cavity, by ONE ForwardDiff jacobian
#     through the same moment code the EP loop uses, plus the total dθ at fixed
#     q through the state when dQ0/dr0 are given;
#   site_moment_grad_θ(G, i, name; θ)            — ∂(lz, μ, Σ)/∂θ for a
#     likelihood/site hyperparameter at the current cavity (HyperLik wrapper).
# VALIDATION: central finite differences of the tilted moments (perturbed
# cavity / perturbed hyperparameter / transplanted model at fixed q), target
# rel err < 1e-6. See SITE_PARAM_DERIVS2.md / eval/site_param_derivs2.jl for the
# IFT assembly (dq/dθ) these per-site derivatives feed.
using GaussianEP, LinearAlgebra, SparseArrays, Statistics, Random, Test, ForwardDiff, Distributions
const GE = GaussianEP

relerr(a, b) = maximum(abs.(a .- b) ./ max.(1.0, abs.(b)))

# central FD of the tilted-moment vector (lz, vec μ, vec Σ) at a cavity (m, S),
# perturbing the flattened cavity parameter c = [m; vec(S)]
function fd_cavity(lik, y, m, S, qr, power, h=1e-6)
    d = length(m)
    f(c) = begin
        t = GE._tm_dual(lik, y, c[1:d], reshape(c[d+1:end], d, d), qr, power)
        [t.lz; vec(t.μ); vec(t.Σ)]
    end
    c0 = [vec(m); vec(S)]
    J = zeros(1 + d + d*d, length(c0))
    for k in eachindex(c0)
        cp = copy(c0); cp[k] += h
        cm = copy(c0); cm[k] -= h
        J[:, k] .= (f(cp) .- f(cm)) ./ (2h)
    end
    return J
end

# central FD of the tilted-moment vector wrt a likelihood hyperparameter,
# perturbing the likelihood in place (deepcopy + set_lik_hyperpar!)
function fd_θ(lik, name, θ, y, m, S, qr, power, h)
    d = length(m)
    f(l) = begin
        t = GE._tm_dual(l, y, m, S, qr, power)
        [t.lz; vec(t.μ); vec(t.Σ)]
    end
    lp = deepcopy(lik); GE.set_lik_hyperpar!(lp, name, θ + h)
    lm = deepcopy(lik); GE.set_lik_hyperpar!(lm, name, θ - h)
    return (f(lp) .- f(lm)) ./ (2h)
end

@testset "site_moment_derivs: dual-safe moment paths (cavity jacobian vs FD)" begin
    qr = QuadRule(20)
    # rank-1 likelihoods, at a generic cavity
    for (lik, y) in [(Logit(), true), (PoisLik(), 3.0), (GLik(0.7), 1.2), (ProbitLik(), false),
                     (IsingLik(), nothing), (SpikeSlabLik(0.3, 2.0), nothing), (LaplaceLik(1.5), nothing),
                     (HardSphere(2.0), nothing), (NonEdgeLik(3.0), false), (PoisLikA(0.5), 2.0),
                     (TightConstraintLik(1e-3), 0.0)]
        m = [0.3]; S = reshape([0.8], 1, 1)
        J = ForwardDiff.jacobian(c -> (t = GE._tm_dual(lik, y, c[1:1], reshape(c[2:2], 1, 1), qr, 1.0);
                                       [t.lz; vec(t.μ); vec(t.Σ)]), [0.3; 0.8])
        Jfd = fd_cavity(lik, y, m, S, qr, 1.0)
        @test relerr(J, Jfd) < 1e-6
    end
    # rank-d: NonEdgeLik analytic rule (dual-safe after the _noneedge_analytic_τ
    # eltype-generic refactor) and GaussLik analytic
    for (lik, y) in [(NonEdgeLik(3.0), false), (GaussLik(), [0.5, -0.2])]
        m = [0.3, -0.2]; S = [0.8 0.1; 0.1 0.5]
        J = ForwardDiff.jacobian(c -> (t = GE._tm_dual(lik, y, c[1:2], reshape(c[3:6], 2, 2), qr, 1.0);
                                       [t.lz; vec(t.μ); vec(t.Σ)]), [m; vec(S)])
        Jfd = fd_cavity(lik, y, m, S, qr, 1.0)
        @test relerr(J, Jfd) < 1e-6
    end
    # rank-2 quadrature path (RepulseLik, no analytic rule) — exercises the
    # eltype-promoted _tilted_quad_diag accumulators under Duals
    rl = RepulseLik(1.5, r -> r^2)
    m = [0.3, -0.2]; S = [0.8 0.1; 0.1 0.5]
    J = ForwardDiff.jacobian(c -> (t = GE._tm_dual(rl, nothing, c[1:2], reshape(c[3:6], 2, 2), qr, 1.0);
                                   [t.lz; vec(t.μ); vec(t.Σ)]), [m; vec(S)])
    Jfd = fd_cavity(rl, nothing, m, S, qr, 1.0)
    @test relerr(J, Jfd) < 1e-6
end

@testset "site_moment_derivs: HyperLik θ-grads vs FD" begin
    qr = QuadRule(20)
    m = [0.3]; S = reshape([0.8], 1, 1)
    for (lik, y, name, θ) in [(GLik(0.7), 1.2, :σ, 0.7), (PoisLikA(0.5), 2.0, :a, 0.5),
                               (NonEdgeLik(3.0), false, :τ, 3.0), (LaplaceLik(1.5), nothing, :λ, 1.5),
                               (SpikeSlabLik(0.3, 2.0), nothing, :w, 0.3), (SpikeSlabLik(0.3, 2.0), nothing, :τ2, 2.0),
                               (HardSphere(2.0), nothing, :R, 2.0), (TightConstraintLik(1e-3), 0.0, :σ, 1e-3)]
        g = ForwardDiff.derivative(t -> (tt = GE._tm_dual(GE.HyperLik(lik, name, t), y, m, S, qr, 1.0);
                                          [tt.lz; vec(tt.μ); vec(tt.Σ)]), θ)
        h = 1e-6 * max(1.0, abs(θ))
        gfd = fd_θ(lik, name, θ, y, m, S, qr, 1.0, h)
        @test relerr(g, gfd) < 1e-6
    end
    # rank-2 NonEdgeLik with dual τ (analytic rule through HyperLik)
    ne = NonEdgeLik(3.0)
    m2 = [0.3, -0.2]; S2 = [0.8 0.1; 0.1 0.5]
    g = ForwardDiff.derivative(t -> (tt = GE._tm_dual(GE.HyperLik(ne, :τ, t), false, m2, S2, qr, 1.0);
                                      [tt.lz; vec(tt.μ); vec(tt.Σ)]), 3.0)
    h = 1e-6 * 3.0
    gfd = fd_θ(ne, :τ, 3.0, false, m2, S2, qr, 1.0, h)
    @test relerr(g, gfd) < 1e-6
end

# small models for the end-to-end helper tests
function test_glm(; n=20, p=4, seed=42)
    rng = Random.MersenneTwister(seed)
    X = randn(rng, p, n)
    β = randn(rng, p)
    y = [rand(rng) < 1/(1+exp(-X[:, i]'β)) for i in 1:n]
    sites = [Site(reshape(X[:, i], 1, p), y[i], Logit()) for i in 1:n]
    M_of = τ -> EPModel(τ * Matrix{Float64}(I, p, p), sites)
    return X, y, M_of
end

function test_gmrf(; p=30, seed=7)
    rng = Random.MersenneTwister(seed)
    L = spdiagm(-1 => -ones(p-1), 0 => 2.0 .* ones(p), 1 => -ones(p-1))
    x = cumsum(randn(rng, p)) .* 0.4
    y = [rand(rng, Poisson(exp(clamp(x[i], -3, 3)))) for i in 1:p]
    sites = [Site(reshape(_uvec(i, p), 1, p), Float64(y[i]), PoisLik()) for i in 1:p]
    M_of = ρ -> EPModel(Matrix(sparse(ρ .* L + I)), sites)
    return y, M_of, L
end
_uvec(i, p) = (e = zeros(p); e[i] = 1.0; e)

@testset "site_moment_derivs: site_moment_grad on converged fits (cavity jac + base-θ total)" begin
    qr = QuadRule(20)
    # logistic GLM, θ = τ: J vs FD of moments at perturbed cavity; dθ vs FD of
    # moments at the transplanted (warm_start, NO refit) models θ±h
    _, _, M_of = test_glm()
    τ0 = 0.5
    G = ep(M_of(τ0); qr=qr, tol=1e-11, maxcycles=400, crit=:strict, verbose=false)
    @test G.status === :converged
    h = 1e-5
    Gp = warm_start(M_of(τ0 + h), G)   # rebuild! inside: state moved, q fixed
    Gm = warm_start(M_of(τ0 - h), G)
    for i in [1, 7, 20]
        r = GE.site_moment_grad(G, i; qr=qr, dQ0=Matrix{Float64}(I, 4, 4))
        s = G.model.sites[i]
        # J vs FD at the same cavity
        cv = GE.cavity(G, i, 1.0)
        m = Vector{Float64}(cv.m) .+ s.offset; S = Matrix{Float64}(cv.S)
        @test relerr(r.J, fd_cavity(s.lik, s.y, m, S, qr, 1.0)) < 1e-6
        # moments themselves match tilted_moments
        t = tilted_moments(s.lik, s.y, m, S, qr)
        @test isapprox(r.lz, t.lz, rtol=1e-12) && isapprox(r.μ, t.μ, rtol=1e-12) && isapprox(r.Σ, t.Σ, rtol=1e-12)
        # dθ (fixed q, through the state) vs FD of moments at transplanted models
        function mom_at(Gx)
            sx = Gx.model.sites[i]
            cvx = GE.cavity(Gx, i, 1.0)
            tt = GE._tm_dual(sx.lik, sx.y, Vector{Float64}(cvx.m) .+ sx.offset, Matrix{Float64}(cvx.S), qr, 1.0)
            [tt.lz; vec(tt.μ); vec(tt.Σ)]
        end
        fd = (mom_at(Gp) .- mom_at(Gm)) ./ (2h)
        @test relerr(r.dθ, fd) < 1e-6
    end
    # Poisson GMRF, θ = ρ: same checks
    _, M_of2, L = test_gmrf()
    ρ0 = 1.0
    G2 = ep(M_of2(ρ0); qr=qr, tol=1e-11, maxcycles=400, crit=:strict, verbose=false)
    @test G2.status === :converged
    h = 1e-5
    Gp2 = warm_start(M_of2(ρ0 + h), G2)
    Gm2 = warm_start(M_of2(ρ0 - h), G2)
    for i in [1, 15, 30]
        r = GE.site_moment_grad(G2, i; qr=qr, dQ0=Matrix(L))
        s = G2.model.sites[i]
        cv = GE.cavity(G2, i, 1.0)
        m = Vector{Float64}(cv.m) .+ s.offset; S = Matrix{Float64}(cv.S)
        @test relerr(r.J, fd_cavity(s.lik, s.y, m, S, qr, 1.0)) < 1e-6
        function mom_at2(Gx)
            sx = Gx.model.sites[i]
            cvx = GE.cavity(Gx, i, 1.0)
            tt = GE._tm_dual(sx.lik, sx.y, Vector{Float64}(cvx.m) .+ sx.offset, Matrix{Float64}(cvx.S), qr, 1.0)
            [tt.lz; vec(tt.μ); vec(tt.Σ)]
        end
        fd = (mom_at2(Gp2) .- mom_at2(Gm2)) ./ (2h)
        @test relerr(r.dθ, fd) < 1e-6
    end
end

@testset "site_moment_derivs: site_moment_grad_θ on converged fits (likelihood hyperparameters)" begin
    qr = QuadRule(20)
    # Gaussian GLM with GLik(σ) sites, θ = σ (likelihood hyperparameter)
    rng = Random.MersenneTwister(11)
    n, p, τ = 20, 4, 0.5
    X = randn(rng, p, n); β = randn(rng, p); σ0 = 0.7
    y = X'β .+ σ0 .* randn(rng, n)
    M_of = σ -> EPModel(τ * Matrix{Float64}(I, p, p), [Site(reshape(X[:, i], 1, p), y[i], GLik(σ)) for i in 1:n])
    σ0v = 0.7
    G = ep(M_of(σ0v); qr=qr, tol=1e-11, maxcycles=400, crit=:strict, verbose=false)
    @test G.status === :converged
    h = 1e-6 * σ0v
    for i in [1, 9, 20]
        g = GE.site_moment_grad_θ(G, i, :σ; qr=qr)
        s = G.model.sites[i]
        cv = GE.cavity(G, i, 1.0)
        m = Vector{Float64}(cv.m) .+ s.offset; S = Matrix{Float64}(cv.S)
        fd = fd_θ(s.lik, :σ, σ0v, s.y, m, S, qr, 1.0, h)
        @test relerr(g, fd) < 1e-6
    end
    # offset: site-level hyperparameter; ∂/∂off = mean-column block of J
    s1 = G.model.sites[1]
    GE.set_lik_hyperpar!(s1, :offset, 0.4)
    fit!(G; qr=qr, tol=1e-11, maxcycles=400, crit=:strict, verbose=false)
    g = GE.site_moment_grad_θ(G, 1, :offset; qr=qr)
    r = GE.site_moment_grad(G, 1; qr=qr)
    @test g ≈ r.J[:, 1:1] * ones(1) rtol=1e-12
    # FD check of the offset derivative
    cv = GE.cavity(G, 1, 1.0)
    m0 = Vector{Float64}(cv.m) .+ 0.4; S0 = Matrix{Float64}(cv.S)
    h2 = 1e-6
    fp = (tt = GE._tm_dual(GLik(σ0v), s1.y, m0 .+ h2, S0, qr, 1.0); [tt.lz; vec(tt.μ); vec(tt.Σ)])
    fm = (tt = GE._tm_dual(GLik(σ0v), s1.y, m0 .- h2, S0, qr, 1.0); [tt.lz; vec(tt.μ); vec(tt.Σ)])
    @test relerr(g, (fp .- fm) ./ (2h2)) < 1e-6
    GE.set_lik_hyperpar!(s1, :offset, 0.0)
    # unknown name throws
    @test_throws ArgumentError GE.site_moment_grad_θ(G, 1, :bogus; qr=qr)
end

@testset "site_moment_derivs: rank-d site (NonEdgeLik rank-2) on a converged fit" begin
    qr = QuadRule(20)
    # tiny 2-particle LGM-style model: one rank-2 NonEdgeLik site on η = x1 - x2
    # base: weak Gaussian; site: A = [I -I] (rank 2)
    A = [1.0 0.0 -1.0 0.0; 0.0 1.0 0.0 -1.0]
    sites = [Site(A, false, NonEdgeLik(3.0))]
    M = EPModel(0.5 * Matrix{Float64}(I, 4, 4), sites)
    G = ep(M; qr=qr, tol=1e-11, maxcycles=200, crit=:strict, verbose=false)
    @test G.status === :converged
    r = GE.site_moment_grad(G, 1; qr=qr)
    s = M.sites[1]
    cv = GE.cavity(G, 1, 1.0)
    m = Vector{Float64}(cv.m); S = Matrix{Float64}(cv.S)
    @test relerr(r.J, fd_cavity(s.lik, s.y, m, S, qr, 1.0)) < 1e-6
    # θ = τ (rank-d analytic rule with dual τ via HyperLik)
    g = GE.site_moment_grad_θ(G, 1, :τ; qr=qr)
    fd = fd_θ(s.lik, :τ, 3.0, s.y, m, S, qr, 1.0, 1e-6 * 3.0)
    @test relerr(g, fd) < 1e-6
end

@testset "site_moment_derivs: NonEdgeLik analytic rule bit-identical after dual-safe refactor" begin
    # the _noneedge_analytic_τ refactor (eltype-generic) must not change the
    # Float64 hot path: compare against direct quadrature on a generic cavity
    qr = QuadRule(60)
    ne = NonEdgeLik(3.0)
    m = [0.3, -0.2]; S = [0.8 0.1; 0.1 0.5]
    a = GE._noneedge_analytic(ne, m, S)
    @test a !== nothing
    t = tilted_moments(ne, false, m, S, qr)
    @test isapprox(a[1], t.lz, rtol=1e-10)
    @test isapprox(a[2], t.μ, rtol=1e-10, atol=1e-12)
    @test isapprox(a[3], Matrix(t.Σ), rtol=1e-9, atol=1e-12)
    # rank-1 form agrees with the vector form
    a1 = GE._noneedge_analytic(ne, [m[1]], reshape([S[1,1]], 1, 1))
    @test a1 !== nothing && a1[1] ≈ GE._tm1_analytic(ne, false, m[1], S[1,1], 1.0)[1]
end
