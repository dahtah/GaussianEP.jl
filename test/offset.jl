# Offset support in sites: Site(A, y, lik, offset) with η = A*x + offset.
# The offset is threaded through the EP core by evaluating the tilted moments
# at the cavity mean shifted by the offset (m + offset, same variance — an
# analytic shift), so a site with an offset behaves exactly like the same
# factor wrapped in an OffsetLik-style likelihood, and likelihoods with
# analytic tilted-moment rules keep them (no quadrature fallback).
using Random, Distributions

# OffsetLik-style wrapper likelihood 
struct OffsetLik{L<:GaussianEP.Likelihood} <: GaussianEP.Likelihood
    lik :: L
    off :: Float64
end
GaussianEP.log_dens(o::OffsetLik, η, y) = GaussianEP.log_dens(o.lik, η .+ o.off, y)

@testset "Site offset field" begin
    A = reshape([1.0 2.0], 1, 2)
    @test Site(A, 1.0, PoisLik()).offset == 0.0            # default via the 3-arg constructor
    @test Site(A, 1.0, PoisLik(), 0.7).offset == 0.7
    @test Site(A, 1.0, PoisLik(), 1).offset == 1.0          # Real offset converted to Float64
    @test_throws ArgumentError Site(A, 1.0, PoisLik(), [0.1, 0.2])
    s = Site(A, 1.0, PoisLik(), 0.3)
    @test s.A == A && s.y == 1.0 && s.lik isa PoisLik
end

@testset "set_lik_hyperpar! on a Site returns the Site" begin
    # both the :offset path and the forwarded likelihood path return the SITE
    # (docstring contract "-> s") — the forwarded path used to return the
    # likelihood object instead, breaking chained use
    A = reshape([1.0 2.0], 1, 2)
    s = Site(A, 1.0, GLik(0.5), 0.3)
    @test set_lik_hyperpar!(s, :offset, 0.9) === s
    @test s.offset == 0.9
    @test set_lik_hyperpar!(s, :σ, 2.0) === s          # forwarded to s.lik...
    @test s.lik.σ == 2.0                               # ...but applied in place
    @test_throws ArgumentError set_lik_hyperpar!(s, :σ, -1.0)
    @test_throws ArgumentError set_lik_hyperpar!(s, :bogus, 1.0)
end

@testset "offset shift is exact at the moment level" begin
    lik, y = PoisLik(), 3.0
    m, s2, off = 0.4, 0.9, 0.8
    qr = QuadRule(30)
    # site with offset: the EP core calls the tilted moments at (m+off, s2)
    a = GaussianEP._tilted_moments_scalar(lik, y, m + off, s2, qr, false, 1.0)
    # wrapper likelihood at the unshifted cavity (m, s2)
    b = GaussianEP._tilted_moments_scalar(OffsetLik(lik, off), y, m, s2, qr, false, 1.0)
    @test a[1] ≈ b[1] atol=1e-13          # lz (evidence) identical
    @test a[2] ≈ b[2] + off atol=1e-13     # η-space mean = ξ-space mean + offset
    @test a[3] ≈ b[3] atol=1e-13           # same variance (analytic shift)
end

@testset "Poisson GLM with per-site offsets ≡ OffsetLik wrapper" begin
    Random.seed!(2024)
    p, n = 5, 40
    X = randn(p, n)
    off = log.(1.0 .+ 4 .* rand(n))              # Latte-style log-E offsets
    β = randn(p)
    y = Float64.(rand.(Poisson.(exp.(X' * β .+ off))))
    τ = 0.3
    Q0 = τ * Matrix{Float64}(I, p, p)
    row(i) = reshape(X[:, i], 1, p)
    M_off = EPModel(Q0, [Site(row(i), y[i], PoisLik(), off[i]) for i in 1:n])
    M_wrp = EPModel(Q0, [Site(row(i), y[i], OffsetLik(PoisLik(), off[i])) for i in 1:n])
    kw = (qr=QuadRule(40), maxcycles=200, tol=1e-11, verbose=false)
    G_off = ep(M_off; kw...)
    G_wrp = ep(M_wrp; kw...)
    @test G_off.lastδ < 1e-8
    @test mean(G_off) ≈ mean(G_wrp) rtol=1e-9 atol=1e-11
    @test cov(G_off) ≈ cov(G_wrp) rtol=1e-8 atol=1e-10
    @test log_ml(G_off) ≈ log_ml(G_wrp) rtol=1e-8 atol=1e-9
    # model log-density is bit-identical to the wrapper model
    x0 = randn(p)
    @test logdensity(M_off, x0) == logdensity(M_wrp, x0)
    # sweep modes / options agree on the offset model (hot path vs generic path,
    # cached-marginal reweighting, mini-batch, robust, cholesky backend, fractional)
    G_par = ep(M_off; kw..., parallel=true)
    G_bat = ep(M_off; kw..., batch=8)
    G_rob = ep(M_off; kw..., robust=true)
    G_ch  = ep(M_off; kw..., backend=:cholesky)
    G_pw  = ep(M_off; kw..., power=0.5)
    for G in (G_par, G_bat, G_rob, G_ch)
        @test mean(G) ≈ mean(G_off) atol=1e-6
        @test log_ml(G) ≈ log_ml(G_off) atol=1e-6
    end
    @test mean(G_pw) ≈ mean(G_off) atol=1e-4   # fractional EP: same target/fixed point
    @test G_pw.lastδ < 1e-8
end

@testset "Gaussian model with offset is exact (analytic rule, no quadrature fallback)" begin
    Random.seed!(7)
    p, n = 4, 25
    X = randn(p, n); off = randn(n); y = randn(n); τ = 0.7
    Q0 = τ * Matrix{Float64}(I, p, p)
    row(i) = reshape(X[:, i], 1, p)
    M = EPModel(Q0, [Site(row(i), y[i], GaussianEP.GLik(), off[i]) for i in 1:n])
    # QuadRule(1) is a single quadrature node — the quadrature path would be
    # degenerate (no site update at all), but GLik has an analytic tilted-
    # moment rule that ignores qr entirely: the offset site is still exact
    G = ep(M; qr=QuadRule(1), maxcycles=100, tol=1e-13, verbose=false)
    Q = Q0 + X * X'
    r = X * (y .- off)                            # site acts on η = a'x + off
    Σ = inv(Q); μ = Σ * r
    lml = logpdf(MvNormal(off, X'X / τ + I), y)   # exact evidence: y ~ N(off, X'X/τ + I)
    @test G.lastδ < 1e-10
    @test mean(G) ≈ μ atol=1e-10
    @test cov(G) ≈ Σ atol=1e-10
    @test log_ml(G) ≈ lml atol=1e-8
    # the OffsetLik wrapper (no analytic rule → quadrature) agrees given real nodes
    Mw = EPModel(Q0, [Site(row(i), y[i], OffsetLik(GaussianEP.GLik(), off[i])) for i in 1:n])
    Gw = ep(Mw; qr=QuadRule(40), maxcycles=100, tol=1e-13, verbose=false)
    @test mean(Gw) ≈ μ atol=1e-8
    @test cov(Gw) ≈ Σ atol=1e-8
    @test log_ml(Gw) ≈ lml atol=1e-6
    @test mean(G) ≈ mean(Gw) atol=1e-8
    @test log_ml(G) ≈ log_ml(Gw) atol=1e-7
end

@testset "rank-d sites with scalar offset ≡ OffsetLik wrapper (generic path)" begin
    Random.seed!(11)
    m = 5
    A1 = [0.0 1.0 0.0 0.0 0.0; 0.0 0.0 1.0 0.0 0.0]      # rank-2
    A2 = zeros(2, m); A2[1, 3] = 1.0; A2[2, 4] = 1.0      # rank-2
    ar = reshape([0.0, 0.0, 0.0, 1.0, 0.0], 1, m)         # rank-1
    yv, yv2 = [1.5, -0.5], [0.3, 2.0]
    off = 0.4
    V(η) = 0.5 * sum(abs2, η) + 0.1 * sum(abs2, η)^2
    Q0 = Matrix{Float64}(I, m, m)
    M_off = EPModel(Q0, GaussianEP.AbstractSite[Site(A1, yv, GaussLik(), off),
                                                Site(A2, yv2, ConfineLik(V), -0.7),
                                                Site(ar, 2.0, PoisLikA(0.5), 1.1)])
    M_wrp = EPModel(Q0, GaussianEP.AbstractSite[Site(A1, yv, OffsetLik(GaussLik(), off)),
                                                Site(A2, yv2, OffsetLik(ConfineLik(V), -0.7)),
                                                Site(ar, 2.0, OffsetLik(PoisLikA(0.5), 1.1))])
    kw = (qr=QuadRule(30), maxcycles=300, tol=1e-11, verbose=false)
    G1 = ep(M_off; kw...)
    G2 = ep(M_wrp; kw...)
    @test G1.lastδ < 1e-8 && G2.lastδ < 1e-8
    @test mean(G1) ≈ mean(G2) atol=1e-10
    @test cov(G1) ≈ cov(G2) atol=1e-9
    @test log_ml(G1) ≈ log_ml(G2) atol=1e-9
    x0 = randn(m)
    @test logdensity(M_off, x0) == logdensity(M_wrp, x0)
end

@testset "sparse backend (GMRF sites) with offsets ≡ OffsetLik wrapper" begin
    Random.seed!(31)
    p = 50
    L = spdiagm(-1 => -ones(p - 1), 0 => 2.0 .* ones(p), 1 => -ones(p - 1))
    Q0 = sparse(L + I)                              # sparse prior → SparseState
    off = 0.5 .* randn(p)
    y = Float64.(rand.(Poisson.(exp.(off .+ 0.2 .* randn(p)))))
    ur(i) = sparse([1], [i], [1.0], 1, p)
    M_off = EPModel(Q0, [Site(ur(i), y[i], PoisLik(), off[i]) for i in 1:p])
    M_wrp = EPModel(Q0, [Site(ur(i), y[i], OffsetLik(PoisLik(), off[i])) for i in 1:p])
    kw = (qr=QuadRule(40), maxcycles=200, tol=1e-10, verbose=false)
    G_off = ep(M_off; kw...)
    G_wrp = ep(M_wrp; kw...)
    @test G_off.state isa GaussianEP.SparseState
    @test G_off.lastδ < 1e-8
    @test mean(G_off) ≈ mean(G_wrp) atol=1e-9
    @test var(G_off) ≈ var(G_wrp) atol=1e-9         # Takahashi marginal variances
    @test log_ml(G_off) ≈ log_ml(G_wrp) atol=1e-8
end

@testset "Site(A, y, lik) ≡ offset 0 (bit-identical)" begin
    Random.seed!(5)
    p, n = 4, 20
    X = randn(p, n)
    y = Float64.(rand.(Poisson.(exp.(X' * randn(p)))))
    τ = 0.5
    Q0 = τ * Matrix{Float64}(I, p, p)
    row(i) = reshape(X[:, i], 1, p)
    M1 = EPModel(Q0, [Site(row(i), y[i], PoisLik()) for i in 1:n])
    M2 = EPModel(Q0, [Site(row(i), y[i], PoisLik(), 0.0) for i in 1:n])
    kw = (qr=QuadRule(20), maxcycles=100, tol=1e-10, verbose=false)
    G1 = ep(M1; kw...)
    G2 = ep(M2; kw...)
    @test mean(G1) == mean(G2)
    @test cov(G1) == cov(G2)
    @test log_ml(G1) == log_ml(G2)
    @test G1.Qi == G2.Qi && G1.ri == G2.ri && G1.logz == G2.logz
end
