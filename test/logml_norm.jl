# log_ml normalization convention (status.md TODO "log_ml constant bookkeeping"):
# normalization constants live INSIDE log_dens — there is NO side channel.
# log_ml(G) = logZ(Q,r) - logZ0 + Σ logzᵢ is the EP evidence of the model AS
# WRITTEN; the built-in observation likelihoods are fully normalized inside
# log_dens, so for models built from them log_ml(G) = log m(y). A custom
# deliberately-unnormalized likelihood tracks its own constant (the user adds it).
#
# (i)  Gaussian model with known σ built UNSCALED, glm_model(X, y, GLik(σ), τ):
#      log_ml(G) matches the exact Gaussian log evidence to machine precision
#      (EP is exact on Gaussian targets).
# (ii) logdensity(M, x) contains the full -log σ - ½log(2π) terms, so
#      logdensity(M, x) - logZ0 - log_ml(G) is the normalized log posterior.
# (iii) GLik() log_dens is bit-identical to the old unit-variance formula.
# (iv) custom unnormalized likelihood: log_ml excludes its constant.
# (v)  the old scaled-site convention glm_model(X./σ, y./σ, GLik(), τ) describes
#      the SAME model: same EP fixed point, log_ml differs by exactly n·log σ
#      (the constant moved into log_dens).

using Random
using GaussianEP
using LinearAlgebra
using Test

@testset "GLik(σ): normalized N(y;η,σ²) log-density on unscaled η; GLik() bit-identical" begin
    σ = 2.5
    for f in (-3.1, -0.2, 0.0, 0.7, 2.9), y in (-1.2, 0.0, 4.5)
        # GLik() bit-identical to the old unit-variance formula
        @test GaussianEP.log_dens(GaussianEP.GLik(), f, y) == -.5*(f-y)^2 - .5*log(2π)
        # GLik(σ) = full N(y; f, σ²) log-density
        @test GaussianEP.log_dens(GaussianEP.GLik(σ), f, y) ==
              -.5*((f-y)/σ)^2 - log(σ) - .5*log(2π)
    end
end

@testset "Gaussian model with known σ, unscaled sites: log_ml = exact Gaussian evidence" begin
    rng = MersenneTwister(7)
    p, n = 3, 8
    X = randn(rng, p, n)
    β = randn(rng, p)
    σ = 0.7
    y = X' * β + σ * randn(rng, n)
    τ = 0.4
    M = glm_model(X, y, GaussianEP.GLik(σ), τ)     # unscaled X, y
    G = ep(M; qr=QuadRule(40), maxcycles=100, tol=1e-12, crit=:strict, verbose=false)
    # exact evidence: y ~ N(0, X' (τI)⁻¹ X + σ² I)   (X is p×n)
    C = X' * (Matrix{Float64}(I, p, p) / τ) * X + σ^2 * I
    logml_ex = -0.5*n*log(2π) - 0.5*logdet(Symmetric(C)) - 0.5*dot(y, C \ y)
    @test abs(log_ml(G) - logml_ex) < 1e-10
    # same via the σ-aware debugging helper log_ml_gaussian
    @test abs(log_ml(G) - GaussianEP.log_ml_gaussian(G, y)) < 1e-10
    # exact posterior moments (EP is exact on Gaussian targets)
    Q0 = τ * Matrix{Float64}(I, p, p)
    Qs = Q0 + (X * X') / σ^2
    rs = (X * y) / σ^2
    @test norm(mean(G) - Qs \ rs) < 1e-10
    @test norm(cov(G) - inv(Symmetric(Qs))) < 1e-8
end

@testset "logdensity(M,x) includes the -log σ - ½log(2π) terms" begin
    rng = MersenneTwister(13)
    p, n = 3, 6
    X = randn(rng, p, n)
    y = randn(rng, n)
    σ, τ = 1.9, 0.5
    M = glm_model(X, y, GaussianEP.GLik(σ), τ)
    G = ep(M; qr=QuadRule(40), maxcycles=100, tol=1e-12, crit=:strict, verbose=false)
    Q0 = τ * Matrix{Float64}(I, p, p)
    Qs = Q0 + (X * X') / σ^2
    rs = (X * y) / σ^2
    μ = Qs \ rs
    Σ = inv(Symmetric(Qs))
    logZ0 = 0.5 * (p*log(2π) - logdet(Symmetric(Q0)))
    for x in (μ, μ .+ 0.3, randn(rng, p))
        η = X' * x
        # full model log-density by hand: unnormalized base + normalized sites
        manual = -0.5*dot(x, Q0*x) + sum(@. -.5*((η - y)/σ)^2 - log(σ) - .5*log(2π))
        @test abs(logdensity(M, x) - manual) < 1e-12
        # logdensity(M,x) - logZ0 = normalized joint log p(x,y), and
        # logdensity(M,x) - logZ0 - log_ml(G) = normalized log posterior N(x; μ, Σ)
        logpost = -0.5*dot(x .- μ, Qs*(x .- μ)) - 0.5*logdet(Symmetric(Σ)) - 0.5*p*log(2π)
        @test abs((logdensity(M, x) - logZ0 - log_ml(G)) - logpost) < 1e-8
    end
end

# deliberately UNNORMALIZED Gaussian factor: missing the -½log(2π) per site.
# The user tracks that constant; log_ml reports the evidence of the model as written.
struct UnnormGaussLik <: GaussianEP.Likelihood end
GaussianEP.log_dens(::UnnormGaussLik, η, y) = -.5*(η - y)^2

@testset "unnormalized custom likelihood: log_ml is the evidence of the model as written" begin
    rng = MersenneTwister(21)
    p, n = 3, 7
    X = randn(rng, p, n)
    y = randn(rng, n)
    τ = 0.6
    M = glm_model(X, y, UnnormGaussLik(), τ)
    G = ep(M; qr=QuadRule(40), maxcycles=100, tol=1e-12, crit=:strict, verbose=false)
    # raw form: nothing added on top of logZ - logZ0 + Σ logzᵢ
    @test log_ml(G) == GaussianEP.logZ(G.state) - G.logZ0 + sum(G.logz)
    # exact evidence of the model AS WRITTEN: ∏ exp(-½(η-y)²) = (2π)^{n/2} ∏ N(yᵢ;η,1),
    # so log m_as_written = logpdf(N(y; 0, X'Q0⁻¹X + I)) + (n/2)·log(2π)
    Q0 = τ * Matrix{Float64}(I, p, p)
    C = X' * (Q0 \ X) + I
    logml_written = -0.5*logdet(Symmetric(C)) - 0.5*dot(y, C \ y)
    @test abs(log_ml(G) - logml_written) < 1e-10
    # the fully normalized log m(y) would be log_ml(G) - (n/2)·log(2π):
    # that constant is the user's to add (log_dens lacks it by design here)
end

@testset "scaled-site convention ≡ unscaled GLik(σ): same fixed point, log_ml differs by n·log σ" begin
    rng = MersenneTwister(31)
    p, n = 3, 6
    X = randn(rng, p, n)
    y = randn(rng, n)
    σ, τ = 0.8, 0.5
    G1 = ep(glm_model(X, y, GaussianEP.GLik(σ), τ); qr=QuadRule(40), maxcycles=100, tol=1e-12, crit=:strict, verbose=false)
    G2 = ep(glm_model(X ./ σ, y ./ σ, GaussianEP.GLik(), τ); qr=QuadRule(40), maxcycles=100, tol=1e-12, crit=:strict, verbose=false)
    @test norm(mean(G1) - mean(G2)) < 1e-9
    @test norm(cov(G1) - cov(G2)) < 1e-8
    # same model: m₁(y) = σ⁻ⁿ m₂(y/σ) — the constant moved into log_dens
    @test abs((log_ml(G1) - log_ml(G2)) + n*log(σ)) < 1e-9
end
