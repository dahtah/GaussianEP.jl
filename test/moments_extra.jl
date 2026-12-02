# Moment rules: Stein (autodiff) vs direct quadrature vs fine-grid truth,
# and tensor quadrature for rank-2 sites.
@testset "stein_moments" begin
    for (lik, y) in ((Logit(), true), (Logit(), false), (PoisLik(), 2.0))
        m, s2 = 0.3, 0.8
        qr = QuadRule(40)
        z1, _, μ1, Σ1 = GaussianEP.tilted_moments(lik, y, [m], [s2;;], qr, stein=false)
        z2, _, μ2, Σ2 = GaussianEP.tilted_moments(lik, y, [m], [s2;;], qr, stein=true)
        qrf = QuadRule(300)
        zf, _, μf, Σf = GaussianEP.tilted_moments(lik, y, [m], [s2;;], qrf, stein=false)
        @test isapprox(z1, zf, rtol=1e-8)
        @test isapprox(μ1[1], μf[1], atol=1e-5)
        @test isapprox(Σ1[1,1], Σf[1,1], atol=1e-5)
        @test isapprox(z2, zf, rtol=1e-8)
        @test isapprox(μ2[1], μf[1], atol=1e-5)
        @test isapprox(Σ2[1,1], Σf[1,1], atol=1e-5)
    end
end

@testset "tensor_moments_rank2" begin
    # non-Gaussian rank-2 factor: exp(-V(η)) with quartic V
    lik = ConfineLik(η -> 0.5*sum(abs2, η) + 0.1*sum(abs2, η)^2)
    m = [0.2, -0.4]
    S = [0.8 0.1; 0.1 0.5]
    zc, _, μc, Σc = GaussianEP.tilted_moments(lik, nothing, m, S, QuadRule(25))
    zf, _, μf, Σf = GaussianEP.tilted_moments(lik, nothing, m, S, QuadRule(60))
    @test isapprox(zc, zf, rtol=1e-6)
    @test isapprox(μc, μf, atol=1e-5)
    @test isapprox(Σc, Matrix(Σf), atol=1e-5)
end

# Quadratic ("Laplace-style") site moments: moments of the local quadratic
# approximation of the tilted density
using Random, ForwardDiff

@testset "cavity_quadratic_moments_gaussian_exact" begin
    # On Gaussian targets the Taylor expansion at the cavity mean is EXACT
    # (g is exactly quadratic): compare against the analytic tilted moments
    # (err ~1e-15, incl. fractional power)
    for (m, s2, y) in ((0.3, 0.8, 1.2), (-1.5, 2.0, 0.1), (2.0, 0.05, -3.0))
        q = GaussianEP.cavity_quadratic_moments(GaussianEP.GLik(), y, m, s2)
        t = GaussianEP.tilted_moments(GaussianEP.GLik(), y, [m], [s2;;], QuadRule(20))
        @test abs(q.μ[1] - t.μ[1]) < 1e-12
        @test abs(q.Σ[1,1] - t.Σ[1,1]) < 1e-12
        @test abs(q.lz - t.lz) < 1e-12
        @test q.z ≈ exp(q.lz)
        # vector cavity form (GaussLik, rank 1) — same tuple shape as tilted_moments
        qv = GaussianEP.cavity_quadratic_moments(GaussianEP.GaussLik(), [y], [m], [s2;;])
        tv = GaussianEP.tilted_moments(GaussianEP.GaussLik(), [y], [m], [s2;;], QuadRule(20))
        @test qv.μ ≈ q.μ && qv.Σ ≈ q.Σ && qv.lz ≈ q.lz
        @test abs(qv.μ[1] - tv.μ[1]) < 1e-12
        @test abs(qv.Σ[1,1] - tv.Σ[1,1]) < 1e-12
        @test abs(qv.lz - tv.lz) < 1e-12
    end
    # fractional EP (power=α): quadratic approx of f^α is exact on Gaussians
    for α in (0.5, 2.0)
        q = GaussianEP.cavity_quadratic_moments(GaussianEP.GLik(), 1.2, 0.3, 0.8; power=α)
        t = GaussianEP.tilted_moments(GaussianEP.GLik(), 1.2, [0.3], [0.8;;], QuadRule(20), power=α)
        @test abs(q.μ[1] - t.μ[1]) < 1e-12
        @test abs(q.Σ[1,1] - t.Σ[1,1]) < 1e-12
        @test abs(q.lz - t.lz) < 1e-12
    end
    # rank-2 cavity supported, and exact on a Gaussian likelihood (vector obs)
    q2 = GaussianEP.cavity_quadratic_moments(GaussLik(), [0.4, -0.2], [0.1, 0.2], [1.0 0.3; 0.3 2.0])
    t2 = GaussianEP.tilted_moments(GaussLik(), [0.4, -0.2], [0.1, 0.2], [1.0 0.3; 0.3 2.0], QuadRule(20))
    @test abs(q2.lz - t2.lz) < 1e-10
    @test maximum(abs.(q2.μ .- t2.μ)) < 1e-10
    @test maximum(abs.(Matrix(q2.Σ) .- Matrix(t2.Σ))) < 1e-10
end

@testset "cavity_quadratic_moments_structural" begin
    # Taylor expansion AT THE CAVITY MEAN m: for a non-Gaussian likelihood the
    # site natural parameters reduce to the quasi-Newton update
    #   Qi = Qp − Λc = −α·ℓ''(m),   ri = rp − λc = α·ℓ'(m) − α·m·ℓ''(m),
    # and the moments are μ = m + α·ℓ'(m)/Q, Σ = 1/Q with Q = 1/s2 − α·ℓ''(m)
    ld = GaussianEP.log_dens
    for (lik, y, m, s2, α) in ((Logit(), true, 0.3, 0.8, 1.0),
                                (Logit(), false, -0.7, 1.5, 1.0),
                                (Logit(), true, 2.0, 0.3, 0.5),
                                (PoisLik(), 2.0, 0.0, 1.0, 1.0),
                                (PoisLik(), 5.0, 1.0, 0.2, 2.0))
        q = GaussianEP.cavity_quadratic_moments(lik, y, m, s2; power=α)
        ℓ1 = ForwardDiff.derivative(η -> ld(lik, η, y), m)                          # ℓ'(m)
        ℓ2 = ForwardDiff.derivative(η -> ForwardDiff.derivative(ξ -> ld(lik, ξ, y), η), m)  # ℓ''(m)
        Q = 1/s2 - α*ℓ2                       # −g''(m)
        @test q.Σ[1,1] > 0                    # variance clamped positive
        @test q.Σ[1,1] ≈ 1/Q rtol=1e-12
        @test q.μ[1] ≈ m + α*ℓ1/Q atol=1e-12  # μ = m + g'(m)/Q
        Qp = 1/q.Σ[1,1]; rp = Qp*q.μ[1]       # tilted natural params
        Λc = 1/s2; λc = m/s2                  # cavity natural params
        @test Qp - Λc ≈ -α*ℓ2 atol=1e-12      # site precision = −α·∇²log f(m)
        @test rp - λc ≈ α*ℓ1 - α*m*ℓ2 atol=1e-12  # shift involves only ∇log f(m)
        @test isfinite(q.lz) && q.z ≈ exp(q.lz)
    end
    # the same identity through the EP hook site_update (cavity from the state)
    rng = MersenneTwister(3)
    p, n = 4, 12
    X = randn(rng, p, n); yb = rand(rng, n) .> 0.5
    M = glm_model(X, yb, Logit(), 0.1)
    G = EPApprox(M; moments=:quadratic)
    for i in (1, 6, 12)
        cv = GaussianEP.cavity(G, i, 1.0)
        m = cv.m[1]
        dQ, dr, lz = GaussianEP.site_update(G, i, QuadRule(20); moments=:quadratic)
        yi = M.sites[i].y
        ℓ1 = ForwardDiff.derivative(η -> ld(Logit(), η, yi), m)
        ℓ2 = ForwardDiff.derivative(η -> ForwardDiff.derivative(ξ -> ld(Logit(), ξ, yi), η), m)
        @test dQ[1,1] ≈ -ℓ2 atol=1e-12        # Qi = −∇²log fᵢ(m)
        @test dr[1] ≈ ℓ1 - m*ℓ2 atol=1e-12   # ri = ∇log fᵢ(m) − m·∇²log fᵢ(m)
        @test isfinite(lz)
    end
    # rank-2 cavity supported (returns a d×d Σ)
    q2 = GaussianEP.cavity_quadratic_moments(GaussLik(), [0.4, -0.2], [0.1, 0.2], [1.0 0.3; 0.3 2.0])
    @test size(q2.Σ) == (2, 2) && isfinite(q2.lz) && all(isfinite, q2.μ)
end

@testset "ep_moments_quadratic" begin
    rng = MersenneTwister(7)
    # Gaussian GLM: quadratic-mode EP is exact vs the closed-form posterior
    # (the Taylor expansion of a quadratic log-tilted density is exact), the
    # EP log marginal likelihood matches the exact one, and the result agrees
    # with the default (quadrature) EP
    p, n = 4, 30
    X = randn(rng, p, n); y = X'*randn(rng, p) + 0.5*randn(rng, n); τ = 0.5
    M = glm_model(X, y, GaussianEP.GLik(), τ)
    C_th = inv(X*X' + τ*I); m_th = C_th*X*y
    Gq = ep(M; moments=:quadratic, tol=1e-10, verbose=false)
    @test Gq.lastδ < 1e-10
    @test norm(mean(Gq) - m_th) < 1e-10
    @test norm(cov(Gq) - C_th) < 1e-10
    @test abs(log_ml(Gq) - GaussianEP.log_ml_gaussian(Gq, y)) < 1e-8   # log_ml sane
    G0 = ep(M; tol=1e-10, verbose=false)
    @test norm(mean(Gq) - mean(G0)) < 1e-10
    @test abs(log_ml(Gq) - log_ml(G0)) < 1e-8
    # fit! keyword path is identical to ep
    Gf = fit!(EPApprox(M; moments=:quadratic); tol=1e-10, moments=:quadratic, verbose=false)
    @test mean(Gf) ≈ mean(Gq)
    # small logistic GLM: runs and converges, log_ml sane (same ballpark as
    # the quadrature EP); parallel/batch sweeps agree
    p, n = 5, 40
    X = randn(rng, p, n); yb = rand(rng, n) .< 1 ./ (1 .+ exp.(-(X'*randn(rng, p))))
    Ml = glm_model(X, yb, Logit(), 0.1)
    Gs = ep(Ml; moments=:quadratic, maxcycles=200, tol=1e-6, verbose=false)
    @test Gs.lastδ < 1e-6                      # converged
    @test all(isfinite, mean(Gs)) && isfinite(log_ml(Gs))
    Gs0 = ep(Ml; maxcycles=200, tol=1e-6, verbose=false)
    @test abs(log_ml(Gs) - log_ml(Gs0)) < 1.0  # log_ml stays sane on a small GLM
    Gp = ep(Ml; moments=:quadratic, parallel=true, maxcycles=200, tol=1e-6, verbose=false)
    Gb = ep(Ml; moments=:quadratic, batch=8, maxcycles=200, tol=1e-6, verbose=false)
    @test Gp.lastδ < 1e-6 && Gb.lastδ < 1e-6
    @test norm(mean(Gp) - mean(Gs)) < 1e-5
    @test norm(mean(Gb) - mean(Gs)) < 1e-5
    # fractional EP with quadratic moments also runs
    Gpw = ep(Ml; moments=:quadratic, power=0.5, maxcycles=200, tol=1e-6, verbose=false)
    @test all(isfinite, mean(Gpw)) && isfinite(log_ml(Gpw))
    # rank-2 sites are SUPPORTED in this mode (rank-d cavity_quadratic_moments):
    # the gas model runs and stays finite
    Mg = gas_model(4, 2; β=1.0)
    Gq2 = ep(Mg; moments=:quadratic, maxcycles=50, verbose=false)
    @test all(isfinite, mean(Gq2)) && isfinite(log_ml(Gq2))
end
