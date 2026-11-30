# BinomialLik: first-class binomial (k,n) likelihood — ONE rank-1 site per
# observation (O(1) in n, no expansion into n Bernoulli sites), with the full
# pmf (incl. log C(n,k)) in log_dens, so its log_ml constant is 0.
#
# (a) log_dens equals the full binomial log-pmf (Distributions.Binomial
#     logpdf) for logistic and probit inverse links, incl. edge cases
#     k=0 / k=n and saturated links (p = 0 or 1 in floating point);
# (b) tilted moments go through the generic rank-1 quadrature path: accurate
#     vs a fine trapezoid reference, and O(1) in n (identical allocations for
#     n=5 vs n=500 — the quadrature node count does not depend on n);
# (c) a (k,n) model gives the same posterior mean/cov as the n-Bernoulli
#     expansion of the same data (same invlink), and log_ml differs by exactly
#     Σ log C(nᵢ,kᵢ) — up to the small fixed-point difference between the
#     merged and split factorizations (measured ~4e-5 in (c) below);
# (d) large n=200 runs as 1 site per observation and converges with default
#     settings; with robust=true it matches the exact 1-D posterior
#     (fine trapezoid), which also validates the log_ml constant convention
#     (log C(n,k) included ⇒ no extra constant beyond log Z0).

using Random, Distributions, LogExpFunctions, SpecialFunctions

const log_dens = GaussianEP.log_dens   # not exported
const blogistic = x -> 1/(1+exp(-x))

# n-Bernoulli expansion of the observations (kᵢ,nᵢ) on rows X[:,i], for
# comparison with the single BinomialLik site per observation
function bernoulli_expansion(X, ks, ns, invlink)
    p, nobs = size(X)
    sites = GaussianEP.AbstractSite[]
    for i in 1:nobs
        Arow = reshape(X[:,i], 1, p)
        for _ in 1:ks[i];     push!(sites, Site(Arow, true,  GaussianEP.BernLik(invlink))); end
        for _ in 1:(ns[i]-ks[i]); push!(sites, Site(Arow, false, GaussianEP.BernLik(invlink))); end
    end
    return sites
end

logC(k, n) = loggamma(n+1) - loggamma(k+1) - loggamma(n-k+1)

@testset "BinomialLik: log_dens is the full binomial pmf" begin
    for (k, n) in [(0,1),(1,1),(0,5),(3,5),(5,5),(37,200),(120,200)]
        lik = BinomialLik(blogistic, k, n)
        for η in (-3.0, -0.5, 0.0, 0.7, 2.5)
            @test log_dens(lik, η, nothing) ≈ logpdf(Binomial(n, blogistic(η)), k) atol=1e-12
        end
    end
    # probit inverse link
    for (k, n) in [(2,7),(7,7),(0,7)]
        lik = BinomialLik(η -> cdf(Normal(), η), k, n)
        for η in (-1.0, 0.3, 2.0)
            @test log_dens(lik, η, nothing) ≈ logpdf(Binomial(n, cdf(Normal(), η)), k) atol=1e-12
        end
    end
    # the site's y is unused (k,n are carried by the likelihood)
    lik = BinomialLik(blogistic, 2, 5)
    @test log_dens(lik, 0.3, nothing) == log_dens(lik, 0.3, (2, 5))
    # saturated links: k=0 with p=0 (resp. k=n with p=1) is a finite pmf value,
    # not 0*(-Inf) = NaN; impossible outcomes give -Inf
    @test log_dens(BinomialLik(blogistic, 0, 4), -800.0, nothing) == 0.0    # p underflows to 0, C(4,0)=1
    @test log_dens(BinomialLik(blogistic, 4, 4),  800.0, nothing) == 0.0    # p saturates to 1
    @test log_dens(BinomialLik(blogistic, 2, 4), -800.0, nothing) == -Inf
    @test log_dens(BinomialLik(blogistic, 2, 4),  800.0, nothing) == -Inf
    # constructor validation
    @test_throws ArgumentError BinomialLik(blogistic, 3, 2)
    @test_throws ArgumentError BinomialLik(blogistic, -1, 2)
    @test_throws ArgumentError BinomialLik(blogistic, 1, 0)
end

@testset "BinomialLik: tilted moments via generic rank-1 quadrature, O(1) in n" begin
    lik = BinomialLik(blogistic, 3, 5)
    qr = QuadRule(40)
    m = [0.4]; S = reshape([0.9], 1, 1)
    tm  = tilted_moments(lik, nothing, m, S, qr)
    ref = tilted_moments(lik, nothing, m, S, trap_rule(10.0, 20001))   # fine reference
    @test tm.lz ≈ ref.lz atol=1e-9
    @test tm.μ[1] ≈ ref.μ[1] atol=1e-9
    @test tm.Σ[1,1] ≈ ref.Σ[1,1] atol=1e-9
    # stein path (autodiff through log_dens) agrees on a mild factor
    tms = tilted_moments(lik, nothing, m, S, qr; stein=true)
    @test tms.μ[1] ≈ tm.μ[1] atol=1e-7
    @test tms.Σ[1,1] ≈ tm.Σ[1,1] atol=1e-7
    # O(1) in n: the quadrature loops over qr.x only, so allocations are
    # identical for n=5 and n=500 (warm up first)
    tilted_moments(BinomialLik(blogistic, 3, 5), nothing, m, S, QuadRule(20))
    tilted_moments(BinomialLik(blogistic, 3, 500), nothing, m, S, QuadRule(20))
    a1 = @allocated tilted_moments(BinomialLik(blogistic, 3, 5),   nothing, m, S, QuadRule(20))
    a2 = @allocated tilted_moments(BinomialLik(blogistic, 3, 500), nothing, m, S, QuadRule(20))
    @test a1 == a2
end

@testset "BinomialLik site ≡ n-Bernoulli expansion (same data, same invlink)" begin
    # p=1, three observations (n up to 10), tight settings on both sides
    Random.seed!(3)
    τ = 0.8
    x0s = [1.1, -0.7, 0.9]; ks = [1, 0, 3]; ns = [2, 4, 10]
    X = reshape(x0s, 1, 3)
    Mb = EPModel(τ*Matrix{Float64}(I,1,1), [Site(reshape(X[:,i],1,1), nothing, BinomialLik(blogistic, ks[i], ns[i])) for i in 1:3])
    Me = EPModel(τ*Matrix{Float64}(I,1,1), bernoulli_expansion(X, ks, ns, blogistic))
    @test length(Mb.sites) == 3
    @test length(Me.sites) == sum(ns) == 16      # would be 16 Bernoulli sites
    Gb = ep(Mb, qr=QuadRule(60), tol=1e-13, maxcycles=500, crit=:strict, verbose=false)
    Ge = ep(Me, qr=QuadRule(60), tol=1e-13, maxcycles=500, crit=:strict, verbose=false)
    # EP fixed points of the merged vs split factorization differ slightly
    # (measured ~4e-5 in mean, ~1e-4 in var), but the posteriors agree:
    @test isapprox(mean(Gb), mean(Ge), atol=1e-3)
    @test isapprox(cov(Gb), cov(Ge), atol=1e-3)
    # log_ml differs by exactly Σ log C(nᵢ,kᵢ): log_dens includes the binomial
    # coefficient, so the binomial model needs no constant added back
    @test log_ml(Gb) - log_ml(Ge) ≈ sum(logC.(ks, ns)) atol=1e-3

    # p=4 GLM with tokyo-like n ≤ 2, default ep settings on both sides
    Random.seed!(3)
    p, nobs = 4, 6
    X = randn(p, nobs)
    ks = [0,1,1,0,1,1]; ns = [2,2,1,2,2,1]
    τ = 0.5
    Mb4 = EPModel(τ*Matrix{Float64}(I,p,p), [Site(reshape(X[:,i],1,p), nothing, BinomialLik(blogistic, ks[i], ns[i])) for i in 1:nobs])
    Me4 = EPModel(τ*Matrix{Float64}(I,p,p), bernoulli_expansion(X, ks, ns, blogistic))
    @test length(Mb4.sites) == nobs
    @test length(Me4.sites) == sum(ns)
    Gb4 = ep(Mb4, verbose=false)
    Ge4 = ep(Me4, verbose=false)
    @test isapprox(mean(Gb4), mean(Ge4), atol=1e-2)    # measured diff 1.7e-3
    @test isapprox(cov(Gb4), cov(Ge4), atol=5e-2)      # measured diff 1.1e-2
    @test log_ml(Gb4) - log_ml(Ge4) ≈ sum(logC.(ks, ns)) atol=2e-2   # measured 5.9e-3
end

@testset "BinomialLik large n=200: one site per observation, converges, exact posterior" begin
    # p=3 GLM, three observations with n=200 each: 3 sites, not 600
    Random.seed!(11)
    p, nobs = 3, 3
    X = randn(p, nobs)
    ks = [37, 112, 200]; ns = [200, 200, 200]
    τ = 0.1
    M = EPModel(τ*Matrix{Float64}(I,p,p), [Site(reshape(X[:,i],1,p), nothing, BinomialLik(blogistic, ks[i], ns[i])) for i in 1:nobs])
    @test length(M.sites) == nobs == 3
    G = ep(M, verbose=false)                 # default settings converge
    @test G.lastδ < 1e-6

    # p=1 single observation (k,n)=(37,200): EP is exact for a single site
    # (cavity = prior), so compare against a fine 1-D quadrature of the true
    # posterior — with robust=true (GH under-resolves the peaked factor)
    τ = 0.5; x0 = 1.3; k, n = 37, 200
    M1 = EPModel(τ*Matrix{Float64}(I,1,1), [Site(reshape([x0],1,1), nothing, BinomialLik(blogistic, k, n))])
    @test length(M1.sites) == 1
    f(x) = -0.5*τ*x^2 + log_dens(BinomialLik(blogistic, k, n), x0*x, nothing)
    xs = range(-20, 20, length=400001)
    lw = [f(x) for x in xs]
    lz = logsumexp(lw .+ log(step(xs)))
    w = exp.(lw .+ log(step(xs)) .- lz)
    mx = sum(w .* xs); vx = sum(w .* (xs .- mx).^2)
    logml_exact = lz - 0.5*log(2π/τ)         # log_ml convention: log Z − log Z0
    G1 = ep(M1, verbose=false)
    @test G1.lastδ < 1e-6                    # converges with defaults (1 site)
    G1r = ep(M1, robust=true, verbose=false) # trapezoid fallback resolves the peak
    @test mean(G1r)[1] ≈ mx atol=1e-8
    @test cov(G1r)[1,1] ≈ vx atol=1e-8
    # log C(n,k) is inside log_dens ⇒ the log_ml constant of this likelihood
    # is 0: log_ml matches the exact log evidence up to the log Z0 convention
    @test log_ml(G1r) ≈ logml_exact atol=1e-8
end
