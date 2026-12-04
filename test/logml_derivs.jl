# Tests for derivatives of log_ml wrt hyperparameters at the EP fixed point
# (src/derivs.jl). Theory (Seeger 2005, pdf/seeger05.pdf): with
#   log_ml = Σᵢ log Cᵢ + Φ(θ) − Φ(θ⁽⁰⁾)   (= logZ(Q,r) − logZ0 + Σ logzᵢ),
# the EP fixed-point conditions make the implicit site-parameter dependence
# drop out of the total derivative ("site parameters can be considered fixed"):
#   d log_ml/dθ = −½ tr((Σ+μμ' − Σ0−μ0μ0') dQ0_eff) + (μ−μ0)' dr0   (base θ)
#               + Σᵢ E_tiltedᵢ[∂θ log fᵢ(η;θ)]                     (site θ)
# with q = N(μ,Σ) the EP approximation, q0 = N(μ0,Σ0) the base measure,
# tiltedᵢ ∝ fᵢ · N(cavityᵢ). VALIDATION here: central finite differences of
# log_ml with warm-started refits (and over a fine warm-started ep_grid θ
# grid) agree with the analytic formulas (rel err target < 1e-5).
using GaussianEP, LinearAlgebra, SparseArrays, Statistics, Random, Test, Distributions, ForwardDiff
const GP = GaussianEP

relerr(a, b) = abs(a - b) / max(abs(b), 1e-300)

# central FD of log_ml under warm-started refit at θ0±h (model map M(θ))
function fd_refit(M, G, θ0, h; kw...)
    Gp = GP.warm_start(M(θ0 + h), G); fit!(Gp; kw...)
    Gm = GP.warm_start(M(θ0 - h), G); fit!(Gm; kw...)
    return (log_ml(Gp) - log_ml(Gm)) / (2h)
end

@testset "logml_derivs: dlog_dens_dθ analytic formulas" begin
    # GLik :σ
    g = GLik(0.5)
    @test GP.dlog_dens_dθ(g, :σ, 1.2, 0.3) == (1.2 - 0.3)^2 / 0.5^3 - 1 / 0.5
    @test_throws ArgumentError GP.dlog_dens_dθ(g, :bogus, 1.0, 0.0)
    # PoisLikA :a
    l = PoisLikA(0.25)
    @test GP.dlog_dens_dθ(l, :a, 0.7, 2.0) == 2.0 / 0.25 - exp(0.7)
    # NonEdgeLik :τ (scalar + vector + η=0 limit 1/τ)
    ne = NonEdgeLik(2.0)
    @test GP.dlog_dens_dθ(ne, :τ, 0.3, false) == 0.09 / expm1(2.0 * 0.09)
    η = [0.3, -0.2]
    @test GP.dlog_dens_dθ(ne, :τ, η, false) == 0.13 / expm1(2.0 * 0.13)
    @test GP.dlog_dens_dθ(ne, :τ, 0.0, false) == 1 / 2.0
    # LaplaceLik :λ (y=nothing → center 0)
    la = LaplaceLik(3.0)
    @test GP.dlog_dens_dθ(la, :λ, -0.4, nothing) == 1 / 3.0 - 0.4
    @test GP.dlog_dens_dθ(la, :λ, 0.4, 1.0) == 1 / 3.0 - abs(0.4 - 1.0)   # y real = center
    # TightConstraintLik :σ scalar + vector
    tc = TightConstraintLik(0.5)
    @test GP.dlog_dens_dθ(tc, :σ, 1.2, 0.3) == (1.2 - 0.3)^2 / 0.5^3 - 1 / 0.5
    @test GP.dlog_dens_dθ(tc, :σ, [1.0, 2.0], [0.0, 1.0]) == (1.0 + 1.0) / 0.5^3 - 2 / 0.5
    # RepulseLik :β = −H(‖η‖)
    r = RepulseLik(2.0, x -> x^2)
    @test GP.dlog_dens_dθ(r, :β, 0.5, nothing) == -0.25
    # site :offset = ∂η log_dens
    s = Site(reshape([1.0, 0.0], 1, 2), 2.0, PoisLik())
    @test GP._dlog_dens_dθ(s, :offset, 0.7) == ForwardDiff.derivative(ξ -> GP.log_dens(PoisLik(), ξ, 2.0), 0.7)
    # SpikeSlabLik / HardSphere analytic site grads vs FD of the closed-form lz
    m1, s2 = 0.4, 0.7
    lz_ss(w, τ2) = logaddexp(log(w) - .5*(m1^2/s2 + log(2π*s2)),
                             log1p(-w) - .5*(m1^2/(s2+τ2) + log(2π*(s2+τ2))))
    ss = SpikeSlabLik(0.6, 4.0)
    h = 1e-7
    @test GP._site_grad_analytic(ss, nothing, [m1], reshape([s2], 1, 1), :w) ≈
          (lz_ss(0.6 + h, 4.0) - lz_ss(0.6 - h, 4.0)) / (2h) rtol=1e-6
    @test GP._site_grad_analytic(ss, nothing, [m1], reshape([s2], 1, 1), :τ2) ≈
          (lz_ss(0.6, 4.0 + h) - lz_ss(0.6, 4.0 - h)) / (2h) rtol=1e-6
    hs = HardSphere(1.5)
    lz_hs(R) = log(GP._normcdf((R - m1)/sqrt(s2)) - GP._normcdf((-R - m1)/sqrt(s2)))
    @test GP._site_grad_analytic(hs, nothing, [m1], reshape([s2], 1, 1), :R) ≈
          (lz_hs(1.5 + h) - lz_hs(1.5 - h)) / (2h) rtol=1e-6
end

@testset "logml_derivs: _tilted_expect quadrature consistency" begin
    # E_tilted[1] == 1, E_tilted[η] == tilted mean, E_tilted[η²] − μ² == tilted var (rank 1)
    lik = PoisLik(); y = 3.0; m1, s2 = 0.2, 0.9
    qr = QuadRule(120)
    @test GP._tilted_expect(η -> 1.0, lik, y, [m1], reshape([s2], 1, 1), qr) ≈ 1.0 atol=1e-12
    tm = GP.tilted_moments(lik, y, [m1], reshape([s2], 1, 1), qr)
    @test GP._tilted_expect(η -> η, lik, y, [m1], reshape([s2], 1, 1), qr) ≈ tm.μ[1] rtol=1e-10
    E2 = GP._tilted_expect(η -> η^2, lik, y, [m1], reshape([s2], 1, 1), qr)
    @test E2 - tm.μ[1]^2 ≈ tm.Σ[1, 1] rtol=1e-9
    # rank 2: E_tilted[1] == 1 and E_tilted[η] == tilted mean (tensor rule)
    ne = NonEdgeLik(1.5)
    m = [0.3, -0.2]; S = [0.5 0.1; 0.1 0.8]
    qr2 = QuadRule(25)
    @test GP._tilted_expect(η -> 1.0, ne, false, m, S, qr2) ≈ 1.0 atol=1e-10
    tm2 = GP.tilted_moments(ne, false, m, S, qr2)   # analytic rule (exact)
    μt = GP._tilted_expect(η -> η, ne, false, m, S, qr2)
    @test μt ≈ tm2.μ rtol=1e-6      # GH25 tensor vs exact analytic: quadrature error ~1e-8
    # with a fine trapezoid tensor rule the quadrature matches the analytic mean tightly
    μt2 = GP._tilted_expect(η -> η, ne, false, m, S, trap_rule(8.0, 161))
    @test μt2 ≈ tm2.μ rtol=1e-9
end

@testset "logml_derivs: API guards + form consistency" begin
    Random.seed!(1)
    p = 4
    M = glm_model(randn(p, 10), rand(10) .< 0.5, Logit(), 1.0)
    G = ep(M; verbose=false)
    @test_throws ArgumentError logml_grad(G)                       # no kwargs given
    @test_throws ArgumentError logml_grad_site(G, 1, :bogus)       # unknown hyperparameter
    @test_throws DimensionMismatch logml_grad(G, zeros(p + 1, p + 1), zeros(p))
    @test_throws DimensionMismatch logml_grad(G, zeros(p, p), zeros(p + 1))
    Qb = Matrix{Float64}(I, p, p)
    @test logml_grad(G, Qb) == logml_grad(G, Qb, zeros(p))
    @test logml_grad_tau(G, Qb) == logml_grad(G, Qb)
    g1 = logml_grad(G; dQ0=Qb, site=[(1, :offset)])
    g2 = logml_grad(G, Qb, zeros(p)) + logml_grad_site(G, 1, :offset)
    @test g1 == g2
    @test logml_grad(G; dr0=ones(p)) == logml_grad(G, zeros(p, p), ones(p))
end

@testset "logml_derivs: Poisson GMRF τ sweep (base, sparse backend)" begin
    Random.seed!(1)
    p = 6
    L = spdiagm(-1 => -ones(p-1), 0 => 2.0 .* ones(p), 1 => -ones(p-1))
    Qt = sparse(1.0 .* L + I)                       # unscaled base; Q0 = τ·Qt
    yv = Float64.([0, 2, 5, 1, 3, 8])
    M(τ) = EPModel(τ .* Qt, [Site(GP._sparse_unit_row(i, p), yv[i], PoisLik()) for i in 1:p])
    τ0 = 1.3
    kw = (tol=1e-12, maxcycles=1000, verbose=false, crit=:strict, robust=:adaptive, qr=QuadRule(60))
    G = ep(M(τ0); kw...)
    @test converged(G)
    fd = fd_refit(M, G, τ0, 1e-5 * τ0; kw...)
    an = logml_grad_tau(G, Qt)
    @printf("  Poisson GMRF τ: FD=%.12f grad=%.12f relerr=%.3e\n", fd, an, relerr(an, fd))
    @test relerr(an, fd) < 1e-7
    @test logml_grad(G; dQ0=Qt) == an
    # naive formula −½ tr(Σ dQ0) + μ'dr0 is NOT the gradient (documented):
    naive = -0.5 * dot(Matrix(cov(G.state)), Matrix(Qt))
    @test relerr(naive, fd) > 1e-2
end

@testset "logml_derivs: logistic GLM τ over a warm-started ep_grid (dense)" begin
    Random.seed!(12)
    p, n = 3, 40
    X = randn(p, n)
    xtrue = [0.8, -1.2, 0.4]
    yv = rand(n) .< (1 ./ (1 .+ exp.(-(X' * xtrue))))
    Qb = Matrix{Float64}(I, p, p)
    sites = [Site(reshape(X[:, i], 1, p), yv[i], Logit()) for i in 1:n]
    τ0 = 0.8
    K = 4
    h = 2e-4 * τ0
    τs = τ0 .+ collect(-K:K) .* h
    r = ep_grid(τs, τ -> τ .* Qb, sites; hp=[:q0_scale], order=:given, verbose=false,
                tol=1e-12, maxcycles=1000, crit=:strict, qr=QuadRule(40))
    @test all(==(:converged), r.status)
    @test r.paths[1] === :fresh && all(==(:q0_scale), r.paths[2:end])
    worst = 0.0
    for j in 2:length(τs)-1
        fd = (r.logml[j+1] - r.logml[j-1]) / (τs[j+1] - τs[j-1])   # central FD over the grid
        Gj = GP.warm_start(EPModel(τs[j] .* Qb, sites), r.G)
        fit!(Gj; tol=1e-12, maxcycles=1000, verbose=false, crit=:strict, qr=QuadRule(40))
        an = logml_grad_tau(Gj, Qb)
        worst = max(worst, relerr(an, fd))
    end
    @printf("  ep_grid logistic τ: worst relerr over interior points = %.3e\n", worst)
    @test worst < 1e-5
end

@testset "logml_derivs: GLM with GLik(σ) — site gradient d log_ml/dσ" begin
    Random.seed!(2)
    p, n = 4, 30
    X = randn(p, n)
    yv = X' * randn(p) + 0.4 .* randn(n)
    σ0 = 0.4
    M(σ) = glm_model(X, yv, GLik(σ), 0.7)
    kw = (tol=1e-12, maxcycles=1000, verbose=false, crit=:strict)
    G = ep(M(σ0); kw...)
    @test converged(G)
    fd = fd_refit(M, G, σ0, 1e-5; kw...)
    an = sum(logml_grad_site(G, i, :σ; qr=QuadRule(60)) for i in 1:GP.nsites(G))
    @printf("  GLik σ: FD=%.12f grad=%.12f relerr=%.3e\n", fd, an, relerr(an, fd))
    @test relerr(an, fd) < 1e-6
    @test logml_grad(G; site=[(i, :σ) for i in 1:GP.nsites(G)], qr=QuadRule(60)) == an
    # GLik: g is quadratic in η and q matches the tilted second moment at the
    # fixed point, so E_q[g] = E_tilted[g] — cross-check via tilted moments
    an_tm = sum(((() -> begin
            s = G.model.sites[i]
            cv = GP.cavity(G, i, 1.0)
            tm = GP.tilted_moments(s.lik, s.y, cv.m .+ s.offset, cv.S, QuadRule(60))
            (tm.Σ[1,1] + (tm.μ[1] - s.y)^2) / s.lik.σ^3 - 1 / s.lik.σ
        end)()) for i in 1:GP.nsites(G))
    @test an_tm ≈ an rtol=1e-10
end

# tiny latent-geometric-graph model (hand-rolled, cf. eval/lgm/lgm_model.jl):
# edges absorbed into Q0 = 2τ·kron(L_A, I_d) + κI, non-edges are NonEdgeLik(τ)
# rank-d sites, gauge pin via TightConstraintLik — τ enters BOTH the base and
# the site likelihoods, so the total gradient is base + Σ sites.
function _tiny_lgm(A, d; τ, κ=12.0)
    n = size(A, 1); m = n * d
    Ao = A - spdiagm(0 => vec(diag(A)))
    L = spdiagm(0 => vec(sum(Ao, dims=2))) - Ao
    Q0 = sparse(2τ .* kron(L, sparse(1.0I, d, d)) .+ (κ + 1e-8) .* sparse(1.0I, m, m))
    r0 = fill(κ / 2, m)
    sites = Vector{GP.AbstractSite}()
    for i in 1:n-1, j in i+1:n
        A[i, j] == 0 || continue
        ii = vcat(1:d, 1:d); jj = vcat((i-1)*d .+ (1:d), (j-1)*d .+ (1:d)); vv = vcat(ones(d), -ones(d))
        push!(sites, Site(sparse(ii, jj, vv, d, m), false, NonEdgeLik(τ)))
    end
    # pin particles 1..d+1 at the affinely independent corners 0, e_1, ..., e_d
    rows = Int[]; cols = Int[]; vals = Float64[]; ypin = Float64[]; rr = 0
    for k in 0:d
        pp = k + 1
        for c in 1:d
            rr += 1
            push!(rows, rr); push!(cols, (pp-1)*d + c); push!(vals, 1.0)
            push!(ypin, k == 0 ? 0.0 : (c == k ? 1.0 : 0.0))
        end
    end
    C = sparse(rows, cols, vals, rr, m)
    push!(sites, Site(C, ypin, TightConstraintLik(1e-3)))
    return EPModel(Q0, sites; r0=r0), 2 .* kron(L, sparse(1.0I, d, d))
end

@testset "logml_derivs: tiny LGM τ — total grad (base + NonEdgeLik sites), d=1 and d=2" begin
    for d in (1, 2)
        Random.seed!(20 + d)
        n = d == 1 ? 5 : 4
        A = zeros(n, n)
        for i in 1:n-1; A[i, i+1] = A[i+1, i] = 1.0; end
        for i in 1:n; A[i, i] = 1.0; end
        τ0 = d == 1 ? 2.0 : 1.5
        M(τ) = _tiny_lgm(A, d; τ=τ)[1]
        dQ0_of(τ) = _tiny_lgm(A, d; τ=τ)[2]        # dQ0/dτ = 2·kron(L_A, I_d)
        kw = (tol=1e-12, maxcycles=3000, verbose=false, crit=:strict, qr=QuadRule(30))
        G = ep(M(τ0); kw...)
        @test converged(G)
        fd = fd_refit(M, G, τ0, 1e-4 * τ0; kw...)
        ne = [i for (i, s) in enumerate(G.model.sites) if s.lik isa NonEdgeLik]
        an = logml_grad(G, dQ0_of(τ0)) + sum(logml_grad_site(G, i, :τ; qr=QuadRule(40)) for i in ne)
        an_kw = logml_grad(G; dQ0=dQ0_of(τ0), site=[(i, :τ) for i in ne], qr=QuadRule(40))
        @printf("  LGM d=%d τ: FD=%.12f grad=%.12f relerr=%.3e (rank-%d non-edge sites: %d)\n",
                d, fd, an, relerr(an, fd), d, length(ne))
        @test an_kw ≈ an rtol=1e-14
        @test relerr(an, fd) < 1e-5
    end
end

@testset "logml_derivs: spike-and-slab lm — analytic site grads w, τ2" begin
    Random.seed!(4)
    p, n = 5, 40
    X = randn(p, n)
    yv = X' * [1.0, -2.0, 0.0, 0.5, 0.0] + 0.3 .* randn(n)
    kw = (tol=1e-12, maxcycles=1000, verbose=false, crit=:strict)
    for (name, θ0, h) in ((:w, 0.6, 1e-5), (:τ2, 4.0, 1e-5))
        M(θ) = name === :w ? spike_slab_lm(X, yv, θ, 4.0, 0.3^2) :
                             spike_slab_lm(X, yv, 0.6, θ, 0.3^2)
        G = ep(M(θ0); kw...)
        @test converged(G)
        fd = fd_refit(M, G, θ0, h; kw...)
        an = sum(logml_grad_site(G, i, name) for i in 1:GP.nsites(G))
        @printf("  spike-slab %s: FD=%.12f grad=%.12f relerr=%.3e\n", name, fd, an, relerr(an, fd))
        @test relerr(an, fd) < 1e-5
    end
end

@testset "logml_derivs: PoisLikA a and site offset (quadrature site grads)" begin
    Random.seed!(5)
    p, n = 3, 25
    X = randn(p, n)
    a0 = 0.5
    yv = Float64.(rand.(Poisson.(a0 .* exp.(X' * [0.5, -1.0, 0.2]))))
    kw = (tol=1e-12, maxcycles=1000, verbose=false, crit=:strict, qr=QuadRule(80), robust=:adaptive)
    M(a) = glm_model(X, yv, PoisLikA(a), 1.0)
    G = ep(M(a0); kw...)
    fd = fd_refit(M, G, a0, 1e-5; kw...)
    an = sum(logml_grad_site(G, i, :a; qr=QuadRule(200)) for i in 1:GP.nsites(G))
    @printf("  PoisLikA a: FD=%.12f grad=%.12f relerr=%.3e\n", fd, an, relerr(an, fd))
    @test relerr(an, fd) < 1e-6
    # offset: Poisson GLM with a shared site offset
    o0 = 0.3
    Mo(o) = EPModel(1.0 .* Matrix{Float64}(I, p, p),
                    [Site(reshape(X[:, i], 1, p), yv[i], PoisLik(), o) for i in 1:n])
    G = ep(Mo(o0); kw...)
    fd = fd_refit(Mo, G, o0, 1e-5; kw...)
    an = sum(logml_grad_site(G, i, :offset; qr=QuadRule(200)) for i in 1:GP.nsites(G))
    @printf("  offset o:  FD=%.12f grad=%.12f relerr=%.3e\n", fd, an, relerr(an, fd))
    @test relerr(an, fd) < 1e-6
end

@testset "logml_derivs: sparse_lm Laplace λ (kinked factor — trap rule)" begin
    Random.seed!(6)
    p, n = 6, 50
    X = randn(p, n)
    yv = X' * [1.0, 0.0, -1.5, 0.0, 0.0, 2.0] + 0.5 .* randn(n)
    λ0 = 2.0
    M(λ) = sparse_lm(X, yv, λ, 0.5^2)
    kw = (tol=1e-12, maxcycles=1000, verbose=false, crit=:strict)
    G = ep(M(λ0); kw...)
    @test converged(G)
    fd = fd_refit(M, G, λ0, 1e-5; kw...)
    an_trap = sum(logml_grad_site(G, i, :λ; qr=trap_rule(8.0, 801)) for i in 1:GP.nsites(G))
    @printf("  Laplace λ: FD=%.12f grad(trap)=%.12f relerr=%.3e\n", fd, an_trap, relerr(an_trap, fd))
    @test relerr(an_trap, fd) < 1e-5
end

@testset "logml_derivs: Ising field — dr0 part of the base gradient" begin
    Random.seed!(8)
    p = 6
    H = spdiagm(-1 => -0.3 .* ones(p-1), 0 => 1.0 .* ones(p), 1 => -0.3 .* ones(p-1))
    f0 = zeros(p); f0[1] = 0.4
    M(f) = ising_model(Matrix(H); field=f)
    kw = (tol=1e-13, maxcycles=2000, verbose=false, crit=:strict)
    G = ep(M(f0); kw...)
    h = 1e-5
    fp = copy(f0); fp[1] += h
    fm = copy(f0); fm[1] -= h
    fd = (log_ml(fit!(GP.warm_start(M(fp), G); kw...)) - log_ml(fit!(GP.warm_start(M(fm), G); kw...))) / (2h)
    e1 = zeros(p); e1[1] = 1.0
    an = logml_grad(G, zeros(p, p), e1)
    @printf("  Ising field: FD=%.12f grad=%.12f relerr=%.3e\n", fd, an, relerr(an, fd))
    @test relerr(an, fd) < 1e-6
    @test logml_grad(G; dr0=e1) == an
end

@testset "logml_derivs: Diagonal Q0 τ sweep on the sparse backend (Diagonal trace route)" begin
    Random.seed!(9)
    p = 8
    d0 = 1.0 .+ collect(0:p-1) .* 0.3
    yv = Float64.([0, 1, 4, 2, 5, 3, 1, 6])
    M(τ) = EPModel(Diagonal(τ .* d0), [Site(GP._sparse_unit_row(i, p), yv[i], PoisLik()) for i in 1:p])
    τ0 = 0.9
    kw = (tol=1e-12, maxcycles=1000, verbose=false, crit=:strict, robust=:adaptive, qr=QuadRule(60))
    G = ep(M(τ0); kw..., backend=:sparse)
    @test G.state isa GP.SparseState
    # FD with warm-started refits on the sparse backend
    Gp = GP.warm_start(M(τ0 + 1e-5), G; backend=:sparse); fit!(Gp; kw...)
    Gm = GP.warm_start(M(τ0 - 1e-5), G; backend=:sparse); fit!(Gm; kw...)
    fd = (log_ml(Gp) - log_ml(Gm)) / 2e-5
    an = logml_grad_tau(G, Diagonal(d0))
    @printf("  Diagonal Q0 τ (sparse): FD=%.12f grad=%.12f relerr=%.3e\n", fd, an, relerr(an, fd))
    @test relerr(an, fd) < 1e-7
end

@testset "logml_derivs: fixed-point theorem — Gaussian model (EP exact): fixed vs refit vs exact" begin
    # On a Gaussian observation model EP is exact and log_ml = log m(y) for
    # any site params at the fixed point; the envelope/fixed-point statement
    # is then exact: d log_ml/dθ = ∂ log_ml/∂θ with site params held fixed
    # equals the total derivative under refit.
    Random.seed!(7)
    p, n = 4, 12
    X = randn(p, n)
    σ = 0.7
    yv = X' * randn(p) + σ .* randn(n)
    τ0 = 1.1
    M(τ) = glm_model(X, yv, GLik(σ), τ)
    kw = (tol=1e-13, maxcycles=1000, verbose=false, crit=:strict)
    G = ep(M(τ0); kw...)
    lml_exact(τ) = -0.5*(n*log(2π) + logdet(Symmetric(X'X/τ + σ^2*I)) + yv'*((X'X/τ + σ^2*I) \ yv))
    @test log_ml(G) ≈ lml_exact(τ0) atol=1e-10
    h = 1e-6
    fd_refit = (log_ml(fit!(GP.warm_start(M(τ0+h), G); kw...)) -
                log_ml(fit!(GP.warm_start(M(τ0-h), G); kw...))) / (2h)
    fd_exact = (lml_exact(τ0+h) - lml_exact(τ0-h)) / (2h)
    # partial with site params held fixed: rebuild state from fixed Qi,ri,
    # recompute per-site logz at the new cavities WITHOUT updating the sites
    function logml_fixed_sites(G, τnew)
        G2 = GP.warm_start(EPModel(τnew .* Matrix{Float64}(I, p, p), G.model.sites), G)
        lz = 0.0
        for i in 1:GP.nsites(G2)
            lz += GP.site_update(G2, i, QuadRule(40)).lz
        end
        return GP.logZ(G2.state) - G2.logZ0 + lz
    end
    fd_fixed = (logml_fixed_sites(G, τ0+h) - logml_fixed_sites(G, τ0-h)) / (2h)
    an = logml_grad_tau(G, Matrix{Float64}(I, p, p))
    @printf("  Gaussian: refit=%.12f exact=%.12f fixed-sites=%.12f logml_grad=%.12f\n",
            fd_refit, fd_exact, fd_fixed, an)
    @test relerr(fd_refit, fd_exact) < 1e-6
    @test relerr(fd_fixed, fd_refit) < 1e-6      # fixed vs refit agree to first order
    @test relerr(an, fd_refit) < 1e-6
end
