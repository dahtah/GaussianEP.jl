# Tests for the latent-geometric-graph likelihood (src/lgm.jl, application_lgm.md):
#  (i)   NonEdgeLik analytic rank-d tilted moments vs fine tensor quadrature
#  (ii)  log_dens vs log(1 - exp(-tau r^2))
#  (iii) edge-absorption consistency: edges as explicit GLik sites vs absorbed
#        into Q0 = 2 tau kron(L_A, I_d) -> same posterior mean, log_ml shifted
#        by the known per-edge constant (E/2)*log(tau/pi) (d=1)
#  (iv)  tiny end-to-end recovery smoke test (n=25, d=2)
#  (v)   set_lik_hyperpar! :τ hyperparameter setter
using GaussianEP, LinearAlgebra, SparseArrays, Statistics, Random, Test
const GP = GaussianEP

# fine tensor-trapezoid reference for tilted moments of f against N(m, S),
# rank d: eta = m + L z, z on a tensor grid [-L,L]^d, L = chol(S).L
function _lgm_ref_tm(lik, y, m, S; L::Real=12.0, N::Int=801, power::Float64=1.0)
    d = length(m)
    C = cholesky(Symmetric(Matrix(S))).L
    xs = range(-L, L, N)
    h = step(xs)
    tw = [0.5; ones(N - 2); 0.5] * h
    z = 0.0
    E1 = zeros(d)
    E2 = zeros(d, d)
    if d == 1
        for i in 1:N
            η = m[1] + C[1, 1] * xs[i]
            a = exp(-0.5 * xs[i]^2 + power * GP.log_dens(lik, η, y)) * tw[i]
            z += a; E1[1] += a * η; E2[1, 1] += a * η^2
        end
    elseif d == 2
        for i in 1:N, j in 1:N
            zz = (xs[i], xs[j])
            η = m .+ C * [zz[1], zz[2]]
            a = exp(-0.5 * (zz[1]^2 + zz[2]^2) + power * GP.log_dens(lik, η, y)) * tw[i] * tw[j]
            z += a; E1 .+= a .* η; E2 .+= a * (η * η')
        end
    else
        for i in 1:N, j in 1:N, k in 1:N
            z1, z2, z3 = xs[i], xs[j], xs[k]
            η = m .+ C * [z1, z2, z3]
            a = exp(-0.5 * (z1^2 + z2^2 + z3^2) + power * GP.log_dens(lik, η, y)) * tw[i] * tw[j] * tw[k]
            z += a; E1 .+= a .* η; E2 .+= a * (η * η')
        end
    end
    z /= (2π)^(d / 2); E1 ./= (2π)^(d / 2); E2 ./= (2π)^(d / 2)
    μ = E1 ./ z
    Σ = E2 ./ z .- μ * μ'
    return (z=z, lz=log(z), μ=μ, Σ=Σ)
end

@testset "lgm: NonEdgeLik log_dens" begin
    for τ in (0.5, 2.0, 8.0), r in (0.0, 0.3, 1.5, 3.0)
        ld = GP.log_dens(NonEdgeLik(τ), r, false)
        # expm1 form is the accurate one; compare with tolerance (== fails by 1 ulp)
        @test ld == (r == 0.0 ? -Inf : log(-expm1(-τ * r^2)))
        @test isapprox(ld, r == 0.0 ? -Inf : log(1 - exp(-τ * r^2)), atol=1e-14)
        η = [0.3, -0.2, 0.7][1:min(3, 2 + (τ > 1))]  # d=2 vector
        @test GP.log_dens(NonEdgeLik(τ), η, false) ≈ log(1 - exp(-τ * dot(η, η)))
        η3 = [0.3, -0.2, 0.7]
        @test GP.log_dens(NonEdgeLik(τ), η3, true) ≈ log(-expm1(-τ * dot(η3, η3)))
    end
    @test GP.log_dens(NonEdgeLik(2.0), 0.0, false) == -Inf   # f(0) = 0
end

@testset "lgm: analytic tilted moments vs fine tensor trapezoid (d=1,2,3)" begin
    qr = QuadRule(30)
    rng = MersenneTwister(42)
    # reference grid sizes per rank (validated: errors ≤ 1e-11 at these N)
    Ns(d) = d == 1 ? 40001 : (d == 2 ? 1201 : 251)
    for d in 1:3, τ in (0.5, 2.0, 8.0), t in 1:(d == 3 ? 2 : 3)
        m = randn(rng, d) .* 0.8
        B = randn(rng, d, d)
        S = Symmetric(Matrix(B * B' + 0.3 * I))
        lik = NonEdgeLik(τ)
        tm = GP.tilted_moments(lik, false, m, S, qr)                 # analytic rule
        rr = _lgm_ref_tm(lik, false, m, S; L=10.0, N=Ns(d))           # fine tensor trapezoid
        @test isapprox(tm.lz, rr.lz, atol=1e-8)
        @test isapprox(tm.z, rr.z, rtol=1e-8)
        @test isapprox(tm.μ, rr.μ, atol=1e-8)
        @test isapprox(tm.Σ, rr.Σ, atol=1e-8)
    end
    # degenerate cavity (concentrated at the origin, Z = 1-w tiny): the
    # analytic rule must fall back to the generic path and stay accurate
    lik = NonEdgeLik(1.0)
    m = zeros(2)
    S = 1e-9 * Matrix{Float64}(I, 2, 2)
    @test GP._noneedge_analytic(lik, m, S) === nothing            # Z < 1e-8 → nothing
    tm = GP.tilted_moments(lik, false, m, S, qr)                   # → generic quadrature
    rr = _lgm_ref_tm(lik, false, m, S; L=12.0, N=601)
    @test isfinite(tm.lz) && tm.lz < 0
    @test isapprox(tm.lz, rr.lz, atol=1e-6)
    @test isapprox(tm.μ, rr.μ, atol=1e-6)
    @test isapprox(tm.Σ, rr.Σ, atol=1e-6)
    # power ≠ 1 has no closed form: tilted_moments must route to the generic
    # path (identical result), and in d=1 match a fine trapezoid of f^0.5
    lik2 = NonEdgeLik(2.0)
    m2 = [0.4, -0.3]
    S2 = Symmetric(Matrix([0.8 0.1; 0.1 0.5]))
    tf = GP.tilted_moments(lik2, false, m2, S2, qr, power=0.5)
    gf = GP._tilted_quad(Val(2), lik2, false, m2, S2, qr, false, 0.5)
    @test tf.lz == gf.lz && tf.μ == gf.μ && tf.Σ == gf.Σ          # same generic path
    m1 = 0.35; s2 = 0.9
    # f^0.5 has a √-kink at 0 (GH under-resolves it): use a fine trapezoid rule
    # as qr so the generic path itself is accurate, and check against the
    # independent fine trapezoid reference
    qrt = trap_rule(12.0, 200001)
    tf1 = GP.tilted_moments(lik2, false, [m1], [s2;;], qrt, power=0.5)
    r1 = _lgm_ref_tm(lik2, false, [m1], [s2;;]; L=12.0, N=200001, power=0.5)
    @test isapprox(tf1.lz, r1.lz, atol=1e-7)
    @test isapprox(tf1.μ[1], r1.μ[1], atol=1e-7)
    @test isapprox(tf1.Σ[1, 1], r1.Σ[1, 1], atol=1e-6)
end

@testset "lgm: edge absorption consistency (explicit GLik edge sites vs Q0)" begin
    # small connected graph, d = 1
    n, d, τ = 5, 1, 3.0
    include(joinpath(@__DIR__, "..", "eval", "lgm", "gen_graph.jl"))
    include(joinpath(@__DIR__, "..", "eval", "lgm", "model_lgm.jl"))
    X, A = lgm_graph(n, d; tau=τ, seed=2)
    st = bfs_stats(A)
    @test st.ncomp == 1
    E = st.nedges
    m = n * d
    L = graph_laplacian(A)
    fix = (1, 2)
    C = pin_constraints(fix, d, n)
    # (a) absorbed: Q0 = 2 tau kron(L, I) + κ I (+ confinement mean in r0);
    #     no sites remain (purely Gaussian target, Q0 PD → EP exact)
    κ = 12.0
    Q0a = lgm_base_Q0(A, d, τ)                     # 2τ kron(L,I) + κI + ridge
    r0 = lgm_r0(A, d)                              # κ/2 per coordinate
    sites_a = GP.AbstractSite[]
    Ma = EPModel(Q0a, sites_a; r0=r0)
    # (b) explicit edges: Q0 = κ I only, each edge an exact GLik site
    #     N(0; η, 1/(2τ)) — log_dens = -tau η² + .5 log(tau/pi) (d=1)
    σe = 1 / sqrt(2τ)
    sites_b = GP.AbstractSite[]
    for i in 1:n-1, j in i+1:n
        A[i, j] != 0 && push!(sites_b, Site(diff_block(i, j, d, m), 0.0, GP.GLik(σe)))
    end
    Q0b = sparse((κ + 1e-8) * Matrix{Float64}(I, m, m))
    Mb = EPModel(Q0b, sites_b; r0=r0)
    Ga = ep(Ma; backend=:dense, maxcycles=500, tol=1e-11, crit=:rel, verbose=false)
    Gb = ep(Mb; backend=:dense, maxcycles=500, tol=1e-11, crit=:rel, verbose=false)
    @test Ga.status === :converged && Gb.status === :converged
    # same posterior (Gaussian edge factors are represented exactly by EP):
    @test isapprox(mean(Ga), mean(Gb), atol=1e-6)
    # log_ml differs by the known constant: per edge the GLik site carries the
    # N(0; η, 1/(2τ)) normalization (τ/π)^{1/2} vs the unnormalized exp(-τη²)
    # absorbed into Q0, plus the base-partition difference logZ0a - logZ0b
    # (package convention):  log_ml(Gb) - log_ml(Ga) = (E/2)log(τ/π) + logZ0a - logZ0b
    @test isapprox(log_ml(Gb) - log_ml(Ga),
                   (E / 2) * log(τ / π) + Ga.logZ0 - Gb.logZ0, atol=1e-8)
end

@testset "lgm: tiny end-to-end recovery (n=25, d=2)" begin
    include(joinpath(@__DIR__, "..", "eval", "lgm", "gen_graph.jl"))
    include(joinpath(@__DIR__, "..", "eval", "lgm", "model_lgm.jl"))
    n, d, τ = 25, 2, 15.0
    X, A = lgm_graph(n, d; tau=τ, seed=5)
    st = bfs_stats(A)
    @test st.ncomp == 1
    M = build_lgm_model(A, d; tau=τ, fix=:spectral)   # d+1 far points pinned at corners
    G = ep(M; backend=:dense, robust=:adaptive, maxcycles=150, tol=1e-8, crit=:rel, verbose=false)
    @test all(isfinite, mean(G))
    Xhat = Matrix(reshape(mean(G), d, n)')
    _, rms, _, _ = procrustes_align(Xhat, X)
    @printf("lgm smoke: n=%d d=%d tau=%.1f nedges=%d status=%s δ=%.2e log_ml=%.3f RMS=%.4f (1/sqrt(n)=%.4f)\n",
            n, d, τ, st.nedges, G.status, G.lastδ, log_ml(G), rms, 1 / sqrt(n))
    @test rms < 0.6          # loose: expect O(1/sqrt(n)) = 0.2
    @test rms < 3 * 1 / sqrt(n) + 0.1
end

@testset "lgm: set_lik_hyperpar! :τ setter and _is_pmf" begin
    l = NonEdgeLik(1.0)
    @test l.tau == 1.0
    set_lik_hyperpar!(l, :τ, 2.5)
    @test l.tau == 2.5
    @test_throws ArgumentError set_lik_hyperpar!(l, :τ, 0.0)
    @test_throws ArgumentError set_lik_hyperpar!(l, :τ, -1.0)
    @test_throws ArgumentError NonEdgeLik(0.0)
    @test GP._is_pmf(l)                      # proper pmf factor → log_ml ≤ 0 bound
    @test GP._has_analytic_rule(l, 1.0)
    @test !GP._has_analytic_rule(l, 0.5)     # fractional power → generic path
end
