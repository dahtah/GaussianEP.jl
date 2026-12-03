# Approximate leave-one-out (LOO) from an EP fixed point via cavity
# distributions (src/loo.jl): per-site log Z_i = log ∫ f_i(A_i x + off_i)
# q_{-i}(x) dx ≈ log p(y_i | y_{-i}) is stored in G.logZi by the EP sweeps
# (the tilted log-normalizer lzt against the full power=1 cavity) and exposed
# as loo_logp / loo_pred / loo_elpd / loo_loss.
#
# Validation: (i) Gaussian model (rank-1 GLik + rank-2 GaussLik sites) — EP is
# exact there, so loo_logp must match the exact conjugate LOO log predictive
# to roundoff, for any power (incl. the rank-d storage path and fractional EP);
# (ii) tiny dense logistic GLM (n=12, p=3) — loo_logp vs EXACT LOO by refitting
# EP on each leave-one-out subset (max abs error reported in LOO.md), plus the
# 0/1 LOO loss vs the refits; (iii) small 1D Poisson GMRF vs refits; (iv) the
# stored values agree with a from-scratch recomputation from the fixed-point
# cavities, across sweep modes (sequential / parallel / batch) and backends
# (dense / cholesky / sparse), and under robust=:adaptive.

using Random
using GaussianEP: cavity, nsites, _rowvec, Σa

# LOO logp recomputed from the fixed point: full cavity (power=1) per site +
# tilted log-normalizer through the public tilted_moments path
function _loo_recompute(G, qr)
    n = nsites(G)
    lz = Vector{Float64}(undef, n)
    for i in 1:n
        s = G.model.sites[i]
        cv = cavity(G, i, 1.0)
        tm = tilted_moments(s.lik, s.y, cv.m .+ s.offset, cv.S, qr)
        lz[i] = tm.lz
    end
    return lz
end

# EXACT LOO reference: refit EP on the leave-one-out model (site i dropped),
# then log Z_i = log ∫ f_i(η) N(η; marginal of q_{-i}) dη by a fine trap rule
function _loo_refit(M; qrfit=QuadRule(40), qrref=trap_rule(8.0, 3201), tol=1e-11)
    n = nsites(M)
    out = Vector{Float64}(undef, n)
    for i in 1:n
        sites = [M.sites[j] for j in 1:n if j != i]
        M2 = EPModel(M.Q0, sites; r0=M.r0)
        G2 = ep(M2; qr=qrfit, tol=tol, maxcycles=300, crit=:strict, verbose=false)
        s = M.sites[i]
        a = _rowvec(s.A)
        m = dot(a, mean(G2)) + s.offset
        s2 = dot(a, Σa(G2.state, a))
        tm = tilted_moments(s.lik, s.y, [m], reshape([s2], 1, 1), qrref)
        out[i] = tm.lz
    end
    return out
end

# tiny dense logistic GLM used in several testsets (X is p×n)
function _logistic_glm(seed)
    rng = MersenneTwister(seed)
    p, n = 3, 12
    X = randn(rng, p, n)
    β = [0.8, -1.2, 0.5]
    y = [rand(rng) < 1/(1+exp(-X[:,i]'β)) for i in 1:n]
    return glm_model(X, y, Logit(), 0.5)
end

@testset "loo API basics + storage (logistic GLM)" begin
    M = _logistic_glm(11)
    G = ep(M; qr=QuadRule(40), tol=1e-11, maxcycles=300, crit=:strict, verbose=false)
    @test converged(G)
    lp = loo_logp(G)
    @test lp isa Vector{Float64}
    @test length(lp) == nsites(G) == 12
    # pmf sites (Logit): Z_i = P(y_i|y_{-i}) ≤ 1 → log ≤ 0
    @test all(x -> x <= 0.0, lp)
    @test all(isfinite, lp)
    # stored per-site values = recomputation from the fixed-point cavities
    @test maximum(abs.(lp .- _loo_recompute(G, QuadRule(40)))) < 1e-8
    # loo_pred = exp(loo_logp), clamped to [0,1] for pmf sites
    pr = loo_pred(G)
    @test pr isa Vector{Float64}
    @test all(x -> 0.0 <= x <= 1.0, pr)
    @test maximum(abs.(pr .- exp.(lp))) < 1e-15
    # elpd = sum of logp
    @test loo_elpd(G) == sum(lp)
    # loo_loss = mean over sites of E_{cavity}[L(η, y)] via quadrature:
    # generic callable sees the linear predictor η (vector) and y
    # (on this logistic GLM: E[η^2] = m_i^2 + s_i^2 per site, computable exactly)
    l2 = loo_loss(G, (η, y) -> η^2)   # rank-1: η is the scalar linear predictor
    m2 = [begin
        mm, SS = GaussianEP.cavity(G, i, 1.0)
        mm[1]^2 + SS[1, 1]
    end for i in 1:nsites(G)]
    @test l2 ≈ mean(m2) rtol=1e-10
    # LogLoss via quadrature = mean E[-log p(y|η)] ≥ -elpd/n (Jensen)
    ll = loo_loss(G, LogLoss())
    @test isfinite(ll)
    @test ll >= -loo_elpd(G)/nsites(G) - 1e-12
    # ZeroOneLoss (hard 0/1) is in [0,1] and ≥ the soft 1 - Z_i on average is
    # NOT required — just check it is a valid rate here (well-specified model)
    l01 = loo_loss(G, ZeroOneLoss())
    @test 0.0 <= l01 <= 1.0
    # unfitted G throws
    Gu = EPApprox(M; qr=QuadRule(20))
    @test_throws ArgumentError loo_logp(Gu)
    @test_throws ArgumentError loo_pred(Gu)
    @test_throws ArgumentError loo_loss(Gu, LogLoss())
    # warm_start transplants logZi
    G2 = warm_start(M, G)
    @test loo_logp(G2) == lp
end

@testset "loo_logp vs exact LOO refits — logistic GLM (n=12, p=3)" begin
    for seed in (11, 23)
        M = _logistic_glm(seed)
        G = ep(M; qr=QuadRule(40), tol=1e-11, maxcycles=300, crit=:strict, verbose=false)
        lp = loo_logp(G)
        ref = _loo_refit(M)                      # exact LOO: EP refit per site
        err = maximum(abs.(lp .- ref))
        @test err < 0.06                          # measured: 0.042 (seed 11), 0.021 (seed 23)
        @test maximum(abs.(loo_pred(G) .- exp.(ref))) < 0.02   # measured 0.0095
        # hard 0/1 LOO loss (quadrature against the cavity) vs the refits:
        # refit predicts ŷ=1 iff Z_i = p(y_i|y_-i) ≥ 0.5, error 1[ŷ≠y_i]
        l01 = loo_loss(G, ZeroOneLoss())
        l01_ref = mean(1 .- (exp.(ref) .>= 0.5))
        @test abs(l01 - l01_ref) < 0.15           # step loss: EP approx error is larger
        @test abs(loo_elpd(G) - sum(ref)) < 0.1   # measured 0.066 (seed 11)
    end
end

@testset "loo on a Gaussian model is exact (rank-1 GLik + rank-2 GaussLik sites)" begin
    # EP is exact on Gaussian targets, so the cavity of site i IS the exact
    # posterior without i and log Z_i is the exact conjugate LOO log predictive
    # N(y_i; A_i μ_{-i}, A_i Σ_{-i} A_i' + I) — any rank, any power.
    rng = MersenneTwister(3)
    m = 4; τ = 0.5
    Q0 = τ*Matrix{Float64}(I, m, m)
    sites = GaussianEP.AbstractSite[]
    for _ in 1:3
        A = randn(rng, 2, m); yy = randn(rng, 2)
        push!(sites, Site(A, yy, GaussLik()))
    end
    X = randn(rng, 3, 4); y1 = randn(rng, 4)
    for i in 1:4
        A = zeros(1, m); A[1, 1:3] .= X[:,i]
        push!(sites, Site(A, y1[i], GLik()))
    end
    M = EPModel(Q0, sites)
    n = nsites(M)
    # exact conjugate LOO per site
    ref = Vector{Float64}(undef, n)
    for i in 1:n
        s = M.sites[i]
        Qm = Matrix{Float64}(Q0); rm = zeros(m)
        for j in 1:n
            j == i && continue
            sj = M.sites[j]
            Aj = Matrix{Float64}(sj.A); Qm .+= Aj'Aj
            yj = sj.y isa AbstractVector ? Vector{Float64}(sj.y) : [Float64(sj.y)]
            rm .+= Aj'yj
        end
        Σm = inv(Symmetric(Qm)); μm = Σm*rm
        A = Matrix{Float64}(s.A); d = size(A, 1)
        yv = s.y isa AbstractVector ? Vector{Float64}(s.y) : [Float64(s.y)]
        C = A*Σm*A' + I
        ref[i] = -0.5*d*log(2π) - 0.5*logdet(Symmetric(C)) - 0.5*dot(yv - A*μm, C\(yv - A*μm))
    end
    for power in (1.0, 0.5)
        G = ep(M; qr=QuadRule(20), tol=1e-12, maxcycles=300, crit=:strict, power=power, verbose=false)
        @test converged(G)
        # measured: 8.9e-16 (power=1), 7.1e-13 (power=0.5) — covers the rank-d store
        @test maximum(abs.(loo_logp(G) .- ref)) < 1e-8
        # loo_loss on a Gaussian model is exact too: E_{q_{-i}}[(η-y)'(η-y)] for
        # the GaussLik sites = tr(S_i) + ||m_i + off_i - y_i||² (cavity = exact
        # LOO posterior here), and for GLik sites (η-y)² = (m-y)² + s²
        lsq = loo_loss(G, (η, y) -> sum(abs2, η .- (y isa AbstractVector ? y : [y])))
        ref2 = 0.0
        for i in 1:n
            mm, SS = GaussianEP.cavity(G, i, 1.0)
            s = M.sites[i]
            yv = s.y isa AbstractVector ? Vector{Float64}(s.y) : [Float64(s.y)]
            ref2 += sum(abs2, mm .+ s.offset .- yv) + tr(SS)
        end
        @test lsq ≈ ref2 / n rtol=1e-8
    end
end

@testset "loo stored across sweep modes and backends" begin
    M = _logistic_glm(11)
    G = ep(M; qr=QuadRule(40), tol=1e-11, maxcycles=300, crit=:strict, verbose=false)
    lp = loo_logp(G)
    for kw in (Dict(:parallel=>true), Dict(:batch=>4), Dict(:backend=>:cholesky))
        Gk = ep(M; qr=QuadRule(40), tol=1e-11, maxcycles=300, crit=:strict, verbose=false, kw...)
        @test converged(Gk)
        @test maximum(abs.(loo_logp(Gk) .- lp)) < 1e-8   # measured ≤ 2.2e-12
    end
end

@testset "loo under power= and robust=:adaptive" begin
    M = _logistic_glm(11)
    G = ep(M; qr=QuadRule(40), tol=1e-11, maxcycles=300, crit=:strict, verbose=false)
    lp = loo_logp(G)
    ref = _loo_refit(M)
    # fractional EP: log Z_i is stored against the FULL (power=1) cavity, so it
    # stays close to the power=1 LOO (same target) and to the refits
    G05 = ep(M; qr=QuadRule(40), tol=1e-11, maxcycles=300, crit=:strict, power=0.5, verbose=false)
    @test converged(G05)
    lp05 = loo_logp(G05)
    @test all(isfinite, lp05)
    @test maximum(abs.(lp05 .- lp)) < 0.02               # measured 3.1e-3
    @test maximum(abs.(lp05 .- ref)) < 0.06              # measured 0.045
    # robust=:adaptive: at the fixed point the detector does not fire, so the
    # stored lz (from the best computation) matches the plain fit
    Ga = ep(M; qr=QuadRule(40), tol=1e-11, maxcycles=300, crit=:strict, robust=:adaptive, verbose=false)
    @test converged(Ga)
    @test maximum(abs.(loo_logp(Ga) .- lp)) < 1e-8       # measured 0.0
end

@testset "loo_logp vs exact LOO refits — 1D Poisson GMRF" begin
    rng = MersenneTwister(7)
    p = 10
    y = Int.(rand(rng, 0:6, p))
    M = gmrf_1d(y, PoisLik(); ρ=1.0)          # sparse backend (SparseState)
    G = ep(M; qr=QuadRule(40), tol=1e-11, maxcycles=300, crit=:strict, verbose=false)
    @test converged(G)
    lp = loo_logp(G)
    @test length(lp) == p
    @test all(x -> x <= 0.0, lp)              # Poisson pmf sites: Z_i ≤ 1
    @test maximum(abs.(lp .- _loo_recompute(G, QuadRule(40)))) < 1e-8  # measured 8.9e-15
    ref = _loo_refit(M)
    @test maximum(abs.(lp .- ref)) < 0.02     # measured 4.7e-3
    @test abs(loo_elpd(G) - sum(ref)) < 0.05  # measured 0.021
    # robust=:adaptive on the sparse backend stores the best-computation lz
    Ga = ep(M; qr=QuadRule(40), tol=1e-11, maxcycles=300, crit=:strict, robust=:adaptive, verbose=false)
    @test converged(Ga)
    @test all(isfinite, loo_logp(Ga))
    @test maximum(abs.(loo_logp(Ga) .- lp)) < 1e-6        # measured 8.3e-11
end
