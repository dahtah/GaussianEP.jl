# Spurious "everything included" fixed points of spike-and-slab EP and the
# spurious_inclusion_check diagnostic (src/spikeslab.jl).
#
# Phenomenon (see SS_SPURIOUS.md): on pure-noise data with a wide slab (τ2
# large) and n < p, EP has (at least) two fixed points at the same prior w:
# a sane one (mean PIP ≈ prior inclusion 1-w, honest log_ml) and a spurious
# all-included one (mean PIP ≈ 1, garbage log_ml ~ ±1e25) that a warm start
# from a small-w fit or an unlucky fresh init can land on. The diagnostic
# fires when mean posterior inclusion / prior inclusion > ratio (default 10).

using Random, Statistics, LinearAlgebra, Logging

# guarded PIPs (slab_weight throws DomainError on a non-PD cavity at diverged
# fits) — same guard as GaussianEP.spurious_inclusion_check
function _safe_pips(G)
    pips = Float64[]
    for (i, s) in enumerate(G.model.sites)
        if s.lik isa SpikeSlabLik
            cv = GaussianEP.cavity(G, i, 1.0)
            s2 = cv.S[1, 1]
            push!(pips, s2 > 0 ? slab_weight(s.lik, cv.m[1] + s.offset, s2) : NaN)
        end
    end
    pips
end

# the constructed spurious case: pure-noise labels, n=50 < p=100, τ2=100,
# warm jump w: 1e-4 (all-included FP) -> 0.92 lands on the converged spurious
# all-included fixed point (mean PIP = 1, log_ml ~ -3.7e25)
function _spurious_glm_G()
    rng = MersenneTwister(2024)
    p, n = 100, 50
    X = randn(rng, p, n)
    for i in 1:p
        X[i, :] ./= std(X[i, :])
    end
    yb = rand(rng, Bool, n)
    M = spike_slab_glm(X, yb, Logit(), 1e-4, 100.0)
    G = ep(M; maxcycles=300, tol=1e-8, verbose=false)
    for s in M.sites
        s.lik isa SpikeSlabLik && set_lik_hyperpar!(s.lik, :w, 0.92)
    end
    fit!(G; maxcycles=300, tol=1e-8, verbose=false)
    (X=X, yb=yb, G=G)
end

@testset "spurious_inclusion_check: structure and no-site case" begin
    chk = GaussianEP.spurious_inclusion_check
    @test chk isa Function
    # model without SpikeSlabLik sites: never spurious, NaN fields
    rng = MersenneTwister(1)
    G = ep(glm_model(randn(rng, 5, 10), rand(rng, Bool, 10), Logit(), 0.1); maxcycles=20, verbose=false)
    c = GaussianEP.spurious_inclusion_check(G)
    @test c.spurious === false
    @test isnan(c.ratio) && isnan(c.mean_posterior_inclusion) && isnan(c.prior_w)
    @test keys(c) == (:ratio, :mean_posterior_inclusion, :prior_w, :spurious)
end

@testset "spurious all-included fixed point: diagnostic fires" begin
    (; X, yb, G) = _spurious_glm_G()
    @test G.status === :converged                      # it really "converged"
    # garbage evidence of either sign (~±1e25; the sign depends on the exact
    # collapse path — e.g. adaptive-resync syncs en route — so test magnitude)
    @test abs(log_ml(G)) > 1e20
    chk = GaussianEP.spurious_inclusion_check(G)
    @test chk.spurious === true
    @test chk.prior_w ≈ 0.92
    @test chk.mean_posterior_inclusion ≈ 1.0 atol=1e-8
    @test chk.ratio ≈ 1.0 / (1 - 0.92) rtol=1e-6       # 12.5 > 10
    @test chk.ratio > 10
    # custom threshold is honoured
    @test GaussianEP.spurious_inclusion_check(G; ratio=100.0).spurious === false
    @test GaussianEP.spurious_inclusion_check(G; ratio=5.0).spurious === true
    # the same construction at the same w from a FRESH fit is the sane fixed
    # point: mean PIP ≈ prior inclusion, honest log_ml, check does not fire
    Gf = ep(spike_slab_glm(X, yb, Logit(), 0.92, 100.0); maxcycles=300, tol=1e-8, verbose=false)
    @test Gf.status === :converged
    @test log_ml(Gf) < 0 && log_ml(Gf) > -2000
    chf = GaussianEP.spurious_inclusion_check(Gf)
    @test chf.spurious === false
    @test chf.ratio < 1
    @test mean(_safe_pips(Gf)) < 1 - 0.92              # sane FP: inclusion at/below prior
    # cross-check: robust=:adaptive at the same w agrees with the fresh fit
    Ga = ep(spike_slab_glm(X, yb, Logit(), 0.92, 100.0); maxcycles=300, tol=1e-8,
            verbose=false, robust=:adaptive)
    @test abs(log_ml(Ga) - log_ml(Gf)) < 1e-4
    @test GaussianEP.spurious_inclusion_check(Ga).spurious === false
end

@testset "fit! warns at convergence when the check fires (verbose=true)" begin
    (; G) = _spurious_glm_G()
    # re-running fit! on the converged spurious G: δ ≈ 0 < tol immediately,
    # verbose=true must emit the spurious-inclusion warning
    @test_logs (:warn, r"spurious spike-and-slab") min_level=Logging.Warn fit!(G; maxcycles=5, tol=1e-8, verbose=true)
    # verbose=false: no warning
    @test_logs min_level=Logging.Warn fit!(G; maxcycles=5, tol=1e-8, verbose=false)
end

@testset "well-specified cases: diagnostic does not fire" begin
    # sparse signal, spike_slab_lm, n=80 < p=100, moderate and large w
    rng = MersenneTwister(7)
    p, n, k = 100, 80, 5
    X = randn(rng, p, n)
    for i in 1:p
        X[i, :] ./= std(X[i, :])
    end
    S = sort(randperm(rng, p)[1:k])
    β = zeros(p); β[S] = [3.0, -2.5, 2.0, -1.5, 1.2]
    y = X'β .+ randn(rng, n)
    for (w, τ2) in ((0.9, 10.0), (0.9, 100.0), (0.5, 100.0))
        M = spike_slab_lm(X, y, w, τ2, 1.0)
        G = ep(M; maxcycles=300, tol=1e-8, verbose=false)
        @test G.status === :converged
        chk = GaussianEP.spurious_inclusion_check(G)
        @test chk.spurious === false
        @test chk.prior_w ≈ w
        @test chk.ratio < 1                     # mean PIP below prior inclusion
        # log_ml cross-checked against robust=:adaptive
        Ga = ep(M; maxcycles=300, tol=1e-8, verbose=false, robust=:adaptive)
        @test abs(log_ml(Ga) - log_ml(G)) < 1e-6
        # support recovered
        @test length(intersect(GaussianEP.support(G), S)) >= 4
    end
    # pure noise, fresh fit, moderate w: sane fixed point, no firing
    rng = MersenneTwister(11)
    Xn = randn(rng, 100, 50)
    yn = randn(rng, 50)
    for w in (0.5, 0.9)
        G = ep(spike_slab_lm(Xn, yn, w, 100.0, 1.0); maxcycles=300, tol=1e-8, verbose=false)
        @test G.status === :converged
        chk = GaussianEP.spurious_inclusion_check(G)
        @test chk.spurious === false
        @test chk.ratio < 1
    end
    # small exact case (p=3, mixture in closed form, see test/spike_slab.jl):
    # EP matches the exact posterior and the check does not fire
    rng = MersenneTwister(42)
    X3 = randn(rng, 3, 8)
    y3 = X3' * randn(rng, 3) .+ randn(rng, 8)
    G3 = ep(spike_slab_lm(X3, y3, 0.3, 10.0, 0.5); maxcycles=200, tol=1e-10, verbose=false)
    @test G3.status === :converged
    @test GaussianEP.spurious_inclusion_check(G3).spurious === false
    @test GaussianEP.spurious_inclusion_check(G3).ratio < 2
end
