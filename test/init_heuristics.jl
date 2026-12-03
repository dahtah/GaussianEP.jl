# Site-initialisation heuristics: the `init` kwarg of EPApprox / ep / fit!
# — :parallel (default, bit-identical to previous versions), :zero (Qi=ri=0),
# :quadratic (per site, at the unit cavity, Qi/ri from the local gradient and
# Hessian of the site log-likelihood at the cavity mean). See INIT_HEURISTICS.md
# at the repo root. Models: gas beta=1 (plain quadrature) and beta=2 (kinked
# H=-log|r|, robust=:adaptive — plain GH30 does not converge there), a Poisson
# GMRF (sparse backend), and a logit GLM (dense backend).
using GaussianEP, LinearAlgebra, SparseArrays, Statistics, Logging, Random, Test

# fit! reports the cycle count only in its @info summary — capture it with a
# custom logger (the run uses verbose=true; the logger swallows the output)
mutable struct CycleCap <: Logging.AbstractLogger
    n::Int
end
Logging.min_enabled_level(::CycleCap) = Logging.Info
Logging.shouldlog(::CycleCap, level, _module, group, id) = true
function Logging.handle_message(l::CycleCap, level, msg, _module, group, id, file, line; kwargs...)
    m = match(r"cycles=(\d+)", string(msg))
    m !== nothing && (l.n = parse(Int, m[1]))
    return nothing
end
function ep_cycles(M; kw...)
    cap = CycleCap(0)
    G = Logging.with_logger(cap) do
        ep(M; verbose=true, kw...)
    end
    return G, cap.n
end

const Hlog = r -> -log(abs(r) + 1e-300)
const Vgas = η -> 0.5*sum(abs2, η)
const GAS_KW_PLAIN  = (qr=QuadRule(30), maxcycles=300, tol=1e-8, damp=0.5)
const GAS_KW_ROBUST = (qr=QuadRule(30), maxcycles=300, tol=1e-6, damp=0.5, robust=:adaptive)
const POIS_KW  = (qr=QuadRule(20), maxcycles=200, tol=1e-8)
const LOGIT_KW = (qr=QuadRule(20), maxcycles=200, tol=1e-8)

const gas1 = gas_model(4, 2; β=1.0, H=Hlog, V=Vgas, τ0=1e-3, pin2=[1.0, 0.5])
const gas2 = gas_model(4, 2; β=2.0, H=Hlog, V=Vgas, τ0=1e-3, pin2=[1.0, 0.5])
const ypois = Float64.(rand(MersenneTwister(42), 0:6, 40))
const pois = gmrf_1d(ypois, PoisLik(); ρ=1.0)
const Xl = randn(MersenneTwister(7), 6, 30)
const ylogit = rand(MersenneTwister(8), 30) .< 0.5
const logitm = glm_model(Xl, ylogit, Logit(), 0.1)

@testset "init=:parallel is bit-identical to main" begin
    # log_ml literals recorded on UNMODIFIED main (default ep(M; kw...)) —
    # see INIT_HEURISTICS.md §cycle table; the default path and the explicit
    # init=:parallel must reproduce them bit-for-bit.
    cases = [
        (gas1,  GAS_KW_PLAIN,  -11.346744310740235),
        (gas2,  GAS_KW_ROBUST, -7.1375341139229525),
        (pois,  POIS_KW,       -101.81340866681936),
        (logitm, LOGIT_KW,     -28.514305611879752),
    ]
    for (M, kw, lit) in cases
        Gd = ep(M; verbose=false, kw...)
        Gp = ep(M; init=:parallel, verbose=false, kw...)
        @test bitstring(log_ml(Gd)) == bitstring(lit)
        @test bitstring(log_ml(Gp)) == bitstring(lit)
        @test bitstring(Gd.lastδ) == bitstring(Gp.lastδ)
        @test Gd.status == Gp.status == :converged
        # fit! with the default init=:parallel is a no-op re-init: same bits
        Gf = fit!(EPApprox(M; qr=kw.qr); kw..., init=:parallel, verbose=false)
        @test bitstring(log_ml(Gf)) == bitstring(lit)
    end
end

@testset "cycle counts to convergence per init mode" begin
    # --- gas beta=1, plain quadrature (measured: 40 / 73 / 32 cycles) ---
    Gp, cp = ep_cycles(gas1; GAS_KW_PLAIN...)
    Gz, cz = ep_cycles(gas1; init=:zero, GAS_KW_PLAIN...)
    Gq, cq = ep_cycles(gas1; init=:quadratic, GAS_KW_PLAIN...)
    @test Gp.status == Gz.status == Gq.status == :converged
    @test cq <= cp && cq < cp                    # :quadratic strictly fewer cycles
    @test abs(log_ml(Gq) - log_ml(Gp)) < 1e-6    # same EP fixed point
    @test abs(log_ml(Gz) - log_ml(Gp)) < 1e-6
    # --- gas beta=2 kinked, robust=:adaptive (measured: 25 / 29 / 25) ---
    Gp2, cp2 = ep_cycles(gas2; GAS_KW_ROBUST...)
    Gz2, cz2 = ep_cycles(gas2; init=:zero, GAS_KW_ROBUST...)
    Gq2, cq2 = ep_cycles(gas2; init=:quadratic, GAS_KW_ROBUST...)
    @test Gp2.status == Gz2.status == Gq2.status == :converged
    @test cq2 <= cp2                             # :quadratic converges in <= cycles than :parallel
    @test abs(log_ml(Gq2) - log_ml(Gp2)) < 1e-4
    @test abs(log_ml(Gz2) - log_ml(Gp2)) < 1e-4
    # --- Poisson GMRF, sparse backend (measured: 5 / 6 / 6) ---
    Pp, pcp = ep_cycles(pois; POIS_KW...)
    Pz, pcz = ep_cycles(pois; init=:zero, POIS_KW...)
    Pq, pcq = ep_cycles(pois; init=:quadratic, POIS_KW...)
    @test Pp.status == Pz.status == Pq.status == :converged
    @test Pq.state isa GaussianEP.SparseState
    @test abs(log_ml(Pq) - log_ml(Pp)) < 1e-8
    @test abs(log_ml(Pz) - log_ml(Pp)) < 1e-8
    # --- logit GLM, dense backend (measured: 9 / 10 / 10) ---
    Lp, lcp = ep_cycles(logitm; LOGIT_KW...)
    Lz, lcz = ep_cycles(logitm; init=:zero, LOGIT_KW...)
    Lq, lcq = ep_cycles(logitm; init=:quadratic, LOGIT_KW...)
    @test Lp.status == Lz.status == Lq.status == :converged
    @test abs(log_ml(Lq) - log_ml(Lp)) < 1e-8
    @test abs(log_ml(Lz) - log_ml(Lp)) < 1e-8
end

@testset "init=:zero leaves Qi=ri=0; init=:quadratic gives PSD site precisions" begin
    G0 = EPApprox(logitm; init=:zero)
    @test all(q -> all(iszero, q), G0.Qi)
    @test all(r -> all(iszero, r), G0.ri)
    @test all(iszero, G0.logz)
    Gq = EPApprox(gas1; init=:quadratic)         # rank-d sites
    @test all(q -> minimum(eigvals(Symmetric(q))) >= -1e-12, Gq.Qi)
    Gp = EPApprox(gas1; init=:parallel)
    @test all(q -> minimum(eigvals(Symmetric(q))) >= -1e-12, Gp.Qi)
    # :zero still converges on the rank-1 models
    Gz, _ = ep_cycles(pois; init=:zero, POIS_KW...)
    @test Gz.status === :converged
end

@testset "fit!(G; init=...) re-initialises before the loop" begin
    # on a fresh EPApprox, fit!(; init=:quadratic) ≡ ep(; init=:quadratic)
    G = EPApprox(logitm; qr=QuadRule(20))
    fit!(G; LOGIT_KW..., init=:quadratic, verbose=false)
    @test G.status === :converged
    Gref = ep(logitm; init=:quadratic, verbose=false, LOGIT_KW...)
    @test abs(log_ml(G) - log_ml(Gref)) < 1e-10
    # re-init to :zero on the same G, then refit
    fit!(G; LOGIT_KW..., init=:zero, verbose=false)
    @test G.status === :converged
    Gref0 = ep(logitm; init=:zero, verbose=false, LOGIT_KW...)
    @test abs(log_ml(G) - log_ml(Gref0)) < 1e-10
    # default init=:parallel on an already-converged G is a no-op re-init:
    # the sites are untouched, so the refit stays at the same fixed point
    G2 = ep(logitm; verbose=false, LOGIT_KW...)
    lml = log_ml(G2)
    fit!(G2; LOGIT_KW..., verbose=false)
    @test G2.status === :converged
    @test abs(log_ml(G2) - lml) < 1e-10
end

@testset "invalid init is rejected" begin
    @test_throws ArgumentError EPApprox(logitm; init=:bogus)
    @test_throws ArgumentError ep(logitm; init=:bogus, verbose=false)
    G = EPApprox(logitm; qr=QuadRule(20))
    @test_throws ArgumentError fit!(G; init=:bogus, verbose=false)
end
