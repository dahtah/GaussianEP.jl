# test/progress.jl — slow-cycle progress reporting (status.md TODO: "On very
# slow run (> 30 s/cycle), print progress info on each cycle"). The fit loop
# (src/ep.jl _fit_sweep_loop!) times each cycle and, when verbose=true, prints
# a one-line @info progress message for cycles at/above 30 s via the pure
# decision helper GaussianEP._maybe_report_cycle_progress. The helper is
# tested here directly, so no sleeping is needed.
using GaussianEP, Test, Logging

@testset "progress: _maybe_report_cycle_progress decision logic" begin
    f = GaussianEP._maybe_report_cycle_progress
    # below threshold: silent
    @test f(1, 0.0) === nothing
    @test f(1, 5.0) === nothing
    @test f(42, 29.999) === nothing
    # at/above threshold: report (boundary inclusive)
    @test f(3, 30.0) isa String
    m = f(3, 31.25)
    @test m isa String
    @test occursin("cycle 3", m)
    @test occursin("31.2", m)          # wall time rounded to 0.1 s
    @test f(10, 120.0) isa String
    # custom threshold honoured
    @test f(1, 1.99; threshold=2.0) === nothing
    @test f(1, 2.0; threshold=2.0) isa String
    @test f(1, 100.0; threshold=200.0) === nothing
    # no spam: over a mixed sequence only the slow cycles report
    times = [0.5, 2.0, 35.0, 1.0, 42.5, 0.1]
    msgs = [f(c, t) for (c, t) in enumerate(times)]
    @test msgs[1] === nothing
    @test msgs[2] === nothing
    @test msgs[4] === nothing
    @test msgs[6] === nothing
    @test msgs[3] isa String && occursin("cycle 3", msgs[3])
    @test msgs[5] isa String && occursin("cycle 5", msgs[5])
    @test count(!isnothing, msgs) == 2
    # every cycle slow => every cycle reports (no suppression)
    allslow = [f(c, 31.0) for c in 1:5]
    @test all(!isnothing, allslow)
end

@testset "progress: verbose=false never prints a cycle progress line" begin
    # tiny converging model — cycles are fast so the helper never fires, but the
    # loop must stay silent under verbose=false regardless
    M = gmrf_1d([true, false, true, false], Logit(); ρ=1.0)
    logs, G = Test.collect_test_logs() do
        ep(M; backend=:dense, verbose=false, maxcycles=50, tol=1e-8)
    end
    @test G.status === :converged
    @test !any(l -> l.level === Logging.Info && occursin("took", l.message), logs)
    # verbose=true on a fast run prints the summary but no per-cycle progress line
    logs2, G2 = Test.collect_test_logs() do
        ep(M; backend=:dense, verbose=true, maxcycles=50, tol=1e-8)
    end
    @test G2.status === :converged
    @test !any(l -> l.level === Logging.Info && occursin("took", l.message), logs2)
    @test any(l -> l.level === Logging.Info && occursin("EP fit:", l.message), logs2)
end
