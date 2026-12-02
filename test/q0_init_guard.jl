# test/q0_init_guard.jl — loud init-phase site-update drops with (near-)singular Q0.
# See Q0_INIT_GUARD.md at the repo root; implementation in src/ep.jl
# (_init_sites! + _init_update_dropped!) and the placeholder paths in src/state.jl.
# Repro script: eval/q0_init_guard_repro.jl.
using GaussianEP, LinearAlgebra, SparseArrays, Statistics, Test, Random, Logging

function _q0g_path_laplacian(p)
    d = fill(2.0, p); d[1] = 1.0; d[end] = 1.0
    return spdiagm(-1 => -ones(p-1), 0 => d, 1 => -ones(p-1))
end
_q0g_unit(i, p) = sparse([1], [i], [1.0], 1, p)

# Minimal near-singular-Q0 model, dense backend: Q0 passes the cholesky PD probe
# (_Q0_is_pd == true — eigvals already shows ~ -2e-15, i.e. numerically singular)
# but has a ~1e-16 eigenvalue, and the dense site rows overlap the near-null
# direction. The first up-site deflates a'Σa to <= 0 through Woodbury cancellation
# (Σ -= (δq/K)(Σa)(Σa)' with s·δq >> 1), so later sites get a'Σa <= 0 and their
# init update is dropped by apply_site! (returns nothing) — previously SILENT
# (wrong posterior, no error), now a loud ArgumentError.
function _q0g_near_singular_model()
    p = 6
    y = [0.3, -1.2, 0.8, 0.1, 0.5, -0.4]
    Random.seed!(42)
    V = Matrix(LinearAlgebra.qr(Matrix{Float64}(I, p, p) + 0.3*randn(p, p)).Q)
    Q0 = Matrix(Symmetric(V * Diagonal([1e-16; collect(2.0:1.0:p)]) * V'))
    As = [reshape(randn(p), 1, p) for _ in 1:p]
    return EPModel(Q0, [Site(As[i], y[i], GaussianEP.GLik(1.0)) for i in 1:p])
end

@testset "Q0 init guard: near-singular Q0, no constraints -> loud ArgumentError" begin
    M = _q0g_near_singular_model()
    @test GaussianEP._Q0_is_pd(Matrix(M.Q0))      # passes the PD probe (the trap):
    @test minimum(eigvals(Symmetric(Matrix(M.Q0)))) < 0   # numerically singular anyway
    err = try
        EPApprox(M; backend=:dense); nothing
    catch e
        e
    end
    @test err isa ArgumentError
    msg = sprint(showerror, err)
    @test occursin("EP init dropped the site update for site", msg)
    @test occursin("a'Σa", msg)
    @test_throws ArgumentError ep(M; backend=:dense, verbose=false)
    # contrast: the exact-factor cholesky backend has no Woodbury cancellation,
    # drops nothing, and matches the closed-form Gaussian posterior (EP is exact
    # on all-Gaussian models)
    G = ep(M; backend=:cholesky, verbose=false)
    @test G.status === :converged
    Q = Matrix(M.Q0) .+ sum(Matrix(M.sites[i].A)' * Matrix(M.sites[i].A) for i in 1:GaussianEP.nsites(M))
    r = sum(Matrix(M.sites[i].A)' * M.sites[i].y for i in 1:GaussianEP.nsites(M))
    μref = inv(Symmetric(Q)) * r
    @test maximum(abs.(mean(G) .- μref)) < 1e-8
    # well-conditioned Q0: no drop, no error (guard is inert on the normal path)
    Q0ok = Matrix(_q0g_path_laplacian(6)) + 0.5*Matrix{Float64}(I, 6, 6)
    Mok = EPModel(Q0ok, [Site(_q0g_unit(i, 6), 0.1*i, GaussianEP.GLik(0.7)) for i in 1:6])
    logs, Gk = Test.collect_test_logs() do
        ep(Mok; backend=:dense, verbose=false)
    end
    @test !any(l -> l.level >= Logging.Warn, logs)
    @test Gk.status === :converged
end

@testset "Q0 init guard: constraints spanning null(Q0) stay silent and correct" begin
    p = 6
    L = _q0g_path_laplacian(p)                    # exactly singular, null = span(1)
    y = [0.3, -1.2, 0.8, 0.1, 0.5, -0.4]
    C = sparse(ones(1, p))
    @test !GaussianEP._Q0_is_pd(Matrix(L))
    M = EPModel(L, [Site(_q0g_unit(i, p), y[i], GaussianEP.GLik(0.7)) for i in 1:p];
                constraints=C, constraint_σ=1e-6)
    logs, G = Test.collect_test_logs() do
        ep(M; backend=:dense, verbose=false)     # SUPPORTED path: no warn, no throw
    end
    @test !any(l -> l.level >= Logging.Warn, logs)
    @test G.status === :converged
    @test abs((Matrix(C)*mean(G))[1]) < 1e-8       # constraint enforced
    # hard-constraint closed form
    Qe = Matrix(L) + Matrix{Float64}(I, p, p)/0.7^2
    re = y ./ 0.7^2
    Σc = Matrix(constrained_cov(Qe, Matrix(C)))
    λ = (Matrix(C)*Σc*Matrix(C)') \ (Matrix(C)*Σc*re)
    μc = Σc*(re - Matrix(C)'*λ)
    @test maximum(abs.(mean(G) .- μc)) < 1e-4
    # singular Q0 whose null space nothing pins: still the existing loud
    # improper-posterior ArgumentError from the EPApprox constructor
    Q0free = sparse(Diagonal([0.0; ones(p-1)]))
    sites_nopin = [Site(_q0g_unit(i, p), y[i], GaussianEP.GLik(0.7)) for i in 2:p]
    @test_throws ArgumentError ep(EPModel(Q0free, sites_nopin); backend=:dense, verbose=false)
end

@testset "Q0 init guard: benign placeholder-regime drop warns (singular Q0)" begin
    p = 6
    L = _q0g_path_laplacian(p)                    # singular -> placeholder state
    y = [0.3, -1.2, 0.8, 0.1, 0.5, -0.4]
    Random.seed!(7)
    anull = ones(1, p)/sqrt(p)
    a2 = ones(1, p)/sqrt(p)*0.999 + 0.001*randn(1, p)
    sites = GaussianEP.AbstractSite[]
    push!(sites, Site(anull, 0.2, GaussianEP.GLik(1e-5)))      # pins null(Q0), qi=1e10
    push!(sites, Site(Matrix(a2), 0.1, GaussianEP.GLik(1e-5)))   # overlapping row: dropped at init
    for i in 1:p
        push!(sites, Site(_q0g_unit(i, p), y[i], GaussianEP.GLik(1.0)))
    end
    M = EPModel(L, sites)
    logs, G = Test.collect_test_logs() do
        ep(M; backend=:dense, verbose=false)
    end
    drops = [l for l in logs if l.level == Logging.Warn &&
                                occursin("EP init dropped the site update for site 2", l.message)]
    @test length(drops) == 1                        # warned exactly once, precisely
    @test occursin("a'Σa", drops[1].message)
    @test G.status === :converged                   # Q still PD (site 1 pins null(Q0)),
    # so no improper-posterior throw — the drop is reported by the warning alone
end
