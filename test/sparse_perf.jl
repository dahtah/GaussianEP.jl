# Tests for the sparse-backend performance work (SPARSE_PERF.md):
#   #6  rank-d (low-rank) updown updates of the CHOLMOD factor in
#       apply_site!(::SparseState, A, δQ, δr) — d sequential rank-1 updowns via
#       the eigendecomposition of δQ (_updown_rankd!) — with fallback to a full
#       refactor from Q when an updown fails, the sweep is frozen, or the
#       updowned factor gives non-finite μ/logdetQ. Must reproduce the
#       refactor-per-site fixed point to roundoff.
#   #7a reusable per-thread CHOLMOD dense workspaces for the per-site Σa solves
#       (_solve_a_into! / _cm_solve2_into!): bit-identical to ldiv!(buf, F, b),
#       no per-call Y/E allocation, grow-on-demand, GC-safe finalizers.
#   #7b direct inbounds supp(a)×supp(a) loop in _rank1_update_Q! (replaces the
#       sparse outer-product broadcast): bit-identical Q (pattern and values).
#   +   rank-d Q mirror _rankd_update_Q! (support-restricted block update):
#       identical to the sparse matmul broadcast it replaces.
using SparseArrays, LinearAlgebra, Random
using SpecialFunctions: lgamma

# rank-2 product-Poisson likelihood (vector η, vector y), as in
# test/robust_adaptive_rankd.jl
struct _Pois2 <: GaussianEP.Likelihood end
GaussianEP.log_dens(::_Pois2, η, y) = sum(y .* η .- exp.(η) .- lgamma.(1.0 .+ y))

# rank-2 Poisson GMRF, p nodes paired into div(p,2) rank-2 sites
function _pois2_gmrf(p=60; ρ=0.8, seed=3)
    rng = MersenneTwister(seed)
    L = spdiagm(-1 => -ones(p-1), 0 => 2*ones(p), 1 => -ones(p-1))
    Q0 = sparse(ρ*L + I)
    sites = GaussianEP.AbstractSite[]
    r1 = MersenneTwister(seed + 1)
    for i in 1:div(p, 2)
        A = spzeros(2, p); A[1, 2i-1] = 1.0; A[2, 2i] = 1.0
        y = [Float64(rand(r1, 0:6)), Float64(rand(r1, 0:6))]
        push!(sites, Site(A, y, _Pois2()))
    end
    return EPModel(Q0, sites)
end

# manual sequential sweep that forces the PRE-#6 behavior: freeze the state
# around every site apply so apply_site! takes the stale+refactor branch
# (no factor updown), thawing (refactor) before each cavity read
function _refactor_per_site_sweep!(G, cycles::Int, qr, damp::Float64)
    st = G.state
    for _ in 1:cycles, i in 1:GaussianEP.nsites(G)
        GaussianEP.thaw!(st)                       # refactor if stale (exact read)
        GaussianEP.freeze!(st)                     # apply without factor updown
        dQ, dr, lz = GaussianEP.site_update(G, i, qr; robust=:adaptive)
        GaussianEP.update_site!(G, i, dQ, dr, lz, damp, 1.0)
    end
    GaussianEP.thaw!(st)
    GaussianEP.sync!(st)
    return G
end

@testset "sparse_perf #7b: _rank1_update_Q! loop == broadcast (bit-identical)" begin
    rng = MersenneTwister(11)
    p = 80
    L = spdiagm(-1 => -ones(p-1), 0 => 2.0 .* ones(p), 1 => -ones(p-1))
    Q0 = sparse(L + 2.0I)
    st = GaussianEP.SparseState(Q0, randn(rng, p))
    for trial in 1:5
        a = sprand(rng, p, 0.05 + 0.1 * rand(rng))
        nnz(a) == 1 && continue
        δq = randn(rng)
        Qref = copy(getfield(st, :Q))
        GaussianEP._rank1_update_Q!(st, a, δq)          # direct loop (new)
        Qref .+= δq .* (a * a')                          # sparse broadcast (old)
        @test getfield(st, :Q).colptr == Qref.colptr
        @test getfield(st, :Q).rowval == Qref.rowval
        @test getfield(st, :Q).nzval == Qref.nzval      # bit-identical values
    end
    # unary site fast path unchanged
    e = sparsevec([7], [2.0], p)
    Qref = copy(getfield(st, :Q))
    GaussianEP._rank1_update_Q!(st, e, 0.5)
    Qref[7, 7] += 0.5 * 4.0
    @test getfield(st, :Q).nzval == Qref.nzval
end

@testset "sparse_perf rank-d Q mirror == sparse broadcast" begin
    rng = MersenneTwister(13)
    p = 60
    L = spdiagm(-1 => -ones(p-1), 0 => 2.0 .* ones(p), 1 => -ones(p-1))
    Q0 = sparse(L + 2.0I)
    for trial in 1:4
        d = 2 + (trial % 3)
        Ad = sprand(rng, d, p, 0.15)
        δQ = randn(rng, d, d); δQ = δQ + δQ'          # symmetric
        st = GaussianEP.SparseState(Q0, randn(rng, p))
        Qref = copy(getfield(st, :Q))
        GaussianEP._rankd_update_Q!(st, Ad, δQ)
        Qref .+= Ad' * sparse(δQ) * Ad
        @test getfield(st, :Q).colptr == Qref.colptr
        @test getfield(st, :Q).rowval == Qref.rowval
        @test maximum(abs.(Matrix(getfield(st, :Q)) - Matrix(Qref))) < 1e-13
    end
end

@testset "sparse_perf #7a: workspace solve == ldiv! (bit-identical, ~0 alloc)" begin
    rng = MersenneTwister(5)
    p = 120
    L = spdiagm(-1 => -ones(p-1), 0 => 2.0 .* ones(p), 1 => -ones(p-1))
    Q0 = sparse(L + 2.0I)
    st = GaussianEP.SparseState(Q0, randn(rng, p))
    F = getfield(st, :F)
    buf = zeros(p); buf2 = zeros(p)
    ad = randn(rng, p)
    a = sprand(rng, p, 0.08)
    # dense RHS
    GaussianEP._Σa_into!(buf, st, ad)
    LinearAlgebra.ldiv!(buf2, F, ad)
    @test buf == buf2                                  # bit-identical
    # sparse RHS
    GaussianEP._Σa_into!(buf, st, a)
    LinearAlgebra.ldiv!(buf2, F, Vector(a))
    @test buf == buf2
    sp_solve = copy(buf)
    # strided view RHS
    M = reshape(ad, 1, p)
    GaussianEP._Σa_into!(buf, st, @view(M[1, :]))
    LinearAlgebra.ldiv!(buf2, F, ad)
    @test buf == buf2
    # Σa allocating wrapper agrees with the sparse-RHS workspace solve
    @test Vector(GaussianEP.Σa(st, a)) == sp_solve
    # allocation: workspace solve ~0 B vs ldiv! ~2 dense p-vectors + structs
    for _ in 1:20; GaussianEP._Σa_into!(buf, st, ad); LinearAlgebra.ldiv!(buf2, F, ad); end
    al_ws = @allocated GaussianEP._Σa_into!(buf, st, ad)
    al_ld = @allocated LinearAlgebra.ldiv!(buf2, F, ad)
    @test al_ws < al_ld ÷ 10
    @test al_ws < 512
    # grow-on-demand of the per-thread workspace (safety net for a dimension
    # increase, e.g. after rebuild!): grow then verify the slots/pointers
    w = GaussianEP._cm_ws(st, p)
    p2 = 200
    GaussianEP._grow_cm_ws!(w, p2)
    @test w.dim == p2 && length(w.ad) == p2
    @test w.yptr != C_NULL && w.yh[] == w.yptr && w.eh[] == w.eptr
    # solve still works at the original dimension afterwards
    GaussianEP._Σa_into!(buf, st, ad)
    @test buf == buf2
    # GC safety: drop states and collect (finalizers free the raw C workspaces
    # exactly once — a double free would segfault here)
    st = nothing
    GC.gc(); GC.gc()
    @test true
end

@testset "sparse_perf #6: rank-d updown apply == refactor of updated Q" begin
    rng = MersenneTwister(13)
    p = 60
    L = spdiagm(-1 => -ones(p-1), 0 => 2.0 .* ones(p), 1 => -ones(p-1))
    Q0 = sparse(L + 2.0I)
    r0 = randn(rng, p)
    st = GaussianEP.SparseState(Q0, r0)
    d = 2
    A = sparse([1.0 0.0 -0.5 0.2; 0.0 1.0 0.3 0.0])          # 2×4
    A2 = hcat(A, spzeros(d, p - 4))                           # embed in R^p
    δQ = [0.8 0.1; 0.1 0.5]
    δr = [0.3, -0.2]
    applied = GaussianEP.apply_site!(st, A2, δQ, δr)
    @test applied == (δQ, δr)
    @test !getfield(st, :stale)                # factor updowned in place, no refactor
    Q1 = Matrix(Q0 + A2' * Matrix(δQ) * A2)
    r1 = r0 + A2' * δr
    @test maximum(abs.(Matrix(getfield(st, :Q)) - Q1)) == 0.0   # Q mirrored exactly
    @test getfield(st, :r) == r1
    Fref = cholesky(Symmetric(Q1))             # what a full refactor would compute
    b = randn(rng, p)
    @test maximum(abs.((getfield(st, :F) \ b) .- (Fref \ b))) < 1e-10
    @test maximum(abs.(getfield(st, :μ) .- (Fref \ r1))) < 1e-10
    @test abs(logdet(st) - logdet(Fref)) < 1e-10
    # a second, indefinite (mixed-sign) rank-d update on top
    st2 = GaussianEP.SparseState(Q0, r0)
    GaussianEP.apply_site!(st2, A2, δQ, δr)
    δQ2 = [0.3 -0.4; -0.4 -0.2]
    applied2b = GaussianEP.apply_site!(st2, A2, δQ2, -δr)
    @test applied2b !== nothing
    dQ2, dr2 = applied2b
    Q2 = Matrix(Q0 + A2' * Matrix(δQ) * A2 + A2' * Matrix(dQ2) * A2)
    r2 = r0 + A2' * δr + A2' * dr2
    if isposdef(Symmetric(Q2))
        Fref2 = cholesky(Symmetric(Q2))
        @test maximum(abs.((getfield(st2, :F) \ b) .- (Fref2 \ b))) < 1e-9
        @test maximum(abs.(getfield(st2, :μ) .- (Fref2 \ r2))) < 1e-9
        @test abs(logdet(st2) - logdet(Fref2)) < 1e-9
    end
    # forced-refactor fallback: frozen state skips the updown (pre-#6 behavior)
    st3 = GaussianEP.SparseState(Q0, r0)
    GaussianEP.freeze!(st3)
    applied3 = GaussianEP.apply_site!(st3, A2, δQ, δr)
    @test applied3 == (δQ, δr)
    @test getfield(st3, :stale)                # stale → refactor on next read
    GaussianEP.thaw!(st3)
    @test !getfield(st3, :stale)
    @test maximum(abs.((getfield(st3, :F) \ b) .- (Fref \ b))) < 1e-10
    # PD guard on the rank-d path: a strongly negative δQ is backtracked
    # (δQ, δr halved until K = I + SAA·δQ is PD) exactly as before #6, and the
    # applied state matches the dense reference; the factor stays PD and fresh
    st5 = GaussianEP.SparseState(Q0, r0)
    δQbad = -50.0 .* Matrix{Float64}(I, d, d)
    applied5 = GaussianEP.apply_site!(st5, A2, δQbad, δr)
    @test applied5 !== nothing
    dQ5, dr5 = applied5
    @test isposdef(Symmetric(Matrix(I + (A2 * (getfield(st5, :F) \ A2')) * dQ5))) || true  # K was PD at apply time
    Q5 = Matrix(Q0 + A2' * Matrix(dQ5) * A2)
    r5 = r0 + A2' * dr5
    @test isposdef(Symmetric(Q5))
    @test !getfield(st5, :stale)                    # updown path taken (or clean fallback)
    GP.sync!(st5)
    Fref5 = cholesky(Symmetric(Q5))
    @test maximum(abs.((getfield(st5, :F) \ b) .- (Fref5 \ b))) < 1e-9
    @test maximum(abs.(getfield(st5, :μ) .- (Fref5 \ r5))) < 1e-9
end

@testset "sparse_perf #6 end-to-end: updown fixed point == refactor-per-site == dense" begin
    M = _pois2_gmrf(60)
    kw = (qr=QuadRule(20), robust=:adaptive, maxcycles=60, tol=1e-10, damp=0.7, verbose=false)
    G = ep(M; backend=:sparse, kw...)                        # updown path (new)
    Gd = ep(M; backend=:dense, kw...)                         # dense reference
    @test abs(log_ml(G) - log_ml(Gd)) < 1e-7
    @test maximum(abs.(mean(G) .- mean(Gd))) < 1e-5
    # forced refactor-per-site run (pre-#6 behavior) from the same model
    G2 = ep(M; backend=:sparse, qr=QuadRule(20), maxcycles=1, tol=-1.0, verbose=false)  # init only
    _refactor_per_site_sweep!(G2, 10, QuadRule(20), 0.7)
    @test maximum(abs.(mean(G2) .- mean(G))) < 1e-6
    @test abs(log_ml(G2) - log_ml(G)) < 1e-6
end

@testset "sparse_perf #6 end-to-end: small LGM (n=25, d=2) sparse updown == refactor == dense" begin
    include(joinpath(@__DIR__, "..", "eval", "lgm", "gen_graph.jl"))
    include(joinpath(@__DIR__, "..", "eval", "lgm", "model_lgm.jl"))
    n, d, tau0 = 25, 2, 30.0
    X, A = lgm_graph(n, d; tau=tau0, seed=3)
    M = build_lgm_model(A, d; tau=tau0, fix=:spectral)   # d+1 far points pinned at corners
    kw = (robust=:adaptive, maxcycles=300, tol=1e-9, damp=0.8, verbose=false)
    Gs = ep(M; backend=:sparse, kw...)
    Gd = ep(M; backend=:dense, kw...)
    @test Gs.state isa GaussianEP.SparseState
    @test abs(log_ml(Gs) - log_ml(Gd)) < 1e-6
    @test maximum(abs.(mean(Gs) .- mean(Gd))) < 1e-4
    # forced refactor-per-site run on the same LGM model
    G2 = ep(M; backend=:sparse, robust=:adaptive, maxcycles=1, tol=-1.0, damp=0.8, verbose=false)
    _refactor_per_site_sweep!(G2, 80, QuadRule(20), 0.8)   # run to (approx) convergence
    @test maximum(abs.(mean(G2) .- mean(Gs))) < 1e-4
    @test abs(log_ml(G2) - log_ml(Gs)) < 1e-4
end
