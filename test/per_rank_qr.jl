# Per-site / per-rank quadrature rules (DECONV_EP.md §2): `qr` may be a
# Dict{Int,QuadRule} keyed by site RANK (= size(A, 1)), so a mixed-rank model
# can give e.g. its rank-2 data sites a rich tensor rule and its rank-4
# repulsion walls a sparse Smolyak grid. The reserved key 0 is the fallback
# rule for ranks absent from the map.
# Tests: (i) resolution — scalar ≡ dict-of-one-rule, key-0 fallback, node-count
# budget and sparse-grid rank validation, type stability; (ii) a dict whose
# entries are all the same rule is EQUIVALENT to passing that scalar rule
# (same log_ml, same fixed point) on a mixed-rank model; (iii) a genuine
# mixed-rank instance: rank-2 data sites + rank-4 walls (deconv-style) converge
# with sparse grids, and on a block-disjoint model the sites that share the
# scalar rule's rank match the scalar-qr reference exactly.
using LinearAlgebra, SparseArrays

# --- custom likelihoods (all quadrature: no analytic moment rule) -----------
struct PerRankPois2Lik <: GaussianEP.Likelihood end   # rank-2 product Poisson
GaussianEP.log_dens(::PerRankPois2Lik, η, y) = sum(y .* η .- exp.(η))

# deconvolution-style atom-model factors (eval/deconv_ep.jl): rank-2 unary
# factors and rank-4 pairwise repulsion walls
mutable struct PerRankAtomUnary <: GaussianEP.Likelihood
    b :: Function; kself :: Function; σ2 :: Float64; λ :: Float64
end
GaussianEP.log_dens(l::PerRankAtomUnary, η, y) =
    l.λ * (exp(η[2]) * l.b(η[1]) / l.σ2 - exp(2η[2]) * l.kself(η[1]) / (2l.σ2))
mutable struct PerRankAtomPair <: GaussianEP.Likelihood
    b :: Function; k :: Function; σ2 :: Float64; f :: Float64
end
function GaussianEP.log_dens(l::PerRankAtomPair, η, y)
    xi, ui, xj, uj = η[1], η[2], η[3], η[4]
    wi, wj = exp(ui), exp(uj)
    v = -wi * wj * l.k(xi, xj) / (2l.σ2)                       # repulsion wall
    v += l.f * (wi * l.b(xi) / l.σ2 - wi^2 * l.k(xi, xi) / (2l.σ2))
    v += l.f * (wj * l.b(xj) / l.σ2 - wj^2 * l.k(xj, xj) / (2l.σ2))
    return v
end

# --- models ----------------------------------------------------------------
# mixed-rank but BLOCK-DISJOINT (rank-1 Gauss sites on x₁..x₃, one rank-2
# Poisson site on (x₄,x₅), diagonal Q0): the posterior factorises across the
# blocks, so the rank-1 marginals must not depend on the rank-2 site's rule
function per_rank_mixed_model()
    p = 5
    sites = GaussianEP.AbstractSite[]
    for i in 1:3
        A = zeros(1, p); A[1, i] = 1.0
        push!(sites, Site(sparse(A), 0.5, GaussLik()))
    end
    A = zeros(2, p); A[1, 4] = 1.0; A[2, 5] = 1.0
    push!(sites, Site(A, [0.7, -0.4], PerRankPois2Lik()))
    return EPModel(sparse(1.0 * I(p)), sites)
end

# rank-2 unary sites + rank-4 pair sites (the deconv model class, n = 2 atoms)
function per_rank_atom_model(n::Int; σ2=1.0, σx=4.0, σu=1.0, λ=0.5)
    φ = [x -> exp(-(x - 1.0)^2 / 2), x -> exp(-(x - 2.5)^2 / 2), x -> exp(-(x + 1.0)^2 / 2)]
    y = [1.2, 0.8, 0.4]
    b(x) = sum(y[j] * φ[j](x) for j in 1:length(φ))
    kf(a, c) = sum(φ[j](a) * φ[j](c) for j in 1:length(φ))
    lun = PerRankAtomUnary(b, x -> kf(x, x), σ2, λ)
    lp = PerRankAtomPair(b, kf, σ2, (1 - λ) / (n - 1))
    p = 2n
    sites = GaussianEP.AbstractSite[]
    for i in 1:n
        A = zeros(2, p); A[1, i] = 1.0; A[2, n + i] = 1.0
        push!(sites, Site(A, nothing, lun))
    end
    for i in 1:n-1, j in i+1:n
        A = zeros(4, p); A[1, i] = 1.0; A[2, n + i] = 1.0; A[3, j] = 1.0; A[4, n + j] = 1.0
        push!(sites, Site(A, nothing, lp))
    end
    Q0 = Matrix(Diagonal(vcat(fill(1 / σx^2, n), fill(1 / σu^2, n))))
    return EPModel(Q0, sites; r0=zeros(p))
end

@testset "per-rank qr: resolution, fallback and validation" begin
    M = per_rank_mixed_model()
    @test [size(s.A, 1) for s in M.sites] == [1, 1, 1, 2]
    # scalar rule: one entry per site, all the SAME (shared) rule object
    qr10 = QuadRule(10)
    r = GaussianEP._resolve_rules(qr10, M)
    @test r isa Vector{QuadRule} && length(r) == GaussianEP.nsites(M)
    @test all(x -> x === qr10, r)
    # type stability of the resolution barrier (the Dict lookup must not
    # degrade to an abstract QuadRule / Any)
    dsame = Dict(1 => qr10, 2 => qr10)
    @test @inferred(GaussianEP._resolve_rules(dsame, M)) isa Vector{QuadRule}
    @test @inferred(GaussianEP._resolve_rules(qr10, M)) isa Vector{QuadRule}
    r2 = GaussianEP._resolve_rules(dsame, M)
    @test all(x -> x === qr10, r2)
    # per-rank choice: rank 1 gets k=6, rank 2 gets k=10
    q6 = QuadRule(6)
    r3 = GaussianEP._resolve_rules(Dict(1 => q6, 2 => qr10), M)
    @test r3[1] === r3[2] === r3[3] === q6
    @test r3[4] === qr10
    # reserved key 0 = fallback for every rank absent from the map
    r4 = GaussianEP._resolve_rules(Dict(2 => qr10, 0 => q6), M)
    @test r4[1] === q6 && r4[4] === qr10
    @test all(x -> x === q6, GaussianEP._resolve_rules(Dict(0 => q6), M))
    # a rank with no entry and no fallback is a hard error (silently using
    # another rank's rule would be a bug)
    @test_throws ArgumentError GaussianEP._resolve_rules(Dict(1 => qr10), M)
    @test_throws ArgumentError GaussianEP._resolve_rules(Dict{Int,QuadRule}(), M)
    # a non-rule map (e.g. Dict{Int,Any}) is a descriptive error, not a MethodError
    @test_throws ArgumentError GaussianEP._resolve_rules(Dict{Int,Any}(1 => qr10), M)
    # a SPARSE grid is rank-specific: validated against each site's rank
    @test_throws ArgumentError GaussianEP._resolve_rules(Dict(1 => QuadRule(8), 2 => GaussianEP.smolyak_rule(3, 3)), M)
    rsp = GaussianEP._resolve_rules(Dict(1 => QuadRule(8), 2 => GaussianEP.smolyak_rule(3, 2)), M)
    @test size(rsp[4].grid) == (2, length(rsp[4].w))
    @test rsp[1].grid === nothing
    # the per-site node budget is checked per site, against that site's rule:
    # rank 4 with a 20-node tensor 1-D rule = 160000 nodes > 50k cap
    Ma = per_rank_atom_model(2)
    @test [size(s.A, 1) for s in Ma.sites] == [2, 2, 4]
    @test_throws ArgumentError ep(Ma; qr=QuadRule(20), maxcycles=1, verbose=false)
end

@testset "per-rank qr: a dict of one rule ≡ that scalar rule" begin
    M = per_rank_mixed_model()
    kw = (maxcycles=100, tol=1e-9, damp=1.0, crit=:rel, verbose=false)
    qr = QuadRule(10)
    Gs = ep(M; qr=qr, kw...)
    Gd = ep(M; qr=Dict(1 => qr, 2 => qr), kw...)
    Gf = ep(M; qr=Dict(0 => qr), kw...)
    @test Gs.status === :converged && Gd.status === :converged
    @test log_ml(Gd; warn=false) == log_ml(Gs; warn=false)     # bit-identical
    @test log_ml(Gf; warn=false) == log_ml(Gs; warn=false)
    @test Gd.μ == Gs.μ && Gf.μ == Gs.μ
    @test Gd.state.Σ == Gs.state.Σ
    @test Gd.Qi == Gs.Qi && Gd.ri == Gs.ri
    @test Gd.lastδ == Gs.lastδ
    # inference through a full fit driven by the Dict (`qr` stays a concrete
    # Dict{Int,QuadRule} keyword; the resolution barrier keeps every downstream
    # per-site rule a concrete QuadRule)
    G = EPApprox(M; qr=Dict(1 => qr, 2 => qr))
    @test @inferred(fit!(G; qr=Dict(1 => qr, 2 => qr), kw...)) isa EPApprox
    @test G.μ == Gs.μ
end

@testset "per-rank qr: mixed-rank fits (rank-2 data + rank-4 walls)" begin
    M = per_rank_mixed_model()
    kw = (maxcycles=100, tol=1e-9, damp=1.0, crit=:rel, verbose=false)
    # block-disjoint model: whatever rule the rank-2 site uses, the rank-1
    # sites (which keep the scalar rule's rank) must reproduce the scalar-qr
    # reference exactly at the fixed point
    qr = QuadRule(10)
    Gref = ep(M; qr=qr, kw...)
    Gmix = ep(M; qr=Dict(1 => qr, 2 => GaussianEP.smolyak_rule(5, 2)), kw...)
    @test Gmix.status === :converged
    @test maximum(abs.(Gref.μ[1:3] .- Gmix.μ[1:3])) < 1e-12
    @test maximum(abs.(var(Gref)[1:3] .- var(Gmix)[1:3])) < 1e-12
    # the rank-2 block moves only because its own rule changed (89 vs 100
    # nodes), by a small amount
    @test maximum(abs.(Gref.μ[4:5] .- Gmix.μ[4:5])) < 0.05
    # deconv-style rank-2 + rank-4 model: a rich rule on the data sites and a
    # SPARSE grid on the walls converge (a single rank-4 tensor rule at that
    # degree is refused by the node budget, see the testset above)
    Ma = per_rank_atom_model(2)
    qr2 = GaussianEP.smolyak_rule(5, 2)          # 89 nodes
    qr4 = GaussianEP.smolyak_rule(5, 4)          # 112 nodes
    @test size(qr4.grid, 1) == 4
    Ga = ep(Ma; qr=Dict(2 => qr2, 4 => qr4), maxcycles=200, tol=1e-6, damp=0.7,
            robust=:adaptive, crit=:rel, verbose=false)
    @test Ga.status === :converged
    @test isfinite(log_ml(Ga; warn=false))
    @test Ga.ndegenerate == 0                    # no site silently dropped
    @test all(isfinite, Ga.μ)
    # scalar-rule reference on the same model (rank-4 tensor at k=4: 256 nodes,
    # under the 50k cap) lands in the same region
    Gb = ep(Ma; qr=QuadRule(4), maxcycles=200, tol=1e-6, damp=0.7,
            robust=:adaptive, crit=:rel, verbose=false)
    @test maximum(abs.(Ga.μ .- Gb.μ)) < 1.0
end
