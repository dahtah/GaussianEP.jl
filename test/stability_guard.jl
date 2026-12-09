# test/stability_guard.jl — the two EP-stability features of DECONV_EP.md:
#
#   §7  state-health guard: a per-cycle check of the EP state (finiteness, a
#       runaway magnitude, negative cavity / marginal variances) that REJECTS the
#       offending cycle, rolls the site parameters back to the last healthy cycle
#       and retries it with stronger damping (`G.nreject` counts the rejections).
#   §8  shape-mismatch trigger: a cross-rule check for the robust=:adaptive
#       ladder that catches wall-type factors whose tilted density is a thin
#       shell — the concentration detector (`_gh_underresolved*`) is silent
#       there, but the moments are 50-500% wrong.
using GaussianEP, LinearAlgebra, SparseArrays, Statistics, Test, Random
import GaussianEP: _state_health, _state_scale, _health_reference, _sites_finite,
    _guard_mode, _snapshot_sites!, _restore_sites!, _resync_from_sites!,
    _shape_rule, _shape_mismatch_1d, _shape_mismatch_d, _SHAPE_TOL,
    _gh_underresolved, _gh_underresolved_d, _tilted_moments_scalar_diag,
    _tilted_quad_diag, rebuild!

# --- custom likelihoods ------------------------------------------------------
struct Smooth1 <: GaussianEP.Likelihood end                 # smooth, resolved
GaussianEP.log_dens(::Smooth1, η, y) = -0.5*(η - 0.3)^2
struct SmoothD <: GaussianEP.Likelihood end                 # smooth, any rank
GaussianEP.log_dens(::SmoothD, η, y) = -0.5*sum(abs2, η .- 0.3)
struct Shell1 <: GaussianEP.Likelihood; r::Float64; β::Float64 end   # thin shell (1-D)
GaussianEP.log_dens(l::Shell1, η, y) = -l.β*(abs(η) - l.r)^2
struct ShellD <: GaussianEP.Likelihood; r::Float64; β::Float64 end   # thin shell (rank d)
GaussianEP.log_dens(l::ShellD, η, y) = -l.β*(norm(η) - l.r)^2

# the deconvolution model class of DECONV_EP.md (exp(u) weights + hard pair
# walls) — the state explosion of §7 needs its multiplicative parameterisation
mutable struct GuardTopicUnary <: GaussianEP.Likelihood   # −λ(w·b(x) − w²k(x,x)/2)/σ² style
    b :: Function; kself :: Function; σ2 :: Float64; λ :: Float64
end
GaussianEP.log_dens(l::GuardTopicUnary, η::AbstractVector, y) =
    l.λ * (exp(η[2]) * l.b(η[1]) / l.σ2 - exp(2η[2]) * l.kself(η[1]) / (2l.σ2))
mutable struct GuardTopicPair <: GaussianEP.Likelihood
    b :: Function; k :: Function; σ2 :: Float64; f :: Float64
end
function GaussianEP.log_dens(l::GuardTopicPair, η::AbstractVector, y)
    xi, ui, xj, uj = η[1], η[2], η[3], η[4]
    wi, wj = exp(ui), exp(uj)
    v = -wi * wj * l.k(xi, xj) / (2l.σ2)
    v += l.f * (wi * l.b(xi) / l.σ2 - wi * wi * l.k(xi, xi) / (2l.σ2))
    v += l.f * (wj * l.b(xj) / l.σ2 - wj * wj * l.k(xj, xj) / (2l.σ2))
    return v
end
for L in (:GuardTopicUnary, :GuardTopicPair)
    @eval GaussianEP.lik_hyperpar_names(::Type{<:$L}) = (:σ2,)
    @eval function GaussianEP.set_lik_hyperpar!(l::$L, name::Symbol, v)
        name === :σ2 || throw(ArgumentError("$($L): unknown hyperparameter :$name"))
        v > 0 || throw(ArgumentError("σ2 must be positive"))
        l.σ2 = Float64(v)
        return l
    end
end

# 4-atom deconvolution instance (DECONV_EP.md demo 1 geometry, λ = 0.5)
function deconv_atom_model(; n=4, σ2=25.0, σx=4.0, σu=1.0, seed=5, λ=0.5, m=64)
    Random.seed!(seed)
    hpsf = 0.35
    psf(d) = exp(-d^2 / (2hpsf^2))
    t = collect(range(-4, 4; length=m))
    φ = [let tj = t[j]; x -> psf(x - tj) end for j in eachindex(t)]
    xtrue = [-3.0, -0.5, 1.2, 2.8][1:n]
    wtrue = [2.0, 1.0, 3.0, 1.5][1:n]
    y = [sum(wtrue[i] * psf(xtrue[i] - t[j]) for i in 1:n) for j in eachindex(t)] .+ 0.4 .* randn(m)
    b(x) = sum(y[j] * φ[j](x) for j in eachindex(t))
    kf(x1, x2) = sum(φ[j](x1) * φ[j](x2) for j in eachindex(t))
    lun = GuardTopicUnary(b, x -> kf(x, x), σ2, λ)
    lp = GuardTopicPair(b, kf, σ2, (1 - λ) / (n - 1))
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
    return EPModel(Q0, sites; r0=vcat(2.0 .* randn(n) ./ σx^2, zeros(n)))
end

# exact radial reference for a single isotropic shell factor: the tilted density
# is radial, so one accurate 1-D quadrature over the radius is exact
function shell_ref_var(s2, β, r, d; rmax=25.0, N=400_001)
    x = collect(range(0, rmax; length=N)); h = x[2] - x[1]
    lw = [-β*(xx - r)^2 + (d - 1)*log(max(xx, 1e-300)) - xx^2/(2s2) for xx in x]
    mx = maximum(lw); w = exp.(lw .- mx); w[1] *= 0.5; w[end] *= 0.5
    Z = h*sum(w)
    m2 = h*sum(w .* x.^2) / Z
    return m2 / 2                       # per-coordinate variance (isotropic)
end

@testset "state-health guard: the probe classifies broken states (§7)" begin
    Random.seed!(1)
    gX = randn(6, 60); gy = rand(Bool, 60)
    M = glm_model(gX, gy, Logit(), 0.5)
    G = EPApprox(M; qr=QuadRule(20))
    st, ws = G.state, G.ws
    refμ, refvar = _health_reference(G, st, ws)
    @test isfinite(refμ) && refμ >= 1.0            # base-measure scale is a floor
    @test isfinite(refvar) && refvar >= refμ^2
    # healthy state
    @test _state_health(G, st, ws, 1e-3, refμ, refvar) === :ok
    @test _state_health(G, st, ws, 1e-3, refμ, refvar; strict=false) === :ok
    # non-finite residual / non-finite site parameters → broken in EVERY mode
    @test _state_health(G, st, ws, Inf, refμ, refvar) === :nonfinite
    @test _state_health(G, st, ws, NaN, refμ, refvar) === :nonfinite
    ri0 = G.ri[1][1]
    G.ri[1][1] = NaN
    @test !_sites_finite(G)
    @test _state_health(G, st, ws, 1e-3, refμ, refvar) === :nonfinite
    @test _state_health(G, st, ws, 1e-3, refμ, refvar; strict=false) === :nonfinite
    G.ri[1][1] = ri0
    @test _sites_finite(G)
    # a runaway magnitude (the δ ~ 1e16 / |μ| ~ 1e29 explosion class) is rejected
    # only in the strict mode: the documented spurious spike-and-slab collapse
    # (test/spikeslab_spurious.jl) legitimately passes through |μ| ~ 1e23, so the
    # default (`:auto`) must leave it alone
    μ0 = st.μ[1]
    st.μ[1] = 1e30
    @test _state_health(G, st, ws, 1e-3, refμ, refvar) === :runaway        # :strict default
    @test _state_health(G, st, ws, 1e-3, refμ, refvar; strict=false) === :ok
    st.μ[1] = μ0
    # a transient non-finite μ / Σ and a roundoff-negative marginal variance are
    # NOT rejection triggers (they have their own documented handling: the state
    # backends elide/rebuild them, `_post_sd!` clamps them)
    st.μ[1] = NaN
    @test _state_health(G, st, ws, 1e-3, refμ, refvar) === :ok
    st.μ[1] = μ0
    Σ11 = st.Σ[1, 1]
    st.Σ[1, 1] = -1e-9
    @test _state_health(G, st, ws, 1e-3, refμ, refvar) === :ok
    st.Σ[1, 1] = Σ11
    # a fresh approximation reports the same healthy verdict (nothing recorded)
    @test G.nreject == 0
    @test !occursin("nreject", sprint(show, G))
    # guard levels
    @test _guard_mode(true) === :auto && _guard_mode(false) === :off
    @test _guard_mode(:strict) === :strict
    @test_throws ArgumentError _guard_mode(:bogus)
end

@testset "state-health guard: rollback + exact resync (§7)" begin
    Random.seed!(2)
    gX = randn(5, 40); gy = rand(Bool, 40)
    M = glm_model(gX, gy, Logit(), 0.5)
    G = ep(M; maxcycles=50, tol=1e-10, verbose=false)
    _snapshot_sites!(G.ws, G)
    q0 = [copy(q) for q in G.Qi]; r0 = [copy(r) for r in G.ri]
    lz0 = copy(G.logz); lzi0 = copy(G.logZi)
    # simulate a sweep that corrupted the site parameters
    for i in eachindex(G.Qi)
        G.Qi[i] .*= 1e12
        G.ri[i] .+= 7.0
        G.logz[i] = -1e300
    end
    _restore_sites!(G.ws, G)
    @test all(G.Qi[i] == q0[i] for i in eachindex(q0))
    @test all(G.ri[i] == r0[i] for i in eachindex(r0))
    @test G.logz == lz0 && G.logZi == lzi0
    # the sites are the exact (Q, r) accumulators: the resync reproduces them
    _resync_from_sites!(G.state, G)
    Qref = G.state.τ .* M.Q0
    rref = copy(M.r0)
    for i in eachindex(G.Qi)
        A = M.sites[i].A
        Qref = Qref .+ A' * G.Qi[i] * A
        rref = rref .+ vec(A' * G.ri[i])
    end
    @test maximum(abs, G.state.Q .- Qref) < 1e-10
    @test maximum(abs, G.state.r .- rref) < 1e-10
    # same identity through `rebuild!` and on the cholesky backend
    with_q = copy(G.state.Q)
    rebuild!(G)
    @test maximum(abs, G.state.Q .- with_q) < 1e-10
    Gc = ep(M; maxcycles=50, tol=1e-10, verbose=false, backend=:cholesky)
    _resync_from_sites!(Gc.state, Gc)
    Qrefc = Gc.state.τ .* Gc.model.Q0
    for i in eachindex(Gc.Qi)
        A = Gc.model.sites[i].A
        Qrefc = Qrefc .+ A' * Gc.Qi[i] * A
    end
    @test maximum(abs, Gc.state.Q .- Qrefc) < 1e-10
end

@testset "state-health guard: healthy fits never fire — bit-identical (§7)" begin
    Random.seed!(3)
    gX = randn(6, 60); gy = rand(Bool, 60)
    M = glm_model(gX, gy, Logit(), 0.5)
    base = ep(M; maxcycles=200, tol=1e-10, verbose=false)
    @test base.status === :converged
    for kw in ((; robust=:adaptive), (; init=:zero), (; init=:quadratic),
               (; parallel=true), (; batch=4), (; backend=:cholesky))
        G = ep(M; maxcycles=200, tol=1e-10, verbose=false, kw...)
        @test G.status === :converged
        @test G.nreject == 0                      # guard silent
        @test log_ml(G; warn=false) ≈ log_ml(base; warn=false) atol=1e-8
    end
    # a fit that starts at μ = 0 (init=:zero) must not look like a runaway, and
    # neither must a legitimately huge-magnitude state (|μ| ~ 1e12)
    Mh = EPModel(1.0*Matrix{Float64}(I, 2, 2),
                 [Site(reshape([1.0, 0.0], 1, 2), 1e12, GLik(1.0)),
                  Site(reshape([0.0, 1.0], 1, 2), 1e12, GLik(1.0))])
    @test isfinite(mean(ep(Mh; maxcycles=200, tol=1e-10, verbose=false))[1])
    Gh = ep(Mh; maxcycles=200, tol=1e-10, verbose=false)
    @test Gh.nreject == 0
    @test mean(Gh)[1] ≈ 5e11
end

@testset "state-health guard: the runaway class is controlled in :strict mode (§7)" begin
    # DECONV_EP.md §7 repro: a too-steep σ² jump on the deconvolution model with a
    # coarse rank-4 rule walks the state through |μ| ~ 1e26 in one fit. `:strict`
    # rejects those cycles and retries them damped, which keeps the state orders of
    # magnitude smaller; `:off` is the legacy behaviour (nothing rejected).
    function jumped(; guard)
        M = deconv_atom_model(; n=4, σ2=25.0)
        qr = QuadRule(5)
        G = ep(M; qr=qr, maxcycles=40, tol=1e-9, damp=1.0, verbose=false)
        @test G.status === :converged && G.nreject == 0
        for s in M.sites
            GaussianEP.set_lik_hyperpar!(s.lik, :σ2, 0.86)      # the steep jump
        end
        G = warm_start(M, G)
        G = fit!(G; qr=qr, maxcycles=40, tol=1e-9, damp=1.0, verbose=false, guard=guard)
        return G
    end
    Gs = jumped(guard=:strict)
    Go = jumped(guard=:off)
    @test Gs.nreject >= 1                          # strict guard fired
    @test Go.nreject == 0                          # legacy: nothing rejected
    @test maximum(abs, Gs.state.μ) < 1e20          # ... and held the state down
    @test maximum(abs, Go.state.μ) > 1e20          # (the uncontrolled explosion)
    # both are reported honestly and neither throws
    @test Gs.status in (:maxcycles, :diverged, :converged)
    @test occursin("nreject=$(Gs.nreject)", sprint(show, Gs))
    @test !occursin("nreject", sprint(show, Go))
    # the returned state is exactly the one described by the returned sites
    _resync_from_sites!(Gs.state, Gs)
    Qref = Gs.state.τ .* Gs.model.Q0
    for i in eachindex(Gs.Qi)
        A = Gs.model.sites[i].A
        Qref = Qref .+ A' * Gs.Qi[i] * A
    end
    @test maximum(abs, Gs.state.Q .- Qref) < 1e-6 * max(1.0, maximum(abs, Qref))
end

@testset "state-health guard: a non-finite state is rejected and reported (§7)" begin
    # the guard's default (:auto) rejects only genuinely broken states; a fit that
    # enters with a non-finite site parameter is one (the accumulated Q would be
    # garbage), and it is reported instead of silently producing nonsense.
    Random.seed!(5)
    M = glm_model(randn(4, 30), rand(Bool, 30), Logit(), 0.5)
    G = ep(M; maxcycles=30, tol=1e-10, verbose=false)
    @test G.nreject == 0
    G.ri[1][1] = NaN
    G = fit!(G; maxcycles=20, tol=1e-10, verbose=false)          # must not throw
    @test G.nreject >= 1
    @test !_sites_finite(G)
    @test G.status === :diverged
    @test !isfinite(G.lastδ)
    # with the guard off the same fit is silent (legacy behaviour)
    G2 = ep(M; maxcycles=30, tol=1e-10, verbose=false)
    G2.ri[1][1] = NaN
    G2 = fit!(G2; maxcycles=20, tol=1e-10, verbose=false, guard=:off)
    @test G2.nreject == 0
end

@testset "shape trigger: silent on smooth factors, fires on thin shells (§8)" begin
    # companion rules: rank 1 → k÷2 nodes/dim, rank ≥ 2 → k−1 nodes/dim
    @test length(_shape_rule(QuadRule(20), true).x) == 10
    @test length(_shape_rule(QuadRule(20), false).x) == 19
    @test length(_shape_rule(QuadRule(5), true).x) == 4          # floor of 4 nodes
    @test length(_shape_rule(QuadRule(5), false).x) == 4
    @test _shape_rule(GaussianEP.smolyak_rule(3, 2), true) === nothing       # sparse: no companion
    @test _SHAPE_TOL > 0
    # smooth rank-1 factors: neither trigger fires (so no extra ladder work)
    for k in (20, 40)
        qr = QuadRule(k); qc = _shape_rule(qr, true)
        t = _tilted_moments_scalar_diag(Smooth1(), nothing, 0.3, 1.0, qr, false, 1.0)
        @test !_gh_underresolved(t[4], t[5], t[6], t[7], k)
        @test !_shape_mismatch_1d(Smooth1(), nothing, 0.3, 1.0, qc, t[1], t[2], t[3], 1.0)
    end
    # smooth rank-2 / rank-3 factors: silent too
    for (d, k) in ((2, 11), (2, 20), (3, 11))
        m = zeros(d); S = Matrix{Float64}(2.0*I, d, d)
        qr = QuadRule(k); qc = _shape_rule(qr, false)
        t = _tilted_quad_diag(Val(d), SmoothD(), nothing, m, S, qr, false, 1.0)
        @test !_gh_underresolved_d(t.ess, t.amax, t.reff, t.grange, k, k^d, d)
        @test !_shape_mismatch_d(SmoothD(), nothing, m, S, qc, t.lz, t.μ, t.Σ, 1.0)
    end
    # a thin shell in rank 2 passes the concentration detector (ess ≈ 4,
    # amax ≈ 0.24) — exactly the DECONV_EP.md §8 blind spot — but the shape
    # cross-check catches it
    m2 = zeros(2); S2 = Matrix{Float64}(4.0*I, 2, 2)
    qr2 = QuadRule(11); qc2 = _shape_rule(qr2, false)
    sh = ShellD(1.0, 10.0)
    t2 = _tilted_quad_diag(Val(2), sh, nothing, m2, S2, qr2, false, 1.0)
    @test !_gh_underresolved_d(t2.ess, t2.amax, t2.reff, t2.grange, 11, 121, 2)
    @test _shape_mismatch_d(sh, nothing, m2, S2, qc2, t2.lz, t2.μ, t2.Σ, 1.0)
    # ... and the rank-1 shell does fire the shape check as well
    qr1 = QuadRule(20); qc1 = _shape_rule(qr1, true)
    t1 = _tilted_moments_scalar_diag(Shell1(2.0, 10.0), nothing, 0.0, 4.0, qr1, false, 1.0)
    @test _shape_mismatch_1d(Shell1(2.0, 10.0), nothing, 0.0, 4.0, qc1, t1[1], t1[2], t1[3], 1.0)
end

@testset "shape trigger: robust=:adaptive rescues a thin-shell factor (§8)" begin
    # single rank-2 shell factor: GH11 resolves neither the shell shape nor its
    # moments (200% error in the posterior variance) and the concentration
    # detector is silent; with the shape trigger the ladder fires and the fit is
    # accurate.
    s2 = 4.0
    M = EPModel(Matrix{Float64}(I, 2, 2)/s2,
                [Site(Matrix{Float64}(I, 2, 2), nothing, ShellD(1.0, 10.0))])
    ref = shell_ref_var(s2, 10.0, 1.0, 2)
    Gp = ep(M; qr=QuadRule(11), maxcycles=100, tol=1e-10, verbose=false)          # plain
    Ga = ep(M; qr=QuadRule(11), maxcycles=100, tol=1e-10, verbose=false, robust=:adaptive)
    @test Gp.status === :converged && Ga.status === :converged
    @test abs(diag(cov(Gp))[1] - ref) / ref > 1.0      # plain: > 100% wrong
    @test abs(diag(cov(Ga))[1] - ref) / ref < 2e-2     # adaptive: < 2% wrong
    @test Ga.nreject == 0                              # the guard stayed out of it
end
