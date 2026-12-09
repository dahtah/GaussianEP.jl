# Posterior state for the EP core, behind a small interface so that different
# linear-algebra backends can be swapped in (see linear_algebra.md).
#
# The state carries the natural parameters (Q, r) of the Gaussian approximation
# q(x) ∝ exp(-.5 x'Qx + r'x) together with the derived quantities the EP loop
# needs: Σ = Q⁻¹, μ = Σr, and logdet Q (for the online log marginal likelihood).
#
# Interface (implement per backend):
#   marginal(st, A)              -> (m, S)   moments of η = A x under q
#   cavity(st, A, Qi, ri, power) -> (m, S)   cavity moments (site removed, fraction `power`)
#   apply_site!(st, A, δQ, δr)   -> Bool     rank-d update: Q += A'δQ A, r += A'δr,
#                                            Woodbury update of Σ, μ, logdetQ; false if skipped
#   sync!(st)                             resync Σ, μ, logdetQ from Q (drift control)
#   Σa(st, a)                            Σ * a  (matvec for DenseState, triangular
#                                        solves for CholeskyState)
#   reset!(st, Q, r)                     replace (Q, r) wholesale (warm starts)
#   mean(st), cov(st), logdet(st), quadform(st)   quadform = r'Σr = r'μ
#
# NB: on SparseState, `cov(st) = st.Σ` serves Σ from the CHOLMOD factor and
# materializes the DENSE inverse (O(p³) time, O(p²) memory) — read-only
# external use. The public `cov(G::EPApprox)` therefore refuses on that
# backend and points to var(G)/se(G) (cheap: Takahashi) and to this accessor
# (src/ep.jl); the cheap marginal variances are `marginal_variances(st)`.
#   logZ(st)                              log ∫ exp(-.5 x'Qx + r'x) dx
#
# SparseState (scenario 3B of linear_algebra.md, everything sparse — Ising /
# gas / GMRF on a grid): the sparse Q, r are the source of truth; a CHOLMOD
# factor (stdlib SparseArrays.CHOLMOD) is cached. Since the sparsity pattern of
# Q = Q0 + Σᵢ AᵢQᵢAᵢ' is constant across EP iterations (only values change),
# the fill-reducing ordering (AMD) + symbolic analysis run ONCE (cached in F,
# with a pattern fingerprint; re-analyzed only if the pattern changes) and every
# refactor is numeric-only via `ldlt!(F, A)` — 1.3–2.5× cheaper than a fresh
# `ldlt`. Rank-1 site applies outside frozen sweeps use an in-place CHOLMOD
# up/downdate (`lowrankupdowndate!`, update vector in the permuted order) —
# O(nnz(L) on the etree path of supp(a)), 0.002–0.03 ms with sparse site rows
# vs 0.2–5 ms per numeric refactor — so sequential EP no longer refactorizes
# per site; Q is updated in parallel and an exact refactor from Q runs every
# `resync` cycles (drift control). Rank-d site applies (sparse A) use a
# rank-d low-rank update of the factor — d sequential rank-1 updowns via the
# eigendecomposition of the d×d δQ (`_updown_rankd!`) — with μ/logdetQ
# refreshed from the updowned factor (one solve), falling back to a full
# refactor from Q whenever an updown fails or the sweep is frozen. Inside
# frozen (Jacobi/cache) sweeps the factor is NOT updowned (cavities must see
# the sweep-start factor): updates accumulate into Q and the factor is
# refactored (numeric-only) at thaw. PD pre-check K = 1 + s·δq > 0 before
# accepting a negative-δq update (rank-d: isposdef(I + SAA·δQ)), plus an
# `issuccess` check after every updown (a failed CHOLMOD downdate corrupts the
# factor silently → mark stale, refactor with shift on next read). Per-site
# Σa solves go through reusable per-thread CHOLMOD dense workspaces
# (`_solve_a_into!`, #7a) instead of ldiv!'s per-call Y/E allocation. No new
# dependency: CHOLMOD is in the SparseArrays stdlib on Julia 1.13.
#
# The state also carries `τ`, the scale of the base measure: the model's Q0 is
# interpreted as the UNSCALED base and the effective prior precision matrix is
# τ·Q0 (τ = 1 by default, so a model with Q0 already scaled is unaffected).
# `set_tau!` (src/regpath.jl) changes τ in place — Q ← Q + (τ_new − τ_old)·Q0,
# one refactorisation, no per-site loop — which is how glm_regpath traverses
# the regularisation path without rebuilding the model or the EPApprox.
#
# DenseState implements the interface for a full (dense) Q via rank-d Woodbury
# updates — the "Q is a full matrix" case. The constructor EPState(Q0, r0;
# backend) is the dispatch hook for the backends: sparse Q0 (SparseMatrixCSC,
# or Diagonal) defaults to SparseState under :auto and also accepts :sparse,
# while a DENSE Q0 with backend=:sparse is rejected with an ArgumentError (a
# dense Q0 would give Q a full sparsity pattern — use :auto/:dense there).

abstract type AbstractEPState end

mutable struct DenseState{T} <: AbstractEPState
    Q :: Matrix{T}
    Σ :: Matrix{T}
    μ :: Vector{T}
    r :: Vector{T}
    logdetQ :: T
    τ :: T          # scale of the base measure: effective Q0 = τ·Q0 (default 1)
end

# --- constructor dispatch (the sparse-case hook) ---
# backend=:auto (default) -> SparseState for sparse Q0, DenseState otherwise;
# :dense -> DenseState (Woodbury), :cholesky -> CholeskyState (exact rank-1
# lowrankupdate!/lowrankdowndate! on the factor, no drift), :sparse -> SparseState.
# TRAP GUARD: backend=:sparse with a DENSE Q0 used to be silently accepted —
# sparse(Q0) of a dense matrix keeps all p² entries, so Q would get a full
# sparsity pattern and the CHOLMOD backend would be strictly slower than the
# dense one for no benefit. Reject it here (SparseMatrixCSC and Diagonal Q0
# have their own, more specific methods below and remain allowed with :sparse).
function EPState(Q0::AbstractMatrix, r0::AbstractVector; backend::Symbol=:auto)
    backend === :sparse && throw(ArgumentError(
        "backend=:sparse requires a sparse Q0 (SparseMatrixCSC or Diagonal), got $(typeof(Q0)). " *
        "A dense Q0 gives Q a full sparsity pattern, so the sparse CHOLMOD backend would be " *
        "strictly slower than the dense one. Use backend=:auto (the default) or backend=:dense instead."))
    return backend === :cholesky ? CholeskyState(Q0, r0) : DenseState(Q0, r0)
end
EPState(Q0::SparseMatrixCSC, r0::AbstractVector; backend::Symbol=:auto) =
    backend === :dense ? DenseState(Q0, r0) :
    backend === :cholesky ? CholeskyState(Q0, r0) : SparseState(Q0, r0)
EPState(Q0::Diagonal, r0::AbstractVector; backend::Symbol=:auto) =
    backend === :sparse ? SparseState(Q0, r0) : DenseState(Q0, r0)

# Σa(st, a) = Σ * a — the one matvec the EP hot path needs per site
Σa(st::DenseState, a::AbstractVector) = st.Σ * a

function DenseState(Q0::AbstractMatrix, r0::AbstractVector)
    Q = Matrix{Float64}(Q0)
    r = Vector{Float64}(r0)
    C = try
        cholesky(Symmetric(Q))
    catch e
        e isa PosDefException || rethrow()
        # PSD-singular base (intrinsic GMRF, src/intrinsic.jl): the site-init
        # phase runs against a pseudo-inverse placeholder (null eigenvalues
        # clamped to a floor); the exact Σ/logdetQ are restored by the sync!
        # once the constraint site has been applied (EPApprox constructor)
        F = eigen(Symmetric(Q))
        floor = max(maximum(F.values), 1.0) * 1e-12
        Σp = Matrix(Symmetric(F.vectors * Diagonal(1 ./ clamp.(F.values, floor, Inf)) * F.vectors'))
        return DenseState{Float64}(Q, Σp, Σp * r, r, sum(log, clamp.(F.values, floor, Inf)), 1.0)
    end
    Σ = inv(Symmetric(Q))
    μ = Σ * r
    logdetQ = 2 * sum(log, diag(C.L))   # full logdet of Q
    DenseState{Float64}(Q, Σ, μ, r, logdetQ, 1.0)
end

# --- accessors ---
Statistics.mean(st::DenseState) = copy(st.μ)
Statistics.cov(st::DenseState) = st.Σ
LinearAlgebra.logdet(st::DenseState) = st.logdetQ
quadform(st::DenseState) = dot(st.r, st.μ)          # r'Σr = r'μ
logZ(st::DenseState) = 0.5*(length(st.r)*log(2π) - st.logdetQ + quadform(st))
dim(st::DenseState) = size(st.Q, 1)

# cheap O(p²) drift indicator for show: max_j |(ΣQ)_{jj} − 1|. The exact
# drift(st) below needs an O(p³) inversion of Q — too expensive for show.
function _show_drift(st::DenseState)
    p = size(st.Q, 1)
    d = 0.0
    @inbounds for j in 1:p
        d = max(d, abs(dot(view(st.Σ, j, :), view(st.Q, :, j)) - 1))
    end
    return d
end

# compact one-line show — all fields are plain (no getproperty override on
# DenseState), no factorization/inversion
function Base.show(io::IO, st::DenseState)
    print(io, typeof(st), ": dim=$(dim(st)), logdetQ=$(st.logdetQ), drift=$(_show_drift(st)), τ=$(st.τ)")
end

function Base.show(io::IO, ::MIME"text/plain", st::DenseState)
    show(io, st)
    print(io, "\n  μ: $(dim(st))-vector, ‖μ‖=$(norm(st.μ)), ‖r‖=$(norm(st.r))")
end

# inverse of a small (d×d, d ≤ 3) symmetric PD matrix, Cholesky-based with an
# eigenvalue-clamp fallback (keeps the cavity finite if the shrink floor is hit)
function _small_pd_inv(S::Symmetric)
    try
        C = cholesky(S)
        return C \ (C' \ Matrix{Float64}(I, size(S, 1)))
    catch
        F = eigen(S)
        return Symmetric(F.vectors * Diagonal(1 ./ clamp.(F.values, 1e-12, Inf)) * F.vectors')
    end
end

# --- interface: marginal and cavity ---
# NB: method parameters are typed (`A::AM where AM<:AbstractMatrix`, ...) so the
# bodies infer concretely — an `::AbstractMatrix` parameter makes every BLAS
# call inside dispatch dynamically (perf_gap.md §3).

marginal(st::DenseState, A::AM) where AM<:AbstractMatrix = (A * st.μ, Symmetric(A * st.Σ * A'))

# cavity moments of η = A x with a fraction `power` of the site (Qi, ri) removed:
#   Λc = S⁻¹ - t·Qi ,  λc = S⁻¹m - t·ri ,  shrink t until Λc is PD
function cavity(st::DenseState, A::AM, Qi::QM, ri::RV, power::Float64=1.0) where {AM<:AbstractMatrix, QM<:AbstractMatrix, RV<:AbstractVector}
    S = Symmetric(A * st.Σ * A')
    m = A * st.μ
    if !all(isfinite, S) || !all(isfinite, m) || !isposdef(S)
        # Σ drifted to garbage / lost PD (aggressive fractional-EP updates on
        # non-log-concave targets): rebuild from Q once, then clamp below
        sync!(st)
        S = Symmetric(A * st.Σ * A')
        m = A * st.μ
    end
    Si = _small_pd_inv(S)
    QiS = Symmetric(Qi)
    λmaxQi = maximum(eigvals(QiS))
    # adaptive floor: any t ≤ λmin(S⁻¹)/λmax(Qi) keeps Λc = S⁻¹ - t·Qi PD by
    # construction; halve from `power` down to that floor (pois_stability.md §5b)
    t_min = λmaxQi > 0 ? 0.99 * minimum(eigvals(Si)) / λmaxQi : 0.0
    t = power
    Λc = Symmetric(Si - t*QiS)
    t_min = max(t_min, 0.0)          # terminate even if S was not PD (t_min < 0)
    while !isposdef(Λc) && t > t_min
        t /= 2
        Λc = Symmetric(Si - t*QiS)
    end
    λc = Si * m - t * ri
    Sc = _small_pd_inv(Λc)
    (m = Sc * λc, S = Sc)
end

# scalar (rank-1) cavity: a is a p-vector, qi/ri the scalar site params.
# Same math as the matrix cavity above, without any small-matrix overhead.
function cavity(st::DenseState, a::AV, qi::Real, ri::Real, power::Float64=1.0) where AV<:AbstractVector
    Sa = st.Σ * a
    s = dot(a, Sa)
    m = dot(a, st.μ)
    if !(s > 0) || !isfinite(s)      # Σ not PD in direction a: resync once
        sync!(st)
        Sa = st.Σ * a
        s = dot(a, Sa)
        m = dot(a, st.μ)
        !(s > 0) && (s = 1e-12)      # last resort: huge cavity variance
    end
    Si = 1 / s
    t_min = qi > 0 ? max(0.99 * Si / qi, 0.0) : 0.0
    t = power
    Λc = Si - t * qi
    while Λc <= 0 && t > t_min
        t /= 2
        Λc = Si - t * qi
    end
    λc = Si * m - t * ri
    Sc = 1 / Λc
    (m = [Sc * λc], S = reshape([Sc], 1, 1))
end

# --- interface: rank-d site update (Woodbury) ---

# Q += A'δQ A  ⟹  Σ -= ΣA' δQ (I + AΣA'δQ)⁻¹ AΣ ,  logdet Q += logdet(I + AΣA'δQ)
# (determinant lemma — exact when Σ = Q⁻¹, approximate under Woodbury drift, which
# is why sync! exists). PD backtracking: halve (δQ, δr) until K = I + AΣA'δQ is PD.
function apply_site!(st::DenseState, A::AM, δQ::DQM, δr::DRV; rmax::Float64=1e12) where {AM<:AbstractMatrix, DQM<:AbstractMatrix, DRV<:AbstractVector}
    SA = st.Σ * A'                       # p×d
    SAA = A * SA                         # d×d
    δQ = copy(δQ); δr = copy(δr)
    # non-finite proposals are a no-op for that component
    all(isfinite, δQ) || fill!(δQ, zero(eltype(δQ)))
    all(isfinite, δr) || fill!(δr, zero(eltype(δr)))
    K = I + SAA * δQ
    # Q + A'δQ A stays PD iff K = I + AΣA'δQ is PD (determinant lemma); backtrack
    # δ if not. K is NONSYMMETRIC for d > 1 (SAA·δQ ≠ δQ·SAA), so isposdef of
    # the symmetric part alone does not imply det K > 0 — check both (the
    # logdet below would throw DomainError on det K < 0). The backtracking
    # also guards δr (a garbage cavity can produce δr ~ 1e27 with δQ ≈ 0):
    # halve both until K is PD, det K > 0 and |δr| ≤ rmax.
    ld, sgn = logabsdet(Matrix(K))
    # ok = PD proxy + det K safely positive (not underflowed: an ill-conditioned
    # K can pass det > 0 yet make the LU in δQ/K hit an exact zero pivot)
    _kok(ld, sgn, K) = sgn > 0 && isfinite(ld) && ld > -600 && isposdef(Symmetric(K))
    while (!_kok(ld, sgn, K) || maximum(abs.(δr)) > rmax) &&
          (maximum(abs.(δQ)) > 1e-14 || maximum(abs.(δr)) > rmax)
        δQ ./= 2
        δr ./= 2
        K = I + SAA * δQ
        ld, sgn = logabsdet(Matrix(K))
    end
    (_kok(ld, sgn, K) && maximum(abs.(δr)) <= rmax) || return nothing  # skip
    Kinv = try
        inv(Matrix(K))
    catch
        return nothing                  # LU failed despite the guards: skip
    end
    st.Q .+= A' * δQ * A
    st.r .+= A' * δr
    st.logdetQ += ld                            # determinant lemma; det K > 0 guaranteed above
    st.Σ .-= SA * (δQ * Kinv) * SA'
    # NB: no `st.Σ .= Symmetric(st.Σ)` here — the Woodbury update above is
    # symmetric up to roundoff (SA*(δQ/K)*SA' is a symmetric product), and the
    # full p² copy cost ~20 KB and ~5 µs per site update in the EP hot loop
    # (perf_gap.md §3); sync! every `resync` cycles controls the drift.
    st.μ .= st.Σ * st.r
    return (δQ, δr)                      # the applied change
end

# rank-1 fast path (GLM sites, A = a'): scalar cavity arithmetic + BLAS.ger!,
# same math as the generic path with d=1 but without forming d×d matrices
function apply_site!(st::DenseState, a::AV, δq::Real, δr::Real; rmax::Float64=1e12) where AV<:AbstractVector
    Sa = st.Σ * a
    Sa = Sa isa AbstractSparseVector ? Vector(Sa) : Sa
    apply_site!(st, a, δq, δr, Sa, dot(a, Sa); rmax=rmax)
end

# rank-1 apply with the matvec Sa = Σa and s = a'Σa precomputed (shared with
# the cavity computation in the fused hot path — saves one O(p²) matvec per
# site, perf_gap.md §7.3)
function apply_site!(st::DenseState, a::AV, δq::Real, δr::Real, Sa::Vector{Float64}, s::Float64; rmax::Float64=1e12) where AV<:AbstractVector
    if a isa AbstractSparseVector            # sparse site row on a dense backend
        a = Vector(a)
    end
    isfinite(δq) || (δq = 0.0)
    isfinite(δr) || (δr = 0.0)
    if !(s > 0) || !isfinite(s)
        return nothing               # cannot validate PD-ness of the update
    end
    K = 1 + s*δq
    while (K <= 0 || abs(δr) > rmax) && (abs(δq) > 1e-14 || abs(δr) > rmax)
        δq /= 2
        δr /= 2
        K = 1 + s*δq
    end
    (K > 0 && abs(δr) <= rmax) || return nothing
    rSa = dot(Sa, st.r)                  # a'Σr = a'μ, needed for the O(p) μ update
    BLAS.ger!(δq, a, a, st.Q)            # Q += δq a a'
    st.r .+= δr .* a
    st.logdetQ += log(K)
    c = δq / K
    BLAS.ger!(-c, Sa, Sa, st.Σ)          # Σ -= (δq/K) (Σa)(Σa)'
    # O(p) incremental μ update instead of the O(p²) matvec μ = Σr
    # (algebraically identical: μ⁺ = (Σ - c Sa Sa')(r + δr a)
    #  = μ + (δr - c(Sa'r + δr s)) Sa — same formula as legacy update_approx!,
    #  perf_gap.md §3). ger! keeps Σ exactly symmetric, so no Symmetric copy.
    st.μ .+= (δr - c*(rSa + δr*s)) .* Sa
    return (δq, δr)
end

# --- rank-B fused apply (mini-batch / full-Jacobi sweeps on the dense backend) ---
# One Woodbury update for Q += A Diagonal(δq) A', r += A δr with A a p×B matrix
# whose columns are the site rows a_i. With SA = ΣA (p×B), SAA = A'SA (B×B),
# D = Diagonal(δq), the Woodbury kernel is K = I + SAA·D — nonsymmetric in
# general. Use instead the symmetric M = D⁻¹ + SAA: by Sylvester,
#   det K = det(D)·det(M),   K⁻¹ = D⁻¹ M⁻¹   (so D·K⁻¹ = M⁻¹),
# and for δq > 0, K has positive eigenvalues iff M is PD. One Cholesky
# factorisation of M therefore gives the PD test, logdet K = logdet M + Σ log|δq|,
# and the inverse M⁻¹ = C\I used in the updates:
#   Σ -= SA_J M⁻¹ SA_J',  logdetQ += logdet K,
#   μ += SA δr − SA_J M⁻¹ (t_J + SAA[J,:] δr),  t = SA'r (OLD r).
# Algebraically identical to B sequential rank-1 applies (both are the exact
# Woodbury identity for the combined update), but O(p²) memory traffic on Σ/Q
# (one gemm pass each) instead of O(B p²) (B gers). Returns nothing — caller
# falls back to per-site applies with PD backtracking — when M is not PD,
# det K ≤ 0, or |δr| exceeds rmax.
# `w` (optional BatchWS from the EP workspace) supplies reusable buffers:
# SA/AJ/SAJ/AJ2/Σt/μt are p×B, SAA/SAAJ/M/Minv are B×B, t/u/tmp are B.
function apply_sites!(st::DenseState, A::AbstractMatrix, δq::AbstractVector, δr::AbstractVector; rmax::Float64=1e12, w=nothing)
    all(isfinite, δq) || return nothing
    all(isfinite, δr) || return nothing
    maximum(abs.(δr)) <= rmax || return nothing
    p, B = size(A)
    T = eltype(st.Σ)
    # exact-size views into the (possibly larger, grow-only) workspace buffers,
    # so partial batches (B < workspace size) don't hit DimensionMismatch in mul!
    SA   = w === nothing ? Matrix{T}(undef, p, B)  : view(_wsmat!(w.SA, p, B), :, 1:B)
    t    = w === nothing ? Vector{T}(undef, B)      : view(_wsvec!(w.t, B), 1:B)
    mul!(SA, st.Σ, A)                               # SA = ΣA, p×B
    mul!(t, SA', st.r)                              # t = SA'r — MUST use the OLD r
    # columns with δq == 0 don't enter Q (D⁻¹ undefined there); they only
    # contribute to r (and hence μ) — handle them separately
    J = findall(!iszero, δq)
    if isempty(J)
        st.r .+= A * δr
        st.μ .+= SA * δr                            # μ⁺ = Σ r⁺ with Σ unchanged
        return (δq, δr)
    end
    d = δq[J]                                       # b = |J|
    all(isfinite, 1 ./ d) || return nothing
    b = length(J)
    SAA  = w === nothing ? Matrix{T}(undef, B, B)  : view(_wsmat!(w.SAA, B, B), 1:B, 1:B)
    mul!(SAA, A', SA)                               # B×B, symmetric up to roundoff
    if w === nothing
        AJ   = A[:, J]
        SAJ  = SA[:, J]
        SAAJ = Matrix(SAA[J, J])
    else
        # in-place column gathers into the workspace buffers — indexing with
        # a vector (A[:, J]) allocates a p×b matrix per batch, which dominated
        # the mini-batch allocation profile (perf_alloc.md §5)
        AJb  = _wsmat!(w.AJ, p, B)
        SAJb = _wsmat!(w.SAJ, p, B)
        AJ   = view(AJb, :, 1:b)
        SAJ  = view(SAJb, :, 1:b)
        for (lj, j) in enumerate(J)
            copyto!(view(AJb, :, lj), view(A, :, j))
            copyto!(view(SAJb, :, lj), view(SA, :, j))
        end
        SAAJb = _wsmat!(w.SAAJ, B, B)
        SAAJ  = view(SAAJb, 1:b, 1:b)
        for (lj, j) in enumerate(J), (lk, k) in enumerate(J)
            SAAJb[lj, lk] = SAA[j, k]
        end
    end
    M    = w === nothing ? Matrix{T}(undef, b, b)  : view(_wsmat!(w.M, B, B), 1:b, 1:b)
    Minv = w === nothing ? Matrix{T}(undef, b, b)  : view(_wsmat!(w.Minv, B, B), 1:b, 1:b)
    u    = w === nothing ? Vector{T}(undef, b)     : view(_wsvec!(w.u, B), 1:b)
    tmp  = w === nothing ? Vector{T}(undef, B)     : view(_wsvec!(w.tmp, B), 1:B)  # length B (SAA*δr)
    μv   = w === nothing ? Vector{T}(undef, p)     : view(_wsvec!(w.μv, p), 1:p)   # length p
    if all(>(0), d)
        # common case (sites add precision): M = D⁻¹ + SAAJ is symmetric and,
        # for D > 0, K = I + SAAJ·D has positive eigenvalues iff M is PD — one
        # Cholesky factorisation gives the PD test, logdet K = logdet M + Σ log d,
        # and the inverse M⁻¹ = D·K⁻¹ = C\I
        M .= Diagonal(1 ./ d) .+ SAAJ
        C = try
            cholesky(Symmetric(M))
        catch
            return nothing              # M not PD → update would make Q indefinite
        end
        ld = 2 * sum(log, diag(C.L)) + sum(log, d)
        (isfinite(ld) && ld > -600) || return nothing
        # identity RHS from the workspace buffer (a fresh Matrix{I} per batch
        # showed up in the allocation profile); w.Ib is maintained identity
        Ib = w === nothing ? Matrix{T}(I, b, b) : view(w.Ib, 1:b, 1:b)
        ldiv!(Minv, C, Ib)             # Minv = M⁻¹ = D·K⁻¹
    else
        # mixed-sign d: K = I + SAAJ·D is nonsymmetric but similar to the
        # symmetric S = I + L'·D·L with SAAJ ≈ L·L' (SAAJ is PSD): K = L·S·L⁻¹.
        # One Cholesky of S gives the PD test (S PD ⟺ all eigs of K > 0 ⟺
        # Q⁺ = Q + A_J D A_J' stays PD) and logdet K = logdet S; the inverse is
        # K⁻¹ = L·S⁻¹·L⁻¹ (NOT L·S⁻¹·L'), and M⁻¹ = D·K⁻¹ (M = K·D⁻¹).
        ε = 1e-12 * max(tr(SAAJ), 1.0) / b
        # all temporaries live in the M / Minv workspace buffers (they are
        # not needed until M⁻¹ is assembled at the end); w === nothing keeps
        # the simple allocating version
        if w === nothing
            Lc = try
                cholesky(Symmetric(Matrix(SAAJ) + ε * I))
            catch
                return nothing
            end
            L = Lc.L
            S = I + L' * Diagonal(d) * L   # symmetric, similar to K = I + SAAJ·D
        else
            M .= SAAJ
            @inbounds for i in 1:b
                M[i, i] += ε
            end
            Lc = try
                cholesky(Symmetric(M))
            catch
                return nothing
            end
            L = Lc.L
            # S = I + L'·D·L into Minv. NB: the product MUST go through mul! —
            # a broadcast like `Minv .= Diagonal(d) .* L` reads the STALE upper
            # triangle of the Cholesky factor (LowerTriangular masks in
            # getindex, not in broadcast), corrupting S
            mul!(M, Diagonal(d), L)      # M = D·L
            mul!(Minv, L', M)            # Minv = L'·D·L
            @inbounds for i in 1:b
                Minv[i, i] += 1
            end
        end
        C = try
            cholesky(Symmetric(w === nothing ? S : Minv))  # fails ⟺ S not PD ⟺ K not PD → fallback
        catch
            return nothing
        end
        ld = 2 * sum(log, diag(C.L))    # logdet K = logdet S (similar matrices)
        (isfinite(ld) && ld > -600) || return nothing
        Ib = w === nothing ? Matrix{T}(I, b, b) : view(w.Ib, 1:b, 1:b)
        ldiv!(SAAJ, C, Ib)             # SAAJ (no longer needed) = S⁻¹
        mul!(M, L, SAAJ)                # M = L S⁻¹
        rdiv!(M, LowerTriangular(L))    # M = L S⁻¹ L⁻¹ = K⁻¹
        lmul!(Diagonal(d), M)           # M = D K⁻¹ = M⁻¹  (M = K D⁻¹ ⟹ M⁻¹ = D K⁻¹)
        copyto!(Minv, M)
    end
    # Q += A_J Diagonal(d) A_J'  (one gemm pass over Q)
    if w === nothing
        mul!(st.Q, AJ .* d', AJ', 1.0, 1.0)
    else
        AJ2 = view(_wsmat!(w.AJ2, p, B), :, 1:b)
        copyto!(AJ2, AJ); AJ2 .*= d'
        mul!(st.Q, AJ2, AJ', 1.0, 1.0)
    end
    st.r .+= A * δr
    st.logdetQ += ld
    # Σ -= SA_J M⁻¹ SA_J'  (one gemm pass over Σ); temp Σt = M⁻¹ SA_J' is b×p
    Σt = w === nothing ? Minv * SAJ' : mul!(view(_wsmat!(w.Σt, B, p), 1:b, :), Minv, SAJ')
    mul!(st.Σ, SAJ, Σt, -1.0, 1.0)
    # exact μ update: μ⁺ = Σ⁺ r⁺ = μ + SA δr − SA_J M⁻¹ (t_J + SAA[J,:] δr)
    mul!(tmp, SAA, δr)                  # tmp = SAA δr (B)
    u .= view(t, J) .+ view(tmp, J)
    mul!(view(tmp, 1:b), Minv, u)       # tmp[1:b] = M⁻¹ u  (no aliasing with u)
    copyto!(u, view(tmp, 1:b))
    mul!(μv, SA, δr)
    st.μ .+= μv
    mul!(μv, SAJ, u)
    st.μ .-= μv
    return (δq, δr)                     # the applied change
end

# workspace buffer helpers: grow to at least (r, c) / n and return
_wsmat!(m::Matrix{T}, r::Int, c::Int) where T = (size(m, 1) >= r && size(m, 2) >= c) ? m : zeros(T, r, c)
_wsvec!(v::Vector{T}, n::Int) where T = length(v) >= n ? v : zeros(T, n)

# --- interface: replace (Q, r) wholesale (warm starts across hyperparameters) ---
function reset!(st::DenseState, Q::AbstractMatrix, r::AbstractVector)
    st.Q .= Q
    st.r .= r
    sync!(st)
    return st
end

# --- interface: resync from Q (Woodbury drift control) ---
function sync!(st::DenseState)
    C = try
        cholesky(Symmetric(st.Q))
    catch
        # Q drifted non-PD between syncs (a downdate that passed the K-guard
        # against a drifted Σ). Project onto the PSD cone and continue instead
        # of throwing. The clamp floor must be RELATIVE to the spectrum
        # (1e-12·λmax): an absolute 1e-12 floor is below the reconstruction
        # roundoff (ε·λmax·√p) whenever λmax is large — the spike-slab
        # all-included collapse has λ ~ 1e25, where the negative eigenvalues
        # are roundoff-relative (−1e9) and an absolute floor leaves the
        # reconstruction non-PD, crashing the second cholesky.
        F = eigen(Symmetric(st.Q))
        all(isfinite, F.values) || throw(ErrorException("sync!: Q has non-finite eigenvalues; state unrecoverable, refit"))
        floor = 1e-12 * maximum(abs, F.values)
        st.Q .= Symmetric(F.vectors * Diagonal(clamp.(F.values, floor, Inf)) * F.vectors')
        cholesky(Symmetric(st.Q))
    end
    # Σ = Q⁻¹. An exploded state can make Q numerically singular (LAPACK "zero
    # pivot"): instead of throwing SingularException out of fit! (DECONV_EP.md
    # §7), fall back to the eigen inverse with a RELATIVE clamp — the state stays
    # finite (huge), which is exactly what the fit loop's health guard and the
    # per-site quadrature diagnostics are meant to see.
    okΣ = try
        st.Σ .= inv(Symmetric(st.Q))
        true
    catch
        false
    end
    if !okΣ
        F = eigen(Symmetric(st.Q))
        all(isfinite, F.values) || throw(ErrorException("sync!: Q has non-finite eigenvalues; state unrecoverable, refit"))
        floor = 1e-12 * maximum(abs, F.values)
        st.Σ .= F.vectors * Diagonal(1 ./ clamp.(F.values, floor, Inf)) * F.vectors'
    end
    st.μ .= st.Σ * st.r
    st.logdetQ = 2 * sum(log, diag(C.L))
    return st
end

# diagnostic: how far Σ has drifted from Q⁻¹
function drift(st::DenseState)
    return maximum(abs.(st.Σ .- inv(Symmetric(st.Q))))
end

# posterior std devs sqrt(diag Σ) into buf, for the crit=:rel convergence
# criterion. O(p) here — Σ is maintained explicitly.
function _post_sd!(buf::AbstractVector, st::DenseState)
    Σ = st.Σ
    @inbounds for i in eachindex(buf)
        # clamp: Woodbury drift can make a diagonal entry transiently ≤ 0;
        # the floor keeps δ_rel large (no premature stop) instead of NaN
        buf[i] = sqrt(max(Σ[i, i], 1e-12))
    end
    return true
end

# ---------------------------------------------------------------------------
# CholeskyState: the Cholesky factor of Q is the source of truth (no Woodbury
# drift). Rank-1 site updates use LinearAlgebra.lowrankupdate!/lowrankdowndate!
# (Givens-based, O(p²), in-place on the factor); rank-d updates are applied as d
# sequential rank-1 updates along the eigenvectors of δQ. The PD condition
# K = 1 + s·δq > 0 is checked BEFORE downdating — it is exactly the condition
# under which lowrankdowndate! cannot throw, so the factor is never corrupted.
# Cavities and Σa use triangular solves (C \ a = Q⁻¹a). No resync needed in
# exact arithmetic; sync! only re-factors to clean roundoff (linear_algebra.md §2).
# ---------------------------------------------------------------------------
mutable struct CholeskyState{T} <: AbstractEPState
    C :: Cholesky{T, Matrix{T}}   # Q = C.L * C.L' (or U'U)
    r :: Vector{T}
    μ :: Vector{T}
    logdetQ :: T
    τ :: T          # scale of the base measure: effective Q0 = τ·Q0 (default 1)
end

function CholeskyState(Q0::AbstractMatrix, r0::AbstractVector)
    Q = Matrix{Float64}(Q0)
    r = Vector{Float64}(r0)
    C = try
        cholesky(Symmetric(Q))
    catch e
        e isa PosDefException || rethrow()
        # PSD-singular base (intrinsic GMRF, src/intrinsic.jl): factor Q + εI as
        # an init-phase placeholder (the constraint site applied during the init
        # pins the null direction; the O(ε) offset is negligible at ε = 1e-10·scale)
        ε = 1e-10 * max(1.0, sum(abs, diag(Q)) / max(size(Q, 1), 1))
        cholesky(Symmetric(Q + ε*I))
    end
    μ = C \ r
    logdetQ = 2 * sum(log, diag(C.factors))
    CholeskyState{Float64}(C, r, μ, logdetQ, 1.0)
end

# compat: G.Q / G.Σ forwarding (EPApprox getproperty calls getproperty on the
# state) — materialised on demand, O(p³), only for read-only external use
function Base.getproperty(st::CholeskyState, s::Symbol)
    if s === :Q
        return Matrix(getfield(st, :C))
    elseif s === :Σ
        return inv(getfield(st, :C))
    end
    return getfield(st, s)
end

Statistics.mean(st::CholeskyState) = copy(st.μ)
Statistics.cov(st::CholeskyState) = inv(st.C)
LinearAlgebra.logdet(st::CholeskyState) = st.logdetQ
quadform(st::CholeskyState) = dot(st.r, st.μ)
logZ(st::CholeskyState) = 0.5*(length(st.r)*log(2π) - st.logdetQ + quadform(st))
dim(st::CholeskyState) = length(st.r)
Σa(st::CholeskyState, a::AbstractVector) = st.C \ a    # Q⁻¹a, two triangular solves
drift(st::CholeskyState) = 0.0                          # factor is exact by construction

# posterior std devs sqrt(diag Σ) into buf from the Cholesky factor L (Q = L L'):
#   diag(Q⁻¹) = column squared norms of L⁻¹  (d_i = Σ_k (L⁻¹)_{ki}²),
# computed by one triangular solve L X = I (X = L⁻¹, lower triangular, O(p³/3)
# — same order as the refactorization at sync points, where this is called).
# NB: the old O(p²) recurrence d_i = (1 + Σ_{k>i} L_ki² d_k)/L_ii² is NOT an
# identity for diag((LL')⁻¹) — it is wrong even at cond(Q) = 3 (verified against
# inv: 3×3 example L = [1 0 0; 1 1 0; 1 1 1] gives d₁ = 4 vs true 2).
function _post_sd!(buf::AbstractVector, st::CholeskyState)
    L = st.C.L          # proper lower-triangular view (factors stores only one triangle)
    p = size(L, 1)
    X = Matrix(L) \ Matrix{Float64}(I, p, p)     # L⁻¹
    @inbounds for i in 1:p
        acc = 0.0
        for k in i:p
            x = X[k, i]
            acc += x * x
        end
        buf[i] = sqrt(max(acc, 1e-12))   # clamp: keep δ_rel finite/large if factor broke
    end
    return true
end

# per-cycle variant: dense/sparse refresh every cycle (cheap); the exact
# cholesky refresh is O(p³/6) (one triangular solve), so it runs only at the
# sync cadence — between syncs the last good sd is kept (return false), same
# semantics as the sparse backend's stale/frozen no-op
_post_sd!(buf, st::AbstractEPState, c::Int, resync::Int) = _post_sd!(buf, st)
function _post_sd!(buf::AbstractVector, st::CholeskyState, c::Int, resync::Int)
    (c == 1 || c % resync == 0) || return false
    return _post_sd!(buf, st)
end

# compact one-line show. NB: do NOT touch st.Q / st.Σ here — the getproperty
# above materializes Q (O(p²)) resp. Σ = C⁻¹ (O(p³)); only the maintained
# scalars/vectors are read, so show stays cheap (no factorization, no inversion)
function Base.show(io::IO, st::CholeskyState)
    print(io, typeof(st), ": dim=$(dim(st)), logdetQ=$(st.logdetQ), τ=$(st.τ)")
end

function Base.show(io::IO, ::MIME"text/plain", st::CholeskyState)
    show(io, st)
    print(io, "\n  μ: $(dim(st))-vector, ‖μ‖=$(norm(st.μ)), ‖r‖=$(norm(st.r))")
end

function reset!(st::CholeskyState, Q::AbstractMatrix, r::AbstractVector)
    st.C = cholesky(Symmetric(Matrix{Float64}(Q)))
    st.r .= r
    LinearAlgebra.ldiv!(st.μ, st.C, st.r)
    st.logdetQ = 2 * sum(log, diag(st.C.factors))
    return st
end

function sync!(st::CholeskyState)
    st.C = cholesky(Symmetric(Matrix(st.C)))   # re-factor: clean roundoff only
    LinearAlgebra.ldiv!(st.μ, st.C, st.r)
    st.logdetQ = 2 * sum(log, diag(st.C.factors))
    return st
end

marginal(st::CholeskyState, A::AM) where AM<:AbstractMatrix =
    (A * st.μ, Symmetric(A * (st.C \ A')))

function cavity(st::CholeskyState, a::AV, qi::Real, ri::Real, power::Float64=1.0) where AV<:AbstractVector
    Sa = Σa(st, a)
    s = dot(a, Sa)
    m = dot(a, st.μ)
    if !(s > 0) || !isfinite(s)      # factor roundoff: re-factor once
        sync!(st)
        Sa = Σa(st, a); s = dot(a, Sa); m = dot(a, st.μ)
        !(s > 0) && (s = 1e-12)
    end
    Si = 1 / s
    t_min = qi > 0 ? max(0.99 * Si / qi, 0.0) : 0.0
    t = power
    Λc = Si - t * qi
    while Λc <= 0 && t > t_min
        t /= 2
        Λc = Si - t * qi
    end
    λc = Si * m - t * ri
    Sc = 1 / Λc
    (m = [Sc * λc], S = reshape([Sc], 1, 1))
end

function cavity(st::CholeskyState, A::AM, Qi::QM, ri::RV, power::Float64=1.0) where {AM<:AbstractMatrix, QM<:AbstractMatrix, RV<:AbstractVector}
    S = Symmetric(A * (st.C \ A'))
    m = A * st.μ
    Si = _small_pd_inv(S)
    QiS = Symmetric(Qi)
    λmaxQi = maximum(eigvals(QiS))
    t_min = max(λmaxQi > 0 ? 0.99 * minimum(eigvals(Si)) / λmaxQi : 0.0, 0.0)
    t = power
    Λc = Symmetric(Si - t*QiS)
    while !isposdef(Λc) && t > t_min
        t /= 2
        Λc = Symmetric(Si - t*QiS)
    end
    λc = Si * m - t * ri
    Sc = _small_pd_inv(Λc)
    (m = Sc * λc, S = Sc)
end

# rank-1 apply: exact lowrankupdate!/lowrankdowndate! on the factor
function apply_site!(st::CholeskyState, a::AV, δq::Real, δr::Real; rmax::Float64=1e12) where AV<:AbstractVector
    Sa = Σa(st, a)
    Sa = Sa isa AbstractSparseVector ? Vector(Sa) : Sa
    apply_site!(st, a, δq, δr, Sa, dot(a, Sa); rmax=rmax)
end

function apply_site!(st::CholeskyState, a::AV, δq::Real, δr::Real, Sa::Vector{Float64}, s::Float64; rmax::Float64=1e12) where AV<:AbstractVector
    if a isa AbstractSparseVector            # sparse site row on a dense backend
        a = Vector(a)
    end
    isfinite(δq) || (δq = 0.0)
    isfinite(δr) || (δr = 0.0)
    if !(s > 0) || !isfinite(s)
        return nothing
    end
    K = 1 + s*δq
    while (K <= 0 || abs(δr) > rmax) && (abs(δq) > 1e-14 || abs(δr) > rmax)
        δq /= 2
        δr /= 2
        K = 1 + s*δq
    end
    (K > 0 && abs(δr) <= rmax) || return nothing
    # K > 0 is exactly the PD condition for the downdate, so the factor update
    # below cannot throw (lowrankdowndate! throws PosDefException iff v'Σv ≥ 1)
    if δq > 0
        LinearAlgebra.lowrankupdate!(st.C, sqrt(δq) .* a)
    elseif δq < 0
        LinearAlgebra.lowrankdowndate!(st.C, sqrt(-δq) .* a)
    end
    st.r .+= δr .* a
    LinearAlgebra.ldiv!(st.μ, st.C, st.r)
    st.logdetQ = 2 * sum(log, diag(st.C.factors))
    return (δq, δr)
end

# rank-d apply: eigen-split δQ = V Λ V' and apply each component as a rank-1
# update (λ > 0) or downdate (λ < 0, PD pre-checked per component; on failure
# restore the factor from a backup and halve δ)
function apply_site!(st::CholeskyState, A::AM, δQ::DQM, δr::DRV; rmax::Float64=1e12) where {AM<:AbstractMatrix, DQM<:AbstractMatrix, DRV<:AbstractVector}
    SA = st.C \ A'                       # Σ A'
    SAA = A * SA
    δQc = copy(δQ); δrc = copy(δr)
    all(isfinite, δQc) || fill!(δQc, zero(eltype(δQc)))
    all(isfinite, δrc) || fill!(δrc, zero(eltype(δrc)))
    K = I + SAA * δQc
    while (!isposdef(Symmetric(K)) || maximum(abs.(δrc)) > rmax) &&
          (maximum(abs.(δQc)) > 1e-14 || maximum(abs.(δrc)) > rmax)
        δQc ./= 2
        δrc ./= 2
        K = I + SAA * δQc
    end
    (isposdef(Symmetric(K)) && maximum(abs.(δrc)) <= rmax) || return nothing
    while true
        F = eigen(Symmetric(δQc))
        Cbak = copy(st.C)
        ok = true
        for (λ, v) in zip(F.values, eachcol(F.vectors))
            abs(λ) < 1e-300 && continue
            w = sqrt(abs(λ)) .* (A' * v)          # p-vector, Q += λ w w'... (sign via λ)
            if λ > 0
                LinearAlgebra.lowrankupdate!(st.C, w)
            else
                if !(1 - dot(w, Σa(st, w)) > 0)   # downdate would break PD
                    ok = false
                    break
                end
                LinearAlgebra.lowrankdowndate!(st.C, w)
            end
        end
        ok && break
        st.C = Cbak                                # restore and backtrack
        δQc ./= 2; δrc ./= 2
        (maximum(abs.(δQc)) > 1e-14 || maximum(abs.(δrc)) > rmax) || return nothing
    end
    st.r .+= A' * δrc
    LinearAlgebra.ldiv!(st.μ, st.C, st.r)
    st.logdetQ = 2 * sum(log, diag(st.C.factors))
    return (δQc, δrc)
end

# ---------------------------------------------------------------------------
# Reusable CHOLMOD dense workspaces for the per-site Σa solves (#7a of
# perf_profile_v2.md): `ldiv!(buf, F, b)` calls cholmod_l_solve2 with NULL Y/E
# handles, so CHOLMOD allocates and frees two dense p-vectors per call —
# ~32 kB of GC churn per site at p=1000 and 56% of the samples of the sparse
# Poisson GLM cycle. Here the solve goes straight into the caller's buffer
# through persistent Y/E workspaces (CHOLMOD-allocated, grow-on-demand, one set
# per thread because _fill_marg_cache! threads the solves). This is the same
# cholmod_l_solve2 call with X aliased to the output buffer — bit-identical to
# ldiv!(buf, F, b) (verified to 0 ulp) — at ~48 B/call instead of 32 kB.
# The CHOLMOD internals are bound once via getfield (they are not public API;
# Julia is pinned to 1.13 by [compat], where they exist); if a binding is
# missing the code falls back to plain ldiv!.
# ---------------------------------------------------------------------------
const _CH = SparseArrays.CHOLMOD
const _cm_solve2   = isdefined(_CH, :cholmod_l_solve2)   ? getfield(_CH, :cholmod_l_solve2)   : nothing
const _cm_alloc_d  = isdefined(_CH, :cholmod_l_allocate_dense) ? getfield(_CH, :cholmod_l_allocate_dense) : nothing
const _cm_free_d   = isdefined(_CH, :free!)              ? getfield(_CH, :free!)              : nothing
const _cm_dense_st = isdefined(_CH, :cholmod_dense_struct) ? getfield(_CH, :cholmod_dense_struct) : Any
const _cm_A        = isdefined(_CH, :CHOLMOD_A)          ? getfield(_CH, :CHOLMOD_A)          : 0
const _cm_common   = isdefined(_CH, :getcommon)          ? getfield(_CH, :getcommon)          : nothing
const _cm_xdtyp    = isdefined(_CH, :xdtyp)              ? getfield(_CH, :xdtyp)(Float64)     : 1
const _cm_xtyp     = isdefined(_CH, :xtyp)               ? getfield(_CH, :xtyp)(Float64)      : 1
const _cm_dtyp     = isdefined(_CH, :dtyp)               ? getfield(_CH, :dtyp)(Float64)      : 0
const _CM_FAST = _cm_solve2 !== nothing && _cm_alloc_d !== nothing && _cm_free_d !== nothing &&
                 _cm_common !== nothing && _cm_dense_st !== Any

# per-thread solve workspace: wrappers for RHS/solution + persistent Y/E dense
# workspaces. NB ownership: after every cholmod_l_solve2 call the caller owns
# whatever *Y_Handle/*E_Handle point to (CHOLMOD may free and replace a supplied
# workspace when it judges it unsuitable), so the handles are read back after
# each call and the raw pointers are freed by the ws finalizer / on grow — never
# wrapped in CHOLMOD.Dense (whose finalizer would double-free).
mutable struct _CholmodSolveWS
    cd_b :: _cm_dense_st                       # RHS wrapper (points at the RHS vector)
    cd_x :: _cm_dense_st                       # solution wrapper (points at the output buffer)
    rb   :: Base.RefValue{_cm_dense_st}        # preallocated Ref(cd_b) (arg3 handle)
    xh   :: Base.RefValue{Ptr{_cm_dense_st}}   # X handle slot (arg5)
    yh   :: Base.RefValue{Ptr{_cm_dense_st}}   # Y workspace handle slot (arg7)
    eh   :: Base.RefValue{Ptr{_cm_dense_st}}   # E workspace handle slot (arg8)
    yptr :: Ptr{_cm_dense_st}                  # current Y (read back from yh after each solve)
    eptr :: Ptr{_cm_dense_st}                  # current E
    ad   :: Vector{Float64}                    # densified-RHS scratch
    dim  :: Int                                # dimension the scratch/workspaces were built for
end

function _free_cm_ws(w::_CholmodSolveWS)
    for ptr in (w.yptr, w.eptr)
        if ptr != C_NULL
            _cm_free_d(ptr)
        end
    end
    w.yptr = C_NULL
    w.eptr = C_NULL
    return nothing
end

function _CholmodSolveWS(p::Int)
    cd_b = _cm_dense_st(); cd_x = _cm_dense_st()
    yptr = _cm_alloc_d(p, 1, p, _cm_xdtyp, _cm_common(Int))
    eptr = _cm_alloc_d(p, 1, p, _cm_xdtyp, _cm_common(Int))
    w = _CholmodSolveWS(cd_b, cd_x, Ref(cd_b),
                        Ref{Ptr{_cm_dense_st}}(C_NULL), Ref{Ptr{_cm_dense_st}}(C_NULL),
                        Ref{Ptr{_cm_dense_st}}(C_NULL), yptr, eptr, Vector{Float64}(undef, p), p)
    w.xh[] = pointer_from_objref(cd_x)
    w.yh[] = yptr
    w.eh[] = eptr
    finalizer(_free_cm_ws, w)
    return w
end

# point a cholmod_dense wrapper at a dense p-vector (no allocation)
function _set_cm_dense!(cd, v::AbstractVector{Float64}, p::Int)
    cd.nrow = p; cd.ncol = 1; cd.nzmax = p; cd.d = p
    cd.x = pointer(v); cd.z = C_NULL
    cd.xtype = _cm_xtyp; cd.dtype = _cm_dtyp
    return cd
end

# grow the workspace to dimension p (frees the current C workspaces, allocates
# fresh ones; each pointer is freed exactly once — by us)
function _grow_cm_ws!(w::_CholmodSolveWS, p::Int)
    w.dim = p
    length(w.ad) < p && resize!(w.ad, p)
    _free_cm_ws(w)
    w.yptr = _cm_alloc_d(p, 1, p, _cm_xdtyp, _cm_common(Int))
    w.eptr = _cm_alloc_d(p, 1, p, _cm_xdtyp, _cm_common(Int))
    w.yh[] = w.yptr
    w.eh[] = w.eptr
    return w
end

# ---------------------------------------------------------------------------
# SparseState: sparse Q (source of truth) + cached CHOLMOD factor.
# Scenario 3B of linear_algebra.md — see sparse_backends.md for the package
# investigation and benchmarks that motivated this design.
# ---------------------------------------------------------------------------
mutable struct SparseState{T} <: AbstractEPState
    Q :: SparseMatrixCSC{T,Int}
    r :: Vector{T}
    F :: SparseArrays.CHOLMOD.Factor{T,Int}   # cached factor of Q (valid iff !stale); doubles as the symbolic cache (ordering computed once)
    pat_colptr :: Vector{Int}   # pattern fingerprint of Q when F was last analyzed
    pat_rowval :: Vector{Int}
    iperm :: Vector{Int}        # invperm(get_perm(F)): updown C rows = iperm[supp(a)] (C passed as C_orig[perm])
    μ :: Vector{T}
    logdetQ :: T
    τ :: T          # scale of the base measure: effective Q0 = τ·Q0 (default 1)
    stale :: Bool   # true iff Q/r changed since the last factorization
    frozen :: Bool  # true inside a parallel (Jacobi) sweep: reads use the sweep-start factor
    jacobi :: Bool  # frozen && jacobi: downdates are checked against the stale s
    shift :: T      # diagonal shift the last factorization needed (0 = Q was PD)
    approx_check :: Bool  # frozen && approx_check: downdates use the cached s (no refactor)
    ad :: Vector{T} # scratch: densified sparse RHS for ldiv! (grown on demand)
    cws :: Vector{Union{_CholmodSolveWS,Nothing}}  # per-thread reusable CHOLMOD solve workspaces (#7a), lazily created
end

function SparseState(Q0::AbstractMatrix, r0::AbstractVector)
    Q = sparse(Q0)
    r = Vector{Float64}(r0)
    # PSD-singular base (intrinsic GMRF, src/intrinsic.jl): don't let the initial
    # ldlt throw — factor a shifted copy as a placeholder; the ctor's sync! below
    # runs the escalating-shift _sparse_ldlt! on the TRUE Q (symbolic re-analysis
    # happens because the pattern fingerprint is empty), and the constraint site
    # applied during the site init pins the null direction
    F = try
        ldlt(Symmetric(Q))
    catch e
        (e isa PosDefException || e isa ZeroPivotException) || rethrow()
        scale = sum(abs, diag(Q)) / max(size(Q, 1), 1)
        ldlt(Symmetric(Q + 1e-10*max(scale, 1.0)*I))
    end
    nth = max(Threads.nthreads(), 1)
    st = SparseState{Float64}(Q, r, F, Int[], Int[], Int[], zeros(Float64, size(Q,1)), 0.0, 1.0, true, false, false, 0.0, false, Float64[], fill(nothing, nth))
    sync!(st)   # stale=true so this computes μ and logdetQ from the factor
    return st
end

# CHOLMOD LDL' factorization (simplicial — measured ~10x faster triangular
# solves than the supernodal LL factor on tridiagonal/grid patterns, and less
# fill) REUSING the cached symbolic factor: the sparsity pattern of
# Q = Q0 + Σᵢ AᵢQᵢAᵢ' is constant across EP iterations (only the Qᵢ values
# change), so the fill-reducing ordering (AMD) and the symbolic analysis are
# computed ONCE — at setup or when the pattern fingerprint changes — and every
# refactor runs only the numeric phase via `ldlt!(F, A)`. Measured: numeric-only
# refactor is 1.3–2.5× cheaper than a fresh `ldlt` (which re-runs the ordering
# every time): 0.86 vs 2.13 ms at p=2·10⁴ tridiagonal, 5.3 vs 6.8 ms at p=10⁴
# 2-D grid. Escalating diagonal shift if Q lost PD (inside a frozen sweep the
# K = 1+s·δq > 0 pre-check runs against the sweep-start factor, so the
# accumulated Q can lose PD — sum of individually-PD downdates, strong Ising
# couplings). The shift is applied inside CHOLMOD (Q itself is never modified),
# so the cache corresponds to Q + εI with ε only as large as needed; the last
# shift 2p·scale always succeeds since λ_min ≥ -λ_max ≥ -tr(Q) = -p·scale.
function _sparse_ldlt!(st::SparseState)
    Q = getfield(st, :Q)
    A = SparseArrays.CHOLMOD.Sparse(Symmetric(Q))
    F = getfield(st, :F)
    if size(F, 1) != size(Q, 1) || Q.colptr != getfield(st, :pat_colptr) || Q.rowval != getfield(st, :pat_rowval)
        F = SparseArrays.CHOLMOD.symbolic(A)      # one ordering + symbolic analysis
        st.F = F
        st.pat_colptr = copy(Q.colptr)
        st.pat_rowval = copy(Q.rowval)
        st.iperm = invperm(SparseArrays.CHOLMOD.get_perm(F))
    end
    try
        return SparseArrays.CHOLMOD.ldlt!(F, A), 0.0
    catch e
        (e isa PosDefException || e isa ZeroPivotException) || rethrow()
    end
    p = size(Q, 1)
    scale = sum(abs, diag(Q)) / max(p, 1)
    for ε in (1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 1.0, 2p)
        try
            return SparseArrays.CHOLMOD.ldlt!(F, A; shift=ε * scale), ε * scale
        catch e
            (e isa PosDefException || e isa ZeroPivotException) || rethrow()
        end
    end
    error("SparseState: could not factor Q even with shift 2p·scale")
end

# refactor the cached factor if Q changed since the last factorization
# (skipped while frozen — the EP sweep reads the sweep-start factor, so the
# refactor happens once per sweep, not once per site)
function ensure_fresh!(st::SparseState)
    if getfield(st, :stale) && !getfield(st, :frozen)
        F, sh = _sparse_ldlt!(st)                   # numeric-only refactor (cached ordering)
        st.shift = sh
        if sh > 0
            @warn "SparseState: Q lost positive-definiteness inside a sweep; factorizing Q + εI with ε=$sh" maxlog=1
        end
        _solve_a_into!(getfield(st, :μ), st, getfield(st, :r))   # μ = F \ r (reusable workspace)
        st.logdetQ = logdet(F)
        st.stale = false
    end
    return st
end

# --- per-site Σa solves with reusable CHOLMOD workspaces (#7a) --------------

# per-thread workspace for dimension p (created on first use, grown on demand);
# nothing when the solve2 fast path is unavailable or the thread id exceeds the
# preallocated range (falls back to ldiv!)
function _cm_ws(st::SparseState, p::Int)
    _CM_FAST || return nothing
    cws = getfield(st, :cws)
    tid = Threads.threadid()
    tid <= length(cws) || return nothing
    w = cws[tid]
    if w === nothing
        w = cws[tid] = _CholmodSolveWS(p)
    elseif w.dim < p
        _grow_cm_ws!(w, p)
    end
    return w
end

# cholmod_l_solve2 straight into `buf` with the persistent Y/E workspaces —
# bit-identical to LinearAlgebra.ldiv!(buf, F, b) (same ccall, X aliased to buf,
# Y/E supplied instead of allocated per call), ~48 B/call instead of ~32 kB at p=1000
function _cm_solve2_into!(buf::Vector{Float64}, b::AbstractVector{Float64}, F, w::_CholmodSolveWS)
    p = length(buf)
    _set_cm_dense!(w.cd_b, b, p)
    _set_cm_dense!(w.cd_x, buf, p)
    w.xh[] = pointer_from_objref(w.cd_x)
    w.yh[] = w.yptr
    w.eh[] = w.eptr
    GC.@preserve buf b w begin
        status = _cm_solve2(_cm_A, F, w.rb, C_NULL, w.xh, C_NULL, w.yh, w.eh, _cm_common(Int))
        status == 0 && error("SparseState: cholmod_l_solve2 failed (status=0)")
    end
    w.yptr = w.yh[]      # read back: CHOLMOD may have freed/replaced the workspaces
    w.eptr = w.eh[]
    return buf
end

# Σa = Q⁻¹a into `buf` for SparseState: reusable-workspace solve when available,
# ldiv! fallback otherwise. A dense contiguous RHS is used in place; anything
# else (sparse row, strided view) is densified into the workspace scratch first
# (solve2 needs a dense RHS), reusing the buffer across sites.
function _solve_a_into!(buf::Vector{Float64}, st::SparseState, a::AbstractVector)
    F = getfield(st, :F)
    p = length(buf)
    w = _cm_ws(st, p)
    if w !== nothing
        if a isa StridedVector{Float64} && length(a) == p && stride(a, 1) == 1
            return _cm_solve2_into!(buf, a, F, w)   # dense contiguous RHS: solve in place
        end
        ad = w.ad
        fill!(ad, 0.0)
        if a isa AbstractSparseVector
            ii, vv = findnz(a)
            @inbounds for k in eachindex(ii)
                ad[ii[k]] = vv[k]
            end
        else
            @inbounds for i in 1:p
                ad[i] = a[i]
            end
        end
        return _cm_solve2_into!(buf, ad, F, w)
    end
    # fallback (no solve2 internals): plain ldiv!, densifying into a fresh vector
    if a isa Vector{Float64} && length(a) == p
        return LinearAlgebra.ldiv!(buf, F, a)
    end
    ad = zeros(Float64, p)
    if a isa AbstractSparseVector
        ii, vv = findnz(a)
        @inbounds for k in eachindex(ii)
            ad[ii[k]] = vv[k]
        end
    else
        @inbounds for i in 1:p
            ad[i] = a[i]
        end
    end
    return LinearAlgebra.ldiv!(buf, F, ad)
end

# freeze/thaw bracket one parallel (Jacobi) sweep: all cavity reads and site
# applies inside the sweep use the factor from the sweep start — one
# refactorization + n solves per sweep instead of n refactorizations.
# Sequential sweeps do NOT freeze: they refactor per site (exact Gauss-Seidel,
# same semantics as the dense backend).
freeze!(st::SparseState) = (st.frozen = true; st)
thaw!(st::SparseState) = (st.frozen = false; ensure_fresh!(st))

# compat: G.Q / G.Σ / G.μ forwarding. :Q is the sparse Q itself; :Σ, :μ,
# :logdetQ are served from the (refreshed) factor — :Σ materializes a dense
# inverse, O(p³)-ish, read-only external use only.
function Base.getproperty(st::SparseState, s::Symbol)
    if s === :μ || s === :logdetQ
        ensure_fresh!(st)
        return getfield(st, s)
    elseif s === :Σ
        ensure_fresh!(st)
        p = size(getfield(st, :Q), 1)
        return Matrix(getfield(st, :F) \ Matrix{Float64}(I, p, p))
    end
    return getfield(st, s)
end

Statistics.mean(st::SparseState) = copy(st.μ)
Statistics.cov(st::SparseState) = st.Σ
LinearAlgebra.logdet(st::SparseState) = st.logdetQ
quadform(st::SparseState) = dot(st.r, st.μ)
logZ(st::SparseState) = 0.5*(length(st.r)*log(2π) - st.logdetQ + quadform(st))
dim(st::SparseState) = size(st.Q, 1)
drift(st::SparseState) = 0.0                          # factor is exact when fresh

# posterior std devs sqrt(diag Σ) into buf for crit=:rel. Needs a fresh
# factor: returns false (buffer untouched) when stale/frozen, so the caller
# keeps the last good values. Uses Takahashi selected inversion on the cached
# factor (src/takahashi.jl): one pass over pattern(L), O(Σ nnz(col L)²), vs
# p triangular solves before — only worth calling at sync/refresh points.
function _post_sd!(buf::AbstractVector, st::SparseState)
    (getfield(st, :stale) || getfield(st, :frozen)) && return false
    d = takahashi_diag(getfield(st, :F))
    @inbounds for i in eachindex(buf)
        # clamp: keep δ_rel large (no premature stop) instead of NaN if Q lost PD
        buf[i] = sqrt(max(d[i], 1e-12))
    end
    return true
end

# compact one-line show. NB: getfield-safe access — st.μ / st.logdetQ via
# getproperty would call ensure_fresh! (a CHOLMOD refactorization when stale)
# and st.Σ materializes a dense O(p³) inverse; neither belongs in show.
# st.Q is the sparse matrix itself (not intercepted), read via getfield anyway.
function Base.show(io::IO, st::SparseState)
    Q = getfield(st, :Q)
    print(io, typeof(st), ": dim=$(size(Q, 1)), nnz(Q)=$(nnz(Q)), logdetQ=$(getfield(st, :logdetQ)), shift=$(getfield(st, :shift)), ",
          "flags: stale=$(getfield(st, :stale)), frozen=$(getfield(st, :frozen)), jacobi=$(getfield(st, :jacobi)), approx_check=$(getfield(st, :approx_check)), ",
          "τ=$(getfield(st, :τ))")
end

function Base.show(io::IO, ::MIME"text/plain", st::SparseState)
    show(io, st)
    μ = getfield(st, :μ); r = getfield(st, :r)
    print(io, "\n  μ: $(length(μ))-vector, ‖μ‖=$(norm(μ)), ‖r‖=$(norm(r))")
end

# Σa = Q⁻¹a via the cached factor (one sparse triangular solve pair), routed
# through the reusable workspace solve (dense result, no per-call CHOLMOD
# workspace allocation)
function Σa(st::SparseState, a::AbstractVector)
    ensure_fresh!(st)
    p = size(getfield(st, :Q), 1)
    out = Vector{Float64}(undef, p)
    return _solve_a_into!(out, st, a)
end

function reset!(st::SparseState, Q::AbstractMatrix, r::AbstractVector)
    Qs = Q isa SparseMatrixCSC ? Q : sparse(Q)
    old = getfield(st, :Q)
    if size(Qs) == size(old) && Qs.colptr == old.colptr && Qs.rowval == old.rowval
        # same sparsity pattern: keep the cached symbolic factor (AMD ordering),
        # only the values change → the next refactor is numeric-only
        old.nzval .= Qs.nzval
    else
        st.Q = Qs                  # replace (sparsity pattern may differ), not .=
        st.pat_colptr = Int[]     # invalidate the symbolic cache → re-analyze on next factor
        st.pat_rowval = Int[]
        st.iperm = Int[]
    end
    st.r .= r
    st.stale = true
    st.frozen = false
    st.jacobi = false
    st.approx_check = false
    return st
end

sync!(st::SparseState) = ensure_fresh!(st)

# sparse base-measure partition via CHOLMOD (no densification of Q0)
function safe_log_partition(Q0::SparseMatrixCSC, r0::AbstractVector)
    F = ldlt(Symmetric(Q0))
    return 0.5*(length(r0)*log(2π) - logdet(F) + dot(r0, F \ r0))
end

marginal(st::SparseState, A::AM) where AM<:AbstractMatrix = begin
    ensure_fresh!(st)
    (A * st.μ, Symmetric(Matrix(A * (st.F \ A'))))
end

function cavity(st::SparseState, a::AV, qi::Real, ri::Real, power::Float64=1.0) where AV<:AbstractVector
    Sa = Σa(st, a)
    s = dot(a, Sa)
    m = dot(a, st.μ)
    if !(s > 0) || !isfinite(s)      # factor roundoff: re-factor once
        sync!(st)
        Sa = Σa(st, a); s = dot(a, Sa); m = dot(a, st.μ)
        !(s > 0) && (s = 1e-12)
    end
    Si = 1 / s
    t_min = qi > 0 ? max(0.99 * Si / qi, 0.0) : 0.0
    t = power
    Λc = Si - t * qi
    while Λc <= 0 && t > t_min
        t /= 2
        Λc = Si - t * qi
    end
    λc = Si * m - t * ri
    Sc = 1 / Λc
    (m = [Sc * λc], S = reshape([Sc], 1, 1))
end

function cavity(st::SparseState, A::AM, Qi::QM, ri::RV, power::Float64=1.0) where {AM<:AbstractMatrix, QM<:AbstractMatrix, RV<:AbstractVector}
    ensure_fresh!(st)
    S = Symmetric(Matrix(A * (st.F \ A')))
    m = A * st.μ
    Si = _small_pd_inv(S)
    QiS = Symmetric(Qi)
    λmaxQi = maximum(eigvals(QiS))
    t_min = max(λmaxQi > 0 ? 0.99 * minimum(eigvals(Si)) / λmaxQi : 0.0, 0.0)
    t = power
    Λc = Symmetric(Si - t*QiS)
    while !isposdef(Λc) && t > t_min
        t /= 2
        Λc = Symmetric(Si - t*QiS)
    end
    λc = Si * m - t * ri
    Sc = _small_pd_inv(Λc)
    (m = Sc * λc, S = Sc)
end

# accumulate a rank-1 update into the sparse Q only. Unary sites (nnz(a)==1,
# the GMRF case) touch a single diagonal entry — do it directly. Multi-nnz
# rows: a direct inbounds loop over supp(a)×supp(a) (entries already in Q's
# pattern after init; setindex! inserts otherwise, exactly like the sparse
# broadcast it replaces) instead of materializing the sparse outer product
# `sa*sa'` plus the broadcast temporaries — O(nnz(Q)) allocation per site
# before (#7b of perf_profile_v2.md: ~24% of the sparse GLM cycle and most of
# its 17.9 GB/cycle).
function _rank1_update_Q!(st::SparseState, a::AbstractVector, δq::Real)
    if a isa AbstractSparseVector && nnz(a) == 1
        i, v = findnz(a)
        st.Q[i[1], i[1]] += δq * v[1] * v[1]
    else
        sa = a isa AbstractSparseVector ? a : sparse(a)
        ii, vv = findnz(sa)
        Q = getfield(st, :Q)
        @inbounds for β in eachindex(ii), α in eachindex(ii)
            Q[ii[α], ii[β]] += δq * (vv[α] * vv[β])
        end
    end
    return st
end

# accumulate a rank-1 update into the sparse Q/r and mark the factor stale
# (refactor on next read)
function _rank1_update!(st::SparseState, a::AbstractVector, δq::Real, δr::Real)
    _rank1_update_Q!(st, a, δq)
    sa = a isa AbstractSparseVector ? a : sparse(a)
    st.r .+= δr .* sa
    st.stale = true
    return st
end

# In-place rank-1 up/downdate of the cached CHOLMOD factor:
#   F ← factor of Q ± δq·a a'   via  lowrankupdowndate!(F, C, up),
# with C = sqrt(|δq|)·a as a p×1 sparse matrix IN THE PERMUTED ORDER
# (cholmod_updown expects C in the permuted order, C_passed = C_orig[perm],
# i.e. rows iperm[i] for i in supp(a) — unpermuted C silently gives a wrong
# factor; verified exact to 2e-16 with the permuted C). Cost is
# O(nnz(L) on the etree path of supp(a)) — independent of the order in which
# sites are updated, so no scheduling w.r.t. the ordering is needed; we never
# reorder per update (reordering grows fill). Measured with sparse site rows:
# 0.03 ms at p=2·10⁴ tridiagonal, 0.028 ms at p=10⁴ grid — vs 0.86/5.3 ms for a
# numeric-only refactor, so per-site updown replaces the refactor-per-site.
# A failed downdate corrupts the factor silently → issuccess check; on failure
# the factor is marked stale and refactored from Q on the next read.
function _updown_rank1!(st::SparseState, a::AbstractVector, δq::Real)
    getfield(st, :stale) && return false
    sa = a isa AbstractSparseVector ? a : sparse(a)
    i, v = findnz(sa)
    return _updown_rank1_core!(st, i, v, δq)
end

# core: up/downdate the cached factor by ±δq·v v' given the (unsorted) support
# `i` and values `v` of the update vector in the ORIGINAL row order — the C
# matrix passed to cholmod_updown is built directly in the permuted order
function _updown_rank1_core!(st::SparseState, i::Vector{Int}, v::Vector{Float64}, δq::Real)
    p = size(getfield(st, :Q), 1)
    iperm = getfield(st, :iperm)
    ri = iperm[i]                        # permuted rows
    if !issorted(ri)                     # CHOLMOD wants sorted rowval
        σ = sortperm(ri); ri = ri[σ]; v = v[σ]
    end
    # build the p×1 update C directly as a CHOLMOD.Sparse (avoids the
    # intermediate SparseMatrixCSC + conversion allocations per site);
    # the constructor takes 0-based colptr/rowval (copied verbatim into CHOLMOD)
    C = SparseArrays.CHOLMOD.Sparse(p, 1, Int[0, length(ri)], ri .- 1, sqrt(abs(δq)) .* v, 0)
    SparseArrays.CHOLMOD.lowrankupdowndate!(getfield(st, :F), C, δq > 0 ? Int32(1) : Int32(0))
    ok = SparseArrays.CHOLMOD.issuccess(getfield(st, :F))
    ok || setfield!(st, :stale, true)
    return ok
end

# rank-d (low-rank) update of the cached factor (#6 of perf_profile_v2.md):
# Q += A'δQ A is applied as d sequential rank-1 updowns — eigendecompose the
# d×d δQ = UΛU' and updown the factor by λⱼ·(A'uⱼ)(A'uⱼ)' for j = 1..d — instead
# of marking the factor stale and refactoring per site (~29 s/cycle at n=150
# in the LGM). The PD pre-check on K = I + SAA·δQ in the caller is exactly the
# per-step condition (congruent to diag(1 + λⱼ sⱼ)), so a passing check cannot
# fail an updown in exact arithmetic; if one still fails (roundoff / non-PD),
# _updown_rank1_core! marks the factor stale and the caller falls back to a
# full refactor from Q on the next read — the pre-change behavior.
function _updown_rankd!(st::SparseState, As::SparseMatrixCSC, δQc::AbstractMatrix)
    getfield(st, :stale) && return false
    d = size(δQc, 1)
    λ, U = eigen(Symmetric(Matrix(δQc)))
    for j in 1:d
        λj = λ[j]
        abs(λj) == 0.0 && continue
        b = As' * U[:, j]                # update vector A'uⱼ (sparse p-vector)
        sb = b isa AbstractSparseVector ? b : sparse(b)
        ii, vv = findnz(sb)
        _updown_rank1_core!(st, ii, vv, λj) || return false
    end
    return true
end

# rank-1 apply: PD pre-check K = 1 + s·δq > 0 (the no-throw condition of a
# downdate), then accumulate into the sparse Q and mark the factor stale —
# the next read refactorizes once (sparse_backends.md: cheaper than per-site
# CHOLMOD up/downdates on grids).
function apply_site!(st::SparseState, a::AV, δq::Real, δr::Real; rmax::Float64=1e12) where AV<:AbstractVector
    if getfield(st, :frozen) && getfield(st, :jacobi) && δq >= 0 && isfinite(δr) && abs(δr) <= rmax
        # up-site inside a Jacobi sweep: PD-safe without a solve
        # (K = 1 + s·δq > 0 for any s > 0, and the frozen factor is PD), so
        # skip the Σa solve that the generic path would do per site
        _rank1_update!(st, a, δq, δr)
        return (δq, δr)
    end
    Sa = Σa(st, a)
    apply_site!(st, a, δq, δr, Sa, dot(a, Sa); rmax=rmax)
end

function apply_site!(st::SparseState, a::AV, δq::Real, δr::Real, Sa, s::Float64; rmax::Float64=1e12) where AV<:AbstractVector
    isfinite(δq) || (δq = 0.0)
    isfinite(δr) || (δr = 0.0)
    if !(s > 0) || !isfinite(s)
        return nothing
    end
    if δq < 0 && getfield(st, :frozen) && !getfield(st, :approx_check)
        # Downdate inside a frozen sweep: the K check below would use the
        # sweep-start s, and a sum of individually-PD downdates can lose PD
        # (Ising sites are pure downdates) — refactor now and check against
        # the current Q. Updates with δq ≥ 0 are always PD-safe (adding a
        # PSD rank-1 to a PD matrix), so they never trigger this.
        thaw!(st)
        Sa = Σa(st, a); s = dot(a, Sa)
        freeze!(st)
        (s > 0 && isfinite(s)) || return nothing
    end
    K = 1 + s*δq
    while (K <= 0 || abs(δr) > rmax) && (abs(δq) > 1e-14 || abs(δr) > rmax)
        δq /= 2
        δr /= 2
        K = 1 + s*δq
    end
    (K > 0 && abs(δr) <= rmax) || return nothing
    if !getfield(st, :frozen) && _updown_rank1!(st, a, δq)
        # factor updated in place (stays fresh — no refactorization per site);
        # mirror the update in Q (source of truth for the pattern and for exact
        # resyncs) and update r, μ, logdetQ incrementally in O(p):
        # μ⁺ = Σ⁺r⁺ = μ + (δr − (δq/K)(Sa'r + δr·s)) Sa  with the OLD Σ, r
        c = δq / K
        rSa = dot(Sa, getfield(st, :r))
        _rank1_update_Q!(st, a, δq)
        sa = a isa AbstractSparseVector ? a : sparse(a)
        st.r .+= δr .* sa
        st.logdetQ += log(K)
        st.μ .+= (δr - c * (rSa + δr * s)) .* Sa
        return (δq, δr)
    end
    _rank1_update!(st, a, δq, δr)      # sparse rank-1 update of Q, stale=true
    return (δq, δr)
end

# accumulate a rank-d update Q += A'δQ A into the sparse Q only, restricted to
# the (small) support of A's rows — a direct inbounds loop over supp×supp with
# the |supp|×|supp| dense block B'δQ B (B = A[:, supp]). The sparse matmul +
# broadcast it replaces materialized O(nnz(Q)) temporaries per rank-d site
# (~260 kB/site at nnz(Q)=14k, the bulk of the remaining LGM allocations).
function _rankd_update_Q!(st::SparseState, As::SparseMatrixCSC, δQc::AbstractMatrix)
    _, jj, _ = findnz(As)                             # column indices touched by A
    supp = unique!(sort!(jj))                         # support in R^p (size ≤ nnz(A))
    B = Matrix(As[:, supp])                           # d × |supp| dense block
    M = B' * Matrix(δQc) * B                          # |supp| × |supp| update block
    Q = getfield(st, :Q)
    @inbounds for β in eachindex(supp), α in eachindex(supp)
        Q[supp[α], supp[β]] += M[α, β]
    end
    return st
end

# rank-d apply (sparse A, e.g. gas pairwise sites, LGM non-edge sites): same
# PD pre-check and backtracking as before, then — outside frozen sweeps — a
# rank-d low-rank update of the factor (d sequential rank-1 updowns,
# _updown_rankd!, #6) instead of stale + full refactor per site. Q and r are
# mirrored exactly as before (source of truth); on a successful updown run μ
# and logdetQ are refreshed from the updowned factor (one solve, O(nnz L));
# on failure (or inside a frozen sweep) the factor is marked stale and
# refactored from Q on the next read — the previous behavior.
function apply_site!(st::SparseState, A::AM, δQ::DQM, δr::DRV; rmax::Float64=1e12) where {AM<:AbstractMatrix, DQM<:AbstractMatrix, DRV<:AbstractVector}
    ensure_fresh!(st)
    SA = st.F \ A'                       # Σ A' (sparse)
    SAA = A * SA
    δQc = copy(δQ); δrc = copy(δr)
    all(isfinite, δQc) || fill!(δQc, zero(eltype(δQc)))
    all(isfinite, δrc) || fill!(δrc, zero(eltype(δrc)))
    K = I + SAA * δQc
    while (!isposdef(Symmetric(Matrix(K))) || maximum(abs.(δrc)) > rmax) &&
          (maximum(abs.(δQc)) > 1e-14 || maximum(abs.(δrc)) > rmax)
        δQc ./= 2
        δrc ./= 2
        K = I + SAA * δQc
    end
    (isposdef(Symmetric(Matrix(K))) && maximum(abs.(δrc)) <= rmax) || return nothing
    As = A isa SparseMatrixCSC ? A : sparse(A)   # keep the Q update sparse
    _rankd_update_Q!(st, As, δQc)
    st.r .+= As' * δrc
    if !getfield(st, :frozen) && _updown_rankd!(st, As, δQc)
        # factor updowned in place (stays fresh — no refactor per rank-d site):
        # refresh μ = F\r and logdetQ from the updowned factor. Guard: if the
        # updowned factor yields non-finite μ/logdetQ (numerical breakdown),
        # fall back to the refactor-from-Q path on the next read.
        st.logdetQ = logdet(getfield(st, :F))
        _solve_a_into!(getfield(st, :μ), st, getfield(st, :r))
        (isfinite(st.logdetQ) && all(isfinite, getfield(st, :μ))) || setfield!(st, :stale, true)
    else
        st.stale = true                  # frozen sweep, or a failed updown: refactor from Q on next read
    end
    return (δQc, δrc)
end
