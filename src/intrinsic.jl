# Intrinsic GMRFs (improper priors — non-invertible Q0) via CONSTRAINT SITES,
# moving toward Latte.jl's model class (Latte's ConstrainedGMRF).
#
# A linear constraint Cx = 0 cannot be a hard indicator site: the tilted moments
# of an indicator degenerate (Σt = 0 → infinite site precision). The workable
# encodings are:
#
# (1) TIGHT-GAUSSIAN constraint site (the primary path, ~zero new machinery):
#     a rank-k site  Site(C, zeros(k), TightConstraintLik(σ))  with σ tiny.
#     TightConstraintLik(σ) is the fully normalized N(0; η, σ²I_k) factor — its
#     log_dens carries -k·log σ - k/2·log 2π and it has a σ-aware ANALYTIC
#     tilted rule (forwarded from GLik(σ), rank-1 and rank-d), so the σ→0 limit
#     is the exact constraint and log_ml converges to the intrinsic
#     (pseudo-determinant) evidence automatically. Q picks up the ridge
#     Q += C'C/σ² through the ordinary site updates, so ALL state backends
#     (dense / cholesky / sparse) work unchanged; Q0 itself may be singular.
#
# (2) SPARSE-B exact path (the reference for validation): reparameterize
#     x = B z with B a (sparse, for the standard constraints) basis of null(C) —
#     reparameterize(M, B) builds the z-model with Q_z = B'Q0B (PD, sparse if B
#     and Q0 are sparse), sites AᵢB; moments map back via map_moments/map_var.
#
# σ choice rule (tight-Gaussian path): the constraint site is a Gaussian
# N(0; Cx, σ²) on the constrained quantity, so σ must be small against the
# POSTERIOR sd of Cx given the data (σ ≪ sd(Cx|y) ⇒ the constraint is
# effectively exact; the induced bias on moments is O(σ²/sd²)), but not so small
# that the constraint site's cavity precision Λc = S⁻¹ − Qi loses all floating-
# point precision (S⁻¹ and Qi are both ≈ 1/σ² there). Rule of thumb:
# σ ≈ 1e-3 … 1e-6 × (posterior sd of Cx) — estimate the sd from a loose fit
# (e.g. σ larger, or the prior); the default σ = 1e-6 is right for fields of
# O(1) scale. Means/covariances stay accurate to much smaller σ; log_ml keeps
# full accuracy down to σ ~ 1e-7 × scale (cancellation in the site evidence
# term below that). Conditioning vs tightness: smaller σ = tighter constraint
# but worse conditioning of Q (condition number grows like 1/σ²).
#
# Properness: the constrained posterior is proper iff Q0 + C'C is PD (the
# constraints pin null(Q0)) and r0 ⟂ null(Q0) — for constraint-spanning null
# spaces this is exactly C'r0 = 0. check_constraints (run by the EPModel
# `constraints` keyword) enforces both: C'r0 ≠ 0 throws an ArgumentError unless
# project_r0=true (projects r0 onto {C'r0 = 0} with a warning); Q0 + C'C not PD
# throws. At fit time, ep()/EPApprox additionally verifies that the sites pin
# null(Q0) (Q = Q0 + Σᵢ Aᵢ'QᵢAᵢ PD after the site init) and throws a clean error
# otherwise; the base partition logZ0 uses the pseudo-determinant convention
# (null eigenvalues excluded, quadform via the pseudo-inverse) and throws if
# r0 has a null(Q0) component (src/ep.jl, _base_logZ0).
#
# log_ml convention: with the tight-Gaussian site at σ and the pseudo-determinant
# logZ0, log_ml(G) is the evidence of the model as written (base exp(-.5 x'Q0 x
# + r0'x) improper, constraint factor N(0; Cx, σ²) normalized). As σ→0 it
# converges to a finite intrinsic evidence; relative to the surface-measure
# convention of the sparse-B path (orthonormal B, log_ml of the z-model) the
# limit differs by the constant -½·logdet(2π · C Q0⁺ C')  (Q0⁺ = Moore–Penrose
# pseudo-inverse) — for a unit-row constraint C (C C' = I) this is
# -½·logdet(2π · C Q0⁺ C'). The constant is independent of the likelihood, so
# hyperparameter posteriors p(θ|y) ∝ exp(log_ml) and all posterior moments are
# convention-free.

# ---------------------------------------------------------------------------
# TightConstraintLik: the tight-Gaussian constraint site likelihood N(0; η, σ²I)
# ---------------------------------------------------------------------------

"""
    TightConstraintLik(σ=1e-6)

Likelihood of a **tight-Gaussian linear constraint site**: the factor is the
fully normalized `N(0; η, σ² I_d)`, i.e.
`log_dens(l, η, y) = -.5*sum(abs2, (η .- y)/σ) - d*(log σ + .5*log(2π))`.
Used as `Site(C, zeros(k), TightConstraintLik(σ))` (see [`add_constraint!`](@ref)):
the factor `N(0; Cx, σ²)` enforces `Cx ≈ 0` with precision `1/σ²`, and the σ→0
limit is the exact hard constraint `Cx = 0`. Tilted moments are analytic
(forwarded from `GLik(σ)` — σ-aware, any rank), so quadrature is never called
on this likelihood and the robust machinery never fires on it.
`set_lik_hyperpar!(l, :σ, σ)` moves σ in place (hyperparameter sweeps; see
[`set_lik_hyperpar!`](@ref)).
"""
mutable struct TightConstraintLik <: Likelihood
    σ :: Float64
end
TightConstraintLik() = TightConstraintLik(1e-6)

lik_hyperpar_names(::Type{<:TightConstraintLik}) = (:σ,)
function set_lik_hyperpar!(l::TightConstraintLik, name::Symbol, value)
    name === :σ || _unknown_lik_hyperpar(l, name)
    σ = _as_float(value, "TightConstraintLik", :σ)
    σ > 0 || throw(ArgumentError("TightConstraintLik: σ must be positive, got $σ"))
    l.σ = σ
    return l
end

log_dens(l::TightConstraintLik, f::Real, y::Real) = log_dens(GLik(l.σ), f, y)
function log_dens(l::TightConstraintLik, f::AbstractVector, y::AbstractVector)
    return -.5*sum(abs2, (f .- y)/l.σ) - length(f)*(log(l.σ) + .5*log(2π))
end

# analytic tilted moments, forwarded from GLik(σ) — rank 1 (scalar y) ...
_tm1_analytic(l::TightConstraintLik, y::Real, m1::Real, s2::Real, power::Float64) =
    _tm1_analytic(GLik(l.σ), y, m1, s2, power)
function tilted_moments(l::TightConstraintLik, y::Real, m::AbstractVector, S::AbstractMatrix, qr::QuadRule; stein::Bool=false, power::Float64=1.0)
    return tilted_moments(GLik(l.σ), y, m, S, qr; stein=stein, power=power)
end
# ... and rank d (vector y): diagonal kernel N(y; η, σ²/α I) against N(m, S)
function tilted_moments(l::TightConstraintLik, y::AbstractVector, m::AbstractVector, S::AbstractMatrix, qr::QuadRule; stein::Bool=false, power::Float64=1.0)
    α = power
    d = length(y)
    a = α / l.σ^2
    Si = inv(Symmetric(S))
    Λ = Symmetric(Si + a*I)
    μ = Λ \ (Si * m + a * y)
    Σ = inv(Λ)
    C2 = Symmetric(Matrix{Float64}(S) + (l.σ^2/α)*Matrix{Float64}(I, d, d))
    lz = -.5*α*d*(log(2π) + 2*log(l.σ)) + .5*d*log(2π/a) - .5*(y-m)'*(C2 \ (y-m)) - .5*(d*log(2π) + logdet(C2))
    return (z=exp(lz), lz=lz, μ=μ, Σ=Σ)
end

# analytic rule → quadrature/robust machinery never touches constraint sites
_has_analytic_rule(::TightConstraintLik, power) = true
# ...and the rank-d moment rule is closed form too (src/ep.jl trait): constraint
# sites never touch quadrature nodes, so they carry no site_ess diagnostic
_special_moment_rule(::TightConstraintLik) = true
# finite log-sup for the log_ml upper bound (src/ep.jl): N(0; η, σ²I) ≤ (2πσ²)^{-d/2}
_log_sup(l::TightConstraintLik) = -(log(l.σ) + 0.5*log(2π))

# ---------------------------------------------------------------------------
# Constraint-site API
# ---------------------------------------------------------------------------

"""
    add_constraint!(sites, C; σ=1e-6) -> sites

Append a **tight-Gaussian constraint site** for the linear equality constraint
`C x = 0` to a sites vector: one rank-k site `Site(C, zeros(k),
TightConstraintLik(σ))` (k = size(C,1); for k = 1 the observation is the scalar
`0.0`). The ridge `C'C/σ²` then enters `Q` through the ordinary EP site
updates, so every state backend works unchanged — also with a singular
(intrinsic) `Q0`, which the constraint site pins (see the module docstring of
`src/intrinsic.jl` for the σ choice rule and the properness conditions).

The vector is mutated in place when the site fits its element type (e.g.
`Vector{AbstractSite}`); for a homogeneous typed vector (e.g. the
`Vector{Site{1,...}}` of `gmrf_model`) the widened vector is RETURNED instead —
use the return value, or pass `constraints=C` to `EPModel` (which handles it).
`C` may be sparse (stays sparse). Properness (`C'r0 ≈ 0`, `Q0 + C'C` PD) is NOT
checked here — use the `EPModel(...; constraints=C)` keyword or
[`check_constraints`](@ref).
"""
function add_constraint!(sites::Vector, C::AbstractMatrix; σ::Real=1e-6)
    k, p = size(C)
    (0 < k && k < p) || throw(ArgumentError("constraint matrix C must be k×p with 0 < k < p, got $(size(C))"))
    σ > 0 || throw(ArgumentError("constraint σ must be positive, got $σ"))
    rank(Matrix{Float64}(C)) == k || throw(ArgumentError("constraint matrix C must have full row rank k=$k, got rank $(rank(Matrix{Float64}(C)))"))
    s = Site(C, k == 1 ? 0.0 : zeros(k), TightConstraintLik(σ))
    if s isa eltype(sites)
        push!(sites, s)
        return sites
    end
    return vcat(sites, [s])      # homogeneous typed vector: return the widened one
end

# PD probe helpers (ldlt for sparse, cholesky-based isposdef for dense)
function _is_pd_check(A::SparseMatrixCSC)
    try
        ldlt(Symmetric(A)); return true
    catch e
        (e isa PosDefException || e isa ZeroPivotException) || rethrow()
        return false
    end
end
_is_pd_check(A::AbstractMatrix) = isposdef(Symmetric(Matrix{Float64}(A)))

"""
    check_constraints(Q0, r0, C; tol=1e-8, project_r0=false) -> true

Properness checks for a constrained intrinsic model (run automatically by
`EPModel(Q0, sites; constraints=C)`):

1. `C` must be k×p of full row rank k.
2. `C'r0 ≈ 0` (within `tol`, relative to `‖C‖∞·max(1,‖r0‖)`) — for
   constraint-spanning null spaces (`rowspan(C') ⊇ null(Q0)`, the standard
   ICAR/RW2 case) this is exactly the condition that the base measure
   `exp(-.5 x'Q0 x + r0'x)` is proper on `{Cx = 0}`: a nonzero `C'r0` makes the
   constrained posterior **improper**. Throws an `ArgumentError` unless
   `project_r0=true`, which projects `r0 ← r0 − C'(CC')⁻¹ C r0` in place with a
   `@warn`.
3. `Q0 + C'C` must be positive definite — i.e. the constraints pin `null(Q0)`
   (otherwise the prior is improper and the posterior can only be proper if
   the likelihood sites pin the remaining directions — detected at fit time by
   the `EPApprox` constructor). Throws an `ArgumentError`.

(For p > 5000 with a dense `Q0 + C'C` the PD check is skipped with a warning —
the fit-time guard still applies.)
"""
function check_constraints(Q0::AbstractMatrix, r0::AbstractVector, C::AbstractMatrix; tol::Real=1e-8, project_r0::Bool=false)
    k, p = size(C)
    size(Q0) == (p, p) || throw(DimensionMismatch("Q0 is $(size(Q0)) but C is $k×$p — expected p×p"))
    length(r0) == p || throw(DimensionMismatch("r0 has length $(length(r0)), expected $p"))
    rank(Matrix{Float64}(C)) == k || throw(ArgumentError("constraint matrix C must have full row rank k=$k"))
    # (2) C'r0 ≈ 0
    Cr0 = Vector{Float64}(C * r0)
    scale = max(1.0, norm(r0)) * max(1.0, maximum(abs, Matrix{Float64}(C)))
    if maximum(abs, Cr0) > tol * scale
        if project_r0
            r0 .-= Vector{Float64}(C' * ((Matrix{Float64}(C)*Matrix{Float64}(C)') \ Cr0))
            @warn "check_constraints: C'r0 = $(round.(Cr0, sigdigits=3)) ≠ 0 — projecting r0 onto {C'r0 = 0} in place; the unprojected constrained base measure is improper." maxlog=1
        else
            throw(ArgumentError(
                "constraints inconsistent with the base linear term: C'r0 = $(round.(Cr0, sigdigits=3)) " *
                "(> $tol × scale) — the constrained base measure exp(-.5 x'Q0 x + r0'x) on {Cx=0} is improper " *
                "in the null(Q0) directions. Pass project_r0=true to project r0 ← r0 − C'(CC')⁻¹C r0 " *
                "(with a warning), or fix r0."))
        end
    end
    # (3) Q0 + C'C must be PD (constraints pin null(Q0))
    Qaug = Q0 .+ C' * C
    ok = if Qaug isa AbstractSparseMatrix && nnz(Qaug) <= size(Q0,1)^2 ÷ 8
        _is_pd_check(Qaug)
    elseif size(Q0, 1) <= 5000
        _is_pd_check(Qaug)
    else
        @warn "check_constraints: p=$(size(Q0,1)) with dense Q0+C'C — PD check skipped (the EPApprox fit-time guard still catches an improper posterior)." maxlog=1
        true
    end
    ok || throw(ArgumentError(
        "Q0 + C'C is not positive definite: the constraints C do not pin the null space of Q0 — " *
        "the prior is improper (and the posterior is proper only if the likelihood sites pin the " *
        "remaining directions, which is checked at fit time). Use constraints spanning null(Q0) " *
        "(ICAR sum-to-zero, RW2 [1 t])."))
    return true
end

# ---------------------------------------------------------------------------
# Sparse-B exact path: reparameterize x = B z with B a basis of null(C)
# ---------------------------------------------------------------------------

"""
    sparse_null_basis(C) -> B

A basis `B` (p × (p−k)) of `null(C) = {x : Cx = 0}`, i.e. `C*B ≈ 0` with full
column rank — for the reparameterization `x = B z` of the exact sparse-B path
([`reparameterize`](@ref)).

For the standard constraints a SPARSE basis is returned: the sum-to-zero row
`C = c·1'` gets the first-difference basis `D1'` (p×(p−1), 2 nnz per column),
and the RW2 rows `C = [c·1; t]` with `t` an arithmetic progression get the
second-difference basis `D2'` (p×(p−2), 3 nnz per column). For a general `C`
the dense `nullspace(C)` is returned (sparsified when that stays sparse) — the
exact reference for small/medium p.
"""
function sparse_null_basis(C::AbstractMatrix)
    k, p = size(C)
    Cm = C isa AbstractSparseMatrix ? Matrix(C) : Matrix{Float64}(C)
    if k == 1 && p >= 2 && all(==(Cm[1, 1]), Cm)
        # sum-to-zero (up to scale): first differences span null(1')
        # D1 is (p-1)×p: D1[i,i] = 1, D1[i,i+1] = -1  (explicit dims — spdiagm
        # alone would infer a square p×p)
        D1 = sparse(collect(1:p-1), collect(1:p-1), ones(p-1), p-1, p) +
             sparse(collect(1:p-1), collect(2:p), -ones(p-1), p-1, p)
        return sparse(D1')
    end
    if k == 2 && p >= 3
        r1, r2 = Cm[1, :], Cm[2, :]
        if all(==(r1[1]), r1)
            d = diff(r2)
            if !isempty(d) && d[1] != 0 && all(==(d[1]), d)
                # RW2 on a uniform grid t: second differences span null([1 t])
                # D2 is (p-2)×p: D2[i,i]=1, D2[i,i+1]=-2, D2[i,i+2]=1
                D2 = sparse(collect(1:p-2), collect(1:p-2), ones(p-2), p-2, p) +
                     sparse(collect(1:p-2), collect(2:p-1), -2.0 .* ones(p-2), p-2, p) +
                     sparse(collect(1:p-2), collect(3:p), ones(p-2), p-2, p)
                return sparse(D2')
            end
        end
    end
    B = nullspace(Cm)                                       # dense, general case
    Bs = sparse(B)
    return nnz(Bs) * 8 <= p * (p - k) ? Bs : B
end

"""
    reparameterize(M::EPModel, B) -> EPModel

Exact sparse-B reparameterization `x = B z` of a (possibly constrained) model:
returns the z-model with base precision `Q_z = B'Q0 B` (PD when the constraints
pin null(Q0); SPARSE when `B` and `Q0` are sparse, so the sparse backend is
preserved), base linear term `r0_z = B'r0`, and sites `Aᵢ B` (constraint sites
`TightConstraintLik` are dropped — `C B = 0` makes them identities). Requires
`C*B ≈ 0` if `M` carries constraints.

Moments map back with [`map_moments`](@ref) / [`map_var`](@ref):
`μ_x = B μ_z`, `Σ_x = B Σ_z B'`. `log_ml` of the z-model is the evidence under
the surface-measure convention (for orthonormal `B`); the tight-Gaussian
constraint-site path converges to it minus `½·logdet(2π·C Q0⁺ C')` as σ→0
(module docstring).
"""
function reparameterize(M::EPModel, B::AbstractMatrix)
    p = dim(M)
    size(B, 1) == p || throw(DimensionMismatch("B must have $p rows, got $(size(B,1))"))
    Q0z = B' * M.Q0 * B
    Q0z = (Q0z + Q0z') / 2                    # symmetrize (sparse stays sparse)
    r0z = Vector{Float64}(B' * M.r0)
    sites = AbstractSite[]
    for s in M.sites
        s.lik isa TightConstraintLik && continue    # C*B = 0: constraint auto-satisfied
        push!(sites, Site(s.A * B, s.y, s.lik, s.offset))
    end
    return EPModel(Q0z, sites; r0=r0z)
end

"""
    map_moments(B, μz, Σz) -> (μx, Σx)
    map_var(B, Σz) -> var_x

Map z-space moments back to x-space under `x = B z`:
`μ_x = B μ_z`, `Σ_x = B Σ_z B'`, and `map_var` returns `diag(B Σ_z B')` cheaply
(rowwise norms, no full p×p product needed when only variances are wanted —
`vec(sum((B*Σz) .* B, dims=2))`).
"""
map_moments(B::AbstractMatrix, μz::AbstractVector, Σz::AbstractMatrix) = (B * μz, B * Σz * B')
map_var(B::AbstractMatrix, Σz::AbstractMatrix) = vec(sum((B * Σz) .* B, dims=2))

# ---------------------------------------------------------------------------
# Exact-constraint reference utilities (validation; cf. Latte ConstrainedGMRF):
# with Q̃ = Q + C'C, the constrained inverse is
#   Σ_c = Q̃⁻¹ − Q̃⁻¹C'(C Q̃⁻¹ C')⁻¹ C Q̃⁻¹
# ---------------------------------------------------------------------------

"""
    constrained_cov(Q, C) -> Σ_c

Exact covariance of the Gaussian `N` with precision `Q` (PSD, `null(Q)` spanned
by the rows of `C`) under the hard constraint `Cx = 0`:
`Σ_c = Q̃⁻¹ − Q̃⁻¹C'(C Q̃⁻¹ C')⁻¹ C Q̃⁻¹` with `Q̃ = Q + C'C` — the pseudo-inverse of
`Q` on `{Cx = 0}`. Reference for validating the tight-Gaussian constraint site
as σ→0.
"""
function constrained_cov(Q::AbstractMatrix, C::AbstractMatrix)
    Qm = Matrix{Float64}(Q); Cm = Matrix{Float64}(C)
    Qi = inv(Symmetric(Qm + Cm' * Cm))          # Q̃⁻¹
    G = Symmetric(Cm * Qi * Cm')                # C Q̃⁻¹ C'
    return Symmetric(Qi - (Qi * Cm') * (G \ (Cm * Qi)))
end

"""
    pseudo_logdet(Q; tol=...) -> log det⁺(Q)

Log pseudo-determinant of a PSD matrix: sum of `log λᵢ` over eigenvalues
`λᵢ > tol` (tol relative to λmax). The log-det of the intrinsic prior on its
range — the σ→0 limit of `logdet(Q + C'C/σ²)` up to the constraint constant.
"""
function pseudo_logdet(Q::AbstractMatrix; rtol::Real=1e-10)
    F = eigen(Symmetric(Matrix{Float64}(Q)))
    tol = rtol * max(maximum(F.values), 1e-300)
    return sum(log, F.values[F.values .> tol])
end
