# ===========================================================================
# Approximate leave-one-out (LOO) cross-validation from an EP fixed point
#
# At an EP fixed point the cavity of site i — q_{-i}(x) ∝ q(x) / t̃_i(A_i x) —
# approximates the posterior WITHOUT observation i, so its marginal in
# η_i = A_i x + off_i,  q_{-i}(η_i) = N(η_i; m_i + off_i, S_i),  gives
#
#   Z_i = ∫ f_i(A_i x + off_i) q_{-i}(x) dx = ∫ f_i(η) N(η; m_i + off_i, S_i) dη
#       ≈ p(y_i | y_{-i})            (LOO predictive of the observed outcome).
#
# Z_i is EXACTLY the tilted normalizer z of site i against its full cavity —
# the `lzt` returned by `tilted_moments` (before the evidence-term correction
# logz_i = lz + logZ(cavity) − logZ(tilted)), which the EP sweeps already
# compute on every site update through the same analytic/quadrature path as
# the cavity moments. We therefore STORE it per site in `G.logZi`, refreshed on
# every sweep (in `_site_update_1d`, the rank-1 hot path `_hot1d_compute!`, and
# the rank-d `site_update`, exactly where `G.logz[i]` is written), and expose it
# read-only below. At the fixed point the stored values are the fixed-point
# cavities' log Z_i.
#
# Semantics (documented per the task):
# - power=α (fractional EP): log Z_i is ALWAYS computed against the FULL
#   (power=1) cavity with the TRUE factor — the actual leave-one-out cavity,
#   not the α-shrunk one used for the tilted moments of the update. In the
#   power=1 paths this is the `lzt` of the update itself; in the power≠1 paths
#   the evidence computation already recomputes it at cavity(G,i,1.0) and we
#   store that value (lzt1), identically to the per-site evidence term logz_i.
# - robust=:adaptive: in the power=1 paths the stored lzt is the one from the
#   BEST computation (one-pass detector + fallback ladder), exactly as used
#   for the evidence term — log_ml and the LOO quantities stay honest. In the
#   power≠1 recomputation the plain rule is used, again mirroring the evidence
#   term. robust=true/:trap likewise stores the trap-rule lzt when the
#   disagreement check fires.
# - moments=:quadratic: the stored log Z_i is the quadratic (2nd-order Taylor
#   at the cavity mean) approximation of the tilted normalizer, i.e. the same
#   approximation the site update uses — not a quadrature value.
# - Degenerate cavities (site row direction lost PD, or the tilted integral
#   underflowed, e.g. a hard-constraint site whose cavity misses the support)
#   store log Z_i = -Inf: the LOO predictive mass is (numerically) zero.
#
# Because all built-in OBSERVATION likelihoods are fully normalized inside
# log_dens (log p(y|η), constants included — see the convention note at the
# top of src/likelihoods.jl), Z_i is a probability for pmf/indicator sites
# (Logit, ProbitLik, BernLik, BinomialLik, PoisLik, PoisLikA, IsingLik,
# HardSphere: 0 ≤ Z_i ≤ 1) and a predictive DENSITY (w.r.t. Lebesgue measure,
# can exceed 1) for continuous ones (GLik, GaussLik). Prior/factor sites
# (LaplaceLik, SpikeSlabLik, RepulseLik, ConfineLik, ...) are not observation
# likelihoods — loo_* on such sites is the cavity integral of the factor, not
# a predictive probability.
# ===========================================================================

# per-site LOO log normalizers must exist before they can be read: they are
# stored by the EP sweeps (or transplanted by warm_start), so a freshly
# constructed EPApprox still has logZi == 0 — guard against reading that
function _check_fitted(G::EPApprox)
    if G.status === :unfit && all(iszero, G.logZi)
        throw(ArgumentError(
            "loo_*: no per-site log Z_i stored (G was never fitted and logZi is still " *
            "zero) — run fit!(G) or ep(M) first; note warm_start(M, G) transplants " *
            "logZi, so a warm-started approximation is readable before its first fit!"))
    end
    return nothing
end

"""
    loo_logp(G::EPApprox) -> Vector{Float64}

Approximate leave-one-out (LOO) log predictive density per site,
`loo_logp(G)[i] = log Z_i` with

    Z_i = ∫ f_i(A_i x + off_i) q_{-i}(x) dx ≈ p(y_i | y_{-i}),

where `q_{-i}` is the EP cavity of site i (the Gaussian approximation `q`
with the site approximation of site i removed — at the fixed point this
approximates the posterior without observation i). `Z_i` is the tilted
normalizer of site i against its full cavity, computed by the EP sweeps
through the same analytic/quadrature path as the cavity moments and stored
per site in `G.logZi` (refreshed on every sweep; see src/loo.jl for the exact
`power=`/`robust=`/`moments=` semantics).

Because the built-in observation likelihoods are fully normalized inside
`log_dens`, for **pmf sites** (Logit, ProbitLik, BernLik, BinomialLik, PoisLik,
PoisLikA, IsingLik, HardSphere) `Z_i = P(y_i | y_{-i})` is a probability and
`loo_logp(G)[i] ≤ 0`; for **continuous sites** (GLik, GaussLik) it is a log
predictive density at the observed `y_i` (can be positive). Sites whose tilted
integral underflowed get `log Z_i = -Inf`.

Call after `fit!`/`ep` — reading a freshly constructed, never-fitted `G`
(all-zero `logZi`) throws an `ArgumentError` (a `warm_start`ed `G` carries the
transplanted `logZi` and is readable). See also
[`loo_pred`](@ref), [`loo_elpd`](@ref), [`loo_loss`](@ref).
"""
function loo_logp(G::EPApprox)
    _check_fitted(G)
    return Float64.(G.logZi)
end

"""
    loo_elpd(G::EPApprox) -> Float64

ELPD (expected log predictive density) under the approximate LOO scheme:
`loo_elpd(G) = sum(loo_logp(G)) = Σᵢ log Zᵢ` — the sum of the LOO log
predictive densities `log p(yᵢ|y₋ᵢ)`. (Distinct from the cavity-expected log
loss `loo_loss(G, LogLoss())`, which by Jensen is ≥ `-loo_elpd(G)/n`; use
[`loo_loss`](@ref) for E[L(Aᵢx, yᵢ)] under the LOO posterior.)
"""
loo_elpd(G::EPApprox) = sum(loo_logp(G))

"""
    loo_pred(G::EPApprox) -> Vector{Float64}

Approximate LOO predictive of the OBSERVED outcome per site:
`loo_pred(G)[i] = Z_i = exp(loo_logp(G)[i]) = ∫ f_i(A_i x + off_i) q_{-i}(x) dx`.

For **discrete (pmf/indicator) sites** (`_is_pmf(lik)`: Logit, ProbitLik,
BernLik, BinomialLik, PoisLik, PoisLikA, IsingLik, HardSphere — check the site's
likelihood, e.g. `Bool` `y` for Logit/ProbitLik/BernLik) this is exactly
`P(y_i | y_{-i})` and is **clamped to [0,1]** (the cavity integral is a
probability; the clamp only removes numerical overshoot). For **continuous
sites** (GLik, GaussLik) it is a predictive density at `y_i` — NOT a
probability, not clamped (can exceed 1). (For losses defined directly on the
linear predictor `η = A_i x + off_i` — e.g. 0/1, squared error — use
[`loo_loss`](@ref), which integrates `L(η, y)` against the Gaussian cavity
marginal by quadrature.)
"""
function loo_pred(G::EPApprox)
    lz = loo_logp(G)
    p = exp.(lz)
    for i in eachindex(p)
        # discrete sites: Z_i is a probability mass of the observed outcome
        if _is_pmf(G.model.sites[i].lik)
            p[i] = clamp(p[i], 0.0, 1.0)
        end
    end
    return p
end

# ---------------------------------------------------------------------------
# LOO LOSS: E[L(A_i x + off_i, y_i)] under the leave-one-out posterior,
# approximated by the EP cavity q_{-i}.  The cavity marginal of
# η_i = A_i x + off_i is Gaussian, N(m_i + off_i, S_i) with
# (m_i, S_i) = cavity(G, i, 1.0) (the FULL power=1 cavity, as for the LOO
# predictive), so the expectation is a Gaussian integral computed by the
# SAME quadrature machinery as the tilted moments (GH tensor grid, or the
# sparse grid of qr.grid):
#
#   E_{q_{-i}}[L(η_i, y_i)] = ∫ L(η, y_i) N(η; m_i + off_i, S_i) dη
#                            = Σ_k w_k L(η_k, y_i),   η_k = m_i + off_i + L_chol z_k.
# ---------------------------------------------------------------------------

# cavity marginal of η_i = A_i x + off_i: N(m + off, S), (m, S) = cavity(G, i, 1.0)
function _loo_cavity_marginal(G::EPApprox, i::Int)
    s = G.model.sites[i]
    m, S = cavity(G, i, 1.0)          # marginal of ξ = A_i x
    return (m .+ s.offset, S)         # shift by the offset: η = ξ + off
end

# E_{N(m,S)}[g(η)] by quadrature (qr.x/qr.w are the N(0,1) GH rule: Σ w = 1,
# x = √2·x_gh, so η = m + L z with z a tensor of qr.x / the columns of qr.grid).
# For rank-1 the integrand g is called with the SCALAR η (matching the rank-1
# log_dens methods), for rank-d with the vector η.
function _quad_expectation(g, m::AbstractVector, S::AbstractMatrix, qr::QuadRule)
    d = length(m)
    L = try
        cholesky(Symmetric(Matrix{Float64}(S))).L
    catch
        F = eigen(Symmetric(Matrix{Float64}(S)))
        cholesky(Symmetric(F.vectors * Diagonal(clamp.(F.values, 1e-12, Inf)) * F.vectors')).L
    end
    acc = 0.0
    if d == 1
        s = L[1, 1]
        for k in eachindex(qr.x)
            acc += qr.w[k] * g(m[1] + s * qr.x[k])
        end
        return acc
    end
    if qr.grid === nothing
        k = length(qr.x)
        for I in CartesianIndices(ntuple(_ -> 1:k, d))
            z = [qr.x[I[j]] for j in 1:d]
            w = 1.0
            for j in 1:d
                w *= qr.w[I[j]]
            end
            acc += w * g(m .+ L * z)
        end
    else
        Z = qr.grid
        for n in 1:size(Z, 2)
            acc += qr.w[n] * g(m .+ L * view(Z, :, n))
        end
    end
    return acc
end

# generic user loss: callable (η, y) -> Real, integrated against the cavity
function _loo_site_loss(G::EPApprox, i::Int, loss, m, S, qr::QuadRule)
    y = G.model.sites[i].y
    return _quad_expectation(η -> loss(η, y), m, S, qr)
end

"""
    ZeroOneLoss()

The 0/1 misclassification loss for classification sites: `L(η, y) = 1` unless
the observed outcome `y` is the modal one under the site's pmf at `η`
(`p_y(η) = exp(log_dens(lik, η, y)) ≥ 0.5`). `loo_loss(G, ZeroOneLoss())` is the
mean over sites of `E_{q_{-i}}[L(A_i x + off_i, y_i)]`, computed by quadrature
against the Gaussian cavity marginal — see [`loo_loss`](@ref). Binary pmf
sites only (Logit/ProbitLik/BernLik with `Bool` `y`); throws for other sites.
"""
struct ZeroOneLoss end
function _loo_site_loss(G::EPApprox, i::Int, ::ZeroOneLoss, m, S, qr::QuadRule)
    s = G.model.sites[i]
    (size(s.A, 1) == 1 && _is_pmf(s.lik)) ||
        throw(ArgumentError("ZeroOneLoss needs a rank-1 pmf (classification) site, got rank $(size(s.A,1)) lik $(typeof(s.lik))"))
    y = s.y
    return _quad_expectation(m, S, qr) do η
        py = exp(log_dens(s.lik, η, y))   # mass of the observed outcome at η (scalar η for rank-1)
        py >= 0.5 ? 0.0 : 1.0
    end
end

"""
    LogLoss()

The log loss `L(η, y) = -log p(y | η)` (the site's normalized log pmf/density).
`loo_loss(G, LogLoss())` is the mean over sites of `E_{q_{-i}}[-log p(y_i|η_i)]`,
computed by quadrature against the Gaussian cavity marginal — see
[`loo_loss`](@ref).  Note this is the cavity-EXPECTED log loss, which by Jensen
is ≥ `-log Z_i = loo_logp(G)[i]` (the log predictive density; `loo_elpd` sums
those) — both quantities are available.
"""
struct LogLoss end
function _loo_site_loss(G::EPApprox, i::Int, ::LogLoss, m, S, qr::QuadRule)
    s = G.model.sites[i]
    return _quad_expectation(m, S, qr) do η
        -log_dens(s.lik, η, s.y)
    end
end

"""
    loo_loss(G::EPApprox, loss; qr::QuadRule=QuadRule(40)) -> Float64

Mean approximate-LOO loss over the sites:

    loo_loss(G, loss) = (1/n) Σᵢ E_{q_{-i}}[ loss(A_i x + off_i, y_i) ],

where `q_{-i}` is the EP cavity of site i — at the fixed point the Gaussian
approximation of the posterior WITHOUT observation i — so `A_i x + off_i` is
Gaussian under it, `N(m_i + off_i, S_i)` with `(m_i, S_i) = cavity(G, i, 1.0)`,
and the expectation is computed by QUADRATURE against that Gaussian marginal,
exactly the same way the tilted moments are computed (`qr`; tensor GH grid, or
the sparse grid of `qr.grid`). `loss` is either

- a plain callable `(η, y) -> Real` — `η` is the (vector) linear predictor
  `A_i x + off_i`, `y = G.model.sites[i].y`. E.g. squared error for a rank-1
  regression site: `loo_loss(G, (η, y) -> (η[1] - y)^2)`; or
- one of the exported ready-made losses: [`ZeroOneLoss`](@ref) (hard 0/1
  misclassification for binary classification sites) and [`LogLoss`](@ref)
  (`-log p(y|η)`; the cavity-expected log loss — cf. [`loo_elpd`](@ref) for the
  log predictive density `Σᵢ log Zᵢ`, which differs by Jensen's inequality).

Note the loss sees the full linear predictor `η`, not just the scalar predictive
`Zᵢ` — that is what makes e.g. the 0/1 loss (a step function of `η`) and
regression losses on `η` computable. Call after `fit!`/`ep`.
"""
function loo_loss(G::EPApprox, loss; qr::QuadRule=QuadRule(40))
    _check_fitted(G)
    n = nsites(G)
    acc = 0.0
    for i in 1:n
        m, S = _loo_cavity_marginal(G, i)
        acc += _loo_site_loss(G, i, loss, m, S, qr)
    end
    return acc / n
end
