#basic idea of Likelihood type stolen from GaussianProcesses.jl
abstract type Likelihood end

# CONVENTION (status.md TODO "log_ml constant bookkeeping"): the built-in
# observation likelihoods are FULLY NORMALIZED inside `log_dens` —
# `log_dens(lik, η, y)` is the log observation density/pmf `log p(y | η)`,
# constants included (e.g. GLik(σ) carries the `-log σ - ½log 2π` of
# N(y; η, σ²)). Hence `log_ml(G)` is the full log marginal likelihood `log m(y)`
# for models built from them. A custom likelihood that is deliberately
# UNNORMALIZED is the user's responsibility: `log_ml` then reports the evidence
# of the model as written, and the missing constant must be tracked (and added)
# by the user.

# standard-normal cdf/pdf in log form, built on SpecialFunctions (erfc/erfcx)
_normcdf(x) = 0.5 * erfc(-x / sqrt(2))
_normlogcdf(x) = x < 0 ? log(0.5) + log(erfcx(-x / sqrt(2))) - 0.5 * x^2 :
                          log(0.5 * erfc(-x / sqrt(2)))
_normlogpdf(x) = -0.5 * x^2 - 0.5 * log(2π)

"""
    GLik(σ=1.0)

Gaussian likelihood with known noise standard deviation `σ`, FULLY NORMALIZED
on the UNSCALED linear predictor:
`log_dens(GLik(σ), η, y) = -.5*((η-y)/σ)^2 - log(σ) - .5*log(2π)`,
i.e. the log-density of `N(y; η, σ²)`. Use it directly on unscaled sites:
`glm_model(X, y, GLik(σ), τ)` models `yᵢ = X[:,i]'x + εᵢ`, `εᵢ ~ N(0, σ²)`.
(Do NOT pre-scale `X`/`y` by `1/σ` with `GLik(σ)` — that would double-apply σ;
the old scaled-site convention `glm_model(X./σ, y./σ, GLik(), τ)` is obsolete,
though it describes the same model: the factor shape `-.5((η-y)/σ)²` is
identical, so the EP fixed point is unchanged, only the constant `-log σ`
moves into `log_dens`.) Because `log_dens` is normalized, `log_ml(G)` is the
full log marginal likelihood `log m(y)` for Gaussian observation models.
`GLik()` is the unit-variance case `σ = 1`, bit-identical to
`-.5*(η-y)^2 - .5*log(2π)`.
"""
mutable struct GLik <: Likelihood
    σ :: Float64
end
GLik() = GLik(1.0)

"""
    set_σ!(g::GLik, σ)

Set the noise standard deviation of a `GLik` **in place** (σ > 0 required).
Used by hyperparameter sweeps (`ep_grid(...; hp=[:sites, ...])`) to move a
likelihood parameter without rebuilding the model or the `EPApprox` — the EP
site updates then pick up the new σ on the next `fit!`. Construction syntax
is unchanged; `GLik` is mutable so that the field can be changed in place.
"""
function set_σ!(g::GLik, σ::Real)
    σ > 0 || throw(ArgumentError("GLik: σ must be positive, got $σ"))
    g.σ = Float64(σ)
    return g
end

function log_dens(g::GLik, f, y)
    return -.5*((f-y)/g.σ)^2 - log(g.σ) - .5*log(2π)
end

"""
    Logit()

Bernoulli likelihood with logistic link: `log_dens(Logit(), η, y)` is
`log σ(η)` for `y == true` and `log(1 - σ(η))` otherwise.
"""
struct Logit <: Likelihood
end

#Link function - move to struct
# NB: `const` so that log_dens(Logit, ...) infers Float64 — a non-const global
# makes every call box (return type Any), which dominates the quadrature loops
# in the EP hot path (perf_gap.md §3).
const logistic = (x)->1/(1+exp(-x))
const loglogistic = (x)->-log1pexp(-x)
function log_dens(t::Logit, f, y)
    return y ? loglogistic(f) : loglogistic(-f)
end

"""
    PoisLik()

Poisson likelihood with exponential (log) link:
`log_dens(PoisLik(), η, y) = y*η - exp(η) - lgamma(1+y)`.
"""
struct PoisLik <: Likelihood
end

#Poisson observation with exponential link function
function log_dens(poisson::PoisLik, f, y)
    return y*f - exp(f) - lgamma(1.0 + y)
end

"""
    PoisLikA(a)

Poisson likelihood with exponential (log) link and rate scale `a`:
`log_dens(PoisLikA(a), η, y) = y*(η + log a) - a*exp(η) - lgamma(1+y)`,
i.e. `y ~ Poisson(a*exp(η))`. Used for binned Poisson-process counts in
log-Gaussian Cox models, where `a` is the cell area (`PoisLik()` is the
a = 1 special case). Tilted moments go through the generic quadrature path.
"""
mutable struct PoisLikA <: Likelihood
    a :: Float64
end

"""
    set_a!(l::PoisLikA, a)

Set the rate scale `a` of a `PoisLikA` **in place** (a > 0 required), e.g. the
cell area of an LGCP model. Used by hyperparameter sweeps
(`ep_grid(...; hp=[:sites, ...])`) to move a likelihood parameter without
rebuilding the model.
"""
function set_a!(l::PoisLikA, a::Real)
    a > 0 || throw(ArgumentError("PoisLikA: a must be positive, got $a"))
    l.a = Float64(a)
    return l
end

function log_dens(l::PoisLikA, f, y)
    return y*(f + log(l.a)) - l.a*exp(f) - lgamma(1.0 + y)
end

#Bernoulli outcome with probit link: log_dens = log Φ(η) for y true, log Φ(-η)
#otherwise. Tilted moments are analytic (see moments.jl), so quadrature is
#only used for fractional EP (power ≠ 1).
"""
    ProbitLik()

Bernoulli likelihood with probit link: `log_dens(ProbitLik(), η, y)` is
`log Φ(η)` for `y` true and `log Φ(-η)` otherwise. Tilted moments are
analytic for `power == 1` (closed forms in `src/moments.jl`).
"""
struct ProbitLik <: Likelihood
end

log_dens(::ProbitLik, f, y) = y ? _normlogcdf(f) : _normlogcdf(-f)

#Hard constraint |η| ≤ R in d = 1 (indicator of the hard sphere / interval).
#Tilted moments are analytic (truncated normal, see moments.jl).
"""
    HardSphere(R)

Hard constraint `|η| ≤ R` in d = 1 (indicator of the interval `[-R, R]`).
`log_dens(HardSphere(R), η, y)` is `0` inside and `-Inf` outside. Tilted
moments are analytic (truncated-normal closed forms via `erf`,
`src/moments.jl`), so quadrature is never called on this likelihood.
"""
struct HardSphere <: Likelihood
    R :: Float64
end

log_dens(h::HardSphere, η, y) = abs(η) <= h.R ? 0.0 : -Inf

#allow anonymous function as inverse link
struct BernLik{F} <: Likelihood
    invlink :: F
end


#Bernoulli outcome with user-specified link
function log_dens(bl::BernLik, f, y)
    p = bl.invlink(f)
    return (y>0 ? log(p) : log(1-p))
end

#Binomial (k,n) outcome with user-specified inverse link, as ONE rank-1 site
#per observation — no expansion into n Bernoulli sites (which is what
#eval/latte/ep_grid.jl build_sites does, fine for tokyo's n≤2 but O(n) sites
#for large n). log_dens below is the FULL pmf, including log C(n,k).
"""
    BinomialLik(invlink, k, n)

Binomial observation `k ~ Binomial(n, p)` with `p = invlink(η)`, as a single
rank-1 site (one site per observation, however large `n` — no expansion into
`n` Bernoulli sites):

    log_dens(BinomialLik(invlink, k, n), η, y)
        = log C(n,k) + k·log p + (n−k)·log(1−p),    p = invlink(η)

`y` is unused — the observation `(k, n)` is carried by the likelihood itself,
so pass `nothing` (or the `(k, n)` tuple) as the site's `y`. Typical use:
`Site(reshape(X[:,i], 1, p), nothing, BinomialLik(logistic, kᵢ, nᵢ))`.

`log_dens` is the full pmf **including the binomial coefficient**, so the
`log_ml` constant of this likelihood is 0: for a model whose sites are
`BinomialLik`s, `log_ml(G)` is directly the EP estimate of `log p(y)` (up to
the usual `log Z0` base-measure convention of `log_ml`), whereas the
equivalent `n`-Bernoulli expansion (`BernLik`) drops `Σᵢ log C(nᵢ, kᵢ)`.
Tilted moments go through the generic rank-1 quadrature path
(`tilted_moments`, `src/moments.jl`), whose cost is O(1) in `n` (no analytic
rule — none is clean for a binomial factor). On strongly informative
large-`n` factors the tilted density is sharply peaked and Gauss–Hermite
under-resolves it (as for any peaked factor): use `robust=true` (automatic
trapezoid fallback) or `qr=trap_rule(L, N)`.
"""
mutable struct BinomialLik{F} <: Likelihood
    invlink :: F
    k :: Int
    n :: Int
    function BinomialLik(invlink::F, k::Integer, n::Integer) where {F}
        0 <= k <= n || throw(ArgumentError("need 0 ≤ k ≤ n, got k=$k, n=$n"))
        n >= 1 || throw(ArgumentError("need n ≥ 1, got n=$n"))
        new{F}(invlink, Int(k), Int(n))
    end
end

"""
    set_k!(bl::BinomialLik, k)   /   set_n!(bl::BinomialLik, n)

Set the observed count `k` (resp. the number of trials `n`) of a
`BinomialLik` **in place** (0 ≤ k ≤ n, n ≥ 1 required). Used by
hyperparameter sweeps (`ep_grid(...; hp=[:sites, ...])`) to move the
observation carried by the likelihood without rebuilding the site.
"""
function set_k!(bl::BinomialLik, k::Integer)
    0 <= k <= bl.n || throw(ArgumentError("need 0 ≤ k ≤ n=$(bl.n), got k=$k"))
    bl.k = Int(k)
    return bl
end
function set_n!(bl::BinomialLik, n::Integer)
    n >= 1 || throw(ArgumentError("need n ≥ 1, got n=$n"))
    bl.k <= n || throw(ArgumentError("need k=$(bl.k) ≤ n=$n"))
    bl.n = Int(n)
    return bl
end

function log_dens(bl::BinomialLik, f, y)
    p = bl.invlink(f)
    k, n = bl.k, bl.n
    # log C(n,k); the k·log p and (n−k)·log(1−p) terms are skipped when their
    # coefficient is 0, so p = 0 with k = 0 (resp. p = 1 with k = n) gives a
    # finite value instead of 0·(−Inf) = NaN
    ld = loggamma(n + 1) - loggamma(k + 1) - loggamma(n - k + 1)
    k > 0 && (ld += k * log(p))
    n > k && (ld += (n - k) * log1p(-p))
    return ld
end

#Ising hard constraint: factor I(|η| = 1). Tilted moments are analytic
#(see moments.jl), so quadrature is never called on this likelihood.
"""
    IsingLik()

Hard constraint `|η| = 1` (Ising spin). Tilted moments are analytic
(`tanh`), so quadrature is never called on this likelihood.
"""
struct IsingLik <: Likelihood
end

function log_dens(::IsingLik, η, y)
    return abs(abs(η) - 1) < 1e-10 ? 0.0 : -Inf
end

#multivariate Gaussian likelihood N(y; η, I_d), any dimension d
"""
    GaussLik()

Multivariate Gaussian likelihood `N(y; η, I_d)` of any rank `d`:
`log_dens(GaussLik(), η, y) = -.5*sum(abs2, η .- y) - .5*d*log(2π)`.
"""
struct GaussLik <: Likelihood
end

function log_dens(::GaussLik, η, y)
    return -.5*sum(abs2, η .- y) - .5*length(y)*log(2π)
end

#pairwise repulsion factor exp(-β H(||η - center||)) for a gas model,
#η = x_i - x_j; center is used when one of the two particles is pinned
"""
    RepulseLik(β, H; center=nothing)

Pairwise repulsion factor `exp(-β H(‖η - center‖))` for a gas model, with
`η = x_i - x_j`; `center=nothing` means the origin (used when one of the two
particles is pinned).
"""
struct RepulseLik{F,C} <: Likelihood
    β :: Float64
    H :: F       # H(r) for r ≥ 0
    center :: C  # nothing means the origin
end

RepulseLik(β, H) = RepulseLik(β, H, nothing)

log_dens(r::RepulseLik, η, y) = -r.β * r.H(norm(r.center === nothing ? η : η .- r.center))

#unary confining factor exp(-V(η))
"""
    ConfineLik(V)

Unary confining factor `exp(-V(η))` (e.g. a harmonic trap `V(η) = ‖η‖²/2`).
"""
struct ConfineLik{F} <: Likelihood
    V :: F   # confining potential V(η)
end

log_dens(c::ConfineLik, η, y) = -c.V(η)

#Laplace (double exponential) prior factor, normalized: p(η) = (λ/2) exp(-λ|η|).
#Used in the sparse linear model (Seeger 2008), where the non-Gaussian
#sites are prior factors on the coefficients. Log-concave, which is what
#keeps EP numerically stable here.
"""
    LaplaceLik(λ)

Laplace (double-exponential) prior factor, normalized:
`log_dens(LaplaceLik(λ), η, y) = log(λ/2) - λ*abs(η)`. Used in the sparse
linear model (`sparse_lm`), where the non-Gaussian sites are prior factors
on the coefficients.
"""
struct LaplaceLik <: Likelihood
    λ :: Float64
end

log_dens(l::LaplaceLik, η, y) = log(l.λ/2) - l.λ*abs(η)

#Spike-and-slab prior factor f(η) = w δ(η) + (1-w) N(η; 0, τ2): a point mass
#at 0 (the spike, probability w) plus a Gaussian slab. The factor has no
#density w.r.t. Lebesgue measure, so log_dens below is only the continuous
#(slab) part — EP never calls it, because tilted_moments has an analytic
#rule for this likelihood (see moments.jl) that handles the spike mass
#exactly. (The field is named w, not π, so that `2π` elsewhere in a scope
#where w is bound still means 2*Base.π.)
"""
    SpikeSlabLik(w, τ2)

Spike-and-slab prior factor `f(η) = w δ(η) + (1-w) N(η; 0, τ2)`: a point mass
at 0 (the spike, probability `w`) plus a Gaussian slab of variance `τ2`.
The factor has no density w.r.t. Lebesgue measure, so `log_dens` is only the
continuous (slab) part — EP never calls it, because `tilted_moments` has an
analytic rule for this likelihood that handles the spike mass exactly.
"""
mutable struct SpikeSlabLik <: Likelihood
    w :: Float64    # spike probability
    τ2 :: Float64   # slab variance
end

"""
    set_w!(l::SpikeSlabLik, w)   /   set_τ2!(l::SpikeSlabLik, τ2)

Set the spike probability `w` (0 ≤ w ≤ 1) resp. the slab variance `τ2` (> 0)
of a `SpikeSlabLik` **in place**. Used by hyperparameter sweeps over `(w, τ2)`
(`ep_grid(...; hp=[:sites, (G,w) -> set_w!(G.model.sites[i].lik, w)])`): the
analytic tilted-moment rule and `inclusion_probs` read `l.w`/`l.τ2` at every
site update, so the next `fit!` picks the new value up with no rebuild.
"""
function set_w!(l::SpikeSlabLik, w::Real)
    0 <= w <= 1 || throw(ArgumentError("SpikeSlabLik: w must be in [0,1], got $w"))
    l.w = Float64(w)
    return l
end
function set_τ2!(l::SpikeSlabLik, τ2::Real)
    τ2 > 0 || throw(ArgumentError("SpikeSlabLik: τ2 must be positive, got $τ2"))
    l.τ2 = Float64(τ2)
    return l
end

log_dens(l::SpikeSlabLik, η, y) = log1p(-l.w) - .5*(η^2/l.τ2 + log(2π*l.τ2))

# ── spurious-fixed-point detection (see log_ml_ub in src/ep.jl) ──
# `_is_pmf(lik)` is true when every site factor is ≤ 1 pointwise: fully
# normalized pmfs in the observation (Poisson/Bernoulli families) or indicator
# constraints (Ising, hard sphere). Then m(y) ≤ 1 and log_ml ≤ 0 is a hard
# upper bound — a converged EP fit above it is a spurious fixed point.
# Density-valued factors (GLik, GaussLik, LaplaceLik, SpikeSlabLik, …) can
# exceed 1, so models containing them get no bound (Inf).
_is_pmf(::PoisLik) = true
_is_pmf(::PoisLikA) = true
_is_pmf(::Logit) = true
_is_pmf(::ProbitLik) = true
_is_pmf(::BernLik) = true
_is_pmf(::IsingLik) = true
_is_pmf(::HardSphere) = true
_is_pmf(::BinomialLik) = true
_is_pmf(::Likelihood) = false
