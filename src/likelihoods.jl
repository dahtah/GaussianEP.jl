#basic idea of Likelihood type stolen from GaussianProcesses.jl
abstract type Likelihood end

# ── set_lik_hyperpar!: ONE generic entry point for likelihood/site hyperparameters ──
# (This replaces the old per-field setters set_σ!/set_a!/set_w!/set_τ2!/set_k!/set_n!,
# which were hard-removed; set_offset! became set_lik_hyperpar!(::Site, :offset, v),
# defined in src/model.jl. The base-measure setters set_Q0!/set_r0!/set_tau!/rebuild!
# still exist but are NOT exported — call them as GaussianEP.set_Q0!(G, ...) etc.)

"""
    lik_hyperpar_names(T::Type{<:Likelihood}) -> Tuple{Vararg{Symbol}}
    lik_hyperpar_names(lik::Likelihood)         -> Tuple{Vararg{Symbol}}

Names of the **settable** hyperparameters of a likelihood type, for use with
[`set_lik_hyperpar!`](@ref). Empty for likelihoods that take all their parameters
at construction (e.g. `Logit()`). Function-valued fields (e.g. `BinomialLik.invlink`,
`RepulseLik.H`) are never settable — reconstruct the likelihood instead.
"""
lik_hyperpar_names(::Type{<:Likelihood}) = ()
lik_hyperpar_names(x) = lik_hyperpar_names(typeof(x))

# unknown name / unsupported likelihood: informative ArgumentError. If `name` is a
# FIELD of the likelihood but not a settable numeric hyperparameter (function-valued
# field such as BinomialLik.invlink or RepulseLik.H), say so and point at
# reconstruction (maintainer decision Q5).
function _unknown_lik_hyperpar(lik, name::Symbol)
    T = typeof(lik)
    if name ∈ fieldnames(T)
        throw(ArgumentError("$T: field :$name is not a settable hyperparameter " *
              "(function-valued fields are fixed at construction) — reconstruct the " *
              "likelihood with the new value instead"))
    end
    sup = lik_hyperpar_names(T)
    throw(ArgumentError("$T has no settable hyperparameter :$name; supported: " *
          (isempty(sup) ? "(none — take hyperparameters at construction)" :
                          join((":" * string(s) for s in sup), ", "))))
end

_as_float(value, T, name) =
    value isa Real ? Float64(value) :
    throw(ArgumentError("$T: :$name must be a real number, got $(typeof(value))"))

"""
    set_lik_hyperpar!(lik, name::Symbol, value)            -> lik
    set_lik_hyperpar!(lik; name=value, ...)                -> lik   (kwargs convenience)
    set_lik_hyperpar!(lik, names::AbstractVector{Symbol}, values) -> lik
    set_lik_hyperpar!(lik, :name => value, ...)            -> lik   (pairs form)
    set_lik_hyperpar!(s::Site, name::Symbol, value)        -> s     (:offset at site level,
                                                                    other names forward to s.lik)

Set likelihood (or site) hyperparameter(s) **in place** and return the object, so
hyperparameter sweeps (`ep_grid(...; hp=[(:sites, apply!)])`) can move a parameter
without rebuilding the model or the `EPApprox` — the next `fit!` picks the new value
up through the site updates. One method per likelihood type; the supported names are
listed by [`lik_hyperpar_names`](@ref) and validation matches the constructors
(e.g. `σ > 0`, `0 ≤ w ≤ 1`, `0 ≤ k ≤ n`).

Examples:
```julia
set_lik_hyperpar!(G.model.sites[1].lik, :σ, 0.5)                 # GLik / TightConstraintLik
set_lik_hyperpar!(l, :a, 0.25)                                   # PoisLikA
set_lik_hyperpar!(l; w=0.3, τ2=9.0)                              # SpikeSlabLik (kwargs)
set_lik_hyperpar!(bl, [:k, :n], (5, 8))                          # BinomialLik (vector form)
set_lik_hyperpar!(bl, :k => 5, :n => 8)                          # BinomialLik (pairs form)
set_lik_hyperpar!(G.model.sites[1], :offset, 0.7)                # Site offset
# ep_grid closure:
hp = [(:sites, (G, σ) -> set_lik_hyperpar!(G.model.sites[1].lik, :σ, σ))]
```

Unknown names throw an `ArgumentError` listing the supported names; function-valued
fields (e.g. `:invlink`, `:H`) are rejected with a "reconstruct the likelihood"
message. User-defined `mutable struct MyLik <: Likelihood ... end` extends the API by
adding `GaussianEP.set_lik_hyperpar!(::MyLik, ::Symbol, ::Any)` and
`GaussianEP.lik_hyperpar_names(::Type{<:MyLik})`.
"""
function set_lik_hyperpar! end

# fallback: any likelihood with an unsupported name
set_lik_hyperpar!(lik::Likelihood, name::Symbol, value) = _unknown_lik_hyperpar(lik, name)
# catch-all: first argument must be a Likelihood or a Site
set_lik_hyperpar!(x, name::Symbol, value) =
    throw(ArgumentError("set_lik_hyperpar! is defined for Likelihood and Site objects, got $(typeof(x))"))

# kwargs convenience: set_lik_hyperpar!(l; w=0.3, τ2=9.0)
function set_lik_hyperpar!(x; kw...)
    isempty(kw) && throw(ArgumentError("set_lik_hyperpar!: no hyperparameter keyword given"))
    for (k, v) in pairs(kw)
        set_lik_hyperpar!(x, k, v)
    end
    return x
end
# vector-of-names + values form (grid code carrying names/values as data, Q7)
function set_lik_hyperpar!(x, names::AbstractVector{Symbol}, values)
    length(names) == length(values) ||
        throw(DimensionMismatch("set_lik_hyperpar!: got $(length(names)) names but $(length(values)) values"))
    for (n, v) in zip(names, values)
        set_lik_hyperpar!(x, n, v)
    end
    return x
end
# pairs form: set_lik_hyperpar!(l, :w => 0.3, :τ2 => 9.0)
function set_lik_hyperpar!(x, p::Pair{Symbol}, ps::Pair{Symbol}...)
    set_lik_hyperpar!(x, p.first, p.second)
    for q in ps
        set_lik_hyperpar!(x, q.first, q.second)
    end
    return x
end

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

# log of the Mills ratio φ(x)/Φ(x), cancellation-free as x → -∞: for x < 0,
# φ(x)/Φ(x) = √(2/π)/erfcx(-x/√2) exactly (the e^{-x²/2} cancels analytically),
# so no difference of two ~-x²/2 quantities is formed (mirrors the erfcx form
# of _normlogcdf). Used by the analytic Laplace tilted moments (src/moments.jl).
function _log_mills_ratio(x::Real)
    x < 0 && return 0.5*log(2/π) - log(erfcx(-x/sqrt(2)))
    return _normlogpdf(x) - _normlogcdf(x)
end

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
`-.5*(η-y)^2 - .5*log(2π)`. The noise level can be moved **in place** with
`set_lik_hyperpar!(g, :σ, σ)` (σ > 0 required; see [`set_lik_hyperpar!`](@ref)) —
`GLik` is mutable so that the field can be changed without rebuilding the model.
"""
mutable struct GLik <: Likelihood
    σ :: Float64
end
GLik() = GLik(1.0)

lik_hyperpar_names(::Type{<:GLik}) = (:σ,)
function set_lik_hyperpar!(g::GLik, name::Symbol, value)
    name === :σ || _unknown_lik_hyperpar(g, name)
    σ = _as_float(value, "GLik", :σ)
    σ > 0 || throw(ArgumentError("GLik: σ must be positive, got $σ"))
    g.σ = σ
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
a = 1 special case). The rate scale can be moved **in place** with
`set_lik_hyperpar!(l, :a, a)` (a > 0 required; see [`set_lik_hyperpar!`](@ref)).
Tilted moments go through the generic quadrature path.
"""
mutable struct PoisLikA <: Likelihood
    a :: Float64
end

lik_hyperpar_names(::Type{<:PoisLikA}) = (:a,)
function set_lik_hyperpar!(l::PoisLikA, name::Symbol, value)
    name === :a || _unknown_lik_hyperpar(l, name)
    a = _as_float(value, "PoisLikA", :a)
    a > 0 || throw(ArgumentError("PoisLikA: a must be positive, got $a"))
    l.a = a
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
The radius can be moved **in place** with `set_lik_hyperpar!(h, :R, R)`
(R > 0 required; see [`set_lik_hyperpar!`](@ref)); `HardSphere` is mutable
for that purpose.
"""
mutable struct HardSphere <: Likelihood
    R :: Float64
end

lik_hyperpar_names(::Type{<:HardSphere}) = (:R,)
function set_lik_hyperpar!(h::HardSphere, name::Symbol, value)
    name === :R || _unknown_lik_hyperpar(h, name)
    R = _as_float(value, "HardSphere", :R)
    R > 0 || throw(ArgumentError("HardSphere: R must be positive, got $R"))
    h.R = R
    return h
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

# The observation (k, n) carried by the likelihood can be moved **in place** with
# `set_lik_hyperpar!(bl, :k, k)` / `set_lik_hyperpar!(bl, :n, n)` (0 ≤ k ≤ n, n ≥ 1
# required; see [`set_lik_hyperpar!`](@ref)). `invlink` is function-valued and NOT
# settable — reconstruct as `BinomialLik(newlink, k, n)`.
lik_hyperpar_names(::Type{<:BinomialLik}) = (:k, :n)
function set_lik_hyperpar!(bl::BinomialLik, name::Symbol, value)
    if name === :k
        value isa Integer || throw(ArgumentError("BinomialLik: k must be an integer, got $(typeof(value))"))
        0 <= value <= bl.n || throw(ArgumentError("BinomialLik: need 0 ≤ k ≤ n=$(bl.n), got k=$value"))
        bl.k = Int(value)
    elseif name === :n
        value isa Integer || throw(ArgumentError("BinomialLik: n must be an integer, got $(typeof(value))"))
        value >= 1 || throw(ArgumentError("BinomialLik: need n ≥ 1, got n=$value"))
        bl.k <= value || throw(ArgumentError("BinomialLik: need k=$(bl.k) ≤ n=$value"))
        bl.n = Int(value)
    else
        _unknown_lik_hyperpar(bl, name)
    end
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
    RepulseLik(β, H, center)

Pairwise repulsion factor `exp(-β H(‖η - center‖))` for a gas model, with
`η = x_i - x_j`; `center=nothing` means the origin (used when one of the two
particles is pinned). `center` may also be a real or a vector of reals
(it broadcasts against `η`).

The scalar hyperparameters can be moved **in place** with
`set_lik_hyperpar!(r, :β, β)` and `set_lik_hyperpar!(r, :center, c)` (see
[`set_lik_hyperpar!`](@ref)); `RepulseLik` is mutable for that purpose. `H` is
function-valued and NOT settable — reconstruct as `RepulseLik(β, newH; center=c)`.
NB: the type parameter `C` of the old `RepulseLik{F,C}` was dropped so that
`:center` is always settable in place; the field is now
`center :: Union{Nothing, Real, AbstractVector{<:Real}}`.
"""
mutable struct RepulseLik{F} <: Likelihood
    β :: Float64
    H :: F       # H(r) for r ≥ 0
    center :: Union{Nothing, Real, AbstractVector{<:Real}}  # nothing means the origin
end

RepulseLik(β, H) = RepulseLik(β, H, nothing)

lik_hyperpar_names(::Type{<:RepulseLik}) = (:β, :center)
function set_lik_hyperpar!(r::RepulseLik, name::Symbol, value)
    if name === :β
        β = _as_float(value, "RepulseLik", :β)
        r.β = β          # interaction strength: any real (repulsion for β > 0)
    elseif name === :center
        (value === nothing || value isa Real || value isa AbstractVector{<:Real}) ||
            throw(ArgumentError("RepulseLik: center must be nothing, a real, or a vector of reals, got $(typeof(value))"))
        r.center = value
    else
        _unknown_lik_hyperpar(r, name)
    end
    return r
end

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

Laplace (double-exponential) factor, normalized:
`log_dens(LaplaceLik(λ), η, y) = log(λ/2) - λ*abs(η - c)` with center
`c = y` when `y` is a real number (Laplace observation likelihood centered at
`y`) and `c = 0` otherwise (`y = nothing` — the prior-factor use in the sparse
linear model `sparse_lm`, where the non-Gaussian sites are prior factors on
the coefficients). Tilted moments are ANALYTIC for any power (fractional EP
included — `f^α` is again Laplace-shaped), see `src/moments.jl`, so quadrature
is never called on this likelihood. The rate can be moved **in place** with
`set_lik_hyperpar!(l, :λ, λ)` (λ > 0 required; see [`set_lik_hyperpar!`](@ref));
`LaplaceLik` is mutable for that purpose.
"""
mutable struct LaplaceLik <: Likelihood
    λ :: Float64
end

lik_hyperpar_names(::Type{<:LaplaceLik}) = (:λ,)
function set_lik_hyperpar!(l::LaplaceLik, name::Symbol, value)
    name === :λ || _unknown_lik_hyperpar(l, name)
    λ = _as_float(value, "LaplaceLik", :λ)
    λ > 0 || throw(ArgumentError("LaplaceLik: λ must be positive, got $λ"))
    l.λ = λ
    return l
end

# center of the Laplace factor: a real observation y is the center; anything
# else (nothing — the sparse_lm prior factor) means the origin
_laplace_c(y::Real) = Float64(y)
_laplace_c(y) = 0.0

log_dens(l::LaplaceLik, η, y) = log(l.λ/2) - l.λ*abs(η - _laplace_c(y))

# ── QuantileLik: asymmetric-Laplace ("tilted-Laplace") likelihood for ──
# quantile regression (Koenker & Bassett; the "usual" Bayesian quantile
# regression likelihood, e.g. Yu & Moyeed 2001). The check loss
#   ρ_α(u) = u*(α - (u < 0))
# gives the density p(y|η) = (α(1-α)/σ)·exp(-ρ_α(y-η)/σ) in y, whose mode —
# and α-quantile — is η: a model with QuantileLik(α, σ) sites targets
# q_α(y|x) = f(x). As a factor in η it is piecewise exponential with a kink
# at η = y (left slope α/σ, right slope (1-α)/σ), so it has an ANALYTIC
# tilted-moments rule (moments.jl, _tm1_piecewise_exp — same split-at-kink
# construction as LaplaceLik) and quadrature is never called on it.
"""
    QuantileLik(α, σ=1.0)

Asymmetric-Laplace likelihood for quantile regression:
`log_dens(l, η, y) = log(α(1-α)) - log(σ) - ρ_α(y-η)/σ` with the check loss
`ρ_α(u) = u*(α - (u<0))`. The α-quantile of `y` given the linear predictor
`η` is `η`, whatever `σ` — so sites with this likelihood model the
conditional α-quantile of the response. `α ∈ (0,1)` is the quantile level
(fixed by the user — it defines the target, not a tuned hyperparameter),
`σ > 0` is the scale of the residual asymmetric-Laplace density and can be
moved in place with `set_lik_hyperpar!(l, :σ, σ)` (also `:α`), e.g. for
`ep_grid` sweeps over (σ, prior) that maximise the EP log marginal
likelihood. `QuantileLik` is mutable for that purpose.
"""
mutable struct QuantileLik <: Likelihood
    α :: Float64   # quantile level, 0 < α < 1
    σ :: Float64   # scale of the asymmetric Laplace, σ > 0
    function QuantileLik(α::Real, σ::Real)
        0 < α < 1 || throw(ArgumentError("QuantileLik: α must be in (0,1), got $α"))
        σ > 0 || throw(ArgumentError("QuantileLik: σ must be positive, got $σ"))
        new(Float64(α), Float64(σ))
    end
end
QuantileLik(α::Real) = QuantileLik(α, 1.0)

lik_hyperpar_names(::Type{<:QuantileLik}) = (:α, :σ)
function set_lik_hyperpar!(l::QuantileLik, name::Symbol, value)
    if name === :α
        α = _as_float(value, "QuantileLik", :α)
        0 < α < 1 || throw(ArgumentError("QuantileLik: α must be in (0,1), got $α"))
        l.α = α
    elseif name === :σ
        σ = _as_float(value, "QuantileLik", :σ)
        σ > 0 || throw(ArgumentError("QuantileLik: σ must be positive, got $σ"))
        l.σ = σ
    else
        _unknown_lik_hyperpar(l, name)
    end
    return l
end

# check loss ρ_α(u) = αu for u ≥ 0, (1-α)(-u) for u < 0 (dual-safe: only the
# branch test is non-smooth, at u = 0 — a measure-zero set for the tilted
# integrals, and the θ-parameterized rules in derivs.jl thread Duals through)
_checkloss(u::Real, α::Real) = u * (α - (u < 0))

log_dens(l::QuantileLik, η::Real, y::Real) =
    log(l.α*(1-l.α)) - log(l.σ) - _checkloss(y - η, l.α)/l.σ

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

# The hyperparameters (w, τ2) can be moved **in place** with
# `set_lik_hyperpar!(l, :w, w)` / `set_lik_hyperpar!(l, :τ2, τ2)` or together via
# `set_lik_hyperpar!(l; w=..., τ2=...)` (see [`set_lik_hyperpar!`](@ref)) — used by
# hyperparameter sweeps over (w, τ2), e.g.
# `ep_grid(...; hp=[(:sites, (G,w) -> set_lik_hyperpar!(G.model.sites[1].lik, :w, w))])`.
# The analytic tilted-moment rule and `inclusion_probs` read `l.w`/`l.τ2` at every
# site update, so the next `fit!` picks the new value up with no rebuild.
lik_hyperpar_names(::Type{<:SpikeSlabLik}) = (:w, :τ2)
function set_lik_hyperpar!(l::SpikeSlabLik, name::Symbol, value)
    if name === :w
        w = _as_float(value, "SpikeSlabLik", :w)
        0 <= w <= 1 || throw(ArgumentError("SpikeSlabLik: w must be in [0,1], got $w"))
        l.w = w
    elseif name === :τ2
        τ2 = _as_float(value, "SpikeSlabLik", :τ2)
        τ2 > 0 || throw(ArgumentError("SpikeSlabLik: τ2 must be positive, got $τ2"))
        l.τ2 = τ2
    else
        _unknown_lik_hyperpar(l, name)
    end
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

# ── kinked-factor trait ──
# `_is_kinked(lik)` is true when the site factor exp(log_dens) has a kink
# (piecewise-defined, non-smooth) in η. The ANALYTIC tilted-moment rules
# handle the kink exactly, but any QUADRATURE over the tilted density
# (e.g. the tilted expectation of ∂θ log f in logml_grad_site, src/derivs.jl)
# needs trapezoid nodes: Gauss–Hermite under-resolves the kink (rel err
# ~1e-3-1e-2 with QuadRule(40..60)). logml_grad_site switches its default
# rule on this trait.
_is_kinked(::LaplaceLik) = true
_is_kinked(::QuantileLik) = true
_is_kinked(::Likelihood) = false
_is_pmf(::Likelihood) = false
