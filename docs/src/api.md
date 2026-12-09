# API

## Core EP loop

```@docs
ep
GaussianEP.fit!
log_ml
log_ml_ub
min_ess
```

Per-site quadrature-quality diagnostics live on the result: `G.site_ess`
(ESS of the nodes behind each site's last tilted moments, `NaN` when the
moments are closed form), `G.site_degenerate` / `G.ndegenerate` /
`G.ndegenerate_total` (degenerate no-op updates — the tilted integrand ≈ 0 on
every node or a single node carrying all the weight — which silently drop the
factor from `log_ml`; `log_ml` warns when they are present).

## Models and sites

```@docs
EPModel
Site
```

## Constrained models

Intrinsic (improper-prior) models are made proper by pinning the null space
of `Q0` with linear constraints — see the `constraints` keyword of `EPModel`:

```@docs
add_constraint!
check_constraints
```

## Quadrature rules

```@docs
QuadRule
trap_rule
```

## Tilted moments

```@docs
tilted_moments
```

## Likelihoods

```@docs
GLik
Logit
PoisLik
PoisLikA
ProbitLik
HardSphere
IsingLik
GaussLik
RepulseLik
ConfineLik
LaplaceLik
QuantileLik
SpikeSlabLik
BinomialLik
```

## Extension guide: custom likelihoods

A likelihood is any subtype of `GaussianEP.Likelihood`. What you must (and
may) define, in increasing order of effort:

**Required.**
- `GaussianEP.log_dens(lik, η, y)` — the log factor, `η` the linear
  predictor `A*x + offset` (a scalar for rank-1 sites, a `Vector` for
  rank-`d` sites), `y` the observation attached to the site. Everything
  else (tilted moments by quadrature, EP sweeps, LOO, log density) is
  generic over this. Smooth factors: `QuadRule(k)` is fine. **Kinked**
  factors (piecewise-defined in `η`, e.g. Laplace-type): Gauss–Hermite
  under-resolves the kink — fit with `trap_rule(L, N)`, `robust=true`
  or `robust=:adaptive`, or add an analytic rule (below).

**Optional — in-place hyperparameters** (let `ep_grid`/`@epmodel` sweeps
move a parameter without rebuilding the model):
- `GaussianEP.lik_hyperpar_names(::Type{<:MyLik})` → tuple of symbols, and
- `GaussianEP.set_lik_hyperpar!(l::MyLik, name::Symbol, value)` — validate
  and mutate in place, return `l`.
Mutable struct, `Float64` fields. The site-level name `:offset` is generic
and always available. In `@epmodel`, declared names are matched to site
likelihoods implicitly through `lik_hyperpar_names`.

**Optional — analytic tilted moments** (exact, no quadrature; worth it for
kinked or sharply informative factors). Three pieces, all dispatched on
your type:
- `GaussianEP._tm1_analytic(l::MyLik, y, m1::Real, s2::Real, power::Float64)`
  — rank-1 rule: moments of `f(η)^power · N(η; m1, s2)`, return the tuple
  `(lz, μ, σ2)` (a *tuple*, not a scalar — differentiate components
  individually if you need Duals through it) or `nothing` to fall back to
  quadrature (e.g. for `power ≤ 0`). All existing rules are log-space
  (`logaddexp`, `_normlogcdf`, erfcx Mills ratios) for stability.
- `GaussianEP.tilted_moments(l::MyLik, y, m::AbstractVector,
  S::AbstractMatrix, qr::QuadRule; stein, power)` — vector entry point;
  typically assert rank 1, call `_tm1_analytic`, and fall back to
  `_tilted_moments_1d`.
- `GaussianEP._has_analytic_rule(l::MyLik, power)` in `src/ep.jl` — gate
  the robust-machinery checks (they do not apply to exact rules).

**Optional — log-marginal-likelihood gradients** (`logml_grad`,
`logml_grad_site`; all in `src/derivs.jl`):
- `GaussianEP.dlog_dens_dθ(l::MyLik, name::Symbol, η, y)` — analytic
  `∂θ log_dens`. Without it, a generic ForwardDiff-through-reconstruction
  fallback is used, which requires a positional constructor that accepts
  `Real` (Dual) values.
- `GaussianEP._log_dens_θ(l::MyLik, ::Val{name}, θ, η, y)` — dual-safe
  `log_dens` with the hyperparameter replaced by a free scalar `θ`
  (likelihood fields are `Float64`, so Duals cannot ride the struct).
- `GaussianEP._tm1_analytic_θ(l::MyLik, ::Val{name}, θ, y, m1, s2, power)`
  — optional θ-parameterized analytic moment rule (else the Dual falls
  through to quadrature via `_log_dens_θ`).

**Optional — traits:**
- `GaussianEP._is_kinked(::MyLik)` — kinked factors get a trapezoid-rule
  default in `logml_grad_site` (Gauss–Hermite would silently under-resolve
  the tilted expectation).
- `GaussianEP._is_pmf(::MyLik)` — true only for fully normalized pmfs in
  the observation, enabling the spurious-fixed-point bound `log_ml ≤ 0`.

Reference implementations: `LaplaceLik` and `QuantileLik` (kinked, analytic
rank-1 rules + gradients), `SpikeSlabLik` (non-density mixture, analytic
rule + distributional site gradient), `GLik` (smooth, analytic rank-d).

## Likelihood and site hyperparameters

Mutable likelihoods (`GLik`, `PoisLikA`, `SpikeSlabLik`, `BinomialLik`, `HardSphere`,
`LaplaceLik`, `RepulseLik`, `TightConstraintLik`) and `Site` carry their
hyperparameters in place via one generic entry point — used by
`ep_grid(...; hp=[(:sites, apply!)])` sweeps:

```@docs
set_lik_hyperpar!
lik_hyperpar_names
```

## Model builders

```@docs
glm_model
ising_model
gas_model
sparse_lm
spike_slab_lm
```

!!! note "Basic SPDE/GMRF builders are internal, not exported"
    The minimal finite-difference / SPDE model builders
    `GaussianEP.gmrf_model`, `GaussianEP.lgcp_model`,
    `GaussianEP.lgcp_model_spde` and `GaussianEP.matern_precision_2d`
    (and the 1D AR-type helper behind `gmrf_1d`) are **not exported** — they
    are toys kept as internals for the test suite, still reachable qualified,
    e.g. `GaussianEP.gmrf_model(Q0, y, lik)`. For external modelling work we
    recommend fuller GMRF / spatial-statistics packages in the Julia ecosystem
    (e.g. [GaussianRandomFields.jl](https://github.com/ranocha/GaussianRandomFields.jl)
    and related SPDE tooling) rather than these in-repo approximations.
    `gmrf_1d` remains exported as the minimal 1D example used in the
    "Sparse GMRF backend" notebook (`docs/src/notebooks/gmrf_sparse.md`).

## Leave-one-out

Approximate leave-one-out prediction and model criticism from a fitted `G`,
based on the per-site cavity tilted normalizers `G.logZi`:

```@docs
loo_logp
loo_pred
loo_elpd
loo_loss
ZeroOneLoss
LogLoss
```

## Hyperparameter selection

```@docs
glm_regpath
glm_autotune
ep_grid
RegPath
AutoTuneResult
EPGridResult
```

## Legacy GLM interface

```@docs
EPApprox
ep_glm
GLMSites
se
```
