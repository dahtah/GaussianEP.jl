# API

## Core EP loop

```@docs
ep
GaussianEP.fit!
log_ml
```

## Models and sites

```@docs
EPModel
Site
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
SpikeSlabLik
BinomialLik
```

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
