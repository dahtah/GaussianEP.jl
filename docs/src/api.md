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
