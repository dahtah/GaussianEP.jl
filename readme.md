# GaussianEP.jl

A package for inference in latent Gaussian models via Expectation Propagation (Minka, 2001).

Expectation Propagation (EP) forms a Gaussian approximation to a target distribution. Here the target is any **product-structure model** over a latent Gaussian variable `x ∈ R^p`:

```
p(x) ∝ exp(-½ x'Q0 x + r0'x) · ∏ᵢ fᵢ(Aᵢ x)
```

i.e. a Gaussian base measure (the prior) times arbitrary factors ("sites") that each depend on a low-dimensional linear projection `Aᵢ x` of the latent variable. This covers GLMs (one site per observation), Gauss–Markov random field models (GMRFs, e.g. GP classification on a grid), log-Gaussian Cox processes, Ising models, pairwise-interaction models, and sparse linear models with Laplace or spike-and-slab priors.

In GLMs, EP is typically much more accurate than other variational approximations, and much faster than MCMC.

## Status

Experimental. GLMs with Gaussian or sparse priors, GMRF/LGCP models, Ising and gas models all fit through one interface (`ep` / `fit!` on an `EPModel`), with dense, Cholesky and sparse (CHOLMOD) linear-algebra backends and sequential, mini-batch or parallel sweeps. Speed is decent but can certainly be improved (see `status.md`, `perf_profile2.md`).

## Usage

Running a logistic regression is easy. Let us first generate some data.
```{julia}
n = 100
X = randn(2,n) #regression matrix. Note that X is p × n contrary to common convention!
φ = (x)-> 1/(1+exp(-x)) #logistic function
w_true = [-1,1] #"true" coefficients
prob = φ.(X'*w_true) #prob of observing a 1
y = rand(n) .<= prob #observations ("labels")
```

Then we can run GaussianEP. Build the model with `glm_model` and run EP on it with `ep`:
```{julia}
M = glm_model(X, y, Logit())   # GLM: prior N(0, τ⁻¹I) with τ = 0.01 (default), one site per observation
G = ep(M; qr=QuadRule(20))     # run expectation propagation (qr = quadrature rule for the site moments)
mean(G) #approx posterior mean
cov(G)  #approx posterior covariance
var(G); se(G) #marginal variances / standard errors
log_ml(G) #EP estimate of the (log) marginal likelihood
logdensity(M, mean(G)) #log-density of the model itself at a point (up to a constant)
```

The legacy entry point `ep_glm(X, y, Logit())` fits the same model on the original GLM code path and returns an equivalent approximation.

### Other models

```{julia}
M = gmrf_1d(y, Logit(); ρ=1.0)        # 1D GMRF prior Q0 = ρL+I, unary logit sites (sparse backend by default)
M = lgcp_model(counts; ρ=1.0, τ=1.0)  # log-Gaussian Cox process on an L×L grid, Poisson cell counts
M = lgcp_model_spde(counts; c=2, κ=1.0, σ²=1.0) # SPDE/Matérn variant, grid-size-consistent
M = ising_model(H; field=h)           # Ising model on a graph with coupling matrix H
M = sparse_lm(X, y, λ)                # linear model with Laplace prior (sparse linear model)
M = spike_slab_glm(X, y, Logit(), 0.1, 100.0) # spike-and-slab prior: PIPs via inclusion_probs(G), support(G)
```

### Backends and sweep modes

`ep(M; backend=...)` selects the linear-algebra backend: `:auto` (default — sparse `Q0` → sparse CHOLMOD backend, otherwise dense), `:dense` (full `Q` + `Σ` with Woodbury updates), `:cholesky` (in-place Cholesky up/downdates, no drift), `:sparse` (CHOLMOD with a cached fill-reducing ordering and Takahashi selected inversion for marginal variances).

```{julia}
G = ep(M; batch=64)        # mini-batch EP: blocks of 64 sites computed in parallel, applied serially
G = ep(M; parallel=true)   # full parallel (damped Jacobi); also enables cached-marginal sweeps (refresh=8)
G = ep(M; damp=0.5, power=0.5)  # damping and fractional EP for hard targets
G = ep(M; robust=true)     # automatic trapezoid-rule fallback when quadrature moments disagree
```

## Details

### Prior

The default prior over the weights is a zero-mean Gaussian with covariance $\mathbf{I}\tau^{-1}$. $\tau$ is a prior precision and can be set:
```{julia}
M = glm_model(X, y, Logit(), 10.0) # τ = 10
G = ep(M)
```
The (log) marginal likelihood is also approximated and can be extracted via:
```{julia}
log_ml(G)
```
This allows for hyperparameter selection on τ — either by scanning a grid with `glm_regpath(X, y, Logit(), τ0, τ1)` (a regularisation path over τ, warm-started along the path) or directly with `glm_autotune(X, y, Logit(), τ0, τ1)`, which returns `(τ_opt, G, path)` with `G` refitted at the τ maximising the EP log marginal likelihood.

### Likelihoods 

The likelihood is set via the third argument of `glm_model`: 
```{julia}
G = ep(glm_model(X, y, PoisLik())) #switch to Poisson lik. with mean exp(η)
```
Available likelihoods include `Logit`, `ProbitLik`, `PoisLik`/`PoisLikA(a)`, `BernLik`, `GaussLik`/`GLik`, `IsingLik`, `LaplaceLik`, `QuantileLik(α, σ)` (asymmetric-Laplace, for quantile regression), `SpikeSlabLik`, `RepulseLik`, `ConfineLik`, `HardSphere`. Analytic tilted moments exist for the Gaussian, Ising, spike-and-slab, probit, hard-sphere, Laplace and asymmetric-Laplace cases; everything else uses Gauss–Hermite quadrature (`QuadRule(k)`), a trapezoid rule (`trap_rule(L, N)`) for kinked factors, or Stein's lemma (`stein=true`).

It is possible to define your own custom likelihood function — see the "Extension guide: custom likelihoods" in the API docs (`docs/src/api.md`) for the full ladder (quadrature-only → settable hyperparameters → analytic tilted moments → log-ml gradients). For instance, here we define a likelihood that is logistic for some observations and Poisson for others: 
```{julia}
struct MixedLik{L1,L2} <: GaussianEP.Likelihood
    lik1 :: L1
    lik2 :: L2
end

function GaussianEP.log_dens(ml::MixedLik, η, y)
    return (y.type==1 ? GaussianEP.log_dens(ml.lik1,η,y.value) : GaussianEP.log_dens(ml.lik2,η,y.value))
end

#The observations y can be a vector of anything
#Here we make it a vector of tuples (type,value)
y = [(type=i,value=rand() > .5) for _ in 1:10 for i in 1:2]
X = randn(2,length(y))
G = ep(glm_model(X, y, MixedLik(Logit(),PoisLik())))
```

### Spike-and-slab variable selection

`spike_slab_glm(X, y, lik, w, τ2)` adds one spike-and-slab prior site per coefficient (spike probability `w`, slab precision `τ2`). After fitting, posterior inclusion probabilities and the support estimate are:
```{julia}
G = ep(spike_slab_glm(X, y, Logit(), 0.1, 100.0))
inclusion_probs(G)        # PIP per coefficient
GaussianEP.support(G)     # indices with PIP > 0.5 (qualify: Distributions also exports `support`)
```
`spike_slab_glm_autotune(X, y, lik; ...)` tunes `(w, τ2)` by EP log marginal likelihood.

## Author

Simon Barthelmé, CNRS, Gipsa-lab.

## References

A few useful references:

- Minka, T. P. (2001). A family of algorithms for approximate Bayesian inference (Doctoral dissertation, Massachusetts Institute of Technology).
- Opper, M., & Winther, O. (2000). ADATAP — Gaussian expectation propagation.
- Seeger, M. (2005). Bayesian inference for exponential family PCA / EP in exponential families.
- Seeger, M. (2008). Bayesian inference and optimal design for the sparse linear model.
- Herbrich (2005), On Gaussian Expectation Propagation, https://citeseerx.ist.psu.edu/document?repid=rep1&type=pdf&doi=17d40397aeedaeb61a2324ec52edaecb93093ca5
- Dehaene, G., & Barthelmé, S. (2018). Expectation propagation in the large data limit. Journal of the Royal Statistical Society. Series B (Statistical Methodology), 80(1), 199-217.
- Anceschi et al. (2024). Scalable expectation propagation for GLMs.


