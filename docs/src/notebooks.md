# Notebooks

Worked examples live as executable [Literate.jl](https://github.com/fredrikekre/Literate.jl)
scripts in `docs/notebooks/*.jl`. At build time `docs/make.jl` executes each
of them and renders the output to `docs/src/notebooks/*.md`, which is what
gets published below.

Each notebook is a step-by-step tutorial: build a model in GaussianEP.jl's own
terms (an `EPModel`: a Gaussian prior precision `Q0` plus one `Site` per
observation), fit it with `ep`, then read the result — posterior means and
standard deviations, the log marginal likelihood, predictions, plots.

- [GLM logistic regression](notebooks/glm_logistic.md) — fit a Bayesian
  logistic regression and choose its regularisation: coefficients against the
  truth, the log marginal likelihood, the regularisation path over the prior
  precision (`glm_regpath`) and its empirical-Bayes optimum
  (`glm_autotune`), plus spike-and-slab variable selection
  (`spike_slab_glm`, `inclusion_probs`). Start here for a model with a
  ready-made builder. Rendered from `docs/notebooks/glm_logistic.jl`.
- [GP classification](notebooks/gp_classification_literate.md) — write an
  `EPModel` yourself: a Gaussian process prior (RBF kernel from
  KernelFunctions.jl, precision `Q0 = K⁻¹`) with one `Logit()` site per
  observation, then predict class probabilities at new inputs and plot the
  latent mean with a credible band (~95% test accuracy). This is the pattern
  to reuse for any "Gaussian latent field + non-Gaussian observations" model.
  Rendered from `docs/notebooks/gp_classification_literate.jl`.
- [Sparse GMRF](notebooks/gmrf_sparse.md) — the same pattern on a sparse
  prior: a 1-D Gaussian Markov random field with Bernoulli-logistic
  observations (`gmrf_1d`, tridiagonal `Q0`). Shows that the sparse and dense
  solvers agree on a small field, how to plot the posterior field, and how to
  scale to `p = 3000` nodes with `parallel=true`. Read this before fitting a
  latent field with thousands of nodes. Rendered from
  `docs/notebooks/gmrf_sparse.jl`.
- [Quantile regression](notebooks/quantile_regression.md) — predict a
  conditional *quantile* rather than a mean, with the asymmetric-Laplace
  likelihood `QuantileLik(α, σ)`: linear quantile regression for several
  levels against a known truth, hyperparameters tuned by the marginal
  likelihood (`@epmodel` + `autotune_logml`), and a 1-D GP quantile curve with
  a credible band. Read this for prediction bands, heteroscedasticity, or any
  target other than the mean. Rendered from
  `docs/notebooks/quantile_regression.jl`.

To add your own notebook, drop a `my_example.jl` Literate script into
`docs/notebooks/` and rebuild the docs — it will appear here automatically.
See `docs/README.md` for details.
