# # Logistic regression with GaussianEP.jl
#
# Fitting a Bayesian logistic regression on synthetic data, end to end: build
# the model, run EP, read off coefficients, the log marginal likelihood, the
# regularisation path over the prior precision and an empirical-Bayes choice of
# that precision — plus spike-and-slab variable selection on the same data.
#
# Along the way you will see the three things you will want on your own data:
# how to specify a model (`glm_model`), how to fit it (`ep`, or `EPApprox` +
# `fit!` when you want to change fitting options), and how to read the result
# (`mean`, `se`, `log_ml`, the path helpers, posterior inclusion
# probabilities).
#
# Run this file standalone with `julia --project=docs docs/notebooks/glm_logistic.jl`,
# or build the docs with `julia --project=docs docs/make.jl` — Literate then
# executes this file and renders it to `docs/src/notebooks/glm_logistic.md`.

# %% [markdown]
# ## 1. Synthetic data
#
# `p = 8` coefficients and `n = 300` observations. The design matrix `X` is
# `p × n` (one column per observation, as `glm_model` expects). The true
# coefficient vector is sparse — only 5 of the 8 entries are non-zero — which
# the last section will try to recover.

# %%
using GaussianEP, Random, Statistics, LinearAlgebra

Random.seed!(123)
p, n = 8, 300
X = randn(p, n)                                    # design matrix, p × n
βtrue = [2.0, -1.5, 1.0, 0.0, 0.0, 0.8, -0.6, 0.0] # sparse truth
sigmoid(z) = 1 / (1 + exp(-z))
y = rand(n) .< sigmoid.(X' * βtrue)                # Bernoulli responses, logistic link
println("n = $n observations, p = $p coefficients, $(sum(y)) positives")

# %% [markdown]
# ## 2. Fit the GLM with EP
#
# `glm_model(X, y, Logit())` builds the `EPModel`: a Gaussian prior
# `N(0, τ⁻¹I)` on the coefficients (`τ = 0.01` by default) as the base
# measure, plus one rank-1 `Logit()` site per observation — that is, the model
# is
#
# ```math
# p(\beta \mid y) \propto \exp\bigl(-\tfrac{\tau}{2}\|\beta\|^2\bigr)
#   \prod_{i=1}^n \sigma\bigl((2y_i - 1)\,x_i'\beta\bigr) .
# ```
#
# `ep` runs EP to convergence and returns the Gaussian approximation `G`:
# `mean(G)` and `se(G)` are the posterior mean and standard deviation of the
# coefficients, and `log_ml(G)` is the EP estimate of the log marginal
# likelihood — the quantity to compare models and to tune `τ` by.

# %%
M = glm_model(X, y, Logit())
G = ep(M)
println("log_ml(G) = $(round(log_ml(G), digits = 4))")
println("coefficient   estimate   truth")
for j in 1:p
    println("  β[$j]        $(rpad(round(mean(G)[j], digits = 4), 10)) $(βtrue[j])")
end
nothing  # end cell with `nothing` so Literate captures the printed table

# %% [markdown]
# The same fit can be driven step by step when you need to change the fitting
# options: construct the approximation with `EPApprox(M)` and call `fit!` in
# place (qualified below, to be explicit that it is GaussianEP's `fit!`). Here
# we also ask for `trap_rule()`, the site-moment rule to prefer when a
# likelihood is non-smooth or has bounded support; for a logistic likelihood it
# changes nothing, which the identical `log_ml` below confirms.

# %%
G2 = EPApprox(M)
GaussianEP.fit!(G2; qr = trap_rule())
println("log_ml with trap_rule = $(round(log_ml(G2), digits = 4))")
nothing

# %% [markdown]
# ## 3. Regularisation path over the prior precision τ
#
# The prior precision `τ` is a modelling choice, not a nuisance: it is the
# knob that goes from a nearly unpenalised fit (small `τ`) to a strongly
# shrunk one (large `τ`). `glm_regpath` walks a log-spaced grid of `τ` values
# and returns the posterior mean of every coefficient along the way, together
# with the log marginal likelihood at each point — the curve you use to pick
# `τ` — and a model-averaged mean `μavg` with weights `∝ exp(logml)`.

# %%
path = glm_regpath(X, y, Logit(), 1e-3, 10.0; nsteps = 12, verbose = false)  # we print the table ourselves
println("     τ        log_ml")
for k in eachindex(path.τs)
    println("  $(rpad(round(path.τs[k], digits = 4), 9)) $(round(path.logml[k], digits = 3))")
end
nothing

# %% [markdown]
# ## 4. Empirical-Bayes autotuning of τ
#
# Rather than eyeballing the path, `glm_autotune` picks the `τ` that maximises
# the log marginal likelihood and refits there, returning an `AutoTuneResult`
# with fields `τ_opt`, `G` (the fit at the optimum) and `path` (the curve it
# searched). This is the one-line default for "I don't want to choose `τ`".

# %%
at = glm_autotune(X, y, Logit(), 1e-3, 10.0; nsteps = 12, verbose = false)
τ_opt, G_opt, path2 = at.τ_opt, at.G, at.path
println("τ_opt = $(round(τ_opt, digits = 4)),  log_ml(G_opt) = $(round(log_ml(G_opt), digits = 4))")
println("max |mean(G_opt) − mean(G)| = $(round(maximum(abs.(mean(G_opt) .- mean(G))), digits = 4))")
nothing

# %% [markdown]
# The optimum is worth reading as a statement about the data: a `τ` of order 1
# is a weak prior at `n = 300`, which is what the evidence favours here. The
# coefficients move by at most about 0.3 compared with the default
# `τ = 0.01` fit above, so the default was not shrinking much anyway — but on
# a smaller `n`, or with collinear columns, this is where the difference shows.

# %% [markdown]
# ## 5. Spike-and-slab variable selection
#
# To ask *which* coefficients are non-zero, put a spike-and-slab prior on them
# instead of a Gaussian: `GaussianEP.spike_slab_glm` adds one
# `SpikeSlabLik(w, τ2)` site per coefficient on top of the likelihood sites
# (mixture prior `w δ(β) + (1−w) N(β; 0, τ2)`: a point mass at 0 with
# probability `w`, a Gaussian slab otherwise). After `ep`, the posterior
# inclusion probabilities `GaussianEP.inclusion_probs(G)` give the posterior
# probability that each coefficient is in the model, and
# `GaussianEP.support(G)` returns those above 0.5 — the selected support.

# %%
Mss = GaussianEP.spike_slab_glm(X, y, Logit(), 0.5, 10.0)
Gss = ep(Mss)
pips = GaussianEP.inclusion_probs(Gss)
supp = GaussianEP.support(Gss)
println("PIPs:    $(round.(pips, digits = 3))")
println("support: $supp   (true support: $(findall(!iszero, βtrue)))")
println("log_ml(Gss) = $(round(log_ml(Gss), digits = 4))")
nothing

# %% [markdown]
# The selected support matches the truth, and the inclusion probabilities are
# decisive: near 1 for the five real coefficients, near 0 for the three nulls.
# A coefficient with a PIP around 0.5 is the interesting case — the data do not
# decide, and you should not report it as an effect.

# %% [markdown]
# ## 6. Plot: coefficient path along the regularisation path
#
# Posterior mean of each coefficient along the path (x-axis: log₁₀ τ), with
# the true non-zero values as dashed horizontal lines. This is the picture that
# tells you how much the prior is doing: a coefficient whose curve is flat
# across the whole range is informed by the data, one that collapses as `τ`
# grows is being shrunk towards 0.

# %%
using CairoMakie

fig = Figure(size = (760, 420))
ax = Axis(fig[1, 1];
    xlabel = "log₁₀ τ (prior precision)", ylabel = "coefficient",
    title = "EP regularisation path — logistic regression (log_ml = $(round(log_ml(G), digits = 1)))")
for j in 1:p
    lines!(ax, log10.(path.τs), path.μs[j, :]; label = "β[$j]")
end
for j in findall(!iszero, βtrue)
    hlines!(ax, βtrue[j]; color = :black, linestyle = :dash, linewidth = 1)
end
axislegend(ax; position = :rt)
fig
