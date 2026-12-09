# # Quantile regression with GaussianEP.jl
#
# Quantile regression targets the conditional `α`-quantile `q_α(y | x)` of a
# response instead of its mean: `q_α(y | x)` is the level below which a
# fraction `α` of the `y` at that `x` falls. Tracing it for a few `α` gives the
# whole conditional distribution — median regression, prediction bands,
# heteroscedasticity — rather than one summary.
#
# The model is the standard Bayesian one (Koenker & Bassett; Yu & Moyeed 2001):
# model `q_α(y | x) = f(x)`, with `f` linear or a Gaussian process, and use the
# asymmetric Laplace (AL) likelihood `QuantileLik(α, σ)` for the observations.
# Its `α`-quantile *is* its location, whatever `σ`, so a site placed on
# `η = f(x)` targets the `α`-quantile of `y` — that is the whole trick. `α` is
# your target and stays fixed; `σ`, the prior scale and (for a GP) the kernel
# hyperparameters are the quantities to tune.
#
# Three worked examples, from the simplest to the most useful:
#
# 1. **linear** quantile regression on data whose true quantile lines are known,
#    for several `α` — how to fit and how to read the coefficients;
# 2. **tuning the hyperparameters** `(τ, σ)` by maximising the marginal
#    likelihood (`@epmodel` + `autotune_logml`) instead of guessing them;
# 3. **1-D GP quantile regression**, where `(ℓ, σf, σ)` are tuned the same way
#    and the quantile curve is read off the fit.
#
# Run this file standalone with `julia --project=docs docs/notebooks/quantile_regression.jl`,
# or build the docs with `julia --project=docs docs/make.jl` — Literate then
# executes this file and renders it to `docs/src/notebooks/quantile_regression.md`.

# %% [markdown]
# ## 1. Setup
#
# `quietly` wraps the autotuner calls below: tuning refits the model many times
# and each inner fit logs a line, which would drown the output. It only hides
# `Info` records — warnings (e.g. a fit that did not converge) still surface.

# %%
using GaussianEP, LinearAlgebra, Random, Statistics, Printf, Logging
quietly(f::Function) = (Logging.disable_logging(Logging.Warn);
                        try f() finally Logging.disable_logging(Logging.BelowMinLevel) end)
nothing

# %% [markdown]
# ## 2. The likelihood: `QuantileLik(α, σ)`
#
# Write `η` for the linear predictor at one observation (`η = x'β` for a
# coefficient vector, or one latent GP value). Quantile regression assumes
#
# ```math
# q_\alpha(y \mid \eta) = \eta ,
# ```
#
# and the asymmetric Laplace density is a proper density in `y` with exactly
# that `α`-quantile:
#
# ```math
# p(y \mid \eta) = \frac{\alpha(1-\alpha)}{\sigma}
#   \exp\Bigl(-\frac{\rho_\alpha(y-\eta)}{\sigma}\Bigr), \qquad
# \rho_\alpha(u) = u\,\bigl(\alpha - \mathbf{1}\{u < 0\}\bigr),
# ```
#
# where `ρ_α` is the **check loss** (`αu` for `u ≥ 0`, `(α-1)u` for `u < 0`).
# The left half carries mass
# `∫_{-∞}^{η} p(y|η) dy = α(1-α)/σ · σ/(1-α) = α` — the `α`-quantile is `η`
# **for every `σ`** — and the right half the remaining `1-α`, so the density
# integrates to one and peaks at `η`. `σ` sets only the spread. (The kink at
# `η = y` is also why the fits are cheap: the integrals EP needs have closed
# forms, so there is no accuracy knob to set.)
#
# Worth checking once, since everything below rests on it:

# %%
checkloss(α, u) = u * (α - (u < 0))              # ρ_α(u) = αu for u ≥ 0, (α-1)u otherwise
al_dens(α, σ, η, y) = (α * (1 - α) / σ) * exp(-checkloss(α, y - η) / σ)
println("the α-quantile of the AL density is η, for any σ  (grid truncated at η - 400σ)")
for (α, σ) in ((0.1, 1.0), (0.25, 0.7), (0.5, 2.0), (0.9, 0.3))
    η = 0.3
    ys = range(η - 400σ, η, length = 400_001)
    mid = @. (ys[1:(end - 1)] + ys[2:end]) / 2
    mass = sum(al_dens.(α, σ, η, mid) .* diff(ys))
    @printf("    α = %.2f  σ = %.2f   P(y ≤ η) = %.10f\n", α, σ, mass)
end

# %% [markdown]
# `P(y ≤ η) = α` to 8 digits in every case, so a `QuantileLik(α, σ)` site is a
# quantile-regression site and `σ` never moves the target.

# %% [markdown]
# ## 3. Linear quantile regression with a known truth
#
# The model is `q_α(y | x) = b + a·x`, a rank-2 design: one `QuantileLik(α, σ)`
# site per observation on the row `(1, xᵢ)`, a Gaussian prior `N(0, τ⁻¹)` on
# the slope and a flat prior on the intercept. Builders like this are all you
# need to write yourself — from here on it is `ep` and `mean`/`se` as usual:
#
# ```julia
# sites = [Site(reshape([1.0, x[i]], 1, 2), y[i], QuantileLik(α, σ)) for i in 1:n]
# M = EPModel(Q0, sites)
# G = ep(M)
# mean(G), safe_se(G)      # posterior mean and sd of (b, a)
# ```
#
# To know whether the fit is right we need noise whose `α`-quantile is known in
# closed form: take `ε = log U` with `U ~ Uniform(0,1)`, whose CDF is
# `P(ε ≤ t) = eᵗ` (`t ≤ 0`), so `q_α(ε) = log α` **exactly**. With
# heteroscedastic noise
#
# ```math
# y = 1 + 0.5\,x + (1 + 0.3\,x)\,\varepsilon ,
# ```
#
# quantiles are equivariant under monotone linear maps, hence
#
# ```math
# q_\alpha(y \mid x) = (1 + \log\alpha) + (0.5 + 0.3\log\alpha)\,x ,
# ```
#
# i.e. the truth is linear and different for every `α` — exactly the quantity
# the sites model. The builder:

# %%
"""
    quantile_lm(X, y, α; σ=1.0, τ=1e-3, τ0=1e-8) -> EPModel

Linear quantile regression `q_α(y|x) = b + a'x`: one `QuantileLik(α, σ)` site
per observation on the augmented design `[1; X]` (intercept first, `X` is
`p × n` as in `glm_model`), Gaussian prior `N(0, τ⁻¹)` on the slopes and a
deliberately flat `N(0, τ0⁻¹)` on the intercept.
"""
function quantile_lm(X, y, α; σ=1.0, τ=1e-3, τ0=1e-8)
    p, n = size(X)
    Xf = vcat(ones(1, n), Matrix(X))                     # intercept first
    Q0 = Matrix(Diagonal(vcat(τ0, fill(τ, p))))
    sites = [Site(reshape(Xf[:, i], 1, p + 1), y[i], QuantileLik(α, σ)) for i in 1:n]
    return EPModel(Q0, sites)
end
nothing

# %% [markdown]
# `n = 300` observations, and one EP fit per quantile level (`σ = 1` and
# `τ = 1e-2` fixed here; the next section tunes them):

# %%
Random.seed!(7)                                  # fixed seed: reproducible demo
n = 300
x = rand(n) .* 4
ε = log.(rand(n))                                # ε = log U  ⇒  q_α(ε) = log α
y = 1.0 .+ 0.5 .* x .+ (1 .+ 0.3 .* x) .* ε
X = reshape(x, 1, n)                             # 1 × n design, as glm_model wants
truth_qr(α) = [1 + log(α), 0.5 + 0.3 * log(α)]   # truth: intercept, slope
fits = NamedTuple[]                              # kept for the plot in section 6
println("n = $n observations, x ∈ [0, 4], heteroscedastic noise ε = log U")
println("\n α    EP estimate (posterior mean ± se)         truth             |Δ|/se")
for α in (0.1, 0.25, 0.5, 0.75, 0.9)
    G = ep(quantile_lm(X, y, α; σ=1.0, τ=1e-2); maxcycles=300, tol=1e-10, verbose=false)
    b, s = mean(G), safe_se(G)
    t = truth_qr(α)
    push!(fits, (α = α, b = b, se = s, truth = t))
    @printf("%.2f  [%7.3f ± %.3f, %7.3f ± %.3f]  [%7.3f, %7.3f]  [%.1f, %.1f]  %s\n",
            α, b[1], s[1], b[2], s[2], t[1], t[2],
            abs(b[1] - t[1]) / s[1], abs(b[2] - t[2]) / s[2], G.status)
end

# %% [markdown]
# All five quantile levels are recovered to within about two posterior
# standard errors of the truth, and the intercept/slope pair moves with `α`
# exactly as `(1 + log α, 0.5 + 0.3 log α)` predicts: the fitted lines fan out
# (the noise scale `1 + 0.3x` widens) and tilt (the `0.3x` interaction).
#
# Two things to keep in mind when reading those `± se`: the reported value is
# the posterior mean under the AL *working* model, not the check-loss
# minimiser (the two differ at extreme `α`), and the `se` is the conditional
# standard deviation of that working model, which understates frequentist
# variability when the AL is misspecified. Both are in the caveats at the end.

# %% [markdown]
# ## 4. Tuning the hyperparameters by marginal likelihood
#
# `τ` (the prior precision) and `σ` (the AL scale) are not known a priori.
# Rather than cross-validating them by hand, let the evidence choose: the log
# marginal likelihood `log_ml` already integrates over the coefficients, so
# maximising it over `(τ, σ)` is an empirical-Bayes choice — cheap, and usually
# a better default than fixing them.
#
# Declare the parameters once, with a starting value and bounds, in an
# `@epmodel`; the model is then rebuilt at whatever values the tuner tries:
#
# ```julia
# Mh = @epmodel (τ: 1e-3 > 0) (σ: 1.0 > 0) begin
#     EPModel(Diagonal(vcat(1e-8, fill(τ, 1))),
#             [Site(reshape(Xf[:, i], 1, 2), y[i], QuantileLik(αt, σ)) for i in 1:n])
# end
# r  = autotune_logml(Mh; maxit=50)
# ```
#
# Three habits that matter here:
#
# * `(name: value > 0)` gives the starting value and the bounds (also
#   `(name >= 0)`, `(0 <= w <= 1)`, …).
# * **Write the site constructors inline** in the `@epmodel` body, as above:
#   that is how the declared values reach the sites. A name that appears in the
#   `Q0` expression (`τ` here) adjusts the base measure, and a name that is a
#   site hyperparameter (`:σ` of `QuantileLik`) adjusts the sites.
# * Only the slope precision is declared below; the intercept keeps its flat
#   prior, which must stay proper — see the caveats.
#
# `autotune_logml` returns `θ` (the tuned values, in declaration order), `G`
# (the fit at the optimum), `logml`, `niter` and `history` (the `log_ml` trace,
# a quick convergence check). `α` is not in the list: it is the target, not a
# hyperparameter.

# %%
αt = 0.75                                        # the target quantile: FIXED, never tuned
Xf = vcat(ones(1, n), reshape(x, 1, n))
Mh = @epmodel (τ: 1e-3 > 0) (σ: 1.0 > 0) begin
    EPModel(Diagonal(vcat(1e-8, fill(τ, 1))),
            [Site(reshape(Xf[:, i], 1, 2), y[i], QuantileLik(αt, σ)) for i in 1:n])
end
r = quietly() do
    autotune_logml(Mh; maxit=50, tol=1e-10, maxcycles=300)
end
τo, σo = r.θ
@printf("autotune: %d iterations,  log_ml %.2f → %.2f\n", r.niter, r.history[1], r.logml)
@printf("optimum : τ* = %.4g,  σ* = %.3f,  log_ml = %.3f\n", τo, σo, r.logml)
println("history : ", round.(r.history, digits = 3))

# %% [markdown]
# The evidence moved `log_ml` from −632 to the best value found, in a handful of
# iterations, and the trace stops changing: the fit has settled.
#
# It is worth convincing yourself that this is a maximum and not just where the
# search stopped — `log_ml` should be lower on both sides of the optimum in each
# coordinate. That is what the next cell does, by refitting at `τ* ± 25%` and
# `σ* ± 10%` (small steps show nothing in the flat `τ` direction):

# %%
Go = r.G
mkmod(τv, σv) = EPModel(Diagonal(vcat(1e-8, fill(τv, 1))),
                        [Site(reshape(Xf[:, i], 1, 2), y[i], QuantileLik(αt, σv)) for i in 1:n])
function lml(τv, σv)                             # log_ml at other hyperparameters
    Gv = warm_start(mkmod(τv, σv), Go)
    fit!(Gv; maxcycles=300, tol=1e-10, verbose=false)
    return log_ml(Gv)
end
Δτ = 0.25τo                                      # 25%/10% steps: enough to move the evidence
Δσ = 0.10σo
for (label, τv, σv) in (("τ* − Δτ", τo - Δτ, σo), ("τ*", τo, σo), ("τ* + Δτ", τo + Δτ, σo))
    @printf("  log_ml(%-7s, σ*) = %.4f\n", label, lml(τv, σv))
end
for (label, τv, σv) in (("σ* − Δσ", τo, σo - Δσ), ("σ*", τo, σo), ("σ* + Δσ", τo, σo + Δσ))
    @printf("  log_ml(τ*, %-7s) = %.4f\n", label, lml(τv, σv))
end

# %% [markdown]
# The optimum sits in the middle of both triples, so `(τ*, σ*)` really is a
# maximum of the evidence. The two directions could hardly be more different:
# `±25%` in `τ` costs less than a tenth of a nat, while `±10%` in `σ` costs about
# a full nat. `σ` is sharply identified, `τ` hardly at all — which is typical of
# quantile regression and is exactly why tuning them by the evidence beats
# guessing a grid.
#
# The fitted AL scale `σ* ≈ 0.37` is *not* a residual standard deviation: for
# `α = 0.75` an AL has sd `σ·√(1-2α+2α²)/(α(1-α)) ≈ 4.2σ`, i.e. `≈ 1.6` here —
# the order of the data's residual spread. `τ*` is the slope precision of the
# prior, `N(0, 1/τ*) = N(0, 0.17)`: a weak regularisation at `n = 300`. Both were
# chosen by the marginal likelihood, at a fixed `α = 0.75`.

# %% [markdown]
# ## 5. GP quantile regression (1-D)
#
# For a quantile curve that is not a straight line, put a Gaussian process on it:
# `f ~ GP(0, k)` with a squared-exponential kernel (`ℓ` length-scale, `σf`
# marginal sd) and `q_α(y | x) = f(x)`. The latent vector is the `n` function
# values at the observations, so the **prior precision is the inverse kernel**,
# `Q0 = K(ℓ, σf)⁻¹`, and each site is still one `QuantileLik(α, σ)` on one
# latent value. Builders first:

# %%
"""Squared-exponential kernel matrix (with a relative jitter on the diagonal)."""
function se_kernel(xa, xb, ℓ, σf; jit=1e-6)
    K = σf^2 .* exp.(-abs2.(xa .- xb') ./ (2ℓ^2))
    K[diagind(K)] .+= jit .* σf^2
    return K
end

"""
    gp_quantile_1d(xs, y, α; ℓ=1.0, σf=1.0, σ=1.0, jit=1e-6) -> EPModel

1-D GP quantile regression: the latent vector is the `n` function values, so
`Q0 = K⁻¹` and the sites are rank-1 unit rows `A_i = e_i'`.
"""
function gp_quantile_1d(xs, y, α; ℓ=1.0, σf=1.0, σ=1.0, jit=1e-6)
    n = length(xs)
    Q0 = Matrix(inv(Symmetric(se_kernel(xs, xs, ℓ, σf; jit))))
    sites = [Site(Matrix{Float64}(I, n, n)[i:i, :], y[i], QuantileLik(α, σ)) for i in 1:n]
    return EPModel(Q0, sites)
end

"""
    gp_predict(G, xs, xstar, ℓ, σf; jit=1e-6) -> (m, sd)

Quantile curve (mean and sd of `f(x*)`) from an EP fit of `gp_quantile_1d`,
through the GP conditional moments.
"""
function gp_predict(G, xs, xstar, ℓ, σf; jit=1e-6)
    K = se_kernel(xs, xs, ℓ, σf; jit)
    Qi = Matrix(inv(Symmetric(K)))
    Ks = σf^2 .* exp.(-abs2.(xstar .- xs') ./ (2ℓ^2))
    Kss = σf^2 .* exp.(-abs2.(xstar .- xstar') ./ (2ℓ^2))
    Kss[diagind(Kss)] .+= jit .* σf^2
    μ, Σ = mean(G), cov(G)
    m = Ks * (Qi * μ)
    S = Kss .- Ks * (Qi - Qi * Σ * Qi) * Ks'
    return m, sqrt.(max.(diag(S), 0.0))
end

"Empirical `α`-quantiles of `y` in bins of `x` (an assumption-free reference)."
function binned_quantiles(x, y, xgrid, α; width=0.5)
    [begin
        m = abs.(x .- xt) .<= width / 2
        sum(m) >= 5 ? quantile(y[m], α) : NaN
    end for xt in xgrid]
end
nothing

# %% [markdown]
# Predicting at a new input `x*` is the usual GP conditioning step, given the EP
# posterior `N(μ, Σ)` over the training latents:
#
# ```math
# E[f_*] = K_{*,:}\,K^{-1}\mu, \qquad
# V[f_*] = k_{**} - K_{*,:}\,\bigl(K^{-1} - K^{-1}\Sigma K^{-1}\bigr)\,K_{:,*},
# ```
#
# so `gp_predict` returns the fitted `α`-quantile curve and its uncertainty.
#
# `n = 200` observations, `α = 0.25`, and `(ℓ, σf, σ)` declared and tuned
# exactly as in the previous section (with a cold fit at the default
# hyperparameters first, for reference):

# %%
Random.seed!(11)
ng = 200
xs = sort(rand(ng) .* 4)
fq(x) = sin.(x) .+ 0.4 .* x                      # shape of the quantile function
αg = 0.25                                        # target quantile: FIXED
yg = fq(xs) .+ (0.3 .+ 0.15 .* xs) .* log.(rand(ng))
truth_q(x) = fq(x) .+ (0.3 .+ 0.15 .* x) .* log(αg)   # exact q_α of the noise model
G0 = ep(gp_quantile_1d(xs, yg, αg); maxcycles=300, verbose=false)
@printf("first fit, untuned (ℓ = σf = σ = 1): log_ml = %.2f\n", log_ml(G0))
Mgp = @epmodel (ℓ: 1.0 > 0) (σf: 1.0 > 0) (σ: 1.0 > 0) begin
    EPModel(Matrix(inv(Symmetric(se_kernel(xs, xs, ℓ, σf)))),
            [Site(Matrix{Float64}(I, ng, ng)[i:i, :], yg[i], QuantileLik(αg, σ)) for i in 1:ng])
end
rg = quietly() do
    autotune_logml(Mgp; maxit=50, tol=1e-8, maxcycles=300)
end
ℓo, σfo, σo = rg.θ
@printf("autotune: %d iterations, log_ml %.2f → %.2f\n", rg.niter, rg.history[1], rg.logml)
@printf("optimum : ℓ* = %.3f,  σf* = %.3f,  σ* = %.3f\n", ℓo, σfo, σo)

# %% [markdown]
# The quantile curve and its `± sd` band at a grid of inputs, against the exact
# truth and against binned empirical quantiles of the data (no model involved —
# the honest reference):

# %%
xstar = collect(0.0:0.5:4.0)
m, sd = gp_predict(rg.G, xs, xstar, ℓo, σfo)
tr = truth_q.(xstar)
emp = binned_quantiles(xs, yg, xstar, αg)
println("  x*    GP q_α(x*)      ± sd     truth    binned empirical")
for j in eachindex(xstar)
    @printf("  %.1f   %8.3f   %8.3f   %7.3f   %s\n", xstar[j], m[j], sd[j], tr[j],
            isnan(emp[j]) ? "     —" : @sprintf("%8.3f", emp[j]))
end
@printf("\nrmse of the quantile curve vs truth: %.3f\n", sqrt(mean(abs2, m .- tr)))

# %% [markdown]
# The tuned curve tracks the true conditional `α`-quantile — including the
# heteroscedastic widening at large `x`, where the noise scale grows — and the
# binned empirical quantiles follow it too. The `± sd` band is the posterior sd
# of `f(x*)` under the AL working model: it is the uncertainty about the
# *quantile curve*, not the spread of the data, so it is much narrower than the
# data and, if anything, optimistic.

# %% [markdown]
# ## 6. Plots
#
# Left: the linear data with the fitted quantile lines for five levels (solid)
# and the known truth (dashed). Right: the GP quantile curve with a ±2 sd band,
# the data, the truth and the binned empirical quantiles. Both `y` windows are
# clipped — the tails of these responses are long — so the curves and the band
# stay readable.

# %%
using CairoMakie
fig = Figure(size = (1080, 440))
axa = Axis(fig[1, 1]; xlabel = "x", ylabel = "y", title = "Linear quantile regression (n = $n) — solid fit, dashed truth")
scatter!(axa, x, y; color = (:gray40, 0.35), markersize = 5)
xg2 = [0.0, 4.0]
for (k, fit) in enumerate(fits)
    col = cgrad(:viridis)[k / 6]
    lines!(axa, xg2, fit.b[1] .+ fit.b[2] .* xg2; color = col, linewidth = 2.5, label = "α = $(fit.α)")
    lines!(axa, xg2, fit.truth[1] .+ fit.truth[2] .* xg2; color = col, linewidth = 1.2, linestyle = :dash)
end
ylims!(axa, -5.0, 3.2)
axislegend(axa; position = :lt, framealpha = 0.9)
axb = Axis(fig[1, 2]; xlabel = "x", ylabel = "y", title = "GP quantile regression, α = $αg (n = $ng)")
band!(axb, xstar, m .- 2 .* sd, m .+ 2 .* sd; color = (:steelblue, 0.25), label = "f(x*) ± 2 sd")
scatter!(axb, xs, yg; color = (:gray40, 0.35), markersize = 5)
lines!(axb, xstar, m; color = :steelblue, linewidth = 2.5, label = "GP q_α(x*)")
lines!(axb, xstar, tr; color = :black, linewidth = 1.2, linestyle = :dash, label = "truth q_α")
ok = .!isnan.(emp)
scatter!(axb, xstar[ok], emp[ok]; color = :firebrick, marker = :utriangle, markersize = 10,
         label = "binned empirical quantiles")
ylims!(axb, -1.6, 2.1)
axislegend(axb; position = :rb, framealpha = 0.9)
save(joinpath(@__DIR__, "quantile_regression.png"), fig)
println("figure saved to $(joinpath(@__DIR__, "quantile_regression.png"))")
fig

# %% [markdown]
# ## 7. Caveats
#
# These are inherent to Bayesian quantile regression with an AL likelihood, and
# they change how you should report the numbers above:
#
# * **The EP posterior mean is not the check-loss minimiser.** The AL is a
#   working likelihood and its posterior is skewed. The reported mean is the
#   Bayes-QR estimate of Yu & Moyeed; the *mode* is the penalised check-loss
#   solution that `quantreg`-style software returns. They differ by more than
#   sampling noise at extreme `α` (at `α = 0.1`, `n = 300`, mean and mode of
#   `(b, a)` differ in the second digit). EP gives the mean, plus covariances,
#   `log_ml` and LOO — not the mode.
# * **The model standard errors understate frequentist variability** when the
#   noise is not AL: the `se` is conditional on the working model being true.
#   Treat it as a lower bound, and check coverage by simulation.
# * **`α` is the target, never tuned.** Only `σ`, the prior scale(s) and the
#   kernel hyperparameters are marginalised; `α ∈ (0,1)` defines the estimand.
# * **The intercept needs a flat *but proper* prior** (`τ0 = 1e-8` here): with
#   an improper prior the log marginal likelihood is infinite and the tuner has
#   nothing to maximise. `τ0 = 1e-8` is flat enough to act as "no prior" while
#   keeping `log_ml` finite.
# * **`σ` is sharply identified, `τ` less so.** The `log_ml` surface can be
#   steep in `σ`, so values picked from a coarse grid can look flat or misplaced;
#   `autotune_logml` avoids that, and the check in section 4 is how you confirm
#   the optimum.
