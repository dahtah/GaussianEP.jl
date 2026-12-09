# # Sparse GMRF — a 1-D latent field with GaussianEP.jl
#
# Many models that GaussianEP.jl fits have a **sparse** prior precision `Q0`:
# Markov random fields, finite-difference Laplacians, SPDE discretisations. They
# are built and fitted exactly like any other model — the same `EPModel`, the
# same `ep` call — but the fit then scales roughly linearly in the dimension
# instead of cubically, which is what makes fields with thousands of nodes
# affordable. A single keyword (`backend`) lets you choose the solver, and the
# fit tells you which one ran, so you can compare them on a small problem
# before trusting the fast one on a big one.
#
# This notebook does that on a 1-D Gaussian Markov random field (GMRF) with
# Bernoulli-logistic observations — the sparse analogue of the GP
# classification notebook:
#
# 1. build the model with `gmrf_1d(y, Logit(); ρ)`;
# 2. check that the sparse and the dense solver give the same posterior;
# 3. read the posterior field off the fit (mean, credible band, plot);
# 4. scale to `p = 3000` nodes with `parallel=true` and time it.
#
# Run this file standalone with `julia --project=docs docs/notebooks/gmrf_sparse.jl`,
# or build the docs with `julia --project=docs docs/make.jl` — Literate then
# executes this file and renders it to `docs/src/notebooks/gmrf_sparse.md`.

# %% [markdown]
# ## 1. Setup

# %%
using GaussianEP, SparseArrays, LinearAlgebra, Random, Statistics
ENV["GKSwstype"] = "100"   # headless GR rendering for Plots.jl
using Plots
gr()

# %% [markdown]
# ## 2. Toy 1D latent field with binary observations
#
# A smooth latent field `x_true` (a random walk on `p = 200` grid points) is
# observed through a Bernoulli-logistic likelihood:
# `y_i ~ Bernoulli(σ(x_i))`. It is smooth, so each node's neighbours carry most
# of the information about it — which is what the sparse prior encodes.

# %%
rng = MersenneTwister(7)
p = 200
xtrue = 0.4 .* cumsum(randn(rng, p))           # smooth latent field
y = rand(rng, p) .< 1 ./ (1 .+ exp.(-xtrue))    # Bernoulli-logistic observations
println("p = $p grid points, $(sum(y)) positive observations")
nothing

# %% [markdown]
# ## 3. Build the GMRF model
#
# `gmrf_1d(y, Logit(); ρ=1.0)` returns an `EPModel` whose base measure is the
# Gaussian prior `N(0, Q0⁻¹)` with sparse tridiagonal `Q0 = ρL + I` (the
# finite-difference Laplacian plus a ridge), and whose sites are sparse unit
# rows `A_i = e_i'` with a `Logit()` likelihood — one observation per node.
# Because `Q0` is sparse, the fit will use the sparse solver.

# %%
M = gmrf_1d(y, Logit(); ρ=1.0)
println("Q0: $(typeof(M.Q0)), nnz = $(nnz(M.Q0)) (tridiagonal: $(3p-2))")
println("sites: $(length(M.sites)) rank-1 sites, A_i isa $(typeof(M.sites[1].A))")
println("model: $M")
nothing

# %% [markdown]
# ## 4. Check that the sparse solver agrees with the dense one
#
# On a small field both solvers are cheap, so this is the place to confirm they
# agree before trusting the fast one. `backend=:auto` (the default) picks the
# sparse solver for a sparse `Q0`; `backend=:sparse` and `backend=:dense` force
# the choice, and `G.state` reports which one actually ran.

# %%
Gauto = ep(M; maxcycles=100, tol=1e-8, verbose=false)                      # :auto → sparse
Gs    = ep(M; backend=:sparse, maxcycles=100, tol=1e-8, verbose=false)
Gd    = ep(M; backend=:dense,  maxcycles=100, tol=1e-8, verbose=false)
println("backend  state type                  log_ml        max|Δμ| vs dense   |Δlog_ml|")
println("  :auto  $(rpad(string(typeof(Gauto.state)), 28)) $(rpad(round(log_ml(Gauto), digits=6), 12))")
println("  :sparse $(rpad(string(typeof(Gs.state)), 28)) $(rpad(round(log_ml(Gs), digits=6), 12)) $(round(maximum(abs.(mean(Gs) .- mean(Gd))), sigdigits=3))            $(round(abs(log_ml(Gs) - log_ml(Gd)), sigdigits=3))")
println("  :dense $(rpad(string(typeof(Gd.state)), 28)) $(rpad(round(log_ml(Gd), digits=6), 12)) (reference)")
println("cor(posterior mean, true field) = $(round(cor(mean(Gs), xtrue), digits=4))")
nothing

# %% [markdown]
# The two solvers give the same posterior (means and `log_ml` agree to machine
# precision), so `backend=:auto` can be trusted — and the posterior mean
# correlates strongly with the true field. The correlation is well below 1
# because the observations are binary: each one only weakly constrains its
# node.

# %% [markdown]
# ## 5. Plot: posterior latent field vs. the true field
#
# EP posterior mean `mean(G)` with a ±2 sd credible band (`se(G)`), against
# the true latent field (dashed) and the binary observations (at ±1).

# %%
μ, s = mean(Gs), se(Gs)
plt = plot(1:p, μ;
    ribbon = 2 .* s, fillalpha = 0.25, color = :steelblue,
    label = "EP posterior mean ± 2sd", xlabel = "grid point i", ylabel = "latent x",
    title = "1D GMRF logistic via EP (sparse backend) — log_ml = $(round(log_ml(Gs), digits=2))",
    legend = :topleft, size = (760, 420))
plot!(plt, 1:p, xtrue; color = :black, linestyle = :dash, linewidth = 2, label = "true field")
scatter!(plt, 1:p, 2 .* y .- 1; color = :firebrick, markersize = 2, alpha = 0.4, label = "observations y (±1)")
plt

# %% [markdown]
# ## 6. Scaling up: `p = 3000` with `parallel=true`
#
# The dense solver costs `O(p³)` time and `O(p²)` memory, so it is out of reach
# at this size; the sparse one stays near-linear in `p`. Its remaining
# bottleneck is that sites are visited one at a time — each visit needs its own
# factorisation of `Q`. `parallel=true` updates all sites at once instead, with
# `damp = 0.5` to keep the iterations stable; that is the scalable path,
# and it is what you should reach for on large fields. Here `p = 3000`:

# %%
rng = MersenneTwister(1)
pbig = 3000
xbig = 0.4 .* cumsum(randn(rng, pbig))
ybig = rand(rng, pbig) .< 1 ./ (1 .+ exp.(-xbig))
Mbig = gmrf_1d(ybig, Logit(); ρ=1.0)
println("p = $pbig, nnz(Q0) = $(nnz(Mbig.Q0))")

tpar = @timed ep(Mbig; backend=:sparse, parallel=true, damp=0.5, maxcycles=100, tol=1e-8)  # one factorisation per sweep
Gpar = tpar.value
println("parallel=true  (one factorisation per sweep): $(round(tpar.time, digits=2)) s, log_ml = $(round(log_ml(Gpar), digits=4)), final δ = $(round(Gpar.lastδ, sigdigits=2)), state = $(typeof(Gpar.state))")

tseq = @timed ep(Mbig; backend=:sparse, parallel=false, maxcycles=2, tol=1e-8)
println("sequential (one factorisation per site, 2 cycles only): $(round(tseq.time, digits=2)) s, log_ml = $(round(log_ml(tseq.value), digits=4))")
println("cor(posterior mean, true field) = $(round(cor(mean(Gpar), xbig), digits=4))")
nothing
