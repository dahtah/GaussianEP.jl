module GaussianEP
using FastGaussQuadrature,LinearAlgebra,Statistics,Distributions
using LogExpFunctions,SpecialFunctions
using SparseArrays,ForwardDiff
using QuadGK: quadgk
using StaticArrays: SVector


include("quadrule.jl")
include("likelihoods.jl")
include("sites.jl")
include("gaussian_posterior.jl")
include("model.jl")
include("moments.jl")
include("state.jl")
include("takahashi.jl")
include("ep.jl")
include("loo.jl")
include("regpath.jl")
include("spikeslab.jl")
include("intrinsic.jl")
include("lgm.jl")
include("interface.jl")
include("derivs.jl")
include("hpmodel.jl")

# User-facing API only (see PROPOSAL.md). Internal helpers are NOT exported but
# remain reachable qualified, e.g. GaussianEP.set_Q0!, GaussianEP.rebuild!,
# GaussianEP.set_tau!, GaussianEP.set_r0!, GaussianEP.takahashi_diag,
# GaussianEP.marginal_variances, GaussianEP.selected_inverse,
# GaussianEP.cavity_quadratic_moments, GaussianEP.adaptive_trap_moments_1d,
# GaussianEP.moment_disagreement.
# The basic finite-difference/SPDE GMRF builders gmrf_model, lgcp_model,
# lgcp_model_spde and matern_precision_2d are likewise NOT exported: they are
# minimal toys kept as internals for testing (reachable qualified, e.g.
# GaussianEP.gmrf_model(Q0, y, lik)); for external use see dedicated GMRF/SPDE
# packages (see docs/src/api.md). gmrf_1d stays exported as the minimal 1D
# example used in the docs notebooks.
export QuadRule, trap_rule,
       ep, fit!, EPModel, EPApprox, Site, log_ml, log_ml_ub, logdensity, converged, se, safe_se, tilted_moments, min_ess,
       loo_logp, loo_elpd, loo_pred, loo_loss, LogLoss, ZeroOneLoss,
       GLik, Logit, PoisLik, PoisLikA, ProbitLik, GaussLik, IsingLik, HardSphere,
       RepulseLik, ConfineLik, LaplaceLik, QuantileLik, SpikeSlabLik, BinomialLik,
       set_lik_hyperpar!, lik_hyperpar_names,
       glm_model, ising_model, gas_model, sparse_lm, spike_slab_lm,
       gmrf_1d,
       glm_regpath, glm_autotune, ep_grid, warm_start,
       logml_grad, logml_grad_tau, logml_grad_site,
       EPGridResult, RegPath, AutoTuneResult,
       HPModel, @epmodel, set_hp!, hyperparameters, autotune_logml,
       GLMSites, ep_glm,
       spike_slab_glm, spike_slab_autotune, spike_slab_glm_autotune,
       inclusion_probs, support, slab_weight,
       TightConstraintLik, add_constraint!, check_constraints, NonEdgeLik,
       sparse_null_basis, reparameterize, map_moments, map_var,
       constrained_cov, pseudo_logdet
end
