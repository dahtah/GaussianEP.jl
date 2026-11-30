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
include("regpath.jl")
include("spikeslab.jl")
include("interface.jl")

export QuadRule, GLMSites, Logit, PoisLik, PoisLikA, ep_glm,log_ml,se,logdensity,
       takahashi_selected_inverse, takahashi_diag, selected_inverse, marginal_variances,
       Site, EPModel, EPApprox, ep, fit!, tilted_moments, cavity_quadratic_moments,
       IsingLik, GaussLik, RepulseLik, ConfineLik, LaplaceLik, SpikeSlabLik,
       ProbitLik, HardSphere, BinomialLik,
       set_σ!, set_a!, set_w!, set_τ2!, set_k!, set_n!, set_offset!,
       glm_model, ising_model, gas_model, sparse_lm, spike_slab_lm,
       gmrf_model, gmrf_1d, lgcp_model, lgcp_model_spde, matern_precision_2d,
       glm_regpath, glm_autotune, ep_grid, warm_start, converged, log_ml_ub,
       rebuild!, set_Q0!, set_r0!, set_tau!,
       trap_rule, adaptive_trap_moments_1d, moment_disagreement,
       spike_slab_glm, inclusion_probs, support, slab_weight, spike_slab_autotune,
       spike_slab_glm_autotune
end
