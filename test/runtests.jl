using GaussianEP,LinearAlgebra,Statistics,SparseArrays
using Test
# Unexported basic SPDE/GMRF builders are internals for testing only; import
# them explicitly here so the test files can use them unqualified.
using GaussianEP: gmrf_model, lgcp_model, lgcp_model_spde, matern_precision_2d

const testdir = dirname(@__FILE__)
tests = ["glm_gaussian","glm_dim1","asymptotics","general_gaussian","product","ising","ising2d","moments_extra","glm_equiv","parallel","gas","sparse_lm","spike_slab","fractional","regpath","analytic_moments","quadrature","hotpath","cholesky_state","sparse_state","refresh_mode","logdensity","qol","lgcp","takahashi","binomial","offset","logml_norm","spurious","robust_adaptive","robust_adaptive_rankd","hp_sweep","epgrid_robust","intrinsic","lgm","q0_init_guard","stability_guard","per_rank_qr","sparse_perf","init_heuristics","progress","spikeslab_spurious","loo","laplace_moments","quantile_lik","logml_derivs","site_moment_derivs","hpmodel","autotune","quad_diagnostics"]

@testset "GaussianEP" begin
    for t in tests
        tp = joinpath(testdir, "$(t).jl")
        include(tp)
    end
end
