using GaussianEP,LinearAlgebra,Statistics,SparseArrays
using Test

const testdir = dirname(@__FILE__)
tests = ["glm_gaussian","glm_dim1","asymptotics","general_gaussian","product","ising","ising2d","moments_extra","glm_equiv","parallel","gas","sparse_lm","spike_slab","fractional","regpath","analytic_moments","quadrature","hotpath","cholesky_state","sparse_state","refresh_mode","logdensity","qol","lgcp","takahashi","binomial","offset","logml_norm","spurious","robust_adaptive","robust_adaptive_rankd","hp_sweep","epgrid_robust","intrinsic","lgm","q0_init_guard","sparse_perf"]

@testset "GaussianEP" begin
    for t in tests
        tp = joinpath(testdir, "$(t).jl")
        include(tp)
    end
end
