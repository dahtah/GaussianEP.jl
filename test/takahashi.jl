# Takahashi–Erisman–Tinney selected inversion (src/takahashi.jl)
using Test, GaussianEP, SparseArrays, LinearAlgebra, Random, Statistics

function _tridiag_spd(p; rng)
    d = 2.0 .+ rand(rng, p)
    e = 0.5 .* rand(rng, p - 1)
    I_ = Vector{Int}(); J_ = Vector{Int}(); V_ = Float64[]
    for i in 1:p
        push!(I_, i); push!(J_, i); push!(V_, d[i])
        i < p && (push!(I_, i); push!(J_, i + 1); push!(V_, e[i]);
                  push!(I_, i + 1); push!(J_, i); push!(V_, e[i]))
    end
    return sparse(I_, J_, V_, p, p)
end

function _lap2d_spd(L)
    T = sparse(Tridiagonal(-ones(L - 1), 2 .* ones(L), -ones(L - 1)))
    Id = sparse(1.0I, L, L)
    return kron(Id, T) + kron(T, Id) + 0.1 * sparse(1.0I, L * L, L * L)
end

function _random_spd(p; rng)
    B = sprand(rng, p, p, 0.15)
    return sparse(B * B' + 2.0 * sparse(1.0I, p, p))
end

@testset "Takahashi selected inversion vs dense inverse" begin
    rng = MersenneTwister(42)
    for A in (_tridiag_spd(60; rng=rng), _lap2d_spd(8), _random_spd(40; rng=rng))
        A = Symmetric(sparse(A))
        F = ldlt(A)
        Z, perm = GaussianEP.takahashi_selected_inverse(F)
        Ainv = inv(Matrix(A))
        # every nonzero of Z matches the dense inverse at the permuted position
        I_, J_, V_ = findnz(Z)
        @test length(V_) > 0
        for k in eachindex(V_)
            @test V_[k] ≈ Ainv[perm[I_[k]], perm[J_[k]]] atol = 1e-8
        end
        # pattern of Z = pattern of L + L' + I
        L = sparse(F.LD)
        @test nnz(Z) == nnz(sparse(L + L' + I))
        # diagonal in original ordering
        d = GaussianEP.takahashi_diag(F)
        @test d ≈ diag(Ainv) atol = 1e-8
        @test all(>(0), d)
    end
end

@testset "Takahashi on SparseState: marginal_variances / selected_inverse / se" begin
    rng = MersenneTwister(7)
    # small 1D GMRF logistic model → sparse backend
    p = 60
    Q0 = _tridiag_spd(p; rng=rng)
    y = rand(rng, p) .< 0.5   # Bool labels for Logit
    M = gmrf_model(Q0, y, Logit())
    G = ep(M; backend=:sparse, qr=QuadRule(40), maxcycles=60, tol=1e-8, verbose=false)
    st = G.state
    @test st isa GaussianEP.SparseState
    mv = GaussianEP.marginal_variances(G)
    Σdense = Matrix(cov(st))               # dense inverse via the state accessor (public cov(G) throws on SparseState, small p)
    @test mv ≈ diag(Σdense) atol = 1e-8
    @test se(G) ≈ sqrt.(diag(Σdense)) atol = 1e-8
    @test var(G) ≈ diag(Σdense) atol = 1e-8
    Z = GaussianEP.selected_inverse(st)
    I_, J_, V_ = findnz(Z)
    for k in eachindex(V_)
        @test V_[k] ≈ Σdense[I_[k], J_[k]] atol = 1e-8
    end
    # _post_sd! (crit=:rel path) agrees with takahashi_diag
    buf = zeros(p)
    @test GaussianEP._post_sd!(buf, st)
    @test buf ≈ sqrt.(mv) atol = 1e-10
end
