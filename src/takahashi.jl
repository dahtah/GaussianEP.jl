# Takahashi–Erisman–Tinney selected inversion: compute entries of Q⁻¹ on the
# sparsity pattern of the sparse Cholesky factor, without p solves or a dense
# inverse. This is what the sparse backend needs for the marginal variances
# diag(Σ) (crit=:rel, se(G)) and for selected posterior covariances.
#
# Given the CHOLMOD LDL' factor of A: B = A[perm, perm] = L D L' with
# perm = get_perm(F), L unit lower triangular, D = diag(d). The inverse
# subset Z (pattern of L + L' + I) satisfies B⁻¹[i,j] = Z[i,j] and is computed
# column by column, bottom-up, via the Takahashi recursion
#     Z[i,j] = δ_ij / d_i − Σ_{k>i} L[k,i] · Z[k,j]        (i ≤ j, in pattern)
# which is closed on pattern(L) (Cholesky patterns are transitively closed:
# L[k,i] ≠ 0 and L[i,j] ≠ 0 with k > i > j imply L[k,j] ≠ 0). Cost
# O(Σ_i nnz(col_i L)²) — typically far below p triangular solves.
#
# Original-order entries: A⁻¹[perm[i], perm[j]] = Z[i,j].
#
# References: Takahashi, Fagan & Chin (1973), 8th PICA; Erisman & Tinney,
# CACM 18(3):177–179 (1975). Existing Julia implementations: the packages
# SparseInverseSubset.jl and SelectedInversion.jl (not deps of this package;
# this is a ~50-line stdlib-only implementation wired to our cached factor).

using SparseArrays, LinearAlgebra

"""
    takahashi_selected_inverse(F::SparseArrays.CHOLMOD.Factor) -> (Z, perm)

Selected inversion (Takahashi–Erisman–Tinney) of the matrix factorized in `F`.
Returns the sparse matrix `Z` with the pattern of `L + L' + I` and `perm =
get_perm(F)`, such that `Z[i,j] == (A⁻¹)[perm[i], perm[j]]` for every nonzero
of `Z`, where `A[perm, perm] = L D L'` is the CHOLMOD LDL' factorization.
"""
function takahashi_selected_inverse(F::SparseArrays.CHOLMOD.Factor)
    LD = copy(sparse(F.LD))
    L, d = SparseArrays.CHOLMOD.getLd!(LD)   # in-place: L unit lower (permuted), d = diag
    n = size(L, 1)
    Z = sparse(L + L' + I)                   # pattern of the inverse subset
    w = zeros(eltype(L), n)                  # dense workspace: w[r] = Z[r, j] for current column j
    @inbounds for j in n:-1:1
        zr = nzrange(Z, j)
        # load the already-computed upper part of column j (mirrored from earlier columns)
        for k in zr
            r = Z.rowval[k]
            r > j && (w[r] = Z.nzval[k])
        end
        # compute Z[i,j] for i <= j, bottom-up
        for k in reverse(zr)
            i = Z.rowval[k]
            i > j && continue
            acc = i == j ? inv(d[i]) : zero(eltype(L))
            for k2 in nzrange(L, i)          # column i of L, rows r > i: L[r,i]
                r = L.rowval[k2]
                r > i || continue
                acc -= L.nzval[k2] * w[r]
            end
            w[i] = acc
            Z.nzval[k] = acc
        end
        # mirror into the upper triangle: Z[j,i] = Z[i,j] for i < j
        for k in zr
            i = Z.rowval[k]
            i < j && (Z[j, i] = Z.nzval[k])
        end
        # clear the workspace
        for k in zr
            w[Z.rowval[k]] = 0.0
        end
    end
    return Z, SparseArrays.CHOLMOD.get_perm(F)
end

"""
    takahashi_diag(F::SparseArrays.CHOLMOD.Factor) -> Vector

`diag(A⁻¹)` in the ORIGINAL ordering, from the CHOLMOD factor `F` of `A`, via
selected inversion (one pass over the factor pattern, no p solves).
"""
function takahashi_diag(F::SparseArrays.CHOLMOD.Factor)
    Z, perm = takahashi_selected_inverse(F)
    z = Vector(diag(Z))
    return z[invperm(perm)]                 # A⁻¹[perm[i],perm[i]] = Z[i,i]
end

"""
    selected_inverse(st::SparseState) -> SparseMatrixCSC

Posterior covariance Σ = Q⁻¹ restricted to the pattern of the Cholesky factor
of Q (all entries that are exactly computable in O(nnz(L)²)-ish; the full Σ is
dense in general). Original ordering. Requires a fresh factor.
"""
function selected_inverse(st::SparseState)
    ensure_fresh!(st)
    Z, perm = takahashi_selected_inverse(getfield(st, :F))
    iperm = invperm(perm)
    return Z[iperm, iperm]                   # A⁻¹ = Z[invperm(perm), invperm(perm)]
end

"""
    marginal_variances(st::AbstractEPState) -> Vector

`diag(Σ)` — the posterior marginal variances. Sparse backend: Takahashi
selected inversion on the cached CHOLMOD factor (no p solves, no dense
inverse). Dense: `diag(Σ)`. Cholesky: column norms of `L⁻¹` (one triangular
solve with the factor).
"""
marginal_variances(st::DenseState) = diag(st.Σ)

function marginal_variances(st::CholeskyState)
    # diag(Q⁻¹) = column squared norms of L⁻¹ (Q = L L'), via one triangular
    # solve L X = I. NB: the O(p²) recurrence d_i = (1 + Σ_{k>i} L_ki² d_k)/L_ii²
    # is NOT an identity for diag((LL')⁻¹) — wrong even at cond(Q) = 3.
    L = st.C.L
    p = size(L, 1)
    X = Matrix(L) \ Matrix{Float64}(I, p, p)     # L⁻¹, lower triangular
    d = Vector{Float64}(undef, p)
    @inbounds for i in 1:p
        acc = 0.0
        for k in i:p
            x = X[k, i]
            acc += x * x
        end
        d[i] = acc
    end
    return d
end

function marginal_variances(st::SparseState)
    ensure_fresh!(st)
    return takahashi_diag(getfield(st, :F))
end
