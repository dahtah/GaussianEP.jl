# Intrinsic GMRFs (non-invertible Q0) via constraint sites — test/intrinsic.jl
# (src/intrinsic.jl). References: sparse-B reparameterization x = B z
# (sparse_null_basis / reparameterize / map_moments) and, for Gaussian models,
# closed forms (marginal Gaussian for log_ml, constrained_cov for moments).
using GaussianEP, LinearAlgebra, SparseArrays, Statistics, Test

# path-graph ICAR precision (singular: null = span(1)); boundary degrees are 1
function _path_laplacian(p)
    d = fill(2.0, p); d[1] = 1.0; d[end] = 1.0
    return spdiagm(-1 => -ones(p-1), 0 => d, 1 => -ones(p-1))
end
_sparse_unit(i, p) = sparse([1], [i], [1.0], 1, p)

# expected log_ml of the singular-Q0 constraint-site model: run the proper
# ε-regularized model (EP exact on Gaussians there) and correct the base
# partition to the pseudo-determinant convention: log_ml − logZ0(ε) + logZ0⁺
function _logml_singular_ref(Q0, C, y, s_obs, σc; ε=1e-10)
    p = size(Q0, 1)
    Me = EPModel(sparse(Matrix(Q0) + ε*Matrix{Float64}(I, p, p)),
                 [Site(_sparse_unit(i, p), y[i], GaussianEP.GLik(s_obs)) for i in 1:p];
                 constraints=C, constraint_σ=σc)
    Ge = ep(Me; backend=:dense, verbose=false)
    logZ0p = GaussianEP._base_logZ0_val(Matrix(Q0), zeros(p))
    return log_ml(Ge) + Ge.logZ0 - logZ0p
end

# exact hard-constraint posterior moments for a Gaussian model
# p(x) ∝ exp(-.5 x'(Q0 + I/s²)x + (y/s²)'x) on {Cx = 0}
function _constrained_posterior(Q0, C, y, s_obs)
    p = size(Q0, 1)
    Cm = Matrix(C)
    Qe = Matrix(Q0) + Matrix{Float64}(I, p, p)/s_obs^2
    re = y/s_obs^2
    Σc = Matrix(constrained_cov(Qe, Cm))
    λ = (Cm*Σc*Cm') \ (Cm*Σc*re)
    μc = Σc*(re - Cm'*λ)
    return (μ=μc, var=diag(Σc))
end

@testset "intrinsic GMRFs via constraint sites" begin
    p = 8
    L = _path_laplacian(p)
    Q0 = sparse(L)
    s_obs = 0.7
    y = [0.3, -1.2, 0.8, 0.1, 0.5, -0.4, 0.9, -0.2]
    C = sparse(ones(1, p))                    # ICAR sum-to-zero
    Cm = Matrix(C)

    function gauss_sites()
        return [Site(_sparse_unit(i, p), y[i], GaussianEP.GLik(s_obs)) for i in 1:p]
    end

    @testset "constraint-site API and properness checks" begin
        sites = GaussianEP.AbstractSite[]
        append!(sites, gauss_sites())
        M = EPModel(Q0, sites; constraints=C, constraint_σ=1e-6)
        @test GaussianEP.nsites(M) == p + 1
        @test M.sites[end].lik isa TightConstraintLik
        @test M.sites[end].lik.σ == 1e-6
        @test size(M.sites[end].A) == (1, p)
        # idempotent: rebuilding with the same constraints does not double-add
        M2 = EPModel(Q0, sites; constraints=C, constraint_σ=1e-6)
        @test GaussianEP.nsites(M2) == p + 1
        # add_constraint! on an abstract vector mutates; on a homogeneous typed
        # vector it widens (returns the new vector)
        v1 = GaussianEP.AbstractSite[]; append!(v1, gauss_sites())
        @test add_constraint!(v1, C; σ=1e-5) === v1 && length(v1) == p + 1
        v2 = gauss_sites()                          # Vector{Site{1,...}}
        v2w = add_constraint!(v2, C; σ=1e-5)
        @test length(v2w) == p + 1 && length(v2) == p   # original untouched
        @test v2w[end].lik isa TightConstraintLik
        # full row rank required
        @test_throws ArgumentError add_constraint!(GaussianEP.AbstractSite[], sparse(zeros(1, p)))
        # C'r0 ≠ 0 → improper → throws; project_r0=true projects with a warning
        r0bad = ones(p)
        @test_throws ArgumentError EPModel(Q0, gauss_sites(); r0=r0bad, constraints=C)
        Mpr = EPModel(Q0, gauss_sites(); r0=copy(r0bad), constraints=C, project_r0=true)
        @test abs((Cm * Mpr.r0)[1]) < 1e-8           # r0 projected onto {C'r0 = 0}
        # constraints that do not pin null(Q0): Q0 + C'C singular → throws
        Q0d = sparse(Diagonal([0.0; ones(p-1)]))    # null = span(e1)
        Cbad = sparse([0.0 ones(1, p-1)])           # does not touch e1 → Q0d + C'C singular
        @test_throws ArgumentError EPModel(Q0d, gauss_sites(); constraints=Cbad)
        # ep() on a singular Q0 whose null space nothing pins → clean error
        Q0free = sparse(Diagonal([0.0; ones(p-1)]))
        sites_nopin = [Site(_sparse_unit(i, p), y[i], GaussianEP.GLik(s_obs)) for i in 2:p]  # obs only on 2:p
        @test_throws ArgumentError ep(EPModel(Q0free, sites_nopin); backend=:dense, verbose=false)
    end

    @testset "ICAR toy: constraint site vs sparse-B exact (Gaussian obs)" begin
        B = sparse_null_basis(C)
        @test B isa SparseMatrixCSC && size(B) == (p, p-1) && nnz(B) == 2*(p-1)
        @test maximum(abs.(Matrix(C*B))) == 0.0
        # reparameterize the constrained model directly (constraint site dropped)
        Mc = EPModel(Q0, append!(GaussianEP.AbstractSite[], gauss_sites()); constraints=C, constraint_σ=1e-6)
        Mz = reparameterize(Mc, B)
        @test GaussianEP.nsites(Mz) == p                          # constraint site dropped
        @test Mz.Q0 isa SparseMatrixCSC                # sparse backend preserved
        Gz = ep(Mz; backend=:sparse, verbose=false)
        @test Gz.status === :converged
        μz, Σz = mean(Gz), Matrix(cov(Gz.state))
        μx, Σx = map_moments(B, μz, Σz)
        vx = map_var(B, Σz)
        # constraint-site model at several σ (dense backend, all Gaussian → EP exact)
        ref = _constrained_posterior(Q0, C, y, s_obs)
        for σc in (1e-2, 1e-4, 1e-6)
            M = EPModel(Q0, append!(GaussianEP.AbstractSite[], gauss_sites()); constraints=C, constraint_σ=σc)
            G = ep(M; backend=:dense, verbose=false)
            @test G.status === :converged
            @test abs((Cm*mean(G))[1]) < 100*σc        # constraint enforced
            # moments vs sparse-B exact (O(σ²) bias) and vs hard-constraint closed form
            @test maximum(abs.(mean(G) .- μx)) < 5e-5 + 10σc^2*maximum(abs.(μx))
            @test maximum(abs.(var(G) .- vx)) < 5e-5 + 10σc^2
            @test maximum(abs.(mean(G) .- ref.μ)) < 1e-4
            @test maximum(abs.(var(G) .- ref.var)) < 1e-4
        end
        # σ-sensitivity: errors vs the hard-constraint closed form shrink ~ O(σ²)
        # (for σ not too small that the Float64 conditioning floor cond(Q)~1/σ²
        # dominates — that floor is ~1e-6·scale at σ=1e-6, see the report)
        errs = Float64[]
        for σc in (1e-2, 1e-3, 1e-4)
            G = ep(EPModel(Q0, append!(GaussianEP.AbstractSite[], gauss_sites()); constraints=C, constraint_σ=σc);
                   backend=:dense, verbose=false)
            push!(errs, maximum(abs.(mean(G) .- ref.μ)))
        end
        @test errs[1] > 10*errs[2] && errs[2] > 10*errs[3]     # ~O(σ²) per 10× in σ
        # log_ml: closed form (ε-regularized marginal Gaussian) at σ = 1e-4, and
        # convergence as σ → 0; convention vs the surface (orthonormal-B) z-model.
        # Here C = 1' spans null(Q0), so C·Q0⁺·C' = 0 and the proper-prior constant
        # ½·logdet(2π·C·Q0⁻¹·C') degenerates; the intrinsic constant is the fiber
        # Jacobian ½·logdet(2π·C·C') (verified numerically; the PD-Q0 form is
        # checked in the closed-form testset below):
        #   log_ml(σ→0) = log_ml(z-model) − ½·logdet(2π·C·C')
        Bo = Matrix(nullspace(Cm))
        Gzo = ep(reparameterize(EPModel(Q0, append!(GaussianEP.AbstractSite[], gauss_sites()); constraints=C, constraint_σ=1e-6), Bo);
                 backend=:dense, verbose=false)
        conv_const = -0.5*logdet(2π*Cm*Cm')
        for σc in (1e-2, 1e-4, 1e-6)
            G = ep(EPModel(Q0, append!(GaussianEP.AbstractSite[], gauss_sites()); constraints=C, constraint_σ=σc);
                   backend=:dense, verbose=false)
            # expected log_ml of the singular model = log_ml of the proper
            # ε-regularized model with the logZ0 convention correction
            # (log_ml(ε-model) is itself exact: joint-Gaussian closed form)
            lml_ref = _logml_singular_ref(Q0, C, y, s_obs, σc)
            @test abs(log_ml(G) - lml_ref) < (σc >= 1e-4 ? 1e-6 : 1e-4)
            # surface-measure convention of the orthonormal-B z-model
            @test abs(log_ml(G) - (log_ml(Gzo) + conv_const)) < 5e-4
        end
        # log_ml converges as σ → 0: O(σ²) bias regime for σ ≥ 1e-4 (each 10× in
        # σ shrinks the log_ml change ~100×), then the Float64 conditioning floor
        # cond(Q) ~ 1/σ² takes over below σ ~ 1e-5 (cavity cancellation ~ eps/σ²);
        # the limit is pinned to ~1e-7 at σ = 1e-4
        lmls = [log_ml(ep(EPModel(Q0, append!(GaussianEP.AbstractSite[], gauss_sites()); constraints=C, constraint_σ=σc); backend=:dense, verbose=false)) for σc in (1e-2, 1e-3, 1e-4, 1e-6)]
        @test abs(lmls[3] - lmls[2]) < abs(lmls[2] - lmls[1]) / 10      # ~O(σ²) shrink
        @test abs(lmls[4] - lmls[3]) < 1e-3                               # conditioning floor
    end

    @testset "Gaussian model with constraint: closed form (high precision)" begin
        # all factors Gaussian → EP exact: posterior and log_ml in closed form
        σc = 1e-4
        M = EPModel(Q0, append!(GaussianEP.AbstractSite[], gauss_sites()); constraints=C, constraint_σ=σc)
        for backend in (:dense, :sparse, :cholesky)
            G = ep(M; backend=backend, verbose=false)
            @test G.status === :converged
            ref = _constrained_posterior(Q0, C, y, s_obs)
            @test maximum(abs.(mean(G) .- ref.μ)) < 1e-6
            @test maximum(abs.(var(G) .- ref.var)) < 1e-6
            # log_ml consistency with the proper ε-regularized model (EP exact on
            # Gaussians): log_ml(singular, pseudo-logZ0) = log_ml(ε-model) − logZ0(ε) + logZ0⁺
            ε = 1e-10
            Me = EPModel(sparse(Matrix(Q0) + ε*Matrix{Float64}(I, p, p)),
                         append!(GaussianEP.AbstractSite[], gauss_sites()); constraints=C, constraint_σ=σc)
            Ge = ep(Me; backend=:dense, verbose=false)
            logZ0p = GaussianEP._base_logZ0_val(Matrix(Q0), zeros(p))
            @test abs(log_ml(G) - (log_ml(Ge) + Ge.logZ0 - logZ0p)) < 1e-6
        end
        # pseudo-determinant base partition: logZ0 excludes null(Q0)
        F = eigen(Symmetric(Matrix(Q0)))
        @test abs(GaussianEP._base_logZ0_val(Matrix(Q0), zeros(p)) -
                  0.5*(p*log(2π) - sum(log, F.values[F.values .> 1e-10]))) < 1e-10
        # r0 with a null(Q0) component → clean error from the base partition
        @test_throws ArgumentError GaussianEP._base_logZ0_val(Matrix(Q0), ones(p))
        # PD prior + constraint: convention vs the orthonormal-B z-model is
        # log_ml(σ→0) = log_ml(z-model) − ½·logdet(2π·C·Q0⁻¹·C')
        Qpd = Matrix(Q0) + 0.3*Matrix{Float64}(I, p, p)
        C2 = sparse([1.0 0.0 0.5 zeros(1, p-3)])
        C2m = Matrix(C2)
        sites2 = append!(GaussianEP.AbstractSite[], gauss_sites())
        Gp = ep(EPModel(sparse(Qpd), sites2; constraints=C2, constraint_σ=1e-4);
                backend=:dense, verbose=false)
        Bo2 = Matrix(nullspace(C2m))
        Gzo2 = ep(reparameterize(EPModel(sparse(Qpd), append!(GaussianEP.AbstractSite[], gauss_sites());
                                          constraints=C2, constraint_σ=1e-4), Bo2);
                  backend=:dense, verbose=false)
        @test abs(log_ml(Gp) - (log_ml(Gzo2) - 0.5*logdet(2π*C2m*(Qpd\C2m')))) < 1e-5
    end

    @testset "ICAR with Poisson likelihood: constraint site vs sparse-B" begin
        yp = [2, 0, 5, 1, 3, 0, 4, 1]
        sites = [Site(_sparse_unit(i, p), Float64(yp[i]), PoisLik()) for i in 1:p]
        Mc = EPModel(Q0, sites; constraints=C, constraint_σ=1e-6)
        B = sparse_null_basis(C)
        Mz = reparameterize(Mc, B)
        Gc = ep(Mc; backend=:sparse, verbose=false, robust=:adaptive, maxcycles=200, tol=1e-8)
        Gz = ep(Mz; backend=:sparse, verbose=false, robust=:adaptive, maxcycles=200, tol=1e-8)
        @test Gc.status === :converged && Gz.status === :converged
        μx, = map_moments(B, mean(Gz), Matrix(cov(Gz.state)))
        vx = map_var(B, Matrix(cov(Gz.state)))
        # same target → same EP fixed point (up to σ² and quadrature noise)
        @test maximum(abs.(mean(Gc) .- μx)) < 1e-4
        @test maximum(abs.(var(Gc) .- vx)) < 1e-4
        @test abs((Cm*mean(Gc))[1]) < 1e-8
        @test log_ml_ub(Mc) < Inf        # finite bound: pmf sites + finite constraint sup
    end

    @testset "RW2-style constraint (level + slope), rank-2 site" begin
        t = collect(1.0:p)
        D2 = sparse(collect(1:p-2), collect(1:p-2), ones(p-2), p-2, p) +
             sparse(collect(1:p-2), collect(2:p-1), -2.0 .* ones(p-2), p-2, p) +
             sparse(collect(1:p-2), collect(3:p), ones(p-2), p-2, p)
        Q0rw = sparse(D2' * D2)                       # RW2 precision, null = span(1, t)
        Crw = sparse([ones(1, p); t'])                # 2×p constraint
        Brw = sparse_null_basis(Crw)
        @test size(Brw) == (p, p-2) && Brw isa SparseMatrixCSC && nnz(Brw) == 3*(p-2)
        @test maximum(abs.(Matrix(Crw*Brw))) == 0.0
        Mc = EPModel(Q0rw, append!(GaussianEP.AbstractSite[], gauss_sites()); constraints=Crw, constraint_σ=1e-6)
        @test size(Mc.sites[end].A, 1) == 2          # one rank-2 constraint site
        Gc = ep(Mc; backend=:dense, verbose=false)
        @test Gc.status === :converged
        @test maximum(abs.(Matrix(Crw)*mean(Gc))) < 1e-8
        Mz = reparameterize(Mc, Brw)
        @test Mz.Q0 isa SparseMatrixCSC
        Gz = ep(Mz; backend=:sparse, verbose=false)
        @test Gz.status === :converged
        μx, = map_moments(Brw, mean(Gz), Matrix(cov(Gz.state)))
        vx = map_var(Brw, Matrix(cov(Gz.state)))
        @test maximum(abs.(mean(Gc) .- μx)) < 5e-4
        @test maximum(abs.(var(Gc) .- vx)) < 5e-4
        # rank-2 analytic tilted rule = diagonal kernel N(0; η, σ²I₂) against N(m, S)
        tm1 = GaussianEP.tilted_moments(TightConstraintLik(1e-3), zeros(2), [0.1, -0.2], [0.5 0.1; 0.1 0.3], QuadRule(5))
        a = 1/1e-3^2
        Λ = inv([0.5 0.1; 0.1 0.3]) + a*I
        @test tm1.μ ≈ Λ \ (inv([0.5 0.1; 0.1 0.3]) * [0.1, -0.2]) atol=1e-10
        @test Matrix(tm1.Σ) ≈ inv(Λ) atol=1e-10
    end

    @testset "ep_grid over τ with hp=[:q0_scale] on a constrained ICAR model" begin
        τs = [0.5, 1.0, 2.0, 5.0]
        sites = GaussianEP.AbstractSite[]
        append!(sites, gauss_sites())
        add_constraint!(sites, C; σ=1e-6)            # constraint site fixed, shared
        r = ep_grid(τs, τ -> τ*L, sites; hp=[:q0_scale], order=:strength, strength=identity,
                    backend=:auto, verbose=false, tol=1e-9, maxcycles=100)
        @test all(==(:converged), r.status)
        @test r.paths[r.visited[1]] === :fresh
        @test all(p -> p in (:q0_scale, :fresh), r.paths)
        # per-point fresh fits agree (log_ml, mean) — warm start reaches the same fixed point
        for (j, τ) in enumerate(τs)
            Mj = EPModel(τ*L, copy(sites))             # sites already carry the constraint site
            Gj = ep(Mj; backend=:auto, verbose=false, tol=1e-9, maxcycles=100)
            @test Gj.status === :converged
            @test abs(log_ml(Gj) - r.logml[j]) < 1e-7
            @test maximum(abs.(mean(Gj) .- r.μs[:, j])) < 1e-6
            @test maximum(abs.(se(Gj) .- r.sds[:, j])) < 1e-6
        end
        # Q0 pattern-preserving update kept the sparse backend
        @test r.G.state isa GaussianEP.SparseState
    end

    @testset "misc: logdensity, set_lik_hyperpar!, log_ml_ub, reparameterize helpers" begin
        M = EPModel(Q0, append!(GaussianEP.AbstractSite[], gauss_sites()); constraints=C, constraint_σ=1e-6)
        x0 = randn(p)
        @test isfinite(logdensity(M, x0))
        # logdensity of the constraint site = GaussianEP.GLik(σ) log-density at Cx
        s = M.sites[end]
        @test GaussianEP.log_dens(s.lik, (s.A*x0)[1], s.y) ≈ GaussianEP.log_dens(GaussianEP.GLik(1e-6), (Cm*x0)[1], 0.0)
        # set_lik_hyperpar! moves the constraint tightness in place
        set_lik_hyperpar!(s.lik, :σ, 1e-4)
        @test s.lik.σ == 1e-4
        set_lik_hyperpar!(s.lik, :σ, 1e-6)
        @test_throws ArgumentError set_lik_hyperpar!(s.lik, :σ, -1.0)
        # log_ml_ub: pmf-only → 0; with a constraint site → its sup
        Mp = EPModel(Q0, [Site(_sparse_unit(i, p), Float64(y[i] > 0 ? 1 : 0), Logit()) for i in 1:p];
                     constraints=C, constraint_σ=1e-6)
        @test log_ml_ub(Mp) ≈ -(log(1e-6) + 0.5*log(2π))
        Mplain = EPModel(Q0, [Site(_sparse_unit(i, p), Float64(y[i] > 0 ? 1 : 0), Logit()) for i in 1:p])
        @test log_ml_ub(Mplain) == 0.0
        # pseudo_logdet / constrained_cov utilities
        F = eigen(Symmetric(Matrix(Q0)))
        @test abs(pseudo_logdet(Matrix(Q0)) - sum(log, F.values[F.values .> 1e-10])) < 1e-10
        Σc = constrained_cov(Matrix(Q0), Cm)
        @test maximum(abs.(Cm*Σc)) < 1e-10         # C Σ_c = 0 (constraint in the kernel)
        @test issymmetric(Σc) && minimum(eigvals(Symmetric(Matrix(Σc)))) > -1e-8   # PSD (singular on null(C'))
    end
end
