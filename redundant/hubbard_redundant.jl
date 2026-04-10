using ClusterMeanField
using QCBase; using InCoreIntegrals; using RDM; using LinearAlgebra; using Printf
using ActiveSpaceSolvers

# ── Hubbard model integrals ───────────────────────────────────────────────────
# h1[i,j] = -t for nearest neighbours
# h2[i,i,i,i] = U  (on-site Coulomb, chemist's notation)
function hubbard_ints(n; t=1.0, U=4.0)
    h1 = zeros(n, n)
    for i in 1:n-1; h1[i,i+1] = h1[i+1,i] = -t; end
    h2 = zeros(n, n, n, n)
    for i in 1:n; h2[i,i,i,i] = U; end
    InCoreInts(0.0, h1, h2)
end

# ── Exact FCI energy via ActiveSpaceSolvers ───────────────────────────────────
function exact_fci(ints, na, nb)
    n = n_orb(ints)
    ansatz = FCIAnsatz(n, na, nb)
    solver = SolverSettings(verbose=0, tol=1e-10, maxiter=500)
    sol = ActiveSpaceSolvers.solve(ints, ansatz, solver)
    sol.energies[1]
end

# ── ADMM loop for redundant CMF ───────────────────────────────────────────────
function admm_loop(rsys, fspace; rho=0.5, alpha=1.0, maxiter=300, tol=1e-6)
    n_exp = n_orb(rsys.ints_expanded)
    na_tot = sum(f[1] for f in fspace)
    nb_tot = sum(f[2] for f in fspace)
    d0 = RDM1(n_exp)
    for i in 1:n_exp; d0.a[i,i]=na_tot/n_exp; d0.b[i,i]=nb_tot/n_exp; end
    lambda = zeros(length(rsys.constraint_pairs))
    rdm1_exp = d0
    rdm1_dict = Dict{Integer,RDM1{Float64}}()
    rdm2_dict = Dict{Integer,RDM2{Float64}}()
    e_exp = 0.0
    for iter in 1:maxiter
        ints_mod = deepcopy(rsys.ints_expanded)
        for (k,(i,j)) in enumerate(rsys.constraint_pairs)
            delta = rdm1_exp.a[i,i]+rdm1_exp.b[i,i] - rdm1_exp.a[j,j]-rdm1_exp.b[j,j]
            shift = (lambda[k] + rho*delta)/2
            ints_mod.h1[i,i] += shift; ints_mod.h1[j,j] -= shift
        end
        e_exp, rdm1_dict, rdm2_dict = cmf_ci(ints_mod, rsys.clusters_expanded, fspace, rdm1_exp;
                                               verbose=0, use_pyscf=false, maxiter_d1=30, tol_d1=1e-8)
        rdm1_exp = assemble_full_rdm(rsys.clusters_expanded, rdm1_dict)
        viols = [rdm1_exp.a[i,i]+rdm1_exp.b[i,i]-(rdm1_exp.a[j,j]+rdm1_exp.b[j,j])
                 for (i,j) in rsys.constraint_pairs]
        for k in eachindex(lambda); lambda[k] += alpha*rho*viols[k]; end
        maximum(abs, viols; init=0.0) < tol && break
    end
    max_viol = maximum(abs, [rdm1_exp.a[i,i]+rdm1_exp.b[i,i]-(rdm1_exp.a[j,j]+rdm1_exp.b[j,j])
                              for (i,j) in rsys.constraint_pairs]; init=0.0)
    e_exp, rdm1_dict, rdm2_dict, rdm1_exp, max_viol
end

# ── Build redundant system with half-weight on shared-site interactions ────────
# This avoids double-counting the on-site U at the shared orbital.
function build_redundant_half_weight(ints, clusters)
    rsys = build_redundant_system(ints, clusters)
    # For each shared orbital (n_copies > 1), scale its h2 by 1/n_copies
    for (p_orig, copies) in rsys.orig_to_new
        n_c = length(copies)
        if n_c > 1
            for c in copies
                rsys.ints_expanded.h2[c, c, c, c] /= n_c
            end
        end
    end
    rsys
end

# ── Projected energy using original Hamiltonian and CMF cluster RDMs ──────────
# 1-body: average the full 1-RDM over all copies (conserves electron number).
# 2-body (Hubbard): for each site, average double-occupancy D_ab[i,i,i,i]
#   over all cluster copies of that site.
function projected_energy(ints, rsys, rdm1_dict, rdm2_dict)
    n = n_orb(ints)

    # Build averaged 1-RDM
    rdm1_avg = RDM1(n)
    cnts = zeros(n, n)
    for ci in rsys.clusters_expanded
        for (li, pn) in enumerate(ci.orb_list), (lj, qn) in enumerate(ci.orb_list)
            po = rsys.new_to_orig[pn]; qo = rsys.new_to_orig[qn]
            rdm1_avg.a[po, qo] += rdm1_dict[ci.idx].a[li, lj]
            rdm1_avg.b[po, qo] += rdm1_dict[ci.idx].b[li, lj]
            cnts[po, qo] += 1
        end
    end
    for i in 1:n, j in 1:n
        if cnts[i,j] > 0
            rdm1_avg.a[i,j] /= cnts[i,j]; rdm1_avg.b[i,j] /= cnts[i,j]
        end
    end

    # 1-body energy (includes all kinetic/hopping terms)
    e = ints.h0 + tr(ints.h1 * (rdm1_avg.a + rdm1_avg.b))

    # 2-body energy: for each original orbital p, contract h2[p,p,p,p] with
    # the average D_ab[p,p,p,p] over all cluster copies of p.
    for p_orig in 1:n
        h2pp = ints.h2[p_orig, p_orig, p_orig, p_orig]
        iszero(h2pp) && continue
        copies = rsys.orig_to_new[p_orig]
        d_ab = 0.0
        for c in copies
            for (ci_idx, ci) in enumerate(rsys.clusters_expanded)
                li = findfirst(==(c), ci.orb_list)
                if li !== nothing
                    d_ab += rdm2_dict[ci_idx].ab[li, li, li, li]
                    break
                end
            end
        end
        e += h2pp * d_ab / length(copies)
    end

    return e
end

# ─────────────────────────────────────────────────────────────────────────────
# MAIN TEST: 5-site Hubbard chain, na=2, nb=2 (4 electrons, below half-filling)
# Clusters: orthogonal [(1,2),(3,4,5)] vs redundant [(1,2,3),(3,4,5)]
# ─────────────────────────────────────────────────────────────────────────────
n    = 5
na   = nb = 2
fspace_orth   = [(1,1), (1,1)]   # for [(1,2),(3,4,5)]  -- cluster2 gets 2 electrons in 3 orbs
fspace_redund = [(1,1), (1,1)]   # for [(1,2,3),(3,4,5)] -- each gets 2 electrons in 3 orbs

# cluster definitions
c_orth1  = [MOCluster(1,[1,2]),   MOCluster(2,[3,4,5])]
c_orth2  = [MOCluster(1,[1,2,3]), MOCluster(2,[4,5])]
c_redund = [MOCluster(1,[1,2,3]), MOCluster(2,[3,4,5])]

println()
println("Note: Redundant CMF projected energy is NON-VARIATIONAL (can be below FCI).")
println("  Standard CMF is variational. 'Seeded' CMF = orthogonal CMF started from ADMM density.")
println()
println(" U/t │   Exact    │ CMF(2+3)var │ CMF(3+2)var │ Redund(nv) │ Seeded(3+2)var │  Δ-orth │ Δ-redund │ Δ-seed │ viol")
println("─────┼────────────┼─────────────┼─────────────┼────────────┼────────────────┼─────────┼──────────┼────────┼──────")

for U in [0.0, 1.0, 2.0, 4.0, 6.0, 8.0]
    ints = hubbard_ints(n; t=1.0, U=U)

    # Exact FCI
    e_ex = exact_fci(ints, na, nb)

    # Orthogonal CMF (2+3): cluster1={1,2} with (1,1), cluster2={3,4,5} with (1,1) [variational]
    d0 = RDM1(n); for i in 1:n; d0.a[i,i]=na/n; d0.b[i,i]=nb/n; end
    e_23, _, _ = cmf_ci(ints, c_orth1, fspace_orth, d0;
                         verbose=0, use_pyscf=false, maxiter_d1=30, tol_d1=1e-8)

    # Orthogonal CMF (3+2): cluster1={1,2,3} with (1,1), cluster2={4,5} with (1,1) [variational]
    e_32, _, _ = cmf_ci(ints, c_orth2, fspace_orth, d0;
                         verbose=0, use_pyscf=false, maxiter_d1=30, tol_d1=1e-8)

    # Redundant CMF: [(1,2,3),(3,4,5)] — full U at shared site [non-variational]
    rsys = build_redundant_system(ints, c_redund)
    e_exp, rdm1_dict, rdm2_dict, rdm1_exp, viol = admm_loop(
        rsys, fspace_redund; rho=0.5, alpha=1.0)
    e_proj = projected_energy(ints, rsys, rdm1_dict, rdm2_dict)

    # ADMM-seeded orthogonal CMF (3+2): use ADMM projected density as starting point [variational]
    # Build projected 1-RDM in original orbital space (averaging copies)
    rdm1_seed = RDM1(n)
    cnts = zeros(n, n)
    for ci in rsys.clusters_expanded
        for (li, pn) in enumerate(ci.orb_list), (lj, qn) in enumerate(ci.orb_list)
            po = rsys.new_to_orig[pn]; qo = rsys.new_to_orig[qn]
            rdm1_seed.a[po,qo] += rdm1_dict[ci.idx].a[li,lj]
            rdm1_seed.b[po,qo] += rdm1_dict[ci.idx].b[li,lj]
            cnts[po,qo] += 1
        end
    end
    for i in 1:n, j in 1:n
        if cnts[i,j]>0; rdm1_seed.a[i,j]/=cnts[i,j]; rdm1_seed.b[i,j]/=cnts[i,j]; end
    end
    e_seed, _, _ = cmf_ci(ints, c_orth2, fspace_orth, rdm1_seed;
                           verbose=0, use_pyscf=false, maxiter_d1=30, tol_d1=1e-8)

    @printf " %3.1f │ %10.6f │ %11.6f │ %11.6f │ %10.6f │ %14.6f │ %7.2e │ %8.2e │ %6.2e │ %.1e\n" U e_ex e_23 e_32 e_proj e_seed abs(e_23-e_ex) abs(e_proj-e_ex) abs(e_seed-e_ex) viol
end

println()
println("'Redund(nv)' = non-variational projected energy (can be < FCI).")
println("'Seeded(3+2)var' = [(1,2,3),(4,5)] CMF initialized from ADMM density (variational).")
println("Both orthogonal CMFs are variational (energy >= FCI by construction).")
