using ClusterMeanField
using QCBase; using InCoreIntegrals; using RDM; using LinearAlgebra; using Printf

tb(n) = InCoreInts(0.0, (h=zeros(n,n); for i in 1:n-1; h[i,i+1]=h[i+1,i]=-1.0; end; h), zeros(n,n,n,n))

function exact_gs(ints, na, nb)
    vals = sort(eigvals(Symmetric(ints.h1)))
    sum(vals[1:na]) + sum(vals[1:nb])
end
function init_rdm(n, na, nb)
    d=RDM1(n); for i in 1:n; d.a[i,i]=na/n; d.b[i,i]=nb/n; end; d
end

function run_admm_loop(rsys, fspace; rho=0.5, alpha=1.0, maxiter=300, tol=1e-6)
    n_exp = n_orb(rsys.ints_expanded)
    na_tot = sum(f[1] for f in fspace)
    nb_tot = sum(f[2] for f in fspace)
    rdm1_exp = init_rdm(n_exp, na_tot, nb_tot)
    lambda = zeros(length(rsys.constraint_pairs))
    rdm1_dict = Dict{Integer,RDM1{Float64}}()
    rdm2_dict = Dict{Integer,RDM2{Float64}}()
    for iter in 1:maxiter
        ints_mod = deepcopy(rsys.ints_expanded)
        for (k,(i,j)) in enumerate(rsys.constraint_pairs)
            delta = rdm1_exp.a[i,i]+rdm1_exp.b[i,i] - rdm1_exp.a[j,j]-rdm1_exp.b[j,j]
            shift = (lambda[k] + rho*delta)/2
            ints_mod.h1[i,i] += shift; ints_mod.h1[j,j] -= shift
        end
        _, rdm1_dict, rdm2_dict = cmf_ci(ints_mod, rsys.clusters_expanded, fspace, rdm1_exp;
                                          verbose=0, use_pyscf=false, maxiter_d1=30, tol_d1=1e-8)
        rdm1_exp = assemble_full_rdm(rsys.clusters_expanded, rdm1_dict)
        viols = [rdm1_exp.a[i,i]+rdm1_exp.b[i,i]-(rdm1_exp.a[j,j]+rdm1_exp.b[j,j])
                 for (i,j) in rsys.constraint_pairs]
        for k in eachindex(lambda); lambda[k] += alpha*rho*viols[k]; end
        maximum(abs, viols; init=0.0) < tol && break
    end
    max_viol = maximum(abs, [rdm1_exp.a[i,i]+rdm1_exp.b[i,i]-(rdm1_exp.a[j,j]+rdm1_exp.b[j,j])
                              for (i,j) in rsys.constraint_pairs]; init=0.0)
    rdm1_exp, rdm1_dict, rdm2_dict, max_viol
end

function project_rdm(rsys, n_orig, rdm1_exp)
    rdm1_orig = RDM1(n_orig)
    cnt_a = zeros(n_orig, n_orig); cnt_b = zeros(n_orig, n_orig)
    for ci in rsys.clusters_expanded
        for p_new in ci.orb_list
            p_orig = rsys.new_to_orig[p_new]
            for q_new in ci.orb_list
                q_orig = rsys.new_to_orig[q_new]
                rdm1_orig.a[p_orig,q_orig] += rdm1_exp.a[p_new,q_new]
                rdm1_orig.b[p_orig,q_orig] += rdm1_exp.b[p_new,q_new]
                cnt_a[p_orig,q_orig] += 1; cnt_b[p_orig,q_orig] += 1
            end
        end
    end
    for i in 1:n_orig, j in 1:n_orig
        if cnt_a[i,j]>0; rdm1_orig.a[i,j]/=cnt_a[i,j]; end
        if cnt_b[i,j]>0; rdm1_orig.b[i,j]/=cnt_b[i,j]; end
    end
    rdm1_orig
end

# ─────────────────────────────────────────────────────────────────────────────
# Test 1: "Natural" case — ODD-site chain, want equal-size clusters
# 5-site chain, 2α+2β. Best orthogonal: [(1,2),(3,4,5)] or [(1,2,3),(4,5)]
# Redundant with equal-size: [(1,2,3),(3,4,5)] — share orb 3
# ─────────────────────────────────────────────────────────────────────────────
println("\n═══════════════════════════════════════════════════════")
println(" Test 1: 5-site chain, 2α+2β (equal-cluster case)")
println("═══════════════════════════════════════════════════════")
let n=5, na=nb=2
    ints   = tb(n)
    e_ex   = exact_gs(ints, na, nb)
    @printf " Exact: %.8f\n" e_ex

    # Orthogonal CMF: unequal partition [(1,2),(3,4,5)] - best we can do for size-2 clusters
    c_23 = [MOCluster(1,[1,2]), MOCluster(2,[3,4,5])]
    e_23, _, _ = cmf_ci(ints, c_23, [(1,1),(1,1)], init_rdm(n,na,nb);
                         verbose=0, use_pyscf=false, maxiter_d1=30, tol_d1=1e-8)
    @printf " CMF-orth [(1,2),(3,4,5)] (1,1)+(1,1): %.8f  Δ=%.3e\n" e_23 abs(e_23-e_ex)

    # Orthogonal CMF: [(1,2,3),(4,5)] - other direction
    c_32 = [MOCluster(1,[1,2,3]), MOCluster(2,[4,5])]
    e_32, _, _ = cmf_ci(ints, c_32, [(1,1),(1,1)], init_rdm(n,na,nb);
                         verbose=0, use_pyscf=false, maxiter_d1=30, tol_d1=1e-8)
    @printf " CMF-orth [(1,2,3),(4,5)] (1,1)+(1,1): %.8f  Δ=%.3e\n" e_32 abs(e_32-e_ex)

    # Redundant CMF: [(1,2,3),(3,4,5)] — equal size 3, share orb 3
    c_ov = [MOCluster(1,[1,2,3]), MOCluster(2,[3,4,5])]
    # fspace: each 3-orbital cluster at physical-filling × cluster_size:
    # physical filling = 2/(5) = 0.4 per spin → 3×0.4 = 1.2 → round to 1
    rsys  = build_redundant_system(ints, c_ov)
    rdm1_exp, _, _, viol = run_admm_loop(rsys, [(1,1),(1,1)]; rho=0.5, alpha=1.0)
    rdm1_proj = project_rdm(rsys, n, rdm1_exp)
    e_proj = tr(ints.h1 * (rdm1_proj.a + rdm1_proj.b))
    na_proj = tr(rdm1_proj.a); nb_proj = tr(rdm1_proj.b)
    @printf " Redundant [(1,2,3),(3,4,5)] (1,1)+(1,1): E=%.8f  Δ=%.3e  viol=%.1e  N_proj=(%.2f,%.2f)\n" e_proj abs(e_proj-e_ex) viol na_proj nb_proj
end

# ─────────────────────────────────────────────────────────────────────────────
# Test 2: Bigger chains, symmetric half-filling, compare CMF vs redundant
# Use cluster fspace = round(cluster_size × filling_fraction)
# ─────────────────────────────────────────────────────────────────────────────
println("\n═══════════════════════════════════════════════════════")
println(" Test 2: n-site chains, half-filling, fspace ∝ cluster size")
println("═══════════════════════════════════════════════════════")
println("  n │   Exact    │  CMF-orth  │   Δ-orth   │  Redund    │   Δ-redund │  viol │ N_proj")
println("────┼────────────┼────────────┼────────────┼────────────┼────────────┼───────┼───────")

for n_sites in [4, 6, 8, 10, 12]
    na = nb = n_sites÷2
    filling = na / n_sites      # physical filling per spin
    ints  = tb(n_sites)
    e_ex  = exact_gs(ints, na, nb)

    # Orthogonal CMF: pairs
    c_orth = [MOCluster(i,[2i-1,2i]) for i in 1:na]
    e_orth, _, _ = cmf_ci(ints, c_orth, [(1,1) for _ in 1:na], init_rdm(n_sites,na,nb);
                           verbose=0, use_pyscf=false, maxiter_d1=30, tol_d1=1e-8)

    # Redundant CMF: split at middle with 1 shared orbital
    # Cluster1 = 1..mid, Cluster2 = mid..n  (share only orb `mid`)
    mid  = n_sites÷2 + 1    # boundary orbital
    c_ov = [MOCluster(1, collect(1:mid)), MOCluster(2, collect(mid:n_sites))]
    # fspace based on filling × cluster_size, rounded
    na_l = round(Int, filling * length(c_ov[1].orb_list))
    na_r = na - na_l + round(Int, filling)   # add back the shared orbital's share
    na_r = clamp(na_r, 0, length(c_ov[2].orb_list))
    # simpler: just split electrons proportional to non-shared cluster size
    n_l  = mid - 1   # non-shared orbs in cluster1
    n_r  = n_sites - mid  # non-shared orbs in cluster2
    na_l = round(Int, na * n_l / (n_l + n_r))
    na_r = na - na_l
    fs_ov = [(na_l, na_l), (na_r, na_r)]

    rsys  = build_redundant_system(ints, c_ov)
    rdm1_exp, _, _, viol = run_admm_loop(rsys, fs_ov; rho=0.5, alpha=1.0)
    rdm1_proj = project_rdm(rsys, n_sites, rdm1_exp)
    e_proj = tr(ints.h1 * (rdm1_proj.a + rdm1_proj.b))
    na_proj = tr(rdm1_proj.a)

    @printf " %2d │ %10.6f │ %10.6f │ %10.2e │ %10.6f │ %10.2e │ %.1e │ %.2f\n" n_sites e_ex e_orth abs(e_orth-e_ex) e_proj abs(e_proj-e_ex) viol na_proj
end
