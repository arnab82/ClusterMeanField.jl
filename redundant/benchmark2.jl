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

# ── ADMM loop ─────────────────────────────────────────────────────────────────
function run_admm_loop(rsys, fspace; rho=0.5, alpha=1.0, maxiter=200)
    n_exp = n_orb(rsys.ints_expanded)
    na_tot = sum(f[1] for f in fspace)
    nb_tot = sum(f[2] for f in fspace)
    rdm1_exp = init_rdm(n_exp, na_tot, nb_tot)
    lambda = zeros(length(rsys.constraint_pairs))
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
        e_exp, rdm1_dict, rdm2_dict = cmf_ci(
            ints_mod, rsys.clusters_expanded, fspace, rdm1_exp;
            verbose=0, use_pyscf=false, maxiter_d1=30, tol_d1=1e-8)
        rdm1_exp = assemble_full_rdm(rsys.clusters_expanded, rdm1_dict)
        viols = [rdm1_exp.a[i,i]+rdm1_exp.b[i,i]-(rdm1_exp.a[j,j]+rdm1_exp.b[j,j])
                 for (i,j) in rsys.constraint_pairs]
        for k in eachindex(lambda); lambda[k] += alpha*rho*viols[k]; end
        maximum(abs, viols; init=0.0) < 1e-6 && break
    end
    max_viol = maximum(abs, [rdm1_exp.a[i,i]+rdm1_exp.b[i,i]-(rdm1_exp.a[j,j]+rdm1_exp.b[j,j])
                              for (i,j) in rsys.constraint_pairs]; init=0.0)
    e_exp, rdm1_exp, rdm1_dict, rdm2_dict, max_viol
end

# ── Build projected 1-RDM in original orbital space ───────────────────────────
# For each element (p_orig, q_orig): average over all pairs (p_copy, q_copy)
# that are copies of (p_orig, q_orig) and live in the same expanded cluster.
function project_rdm(rsys, n_orig, rdm1_exp)
    rdm1_orig = RDM1(n_orig)
    counts_a = zeros(n_orig, n_orig)
    counts_b = zeros(n_orig, n_orig)
    for ci in rsys.clusters_expanded
        for p_new in ci.orb_list
            p_orig = rsys.new_to_orig[p_new]
            for q_new in ci.orb_list
                q_orig = rsys.new_to_orig[q_new]
                rdm1_orig.a[p_orig, q_orig] += rdm1_exp.a[p_new, q_new]
                rdm1_orig.b[p_orig, q_orig] += rdm1_exp.b[p_new, q_new]
                counts_a[p_orig, q_orig] += 1
                counts_b[p_orig, q_orig] += 1
            end
        end
    end
    # Divide by count (averaging when boundary orbital appears in multiple clusters)
    for i in 1:n_orig, j in 1:n_orig
        if counts_a[i,j] > 0; rdm1_orig.a[i,j] /= counts_a[i,j]; end
        if counts_b[i,j] > 0; rdm1_orig.b[i,j] /= counts_b[i,j]; end
    end
    rdm1_orig
end

# ── Main comparison ─────────────────────────────────────────────────────────
println()
println("  n │   Exact    │  CMF-orth  │   Δ-orth   │  Redund    │   Δ-redund │  viol")
println("────┼────────────┼────────────┼────────────┼────────────┼────────────┼──────")

for n_sites in [4, 6, 8, 10]
    na = nb = n_sites÷2
    ints  = tb(n_sites)
    e_exact = exact_gs(ints, na, nb)

    # ── Orthogonal CMF: pairs ──────────────────────────────────────────────────
    c_orth = [MOCluster(i,[2i-1,2i]) for i in 1:na]
    fs_orth = [(1,1) for _ in 1:na]
    e_orth, _, _ = cmf_ci(ints, c_orth, fs_orth, init_rdm(n_sites,na,nb);
                           verbose=0, use_pyscf=false, maxiter_d1=30, tol_d1=1e-8)

    # ── Redundant CMF: two large overlapping clusters, split at middle ─────────
    mid   = n_sites÷2
    c_ov  = [MOCluster(1, collect(1:mid+1)), MOCluster(2, collect(mid:n_sites))]
    na_l  = (na+1)÷2;  nb_l = (nb+1)÷2
    fs_ov = [(na_l, nb_l), (na-na_l, nb-nb_l)]
    rsys  = build_redundant_system(ints, c_ov)
    _, rdm1_exp, _, _, max_viol = run_admm_loop(rsys, fs_ov; rho=0.5, alpha=1.0)

    # Project back and compute energy
    rdm1_proj = project_rdm(rsys, n_sites, rdm1_exp)
    # For h2=0, E = Tr[h1 * (gamma_a + gamma_b)]
    e_proj = tr(ints.h1 * (rdm1_proj.a + rdm1_proj.b))

    @printf(" %2d │ %10.6f │ %10.6f │ %10.2e │ %10.6f │ %10.2e │ %.1e\n",
            n_sites, e_exact, e_orth, abs(e_orth-e_exact),
            e_proj, abs(e_proj-e_exact), max_viol)
end
println()
