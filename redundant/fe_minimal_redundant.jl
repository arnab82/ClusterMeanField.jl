"""
fe_minimal_redundant.jl

Minimal active space test for the Fe mixed valence dimer.
Uses clusters 1 (Fe1, 11 orbs) and 3 (bridging ligand 1, 7 orbs) from
the full 43-orbital system, extracted via the CMF orbital integrals.

Tests:
  1. Standard CMF on the 2-cluster (18-orbital) minimal active space
  2. Redundant CMF with 1 shared orbital at the Fe1-ligand1 boundary

The spin states:
  Fe1: high-spin d5 → fspace (5,0) = 5α+0β within the cluster
  Ligand 1: closed-ish → fspace (3,3) = 3α+3β
  Total S_z = 5/2 per Fe, handled naturally by fspace

The ADMM constraint at the shared orbital enforces the same total density
in both copies (both α and β individually, since spin is tracked per orbital).
"""

using ClusterMeanField
using QCBase, InCoreIntegrals, RDM, LinearAlgebra, Printf, JLD2, ActiveSpaceSolvers

# ── Load integrals from JLD2 ──────────────────────────────────────────────────
jld2_path = joinpath(@__DIR__, "../../TPSCI-TM_data/mixed_valence_compounds/Fe_mixed_valenec/data_cmf_M10_Fe_dimer.jld2")
data = load(jld2_path)
ints_raw = data["ints"]
h0 = getfield(ints_raw, :h0)
h1 = getfield(ints_raw, :h1)
h2 = getfield(ints_raw, :h2)
ints_full = InCoreInts(h0, h1, h2)
println("Loaded 43-orbital integrals, E_nuc+core = $h0")

# ── Extract minimal active space: Fe1 (orbs 1-11) + ligand 1 (orbs 23-29) ─────
# Reindex: Fe1 orbs 1..11 → 1..11, ligand1 orbs 23..29 → 12..18
# Use collect() to force a contiguous copy (view into non-contiguous 43-orb tensor is slow)
orb_select = vcat(1:11, 23:29)
ints = InCoreInts(h0,
                  collect(h1[orb_select, orb_select]),
                  collect(h2[orb_select, orb_select, orb_select, orb_select]))
n = n_orb(ints)
println("Minimal active space: $n orbitals (Fe1 + ligand1)")

# Cluster definitions in the reindexed space
c_orth = [MOCluster(1, collect(1:11)),   # Fe1
          MOCluster(2, collect(12:18))]  # ligand1
fspace = [(5, 0), (3, 3)]  # 8α + 3β = 11 electrons total

na_tot = sum(f[1] for f in fspace)
nb_tot = sum(f[2] for f in fspace)
println("Electrons: $(na_tot)α + $(nb_tot)β (S_z = $(na_tot-nb_tot)/2)")

# Initial RDM1 (uniform occupancy)
d0 = RDM1(n)
for i in 1:n; d0.a[i,i] = na_tot/n; d0.b[i,i] = nb_tot/n; end

println()
println("═══════════════════════════════════════════════════════")
println(" Standard CMF-OO: Fe1 [{1..11}] + ligand1 [{12..18}]")
println("═══════════════════════════════════════════════════════")
ansatze = [FCIAnsatz(11, 5, 0), FCIAnsatz(7, 3, 3)]
@time e_orth, U_orth, d1_orth = ClusterMeanField.cmf_oo_newton(
    ints, c_orth, fspace, ansatze, d0;
    maxiter_oo=400, tol_oo=1e-6, tol_d1=1e-9, tol_ci=1e-11,
    step_trust_region=2.5, trust_region=true,
    verbose=1, use_pyscf=true, sequential=true)
@printf "  CMF-OO energy: %14.8f\n" e_orth
# Rotate integrals to CMF orbital basis for fair comparison
ints_cmf = orbital_rotation(ints, U_orth)

println()
println("═══════════════════════════════════════════════════════")
println(" Redundant CMF: scan shared ligand orbitals")
println("═══════════════════════════════════════════════════════")

# ADMM loop — initialize from CMF-OO density (d1_orth) for faster convergence
function admm_fe(rsys, fspace, d1_init; rho=0.5, alpha=1.0, maxiter=200, tol=1e-6)
    n_exp = n_orb(rsys.ints_expanded)
    rdm1_exp = RDM1(n_exp)
    for p in 1:n_exp
        p0 = rsys.new_to_orig[p]
        rdm1_exp.a[p,p] = d1_init.a[p0,p0]
        rdm1_exp.b[p,p] = d1_init.b[p0,p0]
    end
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
        e_exp, rdm1_dict, rdm2_dict = cmf_ci(ints_mod, rsys.clusters_expanded, fspace, rdm1_exp;
                                              verbose=0, use_pyscf=true, maxiter_d1=5, tol_d1=1e-6)
        rdm1_exp = assemble_full_rdm(rsys.clusters_expanded, rdm1_dict)
        viols = [rdm1_exp.a[i,i]+rdm1_exp.b[i,i]-(rdm1_exp.a[j,j]+rdm1_exp.b[j,j])
                 for (i,j) in rsys.constraint_pairs]
        for k in eachindex(lambda); lambda[k] += alpha*rho*viols[k]; end
        max_viol = maximum(abs, viols; init=0.0)
        max_viol < tol && (@printf "  Converged at iter %d: viol=%.2e\n" iter max_viol; break)
    end
    max_viol = maximum(abs, [rdm1_exp.a[i,i]+rdm1_exp.b[i,i]-(rdm1_exp.a[j,j]+rdm1_exp.b[j,j])
                              for (i,j) in rsys.constraint_pairs]; init=0.0)
    e_exp, rdm1_dict, rdm2_dict, rdm1_exp, max_viol
end

# Projected energy: non-overlapping sub-RDMs via compute_energy (handles full h2)
function proj_energy_molecular(ints, rsys, rdm1_dict, rdm2_dict)
    n = n_orb(ints)
    # Assign each orig orbital to first cluster that contains it
    orig_to_ci = Dict{Int,Int}()
    for ci in rsys.clusters_expanded
        for p_new in ci.orb_list; get!(orig_to_ci, rsys.new_to_orig[p_new], ci.idx); end
    end
    nonoverlap = [Int[] for _ in rsys.clusters_expanded]
    for p in 1:n; push!(nonoverlap[orig_to_ci[p]], p); end
    sort!.(nonoverlap)
    clusters_proj = [MOCluster(i, nonoverlap[i]) for i in eachindex(rsys.clusters_expanded)]

    rdm1_proj = Dict{Integer,RDM1{Float64}}()
    rdm2_proj = Dict{Integer,RDM2{Float64}}()
    for (ci_idx, ci_exp) in enumerate(rsys.clusters_expanded)
        owned = nonoverlap[ci_idx]; no = length(owned)
        lof = Dict(rsys.new_to_orig[p] => li for (li,p) in enumerate(ci_exp.orb_list))
        d1a=zeros(no,no); d1b=zeros(no,no)
        d2aa=zeros(no,no,no,no); d2bb=zeros(no,no,no,no); d2ab=zeros(no,no,no,no)
        for (li,p) in enumerate(owned), (lj,q) in enumerate(owned)
            d1a[li,lj]=rdm1_dict[ci_idx].a[lof[p],lof[q]]
            d1b[li,lj]=rdm1_dict[ci_idx].b[lof[p],lof[q]]
            for (lk,r) in enumerate(owned), (ll,s) in enumerate(owned)
                d2aa[li,lj,lk,ll]=rdm2_dict[ci_idx].aa[lof[p],lof[q],lof[r],lof[s]]
                d2bb[li,lj,lk,ll]=rdm2_dict[ci_idx].bb[lof[p],lof[q],lof[r],lof[s]]
                d2ab[li,lj,lk,ll]=rdm2_dict[ci_idx].ab[lof[p],lof[q],lof[r],lof[s]]
            end
        end
        rdm1_proj[ci_idx] = RDM1(d1a, d1b)
        rdm2_proj[ci_idx] = RDM2(d2aa, d2ab, d2bb)
    end
    compute_energy(ints, rdm1_proj, rdm2_proj, clusters_proj), clusters_proj, rdm1_proj
end

# Round CMF-OO occupancies to integer electrons for fspace of extended cluster
function occ_to_nel(d1, orbs)
    na = round(Int, sum(d1.a[i,i] for i in orbs))
    nb = round(Int, sum(d1.b[i,i] for i in orbs))
    (na, nb)
end

println()
@printf "  %-30s %14s %14s %8s %8s\n" "Cluster partition" "E_proj (Ha)" "ΔE_CMF (mHa)" "viol" "status"
@printf "  %-30s %14.8f %14s %8s %8s\n" "orth [{1-11},{12-18}]" e_orth "" "" "variational"

# ── Orthogonal CMF baselines with expanded cluster 1 ──────────────────────────
# Needed to isolate "redundant contribution" vs "bigger cluster contribution"
d0_18 = RDM1(n)
for i in 1:n; d0_18.a[i,i]=na_tot/n; d0_18.b[i,i]=nb_tot/n; end

for n_ext in [1, 2]
    c1_orbs = collect(1:(11+n_ext))
    c2_orbs = collect((12+n_ext):18)
    isempty(c2_orbs) && continue
    fs1 = occ_to_nel(d1_orth, c1_orbs)
    fs2 = occ_to_nel(d1_orth, c2_orbs)
    cs = [MOCluster(1, c1_orbs), MOCluster(2, c2_orbs)]
    label = "orth  {1-$(11+n_ext)},{$(12+n_ext)-18}"
    e_o, _, _ = cmf_ci(ints_cmf, cs, [fs1, fs2], d0_18;
                        verbose=0, use_pyscf=true, maxiter_d1=20, tol_d1=1e-8)
    @printf "  %-30s %14.8f %14.2f %8s %8s\n" label e_o 1000*(e_orth-e_o) "" "variational"
end

# ── Redundant CMF scan: share 1, 2 ligand orbitals ────────────────────────────
for n_shared in [1, 2]
    c1_orbs = collect(1:(11+n_shared))
    c2_orbs = collect(12:18)
    c_redund_i = [MOCluster(1, c1_orbs), MOCluster(2, c2_orbs)]
    fs_ext = occ_to_nel(d1_orth, c1_orbs)
    fspace_i = [fs_ext, (3, 3)]
    label = "redund {1-$(11+n_shared)},{12-18}"

    rsys_i = build_redundant_system(ints_cmf, c_redund_i)
    e_exp_i, rdm1_i, rdm2_i, rdm1_exp_i, viol_i = admm_fe(rsys_i, fspace_i, d1_orth;
        rho=0.5, alpha=1.0, maxiter=150, tol=1e-5)
    e_proj_i, _, _ = proj_energy_molecular(ints_cmf, rsys_i, rdm1_i, rdm2_i)
    status_i = viol_i < 2e-5 ? "conv" : "not-conv"
    @printf "  %-30s %14.8f %14.2f %8.1e %8s\n" label e_proj_i 1000*(e_orth-e_proj_i) viol_i status_i
end

println()
println("═══════════════════════════════════════════════════════")
println(" CMF-OO reference occupancies (d1_orth)")
println("═══════════════════════════════════════════════════════")
println("  Orb │  Fe1-cluster (1-11)           Lig-cluster (12-18)")
for i in 1:11
    @printf "  %3d │  γ_tot=%.3f  S_z=%+.3f\n" i d1_orth.a[i,i]+d1_orth.b[i,i] (d1_orth.a[i,i]-d1_orth.b[i,i])/2
end
for i in 12:18
    @printf "  %3d │                               γ_tot=%.3f  S_z=%+.3f\n" i d1_orth.a[i,i]+d1_orth.b[i,i] (d1_orth.a[i,i]-d1_orth.b[i,i])/2
end
