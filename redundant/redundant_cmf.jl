"""
    redundant_cmf.jl

Cluster mean-field for non-orthogonally-partitioned systems via orbital duplication.

The idea: given clusters that share "boundary" orbitals, we cannot run standard CMF
directly because the orbital lists overlap. Instead:

  1. Duplicate each boundary orbital — one copy per cluster it belongs to.
  2. Build an expanded Hamiltonian where all clusters are disjoint.
  3. Enforce consistency between copies using an augmented Lagrangian (ADMM):
       L = E_CMF + Σ_k λ_k (γ_i - γ_j) + (ρ/2)(γ_i - γ_j)²
     which adds an effective one-body shift to each copy in h1.
  4. After convergence, project back to the original orbital space.

Reference / motivation: "Redundant CMF" described in the strongcorrelation notes.
"""



# ──────────────────────────────────────────────────────────────────────────────
# Data structure returned by build_redundant_system
# ──────────────────────────────────────────────────────────────────────────────

"""
    RedundantSystem{T}

Holds the expanded-orbital-space representation of an overlapping-cluster problem.

Fields:
- `ints_expanded`     : InCoreInts on the N' > N expanded orbital space
- `clusters_expanded` : disjoint MOClusters on the expanded space
- `constraint_pairs`  : list of (i,j) new-orbital index pairs that are copies of the same original orbital
- `new_to_orig`       : new_orbital_index → original_orbital_index
- `orig_to_new`       : original_orbital_index → list of new-orbital indices (copies)
"""
struct RedundantSystem{T}
    ints_expanded    :: InCoreInts{T}
    clusters_expanded:: Vector{MOCluster}
    constraint_pairs :: Vector{Tuple{Int,Int}}
    new_to_orig      :: Vector{Int}
    orig_to_new      :: Dict{Int,Vector{Int}}
end


# ──────────────────────────────────────────────────────────────────────────────
# Building the expanded system
# ──────────────────────────────────────────────────────────────────────────────

"""
    build_redundant_system(ints::InCoreInts{T}, clusters::Vector{MOCluster}) -> RedundantSystem{T}

Given a set of (possibly overlapping) clusters, construct the equivalent disjoint
expanded system by duplicating every boundary orbital.

Hamiltonian distribution rule:
- h1[p,q] within the same cluster → h1[p_copy, q_copy] for that cluster's copies
- h2[p,q,r,s] within the same cluster → h2 entry for those copies
- Inter-cluster h2 blocks are also filled (needed for CMF mean-field embedding)
- No hopping is added between distinct copies of the same orbital (that is the whole point)
"""
function build_redundant_system(ints::InCoreInts{T}, clusters::Vector{MOCluster}) where T

    # ── Step 1: which clusters does each original orbital belong to? ───────────
    orb_to_clusters = Dict{Int, Vector{Int}}()
    for ci in clusters
        for p in ci.orb_list
            push!(get!(orb_to_clusters, p, Int[]), ci.idx)
        end
    end

    # ── Step 2: assign new orbital indices ────────────────────────────────────
    # Layout: non-boundary orbitals first (keeping rough ordering), then copies.
    new_to_orig  = Int[]
    new_to_clust = Int[]
    oc_to_new    = Dict{Tuple{Int,Int}, Int}()   # (orig_orb, cluster_idx) → new_idx
    new_orbs_per_cluster = [Int[] for _ in clusters]

    new_idx = 0
    for ci in clusters
        for p in ci.orb_list
            new_idx += 1
            oc_to_new[(p, ci.idx)] = new_idx
            push!(new_to_orig, p)
            push!(new_to_clust, ci.idx)
            push!(new_orbs_per_cluster[ci.idx], new_idx)
        end
    end

    n_new = new_idx

    # ── Step 3: build orig_to_new (for constraint detection) ─────────────────
    orig_to_new = Dict{Int, Vector{Int}}()
    for (new_i, orig_i) in enumerate(new_to_orig)
        push!(get!(orig_to_new, orig_i, Int[]), new_i)
    end

    # ── Step 4: disjoint expanded clusters ────────────────────────────────────
    clusters_expanded = [MOCluster(ci.idx, new_orbs_per_cluster[ci.idx]) for ci in clusters]

    # ── Step 5: build h1 for expanded space ───────────────────────────────────
    # Only intra-cluster blocks are filled with the original integrals.
    # Inter-cluster 1-electron coupling is zero in the expanded space
    # (the mean-field embedding handles it via h2 below).
    h1_new = zeros(T, n_new, n_new)
    for ci in clusters_expanded
        for p_new in ci.orb_list
            p_orig = new_to_orig[p_new]
            for q_new in ci.orb_list
                q_orig = new_to_orig[q_new]
                h1_new[p_new, q_new] = ints.h1[p_orig, q_orig]
            end
        end
    end

    # ── Step 6: build h2 for expanded space ───────────────────────────────────
    # Fill all (cluster_I × cluster_I) and (cluster_I × cluster_J) blocks
    # so that CMF mean-field embedding has access to inter-cluster Coulomb/exchange.
    # The integral value is taken from the original system using the orig-orbital indices.
    h2_new = zeros(T, n_new, n_new, n_new, n_new)
    for ci in clusters_expanded
        for cj in clusters_expanded
            for p_new in ci.orb_list, q_new in ci.orb_list
                p_orig = new_to_orig[p_new]
                q_orig = new_to_orig[q_new]
                for r_new in cj.orb_list, s_new in cj.orb_list
                    r_orig = new_to_orig[r_new]
                    s_orig = new_to_orig[s_new]
                    h2_new[p_new, q_new, r_new, s_new] = ints.h2[p_orig, q_orig, r_orig, s_orig]
                end
            end
        end
    end

    # ── Step 7: collect constraint pairs ──────────────────────────────────────
    constraint_pairs = Tuple{Int,Int}[]
    for (p_orig, copies) in orig_to_new
        if length(copies) > 1
            sort!(copies)
            for i in 1:length(copies)-1, j in i+1:length(copies)
                push!(constraint_pairs, (copies[i], copies[j]))
            end
        end
    end

    ints_expanded = InCoreInts(ints.h0, h1_new, h2_new)

    return RedundantSystem{T}(ints_expanded, clusters_expanded,
                               constraint_pairs, new_to_orig, orig_to_new)
end


# ──────────────────────────────────────────────────────────────────────────────
# Constraint enforcement helpers
# ──────────────────────────────────────────────────────────────────────────────

"""
    apply_constraint_penalties!(ints_mod, rdm1_exp, constraint_pairs, lambda, rho)

Add augmented-Lagrangian penalty terms to the diagonal of h1 for each constraint pair.

For the constraint γ_i = γ_j (total spin-summed occupancy), the augmented Lagrangian adds:
  h1[i,i] += (λ_k + ρ·Δ_k) / 2      for each spin
  h1[j,j] -= (λ_k + ρ·Δ_k) / 2      for each spin
where Δ_k = γ_i - γ_j.

The /2 distributes the shift equally across α and β spins.
"""
function apply_constraint_penalties!(ints_mod::InCoreInts{T},
                                      rdm1_exp::RDM1{T},
                                      constraint_pairs::Vector{Tuple{Int,Int}},
                                      lambda::Vector{T},
                                      rho::T) where T
    for (k, (i, j)) in enumerate(constraint_pairs)
        gamma_i = rdm1_exp.a[i, i] + rdm1_exp.b[i, i]
        gamma_j = rdm1_exp.a[j, j] + rdm1_exp.b[j, j]
        delta   = gamma_i - gamma_j
        shift   = (lambda[k] + rho * delta) / 2
        ints_mod.h1[i, i] += shift
        ints_mod.h1[j, j] -= shift
    end
end

"""
    constraint_violation(rdm1_exp, constraint_pairs) -> max_viol, violations

Return the maximum and per-pair constraint violations |γ_i - γ_j|.
"""
function constraint_violation(rdm1_exp::RDM1, constraint_pairs::Vector{Tuple{Int,Int}})
    violations = zeros(length(constraint_pairs))
    for (k, (i, j)) in enumerate(constraint_pairs)
        gamma_i = rdm1_exp.a[i, i] + rdm1_exp.b[i, i]
        gamma_j = rdm1_exp.a[j, j] + rdm1_exp.b[j, j]
        violations[k] = gamma_i - gamma_j
    end
    return maximum(abs, violations; init=0.0), violations
end


# ──────────────────────────────────────────────────────────────────────────────
# Main redundant CMF-CI
# ──────────────────────────────────────────────────────────────────────────────

"""
    redundant_cmf_ci(ints, clusters, fspace, in_rdm1;
        rho             = 1.0,
        rho_max         = 200.0,
        rho_scale       = 2.0,
        maxiter_outer   = 30,
        constraint_tol  = 1e-6,
        verbose         = 1,
        kwargs...
    )

Run CMF-CI for a system where `clusters` may share boundary orbitals.

Algorithm (ADMM / augmented Lagrangian):
  Outer loop:
    1. Add penalty terms λ_k + ρ·Δ_k to h1 of each constraint pair.
    2. Run standard cmf_ci on the expanded disjoint system.
    3. Update Lagrange multipliers: λ_k ← λ_k + ρ·Δ_k.
    4. Increase ρ (penalty parameter).
  Stop when max |Δ_k| < constraint_tol.

Arguments:
- `ints`           : original InCoreInts (N orbitals)
- `clusters`       : MOClusters that may overlap
- `fspace`         : electron counts per original cluster (passed directly to expanded clusters)
- `in_rdm1`        : initial RDM1 guess (in original N-orbital space)
- `rho`            : initial penalty parameter
- `rho_max`        : maximum penalty (caps runaway growth)
- `rho_scale`      : multiplicative increase per outer iteration
- `maxiter_outer`  : outer (Lagrangian) iterations
- `constraint_tol` : convergence criterion on max |γ_i - γ_j|
- `verbose`        : 0=silent, 1=outer summary, 2=inner CMF output
- `kwargs`         : forwarded to cmf_ci (maxiter_d1, maxiter_ci, tol_d1, etc.)

Returns:
- `e_projected`       : energy evaluated in the original space using averaged RDMs
- `e_expanded`        : last CMF energy in the expanded space
- `rdm1_orig`         : 1-RDM projected back to original N orbitals (averaged over copies)
- `rdm1_expanded`     : 1-RDM in the N'-orbital expanded space
- `rsys`              : RedundantSystem struct (for inspection / debugging)
"""
function redundant_cmf_ci(ints::InCoreInts{T},
                           clusters::Vector{MOCluster},
                           fspace,
                           in_rdm1::RDM1{T};
                           rho            = 1.0,
                           rho_max        = 200.0,
                           rho_scale      = 2.0,
                           maxiter_outer  = 30,
                           constraint_tol = 1e-6,
                           verbose        = 1,
                           kwargs...) where T

    # ── Build expanded system ─────────────────────────────────────────────────
    rsys = build_redundant_system(ints, clusters)
    n_new = n_orb(rsys.ints_expanded)
    n_pairs = length(rsys.constraint_pairs)

    if verbose > 0
        @printf("\n Redundant CMF-CI\n")
        @printf("  Original orbitals : %d\n", n_orb(ints))
        @printf("  Expanded orbitals : %d\n", n_new)
        @printf("  Constraint pairs  : %d\n", n_pairs)
        @printf("  Clusters (expanded): ")
        for ci in rsys.clusters_expanded
            @printf(" [%s]", join(ci.orb_list, ","))
        end
        println()
        if n_pairs > 0
            println("  Constraint pairs (new-orbital indices):")
            for (i, j) in rsys.constraint_pairs
                @printf("   (%d,%d)  [orig orb %d]\n", i, j, rsys.new_to_orig[i])
            end
        end
        println()
    end

    # ── Initialise expanded RDM1 from the original-space guess ────────────────
    rdm1_exp = RDM1(n_new)
    for p_new in 1:n_new
        p_orig = rsys.new_to_orig[p_new]
        rdm1_exp.a[p_new, p_new] = in_rdm1.a[p_orig, p_orig]
        rdm1_exp.b[p_new, p_new] = in_rdm1.b[p_orig, p_orig]
    end
    # off-diagonal: copy from original for same-cluster pairs
    for ci in rsys.clusters_expanded
        for p_new in ci.orb_list, q_new in ci.orb_list
            p_orig = rsys.new_to_orig[p_new]
            q_orig = rsys.new_to_orig[q_new]
            rdm1_exp.a[p_new, q_new] = in_rdm1.a[p_orig, q_orig]
            rdm1_exp.b[p_new, q_new] = in_rdm1.b[p_orig, q_orig]
        end
    end

    # ── Augmented Lagrangian state ────────────────────────────────────────────
    lambda     = zeros(T, n_pairs)
    rho_curr   = T(rho)
    e_expanded = T(0)

    # Declare outside loop so they are accessible after the loop ends
    rdm1_dict  = Dict{Integer, RDM1{T}}()
    rdm2_dict  = Dict{Integer, RDM2{T}}()

    if verbose > 0
        @printf(" %5s  %14s  %10s  %10s  %8s\n",
                "Iter", "E (expanded)", "ΔE", "Constr viol", "ρ")
    end

    e_prev = T(0)
    for outer_iter in 1:maxiter_outer

        # ── Apply penalty to a copy of the integrals ─────────────────────────
        ints_mod = deepcopy(rsys.ints_expanded)
        apply_constraint_penalties!(ints_mod, rdm1_exp, rsys.constraint_pairs, lambda, rho_curr)

        # ── Standard CMF-CI on the expanded disjoint system ──────────────────
        inner_verbose = verbose > 1 ? verbose - 1 : 0
        e_expanded, rdm1_dict, rdm2_dict = cmf_ci(
            ints_mod, rsys.clusters_expanded, fspace, rdm1_exp;
            verbose = inner_verbose, kwargs...)

        rdm1_exp = assemble_full_rdm(rsys.clusters_expanded, rdm1_dict)

        # ── Compute constraint violation ──────────────────────────────────────
        max_viol, violations = constraint_violation(rdm1_exp, rsys.constraint_pairs)

        # ── Augmented Lagrangian multiplier update ────────────────────────────
        for k in 1:n_pairs
            lambda[k] += rho_curr * violations[k]
        end
        rho_curr = min(rho_curr * T(rho_scale), T(rho_max))

        e_err = e_expanded - e_prev
        e_prev = e_expanded

        if verbose > 0
            @printf(" %5d  %14.8f  %10.3e  %10.3e  %8.2f\n",
                    outer_iter, e_expanded, e_err, max_viol, rho_curr)
        end

        if max_viol < constraint_tol
            verbose > 0 && println("\n Redundant CMF-CI converged (constraint tol reached).")
            break
        end
    end

    # ── Project back to original orbital space ────────────────────────────────
    # Average the densities of all copies of each original orbital
    rdm1_orig = RDM1(n_orb(ints))
    for (p_orig, copies) in rsys.orig_to_new
        # diagonal
        rdm1_orig.a[p_orig, p_orig] = sum(rdm1_exp.a[c, c] for c in copies) / length(copies)
        rdm1_orig.b[p_orig, p_orig] = sum(rdm1_exp.b[c, c] for c in copies) / length(copies)
    end
    # off-diagonal: take from the copy that belongs to each original cluster
    for ci in clusters
        for p_new in rsys.clusters_expanded[ci.idx].orb_list
            p_orig = rsys.new_to_orig[p_new]
            for q_new in rsys.clusters_expanded[ci.idx].orb_list
                q_orig = rsys.new_to_orig[q_new]
                rdm1_orig.a[p_orig, q_orig] = rdm1_exp.a[p_new, q_new]
                rdm1_orig.b[p_orig, q_orig] = rdm1_exp.b[p_new, q_new]
            end
        end
    end

    # ── Projected energy: build rdm dicts in original space and evaluate ──────
    # Reconstruct rdm1_dict and rdm2_dict for original clusters, then use
    # the original integrals to compute an unbiased energy estimate.
    rdm1_dict_orig = Dict{Integer, RDM1{T}}()
    rdm2_dict_orig = Dict{Integer, RDM2{T}}()
    for ci in clusters
        ci_exp = rsys.clusters_expanded[ci.idx]
        # local 1-RDM for this cluster in original orbital indexing
        no = length(ci)
        d1a = zeros(T, no, no)
        d1b = zeros(T, no, no)
        for (li, p_new) in enumerate(ci_exp.orb_list), (lj, q_new) in enumerate(ci_exp.orb_list)
            d1a[li, lj] = rdm1_exp.a[p_new, q_new]
            d1b[li, lj] = rdm1_exp.b[p_new, q_new]
        end
        rdm1_dict_orig[ci.idx] = RDM1(d1a, d1b)
        rdm2_dict_orig[ci.idx] = rdm2_dict[ci.idx]   # reuse expanded rdm2 (same local structure)
    end
    e_projected = compute_energy(ints, rdm1_dict_orig, rdm2_dict_orig, clusters)

    if verbose > 0
        @printf("\n  E (expanded, with penalty) = %14.8f\n", e_expanded)
        @printf("  E (projected, original)    = %14.8f\n\n", e_projected)
    end

    return e_projected, e_expanded, rdm1_orig, rdm1_exp, rsys
end


# ──────────────────────────────────────────────────────────────────────────────
# Convenience: build overlapping clusters from an original partition + overlap spec
# ──────────────────────────────────────────────────────────────────────────────

"""
    make_overlapping_clusters(n_orb, cluster_ranges; overlap=1) -> Vector{MOCluster}

Helper that takes a list of orbital ranges and adds `overlap` extra orbitals from the
*next* cluster's start to each cluster. Useful for creating simple 1D-chain partitions
with shared boundary orbitals.

Example (6 orbitals, 2 per cluster, 1 overlap):
  cluster_ranges = [1:2, 3:4, 5:6]
  → Cluster 1: [1,2,3], Cluster 2: [2,3,4,5], Cluster 3: [4,5,6]
  (orbital 2-3 shared between clusters 1 and 2; orbital 4-5 shared between 2 and 3)
"""
function make_overlapping_clusters(cluster_ranges::Vector{<:AbstractRange}; overlap::Int=1)
    n_clusters = length(cluster_ranges)
    clusters = MOCluster[]
    for (idx, rng) in enumerate(cluster_ranges)
        orb_list = collect(rng)
        # add overlap orbitals from next cluster
        if idx < n_clusters
            next_rng = cluster_ranges[idx + 1]
            for extra in Iterators.take(next_rng, overlap)
                push!(orb_list, extra)
            end
        end
        # add overlap orbitals from previous cluster
        if idx > 1
            prev_rng = cluster_ranges[idx - 1]
            for extra in Iterators.take(Iterators.reverse(prev_rng), overlap)
                pushfirst!(orb_list, extra)
            end
        end
        unique!(sort!(orb_list))
        push!(clusters, MOCluster(idx, orb_list))
    end
    return clusters
end
