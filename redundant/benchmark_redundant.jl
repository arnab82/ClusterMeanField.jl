"""
benchmark_redundant.jl

Compare on a tight-binding chain:
  1. Exact energy (full diagonalisation)
  2. Standard CMF with orthogonal clusters
  3. Redundant CMF with overlapping clusters

System: N-site tight-binding chain, half-filling, no interactions (h2=0).
This lets us compute the exact answer trivially (sum of N/2 lowest HF eigenvalues)
and isolates the effect of the cluster partitioning.

For the orthogonal CMF the "natural" partition for a chain is easy:
  6-site: [(1,2),(3,4),(5,6)]  — no bond is cut
For the redundant CMF we try:
  6-site: [(1,2,3),(2,3,4),(3,4,5),(4,5,6)]  etc.  — deliberately staggered

We focus on the case where orthogonal CMF MUST cut a bond:
  5-site chain: clusters [(1,2),(3,4,5)] cuts bond 2-3
  vs. overlapping: [(1,2,3),(3,4,5)] — orbital 3 shared
"""

using ClusterMeanField
using QCBase
using InCoreIntegrals
using RDM
using LinearAlgebra
using Printf

# ── Helper: tight-binding chain integrals ─────────────────────────────────────
function tb_chain(n; t=1.0)
    h1 = zeros(n, n)
    for i in 1:n-1
        h1[i, i+1] = h1[i+1, i] = -t
    end
    h2 = zeros(n, n, n, n)
    return InCoreInts(0.0, h1, h2)
end

# ── Helper: exact GS energy (non-interacting → sum of lowest N_el HF levels) ──
function exact_energy(ints, n_alpha, n_beta)
    vals = sort(eigvals(Symmetric(ints.h1)))
    return sum(vals[1:n_alpha]) + sum(vals[1:n_beta])
end

# ── Helper: initial RDM1 (uniform occupancy) ──────────────────────────────────
function uniform_rdm1(norb, n_alpha, n_beta)
    d = RDM1(norb)
    fill!(d.a, 0.0); fill!(d.b, 0.0)
    for i in 1:norb
        d.a[i, i] = n_alpha / norb
        d.b[i, i] = n_beta  / norb
    end
    return d
end

# ── Benchmark ─────────────────────────────────────────────────────────────────
function run_benchmark(n_sites; t=1.0, n_alpha=nothing, n_beta=nothing)
    n_alpha = isnothing(n_alpha) ? n_sites ÷ 2 : n_alpha
    n_beta  = isnothing(n_beta)  ? n_sites ÷ 2 : n_beta

    ints = tb_chain(n_sites; t=t)
    e_exact = exact_energy(ints, n_alpha, n_beta)
    rdm1_0  = uniform_rdm1(n_sites, n_alpha, n_beta)

    @printf("\n═══════════════════════════════════════════════════════\n")
    @printf(" %d-site tight-binding chain, %dα+%dβ electrons\n", n_sites, n_alpha, n_beta)
    @printf(" Exact energy: %.8f\n", e_exact)
    @printf("═══════════════════════════════════════════════════════\n")

    results = Dict{String, Float64}()

    # ── 1. Orthogonal CMF with pairs of 2 ─────────────────────────────────────
    # For odd sites the last cluster is size 1 or 3; for even sites all size 2.
    half = n_sites ÷ 2
    orth_ranges = [((2i-1):(2i)) for i in 1:half]
    if n_sites % 2 == 1
        push!(orth_ranges, (n_sites:n_sites))
    end
    c_orth = [MOCluster(i, collect(r)) for (i, r) in enumerate(orth_ranges)]
    # fspace: distribute electrons as evenly as possible
    fs_orth = [(1, 1) for _ in c_orth]
    if n_sites % 2 == 1
        fs_orth[end] = (0, 0)   # last singleton is empty (electrons at beginning)
    end
    # adjust if n_alpha != n_beta or odd total
    # for simplicity, just use 1α+1β per 2-orbital cluster
    try
        e_orth, _, _ = cmf_ci(ints, c_orth, fs_orth, rdm1_0;
                                maxiter_d1=30, tol_d1=1e-8, verbose=0, use_pyscf=false)
        results["CMF-orth (pairs)"] = e_orth
        @printf(" CMF orthogonal (pairs of 2)  : %.8f   err=%.2e\n", e_orth, abs(e_orth - e_exact))
    catch ex
        @printf(" CMF orthogonal FAILED: %s\n", ex)
    end

    # ── 2. Redundant CMF with overlap=1 ──────────────────────────────────────
    # Build overlapping clusters: each neighbouring pair (i, i+1, i+2) with stride 2
    overlap_orbs = [[i, i+1] for i in 1:2:n_sites-1]
    if n_sites % 2 == 1
        push!(overlap_orbs, [n_sites-1, n_sites])
    end
    # Stagger: cluster k spans [2k-1, 2k, 2k+1] (overlap with next)
    # Simplest: every cluster is just a bond, but clusters share a site
    # For 5-site: [(1,2,3), (3,4,5)]  — orbital 3 shared
    # For 6-site: [(1,2,3), (3,4,5), (5,6)] — orbs 3,5 shared
    function staggered_overlapping(n)
        clusters = MOCluster[]
        idx = 1
        start = 1
        while start <= n
            stop = min(start + 2, n)
            push!(clusters, MOCluster(idx, collect(start:stop)))
            idx += 1
            start += 2
        end
        return clusters
    end
    c_over = staggered_overlapping(n_sites)
    fs_over = [(1, 1) for _ in c_over]
    if n_sites % 2 == 1
        fs_over[end] = (1, 0)
    end

    @printf("\n Overlapping clusters: ")
    for ci in c_over; @printf(" [%s]", join(ci.orb_list,",")); end
    println()

    try
        e_proj, e_exp, _, _, _ = redundant_cmf_ci(
            ints, c_over, fs_over, rdm1_0;
            rho=0.5, rho_max=100.0, rho_scale=1.5,
            maxiter_outer=50, constraint_tol=1e-6,
            maxiter_d1=20, tol_d1=1e-7,
            verbose=1, use_pyscf=false
        )
        results["Redundant CMF (overlap=1)"] = e_proj
        @printf(" Redundant CMF (overlap=1)    : %.8f   err=%.2e\n", e_proj, abs(e_proj - e_exact))
    catch ex
        @printf(" Redundant CMF FAILED: %s\n", ex)
        rethrow(ex)
    end

    @printf("\n Summary:\n")
    @printf("  Exact                       : %.8f\n", e_exact)
    for (name, e) in results
        @printf("  %-32s: %.8f  (Δ=%.2e)\n", name, e, abs(e - e_exact))
    end

    return e_exact, results
end

# ── Run ───────────────────────────────────────────────────────────────────────
run_benchmark(6)
run_benchmark(8)
