"""
test_redundant_cmf.jl

Sanity-check redundant CMF on the 3-orbital tight-binding chain from the notes:

  H = a1†a2 + a2†a3 + h.c.     (2 electrons, N=3 orbitals)

Exact ground-state energy: -√2 ≈ -1.4142...

Orthogonal CMF with clusters [(1,2),(3)] and [(1),(2,3)] already works.
The hard case is clusters [(1,2),(2,3)] — orbital 2 is shared — which is
what redundant_cmf_ci is designed to handle.
"""

using Test
using LinearAlgebra
using ClusterMeanField
using QCBase
using InCoreIntegrals
using RDM

# ── Build 3-orbital tight-binding Hamiltonian ─────────────────────────────────
function h3_chain_ints(; t=1.0)
    h1 = zeros(3, 3)
    h1[1, 2] = h1[2, 1] = -t
    h1[2, 3] = h1[3, 2] = -t
    h2 = zeros(3, 3, 3, 3)
    return InCoreInts(0.0, h1, h2)
end

function h3_exact_gs(ints)
    # Build full Hamiltonian matrix for 2-electron system: α on i, β on j
    # states: |1α,1β⟩, |1α,2β⟩, |1α,3β⟩, |2α,1β⟩, |2α,2β⟩, |2α,3β⟩, |3α,1β⟩, |3α,2β⟩, |3α,3β⟩
    # For a quadratic Hamiltonian, the 2-electron GS energy = sum of lowest 2 HF eigenvalues
    vals = sort(eigvals(Symmetric(ints.h1)))
    return vals[1] + vals[2]
end

# ── Tests ──────────────────────────────────────────────────────────────────────
@testset "Redundant CMF: 3-orbital chain" begin
    ints = h3_chain_ints()
    e_exact = h3_exact_gs(ints)
    @printf "Exact GS energy: %.8f\n" e_exact

    fspace = [(1, 1), (0, 0)]  # cluster 1 gets both electrons, cluster 2 vacuum
    # (With redundant CMF the electron assignment is approximate — adjust if needed)

    # ── Test 1: build_redundant_system for overlapping clusters [(1,2),(2,3)] ──
    c_overlap = [MOCluster(1, [1, 2]), MOCluster(2, [2, 3])]
    rsys = build_redundant_system(ints, c_overlap)

    @testset "build_redundant_system" begin
        # Should have 4 orbitals (1, 2a, 2b, 3)
        @test n_orb(rsys.ints_expanded) == 4
        # Should have exactly 1 constraint pair: the two copies of orbital 2
        @test length(rsys.constraint_pairs) == 1
        # Expanded clusters should be disjoint
        all_orbs = vcat([ci.orb_list for ci in rsys.clusters_expanded]...)
        @test length(all_orbs) == length(unique(all_orbs))
        # Intra-cluster h1 values should match original
        # Cluster 1 has new orbs [1, 2a] → h1[1,2a] should equal h1_orig[1,2] = -1
        ci1 = rsys.clusters_expanded[1]
        @test rsys.ints_expanded.h1[ci1.orb_list[1], ci1.orb_list[2]] ≈ ints.h1[1, 2]
        # Cluster 2 has new orbs [2b, 3] → h1[2b,3] should equal h1_orig[2,3] = -1
        ci2 = rsys.clusters_expanded[2]
        @test rsys.ints_expanded.h1[ci2.orb_list[1], ci2.orb_list[2]] ≈ ints.h1[2, 3]
        # No hopping between the two copies of orbital 2
        i, j = rsys.constraint_pairs[1]
        @test rsys.ints_expanded.h1[i, j] ≈ 0.0
    end

    # ── Test 2: make_overlapping_clusters helper ───────────────────────────────
    @testset "make_overlapping_clusters" begin
        c = make_overlapping_clusters([1:2, 3:4, 5:6]; overlap=1)
        @test length(c) == 3
        @test 2 in c[2].orb_list   # cluster 2 should contain the right boundary
        @test 5 in c[2].orb_list   # cluster 2 should contain the left boundary of 3
    end

    # ── Test 3: redundant_cmf_ci on 3-orbital chain (1α + 1β electrons) ───────
    @testset "redundant_cmf_ci 3-orb chain" begin
        # fspace: cluster 1 gets 1α+1β, cluster 2 gets 0α+0β
        # Orbital 2 is shared → 1 constraint pair
        fspace_test = [(1, 1), (0, 0)]
        rdm1_init = RDM1(3)
        rdm1_init.a[1, 1] = 0.5; rdm1_init.a[2, 2] = 0.5
        rdm1_init.b[1, 1] = 0.5; rdm1_init.b[2, 2] = 0.5

        e_proj, e_exp, rdm1_o, rdm1_e, rsys2 = redundant_cmf_ci(
            ints, c_overlap, fspace_test, rdm1_init;
            rho=1.0, rho_max=50.0, rho_scale=1.5,
            maxiter_outer=40, constraint_tol=1e-5,
            maxiter_d1=20, tol_d1=1e-6,
            verbose=2, use_pyscf=false
        )

        @printf "Redundant CMF projected energy: %.8f\n" e_proj
        @printf "Exact energy:                   %.8f\n" e_exact

        # Constraint should be approximately satisfied
        max_viol, _ = ClusterMeanField.constraint_violation(rdm1_e, rsys2.constraint_pairs)
        @test max_viol < 1e-4

        # Energy should be reasonable (≤ exact is impossible for a mean-field, should be ≥)
        # but should be within some tolerance of exact for this simple system
        @test e_proj > e_exact - 0.01   # no lower than exact
    end
end
