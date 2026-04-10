"""
Compare CMF-CI using FCI vs selected-CI (SCI) solvers.

Strategy: use the converged FCI solution as a fixed mean-field embedding
and run ONE cmf_ci_iteration with FCI and SCI on the SAME integrals.
This avoids the "different CMF stationary points" ambiguity and directly
tests that SCI returns the correct cluster wavefunctions and 1/2-RDMs.

System: H8 / sto-3g, 2 clusters × 4 orbs (2α,2β) per cluster
        FCI dim per cluster: C(4,2)×C(4,2) = 36
"""

using QCBase
using RDM
using ClusterMeanField
using LinearAlgebra
using Printf
using Test
using InCoreIntegrals
using ActiveSpaceSolvers

# -----------------------------------------------------------------------
# Build H8 / sto-3g in Lowdin-localised basis
#   2 clusters × 4 orbitals, (2α,2β) electrons each
#   FCI dim per cluster: C(4,2)×C(4,2) = 36
# -----------------------------------------------------------------------
atoms = [Atom(i, "H", [i-1, 0, 0]) for i in 1:8]
mol   = Molecule(0, 1, atoms, "sto-3g")        # singlet, 8 electrons
mf    = ClusterMeanField.pyscf_do_scf(mol)
nbas  = size(mf.mo_coeff)[1]
ints  = ClusterMeanField.pyscf_build_ints(mol, mf.mo_coeff, zeros(nbas, nbas))

C   = mf.mo_coeff
Cl  = ClusterMeanField.localize(mf.mo_coeff, "lowdin", mf)
S   = ClusterMeanField.get_ovlp(mf)
U   = C' * S * Cl
ints = orbital_rotation(ints, U)

rdm_mf = C[:,1:4] * C[:,1:4]'
rdm1   = RDM1(rdm_mf, rdm_mf)

clusters    = [MOCluster(i, collect(r)) for (i,r) in enumerate([(1:4),(5:8)])]
init_fspace = [(2,2),(2,2)]

println("\n", "="^65)
println(" H8 / sto-3g  —  2 clusters × 4 orbs, (2α,2β) each")
println(" FCI dim per cluster: C(4,2)×C(4,2) = 36")
println("="^65)

# -----------------------------------------------------------------------
# Run full CMF-FCI to get converged mean-field density
# -----------------------------------------------------------------------
println("\n--- Full CMF-CI with FCI (converging to reference rdm1) ---")
e_fci, d1_fci_dict, d2_fci_dict = cmf_ci(ints, clusters, init_fspace, rdm1;
                                           verbose=1, sequential=false,
                                           tol_d1=1e-10)
rdm1_conv = ClusterMeanField.assemble_full_rdm(clusters, d1_fci_dict)
@printf(" E_FCI (converged) = %.12f\n\n", e_fci)

# -----------------------------------------------------------------------
# Single iteration: FCI vs SCI on the SAME converged rdm1
#   This directly tests the cluster solver, not the CMF optimizer.
# -----------------------------------------------------------------------
println("--- Single cmf_ci_iteration: FCI vs SCI on converged rdm1 ---")

e_iter_fci, _, _ = ClusterMeanField.cmf_ci_iteration(ints, clusters, rdm1_conv, init_fspace;
                                                      verbose=0, sci_thresh=nothing)

e_sci_results = Float64[]
thresholds = [1e-2, 1e-4, 1e-6, 1e-8]

@printf(" %-12s  %-18s  %-14s\n", "sci_thresh", "E_SCI (1 iter)", "|ΔE| vs FCI")
println(" ", "-"^50)
for thresh in thresholds
    e_s, _, _ = ClusterMeanField.cmf_ci_iteration(ints, clusters, rdm1_conv, init_fspace;
                                                   verbose=0, sci_thresh=thresh)
    push!(e_sci_results, e_s)
    @printf(" %-12.1e  %18.12f  %14.3e\n", thresh, e_s, abs(e_s - e_iter_fci))
end
@printf(" %-12s  %18.12f  %14s\n", "FCI (ref)", e_iter_fci, "-")

# -----------------------------------------------------------------------
# Full CMF with tight SCI — should converge to same FCI minimum
# -----------------------------------------------------------------------
println("\n--- Full CMF-CI with SCI(ε=1e-8) ---")
e_sci_full, _, _ = cmf_ci(ints, clusters, init_fspace, rdm1;
                            verbose=1, sequential=false,
                            tol_d1=1e-10, sci_thresh=1e-8)
@printf(" E_SCI full (ε=1e-8) = %.12f\n", e_sci_full)
@printf(" |E_SCI_full - E_FCI| = %.3e\n\n", abs(e_sci_full - e_fci))

# -----------------------------------------------------------------------
# Tests
# -----------------------------------------------------------------------
@testset "SCI vs FCI in CMF (H8/sto-3g)" begin
    # 1. On the SAME converged rdm1, tight SCI (1e-8) matches FCI to < 1e-8 Ha
    #    (tests that the solver + make_rdm12s path is correct)
    @test isapprox(e_sci_results[end], e_iter_fci, atol=1e-8)

    # 2. Loose SCI (1e-2) is still reasonably close to FCI on fixed integrals
    @test isapprox(e_sci_results[1], e_iter_fci, atol=1e-5)

    # 3. Full CMF with tight SCI converges to the same minimum as FCI
    @test isapprox(e_sci_full, e_fci, atol=1e-6)
end
