using QCBase
using ClusterMeanField
using ActiveSpaceSolvers
using RDM
using InCoreIntegrals
using JLD2
using NPZ
# Load integrals
h0= npzread("h0.npy")
h1= npzread("h1.npy")
h2= npzread("h2.npy")
ints = InCoreInts(h0, h1, h2)
clusters = [(1:3), (4:6)]
init_fspace = [(2, 1), (2, 1)]

clusters = [MOCluster(i, collect(clusters[i])) for i = 1:length(clusters)]
display(clusters)

rdm1 = RDM1(n_orb(ints))

sol = solve(ints, FCIAnsatz(6, 4, 2), SolverSettings())
display(sol)


f1 = cmf_ci(ints, clusters, init_fspace, rdm1,
    verbose=1, sequential=false)

ansatze = [FCIAnsatz(3, 2, 1), FCIAnsatz(3, 2, 1)]
e_cmf, U_n, d1_n = ClusterMeanField.cmf_oo_newton(ints, clusters, init_fspace, ansatze, rdm1, maxiter_oo=400,
                                    tol_oo=1e-6,
                                    tol_d1=1e-9,
                                    tol_ci=1e-11,
                                    verbose=4,
                                    zero_intra_rots=true,
                                    sequential=true)
ints= orbital_rotation(ints,U_n)
d1_n= orbital_rotation(d1_n,U_n)
@save "test_h6_cmf.jld2" e_cmf U_n d1_n clusters init_fspace ansatze ints