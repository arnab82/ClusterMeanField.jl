using ClusterMeanField
using Test

@testset "ClusterMeanField.jl" begin
    include("test_cmf.jl")
    include("test_savg.jl")
    include("test_gd.jl")
    include("test_hessian.jl")
    include("test_sci_vs_fci.jl")
end
