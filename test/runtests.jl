using EpidemicTrajectories
using Test
using Random
using StableRNGs: StableRNG
using StateDiagramsSVG: visualize_model, svg, tikz
using Statistics: mean, std, var
using Serialization: Serialization

# A test file NOT listed here silently does not run. Adding one is part of
# adding the feature, not an afterthought.
@testset "EpidemicTrajectories.jl" begin
    include("spec.jl")
    include("aggregates.jl")
    include("iffbs.jl")
    include("iffbs_mh.jl")
    include("distinct.jl")
    include("distinct_coupling.jl")
    include("residuals.jl")

    # Exact marginalisation for independent individuals.
    include("hmm.jl")

    # Weighted chains with sampled latents.
    include("latent_hmm.jl")
    include("spatial.jl")

    # Drawing a model.
    include("structure.jl")

    # Fitting in Turing.
    include("turing.jl")
end
