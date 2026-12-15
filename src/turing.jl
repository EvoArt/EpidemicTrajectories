# Fitting in Turing: the distribution that stands for the hidden trajectory in a
# Turing model, and the value Turing stores for it. The Gibbs component that
# resamples it is in ext/EpidemicTrajectoriesTuringExt.jl.

"""
    StoredTrajectory(states)

The hidden trajectory as Turing holds it. Read the matrix as `X.states`.

Turing's Gibbs sampler keeps track of every element of an array variable, in
every block, on every sweep. For an 80 x 80 trajectory that took three times as
long as the likelihood and the sampler together. It treats a type it does not know as one value,
so the matrix is wrapped, and is deliberately not an `AbstractMatrix`.
"""
struct StoredTrajectory
    states::Matrix{Int}
end
Base.size(X::StoredTrajectory) = size(X.states)
Base.copy(X::StoredTrajectory) = StoredTrajectory(copy(X.states))
Base.:(==)(a::StoredTrajectory, b::StoredTrajectory) = a.states == b.states
Base.hash(X::StoredTrajectory, h::UInt) = hash(X.states, hash(:StoredTrajectory, h))
Base.show(io::IO, X::StoredTrajectory) = print(io, "StoredTrajectory(", join(size(X), "x"), ")")

"""
    TrajectoryBlock(data)
    TrajectoryBlock(data, X0)

The hidden trajectory of the model `data`, as a variable in a Turing model.
Sample it with [`trajectory_gibbs`](@ref), and read the matrix as `X.states`:

```julia
@model function cattle(data)
    α ~ Gamma(1, 1)
    β ~ Gamma(1, 1)
    X ~ TrajectoryBlock(data)
    pars = (; α, β)
    @addlogprob! loglik(pars, data, X.states) + obs_loglik(pars, data, X.states)
end
```

Its log density is zero, since the two likelihood terms score the trajectory.
Give them the same `data` as the block: the sampler updates the aggregates held
there, and the rates read them.

`X0` is the trajectory the chain starts from. By default everyone starts in the
first state.
"""
struct TrajectoryBlock{D<:EpidemicData,S<:Union{Nothing,Matrix{Int}}} <:
       Distributions.Distribution{Distributions.Matrixvariate,Distributions.Discrete}
    data::D
    X0::S
    function TrajectoryBlock(data::D, X0::S=nothing) where {D<:EpidemicData,S<:Union{Nothing,Matrix{Int}}}
        shape = (data.n_timepoints, data.n_individuals)
        X0 === nothing || size(X0) == shape ||
            throw(DimensionMismatch("X0 should be $shape (time x individual), got $(size(X0))"))
        new{D,S}(data, X0)
    end
end
Base.size(d::TrajectoryBlock) = (d.data.n_timepoints, d.data.n_individuals)
Base.rand(::AbstractRNG, d::TrajectoryBlock) =
    StoredTrajectory(d.X0 === nothing ? ones(Int, size(d)) : copy(d.X0))
Distributions.logpdf(::TrajectoryBlock, ::StoredTrajectory) = 0.0
Distributions.loglikelihood(::TrajectoryBlock, ::StoredTrajectory) = 0.0

"""
    trajectory_gibbs(; params = identity, latent = epidemic_latent_sampler)

The Gibbs component that resamples a [`TrajectoryBlock`](@ref) once per sweep.
Requires `using Turing`.

```julia
spl = Gibbs((:α, :β) => NUTS(500, 0.8), :X => trajectory_gibbs())
chn = sample(cattle(data), spl, 2000; nadapts = 500, discard_initial = 500,
             initial_params = InitFromParams((; α = 0.05, β = 0.05)))
```

Inside `Gibbs`, Turing's `NUTS` only adapts if `nadapts` is also given to
`sample`, as above. Without it the step size is never tuned and the chain can
stay where it started.

Put the trajectory last, and give the parameters plausible starting values.
These posteriors can have more than one mode: with a high infection rate and
almost immediate recovery, a trajectory drawn to match keeps the parameters
there. Listed last, the trajectory is first redrawn after the parameters have
moved to suit the starting one.

- `params`: the parameters the rate functions read, as a tuple of names or as a
  function of a NamedTuple of the model's current values. Use a function when a
  rate needs something the model stores differently, e.g.
  `params = v -> (; v.α, v.β, m = v.m1 + 1)`. By default every value is passed.
- `latent`: builds the sampler from `data`. For the Metropolis-corrected sweep,
  `latent = d -> epidemic_latent_sampler(d; mh = true, proposal = uncorrected_proposal(d))`.
  Its acceptance rate so far is then reported in the chain.

Chains run in parallel each need their own `data`, because the sampler changes
its aggregates. `sample(model, spl, MCMCThreads(), ...)` copies whatever is
passed to the model as an argument, so pass `data` that way and not as a global.
Two chains found sharing one `data` raise an error.
"""
function trajectory_gibbs end
