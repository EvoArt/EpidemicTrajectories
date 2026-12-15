# A Turing Gibbs component for the hidden trajectory.
module EpidemicTrajectoriesTuringExt

using EpidemicTrajectories
using EpidemicTrajectories: StoredTrajectory, TrajectoryBlock, IFFBSMHSampler
using Random: AbstractRNG
using Turing: AbstractMCMC, DynamicPPL, Inference
using Turing.Inference: AbstractPPL

import EpidemicTrajectories: trajectory_gibbs

struct TrajectoryGibbs{P,L} <: AbstractMCMC.AbstractSampler
    params::P
    latent::L
end

trajectory_gibbs(; params=identity, latent=epidemic_latent_sampler) =
    TrajectoryGibbs(params, latent)

# `values` is what Gibbs reads back, `X` the same trajectory unwrapped from it.
# `chain` only has an identity: it says which chain is using `data`.
struct TrajectoryState{V,D,L}
    values::V
    X::StoredTrajectory
    data::D
    latent!::L
    chain::Base.RefValue{Nothing}
end

# ---- parameters ----

function _current_values(model::DynamicPPL.Model)
    vals = merge(DynamicPPL.conditioned(model.context), DynamicPPL.fixed(model.context))
    names = Tuple(unique(map(AbstractPPL.getsym, collect(keys(vals)))))
    NamedTuple{names}(map(n -> vals[AbstractPPL.VarName{n}()], names))
end

_select(params, vals) = params(vals)
function _select(params::Union{Symbol,Tuple{Vararg{Symbol}}}, vals)
    names = params isa Symbol ? (params,) : params
    for n in names
        haskey(vals, n) || throw(ArgumentError(
            "trajectory_gibbs: `$n` is not a variable in this model, which has " *
            "$(join(keys(vals), ", ")). Give `params` a function if the rates need " *
            "a value the model stores under another name."))
    end
    NamedTuple{names}(vals)
end

# ---- one chain per data object ----

# Keyed on `_focal`, the one mutable object every EpidemicData has to itself.
const _CHAINS = WeakKeyDict{Base.RefValue{Int},Base.RefValue{Nothing}}()

# Returns true if `chain` has only now taken `data`, so its aggregates still
# describe some other trajectory.
function _claim!(data, chain; starting::Bool)
    lock(_CHAINS) do
        current = get(_CHAINS, data._focal, nothing)
        current === chain && return false
        starting || current === nothing || error(
            "trajectory_gibbs: another chain has started on the same `epidemic_data`. " *
            "The sampler changes its aggregates, so each chain needs its own. Pass " *
            "`data` to the model as an argument and Turing copies it for parallel " *
            "chains.")
        _CHAINS[data._focal] = chain
        return true
    end
end

# ---- the sweep ----

# The sweep runs when the model reaches `X ~ TrajectoryBlock(data)`. That is where
# to find the `data` this model reads: Turing copies the model and the sampler
# separately for parallel chains, so a `data` kept in the sampler would be a
# different object from the one in the likelihood.
mutable struct _Sweep{S,P,T} <: DynamicPPL.AbstractInitStrategy
    sampler::S
    pars::P
    X::StoredTrajectory
    previous::T                    # a TrajectoryState, or nothing on the first step
    data::Any
    latent!::Any
    chain::Base.RefValue{Nothing}
end

function DynamicPPL.init(rng::AbstractRNG, ::AbstractPPL.VarName, d::TrajectoryBlock, s::_Sweep)
    prev = s.previous
    starting = prev === nothing
    same = !starting && prev.data === d.data
    s.data = d.data
    s.latent! = same ? prev.latent! : s.sampler.latent(d.data)
    states = copy(s.X.states)
    if _claim!(d.data, s.chain; starting)
        reset_aggregates!(d.data)
        apply_derived_summaries!(s.pars, d.data, states)
    end
    # The first step keeps the starting trajectory, so that a component listed
    # before this one takes its first step given `X0`.
    starting || s.latent!(rng, s.pars, states)
    s.X = StoredTrajectory(states)
    DynamicPPL.TransformedValue(s.X, DynamicPPL.NoTransform())
end

DynamicPPL.init(::AbstractRNG, vn::AbstractPPL.VarName, d, ::_Sweep) =
    throw(ArgumentError("trajectory_gibbs samples a TrajectoryBlock, but `$vn` is a $(nameof(typeof(d)))"))

function _sweep(rng, model, spl, X, previous)
    chain = previous === nothing ? Ref(nothing) : previous.chain
    s = _Sweep(spl, _select(spl.params, _current_values(model)), X, previous, nothing, nothing, chain)
    values = _evaluate(rng, model, s)
    TrajectoryState(values, s.X, s.data, s.latent!, chain)
end

function _evaluate(rng, model, strategy)
    accs = DynamicPPL.OnlyAccsVarInfo(DynamicPPL.RawValueAccumulator(false))
    _, accs = DynamicPPL.init!!(rng, model, accs, strategy, DynamicPPL.UnlinkAll())
    DynamicPPL.get_raw_values(accs)
end

_trajectory(vals) = vals[only(keys(vals))]

function AbstractMCMC.step(rng::AbstractRNG, model::DynamicPPL.Model, spl::TrajectoryGibbs;
                           initial_params, kwargs...)
    X = _trajectory(_evaluate(rng, model, initial_params))
    X isa StoredTrajectory || throw(ArgumentError(
        "trajectory_gibbs samples one TrajectoryBlock, but its starting value is a $(typeof(X))"))
    nothing, _sweep(rng, model, spl, X, nothing)
end

AbstractMCMC.step(rng::AbstractRNG, model::DynamicPPL.Model, spl::TrajectoryGibbs,
                  state::TrajectoryState; kwargs...) =
    nothing, _sweep(rng, model, spl, state.X, state)

# ---- Turing's Gibbs interface ----

Inference.supports_gibbs(::TrajectoryGibbs) = true
Inference.keeps_linked_layout(::TrajectoryGibbs) = false
Inference.gibbs_get_parameter_values(state::TrajectoryState) = state.values

Inference.gibbs_get_stats(state::TrajectoryState) = _stats(state.latent!)
_stats(_) = NamedTuple()
_stats(latent!::IFFBSMHSampler) = (; acceptance_rate=acceptance_rate(latent!.stats))

# The parameters are read from the model at each step, so only `X` can be stale.
function Inference.gibbs_update_state!!(::TrajectoryGibbs, state::TrajectoryState,
                                        ::DynamicPPL.Model, vals::DynamicPPL.VarNamedTuple)
    X = vals[only(keys(state.values))]
    TrajectoryState(state.values, X, state.data, state.latent!, state.chain)
end

end
