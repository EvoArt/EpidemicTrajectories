# The likelihood with equal terms scored once.
#
# With X fixed, most (i, t) terms of the likelihood are the same function of the
# parameters as some other term: same group and day, or same age, sex and season.
# Which ones is found once per latent sweep, outside every gradient call, by
# scoring each term at two parameter values and comparing the bits. The gradient
# then scores one of each, times how often it occurs.

struct DistinctCells
    i::Vector{Int}
    t::Vector{Int}
    n::Vector{Int}
end
DistinctCells() = DistinctCells(Int[], Int[], Int[])

# What the cells were found for: they are used only while X and the aggregates
# still equal these copies.
struct DistinctState{A}
    X::Matrix{Int}
    aggregates::A
    start::DistinctCells
    steps::DistinctCells
    obs::DistinctCells
end

"""
    DistinctLoglik

What [`epidemic_distinct_loglik`](@ref) returns. Call it as `ll(model, data, X)`.
"""
mutable struct DistinctLoglik{D<:EpidemicData,L,O,S,V,E,P,W,F,A}
    const data::D
    const loglik::L
    const obs_loglik::O
    const step_logprob::S
    const survival::V
    const entry_time::E
    const observation_process::P
    const observation_weight::W
    const perturb::F
    const rng::Random.Xoshiro
    @atomic state::Union{Nothing,DistinctState{A}}
    @atomic enabled::Bool
end

"""
    epidemic_distinct_loglik(data; entry_time=nothing, survival=nothing,
                             step_logprob=nothing,
                             observation_process=data.observation_process,
                             observation_weight=data.observation_weight,
                             perturb=nothing, seed=1) -> ll

The sum of [`epidemic_loglik`](@ref) and [`epidemic_obs_loglik`](@ref), scoring
terms that are the same function of the parameters once instead of many times.
Give the same object to the density and to the latent sampler, which finds the
distinct terms again after every sweep:

```julia
ll      = epidemic_distinct_loglik(data; entry_time, survival)
latent! = epidemic_latent_sampler(data; distinct=ll)

@addlogprob! ll(pars, data, X)      # the observation term is included
```

The keywords mean what they do in those two functions.

## When it helps

When individuals share covariates. A step's probability has to depend on things
that take few values (group, day, sex, age in whole steps, season). A continuous
covariate on each individual leaves nothing to share, and finding that out costs
a few full likelihoods per sweep. `length(ll)` is the number of terms scored now,
0 before the first sweep.

## When it is used

Only while `X` and `data.aggregates` equal what the last search saw. Otherwise,
including before the first sweep, `ll` is the full likelihood.

!!! warning "Other changes to `data` are not seen"
    A sampler that changes anything else in `data` in place (a changepoint that
    swaps two tests, say) must run before the `X` update in each sweep, or call
    [`refresh!`](@ref) itself.

## How terms are matched

Terms are taken to be equal when they agree in every bit at two parameter values
near the current draw. That misses a parameter which matters only in some range:
in `max(age - c, 0)` every age well below `c` gives 0 at both values, and they
stop being equal once `c` moves down. So each search is also compared with the
full likelihood at a third value, further away. If they disagree, `ll` warns and
is the full likelihood from then on. The third value is random, so a model like
this may run for some sweeps before it is caught: use `epidemic_loglik` for it.

`perturb(rng, model, size)` makes those values. The default moves every
floating-point number in `model` by up to a fraction `size`, keeping its sign and
keeping values in `[0, 1]` there. Supply your own if your parameters have other
bounds, or are not numbers, arrays, tuples and named tuples of numbers.
"""
function epidemic_distinct_loglik(data::EpidemicData; entry_time=nothing, survival=nothing,
                                  step_logprob=nothing,
                                  observation_process=data.observation_process,
                                  observation_weight=data.observation_weight,
                                  perturb=nothing, seed=1)
    loglik = epidemic_loglik(data; entry_time, survival, step_logprob)
    obs_loglik = epidemic_obs_loglik(data; observation_process, observation_weight)
    slp = step_logprob === nothing ? default_step_logprob : step_logprob
    # The gate applies only with both, as in `epidemic_loglik`.
    surv = entry_time === nothing ? nothing : survival
    move = perturb === nothing ? _perturb : perturb
    A = typeof(data.aggregates)
    fields = (data, loglik, obs_loglik, slp, surv, entry_time, observation_process,
              observation_weight, move)
    DistinctLoglik{map(typeof, fields)...,A}(fields..., Random.Xoshiro(seed), nothing, true)
end

function Base.length(ll::DistinctLoglik)
    st = @atomic ll.state
    st === nothing ? 0 : length(st.start.n) + length(st.steps.n) + length(st.obs.n)
end

function Base.show(io::IO, ll::DistinctLoglik)
    print(io, "DistinctLoglik(", !(@atomic ll.enabled) ? "off: failed its check" :
          length(ll) == 0 ? "not searched yet" : "$(length(ll)) distinct terms", ")")
end

# ---- the three kinds of term, as the full likelihood scores them ----

@inline function _start_term(ll::DistinctLoglik, model, data, X, i, t)
    p0 = data.starting_state(model, data, X, i, t)
    log(p0[X[t, i]] + 1e-12)
end

@inline function _step_term(ll::DistinctLoglik, model, data, X, i, t)
    lp = @inline ll.step_logprob(model, data, X, i, t)
    if ll.survival !== nothing && t < ll.entry_time[i]
        lp -= log(@inline(ll.survival(model, data, i, t)) + 1e-12)
    end
    lp
end

@inline function _obs_term(ll::DistinctLoglik, model, data, X, i, t)
    s = X[t, i]
    p = ll.observation_weight === nothing ?
        ll.observation_process(model, data, X, i, t)[s] :
        @inline(ll.observation_weight(model, data, X, i, t, s))
    log(p + 1e-12)
end

# ---- the density ----

function (ll::DistinctLoglik)(model, data::EpidemicData, X)
    st = @atomic ll.state
    if st === nothing || !_same(st.X, X) || st.aggregates != data.aggregates
        return ll.loglik(model, data, X) + ll.obs_loglik(model, data, X)
    end
    _distinct_sum(ll, st, model, data, X)
end

function _distinct_sum(ll::DistinctLoglik, st::DistinctState, model, data, X)
    acc = zero(_param_eltype(model))
    acc = _add_cells(_start_term, st.start, acc, ll, model, data, X)
    acc = _add_cells(_step_term, st.steps, acc, ll, model, data, X)
    _add_cells(_obs_term, st.obs, acc, ll, model, data, X)
end

function _add_cells(term::F, c::DistinctCells, acc, ll, model, data, X) where {F}
    for k in eachindex(c.n)
        acc += c.n[k] * @inline(term(ll, model, data, X, c.i[k], c.t[k]))
    end
    acc
end

# This runs in every density call, so no early exit: that lets it vectorise.
function _same(a::Matrix{Int}, b::Matrix{Int})
    size(a) == size(b) || return false
    d = 0
    @inbounds @simd for k in eachindex(a, b)
        d |= a[k] ⊻ b[k]
    end
    d == 0
end
_same(a, b) = a == b

# ---- the search ----

"""
    refresh!(ll, model, X) -> ll

Find the distinct terms of `ll` for the trajectory `X` at the parameters `model`
(plain numbers, not inside a gradient). `epidemic_latent_sampler(data; distinct=ll)`
does this after every sweep. See [`epidemic_distinct_loglik`](@ref).
"""
function refresh!(ll::DistinctLoglik, model, X)
    (@atomic ll.enabled) || return ll
    data = ll.data
    a, b = ll.perturb(ll.rng, model, 0.2), ll.perturb(ll.rng, model, 0.2)
    st = DistinctState(Matrix{Int}(X), deepcopy(data.aggregates),
                       DistinctCells(), DistinctCells(), DistinctCells())
    _find!(_start_term, st.start, ll, a, b, data, X, _start_times)
    _find!(_step_term, st.steps, ll, a, b, data, X, _step_times)
    _find!(_obs_term, st.obs, ll, a, b, data, X, _obs_times)

    far = ll.perturb(ll.rng, model, 0.5)
    full = ll.loglik(far, data, X) + ll.obs_loglik(far, data, X)
    if isapprox(_distinct_sum(ll, st, far, data, X), full; rtol=1e-9, atol=1e-9)
        @atomic ll.state = st
    else
        @atomic ll.state = nothing
        @atomic ll.enabled = false
        @warn "epidemic_distinct_loglik: the distinct terms do not add up to the full " *
              "likelihood, so the full likelihood is used from here on. Some parameter " *
              "probably matters only in part of its range, and earlier sweeps may have " *
              "been affected: refit with `epidemic_loglik` and `epidemic_obs_loglik`."
    end
    ll
end

# The same windows as `epidemic_loglik` and `epidemic_obs_loglik`.
_obs_times(data, i) = data.sampling_period[i][1]:min(data.sampling_period[i][2], data.n_timepoints)
_step_times(data, i) = (r = _obs_times(data, i); first(r):(last(r) - 1))
_start_times(data, i) = (r = _obs_times(data, i); first(r):min(first(r), last(r)))

function _find!(term::F, c::DistinctCells, ll, a, b, data, X, times::T) where {F,T}
    seen = Dict{Tuple{UInt64,UInt64},Int}()
    for i in 1:data.n_individuals, t in times(data, i)
        key = (reinterpret(UInt64, Float64(term(ll, a, data, X, i, t))),
               reinterpret(UInt64, Float64(term(ll, b, data, X, i, t))))
        k = get!(seen, key, length(c.n) + 1)
        if k > length(c.n)
            push!(c.i, i); push!(c.t, t); push!(c.n, 1)
        else
            c.n[k] += 1
        end
    end
    c
end

# ---- moving the parameters ----

# Zero is moved too: a parameter that starts at 0 would otherwise look unused.
# Values in [0, 1] may be probabilities, so they only ever shrink.
function _perturb(rng, x::AbstractFloat, size)
    iszero(x) && return oftype(x, 0.05 * size * rand(rng))
    u = abs(x) <= 1 ? -rand(rng) : 2 * rand(rng) - 1
    oftype(x, x * (1 + size * u))
end
_perturb(rng, x::Union{Tuple,NamedTuple}, size) = map(v -> _perturb(rng, v, size), x)
_perturb(rng, x::AbstractArray, size) = map(v -> _perturb(rng, v, size), x)
_perturb(rng, x::Union{Integer,Symbol,AbstractString,Nothing,Missing,Function}, size) = x
_perturb(rng, x, size) = throw(ArgumentError(
    "epidemic_distinct_loglik: do not know how to move a parameter of type $(typeof(x)). " *
    "Pass `perturb=(rng, model, size) -> ...`."))
