# The `data` object: everything that isn't the parameters (`model`) or the latent
# trajectory (`X`): the fixed structure, the observations, the user's derived
# summaries, and the user's aggregates container.

"""
    EpidemicData

Holds a model's fixed structure and the user's tracked state. Built by
[`epidemic_data`](@ref). The three-part vocabulary is `model` (parameters), `X`
(the latent trajectory, indexed `X[t, i]`), and `data` (this object).

Fields:
- `n_individuals`, `n_timepoints`, `n_states`
- `state_space`, state names; state `k` in `X` means `state_space[k]`
- `group`, `members_by_group` — group membership, for the fixed-group convenience
  path. Nothing in the package requires groups to be fixed, or to exist at all:
  the coupling structure is `affected_individuals`, and a model with time-varying
  membership indexes its own structure off `data` however it likes.
- `sampling_period`: `(first, last)` timepoint per individual. `first > last`
  denotes an empty period, for an individual with nothing to score.
- `trans_mat`, the [`TransitionSpec`](@ref)
- `starting_state`: `(model, data, X, i, t) -> probability vector` at the
  individual's first timepoint
- `observation_process`: `(model, data, X, i, t) -> per-state weight vector`
- `derived_summaries` — the user's reversible aggregate updates
- `rest_contribution`: the coupling term (see [`make_rest_contribution`](@ref))
- `neighbor_logprob`, `coupled_mask`, the pieces the default coupling term is
  built from, kept so the MH conditional target can reuse them verbatim
- `affected_individuals`, who each individual's state affects, indexed `[t, i]`,
  so it may vary over time
- `extras`: anything else the user's own functions need (covariates, test
  matrices, capture histories, ...). The package never looks inside.
- `aggregates` — the user's arrays. The package attaches no meaning to these.

`extras` and `aggregates` are `NamedTuple`s, and `EpidemicData` is parameterised
on their types. This matters for speed rather than style: a rate function reads
`data.age[i, t]` on every one of millions of evaluations, and a `Dict{Symbol,Any}`
would return `Any`: so the arithmetic on top of it would dispatch at runtime and
box, which measured ~18x slower with ~500k allocations per 20k evaluations. With a
NamedTuple the element type is known, and the same code allocates nothing. It costs
the user nothing: they still put whatever they like in, and the package still never
looks inside.

`derived_summaries` is likewise parameterised (`DS<:Tuple`), for the same reason as
`trans_mat`'s `RF`: each summary is a distinct closure, and storing them behind an
abstract `Vector{Function}` field erases that at every read, forcing `for ds in
data.derived_summaries` (the iFFBS sweep, the simulator, and the coupling term in
`make_rest_contribution`) through runtime dispatch on every call. Confirmed via
profiling: this alone accounted for the bulk of a ~6x gap between a large
model's iFFBS sweep and its reference-implementation counterpart, matching the
same pattern found earlier for `trans_mat`: see the devlog/repro log for both.
"""
struct EpidemicData{SS,OP,OW,RC,NL,EX<:NamedTuple,AG<:NamedTuple,RF<:Tuple,CP,DS<:Tuple,SH,SRC}
    n_individuals::Int
    n_timepoints::Int
    n_states::Int
    state_space::Vector{Symbol}
    group::Vector{Int}
    members_by_group::Dict{Int,Vector{Int}}
    sampling_period::Vector{Tuple{Int,Int}}
    # all of `TransitionSpec`'s parameters must be bound here. `TransitionSpec`
    # gained a second parameter (`C`, the survival-free coupling view) when the
    # coupling fix landed; leaving this as `TransitionSpec{RF}` makes it a UnionAll
    # and so an abstract field, so every `data.trans_mat` read boxes and dispatches at
    # runtime. That field is the hub of the package (`transition_matrix_at!`,
    # `transition_prob`, for every individual at every timepoint), so an abstract
    # type here is the single most expensive instability the struct can have. The
    # same holds for `SH`, the shared step values, and `SRC`, the text of the rates.
    trans_mat::TransitionSpec{RF,CP,SH,SRC}
    starting_state::SS
    # The observation model comes in two shapes. `observation_process` returns the
    # whole per-state weight vector (what the filter needs); `observation_weight`
    # returns one state's weight as a scalar (what the likelihood needs, allocation-
    # free). A user may supply either or both — see `epidemic_data`. When only the
    # scalar is given the package derives the vector from it for the filter; when
    # only the vector is given, `observation_weight` is `nothing` here.
    observation_process::OP
    observation_weight::OW
    derived_summaries::DS
    rest_contribution::RC
    # How to score a neighbour's realised move, and which of those moves the focal
    # can influence. `epidemic_conditional_loglik` defaults to these, so the MH
    # target and the forward filter share one definition of the coupling rather
    # than two constructors that happen to agree.
    #
    # `neighbor_logprob` is derived from the target `trans_mat` (or its survival-
    # free `coupling` view), not from a `coupling_trans_mat` override, see
    # `epidemic_data` for why that asymmetry is deliberate.
    #
    # `NL` is parameterised for the usual reason (a bare `Function` field would
    # dispatch at runtime on every neighbour visit). `coupled_mask` is a small
    # `Union` with `nothing`, matching `affected_individuals`, cheap, and the
    # branch on it is hoisted out of the inner loop.
    neighbor_logprob::NL
    coupled_mask::Union{Nothing,Matrix{Bool}}
    affected_individuals::Union{Nothing,Matrix{Vector{Int}}}
    # `_focal` names the individual currently being resampled (or -1), so a rate
    # evaluated inside that individual's own forward filter can transiently re-add
    # its own contribution and see the right denominator, see
    # `_call_rate_with_focal` (transitions.jl). `focal_self_contribution` gates
    # that machinery: leave it `true` unless your rate functions already do the
    # focal's own accounting themselves (see `epidemic_data`'s docstring).
    _focal::Base.RefValue{Int}
    focal_self_contribution::Bool
    extras::EX
    aggregates::AG
end

# `data.whatever` reaches into `extras`, so a user's own functions can read their
# covariates/test matrices/capture histories off `data` by name, without the
# package knowing any of them exist.
#
# The `Val(s)` dispatch is not decoration. The obvious spelling —
# `s in fieldnames(EpidemicData) ? getfield(d, s) : ...`: is a runtime search over
# a tuple of symbols on every property access, and it allocates: measured 620x
# slower than this version (11.7 ms / 20k allocations vs 18.9 µs / 0) on nothing
# but repeated `data.age[i, t]`. Dispatching on `Val` decides the branch at compile
# time, so the whole accessor disappears.
#
# Note that inference alone does not catch this: both spellings report
# `data.age::Matrix{Int64}`. Only benchmarking does.
@inline Base.getproperty(d::EpidemicData, s::Symbol) = _getfield_or_extra(d, Val(s))

# One method per real field, so each resolves at compile time...
for f in fieldnames(EpidemicData)
    @eval @inline _getfield_or_extra(d::EpidemicData, ::Val{$(QuoteNode(f))}) = getfield(d, $(QuoteNode(f)))
end
# ...and anything else is an extra.
@inline function _getfield_or_extra(d::EpidemicData, ::Val{s}) where {s}
    extras = getfield(d, :extras)
    hasproperty(extras, s) ||
        throw(ArgumentError("EpidemicData has no field or extra `$s`; " *
                            "pass it to `epidemic_data` as `$s = ...`"))
    return getproperty(extras, s)
end

Base.propertynames(d::EpidemicData) = (fieldnames(EpidemicData)..., propertynames(getfield(d, :extras))...)

"""
    no_observations(model, data, X, i, t)

The default observation process: every state equally likely, i.e. no observations
at all. Supply your own `observation_process` to `epidemic_data` for a model with
data — the package has no idea what you observe or how it relates to the states.
"""
no_observations(model, data, X, i, t) = ones(Float64, data.n_states)

# An observation weight that takes the step's shared values, `weight(model, data,
# X, i, t, s, shared(model, data, i, t))`, behind the ordinary six-argument
# signature. Called that way it recomputes `shared` for each state; the marginal
# likelihood recognises the type and computes it once per `(i, t)`.
struct SharedObservationWeight{W,S}
    weight::W
    shared::S
end
(w::SharedObservationWeight)(model, data, X, i, t, s) =
    w.weight(model, data, X, i, t, s, w.shared(model, data, i, t))

"""
    members(data, g)

The individuals in group `g`.
"""
members(data::EpidemicData, g) = data.members_by_group[g]

@inline function _state_index(data::EpidemicData, s::Symbol)
    idx = findfirst(==(s), data.state_space)
    idx === nothing && error("State $s not found in state_space")
    idx
end

"""
    build_affected_individuals_from_groups(group, n_timepoints; include_self=false)

Who each individual's state affects at each time, derived from group membership:
individual `i` at time `t` affects its groupmates. Returns a
`n_timepoints × n_individuals` matrix of index vectors.

This is the default for a group-structured model. For a network or spatial model,
build the equivalent structure yourself and pass it as `affected_individuals`.
"""
function build_affected_individuals_from_groups(group::Vector{Int}, n_timepoints::Int; include_self=false)
    n_individuals = length(group)
    out = Matrix{Vector{Int}}(undef, n_timepoints, n_individuals)
    for t in 1:n_timepoints
        for i in 1:n_individuals
            out[t, i] = [j for j in 1:n_individuals if group[j] == group[i] && (include_self || j != i)]
        end
    end
    out
end

"""
    epidemic_data(; n_individuals, n_timepoints, trans_mat, starting_state, aggregates,
                    group=ones(Int, n_individuals),
                    observation_process=no_observations,
                    sampling_period=nothing,
                    affected_individuals=nothing,
                    state_space=trans_mat.states,
                    derived_summaries=nothing,
                    extras...)

Build the [`EpidemicData`](@ref) for a model.

- `trans_mat`: a [`TransitionSpec`](@ref) from [`@transitions`](@ref).
- `coupling_trans_mat`: the [`TransitionSpec`](@ref) used for the COUPLING term
  only: how likely a neighbour's realised move was, summed over the focal's
  candidate states (see [`make_rest_contribution`](@ref)). Defaults to
  `trans_mat`, which is almost always what you want. Supply a different one only
  to give the coupling a cheaper equivalent of a rate, see the worked example in
  its own section below, and read the warning there first.
- `starting_state`: `(model, data, X, i, t) -> probability vector` over states at
  the individual's first timepoint.
- `aggregates`: normally an [`@aggregate`](@ref) declaration: the package
  allocates the arrays and takes the reversible updates from it.
- `observation_process`: `(model, data, X, i, t) -> per-state weight vector`, the
  likelihood of individual `i`'s observations at `t` under each state. The package
  has no idea what you observe: supply this (or `observation_weight`) for any
  model with data.
- `observation_weight`: `(model, data, X, i, t, s) -> the scalar weight for state
  `s`` — the same information as `observation_process`, one state at a time. **This
  is the recommended form for performance**: the likelihood needs only the one
  entry `w[X[t,i]]`, so the scalar avoids allocating a whole weight vector per
  `(i, t)` under AD (on a large model, ~187k arrays of Duals and 18 MB per
  gradient call, see [`epidemic_obs_loglik`](@ref)). You may supply **either or
  both**:
    * only `observation_weight`, the package derives the filter's vector from it
      by looping over states (that vector is built only inside the never-
      differentiated filter, so it costs nothing on the gradient), and
      [`epidemic_obs_loglik`](@ref)`(data)` picks up the fast scalar automatically;
    * only `observation_process`: works unchanged, but the likelihood indexes the
      vector (correct, just allocates);
    * both, used exactly as given. Needed when the likelihood's factor is not a
      plain restriction of the filter's vector (e.g. a model whose filter
      sees `capture × tests` but whose likelihood scores only the `tests` factor,
      capture being conjugate). When both are set they must agree entry-for-entry.
  Defaults to [`no_observations`](@ref) when neither is given.
- `observation_shared`: `(model, data, i, t) -> value`, quantities every state's
  observation weight at `(i, t)` needs (a detection probability, a test's
  sensitivity). With it, `observation_weight` takes a seventh argument,
  `(model, data, X, i, t, s, shared)`. The marginal likelihood computes it once
  per `(i, t)`; every other consumer sees an ordinary six-argument weight that
  computes it on each call. The observation counterpart of `@shared` in
  [`@transitions`](@ref).
- `sampling_period`: `(first, last)` timepoint per individual. Defaults to
  `(1, n_timepoints)` for everyone. An empty period is represented by
  `first > last`; likelihood and latent-state updates skip it.
- `affected_individuals`: who each individual's state affects, indexed `[t, i]`,
  so it may vary over time. Defaults to groupmates under a fixed `group` (see
  [`build_affected_individuals_from_groups`](@ref)). Pass your own for a network,
  spatial, or time-varying-membership model.
- `coupled_transitions`: which of a neighbour's transitions this individual can
  influence, e.g. `[(:S, :E)]` when the only effect one individual has on another
  is contributing to its force of infection. Purely an optimisation, and often a
  large one: a neighbour whose realised move is not in this list has the same
  probability whatever the focal does, so it can be skipped exactly. Defaults to
  `nothing`, meaning "assume every transition is coupled" — correct, but it makes
  the sampler do the full work. See [`coupled_transition_mask`](@ref).
- `group`: group index per individual, used only by the default
  `affected_individuals` and by whatever your own functions read off it. Ignore it
  entirely if your model has no fixed groups.
- `state_space`: state names, in the order that fixes their encoding in `X`.
  Defaults to the transitions' own state list.
- `rest_contribution`: power users only, replaces the whole coupling term, not
  just the rate it evaluates. Defaults to `nothing`, meaning
  [`make_rest_contribution`](@ref)'s brute-force counterfactual loop. See its own
  section further down before using this.
- `focal_self_contribution`: default `true`. While the iFFBS filter resamples an
  individual, that individual is reversed out of the aggregates (leave-one-out).
  A rate the filter evaluates for the focal's own move (e.g. a frequency-dependent
  force of infection reading a per-group alive/infected count) would then see a
  denominator missing the focal itself: `M-1` instead of `M`. With this `true`
  the package re-adds the focal transiently around each such rate call so it sees
  the right denominator (the reference's `M+1`), then reverses it: user rate
  functions need no change. Set it `false` only if your rate functions already do
  the focal's own accounting themselves (an explicit `+1`/`M+1` term); doing so
  skips the re-insertion machinery (a per-focal-rate `apply_summaries!` pair, see
  the performance note on [`iffbs!`](@ref)), and the package prints a warning
  because results are wrong if that assumption does not hold.
- `derived_summaries`: only needed with the verbose fallback (see below).
- `extras...`: anything else your functions need — covariates, test matrices,
  capture histories, time-varying group membership. Reachable as `data.name`. The
  package never looks inside.

**Verbose fallback** (for an aggregate `@aggregate` cannot express): pass
`aggregates` as a plain `Dict{Symbol,Any}` of your own arrays and
`derived_summaries` as a collection of functions
`(model, data, X, s, i, t, reverse=false)` that honour `reverse` themselves (it is
passed POSITIONALLY, so accept it as a positional arg, not a keyword): a
`Tuple` is preferred (each summary keeps its own concrete type all the way
through, same reasoning as `TransitionSpec`'s `rate_fns`), but any iterable
works: it is converted with `Tuple(...)`.

Remember to establish the aggregates-agree-with-`X` invariant before the first
likelihood call; see [`apply_derived_summaries!`](@ref).

**A separate `coupling_trans_mat`** (power users; skip unless the coupling term is
your bottleneck). The three consumers of the rates are not equal:

| consumer | spec used | differentiated? |
|---|---|---|
| [`epidemic_loglik`](@ref) | `trans_mat` | **yes**: this is the HMC/NUTS gradient |
| [`forward_filter`](@ref) (iFFBS) | `trans_mat` | no |
| the coupling term ([`make_rest_contribution`](@ref)) | `coupling_trans_mat` | no |

The coupling term evaluates a rate `n_states × |affected_individuals|` times per
`(i, t)`: by far the most rate calls in a sweep, and it is never differentiated.
So it is the one place where a rate that caches a parameter-dependent quantity is
both worthwhile and safe. Give it a spec whose rates read a value your derived
summaries maintain, and leave `trans_mat` computing that value honestly:

```julia
# maintained by a derived summary, O(1) per individual, plain Float64
cached_infection(model, data, i, t) = data.aggregates.foi[data.social_group[i, t], t]

epidemic_data(;
    trans_mat          = @transitions(STATES, begin S -> E = infection end),        # honest
    coupling_trans_mat = @transitions(STATES, begin S -> E = cached_infection end), # cached
    ...)
```

!!! warning "Never give a cached rate to `trans_mat`"
    `trans_mat` is differentiated. A rate that returns a cached `Float64` computed
    from the parameters *outside* the AD call is a constant to the AD backend, so
    the gradient with respect to whatever fed that cache silently collapses to the
    prior's gradient — while the log-density stays bit-identical, so nothing warns
    you and the fit simply never moves those parameters. `coupling_trans_mat` is
    safe from this by construction: the gradient never reaches it. Aggregates that
    are pure functions of `X` (counts, say) are fine in `trans_mat`: they are
    genuinely constant with respect to the parameters. It is caching a
    *parameter-derived* quantity that breaks.

The two specs must agree mathematically; the package cannot check that for you
(and does not try), it only takes the two you hand it.

**`distinct_neighbors=true`** (experimental). The default coupling term, scoring
neighbours that respond alike once, skipping moves that do not depend on anyone and
scoring focal states that look the same from outside once. What is alike is found at
the first sweep, by scoring neighbours at random parameters and random aggregates, so
`coupled_transitions` is not needed for it. The result is compared with the full term
at the start and then in 1 cell in 64; a difference warns and goes back to the full
term. Do not use it if a covariate the rates read changes in `data` during the run, or
if a parameter matters only in part of its range (`min(age, c)`): a wrong match there
may go unseen for a while, and only `mh=true` corrects for it.

**A custom `rest_contribution`** (power users; skip unless the coupling term is
your bottleneck: check with a profiler first). [`make_rest_contribution`](@ref)'s
default is brute force: for each of `i`'s `n_states` candidate states, apply it,
loop over every one of `i`'s `affected_individuals`, ask `coupling_trans_mat` how
likely each neighbour's realised move is, then undo it. That is exact and assumes
nothing about your model, which is also why it is `O(n_states × |affected|)` per
`(i, t)`, and on a model with dense coupling (many affected neighbours per
individual) it dominates the sweep.

A model whose coupling factors through a per-group (or otherwise low-cardinality)
running total can often do this in `O(n_states)` instead, no loop over neighbours
at all — by maintaining the total as a reversible aggregate (same mechanism as any
other) and reading it directly. Pass your own function with the same signature
`make_rest_contribution` builds:

```julia
(model, data, X, i, t, n_states, affected_override=nothing) -> vector of length n_states
```

Contract to honor, all three matter:
- Element `s` of the returned vector is (proportional to) the probability of
  everything `i` affects at time `t`, GIVEN `i` is in state `s` at `t`. It need
  not be normalised, [`forward_filter`](@ref) normalises the product it appears
  in, but the same normalisation (or none) must be used for every `s`.
- At `t == data.n_timepoints` there is no `t -> t+1` move to be informative about;
  return a vector of ones (or anything constant across `s`).
- The function may read `X`/`data.aggregates` but must leave them exactly as it
  found them on return: `forward_filter` calls this once per timepoint in a
  window, back to back, and relies on it being side-effect-free from the outside.

Sketch, for a model where the coupling is entirely through a per-`(group,time)`
force of infection: maintain
`logProbRestTotal[s, t]`, the sum, over all individuals, of "how likely was this
individual's realised move if the group's FOI corresponded to candidate state
`s`" — as a derived summary, patched incrementally the same way `i`'s aggregate
contribution already is (reverse `i`'s row, recompute it, add it back). Then

```julia
function fast_rest_contribution(model, data, X, i, t, n_states, affected_override=nothing)
    t == data.n_timepoints && return ones(n_states)
    logw = data.aggregates.logProbRestTotal[:, t] .- data.aggregates.logProbRestRow[:, i, t]
    exp.(logw .- maximum(logw))
end
```

turns the neighbour loop into an array subtraction: `O(n_states)`, independent of
`|affected|`. The work moves from every `forward_filter` call into maintaining
`logProbRestRow`/`logProbRestTotal` as reversible aggregates, cheaper because
each individual's row changes only when ITS own trajectory changes, not every
time a neighbour's does. This is the reference implementation's own design
(`logProbRest`/`logProbRestTotal`, incrementally patched); porting it is exactly
this: a `rest_contribution` the package knows nothing about beyond its
signature, backed by aggregates the package equally knows nothing about.
"""
function epidemic_data(; n_individuals, n_timepoints, trans_mat,
                         coupling_trans_mat=nothing,
                         starting_state, aggregates,
                         group=ones(Int, n_individuals),
                         observation_process=nothing,
                         observation_weight=nothing,
                         observation_shared=nothing,
                         sampling_period=nothing,
                         affected_individuals=nothing,
                         coupled_transitions=nothing,
                         rest_contribution=nothing,
                         distinct_neighbors::Bool=false,
                         focal_self_contribution::Bool=true,
                         state_space=trans_mat.states, derived_summaries=nothing,
                         extras...)
    # An @aggregate declaration carries both the storage to allocate and the
    # updates; the verbose fallback supplies a Dict plus explicit summaries.
    if aggregates isa AggregateDeclaration
        derived_summaries === nothing ||
            error("pass `derived_summaries` only with the verbose fallback; an @aggregate " *
                  "declaration already carries its own updates")
        derived_summaries = aggregates.summaries
        aggregates = allocate_aggregates(aggregates)
    else
        derived_summaries === nothing &&
            error("`derived_summaries` is required when `aggregates` is a plain Dict " *
                  "(the verbose fallback); use an @aggregate declaration to avoid this")
    end
    group = collect(Int, group)
    n_groups = maximum(group)
    members_by_group = Dict(g => findall(==(g), group) for g in 1:n_groups)

    # Every individual is sampled over the whole window unless told otherwise.
    if sampling_period === nothing
        sampling_period = [(1, n_timepoints) for _ in 1:n_individuals]
    else
        sampling_period = [(Int(first(p)), Int(last(p))) for p in sampling_period]
        length(sampling_period) == n_individuals ||
            throw(ArgumentError("`sampling_period` needs one (first, last) per individual"))
    end

    # The coupling structure is indexed [t, i], so it may vary over time. The
    # fixed-group default is a convenience, not an assumption: pass your own for a
    # network, spatial, or time-varying-membership model.
    if affected_individuals === nothing
        affected_individuals = build_affected_individuals_from_groups(group, n_timepoints)
    else
        size(affected_individuals) == (n_timepoints, n_individuals) ||
            throw(ArgumentError("`affected_individuals` must be a (n_timepoints, n_individuals) " *
                                "matrix of index vectors, got size $(size(affected_individuals))"))
    end

    # Which of a neighbour's moves this individual can influence. Declaring it is
    # a pure optimisation: see `coupled_transition_mask`.
    coupled_mask = coupled_transitions === nothing ? nothing :
        coupled_transition_mask(state_space, coupled_transitions)

    affected_ids = (data, t, i) -> affected_individuals[t, i]
    # Which spec the coupling scores neighbours against. Resolution, in order:
    #   1. an explicit `coupling_trans_mat` the user passed, always wins;
    #   2. else `trans_mat`'s survival-free `coupling` view, if `@survival` built one
    #      — this is what keeps a neighbour's own survival out of the coupling, so a
    #      small survival cannot annihilate the infection signal (see TransitionSpec);
    #   3. else `trans_mat` itself (no survival, so nothing to strip).
    # The coupling term is the only rate consumer that is never differentiated, so it
    # is also the only one that may safely use a spec with cached rates.
    coupling_spec = coupling_trans_mat !== nothing ? coupling_trans_mat :
        (trans_mat.coupling !== nothing ? trans_mat.coupling : trans_mat)
    filter_neighbor_logprob = make_neighbor_logprob_from_transitions(coupling_spec)

    # The neighbour scorer stored on `data`, and hence the one
    # `epidemic_conditional_loglik` defaults to, is derived from `trans_mat`: the
    # target, and deliberately ignores any `coupling_trans_mat` override.
    #
    # That asymmetry is the whole point. `coupling_trans_mat` is sold as a safe
    # optimisation on the grounds that its cached rates equal the true ones; when
    # they do, this scorer and `filter_neighbor_logprob` agree and every MH
    # acceptance ratio is 1. When they have DRIFTED, the two disagree and
    # `check_iffbs_exact` says so. Storing the coupling override here instead would
    # make the check compare the approximation against itself, which is exactly the
    # silent failure it exists to catch.
    #
    # It still uses the survival-free `coupling` view when `@survival` built one.
    # That is not an approximation: a neighbour's own survival factor does not
    # depend on the focal, so it contributes the same constant to every candidate
    # and cancels in both the filter's normalisation and the MH ratio's difference.
    # Scoring through the survival-scaled probability instead risks it underflowing
    # to the 1e-12 floor, at which point the constant stops being constant, the
    # coupling-annihilation bug the `coupling` view was introduced to fix.
    target_neighbor_logprob = trans_mat.coupling !== nothing ?
        make_neighbor_logprob_from_transitions(trans_mat.coupling) :
        make_neighbor_logprob_from_transitions(trans_mat)
    neighbor_logprob = target_neighbor_logprob
    # `make_rest_contribution`'s brute-force counterfactual loop is the default,
    # not the only option: a motivated user who knows their coupling structure
    # (e.g. it factors through a per-group running total, as the reference
    # implementation's does) can supply their own `rest_contribution` of the same
    # signature and skip the O(n_states × |affected|) recompute entirely. See this
    # function's docstring for the contract and a worked sketch.
    if rest_contribution === nothing
        rest_contribution = make_rest_contribution(affected_ids=affected_ids,
                                                   neighbor_logprob=filter_neighbor_logprob,
                                                   coupled_mask=coupled_mask)
        distinct_neighbors && (rest_contribution =
            DistinctCoupling(rest_contribution, filter_neighbor_logprob, coupled_mask))
    elseif distinct_neighbors
        throw(ArgumentError("`distinct_neighbors` speeds up the default coupling term, " *
                            "so it cannot be used with your own `rest_contribution`"))
    end

    # Resolve the observation model. A user may give the per-state weight vector
    # (`observation_process`), the scalar single-state weight (`observation_weight`),
    # or both. The filter needs a vector; the likelihood wants the scalar. So:
    #   * only the scalar given  -> derive the vector for the filter by looping the
    #     scalar over states (the vector is built only inside the filter, which is
    #     never differentiated, so its allocation is harmless — and the fast scalar
    #     still reaches the likelihood via `epidemic_obs_loglik(data)`);
    #   * only the vector given  -> unchanged behaviour (scalar stays `nothing`, the
    #     likelihood falls back to indexing the vector, correct, just allocates);
    #   * both given             -> used exactly as supplied (a split where
    #     the likelihood's factor is not a plain restriction of the filter's vector);
    #   * neither                -> `no_observations` (the honest default).
    n_states = length(state_space)
    if observation_shared !== nothing
        observation_weight === nothing && throw(ArgumentError(
            "`observation_shared` is passed to `observation_weight`, which was not given"))
        observation_weight = SharedObservationWeight(observation_weight, observation_shared)
    end
    if observation_process === nothing && observation_weight !== nothing
        ow = observation_weight
        observation_process = (model, data, X, i, t) ->
            [ow(model, data, X, i, t, s) for s in 1:n_states]
    elseif observation_process === nothing
        observation_process = no_observations
    end

    # A one-time construction warning, never on the hot path: opting out of the
    # focal re-insertion is correct only if the user's rate functions do the
    # focal's own denominator accounting themselves.
    focal_self_contribution || @warn(
        "epidemic_data: `focal_self_contribution=false` — the package will NOT " *
        "re-add the focal individual to its own transition-rate aggregates during " *
        "the iFFBS filter. Results are wrong unless your rate functions account " *
        "for the focal's own contribution themselves (e.g. an explicit `+1`/`M+1` " *
        "in the force of infection). Only set this if you have supplied such rates.")

    EpidemicData(
        n_individuals,
        n_timepoints,
        length(state_space),
        collect(state_space),
        group,
        members_by_group,
        sampling_period,
        trans_mat,
        starting_state,
        observation_process,
        observation_weight,
        Tuple(derived_summaries),
        rest_contribution,
        neighbor_logprob,
        coupled_mask,
        affected_individuals,
        Ref(-1),
        focal_self_contribution,
        NamedTuple(extras),
        aggregates isa NamedTuple ? aggregates : NamedTuple(aggregates),
    )
end
