# Assembling a per-individual transition matrix from the spec, and the coupling
# term ("rest contribution") that accounts for how one individual's state affects
# the others.

"""
    transition_matrix_at(trans_mat, model, data, X, i, t) -> Matrix

The transition matrix for individual `i` from time `t` to `t+1`: `P[a, b]` is the
probability of moving from state `a` to state `b`. Each declared transition's rate
is evaluated and placed at its `(from, to)` entry; the leftover mass in each row
fills that state's self-transition.

Rates are clamped strictly inside `(0, 1)`: a sampler exploring parameter space
can momentarily propose values that would otherwise send `log(P[a,b])` in the
likelihood to `log(0)`, crashing the chain. This regularizes only the tails.

The element type follows the parameters, so this differentiates cleanly under AD.

Allocates a fresh `N × N` matrix (and an `N`-length scratch vector); a caller that
needs many of these in a tight loop — the iFFBS forward filter is the package's own
example, should use [`transition_matrix_at!`](@ref) instead to reuse buffers
across calls.
"""
function transition_matrix_at(trans_mat::TransitionSpec, model, data::EpidemicData, X, i, t)
    N = data.n_states
    T = _param_eltype(model)
    P = zeros(T, N, N)
    rowsum = zeros(T, N)
    transition_matrix_at!(P, rowsum, trans_mat, model, data, X, i, t)
end

"""
    transition_matrix_at!(P, rowsum, trans_mat, model, data, X, i, t) -> P

In-place [`transition_matrix_at`](@ref): fills the caller-provided `N × N` matrix
`P` and `N`-length scratch vector `rowsum` (both overwritten completely, so neither
needs zeroing first) instead of allocating new ones. `rowsum` is pure scratch —
nothing outside this call reads it, so one buffer may be reused across every
`(i, t)` in a sweep; `P` is the whole return value and must not be reused before
the caller is done with it (the iFFBS forward filter, which needs every
timepoint's matrix alive for the backward pass, allocates one `P` per timepoint
but shares one `rowsum` across all of them, see `forward_filter`).
"""
# --- Closing a row -----------------------------------------------------------
#
# A state's self-transition takes whatever mass the declared
# transitions out of it leave behind: `P[a, a] = 1 - rowsum[a]`. That is only a
# probability if `rowsum[a] <= 1`, and NOTHING guarantees it.
#
# `_fill_rates!` / `_accum_row` clamp each declared rate INDIVIDUALLY to
# `(1e-12, 1 - 1e-12)`. Three declared moves out of one state, each a legal 0.4,
# give `rowsum = 1.2` and a self-transition of `-0.2`. The per-rate clamp cannot
# see this, because it never looks at the row total.
#
# What happened next was not a graceful degradation: `epidemic_loglik` does
# `log(p + 1e-12)`, and `log(-0.2 + 1e-12)` is a `DomainError` that takes the
# chain down. It also reached the iFFBS filter, where a negative entry corrupts
# the forward recursion silently: a row of `[-1.7, 0.9, 0.9, 0.9]` still sums to
# 1.0, so the normalisation looks fine and the filtered distribution is nonsense.
#
# It bites hardest on models that split a state (several susceptible classes, a
# stratified population): each split adds another declared transition to the row,
# so the slack that a two-state model always had disappears, and an HMC proposal
# that pushes one hazard up during adaptation tips the row over.
#
# ## Why not simply floor the leftover at zero
#
# `max(0, 1 - rowsum)` stops the crash, and that alone is worth having. But it
# leaves the row summing to `rowsum` rather than 1 — 2.7, in the case above, so
# the transition matrix is no longer stochastic, the filter's normalisation
# silently reweights, and, worse, `d(self)/d(rate) == 0` in the floored region:
# the sampler gets NO gradient signal telling it to come back. A loud failure is
# traded for a quiet one.
#
# ## What this does instead
#
# When the declared mass overflows, rescale the row to close it: every declared
# rate is divided by `rowsum` and the self-transition takes the remaining
# `eps_self`. The row sums to 1 by construction, every entry stays positive, and
# that is the point: the result still varies smoothly with every rate, so the gradient
# keeps pointing back towards the feasible region.
#
# Below the overflow threshold nothing changes at all: `rowsum <= 1 - eps_self`
# takes the original `1 - rowsum` path, bit for bit. This is a guard on a region
# the model should never occupy, not a change to the model.
#
# `eps_self` is the floor left for the self-transition, so `log(P[a, a])` stays
# finite for a caller that does not add its own guard.
const _EPS_SELF = 1e-12

@inline function _close_row(rowsum::T, eps_self=T(_EPS_SELF)) where {T}
    # Returns (scale, self): multiply each declared rate by `scale`, and give the
    # self-transition `self`. The common case is scale == 1.
    if rowsum <= one(T) - eps_self
        return one(T), one(T) - rowsum
    end
    # Overflow: rescale the declared mass into `1 - eps_self` and keep the row
    # closed. Differentiable in `rowsum`, which is what preserves the gradient.
    return (one(T) - eps_self) / rowsum, eps_self
end

function transition_matrix_at!(P, rowsum, trans_mat::TransitionSpec, model, data::EpidemicData, X, i, t)
    N = data.n_states
    fill!(P, zero(eltype(P)))
    fill!(rowsum, zero(eltype(rowsum)))

    # `rate_fns` is a Tuple of different concrete function types, so iterating it
    # with a plain loop would infer the element as a union/Any and dispatch on
    # every call, this is the hub of the package, so that cost lands everywhere.
    # `_fill_rates!` recurses over the tuple instead, specialising on one rate at a
    # time, which keeps each call concrete.
    sh = _step_shared(trans_mat.shared, model, data, i, t)
    _fill_rates!(P, rowsum, trans_mat.rate_fns, trans_mat.transitions, 1,
                 trans_mat.shared, sh, model, data, X, i, t)

    # Close each row. `_close_row` returns `(1, 1 - rowsum)` in the normal case,
    # so this is the previous behaviour exactly; only an overflowing row is
    # rescaled. See `_close_row` for why rescaling beats flooring at zero.
    @inbounds for a in 1:N
        scale, self = _close_row(rowsum[a])
        if scale != one(scale)
            for b in 1:N
                P[a, b] *= scale
            end
        end
        P[a, a] += self
    end
    P
end

"""
    transition_prob(trans_mat, model, data, X, i, t, from, to) -> probability

The probability of one specific transition `from -> to` for individual `i` at time
`t` — the single entry of [`transition_matrix_at`](@ref)'s matrix, without
building the matrix.

This exists because the likelihood only ever wants one entry per `(i, t)`: the
move the individual actually made. Going through the full matrix there allocates a
fresh `n_states × n_states` array and evaluates every rate, for every individual at
every timepoint: on a large model that is ~380k matrix allocations per
likelihood call, each of Dual numbers under AD. The sampler still uses the full
matrix, because it genuinely needs every entry.

A self-transition takes whatever probability mass the declared transitions out of
that state leave behind.
"""
@inline function transition_prob(trans_mat::TransitionSpec, model, data::EpidemicData, X, i, t, from::Int, to::Int)
    T = _param_eltype(model)
    p_to = zero(T)          # mass on the requested move
    rowsum = zero(T)        # total mass leaving `from` via declared transitions
    sh = _step_shared(trans_mat.shared, model, data, i, t)
    _accum_row(trans_mat.rate_fns, trans_mat.transitions, 1, from, to,
               trans_mat.shared, sh, model, data, X, i, t, p_to, rowsum, T)
end

# The step's shared values (see `TransitionSpec`), or a marker that there are
# none, in which case rates take the plain `(model, data, i, t)`.
struct _NoShared end
@inline _step_shared(::Nothing, model, data, i, t) = _NoShared()
@inline _step_shared(f, model, data, i, t) = f(model, data, i, t)
@inline _rate(rate, ::_NoShared, model, data, i, t) = @inline rate(model, data, i, t)
@inline _rate(rate, sh, model, data, i, t) = @inline rate(model, data, i, t, sh)

# Evaluate one rate, temporarily re-adding the focal individual in source state
# `a` (with destination `b`) so rate functions that read aggregates see the right
# denominator. The aggregate update is reversed immediately and `X` is restored.
# `sh` is the step's shared values, computed once by the caller; on the focal path
# it is recomputed from `shf` after the adjustment, since it may read aggregates.
@inline function _call_rate_with_focal(rate, shf, sh, model, data::EpidemicData, X, i, t, a, b)
    # `focal_self_contribution=false` opts out entirely: the focal then sees the
    # leave-one-out aggregates (the pre-fix behaviour), which is correct only when
    # the user's own rate functions re-add the focal themselves. See `epidemic_data`.
    if data.focal_self_contribution && data._focal[] == i
        if t < data.n_timepoints
            old_next = X[t + 1, i]
            X[t + 1, i] = b
            apply_summaries!(data.derived_summaries, model, data, X, a, i, t, false)
            p = _rate(rate, _step_shared(shf, model, data, i, t), model, data, i, t)
            apply_summaries!(data.derived_summaries, model, data, X, a, i, t, true)
            X[t + 1, i] = old_next
            return p
        else
            apply_summaries!(data.derived_summaries, model, data, X, a, i, t, false)
            p = _rate(rate, _step_shared(shf, model, data, i, t), model, data, i, t)
            apply_summaries!(data.derived_summaries, model, data, X, a, i, t, true)
            return p
        end
    end
    return _rate(rate, sh, model, data, i, t)
end

# Walk the rate tuple once, accumulating only what the `from` row needs: the
# requested entry, and the row's total (for the self-transition's leftover).
# Recursive for the same reason as `_fill_rates!`, one concrete rate type per step.
@inline function _accum_row(::Tuple{}, transitions, k, from, to, shf, sh, model, data, X, i, t, p_to, rowsum, ::Type{T}) where {T}
    # A self-transition takes the mass the declared transitions leave behind.
    # must agree with `transition_matrix_at!` entry for entry, the likelihood
    # reads this and the filter reads that, and the whole package assumes they are
    # the same number. `test/spec.jl` checks it for every (from, to).
    scale, self = _close_row(rowsum)
    return from == to ? p_to * scale + self : p_to * scale
end
@inline function _accum_row(rates::Tuple, transitions, k, from, to, shf, sh, model, data, X, i, t, p_to, rowsum, ::Type{T}) where {T}
    @inbounds f, s = transitions[k]
    a = _state_index(data, f)
    if a == from
        b = _state_index(data, s)
        p = clamp(_call_rate_with_focal(first(rates), shf, sh, model, data, X, i, t, a, b), 1e-12, 1 - 1e-12)
        rowsum += p
        b == to && (p_to += p)
    end
    return _accum_row(Base.tail(rates), transitions, k + 1, from, to, shf, sh, model, data, X, i, t,
                      p_to, rowsum, T)
end

# Recurse over the rate tuple one element at a time. Each step sees a concrete
# function type, so the call devirtualises and the arithmetic stays unboxed.
@inline _fill_rates!(P, rowsum, ::Tuple{}, transitions, k, shf, sh, model, data, X, i, t) = nothing
@inline function _fill_rates!(P, rowsum, rates::Tuple, transitions, k, shf, sh, model, data, X, i, t)
    @inbounds begin
        from_sym, to_sym = transitions[k]
        a = _state_index(data, from_sym)
        b = _state_index(data, to_sym)
        p = clamp(_call_rate_with_focal(first(rates), shf, sh, model, data, X, i, t, a, b), 1e-12, 1 - 1e-12)
        P[a, b] += p
        rowsum[a] += p
    end
    return _fill_rates!(P, rowsum, Base.tail(rates), transitions, k + 1, shf, sh, model, data, X, i, t)
end

# The working number type: whatever number type the parameters are made of. Under
# AD this is the backend's dual/tracked type, so the transition matrix follows
# automatically and gradients flow.
#
# A parameter set mixes scalars and containers: `(; beta=0.1, alpha=[...])` — so
# this reaches through arrays to the numbers inside rather than promoting the
# container types (which would land on `Any`, and `zeros(Any, ...)` fails).
# Non-numeric entries are ignored: a model may carry an integer index or a flag
# that has nothing to do with the working precision.
_number_type(x::Number) = typeof(x)
_number_type(x::AbstractArray) = eltype(x)
_number_type(::Any) = Union{}

function _param_eltype(model)
    T = mapreduce(_number_type, promote_type, Tuple(values(model)); init=Union{})
    # `Union{}` means nothing numeric was found; `Bool` promotes badly for
    # arithmetic. Fall back to Float64 in both cases.
    return (T === Union{} || T === Bool) ? Float64 : T
end

# The same, for a NamedTuple, worked out from its type. This is called at every
# step of every individual. For a model with a few fields the compiler folds
# the run-time version above to a constant; with a few dozen (a large latent
# model, with its per-evaluation values merged in) it does not, and the
# run-time promotion was most of the cost of a gradient.
#
# Not `@generated`: a generator runs in the world ET was loaded in, so it cannot
# see promotion rules added later (ForwardDiff's), and gave `Real` for duals.
# `:foldable` lets the compiler evaluate this at compile time instead, in the
# caller's world.
Base.@assume_effects :foldable function _param_eltype_of(::Type{NT}) where {NT<:NamedTuple}
    T = Union{}
    for X in fieldtypes(NT)
        T = promote_type(T, X <: Number ? X : X <: AbstractArray ? eltype(X) : Union{})
    end
    (T === Union{} || T === Bool) ? Float64 : T
end
@inline _param_eltype(model::NamedTuple) = _param_eltype_of(typeof(model))

@inline function _sample_categorical(rng, probs)
    u = rand(rng)
    c = 0.0
    @inbounds for k in eachindex(probs)
        c += probs[k]
        if u <= c
            return k
        end
    end
    return lastindex(probs)
end

"""
    no_rest_contribution(model, data, X, i, t, n_states, affected_override=nothing)

A coupling term for models where an individual's state does not enter anyone
else's transition rates: contributes nothing (all ones).

Also the shape of the paper's "uncorrected" iFFBS proposal
([`uncorrected_proposal`](@ref)): a filter that deliberately ignores the coupling
for speed, whose error the MH step then corrects. Used that way in a plain
[`iffbs!`](@ref) sweep it targets the wrong conditional.

Takes the optional `affected_override` seventh argument for the same reason the
default coupling term does: [`forward_filter!`](@ref) looks up
`affected_individuals[t, i]` once and passes it in, so every `rest_contribution`
must accept it (and this one ignores it).
"""
no_rest_contribution(model, data, X, i, t, n_states, affected_override=nothing) = ones(n_states)

"""
    make_neighbor_logprob_from_transitions(trans_mat; eps_prob=1e-12)

Build the "how likely was this neighbour's realized move" term used by the
coupling: for individual `j` at time `t`, the log-probability of the transition
`j` actually makes under the current transition matrix.

Uses [`transition_prob`](@ref), not [`transition_matrix_at`](@ref): only one
entry: the move `j` actually made, is ever read here, and this is called once
per affected individual per candidate state inside [`make_rest_contribution`](@ref)
(`n_states × |affected|` times per `(i, t)` in the iFFBS forward filter). Building
the whole matrix just to read one entry was, before this, the dominant cost of a
large model's iFFBS sweep: confirmed by direct per-phase timing, not just
profiler self-time percentages (see the repro log): the earlier fixes to
`forward_filter`'s own matrix build (buffer reuse) and to `derived_summaries`'
type stability were both real but left this call, one level further into the
coupling term, still allocating a fresh matrix on every one of the
`n_states × |affected|` calls this makes per timepoint.
"""
function make_neighbor_logprob_from_transitions(trans_mat::TransitionSpec; eps_prob=1e-12)
    return function (model, data::EpidemicData, X, j, t, updated_id)
        from_state = X[t, j]
        to_state = X[t + 1, j]
        log(max(transition_prob(trans_mat, model, data, X, j, t, from_state, to_state), eps_prob))
    end
end

"""
    coupled_transition_mask(state_space, coupled_transitions) -> Matrix{Bool}

Which of a neighbour's moves the focal individual can influence, as an
`n_states × n_states` mask over `(from, to)` pairs.

`coupled_transitions` names the transitions whose rate depends on the focal — e.g.
`[(:S, :E)]` for a model where the only effect one individual has on another is
contributing to its force of infection. Names or indices both work.

The mask returned is **wider than what you pass**: it marks every transition out of
any state that has a coupled transition out of it. That is not a safety margin, it
is required. Probabilities out of a state sum to one, so if the focal raises a
neighbour's `S -> E`, it necessarily lowers that neighbour's `S -> S` (and any
other `S -> *`) by the same amount. Those moves are coupled too, even though their
own rate functions never look at the focal. Verified empirically: a neighbour's
`S -> S` log-probability really does move with the focal's state, and masking it
out changes the sampler's weights by up to 0.25.

So declaring `[(:S, :E)]` in an S -> E -> I -> D model buys the skip only for neighbours
currently in `E`, `I` or `D`: every `S -> *` move stays in. That is still most of
the population once mortality bites, and it is exact.

The saving is exact, not an approximation: a neighbour whose realised move is
outside the mask has the same probability whatever the focal does, so it
contributes an identical constant to every candidate and cancels when the weights
are normalised.
"""
function coupled_transition_mask(state_space, coupled_transitions)
    n = length(state_space)
    idx(s::Integer) = Int(s)
    function idx(s::Symbol)
        k = findfirst(==(s), state_space)
        k === nothing && error("State :$s is not in the state space $(collect(state_space))")
        k
    end

    # Any state with a coupled transition out of it has all of its outgoing
    # transitions coupled: the rates out of a state must sum to one, so changing
    # one changes the others. Missing this makes the mask silently wrong.
    coupled_sources = Set{Int}(idx(from) for (from, _) in coupled_transitions)
    mask = falses(n, n)
    for a in coupled_sources, b in 1:n
        mask[a, b] = true
    end
    return Matrix(mask)
end

"""
    make_rest_contribution(; affected_ids, neighbor_logprob, normalize=true,
                             min_logprob=-1e12)

Build the coupling term for the latent sampler.

Because individual `i`'s state at time `t` feeds into the transition rates of the
individuals it affects, their realized moves carry information about `i`'s state.
For each candidate state of `i`, this evaluates how probable the affected
individuals' actual transitions would be if `i` were in that state, and weights
accordingly. Without this term the sampler targets the wrong conditional.

The candidate state is applied by running the user's derived summaries forward and
then reversing them: so the aggregates the neighbours' rates read reflect the
hypothesis, and are restored exactly afterwards. This is why the aggregate updates
must be reversible.

- `affected_ids`: `(data, t, i) -> individuals affected by i at time t`.
- `neighbor_logprob`: `(model, data, X, j, t, updated_id) -> log-probability of j's
  realized move`: see [`make_neighbor_logprob_from_transitions`](@ref).

## Sampling windows

!!! warning "Unverified: possible speed regression"
    The window check below has **not** been benchmarked. It skips ~0.2% of
    neighbour visits on a large model (so it does slightly LESS
    `neighbor_logprob` work) but adds two integer comparisons and a tuple load
    per visit, inside the package's hottest loop. A first attempt to measure it
    was abandoned because the machine was too noisy to trust: readings ranged
    3.7-6.7 s/sweep on the same code. Measure it properly on a quiet machine
    before assuming it is free.

A neighbour `j` is scored at time `t` only when `t` lies inside `j`'s own
`sampling_period` and leaves room for a step, i.e.
`first_t(j) <= t < min(last_t(j), n_timepoints)`. Outside that range `j` has no
`t -> t+1` move: [`epidemic_loglik`](@ref) scores none, so a term scored here would
not be in the target density, and `X[t + 1, j]` would be a cell the model never
defines.

This matters only for models with per-individual windows: with the default
`sampling_period` of `(1, n_timepoints)` for everyone, the check never fires. If
you write your own `rest_contribution`, apply the same restriction; the exactness
of the iFFBS sweep depends on it, and [`check_iffbs_exact`](@ref) will tell you if
you have not.
"""
function make_rest_contribution(; normalize=true, min_logprob=-1e12, affected_ids,
                                  neighbor_logprob, coupled_mask=nothing)
    function rest_contribution(model, data::EpidemicData, X, i, t, n_states, affected_override=nothing)
        # At the final timepoint there is no t -> t+1 move to be informative about.
        t == data.n_timepoints && return ones(n_states)
        ids = affected_override === nothing ? affected_ids(data, t, i) : affected_override

        current_state = X[t, i]
        logw = zeros(Float64, n_states)

        for s in 1:n_states
            X[t, i] = s
            apply_summaries!(data.derived_summaries, model, data, X, s, i, t, false)

            acc = 0.0
            for j in ids
                # A neighbour is only informative about the focal if it HAS a
                # `t -> t+1` move for the model to explain. Outside `j`'s own
                # sampling period there is none: `epidemic_loglik` scores `j`'s
                # steps over `first_t(j) : last_t(j) - 1` and nothing else, so a
                # term scored here for any other `t` is not in the target density
                # at all — and `X[t + 1, j]` is a cell the model never defines and
                # iFFBS never writes.
                #
                # This is not a judgement about what the user's
                # `affected_individuals` "meant". It reads `sampling_period`,
                # which the package already owns, and it keeps the filter scoring
                # exactly the factors `epidemic_loglik` scores. Skipping is exact
                # in the same sense `coupled_mask` is.
                #
                # It bit a large model, silently, and had to be found with
                # `check_iffbs_exact`: `Xinit` fills unmonitored cells with the
                # SUSCEPTIBLE state, so an out-of-window neighbour read as a live
                # groupmate making an `S -> S` move: a phantom susceptible whose
                # "failure to get infected" was evidence against the focal being
                # infectious. Measured: the focal's `I` weight pushed 0.575 ->
                # 0.331, a systematic downward bias on prevalence over 68% of the
                # population. The Julia reference avoids it a different way, by
                # keeping a `-10` "not monitored" sentinel that its liveness gate
                # rejects; we cannot copy that, because the package must not
                # assume which states count as "live".
                @inbounds begin
                    first_j, last_j = data.sampling_period[j]
                    (first_j <= t && t < min(last_j, data.n_timepoints)) || continue
                end
                # A neighbour whose realised move is not one the focal can
                # influence has the same probability under every candidate state,
                # so it contributes an identical constant that cancels on
                # normalisation. Skipping it is exact, not an approximation: and
                # it saves building that neighbour's whole transition matrix.
                if coupled_mask !== nothing
                    @inbounds coupled_mask[X[t, j], X[t + 1, j]] || continue
                end
                acc += max(neighbor_logprob(model, data, X, j, t, i), min_logprob)
            end

            apply_summaries!(data.derived_summaries, model, data, X, s, i, t, true)
            logw[s] = acc
        end

        X[t, i] = current_state
        if normalize
            logw .-= maximum(logw)
        end
        exp.(logw)
    end

    rest_contribution
end
