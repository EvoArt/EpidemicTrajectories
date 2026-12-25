# The coupling term with equal neighbours scored once.
#
# `make_rest_contribution` scores every neighbour under every state the focal might
# be in. Most of that is repeated: neighbours with the same covariates give the same
# number, some of their moves do not depend on anyone, and some of the focal's states
# look the same from outside (S and E, usually). All three are properties of the
# user's functions and data, not of X or the parameters, so they are found once, by
# scoring neighbours at random parameters and random aggregates and comparing bits.

const _N_PROBES = 6            # random (parameters, aggregates) pairs per neighbour
const _N_FIRST_CHECKS = 2000   # cells compared with the full sum at the start, then 1 in 64

mutable struct DistinctCoupling{F,G,M} <: Function
    const full::F              # the `make_rest_contribution` it stands in for
    const nlp::G
    const mask::M
    const min_logprob::Float64
    const rng::Random.Xoshiro
    moves::Matrix{Int}         # (from, to) -> row of `class`, 0 when not coupled
    class::Array{Int32,3}      # [move, t, j]; 0 when the move does not depend on the aggregates
    alike::Vector{Int}         # the first state each focal state is indistinguishable from
    w::Vector{Float64}
    keys::Vector{Int32}        # this cell's distinct neighbours: class, one of them, how many
    who::Vector{Int}
    n::Vector{Int}
    calls::Int
    built::Bool
    enabled::Bool
end

DistinctCoupling(full, nlp, mask; min_logprob=-1e12, seed=1) =
    DistinctCoupling(full, nlp, mask, Float64(min_logprob), Random.Xoshiro(seed),
                     zeros(Int, 0, 0), zeros(Int32, 0, 0, 0), Int[], Float64[],
                     Int32[], Int[], Int[], 0, false, true)

function (c::DistinctCoupling)(model, data::EpidemicData, X, i, t, n_states, affected=nothing)
    c.enabled || return c.full(model, data, X, i, t, n_states, affected)
    c.built || _build!(c, model, data, X)
    c.enabled || return c.full(model, data, X, i, t, n_states, affected)
    w = fill!(c.w, 1.0)
    (t == data.n_timepoints || data.affected_individuals === nothing) && return w
    ids = affected === nothing ? data.affected_individuals[t, i] : affected

    nk = _distinct_neighbors!(c, data, X, ids, t)
    if nk > 0
        now = X[t, i]
        top = -Inf
        @inbounds for s in 1:n_states
            if c.alike[s] != s
                w[s] = w[c.alike[s]]
                continue
            end
            X[t, i] = s
            apply_summaries!(data.derived_summaries, model, data, X, s, i, t, false)
            acc = 0.0
            for k in 1:nk
                acc += c.n[k] * max(c.nlp(model, data, X, c.who[k], t, i), c.min_logprob)
            end
            apply_summaries!(data.derived_summaries, model, data, X, s, i, t, true)
            w[s] = acc
            top = max(top, acc)
        end
        X[t, i] = now
        @inbounds for s in 1:n_states
            w[s] = c.alike[s] == s ? exp(w[s] - top) : w[c.alike[s]]
        end
    end

    c.calls += 1
    if c.calls <= _N_FIRST_CHECKS || c.calls % 64 == 0
        full = c.full(model, data, X, i, t, n_states, affected)
        if !isapprox(w, full; rtol=1e-8, atol=1e-8)
            _give_up!(c, "it disagreed with the full sum")
            return full
        end
    end
    w
end

function _distinct_neighbors!(c::DistinctCoupling, data, X, ids, t)
    nk = 0
    T = data.n_timepoints
    @inbounds for j in ids
        first_j, last_j = data.sampling_period[j]
        (first_j <= t && t < min(last_j, T)) || continue
        m = c.moves[X[t, j], X[t + 1, j]]
        m == 0 && continue
        key = c.class[m, t, j]
        key == 0 && continue
        k = 1
        while k <= nk && c.keys[k] != key
            k += 1
        end
        if k > nk
            nk = k
            if k > length(c.keys)
                push!(c.keys, key); push!(c.who, j); push!(c.n, 1)
            else
                c.keys[k] = key; c.who[k] = j; c.n[k] = 1
            end
        else
            c.n[k] += 1
        end
    end
    nk
end

function _give_up!(c::DistinctCoupling, why)
    c.enabled = false
    @warn "epidemic_data: `distinct_neighbors` is off from here on, because $why. " *
          "The full coupling term is used instead (slower)."
    nothing
end

# ---- the search ----

function _build!(c::DistinctCoupling, model, data::EpidemicData, X)
    c.built = true
    focal = data._focal[]
    kept = deepcopy(data.aggregates)
    Xs = Matrix{Int}(X)
    data._focal[] = -1
    try
        _find_classes!(c, model, data, Xs)
        _find_alike!(c, model, data, Xs)
    catch err
        err isa InterruptException && rethrow()
        _give_up!(c, "scoring neighbours at random aggregates failed ($(typeof(err)))")
    finally
        foreach(copyto!, values(data.aggregates), values(kept))
        data._focal[] = focal
    end
    nothing
end

# Any value an aggregate holds now may be read from any of its cells.
_scramble!(rng, a::AbstractArray{<:Integer}, src) =
    (lo = minimum(src); hi = max(maximum(src), lo + 1); map!(_ -> rand(rng, lo:hi), a, a))
_scramble!(rng, a::AbstractArray{<:AbstractFloat}, src) =
    (lo = minimum(src); hi = maximum(src); hi = hi > lo ? hi : lo + 1;
     map!(_ -> lo + (hi - lo) * rand(rng), a, a))
function _scramble!(c::DistinctCoupling, data, kept)
    foreach((a, b) -> isempty(a) || _scramble!(c.rng, a, b), values(data.aggregates), values(kept))
end

_step_range(data, j) = first(data.sampling_period[j]):(min(last(data.sampling_period[j]), data.n_timepoints) - 1)

function _find_classes!(c::DistinctCoupling, model, data, X)
    N, T, M = data.n_states, data.n_timepoints, data.n_individuals
    c.moves = zeros(Int, N, N)
    pairs = [(a, b) for a in 1:N for b in 1:N if c.mask === nothing || c.mask[a, b]]
    for (m, (a, b)) in enumerate(pairs)
        c.moves[a, b] = m
    end
    c.w = zeros(N)
    sig = zeros(UInt64, length(pairs), T, M)
    first_ = zeros(length(pairs), T, M)
    moved = falses(length(pairs), T, M)
    kept = deepcopy(data.aggregates)
    for probe in 1:_N_PROBES
        # The parameters are held for two probes, so a score that moves between them
        # moved because of the aggregates.
        isodd(probe) && (model = _probe_model(c, model))
        _scramble!(c, data, kept)
        _score_all!(sig, first_, moved, c.nlp, model, data, X, pairs, isodd(probe))
    end
    ids = Dict{UInt64,Int32}()
    c.class = zeros(Int32, length(pairs), T, M)
    for k in eachindex(sig)
        moved[k] && (c.class[k] = get!(ids, sig[k], Int32(length(ids) + 1)))
    end
    foreach(copyto!, values(data.aggregates), values(kept))
end

_probe_model(c, model) = _perturb(c.rng, model, 0.2)

function _score_all!(sig, first_, moved, nlp::F, model, data, X, pairs, is_first) where {F}
    @inbounds for j in 1:data.n_individuals, t in _step_range(data, j)
        from, to = X[t, j], X[t + 1, j]
        for (m, (a, b)) in enumerate(pairs)
            X[t, j] = a; X[t + 1, j] = b
            v = Float64(nlp(model, data, X, j, t, j))
            sig[m, t, j] = hash(v, sig[m, t, j])
            is_first ? (first_[m, t, j] = v) : (moved[m, t, j] |= v != first_[m, t, j])
        end
        X[t, j] = from; X[t + 1, j] = to
    end
end

# Two focal states are alike when no neighbour's score, for any move, tells them apart.
function _find_alike!(c::DistinctCoupling, model, data, X)
    N = data.n_states
    pairs = [(a, b) for a in 1:N for b in 1:N if c.moves[a, b] > 0]
    alike = trues(N, N)
    kept = deepcopy(data.aggregates)
    for _ in 1:2
        m = _probe_model(c, model)
        _scramble!(c, data, kept)
        _compare_states!(alike, c.nlp, c.class, m, data, X, pairs)
    end
    c.alike = [findfirst(s2 -> alike[s2, s], 1:s) for s in 1:N]
    foreach(copyto!, values(data.aggregates), values(kept))
end

function _compare_states!(alike, nlp::F, class, model, data, X, pairs) where {F}
    N = data.n_states
    v = zeros(N)
    seen = Set{Int32}()
    # Only states not yet told apart are worth scoring.
    open_ = [s for s in 1:N if count(@view alike[:, s]) > 1]
    for i in 1:data.n_individuals, t in _step_range(data, i)
        isempty(open_) && return
        now = X[t, i]
        empty!(seen)
        for j in data.affected_individuals[t, i]
            t in _step_range(data, j) || continue
            from, to = X[t, j], X[t + 1, j]
            for (m, (a, b)) in enumerate(pairs)
                key = class[m, t, j]
                (key == 0 || key in seen) && continue
                push!(seen, key)
                X[t, j] = a; X[t + 1, j] = b
                for s in open_
                    X[t, i] = s
                    apply_summaries!(data.derived_summaries, model, data, X, s, i, t, false)
                    v[s] = nlp(model, data, X, j, t, i)
                    apply_summaries!(data.derived_summaries, model, data, X, s, i, t, true)
                end
                split = false
                for s in open_, s2 in open_
                    alike[s, s2] && v[s] != v[s2] && (alike[s, s2] = false; split = true)
                end
                split && (open_ = [s for s in 1:N if count(@view alike[:, s]) > 1])
            end
            X[t, j] = from; X[t + 1, j] = to
        end
        X[t, i] = now
    end
end
