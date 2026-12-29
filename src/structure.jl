# What a model is made of, for drawing it: its transitions as they were written, and
# which parameters each part of it reads. The drawing is in
# ext/EpidemicTrajectoriesStateDiagramsExt.jl.

# Stands in for the parameters and notes the names read from it.
struct _Reads{NT<:NamedTuple}
    values::NT
    seen::Set{Symbol}
end
function Base.getproperty(r::_Reads, s::Symbol)
    push!(getfield(r, :seen), s)
    getproperty(getfield(r, :values), s)
end
Base.getindex(r::_Reads, s::Symbol) = getproperty(r, s)
Base.propertynames(r::_Reads) = keys(getfield(r, :values))
Base.keys(r::_Reads) = keys(getfield(r, :values))
Base.haskey(r::_Reads, s::Symbol) = haskey(getfield(r, :values), s)
_param_eltype(r::_Reads) = _param_eltype(getfield(r, :values))

# The rate signature adds nothing to a drawing, nor does the head of an explicit function.
_rate_label(s) = replace(s, r"^\((?:model|m), .*?\)\s*->\s*" => "", r"\(model, data, i, t(?:, shared)?\)" => "")

# Cells to try: individuals through the whole data set, times through each window.
function _some_cells(data)
    cells = Tuple{Int,Int}[]
    for i in unique(round.(Int, range(1, data.n_individuals; length=min(data.n_individuals, 60))))
        lo, hi = data.sampling_period[i]
        hi = min(hi, data.n_timepoints)
        lo <= hi || continue
        append!(cells, (i, t) for t in unique(round.(Int, range(lo, hi; length=min(hi - lo + 1, 8)))))
    end
    cells
end

# The parameters `f(model, i, t)` reads in any of `cells`. A cell that throws still counts
# for what it read first.
function _reads(f, pars::NamedTuple, cells)
    seen = Set{Symbol}()
    m = _Reads(pars, seen)
    for (i, t) in cells
        try
            f(m, i, t)
        catch err
            err isa InterruptException && rethrow()
        end
    end
    Symbol[k for k in keys(pars) if k in seen]
end

# With empty aggregates a rate may return before it reads anything.
function _with_unit_aggregates(f, data::EpidemicData)
    kept = map(copy, data.aggregates)
    try
        foreach(a -> fill!(a, one(eltype(a))), data.aggregates)
        f()
    finally
        foreach(copyto!, data.aggregates, kept)
    end
end
_with_unit_aggregates(f, data) = f()

"""
    model_parts(data; pars, step_logprob=nothing) -> Vector{NamedTuple}

The parts of a model and the parameters each one reads: a `(; name, moves, reads, formula)` for every
rate written in `@transitions`, the `@shared` values, the survival probability, the starting
state and the observation model. `pars` is a `NamedTuple` of parameters, as the rate functions take it;
any plausible values will do. `formula` is what the part computes, in lines of text taken from
the source of its functions; it is empty if they were typed at the REPL. Give `step_logprob` if the likelihood has its own (a
semi-Markov model): it is a part too, with what it reads beyond the written rates.

The parts are run at some cells of the data and what they read is noted, so a parameter
that only matters under conditions not met in those cells is missed.
"""
function model_parts(data::Union{EpidemicData,LatentHMMData}; pars::NamedTuple, step_logprob=nothing)
    spec = data.trans_mat
    src = spec.source
    cells = _some_cells(data)
    pars = _all_pars(data, pars)
    parts = NamedTuple{(:name, :moves, :reads, :formula),Tuple{String,Vector{Tuple{Symbol,Symbol}},Vector{Symbol},Vector{String}}}[]
    _with_unit_aggregates(data) do
        for text in unique(isempty(src.rates) ? string.("rate ", eachindex(spec.transitions)) : src.rates)
            ks = isempty(src.rates) ? [parse(Int, text[6:end])] : findall(==(text), src.rates)
            died = src.death !== nothing && all(k -> spec.transitions[k][2] == src.death, ks)
            # the rate without its survival factor, when there is one
            from = !died && _bare(spec) !== nothing ? _bare(spec) : spec
            fns = [from.rate_fns[findfirst(==(spec.transitions[k]), from.transitions)] for k in ks]
            shares = _uses_shared(fns, from.shared, pars, data, cells)
            reads = _reads(pars, cells) do m, i, t
                sh = _step_shared(from.shared, shares ? m : pars, data, i, t)
                foreach(f -> _rate(f, sh, m, data, i, t), fns)
            end
            name = died && startswith(text, "1 - ") ? src.survival : text
            label = _rate_label(name)
            formula = isempty(src.rates) ? _formula(fns[1], "rate") : _rate_formula(name, fns[1], label)
            push!(parts, (; name=label, moves=spec.transitions[ks], reads, formula))
        end
        if spec.shared !== nothing
            reads = _reads((m, i, t) -> _step_shared(spec.shared, m, data, i, t), pars, cells)
            push!(parts, (; name="shared", moves=Tuple{Symbol,Symbol}[], reads, formula=_formula(spec.shared, "shared")))
        end
        X = ones(Int, data.n_timepoints, data.n_individuals)
        if step_logprob !== nothing
            moves, reads = _step_reads(step_logprob, data, pars, cells, X)
            name = string(nameof(step_logprob))
            push!(parts, (; name=startswith(name, "#") ? "step_logprob" : name, moves, reads,
                            formula=_formula(step_logprob, name; skip=Symbol.([src.rates; src.survival]))))
        end
        push!(parts, (; name="starting state", moves=Tuple{Symbol,Symbol}[], reads=_reads(pars, cells) do m, i, t
            _start(data, m, X, i, t)
        end, formula=_formula(data.starting_state, "start")))
        push!(parts, (; name="observation", moves=Tuple{Symbol,Symbol}[], reads=_reads(pars, cells) do m, i, t
            _observe(data, m, X, i, t)
        end, formula=_observation_formula(data)))
    end
    parts
end

# Do any of the rates read what `@shared` gives them? If it cannot be told, yes.
function _uses_shared(fns, shared, pars, data, cells)
    shared === nothing && return false
    tried = false
    for (i, t) in cells
        sh = _step_shared(shared, pars, data, i, t)
        sh === nothing && continue
        sh isa NamedTuple || return true
        seen = Set{Symbol}()
        try
            foreach(f -> _rate(f, _Reads(sh, seen), pars, data, i, t), fns)
        catch err
            err isa InterruptException && rethrow()
            return true
        end
        isempty(seen) || return true
        tried = true
    end
    !tried
end

# The moves a step function scores with parameters the written rates do not read, and those.
function _step_reads(slp, data, pars, cells, X)
    moves, reads = Tuple{Symbol,Symbol}[], Set{Symbol}()
    code(s) = findfirst(==(s), data.state_space)
    inside = [(i, t) for (i, t) in cells if t < data.n_timepoints]
    for (a, b) in data.trans_mat.transitions
        step(f) = _reads(pars, inside) do m, i, t
            X[1:t, i] .= code(a)
            X[t+1:end, i] .= code(b)
            f(m, data, X, i, t)
        end
        more = setdiff(step(slp), step(default_step_logprob))
        isempty(more) && continue
        push!(moves, (a, b))
        union!(reads, more)
    end
    fill!(X, 1)
    moves, Symbol[k for k in keys(pars) if k in reads]
end

# The step function a likelihood was built with, if not the default one.
function _own_step(ll)
    for f in (:step_logprob, :slp)
        hasfield(typeof(ll), f) || continue
        slp = getfield(ll, f)
        return slp === nothing || slp === default_step_logprob ? nothing : slp
    end
    nothing
end

_bare(spec::TransitionSpec) = spec.coupling
_bare(::WeightSpec) = nothing
_all_pars(::EpidemicData, pars) = pars
_all_pars(d::LatentHMMData, pars) = d.per_evaluation === nothing ? pars : merge(pars, d.per_evaluation(pars, d))
function _observation_formula(data)
    f = _observation(data)
    out = _formula(f, "weight")
    def = _definition(f)
    data isa EpidemicData && data.observation_weight !== nothing && def !== nothing && length(def.args) == 6 || return out
    # the states by name: `s == 3` as `s == I`
    s = def.args[6]
    named(m) = (k = parse(Int, match(r"\d+$", m).match);
                k in eachindex(data.state_space) ? replace(m, r"\d+$" => String(data.state_space[k])) : m)
    map(l -> replace(l, Regex("\\b$s [=!]= \\d+") => named), out)
end
_observation(data::EpidemicData) = something(data.observation_weight, data.observation_process)
_observation(data::LatentHMMData) = data.observation isa _ScalarObs ? data.observation.w : data.observation
_start(data::EpidemicData, m, X, i, t) = data.starting_state(m, data, X, i, t)
_start(data::LatentHMMData, m, X, i, t) = data.starting_state(m, data, i)
function _observe(data::EpidemicData, m, X, i, t)
    data.observation_weight === nothing && return data.observation_process(m, data, X, i, t)
    now = X[t, i]
    for s in 1:data.n_states
        X[t, i] = s
        data.observation_weight(m, data, X, i, t, s)
    end
    X[t, i] = now
end
function _observe(data::LatentHMMData, m, X, i, t)
    sh = data.observation_shared === nothing ? nothing : data.observation_shared(m, data, i, data.shared_key(t))
    data.observation(m, data, i, t, sh)
end

# Can an individual's state change another's chance of this move? The mask marks every move out
# of a state with a coupled one, as they sum to one; deaths and stays are left out here.
function _coupled(data::EpidemicData, from, to)
    from == to && return false
    to === data.trans_mat.source.death && return false
    data.coupled_mask === nothing && return false
    aff = data.affected_individuals
    aff === nothing || any(!isempty, aff) || return false
    code(s) = findfirst(==(s), data.state_space)
    data.coupled_mask[code(from), code(to)]
end
_coupled(data, from, to) = false
