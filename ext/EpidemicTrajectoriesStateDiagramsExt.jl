module EpidemicTrajectoriesStateDiagramsExt

using EpidemicTrajectories
using EpidemicTrajectories: _coupled, _rate_label, model_parts, Field, PerIndividual
import StateDiagramsSVG: StateDiagramsSVG, visualize_model, flow_diagram

const Spec = Union{TransitionSpec,WeightSpec}
const ModelData = Union{EpidemicData,EpidemicTrajectories.LatentHMMData}

"""
    visualize_model(data; pars=nothing, step_logprob=nothing, names=(;), title="Transition model",
                    formulas=(;), titles=(;), labels=(;), priors=true, cards=[]) -> Diagram
    visualize_model(spec::TransitionSpec; names=(;), labels=(;), title="Transition model")

Draw the states and transitions of `data` (from [`epidemic_data`](@ref) or
[`latent_hmm_data`](@ref)), labelled with the rates as written in `@transitions`.

- `pars`: a `NamedTuple` of parameters, as the rate functions take it. With it, a card for
  each part of the model gives its formula and the parameters it reads (see [`model_parts`](@ref), also for `step_logprob`).
- `names`: what to call the states, e.g. `(S="Susceptible", I="Infectious")`.
- `formulas`: what to write in place of the formula of a part, by its name, e.g.
  `(infection=raw"λ + β I ~ \$\\lambda + \\beta I\$", starting_state=nothing)`. A string or a vector
  of them, each with an optional TeX form after ` ~ `; `nothing` leaves the part out. They are
  not checked against the code: compare with [`model_parts`](@ref).
- `titles`: what to call the parts, e.g. `(survival_fn="survival",)`.
- `labels`: the same as `formulas` for the arrows, by the name of the rate or by the move, as in
  `Dict("E -> I" => "progression")`. Text after ` | ` goes under the arrow.
- `priors=false` leaves out the parameters beside each formula.
- `cards`: more cards, `(title, lines)`.

A transition marked "coupled" is one of `coupled_transitions`: its rate depends on the
states of others.
"""
function visualize_model(data::ModelData; pars=nothing, step_logprob=nothing, names=(;), title="Transition model", cards=[],
                         formulas=(;), titles=(;), labels=(;), priors::Bool=true)
    all_cards = NamedTuple[]
    if pars !== nothing
        for p in model_parts(data; pars, step_logprob)
            isempty(p.reads) && isempty(p.formula) || push!(all_cards, part_card(p, string.(p.reads)))
        end
    end
    append!(all_cards, latent_cards(data))
    append!(all_cards, cards)
    isempty(formulas) && isempty(titles) || !isempty(all_cards) ||
        throw(ArgumentError("`formulas` and `titles` need `pars`"))
    draw(data.trans_mat, data.state_space, (a, b) -> _coupled(data, a, b); names, title, labels,
         cards=rewrite(all_cards, formulas, titles, priors))
end
visualize_model(spec::Spec; names=(;), labels=(;), title="Transition model") =
    draw(spec, spec.states, (a, b) -> false; names, title, labels, cards=NamedTuple[])

# `starting_state` and "starting state" are the same part.
key(k) = replace(String(k), "_" => " ")

function check_names(given, known, what)
    for k in keys(given)
        any(==(key(k)), key.(known)) ||
            throw(ArgumentError("no $what called \"$k\"; there is " * join(repr.(unique(known)), ", ")))
    end
end

# The cards with the formulas and titles given in place of their own.
function rewrite(cards, formulas, titles, priors)
    given, called = map((formulas, titles)) do new
        d = Dict{String,Any}(clip(key(k), 34) => v for (k, v) in pairs(new))
        check_names(d, [c.title for c in cards], "part")
        d
    end
    out = NamedTuple[]
    for c in cards
        f = get(given, key(c.title), missing)
        c = (; c..., title=String(get(called, key(c.title), c.title)))
        f === nothing && continue
        ismissing(f) || (c = (; c..., formula=f isa AbstractString ? [f] : collect(String, f)))
        if !priors && haskey(c, :formula)
            isempty(c.formula) && continue
            c = (; c..., lines=String[])
        end
        push!(out, c)
    end
    out
end

function part_card(p, lines)
    note = length(p.moves) > 3 ? "$(length(p.moves)) transitions" :
           join(("$a to $b" for (a, b) in p.moves), ", ")
    (; title=clip(p.name, 34), lines, note, p.formula)
end

latent_cards(::EpidemicData) = NamedTuple[]
function latent_cards(data)
    lines = [string(k, ": ", describe(v)) for (k, v) in pairs(data.latent_decls)]
    isempty(lines) ? NamedTuple[] : [(; title="latent variables", lines)]
end
describe(k::Field) = "$(k.dim == 1 ? "one value" : "$(k.dim) values") per individual at each of $(k.n)"
describe(k::PerIndividual) = "one value per individual"
describe(k) = "shared"

clip(s, n) = length(s) <= n ? s : first(s, n - 1) * "…"

function draw(spec, states, coupled; names, title, labels, cards)
    src = spec.source
    label(k) = isempty(src.rates) ? "rate $k" : clip(_rate_label(src.rates[k]), 40)
    known = String[]
    given = Dict(key(k) => v for (k, v) in pairs(labels))
    moves = map(enumerate(spec.transitions)) do (k, (a, b))
        text, detail = label(k), coupled(a, b) ? "coupled" : ""
        # a death is labelled "1 - survival", and goes by the name of the survival function
        called = ["$a -> $b", startswith(text, "1 - ") ? text[5:end] : text]
        append!(known, called)
        for name in called
            haskey(given, key(name)) || continue
            parts = split(given[key(name)], " | "; limit=2)
            text = String(parts[1])
            length(parts) == 2 && (detail = String(parts[2]))
            break
        end
        (; from=a, to=b, label=text, detail)
    end
    check_names(labels, known, "transition")
    flow_diagram([s => String(get(names, s, "")) for s in states], moves; title, cards,
                 sink=sink(spec), subtitle=src.death === nothing ? "" : "moves are conditional on surviving the step")
end

# The death state, or else a state nothing leaves that several others lead to.
function sink(spec)
    spec.source.death === nothing || return spec.source.death
    for s in spec.states
        any(t -> t[1] == s && t[2] != s, spec.transitions) && continue
        count(t -> t[2] == s && t[1] != s, spec.transitions) > 1 && return s
    end
    nothing
end

end
