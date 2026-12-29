module EpidemicTrajectoriesStateDiagramsExt

using EpidemicTrajectories
using EpidemicTrajectories: _coupled, _rate_label, model_parts, Field, PerIndividual
import StateDiagramsSVG: StateDiagramsSVG, visualize_model, flow_diagram

const Spec = Union{TransitionSpec,WeightSpec}
const ModelData = Union{EpidemicData,EpidemicTrajectories.LatentHMMData}

"""
    visualize_model(data; pars=nothing, step_logprob=nothing, names=(;), title="Transition model", cards=[]) -> Diagram
    visualize_model(spec::TransitionSpec; names=(;), title="Transition model")

Draw the states and transitions of `data` (from [`epidemic_data`](@ref) or
[`latent_hmm_data`](@ref)), labelled with the rates as written in `@transitions`.

- `pars`: a `NamedTuple` of parameters, as the rate functions take it. With it, a card for
  each part of the model gives its formula and the parameters it reads (see [`model_parts`](@ref), also for `step_logprob`).
- `names`: what to call the states, e.g. `(S="Susceptible", I="Infectious")`.
- `cards`: more cards, `(title, lines)`.

A transition marked "coupled" is one of `coupled_transitions`: its rate depends on the
states of others.
"""
function visualize_model(data::ModelData; pars=nothing, step_logprob=nothing, names=(;), title="Transition model", cards=[])
    all_cards = NamedTuple[]
    if pars !== nothing
        for p in model_parts(data; pars, step_logprob)
            isempty(p.reads) && isempty(p.formula) || push!(all_cards, part_card(p, string.(p.reads)))
        end
    end
    append!(all_cards, latent_cards(data))
    append!(all_cards, cards)
    draw(data.trans_mat, data.state_space, (a, b) -> _coupled(data, a, b); names, title, cards=all_cards)
end
visualize_model(spec::Spec; names=(;), title="Transition model") =
    draw(spec, spec.states, (a, b) -> false; names, title, cards=NamedTuple[])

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

function draw(spec, states, coupled; names, title, cards)
    src = spec.source
    label(k) = isempty(src.rates) ? "rate $k" : clip(_rate_label(src.rates[k]), 40)
    moves = [(; from=a, to=b, label=label(k), detail=coupled(a, b) ? "coupled" : "")
             for (k, (a, b)) in enumerate(spec.transitions)]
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
