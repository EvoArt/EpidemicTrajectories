# The model specification: which states exist, which transitions are allowed,
# and the rate of each.
#
# A rate is `(model, data, i, t) -> probability`. Anything it needs beyond the
# parameters it reads off `data`, so the package places no constraint on what
# a rate may depend on.

# What was written in `@transitions`, for drawing the model. `rates[k]` goes with
# `transitions[k]`; with `@survival` it is the rate without the survival factor, and the
# rows it added have the text "1 - survival". Empty for a spec built by hand.
# The text is in the type, so that it takes no room in a spec: the sampler copies specs in its
# inner loop.
struct SpecSource{rates,survival,death,shared} end
SpecSource(rates, survival, death, shared) =
    SpecSource{Tuple(Symbol.(rates)),Symbol(survival),death,Symbol(shared)}()
SpecSource() = SpecSource(String[], "", nothing, "")
Base.getproperty(::SpecSource{R,S,D,H}, name::Symbol) where {R,S,D,H} =
    name === :rates ? String[String(r) for r in R] : name === :survival ? String(S) :
    name === :death ? D : name === :shared ? String(H) : error("no field $name")

"""
    TransitionSpec(states, transitions, rate_fns[, coupling[, shared]])

The allowed state transitions of a model and their rates. `states` lists the state
names in the order that fixes their integer encoding (state `k` in a trajectory
`X` means `states[k]`). `transitions[k]` is the `(from, to)` pair for
`rate_fns[k]`, each rate a function `(model, data, i, t) -> probability`. Each
state's self-transition is the probability its declared transitions leave.

`rate_fns` is a `Tuple`, and the type is parameterised on it, so each rate's own
concrete function type is known. That is a performance decision, not a style one:
as a `Vector{Function}` every rate call in `transition_matrix_at` — the hub of the
whole package, called for every individual at every timepoint, would be a runtime
dispatch returning `Any`, and the arithmetic on the result would box.

## The `coupling` view (survival-free rates)

`coupling` holds a second, survival-free view of the transitions, used only by the
coupling term (`make_rest_contribution`). It exists to fix a subtle bug: `@survival`
scales every live transition by `survival` and adds `* -> death` rows, so the main
`rate_fns` compute `survival * infection`. But the coupling asks "how does the
FOCAL change a neighbour's move probability", and the focal influences only the
INFECTION factor, never the neighbour's own survival. Scoring the neighbour through
the survival-scaled probability lets a small `survival` destroy the infection signal
— when `survival * infection` underflows to `0.0`, every focal candidate is scored
identically and the coupling goes flat, silently degenerating the chain.

So `@survival` stashes the UN-scaled infection/progression transitions (no death
rows) here, and the coupling evaluates neighbours against these bare rates. Survival
never enters the coupling, so it cannot annihilate the signal. When there is no
`@survival`, `coupling === nothing` and the coupling falls back to the full spec
(correct, since there is no survival factor to strip).

## Shared step values

Several rates out of one `(i, t)` often need the same quantities: a death
probability that scales every live move, a hazard built from covariates. Written
rate by rate, each is recomputed once per rate that uses it, and under
forward-mode AD every repeat carries the full set of partials.

`shared`, when given, is a function `(model, data, i, t) -> value` evaluated
once per `(i, t)`; every rate is then called as `rate(model, data, i, t, shared)`
and reads what it needs from that value (typically a `NamedTuple`). Like a rate,
it may read the parameters, the data and `(i, t)`. Where the package re-adds the
focal individual to the aggregates before evaluating a rate (the latent
sampler's coupling term), `shared` is recomputed after that adjustment, so one
that reads an aggregate is still exact there.

Build one with [`@transitions`](@ref) rather than calling this directly.
"""
struct TransitionSpec{RF<:Tuple,C,S,T<:SpecSource}
    states::Vector{Symbol}
    transitions::Vector{Tuple{Symbol,Symbol}}
    rate_fns::RF
    coupling::C            # a survival-free TransitionSpec, or `nothing`
    shared::S              # `(model, data, i, t) -> values` for every rate, or `nothing`
    source::T
end
# Shorter constructors: no separate coupling view (coupling === nothing means "use
# the full spec", which is correct whenever there is no survival factor), no
# shared step values, and no source text.
TransitionSpec(states, transitions, rate_fns, coupling, shared) =
    TransitionSpec(states, transitions, rate_fns, coupling, shared, SpecSource())
TransitionSpec(states, transitions, rate_fns) =
    TransitionSpec(states, transitions, rate_fns, nothing, nothing)
TransitionSpec(states, transitions, rate_fns, coupling) =
    TransitionSpec(states, transitions, rate_fns, coupling, nothing)

"""
    WeightSpec(states, transitions, weight_fns, shared)

Transitions whose values are non-negative weights rather than probabilities, from
`@transitions ... :weights`. A weight may be a probability times a density, so it
can exceed one and a row need not sum to one. Nothing is clamped and nothing is
filled in: a self-transition exists only if it is declared.

Used by [`latent_hmm_data`](@ref). The other model classes take a
[`TransitionSpec`](@ref) only.
"""
struct WeightSpec{RF<:Tuple,S,T<:SpecSource}
    states::Vector{Symbol}
    transitions::Vector{Tuple{Symbol,Symbol}}
    rate_fns::RF
    shared::S
    source::T
end
WeightSpec(states, transitions, rate_fns, shared) =
    WeightSpec(states, transitions, rate_fns, shared, SpecSource())

# Rates may be written at three levels of sugar, in decreasing order of brevity:
#
#   S -> I = infection_func                      # a bare name: called for you
#   S -> I = infection_func * survival_func      # composed with arithmetic
#   S -> I = 1 / model.m                         # a bare expression
#   S -> I = (model, data, i, t) -> ...          # an explicit lambda (the fallback)
#
# All four end up as a function `(model, data, i, t) -> probability`. The bare-name
# and composition forms work by rewriting every bare rate-function name in the
# expression into a call, so `f * g` becomes
# `(model,data,i,t) -> f(model,data,i,t) * g(model,data,i,t)`.
#
# A name is treated as a rate function to call if it is not a local of the rate
# signature (`model`, `data`, `i`, `t`), not a known arithmetic operator, and not
# a dotted access such as `model.m`. This is a heuristic; a user whose model
# defeats it can always drop to the explicit-lambda fallback.

const _RATE_ARGS = (:model, :data, :i, :t)
# With a `@shared` line, every rate also receives the step's shared values.
const _SHARED_RATE_ARGS = (:model, :data, :i, :t, :shared)

# Operators and functions that must not be rewritten into rate calls.
const _RATE_SAFE_CALLS = Set{Symbol}([
    :+, :-, :*, :/, :^, :\,
    :exp, :log, :log1p, :expm1, :sqrt, :abs, :inv,
    :min, :max, :clamp, :ifelse,
    :zero, :one, :float, :Float64,
])

# Rewrite bare rate-function names into calls with the rate signature `args`.
_sugar_rate(x, args = _RATE_ARGS) = x
function _sugar_rate(x::Symbol, args = _RATE_ARGS)
    (x in args || x in _RATE_SAFE_CALLS) && return x
    # A bare name in rate position: call it with the rate signature. Inlined, as
    # it runs at every step of every individual (see `_build_loglik`).
    return :(@inline($x($(args...))))
end
function _sugar_rate(ex::Expr, args = _RATE_ARGS)
    # `model.m`, `data.aggregates[...]` etc: leave the field/index path alone.
    ex.head === :. && return ex
    sub(x) = _sugar_rate(x, args)
    if ex.head === :call
        f = ex.args[1]
        # An explicit call like `infection_func(model, data, i, t)` stays as written;
        # only its ARGUMENTS get the sugar treatment (they may contain bare names).
        if f isa Symbol && !(f in _RATE_SAFE_CALLS)
            return ex
        end
        # An arithmetic/known call: sugar the arguments, keep the operator.
        return Expr(:call, f, map(sub, ex.args[2:end])...)
    end
    if ex.head === :ref
        # `arr[idx]`: sugar the indices but not the array name itself.
        return Expr(:ref, ex.args[1], map(sub, ex.args[2:end])...)
    end
    return Expr(ex.head, map(sub, ex.args)...)
end

# Wrap a rate into the full signature. An explicit lambda is used exactly as
# written (the power-user fallback); anything else is sugared.
function _wrap_rate_expr(rate, args = _RATE_ARGS)
    (rate isa Expr && rate.head == :->) && return rate
    return :(($(args...),) -> ($(_sugar_rate(rate, args))))
end

# The source of a transition line is either one state (`S -> I`) or several
# (`(S,E,I) -> D`), the latter expanding to one transition per source.
_source_states(from::Symbol) = (from,)
function _source_states(from::Expr)
    from.head === :tuple || error("Transition source must be a state or a tuple of states, got: $from")
    all(x -> x isa Symbol, from.args) || error("Grouped transition source must be bare state names, got: $from")
    return Tuple(from.args)
end

# An explicit `(model, data, i, t) -> ...` function, called with the rate
# arguments, so that `@survival` can multiply it like any other rate expression.
# Anything else is returned unchanged.
_called_rate(rate, args) = (rate isa Expr && rate.head == :->) ? Expr(:call, rate, args...) : rate

# Parse the body of `@transitions`. Each line is `A -> B = rate`, which Julia
# reads as `A -> (B = rate)`: an arrow whose body block holds the assignment. An
# `@survival` line is pulled out and applied to every transition (see below).
# `args` is the rate signature, needed to call explicit functions under `@survival`.
function _parse_transition_block(block, args = _RATE_ARGS)
    lines = [x for x in block.args if !(x isa LineNumberNode)]
    transitions = Tuple{Symbol,Symbol,Any}[]
    survival_expr = nothing
    death_state = nothing

    for line in lines
        if line isa Expr && line.head == :macrocall && line.args[1] == Symbol("@survival")
            length(line.args) >= 3 || error("@survival needs at least a survival expression")
            survival_expr = line.args[3]
            if length(line.args) >= 4
                kw = line.args[4]
                if kw isa Expr && kw.head == :(=) && kw.args[1] == :death
                    # `death=:D` gives a QuoteNode; `death=D` a bare Symbol. Accept
                    # both and carry the state name as a plain Symbol.
                    death_state = kw.args[2] isa QuoteNode ? kw.args[2].value : kw.args[2]
                end
            end
            (death_state isa Symbol) ||
                error("@survival requires `death=:State` naming the death state, got: $(death_state)")
            continue
        end

        (line isa Expr && line.head == :(->)) || error("Transition line must look like `A -> B = rate`")
        from = line.args[1]
        rhs = line.args[2]
        assign = rhs isa Expr && rhs.head == :block ? first(filter(x -> !(x isa LineNumberNode), rhs.args)) : rhs
        (assign isa Expr && assign.head == :(=)) || error("Transition line must include `= rate`")
        to = assign.args[1]
        rate = assign.args[2]
        # A grouped source `(S,E,I) -> D = rate` expands to one transition per
        # source state, each with the same rate.
        for f in _source_states(from)
            push!(transitions, (f, to, rate))
        end
    end

    # The bare (survival-free) transitions: the infection/progression moves exactly
    # as written, before any survival scaling and before the death rows are added.
    # This is what the coupling term uses (see `TransitionSpec`'s `coupling` field).
    # `nothing` when there is no `@survival` (then the full spec IS survival-free).
    bare_transitions = survival_expr === nothing ? nothing : copy(transitions)

    # `@survival p death=:D` means every non-death transition is conditional on
    # surviving the step (its rate is scaled by `p`), and every live state gains a
    # transition to the death state with the leftover probability `1 - p`.
    if survival_expr !== nothing
        surv = _called_rate(survival_expr, args)
        transitions = map(transitions) do (from, to, rate)
            to == death_state ? (from, to, rate) :
                (from, to, :(($surv) * ($(_called_rate(rate, args)))))
        end
        # Every live state can die, not just the ones that happen to appear as a
        # source above, an absorbing state like `I` (which only ever appears as a
        # destination) still needs its `I -> D`. So collect the live states from
        # both sides of every transition.
        live_states = Symbol[]
        for (from, to, _) in transitions
            for s in (from, to)
                s == death_state && continue
                s in live_states || push!(live_states, s)
            end
        end
        for s in live_states
            if !any(t -> t[1] == s && t[2] == death_state, transitions)
                push!(transitions, (s, death_state, :(1 - ($surv))))
            end
        end
    end

    return transitions, bare_transitions
end

_no_lines(x) = x
_no_lines(x::Expr) = x.head == :block && count(a -> !(a isa LineNumberNode), x.args) == 1 ?
    _no_lines(only(filter(a -> !(a isa LineNumberNode), x.args))) :
    Expr(x.head, map(_no_lines, filter(a -> !(a isa LineNumberNode), x.args))...)

# The text of each transition as written, in the order of `trs`.
function _spec_source(trs, bare, block, shared)
    text(x) = replace(string(_no_lines(x)), r"\s+" => " ")
    survival, death, died = "", nothing, ""
    for line in block.args
        line isa Expr && line.head == :macrocall && line.args[1] == Symbol("@survival") || continue
        survival = text(line.args[3])
        died = text(Expr(:call, :-, 1, line.args[3]))
        d = line.args[4].args[2]
        death = d isa QuoteNode ? d.value : d
    end
    written = bare === nothing ? trs : bare
    rates = map(trs) do (from, to, _)
        k = findfirst(t -> t[1] == from && t[2] == to, written)
        k === nothing ? died : text(written[k][3])
    end
    SpecSource(rates, survival, death, shared === nothing ? "" : text(shared))
end

"""
    @survival expr death=:State

Declare, inside a [`@transitions`](@ref) block, that every step is conditional on
survival: each non-death transition's rate is scaled by `expr`, and **every** live
state gains a transition to `death` with the remaining probability `1 - expr` —
including states that never appear as the source of a declared transition.

`expr` is a rate, so it takes the usual sugar: a bare function name, a composition,
or an explicit `(model, data, i, t)` lambda.

Only meaningful inside `@transitions`, which consumes it while parsing; it expands
to nothing on its own.

# Example
```julia
# S -> E -> I, each step conditional on surviving, and any live state may die
spec = @transitions [:S, :E, :I, :D] begin
    @survival siler_survival death=:D
    S -> E = infection
    E -> I = progression
end
# gives (S,E), (E,I), (S,D), (E,D), (I,D): note the I -> D you never wrote
```
"""
macro survival(args...)
    return nothing
end

"""
    @transitions [state_space] begin
        A -> B = rate
        ...
    end

Declare a model's states, transitions and rates, returning a
[`TransitionSpec`](@ref). Each line reads `A -> B = rate`, where `rate` is either
a bare expression referring to `model`, `data`, `i`, `t` by name, or an explicit
`(model, data, i, t) -> ...` lambda.

Each state's self-transition is the probability its declared transitions leave,
so only the transitions that move an individual need declaring. The state
encoding is the order the state names first appear (state `k` in `X` means
`spec.states[k]`).

# Example
```julia
spec = @transitions begin
    S -> I = infection_func(model, data, i, t)
    I -> S = recovery_func(model, data, i, t)
end
```

A `@shared f` line computes `f(model, data, i, t)` once per `(i, t)` and hands
it to every rate as a fifth argument, `shared` (see [`TransitionSpec`](@ref)).
Use it when several rates need the same quantities:

```julia
step(model, data, i, t) = (; die = 1 - exp(-model.mu * data.age[t, i]))
spec = @transitions [:S, :I, :D] begin
    @shared step
    S -> I = (model, data, i, t, shared) -> (1 - shared.die) * model.beta
    S -> D = (model, data, i, t, shared) -> shared.die
    I -> D = (model, data, i, t, shared) -> shared.die
end
```

A bare rate name `r` is then called as `r(model, data, i, t, shared)`.

With the `:weights` tag the values are weights, not probabilities, and the macro
returns a [`WeightSpec`](@ref): every edge must be declared, self-transitions
included, and `@survival` is not allowed.

```julia
spec = @transitions [:pre, :alive, :dead] :weights begin
    @shared step
    pre -> pre     = shared.stay
    pre -> alive   = shared.enter          # probability x entry density
    alive -> alive = shared.survive
    alive -> dead  = shared.die
    dead -> dead   = 1
end
```
"""
macro transitions(args...)
    # Tags may come before or after the state space.
    rest = [a for a in args if !(a isa QuoteNode)]
    weights = false
    for a in args
        a isa QuoteNode || continue
        tag = a.value
        if tag == :individual
            # The only supported style; accepted for explicitness.
        elseif tag == :weights
            weights = true
        elseif tag in (:auto_self, :no_auto_self)
            error("@transitions takes no :$tag tag: a state's self-transition is " *
                  "always the probability its declared transitions leave")
        else
            error("Unsupported @transitions tag: $tag (expected :individual or :weights)")
        end
    end

    # An optional leading state_space fixes the state NUMBERING (state k in `X`
    # means state_space[k]). Without it the order states first appear in the
    # transitions is used.
    state_space_expr = nothing
    if length(rest) == 2
        state_space_expr = rest[1]
        rest = rest[2:end]
    end
    length(rest) == 1 || error("@transitions expects [tags] [state_space] begin ... end")
    block = rest[1]
    block isa Expr && block.head == :block || error("@transitions body must be begin...end")

    block, shared_expr = _take_shared_line(block)
    rate_args = shared_expr === nothing ? _RATE_ARGS : _SHARED_RATE_ARGS
    shared_val = shared_expr === nothing ? :nothing : esc(shared_expr)

    trs, bare = _parse_transition_block(block, rate_args)
    source = _spec_source(trs, bare, block, shared_expr)
    weights && bare !== nothing &&
        error("@survival does not go with :weights; declare the death edges as weights")
    seen_states = unique(vcat(Symbol[t[1] for t in trs], Symbol[t[2] for t in trs]))
    trans_pairs = [:(($(QuoteNode(t[1])), $(QuoteNode(t[2])))) for t in trs]
    rates = [_wrap_rate_expr(t[3], rate_args) for t in trs]

    states_expr = state_space_expr === nothing ?
        :(Symbol[$(map(QuoteNode, seen_states)...)]) :
        :($(_check_state_space)(collect(Symbol, $(esc(state_space_expr))),
                                Symbol[$(map(QuoteNode, seen_states)...)]))

    # The survival-free coupling view, built over the same state encoding so its
    # indices line up. Only the bare infection/progression moves; the leftover mass
    # is the "stay" probability (e.g. S->S = 1 - foi), which is exactly what the
    # coupling scores a non-moving neighbour against. `nothing` when there was no
    # `@survival`.
    coupling_expr = if bare === nothing
        :nothing
    else
        bare_pairs = [:(($(QuoteNode(t[1])), $(QuoteNode(t[2])))) for t in bare]
        bare_rates = [_wrap_rate_expr(t[3], rate_args) for t in bare]
        :(TransitionSpec($states_expr,
                         Tuple{Symbol,Symbol}[$(bare_pairs...)],
                         ($(map(esc, bare_rates)...),),
                         nothing, $shared_val))
    end

    weights && return quote
        WeightSpec(
            $states_expr,
            Tuple{Symbol,Symbol}[$(trans_pairs...)],
            ($(map(esc, rates)...),),
            $shared_val,
            $source,
        )
    end

    quote
        TransitionSpec(
            $states_expr,
            Tuple{Symbol,Symbol}[$(trans_pairs...)],
            ($(map(esc, rates)...),),
            $coupling_expr,
            $shared_val,
            $source,
        )
    end
end

# Pull an `@shared f` line out of a `@transitions` body, returning the remaining
# block and `f` (or `nothing`).
function _take_shared_line(block)
    shared = nothing
    kept = Any[]
    for x in block.args
        if x isa Expr && x.head == :macrocall && x.args[1] == Symbol("@shared")
            shared === nothing || error("@transitions: more than one @shared line")
            vals = [a for a in x.args[2:end] if !(a isa LineNumberNode)]
            length(vals) == 1 || error("@shared takes one function, `@shared f`")
            shared = vals[1]
        else
            push!(kept, x)
        end
    end
    Expr(:block, kept...), shared
end

# A user-supplied state_space must cover every state the transitions mention; it
# may legitimately contain extra states (e.g. an absorbing state with no declared
# transitions out of it).
function _check_state_space(declared::Vector{Symbol}, seen::Vector{Symbol})
    missing_states = setdiff(seen, declared)
    isempty(missing_states) || error(
        "state_space $(declared) is missing state(s) $(missing_states) used in the transitions")
    return declared
end
