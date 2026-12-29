# What a model is made of, for drawing it.

_st_infection(m, d, i, t) = (M = d.aggregates.n_alive[d.group[i], t]; M == 0 ? 0.0 :
    -expm1(-(m.α[d.group[i]] + m.β * d.aggregates.n_inf[d.group[i], t] / M)))
_st_progression(m, d, i, t) = -expm1(-1 / m.τ)
_st_survival(m, d, i, t) = exp(-m.μ)

_st_shared(model, data, i, t) = (x = model.β * t; return (; x, die=1 - exp(-(model.μ + x))))

_st_simple(m, d, i, t) = 1 - exp(-m.β)

@testset "model structure" begin
    spec = @transitions [:S, :E, :I, :D] begin
        @survival _st_survival death=:D
        S -> E = _st_infection
        E -> I = (model, data, i, t) -> _st_progression(model, data, i, t)
    end
    @test spec.transitions == [(:S, :E), (:E, :I), (:S, :D), (:E, :D), (:I, :D)]
    @test spec.source.rates[1] == "_st_infection"
    @test spec.source.rates[3:5] == fill("1 - _st_survival", 3)
    @test (spec.source.survival, spec.source.death) == ("_st_survival", :D)
    @test EpidemicTrajectories._rate_label(spec.source.rates[2]) == "_st_progression"
    @test isempty(TransitionSpec(spec.states, spec.transitions, spec.rate_fns).source.rates)

    aggs = @aggregate [:S, :E, :I, :D] begin
        @array n_inf Int (2, 10)
        @array n_alive Int (2, 10)
        n_inf[data.group[i], t] += (state == :I)
        n_alive[data.group[i], t] += (state != :D)
    end
    weight(m, d, X, i, t, s) = s == 3 ? m.se : 1 - m.sp
    pars = (; α=[0.1, 0.2], β=0.3, τ=2.0, μ=0.1, ν=0.1, se=0.8, sp=0.9, idle=1.0)
    make(spec; kw...) = epidemic_data(; n_individuals=6, n_timepoints=10, trans_mat=spec, aggregates=aggs,
        group=repeat(1:2, 3), starting_state=(m, d, X, i, t) -> [1 - m.ν, m.ν, 0.0, 0.0],
        observation_weight=weight, coupled_transitions=[(:S, :E)], kw...)
    data = make(spec)
    @test isconcretetype(fieldtype(typeof(data), :trans_mat)) && sizeof(spec.source) == 0
    data.aggregates.n_inf .= 7
    parts = model_parts(data; pars)
    reads = Dict(p.name => p.reads for p in parts)
    @test reads["_st_infection"] == [:α, :β]          # though the aggregates start empty
    @test reads["_st_progression"] == [:τ]            # and not survival's
    @test reads["_st_survival"] == [:μ]
    @test reads["starting state"] == [:ν]
    @test reads["observation"] == [:se, :sp]
    @test all(==(7), data.aggregates.n_inf) && all(==(0), data.aggregates.n_alive)
    @test only(p.moves for p in parts if p.name == "_st_survival") == [(:S, :D), (:E, :D), (:I, :D)]
    @test EpidemicTrajectories._coupled(data, :S, :E)
    @test !EpidemicTrajectories._coupled(data, :S, :D) && !EpidemicTrajectories._coupled(data, :E, :I)

    f = Dict(p.name => p.formula for p in parts)
    @test f["_st_infection"] == ["M = n_alive[group[i], t]",
        "if M == 0", "    _st_infection = 0.0", "else",
        "    _st_infection = 1 - exp(-(α[group[i]] + (β * n_inf[group[i], t]) / M))"]
    @test f["_st_progression"] == ["_st_progression = 1 - exp(-1 / τ)"]
    @test f["_st_survival"] == ["_st_survival = exp(-μ)"]
    @test f["starting state"] == ["start = [1 - ν, ν, 0.0, 0.0]"]
    @test f["observation"] == ["weight = (se if s == I, else 1 - sp)"]

    # a step function of its own: time already spent in E
    function sojourn(m, d, X, i, t)
        X[t, i] == 2 || return EpidemicTrajectories.default_step_logprob(m, d, X, i, t)
        k = 1
        while t - k >= 1 && X[t-k, i] == 2
            k += 1
        end
        log(exp(-m.μ) * (X[t+1, i] == 3 ? m.idle / (k + 1) : 1 - m.idle / (k + 1)))
    end
    own = [p for p in model_parts(data; pars, step_logprob=sojourn) if p.name == "sojourn"]
    @test only(own).moves[1] == (:E, :I) && only(own).reads == [:idle]
    @test !any(p -> p.name == "sojourn", parts)
    @test EpidemicTrajectories._own_step(epidemic_loglik(data; step_logprob=sojourn)) === sojourn
    @test EpidemicTrajectories._own_step(epidemic_distinct_loglik(data; step_logprob=sojourn)) === sojourn
    @test EpidemicTrajectories._own_step(epidemic_loglik(data)) === nothing
    @test EpidemicTrajectories._own_step(epidemic_distinct_loglik(data)) === nothing

    # values shared by the rates of a step
    shared = @transitions [:S, :E, :I, :D] begin
        @shared (model, data, i, t) -> (; die=model.μ)
        S -> E = (model, data, i, t, shared) -> (1 - shared.die) * model.β
        E -> D = shared.die
    end
    parts = model_parts(make(shared); pars)
    @test parts[1].name == "(1 - shared.die) * model.β" && parts[1].reads == [:β, :μ]
    @test parts[2].reads == [:μ]
    @test parts[3].name == "shared" && parts[3].reads == [:μ]
    @test parts[3].formula == ["shared.die = μ"]

    # only what a rate takes from them counts towards it
    shared = @transitions [:S, :E, :I, :D] begin
        @shared _st_shared
        S -> E = (model, data, i, t, shared) -> model.β
        E -> D = shared.die
    end
    parts = model_parts(make(shared); pars)
    @test [p.reads for p in parts[1:3]] == [[:β], [:β, :μ], [:β, :μ]]
    @test parts[3].formula == ["x = β * t", "shared.x = x", "shared.die = 1 - exp(-(μ + x))"]
end

const _ST_ON, _ST_OFF, _ST_KIND = true, false, "a"
_st_two(p, x; twice=false) = twice ? 2 * p.β * x : p.β * x
_st_rate(p, x, y) = p.μ + x * p.α[y]
function _st_guarded(p, x)
    (_ST_OFF && x == 2) || return p.μ * x
    p.idle
end
@inline function _st_long(model, data, i, t)
    T = promote_type(typeof(model.β), Float64)
    @inbounds begin
        g = data.group[i]
        g == 0 && return zero(T)
        unused = g + 1
        x = _st_rate(model, _st_two(model, 3; twice=true), g)
        y = if _ST_ON
            z = x + 1
            z^2
        else
            model.idle
        end
        if data.sex[i] == 2
            y = y * (_ST_KIND == "a" ? model.τ : model.idle)
        end
        for j in 1:2, k in 1:3
            y += j * k
        end
        convert(T, -expm1(-y) + _st_guarded(model, g) + max(i, t))
    end
end

@testset "formulas" begin
    @test EpidemicTrajectories._formula(_st_long, "r") == [
        "g = group[i]", "r = 0 if g == 0", "x = _st_rate", "z = x + 1", "y = z ^ 2",
        "y = y * τ if sex[i] == 2", "for j in 1:2, k in 1:3", "    y += j * k",
        "r = (1 - exp(-y)) + _st_guarded + max(i, t)",
        "_st_two = 2 * β * 3", "_st_rate = μ + _st_two * α[g]", "_st_guarded = μ * g"]
    @test EpidemicTrajectories._formula(_st_long, "r"; skip=(:_st_rate, :_st_guarded, :_st_two))[end] == "r = (1 - exp(-y)) + _st_guarded + max(i, t)"
    @test length(EpidemicTrajectories._formula(_st_long, "r"; most=3)) == 4
    ladder = (m, d, X, i, t, s) -> s == 4 ? 1.0 : d.y[t, i] == 1 ? (s == 3 ? m.θ : 1 - m.φ) : m.φ
    @test EpidemicTrajectories._formula(ladder, "w") == ["if s == 4", "    w = 1.0", "else if y[t, i] == 1",
        "    w = (θ if s == 3, else 1 - φ)", "else", "    w = φ"] ||
        EpidemicTrajectories._formula(ladder, "w") == ["w = (1.0 if s == 4, else (θ if s == 3, else 1 - φ) if y[t, i] == 1, else φ))"]
    @test EpidemicTrajectories._formula(eval(:((m, d) -> m.a)), "w") isa Vector{String}
    @test EpidemicTrajectories._rate_formula("1 / model.m", _st_long, "r") == String[]
end

@testset "drawing a model" begin
    spec = @transitions [:S, :I] begin
        S -> I = _st_infection
        I -> S = 1 / model.m
    end
    s = svg(visualize_model(spec; names=(S="Susceptible",)))
    @test occursin("Susceptible", s) && occursin("_st_infection", s) && occursin("1 / model.m", s)
    s = svg(visualize_model(spec; labels=(_st_infection=raw"infection | p ~ $p_{SI}$",)))
    @test !occursin("_st_infection", s) && occursin(">infection<", s) && occursin(">p<", s)
    @test occursin("get better", svg(visualize_model(spec; labels=Dict("I -> S" => "get better"))))
    @test_throws "no transition called" visualize_model(spec; labels=(nope="x",))

    data = epidemic_data(; n_individuals=2, n_timepoints=3, trans_mat=(@transitions [:S, :I, :D] begin
            @survival _st_survival death=:D
            S -> I = _st_simple
        end), aggregates=(@aggregate [:S, :I, :D] begin
            @array n_inf Int (1, 3)
            n_inf[1, t] += (state == :I)
        end), starting_state=(m, d, X, i, t) -> [1.0, 0.0, 0.0], observation_weight=(m, d, X, i, t, s) -> m.ρ)
    pars = (; β=0.1, μ=0.1, ρ=0.5)
    d = visualize_model(data; pars, formulas=(_st_simple=raw"β I ~ $\beta I$", starting_state=nothing),
                        labels=(_st_survival="death",), titles=Dict("observation" => "tests"))
    s = svg(d)
    @test occursin(">β I<", s) && !occursin("starting state", s) && !occursin("_st_simple =", s)
    @test occursin(raw"{$\beta I$}", StateDiagramsSVG.tikz(d)) && occursin(">death<", s) && occursin(">tests<", s)
    @test occursin(">ρ<", s) && occursin("weight = ρ", s)          # the other parts are as they were
    s = svg(visualize_model(data; pars, priors=false, formulas=(observation=["one", "two"],)))
    @test !occursin(">ρ<", s) && occursin("one", s) && occursin("two", s)
    @test_throws "no part called" visualize_model(data; pars, formulas=(nope="x",))
    @test_throws "need `pars`" visualize_model(data; formulas=(observation="x",))

    byhand = TransitionSpec([:S, :I], [(:S, :I)], ((m, d, i, t) -> 0.1,))
    @test occursin("rate 1", svg(visualize_model(byhand)))
end
