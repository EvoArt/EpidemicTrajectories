# What a model is made of, for drawing it.

_st_infection(m, d, i, t) = (M = d.aggregates.n_alive[d.group[i], t]; M == 0 ? 0.0 :
    -expm1(-(m.α[d.group[i]] + m.β * d.aggregates.n_inf[d.group[i], t] / M)))
_st_progression(m, d, i, t) = -expm1(-1 / m.τ)
_st_survival(m, d, i, t) = exp(-m.μ)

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
end

@testset "drawing a model" begin
    spec = @transitions [:S, :I] begin
        S -> I = _st_infection
        I -> S = 1 / model.m
    end
    s = svg(visualize_model(spec; names=(S="Susceptible",)))
    @test occursin("Susceptible", s) && occursin("_st_infection", s) && occursin("1 / model.m", s)
    byhand = TransitionSpec([:S, :I], [(:S, :I)], ((m, d, i, t) -> 0.1,))
    @test occursin("rate 1", svg(visualize_model(byhand)))
end
