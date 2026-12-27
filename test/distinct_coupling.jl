# The coupling term with equal neighbours scored once, against the full one.

const _DC_PARS = (; α=[0.03, 0.05], β=0.08, b_sex=0.0, tau=4.0, ν=0.2)

function _dc_setup(; n_t=8, cap=nothing, kw...)
    states = [:S, :E, :I, :D]
    n_ind = 16
    group = repeat(1:2; inner=8)
    aggs = @aggregate states begin
        @array n_inf Int (2, n_t)
        @array n_alive Int (2, n_t)
        n_inf[data.group[i], t] += (state == :I)
        n_alive[data.group[i], t] += (state != :D)
    end
    function infection(model, data, i, t)
        g = data.group[i]
        n = data.aggregates.n_inf[g, t]
        cap === nothing || (n = min(n, cap + data.sex[i]))
        foi = model.α[g] + model.β * n / (1 + data.aggregates.n_alive[g, t])
        -expm1(-foi * exp(model.b_sex * data.sex[i]))
    end
    progression(model, data, i, t) = 1 / model.tau
    survival(model, data, i, t) = 0.9 + 0.01 * data.age[i]
    spec = @transitions states begin
        @survival survival death=:D
        S -> E = infection
        E -> I = progression
    end
    windows = [(1 + i % 3, n_t - i % 2) for i in 1:n_ind]
    epidemic_data(; n_individuals=n_ind, n_timepoints=n_t, group, trans_mat=spec, aggregates=aggs,
                  starting_state=(model, d, X, i, t) -> [1 - model.ν, 0.0, model.ν, 0.0],
                  sampling_period=windows, sex=repeat([0, 1], 8), age=(1:n_ind) .% 5, kw...)
end

@testset "distinct_neighbors: the same weights as the full coupling term" begin
    for kw in ((;), (; coupled_transitions=[(:S, :E)]))
        data = _dc_setup(; distinct_neighbors=true, kw...)
        c = data.rest_contribution
        X = epidemic_simulator(data)(StableRNG(2), _DC_PARS)
        # b_sex starts at 0, where the sexes look the same: they must stay apart
        for (sweep, p) in enumerate((_DC_PARS, merge(_DC_PARS, (; b_sex=0.7, β=0.3)), _DC_PARS))
            reset_aggregates!(data)
            apply_derived_summaries!(p, data, X)
            before, Xb = deepcopy(data.aggregates), copy(X)
            worst = 0.0
            for i in 1:data.n_individuals, t in 1:data.n_timepoints
                EpidemicTrajectories.apply_summaries!(data.derived_summaries, p, data, X, X[t, i], i, t, true)
                a = copy(c(p, data, X, i, t, 4))
                b = c.full(p, data, X, i, t, 4)
                worst = max(worst, maximum(abs, a .- b))
                EpidemicTrajectories.apply_summaries!(data.derived_summaries, p, data, X, X[t, i], i, t, false)
            end
            @test worst < 1e-10
            @test before == data.aggregates && Xb == X
            iffbs!(p, data, X, StableRNG(sweep))
        end
        @test c.enabled
        @test c.alike == [1, 1, 3, 4]
        s_e, s_d, e_i = c.moves[1, 2], c.moves[1, 4], c.moves[2, 3]
        cls(m) = m == 0 ? Set(Int32(0)) : Set(c.class[m, 3, :])
        @test length(cls(s_e)) == 4          # two groups by two sexes
        @test cls(s_d) == cls(e_i) == Set(Int32(0))
        # a user's generator is not touched, so the first sweep draws what it always did
        plain = _dc_setup(; kw...)
        X1, X2 = copy(X), copy(X)
        for (d, Z) in ((data, X1), (plain, X2))
            reset_aggregates!(d); apply_derived_summaries!(_DC_PARS, d, Z)
            iffbs!(_DC_PARS, d, Z, StableRNG(9))
        end
        @test X1 == X2
    end
    @test_throws ArgumentError _dc_setup(; distinct_neighbors=true, rest_contribution=no_rest_contribution)
end

@testset "distinct_neighbors: a wrong match is caught" begin
    data = _dc_setup(; distinct_neighbors=true)
    c = data.rest_contribution
    p = merge(_DC_PARS, (; b_sex=1.0, β=0.5))
    X = epidemic_simulator(data)(StableRNG(2), p)
    reset_aggregates!(data); apply_derived_summaries!(p, data, X)
    iffbs!(p, data, X, StableRNG(1))
    c.class .= min.(c.class, Int32(1))       # every neighbour made out to be the same
    c.calls = 0
    @test_logs (:warn, r"disagreed") match_mode=:any for k in 1:5
        iffbs!(p, data, X, StableRNG(k))
    end
    @test !c.enabled
end

@testset "distinct_neighbors: a start with nobody infected" begin
    for seed in 1:20
        data = _dc_setup(; distinct_neighbors=true)
        c = data.rest_contribution
        X = ones(Int, 8, 16)
        reset_aggregates!(data); apply_derived_summaries!(_DC_PARS, data, X)
        Random.seed!(c.rng, seed)
        EpidemicTrajectories._build!(c, _DC_PARS, data, X)
        s_e, e_i = c.moves[1, 2], c.moves[2, 3]
        steps = [(t, j) for j in 1:16 for t in EpidemicTrajectories._step_range(data, j)]
        @test all(c.class[s_e, t, j] > 0 for (t, j) in steps)
        @test all(c.class[e_i, t, j] == 0 for (t, j) in steps)
        @test c.alike == [1, 1, 3, 4]
        @test all(iszero, data.aggregates.n_inf)
    end
end
