# The likelihood with equal terms scored once. It has to equal
# `epidemic_loglik + epidemic_obs_loglik` whenever it is called, not only right
# after a search.

import ForwardDiff

# S/E/I/D in groups, with age- and sex-dependent survival, windows that differ,
# entry conditioning, and a test.
function _distinct_setup(; late=(m, i) -> zero(m.b), n=60, n_t=20, scalar=true)
    states = [:S, :E, :I, :D]
    n_groups = 3
    group = [mod1(i, n_groups) for i in 1:n]
    aggs = @aggregate states begin
        @array n_inf Int (n_groups, n_t)
        n_inf[data.group[i], t] += (state == :I)
    end
    infection(m, d, i, t) = -expm1(-(m.α[d.group[i]] + m.β * d.aggregates.n_inf[d.group[i], t]))
    progression(m, d, i, t) = -expm1(-1 / m.τ)
    age(d, i, t) = t - d.birth[i]
    survival(m, d, i, t) =
        exp(-m.c * exp(m.b * age(d, i, t) + (d.sex[i] == 2) * m.s) - late(m, i))
    spec = @transitions states begin
        @survival survival death=:D
        S -> E = infection
        E -> I = progression
    end
    weight(m, d, X, i, t, s) =
        s == 4 ? one(m.se) : s == 3 ? (d.y[t, i] == 1 ? m.se : 1 - m.se) :
                                      (d.y[t, i] == 1 ? 1 - m.sp : m.sp)
    process(m, d, X, i, t) = [weight(m, d, X, i, t, s) for s in 1:4]
    rng = StableRNG(4)
    birth = [i % 3 == 0 ? 3 : 1 - i % 4 for i in 1:n]
    data = epidemic_data(; n_individuals=n, n_timepoints=n_t, trans_mat=spec,
        starting_state=(m, d, X, i, t) -> [1 - m.ν, m.ν, zero(m.ν), zero(m.ν)],
        aggregates=aggs, (scalar ? (; observation_weight=weight) : (; observation_process=process))...,
        sampling_period=[(max(birth[i], 1), n_t - i % 2) for i in 1:n],
        group, birth, sex=[1 + (i ÷ 2) % 2 for i in 1:n], y=Int.(rand(rng, n_t, n) .< 0.2))
    model = (; α=[0.02, 0.03, 0.05], β=0.05, τ=4.0, c=0.02, b=0.05, s=0.0, se=0.8, sp=0.9, ν=0.1, k=30.0)
    X = epidemic_simulator(data)(rng, model)
    entry = [max(birth[i], 1) + i % 3 for i in 1:n]
    for i in 1:n, t in 1:entry[i]                # nobody dies before entry
        X[t, i] == 4 && (X[:, i] .= 1)
    end
    reset_aggregates!(data); apply_derived_summaries!(model, data, X)
    (; data, model, X, entry, survival)
end

_flat(m) = [m.α; m.β; m.τ; m.c; m.b; m.s; m.se; m.sp; m.ν; m.k]
_unflat(v) = (; α=v[1:3], β=v[4], τ=v[5], c=v[6], b=v[7], s=v[8], se=v[9], sp=v[10], ν=v[11], k=v[12])

@testset "distinct terms: equal to the full likelihood, value and gradient" begin
    for scalar in (true, false), gate in (true, false)
        (; data, model, X, entry, survival) = _distinct_setup(; scalar)
        kw = gate ? (; entry_time=entry, survival) : (;)
        a, b = epidemic_loglik(data; kw...), epidemic_obs_loglik(data)
        full(m) = a(m, data, X) + b(m, data, X)
        ll = epidemic_distinct_loglik(data; kw...)

        @test length(ll) == 0
        @test ll(model, data, X) === full(model)          # before any search
        refresh!(ll, model, X)
        n_terms = sum(length(r[1]:min(r[2], data.n_timepoints)) for r in data.sampling_period)
        @test 0 < length(ll) < n_terms
        st = ll.state
        @test sum(st.start.n) == data.n_individuals
        @test sum(st.obs.n) == n_terms
        @test sum(st.steps.n) == n_terms - data.n_individuals

        rng = StableRNG(1)
        for _ in 1:20
            v = _flat(model) .* exp.(0.3 .* randn(rng, 12))
            v[8] = randn(rng)                             # `s` starts at 0
            v[9:11] .= rand(rng, 3)
            @test ll(_unflat(v), data, X) ≈ full(_unflat(v)) rtol=1e-11
            @test ForwardDiff.gradient(w -> ll(_unflat(w), data, X), v) ≈
                  ForwardDiff.gradient(w -> full(_unflat(w)), v) rtol=1e-9
        end
        @test @inferred(ll(model, data, X)) isa Float64
    end
end

@testset "distinct terms: not used once X or the aggregates change" begin
    (; data, model, X) = _distinct_setup()
    a, b = epidemic_loglik(data), epidemic_obs_loglik(data)
    ll = refresh!(epidemic_distinct_loglik(data), model, X)
    @test length(ll) > 0
    @test ll(model, data, copy(X)) === ll(model, data, X)   # contents, not identity
    X[end-2, 5] = X[end-2, 5] == 1 ? 2 : 1
    @test ll(model, data, X) === a(model, data, X) + b(model, data, X)
    refresh!(ll, model, X)
    data.aggregates.n_inf[1, 3] += 1
    @test ll(model, data, X) === a(model, data, X) + b(model, data, X)
end

@testset "distinct terms: the latent sampler searches after each sweep" begin
    for mh in (false, true)
        (; data, model, X) = _distinct_setup()
        X2 = copy(X)
        ll = epidemic_distinct_loglik(data)
        plain = epidemic_latent_sampler(data; mh)
        latent! = epidemic_latent_sampler(data; mh, distinct=ll)
        r1, r2 = StableRNG(3), StableRNG(3)
        for _ in 1:3
            reset_aggregates!(data); apply_derived_summaries!(model, data, X)
            plain(r1, model, X)
            reset_aggregates!(data); apply_derived_summaries!(model, data, X2)
            @test latent!(r2, model, X2) === X2
            @test X2 == X                                 # the draw is untouched
            @test EpidemicTrajectories._same(ll.state.X, X2)
            @test ll(model, data, X2) ≈ epidemic_loglik(data)(model, data, X2) +
                                        epidemic_obs_loglik(data)(model, data, X2)
        end
    end
end

@testset "distinct terms: a step_logprob that reads the path" begin
    (; data, model, X) = _distinct_setup()
    slp(m, d, X, i, t) = default_step_logprob(m, d, X, i, t) -
                         m.β * count(==(X[t, i]), @view X[1:t, i])
    ll = refresh!(epidemic_distinct_loglik(data; step_logprob=slp), model, X)
    m = merge(model, (; β=0.2, τ=7.0))
    @test ll(m, data, X) ≈ epidemic_loglik(data; step_logprob=slp)(m, data, X) +
                           epidemic_obs_loglik(data)(m, data, X)
end

@testset "distinct terms: a parameter that matters in part of its range" begin
    # A size per individual that nothing else reads, always below 0.8k: the search
    # sees no effect of it, and only the check further out can.
    (; data, model, X) = _distinct_setup(; late=(m, i) -> 0.1 * max(i / 2.5 - m.k, zero(m.k)))
    ll = epidemic_distinct_loglik(data)
    @test_logs (:warn, r"do not add up") match_mode=:any for _ in 1:50
        refresh!(ll, model, X)
    end
    m = merge(model, (; k=5.0))
    @test ll(m, data, X) === epidemic_loglik(data)(m, data, X) + epidemic_obs_loglik(data)(m, data, X)
    refresh!(ll, model, X)
    @test length(ll) == 0
    @test occursin("off", sprint(show, ll))
end

@testset "distinct terms: moving the parameters" begin
    p(x) = EpidemicTrajectories._perturb(StableRNG(2), x, 0.2)
    @test 0 < p(0.0) <= 0.01
    @test 0.8 <= p(1.0) <= 1.0
    @test p(1.0f0) isa Float32
    @test p((; a=3, b=(:x, [2.0, -2.0]))).a === 3
    @test p([2.0, -2.0])[2] < 0
    @test_throws ArgumentError p(Ref(1.0))
    (; data, model, X) = _distinct_setup()
    odd = merge(model, (; extra=Ref(1.0)))
    @test_throws ArgumentError refresh!(epidemic_distinct_loglik(data), odd, X)
    same(rng, m, size) = merge(EpidemicTrajectories._perturb(rng, Base.structdiff(m, (; extra=0)), size), (; m.extra))
    @test length(refresh!(epidemic_distinct_loglik(data; perturb=same), odd, X)) > 0
end
