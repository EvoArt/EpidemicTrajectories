# The Turing extension, against an exact posterior: two animals over four days
# have 2^8 trajectories, few enough to sum over on a grid of (α, β).

using Turing: Turing, @model, @addlogprob!, @varname, Gibbs, NUTS, GibbsConditional,
              InitFromParams, MCMCThreads, sample
using Turing: AbstractMCMC
using Distributions: Beta, logpdf

# More than one test file defines an S/I model, so keep this one's names apart.
module TuringSI
using EpidemicTrajectories

const N_T, N_IND = 4, 2
const RESULTS = [0 1; 1 1; 1 0; 0 1]

infection(model, data, i, t) = -expm1(-(model.α + model.β * data.aggregates.n_infected[data.group[i], t]))
recovery(model, data, i, t) = 0.3
# Sensitivity 0.8, specificity 0.9.
test_weight(model, data, X, i, t, s) =
    s == 2 ? (data.results[t, i] == 1 ? 0.8 : 0.2) : (data.results[t, i] == 1 ? 0.1 : 0.9)

function build()
    states = [:S, :I]
    aggs = @aggregate states begin
        @array n_infected Int (1, N_T)
        n_infected[data.group[i], t] += (state == :I)
    end
    spec = @transitions states begin
        S -> I = infection
        I -> S = recovery
    end
    epidemic_data(; n_individuals=N_IND, n_timepoints=N_T, group=ones(Int, N_IND), trans_mat=spec,
                  starting_state=(model, data, X, i, t) -> [0.7, 0.3],
                  observation_weight=test_weight, aggregates=aggs, results=RESULTS)
end
end

const _si_loglik = epidemic_loglik(TuringSI.build())
const _si_obs_loglik = epidemic_obs_loglik(TuringSI.build())
_si_ll(pars, data, X) = _si_loglik(pars, data, X) + _si_obs_loglik(pars, data, X)

@model function _si_model(data)
    α ~ Beta(1, 3)
    β ~ Beta(2, 1)
    X ~ TrajectoryBlock(data)
    @addlogprob! _si_ll((; α, β), data, X.states)
end

function _si_exact(; n_grid=60)
    data = TuringSI.build()
    grid = ((1:n_grid) .- 0.5) ./ n_grid
    total = 0.0
    α, β = zeros(2), zeros(2)                       # first and second moments
    infected = zeros(TuringSI.N_T, TuringSI.N_IND)
    for code in 0:(2^length(infected) - 1)
        X = reshape([1 + (code >> k) & 1 for k in 0:(length(infected) - 1)], size(infected))
        reset_aggregates!(data)
        apply_derived_summaries!((; α=0.0, β=0.0), data, X)
        for a in grid, b in grid
            w = exp(logpdf(Beta(1, 3), a) + logpdf(Beta(2, 1), b) + _si_ll((; α=a, β=b), data, X))
            total += w
            α .+= w .* (a, a^2)
            β .+= w .* (b, b^2)
            infected .+= w .* (X .== 2)
        end
    end
    sd(m) = sqrt(m[2] / total - (m[1] / total)^2)
    (; α=α[1] / total, β=β[1] / total, sd_α=sd(α), sd_β=sd(β), infected=infected ./ total)
end

# A run that never moves also finishes without error, so the spread is checked
# as well as the means.
function _matches(chn, exact; chain=:)
    draws(name) = vec(chn[name][:, chain])
    infected = mean(X.states .== 2 for X in draws(:X))
    (α=abs(mean(draws(:α)) - exact.α) < 0.15 * exact.sd_α,
     β=abs(mean(draws(:β)) - exact.β) < 0.15 * exact.sd_β,
     sd_α=0.85 < std(draws(:α)) / exact.sd_α < 1.15,
     sd_β=0.85 < std(draws(:β)) / exact.sd_β < 1.15,
     infected=maximum(abs, infected .- exact.infected) < 0.04)
end
const _ALL_MATCH = (α=true, β=true, sd_α=true, sd_β=true, infected=true)

const _SI_EXACT = _si_exact()
const _SI_KWARGS = (; nadapts=500, discard_initial=500, progress=false, verbose=false)

@testset "Turing: exact posterior" begin
    spl = Gibbs((:α, :β) => NUTS(500, 0.8), :X => trajectory_gibbs())
    data = TuringSI.build()
    chn = sample(StableRNG(1), _si_model(data), spl, 6000; _SI_KWARGS...)
    @test _matches(chn, _SI_EXACT) == _ALL_MATCH

    # The aggregates still describe the last trajectory drawn.
    live = copy(data.aggregates.n_infected)
    reset_aggregates!(data)
    apply_derived_summaries!((; α=0.1, β=0.1), data, last(vec(chn[:X])).states)
    @test live == data.aggregates.n_infected
end

@testset "Turing: Metropolis-corrected sweep" begin
    latent = d -> epidemic_latent_sampler(d; mh=true, proposal=uncorrected_proposal(d))
    spl = Gibbs(:X => trajectory_gibbs(; params=(:α, :β), latent), (:α, :β) => NUTS(500, 0.8))
    chn = sample(StableRNG(2), _si_model(TuringSI.build()), spl, 6000; _SI_KWARGS...)
    @test _matches(chn, _SI_EXACT) == _ALL_MATCH
    @test 0 < last(vec(chn[:X_acceptance_rate])) < 1
end

@testset "Turing: parallel chains" begin
    # Turing copies the model and the sampler separately, so this fails if the
    # sampler updates any `data` but the model's own.
    spl = Gibbs(:X => trajectory_gibbs(), (:α, :β) => NUTS(500, 0.8))
    chn = sample(StableRNG(3), _si_model(TuringSI.build()), spl, MCMCThreads(), 6000, 2; _SI_KWARGS...)
    @test _matches(chn, _SI_EXACT; chain=1) == _ALL_MATCH
    @test _matches(chn, _SI_EXACT; chain=2) == _ALL_MATCH

    # Two chains on one `data`: the first is stopped at its next step.
    m = _si_model(TuringSI.build())
    spl = Gibbs(:X => trajectory_gibbs(), (:α, :β) => NUTS(0, 0.8; init_ϵ=0.1))
    start = InitFromParams((; α=0.2, β=0.5))
    rng = StableRNG(4)
    _, first_chain = AbstractMCMC.step(rng, m, spl; initial_params=start)
    _, second_chain = AbstractMCMC.step(rng, m, spl; initial_params=start)
    @test_throws "another chain" AbstractMCMC.step(rng, m, spl, first_chain)
    @test AbstractMCMC.step(rng, m, spl, second_chain) isa Tuple
end

@testset "Turing: starting trajectory and parameters" begin
    data = TuringSI.build()
    X0 = [1 2; 2 2; 2 1; 1 2]
    @test rand(StableRNG(1), TrajectoryBlock(data)).states == ones(Int, 4, 2)
    drawn = rand(StableRNG(1), TrajectoryBlock(data, X0))
    @test drawn.states == X0 && drawn.states !== X0
    @test_throws DimensionMismatch TrajectoryBlock(data, ones(Int, 2, 4))

    nuts = (:α, :β) => NUTS(0, 0.8; init_ϵ=0.1)
    run(params) = sample(StableRNG(5), _si_model(TuringSI.build()),
                         Gibbs(:X => trajectory_gibbs(; params), nuts), 5; progress=false, verbose=false)

    @model function from_X0(data)
        α ~ Beta(1, 3)
        β ~ Beta(2, 1)
        X ~ TrajectoryBlock(data, X0)
        @addlogprob! _si_ll((; α, β), data, X.states)
    end
    chn = sample(StableRNG(6), from_X0(data), Gibbs(nuts, :X => trajectory_gibbs()), 20;
                 progress=false, verbose=false)
    @test first(vec(chn[:X])).states == X0
    @test any(X -> X.states != X0, vec(chn[:X]))

    # Every form of `params` passes the same values, so gives the same draws.
    @test vec(run((:α, :β))[:X]) == vec(run(identity)[:X]) == vec(run(v -> (; v.α, v.β))[:X])
    @test_throws "`γ` is not a variable" run((:α, :γ))
end
