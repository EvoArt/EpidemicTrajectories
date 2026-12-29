# EpidemicTrajectories.jl

[![Docs](https://img.shields.io/badge/docs-dev-blue.svg)](https://evoart.github.io/EpidemicTrajectories/dev/)
[![CI](https://github.com/EvoArt/EpidemicTrajectories/actions/workflows/CI.yml/badge.svg?branch=master)](https://github.com/EvoArt/EpidemicTrajectories/actions/workflows/CI.yml?query=branch%3Amaster)
[![Coverage](https://codecov.io/gh/EvoArt/EpidemicTrajectories/branch/master/graph/badge.svg)](https://codecov.io/gh/EvoArt/EpidemicTrajectories)

Discrete-time, individual-level epidemic models, built from three pieces:

1. a **simulator** that draws hidden state trajectories forward in time,
2. an **automatic-differentiation-friendly likelihood** of the model parameters
   given a state trajectory and observed data, and
3. a **latent-state sampler** — individual forward-filtering, backward-sampling
   (iFFBS) — that draws a new trajectory given the current parameters.

Each is an ordinary Julia function with no dependency on a probabilistic
programming framework, so the likelihood can be used directly as an HMC target
and the iFFBS sampler as a Gibbs latent-variable update. A worked example fitting
a model with [PracticalBayes.jl](https://github.com/EvoArt/PracticalBayes) is in
[`examples/cattle_ecoli_iffbs.jl`](examples/cattle_ecoli_iffbs.jl).

## Two ways to specify a model

Both produce the same per-step transition probabilities and share the simulator,
likelihood, and iFFBS machinery.

- **Rate functions.** Supply the per-step transition probabilities as functions
  of the parameters, the individual, and the time: `f(pars, model, data, i, t)`.
  This form supports per-individual covariates, individual-specific observation
  models, network or spatial forces of infection, and history-dependent rates.

- **State transitions.** List the allowed `(from, to)` transitions and give each
  a rate, using the `@transitions` macro. `SimpleEpiTransitionMatrix` takes rates
  that depend only on compartment counts (a chain-binomial model);
  `EpiTransitionMatrix` takes the full per-individual rate signature.

## Example

The two-state susceptible/infected model of Touloupou et al. (2019): each animal
is susceptible or infected, with recurrent `S → I` and `I → S` transitions (no
recovered compartment).

A model is described in three parts: `model` (the parameters), `X` (the latent
trajectory), and `data` (the observations plus group structure).
`epidemic_model` bundles the fixed structure and returns three functions —
`loglik`, `simulate`, and `latent!` — to plug into a PPL:

```julia
using EpidemicTrajectories, Random

group = repeat(1:10; inner = 8)             # ten pens of eight animals
rams  = DiagnosticTest(; sensitivity = p -> p.θ)

em   = epidemic_model(SI, TwoStateSI(); tests = (rams,))
data = build_data(em, group; observations = (Rmask,), initial_prob = [0.9, 0.1])

pars = (; α = 0.01, β = 0.02, m = 6.0, θ = 0.8)
X    = zeros(Int, 80, 80)                   # latent trajectory (filled by latent!)

em.loglik(pars, X, data)                    # differentiable in `pars`; @addlogprob! this
em.latent!(rng, pars, X, data)              # one iFFBS sweep, resamples X in place
em.simulate(rng, pars, data)                # draw a trajectory and observations
```

The rate functions can also be written with the `@transitions` macro:

Rates are written as bare expressions that refer to the rate-function arguments
by name (`pars`, `model`, `data`, `i`, `t` in the per-individual style):

```julia
si = @transitions :individual SI begin
    S -> I = -expm1(-(pars.α + pars.β *
                      count(j -> j != i && data.states[j, t] == 1,
                            data.members(data, data.group[i]))))
    I -> S = 1 / pars.m
end
```

See [`examples/cattle_ecoli_iffbs.jl`](examples/cattle_ecoli_iffbs.jl) for a full
fit that recovers all model parameters from simulated capture-recapture data.

## Fitting in Turing

Loading [Turing.jl](https://github.com/TuringLang/Turing.jl) (0.49) enables a
Gibbs component for the hidden trajectory. `TrajectoryBlock(data)` declares it
in the model and `trajectory_gibbs()` resamples it:

```julia
using EpidemicTrajectories, Turing

data = epidemic_data(; ...)
loglik = epidemic_loglik(data)
obs_loglik = epidemic_obs_loglik(data)

@model function cattle(data)
    α ~ Gamma(1, 1)
    β ~ Gamma(1, 1)
    X ~ TrajectoryBlock(data)
    pars = (; α, β)
    @addlogprob! loglik(pars, data, X.states) + obs_loglik(pars, data, X.states)
end

spl = Gibbs((:α, :β) => NUTS(500, 0.8), :X => trajectory_gibbs())
chn = sample(cattle(data), spl, 2000; nadapts = 500, discard_initial = 500,
             initial_params = InitFromParams((; α = 0.05, β = 0.05)))
```

- Give `nadapts` to `sample` as well as to `NUTS`. Inside `Gibbs`, Turing does
  not adapt the step size without it, and the chain can stay where it started.
- Put the trajectory last in `Gibbs`, and start the parameters somewhere
  plausible. From a poor start the chain can settle in a minor mode.
- Pass `data` to the model as an argument. Parallel chains each need their own
  copy, and Turing only copies arguments.
- For a large population, use
  [PracticalBayes.jl](https://github.com/EvoArt/PracticalBayes.jl) instead.
  Turing keeps the trajectory in every saved draw, about 3 MB each for 2400
  individuals over 160 timepoints. PracticalBayes can leave it out of the chain
  or write it to disk.

## A faster likelihood for shared covariates

When individuals share covariates (group, sex, age in whole steps), most terms of
the likelihood are repeats of each other. `epidemic_distinct_loglik` scores each
one once, times how often it occurs. It replaces both likelihood terms, and the
latent sampler finds the repeats again after each sweep:

```julia
ll = epidemic_distinct_loglik(data)
latent! = epidemic_latent_sampler(data; distinct = ll)
# in the model: @addlogprob! ll(pars, data, X)
```

Anything else that changes `data` in place must run before the `X` update. Do not
use it if a parameter matters only in part of its range, such as a changepoint:
see its docstring.

## Drawing a model

With [StateDiagramsSVG.jl](https://github.com/EvoArt/StateDiagramsSVG.jl) loaded,
`visualize_model` draws the states and transitions, labelled with the rates as
they were written:

```julia
using StateDiagramsSVG
d = visualize_model(data; names = (S = "Susceptible", I = "Infectious"), pars)
save_svg("model.svg", d)
```

`pars` is optional: any plausible parameters, as the rate functions take them. With
it, the drawing gives the formula of each rate and of the observation model, taken from
the source of your functions, and the parameters they read.

To write an equation yourself, name the part it replaces. Text after ` ~ ` is TeX, which
`save_typeset` typesets:

```julia
d = visualize_model(data; pars, priors = false,
    formulas = (infection = raw"α + β I ~ $\alpha + \beta I$", observation = nothing),
    labels = (recovery = raw"recovery | 1/m ~ $1/m$",))
save_typeset("model.pdf", d)
```

## Status

Under active development. The two-state susceptible/infected model is complete.
Planned: multi-state (SEID and user-specified compartments), spatial and
continuous-time models, and a post-hoc residual/diagnostic layer.
