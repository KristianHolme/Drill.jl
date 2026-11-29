# Algorithms


## PPO (Proximal Policy Optimization)

On-policy algorithm using clipped surrogate objective.

```julia
using Drill
using Enzyme
using ClassicControlEnvironments
env = BroadcastedParallelEnv([CartPoleEnv() for _ in 1:4])
obs_space = observation_space(env)
act_space = action_space(env)
max_steps = 100_000

ppo = PPO(;
    gamma = 0.99f0,
    gae_lambda = 0.95f0,
    clip_range = 0.2f0,
    ent_coef = 0.0f0,
    vf_coef = 0.5f0,
    max_grad_norm = 0.5f0,
    n_steps = 2048,
    batch_size = 64,
    epochs = 10,
    learning_rate = 3f-4,
)

model = ActorCriticModel(obs_space, act_space)
cache = init(RLProblem(env, model), ppo; max_steps)
solve!(cache)
```

## SAC (Soft Actor-Critic)

Off-policy algorithm with entropy regularization and twin Q-networks. SAC requires a
continuous (`Box`) action space.

```julia
using Drill
using Enzyme
using ClassicControlEnvironments
env = BroadcastedParallelEnv([PendulumEnv() for _ in 1:4])
obs_space = observation_space(env)
act_space = action_space(env)
max_steps = 100_000

sac = SAC(;
    learning_rate = 3f-4,
    buffer_capacity = 1_000_000,
    batch_size = 256,
    tau = 0.005f0,
    gamma = 0.99f0,
    train_freq = 1,
    gradient_steps = 1,
    ent_coef = AutoEntropyCoefficient(),
)

model = SACModel(obs_space, act_space)
cache = init(RLProblem(env, model), sac; max_steps)
solve!(cache)
```

## Entropy Coefficient

```julia
# Fixed entropy
sac = SAC(ent_coef = FixedEntropyCoefficient(0.2f0))

# Fixed entropy that decays, see Schedules below
sac = SAC(ent_coef = FixedEntropyCoefficient(LinearSchedule(0.2f0, 0.01f0)))

# Automatic tuning (default)
sac = SAC(ent_coef = AutoEntropyCoefficient())
```


## Schedules

`learning_rate`, the PPO `ent_coef`, `clip_range` and `clip_range_vf`, and the `coef` of
a SAC `FixedEntropyCoefficient`, take a number or a schedule. A schedule is a function of
the training progress `p`, the fraction of `max_steps` taken so far, from 0 at the start to
1 at the end. The values are updated after each rollout for PPO and after each collection
step for SAC, before the gradient updates.

```julia
ppo = PPO(; learning_rate = LinearSchedule(3f-4, 0f0))       # linear decay to 0
sac = SAC(; learning_rate = CosineSchedule(1f-3, 1f-5))      # cosine annealing
ppo = PPO(; learning_rate = ExponentialSchedule(1f-3, 1f-5)) # geometric decay
ppo = PPO(; learning_rate = p -> p < 0.1f0 ? 3f-5 : 3f-4)    # any function of p
ppo = PPO(; ent_coef = LinearSchedule(1f-2, 0f0))            # entropy bonus decays to 0
ppo = PPO(; clip_range = LinearSchedule(0.2f0, 0.05f0))      # tighter clipping over time
sac = SAC(; ent_coef = FixedEntropyCoefficient(LinearSchedule(0.2f0, 0.01f0)))
```

The current learning rate is logged as `train/learning_rate` and recorded in
`cache.stats[:learning_rates]`. The PPO loss values are logged as
`train/entropy_coefficient`, `train/clip_range` and `train/clip_range_vf`, and recorded in
`cache.stats[:entropy_coefficients]`, `cache.stats[:clip_ranges]` and
`cache.stats[:clip_ranges_vf]`. `loss_parameters(alg, p)` gives their values at progress
`p`. The SAC entropy coefficient is logged as `train/entropy_coefficient` and recorded in
`cache.stats[:entropy_coefficients]` once per gradient update. With
UnicodePlots loaded, a schedule shows as a plot in the REPL, and `lineplot(schedule)`
returns the plot:

```julia
julia> using UnicodePlots

julia> CosineSchedule(1f-3, 0f0)
```

### Adaptive schedules

An [`AdaptiveSchedule`](@ref) adapts to the training metrics. It is called as
`f(p, stats)`, where `stats` is `cache.stats`: a `Dict` from metric names, such as
`:losses`, `:approx_kl_divs` or `:clip_fractions` for PPO, to the vectors of their recorded
values. `latest_stat` gives the last value of one. The second argument is the value before training starts, when
there are no stats yet:

```julia
# Lower the PPO learning rate while the approximate KL divergence is high
lr = AdaptiveSchedule(3f-4) do p, stats
    kl = latest_stat(stats, :approx_kl_divs, 0f0)
    return kl > 0.02f0 ? 1f-4 : 3f-4
end
ppo = PPO(; learning_rate = lr)
```

The schedule sees the stats recorded before the value is taken. For PPO, that is after the
rollout and before the gradient updates: `stats` holds the metrics of the previous update
and the `fps` of the current rollout. For SAC, it is before the gradient updates of each
collection step. The values are logged like those of any schedule.
