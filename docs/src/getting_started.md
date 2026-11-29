# Getting Started

## Quick Example: PPO on CartPole

```julia
using Drill
using Enzyme  # Required for automatic differentiation
using ClassicControlEnvironments

# Create parallel environments
env = BroadcastedParallelEnv([CartPoleEnv() for _ in 1:4])

# Actor-Critic network
model = ActorCriticModel(observation_space(env), action_space(env))

# Algorithm with default hyperparameters
ppo = PPO()

# Train for 100k steps (meter=2: progress bar with live stats; timer off by default)
prob = RLProblem(env, model)
cache = init(prob, ppo; max_steps = 100_000, verbosity = (; meter = 2, timer = 2))
solve!(cache)

# Extract deployment policy
policy = extract_policy(cache)
```

## Quick Example: SAC on Continuous Control

```julia
using Drill
using Enzyme  # Required for automatic differentiation
using ClassicControlEnvironments

# Continuous action environment
env = BroadcastedParallelEnv([PendulumEnv() for _ in 1:4])

# SAC-specific model (requires a `Box` action space)
model = SACModel(observation_space(env), action_space(env))

# SAC algorithm
sac = SAC(learning_rate = 3f-4, buffer_capacity = 1_000_000)

# Train (meter=1: step progress only; timer disabled)
prob = RLProblem(env, model)
sol = solve(prob, sac; max_steps = 500_000, verbosity = (; meter = 1, timer = 0))
```

## Key Hyperparameters

### PPO

| Parameter    | Default | Description                        |
| ------------ | ------- | ---------------------------------- |
| `gamma`      | 0.99    | Discount factor                    |
| `gae_lambda` | 0.95    | GAE lambda                         |
| `clip_range` | 0.2     | PPO clipping range, or a schedule  |
| `ent_coef`   | 0.0     | Entropy coefficient, or a schedule |
| `n_steps`    | 2048    | Steps per rollout                  |
| `batch_size` | 64      | Minibatch size                     |
| `epochs`     | 10      | Epochs per update                  |

### SAC

| Parameter         | Default | Description           |
| ----------------- | ------- | --------------------- |
| `gamma`           | 0.99    | Discount factor       |
| `tau`             | 0.005   | Soft update rate      |
| `buffer_capacity` | 1M      | Replay buffer size    |
| `batch_size`      | 256     | Batch size            |
| `train_freq`      | 1       | Steps between updates |

## Evaluation

`evaluate` rolls out a policy on a parallel env and returns episode statistics. Wrap the
env in a `MonitorWrapperEnv` to read episode returns from the monitor:

```julia
policy = extract_policy(cache)
eval_env = MonitorWrapperEnv(BroadcastedParallelEnv([CartPoleEnv(max_steps = 500) for _ in 1:4]))
stats = evaluate(policy, eval_env; n_eval_episodes = 10, deterministic = true)
println("Mean return: $(stats.mean_reward)")
```

`RandomPolicy(action_space(env))` and `ConstantPolicy(action)` are baselines that can be
evaluated the same way.

## Extracting a policy

The training cache contains everything needed for producing actions from environment observations, in addition to things needed for training.
To extract only the necessary structures needed for inference, use the `extract_policy` function. The object you get is a `NeuralPolicy`, implementing the minimal policy interface:

```julia
# Extract lightweight policy (actor only)
policy = extract_policy(cache)

observation = observe(env)
# Get actions for a batched observation
actions = policy(observation; deterministic = true)
```

The policy accepts a single observation, a vector of observations, or a batched array, and
returns one action or a vector of actions. For a batched array,
`predict_batch(policy, obs_batch, n_envs)` returns one action per env for any
`AbstractPolicy`, including `RandomPolicy` and `ConstantPolicy`.

If the training environment is wrapped in a `NormalizeWrapperEnv`, `extract_policy(cache)`
returns the `NeuralPolicy` wrapped in a `NormWrapperPolicy`. It normalizes observations with
a copy of the running statistics from training:

```julia
normwrapped_policy = extract_policy(cache)

raw_observation = observe(single_test_time_env)
# Get action for observation
action = normwrapped_policy(raw_observation; deterministic = true)
```

Here, `single_test_time_env` does not have a normalization wrapper, but the policy applies the normalization needed before obtaining the action from the model.
