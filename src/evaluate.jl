# The outermost MonitorWrapperEnv in a stack of wrappers, or `nothing`
function find_monitor(env::AbstractParallelEnv)
    while true
        env isa MonitorWrapperEnv && return env
        env isa AbstractParallelEnvWrapper || return nothing
        env = unwrap(env)
    end
    return
end

"""
    evaluate(policy::AbstractPolicy, env; kwargs...)

Roll out a policy for `n_eval_episodes` completed episodes and summarize performance.

Each finished episode contributes one **episode return** (undiscounted sum of per-step
rewards over that episode) and one **episode length** (number of steps).
Per-step rewards from the environment are never returned directly; they are only
accumulated into these episode-level totals.

# Arguments
- `policy`: [`AbstractPolicy`](@ref) whose actions are evaluated (e.g. [`NeuralPolicy`](@ref) from [`extract_policy`](@ref))
- `env`: [`AbstractParallelEnv`](@ref) to evaluate on (vectorized / multi-env rollout)

# Keyword Arguments
- `n_eval_episodes::Int = 10`: Number of completed episodes to collect
- `deterministic::Bool = true`: Use deterministic actions when `true`
- `reward_threshold::Union{Nothing, Real} = nothing`: If set, error when mean episode return is below this value
- `return_stats::Bool = true`: If `true`, return aggregate statistics; if `false`, return per-episode vectors
- `warn::Bool = true`: Warn when the env is not wrapped with [`MonitorWrapperEnv`](@ref)
- `rng::AbstractRNG = default_rng()`: RNG passed to the policy
- `show_progress::Bool = false`: Show a progress bar while collecting episodes

# Episode returns and lengths
For every completed episode, evaluation records:
- **Return** `r`: ∑ₜ rewardₜ, the sum of the per-step rewards in that episode (no discounting).
- **Length** `l`: number of steps in that episode.

How those totals are obtained:
- **With [`MonitorWrapperEnv`](@ref)**: on episode end, `r` and `l` are read from the monitor's
  `last_episode_returns` and `last_episode_lengths`, accumulated from the rewards of the env it wraps.
- **Without a monitor**: the same quantities are computed inside `evaluate` by adding each
  step's reward to `current_rewards` and incrementing `current_lengths` until the episode terminates.

Aggregate outputs (`mean_reward`, `std_reward`, etc.) are means and standard deviations **across
episodes** of those episode returns and lengths, not across individual steps.

# Returns
- If `return_stats = true` (default): a `NamedTuple` with
  `mean_reward`, `std_reward`, `mean_length`, `std_length`.
  Reward statistics use `eltype(observation_space(env))`; lengths are `Int`-based episode step counts.
- If `return_stats = false`: `(episode_rewards, episode_lengths)` where
  `episode_rewards::Vector{T}` has one **episode return** per completed episode (length `n_eval_episodes`)
  and `episode_lengths::Vector{Int}` has the matching step counts.

# Notes
- Each of the `n` parallel sub-environments contributes `div(n_eval_episodes, n)` episodes,
  and the first `mod(n_eval_episodes, n)` contribute one more. Envs with short episodes therefore
  do not dominate the sample.
- `RandomPolicy` samples one action per sub-environment from its action space; `ConstantPolicy`
  repeats its action for every sub-environment.
- With `n_eval_episodes = 1`, `std_reward` and `std_length` are zero.
- Wrappers that alter per-step rewards or episode boundaries can change reported returns; prefer
  [`MonitorWrapperEnv`](@ref) when wrappers sit between the base env and evaluation.

# Examples
```julia
policy = extract_policy(cache)

# Aggregate statistics (default)
stats = evaluate(policy, env; n_eval_episodes = 20)
stats.mean_reward, stats.std_reward

# Or destructure the four summary values
mean_reward, std_reward, mean_length, std_length =
    evaluate(policy, env; n_eval_episodes = 20)

# Per-episode vectors (each episode_rewards[i] is that episode's undiscounted return sum)
episode_rewards, episode_lengths = evaluate(
    policy, env; n_eval_episodes = 20, return_stats = false
)

# Fail if mean episode return is too low
evaluate(policy, env; reward_threshold = 100.0, n_eval_episodes = 50)
```
"""
function evaluate(
        policy::AbstractPolicy,
        env::AbstractParallelEnv;
        n_eval_episodes::Int = 10,
        deterministic::Bool = true,
        reward_threshold::Union{Nothing, Real} = nothing,
        return_stats::Bool = true,
        warn::Bool = true,
        rng::AbstractRNG = default_rng(),
        show_progress::Bool = false,
    )
    monitor = find_monitor(env)

    if isnothing(monitor) && warn
        @warn """Evaluation environment is not wrapped with a Monitor wrapper. 
        This may result in reporting modified episode lengths and rewards, 
        if other wrappers happen to modify these. Consider wrapping 
        environment first with Monitor wrapper."""
    end

    T = reward_type(observation_space(env))
    episode_rewards = T[]
    episode_lengths = Int[]

    # Each env contributes a fixed quota of episodes, so envs with short episodes do not
    # dominate the sample.
    n_envs = number_of_envs(env)
    targets = [div(n_eval_episodes, n_envs) + (i <= mod(n_eval_episodes, n_envs)) for i in 1:n_envs]
    counts = zeros(Int, n_envs)

    current_rewards = zeros(T, n_envs)
    current_lengths = zeros(Int, n_envs)

    observations = reset!(env)

    p = Progress(n_eval_episodes; enabled = show_progress)
    while sum(counts) < n_eval_episodes
        actions = _eval_actions(policy, observations, n_envs; deterministic, rng)
        actions = actions isa AbstractVector ? actions : collect(actions)

        observations, step_rewards, terminateds, truncateds, _, _ = step!(env, actions)
        current_rewards .+= step_rewards
        current_lengths .+= 1

        dones = terminateds .| truncateds
        for i in 1:n_envs
            dones[i] || continue
            if counts[i] < targets[i]
                next!(p)
                if !isnothing(monitor)
                    push!(episode_rewards, monitor.last_episode_returns[i])
                    push!(episode_lengths, monitor.last_episode_lengths[i])
                else
                    push!(episode_rewards, current_rewards[i])
                    push!(episode_lengths, current_lengths[i])
                end
                counts[i] += 1
            end
            current_rewards[i] = 0
            current_lengths[i] = 0
        end
    end

    mean_reward = mean(episode_rewards)
    std_reward = n_eval_episodes > 1 ? std(episode_rewards) : zero(T)
    mean_length = mean(episode_lengths)
    std_length = n_eval_episodes > 1 ? std(episode_lengths) : 0.0

    # Check reward threshold if specified
    if reward_threshold !== nothing
        if mean_reward < reward_threshold
            error("Mean reward below threshold: $(round(mean_reward, digits = 2)) < $(reward_threshold)")
        end
    end

    # Return results
    if return_stats
        return (; mean_reward, std_reward, mean_length, std_length)
    else
        return episode_rewards, episode_lengths
    end
end

# Actions for all `n_envs` sub-environments from one batch of observations
function _eval_actions(policy::RandomPolicy, observations, n_envs::Int; deterministic::Bool, rng::AbstractRNG)
    return rand(rng, policy.action_space, n_envs)
end

function _eval_actions(policy::ConstantPolicy, observations, n_envs::Int; deterministic::Bool, rng::AbstractRNG)
    !deterministic && error("ConstantPolicy is deterministic")
    return fill(policy.action, n_envs)
end

function _eval_actions(policy::AbstractPolicy, observations, n_envs::Int; deterministic::Bool, rng::AbstractRNG)
    return policy(observations; deterministic, rng)
end
