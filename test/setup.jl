module TestSetup
using Drill
using DrillInterface: AbstractEnv, AbstractParallelEnv, AbstractEnvWrapper, Box, Discrete,
    DrillInterface, action_space, observation_space
using Random
using Drill.Lux

export CustomEnv, InfiniteHorizonEnv, TrackingTargetEnv, SimpleRewardEnv,
    ConstantValueModel, ConstantObsWrapper, CustomShapedBoxEnv, RandomDiscreteEnv,
    BufferObsEnv, ConstantAD, compute_expected_gae

# Custom environment that gives a reward of 1.0 only at the final timestep of an episode.
# Equivalent to CustomEnv in stable-baselines3 test_gae.py.
mutable struct CustomEnv <: AbstractEnv
    max_steps::Int
    n_steps::Int
    observation_space::Box
    action_space::Box
    _terminated::Bool
    _truncated::Bool
    _last_reward::Float32
    _info::Dict{String, Any}
    rng::Random.AbstractRNG

    function CustomEnv(max_steps::Int = 8, rng::Random.AbstractRNG = Random.Xoshiro())
        obs_space = Box(Float32[-1.0, -1.0], Float32[1.0, 1.0])
        act_space = Box(Float32[-1.0, -1.0], Float32[1.0, 1.0])
        return new(max_steps, 0, obs_space, act_space, false, false, 0.0f0, Dict{String, Any}(), rng)
    end
end

DrillInterface.observation_space(env::CustomEnv) = env.observation_space
DrillInterface.action_space(env::CustomEnv) = env.action_space
DrillInterface.terminated(env::CustomEnv) = env._terminated
DrillInterface.truncated(env::CustomEnv) = env._truncated
DrillInterface.get_info(env::CustomEnv) = env._info

function DrillInterface.reset!(env::CustomEnv; seed = nothing)
    isnothing(seed) || Random.seed!(env.rng, seed)
    env.n_steps = 0
    env._terminated = false
    env._truncated = false
    env._last_reward = 0.0f0
    env._info = Dict{String, Any}()
    return nothing
end

function DrillInterface.act!(env::CustomEnv, action::AbstractArray)
    env.n_steps += 1

    # Reward of 1.0 only at the final step, 0.0 otherwise
    reward = (env.n_steps >= env.max_steps) ? 1.0f0 : 0.0f0

    # Episode terminates when max_steps is reached
    env._terminated = env.n_steps >= env.max_steps
    # To simplify GAE computation checks, we do not consider truncation here
    env._truncated = false
    env._last_reward = reward
    env._info = Dict{String, Any}()

    return reward
end

function DrillInterface.observe(env::CustomEnv)
    return rand(env.rng, Float32, 2) .* 2.0f0 .- 1.0f0
end

# Infinite horizon environment that gives reward of 1.0 at every step and never terminates.
mutable struct InfiniteHorizonEnv <: AbstractEnv
    n_states::Int
    current_state::Float32
    observation_space::Box
    action_space::Box
    _terminated::Bool
    _truncated::Bool
    _last_reward::Float32
    _info::Dict{String, Any}
    rng::Random.AbstractRNG

    function InfiniteHorizonEnv(n_states::Int = 4, rng::Random.AbstractRNG = Random.Xoshiro())
        obs_space = Box(Float32[0.0], Float32[Float32(n_states)])
        act_space = Box(Float32[-1.0, -1.0], Float32[1.0, 1.0])
        return new(n_states, 0.0f0, obs_space, act_space, false, false, 0.0f0, Dict{String, Any}(), rng)
    end
end

DrillInterface.observation_space(env::InfiniteHorizonEnv) = env.observation_space
DrillInterface.action_space(env::InfiniteHorizonEnv) = env.action_space
DrillInterface.terminated(env::InfiniteHorizonEnv) = env._terminated
DrillInterface.truncated(env::InfiniteHorizonEnv) = env._truncated
DrillInterface.get_info(env::InfiniteHorizonEnv) = env._info

function DrillInterface.reset!(env::InfiniteHorizonEnv; seed = nothing)
    isnothing(seed) || Random.seed!(env.rng, seed)
    env.current_state = 0.0f0
    env._terminated = false
    env._truncated = false
    env._last_reward = 0.0f0
    env._info = Dict{String, Any}()
    return nothing
end

function DrillInterface.act!(env::InfiniteHorizonEnv, action::AbstractArray)
    env.current_state = Float32((Int(env.current_state) + 1) % env.n_states)

    # Always gives reward of 1.0
    reward = 1.0f0

    # Never terminates or truncates
    env._terminated = false
    env._truncated = false
    env._last_reward = reward
    env._info = Dict{String, Any}()

    return reward
end

function DrillInterface.observe(env::InfiniteHorizonEnv)
    return [env.current_state]
end

# Tracking environment where optimal action matches the observed target value.
mutable struct TrackingTargetEnv <: AbstractEnv
    max_steps::Int
    current_step::Int
    observation_space::Box
    action_space::Box
    current_obs::Float32
    _terminated::Bool
    _truncated::Bool
    rng::Random.AbstractRNG
end

function TrackingTargetEnv(
        max_steps::Int = 16,
        rng::Random.AbstractRNG = Random.Xoshiro()
    )
    obs_space = Box(Float32[0.0], Float32[1.0])
    act_space = Box(Float32[-1.0], Float32[1.0])
    initial_obs = rand(rng, obs_space)[1]
    return TrackingTargetEnv(
        max_steps, 0, obs_space, act_space,
        Float32(initial_obs), false, false, rng
    )
end

DrillInterface.observation_space(env::TrackingTargetEnv) = env.observation_space
DrillInterface.action_space(env::TrackingTargetEnv) = env.action_space
DrillInterface.terminated(env::TrackingTargetEnv) = env._terminated
DrillInterface.truncated(env::TrackingTargetEnv) = env._truncated
DrillInterface.get_info(::TrackingTargetEnv) = Dict{String, Any}()

function DrillInterface.reset!(env::TrackingTargetEnv; seed = nothing)
    isnothing(seed) || Random.seed!(env.rng, seed)
    env.current_step = 0
    env._terminated = false
    env._truncated = false
    env.current_obs = rand(env.rng, env.observation_space)[1]
    return nothing
end

function DrillInterface.act!(env::TrackingTargetEnv, action::AbstractArray)
    env.current_step += 1
    action_low = env.action_space.low[1]
    action_high = env.action_space.high[1]
    action_val = clamp(Float32(action[1]), action_low, action_high)
    diff = abs(action_val - env.current_obs)
    reward = clamp(1.0f0 - diff, 0.0f0, 1.0f0)

    env._terminated = env.current_step >= env.max_steps
    env._truncated = false
    env.current_obs = rand(env.rng, env.observation_space)[1]
    return reward
end

function DrillInterface.observe(env::TrackingTargetEnv)
    return Float32[env.current_obs]
end

# Simple environment that gives a reward of 1.0 only at the final timestep of an episode.
mutable struct SimpleRewardEnv <: AbstractEnv
    max_steps::Int
    current_step::Int
    observation_space::Box
    action_space::Box
    _terminated::Bool
    _truncated::Bool
    _last_reward::Float32
    _info::Dict{String, Any}
    rng::Random.AbstractRNG

    function SimpleRewardEnv(max_steps::Int = 8, rng::Random.AbstractRNG = Random.Xoshiro())
        obs_space = Box(Float32[-1.0, -1.0], Float32[1.0, 1.0])
        act_space = Box(Float32[-1.0, -1.0], Float32[1.0, 1.0])
        return new(max_steps, 0, obs_space, act_space, false, false, 0.0f0, Dict{String, Any}(), rng)
    end
end

DrillInterface.observation_space(env::SimpleRewardEnv) = env.observation_space
DrillInterface.action_space(env::SimpleRewardEnv) = env.action_space
DrillInterface.terminated(env::SimpleRewardEnv) = env._terminated
DrillInterface.truncated(env::SimpleRewardEnv) = env._truncated
DrillInterface.get_info(env::SimpleRewardEnv) = env._info

function DrillInterface.reset!(env::SimpleRewardEnv; seed = nothing)
    isnothing(seed) || Random.seed!(env.rng, seed)
    env.current_step = 0
    env._terminated = false
    env._truncated = false
    env._last_reward = 0.0f0
    env._info = Dict{String, Any}()
    return nothing
end

function DrillInterface.act!(env::SimpleRewardEnv, action::AbstractArray)
    env.current_step += 1

    # Reward of 1.0 only at the final step, 0.0 otherwise
    reward = (env.current_step >= env.max_steps) ? 1.0f0 : 0.0f0

    # Episode terminates when max_steps is reached
    env._terminated = env.current_step >= env.max_steps
    env._truncated = false
    env._last_reward = reward
    env._info = Dict{String, Any}()

    return reward
end

function DrillInterface.observe(env::SimpleRewardEnv)
    return rand(env.rng, Float32, 2) .* 2.0f0 .- 1.0f0
end

# Custom layer that returns constant values for predictable GAE testing.
struct ConstantValueModel <: Drill.AbstractActorCriticModel
    observation_space::Box{Float32, 1}
    action_space::Box{Float32, 1}
    constant_value::Float32
end

function Lux.initialparameters(rng::AbstractRNG, layer::ConstantValueModel)
    return NamedTuple()
end

function Lux.initialstates(rng::AbstractRNG, layer::ConstantValueModel)
    return NamedTuple()
end

function Lux.parameterlength(layer::ConstantValueModel)
    return 0
end

function Lux.statelength(layer::ConstantValueModel)
    return 0
end

function Drill.predict_values(layer::ConstantValueModel, observations::AbstractArray)
    batch_size = size(observations)[end]
    return fill(layer.constant_value, batch_size)
end

function Drill.predict_values(layer::ConstantValueModel, observations::AbstractArray, ps, st)
    batch_size = size(observations)[end]
    return fill(layer.constant_value, batch_size), st
end

function (layer::ConstantValueModel)(obs::AbstractArray, ps, st; rng::AbstractRNG = Random.default_rng())
    batch_size = size(obs)[end]
    actions = rand(rng, action_space(layer), batch_size)
    values = fill(layer.constant_value, batch_size)
    logprobs = fill(0.0f0, batch_size)
    return actions, values, logprobs, st
end

function Drill.predict_actions(layer::ConstantValueModel, obs::AbstractArray, ps, st; deterministic::Bool = false, rng::AbstractRNG = Random.default_rng())
    batch_size = size(obs)[end]
    actions = rand(rng, action_space(layer), batch_size)
    return actions, st
end

function Drill.evaluate_actions(layer::ConstantValueModel, obs::AbstractArray, actions::AbstractArray, ps, st)
    batch_size = size(obs)[end]
    values = fill(layer.constant_value, batch_size)
    logprobs = fill(0.0f0, batch_size)
    entropy = fill(0.0f0, batch_size)
    return values, logprobs, entropy, st
end

# Helper function to compute expected GAE advantages analytically.
function compute_expected_gae(
        rewards::Vector{T}, values::Vector{T}, gamma::T, gae_lambda::T;
        is_terminated::Bool = true, bootstrap_value::Union{Nothing, T} = nothing
    ) where {T <: AbstractFloat}
    n = length(rewards)
    expected_advantages = zeros(T, n)

    # Last step calculation
    if is_terminated || isnothing(bootstrap_value)
        expected_advantages[n] = rewards[n] - values[n]
    else
        expected_advantages[n] = rewards[n] + gamma * bootstrap_value - values[n]
    end

    # Backward pass through earlier steps
    for t in (n - 1):-1:1
        delta = rewards[t] + gamma * values[t + 1] - values[t]
        expected_advantages[t] = delta + gamma * gae_lambda * expected_advantages[t + 1]
    end

    return expected_advantages
end

# Environment wrapper to ensure consistent observations for testing.
mutable struct ConstantObsWrapper{E <: AbstractEnv} <: AbstractEnvWrapper{E}
    env::E
    constant_obs::Vector{Float32}

    function ConstantObsWrapper(env::AbstractEnv, obs::Vector{Float32})
        return new{typeof(env)}(env, obs)
    end
end

DrillInterface.observation_space(wrapper::ConstantObsWrapper) = DrillInterface.observation_space(wrapper.env)
DrillInterface.action_space(wrapper::ConstantObsWrapper) = DrillInterface.action_space(wrapper.env)
DrillInterface.terminated(wrapper::ConstantObsWrapper) = DrillInterface.terminated(wrapper.env)
DrillInterface.truncated(wrapper::ConstantObsWrapper) = DrillInterface.truncated(wrapper.env)
DrillInterface.get_info(wrapper::ConstantObsWrapper) = DrillInterface.get_info(wrapper.env)

function DrillInterface.reset!(wrapper::ConstantObsWrapper; seed = nothing)
    DrillInterface.reset!(wrapper.env; seed)
    return nothing
end

function DrillInterface.act!(wrapper::ConstantObsWrapper, action::AbstractArray)
    return DrillInterface.act!(wrapper.env, action)
end

function DrillInterface.observe(wrapper::ConstantObsWrapper)
    return copy(wrapper.constant_obs)
end

struct CustomShapedBoxEnv <: AbstractEnv
    shape::Tuple{Int, Vararg{Int}}
end
DrillInterface.reset!(env::CustomShapedBoxEnv; seed = nothing) = nothing
DrillInterface.act!(env::CustomShapedBoxEnv, action::AbstractArray) = rand(Float32)
DrillInterface.observe(env::CustomShapedBoxEnv) = randn(Float32, env.shape...)
DrillInterface.observation_space(env::CustomShapedBoxEnv) = Box(-1.0f0, 1.0f0, env.shape)
DrillInterface.action_space(env::CustomShapedBoxEnv) = Box(-1.0f0, 1.0f0, env.shape)
DrillInterface.terminated(env::CustomShapedBoxEnv) = false
DrillInterface.truncated(env::CustomShapedBoxEnv) = false
DrillInterface.get_info(env::CustomShapedBoxEnv) = Dict{String, Any}()

struct RandomDiscreteEnv <: AbstractEnv
    obs_space::Box
    act_space::Discrete
end
DrillInterface.reset!(env::RandomDiscreteEnv; seed = nothing) = nothing
DrillInterface.act!(env::RandomDiscreteEnv, action::Int) = randn(Float32)
DrillInterface.observe(env::RandomDiscreteEnv) = rand(env.obs_space)
DrillInterface.observation_space(env::RandomDiscreteEnv) = env.obs_space
DrillInterface.action_space(env::RandomDiscreteEnv) = env.act_space
DrillInterface.terminated(env::RandomDiscreteEnv) = false
DrillInterface.truncated(env::RandomDiscreteEnv) = false
DrillInterface.get_info(env::RandomDiscreteEnv) = Dict{String, Any}()

# Returns its internal state array from `observe` without copying, so wrappers that
# mutate observations in place would corrupt the env state.
mutable struct BufferObsEnv <: AbstractEnv
    state::Vector{Float32}
    last_action::Vector{Float32}
end

BufferObsEnv() = BufferObsEnv(Float32[0.5, -0.25], zeros(Float32, 2))

DrillInterface.observation_space(::BufferObsEnv) = Box(Float32[-1.0, -1.0], Float32[1.0, 1.0])
DrillInterface.action_space(::BufferObsEnv) = Box(Float32[-2.0, -2.0], Float32[2.0, 2.0])
DrillInterface.reset!(::BufferObsEnv; seed = nothing) = nothing
DrillInterface.observe(env::BufferObsEnv) = env.state
DrillInterface.terminated(::BufferObsEnv) = false
DrillInterface.truncated(::BufferObsEnv) = false
DrillInterface.get_info(::BufferObsEnv) = Dict{String, Any}()

function DrillInterface.act!(env::BufferObsEnv, action::AbstractArray)
    env.last_action .= action
    return 0.0f0
end

# Lightweight dummy AD for tests that do not check gradient values.
struct ConstantAD <: Lux.Training.AbstractADType end

_ones_like(x::AbstractArray) = ones(eltype(x), size(x))
_ones_like(x::NamedTuple) = map(_ones_like, x)
_ones_like(x::Tuple) = map(_ones_like, x)
_ones_like(x::Number) = one(x)
_ones_like(::Any) = nothing

function Drill.value_and_gradient(::ConstantAD, f::F, x, args...) where {F}
    loss, aux = f(x, args...)
    return loss, aux, _ones_like(x)
end

end # module
