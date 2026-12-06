function _action_slices(actions_batched)
    actions_batched = cpu_device()(actions_batched)
    if actions_batched isa AbstractVector
        return collect(actions_batched)
    end
    return collect(eachslice(actions_batched, dims = ndims(actions_batched)))
end

function _host_vector(x)
    return collect(cpu_device()(x))
end

_stored_action(::AbstractActionAdapter, action, ::Box) = action
_stored_action(adapter::AbstractActionAdapter, action, space::Discrete) = to_env(adapter, action, space)

function _env_action(cache::RLCache, action)
    return to_env(cache.adapter, action, action_space(cache.prob.env))
end

# Observations arrive either batched, `(obs_dims..., n)`, or as a vector of single observations.
_obs_batch(obs::AbstractVector{<:AbstractArray}, space) = batch(obs, space)
_obs_batch(obs::AbstractVector{<:Integer}, space) = batch(obs, space)
_obs_batch(obs::AbstractArray, space) = obs

# Actions batched with the env index last; models may also return one action per env.
_actions_batch(actions::AbstractVector{<:AbstractArray}, space) = batch(actions, space)
_actions_batch(actions::AbstractArray, space) = actions

# Policy actions as stored in buffers, batched with the env index last: the raw actions
# for `Box` spaces, a `(1, n)` matrix of env actions for `Discrete` spaces.
_stored_actions_batch(::AbstractActionAdapter, actions_batched, space::Box) = _actions_batch(actions_batched, space)
function _stored_actions_batch(adapter::AbstractActionAdapter, actions_batched, space::Discrete)
    actions = _stored_action.(Ref(adapter), _action_slices(actions_batched), Ref(space))
    return reshape(actions, 1, :)
end

# One action per env from a stored actions batch
_unbatch_stored_actions(actions::AbstractArray, ::Box) = _action_slices(actions)
_unbatch_stored_actions(actions::AbstractMatrix, ::Discrete) = vec(actions)

# `(stored_actions_batch, values, logprobs)` for a batch of observations, all on the host
function _rollout_actions_values(cache::RLCache, observations::AbstractArray)
    ps = parameters(cache)
    st = rollout_inference_state(states(cache))
    obs_batch = _obs_batch(observations, observation_space(cache.prob.env))
    dev = cache.device
    obs_batch = canonicalize_device_batch(dev, obs_batch |> dev)
    actions_batched, values, logprobs, st = execute_rollout_action_values(
        dev,
        cache,
        obs_batch,
        ps,
        st,
        cache.rng,
    )
    set_states!(cache, st)
    actions = _stored_actions_batch(cache.adapter, cpu_device()(actions_batched), action_space(cache.prob.env))
    return actions, _host_vector(values), _host_vector(logprobs)
end

function get_action_and_values(cache::RLCache, observations::AbstractArray)
    actions_batched, values, logprobs = _rollout_actions_values(cache, observations)
    actions = _unbatch_stored_actions(actions_batched, action_space(cache.prob.env))
    return actions, values, logprobs
end

# Raw policy actions for a batch of observations, batched on the host
function _predict_actions_batch(
        cache::RLCache,
        observations::AbstractArray;
        deterministic::Bool = false,
        rng::AbstractRNG = cache.rng,
    )
    ps = parameters(cache)
    st = rollout_inference_state(states(cache))
    obs_batch = _obs_batch(observations, observation_space(cache.prob.env))
    dev = cache.device
    obs_batch = canonicalize_device_batch(dev, obs_batch |> dev)
    actions_batched, st = execute_rollout_predict_actions(
        dev,
        cache,
        obs_batch,
        ps,
        st;
        deterministic,
        rng,
    )
    set_states!(cache, st)
    return cpu_device()(actions_batched)
end

function predict_actions(
        cache::RLCache,
        observations::AbstractArray;
        deterministic::Bool = false,
        rng::AbstractRNG = cache.rng,
        raw::Bool = false,
    )
    actions = _action_slices(_predict_actions_batch(cache, observations; deterministic, rng))
    if raw
        return actions
    end
    return _stored_action.(Ref(cache.adapter), actions, Ref(action_space(cache.prob.env)))
end

function predict_actions_raw(cache::RLCache, observations::AbstractArray)
    return predict_actions(cache, observations; raw = true)
end

function predict_values(cache::RLCache, observations::AbstractArray)
    ps = parameters(cache)
    st = rollout_inference_state(states(cache))
    obs_batch = _obs_batch(observations, observation_space(cache.prob.env))
    dev = cache.device
    obs_batch = canonicalize_device_batch(dev, obs_batch |> dev)
    values, st = execute_rollout_predict_values(dev, cache, obs_batch, ps, st)
    set_states!(cache, st)
    return _host_vector(values)
end

# Host rollout inference helpers used when `use_host_rollout(cache.device)` is true.
function _rollout_actions_values_host(cache::RLCache, observations::AbstractArray, ps, st)
    obs_batch = _obs_batch(observations, observation_space(cache.prob.env))
    actions_batched, values, logprobs, new_st = execute_rollout_action_values(
        cpu_device(),
        cache,
        obs_batch,
        ps,
        st,
        cache.rng,
    )
    actions = _stored_actions_batch(cache.adapter, actions_batched, action_space(cache.prob.env))
    return actions, collect(values), collect(logprobs), new_st
end

function _predict_actions_batch_host(cache::RLCache, observations::AbstractArray, ps, st)
    obs_batch = _obs_batch(observations, observation_space(cache.prob.env))
    actions_batched, new_st = execute_rollout_predict_actions(
        cpu_device(),
        cache,
        obs_batch,
        ps,
        st;
        deterministic = false,
        rng = cache.rng,
    )
    return actions_batched, new_st
end

function _predict_values_host(cache::RLCache, observations::AbstractArray, ps, st)
    obs_batch = _obs_batch(observations, observation_space(cache.prob.env))
    values, new_st = execute_rollout_predict_values(cpu_device(), cache, obs_batch, ps, st)
    return collect(values), new_st
end
