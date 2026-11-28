"""
    MultiAgentParallelEnv(envs::Vector{<:AbstractParallelEnv})

Concatenates several parallel environments into one, stepping them concurrently with
`@threads`. Observations, rewards and flags are stacked in the order of `envs`.
"""
struct MultiAgentParallelEnv{E <: AbstractParallelEnv} <: AbstractParallelEnv
    envs::Vector{E}
    env_counts::Vector{Int}  # Number of sub-envs in each parallel env
    total_envs::Int          # Sum of all env_counts
    chunk_ranges::Vector{UnitRange{Int}}  # Index range of each parallel env in the stacked results

    function MultiAgentParallelEnv(envs::Vector{E}) where {E <: AbstractParallelEnv}
        @assert !isempty(envs) "Must provide at least one parallel environment"
        @assert all(env -> isequal(observation_space(env), observation_space(envs[1])), envs) "All sub-environments must have the same observation space"
        @assert all(env -> isequal(action_space(env), action_space(envs[1])), envs) "All sub-environments must have the same action space"
        env_counts = [number_of_envs(env) for env in envs]
        stops = cumsum(env_counts)
        chunk_ranges = UnitRange{Int}[(stop - count + 1):stop for (stop, count) in zip(stops, env_counts)]
        return new{E}(envs, env_counts, sum(env_counts), chunk_ranges)
    end
end

number_of_envs(env::MultiAgentParallelEnv) = env.total_envs
observation_space(env::MultiAgentParallelEnv) = observation_space(env.envs[1])
action_space(env::MultiAgentParallelEnv) = action_space(env.envs[1])

_obs_chunk(obs::AbstractArray, range::UnitRange{Int}) = selectdim(obs, ndims(obs), range)

function observe(env::MultiAgentParallelEnv)
    obs = allocate_observations(observation_space(env), number_of_envs(env))
    for (k, sub_env) in enumerate(env.envs)
        _obs_chunk(obs, env.chunk_ranges[k]) .= observe(sub_env)
    end
    return obs
end

function reset!(env::MultiAgentParallelEnv; seed::Union{Nothing, Integer} = nothing)
    ranges = env.chunk_ranges
    obs = allocate_observations(observation_space(env), number_of_envs(env))
    @threads for k in eachindex(env.envs)
        _obs_chunk(obs, ranges[k]) .= reset!(env.envs[k]; seed = _sub_seed(seed, first(ranges[k]) - 1))
    end
    return obs
end

function step!(env::MultiAgentParallelEnv, actions::AbstractVector)
    n = number_of_envs(env)
    @assert length(actions) == n "Number of actions ($(length(actions))) must match total number of environments ($n)"
    ranges = env.chunk_ranges
    space = observation_space(env)
    obs = allocate_observations(space, n)
    final_obs = allocate_observations(space, n)
    rewards = Vector{reward_type(space)}(undef, n)
    terminateds = Vector{Bool}(undef, n)
    truncateds = Vector{Bool}(undef, n)
    infos = Vector{Any}(nothing, n)
    has_infos = zeros(Bool, length(env.envs))
    @threads for k in eachindex(env.envs)
        r = ranges[k]
        sub_obs, sub_rewards, sub_terms, sub_truncs, sub_final, sub_infos = step!(env.envs[k], view(actions, r))
        _obs_chunk(obs, r) .= sub_obs
        _obs_chunk(final_obs, r) .= sub_final
        rewards[r] .= sub_rewards
        terminateds[r] .= sub_terms
        truncateds[r] .= sub_truncs
        if !isnothing(sub_infos)
            copyto!(view(infos, r), sub_infos)
            has_infos[k] = true
        end
    end
    return obs, rewards, terminateds, truncateds, final_obs, any(has_infos) ? infos : nothing
end

# MultiAgentParallelEnv show methods
function Base.show(io::IO, env::MultiAgentParallelEnv{E}) where {E}
    return print(io, "MultiAgentParallelEnv{", E, "}(", length(env.envs), " parallel envs, ", env.total_envs, " total envs)")
end

function Base.show(io::IO, ::MIME"text/plain", env::MultiAgentParallelEnv{E}) where {E}
    println(io, "MultiAgentParallelEnv{", E, "}")
    println(io, "  - Number of parallel environments: ", length(env.envs))
    println(io, "  - Total environments: ", env.total_envs)
    println(io, "  - Environment counts per parallel env: ", env.env_counts)
    println(io, "  - Observation space: ", observation_space(env))
    println(io, "  - Action space: ", action_space(env))
    for (i, sub_env) in enumerate(env.envs)
        println(io, "  - Parallel env ", i, " (", env.env_counts[i], " envs): ")
        show(io, sub_env)
        if i < length(env.envs)
            println(io)
        end
    end
    return
end
