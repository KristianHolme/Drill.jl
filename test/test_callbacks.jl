using Test
using Drill
using DrillInterface
using Enzyme
include("setup.jl")
using .TestSetup

@testset "callbacks locals" begin
    alg = PPO(; ent_coef = 0.1f0, n_steps = 256, batch_size = 64, epochs = 10)
    env = BroadcastedParallelEnv([CustomEnv() for _ in 1:8])
    env = MonitorWrapperEnv(env)
    env = NormalizeWrapperEnv(env, gamma = alg.gamma)

    layer = ActorCriticModel(observation_space(env), action_space(env))
    cache = init(RLProblem(env, layer), alg; max_steps = 3000, verbosity = 0)

    function test_cache(cache, keys_to_check::Vector{Symbol})
        for key in keys_to_check
            key_in_cache = hasproperty(cache, key)
            @test key_in_cache
            if !key_in_cache
                @debug "key $key not in cache"
            end
        end
        true
    end

    @kwdef struct OnTrainingStartCheckLocalsCallback <: AbstractCallback
        keys::Vector{Symbol} = [
            :prob, :alg, :model, :adapter, :learner, :buffer, :logger, :rng,
            :max_steps, :steps_taken, :gradient_updates, :callbacks,
        ]
    end
    function Drill.on_training_start(callback::OnTrainingStartCheckLocalsCallback, cache)
        test_cache(cache, callback.keys)
        true
    end

    @kwdef struct OnRolloutStartCheckLocalsCallback <: AbstractCallback
        first_keys::Vector{Symbol} = [
            :prob, :alg, :model, :adapter, :learner, :buffer, :logger,
            :max_steps, :steps_taken,
        ]
        subsequent_keys::Vector{Symbol} = [:prob, :alg, :max_steps, :steps_taken]
    end
    function Drill.on_rollout_start(callback::OnRolloutStartCheckLocalsCallback, cache)
        test_cache(cache, callback.first_keys)
        if steps_taken(cache) > 0
            test_cache(cache, callback.subsequent_keys)
        end
        true
    end
    cache.callbacks = [OnTrainingStartCheckLocalsCallback(), OnRolloutStartCheckLocalsCallback()]
    solve!(cache)
end

@testset "callbacks early stopping" begin
    function setup_agent_env_alg()
        alg = PPO(; ent_coef = 0.1f0, n_steps = 64, batch_size = 64, epochs = 10)
        env = BroadcastedParallelEnv([CustomEnv() for _ in 1:8])
        env = MonitorWrapperEnv(env)
        env = NormalizeWrapperEnv(env, gamma = alg.gamma)

        layer = ActorCriticModel(observation_space(env), action_space(env))
        cache = init(RLProblem(env, layer), alg; max_steps = 3000, verbosity = 0)
        return cache, env, alg
    end

    @kwdef struct OnTrainingStartStopEarlyCallback <: AbstractCallback end
    function Drill.on_training_start(callback::OnTrainingStartStopEarlyCallback, cache)
        return false
    end
    cache, env, alg = setup_agent_env_alg()
    cache.callbacks = [OnTrainingStartStopEarlyCallback()]
    solve!(cache)
    @test steps_taken(cache) == 0

    cache, env, alg = setup_agent_env_alg()
    @kwdef struct OnRolloutStartStopEarlyCallback <: AbstractCallback end
    function Drill.on_rollout_start(callback::OnRolloutStartStopEarlyCallback, cache)
        return false
    end
    cache.callbacks = [OnRolloutStartStopEarlyCallback()]
    solve!(cache)
    @test steps_taken(cache) == 0

    cache, env, alg = setup_agent_env_alg()
    @kwdef struct OnStepStopEarlyCallback <: AbstractCallback
        threshold::Int = 512
    end
    function Drill.on_step(callback::OnStepStopEarlyCallback, cache)
        return steps_taken(cache) < callback.threshold
    end
    cache.callbacks = [OnStepStopEarlyCallback(500)]
    solve!(cache)
    @test steps_taken(cache) == 512
end

struct CountingAlgorithm <: Drill.AbstractAlgorithm end
Drill.Algorithms.action_adapter(::CountingAlgorithm, ::Box) = Drill.ClampAdapter()
Drill.Algorithms.compatible(::CountingAlgorithm, ::Any) = true
function Drill.Algorithms.init_learner(::CountingAlgorithm, model, ps, st; rng, device)
    return Drill.Algorithms.PPOLearner(ps, st, nothing)
end
function Drill.Algorithms.train_step!(cache, ::CountingAlgorithm)
    cache.steps_taken += 4
    cache.gradient_updates += 1
    return cache
end

@testset "solve! runs custom algorithms" begin
    env = BroadcastedParallelEnv([CustomEnv() for _ in 1:2])
    layer = ActorCriticModel(observation_space(env), action_space(env); hidden_dims = [4])
    cache = init(RLProblem(env, layer), CountingAlgorithm(); max_steps = 12, verbosity = 0, buffer = Any[])
    solve!(cache)
    @test cache.steps_taken == 12
    @test cache.gradient_updates == 3
end
