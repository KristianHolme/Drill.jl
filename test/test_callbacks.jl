using Test
using Drill
using DrillInterface
using SciMLBase: ReturnCode
include("setup.jl")
using .TestSetup

@testset "callbacks locals" begin
    alg = PPO(; ent_coef = 0.1f0, n_steps = 256, batch_size = 64, epochs = 10)
    env = BroadcastedParallelEnv([CustomEnv() for _ in 1:8])
    env = MonitorWrapperEnv(env)
    env = NormalizeWrapperEnv(env, gamma = alg.gamma)

    layer = ActorCriticModel(observation_space(env), action_space(env))
    cache = init(RLProblem(env, layer), alg; max_steps = 3000, verbosity = 0, ad_type = ConstantAD())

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
        cache = init(RLProblem(env, layer), alg; max_steps = 3000, verbosity = 0, ad_type = ConstantAD())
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

@testset "on_update_end" begin
    @testset "PPO fires after update and can stop early" begin
        alg = PPO(; ent_coef = 0.0f0, n_steps = 16, batch_size = 16, epochs = 2)
        env = BroadcastedParallelEnv([CustomEnv() for _ in 1:4])
        layer = ActorCriticModel(observation_space(env), action_space(env); hidden_dims = [8, 8])

        events = Symbol[]
        rollout_updates = Int[]
        update_end_updates = Int[]
        pre_params = Ref{Any}(nothing)
        post_params = Ref{Any}(nothing)

        mutable struct PPOOrderCallback <: AbstractCallback
            stop_on_update::Bool
        end
        function Drill.on_rollout_end(::PPOOrderCallback, cache)
            push!(events, :rollout_end)
            push!(rollout_updates, cache.gradient_updates)
            pre_params[] = deepcopy(parameters(cache))
            return true
        end
        function Drill.on_update_end(cb::PPOOrderCallback, cache)
            push!(events, :update_end)
            push!(update_end_updates, cache.gradient_updates)
            post_params[] = deepcopy(parameters(cache))
            return !cb.stop_on_update
        end

        cache = init(
            RLProblem(env, layer), alg;
            max_steps = 128, verbosity = 0, ad_type = ConstantAD(), callbacks = [PPOOrderCallback(false)],
        )
        sol = solve!(cache)
        @test sol.retcode == ReturnCode.Success
        @test events == [:rollout_end, :update_end, :rollout_end, :update_end]
        @test rollout_updates == [0, 8]
        @test update_end_updates == [8, 16]
        @test pre_params[] != post_params[]

        empty!(events)
        empty!(rollout_updates)
        empty!(update_end_updates)
        cache_stop = init(
            RLProblem(env, layer), alg;
            max_steps = 128, verbosity = 0, ad_type = ConstantAD(), callbacks = [PPOOrderCallback(true)],
        )
        sol_stop = solve!(cache_stop)
        @test sol_stop.retcode == ReturnCode.Terminated
        @test steps_taken(cache_stop) == 64
        @test cache_stop.gradient_updates == 8
        @test events == [:rollout_end, :update_end]
        @test update_end_updates == [8]
    end

    @testset "SAC fires after update and can stop early" begin
        alg = SAC(;
            train_freq = 4, gradient_steps = 2, start_steps = 0,
            batch_size = 8, buffer_capacity = 64,
        )
        env = BroadcastedParallelEnv([CustomEnv() for _ in 1:2])
        layer = ContinuousActorCriticModel(
            observation_space(env), action_space(env);
            hidden_dims = [8, 8], critic_type = QCritic(),
        )

        events = Symbol[]
        rollout_updates = Int[]
        update_end_updates = Int[]

        struct SACOrderCallback <: AbstractCallback
            stop_on_update::Bool
        end
        function Drill.on_rollout_end(::SACOrderCallback, cache)
            push!(events, :rollout_end)
            push!(rollout_updates, cache.gradient_updates)
            return true
        end
        function Drill.on_update_end(cb::SACOrderCallback, cache)
            push!(events, :update_end)
            push!(update_end_updates, cache.gradient_updates)
            return !cb.stop_on_update
        end

        cache = init(
            RLProblem(env, layer), alg;
            max_steps = 16, verbosity = 0, ad_type = ConstantAD(), callbacks = [SACOrderCallback(true)],
        )
        sol = solve!(cache)
        @test sol.retcode == ReturnCode.Terminated
        @test events == [:rollout_end, :update_end]
        @test rollout_updates == [0]
        @test update_end_updates == [2]
        @test cache.gradient_updates == 2
    end
end
