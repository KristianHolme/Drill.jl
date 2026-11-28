using Test
using Drill
using DrillInterface
using Random
using Lux
using Zygote
using Enzyme
using LinearAlgebra
include("setup.jl")
using .TestSetup

@testset "SAC get_actions_from_features dimension mismatch detection" begin
    rng = Random.Xoshiro(42)

    @testset "get_actions_from_features dimension mismatch detection" begin
        @testset "Compatible feature dimensions" begin
            obs_space = Box(Float32[-1.0, -1.0], Float32[1.0, 1.0])
            action_space = Box(Float32[-1.0, -1.0], Float32[1.0, 1.0])

            layer = ContinuousActorCriticModel(obs_space, action_space; hidden_dims = [4, 4], critic_type = QCritic())
            ps = Lux.initialparameters(rng, layer)
            st = Lux.initialstates(rng, layer)

            for batch_size in [1, 2, 4, 8]
                obs = rand(obs_space, batch_size)
                batch_obs = DrillInterface.batch(obs, obs_space)
                actor_feats, critic_feats, st = Drill.extract_features(layer, batch_obs, ps, st)
                @test_nowarn Drill.get_actions_from_features(layer, actor_feats, ps, st)
            end
        end

        @testset "Feature dimension mismatches" begin
            @testset "Original error scenario: 2D obs -> 2D action" begin
                obs_space = Box(Float32[-1.0, -1.0], Float32[1.0, 1.0])
                action_space = Box(Float32[-1.0, -1.0], Float32[1.0, 1.0])

                layer = ContinuousActorCriticModel(obs_space, action_space; hidden_dims = [4, 4], critic_type = QCritic())
                ps = Lux.initialparameters(rng, layer)
                st = Lux.initialstates(rng, layer)

                batch_size = 2
                feats = randn(Float32, 2, batch_size)
                @test_nowarn Drill.get_actions_from_features(layer, feats, ps, st)
            end

            @testset "Mismatched feature dimensions" begin
                obs_space = Box(Float32[-1.0, -1.0], Float32[1.0, 1.0])
                action_space = Box(Float32[-1.0, -1.0], Float32[1.0, 1.0])

                layer = ContinuousActorCriticModel(obs_space, action_space; hidden_dims = [6, 4], critic_type = QCritic())
                ps = Lux.initialparameters(rng, layer)
                st = Lux.initialstates(rng, layer)

                batch_size = 2

                wrong_feats = randn(Float32, 4, batch_size)
                @test_throws Exception Drill.get_actions_from_features(layer, wrong_feats, ps, st)

                wrong_feats_1d = randn(Float32, 1, batch_size)
                @test_throws Exception Drill.get_actions_from_features(layer, wrong_feats_1d, ps, st)
            end
        end

        @testset "Various obs/action dimension combinations" begin
            test_cases = [
                (1, 1), (1, 2), (1, 4),
                (2, 1), (2, 2), (2, 4),
                (4, 1), (4, 2), (4, 4),
                (8, 2), (8, 4),
            ]

            for (obs_dim, action_dim) in test_cases
                @testset "$(obs_dim)D obs, $(action_dim)D action" begin
                    obs_space = Box(-1.0f0, 1.0f0, (obs_dim,))
                    action_space = Box(-1.0f0, 1.0f0, (action_dim,))

                    hidden_dim = max(obs_dim, action_dim) * 2
                    layer = ContinuousActorCriticModel(
                        obs_space, action_space;
                        hidden_dims = [hidden_dim, hidden_dim],
                        critic_type = QCritic()
                    )
                    ps = Lux.initialparameters(rng, layer)
                    st = Lux.initialstates(rng, layer)

                    batch_size = 2
                    feats = randn(Float32, obs_dim, batch_size)
                    actions, new_st = @test_nowarn Drill.get_actions_from_features(layer, feats, ps, st)

                    @test size(actions) == (action_dim, batch_size)
                end
            end
        end

        @testset "Batch size edge cases" begin
            obs_space = Box(Float32[-1.0, -1.0], Float32[1.0, 1.0])
            action_space = Box(Float32[-1.0, -1.0], Float32[1.0, 1.0])

            layer = ContinuousActorCriticModel(obs_space, action_space; hidden_dims = [4, 4], critic_type = QCritic())
            ps = Lux.initialparameters(rng, layer)
            st = Lux.initialstates(rng, layer)

            for batch_size in [1, 2, 3, 4, 5, 8, 16]
                feats = randn(Float32, 2, batch_size)
                actions, new_st = @test_nowarn Drill.get_actions_from_features(layer, feats, ps, st)
                @test size(actions) == (2, batch_size)
            end
        end

        @testset "Network architecture edge cases" begin
            obs_space = Box(Float32[-1.0, -1.0], Float32[1.0, 1.0])
            action_space = Box(Float32[-1.0, -1.0], Float32[1.0, 1.0])

            hidden_configs = [
                [2, 2],
                [4, 2],
                [2, 4],
                [8, 4, 2],
                [16, 8],
            ]

            for hidden_dims in hidden_configs
                @testset "Hidden dims: $(hidden_dims)" begin
                    layer = ContinuousActorCriticModel(
                        obs_space, action_space;
                        hidden_dims = hidden_dims,
                        critic_type = QCritic()
                    )
                    ps = Lux.initialparameters(rng, layer)
                    st = Lux.initialstates(rng, layer)

                    batch_size = 2
                    feats = randn(Float32, 2, batch_size)
                    actions, new_st = @test_nowarn Drill.get_actions_from_features(layer, feats, ps, st)
                    @test size(actions) == (2, batch_size)
                end
            end
        end

        @testset "Original error reproduction" begin
            obs_space = Box(Float32[-1.0, -1.0], Float32[1.0, 1.0])
            action_space = Box(Float32[-1.0, -1.0], Float32[1.0, 1.0])

            layer = ContinuousActorCriticModel(obs_space, action_space; hidden_dims = [64, 64], critic_type = QCritic())
            ps = Lux.initialparameters(rng, layer)
            st = Lux.initialstates(rng, layer)

            batch_size = 4
            feats = randn(Float32, 2, batch_size)

            actions, new_st = @test_nowarn Drill.get_actions_from_features(layer, feats, ps, st)
            @test size(actions) == (2, batch_size)

            wrong_feats_1d = randn(Float32, 1, batch_size)
            @test_throws Exception Drill.get_actions_from_features(layer, wrong_feats_1d, ps, st)

            wrong_feats_4d = randn(Float32, 4, batch_size)
            @test_throws Exception Drill.get_actions_from_features(layer, wrong_feats_4d, ps, st)
        end
    end
end

flat_params(x::AbstractArray) = vec(x)
flat_params(::Nothing) = Float32[]
flat_params(x::Union{NamedTuple, Tuple}) = reduce(vcat, map(flat_params, values(x)); init = Float32[])

@testset "SAC end-to-end gradient computation with real rollouts" begin
    using Drill: nested_all_zero, nested_norm

    @testset "Real rollout gradient computation" begin
        rng = Random.Xoshiro(42)

        env = BroadcastedParallelEnv([CustomEnv(8) for _ in 1:2])
        obs_space = DrillInterface.observation_space(env)
        action_space = DrillInterface.action_space(env)

        layer = ContinuousActorCriticModel(
            obs_space, action_space; hidden_dims = [8, 4],
            critic_type = QCritic()
        )
        alg = SAC(; start_steps = 4, batch_size = 4)
        cache = init(RLProblem(env, layer), alg; max_steps = 32, rng, verbosity = 0)

        replay_buffer = ReplayBuffer(obs_space, action_space, 100)

        n_steps = 4
        fps, _ = Drill.collect_rollout!(replay_buffer, cache, alg, env, n_steps)

        @test fps > 0
        @test length(replay_buffer) > 0

        data_loader = Drill.get_data_loader(replay_buffer, alg.batch_size, 1, true, true, rng)
        batch_data = first(data_loader)

        @testset "Critic gradient with real data" begin
            learner = cache.learner

            target_q_values = Drill.compute_target_q_values(
                alg, layer, Drill.parameters(learner), Drill.states(learner),
                (
                    next_observations = batch_data.next_observations,
                    terminated = batch_data.terminated,
                    log_ent_coef = learner.log_ent_coef,
                    rewards = batch_data.rewards,
                    target_ps = learner.target_ps,
                    target_st = learner.target_st,
                );
                rng = rng
            )

            critic_data = (
                observations = batch_data.observations,
                actions = batch_data.actions,
                target_q_values = target_q_values,
            )
            function critic_objective(critic_ps, critic_st, data)
                loss, new_st, stats = Drill.sac_critic_loss(alg, layer, critic_ps, critic_st, data)
                return loss, (new_st, stats)
            end

            critic_loss, (_, critic_stats), critic_grad = Drill.value_and_gradient(
                AutoZygote(),
                critic_objective,
                learner.critic_ps,
                learner.critic_st,
                critic_data,
            )
            enzyme_loss, _, enzyme_grad = Drill.value_and_gradient(
                AutoEnzyme(),
                critic_objective,
                learner.critic_ps,
                learner.critic_st,
                critic_data,
            )
            @test enzyme_loss ≈ critic_loss
            @test flat_params(enzyme_grad) ≈ flat_params(critic_grad)

            @test !isnothing(critic_grad)
            @test haskey(critic_grad, :critic_head)
            @test !haskey(critic_grad, :actor_head)
            @test !nested_all_zero(critic_grad.critic_head)
            @test isfinite(critic_loss)
            @test critic_loss isa Float32
            @test critic_loss > 0
            @test isfinite(critic_stats.mean_q_values)

            critic_grad_norm = nested_norm(critic_grad.critic_head, Float32)
            @test critic_grad_norm > 1.0f-10
            @test critic_grad_norm < 1000.0
        end

        @testset "Actor gradient with real data" begin
            learner = cache.learner

            ent_coef = Float32(Drill.entropy_coefficient(learner))
            actor_data = (observations = batch_data.observations, ent_coef = ent_coef)
            function actor_objective(actor_ps, actor_st, critic_ps, critic_st, data, seed)
                loss, new_st, log_probs = Drill.sac_actor_loss(
                    alg, layer, actor_ps, actor_st, critic_ps, critic_st, data;
                    rng = Random.Xoshiro(seed),
                )
                return loss, (new_st, log_probs)
            end

            actor_loss, (_, log_probs), actor_grad = Drill.value_and_gradient(
                AutoZygote(),
                actor_objective,
                learner.actor_ps,
                learner.actor_st,
                learner.critic_ps,
                learner.critic_st,
                actor_data,
                7,
            )
            enzyme_loss, _, enzyme_grad = Drill.value_and_gradient(
                AutoEnzyme(),
                actor_objective,
                learner.actor_ps,
                learner.actor_st,
                learner.critic_ps,
                learner.critic_st,
                actor_data,
                7,
            )
            @test enzyme_loss ≈ actor_loss
            @test flat_params(enzyme_grad) ≈ flat_params(actor_grad)

            @test !isnothing(actor_grad)
            @test haskey(actor_grad, :actor_head)
            @test !haskey(actor_grad, :critic_head)
            @test !nested_all_zero(actor_grad.actor_head)
            @test isfinite(actor_loss)
            @test actor_loss isa Float32
            @test length(log_probs) == size(batch_data.observations, 2)

            actor_grad_norm = nested_norm(actor_grad.actor_head, Float32)
            @test actor_grad_norm > 1.0f-10
            @test actor_grad_norm < 1000.0
        end
    end
end

@testset "ScaleAdapter maps [-1, 1] onto the box" begin
    space = Box(Float32[-2.0, 0.0], Float32[2.0, 4.0])
    adapter = ScaleAdapter()
    @test Drill.to_env(adapter, Float32[1.0, -1.0], space) == Float32[2.0, 0.0]
    @test Drill.to_env(adapter, Float32[0.0, 0.0], space) == Float32[0.0, 2.0]
    env_action = Float32[1.0, 3.0]
    @test Drill.to_env(adapter, Drill.from_env(adapter, env_action, space), space) ≈ env_action
end

@testset "SAC losses stay finite with terminating episodes" begin
    env = BroadcastedParallelEnv([CustomEnv(4, Random.Xoshiro(i)) for i in 1:2])
    model = SACModel(observation_space(env), action_space(env); hidden_dims = [16, 16])
    alg = SAC(; start_steps = 8, batch_size = 16)
    cache = init(RLProblem(env, model), alg; max_steps = 64, verbosity = 0, rng = Random.Xoshiro(1))
    solve!(cache)
    @test any(cache.buffer.terminated)
    @test all(isfinite, cache.stats[:critic_losses])
    @test all(isfinite, cache.stats[:actor_losses])
end

@testset "SAC warm-up actions are stored in policy space" begin
    envs = [CustomEnv(8, Random.Xoshiro(i)) for i in 1:2]
    for e in envs
        e.action_space = Box(Float32[-2.0, -2.0], Float32[2.0, 2.0])
    end
    env = BroadcastedParallelEnv(envs)
    model = SACModel(observation_space(env), action_space(env); hidden_dims = [16, 16])
    alg = SAC(; start_steps = 32, batch_size = 4)
    cache = init(RLProblem(env, model), alg; max_steps = 64, verbosity = 0, rng = Random.Xoshiro(1))
    Drill.collect_rollout!(cache.buffer, cache, alg, env, 16; use_random_actions = true)
    @test length(cache.buffer) == 32
    @test all(a -> all(x -> -1.0f0 <= x <= 1.0f0, a), cache.buffer.actions)
end

@testset "SAC actor gradients stay finite when tanh saturates" begin
    env = BroadcastedParallelEnv([CustomEnv(8, Random.Xoshiro(i)) for i in 1:2])
    model = SACModel(observation_space(env), action_space(env); hidden_dims = [8])
    alg = SAC(; start_steps = 4, batch_size = 4)
    cache = init(RLProblem(env, model), alg; max_steps = 32, verbosity = 0, rng = Random.Xoshiro(3))
    learner = cache.learner
    output_layer = learner.actor_ps.actor_head.layer_1.layer_2
    output_layer.weight .= 0.0f0
    output_layer.bias .= 10.0f0

    obs = reduce(hcat, [rand(Random.Xoshiro(i), observation_space(env)) for i in 1:4])
    actor_data = (observations = obs, ent_coef = 0.1f0)
    function actor_objective(actor_ps, actor_st, critic_ps, critic_st, data, seed)
        loss, new_st, log_probs = Drill.sac_actor_loss(
            alg, model, actor_ps, actor_st, critic_ps, critic_st, data;
            rng = Random.Xoshiro(seed),
        )
        return loss, (new_st, log_probs)
    end
    for ad in (AutoZygote(), AutoEnzyme())
        loss, (_, log_probs), grad = Drill.value_and_gradient(
            ad, actor_objective, learner.actor_ps, learner.actor_st,
            learner.critic_ps, learner.critic_st, actor_data, 7,
        )
        @test isfinite(loss)
        @test all(isfinite, log_probs)
        g = flat_params(grad.actor_head)
        @test all(isfinite, g)
        @test norm(g) > 0
        @test norm(grad.actor_head.layer_1.layer_2.bias) > 0
    end
end

@testset "SAC keyword constructor promotes the float type" begin
    @test SAC() isa SAC{Float32}
    alg = SAC(tau = 0.005)
    @test alg isa SAC{Float64}
    @test alg.gamma isa Float64
    @test alg.learning_rate isa Float64
    @test SAC(learning_rate = 1.0e-3) isa SAC{Float64}
    @test Drill.make_optimizer(alg).epsilon isa Float64
    @test Drill.make_optimizer(SAC()).epsilon isa Float32
    @test Drill.make_optimizer(PPO(gamma = 0.99)).epsilon isa Float64
end

mutable struct RecordingLogger <: Drill.AbstractTrainingLogger
    step::Int
    records::Vector{Dict{String, Any}}
end
RecordingLogger() = RecordingLogger(0, Dict{String, Any}[])
Drill.set_step!(lg::RecordingLogger, s::Integer) = (lg.step = s; nothing)
Drill.increment_step!(lg::RecordingLogger, Δ::Integer) = (lg.step += Δ; nothing)
Drill.log_scalar!(lg::RecordingLogger, k::AbstractString, v::Real) = (push!(lg.records, Dict{String, Any}(k => v)); nothing)
function Drill.log_metrics!(lg::RecordingLogger, kv::AbstractDict{<:AbstractString, <:Any})
    push!(lg.records, Dict{String, Any}(kv))
    return nothing
end
Drill.log_hparams!(::RecordingLogger, hparams, metrics) = nothing
Drill.flush!(::RecordingLogger) = nothing
Drill.close!(::RecordingLogger) = nothing

@testset "SAC training logs metrics to the logger" begin
    env = BroadcastedParallelEnv([CustomEnv(8, Random.Xoshiro(i)) for i in 1:2])
    model = SACModel(observation_space(env), action_space(env); hidden_dims = [8, 8])
    expected = [
        "train/actor_loss", "train/critic_loss", "train/mean_q_values",
        "train/entropy_coefficient", "train/grad_norm", "train/learning_rate",
        "train/total_steps",
    ]
    for (ent_coef, logs_entropy_loss) in ((AutoEntropyCoefficient(), true), (FixedEntropyCoefficient(0.1f0), false))
        logger = RecordingLogger()
        alg = SAC(; start_steps = 4, batch_size = 4, ent_coef)
        cache = init(RLProblem(env, model), alg; max_steps = 32, verbosity = 0, logger, rng = Random.Xoshiro(1))
        solve!(cache)
        logged = Dict{String, Any}()
        foreach(r -> merge!(logged, r), logger.records)
        for key in expected
            @test haskey(logged, key)
        end
        @test haskey(logged, "train/entropy_loss") == logs_entropy_loss
        @test logged["train/total_steps"] == cache.steps_taken
        @test logged["train/actor_loss"] ≈ cache.stats[:actor_losses][end]
        @test all(v -> !(v isa Real) || isfinite(v), values(logged))
    end
end
