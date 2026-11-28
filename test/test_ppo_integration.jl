using Test
using Drill
using DrillInterface
using Random
using Enzyme
using Lux: Lux
include("setup.jl")
using .TestSetup

@testset "PPO smoke test improves tracking env performance" begin
    function make_parallel_env(seed::Int, n_envs::Int)
        envs = [TrackingTargetEnv(16, Random.MersenneTwister(seed + i)) for i in 1:n_envs]
        penv = BroadcastedParallelEnv(envs)
        reset!(penv; seed)
        return penv
    end

    n_envs = 4
    train_env = make_parallel_env(1_234, n_envs)
    baseline_env = make_parallel_env(9_999, n_envs)
    trained_eval_env = make_parallel_env(9_999, n_envs)

    obs_space = DrillInterface.observation_space(train_env)
    act_space = DrillInterface.action_space(train_env)

    layer = ActorCriticModel(obs_space, act_space; hidden_dims = [64, 64])
    alg = PPO(; n_steps = 64, batch_size = 32, epochs = 10, learning_rate = 3.0f-3)
    max_steps = alg.n_steps * n_envs * 50
    cache = init(
        RLProblem(train_env, layer),
        alg;
        max_steps,
        verbosity = 0,
        rng = Random.MersenneTwister(42),
        logger = NoTrainingLogger(),
    )

    policy = extract_policy(cache)
    @test policy isa Drill.NeuralPolicy{<:Any, typeof(Drill.parameters(cache)), <:Any, typeof(act_space)}
    @test cache.device isa typeof(Drill.cpu_device())

    baseline_stats = evaluate(policy, baseline_env; n_eval_episodes = 64, deterministic = true, warn = false)
    baseline_mean_step = baseline_stats.mean_reward / baseline_stats.mean_length
    @test baseline_mean_step < 0.6f0

    solve!(cache)

    trained_stats = evaluate(extract_policy(cache), trained_eval_env; n_eval_episodes = 64, deterministic = true, warn = false)

    trained_mean_step = trained_stats.mean_reward / trained_stats.mean_length
    @test trained_mean_step > baseline_mean_step + 0.2f0
    @test trained_mean_step > 0.75f0
end

@testset "PPO agent serialization roundtrip" begin
    function make_parallel_env(seed::Int, n_envs::Int)
        envs = [TrackingTargetEnv(16, Random.MersenneTwister(seed + i)) for i in 1:n_envs]
        penv = MultiThreadedParallelEnv(envs)
        reset!(penv; seed)
        return penv
    end

    n_envs = 2
    train_env = make_parallel_env(321, n_envs)

    obs_space = DrillInterface.observation_space(train_env)
    act_space = DrillInterface.action_space(train_env)

    layer = ActorCriticModel(obs_space, act_space; hidden_dims = [32, 32])
    alg = PPO(; n_steps = 16, batch_size = 16, epochs = 2, learning_rate = 5.0f-4)

    max_steps = alg.n_steps * n_envs * 10
    cache = init(
        RLProblem(train_env, layer),
        alg;
        max_steps,
        verbosity = 0,
        rng = Random.MersenneTwister(77),
        logger = NoTrainingLogger(),
    )
    solve!(cache)

    mktempdir() do dir
        path = joinpath(dir, "ppo_agent")
        saved_path = save_model_params_and_state(cache, path)

        new_layer = ActorCriticModel(obs_space, act_space; hidden_dims = [32, 32])
        new_cache = init(
            RLProblem(train_env, new_layer),
            alg;
            max_steps,
            verbosity = 0,
            rng = Random.MersenneTwister(88),
            logger = NoTrainingLogger(),
        )

        load_model_params_and_state!(new_cache, alg, saved_path)

        @test Drill.parameters(new_cache) == Drill.parameters(cache)
        @test Drill.states(new_cache) == Drill.states(cache)

        observations = [rand(Random.MersenneTwister(42), obs_space) for _ in 1:5]
        original_actions = predict_actions(cache, observations; deterministic = true, rng = Random.MersenneTwister(999))
        loaded_actions = predict_actions(new_cache, observations; deterministic = true, rng = Random.MersenneTwister(999))
        @test original_actions == loaded_actions
    end
end

@testset "extract_policy(cache) uses the env stack" begin
    penv = BroadcastedParallelEnv([CustomEnv(8) for _ in 1:2])
    norm_env = NormalizeWrapperEnv(penv)
    env = MonitorWrapperEnv(norm_env)
    layer = ActorCriticModel(observation_space(env), action_space(env); hidden_dims = [8])
    cache = init(RLProblem(env, layer), PPO(; n_steps = 8, batch_size = 8, epochs = 1); max_steps = 16, verbosity = 0, rng = Random.Xoshiro(3))
    solve!(cache)

    policy = extract_policy(cache)
    @test policy isa NormWrapperPolicy
    @test policy.policy.action_space == action_space(env)
    @test policy.obs_rms !== norm_env.obs_rms
    @test policy.obs_rms.mean == norm_env.obs_rms.mean
    mean_before = copy(policy.obs_rms.mean)
    norm_env.obs_rms.mean .+= 1.0f0
    @test policy.obs_rms.mean == mean_before

    manual = extract_policy(cache.model, Drill.parameters(cache), Drill.states(cache), cache.adapter, norm_env)
    @test manual.obs_rms !== norm_env.obs_rms

    plain_cache = init(RLProblem(penv, layer), PPO(; n_steps = 8, batch_size = 8, epochs = 1); max_steps = 16, verbosity = 0)
    @test extract_policy(plain_cache) isa NeuralPolicy
end

@testset "NeuralPolicy accepts a scalar Discrete observation" begin
    model = DiscreteActorCriticModel(Discrete(5), Discrete(3); hidden_dims = [8])
    ps, st = Lux.setup(Random.Xoshiro(0), model)
    policy = extract_policy(model, ps, st, Drill.DiscreteAdapter())
    action = policy(2)
    @test action in Discrete(3)
    @test policy([1, 2, 3]) isa AbstractVector
end

@testset "Inference states are in test mode" begin
    st = Lux.initialstates(Random.Xoshiro(0), Lux.Chain(Lux.Dense(2 => 2), Lux.Dropout(0.5f0)))
    @test st.layer_2.training == Val(true)
    @test Drill.rollout_inference_state(st).layer_2.training == Val(false)
    @test Drill.deployment_inference_state(st).layer_2.training == Val(false)
end

@testset "PPO training with value clipping and a size-one last minibatch" begin
    for (n_steps, n_envs, batch_size, kwargs) in (
            (8, 2, 8, (; clip_range_vf = 0.2f0)),
            (5, 2, 3, (;)),
            (5, 2, 3, (; clip_range_vf = 0.2f0)),
        )
        env = BroadcastedParallelEnv([CustomEnv(8, Random.Xoshiro(i)) for i in 1:n_envs])
        model = ActorCriticModel(observation_space(env), action_space(env); hidden_dims = [16, 16])
        alg = PPO(; n_steps, batch_size, epochs = 2, kwargs...)
        cache = init(
            RLProblem(env, model), alg;
            max_steps = 2 * n_steps * n_envs, verbosity = 0, rng = Random.Xoshiro(42), logger = NoTrainingLogger(),
        )
        solve!(cache)
        @test cache.gradient_updates > 0
        @test all(isfinite, cache.stats[:losses])
        @test all(isfinite, cache.stats[:value_losses])
    end
end
