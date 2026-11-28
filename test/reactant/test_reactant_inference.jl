using Test
using Drill
using DrillInterface
using Random
using Lux
using Lux: cpu_device
using ExplicitImports
using Reactant
include("../setup.jl")
using .TestSetup

@testset "Reactant rollout inference populates and reuses cache" begin
    continuous_env = BroadcastedParallelEnv([CustomEnv(8) for _ in 1:2])
    continuous_obs_space = DrillInterface.observation_space(continuous_env)
    continuous_action_space = DrillInterface.action_space(continuous_env)

    Reactant.set_default_backend("cpu")
    device = Lux.reactant_device()
    layer = ActorCriticModel(continuous_obs_space, continuous_action_space; hidden_dims = [16, 16])
    alg = PPO(; n_steps = 8, batch_size = 8, epochs = 2)
    cache = init(RLProblem(continuous_env, layer), alg; max_steps = 32, verbosity = 0, rng = Random.Xoshiro(42), device)
    observations = observe(continuous_env)

    @test Drill.reactant_cache_entry_count(cache) == 0

    actions_1 = predict_actions(cache, observations; deterministic = true, rng = Random.Xoshiro(11))
    cache_size_1 = Drill.reactant_cache_entry_count(cache)

    actions_2 = predict_actions(cache, observations; deterministic = true, rng = Random.Xoshiro(11))
    cache_size_2 = Drill.reactant_cache_entry_count(cache)
    values_only = predict_values(cache, observations)
    cache_size_values = Drill.reactant_cache_entry_count(cache)
    stochastic_actions = predict_actions(cache, observations; deterministic = false, rng = Random.Xoshiro(13))
    cache_size_stochastic = Drill.reactant_cache_entry_count(cache)

    @test !isempty(actions_1)
    @test actions_1 == actions_2
    @test cache_size_1 > 0
    @test cache_size_2 == cache_size_1
    @test length(values_only) == size(observations, 2)
    @test cache_size_values > cache_size_2
    @test length(stochastic_actions) == size(observations, 2)
    @test cache_size_stochastic > cache_size_values

    _, values, logprobs = Drill.get_action_and_values(cache, observations)
    @test length(values) == size(observations, 2)
    @test length(logprobs) == size(observations, 2)
    @test Drill.reactant_cache_entry_count(cache) > cache_size_stochastic
end

@testset "Reactant stochastic inference advances a cached device RNG" begin
    env = BroadcastedParallelEnv([CustomEnv(8) for _ in 1:2])
    Reactant.set_default_backend("cpu")
    device = Lux.reactant_device()
    layer = ActorCriticModel(observation_space(env), action_space(env); hidden_dims = [16, 16])
    alg = PPO(; n_steps = 8, batch_size = 8, epochs = 2)
    cache = init(RLProblem(env, layer), alg; max_steps = 32, verbosity = 0, rng = Random.Xoshiro(42), device)
    observations = observe(env)
    rng = Random.Xoshiro(23)

    actions_1 = predict_actions(cache, observations; deterministic = false, rng)
    entries = Drill.reactant_cache_entry_count(cache)
    actions_2 = predict_actions(cache, observations; deterministic = false, rng)
    @test actions_1 != actions_2
    @test Drill.reactant_cache_entry_count(cache) == entries

    rollout_1, _, _ = Drill.get_action_and_values(cache, observations)
    entries = Drill.reactant_cache_entry_count(cache)
    rollout_2, _, _ = Drill.get_action_and_values(cache, observations)
    @test rollout_1 != rollout_2
    @test Drill.reactant_cache_entry_count(cache) == entries
    # One device RNG for `rng` and one for `cache.rng`
    @test length(cache.inference_cache.rngs) == 2

    policy = extract_policy(cache)
    deployed_1 = policy(observations; deterministic = false, rng)
    entries = Drill.reactant_cache_entry_count(policy)
    deployed_2 = policy(observations; deterministic = false, rng)
    @test deployed_1 != deployed_2
    @test Drill.reactant_cache_entry_count(policy) == entries
    @test length(policy.cache.rngs) == 1
end

@testset "Reactant deployment inference populates cache and recompiles on shape change" begin
    continuous_env = BroadcastedParallelEnv([CustomEnv(8) for _ in 1:2])
    continuous_obs_space = DrillInterface.observation_space(continuous_env)
    continuous_action_space = DrillInterface.action_space(continuous_env)

    Reactant.set_default_backend("cpu")
    device = Lux.reactant_device()
    layer = ActorCriticModel(continuous_obs_space, continuous_action_space; hidden_dims = [16, 16])
    alg = PPO(; n_steps = 8, batch_size = 8, epochs = 2)
    cache = init(RLProblem(continuous_env, layer), alg; max_steps = 32, verbosity = 0, rng = Random.Xoshiro(42), device)
    deployment_layer = extract_policy(cache)
    observations = observe(continuous_env)

    @test Drill.reactant_cache_entry_count(deployment_layer) == 0

    single_action = deployment_layer(observations[:, 1]; deterministic = true, rng = Random.Xoshiro(5))
    cache_size_single = Drill.reactant_cache_entry_count(deployment_layer)
    batch_actions = deployment_layer(observations; deterministic = true, rng = Random.Xoshiro(5))
    cache_size_batch = Drill.reactant_cache_entry_count(deployment_layer)

    @test !isempty(single_action)
    @test length(batch_actions) == size(observations, 2)
    @test cache_size_single > 0
    @test cache_size_batch > cache_size_single
end

@testset "Reactant cache invalidates on device adaptation" begin
    continuous_env = BroadcastedParallelEnv([CustomEnv(8) for _ in 1:2])
    continuous_obs_space = DrillInterface.observation_space(continuous_env)
    continuous_action_space = DrillInterface.action_space(continuous_env)

    Reactant.set_default_backend("cpu")
    device = Lux.reactant_device()
    layer = ActorCriticModel(continuous_obs_space, continuous_action_space; hidden_dims = [16, 16])
    alg = PPO(; n_steps = 8, batch_size = 8, epochs = 2)
    cache = init(RLProblem(continuous_env, layer), alg; max_steps = 32, verbosity = 0, rng = Random.Xoshiro(42), device)
    observations = observe(continuous_env)

    predict_actions(cache, observations; deterministic = true, rng = Random.Xoshiro(7))
    @test Drill.reactant_cache_entry_count(cache) > 0

    @test cache.device isa Lux.ReactantDevice
    cache_cpu = cache |> cpu_device()
    @test cache_cpu.device isa typeof(cpu_device())
    @test Drill.reactant_cache_entry_count(cache_cpu) == 0

    deployment_layer = extract_policy(cache)
    deployment_layer(observations; deterministic = true, rng = Random.Xoshiro(7))
    @test Drill.reactant_cache_entry_count(deployment_layer) > 0

    deployment_policy_cpu = deployment_layer |> cpu_device()
    @test Drill.reactant_cache_entry_count(deployment_policy_cpu) == 0
end

@testset "Reactant cache invalidates after loading layer state" begin
    continuous_env = BroadcastedParallelEnv([CustomEnv(8) for _ in 1:2])
    continuous_obs_space = DrillInterface.observation_space(continuous_env)
    continuous_action_space = DrillInterface.action_space(continuous_env)

    Reactant.set_default_backend("cpu")
    device = Lux.reactant_device()
    layer = ActorCriticModel(continuous_obs_space, continuous_action_space; hidden_dims = [16, 16])
    alg = PPO(; n_steps = 8, batch_size = 8, epochs = 2)
    cache = init(RLProblem(continuous_env, layer), alg; max_steps = 32, verbosity = 0, rng = Random.Xoshiro(42), device)
    observations = observe(continuous_env)

    predict_actions(cache, observations; deterministic = true, rng = Random.Xoshiro(19))
    @test Drill.reactant_cache_entry_count(cache) > 0

    mktempdir() do dir
        saved_path = save_model_params_and_state(cache, joinpath(dir, "ppo_agent"))
        load_model_params_and_state!(cache, alg, saved_path)
        @test Drill.reactant_cache_entry_count(cache) == 0
        @test Drill.get_device(Drill.parameters(cache)) !== nothing
    end
end

# The first optimizer leaf in a nested optimizer state
function _first_opt_leaf(x)
    x isa Drill.Solve.Optimisers.Leaf && return x
    if x isa Union{NamedTuple, Tuple}
        for v in values(x)
            leaf = _first_opt_leaf(v)
            leaf === nothing || return leaf
        end
    end
    return nothing
end

@testset "Reactant checkpoint load keeps Adam bias-correction powers" begin
    continuous_env = BroadcastedParallelEnv([CustomEnv(8) for _ in 1:2])
    continuous_obs_space = DrillInterface.observation_space(continuous_env)
    continuous_action_space = DrillInterface.action_space(continuous_env)

    Reactant.set_default_backend("cpu")
    device = Lux.reactant_device()
    layer = ActorCriticModel(continuous_obs_space, continuous_action_space; hidden_dims = [16, 16])
    alg = PPO(; n_steps = 8, batch_size = 8, epochs = 2)
    cache = init(RLProblem(continuous_env, layer), alg; max_steps = 32, verbosity = 0, rng = Random.Xoshiro(42), device)
    solve!(cache)

    host = cpu_device()
    trained_beta = Float32.(collect(host(_first_opt_leaf(cache.learner.opt_state).state[3])))
    @test all(trained_beta .< Float32.((0.9, 0.999)))

    mktempdir() do dir
        saved_path = save_model_params_and_state(cache, joinpath(dir, "ppo_agent"))
        load_model_params_and_state!(cache, alg, saved_path)
        loaded_beta = Float32.(collect(host(_first_opt_leaf(cache.learner.opt_state).state[3])))
        @test loaded_beta ≈ trained_beta
    end
end

@testset "Drill_ReactantExt ExplicitImports" begin
    ext = Base.get_extension(Drill, :Drill_ReactantExt)
    @test ext !== nothing
    @test check_no_implicit_imports(ext) === nothing
    @test check_no_stale_explicit_imports(ext) === nothing
end
