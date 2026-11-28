using Test
using Drill
using DrillInterface
using Random
using Lux
using Lux: cpu_device
using Enzyme
using Zygote
using Reactant
include("../setup.jl")
using .TestSetup

@testset "Training with Reactant device" begin
    continuous_env = BroadcastedParallelEnv([CustomEnv(8) for _ in 1:2])
    continuous_obs_space = DrillInterface.observation_space(continuous_env)
    continuous_action_space = DrillInterface.action_space(continuous_env)

    Reactant.set_default_backend("cpu")
    device = Lux.reactant_device()
    layer = ActorCriticModel(continuous_obs_space, continuous_action_space; hidden_dims = [16, 16])
    alg = PPO(; n_steps = 8, batch_size = 8, epochs = 2)
    cache = init(RLProblem(continuous_env, layer), alg; max_steps = 32, verbosity = 0, rng = Random.Xoshiro(42), device)

    cache.ad_type = AutoEnzyme()
    initial_params = deepcopy(cpu_device()(Drill.parameters(cache)))
    solve!(cache)
    @test Drill.get_device(Drill.parameters(cache)) isa Lux.ReactantDevice
    @test cpu_device()(Drill.parameters(cache)) != initial_params
    @test cache.gradient_updates > 0
    # inference kernels plus the compiled update
    @test Drill.reactant_cache_entry_count(cache) > 0
end

@testset "Learning rate schedule with Reactant device" begin
    env = BroadcastedParallelEnv([CustomEnv(8) for _ in 1:2])
    Reactant.set_default_backend("cpu")
    device = Lux.reactant_device()
    layer = ActorCriticModel(observation_space(env), action_space(env); hidden_dims = [16, 16])

    # The compiled update reads the adjusted rate: a zero rate leaves the parameters as they are
    alg = PPO(; n_steps = 8, batch_size = 8, epochs = 1, learning_rate = p -> p < 0.5 ? 1.0f-3 : 0.0f0)
    cache = init(RLProblem(env, layer), alg; max_steps = 64, verbosity = 0, rng = Random.Xoshiro(42), device)
    cache.ad_type = AutoEnzyme()
    initial_ps = deepcopy(cpu_device()(Drill.parameters(cache)))
    step!(cache)
    ps = deepcopy(cpu_device()(Drill.parameters(cache)))
    @test ps != initial_ps
    entries = Drill.reactant_cache_entry_count(cache)
    step!(cache)
    step!(cache)
    @test cpu_device()(Drill.parameters(cache)) == ps
    # Changing the rate does not recompile the update
    @test Drill.reactant_cache_entry_count(cache) == entries
end

@testset "PPO update parity: CPU vs compiled on Reactant" begin
    env = BroadcastedParallelEnv([CustomEnv(8, Random.Xoshiro(i)) for i in 1:2])
    layer = ActorCriticModel(observation_space(env), action_space(env); hidden_dims = [16, 16])
    alg = PPO(; n_steps = 8, batch_size = 16, epochs = 1)
    cache = init(RLProblem(env, layer), alg; max_steps = 16, verbosity = 0, rng = Random.Xoshiro(42))
    Drill.collect_rollout!(cache.buffer, cache, alg, env)
    Drill.prepare_rollout!(cache.buffer, alg)
    b = cache.buffer
    batch = (
        b.observations, Drill.prepare_training_actions(b.actions, action_space(b)),
        b.advantages, b.returns, b.logprobs, b.values,
    )
    initial = deepcopy(cache.learner)
    cpu_learner, cpu_metrics = ppo_update(alg, cache.model, deepcopy(initial), batch, AutoZygote())

    Reactant.set_default_backend("cpu")
    dev = Lux.reactant_device()
    r_cache = init(RLProblem(env, layer), alg; max_steps = 16, verbosity = 0, rng = Random.Xoshiro(42), device = dev)
    r_learner = Drill.init_learner(
        alg, cache.model, dev(initial.ps), dev(initial.st); device = dev,
    )
    ad = Drill.gradient_backend(dev, AutoEnzyme())
    new_r_learner, r_metrics = Drill.run_update(dev, r_cache, ppo_update, alg, cache.model, r_learner, dev(batch), ad)
    r_metrics = Drill.host_metrics(r_metrics)
    @test Drill.reactant_cache_entry_count(r_cache) == 1

    for name in keys(cpu_metrics)
        @test isapprox(r_metrics[name], cpu_metrics[name]; rtol = 1.0e-4, atol = 1.0e-6)
    end
    cpu_ps = cpu_learner.ps
    r_ps = cpu_device()(new_r_learner.ps)
    @test Lux.Functors.fleaves(r_ps) |> length == Lux.Functors.fleaves(cpu_ps) |> length
    for (r, c) in zip(Lux.Functors.fleaves(r_ps), Lux.Functors.fleaves(cpu_ps))
        @test isapprox(r, c; rtol = 1.0e-4)
    end
    # The parameter step itself agrees, not only the (nearly equal) parameters
    init_ps = initial.ps
    for (r, c, p) in zip(Lux.Functors.fleaves(r_ps), Lux.Functors.fleaves(cpu_ps), Lux.Functors.fleaves(init_ps))
        @test isapprox(r .- p, c .- p; rtol = 1.0e-2, atol = 1.0e-6)
    end

    # Running the compiled update again reuses the cached executable
    Drill.run_update(dev, r_cache, ppo_update, alg, cache.model, new_r_learner, dev(batch), ad)
    @test Drill.reactant_cache_entry_count(r_cache) == 1
end

@testset "PPO constructor builds learner on Reactant device without warning" begin
    continuous_env = BroadcastedParallelEnv([CustomEnv(8) for _ in 1:2])
    continuous_obs_space = DrillInterface.observation_space(continuous_env)
    continuous_action_space = DrillInterface.action_space(continuous_env)

    Reactant.set_default_backend("cpu")
    device = Lux.reactant_device()
    layer = ActorCriticModel(continuous_obs_space, continuous_action_space; hidden_dims = [16, 16])
    alg = PPO(; n_steps = 8, batch_size = 8, epochs = 2)

    cache = @test_logs min_level = Base.CoreLogging.Warn begin
        init(RLProblem(continuous_env, layer), alg; max_steps = 32, verbosity = 0, rng = Random.Xoshiro(42), device)
    end

    @test cache isa Drill.RLCache
    @test cache.learner isa Drill.PPOLearner
    @test Drill.get_device(Drill.parameters(cache)) !== nothing
    @test isnothing(cache.inference_cache)
end
