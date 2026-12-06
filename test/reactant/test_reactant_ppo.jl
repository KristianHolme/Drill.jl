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

@testset "Loss parameter schedules with Reactant device" begin
    env = BroadcastedParallelEnv([CustomEnv(8) for _ in 1:2])
    Reactant.set_default_backend("cpu")
    device = Lux.reactant_device()
    layer = ActorCriticModel(observation_space(env), action_space(env); hidden_dims = [16, 16])
    alg = PPO(;
        n_steps = 8, batch_size = 16, epochs = 1, ent_coef = LinearSchedule(0.5f0, 0),
        clip_range = LinearSchedule(0.4f0, 0.0f0), clip_range_vf = LinearSchedule(0.8f0, 0.0f0),
    )
    cache = init(RLProblem(env, layer), alg; max_steps = 64, verbosity = 0, rng = Random.Xoshiro(42), device)
    cache.ad_type = AutoEnzyme()
    step!(cache)
    entries = Drill.reactant_cache_entry_count(cache)
    step!(cache)
    # Changing the values does not recompile the update
    @test Drill.reactant_cache_entry_count(cache) == entries
    @test cache.stats[:entropy_coefficients] ≈ Float32[0.375, 0.25]
    @test cache.stats[:clip_ranges] ≈ Float32[0.3, 0.2]
    @test cache.stats[:clip_ranges_vf] ≈ Float32[0.6, 0.4]

    # The compiled update reads the given values
    b = cache.buffer
    batch = (
        b.observations, Drill.prepare_training_actions(b.actions, action_space(b)),
        b.advantages, b.returns, b.logprobs, b.values,
    )
    ad = Drill.gradient_backend(device, AutoEnzyme())
    function metrics_for(batch; params...)
        params = (; ent_coef = 0.0f0, clip_range = 0.2f0, clip_range_vf = 0.2f0, params...)
        return Drill.host_metrics(
            last(
                Drill.run_update(
                    device, cache, ppo_update, alg, cache.model, deepcopy(cache.learner), device(batch), ad,
                    map(x -> Drill.device_number(device, x), params),
                ),
            ),
        )
    end
    m0 = metrics_for(batch)
    m1 = metrics_for(batch; ent_coef = 0.5f0)
    @test m1.loss ≈ m0.loss + 0.5f0 * m0.entropy_loss rtol = 1.0e-4
    shifted = (batch[1:4]..., batch[5] .+ 0.1f0, batch[6])
    @test metrics_for(shifted; clip_range = 0.2f0).clip_fraction == 0
    @test metrics_for(shifted; clip_range = 0.05f0).clip_fraction == 1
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

# Host copies of every number and numeric array in a learner, in a fixed order
function host_numbers(x, out = Any[])
    if x isa AbstractArray{<:Number}
        push!(out, Array(x))
    elseif x isa Reactant.RNumber
        push!(out, Reactant.to_number(x))
    elseif x isa Number
        push!(out, x)
    elseif x isa AbstractArray || x isa Tuple || x isa NamedTuple
        foreach(y -> host_numbers(y, out), x)
    elseif x isa AbstractRNG || x isa Function || x === nothing
        nothing
    elseif isstructtype(typeof(x))
        foreach(f -> host_numbers(getfield(x, f), out), fieldnames(typeof(x)))
    end
    return out
end

@testset "Learner state copy keeps a backup across compiled updates" begin
    env = BroadcastedParallelEnv([CustomEnv(8, Random.Xoshiro(i)) for i in 1:2])
    layer = ActorCriticModel(observation_space(env), action_space(env); hidden_dims = [16, 16])
    alg = PPO(; n_steps = 8, batch_size = 16, epochs = 1)
    Reactant.set_default_backend("cpu")
    dev = Lux.reactant_device()
    cache = init(RLProblem(env, layer), alg; max_steps = 16, verbosity = 0, rng = Random.Xoshiro(42), device = dev)
    Drill.collect_rollout!(cache.buffer, cache, alg, env)
    Drill.prepare_rollout!(cache.buffer, alg)
    b = cache.buffer
    batch = dev(
        (
            b.observations, Drill.prepare_training_actions(b.actions, action_space(b)),
            b.advantages, b.returns, b.logprobs, b.values,
        )
    )
    ad = Drill.gradient_backend(dev, AutoEnzyme())
    learner = cache.learner
    backup = deepcopy(learner)
    learner, _ = Drill.run_update(dev, cache, ppo_update, alg, cache.model, learner, batch, ad)
    Drill.Algorithms._copy_learner_state!(backup, learner)
    expected = host_numbers(learner)
    @test host_numbers(backup) == expected
    entries = Drill.reactant_cache_entry_count(cache)
    # The compiled update writes into the learner's buffers, not the backup's
    learner, _ = Drill.run_update(dev, cache, ppo_update, alg, cache.model, learner, batch, ad)
    @test host_numbers(learner) != expected
    @test host_numbers(backup) == expected
    @test Drill.reactant_cache_entry_count(cache) == entries
end

@testset "PPO KL early stop with Reactant device" begin
    env = BroadcastedParallelEnv([CustomEnv(8, Random.Xoshiro(i)) for i in 1:2])
    layer = ActorCriticModel(observation_space(env), action_space(env); hidden_dims = [16, 16])
    alg = PPO(; n_steps = 8, batch_size = 8, epochs = 4, target_kl = 1.0f-12)
    Reactant.set_default_backend("cpu")
    device = Lux.reactant_device()
    cache = init(RLProblem(env, layer), alg; max_steps = 16, verbosity = 0, rng = Random.Xoshiro(42), device)
    cache.ad_type = AutoEnzyme()
    initial = deepcopy(cpu_device()(Drill.parameters(cache)))
    solve!(cache)
    @test cache.gradient_updates <= 1
    @test (cpu_device()(Drill.parameters(cache)) == initial) == (cache.gradient_updates == 0)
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

@testset "Compiled PPO epoch loop handles discrete actions and multiple rollouts" begin
    env = BroadcastedParallelEnv(
        [RandomDiscreteEnv(Box(Float32[-1, -1], Float32[1, 1]), Discrete(3, 0)) for _ in 1:2],
    )
    Reactant.set_default_backend("cpu")
    device = Lux.reactant_device()
    layer = ActorCriticModel(observation_space(env), action_space(env); hidden_dims = [16, 16])
    # 16 steps per rollout, batch_size = 8 -> 2 minibatches per epoch (uses compiled epoch loop)
    alg = PPO(; n_steps = 8, batch_size = 8, epochs = 2)
    cache = init(RLProblem(env, layer), alg; max_steps = 64, verbosity = 0, rng = Random.Xoshiro(42), device)
    cache.ad_type = AutoEnzyme()
    initial_ps = deepcopy(cpu_device()(Drill.parameters(cache)))

    @test_logs min_level = Base.CoreLogging.Warn step!(cache)
    entries = Drill.reactant_cache_entry_count(cache)
    @test entries == 1
    @test cache.gradient_updates == 4

    solve!(cache)
    @test Drill.reactant_cache_entry_count(cache) == entries
    @test cache.gradient_updates == 16
    @test cpu_device()(Drill.parameters(cache)) != initial_ps
    @test all(isfinite, cache.stats[:losses])
end

@testset "Compiled PPO epoch loop matches pure minibatch updates" begin
    env = BroadcastedParallelEnv([CustomEnv(8, Random.Xoshiro(i)) for i in 1:2])
    layer = ActorCriticModel(observation_space(env), action_space(env); hidden_dims = [16, 16])
    alg = PPO(; n_steps = 8, batch_size = 8, epochs = 1)
    cpu_cache = init(RLProblem(env, layer), alg; max_steps = 16, verbosity = 0, rng = Random.Xoshiro(42))
    Drill.collect_rollout!(cpu_cache.buffer, cpu_cache, alg, env)
    Drill.prepare_rollout!(cpu_cache.buffer, alg)
    b = cpu_cache.buffer
    acts = Drill.prepare_training_actions(b.actions, action_space(b))

    Reactant.set_default_backend("cpu")
    dev = Lux.reactant_device()
    r_cache = init(RLProblem(env, layer), alg; max_steps = 16, verbosity = 0, rng = Random.Xoshiro(42), device = dev)
    r_learner = Drill.init_learner(
        alg, cpu_cache.model, dev(deepcopy(cpu_cache.learner.ps)), dev(deepcopy(cpu_cache.learner.st));
        device = dev,
    )
    ad = Drill.gradient_backend(dev, AutoEnzyme())
    params = map(x -> Drill.device_number(dev, x), Drill.Algorithms.loss_parameters(alg, 0.0f0))

    host_epoch = Drill.Algorithms._gather_ppo_epoch(
        b.observations, acts, b.advantages, b.returns, b.logprobs, b.values,
        alg.batch_size, 2, Random.Xoshiro(99),
    )
    epoch_dev = dev(host_epoch)
    new_r_learner, r_metrics = Drill.run_ppo_epoch!(
        dev, r_cache, alg, r_cache.model, r_learner, epoch_dev, ad, params,
    )
    Drill.free_device_batch!(dev, epoch_dev)
    r_metrics = Drill.host_metrics(r_metrics)

    cpu_learner = deepcopy(cpu_cache.learner)
    cpu_metrics_list = Any[]
    for mb in 1:2
        mb_batch = (
            host_epoch[1][:, :, mb], host_epoch[2][:, :, mb],
            host_epoch[3][:, mb], host_epoch[4][:, mb],
            host_epoch[5][:, mb], host_epoch[6][:, mb],
        )
        cpu_learner, cm = ppo_update(alg, cpu_cache.model, cpu_learner, mb_batch, AutoZygote())
        push!(cpu_metrics_list, cm)
    end
    for k in keys(r_metrics)
        expected = 0.5f0 * (Float32(cpu_metrics_list[1][k]) + Float32(cpu_metrics_list[2][k]))
        @test isapprox(r_metrics[k], expected; rtol = 1.0e-4, atol = 1.0e-6)
    end
    r_ps = cpu_device()(new_r_learner.ps)
    for (r, c) in zip(Lux.Functors.fleaves(r_ps), Lux.Functors.fleaves(cpu_learner.ps))
        @test isapprox(r, c; rtol = 1.0e-4, atol = 1.0e-6)
    end
end
