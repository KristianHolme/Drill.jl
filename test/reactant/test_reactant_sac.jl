using Test
using Drill
using DrillInterface
using Random
using Lux
using Lux: cpu_device
using Enzyme
using Reactant
include("../setup.jl")
using .TestSetup

@testset "SAC training with Reactant device" begin
    continuous_env = BroadcastedParallelEnv([CustomEnv(8) for _ in 1:2])
    continuous_obs_space = DrillInterface.observation_space(continuous_env)
    continuous_action_space = DrillInterface.action_space(continuous_env)

    Reactant.set_default_backend("cpu")
    device = Lux.reactant_device()
    layer = ContinuousActorCriticModel(continuous_obs_space, continuous_action_space; hidden_dims = [16, 16], critic_type = QCritic())
    alg = SAC(; start_steps = 4, batch_size = 4, target_update_interval = 2)
    cache = init(RLProblem(continuous_env, layer), alg; max_steps = 32, verbosity = 0, rng = Random.Xoshiro(42), device)
    cache.ad_type = AutoEnzyme()

    initial_params = deepcopy(cpu_device()(Drill.parameters(cache)))
    initial_target = deepcopy(cpu_device()(cache.learner.target_ps))
    solve!(cache)
    @test cache.learner isa Drill.SACLearner
    @test Drill.get_device(Drill.parameters(cache)) isa Lux.ReactantDevice
    @test cache.gradient_updates > 0
    @test cpu_device()(Drill.parameters(cache)) != initial_params
    @test cpu_device()(cache.learner.target_ps) != initial_target
    @test all(isfinite, cache.stats[:critic_losses])
    @test Drill.reactant_cache_entry_count(cache) > 0
end

@testset "SAC fixed entropy coefficient schedule with Reactant device" begin
    env = BroadcastedParallelEnv([CustomEnv(8) for _ in 1:2])
    Reactant.set_default_backend("cpu")
    device = Lux.reactant_device()
    layer = ContinuousActorCriticModel(observation_space(env), action_space(env); hidden_dims = [16, 16], critic_type = QCritic())
    s = LinearSchedule(0.2f0, 0.05f0)
    alg = SAC(; start_steps = 4, batch_size = 4, ent_coef = FixedEntropyCoefficient(s))
    cache = init(RLProblem(env, layer), alg; max_steps = 32, verbosity = 0, rng = Random.Xoshiro(42), device)
    cache.ad_type = AutoEnzyme()
    solve!(cache)
    coefs = cache.stats[:entropy_coefficients]
    @test issorted(coefs; rev = true)
    @test last(coefs) ≈ 0.05f0
    @test Drill.entropy_coefficient(cache.learner) ≈ 0.05f0
end

@testset "SAC constructor builds learner on Reactant device without warning" begin
    continuous_env = BroadcastedParallelEnv([CustomEnv(8) for _ in 1:2])
    continuous_obs_space = DrillInterface.observation_space(continuous_env)
    continuous_action_space = DrillInterface.action_space(continuous_env)

    Reactant.set_default_backend("cpu")
    device = Lux.reactant_device()
    layer = ContinuousActorCriticModel(continuous_obs_space, continuous_action_space; hidden_dims = [16, 16], critic_type = QCritic())
    alg = SAC(; start_steps = 4, batch_size = 4)

    cache = @test_logs min_level = Base.CoreLogging.Warn begin
        init(RLProblem(continuous_env, layer), alg; max_steps = 32, verbosity = 0, rng = Random.Xoshiro(42), device)
    end

    @test cache isa Drill.RLCache
    @test cache.learner isa Drill.SACLearner
    @test Drill.get_device(Drill.parameters(cache)) !== nothing
    @test Drill.get_device(cache.learner.target_ps) isa Lux.ReactantDevice
    @test isnothing(cache.inference_cache)
end

@testset "Reactant SAC inference populates runtime cache" begin
    continuous_env = BroadcastedParallelEnv([CustomEnv(8) for _ in 1:2])
    continuous_obs_space = DrillInterface.observation_space(continuous_env)
    continuous_action_space = DrillInterface.action_space(continuous_env)

    Reactant.set_default_backend("cpu")
    device = Lux.reactant_device()
    layer = ContinuousActorCriticModel(
        continuous_obs_space,
        continuous_action_space;
        hidden_dims = [16, 16],
        critic_type = QCritic(),
    )
    alg = SAC(; start_steps = 4, batch_size = 4)
    cache = init(RLProblem(continuous_env, layer), alg; max_steps = 32, verbosity = 0, rng = Random.Xoshiro(42), device)
    observations = observe(continuous_env)

    @test Drill.reactant_cache_entry_count(cache) == 0

    actions = predict_actions(cache, observations; deterministic = true, rng = Random.Xoshiro(17))
    cache_size = Drill.reactant_cache_entry_count(cache)

    @test length(actions) == size(observations, 2)
    @test cache_size > 0
end
