using Test
using Drill
using DrillInterface
using Random
using Lux
using Lux: cpu_device
using Enzyme
include("setup.jl")
using .TestSetup

@testset "Device transfer with cpu_device (PPO)" begin
    continuous_env = BroadcastedParallelEnv([CustomEnv(8) for _ in 1:2])
    continuous_obs_space = DrillInterface.observation_space(continuous_env)
    continuous_action_space = DrillInterface.action_space(continuous_env)

    layer = ActorCriticModel(continuous_obs_space, continuous_action_space; hidden_dims = [16, 16])
    alg = PPO(; n_steps = 8, batch_size = 8, epochs = 2)
    cache = init(RLProblem(continuous_env, layer), alg; max_steps = 32, verbosity = 0, rng = Random.Xoshiro(42))

    @test Drill.get_device(Drill.parameters(cache)) isa typeof(cpu_device())
    @test cache.device isa typeof(cpu_device())
    cache_on_cpu = cache |> cpu_device()
    @test cache_on_cpu isa Drill.RLCache
    @test cache_on_cpu.device isa typeof(cpu_device())

    initial_params = deepcopy(Drill.parameters(cache_on_cpu))
    cache_on_cpu.ad_type = AutoEnzyme()
    solve!(cache_on_cpu)
    @test Drill.parameters(cache_on_cpu) != initial_params
end

@testset "Device transfer with cpu_device (SAC)" begin
    continuous_env = BroadcastedParallelEnv([CustomEnv(8) for _ in 1:2])
    continuous_obs_space = DrillInterface.observation_space(continuous_env)
    continuous_action_space = DrillInterface.action_space(continuous_env)

    layer = ContinuousActorCriticModel(continuous_obs_space, continuous_action_space; hidden_dims = [16, 16], critic_type = QCritic())
    alg = SAC(; start_steps = 4, batch_size = 4)
    cache = init(RLProblem(continuous_env, layer), alg; max_steps = 32, verbosity = 0, rng = Random.Xoshiro(42))

    @test Drill.get_device(Drill.parameters(cache)) isa typeof(cpu_device())
    cache_on_cpu = cache |> cpu_device()
    @test cache_on_cpu isa Drill.RLCache

    initial_params = deepcopy(Drill.parameters(cache_on_cpu))
    cache_on_cpu.ad_type = AutoEnzyme()
    solve!(cache_on_cpu)
    @test Drill.parameters(cache_on_cpu) != initial_params
end
