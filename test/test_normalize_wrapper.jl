using Test
using Drill
using DrillInterface
using Statistics
using Random
include("setup.jl")
using .TestSetup

@testset "RunningMeanStd basic functionality" begin
    using Drill: RunningMeanStd, update!, update_from_moments!

    rms = RunningMeanStd{Float32}((3,))
    @test rms isa RunningMeanStd{Float32, 1}
    @test rms.mean isa Vector{Float32}
    @test RunningMeanStd(Float64, (2, 2)) isa RunningMeanStd{Float64, 2}
    @test RunningMeanStd((2,)) isa RunningMeanStd{Float32, 1}
    @test size(rms.mean) == (3,)
    @test size(rms.var) == (3,)
    @test rms.count == 0
    @test all(rms.mean .== 0.0f0)
    @test all(rms.var .== 1.0f0)

    batch = Float32[1.0 2.0 3.0; 4.0 5.0 6.0; 7.0 8.0 9.0]
    update!(rms, batch)

    @test rms.count == 3
    expected_mean = mean(batch, dims = 2)[:, 1]
    expected_var = var(batch, dims = 2, corrected = false)[:, 1]
    @test all(abs.(rms.mean .- expected_mean) .< 1.0e-6)
    @test all(abs.(rms.var .- expected_var) .< 1.0e-6)

    batch2 = Float32[0.0 1.0 2.0; 3.0 4.0 5.0; 6.0 7.0 8.0]
    old_count = rms.count
    update!(rms, batch2)

    @test rms.count == old_count + 3
    combined_batch = hcat(batch, batch2)
    combined_mean = mean(combined_batch, dims = 2)[:, 1]
    combined_var = var(combined_batch, dims = 2, corrected = false)[:, 1]
    @test all(abs.(rms.mean .- combined_mean) .< 1.0e-5)
    @test all(abs.(rms.var .- combined_var) .< 1.0e-5)
end

@testset "RunningMeanStd edge cases" begin
    using Drill: RunningMeanStd, update!

    rms = RunningMeanStd{Float32}((2,))
    constant_batch = Float32[5.0 5.0 5.0; 3.0 3.0 3.0]
    update!(rms, constant_batch)

    @test rms.count == 3
    @test rms.mean ≈ [5.0f0, 3.0f0]
    @test all(rms.var .< 1.0e-6)

    rms_single = RunningMeanStd{Float32}((1,))
    single_batch = reshape(Float32[42.0], 1, 1)
    update!(rms_single, single_batch)

    @test rms_single.count == 1
    @test rms_single.mean[1] ≈ 42.0f0
    @test rms_single.var[1] ≈ 0.0f0

    rms_scalar = RunningMeanStd{Float32}(())
    @test rms_scalar isa RunningMeanStd{Float32, 0}
    scalar_batch = reshape(Float32[1.0, 2.0, 3.0], 1, 3)
    update!(rms_scalar, scalar_batch)

    @test rms_scalar.count == 3
    @test rms_scalar.mean[1] ≈ 2.0f0
    @test rms_scalar.var[1] ≈ var([1.0, 2.0, 3.0], corrected = false)
end

@testset "NormalizeWrapperEnv dummy environment" begin
    struct DummyEnv <: AbstractEnv end
    DrillInterface.observation_space(::DummyEnv) = Box(Float32[50.0, 50.0, 50.0], Float32[60.0, 60.0, 60.0])
    DrillInterface.action_space(::DummyEnv) = Box(Float32[7.0], Float32[9.0])
    DrillInterface.observe(::DummyEnv) = rand(observation_space(DummyEnv()))
    DrillInterface.terminated(::DummyEnv) = false
    DrillInterface.truncated(::DummyEnv) = false
    DrillInterface.act!(::DummyEnv, action) = randn() * 20.0f0 + 1000.0f0
    DrillInterface.get_info(::DummyEnv) = Dict()
    DrillInterface.reset!(::DummyEnv; seed = nothing) = nothing

    base_env = MultiThreadedParallelEnv([DummyEnv() for _ in 1:4])

    norm_env = NormalizeWrapperEnv(base_env)

    @test norm_env isa NormalizeWrapperEnv
    @test isequal(observation_space(norm_env), observation_space(base_env))
    @test isequal(action_space(norm_env), action_space(base_env))
    @test number_of_envs(norm_env) == 4
    @test norm_env.training == true
    @test norm_env.norm_obs == true
    @test norm_env.norm_reward == true

    @test isconcretetype(typeof(norm_env))
    @test norm_env.obs_rms isa RunningMeanStd{Float32, 1}
    @test norm_env.ret_rms isa RunningMeanStd{Float32, 0}
    @test norm_env.old_obs isa Matrix{Float32}
    @test set_training(norm_env, false) isa typeof(norm_env)
end

@testset "RunningMeanStd update matches full-batch moments" begin
    using Drill: RunningMeanStd, update!

    rng = Random.Xoshiro(3)
    data = randn(rng, Float32, 3, 40) .* Float32[1, 5, 10] .+ Float32[0, 2, -3]
    rms = RunningMeanStd{Float32}((3,))
    update!(rms, data[:, 1:15])
    update!(rms, data[:, 16:40])
    @test rms.count == 40
    @test rms.mean ≈ vec(mean(data, dims = 2)) rtol = 1.0f-4
    @test rms.var ≈ vec(var(data, dims = 2, corrected = false)) rtol = 1.0f-4
end

@testset "normalize_obs! normalizes and clips in place" begin
    using Drill: RunningMeanStd, normalize_obs!

    rms = RunningMeanStd{Float32}((2,))
    rms.mean .= Float32[1, -1]
    rms.var .= Float32[4, 0.01]
    obs = Float32[3 1; -1 100]
    normalize_obs!(obs, rms, 0.0f0, 5.0f0)
    @test obs ≈ Float32[1 0; 0 5]
end

@testset "NormalizeWrapperEnv configuration options" begin
    struct DummyEnv2 <: AbstractEnv end
    DrillInterface.observation_space(::DummyEnv2) = Box(Float32[0.0, 0.0], Float32[1.0, 1.0])
    DrillInterface.action_space(::DummyEnv2) = Box(Float32[-1.0], Float32[1.0])
    DrillInterface.observe(::DummyEnv2) = rand(observation_space(DummyEnv2()))
    DrillInterface.terminated(::DummyEnv2) = false
    DrillInterface.truncated(::DummyEnv2) = false
    DrillInterface.act!(::DummyEnv2, action) = 5.0f0
    DrillInterface.get_info(::DummyEnv2) = Dict()
    DrillInterface.reset!(::DummyEnv2; seed = nothing) = nothing

    base_env = MultiThreadedParallelEnv([DummyEnv2() for _ in 1:2])

    norm_env = NormalizeWrapperEnv(
        base_env;
        training = false,
        norm_obs = false,
        norm_reward = true,
        clip_obs = 5.0f0,
        clip_reward = 3.0f0,
        gamma = 0.95f0,
        epsilon = 1.0f-4
    )

    @test norm_env.training == false
    @test norm_env.norm_obs == false
    @test norm_env.norm_reward == true
    @test norm_env.clip_obs == 5.0f0
    @test norm_env.clip_reward == 3.0f0
    @test norm_env.gamma == 0.95f0
    @test norm_env.epsilon == 1.0f-4

    @test is_training(norm_env) == false
    norm_env = set_training(norm_env, true)
    @test is_training(norm_env) == true
end

@testset "NormalizeWrapperEnv observation normalization" begin
    mutable struct DetEnv <: AbstractEnv
        obs_values::Vector{Vector{Float32}}
        step_count::Int
    end
    DetEnv() = DetEnv([Float32[50, 55, 60], Float32[51, 56, 61], Float32[52, 57, 62]], 0)

    DrillInterface.observation_space(::DetEnv) = Box(Float32[40.0, 40.0, 40.0], Float32[70.0, 70.0, 70.0])
    DrillInterface.action_space(::DetEnv) = Box(Float32[-1.0], Float32[1.0])
    DrillInterface.observe(env::DetEnv) = env.obs_values[min(env.step_count + 1, length(env.obs_values))]
    DrillInterface.terminated(::DetEnv) = false
    DrillInterface.truncated(::DetEnv) = false
    function DrillInterface.act!(env::DetEnv, action)
        env.step_count += 1
        return 0.0f0
    end
    DrillInterface.get_info(::DetEnv) = Dict()
    function DrillInterface.reset!(env::DetEnv; seed = nothing)
        env.step_count = 0
        nothing
    end

    envs = [DetEnv() for _ in 1:2]
    envs[2].obs_values = [v .+ 10.0f0 for v in envs[2].obs_values]

    base_env = MultiThreadedParallelEnv(envs)
    norm_env = NormalizeWrapperEnv(base_env; training = true, norm_obs = true, norm_reward = false)

    obs = reset!(norm_env)
    @test size(obs) == (3, 2)

    local step_obs
    for i in 1:6
        actions = [rand(action_space(norm_env)) for _ in 1:2]
        step_obs, rewards, _ = step!(norm_env, actions)
        @test size(step_obs) == (3, 2)
        @test rewards == zeros(Float32, 2)
    end

    current_obs = observe(norm_env)[:, 1]
    current_original = get_original_obs(norm_env)[:, 1]

    @test current_obs != current_original
    @test current_obs == step_obs[:, 1]
    @test current_original == envs[1].obs_values[end]

    unnorm_obs = copy(current_obs)
    unnormalize_obs!(unnorm_obs, norm_env)
    @test all(abs.(unnorm_obs .- current_original) .< 1.0e-5)

    # observe returns normalized obs without touching the running statistics
    count_before = norm_env.obs_rms.count
    mean_before = copy(norm_env.obs_rms.mean)
    observe(norm_env)
    observe(norm_env)
    @test norm_env.obs_rms.count == count_before
    @test norm_env.obs_rms.mean == mean_before
end

@testset "NormalizeWrapperEnv reward normalization" begin
    mutable struct HighVarRewardEnv <: AbstractEnv
        reward_values::Vector{Float32}
        step_count::Int
    end
    HighVarRewardEnv() = HighVarRewardEnv(Float32[1000, 2000, 500, 1500], 0)

    DrillInterface.observation_space(::HighVarRewardEnv) = Box(Float32[0.0], Float32[1.0])
    DrillInterface.action_space(::HighVarRewardEnv) = Box(Float32[-1.0], Float32[1.0])
    DrillInterface.observe(::HighVarRewardEnv) = Float32[0.5]
    DrillInterface.terminated(::HighVarRewardEnv) = false
    DrillInterface.truncated(::HighVarRewardEnv) = false
    function DrillInterface.act!(env::HighVarRewardEnv, action)
        env.step_count = (env.step_count % length(env.reward_values)) + 1
        return env.reward_values[env.step_count]
    end
    DrillInterface.get_info(::HighVarRewardEnv) = Dict()
    DrillInterface.reset!(env::HighVarRewardEnv; seed = nothing) = (env.step_count = 0; nothing)

    base_env = MultiThreadedParallelEnv([HighVarRewardEnv() for _ in 1:2])
    norm_env = NormalizeWrapperEnv(base_env; training = true, norm_obs = false, norm_reward = true)

    reset!(norm_env)
    all_rewards = Float32[]
    original_rewards = Float32[]

    for i in 1:8
        actions = [rand(Float32) for _ in 1:2]
        _, rewards, _ = step!(norm_env, actions)
        push!(all_rewards, rewards...)
        push!(original_rewards, get_original_rewards(norm_env)...)
    end

    norm_reward_std = std(all_rewards)
    orig_reward_std = std(original_rewards)

    @test norm_reward_std < orig_reward_std

    actions = [rand(Float32) for _ in 1:2]
    _, last_rewards, _ = step!(norm_env, actions)
    last_original = get_original_rewards(norm_env)
    unnorm_rewards = copy(last_rewards)
    unnormalize_rewards!(unnorm_rewards, norm_env)

    @test all(abs.(unnorm_rewards .- last_original) .< 1.0e-4)
end

@testset "NormalizeWrapperEnv clipping behavior" begin
    struct ExtremeObsEnv <: AbstractEnv end
    DrillInterface.observation_space(::ExtremeObsEnv) = Box(Float32[-1000.0, -1000.0], Float32[1000.0, 1000.0])
    DrillInterface.action_space(::ExtremeObsEnv) = Box(Float32[-1.0], Float32[1.0])
    DrillInterface.observe(::ExtremeObsEnv) = Float32[1000.0, -1000.0]
    DrillInterface.terminated(::ExtremeObsEnv) = false
    DrillInterface.truncated(::ExtremeObsEnv) = false
    DrillInterface.act!(::ExtremeObsEnv, action) = 0.0f0
    DrillInterface.get_info(::ExtremeObsEnv) = Dict()
    DrillInterface.reset!(::ExtremeObsEnv; seed = nothing) = nothing

    base_env = MultiThreadedParallelEnv([ExtremeObsEnv() for _ in 1:1])

    norm_env = NormalizeWrapperEnv(base_env; clip_obs = 2.0f0, training = true)

    reset!(norm_env)
    for i in 1:5
        actions = [rand(Float32)]
        step!(norm_env, actions)
    end

    obs = observe(norm_env)[:, 1]

    @test all(abs.(obs) .<= norm_env.clip_obs + 1.0e-6)
end

@testset "NormalizeWrapperEnv training vs evaluation mode" begin
    mutable struct SimpleEnv <: AbstractEnv
        value::Float32
    end
    SimpleEnv() = SimpleEnv(1.0f0)

    DrillInterface.observation_space(::SimpleEnv) = Box(Float32[0.0], Float32[10.0])
    DrillInterface.action_space(::SimpleEnv) = Box(Float32[-1.0], Float32[1.0])
    DrillInterface.observe(env::SimpleEnv) = Float32[env.value]
    DrillInterface.terminated(::SimpleEnv) = false
    DrillInterface.truncated(::SimpleEnv) = false
    function DrillInterface.act!(env::SimpleEnv, action)
        env.value += 1.0f0
        return env.value
    end
    DrillInterface.get_info(::SimpleEnv) = Dict()
    DrillInterface.reset!(env::SimpleEnv; seed = nothing) = (env.value = 1.0f0; nothing)

    base_env = MultiThreadedParallelEnv([SimpleEnv() for _ in 1:2])
    norm_env = NormalizeWrapperEnv(base_env; training = true)

    @test norm_env.obs_rms.count == 0
    reset!(norm_env)
    initial_count = norm_env.obs_rms.count
    @test initial_count == 2

    actions = [rand(Float32) for _ in 1:2]
    step!(norm_env, actions)
    training_count = norm_env.obs_rms.count
    @test training_count == initial_count + 2
    ret_count = norm_env.ret_rms.count
    @test ret_count > 0

    observe(norm_env)
    @test norm_env.obs_rms.count == training_count

    norm_env = set_training(norm_env, false)
    actions = [rand(Float32) for _ in 1:2]
    step!(norm_env, actions)
    reset!(norm_env)
    obs = observe(norm_env)
    eval_count = norm_env.obs_rms.count

    @test eval_count == training_count
    @test norm_env.ret_rms.count == ret_count
end

@testset "NormalizeWrapperEnv terminal observation handling" begin
    mutable struct TerminalEnv <: AbstractEnv
        steps::Int
        max_steps::Int
    end
    TerminalEnv(max_steps = 3) = TerminalEnv(0, max_steps)

    DrillInterface.observation_space(::TerminalEnv) = Box(Float32[0.0], Float32[10.0])
    DrillInterface.action_space(::TerminalEnv) = Box(Float32[-1.0], Float32[1.0])
    DrillInterface.observe(env::TerminalEnv) = Float32[env.steps]
    DrillInterface.terminated(env::TerminalEnv) = env.steps >= env.max_steps
    DrillInterface.truncated(::TerminalEnv) = false
    function DrillInterface.act!(env::TerminalEnv, action)
        env.steps += 1
        return Float32(env.steps)
    end
    DrillInterface.get_info(::TerminalEnv) = Dict{String, Any}()
    function DrillInterface.reset!(env::TerminalEnv; seed = nothing)
        env.steps = 0
        nothing
    end

    base_env = BroadcastedParallelEnv([TerminalEnv(2) for _ in 1:2])
    norm_env = NormalizeWrapperEnv(base_env; training = true)

    reset!(norm_env)

    actions = [[rand(Float32)] for _ in 1:2]
    obs, rewards, terms, truncs, final_obs, infos = step!(norm_env, actions)
    @test !any(terms)
    @test !any(truncs)

    actions = [[rand(Float32)] for _ in 1:2]
    obs, rewards, terms, truncs, final_obs, infos = step!(norm_env, actions)
    @test all(terms)
    @test infos isa Vector
    @test all(info -> !haskey(info, "terminal_observation"), infos)

    @test size(final_obs) == (1, 2)
    @test eltype(final_obs) == Float32
    @test all(abs.(final_obs) .<= norm_env.clip_obs)
    # final_obs holds the normalized last observation of the finished episode
    unnorm_final = copy(final_obs)
    unnormalize_obs!(unnorm_final, norm_env)
    @test unnorm_final ≈ Float32[2.0 2.0] atol = 1.0e-4
    # obs holds the normalized first observation of the next episode
    @test get_original_obs(norm_env) == Float32[0.0 0.0]
    unnorm_obs = copy(obs)
    unnormalize_obs!(unnorm_obs, norm_env)
    @test unnorm_obs ≈ Float32[0.0 0.0] atol = 1.0e-4
    @test final_obs != obs
end

@testset "NormalizeWrapperEnv interface compliance" begin
    struct SimpleTestEnv <: AbstractEnv
        rng::Random.AbstractRNG
    end
    DrillInterface.observation_space(::SimpleTestEnv) = Box(Float32[0.0, 0.0], Float32[1.0, 1.0])
    DrillInterface.action_space(::SimpleTestEnv) = Box(Float32[-1.0], Float32[1.0])
    DrillInterface.observe(env::SimpleTestEnv) = rand(env.rng, Float32, 2)
    DrillInterface.terminated(::SimpleTestEnv) = false
    DrillInterface.truncated(::SimpleTestEnv) = false
    DrillInterface.act!(env::SimpleTestEnv, action) = rand(env.rng, Float32)
    DrillInterface.get_info(::SimpleTestEnv) = Dict()
    function DrillInterface.reset!(env::SimpleTestEnv; seed = nothing)
        isnothing(seed) || Random.seed!(env.rng, seed)
        return nothing
    end

    base_env = MultiThreadedParallelEnv([SimpleTestEnv(Random.MersenneTwister(i)) for i in 1:3])
    norm_env = NormalizeWrapperEnv(base_env)

    @test hasmethod(observation_space, (typeof(norm_env),))
    @test hasmethod(action_space, (typeof(norm_env),))
    @test hasmethod(number_of_envs, (typeof(norm_env),))
    @test hasmethod(reset!, (typeof(norm_env),))
    @test hasmethod(observe, (typeof(norm_env),))
    @test hasmethod(step!, (typeof(norm_env), Vector))
    # Parallel envs have no single-env stepping API
    @test !hasmethod(act!, (typeof(norm_env), Vector))
    @test !hasmethod(terminated, (typeof(norm_env),))
    @test !hasmethod(truncated, (typeof(norm_env),))
    @test !(norm_env isa AbstractEnv)

    obs_space = observation_space(norm_env)
    act_space = action_space(norm_env)
    n_envs = number_of_envs(norm_env)

    @test obs_space isa Box{Float32}
    @test act_space isa Box{Float32}
    @test n_envs == 3

    initial_obs = reset!(norm_env)
    @test size(initial_obs) == (2, 3)

    current_obs = observe(norm_env)
    @test size(current_obs) == (2, 3)

    actions = rand(action_space(norm_env), 3)
    obs, rewards, terms, truncs, final_obs, infos = step!(norm_env, actions)

    @test size(obs) == (2, 3)
    @test size(final_obs) == (2, 3)

    @test length(rewards) == 3
    @test all(r -> r isa Float32, rewards)

    @test length(terms) == 3
    @test length(truncs) == 3
    @test length(infos) == 3
    @test all(t -> t isa Bool, terms)
    @test all(t -> t isa Bool, truncs)
    @test all(i -> i isa Dict, infos)

    norm_env = set_training(norm_env, false)
    obs1 = reset!(norm_env; seed = 42)
    obs2 = reset!(norm_env; seed = 42)
    @test obs1 ≈ obs2
end

@testset "NormalizeWrapperEnv does not mutate env-owned arrays" begin
    inner = BufferObsEnv()
    state_before = copy(inner.state)
    env = NormalizeWrapperEnv(BroadcastedParallelEnv([inner]))
    DrillInterface.observe(env)
    DrillInterface.observe(env)
    @test inner.state == state_before
    reset!(env)
    step!(env, [Float32[0.5, 0.5]])
    @test inner.state == state_before
end

mutable struct ConstRewardEnv{T <: AbstractFloat} <: AbstractEnv
    reward::T
    steps::Int
end
ConstRewardEnv(reward::T) where {T <: AbstractFloat} = ConstRewardEnv{T}(reward, 0)
DrillInterface.observation_space(::ConstRewardEnv{T}) where {T} = Box(-one(T), one(T), (2,))
DrillInterface.action_space(::ConstRewardEnv{T}) where {T} = Box(-one(T), one(T), (1,))
DrillInterface.observe(env::ConstRewardEnv{T}) where {T} = T[env.steps / 10, 0]
DrillInterface.terminated(env::ConstRewardEnv) = env.steps >= 5
DrillInterface.truncated(::ConstRewardEnv) = false
DrillInterface.get_info(::ConstRewardEnv) = Dict{String, Any}()
function DrillInterface.act!(env::ConstRewardEnv, action)
    env.steps += 1
    return env.reward
end
function DrillInterface.reset!(env::ConstRewardEnv; seed = nothing)
    env.steps = 0
    return nothing
end

@testset "NormalizeWrapperEnv with one env keeps first-step reward scale" begin
    env = NormalizeWrapperEnv(BroadcastedParallelEnv([ConstRewardEnv(2.0f0)]))
    reset!(env)
    _, rewards, _, _, _, _ = step!(env, [Float32[0.0]])
    @test env.ret_rms.count == 1
    @test rewards[1] ≈ 2.0f0
    r = copy(rewards)
    unnormalize_rewards!(r, env)
    @test r[1] ≈ 2.0f0

    # Once the return statistics have spread, the usual scale applies
    _, rewards, _, _, _, _ = step!(env, [Float32[0.0]])
    @test rewards[1] ≈ clamp(2.0f0 / sqrt(env.ret_rms.var[1] + env.epsilon), -10.0f0, 10.0f0)
end

@testset "set_training reaches NormalizeWrapperEnv under MonitorWrapperEnv" begin
    env = MonitorWrapperEnv(NormalizeWrapperEnv(BroadcastedParallelEnv([ConstRewardEnv(1.0f0)])))
    @test is_training(env)
    eval_env = set_training(env, false)
    @test eval_env isa MonitorWrapperEnv
    @test !is_training(eval_env)
    @test !eval_env.env.training
    @test is_training(env)
    @test is_training(set_training(eval_env, true))

    plain = MonitorWrapperEnv(BroadcastedParallelEnv([ConstRewardEnv(1.0f0)]))
    @test set_training(plain, false) === plain
end

@testset "update_from_moments! stays accurate at high counts" begin
    using Drill: RunningMeanStd, update_from_moments!
    rms = RunningMeanStd{Float32}((1,))
    rms.mean .= 5.0f0
    rms.var .= 2.0f0
    rms.count = 2^25 + 1
    update_from_moments!(rms, fill(5.0f0, 1, 1), fill(2.0f0, 1, 1), 3)
    @test rms.count == 2^25 + 4
    @test rms.mean[1] ≈ 5.0f0
    @test rms.var[1] ≈ 2.0f0
    @test isfinite(rms.var[1])

    update_from_moments!(rms, fill(6.0f0, 1, 1), fill(0.0f0, 1, 1), 2^25 + 4)
    @test rms.mean[1] ≈ 5.5f0
    @test rms.var[1] ≈ 1.25f0
end

@testset "NormalizeWrapperEnv element type follows the env" begin
    env64 = NormalizeWrapperEnv(BroadcastedParallelEnv([ConstRewardEnv(1.0)]))
    @test env64 isa NormalizeWrapperEnv{<:Any, Float64}
    reset!(env64)
    _, rewards, _, _, _, _ = step!(env64, [[0.0]])
    @test eltype(rewards) == Float64
    env32 = NormalizeWrapperEnv(BroadcastedParallelEnv([ConstRewardEnv(1.0f0)]))
    @test env32 isa NormalizeWrapperEnv{<:Any, Float32}
end
