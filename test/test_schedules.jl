using Test
using Drill
using DrillInterface
using Random
using UnicodePlots: UnicodePlots
using Lux: AutoZygote
using Zygote
include("setup.jl")
using .TestSetup

const learning_rate = Drill.Algorithms.learning_rate

# A training logger that keeps every metrics dict it is given
struct MetricsLogger <: Drill.AbstractTrainingLogger
    metrics::Vector{Dict{String, Any}}
end
MetricsLogger() = MetricsLogger(Dict{String, Any}[])
Drill.set_step!(::MetricsLogger, ::Integer) = nothing
Drill.increment_step!(::MetricsLogger, ::Integer) = nothing
Drill.log_scalar!(::MetricsLogger, ::AbstractString, ::Real) = nothing
Drill.log_metrics!(lg::MetricsLogger, kv::AbstractDict{<:AbstractString, <:Any}) = (push!(lg.metrics, Dict{String, Any}(kv)); nothing)
Drill.log_hparams!(::MetricsLogger, ::AbstractDict{<:AbstractString, <:Any}, ::AbstractVector{<:AbstractString}) = nothing
Drill.flush!(::MetricsLogger) = nothing
Drill.close!(::MetricsLogger) = nothing

# The learning rates stored in the optimizer leaves of a learner
etas!(out, leaf::Drill.Algorithms.Optimisers.Leaf) = push!(out, Float32(leaf.rule.eta))
etas!(out, x::Union{Tuple, NamedTuple}) = (foreach(y -> etas!(out, y), x); out)
etas!(out, _) = out
function learner_etas(learner)
    trees = learner isa PPOLearner ? (learner.opt_state,) :
        (learner.actor_opt, learner.critic_opt, learner.ent_opt)
    return unique(etas!(Float32[], trees))
end

@testset "schedule values" begin
    s = LinearSchedule(1.0f-3, 0.0f0)
    @test s isa LinearSchedule{Float32}
    @test LinearSchedule(1, 0) isa LinearSchedule{Float64}
    @test s(0) == 1.0f-3
    @test s(0.5) ≈ 5.0f-4
    @test s(1) == 0

    c = CosineSchedule(1.0, 0.1)
    @test c(0) ≈ 1.0
    @test c(0.5) ≈ 0.55
    @test c(1) ≈ 0.1

    e = ExponentialSchedule(1.0e-2, 1.0e-4)
    @test e(0) ≈ 1.0e-2
    @test e(0.5) ≈ 1.0e-3
    @test e(1) ≈ 1.0e-4
    @test_throws ArgumentError ExponentialSchedule(1.0e-3, 0)

    @test Drill.Algorithms.schedule_value(0.1, 0.7) == 0.1
    @test Drill.Algorithms.schedule_value(p -> 2p, 0.25) == 0.5
    @test sprint(show, s) == "LinearSchedule(0.001, 0.0)"

    a = AdaptiveSchedule((p, stats) -> stats[:x][end] * p, 3)
    @test a isa AdaptiveSchedule{<:Function, Float64}
    @test a(0.5) == 3.0
    stats = Dict{Symbol, Any}(:x => [1, 4])
    @test a(0.5, stats) == 2
    @test Drill.Algorithms.schedule_value(a, 0.5) == 3.0
    @test Drill.Algorithms.schedule_value(a, 0.5, stats) == 2
    @test Drill.Algorithms.schedule_value(s, 0.5, stats) ≈ 5.0f-4
    @test Drill.Algorithms.schedule_value(p -> 2p, 0.25, stats) == 0.5
    @test latest_stat(stats, :x) == 4
    @test latest_stat(stats, :y, 0) == 0
    @test startswith(sprint(show, MIME("text/plain"), a), "AdaptiveSchedule(")
    @test_throws ArgumentError UnicodePlots.lineplot(a)
end

@testset "algorithms accept schedules" begin
    ppo = PPO(; learning_rate = LinearSchedule(1.0e-3, 0))
    @test ppo isa PPO{Float32}
    @test learning_rate(ppo, 0.5) === 5.0f-4
    @test Drill.make_optimizer(ppo).eta === 1.0f-3
    @test learning_rate(PPO(; learning_rate = p -> 1 - p), 0.25) === 0.75f0

    ppo = PPO(; ent_coef = LinearSchedule(0.02, 0))
    @test ppo isa PPO{Float32}
    @test Drill.entropy_coefficient(ppo, 0.5) === 0.01f0
    @test Drill.entropy_coefficient(PPO(; ent_coef = p -> 1 - p), 0.25) === 0.75f0
    @test Drill.entropy_coefficient(PPO(; ent_coef = 0.01), 0.5) === 0.01

    ppo = PPO(; clip_range = LinearSchedule(0.2, 0), ent_coef = 0.01f0)
    @test ppo isa PPO{Float32}
    @test loss_parameters(ppo, 0.5) === (; ent_coef = 0.01f0, clip_range = 0.1f0)
    ppo = PPO(; clip_range_vf = CosineSchedule(0.2f0, 0))
    @test clip_range_vf(ppo) isa CosineSchedule
    @test loss_parameters(ppo, 1) === (; ent_coef = 0.0f0, clip_range = 0.2f0, clip_range_vf = 0.0f0)
    @test loss_parameters(PPO(; clip_range_vf = 0.3), 0.5).clip_range_vf === 0.3

    sac = SAC(; learning_rate = CosineSchedule(1.0f-3, 0))
    @test learning_rate(sac, 1) === 0.0f0
    @test Drill.make_optimizer(sac).eta === 1.0f-3
end

@testset "training_progress" begin
    env = BroadcastedParallelEnv([TrackingTargetEnv(8, Random.Xoshiro(i)) for i in 1:2])
    model = ActorCriticModel(observation_space(env), action_space(env); hidden_dims = [8])
    alg = PPO(; n_steps = 8, batch_size = 16, epochs = 1)
    cache = init(
        RLProblem(env, model), alg;
        max_steps = 64, verbosity = 0, rng = Random.Xoshiro(1), ad_type = ConstantAD(),
    )
    @test training_progress(cache) == 0
    step!(cache)
    @test training_progress(cache) == 0.25
    solve!(cache)
    @test training_progress(cache) == 1
end

@testset "PPO follows the learning rate schedule" begin
    env = BroadcastedParallelEnv([TrackingTargetEnv(8, Random.Xoshiro(i)) for i in 1:2])
    model = ActorCriticModel(observation_space(env), action_space(env); hidden_dims = [8])
    alg = PPO(; n_steps = 8, batch_size = 16, epochs = 1, learning_rate = LinearSchedule(1.0f-3, 0))
    cache = init(
        RLProblem(env, model), alg;
        max_steps = 64, verbosity = 0, rng = Random.Xoshiro(1), ad_type = ConstantAD(),
    )
    @test learner_etas(cache.learner) == [1.0f-3]
    solve!(cache)
    # The rate is set after each rollout, at progress 1/4, 2/4, 3/4 and 1
    @test cache.stats[:learning_rates] ≈ Float32[7.5f-4, 5.0f-4, 2.5f-4, 0]
    @test learner_etas(cache.learner) == [0.0f0]

    # A zero learning rate leaves the parameters unchanged: the update uses the new rate
    alg = PPO(; n_steps = 8, batch_size = 16, epochs = 1, learning_rate = p -> p > 0 ? 0.0f0 : 1.0f-3)
    cache = init(
        RLProblem(env, model), alg;
        max_steps = 64, verbosity = 0, rng = Random.Xoshiro(1), ad_type = ConstantAD(),
    )
    ps = deepcopy(Drill.parameters(cache))
    step!(cache)
    @test cache.gradient_updates > 0
    @test Drill.parameters(cache) == ps
end

@testset "PPO follows the loss parameter schedules" begin
    env = BroadcastedParallelEnv([TrackingTargetEnv(8, Random.Xoshiro(i)) for i in 1:2])
    model = ActorCriticModel(observation_space(env), action_space(env); hidden_dims = [8])
    alg = PPO(;
        n_steps = 8, batch_size = 16, epochs = 1, ent_coef = LinearSchedule(0.04f0, 0),
        clip_range = LinearSchedule(0.4f0, 0.0f0), clip_range_vf = LinearSchedule(0.8f0, 0.0f0),
    )
    logger = MetricsLogger()
    cache = init(
        RLProblem(env, model), alg;
        max_steps = 64, verbosity = 0, rng = Random.Xoshiro(1), ad_type = ConstantAD(), logger,
    )
    solve!(cache)
    # The values are set after each rollout, at progress 1/4, 2/4, 3/4 and 1
    @test cache.stats[:entropy_coefficients] ≈ Float32[0.03, 0.02, 0.01, 0]
    @test cache.stats[:clip_ranges] ≈ Float32[0.3, 0.2, 0.1, 0]
    @test cache.stats[:clip_ranges_vf] ≈ Float32[0.6, 0.4, 0.2, 0]
    @test [d["train/clip_range"] for d in logger.metrics] ≈ Float32[0.3, 0.2, 0.1, 0]
    @test all(d -> haskey(d, "train/clip_range_vf") && haskey(d, "train/entropy_coefficient"), logger.metrics)

    # Without value clipping there is no clip_range_vf
    cache = init(
        RLProblem(env, model), PPO(; n_steps = 8, batch_size = 16, epochs = 1);
        max_steps = 16, verbosity = 0, rng = Random.Xoshiro(1), ad_type = ConstantAD(),
    )
    solve!(cache)
    @test !haskey(cache.stats, :clip_ranges_vf)
    @test cache.stats[:clip_ranges] == [0.2f0]

    # The loss uses the given values
    cache = init(
        RLProblem(env, model), PPO(; n_steps = 8, batch_size = 16, epochs = 1, clip_range_vf = 0.2f0);
        max_steps = 16, verbosity = 0, rng = Random.Xoshiro(1),
    )
    Drill.collect_rollout!(cache.buffer, cache, cache.alg, env)
    Drill.prepare_rollout!(cache.buffer, cache.alg)
    b = cache.buffer
    batch = (
        b.observations, Drill.prepare_training_actions(b.actions, action_space(b)),
        b.advantages, b.returns, b.logprobs, b.values,
    )
    update(batch; params...) = last(
        ppo_update(
            cache.alg, cache.model, deepcopy(cache.learner), batch, AutoZygote(),
            (; ent_coef = 0.0f0, clip_range = 0.2f0, clip_range_vf = 0.2f0, params...),
        ),
    )
    m0 = update(batch)
    @test update(batch; ent_coef = 0.5f0).loss ≈ m0.loss + 0.5f0 * m0.entropy_loss
    # Old log-probabilities 0.1 above the new ones give a ratio of about 0.9
    shifted = (batch[1:4]..., batch[5] .+ 0.1f0, batch[6])
    @test update(shifted; clip_range = 0.2f0).clip_fraction == 0
    @test update(shifted; clip_range = 0.05f0).clip_fraction == 1
    # Old values far from the new ones: a small range keeps the values near the old ones
    shifted = (batch[1:5]..., batch[6] .+ 10.0f0)
    @test update(shifted; clip_range_vf = 0.01f0).value_loss != update(shifted; clip_range_vf = 100.0f0).value_loss
end

@testset "adaptive schedules read the training stats" begin
    env = BroadcastedParallelEnv([TrackingTargetEnv(8, Random.Xoshiro(i)) for i in 1:2])
    model = ActorCriticModel(observation_space(env), action_space(env); hidden_dims = [8])
    seen = []
    lr = AdaptiveSchedule(1.0f-3) do p, stats
        push!(seen, (p, stats))
        # A larger rate once there is a previous update to read
        return latest_stat(stats, :losses) === nothing ? 1.0f-3 : 2.0f-3
    end
    # The learning rate of this rollout is recorded before the entropy coefficient is taken
    ent = AdaptiveSchedule((p, stats) -> 0.025f0 * length(stats[:learning_rates]), 0.5f0)
    alg = PPO(; n_steps = 8, batch_size = 16, epochs = 1, learning_rate = lr, ent_coef = ent)
    @test learning_rate(alg, 0.5) === 1.0f-3
    @test Drill.entropy_coefficient(alg, 0.5) === 0.5f0
    cache = init(
        RLProblem(env, model), alg;
        max_steps = 64, verbosity = 0, rng = Random.Xoshiro(1), ad_type = ConstantAD(),
    )
    @test learner_etas(cache.learner) == [1.0f-3]
    solve!(cache)
    @test first.(seen) == [0.25, 0.5, 0.75, 1]
    @test all(s -> s === cache.stats, last.(seen))
    @test cache.stats[:learning_rates] == Float32[1.0f-3, 2.0f-3, 2.0f-3, 2.0f-3]
    @test learner_etas(cache.learner) == [2.0f-3]
    @test cache.stats[:entropy_coefficients] ≈ Float32[0.025, 0.05, 0.075, 0.1]

    # SAC reads the stats too
    env = BroadcastedParallelEnv([CustomEnv(8) for _ in 1:2])
    model = ContinuousActorCriticModel(
        observation_space(env), action_space(env); hidden_dims = [8], critic_type = QCritic(),
    )
    lr = AdaptiveSchedule((p, stats) -> length(get(stats, :learning_rates, ())) >= 2 ? 0.0f0 : 1.0f-3, 1.0f-3)
    alg = SAC(; start_steps = 4, batch_size = 4, learning_rate = lr)
    cache = init(
        RLProblem(env, model), alg;
        max_steps = 32, verbosity = 0, rng = Random.Xoshiro(1), ad_type = ConstantAD(),
    )
    solve!(cache)
    @test last(cache.stats[:learning_rates]) == 0
    @test learner_etas(cache.learner) == [0.0f0]
end

@testset "constant learning rate leaves the optimizer alone" begin
    env = BroadcastedParallelEnv([TrackingTargetEnv(8, Random.Xoshiro(i)) for i in 1:2])
    model = ActorCriticModel(observation_space(env), action_space(env); hidden_dims = [8])
    alg = PPO(; n_steps = 8, batch_size = 16, epochs = 1, learning_rate = 2.0f-3)
    cache = init(
        RLProblem(env, model), alg;
        max_steps = 32, verbosity = 0, rng = Random.Xoshiro(1), ad_type = ConstantAD(),
    )
    solve!(cache)
    @test all(==(2.0f-3), cache.stats[:learning_rates])
    @test learner_etas(cache.learner) == [2.0f-3]
end

@testset "SAC follows the learning rate schedule" begin
    env = BroadcastedParallelEnv([CustomEnv(8) for _ in 1:2])
    model = ContinuousActorCriticModel(
        observation_space(env), action_space(env); hidden_dims = [8], critic_type = QCritic(),
    )
    alg = SAC(; start_steps = 4, batch_size = 4, learning_rate = LinearSchedule(1.0f-3, 0))
    cache = init(
        RLProblem(env, model), alg;
        max_steps = 32, verbosity = 0, rng = Random.Xoshiro(1), ad_type = ConstantAD(),
    )
    solve!(cache)
    @test issorted(cache.stats[:learning_rates]; rev = true)
    @test last(cache.stats[:learning_rates]) == 0
    @test learner_etas(cache.learner) == [0.0f0]
end

@testset "SAC follows the fixed entropy coefficient schedule" begin
    @test FixedEntropyCoefficient(1) isa FixedEntropyCoefficient{Float64}
    @test FixedEntropyCoefficient(0.1f0).coef === 0.1f0
    s = LinearSchedule(0.2f0, 0.05f0)
    @test FixedEntropyCoefficient(s).coef === s

    env = BroadcastedParallelEnv([CustomEnv(8) for _ in 1:2])
    model = ContinuousActorCriticModel(
        observation_space(env), action_space(env); hidden_dims = [8], critic_type = QCritic(),
    )
    alg = SAC(; start_steps = 4, batch_size = 4, ent_coef = FixedEntropyCoefficient(s))
    cache = init(
        RLProblem(env, model), alg;
        max_steps = 32, verbosity = 0, rng = Random.Xoshiro(1), ad_type = ConstantAD(),
    )
    @test Drill.entropy_coefficient(cache.learner) ≈ 0.2f0
    solve!(cache)
    # Each collection step takes 2 of 32 steps; the value is set before its updates
    coefs = cache.stats[:entropy_coefficients]
    @test !isempty(coefs)
    @test issorted(coefs; rev = true)
    @test all(c -> any(k -> c ≈ s(k / 16), 1:16), coefs)
    @test last(coefs) ≈ 0.05f0

    # An adaptive schedule starts from its initial value and reads the stats
    ent = AdaptiveSchedule((p, stats) -> haskey(stats, :critic_losses) ? 0.01f0 : 0.3f0, 0.5f0)
    alg = SAC(; start_steps = 4, batch_size = 4, ent_coef = FixedEntropyCoefficient(ent))
    cache = init(
        RLProblem(env, model), alg;
        max_steps = 32, verbosity = 0, rng = Random.Xoshiro(1), ad_type = ConstantAD(),
    )
    @test Drill.entropy_coefficient(cache.learner) ≈ 0.5f0
    solve!(cache)
    coefs = cache.stats[:entropy_coefficients]
    @test first(coefs) ≈ 0.3f0
    @test last(coefs) ≈ 0.01f0
end

@testset "adjust_learning_rate! and set_learning_rate" begin
    env = BroadcastedParallelEnv([TrackingTargetEnv(8, Random.Xoshiro(i)) for i in 1:2])
    model = ActorCriticModel(observation_space(env), action_space(env); hidden_dims = [8])
    cache = init(
        RLProblem(env, model), PPO(; n_steps = 8);
        max_steps = 16, verbosity = 0, ad_type = ConstantAD(),
    )
    learner = cache.learner
    copied = set_learning_rate(learner, 1.0f-2)
    @test learner_etas(copied) == [1.0f-2]
    @test learner_etas(learner) == [3.0f-4]
    @test adjust_learning_rate!(learner, 1.0f-2) === learner
    @test learner_etas(learner) == [1.0f-2]
end

@testset "UnicodePlots extension" begin
    @test Base.get_extension(Drill, :Drill_UnicodePlotsExt) !== nothing
    s = CosineSchedule(1.0f-3, 0.0f0)
    @test UnicodePlots.lineplot(s) isa UnicodePlots.Plot
    out = sprint(show, MIME("text/plain"), s)
    @test occursin("CosineSchedule(0.001, 0.0)", out)
    @test occursin("progress", out)
    @test count('\n', out) > 5
end
