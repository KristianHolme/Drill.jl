using Test
using Drill
using DrillInterface
using Random
using SciMLBase: ReturnCode
include("setup.jl")
using .TestSetup

@testset "normalize_verbosity defaults and Int shorthand" begin
    @test normalize_verbosity((;)) == Verbosity(; meter = 2, table = false, timer = 0)
    @test normalize_verbosity((; meter = 1)) == Verbosity(; meter = 1, table = false, timer = 0)
    @test normalize_verbosity((; table = true, timer = 1)) ==
        Verbosity(; meter = 2, table = true, timer = 1)

    @test normalize_verbosity(0) == Verbosity(; meter = 0, table = false, timer = 0)
    @test normalize_verbosity(1) == Verbosity(; meter = 1, table = false, timer = 0)
    @test normalize_verbosity(2) == Verbosity(; meter = 2, table = false, timer = 0)

    @test normalize_verbosity(Verbosity(; meter = 1, table = true, timer = 0)) ==
        Verbosity(; meter = 1, table = true, timer = 0)
end

@testset "normalize_verbosity clamps meter and timer > 2 with warning" begin
    v = @test_logs (:warn, r"max level is 2") normalize_verbosity(3)
    @test v == Verbosity(; meter = 2, table = false, timer = 0)

    v2 = @test_logs (:warn, r"max level is 2") normalize_verbosity((; meter = 5, table = true))
    @test v2 == Verbosity(; meter = 2, table = true, timer = 0)

    v3 = @test_logs (:warn, r"timer max level is 2") normalize_verbosity((; timer = 5))
    @test v3 == Verbosity(; meter = 2, table = false, timer = 2)
end

@testset "normalize_verbosity rejects negative meter or timer" begin
    @test_throws ArgumentError normalize_verbosity(-1)
    @test_throws ArgumentError normalize_verbosity((; meter = -2))
    @test_throws ArgumentError normalize_verbosity((; timer = -1))
end

@testset "verbosity color, output and dt" begin
    v = normalize_verbosity((;))
    @test v.color
    @test v.output === stderr
    @test v.dt == 0.1
    @test progress_output(v) === stderr
    @test table_output(v) === stdout

    io = IOBuffer()
    v = normalize_verbosity((; color = false, output = io, dt = 2.0))
    @test !v.color
    @test v.output === io
    @test v.dt == 2.0
    @test progress_output(v) isa IOContext
    @test get(progress_output(v), :color, true) == false
    @test get(table_output(v), :color, true) == false
    @test normalize_verbosity(v) == v

    @test_throws ArgumentError normalize_verbosity((; dt = 0.0))
    @test_throws ArgumentError normalize_verbosity((; dt = -1.0))
end

@testset "progress meter writes to verbosity.output, with or without color" begin
    env = BroadcastedParallelEnv([TrackingTargetEnv(8, Random.Xoshiro(3))])
    layer = ActorCriticModel(observation_space(env), action_space(env); hidden_dims = [16])
    alg = PPO(; n_steps = 8, batch_size = 8, epochs = 1)
    function meter_text(color)
        buf = IOBuffer()
        cache = init(
            RLProblem(env, layer),
            alg;
            max_steps = 16,
            verbosity = (; meter = 2, color, output = IOContext(buf, :color => true), dt = 1.0e-9),
            rng = Random.Xoshiro(1),
            ad_type = ConstantAD(),
        )
        solve!(cache)
        return String(take!(buf))
    end
    colored = meter_text(true)
    plain = meter_text(false)
    @test occursin("Training", colored)
    @test occursin("Training", plain)
    @test occursin("\e[32m", colored)
    @test !occursin(r"\e\[3\dm", plain)
end

@testset "print_training_table without extension errors" begin
    ext = Base.get_extension(Drill, :Drill_PrettyTablesExt)
    if ext === nothing
        n_envs = 1
        env = BroadcastedParallelEnv([TrackingTargetEnv(8, Random.Xoshiro(1))])
        layer = ActorCriticModel(observation_space(env), action_space(env); hidden_dims = [16])
        cache = init(
            RLProblem(env, layer),
            PPO(; n_steps = 8, batch_size = 8, epochs = 1);
            max_steps = 8,
            verbosity = 0,
            ad_type = ConstantAD(),
        )
        @test_throws ArgumentError print_training_table(cache)
    else
        @test true
    end
end

@testset "timer levels select TimerOutput vs NoTimerOutput" begin
    n_envs = 1
    env = BroadcastedParallelEnv([TrackingTargetEnv(8, Random.Xoshiro(2))])
    layer = ActorCriticModel(observation_space(env), action_space(env); hidden_dims = [16])
    alg = PPO(; n_steps = 8, batch_size = 8, epochs = 1)

    cache0 = init(
        RLProblem(env, layer),
        alg;
        max_steps = 8,
        verbosity = (; meter = 0, timer = 0),
        rng = Random.Xoshiro(1),
        ad_type = ConstantAD(),
    )
    @test cache0.verbosity.timer == 0
    @test nameof(typeof(cache0.timer)) === :NoTimerOutput

    cache1 = init(
        RLProblem(env, layer),
        alg;
        max_steps = 8,
        verbosity = (; meter = 0, timer = 1),
        rng = Random.Xoshiro(1),
        ad_type = ConstantAD(),
    )
    @test cache1.verbosity.timer == 1
    @test nameof(typeof(cache1.timer)) === :TimerOutput

    cache2 = init(
        RLProblem(env, layer),
        alg;
        max_steps = 8,
        verbosity = (; meter = 0, timer = 2),
        rng = Random.Xoshiro(1),
        ad_type = ConstantAD(),
    )
    @test cache2.verbosity.timer == 2
    @test nameof(typeof(cache2.timer)) === :TimerOutput
    redirect_stdout(devnull) do
        redirect_stderr(devnull) do
            solve!(cache2)
        end
    end
    @test cache2.retcode == ReturnCode.Success
end

@testset "training smoke with meter=2" begin
    n_envs = 2
    envs = [TrackingTargetEnv(8, Random.Xoshiro(10 + i)) for i in 1:n_envs]
    env = BroadcastedParallelEnv(envs)
    layer = ActorCriticModel(observation_space(env), action_space(env); hidden_dims = [32])
    alg = PPO(; n_steps = 16, batch_size = 16, epochs = 1, learning_rate = 3.0f-3)
    max_steps = alg.n_steps * n_envs * 2

    cache = init(
        RLProblem(env, layer),
        alg;
        max_steps,
        verbosity = (; meter = 2, table = false, timer = 0),
        rng = Random.Xoshiro(42),
        ad_type = ConstantAD(),
    )
    @test cache.verbosity.meter == 2
    @test cache.verbosity.table == false
    @test cache.verbosity.timer == 0
    @test nameof(typeof(cache.timer)) === :NoTimerOutput
    @test cache.progress_meter !== nothing

    redirect_stderr(devnull) do
        solve!(cache)
    end
    @test cache.retcode == ReturnCode.Success
    @test cache.steps_taken >= max_steps
end

@testset "PrettyTables extension table=true" begin
    try
        @eval Main using PrettyTables
    catch
        @test_skip "PrettyTables not available"
        return
    end

    # Re-load Drill side so the extension can activate in this process if needed.
    ext = Base.get_extension(Drill, :Drill_PrettyTablesExt)
    if ext === nothing
        @test_skip "Drill_PrettyTablesExt not loaded"
        return
    end

    n_envs = 2
    envs = [TrackingTargetEnv(8, Random.Xoshiro(20 + i)) for i in 1:n_envs]
    env = BroadcastedParallelEnv(envs)
    layer = ActorCriticModel(observation_space(env), action_space(env); hidden_dims = [32])
    alg = PPO(; n_steps = 16, batch_size = 16, epochs = 1)
    max_steps = alg.n_steps * n_envs

    cache = init(
        RLProblem(env, layer),
        alg;
        max_steps,
        verbosity = (; meter = 0, table = true, timer = 0),
        rng = Random.Xoshiro(7),
        ad_type = ConstantAD(),
    )
    redirect_stdout(devnull) do
        redirect_stderr(devnull) do
            solve!(cache)
        end
    end
    @test cache.steps_taken >= max_steps
end
