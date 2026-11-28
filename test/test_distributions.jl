using Test
using Drill
using DrillInterface
using Random
using Distributions
using LinearAlgebra
using Zygote: Zygote
using Enzyme: Enzyme
include("setup.jl")
using .TestSetup

@testset "DiagGaussian vs Distributions.MvNormal" begin
    using Drill.DrillDistributions

    shapes = [(1,), (1, 1), (2,), (2, 3), (2, 3, 1), (2, 3, 4)]
    for shape in shapes
        low = rand(Float32, shape...) .- 1.0f0
        high = rand(Float32, shape...) .+ 1.0f0
        action_space = Box(low, high)
        @test size(action_space) == shape

        same_outputs = Bool[]
        for i in 1:100
            mean = rand(action_space)
            log_std = rand(action_space)

            flat_mean = vec(mean)
            flat_log_std = vec(log_std)
            mvn = MvNormal(flat_mean, LinearAlgebra.Diagonal(map(abs2, exp.(flat_log_std))))

            d = DiagGaussian(mean, log_std)
            x = rand(action_space)

            flat_x = vec(x)

            custom_logpdf = DrillDistributions.logpdf(d, x)
            dist_logpdf = Distributions.logpdf(mvn, flat_x)
            push!(same_outputs, custom_logpdf ≈ dist_logpdf)

            custom_entropy = DrillDistributions.entropy(d)
            dist_entropy = Distributions.entropy(mvn)
            push!(same_outputs, custom_entropy ≈ dist_entropy)
        end
        @test all(same_outputs)
    end
end

@testset "SquashedDiagGaussian epsilon keyword types" begin
    using Drill.DrillDistributions

    make_triplet(::Type{T}) where {T <: AbstractFloat} = (rand(T, 2, 3), rand(T, 2, 3), rand(T, 2, 3))

    function check_ok_with_eps(::Type{T}) where {T <: AbstractFloat}
        mean, log_std, x = make_triplet(T)
        d = SquashedDiagGaussian(mean, log_std, T(1.0e-6))
        y = DrillDistributions.logpdf(d, x)
        @test y isa T
        @test d.epsilon isa T
        true
    end

    @test check_ok_with_eps(Float32)
    @test check_ok_with_eps(Float64)

    mean32, logstd32, _ = make_triplet(Float32)
    mean64, logstd64, _ = make_triplet(Float64)
    @test_throws MethodError SquashedDiagGaussian(mean32, logstd32, Float64(1.0e-6))
    @test_throws MethodError SquashedDiagGaussian(mean64, logstd64, Float32(1.0e-6))
    @test_throws MethodError SquashedDiagGaussian(mean64, logstd64, Float16(1.0e-6))
end

@testset "SquashedDiagGaussian constructor and logpdf types" begin
    using Drill.DrillDistributions

    make_triplet(::Type{T}) where {T <: AbstractFloat} = (rand(T, 2, 3), rand(T, 2, 3), rand(T, 2, 3))

    function check_ok_and_type(::Type{T}) where {T <: AbstractFloat}
        mean, log_std, x = make_triplet(T)
        d = SquashedDiagGaussian(mean, log_std)
        y = DrillDistributions.logpdf(d, x)
        @test y isa T
        true
    end

    @test check_ok_and_type(Float32)
    @test check_ok_and_type(Float64)

    mean32, logstd32, _ = make_triplet(Float32)
    mean64, logstd64, _ = make_triplet(Float64)
    @test_throws MethodError SquashedDiagGaussian(mean32, logstd64)
    @test_throws MethodError SquashedDiagGaussian(mean64, logstd32)
end

@testset "Categorical vs Distributions.Categorical" begin
    same_outputs = Bool[]

    for N in [3, 8], i in 1:100
        p = rand(Float32, N)
        p = p ./ sum(p)

        d = Drill.DrillDistributions.BatchedCategorical()

        dist_d = Distributions.Categorical(p)

        probs = reshape(p, :, 1)
        x = zeros(Float32, N, 1)
        x[1, 1] = 1.0f0
        custom_logpdf = Drill.DrillDistributions.logpdf(d, x, probs)[1]
        dist_logpdf = Distributions.logpdf(dist_d, 1)
        push!(same_outputs, custom_logpdf ≈ dist_logpdf)

        custom_entropy = Drill.DrillDistributions.entropy(d, probs)[1]
        dist_entropy = Distributions.entropy(dist_d)
        push!(same_outputs, custom_entropy ≈ dist_entropy)
    end

    @test all(same_outputs)
end

@testset "BatchedCategorical rand and mode return dense one-hot" begin
    rng = MersenneTwister(42)
    d = Drill.DrillDistributions.BatchedCategorical()

    for (num_classes, batch_size) in [(3, 5), (8, 1), (2, 10)]
        p = rand(rng, Float32, num_classes, batch_size)
        probs = p ./ sum(p, dims = 1)

        x = rand(rng, d, probs)
        @test size(x) == size(probs)
        @test eltype(x) == eltype(probs)
        @test all(sum(x, dims = 1) .== 1)

        logp = Drill.DrillDistributions.logpdf(d, x, probs)
        @test size(logp) == (1, batch_size)
        @test all(isfinite.(logp))
        @test all(logp .<= 0)

        m = Drill.DrillDistributions.mode(d, probs)
        @test size(m) == size(probs)
        @test eltype(m) == eltype(probs)
        @test all(sum(m, dims = 1) .== 1)
    end
end

@testset "BatchedCategorical edge cases" begin
    d = Drill.DrillDistributions.BatchedCategorical()
    DD = Drill.DrillDistributions

    @testset "entropy with a zero probability" begin
        probs = [1.0f0; 0.0f0;;]
        @test DD.entropy(d, probs) == [0.0f0;;]
        entropy_fn = DD.entropy
        f(p) = sum(entropy_fn(d, p))
        g_zygote = only(Zygote.gradient(f, probs))
        g_enzyme = only(Enzyme.gradient(Enzyme.Reverse, f, probs))
        @test all(isfinite, g_zygote)
        @test all(isfinite, g_enzyme)
        # Interior probabilities: d/dp (-p log p) = -(log p + 1); a zero entry gets zero gradient.
        q = [0.7f0; 0.3f0; 0.0f0;;]
        expected = [-(log(0.7f0) + 1); -(log(0.3f0) + 1); 0.0f0;;]
        @test only(Zygote.gradient(f, q)) ≈ expected
        @test only(Enzyme.gradient(Enzyme.Reverse, f, q)) ≈ expected
    end

    @testset "logpdf with a zero probability" begin
        probs = [1.0f0; 0.0f0;;]
        x = [0.0f0; 1.0f0;;]
        logp = DD.logpdf(d, x, probs)
        @test all(isfinite, logp)
        @test logp == [log(eps(Float32));;]
    end

    @testset "mode tie-break picks the smallest index" begin
        @test DD.mode(d, [0.5f0; 0.5f0;;]) == [1.0f0; 0.0f0;;]
        @test DD.mode(d, [0.25f0; 0.375f0; 0.375f0;;]) == [0.0f0; 1.0f0; 0.0f0;;]
        @test DD.mode(d, fill(0.25f0, 4, 3)) == repeat([1.0f0; 0.0f0; 0.0f0; 0.0f0;;], 1, 3)
    end

    @testset "rand with probabilities summing below one" begin
        n = 10_000
        probs = repeat([0.5f0; 0.499f0;;], 1, n)
        @test all(sum(probs; dims = 1) .< 1 - eps(Float32))
        x = rand(MersenneTwister(1), d, probs)
        @test all(sum(x; dims = 1) .== 1)
        @test all(v -> v == 0 || v == 1, x)
    end
end

@testset "DiagGaussian constructor" begin
    same_outputs = Bool[]

    @test_throws MethodError DiagGaussian([1.0], [2.0f0])

    d = DiagGaussian([1.0f0], [2.0f0])
    @test_throws MethodError Drill.DrillDistributions.logpdf(d, [1.0])

    mean_batch = rand(Float32, 2, 2, 7)
    std_batch = rand(Float32, 2, 2, 7)

    x_batch = rand(Float32, 2, 2, 7)

    @test begin
        ds = DiagGaussian.(eachslice(mean_batch, dims = ndims(mean_batch)), eachslice(std_batch, dims = ndims(std_batch)))
        entropies = Drill.DrillDistributions.entropy.(ds)
        logpdfs = Drill.DrillDistributions.logpdf.(ds, eachslice(x_batch, dims = ndims(x_batch)))
        true
    end

    single_std = rand(Float32, 2, 2)
    @test begin
        ds = DiagGaussian.(eachslice(mean_batch, dims = ndims(mean_batch)), Ref(single_std))
        entropies = Drill.DrillDistributions.entropy.(ds)
        logpdfs = Drill.DrillDistributions.logpdf.(ds, eachslice(x_batch, dims = ndims(x_batch)))
        true
    end
end

@testset "BatchedSquashedDiagGaussian sample_and_logpdf" begin
    d = BatchedSquashedDiagGaussian()
    mean = randn(Random.Xoshiro(1), Float32, 3, 6) .* 0.5f0
    log_std = fill(-1.0f0, 3, 1)
    actions, log_probs = sample_and_logpdf(Random.Xoshiro(2), d, mean, log_std)
    @test size(actions) == size(mean)
    @test vec(log_probs) ≈ vec(Drill.DrillDistributions.logpdf(d, actions, mean, log_std)) rtol = 1.0f-3
    @test actions == rand(Random.Xoshiro(2), d, mean, log_std)
    @test eltype(log_probs) == Float32

    # Saturated tanh: exact log-density from the pre-tanh sample stays finite.
    sat_mean = fill(10.0f0, 3, 6)
    sat_actions, sat_log_probs = sample_and_logpdf(Random.Xoshiro(3), d, sat_mean, log_std)
    @test all(==(1.0f0), sat_actions)
    @test all(isfinite, sat_log_probs)

    # log_std is clamped to [-20, 2].
    big_std = fill(5.0f0, 3, 1)
    clamped_std = fill(2.0f0, 3, 1)
    _, lp_big = sample_and_logpdf(Random.Xoshiro(4), d, mean, big_std)
    _, lp_clamped = sample_and_logpdf(Random.Xoshiro(4), d, mean, clamped_std)
    @test lp_big ≈ lp_clamped
    x = rand(Random.Xoshiro(5), d, mean, clamped_std)
    @test Drill.DrillDistributions.logpdf(d, x, mean, big_std) ≈ Drill.DrillDistributions.logpdf(d, x, mean, clamped_std)
    @test Drill.DrillDistributions.entropy(d, mean, big_std) ≈ Drill.DrillDistributions.entropy(d, mean, clamped_std)
end
