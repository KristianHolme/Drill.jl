using Test
using Drill
using ComponentArrays

@testset "utils.jl" begin
    target = [1.0, 2.0, 3.0]
    source = [0.0, 0.0, 0.0]
    tau = 0.5
    Drill.polyak_update!(target, source, tau)
    @test target == [0.5, 1.0, 1.5]

    target = ComponentArray(a = [1.0], b = [2.0], c = [3.0])
    source = ComponentArray(a = [0.0], b = [0.0], c = [0.0], d = [0.0])
    tau = 0.5
    Drill.polyak_update!(target, source, tau)
    @test target.a[1] == 0.5
    @test target.b[1] == 1.0
    @test target.c[1] == 1.5

    target = [0.0, 0.0, 0.0]
    source = [1.0, 2.0, 3.0]
    tau = 0.01
    Drill.polyak_update!(target, source, tau)
    @test target == [0.01, 0.02, 0.03]
end

@testset "polyak_update! tuples" begin
    target = ([1.0, 2.0], (a = [4.0],), ([6.0],))
    source = ([0.0, 0.0], (a = [0.0],), ([0.0],))
    Drill.polyak_update!(target, source, 0.5)
    @test target[1] == [0.5, 1.0]
    @test target[2].a == [2.0]
    @test target[3][1] == [3.0]

    target = (layer_1 = (weight = [2.0],), layers = ((bias = [4.0],), [8.0]))
    source = (layer_1 = (weight = [0.0],), layers = ((bias = [0.0],), [0.0]))
    Drill.polyak_update!(target, source, 0.25)
    @test target.layer_1.weight == [1.5]
    @test target.layers[1].bias == [3.0]
    @test target.layers[2] == [6.0]

    @test_throws DimensionMismatch Drill.polyak_update!(([1.0],), ([1.0], [2.0]), 0.5)
end

@testset "nested reductions" begin
    ps = (
        a = Float32[3.0, 0.0],
        b = (Float32[4.0], (c = Float32[0.0],)),
        d = nothing,
        e = 1.0f0,
        f = NamedTuple(),
    )
    @test Drill.nested_norm(ps, Float32) ≈ 5.0f0
    @test Drill.nested_norm(ps, Float32) isa Float32
    @test Drill.nested_norm(ComponentArray(x = [3.0], y = [4.0]), Float64) ≈ 5.0
    @test Drill.nested_norm((), Float32) == 0.0f0
    @test !Drill.nested_has_nan(ps)
    @test !Drill.nested_has_inf(ps)
    @test !Drill.nested_all_zero(ps)

    @test Drill.nested_has_nan((a = [1.0], b = ([NaN],)))
    @test Drill.nested_has_inf((a = [1.0], b = ((c = [Inf],),)))
    @test Drill.nested_all_zero((a = zeros(2), b = (zeros(1), nothing), c = 1.0))
    @test Drill.nested_all_zero(nothing)

    norm_allocs(x) = @allocated Drill.nested_norm(x, Float32)
    nan_allocs(x) = @allocated Drill.nested_has_nan(x)
    zero_allocs(x) = @allocated Drill.nested_all_zero(x)
    norm_allocs(ps); nan_allocs(ps); zero_allocs(ps)
    @test norm_allocs(ps) == 0
    @test nan_allocs(ps) == 0
    @test zero_allocs(ps) == 0
end

@testset "scale_to_space" begin
    space = Box(Float32[0.0, -2.0], Float32[2.0, 2.0])
    @test scale_to_space(Float32[-1.0, 1.0], space) == Float32[0.0, 2.0]
    @test scale_to_space(Float32[0.0, 0.0], space) == Float32[1.0, 0.0]
end
