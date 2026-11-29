"""
    AbstractSchedule

A hyperparameter value that changes during training. A schedule `s` is called as `s(p)`
with the training progress `p`, the fraction of `max_steps` taken so far: 0 at the start,
1 at the end. Any function `p -> value` can be used in place of a schedule.

During training, Drill calls `s(p, stats)` with the training stats `cache.stats`: a
`Dict` from metric names, such as `:losses` or `:approx_kl_divs`, to the vectors of their
recorded values. The default method returns `s(p)`; a subtype that defines `s(p, stats)`
can adapt to the metrics. `s(p)` is still used before training starts, when there are no stats yet.

Load UnicodePlots to show schedules as a plot in the REPL.

See [`LinearSchedule`](@ref), [`CosineSchedule`](@ref), [`ExponentialSchedule`](@ref),
[`AdaptiveSchedule`](@ref).
"""
abstract type AbstractSchedule end

(s::AbstractSchedule)(p::Real, stats) = s(p)

"""
    LinearSchedule(initial, final)

Goes linearly from `initial` at the start of training to `final` at the end.
"""
struct LinearSchedule{T <: AbstractFloat} <: AbstractSchedule
    initial::T
    final::T
end
LinearSchedule(initial::Real, final::Real) = LinearSchedule(promote(float(initial), float(final))...)

(s::LinearSchedule)(p::Real) = s.initial + (s.final - s.initial) * p

"""
    CosineSchedule(initial, final)

Cosine annealing from `initial` at the start of training to `final` at the end:
`final + (initial - final) * (1 + cos(π p)) / 2`.
"""
struct CosineSchedule{T <: AbstractFloat} <: AbstractSchedule
    initial::T
    final::T
end
CosineSchedule(initial::Real, final::Real) = CosineSchedule(promote(float(initial), float(final))...)

(s::CosineSchedule)(p::Real) = s.final + (s.initial - s.final) * (1 + cospi(p)) / 2

"""
    ExponentialSchedule(initial, final)

Decays geometrically from `initial` at the start of training to `final` at the end:
`initial * (final / initial)^p`. Both values must be positive.
"""
struct ExponentialSchedule{T <: AbstractFloat} <: AbstractSchedule
    initial::T
    final::T
    function ExponentialSchedule{T}(initial::T, final::T) where {T <: AbstractFloat}
        initial > 0 && final > 0 ||
            throw(ArgumentError("ExponentialSchedule needs positive values, got $initial and $final"))
        return new{T}(initial, final)
    end
end
function ExponentialSchedule(initial::Real, final::Real)
    initial, final = promote(float(initial), float(final))
    return ExponentialSchedule{typeof(initial)}(initial, final)
end

(s::ExponentialSchedule)(p::Real) = s.initial * (s.final / s.initial)^p

"""
    AdaptiveSchedule(f, initial)

A schedule that adapts to the training metrics. During training it is called as
`f(p, stats)` with the training progress `p` and the training stats `cache.stats`: a
`Dict` from metric names to the vectors of their recorded values. [`latest_stat`](@ref)
gives the last value of one. `initial` is the value before training starts, when there
are no stats: it sets the learning rate of the new optimizer, and `s(p)` returns it.

```julia
# Halve the PPO learning rate while the last update's approximate KL divergence is high
lr = AdaptiveSchedule(3.0f-4) do p, stats
    kl = latest_stat(stats, :approx_kl_divs, 0.0f0)
    return kl > 0.02f0 ? 1.5f-4 : 3.0f-4
end
PPO(; learning_rate = lr)
```
"""
struct AdaptiveSchedule{F, T <: AbstractFloat} <: AbstractSchedule
    f::F
    initial::T
end
AdaptiveSchedule(f, initial::Real) = AdaptiveSchedule(f, float(initial))

(s::AdaptiveSchedule)(p::Real) = s.initial
(s::AdaptiveSchedule)(p::Real, stats) = s.f(p, stats)

"""
    schedule_value(x, p, stats = nothing)

The value of `x` at training progress `p`: `x` itself for a number, `x(p)` for a function,
and `x(p, stats)` for an [`AbstractSchedule`](@ref) (`x(p)` when `stats` is `nothing`).
"""
schedule_value(x::Real, p::Real, stats = nothing) = x
schedule_value(s::AbstractSchedule, p::Real, stats = nothing) = isnothing(stats) ? s(p) : s(p, stats)
schedule_value(f, p::Real, stats = nothing) = f(p)

"""
    is_constant(x)

Whether `x` is a plain number rather than a schedule.
"""
is_constant(::Real) = true
is_constant(_) = false

_schedule_name(s::AbstractSchedule) = nameof(typeof(s))

function Base.show(io::IO, s::Union{LinearSchedule, CosineSchedule, ExponentialSchedule})
    print(io, _schedule_name(s), "(", s.initial, ", ", s.final, ")")
    return nothing
end

function Base.show(io::IO, s::AdaptiveSchedule)
    print(io, "AdaptiveSchedule(", s.f, ", ", s.initial, ")")
    return nothing
end

# The values depend on the training state, so there is no plot
Base.show(io::IO, ::MIME"text/plain", s::AdaptiveSchedule) = show(io, s)

function Base.show(io::IO, ::MIME"text/plain", s::AbstractSchedule)
    ext = Base.get_extension(parentmodule(@__MODULE__), :Drill_UnicodePlotsExt)
    if ext === nothing
        show(io, s)
    else
        ext.show_schedule_plot(io, s)
    end
    return nothing
end
