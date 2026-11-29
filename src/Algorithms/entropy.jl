# ------------------------------------------------------------
# Entropy target
# ------------------------------------------------------------
abstract type AbstractEntropyTarget end

struct FixedEntropyTarget{T <: AbstractFloat} <: AbstractEntropyTarget
    target::T
end

struct AutoEntropyTarget <: AbstractEntropyTarget end

# ------------------------------------------------------------
# Entropy coefficient
# ------------------------------------------------------------
abstract type AbstractEntropyCoefficient end

"""
    FixedEntropyCoefficient(coef)

A SAC entropy coefficient that is not tuned. `coef` is a number or an
[`AbstractSchedule`](@ref) / function of training progress; a schedule is evaluated before
the gradient updates of each collection step.
"""
struct FixedEntropyCoefficient{C} <: AbstractEntropyCoefficient
    coef::C
end
FixedEntropyCoefficient(coef::Real) = FixedEntropyCoefficient{typeof(float(coef))}(float(coef))

@kwdef struct AutoEntropyCoefficient{T <: AbstractFloat, E <: AbstractEntropyTarget} <: AbstractEntropyCoefficient
    target::E = AutoEntropyTarget()
    initial_value::T = 1.0f0
end

Base.string(e::AutoEntropyCoefficient) = "AutoEntropyCoefficient(target=$(e.target), initial_value=$(e.initial_value))"
Base.string(e::FixedEntropyCoefficient) = "FixedEntropyCoefficient(coef=$(e.coef))"
