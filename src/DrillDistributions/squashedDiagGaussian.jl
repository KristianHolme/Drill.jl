"""
    SquashedDiagGaussian(mean::AbstractArray, log_std::AbstractArray; eps::Real=1e-6) -> SquashedDiagGaussian

A squashed diagonal Gaussian distribution.

# Arguments
- `mean::AbstractArray`: The mean of the Gaussian distribution.
- `log_std::AbstractArray`: The log of the standard deviation of the Gaussian distribution.
- `eps::Real`: The epsilon value to avoid numerical instability when inverting the tanh function.
"""
struct SquashedDiagGaussian{T <: Real, M <: AbstractArray{T}, S <: AbstractArray{T}} <: AbstractContinuousDistribution
    DiagGaussian::DiagGaussian{T, M, S}
    epsilon::T
    @inline function SquashedDiagGaussian(mean::M, log_std::S, eps::T) where {T <: Real, M <: AbstractArray{T}, S <: AbstractArray{T}}
        @assert size(mean) == size(log_std) "Mean and log_std must have the same shape"
        return new{T, M, S}(DiagGaussian(mean, log_std), eps)
    end
    @inline function SquashedDiagGaussian(mean::M, log_std::S) where {T <: Real, M <: AbstractArray{T}, S <: AbstractArray{T}}
        @assert size(mean) == size(log_std) "Mean and log_std must have the same shape"
        return new{T, M, S}(DiagGaussian(mean, log_std), T(1.0e-6))
    end
end

function rand(rng::AbstractRNG, d::SquashedDiagGaussian)
    sample = rand(rng, d.DiagGaussian)
    return tanh.(sample)
end

function rand(rng::AbstractRNG, d::SquashedDiagGaussian, n::Integer)
    return [rand(rng, d) for _ in 1:n]
end

function logpdf(d::SquashedDiagGaussian{T, M, S}, x::AbstractArray{T}) where {T <: Real, M, S}
    gaussian_action = atanh.(clamp.(x, Ref(-T(1) + d.epsilon::T), Ref(T(1) - d.epsilon::T)))
    gaussian_logpdf = logpdf(d.DiagGaussian, gaussian_action)
    # More numerically stable formula: 2*(log(2) - x - softplus(-2*x)) instead of log(1 - tanh(x)^2)
    # https://github.com/openai/spinningup/blob/master/spinup/algos/pytorch/sac/core.py
    #TODO: type stability, getting Float64
    #TODO: make test for this
    #TODO: fix runtime dispatch here
    correction = T(2) * (log(T(2)) .- gaussian_action - softplus.(-T(2) * gaussian_action))
    squashed_logpdf = gaussian_logpdf - sum(correction)
    return squashed_logpdf::T
end

#not implemented: entropy, as its implemented directly in the loss

function mode(d::SquashedDiagGaussian)
    return tanh.(d.DiagGaussian.mean)
end

# =============================================================================
# Batched SquashedDiagGaussian (empty struct for dispatch)
# =============================================================================

struct BatchedSquashedDiagGaussian <: AbstractContinuousDistribution
end

const _log_std_min = -20
const _log_std_max = 2

_clamp_log_std(log_std::AbstractArray{T}) where {T} = clamp.(log_std, T(_log_std_min), T(_log_std_max))

function rand(rng::AbstractRNG, ::BatchedSquashedDiagGaussian, mean::AbstractArray{T}, log_std::AbstractArray{T}) where {T}
    gaussian_sample = mean .+ exp.(_clamp_log_std(log_std)) .* randn(rng, T, size(mean))
    return tanh.(gaussian_sample)
end

function mode(::BatchedSquashedDiagGaussian, mean::AbstractArray)
    return tanh.(mean)
end

const _default_eps = 1.0e-6
const _log2π = log(2π)

function _dsum_squashed(x::AbstractArray{T, N}, dims) where {T, N}
    dims_drop = dims[1:(end - 1)]
    return dropdims(sum(x; dims = dims), dims = dims_drop)
end

# log(1 - tanh(u)^2) = 2 * (log(2) - u - softplus(-2u)), stable for large |u|
# https://github.com/openai/spinningup/blob/master/spinup/algos/pytorch/sac/core.py
function _tanh_log_jacobian(u::AbstractArray{T}) where {T}
    return T(2) * (log(T(2)) .- u .- softplus.(-T(2) * u))
end

"""
    logpdf(::BatchedSquashedDiagGaussian, x, mean, log_std; eps = 1e-6)

Log-density of squashed actions `x` in `(-1, 1)`. The pre-tanh value is recovered with
`atanh` of `x` clamped to `[-1 + eps, 1 - eps]`, so actions at the bounds give approximate
values. Use [`sample_and_logpdf`](@ref) for the log-density of a fresh sample. `log_std` is
clamped to `[-20, 2]`.
"""
function logpdf(
        ::BatchedSquashedDiagGaussian,
        x::AbstractArray{T, N},
        mean::AbstractArray{T, N},
        log_std::AbstractArray{T, N};
        eps = _default_eps,
    ) where {T, N}
    eps_t = T(eps)
    x_clamped = clamp.(x, Ref(-one(T) + eps_t), Ref(one(T) - eps_t))
    gaussian_action = atanh.(x_clamped)
    log_std_c = _clamp_log_std(log_std)
    z = (gaussian_action - mean) .* exp.(-log_std_c)
    return _squashed_logpdf(z, gaussian_action, log_std_c)
end

function _squashed_logpdf(z::AbstractArray{T, N}, u::AbstractArray{T, N}, log_std::AbstractArray{T, N}) where {T, N}
    non_batch_dims = ntuple(i -> i, N - 1)
    k = prod(size(u)[1:(end - 1)])
    log_std_sum = _dsum_squashed(log_std, non_batch_dims)
    z_squared_sum = _dsum_squashed(abs2.(z), non_batch_dims)
    gaussian_logpdf = -T(0.5) * (T(2) * log_std_sum .+ z_squared_sum .+ k * T(_log2π))
    correction_sum = _dsum_squashed(_tanh_log_jacobian(u), non_batch_dims)
    return gaussian_logpdf .- correction_sum
end

"""
    sample_and_logpdf(rng, ::BatchedSquashedDiagGaussian, mean, log_std) -> (actions, log_probs)

Sample squashed actions `tanh.(u)` with `u = mean .+ exp.(log_std) .* noise` and return
their log-densities, shape `(batch_size,)`. The log-density is computed from `noise` and
`u`, without inverting `tanh`, so it stays exact and differentiable when `tanh.(u)`
saturates. `log_std` is clamped to `[-20, 2]`.
"""
function sample_and_logpdf(
        rng::AbstractRNG,
        ::BatchedSquashedDiagGaussian,
        mean::AbstractArray{T, N},
        log_std::AbstractArray{T, N},
    ) where {T, N}
    log_std_c = _clamp_log_std(log_std)
    noise = randn(rng, T, size(mean))
    u = mean .+ exp.(log_std_c) .* noise
    actions = tanh.(u)
    log_probs = _squashed_logpdf(noise, u, log_std_c)
    return actions, log_probs
end

"""
    entropy(::BatchedSquashedDiagGaussian, mean, log_std)

Entropy of the pre-tanh Gaussian, with `log_std` clamped to `[-20, 2]`. A squashed
Gaussian has no closed-form entropy; this value is an upper bound on it.
"""
function entropy(::BatchedSquashedDiagGaussian, mean::AbstractArray{T, N}, log_std::AbstractArray{T, N}) where {T, N}
    return entropy(BatchedDiagGaussian(), mean, _clamp_log_std(log_std))
end
