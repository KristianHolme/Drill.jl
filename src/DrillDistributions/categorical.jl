"""
Batched Categorical distribution (empty struct for dispatch).
Returns dense one-hot matrices of shape (num_classes, batch_size) with eltype matching probs.
Probs shape: (num_classes, batch_size). Kernel-friendly (tensor ops only) for Reactant.
"""
struct BatchedCategorical <: AbstractDiscreteDistribution
end

function rand(rng::AbstractRNG, ::BatchedCategorical, probs::AbstractMatrix{T}) where {T}
    epsval = eps(T)
    U = rand(rng, T, 1, size(probs, 2))
    U = @. clamp(U, epsval, one(T) - epsval)
    cdf = cumsum(probs; dims = 1)
    total = cdf[end:end, :]
    # Upper and lower bin edges share the same values, so exactly one bin contains `U`.
    upper = cdf ./ total
    lower = vcat(zero(total), upper[1:(end - 1), :])
    return @. ifelse((upper >= U) & (lower < U), one(T), zero(T))
end

function mode(::BatchedCategorical, probs::AbstractMatrix{T}) where {T}
    # Tie-break so exactly one 1 per column (deterministic: smallest index wins)
    num_classes = size(probs, 1)
    tie_breaker = eps(T) .* (num_classes:-1:1)
    scores = probs .+ reshape(tie_breaker, :, 1)
    max_scores = reshape(maximum(scores, dims = 1), (1, size(probs, 2)))
    one_hot = (scores .== max_scores)
    return T.(one_hot)
end

function logpdf(::BatchedCategorical, x::AbstractMatrix, probs::AbstractMatrix)
    p_sel = sum(probs .* x; dims = 1)
    return log.(max.(p_sel, eps(eltype(probs))))
end

function entropy(::BatchedCategorical, probs::AbstractMatrix{T}) where {T}
    probs_clamped = clamp.(probs, zero(T), one(T))
    # `safe_p` keeps `log` finite at zero so reverse-mode AD does not form `0 * Inf`.
    safe_p = @. ifelse(probs_clamped > zero(T), probs_clamped, one(T))
    plogp = @. ifelse(probs_clamped > zero(T), probs_clamped * log(safe_p), zero(T))
    return -sum(plogp; dims = 1)
end
