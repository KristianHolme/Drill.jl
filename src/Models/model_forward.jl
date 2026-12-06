# Forward pass implementations for actor-critic layers

function (model::ContinuousActorCriticModel)(obs::AbstractArray, ps, st; rng::AbstractRNG = default_rng())
    actor_feats, critic_feats, st = extract_features(model, obs, ps, st)
    action_means, st = get_actions_from_features(model, actor_feats, ps, st)
    values, st = get_values_from_features(model, critic_feats, ps, st)
    actions, log_probs = _sample_and_logpdf(rng, _distribution_type(model), action_means, ps.log_std)
    return actions, vec(values), vec(log_probs), st
end

function (model::ContinuousActorCriticModel{<:Any, <:Any, N, QCritic, <:Any, <:Any, <:Any, <:Any})(
        obs::AbstractArray,
        actions::AbstractArray, ps, st;
        rng::AbstractRNG = default_rng()
    ) where {N <: AbstractNoise}
    actor_feats, critic_feats, st = extract_features(model, obs, ps, st)
    action_means, st = get_actions_from_features(model, actor_feats, ps, st)
    values, st = get_values_from_features(model, critic_feats, actions, ps, st)
    actions, log_probs = _sample_and_logpdf(rng, _distribution_type(model), action_means, ps.log_std)
    return actions, values, vec(log_probs), st
end

function (model::DiscreteActorCriticModel)(obs::AbstractArray, ps, st; rng::AbstractRNG = default_rng())
    actor_feats, critic_feats, st = extract_features(model, obs, ps, st)
    action_logits, st = get_actions_from_features(model, actor_feats, ps, st)
    values, st = get_values_from_features(model, critic_feats, ps, st)
    probs = Lux.softmax(action_logits)
    d = BatchedCategorical()
    actions_onehot = rand(rng, d, probs)
    log_probs = logpdf(d, actions_onehot, probs)
    return actions_onehot, vec(values), vec(log_probs), st
end

# Type-stable feature extraction using dispatch
function extract_features(model::ContinuousActorCriticModel{O, A, N, C, SharedFeatures, FE, AH, CH, LS}, obs::AbstractArray, ps, st) where {O, A, N, C, FE, AH, CH, LS}
    feats, feats_st = model.feature_extractor(obs, ps.feature_extractor, st.feature_extractor)
    actor_feats = feats
    critic_feats = feats
    st = merge(st, (; feature_extractor = feats_st))
    return actor_feats, critic_feats, st
end

function extract_features(model::ContinuousActorCriticModel{O, A, N, C, SeparateFeatures, FE, AH, CH, LS}, obs::AbstractArray, ps, st) where {O, A, N, C, FE, AH, CH, LS}
    actor_feats, actor_feats_st = model.feature_extractor(obs, ps.actor_feature_extractor, st.actor_feature_extractor)
    critic_feats, critic_feats_st = model.feature_extractor(obs, ps.critic_feature_extractor, st.critic_feature_extractor)
    st = merge(st, (; actor_feature_extractor = actor_feats_st, critic_feature_extractor = critic_feats_st))
    return actor_feats, critic_feats, st
end

"""
    actor_features(model, obs, ps, st) -> (feats, st)
    critic_features(model, obs, ps, st) -> (feats, st)

Features for the actor or the critic head alone. `ps` and `st` need only the parameters
and states of that feature extractor: `feature_extractor` with shared features,
`actor_feature_extractor` or `critic_feature_extractor` with separate features.
Defined for `ContinuousActorCriticModel` and `DiscreteActorCriticModel`.
"""
function actor_features(model::ContinuousActorCriticModel{<:Any, <:Any, <:Any, <:Any, SharedFeatures}, obs::AbstractArray, ps, st)
    feats, feats_st = model.feature_extractor(obs, ps.feature_extractor, st.feature_extractor)
    return feats, merge(st, (; feature_extractor = feats_st))
end

function actor_features(model::ContinuousActorCriticModel{<:Any, <:Any, <:Any, <:Any, SeparateFeatures}, obs::AbstractArray, ps, st)
    feats, feats_st = model.feature_extractor(obs, ps.actor_feature_extractor, st.actor_feature_extractor)
    return feats, merge(st, (; actor_feature_extractor = feats_st))
end

critic_features(model::ContinuousActorCriticModel{<:Any, <:Any, <:Any, <:Any, SharedFeatures}, obs::AbstractArray, ps, st) =
    actor_features(model, obs, ps, st)

function critic_features(model::ContinuousActorCriticModel{<:Any, <:Any, <:Any, <:Any, SeparateFeatures}, obs::AbstractArray, ps, st)
    feats, feats_st = model.feature_extractor(obs, ps.critic_feature_extractor, st.critic_feature_extractor)
    return feats, merge(st, (; critic_feature_extractor = feats_st))
end

function actor_features(model::DiscreteActorCriticModel{<:Any, <:Any, SharedFeatures}, obs::AbstractArray, ps, st)
    feats, feats_st = model.feature_extractor(obs, ps.feature_extractor, st.feature_extractor)
    return feats, merge(st, (; feature_extractor = feats_st))
end

function actor_features(model::DiscreteActorCriticModel{<:Any, <:Any, SeparateFeatures}, obs::AbstractArray, ps, st)
    feats, feats_st = model.feature_extractor(obs, ps.actor_feature_extractor, st.actor_feature_extractor)
    return feats, merge(st, (; actor_feature_extractor = feats_st))
end

critic_features(model::DiscreteActorCriticModel{<:Any, <:Any, SharedFeatures}, obs::AbstractArray, ps, st) =
    actor_features(model, obs, ps, st)

function critic_features(model::DiscreteActorCriticModel{<:Any, <:Any, SeparateFeatures}, obs::AbstractArray, ps, st)
    feats, feats_st = model.feature_extractor(obs, ps.critic_feature_extractor, st.critic_feature_extractor)
    return feats, merge(st, (; critic_feature_extractor = feats_st))
end

# For DiscreteActorCriticModel (3 type parameters)
function extract_features(model::DiscreteActorCriticModel{O, A, SharedFeatures, FE, AH, CH}, obs::AbstractArray, ps, st) where {O, A, FE, AH, CH}
    feats, feats_st = model.feature_extractor(obs, ps.feature_extractor, st.feature_extractor)
    actor_feats = feats
    critic_feats = feats
    st = merge(st, (; feature_extractor = feats_st))
    return actor_feats, critic_feats, st
end

function extract_features(model::DiscreteActorCriticModel{O, A, SeparateFeatures, FE, AH, CH}, obs::AbstractArray, ps, st) where {O, A, FE, AH, CH}
    actor_feats, actor_feats_st = model.feature_extractor(obs, ps.actor_feature_extractor, st.actor_feature_extractor)
    critic_feats, critic_feats_st = model.feature_extractor(obs, ps.critic_feature_extractor, st.critic_feature_extractor)
    st = merge(st, (; actor_feature_extractor = actor_feats_st, critic_feature_extractor = critic_feats_st))
    return actor_feats, critic_feats, st
end

# Direct calls to concrete layer fields keep inference intact

function get_actions_from_features(model::AbstractActorCriticModel, feats::AbstractArray, ps, st)
    # Use function barrier to isolate type instability
    actions, actor_st = model.actor_head(feats, ps.actor_head, st.actor_head)
    st = merge(st, (; actor_head = actor_st))
    return actions, st
end

function get_values_from_features(model::AbstractActorCriticModel, feats::AbstractArray, ps, st)
    # Use function barrier to isolate type instability
    values, critic_st = model.critic_head(feats, ps.critic_head, st.critic_head)
    st = merge(st, (; critic_head = critic_st))
    return values, st
end

function get_values_from_features(model::ContinuousActorCriticModel{<:Any, <:Any, N, QCritic, <:Any, <:Any, <:Any, <:Any}, feats::AbstractArray, actions::AbstractArray, ps, st) where {N <: AbstractNoise}
    if ndims(actions) == 1
        actions = batch(actions, action_space(model))
    end
    values, critic_st = apply_q_head(model.critic_head, feats, actions, ps.critic_head, st.critic_head)
    st = merge(st, (; critic_head = critic_st))
    return values, st
end

# Q heads take features and actions as two arguments rather than one `(feats, actions)`
# tuple. When one of them is constant and the other is differentiated (the critic as seen
# by the actor loss), a tuple of both has mixed activity, which Enzyme rejects unless
# runtime activity is on. The heads built by `get_critic_head` (a `BranchLayer` of `Chain`s
# that start with a `Parallel`) are applied part by part, so no such tuple is formed.
# Other layers get the tuple.
apply_q_head(layer, feats, actions, ps, st) = layer((feats, actions), ps, st)

function apply_q_head(layer::Lux.BranchLayer, feats, actions, ps, st)
    ys, sts = _apply_q_branches(values(layer.layers), feats, actions, values(ps), values(st))
    return layer.fusion(ys...), NamedTuple{keys(layer.layers)}(sts)
end

_apply_q_branches(::Tuple{}, feats, actions, ps, st) = ((), ())
function _apply_q_branches(layers::Tuple, feats, actions, ps, st)
    y, s = apply_q_head(first(layers), feats, actions, first(ps), first(st))
    ys, sts = _apply_q_branches(Base.tail(layers), feats, actions, Base.tail(ps), Base.tail(st))
    return (y, ys...), (s, sts...)
end

function apply_q_head(layer::Lux.Chain, feats, actions, ps, st)
    layers = values(layer.layers)
    y, first_st = apply_q_head(first(layers), feats, actions, first(values(ps)), first(values(st)))
    y, rest_st = _apply_chain(Base.tail(layers), y, Base.tail(values(ps)), Base.tail(values(st)))
    return y, NamedTuple{keys(layer.layers)}((first_st, rest_st...))
end

_apply_chain(::Tuple{}, x, ps, st) = (x, ())
function _apply_chain(layers::Tuple, x, ps, st)
    y, s = first(layers)(x, first(ps), first(st))
    y, rest_st = _apply_chain(Base.tail(layers), y, Base.tail(ps), Base.tail(st))
    return y, (s, rest_st...)
end

const _FusedQActivations = Union{typeof(identity), typeof(relu), typeof(tanh), typeof(tanh_fast)}

_backed_by_array(::Array) = true
_backed_by_array(x::SubArray) = Base.iscontiguous(x) && parent(x) isa Array
_backed_by_array(x::Base.ReshapedArray) = _backed_by_array(parent(x))
_backed_by_array(::Any) = false

_is_cpu_strided_matrix(x::Matrix) = true
_is_cpu_strided_matrix(x::AbstractMatrix) = _backed_by_array(x)
_is_cpu_strided_matrix(::Any) = false

function _apply_fused_bias_act!(y::Matrix{T}, b_f::Vector{T}, b_a::Vector{T}, ::typeof(identity)) where {T <: AbstractFloat}
    m, n = size(y)
    @assert length(b_f) == m && length(b_a) == m
    @inbounds for j in 1:n
        @simd for i in 1:m
            y[i, j] += b_f[i] + b_a[i]
        end
    end
    return y
end

function _apply_fused_bias_act!(y::Matrix{T}, b_f::Vector{T}, b_a::Vector{T}, ::typeof(relu)) where {T <: AbstractFloat}
    m, n = size(y)
    @assert length(b_f) == m && length(b_a) == m
    z = zero(T)
    @inbounds for j in 1:n
        @simd for i in 1:m
            s = y[i, j] + b_f[i] + b_a[i]
            y[i, j] = ifelse(s > z, s, z)
        end
    end
    return y
end

function _apply_fused_bias_act!(y::Matrix{T}, b_f::Vector{T}, b_a::Vector{T}, ::typeof(tanh)) where {T <: AbstractFloat}
    m, n = size(y)
    @assert length(b_f) == m && length(b_a) == m
    @inbounds for j in 1:n
        @simd for i in 1:m
            y[i, j] = tanh(y[i, j] + b_f[i] + b_a[i])
        end
    end
    return y
end

function _apply_fused_bias_act!(y::Matrix{T}, b_f::Vector{T}, b_a::Vector{T}, ::typeof(tanh_fast)) where {T <: AbstractFloat}
    m, n = size(y)
    @assert length(b_f) == m && length(b_a) == m
    @inbounds for j in 1:n
        @simd for i in 1:m
            y[i, j] = tanh_fast(y[i, j] + b_f[i] + b_a[i])
        end
    end
    return y
end

function _q_parallel_fused!(
        y::Matrix{T},
        act::_FusedQActivations,
        W_f::Matrix{T}, b_f::Vector{T},
        W_a::Matrix{T}, b_a::Vector{T},
        feats::AbstractMatrix{T}, actions::AbstractMatrix{T},
    ) where {T <: AbstractFloat}
    mul!(y, W_f, feats)
    mul!(y, W_a, actions, one(T), one(T))
    _apply_fused_bias_act!(y, b_f, b_a, act)
    return nothing
end

function _q_parallel_fused(
        act::_FusedQActivations,
        W_f::Matrix{T}, b_f::Vector{T},
        W_a::Matrix{T}, b_a::Vector{T},
        feats::AbstractMatrix{T}, actions::AbstractMatrix{T},
    ) where {T <: AbstractFloat}
    y = Matrix{T}(undef, size(W_f, 1), size(feats, 2))
    _q_parallel_fused!(y, act, W_f, b_f, W_a, b_a, feats, actions)
    return y
end

function _fused_act_pullback!(dy::Matrix{T}, Δ::AbstractMatrix, ::Matrix{T}, ::typeof(identity)) where {T}
    @assert axes(dy) == axes(Δ)
    copyto!(dy, Δ)
    return dy
end

function _fused_act_pullback!(dy::Matrix{T}, Δ::AbstractMatrix, y::Matrix{T}, ::typeof(relu)) where {T}
    @assert axes(dy) == axes(Δ) == axes(y)
    z = zero(T)
    @inbounds @simd for i in eachindex(dy, Δ, y)
        dy[i] = y[i] > z ? T(Δ[i]) : z
    end
    return dy
end

function _fused_act_pullback!(dy::Matrix{T}, Δ::AbstractMatrix, y::Matrix{T}, ::Union{typeof(tanh), typeof(tanh_fast)}) where {T}
    @assert axes(dy) == axes(Δ) == axes(y)
    @inbounds @simd for i in eachindex(dy, Δ, y)
        yi = y[i]
        dy[i] = T(Δ[i]) * (one(T) - yi * yi)
    end
    return dy
end

function ChainRulesCore.rrule(
        ::typeof(_q_parallel_fused),
        act::_FusedQActivations,
        W_f::Matrix{T}, b_f::Vector{T},
        W_a::Matrix{T}, b_a::Vector{T},
        feats::AbstractMatrix{T}, actions::AbstractMatrix{T},
    ) where {T <: AbstractFloat}
    y = _q_parallel_fused(act, W_f, b_f, W_a, b_a, feats, actions)
    function _q_parallel_fused_pullback(Δ_raw)
        Δ = unthunk(Δ_raw)
        dy = if act === identity && Δ isa Matrix{T}
            Δ
        else
            _fused_act_pullback!(similar(y), Δ, y, act)
        end
        dW_f = dy * feats'
        db_f = vec(sum(dy; dims = 2))
        dW_a = dy * actions'
        db_a = copy(db_f)
        dfeats = W_f' * dy
        dactions = W_a' * dy
        return (NoTangent(), NoTangent(), dW_f, db_f, dW_a, db_a, dfeats, dactions)
    end
    return y, _q_parallel_fused_pullback
end

function _extract_q_action_branch(layer::Lux.Dense, actions, ps)
    layer.activation === identity || return nothing
    actions_mat = ndims(actions) == 2 ? actions : return nothing
    _is_cpu_strided_matrix(actions_mat) || return nothing
    ps isa NamedTuple && haskey(ps, :weight) && haskey(ps, :bias) || return nothing
    return (ps.weight, ps.bias, actions_mat)
end

function _extract_q_action_branch(
        layer::Lux.Chain{<:NamedTuple{(:layer_1, :layer_2), <:Tuple{Lux.FlattenLayer, Lux.Dense}}},
        actions, ps,
    )
    dense = layer.layers.layer_2
    dense.activation === identity || return nothing
    _backed_by_array(actions) || return nothing
    actions_mat = if ndims(actions) == 2
        actions
    else
        reshape(view(actions, ntuple(_ -> Colon(), ndims(actions))...), :, size(actions, ndims(actions)))
    end
    _is_cpu_strided_matrix(actions_mat) || return nothing
    dps = ps.layer_2
    dps isa NamedTuple && haskey(dps, :weight) && haskey(dps, :bias) || return nothing
    return (dps.weight, dps.bias, actions_mat)
end

_extract_q_action_branch(::Any, ::Any, ::Any) = nothing

function apply_q_head(layer::Lux.Parallel{<:FusedAddActivation, <:NamedTuple{(:layer_1, :layer_2)}}, feats, actions, ps, st)
    act = layer.connection.activation
    l1 = layer.layers.layer_1
    if act isa _FusedQActivations && l1 isa Lux.Dense && l1.activation === identity &&
            _is_cpu_strided_matrix(feats) && ps.layer_1 isa NamedTuple &&
            haskey(ps.layer_1, :weight) && haskey(ps.layer_1, :bias)
        W_f = ps.layer_1.weight
        b_f = ps.layer_1.bias
        action_info = _extract_q_action_branch(layer.layers.layer_2, actions, ps.layer_2)
        if W_f isa Matrix && b_f isa Vector && action_info !== nothing
            W_a, b_a, actions_mat = action_info
            T = eltype(W_f)
            if T <: AbstractFloat && W_a isa Matrix{T} && b_a isa Vector{T} &&
                    b_f isa Vector{T} && eltype(feats) === T && eltype(actions_mat) === T
                y = _q_parallel_fused(act, W_f, b_f, W_a, b_a, feats, actions_mat)
                return y, (layer_1 = st.layer_1, layer_2 = st.layer_2)
            end
        end
    end
    y_feats, feats_st = layer.layers.layer_1(feats, ps.layer_1, st.layer_1)
    y_actions, actions_st = _apply_action_branch(layer.layers.layer_2, actions, ps.layer_2, st.layer_2)
    return layer.connection(y_feats, y_actions), (layer_1 = feats_st, layer_2 = actions_st)
end

function apply_q_head(layer::Lux.Parallel{<:Function, <:NamedTuple{(:layer_1, :layer_2)}}, feats, actions, ps, st)
    y_feats, feats_st = layer.layers.layer_1(feats, ps.layer_1, st.layer_1)
    y_actions, actions_st = _apply_action_branch(layer.layers.layer_2, actions, ps.layer_2, st.layer_2)
    return layer.connection(y_feats, y_actions), (layer_1 = feats_st, layer_2 = actions_st)
end

_apply_action_branch(layer, actions, ps, st) = layer(actions, ps, st)

# A flattened action branch is applied with a lazy reshape of a view instead of
# `FlattenLayer`. Enzyme without runtime activity rejects `reshape` of a plain `Array` when
# the actions are constant (critic loss) or the Dense parameters are constant (actor loss).
function _apply_action_branch(
        layer::Lux.Chain{<:NamedTuple{(:layer_1, :layer_2), <:Tuple{Lux.FlattenLayer, Lux.Dense}}},
        actions, ps, st,
    )
    flat_actions = reshape(view(actions, ntuple(_ -> Colon(), ndims(actions))...), :, size(actions, ndims(actions)))
    y, dense_st = layer.layers.layer_2(flat_actions, ps.layer_2, st.layer_2)
    return y, (layer_1 = st.layer_1, layer_2 = dense_st)
end

# Helpers for batched distribution API
_distribution_type(::ContinuousActorCriticModel{<:Any, <:Any, <:Any, VCritic}) = BatchedDiagGaussian()
_distribution_type(::ContinuousActorCriticModel{<:Any, <:Any, <:Any, QCritic}) = BatchedSquashedDiagGaussian()
