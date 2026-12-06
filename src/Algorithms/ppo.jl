abstract type AbstractAdvantageStrategy end
struct NormalizeAdvantages <: AbstractAdvantageStrategy end
struct RawAdvantages <: AbstractAdvantageStrategy end

abstract type AbstractClipVFStrategy{T <: AbstractFloat} end
# `value` is a number of type `T` or a schedule
struct ClipVF{T <: AbstractFloat, V} <: AbstractClipVFStrategy{T}
    value::V
end
ClipVF{T}(value::V) where {T <: AbstractFloat, V} = ClipVF{T, V}(value)
struct NoClipVF{T <: AbstractFloat} <: AbstractClipVFStrategy{T} end

abstract type AbstractKLTargetStrategy{T <: AbstractFloat} end
struct KLTarget{T <: AbstractFloat} <: AbstractKLTargetStrategy{T}
    value::T
end
struct NoKLTarget{T <: AbstractFloat} <: AbstractKLTargetStrategy{T} end

struct PPO{
        T <: AbstractFloat,
        AS <: AbstractAdvantageStrategy,
        CVS <: AbstractClipVFStrategy{T},
        KLS <: AbstractKLTargetStrategy{T},
        LR,
        EC,
        CR,
    } <: OnPolicyAlgorithm
    gamma::T
    gae_lambda::T
    clip_range::CR
    ent_coef::EC
    vf_coef::T
    max_grad_norm::T
    advantage_strategy::AS
    clip_vf_strategy::CVS
    target_kl_strategy::KLS
    n_steps::Int
    batch_size::Int
    epochs::Int
    learning_rate::LR
    optimizer::Type{<:Optimisers.AbstractRule}
end

function Base.convert(::Type{AbstractAdvantageStrategy}, x::Bool)
    if x
        return NormalizeAdvantages()
    end
    return RawAdvantages()
end

function Base.convert(::Type{AbstractClipVFStrategy{T}}, ::Nothing) where {T <: AbstractFloat}
    return NoClipVF{T}()
end

function Base.convert(::Type{AbstractClipVFStrategy{T}}, x::Real) where {T <: AbstractFloat}
    return ClipVF{T}(T(x))
end

function Base.convert(::Type{AbstractKLTargetStrategy{T}}, ::Nothing) where {T <: AbstractFloat}
    return NoKLTarget{T}()
end

function Base.convert(::Type{AbstractKLTargetStrategy{T}}, x::Real) where {T <: AbstractFloat}
    return KLTarget{T}(T(x))
end

normalize_advantage(::PPO{<:Any, NormalizeAdvantages}) = true
normalize_advantage(::PPO{<:Any, RawAdvantages}) = false

clip_range_vf(::PPO{<:Any, <:Any, <:NoClipVF}) = nothing
function clip_range_vf(alg::PPO{<:Any, <:Any, <:ClipVF})
    return alg.clip_vf_strategy.value
end

target_kl(::PPO{<:Any, <:Any, <:Any, <:NoKLTarget}) = nothing
function target_kl(alg::PPO{<:Any, <:Any, <:Any, <:KLTarget})
    return alg.target_kl_strategy.value
end

"""
    PPO(; kwargs...)

Proximal Policy Optimization, an on-policy algorithm with a clipped surrogate objective.
Each rollout collects `n_steps` steps per env, then runs `epochs` passes of minibatch
updates of size `batch_size`.

# Keyword Arguments
- `gamma = 0.99f0`: discount factor
- `gae_lambda = 0.95f0`: GAE lambda
- `clip_range = 0.2f0`: clipping range of the policy ratio
- `clip_range_vf = nothing`: clipping range of the value function, or `nothing` for no clipping
- `ent_coef = 0.0f0`: entropy coefficient
- `learning_rate`, `clip_range`, `clip_range_vf` and `ent_coef` take a number or an
  [`AbstractSchedule`](@ref) / function of training progress
- `vf_coef = 0.5f0`: value loss coefficient
- `max_grad_norm = 0.5f0`: maximum global gradient norm
- `target_kl = nothing`: stop the epoch loop when the approximate KL divergence exceeds
  `1.5 * target_kl`, or `nothing` to never stop early
- `normalize_advantage = true`: normalize advantages per minibatch
- `n_steps = 2048`: steps per env per rollout
- `batch_size = 64`: minibatch size
- `epochs = 10`: passes over the rollout per update
- `learning_rate = 3f-4`: learning rate
- `optimizer = Optimisers.Adam`: optimizer rule type
"""
function PPO(;
        gamma::Real = 0.99f0,
        gae_lambda::Real = 0.95f0,
        clip_range = 0.2f0,
        clip_range_vf = nothing,
        ent_coef = 0.0f0,
        vf_coef::Real = 0.5f0,
        max_grad_norm::Real = 0.5f0,
        target_kl = nothing,
        normalize_advantage::Bool = true,
        n_steps::Int = 2048,
        batch_size::Int = 64,
        epochs::Int = 10,
        learning_rate = 3.0f-4,
        optimizer::Type{<:Optimisers.AbstractRule} = Optimisers.Adam,
    )
    T = promote_type(
        typeof(float(gamma)),
        typeof(float(gae_lambda)),
        _float_type(clip_range),
        _float_type(ent_coef),
        typeof(float(vf_coef)),
        typeof(float(max_grad_norm)),
        _float_type(learning_rate),
        _float_type(clip_range_vf),
        isnothing(target_kl) ? Float32 : typeof(float(target_kl)),
    )
    advantage_strategy = convert(AbstractAdvantageStrategy, normalize_advantage)
    clip_vf_strategy = _clip_vf_strategy(T, clip_range_vf)
    target_kl_strategy = convert(AbstractKLTargetStrategy{T}, target_kl)
    lr = _maybe_convert(T, learning_rate)
    ent = _maybe_convert(T, ent_coef)
    clip = _maybe_convert(T, clip_range)
    return PPO{
        T, typeof(advantage_strategy), typeof(clip_vf_strategy), typeof(target_kl_strategy),
        typeof(lr), typeof(ent), typeof(clip),
    }(
        T(gamma),
        T(gae_lambda),
        clip,
        ent,
        T(vf_coef),
        T(max_grad_norm),
        advantage_strategy,
        clip_vf_strategy,
        target_kl_strategy,
        n_steps,
        batch_size,
        epochs,
        lr,
        optimizer,
    )
end

# The float type of a hyperparameter that is a number or a schedule
_float_type(x::Real) = typeof(float(x))
_float_type(_) = Float32

# Value function clipping: off for `nothing`, else with a number or a schedule
_clip_vf_strategy(::Type{T}, x::Union{Nothing, Real}) where {T} = convert(AbstractClipVFStrategy{T}, x)
_clip_vf_strategy(::Type{T}, schedule) where {T} = ClipVF{T}(schedule)

# A number converted to `T`; a schedule unchanged
_maybe_convert(::Type{T}, x::Real) where {T} = T(x)
_maybe_convert(::Type, schedule) = schedule

"""
    learning_rate(alg, progress, stats = nothing)

The learning rate of `alg` at training progress `progress` (fraction of `max_steps` taken),
in the algorithm's float type. A schedule gets the training `stats`, see
[`AbstractSchedule`](@ref).
"""
function learning_rate(alg::PPO{T}, progress::Real, stats = nothing) where {T}
    return T(schedule_value(alg.learning_rate, progress, stats))
end

"""
    entropy_coefficient(alg::PPO, progress, stats = nothing)

The entropy coefficient of `alg` at training progress `progress` (fraction of `max_steps`
taken), in the algorithm's float type. A schedule gets the training `stats`, see
[`AbstractSchedule`](@ref).
"""
function entropy_coefficient(alg::PPO{T}, progress::Real, stats = nothing) where {T}
    return T(schedule_value(alg.ent_coef, progress, stats))
end

"""
    loss_parameters(alg::PPO, progress, stats = nothing) -> NamedTuple

The scheduled values that the PPO loss uses at training progress `progress`, in the
algorithm's float type: `ent_coef`, `clip_range` and, when the value function is clipped,
`clip_range_vf`. A schedule gets the training `stats`, see [`AbstractSchedule`](@ref).
"""
function loss_parameters(alg::PPO{T}, progress::Real, stats = nothing) where {T}
    return (;
        ent_coef = entropy_coefficient(alg, progress, stats),
        clip_range = T(schedule_value(alg.clip_range, progress, stats)),
        _clip_range_vf_parameter(alg.clip_vf_strategy, progress, stats)...,
    )
end

_clip_range_vf_parameter(::NoClipVF, progress, stats) = (;)
function _clip_range_vf_parameter(strategy::ClipVF{T}, progress, stats) where {T}
    return (; clip_range_vf = T(schedule_value(strategy.value, progress, stats)))
end

make_optimizer(alg::PPO) = make_optimizer(alg.optimizer, alg)

action_adapter(::PPO, ::Discrete) = DiscreteAdapter()
action_adapter(::PPO, ::Box) = ClampAdapter()
has_twin_critics(::PPO) = false
has_target_networks(::PPO) = false
has_entropy_tuning(::PPO) = false
uses_replay(::PPO) = false
critic_type(::PPO) = VCritic()

function normalize(advantages::AbstractVector{T}) where {T}
    length(advantages) <= 1 && return zero(advantages)
    mean_adv = mean(advantages)
    std_adv = std(advantages)
    epsilon = T(1.0e-8)
    norm_advantages = (advantages .- mean_adv) ./ (std_adv + epsilon)
    return norm_advantages
end

function clip_range!(values, old_values, clip_range)
    for i in eachindex(values)
        diff = values[i] - old_values[i]
        clipped_diff = clamp(diff, -clip_range, clip_range)
        values[i] = old_values[i] + clipped_diff
    end
    return nothing
end

function clip_range(old_values, values, clip_range)
    return @. old_values + clamp(values - old_values, -clip_range, clip_range)
end


#TODO: vectorize this?
function normalize!(values::AbstractVector{T}) where {T}
    if length(values) <= 1
        fill!(values, zero(T))
        return nothing
    end
    mean_values = mean(values)
    std_values = std(values)
    epsilon = T(1.0e-8)
    values .= (values .- mean_values) ./ (std_values + epsilon)
    return nothing
end

function maybe_normalize!(advantages::AbstractVector{T}, ::NormalizeAdvantages) where {T}
    normalize!(advantages)
    return advantages
end
function maybe_normalize!(advantages::AbstractVector{T}, ::RawAdvantages) where {T}
    return advantages
end

maybe_normalize(advantages::AbstractVector, ::NormalizeAdvantages) = normalize(advantages)
maybe_normalize(advantages::AbstractVector, ::RawAdvantages) = advantages

function maybe_normalize_batch_data(batch_data, strategy::AbstractAdvantageStrategy)
    advantages = maybe_normalize!(copy(batch_data[3]), strategy)
    return (
        batch_data[1],
        batch_data[2],
        advantages,
        batch_data[4],
        batch_data[5],
        batch_data[6],
    )
end

function maybe_clip_range(old_values, values, ::NoClipVF, value = nothing)
    return values
end
function maybe_clip_range(old_values, values, strategy::ClipVF, value = strategy.value)
    return clip_range(old_values, values, value)
end

# The PPO loss on a minibatch. `params` holds the scheduled values at the current training
# progress, see `loss_parameters`.
function (alg::PPO{T})(
        layer::AbstractActorCriticModel, ps, st, batch_data, params = loss_parameters(alg, 0),
    ) where {T}
    observations = batch_data[1]
    actions = batch_data[2]
    advantages = batch_data[3]
    returns = batch_data[4]
    old_logprobs = batch_data[5]
    old_values = batch_data[6]

    values, log_probs, entropy, st = evaluate_actions(layer, observations, actions, ps, st)
    values = maybe_clip_range(old_values, values, alg.clip_vf_strategy, get(params, :clip_range_vf, nothing))

    log_ratio = log_probs - old_logprobs
    r = exp.(log_ratio)
    ratio_clipped = clamp.(r, 1 - params.clip_range, 1 + params.clip_range)
    p_loss = -mean(min.(r .* advantages, ratio_clipped .* advantages))
    ent_loss = -mean(entropy)

    v_loss = mean((values .- returns) .^ 2)
    loss = p_loss + params.ent_coef * ent_loss + alg.vf_coef * v_loss

    # Calculate statistics
    clip_fraction = mean(ifelse.(r .!= ratio_clipped, one(T), zero(T)))
    approx_kl_div = mean(r .- one(T) .- log_ratio)

    stats = (;
        policy_loss = p_loss,
        value_loss = v_loss,
        entropy_loss = ent_loss,
        clip_fraction = clip_fraction,
        approx_kl_div = approx_kl_div,
        entropy = mean(entropy),
        ratio = mean(r),
    )

    return loss, st, stats
end


# Convert a policy action to an environment action with the PPO action adapter
function process_action(action, action_space::Box, alg::PPO)
    return to_env(action_adapter(alg, action_space), action, action_space)
end

function process_action(action::Integer, action_space::Discrete, alg::PPO)
    return to_env(action_adapter(alg, action_space), action, action_space)
end

function prepare_training_actions(actions::AbstractArray, action_space::Box)
    return actions
end

function prepare_training_actions(actions::AbstractArray{<:Integer}, action_space::Discrete)
    return discrete_to_onehotbatch(actions, action_space)
end

prepare_training_actions(actions, action_space, dev) = prepare_training_actions(actions, action_space)

function _gather_lastdim(x::AbstractArray, idx)
    colons = ntuple(_ -> Colon(), Val(ndims(x) - 1))
    return x[colons..., idx]
end

function _gather_ppo_epoch(
        observations, actions, advantages, returns, logprobs, values,
        batch_size::Int, n_mb::Int, rng::AbstractRNG,
    )
    total = length(advantages)
    perm = randperm(rng, total)
    used = n_mb * batch_size
    idx = used == total ? perm : view(perm, 1:used)
    obs_e = reshape(_gather_lastdim(observations, idx), size(observations)[1:(end - 1)]..., batch_size, n_mb)
    act_e = reshape(_gather_lastdim(actions, idx), size(actions)[1:(end - 1)]..., batch_size, n_mb)
    adv_e = reshape(advantages[idx], batch_size, n_mb)
    ret_e = reshape(returns[idx], batch_size, n_mb)
    lp_e = reshape(logprobs[idx], batch_size, n_mb)
    val_e = reshape(values[idx], batch_size, n_mb)
    return (obs_e, act_e, adv_e, ret_e, lp_e, val_e)
end
