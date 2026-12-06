module Drill_ReactantExt

# Reactant backend: rollout/deployment inference kernels and whole learner updates
# (`ppo_update`, `sac_update`) are compiled once per argument shape and cached.

using Adapt: Adapt
using Drill: Drill, PPOLearner, SACLearner, clip_by_global_norm!,
    deployment_predict_actions_deterministic_kernel,
    deployment_predict_actions_stochastic_kernel, discrete_to_onehotbatch,
    global_norm, parameters, rollout_action_values_kernel,
    rollout_predict_actions_deterministic_kernel,
    rollout_predict_actions_stochastic_kernel, rollout_predict_values_kernel,
    value_and_gradient
using Drill.Algorithms: Optimisers, _ppo_loss, maybe_normalize
using Functors: fleaves
using Lux: Lux
using MLDataDevices: MLDataDevices, ReactantDevice, with_track_numbers
using Reactant: Reactant, @compile

const Enzyme = Reactant.Enzyme

struct ReactantCompileKey{S, IT, IS, M}
    surface::S
    input_type::IT
    input_size::IS
    mode::M
end

# Compiled functions, and the device RNG made for each host RNG. A device RNG is reused
# across calls, so the compiled functions advance its state.
mutable struct ReactantInferenceCache
    entries::Dict{ReactantCompileKey, Any}
    rngs::IdDict{Any, Any}
end

MLDataDevices.isleaf(::ReactantInferenceCache) = true

function ReactantInferenceCache()
    return ReactantInferenceCache(Dict{ReactantCompileKey, Any}(), IdDict{Any, Any}())
end

function _device_rng(cache::ReactantInferenceCache, dev::ReactantDevice, rng)
    return get!(() -> Adapt.adapt(dev, rng), cache.rngs, rng)
end

function _get_cache(x)
    if x isa Drill.RLCache
        return x.inference_cache
    end
    return x.cache
end

function _set_cache!(x, cache)
    if x isa Drill.RLCache
        x.inference_cache = cache
    else
        x.cache = cache
    end
    return cache
end

function _runtime_model(x)
    if x isa Drill.RLCache
        return x.model
    elseif x isa Drill.NeuralPolicy
        return x.model
    end
    return x
end

function ensure_reactant_cache!(x)
    cache = _get_cache(x)
    if cache isa ReactantInferenceCache
        return cache
    end
    return _set_cache!(x, ReactantInferenceCache())
end

function cache_key(surface::Symbol, obs; mode::Symbol)
    return ReactantCompileKey(surface, typeof(obs), size(obs), mode)
end

function Drill.reactant_cache_entry_count(x::Union{Drill.RLCache, Drill.NeuralPolicy})
    cache = _get_cache(x)
    if !(cache isa ReactantInferenceCache)
        return 0
    end
    dev = if hasproperty(x, :params)
        Drill.current_device(x.params)
    else
        Drill.current_device(parameters(x))
    end
    if !(dev isa ReactantDevice)
        return 0
    end
    return length(cache.entries)
end

function lookup_or_compile!(cache::ReactantInferenceCache, key::ReactantCompileKey, compiler)
    if haskey(cache.entries, key)
        return cache.entries[key]
    end
    compiled = compiler()
    cache.entries[key] = compiled
    return compiled
end

function Drill.execute_rollout_action_values(
        dev::ReactantDevice,
        cache_owner,
        obs,
        ps,
        st,
        rng,
    )
    cache = ensure_reactant_cache!(cache_owner)
    model = _runtime_model(cache_owner)
    rrng = _device_rng(cache, dev, rng)
    key = cache_key(:rollout_action_values, obs; mode = :stochastic)
    compiled = lookup_or_compile!(
        cache, key, () -> begin
            return @compile rollout_action_values_kernel(model, obs, ps, st, rrng)
        end
    )
    return compiled(model, obs, ps, st, rrng)
end

function Drill.execute_rollout_predict_actions(
        dev::ReactantDevice,
        cache_owner,
        obs,
        ps,
        st;
        deterministic::Bool,
        rng,
    )
    cache = ensure_reactant_cache!(cache_owner)
    model = _runtime_model(cache_owner)
    if deterministic
        key = cache_key(:rollout_predict_actions, obs; mode = :deterministic)
        compiled = lookup_or_compile!(
            cache, key, () -> begin
                return @compile rollout_predict_actions_deterministic_kernel(
                    model,
                    obs,
                    ps,
                    st,
                )
            end
        )
        return compiled(model, obs, ps, st)
    end

    rrng = _device_rng(cache, dev, rng)
    key = cache_key(:rollout_predict_actions, obs; mode = :stochastic)
    compiled = lookup_or_compile!(
        cache, key, () -> begin
            return @compile rollout_predict_actions_stochastic_kernel(
                model,
                obs,
                ps,
                st,
                rrng,
            )
        end
    )
    return compiled(model, obs, ps, st, rrng)
end

function Drill.execute_rollout_predict_values(
        dev::ReactantDevice,
        cache_owner,
        obs,
        ps,
        st,
    )
    cache = ensure_reactant_cache!(cache_owner)
    model = _runtime_model(cache_owner)
    key = cache_key(:rollout_predict_values, obs; mode = :deterministic)
    compiled = lookup_or_compile!(
        cache, key, () -> begin
            return @compile rollout_predict_values_kernel(model, obs, ps, st)
        end
    )
    return compiled(model, obs, ps, st)
end

function Drill.execute_deployment_predict_actions(
        dev::ReactantDevice,
        cache_owner,
        obs,
        ps,
        st;
        deterministic::Bool,
        rng,
    )
    cache = ensure_reactant_cache!(cache_owner)
    layer = _runtime_model(cache_owner)
    if deterministic
        key = cache_key(:deployment_predict_actions, obs; mode = :deterministic)
        compiled = lookup_or_compile!(
            cache, key, () -> begin
                return @compile deployment_predict_actions_deterministic_kernel(
                    layer,
                    obs,
                    ps,
                    st,
                )
            end
        )
        return compiled(layer, obs, ps, st)
    end

    rrng = _device_rng(cache, dev, rng)
    key = cache_key(:deployment_predict_actions, obs; mode = :stochastic)
    compiled = lookup_or_compile!(
        cache, key, () -> begin
            return @compile deployment_predict_actions_stochastic_kernel(
                layer,
                obs,
                ps,
                st,
                rrng,
            )
        end
    )
    return compiled(layer, obs, ps, st, rrng)
end

# ------------------------------------------------------------
# Learner updates
# ------------------------------------------------------------

"""
    ReactantGradient()

Gradient backend used inside compiled updates: Enzyme reverse mode with Reactant's ABI.
"""
struct ReactantGradient end

Drill.gradient_backend(::ReactantDevice, ad) = ReactantGradient()
Drill.requires_fixed_shapes(::ReactantDevice) = true
Drill.use_host_rollout(::ReactantDevice) = true
Drill.supports_compiled_ppo_epoch(::ReactantDevice) = true
Drill.device_rng(dev::ReactantDevice, rng) = Adapt.adapt(dev, rng)
Drill.device_number(dev::ReactantDevice, x::Number) = with_track_numbers(dev, Number)(x)
# Optimizer hyperparameters become device numbers, so compiled updates can carry them.
function Drill.prepare_optimizer(dev::ReactantDevice, rule)
    return Lux.ReactantCompatibleOptimisers.make_reactant_compatible(rule, dev)
end

function Drill.Algorithms.prepare_training_actions(
        actions::AbstractArray{<:Integer},
        action_space::Drill.Discrete,
        ::ReactantDevice,
    )
    return Matrix{Float32}(discrete_to_onehotbatch(actions, action_space))
end

_free_device_leaf!(x::Union{Reactant.ConcretePJRTArray, Reactant.ConcreteIFRTArray}) = MLDataDevices.Internal.unsafe_free!(x)
_free_device_leaf!(x::Union{Tuple, NamedTuple}) = foreach(_free_device_leaf!, x)
_free_device_leaf!(::Any) = nothing

function Drill.free_device_batch!(::ReactantDevice, batch)
    _free_device_leaf!(batch)
    return nothing
end

function _primal_and_aux(f::F, x, args...) where {F}
    loss, aux = f(x, args...)
    return loss, Reactant.ignore_derivatives(aux)
end

function Drill.value_and_gradient(::ReactantGradient, f::F, x, args...) where {F}
    dx = Enzyme.make_zero(x)
    _, (loss, aux) = Enzyme.autodiff(
        Enzyme.set_abi(Enzyme.ReverseWithPrimal, Reactant.ReactantABI),
        Enzyme.Const(_primal_and_aux),
        Enzyme.Duplicated,
        Enzyme.Const(f),
        Enzyme.Duplicated(x, dx),
        map(Enzyme.Const, args)...,
    )
    return loss, aux, dx
end

_array_sizes(x) = Tuple(size(l) for l in fleaves(x) if l isa AbstractArray)

# Array sizes that select the compiled update. The learner and optimizer state keep their
# shapes, so only the batch (the fourth argument of `ppo_update` and `sac_update`) is read.
_update_shape_key(args::Tuple) = length(args) >= 4 ? _array_sizes(args[4]) : _array_sizes(args)

struct PackedDeviceMetrics{Names, V}
    values::V
end

function Drill.host_metrics(m::PackedDeviceMetrics{Names}) where {Names}
    vals = Array(m.values)
    return NamedTuple{Names}(ntuple(i -> Float32(vals[i]), Val(length(Names))))
end

function _copy_learner_arrays!(dst::AbstractArray, src::AbstractArray)
    copyto!(dst, src)
    return nothing
end
function _copy_learner_arrays!(dst::Optimisers.Leaf, src::Optimisers.Leaf)
    _copy_learner_arrays!(dst.state, src.state)
    return nothing
end
function _copy_learner_arrays!(dst::Union{Tuple, NamedTuple}, src::Union{Tuple, NamedTuple})
    foreach(_copy_learner_arrays!, dst, src)
    return nothing
end
_copy_learner_arrays!(::Any, ::Any) = nothing

function _reuse_learner(learner::PPOLearner, new_learner::PPOLearner)
    _copy_learner_arrays!(learner.ps, new_learner.ps)
    _copy_learner_arrays!(learner.st, new_learner.st)
    _copy_learner_arrays!(learner.opt_state, new_learner.opt_state)
    return PPOLearner(learner.ps, learner.st, new_learner.opt_state)
end

function _reuse_learner(learner::SACLearner, new_learner::SACLearner)
    _copy_learner_arrays!(learner.actor_ps, new_learner.actor_ps)
    _copy_learner_arrays!(learner.actor_st, new_learner.actor_st)
    _copy_learner_arrays!(learner.critic_ps, new_learner.critic_ps)
    _copy_learner_arrays!(learner.critic_st, new_learner.critic_st)
    _copy_learner_arrays!(learner.target_ps, new_learner.target_ps)
    _copy_learner_arrays!(learner.target_st, new_learner.target_st)
    _copy_learner_arrays!(learner.log_ent_coef, new_learner.log_ent_coef)
    _copy_learner_arrays!(learner.actor_opt, new_learner.actor_opt)
    _copy_learner_arrays!(learner.critic_opt, new_learner.critic_opt)
    _copy_learner_arrays!(learner.ent_opt, new_learner.ent_opt)
    return SACLearner(
        learner.actor_ps, learner.actor_st, learner.critic_ps, learner.critic_st,
        learner.target_ps, learner.target_st, learner.log_ent_coef,
        new_learner.actor_opt, new_learner.critic_opt, new_learner.ent_opt,
        new_learner.rng,
    )
end

_reuse_learner(::Any, new_learner) = new_learner

function _run_update_donated(update::F, alg, model, learner, rest...) where {F}
    new_learner, metrics = update(alg, model, learner, rest...)
    reused = _reuse_learner(learner, new_learner)
    packed_vec = vcat(values(metrics)...)
    return reused, PackedDeviceMetrics{keys(metrics), typeof(packed_vec)}(packed_vec)
end

function Drill.run_update(dev::ReactantDevice, cache::Drill.RLCache, update::F, args...) where {F}
    compile_cache = ensure_reactant_cache!(cache)
    key = ReactantCompileKey(update, typeof(args), _update_shape_key(args), nothing)
    compiled = lookup_or_compile!(compile_cache, key, () -> @compile _run_update_donated(update, args...))
    return compiled(update, args...)
end

# ------------------------------------------------------------
# Compiled PPO epoch loop
# ------------------------------------------------------------

const _PPO_METRIC_NAMES = (
    :loss, :policy_loss, :value_loss, :entropy_loss,
    :approx_kl_div, :clip_fraction, :grad_norm,
)

# `Optimisers.Leaf` embeds `frozen::Bool`, which cannot be carried as a traced loop state
# inside `Reactant.Ops.while_loop`. Unpacking rules and states lets the loop carry only
# traced tensors and scalars.
struct _OptRule{R}
    rule::R
    frozen::Bool
end

_extract_opt_states(l::Optimisers.Leaf) = l.state
_extract_opt_states(x::NamedTuple) = map(_extract_opt_states, x)
_extract_opt_states(x::Tuple) = map(_extract_opt_states, x)
_extract_opt_states(x) = x

_extract_opt_rules(l::Optimisers.Leaf) = _OptRule(l.rule, l.frozen)
_extract_opt_rules(x::NamedTuple) = map(_extract_opt_rules, x)
_extract_opt_rules(x::Tuple) = map(_extract_opt_rules, x)
_extract_opt_rules(x) = x

function _apply_opt_step!(r::_OptRule, state, x::AbstractArray, dx::AbstractArray)
    r.frozen && return state
    new_state, dx′ = Optimisers.apply!(r.rule, state, x, dx)
    x .-= dx′
    return new_state
end
_apply_opt_step!(rules::NamedTuple, states::NamedTuple, xs::NamedTuple, dxs::NamedTuple) = map(_apply_opt_step!, rules, states, xs, dxs)
_apply_opt_step!(rules::Tuple, states::Tuple, xs::Tuple, dxs::Tuple) = map(_apply_opt_step!, rules, states, xs, dxs)
_apply_opt_step!(::Any, state, ::Any, ::Any) = state

_rebuild_opt(r::_OptRule, state) = Optimisers.Leaf(r.rule, state, r.frozen)
_rebuild_opt(rules::NamedTuple, states::NamedTuple) = map(_rebuild_opt, rules, states)
_rebuild_opt(rules::Tuple, states::Tuple) = map(_rebuild_opt, rules, states)
_rebuild_opt(::Any, state) = state

struct _PPOEpochBody{A, M, AD}
    alg::A
    model::M
    ad::AD
end

_ppo_epoch_cond(mb_ref, n_mb, ps, st_ref, ostates_ref, acc, obs, acts, adv, ret, lp, vals, params, rules) = mb_ref[] <= n_mb

function (f::_PPOEpochBody)(mb_ref, n_mb, ps, st_ref, ostates_ref, acc, obs, acts, adv, ret, lp, vals, params, rules)
    mb = mb_ref[]
    T = eltype(adv)
    obs_colons = ntuple(_ -> Colon(), Val(ndims(obs) - 1))
    acts_colons = ntuple(_ -> Colon(), Val(ndims(acts) - 1))
    o = obs[obs_colons..., mb]
    a = acts[acts_colons..., mb]
    ad_mb = maybe_normalize(adv[:, mb], f.alg.advantage_strategy)
    b = (o, a, ad_mb, ret[:, mb], lp[:, mb], vals[:, mb])
    loss, (new_st, stats), grads = value_and_gradient(f.ad, _ppo_loss, ps, f.alg, f.model, st_ref[], b, params)
    gn = global_norm(grads)
    clip_by_global_norm!(grads, f.alg.max_grad_norm, gn)
    ostates_ref[] = _apply_opt_step!(rules, ostates_ref[], ps, grads)
    st_ref[] = new_st
    step_m = vcat(
        loss, stats.policy_loss, stats.value_loss, stats.entropy_loss,
        stats.approx_kl_div, stats.clip_fraction, gn,
    )
    acc .+= step_m
    mb_ref[] = mb + 1
    return nothing
end

function _ppo_epoch_while!(alg, model, learner::PPOLearner, obs, acts, adv, ret, lp, vals, ad, params)
    n_mb = size(obs, ndims(obs))
    T = eltype(adv)
    rules = _extract_opt_rules(learner.opt_state)
    ostates_ref = Ref(_extract_opt_states(learner.opt_state))
    st_ref = Ref(learner.st)
    z = zero(sum(adv))
    acc = vcat(z, z, z, z, z, z, z)
    mb_ref = Ref(Reactant.promote_to(Reactant.TracedRNumber{Int}, 1))
    n_mb_t = Reactant.promote_to(Reactant.TracedRNumber{Int}, n_mb)

    Reactant.Ops.while_loop(
        _ppo_epoch_cond, _PPOEpochBody(alg, model, ad),
        mb_ref, n_mb_t, learner.ps, st_ref, ostates_ref, acc,
        obs, acts, adv, ret, lp, vals, params, rules;
        track_numbers = Union{},
    )
    new_opt = _rebuild_opt(rules, ostates_ref[])
    inv_n = one(T) / T(n_mb)
    return PPOLearner(learner.ps, st_ref[], new_opt), acc .* inv_n
end

function Drill.run_ppo_epoch!(
        ::ReactantDevice, cache::Drill.RLCache, alg, model, learner::PPOLearner,
        epoch_data, ad, params,
    )
    obs, acts, adv, ret, lp, vals = epoch_data
    compile_cache = ensure_reactant_cache!(cache)
    args = (alg, model, learner, obs, acts, adv, ret, lp, vals, ad, params)
    key = ReactantCompileKey(:ppo_epoch, typeof(args), _array_sizes(epoch_data), nothing)
    compiled = lookup_or_compile!(compile_cache, key, () -> @compile _ppo_epoch_while!(args...))
    new_learner, vec_metrics = compiled(args...)
    return new_learner, PackedDeviceMetrics{_PPO_METRIC_NAMES, typeof(vec_metrics)}(vec_metrics)
end

end
