using MLUtils: DataLoader
using SciMLBase: ReturnCode
using Statistics: mean, var
using TimerOutputs: @timeit

import DrillInterface: action_space, number_of_envs

import ..Solve: RLCache, collect_rollout!, prepare_rollout!, add_steps!, add_gradient_update!,
    _record_stat!, _mark_complete!, _callbacks_continue, update_training_progress!,
    current_device, gradient_backend, host_metrics, requires_fixed_shapes, run_update,
    device_number, training_progress, free_device_batch!, supports_compiled_ppo_epoch,
    run_ppo_epoch!
import ..DrillLogging: increment_step!, log_metrics!, log_stats
const _Drill = parentmodule(@__MODULE__)
const on_rollout_start = _Drill.on_rollout_start
const on_rollout_end = _Drill.on_rollout_end
const on_update_end = _Drill.on_update_end

function train_step!(cache::RLCache{<:Any, <:PPO}, alg::PPO)
    env = cache.prob.env
    n_steps = alg.n_steps
    n_envs = number_of_envs(env)

    if !_callbacks_continue(cache.callbacks, on_rollout_start, cache)
        cache.retcode = ReturnCode.Terminated
        return cache
    end

    fps, success = @timeit cache.timer "collect_rollout" collect_rollout!(
        cache.buffer,
        cache,
        alg,
        env;
        callbacks = cache.callbacks,
    )
    if !success
        cache.retcode = ReturnCode.Terminated
        return cache
    end
    prepare_rollout!(cache.buffer, alg)
    add_steps!(cache, n_steps * n_envs)
    increment_step!(cache.logger, n_steps * n_envs)
    log_stats(env, cache.logger)
    _record_stat!(cache, :fps, Float32(fps))
    lr = update_learning_rate!(cache, alg)
    _record_stat!(cache, :learning_rates, lr)
    params = loss_parameters(alg, training_progress(cache), cache.stats)
    for (name, value) in pairs(params)
        _record_stat!(cache, _LOSS_PARAMETER_NAMES[name].stat, value)
    end

    if !_callbacks_continue(cache.callbacks, on_rollout_end, cache)
        cache.retcode = ReturnCode.Terminated
        return cache
    end

    metrics, last_kl = @timeit cache.timer "update" _ppo_epochs!(cache, alg, params)

    explained_variance = _explained_variance(cache.buffer.values, cache.buffer.returns)
    _record_stat!(cache, :explained_variances, Float32(explained_variance))

    log_dict = Dict{String, Any}(
        "env/fps" => fps,
        "train/explained_variance" => explained_variance,
        "train/learning_rate" => lr,
    )
    for (name, value) in pairs(params)
        log_dict["train/$(_LOSS_PARAMETER_NAMES[name].log)"] = value
    end
    showvalues = Tuple{String, Any}[("explained_variance", explained_variance)]
    if isempty(metrics.loss)
        _record_stat!(cache, :approx_kl_divs, last_kl)
        log_dict["train/approx_kl_div"] = last_kl
        push!(showvalues, ("approx_kl_div", last_kl))
    else
        means = map(mean, metrics)
        _record_stat!(cache, :entropy_losses, means.entropy_loss)
        _record_stat!(cache, :policy_losses, means.policy_loss)
        _record_stat!(cache, :value_losses, means.value_loss)
        _record_stat!(cache, :approx_kl_divs, means.approx_kl_div)
        _record_stat!(cache, :clip_fractions, means.clip_fraction)
        _record_stat!(cache, :losses, means.loss)
        _record_stat!(cache, :grad_norms, means.grad_norm)
        for name in keys(means)
            log_dict["train/$(name)"] = means[name]
        end
        append!(
            showvalues,
            [
                ("entropy_loss", means.entropy_loss),
                ("policy_loss", means.policy_loss),
                ("value_loss", means.value_loss),
                ("approx_kl_div", means.approx_kl_div),
                ("clip_fraction", means.clip_fraction),
                ("loss", means.loss),
                ("grad_norm", means.grad_norm),
            ],
        )
    end
    ps = parameters(cache)
    if ps isa NamedTuple && haskey(ps, :log_std)
        log_dict["train/std"] = mean(exp.(Array(ps.log_std)))
    end
    log_metrics!(cache.logger, log_dict)
    push!(showvalues, ("fps", fps), ("learning_rate", lr))
    for (name, value) in pairs(params)
        push!(showvalues, (_LOSS_PARAMETER_NAMES[name].log, value))
    end

    if !_callbacks_continue(cache.callbacks, on_update_end, cache)
        cache.retcode = ReturnCode.Terminated
        return cache
    end

    update_training_progress!(cache, n_steps * n_envs; showvalues)
    return _mark_complete!(cache)
end

# The stats key and log name of each value in `loss_parameters`
const _LOSS_PARAMETER_NAMES = (
    ent_coef = (stat = :entropy_coefficients, log = "entropy_coefficient"),
    clip_range = (stat = :clip_ranges, log = "clip_range"),
    clip_range_vf = (stat = :clip_ranges_vf, log = "clip_range_vf"),
)

# Fraction of the return variance explained by the value estimates; `NaN32` when the
# returns are constant.
function _explained_variance(values, returns)
    var_y = var(returns)
    return iszero(var_y) ? NaN32 : 1 - var(values .- returns) / var_y
end

# The PPO epoch loop: one pure `ppo_update` per minibatch with the loss parameters
# `params`. Returns the per-minibatch
# metrics of the kept updates as host vectors, and the approximate KL divergence of the
# last evaluated minibatch (`NaN32` if no minibatch ran).
function _ppo_epochs!(cache::RLCache, alg::PPO, params)
    buffer = cache.buffer
    dev = current_device(parameters(cache))
    train_actions = prepare_training_actions(buffer.actions, action_space(buffer), dev)
    ad = gradient_backend(dev, cache.ad_type)
    params = map(x -> device_number(dev, x), params)
    kl_threshold = target_kl(alg)
    names = (:loss, :policy_loss, :value_loss, :entropy_loss, :approx_kl_div, :clip_fraction, :grad_norm)
    history = NamedTuple{names}(ntuple(_ -> Float32[], length(names)))
    learner = cache.learner
    n_mb = length(buffer) ÷ alg.batch_size
    if supports_compiled_ppo_epoch(dev) && isnothing(kl_threshold) && n_mb > 1
        last_kl = NaN32
        for epoch in 1:alg.epochs
            host_epoch = _gather_ppo_epoch(
                buffer.observations, train_actions, buffer.advantages,
                buffer.returns, buffer.logprobs, buffer.values,
                alg.batch_size, n_mb, cache.rng,
            )
            epoch_data = dev(host_epoch)
            learner, metrics = run_ppo_epoch!(dev, cache, alg, cache.model, learner, epoch_data, ad, params)
            free_device_batch!(dev, epoch_data)
            metrics = host_metrics(metrics)
            isfinite(metrics.loss) || error("PPO loss is not finite (epoch $epoch): $(metrics.loss)")
            last_kl = Float32(metrics.approx_kl_div)
            for _ in 1:n_mb
                add_gradient_update!(cache)
            end
            foreach(n -> push!(history[n], metrics[n]), names)
        end
        cache.learner = learner
        return history, last_kl
    end

    data_loader = DataLoader(
        (buffer.observations, train_actions, buffer.advantages, buffer.returns, buffer.logprobs, buffer.values);
        batchsize = alg.batch_size,
        shuffle = true,
        partial = !requires_fixed_shapes(dev),
        rng = cache.rng,
    )
    # The update may reuse the learner's memory. `backup` holds the state before each
    # minibatch, to fall back to when the KL early stop rejects the step.
    backup = isnothing(kl_threshold) ? nothing : deepcopy(learner)
    use_cpu_fast = _supports_cpu_fast_update(dev, ad)
    cpu_ws = use_cpu_fast ? get!(_OptGradWorkspace, cache.workspace, :cpu_update_state)::_OptGradWorkspace : nothing
    last_kl = NaN32
    for epoch in 1:alg.epochs
        stop = false
        for batch in dev(data_loader)
            isnothing(backup) || _copy_learner_state!(backup, learner)
            learner, metrics = if use_cpu_fast
                _ppo_update_cpu!(cpu_ws, alg, cache.model, learner, batch, ad, params)
            else
                run_update(dev, cache, ppo_update, alg, cache.model, learner, batch, ad, params)
            end
            free_device_batch!(dev, batch)
            metrics = host_metrics(metrics)
            isfinite(metrics.loss) || error("PPO loss is not finite (epoch $epoch): $(metrics.loss)")
            last_kl = Float32(metrics.approx_kl_div)
            if !isnothing(kl_threshold) && metrics.approx_kl_div > 1.5f0 * kl_threshold
                learner = backup
                stop = true
                break
            end
            add_gradient_update!(cache)
            foreach(n -> push!(history[n], metrics[n]), names)
        end
        stop && break
    end
    cache.learner = learner
    return history, last_kl
end

# Copy the numeric state of `src` into `dest`, a learner with the same structure: arrays
# in place, and the optimizer states of every `Optimisers.Leaf`.
function _copy_learner_state!(dest, src)
    _copy_state!(dest, src)
    return dest
end

function _copy_state!(dest::AbstractArray{<:Number}, src::AbstractArray{<:Number})
    copyto!(dest, src)
    return nothing
end
function _copy_state!(dest::Optimisers.Leaf, src::Optimisers.Leaf)
    dest.state = _copied_state(dest.state, src.state)
    dest.frozen = src.frozen
    return nothing
end
function _copy_state!(dest, src)
    Functors.isleaf(dest) && return nothing
    foreach(_copy_state!, Functors.children(dest), Functors.children(src))
    return nothing
end

# Optimizer state with the values of `src`: arrays of `dest` hold the copy, immutable
# numbers come from `src`, and mutable (device) numbers are copied, because updates can
# write into them.
_copied_state(dest::AbstractArray{<:Number}, src::AbstractArray{<:Number}) = copyto!(dest, src)
_copied_state(dest::Union{Tuple, NamedTuple}, src::Union{Tuple, NamedTuple}) = map(_copied_state, dest, src)
_copied_state(::Number, src::Number) = ismutable(src) ? copy(src) : src
_copied_state(dest, src) = src
