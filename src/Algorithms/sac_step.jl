using SciMLBase: ReturnCode
using Statistics: mean
using TimerOutputs: @timeit

import DrillInterface: action_space, number_of_envs

import ..Solve: RLCache, collect_rollout!, add_steps!, add_gradient_update!,
    _record_stat!, _mark_complete!, _callbacks_continue, update_training_progress!,
    latest_stat, gradient_backend, host_metrics, run_update, training_progress
import ..DrillLogging: increment_step!, log_metrics!, log_scalar!, log_stats, set_step!
import ..Buffers: get_data_loader
const _Drill = parentmodule(@__MODULE__)
const on_rollout_start = _Drill.on_rollout_start
const on_rollout_end = _Drill.on_rollout_end
const on_update_end = _Drill.on_update_end

function train_step!(cache::RLCache{<:Any, <:SAC}, alg::SAC)
    env = cache.prob.env
    n_envs = number_of_envs(env)
    cache.workspace[:sac_iteration] = get(cache.workspace, :sac_iteration, 0) + 1
    n_steps = get(cache.workspace, :next_collect_steps, alg.train_freq)
    use_random_actions = cache.workspace[:sac_iteration] == 1 && alg.start_steps > 0

    if !_callbacks_continue(cache.callbacks, on_rollout_start, cache)
        cache.retcode = ReturnCode.Terminated
        return cache
    end
    fps, success = @timeit cache.timer "collect_rollout" collect_rollout!(
        cache.buffer,
        cache,
        alg,
        env,
        n_steps;
        callbacks = cache.callbacks,
        use_random_actions,
    )
    if !success
        cache.retcode = ReturnCode.Terminated
        return cache
    end
    add_steps!(cache, n_steps * n_envs)
    increment_step!(cache.logger, n_steps * n_envs)
    cache.workspace[:next_collect_steps] = alg.train_freq
    _record_stat!(cache, :fps, Float32(fps))
    log_scalar!(cache.logger, "env/fps", fps)
    log_stats(env, cache.logger)

    if !_callbacks_continue(cache.callbacks, on_rollout_end, cache)
        cache.retcode = ReturnCode.Terminated
        return cache
    end

    n_updates = get_gradient_steps(alg, alg.train_freq, n_envs)
    lr = update_learning_rate!(cache, alg)
    _update_entropy_coefficient!(cache, alg.ent_coef)
    train_metrics = Dict{String, Any}()
    if length(cache.buffer) > 0 && n_updates > 0
        n_done = @timeit cache.timer "update" _sac_updates!(cache, alg, n_updates, lr)
        _sac_train_metrics!(train_metrics, cache, alg, n_done, lr)
    end
    set_step!(cache.logger, cache.steps_taken)
    train_metrics["train/total_steps"] = cache.steps_taken
    log_metrics!(cache.logger, train_metrics)

    if !_callbacks_continue(cache.callbacks, on_update_end, cache)
        cache.retcode = ReturnCode.Terminated
        return cache
    end

    showvalues = [
        ("fps", fps),
        ("actor_loss", latest_stat(cache, :actor_losses)),
        ("critic_loss", latest_stat(cache, :critic_losses)),
        ("entropy_loss", latest_stat(cache, :entropy_losses)),
        ("mean_q_values", latest_stat(cache, :q_values)),
        ("entropy_coefficient", latest_stat(cache, :entropy_coefficients)),
        ("grad_norm", latest_stat(cache, :grad_norms)),
        ("learning_rate", lr),
    ]
    filter!(pair -> last(pair) !== nothing, showvalues)
    update_training_progress!(cache, n_steps * n_envs; showvalues)
    return _mark_complete!(cache)
end

# Set a scheduled fixed entropy coefficient in the learner, for the coming updates. The
# value used is recorded per update in `cache.stats[:entropy_coefficients]`.
_update_entropy_coefficient!(cache::RLCache, ::AbstractEntropyCoefficient) = nothing
function _update_entropy_coefficient!(cache::RLCache, ent_coef::FixedEntropyCoefficient)
    is_constant(ent_coef.coef) && return nothing
    log_ent_coef = cache.learner.log_ent_coef.log_ent_coef
    coef = schedule_value(ent_coef.coef, training_progress(cache), cache.stats)
    copyto!(log_ent_coef, [log(eltype(log_ent_coef)(coef))])
    return nothing
end

function _sac_updates!(cache::RLCache, alg::SAC, n_updates::Int, lr)
    data_loader = get_data_loader(cache.buffer, alg.batch_size, n_updates, false, false, cache.rng)
    dev = cache.device
    ad = gradient_backend(dev, cache.ad_type)
    target_entropy = get_target_entropy(alg.ent_coef, action_space(cache.buffer))
    use_cpu_fast = _supports_cpu_fast_update(dev, ad)
    cpu_ws = use_cpu_fast ? get!(_SACCPUWorkspace, cache.workspace, :cpu_update_state)::_SACCPUWorkspace : nothing
    learner = cache.learner
    n_done = 0
    for batch in dev(data_loader)
        update_target = Val((cache.gradient_updates + 1) % alg.target_update_interval == 0)
        learner, metrics = if use_cpu_fast
            _sac_update_cpu!(cpu_ws, alg, cache.model, learner, batch, ad, target_entropy, update_target)
        else
            run_update(dev, cache, sac_update, alg, cache.model, learner, batch, ad, target_entropy, update_target)
        end
        add_gradient_update!(cache)
        metrics = host_metrics(metrics)
        isfinite(metrics.critic_loss) || error("SAC critic loss is not finite: $(metrics.critic_loss)")
        if alg.ent_coef isa AutoEntropyCoefficient
            _record_stat!(cache, :entropy_losses, metrics.entropy_loss)
        end
        _record_stat!(cache, :critic_losses, metrics.critic_loss)
        _record_stat!(cache, :actor_losses, metrics.actor_loss)
        _record_stat!(cache, :q_values, metrics.mean_q_values)
        _record_stat!(cache, :entropy_coefficients, metrics.entropy_coefficient)
        _record_stat!(cache, :learning_rates, lr)
        _record_stat!(cache, :grad_norms, metrics.grad_norm)
        n_done += 1
    end
    cache.learner = learner
    return n_done
end

const _sac_logged_stats = (
    "train/actor_loss" => :actor_losses,
    "train/critic_loss" => :critic_losses,
    "train/mean_q_values" => :q_values,
    "train/entropy_coefficient" => :entropy_coefficients,
    "train/grad_norm" => :grad_norms,
)

# Means over the last `n_done` gradient updates.
function _sac_train_metrics!(metrics::AbstractDict, cache::RLCache, alg::SAC, n_done::Int, lr)
    n_done > 0 || return metrics
    _mean_last(key) = mean(@view cache.stats[key][(end - n_done + 1):end])
    for (name, key) in _sac_logged_stats
        metrics[name] = _mean_last(key)
    end
    if alg.ent_coef isa AutoEntropyCoefficient
        metrics["train/entropy_loss"] = _mean_last(:entropy_losses)
    end
    metrics["train/learning_rate"] = lr
    return metrics
end
