# Learner state and update functions.
#
# An update takes the algorithm, the model, a learner state and a batch, and returns the
# updated learner state plus a NamedTuple of scalar metrics. It does not touch RLCache or
# any global state, so the same function runs eagerly on the CPU or compiled by a backend.
# Like `Optimisers.update!`, an update may reuse the memory of the learner it is given:
# callers use only the returned learner afterwards.

"""
    value_and_gradient(ad, f, x, args...) -> (loss, aux, grad)

Differentiate `f(x, args...) -> (loss, aux)` with respect to `x` using the AD backend
`ad`; `args` are constants. `aux` is returned unchanged and is not differentiated. Methods
live in package extensions: load Enzyme for `AutoEnzyme()` or Zygote for `AutoZygote()`.
"""
function value_and_gradient(ad, f, x, args...)
    throw(
        ArgumentError(
            "No gradient method for $(typeof(ad)). Load the AD package first, e.g. `using Enzyme` for AutoEnzyme() or `using Zygote` for AutoZygote().",
        ),
    )
end

"""
    make_gradient_buffer(ad, x)

Allocate a gradient buffer compatible with `x` for `value_and_gradient!`, or `nothing`
when `ad` does not use pre-allocated gradient buffers.
"""
make_gradient_buffer(ad, x) = nothing

"""
    zero_gradient_buffer!(dx) -> dx

Zero every array leaf inside `dx` in place.
"""
function zero_gradient_buffer!(dx::AbstractArray)
    fill!(dx, zero(eltype(dx)))
    return dx
end
function zero_gradient_buffer!(dx::Union{Tuple, NamedTuple})
    foreach(zero_gradient_buffer!, dx)
    return dx
end
zero_gradient_buffer!(::Nothing) = nothing
function zero_gradient_buffer!(dx)
    Functors.isleaf(dx) || foreach(zero_gradient_buffer!, Functors.children(dx))
    return dx
end

"""
    value_and_gradient!(dx, ad, f, x, args...) -> (loss, aux, grad)

Like [`value_and_gradient`](@ref), reusing `dx` as the gradient buffer when `ad`
supports in-place gradient accumulation. Falls back to `value_and_gradient` otherwise.
"""
function value_and_gradient!(dx, ad, f::F, x, args...) where {F}
    return value_and_gradient(ad, f, x, args...)
end

_array_leaves(x) = filter(l -> l isa AbstractArray, fleaves(x))

"""
    global_norm(grads)

The L2 norm of all arrays in a nested gradient structure.
"""
function global_norm(grads)
    leaves = _array_leaves(grads)
    isempty(leaves) && return 0.0f0
    return sqrt(sum(l -> sum(abs2, l), leaves))
end

"""
    clip_by_global_norm!(grads, max_norm, norm) -> grads

Scale `grads` in place so that their global norm is at most `max_norm`, as in PyTorch's
`clip_grad_norm_`.
"""
function clip_by_global_norm!(grads, max_norm, norm)
    scale = min(one(norm), max_norm / (norm + oftype(norm, 1.0e-6)))
    foreach(g -> g .*= scale, _array_leaves(grads))
    return grads
end

"""
    AbstractLearner

Immutable training state of an algorithm: parameters, model states and optimizer states.
Use [`parameters`](@ref) and [`states`](@ref) for the full model parameters and states.
"""
abstract type AbstractLearner end

# ------------------------------------------------------------
# PPO
# ------------------------------------------------------------

"""
    PPOLearner

Learner state for PPO: model parameters `ps`, model states `st` and optimizer state.
"""
struct PPOLearner{P, S, O} <: AbstractLearner
    ps::P
    st::S
    opt_state::O
end

"""
    prepare_optimizer(device, rule)

The optimizer rule to use for parameters on `device`. Compiled backends may need their
hyperparameters stored as device numbers; the default returns `rule` unchanged.
"""
prepare_optimizer(device, rule) = rule

"""
    init_learner(alg, model, ps, st; rng, device = identity) -> AbstractLearner

The initial learner state for `alg`, with optimizer states set up for `ps`. `ps` and `st`
must already be on `device`, which is used for any other arrays the learner creates.
"""
function init_learner(alg::PPO, model, ps, st; rng::AbstractRNG = default_rng(), device = identity)
    rule = prepare_optimizer(device, make_optimizer(alg))
    return PPOLearner(ps, st, Optimisers.setup(rule, ps))
end

parameters(learner::PPOLearner) = learner.ps
states(learner::PPOLearner) = learner.st
with_states(learner::PPOLearner, st) = PPOLearner(learner.ps, st, learner.opt_state)

"""
    set_learning_rate(learner, eta) -> learner

A copy of `learner` with the learning rate of every optimizer state set to `eta`.
`learner` is unchanged. See [`adjust_learning_rate!`](@ref) for the in-place version.
"""
function set_learning_rate(learner::PPOLearner, eta::Real)
    return adjust_learning_rate!(PPOLearner(learner.ps, learner.st, deepcopy(learner.opt_state)), eta)
end

"""
    adjust_learning_rate!(learner, eta) -> learner

Set the learning rate of every optimizer state in `learner` to `eta`, in place. See
[`set_learning_rate`](@ref) for a version that leaves `learner` unchanged.
"""
function adjust_learning_rate!(learner::PPOLearner, eta::Real)
    Optimisers.adjust!(learner.opt_state, eta)
    return learner
end

"""
    ppo_update(alg::PPO, model, learner::PPOLearner, batch, ad,
        params = loss_parameters(alg, 0)) -> (learner, metrics)

One PPO gradient step on a minibatch. The returned learner may share memory with
`learner`, which must not be used afterwards ; `batch = (observations, actions, advantages,
returns, old_logprobs, old_values)`: advantage normalization, loss, gradient, global norm
clipping and optimizer step. `params` holds the scheduled values the loss uses, see
[`loss_parameters`](@ref).
"""
function ppo_update(alg::PPO, model, learner::PPOLearner, batch, ad, params = loss_parameters(alg, 0))
    observations, actions, advantages, returns, old_logprobs, old_values = batch
    data = (
        observations, actions, maybe_normalize(advantages, alg.advantage_strategy),
        returns, old_logprobs, old_values,
    )
    loss, (new_st, stats), grads = value_and_gradient(ad, _ppo_loss, learner.ps, alg, model, learner.st, data, params)
    grad_norm = global_norm(grads)
    clip_by_global_norm!(grads, alg.max_grad_norm, grad_norm)
    opt_state, ps = Optimisers.update!(learner.opt_state, learner.ps, grads)
    metrics = (;
        loss,
        policy_loss = stats.policy_loss,
        value_loss = stats.value_loss,
        entropy_loss = stats.entropy_loss,
        approx_kl_div = stats.approx_kl_div,
        clip_fraction = stats.clip_fraction,
        grad_norm,
    )
    return PPOLearner(ps, new_st, opt_state), metrics
end

function _ppo_loss(ps, alg, model, st, data, params)
    loss, new_st, stats = alg(model, ps, st, data, params)
    return loss, (new_st, stats)
end

# ------------------------------------------------------------
# SAC
# ------------------------------------------------------------

"""
    SACLearner

Learner state for SAC: actor and critic parameters and states, target critic parameters
and states, the log entropy coefficient, their optimizer states, and the RNG used for
action sampling during updates.
"""
struct SACLearner{AP, AS, CP, CS, TP, TS, E, AO, CO, EO, R} <: AbstractLearner
    actor_ps::AP
    actor_st::AS
    critic_ps::CP
    critic_st::CS
    target_ps::TP
    target_st::TS
    log_ent_coef::E
    actor_opt::AO
    critic_opt::CO
    ent_opt::EO
    rng::R
end

# Device transfer (fmap) moves the arrays and optimizer states but keeps the RNG object.
function Functors.functor(::Type{<:SACLearner}, l)
    children = (;
        l.actor_ps, l.actor_st, l.critic_ps, l.critic_st, l.target_ps, l.target_st,
        l.log_ent_coef, l.actor_opt, l.critic_opt, l.ent_opt,
    )
    rebuild = c -> SACLearner(
        c.actor_ps, c.actor_st, c.critic_ps, c.critic_st, c.target_ps, c.target_st,
        c.log_ent_coef, c.actor_opt, c.critic_opt, c.ent_opt, l.rng,
    )
    return children, rebuild
end

function init_learner(alg::SAC, model, ps, st; rng::AbstractRNG = default_rng(), device = identity)
    actor_ps = select_actor_parameters(model, ps)
    critic_ps = select_critic_parameters(model, ps)
    log_ent_coef = device(init_entropy_coefficient(alg.ent_coef))
    opt = prepare_optimizer(device, make_optimizer(alg))
    return SACLearner(
        actor_ps,
        select_actor_states(model, st),
        critic_ps,
        select_critic_states(model, st),
        fmap(copy, critic_ps),
        select_critic_states(model, st),
        log_ent_coef,
        Optimisers.setup(opt, actor_ps),
        Optimisers.setup(opt, critic_ps),
        Optimisers.setup(opt, log_ent_coef),
        rng,
    )
end

parameters(learner::SACLearner) = merge_actor_critic_parameters(learner.actor_ps, learner.critic_ps)
states(learner::SACLearner) = merge_actor_critic_states(learner.actor_st, learner.critic_st)

function with_states(learner::SACLearner, st)
    actor_st = project_namedtuple(st, learner.actor_st)
    critic_st = project_namedtuple(st, learner.critic_st)
    return SACLearner(
        learner.actor_ps, actor_st, learner.critic_ps, critic_st, learner.target_ps,
        learner.target_st, learner.log_ent_coef, learner.actor_opt, learner.critic_opt,
        learner.ent_opt, learner.rng,
    )
end

# `sum` over the one-element array instead of `first`, which compiled backends cannot trace
entropy_coefficient(learner::SACLearner) = exp(sum(learner.log_ent_coef.log_ent_coef))

function set_learning_rate(learner::SACLearner, eta::Real)
    actor_opt, critic_opt, ent_opt = deepcopy((learner.actor_opt, learner.critic_opt, learner.ent_opt))
    copied = SACLearner(
        learner.actor_ps, learner.actor_st, learner.critic_ps, learner.critic_st,
        learner.target_ps, learner.target_st, learner.log_ent_coef, actor_opt, critic_opt,
        ent_opt, learner.rng,
    )
    return adjust_learning_rate!(copied, eta)
end

function adjust_learning_rate!(learner::SACLearner, eta::Real)
    Optimisers.adjust!(learner.actor_opt, eta)
    Optimisers.adjust!(learner.critic_opt, eta)
    Optimisers.adjust!(learner.ent_opt, eta)
    return learner
end

_learns_entropy(::AutoEntropyCoefficient) = true
_learns_entropy(::FixedEntropyCoefficient) = false

"""
    polyak!(target, source, tau) -> target

Move every array in `target` towards the matching array in `source`, in place:
`target = (1 - tau) * target + tau * source`.
"""
function polyak!(target, source, tau)
    foreach(_array_leaves(target), _array_leaves(source)) do t, s
        t .= (1 - tau) .* t .+ tau .* s
    end
    return target
end

"""
    sac_update(alg::SAC, model, learner::SACLearner, batch, ad, target_entropy, update_target::Val)
        -> (learner, metrics)

One SAC gradient step. The returned learner may share memory with `learner`, which must
not be used afterwards. The step computes target Q values, critic step, actor step, entropy coefficient
step (from the actor's log-probabilities), and a Polyak update of the target critic when
`update_target` is `Val(true)`. The entropy coefficient used for the target and the actor
loss is the one from before this step.
"""
function sac_update(alg::SAC, model, learner::SACLearner, batch, ad, target_entropy, ::Val{update_target}) where {update_target}
    rng = learner.rng
    ent_coef = entropy_coefficient(learner)
    full_ps = parameters(learner)
    full_st = states(learner)

    target_q_values = compute_target_q_values(
        alg,
        model,
        full_ps,
        full_st,
        (
            next_observations = batch.next_observations,
            terminated = batch.terminated,
            log_ent_coef = learner.log_ent_coef,
            rewards = batch.rewards,
            target_ps = learner.target_ps,
            target_st = learner.target_st,
        );
        rng,
    )

    critic_data = (; batch.observations, batch.actions, target_q_values)
    critic_loss, (critic_st, critic_stats), critic_grad = value_and_gradient(
        ad, _sac_critic_loss, learner.critic_ps, alg, model, learner.critic_st, critic_data,
    )
    critic_grad_norm = global_norm(critic_grad)
    critic_opt, critic_ps = Optimisers.update!(learner.critic_opt, learner.critic_ps, critic_grad)

    actor_data = (; batch.observations, ent_coef)
    actor_loss, (actor_st, log_probs), actor_grad = value_and_gradient(
        ad, _sac_actor_loss, learner.actor_ps,
        alg, model, learner.actor_st, critic_ps, critic_st, actor_data, rng,
    )
    actor_grad_norm = global_norm(actor_grad)
    actor_opt, actor_ps = Optimisers.update!(learner.actor_opt, learner.actor_ps, actor_grad)

    log_ent_coef, ent_opt, entropy_loss = _entropy_step(alg.ent_coef, learner, log_probs, target_entropy, ad)

    target_ps, target_st = if update_target
        polyak!(learner.target_ps, critic_ps, alg.tau), critic_st
    else
        learner.target_ps, learner.target_st
    end

    new_learner = SACLearner(
        actor_ps, actor_st, critic_ps, critic_st, target_ps, target_st, log_ent_coef,
        actor_opt, critic_opt, ent_opt, rng,
    )
    metrics = (;
        actor_loss,
        critic_loss,
        entropy_loss,
        mean_q_values = critic_stats.mean_q_values,
        entropy_coefficient = ent_coef,
        grad_norm = sqrt(critic_grad_norm^2 + actor_grad_norm^2),
    )
    return new_learner, metrics
end

function _sac_critic_loss(critic_ps, alg, model, critic_st, data)
    loss, new_st, stats = sac_critic_loss(alg, model, critic_ps, critic_st, data)
    return loss, (new_st, stats)
end

function _sac_actor_loss(actor_ps, alg, model, actor_st, critic_ps, critic_st, data, rng)
    loss, new_st, log_probs = sac_actor_loss(alg, model, actor_ps, actor_st, critic_ps, critic_st, data; rng)
    return loss, (new_st, log_probs)
end

_entropy_loss(p, c) = (-(sum(p.log_ent_coef) * c), nothing)

function _entropy_step(ent::AbstractEntropyCoefficient, learner::SACLearner, log_probs, target_entropy, ad)
    if !_learns_entropy(ent)
        return learner.log_ent_coef, learner.ent_opt, zero(eltype(log_probs))
    end
    c = mean(log_probs .+ target_entropy)
    loss, _, grad = value_and_gradient(ad, _entropy_loss, learner.log_ent_coef, c)
    ent_opt, log_ent_coef = Optimisers.update!(learner.ent_opt, learner.log_ent_coef, grad)
    return log_ent_coef, ent_opt, loss
end

# ------------------------------------------------------------
# CPU workspace acceleration (gradient buffer reuse + fused Adam)
# ------------------------------------------------------------

struct _FusedAdamPlan{T <: Union{Float32, Float64}}
    ps::Vector{Vector{T}}
    ms::Vector{Vector{T}}
    vs::Vector{Vector{T}}
    gs::Vector{Vector{T}}
    leaves::Vector{Optimisers.Leaf}
end

mutable struct _OptGradWorkspace
    grad_buf::Any
    adam_plan::Any
    cached_ps::Any
    cached_opt::Any
end
_OptGradWorkspace() = _OptGradWorkspace(nothing, nothing, nothing, nothing)

mutable struct _SACCPUWorkspace
    critic::_OptGradWorkspace
    actor::_OptGradWorkspace
    ent::_OptGradWorkspace
end
_SACCPUWorkspace() = _SACCPUWorkspace(_OptGradWorkspace(), _OptGradWorkspace(), _OptGradWorkspace())

_supports_cpu_fast_update(::CPUDevice, ::AutoEnzyme) = true
_supports_cpu_fast_update(::Any, ::Any) = false

function _collect_adam_leaves!(
        ps_vec::Vector{Vector{T}}, ms_vec::Vector{Vector{T}},
        vs_vec::Vector{Vector{T}}, gs_vec::Vector{Vector{T}},
        leaves::Vector{Optimisers.Leaf}, seen::IdSet{Any},
        opt::Optimisers.Leaf, p, g,
    ) where {T}
    opt.rule isa Optimisers.Adam || return false
    opt.frozen && return false
    p isa Array{T} || return false
    g isa Array{T} || return false
    state = opt.state
    state isa Tuple && length(state) == 3 || return false
    m_arr, v_arr, βt = state
    m_arr isa Array{T} || return false
    v_arr isa Array{T} || return false
    βt isa Tuple{T, T} || return false
    length(p) == length(m_arr) == length(v_arr) == length(g) || return false
    (p in seen || m_arr in seen || v_arr in seen || g in seen) && return false
    vp, vm, vv, vg = vec(p), vec(m_arr), vec(v_arr), vec(g)
    (vp isa Vector{T} && vm isa Vector{T} && vv isa Vector{T} && vg isa Vector{T}) || return false
    push!(seen, p)
    push!(seen, m_arr)
    push!(seen, v_arr)
    push!(seen, g)
    push!(ps_vec, vp)
    push!(ms_vec, vm)
    push!(vs_vec, vv)
    push!(gs_vec, vg)
    push!(leaves, opt)
    return true
end

function _collect_adam_leaves!(ps_vec, ms_vec, vs_vec, gs_vec, leaves, seen, opt::NamedTuple, p::NamedTuple, g::NamedTuple)
    keys(opt) == keys(p) == keys(g) || return false
    for k in keys(opt)
        _collect_adam_leaves!(ps_vec, ms_vec, vs_vec, gs_vec, leaves, seen, opt[k], p[k], g[k]) || return false
    end
    return true
end

function _collect_adam_leaves!(ps_vec, ms_vec, vs_vec, gs_vec, leaves, seen, opt::Tuple, p::Tuple, g::Tuple)
    length(opt) == length(p) == length(g) || return false
    for i in eachindex(opt)
        _collect_adam_leaves!(ps_vec, ms_vec, vs_vec, gs_vec, leaves, seen, opt[i], p[i], g[i]) || return false
    end
    return true
end

function _collect_adam_leaves!(ps_vec, ms_vec, vs_vec, gs_vec, leaves, seen, ::Nothing, ::Any, ::Any)
    return true
end

function _collect_adam_leaves!(ps_vec, ms_vec, vs_vec, gs_vec, leaves, seen, opt, p, g)
    return false
end

function _first_array_eltype(x::AbstractArray)
    T = eltype(x)
    return (T === Float32 || T === Float64) ? T : nothing
end
function _first_array_eltype(x::Union{Tuple, NamedTuple})
    for v in values(x)
        T = _first_array_eltype(v)
        T === nothing || return T
    end
    return nothing
end
_first_array_eltype(::Any) = nothing

function _build_fused_adam_plan(opt_state, ps, gs)
    gs === nothing && return nothing
    T = _first_array_eltype(ps)
    T === nothing && return nothing
    ps_vec = Vector{T}[]
    ms_vec = Vector{T}[]
    vs_vec = Vector{T}[]
    gs_vec = Vector{T}[]
    leaves = Optimisers.Leaf[]
    seen = IdSet{Any}()
    ok = _collect_adam_leaves!(ps_vec, ms_vec, vs_vec, gs_vec, leaves, seen, opt_state, ps, gs)
    (ok && !isempty(leaves)) || return nothing
    return _FusedAdamPlan{T}(ps_vec, ms_vec, vs_vec, gs_vec, leaves)
end

function _refresh_workspace!(ws::_OptGradWorkspace, ad, ps, opt_state)
    if ws.grad_buf === nothing || typeof(ws.cached_ps) !== typeof(ps)
        ws.grad_buf = make_gradient_buffer(ad, ps)
        ws.adam_plan = _build_fused_adam_plan(opt_state, ps, ws.grad_buf)
    elseif ws.cached_ps !== ps || ws.cached_opt !== opt_state
        ws.adam_plan = _build_fused_adam_plan(opt_state, ps, ws.grad_buf)
    end
    ws.cached_ps = ps
    ws.cached_opt = opt_state
    return ws
end

function _fused_adam_norm(gs::Vector{Vector{T}}) where {T <: AbstractFloat}
    acc = zero(T)
    for g in gs
        s = zero(T)
        @simd for i in eachindex(g)
            @inbounds s += abs2(g[i])
        end
        acc += s
    end
    return sqrt(acc)
end

function _fused_adam_kernel!(
        p::Vector{T}, m::Vector{T}, v::Vector{T}, g::Vector{T},
        η::T, β1::T, β2::T, ϵ::T, βt1::T, βt2::T, gscale::T,
    ) where {T <: AbstractFloat}
    @assert length(p) == length(m) == length(v) == length(g)
    om_b1 = one(T) - β1
    om_b2 = one(T) - β2
    inv_bc1 = one(T) / (one(T) - βt1)
    inv_bc2 = one(T) / (one(T) - βt2)
    @inbounds @simd for i in eachindex(p, m, v, g)
        gi = g[i] * gscale
        mi = β1 * m[i] + om_b1 * gi
        vi = β2 * v[i] + om_b2 * gi * gi
        m[i] = mi
        v[i] = vi
        p[i] -= (mi * inv_bc1) / (sqrt(vi * inv_bc2) + ϵ) * η
    end
    return nothing
end

function _fused_adam_apply!(plan::_FusedAdamPlan{T}, gscale::T) where {T}
    ps = plan.ps
    ms = plan.ms
    vs = plan.vs
    gs = plan.gs
    leaves = plan.leaves
    for k in eachindex(leaves)
        leaf = leaves[k]
        leaf.frozen && continue
        rule = leaf.rule::Optimisers.Adam
        m_arr, v_arr, βt = leaf.state
        η = T(rule.eta)
        β1 = T(rule.beta[1])
        β2 = T(rule.beta[2])
        ϵ = T(rule.epsilon)
        βt1 = T(βt[1])
        βt2 = T(βt[2])
        _fused_adam_kernel!(ps[k], ms[k], vs[k], gs[k], η, β1, β2, ϵ, βt1, βt2, gscale)
        leaf.state = (m_arr, v_arr, (βt1 * β1, βt2 * β2))
    end
    return nothing
end

function _ppo_update_cpu!(
        ws::_OptGradWorkspace, alg::PPO, model, learner::PPOLearner, batch, ad,
        params = loss_parameters(alg, 0),
    )
    observations, actions, advantages, returns, old_logprobs, old_values = batch
    data = (
        observations, actions, maybe_normalize(advantages, alg.advantage_strategy),
        returns, old_logprobs, old_values,
    )
    _refresh_workspace!(ws, ad, learner.ps, learner.opt_state)
    loss, (new_st, stats), grads = value_and_gradient!(
        ws.grad_buf, ad, _ppo_loss, learner.ps, alg, model, learner.st, data, params,
    )
    plan = ws.adam_plan
    if plan isa _FusedAdamPlan
        T = eltype(plan.ps[1])
        grad_norm = _fused_adam_norm(plan.gs)
        gscale = min(one(T), T(alg.max_grad_norm) / (grad_norm + T(1.0e-6)))
        _fused_adam_apply!(plan, gscale)
        opt_state, ps = learner.opt_state, learner.ps
    else
        grad_norm = global_norm(grads)
        clip_by_global_norm!(grads, alg.max_grad_norm, grad_norm)
        opt_state, ps = Optimisers.update!(learner.opt_state, learner.ps, grads)
    end
    metrics = (;
        loss,
        policy_loss = stats.policy_loss,
        value_loss = stats.value_loss,
        entropy_loss = stats.entropy_loss,
        approx_kl_div = stats.approx_kl_div,
        clip_fraction = stats.clip_fraction,
        grad_norm,
    )
    return PPOLearner(ps, new_st, opt_state), metrics
end

function _sac_update_cpu!(
        ws::_SACCPUWorkspace, alg::SAC, model, learner::SACLearner, batch, ad,
        target_entropy, ::Val{update_target},
    ) where {update_target}
    rng = learner.rng
    ent_coef = entropy_coefficient(learner)
    full_ps = parameters(learner)
    full_st = states(learner)

    target_q_values = compute_target_q_values(
        alg,
        model,
        full_ps,
        full_st,
        (
            next_observations = batch.next_observations,
            terminated = batch.terminated,
            log_ent_coef = learner.log_ent_coef,
            rewards = batch.rewards,
            target_ps = learner.target_ps,
            target_st = learner.target_st,
        );
        rng,
    )

    critic_data = (; batch.observations, batch.actions, target_q_values)
    _refresh_workspace!(ws.critic, ad, learner.critic_ps, learner.critic_opt)
    critic_loss, (critic_st, critic_stats), critic_grad = value_and_gradient!(
        ws.critic.grad_buf, ad, _sac_critic_loss, learner.critic_ps, alg, model, learner.critic_st, critic_data,
    )
    c_plan = ws.critic.adam_plan
    if c_plan isa _FusedAdamPlan
        T = eltype(c_plan.ps[1])
        critic_grad_norm = _fused_adam_norm(c_plan.gs)
        _fused_adam_apply!(c_plan, one(T))
        critic_opt, critic_ps = learner.critic_opt, learner.critic_ps
    else
        critic_grad_norm = global_norm(critic_grad)
        critic_opt, critic_ps = Optimisers.update!(learner.critic_opt, learner.critic_ps, critic_grad)
    end

    actor_data = (; batch.observations, ent_coef)
    _refresh_workspace!(ws.actor, ad, learner.actor_ps, learner.actor_opt)
    actor_loss, (actor_st, log_probs), actor_grad = value_and_gradient!(
        ws.actor.grad_buf, ad, _sac_actor_loss, learner.actor_ps,
        alg, model, learner.actor_st, critic_ps, critic_st, actor_data, rng,
    )
    a_plan = ws.actor.adam_plan
    if a_plan isa _FusedAdamPlan
        T = eltype(a_plan.ps[1])
        actor_grad_norm = _fused_adam_norm(a_plan.gs)
        _fused_adam_apply!(a_plan, one(T))
        actor_opt, actor_ps = learner.actor_opt, learner.actor_ps
    else
        actor_grad_norm = global_norm(actor_grad)
        actor_opt, actor_ps = Optimisers.update!(learner.actor_opt, learner.actor_ps, actor_grad)
    end

    log_ent_coef, ent_opt, entropy_loss = _entropy_step_cpu!(ws.ent, alg.ent_coef, learner, log_probs, target_entropy, ad)

    target_ps, target_st = if update_target
        polyak!(learner.target_ps, critic_ps, alg.tau), critic_st
    else
        learner.target_ps, learner.target_st
    end

    new_learner = SACLearner(
        actor_ps, actor_st, critic_ps, critic_st, target_ps, target_st, log_ent_coef,
        actor_opt, critic_opt, ent_opt, rng,
    )
    metrics = (;
        actor_loss,
        critic_loss,
        entropy_loss,
        mean_q_values = critic_stats.mean_q_values,
        entropy_coefficient = ent_coef,
        grad_norm = sqrt(critic_grad_norm^2 + actor_grad_norm^2),
    )
    return new_learner, metrics
end

function _entropy_step_cpu!(ws::_OptGradWorkspace, ent::AbstractEntropyCoefficient, learner::SACLearner, log_probs, target_entropy, ad)
    if !_learns_entropy(ent)
        return learner.log_ent_coef, learner.ent_opt, zero(eltype(log_probs))
    end
    c = mean(log_probs .+ target_entropy)
    _refresh_workspace!(ws, ad, learner.log_ent_coef, learner.ent_opt)
    loss, _, grad = value_and_gradient!(ws.grad_buf, ad, _entropy_loss, learner.log_ent_coef, c)
    e_plan = ws.adam_plan
    if e_plan isa _FusedAdamPlan
        T = eltype(e_plan.ps[1])
        _fused_adam_apply!(e_plan, one(T))
        return learner.log_ent_coef, learner.ent_opt, loss
    end
    ent_opt, log_ent_coef = Optimisers.update!(learner.ent_opt, learner.log_ent_coef, grad)
    return log_ent_coef, ent_opt, loss
end
