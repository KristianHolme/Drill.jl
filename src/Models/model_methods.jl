# High-level actor-critic layer methods

function predict_actions(model::ContinuousActorCriticModel{<:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any}, obs::AbstractArray, ps, st; deterministic::Bool = false, rng::AbstractRNG = default_rng())
    actor_feats, st = actor_features(model, obs, ps, st)
    action_means, st = get_actions_from_features(model, actor_feats, ps, st)
    d = _distribution_type(model)
    if deterministic
        actions = mode(d, action_means)
    else
        actions = rand(rng, d, action_means, ps.log_std)
    end
    return actions, st
end

function predict_actions(model::DiscreteActorCriticModel, obs::AbstractArray, ps, st; deterministic::Bool = false, rng::AbstractRNG = default_rng())
    actor_feats, st = actor_features(model, obs, ps, st)
    action_logits, st = get_actions_from_features(model, actor_feats, ps, st)
    probs = Lux.softmax(action_logits)
    d = BatchedCategorical()
    if deterministic
        actions_onehot = mode(d, probs)
    else
        actions_onehot = rand(rng, d, probs)
    end
    return actions_onehot, st
end

function evaluate_actions(
        model::ContinuousActorCriticModel{<:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any},
        obs::AbstractArray,
        actions::AbstractArray,
        ps,
        st,
    )
    actor_feats, critic_feats, st = extract_features(model, obs, ps, st)
    new_action_means, st = get_actions_from_features(model, actor_feats, ps, st)
    values, st = _evaluate_values(model, critic_feats, actions, ps, st)
    d = _distribution_type(model)
    log_probs = logpdf(d, actions, new_action_means, ps.log_std)
    entropies = entropy(d, new_action_means, ps.log_std)
    return evaluate_actions_returns(model, values, vec(log_probs), vec(entropies), st)
end

_evaluate_values(model::ContinuousActorCriticModel{<:Any, <:Any, <:Any, VCritic}, critic_feats, actions, ps, st) =
    get_values_from_features(model, critic_feats, ps, st)
_evaluate_values(model::ContinuousActorCriticModel{<:Any, <:Any, <:Any, QCritic}, critic_feats, actions, ps, st) =
    get_values_from_features(model, critic_feats, actions, ps, st)

function evaluate_actions_returns(::ContinuousActorCriticModel{<:Any, <:Any, <:Any, QCritic}, values, log_probs, entropies, st)
    return values, log_probs, entropies, st #dont return vec(values) as values is a matrix
end
function evaluate_actions_returns(::ContinuousActorCriticModel{<:Any, <:Any, <:Any, VCritic}, values, log_probs, entropies, st)
    return vec(values), log_probs, entropies, st
end

function evaluate_actions(model::DiscreteActorCriticModel, obs::AbstractArray, actions::AbstractMatrix, ps, st)
    actor_feats, critic_feats, st = extract_features(model, obs, ps, st)
    new_action_logits, st = get_actions_from_features(model, actor_feats, ps, st)
    values, st = get_values_from_features(model, critic_feats, ps, st)
    probs = Lux.softmax(new_action_logits)
    d = BatchedCategorical()
    log_probs = logpdf(d, actions, probs)
    entropies = entropy(d, probs)
    return vec(values), vec(log_probs), vec(entropies), st
end

function predict_values(model::AbstractActorCriticModel, obs::AbstractArray, ps, st)
    critic_feats, st = critic_features(model, obs, ps, st)
    values, st = get_values_from_features(model, critic_feats, ps, st)
    return vec(values), st
end

function predict_values(model::ContinuousActorCriticModel{<:Any, <:Any, N, QCritic, <:Any, <:Any, <:Any, <:Any}, obs::AbstractArray, actions::AbstractArray, ps, st) where {N <: AbstractNoise}
    critic_feats, st = critic_features(model, obs, ps, st)
    values, st = get_values_from_features(model, critic_feats, actions, ps, st)
    return values, st #dont return vec(values) as this is a matrix
end

function action_log_prob(model::ContinuousActorCriticModel, obs::AbstractArray, ps, st; rng::AbstractRNG = default_rng())
    actor_feats, st = actor_features(model, obs, ps, st)
    return action_log_prob_from_features(model, actor_feats, ps, st; rng)
end

"""
    action_log_prob_from_features(model::ContinuousActorCriticModel, feats, ps, st; rng) -> (actions, log_probs, st)

Like `action_log_prob`, from actor features. `ps` needs only `actor_head` and `log_std`.
"""
function action_log_prob_from_features(model::ContinuousActorCriticModel, feats::AbstractArray, ps, st; rng::AbstractRNG = default_rng())
    action_means, st = get_actions_from_features(model, feats, ps, st)
    actions, log_probs = _sample_and_logpdf(rng, _distribution_type(model), action_means, ps.log_std)
    return actions, vec(log_probs), st
end

_sample_and_logpdf(rng::AbstractRNG, d::BatchedSquashedDiagGaussian, mean, log_std) =
    sample_and_logpdf(rng, d, mean, log_std)
function _sample_and_logpdf(rng::AbstractRNG, d, mean, log_std)
    actions = rand(rng, d, mean, log_std)
    return actions, logpdf(d, actions, mean, log_std)
end

rollout_actor_parameters(::Any, ps) = ps
rollout_actor_states(::Any, st) = st

function rollout_actor_parameters(
        ::ContinuousActorCriticModel{<:Any, <:Any, <:Any, <:Any, SeparateFeatures},
        ps::NamedTuple,
    )
    return (;
        actor_feature_extractor = ps.actor_feature_extractor,
        actor_head = ps.actor_head,
        log_std = ps.log_std,
    )
end

function rollout_actor_parameters(
        ::ContinuousActorCriticModel{<:Any, <:Any, <:Any, <:Any, SharedFeatures},
        ps::NamedTuple,
    )
    return (;
        feature_extractor = ps.feature_extractor,
        actor_head = ps.actor_head,
        log_std = ps.log_std,
    )
end

function rollout_actor_parameters(
        ::DiscreteActorCriticModel{<:Any, <:Any, SeparateFeatures},
        ps::NamedTuple,
    )
    return (;
        actor_feature_extractor = ps.actor_feature_extractor,
        actor_head = ps.actor_head,
    )
end

function rollout_actor_parameters(
        ::DiscreteActorCriticModel{<:Any, <:Any, SharedFeatures},
        ps::NamedTuple,
    )
    return (;
        feature_extractor = ps.feature_extractor,
        actor_head = ps.actor_head,
    )
end

function rollout_actor_states(
        ::Union{
            ContinuousActorCriticModel{<:Any, <:Any, <:Any, <:Any, SeparateFeatures},
            DiscreteActorCriticModel{<:Any, <:Any, SeparateFeatures},
        },
        st::NamedTuple,
    )
    return (;
        actor_feature_extractor = st.actor_feature_extractor,
        actor_head = st.actor_head,
    )
end

function rollout_actor_states(
        ::Union{
            ContinuousActorCriticModel{<:Any, <:Any, <:Any, <:Any, SharedFeatures},
            DiscreteActorCriticModel{<:Any, <:Any, SharedFeatures},
        },
        st::NamedTuple,
    )
    return (;
        feature_extractor = st.feature_extractor,
        actor_head = st.actor_head,
    )
end
