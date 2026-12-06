module Models

using ChainRulesCore: ChainRulesCore, NoTangent, unthunk
using LinearAlgebra: mul!
import Lux
using Lux: AbstractLuxLayer, Chain, Dense, ReshapeLayer, orthogonal, relu, tanh_fast
using Random: AbstractRNG, default_rng

import DrillInterface: AbstractSpace, Box, Discrete, action_space, observation_space
using DrillInterface: batch

using ..DrillDistributions: BatchedCategorical, BatchedDiagGaussian, BatchedSquashedDiagGaussian,
    logpdf, entropy, mode, sample_and_logpdf

include("types.jl")
include("model_types.jl")
include("model_utils.jl")
include("model_helpers.jl")
include("model_constructors.jl")
include("model_lux.jl")
include("model_forward.jl")
include("model_methods.jl")

export AbstractModel, AbstractActorCriticModel, AbstractNoise, AbstractWeightInitializer
export CriticType, QCritic, VCritic
export FeatureSharing, SharedFeatures, SeparateFeatures
export StateIndependentNoise, StateDependentNoise, NoNoise
Base.@deprecate_binding StateIndependantNoise StateIndependentNoise true
export ContinuousActorCriticModel, DiscreteActorCriticModel, ActorCriticModel
export OrthogonalInitializer
export predict_actions, predict_values, evaluate_actions, action_log_prob,
    action_log_prob_from_features
export extract_features, actor_features, critic_features, get_actions_from_features,
    get_values_from_features, rollout_actor_parameters, rollout_actor_states
export observation_space, action_space

end
