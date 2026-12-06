# Helper functions for building policies

abstract type AbstractWeightInitializer end

struct OrthogonalInitializer{T <: AbstractFloat} <: AbstractWeightInitializer
    gain::T
end

struct FusedAddActivation{F}
    activation::F
end
(f::FusedAddActivation)(a, b) = f.activation.(a .+ b)
(f::FusedAddActivation{typeof(identity)})(a, b) = a .+ b

function (init::OrthogonalInitializer{T})(rng::AbstractRNG, out_dims::Int, in_dims::Int) where {T}
    return orthogonal(rng, T, out_dims, in_dims; gain = init.gain)
end

function get_feature_extractor(O::Box)
    if ndims(O) == 1
        return Lux.NoOpLayer()
    end
    return Lux.FlattenLayer()
end

function get_feature_extractor(O::Discrete)
    if ndims(O) == 1
        return Lux.NoOpLayer()
    end
    return Lux.FlattenLayer()
end

function get_mlp(
        latent_dim::Int, output_dim::Int, hidden_dims::Vector{Int}, activation::Function,
        bias_init, hidden_init, output_init
    )
    layers = []
    if isempty(hidden_dims)
        push!(layers, Dense(latent_dim, output_dim, init_weight = output_init, init_bias = bias_init))
    else
        push!(
            layers, Dense(
                latent_dim, hidden_dims[1], activation, init_weight = hidden_init,
                init_bias = bias_init
            )
        )
        for i in 2:length(hidden_dims)
            push!(
                layers, Dense(
                    hidden_dims[i - 1], hidden_dims[i], activation,
                    init_weight = hidden_init, init_bias = bias_init
                )
            )
        end
        push!(
            layers, Dense(
                hidden_dims[end], output_dim, init_weight = output_init,
                init_bias = bias_init
            )
        )
    end
    return Chain(layers...)
end

function get_actor_head(
        latent_dim::Int, action_dim::Int, hidden_dims::Vector{Int},
        activation::Function, bias_init, hidden_init, output_init
    )
    return get_mlp(
        latent_dim, action_dim, hidden_dims, activation, bias_init, hidden_init,
        output_init
    )
end

function get_actor_head(
        latent_dim::Int, A::Box, hidden_dims::Vector{Int},
        activation::Function, bias_init, hidden_init, output_init
    )
    chain = get_actor_head(
        latent_dim, prod(size(A)), hidden_dims, activation, bias_init,
        hidden_init, output_init
    )
    chain = Chain(chain, ReshapeLayer(size(A)))
    return chain
end

function get_actor_head(
        latent_dim::Int, A::Discrete, hidden_dims::Vector{Int},
        activation::Function, bias_init, hidden_init, output_init
    )
    chain = get_actor_head(
        latent_dim, A.n, hidden_dims, activation, bias_init,
        hidden_init, output_init
    )
    return chain
end

function get_q_mlp_tuple_input(
        latent_dim::Int, action_shape::Tuple{Vararg{Int}}, hidden_dims::Vector{Int},
        activation::Function, bias_init, hidden_init, output_init
    )
    # First layer: Parallel(connection, Dense_f, Dense_a) on (feats, actions), equivalent to
    # a Dense layer on vcat(feats, actions). Dense_a has a zero bias. Actions with more than
    # one dimension are flattened in the action branch.
    action_dim = prod(action_shape)
    zero_bias = (rng, dims...) -> zero.(bias_init(rng, dims...))
    function action_branch(out_dim, init_weight)
        dense = Lux.Dense(action_dim, out_dim, identity; init_weight, init_bias = zero_bias)
        return length(action_shape) > 1 ? Lux.Chain(Lux.FlattenLayer(), dense) : dense
    end
    if isempty(hidden_dims)
        first_layer = Lux.Parallel(
            FusedAddActivation(identity),
            Lux.Dense(
                latent_dim, 1; init_weight = output_init,
                init_bias = bias_init
            ),
            action_branch(1, output_init),
        )
        return Lux.Chain(first_layer)
    end
    out_dim = hidden_dims[1]
    first_layer = Lux.Parallel(
        FusedAddActivation(activation),
        Lux.Dense(
            latent_dim, out_dim, identity;
            init_weight = hidden_init, init_bias = bias_init
        ),
        action_branch(out_dim, hidden_init),
    )
    rest_layers = []
    for i in 2:length(hidden_dims)
        push!(
            rest_layers,
            Lux.Dense(
                hidden_dims[i - 1], hidden_dims[i], activation;
                init_weight = hidden_init, init_bias = bias_init
            ),
        )
    end
    push!(
        rest_layers,
        Lux.Dense(
            hidden_dims[end], 1; init_weight = output_init,
            init_bias = bias_init
        ),
    )
    return Lux.Chain(first_layer, Lux.Chain(rest_layers...))
end

function get_critic_head(
        latent_dim::Int, action_space::Box, hidden_dims::Vector{Int},
        activation::Function, bias_init, hidden_init, output_init, critic_type::QCritic
    )
    chains = [
        get_q_mlp_tuple_input(
            latent_dim, size(action_space), hidden_dims, activation, bias_init,
            hidden_init, output_init
        ) for _ in 1:critic_type.n_critics
    ]
    if length(chains) == 1
        return chains[1]
    end
    return Lux.BranchLayer(chains...; fusion = vcat)
end

function get_critic_head(
        latent_dim::Int, action_space::AbstractSpace,
        hidden_dims::Vector{Int}, activation::Function, bias_init, hidden_init, output_init,
        critic_type::VCritic
    )
    return get_mlp(latent_dim, 1, hidden_dims, activation, bias_init, hidden_init, output_init)
end
