using Test
using Drill
using DrillInterface
using Random
using Lux
using ComponentArrays
using Zygote
using Enzyme
include("setup.jl")
using .TestSetup

@testset "DiscreteActorCriticModel construction" begin
    obs_space = Box(Float32[-1.0, -1.0], Float32[1.0, 1.0])
    action_space = Discrete(4, 0)

    layer = DiscreteActorCriticModel(obs_space, action_space)

    @test layer isa DiscreteActorCriticModel
    @test isequal(layer.observation_space, obs_space)
    @test isequal(layer.action_space, action_space)
    @test typeof(layer) <: DiscreteActorCriticModel{<:Any, <:Any, SharedFeatures}

    layer_custom = DiscreteActorCriticModel(
        obs_space, action_space;
        hidden_dims = [32, 16],
        activation = relu,
        shared_features = false
    )
    @test typeof(layer_custom) <: DiscreteActorCriticModel{<:Any, <:Any, SeparateFeatures}

    action_space_1 = Discrete(3, 1)
    layer_1based = DiscreteActorCriticModel(obs_space, action_space_1)
    @test layer_1based.action_space == action_space_1
end

@testset "DiscreteActorCriticModel parameter initialization" begin
    obs_space = Box(Float32[-1.0, -1.0], Float32[1.0, 1.0])
    action_space = Discrete(5, 0)
    layer = DiscreteActorCriticModel(obs_space, action_space)

    rng = Random.MersenneTwister(42)
    params = Lux.initialparameters(rng, layer)

    @test haskey(params, :feature_extractor)
    @test haskey(params, :actor_head)
    @test haskey(params, :critic_head)
    @test !haskey(params, :log_std)

    param_count = Lux.parameterlength(layer)
    @test param_count > 0
    @test param_count == length(ComponentVector(params))

    states = Lux.initialstates(rng, layer)
    @test haskey(states, :feature_extractor)
    @test haskey(states, :actor_head)
    @test haskey(states, :critic_head)
end

@testset "DiscreteActorCriticModel prediction" begin
    obs_space = Box(Float32[-1.0, -1.0], Float32[1.0, 1.0])
    action_space = Discrete(3, 0)
    layer = DiscreteActorCriticModel(obs_space, action_space)

    rng = Random.MersenneTwister(42)
    params = Lux.initialparameters(rng, layer)
    states = Lux.initialstates(rng, layer)

    obs = Float32[0.5, -0.3]
    batched_obs = stack([obs])
    actions_onehot, new_states = Drill.predict_actions(layer, batched_obs, params, states; deterministic = false, rng = rng)

    actions = Drill.onehotbatch_to_discrete(actions_onehot, action_space)
    @test actions[1] ∈ action_space
    @test actions[1] isa Integer

    actions_det_onehot, _ = Drill.predict_actions(layer, batched_obs, params, states; deterministic = true, rng = rng)
    actions_det = Drill.onehotbatch_to_discrete(actions_det_onehot, action_space)
    @test actions_det[1] ∈ action_space
    @test actions_det[1] isa Integer

    batch_obs = Float32[0.5 -0.2; -0.3 0.7]
    batch_actions_onehot, _ = Drill.predict_actions(layer, batch_obs, params, states; deterministic = false, rng = rng)
    batch_actions = Drill.onehotbatch_to_discrete(batch_actions_onehot, action_space)

    @test length(batch_actions) == 2
    @test all(a -> a ∈ action_space, batch_actions)
    @test all(a -> a isa Integer, batch_actions)
end

@testset "DiscreteActorCriticModel action evaluation" begin
    obs_space = Box(Float32[-1.0, -1.0], Float32[1.0, 1.0])
    action_space = Discrete(4, 0)
    layer = DiscreteActorCriticModel(obs_space, action_space)

    rng = Random.MersenneTwister(42)
    params = Lux.initialparameters(rng, layer)
    states = Lux.initialstates(rng, layer)

    obs = Float32[0.5, -0.3]

    batched_obs = stack([obs])
    actions_onehot, values, log_probs, _ = layer(batched_obs, params, states)

    actions = Drill.onehotbatch_to_discrete(actions_onehot, action_space)
    @test actions[1] isa Integer
    @test actions[1] ∈ action_space

    eval_values, eval_log_probs, entropy, _ = Drill.evaluate_actions(layer, batched_obs, actions_onehot, params, states)

    @test eval_values ≈ values atol = 1.0e-6

    @test isapprox.(eval_log_probs, log_probs, atol = 1.0e-5) |> all

    @test entropy[1] >= 0.0f0

    batch_obs = Float32[0.5 -0.2; -0.3 0.7]
    batch_actions_onehot, batch_values, batch_log_probs, _ = layer(batch_obs, params, states)

    eval_batch_values, eval_batch_log_probs, batch_entropy, _ = Drill.evaluate_actions(layer, batch_obs, batch_actions_onehot, params, states)

    @test length(eval_batch_values) == 2
    @test length(eval_batch_log_probs) == 2
    @test length(batch_entropy) == 2
    @test eval_batch_values ≈ batch_values atol = 1.0e-6
    @test all(eval_batch_log_probs .≈ batch_log_probs)
end

@testset "DiscreteActorCriticModel indexing consistency" begin
    obs_space = Box(Float32[-1.0, -1.0], Float32[1.0, 1.0])

    spaces_to_test = [
        Discrete(3, 0),
        Discrete(3, 1),
        Discrete(4, -1),
    ]

    for action_space in spaces_to_test
        layer = DiscreteActorCriticModel(obs_space, action_space)

        rng = Random.MersenneTwister(42)
        params = Lux.initialparameters(rng, layer)
        states = Lux.initialstates(rng, layer)

        obs = Float32[0.5, -0.3]
        batched_obs = stack([obs])

        actions_onehot, _, _, _ = layer(batched_obs, params, states)
        actions = Drill.onehotbatch_to_discrete(actions_onehot, action_space)
        @test actions[1] ∈ action_space

        processed_actions_onehot, _ = Drill.predict_actions(layer, batched_obs, params, states)
        processed_actions = Drill.onehotbatch_to_discrete(processed_actions_onehot, action_space)
        @test processed_actions[1] ∈ action_space

        eval_values, eval_log_probs, entropy, _ = Drill.evaluate_actions(layer, batched_obs, actions_onehot, params, states)
        @test length(eval_log_probs) == 1
        @test length(entropy) == 1
        @test eval_log_probs[1] isa Float32
        @test entropy[1] >= 0.0f0
    end
end

@testset "DiscreteActorCriticModel vs ContinuousActorCriticModel interface" begin
    obs_space = Box(Float32[-1.0, -1.0], Float32[1.0, 1.0])
    discrete_action_space = Discrete(4, 0)
    continuous_action_space = Box(Float32[-1.0], Float32[1.0])

    discrete_layer = DiscreteActorCriticModel(obs_space, discrete_action_space)
    continuous_layer = ContinuousActorCriticModel(obs_space, continuous_action_space)

    rng = Random.MersenneTwister(42)

    discrete_params = Lux.initialparameters(rng, discrete_layer)
    discrete_states = Lux.initialstates(rng, discrete_layer)

    continuous_params = Lux.initialparameters(rng, continuous_layer)
    continuous_states = Lux.initialstates(rng, continuous_layer)

    obs = Float32[0.5, -0.3]
    batched_obs = stack([obs])

    discrete_actions_onehot, discrete_values, discrete_log_probs, _ = discrete_layer(batched_obs, discrete_params, discrete_states)
    continuous_actions, continuous_values, continuous_log_probs, _ = continuous_layer(batched_obs, continuous_params, continuous_states)

    discrete_pred_onehot, _ = Drill.predict_actions(discrete_layer, batched_obs, discrete_params, discrete_states)
    continuous_pred, _ = Drill.predict_actions(continuous_layer, batched_obs, continuous_params, continuous_states)

    discrete_actions = Drill.onehotbatch_to_discrete(discrete_actions_onehot, discrete_action_space)
    discrete_pred = Drill.onehotbatch_to_discrete(discrete_pred_onehot, discrete_action_space)

    discrete_vals, _ = predict_values(discrete_layer, batched_obs, discrete_params, discrete_states)
    continuous_vals, _ = predict_values(continuous_layer, batched_obs, continuous_params, continuous_states)

    discrete_eval_values, discrete_eval_log_probs, discrete_entropy, _ = Drill.evaluate_actions(discrete_layer, batched_obs, discrete_actions_onehot, discrete_params, discrete_states)
    continuous_eval_values, continuous_eval_log_probs, continuous_entropy, _ = Drill.evaluate_actions(continuous_layer, batched_obs, continuous_actions, continuous_params, continuous_states)

    @test discrete_actions isa Vector{<:Integer}
    @test continuous_actions isa AbstractArray{<:Real}
    @test discrete_pred isa Vector{<:Integer}
    @test continuous_pred isa AbstractArray{<:Real}
    @test discrete_vals isa Vector{<:Real}
    @test continuous_vals isa Vector{<:Real}
    @test length(discrete_eval_log_probs) == 1
    @test length(continuous_eval_log_probs) == 1
end

@testset "DiscreteActorCriticModel actor and critic features" begin
    obs_space = Box(Float32[-1.0, -1.0, -1.0], Float32[1.0, 1.0, 1.0])
    act_space = Discrete(3, 1)
    obs = rand(Random.Xoshiro(1), Float32, 3, 5)
    for shared_features in (true, false)
        layer = DiscreteActorCriticModel(obs_space, act_space; shared_features)
        ps, st = Lux.setup(Random.Xoshiro(2), layer)
        actor_ref, critic_ref, _ = Drill.extract_features(layer, obs, ps, st)
        actor_feats, actor_st = Drill.actor_features(layer, obs, ps, st)
        critic_feats, critic_st = Drill.critic_features(layer, obs, ps, st)
        @test actor_feats ≈ actor_ref
        @test critic_feats ≈ critic_ref
        @test keys(actor_st) == keys(st)
        @test keys(critic_st) == keys(st)

        values, _ = predict_values(layer, obs, ps, st)
        values_ref, _ = Drill.get_values_from_features(layer, critic_ref, ps, st)
        @test values ≈ vec(values_ref)
        actions, _ = Drill.predict_actions(layer, obs, ps, st; deterministic = true)
        logits_ref, _ = Drill.get_actions_from_features(layer, actor_ref, ps, st)
        @test Drill.onehotbatch_to_discrete(actions, act_space) == [argmax(c) for c in eachcol(logits_ref)]
    end
end

@testset "NeuralPolicy has concrete field types" begin
    obs_space = Box(Float32[-1.0, -1.0], Float32[1.0, 1.0])
    act_space = Box(Float32[-2.0], Float32[2.0])
    layer = ContinuousActorCriticModel(obs_space, act_space)
    ps, st = Lux.setup(Random.Xoshiro(1), layer)
    policy = extract_policy(layer, ps, st, ClampAdapter())
    @test policy isa Drill.NeuralPolicy{typeof(layer), typeof(ps), typeof(st), typeof(act_space), ClampAdapter}
    @test policy.params === ps
    @test policy(Float32[0.1, 0.2]) isa Vector{Float32}

    discrete_layer = DiscreteActorCriticModel(obs_space, Discrete(3))
    dps, dst = Lux.setup(Random.Xoshiro(1), discrete_layer)
    discrete_policy = extract_policy(discrete_layer, dps, dst, DiscreteAdapter())
    @test isconcretetype(fieldtype(typeof(discrete_policy), :params))
    @test isconcretetype(fieldtype(typeof(discrete_policy), :action_space))
end

@testset "DiscreteActorCriticModel edge cases" begin
    obs_space = Box(Float32[-1.0], Float32[1.0])
    single_action_space = Discrete(1, 0)
    layer = DiscreteActorCriticModel(obs_space, single_action_space)

    rng = Random.MersenneTwister(42)
    params = Lux.initialparameters(rng, layer)
    states = Lux.initialstates(rng, layer)

    obs = Float32[0.5]
    batched_obs = stack([obs])
    actions_onehot, values, log_probs, _ = layer(batched_obs, params, states)
    actions = Drill.onehotbatch_to_discrete(actions_onehot, single_action_space)
    @test actions[1] == 0

    processed_action_onehot, _ = Drill.predict_actions(layer, batched_obs, params, states)
    processed_action = Drill.onehotbatch_to_discrete(processed_action_onehot, single_action_space)
    @test processed_action[1] == 0

    large_action_space = Discrete(100, 0)
    large_layer = DiscreteActorCriticModel(obs_space, large_action_space)

    large_params = Lux.initialparameters(rng, large_layer)
    large_states = Lux.initialstates(rng, large_layer)

    large_actions_onehot, _, _, _ = large_layer(batched_obs, large_params, large_states)
    large_actions = Drill.onehotbatch_to_discrete(large_actions_onehot, large_action_space)
    @test large_actions[1] ∈ large_action_space

    large_processed_onehot, _ = Drill.predict_actions(large_layer, batched_obs, large_params, large_states)
    large_processed = Drill.onehotbatch_to_discrete(large_processed_onehot, large_action_space)
    @test large_processed[1] ∈ large_action_space

    neg_action_space = Discrete(5, -2)
    neg_layer = DiscreteActorCriticModel(obs_space, neg_action_space)

    neg_params = Lux.initialparameters(rng, neg_layer)
    neg_states = Lux.initialstates(rng, neg_layer)

    neg_actions_onehot, _, _, _ = neg_layer(batched_obs, neg_params, neg_states)
    neg_actions = Drill.onehotbatch_to_discrete(neg_actions_onehot, neg_action_space)
    @test neg_actions[1] ∈ neg_action_space

    neg_processed_onehot, _ = Drill.predict_actions(neg_layer, batched_obs, neg_params, neg_states)
    neg_processed = Drill.onehotbatch_to_discrete(neg_processed_onehot, neg_action_space)
    @test neg_processed[1] ∈ neg_action_space
end

@testset "Basic Q-value actor critic layer" begin
    obs_space = Box(Float32[-1.0, -1.0], Float32[1.0, 1.0])
    action_space = Box(Float32[-1.0], Float32[1.0])
    layer = ContinuousActorCriticModel(
        obs_space, action_space, activation = relu,
        critic_type = QCritic(), shared_features = false
    )

    rng = Random.MersenneTwister(42)
    ps, st = Lux.setup(rng, layer)

    mock_obs = rand(Float32, 2, 10)
    mock_actions = rand(Float32, 1, 10)
    mock_values, st = predict_values(layer, mock_obs, mock_actions, ps, st)
    @test size(mock_values) == (2, 10)
    @test all(mock_values[1, :] .!= mock_values[2, :])

    actions, log_probs, st = action_log_prob(layer, mock_obs, ps, st)
    @test size(actions) == (1, 10)
end

@testset "StateIndependentNoise naming" begin
    layer = ContinuousActorCriticModel(Box(-1.0f0, 1.0f0, (2,)), Box(-1.0f0, 1.0f0, (1,)))
    @test layer isa ContinuousActorCriticModel{<:Any, <:Any, StateIndependentNoise}
    @test StateIndependentNoise <: AbstractNoise
    @test Base.isdeprecated(Drill.Models, :StateIndependantNoise)
    @test getproperty(Drill.Models, :StateIndependantNoise) === StateIndependentNoise
end

@testset "get_mlp without hidden layers has output_dim outputs" begin
    init = OrthogonalInitializer{Float32}(1.0f0)
    bias_init = (rng, dims...) -> zeros(Float32, dims...)
    mlp = Drill.Models.get_mlp(4, 3, Int[], tanh, bias_init, init, init)
    ps, st = Lux.setup(Random.Xoshiro(1), mlp)
    y, _ = mlp(rand(Float32, 4, 5), ps, st)
    @test size(y) == (3, 5)
end

@testset "SACModel without hidden layers has linear Q outputs" begin
    obs_space = Box(-1.0f0, 1.0f0, (3,))
    act_space = Box(-1.0f0, 1.0f0, (2,))
    model = SACModel(obs_space, act_space; hidden_dims = Int[], activation = relu)
    ps, st = Lux.setup(Random.Xoshiro(1), model)
    obs = rand(Random.Xoshiro(2), Float32, 3, 6) .* 2 .- 1
    acts = rand(Random.Xoshiro(3), Float32, 2, 6) .* 2 .- 1
    q, _ = predict_values(model, obs, acts, ps, st)
    @test size(q) == (2, 6)
    for (i, branch) in enumerate(values(ps.critic_head))
        par = branch.layer_1
        expected = par.layer_1.weight * obs .+ par.layer_1.bias .+ par.layer_2.weight * acts
        @test q[i, :] ≈ vec(expected)
    end
    # The zero-bias action branch stays zero with a linear connection, so some Q values are negative.
    @test any(<(0), q)
end

@testset "Float64 Box models have Float64 weights and biases" begin
    obs_space = Box(-1.0, 1.0, (3,))
    act_space = Box(-1.0, 1.0, (2,))
    for model in (
            ActorCriticModel(obs_space, act_space; hidden_dims = [4]),
            SACModel(obs_space, act_space; hidden_dims = [4]),
            ActorCriticModel(obs_space, Discrete(3); hidden_dims = [4]),
        )
        ps, _ = Lux.setup(Random.Xoshiro(1), model)
        leaves = Any[]
        Lux.Functors.fmap(x -> (push!(leaves, x); x), ps)
        @test !isempty(leaves)
        @test all(x -> eltype(x) == Float64, leaves)
    end
end

@testset "SACModel with 2D Box action space" begin
    obs_space = Box(-1.0f0, 1.0f0, (3,))
    act_space = Box(-1.0f0, 1.0f0, (2, 2))
    model = SACModel(obs_space, act_space; hidden_dims = [8, 8])
    ps, st = Lux.setup(Random.Xoshiro(1), model)
    obs = rand(Random.Xoshiro(2), Float32, 3, 5)
    acts = rand(Random.Xoshiro(3), Float32, 2, 2, 5) .* 2 .- 1
    q, _ = predict_values(model, obs, acts, ps, st)
    @test size(q) == (2, 5)
    actions, log_probs, _ = action_log_prob(model, obs, ps, st)
    @test size(actions) == (2, 2, 5)
    @test length(log_probs) == 5

    alg = SAC()
    actor_ps = (; actor_feature_extractor = ps.actor_feature_extractor, actor_head = ps.actor_head, log_std = ps.log_std)
    actor_st = (; actor_feature_extractor = st.actor_feature_extractor, actor_head = st.actor_head)
    critic_ps = (; critic_feature_extractor = ps.critic_feature_extractor, critic_head = ps.critic_head)
    critic_st = (; critic_feature_extractor = st.critic_feature_extractor, critic_head = st.critic_head)
    data = (observations = obs, ent_coef = 0.1f0)
    function actor_objective(actor_ps, actor_st, critic_ps, critic_st, data)
        loss, new_st, _ = Drill.sac_actor_loss(
            alg, model, actor_ps, actor_st, critic_ps, critic_st, data; rng = Random.Xoshiro(4)
        )
        return loss, new_st
    end
    critic_data = (observations = obs, actions = acts, target_q_values = randn(Random.Xoshiro(5), Float32, 5))
    function critic_objective(critic_ps, critic_st, data)
        loss, new_st, _ = Drill.sac_critic_loss(alg, model, critic_ps, critic_st, data)
        return loss, new_st
    end
    results = map((AutoZygote(), AutoEnzyme())) do ad
        actor_loss, _, actor_grad = Drill.value_and_gradient(ad, actor_objective, actor_ps, actor_st, critic_ps, critic_st, data)
        critic_loss, _, critic_grad = Drill.value_and_gradient(ad, critic_objective, critic_ps, critic_st, critic_data)
        (actor_loss, actor_grad, critic_loss, critic_grad)
    end
    (za, zag, zc, zcg), (ea, eag, ec, ecg) = results
    @test isfinite(za) && isfinite(zc)
    @test ea ≈ za
    @test ec ≈ zc
    @test eag.actor_head.layer_1.layer_2.weight ≈ zag.actor_head.layer_1.layer_2.weight
    @test eag.log_std ≈ zag.log_std
    for branch in (:layer_1, :layer_2)
        e_par = getproperty(ecg.critic_head, branch).layer_1
        z_par = getproperty(zcg.critic_head, branch).layer_1
        @test e_par.layer_1.weight ≈ z_par.layer_1.weight
        @test e_par.layer_2.layer_2.weight ≈ z_par.layer_2.layer_2.weight
    end
    @test !Drill.nested_all_zero(zcg.critic_head)
end

@testset "evaluate_actions on a QCritic model" begin
    obs_space = Box(-1.0f0, 1.0f0, (3,))
    act_space = Box(-1.0f0, 1.0f0, (2,))
    model = SACModel(obs_space, act_space; hidden_dims = [8])
    ps, st = Lux.setup(Random.Xoshiro(1), model)
    obs = rand(Random.Xoshiro(2), Float32, 3, 4)
    acts = rand(Random.Xoshiro(3), Float32, 2, 4) .* 2 .- 1
    values, log_probs, entropies, _ = evaluate_actions(model, obs, acts, ps, st)
    q, _ = predict_values(model, obs, acts, ps, st)
    @test values ≈ q
    @test size(values) == (2, 4)
    @test length(log_probs) == 4
    @test all(isfinite, entropies)
    @test all(isfinite, log_probs)
end

_flat_grad(x::AbstractArray) = vec(x)
_flat_grad(::Nothing) = Float32[]
_flat_grad(x::Union{NamedTuple, Tuple}) = reduce(vcat, map(_flat_grad, values(x)); init = Float32[])

@testset "Fused Q-head parity across activations and action shapes" begin
    obs_space = Box(-1.0f0, 1.0f0, (3,))
    for (act_space, acts_fn) in (
            (Box(-1.0f0, 1.0f0, (2,)), rng -> rand(rng, Float32, 2, 5) .* 2 .- 1),
            (Box(-1.0f0, 1.0f0, (2, 2)), rng -> rand(rng, Float32, 2, 2, 5) .* 2 .- 1),
        )
        for (hidden_dims, activation) in (
                ([8, 8], relu),
                ([8, 8], tanh),
                (Int[], identity),
            )
            model = SACModel(obs_space, act_space; hidden_dims, activation)
            ps, st = Lux.setup(Random.Xoshiro(1), model)
            obs = rand(Random.Xoshiro(2), Float32, 3, 5)
            acts = acts_fn(Random.Xoshiro(3))
            alg = SAC()
            actor_ps = (;
                actor_feature_extractor = ps.actor_feature_extractor,
                actor_head = ps.actor_head,
                log_std = ps.log_std,
            )
            actor_st = (;
                actor_feature_extractor = st.actor_feature_extractor,
                actor_head = st.actor_head,
            )
            critic_ps = (;
                critic_feature_extractor = ps.critic_feature_extractor,
                critic_head = ps.critic_head,
            )
            critic_st = (;
                critic_feature_extractor = st.critic_feature_extractor,
                critic_head = st.critic_head,
            )
            actor_data = (; observations = obs, ent_coef = 0.1f0)
            critic_data = (;
                observations = obs,
                actions = acts,
                target_q_values = randn(Random.Xoshiro(4), Float32, 5),
            )
            function actor_obj(ap, ast, cp, cst, d)
                loss, new_st, _ = Drill.sac_actor_loss(alg, model, ap, ast, cp, cst, d; rng = Random.Xoshiro(7))
                return loss, new_st
            end
            function critic_obj(cp, cst, d)
                loss, new_st, _ = Drill.sac_critic_loss(alg, model, cp, cst, d)
                return loss, new_st
            end
            za, _, zag = Drill.value_and_gradient(AutoZygote(), actor_obj, actor_ps, actor_st, critic_ps, critic_st, actor_data)
            ea, _, eag = Drill.value_and_gradient(AutoEnzyme(), actor_obj, actor_ps, actor_st, critic_ps, critic_st, actor_data)
            zc, _, zcg = Drill.value_and_gradient(AutoZygote(), critic_obj, critic_ps, critic_st, critic_data)
            ec, _, ecg = Drill.value_and_gradient(AutoEnzyme(), critic_obj, critic_ps, critic_st, critic_data)
            @test ea ≈ za
            @test ec ≈ zc
            @test collect(_flat_grad(eag)) ≈ collect(_flat_grad(zag)) rtol = 1.0e-5 atol = 1.0e-6
            @test collect(_flat_grad(ecg)) ≈ collect(_flat_grad(zcg)) rtol = 1.0e-5 atol = 1.0e-6
        end
    end
end
