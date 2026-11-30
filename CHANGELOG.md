# Changelog

## [0.1.2] - 2026-11-30

### Fixed

- The documentation builds again: the 0.1 docs are published, replacing the docs of 0.0.2. [#130](https://github.com/KristianHolme/Drill.jl/pull/130)

## [0.1.1] - 2026-11-29

### Added

- `FixedEntropyCoefficient(coef)` for SAC accepts an `AbstractSchedule` or a function of training progress; the value is updated before the gradient updates of each collection step. [#128](https://github.com/KristianHolme/Drill.jl/pull/128)
- `PPO(clip_range = ...)` and `PPO(clip_range_vf = ...)` accept an `AbstractSchedule` or a function of training progress. [#127](https://github.com/KristianHolme/Drill.jl/pull/127)
  The values are logged as `train/clip_range` and `train/clip_range_vf` and recorded in `cache.stats[:clip_ranges]` and `cache.stats[:clip_ranges_vf]`.
- `loss_parameters(alg::PPO, progress, stats = nothing)` returns the scheduled values the PPO loss uses. [#127](https://github.com/KristianHolme/Drill.jl/pull/127)
- `ppo_update` takes the `loss_parameters` values as an optional last argument. [#127](https://github.com/KristianHolme/Drill.jl/pull/127)
- `AdaptiveSchedule(f, initial)`, a schedule called as `f(p, stats)` during training with the recorded training metrics `cache.stats`, so any scheduled value can adapt to for example the loss or the approximate KL divergence. [#126](https://github.com/KristianHolme/Drill.jl/pull/126)
- Custom `AbstractSchedule` subtypes can define `s(p, stats)` to read the training metrics; the default returns `s(p)`. [#126](https://github.com/KristianHolme/Drill.jl/pull/126)
- `learning_rate` and `entropy_coefficient` take an optional `stats` argument. [#126](https://github.com/KristianHolme/Drill.jl/pull/126)
- `latest_stat` also accepts a stats `Dict`. [#126](https://github.com/KristianHolme/Drill.jl/pull/126)
- `PPO(ent_coef = ...)` accepts an `AbstractSchedule` or a function of training progress, like `learning_rate`. [#125](https://github.com/KristianHolme/Drill.jl/pull/125)
  The current value is logged as `train/entropy_coefficient` and recorded in `cache.stats[:entropy_coefficients]`.

## [0.1.0] - 2026-11-28

### Breaking

- `size(::ReplayBuffer)` now returns a 1-tuple `(length(buffer),)` instead of an `Int`; use `length(buffer)` for the number of stored transitions. [#115](https://github.com/KristianHolme/Drill.jl/pull/115)
- The default AD backend is now Enzyme: `init` and `solve` use `ad_type = AutoEnzyme()` instead of `AutoZygote()`. [#103](https://github.com/KristianHolme/Drill.jl/pull/103)
  Load Enzyme (`using Enzyme`) before training, or pass `ad_type = AutoZygote()` and load Zygote.
- `sac_actor_loss` and `sac_critic_loss` take the actor and critic parameters and states as separate arguments: [#103](https://github.com/KristianHolme/Drill.jl/pull/103)
  `sac_actor_loss(alg, model, actor_ps, actor_st, critic_ps, critic_st, data; rng)` and
  `sac_critic_loss(alg, model, critic_ps, critic_st, data)`. Both return the updated states of their own part only.
- Requires DrillInterface 0.2. Parallel envs are a separate `AbstractParallelEnv` hierarchy and step with one call, `step!(penv, actions) -> (obs, rewards, terminated, truncated, final_obs, infos)`, with batched observations of size `(obs_dims..., n_envs)`. `reset!(env; seed)` replaces `Random.seed!(env, seed)`, and `Box` is `Box{T, N}`. [#96](https://github.com/KristianHolme/Drill.jl/pull/96)
- Buffers store preallocated arrays: `Trajectory`, `OffPolicyTrajectory`, `collect_trajectories` and `compute_advantages!` are removed. `RolloutBuffer` is filled with `store_step!` and `compute_gae!`; `ReplayBuffer` uses `add_transitions!` and `sample_batch`. [#97](https://github.com/KristianHolme/Drill.jl/pull/97)
- Lux `TrainState` is replaced by learner states: `init_learner`, `ppo_update`, `sac_update` and `run_update`. Gradients go through `value_and_gradient`, implemented in the Zygote and Enzyme package extensions, so Zygote is now a weak dependency. [#98](https://github.com/KristianHolme/Drill.jl/pull/98)
- `TanhScaleAdapter` is replaced by `ScaleAdapter`, which only scales `[-1, 1]` onto the `Box` (the SAC policy already applies `tanh`). [#95](https://github.com/KristianHolme/Drill.jl/pull/95)
- `Verbosity.timer` is an `Int` level: `0` off (default, zero overhead), `1` record, `2` record and print at the end of `solve!`. `Bool` values are no longer accepted. Requires TimerOutputs 1. [#88](https://github.com/KristianHolme/Drill.jl/pull/88)
- `verbosity` (a `NamedTuple` such as `(; meter = 2, table = false, timer = 0)`, or an `Int` shorthand) replaces the separate `verbose` and `verbosity` integers. [#84](https://github.com/KristianHolme/Drill.jl/pull/84)
- Training uses the CommonSolve interface: `RLProblem(env, model)` with `init`, `step!`, `solve!` and `solve` replaces `Agent` and `train!`. `solve` returns an `RLSolution` with `u`, `retcode` and `stats`. [#82](https://github.com/KristianHolme/Drill.jl/pull/82)
  `evaluate_agent` is replaced by `evaluate(policy, env)`, callbacks receive the `RLCache`, and the optimizer type and learning rate are algorithm keywords.
  Submodules are flattened, `Layers` is renamed to `Models`, and `*Layer` types to `*Model` (`ActorCriticModel`, `ContinuousActorCriticModel`, `DiscreteActorCriticModel`, `SACModel`; `load_model_params_and_state!`).

### Added

- `actor_features` and `critic_features` for `DiscreteActorCriticModel`; `predict_actions`, `predict_values` and `action_log_prob` run only the feature extractor they need. [#118](https://github.com/KristianHolme/Drill.jl/pull/118)
- Added `sample_and_logpdf(rng, ::BatchedSquashedDiagGaussian, mean, log_std)`, which samples squashed actions and computes their log-density from the pre-tanh sample. [#116](https://github.com/KristianHolme/Drill.jl/pull/116)
- SAC now logs `train/actor_loss`, `train/critic_loss`, `train/mean_q_values`, `train/entropy_coefficient`, `train/grad_norm`, `train/learning_rate` and (with `AutoEntropyCoefficient`) `train/entropy_loss` to the training logger. [#116](https://github.com/KristianHolme/Drill.jl/pull/116)
- `polyak_update!` supports `Tuple` parameter containers, including tuples nested in `NamedTuple`s. [#115](https://github.com/KristianHolme/Drill.jl/pull/115)
- `evaluate` supports `RandomPolicy` and `ConstantPolicy` on parallel envs. [#114](https://github.com/KristianHolme/Drill.jl/pull/114)
- `set_training` and `is_training` reach a `NormalizeWrapperEnv` under other parallel wrappers such as `MonitorWrapperEnv`. [#114](https://github.com/KristianHolme/Drill.jl/pull/114)
- `solve!` runs any `AbstractAlgorithm` that implements `train_step!`. [#114](https://github.com/KristianHolme/Drill.jl/pull/114)
- `NeuralPolicy` and `NormWrapperPolicy` accept a scalar integer observation for a `Discrete` observation space. [#114](https://github.com/KristianHolme/Drill.jl/pull/114)
- Add `on_update_end(callback, cache)` post-update callback hook, invoked after PPO and SAC parameter updates. [#111](https://github.com/KristianHolme/Drill.jl/pull/111)
- Per-PR changelog entries in `changelog/<PR number>.md` (and `DrillInterface/changelog/`), collected into `CHANGELOG.md` with `julia tooling/changelog.jl release <version>`. [#105](https://github.com/KristianHolme/Drill.jl/pull/105)
- Learning rate schedules: `learning_rate` in `PPO` and `SAC` takes a number or a schedule, a function of the training progress (fraction of `max_steps` taken, from 0 to 1). [#104](https://github.com/KristianHolme/Drill.jl/pull/104)
  New `LinearSchedule`, `CosineSchedule` and `ExponentialSchedule`; any function `p -> lr` also works.
  The rate is updated after each rollout (PPO) or collection step (SAC), also on Reactant without recompiling.
- `training_progress(cache)` and `adjust_learning_rate!(learner, eta)`, the in-place version of `set_learning_rate`. [#104](https://github.com/KristianHolme/Drill.jl/pull/104)
- UnicodePlots extension: with UnicodePlots loaded, schedules show as a plot in the REPL, and `lineplot(schedule)` returns the plot. [#104](https://github.com/KristianHolme/Drill.jl/pull/104)
- `actor_features`, `critic_features` and `action_log_prob_from_features` for `ContinuousActorCriticModel`. [#103](https://github.com/KristianHolme/Drill.jl/pull/103)
- `Verbosity` fields `color` (ANSI colors on/off), `output` (stream of the progress meter) and `dt` (minimum seconds between meter updates), for log files and other terminals. [#101](https://github.com/KristianHolme/Drill.jl/pull/101)
- Reactant backend: with `device = reactant_device()`, the PPO and SAC updates (gradient and optimizer step included) and rollout inference are compiled once per batch shape. [#98](https://github.com/KristianHolme/Drill.jl/pull/98)
- `transitions(buffer)`, `env_transitions(buffer, env)` and `episodes(buffer)` return StructArrays.jl views of buffer contents without copying. [#99](https://github.com/KristianHolme/Drill.jl/pull/99)
- Training progress with ProgressMeter (`meter = 1` steps, `meter = 2` with live stats) and a PrettyTables extension that prints a stats table after each update (`table = true`). [#84](https://github.com/KristianHolme/Drill.jl/pull/84)
- `parameters`, `states` and `set_states!` accessors for the trained parameters and states. [#78](https://github.com/KristianHolme/Drill.jl/pull/78)

### Changed

- `ScalingWrapperEnv`, `RunningMeanStd`, `NormalizeWrapperEnv`, `NormWrapperPolicy` and `NeuralPolicy` have concrete type parameters for their arrays, parameters and action spaces. Code that names the old type parameters (for example `ScalingWrapperEnv{E, Box, Box}`) must use the new ones. [#118](https://github.com/KristianHolme/Drill.jl/pull/118)
- Rollout collection allocates less: actions go to buffers without re-stacking, `RLCache` stores its device, and parallel envs copy observations into `final_obs` only for finished envs. [#118](https://github.com/KristianHolme/Drill.jl/pull/118)
- SAC no longer reshuffles its i.i.d. sampled minibatches. [#118](https://github.com/KristianHolme/Drill.jl/pull/118)
- Reactant stochastic inference reuses one device RNG per host RNG, and compiled updates look up their executable from the batch shape only, which reduces per-call overhead. [#117](https://github.com/KristianHolme/Drill.jl/pull/117)
- PPO with `target_kl` keeps one learner backup and copies the state into it in place before each minibatch, instead of calling `deepcopy` on the learner for each minibatch. [#117](https://github.com/KristianHolme/Drill.jl/pull/117)
- `BatchedSquashedDiagGaussian` clamps `log_std` to `[-20, 2]`. [#116](https://github.com/KristianHolme/Drill.jl/pull/116)
- Model biases (and the weight initialisers of `DiscreteActorCriticModel`) use the float type of the spaces instead of `Float32`. [#116](https://github.com/KristianHolme/Drill.jl/pull/116)
- The Adam `epsilon` of PPO and SAC uses the algorithm float type. [#116](https://github.com/KristianHolme/Drill.jl/pull/116)
- `nested_norm`, `nested_has_nan`, `nested_has_inf` and `nested_all_zero` traverse arrays, tuples and `NamedTuple`s without allocating. [#115](https://github.com/KristianHolme/Drill.jl/pull/115)
- `scale_to_space` and `process_action` for `PPO` and `SAC` delegate to the algorithm's action adapter (`to_env`). [#115](https://github.com/KristianHolme/Drill.jl/pull/115)
- `evaluate` collects an equal quota of episodes from each parallel env, so envs with short episodes no longer dominate the statistics. [#114](https://github.com/KristianHolme/Drill.jl/pull/114)
- `NormalizeWrapperEnv(env)` uses the reward type of the env's observation space instead of always `Float32`. [#114](https://github.com/KristianHolme/Drill.jl/pull/114)
- Rollout and deployment inference run Lux states in test mode, so `Dropout` and `BatchNorm` layers behave as at inference. [#114](https://github.com/KristianHolme/Drill.jl/pull/114)
- `extract_policy(cache)` uses the env action space and returns a `NormWrapperPolicy` with a copy of the observation statistics when the env stack has a `NormalizeWrapperEnv`. [#114](https://github.com/KristianHolme/Drill.jl/pull/114)
- PPO logs its per-rollout metrics (`env/fps`, `train/*`) in one `log_metrics!` call, so Wandb commits one step per rollout. [#113](https://github.com/KristianHolme/Drill.jl/pull/113)
- `BatchedCategorical` `mode` breaks exact ties toward the smallest index. [#113](https://github.com/KristianHolme/Drill.jl/pull/113)
- The logged `train/learning_rate`, the progress meter and `cache.stats[:learning_rates]` show the current learning rate instead of the fixed `alg.learning_rate`. [#104](https://github.com/KristianHolme/Drill.jl/pull/104)
- `PPO` and `SAC` have an extra type parameter for the learning rate type. `SAC` no longer requires `learning_rate` to have the same float type as `tau` and `gamma`. [#104](https://github.com/KristianHolme/Drill.jl/pull/104)
- `in` for `Box` is allocation-free (about 230 ns to 10 ns) and strict: a batch is not in the space. [#96](https://github.com/KristianHolme/Drill.jl/pull/96)
- Bootstrap values for truncated envs come from one batched `predict_values` call per step. The PPO `DataLoader` no longer uses `parallel = true`. StatsBase is no longer a dependency. [#97](https://github.com/KristianHolme/Drill.jl/pull/97)
- LoopVectorization and Octavian are no longer dependencies. [#82](https://github.com/KristianHolme/Drill.jl/pull/82)
- SAC trains the actor, critic and entropy coefficient as separate objectives instead of one shared `TrainState`. [#78](https://github.com/KristianHolme/Drill.jl/pull/78)
- DearDiary compat extends to 0.11; the DearDiary logger accepts the UUID string experiment ids of DearDiary 0.10 and later. [#77](https://github.com/KristianHolme/Drill.jl/pull/77)

### Deprecated

- `StateIndependantNoise` is deprecated in favor of the correctly spelled `StateIndependentNoise`. [#115](https://github.com/KristianHolme/Drill.jl/pull/115)

### Fixed

- `value_and_gradient(AutoEnzyme(), f, x, args...)` no longer calls `f` a second time when the type of the auxiliary output is not inferred. [#117](https://github.com/KristianHolme/Drill.jl/pull/117)
- Fixed non-finite or wrong SAC actor log-probabilities and gradients when `tanh` saturates. [#116](https://github.com/KristianHolme/Drill.jl/pull/116)
- Fixed `SAC(tau = 0.005)` and other keyword combinations with mixed float types throwing a `MethodError`; `SAC` now promotes them like `PPO`. [#116](https://github.com/KristianHolme/Drill.jl/pull/116)
- Fixed `get_mlp` with `hidden_dims = Int[]` ignoring `output_dim`, and Q heads without hidden layers applying the activation to the Q value. [#116](https://github.com/KristianHolme/Drill.jl/pull/116)
- Fixed `SACModel` with multi-dimensional `Box` action spaces. [#116](https://github.com/KristianHolme/Drill.jl/pull/116)
- Fixed `evaluate_actions` throwing `DimensionMismatch` for QCritic models. [#116](https://github.com/KristianHolme/Drill.jl/pull/116)
- Fixed `log_metrics!` rejecting concretely typed `Symbol`-keyed dicts and the TensorBoard logger rejecting non-`Int` integer steps. [#116](https://github.com/KristianHolme/Drill.jl/pull/116)
- `evaluate` with `n_eval_episodes = 1` returns zero `std_reward` and `std_length` instead of `NaN`. [#114](https://github.com/KristianHolme/Drill.jl/pull/114)
- `NormalizeWrapperEnv` with one env no longer scales the first reward by `1/sqrt(epsilon)`. [#114](https://github.com/KristianHolme/Drill.jl/pull/114)
- `RunningMeanStd` updates keep precision at step counts above `2^24`. [#114](https://github.com/KristianHolme/Drill.jl/pull/114)
- `MonitorWrapperEnv` forwards `log_stats` to the env it wraps. [#114](https://github.com/KristianHolme/Drill.jl/pull/114)
- `collect_trajectory` with `ScalingWrapperEnv` no longer unscales actions twice and does not mutate env-owned observations. [#114](https://github.com/KristianHolme/Drill.jl/pull/114)
- `extract_policy(model, ps, st, adapter, norm_env)` copies the observation statistics. [#114](https://github.com/KristianHolme/Drill.jl/pull/114)
- `check_compatible` rejects `Discrete` spaces of different size. [#114](https://github.com/KristianHolme/Drill.jl/pull/114)
- Loading a checkpoint on a Reactant device keeps the Adam bias-correction powers. [#114](https://github.com/KristianHolme/Drill.jl/pull/114)
- Fixed `PPO(; clip_range_vf = ...)` erroring with a `MethodError` during training. [#113](https://github.com/KristianHolme/Drill.jl/pull/113)
- Fixed PPO producing a non-finite loss when the last minibatch has a single sample. [#113](https://github.com/KristianHolme/Drill.jl/pull/113)
- Fixed `NaN` PPO statistics when `target_kl` stops training on the first minibatch, and an infinite or `NaN` `explained_variance` when the returns are constant (it is now `NaN32`). [#113](https://github.com/KristianHolme/Drill.jl/pull/113)
- Fixed `BatchedCategorical` `entropy` and its Zygote/Enzyme gradients being `NaN` at zero probabilities, `logpdf` returning `-Inf` for zero-probability actions, and `rand` returning all-zero columns when probabilities sum to slightly less than one. [#113](https://github.com/KristianHolme/Drill.jl/pull/113)
- SAC trains with plain `AutoEnzyme()`. Enzyme runtime activity is no longer needed. [#103](https://github.com/KristianHolme/Drill.jl/pull/103)
- SAC no longer applies `tanh` twice when scaling actions, target Q values stay finite at terminal transitions, and warm-up random actions are stored in policy space. [#95](https://github.com/KristianHolme/Drill.jl/pull/95)
- `ScalingWrapperEnv`, `NormalizeWrapperEnv` and `NormWrapperPolicy` no longer mutate env-owned or caller-owned arrays. [#95](https://github.com/KristianHolme/Drill.jl/pull/95)
