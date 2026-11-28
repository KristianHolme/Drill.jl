# Changelog

## [0.2.1] - 2026-11-28

### Added

- `predict_batch(policy, obs_batch, n_envs; deterministic, rng)` returns one action per env for batched observations. [#112](https://github.com/KristianHolme/Drill.jl/pull/112)
- `RandomPolicy` and `ConstantPolicy` return one action per observation when called with a vector of observations. [#112](https://github.com/KristianHolme/Drill.jl/pull/112)

### Fixed

- `Box` `==` compares element type and bounds, and `Box` and `Discrete` define `hash` consistent with `isequal`, so they work as `Dict` keys and in `Set`s. [#112](https://github.com/KristianHolme/Drill.jl/pull/112)
- `Discrete(Int32(4))` and `Discrete(Int32(4), 0)` no longer throw a `MethodError`. [#112](https://github.com/KristianHolme/Drill.jl/pull/112)
- `rand` on a `Box` with infinite bounds returns finite samples (normal for unbounded, shifted exponential for half-bounded elements) instead of `NaN` or `Inf`. [#112](https://github.com/KristianHolme/Drill.jl/pull/112)

