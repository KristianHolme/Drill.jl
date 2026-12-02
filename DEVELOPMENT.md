# Development

## Testing

Run tests from the package project:

```bash
julia --project=. -e 'using Pkg; Pkg.test()'
```

Wandb tests use a shared CondaPkg environment by default (`@drill-wandb-tests`), so local
runs reuse the same Conda/Python environment across sessions. For a project-local cache
instead, set:

```bash
JULIA_CONDAPKG_ENV="$PWD/.condapkg/wandb" julia --project=. -e 'using Pkg; Pkg.test()'
```

Avoid using a path containing `.CondaPkg` for `JULIA_CONDAPKG_ENV`, since CondaPkg reserves
that name for project-local environments.

## Benchmarking with [AirSpeedVelocity.jl](https://github.com/MilesCranmer/AirSpeedVelocity.jl)

Benchmarks live in `benchmark/benchmarks.jl`.

### CI

- **Basic suite** (automatic on every PR): `rollouts`, `training`, and `wrappers` via [`.github/workflows/benchmarks.yml`](.github/workflows/benchmarks.yml). Zygote and Enzyme are installed for this path; Reactant is not.
- **Full suite** (on demand): comment `/bench-full` on a PR (OWNER/MEMBER/COLLABORATOR), or run the **Full benchmarks** workflow from the Actions tab. This includes `devices` and `ad_backends` and installs Zygote, Enzyme, and Reactant. See [`.github/workflows/benchmarks-full.yml`](.github/workflows/benchmarks-full.yml).

### Local

First install and build [AirSpeedVelocity.jl](https://github.com/MilesCranmer/AirSpeedVelocity.jl) as described in its readme, then:

Basic suite (matches PR CI):

```bash
mkdir -p benchmark_results
benchpkg \
  --path . \
  --rev dirty,main \
  --script benchmark/benchmarks.jl \
  --output-dir benchmark_results \
  --filter rollouts,training,wrappers \
  --add ClassicControlEnvironments
```

Full suite:

```bash
mkdir -p benchmark_results
benchpkg \
  --path . \
  --rev dirty,main \
  --script benchmark/benchmarks.jl \
  --output-dir benchmark_results \
  --add ClassicControlEnvironments,Zygote,Enzyme,Reactant
```

## Documentation

See [`docs/README.md`](docs/README.md) for building and previewing the documentation locally.

## Contributing & Changelogs

PRs with user-facing changes add a short changelog entry file, `changelog/<PR number>.md` (or `DrillInterface/changelog/<PR number>.md`), instead of editing `CHANGELOG.md`. See [`changelog/README.md`](changelog/README.md).
