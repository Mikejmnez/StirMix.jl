# Contributing to the code

## Install for development

You need Julia 1.10 or later (the CI tests Julia 1.10 and 1.11) and a clone of the repository (see [Version control](git.md)). From the repository root, install the dependencies:

```
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

The repository commits its `Manifest.toml`, so this installs the exact versions the project is tested with. That matters for [HillFunctions.jl](https://github.com/Mikejmnez/HillFunctions.jl), which computes the eigenpairs: it is not in the General registry, and the manifest records where to get it.

To use your working copy from another environment, for example a notebook or a script elsewhere, develop it there:

```julia
using Pkg
Pkg.develop(path = "/path/to/StirMix.jl")
```

Changes to `src/` then take effect the next time StirMix is loaded. With [Revise.jl](https://timholy.github.io/Revise.jl/stable/) loaded first, they take effect in the running session.

## Run the tests

From the repository root:

```
julia --project=. --threads=2 test/runtests.jl
```

The suite takes a minute or two and ends with a `Test Summary` table. Two threads exercise the parallel code paths, as the CI does.

The tests live in `test/`:

- `test/runtests.jl`: every testset, in one outer `@testset "StirMix.jl"`.
- `test/fixtures.jl`: shared objects (domains, bases) that several testsets use. `fixture(:name)` builds one the first time it is asked for and caches it. A testset must not modify a fixture; a testset that needs its own basis builds it locally.
- `test/helpers.jl`: small helper functions for the tests.

When you add a test:

- Add it to `test/runtests.jl` as its own `@testset`, near the tests of the same function.
- Use small grids and few modes, so the suite stays fast.
- Keep the Péclet number well below 1000. Large `Pe` gives large Hill parameters `|q|`, which `Float64` eigensolves do not handle well; the `:mixed` precision policy exists for that case.
- A bug fix comes with a test that fails before the fix and passes after it.

## Code style

The code is formatted with [JuliaFormatter.jl](https://domluna.github.io/JuliaFormatter.jl/stable/) 1.0.62, in the `sciml` style (`.JuliaFormatter.toml`). The version is pinned in `.formatter/`, and a [pre-commit](https://pre-commit.com) hook runs it. To set it up once:

```
pip install pre-commit
pre-commit install
```

The hook then formats the Julia files of every commit. If it changes a file, the commit stops: add the reformatted file and commit again. To check every file by hand:

```
pre-commit run --all-files
```

The Format workflow runs the same check on every pull request.

## Before you open a pull request

- The tests pass: `julia --project=. --threads=2 test/runtests.jl`.
- The formatter passes: `pre-commit run --all-files`.
- Every new or changed exported function has a docstring, and the documentation builds (see [Contributing to the documentation](docs.md)).
