# Contributing to the documentation

The documentation is built with [Documenter.jl](https://documenter.juliadocs.org/stable/). It has two kinds of source:

| Source | Where | Shown on |
|:--|:--|:--|
| Docstrings | next to the code in `src/` | the [API](../api.md) page, and in the REPL (`?evolve`) |
| Pages | Markdown files in `docs/src/` | the other pages of this site |

Other files:

- `docs/make.jl`: the build script. Its `pages` list sets the sidebar.
- `docs/src/api.md`: which docstrings appear on the API page, and in what order.
- `docs/images/`: figures. The build copies them to `docs/src/images/`, so a page links them as `images/<name>.png`.
- `docs/Project.toml`: the documentation environment. Its `[sources]` table takes StirMix from this repository and HillFunctions from GitHub.

## Set up the documentation environment

You need **Julia 1.11 or later** and a clone of the repository (see [Version control](git.md)). From the repository root, once per clone and again after `docs/Project.toml` changes:

```
julia --project=docs -e 'using Pkg; Pkg.instantiate()'
```

This installs Documenter and HillFunctions, and uses your working copy of StirMix, so every build documents the current `src/`. Julia 1.10 cannot set up this environment: it does not read the `[sources]` table of `docs/Project.toml`, and HillFunctions is not in the General registry. The package itself still supports Julia 1.10.

## Build and preview

From the repository root:

```
julia --project=docs docs/make.jl
```

The site is written to `docs/build/`. Open `docs/build/index.html` in a browser. A local build links its pages as plain files, so it needs no web server.

After you edit a docstring or a page, build again; you do not need to repeat the setup. `docs/build/` is not committed.

On Windows, or if the quotes in the commands above give trouble in your shell, run both steps in the Julia REPL instead. Start `julia --project=docs` in the repository root, then:

```julia
using Pkg; Pkg.instantiate()    # setup, once
include("docs/make.jl")         # build
```

## Write a docstring

Every exported function, and every public type, has a docstring in this layout:

````
"""
    evolve(dom::Domain, basis::SpectralBasis, T0::Matrix{Float64}, tvals; shift = 0.0)

One-line summary.

Details, if any.

# Arguments
- `dom::Domain`: ...

# Keywords
- `shift::Real = 0.0`: ...

# Returns
What the function returns.

# Examples
```julia
...
```
"""
````

- Write the docstring from the code, not from memory. Say what the code does, including what it rejects and which keywords it ignores.
- `# Examples` blocks are plain `julia` blocks: they are not run by the build. Run them yourself before you commit them.
- Math: double backticks around inline math, and a `math` code block for display equations, as in the [Documenter manual](https://documenter.juliadocs.org/stable/).
- Link another documented name with ``[`compute_basis`](@ref)``. Link only names that appear on the API page; anything else fails the build.

## Add a new function or method to the documentation

- A new **exported** name needs a docstring and an entry in a `@docs` block of `docs/src/api.md`. Without both, the build fails (`checkdocs = :exports` in `docs/make.jl`).
- A new **method** of [`evolve`](@ref) needs its signature added to the `evolve` block of `docs/src/api.md`, for example `evolve(::StirMix.Domain, ::StirMix.SpectralBasis, ::Matrix{Float64}, ::Any)`. Because `evolve` has an overview docstring, the plain name `evolve` in a `@docs` block shows only the overview. A method that is not listed does not appear on the page, and the build does not warn.
- A new **page** goes in `docs/src/`, and in the `pages` list of `docs/make.jl`.

## Check your change

A change to the documentation is ready when:

- `julia --project=docs docs/make.jl` finishes with no warnings or errors;
- the pages you changed look right in `docs/build/`, including math and links;
- the examples you added run;
- in the REPL, `?name` shows the docstring you wrote.

The Documentation workflow runs the same build on every pull request. It does not publish the site.
