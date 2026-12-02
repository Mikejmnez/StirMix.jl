# Build the StirMix documentation (TASK-008). Not deployed.
#
#   julia --project=docs -e 'using Pkg; Pkg.instantiate()'    # once; Julia 1.11 or later
#   julia --project=docs docs/make.jl
#
# The output is in docs/build/.
using Documenter
using StirMix

# The figures live in docs/images/ (the README links them there); Documenter only
# serves files under docs/src/, so copy them in for the build.
cp(joinpath(@__DIR__, "images"), joinpath(@__DIR__, "src", "images"); force = true)

makedocs(;
    sitename = "StirMix.jl",
    modules = [StirMix],
    checkdocs = :exports,
    format = Documenter.HTML(; prettyurls = get(ENV, "CI", nothing) == "true"),
    pages = [
        "Home" => "index.md",
        "Theory" => "theory.md",
        "Guide" => "guide.md",
        "API" => "api.md",
        "Developers" => [
            "Guide for contributors" => "developers/index.md",
            "Version control" => "developers/git.md",
            "Contributing to the code" => "developers/code.md",
            "Contributing to the documentation" => "developers/docs.md",
            "Reporting issues" => "developers/issues.md"
        ]
    ])
