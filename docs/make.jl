using Documenter
using StirMix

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
            "Contributing to the code" => "developers/code.md",
            "Contributing to the documentation" => "developers/docs.md",
            "Reporting issues" => "developers/issues.md"
        ]
    ])
