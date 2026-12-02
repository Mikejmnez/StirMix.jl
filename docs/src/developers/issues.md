# Reporting issues

Bugs, feature requests, and questions go to the [issue tracker](https://github.com/Mikejmnez/StirMix.jl/issues).

Before opening an issue:

- Read the relevant part of this documentation, in particular the docstring of the function involved (in the REPL: `?compute_basis`, `?evolve`).
- Search the existing issues, open and closed.

A good bug report includes:

- A minimal example that reproduces the problem: the `domain`, `compute_basis` and `evolve` calls, with the smallest grid and number of modes that still show it.
- What you expected, and what happened instead, with the full error message if there is one.
- Your Julia version (`versioninfo()`) and the StirMix version or commit.
