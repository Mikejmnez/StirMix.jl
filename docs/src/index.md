# StirMix.jl

Computes exact solution to the initial value problem of the scalar tracer problem for a wide class of prescribed shear flows. The solutions are doubly periodic, but can be interpreted as **no-flux** in the cross-stream direction, and reentrant in the along-stream direction.

```math
\frac{\partial\theta}{\partial t} +  \mathbf{u}(x, y, t)\cdot\nabla\theta  = \nabla\cdot\left(\kappa(\mathbf{x},t)\nabla\theta \right) + \mathcal{S}(\mathbf{x}, t)
```

in a doubly-periodic domain. Both ``\mathbf{u}(\mathbf{x},t_0)`` and ``\kappa(\mathbf{x},t_0)`` are prescribed (kinematic), piecewise integrable functions, and the initial condition should be able to be written as a linear combination of separable functions according to

```math
\theta(\mathbf{x}, t=0) = \sum_{i}^{\infty}f_i(x)g_i(y)
```

where both ``f(x)`` and ``g(y)`` are periodic, integrable functions with well-defined Fourier expansion.

## Installation

StirMix is not registered. Install it from its repository:

```julia
using Pkg
Pkg.add(url = "https://github.com/Mikejmnez/StirMix.jl")
```

## A minimal example

```julia
using StirMix

dom = domain(1, 1, 64, 64)                    # square box, 64 × 64 points
basis = compute_basis(:cos, 100.0, dom, 40; compute_odd = true)

T0 = [exp(-((y - π)^2 + x^2)) for y in dom.y, x in dom.x]
T = evolve(dom, basis, T0, 0:0.01:1)          # T[t, y, x]
```

See the [API](api.md) for every function, and [Theory](theory.md) for the method.
