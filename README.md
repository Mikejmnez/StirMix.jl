# StirMix

[![Build Status](https://github.com/Mikejmnez/StirMix.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/Mikejmnez/StirMix.jl/actions/workflows/CI.yml?query=branch%3Amain)
[![Coverage](https://codecov.io/gh/Mikejmnez/StirMix.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/Mikejmnez/StirMix.jl)
[![Aqua QA](https://juliatesting.github.io/Aqua.jl/dev/assets/badge.svg)](https://github.com/JuliaTesting/Aqua.jl)

Computes exact solutions to the initial value problem of the scalar tracer problem for a wide class of prescribed shear flows. The solutions are doubly periodic, but can be interpreted as **no-flux** in the cross-stream direction, and reentrant in the along-stream direction.

$$
\frac{\partial\theta}{\partial t} +  \mathbf{u}(x, y, t)\cdot\nabla\theta  = \nabla\cdot\left(\kappa(\mathbf{x},t)\nabla\theta \right) + \mathcal{S}(\mathbf{x}, t)
$$
in a doubly-periodic domain. Both $\mathbf{u}(\mathbf{x},t_0)$ and $\kappa(\mathbf{x},t_0)$ are prescribed (kinematic), piecewise integrable functions, and the initial condition should be able to be written as

$$
\theta(\mathbf{x}, t=0) = \sum_{i}^{\infty}f_i(x)g_i(y)
$$
where both $f(x)$ and $g(y)$ are periodic, integrable functions with well-defined Fourier expansion.

### Why written in Julia?

The code to solve the eigenvalue problem was originally written in Python. The Python source code can be found in the [Hills-Eigenvalues](https://github.com/Mikejmnez/Hills-Eigenvalues) repository. We migrated the code to Julia since it supports `BigFloat` precision, something that is unavailable in Python. The equations and formulas used to compute the matrix construction, eigenvector normalization, and eigenfunction computation (and mappings) can be found in our Journal of Fluid Mechanics Paper:

Jiménez-Urias, M. A., &amp; Haine, T. W. N. (2023). On the non-self-adjoint and multiscale character of passive scalar mixing under laminar advection. Journal of Fluid Mechanics, 973, A44. https://doi.org/10.1017/jfm.2023.748.

All computations in the paper above were done with the original Python repository. We found in the original Python code that eigenspectra at `|q|>1000` presented large innacuracies. In `Julia`, `BigFloat` precision extends the range by an order of magnitude in `|q|`.

## Usage
Install via the repl as follows
```julia
] add StirMix
```


```julia
using StirMix

Pe = 100
Nx, Ny = 2000, 500
L, M = 2, 1
Ns = 150

dom = domain(L, M, Nx, Ny)
σ2_0 = 1/100
g_uni = ones(Float64,length(dom.y))
f = @. 1*exp(-(((dom.x)/(sqrt(2*σ2_0))).^2))

T0 = g_uni * transpose(f)
time = range(0; step=0.015, length = 100)

basis = compute_basis(:cos, Pe, dom, 150);
Tc = evolve(dom, basis, T0, time);
```