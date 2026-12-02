
"""
    domain(L, M, Nx, Ny) -> Domain

The doubly periodic grid of a shear flow along x that varies in y.

`L` is the **aspect ratio** of the domain: its dimensional length in x divided by its
dimensional length in y. `L = 1` is a square box. In the code's length unit the y
period is 2π, so the x period is `Lx = 2πL / M`. The along-stream wavenumbers are
`2π·K = n·M / L`, `n = 0, …, Nx ÷ 2`.

Internally the spectral code works in the Hill-equation variable `ỹ = y / 2 ∈ [0, π]`
(eigenfunctions `cos(2rỹ)`, `sin(2(r+1)ỹ)`). The grid points are the same in both
coordinates; only the label differs.

# Arguments
- `L::Real`: the aspect ratio.
- `M::Integer`: the cross-stream factor in the periods above. Only `M = 1` is
  supported; other values are not rejected.
- `Nx::Integer`, `Ny::Integer`: the number of grid points in x and y.

# Returns
A [`Domain`](@ref) with the grids:
- `x`: `Nx` **cell-centred** points on the periodic interval `[-Lx/2, Lx/2]`,
  `x_i = -Lx/2 + (i - 1/2)Δx` with `Δx = Lx / Nx`.
- `y`: `Ny` **cell-centred** points in the physical cross-stream coordinate on
  `[0, 2πM]`, `y_j = (j - 1/2)Δy` with `Δy = 2πM / Ny`. Neither wall (`0`, `2πM`) is
  a grid point.
- `K`: the `Nx ÷ 2 + 1` along-stream wavenumbers.

# Examples
```julia
dom = domain(1, 1, 64, 64)      # square box, 64 × 64 points
dom = domain(0.5, 1, 32, 64)    # x half as long as y
```
"""
function domain(L::Real, M::Integer, Nx::Integer, Ny::Integer)
    # L is the aspect ratio; with the y period 2π, the x period is 2πL
    Lx = 2π * L / M
    ω0 = 1 / Lx
    K = ω0 .* (0:(Nx ÷ 2))
    Δx = Lx / Nx
    # create x array with cell-centred points, consistent with y
    x = -Lx / 2 .+ ((1:Nx) .- 0.5) .* Δx
    Δy = 2π * M / Ny
    # create y array with cell-centred points, walls not included
    y = ((1:Ny) .- 0.5) .* Δy
    return Domain(L, M, Nx, Ny, x, y, K)
end

"""
    rot_domain(L, Nx, Ny) -> RotatedDomain

Domain for a shear flow rotated by 90°: the flow is along y (+y for Pe > 0) and varies
in x, on the doubly periodic box `x ∈ [−πL, πL]`, `y ∈ [0, 2π]` of aspect ratio `L`.

# Arguments
- `L::Real`: the aspect ratio. It must be a positive integer, so that the rotated flow
  keeps its physical wavelength and stays periodic and even in x; otherwise an
  `ArgumentError` is thrown.
- `Nx::Integer`, `Ny::Integer`: the number of grid points of the physical frame in x
  and y.

# Returns
A [`RotatedDomain`](@ref) with `phys = domain(L, 1, Nx, Ny)`,
`solver = domain(1/L, 1, Ny, Nx)` and `L`.

# Frames

The solver runs on the rotated and rescaled frame (primes), where the cross-stream
direction is normalised to period 2π (lengths scale by `1/L`):

- `y′ = x/L + π` (cross-stream) and `x′ = (y − π)/L` (along-stream, period `2π/L`),
  so the solver domain is `domain(1/L, 1, Ny, Nx)`, aspect ratio `1/L`, with the
  point counts swapped.
- The cell-centred grids map exactly: `phys.x = L·(solver.y − π)` and
  `phys.y = L·solver.x + π`. A physical field `T(y, x)` is the solver field
  `T′(y′, x′)` with its two axes swapped.
- `Pe′ = Pe·L` and `t′ = t/L²`.

[`compute_basis`](@ref) and [`evolve`](@ref) take a `RotatedDomain` and do these
conversions themselves: their inputs and outputs are in the physical frame.
"""
function rot_domain(L::Real, Nx::Integer, Ny::Integer)
    (isinteger(L) && L > 0) ||
        throw(ArgumentError("rot_domain needs a positive integer aspect ratio L; got L = $L"))
    Li = Int(L)
    return RotatedDomain(domain(Li, 1, Nx, Ny), domain(1 / Li, 1, Ny, Nx), Li)
end

"""
    _ytilde(dom) -> ỹ

The cross-stream grid in the Hill-equation variable `ỹ = dom.y / 2 ∈ (0, π)`, used by
the spectral code. `dom.y` moved to the physical coordinate.
"""
_ytilde(dom::Domain) = dom.y ./ 2

"""
    _y_extension_scale(even_extension) -> 4 or 1

Scale of the y domain under the even periodic extension. The extension doubles the
y domain, so the Hill variable is `y/4` instead of `y/2`: q scales by this factor and
the y eigenvalue (`an/4` and the tail `m²`) by its inverse. `k²` and the mean-flow
shift are unscaled. The single definition of the extension's scale constants
(BUG-005).
"""
_y_extension_scale(even_extension::Bool) = even_extension ? 4 : 1

"""
    even_extension(f, y) -> (f_ext, y_ext)

Even periodic extension of `f` (a vector, or a matrix with y along dim 1) from the
channel `[0, π]` to the period `[0, 2π)`: `f_ext = vcat(f, reverse(f; dims = 1))` on
`y_ext = vcat(y, π .+ y)`. Here `y` is in the Hill-equation variable ỹ (pass
`_ytilde(dom)`, not `dom.y`).

Exact (even about both walls, ỹ = 0 and ỹ = π) only on the cell-centred grid built by
`domain`; on a grid that samples ỹ = 0 it would be even about −Δỹ/2 instead.
Assumes `M = 1`.
"""
function even_extension(f::AbstractVecOrMat, y::AbstractVector)
    size(f, 1) == length(y) ||
        throw(DimensionMismatch("size(f, 1) = $(size(f, 1)) but length(y) = $(length(y))"))
    return vcat(f, reverse(f; dims = 1)), vcat(y, π .+ y)
end

"""
    y_modes(f, dom; extend) -> (γ, γ_o)

Cosine coefficients `γ = [γ_0; γ_1; …]` and sine coefficients `γ_o` in y of `f`
(a vector, or a matrix with y along dim 1, decomposed column by column), truncated to
`Nγ` modes.

- `extend = true` (flows needing the even periodic extension): `f` is mirrored with
  [`even_extension`](@ref) and decomposed on `[0, 2π)`; `Nγ = Ny`.
- `extend = false`: `f` is decomposed as a π-periodic profile in ỹ, i.e. a
  2π-periodic one in the physical `y = 2ỹ`; `Nγ = Ny ÷ 2`.

This is the single y-decomposition used by both paths of `evolve` (the 2-D field and
`xs_average = true`), so the 2-D and the averaged paths always share one extension.
"""
function y_modes(f::AbstractVecOrMat, dom::Domain; extend::Bool)
    ỹ = _ytilde(dom)
    if extend
        f_ext, y_ext = even_extension(f, ỹ)
        χ_0, χ_e, γ_o = normal_mode_decomposition(f_ext, y_ext; Lx = 2π, dim = 1)
        Nγ = length(dom.y)
    else
        χ_0, χ_e, γ_o = normal_mode_decomposition(f, 2 .* ỹ; Lx = 2π, dim = 1)
        Nγ = length(dom.y) ÷ 2
    end
    if f isa AbstractVector
        return vcat(χ_0, χ_e)[1:Nγ], γ_o[1:Nγ]
    else
        return vcat(transpose(χ_0), χ_e)[1:Nγ, :], γ_o[1:Nγ, :]
    end
end
