"""
    moments(θ, dom, n; dims = :x, atol = 1e-6) -> M[t]
    moments(T, dom, n; dims = :x, atol = 1e-6) -> M[t]

The `n`-th moment along x of the cross-stream-averaged field `θ[t, x]`:

```math
M_n(t) = \\int_{-L_x/2}^{L_x/2} θ(t, x)\\, x^n \\, dx
\\approx \\sum_i θ(t, x_i)\\, x_i^n \\, \\Delta x .
```

`θ` is either given as a matrix `θ[t, x]`, such as the output of
`evolve(...; xs_average = true)`, or computed from a solution `T[t, y, x]` as its
mean over y (`sum` over y divided by `Ny`). The sum is the midpoint rule on the
cell-centred grid `dom.x`, with `Δx = Lx / Nx` and `Lx = 2πL / M` the x period.

Each call with a 3-D `T` computes the y-mean again, a full pass over `T`. For several
moments of a large `T`, compute `θ` once and pass it, or use the `xs_average = true`
output of [`evolve`](@ref).

`M0` is the integral over x and `M0 / Lx` the mean. For `θ ≥ 0`, `M1 / M0` is the
centroid in x and `sqrt(M2/M0 − (M1/M0)^2)` the width of the y-averaged profile
(not the y-average of the width at each y).

# Arguments
- `θ::AbstractMatrix{<:Real}`: the field `θ[t, x]`, of size `(nt, length(dom.x))`;
  or `T::AbstractArray{<:Real, 3}`: the field `T[t, y, x]`, of size
  `(nt, length(dom.y), length(dom.x))`.
- `dom::Domain`: the domain the field was computed on.
- `n::Integer`: the order of the moment, `n ≥ 0`.

# Keywords
- `dims::Symbol = :x`: the direction of the integral. Only `:x` is supported.
- `atol::Real = 1e-6`: values with `|θ| < atol` are left out of the sum. For a 3-D
  `T` the cut applies to the y-average, not to `T`.

# Returns
`M[t]`, the moment at each output time.

# Limitations
- **Periodic x.** The moments are taken about `x = 0`, the centre of the box, as if x
  were unbounded. They are meaningful only while `θ` decays to (near) zero well
  inside `(−Lx/2, Lx/2)`, i.e. for a box long compared with the tracer (`L` large).
  Mass that reaches the ends of the box, which are the same point, makes `M1/M0` and
  the width wrong.
- **`atol`.** With `atol > 0`, `M0` is not the exact integral, and negative values
  smaller in size than `atol` are hidden. To look for negative values, check `T`
  itself (`minimum(T)`), or pass `atol = 0`.
- **Sign.** The centroid and width assume `θ ≥ 0`. With negative values, `M0` can be
  near zero and `M2/M0 − (M1/M0)^2` negative.
- Solutions on a [`RotatedDomain`](@ref StirMix.RotatedDomain) are not supported.

# Examples
```julia
T = evolve(dom, basis, T0, tvals)
M0, M1, M2 = (moments(T, dom, n) for n in 0:2)
width = sqrt.(M2 ./ M0 .- (M1 ./ M0) .^ 2)    # width in x at each time
```
"""
# the checks shared by both methods, run before any work on the data
function _check_moments_args(dims::Symbol, n::Integer)
    dims === :x || throw(ArgumentError(
        "moments supports only dims = :x (the integral along x); got dims = :$dims"))
    n >= 0 || throw(ArgumentError("moments needs n ≥ 0; got n = $n"))
    return nothing
end

function moments(θ::AbstractMatrix{<:Real}, dom::Domain, n::Integer;
        dims::Symbol = :x, atol::Real = 1e-6)
    _check_moments_args(dims, n)
    size(θ, 2) == dom.Nx || throw(DimensionMismatch(
        "θ has size $(size(θ)); the domain needs (nt, $(dom.Nx))"))

    Lx = 2π * dom.L / dom.M
    Δx = Lx / dom.Nx
    M = zeros(promote_type(eltype(θ), typeof(Δx)), size(θ, 1))
    # x outer, t inner: θ is read in memory order
    @inbounds for i in axes(θ, 2)
        wi = Δx * dom.x[i]^n
        @simd for it in axes(θ, 1)
            v = θ[it, i]
            M[it] += ifelse(abs(v) >= atol, v * wi, zero(eltype(M)))
        end
    end
    return M
end

function moments(T::AbstractArray{<:Real, 3}, dom::Domain, n::Integer;
        dims::Symbol = :x, atol::Real = 1e-6)
    _check_moments_args(dims, n)
    size(T, 2) == dom.Ny && size(T, 3) == dom.Nx || throw(DimensionMismatch(
        "T has size $(size(T)); the domain needs (nt, $(dom.Ny), $(dom.Nx))"))
    θ = dropdims(sum(T; dims = 2); dims = 2)
    θ ./= size(T, 2)   # mean over y
    return moments(θ, dom, n; dims, atol)
end
