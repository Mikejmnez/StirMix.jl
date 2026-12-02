
"""
    Domain

The periodic grid on which bases are built and solutions are returned. Build it with
[`domain`](@ref); do not call the constructor directly.

# Fields
- `L::Float64`: the aspect ratio, x length over y length.
- `M::Int`: the cross-stream factor of [`domain`](@ref). Only `M = 1` is supported.
- `Nx::Int`, `Ny::Int`: the number of grid points in x and y.
- `x::Vector{Float64}`: `Nx` cell-centred points on `[-πL/M, πL/M]`.
- `y::Vector{Float64}`: `Ny` cell-centred points on `[0, 2πM]`, walls excluded.
- `K::Vector{Float64}`: the along-stream wavenumbers `K[k] = (k - 1)·M/(2πL)`, for
  `k = 1, …, Nx ÷ 2 + 1`. The angular wavenumber of mode `k` is `2π·K[k]`.
"""
struct Domain
    L::Float64
    M::Int
    Nx::Int
    Ny::Int
    x::Vector{Float64}
    y::Vector{Float64}
    K::Vector{Float64}
end

"""
    RotatedDomain

A shear flow rotated by 90° (flow along y, shear in x) on a box of integer aspect ratio
`L`, carried in two frames. Build it with [`rot_domain`](@ref), which describes how
the frames map onto each other.

# Fields
- `phys::Domain`: the physical frame, `domain(L, 1, Nx, Ny)`.
- `solver::Domain`: the frame the solver runs in, `domain(1/L, 1, Ny, Nx)`.
- `L::Int`: the aspect ratio of `phys`.
"""
struct RotatedDomain
    phys::Domain
    solver::Domain
    L::Int
end

"""
    SpectralBasis

The eigenpairs of a shear flow at one Péclet number, for every along-stream
wavenumber of a [`Domain`](@ref). Build it with [`compute_basis`](@ref); pass it to
[`evolve`](@ref).

# Fields
- `qs`: the Hill-equation parameter `q` of each wavenumber, one entry per `dom.K`.
- `β0::Float64`, `β::Vector{Float64}`: the cosine coefficients of the flow. Its mean is
  `β0/2`.
- `an`, `Ak`: the eigenvalues and eigenvectors of the even (cosine) cross-stream modes,
  one entry per wavenumber.
- `bn`, `Bk`: the same for the odd (sine) modes, or `nothing` when they were not
  computed (`compute_odd = false`).
- `Pe::Float64`: the Péclet number, with its sign. The eigenpairs are computed at
  `abs(Pe)`; a negative `Pe` is applied by the solver.
- `even_extension::Bool`: whether the flow needed the even periodic extension. The
  basis then lives on a cross-stream domain twice as long.
"""
struct SpectralBasis
    qs::Any
    β0::Float64
    β::Vector{Float64}
    an::Any
    bn::Any
    Ak::Any
    Bk::Any
    Pe::Float64
    even_extension::Bool
end

struct AvgModeWork{T}
    A0::Vector{T}
    λ::Vector{T}
    γproj::Vector{T}
    e::Vector{T}
end

# thread-safe progress advance; `advance(n)` moves the meter n steps
struct _ProgressAdvance{P}
    p::P
    processed::Base.RefValue{Int}
    lock::ReentrantLock
end

"""
    _PoolSink

The sink of `_solve_q_bands` under `spectral_io = :write`: it writes each solved
entry to `pool/<key>/` of the open file `f` as soon as its chunk is done, and keeps
nothing (NFR-001). `keys[i]` is the pool key of solve index `i`; `written[i]` records
that it was written, so a missing or repeated entry is caught before the file is
moved into place. Its call method is in `spectral_io.jl`.
"""
struct _PoolSink{F}
    f::F
    keys::Vector{Int}
    width::Int
    has_odd::Bool
    written::BitVector
end

"""
    SavedBasis

A spectral basis that lives in a file. `compute_basis(...; filename, spectral_io =
:write)` (or `:refresh`) returns it in place of a [`SpectralBasis`](@ref), so that the
eigenpairs are not held in memory. [`evolve`](@ref) and
[`renewing_flows`](@ref) load the basis from the file when they are called;
[`load_basis`](@ref) loads it into memory once.

The file must stay at `path` and must not be overwritten: a run id written into the
file is checked on every load, and a load from a missing or different file throws.

# Fields
- `path::String`: the absolute path of the file.
- `run_id::String`: the id of the write that made the file.
- `Pe::Float64`, `even_extension::Bool`: as in [`SpectralBasis`](@ref).
"""
struct SavedBasis
    path::String
    run_id::String
    Pe::Float64
    even_extension::Bool
end

"""
    _FileLevels <: AbstractVector{SpectralBasis}

The levels of a set of bases that lives in a file, the `basis` field of the
[`BasesIter`](@ref) returned under `spectral_io = :write`. `levels[k]` loads
level `k` from the file each time it is indexed, after checking the run id as
[`SavedBasis`](@ref) does, and keeps nothing. Its methods are in `spectral_io.jl`.
"""
struct _FileLevels <: AbstractVector{SpectralBasis}
    path::String
    run_id::String
    n::Int
end

"""
    BasesIter

A set of [`SpectralBasis`](@ref) for a flow whose amplitude varies in time, one basis
per amplitude level. Build it with the `ft` form of [`compute_basis`](@ref); pass it to
[`evolve`](@ref). It is a `NamedTuple`.

# Fields
- `basis::AbstractVector{SpectralBasis}`: the basis of each level, in the order of
  `vals`. A `Vector` in memory, or, under `spectral_io = :write`, a vector that loads
  each level from the file when it is indexed (see [`load_basis`](@ref)).
- `nft::Vector{Float64}`: the amplitude `ft` rounded to the levels, one entry per time.
- `Pes::Vector{Float64}`: `Pe .* nft`, the signed Péclet number at each time.
- `vals::Vector{Float64}`: the levels `0:Δ:1`, `Δ = 2^-nt`.
- `ivals::Vector{Int}`: for each time, the index in `vals` of `abs(nft)`.
- `indT::Vector{Tuple{Int, Int}}`: the runs `(first, last)` of consecutive times at
  the same signed level.
"""
const BasesIter = NamedTuple{
    (:basis, :nft, :Pes, :vals, :ivals, :indT),
    <:Tuple{AbstractVector{SpectralBasis}, Vector{Float64}, Vector{Float64},
        Vector{Float64}, Vector{Int}, Vector{Tuple{Int, Int}}}
}
