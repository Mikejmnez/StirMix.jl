# Test helpers shared by runtests.jl (not fixtures: see fixtures.jl).

struct ProgressTestTimes{T}
    values::Vector{T}
    delay::Float64
end

ProgressTestTimes(values; delay = 0.12) = ProgressTestTimes(collect(values), delay)

struct SparseTestEntries{T} <: AbstractVector{T}
    len::Int
    entries::Dict{Int, T}
end

Base.size(entries::SparseTestEntries) = (entries.len,)
Base.IndexStyle(::Type{<:SparseTestEntries}) = IndexLinear()
Base.getindex(entries::SparseTestEntries, i::Int) = entries.entries[i]
Base.eachindex(entries::SparseTestEntries) = sort!(collect(keys(entries.entries)))

Base.length(tvals::ProgressTestTimes) = length(tvals.values)

function Base.iterate(tvals::ProgressTestTimes, state = 1)
    state > length(tvals.values) && return nothing
    sleep(tvals.delay)
    return tvals.values[state], state + 1
end

"""
    identical_bases_iter(U, dom, Pe, ft, Ns; nt=1)

Build a `BasesIter`-shaped `NamedTuple` (see `StirMix.compute_bases`) whose
`basis` entries are all constructed from the *same* `Pe`, regardless of how
many distinct time-resampled levels `ft` has. Unlike `compute_bases`, which
scales `Pe` by each distinct magnitude in `ft`, this keeps every basis (and
every entry of `Pes`) identical to a plain `spectral_basis(U, Pe, dom, Ns)`.

This lets tests exercise the `BasesIter`-driven dispatch path in
`solve_explicit`/`evolve_explicit_avg` (interval lookup via `.indT`/`.ivals`,
basis/Pe selection via `.basis`/`.Pes`) while asserting the result is
identical to calling the single-basis method directly with `bases.basis[1]`.
"""
function identical_bases_iter(
        U, dom, Pe::Real, ft::Vector{Float64}, Ns::Integer; nt::Integer = 1)
    nft, _, ivals, vals_pos, ivals_pos = StirMix.time_resample(ft; nt = nt)
    basis = [spectral_basis(U, Pe, dom, Ns; show_progress = false) for _ in vals_pos]
    Pes = fill(Float64(Pe), length(nft))
    indT = StirMix.indt_intervals(ivals)
    return (basis = basis, nft = nft, Pes = Pes,
        vals = vals_pos, ivals = ivals_pos, indT = indT)
end

"""
    rejects(f, fragments...) -> Bool

`true` when `f()` throws an `ArgumentError` whose message contains every one of
`fragments`; `false` when it returns, or throws anything else.
"""
function rejects(f, fragments::AbstractString...)
    err = try
        f()
        nothing
    catch e
        e
    end
    return err isa ArgumentError && all(s -> occursin(s, err.msg), fragments)
end

function capture_stderr(f)
    mktemp() do _, io
        result = redirect_stdout(devnull) do
            redirect_stderr(io) do
                f()
            end
        end

        flush(io)
        seekstart(io)
        return result, read(io, String)
    end
end
