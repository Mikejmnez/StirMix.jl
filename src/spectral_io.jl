const _SPECTRAL_DATA_SCHEMA_VERSION = 3

# Meaning of `domain_L` in a saved basis.
const _X_PERIOD_CONVENTION = "aspect_ratio"
const _SPECTRAL_IO_MODES = (:compute, :read, :write, :refresh)

# `meta/kind` tells a single basis (`shear_basis`) from a set of bases
# (`shear_iter_bases`); both use the layout of `_write_pooled_file`.
const _SINGLE_BASIS_KIND = "basis"
const _BASES_SET_KIND = "basis_set"

"""
    _normalize_spectral_io(filename, spectral_io) -> (path, mode)

Normalize the local spectral-data I/O options used by `shear_basis`.

`spectral_io` may be a `Symbol` or string-like value and must normalize to one
of `:compute`, `:read`, `:write`, or `:refresh`. A filename is required for all
modes except `:compute`. This helper validates the option shape only; it does
not check whether a file exists or whether stored metadata matches the current
call.
"""
function _normalize_spectral_io(filename, spectral_io)
    mode = spectral_io isa Symbol ? spectral_io : Symbol(spectral_io)
    mode in _SPECTRAL_IO_MODES ||
        throw(ArgumentError("spectral_io must be one of $(_SPECTRAL_IO_MODES); got $(repr(spectral_io))"))

    if filename === nothing
        mode === :compute ||
            throw(ArgumentError("filename is required when spectral_io=$(repr(mode))"))
        return nothing, mode
    end

    filename isa AbstractString ||
        throw(ArgumentError("filename must be a local path string; got $(typeof(filename))"))

    path = String(filename)
    isempty(path) && throw(ArgumentError("filename must not be empty"))

    return path, mode
end

function _stirmix_version_string()
    v = try
        pkgversion(@__MODULE__)
    catch
        nothing
    end

    return v === nothing ? "" : string(v)
end

"""
    _spectral_io_metadata(domain, Pe, Ns, beta0, beta; kwargs...) -> NamedTuple

Build the metadata payload written alongside spectral arrays.

Writes the values for debugging and for future strict validation, but
read mode currently does not validate them with the active `shear_basis`
arguments. Array-valued entries are copied so the metadata snapshot cannot
be mutated by later changes to `domain.K` or the Fourier coefficients.
"""
function _spectral_io_metadata(domain::Domain, Pe, Ns, β0, β;
        precision_policy,
        qc0,
        qc,
        compute_odd::Bool,
        even_extension::Bool)
    return (;
        Pe = Float64(Pe),
        Ns = Ns,
        precision_policy = String(Symbol(precision_policy)),
        qc0 = qc0,
        qc = qc,
        compute_odd = compute_odd,
        even_extension = even_extension,
        domain_L = domain.L,
        domain_M = domain.M,
        domain_Nx = domain.Nx,
        domain_Ny = domain.Ny,
        K = copy(domain.K),
        beta0 = Float64(β0),
        beta = copy(β),
        bigfloat_precision_bits_at_write = precision(BigFloat)
    )
end

"""
    _write_optional_meta!(file, key, value)

Write an optional metadata field to a JLD2 file.

Every optional entry gets a `meta/<key>_isnothing` marker. Non-`nothing` values
also get `meta/<key>`. This keeps `nothing` distinct from a missing metadata
field without relying on JLD2 to serialize `nothing`.
"""
function _write_optional_meta!(f, key::AbstractString, value)
    f["meta/$(key)_isnothing"] = value === nothing
    value === nothing && return nothing

    f["meta/$key"] = value
    return nothing
end

"""
    _spectral_entry_key_width(n) -> Int

The zero-padding width of the group names `pool/<key>/` (largest key `n`) and
`level/<k>/` (`n` levels): `max(6, ndigits(n))`.
"""
function _spectral_entry_key_width(n::Integer)
    n >= 0 || throw(ArgumentError("number of spectral entries must be nonnegative; got $n"))
    return max(6, ndigits(n))
end

function _require_spectral_key(f, key::AbstractString)
    haskey(f, key) ||
        throw(ArgumentError("filename is missing required dataset '$key'"))
    return f[key]
end

function _read_optional_meta(f, key::AbstractString)
    isnothing_key = "meta/$(key)_isnothing"
    Bool(_require_spectral_key(f, isnothing_key)) && return nothing
    return _require_spectral_key(f, "meta/$key")
end

"""
    open_metadata(filename) -> NamedTuple

Read the metadata and storage summary from a local spectral-data JLD2 file.

This is a convenience for inspecting or reusing data written by
`shear_basis(...; filename, spectral_io=:write)`. It returns the stored
call context, including `Pe`, `Ns`, precision settings, domain fields, Fourier
coefficients, and storage facts: `nk` (wavenumbers), `has_odd`, and `nkeys`, the
number of stored eigenpair entries (one per distinct q). Like `spectral_io=:read`,
this function only reads what is in the file; it does not validate the metadata
against a new `shear_basis` call.
"""
function open_metadata(filename::AbstractString)
    isfile(filename) ||
        throw(ArgumentError("filename does not exist: $filename"))

    return jldopen(filename, "r") do f
        _check_spectral_file_version(f, filename)
        _require_file_kind(f, filename, _SINGLE_BASIS_KIND)
        lw = Int(_require_spectral_key(f, "meta/level_key_width"))
        return (;
            schema_version = Int(_require_spectral_key(f, "meta/schema_version")),
            stirmix_version = String(_require_spectral_key(f, "meta/stirmix_version")),
            julia_version = String(_require_spectral_key(f, "meta/julia_version")),
            Pe = Float64(_require_spectral_key(f, "meta/Pe")),
            Ns = _read_optional_meta(f, "Ns"),
            precision_policy = Symbol(_require_spectral_key(f, "meta/precision_policy")),
            qc0 = _read_optional_meta(f, "qc0"),
            qc = _read_optional_meta(f, "qc"),
            compute_odd = Bool(_require_spectral_key(f, "meta/compute_odd")),
            even_extension = Bool(_require_spectral_key(f, "meta/even_extension")),
            domain_L = Float64(_require_spectral_key(f, "meta/domain_L")),
            domain_M = Int(_require_spectral_key(f, "meta/domain_M")),
            domain_Nx = Int(_require_spectral_key(f, "meta/domain_Nx")),
            domain_Ny = Int(_require_spectral_key(f, "meta/domain_Ny")),
            K = Vector{Float64}(_require_spectral_key(f, "meta/K")),
            beta0 = Float64(_require_spectral_key(f, "meta/beta0")),
            beta = Vector{Float64}(_require_spectral_key(f, "meta/beta")),
            bigfloat_precision_bits_at_write = Int(_require_spectral_key(
                f, "meta/bigfloat_precision_bits_at_write")),
            nk = length(_require_spectral_key(f, "$(_level_root(1, lw))map")),
            has_odd = Bool(_require_spectral_key(f, "pool/has_odd")),
            nkeys = length(_require_spectral_key(f, "pool/keys"))
        )
    end
end

"""
    _write_spectral_data(path, basis, meta)

Write a `SpectralBasis` held in memory to a local JLD2 file, in the layout of
[`_write_pooled_file`](@ref) with one level and one pool entry per wavenumber. The
write is atomic. `shear_basis(:write)` does not use it: it writes while it solves.
"""
function _write_spectral_data(path::AbstractString, basis::SpectralBasis, meta)
    nk = length(basis.qs)
    keys = collect(0:(nk - 1))
    has_odd = basis.bn !== nothing && basis.Bk !== nothing
    _write_pooled_file(path, meta; kind = _SINGLE_BASIS_KIND, keys = keys,
        maps = [keys], Pes = [Float64(basis.Pe)], has_odd = has_odd) do sink
        sink(1:nk, basis.qs, basis.an, basis.Ak, basis.bn, basis.Bk)
    end
    return nothing
end

"""
    _atomic_jld2_write(write!, path)

Run `write!(f)` on a new JLD2 file in the directory of `path`, then move it to
`path`. Callers see either the old file or the complete new one; on an error the
temporary file is removed and the error is rethrown.
"""
function _atomic_jld2_write(write!, path::AbstractString)
    dir = dirname(path)
    isempty(dir) && (dir = ".")
    isdir(dir) || mkpath(dir)

    tmp = tempname(dir)
    try
        jldopen(write!, tmp, "w")
        mv(tmp, path; force = true)
    catch
        isfile(tmp) && rm(tmp; force = true)
        rethrow()
    end
    return nothing
end

function _write_version_meta!(f)
    f["meta/schema_version"] = _SPECTRAL_DATA_SCHEMA_VERSION
    f["meta/stirmix_version"] = _stirmix_version_string()
    f["meta/julia_version"] = string(VERSION)
    return nothing
end

# The call context of `_spectral_io_metadata`, written under `meta/`.
function _write_call_meta!(f, meta)
    f["meta/Pe"] = meta.Pe
    _write_optional_meta!(f, "Ns", meta.Ns)
    f["meta/precision_policy"] = meta.precision_policy
    _write_optional_meta!(f, "qc0", meta.qc0)
    _write_optional_meta!(f, "qc", meta.qc)
    f["meta/compute_odd"] = meta.compute_odd
    f["meta/even_extension"] = meta.even_extension
    f["meta/domain_L"] = meta.domain_L
    f["meta/x_period_convention"] = _X_PERIOD_CONVENTION
    f["meta/domain_M"] = meta.domain_M
    f["meta/domain_Nx"] = meta.domain_Nx
    f["meta/domain_Ny"] = meta.domain_Ny
    f["meta/K"] = meta.K
    f["meta/beta0"] = meta.beta0
    f["meta/beta"] = meta.beta
    f["meta/bigfloat_precision_bits_at_write"] = meta.bigfloat_precision_bits_at_write
    return nothing
end

# Rejects files written before the aspect-ratio convention or before the current
# schema. Shared by the single-basis and the set readers.
function _check_spectral_file_version(f, path::AbstractString)
    convention = haskey(f, "meta/x_period_convention") ?
                 String(f["meta/x_period_convention"]) : nothing
    convention == _X_PERIOD_CONVENTION || throw(ArgumentError(
        "spectral data in $path was written with an x period of L, before L " *
        "became the aspect ratio (x period 2πL); recompute it with " *
        "spectral_io = :write"))
    schema = Int(_require_spectral_key(f, "meta/schema_version"))
    schema ≥ _SPECTRAL_DATA_SCHEMA_VERSION || throw(ArgumentError(
        "spectral data in $path has schema version $schema; this version of " *
        "StirMix reads schema $(_SPECTRAL_DATA_SCHEMA_VERSION) (one stored entry per " *
        "distinct q); recompute it with spectral_io = :write"))
    return nothing
end

function _require_file_kind(f, path::AbstractString, kind::AbstractString)
    stored = String(_require_spectral_key(f, "meta/kind"))
    stored == kind && return nothing
    throw(ArgumentError(kind == _SINGLE_BASIS_KIND ?
                        "$path holds a set of bases (compute_basis with ft), not a single basis; " *
                        "read it with compute_basis(flow, Pe, dom, ft, Ns; filename, " *
                        "spectral_io = :read)" :
                        "$path holds a single spectral basis, not a set of bases (compute_basis " *
                        "with ft); read it with compute_basis(flow, Pe, dom, Ns; filename, " *
                        "spectral_io = :read)"))
end

"""
    _check_spectral_metadata(f, path, expected; has_odd)

Compare the call metadata stored under `meta/` with `expected`, the
`_spectral_io_metadata` of the current call. Every field that
changes the basis is compared, and all mismatches are reported together in one
`ArgumentError` that gives the stored and the requested value of each.

- exact: `Pe` (sign included), `Ns` (`nothing` = adaptive), `precision_policy`,
  `even_extension`, `domain_L`, `domain_M`, `domain_Nx`, `domain_Ny`, `K`;
- to round-off: `beta0` and `beta` (`atol = 1e-12·max(1, norm(stored))`), which
  the call recomputes from its flow;
- only for `precision_policy = :mixed`: `qc0`, `qc` and the BigFloat precision,
  which `:float64` does not use;
- odd modes: a mismatch only when the call needs them (`expected.compute_odd`) and
  the file has none (`has_odd = false`).
"""
function _check_spectral_metadata(f, path::AbstractString, expected; has_odd::Bool)
    bad = String[]
    stored(key) = _require_spectral_key(f, "meta/$key")
    function differ!(name, s, r)
        if s isa AbstractVector && r isa AbstractVector
            # arrays: say how they differ rather than printing them
            push!(bad,
                length(s) == length(r) ?
                "$name differs (max |stored − requested| = " *
                "$(maximum(abs.(s .- r))))" :
                "$name stored length $(length(s)), requested length $(length(r))")
        else
            push!(bad, "$name stored $(repr(s)), requested $(repr(r))")
        end
    end

    Pe = Float64(stored("Pe"))
    Pe == Float64(expected.Pe) || differ!("Pe", Pe, Float64(expected.Pe))
    Ns = _read_optional_meta(f, "Ns")
    same_Ns = Ns === nothing ? expected.Ns === nothing :
              expected.Ns !== nothing && Ns == expected.Ns
    same_Ns || differ!("Ns", Ns, expected.Ns)

    L = Float64(stored("domain_L"))
    L == Float64(expected.domain_L) || differ!("domain_L", L, Float64(expected.domain_L))
    for key in (:domain_M, :domain_Nx, :domain_Ny)
        s = Int(stored(String(key)))
        s == getfield(expected, key) || differ!(String(key), s, getfield(expected, key))
    end
    K = Vector{Float64}(stored("K"))
    K == expected.K || differ!("K", K, expected.K)

    β0 = Float64(stored("beta0"))
    β = Vector{Float64}(stored("beta"))
    atol = 1e-12 * max(1.0, abs(β0), norm(β))
    isapprox(β0, expected.beta0; atol = atol, rtol = 0) ||
        differ!("beta0", β0, expected.beta0)
    (length(β) == length(expected.beta) &&
     isapprox(β, expected.beta; atol = atol, rtol = 0)) ||
        differ!("beta (flow coefficients)", β, expected.beta)
    ext = Bool(stored("even_extension"))
    ext == expected.even_extension ||
        differ!("even_extension", ext, expected.even_extension)

    policy = String(stored("precision_policy"))
    policy == expected.precision_policy ||
        differ!("precision_policy", Symbol(policy), Symbol(expected.precision_policy))
    if policy == expected.precision_policy == "mixed"
        qc0 = _read_optional_meta(f, "qc0")
        isequal(qc0, expected.qc0) || differ!("qc0", qc0, expected.qc0)
        qc = _read_optional_meta(f, "qc")
        isequal(qc, expected.qc) || differ!("qc", qc, expected.qc)
        bits = Int(stored("bigfloat_precision_bits_at_write"))
        bits == expected.bigfloat_precision_bits_at_write ||
            differ!("BigFloat precision (bits)", bits,
                expected.bigfloat_precision_bits_at_write)
    end

    expected.compute_odd && !has_odd &&
        push!(bad, "odd modes: the file has none, the call needs them")

    isempty(bad) || throw(ArgumentError(
        "spectral data in $path does not match the call: " * join(bad, "; ")))
    return nothing
end

_level_root(k::Integer, width::Integer) = "level/$(lpad(k, width, '0'))/"
_pool_root(key::Integer, width::Integer) = "pool/$(lpad(key, width, '0'))/"

# Write one chunk of `_solve_q_bands` to the pool of the open file (see `_PoolSink`).
function (s::_PoolSink)(idx, qs, an, Ak, bn, Bk)
    s.has_odd && (bn === nothing || Bk === nothing) &&
        throw(ArgumentError("the file stores odd modes but a chunk has none"))
    for (j, i) in enumerate(idx)
        s.written[i] && throw(ArgumentError("pool key $(s.keys[i]) written twice"))
        root = _pool_root(s.keys[i], s.width)
        s.f["$(root)q"] = qs[j]
        s.f["$(root)an"] = an[j]
        s.f["$(root)Ak"] = Ak[j]
        if s.has_odd
            s.f["$(root)bn"] = bn[j]
            s.f["$(root)Bk"] = Bk[j]
        end
        s.written[i] = true
    end
    return nothing
end

"""
    _write_pooled_file(solve!, path, meta; kind, keys, maps, Pes,
        has_odd=meta.compute_odd, nt=nothing, levels=nothing)

Write a spectral-data file while `solve!(sink)` produces its entries.

Layout, the same for a single basis and a set of bases:
- `meta/…`: the call context `meta` (`_spectral_io_metadata`), the version fields,
  `meta/kind` (`"basis"` or `"basis_set"`), `meta/run_id` (a random id of this write,
  which handles check), `meta/nlevels`, `meta/level_key_width`,
  and for a set `meta/nt` and `meta/levels`;
- `pool/<key>/{q, an, Ak[, bn, Bk]}`: one eigenpair entry per distinct key, with
  `pool/keys`, `pool/key_width` and `pool/has_odd`;
- `level/<k>/map`: the pool key of each wavenumber of level `k`, with
  `level/<k>/meta/Pe` (`Pes[k]`) and `level/<k>/meta/even_extension`.

`keys[i]` is the pool key of solve index `i`, and `solve!` must call
`sink(idx, qs, an, Ak, bn, Bk)` (see `_solve_q_bands`) so that every index is written
exactly once. Each entry is written when its chunk is done and not kept (NFR-001).
Returns the run id.
The write is atomic: everything goes to a temporary file that is moved to `path`
only after the last entry, so an interrupted run leaves `path` as it was. The
layout is not stable (IC-003).
"""
function _write_pooled_file(solve!, path::AbstractString, meta;
        kind::AbstractString, keys::AbstractVector{<:Integer},
        maps::AbstractVector{<:AbstractVector{<:Integer}}, Pes::AbstractVector{<:Real},
        has_odd::Bool = meta.compute_odd, nt = nothing, levels = nothing)
    length(maps) == length(Pes) || throw(ArgumentError(
        "got $(length(maps)) level maps for $(length(Pes)) Péclet numbers"))
    allunique(keys) || throw(ArgumentError("pool keys must be distinct"))
    keyset = Set(keys)
    all(m -> all(in(keyset), m), maps) ||
        throw(ArgumentError("a level map names a key that is not in the pool"))
    (kind == _BASES_SET_KIND) == (nt !== nothing && levels !== nothing) ||
        throw(ArgumentError("nt and levels are given for a set of bases only"))

    keys = Vector{Int}(keys)
    width = _spectral_entry_key_width(isempty(keys) ? 0 : maximum(keys))
    lw = _spectral_entry_key_width(length(maps))
    run_id = bytes2hex(rand(RandomDevice(), UInt8, 16))

    _atomic_jld2_write(path) do f
        f["meta/kind"] = String(kind)
        f["meta/run_id"] = run_id
        _write_version_meta!(f)
        _write_call_meta!(f, meta)
        if kind == _BASES_SET_KIND
            f["meta/nt"] = Int(nt)
            f["meta/levels"] = Vector{Float64}(levels)
        end
        f["meta/nlevels"] = length(maps)
        f["meta/level_key_width"] = lw
        for (k, (map_k, Pe_k)) in enumerate(zip(maps, Pes))
            root = _level_root(k, lw)
            f["$(root)meta/Pe"] = Float64(Pe_k)
            f["$(root)meta/even_extension"] = meta.even_extension
            f["$(root)map"] = Vector{Int}(map_k)
        end
        f["pool/keys"] = keys
        f["pool/key_width"] = width
        f["pool/has_odd"] = has_odd

        sink = _PoolSink(f, keys, width, has_odd, falses(length(keys)))
        solve!(sink)
        all(sink.written) || throw(ArgumentError(
            "$(count(!, sink.written)) of $(length(keys)) pool entries were not written"))
    end
    return run_id
end

# Level `k` of an open schema-3 file. `cache` maps a pool key to its loaded entry, so
# levels read with the same cache share the objects of a shared q, as `:compute` does.
function _read_pooled_level(f, k::Integer, β0, β; cache::AbstractDict = Dict{Int, Any}())
    lw = Int(_require_spectral_key(f, "meta/level_key_width"))
    width = Int(_require_spectral_key(f, "pool/key_width"))
    has_odd = Bool(_require_spectral_key(f, "pool/has_odd"))
    root = _level_root(k, lw)
    map_k = Vector{Int}(_require_spectral_key(f, "$(root)map"))
    nk = length(map_k)

    qs = Vector{Union{ComplexF64, Complex{BigFloat}}}(undef, nk)
    an = Vector{Any}(undef, nk)
    Ak = Vector{Any}(undef, nk)
    bn = has_odd ? Vector{Any}(undef, nk) : nothing
    Bk = has_odd ? Vector{Any}(undef, nk) : nothing
    for (n, key) in enumerate(map_k)
        e = get!(cache, key) do
            r = _pool_root(key, width)
            (; q = _require_spectral_key(f, "$(r)q"),
                an = _require_spectral_key(f, "$(r)an"),
                Ak = _require_spectral_key(f, "$(r)Ak"),
                bn = has_odd ? _require_spectral_key(f, "$(r)bn") : nothing,
                Bk = has_odd ? _require_spectral_key(f, "$(r)Bk") : nothing)
        end
        qs[n] = e.q
        an[n] = e.an
        Ak[n] = e.Ak
        if has_odd
            bn[n] = e.bn
            Bk[n] = e.Bk
        end
    end
    Pe_k = Float64(_require_spectral_key(f, "$(root)meta/Pe"))
    ext_k = Bool(_require_spectral_key(f, "$(root)meta/even_extension"))
    return SpectralBasis(qs, β0, β, an, bn, Ak, Bk, Pe_k, ext_k)
end

"""
    _read_spectral_data(path; expected=nothing) -> SpectralBasis

Read a local JLD2 spectral-data file and reconstruct a `SpectralBasis`.

It checks the x-period convention, the schema version, the file kind and that the
required datasets exist. With `expected` (the `_spectral_io_metadata` of the call, as
`shear_basis` passes it), it also compares the stored metadata with the call
through `_check_spectral_metadata` and throws on a mismatch. `nothing`
skips that comparison; it is for internal use and tests only.
"""
function _read_spectral_data(path::AbstractString; expected = nothing)
    isfile(path) ||
        throw(ArgumentError("filename does not exist: $path"))

    return jldopen(path, "r") do f
        _check_spectral_file_version(f, path)
        _require_file_kind(f, path, _SINGLE_BASIS_KIND)
        expected === nothing || _check_spectral_metadata(f, path, expected;
            has_odd = Bool(_require_spectral_key(f, "pool/has_odd")))
        _read_pooled_level(f, 1, _read_flow(f)...)
    end
end

"""
    _read_bases_set(path; nt, Pe, levels, expected=nothing) -> Vector{SpectralBasis}

Read every level of a set of bases written by `shear_iter_bases`, after checking that
the file matches the call: it is a set file (not a single basis), its version is
current, and its stored `nt`, base `Pe` and levels equal the requested ones. Each
mismatch throws an `ArgumentError` naming the stored and the requested value.
Levels that share a q share its loaded eigenpairs.

With `expected` (the `_spectral_io_metadata` of the call at the base `Pe`, as
`shear_iter_bases` passes it), the stored flow, domain, `Ns` and solver settings are
also compared with the call through `_check_spectral_metadata`.
"""
function _read_bases_set(path::AbstractString; nt::Integer, Pe::Real,
        levels::AbstractVector{<:Real}, expected = nothing)
    isfile(path) ||
        throw(ArgumentError("filename does not exist: $path"))

    return jldopen(path, "r") do f
        _check_spectral_file_version(f, path)
        _require_file_kind(f, path, _BASES_SET_KIND)

        stored_nt = Int(_require_spectral_key(f, "meta/nt"))
        stored_nt == nt || throw(ArgumentError(
            "the set of bases in $path was written with nt = $stored_nt; " *
            "requested nt = $nt"))
        stored_Pe = Float64(_require_spectral_key(f, "meta/Pe"))
        stored_Pe == Float64(Pe) || throw(ArgumentError(
            "the set of bases in $path was written with Pe = $stored_Pe; " *
            "requested Pe = $(Float64(Pe))"))
        stored_levels = Vector{Float64}(_require_spectral_key(f, "meta/levels"))
        stored_levels == levels || throw(ArgumentError(
            "the set of bases in $path has amplitude levels $stored_levels; " *
            "requested levels $(collect(levels))"))

        n = Int(_require_spectral_key(f, "meta/nlevels"))
        n == length(stored_levels) || throw(ArgumentError(
            "the set of bases in $path stores $n bases for " *
            "$(length(stored_levels)) levels"))
        expected === nothing || _check_spectral_metadata(f, path, expected;
            has_odd = Bool(_require_spectral_key(f, "pool/has_odd")))
        _read_all_levels(f, n)
    end
end

# `(β0, β)`, the flow coefficients shared by every level of a file.
function _read_flow(f)
    (Float64(_require_spectral_key(f, "meta/beta0")),
        Vector{Float64}(_require_spectral_key(f, "meta/beta")))
end

# Every level of an open file, sharing the loaded entry of a shared q.
function _read_all_levels(f, n::Integer)
    β0, β = _read_flow(f)
    cache = Dict{Int, Any}()
    return SpectralBasis[_read_pooled_level(f, k, β0, β; cache = cache) for k in 1:n]
end

# Run `g(f)` on the file of a handle, after checking that it is still the file the
# handle was written with (plan open question 4).
function _open_handle_file(g, path::AbstractString, run_id::AbstractString)
    isfile(path) || throw(ArgumentError(
        "the spectral data file $path no longer exists; recompute it with " *
        "spectral_io = :write"))
    return jldopen(path, "r") do f
        stored = haskey(f, "meta/run_id") ? String(f["meta/run_id"]) : nothing
        stored == run_id || throw(ArgumentError(
            "$path has been overwritten since this handle was returned (run id " *
            "$(repr(stored)), handle $(repr(run_id))); use the value returned by " *
            "the call that wrote it, or read it with spectral_io = :read"))
        g(f)
    end
end

Base.size(levels::_FileLevels) = (levels.n,)
Base.IndexStyle(::Type{_FileLevels}) = IndexLinear()

function Base.getindex(levels::_FileLevels, k::Int)
    @boundscheck checkbounds(levels, k)
    return _open_handle_file(levels.path, levels.run_id) do f
        _read_pooled_level(f, k, _read_flow(f)...)
    end
end

# Printing must not load the levels from the file.
function Base.show(io::IO, levels::_FileLevels)
    print(io, "<", levels.n, " levels in ", repr(levels.path), ">")
end
function Base.show(io::IO, ::MIME"text/plain", levels::_FileLevels)
    print(io, levels.n, "-element vector of SpectralBasis, loaded on use from ",
        levels.path)
end

"""
    load_basis(basis) -> SpectralBasis
    load_basis(bases::BasesIter) -> BasesIter

Load into memory what `compute_basis(...; filename, spectral_io = :write)` returned.

- A single basis (`SavedBasis`) gives the `SpectralBasis` read from its file.
- A set of bases gives the same `BasesIter` with every level in memory, levels that
  share a q sharing its eigenpairs.

Either throws if the file was removed or overwritten since it was written. A value
already in memory is returned as it is. Loading once is faster when a basis is evolved
many times: `evolve` reloads a `SavedBasis`, and each level of a set, on every use.
"""
load_basis(basis::SpectralBasis) = basis

load_basis(basis::SavedBasis) =
    _open_handle_file(basis.path, basis.run_id) do f
        _read_pooled_level(f, 1, _read_flow(f)...)
    end

function load_basis(bases::BasesIter)
    levels = bases.basis
    levels isa _FileLevels || return bases
    loaded = _open_handle_file(levels.path, levels.run_id) do f
        _read_all_levels(f, levels.n)
    end
    return merge(bases, (; basis = loaded))
end
