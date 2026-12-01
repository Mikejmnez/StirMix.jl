const _SPECTRAL_DATA_SCHEMA_VERSION = 2

# Meaning of `domain_L` in a saved basis.
const _X_PERIOD_CONVENTION = "aspect_ratio"
const _SPECTRAL_IO_MODES = (:compute, :read, :write, :refresh)

"""
    _normalize_spectral_io(filename, spectral_io) -> (path, mode)

Normalize the local spectral-data I/O options used by `spectral_basis`.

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
read mode currently does not validate them with the active `spectral_basis`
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
    _write_spectral_entries!(file, name, values)

Write a ragged vector of spectral entries into `data/<name>`.

The adaptive eigensolve produces vectors and matrices whose sizes can vary with
q, so entries are stored one dataset per q-index instead of as one dense array.
Keys are zero-padded to keep the on-disk layout easy to inspect. The key width
is computed from the number of entries as `max(6, ndigits(length(values)))`, so
small files keep keys like `000001`, while files with one million or more
entries use wider keys. The chosen width is stored in `data/<name>/key_width`.

`root` is a group prefix ending in `/` (for example `"level/000001/"` in a file of
bases written by `compute_bases`). The default `""` gives the single-basis layout.
"""
function _write_spectral_entries!(
        f, name::AbstractString, values; root::AbstractString = "")
    width = _spectral_entry_key_width(length(values))
    f["$(root)data/$name/length"] = length(values)
    f["$(root)data/$name/key_width"] = width
    for k in eachindex(values)
        f[_spectral_entry_key(name, k, width; root = root)] = values[k]
    end
    return nothing
end

"""
    _spectral_entry_key_width(n) -> Int

Return the zero-padding width for `n` spectral entries.

The width is based on the number of q-indexed entries, not the q values. It is
`max(6, ndigits(n))`, so existing small-file keys stay six digits wide and very
large sweeps widen automatically.
"""
function _spectral_entry_key_width(n::Integer)
    n >= 0 || throw(ArgumentError("number of spectral entries must be nonnegative; got $n"))
    return max(6, ndigits(n))
end

"""
    _spectral_entry_key(name, k, width=6) -> String

Build the JLD2 dataset key for entry `k` in ragged entry group `name`.

`width` is normally the value from `_spectral_entry_key_width(length(values))`
and is stored as `data/<name>/key_width` when writing. The default width of 6
keeps reads compatible with files written before `key_width` existed.
"""
function _spectral_entry_key(name::AbstractString, k::Integer, width::Integer = 6;
        root::AbstractString = "")
    width > 0 ||
        throw(ArgumentError("spectral entry key width must be positive; got $width"))
    return "$(root)data/$name/$(lpad(k, width, '0'))"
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

function _read_spectral_key_width(f, name::AbstractString; root::AbstractString = "")
    width_key = "$(root)data/$name/key_width"
    return haskey(f, width_key) ? Int(f[width_key]) : 6
end

"""
    _read_spectral_entries(file, name, n) -> Vector{Any}

Read `n` ragged spectral entries from `data/<name>`.

This helper performs schema-presence checks only. It does not validate element
types, dimensions, or parameter metadata. New files store
`data/<name>/key_width`; files written before that field existed are read with
the original width of 6. `root` is the group prefix of `_write_spectral_entries!`.
"""
function _read_spectral_entries(f, name::AbstractString, n::Integer;
        root::AbstractString = "")
    values = Vector{Any}(undef, n)
    width = _read_spectral_key_width(f, name; root = root)
    for k in 1:n
        values[k] = _require_spectral_key(
            f, _spectral_entry_key(name, k, width; root = root))
    end
    return values
end

"""
    open_metadata(filename) -> NamedTuple

Read the metadata and storage summary from a local spectral-data JLD2 file.

This is a convenience for inspecting or reusing data written by
`spectral_basis(...; filename, spectral_io=:write)`. It returns the stored
call context, including `Pe`, `Ns`, precision settings, domain fields, Fourier
coefficients, and storage facts such as `nk`, `has_odd`, and per-group
`key_widths`. Like `spectral_io=:read`, this function only reads what is in the
file; it does not validate the metadata against a new `spectral_basis` call.
"""
function open_metadata(filename::AbstractString)
    isfile(filename) ||
        throw(ArgumentError("filename does not exist: $filename"))

    return jldopen(filename, "r") do f
        _reject_bases_set_file(f, filename)
        has_odd = Bool(_require_spectral_key(f, "data/has_odd"))
        key_widths = has_odd ?
                     (;
            qs = _read_spectral_key_width(f, "qs"),
            an = _read_spectral_key_width(f, "an"),
            Ak = _read_spectral_key_width(f, "Ak"),
            bn = _read_spectral_key_width(f, "bn"),
            Bk = _read_spectral_key_width(f, "Bk")
        ) :
                     (;
            qs = _read_spectral_key_width(f, "qs"),
            an = _read_spectral_key_width(f, "an"),
            Ak = _read_spectral_key_width(f, "Ak")
        )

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
            nk = Int(_require_spectral_key(f, "data/nk")),
            has_odd = has_odd,
            key_widths = key_widths
        )
    end
end

"""
    _write_spectral_data(path, basis, meta)

Write a `SpectralBasis` to a local JLD2 file.

The file stores explicit metadata and spectral arrays rather than serializing
the `SpectralBasis` struct directly. Data is written to a temporary file in the
target directory and then moved into place, so callers either see the old file
or the complete new file. This function is meant to run after spectral
computation, never inside the threaded q-batch loop.
"""
function _write_spectral_data(path::AbstractString, basis::SpectralBasis, meta)
    _atomic_jld2_write(path) do f
        _write_version_meta!(f)
        _write_call_meta!(f, meta)
        _write_basis_arrays!(f, basis)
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

# The spectral arrays of one basis, under `<root>data/`.
function _write_basis_arrays!(f, basis::SpectralBasis; root::AbstractString = "")
    has_odd = basis.bn !== nothing && basis.Bk !== nothing
    f["$(root)data/nk"] = length(basis.qs)
    f["$(root)data/has_odd"] = has_odd
    _write_spectral_entries!(f, "qs", basis.qs; root = root)
    _write_spectral_entries!(f, "an", basis.an; root = root)
    _write_spectral_entries!(f, "Ak", basis.Ak; root = root)

    if has_odd
        _write_spectral_entries!(f, "bn", basis.bn; root = root)
        _write_spectral_entries!(f, "Bk", basis.Bk; root = root)
    end
    return nothing
end

# Inverse of `_write_basis_arrays!`: `(qs, an, bn, Ak, Bk)`, with `bn`/`Bk` `nothing`
# when the basis has no odd modes.
function _read_basis_arrays(f; root::AbstractString = "")
    nk = Int(_require_spectral_key(f, "$(root)data/nk"))
    has_odd = Bool(_require_spectral_key(f, "$(root)data/has_odd"))

    qs = _read_spectral_entries(f, "qs", nk; root = root)
    an = _read_spectral_entries(f, "an", nk; root = root)
    Ak = _read_spectral_entries(f, "Ak", nk; root = root)
    bn = has_odd ? _read_spectral_entries(f, "bn", nk; root = root) : nothing
    Bk = has_odd ? _read_spectral_entries(f, "Bk", nk; root = root) : nothing
    return qs, an, bn, Ak, Bk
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
        "spectral data in $path has schema version $schema, written before the " *
        "even-extension scaling fix (schema $(_SPECTRAL_DATA_SCHEMA_VERSION)); " *
        "recompute it with spectral_io = :write"))
    return nothing
end

# A file of bases written by `compute_bases` carries `meta/kind`; a single-basis
# file does not (its layout predates the marker and is left unchanged).
const _BASES_SET_KIND = "basis_set"

_is_bases_set_file(f) = haskey(f, "meta/kind") && String(f["meta/kind"]) == _BASES_SET_KIND

function _reject_bases_set_file(f, path::AbstractString)
    _is_bases_set_file(f) && throw(ArgumentError(
        "$path holds a set of bases written by compute_bases, not a single basis; " *
        "read it with compute_bases(...; filename, spectral_io = :read)"))
    return nothing
end

"""
    _check_spectral_metadata(f, path, expected; has_odd)

Compare the call metadata stored under `meta/` with `expected`, the
`_spectral_io_metadata` of the current call (FR-010, BUG-009). Every field that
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

Not compared: `parallel`, `show_progress` and `sweep_chunk_size`, which do not change
the basis, and the StirMix and Julia versions.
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

"""
    _read_spectral_data(path; expected=nothing) -> SpectralBasis

Read a local JLD2 spectral-data file and reconstruct a `SpectralBasis`.

It checks the file kind, the x-period convention, the schema version and that the
required datasets exist. With `expected` (the `_spectral_io_metadata` of the call, as
`spectral_basis` passes it), it also compares the stored metadata with the call
through `_check_spectral_metadata` and throws on a mismatch (FR-010). `nothing`
skips that comparison; it is for internal use and tests only.
"""
function _read_spectral_data(path::AbstractString; expected = nothing)
    isfile(path) ||
        throw(ArgumentError("filename does not exist: $path"))

    return jldopen(path, "r") do f
        _reject_bases_set_file(f, path)
        _check_spectral_file_version(f, path)
        expected === nothing || _check_spectral_metadata(f, path, expected;
            has_odd = Bool(_require_spectral_key(f, "data/has_odd")))
        qs, an, bn, Ak, Bk = _read_basis_arrays(f)

        β0 = Float64(_require_spectral_key(f, "meta/beta0"))
        β = Vector{Float64}(_require_spectral_key(f, "meta/beta"))
        Pe = Float64(_require_spectral_key(f, "meta/Pe"))
        even_extension = Bool(_require_spectral_key(f, "meta/even_extension"))

        SpectralBasis(qs, β0, β, an, bn, Ak, Bk, Pe, even_extension)
    end
end

_bases_set_level_root(k::Integer, width::Integer) = "level/$(lpad(k, width, '0'))/"

"""
    _write_bases_set(path, bases, meta; nt, levels)

Write the bases of `compute_bases`, one per amplitude level, to one local JLD2 file.

`meta` is the call context from `_spectral_io_metadata`, with the base `Pe` of the
call. The root `meta/` group holds it, with `meta/kind = "basis_set"`, `meta/nt`,
`meta/levels` (the amplitude levels `0:2^-nt:1`) and `meta/nlevels`. Level `k` is
stored under `level/<k>/` with its own `meta/Pe` (`Pe·levels[k]`) and the same `data/`
datasets as a single-basis file. The write is atomic, as for a single basis. The
layout is not stable (IC-003).
"""
function _write_bases_set(path::AbstractString, bases::AbstractVector{SpectralBasis},
        meta; nt::Integer, levels::AbstractVector{<:Real})
    length(bases) == length(levels) || throw(ArgumentError(
        "got $(length(bases)) bases for $(length(levels)) amplitude levels"))
    # β0 and β are stored once: every level has the same flow
    all(b -> b.β0 == meta.beta0 && b.β == meta.beta, bases) || throw(ArgumentError(
        "the bases of a set must share the flow coefficients β0 and β"))
    width = _spectral_entry_key_width(length(bases))

    _atomic_jld2_write(path) do f
        f["meta/kind"] = _BASES_SET_KIND
        _write_version_meta!(f)
        _write_call_meta!(f, meta)
        f["meta/nt"] = Int(nt)
        f["meta/levels"] = Vector{Float64}(levels)
        f["meta/nlevels"] = length(bases)
        f["meta/level_key_width"] = width
        for (k, basis) in enumerate(bases)
            root = _bases_set_level_root(k, width)
            f["$(root)meta/Pe"] = Float64(basis.Pe)
            f["$(root)meta/even_extension"] = basis.even_extension
            _write_basis_arrays!(f, basis; root = root)
        end
    end
    return nothing
end

"""
    _read_bases_set(path; nt, Pe, levels, expected=nothing) -> Vector{SpectralBasis}

Read the bases written by `_write_bases_set`, after checking that the file matches
the call: it is a set file (not a single basis), its version is current, and its
stored `nt`, base `Pe` and levels equal the requested ones. Each mismatch throws an
`ArgumentError` naming the stored and the requested value.

With `expected` (the `_spectral_io_metadata` of the call at the base `Pe`, as
`compute_bases` passes it), the stored flow, domain, `Ns` and solver settings are
also compared with the call through `_check_spectral_metadata` (FR-010, BUG-009).
Odd modes count as present only if every level has them.
"""
function _read_bases_set(path::AbstractString; nt::Integer, Pe::Real,
        levels::AbstractVector{<:Real}, expected = nothing)
    isfile(path) ||
        throw(ArgumentError("filename does not exist: $path"))

    return jldopen(path, "r") do f
        _is_bases_set_file(f) || throw(ArgumentError(
            "$path holds a single spectral basis, not a set written by " *
            "compute_bases; read it with spectral_basis(...; filename, " *
            "spectral_io = :read)"))
        _check_spectral_file_version(f, path)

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
        width = Int(_require_spectral_key(f, "meta/level_key_width"))
        if expected !== nothing
            has_odd = all(
                k -> Bool(_require_spectral_key(f,
                    "$(_bases_set_level_root(k, width))data/has_odd")),
                1:n)
            _check_spectral_metadata(f, path, expected; has_odd = has_odd)
        end
        β0 = Float64(_require_spectral_key(f, "meta/beta0"))
        β = Vector{Float64}(_require_spectral_key(f, "meta/beta"))

        bases = Vector{SpectralBasis}(undef, n)
        for k in 1:n
            root = _bases_set_level_root(k, width)
            qs, an, bn, Ak, Bk = _read_basis_arrays(f; root = root)
            Pe_k = Float64(_require_spectral_key(f, "$(root)meta/Pe"))
            ext_k = Bool(_require_spectral_key(f, "$(root)meta/even_extension"))
            bases[k] = SpectralBasis(qs, β0, β, an, bn, Ak, Bk, Pe_k, ext_k)
        end
        bases
    end
end
