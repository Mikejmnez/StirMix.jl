
"""
    normal_mode_decomposition(y, x; Lx, kmax=nothing, dim=1)

`y` sampled on a uniform, periodic, half-open grid `x` of length `Lx`.
Returns `(a0, a, b)` for cosine/sine Fourier series along `dim`.

- "true_amplitude": uses 2/N scaling
- "true_phase": corrects for x not starting at 0 (e.g. x₁ = -Lx/2)

For vectors, `a0` is a scalar and `a`, `b` are vectors. For higher-rank
arrays, `a0` is the zero-mode slice with `dim` removed, while `a` and `b`
keep the input rank with the Fourier modes stored along `dim`.
"""
function normal_mode_decomposition(
        y::AbstractVector,
        x::AbstractVector;
        Lx::Real,
        kmax = nothing,
        dim::Integer = 1
)
    dim == 1 || throw(ArgumentError("dim must be 1 for vector inputs; got dim=$dim"))
    a0, a, b = _normal_mode_decomposition(y, x; Lx = Lx, kmax = kmax, dim = dim)
    return a0[], a, b
end

function normal_mode_decomposition(
        y::AbstractArray,
        x::AbstractVector;
        Lx::Real,
        kmax = nothing,
        dim::Integer = 1
)
    return _normal_mode_decomposition(y, x; Lx = Lx, kmax = kmax, dim = dim)
end

function _normal_mode_decomposition(
        y::AbstractArray,
        x::AbstractVector;
        Lx::Real,
        kmax = nothing,
        dim::Integer
)
    1 <= dim <= ndims(y) ||
        throw(ArgumentError("dim must be between 1 and $(ndims(y)); got dim=$dim"))

    N = size(y, dim)
    @assert length(x) == N
    @assert N>=2 "x must contain at least two points"
    dx = x[2] - x[1]
    @assert all(abs((x[i + 1] - x[i]) - dx) < 1e-10 for i in 1:(N - 1)) "x must be uniform"

    # phase correction because FFT assumes samples at x = 0:dx:(N-1)dx
    x0 = x[1]
    ω0 = 2π / Lx

    if eltype(y) <: Real
        # FFT on nonnegative frequencies
        Y = rfft(y, dim)
        nfreq = size(Y, dim)
        phase = reshape(
            [exp(-1im * (k * ω0) * x0) for k in 0:(nfreq - 1)],
            ntuple(d -> d == dim ? nfreq : 1, ndims(Y))
        )
        Y .*= phase

        # series coefficient scaling
        a0 = 2 .* real.(selectdim(Y, dim, 1)) ./ N
        a = 2 .* real.(selectdim(Y, dim, 2:nfreq)) ./ N
        b = -2 .* imag.(selectdim(Y, dim, 2:nfreq)) ./ N
    else
        # Complex-valued data need both +k and -k modes.
        Y = fft(y, dim)
        nfreq = N ÷ 2 + 1

        Cpos = copy(selectdim(Y, dim, 1:nfreq))
        phase_pos = reshape(
            [exp(-1im * (k * ω0) * x0) for k in 0:(nfreq - 1)],
            ntuple(d -> d == dim ? nfreq : 1, ndims(Y))
        )
        Cpos .*= phase_pos ./ N

        a0 = 2 .* selectdim(Cpos, dim, 1)

        neg_indices = [N - k + 1 for k in 1:(nfreq - 1)]
        Cneg = copy(selectdim(Y, dim, neg_indices))
        phase_neg = reshape(
            [exp(1im * (k * ω0) * x0) for k in 1:(nfreq - 1)],
            ntuple(d -> d == dim ? nfreq - 1 : 1, ndims(Y))
        )
        Cneg .*= phase_neg ./ N

        Cpos_modes = selectdim(Cpos, dim, 2:nfreq)
        a = Cpos_modes .+ Cneg
        b = 1im .* (Cpos_modes .- Cneg)
    end

    if kmax !== nothing
        kmax isa Integer || throw(ArgumentError("kmax must be an integer or nothing"))
        kmax >= 0 || throw(ArgumentError("kmax must be nonnegative"))
        nk = min(kmax, size(a, dim))
        a = copy(selectdim(a, dim, 1:nk))
        b = copy(selectdim(b, dim, 1:nk))
    end
    return a0, a, b
end

"""
    complex_x_coeffs(ce, co)

Convert cosine/sine Fourier coefficients in x into complex coefficients C
such that

    real(C[k] * exp(im* 2πK[k]*x)) = ce[k]*cos((2πK[k]*x) + co[k]*sin((2πK[k]*x)

Hence:
    C[k] = ce[k] - im*co[k]
"""
function complex_x_coeffs(ce::AbstractVector, co::AbstractVector)
    @assert length(ce)==length(co) "ce and co must have the same length"
    return complex.(ce, .-co)
end

"""
    complex_x_coeffs(ce, co)

Convert cosine/sine Fourier coefficients in x into complex coefficients C
such that

    real(C[k] * exp(im* 2πK[k]*x)) = ce[k]*cos((2πK[k]*x) + co[k]*sin((2πK[k]*x)

Hence:
    C[k] = ce[k] - im*co[k]
"""
function complex_x_coeffs(ce::AbstractMatrix, co::AbstractMatrix)
    @assert size(ce)==size(co) "ce and co must have the same shape"
    return complex.(ce, .-co)
end

"""
    cosine_tail_data(y, γ, Nn)

Build the cosine basis and coefficient views for the tail modes m = Nn:Mmax,
where Mmax = length(γ) - 1.

Returns `(m_tail, Atail, γtail, tmp)` where:

- `m_tail` : vector of mode indices Nn:Mmax
- `Atail`  : cosine basis matrix with columns cos.(2m*y)
- `γtail`  : view into γ corresponding to modes Nn:Mmax
- `tmp`    : work array similar to γtail

If `Mmax < Nn`, returns empty objects of compatible size.
"""
function cosine_tail_data(y::AbstractVector, γ::AbstractVector, Nn::Integer)
    Mmax = length(γ) - 1

    if Mmax >= Nn
        m_tail = collect(Nn:Mmax)                  # modes m = Nn, ..., Mmax
        Mt = length(m_tail)
        ny = length(y)

        Atail = Matrix{Float64}(undef, ny, Mt)
        for (j, m) in enumerate(m_tail)
            @inbounds Atail[:, j] .= cos.(2m .* y)
        end

        γtail = @view γ[(Nn + 1):(Mmax + 1)]           # γ[mode m] stored at index m+1
        tmp = similar(γtail)
    else
        m_tail = Int[]
        Atail = zeros(Float64, length(y), 0)
        γtail = @view γ[1:0]
        tmp = similar(γtail)
    end

    return m_tail, Atail, γtail, tmp
end

"""
    sine_tail_data(y, γ, Nn)

Build the sine basis and coefficient views for the tail modes m = Nn+1:Mmax,
where Mmax = length(γ).

Returns `(m_tail, Btail, γtail, tmp)` where:

- `m_tail` : vector of mode indices Nn+1:Mmax
- `Btail`  : sine basis matrix with columns sin.(2m*y)
- `γtail`  : view into γ corresponding to modes Nn+1:Mmax
- `tmp`    : work array similar to γtail

If `Mmax < Nn + 1`, returns empty objects of compatible size.
"""
function sine_tail_data(y::AbstractVector, γ::AbstractVector, Nn::Integer)
    Mmax = length(γ)

    if Mmax >= Nn + 1
        m_tail = collect((Nn + 1):Mmax)            # modes m = Nn+1, ..., Mmax
        Mt = length(m_tail)
        ny = length(y)

        Btail = Matrix{Float64}(undef, ny, Mt)
        for (j, m) in enumerate(m_tail)
            @inbounds Btail[:, j] .= sin.(2m .* y)
        end

        γtail = @view γ[(Nn + 1):Mmax]               # γ[mode m] stored at index m
        tmp = similar(γtail)
    else
        m_tail = Int[]
        Btail = zeros(Float64, length(y), 0)
        γtail = @view γ[1:0]
        tmp = similar(γtail)
    end

    return m_tail, Btail, γtail, tmp
end

function _q_values(K::AbstractVector, Pe::Real;
        precision_policy = :mixed,
        qc0::Union{Nothing, Real} = nothing,
        qc::Union{Nothing, Real} = nothing)
    absq = abs.(2 .* (2π * K) .* Pe)
    if precision_policy === :mixed
        qc0 === nothing &&
            throw(ArgumentError("qc0 is required when precision_policy=:mixed"))
        qc === nothing &&
            throw(ArgumentError("qc is required when precision_policy=:mixed"))
        qc0 < qc || throw(ArgumentError("qc0 must be less than qc; got qc0=$qc0, qc=$qc"))

        idx64 = findall(absq .< qc0)
        idxbig = findall((absq .>= qc0) .& (absq .< qc))
        idxHR = findall(absq .>= qc)

        qs64 = ComplexF64.(complex.(0.0, 2 .* (2π * K[idx64]) .* Pe))

        qsbig = complex.(zero(BigFloat), big(4π) .* BigFloat.(K[idxbig]) .* BigFloat(Pe))

        qsHR = ComplexF64.(complex.(0.0, 2 .* (2π * K[idxHR]) .* Pe))

        return (; idx64, idxbig, idxHR, qs64, qsbig, qsHR)

    elseif precision_policy === :float64
        idx64 = collect(eachindex(K))
        qs64 = ComplexF64.(complex.(0.0, 2 .* (2π * K) .* Pe))

    else
        throw(ArgumentError(
            "precision_policy must be one of (:mixed, :float64); got $(repr(precision_policy))"
        ))
    end

    return (; idx64, idxbig = Int[], idxHR = Int[], qs64,
        qsbig = Complex{BigFloat}[], qsHR = ComplexF64[])
end

"""
    _q_values_from_keys(ms, K1, Pe, J; precision_policy, qc0, qc)

The q values of a set of bases, one per distinct integer key. With levels
`v = j/J` and `K[n] = (n − 1)·K1`, the q of level `j` at wavenumber `n` is
`4π·K1·Pe·m/J` with `m = (n − 1)·j`, so equal keys give equal q exactly. `K1` is the
first nonzero wavenumber, already scaled by the even-extension factor; `Pe ≥ 0`.

Returns the same fields as [`_q_values`](@ref), with `idx*` indexing `ms`, each band
ordered by decreasing `|q|` so the slowest solves start first. Computing q from the
key moves it by at most ~1 Float64 ulp against `_q_values`.
"""
function _q_values_from_keys(ms::AbstractVector{<:Integer}, K1::Real, Pe::Real,
        J::Integer; precision_policy = :mixed,
        qc0::Union{Nothing, Real} = nothing,
        qc::Union{Nothing, Real} = nothing)
    c64 = 2 * (2π * K1) * Pe / J
    absq = abs.(ms .* c64)
    q64(i) = ComplexF64(0.0, ms[i] * c64)
    bydesc(idx) = sort(idx; by = i -> ms[i], rev = true)

    if precision_policy === :mixed
        qc0 === nothing &&
            throw(ArgumentError("qc0 is required when precision_policy=:mixed"))
        qc === nothing &&
            throw(ArgumentError("qc is required when precision_policy=:mixed"))
        qc0 < qc || throw(ArgumentError("qc0 must be less than qc; got qc0=$qc0, qc=$qc"))

        idx64 = bydesc(findall(absq .< qc0))
        idxbig = bydesc(findall((absq .>= qc0) .& (absq .< qc)))
        idxHR = bydesc(findall(absq .>= qc))

        cbig = big(4π) * BigFloat(K1) * BigFloat(Pe) / J
        return (; idx64, idxbig, idxHR, qs64 = q64.(idx64),
            qsbig = [complex(zero(BigFloat), ms[i] * cbig) for i in idxbig],
            qsHR = q64.(idxHR))
    elseif precision_policy === :float64
        idx64 = bydesc(collect(eachindex(ms)))
        return (; idx64, idxbig = Int[], idxHR = Int[], qs64 = q64.(idx64),
            qsbig = Complex{BigFloat}[], qsHR = ComplexF64[])
    else
        throw(ArgumentError(
            "precision_policy must be one of (:mixed, :float64); got $(repr(precision_policy))"
        ))
    end
end

"""
Takes a shear flow and returns its sampled values plus the even Fourier
coefficients β_0 and β_e.
"""
function flow_decomposition(U::AbstractVector, domain::Domain)
    even_extension = false
    y = _ytilde(domain)  # Hill variable ỹ
    β0, β, β_o = normal_mode_decomposition(U, 2 .* y; Lx = 2π)
    nb = length(β_o) ÷ 2
    if any(abs.(β_o[1:nb]) .> 1e-2)
        even_extension = true
        U1 = U .- (β0 / 2)
        # see https://github.com/Mikejmnez/StirMix.jl/issues/37
        U2 = reverse(U1)
        U = (β0 / 2) .+ vcat(U1, U2)
        ny = vcat(y, pi .+ y)
        β0, β, _ = normal_mode_decomposition(U, ny; Lx = 2π)
    end
    return U, β0, β, even_extension
end

function flow_decomposition(flow::Symbol, domain::Domain)
    U, β0, β, even_extension = predefined_flow(flow, domain; Nmodes = length(domain.y) ÷ 2)

    return U, β0, β, even_extension
end

function _scatter_spectral_point!(qs, an, bn, Ak, Bk,
        k, q, Ns, β;
        Nmax = nothing,
        compute_odd::Bool = true
)
    λe, Ve = adaptive_eigen(Even, q, Ns, β; Nmax = Nmax)

    qs[k] = q
    an[k] = λe
    Ak[k] = Ve

    if compute_odd
        λo, Vo = adaptive_eigen(Odd, q, Ns, β; Nmax = Nmax)

        bn[k] = λo
        Bk[k] = Vo
    end

    return nothing
end

function _scatter_spectral_batch!(qs, an, bn, Ak, Bk,
        idx, qbatch, Ns, β;
        Nmax = nothing,
        advance_progress = nothing,
        compute_odd::Bool = true,
        parallel::Bool = false
)
    isempty(idx) && return nothing

    units_per_q = 1 + Int(compute_odd)
    if parallel && Threads.nthreads() > 1 && length(qbatch) > 1
        Threads.@threads :dynamic for j in 1:length(qbatch)
            k = idx[j]
            q = qbatch[j]

            _scatter_spectral_point!(qs, an, bn, Ak, Bk,
                k, q, Ns, β;
                Nmax = Nmax,
                compute_odd = compute_odd)

            advance_progress === nothing || advance_progress(units_per_q)
        end
    else
        for j in 1:length(qbatch)
            k = idx[j]
            q = qbatch[j]

            _scatter_spectral_point!(qs, an, bn, Ak, Bk,
                k, q, Ns, β;
                Nmax = Nmax,
                compute_odd = compute_odd)

            advance_progress === nothing || advance_progress(units_per_q)
        end
    end

    return nothing
end

function _normalize_sweep_chunk_size(sweep_chunk_size::Union{Nothing, Integer})
    sweep_chunk_size === nothing && return nothing
    sweep_chunk_size > 0 ||
        throw(ArgumentError("sweep_chunk_size must be positive"))
    return Int(sweep_chunk_size)
end

# The chunk size used under `spectral_io = :write` / `:refresh` when the call gives
# none: a chunk is what is held in memory before it is written .
_write_chunk_size(sweep_chunk_size::Nothing) = 4 * Threads.nthreads()
_write_chunk_size(sweep_chunk_size::Integer) = _normalize_sweep_chunk_size(sweep_chunk_size)

# The q of a single basis (`_q_values` over `domain.K`), with pool key `n − 1` for
# wavenumber `n`. `Pe ≥ 0`.
function _single_basis_qdata(domain::Domain, Pe::Real; precision_policy, qc0, qc,
        even_extension::Bool)
    fac = _y_extension_scale(even_extension)
    qdata = _q_values(
        fac .* domain.K, Pe; precision_policy = precision_policy, qc0 = qc0, qc = qc)
    return (; keys = collect(0:(length(domain.K) - 1)), qdata)
end

function _collect_spectral_data(domain::Domain, Pe::Real, Ns, β;
        Nmax = nothing,
        precision_policy = :float64,
        parallel::Bool = true,
        show_progress::Bool = true,
        qc0::Union{Nothing, Real} = nothing,
        qc::Union{Nothing, Real} = nothing,
        compute_odd::Bool = true,
        sweep_chunk_size::Union{Nothing, Integer} = nothing,
        even_extension::Bool = false)
    sweep_chunk_size = _normalize_sweep_chunk_size(sweep_chunk_size)

    nk = length(domain.K)
    qs = Vector{Union{ComplexF64, Complex{BigFloat}}}(undef, nk)

    an = Vector{Any}(undef, nk)
    Ak = Vector{Any}(undef, nk)

    bn = compute_odd ? Vector{Any}(undef, nk) : nothing
    Bk = compute_odd ? Vector{Any}(undef, nk) : nothing

    (; qdata) = _single_basis_qdata(domain, Pe; precision_policy = precision_policy,
        qc0 = qc0, qc = qc, even_extension = even_extension)

    _solve_q_bands!(qs, an, bn, Ak, Bk, qdata, Ns, β, "Computing spectral basis";
        Nmax = Nmax, parallel = parallel, show_progress = show_progress,
        compute_odd = compute_odd, sweep_chunk_size = sweep_chunk_size)
    return (; qs, an, bn, Ak, Bk)
end

"""
    _solve_q_bands(sink, qdata, Ns, β, desc; kwargs...)

Solve the three precision bands of `qdata` (from `_q_values` or
`_q_values_from_keys`) chunk by chunk, under one progress bar of `desc`. A chunk is at
most `sweep_chunk_size` q of one band (`nothing`: the whole band), solved in parallel
into buffers of its own. After each chunk, on the calling task, it calls

    sink(idx, qs, an, Ak, bn, Bk)

with `idx` the indices of the chunk in `qdata` and the chunk's buffers (`bn`, `Bk`
`nothing` without `compute_odd`), then drops the buffers. So at most one chunk of
eigenpairs is held here, whatever `sink` keeps (NFR-001). `sink` runs on the calling
task only, so it may write to a JLD2 file, which is not thread-safe.
"""
function _solve_q_bands(sink, qdata, Ns, β, desc::AbstractString;
        Nmax = nothing, parallel::Bool = true, show_progress::Bool = true,
        compute_odd::Bool = true,
        sweep_chunk_size::Union{Nothing, Int} = nothing)
    nq = length(qdata.idx64) + length(qdata.idxbig) + length(qdata.idxHR)
    total = nq * (1 + Int(compute_odd))

    _with_progress(total, desc,
        "Spectral basis computation aborted"; show = show_progress) do advance_progress
        for (idx, qvals) in ((qdata.idx64, qdata.qs64), (qdata.idxbig, qdata.qsbig),
            (qdata.idxHR, qdata.qsHR))
            n = length(idx)
            n == length(qvals) ||
                throw(ArgumentError("idx and qvals must have the same length"))
            n == 0 && continue
            C = sweep_chunk_size === nothing ? n : sweep_chunk_size
            for first in 1:C:n
                r = first:min(first + C - 1, n)
                m = length(r)
                cqs = similar(qvals, m)
                can = Vector{Any}(undef, m)
                cAk = Vector{Any}(undef, m)
                cbn = compute_odd ? Vector{Any}(undef, m) : nothing
                cBk = compute_odd ? Vector{Any}(undef, m) : nothing
                _scatter_spectral_batch!(cqs, can, cbn, cAk, cBk,
                    1:m, view(qvals, r), Ns, β;
                    Nmax = Nmax,
                    parallel = parallel,
                    advance_progress = advance_progress,
                    compute_odd = compute_odd)
                sink(view(idx, r), cqs, can, cAk, cbn, cBk)
            end
        end
    end
    return nothing
end

# `_solve_q_bands` into the arrays `qs`, `an`, `Ak` (and `bn`, `Bk` when
# `compute_odd`), at the indices `qdata` names: the in-memory sink of `:compute`.
function _solve_q_bands!(qs, an, bn, Ak, Bk, qdata, Ns, β, desc::AbstractString;
        kwargs...)
    _solve_q_bands(qdata, Ns, β, desc; kwargs...) do idx, cqs, can, cAk, cbn, cBk
        qs[idx] = cqs
        an[idx] = can
        Ak[idx] = cAk
        if cbn !== nothing
            bn[idx] = cbn
            Bk[idx] = cBk
        end
    end
    return nothing
end

"""
    _level_index(v, J) -> j

The integer level `j` of the amplitude level `v = j/J` (`J = 2^nt`). The levels of
`time_resample` are exact binary fractions, so `j/J == v` exactly; anything else throws.
"""
function _level_index(v::Real, J::Integer)
    j = round(Int, v * J)
    j / J == v || throw(ArgumentError("level $v is not a multiple of 1/$J"))
    return j
end

"""
    _collect_spectral_levels(domain, Pe, J, js, Ns, β; kwargs...) -> Vector{NamedTuple}

Eigenpairs of every level `v = j/J`, `j ∈ js`, of a set of bases, solving each
distinct q once. The q of level `j` at wavenumber `n` has the integer key
`m = (n − 1)·j` (see [`_q_values_from_keys`](@ref)); every distinct key is solved in one
sweep under one progress bar, and each level's entries refer to the solved objects,
not copies, so levels that share a q share its eigenpairs.

Returns one `(; qs, an, bn, Ak, Bk)` per entry of `js`, as `_collect_spectral_data`
does for one basis. `Pe ≥ 0`. Keywords are those of `_collect_spectral_data`.
"""
function _collect_spectral_levels(domain::Domain, Pe::Real, J::Integer,
        js::AbstractVector{<:Integer}, Ns, β;
        Nmax = nothing,
        precision_policy = :float64,
        parallel::Bool = true,
        show_progress::Bool = true,
        qc0::Union{Nothing, Real} = nothing,
        qc::Union{Nothing, Real} = nothing,
        compute_odd::Bool = true,
        sweep_chunk_size::Union{Nothing, Integer} = nothing,
        even_extension::Bool = false)
    sweep_chunk_size = _normalize_sweep_chunk_size(sweep_chunk_size)
    (; keys, maps, qdata) = _levels_qdata(domain, Pe, J, js;
        precision_policy = precision_policy, qc0 = qc0, qc = qc,
        even_extension = even_extension)
    pos = Dict(m => i for (i, m) in enumerate(keys))
    nu = length(keys)

    uqs = Vector{Union{ComplexF64, Complex{BigFloat}}}(undef, nu)
    uan = Vector{Any}(undef, nu)
    uAk = Vector{Any}(undef, nu)
    ubn = compute_odd ? Vector{Any}(undef, nu) : nothing
    uBk = compute_odd ? Vector{Any}(undef, nu) : nothing

    _solve_q_bands!(uqs, uan, ubn, uAk, uBk, qdata, Ns, β, "Computing spectral bases";
        Nmax = Nmax, parallel = parallel, show_progress = show_progress,
        compute_odd = compute_odd, sweep_chunk_size = sweep_chunk_size)

    return map(maps) do map_j
        ik = [pos[m] for m in map_j]
        (; qs = uqs[ik], an = Vector{Any}(uan[ik]), Ak = Vector{Any}(uAk[ik]),
            bn = compute_odd ? Vector{Any}(ubn[ik]) : nothing,
            Bk = compute_odd ? Vector{Any}(uBk[ik]) : nothing)
    end
end

# The distinct keys of the levels `j ∈ js` of a set (sorted), each level's map from
# wavenumber to key (`m = (n − 1)·j`), and the q of each key (`_q_values_from_keys`).
function _levels_qdata(domain::Domain, Pe::Real, J::Integer,
        js::AbstractVector{<:Integer}; precision_policy, qc0, qc, even_extension::Bool)
    nk = length(domain.K)
    K1 = nk ≥ 2 ? _y_extension_scale(even_extension) * domain.K[2] : 0.0
    maps = [collect((0:(nk - 1)) .* j) for j in js]
    keys = sort!(unique(reduce(vcat, maps; init = Int[])))
    qdata = _q_values_from_keys(keys, K1, Pe, J;
        precision_policy = precision_policy, qc0 = qc0, qc = qc)
    return (; keys, maps, qdata)
end

# `spectral_io = :write` / `:refresh` for one basis: solve chunk by chunk, writing each
# chunk to `path` and releasing it. The q are those of `:compute`. Returns a
# `SavedBasis` that refers to the file and holds no eigenpairs (NFR-001).
function _stream_spectral_basis(path::AbstractString, meta, domain::Domain, Pe, Ns, β;
        precision_policy, qc0, qc, parallel::Bool, show_progress::Bool,
        compute_odd::Bool, sweep_chunk_size, even_extension::Bool)
    (; keys, qdata) = _single_basis_qdata(domain, abs(Pe);
        precision_policy = precision_policy, qc0 = qc0, qc = qc,
        even_extension = even_extension)
    run_id = _write_pooled_file(path, meta; kind = _SINGLE_BASIS_KIND, keys = keys,
        maps = [keys], Pes = [Float64(Pe)]) do sink
        _solve_q_bands(sink, qdata, Ns, β, "Computing spectral basis";
            parallel = parallel, show_progress = show_progress,
            compute_odd = compute_odd,
            sweep_chunk_size = _write_chunk_size(sweep_chunk_size))
    end
    return SavedBasis(abspath(path), run_id, Float64(Pe), even_extension)
end

"""
    shear_basis(U, Pe, domain, Ns;
                   precision_policy=:float64,
                   qc0=1000.0,
                   qc=nothing,
                   compute_odd=false,
                   parallel=true,
                   show_progress=true,
                   sweep_chunk_size=nothing,
                   filename=nothing,
                   spectral_io=:compute)

Collect eigenpairs for the alongstream wavenumber sweep.

When `filename` is provided, `spectral_io` controls local spectral-data I/O:
`:compute` ignores disk, `:read` returns data from `filename`, and `:write` or
`:refresh` write the basis to `filename` while it is computed and return a
[`SavedBasis`](@ref) that refers to the file: each chunk of
`sweep_chunk_size` wavenumbers (default `4 × Threads.nthreads()` under these modes) is
written as soon as it is solved and then released. The file appears at `filename`
only once it is complete. Files with another schema version are rejected on read.

`:read` builds no basis, but first checks that the file was written for this call.
It must match `Pe` (sign included), `Ns`, the domain (`L`, `M`, `Nx`, `Ny`),
the flow's cosine coefficients (to round-off) and `precision_policy`, plus `qc0`, `qc`
and the BigFloat precision when `precision_policy = :mixed`. If `compute_odd = true`,
the file must hold odd modes. A mismatch throws one `ArgumentError` that lists every
differing field. `parallel`, `show_progress` and `sweep_chunk_size` are not compared.
To load a file whose parameters you do not know, read them with `open_metadata`
first.
"""
function shear_basis(U::AbstractVector, Pe, domain::Domain, Ns;
        precision_policy = :float64, qc0::Real = 1000.0,
        qc::Union{Nothing, Real} = nothing,
        compute_odd::Bool = false,
        parallel::Bool = true,
        show_progress::Bool = true,
        sweep_chunk_size::Union{Nothing, Integer} = nothing,
        filename = nothing,
        spectral_io = :compute)
    spectral_path, spectral_mode = _normalize_spectral_io(filename, spectral_io)

    _, β0, β, even_extension = flow_decomposition(U, domain)
    meta = _spectral_io_metadata(domain, Pe, Ns, β0, β;
        precision_policy = precision_policy,
        qc0 = qc0,
        qc = qc,
        compute_odd = compute_odd,
        even_extension = even_extension)
    spectral_mode === :read &&
        return _read_spectral_data(spectral_path; expected = meta)
    spectral_mode in (:write, :refresh) &&
        return _stream_spectral_basis(spectral_path, meta, domain, Pe, Ns, β;
            precision_policy = precision_policy, qc0 = qc0, qc = qc,
            parallel = parallel, show_progress = show_progress,
            compute_odd = compute_odd, sweep_chunk_size = sweep_chunk_size,
            even_extension = even_extension)

    data = _collect_spectral_data(domain, abs(Pe), Ns, β;
        precision_policy = precision_policy, qc0 = qc0, qc = qc,
        parallel = parallel,
        show_progress = show_progress,
        compute_odd = compute_odd,
        sweep_chunk_size = sweep_chunk_size,
        even_extension = even_extension)

    return SpectralBasis(
        data.qs, β0, β, data.an, data.bn, data.Ak, data.Bk, Pe, even_extension)
end

"""
    shear_basis(flow, Pe, domain, Ns=nothing;
                   precision_policy=:float64,
                   qc0=1000.0,
                   qc=nothing,
                   compute_odd=false,
                   parallel=true,
                   show_progress=true,
                   sweep_chunk_size=nothing,
                   filename=nothing,
                   spectral_io=:compute)

Collect eigenpairs for a predefined flow over the alongstream wavenumber sweep.

`filename` and `spectral_io` have the same behavior as the vector-flow method:
`:compute` ignores disk, `:read` reconstructs a basis from local spectral data
after checking its metadata against the call, and `:write`/`:refresh` write the
computed basis after the existing adaptive eigensolve path completes.
"""
function shear_basis(
        flow::Symbol, Pe, domain::Domain, Ns::Union{Nothing, Integer} = nothing;
        precision_policy = :float64, qc0::Real = 1000.0,
        qc::Union{Nothing, Real} = nothing,
        compute_odd::Bool = false,
        parallel::Bool = true,
        show_progress::Bool = true,
        sweep_chunk_size::Union{Nothing, Integer} = nothing,
        filename = nothing,
        spectral_io = :compute)
    spectral_path, spectral_mode = _normalize_spectral_io(filename, spectral_io)

    _, β0, β, even_extension = flow_decomposition(flow, domain)
    meta = _spectral_io_metadata(domain, Pe, Ns, β0, β;
        precision_policy = precision_policy,
        qc0 = qc0,
        qc = qc,
        compute_odd = compute_odd,
        even_extension = even_extension)
    spectral_mode === :read &&
        return _read_spectral_data(spectral_path; expected = meta)
    spectral_mode in (:write, :refresh) &&
        return _stream_spectral_basis(spectral_path, meta, domain, Pe, Ns, β;
            precision_policy = precision_policy, qc0 = qc0, qc = qc,
            parallel = parallel, show_progress = show_progress,
            compute_odd = compute_odd, sweep_chunk_size = sweep_chunk_size,
            even_extension = even_extension)

    data = _collect_spectral_data(domain, abs(Pe), Ns, β;
        precision_policy = precision_policy, qc0 = qc0, qc = qc,
        parallel = parallel,
        show_progress = show_progress,
        compute_odd = compute_odd,
        sweep_chunk_size = sweep_chunk_size,
        even_extension = even_extension)

    return SpectralBasis(
        data.qs, β0, β, data.an, data.bn, data.Ak, data.Bk, Pe, even_extension)
end

"""
    _rotated_flow(flow, rd::RotatedDomain) -> (U′, β0, β′)

The rotated flow in the solver frame of `rd`. `flow` is the **unrotated** profile
`U(y)`: a predefined flow symbol, or values sampled on `rd.phys.y`. Its cosine
coefficients `U = β0/2 + Σ β[m] cos(m y)` are remapped to `U′(y′) = U(L(y′ − π) + π)`,
i.e. `β′[m·L] = (−1)^(m(L−1)) β[m]`, and `U′` is evaluated on `rd.solver.y`.

Only modes with `m·L` below the Nyquist index `length(rd.solver.y) ÷ 2` are kept (a
cosine at that index vanishes on the cell-centred grid). Throws `ArgumentError` if the
flow needs the even periodic extension, or if `rd` cannot resolve even the
first harmonic.
"""
function _rotated_flow(flow::Union{Symbol, AbstractVector}, rd::RotatedDomain)
    L = rd.L
    nβ = length(rd.solver.y) ÷ 2 # NYquist 
    mmax = (nβ - 1) ÷ L
    mmax ≥ 1 || throw(ArgumentError(
        "rot_domain grid too coarse: length(phys.x) = $(length(rd.phys.x)) cannot resolve " *
        "L = $L periods of the rotated flow; need length(phys.x) ÷ 2 > L"))
    if flow isa Symbol
        _, β0, β, ext = predefined_flow(flow, rd.phys; Nmodes = mmax)
    else
        length(flow) == length(rd.phys.y) || throw(DimensionMismatch(
            "the unrotated flow must be sampled on rd.phys.y (length $(length(rd.phys.y))); " *
            "got length $(length(flow))"))
        _, β0, β, ext = flow_decomposition(flow, rd.phys)
    end
    ext && throw(ArgumentError(
        "a rotated flow must be even about the channel center; this flow needs " *
        "the even periodic extension"))

    β′ = zeros(Float64, nβ)
    for m in 1:min(mmax, length(β))
        β′[m * L] = (-1)^(m * (L - 1)) * β[m]
    end
    y′ = rd.solver.y
    U′ = fill(Float64(β0) / 2, length(y′))
    for j in eachindex(β′)
        iszero(β′[j]) || (U′ .+= β′[j] .* cos.(j .* y′))
    end
    return U′, Float64(β0), β′
end

"""
    shear_basis(flow, Pe, rd::RotatedDomain, Ns; kwargs...)

Spectral basis for a shear flow rotated by 90° on `rd`. `flow` is the
**unrotated** profile `U(y)`, a predefined flow symbol or values sampled on
`rd.phys.y`; it is rotated by [`_rotated_flow`](@ref) and the basis is computed on
`rd.solver` with `Pe′ = Pe·L`. The returned basis stores `Pe′`, not `Pe`.

Flows that need the even periodic extension are rejected with `ArgumentError`, also
when the basis is read from disk (`spectral_io = :read`). Keyword arguments are those
of the `Domain` methods. On `:read`, the file's metadata is checked against the
solver-frame call, so an error names `Pe·L`, the grid of `rd.solver` and the
coefficients of the rotated flow.
"""
function shear_basis(flow::Union{Symbol, AbstractVector}, Pe, rd::RotatedDomain, Ns;
        kwargs...)
    U′, _, _ = _rotated_flow(flow, rd)
    basis = shear_basis(U′, Pe * rd.L, rd.solver, Ns; kwargs...)
    basis.even_extension && throw(ArgumentError(
        "a rotated flow must be even about the channel center; the basis " *
        "needs the even periodic extension"))
    return basis
end

"""
    shear_iter_bases(U, dom, Pe, ft, Ns;
                  nt=1,
                  precision_policy=:float64,
                  qc0=1000.0,
                  qc=nothing,
                  compute_odd=false,
                  parallel=true,
                  show_progress=true,
                  sweep_chunk_size=nothing,
                  filename=nothing,
                  spectral_io=:compute) -> BasesIter

Spectral bases for a shear flow whose amplitude varies in time, `Pe·ft(t)`, as taken
by `evolve(dom, ::BasesIter, …)`. Called through
`compute_basis(U, Pe, dom, ft, Ns; …)`, which puts `Pe` before `dom`.

The amplitude `ft` is rounded to the levels `0:Δ:1` (and their negatives), with
`Δ = 2^-nt`, and one basis is built for each level `v` in `0:Δ:1`, as
`shear_basis(U, Pe·v, dom, Ns; …)` would build it: `2^nt + 1` bases, whichever levels
`ft` visits. A negative amplitude uses the basis of its magnitude; its sign is kept in
`Pes`. All levels are solved in one sweep, and a q shared by several levels is solved
once (NFR-002), so levels share those eigenpairs. A q computed this way can differ
from `shear_basis`'s by about one Float64 ulp.

# Arguments
- `U`: the shear flow, a predefined flow symbol or values sampled on `dom.y`.
- `dom`: the `Domain`.
- `Pe`: the Péclet number at amplitude 1.
- `ft`: the amplitude at each output time, in `[-1, 1]`.
- `Ns`: the number of cross-stream modes, as in `shear_basis`.

# Keywords
- `nt`: the level spacing is `2^-nt`.
- `precision_policy`, `qc0`, `qc`, `compute_odd`, `parallel`, `show_progress`,
  `sweep_chunk_size`: passed to every `shear_basis` call.
- `filename`, `spectral_io`: local file I/O for the whole set of bases, with the
  modes of `shear_basis`. `:compute` ignores disk. `:write` and `:refresh`
  write the set to the one file `filename` while it is computed, chunk by chunk,
  storing each distinct q once and releasing each chunk once written; the returned
  `basis` field then loads each level from the file when it is indexed. `:read`
  builds no basis: it loads the set from `filename` after checking that it was
  written for this call, with the same `nt` and `Pe` and the same fields that
  `shear_basis(:read)` compares (`Ns`, domain, flow coefficients, precision
  settings, odd modes when needed). Because the bases do not depend on `ft`, a saved
  set can be read for any `ft` at the same `nt`. The file layout is not stable.

# Returns
A `BasesIter`, a `NamedTuple` with fields:
- `basis`: the `SpectralBasis` of each level, in the order of `vals`. Under `:write`
  and `:refresh`, a vector that loads each level from `filename` when it is indexed
  ([`load_basis`](@ref) loads them all).
- `nft`: `ft` rounded to the levels.
- `Pes`: `Pe .* nft`, the signed Péclet number at each time.
- `vals`: the levels `0:Δ:1`.
- `ivals`: for each time, the index in `vals` of the magnitude of `nft`.
- `indT`: the runs `(first, last)` of consecutive times at the same signed level.

# Example
```julia
dom = domain(1, 1, 16, 64)
ft = sin.(2π .* range(0, 1, length = 50))
bases = compute_basis(:cos, 100.0, dom, ft, 40; nt = 2,
    filename = "cos-bases.jld2", spectral_io = :write)
# later, for any ft at the same nt:
bases = compute_basis(:cos, 100.0, dom, ft, 40; nt = 2,
    filename = "cos-bases.jld2", spectral_io = :read)
```
"""
function shear_iter_bases(U::Union{Symbol, AbstractVector}, dom::Domain, Pe::Real,
        ft::Vector{Float64}, Ns::Integer; nt::Integer = 1,
        precision_policy = :float64, qc0::Real = 1000.0,
        qc::Union{Nothing, Real} = nothing,
        compute_odd::Bool = false,
        parallel::Bool = true,
        show_progress::Bool = true,
        sweep_chunk_size::Union{Nothing, Integer} = nothing,
        filename = nothing,
        spectral_io = :compute)::BasesIter
    spectral_path, spectral_mode = _normalize_spectral_io(filename, spectral_io)
    nft, _, ivals, vals_pos, ivals_pos = time_resample(ft; nt = nt)

    if spectral_mode === :read
        _, β0, β, even_extension = flow_decomposition(U, dom)
        expected = _spectral_io_metadata(dom, Pe, Ns, β0, β;
            precision_policy = precision_policy, qc0 = qc0, qc = qc,
            compute_odd = compute_odd, even_extension = even_extension)
        bases = _read_bases_set(spectral_path; nt = nt, Pe = Pe, levels = vals_pos,
            expected = expected)
    elseif spectral_mode in (:write, :refresh)
        # one sweep over the distinct q of all levels, each chunk written to
        # the file and released as it is solved
        _, β0, β, even_extension = flow_decomposition(U, dom)
        J = 2^nt
        meta = _spectral_io_metadata(dom, Pe, Ns, β0, β;
            precision_policy = precision_policy, qc0 = qc0, qc = qc,
            compute_odd = compute_odd, even_extension = even_extension)
        (; keys, maps, qdata) = _levels_qdata(dom, abs(Pe), J,
            [_level_index(v, J) for v in vals_pos];
            precision_policy = precision_policy, qc0 = qc0, qc = qc,
            even_extension = even_extension)
        run_id = _write_pooled_file(spectral_path, meta; kind = _BASES_SET_KIND,
            keys = keys,
            maps = maps, Pes = Pe .* vals_pos, nt = nt, levels = vals_pos) do sink
            _solve_q_bands(sink, qdata, Ns, β, "Computing spectral bases";
                parallel = parallel, show_progress = show_progress,
                compute_odd = compute_odd,
                sweep_chunk_size = _write_chunk_size(sweep_chunk_size))
        end
        # the levels stay in the file and are loaded when evolve uses them
        bases = _FileLevels(abspath(spectral_path), run_id, length(vals_pos))
    else
        # one sweep over the distinct q of all levels, not one per level
        _, β0, β, even_extension = flow_decomposition(U, dom)
        J = 2^nt
        levels = _collect_spectral_levels(dom, abs(Pe), J,
            [_level_index(v, J) for v in vals_pos], Ns, β;
            precision_policy = precision_policy, qc0 = qc0, qc = qc,
            compute_odd = compute_odd, parallel = parallel,
            show_progress = show_progress, sweep_chunk_size = sweep_chunk_size,
            even_extension = even_extension)
        bases = SpectralBasis[SpectralBasis(d.qs, β0, β, d.an, d.bn, d.Ak, d.Bk,
                                  Pe * v, even_extension)
                              for (d, v) in zip(levels, vals_pos)]
    end

    Pe_vals = Pe * nft # truly negative values
    indT = indt_intervals(ivals)

    return (basis = bases, nft = nft, Pes = Pe_vals,
        vals = vals_pos, ivals = ivals_pos, indT = indT)
end

"""
    compute_basis(flow, Pe, dom::Domain, Ns; kwargs...) -> SpectralBasis
    compute_basis(flow, Pe, rd::RotatedDomain, Ns; kwargs...) -> SpectralBasis
    compute_basis(flow, Pe, dom::Domain, ft::Vector{Float64}, Ns; nt = 1,
        kwargs...) -> BasesIter

The spectral basis of a shear flow: the eigenpairs of the cross-stream (Hill) problem
for every along-stream wavenumber of the domain. It is the input of
[`evolve`](@ref).

- Without `ft`: the basis at Péclet number `Pe`.
- On a `RotatedDomain`: the basis of `flow` rotated by 90° (flow along y, varying in
  x). It is computed in the solver frame with `Pe·L` and stores `Pe·L`. A flow that
  would need the even periodic extension is rejected with an `ArgumentError`.
- With `ft`: one basis per amplitude level for the time-varying amplitude
  `Pe·ft(t)`, returned as a [`BasesIter`](@ref). `ft` is rounded to the levels
  `0:Δ:1` (and their negatives), `Δ = 2^-nt`, and one basis is built for each level
  `v` in `0:Δ:1` at `Pe·v`: `2^nt + 1` bases, whichever levels `ft` visits. A negative
  amplitude uses the basis of its magnitude; its sign is kept in `Pes`.

A flow that is not even about the channel centre is handled with the even periodic
extension: the basis is then built on a cross-stream domain twice as long, and
`even_extension` is `true` in the result.

# Arguments
- `flow`: the shear flow `U(y)`, either a predefined flow (`:cos`, `:square`,
  `:poiseuille`, `:gaussian`, `:triangular`, `:linear`) or a vector of values sampled
  on the domain's cross-stream grid (`dom.y`, or `rd.phys.y` for the unrotated profile
  on a `RotatedDomain`).
- `Pe`: the Péclet number [[WHY: definition and scaling of Pe]]. Its sign sets the
  direction of the flow; the eigenpairs are computed at `abs(Pe)`.
- `dom::Domain` or `rd::RotatedDomain`: from [`domain`](@ref) or
  [`rot_domain`](@ref).
- `ft::Vector{Float64}`: the amplitude at each output time, in `[-1, 1]`. It needs one
  entry per entry of the `tvals` later passed to `evolve`.
- `Ns::Integer`: the largest truncation size of each eigensolve. The size is chosen
  per wavenumber by `HillFunctions.adaptive_eigen` and clamped to `10 ≤ R ≤ Ns`.
  It is required: the signature of the `Symbol` method allows omitting it, but the
  eigensolve then throws a `MethodError`.

# Keywords
- `nt::Integer = 1` (`ft` form only): the level spacing is `2^-nt`.
- `compute_odd::Bool = false`: also compute the odd (sine) cross-stream modes. Without
  the even periodic extension, they are needed when the initial condition is not
  symmetric about the channel centre, `y = π`. Under the extension they are never
  needed: the initial condition is mirrored, so it has no odd content.
- `precision_policy = :float64`: `:float64` solves every wavenumber in `ComplexF64`.
  `:mixed` solves wavenumbers with `|q| < qc0` in `ComplexF64`, those with
  `qc0 ≤ |q| < qc` in `BigFloat`, and those with `|q| ≥ qc` in `ComplexF64` again;
  `q = 2i·(2πK)·Pe`, times 4 under the even periodic extension.
- `qc0::Real = 1000.0`, `qc = nothing`: the thresholds of `:mixed`. `qc` must then be
  given, with `qc0 < qc`. Not used by `:float64`.
- `parallel::Bool = true`: solve the wavenumbers on several threads.
- `show_progress::Bool = true`: show a progress bar.
- `sweep_chunk_size = nothing`: solve the wavenumbers in chunks of this many (a
  positive integer); `nothing` solves them in one batch.
- `filename = nothing`, `spectral_io = :compute`: save or load the result.
  `:compute` ignores disk. `:write` and `:refresh` (which behave the same) write the
  result to `filename` while it is computed, replacing an existing file once the new
  one is complete, and keep only one chunk of eigenpairs in memory; they return a
  handle to the file, not the eigenpairs (see Returns). `:read` builds
  nothing: it loads `filename` after checking that it was written for this call. The
  check compares `Pe` (sign included), `Ns`, the domain, the flow's cosine
  coefficients, the precision settings, odd modes when needed, and in the `ft` form
  `nt`; a mismatch throws one `ArgumentError` that lists every differing field.
  `parallel`, `show_progress` and `sweep_chunk_size` are not compared. A saved set of
  bases does not depend on `ft`, so it can be read for any `ft` at the same `nt`. The
  file layout is not stable.

# Returns
- Without `ft`: a [`SpectralBasis`](@ref); under `:write` / `:refresh`, a
  [`SavedBasis`](@ref) that refers to `filename`.
- With `ft`: a [`BasesIter`](@ref); under `:write` / `:refresh`, its `basis` field
  loads each level from `filename` when it is used.

`evolve` and `renewing_flows` accept either form and load from the file as they go,
so the file must stay in place and must not be overwritten. [`load_basis`](@ref) loads
a handle into memory once, which is faster when it is evolved many times.

# Examples
```julia
dom = domain(1, 1, 64, 64)
basis = compute_basis(:cos, 100.0, dom, 40)
basis = compute_basis(:cos, 100.0, dom, 40; filename = "cos.jld2", spectral_io = :write)

ft = sin.(2π .* range(0, 1, length = 50))
bases = compute_basis(:cos, 100.0, dom, ft, 40; nt = 2)

rd = rot_domain(1, 64, 64)
rbasis = compute_basis(:cos, 100.0, rd, 40)
```
"""
function compute_basis(U::AbstractVector, Pe, dom::Domain, Ns::Union{Nothing, Integer};
        kwargs...)
    return shear_basis(U, Pe, dom, Ns; kwargs...)
end

function compute_basis(flow::Symbol, Pe, dom::Domain,
        Ns::Union{Nothing, Integer} = nothing; kwargs...)
    return shear_basis(flow, Pe, dom, Ns; kwargs...)
end

function compute_basis(flow::Union{Symbol, AbstractVector}, Pe, rd::RotatedDomain,
        Ns::Union{Nothing, Integer}; kwargs...)
    return shear_basis(flow, Pe, rd, Ns; kwargs...)
end

function compute_basis(flow::Union{Symbol, AbstractVector}, Pe::Real, dom::Domain,
        ft::Vector{Float64}, Ns::Integer; kwargs...)
    return shear_iter_bases(flow, dom, Pe, ft, Ns; kwargs...)
end
