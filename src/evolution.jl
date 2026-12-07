
const _ONLY_2D_KEYWORDS = (:modal, :compute_Φky, :shift, :_stepping)

# the time stepping of the explicit 2-D solve, an internal keyword:
# `:default` steps with the basis eigenvectors as stored (in BigFloat for BigFloat
# entries); `:float64` builds W = By·ComplexF64(Ak·Diagonal(projection)) once per
# wavenumber and steps with f = W·exp(-tλ) in Float64
const _STEPPINGS = (:default, :float64)

function _check_stepping(stepping::Symbol)
    stepping in _STEPPINGS || throw(ArgumentError(
        "_stepping must be one of $(_STEPPINGS); got $(repr(stepping))"))
    return stepping
end

# y coefficients of x-mode k: the same vector for every k, or column k of a matrix
_mode_column(γ::AbstractVector, ::Integer) = γ
_mode_column(γ::AbstractMatrix, k::Integer) = γ[:, k]

@inline _even_plus_odd(f, ::Nothing, iy) = f[iy]
@inline _even_plus_odd(f, f_o, iy) = f[iy] + f_o[iy]
@inline _rmul(x, ::Nothing) = x
@inline _rmul(x, a) = x * a
@inline _lmul(::Nothing, x) = x
@inline _lmul(a, x) = a * x

_collect_tvals(tvals::Vector{Float64}) = tvals
_collect_tvals(tvals::Real) = [Float64(tvals)]
_collect_tvals(tvals) = collect(Float64, tvals)

# solver output (t, y′, x′) -> physical (t, y, x): x ↔ y′ and y ↔ x′
_rotated_to_phys(T::AbstractArray{<:Real, 3}) = permutedims(T, (1, 3, 2))
_rotated_to_phys(out::Tuple) = (_rotated_to_phys(out[1]), Base.tail(out)...)

"""
    evolve(dom, basis, initial condition..., tvals; xs_average = false, kwargs...)

Evolve a scalar field in a shear flow: the advection–diffusion initial-value problem,
solved with the eigenpairs of `basis`. The basis comes from
[`compute_basis`](@ref); the domain is the one it was built on.

# Forms

| Domain | Basis | Initial condition | `xs_average = false` | `xs_average = true` |
|:--|:--|:--|:--|:--|
| `Domain` | `SpectralBasis` | `fy`, `Ccoeffs` | `T[t, y, x]` | `T[t, x]` |
| `Domain` | `SpectralBasis` | `T0[y, x]` | `T[t, y, x]` | not available |
| `Domain` | `BasesIter` | `T0[y, x]` | `T[t, y, x]` | not available |
| `Domain` | `BasesIter` | `fy`, `Ccoeffs` | not available | `T[t, x]` |
| `RotatedDomain` | `SpectralBasis` | `T0[y, x]` | `T[t, y, x]` | not available |
| `RotatedDomain` | `SpectralBasis` | `fx`, `Ccoeffs` | `T[t, y, x]` | not available |

- The initial condition is either a full field `T0[y, x]` on the domain's grid, or a
  separable one: a cross-stream profile (`fy` on `dom.y`, or `fx` on `rd.phys.x` for a
  rotated flow) times an along-stream function given by its Fourier coefficients
  `Ccoeffs`.
- `tvals` are the output times [[WHY: time unit and scaling]], starting from the
  initial condition at `t = 0`.
- `xs_average = true` returns the cross-stream (y) average of the solution without
  computing the 2-D field. "Not available" forms throw an `ArgumentError`.
- A `BasesIter` (the `ft` form of `compute_basis`) gives a flow whose amplitude varies
  in time. A `RotatedDomain` gives a flow along y; everything is then in the physical
  frame.
- A `SavedBasis` (what `compute_basis` returns under `spectral_io = :write`) is
  accepted wherever a `SpectralBasis` is: it is loaded from its file on entry. The
  levels of a `BasesIter` written that way are loaded one run at a time.

Each form has its own docstring below. In the REPL, `?evolve(dom, basis, T0, tvals)`
with the arguments defined shows only the docstring of the method that call would
use.
"""
function evolve end

function _check_avg_keywords(kwargs)
    bad = [k for k in keys(kwargs) if k in _ONLY_2D_KEYWORDS]
    isempty(bad) || throw(ArgumentError(
        "xs_average = true does not support the keyword(s) $(join(bad, ", ")); " *
        "they apply to the 2-D solution only"))
    return nothing
end

function _no_avg_path(form)
    throw(ArgumentError(
        "xs_average = true is not available for $form; the cross-stream average is " *
        "computed only from a profile fy and coefficients Ccoeffs on a Domain"))
end

@inline function _irfft_self_conjugate_mode(k::Integer, nx::Integer)
    m = k - 1
    return m == 0 || (iseven(nx) && m == nx ÷ 2)
end

function _require_basis_odd_coefficients(basis)
    (basis.Bk === nothing || basis.bn === nothing) &&
        throw(ArgumentError("basis must include odd coefficient data; call compute_basis(...; compute_odd=true)"))

    return nothing
end

# the domain the solve runs on, and its number of y points; a basis that uses the
# even periodic extension needs the doubled y grid (same aspect ratio: dom.L, not
# the grid period)
function _extended_domain(dom::Domain, basis::SpectralBasis)
    basis.even_extension || return dom, length(dom.y)
    ny = 2 * length(dom.y)
    return domain(dom.L, dom.M, length(dom.x), ny), ny
end

# advance the meter n steps (struct in types.jl)
function (a::_ProgressAdvance)(n::Integer = 1)
    lock(a.lock) do
        a.processed[] += n
        update!(a.p, a.processed[])
    end
    return nothing
end

"""
    _with_progress(f, n, desc, abort_msg; show = true)

Run `f(advance)` with a progress meter of `n` steps. `advance` is `nothing` when no
meter is shown (`show == false` or `n == 0`); otherwise `advance(k = 1)` moves it `k`
steps and is safe to call from several threads. The meter is finished when `f`
returns, and cancelled with `abort_msg` when it throws.
"""
function _with_progress(f, n::Integer, desc::AbstractString,
        abort_msg::AbstractString; show::Bool = true)
    p = show && n > 0 ? Progress(n; desc = desc) : nothing
    advance = p === nothing ? nothing : _ProgressAdvance(p, Ref(0), ReentrantLock())
    completed = false
    try
        result = f(advance)
        completed = true
        return result
    finally
        if p !== nothing
            completed ? finish!(p) : cancel(p, abort_msg)
        end
    end
end

# run f() with FFTW using all Julia threads when `enable`, restoring the old count
function _with_fftw_threads(f, enable::Bool)
    (enable && Threads.nthreads() > 1) || return f()
    old = FFTW.get_num_threads()
    FFTW.set_num_threads(Threads.nthreads())
    try
        return f()
    finally
        FFTW.set_num_threads(old)
    end
end

function _cosine_y_basis(y::AbstractVector, R::Integer)
    B = Matrix{Float64}(undef, length(y), R)
    for r in 0:(R - 1)
        @inbounds for iy in eachindex(y)
            B[iy, r + 1] = cos(2r * y[iy])
        end
    end
    return B
end

function _sine_y_basis(y::AbstractVector, R::Integer)
    B = Matrix{Float64}(undef, length(y), R)
    for r in 0:(R - 1)
        @inbounds for iy in eachindex(y)
            B[iy, r + 1] = sin(2(r + 1) * y[iy])
        end
    end
    return B
end

function _prepare_coefficient_mode_work_point(dom, basis, γ, γ_o, Pe, k, β0;
        float64::Bool = false, vcache = nothing)
    conj_spectrum = Pe < 0

    Ak0 = basis.Ak[k]
    # _stepping=:float64, a BigFloat entry of a set of
    # bases keeps V = By·ComplexF64(Ak) in `vcache[k]` across runs; the conjugate
    # spectrum of a negative level then uses conj(V), with no BigFloat copy conj.(Ak)
    cached = float64 && vcache !== nothing &&
             eltype(Ak0) <: Union{BigFloat, Complex{BigFloat}}
    Ak = conj_spectrum && !cached ? conj.(Ak0) : Ak0

    R, Nn = size(Ak)
    Kk = 2π * dom.K[k]
    if β0 === nothing
        βshift = im * (Float64(basis.β0) / 2) * Kk * Float64(Pe)
    else
        βshift = im * (Float64(β0) / 2) * Kk * Float64(Pe)
    end

    fy = 1 / _y_extension_scale(basis.even_extension)
    λ = ComplexF64.(basis.an[k])
    conj_spectrum && conj!(λ)

    @. λ = fy * λ / 4 + Kk^2 + βshift

    Nuse = min(R, length(γ))
    γlow = @view γ[1:Nuse]

    Tproj = promote_type(eltype(Ak), eltype(γ))
    projection = Vector{Tproj}(undef, Nn)
    if Nuse > 0
        if conj_spectrum && cached
            # transpose(conj(Ak))·γ = conj(transpose(Ak)·conj(γ))
            mul!(projection, transpose(view(Ak, 1:Nuse, :)), conj.(γlow))
            conj!(projection)
        else
            mul!(projection, transpose(view(Ak, 1:Nuse, :)), γlow)
        end
    else
        fill!(projection, zero(Tproj))
    end

    tail = cosine_tail_data(_ytilde(dom), γ, Nn)

    Bk = nothing
    R_o = 0
    Nno = 0
    λ_o = nothing
    projection_o = nothing
    tail_o = nothing

    if any(x -> abs(x) > 1e-6, γ_o)
        Bk0 = basis.Bk[k]
        # as Ak: under the cache, conj(V_o) replaces a BigFloat copy conj.(Bk)
        Bk = conj_spectrum && !cached ? conj.(Bk0) : Bk0
        R_o, Nno = size(Bk)

        λ_o = ComplexF64.(basis.bn[k])
        conj_spectrum && conj!(λ_o)
        @. λ_o = fy * λ_o / 4 + Kk^2 + βshift

        Nuse_o = min(R_o, length(γ_o))
        γlow_o = @view γ_o[1:Nuse_o]

        Tproj_o = promote_type(eltype(Bk), eltype(γ_o))
        projection_o = Vector{Tproj_o}(undef, Nno)
        if Nuse_o > 0
            if conj_spectrum && cached
                # transpose(conj(Bk))·γ_o = conj(transpose(Bk)·conj(γ_o))
                mul!(projection_o, transpose(view(Bk, 1:Nuse_o, :)), conj.(γlow_o))
                conj!(projection_o)
            else
                mul!(projection_o, transpose(view(Bk, 1:Nuse_o, :)), γlow_o)
            end
        else
            fill!(projection_o, zero(Tproj_o))
        end

        tail_o = sine_tail_data(_ytilde(dom), γ_o, R_o)
    end

    if float64
        # W·e with W rounded once to ComplexF64
        if cached
            V, V_o = _cached_V!(vcache, k, dom, Ak0, Bk)
            W = (conj_spectrum ? conj(V) : V) .* transpose(ComplexF64.(projection))
            # V and V_o are built from the unconjugated Ak0 and Bk0, so the cache
            # serves both signs of a level; By and By_o are real
            W_o = Bk === nothing ? nothing :
                  (conj_spectrum ? conj(V_o) : V_o) .*
                  transpose(ComplexF64.(projection_o))
        else
            W = _cosine_y_basis(_ytilde(dom), R) *
                ComplexF64.(Ak .* transpose(projection))
            W_o = Bk === nothing ? nothing :
                  _sine_y_basis(_ytilde(dom), R_o) *
                  ComplexF64.(Bk .* transpose(projection_o))
        end
        ny = length(dom.y)
        return (W = W, λ = λ, e = Vector{ComplexF64}(undef, Nn),
            f = Vector{ComplexF64}(undef, ny), tail = tail,
            W_o = W_o, λ_o = λ_o,
            e_o = Bk === nothing ? nothing : Vector{ComplexF64}(undef, Nno),
            f_o = W_o === nothing ? nothing : Vector{ComplexF64}(undef, ny),
            tail_o = tail_o)
    end

    By = _cosine_y_basis(_ytilde(dom), R)
    Tfield = promote_type(eltype(By), eltype(projection))

    e = Vector{ComplexF64}(undef, Nn)
    modal = similar(projection)
    coeff_y = Vector{Tproj}(undef, R)
    f = Vector{Tfield}(undef, length(dom.y))

    By_o = nothing
    e_o = nothing
    modal_o = nothing
    coeff_y_o = nothing
    f_o = nothing

    if Bk !== nothing
        By_o = _sine_y_basis(_ytilde(dom), R_o)
        Tfield_o = promote_type(eltype(By_o), eltype(projection_o))

        e_o = Vector{ComplexF64}(undef, Nno)
        modal_o = similar(projection_o)
        coeff_y_o = Vector{eltype(projection_o)}(undef, R_o)
        f_o = Vector{Tfield_o}(undef, length(dom.y))
    end

    return (Ak = Ak, λ = λ, projection = projection, By = By, e = e,
        modal = modal, coeff_y = coeff_y, f = f, tail = tail,
        Bk = Bk, λ_o = λ_o, projection_o = projection_o, By_o = By_o,
        e_o = e_o, modal_o = modal_o, coeff_y_o = coeff_y_o, f_o = f_o,
        tail_o = tail_o)
end

# V = By·ComplexF64(Ak) and V_o = By_o·ComplexF64(Bk) of entry k, from `vcache[k]`,
# built on first use. V_o is built the first time a run needs
# odd modes. `vcache[k]` is written only by the task that prepares entry k.
function _cached_V!(vcache, k, dom, Ak0, Bk)
    c = vcache[k]
    if c === nothing
        V = _cosine_y_basis(_ytilde(dom), size(Ak0, 1)) * ComplexF64.(Ak0)
        c = (V = V, V_o = nothing)
    end
    if Bk !== nothing && c.V_o === nothing
        c = (V = c.V, V_o = _sine_y_basis(_ytilde(dom), size(Bk, 1)) * ComplexF64.(Bk))
    end
    vcache[k] = c
    return c.V, c.V_o
end

# work for the x-modes `ks` (all of them by default); the other entries stay unset
function _prepare_coefficient_mode_work(
        dom::Domain, basis::SpectralBasis,
        γ::Union{Vector{<:Number}, Matrix{ComplexF64}},
        γ_o::Union{Vector{<:Number}, Matrix{ComplexF64}},
        Pe::Real, β0::Union{Nothing, Real}, ks = eachindex(dom.K);
        stepping::Symbol = :default, parallel::Bool = false, vcache = nothing)
    any(x -> abs(x) > 1e-6, γ_o) && _require_basis_odd_coefficients(basis)
    float64 = _check_stepping(stepping) === :float64

    work = Vector{Any}(undef, length(dom.K))
    function point(k)
        _prepare_coefficient_mode_work_point(dom, basis, _mode_column(γ, k),
            _mode_column(γ_o, k), Pe, k, β0; float64 = float64, vcache = vcache)
    end
    kv = collect(ks)
    if parallel && Threads.nthreads() > 1 && length(kv) > 1
        Threads.@threads :dynamic for k in kv
            work[k] = point(k)
        end
    else
        for k in kv
            work[k] = point(k)
        end
    end

    return work
end

function _time_chunks(nt::Integer, nchunks::Integer)
    chunks = Vector{UnitRange{Int}}(undef, nchunks)
    for i in 1:nchunks
        first = ((i - 1) * nt) ÷ nchunks + 1
        last = (i * nt) ÷ nchunks
        chunks[i] = first:last
    end
    return chunks
end

function _fetch_all_tasks(tasks)
    task_error = nothing
    task_backtrace = nothing

    for task in tasks
        try
            fetch(task)
        catch err
            if task_error === nothing
                task_error = err
                task_backtrace = catch_backtrace()
            end
        end
    end

    task_error === nothing || Base.throw_with_backtrace(task_error, task_backtrace)
    return nothing
end

function prepare_mode_data_avg(dom::Domain, Ak::Vector{Any}, avals::Vector{Any},
        γ::Union{Vector{Float64}, Matrix{ComplexF64}}, β0::Union{Nothing, Real},
        Pe::Real, fy::Real = 1.0)
    conj_spectrum = Pe < 0
    nk = length(dom.K)
    work = Vector{AvgModeWork}(undef, nk)

    βshift = im * (β0 / 2) * Pe

    for k in 1:nk
        Ak0 = Ak[k]
        Akk = conj_spectrum ? conj.(Ak0) : Ak0

        ank = conj_spectrum ? conj(avals[k]) : avals[k]

        Nn = length(ank)
        Kk = 2π * dom.K[k]
        Tmode = promote_type(eltype(Akk), eltype(ank), eltype(γ),
            typeof(βshift * Kk), typeof(Kk^2))

        A0 = Vector{Tmode}(undef, Nn)
        γproj = Vector{Tmode}(undef, Nn)
        e = Vector{Tmode}(undef, Nn)
        λ = Vector{Tmode}(undef, Nn)

        γk = _mode_column(γ, k)
        Nγ = min(length(γk), size(Akk, 1))

        copyto!(A0, vec(Akk[1, :]))

        mul!(γproj, transpose(view(Akk, 1:Nγ, :)), view(γk, 1:Nγ))

        @. λ = fy * ank / 4 + Kk^2 + βshift * Kk

        work[k] = AvgModeWork(A0, λ, γproj, e)
    end

    return work
end

function _add_tail!(f, tail, t, Kk, fy)
    m_tail, Atail, γtail, tmp = tail
    isempty(m_tail) && return nothing

    k2 = Kk^2
    @inbounds for j in eachindex(m_tail)
        tmp[j] = γtail[j] * exp(-Float64(t) * (fy * Float64(m_tail[j])^2 + k2))
    end
    mul!(f, Atail, tmp, one(eltype(f)), one(eltype(f)))

    return nothing
end

# col[iy] = scale·(f + f_o)[iy]·phase, keeping only the real part for a
# self-conjugate irfft mode; `nothing` for f_o, phase or scale skips that term
function _fill_mode_column!(col, f, f_o, phase, scale, self_conjugate::Bool)
    if self_conjugate
        @inbounds @simd for iy in eachindex(col)
            col[iy] = _lmul(scale,
                real(ComplexF64(_rmul(_even_plus_odd(f, f_o, iy), phase))))
        end
    else
        @inbounds @simd for iy in eachindex(col)
            col[iy] = _lmul(scale, ComplexF64(_rmul(_even_plus_odd(f, f_o, iy), phase)))
        end
    end
    return nothing
end

# the y profile of one x-mode at time t64, into wk.f (and wk.f_o): the default
# stepping may use BigFloat, with the eigenvectors as stored
function _solve_default_mode!(wk, t64, Kk, fyscale)
    @. wk.e = exp(-t64 * wk.λ)
    @. wk.modal = wk.projection * wk.e
    mul!(wk.coeff_y, wk.Ak, wk.modal)
    mul!(wk.f, wk.By, wk.coeff_y)
    _add_tail!(wk.f, wk.tail, t64, Kk, fyscale)

    if wk.projection_o !== nothing
        @. wk.e_o = exp(-t64 * wk.λ_o)
        @. wk.modal_o = wk.projection_o * wk.e_o
        mul!(wk.coeff_y_o, wk.Bk, wk.modal_o)
        mul!(wk.f_o, wk.By_o, wk.coeff_y_o)
        _add_tail!(wk.f_o, wk.tail_o, t64, Kk, fyscale)
    end
    return nothing
end

# the same, with the Float64 stepping: f = W·e
function _solve_float64_mode!(wk, t64, Kk, fyscale)
    @. wk.e = exp(-t64 * wk.λ)
    mul!(wk.f, wk.W, wk.e)
    _add_tail!(wk.f, wk.tail, t64, Kk, fyscale)

    if wk.W_o !== nothing
        @. wk.e_o = exp(-t64 * wk.λ_o)
        mul!(wk.f_o, wk.W_o, wk.e_o)
        _add_tail!(wk.f_o, wk.tail_o, t64, Kk, fyscale)
    end
    return nothing
end

function _solve_explicit_mode!(spectrum, work, dom, Ccoeffs, x0, nx, fyscale, t64, k;
        spectrum_star = nothing)
    wk = work[k]
    Kk = 2π * dom.K[k]

    if haskey(wk, :W)
        _solve_float64_mode!(wk, t64, Kk, fyscale)
    else
        _solve_default_mode!(wk, t64, Kk, fyscale)
    end

    self_conjugate = _irfft_self_conjugate_mode(k, nx)
    phase0 = Ccoeffs[k] * cis(Kk * x0)
    _fill_mode_column!(view(spectrum, :, k), wk.f, wk.f_o, phase0,
        self_conjugate ? nx : nx / 2, self_conjugate)

    if spectrum_star !== nothing
        _fill_mode_column!(view(spectrum_star, :, k), wk.f, wk.f_o, nothing, nothing,
            self_conjugate)
    end

    return nothing
end

function _solve_explicit_time!(T, it, t, spectrum, field, xplan, work,
        dom, Ccoeffs, x0, nx, nk, fyscale;
        parallel::Bool = false,
        modal_k::Union{Nothing, Int} = nothing,
        spectrum_star = nothing)
    fill!(spectrum, 0)
    spectrum_star === nothing || fill!(spectrum_star, 0)
    t64 = Float64(t)
    _ny = size(T, 2)

    if modal_k !== nothing
        _solve_explicit_mode!(spectrum, work, dom, Ccoeffs, x0,
            nx, fyscale, t64, modal_k;
            spectrum_star = spectrum_star)
    elseif parallel && Threads.nthreads() > 1 && nk > 1
        Threads.@threads :dynamic for k in 1:nk
            _solve_explicit_mode!(spectrum, work, dom, Ccoeffs, x0,
                nx, fyscale, t64, k;
                spectrum_star = spectrum_star)
        end
    else
        for k in 1:nk
            _solve_explicit_mode!(spectrum, work, dom, Ccoeffs, x0,
                nx, fyscale, t64, k;
                spectrum_star = spectrum_star)
        end
    end

    mul!(field, xplan, spectrum)
    @views T[it, :, :] .= field[1:_ny, :]
    return nothing
end

# shared 2-D solve. γ and γ_o are the coefficients of the even and odd y-modes: a
# vector (one profile for every x-mode, weighted by Ccoeffs) or a matrix (column k for
# x-mode k). Returns (T, spectrum_star); spectrum_star is nothing unless compute_Φky.
function _solve_explicit_core(dom::Domain, basis::SpectralBasis, γ, γ_o,
        Ccoeffs::AbstractVector{<:Number}, tvals;
        β0::Union{Nothing, Real}, Pe::Union{Nothing, Real}, show_progress::Bool,
        parallel::Bool, modal::Bool, compute_Φky::Bool, stepping::Symbol = :default,
        vcache = nothing)
    _check_stepping(stepping)
    _dom, ny = _extended_domain(dom, basis)
    fyscale = 1 / _y_extension_scale(basis.even_extension)
    _Pe = something(Pe, basis.Pe)

    nt, nx, nk = length(tvals), length(dom.x), length(dom.K)
    T = zeros(Float64, nt, length(dom.y), nx)
    x0 = dom.x[1]
    any(x -> abs(x) > 1e-6, γ_o) && _require_basis_odd_coefficients(basis)
    spectrum_star = compute_Φky ? zeros(ComplexF64, ny, nx ÷ 2 + 1) : nothing

    _with_progress(nt, "Computing time-evolving solution", "Time evolution aborted";
        show = show_progress) do advance
        _with_fftw_threads(parallel && !modal) do
            ik = modal ? findfirst(!iszero, Ccoeffs) : nothing
            work = _prepare_coefficient_mode_work(_dom, basis, γ, γ_o, _Pe, β0,
                ik === nothing ? eachindex(_dom.K) : (ik,);
                stepping = stepping, parallel = parallel && !modal, vcache = vcache)
            spectrum = zeros(ComplexF64, ny, nx ÷ 2 + 1)
            field = Matrix{Float64}(undef, ny, nx)
            xplan = plan_irfft(spectrum, nx, 2)

            for (it, t) in enumerate(tvals)
                _solve_explicit_time!(T, it, t, spectrum, field, xplan,
                    work, _dom, Ccoeffs, x0, nx, nk, fyscale;
                    parallel = parallel && !modal,
                    modal_k = ik,
                    spectrum_star = spectrum_star)
                advance === nothing || advance()
            end
        end
    end
    return T, spectrum_star
end

function _shear_evolve_2d(dom::Domain, basis::SpectralBasis, fy::Vector{Float64},
        Ccoeffs::Vector{<:Number}, tvals;
        β0::Union{Nothing, Real} = nothing,
        Pe::Union{Nothing, Real} = nothing,
        show_progress::Bool = true,
        parallel::Bool = true,
        modal::Bool = false,
        _stepping::Symbol = :default)
    γ, γ_o = y_modes(fy, dom; extend = basis.even_extension)
    T, _ = _solve_explicit_core(dom, basis, γ, γ_o, Ccoeffs, tvals;
        β0, Pe, show_progress, parallel, modal, compute_Φky = false,
        stepping = _stepping)
    return T
end

function _shear_evolve_2d(dom::Domain, basis::SpectralBasis, fy::Vector{ComplexF64},
        Ccoeffs::Vector{<:Number}, tvals;
        β0::Union{Nothing, Real} = nothing,
        Pe::Union{Nothing, Real} = nothing,
        show_progress::Bool = true,
        parallel::Bool = true,
        modal::Bool = false,
        compute_Φky::Bool = false,
        _stepping::Symbol = :default)
    γ, γ_o = y_modes(fy, dom; extend = basis.even_extension)
    return _solve_explicit_core(dom, basis, γ, γ_o, Ccoeffs, tvals;
        β0, Pe, show_progress, parallel, modal, compute_Φky, stepping = _stepping)
end

"""
    _shift_steps(shift, y, period = 2π) -> (m, actual_shift)

The whole number of grid steps `m` whose displacement `m·Δy`, with `Δy = period/length(y)`,
is nearest to `shift`, on the uniform periodic grid `y`; and that displacement. `shift`
must be in `[0, period]`; `shift = period` gives `m = 0`. The shift is snapped to a
multiple of the spacing, not to a grid point, so `circshift` by `m` rows is exact. A
half-way value rounds to the even `m`.
"""
function _shift_steps(shift::Real, y::AbstractVector, period::Real = 2π)
    0 ≤ shift ≤ period ||
        throw(ArgumentError("shift must be in [0, $period]; got $shift"))
    n = length(y)
    Δy = period / n
    m = mod(round(Int, shift / Δy), n)
    return m, m * Δy
end

function _shear_evolve_2d(dom::Domain, basis::SpectralBasis,
        T0::Matrix{Float64}, tvals;
        shift::Real = 0.0,
        compute_Φky::Bool = false,
        kwargs...)
    m, _ = _shift_steps(shift, dom.y)
    m == 0 && return _solve_explicit_T0(dom, basis, T0, tvals;
        compute_Φky = compute_Φky, kwargs...)
    basis.even_extension && throw(ArgumentError(
        "a non-zero shift is not supported for a basis that uses the even periodic " *
        "extension (the y direction has walls)"))
    out = _solve_explicit_T0(dom, basis, circshift(T0, (-m, 0)), tvals;
        compute_Φky = compute_Φky, kwargs...)
    compute_Φky || return circshift(out, (0, m, 0))
    T, spectrum_star = out
    return (circshift(T, (0, m, 0)), circshift(spectrum_star, (m, 0)))
end

function _solve_explicit_T0(dom::Domain, basis::SpectralBasis,
        T0::Matrix{Float64}, tvals;
        β0::Union{Nothing, Real} = nothing,
        Pe::Union{Nothing, Real} = nothing,
        show_progress::Bool = true,
        parallel::Bool = true,
        compute_Φky::Bool = false,
        _stepping::Symbol = :default,
        _vcache = nothing)
    # period of the uniform x grid; valid for any offset of x[1]
    # (this is 2π·dom.L, not dom.L )
    x_period = dom.x[end] - dom.x[1] + (dom.x[2] - dom.x[1])
    # x-decomposition first; the y-extension (if any) acts row-independently, so it
    # is applied afterwards to the coefficients
    c0_2D, ce_2D, co_2D = normal_mode_decomposition(T0, dom.x; Lx = x_period, dim = 2)
    Ces = hcat(c0_2D ./ 2, complex_x_coeffs(ce_2D, co_2D))
    γ, γ_o = y_modes(Ces, dom; extend = basis.even_extension)
    # each x-mode carries its own y profile (a column of γ), so unit weights
    T, spectrum_star = _solve_explicit_core(dom, basis, γ, γ_o,
        ones(ComplexF64, length(dom.K)), tvals;
        β0, Pe, show_progress, parallel, modal = false, compute_Φky,
        stepping = _stepping, vcache = _vcache)
    return compute_Φky ? (T, spectrum_star) : T
end

function _shear_evolve_2d(dom::Domain, bases::BasesIter,
        T0::Matrix{Float64}, tvals;
        β0::Union{Nothing, Real} = nothing,
        show_progress::Bool = true,
        _stepping::Symbol = :default)

    # discretize time evolution
    indT = bases.indT
    ivals = bases.ivals
    PEs = bases.Pes
    basis = bases.basis
    τ = tvals
    T = zeros(Float64, length(tvals), length(dom.y), length(dom.x))

    _with_progress(length(indT), "Computing time-evolving solution",
        "Time evolution aborted"; show = show_progress) do advance
        t0 = 0.0
        # _stepping=:float64, one cache per |level|, shared
        # by both signs, of V = By·ComplexF64(Ak) for the BigFloat entries
        nk = length(dom.K)
        vcaches = Dict{Int, Vector{Any}}()
        for it in eachindex(indT)
            i1, i2 = indT[it]
            tau = range(start = τ[i1], step = step(τ), stop = τ[i2]) .- t0
            vc = _check_stepping(_stepping) === :float64 ?
                 get!(() -> Vector{Any}(nothing, nk), vcaches, ivals[i1]) : nothing
            Tn = _shear_evolve_2d(dom, basis[ivals[i1]], T0, tau; show_progress = false,
                parallel = true, β0 = β0, Pe = PEs[i1], _stepping = _stepping,
                _vcache = vc)
            T[i1:i2, :, :] = Tn
            T0 = Tn[end, :, :]
            t0 = τ[i2]
            advance === nothing || advance()
        end
    end
    return T
end

function _require_rotatable_basis(basis::SpectralBasis)
    basis.even_extension && throw(ArgumentError(
        "a rotated flow must be even about the channel center; this basis uses the " *
        "even periodic extension"))
    return nothing
end

function _shear_evolve_2d(rd::RotatedDomain, basis::SpectralBasis, T0::Matrix{Float64},
        tvals; Pe::Union{Nothing, Real} = nothing, shift::Real = 0.0, kwargs...)
    0 ≤ shift ≤ 2π || throw(ArgumentError("shift must be in [0, 2π]; got $shift"))
    _require_rotatable_basis(basis)
    size(T0) == (length(rd.phys.y), length(rd.phys.x)) || throw(DimensionMismatch(
        "T0 must be (length(rd.phys.y), length(rd.phys.x)) = " *
        "$((length(rd.phys.y), length(rd.phys.x))); got $(size(T0))"))
    out = _shear_evolve_2d(rd.solver, basis, permutedims(T0),
        _collect_tvals(tvals) ./ rd.L^2;
        Pe = Pe === nothing ? nothing : Pe * rd.L, shift = shift / rd.L, kwargs...)
    return _rotated_to_phys(out)
end

function _shear_evolve_2d(rd::RotatedDomain, basis::SpectralBasis,
        fx::Union{Vector{Float64}, Vector{ComplexF64}}, Ccoeffs::Vector{<:Number}, tvals;
        Pe::Union{Nothing, Real} = nothing, kwargs...)
    _require_rotatable_basis(basis)
    length(fx) == length(rd.phys.x) || throw(DimensionMismatch(
        "fx must be sampled on rd.phys.x (length $(length(rd.phys.x))); " *
        "got length $(length(fx))"))
    length(Ccoeffs) == length(rd.solver.K) || throw(DimensionMismatch(
        "Ccoeffs must have length(rd.solver.K) = $(length(rd.solver.K)) entries; " *
        "got $(length(Ccoeffs))"))
    C′ = [(-1)^(k - 1) * Ccoeffs[k] for k in eachindex(Ccoeffs)]
    out = _shear_evolve_2d(rd.solver, basis, fx, C′, _collect_tvals(tvals) ./ rd.L^2;
        Pe = Pe === nothing ? nothing : Pe * rd.L, kwargs...)
    return _rotated_to_phys(out)
end

"""
    renewing_flows(rd::RotatedDomain, basis, rdbasis, T0::Matrix{Float64}, tvals, nΔt = 1;
        shifts = nothing, rng = nothing, show_progress = true, kwargs...)

Evolve `T0` in a renewing flow on a square box that alternates a shear flow with its
90° rotation.

The non-rotated flow (`basis`) runs first for `nΔt` steps of `tvals`, then the rotated
flow (`rdbasis`) for the next `nΔt` steps, and so on until `tvals` runs out; the last
segment may be shorter. Each segment starts from the last field of the one before.
As in the `BasesIter` method of [`evolve`](@ref), the flow switches at
`tvals[j·nΔt]`: with `tvals = δt:δt:…` every flow lasts `nΔt·δt`, while with
`tvals = 0:δt:…` the first flow lasts one step less. Start `tvals` at `δt` for flows
of equal length.

# Arguments
- `rd::RotatedDomain`: from [`rot_domain`](@ref), with `rd.L == 1` (a square box);
  otherwise an `ArgumentError` is thrown.
- `basis::SpectralBasis`: the non-rotated flow, from
  `compute_basis(flow, Pe, rd.phys, Ns)`.
- `rdbasis::SpectralBasis`: the rotated flow, from `compute_basis(flow, Pe, rd, Ns)`.
- `T0::Matrix{Float64}`: the field at `t = 0`, `(length(rd.phys.y), length(rd.phys.x))`.
- `tvals::AbstractRange`: the output times, with a positive step.
- `nΔt::Integer = 1`: the number of steps of `tvals` per segment, at least 1.

# Keywords
- `shifts = nothing`: shift each segment's flow along its shear direction (y for the
  non-rotated flow, x for the rotated one), as the `shift` keyword of `evolve`.
  - `nothing`: no shift.
  - a vector with one entry per segment (`cld(length(tvals), nΔt)` entries): segment
    `j` is shifted by `shifts[j]`. Each entry is a real number in `[0, 2π]`, snapped
    to the nearest whole number of grid steps.
  - `:rand`: a new shift for every segment, uniformly in `[0, 2π)`: segment `j` uses
    the `j`-th value of `2π * rand(rng)`, or of `2π * rand()` (the global random
    number generator) when `rng` is not given. After snapping, every whole number of
    grid steps is equally likely.
- `rng = nothing`: the random number generator of `shifts = :rand`. It may only be
  passed together with `shifts = :rand`. The drawn shifts are not returned, but they
  can be regenerated: with `rng = Xoshiro(seed)`,
  `r = Xoshiro(seed); [2π * rand(r) for _ in 1:cld(length(tvals), nΔt)]` gives the
  same values.
- `show_progress::Bool = true`: show a progress bar over the segments.
- Other keywords go unchanged to both `evolve` calls, so a `Pe` keyword overrides the
  Péclet number of both bases. `compute_Φky = true` and `shift` throw an
  `ArgumentError`.

# Returns
The 2-D field `T[t, y, x]` on `rd.phys`.
"""
function renewing_flows(rd::RotatedDomain, basis::SpectralBasis, rdbasis::SpectralBasis,
        T0::Matrix{Float64}, tvals::AbstractRange, nΔt::Integer = 1;
        shifts::Union{Nothing, Symbol, AbstractVector{<:Real}} = nothing,
        rng = nothing,
        show_progress::Bool = true, kwargs...)
    rd.L == 1 || throw(ArgumentError(
        "renewing_flows needs a square box (rd.L == 1); got rd.L = $(rd.L)"))
    _require_rotatable_basis(rdbasis)
    dom = rd.phys
    size(T0) == (length(dom.y), length(dom.x)) || throw(DimensionMismatch(
        "T0 must be (length(rd.phys.y), length(rd.phys.x)) = " *
        "$((length(dom.y), length(dom.x))); got $(size(T0))"))
    nΔt ≥ 1 || throw(ArgumentError("nΔt must be ≥ 1; got $nΔt"))
    step(tvals) > 0 ||
        throw(ArgumentError("tvals must have a positive step; got $(step(tvals))"))
    get(kwargs, :compute_Φky, false) &&
        throw(ArgumentError("renewing_flows does not support compute_Φky = true"))
    haskey(kwargs, :shift) && throw(ArgumentError(
        "renewing_flows takes per-segment shifts through `shifts`, not `shift`"))

    nt = length(tvals)
    T = zeros(Float64, nt, length(dom.y), length(dom.x))
    starts = 1:nΔt:nt
    shifts isa Symbol && shifts !== :rand &&
        throw(ArgumentError(
            "shifts must be nothing, :rand or a vector of shifts; got $(repr(shifts))"))
    rng === nothing || shifts === :rand ||
        throw(ArgumentError("rng is only used with shifts = :rand"))
    shifts isa AbstractVector && length(shifts) != length(starts) &&
        throw(DimensionMismatch(
            "shifts must have one entry per segment, cld(length(tvals), nΔt) = " *
            "$(length(starts)); got $(length(shifts))"))

    _with_progress(length(starts), "Computing renewing-flow solution",
        "Renewing-flow evolution aborted"; show = show_progress) do advance
        t_r = 0.0     # time of the current segment's initial condition
        Tj = T0
        for (j, i1) in enumerate(starts)
            idx = i1:min(i1 + nΔt - 1, nt)
            τ = tvals[idx] .- t_r
            # odd segments: the non-rotated flow; even segments: the rotated flow
            sj = shifts === nothing ? 0.0 :
                 shifts === :rand ? 2π * (rng === nothing ? rand() : rand(rng)) :
                 shifts[j]
            Tn = isodd(j) ?
                 _shear_evolve_2d(dom, basis, Tj, τ; shift = sj, show_progress = false,
                kwargs...) :
                 _shear_evolve_2d(rd, rdbasis, Tj, τ; shift = sj, show_progress = false,
                kwargs...)
            T[idx, :, :] .= Tn
            Tj = Tn[end, :, :]
            t_r = tvals[last(idx)]
            advance === nothing || advance()
        end
    end
    return T
end

function _avg_work_scratch(work)
    return [AvgModeWork(w.A0, w.λ, w.γproj, similar(w.e)) for w in work]
end

function _evolve_explicit_avg_time!(T, it, t, spec, work, dom, Ccoeffs, x0, nx)
    fill!(spec, 0)

    # it is missing the tail - initial condition that decay are pure normal mode
    # soln to diffusion equation (see add_tail! function in case of non-avg soln)

    for k in eachindex(dom.K)
        wk = work[k]

        @. wk.e = exp(-t * wk.λ)

        # Modal averages may use high precision;
        # FFTW reconstruction is intentionally Float64.
        favg = zero(eltype(wk.e))
        @inbounds @simd for n in eachindex(wk.e)
            favg += wk.A0[n] * wk.e[n] * wk.γproj[n]
        end

        # Big/complex arithmetic may happen above; FFTW boundary is here.
        z = ComplexF64(favg * Ccoeffs[k] * cis(2π * dom.K[k] * x0))

        if _irfft_self_conjugate_mode(k, nx)
            spec[k] = nx * real(z)
        else
            spec[k] = (nx / 2) * z
        end
    end

    @views T[it, :] .= irfft(spec, nx)
    return nothing
end

# per-mode work of the averaged solve; it uses only the cosine (even) y-modes
function _avg_work(dom::Domain, basis::SpectralBasis, fy, β0, Pe)
    γ, _ = y_modes(fy, dom; extend = basis.even_extension)
    return prepare_mode_data_avg(dom, basis.Ak, basis.an, γ,
        something(β0, basis.β0), something(Pe, basis.Pe),
        1 / _y_extension_scale(basis.even_extension))
end

function _shear_evolve_avg(dom::Domain, basis::SpectralBasis,
        fy::Vector{<:Number}, Ccoeffs::Vector{<:Number}, tvals;
        β0::Union{Nothing, Real} = nothing,
        Pe::Union{Nothing, Real} = nothing,
        show_progress::Bool = true,
        parallel::Bool = true)
    work = _avg_work(dom, basis, fy, β0, Pe)
    nt, nx, x0 = length(tvals), length(dom.x), dom.x[1]
    T = zeros(Float64, nt, nx)

    _with_progress(nt, "Computing time-evolving solution", "Time evolution aborted";
        show = show_progress) do advance
        if parallel && Threads.nthreads() > 1 && nt > 1
            tbuf = collect(tvals)
            chunks = _time_chunks(nt, min(Threads.nthreads(), nt))

            tasks = map(chunks) do chunk
                Threads.@spawn begin
                    local_work = _avg_work_scratch(work)
                    local_spec = zeros(ComplexF64, nx ÷ 2 + 1)

                    for it in chunk
                        _evolve_explicit_avg_time!(T, it, tbuf[it], local_spec,
                            local_work, dom, Ccoeffs, x0, nx)
                        advance === nothing || advance()
                    end
                end
            end

            _fetch_all_tasks(tasks)
        else
            spec = zeros(ComplexF64, nx ÷ 2 + 1)
            for (it, t) in enumerate(tvals)
                _evolve_explicit_avg_time!(T, it, t, spec, work, dom,
                    Ccoeffs, x0, nx)
                advance === nothing || advance()
            end
        end
    end

    return T
end

function _shear_evolve_avg(dom::Domain, basis::SpectralBasis,
        fy::Matrix{ComplexF64}, Ccoeffs::Vector{<:Number}, tvals;
        parallel::Bool = true,
        show_progress::Bool = true,
        β0::Union{Nothing, Real} = nothing,
        Pe::Union{Nothing, Real} = nothing)
    work = _avg_work(dom, basis, fy, β0, Pe)
    nx, x0 = length(dom.x), dom.x[1]
    T = zeros(Float64, length(tvals), nx)
    spec = zeros(ComplexF64, nx ÷ 2 + 1)

    for (it, t) in enumerate(tvals)
        _evolve_explicit_avg_time!(T, it, t, spec, work, dom,
            Ccoeffs, x0, nx)
    end

    return T
end

function _shear_evolve_avg(dom::Domain, bases::BasesIter,
        fy::Vector{Float64}, Ccoeffs::Vector{<:Number}, tvals;
        β0::Union{Nothing, Real} = nothing,
        show_progress::Bool = true)

    # discretize time evolution
    indT = bases.indT
    ivals = bases.ivals
    PEs = bases.Pes
    basis = bases.basis

    τ = tvals
    T = zeros(Float64, length(tvals), length(dom.x))

    _with_progress(length(indT), "Computing time-evolving solution",
        "Time evolution aborted"; show = show_progress) do advance
        t0 = 0.0
        fx = reconstruct_from_complex_coeffs(dom.x, 2pi * dom.K, Ccoeffs)
        Tp = fy * transpose(fx)
        C = Ccoeffs

        for it in eachindex(indT)
            tau = range(start = τ[indT[it][1]], step = step(τ),
                stop = τ[indT[it][2]]) .- t0
            # index once: a level written with spectral_io = :write loads on each index
            b = basis[ivals[indT[it][1]]]
            Tn = _shear_evolve_avg(dom, b, fy, C, tau;
                show_progress = false, parallel = true, β0 = β0, Pe = PEs[indT[it][1]])
            T[indT[it][1]:indT[it][2], :] = Tn
            t0 = τ[indT[it][2]]
            # get 2d-spectrum - the x-coefficients are already applied in Tp, don't
            # apply them again
            Tp, fy = _shear_evolve_2d(
                dom, b, Tp, [tau[1], tau[end]];
                show_progress = false, parallel = true, β0 = β0,
                Pe = PEs[indT[it][1]], compute_Φky = true)
            # For even-extension flows the spectrum lives on the doubled y-grid.
            # keep only the lower half.
            if b.even_extension
                fy = fy[1:length(dom.y), :]
            end
            Tp = Tp[end, :, :]
            C = ones(ComplexF64, length(dom.K))
            advance === nothing || advance()
        end
    end
    return T
end

"""
    evolve(dom::Domain, basis::SpectralBasis, fy::Vector, Ccoeffs, tvals;
        xs_average = false, β0 = nothing, Pe = nothing, show_progress = true,
        parallel = true, modal = false, compute_Φky = false)

Evolve the separable initial condition `fy(y)·f(x)` in the shear flow of `basis`.

# Arguments
- `dom::Domain`: the domain `basis` was built on.
- `basis::SpectralBasis`: from [`compute_basis`](@ref).
- `fy::Vector`: the cross-stream profile sampled on `dom.y`. The 2-D path takes a
  `Vector{Float64}` or a `Vector{ComplexF64}`; the averaged path takes any numeric
  vector.
- `Ccoeffs::Vector`: the along-stream Fourier coefficients of `f`, one per
  wavenumber of `dom.K`: `f(x) = Σₖ real(Ccoeffs[k]·e^{i·2πK[k]·x})`.
- `tvals`: the output times.

# Keywords
- `xs_average::Bool = false`: return the cross-stream average instead of the 2-D field.
- `β0 = nothing`: replaces `basis.β0` in the mean-flow term `i·(β0/2)·2πK·Pe` of the
  eigenvalues; `β0/2` is the mean of the flow.
- `Pe = nothing`: replaces `basis.Pe` in the sign of the flow (a negative `Pe` uses the
  conjugate spectrum) and in the mean-flow term. The eigenpairs stay those of the
  basis, computed at `abs(basis.Pe)`, so `abs(Pe)` should equal `abs(basis.Pe)`.
- `show_progress::Bool = true`: show a progress bar.
- `parallel::Bool = true`: use several threads.
- `modal::Bool = false` (2-D only): evolve only the first wavenumber whose `Ccoeffs`
  entry is non-zero, on one thread.
- `compute_Φky::Bool = false` (2-D only, `Vector{ComplexF64}` `fy` only): see Returns.

`modal` and `compute_Φky` with `xs_average = true` throw an `ArgumentError`.

# Returns
- `xs_average = false`, `Vector{Float64}` `fy`: the 2-D field `T[t, y, x]`.
- `xs_average = false`, `Vector{ComplexF64}` `fy`: the tuple `(T, spectrum_star)`,
  whatever `compute_Φky` is. `spectrum_star` is `nothing` unless `compute_Φky = true`.
  It then holds, in column `k`, the cross-stream profile of wavenumber `k` at the last
  time of `tvals`, before `Ccoeffs` is applied, on the y grid of the basis (twice as
  many rows under the even periodic extension).
- `xs_average = true`: the cross-stream average `T[t, x]`, the y-mean of the 2-D field.

# Examples
```julia
dom = domain(1, 1, 64, 64)
basis = compute_basis(:cos, 100.0, dom, 40)
fy = cos.(dom.y)
C = zeros(ComplexF64, length(dom.K)); C[2] = 1      # f(x) = cos(2πK[2]·x)
T = evolve(dom, basis, fy, C, 0:0.01:1)
Tavg = evolve(dom, basis, fy, C, 0:0.01:1; xs_average = true)
```
"""
function evolve(dom::Domain, basis::SpectralBasis, fy::Vector{<:Number},
        Ccoeffs::Vector{<:Number}, tvals; xs_average::Bool = false, kwargs...)
    xs_average || return _shear_evolve_2d(dom, basis, fy, Ccoeffs, tvals; kwargs...)
    _check_avg_keywords(kwargs)
    return _shear_evolve_avg(dom, basis, fy, Ccoeffs, tvals; kwargs...)
end

"""
    evolve(dom::Domain, basis::SpectralBasis, T0::Matrix{Float64}, tvals;
        shift = 0.0, β0 = nothing, Pe = nothing, show_progress = true, parallel = true,
        compute_Φky = false)

Evolve the initial condition `T0[y, x]` in the shear flow of `basis`. 2-D only:
`xs_average = true` throws an `ArgumentError`.

# Arguments
- `dom::Domain`: the domain `basis` was built on.
- `basis::SpectralBasis`: from [`compute_basis`](@ref).
- `T0::Matrix{Float64}`: the initial field on the grid, `(length(dom.y), length(dom.x))`.
- `tvals`: the output times.

# Keywords
- `shift::Real = 0.0`: move the flow along its shear direction, `U(y) → U(y − s)`,
  without a new basis: `T0` is moved by `−s`, evolved in the unshifted flow and the
  result moved back by `+s`. `shift` must be in `[0, 2π]`. The shift actually applied
  is the nearest whole number of grid steps, `s = m·Δy` with `m = round(shift/Δy)` and
  `Δy = 2π/length(dom.y)`, so it can differ from `shift` by up to `Δy/2`. A non-zero
  shift is not supported for a basis that uses the even periodic extension (the y
  direction then has walls).
- `β0`, `Pe`, `show_progress`, `parallel`: as in the profile method.
- `compute_Φky::Bool = false`: also return `spectrum_star`, as in the profile method,
  with one column per wavenumber. With a `shift`, it is moved back in y as well.

# Returns
The 2-D field `T[t, y, x]`, or `(T, spectrum_star)` with `compute_Φky = true`.

# Examples
```julia
dom = domain(1, 1, 64, 64)
basis = compute_basis(:cos, 100.0, dom, 40; compute_odd = true)
T0 = [exp(-((y - π)^2 + x^2)) for y in dom.y, x in dom.x]
T = evolve(dom, basis, T0, 0:0.01:1)
T = evolve(dom, basis, T0, 0:0.01:1; shift = π / 2)
```
"""
function evolve(dom::Domain, basis::SpectralBasis, T0::Matrix{Float64}, tvals;
        xs_average::Bool = false, kwargs...)
    xs_average && _no_avg_path("an initial condition T0::Matrix")
    return _shear_evolve_2d(dom, basis, T0, tvals; kwargs...)
end

"""
    evolve(dom::Domain, bases::BasesIter, T0::Matrix{Float64}, tvals;
        β0 = nothing, show_progress = true)

Evolve `T0[y, x]` in a shear flow whose amplitude varies in time. 2-D only:
`xs_average = true` throws an `ArgumentError`.

Each run of consecutive times at the same signed amplitude level (`bases.indT`) is
solved with that level's basis and signed Péclet number, starting from the last field
of the run before. The first run starts from `T0` at `t = 0`.

# Arguments
- `dom::Domain`: the domain `bases` was built on.
- `bases::BasesIter`: from the `ft` form of [`compute_basis`](@ref). Its `ft` has one
  entry per entry of `tvals`.
- `T0::Matrix{Float64}`: the initial field, `(length(dom.y), length(dom.x))`.
- `tvals::AbstractRange`: the output times. A range is required (its `step` is used).
  Between `tvals[i-1]` and `tvals[i]` the flow has the amplitude `ft[i]`; before
  `tvals[1]`, from `t = 0`, it has `ft[1]`.

# Keywords
- `β0`: as in the `SpectralBasis` methods.
- `show_progress::Bool = true`: show a progress bar.

# Returns
The 2-D field `T[t, y, x]`.
"""
function evolve(dom::Domain, bases::BasesIter, T0::Matrix{Float64}, tvals;
        xs_average::Bool = false, kwargs...)
    xs_average && _no_avg_path("an initial condition T0::Matrix")
    return _shear_evolve_2d(dom, bases, T0, tvals; kwargs...)
end

"""
    evolve(dom::Domain, bases::BasesIter, fy::Vector{Float64}, Ccoeffs, tvals;
        xs_average = true, β0 = nothing, show_progress = true)

The cross-stream average of the solution from `fy(y)·f(x)` in a shear flow whose
amplitude varies in time. Only `xs_average = true` is available: there is no 2-D
path for this form, so the default `xs_average = false` throws an `ArgumentError`.
For the 2-D field, pass the initial condition as a `T0` matrix.

The runs of `bases.indT` are solved as in the `BasesIter` `T0` method. Each run
restarts from the full cross-stream spectrum at the end of the run before, so the
result matches the y-mean of the 2-D solution.

# Arguments
- `dom::Domain`: the domain `bases` was built on.
- `bases::BasesIter`: from the `ft` form of [`compute_basis`](@ref).
- `fy::Vector{Float64}`: the cross-stream profile sampled on `dom.y`.
- `Ccoeffs::Vector`: the along-stream Fourier coefficients of `f`, as in the
  `SpectralBasis` profile method.
- `tvals::AbstractRange`: the output times, as in the `BasesIter` `T0` method.

# Keywords
- `xs_average::Bool`: must be `true`.
- `β0`, `show_progress`: as in the `BasesIter` `T0` method. `modal`, `compute_Φky` and
  `shift` throw an `ArgumentError`.

# Returns
The cross-stream average `T[t, x]`.
"""
function evolve(dom::Domain, bases::BasesIter, fy::Vector{Float64},
        Ccoeffs::Vector{<:Number}, tvals; xs_average::Bool = false, kwargs...)
    xs_average || throw(ArgumentError(
        "evolve(dom, ::BasesIter, fy, Ccoeffs, tvals) computes only the cross-stream " *
        "average: pass xs_average = true, or pass the initial condition as a T0 " *
        "matrix for the 2-D field"))
    _check_avg_keywords(kwargs)
    return _shear_evolve_avg(dom, bases, fy, Ccoeffs, tvals; kwargs...)
end

"""
    evolve(rd::RotatedDomain, basis::SpectralBasis, T0::Matrix{Float64}, tvals;
        Pe = nothing, shift = 0.0, kwargs...)

Evolve `T0[y, x]` in a shear flow rotated by 90° (flow along y, varying in x). 2-D
only: `xs_average = true` throws an `ArgumentError`.

Everything is in the physical frame of `rd`. Internally the solve runs on `rd.solver`
with the initial condition transposed, `t′ = t/L²` and `Pe′ = Pe·L`.

# Arguments
- `rd::RotatedDomain`: from [`rot_domain`](@ref).
- `basis::SpectralBasis`: from `compute_basis(flow, Pe, rd, Ns)`. A basis that uses
  the even periodic extension is rejected with an `ArgumentError`.
- `T0::Matrix{Float64}`: the initial field, `(length(rd.phys.y), length(rd.phys.x))`
  (rows are y); otherwise a `DimensionMismatch` is thrown.
- `tvals`: the output times, in the physical frame.

# Keywords
- `Pe = nothing`: the physical Péclet number, converted to `Pe·L`.
- `shift::Real = 0.0`: move the rotated flow along physical x,
  `V(x) ŷ → V(x − s) ŷ`. It must be in `[0, 2π]`, is passed to the solver frame as
  `shift/L` and snapped there to the nearest whole number of grid steps (see the
  `Domain` `T0` method), so the shift actually applied can differ from `shift` by up
  to half a grid step.
- Other keywords (`β0`, `show_progress`, `parallel`, `compute_Φky`) are passed to the
  `Domain` `T0` method.

# Returns
The 2-D field `T[t, y, x]` on `rd.phys`, or `(T, spectrum_star)` with
`compute_Φky = true`; `spectrum_star` stays in the solver layout `(y′, k′)`.
"""
function evolve(rd::RotatedDomain, basis::SpectralBasis, T0::Matrix{Float64}, tvals;
        xs_average::Bool = false, kwargs...)
    xs_average && _no_avg_path("a RotatedDomain")
    return _shear_evolve_2d(rd, basis, T0, tvals; kwargs...)
end

"""
    evolve(rd::RotatedDomain, basis::SpectralBasis, fx::Vector, Ccoeffs, tvals;
        Pe = nothing, kwargs...)

Evolve the separable initial condition `fx(x)·f(y)` in a shear flow rotated by 90°.
2-D only: `xs_average = true` throws an `ArgumentError`. As the `RotatedDomain` `T0`
method otherwise.

# Arguments
- `rd::RotatedDomain`, `basis::SpectralBasis`: as in the `RotatedDomain` `T0` method.
- `fx::Vector`: the cross-stream profile sampled on `rd.phys.x`, a `Vector{Float64}`
  or a `Vector{ComplexF64}`.
- `Ccoeffs::Vector`: the along-stream Fourier coefficients of
  `f(y) = Σₖ real(Ccoeffs[k]·e^{i(k−1)y})` on `rd.phys.y`, with
  `length(rd.solver.K)` entries. In the solver frame they become
  `(−1)^(k−1)·Ccoeffs[k]`, since `y = L·x′ + π`.
- `tvals`: the output times, in the physical frame.

# Keywords
- `Pe = nothing`: the physical Péclet number, converted to `Pe·L`.
- Other keywords are passed to the `Domain` profile method.

# Returns
What the `Domain` profile method with the same `fx` type returns, with `T` in the
physical layout `T[t, y, x]`. A returned `spectrum_star` stays in the solver layout
`(y′, k′)`.
"""
function evolve(rd::RotatedDomain, basis::SpectralBasis,
        fx::Union{Vector{Float64}, Vector{ComplexF64}}, Ccoeffs::Vector{<:Number}, tvals;
        xs_average::Bool = false, kwargs...)
    xs_average && _no_avg_path("a RotatedDomain")
    return _shear_evolve_2d(rd, basis, fx, Ccoeffs, tvals; kwargs...)
end

# A `SavedBasis` is loaded from its file on entry.
function evolve(dom::Domain, basis::SavedBasis, args...; kwargs...)
    evolve(dom, load_basis(basis), args...; kwargs...)
end
function evolve(rd::RotatedDomain, basis::SavedBasis, args...; kwargs...)
    evolve(rd, load_basis(basis), args...; kwargs...)
end
function renewing_flows(rd::RotatedDomain, basis::SavedBasis,
        rdbasis::Union{SpectralBasis, SavedBasis}, args...; kwargs...)
    renewing_flows(rd, load_basis(basis), load_basis(rdbasis), args...; kwargs...)
end
function renewing_flows(
        rd::RotatedDomain, basis::SpectralBasis, rdbasis::SavedBasis, args...;
        kwargs...)
    renewing_flows(rd, basis, load_basis(rdbasis), args...; kwargs...)
end
