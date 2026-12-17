using StirMix
using JLD2
using Random
using Test
using Aqua

include("helpers.jl")
include("fixtures.jl")

@testset "StirMix.jl" begin
    dom = fixture(:dom)
    fy_odd = @. sin.(dom.y)
    fy_even = @. cos.(dom.y)
    Pe = 1.0
    Pe_large = 1000.0

    @testset "spectral basis toggle" begin
        basis = compute_basis(:cos, Pe, dom, 10;
            show_progress = false)
        @test length(basis.qs) == length(dom.K)

        mixed_basis = compute_basis(:cos, Pe_large, dom, 10;
            show_progress = false,
            precision_policy = :mixed,
            qc0 = 5000, qc = 12000)
        @test any(q -> q isa ComplexF64, mixed_basis.qs)
        @test any(q -> q isa Complex{BigFloat}, mixed_basis.qs)

        even_basis = compute_basis(:cos, Pe, dom, 10;
            show_progress = false)

        odd_coeff_basis = compute_basis(:cos, Pe, dom, 10;
            show_progress = false,
            compute_odd = true)
        @test all(k -> odd_coeff_basis.an[k] !== nothing, eachindex(dom.K))
        @test all(k -> odd_coeff_basis.Ak[k] !== nothing, eachindex(dom.K))
        @test all(k -> odd_coeff_basis.bn[k] !== nothing, eachindex(dom.K))
        @test all(k -> odd_coeff_basis.Bk[k] !== nothing, eachindex(dom.K))

        @test all(k -> length(odd_coeff_basis.bn[k]) == size(odd_coeff_basis.Bk[k], 2),
            eachindex(dom.K))

        float64_progress_basis = redirect_stdout(devnull) do
            redirect_stderr(devnull) do
                compute_basis(:cos, Pe, dom, 10;
                    precision_policy = :float64)
            end
        end
        mixed_progress_basis = redirect_stdout(devnull) do
            redirect_stderr(devnull) do
                compute_basis(:cos, Pe_large, dom, 10;
                    precision_policy = :mixed,
                    qc0 = 5000, qc = 15000)
            end
        end

        @test length(float64_progress_basis.qs) == length(dom.K)
        @test length(mixed_progress_basis.qs) == length(dom.K)
        @test any(q -> q isa Complex{BigFloat}, mixed_progress_basis.qs)
    end

    @testset "spectral basis parallel chunks and progress" begin
        serial_basis, serial_output = capture_stderr() do
            compute_basis(:cos, Pe, dom, 10;
                precision_policy = :float64,
                parallel = false,
                compute_odd = true,
                sweep_chunk_size = Int32(2))
        end
        parallel_basis, parallel_output = capture_stderr() do
            compute_basis(:cos, Pe, dom, 10;
                precision_policy = :float64,
                compute_odd = true,
                sweep_chunk_size = 2)
        end

        @test serial_basis.qs == parallel_basis.qs
        @test all(k -> serial_basis.an[k] == parallel_basis.an[k], eachindex(dom.K))
        @test all(k -> serial_basis.Ak[k] == parallel_basis.Ak[k], eachindex(dom.K))
        @test all(k -> serial_basis.bn[k] == parallel_basis.bn[k], eachindex(dom.K))
        @test all(k -> serial_basis.Bk[k] == parallel_basis.Bk[k], eachindex(dom.K))
        @test isempty(serial_output) || occursin("Computing spectral basis", serial_output)
        @test isempty(parallel_output) ||
              occursin("Computing spectral basis", parallel_output)
        @test !occursin("aborted", lowercase(serial_output))
        @test !occursin("aborted", lowercase(parallel_output))

        mixed_serial = compute_basis(:cos, Pe_large, dom, 10;
            precision_policy = :mixed,
            qc0 = 5000, qc = 15000,
            parallel = false,
            sweep_chunk_size = 2,
            show_progress = false,
            compute_odd = true)
        mixed_parallel = compute_basis(:cos, Pe_large, dom, 10;
            precision_policy = :mixed,
            qc0 = 5000, qc = 15000,
            parallel = true,
            sweep_chunk_size = 2,
            show_progress = false,
            compute_odd = true)

        @test mixed_serial.qs == mixed_parallel.qs
        @test any(q -> q isa Complex{BigFloat}, mixed_parallel.qs)
        @test all(k -> mixed_serial.an[k] == mixed_parallel.an[k], eachindex(dom.K))
        @test all(k -> mixed_serial.Ak[k] == mixed_parallel.Ak[k], eachindex(dom.K))
        @test all(k -> mixed_serial.bn[k] == mixed_parallel.bn[k], eachindex(dom.K))
        @test all(k -> mixed_serial.Bk[k] == mixed_parallel.Bk[k], eachindex(dom.K))

        @test_throws ArgumentError compute_basis(:cos, Pe, dom, 10;
            show_progress = :false,
            precision_policy = :float64,
            sweep_chunk_size = 0)
    end

    @testset "spectral basis local file I/O" begin
        tmp = mktempdir()
        even_path = joinpath(tmp, "spectral-even.jld2")
        odd_path = joinpath(tmp, "spectral-odd.jld2")
        compute_path = joinpath(tmp, "spectral-compute.jld2")

        saved_even = compute_basis(:cos, Pe, dom, 10;
            show_progress = false,
            filename = even_path,
            spectral_io = :write)
        @test isfile(even_path)
        # :write returns a handle to the file, not the eigenpairs
        @test saved_even isa StirMix.SavedBasis
        @test saved_even.path == abspath(even_path)
        @test saved_even.Pe == Float64(Pe) && saved_even.even_extension === false
        written_even = load_basis(saved_even)
        @test written_even isa StirMix.SpectralBasis
        @test load_basis(written_even) === written_even

        even_meta = StirMix.open_metadata(even_path)
        @test even_meta.schema_version == StirMix._SPECTRAL_DATA_SCHEMA_VERSION
        @test even_meta.Pe == Float64(Pe)
        @test even_meta.Ns == 10
        @test even_meta.precision_policy === :float64
        @test even_meta.qc0 == 1000.0
        @test even_meta.qc === nothing
        @test even_meta.compute_odd === false
        @test even_meta.even_extension === false
        @test even_meta.nk == length(dom.K)
        @test even_meta.has_odd === false
        @test even_meta.nkeys == length(dom.K)
        @test even_meta.domain_L == dom.L
        @test even_meta.domain_M == dom.M
        @test even_meta.domain_Nx == dom.Nx
        @test even_meta.domain_Ny == dom.Ny
        @test even_meta.K == dom.K
        @test even_meta.beta0 == written_even.β0
        @test even_meta.beta == written_even.β
        @test even_meta.bigfloat_precision_bits_at_write == precision(BigFloat)

        metadata_domain = domain(even_meta.domain_L, even_meta.domain_M,
            even_meta.domain_Nx, even_meta.domain_Ny)
        @test metadata_domain.K == even_meta.K

        metadata_basis = compute_basis(:cos, even_meta.Pe, metadata_domain, even_meta.Ns;
            show_progress = false,
            filename = even_path,
            spectral_io = :read)
        @test metadata_basis.qs == written_even.qs
        @test metadata_basis.an == written_even.an
        @test metadata_basis.Ak == written_even.Ak

        # a different Pe is rejected on read
        @test_throws ArgumentError compute_basis(:cos, Pe_large, dom, 10;
            show_progress = false,
            filename = even_path,
            spectral_io = :read)
        read_even = compute_basis(:cos, Pe, dom, 10;
            show_progress = false,
            filename = even_path,
            spectral_io = :read)
        @test read_even.qs == written_even.qs
        @test read_even.β0 == written_even.β0
        @test read_even.β == written_even.β
        @test read_even.an == written_even.an
        @test read_even.Ak == written_even.Ak
        @test read_even.bn === nothing
        @test read_even.Bk === nothing
        @test read_even.Pe == written_even.Pe
        @test read_even.even_extension == written_even.even_extension

        compute_only = compute_basis(:cos, Pe, dom, 10;
            show_progress = false,
            filename = compute_path,
            spectral_io = :compute)
        @test length(compute_only.qs) == length(dom.K)
        @test !isfile(compute_path)

        written_odd = load_basis(compute_basis(:cos, Pe, dom, 10;
            show_progress = false,
            compute_odd = true,
            filename = odd_path,
            spectral_io = :write))
        @test isfile(odd_path)
        odd_meta = StirMix.open_metadata(odd_path)
        @test odd_meta.compute_odd === true
        @test odd_meta.has_odd === true
        @test odd_meta.nkeys == length(dom.K)

        read_odd = compute_basis(:cos, Pe, dom, 10;
            show_progress = false,
            compute_odd = true,
            filename = odd_path,
            spectral_io = "read")
        @test read_odd.qs == written_odd.qs
        @test read_odd.an == written_odd.an
        @test read_odd.Ak == written_odd.Ak
        @test read_odd.bn == written_odd.bn
        @test read_odd.Bk == written_odd.Bk

        # test that errs when file not there.
        @test_throws ArgumentError compute_basis(:cos, Pe, dom, 10;
            show_progress = false,
            filename = joinpath(tmp, "missing.jld2"),
            spectral_io = :read)
        @test_throws ArgumentError StirMix.open_metadata(joinpath(
            tmp, "missing-metadata.jld2"))

        # test that filename is required
        @test_throws ArgumentError compute_basis(:cos, Pe, dom, 10;
            show_progress = false,
            spectral_io = :write)
    end

    @testset "spectral I/O helper behavior" begin
        tmp = mktempdir()

        path, mode = StirMix._normalize_spectral_io(nothing, :compute)
        @test path === nothing
        @test mode === :compute

        path, mode = StirMix._normalize_spectral_io(SubString("basis.jld2", 1, 10), "read")
        @test path == "basis.jld2"
        @test mode === :read

        @test_throws ArgumentError StirMix._normalize_spectral_io(nothing, :read)
        @test_throws ArgumentError StirMix._normalize_spectral_io("", :read)
        @test_throws ArgumentError StirMix._normalize_spectral_io(10, :read)
        @test rejects(() -> StirMix._normalize_spectral_io("basis.jld2", :refresh),
            "spectral_io must be one of")
        # the behavior below is not yet supported
        @test_throws ArgumentError StirMix._normalize_spectral_io("basis.jld2", :reuse)

        _, β0, β, even_extension = StirMix.flow_decomposition(:cos, dom)
        meta = StirMix._spectral_io_metadata(dom, Pe, nothing, β0, β;
            precision_policy = :mixed,
            qc0 = 5000,
            qc = 15000,
            compute_odd = true,
            even_extension = even_extension)
        @test meta.Pe == Float64(Pe)
        @test meta.Ns === nothing
        @test meta.precision_policy == "mixed"
        @test meta.qc0 == 5000
        @test meta.qc == 15000
        @test meta.compute_odd === true
        @test meta.even_extension == even_extension
        @test meta.K == dom.K
        @test meta.K !== dom.K
        @test meta.beta == β
        @test meta.beta !== β
        @test meta.bigfloat_precision_bits_at_write == precision(BigFloat)

        optional_path = joinpath(tmp, "optional-meta.jld2")
        jldopen(optional_path, "w") do f
            StirMix._write_optional_meta!(f, "qc", nothing)
            StirMix._write_optional_meta!(f, "Ns", 10)
        end
        jldopen(optional_path, "r") do f
            @test f["meta/qc_isnothing"] === true
            @test !haskey(f, "meta/qc")
            @test f["meta/Ns_isnothing"] === false
            @test f["meta/Ns"] == 10
        end

        # pool and level group names widen past 6 digits
        @test StirMix._spectral_entry_key_width(2) == 6
        @test StirMix._spectral_entry_key_width(999_999) == 6
        @test StirMix._spectral_entry_key_width(1_000_000) == 7
        @test StirMix._pool_root(2, 6) == "pool/000002/"
        @test StirMix._level_root(1, 7) == "level/0000001/"

        basis = StirMix.SpectralBasis(
            Any[0.0 + 0.0im, 1.0im],
            1.0,
            [-0.5],
            Any[ComplexF64[1], ComplexF64[2, 3]],
            Any[ComplexF64[4], ComplexF64[5, 6]],
            Any[reshape(ComplexF64[1], 1, 1), ComplexF64[1 0; 0 1]],
            Any[reshape(ComplexF64[1], 1, 1), ComplexF64[0 1; 1 0]],
            Pe,
            false
        )

        spectral_path = joinpath(tmp, "nested", "basis.jld2")
        StirMix._write_spectral_data(spectral_path, basis, meta)
        @test isfile(spectral_path)

        jldopen(spectral_path, "r") do f
            @test f["meta/schema_version"] == StirMix._SPECTRAL_DATA_SCHEMA_VERSION
            @test f["meta/Ns_isnothing"] === true
            @test f["meta/precision_policy"] == "mixed"
            @test f["meta/kind"] == "basis"
            @test f["meta/nlevels"] == 1
            @test f["level/000001/map"] == [0, 1]
            @test f["pool/keys"] == [0, 1]
            @test f["pool/has_odd"] === true
            @test haskey(f, "pool/000001/Bk")
        end

        loaded = StirMix._read_spectral_data(spectral_path)
        @test loaded.qs == basis.qs
        @test loaded.β0 == basis.β0
        # β is reconstructed from metadata, not from a raw serialized basis field.
        @test loaded.β == meta.beta
        @test loaded.an == basis.an
        @test loaded.bn == basis.bn
        @test loaded.Ak == basis.Ak
        @test loaded.Bk == basis.Bk
        @test loaded.Pe == basis.Pe
        @test loaded.even_extension == basis.even_extension

        malformed_path = joinpath(tmp, "malformed.jld2")
        jldopen(malformed_path, "w") do f
            f["data/nk"] = 1
            f["data/has_odd"] = false
            f["data/qs/000001"] = 0.0 + 0.0im
            f["meta/beta0"] = 1.0
            f["meta/beta"] = [-0.5]
            f["meta/Pe"] = Pe
            f["meta/even_extension"] = false
        end
        @test_throws ArgumentError StirMix._read_spectral_data(malformed_path)
    end

    @testset "compute_basis: keywords, fields and file I/O " begin
        dom = fixture(:dom)
        tmp = mktempdir()
        set_path = joinpath(tmp, "bases.jld2")
        Pe_b = 2.0
        nt = 1
        ft = sin.(2π .* range(0, 1, length = 20))   # changes sign

        written = compute_basis(:cos, Pe_b, dom, ft, 10; nt = nt,
            compute_odd = true, show_progress = false,
            filename = set_path, spectral_io = :write)
        @test isfile(set_path)

        # fields: one basis per level of 0:2^-nt:1, whichever levels ft visits
        @test length(written.basis) == length(written.vals) == 2^nt + 1
        @test written.vals == [0.0, 0.5, 1.0]
        @test length(written.nft) == length(ft)
        @test written.Pes == Pe_b .* written.nft
        @test first(written.indT)[1] == 1
        @test last(written.indT)[2] == length(ft)
        @test all(written.indT[i][2] + 1 == written.indT[i + 1][1]
        for i in 1:(length(written.indT) - 1))

        # keywords are forwarded to compute_basis
        @test all(b -> b.bn !== nothing && b.Bk !== nothing, written.basis)
        ref = compute_basis(:cos, Pe_b * written.vals[3], dom, 10;
            compute_odd = true, show_progress = false)
        @test written.basis[3].qs == ref.qs
        @test written.basis[3].β0 == ref.β0
        @test written.basis[3].β == ref.β
        @test written.basis[3].Pe == ref.Pe

        # :read, for a different ft at the same nt, equals :compute for that ft
        ft2 = cos.(3π .* range(0, 1, length = 15))
        read2 = compute_basis(:cos, Pe_b, dom, ft2, 10; nt = nt,
            show_progress = false, filename = set_path, spectral_io = :read)
        computed2 = compute_basis(:cos, Pe_b, dom, ft2, 10; nt = nt,
            compute_odd = true, show_progress = false)
        for name in (:nft, :Pes, :vals, :ivals, :indT)
            @test read2[name] == computed2[name]
        end
        for (r, w) in zip(read2.basis, written.basis)
            @test r.qs == w.qs
            @test r.an == w.an
            @test r.Ak == w.Ak
            @test r.bn == w.bn
            @test r.Bk == w.Bk
            @test r.β0 == w.β0
            @test r.β == w.β
            @test r.Pe == w.Pe
            @test r.even_extension == w.even_extension
        end

        # :read rejects a different nt or Pe, naming the stored and requested values
        @test rejects(
            () -> compute_basis(:cos, Pe_b, dom, ft, 10; nt = 2,
                filename = set_path, spectral_io = :read),
            "nt = 1",
            "nt = 2")
        @test_throws ArgumentError compute_basis(:cos, 3.0, dom, ft, 10; nt = nt,
            filename = set_path, spectral_io = :read)

        # set and single-basis files are not interchangeable
        single_path = joinpath(tmp, "single.jld2")
        compute_basis(:cos, Pe_b, dom, 10; show_progress = false,
            filename = single_path, spectral_io = :write)
        @test_throws ArgumentError compute_basis(:cos, Pe_b, dom, ft, 10; nt = nt,
            filename = single_path, spectral_io = :read)
        @test_throws ArgumentError compute_basis(:cos, Pe_b, dom, 10;
            filename = set_path, spectral_io = :read)
        @test_throws ArgumentError StirMix.open_metadata(set_path)

        # missing file, missing filename, and :compute leaves disk alone
        @test_throws ArgumentError compute_basis(:cos, Pe_b, dom, ft, 10; nt = nt,
            filename = joinpath(tmp, "missing.jld2"), spectral_io = :read)
        @test_throws ArgumentError compute_basis(:cos, Pe_b, dom, ft, 10; nt = nt,
            show_progress = false, spectral_io = :write)
        compute_path = joinpath(tmp, "compute.jld2")
        compute_basis(:cos, Pe_b, dom, ft, 10; nt = 0, show_progress = false,
            filename = compute_path, spectral_io = :compute)
        @test !isfile(compute_path)
    end

    @testset "_read_bases_set: the levels depend on nt only, not on ft (TASK-011)" begin
        # quasi-periodic amplitude in [-1, 1], sampled at irregular times
        qp(t) = (sin.(t) .+ sin.(sqrt(2) .* t)) ./ 2
        rng = MersenneTwister(11)
        t_short = sort(rand(rng, 37)) .* 10
        t_long = sort(rand(rng, 2000)) .* 20    # twice the span, ~50x the samples
        fts = (
            short = qp(t_short),
            long = qp(t_long),
            nonnegative = abs.(qp(t_long)),     # no sign change: the other branch
            constant = fill(0.3, 5),
            clamped = [2.5, -7.0],              # outside [-1, 1]
            single = [1.0],
            empty = Float64[]
        )

        # vals_pos is 0:2^-nt:1, bit for bit, whatever the length or values of ft
        for nt in 0:8, ft in fts
            _, _, _, vals_pos, _ = StirMix.time_resample(ft; nt = nt)
            @test vals_pos == collect(0.0:(1 / 2^nt):1.0)
        end

        # a set written for one ft is read back for every other ft at the same nt
        dom = fixture(:dom)
        Pe_b = 2.0
        nt = 1
        path = joinpath(mktempdir(), "bases.jld2")
        written = compute_basis(:cos, Pe_b, dom, fts.short, 10; nt = nt,
            show_progress = false, filename = path, spectral_io = :write)
        for ft in fts
            _, _, _, vals_pos, _ = StirMix.time_resample(ft; nt = nt)
            bases = StirMix._read_bases_set(path; nt = nt, Pe = Pe_b, levels = vals_pos)
            @test length(bases) == 2^nt + 1
            @test all(
                k -> bases[k].qs == written.basis[k].qs &&
                    bases[k].Pe == written.basis[k].Pe,
                eachindex(bases))
        end

        # through compute_basis: the longer ft keeps its own time fields
        long = compute_basis(:cos, Pe_b, dom, fts.long, 10; nt = nt,
            filename = path, spectral_io = :read)
        @test long.vals == written.vals
        @test length(long.nft) == length(fts.long)
        @test long.Pes == Pe_b .* long.nft

        # what is rejected is a level grid that does not belong to nt
        @test_throws ArgumentError StirMix._read_bases_set(path; nt = nt, Pe = Pe_b,
            levels = [0.0, 1.0])
        @test_throws ArgumentError StirMix._read_bases_set(path; nt = 2, Pe = Pe_b,
            levels = collect(0.0:0.25:1.0))
    end

    @testset "saved basis metadata is checked on read" begin
        dom = fixture(:dom)
        tmp = mktempdir()
        sampled(d) = d.y ./ 2π .+ 0.3 .* cos.(2 .* d.y)
        U = sampled(dom)
        path = joinpath(tmp, "basis.jld2")
        written = load_basis(compute_basis(U, 1.0, dom, 10; show_progress = false,
            filename = path, spectral_io = :write))
        read_basis(args...; kw...) = compute_basis(args...; show_progress = false,
            filename = path, spectral_io = :read, kw...)

        # matching arguments return the stored basis
        @test read_basis(U, 1.0, dom, 10).qs == written.qs

        # one mismatch at a time, each named in the message
        @test rejects(() -> read_basis(U, 2.0, dom, 10), "Pe stored")
        @test rejects(() -> read_basis(U, -1.0, dom, 10), "Pe stored")
        @test rejects(() -> read_basis(U, 1.0, dom, 12), "Ns stored")
        dNx = domain(0.5, 1, 16, 50)
        @test rejects(() -> read_basis(U, 1.0, dNx, 10), "domain_Nx")
        dNy = domain(0.5, 1, 8, 64)
        @test rejects(() -> read_basis(sampled(dNy), 1.0, dNy, 10), "domain_Ny")
        dL = domain(1, 1, 8, 50)
        @test rejects(() -> read_basis(U, 1.0, dL, 10), "domain_L")
        @test rejects(() -> read_basis(:cos, 1.0, dom, 10), "beta")
        @test rejects(() -> read_basis(U .+ 0.01 .* cos.(dom.y), 1.0, dom, 10), "beta")
        @test rejects(
            () -> read_basis(U, 1.0, dom, 10; precision_policy = :mixed,
                qc0 = 5000, qc = 12000),
            "precision_policy")
        @test rejects(() -> read_basis(U, 1.0, dom, 10; compute_odd = true), "odd modes")

        # accepted: round-off in the flow, and settings that do not change the basis
        @test read_basis(U .+ 1e-15 .* cos.(dom.y), 1.0, dom, 10).qs == written.qs
        @test read_basis(U, 1.0, dom, 10; qc0 = 5.0, qc = 7.0).qs == written.qs  # :float64
        @test read_basis(U, 1.0, dom, 10; parallel = false, sweep_chunk_size = 2).qs ==
              written.qs

        # a file with odd modes serves a call that does not need them
        odd_path = joinpath(tmp, "odd.jld2")
        compute_basis(:cos, 1.0, dom, 10; show_progress = false, compute_odd = true,
            filename = odd_path, spectral_io = :write)
        @test compute_basis(:cos, 1.0, dom, 10; filename = odd_path,
            spectral_io = :read).bn !== nothing

        # under :mixed, qc0 and qc are compared too
        mixed_path = joinpath(tmp, "mixed.jld2")
        compute_basis(:cos, 1.0, dom, 10; show_progress = false,
            precision_policy = :mixed, qc0 = 5000, qc = 12000,
            filename = mixed_path, spectral_io = :write)
        @test compute_basis(:cos, 1.0, dom, 10; precision_policy = :mixed,
            qc0 = 5000, qc = 12000, filename = mixed_path,
            spectral_io = :read) isa StirMix.SpectralBasis
        @test rejects(
            () -> compute_basis(:cos, 1.0, dom, 10;
                precision_policy = :mixed, qc0 = 4000, qc = 12000,
                filename = mixed_path, spectral_io = :read),
            "qc0")

        # RotatedDomain: checked in the solver frame
        rd = fixture(:square_rd)
        rot_path = joinpath(tmp, "rot.jld2")
        compute_basis(:cos, 1.0, rd, 10; show_progress = false,
            filename = rot_path, spectral_io = :write)
        @test compute_basis(:cos, 1.0, rd, 10; filename = rot_path,
            spectral_io = :read) isa StirMix.SpectralBasis
        @test rejects(
            () -> compute_basis(:cos, 2.0, rd, 10; filename = rot_path,
                spectral_io = :read),
            "Pe stored")

        # set files from compute_basis get the same check
        set_path = joinpath(tmp, "set.jld2")
        ft = sin.(2π .* range(0, 1, length = 12))
        compute_basis(:cos, 1.0, dom, ft, 10; nt = 0, show_progress = false,
            filename = set_path, spectral_io = :write)
        read_set(U_, d, Ns) = compute_basis(U_, 1.0, d, ft, Ns; nt = 0,
            filename = set_path, spectral_io = :read)
        @test length(read_set(:cos, dom, 10).basis) == 2
        @test rejects(() -> read_set(:cos, dom, 12), "Ns stored")
        @test rejects(() -> read_set(:cos, dL, 10), "domain_L")
        @test rejects(() -> read_set(:linear, dom, 10), "beta")
    end

    @testset "averaged preparation reuses mixed spectral data" begin
        ccoeffs = ones(ComplexF64, length(dom.K))

        basis = fixture(:cos)
        field = evolve(dom, basis, fy_even, ccoeffs, [0.1];
            show_progress = false)
        @test size(field) == (1, length(dom.y), length(dom.x))

        basis = compute_basis(:cos, Pe_large, dom, 10; precision_policy = :mixed,
            qc0 = 5000, qc = 15000,
            compute_odd = false,
            show_progress = false)
        avg_field = evolve(dom, basis, fy_even, ccoeffs, [0.1]; xs_average = true,
            show_progress = false)

        @test size(avg_field) == (1, length(dom.x))
    end

    @testset "explicit evolution progress" begin
        ccoeffs = ones(ComplexF64, length(dom.K))
        tvals = [0.1, 0.2, 0.3]
        progress_tvals = ProgressTestTimes(tvals)

        basis = fixture(:cos)
        field = evolve(dom, basis, fy_even, ccoeffs, tvals; show_progress = false)
        parallel_field = evolve(dom, basis, fy_even, ccoeffs, tvals;
            parallel = true, show_progress = false)
        coefficient_field = evolve(dom, basis, fy_even, ccoeffs, tvals;
            show_progress = false)

        coefficient_basis = compute_basis(:cos, Pe, dom, 10;
            show_progress = false,
            precision_policy = :float64,
            compute_odd = false)
        coefficient_only_field = evolve(dom, coefficient_basis, fy_even,
            ccoeffs, tvals;
            show_progress = false)

        no_progress_field, no_progress_output = capture_stderr() do
            evolve(dom, basis, fy_even, ccoeffs, progress_tvals;
                show_progress = false)
        end
        progress_field, progress_output = capture_stderr() do
            evolve(dom, basis, fy_even, ccoeffs, progress_tvals;
                show_progress = true)
        end

        avg_field = evolve(
            dom, basis, fy_even, ccoeffs, tvals; show_progress = false, xs_average = true)
        parallel_avg = evolve(dom, basis, fy_even, ccoeffs, tvals; xs_average = true,
            parallel = true, show_progress = false)

        no_progress_avg, no_progress_avg_output = capture_stderr() do
            evolve(dom, basis, fy_even, ccoeffs, progress_tvals; xs_average = true,
                show_progress = false)
        end
        progress_avg, progress_avg_output = capture_stderr() do
            evolve(dom, basis, fy_even, ccoeffs, progress_tvals; xs_average = true,
                show_progress = true)
        end

        @test no_progress_field == field
        @test progress_field == field
        @test parallel_field ≈ field
        @test coefficient_field ≈ field
        @test coefficient_only_field ≈ field
        @test coefficient_basis.bn === nothing
        @test isempty(no_progress_output)
        @test occursin("Computing time-evolving solution", progress_output)
        @test !occursin("aborted", lowercase(progress_output))

        @test no_progress_avg == avg_field
        @test progress_avg == avg_field
        @test parallel_avg ≈ avg_field
        @test isempty(no_progress_avg_output)
        @test occursin("Computing time-evolving solution", progress_avg_output)
        @test !occursin("aborted", lowercase(progress_avg_output))
    end

    @testset "evolve tvals type compatibility" begin
        ccoeffs = ones(ComplexF64, length(dom.K))
        basis = fixture(:cos)

        reference = evolve(
            dom, basis, fy_even, ccoeffs, [0.1, 0.2, 0.3]; show_progress = false)

        for tvals in [0.1:0.1:0.3, ProgressTestTimes([0.1, 0.2, 0.3])]
            @test evolve(
                dom, basis, fy_even, ccoeffs, tvals; show_progress = false) ≈ reference
        end

        scalar_ref = evolve(
            dom, basis, fy_even, ccoeffs, [0.1]; show_progress = false)
        @test evolve(dom, basis, fy_even, ccoeffs, 0.1; show_progress = false) ≈
              scalar_ref
    end

    @testset "time resampling ranges" begin
        nft, vals, ivals = StirMix.time_resample([0.0, 0.24, 0.26, 0.74, 0.76, 1.0];
            nt = 1)
        @test vals == [0.0, 0.5, 1.0]
        @test nft == [0.0, 0.0, 0.5, 0.5, 1.0, 1.0]
        @test ivals == [1, 1, 2, 2, 3, 3]
        @test vals[ivals] == nft

        signed_nft, signed_vals, signed_ivals = StirMix.time_resample(
            [-1.0, -0.74, -0.26, 0.26, 0.74, 1.0]; nt = 1)
        @test signed_vals == [-1.0, -0.5, 0.0, 0.5, 1.0]
        @test signed_nft == [-1.0, -0.5, -0.5, 0.5, 0.5, 1.0]
        @test signed_ivals == [1, 2, 2, 4, 4, 5]
        @test signed_vals[signed_ivals] == signed_nft
    end

    @testset "explicit evolution" begin
        ccoeffs = ones(ComplexF64, length(dom.K))
        tvals = [0.1]
        Pe = 10.0

        basis_coeff = compute_basis(:cos, Pe, dom, 4;
            precision_policy = :mixed,
            show_progress = false,
            qc0 = 0.0,
            qc = 1.0e3,
            compute_odd = false)
        basis_odd_coeff = compute_basis(:cos, Pe, dom, 4;
            precision_policy = :mixed,
            show_progress = false,
            qc0 = 0.0,
            qc = 1.0e3,
            compute_odd = true)

        field_coeff = evolve(dom, basis_coeff, fy_even, ccoeffs,
            tvals; show_progress = false)
        field_odd_coeff = evolve(dom, basis_odd_coeff, fy_odd,
            ccoeffs, tvals;
            show_progress = false)

        @test any(k -> eltype(basis_coeff.Ak[k]) === Complex{BigFloat},
            eachindex(dom.K))
        @test any(k -> eltype(basis_odd_coeff.Bk[k]) === Complex{BigFloat},
            eachindex(dom.K))
        @test_throws ArgumentError evolve(dom, basis_coeff, fy_odd,
            ccoeffs, tvals;
            show_progress = false)

        @test size(field_coeff) == size(field_coeff)
    end

    @testset "domain y grid: physical coordinate (TASK-004)" begin
        # dom.y is the physical cross-stream coordinate: Ny cell-centred points on
        # (0, 2π). The internals use ỹ = dom.y / 2, which is bit for bit the
        # grid used before dom.y moved to the physical coordinate.
        for Ny in (16, 125, 128)
            dom = domain(10, 1, 8, Ny)
            Δy = 2π / Ny
            @test length(dom.y) == Ny
            @test dom.y[1] == Δy / 2
            @test isapprox(dom.y[end], 2π - Δy / 2; atol = 1e-13)
            @test 0 < minimum(dom.y) && maximum(dom.y) < 2π
            @test maximum(abs, diff(dom.y) .- Δy) ≤ 1e-13
            @test StirMix._ytilde(dom) == ((1:Ny) .- 0.5) .* (π / Ny)   # exact
        end
    end

    @testset "flow decomposition comparison: predetermined vs prescribed" begin
        Nx = 8
        Ny = 100
        dom = domain(pi, 1, Nx, Ny)
        U, β0_1, β_1, _ = StirMix.predefined_flow(:poiseuille, dom)
        β0_2, β_2, _ = StirMix.normal_mode_decomposition(U, dom.y; Lx = 2π)  # physical y, period 2π

        @test isapprox(real(β0_1), real(β0_2); atol = 1e-2, rtol = 1e-2)
        @test isapprox(real(β_1), real(β_2); atol = 1e-2, rtol = 1e-2)
    end

    @testset "2D normal mode decomposition along a dimension" begin
        Nx = 100
        Ny = 150
        L = 10
        M = 1
        dom = domain(L, M, Nx, Ny)
        mx(v) = maximum(abs, v)
        # Trig polynomials with known, nonzero coefficients in every family, so the
        # decomposition is checked against exact values: a phase/offset error (e.g. a
        # wrong Lx on the cell-centred grid) cannot cancel out.
        # g, in the physical y (period 2π): a0 = 0.6, a1 = 1, b2 = 0.5
        g = @. 0.3 + cos(dom.y) + 0.5 * sin(2dom.y)
        # f, x period 2πL (L = 10 is the aspect ratio): cos(10x/L) is mode 10
        # (a10 = 1), sin(15x/L) is mode 15 (b15 = -1)
        f = @. cos(10 * dom.x / L) - sin(15 * dom.x / L)
        Z = (f * g')'

        # 1-D decompositions against the exact coefficients
        γ0, γe, γo = StirMix.normal_mode_decomposition(g, dom.y; Lx = 2π)
        c0, ce, co = StirMix.normal_mode_decomposition(f, dom.x; Lx = 2π * L)
        γe_exact = zeros(length(γe))
        γe_exact[1] = 1.0
        γo_exact = zeros(length(γo))
        γo_exact[2] = 0.5
        ce_exact = zeros(length(ce))
        ce_exact[10] = 1.0
        co_exact = zeros(length(co))
        co_exact[15] = -1.0
        @test isapprox(γ0, 0.6; atol = 1e-12)
        @test isapprox(γe, γe_exact; atol = 1e-12, norm = mx)
        @test isapprox(γo, γo_exact; atol = 1e-12, norm = mx)
        @test isapprox(c0, 0.0; atol = 1e-12)
        @test isapprox(ce, ce_exact; atol = 1e-12, norm = mx)
        @test isapprox(co, co_exact; atol = 1e-12, norm = mx)

        # decomposition along x of the 2-D array, row by row, equals g(y) times the 1-D one
        c0_2D, ce_2D, co_2D = StirMix.normal_mode_decomposition(
            Z, dom.x; Lx = 2π * L, dim = 2)
        @test isapprox(c0_2D, c0 .* g; atol = 1e-12, norm = mx)
        @test isapprox(ce_2D, g * transpose(ce); atol = 1e-12, norm = mx)
        @test isapprox(co_2D, g * transpose(co); atol = 1e-12, norm = mx)

        # separability: x then y on the 2-D array equals the product of the 1-D ones
        Ces = hcat(c0_2D, StirMix.complex_x_coeffs(ce_2D, co_2D))
        C = vcat(c0, StirMix.complex_x_coeffs(ce, co))
        χ0, χe, χo = StirMix.normal_mode_decomposition(Ces, dom.y; Lx = 2π, dim = 1)

        @test eltype(χ0) <: Complex
        @test isapprox(χ0, γ0 .* C; atol = 1e-12, norm = mx)
        @test isapprox(χe, γe * transpose(C); atol = 1e-12, norm = mx)
        @test isapprox(χo, γo * transpose(C); atol = 1e-12, norm = mx)
    end

    @testset "even_extension and y_modes helper" begin
        Ny = 64
        dom = domain(10, 1, 16, Ny)
        ỹ = StirMix._ytilde(dom)  # these helpers work in the Hill variable ỹ = y / 2
        Δy = π / Ny
        mx(v) = maximum(abs, v)

        # even_extension: mirror layout and doubled grid
        f = @. exp(-((ỹ - 2.4)^2) / 0.2)  # off-center fn
        f_ext, y_ext = StirMix.even_extension(f, ỹ)
        @test length(f_ext) == 2Ny && length(y_ext) == 2Ny
        @test all(j -> f_ext[Ny + j] == f[Ny + 1 - j], 1:Ny) # mirror symmetry
        @test isapprox(y_ext[1], Δy / 2; atol = 1e-14)
        @test isapprox(y_ext[end], 2π - Δy / 2; atol = 1e-12)
        @test isapprox(diff(y_ext), fill(Δy, 2Ny - 1); atol = 1e-12, norm = mx)

        # check that extension errs when the input does not match the grid size
        F = hcat(f, 2f)
        F_ext, _ = StirMix.even_extension(F, ỹ)
        @test F_ext[:, 1] == f_ext && F_ext[:, 2] == 2f_ext
        @test_throws DimensionMismatch StirMix.even_extension(f[1:(end - 1)], ỹ)

        # extend = true: on the cell-centred grid the extension is exactly even, so any
        # profile has no odd (sine) modes
        γ, γ_o = StirMix.y_modes(f, dom; extend = true)
        @test length(γ) == Ny && length(γ_o) == Ny
        @test isapprox(γ_o, zero(γ_o); atol = 1e-14, norm = mx)

        # extend = true, exact coefficients: cos(y) and cos(3y) are not π-periodic,
        # so they are only representable through the extension
        h = @. 0.3 + cos(ỹ) + 0.2 * cos(3ỹ)
        γh, γh_o = StirMix.y_modes(h, dom; extend = true)
        # construct the exact coefficients by hand, zeros 
        # every where else.
        γh_exact = zeros(Ny)
        γh_exact[[1, 2, 4]] = [0.6, 1.0, 0.2]

        @test isapprox(γh, γh_exact; atol = 1e-12, norm = mx)
        @test isapprox(γh_o, zero(γh_o); atol = 1e-12, norm = mx)

        # extend = false: π-periodic profile in the variable 2y
        g = @. 0.3 + cos(2ỹ) + 0.5 * sin(4ỹ)
        γg, γg_o = StirMix.y_modes(g, dom; extend = false)
        γg_exact = zeros(Ny ÷ 2)
        γg_exact[[1, 2]] = [0.6, 1.0]
        γg_o_exact = zeros(Ny ÷ 2)
        γg_o_exact[2] = 0.5
        @test isapprox(γg, γg_exact; atol = 1e-12, norm = mx)
        @test isapprox(γg_o, γg_o_exact; atol = 1e-12, norm = mx)

        # matrix input is decomposed column by column, in both branches
        for extend in (true, false)
            Γ, Γ_o = StirMix.y_modes(ComplexF64.(hcat(h, g)), dom; extend = extend)
            γ1, γ1_o = StirMix.y_modes(h, dom; extend = extend)
            γ2, γ2_o = StirMix.y_modes(g, dom; extend = extend)
            @test isapprox(Γ, hcat(γ1, γ2); atol = 1e-12, norm = mx)
            @test isapprox(Γ_o, hcat(γ1_o, γ2_o); atol = 1e-12, norm = mx)
        end
    end

    @testset "y_modes: even extension of a Gaussian against analytic coefficients" begin
        # A narrow Gaussian G(y; yc) = exp(-Ld² (2y - 2yc)²) (σ_y ≈ 0.09) and its mirror
        # image about the wall y = π, at 2π - yc, both fit in the extended period
        # [0, 2π) with negligible tails at the walls (≲ e^-64). Integrating over ℝ, the
        # cosine coefficients of the even extension (convention a0 = 2·mean) are
        #     a_n = (1 / (Ld √π)) exp(-(n / (4Ld))²) cos(n yc),   b_n = 0.
        Ny = 128
        dom = domain(10, 1, 16, Ny)
        ỹ = StirMix._ytilde(dom)  # helpers work in the Hill variable ỹ = y / 2
        Ld = 4
        mx(v) = maximum(abs, v) # norm helper.
        # these are the exact analytic coefficients of the even extension of the Gaussian
        gauss(y, yc) = exp(-(Ld^2) * (2y - 2yc)^2)
        a_exact(n, yc) = (1 / (Ld * sqrt(pi))) * exp(-(n / (4Ld))^2) * cos(n * yc)

        for yc in (pi / 2, 1.0)   # specify centering via yc
            f = gauss.(ỹ, yc)
            # the extension is the double Gaussian, peaks at yc and 2π - yc
            f_ext, y_ext = StirMix.even_extension(f, ỹ)
            @test isapprox(f_ext, gauss.(y_ext, yc) .+ gauss.(y_ext, 2pi - yc);
                atol = 1e-13, norm = mx)
            # its Fourier coefficients from y_modes against the analytic ones
            γ, γ_o = StirMix.y_modes(f, dom; extend = true)
            @test isapprox(γ, [a_exact(n, yc) for n in 0:(Ny - 1)]; atol = 1e-13, norm = mx)
            @test isapprox(γ_o, zero(γ_o); atol = 1e-13, norm = mx)
        end

        # Create ics centred at physical y = 2ỹ = y0 = π: the coefficients of cos(2mỹ) are
        # Ck[m] = (1 / (Ld √π)) e^{-i m y0} e^{-(m / (2Ld))²} = (-1)^m (…), real. On the
        # doubled domain cos(2mỹ) is mode n = 2m, so the extended coefficients are Ck
        # interleaved with zeros, and the non-extended ones are Ck itself.
        y0 = π
        fy = exp.(-(Ld^2) .* (dom.y .- y0) .^ 2)  # physical y = 2ỹ, centred at y = y0
        Ck = [(1 / (Ld * sqrt(pi))) * exp(-im * m * y0) * exp(-(m / (2Ld))^2)
              for m in 0:(Ny ÷ 2 - 1)]
        @test isapprox(imag.(Ck), zero(real.(Ck)); atol = 1e-14, norm = mx)
        γ, _ = StirMix.y_modes(fy, dom; extend = true)
        @test isapprox(γ[1:2:end], real.(Ck); atol = 1e-13, norm = mx)
        @test isapprox(γ[2:2:end], zero(γ[2:2:end]); atol = 1e-13, norm = mx)
        γn, _ = StirMix.y_modes(fy, dom; extend = false)
        @test isapprox(γn, real.(Ck); atol = 1e-13, norm = mx)
    end

    @testset "odd flow decomposition Even periodic extension" begin
        Nx = 8
        Ny = 200
        dom = domain(pi, 1, Nx, Ny)
        # define purely odd flow field
        U_linear = dom.y / (2π)  # = ỹ/π

        U, α0, α, _ = StirMix.flow_decomposition(U_linear, dom)

        @test round(α0 / 2, digits = 1) === 0.5
        @test maximum(round.(abs.(α[2:2:end]), digits = 10)) === 0.0
        @test minimum(round.(abs.(α[2:2:end]), digits = 10)) === 0.0
    end

    @testset "sampled non-even flow: extension is the mirror" begin
        # BUG-006: the extension must mirror the fluctuation about the wall ỹ = π,
        # not flip its sign, or its even-about-centre part (here 0.3cos(2y)) is lost
        dom = domain(1, 1, 8, 128)
        ỹ = StirMix._ytilde(dom)
        s = vcat(ỹ, π .+ ỹ)
        ramp = dom.y ./ 2π
        U = ramp .+ 0.3cos.(2dom.y)
        Uext, _, β, ext = StirMix.flow_decomposition(U, dom)
        @test ext
        m = sum(U) / length(U)
        @test isapprox(Uext, m .+ vcat(U .- m, reverse(U .- m)); atol = 1e-14)
        # cos(2y) = cos(4ỹ): index 4 in the extension frame, on top of the ramp's
        # triangle-wave coefficient there
        _, _, βr, _ = StirMix.flow_decomposition(ramp, dom)
        @test isapprox(β[4], βr[4] + 0.3; atol = 1e-12)
        # no sine content in the extended flow
        _, _, βs = StirMix.normal_mode_decomposition(Uext, s; Lx = 2π)
        @test maximum(abs, βs) ≤ 1e-12
    end

    @testset "tail normal modes" begin
        Nx = 20
        Ny = 200
        M = 1
        L = 1
        dom = domain(L, M, Nx, Ny)

        # ==================================
        # Initial condition in cross-stream direction
        # ==================================
        σ2_y0 = 1 / 40
        g = @. exp(-(((dom.y - pi / 2) / (2sqrt(2 * σ2_y0))) .^ 2))
        χ_0, χ_e, γ_o = StirMix.normal_mode_decomposition(g, dom.y; Lx = 2π)
        γ_e = vcat(χ_0, χ_e)

        NMax = 10 # Tail data begins with the following normal mode
        Nnm = length(γ_e) - NMax # how many tail cosine modes there will be
        NNmo = length(γ_o) - NMax

        m_etail, Atail, γ_etail, _ = StirMix.cosine_tail_data(
            StirMix._ytilde(dom), γ_e, NMax)
        m_otail, Btail, γ_otail, _ = StirMix.sine_tail_data(StirMix._ytilde(dom), γ_o, NMax)

        @test size(Atail) == (length(dom.y), Nnm)
        @test γ_etail[1] === γ_e[NMax + 1]
        @test γ_otail[1] === γ_o[NMax + 1]

        @test isapprox(Atail[:, 1], cos.(NMax * dom.y); atol = 1e-4, rtol = 1e-4)
        @test isapprox(Btail[:, 1], sin.((NMax + 1) * dom.y); atol = 1e-4, rtol = 1e-4)

        @test isapprox(Atail[:, 1], cos.(m_etail[1] * dom.y); atol = 1e-4, rtol = 1e-4)
        @test isapprox(Btail[:, 1], sin.(m_otail[1] * dom.y); atol = 1e-4, rtol = 1e-4)

        @test isapprox(Atail[:, 2], cos.(m_etail[2] * dom.y); atol = 1e-4, rtol = 1e-4)
        @test isapprox(Btail[:, 2], sin.(m_otail[2] * dom.y); atol = 1e-4, rtol = 1e-4)

        @test isapprox(Atail[:, 5], cos.(m_etail[5] * dom.y); atol = 1e-4, rtol = 1e-4)
        @test isapprox(Btail[:, 5], sin.(m_otail[5] * dom.y); atol = 1e-4, rtol = 1e-4)
    end

    @testset "test initial condition mapping in y" begin
        Pe = 10
        Nx = 10
        Ny = 200
        M = 1
        L = 1
        dom = domain(L, M, Nx, Ny)
        tvals = range(0, 0.01, 2)
        newβ0 = 0
        # ==================================
        # Initial condition in cross-stream direction
        # ==================================
        σ2_y0 = 1 / 40
        g = @. exp(-(((dom.y - pi / 2) / (2sqrt(2 * σ2_y0))) .^ 2))

        σ2_0 = 100
        f = @. 1 * exp(-(((dom.x + 0) / (sqrt(2 * σ2_0))) .^ 2))
        c0, ce, co = StirMix.normal_mode_decomposition(f, dom.x; Lx = 2 * L * π)
        Ccoeffs = vcat(c0 / 2, StirMix.complex_x_coeffs(ce, co))

        basis = compute_basis(
            :poiseuille, Pe, dom, 100; show_progress = false, compute_odd = true)

        # check initial condition in y direction
        T_serial = evolve(dom, basis, g, Ccoeffs, tvals;
            show_progress = false, parallel = false)
        T_parallel = evolve(dom, basis, g, Ccoeffs, tvals;
            show_progress = false)
        T_zero_ave_flow = evolve(dom, basis, g, Ccoeffs, tvals;
            β0 = newβ0, # <---- can manually specify cross-stream flow average
            show_progress = false)

        # check initial condition in y direction
        @test isapprox(T_serial[1, :, :], T_parallel[1, :, :]; atol = 1e-7)
        @test isapprox(T_serial[1, :, :], T_zero_ave_flow[1, :, :]; atol = 1e-7)
        @test isapprox(T_serial[1, :, 5], g; atol = 1e-2, rtol = 1e-4)
    end
    @testset "test initial condition mapping in x" begin
        Pe = 10
        Nx = 100
        Ny = 20
        M = 1
        L = 1
        dom = domain(L, M, Nx, Ny)
        tvals = range(0, 0.01, 2)

        newβ0 = 0
        # ==================================
        # Initial condition in cross-stream direction
        # ==================================
        σ2_y0 = 1000
        g = @. exp(-(((dom.y - pi / 2) / (2sqrt(2 * σ2_y0))) .^ 2))

        # x period is 2πL; the width scales with it, so the Gaussian keeps
        # the same shape relative to the domain and the same resolution as before
        σ2_0 = (2π)^2 / 100
        f = @. 1 * exp(-(((dom.x + 0) / (sqrt(2 * σ2_0))) .^ 2))
        c0, ce, co = StirMix.normal_mode_decomposition(f, dom.x; Lx = 2π * L)
        Ccoeffs = vcat(c0 / 2, StirMix.complex_x_coeffs(ce, co))

        basis = compute_basis(:poiseuille, Pe, dom, 100; show_progress = false,
            compute_odd = true)
        T_serial = evolve(dom, basis, g, Ccoeffs, tvals;
            show_progress = false, parallel = false)
        T_parallel = evolve(dom, basis, g, Ccoeffs, tvals;
            show_progress = false)
        T_zero_ave_flow = evolve(dom, basis, g, Ccoeffs, tvals;
            β0 = newβ0, # <---- can manually specify cross-stream flow average
            show_progress = false)

        # check initial condition in y direction
        @test isapprox(T_serial[1, :, :], T_parallel[1, :, :]; atol = 1e-7)
        @test isapprox(T_serial[1, :, :], T_zero_ave_flow[1, :, :]; atol = 1e-7)

        @test isapprox(T_serial[1, 5, :], f; atol = 1e-2, rtol = 1e-4)
    end

    @testset "time amplitude discretization" begin
        t = range(0, 2π, length = 100)
        ft = 0.5 .+ 0.5 * cos.(2 .* t)
        ft2 = cos.(2 .* t)

        @testset "ft = $fname" for (fname, f) in [
            ("nonnegative", ft), ("with negatives", ft2)]
            nft, vals, ivals = StirMix.time_resample(f; nt = 1)

            @assert all(i -> nft[i] == vals[ivals[i]], eachindex(ivals))
            ind = StirMix.indt_intervals(ivals)
            diff = zeros(length(ind))
            # test that values are indeed equal in the intervals
            @assert all(i -> abs(nft[ind[i][1]] - nft[ind[i][2]]) === diff[i],
                range(1, length(ind)))
        end
    end

    @testset "2D IVP" begin
        Pe = 1
        Nx = 1000
        Ny = 150
        M = 1
        L = 100
        dom = domain(L, M, Nx, Ny)
        tvals = [0.0, 0.1]
        basis = compute_basis(
            :cos, Pe, dom, 100; compute_odd = true, show_progress = false)
        @testset "Case 1: separable gaussian stripe IVP" begin
            # Initial condition in cross-stream direction
            σ2_y0 = 1000
            g = @. exp(-(((dom.y - pi) / (2sqrt(2 * σ2_y0))) .^ 2))
            σ2_x = 10
            X0 = 0
            f = @. exp(-((dom.x - X0) / sqrt(2 * σ2_x)) .^ 2)
            # get 2D initial condition from separable components
            Z = g * transpose(f)

            T = evolve(dom, basis, Z, tvals; β0 = 0)
            @test size(T) == (length(tvals), length(dom.y), length(dom.x))
            @test isapprox(T[1, :, :], Z; atol = 1e-3, rtol = 1e-3)
        end
        @testset "Case 2: non-separable IVP" begin
            σ2_y0 = 1 / 5
            g = @. exp(-(((dom.y - pi) / (2sqrt(2 * σ2_y0))) .^ 2))
            σ2_x = 50
            X0 = 0
            f = @. exp(-((dom.x - X0) / sqrt(2 * σ2_x)) .^ 2)
            # get 2D initial condition from separable components
            Z = g * transpose(f)
            # modes 2 and 4 of the x period 2πL
            f1 = @. cos(2 * dom.x / L) - sin(4 * dom.x / L)
            f2 = @. sin(2 * dom.x / L) + cos(4 * dom.x / L)
            g1 = @. cos(pi * dom.y)
            g2 = @. sin(pi * dom.y)
            Z1 = g1 * f1'
            Z2 = g2 * f2'
            Zn = Z .* (Z1 + Z2)
            T = evolve(dom, basis, Zn, tvals; β0 = 0)
            @test size(T) == (length(tvals), length(dom.y), length(dom.x))
            @test isapprox(T[1, :, :], Zn; atol = 1e-4, rtol = 1e-1)
        end
    end

    @testset "2D IVP with time dependence" begin
        Pe = 100
        Nx = 1000
        Ny = 150
        M = 1
        L = 100 # how much bigger is the x-domain than cross-stream
        dom = domain(L, M, Nx, Ny)
        σ2_y0 = 1 / 50
        g = @. exp(-(((dom.y - pi) / (2sqrt(2 * σ2_y0))) .^ 2))
        σ2_x = 10
        X0 = -20
        f = @. exp(-((dom.x - X0) / sqrt(2 * σ2_x)) .^ 2)
        Z = g * transpose(f)

        tvals = range(0, 0.25, length = 41)
        ft = sin.(10π .* tvals)

        bases = identical_bases_iter(:cos, dom, Pe, ft, 100; nt = 1)
        # :linear needs the even extension, where q is 4× that of an even flow
        # (BUG-005): Pe = 25 keeps |q| ≤ 1000, as Pe = 100 does for :cos
        bases_lin = identical_bases_iter(:linear, dom, 25, ft, 100; nt = 1)

        T_iter = evolve(dom, bases, Z, tvals; show_progress = false)
        T_cont = evolve(dom, bases.basis[1], Z, tvals; show_progress = false)
        diff = abs.(T_iter[end, :, :] - T_cont[end, :, :])

        @test isapprox(diff, zero(diff); atol = 1e-4, norm = x -> maximum(abs, x))

        T_iter = evolve(dom, bases_lin, Z, tvals; show_progress = false)
        T_cont = evolve(dom, bases_lin.basis[end], Z, tvals; show_progress = false)
        diff = abs.(T_iter[end, :, :] - T_cont[end, :, :])
        @test isapprox(diff, zero(diff); atol = 1e-4, norm = x -> maximum(abs, x))
    end

    @testset "2D IVP with time dependence but soln is y-averaged" begin
        dom = fixture(:avg_dom)
        g_c = fixture(:avg_g)
        tvals = fixture(:avg_tvals)

        # identical (same-Pe) bases mimick the time-varying case
        bases = fixture(:avg_cos_bases)

        # single mode in x
        ik = 2
        Cmodes = zero(dom.K)
        Cmodes[ik] = 1

        T_c = evolve(
            dom, bases.basis[1], g_c, Cmodes, tvals; xs_average = true, show_progress = false)
        T_iter = evolve(
            dom, bases, g_c, Cmodes, tvals; xs_average = true, show_progress = false)

        ik = 4
        Cmodes = zero(dom.K)
        Cmodes[ik] = 1
        T_c = evolve(
            dom, bases.basis[1], g_c, Cmodes, tvals; xs_average = true, show_progress = false)
        T_iter = evolve(
            dom, bases, g_c, Cmodes, tvals; xs_average = true, show_progress = false)

        diff = T_c .- T_iter
        @test isapprox(diff, zero(diff); atol = 1e-10, norm = x -> maximum(abs, x))
    end

    @testset "y-averaged yields exact result when using BasesIter" begin
        dom = fixture(:avg_dom)
        g_c = fixture(:avg_g)
        tvals = fixture(:avg_tvals)

        bases = fixture(:avg_cos_bases)
        @test length(bases.indT) > 1

        Cmodes = zeros(ComplexF64, length(dom.K))
        Cmodes[2] = 0.5 + 0.5im
        Cmodes[4] = 0.3

        T_c = evolve(
            dom, bases.basis[1], g_c, Cmodes, tvals; xs_average = true, show_progress = false)
        T_iter = evolve(
            dom, bases, g_c, Cmodes, tvals; xs_average = true, show_progress = false)

        @test maximum(abs.(T_iter .- T_c)) ≤ 1e-12
    end

    @testset "y-averaged time-varying shear flows with an even-extension flow" begin
        Pe = 100
        dom = fixture(:avg_dom)
        g_c = fixture(:avg_g)
        tvals = fixture(:avg_tvals)

        bases = identical_bases_iter(:linear, dom, Pe, fixture(:avg_ft), 100; nt = 0)
        @test length(bases.indT) > 1

        Cmodes = zeros(ComplexF64, length(dom.K))
        Cmodes[2] = 0.5 + 0.5im
        Cmodes[4] = 0.3

        T_c = evolve(
            dom, bases.basis[1], g_c, Cmodes, tvals; xs_average = true, show_progress = false)
        T_iter = evolve(
            dom, bases, g_c, Cmodes, tvals; xs_average = true, show_progress = false)

        @test size(T_iter) == size(T_c)
        @test maximum(abs.(T_iter .- T_c)) ≤ 1e-12
    end

    @testset "y-averaged soln matches the y-mean of the 2-D solve" begin
        dom = fixture(:long_dom)
        tvals = fixture(:avg_tvals)
        Cmodes = zeros(ComplexF64, length(dom.K))
        Cmodes[2] = 0.5 + 0.5im
        Cmodes[4] = 0.3
        fx = StirMix.reconstruct_from_complex_coeffs(dom.x, 2π * dom.K, Cmodes)
        for basis in (
            compute_basis(:linear, 100, dom, 60; show_progress = false,
                compute_odd = true),
            fixture(:long_cos))
            for y0 in (π / 2, 2.4)   # define centering via y0
                g = @. exp(-((dom.y - 2y0)^2) / 0.8)  # y0 is the centre in ỹ
                T_avg = evolve(dom, basis, g, Cmodes, tvals; xs_average = true,
                    show_progress = false)
                T_2d = evolve(dom, basis, g * transpose(fx), tvals;
                    show_progress = false)
                y_mean = dropdims(sum(T_2d; dims = 2); dims = 2) ./ length(dom.y)
                @test maximum(abs.(T_avg .- y_mean)) ≤ 1e-12
            end
        end
    end

    @testset "averaged solve leaves the basis unchanged (BUG-007)" begin
        # For Pe < 0 the averaged solve uses conj(basis.an); it must not write that
        # back into the basis, which holds the Pe > 0 spectrum for both signs.
        # fresh bases (mk), not a fixture: the test checks that a basis is left unchanged
        dom = fixture(:dom)
        mk() = compute_basis(:cos, 1.0, dom, 10; show_progress = false,
            compute_odd = true)
        C = zeros(ComplexF64, length(dom.K))
        C[2] = 0.5 + 0.5im
        fx = StirMix.reconstruct_from_complex_coeffs(dom.x, 2π * dom.K, C)
        g = @. exp(-((dom.y - 2.4)^2) / 0.8)
        tv = [0.1, 0.5]
        kw = (; show_progress = false, parallel = false)
        y_mean(T) = dropdims(sum(T; dims = 2); dims = 2) ./ length(dom.y)

        ref = y_mean(evolve(dom, mk(), g * transpose(fx), tv; Pe = -1.0, kw...))
        b = mk()
        an0 = deepcopy(b.an)
        A1 = evolve(dom, b, g, C, tv; xs_average = true, Pe = -1.0, kw...)
        @test b.an == an0
        A2 = evolve(dom, b, g, C, tv; xs_average = true, Pe = -1.0, kw...)
        @test maximum(abs.(A1 .- ref)) ≤ 1e-12
        @test maximum(abs.(A2 .- ref)) ≤ 1e-12
    end

    @testset "BasesIter splits intervals on a sign reversal (BUG-008)" begin
        # a ±1 square wave flips sign at constant magnitude; each run must be
        # evolved with its own sign, as hand-chained solves at Pe = ±1 do
        dom = fixture(:dom)
        tvals = range(0.05, 1.0, length = 20)
        ft = [isodd(cld(i, 5)) ? 1.0 : -1.0 for i in eachindex(tvals)]
        bases, _ = capture_stderr(() -> compute_basis(
            :cos, 1.0, dom, ft, 10; nt = 1))
        @test bases.indT == [(1, 5), (6, 10), (11, 15), (16, 20)]

        Lx = dom.x[end] - dom.x[1] + dom.x[2] - dom.x[1]
        T0 = exp.(-((dom.y .- π) .^ 2) ./ 0.8) * transpose(cos.(2π .* dom.x ./ Lx))
        b = fixture(:cos)
        ref = zeros(length(tvals), size(T0)...)

        # Manually construct the piece-wise evolution for comparison
        Tj, t0 = T0, 0.0
        for (i1, i2) in [(1, 5), (6, 10), (11, 15), (16, 20)]
            Tn = evolve(dom, b, Tj, collect(tvals[i1:i2]) .- t0;
                Pe = ft[i1], show_progress = false)
            ref[i1:i2, :, :] .= Tn
            Tj, t0 = Tn[end, :, :], tvals[i2]
        end
        T = evolve(dom, bases, T0, tvals; show_progress = false)
        @test maximum(abs.(T .- ref)) ≤ 1e-12
    end

    @testset "domain: L is the aspect ratio, x period 2πL" begin
        decay_rate(T, t) = -log(maximum(abs, T[2, :, :]) / maximum(abs, T[1, :, :])) / t
        t = 0.1
        for L in (1, 4)
            dom = domain(L, 1, 32, 32)
            Δx = dom.x[2] - dom.x[1]
            @test isapprox(dom.x[end] - dom.x[1] + Δx, 2π * L; rtol = 1e-14)
            @test isapprox(2π .* dom.K, (0:16) ./ L; rtol = 1e-14)
            # pure diffusion (Pe = 0): one cycle across x decays at 1/L², one cycle
            # across y at 1. On the square (L = 1) the two are equal.
            basis = compute_basis(:cos, 0.0, dom, 20; show_progress = false)
            Tx = evolve(dom, basis, [cos(x / L) for y in dom.y, x in dom.x],
                [0.0, t]; show_progress = false)
            Ty = evolve(dom, basis, [cos(y) for y in dom.y, x in dom.x],
                [0.0, t]; show_progress = false)
            @test isapprox(decay_rate(Tx, t), 1 / L^2; rtol = 1e-10)
            @test isapprox(decay_rate(Ty, t), 1.0; rtol = 1e-10)
        end

        # The even-extension 2-D paths rebuild a domain internally; it must keep the
        # aspect ratio (dom.L, not the grid period). The averaged path uses dom
        # directly, so the 2-D y-mean must match it.
        dom = fixture(:ext_dom)
        basis = fixture(:ext_linear)
        @test basis.even_extension
        tvals = range(0, 0.2, length = 5)
        C = zeros(ComplexF64, length(dom.K))
        C[2] = 1
        g = fixture(:ext_g)
        T_avg = evolve(dom, basis, g, C, tvals; xs_average = true, show_progress = false)
        fx = StirMix.reconstruct_from_complex_coeffs(dom.x, 2π * dom.K, C)
        ymean(T) = dropdims(sum(T; dims = 2); dims = 2) ./ length(dom.y)
        T_T0 = evolve(dom, basis, g * transpose(fx), tvals; show_progress = false)
        T_fy = evolve(dom, basis, g, C, tvals; show_progress = false)
        @test maximum(abs.(T_avg .- ymean(T_T0))) ≤ 1e-12
        @test maximum(abs.(T_avg .- ymean(T_fy))) ≤ 1e-12

        # a saved basis without the x-period convention marker (written before the
        # fix) is rejected on read
        mktempdir() do tmp
            path = joinpath(tmp, "old-convention.jld2")
            d = domain(1, 1, 8, 16)
            compute_basis(:cos, 1.0, d, 10; show_progress = false,
                filename = path, spectral_io = :write)
            @test compute_basis(:cos, 1.0, d, 10; filename = path,
                spectral_io = :read) isa StirMix.SpectralBasis
            jldopen(path, "a+") do f
                delete!(f, "meta/x_period_convention")
            end
            @test_throws ArgumentError compute_basis(:cos, 1.0, d, 10;
                filename = path, spectral_io = :read)
        end
    end

    @testset "odd and even flows keep their own arithmetic mean" begin
        # BUG-005: :linear and :triangular both have mean ½ (β0 = 1); the basis no
        # longer doubles β0 for the even extension
        Pe = 10
        dom = domain(1, 1, 10, 10)
        basis_tri = compute_basis(:triangular, Pe, dom, 10; show_progress = false)
        basis_lin = compute_basis(:linear, Pe, dom, 10; show_progress = false)
        @test basis_lin.even_extension && !basis_tri.even_extension
        @test basis_lin.β0 == basis_tri.β0 == 1.0
    end

    @testset "aspect ratio ≤ 1 with rotated-flow" begin
        # Solver frame of a rotated flow with integer aspect ratio L: domain(1/L, …),
        # x-wavenumbers n·L, and the remapped :cos flow U(L(y − π) + π), whose first
        # harmonic is at index L. 
        remapped_cos(L, y) = @. (1 - (-1)^(L - 1) * cos(L * y)) / 2
        for L in (1, 10)
            dom = domain(1 / L, 1, 16, max(64, 4L))
            x, y = dom.x, dom.y
            Up = remapped_cos(L, y)

            # (a) Pe = 0: analytic heat-equation solution
            T0 = [cos(yy) + cos(L * xx) * cos(2yy) + sin(2L * xx) for yy in y, xx in x]
            tv = [0.0, 0.1, 1.0] ./ L^2
            function exact(t)
                [exp(-t) * cos(yy) + exp(-t * (L^2 + 4)) * cos(L * xx) * cos(2yy) +
                 exp(-4L^2 * t) * sin(2L * xx) for yy in y, xx in x]
            end
            basis0 = compute_basis(Up, 0.0, dom, 60; show_progress = false,
                compute_odd = true)
            @test !basis0.even_extension
            T = evolve(dom, basis0, T0, tv; show_progress = false)
            for i in eachindex(tv)
                @test maximum(abs.(T[i, :, :] .- exact(tv[i]))) ≤ 1e-12
            end

            # (b) Pe' = Pe·L with Pe = 10: converged in the truncation cap Ns.
            G0 = [exp(-(yy - π)^2 / 0.5) * (1 + 0.5cos(L * xx)) for yy in y, xx in x]
            tb = [0.0, 0.01, 0.1, 1.0] ./ L^2
            T100 = evolve(dom,
                compute_basis(Up, 10.0 * L, dom, 100; show_progress = false),
                G0, tb; show_progress = false)
            T200 = evolve(dom,
                compute_basis(Up, 10.0 * L, dom, 200; show_progress = false),
                G0, tb; show_progress = false)
            @test maximum(abs.(T100 .- T200)) ≤ 1e-10
        end
    end

    @testset "rot_domain: physical and solver frames" begin
        Nx, Ny = 24, 16
        for L in (1, 2)
            rd = rot_domain(L, Nx, Ny)
            @test rd isa StirMix.RotatedDomain
            @test rd.L == L
            # physical frame is the ordinary domain of aspect ratio L
            @test rd.phys.x == domain(L, 1, Nx, Ny).x
            @test rd.phys.y == domain(L, 1, Nx, Ny).y
            # solver frame: aspect ratio 1/L, point counts swapped
            @test rd.solver.L ≈ 1 / L
            @test length(rd.solver.x) == Ny && length(rd.solver.y) == Nx
            # the cell-centred grids map onto each other: x = L(y′ − π), y = L·x′ + π
            @test isapprox(rd.solver.y .* L .- π * L, rd.phys.x; atol = 1e-12 * L)
            @test isapprox(rd.solver.x .* L .+ π, rd.phys.y; atol = 1e-12)
        end
        @test rot_domain(2.0, Nx, Ny).L == 2
        @test_throws ArgumentError rot_domain(2.5, Nx, Ny)
        @test_throws ArgumentError rot_domain(0, Nx, Ny)
        @test_throws ArgumentError rot_domain(-1, Nx, Ny)
    end

    @testset "compute_basis on a RotatedDomain" begin
        Nx, Ny, Ns, Pe = 32, 16, 40, 10.0
        close_eigs(a, b) = all(k -> isapprox(a.an[k], b.an[k]; rtol = 1e-10, atol = 1e-10),
            eachindex(a.an))

        # flows that need the even extension are rejected
        rd2 = rot_domain(2, Nx, Ny)
        @test_throws ArgumentError compute_basis(
            :linear, Pe, rd2, Ns; show_progress = false)

        linear = rd2.phys.y ./ 2π
        @test_throws ArgumentError compute_basis(
            linear, Pe, rd2, Ns; show_progress = false)

        # the unrotated flow is sampled on phys.y
        @test_throws DimensionMismatch compute_basis(ones(Nx), Pe, rd2, Ns;
            show_progress = false)

        # grid too coarse for L periods of the flow
        @test_throws ArgumentError compute_basis(:cos, Pe, rot_domain(20, Nx, Ny), Ns;
            show_progress = false)

        # L = 1: the rotation is the identity
        rd1 = rot_domain(1, Nx, Ny)
        b_rot = compute_basis(:cos, Pe, rd1, Ns; show_progress = false)
        b_nonrot = compute_basis(:cos, Pe, rd1.solver, Ns; show_progress = false)
        @test b_rot.Pe == Pe
        @test b_rot.β0 ≈ b_nonrot.β0
        @test ComplexF64.(b_rot.qs) ≈ ComplexF64.(b_nonrot.qs)   # qs has a Union eltype
        @test close_eigs(b_rot, b_nonrot)

        # L = 2: U′(y′) = U(2(y′ − π) + π), and β′[2] = (−1)^(1·1)·β[1] = 0.5
        U′, β0′, β′ = StirMix._rotated_flow(:cos, rd2)
        @test isapprox(U′, @.((1 - cos(2 * (rd2.solver.y - π) + π))/2); atol = 1e-13)
        @test β0′ == 1.0
        @test β′[2] ≈ 0.5
        @test count(!iszero, β′) == 1

        # named and sampled :cos give the same rotated basis; Pe′ = Pe·L
        U = @.((1 - cos(rd2.phys.y))/2)
        b_named = compute_basis(:cos, Pe, rd2, Ns; show_progress = false)
        b_samp = compute_basis(U, Pe, rd2, Ns; show_progress = false)

        @test b_named.Pe == 2Pe && b_samp.Pe == 2Pe
        @test !b_named.even_extension
        @test isapprox(b_named.β[2], 0.5; atol = 1e-13)
        @test isapprox(b_named.β, b_samp.β; atol = 1e-13)
        @test close_eigs(b_named, b_samp)
    end

    @testset "evolve on a RotatedDomain" begin
        Pe, Ns, Δt = 10.0, 60, 0.1
        maxdiff(A, B) = maximum(abs.(A .- B))
        # pure diffusion of a 1-D profile f on a periodic grid x of period P
        function diffused(f, x, P, t)
            a0, a, b = StirMix.normal_mode_decomposition(f, x; Lx = P)
            k = 2π / P
            return a0 / 2 .+ sum(exp(-(m * k)^2 * t) .*
                       (a[m] .* cos.(m * k .* x) .+ b[m] .* sin.(m * k .* x))
            for m in eachindex(a))
        end

        # --- mirror test on the square box (L = 1) --------------------------------
        # The swap (x, y) -> (y − π, x + π) maps the box onto itself and the flow
        # U(y) x̂ onto the rotated U(x + π) ŷ; on the cell-centred grids it is an
        # array transpose.
        N = 32
        rd = rot_domain(1, N, N)
        dom = rd.phys

        # strip initial condition
        g = @. exp(-dom.x^2 / 0.5)                       # strip profile
        b_still = compute_basis(:cos, 0.0, dom, Ns; show_progress = false)
        b_flow = compute_basis(:cos, Pe, dom, Ns; show_progress = false)
        b_rot = compute_basis(:cos, Pe, rd, Ns; show_progress = false)

        # reference, unrotated solver only: g(x); Δt no flow, then Δt with U(y) x̂
        R0 = repeat(transpose(g), length(dom.y), 1)
        R1 = evolve(dom, b_still, R0, [Δt]; show_progress = false)[1, :, :]
        R2 = evolve(dom, b_flow, R1, [Δt]; show_progress = false)[1, :, :]

        # mirror: g(y − π); Δt with U(y) x̂ (inert on a field uniform in x), then Δt
        # with the rotated flow
        M0 = Matrix(transpose(R0))
        M1 = evolve(dom, b_flow, M0, [Δt]; show_progress = false)[1, :, :]
        M2 = evolve(rd, b_rot, M1, [Δt]; show_progress = false)[1, :, :]
        # stage 1 is pure diffusion in both
        @test maxdiff(R1[1, :], diffused(g, dom.x, 2π, Δt)) ≤ 1e-12
        @test maxdiff(M1, transpose(R1)) ≤ 1e-12
        # the rotated advection reproduces the unrotated one, transposed
        R2_still = evolve(dom, b_still, R0, [2Δt]; show_progress = false)[1, :, :]
        @test maxdiff(R2, R2_still) > 1e-2    # the flow did act
        @test maxdiff(M2, transpose(R2)) ≤ 1e-12

        # --- L = 2 ----------------------------------------------------------------
        L = 2
        rd = rot_domain(L, 32, 16)
        x, y = rd.phys.x, rd.phys.y
        b2 = compute_basis(:cos, Pe, rd, Ns; show_progress = false, compute_odd = true)
        tv = [0.0, 0.05, 0.2]

        # time scaling and grid map: a field varying only in x is not advected by
        # v(x) ŷ and diffuses on the period 2πL
        fx = @. cos(x / L) + 0.5cos(x)
        T = evolve(rd, b2, repeat(transpose(fx), length(y), 1), tv;
            show_progress = false)
        for (i, t) in enumerate(tv)
            @test maxdiff(T[i, 1, :], diffused(fx, x, 2π * L, t)) ≤ 1e-12
            @test maxdiff(T[i, :, :], repeat(T[i, 1:1, :], length(y), 1)) ≤ 1e-12
        end

        # implementation check: a hand-built unrotated run on domain(1/L, …) with the
        # remapped flow, Pe·L, t/L² and the transposed initial condition
        T0 = [exp(-(yy - 2.0)^2 / 0.3) * (1 + 0.5cos(xx / L)) for yy in y, xx in x]
        T_rot = evolve(rd, b2, T0, tv; show_progress = false)
        dom′ = domain(1 / L, 1, length(y), length(x))
        U′ = @. (1 - (-1)^(L - 1) * cos(L * dom′.y)) / 2
        b′ = compute_basis(U′, Pe * L, dom′, Ns; show_progress = false,
            compute_odd = true)
        T_hand = evolve(dom′, b′, Matrix(transpose(T0)), tv ./ L^2;
            show_progress = false)
        @test maxdiff(T_rot, permutedims(T_hand, (1, 3, 2))) ≤ 1e-12

        # profile/coefficient form equals the T0 form: fx(x)·f(y),
        # f(y) = 1 + 0.5cos(y) + 0.3sin(2y)
        fxp = @. exp(-x^2 / 2)
        C = zeros(ComplexF64, length(rd.solver.K))
        C[1], C[2], C[3] = 1.0, 0.5, -0.3im
        fy = @. 1 + 0.5cos(y) + 0.3sin(2y)
        T_coef = evolve(rd, b2, fxp, C, tv; show_progress = false)
        T_full = evolve(rd, b2, fy * transpose(fxp), tv; show_progress = false)
        @test maxdiff(T_coef, T_full) ≤ 1e-12

        # sign: Pe < 0 is the Pe > 0 solution reflected in y (y -> 2π − y), and the
        # flow carries the scalar along +y for Pe > 0
        b2_neg = compute_basis(:cos, -Pe, rd, Ns; show_progress = false,
            compute_odd = true)
        T_neg = evolve(rd, b2_neg, T0, tv; show_progress = false)
        T_refl = evolve(rd, b2, reverse(T0; dims = 1), tv; show_progress = false)
        @test maxdiff(T_neg, reverse(T_refl; dims = 2)) ≤ 1e-12
        blob = [exp(-((yy - π)^2 + xx^2) / 0.3) for yy in y, xx in x]
        ycentroid(F) = sum(F .* y) / sum(F)
        T_pos = evolve(rd, b2, blob, [0.0, 0.02]; show_progress = false)
        T_negb = evolve(rd, b2_neg, blob, [0.0, 0.02]; show_progress = false)
        @test ycentroid(T_pos[2, :, :]) > ycentroid(T_pos[1, :, :]) + 0.05
        @test ycentroid(T_negb[2, :, :]) < ycentroid(T_negb[1, :, :]) - 0.05

        # guards
        @test_throws ArgumentError evolve(rd,
            compute_basis(:linear, Pe, dom′, Ns; show_progress = false), T0, tv;
            show_progress = false)
        @test_throws DimensionMismatch evolve(rd, b2, Matrix(transpose(T0)), tv;
            show_progress = false)
    end

    @testset "renewing_flows" begin
        N = 16   # as in the :square_* fixtures
        rd = fixture(:square_rd)
        dom = rd.phys
        b = fixture(:square_cos)
        b_rot = fixture(:square_cos_rot)

        f0 = @. cos(2 * dom.x)
        g0 = ones(Float64, length(dom.y))
        # uniform in y, single mode in x.
        T0 = g0 * transpose(f0)
        solve(d, bb, F, τ) = evolve(d, bb, F, τ; show_progress = false)

        # one segment: identical to the non-rotated solve
        tv = range(0.05; step = 0.05, length = 5)
        @test renewing_flows(rd, b, b_rot, T0, tv, 5; show_progress = false) ==
              solve(dom, b, T0, tv)

        # four full segments of n steps, chained by hand:
        # non-rotated, rotated, non-rotated, rotated
        n = 3
        tv = range(0.05; step = 0.05, length = 4n)
        # T is size (4n, N, N)
        T = renewing_flows(rd, b, b_rot, T0, tv, n; show_progress = false)

        F = T0
        t_r = 0.0
        for (j, d, bb) in ((1, dom, b), (2, rd, b_rot), (3, dom, b), (4, rd, b_rot))
            idx = ((j - 1) * n + 1):(j * n)
            Tn = solve(d, bb, F, tv[idx] .- t_r)
            @test T[idx, :, :] == Tn
            F = Tn[end, :, :]
            t_r = tv[last(idx)]
        end

        # ragged last segment: 7 steps with n = 3 -> segments 3, 3, 1
        tv = range(0.05; step = 0.05, length = 7)
        T = renewing_flows(rd, b, b_rot, T0, tv, n; show_progress = false)
        @test T[7, :, :] == solve(dom, b, T[6, :, :], tv[7:7] .- tv[6])[1, :, :]

        # guards
        rd2 = fixture(:square_rd2)
        @test_throws ArgumentError renewing_flows(rd2, b, b_rot,
            zeros(length(rd2.phys.y), length(rd2.phys.x)), tv; show_progress = false)
        @test_throws DimensionMismatch renewing_flows(
            rd, b, b_rot, zeros(N, N + 1), tv;
            show_progress = false)
        @test_throws ArgumentError renewing_flows(rd, b, b_rot, T0, tv, 0;
            show_progress = false)
        b_even = StirMix.SpectralBasis(b_rot.qs, b_rot.β0, b_rot.β, b_rot.an, b_rot.bn,
            b_rot.Ak, b_rot.Bk, b_rot.Pe, true)
        @test_throws ArgumentError renewing_flows(rd, b, b_even, T0, tv;
            show_progress = false)
        @test_throws ArgumentError renewing_flows(rd, b, b_rot, T0, tv;
            show_progress = false, compute_Φky = true)
    end

    @testset "flow shift" begin
        Pe, Ns, N = 10.0, 40, 16   # as in the :square_* fixtures
        maxdiff(A, B) = maximum(abs.(A .- B))
        rd = fixture(:square_rd)
        dom = rd.phys
        Δy = 2π / N
        tv = [0.02, 0.05]
        solve(d, bb, F, τ; kw...) = evolve(d, bb, F, τ; show_progress = false,
            kw...)

        # helper: nearest whole number of grid steps
        @test StirMix._shift_steps(0.0, dom.y) == (0, 0.0)
        @test StirMix._shift_steps(2π, dom.y)[1] == 0
        @test StirMix._shift_steps(π / 2, dom.y)[1] == 4
        @test StirMix._shift_steps(π / 2 + 0.4Δy, dom.y)[1] == 4
        @test StirMix._shift_steps(π / 2 + 0.6Δy, dom.y)[1] == 5
        @test StirMix._shift_steps(π / 2 + 0.6Δy, dom.y)[2] ≈ 5Δy
        @test_throws ArgumentError StirMix._shift_steps(-0.1, dom.y)
        @test_throws ArgumentError StirMix._shift_steps(2π + 0.1, dom.y)

        b = fixture(:square_cos)
        T0 = [exp(-((yy - 2.5)^2 + (xx - 0.7)^2) / 0.5) for yy in dom.y, xx in dom.x]

        # zero shift is unchanged; 2π is a zero shift
        T_ref = solve(dom, b, T0, tv)
        @test solve(dom, b, T0, tv; shift = 0.0) == T_ref
        @test solve(dom, b, T0, tv; shift = 2π) == T_ref

        # snapping: shifts within half a grid step give the same result
        @test solve(dom, b, T0, tv; shift = π / 2) ==
              solve(dom, b, T0, tv; shift = π / 2 + 0.3Δy)

        # exact against a directly built basis: (1 − cos y)/2 shifted by π is
        # (1 + cos y)/2, which is even about the channel centre
        b_π = compute_basis((1 .+ cos.(dom.y)) ./ 2, Pe, dom, Ns;
            show_progress = false, compute_odd = true)
        @test maxdiff(solve(dom, b, T0, tv; shift = π), solve(dom, b_π, T0, tv)) ≤ 1e-12

        # spectrum_star is shifted back with the field
        Tπ, Φπ = solve(dom, b, T0, tv; shift = π, compute_Φky = true)
        Td, Φd = solve(dom, b_π, T0, tv; compute_Φky = true)
        @test maxdiff(Φπ, Φd) ≤ 1e-12

        # a non-even shift: with shift π/2 the flow (1 − sin y)/2 is fastest at
        # y = 3π/2, so a blob there travels farther in x than without the shift
        blob = [exp(-((yy - 3π / 2)^2 + xx^2) / 0.3) for yy in dom.y, xx in dom.x]
        xcentroid(F) = sum(F .* transpose(dom.x)) / sum(F)
        t1 = [0.03]
        dx0 = xcentroid(solve(dom, b, blob, t1)[1, :, :]) - xcentroid(blob)
        dxs = xcentroid(solve(dom, b, blob, t1; shift = π / 2)[1, :, :]) -
              xcentroid(blob)
        @test dx0 > 0
        @test dxs > 1.5dx0

        # rotated method: shift π along x against a rotated basis built from
        # (1 + cos y)/2
        b_rot = fixture(:square_cos_rot)
        b_rotπ = compute_basis((1 .+ cos.(dom.y)) ./ 2, Pe, rd, Ns;
            show_progress = false, compute_odd = true)
        @test maxdiff(solve(rd, b_rot, T0, tv; shift = π), solve(rd, b_rotπ, T0, tv)) ≤
              1e-12
        @test solve(rd, b_rot, T0, tv; shift = 0.0) == solve(rd, b_rot, T0, tv)

        # renewing_flows: zero shifts are unchanged; given shifts equal hand chaining
        n = 2
        tvr = range(0.02; step = 0.02, length = 4n)
        T_none = renewing_flows(rd, b, b_rot, T0, tvr, n; show_progress = false)
        @test renewing_flows(rd, b, b_rot, T0, tvr, n; shifts = zeros(4),
            show_progress = false) == T_none
        shifts = [π / 2, π / 3, 1.0, 5.0]
        T = renewing_flows(rd, b, b_rot, T0, tvr, n; shifts = shifts,
            show_progress = false)
        F = T0
        t_r = 0.0
        for (j, d, bb) in ((1, dom, b), (2, rd, b_rot), (3, dom, b), (4, rd, b_rot))
            idx = ((j - 1) * n + 1):(j * n)
            Tn = solve(d, bb, F, tvr[idx] .- t_r; shift = shifts[j])
            @test T[idx, :, :] == Tn
            F = Tn[end, :, :]
            t_r = tvr[last(idx)]
        end

        # shifts = :rand: a fresh shift per segment, drawn from `rng`
        tv8 = range(0.02; step = 0.02, length = 8)
        rf(; kw...) = renewing_flows(rd, b, b_rot, T0, tv8, 1;
            show_progress = false, kw...)
        r = Xoshiro(7)
        drawn = [2π * rand(r) for _ in 1:8]
        T8_r = rf(; shifts = :rand, rng = Xoshiro(7))
        @test T8_r == rf(; shifts = drawn)            # the shifts can be regenerated
        @test T8_r != rf()                            # and they do shift the flow
        @test rf(; shifts = :rand, rng = Xoshiro(8)) != T8_r
        # without rng, the global generator: reproducible with Random.seed!
        Random.seed!(11)
        T8_g1 = rf(; shifts = :rand)
        Random.seed!(11)
        @test rf(; shifts = :rand) == T8_g1
        @test_throws ArgumentError rf(; shifts = drawn, rng = Xoshiro(7))
        @test_throws ArgumentError renewing_flows(rd, b, b_rot, T0, tv8, 1;
            shifts = :random, show_progress = false)

        # Tesst for invalid shifts: <0 or >2π
        @test_throws ArgumentError solve(dom, b, T0, tv; shift = -0.1)
        @test_throws ArgumentError solve(dom, b, T0, tv; shift = 2π + 0.1)
        @test_throws ArgumentError solve(rd, b_rot, T0, tv; shift = 2π + 0.1)
        rd2 = fixture(:square_rd2)
        b_rot2 = compute_basis(:cos, Pe, rd2, Ns; show_progress = false,
            compute_odd = true)
        T02 = zeros(length(rd2.phys.y), length(rd2.phys.x))
        @test_throws ArgumentError solve(rd2, b_rot2, T02, tv; shift = 2π + 0.1)
        b_ext = compute_basis(sin.(dom.y), Pe, dom, Ns; show_progress = false)
        @test b_ext.even_extension
        @test_throws ArgumentError solve(dom, b_ext, T0, tv; shift = π)
        @test size(solve(dom, b_ext, T0, tv; shift = 0.0)) == (2, N, N)
        @test_throws DimensionMismatch renewing_flows(rd, b, b_rot, T0, tvr, n;
            shifts = zeros(3), show_progress = false)
        @test_throws ArgumentError renewing_flows(rd, b, b_rot, T0, tvr, n;
            shift = 1.0, show_progress = false)
    end

    @testset "even extension scaling (BUG-005)" begin
        N, Ns = 32, 40
        maxdiff(A, B) = maximum(abs.(A .- B))
        dom1 = domain(1, 1, N, N)
        rate(T, t) = -log(maximum(abs.(T[2, :, :])) / maximum(abs.(T[1, :, :]))) / t

        # Pe = 0 decay rates for :linear on y ∈ [0, 2π] with walls: cos(x) at 1,
        # cos(y) at 1, cos(y/2) at 1/4
        bl0 = compute_basis(:linear, 0.0, dom1, Ns; show_progress = false,
            compute_odd = true)
        for (g, r) in (((y, x) -> cos(x), 1.0), ((y, x) -> cos(y), 1.0),
            ((y, x) -> cos(y / 2), 0.25))
            T0 = [g(y, x) for y in dom1.y, x in dom1.x]
            T = evolve(dom1, bl0, T0, [0.0, 0.1]; show_progress = false)
            @test rate(T, 0.1)≈r atol=1e-10
        end
        # averaged path, x-mode: fy = 1, f(x) = cos(x)
        C = zeros(ComplexF64, length(dom1.K))
        C[2] = 1.0
        Tavg = evolve(dom1, bl0, ones(N), C, [0.0, 0.1]; xs_average = true,
            show_progress = false)
        @test -log(maximum(abs.(Tavg[2, :])) / maximum(abs.(Tavg[1, :]))) / 0.1≈1.0 atol=1e-10

        # :linear equals the mapped :triangular problem (Pe = 0). With η = y/2,
        # x′ = x/2 and t′ = t/4, the extended :linear problem is the periodic
        # triangular one on domain(1/2, 1, N, 2N); built with :linear's own β so
        # both sides use the same truncated flow
        dom2 = domain(0.5, 1, N, 2N)
        _, β0l, βl, _ = StirMix.predefined_flow(:linear, dom1)
        d = StirMix._collect_spectral_data(dom2, 0.0, Ns, βl; compute_odd = true,
            show_progress = false)
        bt = StirMix.SpectralBasis(d.qs, Float64(β0l), βl, d.an, d.bn, d.Ak, d.Bk,
            0.0, false)
        T0l = [(cos(y / 2) + 0.5cos(y)) * (1 + 0.5cos(x)) for y in dom1.y, x in dom1.x]
        T0t = [(cos(η) + 0.5cos(2η)) * (1 + 0.5cos(2xp)) for η in dom2.y, xp in dom2.x]
        exact(y, x, t) = (exp(-t / 4) * cos(y / 2) + 0.5exp(-t) * cos(y)) *
                         (1 + 0.5exp(-t) * cos(x))
        tv = [0.05, 0.1, 0.2]
        Tl = evolve(dom1, bl0, T0l, tv; show_progress = false)
        Tt = evolve(dom2, bt, T0t, tv ./ 4; show_progress = false)
        for i in eachindex(tv)
            @test maxdiff(Tl[i, :, :], Tt[i, 1:N, :]) ≤ 1e-12
            @test maxdiff(Tl[i, :, :], [exact(y, x, tv[i]) for y in dom1.y, x in dom1.x]) ≤
                  1e-12
        end
        # averaged path against the y-mean of the mapped triangular solution
        Cl = zeros(ComplexF64, length(dom1.K))
        Cl[1], Cl[2] = 1.0, 0.5
        Tla = evolve(
            dom1, bl0, cos.(dom1.y ./ 2) .+ 0.5cos.(dom1.y), Cl, tv; xs_average = true,
            show_progress = false)
        for i in eachindex(tv)
            @test maxdiff(Tla[i, :], vec(sum(Tt[i, 1:N, :]; dims = 1)) ./ N) ≤ 1e-12
        end

        # forced extension equals direct: :cos pushed through the extension path
        # (β at index 2 on the doubled domain) matches the direct :cos solve, for
        # initial conditions even about the walls, at Pe = 0. At Pe ≠ 0 the default
        # eigensolve under-resolves the forced flow (harmonic index 2), a HillFunctions
        # truncation issue; see dev/notebooks/forced_extension_test.ipynb
        βc = zeros(N ÷ 2)
        βc[2] = -0.5
        T0s = ([cos(y) * (1 + 0.5cos(x)) for y in dom1.y, x in dom1.x],
            [exp(-(y - π)^2 / 0.5) * (1 + 0.5cos(x)) for y in dom1.y, x in dom1.x])
        gπ = exp.(-(dom1.y .- π) .^ 2 ./ 0.5)
        for Pe in (0.0,)
            de = StirMix._collect_spectral_data(dom1, abs(Pe), Ns, βc;
                even_extension = true, compute_odd = true, show_progress = false)
            b_ext = StirMix.SpectralBasis(de.qs, 1.0, βc, de.an, de.bn, de.Ak, de.Bk,
                Pe, true)
            b_dir = compute_basis(:cos, Pe, dom1, Ns; show_progress = false,
                compute_odd = true)
            for T0 in T0s
                @test maxdiff(evolve(dom1, b_ext, T0, tv; show_progress = false),
                    evolve(dom1, b_dir, T0, tv; show_progress = false)) ≤ 1e-12
            end
            @test maxdiff(
                evolve(dom1, b_ext, gπ, Cl, tv; xs_average = true,
                    show_progress = false),
                evolve(dom1, b_dir, gπ, Cl, tv; xs_average = true, show_progress = false)) ≤
                  1e-12
        end

        # saved bases with another schema version, or without a file kind, are
        # rejected on read
        mktempdir() do tmp
            path = joinpath(tmp, "other_schema.jld2")
            d8 = domain(1, 1, 8, 16)
            compute_basis(:linear, 1.0, d8, 10; show_progress = false,
                filename = path, spectral_io = :write)
            @test compute_basis(:linear, 1.0, d8, 10; filename = path,
                spectral_io = :read) isa StirMix.SpectralBasis
            jldopen(path, "a+") do f
                delete!(f, "meta/schema_version")
                f["meta/schema_version"] = 2
            end
            function read_linear()
                compute_basis(:linear, 1.0, d8, 10;
                    filename = path, spectral_io = :read)
            end
            @test rejects(read_linear, "schema version 2", "recompute")
            jldopen(path, "a+") do f
                delete!(f, "meta/schema_version")
                f["meta/schema_version"] = 1
                delete!(f, "meta/kind")
            end
            @test rejects(read_linear, "meta/kind")
        end
    end

    @testset "compute_basis: dispatch (TASK-009)" begin
        dom = fixture(:dom)
        same(a, b) = all(isequal(getfield(a, f), getfield(b, f))
        for f in fieldnames(typeof(a)))
        kw = (; show_progress = false)

        @test same(compute_basis(:cos, 1.0, dom, 10; kw...),
            StirMix.shear_basis(:cos, 1.0, dom, 10; kw...))
        U = cos.(dom.y)
        @test same(compute_basis(U, 1.0, dom, 10; kw...),
            StirMix.shear_basis(U, 1.0, dom, 10; kw...))
        rd = fixture(:square_rd)
        @test same(compute_basis(:cos, 10.0, rd, 10; kw...),
            StirMix.shear_basis(:cos, 10.0, rd, 10; kw...))

        ft = [0.0, 0.5, 1.0, -1.0]
        set = compute_basis(:cos, 1.0, dom, ft, 10; nt = 0, kw...)
        ref = StirMix.shear_iter_bases(:cos, dom, 1.0, ft, 10; nt = 0, kw...)
        @test set isa StirMix.BasesIter
        @test all(same(a, b) for (a, b) in zip(set.basis, ref.basis))
        @test all(isequal(set[f], ref[f]) for f in (:nft, :Pes, :vals, :ivals, :indT))

        # Ns forgotten: ft must not reach shear_basis as Ns
        @test_throws MethodError compute_basis(:cos, 1.0, dom, ft)
        @test_throws MethodError compute_basis(U, 1.0, dom, ft)

        # the public API is compute_basis and evolve; the old names are gone
        @test :compute_basis in names(StirMix)
        @test :evolve in names(StirMix)
        for old in (:spectral_basis, :compute_bases, :solve_explicit, :evolve_explicit_avg)
            @test !isdefined(StirMix, old)
        end
        @test :shear_basis ∉ names(StirMix)
        @test :shear_iter_bases ∉ names(StirMix)
    end

    @testset "evolve: xs_average dispatch (TASK-009)" begin
        dom = fixture(:dom)
        b = fixture(:cos)
        kw = (; show_progress = false)
        fy = cos.(dom.y)
        C = ones(ComplexF64, length(dom.K))
        tv = 0.0:0.05:0.15
        T0 = fy * transpose(cos.(dom.x ./ dom.L))

        # profile form: the keyword selects the path
        @test evolve(dom, b, fy, C, tv; kw...) ==
              StirMix._shear_evolve_2d(dom, b, fy, C, tv; kw...)
        @test evolve(dom, b, fy, C, tv; xs_average = true, kw...) ==
              StirMix._shear_evolve_avg(dom, b, fy, C, tv; kw...)
        @test size(evolve(dom, b, fy, C, tv; xs_average = true, kw...)) ==
              (length(tv), length(dom.x))
        for bad in ((; modal = true), (; compute_Φky = true), (; shift = 0.0))
            @test_throws ArgumentError evolve(dom, b, fy, C, tv; xs_average = true,
                kw..., bad...)
        end

        # T0 form: 2-D only
        @test evolve(dom, b, T0, tv; kw...) ==
              StirMix._shear_evolve_2d(dom, b, T0, tv; kw...)
        @test_throws ArgumentError evolve(dom, b, T0, tv; xs_average = true, kw...)

        # time-varying bases: T0 is 2-D only, the profile form is averaged only
        bases = compute_basis(:cos, 1.0, dom, [1.0, 1.0, -1.0, -1.0], 10; nt = 0, kw...)
        @test evolve(dom, bases, T0, tv; kw...) ==
              StirMix._shear_evolve_2d(dom, bases, T0, tv; kw...)
        @test_throws ArgumentError evolve(dom, bases, T0, tv; xs_average = true, kw...)
        @test evolve(dom, bases, fy, C, tv; xs_average = true, kw...) ==
              StirMix._shear_evolve_avg(dom, bases, fy, C, tv; kw...)
        @test_throws ArgumentError evolve(dom, bases, fy, C, tv; kw...)

        # rotated flows: 2-D only
        rd = fixture(:square_rd)
        rb = fixture(:square_cos_rot)
        T0r = zeros(length(rd.phys.y), length(rd.phys.x))
        fx = ones(length(rd.phys.x))
        Cr = ones(ComplexF64, length(rd.solver.K))
        @test_throws ArgumentError evolve(rd, rb, T0r, tv; xs_average = true, kw...)
        @test_throws ArgumentError evolve(rd, rb, fx, Cr, tv; xs_average = true, kw...)
    end

    @testset "named flows compute odd eig spectra only on request" begin
        dom = domain(1, 1, 16, 64)
        kw = (; show_progress = false)
        b0 = compute_basis(:linear, 5.0, dom, 20; kw...)
        b1 = compute_basis(:linear, 5.0, dom, 20; compute_odd = true, kw...)
        @test b0.even_extension
        @test b0.bn === nothing && b0.Bk === nothing
        @test b1.bn !== nothing && b1.Bk !== nothing
        @test b0.an == b1.an && b0.Ak == b1.Ak

        ft = [0.0, 0.5, 1.0, -1.0]
        set0 = compute_basis(:linear, 5.0, dom, ft, 20; nt = 1, kw...)
        @test all(b -> b.bn === nothing && b.Bk === nothing, set0.basis)
    end

    @testset "a set of bases solves each distinct q once" begin
        dom = domain(1, 1, 64, 32)
        nk = length(dom.K)
        ft = sin.(2π .* range(0, 1, length = 40))
        nt, Pe_s, Ns = 2, 50.0, 30
        nkeys = length(unique(m for j in 0:(2^nt) for m in (0:(nk - 1)) .* j))
        # relative difference, absolute near 0 (q = 0 has the eigenvalue 0)
        rel(a, b) = Float64(abs(a - b) / max(abs(b), 1))
        # eigenvector columns are defined up to sign
        vrel(a, b) = Float64(min(maximum(abs.(a .- b)), maximum(abs.(a .+ b))) /
                             maximum(abs.(b)))
        cases = [
            (:cos, (;), 1e-9),
            (:linear, (; compute_odd = true), 1e-9),
            (:cos, (; precision_policy = :mixed, qc0 = 20.0, qc = 1e9), 1e-14)
        ]
        for (flow, kw, tol) in cases
            set = compute_basis(flow, Pe_s, dom, ft, Ns; nt = nt,
                show_progress = false, kw...)

            # one solve per distinct key: every level refers to the solved objects
            ids = IdDict{Any, Nothing}()
            for b in set.basis, A in b.Ak
                ids[A] = nothing
            end
            @test length(ids) == nkeys < length(set.basis) * nk
            # the Pe = 0 level is one q = 0 solve
            @test all(A -> A === set.basis[1].Ak[1], set.basis[1].Ak)
            @test all(iszero, set.basis[1].qs)

            # every level matches its own basis: first two eigenpairs of each q, to
            # 1e-14 in the BigFloat band and 1e-9 in the Float64 band
            err = 0.0
            for (b, v) in zip(set.basis, set.vals)
                ref = StirMix.shear_basis(flow, Pe_s * v, dom, Ns;
                    show_progress = false, kw...)
                @test b.Pe == ref.Pe && b.β == ref.β && b.β0 == ref.β0
                @test b.even_extension == ref.even_extension
                @test typeof.(b.qs) == typeof.(ref.qs)
                # biggest test: that the spectra matches to 1e-9 or 1e-14 (BigFloat)
                for k in eachindex(dom.K), c in 1:2
                    err = max(err, rel(b.an[k][c], ref.an[k][c]),
                        vrel(b.Ak[k][:, c], ref.Ak[k][:, c]))
                    if b.Bk !== nothing
                        err = max(err, rel(b.bn[k][c], ref.bn[k][c]),
                            vrel(b.Bk[k][:, c], ref.Bk[k][:, c]))
                    end
                end
            end
            @test err < tol
        end
    end

    @testset ":write streams a pooled file, one entry per distinct q" begin
        dom = domain(1, 1, 32, 16)
        nk = length(dom.K)
        ft = sin.(2π .* range(0, 1, length = 30))
        nt, Pe_s, Ns = 2, 20.0, 12
        nkeys = length(unique(m for j in 0:(2^nt) for m in (0:(nk - 1)) .* j))
        # BigFloat band above qc0 = 5, odd modes included
        kw = (; show_progress = false, precision_policy = :mixed, qc0 = 5.0, qc = 1e9,
            compute_odd = true)
        same(a, b) = typeof.(a.qs) == typeof.(b.qs) && a.qs == b.qs &&
                     a.an == b.an && a.Ak == b.Ak && a.bn == b.bn && a.Bk == b.Bk &&
                     a.β0 == b.β0 && a.β == b.β && a.Pe == b.Pe &&
                     a.even_extension == b.even_extension

        mktempdir() do tmp
            # :write gives what :compute gives, whatever the chunk size
            single_c = compute_basis(:cos, Pe_s, dom, Ns; kw...)
            set_c = compute_basis(:cos, Pe_s, dom, ft, Ns; nt = nt, kw...)
            for C in (nothing, 1, 5)
                p1 = joinpath(tmp, "single-$C.jld2")
                @test same(
                    load_basis(compute_basis(:cos, Pe_s, dom, Ns; sweep_chunk_size = C,
                        filename = p1, spectral_io = :write, kw...)),
                    single_c)
                @test same(
                    compute_basis(:cos, Pe_s, dom, Ns; filename = p1,
                        spectral_io = :read, kw...),
                    single_c)
                ps = joinpath(tmp, "set-$C.jld2")
                set_w = compute_basis(:cos, Pe_s, dom, ft, Ns; nt = nt,
                    sweep_chunk_size = C, filename = ps, spectral_io = :write, kw...)
                @test all(same(a, b) for (a, b) in zip(set_w.basis, set_c.basis))
                set_r = compute_basis(:cos, Pe_s, dom, ft, Ns; nt = nt,
                    filename = ps, spectral_io = :read, kw...)
                @test all(same(a, b) for (a, b) in zip(set_r.basis, set_c.basis))
                # levels read back share the loaded entry of a shared q
                ids = IdDict{Any, Nothing}()
                for b in set_r.basis, A in b.Ak
                    ids[A] = nothing
                end
                @test length(ids) == nkeys
            end

            # the set file holds one pool entry per distinct key, and level maps
            jldopen(joinpath(tmp, "set-nothing.jld2"), "r") do f
                @test f["meta/kind"] == "basis_set"
                @test f["meta/schema_version"] == 1
                @test length(f["pool/keys"]) == nkeys
                @test count(k -> all(isdigit, k), keys(f["pool"])) == nkeys
                @test f["level/000001/map"] == zeros(Int, nk)
                @test f["level/000003/map"] == collect((0:(nk - 1)) .* 2)
            end
            @test StirMix.open_metadata(joinpath(tmp, "single-nothing.jld2")).nkeys == nk

            # the sink is handed one chunk at a time, every index once
            _, β0, β, ext = StirMix.flow_decomposition(:cos, dom)
            (; qdata) = StirMix._levels_qdata(dom, Pe_s, 2^nt, 0:(2^nt);
                precision_policy = :mixed, qc0 = 5.0, qc = 1e9, even_extension = ext)
            seen, sizes = Int[], Int[]
            StirMix._solve_q_bands(qdata, Ns, β, "test"; show_progress = false,
                compute_odd = false, sweep_chunk_size = 4) do idx, qs, an, Ak, bn, Bk
                push!(sizes, length(idx))
                append!(seen, idx)
                @test length(qs) == length(an) == length(Ak) == length(idx)
                @test bn === nothing && Bk === nothing
            end
            @test maximum(sizes) ≤ 4
            @test sort(seen) == 1:nkeys
            @test StirMix._write_chunk_size(nothing) == 4 * Threads.nthreads()

            # an interrupted or incomplete write leaves no file and no temporary file
            meta = StirMix._spectral_io_metadata(dom, Pe_s, Ns, β0, β;
                precision_policy = :float64, qc0 = 1000.0, qc = nothing,
                compute_odd = false, even_extension = ext)
            before = readdir(tmp)
            p = joinpath(tmp, "interrupted.jld2")
            @test_throws ErrorException StirMix._write_pooled_file(p, meta;
                kind = "basis", keys = [0, 1], maps = [[0, 1]], Pes = [Pe_s]) do sink
                error("interrupted")
            end
            @test_throws ArgumentError StirMix._write_pooled_file(p, meta;
                kind = "basis", keys = [0, 1], maps = [[0, 1]], Pes = [Pe_s]) do sink
                sink(1:1, [0.0im], Any[[0.0im]], Any[zeros(ComplexF64, 1, 1)],
                    nothing, nothing)
            end
            @test readdir(tmp) == before

            # a missing pool entry, and a file with another schema version, are rejected
            p1 = joinpath(tmp, "single-1.jld2")
            jldopen(p1, "a+") do f
                delete!(f, "pool/000001/Ak")
            end
            @test_throws ArgumentError StirMix._read_spectral_data(p1)
            ps = joinpath(tmp, "set-1.jld2")
            jldopen(ps, "a+") do f
                delete!(f, "meta/schema_version")
                f["meta/schema_version"] = 3
            end
            @test rejects(
                () -> compute_basis(:cos, Pe_s, dom, ft, Ns; nt = nt, filename = ps,
                    spectral_io = :read, kw...),
                "schema version 3", "recompute")
        end
    end

    @testset ":write returns a handle; evolve loads from the file" begin
        rd = fixture(:square_rd)
        dom = rd.phys
        b, b_rot = fixture(:square_cos), fixture(:square_cos_rot)
        kw = (; show_progress = false, compute_odd = true)   # as the fixtures
        T0 = ones(length(dom.y)) * transpose(cos.(2 .* dom.x)) .+
             cos.(dom.y) * transpose(ones(length(dom.x)))
        tv = range(0.05; step = 0.05, length = 6)
        quiet = (; show_progress = false)

        mktempdir() do tmp
            # single basis: a handle that holds no eigenpairs, evolved as the basis
            p = joinpath(tmp, "single.jld2")
            h = compute_basis(:cos, 10.0, dom, 40; filename = p, spectral_io = :write,
                kw...)
            @test h isa StirMix.SavedBasis
            @test Base.summarysize(h) < 1_000
            @test evolve(dom, h, T0, tv; quiet...) == evolve(dom, b, T0, tv; quiet...)

            # rotated: the handle passes the even-extension check and evolves
            pr = joinpath(tmp, "rot.jld2")
            hr = compute_basis(:cos, 10.0, rd, 40; filename = pr, spectral_io = :write,
                kw...)
            @test hr isa StirMix.SavedBasis
            @test evolve(rd, hr, T0, tv; quiet...) == evolve(rd, b_rot, T0, tv; quiet...)
            T_ref = renewing_flows(rd, b, b_rot, T0, tv, 2; quiet...)
            @test renewing_flows(rd, h, hr, T0, tv, 2; quiet...) == T_ref
            @test renewing_flows(rd, b, hr, T0, tv, 2; quiet...) == T_ref
            @test renewing_flows(rd, h, b_rot, T0, tv, 2; quiet...) == T_ref

            # a set: levels load from the file when evolve indexes them
            tvals = range(0, 0.3, length = 12)
            ft = sin.(2π .* range(0, 1, length = length(tvals)))
            ps = joinpath(tmp, "set.jld2")
            hs = compute_basis(:cos, 10.0, dom, ft, 40; nt = 1, filename = ps,
                spectral_io = :write, kw...)
            cs = compute_basis(:cos, 10.0, dom, ft, 40; nt = 1, kw...)
            @test hs isa StirMix.BasesIter
            @test hs.basis isa StirMix._FileLevels
            @test Base.summarysize(hs.basis) < 1_000
            @test occursin("loaded on use", sprint(show, MIME"text/plain"(), hs.basis))
            for name in (:nft, :Pes, :vals, :ivals, :indT)
                @test hs[name] == cs[name]
            end
            @test evolve(dom, hs, T0, tvals; quiet...) ==
                  evolve(dom, cs, T0, tvals; quiet...)
            g = 1 .+ cos.(dom.y)
            C = zeros(ComplexF64, length(dom.K))
            C[2] = 0.5
            @test evolve(dom, hs, g, C, tvals; xs_average = true, quiet...) ==
                  evolve(dom, cs, g, C, tvals; xs_average = true, quiet...)

            # load_basis brings the set into memory, shared q shared
            ls = load_basis(hs)
            @test ls.basis isa Vector{StirMix.SpectralBasis}
            @test all(a.Ak == c.Ak && a.qs == c.qs for (a, c) in zip(ls.basis, cs.basis))
            @test ls.basis[1].Ak[1] === ls.basis[2].Ak[1]   # key 0 in both levels
            @test load_basis(cs) === cs

            # an overwritten or removed file is refused by the old handle
            h2 = compute_basis(:cos, 10.0, dom, 40; filename = p, spectral_io = :write,
                kw...)
            @test rejects(() -> evolve(dom, h, T0, tv; quiet...), "overwritten")
            @test load_basis(h2) isa StirMix.SpectralBasis
            rm(p)
            rm(ps)
            @test rejects(() -> load_basis(h2), "no longer exists")
            @test rejects(() -> hs.basis[1], "no longer exists")
            @test occursin("levels", sprint(show, hs.basis))   # printing does not load
        end
    end

    @testset "_stepping = :float64 matches the default stepping" begin
        """This testing may be removed in the future. For now, 
        we are considering the :float64 as experimental.
        """
        relerr(A, B) = maximum(abs, A .- B) / maximum(abs, B)
        tol = 1e-10   # relative field difference
        Pe, Ns = 10.0, 40
        # q = 20(k − 1) on this grid: k = 2..10 in BigFloat, k ≥ 11 in HR
        mixed = (; precision_policy = :mixed, qc0 = 20.0, qc = 200.0,
            show_progress = false)
        quiet = (; show_progress = false)
        f64 = (; show_progress = false, _stepping = :float64)
        tv = range(0, 0.2, length = 5)

        rd = rot_domain(1, 32, 32)
        dom = rd.phys
        # not symmetric about y = π, so the odd modes are used without the extension
        T0 = exp.(-(dom.y .- 2.0) .^ 2 ./ 0.2) * transpose(exp.(-dom.x .^ 2 ./ 0.1))

        b = compute_basis(:cos, Pe, dom, Ns; compute_odd = true, mixed...)
        @test any(q -> q isa Complex{BigFloat}, b.qs)
        for sPe in (Pe, -Pe)
            @test relerr(evolve(dom, b, T0, tv; Pe = sPe, f64...),
                evolve(dom, b, T0, tv; Pe = sPe, quiet...)) ≤ tol
        end

        bl = compute_basis(:linear, Pe, dom, Ns; mixed...)
        for sPe in (Pe, -Pe)
            @test relerr(evolve(dom, bl, T0, tv; Pe = sPe, f64...),
                evolve(dom, bl, T0, tv; Pe = sPe, quiet...)) ≤ tol
        end

        # profile forms: real and complex fy with Ccoeffs
        fy = exp.(-(dom.y .- 2.0) .^ 2 ./ 0.2)
        C = zeros(ComplexF64, length(dom.K))
        C[2:6] .= 0.3
        @test relerr(evolve(dom, b, fy, C, tv; f64...),
            evolve(dom, b, fy, C, tv; quiet...)) ≤ tol
        # the complex form returns (T, spectrum_star)
        @test relerr(first(evolve(dom, b, ComplexF64.(fy), C, tv; f64...)),
            first(evolve(dom, b, ComplexF64.(fy), C, tv; quiet...))) ≤ tol

        # a set of bases
        tvals = range(0, 0.3, length = 12)
        ft = sin.(2π .* range(0, 1, length = length(tvals)))
        bs = compute_basis(:cos, Pe, dom, ft, Ns; nt = 1, compute_odd = true, mixed...)
        @test relerr(evolve(dom, bs, T0, tvals; f64...),
            evolve(dom, bs, T0, tvals; quiet...)) ≤ tol

        # rotated, and renewing flows
        br = compute_basis(:cos, Pe, rd, Ns; compute_odd = true, mixed...)
        @test relerr(evolve(rd, br, T0, tv; f64...), evolve(rd, br, T0, tv; quiet...)) ≤
              tol
        tr = range(0.05; step = 0.05, length = 6)
        @test relerr(renewing_flows(rd, b, br, T0, tr, 2; f64...),
            renewing_flows(rd, b, br, T0, tr, 2; quiet...)) ≤ tol

        # per-level cache of V = By·ComplexF64(Ak) for BigFloat entries: built once,
        # reused by both signs, and giving the uncached W
        γ, γ_o = StirMix.y_modes(fy, dom; extend = false)
        kbig = findall(q -> q isa Complex{BigFloat}, b.qs)
        @test !isempty(kbig)
        vc = Vector{Any}(nothing, length(dom.K))
        prep(sPe; kw...) = StirMix._prepare_coefficient_mode_work(dom, b, γ, γ_o, sPe,
            nothing; stepping = :float64, kw...)
        prep(Pe; vcache = vc)
        @test all(vc[k] !== nothing && vc[k].V_o !== nothing for k in kbig)
        @test all(vc[k] === nothing for k in setdiff(eachindex(vc), kbig))
        Vs = [vc[k].V for k in kbig]
        for sPe in (Pe, -Pe)
            wc = prep(sPe; vcache = vc)
            @test all(vc[k].V === V for (k, V) in zip(kbig, Vs))
            wn = prep(sPe)
            @test all(relerr(wc[k].W, wn[k].W) ≤ 1e-12 for k in kbig)
            @test all(relerr(wc[k].W_o, wn[k].W_o) ≤ 1e-12 for k in kbig)
        end

        @test rejects(() -> evolve(dom, b, T0, tv; _stepping = :big, quiet...),
            "_stepping must be one of")
        @test rejects(
            () -> evolve(dom, b, fy, C, tv; xs_average = true, _stepping = :float64,
                quiet...),
            "_stepping")
    end

    @testset "moments along x of the y-average: diagnostics.jl" begin
        dom = fixture(:long_dom)   # Lx = 400π, long compared with σ = 10
        ny, nx = length(dom.y), length(dom.x)
        Lx = 2π * dom.L
        Δx = Lx / nx
        tv = fixture(:avg_tvals)
        b = fixture(:long_cos)
        quiet = (; show_progress = false)

        T1 = ones(2, ny, nx)
        @test size(moments(T1, dom, 0)) == (2,)
        @test isapprox(moments(T1, dom, 0; atol = 0), fill(Lx, 2); rtol = 1e-13)
        @test all(abs.(moments(T1, dom, 1; atol = 0)) .≤ 1e-9)   # terms of size Lx³
        @test isapprox(moments(T1, dom, 2; atol = 0),
            fill(Lx^3 / 12 - Lx * Δx^2 / 12, 2); rtol = 1e-13)

        # Gaussian centred at x0
        σ, x0 = 10.0, 15.0
        g = @. exp(-(dom.x - x0)^2 / (2σ^2))
        θg = repeat(transpose(g), 2, 1)
        M0, M1, M2 = (moments(θg, dom, n; atol = 0) for n in 0:2)
        @test isapprox(M0, fill(sqrt(2π) * σ, 2); rtol = 1e-13)
        @test isapprox(M1 ./ M0, fill(x0, 2); rtol = 1e-13)
        @test isapprox(sqrt.(M2 ./ M0 .- (M1 ./ M0) .^ 2), fill(σ, 2); rtol = 1e-13)

        # a 3-D field is reduced to its y-mean first
        Tvar = repeat(reshape(g, 1, 1, nx), 2, ny, 1) .* reshape(1 .+ cos.(dom.y), 1, ny, 1)
        @test isapprox(moments(Tvar, dom, 2; atol = 0), moments(θg, dom, 2; atol = 0);
            rtol = 1e-12)

        # evolved field: integrating over x removes the advection, and the y-mean
        # of an initial condition uniform in y gives M0 constant in time
        T = evolve(dom, b, repeat(transpose(g), ny, 1), tv; quiet...)
        M0t = moments(T, dom, 0; atol = 0)
        @test size(M0t) == (length(tv),)
        @test isapprox(M0t, fill(sqrt(2π) * σ, length(tv)); rtol = 1e-13)

        # the 3-D solution and the averaged path (xs_average = true) give the same moments
        fy = @. exp(-(dom.y - π)^2 / 0.5)
        C = zeros(ComplexF64, length(dom.K))
        C[1] = 1
        C[2] = 0.5
        fx = StirMix.reconstruct_from_complex_coeffs(dom.x, 2π .* dom.K, C)
        T3 = evolve(dom, b, fy * transpose(fx), tv; quiet...)
        Tavg = evolve(dom, b, fy, C, tv; xs_average = true, quiet...)
        for n in 0:2
            @test isapprox(moments(T3, dom, n; atol = 0), moments(Tavg, dom, n; atol = 0);
                rtol = 1e-12)
        end

        # even extension: the solution is on the user's grid
        de = fixture(:ext_dom)
        Ce = zeros(ComplexF64, length(de.K))
        Ce[1] = 1
        Te = evolve(de, fixture(:ext_linear), fixture(:ext_g), Ce, tv; quiet...)
        @test size(moments(Te, de, 0)) == (length(tv),)

        # atol: values with |θ| < atol are left out, negative ones included
        θa = zeros(1, nx)
        θa[1, 1:4] .= (2e-6, 5e-7, -5e-7, -2e-6)
        @test iszero(moments(θa, dom, 0; atol = 1e-6)[1])  # ±2e-6 cancel exactly
        @test isapprox(moments(θa, dom, 1; atol = 1e-6)[1],
            Δx * (2e-6 * dom.x[1] - 2e-6 * dom.x[4]); rtol = 1e-12)
        @test isapprox(moments(θa, dom, 1; atol = 0)[1],
            Δx * (2e-6 * dom.x[1] + 5e-7 * dom.x[2] - 5e-7 * dom.x[3] -
                  2e-6 * dom.x[4]); rtol = 1e-12)

        # argument errors
        @test_throws ArgumentError moments(T1, dom, 0; dims = :y)
        @test_throws ArgumentError moments(T1, dom, -1)
        @test_throws DimensionMismatch moments(T1[:, 1:(end - 1), :], dom, 0)
        @test_throws DimensionMismatch moments(T1[:, :, 1:(end - 1)], dom, 0)
        @test_throws DimensionMismatch moments(θg[:, 1:(end - 1)], dom, 0)
        @test_throws MethodError moments(T1, fixture(:square_rd), 0)
    end
    @testset "Aqua" begin
        Aqua.test_all(StirMix)
    end
end
