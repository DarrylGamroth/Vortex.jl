# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

using Test
using Random: Xoshiro
import CUDA
import Vortex, VortexStreams
const Ext = Base.get_extension(Vortex, :VortexCUDAExt)
CUDA.allowscalar(false)

# Compare device addresses across the native handoff before any consumer runs.
function check_handoff(batches::Ext.TensorBatches{R}) where {R}
    batch = only(Ext.next_batch(batches))
    array = Ext.wrap_batch(R, batch)
    @test array isa CUDA.CuArray{Float32,3}
    @test UInt(pointer(array)) == batch.data
    return view(reshape(array, 1024, :), :, 2:3)
end

@testset "CUDA tensor batches" begin
    mktempdir() do dir
        path = joinpath(dir, "images.vortex")
        frames = reshape(Float32.(1:(1024 * 19)), 32, 32, 19)
        gpu = CUDA.CuArray(frames)
        table = (id = 1:19, image = Vortex.tensors(gpu))
        @test Vortex.cuwrite(path, table; block_rows = 8) == path
        slice = Vortex.cuscan(check_handoff, path; select = :image)
        GC.gc()
        CUDA.reclaim()
        @test Array(slice) == reshape(frames, 1024, :)[:, 2:3]

        batches = Vortex.cuscan(collect, path; select = "image", batch_rows = 4)
        @test size.(batches, 3) == [4, 4, 4, 4, 3]
        @test cat(Array.(batches)...; dims = 3) == frames
        @test_throws Vortex.VortexError Vortex.cuscan(first, path; select = :id)
        @test_throws Vortex.VortexError Vortex.cuscan(first, path; select = :absent)
        @test_throws ArgumentError Vortex.cuscan(first, path; select = :image, batch_rows = -1)
        closed = Vortex.cuscan(identity, path; select = :image)
        @test_throws ArgumentError iterate(closed)

        result = fetch(Threads.@spawn Vortex.cuscan(path; select = :image) do iter
            yield()
            batch = first(iter)
            CUDA.stream!(CUDA.CuStream()) do
                batch .+ 1f0
            end
        end)
        GC.gc()
        CUDA.reclaim()
        @test Array(result) == frames[:, :, 1:8] .+ 1f0

        Vortex.write(path, table)
        column = Vortex.scan(first, path).image
        @test Array(Vortex.cutensor(view(column, 3:5))) == frames[:, :, 3:5]

        nullable = [Vortex.Tensor(frames[:, :, 1]), missing]
        Vortex.cuwrite(path, (x = nullable,))
        @test_throws Vortex.VortexError Vortex.cuscan(first, path; select = :x)
        Vortex.cuwrite(path, (x = Vortex.tensors(zeros(UInt8, 3, 0, 2)),))
        @test size(Vortex.cuscan(first, path; select = :x)) == (3, 0, 2)
        Vortex.cuwrite(path, (x = Vortex.tensors(zeros(UInt8, 3, 4, 0)),))
        @test isempty(Vortex.cuscan(collect, path; select = :x))
    end
end

@testset "CUDA tensor prefetch and stream handoff" begin
    mktempdir() do dir
        path = joinpath(dir, "frames.vortex")
        frames = reshape(UInt16.(mod.(1:(128 * 128 * 40), 127)), 128, 128, 40)
        Vortex.cuwrite(path, (x = Vortex.tensors(frames),); block_rows = 8)
        sync = Vortex.cuscan(collect, path; select = :x, prefetch = false)
        @test cat(Array.(sync)...; dims = 3) == frames

        pending = CUDA.stream!(CUDA.CuStream()) do
            Vortex.cuscan(path; select = :x) do batches
                [x .+ UInt16(1) for x in batches]
            end
        end
        GC.gc()
        CUDA.reclaim()
        @test size.(pending, 3) == [8, 8, 8, 8, 8]
        @test cat(Array.(pending)...; dims = 3) == frames .+ UInt16(1)

        @test_throws ErrorException Vortex.cuscan(path; select = :x) do batches
            first(batches)
            error("consumer stopped")
        end
        retained = CUDA.stream!(CUDA.per_thread_stream()) do
            Vortex.cuscan(first, path; select = :x)
        end
        @test fetch(Threads.@spawn Array(retained)) == frames[:, :, 1:8]
    end
end

@testset "Projected CUDA tensors on the active device" begin
    mktempdir() do dir
        path = joinpath(dir, "sensors.vortex")
        x = reshape(Float32.(1:768), 8, 4, 24)
        y = reshape(UInt16.(1:120), 5, 24)
        for device in CUDA.devices()
            CUDA.device!(device) do
                Vortex.cuwrite(path, (x = Vortex.tensors(x), id = 1:24,
                                      y = Vortex.tensors(y)); block_rows = 8)
                batches = Vortex.cuscan(collect, path; select = ["y", "x"], batch_rows = 4)
                @test all(b -> keys(b) == (:y, :x) && CUDA.device(b.x) == device &&
                          CUDA.device(b.y) == device && size(b.x, 3) == size(b.y, 2), batches)
                @test cat((Array(b.x) for b in batches)...; dims = 3) == x
                @test hcat((Array(b.y) for b in batches)...) == y
                @test keys(Vortex.cuscan(first, path; select = (:x,))) == (:x,)
            end
        end
        @test_throws ArgumentError Vortex.cuscan(first, path; select = ())
        @test_throws Vortex.VortexError Vortex.cuscan(first, path; select = (:x, :id))
        @test_throws Vortex.VortexError Vortex.cuscan(first, path; select = (:x, :x))
    end
end

# The default temporary directory may be tmpfs. Positive GDS coverage must
# explicitly target a filesystem configured for direct DMA.
if haskey(ENV, "VORTEX_TEST_GDS_DIR")
    @testset "GPUDirect Storage" begin
        mktempdir(ENV["VORTEX_TEST_GDS_DIR"]) do dir
            path = joinpath(dir, "direct.vortex")
            x = reshape(Float32.(1:65536), 32, 32, 64)
            y = reshape(UInt16.(1:1024), 16, 64)
            Vortex.cuwrite(path, (x = Vortex.tensors(x), y = Vortex.tensors(y));
                           block_rows = 16)
            batches = Vortex.cuscan(collect, path; select = (:x, :y), gds = true)
            @test cat((Array(b.x) for b in batches)...; dims = 3) == x
            @test hcat((Array(b.y) for b in batches)...) == y
        end
    end
end

function add_columns!(batch, output, offset)
    i = CUDA.threadIdx().x
    if i <= size(batch.x, 3)
        output[offset + i] = batch.x[1, 1, i] + batch.y[1, i]
    end
    return nothing
end

function graph_add!(inputs, output)
    desc = inputs[1]
    return add_columns!(desc.batch, output, desc.offset)
end

function launch_batches!(batches, output)
    n = 0
    for batch in batches
        Vortex.launch!(add_columns!, batch, output, n; threads = 8)
        n += size(batch.x, 3)
    end
    return n
end

# Keep the counter inside the specialization boundary, after opening the scan.
function measured_batches!(batches, output, graph)
    bytes = @allocated begin
        seekstart(batches)
        n = if graph === nothing
            launch_batches!(batches, output)
        else
            Vortex.replay!(graph, batches)
        end
    end
    return n, bytes
end

@testset "Borrowed CUDA batches and graph replay" begin
    mktempdir() do dir
        path = joinpath(dir, "stream.vortex")
        x = reshape(Float32.(1:116), 2, 2, 29)
        y = reshape(UInt16.(1:58), 2, 29)
        Vortex.cuwrite(path, (x = Vortex.tensors(x), y = Vortex.tensors(y)); block_rows = 8)
        output = CUDA.zeros(Float32, 29)
        config = (select = (:x, :y), reuse = true)
        graph = Vortex.cuscan(path; config...) do batches
            Vortex.cugraph(batches) do inputs
                CUDA.@cuda threads=8 graph_add!(inputs, output)
            end
        end
        for mode in (nothing, graph)
            for (warm, prefetch) in ((true, true), (false, true), (false, false))
                fill!(output, 0)
                n, bytes = Vortex.cuscan(path; config..., prefetch) do batches
                    measured_batches!(batches, output, mode)
                end
                @test n == length(output)
                @test Array(output) == x[1, 1, :] + y[1, :]
                warm || @test bytes == 0
            end
        end
        old = Vortex.cuscan(path; config...) do batches
            first_batch = first(batches)
            @test_throws ArgumentError CUDA.cudaconvert(first_batch.x)
            second = first(batches)
            @test_throws ArgumentError Vortex.launch!(add_columns!, first_batch, output, 0)
            CUDA.stream!(CUDA.CuStream()) do
                @test_throws ArgumentError Vortex.launch!(add_columns!, second, output, 0)
            end
            Vortex.launch!(add_columns!, second, output, 0; threads = 8)
            second
        end
        @test_throws ArgumentError Vortex.launch!(add_columns!, old, output, 0)
        @test Array(output)[1:8] == x[1, 1, 9:16] + y[1, 9:16]
        Vortex.cuscan(path; config...) do batches
            old = first(batches)
            seekstart(batches)
            @test_throws ArgumentError Vortex.launch!(add_columns!, old, output, 0)
            @test Vortex.replay!(graph, batches) == 29
            @test Array(output) == x[1, 1, :] + y[1, :]
        end
    end
end

function graph_double!(inputs, output)
    desc = inputs[1]
    i = CUDA.threadIdx().x
    if i <= size(desc.batch.x, 3)
        output[desc.offset + i] *= 2
    end
    return nothing
end

@testset "Planned CUDA tensor slots" begin
    mktempdir() do dir
        path = joinpath(dir, "planned.vortex")
        x = reshape(UInt16.(mod.(1:(992 * 29), 127)), 31, 32, 29)
        y = rand(Xoshiro(17), UInt16, 2048, 29)
        Vortex.cuwrite(path, (x = Vortex.tensors(x), y = Vortex.tensors(y)); block_rows = 8)
        output = CUDA.zeros(Float32, 29)
        config = (select = (:x, :y), reuse = true, planned = true)
        @test_throws ArgumentError Vortex.cuscan(first, path; select = :x, planned = true)
        @test_throws ArgumentError Vortex.cuscan(first, path; config..., gds = true)
        @test_throws ArgumentError Vortex.cuscan(first, path; config..., io_depth = -1)
        @test_throws ArgumentError Vortex.cuscan(first, path; select = :x, io_depth = 4)
        for prefetch in (true, false)
            Vortex.cuscan(path; config..., prefetch) do batches
                graph = Vortex.cugraph(batches) do inputs
                    CUDA.@cuda threads=8 graph_add!(inputs, output)
                    CUDA.@cuda threads=8 graph_double!(inputs, output)
                end
                for mode in (nothing, graph)
                    measured_batches!(batches, output, mode)
                    fill!(output, NaN32)
                    @test measured_batches!(batches, output, mode) == (29, 0)
                    factor = mode === nothing ? 1 : 2
                    @test Array(output) == factor .* (x[1, 1, :] + y[1, :])
                end
                seekstart(batches)
                old = first(batches)
                seekstart(batches)
                @test_throws ArgumentError Vortex.launch!(add_columns!, old, output, 0)
            end
        end
    end
end

# Requires Linux io_uring, a local filesystem supporting O_DIRECT and enough
# locked memory for the registered CUDA staging buffers.
if haskey(ENV, "VORTEX_TEST_URING_DIR")
    @testset "Registered CUDA tensor reads" begin
        mktempdir(ENV["VORTEX_TEST_URING_DIR"]) do dir
            path = joinpath(dir, "registered.vortex")
            x = rand(Xoshiro(11), UInt16(0):UInt16(127), 31, 32, 101)
            y = rand(Xoshiro(17), UInt16, 2048, 101)
            Vortex.cuwrite(path, (x = Vortex.tensors(x), y = Vortex.tensors(y)); block_rows = 8)
            output = CUDA.zeros(Float32, 101)
            config = (select = (:x, :y), reuse = true, planned = true, io_depth = 3)
            for direct_io in (false, true)
                Vortex.cuscan(path; config..., direct_io) do batches
                    graph = Vortex.cugraph(batches) do inputs
                        CUDA.@cuda threads=8 graph_add!(inputs, output)
                    end
                    for mode in (nothing, graph)
                        measured_batches!(batches, output, mode)
                        fill!(output, NaN32)
                        seekstart(batches)
                        first(batches) # Leave pending reads across a rewind.
                        @test measured_batches!(batches, output, mode) == (101, 0)
                        @test Array(output) == x[1, 1, :] + y[1, :]
                    end
                    seekstart(batches)
                    first(batches) # Close with the rest of the window outstanding.
                end
            end
            # Simulate loss of data after planning. Never expose stale bytes.
            Vortex.cuscan(path; config...) do batches
                open(path, "w") do file
                    truncate(file, 0)
                end
                @test_throws Vortex.VortexError first(batches)
                @test_throws Vortex.VortexError first(batches)
            end
        end
    end
end

function copy_tensor!(batch, output, offset)
    i = (CUDA.blockIdx().x - 1) * CUDA.blockDim().x + CUDA.threadIdx().x
    if i <= length(batch)
        @inbounds output[offset + i] = batch[i]
    end
    return nothing
end

if haskey(ENV, "VORTEX_TEST_URING_DIR")
    include("tensor_writer.jl")
    include("tensor_stream.jl")
    @testset "direct CUDA write policy" begin
        mktempdir(ENV["VORTEX_TEST_URING_DIR"]) do dir
            path = joinpath(dir, "test.vortex")
            data = (x = CUDA.CuArray(fill(UInt16(7), 2048, 8)),)
            @test_throws ArgumentError Vortex.cuwriter(identity, path, data; gds = true, pipeline = true)
            @test_throws ArgumentError Vortex.cuwriter(identity, path, data; gds = true, direct_io = false)
            if get(ENV, "VORTEX_TEST_GDS_WRITE", "") == "unsupported"
                @test_throws Vortex.VortexError Vortex.cuwriter(path, data; gds = true) do w
                    Vortex.write(w, data)
                end
                @test !isfile(path)
            end
        end
    end
    @testset "pipelined CUDA recording" begin
        mktempdir(ENV["VORTEX_TEST_URING_DIR"]) do dir
            x = reshape(UInt16.(1:54), 2, 3, 9)
            t = reshape(Int64.(1:9), 1, 9)
            batch = (x = CUDA.CuArray(x[:, :, 1:2]), t = CUDA.CuArray(t[:, 1:2]))
            Vortex.cuwriter(dir, batch; pipeline = true, rows_per_file = 4, block_rows = 2,
                            io_depth = 3, bit_width = (; x = 6)) do w
                check_writes(w, batch)
                @test (CUDA.@allocated Vortex.write(w, batch)) == 0
                Vortex.finish!(w, (x = CUDA.CuArray(x[:, :, 9:9]), t = CUDA.CuArray(t[:, 9:9])))
            end
            for (i, file) in enumerate(readdir(dir; join = true))
                ids = i == 1 ? [1, 2, 1, 2] : [1, 2, 9]
                Vortex.cuscan(file; select = (:x, :t)) do batches
                    data = collect(batches)
                    @test cat((Array(b.x) for b in data)...; dims = 3) == x[:, :, ids]
                    @test hcat((Array(b.t) for b in data)...) == t[:, ids]
                end
            end
        end
    end
    @testset "CUDA tensor stream" begin
        test_tensor_stream(Vortex.cuwriter, CUDA.CuArray) do file, frames, stamps
            Vortex.cuscan(file; select = (:frames, :stamps)) do batches
                data = collect(batches)
                @test cat((Array(b.frames) for b in data)...; dims = 3) == frames
                @test hcat((Array(b.stamps) for b in data)...) == stamps
            end
        end
        mktempdir(ENV["VORTEX_TEST_URING_DIR"]) do dir
            frames = CUDA.CuArray(fill(UInt16(128), 3, 2))
            @test_throws ArgumentError Vortex.cuwriter(
                dir, (; frames); bit_width = 7, rows_per_file = 2, block_rows = 2) do w
                Vortex.write(w, frames)
            end
            @test isempty(readdir(dir))
        end
    end
    @testset "Registered CUDA tensor writes" begin
        test_tensor_files(Vortex.cuwriter, CUDA.CuArray) do path, x
            Vortex.cuscan(path; select = keys(x)) do batches
                check_tensors(batches, x, Array)
            end
        end
        mktempdir(ENV["VORTEX_TEST_URING_DIR"]) do dir
            path = joinpath(dir, "written.vortex")
            for (bits, direct_io) in ((1, false), (7, true), (15, true))
                x = rand(Xoshiro(99), UInt16(0):UInt16((1 << bits) - 1), 31, 33, 45)
                gpu = CUDA.CuArray(x)
                config = (; name = :images, bit_width = bits, block_rows = 8,
                           io_depth = 3, direct_io)
                closed = Vortex.cuwriter(path, size(x); config...) do w
                    check_writes(w, CUDA.zeros(UInt16, size(x)))
                    Vortex.write(w, gpu[:, :, 1:16])
                    Vortex.write(w, gpu[:, :, 17:end])
                    w
                end
                @test_throws ArgumentError Vortex.write(closed, gpu)
                chunks = Vortex.cuscan(collect, path; select = :images)
                @test cat(Array.(chunks)...; dims = 3) == x
                output = similar(gpu)
                Vortex.cuscan(path; select = :images, reuse = true, planned = true,
                              direct_io, io_depth = 2) do batches
                    offset = 0
                    for a in batches
                        Vortex.launch!(copy_tensor!, a, output, offset;
                                       threads = 256, blocks = cld(length(a), 256))
                        offset += length(a)
                    end
                end
                @test Array(output) == x
            end
            before = read(path)
            dims = (5, 9)
            CUDA.stream!(CUDA.per_thread_stream()) do
                @test_throws ArgumentError Vortex.cuwriter(identity, path, dims; bit_width = 7)
            end
            @test_throws ArgumentError Vortex.cuwriter(path, dims; bit_width = 7,
                                                       block_rows = 4) do w
                Vortex.write(w, CUDA.zeros(UInt16, 5, 4))
            end
            @test_throws ArgumentError Vortex.cuwriter(path, dims; bit_width = 7) do w
                Vortex.write(w, CUDA.fill(UInt16(128), dims))
            end
            @test read(path) == before
        end
    end
end

if haskey(ENV, "VORTEX_TEST_DMA_HEAP")
    isdefined(@__MODULE__, :HeapAllocation) || include("dma_heap.jl")
    @testset "CUDA DMA-BUF import" begin
        with_dma_buffer() do descriptor
            data = reshape(collect(UInt16(1):UInt16(120)), 5, 3, 8)
            fill_dma(descriptor, data)
            @test_throws Vortex.VortexError Vortex.cu_dmabuf(descriptor, UInt16, (4096, 2))
            if get(ENV, "VORTEX_TEST_CUDA_DMABUF", "") == "unsupported"
                @test_throws "CUDA_ERROR_NOT_SUPPORTED" Vortex.cu_dmabuf(
                    descriptor, UInt16, size(data))
            else
                frames = Vortex.cu_dmabuf(descriptor, UInt16, size(data))
                @test Array(frames) == data
                retained = view(frames, :, :, 2:4)
                frames = nothing
                GC.gc()
                @test Array(retained) == data[:, :, 2:4]
            end
        end
    end
end

if haskey(ENV, "VORTEX_TEST_GDS_WRITE_DIR")
    @testset "direct cuFile writes" begin
        mktempdir(ENV["VORTEX_TEST_GDS_WRITE_DIR"]) do dir
            x = reshape(Float32.(1:65536), 32, 32, 64)
            y = reshape(UInt16.(1:1024), 16, 64)
            input = (x = CUDA.CuArray(x), y = CUDA.CuArray(y))
            Vortex.cuwriter(dir, input; gds = true, rows_per_file = 32, block_rows = 16,
                            bit_width = (; y = 11)) do w
                check_writes(w, input)
            end
            files = readdir(dir; join = true)
            @test length(files) == 4
            for (i, file) in enumerate(files)
                rows = isodd(i) ? (1:32) : (33:64)
                batches = Vortex.cuscan(collect, file; select = (:x, :y))
                @test cat((Array(b.x) for b in batches)...; dims = 3) == x[:, :, rows]
                @test hcat((Array(b.y) for b in batches)...) == y[:, rows]
            end
        end
    end
end

function count_window(plan)
    n = 0
    for image in plan
        n += size(image, 3)
    end
    return n
end

function check_device_window(plan)
    rows = count_window(plan)
    @test (@allocated count_window(plan)) == 0
    @test (CUDA.@allocated count_window(plan)) == 0
    return rows
end

if haskey(ENV, "VORTEX_TEST_URING_DIR")
    @testset "CUDA projection of a CPU-written feed" begin
        mktempdir(ENV["VORTEX_TEST_URING_DIR"]) do dir
            ds = VortexStreams.create(dir)
            camera = VortexStreams.create_table(ds, :camera; image = (UInt16, 32, 32), id = UInt32)
            x = rand(Xoshiro(12), UInt16(0):UInt16(127), 32, 32, 19)
            VortexStreams.record(camera; block_rows = 4, rows_per_file = 8, io_depth = 2,
                          bit_width = (; image = 7)) do w
                for start in 1:4:19
                    r = start:min(start + 3, 19)
                    Vortex.write(w, (timestamp = Int64.(r), image = x[:, :, r], id = UInt32.(r)))
                end
            end
            VortexStreams.timeline(camera) do t
                w = VortexStreams.window(t, 6, 19)
                counts = Int[]
                Vortex.cuscan(w; select = :image) do plan
                    push!(counts, check_device_window(plan))
                end
                @test counts == [3, 8, 2]
                dest = CUDA.zeros(UInt16, 32, 32, length(w))
                @test VortexStreams.curead!(dest, w, :image) === dest
                @test Array(dest) == x[:, :, 6:18]
                @test_throws ArgumentError VortexStreams.curead!(dest, w, :id)
            end
        end
    end
end
