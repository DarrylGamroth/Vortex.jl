# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

function tensor_pass(batches)
    seekstart(batches)
    rows = 0
    total = 0
    for batch in batches
        data = Vortex.tensorview(batch.frames)
        rows += size(data, 3)
        total += data[1] + batch.id[1][1]
    end
    return rows, total
end

function check_tensor_pass(batches)
    result = tensor_pass(batches)
    bytes = @allocated tensor_pass(batches)
    return result, bytes
end

function tensor_stats!(dest, pixels)
    dest .= 0.5 .* pixels .+ 3
    return sum(Float64, pixels), sum(v -> abs2(Float64(v)), pixels), extrema(pixels)
end

function check_tensor_stats(pixels, reference)
    dest = Array{Float64}(undef, size(pixels))
    expected = similar(dest)
    @test tensor_stats!(dest, pixels) == tensor_stats!(expected, reference)
    @test dest == expected
    @test (@allocated tensor_stats!(dest, pixels)) == 0
end

@testset "Planned CPU tensor reads" begin
    mktempdir(ENV["VORTEX_TEST_URING_DIR"]) do dir
        path = joinpath(dir, "tensors.vortex")
        rng = Xoshiro(47)
        # More than 16 full tiles per thread, a partial tile and a short batch.
        frames = rand(rng, UInt16(0):UInt16(127), 127, 67, 83)
        id = reshape(Int32.(1:83), 1, 83)
        data = (; frames, id)
        Vortex.tensorwriter(path, data; block_rows = 13, bit_width = (frames = 7,)) do w
            Vortex.write(w, data)
        end
        total = sum(i -> Int(frames[1, 1, i]) + i, 1:13:83)
        for planned in (false, true)
            Vortex.scan(path; reuse = true, planned) do batches
                pixels = Vortex.tensorview(first(batches).frames)
                check_tensor_stats(pixels, frames[:, :, 1:size(pixels, 3)])
                @test_throws TaskFailedException fetch(@async sum(Float64, pixels))
                # A callback can invalidate the view between two element loads.
                @test_throws ArgumentError foldl(pixels; init = 0) do acc, v
                    seekstart(batches)
                    acc + v
                end
                @test_throws ArgumentError sum(Float64, pixels)
            end
        end
        Vortex.scan(path; reuse = true) do batches
            check_tensor_pass(batches)
            @test last(check_tensor_pass(batches)) == 0
        end
        for (direct_io, threads, io_depth) in ((false, 1, 1), (true, 4, 3))
            escaped = Vortex.scan(path; reuse = true, planned = true, select = (:id, :frames),
                                  direct_io, threads, io_depth) do batches
                @test Tables.schema(batches).names == (:id, :frames)
                pos = 0
                for batch in Tables.partitions(batches)
                    n = length(batch.id)
                    @test Vortex.tensorview(batch.frames) == frames[:, :, (pos + 1):(pos + n)]
                    @test Vortex.tensorview(batch.id) == id[:, (pos + 1):(pos + n)]
                    pos += n
                end
                @test pos == 83
                seekstart(batches)
                old = Vortex.tensorview(first(batches).frames)
                first(batches)
                @test_throws ArgumentError old[1]
                check_tensor_pass(batches)
                @test check_tensor_pass(batches) == ((83, total), 0)
                seekstart(batches)
                first(batches).id[1] # Close early with pending reads.
            end
            @test_throws ArgumentError escaped[1]
        end
        Vortex.scan(path; reuse = true, planned = true) do batches
            old = first(batches).frames
            seekstart(batches)
            @test_throws ArgumentError old[1]
            @test first(batches).frames[1] == frames[:, :, 1]
        end
        @test_throws ArgumentError Vortex.scan(first, path; planned = true)
        @test_throws ArgumentError Vortex.scan(first, path; reuse = true, planned = true, limit = 1)
        @test_throws ArgumentError Vortex.scan(first, path; reuse = true, planned = true, threads = 0)
        Vortex.scan(path; reuse = true, planned = true, select = :frames) do batches
            open(path, "w") do io
                truncate(io, 0)
            end
            @test_throws Vortex.VortexError first(batches)
            @test_throws Vortex.VortexError first(batches)
        end
        Vortex.write(path, (maybe = [Vortex.Tensor(ones(UInt16, 2, 2)), missing],))
        @test_throws Vortex.VortexError Vortex.scan(first, path; reuse = true, planned = true)
        Vortex.write(path, (plain = Int32[1, 2],))
        @test_throws Vortex.VortexError Vortex.scan(first, path; reuse = true, planned = true)
    end
end
