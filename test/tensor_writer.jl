# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

using Random: Xoshiro

function check_writes(w, data)
    Vortex.write(w, data)
    @test (@allocated Vortex.write(w, data)) == 0
end

function mixed_tensors()
    rng = Xoshiro(41)
    return (pixels = rand(rng, UInt16(0):UInt16(127), 31, 33, 47),
            codes = rand(rng, UInt8(0):UInt8(3), 95, 47),
            ids = rand(rng, UInt32, 141, 47) .>> 3,
            wide = rand(rng, UInt64, 131, 47) .>> 1,
            scores = rand(rng, Float32, 3, 47), counts = rand(rng, Int64, 1, 47))
end

function raw_tensors()
    rng = Xoshiro(35)
    return (samples = rand(rng, Int8, 17, 47), levels = rand(rng, Int16, 4, 47),
            shifts = rand(rng, Int32, 2, 47), times = rand(rng, Float64, 19, 47),
            weights = repeat(Float16[-0.0, NaN, Inf, -Inf], 1, 47))
end

function check_tensors(batches, x, materialize)
    pos = 0
    for batch in batches
        arrays = map(materialize, batch)
        n = last(size(first(arrays)))
        for name in keys(x)
            expected = selectdim(x[name], ndims(x[name]), (pos + 1):(pos + n))
            @test isequal(arrays[name], expected)
        end
        pos += n
    end
    @test pos == 47
end

function test_tensor_files(read_file, write_file, upload)
    mktempdir(ENV["VORTEX_TEST_URING_DIR"]) do dir
        path = joinpath(dir, "mixed.vortex")
        widths = (pixels = 7, codes = 2, ids = 29, wide = 63)
        for (x, bits, direct_io) in ((mixed_tensors(), widths, true), (raw_tensors(), (;), false))
            batch = map(upload, x)
            write_file(path, batch; block_rows = 8, io_depth = 3, bit_width = bits, direct_io) do w
                @test_throws ArgumentError Vortex.write(w, first(batch))
                reordered = NamedTuple{reverse(keys(batch))}(reverse(values(batch)))
                @test_throws ArgumentError Vortex.write(w, reordered)
                check_writes(w, batch)
            end
            read_file(path, x)
        end
        # Exercise Julia's long-tuple fallback boundary with mixed element types.
        names = ntuple(i -> Symbol(:field, i), 40)
        wide = NamedTuple{names}(ntuple(40) do i
            upload(ones(isodd(i) ? UInt8 : Float32, 10, 16))
        end)
        write_file(path, wide; block_rows = 8, io_depth = 3) do w
            check_writes(w, wide)
        end
        before = read(path)
        batch = map(upload, mixed_tensors())
        @test_throws ArgumentError write_file(identity, path, batch; bit_width = (scores = 4,))
        @test_throws ArgumentError write_file(identity, path, batch; bit_width = (ids = 32,))
        @test_throws ArgumentError write_file(identity, path, batch; bit_width = (absent = 1,))
        @test_throws ArgumentError write_file(path, batch; block_rows = 8) do w
            Vortex.write(w, merge(batch, (; counts = upload(zeros(Int64, 2, 47)))))
        end
        @test read(path) == before
    end
end
