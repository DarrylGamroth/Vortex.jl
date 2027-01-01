# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

function test_tensor_stream(read_file, writer, upload)
    options = (; rows_per_file = 4, block_rows = 2, io_depth = 1, bit_width = (; frames = 7))
    frames = reshape(collect(UInt16(1):UInt16(36)), 2, 3, 6)
    stamps = reshape(collect(Int64(1):Int64(6)), 1, 6)
    batch = map(upload, (; frames, stamps))
    for n in (1, 2, 3, 4, 5)
        mktempdir(ENV["VORTEX_TEST_URING_DIR"]) do dir
            writer(dir, batch; options...) do w
                full = n - n % 2
                if full > 0
                    Vortex.write(w, (; frames = upload(frames[:, :, 1:full]),
                                      stamps = upload(stamps[:, 1:full])))
                end
                if isodd(n)
                    tail = (; frames = upload(frames[:, :, n:n]), stamps = upload(stamps[:, n:n]))
                    @test Vortex.finish!(w, tail) == 1
                    @test_throws ArgumentError Vortex.write(w, batch)
                end
            end
            files = readdir(dir; join = true)
            @test length(files) == cld(n, 4)
            for (i, file) in enumerate(files)
                rows = (4i - 3):min(4i, n)
                read_file(file, frames[:, :, rows], stamps[:, rows])
            end
        end
    end
    mktempdir(ENV["VORTEX_TEST_URING_DIR"]) do dir
        # Cross a file boundary within each write. Force slot reuse between columns.
        result = writer(dir, batch; options...) do w
            check_writes(w, batch)
            @test length(filter(endswith(".vortex"), readdir(dir))) == 3
            return Vortex.write(w, batch)
        end
        @test result == 6
        files = readdir(dir; join = true)
        @test basename.(files) == [lpad(i, 20, '0') * ".vortex" for i in 0:4]
        for (i, file) in enumerate(files)
            rows = (4i - 3):min(4i, 18)
            indices = mod1.(rows, 6)
            read_file(file, frames[:, :, indices], stamps[:, indices])
        end
        before = read(first(files))
        @test_throws Vortex.VortexError writer(dir, batch; options...) do _
            error("collision must be detected before acquisition")
        end
        @test read(first(files)) == before
        @test readdir(dir; join = true) == files
    end
    mktempdir(ENV["VORTEX_TEST_URING_DIR"]) do dir
        writer(identity, dir, batch; options...)
        @test isempty(readdir(dir))
        @test_throws ArgumentError writer(identity, dir, batch; options..., rows_per_file = 5)
        @test_throws ArgumentError writer(identity, dir, batch; options..., rows = 6)
        @test_throws ErrorException writer(dir, batch; options..., direct_io = false) do w
            Vortex.write(w, batch)
            error("stop after one complete and one partial file")
        end
        read_file(only(readdir(dir; join = true)), frames[:, :, 1:4], stamps[:, 1:4])
    end
end
