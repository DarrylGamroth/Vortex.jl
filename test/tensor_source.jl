# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

function read_frames(path)
    return Vortex.scan(path) do batches
        cat((copy(Vortex.tensorview(batch.frames)) for batch in batches)...; dims = 3)
    end
end

function write_memfd(fd, data, offset)
    n = @ccall pwrite(fd::Cint, data::Ptr{UInt16}, sizeof(data)::Csize_t, offset::Int64)::Cssize_t
    @test n == sizeof(data)
end

@testset "memfd tensor slots" begin
    mktempdir(ENV["VORTEX_TEST_URING_DIR"]) do dir
        path = joinpath(dir, "frames.vortex")
        a = reshape(collect(UInt16(1):UInt16(120)), 5, 3, 8)
        b = reverse(a; dims = 3)
        offset = 8194
        len = offset + sizeof(a)
        fd = @ccall memfd_create("vortex-test"::Cstring, 0x03::Cuint)::Cint
        Base.systemerror("memfd_create", fd < 0)
        try
            write_memfd(fd, a, offset)
            @test_throws Vortex.VortexError Vortex.tensor_source(
                identity, fd, UInt16, size(a); kind = :memfd, offset)
            Vortex.tensor_source(fd, UInt16, size(a); kind = :memfd, offset,
                                 unsafe_allow_unsealed = true) do frames
                Vortex.tensorwriter(path, (; frames)) do w
                    check_writes(w, frames)
                end
                @test read_frames(path) == a
                @test (@ccall ftruncate(fd::Cint, (len - 2)::Int64)::Cint) == 0
                @test_throws Vortex.VortexError Vortex.tensorwriter(path, (; frames)) do w
                    Vortex.write(w, frames)
                end
                @test read_frames(path) == a
            end
            write_memfd(fd, a, offset)
            # F_ADD_SEALS, F_SEAL_SHRINK. The producer can still refill the slot.
            @test (@ccall fcntl(fd::Cint, 1033::Cint; 2::Cint)::Cint) == 0
            @test_throws ArgumentError Vortex.tensor_source(
                identity, fd, UInt16, size(a); kind = :memfd, offset = 1)
            @test_throws Vortex.VortexError Vortex.tensor_source(
                identity, fd, UInt16, size(a); kind = :memfd, offset = offset + 2)
            alias = @ccall dup(fd::Cint)::Cint
            Base.systemerror("dup", alias < 0)
            expired = Vortex.tensor_source(Base.RawFD(alias), UInt16, size(a);
                                           kind = :memfd, offset) do frames
                @test (@ccall close(alias::Cint)::Cint) == 0
                batch = (; frames, times = ones(Float64, 1, 8))
                Vortex.tensorwriter(path, batch; block_rows = 4, bit_width = (; frames = 7)) do w
                    check_writes(w, batch)
                end
                @test read_frames(path) == a
                Vortex.tensorwriter(path, (; frames); rows = 16, block_rows = 4) do w
                    Vortex.write(w, frames)
                    write_memfd(fd, b, offset)
                    Vortex.write(w, frames)
                end
                @test read_frames(path) == cat(a, b; dims = 3)
                return frames
            end
            @test_throws ArgumentError Vortex.tensorwriter(path, (; frames = a)) do w
                Vortex.write(w, expired)
            end
            # A regular memfd must never silently bypass DMA-BUF synchronization.
            @test_throws Vortex.VortexError Vortex.tensor_source(
                fd, UInt16, size(a); kind = :dmabuf, offset) do frames
                Vortex.tensorwriter(path, (; frames)) do w
                    Vortex.write(w, frames)
                end
            end
            @test read_frames(path) == cat(a, b; dims = 3)
        finally
            @test (@ccall close(fd::Cint)::Cint) == 0
        end
    end
end

if haskey(ENV, "VORTEX_TEST_DMA_HEAP")
    include("dma_heap.jl")
    @testset "Linux DMA-BUF tensor slots" begin
        mktempdir(ENV["VORTEX_TEST_URING_DIR"]) do dir
            path = joinpath(dir, "dma.vortex")
            data = reshape(collect(UInt16(1):UInt16(165)), 5, 3, 11)
            with_dma_buffer() do descriptor
                fill_dma(descriptor, data)
                Vortex.tensor_source(descriptor, UInt16, size(data); kind = :dmabuf) do frames
                    @test_throws Vortex.VortexError Vortex.tensorwriter(path, (; frames); bit_width = 4) do w
                        Vortex.write(w, frames)
                    end
                    @test !isfile(path)
                    Vortex.tensorwriter(path, (; frames); bit_width = 8, block_rows = 4) do w
                        check_writes(w, frames)
                    end
                    @test read_frames(path) == data
                    mktempdir(dir) do stream
                        Vortex.tensorwriter(stream, (; frames); rows_per_file = 11,
                                            block_rows = 11, bit_width = 8) do w
                            check_writes(w, frames)
                        end
                        files = readdir(stream; join = true)
                        @test length(files) == 2
                        @test all(file -> read_frames(file) == data, files)
                    end
                    fill_dma(descriptor, reverse(data; dims = 3))
                    Vortex.tensorwriter(path, (; frames); block_rows = 4) do w
                        check_writes(w, frames)
                    end
                    @test read_frames(path) == reverse(data; dims = 3)
                end
            end
        end
    end
end
