# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

# Linux dma-heap.h and dma-buf.h, using the asm-generic ioctl numbering.
struct HeapAllocation
    len::UInt64
    fd::UInt32
    flags::UInt32
    heap_flags::UInt64
end

function fill_dma(fd, data)
    p = @ccall mmap(C_NULL::Ptr{Cvoid}, sizeof(data)::Csize_t, 3::Cint, 1::Cint,
                    fd::Cint, 0::Int64)::Ptr{UInt16}
    Base.systemerror("mmap", p == Ptr{UInt16}(typemax(UInt)))
    try
        flags = Ref(UInt64(2)) # WRITE | START
        rc = @ccall ioctl(fd::Cint, 0x40086200::Culong; flags::Ref{UInt64})::Cint
        Base.systemerror("DMA-BUF start", rc != 0)
        try
            GC.@preserve data unsafe_copyto!(p, pointer(data), length(data))
        finally
            flags[] = 6 # WRITE | END
            rc = @ccall ioctl(fd::Cint, 0x40086200::Culong; flags::Ref{UInt64})::Cint
            Base.systemerror("DMA-BUF end", rc != 0)
        end
    finally
        @test (@ccall munmap(p::Ptr{UInt16}, sizeof(data)::Csize_t)::Cint) == 0
    end
end

function with_dma_buffer(f)
    req = Ref(HeapAllocation(4096, 0, 0x80002, 0)) # O_RDWR | O_CLOEXEC
    open(ENV["VORTEX_TEST_DMA_HEAP"]) do heap
        rc = @ccall ioctl(fd(heap)::Cint, 0xc0184800::Culong; req::Ref{HeapAllocation})::Cint
        Base.systemerror("DMA_HEAP_IOCTL_ALLOC", rc != 0)
    end
    descriptor = Cint(req[].fd)
    try
        return f(descriptor)
    finally
        @test (@ccall close(descriptor::Cint)::Cint) == 0
    end
end
