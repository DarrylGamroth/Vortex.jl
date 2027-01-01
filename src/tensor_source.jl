# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

# This is deliberately not an AbstractArray. Access to the bytes is only
# valid inside the native writer's synchronized read of a block.
mutable struct TensorSource{T,N}
    handle::Handle
    const dims::NTuple{N,Int}
    const task::Task
end

Base.size(x::TensorSource) = x.dims
Base.ndims(::TensorSource{T,N}) where {T,N} = N
Base.eltype(::TensorSource{T}) where {T} = T
Base.deepcopy_internal(::TensorSource, ::IdDict) =
    throw(ArgumentError("cannot copy a tensor source"))

function source_range(fd, ::Type{T}, dims::NTuple{N,Int}, offset) where {T,N}
    T in PRIMITIVES || throw(ArgumentError("expected primitive numeric tensors"))
    N >= 2 && all(>(0), dims) || throw(ArgumentError("expected positive dimensions and rows"))
    offset >= 0 && iszero(offset % sizeof(T)) || throw(ArgumentError("invalid byte offset"))
    bytes = foldl(Base.checked_mul, dims; init = sizeof(T))
    descriptor = fd isa Base.RawFD ? reinterpret(Cint, fd) : Cint(fd)
    return descriptor, bytes
end

"""
    tensor_source(f, fd, T, dims; kind, offset = 0, unsafe_allow_unsealed = false)

Borrow a Linux file descriptor and map a dense batch of primitive elements
for [`tensorwriter`](@ref). Choose `kind = :memfd` or `kind = :dmabuf`.
The byte offset must be element aligned. Dimensions follow Julia storage
order, with samples on the last axis. Use the source only on the opening
task, inside the do block. The original descriptor remains yours.

Hand off a ready slot, wait for any explicit fences and keep the bytes
unchanged until `Vortex.write` returns. Never truncate the backing object
while mapped. Memfd requires `F_SEAL_SHRINK` by default. Use
`unsafe_allow_unsealed = true` only if every descriptor holder guarantees
that the file cannot shrink during access. A concurrent truncation can
crash the process. DMA-BUF requires a CPU-readable linear mapping and implicit
fence and cache synchronization support. A successful write releases the
slot for reuse even if disk writes are still pending.
"""
function tensor_source(f, fd::Union{Integer,Base.RawFD}, ::Type{T}, dims::NTuple{N,Int};
                       kind::Symbol, offset::Integer = 0,
                       unsafe_allow_unsealed::Bool = false) where {T,N}
    Sys.islinux() || throw(ArgumentError("tensor sources require Linux"))
    require_stream()
    kind in (:memfd, :dmabuf) || throw(ArgumentError("expected :memfd or :dmabuf"))
    descriptor, bytes = source_range(fd, T, dims, offset)
    err = ErrorRef(C_NULL)
    handle = checked(err, @ccall libvortex.vx_tensor_source_open(
        descriptor::Cint, offset::Csize_t, bytes::Csize_t, (kind === :dmabuf)::Bool,
        unsafe_allow_unsealed::Bool, err::ErrorRef)::Handle)
    try
        source = TensorSource{T,N}(handle, dims, current_task())
        try
            return f(source)
        finally
            source.handle = C_NULL
        end
    finally
        @ccall libvortex.vx_tensor_source_free(handle::Handle)::Cvoid
    end
end

function check_input(::Nothing, x::TensorSource)
    current_task() === x.task || throw(ArgumentError("use the task that opened the source"))
    x.handle != C_NULL || throw(ArgumentError("closed tensor source"))
    return nothing
end

function submit_column(::Nothing, w, c, x::TensorSource{T}, start, rows) where {T}
    stride = sizeof(T) * c.width
    checked(w.err, @ccall libvortex.vx_tensor_writer_push_source(
        w.handle::Handle, x.handle::Handle, (start * stride)::Csize_t,
        (rows * stride)::Csize_t, w.err::ErrorRef)::Cint)
end

"""
    cu_dmabuf(fd, T, dims; offset = 0)

Import a linear Linux DMA-BUF as a `CuArray` on the current primary CUDA
context. Requires CUDA.jl, the CUDA FFI and native DMABUF_FD support.
The mapping lives with the array and its views. The caller keeps the fd.
Wait for the producer's fences before GPU access and complete GPU work
before recycling a slot. No host fallback is attempted.
"""
function cu_dmabuf end
