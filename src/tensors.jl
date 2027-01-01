# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

struct TensorInfo
    element::Cint
    ndim::Csize_t
    shape::Ptr{Csize_t}
    permutation::Ptr{Csize_t}
end

"""
    Tensor(array)

A single fixed-shape tensor. The logical dimensions are part of the column schema.
Use [`tensors`](@ref) to store a dense batch with the sample axis last.
"""
struct Tensor{T,N,Shape,Axes,A<:AbstractVector{T}} <: AbstractArray{T,N}
    data::A
    start::Int
end

function tensor_type(dtype)
    info = Ref{TensorInfo}()
    ok = @ccall libvortex.vx_dtype_tensor_info(dtype::Handle, info::Ref{TensorInfo})::Bool
    ok || return Any
    return tensor_type(info[])
end

function tensor_type(meta::TensorInfo)
    T = PRIMITIVES[meta.element + 1]
    n = Int(meta.ndim)
    shape = ntuple(i -> Int(unsafe_load(meta.shape, i)), n)
    # Vortex maps logical to zero-based row-major axes. Julia counts from
    # the fastest-varying axis, so a Julia-native tensor has axes (1, 2, ...).
    axes = ntuple(n) do i
        p = meta.permutation == C_NULL ? i - 1 : Int(unsafe_load(meta.permutation, i))
        n - p
    end
    return Tensor{T,n,shape,axes,VortexArray{T}}
end

function tensor_row_type(data, shape)
    T = eltype(data)
    T in PRIMITIVES || throw(ArgumentError("expected primitive numeric tensor elements"))
    all(d -> d <= typemax(UInt32), shape) &&
        foldl(Base.checked_mul, shape; init = 1) <= typemax(UInt32) ||
        throw(ArgumentError("tensor dimensions and element count must fit UInt32"))
    n = length(shape)
    return Tensor{T,n,shape,ntuple(identity, n),typeof(data)}
end

function Tensor(array::AbstractArray)
    Base.require_one_based_indexing(array)
    data = vec(array)
    return tensor_row_type(data, size(array))(data, 0)
end

Base.size(::Tensor{T,N,S}) where {T,N,S} = S
function Base.getindex(x::Tensor{T,N,S,Axes}, I::Vararg{Int,N}) where {T,N,S,Axes}
    @boundscheck checkbounds(x, I...)
    offset = x.start
    for i in 1:N
        stride = 1
        for j in 1:N
            Axes[j] < Axes[i] && (stride *= S[j])
        end
        offset += (I[i] - 1) * stride
    end
    return x.data[offset + 1]
end

struct Tensors{R,A} <: AbstractVector{R}
    data::A
    len::Int
end
Base.size(x::Tensors) = (x.len,)
Base.IndexStyle(::Type{<:Tensors}) = IndexLinear()
function Base.getindex(x::Tensors{R}, i::Int) where {T,N,S,R<:Tensor{T,N,S}}
    @boundscheck checkbounds(x, i)
    return R(x.data, (i - 1) * prod(S))
end

"""
    tensors(array)

A Tables.jl column of native Vortex fixed-shape tensors. The last axis indexes
samples and all preceding dimensions are stored in the file, in logical order.
"""
function tensors(array::AbstractArray)
    Base.require_one_based_indexing(array)
    ndims(array) >= 1 || throw(ArgumentError("expected a final sample axis"))
    data = vec(array)
    R = tensor_row_type(data, Base.front(size(array)))
    return Tensors{R,typeof(data)}(data, last(size(array)))
end

function child_arrays(::Type{<:Tensor{T}}, values, err) where {T}
    storage = NativeArray(checked(err, @ccall libvortex.vx_array_extension_storage(
        values::Handle, err::ErrorRef)::Handle))
    # The storage is a fixed-size list, possibly encoded. Keep its elements lazy.
    return decoded(VortexArray{native_type(storage)}(storage)).children::VortexArray{T}
end

function value(::Type{R}, d, i) where {T,N,S,R<:Tensor{T,N,S}}
    return R(d.children, i * prod(S))
end

function owned_type(::Type{<:Tensor{T,N,S}}) where {T,N,S}
    return Tensor{T,N,S,ntuple(identity, N),Vector{T}}
end

function Base.convert(::Type{R}, x::Tensor{T,N,S,Axes,VortexArray{T}}) where
        {T,N,S,Axes,B,R<:Tensor{T,N,S,B,Vector{T}}}
    return R(vec(collect(x)), 0)
end

"""
    tensorview(column)

View a scanned non-nullable tensor column as a read-only batch. Uses the stored
shape and axis order without copying the element buffer.
"""
function tensorview(column::VortexArray{R}) where {T,R<:Tensor{T}}
    data = decoded(column).children::VortexArray{T}
    return tensor_batch(R, data, length(column))
end

function tensor_batch(::Type{<:Tensor{T,N,S,Axes}}, data, rows) where {T,N,S,Axes}
    if Axes == ntuple(identity, N)
        return reshape(data, S..., rows)
    end
    physical = ntuple(i -> S[findfirst(==(i), Axes)], N)
    return PermutedDimsArray(reshape(data, physical..., rows), (Axes..., N + 1))
end

function encode_values(session, column, ::Type{<:Tensor{T,N,S}}, validity, err) where {T,N,S}
    width = prod(S)
    if column isa Tensors
        flat = column.data
    else
        flat = T[]
        sizehint!(flat, Base.checked_mul(length(column), width))
        for x in column
            if ismissing(x)
                append!(flat, Iterators.repeated(zero(T), width))
            else
                append!(flat, vec(x))
            end
        end
    end
    storage = fixed_list_array(session, flat, T, width, length(column), validity, err)
    code = findfirst(==(T), PRIMITIVES) - 1
    shape = Csize_t[S...]
    perm = Csize_t[N-i for i in 1:N]
    dtype = checked(err, @ccall libvortex.vx_dtype_new_tensor(
        code::Cint, N::Csize_t, shape::Ptr{Csize_t}, perm::Ptr{Csize_t},
        (validity.kind != 0)::Bool, err::ErrorRef)::Handle)
    try
        return NativeArray(checked(err, @ccall libvortex.vx_array_new_extension(
            dtype::Handle, storage::Handle, err::ErrorRef)::Handle))
    finally
        @ccall libvortex.vx_dtype_free(dtype::Handle)::Cvoid
    end
end

"""
    cuscan(f, path; select, batch_rows = 0, direct_io = false, gds = false,
           prefetch = true, reuse = false, planned = false, io_depth = 0)

Stream non-nullable tensor columns on the active CUDA.jl device. A single name
returns a GPU array per batch. A tuple or vector of names returns a named tuple
of row-aligned arrays in selection order. Use the CUDA-enabled Vortex library
and iterate inside the do block on the opening device. Treat the arrays as
read-only. By default they may outlive the scan. Zero batch rows preserves
block boundaries.

With `reuse = true` the iterator lends a device tensor until the next pull or
the end of the do block. Use [`launch!`](@ref) on the opening CUDA.jl task
stream or [`replay!`](@ref) with a captured consumer. Two slots retire the
native buffers after the last submitted read. Do not retain borrowed tensors.
`seekstart(batches)` drains pending work and reopens the file in the same
session. Keep the file and projected schema unchanged.

By default a native worker reads and decodes one batch ahead. CUDA.jl's current
stream waits on a CUDA event for all columns, so computation can overlap the
next decode. Special default and per-thread streams wait on the host instead.
Set `prefetch = false` to read on demand and wait for each decode on the host.

Set `planned = true, reuse = true` for repeated scans of an immutable local
CUDA-flat file. Opening resolves all batch ranges and reserves pinned staging,
device buffers and events. Each pass reads the payloads again. `seekstart`
reuses the open file and plan. A positive `io_depth` queues that many batches
through Linux io_uring using registered CUDA-pinned host buffers. Zero uses
blocking reads. With `prefetch = true`, GPU copies and decoding can
overlap the preceding consumer. Supported storage is nonempty primitive or
unpatched, globally bit-packed data. Unsupported encodings and GDS raise an error.

On Linux, `direct_io` bypasses the page cache for data reads. `gds` requires
GPUDirect Storage for data segments and implies direct I/O. Metadata stays on
the host. An unavailable GDS path raises an error.
"""
function cuscan end

"""
    cuwrite(path, table; block_rows = 0)

Write a CUDA-readable Vortex file using the host writer. Requires CUDA.jl and
the CUDA-enabled library. Zero selects Vortex's default block size.
"""
function cuwrite end

"""
    cutensor(column)

Upload a non-nullable tensor column from a CPU scan to the current CUDA.jl
device in one bulk transfer. The last dimension indexes samples.
"""
function cutensor end

"""
    launch!(kernel, batch, args...; threads = 1, blocks = 1, shmem = 0)

Submit `kernel(batch, args...)` on the CUDA.jl task stream that opened
`cuscan(...; reuse = true)`. The first kernel argument is a read-only device
array or a named tuple of them. Do not retain its pointers. Only the first
argument can contain borrowed tensors.
"""
function launch! end

"""
    cugraph(f, batches)

Capture the GPU operations submitted by `f(inputs)` once for a reusable CUDA
scan. Within each kernel, read `inputs[1].batch` and `inputs[1].offset` for
the current tensor batch and the number of preceding rows in this replay.
Launch dimensions are fixed. Check actual batch bounds in the kernel.
Use preallocated outputs and CUDA Graph compatible operations. Host code
in the do block runs only at capture time.
"""
function cugraph end

"""
    replay!(graph, batches)

Run the captured CUDA graph once per remaining batch. Return the total number
of rows after all launches finish. Reuse the graph only on the capturing task
and stream with matching projected tensor types, shapes and column names.
Ensure captured outputs are large enough for the scan.
"""
function replay! end

"""
    cuwriter(f, path, examples::NamedTuple; rows, rows_per_file, bit_width = (;),
             block_rows = 32, io_depth = 8, direct_io = true, sync = true,
             pipeline = false, gds = false)
    cuwriter(f, path, dims; name = :frames, element_type = UInt16, kwargs...)

Plan a Linux CUDA-flat file for fixed-shape primitive tensor columns.
As with [`tensorwriter`](@ref), the final axis counts samples. Specify
`rows` for a longer file or use the example batch size. Use per-column
unsigned packing widths such as `bit_width = (frames = 7,)` or omit for
raw storage. The dimensions form describes a single column.

Use `pipeline = true` to group column transfers on a dedicated stream.
Alternatively `gds = true` requires direct device writes through cuFile
with all host fallback disabled. It uses an extra GPU segment for assembly.
The default path downloads each column into a registered host slot.

Inside the do block, call `Vortex.write(writer, batch)` with a named tuple
of dense CuArrays on the opening task, device and stream. A single column
also accepts a bare CuArray. Supply whole blocks except at the end.

For continuous acquisition use the named tuple form with `rows_per_file`
and an existing directory. Submit whole blocks. Files rotate automatically
and a normal return publishes the last nonempty file. See [`tensorwriter`](@ref).

For a single file each completed pass drains io_uring writes, optionally syncs the
file and rewinds the plan. Only the last complete pass is published when
the callback returns successfully. Incomplete passes and encoding errors
discard the private file. Directory durability is up to the caller.
"""
function cuwriter end
