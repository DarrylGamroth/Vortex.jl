# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

function with_packer(f, session, err, enabled = true)
    enabled || return f(Handle(C_NULL))
    packer = checked(err, @ccall libvortex.vx_cuda_packer_new(
        session::Handle, err::ErrorRef)::Handle)
    try
        return f(packer)
    finally
        @ccall libvortex.vx_cuda_packer_free(packer::Handle)::Cvoid
    end
end

function pack_tensor!(packer, err, stream, packed, overflow, data, offset, n, ::Val{B}) where {B}
    GC.@preserve packed overflow data begin
        checked(err, @ccall libvortex.vx_cuda_pack(
            packer::Handle, UInt64(pointer(data, offset + 1))::UInt64,
            UInt64(pointer(packed))::UInt64, sizeof(packed)::Csize_t,
            UInt64(pointer(overflow))::UInt64, n::Csize_t, sizeof(eltype(data))::Csize_t,
            B::UInt8, stream::Driver.CUstream, err::ErrorRef)::Cint)
    end
    return nothing
end

struct Transfers
    stream::CUDA.CuStream
    events::Vector{CUDA.CuEvent}
    ready::Vector{Driver.CUevent}
    sources::Vector{UInt64}
    lengths::Vector{Csize_t}
end

function Transfers(n)
    events = [CUDA.CuEvent(Driver.EVENT_DISABLE_TIMING) for _ in 1:n]
    ready = [Base.unsafe_convert(Driver.CUevent, event) for event in events]
    return Transfers(CUDA.CuStream(), events, ready, zeros(UInt64, n), zeros(Csize_t, n))
end

struct WriteDevice{P}
    packer::Handle
    err::Base.RefValue{Handle}
    transfers::P
    gds::Bool
    stream::CUDA.CuStream
    context::CUDA.CuContext
    overflow::CuArray{UInt32,1,CUDA.DeviceMemory}
    flag::Vector{UInt32}
end

function Vortex.write_scratch(::WriteDevice, T, bits, n)
    bits == 0 && return nothing
    words = Base.checked_mul(cld(n, 1024), bits * (128 ÷ sizeof(T)))
    return CuArray{T,1,CUDA.DeviceMemory}(undef, words)
end

function Vortex.open_output(::WriteDevice, session, path, schema, rows, n, widths,
                            depth, direct, err)
    return GC.@preserve path checked(err, @ccall libvortex.vx_cuda_tensor_writer_open_columns(
        session::Handle, View(path)::View, schema::Handle, rows::Csize_t, n::Csize_t,
        widths::Ptr{UInt8}, length(widths)::Csize_t, depth::Csize_t, direct::Bool,
        err::ErrorRef)::Handle)
end

function Vortex.open_stream(::WriteDevice, session, dir, schema, rows, n, widths,
                            depth, direct, sync, err)
    return GC.@preserve dir checked(err, @ccall libvortex.vx_cuda_tensor_stream_open(
        session::Handle, View(dir)::View, schema::Handle, rows::Csize_t, n::Csize_t,
        widths::Ptr{UInt8}, length(widths)::Csize_t, depth::Csize_t, direct::Bool,
        sync::Bool, err::ErrorRef)::Handle)
end

function Vortex.configure_output(d::WriteDevice, w)
    if d.gds
        checked(w.err, @ccall libvortex.vx_cuda_tensor_writer_gds(
            w.handle::Handle, w.err::ErrorRef)::Cint)
    end
    return nothing
end

function Vortex.commit_block(::WriteDevice, w)
    checked(w.err, @ccall libvortex.vx_cuda_tensor_stream_commit(
        w.handle::Handle, w.err::ErrorRef)::Cint)
end

function Vortex.close_output(d::WriteDevice, handle)
    CUDA.context!(d.context) do
        @ccall libvortex.vx_cuda_tensor_writer_free(handle::Handle)::Cvoid
    end
end

function Vortex.finish_output(::WriteDevice, w)
    checked(w.err, @ccall libvortex.vx_cuda_tensor_writer_finish(
        w.handle::Handle, w.sync::Bool, w.err::ErrorRef)::Cint)
end

function Vortex.check_input(d::WriteDevice, x)
    x isa CuArray || throw(ArgumentError("expected a dense CuArray"))
    CUDA.stream() == d.stream && CUDA.context() == CUDA.context(x) == d.context ||
        throw(ArgumentError("use the opening CUDA device and stream"))
    Driver.in_capture(d.stream) && throw(ArgumentError("cannot capture tensor writes"))
end

function prepare_transfer(d, c::Vortex.WriteColumn{T,N,B}, x, start, rows) where {T,N,B}
    n = rows * c.width
    offset = start * c.width
    if B == 0
        return UInt64(pointer(x, offset + 1)), n * sizeof(T)
    end
    tiles = cld(n, 1024)
    pack_tensor!(d.packer, d.err, d.stream, c.scratch, d.overflow, x, offset, n, c.bits)
    return UInt64(pointer(c.scratch)), tiles * 128 * B
end

function Vortex.submit_column(d::WriteDevice, w, c, x, start, rows)
    GC.@preserve w x begin
        src, bytes = prepare_transfer(d, c, x, start, rows)
        try
            checked(w.err, @ccall libvortex.vx_cuda_tensor_writer_push(
                w.handle::Handle, src::UInt64, bytes::Csize_t,
                d.stream::Driver.CUstream, w.err::ErrorRef)::Cint)
        catch
            retire_failed_transfer(w, x, d.stream)
            rethrow()
        end
    end
end

function record_transfer!(d, i, column, input, start, n)
    group = d.transfers
    src, bytes = prepare_transfer(d, column, input, start, n)
    group.sources[i] = src
    group.lengths[i] = bytes
    Driver.cuEventRecord(group.events[i], d.stream)
    return nothing
end

# Keep the column indices literal for heterogeneous packed and raw inputs.
@generated function prepare_group!(d, columns::Tuple, inputs, start, n)
    calls = [:(record_transfer!(d, $i, columns[$i], inputs[$i], start, n))
             for i in 1:fieldcount(columns)]
    return Expr(:block, calls..., nothing)
end

# An unresolved driver fence is exceptional. Keep imported memory, event
# owners and producer scratch rooted for the lifetime of the process.
const unresolved_transfers = Any[]
const transfer_lock = ReentrantLock()

@noinline function retire_failed_transfer(w, inputs, stream)
    try
        Driver.cuStreamSynchronize(stream)
    catch
        lock(transfer_lock) do
            push!(unresolved_transfers, (w, inputs))
        end
        rethrow()
    end
end

function Vortex.submit_block(d::WriteDevice{Transfers}, w, inputs, start, n)
    group = d.transfers
    GC.@preserve w inputs begin
        try
            prepare_group!(d, w.columns, inputs, start, n)
            checked(w.err, @ccall libvortex.vx_cuda_tensor_writer_group(
                w.handle::Handle, group.sources::Ptr{UInt64}, group.lengths::Ptr{Csize_t},
                group.ready::Ptr{Driver.CUevent}, length(group.ready)::Csize_t,
                group.stream::Driver.CUstream, w.err::ErrorRef)::Cint)
        catch
            retire_failed_transfer(w, inputs, group.stream)
            rethrow()
        end
    end
end

function Vortex.check_overflow(d::WriteDevice, columns)
    # The writer creates a packer exactly when a column has a nonzero bit width.
    d.packer == C_NULL && return
    GC.@preserve d Driver.cuMemcpyDtoH_v2(pointer(d.flag), pointer(d.overflow), sizeof(UInt32))
    iszero(only(d.flag)) || throw(ArgumentError("tensor value exceeds planned bit width"))
end

function Vortex.cuwriter(f, path::AbstractString, examples::NamedTuple;
                         pipeline::Bool = false, gds::Bool = false, kwargs...)
    gds && (pipeline || !get(kwargs, :direct_io, true)) &&
        throw(ArgumentError("GDS requires direct_io=true and pipeline=false"))
    require_cuda()
    stream = CUDA.stream()
    stream in (CUDA.default_stream(), CUDA.per_thread_stream(), CUDA.legacy_stream()) &&
        throw(ArgumentError("tensor writes require a CUDA.jl task stream"))
    Driver.in_capture(stream) && throw(ArgumentError("cannot capture tensor writes"))
    overflow = CuArray{UInt32,1,CUDA.DeviceMemory}(undef, 1)
    fill!(overflow, 0)
    transfers = pipeline ? Transfers(length(examples)) : nothing
    widths = get(kwargs, :bit_width, (;))
    packed = widths isa NamedTuple ? any(!iszero, widths) : !iszero(widths)
    return with_cuda() do session, err
        with_packer(session, err, packed) do packer
            device = WriteDevice(packer, err, transfers, gds, stream, CUDA.context(),
                                 overflow, zeros(UInt32, 1))
            return Vortex.with_writer(f, g -> g(session, err), device, path, examples; kwargs...)
        end
    end
end

function Vortex.cuwriter(f, path::AbstractString, dims::NTuple{N,Int};
                         name::Symbol = :frames, element_type::Type = UInt16,
                         kwargs...) where {N}
    N >= 2 && all(>(0), dims) || throw(ArgumentError("expected positive tensor dimensions"))
    example = Array{element_type}(undef, Base.front(dims)..., 0)
    return Vortex.cuwriter(f, path, NamedTuple{(name,)}((example,)); rows = last(dims),
                           kwargs...)
end

function Vortex.cu_dmabuf(fd::Union{Integer,Base.RawFD}, ::Type{T}, dims::NTuple{N,Int};
                          offset::Integer = 0) where {T,N}
    Sys.islinux() || throw(ArgumentError("DMA-BUF requires Linux"))
    require_cuda()
    descriptor, bytes = Vortex.source_range(fd, T, dims, offset)
    device = CUDA.device()
    ctx = CUDA.context()
    ctx == CUDA.context(device) || throw(ArgumentError("use the primary CUDA context"))
    Driver.in_capture(CUDA.stream()) && throw(ArgumentError("cannot import during capture"))
    address = Ref{UInt64}(0)
    err = ErrorRef(C_NULL)
    owner = checked(err, @ccall libvortex.vx_cuda_dmabuf_import(
        CUDA.deviceid(device)::Csize_t, descriptor::Cint, offset::Csize_t, bytes::Csize_t,
        address::Ref{UInt64}, err::ErrorRef)::Handle)
    attached = false
    try
        data = unsafe_wrap(CuArray{T,N,CUDA.DeviceMemory}, CuPtr{T}(address[]), dims;
                           own = false, ctx)
        # Dense views and reshapes retain the same CUDA.jl managed storage.
        CUDA.CUDACore.resource_finalizer(data.data[]) do storage
            CUDA.context!(ctx) do
                CUDA.synchronize(storage)
                @ccall libvortex.vx_cuda_dmabuf_free(owner::Handle)::Cvoid
            end
        end
        attached = true
        return data
    finally
        if !attached
            @ccall libvortex.vx_cuda_dmabuf_free(owner::Handle)::Cvoid
        end
    end
end

function Vortex.prepare_tail(::WriteDevice, w, rows)
    checked(w.err, @ccall libvortex.vx_cuda_tensor_stream_tail(
        w.handle::Handle, rows::Csize_t, w.err::ErrorRef)::Cint)
end
