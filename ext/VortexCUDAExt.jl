# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

module VortexCUDAExt

import CUDA
import Vortex
using CUDA: CuArray, CuPtr
using Vortex: ErrorRef, Handle, Tensor, TensorInfo, View, VortexArray, VortexError,
              checked, decoded, libvortex

# Mirror vortex_cuda.h. Use the same library for the entire operation, including
# the session, error handles and any arrays passed to the writer.
struct ScanOptions
    flags::UInt32
    batch_rows::Csize_t
end

struct DeviceBatch
    data::UInt64
    nbytes::Csize_t
    rows::Csize_t
    context::Handle
    owner::Handle
end

function require_cuda()
    version = Vortex.capabilities().cuda
    iszero(version) &&
        throw(VortexError("native CUDA support unavailable. Install CUDA and VortexCUDA_jll " *
                          "in the active project before importing Vortex and check VORTEX_LIBRARY."))
    version == 1 || throw(VortexError("unsupported CUDA ABI $version"))
    return nothing
end

function with_cuda(f)
    require_cuda()
    device = CUDA.device()
    ctx = CUDA.context()
    ctx == CUDA.context(device) ||
        throw(ArgumentError("Vortex requires the active device's primary CUDA context"))
    err = ErrorRef(C_NULL)
    session = checked(err, @ccall libvortex.vx_cuda_session_new_on_device(
        CUDA.deviceid(device)::UInt32, err::ErrorRef)::Handle)
    try
        return f(session, err)
    finally
        CUDA.context!(ctx) do
            @ccall libvortex.vx_session_free(session::Handle)::Cvoid
        end
    end
end

function Vortex.cutensor(column::VortexArray{R}) where {T,R<:Tensor{T}}
    elements = decoded(column).children::VortexArray{T}
    host = decoded(elements)
    gpu = CuArray{T}(undef, length(elements))
    GC.@preserve host gpu unsafe_copyto!(pointer(gpu), Ptr{T}(host.data), length(gpu))
    return Vortex.tensor_batch(R, gpu, length(column))
end

# The native writer consumes host arrays. Transfer the flattened column once,
# without scalar indexing or one download per tensor.
function Vortex.encode(session, data::CuArray{T,1}, ::Type{T}, err) where {T}
    return Vortex.encode(session, Array(data), T, err)
end

function Vortex.cuwrite(path::AbstractString, table; block_rows::Integer = 0)
    block_rows >= 0 || throw(ArgumentError("block_rows must be nonnegative"))
    with_cuda() do session, err
        array = Vortex.table_array(session, table, err)
        Vortex.write_array(session, String(path), array, err) do session, name, dtype, err
            GC.@preserve name checked(err, @ccall libvortex.vx_cuda_array_sink_open_file_block_rows(
                session::Handle, View(name)::View, dtype::Handle, block_rows::Csize_t,
                err::ErrorRef)::Handle)
        end
    end
    return path
end

# Vortex allocations are invisible to both Julia's GC and CUDA.jl's allocator.
# Limit how much device data can pass through single-threaded scans without
# giving CUDA.jl a chance to reclaim discarded batches, even across short scans.
const bytes_since_gc = Dict{Int,UInt}()
const accounting_lock = ReentrantLock()

function account_bytes(nbytes)
    device = CUDA.deviceid(CUDA.device())
    threshold = CUDA.free_memory() ÷ 4
    reclaim = lock(accounting_lock) do
        total = get(bytes_since_gc, device, UInt(0)) + nbytes
        bytes_since_gc[device] = total < threshold ? total : UInt(0)
        return total >= threshold
    end
    reclaim && CUDA.reclaim(CUDA.CUDACore.RECLAIM_GC)
    return nothing
end

function release(owner)
    @ccall libvortex.vx_cuda_tensor_batch_free(owner::Handle)::Cvoid
end

function dimensions(::Type{R}, batch) where {T,N,S,R<:Tensor{T,N,S}}
    ctx = Base.unsafe_convert(CUDA.CUDACore.CUcontext, CUDA.context())
    batch.context == ctx || throw(VortexError("CUDA context mismatch"))
    rows = Int(batch.rows)
    len = foldl(Base.checked_mul, S; init = rows)
    Base.checked_mul(len, sizeof(T)) == batch.nbytes ||
        throw(VortexError("invalid tensor buffer size"))
    return rows, len
end

function wrap_batch(::Type{R}, batch) where {T,N,S,R<:Tensor{T,N,S}}
    owner = batch.owner
    borrowed = false
    try
        rows, len = dimensions(R, batch)
        if iszero(len)
            return Vortex.tensor_batch(R, CuArray{T}(undef, 0), rows)
        end
        data = unsafe_wrap(CuArray, CuPtr{T}(batch.data), len; own = false)
        # Reshapes and dense views can outlive the original CuArray. Attach the
        # lifetime to their shared Managed storage and wait for its last use
        # on the CUDA.jl reclamation task, outside the GC.
        CUDA.CUDACore.resource_finalizer(data.data[]) do storage
            CUDA.synchronize(storage)
            release(owner)
        end
        borrowed = true
        account_bytes(batch.nbytes)
        return Vortex.tensor_batch(R, data, rows)
    finally
        borrowed || release(owner)
    end
end

mutable struct TensorBatches{R}
    task::Task
    scan::Handle
    context::CUDA.CuContext
    prefetch::Bool
    const planned::Bool
    err::Base.RefValue{Handle}
    event::Base.RefValue{Handle}
end
Base.IteratorSize(::Type{<:TensorBatches}) = Base.SizeUnknown()
Base.IteratorEltype(::Type{<:TensorBatches}) = Base.EltypeUnknown()
Base.deepcopy_internal(::TensorBatches, ::IdDict) = throw(ArgumentError("cannot copy a scan"))

function check_scan(b::TensorBatches)
    b.task === current_task() || throw(ArgumentError("iterate on the opening task"))
    b.scan == C_NULL && throw(ArgumentError("scan is closed"))
    b.context == CUDA.context() || throw(ArgumentError("CUDA device changed during scan"))
end

function pull!(b::TensorBatches, batch)
    check_scan(b)
    b.planned && throw(ArgumentError("use the borrowed iterator for planned scans"))
    err, event = b.err, b.event
    err[] = event[] = C_NULL
    GC.@preserve event begin
        ptr = b.prefetch ? Base.unsafe_convert(Ptr{Handle}, event) : Ptr{Handle}(C_NULL)
        checked(err, @ccall libvortex.vx_cuda_device_batches_next_tensors_async(
            b.scan::Handle, batch::Ptr{DeviceBatch}, length(batch)::Csize_t,
            ptr::Ptr{Handle}, err::ErrorRef)::Cint)
    end
    return event[]
end

function next_batch(b::TensorBatches{R}) where {R}
    batch = Vector{DeviceBatch}(undef, R <: NamedTuple ? fieldcount(R) : 1)
    event = pull!(b, batch)
    if event != C_NULL
        try
            # Enqueue the dependency before constructing CuArrays so CUDA.jl
            # tracks their initial use on the waiting stream. The producer owns
            # the event until the next pull, after the wait has been submitted.
            handle = CUDA.CUDACore.CUevent(event)
            ready = unsafe_wrap(CUDA.CuEvent, handle; ctx = b.context, own = false)
            stream = CUDA.stream()
            # A per-thread handle can name a different stream when the array
            # escapes to another OS thread. Finish the handoff before it escapes.
            if stream == CUDA.per_thread_stream() || stream == CUDA.default_stream()
                CUDA.synchronize(ready)
            else
                CUDA.wait(ready, stream)
            end
        catch
            foreach(column -> release(column.owner), batch)
            rethrow()
        end
    end
    return batch
end

function wrap_columns(::Type{R}, batch) where {R<:NamedTuple}
    # Each wrap_batch consumes its owner even if it throws. Free the remaining
    # native owners if any column fails to import.
    consumed = 0
    try
        columns = ntuple(fieldcount(R)) do i
            consumed = i
            wrap_batch(fieldtype(R, i), batch[i])
        end
        return NamedTuple{fieldnames(R)}(columns)
    finally
        for i in (consumed + 1):length(batch)
            release(batch[i].owner)
        end
    end
end

function Base.iterate(b::TensorBatches{R}, state = nothing) where {R}
    batch = next_batch(b)
    first(batch).owner == C_NULL && return nothing
    values = R <: NamedTuple ? wrap_columns(R, batch) : wrap_batch(R, only(batch))
    return values, nothing
end

struct TensorSource
    session::Handle
    file::String
    names::Vector{String}
    views::Vector{View}
    options::Base.RefValue{ScanOptions}
    info::Vector{TensorInfo}
end

function open_scan(source::TensorSource, err, planned = false, io_depth = 0)
    if planned
        return GC.@preserve source checked(err, @ccall libvortex.vx_cuda_tensor_plan_open_with_depth(
            source.session::Handle, View(source.file)::View, source.options::Ref{ScanOptions},
            source.views::Ptr{View}, length(source.names)::Csize_t,
            io_depth::Csize_t, source.info::Ptr{TensorInfo}, err::ErrorRef)::Handle)
    end
    # The name views borrow string storage held by the source.
    scan = GC.@preserve source checked(err,
        @ccall libvortex.vx_cuda_scan_path_device_batches(
            source.session::Handle, View(source.file)::View, source.options::Ref{ScanOptions},
            source.views::Ptr{View}, length(source.names)::Csize_t, err::ErrorRef)::Handle)
    try
        checked(err, @ccall libvortex.vx_cuda_device_batches_tensor_infos(
            scan::Handle, source.info::Ptr{TensorInfo}, length(source.info)::Csize_t,
            err::ErrorRef)::Cint)
        return scan
    catch
        @ccall libvortex.vx_cuda_device_batches_free(scan::Handle)::Cvoid
        rethrow()
    end
end

include("cuda_stream.jl")
include("cuda_writer.jl")

function Vortex.cuscan(f, path::AbstractString; select, batch_rows::Integer = 0,
                       direct_io::Bool = false, gds::Bool = false, prefetch::Bool = true,
                       reuse::Bool = false, planned::Bool = false, io_depth::Integer = 0)
    io_depth >= 0 || throw(ArgumentError("io_depth must be nonnegative"))
    io_depth > 0 && !planned && throw(ArgumentError("io_depth requires planned = true"))
    planned && !reuse && throw(ArgumentError("planned scans require reuse = true"))
    planned && gds && throw(ArgumentError("planned scans require host staging"))
    batch_rows >= 0 || throw(ArgumentError("batch_rows must be nonnegative"))
    options = ScanOptions(gds ? 2 : Int(direct_io), batch_rows)
    file = String(path)
    single = select isa Union{Symbol,AbstractString}
    columns = single ? (select,) : select
    columns isa Union{Tuple,AbstractVector} && !isempty(columns) &&
        all(x -> x isa Union{Symbol,AbstractString}, columns) ||
        throw(ArgumentError("select one or more tensor column names"))
    names = String[String(x) for x in columns]
    views = View.(names)
    count = length(names)
    # The native iterator uses a current-thread runtime. Keep it on this thread
    # across yields in user code, including when called from a migratable task.
    task = current_task()
    sticky = task.sticky
    task.sticky = true
    try
        return with_cuda() do session, err
            ctx = CUDA.context()
            source = TensorSource(session, file, names, views, Ref(options),
                                  Vector{TensorInfo}(undef, count))
            scan = open_scan(source, err, planned, io_depth)
            batches = nothing
            try
                types = Vortex.tensor_type.(source.info)
                R = single ? only(types) : NamedTuple{Tuple(Symbol.(names)),Tuple{types...}}
                batches = TensorBatches{R}(task, scan, ctx, prefetch, planned, err,
                                           Ref{Handle}(C_NULL))
                return reuse ? with_reuse(f, batches, source) : f(batches)
            finally
                active = batches === nothing ? scan : batches.scan
                batches === nothing || (batches.scan = C_NULL)
                CUDA.context!(ctx) do
                    if planned
                        @ccall libvortex.vx_cuda_tensor_plan_free(active::Handle)::Cvoid
                    else
                        @ccall libvortex.vx_cuda_device_batches_free(active::Handle)::Cvoid
                    end
                end
            end
        end
    finally
        task.sticky = sticky
    end
end

end
