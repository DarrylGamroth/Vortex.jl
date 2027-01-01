# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

import CUDA.CUDACore as Driver

# The producer's event orders the first read. Our own events order the last
# read before returning the native buffer. Two slots allow queued work on one
# batch to continue while Julia submits the next.
mutable struct Slot
    const columns::Vector{DeviceBatch}
    const done::CUDA.CuEvent
    live::Bool
end
Slot(n) = Slot(Vector{DeviceBatch}(undef, n), CUDA.CuEvent(Driver.EVENT_DISABLE_TIMING), false)

mutable struct DeviceStream{R}
    const scan::TensorBatches{R}
    const source::TensorSource
    const stream::CUDA.CuStream
    const slots::Tuple{Slot,Slot}
    epoch::UInt
    current::Int
    position::Int
    submitting::Bool
end
Base.IteratorSize(::Type{<:DeviceStream}) = Base.SizeUnknown()
Base.IteratorEltype(::Type{<:DeviceStream}) = Base.EltypeUnknown()
Base.deepcopy_internal(::DeviceStream, ::IdDict) = throw(ArgumentError("cannot copy a scan"))

function check_stream(b)
    check_scan(b.scan)
    b.submitting && throw(ArgumentError("cannot advance during kernel submission"))
    b.stream == CUDA.stream() || throw(ArgumentError("use the opening CUDA stream"))
    Driver.in_capture(b.stream) && throw(ArgumentError("capture only the consumer"))
end

function retire!(slot)
    slot.live || return
    Driver.cuEventSynchronize(slot.done)
    for column in slot.columns
        column.owner == C_NULL || release(column.owner)
    end
    slot.live = false
end

function finish!(b)
    b.current == 0 && return
    b.epoch += 1
    Driver.cuEventRecord(b.slots[b.current].done, b.stream)
    b.current = 0
end

function drain!(b)
    finish!(b)
    foreach(retire!, b.slots)
end

function matches(::Type{<:Tensor{T,N,S,A}}, info) where {T,N,S,A}
    info.ndim == N && Vortex.PRIMITIVES[info.element + 1] === T || return false
    for i in 1:N
        unsafe_load(info.shape, i) == S[i] || return false
        p = info.permutation == C_NULL ? i - 1 : Int(unsafe_load(info.permutation, i))
        N - p == A[i] || return false
    end
    return true
end

function Base.seekstart(b::DeviceStream{R}) where {R}
    check_stream(b)
    drain!(b)
    if b.scan.planned
        b.position = 0
        return b
    end
    next = open_scan(b.source, b.scan.err)
    old = b.scan.scan
    try
        info = b.source.info
        valid = if R <: NamedTuple
            all(Vortex.map_fields(R) do i, T
                matches(Vortex.field_type(T), info[i])
            end)
        else
            matches(R, only(info))
        end
        valid || throw(VortexError("projected tensor schema changed on rewind"))
        b.scan.scan = next
    catch
        @ccall libvortex.vx_cuda_device_batches_free(next::Handle)::Cvoid
        rethrow()
    end
    @ccall libvortex.vx_cuda_device_batches_free(old::Handle)::Cvoid
    return b
end

function with_reuse(f, scan::TensorBatches{R}, source) where {R}
    stream = CUDA.stream()
    stream in (CUDA.default_stream(), CUDA.per_thread_stream(), CUDA.legacy_stream()) &&
        throw(ArgumentError("reuse requires a CUDA.jl task stream"))
    count = R <: NamedTuple ? fieldcount(R) : 1
    b = DeviceStream(scan, source, stream, (Slot(count), Slot(count)), UInt(0), 0, 0, false)
    try
        return f(b)
    finally
        try
            CUDA.context!(scan.context) do
                drain!(b)
            end
        catch
            if scan.planned
                # The plan owns *both* slots. A failed retirement fence must
                # never let outer cleanup recycle memory still read by Julia.
                try
                    CUDA.context!(scan.context) do
                        Driver.cuStreamSynchronize(stream)
                    end
                catch
                    # Completion is unknown. Abandon the native allocations.
                    scan.scan = C_NULL
                    rethrow()
                end
            end
            rethrow()
        end
    end
end

# Keep the lifetime check on the host. Only the isbits device array crosses
# the boundary into a kernel.
struct DeviceTensor{T,N,A,B} <: AbstractArray{T,N}
    data::A
    batches::B
    epoch::UInt
end
DeviceTensor(a, b) = DeviceTensor{eltype(a),ndims(a),typeof(a),typeof(b)}(a, b, b.epoch)
Base.size(a::DeviceTensor) = size(a.data)
function Driver.Adapt.adapt_storage(::Driver.KernelAdaptor, ::DeviceTensor)
    # CUDA.@cuda can override the task stream *after* argument adaptation.
    throw(ArgumentError("use Vortex.launch! for borrowed device tensors"))
end

function kernel_input(x::DeviceTensor, b)
    b === x.batches && x.epoch == b.epoch || throw(ArgumentError("expired tensor batch"))
    return x.data
end
kernel_input(batch::NamedTuple, b) = map(x -> kernel_input(x, b), batch)

function Vortex.launch!(kernel::F, batch::Union{DeviceTensor,NamedTuple}, args::Vararg{Any,N};
                        threads = 1, blocks = 1, shmem = 0) where {F,N}
    b = batch isa NamedTuple ? first(batch).batches : batch.batches
    check_stream(b)
    data = kernel_input(batch, b)
    # Additional arguments can run user-defined Adapt methods before submission.
    b.submitting = true
    try
        CUDA.@cuda stream=b.stream threads=threads blocks=blocks shmem=shmem kernel(data, args...)
    finally
        b.submitting = false
    end
    return nothing
end

function device_array(::Type{R}, column) where {T,R<:Tensor{T}}
    rows, len = dimensions(R, column)
    ptr = reinterpret(Core.LLVMPtr{T,Driver.AS.Global}, column.data)
    data = CUDA.CuDeviceArray{T,1,Driver.AS.Global}(ptr, (len,))
    return Vortex.tensor_batch(R, data, rows)
end

device_arrays(::Type{R}, columns) where {R<:Tensor} = device_array(R, only(columns))
function device_arrays(::Type{R}, columns) where {R<:NamedTuple}
    values = Vortex.map_fields(R) do i, T
        device_array(Vortex.field_type(T), columns[i])
    end
    return NamedTuple{fieldnames(R)}(values)
end

function advance!(b::DeviceStream{R}) where {R}
    check_stream(b)
    finish!(b)
    index = iseven(b.epoch) ? 1 : 2
    slot = b.slots[index]
    retire!(slot)
    scan = b.scan
    if scan.planned
        # Only a retired slot may be overwritten. The plan retains all owners.
        checked(scan.err, @ccall libvortex.vx_cuda_tensor_plan_read(
            scan.scan::Handle, b.position::Csize_t, (index - 1)::Csize_t,
            slot.columns::Ptr{DeviceBatch}, length(slot.columns)::Csize_t,
            scan.event::Ref{Handle}, scan.err::ErrorRef)::Cint)
        event = scan.event[]
        eof = event == C_NULL
        eof || (b.position += 1)
    else
        event = pull!(scan, slot.columns)
        eof = first(slot.columns).owner == C_NULL
    end
    if eof
        drain!(b)
        return nothing
    end
    b.current = index
    slot.live = true
    if event != C_NULL
        if scan.prefetch
            Driver.cuStreamWaitEvent(b.stream, Driver.CUevent(event), 0)
        else
            Driver.cuEventSynchronize(Driver.CUevent(event))
        end
    end
    return device_arrays(R, slot.columns)
end

function Base.iterate(b::DeviceStream, state = nothing)
    data = advance!(b)
    data === nothing && return nothing
    batch = data isa NamedTuple ? map(a -> DeviceTensor(a, b), data) : DeviceTensor(data, b)
    return batch, nothing
end

# Capture with a stable, single-element descriptor array. Only the addresses,
# shapes and row offset change. A pinned host slot cannot be reused until its
# asynchronous copy has finished, just like the payload it describes.
struct ConsumerGraph{R,D}
    exec::CUDA.CuGraphExec
    host::Vector{D}
    device::CuArray{D,1,CUDA.DeviceMemory}
    stream::CUDA.CuStream
    task::Task
    busy::Base.RefValue{Bool}
end

function Vortex.cugraph(f, b::DeviceStream{R}) where {R}
    check_stream(b)
    ctx = Base.unsafe_convert(Driver.CUcontext, b.scan.context)
    empty = DeviceBatch(0, 0, 0, ctx, C_NULL)
    data = device_arrays(R, ntuple(_ -> empty, length(first(b.slots).columns)))
    D = typeof((batch = data, offset = 0))
    host = Vector{D}(undef, 2)
    CUDA.pin(host)
    device = CuArray{D,1,CUDA.DeviceMemory}(undef, 1)
    b.submitting = true
    graph = try
        CUDA.capture() do
            f(device)
        end
    finally
        b.submitting = false
    end
    return ConsumerGraph{R,D}(CUDA.instantiate(graph), host, device, b.stream,
                              current_task(), Ref(false))
end

function Vortex.replay!(g::ConsumerGraph{R,D}, b::DeviceStream{R}) where {R,D}
    check_stream(b)
    current_task() === g.task && b.stream == g.stream ||
        throw(ArgumentError("replay on the capturing task and stream"))
    g.busy[] && throw(ArgumentError("graph is already running"))
    g.busy[] = true
    offset = 0
    try
        while true
            data = advance!(b)
            data === nothing && return offset
            g.host[b.current] = (batch = data, offset = offset)
            Driver.cuMemcpyHtoDAsync_v2(pointer(g.device), pointer(g.host, b.current),
                                        sizeof(D), b.stream)
            CUDA.launch(g.exec, b.stream)
            offset += Int(first(b.slots[b.current].columns).rows)
        end
    finally
        drain!(b)
        g.busy[] = false
    end
end

eltype_for_stream(::DeviceStream{R}) where {R} = R

# Bind this function once per planned window. Looking up a package extension
# inside the iteration loop would force dynamic dispatch for every batch.
@inline function window_batch!(b, block, rows)
    check_stream(b)
    b.position = block.block
    data = advance!(b)
    isnothing(data) && throw(VortexError("missing CUDA block"))
    batch = b.slots[b.current].columns[1]
    batch.rows == block.rows || throw(VortexError("unexpected CUDA block length"))
    lo = max(0, first(rows) - 1 - block.start)
    hi = min(block.rows, last(rows) - block.start)
    0 <= lo < hi <= block.rows || throw(ArgumentError("invalid CUDA window"))
    stride = batch.nbytes ÷ batch.rows
    part = DeviceBatch(batch.data + lo * stride, (hi - lo) * stride, hi - lo,
                       batch.context, C_NULL)
    return DeviceTensor(device_array(eltype_for_stream(b), part), b)
end
