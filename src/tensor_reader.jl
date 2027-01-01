# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

# Reuse the ordinary borrowed columns and lease checks. The native reader
# owns every buffer, so this stream never acquires per-column array handles.
mutable struct TensorStream{R}
    const owner::TensorCursor
    const outputs::Vector{View}
    index::Int
end

Base.IteratorSize(::Type{<:TensorStream}) = Base.SizeUnknown()
Base.IteratorEltype(::Type{<:TensorStream}) = Base.EltypeUnknown()
Base.deepcopy_internal(::TensorStream, ::IdDict) = throw(ArgumentError("cannot copy a scan"))
Tables.partitions(b::TensorStream) = b
Tables.schema(b::TensorStream) = b.owner.schema

function Base.seekstart(b::TensorStream)
    check_scan(b.owner)
    b.owner.epoch += 1
    b.index = 0
    return b
end

function tensor_column(lease, ::Type{R}, data, rows) where {T,N,S,R<:Tensor{T,N,S}}
    n = Base.checked_mul(rows, prod(S))
    data.len == Base.checked_mul(n, sizeof(T)) || throw(VortexError("invalid tensor length"))
    valid = BoolView(C_NULL, 0, 0)
    elements = BatchColumn{T,Nothing,TensorCursor}(
        lease, C_NULL, n, data.ptr, 0, valid, false, nothing)
    return BatchColumn{R,typeof(elements),TensorCursor}(
        lease, C_NULL, rows, C_NULL, 0, valid, false, elements)
end

function next_tensor_rows!(b)
    scan = b.owner
    check_scan(scan)
    b.owner.epoch += 1
    rows = checked(scan.err, @ccall libvortex.vx_tensor_reader_read(
        scan.scan::Handle, b.index::Csize_t, b.outputs::Ptr{View},
        length(b.outputs)::Csize_t, scan.err::ErrorRef)::Csize_t)
    iszero(rows) || (b.index += 1)
    return Int(rows)
end

# Keep the large optional tuple in the consumer's frame. Returning it across
# an uninlined call boxes one batch per pull on Julia 1.13.
@inline function Base.iterate(b::TensorStream{R}, state = nothing) where {R}
    rows = next_tensor_rows!(b)
    iszero(rows) && return nothing
    lease = Lease(b.owner, b.owner.epoch)
    columns = map_fields(R) do i, T
        tensor_column(lease, field_type(T), b.outputs[i], rows)
    end
    return NamedTuple{fieldnames(R)}(columns), nothing
end

function borrowed_tensor_type(::Type{<:Tensor{T,N,S,A}}) where {T,N,S,A}
    return Tensor{T,N,S,A,BatchColumn{T,Nothing,TensorCursor}}
end

function open_tensor_stream(session, path, select, depth, threads, direct, err)
    require_stream()
    Sys.islinux() || throw(ArgumentError("registered tensor reads require Linux"))
    depth > 0 && 1 <= threads <= 256 ||
        throw(ArgumentError("expected positive io_depth and 1 to 256 decode threads"))
    if isnothing(select)
        select = with_source(session, path, nothing, nothing, nothing, 0, err) do source, _, _
            dtype = @ccall libvortex.vx_data_source_dtype(source::Handle)::Handle
            table_schema(dtype).names
        end
    end
    columns = select isa Union{Symbol,AbstractString} ? (select,) : select
    columns isa Union{Tuple,AbstractVector} && all(x -> x isa Union{Symbol,AbstractString}, columns) ||
        throw(ArgumentError("select one or more tensor column names"))
    names = String[String(x) for x in columns]
    !isempty(names) && allunique(names) || throw(ArgumentError("expected unique tensor names"))
    views = View.(names)
    infos = Vector{TensorInfo}(undef, length(names))
    handle = GC.@preserve path names checked(err, @ccall libvortex.vx_tensor_reader_open(
        session::Handle, View(path)::View, views::Ptr{View}, length(names)::Csize_t,
        depth::Csize_t, threads::Csize_t, direct::Bool, infos::Ptr{TensorInfo},
        err::ErrorRef)::Handle)
    try
        fields = Tuple(Symbol.(names))
        types = Tuple(map(borrowed_tensor_type ∘ tensor_type, infos))
        schema = Tables.Schema(fields, types)
        R = NamedTuple{fields,Tuple{types...}}
        owner = TensorCursor(current_task(), handle, schema, err, UInt(0))
        return TensorStream{R}(owner, Vector{View}(undef, length(names)), 0)
    catch
        @ccall libvortex.vx_tensor_reader_free(handle::Handle)::Cvoid
        rethrow()
    end
end

function close_tensor_stream(b)
    handle = b.owner.scan
    b.owner.scan = C_NULL
    b.owner.epoch += 1
    @ccall libvortex.vx_tensor_reader_free(handle::Handle)::Cvoid
    return nothing
end

function with_tensor_reader(f, session, path, select, depth, threads, direct, err)
    stream = open_tensor_stream(session, path, select, depth, threads, direct, err)
    try
        return f(stream)
    finally
        close_tensor_stream(stream)
    end
end
