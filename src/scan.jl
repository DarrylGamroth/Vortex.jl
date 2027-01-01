# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

function projection!(handles, select, scope, err)
    select === nothing && return C_NULL
    names = select isa Union{Symbol,AbstractString} ? [String(select)] :
            [String(name) for name in select]
    isempty(names) && throw(ArgumentError("select must include at least one column"))
    allunique(names) || throw(ArgumentError("select must contain distinct names"))
    root = own!(handles, @ccall libvortex.vx_expression_root()::Handle)
    GC.@preserve names begin
        views = View.(names)
        return own!(handles, @ccall libvortex.vx_expression_select(
            views::Ptr{View}, length(views)::Csize_t, root::Handle)::Handle)
    end
end

function row_selection(rows)
    rows === nothing && return (0, 0, nothing)
    if rows isa AbstractUnitRange && !isempty(rows)
        first(rows) >= 1 || throw(ArgumentError("row numbers start at one"))
        return (first(rows) - 1, last(rows), nothing)
    end
    indices = UInt64[]
    for row in rows
        row >= 1 || throw(ArgumentError("row numbers start at one"))
        index = UInt64(row) - UInt64(1)
        if !isempty(indices) && index <= last(indices)
            throw(ArgumentError("row numbers must be strictly increasing"))
        end
        push!(indices, index)
    end
    return (0, 0, indices)
end

"""Native sources implement `open_source(session, source, err)` returning an owned handle."""
abstract type AbstractScanSource end
const PathSource = Union{AbstractString,AbstractVector{<:AbstractString}}
const ScanSource = Union{PathSource,AbstractScanSource}

function open_source(session, path::PathSource, err)
    # Keep each backing String alive until Rust copies the UTF-8 views.
    names = path isa AbstractString ? (String(path),) : [String(p) for p in path]
    isempty(names) && throw(ArgumentError("expected at least one path"))
    return GC.@preserve names begin
        paths = [View(name) for name in names]
        GC.@preserve paths begin
            options = SourceOptions(pointer(paths), length(paths))
            checked(err, @ccall libvortex.vx_data_source_new(
                session::Handle, options::Ref{SourceOptions}, err::ErrorRef)::Handle)
        end
    end
end

with_scan_session(f, ::ScanSource) = with_session(f)

function with_source(f, session, path::ScanSource, select, filter, rows, limit, err)
    start, stop, indices = row_selection(rows)
    source = open_source(session, path, err)
    try
        return with_expressions() do handles
            scope = if select isa NamedTuple || filter !== nothing
                dtype = @ccall libvortex.vx_data_source_dtype(source::Handle)::Handle
                table_schema(dtype; strict = false)
            end
            expr = projection!(handles, select, scope, err)
            predicate = filter === nothing ? C_NULL : bind!(handles, filter, scope, err)
            # A reusable scan may pass this same selection back to the FFI on rewind.
            GC.@preserve indices begin
                selection = indices === nothing ? Selection(0, C_NULL, 0, View(C_NULL, 0)) :
                    Selection(1, pointer(indices), length(indices), View(C_NULL, 0))
                options = ScanOptions(expr, predicate, start, stop, selection, limit, true)
                return f(source, Ref(options), handles)
            end
        end
    finally
        @ccall libvortex.vx_data_source_free(source::Handle)::Cvoid
    end
end

function open_scan(source, options, err)
    return checked(err, @ccall libvortex.vx_data_source_scan(
        source::Handle, options::Ref{ScanOptions}, C_NULL::Handle, err::ErrorRef)::Handle)
end

mutable struct Batches
    task::Task
    scan::Handle
    schema::Tables.Schema
    fields::Vector{Handle}
    partition::Handle
    remaining::UInt64
    err::Base.RefValue{Handle}
end

Base.deepcopy_internal(::Batches, ::IdDict) = throw(ArgumentError("cannot copy a scan"))
Tables.partitions(b::Batches) = b
Tables.schema(b::Batches) = b.schema
Base.IteratorSize(::Type{Batches}) = Base.SizeUnknown()
Base.eltype(::Type{Batches}) = NamedTuple

# The two native handles have different ABIs. Never send a planned reader
# through the general scan iterator or its cleanup methods.
mutable struct TensorCursor
    const task::Task
    scan::Handle
    const schema::Tables.Schema
    const err::Base.RefValue{Handle}
    epoch::UInt
end

function check_scan(b::Union{Batches,TensorCursor})
    b.task === current_task() || throw(ArgumentError("iterate on the opening task"))
    b.scan == C_NULL && throw(ArgumentError("scan is closed"))
end

function next_array!(b::Batches)
    check_scan(b)
    err = b.err
    err[] = C_NULL
    while b.remaining > 0
        if b.partition == C_NULL
            b.partition = checked(err, @ccall libvortex.vx_scan_next_partition(
                b.scan::Handle, err::ErrorRef)::Handle)
            b.partition == C_NULL && return C_NULL
        end
        ptr = checked(err, @ccall libvortex.vx_partition_next(
            b.partition::Handle, err::ErrorRef)::Handle)
        if ptr == C_NULL
            @ccall libvortex.vx_partition_free(b.partition::Handle)::Cvoid
            b.partition = C_NULL
            continue
        end
        n = @ccall libvortex.vx_array_len(ptr::Handle)::Csize_t
        # Ordered scans cap each partition separately. Trim the last batch
        # before constructing columns, and avoid fetching later partitions.
        if n > b.remaining
            n = b.remaining
            original = ptr
            try
                ptr = checked(err, @ccall libvortex.vx_array_slice(
                    original::Handle, 0::Csize_t, n::Csize_t, err::ErrorRef)::Handle)
            finally
                @ccall libvortex.vx_array_free(original::Handle)::Cvoid
            end
        end
        b.remaining -= n
        return ptr
    end
    return C_NULL
end

function Base.iterate(b::Batches, state = nothing)
    ptr = next_array!(b)
    ptr == C_NULL && return nothing
    return columns(NativeArray(ptr), b, b.err), nothing
end

function columns(batch, b, err)
    fields = map(b.fields, b.schema.types) do expr, T
        VortexArray{T}(apply_native(batch, expr, err))
    end
    return NamedTuple{b.schema.names}(fields)
end

"""
    Vortex.scan(f, path; select=nothing, filter=nothing, rows=nothing, limit=nothing,
                raw_timestamps=false, reuse=false, planned=false, io_depth,
                threads=1, direct_io=false)

Pass a single-pass iterator of Tables.jl column tables to `f`. Supply one path,
a glob, a nonempty vector of paths with a common schema or a native scan source.
Fetch batches in
storage order on demand. Use a name, a collection of names or a named tuple of
expressions for `select`. The native `filter` expression sees the original columns.
`rows` selects a one-based range or strictly increasing indices within each partition
before filtering. A positive `limit` caps the total rows after filtering. Consume
the iterator on the calling task inside the do block. Read-only columns and
individual string or binary views remain valid afterwards. Set `raw_timestamps`
to retain exact epoch counts even for unzoned millisecond timestamps.

With `reuse = true`, decode the projected columns before yielding each batch.
The columns and their views expire on the next pull or when the do block ends.
Read them only on the opening task. Copy values that must escape the loop.
`seekstart(batches)` invalidates outstanding views and repeats the original
selection, filter and limit. Keep the source unchanged while scanning.

For local fixed-shape tensor files on Linux, `planned = true` with `reuse = true`
prepares registered io_uring reads for whole blocks. `io_depth` defaults to four
batches. `threads` counts native decode threads including the caller.
Set `direct_io = true` to bypass the page cache for payloads. Only name
projections of non-nullable raw or globally bit-packed tensors with inline
metadata are supported. This mode rejects filters, row selections and limits.
"""
function scan(f, path::ScanSource; select = nothing,
              filter::Union{Nothing,Expression} = nothing,
              rows::Union{Nothing,AbstractVector{<:Integer}} = nothing,
              limit::Union{Nothing,Integer} = nothing, raw_timestamps::Bool = false,
              reuse::Bool = false, planned::Bool = false,
              io_depth::Integer = planned ? 4 : 0, threads::Integer = 1,
              direct_io::Bool = false)
    if planned
        path isa AbstractString || throw(ArgumentError("planned reads require one path"))
        reuse || throw(ArgumentError("planned reads require reuse = true"))
        isnothing(rows) && isnothing(filter) && isnothing(limit) && !(select isa NamedTuple) ||
            throw(ArgumentError("planned reads support only whole blocks and name projections"))
        return with_session() do session, err
            with_tensor_reader(f, session, String(path), select, io_depth, threads, direct_io, err)
        end
    end
    iszero(io_depth) && threads == 1 && !direct_io ||
        throw(ArgumentError("io_depth, threads and direct_io require planned = true"))
    rows isa AbstractVector{Bool} && throw(ArgumentError("expected row numbers"))
    limit !== nothing && limit <= 0 && throw(ArgumentError("limit must be positive"))
    return with_scan_session(path) do session, err
        with_source(session, path, select, filter, rows, something(limit, 0),
                    err) do source, options, handles
            ptr = open_scan(source, options, err)
            batches = nothing
            try
                dtype = checked(err, @ccall libvortex.vx_scan_dtype(
                    ptr::Handle, err::ErrorRef)::Handle)
                schema = table_schema(dtype; raw_timestamps)
                remaining = something(limit, typemax(UInt64))
                root = own!(handles, @ccall libvortex.vx_expression_root()::Handle)
                fields = Handle[own!(handles, field_expression(root, String(name)))
                                for name in schema.names]
                batches = Batches(current_task(), ptr, schema, fields, C_NULL, remaining, err)
                return reuse ? with_reuse(f, session, batches, source, options) : f(batches)
            finally
                if batches !== nothing
                    ptr = batches.scan
                    batches.scan = C_NULL
                    @ccall libvortex.vx_partition_free(batches.partition::Handle)::Cvoid
                    batches.partition = C_NULL
                    empty!(batches.fields)
                end
                @ccall libvortex.vx_scan_free(ptr::Handle)::Cvoid
            end
        end
    end
end

owned_type(T) = T
owned_type(::Type{Text}) = String
owned_type(::Type{Bytes}) = Vector{UInt8}
owned_type(::Type{ListView{UInt8}}) = ByteList
function owned_type(::Type{<:MapEntries{T,S}}) where {T,S}
    E = owned_type(T)
    return MapEntries{E,S,Vector{E}}
end
owned_type(::Type{ListView{T}}) where {T} = Vector{owned_type(T)}
function owned_type(::Type{T}) where {T<:NamedTuple}
    return NamedTuple{fieldnames(T),Tuple{map(owned_type, fieldtypes(T))...}}
end
owned_type(::Type{T}) where {T<:Tuple} = Tuple{map(owned_type, fieldtypes(T))...}
function owned_type(T::Union)
    return Union{Missing,owned_type(Base.nonmissingtype(T))}
end

empty_column(T) = Vector{owned_type(T)}()

"""
    Vortex.read(path; kwargs...)

Materialize a Vortex scan as a named tuple of independent Julia vectors.
Accepts the same keywords as [`scan`](@ref), which provides read-only batch access.
"""
function read(path::ScanSource; kwargs...)
    return scan(path; kwargs...) do batches
        schema = Tables.schema(batches)
        result = NamedTuple{schema.names}(map(empty_column, schema.types))
        for batch in batches
            foreach(append!, result, batch)
        end
        return result
    end
end
