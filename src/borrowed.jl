# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

# A single owner for all native arrays in a batch. Escaped views retain the
# epoch they were issued in, never a finalizer or ownership of a raw pointer.
mutable struct BatchOwner
    const scan::Batches
    const session::Handle
    const arrays::Vector{Handle}
    const validity::Base.RefValue{Validity}
    epoch::UInt
end

function keep!(owner, ptr)
    ptr == C_NULL && throw(VortexError("missing batch array"))
    push!(owner.arrays, ptr)
    return ptr
end

function reset!(owner::BatchOwner)
    owner.epoch += 1
    while !isempty(owner.arrays)
        ptr = pop!(owner.arrays)
        @ccall libvortex.vx_array_free(ptr::Handle)::Cvoid
    end
end

# Keep the owner concrete so Julia can hoist the task and epoch checks
# out of numerical loops when no operation can invalidate the lease.
struct Lease{O<:Union{BatchOwner,TensorCursor}}
    owner::O
    epoch::UInt
end
function check_live(lease)
    owner = lease.owner
    check_scan(owner isa TensorCursor ? owner : owner.scan)
    lease.epoch == lease.owner.epoch || throw(ArgumentError("expired batch"))
end

struct BatchBytes <: AbstractVector{UInt8}
    lease::Lease{BatchOwner}
    bytes::View
end
Base.size(b::BatchBytes) = (Int(b.bytes.len),)
Base.IndexStyle(::Type{BatchBytes}) = IndexLinear()
function Base.getindex(b::BatchBytes, i::Int)
    check_live(b.lease)
    @boundscheck checkbounds(b, i)
    return unsafe_load(b.bytes.ptr, i)
end

struct BatchColumn{T,C,O} <: AbstractVector{T}
    lease::Lease{O}
    values::Handle
    len::Int
    data::Ptr{UInt8}
    offset::Int
    validity::BoolView
    all_invalid::Bool
    children::C
end
Base.size(a::BatchColumn) = (a.len,)
Base.IndexStyle(::Type{<:BatchColumn}) = IndexLinear()
Base.deepcopy_internal(x::Union{BatchColumn,BatchBytes}, ::IdDict) = x

function Base.getindex(a::BatchColumn{T}, index::Int) where {T}
    check_live(a.lease)
    @boundscheck checkbounds(a, index)
    T === Missing && return missing
    i = index - 1
    if Missing <: T
        a.all_invalid && return missing
        v = a.validity
        v.ptr != C_NULL && !bit(v.ptr, i + Int(v.offset)) && return missing
    end
    return value(Base.nonmissingtype(T), a, i)::T
end

function value(::Type{T}, a::BatchColumn, i) where {T<:Union{StringView{BatchBytes},BatchBytes}}
    err = (a.lease.owner::BatchOwner).scan.err
    bytes = if T === BatchBytes
        @ccall libvortex.vx_array_binary_at(a.values::Handle, i::Csize_t, err::ErrorRef)::View
    else
        @ccall libvortex.vx_array_utf8_at(a.values::Handle, i::Csize_t, err::ErrorRef)::View
    end
    return T === BatchBytes ? BatchBytes(a.lease, checked(err, bytes)) :
           StringView(BatchBytes(a.lease, checked(err, bytes)))
end
function value(::Type{T}, a::BatchColumn, i) where {T<:FixedBinary}
    return T(value(BatchBytes, a, i))
end

struct BatchList{T,A<:BatchColumn{T}} <: AbstractVector{T}
    elements::A
    start::Int
    len::Int
end
Base.size(x::BatchList) = (x.len,)
Base.IndexStyle(::Type{<:BatchList}) = IndexLinear()
function Base.getindex(x::BatchList, i::Int)
    @boundscheck checkbounds(x, i)
    return x.elements[x.start + i]
end

# The integer widths of list offsets and lengths can vary between batches.
# Normalize each index on access without materializing an Int vector.
struct ListIndices
    data::Ptr{UInt8}
    width::Int
end
function list_index(x, i)
    x.width == 1 && return Int(unsafe_load(x.data, i))
    x.width == 2 && return Int(unsafe_load(Ptr{UInt16}(x.data), i))
    x.width == 4 && return Int(unsafe_load(Ptr{UInt32}(x.data), i))
    return Int(unsafe_load(Ptr{UInt64}(x.data), i))
end

function list_indices!(owner, ptr, len)
    values = canonical!(owner, ptr)
    err = owner.scan.err
    n = @ccall libvortex.vx_array_len(values::Handle)::Csize_t
    n == len || throw(VortexError("invalid list index length"))
    data = checked(err, @ccall libvortex.vx_array_data_ptr_primitive(
        values::Handle, err::ErrorRef)::Ptr{UInt8})
    for code in 0:7
        if @ccall libvortex.vx_array_is_primitive(values::Handle, code::Cint)::Bool
            return ListIndices(data, sizeof(PRIMITIVES[code + 1]))
        end
    end
    throw(VortexError("expected integer list indices"))
end

function batch_list(a, i)
    parts = a.children
    start = list_index(parts.offsets, i + 1)
    len = list_index(parts.sizes, i + 1)
    start <= length(parts.elements) - len || throw(VortexError("invalid list bounds"))
    return BatchList(parts.elements, start, len)
end
value(::Type{T}, a::BatchColumn, i) where {T<:BatchList} = batch_list(a, i)
value(::Type{T}, a::BatchColumn, i) where {T<:MapEntries} = T(batch_list(a, i))

function canonical!(owner, ptr)
    err = owner.scan.err
    return keep!(owner, checked(err, @ccall libvortex.vx_array_canonicalize(
        owner.session::Handle, ptr::Handle, err::ErrorRef)::Handle))
end

function storage!(owner, ptr)
    err = owner.scan.err
    storage = checked(err, @ccall libvortex.vx_array_extension_storage(
        ptr::Handle, err::ErrorRef)::Handle)
    return keep!(owner, storage)
end

fixed_width(::Type{<:FixedBinary{N}}) where {N} = N

# Specialize each projection independently even for heterogeneous fields.
@generated function map_fields(f::F, ::Type{R}) where {F,R}
    return Expr(:tuple, [:(f($i, Val($(fieldtype(R, i))))) for i in 1:fieldcount(R)]...)
end
field_type(::Val{T}) where {T} = T

function batch_data!(owner, ::Type{U}, values, len) where {U}
    err = owner.scan.err
    ptr = Ptr{UInt8}(C_NULL)
    if U === Bool
        view = bits(values, err)
        return U, view.ptr, Int(view.offset), nothing
    elseif U === Missing
        return U, ptr, 0, nothing
    elseif U <: Decimal
        isbitstype(U) || throw(ArgumentError("wide decimals require reuse = false"))
        view = checked(err, @ccall libvortex.vx_array_decimal_values(
            values::Handle, err::ErrorRef)::View)
        view.len == Base.checked_mul(len, sizeof(decimal_bits(U))) ||
            throw(VortexError("invalid decimal buffer size"))
        return U, view.ptr, 0, nothing
    elseif U <: Number
        code = findfirst(==(U), PRIMITIVES) - 1
        ok = @ccall libvortex.vx_array_is_primitive(values::Handle, code::Cint)::Bool
        ok || throw(VortexError("primitive column type mismatch"))
        data = checked(err, @ccall libvortex.vx_array_data_ptr_primitive(
            values::Handle, err::ErrorRef)::Ptr{UInt8})
        return U, data, 0, nothing
    elseif U === Text
        return StringView{BatchBytes}, ptr, 0, nothing
    elseif U === Bytes
        return BatchBytes, ptr, 0, nothing
    elseif U <: FixedBinary
        return FixedBinary{fixed_width(U),BatchBytes}, ptr, 0, nothing
    elseif U <: Union{Timestamp,DateTime}
        return U, ptr, 0, batch_column!(owner, Int64, storage!(owner, values))
    elseif U <: Tensor
        storage = canonical!(owner, storage!(owner, values))
        flat = keep!(owner, list_parts(storage, err).elements)
        data = batch_column!(owner, eltype(U), flat)
        return batch_tensor_type(U, data), ptr, 0, data
    elseif U <: Union{Tuple,FixedList}
        flat = keep!(owner, list_parts(values, err).elements)
        data = batch_column!(owner, eltype(U), flat)
        width = U <: Tuple ? fieldcount(U) : fixed_width(U)
        row = U <: Tuple ? NTuple{width,eltype(data)} :
              FixedList{width,eltype(data),typeof(data)}
        return row, ptr, 0, data
    elseif U <: Union{ListView,MapEntries}
        parts = list_parts(values, err)
        keep!(owner, parts.elements)
        keep!(owner, parts.offsets)
        keep!(owner, parts.sizes)
        elements = batch_column!(owner, eltype(U), parts.elements)
        offsets = list_indices!(owner, parts.offsets, len)
        sizes = list_indices!(owner, parts.sizes, len)
        L = BatchList{eltype(elements),typeof(elements)}
        row = U <: MapEntries ? MapEntries{eltype(elements),sorted_keys(U),L} : L
        return row, ptr, 0, (; elements, offsets, sizes)
    elseif U <: NamedTuple
        fields = map_fields(U) do i, T
            field = checked(err, @ccall libvortex.vx_array_get_field(
                values::Handle, (i - 1)::Csize_t, err::ErrorRef)::Handle)
            batch_column!(owner, field_type(T), keep!(owner, field))
        end
        return NamedTuple{fieldnames(U),Tuple{map(eltype, fields)...}}, ptr, 0, fields
    end
    throw(ArgumentError("unsupported borrowed column $U, use reuse = false"))
end

function batch_tensor_type(::Type{<:Tensor{T,N,S,A}}, data) where {T,N,S,A}
    return Tensor{T,N,S,A,typeof(data)}
end
function tensorview(column::BatchColumn{R}) where {R<:Tensor}
    check_live(column.lease)
    return tensor_batch(R, column.children, length(column))
end

function batch_column!(owner, ::Type{T}, ptr) where {T}
    values = canonical!(owner, ptr)
    len = Int(@ccall libvortex.vx_array_len(values::Handle)::Csize_t)
    err = owner.scan.err
    valid = BoolView(C_NULL, 0, 0)
    invalid = false
    if Missing <: T && T !== Missing
        checked(err, @ccall libvortex.vx_array_get_validity(
            values::Handle, owner.validity::Ref{Validity}, err::ErrorRef)::Cvoid)
        mask = owner.validity[]
        if mask.kind == 3
            valid = bits(canonical!(owner, keep!(owner, mask.array)), err)
        end
        invalid = mask.kind == 2
    end
    U = T === Missing ? Missing : Base.nonmissingtype(T)
    R, data, offset, children = batch_data!(owner, U, values, len)
    E = Missing <: T ? Union{Missing,R} : R
    return BatchColumn{E,typeof(children),BatchOwner}(
        Lease(owner, owner.epoch), values, len, data, offset, valid, invalid, children)
end

struct BatchStream{R}
    owner::BatchOwner
    source::Handle
    options::Base.RefValue{ScanOptions}
end

function Base.seekstart(b::BatchStream)
    scan = b.owner.scan
    check_scan(scan)
    next = open_scan(b.source, b.options, scan.err)
    reset!(b.owner)
    @ccall libvortex.vx_partition_free(scan.partition::Handle)::Cvoid
    @ccall libvortex.vx_scan_free(scan.scan::Handle)::Cvoid
    scan.partition = C_NULL
    scan.scan = next
    limit = b.options[].limit
    scan.remaining = iszero(limit) ? typemax(UInt64) : limit
    return b
end

Base.IteratorSize(::Type{<:BatchStream}) = Base.SizeUnknown()
Base.IteratorEltype(::Type{<:BatchStream}) = Base.EltypeUnknown()
Base.deepcopy_internal(::BatchStream, ::IdDict) = throw(ArgumentError("cannot copy a scan"))
Tables.partitions(b::BatchStream) = b

function Base.iterate(b::BatchStream{R}, state = nothing) where {R}
    batch = advance!(b.owner)
    batch == C_NULL && return nothing
    return batch_columns!(b.owner, batch, R), nothing
end

function advance!(owner)
    check_scan(owner.scan)
    reset!(owner)
    batch = next_array!(owner.scan)
    return batch == C_NULL ? batch : keep!(owner, batch)
end

function batch_columns!(owner, batch, ::Type{R}) where {R}
    scan = owner.scan
    err = scan.err
    columns = map_fields(R) do i, T
        ptr = checked(err, @ccall libvortex.vx_array_apply(
            batch::Handle, scan.fields[i]::Handle, err::ErrorRef)::Handle)
        batch_column!(owner, field_type(T), keep!(owner, ptr))
    end
    return NamedTuple{fieldnames(R)}(columns)
end

# Budget one handle for the expression or child, one for its canonical form,
# and two for mixed validity. Count all descendants before the first pull.
function handle_count(T)
    U = Base.nonmissingtype(T)
    T === Missing && return 4
    U <: NamedTuple && return 4 + sum(handle_count, fieldtypes(U); init = 0)
    U <: Union{ListView,MapEntries} && return 8 + handle_count(eltype(U))
    U <: Union{Tuple,FixedList} && return 4 + handle_count(eltype(U))
    U <: Tensor && return 10
    U <: Union{Timestamp,DateTime} && return 8
    return 4
end

function with_reuse(f, session, scan::Batches, source, options)
    R = NamedTuple{scan.schema.names,Tuple{scan.schema.types...}}
    arrays = sizehint!(Handle[], 1 + sum(handle_count, scan.schema.types))
    owner = BatchOwner(scan, session, arrays, Ref{Validity}(), UInt(0))
    try
        return f(BatchStream{R}(owner, source, options))
    finally
        reset!(owner)
    end
end
