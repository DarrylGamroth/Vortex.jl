# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

struct Bytes <: DenseVector{UInt8}
    owner::NativeArray
    ptr::Ptr{UInt8}
    len::Int
end

Base.size(b::Bytes) = (b.len,)
Base.IndexStyle(::Type{Bytes}) = IndexLinear()
Base.unsafe_convert(::Type{Ptr{UInt8}}, b::Bytes) = b.ptr
@inline function Base.getindex(b::Bytes, i::Int)
    @boundscheck checkbounds(b, i)
    return GC.@preserve b unsafe_load(b.ptr, i)
end

const Text = StringView{Bytes}
# Each pointer borrows from one of these handles. A validity array may itself
# have a compressed encoding and a nonzero bit offset after slicing.
struct Decoded
    values::NativeArray
    mask::Union{Nothing,NativeArray}
    data::Ptr{UInt8}
    offset::Int
    validity::BoolView
    all_invalid::Bool
    children::Any
end

"""
    VortexArray{T} <: AbstractVector{T}

A read-only, one-based column holding a native Vortex array. The first value
access decodes the column and caches its buffers. A contiguous `view` can be
sliced before decoding. Columns and individual byte views outlive the scan.
"""
mutable struct VortexArray{T} <: AbstractVector{T}
    const encoded::NativeArray
    const len::Int
    const lock::ReentrantLock
    @atomic cache::Union{Nothing,Decoded}

    function VortexArray{T}(encoded::NativeArray) where {T}
        len = @ccall libvortex.vx_array_len(encoded::Handle)::Csize_t
        return new{T}(encoded, len, ReentrantLock(), nothing)
    end
end

# The immutable data can share ownership. Duplicating the raw pointer would
# detach it from the finalizer that owns the underlying native array.
Base.deepcopy_internal(x::Union{VortexArray,Bytes}, ::IdDict) = x
Base.size(a::VortexArray) = (a.len,)
Base.IndexStyle(::Type{<:VortexArray}) = IndexLinear()

"""Return whether Julia has cached the decoded buffers for this column."""
isdecoded(a::VortexArray) = (@atomic :acquire a.cache) !== nothing

function slice(array, start, stop, err)
    return NativeArray(checked(err, @ccall libvortex.vx_array_slice(
        array::Handle, start::Csize_t, stop::Csize_t, err::ErrorRef)::Handle))
end

function Base.view(a::VortexArray{T}, rows::UnitRange{Int}) where {T}
    checkbounds(a, rows)
    start = isempty(rows) ? 0 : first(rows) - 1
    return VortexArray{T}(slice(a.encoded, start, start + length(rows), ErrorRef(C_NULL)))
end

function canonical(session, array, err)
    return NativeArray(checked(err, @ccall libvortex.vx_array_canonicalize(
        session::Handle, array::Handle, err::ErrorRef)::Handle))
end

function bits(array, err)
    return checked(err, @ccall libvortex.vx_array_data_ptr_bool(
        array::Handle, err::ErrorRef)::BoolView)
end

# The tuple order matches vx_ptype in vortex.h.
const PRIMITIVES = (UInt8, UInt16, UInt32, UInt64, Int8, Int16, Int32, Int64,
                    Float16, Float32, Float64)

function decode(a::VortexArray{T}) where {T}
    return with_session() do session, err
        values = canonical(session, a.encoded, err)
        if native_type(values) !== T && native_type(values; raw_timestamps = true) !== T
            throw(VortexError("column type mismatch"))
        end
        validity = Ref{Validity}()
        checked(err, @ccall libvortex.vx_array_get_validity(
            values::Handle, validity::Ref{Validity}, err::ErrorRef)::Cvoid)
        mask = nothing
        valid = BoolView(C_NULL, 0, 0)
        if validity[].kind == 3 # VX_VALIDITY_ARRAY
            raw = NativeArray(validity[].array)
            mask = canonical(session, raw, err)
            valid = bits(mask, err)
        end
        U = Base.nonmissingtype(T)
        data = C_NULL
        offset = 0
        if U === Bool
            view = bits(values, err)
            data, offset = view.ptr, view.offset
        elseif U <: Decimal
            view = checked(err, @ccall libvortex.vx_array_decimal_values(
                values::Handle, err::ErrorRef)::View)
            view.len == Base.checked_mul(length(a), sizeof(decimal_bits(U))) ||
                throw(VortexError("invalid decimal buffer size"))
            data = view.ptr
        elseif U <: Number
            data = checked(err, @ccall libvortex.vx_array_data_ptr_primitive(
                values::Handle, err::ErrorRef)::Ptr{UInt8})
        end
        children = child_arrays(U, values, err)
        return Decoded(values, mask, data, offset, valid, validity[].kind == 2, children)
    end
end

@inline function decoded(a)
    cached = @atomic :acquire a.cache
    cached === nothing || return cached
    return lock(a.lock) do
        current = @atomic :acquire a.cache
        current === nothing || return current
        return @atomic :release a.cache = decode(a)
    end
end

@inline bit(ptr, i) = !iszero(unsafe_load(ptr, (i >> 3) + 1) & (1 << (i & 7)))
@inline value(::Type{T}, d, i) where {T<:Number} = unsafe_load(Ptr{T}(d.data), i + 1)
@inline value(::Type{Bool}, d, i) = bit(d.data, i + d.offset)

function value(::Type{T}, d, i) where {T<:Union{Text,Bytes}}
    err = ErrorRef(C_NULL)
    view = if T === Text
        @ccall libvortex.vx_array_utf8_at(d.values::Handle, i::Csize_t, err::ErrorRef)::View
    else
        @ccall libvortex.vx_array_binary_at(d.values::Handle, i::Csize_t, err::ErrorRef)::View
    end
    checked(err, view)
    bytes = Bytes(d.values, view.ptr, view.len)
    return T === Text ? StringView(bytes) : bytes
end

@inline function Base.getindex(a::VortexArray{T}, index::Int) where {T}
    @boundscheck checkbounds(a, index)
    T === Missing && return missing
    d = decoded(a)
    i = index - 1
    GC.@preserve d begin
        if Missing <: T
            d.all_invalid && return missing
            v = d.validity
            v.ptr != C_NULL && !bit(v.ptr, i + Int(v.offset)) && return missing
        end
        return value(Base.nonmissingtype(T), d, i)::T
    end
end

# A list row shares the cached element vector with the other rows.
struct ListView{T} <: AbstractVector{T}
    elements::VortexArray{T}
    start::Int
    len::Int
end
Base.size(v::ListView) = (v.len,)
Base.IndexStyle(::Type{<:ListView}) = IndexLinear()
function Base.getindex(v::ListView, i::Int)
    @boundscheck checkbounds(v, i)
    return v.elements[v.start + i]
end

"""A Vortex list of bytes, distinct from a binary value (`Vector{UInt8}`)."""
struct ByteList <: AbstractVector{UInt8}
    data::Vector{UInt8}
end
Base.size(v::ByteList) = size(v.data)
Base.IndexStyle(::Type{ByteList}) = IndexLinear()
Base.getindex(v::ByteList, i::Int) = v.data[i]
function Base.setindex!(v::ByteList, x, i::Int)
    v.data[i] = x
    return v
end
Base.convert(::Type{ByteList}, v::ListView{UInt8}) = ByteList(collect(v))

"""
    MapEntries(entries; keys_sorted=false)

Ordered map entries with fields `key` and `value`. Repeated keys are preserved.
Set `keys_sorted` only if the entries are already sorted by key.
"""
struct MapEntries{T,Sorted,A<:AbstractVector{T}} <: AbstractVector{T}
    entries::A
end
function MapEntries(entries::AbstractVector{T}; keys_sorted::Bool = false) where {T}
    T <: NamedTuple{(:key, :value)} || throw(ArgumentError("expected key/value entries"))
    return MapEntries{T,keys_sorted,typeof(entries)}(entries)
end
Base.size(m::MapEntries) = size(m.entries)
Base.IndexStyle(::Type{<:MapEntries}) = IndexLinear()
Base.getindex(m::MapEntries, i::Int) = m.entries[i]
function Base.convert(::Type{MapEntries{T,S,Vector{T}}}, m::MapEntries{E,S,ListView{E}}) where {T,S,E}
    return MapEntries(Vector{T}(m.entries); keys_sorted = S)
end
sorted_keys(::Type{<:MapEntries{T,S}}) where {T,S} = S

child_arrays(T, values, err) = nothing

function child_arrays(::Type{T}, values, err) where {T<:NamedTuple}
    return ntuple(fieldcount(T)) do i
        ptr = checked(err, @ccall libvortex.vx_array_get_field(
            values::Handle, (i - 1)::Csize_t, err::ErrorRef)::Handle)
        VortexArray{fieldtype(T, i)}(NativeArray(ptr))
    end
end

function list_parts(values, err)
    return checked(err, @ccall libvortex.vx_array_list_parts(
        values::Handle, err::ErrorRef)::ListParts)
end

function child_arrays(::Type{T}, values, err) where {T<:Union{ListView,MapEntries}}
    parts = list_parts(values, err)
    elements = NativeArray(parts.elements)
    offsets = NativeArray(parts.offsets)
    sizes = NativeArray(parts.sizes)
    return (elements = VortexArray{eltype(T)}(elements),
            offsets = VortexArray{native_type(offsets)}(offsets),
            sizes = VortexArray{native_type(sizes)}(sizes))
end

function value(::Type{T}, d, i) where {T<:NamedTuple}
    return T(map(field -> field[i + 1], d.children))
end

function value(::Type{T}, d, i) where {T<:Tuple}
    width = fieldcount(T)
    return ntuple(j -> d.children[i * width + j], width)
end

function value(::Type{T}, d, i) where {T<:ListView}
    parts = d.children
    start = Int(parts.offsets[i + 1])
    len = Int(parts.sizes[i + 1])
    return T(parts.elements, start, len)
end

function value(::Type{T}, d, i) where {T<:MapEntries}
    return T(value(ListView{eltype(T)}, d, i))
end
