# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

const TIME_UNITS = (:ns, :us, :ms, :s)
const EPOCH_MS = Dates.value(DateTime(1970))

"""
    Timestamp(ticks, unit; timezone=nothing)

An exact signed Unix timestamp with unit `:s`, `:ms`, `:us` or `:ns`.
The optional time zone identifies the interpretation of the instant. No local
time conversion occurs. Use `raw_timestamps = true` when reading to retain
this representation for unzoned milliseconds too.
"""
struct Timestamp{Unit,Zone}
    ticks::Int64
    function Timestamp{U,Z}(ticks::Integer) where {U,Z}
        U in TIME_UNITS || throw(ArgumentError("invalid timestamp unit $U"))
        Z === nothing || (Z isa Symbol && Z != Symbol("")) ||
            throw(ArgumentError("invalid time zone"))
        return new{U,Z}(ticks)
    end
end

function Timestamp(ticks::Integer, unit::Symbol; timezone = nothing)
    zone = timezone === nothing ? nothing : Symbol(timezone)
    return Timestamp{unit,zone}(ticks)
end

datetime(ms) = DateTime(Dates.UTM(Base.checked_add(EPOCH_MS, ms)))
ticks(t::DateTime) = Base.checked_sub(Dates.value(t), EPOCH_MS)
ticks(t::Timestamp) = t.ticks
timestamp_info(::Type{DateTime}) = (:ms, nothing)
timestamp_info(::Type{Timestamp{U,Z}}) where {U,Z} = (U, Z)
Base.isless(a::T, b::T) where {T<:Timestamp} = isless(a.ticks, b.ticks)

function with_timestamp_dtype(f, T, nullable, err)
    unit, zone = timestamp_info(T)
    code = findfirst(==(unit), TIME_UNITS) - 1
    name = zone === nothing ? "" : String(zone)
    dtype = GC.@preserve name checked(err, @ccall libvortex.vx_dtype_new_timestamp(
        code::UInt8, View(name)::View, nullable::Bool, err::ErrorRef)::Handle)
    try
        return f(dtype)
    finally
        @ccall libvortex.vx_dtype_free(dtype::Handle)::Cvoid
    end
end

function timestamp_type(dtype, raw_timestamps)
    unit = Ref{UInt8}()
    zone = Ref{View}()
    ok = @ccall libvortex.vx_dtype_timestamp_info(
        dtype::Handle, unit::Ref{UInt8}, zone::Ref{View})::Bool
    ok || return Any
    u = TIME_UNITS[unit[] + 1]
    z = zone[].len == 0 ? nothing : Symbol(unsafe_string(zone[].ptr, zone[].len))
    return !raw_timestamps && u === :ms && z === nothing ? DateTime : Timestamp{u,z}
end

# Every call consumes its owned dtype, including failed and recursive lookups.
function julia_type(dtype; strict = true, raw_timestamps = false)
    dtype == C_NULL && throw(VortexError("missing dtype"))
    try
        tag = Ref{Cint}()
        known = @ccall libvortex.vx_dtype_try_get_variant(
            dtype::Handle, tag::Ref{Cint})::Bool
        T = known ? base_type(dtype, tag[], strict, raw_timestamps) : Any
        strict && T === Any && throw(ArgumentError("unsupported Vortex dtype"))
        nullable = @ccall libvortex.vx_dtype_is_nullable(dtype::Handle)::Bool
        return nullable ? Union{Missing,T} : T
    finally
        @ccall libvortex.vx_dtype_free(dtype::Handle)::Cvoid
    end
end

function base_type(dtype, tag, strict, raw_timestamps)
    tag == 0 && return Missing
    tag == 1 && return Bool
    if tag == 2
        code = @ccall libvortex.vx_dtype_primitive_ptype(dtype::Handle)::Cint
        return PRIMITIVES[code + 1]
    end
    tag == 3 && return Text
    tag == 4 && return Bytes
    tag == 5 && return struct_type(dtype, strict, raw_timestamps)
    if tag == 6
        child = @ccall libvortex.vx_dtype_list_element(dtype::Handle)::Handle
        return ListView{julia_type(child; strict, raw_timestamps)}
    end
    if tag == 7
        T = timestamp_type(dtype, raw_timestamps)
        return T === Any ? tensor_type(dtype) : T
    end
    if tag == 8
        p = Int(@ccall libvortex.vx_dtype_decimal_precision(dtype::Handle)::UInt8)
        s = Int(@ccall libvortex.vx_dtype_decimal_scale(dtype::Handle)::Int8)
        return Decimal{p,s,decimal_storage(p)}
    elseif tag == 9
        width = @ccall libvortex.vx_dtype_fixed_size_list_size(dtype::Handle)::UInt32
        child = @ccall libvortex.vx_dtype_fixed_size_list_element(dtype::Handle)::Handle
        return fixed_list_type(Int(width), julia_type(child; strict, raw_timestamps))
    elseif tag == 10
        width = @ccall libvortex.vx_dtype_fixed_size_binary_width(dtype::Handle)::UInt32
        return FixedBinary{Int(width),Bytes}
    elseif tag == 11
        sorted = Ref{Bool}()
        child = @ccall libvortex.vx_dtype_map_entries(
            dtype::Handle, sorted::Ref{Bool})::Handle
        entry = julia_type(child; strict, raw_timestamps)
        return MapEntries{entry,sorted[],ListView{entry}}
    elseif tag == 12
        return union_type(dtype, strict, raw_timestamps)
    elseif tag == 13
        return VariantView
    end
    return Any
end

function struct_type(dtype, strict, raw_timestamps)
    fields = @ccall libvortex.vx_dtype_struct_dtype(dtype::Handle)::Handle
    return named_tuple_type(fields, strict, raw_timestamps)
end

function named_tuple_type(fields, strict, raw_timestamps)
    try
        n = Int(@ccall libvortex.vx_struct_fields_nfields(fields::Handle)::UInt64)
        names = Symbol[]
        types = Type[]
        for i in 0:(n - 1)
            name = @ccall libvortex.vx_struct_fields_field_name(
                fields::Handle, i::Csize_t)::View
            push!(names, Symbol(unsafe_string(name.ptr, name.len)))
            child = @ccall libvortex.vx_struct_fields_field_dtype(
                fields::Handle, i::Csize_t)::Handle
            push!(types, julia_type(child; strict, raw_timestamps))
        end
        return NamedTuple{Tuple(names),Tuple{types...}}
    finally
        @ccall libvortex.vx_struct_fields_free(fields::Handle)::Cvoid
    end
end

function table_schema(dtype; kwargs...)
    T = julia_type(dtype; kwargs...)
    T <: NamedTuple || throw(ArgumentError("expected a non-nullable top-level struct"))
    fieldcount(T) > 0 || throw(ArgumentError("expected at least one column"))
    return Tables.Schema(T)
end

function native_type(array; raw_timestamps = false)
    dtype = @ccall libvortex.vx_array_dtype(array::Handle)::Handle
    return julia_type(dtype; raw_timestamps)
end

function child_arrays(::Type{T}, values, err) where {T<:Union{DateTime,Timestamp}}
    ptr = checked(err, @ccall libvortex.vx_array_extension_storage(
        values::Handle, err::ErrorRef)::Handle)
    storage = NativeArray(ptr)
    return VortexArray{native_type(storage)}(storage)
end
value(::Type{DateTime}, d, i) = datetime(d.children[i + 1])
value(::Type{T}, d, i) where {T<:Timestamp} = T(d.children[i + 1])
