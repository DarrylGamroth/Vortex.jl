# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

"""A tagged union member with a schema, a numeric tag, a name and a payload."""
struct UnionValue{Members,Ids,V}
    tag::UInt8
    name::Symbol
    value::V

    function UnionValue{M,Ids,V}(name::Symbol, value) where {M,Ids,V}
        i = findfirst(==(name), fieldnames(M))
        isnothing(i) && throw(ArgumentError("unknown union member $name"))
        return new{M,Ids,V}(Ids[i], name, convert(fieldtype(M, i), value))
    end
end

"""
    uniontype(members::NamedTuple; ids = 0:(length(members) - 1))

Return a concrete tagged value type. For example,
`Event = Vortex.uniontype((count = Int64, label = String); ids = (2, 7))`
allows `Event(:count, 3)`. A nullable member holding `missing` remains distinct
from a missing union row. Use the same type for the whole column.
"""
function uniontype(members::NamedTuple; ids = 0:(length(members) - 1))
    1 <= length(members) <= 256 || throw(ArgumentError("expected 1 to 256 union members"))
    all(T -> T isa Type, members) || throw(ArgumentError("expected member types"))
    length(ids) == length(members) && allunique(ids) &&
        all(id -> id isa Integer && 0 <= id <= 255, ids) ||
        throw(ArgumentError("expected one distinct UInt8 tag per member"))
    M = NamedTuple{keys(members),Tuple{values(members)...}}
    return union_value_type(M, Tuple(UInt8.(ids)))
end

union_value_type(M, ids) = UnionValue{M,ids,Union{fieldtypes(M)...}}
owned_type(::Type{<:UnionValue{M,Ids}}) where {M,Ids} = union_value_type(owned_type(M), Ids)
Base.convert(::Type{U}, x::UnionValue) where {U<:UnionValue} = U(x.name, x.value)
Base.convert(::Type{U}, x::U) where {U<:UnionValue} = x
Base.isequal(x::UnionValue, y::UnionValue) =
    x.tag == y.tag && x.name === y.name && isequal(x.value, y.value)
Base.:(==)(x::UnionValue, y::UnionValue) =
    x.tag == y.tag && x.name === y.name && x.value == y.value
Base.hash(x::UnionValue, h::UInt) = hash((x.tag, x.name, x.value), h)

function union_type(dtype, strict, raw_timestamps)
    ids = Ref{View}()
    fields = @ccall libvortex.vx_dtype_union_fields(dtype::Handle, ids::Ref{View})::Handle
    fields == C_NULL && throw(VortexError("invalid union schema"))
    M = named_tuple_type(fields, strict, raw_timestamps)
    tags = ntuple(i -> unsafe_load(ids[].ptr, i), fieldcount(M))
    return union_value_type(M, tags)
end

function child_arrays(::Type{<:UnionValue{M}}, values, err) where {M}
    function child(slot)
        return NativeArray(checked(err, @ccall libvortex.vx_array_union_child(
            values::Handle, slot::Csize_t, err::ErrorRef)::Handle))
    end
    tags = child(0)
    members = ntuple(i -> VortexArray{fieldtype(M, i)}(child(i)), fieldcount(M))
    return (tags = VortexArray{native_type(tags)}(tags), members = members)
end

function value(::Type{U}, d, i) where {M,Ids,U<:UnionValue{M,Ids}}
    tag = d.children.tags[i + 1]
    slot = findfirst(==(tag), Ids)
    isnothing(slot) && throw(VortexError("invalid union tag $tag"))
    return U(fieldname(M, slot), d.children.members[slot][i + 1])
end

function encode_values(session, column, ::Type{<:UnionValue{M,Ids}}, validity, err) where {M,Ids}
    codes = UInt8[ismissing(x) ? first(Ids) : x.tag for x in column]
    tags = primitive_array(codes, validity, err)
    fields = struct_array(fieldnames(M), NON_NULLABLE, err) do name
        # Inactive slots receive the same placeholders as children of a null struct.
        data = [!ismissing(x) && x.name === name ? x.value : missing for x in column]
        encode(session, data, fieldtype(M, name), err)
    end
    ids = collect(Ids)
    GC.@preserve ids begin
        view = View(pointer(ids), length(ids))
        return NativeArray(checked(err, @ccall libvortex.vx_array_new_union(
            tags::Handle, fields::Handle, view::View, err::ErrorRef)::Handle))
    end
end
