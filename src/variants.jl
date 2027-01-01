# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

struct VariantStep
    field::View
    index::UInt64
end
VariantStep(key::Int) = VariantStep(View(C_NULL, 0), key - 1)
VariantStep(key::String) = VariantStep(View(key), 0)

struct VariantRow
    array::NativeArray
    index::Int
end

"""
    Variant(x)

Wrap a JSON-compatible Julia value for storage as a native Vortex Variant.
Use `Variant(nothing)` for a present null and `missing` for an absent row.
A scanned variant keeps its native row alive. Use `v[]` to unpack the value
or [`variant_get`](@ref) to extract only a typed path.
"""
struct Variant{A}
    data::A
    Variant{A}(x) where {A} = new{A}(x)
end

const VariantView = Variant{VariantRow}
const OwnedVariant = Variant{Any}

Variant(x) = OwnedVariant(document(x))
document(::Nothing) = nothing
document(x::Bool) = x
document(x::AbstractString) = String(x)
document(x::Integer) = Int64(x)
function document(x::AbstractFloat)
    isfinite(x) || throw(ArgumentError("expected a finite JSON number"))
    return Float64(x)
end
document(::AbstractVector{UInt8}) =
    throw(ArgumentError("binary variant payloads cannot be written as JSON arrays"))
document(x::Union{Tuple,AbstractVector}) = Any[document(item) for item in x]
function document(x::Union{NamedTuple,AbstractDict})
    result = Dict{String,Any}()
    for (name, item) in pairs(x)
        name isa Union{Symbol,AbstractString} || throw(ArgumentError("expected string keys"))
        key = String(name)
        haskey(result, key) && throw(ArgumentError("duplicate key $key"))
        result[key] = document(item)
    end
    return result
end
document(x) = throw(ArgumentError("unsupported variant value $(typeof(x))"))

value(::Type{VariantView}, d, i) = VariantView(VariantRow(d.values, i))
owned_type(::Type{VariantView}) = OwnedVariant
Base.convert(::Type{OwnedVariant}, x::VariantView) = OwnedVariant(x[])
Base.isequal(a::Variant, b::Variant) = isequal(a[], b[])
Base.:(==)(a::Variant, b::Variant) = a[] == b[]
Base.hash(x::Variant, h::UInt) = hash(x[], h)

# Only unpack the full document on explicit access or eager read.
unpack(x) = convert(owned_type(typeof(x)), x)
unpack(::Missing) = nothing
unpack(x::Variant) = x[]
unpack(x::ListView) = Any[unpack(v) for v in x]
unpack(x::NamedTuple) = Dict{String,Any}(String(k) => unpack(v) for (k, v) in pairs(x))

Base.getindex(x::OwnedVariant) = x.data
function Base.getindex(x::VariantView)
    row = x.data
    payload = with_session() do session, err
        NativeArray(checked(err, @ccall libvortex.vx_array_variant_value(
            session::Handle, row.array::Handle, row.index::Csize_t, err::ErrorRef)::Handle))
    end
    return unpack(only(VortexArray{native_type(payload)}(payload)))
end

# Retain native storage for scanned columns, including non-JSON variant values.
function encode(session, column::VortexArray{T}, ::Type{T}, err) where {T<:Union{Missing,VariantView}}
    return column.encoded
end

function encode_values(session, column, ::Type{<:Variant}, validity, err)
    # Keep the outer validity independent of JSON nulls.
    docs = String[ismissing(x) ? "null" : JSON.json(document(x[])) for x in column]
    strings = encode_values(session, docs, String, validity, err)
    return NativeArray(checked(err, @ccall libvortex.vx_array_variant_from_json(
        session::Handle, strings::Handle, err::ErrorRef)::Handle))
end

# Vortex's fallback row builder cannot construct unions or fixed-size binary,
# even when nested in a container.
function check_variant_target(T)
    U = Base.nonmissingtype(T)
    if U === Union{} || U <: Union{UnionValue,FixedBinary}
        throw(ArgumentError("unsupported variant extraction type $T"))
    elseif U <: Union{NamedTuple,Tuple}
        foreach(check_variant_target, fieldtypes(U))
    elseif U <: AbstractDict
        check_variant_target(keytype(U))
        check_variant_target(valtype(U))
    elseif U <: AbstractVector
        check_variant_target(eltype(U))
    end
    return nothing
end

"""
    variant_get(input, path, T = Variant)

Extract a Variant path as a nullable value of type `T`. Input can be an expression,
a scanned column, or one Variant. Use a field name, a one-based list index, or
a tuple of steps. An empty tuple selects the whole value. Missing paths and failed
casts produce `missing`. Omit `T` to keep the result as a Variant.
"""
function variant_get(x::Expression, path, T::Type = Variant)
    check_variant_target(T)
    steps = path isa Union{Tuple,AbstractVector} ? Tuple(path) : (path,)
    keys = map(steps) do step
        step isa Union{Symbol,AbstractString} && return String(step)
        step isa Integer && !(step isa Bool) && step > 0 && return Int(step)
        throw(ArgumentError("expected a field name or positive list index"))
    end
    return Expression(:variant_get, (x, keys, T))
end

function variant_get(column::VortexArray{V}, path, T::Type = Variant) where {V}
    Base.nonmissingtype(V) <: Variant || throw(ArgumentError("expected a variant column"))
    return apply(variant_get(root(), path, T), column)
end

function variant_get(x::Variant, path, T::Type = Variant)
    array = if x isa VariantView
        slice(x.data.array, x.data.index, x.data.index + 1, ErrorRef(C_NULL))
    else
        with_session() do session, err
            encode(session, [x], typeof(x), err)
        end
    end
    result = only(variant_get(VortexArray{native_type(array)}(array), path, T))
    return x isa VariantView ? result : convert(owned_type(typeof(result)), result)
end
Base.getindex(x::Variant, step, rest...) = variant_get(x, (step, rest...))

function variant_expression(child, keys, T, err)
    # An empty typed column reuses the writer's recursive dtype construction.
    dtype = if T === Variant
        C_NULL
    else
        with_session() do session, local_err
            array = encode(session, T[], T, local_err)
            @ccall libvortex.vx_array_dtype(array::Handle)::Handle
        end
    end
    try
        GC.@preserve keys begin
            steps = VariantStep[VariantStep(key) for key in keys]
            return checked(err, @ccall libvortex.vx_expression_variant_get(
                child::Handle, steps::Ptr{VariantStep}, length(steps)::Csize_t,
                dtype::Handle, err::ErrorRef)::Handle)
        end
    finally
        @ccall libvortex.vx_dtype_free(dtype::Handle)::Cvoid
    end
end
