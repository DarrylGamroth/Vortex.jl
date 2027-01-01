# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

# Keep small fixed-size lists as tuples. For wide rows avoid compiling or
# materializing one tuple field per element. Width zero also needs a type tag
# because Tuple{} drops the element type.
struct FixedList{W,T,A<:AbstractVector{T}} <: AbstractVector{T}
    elements::A
    start::Int
end
Base.size(::FixedList{W}) where {W} = (W,)
Base.IndexStyle(::Type{<:FixedList}) = IndexLinear()
function Base.getindex(row::FixedList, i::Int)
    @boundscheck checkbounds(row, i)
    return row.elements[row.start + i]
end

function fixed_list_type(width, T)
    1 <= width <= 32 && return NTuple{width,T}
    return FixedList{width,T,VortexArray{T}}
end
function owned_type(::Type{<:FixedList{W,T}}) where {W,T}
    E = owned_type(T)
    return FixedList{W,E,Vector{E}}
end
function Base.convert(::Type{FixedList{W,T,Vector{T}}},
                      row::FixedList{W,E,VortexArray{E}}) where {W,T,E}
    return FixedList{W,T,Vector{T}}(Vector{T}(row), 0)
end

function child_arrays(::Type{T}, values, err) where {T<:Union{Tuple,FixedList}}
    return VortexArray{eltype(T)}(NativeArray(list_parts(values, err).elements))
end

function value(::Type{R}, d, i) where {W,R<:FixedList{W}}
    return R(d.children, i * W)
end

struct Samples{W,T,A<:AbstractVector{T}} <: AbstractVector{FixedList{W,T,A}}
    elements::A
    len::Int
end
Base.size(x::Samples) = (x.len,)
Base.IndexStyle(::Type{<:Samples}) = IndexLinear()
function Base.getindex(x::Samples{W}, i::Int) where {W}
    @boundscheck checkbounds(x, i)
    return eltype(x)(x.elements, (i - 1) * W)
end

"""
    samples(array)

Present a numeric array as a Tables.jl column of fixed-size lists. The last axis
indexes samples. Each sample uses Julia column-major order. Vortex stores the
flattened width, so keep the logical dimensions for use with [`sampleview`](@ref).
"""
function samples(array::AbstractArray{T,N}) where {T,N}
    N >= 2 || throw(ArgumentError("expected sample dimensions and a final sample axis"))
    T in PRIMITIVES || throw(ArgumentError("expected primitive numeric elements"))
    Base.require_one_based_indexing(array)
    width = foldl(Base.checked_mul, Base.front(size(array)); init = 1)
    width <= typemax(UInt32) || throw(ArgumentError("sample width exceeds UInt32"))
    data = vec(array)
    return Samples{width,T,typeof(data)}(data, size(array, N))
end

"""
    sampleview(column, dims...)

Reshape the shared elements of a non-nullable fixed-size list column from
`scan` to `(dims..., length(column))`. No Julia copy of the elements is made.
"""
function sampleview(column::VortexArray{T}, dims::Int...) where {T<:Union{Tuple,FixedList}}
    width = T <: Tuple ? fieldcount(T) : fixed_width(T)
    all(>=(0), dims) && foldl(Base.checked_mul, dims; init = 1) == width ||
        throw(DimensionMismatch("expected $width elements per sample"))
    elements = decoded(column).children::VortexArray{eltype(T)}
    return reshape(elements, dims..., length(column))
end
fixed_width(::Type{<:FixedList{W}}) where {W} = W

function fixed_list_array(session, flat, T, width, len, validity, err)
    elements = encode(session, flat, T, err)
    return NativeArray(checked(err, @ccall libvortex.vx_array_new_fixed_size_list(
        elements::Handle, width::UInt32, len::Csize_t,
        validity::Ref{Validity}, err::ErrorRef)::Handle))
end

function encode_values(session, x::Samples{W,T}, ::Type{<:FixedList}, validity, err) where {W,T}
    return fixed_list_array(session, x.elements, T, W, length(x), validity, err)
end
