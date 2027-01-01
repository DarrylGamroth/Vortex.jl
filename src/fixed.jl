# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

"""
    FixedBinary(bytes::AbstractVector{UInt8})
    FixedBinary{N}(bytes)

A fixed-width binary value. The width is part of the type and may be zero.
Scan results borrow their bytes from Vortex. Constructing a value from a Julia
vector also shares its storage, so do not resize the vector afterwards.
"""
struct FixedBinary{N,A<:AbstractVector{UInt8}} <: AbstractVector{UInt8}
    data::A

    function FixedBinary{N,A}(data::A) where {N,A<:AbstractVector{UInt8}}
        Base.require_one_based_indexing(data)
        N isa Int && 0 <= N <= typemax(UInt32) || throw(ArgumentError("invalid width"))
        length(data) == N || throw(DimensionMismatch("expected $N bytes"))
        return new{N,A}(data)
    end
end

FixedBinary{N}(bytes::AbstractVector{UInt8}) where {N} = FixedBinary{N,typeof(bytes)}(bytes)
FixedBinary(bytes::AbstractVector{UInt8}) = FixedBinary{length(bytes)}(bytes)
Base.size(::FixedBinary{N}) where {N} = (N,)
Base.IndexStyle(::Type{<:FixedBinary}) = IndexLinear()
Base.getindex(x::FixedBinary, i::Int) = x.data[i]
Base.convert(::Type{FixedBinary{N,Vector{UInt8}}}, x::FixedBinary{N,Bytes}) where {N} =
    FixedBinary(Vector{UInt8}(x.data))

value(::Type{T}, d, i) where {T<:FixedBinary} = T(value(Bytes, d, i))
owned_type(::Type{FixedBinary{N,Bytes}}) where {N} = FixedBinary{N,Vector{UInt8}}

# Match DecimalDType::canonical_values_type. The widest native buffer consists
# of a low UInt128 and a high Int128. Construct a BigInt only on element access.
function decimal_storage(p)
    1 <= p <= 76 || throw(ArgumentError("decimal precision must be in 1:76"))
    p <= 2 && return Int8
    p <= 4 && return Int16
    p <= 9 && return Int32
    p <= 18 && return Int64
    p <= 38 && return Int128
    return BigInt
end

"""
    Decimal(unscaled, precision, scale)
    Decimal{P,S}(unscaled)

An exact fixed-point decimal with value `unscaled * 10^(-scale)`.
For example, `Decimal(12345, 6, 2)` represents 123.45. Use `Rational(x)`
for exact arithmetic. Precision is 1 to 76 and scale is -128 to precision.
"""
struct Decimal{P,S,T<:Integer}
    unscaled::T

    function Decimal{P,S,T}(x::Integer) where {P,S,T<:Integer}
        P isa Int && T === decimal_storage(P) || throw(ArgumentError("invalid storage"))
        S isa Int && -128 <= S <= P || throw(ArgumentError("invalid decimal scale"))
        limit = T(10)^P
        -limit < x < limit || throw(InexactError(:Decimal, Decimal{P,S,T}, x))
        return new{P,S,T}(x)
    end
end

Decimal{P,S}(x::Integer) where {P,S} = Decimal{P,S,decimal_storage(P)}(x)
Decimal(x::Integer, p::Integer, s::Integer) = Decimal{Int(p),Int(s)}(x)

function Base.Rational(x::Decimal{P,S}) where {P,S}
    return BigInt(x.unscaled) * (big(10) // 1)^(-S)
end

Base.:(==)(a::Decimal, b::Decimal) = Rational(a) == Rational(b)
Base.:(==)(a::D, b::D) where {D<:Decimal} = a.unscaled == b.unscaled
Base.isless(a::Decimal, b::Decimal) = isless(Rational(a), Rational(b))
Base.isless(a::D, b::D) where {D<:Decimal} = isless(a.unscaled, b.unscaled)
Base.hash(x::Decimal, h::UInt) = hash(Rational(x), h)

const WideDecimal = Tuple{UInt128,Int128}
decimal_bits(::Type{Decimal{P,S,T}}) where {P,S,T} = T === BigInt ? WideDecimal : T
pack_decimal(x::Integer) = x
pack_decimal(x::BigInt) = (x % UInt128, Int128(x >> 128))
unpack_decimal(x::Integer) = x
unpack_decimal(x::WideDecimal) = (BigInt(x[2]) << 128) + x[1]

function value(::Type{D}, d, i) where {D<:Decimal}
    bits = unsafe_load(Ptr{decimal_bits(D)}(d.data), i + 1)
    return D(unpack_decimal(bits))
end

function encode_values(session, column, ::Type{<:Decimal{P,S}}, validity, err) where {P,S}
    T = decimal_storage(P)
    D = Decimal{P,S,T}
    zero_bits = pack_decimal(D(0).unscaled)
    data = decimal_bits(D)[ismissing(x) ? zero_bits : pack_decimal(x.unscaled) for x in column]
    GC.@preserve data begin
        bytes = View(Ptr{UInt8}(pointer(data)), sizeof(data))
        return NativeArray(checked(err, @ccall libvortex.vx_array_new_decimal(
            session::Handle, bytes::View, P::UInt8, S::Int8,
            validity::Ref{Validity}, err::ErrorRef)::Handle))
    end
end

function encode_values(session, column, ::Type{<:FixedBinary{N}}, validity, err) where {N}
    bytes = zeros(UInt8, Base.checked_mul(length(column), N))
    for (i, row) in enumerate(column)
        ismissing(row) || copyto!(bytes, (i - 1) * N + 1, row, 1, N)
    end
    GC.@preserve bytes begin
        values = View(pointer(bytes), length(bytes))
        return NativeArray(checked(err, @ccall libvortex.vx_array_new_fixed_size_binary(
            values::View, N::UInt32, length(column)::Csize_t,
            validity::Ref{Validity}, err::ErrorRef)::Handle))
    end
end

function scalar(x::FixedBinary, err)
    bytes = Vector{UInt8}(x)
    return checked(err, @ccall libvortex.vx_scalar_new_fixed_size_binary(
        bytes::Ptr{UInt8}, length(bytes)::Csize_t, false::Bool, err::ErrorRef)::Handle)
end

function scalar(x::Decimal{P,S}, err) where {P,S}
    if x.unscaled isa BigInt
        lo, hi = pack_decimal(x.unscaled)
        bits = Ref((htol(lo), htol(hi)))
        return checked(err, @ccall libvortex.vx_scalar_new_decimal_i256_le(
            bits::Ref{WideDecimal}, P::UInt8, S::Int8, false::Bool, err::ErrorRef)::Handle)
    end
    bits = Ref(htol(Int128(x.unscaled)))
    return checked(err, @ccall libvortex.vx_scalar_new_decimal_i128_le(
        bits::Ref{Int128}, P::UInt8, S::Int8, false::Bool, err::ErrorRef)::Handle)
end
