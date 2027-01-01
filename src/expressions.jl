# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

function field_expression(root, name::String)
    expr = GC.@preserve name @ccall libvortex.vx_expression_get_item(
        View(name)::View, root::Handle)::Handle
    expr == C_NULL && throw(ArgumentError("invalid column name"))
    return expr
end

function apply_native(array, expr, err)
    return NativeArray(checked(err, @ccall libvortex.vx_array_apply(
        array::Handle, expr::Handle, err::ErrorRef)::Handle))
end

"""A reusable Vortex expression, bound to the input types when a scan starts."""
struct Expression
    op::Symbol
    args::Tuple
end

"""Refer to a column by name in a scan filter or projection."""
col(name::Union{Symbol,AbstractString}) = Expression(:column, (Symbol(name),))

Base.getindex(x::Expression, name::Union{Symbol,AbstractString}) =
    Expression(:field, (x, Symbol(name)))

"""Sum each tensor or vector row in Float64 when the expression is evaluated."""
tensor_sum(x::Expression) = Expression(:tensor_sum, (x,))

"""Compute the Float64 mean per tensor or vector row. Empty rows yield NaN."""
tensor_mean(x::Expression) = Expression(:tensor_mean, (x,))

"""Test whether a list column contains a scalar value using a native expression."""
list_contains(x::Expression, value) = Expression(:contains, (x, value))

"""Refer to the input vector in an expression passed to [`apply`](@ref)."""
root() = Expression(:root, ())

"""The original one-based UInt64 row number within each partition, before filtering."""
row_number() = Expression(:index, ()) + UInt64(1)

"""Test an expression for null values in Vortex."""
isnull(x::Expression) = Expression(:isnull, (x,))

"""Match a SQL LIKE pattern, with `%` for any sequence and `_` for one character."""
like(x::Expression, pattern::AbstractString; case_insensitive::Bool = false) =
    Expression(:like, (x, String(pattern), case_insensitive))

const Literal = Union{Bool,Signed,Unsigned,AbstractFloat,AbstractString,
                      AbstractVector{UInt8},DateTime,Timestamp,Decimal}
# The index minus one is the corresponding vx_binary_operator discriminant.
const OPERATORS = (:(==), :(!=), :>, :>=, :<, :<=, :&, :|, :+, :-, :*, :/)
for op in OPERATORS
    @eval begin
        Base.$op(a::Expression, b::Union{Expression,Literal}) =
            Expression($(QuoteNode(op)), (a, b))
        Base.$op(a::Literal, b::Expression) = Expression($(QuoteNode(op)), (a, b))
    end
end
Base.:!(x::Expression) = Expression(:!, (x,))

for (T, suffix) in zip((PRIMITIVES..., Bool),
                        (:u8, :u16, :u32, :u64, :i8, :i16, :i32, :i64,
                         :f16_bits, :f32, :f64, :bool))
    name = Symbol(:vx_scalar_new_, suffix)
    abi = T === Float16 ? UInt16 : T
    @eval function scalar(value::$T, err)
        bits = reinterpret($abi, value)
        return @ccall libvortex.$name(bits::$abi, false::Bool)::Handle
    end
end

function scalar(value::Union{DateTime,Timestamp}, err)
    return with_timestamp_dtype(typeof(value), false, err) do dtype
        storage = scalar(ticks(value), err)
        try
            checked(err, @ccall libvortex.vx_scalar_new_extension(
                dtype::Handle, storage::Handle, err::ErrorRef)::Handle)
        finally
            @ccall libvortex.vx_scalar_free(storage::Handle)::Cvoid
        end
    end
end

function scalar(value::AbstractString, err)
    s = String(value)
    return GC.@preserve s checked(err, @ccall libvortex.vx_scalar_new_utf8(
        View(s)::View, false::Bool, err::ErrorRef)::Handle)
end

function scalar(value::AbstractVector{UInt8}, err)
    bytes = Vector{UInt8}(value)
    return checked(err, @ccall libvortex.vx_scalar_new_binary(
        bytes::Ptr{UInt8}, length(bytes)::Csize_t, false::Bool, err::ErrorRef)::Handle)
end
scalar(value, err) = throw(ArgumentError("unsupported literal type $(typeof(value))"))

# Vortex arithmetic requires identical primitive types. Convert implicit literals
# only when exact, so a comparison never silently rounds its threshold.
function operand_type(x::Expression, scope)
    if x.op === :column
        scope isa Tables.Schema || throw(ArgumentError("use root() for a vector"))
        name = only(x.args)
        i = findfirst(==(name), scope.names)
        i === nothing && throw(ArgumentError("unknown column $name"))
        return Base.nonmissingtype(scope.types[i])
    elseif x.op === :variant_get
        return Base.nonmissingtype(x.args[3])
    elseif x.op === :field
        parent, name = x.args
        T = operand_type(parent, scope)
        T <: NamedTuple && hasfield(T, name) || throw(ArgumentError("unknown field $name"))
        return Base.nonmissingtype(fieldtype(T, name))
    elseif x.op === :root
        scope isa Type || throw(ArgumentError("use col(name) for a table"))
        return Base.nonmissingtype(scope)
    elseif x.op in (:tensor_mean, :tensor_sum)
        return Float64
    elseif x.op === :index
        return UInt64
    elseif x.op in (:+, :-, :*, :/)
        a, b = x.args
        return operand_type(a isa Expression ? a : b, scope)
    end
    return Bool
end

function literal(value, T, err)
    if value isa Real && T in PRIMITIVES && !(value isa Bool)
        converted = convert(T, value)
        isequal(value, converted) || throw(InexactError(:literal, T, value))
        value = converted
    end
    ptr = scalar(value, err)
    try
        return checked(err, @ccall libvortex.vx_expression_literal(
            ptr::Handle, err::ErrorRef)::Handle)
    finally
        @ccall libvortex.vx_scalar_free(ptr::Handle)::Cvoid
    end
end

# All expression handles live only until the native scan or array has cloned
# its expression tree. Release partial trees too if binding fails.
function with_expressions(f)
    handles = Handle[]
    try
        return f(handles)
    finally
        for ptr in handles
            @ccall libvortex.vx_expression_free(ptr::Handle)::Cvoid
        end
    end
end

function own!(handles, ptr)
    ptr == C_NULL && throw(ArgumentError("invalid Vortex expression"))
    push!(handles, ptr)
    return ptr
end

function bind!(handles, x::Expression, scope, err)
    op = x.op
    args = x.args
    ptr = if op === :column
        scope isa Tables.Schema || throw(ArgumentError("use root() for a vector"))
        root = own!(handles, @ccall libvortex.vx_expression_root()::Handle)
        field_expression(root, String(only(args)))
    elseif op === :root
        scope isa Type || throw(ArgumentError("use col(name) for a table"))
        @ccall libvortex.vx_expression_root()::Handle
    elseif op === :index
        scope isa Tables.Schema || throw(ArgumentError("row_number requires a scan"))
        @ccall libvortex.vx_expression_row_idx()::Handle
    elseif op === :!
        child = bind!(handles, only(args), scope, err)
        @ccall libvortex.vx_expression_not(child::Handle)::Handle
    elseif op in (:tensor_sum, :tensor_mean)
        child = bind!(handles, only(args), scope, err)
        checked(err, @ccall libvortex.vx_expression_tensor_reduce(
            child::Handle, (op === :tensor_mean)::Bool, err::ErrorRef)::Handle)
    elseif op === :isnull
        child = bind!(handles, only(args), scope, err)
        @ccall libvortex.vx_expression_is_null(child::Handle)::Handle
    elseif op === :variant_get
        child = bind!(handles, args[1], scope, err)
        variant_expression(child, args[2], args[3], err)
    elseif op === :field
        child = bind!(handles, args[1], scope, err)
        field_expression(child, String(args[2]))
    elseif op === :contains
        child = bind!(handles, args[1], scope, err)
        T = operand_type(args[1], scope)
        T <: ListView || throw(ArgumentError("expected a variable-length list"))
        item = own!(handles, literal(args[2], Base.nonmissingtype(eltype(T)), err))
        @ccall libvortex.vx_expression_list_contains(child::Handle, item::Handle)::Handle
    elseif op === :like
        child = bind!(handles, args[1], scope, err)
        pattern = own!(handles, literal(args[2], String, err))
        @ccall libvortex.vx_expression_like(
            child::Handle, pattern::Handle, false::Bool, args[3]::Bool)::Handle
    else
        code = findfirst(==(op), OPERATORS)
        code === nothing && throw(ArgumentError("unknown operator $op"))
        a, b = args
        lhs = a isa Expression ? bind!(handles, a, scope, err) :
              own!(handles, literal(a, operand_type(b, scope), err))
        rhs = b isa Expression ? bind!(handles, b, scope, err) :
              own!(handles, literal(b, operand_type(a, scope), err))
        @ccall libvortex.vx_expression_binary(
            (code - 1)::Cint, lhs::Handle, rhs::Handle)::Handle
    end
    return own!(handles, ptr)
end

function projection!(handles, select::NamedTuple, scope, err)
    isempty(select) && throw(ArgumentError("select must include at least one column"))
    all(x -> x isa Expression, select) ||
        throw(ArgumentError("named projections require a Vortex expression for each field"))
    names = String.(collect(keys(select)))
    fields = Handle[bind!(handles, expr, scope, err) for expr in select]
    GC.@preserve names begin
        views = View.(names)
        return own!(handles, @ccall libvortex.vx_expression_pack(
            views::Ptr{View}, fields::Ptr{Handle}, length(fields)::Csize_t,
            false::Bool)::Handle)
    end
end

"""
    apply(expr, column::VortexArray)

Build a new lazy native array. Use `Vortex.root()` for the input, for example
`Vortex.apply(Vortex.root() + 1, batch.id)`.
"""
function apply(expr::Expression, column::VortexArray{T}) where {T}
    return with_expressions() do handles
        err = ErrorRef(C_NULL)
        bound = bind!(handles, expr, T, err)
        result = apply_native(column.encoded, bound, err)
        expr.op === :root && return VortexArray{T}(result)
        # Field selection inherits the parent's timestamp representation.
        raw_timestamps = expr.op === :field && T !== native_type(column.encoded)
        U = native_type(result; raw_timestamps)
        return VortexArray{U}(result)
    end
end
