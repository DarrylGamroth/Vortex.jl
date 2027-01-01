# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

function bitmap(f, column)
    bytes = zeros(UInt8, cld(length(column), 8))
    for (i, x) in enumerate(column)
        j = i - 1
        f(x) && (bytes[1 + (j >> 3)] |= UInt8(1) << (j & 7))
    end
    return bytes
end

const NON_NULLABLE = Validity(0, C_NULL)

function bool_array(f, column, validity, err)
    bytes = bitmap(f, column)
    GC.@preserve bytes begin
        view = BoolView(pointer(bytes), length(column), 0)
        return NativeArray(checked(err, @ccall libvortex.vx_array_new_bool(
            view::Ref{BoolView}, validity::Ref{Validity}, err::ErrorRef)::Handle))
    end
end

function primitive_array(data::Vector{T}, validity, err) where {T}
    code = findfirst(==(T), PRIMITIVES) - 1
    return NativeArray(checked(err, @ccall libvortex.vx_array_new_primitive(
        code::Cint, data::Ptr{Cvoid}, length(data)::Csize_t,
        validity::Ref{Validity}, err::ErrorRef)::Handle))
end

function struct_array(f, names, validity, err)
    isempty(names) && throw(ArgumentError("expected at least one field"))
    builder = @ccall libvortex.vx_struct_column_builder_new(
        validity::Ref{Validity}, length(names)::Csize_t)::Handle
    builder == C_NULL && throw(VortexError("cannot create struct builder"))
    try
        for name in names
            field = f(name)
            key = String(name)
            GC.@preserve key checked(err, @ccall libvortex.vx_struct_column_builder_add_field(
                builder::Handle, View(key)::View, field::Handle, err::ErrorRef)::Cvoid)
        end
    catch
        @ccall libvortex.vx_struct_column_builder_free(builder::Handle)::Cvoid
        rethrow()
    end
    # Finalize consumes the builder even on failure.
    return NativeArray(checked(err, @ccall libvortex.vx_struct_column_builder_finalize(
        builder::Handle, err::ErrorRef)::Handle))
end

function encode(session, column, T, err)
    if T === Missing
        return NativeArray(@ccall libvortex.vx_array_new_null(length(column)::Csize_t)::Handle)
    end
    U = Base.nonmissingtype(T)
    U === Union{} && throw(ArgumentError("empty column needs a concrete element type"))
    mask = nothing
    validity = NON_NULLABLE
    if Missing <: T
        if any(ismissing, column)
            mask = bool_array(!ismissing, column, NON_NULLABLE, err)
            validity = Validity(3, mask.ptr)
        else
            validity = Validity(1, C_NULL)
        end
    end
    # Validity contains a raw pointer. Each constructor clones its mask.
    return GC.@preserve mask encode_values(session, column, U, validity, err)
end

function encode_values(session, column, T, validity, err)
    if T === Bool
        return bool_array(x -> coalesce(x, false), column, validity, err)
    elseif T in PRIMITIVES
        data = column isa Vector{T} ? column : T[coalesce(x, zero(T)) for x in column]
        return primitive_array(data, validity, err)
    elseif T <: Union{DateTime,Timestamp}
        isconcretetype(T) || throw(ArgumentError("use a single timestamp unit and time zone"))
        data = Int64[ismissing(x) ? 0 : ticks(x) for x in column]
        storage = primitive_array(data, validity, err)
        return with_timestamp_dtype(T, validity.kind != 0, err) do dtype
            NativeArray(checked(err, @ccall libvortex.vx_array_new_extension(
                dtype::Handle, storage::Handle, err::ErrorRef)::Handle))
        end
    elseif T <: NamedTuple
        T === NamedTuple && throw(ArgumentError("struct rows must have the same field names"))
        return struct_array(fieldnames(T), validity, err) do name
            # Ignore placeholders under null parents without changing the
            # declared nullability of the child.
            child = [ismissing(x) ? missing : getfield(x, name) for x in column]
            U = fieldtype(T, name)
            # Julia can infer only the names when rows differ in field nullability.
            if U === Any
                U = eltype([getfield(x, name) for x in skipmissing(column)])
            end
            encode(session, child, U, err)
        end
    elseif T <: Union{Tuple,FixedList}
        if T <: Tuple
            width = fieldcount(T)
            width > 0 && all(==(fieldtype(T, 1)), fieldtypes(T)) ||
                throw(ArgumentError("fixed-size lists require a nonempty homogeneous tuple"))
        else
            width = fixed_width(T)
        end
        U = eltype(T)
        flat = Union{Missing,U}[]
        for row in column
            for i in 1:width
                push!(flat, ismissing(row) ? missing : row[i])
            end
        end
        return fixed_list_array(session, flat, U, width, length(column), validity, err)
    elseif T <: Union{AbstractDict,MapEntries}
        if T <: AbstractDict
            E = NamedTuple{(:key, :value),Tuple{keytype(T),valtype(T)}}
            entries = map(column) do x
                ismissing(x) ? missing : E[(key = k, value = v) for (k, v) in x]
            end
            list = encode_values(session, entries, Vector{E}, validity, err)
            sorted = false
        else
            list = encode_values(session, column, Vector{eltype(T)}, validity, err)
            sorted = sorted_keys(T)
        end
        return NativeArray(checked(err, @ccall libvortex.vx_array_new_map(
            session::Handle, list::Handle, sorted::Bool, err::ErrorRef)::Handle))
    elseif T <: Tensor
        throw(ArgumentError("use a single tensor shape and element type"))
    elseif T <: Union{FixedBinary,Decimal}
        throw(ArgumentError("use a single binary width or decimal precision and scale"))
    elseif T <: Union{AbstractString,AbstractVector}
        text = T <: AbstractString
        binary = T <: AbstractVector{UInt8} && !(T <: Union{ListView,ByteList})
        flat = text || binary ? UInt8[] : eltype(T)[]
        offsets = Int64[0]
        for x in column
            if !ismissing(x)
                if text
                    str = x isa Union{String,Text,SubString{String}} ? x : String(x)
                    isvalid(str) || throw(ArgumentError("invalid UTF-8"))
                    append!(flat, codeunits(str))
                else
                    append!(flat, x)
                end
            end
            push!(offsets, length(flat))
        end
        starts = primitive_array(offsets, NON_NULLABLE, err)
        if text || binary
            GC.@preserve flat begin
                bytes = View(pointer(flat), length(flat))
                return NativeArray(checked(err, @ccall libvortex.vx_array_new_varbin(
                    session::Handle, starts::Handle, bytes::View, text::Bool,
                    validity::Ref{Validity}, err::ErrorRef)::Handle))
            end
        end
        elements = encode(session, flat, eltype(T), err)
        return NativeArray(checked(err, @ccall libvortex.vx_array_new_list(
            session::Handle, elements::Handle, starts::Handle,
            validity::Ref{Validity}, err::ErrorRef)::Handle))
    end
    throw(ArgumentError("unsupported column type $T"))
end

function file_sink(session, path, dtype, err)
    return GC.@preserve path checked(err, @ccall libvortex.vx_array_sink_open_file(
        session::Handle, View(path)::View, dtype::Handle, err::ErrorRef)::Handle)
end

function write_array(open_sink, session, path::String, array, err)
    dtype = @ccall libvortex.vx_array_dtype(array::Handle)::Handle
    sink = try
        open_sink(session, path, dtype, err)
    finally
        @ccall libvortex.vx_dtype_free(dtype::Handle)::Cvoid
    end
    try
        checked(err, @ccall libvortex.vx_array_sink_push(
            sink::Handle, array::Handle, err::ErrorRef)::Cvoid)
    catch
        @ccall libvortex.vx_array_sink_abort(sink::Handle)::Cvoid
        rethrow()
    end
    checked(err, @ccall libvortex.vx_array_sink_close(sink::Handle, err::ErrorRef)::Cvoid)
end

"""
    Vortex.write(path, table; edition = nothing)

Write a Tables.jl source to a local file, replacing any existing contents.
Copy columns into native buffers before opening the sink. Return `path` on success.
Use `edition = "preview"` for fixed-size binary or `edition = "unstable"` for unions.
"""
function write(path::AbstractString, table; edition::Union{Nothing,AbstractString} = nothing)
    with_session() do session, err
        if edition !== nothing
            name = String(edition)
            GC.@preserve name checked(err, @ccall libvortex.vx_session_enable_edition(
                session::Handle, View(name)::View, err::ErrorRef)::Cint)
        end
        array = table_array(session, table, err)
        write_array(file_sink, session, String(path), array, err)
    end
    return path
end

function table_array(session, table, err)
    columns = Tables.columntable(table)
    isempty(columns) && throw(ArgumentError("expected at least one column"))
    n = length(first(columns))
    all(col -> length(col) == n, columns) || throw(ArgumentError("unequal column lengths"))
    return struct_array(keys(columns), NON_NULLABLE, err) do name
        col = columns[name]
        encode(session, col, eltype(col), err)
    end
end
