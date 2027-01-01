# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

struct WriteColumn{T,N,B,S}
    shape::NTuple{N,Int}
    width::Int
    bits::Val{B}
    scratch::S
end

mutable struct TensorWriter{Names,C,D}
    handle::Handle
    const err::Base.RefValue{Handle}
    const columns::C
    const device::D
    const rows::Int
    const block_rows::Int
    const task::Task
    const sync::Bool
    const streaming::Bool
    position::Int
    complete::Bool
    failed::Bool
end

function write_column(device, data, bits, rows)
    T = eltype(data)
    T in PRIMITIVES || throw(ArgumentError("expected primitive numeric tensors"))
    shape = Base.front(size(data))
    all(>(0), shape) || throw(ArgumentError("expected positive tensor dimensions"))
    width = foldl(Base.checked_mul, shape; init = 1)
    n = Base.checked_mul(width, rows)
    bits isa Integer && (bits == 0 || T <: Unsigned && 1 <= bits < 8 * sizeof(T)) ||
        throw(ArgumentError("invalid bit width $bits for $T"))
    scratch = write_scratch(device, T, Int(bits), n)
    return WriteColumn{T,length(shape),Int(bits),typeof(scratch)}(
        shape, width, Val(Int(bits)), scratch)
end

write_scratch(::Nothing, T, bits, n) = nothing
write_bits(::WriteColumn{T,N,B}) where {T,N,B} = UInt8(B)
empty_tensors(c::WriteColumn{T}) where {T} = tensors(Array{T}(undef, c.shape..., 0))

function open_output(::Nothing, session, path, schema, rows, n, widths, depth, direct, err)
    return GC.@preserve path checked(err, @ccall libvortex.vx_tensor_writer_open(
        session::Handle, View(path)::View, schema::Handle, rows::Csize_t, n::Csize_t,
        widths::Ptr{UInt8}, length(widths)::Csize_t, depth::Csize_t,
        direct::Bool, err::ErrorRef)::Handle)
end

function open_stream(::Nothing, session, dir, schema, rows, n, widths,
                            depth, direct, sync, err)
    return GC.@preserve dir checked(err, @ccall libvortex.vx_tensor_stream_open(
        session::Handle, View(dir)::View, schema::Handle, rows::Csize_t, n::Csize_t,
        widths::Ptr{UInt8}, length(widths)::Csize_t, depth::Csize_t, direct::Bool,
        sync::Bool, err::ErrorRef)::Handle)
end

configure_output(::Nothing, w) = nothing

function commit_block(::Nothing, w)
    checked(w.err, @ccall libvortex.vx_tensor_stream_commit(
        w.handle::Handle, w.err::ErrorRef)::Cint)
end

function close_output(::Nothing, handle)
    @ccall libvortex.vx_tensor_writer_free(handle::Handle)::Cvoid
end

function finish_output(::Nothing, w)
    checked(w.err, @ccall libvortex.vx_tensor_writer_finish(
        w.handle::Handle, w.sync::Bool, w.err::ErrorRef)::Cint)
end

check_input(::Nothing, x) = x isa Array || throw(ArgumentError("expected a dense CPU Array or tensor source"))
check_overflow(::Nothing, columns) = nothing

function submit_column(::Nothing, w, c, x, start, rows)
    bytes = sizeof(eltype(x)) * rows * c.width
    GC.@preserve x checked(w.err, @ccall libvortex.vx_tensor_writer_push(
        w.handle::Handle, pointer(x, 1 + start * c.width)::Ptr{UInt8},
        bytes::Csize_t, w.err::ErrorRef)::Cint)
end

function check_column(device, c::WriteColumn{T}, x, rows) where {T}
    check_input(device, x)
    eltype(x) === T && size(x) == (c.shape..., rows) ||
        throw(ArgumentError("tensor type or batch shape differs from the plan"))
end

# Base.map falls back to allocating temporary storage for long tuples.
# Resolve each pair at compile time, including heterogeneous columns.
@generated function foreach_column(f, columns::Tuple, inputs)
    calls = [:(f(columns[$i], inputs[$i])) for i in 1:fieldcount(columns)]
    return Expr(:block, calls..., nothing)
end

function submit_block(device, w, inputs, start, n)
    foreach_column(w.columns, inputs) do c, x
        submit_column(device, w, c, x, start, n)
    end
end

function write_batch(w, inputs, tail = false)
    w.handle != C_NULL && !w.failed && !(w.streaming && w.complete) || throw(ArgumentError("closed or failed tensor writer"))
    current_task() === w.task || throw(ArgumentError("use the opening task"))
    first(inputs) isa Union{AbstractArray,TensorSource} && ndims(first(inputs)) >= 2 ||
        throw(ArgumentError("expected tensor dimensions and a row axis"))
    rows = last(size(first(inputs)))
    left = w.rows - w.position
    if tail
        w.streaming && 0 < rows < w.block_rows ||
            throw(ArgumentError("expected a short final stream block"))
    elseif w.streaming
        rows > 0 && iszero(rows % w.block_rows) ||
            throw(ArgumentError("streaming batches must contain whole blocks"))
    else
        0 < rows <= left && (rows == left || iszero(rows % w.block_rows)) ||
            throw(ArgumentError("expected whole blocks or the final partial block"))
    end
    foreach_column(w.columns, inputs) do c, x
        check_column(w.device, c, x, rows)
    end
    # Any error after submission starts invalidates the private output.
    w.failed = true
    tail && prepare_tail(w.device, w, rows)
    for start in 0:w.block_rows:(rows - 1)
        n = min(w.block_rows, rows - start)
        submit_block(w.device, w, inputs, start, n)
        if w.streaming
            check_overflow(w.device, w.columns)
            commit_block(w.device, w)
        end
    end
    if w.streaming
        w.complete = tail
        w.failed = false
        return rows
    end
    check_overflow(w.device, w.columns)
    w.position += rows
    if w.position == w.rows
        finish_output(w.device, w)
        w.position = 0
        w.complete = true
    end
    w.failed = false
    return rows
end

function prepare_tail(::Nothing, w, rows)
    checked(w.err, @ccall libvortex.vx_tensor_stream_tail(
        w.handle::Handle, rows::Csize_t, w.err::ErrorRef)::Cint)
end

"""
    finish!(writer, data)

Submit and publish one final short block of a rotating tensor writer. Supply
fewer than `block_rows` samples. Finalization may allocate. A normal do-block
return already finishes any whole blocks.
"""
function finish!(w::TensorWriter{Names}, data::NamedTuple) where {Names}
    keys(data) == Names || throw(ArgumentError("unexpected tensor columns"))
    return write_batch(w, data, true)
end

function finish!(w::TensorWriter, data::Union{AbstractArray,TensorSource})
    length(w.columns) == 1 || throw(ArgumentError("supply all planned tensor columns"))
    return write_batch(w, (data,), true)
end

function write(w::TensorWriter{Names}, data::NamedTuple) where {Names}
    keys(data) == Names || throw(ArgumentError("expected tensor columns $Names in order"))
    return write_batch(w, data)
end

function write(w::TensorWriter, data::Union{AbstractArray,TensorSource})
    length(w.columns) == 1 || throw(ArgumentError("supply all planned tensor columns"))
    return write_batch(w, (data,))
end

function with_writer(f, with_native, device, path, examples;
                     rows = nothing, rows_per_file = nothing, bit_width = (;),
                     block_rows::Integer = 32,
                     io_depth::Integer = 8, direct_io::Bool = true, sync::Bool = true)
    require_stream()
    streaming, total, n, names, columns, empty, bits = writer_plan(
        device, examples, rows, rows_per_file, bit_width, block_rows, io_depth)
    destination = abspath(path)
    function run_writer(file)
        return with_native() do session, err
            schema = table_array(session, empty, err)
            handle = if streaming
                open_stream(device, session, file, schema, total, n, bits,
                            io_depth, direct_io, sync, err)
            else
                open_output(device, session, file, schema, total, n, bits,
                            io_depth, direct_io, err)
            end
            try
                w = TensorWriter{names,typeof(columns),typeof(device)}(
                    handle, err, columns, device, total, n, current_task(), sync,
                    streaming, 0, false, false)
                try
                    configure_output(device, w)
                    value = f(w)
                    if streaming
                        w.failed && throw(ArgumentError("failed tensor stream"))
                        finish_output(device, w)
                    else
                        w.complete && !w.failed && iszero(w.position) ||
                            throw(ArgumentError("incomplete tensor file"))
                    end
                    return value
                finally
                    w.handle = C_NULL
                end
            finally
                close_output(device, handle)
            end
        end
    end
    streaming && return run_writer(destination)
    return mktempdir(dirname(destination)) do dir
        file = joinpath(dir, "data.vortex")
        result = run_writer(file)
        rc = @ccall rename(file::Cstring, destination::Cstring)::Cint
        Base.systemerror("rename", rc != 0)
        return result
    end
end

"""
    tensorwriter(f, path, examples::NamedTuple; rows, rows_per_file, bit_width = (;),
                 block_rows = 32, io_depth = 8, direct_io = true, sync = true)

Plan a Linux file from the types and shapes of dense CPU arrays or
[`tensor_source`](@ref) mappings. The final axis counts samples.
For one file use the example row count or specify the total `rows`.
For indefinite acquisition pass an existing directory and `rows_per_file`
instead. Supply whole blocks. Full files are published automatically and
normal return publishes any remaining blocks. On failure, earlier files
remain readable. At most `io_depth` writes can be outstanding.

Call `Vortex.write(writer, batch)` in the do block. Each named batch
supplies the same fields in order and whole blocks except at EOF. Declare
optional unsigned widths by name, e.g. `bit_width = (images = 12,)`.
Other columns retain their exact primitive bits. Uses the same completion
and publication rules as [`cuwriter`](@ref) and requires no CUDA runtime.
"""
function tensorwriter(f, path::AbstractString, examples::NamedTuple; kwargs...)
    return with_writer(f, with_session, nothing, path, examples; kwargs...)
end

function writer_plan(device, examples, rows, rows_per_file, bit_width, block_rows, io_depth;
                     column_schema = nothing)
    Sys.islinux() || throw(ArgumentError("registered tensor writes require Linux"))
    isempty(examples) && throw(ArgumentError("expected tensor columns"))
    all(x -> x isa Union{AbstractArray,TensorSource} && ndims(x) >= (isnothing(column_schema) ? 2 : 1), examples) ||
        throw(ArgumentError("expected tensor dimensions and a row axis"))
    names = keys(examples)
    count = last(size(first(examples)))
    all(x -> last(size(x)) == count, examples) || throw(ArgumentError("unequal row counts"))
    streaming = !isnothing(rows_per_file)
    streaming && !isnothing(rows) && throw(ArgumentError("choose rows or rows_per_file"))
    total = streaming ? Int(rows_per_file) : Int(something(rows, count))
    total > 0 && block_rows > 0 && io_depth > 0 ||
        throw(ArgumentError("expected positive row count, block and queue sizes"))
    streaming && !iszero(total % block_rows) &&
        throw(ArgumentError("rows_per_file must be a multiple of block_rows"))
    n = Int(min(block_rows, total))
    widths = if bit_width isa Integer && length(examples) == 1
        (bit_width,)
    elseif bit_width isa NamedTuple && all(in(names), keys(bit_width))
        map(name -> get(bit_width, name, 0), names)
    else
        throw(ArgumentError("supply bit widths by tensor column name"))
    end
    columns = map(values(examples), widths) do x, bits
        write_column(device, x, bits, n)
    end
    empty = if !isnothing(column_schema)
        NamedTuple{names}(map(column_schema, keys(examples), columns))
    else
        NamedTuple{names}(map(empty_tensors, columns))
    end
    bits = UInt8[write_bits(c) for c in columns]
    return streaming, total, n, names, columns, empty, bits
end
