# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

# All packages borrow this one library instance and its opaque handles.
global libvortex::String
global stream_abi::UInt32
global provider::@NamedTuple{core::UInt32, stream::UInt32, cuda::UInt32,
                            duckdb::Union{Bool,Missing}, dataset_clock::Bool,
                            recording_source::Bool, window_batches::Bool,
                            observations::Bool, compression::Bool, window_sql::Bool}

"""
    capabilities()

Return the ABI majors and optional features of the loaded library.
Zero means the stream or CUDA ABI is absent. `duckdb` is `missing` for
older stream providers without a capability query. CUDA reports library
support only. Device availability is independent.
"""
capabilities() = provider

function __init__()
    global libvortex = Vortex_jll.libvortex_ffi
    version = @ccall libvortex.vx_abi_version()::UInt32
    version == 1 || error("unsupported Vortex ABI $version (expected 1)")
    global stream_abi = @ccall libvortex.vx_stream_abi_version()::UInt32
    global provider = Libdl.dlopen(libvortex) do lib
        cuda = Libdl.dlsym_e(lib, :vx_cuda_abi_version)
        sql = Libdl.dlsym_e(lib, :vx_has_duckdb)
        cuda_version = cuda == C_NULL ? UInt32(0) : ccall(cuda, UInt32, ())
        duckdb = if iszero(stream_abi)
            false
        elseif sql == C_NULL
            missing
        else
            ccall(sql, Bool, ())
        end
        clock = Libdl.dlsym_e(lib, :vx_dataset_clock) != C_NULL
        recording_source = Libdl.dlsym_e(lib, :vx_timeline_source) != C_NULL &&
                           Libdl.dlsym_e(lib, :vx_time_index_source) != C_NULL
        window_batches = Libdl.dlsym_e(lib, :vx_window_plan_open) != C_NULL
        observations = Libdl.dlsym_e(lib, :vx_window_plan_open_v2) != C_NULL &&
                       Libdl.dlsym_e(lib, :vx_key_index_open) != C_NULL
        compression = Libdl.dlsym_e(lib, :vx_recorder_open_encoded) != C_NULL &&
                      Libdl.dlsym_e(lib, :vx_recording_capacity_encoded) != C_NULL
        window_sql = duckdb === true && Libdl.dlsym_e(lib, :vx_window_plan_query) != C_NULL
        return (; core = version, stream = stream_abi, cuda = cuda_version, duckdb,
                dataset_clock = clock, recording_source, window_batches, observations,
                compression, window_sql)
    end
end

function require_stream()
    stream_abi == 1 || throw(VortexError("this operation requires the Vortex stream ABI v1"))
    return nothing
end

const Handle = Ptr{Cvoid}
const ErrorRef = Ref{Handle}

struct View
    ptr::Ptr{UInt8}
    len::Csize_t
end
View(s::String) = View(pointer(s), sizeof(s))

struct SourceOptions
    paths::Ptr{View}
    count::Csize_t
end

struct Selection
    mode::Cint
    indices::Ptr{UInt64}
    count::Csize_t
    bitmap::View
end

struct ScanOptions
    projection::Handle
    filter::Handle
    first::UInt64
    stop::UInt64
    selection::Selection
    limit::UInt64
    ordered::Bool
end

struct ListParts
    elements::Handle
    offsets::Handle
    sizes::Handle
end

struct BoolView
    ptr::Ptr{UInt8}
    len::Csize_t
    offset::Csize_t
end

struct Validity
    kind::Cint
    array::Handle
end

mutable struct NativeArray
    ptr::Handle
    function NativeArray(ptr::Handle)
        ptr == C_NULL && throw(VortexError("missing array handle"))
        return finalizer(new(ptr)) do a
            @ccall libvortex.vx_array_free(a.ptr::Handle)::Cvoid
        end
    end
end

# A copied pointer would outlive the finalizer on its original owner. All
# immutable views, including a single Variant row, can share this handle.
Base.deepcopy_internal(x::NativeArray, ::IdDict) = x

# Pass the owner to ccall so it stays rooted through the native operation.
Base.unsafe_convert(::Type{Handle}, a::NativeArray) = a.ptr

"""An error reported by Vortex while accessing a data source or sink."""
struct VortexError <: Exception
    message::String
end
Base.showerror(io::IO, err::VortexError) = print(io, "Vortex: ", err.message)

function checked(err, value)
    ptr = err[]
    ptr == C_NULL && return value
    err[] = C_NULL
    try
        msg = @ccall libvortex.vx_error_message(ptr::Handle)::View
        throw(VortexError(unsafe_string(msg.ptr, msg.len)))
    finally
        @ccall libvortex.vx_error_free(ptr::Handle)::Cvoid
    end
end

function with_session(f)
    session = @ccall libvortex.vx_session_new()::Handle
    session == C_NULL && throw(VortexError("could not create a session"))
    try
        return f(session, ErrorRef(C_NULL))
    finally
        @ccall libvortex.vx_session_free(session::Handle)::Cvoid
    end
end
