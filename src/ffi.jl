# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

# All packages borrow this one library instance and its opaque handles.
global libvortex::String
global stream_abi::UInt32
global provider::@NamedTuple{core::UInt32, stream::UInt32, cuda::UInt32,
                            duckdb::Union{Bool,Missing}, dataset_clock::Bool,
                            recording_source::Bool, window_batches::Bool,
                            observations::Bool, bounded_observations::Bool,
                            memory_streams::Bool, compression::Bool, window_sql::Bool}

"""
    capabilities()

Return the ABI majors and optional features of the loaded library.
Zero means the stream or CUDA ABI is absent. `duckdb` is `missing` for
older stream providers without a capability query. CUDA reports library
support only. Device availability is independent.
"""
capabilities() = provider

# Native calls and finalizers share one library for the life of the process.
# Reserve the combined ABI before any handles escape, even if CUDA.jl loads later.
const CUDA_ID = Base.PkgId(Base.UUID("052768ef-5323-5732-b1bb-66c8b64840ba"), "CUDA")
const CUDA_JLL_ID = Base.PkgId(Base.UUID("701a9806-864a-4ba1-9992-6e690b7d987a"),
                               "VortexCUDA_jll")

# locate_package searches stacked environments, even with a stop environment
# when an overlay precedes the project. Ask the loader for this project only.
# Keep the internal loader call here and exercise both supported Julia lines.
function project_entry(project, id)
    path = Base.@lock Base.require_lock Base.manifest_uuid_path(project, id)
    path isa String || return nothing
    # Julia 1.10 returns the package root for a standard package layout.
    entry = isdir(path) ? joinpath(path, "src", id.name * ".jl") : path
    return isfile(entry) ? entry : nothing
end

function provider_library()
    default = Vortex_jll.libvortex_ffi
    haskey(ENV, "VORTEX_LIBRARY") && return default
    # Respect existing JLL path preferences, including custom native builds.
    default == joinpath(Vortex_jll.artifact_dir, "lib", "libvortex_ffi.so") || return default

    project = Base.active_project()
    isnothing(project) && return default
    entry = project_entry(project, CUDA_JLL_ID)
    isnothing(entry) && return default
    isnothing(project_entry(project, CUDA_ID)) && return default
    # Resolve the installed artifact without importing either weak dependency.
    # Importing the optional JLL here can break downstream precompilation.
    manifest = joinpath(dirname(dirname(entry)), "Artifacts.toml")
    hash = Artifacts.artifact_hash("VortexCUDA", manifest; pkg_uuid = CUDA_JLL_ID.uuid)
    isnothing(hash) && return default
    path = joinpath(Artifacts.artifact_path(hash), "lib", "libvortex_cuda_ffi.so")
    return isfile(path) ? path : default
end

function __init__()
    global libvortex = provider_library()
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
        bounded_observations = all(name -> Libdl.dlsym_e(lib, name) != C_NULL,
            (:vx_observation_open, :vx_observation_tail, :vx_observation_rows,
             :vx_observation_window, :vx_observation_verify,
             :vx_observation_get_stats, :vx_observation_release, :vx_observation_free))
        memory_streams = all(name -> Libdl.dlsym_e(lib, name) != C_NULL,
            (:vx_history_open, :vx_history_follow, :vx_history_export,
             :vx_history_project, :vx_history_bounds, :vx_history_read,
             :vx_history_release, :vx_history_reader_free, :vx_history_free))
        compression = Libdl.dlsym_e(lib, :vx_recorder_open_encoded) != C_NULL &&
                      Libdl.dlsym_e(lib, :vx_recording_capacity_encoded) != C_NULL
        window_sql = duckdb === true && Libdl.dlsym_e(lib, :vx_window_plan_query) != C_NULL
        return (; core = version, stream = stream_abi, cuda = cuda_version, duckdb,
                dataset_clock = clock, recording_source, window_batches, observations,
                bounded_observations, memory_streams, compression, window_sql)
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
