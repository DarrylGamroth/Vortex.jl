# SPDX-License-Identifier: Apache-2.0
# Run outside Pkg.test so CUDA stays optional in the ordinary CPU test environment.
using Pkg
using Test

function check_provider(project, mode; override = nothing, load_path = "@:@stdlib")
    @info "Checking Vortex provider" mode
    command = `$(Base.julia_cmd()) --startup-file=no --project=$project $(@__FILE__) $mode`
    withenv("VORTEX_LIBRARY" => override, "JULIA_LOAD_PATH" => load_path) do
        run(command)
    end
end

if isempty(ARGS)
    mktempdir() do project
        Pkg.activate(project)
        Pkg.develop(path = dirname(@__DIR__))
        @test all(dep -> dep.name ∉ ("CUDA", "VortexCUDA_jll"), values(Pkg.dependencies()))
        Pkg.add("Vortex_jll")
        check_provider(project, "cpu")
        cpu_project = mktempdir()
        for name in ("Project.toml", "Manifest.toml")
            cp(joinpath(project, name), joinpath(cpu_project, name))
        end
        Pkg.add("VortexCUDA_jll")
        check_provider(project, "jll-only")
        Pkg.add("CUDA")
        # Both optional packages are installed only in the other environment.
        check_provider(cpu_project, "cpu"; load_path = "$project:@:@stdlib")
        check_provider(cpu_project, "cpu"; load_path = "@:$project:@stdlib")
        check_provider(project, "cuda-first")
        check_provider(project, "cuda-late")
        cpu = readchomp(`$(Base.julia_cmd()) --startup-file=no --project=$project
                          -e "import Vortex_jll; print(Vortex_jll.libvortex_ffi)"`)
        check_provider(project, "override"; override = cpu)
        Pkg.rm("VortexCUDA_jll")
        check_provider(project, "cuda-only")
        @test !isfile(joinpath(project, "LocalPreferences.toml"))
    end
else
    mode = only(ARGS)
    if mode == "cuda-first"
        import CUDA
    end
    import Vortex, Vortex_jll
    if mode != "cuda-first"
        @test isnothing(Base.get_extension(Vortex, :VortexCUDAExt))
    end
    if mode in ("cuda-first", "cuda-late")
        # Keep a CPU result live across a late CUDA import.
        library = Vortex.libvortex
        path = joinpath(mktempdir(), "data.vortex")
        Vortex.write(path, (id = 1:8,))
        data = Vortex.read(path)
        import CUDA
        @test !isnothing(Base.get_extension(Vortex, :VortexCUDAExt))
        @test Vortex.capabilities().cuda == 1
        import VortexCUDA_jll
        @test Vortex.libvortex == library == VortexCUDA_jll.libvortex_cuda_ffi
        @test data.id == Vortex.read(path).id == 1:8
    else
        if mode in ("cuda-only", "override")
            import CUDA
            @test_throws "VortexCUDA_jll" Vortex.cuscan(first, "unused"; select = :id)
            @test_throws "VortexCUDA_jll" Vortex.cuwriter(identity, "unused", (2, 3))
            @test_throws "VortexCUDA_jll" Vortex.cu_dmabuf(0, UInt16, (2, 3))
        end
        @test Vortex.capabilities().cuda == 0
        @test Vortex.libvortex == Vortex_jll.libvortex_ffi
    end
end
