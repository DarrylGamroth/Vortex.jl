# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

using Test
import Aqua
using Dates: DateTime
using StringViews: StringView
import Tables
import Vortex

@testset "Native provider" begin
    info = Vortex.capabilities()
    @test info.core == 1
    @test info.stream == Vortex.stream_abi
    @test info.cuda in (0, 1)
    if !haskey(ENV, "VORTEX_LIBRARY")
        @test info.bounded_observations
        @test info.memory_streams
    end
    @test !iszero(info.stream) || info.duckdb === false
    @test (@allocated Vortex.capabilities()) == 0
end

@testset "Tables.jl round trips" begin
    mktempdir() do dir
        path = joinpath(dir, "tést.vortex")
        table = (id = 1:10, temperature = Union{Float32,Missing}[missing, 2:10...],
                 flags = Union{Bool,Missing}[true, false, missing, trues(6)..., false],
                 valid = Union{Missing,Int16}[1:10...], absent = fill(missing, 10),
                 readings = fill!(Vector{Union{Float64,Missing}}(undef, 10), missing),
                 city = Union{Missing,String}["", missing, "東京", "a\0b", fill("Å", 6)...],
                 raw = [UInt8[0, 0xff, i] for i in 1:10])
        @test Vortex.write(path, table) == path
        result = Vortex.read(path)
        @test isequal(result, table)
        @test Tables.schema(result) == Tables.schema(table)
        @test isequal(Vortex.read(path; select = ["city", :id], limit = 3),
                      (city = table.city[1:3], id = [1, 2, 3]))
        @test Vortex.read(path; select = :id).id == 1:10
        Vortex.write(path, [(id = UInt32(42), label = "one")])
        @test Vortex.read(path) == (id = UInt32[42], label = ["one"])
    end
end

@testset "Borrowed columns and escaped values" begin
    mktempdir() do dir
        path = joinpath(dir, "views.vortex")
        labels = ["short", "a longer string with unicode αβ", ""]
        Vortex.write(path, (id = Int8[1, 2, 3], label = labels))
        ids, iterator = Vortex.scan(path) do batches
            task = @async try
                iterate(batches)
            catch err
                err
            end
            @test fetch(task) isa ArgumentError
            batch = first(Tables.partitions(batches))
            @test Tables.schema(batch) == Tables.schema(batches)
            @test Tables.istable(batch)
            @test_throws BoundsError batch.id[0]
            @test_throws BoundsError batch.label[4]
            @test_throws Base.CanonicalIndexError setindex!(batch.id, 5, 2)
            @test batch.label[3] == ""
            return batch.id, batches
        end
        GC.gc()
        @test ids == [1, 2, 3]
        short, long = Vortex.scan(path; select = :label) do batches
            strings = first(batches).label
            a, b = strings[1], strings[2]
            @test pointer(a) == pointer(strings[1])
            @test pointer(b) == pointer(strings[2])
            return a, b
        end
        GC.gc()
        @test short isa StringView && short == labels[1]
        @test long isa StringView && String(long) == labels[2]
        @test_throws ArgumentError iterate(iterator)
        @test_throws ErrorException Vortex.scan(path) do batches
            first(batches)
            error("early exit")
        end
    end
end

@testset "Empty tables, partitions and failures" begin
    mktempdir() do dir
        path = joinpath(dir, "part1.vortex")
        table = (a = Float16[], b = Union{String,Missing}[], c = Bool[])
        Vortex.write(path, table)
        @test Tables.schema(Vortex.read(path)) == Tables.schema(table)
        Vortex.write(path, (i = UInt16[1, 2],))
        Vortex.write(joinpath(dir, "part2.vortex"), (i = UInt16[3],))
        # Glob matches follow filesystem discovery order. Each file stays ordered.
        glob = joinpath(dir, "part*.vortex")
        @test Vortex.read(glob).i in ([1, 2, 3], [3, 1, 2])
        Vortex.write(joinpath(dir, "part3.vortex"), (other = ["different schema"],))
        @test_throws Vortex.VortexError Vortex.read(glob)
        @test_throws ArgumentError Vortex.read(path; select = [:i, :i])
        @test_throws ArgumentError Vortex.read(path; limit = 0)
        @test_throws Vortex.VortexError Vortex.read(path; select = :unknown)
        @test_throws Vortex.VortexError Vortex.read(joinpath(dir, "absent.vortex"))
        @test_throws ArgumentError Vortex.write(path, (a = [1], b = [1, 2]))
        @test_throws ArgumentError Vortex.write(path, (a = [big(42)],))
        @test_throws ArgumentError Vortex.write(path, (bad = [String(UInt8[0xff])],))
        @test Vortex.read(path) == (i = UInt16[1, 2],)
    end
end

@testset "Ordered limits span files" begin
    mktempdir() do dir
        for i in 1:3
            Vortex.write(joinpath(dir, "$i.vortex"), (id = (4i - 3):4i,))
        end
        paths = [joinpath(dir, "$i.vortex") for i in (3, 1)]
        @test Vortex.read(paths; limit = 6).id == [9, 10, 11, 12, 1, 2]
        @test Vortex.read(view(paths, 2:2); rows = 2:3).id == [2, 3]
        @test_throws ArgumentError Vortex.read(String[])
        @test_throws ArgumentError Vortex.scan(first, paths; planned = true, reuse = true)
        glob = joinpath(dir, "*.vortex")
        ids = Vortex.read(glob).id
        @test Vortex.read(glob; limit = 6).id == ids[1:6]
        selected = Vortex.read(glob; rows = 2:4, filter = Vortex.col(:id) != 7, limit = 5)
        @test selected.id == filter(i -> i % 4 != 1 && i != 7, ids)[1:5]
        @test Vortex.scan(glob; limit = 4) do batches
            sum(length(batch.id) for batch in batches) == 4
        end
    end
end

@testset "Native expressions" begin
    mktempdir() do dir
        path = joinpath(dir, "measurements.vortex")
        Vortex.write(path, (id = Int32.(1:5), temp = Float32[10, 20, 30, 40, 50],
                            ok = [true, missing, true, false, true],
                            city = ["Lima", "Rome", "Oslo", "Tokyo", "Lisbon"]))
        id = Vortex.col(:id)
        temp = Vortex.col(:temp)
        ok = Vortex.col(:ok)
        city = Vortex.col(:city)
        predicate = (temp > 10) & (ok | Vortex.isnull(ok))
        projection = (position = Vortex.row_number(), doubled = 2 * id,
                      delta = (temp - 10) / 2)
        result = Vortex.read(path; filter = predicate, select = projection)
        @test result == (position = UInt64[2, 3, 5], doubled = Int32[4, 6, 10],
                         delta = Float32[5, 10, 20])
        @test eltype(result.delta) === Float32
        @test Vortex.read(path; filter = predicate, select = :id, limit = 2).id == [2, 3]
        pattern = Vortex.like(city, "li%"; case_insensitive = true)
        @test Vortex.read(path; filter = pattern, select = :id).id == [1, 5]
        @test Vortex.read(path; filter = !(city == "Lima") & ok, select = :id).id == [3, 5]
        @test isempty(Vortex.read(path; filter = 100 <= id, select = :id).id)
        @test Vortex.read(path; rows = [1, 3, 5], filter = predicate, select = :id).id == [3, 5]
        @test isempty(Vortex.read(path; rows = Int[], select = :id).id)
        @test_throws ArgumentError Vortex.read(path; rows = [2, 2])
        @test_throws ArgumentError Vortex.read(path; rows = 0:3)
        @test_throws InexactError Vortex.read(path; filter = id > 2.5)
        @test_throws Vortex.VortexError Vortex.read(path; filter = temp + id > 1)
    end
end

@testset "Lazy native arrays" begin
    mktempdir() do dir
        path = joinpath(dir, "compressed.vortex")
        flags = repeat([true, missing, false, false, true], 2000)
        Vortex.write(path, (x = Int32.(1:length(flags)), flags = flags))
        batch = Vortex.scan(first, path)
        GC.gc()
        @test batch.x isa Vortex.VortexArray{Int32}
        @test !Vortex.isdecoded(batch.x)
        @test !Vortex.isdecoded(batch.flags)
        @test axes(batch.x) == (Base.OneTo(length(flags)),)
        @test_throws BoundsError view(batch.x, 0:2)
        @test isempty(view(batch.x, 1:0))
        window = view(batch.x, 4:12)
        @test window isa Vortex.VortexArray{Int32}
        derived = Vortex.apply(2 * Vortex.root() + 1, window)
        @test !Vortex.isdecoded(derived)
        @test collect(derived) == 9:2:25
        @test Vortex.isdecoded(derived)
        @test !Vortex.isdecoded(window)
        @test !Vortex.isdecoded(batch.x)
        @test isequal(collect(view(batch.flags, 4:18)), flags[4:18])
        @test !Vortex.isdecoded(batch.flags)
        @test isequal(collect(Vortex.apply(!Vortex.root(), batch.flags)), .!flags)
        @test !Vortex.isdecoded(batch.flags)
        # Overflow belongs to evaluation. Building and slicing an expression
        # without reading the overflowing element must both succeed.
        overflowing = Vortex.apply(Vortex.root() + (typemax(Int32) - 1), batch.x)
        @test only(view(overflowing, 1:1)) == typemax(Int32)
        @test_throws Vortex.VortexError collect(overflowing)
        @test sum(batch.x) == sum(1:length(flags))
        @test Vortex.isdecoded(batch.x)
    end
end

@testset "Timestamp units and time zones" begin
    mktempdir() do dir
        path = joinpath(dir, "times.vortex")
        before = DateTime(1969, 12, 31, 23, 59, 59, 999)
        instant = Vortex.Timestamp(-1, :ns; timezone = "UTC")
        table = (ts = [before, missing, DateTime(1970)],
                 ns = [instant, missing, Vortex.Timestamp(1, :ns; timezone = "UTC")],
                 us = Vortex.Timestamp.([-1, 0, 1], :us),
                 sec = Vortex.Timestamp.([-1, 0, 1], :s))
        Vortex.write(path, table)
        @test isequal(Vortex.read(path), table)
        raw = Vortex.read(path; raw_timestamps = true)
        @test isequal(raw.ts, [Vortex.Timestamp(-1, :ms), missing, Vortex.Timestamp(0, :ms)])
        @test Vortex.read(path; filter = Vortex.col(:ns) > instant).ts == [DateTime(1970)]
        extreme = Vortex.Timestamp(typemax(Int64), :ms)
        Vortex.write(path, (ts = [extreme],))
        @test_throws OverflowError Vortex.read(path)
        @test only(Vortex.read(path; raw_timestamps = true).ts) == extreme
        @test_throws ArgumentError Vortex.Timestamp(1, :minutes)
        invalid = Vortex.Timestamp(0, :s; timezone = "Invalid/Zone")
        @test_throws Vortex.VortexError Vortex.write(path, (ts = [invalid],))
    end
end

@testset "Nested Tables.jl columns and expressions" begin
    mktempdir() do dir
        path = joinpath(dir, "nested.vortex")
        events = [(ts = DateTime(1970), ids = Int32[1, 2]), missing,
                  (ts = DateTime(1960), ids = Int32[])]
        items = [(name = "東京", flags = Union{Missing,Bool}[true, missing])]
        table = (event = events, items = [items, empty(items), missing],
                 pair = Union{Missing,NTuple{2,Int32}}[(1, 2), missing, (3, 4)])
        Vortex.write(path, table)
        @test isequal(Vortex.read(path), table)
        @test Tables.schema(Vortex.read(path)) == Tables.schema(table)
        event = Vortex.col(:event)
        times = Vortex.read(path; select = (ts = event[:ts],))
        @test isequal(times.ts, [DateTime(1970), missing, DateTime(1960)])
        predicate = (event[:ts] >= DateTime(1970)) & Vortex.list_contains(event[:ids], 2)
        @test Vortex.read(path; filter = predicate, select = :pair).pair == [(1, 2)]
        retained = Vortex.scan(path) do batches
            batch = first(batches)
            @test Tables.schema(batch) == Tables.schema(batches)
            @test !Vortex.isdecoded(batch.items)
            @test isequal(Tables.rowtable(batch), Tables.rowtable(table))
            return batch.items[1]
        end
        GC.gc()
        @test isequal(retained, items)
        raw = Vortex.scan(first, path; raw_timestamps = true)
        @test first(Vortex.apply(Vortex.root()[:ts], raw.event)) == Vortex.Timestamp(0, :ms)
        Vortex.write(path, map(empty, table))
        @test Tables.schema(Vortex.read(path)) == Tables.schema(table)
        mixed = [(n = missing,), missing, (n = 3,)]
        Vortex.write(path, (mixed = mixed,))
        @test isequal(Vortex.read(path).mixed, mixed)
    end
end

@testset "Map order, repeated keys and byte lists" begin
    mktempdir() do dir
        path = joinpath(dir, "maps.vortex")
        pairs = Vortex.MapEntries([(key = 1, value = "a"), (key = 1, value = "b")];
                                  keys_sorted = true)
        table = (pairs = [pairs, missing], bytes = [Vortex.ByteList(UInt8[1]), missing],
                 binary = [UInt8[1], missing])
        Vortex.write(path, table)
        result = Vortex.read(path)
        @test isequal(result, table)
        @test Tables.schema(result) == Tables.schema(table)
        Vortex.write(path, result)
        @test Tables.schema(Vortex.read(path)) == Tables.schema(table)
        Vortex.write(path, (labels = [Dict{String,Union{Int,Missing}}("a" => missing)],))
        @test isequal(only(Vortex.read(path).labels), [(key = "a", value = missing)])
    end
end

@testset "Exact decimals at every storage width" begin
    mktempdir() do dir
        path = joinpath(dir, "amounts.vortex")
        for p in (2, 4, 9, 18, 38, 76)
            limit = big(10)^p
            lo = Vortex.Decimal(1 - limit, p, 2)
            hi = Vortex.Decimal(limit - 1, p, 2)
            table = (amount = [lo, missing, hi],)
            Vortex.write(path, table)
            values = Vortex.scan(first, path).amount
            @test !Vortex.isdecoded(values)
            @test Rational(values[1]) == (1 - limit) // 100
            @test isequal(Vortex.read(path), table)
            @test Tables.schema(Vortex.read(path)) == Tables.schema(table)
            @test Vortex.read(path; filter = Vortex.col(:amount) > lo).amount == [hi]
        end
        scaled = Vortex.Decimal{6,-2}(123)
        Vortex.write(path, (items = [[scaled, missing]],))
        @test Rational(only(Vortex.read(path).items)[1]) == 12300
        @test_throws InexactError Vortex.Decimal(-100, 2, 1)
        @test_throws ArgumentError Vortex.Decimal(0, 77, 0)
        @test_throws ArgumentError Vortex.Decimal(0, 3, 4)
    end
end

@testset "Fixed-size binary and edition selection" begin
    mktempdir() do dir
        path = joinpath(dir, "keys.vortex")
        key = Vortex.FixedBinary(UInt8[0, 0xff, 1])
        table = (key = [key, missing], empty = [missing, Vortex.FixedBinary(UInt8[])],
                 raw = [collect(key), missing], list = [(0x00, 0xff, 0x01), missing])
        @test_throws Vortex.VortexError Vortex.write(path, table)
        Vortex.write(path, table; edition = "preview")
        result = Vortex.read(path)
        @test isequal(result, table)
        @test Tables.schema(result) == Tables.schema(table)
        borrowed = Vortex.scan(first, path; select = :key).key[1]
        GC.gc()
        @test borrowed == key
        @test Vortex.read(path; filter = Vortex.col(:key) == key).key == [key]
        @test_throws DimensionMismatch Vortex.FixedBinary{4}(UInt8[1, 2])
        @test_throws Vortex.VortexError Vortex.write(path, table; edition = "unknown")
    end
end

@testset "Dense sample batches" begin
    mktempdir() do dir
        path = joinpath(dir, "frames.vortex")
        red = reshape(collect(UInt8, 1:192), 6, 8, 4)
        features = reshape(collect(Float32, 1:12), 3, 4)
        table = (red = Vortex.samples(red), features = Vortex.samples(features),
                 has_bike = [true, false, true, false])
        Vortex.write(path, table)
        batch = Vortex.scan(first, path; filter = Vortex.col(:has_bike),
                            select = [:red, :features])
        @test !Vortex.isdecoded(batch.red)
        @test_throws DimensionMismatch Vortex.sampleview(batch.red, 6, 7)
        @test Vortex.sampleview(batch.features, 3) == features[:, [1, 3]]
        @test Vortex.sampleview(view(batch.red, 2:2), 6, 8) == red[:, :, 3:3]
        frames = Vortex.sampleview(batch.red, 6, 8)
        @test !Vortex.isdecoded(parent(frames))
        GC.gc()
        @test frames == red[:, :, [1, 3]]
        @test_throws Base.CanonicalIndexError setindex!(batch.red[1], 0x00, 1)
        Vortex.write(path, Vortex.read(path))
        @test Vortex.sampleview(Vortex.scan(first, path).red, 6, 8) == red
    end
end

@testset "Tagged unions retain names, tags and both kinds of null" begin
    mktempdir() do dir
        path = joinpath(dir, "events.vortex")
        Event = Vortex.uniontype((count = Int32, code = Int32, label = Union{Missing,String});
                                 ids = (2, 255, 0))
        events = [Event(:count, 7), Event(:code, 7), missing,
                  Event(:label, missing), Event(:label, "東京")]
        table = (id = 1:5, event = events)
        @test_throws Vortex.VortexError Vortex.write(path, table)
        Vortex.write(path, table; edition = "unstable")
        batch = Vortex.scan(first, path)
        @test !Vortex.isdecoded(batch.event)
        @test batch.event[2].tag === 0xff
        @test batch.event[2].name === :code
        @test batch.event[1] != batch.event[2]
        @test ismissing(batch.event[3])
        @test ismissing(batch.event[4].value)
        @test isequal(Vortex.read(path; filter = Vortex.col(:id) > 2).event, events[3:5])
        result = Vortex.read(path)
        @test isequal(result, table)
        @test Tables.schema(result) == Tables.schema(table)
        Vortex.write(path, result; edition = "unstable")
        @test isequal(Vortex.read(path), table)
        @test_throws ArgumentError Vortex.uniontype((a = Int, b = Int); ids = (4, 4))
        @test_throws ArgumentError Event(:unknown, 7)
    end
end

@testset "Variant paths, typed projections and native ownership" begin
    mktempdir() do dir
        path = joinpath(dir, "documents.vortex")
        payload = [Vortex.Variant((user = (score = 42,), items = Any[true, "東京", nothing])),
                   missing, Vortex.Variant(nothing), Vortex.Variant((user = (score = 7,),)),
                   Vortex.Variant(1.25)]
        table = (id = 1:5, payload = payload)
        Vortex.write(path, table)
        batch = Vortex.scan(first, path)
        scores = Vortex.variant_get(batch.payload, (:user, :score), Int64)
        @test !Vortex.isdecoded(scores)
        @test isequal(collect(scores), [42, missing, missing, 7, missing])
        @test !Vortex.isdecoded(batch.payload)
        copy_path = joinpath(dir, "copy.vortex")
        Vortex.write(copy_path, batch)
        @test !Vortex.isdecoded(batch.payload)
        @test isequal(Vortex.read(copy_path), table)
        @test ismissing(batch.payload[2])
        @test batch.payload[3][] === nothing
        @test batch.payload[1][:items, 3][] === nothing
        @test ismissing(batch.payload[1][:items, 4])
        @test Vortex.variant_get(batch.payload[1], (:items, 2), String) == "東京"
        @test ismissing(Vortex.variant_get(batch.payload[1], (:items, 2), Int64))
        @test_throws ArgumentError Vortex.variant_get(batch.payload, (:items, 0))
        @test_throws ArgumentError Vortex.variant_get(batch.payload, :items,
                                                       Vector{Vortex.FixedBinary{3}})
        score = Vortex.variant_get(Vortex.col(:payload), (:user, :score), Int64)
        @test Vortex.read(path; select = (score = score,), filter = score > 10).score == [42]
        escaped = Vortex.scan(path) do batches
            deepcopy(first(batches).payload[1])
        end
        GC.gc()
        @test escaped[:user, :score][] == 42
        result = Vortex.read(path)
        @test isequal(result, table)
        Vortex.write(path, result)
        @test isequal(Vortex.read(path), table)
    end
end

@testset "Native tensors preserve sample dimensions and axis order" begin
    mktempdir() do dir
        path = joinpath(dir, "tensors.vortex")
        frames = reshape(collect(Float32, 1:120), 2, 3, 5, 4)
        rows = [Vortex.Tensor(frames[:, :, :, 1]), missing,
                Vortex.Tensor(frames[:, :, :, 3]), missing]
        table = (id = 1:4, image = Vortex.tensors(frames), optional = rows)
        Vortex.write(path, table)
        batch = Vortex.scan(first, path)
        @test !Vortex.isdecoded(batch.image)
        totals = Vortex.apply(Vortex.tensor_sum(Vortex.root()), batch.image)
        @test collect(totals) == vec(sum(frames; dims = (1, 2, 3)))
        means = Vortex.apply(Vortex.tensor_mean(Vortex.root()), batch.optional)
        @test isequal(collect(means), [15.5, missing, 75.5, missing])
        selected = Vortex.read(path; select = :id,
                               filter = Vortex.tensor_mean(Vortex.col(:image)) > 50)
        @test selected.id == [3, 4]
        @test size(batch.image[1]) == (2, 3, 5)
        @test batch.image[3][2, 1, 4] == frames[2, 1, 4, 3]
        @test Vortex.tensorview(view(batch.image, 2:3)) == frames[:, :, :, 2:3]
        @test ismissing(batch.optional[2])
        @test batch.optional[3] == frames[:, :, :, 3]
        retained = Vortex.scan(path; select = :image, filter = Vortex.col(:id) > 2) do batches
            Vortex.tensorview(first(batches).image)
        end
        GC.gc()
        @test size(retained) == (2, 3, 5, 2)
        @test retained == frames[:, :, :, 3:4]
        result = Vortex.read(path)
        @test isequal(result, table)
        Vortex.write(path, result)
        @test Vortex.tensorview(Vortex.scan(first, path).image) == frames
        Vortex.write(path, (x = Vortex.tensors(zeros(UInt8, 3, 0, 2)),))
        @test size(Vortex.tensorview(Vortex.scan(first, path).x)) == (3, 0, 2)
        Vortex.write(path, (x = Vortex.tensors(zeros(UInt8, 2, 3, 0)),))
        @test isempty(Vortex.read(path).x)
        @test_throws ArgumentError Vortex.tensors(["a", "b"])
    end
end

function sum_borrowed(batches)
    total = 0
    for batch in batches
        for i in eachindex(batch.id)
            total += batch.id[i] + coalesce(batch.n[i], 0) + batch.flag[i]
            total += batch.list[i][1] + sizeof(batch.text[i]) + batch.meta[i].id
        end
    end
    return total
end

function measure_borrowed(batches)
    bytes = @allocated begin
        seekstart(batches)
        total = sum_borrowed(batches)
    end
    return total, bytes
end

@testset "Borrowed CPU batches" begin
    mktempdir() do dir
        table = (id = 1:32, n = Union{Missing,Int64}[missing, 2:32...],
                 flag = isodd.(1:32), text = fill("αβ", 32),
                 list = [Int32[i, i + 1] for i in 1:32], meta = [(id = i,) for i in 1:32])
        for name in ("a.vortex", "b.vortex")
            Vortex.write(joinpath(dir, name), table)
        end
        path = joinpath(dir, "*.vortex")
        expected = sum_borrowed((table, table))
        Vortex.scan(measure_borrowed, path; reuse = true)
        @test Vortex.scan(measure_borrowed, path; reuse = true) == (expected, 0)
        escaped = Vortex.scan(path; reuse = true, limit = 35) do batches
            a = first(batches)
            text, list = a.text[1], a.list[1]
            @test String(text) == "αβ"
            @test isequal(collect(a.n), table.n)
            b = first(batches)
            @test b.id == 1:3
            @test_throws ArgumentError a.id[1]
            @test_throws ArgumentError list[1]
            @test_throws ArgumentError codeunit(text, 1)
            b.id
        end
        @test_throws ArgumentError escaped[1]
        Vortex.scan(path; reuse = true, rows = [2, 30, 31, 32],
                    filter = Vortex.col(:id) > 30, limit = 3) do batches
            old = first(batches)
            GC.gc()
            seekstart(batches)
            @test_throws ArgumentError old.id[1]
            @test sum(sum(batch.id) for batch in batches) == 94
            selected = map(v -> v[[31, 32, 31]], table)
            @test measure_borrowed(batches) == (sum_borrowed((selected,)), 0)
        end
    end
end

if haskey(ENV, "VORTEX_TEST_URING_DIR")
    include("tensor_writer.jl")
    include("tensor_source.jl")
    include("tensor_stream.jl")
    @testset "CPU tensor stream" begin
        test_tensor_stream(Vortex.tensorwriter, identity) do file, frames, stamps
            Vortex.scan(file) do batches
                data = collect(batches)
                @test cat((Vortex.tensorview(b.frames) for b in data)...; dims = 3) == frames
                @test hcat((Vortex.tensorview(b.stamps) for b in data)...) == stamps
            end
        end
        mktempdir(ENV["VORTEX_TEST_URING_DIR"]) do dir
            frames = ones(UInt16, 2, 2)
            @test_throws Vortex.VortexError Vortex.tensorwriter(
                dir, (; frames); rows_per_file = 4, block_rows = 2) do w
                # Staging all columns does not commit a block before validation.
                Vortex.submit_column(nothing, w, first(w.columns), frames, 0, 2)
            end
            @test isempty(readdir(dir))
        end
    end
    include("tensor_reader.jl")
    @testset "Registered CPU tensor writes" begin
        test_tensor_files(Vortex.tensorwriter, identity) do path, x
            for planned in (false, true)
                Vortex.scan(path; planned, reuse = planned) do batches
                    check_tensors(batches, x, Vortex.tensorview)
                end
            end
        end
        mktempdir(ENV["VORTEX_TEST_URING_DIR"]) do dir
            path = joinpath(dir, "overflow.vortex")
            frames = fill(UInt16(128), 5, 9)
            @test_throws Vortex.VortexError Vortex.tensorwriter(path, (; frames); bit_width = 7) do w
                Vortex.write(w, frames)
            end
            @test !ispath(path)
        end
    end
end

@testset "Package quality" begin
    Aqua.test_all(Vortex)
end
