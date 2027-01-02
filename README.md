# Vortex.jl

[![CI](https://github.com/DarrylGamroth/Vortex.jl/actions/workflows/ci.yml/badge.svg)](https://github.com/DarrylGamroth/Vortex.jl/actions/workflows/ci.yml)
[![Coverage](https://codecov.io/gh/DarrylGamroth/Vortex.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/DarrylGamroth/Vortex.jl)


Read and write Vortex tables from Julia using [Tables.jl](https://tables.juliadata.org/).
Native Vortex types support schema discovery, expressions, scans and tensors.
Use [VortexStreams.jl](https://github.com/DarrylGamroth/VortexStreams.jl#volatile-streams-and-early-checkpoints)
for bounded heap or Linux memfd feeds and for reading active recordings.
Both clients share one native library. Check `Vortex.capabilities().memory_streams`
for all nine history functions when supplying a custom provider.

## Install

Use Julia 1.10 or newer. The packaged provider targets x86-64 Linux with
glibc 2.39 or newer.

```julia
using Pkg
# Add this registry once, alongside General.
Pkg.Registry.add(Pkg.RegistrySpec(url = "https://github.com/DarrylGamroth/PackageRegistry.git"))
Pkg.add("Vortex")
import Vortex
@show Vortex.capabilities()
```

[Vortex_jll](https://github.com/DarrylGamroth/Vortex_jll.jl) provides the
default CPU library. Ordinary operations such as `Vortex.read`, `Vortex.scan`
and `Vortex.write` use the CPU even when [GPU tensor streaming](#gpu-tensor-streaming)
is available. Set `VORTEX_LIBRARY` before importing Vortex only to override
automatic selection with an absolute path to a compatible library.

For recording, live checkpoints, archived windows and replay, install
[VortexStreams.jl](https://github.com/DarrylGamroth/VortexStreams.jl).
The examples below that use both packages require that installation.

## Reading and writing

`Vortex.read` and `Vortex.scan` accept a single path, a glob or an explicit
vector of paths with the same schema. Pass only the sealed paths selected
by the application. Row selection applies to each partition, and the limit
applies to the complete result. A planned scan still takes a single file.

```julia
import Vortex

table = (id = 1:3, city = ["Lima", "東京", "Oslo"], temp = [22.0, missing, 5.0])
Vortex.write("cities.vortex", table)

# Copy into a named tuple of mutable Julia vectors.
data = Vortex.read("cities.vortex"; select = [:city, :temp], limit = 2)
data.city  # ["Lima", "東京"]

# Scan just the requested columns and stop as soon as we find a match.
city = Vortex.scan("cities.vortex"; select = [:id, :city]) do batches
    for batch in batches
        i = findfirst(==(2), batch.id)
        isnothing(i) || return batch.city[i]
    end
    return nothing
end
String(city)  # "東京"
```

Both `read` and `scan` accept paths or globs. They preserve row order within
each file. Glob matches follow filesystem discovery order. The iterator returned
to the do block is single-pass and belongs to the calling task. Each batch is
a Tables.jl column table. Use `Tables.rows(batch)` for row access,
`Tables.partitions(batches)` to iterate batches and `Tables.schema(batches)`
to inspect the projected schema before reading any rows. `Vortex.write`
accepts row and column sources that implement Tables.jl.

## Reusable scans

Use `reuse = true` when a loop processes each batch immediately. This
prepares one workspace per scan. The warmed loop can run without allocating
on the Julia heap, including a rewind with `seekstart`. Put the loop in a
function specialized on the iterator type. Creating the workspace, compiling
new methods, materializing results with `read` and allocating in your own
callback still use the Julia heap. Native Vortex decoding and CUDA may allocate
outside Julia. Garbage collection stays enabled.

```julia
function total_id(batches)
    total = 0
    for batch in batches
        total += sum(batch.id)
    end
    return total
end

Vortex.scan("cities.vortex"; select = :id, reuse = true) do batches
    first_pass = total_id(batches)
    seekstart(batches)
    @assert total_id(batches) == first_pass
end
```

**Borrowed data expires on the next pull, rewind or close.** Use it on the
opening task and keep the source files unchanged. This lifetime also applies
to strings, binary values, tensor views and nested rows. Copy data that must
escape, for example with `String(batch.city[i])`. Use the default scan to
retain columns or collect batches.

The CPU path decodes projected fields before yielding them. It supports
primitive numbers, booleans, timestamps, text, binary, fixed binary, decimals
through 38 digits, structs, lists, maps, fixed-size lists and tensors. Use
the default scan for tagged unions, wide decimals and whole variants. A
typed `variant_get` projection can extract a supported field before borrowing.

## Native expressions

Build reusable expressions with `Vortex.col`. Pass a predicate to `filter` and
a named tuple of expressions to `select`. Vortex can filter on columns that do
not appear in the result.

```julia
temp = Vortex.col(:temp)
warm = !Vortex.isnull(temp) & (temp > 15)
projection = (name = Vortex.col(:city), fahrenheit = temp * 1.8 + 32)
cities = Vortex.read("cities.vortex"; filter = warm, select = projection)
cities.name  # ["Lima"]
```

- Combine comparisons with `&`, `|` and `!`. These use three-valued logic. Only
  rows with a true predicate pass. Use `Vortex.isnull(x)` to test for missing
  values and `Vortex.like(x, "L%"; case_insensitive = true)` for SQL patterns.
- Arithmetic uses Vortex's native operators. Integer division yields an integer
  and overflow raises an error at evaluation. Numeric literals must convert
  exactly to the column type. For example, use `0.1f0` with a `Float32` column.
- `rows = 10:20` or `rows = [2, 5, 8]` selects one-based positions in each
  partition before filtering. Indices must be strictly increasing.
  `Vortex.row_number()` gives the original one-based position in that partition.
  `limit` caps the total number of matching rows across all files.

## Decimals and fixed-size binary

```julia
amount = Vortex.Decimal(12345, 8, 2)  # 123.45
key = Vortex.FixedBinary(UInt8[0x01, 0x02, 0x03, 0x04])
orders = (amount = [amount, missing], key = [key, key])
Vortex.write("orders.vortex", orders; edition = "preview")
paid = Vortex.read("orders.vortex"; filter = Vortex.col(:amount) > Vortex.Decimal(0, 8, 2))
Rational(only(paid.amount))  # 2469//20
```

`Decimal(unscaled, precision, scale)` represents an integer times 10 raised
to the negative scale. Use a consistent precision (1–76) and scale (−128 to
precision) per column, including filter literals. The `unscaled` field uses
a signed integer through 38 digits and `BigInt` for wider values. Conversion
to `Rational` is exact.

`FixedBinary` distinguishes a fixed number of bytes from variable-length
binary and from numeric lists. `scan` borrows the bytes and `read` copies
them. Writing this type requires opting into the Vortex `"preview"` edition,
including when nested. Reading needs no opt-in. Decimals work with the default
edition.

## Timestamps and nested data

```julia
using Dates: DateTime

events = [(at = DateTime(2026, 1, 1), ids = Int32[2, 3]), missing,
          (at = DateTime(2026, 1, 2), ids = Int32[])]
Vortex.write("events.vortex", (event = events,))
event = Vortex.col(:event)
matches = Vortex.read("events.vortex";
                      filter = Vortex.list_contains(event[:ids], 2),
                      select = (at = event[:at],))
matches.at  # [DateTime(2026, 1, 1)]
```

Use `DateTime` for unzoned milliseconds. For other units or a time zone, use
`Vortex.Timestamp(123, :ns; timezone = "UTC")`. Its `ticks` field holds the exact
signed Unix count. The type carries the unit (`:s`, `:ms`, `:us` or `:ns`) and
optional time zone. No rounding or local time conversion occurs. Use matching
units and zones for comparisons. Set `raw_timestamps = true` on `read` or `scan`
to keep all timestamps in this form, including milliseconds outside the
`DateTime` range.

| Vortex type | Julia input | Values from `read` |
| --- | --- | --- |
| Struct | Named tuples with consistent field names | Named tuples |
| List | Vectors | Vectors |
| List of UInt8 | `Vortex.ByteList(UInt8[1, 2])` | `Vortex.ByteList` |
| Binary | `UInt8[1, 2]` | `Vector{UInt8}` |
| Fixed-size list | Homogeneous tuples or `Vortex.samples` | `NTuple{N,T}` for widths 1–32, otherwise `Vortex.FixedList` |
| Map | Dictionaries or `Vortex.MapEntries` | `Vortex.MapEntries` |

Map entries are ordered named tuples with `key` and `value` fields. Duplicate
keys survive a round trip. Keys must be non-nullable. Only specify
`keys_sorted = true` when the entries are already sorted.

## Tagged unions

Define the named members once. Supply explicit byte IDs to match an existing
schema. The default IDs start at zero in declaration order.

```julia
Event = Vortex.uniontype((count = Int32, code = Int32, label = Union{Missing,String});
                         ids = (2, 255, 0))
events = [Event(:count, 7), Event(:code, 7), Event(:label, missing), missing]
Vortex.write("union.vortex", (event = events,); edition = "unstable")

event = Vortex.read("union.vortex").event[2]
(event.tag, event.name, event.value)  # (0xff, :code, Int32(7))
```

The third row is a present `label` with a null payload. The fourth row is a
missing union. A tagged value keeps both its member identity and the schema
of the other members, including when two members have the same Julia type.
Writing unions requires the [unstable edition](https://github.com/DarrylGamroth/vortex/blob/dbb05aa271ab9a0039d73f29cf0e5c204e2f35a1/docs/specs/versioning/editions.md#unstable),
which has no format compatibility guarantee. Reading requires no opt-in.

## Variants

Use `Vortex.Variant` for semi-structured values. `variant_get` accepts a
column expression, a scanned column or a single variant. Paths contain field
names and one-based list indices. A missing path or failed cast yields `missing`.

```julia
payloads = [Vortex.Variant((user = (score = 42,), tags = ["fast", "new"])),
            Vortex.Variant(nothing), missing]
Vortex.write("payloads.vortex", (payload = payloads,))
score = Vortex.variant_get(Vortex.col(:payload), (:user, :score), Int64)
scores = Vortex.read("payloads.vortex"; filter = score > 10, select = (score = score,))

payload = Vortex.scan(first, "payloads.vortex").payload[1]
Vortex.variant_get(payload, (:tags, 2), String)  # "new"
payload[:user, :score][]                        # 42
```

A scan keeps the native row alive. Omit the output type to retain a Variant.
Use `payload[]` to materialize the whole document. Eager reads unpack objects
into Julia dictionaries and lists into vectors. `Variant(nothing)` stores a
present null, distinct from an absent row. Union and fixed-size binary targets
are unsupported in typed path extraction.

The writer uses JSON.jl and Vortex's JSON conversion to construct native Variant
storage from string-keyed dictionaries, named tuples, lists, strings, booleans,
signed 64-bit integers, finite floating-point numbers and `nothing`. Passing an
intact scanned Variant column to `write` keeps its native storage. Rebuilding a
column from Julia values requires JSON-compatible data. Binary payloads cannot
be converted this way.

## Native fixed-shape tensors and frames

Use one row per sample and put the sample index on the last Julia axis. Separate
channels allow projection, and a small metadata column can drive filtering.
This follows the [InfoQ frame example](https://www.infoq.com/presentations/vortex-columnar-file-format-gpu-streaming/).

```julia
red = reshape(collect(UInt8, 1:192), 6, 8, 4)
green = reverse(red; dims = 1)
frames = (red = Vortex.tensors(red), green = Vortex.tensors(green),
          has_bike = [true, false, true, false])
Vortex.write("frames.vortex", frames)

selected = Vortex.scan("frames.vortex"; select = :red, filter = Vortex.col(:has_bike)) do batches
    [Vortex.tensorview(batch.red) for batch in batches]
end
```

The native `vortex.tensor.fixed_shape_tensor` extension records logical
dimensions and physical axis order. Other readers need the Vortex tensor
extension enabled. Julia writes column-major storage and respects permutations
on read. Dimension names are not exposed. `tensorview` restores the batch shape
`(6, 8, batch_length)` from the schema. Each row is a `Vortex.Tensor` implementing
`AbstractArray`. Use `[Vortex.Tensor(red[:, :, 1]), missing]` for nullable rows
and index those rows individually. Tensor elements must be non-nullable
primitive numeric values.

For readers that only support fixed-size lists, keep using `Vortex.samples(red)`
and `Vortex.sampleview(batch.red, 6, 8)`. These lists store only the flattened
width. Both batch view functions require non-nullable columns and share the
native element column without copying it into Julia. The scan may still allocate
for filtering or decompression. For large datasets, process each batch inside
the loop. `scan` uses host memory.

## Planned CPU tensor reads

For repeated scans of a local, immutable tensor file on Linux, pass
`planned = true` and `reuse = true` to `Vortex.scan`. The CPU library
supports files from `Vortex.tensorwriter` without CUDA. The plan resolves
the selected columns and block offsets at open time. Each pass reads and
decodes the data again. Use `seekstart` to rewind, even after a partial
pass.

```julia
function total_signal(batches)
    total = 0.0
    for batch in batches
        frames = Vortex.tensorview(batch.frames)
        total += sum(frames)
    end
    return total
end

Vortex.scan("cpu.vortex"; select = :frames, planned = true, reuse = true,
            io_depth = 4, direct_io = true, threads = 1) do batches
    signal = total_signal(batches)
    seekstart(batches)
    @assert total_signal(batches) == signal
end
```

- The iterator yields Tables.jl batches in file order, including a short
  final block. Select one name, multiple names in order, or omit `select`
  for all fields. A borrowed column, tensor or array view expires at the
  next pull, rewind or close. Use it on the opening task.
- `io_depth` defaults to four batches. The reader registers the file and a
  circular window of buffers with io_uring. Reads run ahead while the
  caller processes earlier blocks. Direct I/O is optional and bypasses the
  page cache for data. Buffered reads also require io_uring registration.
  Budget locked memory for the largest aligned input block of each selected
  column times `min(io_depth + 1, number_of_batches)`.
- Raw primitive data is read directly from the completed slot. For unpatched
  FastLanes integers with one bit width per block, Rust decompresses into
  a reusable output per column. `threads` defaults to one and includes the
  caller. Extra native workers split large blocks into disjoint tiles.
  Small blocks stay on the caller. Julia itself can run with one thread.
- The plan requires non-nullable fixed-shape tensors and flat blocks with
  inline array metadata. Use the general scan for filters, computed fields,
  row selections, limits, globs, other encodings and nullable columns.
  Unsupported plans fail explicitly. CUDA-flat files require a reader with
  the CUDA layout registered.
- The warmed iteration and rewind paths reuse Julia and Rust storage.
  Setup scales with the number of blocks and projected columns. Compilation,
  setup, shutdown, errors and consumer allocations are outside this contract.

## GPU tensor streaming

Vortex 0.1.4 requires Vortex_jll 0.1.3 or later in the 0.1 series. The
optional VortexCUDA_jll has the same minimum. Check
`Vortex.capabilities().memory_streams` and
`Vortex.capabilities().bounded_observations` for custom native builds.

With Vortex 0.1.2 or later, install both optional packages in your project
before first importing Vortex. CUDA.jl 6.6 and later 6.x releases are supported.
Selection checks the active project at initialization. Packages in other
environments on `LOAD_PATH` do not enable CUDA. Once loaded, the provider
stays fixed so existing arrays and their finalizers keep the same owner.
[VortexCUDA_jll](https://github.com/DarrylGamroth/VortexCUDA_jll.jl) supplies
the prebuilt native library. You do not need to import the JLL or set preferences.

```julia
using Pkg
Pkg.add(["CUDA", "VortexCUDA_jll"])
import Vortex
# CPU operations work here. Load CUDA whenever the application needs GPU methods.
import CUDA
@assert Vortex.capabilities().cuda == 1
@assert CUDA.functional()

images = rand(Float32, 64, 32, 100)
scores = rand(Float32, 10, 100)
table = (image = Vortex.tensors(images), score = Vortex.tensors(scores))
Vortex.cuwrite("images.vortex", table; block_rows = 32)

Vortex.cuscan("images.vortex"; select = :image) do batches
    for batch in batches
        # Each CuArray has shape (64, 32, batch_length).
        energy = sum(abs2, batch; dims = (1, 2))
        @show Array(energy)  # download only the per-image results
    end
end
```

Choose the backend per call. Use `Vortex.scan` for CPU data and `Vortex.cuscan`
for device tensors. Loading CUDA.jl activates the GPU methods in either import
order. It does not move existing arrays or change how CPU calls execute.

Vortex chooses one native library at initialization because buffers, streams
and finalizers share native handles. With both optional packages installed,
the combined library supports CPU work before CUDA.jl loads. Otherwise the
default provider is CPU-only. A custom `VORTEX_LIBRARY` or existing JLL path
preference takes precedence. Installing a missing package or changing an
override after importing Vortex requires a fresh process. Loading CUDA.jl
later in an already configured project requires no restart.

Both `cuscan` and `cuwrite` use the active CUDA.jl device's primary context.
Set the device before opening the scan and keep it active during iteration.
Select a tuple or vector of names to receive a named tuple in projection
order, even for a one-element selection. Each column keeps its own shape,
element type and storage owner. The last axis indexes the same rows in
every column.

```julia
CUDA.device!(first(CUDA.devices())) do
    Vortex.cuscan("images.vortex"; select = (:score, :image)) do batches
        for batch in batches
            @assert size(batch.score, 2) == size(batch.image, 3)
            @show CUDA.device(batch.image), size(batch.score)
        end
    end
end
```

The selected fields must be non-nullable fixed-shape tensors. The scanner
preserves file batch boundaries by default. A positive `batch_rows` can split a block. Spanning blocks may
require a concatenation unsupported by the CUDA executor. Use `cuwrite` to
choose CUDA-compatible layouts and compression. Its files require a reader
with the CUDA layout registered. Ordinary files work when their layouts and
encodings are supported by the CUDA reader.

### Overlapping GPU work

On the first pull, `cuscan` starts a native worker that prepares one batch
ahead, even with a single Julia thread. Vortex decodes on a separate CUDA
stream. Julia queues one event wait for all selected columns on the current
CUDA.jl task stream. Launch kernels there without synchronizing each batch.

```julia
energies = CUDA.stream!(CUDA.CuStream()) do
    Vortex.cuscan("images.vortex"; select = :image) do batches
        [sum(abs2, batch; dims = (1, 2)) for batch in batches]
    end
end
result = cat(Array.(energies)...; dims = 3)
```

Iteration can still block while the worker reads data and submits the decode.
Overlap depends on available GPU resources and the workload. The special
`CUDA.per_thread_stream()` and `CUDA.default_stream()` handles use a host
wait for safety across threads. Set `prefetch = false` to avoid the worker
and extra batch and wait for each decode on the host. Leaving the do block
cancels pending prefetch. Already submitted GPU work can finish.

By default Vortex transfers file data through host memory and may allocate
during decompression. Linux `direct_io = true` bypasses the OS page cache
for data reads. It still requires a host-to-device transfer. Wrapping the
device pointer makes **no additional payload copy**. Julia-native axis order
gives a `CuArray`. Other axis orders give a `PermutedDimsArray` over a
`CuArray` without transposing the buffer.

Treat returned arrays as **read-only**. Copy an individual array to mutate it.
Arrays and their views can outlive the scan. CUDA.jl waits for tracked GPU
work before releasing the shared storage. Keep the array alive yourself
when using raw pointers with external streams. Retaining all batches can
exhaust device memory. The extension periodically requests CUDA.jl memory
reclamation as native buffers accumulate, which can pause iteration. Call
`CUDA.reclaim()` to collect discarded batches sooner.


### Borrowed GPU batches and CUDA Graphs

With `reuse = true`, the scan keeps two slots and recycles their native
owners after CUDA events confirm the consumer has finished. This path skips
the periodic GC requests used for retained arrays. It uses the opening
CUDA.jl task stream. Use `Vortex.launch!` for a borrowed batch so the
producer wait, kernel and retirement event stay on the same stream.

```julia
function first_pixel!(batch, output, offset)
    row = CUDA.threadIdx().x
    if row <= size(batch, 3) && offset + row <= length(output)
        output[offset + row] = batch[1, 1, row]
    end
    return nothing
end

function process!(output, batches)
    offset = 0
    for batch in batches
        Vortex.launch!(first_pixel!, batch, output, offset; threads = 32)
        offset += size(batch, 3)
    end
    return offset
end

output = CUDA.zeros(Float32, 100)
Vortex.cuscan("images.vortex"; select = :image, reuse = true) do batches
    process!(output, batches)
end
```

For repeated passes over an **immutable local file**, add `planned = true`.
Opening resolves the physical ranges for the whole projection and reserves
pinned host buffers, two sets of device outputs, one shared packed scratch
buffer and completion events. Plan metadata scales with the number of
batches and columns. Payload memory scales with the largest batches and
pinned size classes. Every pass reads and decodes the selected data again.

```julia
Vortex.cuscan("images.vortex"; select = :image, reuse = true, planned = true) do batches
    for epoch in 1:10
        seekstart(batches)
        process!(output, batches)
    end
end
```

Use CUDA-flat blocks with nonempty primitive data or unpatched integer
bit packing with a single width per block. An unsupported encoding, split
or GDS request raises an error. Both buffered and Linux direct I/O use
pinned staging. With prefetch enabled, the producer stream uploads and
decodes while previously submitted consumer kernels can still run.

#### Asynchronous file reads on Linux

Set `io_depth` to the number of batches to queue ahead, including the
current batch. The default of zero keeps blocking reads. A positive value
registers the file and CUDA-pinned host buffers once with Linux io_uring.
The caller waits only when a required read or a buffer is still busy.
Completed reads are delivered in projection and row order. A partial rewind
drains outstanding reads when the next batch is requested.

```julia
Vortex.cuscan("images.vortex"; select = :image, reuse = true, planned = true,
              io_depth = 16, direct_io = true) do batches
    process!(output, batches)
end
```

- `direct_io = true` opens the data file with `O_DIRECT`. Vortex widens each
  physical read for the filesystem alignment and uploads only the requested
  bytes. Footer reads stay buffered. The default `false` uses the page cache.
- `io_depth` controls file read concurrency independently of the CUDA
  `prefetch` option. Each queued batch needs one read per selected column.
  Budget up to `io_depth + 2` sets of staging buffers sized for each column's
  largest physical read. The extra two cover outstanding GPU copies.
- Check the locked-memory limit with `ulimit -l`. If setup or registration
  fails, the scan raises an error. Choose a smaller depth to reduce memory
  use. Both paths transfer through host memory and require `gds = false`.


For a repeated sequence of GPU operations, capture the consumer once.
File reads and decompression continue on Vortex's separate streams. Before
each replay, Julia uploads a small descriptor containing the current device
addresses, dimensions and zero-based row offset. The payload stays in place.
Read the descriptor **inside the kernel**. The host capture block runs once.

```julia
function graph_pixel!(inputs, output)
    desc = inputs[1]
    return first_pixel!(desc.batch, output, desc.offset)
end

Vortex.cuscan("images.vortex"; select = :image, reuse = true) do batches
    graph = Vortex.cugraph(batches) do inputs
        CUDA.@cuda threads=32 graph_pixel!(inputs, output)
    end
    Vortex.replay!(graph, batches)
    seekstart(batches)
    @assert Vortex.replay!(graph, batches) == 100
end
@assert Array(output) == images[1, 1, :]
```

These examples use the 32-row blocks written above. Launch enough threads
for the largest batch and check bounds for the last one. With multiple
columns, `desc.batch` is a named tuple. Keep captured outputs alive and
sized for every replay. Only use the graph on its original task and stream.
For arbitrary CUDA.jl operations or cross-stream access, use the default
retained `CuArray` path.

For existing CPU scans, `Vortex.cutensor(batch.image)` performs one bulk upload
of the decoded tensor column and works with the CPU-only FFI. `write(path, table)` and `cuwrite`
accept `Vortex.tensors(cuarray)` and download the data in bulk for the host
writer.

### Planned tensor writes

Use `Vortex.tensorwriter` for dense CPU arrays or `Vortex.cuwriter` for
dense CUDA arrays on Linux. A schema describes the names, types and tensor
shapes. The writer also needs a total row count, block size and encoding
for each column so it can prepare the file offsets, footer and registered
buffers once. The example arrays supply the schema. The writer reads their
values only when you call `Vortex.write`.

```julia
frames = rand(UInt16(0):UInt16(127), 128, 256, 4096)
scores = rand(Float32, 512, 4096)
batch = (; frames, scores)
options = (; bit_width = (frames = 7,), block_rows = 128, io_depth = 4)

Vortex.tensorwriter("cpu.vortex", batch; options...) do writer
    Vortex.write(writer, batch)
end

using CUDA
device = map(CuArray, batch)
Vortex.cuwriter("gpu.vortex", device; options...) do writer
    Vortex.write(writer, device)
end
```

Here each sample has a 128 × 256 image and 512 scores. Seven bits store
the unsigned values 0 through 127 losslessly. The image still reads back
as `UInt16`. A value of 128 fails the write. The scores retain their
original `Float32` bits. Omit a width or set it to zero for raw storage.
Raw columns support `Int8` through `Int64`, `UInt8` through `UInt64`, and
`Float16`, `Float32` and `Float64`. Positive widths must be below the
unsigned element's native bit count. Choose widths from known application
bounds. Use `Vortex.write(path, table)` for automatic encoding, nullable
fields, variable-length data or a mixture of tensors and ordinary columns.

The last axis counts samples. Set `rows` to the total for multiple batches.
Supply all columns in order with equal counts and whole blocks per call,
except for a possible short final block. A single-column writer also accepts
a bare array and an integer width. The CUDA convenience form
`Vortex.cuwriter(f, path, size(frames); name = :frames, bit_width = 7)`
defaults to `element_type = UInt16`.

Each write returns the number of rows accepted. Stay on the opening task
and, for CUDA, its device and stream. Each completed pass drains all writes
and calls `fdatasync` unless `sync = false`. Another pass rewrites the same
private file. The last complete pass replaces the destination by rename on
normal return. An uncaught exception, overflow or incomplete pass discards
the private file. The containing directory is not synced.

CPU writes pack into registered buffers or copy raw data into them. CUDA
writes pack and check ranges on the GPU, transfer packed or raw values to
registered pinned memory and check one status word per packed batch. Each
transfer finishes before io_uring submits that column's write. Disk writes
can overlap subsequent packing and transfers. CPU files use standard flat
layouts and CUDA files use CUDA-flat layouts. Both omit optional value
statistics, which can reduce pruning opportunities.

Budget one registered buffer per outstanding segment, sized for the largest
column block including 1024-element tile padding for packed values, array
metadata and 4 KiB rounding. The example needs about 14 MiB of locked
memory per writer. Both modes require Linux io_uring registration. Set
`direct_io = false` for buffered writes on filesystems without compatible
direct I/O. Setup, compilation, teardown and error paths can allocate.

### Indefinite acquisition and file rotation

For a Vortex proof of concept with separate camera, measurement and event
tables, see [Independent timestamped tables](https://github.com/DarrylGamroth/VortexStreams.jl/blob/main/FEEDS.md). It covers native
timestamp columns, temporal joins and lazy CPU and CUDA projections.

For asynchronous capture use the [recording guide](https://github.com/DarrylGamroth/VortexStreams.jl/blob/main/RECORDING.md). It covers
writer-owned slots, fixed-rate overrun reporting, checksummed manifests,
recovery, DiskArrays, sensor clocks, reductions and replication. The two
rotating writers below remain available without a manifest.

Pass a dedicated existing directory and `rows_per_file` to
`Vortex.tensorwriter` or `Vortex.cuwriter`. Use a named tuple of arrays
or CPU acquisition sources as the schema. The application controls when
to stop. For example, `acquire!` can fill a reusable slot and return
`false` on clean shutdown.

```julia
function record(dir, acquire!)
    frames = Matrix{UInt16}(undef, 1024, 8)
    ticks = Matrix{UInt64}(undef, 1, 8)
    batch = (; frames, ticks)
    Vortex.tensorwriter(dir, batch; rows_per_file = 4096, block_rows = 8,
                        bit_width = (frames = 12,), io_depth = 4) do writer
        while acquire!(frames, ticks)
            Vortex.write(writer, batch)
        end
    end
end
```

- Supply whole blocks. Each batch can cross several files. The per-file
  row limit must be a multiple of the block size. For a short final block
  call `Vortex.finish!(writer, tail)` once. This closes admission.
- Rust blocks submission when all `io_depth` registered **column segments**
  are outstanding. The writer never silently drops a sample. Producers
  that cannot pause need their own bounded capture ring and overrun policy.
- Full files appear in sequence starting at `00000000000000000000.vortex`.
  Read only the numbered files. The writer exclusively owns `.vortex.part`
  until publication. Existing names cause an error. Use a fresh directory
  for each run. There is no automatic resume or deletion of older files.
- File rotation drains I/O, writes the cached footer and renames atomically.
  With `sync = true`, Rust syncs file data before rename and the directory
  afterwards. The caller can stall at this boundary. A directory sync
  failure can leave a visible file whose durability is uncertain.
- Normal return publishes the last nonempty file. An exception discards
  private output. Earlier published files survive, including complete files
  from a batch that later failed. A process crash can leave a private file.
- Warmed submissions and full rotations reuse the plan, metadata and buffers.
  Setup, first compilation, errors and finalizing a short file can allocate.


### Acquisition from DMA-BUF and memfd

Use `Vortex.tensor_source` once per reusable Linux buffer. Pass the file
descriptor, native element type, dimensions including the batch axis and
an optional element-aligned byte offset. The bytes must be contiguous in
Julia storage order. For example, a camera with 12-bit samples in 16-bit
words can supply eight frames per slot. Here `acquire!` and `release!` are
callbacks provided by the camera application.

```julia
function capture(fd, acquire!, release!)
    Vortex.tensor_source(fd, UInt16, (640, 480, 8); kind = :dmabuf) do frames
        Vortex.tensorwriter("capture.vortex", (; frames);
                            rows = 800, block_rows = 8, bit_width = 12) do writer
            for _ in 1:100
                acquire!()
                Vortex.write(writer, frames)
                release!()
            end
        end
    end
end
```

The application hands off a ready slot, waits for explicit fences and
prevents the producer from changing the bytes until the write succeeds.
On failure, stop capture and follow the producer's recovery procedure.
Rust duplicates the descriptor and maps the buffer read-only for the do
block. The application retains ownership of its descriptor.

- For `:dmabuf`, the exporter must support a linear CPU mapping. Rust waits
  for implicit writers and brackets each block with
  [DMA-BUF CPU synchronization](https://docs.kernel.org/driver-api/dma-buf.html#cpu-access-to-dma-buffer-objects).
  Tiled layouts, row padding and GPU-only allocations need separate handling.
- For `:memfd`, create the file with `MFD_ALLOW_SEALING`, size it, then add
  `F_SEAL_SHRINK`. This still allows the producer to refill the slot. An
  existing unsealed file requires `unsafe_allow_unsealed = true`. Only use
  this with trusted producers that prevent truncation. Even with a size
  check per block, concurrent truncation can crash the process.

Mix these sources with dense CPU arrays in a named batch. Packing reads the
mapping directly and writes compressed bytes into registered io_uring
buffers. Raw storage copies the bytes once into those buffers. The input
can be refilled while disk writes are pending. This path uses the CPU
writer. For a CUDA-capable exporter and device, use a separate direct import.

```julia
using CUDA
frames = Vortex.cu_dmabuf(fd, UInt16, (640, 480, 8))
Vortex.cuwriter(dir, (; frames); rows_per_file = 4096,
                block_rows = 8, bit_width = 12) do writer
    while acquire!()
        Vortex.write(writer, frames)
        release!()
    end
end
```

`cu_dmabuf` returns a `CuArray` whose shared storage owns the mapping.
Import once per slot. Resolve producer fences before each use and wait
for other GPU consumers before recycling. The [CUDA driver](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__EXTRES__INTEROP.html)
documents native `DMABUF_FD` import on Tegra starting with Thor. Unsupported
imports raise an error. The CUDA writer still transfers its output to
registered host buffers for disk I/O.

### GPUDirect Storage

On a supported Linux host, set `gds = true` to require NVIDIA cuFile for data
segments. This implies direct I/O. The scan fails if the driver, filesystem or
configuration cannot provide this path. It never retries with the staged
reader. Leave `gds` off for the normal portable CUDA path.

```julia
Vortex.cuscan("images.vortex"; select = (:image, :score), gds = true) do batches
    for batch in batches
        @show size(batch.image), size(batch.score)
    end
end
```

- Build with a recent Linux `$CUDA_PATH/include/cufile.h` that exposes
  `CUFILE_PARAM_GDS_FALLBACK_IO` and make `libcufile.so.0` available at runtime.
  The ordinary CUDA reader also builds without the GDS headers.
- Use a GDS-capable GPU and local ext4 or XFS storage. Network filesystems
  can route data through system memory and are excluded. Follow NVIDIA's
  [cuFile configuration guide](https://docs.nvidia.com/gpudirect-storage/api-reference-guide/usage.html).
  The driver must report `allow_compat_mode`, `force_compat_mode`,
  `vanilla_posix_io_mode` and `gds_fallback_io` as false. Vortex leaves the
  process-wide driver configuration unchanged.
- The CPU still handles file metadata, zone maps and scan orchestration.
  GDS reads the EOF marker separately to avoid fetching adjacent tensor data
  during footer discovery. Data reads target registered CUDA allocations.
  Unaligned segments can require padding or a device-side copy. Decompression
  may also allocate. For experimental direct writes use
  [the strict cuFile writer](https://github.com/DarrylGamroth/VortexStreams.jl/blob/main/RECORDING.md#cuda) with `gds = true`.

## Lazy columns

Each batch contains read-only `Vortex.VortexArray{T}` vectors. Keep a column
after the scan, slice it, or apply another native expression to it.

```julia
ids = Vortex.scan(first, "cities.vortex"; select = :id).id
window = view(ids, 2:3)
doubled = Vortex.apply(Vortex.root() * 2, window)
Vortex.isdecoded(doubled)  # false
collect(doubled)           # [4, 6]
Vortex.isdecoded(ids)      # false
```

## Memory and types

- `scan` fetches native arrays on demand. Vortex may decode data for a filter
  or projection. Julia keeps the encoding that Vortex returns. The first value
  access requests and caches canonical buffers for that column or slice.
  `isdecoded` reports the Julia cache state, independent of the native encoding.
- Julia reads numeric and bit-packed buffers directly. UTF-8 values are
  `StringViews.StringView`s. A retained column or individual view can keep
  larger native buffers alive. Copy a single value with `String(s)` or
  `Vector{UInt8}(b)` to release that dependency.
- List rows in a scan are read-only views sharing a child column. Nested fields
  and list elements decode on access. An individual list can outlive the scan.
- `read` copies selected values recursively into Julia storage. `write` copies
  data into native buffers and replaces the destination file. A failed write
  can leave an incomplete file.
- Scalar columns also support signed and unsigned integers up to 64 bits,
  `Float16`, `Float32`, `Float64`, `Bool`, UTF-8 strings and `missing`.
  Nullable values use `Union{Missing,T}` at any nesting level. Supply concrete
  element types for empty columns.
- Tables require a non-nullable top-level struct with at least one field.
  The supported extensions are timestamps and fixed-shape tensors.
  Select the fields you need to skip unsupported columns.

## Tests

```sh
export VORTEX_TEST_URING_DIR=/dev/shm
julia --project=. -e 'using Pkg; Pkg.instantiate(); Pkg.test()'
```

For registered CPU and CUDA tests, set `VORTEX_TEST_URING_DIR` to a
writable local scratch directory on a Linux filesystem supporting direct
I/O. The process needs io_uring and sufficient locked memory. This enables
memfd tests. Set `VORTEX_TEST_DMA_HEAP=/dev/dma_heap/system` as well to
exercise DMA-BUF acquisition with a Linux system heap.
The CUDA suite then expects direct import to succeed. On a device known to
reject it, set `VORTEX_TEST_CUDA_DMABUF=unsupported` to check for the
specific driver error instead.

With the CUDA environment above, run the optional GPU tests in the same Julia
session. The tests require an NVIDIA GPU and check device pointer equality,
retained views, cross-stream work, sample order and invalid inputs.

```julia
include("test/cuda.jl")
```


To exercise real cuFile reads, set `VORTEX_TEST_GDS_DIR` to a writable
directory on GDS-capable storage before running the GPU tests. The optional
test requires a successful two-column read and validates both outputs.

For positive two-column cuFile write tests set `VORTEX_TEST_GDS_WRITE_DIR`
to a compatible scratch volume. Set `VORTEX_TEST_GDS_WRITE=unsupported`
on a known unsupported system to exercise rejection.

## Maintenance

CI runs the package tests and Aqua on Julia LTS and stable. The stable job
reports Julia coverage to Codecov. Dependabot checks GitHub Actions weekly.
The package is distributed under [Apache-2.0](LICENSE).

### CUDA coverage

The stable CPU job includes the entire package in its coverage report.
Maintainers with write access can supplement it with a real CUDA run.
Codecov tracks the `cuda` flag separately and carries the last report forward
between hardware runs. Rerun after changes to the extension, provider or GPU
tests. A carried report does not establish that a new revision ran on a GPU.

Use a clean checkout of the current main commit. Set `GPU_PROJECT` to a
Julia environment containing this checkout via `Pkg.develop`, CUDA 6.6,
VortexCUDA_jll and CoverageTools. Use a fresh
checkout without old coverage files. Run from the repository root on Linux
with a CUDA device, io_uring and direct I/O available.

```bash
set -e
test -z "$(git status --porcelain)"
test -z "$(find ext -iname '*cuda*.cov' -print -quit)"
export VORTEX_TEST_URING_DIR=/dev/shm
julia --project="$GPU_PROJECT" --startup-file=no --code-coverage="@$PWD/ext" test/cuda.jl
julia --project="$GPU_PROJECT" --startup-file=no -e '
    using CoverageTools
    files = filter(f -> occursin("cuda", lowercase(f.filename)), process_folder("ext"))
    LCOV.writefile("lcov.info", files)'
gh workflow run cuda-coverage.yml --ref main -f revision="$(git rev-parse HEAD)" -F report=@lcov.info
```

The workflow checks the commit and extension file list and sends the LCOV
report to Codecov using GitHub OIDC. It runs no CUDA code itself.
