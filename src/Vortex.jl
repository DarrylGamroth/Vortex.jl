# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

"""Read and write Tables.jl data using the Vortex C library."""
module Vortex

import Artifacts
import Vortex_jll
import Libdl
using StringViews: StringView
import JSON
import Tables
import Dates
using Dates: DateTime

include("ffi.jl")
include("columns.jl")
include("fixed.jl")
include("samples.jl")
include("types.jl")
include("unions.jl")
include("tensors.jl")
include("expressions.jl")
include("variants.jl")
include("scan.jl")
include("borrowed.jl")
include("tensor_reader.jl")
include("write.jl")
include("tensor_source.jl")
include("tensor_writer.jl")

end
