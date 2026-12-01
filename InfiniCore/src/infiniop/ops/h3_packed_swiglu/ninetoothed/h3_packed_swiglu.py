"""BF16 SwiGLU for the row-interleaved sequence-local H3 projection."""
import math

import ninetoothed as nt
import ninetoothed.language as ntl


def arrangement(packed, output, channels):
    return packed, output.tile((1024,)), channels


def application(packed, output, channels):
    index = output.offsets(0).to(ntl.int32)
    row = index // channels
    column = index % channels
    base = row * (2 * channels) + column
    up = packed.source[base].to(ntl.float32)
    gate = packed.source[base + channels].to(ntl.float32)
    sigmoid = (1.0 / (1.0 + math.exp(-gate))).to(packed.dtype)
    output = (gate * sigmoid.to(ntl.float32)) * up


def premake(channels):
    return arrangement, application, (
        nt.Tensor(1, dtype=nt.bfloat16),
        nt.Tensor(1, dtype=nt.bfloat16),
        nt.Tensor(0, constexpr=True, value=channels),
    )
