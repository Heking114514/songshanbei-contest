"""NineToothed H3 RMSNorm plus checkpoint modulation.

The fused kernel keeps the original H3 arithmetic order:
  residual gate (mode 2) -> RMSNorm -> scale -> shift
with the same BF16 materialization points as the pre-optimization graph.
"""

from __future__ import annotations

import ninetoothed
import ninetoothed.language as ntl
from ninetoothed import Tensor


def arrangement(x, branch, weight, table, indices, mode, epsilon, output, residual, *, block_size=None):
    width = 8192
    def rows(value):
        result = value.tile((1, 1, width)).squeeze((0, 2))
        result.dtype = result.dtype.squeeze((0, 1))
        return result
    index_rows = indices.tile((1,))
    index_rows.dtype = index_rows.dtype.squeeze(0)
    return (rows(x), rows(branch), weight.tile((width,)).squeeze(0).unsqueeze(0).expand(rows(x).shape),
            table.tile((-1, -1)).squeeze(0), index_rows, mode, epsilon,
            rows(output), rows(residual))


def application(x, branch, weight, table, indices, mode, epsilon, output, residual):
    row = indices.to(ntl.int64)
    width = x.source.shape[2]
    lane = x.offsets(-1)
    # The gated attention residual (mode 2) is followed by MLP modulation.
    offset = 0 if mode == 0 else 3
    gate = table.source[row, 2 * width + lane]
    gated = (x.to(ntl.float32) + gate.to(ntl.float32)
             * branch.to(ntl.float32)).to(x.dtype)
    value = ntl.where(mode == 2, gated, x)
    if mode == 2:
        residual = value
    value_f32 = value.to(ntl.float32)
    rms = ntl.rsqrt(ntl.sum(value_f32 * value_f32, axis=0) / width + epsilon)
    normalized = (value_f32 * weight.to(ntl.float32) * rms).to(x.dtype)
    scale = table.source[row, (offset + 1) * width + lane]
    shift = table.source[row, offset * width + lane]
    intermediate = (normalized.to(ntl.float32)
                    + normalized.to(ntl.float32) * scale.to(ntl.float32)).to(x.dtype)
    output = intermediate.to(ntl.float32) + shift.to(ntl.float32)


def premake(dtype=None, weight_dtype=None, block_size=None, mode=None):
    x = Tensor(3, dtype=dtype)
    branch = Tensor(3, dtype=dtype)
    weight = Tensor(1, dtype=weight_dtype)
    table = Tensor(2, dtype=dtype)
    indices = Tensor(1, dtype=ninetoothed.int64)
    mode = Tensor(0, constexpr=True, value=mode)
    epsilon = Tensor(0, dtype=ninetoothed.float32)
    output = Tensor(3, dtype=dtype)
    residual = Tensor(3, dtype=dtype)
    return arrangement, application, (
        x, branch, weight, table, indices, mode, epsilon, output, residual)
