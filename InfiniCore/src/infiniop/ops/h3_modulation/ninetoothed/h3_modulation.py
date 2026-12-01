"""NineToothed H3 AdaLN and gated-residual modulation.

The checkpoint table rows are [attention shift, attention scale, attention
gate, MLP shift, MLP scale, MLP gate], each of width `hidden`.  Each H3 block
selects one row with `indices`; `mode` is a compile-time kernel parameter.
"""

from __future__ import annotations

import ninetoothed
import ninetoothed.language as ntl
from ninetoothed import Tensor


def arrangement(x, branch, table, indices, mode, output, *, block_size=None):
    width = x.shape[2]
    def rows(value):
        result = value.tile((1, 1, width)).squeeze((0, 2))
        result.dtype = result.dtype.squeeze((0, 1))
        return result
    index_rows = indices.tile((1,))
    index_rows.dtype = index_rows.dtype.squeeze(0)
    table_rows = table.tile((-1, -1)).squeeze(0)
    return rows(x), rows(branch), table_rows, index_rows, mode, rows(output)


def application(x, branch, table, indices, mode, output):
    row = indices.to(ntl.int64)
    width = x.shape[0]
    lane = x.offsets(-1)
    # Modes 0/1 use the attention triplet; modes 2/3 use the MLP triplet.
    offset = 0 if mode < 2 else 3
    value = x.to(ntl.float32)
    if mode == 0 or mode == 2:
        shift = table.source[row, offset * width + lane]
        scale = table.source[row, (offset + 1) * width + lane]
        intermediate = (value + value * scale.to(ntl.float32)).to(x.dtype)
        output = intermediate.to(ntl.float32) + shift.to(ntl.float32)
    else:
        gate = table.source[row, (offset + 2) * width + lane]
        output = value + gate.to(ntl.float32) * branch.to(ntl.float32)


def premake(dtype=None, block_size=None, mode=None):
    x = Tensor(3, dtype=dtype)
    branch = Tensor(3, dtype=dtype)
    table = Tensor(2, dtype=dtype)
    indices = Tensor(1, dtype=ninetoothed.int64)
    mode = Tensor(0, constexpr=True, value=mode)
    output = Tensor(3, dtype=dtype)
    return arrangement, application, (x, branch, table, indices, mode, output)
