"""NineToothed H3 Q/K RMSNorm and packed-axis RoPE kernel.

The public H3 operator composes one generated kernel for Q and one for K.
Each kernel preserves BF16 normalization, packed one-axis positions,
invalid-position row-zero fallback, and non-interleaved rotation.
"""

from __future__ import annotations

import ninetoothed
import ninetoothed.language as ntl
from ninetoothed import Tensor


HEAD_TILE = 128


def arrangement(x, weight, cache, positions, output, epsilon, *, block_size=None):
    def rows(value):
        result = value.tile((1, 1, HEAD_TILE)).squeeze(2)
        result.dtype = result.dtype.squeeze((0, 1))
        return result
    x_rows = rows(x)
    position_rows = positions.tile((1,)).unsqueeze(1).expand((-1, x_rows.shape[1]))
    position_rows.dtype = position_rows.dtype.squeeze(0)
    return (x_rows, weight.tile((HEAD_TILE,)).squeeze(0).unsqueeze(0).unsqueeze(0).expand(x_rows.shape), cache.tile((-1, -1)).squeeze(0),
            position_rows, rows(output), epsilon)


def application(x, weight, cache, positions, output, epsilon):
    width = x.shape[0]
    half = cache.source.shape[1] // 2

    x_f32 = x.to(ntl.float32)
    rms = ntl.rsqrt(ntl.sum(x_f32 * x_f32, axis=0) / width + epsilon)
    normalized = (x_f32 * weight.to(ntl.float32) * rms).to(x.dtype)

    position = positions.to(ntl.int64)
    valid = (position >= 0) & (position < cache.shape[0])
    position = ntl.where(valid, position, 0)
    lane = x.offsets(-1)
    rotate_lane = lane % half
    cos = cache.source[position, rotate_lane].to(ntl.float32)
    sin = cache.source[position, rotate_lane + half].to(ntl.float32)
    pair_lane = (lane + half) % (2 * half)
    paired_x = x[pair_lane].to(ntl.float32)
    paired_weight = weight[pair_lane].to(ntl.float32)
    paired = (paired_x * paired_weight * rms).to(x.dtype).to(ntl.float32)
    normalized = normalized.to(ntl.float32)
    rotated = ntl.where(
        lane < half,
        normalized * cos - paired * sin,
        normalized * cos + paired * sin,
    )
    output = ntl.where(lane < 2 * half, rotated, normalized)  # noqa: F841


def premake(dtype=None, weight_dtype=None):
    x = Tensor(3, dtype=dtype)
    weight = Tensor(1, dtype=weight_dtype)
    cache = Tensor(2, dtype=dtype)
    positions = Tensor(1, dtype=ninetoothed.int64)
    output = Tensor(3, dtype=dtype)
    epsilon = Tensor(0, dtype=ninetoothed.float32)
    return arrangement, application, (
        x,
        weight,
        cache,
        positions,
        output,
        epsilon,
    )
