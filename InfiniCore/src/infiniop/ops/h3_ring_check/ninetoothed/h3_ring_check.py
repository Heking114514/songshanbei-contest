"""Fill and check the full-size RCCL ring probe as raw BF16 bits."""

import ninetoothed as nt
import ninetoothed.language as ntl


def arrangement(probe, patterns, mismatches):
    rows = probe.tile((1, 512)).squeeze(1)
    rows.dtype = rows.dtype.squeeze(0)
    counts = mismatches.tile((1, 1)).squeeze(1)
    counts.dtype = counts.dtype.squeeze(0)
    return rows, patterns.tile((-1, -1)).squeeze(0), counts


def application(probe, patterns, mismatches):
    pos = probe.offsets(-2).to(ntl.int32) * 512 + probe.offsets(-1).to(ntl.int32)
    channel_size = (probe.source.shape[0] * 512) // 16
    channel_pos = pos % channel_size
    round_start = channel_pos // 4194304 * 4194304
    remaining = ntl.minimum(channel_size - round_start, 4194304)
    chunk_size = (remaining + 8191) // 8192 * 1024
    owner = (channel_pos - round_start) // chunk_size
    expected = patterns.source[owner, pos % 128]
    # An indexed singleton store has a scalar mask after the block reduction.
    mismatches[0] = ntl.sum((probe != expected).to(ntl.int32), axis=0)


def premake():
    return arrangement, application, (
        nt.Tensor(2, dtype=nt.uint16, other=0),
        nt.Tensor(2, dtype=nt.uint16, other=0),
        nt.Tensor(2, dtype=nt.int32),
    )
