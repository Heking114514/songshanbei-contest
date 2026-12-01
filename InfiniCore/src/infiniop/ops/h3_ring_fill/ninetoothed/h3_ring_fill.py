"""Fill and check the full-size RCCL ring probe as raw BF16 bits."""

import ninetoothed as nt
import ninetoothed.language as ntl


def arrangement(probe, pattern):
    return probe, pattern


def application(probe, pattern):
    lane = probe.offsets(0).to(ntl.int32) % 128
    probe = pattern.source[lane]


def premake():
    return arrangement, application, (
        nt.Tensor(1, dtype=nt.uint16),
        nt.Tensor(1, dtype=nt.uint16, other=0),
    )
