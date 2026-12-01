"""Transpose each 64x128 V tile for full-KV H3 FlashAttention."""
import ninetoothed as nt
import ninetoothed.language as ntl


def arrangement(value, sequence, packed):
    return value, sequence, packed.tile((1024,))


def application(value, sequence, packed):
    index = packed.offsets(0).to(ntl.int32)
    blocks = (sequence + 63) // 64
    head = index // (blocks * 8192)
    block = (index // 8192) % blocks
    channel = (index // 64) % 128
    row = index % 64
    packed = value.source[0, head, block * 64 + row, channel]


def premake(sequence):
    return arrangement, application, (
        nt.Tensor(4, dtype=nt.bfloat16, other=0),
        nt.Tensor(0, constexpr=True, value=sequence),
        nt.Tensor(1, dtype=nt.bfloat16),
    )
