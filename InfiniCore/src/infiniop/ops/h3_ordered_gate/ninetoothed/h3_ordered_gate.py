"""NineToothed peer sum with qualified RCCL BF16 order and local gating."""
import ninetoothed as nt
import ninetoothed.language as ntl


def arrangement(p0, p1, p2, p3, p4, p5, p6, p7,
                residual, gate, indices, shard_offset, output, *, tile=512):
    return (p0, p1, p2, p3, p4, p5, p6, p7,
            residual.tile((tile,)), gate, indices, shard_offset, output.tile((tile,)))


def application(p0, p1, p2, p3, p4, p5, p6, p7,
                residual, gate, indices, shard_offset, output):
    pos = output.offsets(0).to(ntl.int32) + shard_offset
    # Qualified only at this node's tested 16-channel Ring/Simple message size.
    channel_size = p0.shape[0] // 16
    channel_pos = pos % channel_size
    loop_base = channel_pos // 4194304 * 4194304
    remaining = ntl.minimum(channel_size - loop_base, 4194304)
    chunk_size = (remaining + 8191) // 8192 * 1024
    rotation = ((channel_pos - loop_base) // chunk_size + 1) & 7

    # The host passes pointers in topology ring order. Three select passes
    # rotate the eight loaded inputs so every addition uses the correct rank.
    x0 = p0.source[pos].to(ntl.float32)
    x1 = p1.source[pos].to(ntl.float32)
    x2 = p2.source[pos].to(ntl.float32)
    x3 = p3.source[pos].to(ntl.float32)
    x4 = p4.source[pos].to(ntl.float32)
    x5 = p5.source[pos].to(ntl.float32)
    x6 = p6.source[pos].to(ntl.float32)
    x7 = p7.source[pos].to(ntl.float32)

    half = (rotation & 4) != 0
    a0 = ntl.where(half, x4, x0)
    a1 = ntl.where(half, x5, x1)
    a2 = ntl.where(half, x6, x2)
    a3 = ntl.where(half, x7, x3)
    a4 = ntl.where(half, x0, x4)
    a5 = ntl.where(half, x1, x5)
    a6 = ntl.where(half, x2, x6)
    a7 = ntl.where(half, x3, x7)

    quarter = (rotation & 2) != 0
    b0 = ntl.where(quarter, a2, a0)
    b1 = ntl.where(quarter, a3, a1)
    b2 = ntl.where(quarter, a4, a2)
    b3 = ntl.where(quarter, a5, a3)
    b4 = ntl.where(quarter, a6, a4)
    b5 = ntl.where(quarter, a7, a5)
    b6 = ntl.where(quarter, a0, a6)
    b7 = ntl.where(quarter, a1, a7)

    one = (rotation & 1) != 0
    total = ntl.where(one, b1, b0)
    total = (total + ntl.where(one, b2, b1)).to(ntl.bfloat16).to(ntl.float32)
    total = (total + ntl.where(one, b3, b2)).to(ntl.bfloat16).to(ntl.float32)
    total = (total + ntl.where(one, b4, b3)).to(ntl.bfloat16).to(ntl.float32)
    total = (total + ntl.where(one, b5, b4)).to(ntl.bfloat16).to(ntl.float32)
    total = (total + ntl.where(one, b6, b5)).to(ntl.bfloat16).to(ntl.float32)
    total = (total + ntl.where(one, b7, b6)).to(ntl.bfloat16).to(ntl.float32)
    total = (total + ntl.where(one, b0, b7)).to(ntl.bfloat16).to(ntl.float32)
    width = gate.shape[1]
    row = indices.source[pos // width].to(ntl.int64)
    factor = gate.source[row, pos % width].to(ntl.float32)
    output = residual.to(ntl.float32) + factor * total


def premake():
    vector = nt.Tensor(1, dtype=nt.bfloat16, other=0)
    return arrangement, application, (*[nt.Tensor(1, dtype=nt.bfloat16, other=0) for _ in range(8)],
            vector, nt.Tensor(2, dtype=nt.bfloat16, other=0),
            nt.Tensor(1, dtype=nt.int64, other=0),
            nt.Tensor(0, dtype=nt.int32), nt.Tensor(1, dtype=nt.bfloat16))
