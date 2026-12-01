import enum
import functools

import ninetoothed
import ninetoothed.language as ntl
from ninetoothed import Tensor

BLOCK_SIZE_M = ninetoothed.block_size()
BLOCK_SIZE_N = ninetoothed.block_size()


class CausalVariant(enum.IntEnum):
    """Please refer to `<https://docs.pytorch.org/docs/stable/generated/torch.nn.attention.bias.CausalVariant.html>`_."""

    UPPER_LEFT = enum.auto()

    LOWER_RIGHT = enum.auto()


def arrangement(
    query,
    key,
    value,
    total_kv_len,
    present_key,
    present_value,
    present_key_slot,
    present_value_slot,
    attn_mask,
    is_causal,
    scale,
    output,
    with_attn_mask,
    causal_variant,
    with_kv_cache,
    block_size_m=None,
    block_size_n=None,
    head_group_size=None,
    packed_value=False,
):
    def arrange_query_or_output(input):
        arranged = input.tile((1, 1, block_size_m, -1)).tile(
            (1, query.shape[-3] // key.shape[-3] if head_group_size is None
             else head_group_size, 1, 1)
        )
        arranged.dtype = arranged.dtype.squeeze((0, 2, 3))
        arranged.dtype.dtype = arranged.dtype.dtype.squeeze((0, 1))

        return arranged

    def arrange_key_or_value(input):
        arranged = (
            input.tile((1, 1, block_size_n, -1))
            .tile((1, 1, -1, -1))
            .expand((-1, -1, query_arranged.shape[-2], -1))
        )
        arranged.dtype = arranged.dtype.squeeze((0, 1, 3))
        arranged.dtype.dtype = arranged.dtype.dtype.squeeze((0, 1))

        return arranged

    def arrange_total_kv_len(input, shape):
        arranged = input.tile((1,))
        arranged = arranged.unsqueeze(1).unsqueeze(2).unsqueeze(3).expand(
            (-1, *shape[1:])
        )
        return arranged

    def arrange_present_key_or_present_value(input):
        arranged = input.tile((1, 1, block_size_m, block_size_n))
        arranged.dtype = arranged.dtype.squeeze((0, 1))

        return arranged

    def arrange_attn_mask(input):
        arranged = input.tile((1, 1, block_size_m, block_size_n)).tile((1, 1, 1, -1))
        arranged.dtype = arranged.dtype.squeeze((0, 1, 2))
        arranged.dtype.dtype = arranged.dtype.dtype.squeeze((0, 1))

        return arranged

    if block_size_m is None:
        block_size_m = BLOCK_SIZE_M

    if block_size_n is None:
        block_size_n = BLOCK_SIZE_N

    query_arranged = arrange_query_or_output(query)
    key_arranged = arrange_key_or_value(key)
    value_arranged = value if packed_value else arrange_key_or_value(value)
    total_kv_len_arranged = arrange_total_kv_len(total_kv_len, query_arranged.shape)
    present_key_arranged = arrange_present_key_or_present_value(present_key)
    present_value_arranged = arrange_present_key_or_present_value(present_value)
    present_key_slot_arranged = arrange_present_key_or_present_value(present_key_slot)
    present_value_slot_arranged = arrange_present_key_or_present_value(
        present_value_slot
    )
    attn_mask_arranged = arrange_attn_mask(attn_mask)
    is_causal_arranged = is_causal
    scale_arranged = scale
    output_arranged = arrange_query_or_output(output)
    with_attn_mask_arranged = with_attn_mask
    causal_variant_arranged = causal_variant

    if with_kv_cache:
        return (
            query_arranged,
            key_arranged,
            value_arranged,
            total_kv_len_arranged,
            present_key_arranged,
            present_value_arranged,
            present_key_slot_arranged,
            present_value_slot_arranged,
            attn_mask_arranged,
            is_causal_arranged,
            scale_arranged,
            output_arranged,
            with_attn_mask_arranged,
            causal_variant_arranged,
        )

    return (
        query_arranged,
        key_arranged,
        value_arranged,
        total_kv_len_arranged,
        attn_mask_arranged,
        is_causal_arranged,
        scale_arranged,
        output_arranged,
        with_attn_mask_arranged,
        causal_variant_arranged,
    )


def application_with_kv_cache(
    query,
    key,
    value,
    total_kv_len,
    present_key,
    present_value,
    present_key_slot,
    present_value_slot,
    attn_mask,
    is_causal,
    scale,
    output,
    with_attn_mask,
    causal_variant,
):
    present_key_slot = present_key  # noqa: F841
    present_value_slot = present_value  # noqa: F841

    application_without_kv_cache(
        query,
        key,
        value,
        total_kv_len,
        attn_mask,
        is_causal,
        scale,
        output,
        with_attn_mask,
        causal_variant,
    )


def application_without_kv_cache(
    query,
    key,
    value,
    total_kv_len,
    attn_mask,
    is_causal,
    scale,
    output,
    with_attn_mask,
    causal_variant,
):
    actual_kv_len = total_kv_len[0]

    for i in range(query.shape[0]):
        query_i = query[i]

        acc = ntl.zeros((query_i.shape[-2], query_i.shape[-1]), dtype=ntl.float32)
        lse = ntl.zeros((query_i.shape[-2],), dtype=ntl.float32)
        max = ntl.full((query_i.shape[-2],), float("-inf"), dtype=ntl.float32)

        for j in range((actual_kv_len + key.dtype.shape[0] - 1) // key.dtype.shape[0]):
            qk = ntl.dot(query_i, ntl.trans(key[j])) * (1.4426950408889634 * scale.to(ntl.float32))

            key_pos = key[j].offsets(-2)
            qk = ntl.where(key_pos < actual_kv_len, qk, float("-inf"))

            if with_attn_mask:
                qk += attn_mask[j]

            if is_causal:
                query_pos = query[i].offsets(-2)

                mask = query_pos[:, None] >= key_pos[None, :]
                if causal_variant == 2:  # CausalVariant.LOWER_RIGHT:
                    mask = (
                        query_pos[:, None] + actual_kv_len - query.source.shape[-2]
                        >= key_pos[None, :]
                    )
                else:
                    mask = query_pos[:, None] >= key_pos[None, :]

                qk = ntl.where(mask, qk, float("-inf"))

            next_max = ntl.maximum(max, ntl.max(qk, 1))
            # A lower-right causal row (or an explicit mask) may have no
            # visible keys in this block. Keep its running maximum at -inf,
            # but avoid -inf - -inf while forming probabilities/correction.
            normalizer = next_max
            if is_causal or with_attn_mask:
                normalizer = ntl.where(next_max == float("-inf"), 0.0, next_max)
            stable_qk = ntl.exp2(qk - normalizer[:, None])

            alpha = ntl.exp2(max - normalizer)
            acc = acc * alpha[:, None] + ntl.dot(stable_qk.to(value[i].dtype), value[j])
            max = next_max
            lse = lse * alpha + ntl.sum(stable_qk, 1)

        denominator = ntl.where(lse > 0, lse, 1.0)
        acc /= denominator[:, None]
        output[i] = acc  # noqa: F841



def application_equal_heads_masked(
    query, key, value, total_kv_len, attn_mask, is_causal, scale, output,
    with_attn_mask, causal_variant,
):
    # Phase7 baseline: mask every KV block, including complete ones.
    actual_kv_len = total_kv_len[0]
    query_i = query[0]
    acc = ntl.zeros((query_i.shape[-2], query_i.shape[-1]), dtype=ntl.float32)
    lse = ntl.zeros((query_i.shape[-2],), dtype=ntl.float32)
    maximum = ntl.full((query_i.shape[-2],), float("-inf"), dtype=ntl.float32)
    for j in range((actual_kv_len + key[0].shape[-2] - 1) // key[0].shape[-2]):
        qk = ntl.dot(query_i, ntl.trans(key[j])) * (1.4426950408889634 * scale.to(ntl.float32))
        qk = ntl.where(key[j].offsets(-2) < actual_kv_len, qk, float("-inf"))
        next_maximum = ntl.maximum(maximum, ntl.max(qk, 1))
        probability = ntl.exp2(qk - next_maximum[:, None])
        correction = ntl.exp2(maximum - next_maximum)
        acc = acc * correction[:, None]
        acc = ntl.dot(probability.to(value[j].dtype), value[j], accumulator=acc)
        lse = lse * correction + ntl.sum(probability, 1)
        maximum = next_maximum
    # Empty logical KV is a valid padded batch member: no loop executes,
    # its zero accumulator must remain zero rather than becoming 0/0.
    denominator = ntl.where(actual_kv_len > 0, lse, 1.0)
    output[0] = acc / denominator[:, None]  # noqa: F841


def application_equal_heads(
    query, key, value, total_kv_len, attn_mask, is_causal, scale, output,
    with_attn_mask, causal_variant,
):
    # Selected only for noncausal, equal-head attention. Keep device lengths:
    # a shorter logical KV length must never expose the padded physical tail.
    actual_kv_len = total_kv_len[0]
    query_i = query[0]
    acc = ntl.zeros((query_i.shape[-2], query_i.shape[-1]), dtype=ntl.float32)
    lse = ntl.zeros((query_i.shape[-2],), dtype=ntl.float32)
    maximum = ntl.full((query_i.shape[-2],), float("-inf"), dtype=ntl.float32)
    full_blocks = actual_kv_len // key[0].shape[-2]

    # The full blocks need no score mask. Only the final partial block does.
    for j in range(full_blocks):
        qk = ntl.dot(query_i, ntl.trans(key[j])) * (1.4426950408889634 * scale.to(ntl.float32))
        next_maximum = ntl.maximum(maximum, ntl.max(qk, 1))
        probability = ntl.exp2(qk - next_maximum[:, None])
        correction = ntl.exp2(maximum - next_maximum)
        acc = acc * correction[:, None]
        acc = ntl.dot(probability.to(value[j].dtype), value[j], accumulator=acc)
        lse = lse * correction + ntl.sum(probability, 1)
        maximum = next_maximum

    for j in range(full_blocks, (actual_kv_len + key[0].shape[-2] - 1) // key[0].shape[-2]):
        qk = ntl.dot(query_i, ntl.trans(key[j])) * (1.4426950408889634 * scale.to(ntl.float32))
        qk = ntl.where(key[j].offsets(-2) < actual_kv_len, qk, float("-inf"))
        next_maximum = ntl.maximum(maximum, ntl.max(qk, 1))
        probability = ntl.exp2(qk - next_maximum[:, None])
        correction = ntl.exp2(maximum - next_maximum)
        acc = acc * correction[:, None]
        acc = ntl.dot(probability.to(value[j].dtype), value[j], accumulator=acc)
        lse = lse * correction + ntl.sum(probability, 1)
        maximum = next_maximum

    # Empty logical KV is a valid padded batch member: no loop executes,
    # its zero accumulator must remain zero rather than becoming 0/0.
    denominator = ntl.where(actual_kv_len > 0, lse, 1.0)
    output[0] = acc / denominator[:, None]  # noqa: F841


def application_full_kv_packed_value(
    query, key, value, total_kv_len, attn_mask, is_causal, scale, output,
    with_attn_mask, causal_variant,
):
    # The caller guarantees all KV rows are valid. The packed V storage may
    # include zero padding to a tile boundary, so use the physical K extent.
    actual_kv_len = key.source.shape[-2]
    query_i = query[0]
    acc = ntl.zeros((query_i.shape[-2], query_i.shape[-1]), dtype=ntl.float32)
    lse = ntl.zeros((query_i.shape[-2],), dtype=ntl.float32)
    maximum = ntl.full((query_i.shape[-2],), float("-inf"), dtype=ntl.float32)
    full_blocks = actual_kv_len // key[0].shape[-2]

    # The full blocks need no score mask. Only the final partial block does.
    for j in range(full_blocks):
        qk = ntl.dot(query_i, ntl.trans(key[j])) * (1.4426950408889634 * scale.to(ntl.float32))
        next_maximum = ntl.maximum(maximum, ntl.max(qk, 1))
        probability = ntl.exp2(qk - next_maximum[:, None])
        correction = ntl.exp2(maximum - next_maximum)
        acc = acc * correction[:, None]
        row = key[j].offsets(-2).to(ntl.int32) % 64
        column = key[j].offsets(-1).to(ntl.int32)
        head = key[j].offsets(-3).to(ntl.int32)
        linear = column[None, :] * 64 + row[:, None]
        gathered_v = value.source[0, head, j * 64 + linear // 128, linear % 128]
        # The layout pass needs an explicit BF16 tile to type the gathered dot operand.
        tile = ntl.zeros((64, 128), dtype=ntl.bfloat16)
        packed_v = ntl.where(tile != 0, tile, gathered_v)
        acc = ntl.dot(probability.to(key[j].dtype), packed_v, accumulator=acc)
        lse = lse * correction + ntl.sum(probability, 1)
        maximum = next_maximum

    for j in range(full_blocks, (actual_kv_len + key[0].shape[-2] - 1) // key[0].shape[-2]):
        qk = ntl.dot(query_i, ntl.trans(key[j])) * (1.4426950408889634 * scale.to(ntl.float32))
        qk = ntl.where(key[j].offsets(-2) < actual_kv_len, qk, float("-inf"))
        next_maximum = ntl.maximum(maximum, ntl.max(qk, 1))
        probability = ntl.exp2(qk - next_maximum[:, None])
        correction = ntl.exp2(maximum - next_maximum)
        acc = acc * correction[:, None]
        row = key[j].offsets(-2).to(ntl.int32) % 64
        column = key[j].offsets(-1).to(ntl.int32)
        head = key[j].offsets(-3).to(ntl.int32)
        linear = column[None, :] * 64 + row[:, None]
        gathered_v = value.source[0, head, j * 64 + linear // 128, linear % 128]
        # The layout pass needs an explicit BF16 tile to type the gathered dot operand.
        tile = ntl.zeros((64, 128), dtype=ntl.bfloat16)
        packed_v = ntl.where(tile != 0, tile, gathered_v)
        acc = ntl.dot(probability.to(key[j].dtype), packed_v, accumulator=acc)
        lse = lse * correction + ntl.sum(probability, 1)
        maximum = next_maximum

    denominator = ntl.where(actual_kv_len > 0, lse, 1.0)
    output[0] = acc / denominator[:, None]  # noqa: F841


def premake(
    with_kv_cache,
    emb_dim=None,
    is_causal=None,
    with_attn_mask=None,
    causal_variant=None,
    dtype=None,
    block_size_m=None,
    block_size_n=None,
    head_group_size=None,
    split_kv_tail=False,
    packed_value=False,
):
    if packed_value and (not split_kv_tail or block_size_n != 64 or emb_dim != 128):
        raise ValueError("Packed V requires full noncausal equal-head attention with 64x128 KV tiles")
    if split_kv_tail and head_group_size != 1:
        raise ValueError("Split KV tail requires the equal-head specialization")
    if head_group_size is not None and (
        head_group_size != 1 or with_kv_cache or is_causal or with_attn_mask
    ):
        raise ValueError("Equal-head specialization requires noncausal attention without KV cache/mask")
    arrangement_ = functools.partial(
        arrangement,
        with_kv_cache=with_kv_cache,
        block_size_m=block_size_m,
        block_size_n=block_size_n,
        head_group_size=head_group_size,
        packed_value=packed_value,
    )

    query, key, value, attn_mask, output = (
        Tensor(
            4,
            dtype=dtype,
            shape_options=(None, None, None, {"constexpr": True, "upper_bound": 128}),
        )
        for _ in range(5)
    )
    total_kv_len = Tensor(1, dtype=ninetoothed.int32)
    present_key, present_value, present_key_slot, present_value_slot = (
        Tensor(4, dtype=dtype) for _ in range(4)
    )
    scale = Tensor(0, dtype=ninetoothed.float64)
    is_causal = Tensor(0, constexpr=True, value=is_causal)
    with_attn_mask = Tensor(0, constexpr=True, value=with_attn_mask)
    causal_variant = Tensor(0, constexpr=True, value=causal_variant)

    if emb_dim is not None:
        for tensor in (query, key, value, attn_mask, output):
            tensor.shape = tensor.shape[:-1] + (emb_dim,)

    if with_kv_cache:
        application = application_with_kv_cache
    elif packed_value:
        application = application_full_kv_packed_value
    elif head_group_size == 1:
        application = application_equal_heads if split_kv_tail else application_equal_heads_masked
    else:
        application = application_without_kv_cache

    tensors = (
        query,
        key,
        value,
        total_kv_len,
        present_key,
        present_value,
        present_key_slot,
        present_value_slot,
        attn_mask,
        is_causal,
        scale,
        output,
        with_attn_mask,
        causal_variant,
    )

    return arrangement_, application, tensors
