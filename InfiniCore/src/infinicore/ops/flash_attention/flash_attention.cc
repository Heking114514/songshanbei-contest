#include "infinicore/ops/flash_attention.hpp"

#include "../../utils.hpp"

namespace infinicore::op {

INFINICORE_GRAPH_OP_DISPATCHERS_IMPL(FlashAttention);

FlashAttention::FlashAttention(Tensor out, const Tensor &q, const Tensor &k, const Tensor &v, const Tensor &total_kv_len, float scale, bool is_causal, bool full_kv) {
    INFINICORE_ASSERT_TENSORS_SAME_DEVICE(out, q, k, v, total_kv_len);
    INFINICORE_GRAPH_OP_DISPATCH(out->device().getType(),
                                 out, q, k, v, total_kv_len, scale, is_causal, full_kv);
}

void FlashAttention::execute(Tensor out, const Tensor &q, const Tensor &k, const Tensor &v, const Tensor &total_kv_len, float scale, bool is_causal, bool full_kv) {
    INFINICORE_GRAPH_OP_RECORD_OR_RUN(FlashAttention, out, q, k, v, total_kv_len, scale, is_causal, full_kv);
}

Tensor flash_attention(const Tensor &q, const Tensor &k, const Tensor &v, const Tensor &total_kv_len, float scale, bool is_causal) {
    Shape shape = q->shape();
    int idx = shape.size() - 1;
    shape[idx] = v->shape()[idx];
    auto out = Tensor::empty(shape, q->dtype(), q->device());
    flash_attention_(out, q, k, v, total_kv_len, scale, is_causal);
    return out;
}

void flash_attention_(Tensor out, const Tensor &q, const Tensor &k, const Tensor &v, const Tensor &total_kv_len, float scale, bool is_causal) {
    FlashAttention::execute(out, q, k, v, total_kv_len, scale, is_causal, false);
}

void flash_attention_full_kv_(Tensor out, const Tensor &q, const Tensor &k, const Tensor &v,
                              const Tensor &total_kv_len, float scale) {
    FlashAttention::execute(out, q, k, v, total_kv_len, scale, false, true);
}
} // namespace infinicore::op
