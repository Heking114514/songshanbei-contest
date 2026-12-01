#include "infinicore/ops/mha.hpp"
#include "../../utils.hpp"
#include "infinicore/ops/matmul.hpp"
#include "infinicore/ops/softmax.hpp"

#include <cmath>
#include <stdexcept>

namespace infinicore::op {
namespace {
// Softmax's public API executes immediately, unlike Gemm. Keep it in the
// recorded sequence when MHA is captured as a composition of native ops.
class MhaSoftmax final : public graph::GraphOperator {
public:
    explicit MhaSoftmax(const Tensor &values) : values_(values) {}
    void run() const override { softmax_(values_, values_, -1); }
private:
    graph::GraphTensor values_;
};

void apply_softmax(const Tensor &values) {
    if (context::isGraphRecording()) {
        context::addGraphOperator(std::make_shared<MhaSoftmax>(values));
    } else {
        softmax_(values, values, -1);
    }
}
} // namespace

INFINICORE_GRAPH_OP_DISPATCHERS_IMPL(MultiheadAttention);

MultiheadAttention::MultiheadAttention(Tensor out,
                                       const Tensor &q,
                                       const Tensor &k,
                                       const Tensor &v,
                                       std::optional<Tensor> alibi_slopes,
                                       float scale,
                                       bool is_causal) {
    INFINICORE_ASSERT_TENSORS_SAME_DEVICE(out, q, k, v);
    const auto device = out->device().getType();
    const auto planner = plan_dispatcher().lookup(device);
    runner_ = run_dispatcher().lookup(device);
    deleter_ = cleanup_dispatcher().lookup(device);
    if (planner == nullptr || runner_ == nullptr || deleter_ == nullptr) {
        throw std::runtime_error("MHA backend is unavailable for this device");
    }
    planned_meta_ = planner(out, q, k, v, alibi_slopes, scale, is_causal);
}

void MultiheadAttention::execute(Tensor out,
                                 const Tensor &q,
                                 const Tensor &k,
                                 const Tensor &v,
                                 std::optional<Tensor> alibi_slopes,
                                 float scale,
                                 bool is_causal) {
    INFINICORE_GRAPH_OP_RECORD_OR_RUN(
        MultiheadAttention,
        out, q, k, v, alibi_slopes, scale, is_causal);
}

Tensor mha(
    const Tensor &q,
    const Tensor &k,
    const Tensor &v,
    std::optional<Tensor> alibi_slopes,
    float scale,
    bool is_causal) {
    auto out = Tensor::empty(q->shape(), q->dtype(), q->device());
    mha_(out, q, k, v, alibi_slopes, scale, is_causal);
    return out;
}

void mha_(Tensor out,
          const Tensor &q,
          const Tensor &k,
          const Tensor &v,
          std::optional<Tensor> alibi_slopes,
          float scale,
          bool is_causal) {
    if (q->device().getType() == Device::Type::HYGON) {
        // Qwen3-VL vision still uses public BSHD MHA. Compose the official
        // InfiniCore operators so graph recording works without an ATen backend.
        INFINICORE_ASSERT_TENSORS_SAME_DEVICE(out, q, k, v);
        if (q->ndim() != 4 || k->ndim() != 4 || v->ndim() != 4
            || out->shape() != q->shape() || k->shape() != v->shape()) {
            throw std::invalid_argument("Hygon MHA expects compatible rank-4 BSHD tensors");
        }
        const auto batch = q->size(0), query_length = q->size(1);
        const auto heads = q->size(2), width = q->size(3);
        const auto key_length = k->size(1), key_heads = k->size(2);
        if (batch == 0 || query_length == 0 || key_length == 0
            || heads == 0 || key_heads == 0 || width == 0
            || batch != k->size(0) || width != k->size(3)
            || heads % key_heads != 0) {
            throw std::invalid_argument("Hygon MHA has incompatible B/S/H/D dimensions");
        }
        if (is_causal || alibi_slopes.has_value()) {
            throw std::invalid_argument("Hygon native MHA supports non-causal attention without ALiBi");
        }
        const auto dtype = q->dtype();
        if ((dtype != DataType::F16 && dtype != DataType::BF16
             && dtype != DataType::F32)
            || k->dtype() != dtype || v->dtype() != dtype || out->dtype() != dtype
            || !std::isfinite(scale)) {
            throw std::invalid_argument("Hygon MHA requires matching floating dtypes and a finite scale");
        }
        const auto groups = heads / key_heads;
        // Folding grouped query heads into rows avoids duplicating K/V.
        auto query = q->permute({0, 2, 1, 3})->contiguous()
                         ->view({batch * key_heads, groups * query_length, width});
        auto key = k->permute({0, 2, 3, 1})->contiguous()
                       ->view({batch * key_heads, width, key_length});
        auto value = v->permute({0, 2, 1, 3})->contiguous()
                         ->view({batch * key_heads, key_length, width});
        auto probabilities = matmul(query, key, scale);
        apply_softmax(probabilities);
        auto result = matmul(probabilities, value)
                          ->view({batch, heads, query_length, width})
                          ->permute({0, 2, 1, 3});
        out->copy_from(result);
        return;
    }
    MultiheadAttention::execute(out, q, k, v, alibi_slopes, scale, is_causal);
}

} // namespace infinicore::op
