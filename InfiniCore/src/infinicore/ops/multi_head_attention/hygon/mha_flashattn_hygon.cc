#if 0 // Replaced by NineToothed FlashAttention; retained only as historical source.
#include "infinicore/ops/mha.hpp"
#include "infinicore/context/context.hpp"

#include "infinicore/adaptor/aten_adaptor.hpp"

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

#include <ATen/ops/arange.h>
#include <ATen/ops/matmul.h>
#include <ATen/ops/softmax.h>
#include <c10/hip/HIPGuard.h>

namespace infinicore::op::mha_impl::flashattn {
namespace {

// Validate every supported semantic before converting to ATen. The formal H3
// call is non-causal without ALiBi; the generic operator retains its original
// causal/GQA support and rejects unsupported layouts instead of dropping them.
void validate(const Tensor &out, const Tensor &q, const Tensor &k, const Tensor &v,
              const std::optional<Tensor> &alibi_slopes, float scale) {
    if (q->ndim() != 4 || k->ndim() != 4 || v->ndim() != 4 || out->ndim() != 4) {
        throw std::invalid_argument("Hygon MHA expects rank-4 Q/K/V/output");
    }
    if (out->shape() != q->shape() || k->shape() != v->shape()
        || q->size(0) != k->size(0) || q->size(1) != k->size(1)
        || q->size(3) != k->size(3) || v->size(3) != k->size(3)
        || q->size(2) == 0 || k->size(2) == 0
        || q->size(2) % k->size(2) != 0) {
        throw std::invalid_argument("Hygon MHA has incompatible B/S/H/D shapes");
    }
    if (alibi_slopes.has_value()) {
        throw std::invalid_argument("Hygon explicit MHA does not support ALiBi");
    }
    if (!std::isfinite(scale) || scale <= 0.0f) {
        throw std::invalid_argument("Hygon MHA scale must be finite and positive");
    }
    const auto dtype = q->dtype();
    if ((dtype != DataType::F16 && dtype != DataType::BF16)
        || k->dtype() != dtype || v->dtype() != dtype || out->dtype() != dtype) {
        throw std::invalid_argument("Hygon MHA requires matching F16 or BF16 tensors");
    }
    for (const auto &tensor : {out, q, k, v}) {
        if (tensor->device() != q->device() || tensor->stride(3) != 1) {
            throw std::invalid_argument("Hygon MHA tensors must share a device and have unit head stride");
        }
    }
}

void explicit_attention(at::Tensor &out, const at::Tensor &q, const at::Tensor &k,
                        const at::Tensor &v, float scale, bool is_causal) {
    auto query = q.permute({0, 2, 1, 3});
    auto key = k.permute({0, 2, 1, 3});
    auto value = v.permute({0, 2, 1, 3});
    const int64_t num_q_heads = query.size(1);
    const int64_t num_kv_heads = key.size(1);
    if (num_q_heads != num_kv_heads) {
        const int64_t repeat = num_q_heads / num_kv_heads;
        key = key.unsqueeze(2).repeat({1, 1, repeat, 1, 1})
                  .reshape({query.size(0), num_q_heads, key.size(2), key.size(3)});
        value = value.unsqueeze(2).repeat({1, 1, repeat, 1, 1})
                    .reshape({query.size(0), num_q_heads, value.size(2), value.size(3)});
    }

    // Keep the same mathematical operation order as the reference SDPA
    // definition: QK^T, scale, optional causal mask, row softmax, PV.
    auto scores = at::matmul(query, key.transpose(-2, -1));
    scores.mul_(static_cast<double>(scale));
    if (is_causal) {
        // Construct the mask as a comparison rather than materializing a
        // temporary ones matrix and negating it.
        auto rows = at::arange(query.size(2), q.options().dtype(at::kInt));
        auto cols = at::arange(key.size(2), q.options().dtype(at::kInt));
        auto allowed = rows.unsqueeze(1) >= cols.unsqueeze(0);
        scores.masked_fill_(allowed.logical_not(),
                            -std::numeric_limits<float>::infinity());
    }
    scores = at::softmax(scores, -1);
    auto result = at::matmul(scores, value);
    out.copy_(result.permute({0, 2, 1, 3}));
}

} // namespace

struct PlannedMeta {
    graph::GraphTensor out, q, k, v;
    std::optional<graph::GraphTensor> alibi_slopes;
    float scale;
    bool is_causal;
};

void *plan(Tensor out, const Tensor &q, const Tensor &k, const Tensor &v,
           std::optional<Tensor> alibi_slopes, float scale, bool is_causal) {
    validate(out, q, k, v, alibi_slopes, scale);
    return new PlannedMeta{
        graph::GraphTensor(out), graph::GraphTensor(q), graph::GraphTensor(k),
        graph::GraphTensor(v),
        alibi_slopes ? std::optional<graph::GraphTensor>(graph::GraphTensor(*alibi_slopes))
                     : std::nullopt,
        scale, is_causal};
}

void run(void *planned_meta) {
#if INFINICORE_TORCH_VERSION_GE_2_11
    c10::cuda::CUDAStreamGuard guard(infinicore::adaptor::get_hip_stream());
#else
    c10::hip::HIPStreamGuard guard(infinicore::adaptor::get_hip_stream());
#endif
    auto *p = reinterpret_cast<PlannedMeta *>(planned_meta);
    auto q = infinicore::adaptor::to_aten_tensor(p->q);
    auto k = infinicore::adaptor::to_aten_tensor(p->k);
    auto v = infinicore::adaptor::to_aten_tensor(p->v);
    const bool copy_back = !p->out->is_contiguous();
    Tensor out_work_ic = copy_back ? p->out->contiguous() : Tensor(p->out);
    auto out_work = infinicore::adaptor::to_aten_tensor(out_work_ic);
    explicit_attention(out_work, q, k, v, p->scale, p->is_causal);
    if (copy_back) {
        p->out->copy_from(out_work_ic);
    }
}

void cleanup(void **planned_meta_ptr) {
    delete *reinterpret_cast<PlannedMeta **>(planned_meta_ptr);
    *planned_meta_ptr = nullptr;
}

static bool registered = []() {
    MultiheadAttention::plan_dispatcher().registerDevice(Device::Type::HYGON, &plan);
    MultiheadAttention::run_dispatcher().registerDevice(Device::Type::HYGON, &run);
    MultiheadAttention::cleanup_dispatcher().registerDevice(Device::Type::HYGON, &cleanup);
    return true;
}();

} // namespace infinicore::op::mha_impl::flashattn
#endif // ENABLE_HYGON_API && ENABLE_ATEN
