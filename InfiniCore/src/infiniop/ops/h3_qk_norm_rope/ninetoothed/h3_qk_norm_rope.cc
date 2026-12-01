#include "h3_qk_norm_rope.h"

#include <cmath>

namespace op::h3_qk_norm_rope::ninetoothed {

infiniStatus_t Descriptor::create(
    infiniopHandle_t handle,
    Descriptor **desc_ptr,
    infiniopTensorDescriptor_t q_out_desc,
    infiniopTensorDescriptor_t k_out_desc,
    infiniopTensorDescriptor_t q_desc,
    infiniopTensorDescriptor_t k_desc,
    infiniopTensorDescriptor_t q_weight_desc,
    infiniopTensorDescriptor_t k_weight_desc,
    infiniopTensorDescriptor_t cache_desc,
    infiniopTensorDescriptor_t positions_desc,
    float q_epsilon,
    float k_epsilon) {
    CHECK_OR_RETURN(std::isfinite(q_epsilon) && std::isfinite(k_epsilon)
                        && q_epsilon > 0 && k_epsilon > 0,
                    INFINI_STATUS_BAD_PARAM);
    const auto &s = q_desc->shape();
    CHECK_OR_RETURN(s.size() == 3 && s[0] <= 2147483647 && s[1] > 0 && s[1] <= 64
                        && s[2] == 128,
                    INFINI_STATUS_BAD_TENSOR_SHAPE);
    CHECK_OR_RETURN(k_desc->shape() == s && q_out_desc->shape() == s && k_out_desc->shape() == s
                        && q_weight_desc->shape().size() == 1
                        && q_weight_desc->shape()[0] == 128
                        && k_weight_desc->shape() == q_weight_desc->shape()
                        && cache_desc->shape().size() == 2 && cache_desc->shape()[0] > 0
                        && cache_desc->shape()[1] > 0 && cache_desc->shape()[1] <= 128
                        && cache_desc->shape()[1] % 6 == 0
                        && positions_desc->shape().size() == 1
                        && positions_desc->shape()[0] == s[0],
                    INFINI_STATUS_BAD_TENSOR_SHAPE);
    for (const auto desc : {q_out_desc, k_out_desc, q_desc, k_desc, cache_desc}) {
        CHECK_OR_RETURN(desc->dtype() == INFINI_DTYPE_BF16, INFINI_STATUS_BAD_TENSOR_DTYPE);
    }
    CHECK_OR_RETURN(positions_desc->dtype() == INFINI_DTYPE_I64
                        && q_weight_desc->dtype() == k_weight_desc->dtype()
                        && (q_weight_desc->dtype() == INFINI_DTYPE_BF16
                            || q_weight_desc->dtype() == INFINI_DTYPE_F32),
                    INFINI_STATUS_BAD_TENSOR_DTYPE);
    for (const auto desc : {q_out_desc, k_out_desc, q_weight_desc, k_weight_desc,
                            cache_desc, positions_desc}) {
        CHECK_OR_RETURN(desc->isContiguous(), INFINI_STATUS_BAD_TENSOR_STRIDES);
    }
    for (const auto desc : {q_desc, k_desc}) {
        CHECK_OR_RETURN(desc->strides()[2] == 1 && desc->strides()[1] >= 128
                            && desc->strides()[0]
                                >= static_cast<ptrdiff_t>(s[1]) * desc->strides()[1],
                        INFINI_STATUS_BAD_TENSOR_STRIDES);
    }

    *desc_ptr = new Descriptor(
        handle, q_out_desc, k_out_desc, q_desc, k_desc, q_weight_desc,
        k_weight_desc, cache_desc, positions_desc, q_epsilon, k_epsilon);
    return INFINI_STATUS_SUCCESS;
}

infiniStatus_t Descriptor::calculate(
    void *q_out,
    void *k_out,
    const void *q,
    const void *k,
    const void *q_weight,
    const void *k_weight,
    const void *cache,
    const void *positions,
    void *stream) const {
    if (_tokens == 0) {
        return INFINI_STATUS_SUCCESS;
    }

    auto q_out_nt{::ninetoothed::Tensor{q_out, _q_out_shape, _q_out_strides}};
    auto k_out_nt{::ninetoothed::Tensor{k_out, _k_out_shape, _k_out_strides}};
    auto q_nt{::ninetoothed::Tensor{q, _q_shape, _q_strides}};
    auto k_nt{::ninetoothed::Tensor{k, _k_shape, _k_strides}};
    auto q_weight_nt{::ninetoothed::Tensor{q_weight, _q_weight_shape, _q_weight_strides}};
    auto k_weight_nt{::ninetoothed::Tensor{k_weight, _k_weight_shape, _k_weight_strides}};
    auto cache_nt{::ninetoothed::Tensor{cache, _cache_shape, _cache_strides}};
    auto positions_nt{::ninetoothed::Tensor{positions, _positions_shape, _positions_strides}};

    auto q_epsilon_nt{::ninetoothed::Tensor{_q_epsilon}};
    auto k_epsilon_nt{::ninetoothed::Tensor{_k_epsilon}};

    if (launch_h3_qk_norm_rope(
            stream, q_nt, q_weight_nt, cache_nt, positions_nt, q_out_nt,
            q_epsilon_nt, static_cast<int>(_weight_dtype))) {
        return INFINI_STATUS_NOT_IMPLEMENTED;
    }
    if (launch_h3_qk_norm_rope(
            stream, k_nt, k_weight_nt, cache_nt, positions_nt, k_out_nt,
            k_epsilon_nt, static_cast<int>(_weight_dtype))) {
        return INFINI_STATUS_NOT_IMPLEMENTED;
    }
    return INFINI_STATUS_SUCCESS;
}

} // namespace op::h3_qk_norm_rope::ninetoothed
