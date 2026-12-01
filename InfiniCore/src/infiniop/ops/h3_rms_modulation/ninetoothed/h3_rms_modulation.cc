#include "h3_rms_modulation.h"

#include <cmath>

namespace op::h3_rms_modulation::ninetoothed {

infiniStatus_t Descriptor::create(
    infiniopHandle_t handle,
    Descriptor **desc_ptr,
    infiniopTensorDescriptor_t output_desc,
    infiniopTensorDescriptor_t residual_desc,
    infiniopTensorDescriptor_t x_desc,
    infiniopTensorDescriptor_t branch_desc,
    infiniopTensorDescriptor_t weight_desc,
    infiniopTensorDescriptor_t table_desc,
    infiniopTensorDescriptor_t indices_desc,
    int mode,
    float epsilon,
    int block_size) {
    CHECK_OR_RETURN(mode >= 0 && mode <= 2 && std::isfinite(epsilon) && epsilon > 0
                        && (block_size == 0 || block_size == 128 || block_size == 256
                            || block_size == 512 || block_size == 1024),
                    INFINI_STATUS_BAD_PARAM);
    const auto &s = x_desc->shape();
    CHECK_OR_RETURN(s.size() == 3 && s[0] == 1 && s[1] <= 2147483647
                        && s[2] > 0 && s[2] <= 8192,
                    INFINI_STATUS_BAD_TENSOR_SHAPE);
    CHECK_OR_RETURN(output_desc->shape() == s && residual_desc->shape() == s
                        && branch_desc->shape() == s && weight_desc->shape().size() == 1
                        && weight_desc->shape()[0] == s[2]
                        && table_desc->shape().size() == 2 && table_desc->shape()[0] > 0
                        && table_desc->shape()[1] == 6 * s[2]
                        && indices_desc->shape().size() == 1 && indices_desc->shape()[0] == s[1],
                    INFINI_STATUS_BAD_TENSOR_SHAPE);
    for (const auto desc : {output_desc, residual_desc, x_desc, branch_desc, table_desc}) {
        CHECK_OR_RETURN(desc->dtype() == INFINI_DTYPE_BF16, INFINI_STATUS_BAD_TENSOR_DTYPE);
        CHECK_OR_RETURN(desc->isContiguous(), INFINI_STATUS_BAD_TENSOR_STRIDES);
    }
    CHECK_OR_RETURN(indices_desc->dtype() == INFINI_DTYPE_I64
                        && (weight_desc->dtype() == INFINI_DTYPE_BF16
                            || weight_desc->dtype() == INFINI_DTYPE_F32),
                    INFINI_STATUS_BAD_TENSOR_DTYPE);
    CHECK_OR_RETURN(weight_desc->isContiguous() && indices_desc->isContiguous(),
                    INFINI_STATUS_BAD_TENSOR_STRIDES);

    *desc_ptr = new Descriptor(
        handle, output_desc, residual_desc, x_desc, branch_desc, weight_desc,
        table_desc, indices_desc, mode, epsilon, block_size);
    return INFINI_STATUS_SUCCESS;
}

infiniStatus_t Descriptor::calculate(
    void *output,
    void *residual,
    const void *x,
    const void *branch,
    const void *weight,
    const void *table,
    const void *indices,
    void *stream) const {
    if (_tokens == 0) {
        return INFINI_STATUS_SUCCESS;
    }

    auto output_nt{::ninetoothed::Tensor{output, _output_shape, _output_strides}};
    auto residual_nt{::ninetoothed::Tensor{residual, _residual_shape, _residual_strides}};
    auto x_nt{::ninetoothed::Tensor{x, _x_shape, _x_strides}};
    auto branch_nt{::ninetoothed::Tensor{branch, _branch_shape, _branch_strides}};
    auto weight_nt{::ninetoothed::Tensor{weight, _weight_shape, _weight_strides}};
    auto table_nt{::ninetoothed::Tensor{table, _table_shape, _table_strides}};
    auto indices_nt{::ninetoothed::Tensor{indices, _indices_shape, _indices_strides}};

    auto epsilon_nt{::ninetoothed::Tensor{_epsilon}};

    if (launch_h3_rms_modulation(
            stream, x_nt, branch_nt, weight_nt, table_nt, indices_nt,
            NineToothedTensor{}, epsilon_nt, output_nt, residual_nt,
            static_cast<int>(_weight_dtype), _mode)) {
        return INFINI_STATUS_NOT_IMPLEMENTED;
    }
    return INFINI_STATUS_SUCCESS;
}

} // namespace op::h3_rms_modulation::ninetoothed
