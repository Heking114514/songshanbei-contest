#include "h3_modulation.h"

#include <limits>

namespace op::h3_modulation::ninetoothed {

infiniStatus_t Descriptor::create(
    infiniopHandle_t handle,
    Descriptor **desc_ptr,
    infiniopTensorDescriptor_t output_desc,
    infiniopTensorDescriptor_t x_desc,
    infiniopTensorDescriptor_t branch_desc,
    infiniopTensorDescriptor_t table_desc,
    infiniopTensorDescriptor_t indices_desc,
    int mode) {
    CHECK_OR_RETURN(mode >= 0 && mode <= 3, INFINI_STATUS_BAD_PARAM);
    const auto &shape = x_desc->shape();
    CHECK_OR_RETURN(shape.size() == 3 && shape[0] == 1 && shape[2] > 0
                        && shape[2] <= std::numeric_limits<size_t>::max() / 6,
                    INFINI_STATUS_BAD_TENSOR_SHAPE);
    CHECK_OR_RETURN(output_desc->shape() == shape && branch_desc->shape() == shape
                        && table_desc->shape().size() == 2 && table_desc->shape()[0] > 0
                        && table_desc->shape()[1] == 6 * shape[2]
                        && indices_desc->shape().size() == 1
                        && indices_desc->shape()[0] == shape[1],
                    INFINI_STATUS_BAD_TENSOR_SHAPE);
    CHECK_OR_RETURN(output_desc->dtype() == INFINI_DTYPE_BF16
                        && x_desc->dtype() == INFINI_DTYPE_BF16
                        && branch_desc->dtype() == INFINI_DTYPE_BF16
                        && table_desc->dtype() == INFINI_DTYPE_BF16
                        && indices_desc->dtype() == INFINI_DTYPE_I64,
                    INFINI_STATUS_BAD_TENSOR_DTYPE);
    CHECK_OR_RETURN(output_desc->isContiguous() && x_desc->isContiguous()
                        && branch_desc->isContiguous() && table_desc->isContiguous()
                        && indices_desc->isContiguous(),
                    INFINI_STATUS_BAD_TENSOR_STRIDES);

    *desc_ptr = new Descriptor(
        handle, output_desc, x_desc, branch_desc, table_desc, indices_desc, mode);
    return INFINI_STATUS_SUCCESS;
}

infiniStatus_t Descriptor::calculate(
    void *output,
    const void *x,
    const void *branch,
    const void *table,
    const void *indices,
    void *stream) const {
    if (_tokens == 0) {
        return INFINI_STATUS_SUCCESS;
    }

    auto output_nt{::ninetoothed::Tensor{output, _output_shape, _output_strides}};
    auto x_nt{::ninetoothed::Tensor{x, _x_shape, _x_strides}};
    auto branch_nt{::ninetoothed::Tensor{branch, _branch_shape, _branch_strides}};
    auto table_nt{::ninetoothed::Tensor{table, _table_shape, _table_strides}};
    auto indices_nt{::ninetoothed::Tensor{indices, _indices_shape, _indices_strides}};

    // Mode is a generated constexpr specialization. The dispatcher chooses
    // the exact AOT artifact, while the shape/dtype parameters stay runtime
    // values so the original operator API remains shape-generic.
    if (launch_h3_modulation(
            stream, x_nt, branch_nt, table_nt, indices_nt, NineToothedTensor{}, output_nt, _mode)) {
        return INFINI_STATUS_NOT_IMPLEMENTED;
    }
    return INFINI_STATUS_SUCCESS;
}

} // namespace op::h3_modulation::ninetoothed
