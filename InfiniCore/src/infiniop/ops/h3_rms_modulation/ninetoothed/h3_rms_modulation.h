#pragma once

#include "../../../handle.h"
#include "../../../operator.h"
#include "../../../tensor.h"
#include "../../../../../build/h3_ninetoothed/h3_rms_modulation.h"
#include "../../../ninetoothed/utils.h"

#include <cstddef>
#include <vector>

namespace op::h3_rms_modulation::ninetoothed {

class Descriptor final : public InfiniopDescriptor {
public:
    Descriptor(
        infiniopHandle_t handle,
        infiniopTensorDescriptor_t output_desc,
        infiniopTensorDescriptor_t residual_desc,
        infiniopTensorDescriptor_t x_desc,
        infiniopTensorDescriptor_t branch_desc,
        infiniopTensorDescriptor_t weight_desc,
        infiniopTensorDescriptor_t table_desc,
        infiniopTensorDescriptor_t indices_desc,
        int mode,
        float epsilon,
        int block_size)
        : InfiniopDescriptor{handle->device, handle->device_id},
          _output_shape{output_desc->shape()}, _output_strides{output_desc->strides()},
          _residual_shape{residual_desc->shape()}, _residual_strides{residual_desc->strides()},
          _x_shape{x_desc->shape()}, _x_strides{x_desc->strides()},
          _branch_shape{branch_desc->shape()}, _branch_strides{branch_desc->strides()},
          _weight_shape{weight_desc->shape()}, _weight_strides{weight_desc->strides()},
          _table_shape{table_desc->shape()}, _table_strides{table_desc->strides()},
          _indices_shape{indices_desc->shape()}, _indices_strides{indices_desc->strides()},
          _weight_dtype{weight_desc->dtype()},
          _tokens{x_desc->shape()[1]}, _mode{mode}, _epsilon{epsilon} {}

    static infiniStatus_t create(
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
        int block_size);

    infiniStatus_t calculate(
        void *output,
        void *residual,
        const void *x,
        const void *branch,
        const void *weight,
        const void *table,
        const void *indices,
        void *stream) const;

private:
    using Size = ::ninetoothed::Tensor<>::Size;
    using Stride = ::ninetoothed::Tensor<>::Stride;

    std::vector<Size> _output_shape;
    std::vector<Stride> _output_strides;
    std::vector<Size> _residual_shape;
    std::vector<Stride> _residual_strides;
    std::vector<Size> _x_shape;
    std::vector<Stride> _x_strides;
    std::vector<Size> _branch_shape;
    std::vector<Stride> _branch_strides;
    std::vector<Size> _weight_shape;
    std::vector<Stride> _weight_strides;
    std::vector<Size> _table_shape;
    std::vector<Stride> _table_strides;
    std::vector<Size> _indices_shape;
    std::vector<Stride> _indices_strides;
    infiniDtype_t _weight_dtype;
    size_t _tokens;
    int _mode;
    float _epsilon;
};

} // namespace op::h3_rms_modulation::ninetoothed
