#pragma once

#include "../../../handle.h"
#include "../../../operator.h"
#include "../../../tensor.h"
#include "../../../../../build/h3_ninetoothed/h3_qk_norm_rope.h"
#include "../../../ninetoothed/utils.h"

#include <cstddef>
#include <vector>

namespace op::h3_qk_norm_rope::ninetoothed {

class Descriptor final : public InfiniopDescriptor {
public:
    Descriptor(
        infiniopHandle_t handle,
        infiniopTensorDescriptor_t q_out_desc,
        infiniopTensorDescriptor_t k_out_desc,
        infiniopTensorDescriptor_t q_desc,
        infiniopTensorDescriptor_t k_desc,
        infiniopTensorDescriptor_t q_weight_desc,
        infiniopTensorDescriptor_t k_weight_desc,
        infiniopTensorDescriptor_t cache_desc,
        infiniopTensorDescriptor_t positions_desc,
        float q_epsilon,
        float k_epsilon)
        : InfiniopDescriptor{handle->device, handle->device_id},
          _q_out_shape{q_out_desc->shape()}, _q_out_strides{q_out_desc->strides()},
          _k_out_shape{k_out_desc->shape()}, _k_out_strides{k_out_desc->strides()},
          _q_shape{q_desc->shape()}, _q_strides{q_desc->strides()},
          _k_shape{k_desc->shape()}, _k_strides{k_desc->strides()},
          _q_weight_shape{q_weight_desc->shape()}, _q_weight_strides{q_weight_desc->strides()},
          _k_weight_shape{k_weight_desc->shape()}, _k_weight_strides{k_weight_desc->strides()},
          _cache_shape{cache_desc->shape()}, _cache_strides{cache_desc->strides()},
          _positions_shape{positions_desc->shape()}, _positions_strides{positions_desc->strides()},
          _weight_dtype{q_weight_desc->dtype()},
          _tokens{q_desc->shape()[0]},
          _q_epsilon{static_cast<float>(q_epsilon)},
          _k_epsilon{static_cast<float>(k_epsilon)} {}

    static infiniStatus_t create(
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
        float k_epsilon);

    infiniStatus_t calculate(
        void *q_out,
        void *k_out,
        const void *q,
        const void *k,
        const void *q_weight,
        const void *k_weight,
        const void *cache,
        const void *positions,
        void *stream) const;

private:
    using Size = ::ninetoothed::Tensor<>::Size;
    using Stride = ::ninetoothed::Tensor<>::Stride;

    std::vector<Size> _q_out_shape;
    std::vector<Stride> _q_out_strides;
    std::vector<Size> _k_out_shape;
    std::vector<Stride> _k_out_strides;
    std::vector<Size> _q_shape;
    std::vector<Stride> _q_strides;
    std::vector<Size> _k_shape;
    std::vector<Stride> _k_strides;
    std::vector<Size> _q_weight_shape;
    std::vector<Stride> _q_weight_strides;
    std::vector<Size> _k_weight_shape;
    std::vector<Stride> _k_weight_strides;
    std::vector<Size> _cache_shape;
    std::vector<Stride> _cache_strides;
    std::vector<Size> _positions_shape;
    std::vector<Stride> _positions_strides;
    infiniDtype_t _weight_dtype;
    size_t _tokens;
    float _q_epsilon;
    float _k_epsilon;
};

} // namespace op::h3_qk_norm_rope::ninetoothed
