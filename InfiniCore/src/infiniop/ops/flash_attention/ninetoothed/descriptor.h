#ifndef __FLASH_ATTENTION_DESCRIPTOR_H__
#define __FLASH_ATTENTION_DESCRIPTOR_H__

#include "../../../handle.h"
#include "../../../operator.h"
#include "../../../tensor.h"

#ifdef ENABLE_H3_NINETOOTHED
#include "../../../../../build/h3_ninetoothed/flash_attention.h"
#include "../../../../../build/h3_ninetoothed/h3_pack_value.h"
#include "h3_policy.h"
#else
#include "../../../../../build/ninetoothed/flash_attention.h"
#endif
#include "../../../ninetoothed/utils.h"

namespace op::flash_attention::ninetoothed {

class Descriptor final : public InfiniopDescriptor {
public:
    Descriptor(infiniopHandle_t handle,
               infiniopTensorDescriptor_t out_desc,
               infiniopTensorDescriptor_t q_desc,
               infiniopTensorDescriptor_t k_desc,
               infiniopTensorDescriptor_t v_desc,
               infiniopTensorDescriptor_t total_kv_len,
               double scale,
               char is_causal,
               bool full_kv) : InfiniopDescriptor{handle->device, handle->device_id},
                                 _query_shape{q_desc->shape()},
                                 _query_strides{q_desc->strides()},
                                 _key_shape{k_desc->shape()},
                                 _key_strides{k_desc->strides()},
                                 _value_shape{v_desc->shape()},
                                 _value_strides{v_desc->strides()},
                                 _total_kv_shape{total_kv_len->shape()},
                                 _total_kv_strides{total_kv_len->strides()},
                                 _output_strides{out_desc->strides()},
                                 _dtype{q_desc->dtype()},
                                 _scale{scale},
                                 _is_causal{is_causal} {
#ifdef ENABLE_H3_NINETOOTHED
        _layout_variant = h3_flash_variant(_is_causal, _query_shape, _key_shape,
            _query_strides, _key_strides, _value_strides, _output_strides);
        if (full_kv && handle->device == INFINI_DEVICE_HYGON && _layout_variant == 14) {
            _packed_rows = (_key_shape[2] + 63) / 64 * 64;
        }
#else
        (void)full_kv;
#endif
    }

    ~Descriptor() = default;

    size_t get_workspace_size() const {
#ifdef ENABLE_H3_NINETOOTHED
        return _packed_rows * _key_shape[1] * _key_shape[3] * sizeof(uint16_t);
#else
        return 0;
#endif
    }

    infiniStatus_t calculate(void *workspace,
                             size_t workspace_size,
                             void *out,
                             const void *q,
                             const void *k,
                             const void *v,
                             const void *total_kv_len,
                             void *stream) const {
        uint64_t empty_shape[4]{};
        int64_t empty_strides[4]{};

        auto query{::ninetoothed::Tensor{q, _query_shape, _query_strides}};
        auto key{::ninetoothed::Tensor{k, _key_shape, _key_strides}};
        auto value{::ninetoothed::Tensor{v, _value_shape, _value_strides}};
        auto total_kv_length{::ninetoothed::Tensor{total_kv_len, _total_kv_shape, _total_kv_strides}};

        NineToothedTensor attn_mask{nullptr, empty_shape, empty_strides};
        NineToothedTensor is_causal{};
        NineToothedTensor scale{const_cast<double *>(&_scale), nullptr, nullptr};
        auto output{::ninetoothed::Tensor{out, _query_shape, _output_strides}};
        NineToothedTensor with_attn_mask{};
        NineToothedTensor causal_variant{};

#ifdef ENABLE_H3_NINETOOTHED
        int layout_variant = _layout_variant;
        // Exact AOT variants encode the allocator's 16-byte alignment. A view
        // with an unaligned base keeps the runtime-stride, unaligned program.
        const auto pointer_bits = reinterpret_cast<std::uintptr_t>(q)
            | reinterpret_cast<std::uintptr_t>(k)
            | reinterpret_cast<std::uintptr_t>(v)
            | reinterpret_cast<std::uintptr_t>(out);
        if (layout_variant >= 6 && (pointer_bits & 15u)) layout_variant = 1;
        if (layout_variant == 14 && _packed_rows != 0 && workspace
            && workspace_size >= get_workspace_size()
            && (reinterpret_cast<std::uintptr_t>(workspace) & 15u) == 0) {
            const auto head_stride = _packed_rows * _key_shape[3];
            const auto elements = _key_shape[1] * head_stride;
            uint64_t flat_shape[] = {elements};
            int64_t flat_strides[] = {1};
            NineToothedTensor flat{workspace, flat_shape, flat_strides};
            NineToothedTensor sequence{};
            if (launch_h3_pack_value(stream, value, sequence, flat)) {
                return INFINI_STATUS_NOT_IMPLEMENTED;
            }
            uint64_t packed_shape[] = {1, _key_shape[1], _packed_rows, _key_shape[3]};
            int64_t packed_strides[] = {static_cast<int64_t>(elements),
                static_cast<int64_t>(head_stride), static_cast<int64_t>(_key_shape[3]), 1};
            NineToothedTensor packed{workspace, packed_shape, packed_strides};
            return launch_flash_attention(stream, query, key, packed, total_kv_length,
                attn_mask, is_causal, scale, output, with_attn_mask, causal_variant, 0, 15)
                ? INFINI_STATUS_NOT_IMPLEMENTED : INFINI_STATUS_SUCCESS;
        }
        if (launch_flash_attention(stream, query, key, value, total_kv_length,
                attn_mask, is_causal, scale, output, with_attn_mask, causal_variant,
                _is_causal, layout_variant)) {
            return INFINI_STATUS_NOT_IMPLEMENTED;
        }
#else
        const auto with_kv_cache_{0};
        const auto emb_dim_{_query_shape[3]};
        const auto is_causal_{_is_causal};
        const auto with_attn_mask_{0};
        const auto causal_variant_{2};
        const auto dtype_{_dtype};

        constexpr auto block_size_m_{256};
        constexpr auto block_size_n_{64};

        if (launch_flash_attention(stream,
                                   query,
                                   key,
                                   value,
                                   total_kv_length,
                                   attn_mask,
                                   is_causal,
                                   scale,
                                   output,
                                   with_attn_mask,
                                   causal_variant,
                                   with_kv_cache_,
                                   emb_dim_,
                                   is_causal_,
                                   with_attn_mask_,
                                   causal_variant_,
                                   dtype_,
                                   block_size_m_,
                                   block_size_n_)) {
            return INFINI_STATUS_NOT_IMPLEMENTED;
        }

#endif

        return INFINI_STATUS_SUCCESS;
    }

    static infiniStatus_t create(infiniopHandle_t handle,
                                 Descriptor **desc,
                                 infiniopTensorDescriptor_t out_desc,
                                 infiniopTensorDescriptor_t q_desc,
                                 infiniopTensorDescriptor_t k_desc,
                                 infiniopTensorDescriptor_t v_desc,
                                 infiniopTensorDescriptor_t total_kv_len,
                                 double scale,
                                 char is_causal,
                                 bool full_kv) {
        CHECK_OR_RETURN(q_desc->shape().size() == 4 && k_desc->shape().size() == 4
                            && v_desc->shape().size() == 4
                            && q_desc->shape()[3] == k_desc->shape()[3]
                            && q_desc->shape()[0] == k_desc->shape()[0]
                            && k_desc->shape() == v_desc->shape()
                            && q_desc->shape()[1] > 0 && k_desc->shape()[1] > 0
                            && q_desc->shape()[1] % k_desc->shape()[1] == 0
                            && out_desc->shape() == q_desc->shape()
                            && total_kv_len->shape().size() == 1
                            && total_kv_len->shape()[0] == q_desc->shape()[0],
                        INFINI_STATUS_BAD_TENSOR_SHAPE);
        const auto dtype = q_desc->dtype();
#ifdef ENABLE_H3_NINETOOTHED
        CHECK_OR_RETURN(q_desc->shape()[3] == 128, INFINI_STATUS_BAD_TENSOR_SHAPE);
        CHECK_OR_RETURN(dtype == INFINI_DTYPE_BF16, INFINI_STATUS_BAD_TENSOR_DTYPE);
#else
        const auto head_dim = q_desc->shape()[3];
        CHECK_OR_RETURN(head_dim == 16 || head_dim == 32 || head_dim == 64
                            || head_dim == 128 || head_dim == 256,
                        INFINI_STATUS_BAD_TENSOR_SHAPE);
        CHECK_OR_RETURN(dtype == INFINI_DTYPE_F16 || dtype == INFINI_DTYPE_BF16
                            || dtype == INFINI_DTYPE_F32, INFINI_STATUS_BAD_TENSOR_DTYPE);
#endif
        CHECK_OR_RETURN(k_desc->dtype() == dtype && v_desc->dtype() == dtype
                            && out_desc->dtype() == dtype && total_kv_len->dtype() == INFINI_DTYPE_I32,
                        INFINI_STATUS_BAD_TENSOR_DTYPE);
        *desc = new Descriptor{handle, out_desc, q_desc, k_desc, v_desc, total_kv_len, scale, is_causal, full_kv};

        return INFINI_STATUS_SUCCESS;
    }

private:
    using Size = ::ninetoothed::Tensor<>::Size;

    using Stride = ::ninetoothed::Tensor<>::Stride;

    std::vector<Size> _query_shape;

    std::vector<Stride> _query_strides;

    std::vector<Size> _key_shape;

    std::vector<Stride> _key_strides;

    std::vector<Size> _value_shape;

    std::vector<Stride> _value_strides;

    std::vector<Size> _total_kv_shape;

    std::vector<Stride> _total_kv_strides;

    std::vector<Stride> _output_strides;

    infiniDtype_t _dtype;

    double _scale;

    char _is_causal;
#ifdef ENABLE_H3_NINETOOTHED
    int _layout_variant = 0;
    size_t _packed_rows = 0;
#endif
};

} // namespace op::flash_attention::ninetoothed

#endif // __FLASH_ATTENTION_DESCRIPTOR_H__
