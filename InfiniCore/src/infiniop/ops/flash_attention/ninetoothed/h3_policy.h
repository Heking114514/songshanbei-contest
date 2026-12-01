#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

// H3 schedules added in this repository use tensor shapes and strides.
// The public Flash ABI uses BHSD; the table stores strides in BSHD order.
// The dispatcher below selects a generic variant when no rule matches.
namespace op::flash_attention::ninetoothed {
struct H3FlashRule {
    size_t batch, query_tokens, key_tokens, heads;
    std::array<std::array<int64_t, 4>, 4> strides_bshd;
    int variant;
};
inline constexpr H3FlashRule h3_flash_rules[] = {
    {1, 65, 33, 7, {{{{58240, 896, 128, 1}}, {{29568, 896, 128, 1}}, {{29568, 896, 128, 1}}, {{58240, 896, 128, 1}}}}, 3},
    {1, 65, 33, 7, {{{{174720, 2688, 128, 1}}, {{88704, 2688, 128, 1}}, {{88704, 2688, 128, 1}}, {{116480, 1792, 128, 1}}}}, 4},
    {1, 2048, 2048, 7, {{{{1835008, 896, 128, 1}}, {{1835008, 896, 128, 1}}, {{1835008, 896, 128, 1}}, {{1835008, 896, 128, 1}}}}, 1},
    {1, 2048, 2048, 7, {{{{5505024, 2688, 128, 1}}, {{5505024, 2688, 128, 1}}, {{5505024, 2688, 128, 1}}, {{3670016, 1792, 128, 1}}}}, 1},
    {1, 27570, 27570, 7, {{{{24702720, 896, 128, 1}}, {{24702720, 896, 128, 1}}, {{24702720, 896, 128, 1}}, {{24702720, 896, 128, 1}}}}, 5},
    {1, 27570, 27570, 7, {{{{74108160, 2688, 128, 1}}, {{74108160, 2688, 128, 1}}, {{74108160, 2688, 128, 1}}, {{49405440, 1792, 128, 1}}}}, 5},
    {1, 65, 33, 7, {{{{58240, 896, 128, 1}}, {{29568, 896, 128, 1}}, {{88704, 2688, 128, 1}}, {{58240, 896, 128, 1}}}}, 1},
    {1, 708, 708, 7, {{{{634368, 896, 128, 1}}, {{634368, 896, 128, 1}}, {{1903104, 2688, 128, 1}}, {{634368, 896, 128, 1}}}}, 1},
    {1, 27570, 27570, 7, {{{{24702720, 896, 128, 1}}, {{24702720, 896, 128, 1}}, {{74108160, 2688, 128, 1}}, {{24702720, 896, 128, 1}}}}, 5},
};

template <class Shape, class Strides>
int h3_flash_variant(bool causal, const Shape &query_shape, const Shape &key_shape,
                     const Strides &query_strides, const Strides &key_strides,
                     const Strides &value_strides, const Strides &output_strides) {
    if (causal || query_shape[1] != key_shape[1]) return 0;
    const Strides *strides[] = {&query_strides, &key_strides, &value_strides, &output_strides};
    constexpr size_t axes[] = {0, 2, 1, 3};
    // Equal-head kernels specialize this dimension in NineToothed IR. Any
    // sliced/reversed last dimension retains the generic runtime-stride ABI.
    for (const auto *stride : strides)
        if ((*stride)[3] != 1) return 0;
    for (const auto &rule : h3_flash_rules) {
        if (query_shape[0] != rule.batch || query_shape[1] != rule.heads
            || query_shape[2] != rule.query_tokens || key_shape[2] != rule.key_tokens) continue;
        bool match = true;
        for (size_t t = 0; t < 4; ++t)
            for (size_t d = 0; d < 4; ++d)
                match = match && (*strides[t])[axes[d]] == rule.strides_bshd[t][d];
        if (match) return 6 + static_cast<int>(&rule - h3_flash_rules);
    }
    return 1;
}
} // namespace op::flash_attention::ninetoothed
