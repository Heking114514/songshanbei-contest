#pragma once

#include <infinicore/context/context.hpp>
#include <infinicore/ops/distributed/allreduce.hpp>
#include <infiniop/ops/h3_ordered_gate.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <vector>

namespace infinilm::models::minimax_h3::ordered_gate_detail {

constexpr size_t rank_count = 8;
constexpr size_t pattern_size = 128;
constexpr size_t channels = 16;
constexpr size_t count = 27570 * 5376;
constexpr size_t mismatch_tiles = count / INFINIOP_H3_RING_PROBE_TILE;
constexpr size_t round_elements = 524288 * rank_count;
constexpr std::array<int, rank_count> ring{0, 1, 3, 2, 4, 6, 5, 7};

using Pattern = std::array<uint16_t, pattern_size>;
using Patterns = std::array<Pattern, rank_count>;

inline float expand_bf16(uint16_t value) {
    const uint32_t bits = static_cast<uint32_t>(value) << 16;
    float result;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

inline uint16_t add_bf16(uint16_t left, uint16_t right) {
    const float sum = expand_bf16(left) + expand_bf16(right);
    uint32_t bits;
    std::memcpy(&bits, &sum, sizeof(bits));
    return static_cast<uint16_t>((bits + 0x7fff + ((bits >> 16) & 1u)) >> 16);
}

inline Patterns make_patterns(uint32_t state) {
    Patterns result{};
    for (auto &rank : result) {
        for (auto &value : rank) {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            const auto exponent = 123u + ((state >> 16) % 9u);
            value = static_cast<uint16_t>((state & 0x807fu) | (exponent << 7));
        }
    }
    return result;
}

inline Patterns expected_patterns(const Patterns &inputs) {
    Patterns expected{};
    for (size_t owner = 0; owner < rank_count; ++owner) {
        expected[owner] = inputs[ring[(owner + 1) % rank_count]];
        for (size_t step = 2; step <= rank_count; ++step) {
            const auto &source = inputs[ring[(owner + step) % rank_count]];
            for (size_t lane = 0; lane < pattern_size; ++lane) {
                expected[owner][lane] = add_bf16(expected[owner][lane], source[lane]);
            }
        }
    }
    return expected;
}

inline bool verify_model_ring(infinicore::Tensor &probe, infinicore::Tensor &pattern_table,
                              infinicore::Tensor &mismatch_counts,
                              std::vector<int32_t> &host_counts, infinicclComm_t comm, int rank) {
    using namespace infinicore;
    auto stream = context::getStream();
    auto *pattern_data = reinterpret_cast<uint16_t *>(pattern_table->data());
    auto *expected_data = pattern_data + pattern_size;
    auto *counts = reinterpret_cast<int32_t *>(mismatch_counts->data());
    bool exact = true;
    for (uint32_t seed : {90u, 174u}) {
        const auto probes = make_patterns(seed);
        const auto expected = expected_patterns(probes);
        context::memcpyH2D(pattern_data, probes[rank].data(), sizeof(Pattern), false);
        context::memcpyH2D(expected_data, expected.data(), sizeof(Patterns), false);
        const auto filled = infiniopH3RingProbe(stream, probe->data(), pattern_data, counts, 0);
        // Keep collective order even if a rank could not launch a probe kernel.
        op::distributed::allreduce_(probe, probe, INFINICCL_SUM, comm);
        context::setDeviceMemoryAsync(counts, 0xff, mismatch_tiles * sizeof(int32_t), stream);
        const auto checked = infiniopH3RingProbe(stream, probe->data(), expected_data, counts, 1);
        context::syncStream();
        size_t mismatches = count;
        if (filled == INFINI_STATUS_SUCCESS && checked == INFINI_STATUS_SUCCESS) {
            context::memcpyD2H(host_counts.data(), counts, mismatch_tiles * sizeof(int32_t));
            if (std::all_of(host_counts.begin(), host_counts.end(), [](int32_t value) {
                    return value >= 0 && value <= INFINIOP_H3_RING_PROBE_TILE;
                })) {
                mismatches = std::accumulate(host_counts.begin(), host_counts.end(), size_t{0});
            }
        }
        exact = exact && mismatches == 0;
        std::fprintf(stderr, "H3_ACTUAL_RING rank=%d seed=%u count=%zu mismatches=%zu\n",
                     rank, seed, count, mismatches);
        std::fflush(stderr);
    }
    return exact;
}

}  // namespace infinilm::models::minimax_h3::ordered_gate_detail
