#include "infiniop/ops/h3_ordered_gate.h"

#ifdef ENABLE_H3_NINETOOTHED
#include "../../../../build/h3_ninetoothed/h3_ordered_gate.h"
#include "../../../../build/h3_ninetoothed/h3_ring_fill.h"
#include "../../../../build/h3_ninetoothed/h3_ring_check.h"

#include <dlfcn.h>
#endif

__INFINI_C infiniStatus_t infiniopH3PrepareOrderedGate(int rank) {
#ifdef ENABLE_H3_NINETOOTHED
    using CanAccess = int (*)(int *, int, int);
    using EnableAccess = int (*)(int, unsigned);
    using LastError = int (*)();
    static const auto can_access = reinterpret_cast<CanAccess>(dlsym(RTLD_DEFAULT, "hipDeviceCanAccessPeer"));
    static const auto enable_access = reinterpret_cast<EnableAccess>(dlsym(RTLD_DEFAULT, "hipDeviceEnablePeerAccess"));
    static const auto last_error = reinterpret_cast<LastError>(dlsym(RTLD_DEFAULT, "hipGetLastError"));
    if (!can_access || !enable_access || !last_error || rank < 0 || rank >= 8) {
        return INFINI_STATUS_NOT_IMPLEMENTED;
    }
    for (int peer = 0; peer < 8; ++peer) {
        if (peer == rank) continue;
        int available = 0;
        if (can_access(&available, rank, peer) || !available) {
            return INFINI_STATUS_DEVICE_ARCHITECTURE_NOT_SUPPORTED;
        }
        const auto status = enable_access(peer, 0);
        constexpr int peer_access_already_enabled = 704;
        if (status == peer_access_already_enabled) {
            last_error();
        } else if (status != 0) {
            return INFINI_STATUS_DEVICE_ARCHITECTURE_NOT_SUPPORTED;
        }
    }
    return INFINI_STATUS_SUCCESS;
#else
    return INFINI_STATUS_NOT_IMPLEMENTED;
#endif
}

__INFINI_C infiniStatus_t infiniopH3RingProbe(
    void *stream, void *probe, const void *patterns, int32_t *mismatches, int verify) {
#ifdef ENABLE_H3_NINETOOTHED
    if (!probe || !patterns || !mismatches || (verify != 0 && verify != 1)) {
        return INFINI_STATUS_BAD_PARAM;
    }
    constexpr uint64_t elements = 27570 * 5376;
    constexpr uint64_t tile = INFINIOP_H3_RING_PROBE_TILE;
    static_assert(elements % tile == 0);
    uint64_t fill_shape[]{elements};
    uint64_t input_shape[]{128};
    uint64_t probe_shape[]{elements / tile, tile};
    int64_t probe_strides[]{tile, 1};
    uint64_t pattern_shape[]{8, 128};
    uint64_t count_shape[]{elements / tile, 1};
    int64_t unit_stride[]{1};
    int64_t pattern_strides[]{128, 1};
    int64_t count_strides[]{1, 1};
    if (verify == 0) {
        NineToothedTensor values{probe, fill_shape, unit_stride};
        NineToothedTensor pattern{const_cast<void *>(patterns), input_shape, unit_stride};
        return launch_h3_ring_fill(stream, values, pattern)
            ? INFINI_STATUS_INTERNAL_ERROR : INFINI_STATUS_SUCCESS;
    }
    NineToothedTensor values{probe, probe_shape, probe_strides};
    NineToothedTensor table{const_cast<void *>(patterns), pattern_shape, pattern_strides};
    NineToothedTensor counts{mismatches, count_shape, count_strides};
    return launch_h3_ring_check(stream, values, table, counts)
        ? INFINI_STATUS_INTERNAL_ERROR : INFINI_STATUS_SUCCESS;
#else
    return INFINI_STATUS_NOT_IMPLEMENTED;
#endif
}

__INFINI_C infiniStatus_t infiniopH3OrderedGate(
    void *stream, const void *const inputs[8], const void *residual,
    const void *gate, const void *indices, int32_t shard_offset, uint64_t local_count,
    uint64_t table_rows, int64_t table_row_stride, void *output) {
#ifdef ENABLE_H3_NINETOOTHED
    constexpr uint64_t width = 5376;
    constexpr uint64_t rows = 27570;
    if (!inputs || !residual || !gate || !indices || !output || table_rows == 0
        || table_row_stride < static_cast<int64_t>(width) || shard_offset < 0
        || shard_offset % width != 0 || local_count % width != 0
        || static_cast<uint64_t>(shard_offset) > rows * width
        || local_count > rows * width - static_cast<uint64_t>(shard_offset)) {
        return INFINI_STATUS_BAD_PARAM;
    }
    uint64_t global_shape[] = {rows * width};
    uint64_t local_shape[] = {local_count};
    uint64_t row_shape[] = {rows};
    uint64_t gate_shape[] = {table_rows, width};
    int64_t unit_stride[] = {1};
    int64_t gate_strides[] = {table_row_stride, 1};
    NineToothedTensor partials[8];
    for (int i = 0; i < 8; ++i) {
        if (!inputs[i]) return INFINI_STATUS_NULL_POINTER;
        partials[i] = {const_cast<void *>(inputs[i]), global_shape, unit_stride};
    }
    NineToothedTensor residual_tensor{const_cast<void *>(residual), local_shape, unit_stride};
    NineToothedTensor gate_tensor{const_cast<void *>(gate), gate_shape, gate_strides};
    NineToothedTensor index_tensor{const_cast<void *>(indices), row_shape, unit_stride};
    NineToothedTensor offset_tensor{&shard_offset, nullptr, nullptr};
    NineToothedTensor output_tensor{output, local_shape, unit_stride};
    return launch_h3_ordered_gate(stream, partials[0], partials[1], partials[2], partials[3],
        partials[4], partials[5], partials[6], partials[7], residual_tensor, gate_tensor,
        index_tensor, offset_tensor, output_tensor)
        ? INFINI_STATUS_INTERNAL_ERROR : INFINI_STATUS_SUCCESS;
#else
    return INFINI_STATUS_NOT_IMPLEMENTED;
#endif
}
