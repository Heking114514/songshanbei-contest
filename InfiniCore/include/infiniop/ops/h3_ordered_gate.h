#ifndef __INFINIOP_H3_ORDERED_GATE_H__
#define __INFINIOP_H3_ORDERED_GATE_H__

#include "infinicore.h"
#include <stdint.h>

__INFINI_C __export infiniStatus_t infiniopH3PrepareOrderedGate(int rank);

#define INFINIOP_H3_RING_PROBE_TILE 512

// The patterns are raw BF16 bits. Verify mode writes one mismatch count per tile.
__INFINI_C __export infiniStatus_t infiniopH3RingProbe(
    void *stream, void *probe, const void *patterns, int32_t *mismatches, int verify);
// Specialized TP8 ABI. Each input is a contiguous BF16 [27570,5376]
// partial in ring order. Residual and output are contiguous local BF16 rows.
// The gate table has contiguous columns and table_row_stride elements between
// rows. Indices is a contiguous int64[27570] with values in [0,table_rows).
// shard_offset and local_count are measured in elements and are row-aligned.
__INFINI_C __export infiniStatus_t infiniopH3OrderedGate(
    void *stream, const void *const inputs[8], const void *residual,
    const void *gate, const void *indices, int32_t shard_offset, uint64_t local_count,
    uint64_t table_rows, int64_t table_row_stride, void *output);

#endif
