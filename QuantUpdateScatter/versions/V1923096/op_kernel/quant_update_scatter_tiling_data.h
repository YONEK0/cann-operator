/*!
 * \file quant_update_scatter_tiling_data.h
 * \brief Compact tiling data struct with Cache Line 0 dedicated to ultra-lean MICRO leaf.
 *
 * Cache Line 0 (bytes 0..31) holds ALL parameters needed by QUS_TPL_MICRO_AL32_ZP,
 * including precomputed totalVarBlks32 and totalUpdRows32 (zero runtime multiplies).
 * Bytes 32..79 hold FUSED_UB and GENERAL multi-core partitioning parameters.
 */
#ifndef _QUANTUPDATESCATTER_TILING_DATA_H_
#define _QUANTUPDATESCATTER_TILING_DATA_H_

#include <cstdint>

constexpr uint32_t QUS_FLAG_HAS_ZP      = 1U << 0;
constexpr uint32_t QUS_FLAG_RECIP_SCALE = 1U << 1;
constexpr uint32_t QUS_FLAG_COLS_AL32   = 1U << 2;
constexpr uint32_t QUS_FLAG_EXACT_FULL  = 1U << 3;

struct QuantUpdateScatterTilingData {
    // ---- Cache Line 0 (32 bytes): MICRO hot leaf parameters ----
    uint32_t meta0 = 0U;          // flags[0:3], blockDim in bits[8:15]
    uint32_t cols32 = 0U;         // last dim (quant_axis = -1)
    uint32_t rowsPerGroup32 = 0U; // var dim at axis = -2
    uint32_t kRows32 = 0U;        // updates dim at axis = -2
    uint32_t innerProd32 = 1U;    // prod(dim[1 .. axis-1])
    uint32_t validP32 = 0U;       // min(idxLen, updDim0, varDim0)
    uint32_t totalVarBlks32 = 0U; // totalVarBytes >> 5 (exact 32B blocks for MICRO)
    uint32_t totalUpdRows32 = 0U; // validP * innerProd * kRows (precomputed for MICRO)

    // ---- Cache Line 1+ (48 bytes): FUSED_UB & GENERAL parameters ----
    uint32_t groupsTotal32 = 0U;  // varDim0 * innerProd (or 1 for 2D)
    uint32_t colTileElems = 32U;  // column tile size (<= 1024, 32-elem aligned, GENERAL)
    uint32_t groupsBase32 = 0U;   // groupsTotal / blockDim (FUSED_UB)
    uint32_t groupsRem32 = 0U;    // groupsTotal % blockDim (FUSED_UB)
    int64_t rowsTotal = 0;        // groupsTotal * rowsPerGroup (GENERAL)
    int64_t rowsBase = 0;         // rowsTotal / blockDim (GENERAL)
    int64_t rowsRem = 0;          // rowsTotal % blockDim (GENERAL)
    int64_t copySlotBytes = 65536;// ping-pong DMA copy slot bytes (GENERAL)
};

#endif // _QUANTUPDATESCATTER_TILING_DATA_H_
