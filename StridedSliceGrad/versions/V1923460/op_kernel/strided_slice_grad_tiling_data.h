#ifndef _STRIDEDSLICEGRAD_TILING_DATA_H_
#define _STRIDEDSLICEGRAD_TILING_DATA_H_

#include <cstdint>

constexpr int32_t STRIDEDSLICEGRAD_MAX_DIM_NUM = 16;
constexpr int32_t STRIDEDSLICEGRAD_MAX_SPEC_LEN = 16;

// Cache-Line-0 optimized tiling struct:
//   - Bytes 0..31 (SINGLE 32B L1D block!) hold 100% of fields needed by TPL_EMPTY and TPL_MICRO_FAST (1D..4D <= 16 KiB)!
//   - Bytes 32..95 hold full 32-bit 1D..4D dims + 5 masks for TPL_MICRO_COLD and TPL_GEN.
//   - Bytes 96..223 hold cold 5D..16D dims & 64-bit totals.
// Total size = 224 B (7 x 32B aligned), accessed directly via __gm__ pointer + dc_preload (ZERO stack copy!).
struct StridedSliceGradTilingData {
    // === Bytes 0..31 (SINGLE 32-byte L1D block!) ===
    // meta0 bitfields:
    //   [0:4]   rank (0..16)
    //   [5:9]   dyRank (0..16)
    //   [10:14] specLen (0..16)
    //   [15:16] elemShift (0=1B, 1=2B, 2=4B, 3=8B)
    //   [17]    bIs64 (begin int64)
    //   [18]    eIs64 (end int64)
    //   [19]    sIs64 (strides int64)
    //   [20]    hasAnyMask (any of masks[0..4] != 0)
    //   [21:26] blockDim (1..63)
    //   [27]    hasElNew (ellipsis_mask or new_axis_mask != 0)
    //   [28]    hasShrink (shrink_axis_mask != 0)
    //   [29]    allIdx32 (bIs64 == 0 && eIs64 == 0 && sIs64 == 0)
    //   [30]    allIdx64 (bIs64 == 1 && eIs64 == 1 && sIs64 == 1)
    uint32_t meta0;
    uint32_t totalNum32;
    uint32_t dyTotal32;
    uint32_t mMask4;     // [0:7]=bMask, [8:15]=eMask, [16:23]=sMask (for specLen <= 4)
    uint16_t mOutD[4];   // offset 16 (8B-aligned!) packed 1D..4D output dims
    uint16_t mDyD[4];    // offset 24 (8B-aligned!) packed 1D..4D dy dims
    uint32_t preLoadPack;// offset 32: [0:15]=estCountB, [16:31]=estTotActRows (0 if disabled)

    // === Bytes 36..95 (TPL_MICRO_COLD & TPL_GEN) ===
    uint32_t outD0;
    uint32_t outD1;
    uint32_t outD2;
    uint32_t outD3;
    uint32_t dyD0;
    uint32_t dyD1;
    uint32_t dyD2;
    uint32_t dyD3;
    int32_t  masks[5]; // begin, end, ellipsis, new_axis, shrink
    uint32_t pad0[2];

    // === Bytes 96..223 (cold / 5D..16D / >4G elements) ===
    int64_t  totalNum64;
    int64_t  dyTotal64;
    int32_t  outShapeHi[12]; // outShape[4..15]
    int32_t  dyShapeHi[12];  // dyShape[4..15]
    uint32_t pad1[4];
};

#endif // _STRIDEDSLICEGRAD_TILING_DATA_H_
