/*!
 * \file confusion_transpose_d_tiling_data.h
 * \brief Compact 192B (6x32B) tiling struct with ALL hot fields in Cache Line 0 (bytes 0..31),
 *        plus optional tiny-gather offset payload starting at byte 32 (right after Cache Line 0).
 */

#ifndef _CONFUSIONTRANSPOSED_TILING_DATA_H_
#define _CONFUSIONTRANSPOSED_TILING_DATA_H_

#include <cstdint>

constexpr int64_t CONFUSION_TRANSPOSE_MAX_DIMS = 8;
constexpr uint32_t CTD_TINY_OFFSETS_OFFSET = 32U;   // Immediately after Cache Line 0!
constexpr uint32_t CTD_TINY_MAX_ELEMS = 2048U;      // opParaSize=8392B (<=16KiB CANN 8.x ABI-safe!)

struct ConfusionTransposeDTilingData {
    // === Cache Line 0 (bytes 0..31): single-line scalar L1 DCache load for hot leaves ===
    // meta0 bitfields:
    //   [0:3]   rank (1..8)
    //   [4:5]   elemShift (0=1B, 1=2B, 2=4B, 3=8B)
    //   [6:9]   inputInnerAxis (0..7)
    //   [10:13] subMode (template-local fast sub-path selector)
    //   [14]    flags (bit 0: doubleBuf / wholeTensor)
    //   [15]    flags (bit 1: outerSimple / fast3D)
    //   [16:31] blockDim (1..65535)
    uint32_t meta0 = 0;
    uint32_t totalBytes32 = 0; // totalBytes when <= UINT32_MAX, else 0
    uint32_t p0 = 0;           // hot param 0
    uint32_t p1 = 0;           // hot param 1
    uint32_t p2 = 0;           // hot param 2
    uint32_t p3 = 0;           // hot param 3
    uint32_t p4 = 0;           // hot param 4
    uint32_t p5 = 0;           // hot param 5

    // === Cache Line 1 (bytes 32..63): 64-bit scalars ===
    uint64_t totalNum = 0;
    uint64_t taskNum = 0;
    uint64_t aux0 = 0;
    uint64_t aux1 = 0;

    // === Cache Lines 2..5 (bytes 64..191): full 8D descriptor ===
    int64_t outDims[CONFUSION_TRANSPOSE_MAX_DIMS] = {};
    int64_t inputStrides[CONFUSION_TRANSPOSE_MAX_DIMS] = {};
};

// Registers max rawTiling capacity for CANN runtime; host sets exact SetDataSize() per call
// (32 + count*4 bytes for TinyGather, 192 bytes for all other templates), and device never
// runs GET_TILING_DATA_WITH_STRUCT bulk copy!
struct ConfusionTransposeDTilingStorage {
    ConfusionTransposeDTilingData header;
    uint32_t extraOffsets[CTD_TINY_MAX_ELEMS];
};

#endif
