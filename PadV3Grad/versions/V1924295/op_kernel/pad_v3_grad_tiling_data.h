#ifndef __PADV3GRAD_TILING_DATA_H__
#define __PADV3GRAD_TILING_DATA_H__

#include <cstdint>

constexpr int32_t PADV3GRAD_MAX_RANK = 8;

// 128-byte (4x32B aligned) tiling struct:
// Bytes 0..63 (SINGLE 64B cache line 0!): ALL 16 uint32_t hot fields for _0/_1/_2 leaf engines!
// Bytes 64..127 (cache line 1): xDims[0..7] ONLY read by RunSmallCold / RunBig!
struct PadV3GradTilingData {
    // meta0 bits:
    //   [0:3]   rank
    //   [4:7]   mode (0=const, 1=edge, 2=reflect, 3=symmetric, 4=circular)
    //   [8]     padsInt64
    //   [9]     padsContig
    //   [10]    hasYDims
    //   [11]    outerSame (xDims[d]==yDims[d] for all d < rank-2)
    //   [12:19] padsElems
    uint32_t meta0;
    uint32_t blockDim;
    uint32_t xTotal32;
    uint32_t batch32;
    uint32_t inH32;
    uint32_t inW32;
    uint32_t outH32;
    uint32_t outW32;

    uint32_t outTot32;   // B * outH * outW
    uint32_t rowMask0;   // precomputed vreducev2 word 0 (packW <= 64)
    uint32_t rowMask1;   // precomputed vreducev2 word 1 (packW <= 64)
    uint32_t vrElem32;   // precomputed vreducev2 elemPerRep
    uint32_t vrReps32;   // precomputed vreducev2 reps
    uint32_t hotAux0;    // _0: strideW | (totInR << 16);  _1/_2: RAl16 | (outWAl16 << 16)
    uint32_t hotAux1;    // _0: totAl   | (alReps << 16);  _1/_2: inWAl | (RR       << 16)
    uint32_t hotAux2;    // _0: planeAl | (pBlks  << 16);  _1/_2: RAl8  | (packW    << 16)

    int64_t xDims[PADV3GRAD_MAX_RANK];
};

#endif // __PADV3GRAD_TILING_DATA_H__
