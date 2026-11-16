#ifndef PADV3GRAD_TILING_DATA_H
#define PADV3GRAD_TILING_DATA_H
#include <cstdint>
struct PadV3GradTilingData {
    int64_t inputNum;
    int64_t totalNum;
    int64_t inputShape[8];
    int64_t outputShape[8];
    int64_t inputStride[8];
    int64_t blockFactor;
    uint32_t rank;
    uint32_t mode; // 0 reflect, 1 edge, 2 symmetric, 3 circular, 4 constant
    uint32_t contiguous;
    uint32_t algorithm;
};
#endif
