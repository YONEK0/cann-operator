#ifndef _LAYERNORMV3_TILING_DATA_H_
#define _LAYERNORMV3_TILING_DATA_H_
#include <cstdint>
constexpr int64_t LAYERNORMV3_PARAM_MODE_BLOCK = 0;
constexpr int64_t LAYERNORMV3_PARAM_MODE_PERIODIC = 1;
constexpr int64_t LAYERNORMV3_PARAM_MODE_SCALAR = 2;
constexpr int64_t LAYERNORMV3_PARAM_MODE_SINGLE = 3;
constexpr int64_t LAYERNORMV3_PARAM_MODE_MAPPED = 4;
constexpr int32_t LAYERNORMV3_MAX_RANK = 8;
constexpr int32_t LNV3_FLAG_FP32_AFFINE = 1;
constexpr int32_t LNV3_FLAG_SINGLE = 2;
constexpr int32_t LNV3_FLAG_HAS_PLANE = 4;
constexpr int32_t LNV3_FLAG_PERIODIC = 8;
struct LayerNormV3TilingData {
    int32_t fastMode = 0;
    float epsilon = 1e-5f;
    int32_t rows32 = 0;
    int32_t rowLen32 = 0;
    float invN = 1.0f;
    uint32_t planeAndFlags = 1U;
    int64_t totalNum = 0;
    int64_t blockFactor = 1;
    int64_t ubFactor = 0;
    int64_t rows = 0;
    int64_t rowLength = 0;
    int64_t paramLength = 1;
    int64_t paramPlane = 1;
    int64_t paramCap = 0;
    int64_t paramNum = 1;
    int32_t paramMode = 0;
    int32_t rowCached = 0;
    int32_t mappedRank = 0;
    int32_t fp32Affine = 0;
    int64_t extent[LAYERNORMV3_MAX_RANK] = {};
    int64_t paramStride[LAYERNORMV3_MAX_RANK] = {};
};
static_assert(sizeof(LayerNormV3TilingData) == 240, "LayerNormV3TilingData must stay 240 bytes");
#endif
