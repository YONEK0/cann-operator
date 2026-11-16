#ifndef LAYERNORMV3_TILING_DATA_H
#define LAYERNORMV3_TILING_DATA_H

#include <cstdint>
#include <cstddef>

namespace LnV3 {
constexpr uint32_t kMaxRank = 32;
constexpr uint32_t kBlockBytes = 32;
constexpr uint32_t kFloatBlockElems = kBlockBytes / sizeof(float);
constexpr uint32_t kTileAlignment = 32;
constexpr uint32_t kStatsBatchRows = 32;
constexpr uint32_t kFloatRepeat = 64;
constexpr uint32_t kShortBatchRows = 32;
constexpr uint32_t kShortVectorBytes = (4 + kFloatBlockElems) * kShortBatchRows * sizeof(float);

inline int64_t NormalizeAxis(int64_t axis, int64_t rank)
{
    const int64_t effectiveRank = rank == 0 ? 1 : rank;
    if (axis < -effectiveRank || axis >= effectiveRank) {
        return -1;
    }
    return axis < 0 ? axis + effectiveRank : axis;
}
}  // namespace LnV3

struct LayerNormV3AffineAxis {
    uint64_t inputStride;
    uint64_t extent;
    uint64_t paramStride;
};

struct LayerNormV3TilingData {
    uint64_t rows;
    uint64_t columns;
    uint64_t rowsPerCore;
    uint64_t affineElems;
    uint64_t affineSpan;      // Consecutive elements in the affine tensor.
    uint64_t constantSpan;    // Consecutive elements sharing a scalar affine value.
    uint64_t nzWidth;         // Zero for layouts with contiguous rows.
    uint64_t nzHeight;
    uint32_t nzInnerWidth;
    uint32_t tileElems;
    uint32_t affineAxisCount;
    uint32_t cacheAffine;
    float epsilon;
    float columnsFloat;
    float inverseColumns;
    uint32_t shortBatchRows;
    uint32_t shortTranspose;
    LayerNormV3AffineAxis affineAxes[LnV3::kMaxRank];
};
struct LayerNormV3TilingHeader {
    uint64_t rows;
    uint64_t columns;
    uint64_t rowsPerCore;
    uint64_t affineElems;
    uint64_t affineSpan;      // Consecutive elements in the affine tensor.
    uint64_t constantSpan;    // Consecutive elements sharing a scalar affine value.
    uint64_t nzWidth;         // Zero for layouts with contiguous rows.
    uint64_t nzHeight;
    uint32_t nzInnerWidth;
    uint32_t tileElems;
    uint32_t affineAxisCount;
    uint32_t cacheAffine;
    float epsilon;
    float columnsFloat;
    float inverseColumns;
    uint32_t shortBatchRows;
    uint32_t shortTranspose;
};

static_assert(sizeof(LayerNormV3TilingHeader) == offsetof(LayerNormV3TilingData, affineAxes),
    "The fixed-path tiling header must match the complete object prefix");
static_assert(offsetof(LayerNormV3TilingHeader, shortBatchRows) ==
    offsetof(LayerNormV3TilingData, shortBatchRows), "Tiling header field offsets must match");

#endif
