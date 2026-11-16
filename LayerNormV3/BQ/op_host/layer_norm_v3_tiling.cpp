/*!
 * \file layer_norm_v3_tiling.cpp
 * \brief LayerNormV3 tiling for Ascend 910B.
 */
#include <algorithm>
#include <limits>
#include "register/op_def_registry.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/layer_norm_v3_tiling_data.h"
#include "../op_kernel/layer_norm_v3_tiling_key.h"

namespace optiling {
namespace {
using namespace LnV3;

constexpr uint64_t kUbReserve = 4096;
constexpr uint64_t kMaxTile = 16384;
constexpr uint64_t kMaxElements = static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) / sizeof(float);

uint64_t CeilDiv(uint64_t value, uint64_t divisor)
{
    return value / divisor + (value % divisor != 0);
}

uint64_t GreatestCommonDivisor(uint64_t lhs, uint64_t rhs)
{
    // The platform code-generation stage compiles Host sources as C++11.
    while (rhs != 0) {
        const uint64_t remainder = lhs % rhs;
        lhs = rhs;
        rhs = remainder;
    }
    return lhs;
}

bool MultiplyExtent(uint64_t& product, int64_t extent)
{
    if (extent < 0 || (extent != 0 && product > kMaxElements / static_cast<uint64_t>(extent))) {
        return false;
    }
    product *= static_cast<uint64_t>(extent);
    return true;
}

bool SameShape(const gert::Shape& lhs, const gert::Shape& rhs)
{
    if (lhs.GetDimNum() != rhs.GetDimNum()) {
        return false;
    }
    for (size_t axis = 0; axis < lhs.GetDimNum(); ++axis) {
        if (lhs.GetDim(axis) != rhs.GetDim(axis)) {
            return false;
        }
    }
    return true;
}

bool PlanAffine(const gert::Shape& x, const gert::Shape& affine, int64_t paramsAxis,
    LayerNormV3TilingData& data)
{
    const auto rank = static_cast<int64_t>(x.GetDimNum());
    const int64_t leadingDims = rank - static_cast<int64_t>(affine.GetDimNum());
    if (leadingDims < 0) {
        return false;
    }
    uint64_t inputStride = 1;
    uint64_t paramStride = 1;
    data.affineSpan = 1;
    data.constantSpan = 1;
    bool foundBroadcast = false;
    bool foundVarying = false;
    for (int64_t axis = rank - 1; axis >= 0; --axis) {
        const int64_t xDim = x.GetDim(axis);
        const int64_t pDim = axis < leadingDims ? 1 : affine.GetDim(axis - leadingDims);
        if ((pDim != 1 && pDim != xDim) || (axis < paramsAxis && pDim != 1)) {
            return false;
        }
        if (pDim == 1 && xDim > 1) {
            foundBroadcast = true;
            if (!foundVarying) {
                data.constantSpan *= static_cast<uint64_t>(xDim);
            }
        } else if (pDim > 1) {
            if (foundBroadcast && data.rows != 0 && data.columns != 0) {
                data.affineAxes[data.affineAxisCount++] = {
                    inputStride, static_cast<uint64_t>(xDim), paramStride};
            }
            foundVarying = true;
        }
        if (!MultiplyExtent(inputStride, xDim) || !MultiplyExtent(paramStride, pDim)) {
            return false;
        }
        if (!foundBroadcast) {
            data.affineSpan = inputStride;
        }
    }
    data.affineElems = paramStride;
    return true;
}

bool PlanNz(const gert::Shape& logical, const gert::Shape& physical, const gert::Shape& affine,
    int64_t paramsAxis, uint64_t elemBytes, LayerNormV3TilingData& data)
{
    const size_t rank = logical.GetDimNum();
    if (rank < 2 || physical.GetDimNum() != rank + 2 || affine.GetDimNum() != 1 ||
        paramsAxis != static_cast<int64_t>(rank) - 1) {
        return false;
    }
    const int64_t width = logical.GetDim(rank - 1);
    const int64_t height = logical.GetDim(rank - 2);
    const int64_t inner = physical.GetDim(rank + 1);
    const int64_t innerRows = physical.GetDim(rank);
    if (width <= 0 || height <= 0 || width % 16 != 0 || height % 16 != 0 ||
        inner <= 0 || inner > kTileAlignment || kTileAlignment % inner != 0 ||
        inner * elemBytes % kBlockBytes != 0 || innerRows <= 0 ||
        width % inner != 0 || height % innerRows != 0 ||
        physical.GetDim(rank - 2) != width / inner || physical.GetDim(rank - 1) != height / innerRows ||
        affine.GetDim(0) != width) {
        return false;
    }
    for (size_t axis = 0; axis + 2 < rank; ++axis) {
        if (logical.GetDim(axis) != physical.GetDim(axis)) {
            return false;
        }
    }
    data.nzWidth = static_cast<uint64_t>(width);
    data.nzHeight = static_cast<uint64_t>(height);
    data.nzInnerWidth = static_cast<uint32_t>(inner);
    return true;
}

bool GetSchedule(ge::DataType xType, ge::DataType affineType, uint32_t& mode)
{
    if (xType == ge::DT_FLOAT && affineType == ge::DT_FLOAT) {
        mode = LAYERNORMV3_FP32;
    } else if (xType == ge::DT_FLOAT16 && (affineType == ge::DT_FLOAT16 || affineType == ge::DT_FLOAT)) {
        mode = affineType == ge::DT_FLOAT ? LAYERNORMV3_FP16_FP32 : LAYERNORMV3_FP16;
    } else if (xType == ge::DT_BF16 && (affineType == ge::DT_BF16 || affineType == ge::DT_FLOAT)) {
        mode = affineType == ge::DT_FLOAT ? LAYERNORMV3_BF16_FP32 : LAYERNORMV3_BF16;
    } else {
        return false;
    }
    return true;
}
}  // namespace

static ge::graphStatus LayerNormV3TilingFunc(gert::TilingContext* context)
{
    const auto* xShape = context->GetInputShape(0);
    const auto* gammaShape = context->GetInputShape(1);
    const auto* betaShape = context->GetInputShape(2);
    const auto* xDesc = context->GetInputDesc(0);
    const auto* gammaDesc = context->GetInputDesc(1);
    const auto* betaDesc = context->GetInputDesc(2);
    const auto* attrs = context->GetAttrs();
    auto* platformInfo = context->GetPlatformInfo();
    if (xShape == nullptr || gammaShape == nullptr || betaShape == nullptr || xDesc == nullptr ||
        gammaDesc == nullptr || betaDesc == nullptr || attrs == nullptr || platformInfo == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const auto xType = xDesc->GetDataType();
    const auto affineType = gammaDesc->GetDataType();
    uint32_t mode;
    if (betaDesc->GetDataType() != affineType || !GetSchedule(xType, affineType, mode)) {
        return ge::GRAPH_FAILED;
    }
    const uint64_t xBytes = xType == ge::DT_FLOAT ? 4 : 2;
    const uint64_t affineBytes = affineType == ge::DT_FLOAT ? 4 : 2;

    const auto format = xDesc->GetStorageFormat();
    const bool nz = format == ge::FORMAT_FRACTAL_NZ;
    if (!nz && format != ge::FORMAT_ND && format != ge::FORMAT_NCHW &&
        format != ge::FORMAT_NHWC && format != ge::FORMAT_NC1HWC0) {
        return ge::GRAPH_FAILED;
    }
    const auto affineFormat = nz ? ge::FORMAT_ND : format;
    if (gammaDesc->GetStorageFormat() != affineFormat || betaDesc->GetStorageFormat() != affineFormat ||
        (nz && xType != affineType)) {
        return ge::GRAPH_FAILED;
    }

    const auto* beginNormAxis = attrs->GetAttrPointer<int64_t>(0);
    const auto* beginParamsAxis = attrs->GetAttrPointer<int64_t>(1);
    if (beginNormAxis == nullptr || beginParamsAxis == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto& storage = xShape->GetStorageShape();
    gert::Shape x = nz ? xShape->GetOriginShape() : storage;
    if (x.GetDimNum() == 0) {
        x.AppendDim(1);
    }
    const auto rank = static_cast<int64_t>(x.GetDimNum());
    const int64_t normAxis = NormalizeAxis(*beginNormAxis, rank);
    const int64_t paramsAxis = NormalizeAxis(*beginParamsAxis, rank);
    if (rank > kMaxRank || normAxis < 0 || paramsAxis < 0 ||
        (format == ge::FORMAT_NC1HWC0 && paramsAxis != 0)) {
        return ge::GRAPH_FAILED;
    }

    auto* data = context->GetTilingData<LayerNormV3TilingData>();
    auto* workspace = context->GetWorkspaceSizes(1);
    if (data == nullptr || workspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    *data = {};
    data->rows = 1;
    data->columns = 1;
    for (int64_t axis = 0; axis < rank; ++axis) {
        auto& product = axis < normAxis ? data->rows : data->columns;
        if (!MultiplyExtent(product, x.GetDim(axis))) {
            return ge::GRAPH_FAILED;
        }
    }
    if (data->columns != 0 && data->rows > kMaxElements / data->columns) {
        return ge::GRAPH_FAILED;
    }
    const auto& affine = gammaShape->GetStorageShape();
    if (!SameShape(affine, betaShape->GetStorageShape())) {
        return ge::GRAPH_FAILED;
    }
    if (!PlanAffine(x, affine, paramsAxis, *data)) {
        // The supplied NumPy reference appends singleton axes to a short
        // affine shape and does not use begin_params_axis for broadcasting.
        // Retain the established layout when valid, and extend rejected ND
        // inputs to that reference contract without changing kernel indexing.
        if (nz) {
            return ge::GRAPH_FAILED;
        }
        gert::Shape referenceAffine = affine;
        while (static_cast<int64_t>(referenceAffine.GetDimNum()) < rank - normAxis) {
            referenceAffine.AppendDim(1);
        }
        data->affineAxisCount = 0;
        if (!PlanAffine(x, referenceAffine, 0, *data)) {
            return ge::GRAPH_FAILED;
        }
    }
    if (nz && !PlanNz(x, storage, affine, paramsAxis, xBytes, *data)) {
        return ge::GRAPH_FAILED;
    }

    auto platform = platform_ascendc::PlatformAscendC(platformInfo);
    const uint64_t coreCount = platform.GetCoreNumAiv();
    uint64_t ubBytes = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubBytes);
    if (coreCount == 0 || ubBytes <= kUbReserve) {
        return ge::GRAPH_FAILED;
    }

    // Input queue, output queue, FP32 input and FP32 arithmetic scratch.
    const uint64_t bytesPerElement = std::max(xBytes, affineBytes) + xBytes + 2 * sizeof(float);
    const uint64_t available = ubBytes - kUbReserve;
    const uint64_t tileCapacity = std::min(kMaxTile, available / bytesPerElement) / kTileAlignment *
        kTileAlignment;
    if (tileCapacity == 0) {
        return ge::GRAPH_FAILED;
    }
    const uint64_t tileSize = CeilDiv(std::max<uint64_t>(1, std::min(tileCapacity, data->columns)),
        kTileAlignment) * kTileAlignment;
    data->tileElems = static_cast<uint32_t>(tileSize);
    const uint64_t span = data->affineSpan;
    if (data->columns <= tileSize && span > 1 && span <= data->columns && span == data->affineElems &&
        (data->rows > 1 || span < data->columns)) {
        const uint64_t cacheBytes = 2 * CeilDiv(span, kFloatBlockElems) * kBlockBytes;
        data->cacheAffine = tileSize * bytesPerElement + cacheBytes <= available;
    }

    // Keep both statistics and dense y write boundaries on separate 32-byte blocks.
    const uint64_t yBlockElems = kBlockBytes / xBytes;
    const uint64_t yRowGroup = nz ? 1 : yBlockElems / GreatestCommonDivisor(yBlockElems, data->columns);
    const uint64_t wide48Bytes = 64 * 48 * 3 * sizeof(float) +
        2 * 48 * sizeof(float) + 2 * kShortVectorBytes + (96 + 128) * sizeof(float);
    const bool wide48 = mode == LAYERNORMV3_FP32 && format == ge::FORMAT_ND &&
        data->columns == 48 && span == 48 && data->affineElems == 48 &&
        data->rows >= coreCount * 32 && available >= wide48Bytes;
    const uint64_t rowGroup = wide48 ? 64 : std::max(yRowGroup, kBlockBytes / xBytes);
    const uint64_t groups = CeilDiv(data->rows, rowGroup);
    data->rowsPerCore = std::max<uint64_t>(1, CeilDiv(groups, coreCount)) * rowGroup;
    const uint64_t blockDim = std::max<uint64_t>(1, CeilDiv(data->rows, data->rowsPerCore));

    // FP32/FP16 reductions use at most two repeats. BF16 keeps column order
    // while vectorizing across rows; cap its repeat stride and UB allocation.
    uint64_t batchRows = std::min<uint64_t>({data->rows, data->rowsPerCore, wide48 ? 64u : kShortBatchRows});
    const uint64_t batchColumns = xType == ge::DT_BF16 ? 1024 : 2 * kFloatRepeat;
    if ((xType != ge::DT_BF16 || batchRows >= 2) &&
        format == ge::FORMAT_ND && data->rows >= 2 && data->columns >= 2 &&
        data->columns <= std::min<uint64_t>(batchColumns, tileSize) && span == data->columns &&
        data->affineElems == span) {
        const uint64_t rowStride = CeilDiv(data->columns, yBlockElems) * yBlockElems;
        const uint64_t affineStride = CeilDiv(span, kFloatBlockElems) * kFloatBlockElems;
        const uint64_t auxiliaryBytes = 2 * affineStride * sizeof(float) + (wide48 ? 2 : 1) * kShortVectorBytes;
        if (xType == ge::DT_BF16) {
            const uint64_t fittingRows = available > auxiliaryBytes ?
                (available - auxiliaryBytes) / (rowStride * 3 * sizeof(float)) : 0;
            batchRows = std::min(batchRows, fittingRows);
            if (batchRows < 2) {
                batchRows = 0;
            }
        }
        // Conservative for BF16: input, output and two FP32 arrays.
        const uint64_t batchBytes = batchRows * rowStride * 3 * sizeof(float) +
            auxiliaryBytes;
        const uint64_t fused48Bytes = xType == ge::DT_FLOAT && data->columns == 48 ?
            (2 * 48 + 2 * (wide48 ? 64u : kShortBatchRows)) * sizeof(float) : 0;
        if (batchRows != 0 && batchBytes + fused48Bytes <= available) {
            data->shortBatchRows = static_cast<uint32_t>(batchRows);
            if (xType == ge::DT_BF16 && data->columns <= 2 * kFloatRepeat) {
                const uint64_t packedRows = CeilDiv(batchRows, kFloatBlockElems) * kFloatBlockElems;
                const uint64_t packedBytes = 2 * packedRows * data->columns * sizeof(float);
                if (batchBytes + packedBytes <= available) {
                    data->shortTranspose = 1;
                }
            }
        }
    }

    if (wide48 && data->shortBatchRows == 64) {
        mode = LAYERNORMV3_FP32_SHORT48_64;
    } else if (mode == LAYERNORMV3_FP32 && data->columns == 48 && data->shortBatchRows == 32) {
        mode = LAYERNORMV3_FP32_SHORT48;
    } else if (data->shortBatchRows != 0) {
        // Original dtype modes 0..4 map to dedicated batch keys 7..11.
        mode += LAYERNORMV3_SHORT_FP16;
    }

    // Keep unsigned-to-float conversion in Host, outside the AI Core compiler.
    data->columnsFloat = static_cast<float>(data->columns);
    data->inverseColumns = data->columns == 0 ? 0.0f : 1.0f / data->columnsFloat;
    const auto* epsilon = attrs->GetAttrPointer<float>(2);
    data->epsilon = epsilon != nullptr ? *epsilon : 1e-5f;
    workspace[0] = 0;
    context->SetBlockDim(static_cast<uint32_t>(blockDim));
    context->SetTilingKey(GET_TPL_TILING_KEY(mode));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForLayerNormV3([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct LayerNormV3CompileInfo {};
IMPL_OP_OPTILING(LayerNormV3).Tiling(LayerNormV3TilingFunc)
    .TilingParse<LayerNormV3CompileInfo>(TilingParseForLayerNormV3);
}  // namespace optiling
