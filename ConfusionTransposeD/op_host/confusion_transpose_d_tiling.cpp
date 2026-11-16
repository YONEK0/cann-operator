/*!
 * \file confusion_transpose_d_tiling.cpp
 * \brief ConfusionTransposeD Tiling 实现
 *
 * 流程：契约解析 → 归约 → 模式选择 → 切分 → 填 TilingData。
 * 模式：COPY、N_LAST、CUT、PACKED、BLOCK_ROW；小张量使用独立调度。
 * 所有模式都只做一次读 + 一次写；reshape 不产生额外搬运。
 */
#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "graph/types.h"
#include <algorithm>
#include "../op_kernel/confusion_transpose_d_tiling_key.h"
#define CTD_HOST_ONLY
#include "../op_kernel/confusion_transpose_d_tiling_data.h"

namespace optiling {

using Ops::Base::CeilDiv;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t CTD_BLOCK_BYTES = 32;
constexpr int64_t CTD_UB_RATIO_NUM = 3;
constexpr int64_t CTD_UB_RATIO_DEN = 4;
constexpr int64_t CTD_CUT_MAX_TILE_ROWS = 64;

enum CtdMode : int64_t {
    CTD_MODE_COPY = 0,
    CTD_MODE_N_LAST = 1,
    CTD_MODE_CUT = 2,
    CTD_MODE_PACKED = 4,
    CTD_MODE_BLOCK_ROW = 5,
};

static int64_t ElemSizeOf(ge::DataType dt) {
    switch (dt) {
        case ge::DT_FLOAT16:
        case ge::DT_BF16:
        case ge::DT_INT16:
        case ge::DT_UINT16:
            return 2;
        case ge::DT_FLOAT:
        case ge::DT_INT32:
        case ge::DT_UINT32:
            return 4;
        case ge::DT_INT64:
        case ge::DT_UINT64:
            return 8;
        case ge::DT_INT8:
        case ge::DT_UINT8:
            return 1;
        default:
            return 0;
    }
}

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum <= 0, OP_LOGE(context, "coreNum <= 0"), return ge::GRAPH_FAILED);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "ubSize == 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus ReadProblem(gert::TilingContext* context, ctd::Problem& problem)
{
    const gert::StorageShape* xStorageShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xStorageShape);
    const gert::Shape& xShape = xStorageShape->GetStorageShape();
    int64_t xRank = static_cast<int64_t>(xShape.GetDimNum());
    OP_CHECK_IF(xRank > ctd::kMaxDim, OP_LOGE(context, "x rank exceeds 8"), return ge::GRAPH_FAILED);
    int64_t xDims[ctd::kMaxDim] = {0};
    for (int64_t i = 0; i < xRank; ++i) {
        xDims[i] = xShape.GetDim(i);
    }

    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const gert::TypedContinuousVector<int64_t>* permVec = attrs->GetListInt(0);
    const gert::TypedContinuousVector<int64_t>* shapeVec = attrs->GetListInt(1);
    const bool* tfPtr = attrs->GetAttrPointer<bool>(2);
    OP_CHECK_NULL_WITH_CONTEXT(context, permVec);
    OP_CHECK_NULL_WITH_CONTEXT(context, shapeVec);
    OP_CHECK_NULL_WITH_CONTEXT(context, tfPtr);

    int64_t permLen = static_cast<int64_t>(permVec->GetSize());
    int64_t shapeLen = static_cast<int64_t>(shapeVec->GetSize());
    OP_CHECK_IF(permLen > ctd::kMaxDim, OP_LOGE(context, "perm size exceeds 8"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(shapeLen > ctd::kMaxDim, OP_LOGE(context, "shape size exceeds 8"), return ge::GRAPH_FAILED);
    int64_t permArr[ctd::kMaxDim] = {0};
    int64_t shapeArr[ctd::kMaxDim] = {0};
    const int64_t* permData = permVec->GetData();
    const int64_t* shapeData = shapeVec->GetData();
    for (int64_t i = 0; i < permLen; ++i) {
        permArr[i] = permData[i];
    }
    for (int64_t i = 0; i < shapeLen; ++i) {
        shapeArr[i] = shapeData[i];
    }

    std::string err;
    if (!ctd::Resolve(xDims, xRank, permArr, permLen, shapeArr, shapeLen, *tfPtr, problem, err)) {
        OP_LOGE(context, "ConfusionTransposeD contract invalid: %s", err.c_str());
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

static void BuildOffsets(uint32_t* offsets, const int64_t* dims, const int64_t* byteStrides,
                         int64_t rank, uint32_t words)
{
    for (uint32_t word = 0; word < words; ++word) {
        offsets[word] = word * 4;
    }
    uint32_t filled = words;
    for (int64_t axis = rank - 1; axis >= 0; --axis) {
        for (uint32_t coordinate = 1; coordinate < static_cast<uint32_t>(dims[axis]); ++coordinate) {
            const uint32_t bias = static_cast<uint32_t>(coordinate * byteStrides[axis]);
            for (uint32_t item = 0; item < filled; ++item) {
                offsets[coordinate * filled + item] = offsets[item] + bias;
            }
        }
        filled *= static_cast<uint32_t>(dims[axis]);
    }
}

static ge::graphStatus TilingFuncImpl(gert::TilingContext* context)
{
    uint64_t ubSize = 0;
    int64_t coreNum = 0;
    OP_CHECK_IF(
        GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo error"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetWorkspaceSize error"),
        return ge::GRAPH_FAILED);

    ConfusionTransposeDTilingData* tiling = context->GetTilingData<ConfusionTransposeDTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    *tiling = {};

    ctd::Problem problem;
    OP_CHECK_IF(
        ReadProblem(context, problem) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "ReadProblem error"),
        return ge::GRAPH_FAILED);

    const gert::StorageShape* yStorageShape = context->GetOutputShape(0);
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    int64_t elemSize = ElemSizeOf(inputDesc->GetDataType());
    OP_CHECK_IF(elemSize <= 0, OP_LOGE(context, "unsupported dtype"), return ge::GRAPH_FAILED);

    tiling->totalElems = problem.total;
    OP_CHECK_IF(
        problem.total > std::numeric_limits<int64_t>::max() / elemSize,
        OP_LOGE(context, "tensor byte size overflows int64"),
        return ge::GRAPH_FAILED);
    if (yStorageShape != nullptr) {
        const gert::Shape& yShape = yStorageShape->GetStorageShape();
        int64_t yTotal = 1;
        for (size_t i = 0; i < yShape.GetDimNum(); ++i) {
            const int64_t dim = yShape.GetDim(i);
            OP_CHECK_IF(
                dim < 0 || (dim != 0 && yTotal > std::numeric_limits<int64_t>::max() / dim),
                OP_LOGE(context, "invalid output shape"),
                return ge::GRAPH_FAILED);
            yTotal *= dim;
        }
        OP_CHECK_IF(
            yTotal != problem.total,
            OP_LOGE(context, "output elems != input elems"),
            return ge::GRAPH_FAILED);
    }
    if (problem.total == 0) {
        tiling->mode = CTD_MODE_COPY;
        tiling->blockDim = 1;
        tiling->elemPerCore = 0;
        tiling->tailCores = 0;
        tiling->ubElem = 32 / elemSize;
        context->SetBlockDim(1);
        context->SetTilingKey(GET_TPL_TILING_KEY(CONFUSIONTRANSPOSED_TPL_SCH_MODE_0));
        return ge::GRAPH_SUCCESS;
    }

    int64_t rRank = 0;
    int64_t rIn[ctd::kMaxDim] = {0};
    int64_t rOut[ctd::kMaxDim] = {0};
    int64_t rPerm[ctd::kMaxDim] = {0};
    ctd::Reduce(problem, rRank, rIn, rOut, rPerm);
    tiling->rank = rRank;
    int64_t rStride[ctd::kMaxDim] = {0};
    int64_t rOutStride[ctd::kMaxDim] = {0};
    rStride[rRank - 1] = 1;
    rOutStride[rRank - 1] = 1;
    for (int64_t i = rRank - 2; i >= 0; --i) {
        rStride[i] = rStride[i + 1] * rIn[i + 1];
        rOutStride[i] = rOutStride[i + 1] * rOut[i + 1];
    }
    for (int64_t i = 0; i < rRank; ++i) {
        tiling->inShape[i] = rIn[i];
        tiling->outShape[i] = rOut[i];
        tiling->perm[i] = rPerm[i];
        tiling->inStride[i] = rStride[i];
    }

    int64_t alignElems = CTD_BLOCK_BYTES / elemSize;
    if (alignElems < 1) {
        alignElems = 1;
    }
    uint64_t ubBudget = ubSize * static_cast<uint64_t>(CTD_UB_RATIO_NUM) / static_cast<uint64_t>(CTD_UB_RATIO_DEN);

    // 模式选择
    bool identity = (rRank == 1);
    if (!identity) {
        identity = true;
        for (int64_t k = 0; k < rRank; ++k) {
            if (rPerm[k] != k) {
                identity = false;
                break;
            }
        }
    }
    if (problem.total <= CTD_SMALL_MAX_ELEMS) {
        auto* small = context->GetTilingData<ConfusionTransposeDSmallTilingData>();
        OP_CHECK_NULL_WITH_CONTEXT(context, small);
        small->totalElems = static_cast<uint32_t>(problem.total);
        small->unitCount = 0;
        std::fill_n(small->reserved, 6, 0);
        if (identity) {
            context->GetRawTilingData()->SetDataSize(32);
            context->SetBlockDim(1);
            context->SetTilingKey(GET_TPL_TILING_KEY(CONFUSIONTRANSPOSED_TPL_SCH_MODE_2));
            return ge::GRAPH_SUCCESS;
        }
        const uint32_t words = elemSize == 8 ? 2 : 1;
        small->unitCount = small->totalElems * words;
        const uint32_t gatherBytes = elemSize <= 2 ? 2 : 4;
        int64_t byteStrides[ctd::kMaxDim] = {0};
        for (int64_t axis = 0; axis < rRank; ++axis) {
            byteStrides[axis] = rStride[rPerm[axis]] * words * gatherBytes;
        }
        BuildOffsets(small->offsets, rOut, byteStrides, rRank, words);
        context->GetRawTilingData()->SetDataSize(32 + small->unitCount * 4);
        context->SetBlockDim(1);
        context->SetTilingKey(GET_TPL_TILING_KEY(CONFUSIONTRANSPOSED_TPL_SCH_MODE_1));
        return ge::GRAPH_SUCCESS;
    }
    int64_t rows = 1;
    for (int64_t k = 0; k + 1 < rRank; ++k) {
        rows *= rOut[k];
    }
    int64_t rowLen = rOut[rRank - 1];
    tiling->rows = rows;
    tiling->rowLen = rowLen;

    if (identity) {
        tiling->mode = CTD_MODE_COPY;
    } else if (rPerm[rRank - 1] == rRank - 1) {
        const int64_t rowBytes = rowLen * elemSize;
        tiling->mode = rowBytes < 96 && rowBytes % 32 != 0 ? CTD_MODE_BLOCK_ROW : CTD_MODE_N_LAST;
    } else {
        tiling->mode = CTD_MODE_CUT;
    }

    // A leading input subspace becomes the output suffix. Pack that whole
    // subspace so short, scattered output fragments become full DMA rows.
    int64_t packedAxes = 0;
    int64_t packedRows = 1;
    if (elemSize >= 2 && tiling->mode == CTD_MODE_CUT) {
        int64_t prefix = 1;
        for (int64_t count = 1; count < rRank; ++count) {
            if (rIn[count - 1] > 512 / prefix) {
                break;
            }
            prefix *= rIn[count - 1];
            bool isSuffix = true;
            for (int64_t k = rRank - count; k < rRank; ++k) {
                isSuffix = isSuffix && rPerm[k] < count;
            }
            if (count > 1 && isSuffix && prefix * elemSize % 32 == 0) {
                const int64_t perElem = 2 * elemSize + (elemSize == 8 ? 8 : 4);
                const int64_t capacity = static_cast<int64_t>(ubBudget) / (prefix * perElem);
                if (capacity >= alignElems && rIn[rRank - 1] >= alignElems &&
                    problem.total <= std::numeric_limits<uint32_t>::max() / elemSize) {
                    packedAxes = count;
                    packedRows = prefix;
                }
            }
        }
    }
    if (packedAxes != 0) {
        tiling->mode = CTD_MODE_PACKED;
    }

    if (tiling->mode == CTD_MODE_PACKED) {
        const int64_t repeatCount = rIn[packedAxes - 1];
        const int64_t repeatRows = packedRows / repeatCount;
        const bool native = (elemSize == 2 || elemSize == 4) && rPerm[rRank - packedAxes] == packedAxes - 1 &&
                            repeatCount <= 255 && repeatRows % 16 == 0;
        const int64_t perElem = 2 * elemSize + (native ? 0 : (elemSize == 8 ? 8 : 4));
        const int64_t scalarIndexBytes = native ? repeatRows * sizeof(uint32_t) : 0;
        int64_t cols = (static_cast<int64_t>(ubBudget) - scalarIndexBytes) / (packedRows * perElem);
        cols = std::min<int64_t>(cols, std::min<int64_t>(128, rIn[rRank - 1]));
        cols = cols / alignElems * alignElems;
        int64_t inputPitch = cols;
        if (native &&
            packedRows * (cols * perElem + CTD_BLOCK_BYTES) + scalarIndexBytes <= static_cast<int64_t>(ubBudget)) {
            inputPitch += alignElems;
        }
        tiling->cutAxis = packedAxes;
        tiling->cutLa = packedRows;
        tiling->cutSa = problem.total / packedRows;
        tiling->cutTileCols = cols;
        tiling->cutTileColsAlign = inputPitch;
        if (native) {
            tiling->packedRepeatCount = static_cast<uint32_t>(repeatCount);
            tiling->packedRepeatRows = static_cast<uint32_t>(repeatRows);
        }
        tiling->cutColTiles = CeilDiv(rIn[rRank - 1], cols);
        tiling->cutTotalTiles = tiling->cutSa / rIn[rRank - 1] * tiling->cutColTiles;
        tiling->blockDim = std::min<int64_t>(coreNum, tiling->cutTotalTiles);
        tiling->cutTilesPerCore = tiling->cutTotalTiles / tiling->blockDim;
        tiling->tailCores = tiling->cutTotalTiles % tiling->blockDim;
        const int64_t bufferedBytes = 2 * packedRows * (inputPitch + cols) * elemSize + scalarIndexBytes;
        if (native && tiling->cutTilesPerCore >= 2 && bufferedBytes <= static_cast<int64_t>(ubBudget)) {
            tiling->cutInputBuffers = 2;
            tiling->cutOutputBuffers = 2;
        }
        for (int64_t k = 0; k < rRank; ++k) {
            tiling->cutRestMul[rPerm[k]] = rOutStride[k];
        }
        auto* seeded = context->GetTilingData<ConfusionTransposeDSeedTilingData>();
        OP_CHECK_NULL_WITH_CONTEXT(context, seeded);
        std::fill_n(seeded->padding, CTD_SEED_PAD_WORDS, 0);
        const uint32_t words = elemSize == 8 ? 2 : 1;
        int64_t byteStrides[ctd::kMaxDim] = {0};
        for (int64_t axis = 0; axis < packedAxes; ++axis) {
            byteStrides[axis] = rStride[rPerm[rRank - packedAxes + axis]] / tiling->cutSa * inputPitch * elemSize;
        }
        if (native) {
            BuildOffsets(seeded->offsets, rOut + rRank - packedAxes + 1, byteStrides + 1, packedAxes - 1, words);
            context->GetRawTilingData()->SetDataSize(CTD_SEED_OFFSET + repeatRows * 4);
        } else {
            BuildOffsets(seeded->offsets, rOut + rRank - packedAxes, byteStrides, packedAxes, words);
            context->GetRawTilingData()->SetDataSize(CTD_SEED_OFFSET + packedRows * words * 4);
        }
    } else if (tiling->mode == CTD_MODE_COPY) {
        int64_t totalBlocks = CeilDiv(problem.total, alignElems);
        int64_t usedCores = totalBlocks < coreNum ? totalBlocks : coreNum;
        if (usedCores < 1) {
            usedCores = 1;
        }
        int64_t ubElem = static_cast<int64_t>(ubBudget / static_cast<uint64_t>(elemSize));
        ubElem = (ubElem / alignElems) * alignElems;
        if (ubElem < alignElems) {
            ubElem = alignElems;
        }
        tiling->blockDim = usedCores;
        tiling->rowsPerCore = 0;
        tiling->tailCores = totalBlocks % usedCores;
        tiling->elemPerCore = (totalBlocks / usedCores) * alignElems;
        tiling->ubElem = ubElem;
    } else if (tiling->mode == CTD_MODE_N_LAST) {
        int64_t usedCores = rows < coreNum ? rows : coreNum;
        if (usedCores < 1) {
            usedCores = 1;
        }
        const int64_t rowBytes = rowLen * elemSize;
        const int64_t slot1 = static_cast<int64_t>(ubBudget / 32) * 32;
        const int64_t slot2 = static_cast<int64_t>(ubBudget / 64) * 32;
        bool overlapAligned = rowBytes % 32 == 0 && problem.total * elemSize >= 256 * 1024 &&
                              rowBytes <= slot2;
        if (overlapAligned) {
            const int64_t q = rows / usedCores;
            const int64_t t = rows % usedCores;
            const int64_t axisRows = rOut[rRank - 2];
            const int64_t delta = rStride[rPerm[rRank - 2]];
            const bool batchable = delta >= rowLen && (delta - rowLen) * elemSize <= 0xffffffffLL;
            const int64_t cap1 = std::min<int64_t>(4095, slot1 / rowBytes);
            // Require a successor in every core's original single-slot layout.
            for (int64_t i = 0; i < usedCores && overlapAligned; ++i) {
                const int64_t start = i * q + std::min(i, t);
                const int64_t count = q + (i < t ? 1 : 0);
                const int64_t first = batchable ? std::min(cap1, axisRows - start % axisRows) : 1;
                overlapAligned = count > first;
            }
        }
        const int64_t buffers = rowBytes % 32 != 0 || overlapAligned ? 2 : 1;
        tiling->cutInputBuffers = static_cast<uint32_t>(buffers);
        int64_t ubElem = static_cast<int64_t>(ubBudget / static_cast<uint64_t>(buffers * elemSize));
        ubElem = (ubElem / alignElems) * alignElems;
        if (ubElem < alignElems) {
            ubElem = alignElems;
        }
        tiling->blockDim = usedCores;
        tiling->rowsPerCore = rows / usedCores;
        tiling->tailCores = rows % usedCores;
        tiling->elemPerCore = 0;
        tiling->ubElem = ubElem;
    } else if (tiling->mode == CTD_MODE_CUT || tiling->mode == CTD_MODE_BLOCK_ROW) {
        const bool blockRows = tiling->mode == CTD_MODE_BLOCK_ROW;
        const int64_t channels = blockRows ? rowLen : 1;
        const bool pipelineBlock = blockRows && elemSize == 1 && rowLen >= 64 && problem.total >= 256 * 1024;
        const uint64_t blockBudget = pipelineBlock ? ubSize * 15 / 16 : ubBudget;
        const int64_t words = elemSize == 8 ? 2 : 1;
        const int64_t a = rPerm[rRank - (blockRows ? 2 : 1)];
        const int64_t La = rIn[a];
        const int64_t Sa = rStride[a];
        const int64_t left = problem.total / (La * Sa);
        int64_t inv[ctd::kMaxDim] = {0};
        for (int64_t k = 0; k < rRank; ++k) {
            inv[rPerm[k]] = k;
        }
        tiling->cutAxis = a;
        tiling->cutLeft = left;
        tiling->cutLa = La;
        tiling->cutSa = Sa;
        // 其余输入轴（升序）及其在输出侧的步长
        int64_t restCount = 0;
        for (int64_t d = 0; d < rRank; ++d) {
            if (d == a) {
                continue;
            }
            tiling->cutRestAxis[restCount] = d;
            tiling->cutRestMul[restCount] = rOutStride[inv[d]];
            ++restCount;
        }
        tiling->cutRestCount = restCount;

        const int64_t blockElem = CTD_BLOCK_BYTES / elemSize;
        const int64_t rowUnit = (elemSize == 1) ? 32 : 16;
        int64_t maxTileRows = !blockRows && Sa * elemSize <= 128 ? 512 : CTD_CUT_MAX_TILE_ROWS;
        if (!blockRows && elemSize == 8 && Sa * elemSize <= 32 && La * Sa * elemSize >= 256 * 1024) {
            maxTileRows = 1024;
        }
        if (maxTileRows > CTD_CUT_MAX_TILE_ROWS && Sa * elemSize > 32) {
            const int64_t targetCores = std::max<int64_t>(1, (coreNum + 1) / 2);
            const int64_t rowsForParallelism = left * La / targetCores / rowUnit * rowUnit;
            maxTileRows = std::min<int64_t>(maxTileRows,
                std::max<int64_t>(CTD_CUT_MAX_TILE_ROWS, rowsForParallelism));
        }
        if (!blockRows && rRank == 2 && elemSize == 8 && Sa * elemSize > 32 &&
            Sa * elemSize <= 128 && problem.total * elemSize >= 64 * 1024 &&
            problem.total * elemSize <= 512 * 1024) {
            maxTileRows = std::max<int64_t>(maxTileRows, Sa <= 8 ? 512 : 256);
            const int64_t fullCols = CeilDiv(Sa, blockElem) * blockElem;
            const int64_t fullRows = static_cast<int64_t>(ubBudget) / (24 * fullCols) / rowUnit * rowUnit;
            if (fullRows >= rowUnit) {
                maxTileRows = std::min<int64_t>(maxTileRows, fullRows);
            }
        }
        bool rowIndexMatrix = !blockRows && rRank == 2 && elemSize == 8 && Sa <= 3 &&
                              problem.total * elemSize >= 64 * 1024 &&
                              problem.total * elemSize <= 128 * 1024;
        if (rowIndexMatrix) {
            const int64_t fullCols = CeilDiv(Sa, blockElem) * blockElem;
            const int64_t bytesPerRow = (Sa + fullCols + 1) * elemSize;
            const int64_t capacityRows = static_cast<int64_t>(ubBudget) / bytesPerRow / rowUnit * rowUnit;
            const int64_t seedRows = CTD_SEED_MAX_WORDS / words / rowUnit * rowUnit;
            if (capacityRows >= rowUnit) {
                maxTileRows = std::min<int64_t>(1024, std::min(capacityRows, seedRows));
            } else {
                rowIndexMatrix = false;
            }
        }
        int64_t rt = La < maxTileRows ? La : maxTileRows;
        rt = (rt / rowUnit) * rowUnit;
        if (rt < rowUnit) {
            rt = rowUnit;
        }
        if (blockRows) {
            const int64_t rowBytes = rowLen * elemSize;
            const int64_t seedWords = rowBytes < 32 ? 1024 : (rowBytes < 64 ? 2048 : CTD_SEED_MAX_WORDS);
            rt = std::min<int64_t>(rt, seedWords / (channels * words) / rowUnit * rowUnit);
        }
        const int64_t rtAlign = rt;
        // Include input/output, byte-to-half staging, and 64-bit gather offsets.
        const int64_t bufFactor = (elemSize == 1) ? 3 : ((elemSize == 8) ? 12 : elemSize);
        int64_t ct = static_cast<int64_t>(ubBudget) / (bufFactor * (rt + rtAlign));
        if (rowIndexMatrix) {
            ct = CeilDiv(Sa, blockElem) * blockElem;
        }
        if (blockRows) {
            const int64_t bytesPerElem = elemSize * (pipelineBlock ? 4 : 2) +
                                         words * 4 + (elemSize == 1 ? 4 : 0);
            ct = static_cast<int64_t>(blockBudget) / (rt * bytesPerElem);
        }
        if (elemSize == 8 && ct > 64) {
            ct = 64;
        }
        const bool pipelineNative = !blockRows && (elemSize == 2 || elemSize == 4) &&
                                    Sa * elemSize >= 512 && La >= 64 && problem.total * elemSize >= 256 * 1024;
        const bool pipelineByte = !blockRows && elemSize == 1 && Sa >= 512 && La >= 64 &&
                                  problem.total >= coreNum * 2 * rt * 256 &&
                                  static_cast<int64_t>(ubBudget) >= 4 * (rt + rtAlign) * 32;
        if (pipelineNative) {
            ct = std::min<int64_t>(ct, 512 / elemSize);
        }
        if (pipelineByte) {
            const int64_t bufferedCols = static_cast<int64_t>(ubBudget) / (4 * (rt + rtAlign));
            ct = std::min<int64_t>(ct, std::min<int64_t>(256, bufferedCols));
        }
        if (ct > Sa) {
            const int64_t paddedSa = CeilDiv(Sa, blockElem) * blockElem;
            ct = !blockRows && paddedSa <= ct ? paddedSa : Sa;
        }
        const int64_t columnUnit = blockRows ? channels : blockElem;
        ct = (ct / columnUnit) * columnUnit;
        if (ct < columnUnit && Sa < columnUnit) {
            ct = columnUnit;
        }
        OP_CHECK_IF(ct < columnUnit, OP_LOGE(context, "UB cannot hold one transpose tile"),
                    return ge::GRAPH_FAILED);
        int64_t inputPitch = CeilDiv(ct, blockElem) * blockElem;
        if (pipelineNative) {
            const int64_t paddedPitch = inputPitch + blockElem;
            const int64_t bytes = 2 * (rt * paddedPitch + ct * rtAlign) * elemSize;
            if (bytes <= static_cast<int64_t>(ubBudget)) {
                inputPitch = paddedPitch;
                tiling->cutInputBuffers = 2;
                tiling->cutOutputBuffers = 2;
            }
        }
        if (!blockRows && elemSize == 8 && ct >= 8) {
            const int64_t paddedPitch = inputPitch + blockElem;
            const int64_t paddedBytes = rt * paddedPitch * elemSize +
                                        ct * rtAlign * (elemSize + words * 4);
            if (paddedBytes <= static_cast<int64_t>(ubBudget)) {
                inputPitch = paddedPitch;
            }
        }
        if (blockRows) {
            const int64_t inputBytes = elemSize * (pipelineBlock ? 2 : 1) + (elemSize == 1 ? 2 : 0);
            const int64_t outputBytes = elemSize * (pipelineBlock ? 2 : 1) +
                                        words * 4 + (elemSize == 1 ? 2 : 0);
            while (rt * (inputPitch * inputBytes + ct * outputBytes) > static_cast<int64_t>(blockBudget) &&
                   ct > channels) {
                ct -= channels;
                inputPitch = CeilDiv(ct, blockElem) * blockElem;
            }
            OP_CHECK_IF(rt * (inputPitch * inputBytes + ct * outputBytes) > static_cast<int64_t>(blockBudget),
                        OP_LOGE(context, "UB cannot hold one block-row tile"), return ge::GRAPH_FAILED);
        }
        if (!blockRows && rRank == 2 && elemSize == 8 && Sa * elemSize <= 128 && ct >= Sa) {
            inputPitch = Sa;
        }
        tiling->cutTileRows = rt;
        tiling->cutTileRowsAlign = rtAlign;
        tiling->cutTileCols = ct;
        tiling->cutTileColsAlign = inputPitch;
        tiling->cutRowTiles = CeilDiv(La, rt);
        tiling->cutColTiles = CeilDiv(Sa, ct);
        tiling->cutTotalTiles = left * tiling->cutRowTiles * tiling->cutColTiles;
        if (pipelineByte) {
            tiling->cutInputBuffers = 2;
            tiling->cutOutputBuffers = 2;
        }
        if (pipelineBlock && tiling->cutTotalTiles > coreNum) {
            tiling->cutInputBuffers = 2;
            tiling->cutOutputBuffers = 2;
        }
        if (!blockRows && elemSize == 8 && inputPitch > ct && tiling->cutTotalTiles > coreNum) {
            const int64_t bufferedBytes = 2 * rt * inputPitch * elemSize +
                                          ct * rtAlign * (elemSize + words * 4);
            if (bufferedBytes <= static_cast<int64_t>(ubBudget)) {
                tiling->cutInputBuffers = 2;
            }
            const int64_t doubleBufferedBytes = 2 * (rt * inputPitch + ct * rtAlign) * elemSize +
                                                ct * rtAlign * words * 4;
            if (doubleBufferedBytes <= static_cast<int64_t>(ubSize * 7 / 8)) {
                tiling->cutInputBuffers = 2;
                tiling->cutOutputBuffers = 2;
            }
        }
        int64_t usedCores = tiling->cutTotalTiles < coreNum ? tiling->cutTotalTiles : coreNum;
        if (usedCores < 1) {
            usedCores = 1;
        }
        tiling->blockDim = usedCores;
        tiling->cutTilesPerCore = tiling->cutTotalTiles / usedCores;
        tiling->tailCores = tiling->cutTotalTiles % usedCores;
        tiling->elemPerCore = 0;
        tiling->rowsPerCore = 0;
        tiling->ubElem = 0;
        if (elemSize == 8 || blockRows) {
            auto* seeded = context->GetTilingData<ConfusionTransposeDSeedTilingData>();
            OP_CHECK_NULL_WITH_CONTEXT(context, seeded);
            std::fill_n(seeded->padding, CTD_SEED_PAD_WORDS, 0);
            const int64_t gatherBytes = elemSize == 1 ? 2 : elemSize;
            for (int64_t r = 0; r < rt; ++r) {
                for (int64_t channel = 0; channel < channels; ++channel) {
                    for (int64_t word = 0; word < words; ++word) {
                        seeded->offsets[(r * channels + channel) * words + word] =
                            static_cast<uint32_t>((r * inputPitch + channel) * gatherBytes + word * 4);
                    }
                }
            }
            context->GetRawTilingData()->SetDataSize(CTD_SEED_OFFSET + rt * channels * words * 4);
        }
    }

    context->SetBlockDim(static_cast<uint32_t>(tiling->blockDim));
    if (tiling->mode == CTD_MODE_N_LAST) {
        ConfusionTransposeDNLastTilingData plan{};
        plan.totalElems = tiling->totalElems;
        plan.rowLen = tiling->rowLen;
        plan.rowsPerCore = tiling->rowsPerCore;
        plan.tailCores = tiling->tailCores;
        plan.ubElem = tiling->ubElem;
        plan.rank = static_cast<uint32_t>(rRank - 1);
        plan.buffers = tiling->cutInputBuffers;
        for (uint32_t axis = 0; axis < plan.rank; ++axis) {
            plan.rowShape[axis] = rOut[axis];
            plan.rowStride[axis] = rStride[rPerm[axis]];
        }
        auto* nlast = context->GetTilingData<ConfusionTransposeDNLastTilingData>();
        OP_CHECK_NULL_WITH_CONTEXT(context, nlast);
        *nlast = plan;
        context->GetRawTilingData()->SetDataSize(sizeof(ConfusionTransposeDNLastTilingData));
        context->SetTilingKey(GET_TPL_TILING_KEY(CONFUSIONTRANSPOSED_TPL_SCH_MODE_8));
    } else if (tiling->mode == CTD_MODE_PACKED) {
        ConfusionTransposeDPackedTilingData plan{};
        plan.totalElems = tiling->totalElems;
        plan.cutLa = tiling->cutLa;
        plan.cutSa = tiling->cutSa;
        plan.cutTileCols = tiling->cutTileCols;
        plan.cutTileColsAlign = tiling->cutTileColsAlign;
        plan.cutColTiles = tiling->cutColTiles;
        plan.cutTilesPerCore = tiling->cutTilesPerCore;
        plan.tailCores = tiling->tailCores;
        plan.rank = static_cast<uint32_t>(tiling->rank - tiling->cutAxis);
        plan.packedRepeatCount = tiling->packedRepeatCount;
        plan.packedRepeatRows = tiling->packedRepeatRows;
        plan.cutInputBuffers = tiling->cutInputBuffers;
        plan.cutOutputBuffers = tiling->cutOutputBuffers;
        for (uint32_t axis = 0; axis < plan.rank; ++axis) {
            plan.inShape[axis] = tiling->inShape[tiling->cutAxis + axis];
            plan.cutRestMul[axis] = tiling->cutRestMul[tiling->cutAxis + axis];
        }
        auto* packed = context->GetTilingData<ConfusionTransposeDPackedTilingData>();
        OP_CHECK_NULL_WITH_CONTEXT(context, packed);
        *packed = plan;
        const uint32_t seedWords = plan.packedRepeatCount != 0 ? plan.packedRepeatRows :
                                  static_cast<uint32_t>(plan.cutLa * (elemSize == 8 ? 2 : 1));
        context->GetRawTilingData()->SetDataSize(CTD_SEED_OFFSET + seedWords * sizeof(uint32_t));
        if (plan.packedRepeatCount != 0) {
            context->SetTilingKey(GET_TPL_TILING_KEY(CONFUSIONTRANSPOSED_TPL_SCH_MODE_5));
        } else {
            context->SetTilingKey(GET_TPL_TILING_KEY(CONFUSIONTRANSPOSED_TPL_SCH_MODE_3));
        }
    } else if (tiling->mode == CTD_MODE_BLOCK_ROW) {
        context->SetTilingKey(GET_TPL_TILING_KEY(CONFUSIONTRANSPOSED_TPL_SCH_MODE_4));
    } else if (tiling->mode == CTD_MODE_CUT && elemSize == 8 &&
               tiling->cutSa * elemSize <= 128 && tiling->rank != 2) {
        context->SetTilingKey(GET_TPL_TILING_KEY(CONFUSIONTRANSPOSED_TPL_SCH_MODE_6));
    } else if (tiling->mode == CTD_MODE_CUT && tiling->rank == 2) {
        const ConfusionTransposeDMatrixTilingData plan{
            tiling->totalElems, tiling->cutLa, tiling->cutSa,
            tiling->cutTileRows, tiling->cutTileCols, tiling->cutTileColsAlign,
            tiling->cutTileRowsAlign, tiling->cutRowTiles, tiling->cutColTiles,
            tiling->cutTilesPerCore, tiling->tailCores,
            tiling->cutInputBuffers, tiling->cutOutputBuffers};
        auto* matrix = context->GetTilingData<ConfusionTransposeDMatrixTilingData>();
        OP_CHECK_NULL_WITH_CONTEXT(context, matrix);
        *matrix = plan;
        const uint32_t payloadBytes = elemSize == 8 ?
            CTD_SEED_OFFSET + static_cast<uint32_t>(plan.cutTileRows) * 2 * sizeof(uint32_t) :
            sizeof(ConfusionTransposeDMatrixTilingData);
        context->GetRawTilingData()->SetDataSize(payloadBytes);
        context->SetTilingKey(GET_TPL_TILING_KEY(CONFUSIONTRANSPOSED_TPL_SCH_MODE_9));
    } else {
        context->SetTilingKey(GET_TPL_TILING_KEY(CONFUSIONTRANSPOSED_TPL_SCH_MODE_0));
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForConfusionTransposeD([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct ConfusionTransposeDCompileInfo {};

IMPL_OP_OPTILING(ConfusionTransposeD).Tiling(TilingFuncImpl).TilingParse<ConfusionTransposeDCompileInfo>(TilingParseForConfusionTransposeD);

}  // namespace optiling
