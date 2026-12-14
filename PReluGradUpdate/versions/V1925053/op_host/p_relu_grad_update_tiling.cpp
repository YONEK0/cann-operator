/*!
 * \file p_relu_grad_update_tiling.cpp
 * \brief PReluGradUpdate 算子 Tiling 实现（Zero-TPipe 七轨调度版）
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/p_relu_grad_update_tiling_data.h"
#include "../op_kernel/p_relu_grad_update_tiling_key.h"

namespace optiling {

using Ops::Base::CeilAlign;
using Ops::Base::CeilDiv;
using Ops::Base::FloorAlign;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t ALIGN_BYTES = 32;
constexpr int64_t CMP_ALIGN_ELEMS = 128;
constexpr int64_t MAX_BLOCK_COUNT = 4095;
constexpr int64_t MIN_RUN_BYTES = 128;
constexpr int64_t SAFE_UB_LIMIT = 184320;          // 180 KB < 184 KB 安全线
constexpr int64_t BANK_PAD_RESERVE = 1024;         // Bank-Group 奇步长偏移余量
constexpr int64_t PINGPONG_BYTES_PER_ELEM = 43;    // 消除 tmpA/tmpB 后 40.125B/elem + 尾对齐余量
constexpr int64_t TINY_MAX_NUMEL = 2048;           // 单核微核元素总数上限
constexpr int64_t TINY_MAX_UB_ELEMS = 4096;        // 单核单缓冲 UB 上限（bf16 峰值 ~136KB << 180KB）

static const gert::Shape g_vec_1_shape = {1};

static inline const gert::Shape EnsureNotScalar(const gert::Shape& in_shape)
{
    if (in_shape.GetDimNum() == 0) {
        return g_vec_1_shape;
    }
    return in_shape;
}

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    // 禁止在此使用 thread_local 缓存（OVR-005 / OP-NEG-001）
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum == 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE;
    return ge::GRAPH_SUCCESS;
}

static int64_t ShapeSize(const gert::Shape& shape)
{
    int64_t size = 1;
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        size *= shape.GetDim(i);
    }
    return size;
}

static ge::graphStatus PReluGradUpdateTilingFunc(gert::TilingContext* context)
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

    PReluGradUpdateTilingData* tiling = context->GetTilingData<PReluGradUpdateTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    int64_t elemSize = 0;
    const ge::DataType dtype = inputDesc->GetDataType();
    if (dtype == ge::DT_FLOAT16 || dtype == ge::DT_BF16) {
        elemSize = 2;
    } else if (dtype == ge::DT_FLOAT) {
        elemSize = 4;
    } else {
        OP_LOGE(context, "PReluGradUpdate: unsupported input dtype %d", static_cast<int32_t>(dtype));
        return ge::GRAPH_FAILED;
    }

    auto gradsShapePtr = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, gradsShapePtr);
    const gert::Shape gradsShape = EnsureNotScalar(gradsShapePtr->GetStorageShape());
    const size_t rank = gradsShape.GetDimNum();
    const int64_t totalNum = ShapeSize(gradsShape);
    int64_t outerNum = 1;
    int64_t channelNum = 1;
    int64_t innerNum = 1;
    if (rank == 1) {
        channelNum = gradsShape.GetDim(0);
    } else if (rank >= 2) {
        outerNum = gradsShape.GetDim(0);
        channelNum = gradsShape.GetDim(1);
        for (size_t i = 2; i < rank; ++i) {
            innerNum *= gradsShape.GetDim(i);
        }
    }

    auto weightsShapePtr = context->GetInputShape(2);
    OP_CHECK_NULL_WITH_CONTEXT(context, weightsShapePtr);
    const gert::Shape weightsShape = EnsureNotScalar(weightsShapePtr->GetStorageShape());
    const int64_t weightsNumel = ShapeSize(weightsShape);
    int32_t weightMode = PRELU_WEIGHT_CHANNEL;
    if (weightsNumel == 1) {
        weightMode = PRELU_WEIGHT_SCALAR;
    } else if (weightsNumel == channelNum) {
        weightMode = PRELU_WEIGHT_CHANNEL;
    } else if (weightsNumel == channelNum * innerNum) {
        weightMode = PRELU_WEIGHT_ROW;
    } else {
        OP_LOGW(context, "PReluGradUpdate: weights numel %ld mismatches [1, C=%ld, I=%ld], fallback to per-channel",
                weightsNumel, channelNum, innerNum);
        weightMode = PRELU_WEIGHT_CHANNEL;
    }

    if (rank == 1 && totalNum > 0) {
        outerNum = 1;
        channelNum = 1;
        innerNum = totalNum;
        if (weightMode == PRELU_WEIGHT_CHANNEL) {
            weightMode = PRELU_WEIGHT_ROW;
        }
    }

    const int64_t alignElems = ALIGN_BYTES / elemSize;
    const int64_t computeElemSize = (dtype == ge::DT_FLOAT16) ? 2 : 4;
    const int64_t alignCompute = ALIGN_BYTES / computeElemSize;

    int64_t effectiveUb = static_cast<int64_t>(ubSize) - 8192;
    if (effectiveUb > SAFE_UB_LIMIT) {
        effectiveUb = SAFE_UB_LIMIT;
    }
    const int64_t cachedChans = (weightMode != PRELU_WEIGHT_ROW && channelNum <= 2048) ? channelNum : 0;
    const int64_t actualWReserve = (cachedChans > 0) ? (CeilAlign(cachedChans * computeElemSize, ALIGN_BYTES) + 64) : 64;
    int64_t usableUb = effectiveUb - actualWReserve - BANK_PAD_RESERVE;
    if (usableUb < 4096) {
        usableUb = static_cast<int64_t>(ubSize) / 2;
    }
    int64_t ubFactor = FloorAlign(usableUb / PINGPONG_BYTES_PER_ELEM, alignElems);
    ubFactor = FloorAlign(ubFactor, CMP_ALIGN_ELEMS);
    if (ubFactor < CMP_ALIGN_ELEMS) {
        ubFactor = CMP_ALIGN_ELEMS;
    }

    // ---- 七轨调度路径选择 ----
    const int64_t runBytes = innerNum * elemSize;
    const int64_t periodLen = channelNum * innerNum;
    const bool tinyBaseOk = (totalNum > 0) && (totalNum <= TINY_MAX_NUMEL) && (outerNum <= MAX_BLOCK_COUNT);
    const bool tinyScalarOk = tinyBaseOk &&
                              ((weightMode == PRELU_WEIGHT_SCALAR) ||
                               (weightMode == PRELU_WEIGHT_CHANNEL && channelNum == 1));
    const bool tinyRowCandidate = tinyBaseOk && !tinyScalarOk &&
                                  ((weightMode == PRELU_WEIGHT_ROW) ||
                                   (weightMode == PRELU_WEIGHT_CHANNEL && innerNum == 1));
    const int64_t tinyRowLen = (weightMode == PRELU_WEIGHT_ROW) ? periodLen : channelNum;
    const int64_t tinyUbRow = CeilAlign(tinyRowLen, alignElems);
    const bool tinyInner1Ok = tinyRowCandidate && (tinyRowLen <= 2048) &&
                              (outerNum * tinyUbRow <= TINY_MAX_UB_ELEMS);
    const bool tinyAlignedOk = tinyBaseOk && !tinyScalarOk && !tinyInner1Ok &&
                               (weightMode == PRELU_WEIGHT_CHANNEL) && (channelNum <= 2048) &&
                               ((innerNum % alignCompute) == 0) && ((totalNum % alignElems) == 0);
    const int64_t tinyUbPeriod = CeilAlign(periodLen, alignElems);
    const bool tinyUnalignedOk = tinyBaseOk && !tinyScalarOk && !tinyInner1Ok && !tinyAlignedOk &&
                                 (weightMode == PRELU_WEIGHT_CHANNEL) && (channelNum <= 2048) &&
                                 (outerNum * tinyUbPeriod <= TINY_MAX_UB_ELEMS);

    uint64_t tilingKey = GET_TPL_TILING_KEY(PRELUGRADUPDATE_TPL_SCH_MODE_3);
    int32_t mode = PRELU_TILING_MODE_CHAN;
    int64_t blockRows = 1;
    int64_t rowBlocks = 0;
    int64_t tilesPerRun = 0;
    int64_t totalTiles = 1;
    int64_t usedCoreNum = 1;
    int64_t perCoreTiles = 1;
    int32_t alignedPeriod = 0;

    if (totalNum <= 0) {
        mode = PRELU_TILING_MODE_RUN;
        totalTiles = 0;
        perCoreTiles = 0;
        usedCoreNum = 1;
        tilingKey = GET_TPL_TILING_KEY(PRELUGRADUPDATE_TPL_SCH_MODE_3);
    } else if (tinyScalarOk) {
        mode = PRELU_TILING_MODE_RUN;
        totalTiles = 1;
        perCoreTiles = 1;
        usedCoreNum = 1;
        tilingKey = GET_TPL_TILING_KEY(PRELUGRADUPDATE_TPL_SCH_MODE_0);
    } else if (tinyInner1Ok) {
        mode = PRELU_TILING_MODE_PERIODIC;
        alignedPeriod = static_cast<int32_t>(tinyUbRow);
        totalTiles = 1;
        perCoreTiles = 1;
        usedCoreNum = 1;
        tilingKey = GET_TPL_TILING_KEY(PRELUGRADUPDATE_TPL_SCH_MODE_4);
    } else if (tinyAlignedOk) {
        mode = PRELU_TILING_MODE_RUN;
        alignedPeriod = static_cast<int32_t>(periodLen);
        totalTiles = 1;
        perCoreTiles = 1;
        usedCoreNum = 1;
        tilingKey = GET_TPL_TILING_KEY(PRELUGRADUPDATE_TPL_SCH_MODE_5);
    } else if (tinyUnalignedOk) {
        mode = PRELU_TILING_MODE_PERIODIC;
        alignedPeriod = static_cast<int32_t>(tinyUbPeriod);
        totalTiles = 1;
        perCoreTiles = 1;
        usedCoreNum = 1;
        tilingKey = GET_TPL_TILING_KEY(PRELUGRADUPDATE_TPL_SCH_MODE_6);
    } else {
        // 对齐周期到 alignCompute (32B) 倍数，使奇通道也能走 1D 连续 PERIODIC
        int64_t g = 1;
        if (alignCompute == 16) {
            if ((periodLen & 15) == 0) {
                g = 16;
            } else if ((periodLen & 7) == 0) {
                g = 8;
            } else if ((periodLen & 3) == 0) {
                g = 4;
            } else if ((periodLen & 1) == 0) {
                g = 2;
            }
        } else {
            if ((periodLen & 7) == 0) {
                g = 8;
            } else if ((periodLen & 3) == 0) {
                g = 4;
            } else if ((periodLen & 1) == 0) {
                g = 2;
            }
        }
        const int64_t rep = alignCompute / g;
        const int64_t candAlignedPeriod = periodLen * rep;
        const bool inner1Fast = (innerNum == 1) && (channelNum <= 2048) &&
                                (CeilAlign(channelNum, alignElems) <= ubFactor);
        const bool periodOk = (weightMode != PRELU_WEIGHT_ROW) &&
                              (inner1Fast ||
                               ((candAlignedPeriod <= ubFactor) &&
                                ((candAlignedPeriod <= 512) ||
                                 (candAlignedPeriod <= 2048 && totalNum >= 65536))));
        mode = (runBytes >= MIN_RUN_BYTES) ? PRELU_TILING_MODE_RUN
                                           : (periodOk ? PRELU_TILING_MODE_PERIODIC : PRELU_TILING_MODE_CHAN);
        if (mode == PRELU_TILING_MODE_RUN) {
            const bool flatOk = (innerNum <= ubFactor) && (weightMode != PRELU_WEIGHT_ROW);
            if (innerNum > ubFactor) {
                tilesPerRun = CeilDiv(innerNum, ubFactor);
                blockRows = 1;
                totalTiles = outerNum * channelNum * tilesPerRun;
            } else {
                tilesPerRun = 1;
                const int64_t rowUnit = flatOk ? innerNum : CeilAlign(innerNum, alignElems);
                blockRows = (runBytes >= MIN_RUN_BYTES) ? (ubFactor / rowUnit) : 1;
                if (blockRows < 1) {
                    blockRows = 1;
                }
                if (weightMode == PRELU_WEIGHT_ROW) {
                    blockRows = 1;
                }
                const int64_t totalRuns = outerNum * channelNum;
                const int64_t totalBytes = totalNum * elemSize;
                if (totalBytes >= 32768) {
                    int64_t targetCores = CeilDiv(totalBytes, static_cast<int64_t>(8192));
                    if (targetCores > coreNum) {
                        targetCores = coreNum;
                    }
                    if (targetCores < 1) {
                        targetCores = 1;
                    }
                    const int64_t maxByCore = CeilDiv(totalRuns, targetCores);
                    if (maxByCore >= 1 && blockRows > maxByCore) {
                        blockRows = maxByCore;
                    }
                }
                totalTiles = CeilDiv(totalRuns, blockRows);
            }
            tilingKey = flatOk ? GET_TPL_TILING_KEY(PRELUGRADUPDATE_TPL_SCH_MODE_1)
                               : GET_TPL_TILING_KEY(PRELUGRADUPDATE_TPL_SCH_MODE_3);
        } else if (mode == PRELU_TILING_MODE_PERIODIC) {
            if (innerNum == 1 && channelNum <= 2048) {
                const int64_t ubRow = CeilAlign(channelNum, alignElems);
                alignedPeriod = static_cast<int32_t>(ubRow);
                blockRows = ubFactor / ubRow;
                if (blockRows > MAX_BLOCK_COUNT) {
                    blockRows = MAX_BLOCK_COUNT;
                }
            } else {
                alignedPeriod = static_cast<int32_t>(candAlignedPeriod);
                const int64_t maxAlignedChunks = ubFactor / candAlignedPeriod;
                blockRows = (maxAlignedChunks * candAlignedPeriod) / periodLen;
            }
            if (blockRows < 1) {
                blockRows = 1;
            }
            int64_t targetCores = coreNum;
            const int64_t bytesBasedCores = CeilDiv(totalNum * elemSize, static_cast<int64_t>(2048));
            if (bytesBasedCores < targetCores) {
                targetCores = bytesBasedCores;
            }
            if (targetCores < 1) {
                targetCores = 1;
            }
            const int64_t maxByCore = CeilDiv(outerNum, targetCores);
            if (maxByCore >= 1 && blockRows > maxByCore) {
                blockRows = maxByCore;
            }
            totalTiles = CeilDiv(outerNum, blockRows);
            tilingKey = GET_TPL_TILING_KEY(PRELUGRADUPDATE_TPL_SCH_MODE_2);
        } else {
            if (innerNum == 1 && channelNum > 2048 && weightMode != PRELU_WEIGHT_ROW) {
                int64_t colChunk = FloorAlign(std::min<int64_t>(ubFactor, 1024), alignElems);
                if (outerNum * CeilDiv(channelNum, colChunk) < coreNum) {
                    const int64_t targetChunk = CeilAlign(CeilDiv(channelNum * outerNum, coreNum), alignElems);
                    if (targetChunk < colChunk && targetChunk >= alignElems * 4) {
                        colChunk = targetChunk;
                    }
                }
                const int64_t colChunks = CeilDiv(channelNum, colChunk);
                blockRows = ubFactor / CeilAlign(colChunk, alignElems);
                if (blockRows < 1) {
                    blockRows = 1;
                }
                if (blockRows > MAX_BLOCK_COUNT) {
                    blockRows = MAX_BLOCK_COUNT;
                }
                if (blockRows > outerNum) {
                    blockRows = outerNum;
                }
                const int64_t maxRowsByCore = CeilDiv(outerNum * colChunks, coreNum);
                if (maxRowsByCore >= 1 && blockRows > maxRowsByCore) {
                    blockRows = maxRowsByCore;
                }
                rowBlocks = CeilDiv(outerNum, blockRows);
                tilesPerRun = colChunk;
                totalTiles = colChunks * rowBlocks;
                tilingKey = GET_TPL_TILING_KEY(PRELUGRADUPDATE_TPL_SCH_MODE_3);
            } else {
                const int64_t alignInner = CeilAlign(innerNum, alignElems);
                blockRows = ubFactor / alignInner;
                if (blockRows < 1) {
                    blockRows = 1;
                }
                if (blockRows > MAX_BLOCK_COUNT) {
                    blockRows = MAX_BLOCK_COUNT;
                }
                if (blockRows > outerNum) {
                    blockRows = outerNum;
                }
                if (blockRows < 1) {
                    blockRows = 1;
                }
                if (weightMode == PRELU_WEIGHT_ROW) {
                    blockRows = 1;
                }
                rowBlocks = CeilDiv(outerNum, blockRows);
                totalTiles = channelNum * rowBlocks;
                tilingKey = GET_TPL_TILING_KEY(PRELUGRADUPDATE_TPL_SCH_MODE_3);
            }
        }

        usedCoreNum = (totalTiles < coreNum) ? totalTiles : coreNum;
        if (usedCoreNum < 1) {
            usedCoreNum = 1;
        }
        perCoreTiles = CeilDiv(totalTiles, usedCoreNum);
    }

    tiling->totalNum = totalNum;
    tiling->outerNum = outerNum;
    tiling->channelNum = channelNum;
    tiling->innerNum = innerNum;
    tiling->ubFactor = ubFactor;
    tiling->blockRows = blockRows;
    tiling->totalTiles = totalTiles;
    tiling->perCoreTiles = perCoreTiles;
    tiling->rowBlocks = rowBlocks;
    tiling->tilesPerRun = tilesPerRun;
    tiling->mode = mode;
    tiling->weightMode = weightMode;
    tiling->usedCoreNum = static_cast<int32_t>(usedCoreNum);
    tiling->alignedPeriod = alignedPeriod;

    context->SetBlockDim(static_cast<uint32_t>(usedCoreNum));
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForPReluGradUpdate([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct PReluGradUpdateCompileInfo {};

IMPL_OP_OPTILING(PReluGradUpdate).Tiling(PReluGradUpdateTilingFunc).TilingParse<PReluGradUpdateCompileInfo>(TilingParseForPReluGradUpdate);

} // namespace optiling
