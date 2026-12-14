/*!
 * \file quant_update_scatter_tiling.cpp
 * \brief QuantUpdateScatter host tiling (V2: 3-tier MICRO / FUSED_UB / GENERAL routing).
 */
#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/quant_update_scatter_tiling_data.h"
#include "../op_kernel/quant_update_scatter_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t QUS_COL_TILE_MAX = 1024;
constexpr int64_t QUS_MICRO_MAX_COLS = 1024;
constexpr int64_t QUS_MICRO_MAX_VAR_BYTES = 16384;     // 16 KB varUb
constexpr int64_t QUS_MICRO_MAX_UPD_ELEMS = 4096;      // 8 KB updRaw / 16 KB f32Buf
constexpr int64_t QUS_MICRO_MAX_UPD_ROWS = 255;        // single uint8_t vdiv/vadd repeat

constexpr int64_t QUS_FUSED_MAX_COLS = 4096;           // 16 KB scaleF32 + 16 KB zpF32
constexpr int64_t QUS_FUSED_MAX_CORE_VAR_BYTES = 65536;// 64 KB varUb per core (up to 2.56 MB on 40 cores)
constexpr int64_t QUS_FUSED_BYTES_PER_CORE = 12288;    // compute+DMA weighted adaptive core target

constexpr int64_t QUS_GEN_BYTES_PER_CORE = 16384;      // adaptive core target for GENERAL
constexpr int64_t QUS_COPY_SLOT_MAX = 81920;           // 80 KB x 2 = 160 KB <= 192 KB UB

static inline int64_t AlignUpI64(int64_t v, int64_t a)
{
    return ((v + a - 1) / a) * a;
}

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    ubSize = 196608U;
    coreNum = 40;
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    if (platformInfoPtr == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    const int64_t aivNum = ascendcPlatform.GetCoreNumAiv();
    if (aivNum > 0) {
        coreNum = aivNum;
    }
    uint64_t memSize = 0U;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, memSize);
    if (memSize > 0U) {
        ubSize = memSize;
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    if (currentWorkspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    currentWorkspace[0] = WS_SYS_SIZE;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus QuantUpdateScatterTilingFunc(gert::TilingContext* context)
{
    uint64_t ubSize = 196608U;
    int64_t coreNum = 40;
    (void)GetPlatformInfo(context, ubSize, coreNum);
    (void)GetWorkspaceSize(context);
    if (coreNum <= 0) {
        coreNum = 1;
    }
    if (coreNum > 255) {
        coreNum = 255;
    }

    int64_t cols = 0;
    int64_t rowsPerGroup = 0;
    int64_t kRows = 0;
    int64_t innerProd = 1;
    int64_t groupsTotal = 0;
    int64_t validP = 0;

    auto varShapePtr = context->GetInputShape(0);
    auto updShapePtr = context->GetInputShape(2);
    if (varShapePtr != nullptr && updShapePtr != nullptr) {
        const gert::Shape& varShape = varShapePtr->GetStorageShape();
        const gert::Shape& updShape = updShapePtr->GetStorageShape();
        const int64_t varDimNum = static_cast<int64_t>(varShape.GetDimNum());
        const int64_t updDimNum = static_cast<int64_t>(updShape.GetDimNum());
        if (varDimNum >= 2 && updDimNum == varDimNum) {
            cols = varShape.GetDim(varDimNum - 1);
            rowsPerGroup = varShape.GetDim(varDimNum - 2);
            kRows = updShape.GetDim(updDimNum - 2);
            int64_t idxLen = 0;
            auto idxShapePtr = context->GetInputShape(1);
            if (idxShapePtr != nullptr) {
                idxLen = idxShapePtr->GetStorageShape().GetShapeSize();
            }
            if (varDimNum == 2) {
                innerProd = 1;
                groupsTotal = 1;
                validP = (idxLen > 0) ? 1 : 0;
            } else {
                const int64_t varDim0 = varShape.GetDim(0);
                const int64_t updDim0 = updShape.GetDim(0);
                for (int64_t i = 1; i < varDimNum - 2; ++i) {
                    innerProd *= varShape.GetDim(i);
                }
                if (innerProd <= 0) {
                    innerProd = 1;
                }
                groupsTotal = varDim0 * innerProd;
                validP = idxLen;
                if (updDim0 < validP) {
                    validP = updDim0;
                }
                if (varDim0 < validP) {
                    validP = varDim0;
                }
            }
        }
    }

    if (cols <= 0 || rowsPerGroup <= 0 || groupsTotal <= 0 || kRows < 0 || validP < 0) {
        cols = 0;
        rowsPerGroup = 0;
        kRows = 0;
        innerProd = 1;
        groupsTotal = 0;
        validP = 0;
    }

    bool hasZeroPoint = false;
    auto zpShapePtr = context->GetInputShape(4);
    if (zpShapePtr != nullptr) {
        hasZeroPoint = (zpShapePtr->GetStorageShape().GetShapeSize() > 0);
    }

    // Attr order in def.cpp: 0=reduce, 1=axis, 2=quant_axis, 3=reciprocal_scale
    bool reciprocalScale = false;
    auto attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const bool* rp = attrs->GetAttrPointer<bool>(3);
        if (rp != nullptr) {
            reciprocalScale = *rp;
        }
    }

    const int64_t rowsTotal = groupsTotal * rowsPerGroup;
    const int64_t totalVarBytes = rowsTotal * cols;
    const int64_t colsAl32 = (cols > 0) ? AlignUpI64(cols, 32) : 32;
    const int64_t colTileElems = (cols > 0 && cols <= QUS_COL_TILE_MAX) ? colsAl32 : QUS_COL_TILE_MAX;
    const int64_t totalUpdRows = validP * innerProd * kRows;
    const int64_t totalUpdElems = totalUpdRows * cols;

    // Copy slot size for GENERAL ping-pong DMA
    const int64_t ubCap = (ubSize > 8192U) ? static_cast<int64_t>(ubSize - 4096U) : 192512;
    int64_t copySlotBytes = (ubCap / 2) & ~static_cast<int64_t>(255);
    if (copySlotBytes > QUS_COPY_SLOT_MAX) {
        copySlotBytes = QUS_COPY_SLOT_MAX;
    }
    if (copySlotBytes < 4096) {
        copySlotBytes = 4096;
    }

    const bool isEmpty = (rowsTotal == 0 || cols == 0);
    const bool colsIsAl32 = (cols > 0) && ((cols & 31) == 0);
    const bool fastAttrs = !isEmpty && colsIsAl32 && hasZeroPoint && !reciprocalScale &&
                           (kRows > 0) && (validP > 0);

    uint32_t schMode = QUS_TPL_GENERAL;
    int64_t blockDim = 1;
    uint32_t groupsBaseOut = 0U;
    uint32_t groupsRemOut = 0U;

    int64_t idxElemBytes = 4;
    auto idxDesc = context->GetInputDesc(1);
    if (idxDesc != nullptr && idxDesc->GetDataType() == ge::DT_INT64) {
        idxElemBytes = 8;
    }
    const int64_t varDim0Val = (innerProd > 0) ? (groupsTotal / innerProd) : 0;
    const bool stride2dOk = (innerProd == 1) || ((rowsPerGroup * cols) <= 8160 && (kRows * cols) <= 4080);
    const bool fitsMicro = fastAttrs && stride2dOk &&
                           (cols <= QUS_MICRO_MAX_COLS) &&
                           (totalVarBytes <= QUS_MICRO_MAX_VAR_BYTES) &&
                           (totalUpdElems <= QUS_MICRO_MAX_UPD_ELEMS) &&
                           (totalUpdRows <= QUS_MICRO_MAX_UPD_ROWS);

    if (fitsMicro) {
        const bool canParP = (varDim0Val >= 2) && (validP >= 2);
        const bool canParH = (varDim0Val == 1) && (validP == 1) && (innerProd >= 2);
        const bool heavyWork = (cols > 64)
                                   ? ((totalUpdElems >= 1024) ||
                                      (totalVarBytes >= 12288 && totalUpdElems >= 512))
                                   : (totalUpdElems >= 2048);
        const bool manyIdx = (validP >= 24);
        const bool parByP = canParP && (manyIdx || heavyWork);
        const bool parByH = canParH && heavyWork;
        const bool parByRow = (varDim0Val == 1) && (validP == 1) && (innerProd == 1) &&
                              (rowsPerGroup >= 4) &&
                              ((cols > 64)
                                   ? ((totalUpdElems >= 1536 && kRows >= 2) ||
                                      (totalVarBytes >= 12288 && totalUpdElems >= 1024))
                                   : (totalUpdElems >= 2048 && kRows >= 2));
        if (parByP || parByH) {
            const int64_t partDim = parByP ? varDim0Val : innerProd;
            int64_t wantC = 1;
            if (parByP && manyIdx) {
                wantC = CeilDiv(validP, static_cast<int64_t>(16));
                if (wantC > 8) wantC = 8;
            }
            if (heavyWork) {
                int64_t cByUpd = (totalUpdElems >= 3072) ? 4 : 2;
                if (cByUpd > wantC) wantC = cByUpd;
            }
            if (wantC > partDim) wantC = partDim;
            if (wantC > coreNum) wantC = coreNum;
            if (wantC > 8) wantC = 8;
            const int64_t maxU = CeilDiv(partDim, wantC);
            int64_t optC = CeilDiv(partDim, maxU);
            if (optC >= 2) {
                schMode = QUS_TPL_MICRO_PAR;
                blockDim = optC;
                groupsBaseOut = static_cast<uint32_t>(partDim / blockDim);
                groupsRemOut = static_cast<uint32_t>(partDim % blockDim);
            }
        } else if (parByRow) {
            // Power-of-2 blockDim in {2, 4} so kernel uses 1-cycle shift+mask (zero UDIV!)
            int64_t wantC = 2;
            if ((totalUpdElems >= 3072) &&
                (totalVarBytes >= 12288 || kRows >= 4) &&
                coreNum >= 4 && rowsPerGroup >= 4) {
                wantC = 4;
            }
            if (wantC <= coreNum && wantC <= rowsPerGroup) {
                schMode = QUS_TPL_MICRO_ROWPAR;
                blockDim = wantC;
            }
        }
        if (schMode == QUS_TPL_GENERAL) {
            if (cols <= 64) {
                schMode = (validP == 1 && innerProd == 1) ? QUS_TPL_MICRO_C64_P1 : QUS_TPL_MICRO_C64;
            } else {
                schMode = QUS_TPL_MICRO_WIDE;
            }
            blockDim = 1;
        }
    } else if (fastAttrs && (cols <= QUS_FUSED_MAX_COLS) && (groupsTotal <= 0x7FFFFFFFLL)) {
        const int64_t groupVarBytes = rowsPerGroup * cols;
        const int64_t workBytes = totalVarBytes + totalUpdElems * 3 + groupsTotal * 64;
        int64_t wantCores = CeilDiv(workBytes, QUS_FUSED_BYTES_PER_CORE);
        if (wantCores > coreNum) {
            wantCores = coreNum;
        }
        if (wantCores < 1) {
            wantCores = 1;
        }

        // Mode 1A: Sub-group row slicing ONLY when 1 group > 64 KB, or few groups (<= 2) / heavy group (> 16K upd elems)
        // Avoids over-launching 16->32 cores on medium 4..16-group tensors!
        const int64_t groupUpdElems = kRows * cols;
        const bool needSubGroup = (groupVarBytes > QUS_FUSED_MAX_CORE_VAR_BYTES) ||
                                  (wantCores > groupsTotal && (groupsTotal <= 2 || groupUpdElems > 16384));
        if (needSubGroup && rowsPerGroup >= 2 && groupsTotal * 2 <= coreNum) {
            const int64_t maxSubByCores = coreNum / groupsTotal;
            int64_t minSubByUb = 1;
            if (groupVarBytes > QUS_FUSED_MAX_CORE_VAR_BYTES) {
                const int64_t maxRowsPerCore = QUS_FUSED_MAX_CORE_VAR_BYTES / cols;
                minSubByUb = (maxRowsPerCore > 0) ? CeilDiv(rowsPerGroup, maxRowsPerCore) : (rowsPerGroup + 1);
            }
            if (minSubByUb <= maxSubByCores && minSubByUb <= rowsPerGroup) {
                int64_t wantSub = CeilDiv(wantCores, groupsTotal);
                if (wantSub < minSubByUb) {
                    wantSub = minSubByUb;
                }
                if (wantSub > maxSubByCores) {
                    wantSub = maxSubByCores;
                }
                if (wantSub > rowsPerGroup) {
                    wantSub = rowsPerGroup;
                }
                const int64_t maxR = CeilDiv(rowsPerGroup, wantSub);
                int64_t optSub = CeilDiv(rowsPerGroup, maxR);
                if (optSub < minSubByUb) {
                    optSub = minSubByUb;
                }
                const int64_t peakRows = CeilDiv(rowsPerGroup, optSub);
                if (optSub >= 2 && peakRows * cols <= QUS_FUSED_MAX_CORE_VAR_BYTES &&
                    groupsTotal * optSub <= coreNum) {
                    schMode = QUS_TPL_FUSED_UB_AL32;
                    blockDim = groupsTotal * optSub;
                    groupsBaseOut = 0U; // signals sub-group mode!
                    groupsRemOut = static_cast<uint32_t>(optSub);
                }
            }
        }

        // Mode 1B: Standard whole-group partitioning (1..40 cores, <= 64 KB var/core)
        if (schMode == QUS_TPL_GENERAL && groupVarBytes > 0 && groupVarBytes <= QUS_FUSED_MAX_CORE_VAR_BYTES) {
            const int64_t maxGroupsPerCore = QUS_FUSED_MAX_CORE_VAR_BYTES / groupVarBytes;
            const int64_t minCores = CeilDiv(groupsTotal, maxGroupsPerCore);
            if (minCores <= coreNum) {
                int64_t gWant = wantCores;
                if (gWant < minCores) {
                    gWant = minCores;
                }
                if (gWant > groupsTotal) {
                    gWant = groupsTotal;
                }
                const int64_t maxG = CeilDiv(groupsTotal, gWant);
                int64_t optCores = CeilDiv(groupsTotal, maxG);
                if (optCores < minCores) {
                    optCores = minCores;
                }
                const int64_t maxAssignedGroups = CeilDiv(groupsTotal, optCores);
                if (maxAssignedGroups * groupVarBytes <= QUS_FUSED_MAX_CORE_VAR_BYTES) {
                    schMode = QUS_TPL_FUSED_UB_AL32;
                    blockDim = optCores;
                    groupsBaseOut = static_cast<uint32_t>(groupsTotal / blockDim);
                    groupsRemOut = static_cast<uint32_t>(groupsTotal % blockDim);
                }
            }
        }
    }

    if (schMode == QUS_TPL_GENERAL) {
        if (isEmpty) {
            blockDim = 1;
        } else {
            const int64_t workBytes = totalVarBytes + totalUpdElems * 2;
            int64_t wantCores = CeilDiv(workBytes, QUS_GEN_BYTES_PER_CORE);
            if (wantCores < 1) {
                wantCores = 1;
            }
            blockDim = (wantCores < coreNum) ? wantCores : coreNum;
            if (rowsTotal < blockDim) {
                blockDim = rowsTotal;
            }
            if (blockDim < 1) {
                blockDim = 1;
            }
        }
    }

    QuantUpdateScatterTilingData* tiling = context->GetTilingData<QuantUpdateScatterTilingData>();
    if (tiling == nullptr) {
        return ge::GRAPH_SUCCESS;
    }

    uint32_t meta0 = (static_cast<uint32_t>(blockDim) & 0xFFU) << 8;
    if (hasZeroPoint) {
        meta0 |= QUS_FLAG_HAS_ZP;
    }
    if (reciprocalScale) {
        meta0 |= QUS_FLAG_RECIP_SCALE;
    }
    if (colsIsAl32) {
        meta0 |= QUS_FLAG_COLS_AL32;
    }
    if (!isEmpty && kRows == rowsPerGroup && (validP * innerProd == groupsTotal)) {
        meta0 |= QUS_FLAG_EXACT_FULL;
    }

    tiling->meta0 = meta0;
    tiling->cols32 = static_cast<uint32_t>(cols);
    tiling->rowsPerGroup32 = static_cast<uint32_t>(rowsPerGroup);
    tiling->kRows32 = static_cast<uint32_t>(kRows);
    tiling->innerProd32 = static_cast<uint32_t>(innerProd);
    tiling->validP32 = static_cast<uint32_t>(validP);
    tiling->totalVarBlks32 = static_cast<uint32_t>(totalVarBytes >> 5);
    tiling->totalUpdRows32 = static_cast<uint32_t>(totalUpdRows);

    if (schMode == QUS_TPL_MICRO_C64_P1) {
        // Bytes 0..31 ONLY: zero L1D Cache-Line-1 miss!
        tiling->meta0 = static_cast<uint32_t>(totalUpdElems >> 4);
        tiling->groupsTotal32 = 0U;
        tiling->colTileElems = 0U;
        tiling->groupsBase32 = 0U;
        tiling->groupsRem32 = 0U;
        tiling->rowsTotal = 0;
        tiling->rowsBase = 0;
    } else if (schMode == QUS_TPL_MICRO_C64 || schMode == QUS_TPL_MICRO_WIDE) {
        // Bytes 0..27 ONLY: ALL parameters packed in first 32B half-line (ZERO L1D miss!)
        const uint32_t updBlks = static_cast<uint32_t>(totalUpdElems >> 4);
        const uint32_t varBlks = static_cast<uint32_t>(totalVarBytes >> 5);
        const uint32_t pSrcStep = static_cast<uint32_t>(innerProd * kRows * cols);
        const uint32_t pDstStep = static_cast<uint32_t>(innerProd * rowsPerGroup * cols);
        const uint32_t dstRep = (innerProd > 1) ? static_cast<uint32_t>((rowsPerGroup * cols) >> 5) : 4U;
        const uint32_t srcRep = (innerProd > 1) ? static_cast<uint32_t>((kRows * cols) >> 4) : 8U;
        tiling->meta0 = updBlks | (varBlks << 16);
        tiling->cols32 = static_cast<uint32_t>(cols);
        tiling->rowsPerGroup32 = static_cast<uint32_t>(rowsPerGroup);
        tiling->kRows32 = static_cast<uint32_t>(kRows) |
                          (static_cast<uint32_t>(innerProd) << 8) |
                          (static_cast<uint32_t>(validP) << 16) |
                          (static_cast<uint32_t>(totalUpdRows) << 24);
        tiling->innerProd32 = pSrcStep | (pDstStep << 16);
        tiling->validP32 = dstRep | (srcRep << 8);
        if (schMode == QUS_TPL_MICRO_WIDE) {
            const uint32_t fullChunks = static_cast<uint32_t>(cols >> 6);
            const bool rowOuter = (static_cast<uint32_t>(totalUpdRows) <= fullChunks);
            const uint32_t outerN = rowOuter ? static_cast<uint32_t>(totalUpdRows) : fullChunks;
            const uint32_t vRep = rowOuter ? fullChunks : static_cast<uint32_t>(totalUpdRows);
            const uint32_t bStride = rowOuter ? 8U : static_cast<uint32_t>(cols >> 3);
            const uint32_t qStride = rowOuter ? 8U : 0U;
            tiling->totalVarBlks32 = outerN | (vRep << 8) | (bStride << 16) | (qStride << 24);
        }
        tiling->totalUpdRows32 = 0U;
        tiling->groupsTotal32 = 0U;
        tiling->colTileElems = 0U;
        tiling->groupsBase32 = 0U;
        tiling->groupsRem32 = 0U;
        tiling->rowsTotal = 0;
        tiling->rowsBase = 0;
    } else if (schMode == QUS_TPL_MICRO_PAR) {
        // Bytes 0..31 ONLY: ALL RunMicroPar parameters in first 32B half-line (ZERO L1D miss!)
        const uint32_t gVarB = static_cast<uint32_t>(rowsPerGroup * cols);
        const uint32_t sStep = static_cast<uint32_t>(kRows * cols);
        const uint32_t pSrcS = static_cast<uint32_t>(innerProd * kRows * cols);
        const uint32_t pDstS = static_cast<uint32_t>(innerProd * rowsPerGroup * cols);
        const uint32_t dRep = (innerProd > 1) ? (gVarB >> 5) : 4U;
        const uint32_t sRep = (innerProd > 1) ? (sStep >> 4) : 8U;
        const uint32_t totalActiveG = static_cast<uint32_t>(validP * innerProd);
        tiling->meta0 = meta0;
        tiling->cols32 = static_cast<uint32_t>(cols);
        tiling->rowsPerGroup32 = static_cast<uint32_t>(rowsPerGroup);
        tiling->kRows32 = static_cast<uint32_t>(kRows) |
                          (static_cast<uint32_t>(innerProd) << 8) |
                          (static_cast<uint32_t>(validP) << 16) |
                          (totalActiveG << 24);
        tiling->innerProd32 = gVarB | (sStep << 16);
        tiling->validP32 = pSrcS | (pDstS << 16);
        tiling->totalVarBlks32 = dRep | (sRep << 8);
        tiling->totalUpdRows32 = groupsBaseOut | (groupsRemOut << 16);
        tiling->groupsTotal32 = 0U;
        tiling->colTileElems = 0U;
        tiling->groupsBase32 = 0U;
        tiling->groupsRem32 = 0U;
        tiling->rowsTotal = 0;
        tiling->rowsBase = 0;
    } else {
        tiling->groupsTotal32 = static_cast<uint32_t>(groupsTotal);
        tiling->colTileElems = static_cast<uint32_t>(colTileElems);
        tiling->groupsBase32 = groupsBaseOut;
        tiling->groupsRem32 = groupsRemOut;
        tiling->rowsTotal = rowsTotal;
        tiling->rowsBase = (blockDim > 0) ? (rowsTotal / blockDim) : 0;
    }
    tiling->rowsRem = (blockDim > 0) ? (rowsTotal % blockDim) : 0;
    tiling->copySlotBytes = copySlotBytes;

    context->SetBlockDim(static_cast<uint32_t>(blockDim));
    context->SetTilingKey(GET_TPL_TILING_KEY(static_cast<uint64_t>(schMode)));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForQuantUpdateScatter([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct QuantUpdateScatterCompileInfo {};

IMPL_OP_OPTILING(QuantUpdateScatter)
    .Tiling(QuantUpdateScatterTilingFunc)
    .TilingParse<QuantUpdateScatterCompileInfo>(TilingParseForQuantUpdateScatter);

} // namespace optiling
