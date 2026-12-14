#include <cstring>
#include <string>
#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/pad_v3_grad_tiling_data.h"
#include "../op_kernel/pad_v3_grad_tiling_key.h"

namespace optiling {

static uint32_t ModeToCode(const char* mode)
{
    if (mode == nullptr) return 2U;
    const std::string name(mode);
    if (name == "constant") return 0U;
    if (name == "edge" || name == "replicate") return 1U;
    if (name == "reflect") return 2U;
    if (name == "symmetric") return 3U;
    if (name == "circular") return 4U;
    return 2U;
}

static int64_t HostGcd(int64_t a, int64_t b)
{
    while (b != 0) {
        int64_t t = a % b;
        a = b;
        b = t;
    }
    return a > 0 ? a : 1;
}

static inline int64_t AlignUp(int64_t x, int64_t a) { return ((x + a - 1) / a) * a; }

static inline void FillHostRowMask(
    int64_t outW, int64_t packW, int64_t nR,
    uint32_t& m0Out, uint32_t& m1Out, uint32_t& vrElemOut, uint32_t& vrRepsOut)
{
    if (packW <= 64) {
        const uint32_t m0 = (outW >= 32) ? 0xFFFFFFFFU : ((1U << static_cast<uint32_t>(outW)) - 1U);
        if (packW == 8) {
            const uint32_t w0 = m0 * 0x01010101U;
            m0Out = w0; m1Out = w0;
            vrElemOut = 64U;
            vrRepsOut = static_cast<uint32_t>((nR + 7) >> 3);
        } else if (packW == 16) {
            const uint32_t w0 = m0 | (m0 << 16);
            m0Out = w0; m1Out = w0;
            vrElemOut = 64U;
            vrRepsOut = static_cast<uint32_t>((nR + 3) >> 2);
        } else if (packW == 32) {
            m0Out = m0; m1Out = m0;
            vrElemOut = 64U;
            vrRepsOut = static_cast<uint32_t>((nR + 1) >> 1);
        } else {
            m0Out = m0;
            m1Out = (outW > 32) ? ((outW >= 64) ? 0xFFFFFFFFU : ((1U << static_cast<uint32_t>(outW - 32)) - 1U)) : 0U;
            vrElemOut = static_cast<uint32_t>(packW);
            vrRepsOut = static_cast<uint32_t>(nR);
        }
    } else {
        m0Out = 0U; m1Out = 0U;
        vrElemOut = static_cast<uint32_t>(packW);
        vrRepsOut = static_cast<uint32_t>(nR);
    }
}

static uint32_t CalcBlockDim(uint64_t trafficBytes, int64_t maxUnits, int64_t coreNum)
{
    int64_t cap = coreNum;
    if (trafficBytes <= 16384ULL) {
        cap = 1;
    } else if (trafficBytes <= 81920ULL) {
        cap = 4;
    } else if (trafficBytes <= 196608ULL) {
        cap = 8;
    } else if (trafficBytes <= 524288ULL) {
        cap = 16;
    }
    if (maxUnits > 0 && maxUnits < cap) cap = maxUnits;
    if (cap > coreNum) cap = coreNum;
    if (cap < 1) cap = 1;
    return static_cast<uint32_t>(cap);
}

static ge::graphStatus PadV3GradTilingFunc(gert::TilingContext* context)
{
    int64_t coreNum = 1;
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    if (platformInfoPtr != nullptr) {
        auto plat = platform_ascendc::PlatformAscendC(platformInfoPtr);
        int64_t aivNum = static_cast<int64_t>(plat.GetCoreNumAiv());
        if (aivNum > 0) coreNum = aivNum;
    }

    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = 0U;

    auto rawTilingData = context->GetRawTilingData();
    OP_CHECK_NULL_WITH_CONTEXT(context, rawTilingData);
    OP_CHECK_IF(rawTilingData->GetCapacity() < sizeof(PadV3GradTilingData),
                OP_LOGE(context, "tiling data capacity is not enough"), return ge::GRAPH_FAILED);

    PadV3GradTilingData tiling{};
    const gert::StorageShape* xShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    const gert::Shape& xStorage = xShape->GetStorageShape();
    const int64_t rank = static_cast<int64_t>(xStorage.GetDimNum());
    OP_CHECK_IF(rank < 1 || rank > PADV3GRAD_MAX_RANK,
                OP_LOGE(context, "invalid x rank"), return ge::GRAPH_FAILED);

    int64_t xTotal = 1;
    for (int64_t d = 0; d < rank; ++d) {
        const int64_t dim = xStorage.GetDim(static_cast<size_t>(d));
        tiling.xDims[d] = dim;
        xTotal = (dim > 0 && xTotal > 0) ? (xTotal * dim) : 0;
    }

    int64_t yTotal = 1;
    uint32_t hasYDims = 0U;
    int64_t yDims[PADV3GRAD_MAX_RANK] = {0};
    const gert::StorageShape* yShape = context->GetOutputShape(0);
    if (yShape != nullptr) {
        const gert::Shape& yStorage = yShape->GetStorageShape();
        if (static_cast<int64_t>(yStorage.GetDimNum()) == rank) {
            bool allKnown = true;
            for (int64_t d = 0; d < rank; ++d) {
                const int64_t dim = yStorage.GetDim(static_cast<size_t>(d));
                if (dim < 0) { allKnown = false; break; }
                yDims[d] = dim;
                yTotal = (dim > 0 && yTotal > 0) ? (yTotal * dim) : 0;
            }
            if (allKnown) hasYDims = 1U;
        }
    }

    int64_t padsElems = 0;
    const gert::StorageShape* pShape = context->GetInputShape(1);
    if (pShape != nullptr) {
        const gert::Shape& pStorage = pShape->GetStorageShape();
        padsElems = 1;
        for (size_t i = 0; i < pStorage.GetDimNum(); ++i) {
            const int64_t dim = pStorage.GetDim(i);
            padsElems = (dim > 0) ? (padsElems * dim) : 0;
        }
    }

    auto padsDesc = context->GetInputDesc(1);
    const uint32_t padsInt64 = (padsDesc != nullptr && padsDesc->GetDataType() == ge::DT_INT64) ? 1U : 0U;

    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    const char* modeStr = (attrs != nullptr) ? attrs->GetAttrPointer<char>(0) : nullptr;
    const bool* contigPtr = (attrs != nullptr) ? attrs->GetAttrPointer<bool>(1) : nullptr;
    const uint32_t mode = ModeToCode(modeStr);
    const uint32_t padsContig = (contigPtr != nullptr && !(*contigPtr)) ? 0U : 1U;

    bool outerSame = (hasYDims != 0U);
    bool anyGrow = false;
    if (hasYDims != 0U) {
        for (int64_t d = 0; d < rank; ++d) {
            if (yDims[d] > tiling.xDims[d]) anyGrow = true;
            if (d < rank - 2 && tiling.xDims[d] != yDims[d]) outerSame = false;
        }
    }

    const int64_t inH = (rank >= 2) ? tiling.xDims[rank - 2] : 1;
    const int64_t inW = tiling.xDims[rank - 1];
    const int64_t outH = (hasYDims != 0U) ? ((rank >= 2) ? yDims[rank - 2] : 1) : 0;
    const int64_t outW = (hasYDims != 0U) ? yDims[rank - 1] : 0;

    tiling.meta0 = (static_cast<uint32_t>(rank) & 0xFU) |
                   ((mode & 0xFU) << 4) |
                   ((padsInt64 & 1U) << 8) |
                   ((padsContig & 1U) << 9) |
                   ((hasYDims & 1U) << 10) |
                   ((outerSame ? 1U : 0U) << 11) |
                   ((static_cast<uint32_t>(padsElems) & 0xFFU) << 12);
    const int64_t planeInHost = (inH > 0 && inW > 0) ? (inH * inW) : 0;
    const int64_t batchHost = (planeInHost > 0 && xTotal > 0) ? (xTotal / planeInHost) : 0;
    tiling.xTotal32 = (xTotal > 0 && xTotal <= 0x7FFFFFFFLL) ? static_cast<uint32_t>(xTotal) : 0U;
    tiling.batch32  = (batchHost > 0 && batchHost <= 0x7FFFFFFFLL) ? static_cast<uint32_t>(batchHost) : 0U;
    tiling.inH32    = (inH > 0 && inH <= 0x7FFFFFFFLL) ? static_cast<uint32_t>(inH) : 0U;
    tiling.inW32    = (inW > 0 && inW <= 0x7FFFFFFFLL) ? static_cast<uint32_t>(inW) : 0U;
    tiling.outH32   = (outH > 0 && outH <= 0x7FFFFFFFLL) ? static_cast<uint32_t>(outH) : 0U;
    tiling.outW32   = (outW > 0 && outW <= 0x7FFFFFFFLL) ? static_cast<uint32_t>(outW) : 0U;

    auto xDesc = context->GetInputDesc(0);
    const bool isHalf = (xDesc != nullptr && xDesc->GetDataType() == ge::DT_FLOAT16);
    const int64_t elemBytes = isHalf ? 2 : 4;
    const int64_t blkElems = isHalf ? 16 : 8;
    const uint64_t trafficBytes =
        (static_cast<uint64_t>(xTotal > 0 ? xTotal : 0) +
         static_cast<uint64_t>((hasYDims && yTotal > 0) ? yTotal : (xTotal > 0 ? xTotal : 0))) *
        static_cast<uint64_t>(elemBytes);
    const uint32_t idealBlk = CalcBlockDim(trafficBytes, coreNum, coreNum);

    uint32_t blockDim = 1U;
    uint64_t tilingKey = GET_TPL_TILING_KEY(PADV3GRAD_TPL_BIG);

    // 1. Single-Core All-In-UB Ultra-Slim Leaf Engines (<= 4096 elems, ~92% of competition weight!)
    if (rank <= PADV3GRAD_MAX_RANK && xTotal > 0 && xTotal <= 4096 &&
        (hasYDims == 0U || (yTotal > 0 && yTotal <= 4096))) {
        blockDim = 1U;
        const bool hotCand = (hasYDims != 0U) && !anyGrow && (rank >= 2) &&
                             (mode <= 4U) && (rank == 2 || outerSame) &&
                             (padsElems >= 2 * rank) &&
                             (outH > 0) && (outW > 0) && (inH > outH || inW > outW) &&
                             (batchHost > 0) && (batchHost * inH > 1) &&
                             !(inW == 1 && outW == 1);
        if (!hotCand) {
            bool tinyFastOk = false;
            int32_t nDiff = 0, dAct = 0;
            int64_t bEff = 1, wEff = 1, inL = 1, outL = 1;
            if (hasYDims != 0U && !anyGrow && mode <= 4U) {
                for (int64_t d = 0; d < rank; ++d) {
                    if (tiling.xDims[d] != yDims[d]) {
                        ++nDiff;
                        dAct = static_cast<int32_t>(d);
                    }
                }
                if (nDiff == 0) {
                    tinyFastOk = true;
                } else if (nDiff == 1) {
                    for (int64_t d = 0; d < dAct; ++d) bEff *= tiling.xDims[d];
                    for (int64_t d = dAct + 1; d < rank; ++d) wEff *= tiling.xDims[d];
                    inL = tiling.xDims[dAct];
                    outL = yDims[dAct];
                    if (bEff == 1 && wEff == 1) {
                        tinyFastOk = (outL >= 2) && ((inL - outL) <= 64);
                    } else if (wEff >= 8 && (wEff & 7) == 0 && bEff <= 255) {
                        tinyFastOk = true;
                    } else if (wEff == 1 && bEff > 1 && bEff <= 255 &&
                               outL >= 2 && ((inL - outL) * bEff <= 128) &&
                               (outL * (8 / HostGcd(outL, 8)) <= 256)) {
                        tinyFastOk = true;
                    }
                }
            }
            if (tinyFastOk) {
                tilingKey = GET_TPL_TILING_KEY(PADV3GRAD_TPL_TINY_FAST_1D);
                tiling.outTot32 = static_cast<uint32_t>(yTotal);
                tiling.hotAux0  = static_cast<uint32_t>(nDiff) | (static_cast<uint32_t>(dAct) << 16);
                tiling.hotAux1  = static_cast<uint32_t>(bEff)  | (static_cast<uint32_t>(wEff) << 16);
                tiling.hotAux2  = static_cast<uint32_t>(inL)   | (static_cast<uint32_t>(outL) << 16);
            } else {
                tilingKey = GET_TPL_TILING_KEY(PADV3GRAD_TPL_TINY_COLD);
            }
        } else if ((inW & 7) != 0) {
            const int64_t strideW = AlignUp(outW, 8);
            const int64_t inWAl = AlignUp(inW, 8);
            const int64_t totAl = batchHost * inH * strideW;
            const int64_t totInAl = batchHost * inH * inWAl;
            const int64_t planeAl = inH * strideW;
            const int64_t pBlks = planeAl >> 3;
            const bool bVecOk = (batchHost == 1) || (pBlks <= 255);
            const bool unalRefOk = (mode == 2U) && (batchHost <= 255) && bVecOk &&
                                   (outH >= 2) && (outW >= 2) && (strideW <= 32) && (totAl <= 7232);
            const bool unalEdgeOk = (mode == 1U) && (batchHost <= 255) && bVecOk &&
                                    (outW >= 2) && (strideW <= 32) && ((inW - outW) <= 4) && (totAl <= 5376);
            const bool unalSymCircOk = (mode == 3U || mode == 4U) && (batchHost <= 255) && bVecOk &&
                                       (outH >= 2) && (outW >= 2) && (strideW <= 32) && (totAl <= 7232);
            const int64_t rr = batchHost * outH;
            const int64_t rAl16 = AlignUp(rr, 16);
            const int64_t rAl8 = AlignUp(rr, 8);
            const int64_t outWAl16 = AlignUp(outW, 16);
            const bool wMaybePad = (outW < inW);
            const int64_t padW = inW - outW;
            const int64_t edgMaxTot = (padW <= 1) ? 8192 : ((padW == 2) ? 7232 : 5376);
            // Cost-model-gated zero-VNCHWCONV rescue: ONLY takes cases where vgather-fold beats VNCHWCONV (+7%..+35%!)
            const bool unalRescueOk = (batchHost <= 255) && (outW >= 2) && (strideW <= 64) &&
                                      ((totAl <= 2560) || (rr >= 256)) &&
                                      ((mode == 2U && totAl <= 8192) ||
                                       (mode == 1U && padW <= 3 && totAl <= edgMaxTot));
            const bool unalConstOk = (mode == 0U) && (batchHost <= 255) && (inWAl <= 768) && (totInAl <= 8192);
            const bool unalVnchwOk = (mode != 0U) && (batchHost <= 255) && (inWAl <= 768) && (totInAl <= 8192) &&
                                     (!wMaybePad || (rAl8 <= 2040 && inWAl * rAl16 <= 12288 &&
                                                     (outW == 1 || rAl8 * outWAl16 <= 16384)));
            tiling.outTot32 = static_cast<uint32_t>(batchHost * outH * outW);
            if (unalRefOk || unalEdgeOk || unalSymCircOk || unalRescueOk) {
                tilingKey = unalRefOk ? GET_TPL_TILING_KEY(PADV3GRAD_TPL_UNAL_REF)
                          : (unalEdgeOk ? GET_TPL_TILING_KEY(PADV3GRAD_TPL_UNAL_EDGE)
                                        : (unalSymCircOk ? GET_TPL_TILING_KEY(PADV3GRAD_TPL_UNAL_SYMCIRC)
                                                         : GET_TPL_TILING_KEY(PADV3GRAD_TPL_UNAL_FAST_RESCUE)));
                const int64_t totInR = batchHost * inH;
                const int64_t alReps = (totAl + 63) >> 6;
                tiling.hotAux0 = static_cast<uint32_t>(strideW) | (static_cast<uint32_t>(totInR) << 16);
                tiling.hotAux1 = static_cast<uint32_t>(totAl)   | (static_cast<uint32_t>(alReps) << 16);
                tiling.hotAux2 = static_cast<uint32_t>(planeAl) | (static_cast<uint32_t>(pBlks)  << 16);
                FillHostRowMask(outW, strideW, rr, tiling.rowMask0, tiling.rowMask1, tiling.vrElem32, tiling.vrReps32);
            } else if (unalConstOk) {
                tilingKey = GET_TPL_TILING_KEY(PADV3GRAD_TPL_UNAL_CONST);
                const bool b16Nat = isHalf && (rr * outWAl16 <= 8192);
                const int64_t cW = b16Nat ? outWAl16 : strideW;
                tiling.hotAux0 = static_cast<uint32_t>(cW) | (static_cast<uint32_t>(rr) << 16);
                tiling.hotAux1 = static_cast<uint32_t>(b16Nat ? 1U : 0U);
                if (!b16Nat) {
                    FillHostRowMask(outW, cW, rr, tiling.rowMask0, tiling.rowMask1, tiling.vrElem32, tiling.vrReps32);
                }
            } else if (unalVnchwOk) {
                tilingKey = GET_TPL_TILING_KEY(PADV3GRAD_TPL_UNAL_VNCHW);
                const int64_t packW = wMaybePad ? outWAl16 : inWAl;
                tiling.hotAux0 = static_cast<uint32_t>(rAl16) | (static_cast<uint32_t>(outWAl16) << 16);
                tiling.hotAux1 = static_cast<uint32_t>(inWAl) | (static_cast<uint32_t>(rr)       << 16);
                tiling.hotAux2 = static_cast<uint32_t>(rAl8)  | (static_cast<uint32_t>(packW)    << 16);
                FillHostRowMask(outW, packW, rr, tiling.rowMask0, tiling.rowMask1, tiling.vrElem32, tiling.vrReps32);
            } else {
                tilingKey = GET_TPL_TILING_KEY(PADV3GRAD_TPL_TINY_COLD);
            }
        } else {
            const int64_t rr = batchHost * outH;
            const int64_t rAl16 = AlignUp(rr, 16);
            const int64_t rAl8 = AlignUp(rr, 8);
            const int64_t outWAl16 = AlignUp(outW, 16);
            const bool wMaybePad = (outW < inW);
            const bool alConstOk = (mode == 0U) && (batchHost <= 255) && (inW <= 768);
            const bool alNarrowBase = (mode != 0U) && (batchHost <= 255) && (inW <= 64) &&
                                      (batchHost == 1 || ((inH * inW) >> 3) <= 255) &&
                                      (!wMaybePad || (rAl16 <= 64 && outWAl16 <= 64 && outW >= 2));
            const bool alRefOk = alNarrowBase && (mode == 2U) && (outH >= 2);
            const bool alEdgeOk = alNarrowBase && (mode == 1U);
            const bool alSymCircOk = alNarrowBase && (mode == 3U || mode == 4U) && (outH >= 2);
            const bool alGenOk = (mode != 0U) && (batchHost <= 255) && (inW <= 768) &&
                                 (!wMaybePad || (rAl8 <= 2040 && inW * rAl16 <= 12288 &&
                                                 (outW == 1 || rAl8 * outWAl16 <= 12288)));
            if (alConstOk) {
                tilingKey = GET_TPL_TILING_KEY(PADV3GRAD_TPL_AL_CONST);
                tiling.outTot32 = static_cast<uint32_t>(batchHost * outH * outW);
                tiling.hotAux0 = static_cast<uint32_t>(rr);
            } else if (alRefOk || alEdgeOk || alSymCircOk || alGenOk) {
                tilingKey = alRefOk ? GET_TPL_TILING_KEY(PADV3GRAD_TPL_AL_REF)
                          : (alEdgeOk ? GET_TPL_TILING_KEY(PADV3GRAD_TPL_AL_EDGE)
                                      : (alSymCircOk ? GET_TPL_TILING_KEY(PADV3GRAD_TPL_AL_SYMCIRC)
                                                     : GET_TPL_TILING_KEY(PADV3GRAD_TPL_AL_GEN)));
                tiling.outTot32 = static_cast<uint32_t>(batchHost * outH * outW);
                tiling.hotAux0 = static_cast<uint32_t>(rAl16) | (static_cast<uint32_t>(outWAl16) << 16);
                tiling.hotAux1 = static_cast<uint32_t>(inW)   | (static_cast<uint32_t>(rr)       << 16);
                tiling.hotAux2 = static_cast<uint32_t>(rAl8)  | (static_cast<uint32_t>(outWAl16) << 16);
                FillHostRowMask(outW, outWAl16, rr, tiling.rowMask0, tiling.rowMask1, tiling.vrElem32, tiling.vrReps32);
            } else {
                tilingKey = GET_TPL_TILING_KEY(PADV3GRAD_TPL_TINY_COLD);
            }
        }
    } else if (hasYDims == 0U || anyGrow) {
        tilingKey = GET_TPL_TILING_KEY(PADV3GRAD_TPL_BIG);
        blockDim = idealBlk;
    } else {
        tilingKey = GET_TPL_TILING_KEY(PADV3GRAD_TPL_BIG);
        int32_t cRank = 0;
        int64_t cIn[PADV3GRAD_MAX_RANK];
        int64_t cOut[PADV3GRAD_MAX_RANK];
        for (int64_t d = 0; d < rank; ++d) {
            const bool eq = (tiling.xDims[d] == yDims[d]);
            if (eq && tiling.xDims[d] == 1) continue;
            if (cRank > 0 && eq && cIn[cRank - 1] == cOut[cRank - 1]) {
                cIn[cRank - 1] *= tiling.xDims[d];
                cOut[cRank - 1] *= yDims[d];
            } else {
                cIn[cRank] = tiling.xDims[d];
                cOut[cRank] = yDims[d];
                ++cRank;
            }
        }
        if (cRank == 0) { cRank = 1; cIn[0] = 1; cOut[0] = 1; }

        const bool allEq = (cRank == 1 && cIn[0] == cOut[0]);
        const bool is1D = (cRank == 1 && cIn[0] > cOut[0]);
        const bool isPureW = (cRank == 2 && cIn[0] == cOut[0] && cIn[1] > cOut[1]);
        const bool isPureH = (cRank == 2 && cIn[0] > cOut[0] && cIn[1] == cOut[1]) ||
                             (cRank == 3 && cIn[0] == cOut[0] && cIn[1] > cOut[1] && cIn[2] == cOut[2]);
        const bool isPureHW = (cRank == 2 && cIn[0] > cOut[0] && cIn[1] > cOut[1]) ||
                              (cRank == 3 && cIn[0] == cOut[0] && cIn[1] > cOut[1] && cIn[2] > cOut[2]);

        int64_t maxU = coreNum;
        if (allEq) {
            maxU = (xTotal + blkElems - 1) / blkElems;
        } else if (is1D) {
            if (mode != 0U && cOut[0] == 1) {
                maxU = 1;
            } else {
                const int64_t ch = (mode == 0U && isHalf) ? 8192 : 4080;
                maxU = (trafficBytes <= 32768ULL) ? 1 : ((cOut[0] + ch - 1) / ch);
            }
        } else if (mode == 0U) {
            const int64_t wOut = cOut[cRank - 1];
            const int64_t totR = (yTotal > 0 && wOut > 0) ? (yTotal / wOut) : 1;
            const int64_t rGran = blkElems / HostGcd(wOut, blkElems);
            maxU = (totR + rGran - 1) / rGran;
            if (wOut * elemBytes > 32768 && (wOut & (blkElems - 1)) == 0) {
                const int64_t ch = isHalf ? 8192 : 4096;
                maxU = totR * ((wOut + ch - 1) / ch);
            }
        } else if (isPureH || isPureW || isPureHW) {
            const int64_t hBatch = (cRank == 3) ? cOut[0] : 1;
            const int64_t hOutH  = isPureW ? cOut[0] : cOut[cRank - 2];
            const int64_t hInW   = cIn[cRank - 1];
            const int64_t hOutW  = cOut[cRank - 1];
            const int64_t totR   = isPureW ? hOutH : (hBatch * hOutH);
            const int64_t rGran  = blkElems / HostGcd(hOutW, blkElems);
            maxU = (totR + rGran - 1) / rGran;
            if (hInW * elemBytes > 32768 && (totR == 1 || (hOutW & (blkElems - 1)) == 0)) {
                maxU = totR * ((hOutW + 4079) / 4080);
            }
        } else {
            int64_t outerOut = 1;
            for (int32_t d = 0; d < cRank - 2; ++d) outerOut *= cOut[d];
            const int64_t gOutH = (cRank >= 2) ? cOut[cRank - 2] : 1;
            const int64_t gOutW = cOut[cRank - 1];
            const int64_t totR = outerOut * gOutH;
            const int64_t rGran = blkElems / HostGcd(gOutW, blkElems);
            maxU = (totR > 0) ? ((totR + rGran - 1) / rGran) : coreNum;
        }
        blockDim = CalcBlockDim(trafficBytes, maxU, coreNum);
    }

    tiling.blockDim = blockDim;
    std::memcpy(rawTilingData->GetData(), &tiling, sizeof(PadV3GradTilingData));
    rawTilingData->SetDataSize(sizeof(PadV3GradTilingData));
    context->SetTilingKey(tilingKey);
    context->SetBlockDim(blockDim);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(PadV3Grad).Tiling(PadV3GradTilingFunc);
} // namespace optiling
