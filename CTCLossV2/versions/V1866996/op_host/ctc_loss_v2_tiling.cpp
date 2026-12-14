/*!
 * \file ctc_loss_v2_tiling.cpp
 * \brief CtcLossV2 Tiling 计算与调度模式选择（偶/奇拆分架构）
 */
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "../op_kernel/ctc_loss_v2_tiling_data.h"
#include "../op_kernel/ctc_loss_v2_tiling_key.h"

namespace optiling {
static inline uint64_t AlignUp(uint64_t val, uint64_t align)
{
    return (val + align - 1) / align * align;
}

static ge::graphStatus CtcLossV2TilingFunc(gert::TilingContext* context)
{
    const auto* xShape = context->GetInputShape(0);
    const auto* yShape = context->GetInputShape(1);
    const auto* ilShape = context->GetInputShape(2);
    const auto* tlShape = context->GetInputShape(3);
    const auto* lossShape = context->GetOutputShape(0);
    const auto* alphaShape = context->GetOutputShape(1);
    const auto* attrs = context->GetAttrs();
    auto* td = context->GetTilingData<CtcLossV2TilingData>();
    if (!xShape || !yShape || !ilShape || !tlShape || !lossShape || !alphaShape ||
        !attrs || !td || !context->GetPlatformInfo()) {
        return ge::GRAPH_FAILED;
    }

    const auto& xs = xShape->GetStorageShape();
    const auto& ys = yShape->GetStorageShape();
    const auto& ls = lossShape->GetStorageShape();
    const auto& os = alphaShape->GetStorageShape();
    if (xs.GetDimNum() != 3 || os.GetDimNum() != 3 || ls.GetDimNum() != 1 ||
        (ys.GetDimNum() != 1 && ys.GetDimNum() != 2)) {
        return ge::GRAPH_FAILED;
    }

    const int64_t t = xs.GetDim(0);
    const int64_t n = xs.GetDim(1);
    const int64_t c = xs.GetDim(2);
    const int64_t u = os.GetDim(2);
    const int64_t sMax = (u - 1) / 2;

    if (t < 0 || n < 0 || c <= 0 || c > 0x3fffffff || u <= 0 || u > 0x3fffffff ||
        (u & 1) == 0 || os.GetDim(0) != n || os.GetDim(1) != t || ls.GetDim(0) != n ||
        ilShape->GetStorageShape().GetShapeSize() != n ||
        tlShape->GetStorageShape().GetShapeSize() != n ||
        (ys.GetDimNum() == 2 && (ys.GetDim(0) != n || ys.GetDim(1) < sMax))) {
        return ge::GRAPH_FAILED;
    }
    if ((n && t > std::numeric_limits<int64_t>::max() / n) ||
        (n && t && std::max(c, u) > std::numeric_limits<int64_t>::max() / n / t / 4)) {
        return ge::GRAPH_FAILED;
    }

    const auto xType = context->GetInputDesc(0)->GetDataType();
    const auto tgtType = context->GetInputDesc(1)->GetDataType();
    const auto ilType = context->GetInputDesc(2)->GetDataType();
    const auto tlType = context->GetInputDesc(3)->GetDataType();
    const auto lType = context->GetOutputDesc(0)->GetDataType();
    const auto aType = context->GetOutputDesc(1)->GetDataType();
    if (xType != ge::DT_FLOAT || lType != ge::DT_FLOAT || aType != ge::DT_FLOAT ||
        (tgtType != ge::DT_INT32 && tgtType != ge::DT_INT64) ||
        (ilType != ge::DT_INT32 && ilType != ge::DT_INT64) ||
        (tlType != ge::DT_INT32 && tlType != ge::DT_INT64)) {
        return ge::GRAPH_FAILED;
    }

    const auto* blankAttr = attrs->GetInt(0);
    const auto* redAttr = attrs->GetStr(1);
    const auto* zeroAttr = attrs->GetBool(2);
    if (!blankAttr || *blankAttr < 0 || *blankAttr >= c || !zeroAttr ||
        (redAttr && std::strcmp(redAttr, "mean") && std::strcmp(redAttr, "sum") &&
         std::strcmp(redAttr, "none"))) {
        return ge::GRAPH_FAILED;
    }

    platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
    uint64_t ubSize = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    const uint64_t vectorCores = platform.GetCoreNumAiv();
    if (vectorCores == 0 || ubSize < 16384) {
        return ge::GRAPH_FAILED;
    }
    // Always reserve top 8 KB for hardware TMP_UB_OFFSET (Select / reserved ubuf APIs write at 184 KB on 910B!)
    const uint64_t safeUb = ubSize - 8192ULL;

    const uint64_t halfStates = static_cast<uint64_t>(sMax + 1);
    const uint64_t halfPitch = AlignUp(halfStates, 8);
    const uint64_t statePitch = AlignUp(static_cast<uint64_t>(u), 8);
    const uint64_t classPitch = AlignUp(static_cast<uint64_t>(c), 8);
    const uint64_t tgtElemBytes = (tgtType == ge::DT_INT64) ? 8 : 4;
    const uint64_t targetBytes = std::max<uint64_t>(32, AlignUp(static_cast<uint64_t>(sMax) * tgtElemBytes, 32));

    *td = {};
    td->time = t;
    td->batch = n;
    td->classes = c;
    td->targetStride = (ys.GetDimNum() == 2) ? ys.GetDim(1) : 0;
    td->outputElements = n * t * u;
    td->blank = *blankAttr;
    td->states = static_cast<uint32_t>(u);
    td->halfStates = static_cast<uint32_t>(halfStates);
    td->halfPitch = static_cast<uint32_t>(halfPitch);
    td->statePitch = static_cast<uint32_t>(statePitch);
    td->classPitch = static_cast<uint32_t>(classPitch);
    td->targetBytes = static_cast<uint32_t>(targetBytes);
    td->zeroInfinity = *zeroAttr ? 1U : 0U;
    td->packedTargets = (ys.GetDimNum() == 1) ? 1U : 0U;

    const int64_t defaultBlockDim = std::max<int64_t>(1, std::min<int64_t>(n, static_cast<int64_t>(vectorCores)));
    auto* wsSizes = context->GetWorkspaceSizes(1);
    if (wsSizes) {
        wsSizes[0] = 0;
    }

    if (u == 1) {
        const uint64_t scratch = 4096;
        const uint64_t availIn = (ubSize > scratch) ? (ubSize - scratch) : 0;
        uint64_t inRows = 0;
        if (classPitch * 4 <= availIn) {
            inRows = std::min<uint64_t>(std::max<int64_t>(t, 1), std::min<uint64_t>(128, availIn / (classPitch * 4)));
        }
        td->inCacheRows = static_cast<uint32_t>(inRows);
        td->sparseVocab = (inRows == 0) ? 1U : 0U;
        context->SetBlockDim(defaultBlockDim);
        context->SetTilingKey(GET_TPL_TILING_KEY(CTCLOSSV2_TPL_SCH_EMPTY));
        return ge::GRAPH_SUCCESS;
    }

    const uint64_t traceBytes = AlignUp(statePitch, 32);
    const uint64_t scratchBytes = 8192;
    const uint64_t statePitch64 = AlignUp(statePitch, 64);
    const uint64_t genWorkBytes = (9ULL * statePitch64 + statePitch) * 4ULL;
    const uint64_t baseFixedBytes = genWorkBytes +
        2 * traceBytes + targetBytes + scratchBytes + 512ULL;
    const uint64_t stageRowBytes = statePitch * 4;

    // 1. Ultra-fast Zero-TPipe Interleaved Micro-Kernel (U <= 63, T <= 128, C <= 2048, unified preGatherEm + streamed inCache)
    if (n > 0 && n <= static_cast<int64_t>(vectorCores) &&
        t >= 2 && t <= 128 && sMax <= 31 && c <= 2048) {
        const uint64_t inBaseBytes = 74080ULL;
        const uint64_t availIn = (ubSize > inBaseBytes + 8192ULL) ? (ubSize - inBaseBytes - 8192ULL) : 0ULL;
        const uint64_t fitInRows = availIn / (classPitch * 4ULL);
        if (fitInRows >= static_cast<uint64_t>(t) || fitInRows >= 24ULL) {
            const uint64_t inRows = std::min<uint64_t>(static_cast<uint64_t>(t), fitInRows);
            td->inCacheRows = static_cast<uint32_t>(inRows);
            td->outCacheRows = static_cast<uint32_t>(t);
            td->stageRows = static_cast<uint32_t>(t);
            td->sparseVocab = 1U;
            const bool isTiny = (td->packedTargets == 0U && statePitch <= 32 &&
                                 inRows == static_cast<uint64_t>(t) &&
                                 (t <= 16 || (n == 1 && t <= 24 && c <= 64)));
            context->SetBlockDim(defaultBlockDim);
            context->SetTilingKey(GET_TPL_TILING_KEY(
                static_cast<uint64_t>(isTiny ? CTCLOSSV2_TPL_SCH_SMALL_TINY : CTCLOSSV2_TPL_SCH_SMALL_FAST)));
            return ge::GRAPH_SUCCESS;
        }
    }

    // 1.25. Time-Parallel Associative Prefix Scan for Small-U Long-T (Hassan et al. 2021)
    // Route U >= 29 && T <= 1024 to Pipelined Banded Time-Scan (1.35) where W < U wins; keep Dense for U <= 27 or T > 1024.
    if (n > 0 && n <= 8 && n <= static_cast<int64_t>(vectorCores / 4) &&
        u >= 3 && u <= 63 && (u <= 27 || t > 1024 || n > 2) &&
        ((((t >= 256 && c >= 256) || t >= 400) && u <= 39) ||
         (t >= 300 && u <= 51 && (vectorCores / static_cast<uint64_t>(n)) >= 8ULL) ||
         t >= 512) &&
        c <= 1024) {
        uint64_t pCores = std::min<uint64_t>(
            vectorCores / static_cast<uint64_t>(n),
            std::min<uint64_t>(40ULL, static_cast<uint64_t>(t) / 32ULL));
        const uint64_t minPCores = (t < 512 && u > 39) ? 8ULL : 4ULL;
        if (pCores >= minPCores) {
            const uint64_t matWorkBytes = (7ULL * static_cast<uint64_t>(u) + 4ULL) * statePitch * 4ULL;
            const uint64_t scanFixed = matWorkBytes + targetBytes + scratchBytes;
            if (scanFixed + 16ULL * (statePitch + classPitch) * 4ULL <= safeUb) {
                const uint64_t remUb = safeUb - scanFixed;
                const uint64_t rowOpts[] = {64, 32, 16};
                uint64_t chosenRows = 16;
                for (uint64_t cand : rowOpts) {
                    if (cand * (statePitch + classPitch) * 4ULL <= remUb) {
                        chosenRows = cand;
                        break;
                    }
                }
                td->temporalCoresPerSample = static_cast<uint32_t>(pCores);
                td->inCacheRows = static_cast<uint32_t>(chosenRows);
                td->outCacheRows = static_cast<uint32_t>(chosenRows);
                td->stageRows = static_cast<uint32_t>(chosenRows);
                if (wsSizes) {
                    const uint64_t sysWs = platform.GetLibApiWorkSpaceSize();
                    const uint64_t perCoreElems = (static_cast<uint64_t>(u) + 2ULL) * statePitch;
                    wsSizes[0] = sysWs + static_cast<uint64_t>(n) * pCores * perCoreElems * 4ULL;
                }
                context->SetBlockDim(n * static_cast<int64_t>(pCores));
                context->SetTilingKey(GET_TPL_TILING_KEY(CTCLOSSV2_TPL_SCH_TIME_SCAN));
                return ge::GRAPH_SUCCESS;
            }
        }
    }

    // 1.35. Pipelined B-Core Multi-Round Tiled Banded Time-Parallel Prefix Scan (3-mat UB + 2D silicon cost model!)
    const bool bandedSparse = (c > 4096 && n == 1 && u >= 29 && u <= 511 && sMax <= 255 && t >= 192 &&
        (static_cast<uint64_t>(n) * static_cast<uint64_t>(c) - 1ULL) * 4ULL <= 0xffffffffULL);
    if (n > 0 && (n <= 2 || (n == 3 && c <= 128 && u <= 255)) &&
        n <= static_cast<int64_t>(vectorCores / 4) &&
        u >= 29 && u <= 639 &&
        (c <= 2048 || (c <= 4096 && n == 1 && u <= 575 && t >= 256) || bandedSparse) &&
        ((u <= 63 && t >= 192 && t <= 1024) ||
         (u >= 65 && u <= 255 && t >= 192) ||
         (u >= 257 && u <= 401 && n == 1 && t >= 192) ||
         (u >= 403 && u <= 639 && n == 1 && t >= 450 && (c <= 128 || (c <= 4096 && u <= 575) || bandedSparse)))) {
        const uint64_t B = statePitch64 >> 6;
        const uint64_t maxPCores = std::min<uint64_t>(vectorCores / static_cast<uint64_t>(n), 40ULL);
        const uint64_t minPCores = std::max<uint64_t>(4ULL, B);
        const uint64_t sparseInRowElems = bandedSparse
            ? (AlignUp(static_cast<uint64_t>(sMax + 1), 8ULL) + static_cast<uint64_t>(sMax + 1) * 8ULL)
            : classPitch;
        const uint64_t bandedRowBytes = sparseInRowElems * 4ULL;
        const uint64_t extraSparseWork = bandedSparse ? 512ULL : 0ULL;
        const bool fuseRow = (!bandedSparse) && (classPitch > 2ULL * statePitch64);
        const float fB = static_cast<float>(B);
        const float rowLoad = fuseRow
            ? (static_cast<float>(c) * (0.020f / 1024.0f))
            : (bandedSparse ? (static_cast<float>(sMax + 1) * 0.0062f) : 0.0f);
        const float p1Unit = 0.0260f * fB + 0.0058f;
        const float c0Unit = 0.0290f * fB + 0.1650f;
        const float p3Unit = 0.0250f * fB + 0.1590f;
        const float c0LoadUnit = c0Unit + rowLoad * (fuseRow ? 1.2f : 1.0f);
        const float chunkFuse = 1.0224f;
        const float c0ChunkOv = fuseRow ? chunkFuse : 0.35f;
        const float p2Fill = (fB - 1.0f) * 1.0021f;

        uint64_t chosenR = 0;
        uint64_t chosenP = 0;
        uint64_t chosenW = 0;
        uint64_t chosenWEx = 0;
        uint64_t chosenInRows = 0;
        float bestCost = 1.0e30f;

        for (uint64_t candR = 1ULL; candR <= 8ULL; ++candR) {
            if (chosenP > 0 && candR > chosenR + 1ULL) break;
            const uint64_t rdLen = (static_cast<uint64_t>(t) - 1ULL + candR - 1ULL) / candR;
            for (uint64_t candP = minPCores; candP <= maxPCores; ++candP) {
                for (uint64_t wEx = 1ULL; wEx <= 16ULL; ++wEx) {
                    const uint64_t totW = candP + wEx;
                    if (static_cast<uint64_t>(t) < candR * totW + 1ULL) break;
                    const uint64_t maxK = (static_cast<uint64_t>(t) - 1ULL + candR * totW - 1ULL) / (candR * totW);
                    if (maxK < 2ULL || maxK > 23ULL) continue;
                    const uint64_t candW = std::min<uint64_t>(2ULL * maxK + 1ULL, static_cast<uint64_t>(u));
                    if (candW < 3ULL || candW > 47ULL) continue;
                    const uint64_t padW = AlignUp(candW + 1ULL, 8ULL);
                    const uint64_t matElems = candW * statePitch64;
                    const uint64_t workBytes = (3ULL * matElems + 8ULL * statePitch64 + padW + candW * 64ULL + extraSparseWork) * 4ULL;
                    const uint64_t fixedBytes = workBytes + targetBytes + scratchBytes;
                    const uint64_t minIn = std::min<uint64_t>(maxK, (c > 512 && !bandedSparse) ? 2ULL : 4ULL);
                    if (fixedBytes + minIn * bandedRowBytes > safeUb) continue;
                    const uint64_t remUb = safeUb - fixedBytes;
                    uint64_t fitIn = remUb / bandedRowBytes;
                    const uint64_t capIn = std::min<uint64_t>(
                        static_cast<uint64_t>(t), std::max<uint64_t>(maxK * (1ULL + wEx), 32ULL));
                    fitIn = std::min<uint64_t>(fitIn, std::min<uint64_t>(capIn, 64ULL));
                    if (fitIn < minIn) continue;

                    // 28-pt silicon-calibrated 910B4 cost model (joint low-wEx + high-wEx fit!)
                    const float fK = static_cast<float>(maxK);
                    const float fW = static_cast<float>(candW);
                    const float fP = static_cast<float>(candP);
                    const uint64_t c0RowsU = ((1ULL + wEx) * rdLen) / totW;
                    const float c0Rows = static_cast<float>(c0RowsU);
                    const float kChunks = static_cast<float>((maxK + fitIn - 1ULL) / fitIn);
                    const float c0Chunks = static_cast<float>((c0RowsU + fitIn - 1ULL) / fitIn);
                    const float fuseOv = fuseRow ? (kChunks * chunkFuse) : 0.0f;
                    const float p1Mat = fK * (fK + 2.0f) * p1Unit + fK * (0.15f + rowLoad) + fuseOv;
                    const float p1C0 = c0Rows * c0LoadUnit + c0Chunks * c0ChunkOv;
                    const float p3Reload = (maxK <= fitIn && !fuseRow) ? 0.0f : (fK * rowLoad + fuseOv);
                    const float p3 = fK * p3Unit + p3Reload;
                    const float p2Step = 0.8121f + 0.0139f * fW;
                    const float p2R0 = (fP - 1.0f) * p2Step + p2Fill;
                    const float p2Last = (fP - 2.0f) * p2Step + p2Fill;

                    float est = 0.0f;
                    if (candR == 1ULL) {
                        est = 7.07f + (p1Mat > p1C0 ? p1Mat : p1C0) + p2Last + p3;
                    } else {
                        const float rd0P1 = (p1Mat > p1C0) ? p1Mat : p1C0;
                        const float rdNP1 = ((p3 + p1Mat) > p1C0) ? (p3 + p1Mat) : p1C0;
                        est = 3.0f + (4.07f + rd0P1 + p2R0) +
                              static_cast<float>(candR - 2ULL) * (4.07f + rdNP1 + p2R0) +
                              (4.07f + rdNP1 + p2Last) + p3;
                    }
                    if (est < bestCost) {
                        bestCost = est;
                        chosenR = candR;
                        chosenP = candP;
                        chosenW = candW;
                        chosenWEx = wEx;
                        chosenInRows = fitIn;
                    }
                }
            }
        }
        if (chosenP >= minPCores) {
            td->temporalCoresPerSample = static_cast<uint32_t>(chosenP);
            td->temporalTileRows = static_cast<uint32_t>(chosenR);
            td->chunkStates = static_cast<uint32_t>(chosenW);
            td->reserved = static_cast<uint32_t>(chosenWEx);
            td->inCacheRows = static_cast<uint32_t>(chosenInRows);
            td->outCacheRows = 0U;
            td->stageRows = 0U;
            td->sparseVocab = bandedSparse ? 1U : 0U;
            if (wsSizes) {
                const uint64_t sysWs = platform.GetLibApiWorkSpaceSize();
                const uint64_t perCoreElems = (chosenW + 1ULL) * statePitch64;
                const uint64_t sampleElems = chosenP * perCoreElems + 4ULL * statePitch64 + B * 8ULL;
                wsSizes[0] = sysWs + static_cast<uint64_t>(n) * sampleElems * 4ULL;
            }
            context->SetBlockDim(n * static_cast<int64_t>(chosenP));
            context->SetTilingKey(GET_TPL_TILING_KEY(CTCLOSSV2_TPL_SCH_BANDED_SCAN));
            return ge::GRAPH_SUCCESS;
        }
    }

    // 1.5. TemporalSplit: Lean Interleaved 2-Exp Log (Dense C <= 4096)
    // Skip N=1 narrow-band T≈S (active band <= 96 states -> 1-core GENERAL beats 20-core SyncAll by 5x!)
    const bool narrowBandSingle = (n == 1 && t >= sMax && (2 * (t - sMax) + 1) <= 96);
    if (!narrowBandSingle && n > 0 && n <= static_cast<int64_t>(vectorCores / 2) &&
        ((u >= 256 && t >= 256) || (u >= 192 && t >= 512 && n <= 8)) && c <= 4096) {
        uint64_t minOwn = (u >= 1536 && c < 512) ? 64ULL : 48ULL;
        uint64_t maxP = vectorCores;
        if (c > 2048) {
            minOwn = 64ULL;
            maxP = 8ULL;
        } else if (c >= 512) {
            minOwn = 48ULL;
            maxP = 20ULL;
        }
        uint64_t pCores = std::min<uint64_t>(
            std::min<uint64_t>(vectorCores / static_cast<uint64_t>(n), maxP),
            static_cast<uint64_t>(u) / minOwn);
        if (pCores > vectorCores) pCores = vectorCores;
        if (pCores >= 3ULL) {
            uint64_t maxOwnExact = 0ULL;
            for (uint64_t cp = 0ULL; cp < pCores; ++cp) {
                const uint64_t lo = (cp == 0ULL) ? 0ULL : (((cp * static_cast<uint64_t>(u)) / pCores) & ~7ULL);
                const uint64_t hi = (cp + 1ULL == pCores)
                    ? static_cast<uint64_t>(u)
                    : ((((cp + 1ULL) * static_cast<uint64_t>(u)) / pCores) & ~7ULL);
                if (hi - lo > maxOwnExact) maxOwnExact = hi - lo;
            }
            const uint64_t maxOwn = AlignUp(maxOwnExact, 8);
            const uint64_t maxOwnSP = AlignUp(maxOwn, 64);
            const uint64_t kOptsLarge[] = {80, 64, 48, 32, 24, 16};
            const uint64_t kOptsMed[] = {64, 48, 32, 24, 16};
            const uint64_t kOptsTightHalo[] = {48, 32, 24, 16};
            const uint64_t kOptsSmallU[] = {48, 32, 24, 16};
            const uint64_t* kList = (u < 512) ? kOptsSmallU
                : ((maxOwn <= 104ULL) ? kOptsTightHalo : ((u >= 2048) ? kOptsLarge : kOptsMed));
            const size_t kCnt = (u < 512) ? 4 : ((maxOwn <= 104ULL) ? 4 : ((u >= 2048) ? 6 : 5));
            uint64_t chosenK = 0;
            uint64_t chosenIn = 0;
            for (size_t ki = 0; ki < kCnt; ++ki) {
                const uint64_t candK = kList[ki];
                const uint64_t maxStripU = AlignUp(maxOwnExact + 2 * candK, 8);
                const uint64_t maxStripSP = AlignUp(maxStripU, 64);
                const uint64_t stripSlot = maxStripSP + 8ULL;
                const uint64_t tsWork = 12ULL * stripSlot * 4ULL;
                const uint64_t tsStage = candK * maxOwnSP * 4ULL;
                const uint64_t tsFixed = tsWork + tsStage + 2 * traceBytes + targetBytes + scratchBytes;
                const uint64_t rowInBytes = classPitch * 4ULL;
                if (tsFixed + rowInBytes <= safeUb) {
                    const uint64_t fitIn = (safeUb - tsFixed) / rowInBytes;
                    const uint64_t candIn = std::min<uint64_t>(candK, fitIn);
                    if (candIn >= 2ULL || candK <= 32ULL) {
                        chosenK = candK;
                        chosenIn = candIn;
                        break;
                    }
                }
            }
            if (chosenK > 0 && chosenIn > 0) {
                td->temporalCoresPerSample = static_cast<uint32_t>(pCores);
                td->temporalTileRows = static_cast<uint32_t>(chosenK);
                td->inCacheRows = static_cast<uint32_t>(chosenIn);
                td->outCacheRows = static_cast<uint32_t>(chosenK);
                td->stageRows = static_cast<uint32_t>(chosenK);
                td->sparseVocab = 0U;
                if (wsSizes) {
                    const uint64_t sysWs = platform.GetLibApiWorkSpaceSize();
                    wsSizes[0] = sysWs + static_cast<uint64_t>(n) * 2ULL * statePitch * 4ULL;
                }
                context->SetBlockDim(n * static_cast<int64_t>(pCores));
                context->SetTilingKey(GET_TPL_TILING_KEY(CTCLOSSV2_TPL_SCH_TEMPORAL_SPLIT));
                return ge::GRAPH_SUCCESS;
            }
        }
    }

    // 1.75. Zero-TPipe Batch Lockstep v6 (M=1..16, odd-M lp=32, in-place Gauge for T>=256 & SmallN M=1 Gauge)
    const bool okGaugeSmallN = (n >= 4 && n <= static_cast<int64_t>(vectorCores) &&
                                t >= 256 && sMax >= 1 && sMax <= 95 && c <= 128);
    if ((okGaugeSmallN || (n > static_cast<int64_t>(vectorCores) && t >= 2 && sMax <= 95 && c <= 2048))) {
        const uint64_t maxPerCore = (static_cast<uint64_t>(n) + vectorCores - 1ULL) / vectorCores;
        const bool okLockstepS = okGaugeSmallN || (sMax <= 63) ||
            (c <= 1024 && t >= 256 && t >= sMax && (maxPerCore % 2ULL == 0ULL));
        const bool okLockstepC = okGaugeSmallN || (c <= 1024) ||
            (sMax <= 24 && t >= 64 && t >= sMax && (maxPerCore % 2ULL == 0ULL) &&
             (t >= 128 || static_cast<uint64_t>(n) >= vectorCores * 2ULL));
        if (okLockstepS && okLockstepC) {
        const bool preferLp32 = (!okGaugeSmallN) && (u <= 31) &&
            ((c <= 256 && maxPerCore >= 4ULL) ||
             (c <= 512 && maxPerCore >= 5ULL) ||
             (static_cast<uint64_t>(n) >= vectorCores * 2ULL &&
              (static_cast<uint64_t>(n) % (vectorCores * 2ULL) == 0ULL)));
        const uint64_t lanePitch = okGaugeSmallN
            ? ((u <= 63) ? 64ULL : ((u <= 127) ? 128ULL : 192ULL))
            : (preferLp32 ? 32ULL
                : ((u <= 63) ? 64ULL : ((u <= 95) ? 96ULL : ((u <= 127) ? 128ULL : 192ULL))));
        uint64_t candM[3] = {0ULL, 0ULL, 0ULL};
        size_t candMCnt = 0;
        if (okGaugeSmallN) {
            candM[candMCnt++] = 1ULL;
        } else if (c > 1024 || lanePitch == 192ULL) {
            candM[candMCnt++] = 2ULL;
        } else if (lanePitch >= 96ULL) {
            candM[candMCnt++] = std::max<uint64_t>(2ULL, std::min<uint64_t>(maxPerCore, 4ULL));
            if (maxPerCore >= 4ULL && lanePitch == 96ULL) {
                candM[candMCnt++] = 2ULL;
            }
        } else if (lanePitch == 32ULL) {
            if (c <= 64 && maxPerCore >= 9ULL) {
                candM[candMCnt++] = std::min<uint64_t>(maxPerCore, 16ULL);
            }
            if (c <= 256 && maxPerCore >= 5ULL) {
                candM[candMCnt++] = std::min<uint64_t>(maxPerCore, 8ULL);
            }
            candM[candMCnt++] = std::max<uint64_t>(2ULL, std::min<uint64_t>(maxPerCore, 4ULL));
        } else {
            if (c <= 128 && maxPerCore >= 5ULL) {
                candM[candMCnt++] = std::min<uint64_t>(maxPerCore, 8ULL);
            }
            candM[candMCnt++] = std::max<uint64_t>(2ULL, std::min<uint64_t>(maxPerCore, 4ULL));
        }
        const uint64_t lblRowPitch = std::max<uint64_t>(32ULL, AlignUp(static_cast<uint64_t>(sMax) * tgtElemBytes, 32ULL));
        const uint64_t stageOpts64[] = {64ULL, 32ULL, 16ULL, 8ULL, 4ULL};
        const uint64_t stageOpts32[] = {32ULL, 16ULL, 8ULL, 4ULL};
        const bool allowStage64 = okGaugeSmallN || (lanePitch <= 64ULL && c <= 128) || (lanePitch == 32ULL && c <= 256) ||
                                  (lanePitch == 96ULL && c <= 64);
        const uint64_t* stageOpts = allowStage64 ? stageOpts64 : stageOpts32;
        const size_t stageOptCnt = allowStage64 ? 5 : 4;
        const uint64_t minInNeed = std::min<uint64_t>(static_cast<uint64_t>(t), (c > 128) ? 2ULL : 8ULL);

        uint64_t chosenM = 0;
        uint64_t chosenLockStage = 0;
        uint64_t chosenLockIn = 0;
        const bool enableGauge = okGaugeSmallN || (sMax <= 63 && t >= 256) || (sMax >= 64 && t >= 320);
        const uint64_t workVecCnt = enableGauge ? 12ULL : 10ULL;
        for (size_t mi = 0; mi < candMCnt && chosenLockStage == 0; ++mi) {
            const uint64_t maxM = candM[mi];
            const uint64_t maxTotLanes = AlignUp(maxM * lanePitch, 64ULL);
            const uint64_t fixedLockBytes = 8768ULL + maxM * lblRowPitch + 8192ULL; // 64-row selBits/brcb + labels + 8KB TMP_UB_OFFSET reserve
            const uint64_t lockWorkBytes = workVecCnt * maxTotLanes * 4ULL + 512ULL; // +512B bank-conflict-free offset (+2 vecs for Gauge when T>=256)
            const uint64_t inStride4 = AlignUp(maxM * static_cast<uint64_t>(c), 8ULL);
            const uint64_t inRowBytes4 = inStride4 * 4ULL;
            for (size_t si = 0; si < stageOptCnt; ++si) {
                const uint64_t stRows = std::min<uint64_t>(static_cast<uint64_t>(t), stageOpts[si]);
                const uint64_t lockHistBytes = stRows * maxTotLanes * 4ULL;
                const uint64_t reqIn = (stageOpts[si] == 64ULL)
                    ? std::min<uint64_t>(static_cast<uint64_t>(t), (maxM >= 5ULL || lanePitch == 96ULL) ? 32ULL : 64ULL)
                    : minInNeed;
                if (fixedLockBytes + lockWorkBytes + lockHistBytes + reqIn * inRowBytes4 <= ubSize) {
                    const uint64_t remUb = ubSize - fixedLockBytes - lockWorkBytes - lockHistBytes;
                    uint64_t fitIn = remUb / inRowBytes4;
                    fitIn = std::min<uint64_t>(fitIn, std::min<uint64_t>(static_cast<uint64_t>(t), 64ULL));
                    if (fitIn >= reqIn) {
                        chosenM = maxM;
                        chosenLockStage = stRows;
                        chosenLockIn = fitIn;
                        break;
                    }
                }
            }
            if (chosenLockStage == 0 && mi + 1 == candMCnt) {
                for (size_t si = 0; si < stageOptCnt; ++si) {
                    const uint64_t stRows = std::min<uint64_t>(static_cast<uint64_t>(t), stageOpts[si]);
                    const uint64_t lockHistBytes = stRows * maxTotLanes * 4ULL;
                    const uint64_t fallbackMin = std::min<uint64_t>(static_cast<uint64_t>(t), 2ULL);
                    if (fixedLockBytes + lockWorkBytes + lockHistBytes + fallbackMin * inRowBytes4 <= ubSize) {
                        const uint64_t remUb = ubSize - fixedLockBytes - lockWorkBytes - lockHistBytes;
                        chosenM = maxM;
                        chosenLockStage = stRows;
                        chosenLockIn = std::min<uint64_t>(remUb / inRowBytes4, std::min<uint64_t>(static_cast<uint64_t>(t), 64ULL));
                        break;
                    }
                }
            }
        }
        if (chosenLockStage > 0 && chosenLockIn > 0) {
            td->inCacheRows = static_cast<uint32_t>(chosenLockIn);
            td->outCacheRows = static_cast<uint32_t>(chosenLockStage);
            td->stageRows = static_cast<uint32_t>(chosenLockStage);
            td->chunkStates = static_cast<uint32_t>(lanePitch);
            td->reserved = static_cast<uint32_t>(chosenM);
            td->sparseVocab = enableGauge ? 1U : 0U;
            context->SetBlockDim(defaultBlockDim);
            context->SetTilingKey(GET_TPL_TILING_KEY(CTCLOSSV2_TPL_SCH_BATCH_LOCKSTEP));
            return ge::GRAPH_SUCCESS;
        }
        }
    }

    // 2. Lean Interleaved-Only General fit check (No Select -> full ubSize; silicon-calibrated dense vs sparse crossover)
    const uint64_t minFullRowBytes = baseFixedBytes + 2 * stageRowBytes + 256;
    if (minFullRowBytes <= ubSize) {
        const uint64_t avail = ubSize - baseFixedBytes;
        const bool fullRowFits = (2 * stageRowBytes + classPitch * 4 <= avail);
        const bool preferSparse = (!fullRowFits) ||
            (c >= 16384 && sMax <= 48) ||
            (c >= 8192 && sMax <= 20) ||
            (c >= 4096 && sMax <= 5);
        const uint64_t sparseCap = std::min<uint64_t>(
            classPitch, std::min<uint64_t>(528ULL, AlignUp(std::max<int64_t>(128, (sMax + 1) * 16 + 16), 8)));
        const uint64_t inRowElems = preferSparse ? sparseCap : classPitch;
        const uint64_t inRowBytes = inRowElems * 4;

        uint64_t chosenStage = 1;
        bool found = false;

        if (t >= 2 && t <= 128 &&
            static_cast<uint64_t>(t) * stageRowBytes +
            std::min<uint64_t>(t, 16) * inRowBytes <= avail) {
            chosenStage = static_cast<uint64_t>(t);
            found = true;
        } else {
            const uint64_t stageOpts[] = {64, 32, 16, 8, 4, 2, 1};
            const uint64_t minInRows = preferSparse ? 1 : std::min<uint64_t>(
                std::max<int64_t>(t, 1), (c <= 128) ? 32ULL : ((c <= 512) ? 16ULL : 8ULL));
            for (uint64_t st : stageOpts) {
                if (t >= 2 && st > static_cast<uint64_t>(t) && st > 2) continue;
                if (st * stageRowBytes + minInRows * inRowBytes <= avail) {
                    chosenStage = st;
                    found = true;
                    break;
                }
            }
            if (!found) {
                for (uint64_t st : stageOpts) {
                    if (st * stageRowBytes + inRowBytes <= avail) {
                        chosenStage = st;
                        found = true;
                        break;
                    }
                }
            }
        }

        if (found) {
            const uint64_t remForIn = avail - chosenStage * stageRowBytes;
            uint64_t inRows = remForIn / inRowBytes;
            if (t > 0) {
                inRows = std::min<uint64_t>(inRows, static_cast<uint64_t>(t));
            }
            inRows = std::max<uint64_t>(1, std::min<uint64_t>(128, inRows));

            td->outCacheRows = static_cast<uint32_t>(chosenStage);
            td->stageRows = static_cast<uint32_t>(chosenStage);
            td->inCacheRows = static_cast<uint32_t>(inRows);
            td->sparseVocab = preferSparse ? 1U : 0U;
            context->SetBlockDim(defaultBlockDim);

            // Zero-TPipe Mode-A Medium-Fast micro-kernel (T<=255, U<=255, whole-T inCache & !fuseEmExp)
            // Uses sp64 row stride for zero-overlap 3-barrier DP + seamless Zero-TPipe 2-Exp Log tail!
            uint32_t medInCap = 0U;
            if (!preferSparse && td->packedTargets == 0U &&
                n > 0 && n <= static_cast<int64_t>(vectorCores) &&
                t >= 2 && t <= 255 && u >= 3 && u <= 255 &&
                c <= 256 && static_cast<uint64_t>(c) <= 2ULL * statePitch) {
                const uint64_t medFixed = 7168ULL + 8ULL * statePitch64 * 4ULL + 256ULL;
                const uint64_t medStage = static_cast<uint64_t>(t) * statePitch64 * 4ULL + 256ULL;
                const uint64_t medIn = static_cast<uint64_t>(t) * classPitch * 4ULL;
                if (medFixed + medStage + medIn <= safeUb) {
                    medInCap = static_cast<uint32_t>(t);
                }
            }
            td->reserved = medInCap;

            if (medInCap > 0U || (!preferSparse && c <= 128)) {
                context->SetTilingKey(GET_TPL_TILING_KEY(CTCLOSSV2_TPL_SCH_GENERAL_SMALLC));
            } else {
                context->SetTilingKey(GET_TPL_TILING_KEY(CTCLOSSV2_TPL_SCH_GENERAL_LARGEC));
            }
            return ge::GRAPH_SUCCESS;
        }
    }

    // 3. Chunked Huge-U safety fallback (handles arbitrary S)
    const uint64_t chunkBaseFixed = targetBytes + scratchBytes;
    if (safeUb <= chunkBaseFixed + 4096) {
        return ge::GRAPH_FAILED;
    }
    const uint64_t chunkAvail = safeUb - chunkBaseFixed;
    const uint64_t perElemChunkBytes = 14 * 4;
    const uint64_t inRowChunkBytes = std::min<uint64_t>(classPitch * 4, 8192);
    uint64_t chunkStates = 512;
    while (chunkStates > 64 && chunkStates * perElemChunkBytes + inRowChunkBytes > chunkAvail) {
        chunkStates /= 2;
    }
    td->chunkStates = static_cast<uint32_t>(chunkStates);
    td->sparseVocab = (classPitch * 4 > chunkAvail - chunkStates * perElemChunkBytes) ? 1U : 0U;
    td->inCacheRows = td->sparseVocab ? 0U : 1U;
    if (wsSizes) {
        const uint64_t sysWs = platform.GetLibApiWorkSpaceSize();
        wsSizes[0] = sysWs + static_cast<uint64_t>(defaultBlockDim) * 2ULL * statePitch * 4ULL;
    }
    context->SetBlockDim(defaultBlockDim);
    context->SetTilingKey(GET_TPL_TILING_KEY(CTCLOSSV2_TPL_SCH_CHUNKED_HUGE_U));
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(CtcLossV2).Tiling(CtcLossV2TilingFunc);
} // namespace optiling
