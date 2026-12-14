#include <algorithm>
#include <atomic>
#include <cstring>
#include <limits>
#include "register/op_def_registry.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/multilabel_margin_loss_tiling_data.h"
#include "../op_kernel/multilabel_margin_loss_tiling_key.h"

namespace optiling {

static inline int64_t AlignUp64(int64_t x, int64_t a) { return ((x + a - 1) / a) * a; }
static inline int64_t CeilDiv64(int64_t a, int64_t b) { return (a + b - 1) / b; }

static ge::graphStatus MultilabelMarginLossTilingFunc(gert::TilingContext* ctx)
{
    if (!ctx->GetPlatformInfo() || !ctx->GetInputShape(0) || !ctx->GetInputShape(1) ||
        !ctx->GetInputDesc(0) || !ctx->GetInputDesc(1)) {
        return ge::GRAPH_FAILED;
    }
    const auto& x = ctx->GetInputShape(0)->GetStorageShape();
    const auto& t = ctx->GetInputShape(1)->GetStorageShape();
    if ((x.GetDimNum() != 1 && x.GetDimNum() != 2) || x.GetDimNum() != t.GetDimNum()) {
        return ge::GRAPH_FAILED;
    }
    const int64_t n = (x.GetDimNum() == 1) ? 1 : x.GetDim(0);
    const int64_t c = x.GetDim(x.GetDimNum() - 1);
    const int64_t k = t.GetDim(t.GetDimNum() - 1);
    if (n < 0 || n > INT64_MAX - 16 || c <= 0 || c > INT64_MAX - 16 || k < 0 ||
        (t.GetDimNum() == 2 && t.GetDim(0) != n) ||
        (n > 0 && (c > INT64_MAX / n || k > INT64_MAX / n))) {
        return ge::GRAPH_FAILED;
    }

    const auto dtype = ctx->GetInputDesc(0)->GetDataType();
    if ((dtype != ge::DT_FLOAT && dtype != ge::DT_FLOAT16 && dtype != ge::DT_BF16) ||
        ctx->GetInputDesc(1)->GetDataType() != ge::DT_INT32) {
        return ge::GRAPH_FAILED;
    }

    uint32_t reduction = 1U;
    const auto* attrs = ctx->GetAttrs();
    const char* r = attrs ? attrs->GetAttrPointer<char>(0) : nullptr;
    if (r) {
        if (!std::strcmp(r, "none")) reduction = 0U;
        else if (!std::strcmp(r, "sum")) reduction = 2U;
        else if (std::strcmp(r, "mean")) return ge::GRAPH_FAILED;
    }

    auto* d = ctx->GetTilingData<MultilabelMarginLossTilingData>();
    auto* ws = ctx->GetWorkspaceSizes(1);
    if (!d || !ws) return ge::GRAPH_FAILED;

    const uint32_t cAligned8 = ((c & 7LL) == 0LL) ? 1U : 0U;

    // ------------------------------------------------------------------------
    // 0. ULTRA-FAST 1-CORE HOST SHORTCUTS (CL0 ONLY, ZERO atomic/libWs!)
    // ------------------------------------------------------------------------
    if (n == 0) {
        d->meta0 = (reduction & 3U) | (0U << 2) | (cAligned8 << 6);
        d->blockDim = 1U;
        d->rows32 = 0U;
        d->classes32 = static_cast<uint32_t>(c);
        d->targetW32 = static_cast<uint32_t>(k);
        d->paramA = 0U;
        d->invC = 1.0f / static_cast<float>(c);
        d->invScale = d->invC;
        ws[0] = 0;
        ctx->SetBlockDim(1U);
        ctx->SetScheduleMode(0);
        ctx->SetTilingKey(GET_TPL_TILING_KEY(static_cast<uint64_t>(MML_TPL_MICRO)));
        return ge::GRAPH_SUCCESS;
    }

    if (c <= 64 && k <= 64 && (n <= 8 || (n <= 16 && c <= 32))) {
        const float invC = 1.0f / static_cast<float>(c);
        d->meta0 = (reduction & 3U) | (1U << 2) | (cAligned8 << 6);
        d->blockDim = 1U;
        d->rows32 = static_cast<uint32_t>(n);
        d->classes32 = static_cast<uint32_t>(c);
        d->targetW32 = static_cast<uint32_t>(k);
        d->paramA = static_cast<uint32_t>(n);
        d->invC = invC;
        d->invScale = (reduction == 1U && n > 1) ? (invC / static_cast<float>(n)) : invC;
        ws[0] = 0;
        ctx->SetBlockDim(1U);
        ctx->SetScheduleMode(0);
        uint64_t fastKey = static_cast<uint64_t>(MML_TPL_AIV_TINY_C64);
        if (n == 1) {
            fastKey = static_cast<uint64_t>(MML_TPL_AIV_TINY_1ROW);
        } else if (n <= 8 && c <= 8 && k <= 8) {
            fastKey = static_cast<uint64_t>(MML_TPL_MICRO);
        } else if (c <= 16 && k <= 16) {
            fastKey = static_cast<uint64_t>(MML_TPL_AIV_TINY_C16);
        } else if (c <= 32 && k <= 32) {
            fastKey = static_cast<uint64_t>(MML_TPL_AIV_TINY_C32);
        }
        ctx->SetTilingKey(GET_TPL_TILING_KEY(fastKey));
        return ge::GRAPH_SUCCESS;
    }

    platform_ascendc::PlatformAscendC platform(ctx->GetPlatformInfo());
    const int64_t cores = platform.GetCoreNumAiv();
    uint64_t ub = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub);
    if (cores <= 0 || ub < 16384) return ge::GRAPH_FAILED;

    const int64_t elemSize = (dtype == ge::DT_FLOAT) ? 4 : 2;
    const int64_t cAl64 = (c <= 8192) ? AlignUp64(c, 64) : 0;
    const float invCVal = 1.0f / static_cast<float>(c);
    const float invNVal = 1.0f / static_cast<float>(n);

    d->rows64 = n;
    d->classes64 = c;
    d->targetW64 = k;
    d->totalNum64 = n * c;
    d->rows32 = (n <= 0xFFFFFFFFLL) ? static_cast<uint32_t>(n) : 0U;
    d->classes32 = (c <= 0xFFFFFFFFLL) ? static_cast<uint32_t>(c) : 0U;
    d->targetW32 = (k <= 0xFFFFFFFFLL) ? static_cast<uint32_t>(k) : 0U;
    d->paramA = 1U;
    d->paramB = 1U;
    d->invC = invCVal;
    d->invScale = (reduction == 1U && n > 1) ? (invCVal * invNVal) : invCVal;
    d->tileCap = 2048U;
    d->invN = invNVal;
    d->pad0 = 0U;

    // ------------------------------------------------------------------------
    // 2. Resident regime: C_al <= 8192 (fits 192 KiB UB + hardware O(C log C) EvalSortedRow!)
    //    All C > 8192 route to STREAM_HUGE (parallel & row-par O(C log C) Bucketed Abel!).
    // ------------------------------------------------------------------------
    const bool resident = (cAl64 > 0 && cAl64 <= 8192 && ub >= 184320);
    if (resident) {
        const int64_t rowStride64 = AlignUp64(c, 64);
        const bool wantSubMode2 =
            (n == 1 && c >= 2048 && c <= 8192 && k >= 256 && cores >= 2) ||
            (n == 1 && c >= 1 && c < 2048 && k >= 1024 && k > c * 2 && cores >= 4) ||
            (n >= 2 && n <= 8 && c >= 64 && c <= 8192 && k >= 4096 && k > c * 2 &&
             (cores / n) >= 4 && (cAligned8 || n * AlignUp64(c, 8) <= 16384));
        const bool singleRowSmall = (n == 1 && c <= 8192 && !wantSubMode2);
        // Capture 2 x 65..128 unaligned (K<=128) on 1-core ZERO-SYNC (escapes 2-core MIX_REDUCE + fastPack!)
        const bool smallWide128 = (n == 2 && c > 64 && c <= 128 && k <= 128 && !cAligned8);
        if (singleRowSmall || smallWide128) {
            d->meta0 = (reduction & 3U) | (0U << 2) | (cAligned8 << 6);
            d->blockDim = 1U;
            d->paramA = static_cast<uint32_t>(n);
            d->paramB = static_cast<uint32_t>(rowStride64);
            d->tileCap = static_cast<uint32_t>(rowStride64);
            ws[0] = 0;
            ctx->SetBlockDim(1U);
            ctx->SetScheduleMode(0);
            ctx->SetTilingKey(GET_TPL_TILING_KEY(static_cast<uint64_t>(MML_TPL_AIV_TINY_WIDE)));
            return ge::GRAPH_SUCCESS;
        }

        static std::atomic<uint64_t> g_mmlSyncEpoch{1ULL};
        const uint64_t syncEp = g_mmlSyncEpoch.fetch_add(1ULL, std::memory_order_relaxed);
        d->pad2 = (0x9E3779B97F4A7C15ULL ^ (syncEp * 0xBF58476D1CE4E5B9ULL)) | 1ULL;
        d->pad3 = (0xD1B54A32D192ED03ULL ^ ((syncEp + 0x517CC1B727220A95ULL) * 0x94D049BB133111EBULL)) | 1ULL;
        const int64_t libWs = static_cast<int64_t>(platform.GetLibApiWorkSpaceSize());

        // 2b. Zero-sync multi-core MML_TPL_AIV_MULTI for reduction == none when NOT core-starved!
        //     Escapes yGroup (8/16) core starvation into 16..40-core MIX_REDUCE whenever:
        //       - yGroups <= 4 && C >= 32 && rowsPerCore * K >= 256 (H11..H14, H16..H19!)
        //       - C >= 96 && N <= 128 (SM0_128x100, C2, C6!)
        //       - K >= 128 && yGroups <= 8 (K > C cliffs!)
        //       - FP16/BF16 && C >= 32 && K >= 32 && yGroups <= 8 (H07 128x32 f16!)
        //     Keeps tall-narrow C <= 8 (4096x1, 2048x2, 1024x4, 512x8) in AIV_MULTI ProcessRowsNarrowC8!
        const int64_t yGroup = (elemSize == 4) ? 8 : 16;
        const int64_t yGroups = CeilDiv64(n, yGroup);
        const int64_t aivBlocks = std::min<int64_t>(cores, yGroups);
        const int64_t aivRowsPerCore = (aivBlocks > 0) ? (CeilDiv64(yGroups, aivBlocks) * yGroup) : n;
        const int64_t balRowsPerCore = CeilDiv64(n, std::min<int64_t>(cores, n));
        const bool coreStarved = ((yGroups < std::min<int64_t>(cores, n)) && (
            (yGroups <= 4 && c >= 32 && aivRowsPerCore * k >= 256) ||
            (yGroups <= 4 && !cAligned8 && c >= 32 && n >= 16) ||
            (c >= 96 && n <= 128) ||
            (k >= 128 && yGroups <= 8) ||
            (elemSize == 2 && c >= 32 && k >= 32 && yGroups <= 8))) ||
            (c >= 256 && aivRowsPerCore > balRowsPerCore) ||
            (c >= 128 && n >= 128 && aivRowsPerCore >= balRowsPerCore + 3);
        const bool useAivMultiNone = (reduction == 0U) && (yGroups >= 2) &&
            !coreStarved &&
            !(c >= 512 && c <= 8192 && k >= 256 && n <= 256);
        if (useAivMultiNone) {
            uint32_t rowBatchB = 1U;
            if (c == 1 && k <= 64) {
                const int64_t limX = 2048;
                const int64_t limT = (k > 0) ? (2048 / k) : 256;
                rowBatchB = static_cast<uint32_t>(std::min<int64_t>(aivRowsPerCore, std::min<int64_t>(256, std::min<int64_t>(limX, limT))));
                if (rowBatchB < 1U) rowBatchB = 1U;
            } else if (c <= 1024) {
                const uint32_t rStride = static_cast<uint32_t>(AlignUp64(c, 64));
                const uint32_t kStride = (k > 64 && k <= 1024) ? static_cast<uint32_t>(AlignUp64(k, 64)) : rStride;
                const uint32_t maxStride = (kStride > rStride) ? kStride : rStride;
                rowBatchB = std::min<uint32_t>(
                    static_cast<uint32_t>(std::min<int64_t>(aivRowsPerCore, 4096 / maxStride)), 64U);
                if (rowBatchB < 1U) rowBatchB = 1U;
            }
            d->meta0 = (reduction & 3U) | (0U << 2) | (cAligned8 << 6);
            d->blockDim = static_cast<uint32_t>(aivBlocks);
            d->paramA = rowBatchB;
            d->paramB = static_cast<uint32_t>(aivRowsPerCore);
            d->tileCap = static_cast<uint32_t>(std::min<int64_t>(cAl64, 2048));
            ws[0] = 0;
            ctx->SetBlockDim(static_cast<uint32_t>(aivBlocks));
            ctx->SetScheduleMode(0);
            ctx->SetTilingKey(GET_TPL_TILING_KEY(static_cast<uint64_t>(MML_TPL_AIV_MULTI)));
            return ge::GRAPH_SUCCESS;
        }

        // 2c. MIX_REDUCE SubMode 2: Multi-Core Parallel Atomic Dense-K Engine (1 <= N <= 8, C <= 8192)!
        // Works for BOTH cAligned8 AND !cAligned8 (via wsCntGm + Core 0 exact RawStore1D/2D)!
        if (wantSubMode2) {
            const int64_t pCap = (c <= 64) ? 8 : ((c >= 4096 || k >= 4096) ? 24 : 16);
            const int64_t P = (n == 1)
                ? std::min<int64_t>(std::min<int64_t>(cores, pCap), std::max<int64_t>(cAl64 / 64, k / 16))
                : (cores / n);
            const int64_t blocks = n * P;
            const int64_t sliceAl = AlignUp64(CeilDiv64(c, P), 64);
            const int64_t lossWsBytes = AlignUp64(blocks * 32, 32);
            const int64_t syncWsBytes = 3 * (blocks + 1) * 32;
            const int64_t cntWsBytes = cAligned8 ? 0 : AlignUp64(n * AlignUp64(c, 8) * 4, 32);
            d->meta0 = (reduction & 3U) | (2U << 2) | (cAligned8 << 6);
            d->blockDim = static_cast<uint32_t>(blocks);
            d->paramA = static_cast<uint32_t>(P);
            d->paramB = static_cast<uint32_t>(sliceAl);
            d->tileCap = static_cast<uint32_t>(std::min<int64_t>(cAl64, 2048));
            ws[0] = static_cast<size_t>(libWs + lossWsBytes + syncWsBytes + cntWsBytes);
            ctx->SetBlockDim(static_cast<uint32_t>(blocks));
            ctx->SetScheduleMode(1);
            ctx->SetTilingKey(GET_TPL_TILING_KEY(static_cast<uint64_t>(MML_TPL_MIX_REDUCE)));
            return ge::GRAPH_SUCCESS;
        }

        // 2d. MIX_REDUCE SubMode 1: Runtime-Adaptive SPLIT_2D for N >= 2, C >= 4096 (P >= 3 or C >= 8192)!
        // Keeps 16x4096 (P=2) in fast 16-core ROW_PAR with SoftFanInSumAndStoreY!
        const bool wantSplit2D = (n >= 2 && n <= 20 && c >= 4096 && ((cores / n) >= 3 || (c >= 8192 && (cores / n) >= 2)));
        if (wantSplit2D) {
            int64_t maxP = cores / n;
            int64_t wantP = std::max<int64_t>(cAl64 / 512, k / 16);
            int64_t P = std::min<int64_t>(maxP, std::max<int64_t>(2, wantP));
            if (P >= 2) {
                const int64_t sliceAl = AlignUp64(CeilDiv64(c, P), 64);
                const int64_t blocks = n * P;
                const uint32_t needSeam = (cAligned8 == 0U) ? 1U : 0U;
                const int64_t lossWsBytes = AlignUp64(blocks * 32, 32);
                const int64_t seamWsBytes = needSeam ? (blocks * 64) : 0;
                d->meta0 = (reduction & 3U) | (1U << 2) | (cAligned8 << 6) | (needSeam << 7);
                d->blockDim = static_cast<uint32_t>(blocks);
                d->paramA = static_cast<uint32_t>(P);
                d->paramB = static_cast<uint32_t>(sliceAl);
                d->tileCap = static_cast<uint32_t>(std::min<int64_t>(cAl64, 2048));
                const int64_t syncWsBytes = blocks * 32;
                ws[0] = static_cast<size_t>(libWs + lossWsBytes + seamWsBytes + syncWsBytes);
                ctx->SetBlockDim(static_cast<uint32_t>(blocks));
                ctx->SetScheduleMode(1);
                ctx->SetTilingKey(GET_TPL_TILING_KEY(static_cast<uint64_t>(MML_TPL_MIX_REDUCE)));
                return ge::GRAPH_SUCCESS;
            }
        }

        // 2e. MIX_REDUCE SubMode 0: ROW_PAR (multi-core row parallel + UB batching + SyncAll)
        const int64_t rawBlocks = std::min<int64_t>(cores, n);
        if (rawBlocks == 1) {
            d->meta0 = (reduction & 3U) | (1U << 2) | (cAligned8 << 6);
            d->blockDim = 1U;
            d->paramA = 1U;
            d->paramB = 1U;
            d->tileCap = static_cast<uint32_t>(std::min<int64_t>(cAl64, 2048));
            ws[0] = 0;
            ctx->SetBlockDim(1U);
            ctx->SetScheduleMode(0);
            ctx->SetTilingKey(GET_TPL_TILING_KEY(static_cast<uint64_t>(MML_TPL_AIV_MULTI)));
            return ge::GRAPH_SUCCESS;
        }
        int64_t rowStep = 1;
        uint32_t needSeam = 0U;
        uint32_t fastPack = 0U;
        const int64_t cAl8 = AlignUp64(c, 8);
        if (!cAligned8) {
            int64_t cAlign = ((c & 3LL) == 0LL) ? 2 : (((c & 1LL) == 0LL) ? 4 : 8);
            const bool canFastPack = (n >= 2 && n <= 1024 && (c <= 64 || n <= 4) && c <= 8192 && n * cAl8 <= 8192);
            const int64_t fpMinGroups = (c <= 32) ? 4 : 16;
            if (canFastPack && CeilDiv64(n, cAlign) < fpMinGroups) {
                fastPack = 1U;
                rowStep = 1;
                needSeam = 0U;
            } else if (c <= 64) {
                rowStep = cAlign;
            } else {
                const int64_t stepGroups = CeilDiv64(n, cAlign);
                const int64_t stepBlks = std::min<int64_t>(cores, stepGroups);
                const int64_t stepRows = CeilDiv64(stepGroups, stepBlks) * cAlign;
                const int64_t seamBlks = std::min<int64_t>(cores, n);
                const int64_t seamRows = CeilDiv64(n, seamBlks);
                const bool seamWins = (seamBlks >= 2) &&
                    ((stepRows - seamRows) * c >= 1536 ||
                     (stepBlks <= 8 && (stepRows - seamRows) * c >= 768) ||
                     stepBlks <= 4);
                if (seamWins) {
                    rowStep = 1;
                    needSeam = 1U;
                } else {
                    rowStep = cAlign;
                }
            }
        }
        const int64_t rowGroups = CeilDiv64(n, rowStep);
        int64_t actBlocks = std::min<int64_t>(cores, rowGroups);
        if (c >= 2 && c <= 64 && k <= 64 && !needSeam && rowStep == 1) {
            // ProcessBatchC64PipeV processes up to 16 rows/batch on 100% PIPE_V!
            // Use 4 rows/core for C >= 48 (16x64 -> 4 cores!) and 8 rows/core for C < 48!
            const int64_t rPerCore = (c >= 48) ? 4 : 8;
            const int64_t targetBlks = std::max<int64_t>(2, CeilDiv64(n, rPerCore));
            actBlocks = std::min<int64_t>(actBlocks, targetBlks);
        }
        const int64_t rowsPerBlk = CeilDiv64(rowGroups, actBlocks) * rowStep;
        uint32_t rowBatchB = 1U;
        if (c == 1 && k <= 64 && !needSeam && !fastPack) {
            const int64_t limX = 2048;
            const int64_t limT = (k > 0) ? (2048 / k) : 256;
            rowBatchB = static_cast<uint32_t>(std::min<int64_t>(rowsPerBlk, std::min<int64_t>(256, std::min<int64_t>(limX, limT))));
            if (rowBatchB < 1U) rowBatchB = 1U;
        } else if (c <= 1024) {
            const uint32_t rStride = static_cast<uint32_t>(AlignUp64(c, 64));
            const uint32_t kStride = (k > 64 && k <= 1024) ? static_cast<uint32_t>(AlignUp64(k, 64)) : rStride;
            const uint32_t maxStride = (kStride > rStride) ? kStride : rStride;
            rowBatchB = std::min<uint32_t>(
                static_cast<uint32_t>(std::min<int64_t>(rowsPerBlk, 4096 / maxStride)), 64U);
            if (rowBatchB < 1U) rowBatchB = 1U;
        }
        const int64_t slotFloats = (reduction == 0U) ? AlignUp64(rowsPerBlk, 16) : 8;
        const int64_t lossWsBytes = AlignUp64(actBlocks * slotFloats * 4, 32);
        const int64_t seamWsBytes = fastPack ? AlignUp64(n * cAl8 * 4, 32) : (needSeam ? (actBlocks * 64) : 0);

        d->meta0 = (reduction & 3U) | (0U << 2) | (cAligned8 << 6) | (needSeam << 7) | (fastPack << 8);
        d->blockDim = static_cast<uint32_t>(actBlocks);
        d->paramA = rowBatchB;
        d->paramB = static_cast<uint32_t>(rowsPerBlk);
        d->tileCap = static_cast<uint32_t>(std::min<int64_t>(cAl64, 2048));
        const int64_t syncWsBytes = actBlocks * 32;
        ws[0] = static_cast<size_t>(libWs + lossWsBytes + seamWsBytes + syncWsBytes);
        ctx->SetBlockDim(static_cast<uint32_t>(actBlocks));
        ctx->SetScheduleMode(1);
        ctx->SetTilingKey(GET_TPL_TILING_KEY(static_cast<uint64_t>(MML_TPL_MIX_REDUCE)));
        return ge::GRAPH_SUCCESS;
    }

    // ------------------------------------------------------------------------
    // 3. STREAM_HUGE: Non-resident C > 16384 (arbitrary C, arbitrary K!)
    // ------------------------------------------------------------------------
    static std::atomic<uint64_t> g_mmlStreamSyncEpoch{1ULL};
    const uint64_t sEp = g_mmlStreamSyncEpoch.fetch_add(1ULL, std::memory_order_relaxed);
    d->pad2 = (0x9E3779B97F4A7C15ULL ^ (sEp * 0xBF58476D1CE4E5B9ULL)) | 1ULL;
    d->pad3 = (0xD1B54A32D192ED03ULL ^ ((sEp + 0x517CC1B727220A95ULL) * 0x94D049BB133111EBULL)) | 1ULL;
    const int64_t libWs = static_cast<int64_t>(platform.GetLibApiWorkSpaceSize());
    const int64_t tileCap = 8192;
    if (n >= 1 && n <= 20 && (cores / n) >= 2 && c <= 0x7FFFFFFFLL) {
        const int64_t P = cores / n;
        const int64_t sliceAl = AlignUp64(CeilDiv64(c, P), 64);
        const int64_t blocks = n * P;
        const uint32_t needSeam = (cAligned8 == 0U) ? 1U : 0U;
        const int64_t lossWsBytes = AlignUp64(blocks * 32, 32);
        const int64_t seamWsBytes = needSeam ? (blocks * 64) : 0;
        const int64_t sampleWsBytes = AlignUp64(blocks * 64, 32);
        d->meta0 = (reduction & 3U) | (2U << 2) | (cAligned8 << 6) | (needSeam << 7);
        d->blockDim = static_cast<uint32_t>(blocks);
        d->paramA = static_cast<uint32_t>(P);
        d->paramB = static_cast<uint32_t>(sliceAl);
        d->tileCap = static_cast<uint32_t>(tileCap);
        const int64_t syncWsBytes = 4 * (blocks + 1) * 32;
        ws[0] = static_cast<size_t>(libWs + lossWsBytes + seamWsBytes + sampleWsBytes + syncWsBytes);
        ctx->SetBlockDim(static_cast<uint32_t>(blocks));
        ctx->SetScheduleMode(1);
        ctx->SetTilingKey(GET_TPL_TILING_KEY(static_cast<uint64_t>(MML_TPL_STREAM_HUGE)));
        return ge::GRAPH_SUCCESS;
    }

    int64_t rowStep = 1;
    uint32_t needSeam = 0U;
    if (!cAligned8 && n > 1) {
        int64_t cAlign = ((c & 3LL) == 0LL) ? 2 : (((c & 1LL) == 0LL) ? 4 : 8);
        if (CeilDiv64(n, cAlign) >= std::min<int64_t>(cores, 16)) {
            rowStep = cAlign;
        } else {
            needSeam = 1U;
        }
    }
    const int64_t rowGroups = CeilDiv64(n, rowStep);
    const int64_t blocks = std::min<int64_t>(cores, rowGroups);
    const int64_t rowsPerBlk = CeilDiv64(rowGroups, blocks) * rowStep;
    if (blocks <= 1) needSeam = 0U;
    const int64_t slotFloats = (reduction == 0U) ? AlignUp64(rowsPerBlk, 8) : 8;
    const int64_t lossWsBytes = AlignUp64(blocks * slotFloats * 4, 32);
    const int64_t seamWsBytes = needSeam ? (n * 64) : 0;

    d->meta0 = (reduction & 3U) | ((blocks > 1 ? 1U : 0U) << 2) | (cAligned8 << 6) | (needSeam << 7);
    d->blockDim = static_cast<uint32_t>(blocks);
    d->paramA = 1U;
    d->paramB = static_cast<uint32_t>(rowsPerBlk);
    d->tileCap = static_cast<uint32_t>(tileCap);
    const int64_t syncWsBytes = (blocks > 1) ? (blocks * 32) : 0;
    ws[0] = (blocks > 1) ? static_cast<size_t>(libWs + lossWsBytes + seamWsBytes + syncWsBytes) : 0;
    ctx->SetBlockDim(static_cast<uint32_t>(blocks));
    ctx->SetScheduleMode(blocks > 1 ? 1 : 0);
    ctx->SetTilingKey(GET_TPL_TILING_KEY(static_cast<uint64_t>(MML_TPL_STREAM_HUGE)));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus Parse(gert::TilingParseContext*) { return ge::GRAPH_SUCCESS; }
struct MultilabelMarginLossCompileInfo {};
IMPL_OP_OPTILING(MultilabelMarginLoss)
    .Tiling(MultilabelMarginLossTilingFunc)
    .TilingParse<MultilabelMarginLossCompileInfo>(Parse);

} // namespace optiling
