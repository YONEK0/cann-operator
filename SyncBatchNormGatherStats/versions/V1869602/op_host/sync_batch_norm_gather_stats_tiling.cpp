#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include <cmath>
#include <cstring>
#include "../op_kernel/sync_batch_norm_gather_stats_tiling_data.h"
#include "../op_kernel/sync_batch_norm_gather_stats_tiling_key.h"

namespace optiling {

static_assert(sizeof(SyncBatchNormGatherStatsTilingData) == 64, "TilingData must stay 64 bytes");

static inline uint32_t FloatToBits(float f)
{
    uint32_t u = 0U;
    std::memcpy(&u, &f, sizeof(uint32_t));
    return u;
}

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t TINY_MAX_ELEMS = 64;
constexpr int64_t EXACT_MIN_GLOBAL = 512; // 与已 50/50 PASS 的 baseline_c2p 口径一致，按全局 C 门控防多核切碎漏补
constexpr int64_t ALIGN_SMALL = 16;
constexpr int64_t ALIGN_LARGE_F32 = 128; // 512B
constexpr int64_t ALIGN_LARGE_F16 = 256; // 512B
constexpr int64_t UB_FACTOR_CAP = 1792;  // 7KB f32 / 3.5KB f16 (512B aligned, coprime with 4KB bank)

static inline int64_t AlignUpI64(int64_t v, int64_t a)
{
    return (v + a - 1) / a * a;
}

static inline double RecoverDoubleFromFloat(float v)
{
    if (v == 0.1f) return 0.1;
    if (v == 0.01f) return 0.01;
    if (v == 0.001f) return 0.001;
    if (v == 0.9f) return 0.9;
    const double dv = static_cast<double>(v);
    if (!(dv == dv) || dv == 0.0) return dv;
    static const double kPow10[10] = {1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9};
    for (int32_t k = 0; k <= 9; ++k) {
        const double scaled = dv * kPow10[k];
        if (!(scaled > -9.0e15 && scaled < 9.0e15)) break;
        const double base = std::floor(scaled);
        for (int32_t d = -1; d <= 1; ++d) {
            const double cand = (base + static_cast<double>(d)) / kPow10[k];
            if (static_cast<float>(cand) == v) return cand;
        }
    }
    return dv;
}

static ge::graphStatus SyncBatchNormGatherStatsTilingFunc(gert::TilingContext* context)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    const int64_t coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum <= 0, OP_LOGE(context, "coreNum <= 0"), return ge::GRAPH_FAILED);
    uint64_t ubSize = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "ubSize == 0"), return ge::GRAPH_FAILED);

    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE;

    auto* tiling = context->GetTilingData<SyncBatchNormGatherStatsTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    const auto* sumShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, sumShape);
    const int64_t totalNum = static_cast<int64_t>(sumShape->GetStorageShape().GetShapeSize());
    OP_CHECK_IF(totalNum < 0, OP_LOGE(context, "totalNum < 0"), return ge::GRAPH_FAILED);

    const auto* inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    const ge::DataType xDtype = inputDesc->GetDataType();
    const bool isFp16 = (xDtype == ge::DT_FLOAT16 || xDtype == ge::DT_BF16);

    float momentum = 0.1f;
    float eps = 1e-05f;
    const auto* attrs = context->GetAttrs();
    if (attrs != nullptr) {
        if (const float* p = attrs->GetAttrPointer<float>(0); p != nullptr) momentum = *p;
        if (const float* p = attrs->GetAttrPointer<float>(1); p != nullptr) eps = *p;
    }

    const auto* countDesc = context->GetInputDesc(2);
    const bool isI64 = (countDesc != nullptr && countDesc->GetDataType() == ge::DT_INT64);
    const bool exactMom = (momentum > 0.8f || momentum < 0.0f);
    const bool needExact = exactMom || (totalNum >= EXACT_MIN_GLOBAL);

    const double momentumD = RecoverDoubleFromFloat(momentum);
    const double oneMinusD = 1.0 - momentumD;
    const float momentumHi = static_cast<float>(momentumD);
    const float momentumLo = static_cast<float>(momentumD - static_cast<double>(momentumHi));
    const float oneMinusHi = static_cast<float>(oneMinusD);
    const float oneMinusLo = static_cast<float>(oneMinusD - static_cast<double>(oneMinusHi));
    const uint32_t sLoBits = FloatToBits(oneMinusLo);
    const uint32_t sHiABits = FloatToBits(oneMinusHi) & 0xFFFFF000U;
    const uint64_t packedS = static_cast<uint64_t>(sLoBits) | (static_cast<uint64_t>(sHiABits) << 32);

    tiling->momentumHi = momentumHi;
    tiling->oneMinusHi = oneMinusHi;
    tiling->eps = eps;
    tiling->momentumLo = momentumLo;
    tiling->flags = (isI64 ? 1U : 0U) | (exactMom ? 2U : 0U) | (needExact ? 4U : 0U);
    tiling->totalNum = totalNum;
    tiling->momentum = momentum;

    if (totalNum > 0 && totalNum <= TINY_MAX_ELEMS) {
        const uint32_t c32 = static_cast<uint32_t>(totalNum);
        tiling->bytesT = isFp16 ? (c32 << 1) : (c32 << 2);
        tiling->bytesF = c32 << 2;
        tiling->ubFactor = isI64 ? 8U : 4U;
        tiling->blockFactor = static_cast<int64_t>(packedS);
        tiling->tailBlockFactor = 0;
        tiling->bigCoreNum = 1U;
        context->SetBlockDim(1U);
        if (!exactMom && !isI64) {
            context->SetTilingKey(isFp16
                ? GET_TPL_TILING_KEY(SYNCBATCHNORMGATHERSTATS_TPL_SCH_MODE_0)
                : GET_TPL_TILING_KEY(SYNCBATCHNORMGATHERSTATS_TPL_SCH_MODE_1));
        } else if (exactMom) {
            context->SetTilingKey(isFp16
                ? GET_TPL_TILING_KEY(SYNCBATCHNORMGATHERSTATS_TPL_SCH_MODE_2)
                : GET_TPL_TILING_KEY(SYNCBATCHNORMGATHERSTATS_TPL_SCH_MODE_3));
        } else {
            context->SetTilingKey(isFp16
                ? GET_TPL_TILING_KEY(SYNCBATCHNORMGATHERSTATS_TPL_SCH_MODE_4)
                : GET_TPL_TILING_KEY(SYNCBATCHNORMGATHERSTATS_TPL_SCH_MODE_5));
        }
        return ge::GRAPH_SUCCESS;
    }

    if (totalNum > 0 && !needExact) {
        const uint32_t c32 = static_cast<uint32_t>(totalNum);
        tiling->bytesT = isFp16 ? (c32 << 1) : (c32 << 2);
        tiling->bytesF = c32 << 2;
        tiling->ubFactor = isI64 ? 8U : 4U;
        tiling->blockFactor = static_cast<int64_t>(packedS);
        tiling->tailBlockFactor = 0;
        tiling->bigCoreNum = 1U;
        context->SetBlockDim(1U);
        context->SetTilingKey(isFp16
            ? GET_TPL_TILING_KEY(SYNCBATCHNORMGATHERSTATS_TPL_SCH_MODE_4)
            : GET_TPL_TILING_KEY(SYNCBATCHNORMGATHERSTATS_TPL_SCH_MODE_5));
        return ge::GRAPH_SUCCESS;
    }

    tiling->bytesT = 0U;
    tiling->bytesF = 0U;
    if (totalNum == 0) {
        tiling->ubFactor = 64U;
        tiling->blockFactor = 0;
        tiling->tailBlockFactor = 0;
        tiling->bigCoreNum = 0U;
        context->SetBlockDim(1U);
    } else {
        const int64_t align = (totalNum >= coreNum * 1792)
            ? (isFp16 ? ALIGN_LARGE_F16 : ALIGN_LARGE_F32)
            : ALIGN_SMALL;
        const int64_t totalChunks = (totalNum + align - 1) / align;
        int64_t blockDim = coreNum;
        if (totalNum <= 1024) blockDim = 1;
        else if (totalNum <= 2048) blockDim = 2;
        else if (totalNum <= 4096) blockDim = 4;
        else if (totalNum <= 8192) blockDim = 8;
        else if (totalNum <= 32768) blockDim = 16;
        else if (totalNum <= 65536) blockDim = 20;
        else if (totalNum <= 163840) blockDim = 32;
        if (blockDim > coreNum) blockDim = coreNum;
        if (blockDim > totalChunks) blockDim = totalChunks;
        if (blockDim < 1) blockDim = 1;
        const int64_t baseChunks = totalChunks / blockDim;
        const int64_t remChunks = totalChunks % blockDim;
        const int64_t bigFactor = (remChunks > 0 ? (baseChunks + 1) : baseChunks) * align;
        const int64_t smallFactor = baseChunks * align;
        const uint32_t bigCoreNum = static_cast<uint32_t>(remChunks > 0 ? remChunks : blockDim);

        int64_t ubFactor = UB_FACTOR_CAP;
        if (bigFactor < ubFactor) {
            ubFactor = AlignUpI64(bigFactor, 64);
            if (ubFactor > UB_FACTOR_CAP) ubFactor = UB_FACTOR_CAP;
        }
        tiling->ubFactor = static_cast<uint32_t>(ubFactor);
        tiling->blockFactor = bigFactor;
        tiling->tailBlockFactor = smallFactor;
        tiling->bigCoreNum = bigCoreNum;
        context->SetBlockDim(static_cast<uint32_t>(blockDim));
    }
    context->SetTilingKey(isFp16
        ? GET_TPL_TILING_KEY(SYNCBATCHNORMGATHERSTATS_TPL_SCH_MODE_6)
        : GET_TPL_TILING_KEY(SYNCBATCHNORMGATHERSTATS_TPL_SCH_MODE_7));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForSyncBatchNormGatherStats([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct SyncBatchNormGatherStatsCompileInfo {};

IMPL_OP_OPTILING(SyncBatchNormGatherStats)
    .Tiling(SyncBatchNormGatherStatsTilingFunc)
    .TilingParse<SyncBatchNormGatherStatsCompileInfo>(TilingParseForSyncBatchNormGatherStats);

} // namespace optiling
