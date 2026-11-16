#include <algorithm>
#include <cstdint>
#include <limits>
#include <cstring>
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "../op_kernel/ctc_loss_v2_tiling_data.h"
#include "../op_kernel/ctc_loss_v2_tiling_key.h"

namespace optiling {
static ge::graphStatus CtcLossV2TilingFunc(gert::TilingContext* context)
{
    const auto* x = context->GetInputShape(0);
    const auto* labels = context->GetInputShape(1);
    const auto* il = context->GetInputShape(2);
    const auto* tl = context->GetInputShape(3);
    const auto* out = context->GetOutputShape(1);
    const auto* loss = context->GetOutputShape(0);
    const auto* attrs = context->GetAttrs();
    auto* td = context->GetTilingData<CtcLossV2TilingData>();
    if (!x || !labels || !il || !tl || !out || !loss || !attrs || !td ||
        !context->GetPlatformInfo()) return ge::GRAPH_FAILED;
    const auto& xs = x->GetStorageShape();
    const auto& ys = labels->GetStorageShape();
    const auto& os = out->GetStorageShape();
    const auto& ls = loss->GetStorageShape();
    if (xs.GetDimNum() != 3 || os.GetDimNum() != 3 || ls.GetDimNum() != 1 ||
        (ys.GetDimNum() != 1 && ys.GetDimNum() != 2)) return ge::GRAPH_FAILED;
    const int64_t t = xs.GetDim(0), n = xs.GetDim(1), c = xs.GetDim(2);
    const int64_t u = os.GetDim(2);
    if (t < 0 || n < 0 || c <= 0 || c > 0x3fffffff || u <= 0 || u > 0x3fffffff ||
        (u & 1) == 0 || os.GetDim(0) != n || os.GetDim(1) != t || ls.GetDim(0) != n ||
        il->GetStorageShape().GetShapeSize() != n || tl->GetStorageShape().GetShapeSize() != n ||
        (ys.GetDimNum() == 2 && (ys.GetDim(0) != n || ys.GetDim(1) < (u - 1) / 2))) {
        return ge::GRAPH_FAILED;
    }
    if ((n && t > std::numeric_limits<int64_t>::max() / n) ||
        (n && t && std::max(c, u) > std::numeric_limits<int64_t>::max() / n / t / 4)) {
        return ge::GRAPH_FAILED;
    }
    const auto dtype = context->GetInputDesc(1)->GetDataType();
    if (context->GetInputDesc(0)->GetDataType() != ge::DT_FLOAT ||
        (dtype != ge::DT_INT32 && dtype != ge::DT_INT64) ||
        (context->GetInputDesc(2)->GetDataType() != ge::DT_INT32 &&
         context->GetInputDesc(2)->GetDataType() != ge::DT_INT64) ||
        (context->GetInputDesc(3)->GetDataType() != ge::DT_INT32 &&
         context->GetInputDesc(3)->GetDataType() != ge::DT_INT64) ||
        context->GetOutputDesc(0)->GetDataType() != ge::DT_FLOAT ||
        context->GetOutputDesc(1)->GetDataType() != ge::DT_FLOAT) return ge::GRAPH_FAILED;
    const auto* blank = attrs->GetInt(0);
    const auto* reduction = attrs->GetStr(1);
    const auto* zero = attrs->GetBool(2);
    if (!blank || *blank < 0 || *blank >= c || !zero ||
        (reduction && std::strcmp(reduction, "mean") && std::strcmp(reduction, "sum") &&
         std::strcmp(reduction, "none"))) return ge::GRAPH_FAILED;
    platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
    uint64_t ub = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub);
    const uint64_t pitch = ((u + 7) / 8 + 1) * 8;
    const uint64_t cpitch = (c + 7) / 8 * 8;
    const uint64_t targetBytes = std::max<uint64_t>(32, (((u - 1) / 2) *
        (dtype == ge::DT_INT64 ? 8 : 4) + 31) / 32 * 32);
    uint64_t fixed = 12 * pitch * 4 + targetBytes + 256;
    if (fixed + cpitch * 4 > ub || platform.GetCoreNumAiv() == 0) return ge::GRAPH_FAILED;
    uint64_t outputRows = 0;
    const uint64_t wantedRows = std::max<int64_t>(2, t);
    if (wantedRows <= 4095 && wantedRows * pitch * 4 + fixed + cpitch * 4 <= ub) {
        outputRows = wantedRows;
    } else {
        outputRows = std::min<uint64_t>(64, (ub - fixed - cpitch * 4) / (pitch * 4));
        if (outputRows < 2) outputRows = 0;
    }
    fixed += outputRows * pitch * 4;
    *td = {};
    td->time = t;
    td->batch = n;
    td->classes = c;
    td->targetStride = ys.GetDimNum() == 2 ? ys.GetDim(1) : 0;
    td->outputElements = n * t * u;
    td->blank = *blank;
    td->states = u;
    td->statePitch = pitch;
    td->classPitch = cpitch;
    td->cacheRows = std::max<uint64_t>(1, std::min<uint64_t>(
        std::min<int64_t>(std::max<int64_t>(t, 1), 4095), (ub - fixed) / (cpitch * 4)));
    td->targetBytes = targetBytes;
    td->zeroInfinity = *zero;
    td->packedTargets = ys.GetDimNum() == 1;
    td->outputCacheRows = outputRows;
    context->SetBlockDim(std::max<int64_t>(1, std::min<int64_t>(n, platform.GetCoreNumAiv())));
    const bool reuseShift = u <= 64;
    if (u == 1) {
        context->SetTilingKey(GET_TPL_TILING_KEY(CTCLOSSV2_TPL_SCH_MODE_0));
    } else if (n == 1 && t >= 2 && t < 16 && u <= 64 &&
               outputRows >= t && td->cacheRows >= t) {
        context->SetTilingKey(GET_TPL_TILING_KEY(CTCLOSSV2_TPL_SCH_MODE_8));
    } else if (t >= 16 && t <= 64 && u <= 64 && t * cpitch <= 4096) {
        if (n <= platform.GetCoreNumAiv()) {
            context->SetTilingKey(GET_TPL_TILING_KEY(CTCLOSSV2_TPL_SCH_MODE_7));
        } else if (t >= 56) {
            context->SetTilingKey(GET_TPL_TILING_KEY(CTCLOSSV2_TPL_SCH_MODE_9));
        } else {
            context->SetTilingKey(GET_TPL_TILING_KEY(CTCLOSSV2_TPL_SCH_MODE_5));
        }
    } else if (td->cacheRows >= 2 && td->cacheRows < t) {
        context->SetTilingKey(reuseShift
            ? GET_TPL_TILING_KEY(CTCLOSSV2_TPL_SCH_MODE_6)
            : GET_TPL_TILING_KEY(CTCLOSSV2_TPL_SCH_MODE_3));
    } else {
        context->SetTilingKey(reuseShift
            ? GET_TPL_TILING_KEY(CTCLOSSV2_TPL_SCH_MODE_4)
            : GET_TPL_TILING_KEY(CTCLOSSV2_TPL_SCH_MODE_1));
    }
    auto* ws = context->GetWorkspaceSizes(1);
    if (!ws) return ge::GRAPH_FAILED;
    ws[0] = 0;
    return ge::GRAPH_SUCCESS;
}

struct CtcLossV2CompileInfo {};
static ge::graphStatus ParseCtcLossV2(gert::TilingParseContext*) { return ge::GRAPH_SUCCESS; }
IMPL_OP_OPTILING(CtcLossV2).Tiling(CtcLossV2TilingFunc).TilingParse<CtcLossV2CompileInfo>(ParseCtcLossV2);
} // namespace optiling
