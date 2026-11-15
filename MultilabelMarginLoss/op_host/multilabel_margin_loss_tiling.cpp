#include <algorithm>
#include <cstring>
#include <limits>
#include "register/op_def_registry.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/multilabel_margin_loss_tiling_data.h"
#include "../op_kernel/multilabel_margin_loss_tiling_key.h"
namespace optiling {
namespace {
uint64_t CeilDiv(uint64_t a, uint64_t b) { return a / b + (a % b != 0); }
uint64_t Gcd(uint64_t a, uint64_t b)
{
    while (b != 0) { const uint64_t r = a % b; a = b; b = r; }
    return a;
}
}
static ge::graphStatus MultilabelMarginLossTilingFunc(gert::TilingContext* context)
{
    const auto* xShape = context->GetInputShape(0);
    const auto* tShape = context->GetInputShape(1);
    const auto* xDesc = context->GetInputDesc(0);
    const auto* tDesc = context->GetInputDesc(1);
    if (xShape == nullptr || tShape == nullptr || xDesc == nullptr || tDesc == nullptr ||
        context->GetPlatformInfo() == nullptr) { return ge::GRAPH_FAILED; }
    const auto& x = xShape->GetStorageShape();
    const auto& target = tShape->GetStorageShape();
    const size_t rank = x.GetDimNum();
    if ((rank != 1 && rank != 2) || rank != target.GetDimNum() || tDesc->GetDataType() != ge::DT_INT32 ||
        xDesc->GetStorageFormat() != ge::FORMAT_ND || tDesc->GetStorageFormat() != ge::FORMAT_ND) {
        return ge::GRAPH_FAILED;
    }
    for (size_t i = 0; i < rank; ++i) {
        if (x.GetDim(i) < 0 || x.GetDim(i) != target.GetDim(i)) { return ge::GRAPH_FAILED; }
    }
    uint32_t mode = MLML_FP32;
    const auto dtype = xDesc->GetDataType();
    if (dtype == ge::DT_FLOAT16) { mode = MLML_FP16; }
    else if (dtype == ge::DT_BF16) { mode = MLML_BF16; }
    else if (dtype != ge::DT_FLOAT) { return ge::GRAPH_FAILED; }
    const auto* attrs = context->GetAttrs();
    const char* reduction = attrs == nullptr ? nullptr : attrs->GetAttrPointer<char>(0);
    if (reduction == nullptr) { reduction = "mean"; }
    uint32_t reductionId = 1;
    if (std::strcmp(reduction, "none") == 0) { reductionId = 0; }
    else if (std::strcmp(reduction, "sum") == 0) { reductionId = 2; }
    else if (std::strcmp(reduction, "mean") != 0) { return ge::GRAPH_FAILED; }
    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    const uint32_t cores = platform.GetCoreNumAiv();
    uint64_t ubBytes = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubBytes);
    if (cores == 0 || ubBytes <= 8192) { return ge::GRAPH_FAILED; }
    auto* data = context->GetTilingData<MultilabelMarginLossTilingData>();
    auto* workspace = context->GetWorkspaceSizes(1);
    if (data == nullptr || workspace == nullptr) { return ge::GRAPH_FAILED; }
    data->rows = rank == 1 ? 1 : static_cast<uint64_t>(x.GetDim(0));
    data->columns = static_cast<uint64_t>(x.GetDim(rank - 1));
    if (data->columns > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) ||
        (data->columns != 0 && data->rows > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) /
            (data->columns * sizeof(int32_t)))) { return ge::GRAPH_FAILED; }
    const uint64_t elemBytes = dtype == ge::DT_FLOAT ? 4 : 2;
    const uint64_t rawCapacity = std::min<uint64_t>(4096, (ubBytes - 8192) / (40 + elemBytes)) / 64 * 64;
    if (rawCapacity < 64) { return ge::GRAPH_FAILED; }
    uint64_t capacity = 64;
    while (capacity * 2 <= rawCapacity) { capacity *= 2; }
    data->tileElems = static_cast<uint32_t>(CeilDiv(std::max<uint64_t>(1,
        std::min(capacity, data->columns)), 64) * 64);
    // Power-of-two tiles support complete vector sorting with bounded proposal scratch.
    uint32_t power = 64;
    while (power < data->tileElems && power < capacity) { power *= 2; }
    if (power <= capacity) { data->tileElems = power; }
    if (data->columns < 256) {
        mode += MLML_SIMPLE_FP32;
        data->tileElems = static_cast<uint32_t>(CeilDiv(std::max<uint64_t>(1, data->columns), 64) * 64);
    }
    if (data->columns == 1) {
        mode += MLML_BATCH_FP32 - MLML_SIMPLE_FP32;
        data->tileElems = static_cast<uint32_t>(std::min<uint64_t>(2048, rawCapacity));
    }
    if (data->rows >= 1024 && data->columns >= 2 && data->columns <= 64 &&
        64 * data->columns <= rawCapacity) {
        mode += MLML_BATCH_FP32 - MLML_SIMPLE_FP32;
        data->tileElems = static_cast<uint32_t>(64 * data->columns);
    }
    if ((data->rows >= 1024 || (dtype == ge::DT_FLOAT && data->rows >= 64)) &&
        data->columns >= 65 && data->columns <= 255) {
        const uint32_t batchRows = data->columns <= 127 ? 32 : 16;
        const uint64_t batchElems = CeilDiv(batchRows * data->columns, 64) * 64;
        if (batchElems <= rawCapacity) {
            mode = batchRows == 32 ? MLML_BATCH32_FP32 : MLML_BATCH16_FP32;
            if (dtype == ge::DT_FLOAT16) { mode = batchRows == 32 ? MLML_BATCH32_FP16 : MLML_BATCH16_FP16; }
            else if (dtype == ge::DT_BF16) { mode = batchRows == 32 ? MLML_BATCH32_BF16 : MLML_BATCH16_BF16; }
            data->tileElems = static_cast<uint32_t>(batchElems);
        }
        uint32_t pitch = 64;
        while (pitch < data->columns) { pitch *= 2; }
        if ((dtype == ge::DT_FLOAT || (dtype == ge::DT_BF16 && reductionId == 0)) &&
            data->columns >= 129 && batchRows * pitch <= rawCapacity) {
            mode = MLML_SORTED_BATCH_FP32;
            data->tileElems = batchRows * pitch;
        }
    }
    if (dtype == ge::DT_FLOAT && data->rows >= 1024 && data->columns >= 256 &&
        data->columns <= 511 && rawCapacity >= 4096) {
        mode = MLML_SORTED_BATCH_FP32;
        data->tileElems = 4096;  // Eight rows, 512-class pitch.
    }
    const bool tinyBatch = dtype == ge::DT_FLOAT && data->rows >= 4 && data->rows <= 8 &&
        data->columns >= 4 && data->columns <= 8;
    if (tinyBatch) {
        mode = MLML_BATCH_FP32;
        data->tileElems = static_cast<uint32_t>(64 * data->columns);
    }
    const bool tinyPairs = dtype == ge::DT_FLOAT && data->rows >= 2 && data->rows <= 8 &&
        data->columns >= 4 && data->columns <= 8 && rawCapacity >= 512;
    if (tinyPairs) {
        mode = MLML_TINY_PAIRS_FP32;
        data->tileElems = 512;
    }
    if (data->columns > data->tileElems && data->rows > 0 && data->rows <= cores / 2 &&
        data->columns % 8 == 0) {
        uint32_t lanes = 1;
        const uint32_t available = static_cast<uint32_t>(std::min<uint64_t>(8, cores / data->rows));
        while (lanes * 2 <= available) { lanes *= 2; }
        const uint64_t wanted = CeilDiv(data->columns, lanes);
        uint32_t tile = 64;
        while (tile < wanted && tile < capacity) { tile *= 2; }
        // Keep enough tiles for the selected lanes without multiplying the
        // outer non-target tiles and the inner whole-row target queries.
        data->tileElems = tile;
    }
    if (data->columns > data->tileElems && data->rows == 1 && data->columns % 8 != 0) {
        // Preserve the established lane count for unaligned wide rows.
        // Rounding a larger tile up can halve the lanes and hurt short prefixes.
        data->tileElems = static_cast<uint32_t>(std::min<uint64_t>(data->tileElems, 1024));
    }
    // Core boundaries own complete 32-byte blocks of both output tensors.
    uint64_t group = data->columns == 0 ? 1 : 8 / Gcd(8, data->columns);
    if (reductionId == 0) { group = group / Gcd(group, 32 / elemBytes) * (32 / elemBytes); }
    const uint64_t groups = CeilDiv(data->rows, group);
    data->rowsPerCore = std::max<uint64_t>(1, CeilDiv(groups, cores)) * group;
    data->coreCount = static_cast<uint32_t>(std::max<uint64_t>(1, CeilDiv(data->rows, data->rowsPerCore)));
    if (tinyBatch || tinyPairs) {
        data->rowsPerCore = data->rows;
        data->coreCount = 1;
    }
    if (dtype == ge::DT_FLOAT && data->rows >= 64 && data->rows < 1024 &&
        data->rowsPerCore <= 8 && data->columns >= 65 && data->columns <= 255) {
        uint32_t pitch = 64;
        while (pitch < data->columns) { pitch *= 2; }
        const bool sortedEight = mode == MLML_SORTED_BATCH_FP32;
        data->tileElems = sortedEight ? 8 * pitch :
            static_cast<uint32_t>(CeilDiv(8 * data->columns, 64) * 64);
        mode = sortedEight ? MLML_SORTED_BATCH8_FP32 : MLML_BATCH8_FP32;
    }
    if (dtype == ge::DT_FLOAT && data->rows >= 8 && data->rows < 1024 &&
        data->rowsPerCore >= 8 &&
        data->columns >= 9 && data->columns <= 64) {
        const uint32_t batchRows = data->rowsPerCore <= 8 ? 8 :
            (data->rowsPerCore <= 16 ? 16 : (data->rowsPerCore <= 32 ? 32 : 64));
        const uint64_t elems = CeilDiv(batchRows * data->columns, 64) * 64;
        if (elems <= rawCapacity) {
            mode = batchRows == 8 ? MLML_BATCH8_FP32 :
                (batchRows == 16 ? MLML_BATCH16_FP32 :
                    (batchRows == 32 ? MLML_BATCH32_FP32 : MLML_BATCH_FP32));
            data->tileElems = static_cast<uint32_t>(elems);
        }
    }
    data->reduction = reductionId;
    data->lanesPerRow = 1;
    data->rowPhases = 1;
    // Neighboring unaligned count rows may share a 32-byte write footprint.
    // Two parity phases separate their writes while distributing the row work
    // over more cores. Reduction=none publishes aligned private losses before
    // a separate, block-owned output pass.
    const bool phaseType = dtype == ge::DT_FLOAT ?
        (data->rows >= 8 || (data->rows >= 3 && data->columns >= 2048)) :
        (data->rows >= 16 && reductionId == 0);
    if (phaseType && mode != MLML_SORTED_BATCH_FP32 && data->columns >= 256 &&
        data->columns % 8 != 0) {
        const uint64_t looseRows = std::max<uint64_t>(1, CeilDiv(data->rows, cores));
        if (looseRows * 2 <= data->rowsPerCore) {
            data->rowPhases = 2;
            data->rowsPerCore = looseRows;
            data->coreCount = static_cast<uint32_t>(CeilDiv(data->rows, looseRows));
        }
    }
    // Few wide rows can distribute independent target-label terms across vector cores.
    // Resident counts have one owner. Wide tiles publish counts before the loss merge.
    if (data->rows > 0 && data->rows < cores && data->columns >= 512 &&
        (data->columns % 8 == 0 || data->rows == 1)) {
        uint32_t available = static_cast<uint32_t>(std::min<uint64_t>(8, cores / data->rows));
        if (data->columns > data->tileElems) {
            available = static_cast<uint32_t>(std::min<uint64_t>(available, CeilDiv(data->columns, data->tileElems)));
        }
        uint32_t lanes = 1;
        while (lanes * 2 <= available) { lanes *= 2; }
        if (lanes > 1) {
            data->lanesPerRow = lanes;
            data->rowsPerCore = 1;
            data->coreCount = static_cast<uint32_t>(data->rows) * lanes;
        }
    }
    data->inverseColumns = data->columns == 0 ? 0.0f : 1.0f / static_cast<float>(data->columns);
    data->inverseRows = data->rows == 0 ? 0.0f : 1.0f / static_cast<float>(data->rows);
    const uint64_t userWorkspace = data->rowPhases > 1 && reductionId == 0 ? data->rows * 32 :
        (data->columns != 1 && data->coreCount > 1 && (reductionId != 0 || data->lanesPerRow > 1) ?
            data->coreCount * 32 : 0);
    // The generated CANN 9.1 kernel wrapper places user workspace after the system reservation.
    workspace[0] = userWorkspace == 0 ? 0 : userWorkspace + platform.GetLibApiWorkSpaceSize();
    context->SetBlockDim(data->coreCount);
    context->SetTilingKey(GET_TPL_TILING_KEY(mode));
    return ge::GRAPH_SUCCESS;
}
static ge::graphStatus TilingParseForMultilabelMarginLoss(gert::TilingParseContext*) { return ge::GRAPH_SUCCESS; }
struct MultilabelMarginLossCompileInfo {};
IMPL_OP_OPTILING(MultilabelMarginLoss).Tiling(MultilabelMarginLossTilingFunc)
    .TilingParse<MultilabelMarginLossCompileInfo>(TilingParseForMultilabelMarginLoss);
}  // namespace optiling
