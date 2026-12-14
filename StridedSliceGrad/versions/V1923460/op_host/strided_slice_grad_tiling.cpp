#include <cstring>
#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/strided_slice_grad_tiling_data.h"
#include "../op_kernel/strided_slice_grad_tiling_key.h"

namespace optiling {

struct EstPlan4D {
    int32_t cr;
    int32_t cn0;
    int32_t totActRows;
    int32_t nPlanes;
};

static EstPlan4D EstimateCollapsedPlan4D(
    int32_t rank, int32_t dyRank, int32_t specLen,
    const int32_t* outD, const int32_t* dyD, uint32_t sMask, int64_t dyTotal)
{
    int32_t cr = 0;
    int32_t dyIdx = dyRank - 1;
    int32_t cn0 = 1;
    int32_t cn1 = 1;
    bool prevFull = false;
    bool prevOne  = false;
    for (int32_t d = rank - 1; d >= 0; --d) {
        const int32_t dim = outD[d];
        if (dim <= 0) return {4, 1, 0, 0};
        int32_t cnt = 1;
        bool isFull = false;
        bool isOne  = false;
        if (d < specLen && ((sMask >> d) & 1U) != 0U) {
            cnt    = 1;
            isOne  = true;
            isFull = (dim == 1);
        } else {
            if (dyIdx < 0) return {4, 1, 0, 0};
            cnt = dyD[dyIdx--];
            if (cnt <= 0) return {4, 1, 0, 0};
            isFull = (cnt == dim);
            isOne  = (cnt == 1);
        }
        if (dim == 1) continue;
        if (cr == 0) {
            cr = 1;
            cn0 = cnt;
            prevFull = isFull;
            prevOne  = isOne;
        } else if (prevFull) {
            if (cr == 1) cn0 *= cnt;
            else if (cr == 2) cn1 *= cnt;
            prevFull = isFull;
            prevOne  = false;
        } else if (prevOne && isOne) {
            prevFull = false;
            prevOne  = true;
        } else {
            ++cr;
            if (cr == 2) cn1 = cnt;
            prevFull = isFull;
            prevOne  = isOne;
        }
    }
    if (dyIdx != -1) return {4, 1, 0, 0};
    if (cr == 0) { cr = 1; cn0 = 1; }
    const int32_t totActRows = (cn0 > 0 && (dyTotal % cn0) == 0) ? static_cast<int32_t>(dyTotal / cn0) : 0;
    const int32_t nPlanes = (cr >= 3 && cn1 > 0 && (totActRows % cn1) == 0) ? (totActRows / cn1) : 1;
    return {cr, cn0, totActRows, nPlanes};
}

static uint32_t CalcSteppedBlockDim(uint64_t trafficBytes, uint64_t totalBytes, int64_t coreNum)
{
    int64_t cap = coreNum;
    if (trafficBytes <= 16384ULL) {
        cap = 1;
    } else if (trafficBytes <= 32768ULL) {
        cap = 4;
    } else if (trafficBytes <= 196608ULL) {
        cap = 8;
    } else if (trafficBytes < 1048576ULL) {
        cap = 16;
    }
    const int64_t maxBlks = static_cast<int64_t>((totalBytes + 31ULL) >> 5);
    if (maxBlks > 0 && maxBlks < cap) cap = maxBlks;
    if (cap > coreNum) cap = coreNum;
    if (cap < 1) cap = 1;
    if (cap > 63) cap = 63;
    return static_cast<uint32_t>(cap);
}

static ge::graphStatus StridedSliceGradTilingFunc(gert::TilingContext* context)
{
    int64_t coreNum = 1;
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    if (platformInfoPtr != nullptr) {
        auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
        int64_t aivNum = static_cast<int64_t>(ascendcPlatform.GetCoreNumAiv());
        if (aivNum > 0) coreNum = aivNum;
    }

    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    if (currentWorkspace != nullptr) currentWorkspace[0] = 0U;

    auto rawTiling = context->GetRawTilingData();
    OP_CHECK_NULL_WITH_CONTEXT(context, rawTiling);
    OP_CHECK_IF(rawTiling->GetCapacity() < sizeof(StridedSliceGradTilingData),
                OP_LOGE(context, "tiling capacity too small"), return ge::GRAPH_FAILED);

    StridedSliceGradTilingData tiling{};

    auto attrs = context->GetAttrs();
    if (attrs != nullptr) {
        for (size_t i = 0; i < 5; ++i) {
            const int64_t* ptr = attrs->GetAttrPointer<int64_t>(i);
            tiling.masks[i] = (ptr != nullptr) ? static_cast<int32_t>(*ptr) : 0;
        }
    }
    const uint32_t hasBegEndMask   = ((tiling.masks[0] | tiling.masks[1]) != 0) ? 1U : 0U;
    const uint32_t hasEllipNewMask = ((tiling.masks[2] | tiling.masks[3]) != 0) ? 1U : 0U;
    const uint32_t hasShrinkMask   = (tiling.masks[4] != 0) ? 1U : 0U;
    const uint32_t hasAnyMask      = ((hasBegEndMask | hasEllipNewMask | hasShrinkMask) != 0U) ? 1U : 0U;

    const gert::StorageShape* outSs = context->GetOutputShape(0);
    const gert::StorageShape* dySs  = context->GetInputShape(4);
    const gert::StorageShape* begSs = context->GetInputShape(1);
    bool valid = (outSs != nullptr && dySs != nullptr);

    int64_t rank = 0;
    int64_t dyRank = 0;
    int64_t specLen = 0;
    int64_t totalNum = 0;
    int64_t dyTotal = 0;
    int32_t outD[STRIDEDSLICEGRAD_MAX_DIM_NUM] = {0};
    int32_t dyD[STRIDEDSLICEGRAD_MAX_DIM_NUM]  = {0};

    if (valid) {
        const gert::Shape& outS = outSs->GetStorageShape();
        const gert::Shape& dyS  = dySs->GetStorageShape();
        rank = static_cast<int64_t>(outS.GetDimNum());
        dyRank = static_cast<int64_t>(dyS.GetDimNum());
        if (begSs != nullptr) {
            const gert::Shape& bS = begSs->GetStorageShape();
            specLen = (bS.GetDimNum() == 0) ? 1 : bS.GetDim(0);
        } else {
            specLen = rank;
        }
        if (rank < 0 || rank > STRIDEDSLICEGRAD_MAX_DIM_NUM ||
            dyRank < 0 || dyRank > STRIDEDSLICEGRAD_MAX_DIM_NUM ||
            specLen < 0 || specLen > STRIDEDSLICEGRAD_MAX_DIM_NUM) {
            valid = false;
        } else {
            totalNum = 1;
            for (int64_t i = 0; i < rank; ++i) {
                const int64_t d = outS.GetDim(i);
                if (d < 0) { valid = false; break; }
                outD[i] = static_cast<int32_t>(d);
                totalNum *= d;
            }
            dyTotal = 1;
            for (int64_t i = 0; i < dyRank; ++i) {
                const int64_t d = dyS.GetDim(i);
                if (d < 0) { valid = false; break; }
                dyD[i] = static_cast<int32_t>(d);
                dyTotal *= d;
            }
        }
    }

    uint32_t eShift = 2U;
    auto dyDesc = context->GetInputDesc(4);
    if (dyDesc != nullptr) {
        const ge::DataType dt = dyDesc->GetDataType();
        if (dt == ge::DT_INT8 || dt == ge::DT_UINT8 || dt == ge::DT_BOOL) {
            eShift = 0U;
        } else if (dt == ge::DT_FLOAT16 || dt == ge::DT_BF16 || dt == ge::DT_INT16 || dt == ge::DT_UINT16) {
            eShift = 1U;
        } else if (dt == ge::DT_INT64 || dt == ge::DT_UINT64 || dt == ge::DT_DOUBLE || dt == ge::DT_COMPLEX64) {
            eShift = 3U;
        } else {
            eShift = 2U;
        }
    }

    auto isIdx64 = [&](size_t idx) -> uint32_t {
        auto td = context->GetInputDesc(idx);
        return (td != nullptr && td->GetDataType() == ge::DT_INT64) ? 1U : 0U;
    };
    const uint32_t bIs64    = isIdx64(1);
    const uint32_t eIs64    = isIdx64(2);
    const uint32_t sIs64    = isIdx64(3);
    const uint32_t allIdx32 = ((bIs64 | eIs64 | sIs64) == 0U) ? 1U : 0U;
    const uint32_t allIdx64 = ((bIs64 & eIs64 & sIs64) != 0U) ? 1U : 0U;

    if (!valid) {
        rank = 0; dyRank = 0; specLen = 0; totalNum = 0; dyTotal = 0;
    }

    // Cache Line 0 (Bytes 0..31) hot fields for TPL_EMPTY & TPL_MICRO_FAST
    tiling.totalNum32 = (totalNum > 0 && totalNum <= 0xFFFFFFFFLL) ? static_cast<uint32_t>(totalNum) : 0U;
    tiling.dyTotal32  = (dyTotal  > 0 && dyTotal  <= 0xFFFFFFFFLL) ? static_cast<uint32_t>(dyTotal)  : 0U;
    for (int32_t i = 0; i < 4; ++i) {
        tiling.mOutD[i] = static_cast<uint16_t>(outD[i] & 0xFFFF);
        tiling.mDyD[i]  = static_cast<uint16_t>(dyD[i]  & 0xFFFF);
    }
    tiling.mMask4 = (static_cast<uint32_t>(tiling.masks[0]) & 0xFFU)
                  | ((static_cast<uint32_t>(tiling.masks[1]) & 0xFFU) << 8)
                  | ((static_cast<uint32_t>(tiling.masks[4]) & 0xFFU) << 16);

    // Full 32-bit 1D..4D fields (Bytes 32..63)
    tiling.outD0 = static_cast<uint32_t>(outD[0]);
    tiling.outD1 = static_cast<uint32_t>(outD[1]);
    tiling.outD2 = static_cast<uint32_t>(outD[2]);
    tiling.outD3 = static_cast<uint32_t>(outD[3]);
    tiling.dyD0  = static_cast<uint32_t>(dyD[0]);
    tiling.dyD1  = static_cast<uint32_t>(dyD[1]);
    tiling.dyD2  = static_cast<uint32_t>(dyD[2]);
    tiling.dyD3  = static_cast<uint32_t>(dyD[3]);

    // Cold tail (Bytes 96..223)
    tiling.totalNum64 = totalNum;
    tiling.dyTotal64  = dyTotal;
    for (int32_t i = 0; i < 12; ++i) {
        tiling.outShapeHi[i] = outD[i + 4];
        tiling.dyShapeHi[i]  = dyD[i + 4];
    }

    const uint64_t totalBytes = (totalNum > 0) ? (static_cast<uint64_t>(totalNum) << eShift) : 0ULL;
    const uint64_t dyBytes    = (dyTotal  > 0) ? (static_cast<uint64_t>(dyTotal)  << eShift) : 0ULL;

    uint64_t tilingKey = GET_TPL_TILING_KEY(STRIDEDSLICEGRAD_TPL_GEN);
    uint32_t blockDim = 1U;

    if (totalNum <= 0 || dyTotal <= 0) {
        tilingKey = GET_TPL_TILING_KEY(STRIDEDSLICEGRAD_TPL_GEN);
        blockDim = (totalNum <= 0) ? 1U : CalcSteppedBlockDim((totalBytes > 0ULL) ? (totalBytes - 1ULL) : 0ULL, totalBytes, coreNum);
    } else if (rank >= 1 && totalBytes <= 16384ULL && dyBytes <= 16384ULL &&
               tiling.totalNum32 != 0U && tiling.dyTotal32 != 0U) {
        if (rank <= 4 && dyRank <= 4 && specLen <= rank && hasEllipNewMask == 0U) {
            const EstPlan4D ep = EstimateCollapsedPlan4D(
                static_cast<int32_t>(rank), static_cast<int32_t>(dyRank),
                static_cast<int32_t>(specLen), outD, dyD,
                static_cast<uint32_t>(tiling.masks[4]) & 0xFFU, dyTotal);
            const uint64_t estCountB = static_cast<uint64_t>(ep.cn0) << eShift;
            const uint64_t estRowUbB = (estCountB + 31ULL) & ~31ULL;
            const bool isEstId = (ep.cr == 1 && totalNum == dyTotal);
            const bool rowsOk  = (ep.totActRows >= 1) &&
                                 ((ep.totActRows <= 72) ||
                                  (ep.cr >= 3 && ep.nPlanes >= 1 && ep.nPlanes <= 32 &&
                                   estCountB >= 32ULL && ep.totActRows <= 160));
            if (isEstId && totalBytes >= 1ULL && totalBytes <= 16384ULL) {
                tiling.preLoadPack = static_cast<uint32_t>(totalBytes);
                tilingKey = GET_TPL_TILING_KEY(STRIDEDSLICEGRAD_TPL_MICRO_ID);
            } else if (ep.cr == 2 && ep.totActRows > 72 && dyBytes >= 1ULL && dyBytes <= 16384ULL) {
                tiling.preLoadPack = static_cast<uint32_t>(dyBytes);
                tilingKey = GET_TPL_TILING_KEY(STRIDEDSLICEGRAD_TPL_MICRO_2D_UB);
            } else {
                if (!isEstId && rowsOk && estCountB >= 1ULL && estCountB <= 16384ULL &&
                    static_cast<uint64_t>(ep.totActRows) * estCountB == dyBytes &&
                    static_cast<uint64_t>(ep.totActRows) * estRowUbB <= 131072ULL) {
                    tiling.preLoadPack = static_cast<uint32_t>(estCountB)
                                       | (static_cast<uint32_t>(ep.totActRows) << 16);
                }
                if (ep.cr >= 3) {
                    if (dyRank == rank && specLen == rank && hasAnyMask == 0U && allIdx32 == 1U) {
                        tilingKey = GET_TPL_TILING_KEY(STRIDEDSLICEGRAD_TPL_MICRO_ND_PURE);
                    } else if (dyRank == rank && specLen == rank && hasAnyMask == 0U && allIdx64 == 1U) {
                        tilingKey = GET_TPL_TILING_KEY(STRIDEDSLICEGRAD_TPL_MICRO_ND_PURE64);
                    } else if (allIdx64 == 1U) {
                        tilingKey = GET_TPL_TILING_KEY(STRIDEDSLICEGRAD_TPL_MICRO_ND_MASK64);
                    } else {
                        tilingKey = GET_TPL_TILING_KEY(STRIDEDSLICEGRAD_TPL_MICRO_ND_MASK);
                    }
                } else if (dyRank == rank && specLen == rank && hasAnyMask == 0U && allIdx32 == 1U) {
                    tilingKey = GET_TPL_TILING_KEY(STRIDEDSLICEGRAD_TPL_MICRO_PURE);
                } else if (dyRank == rank && specLen == rank && hasAnyMask == 0U && allIdx64 == 1U) {
                    tilingKey = GET_TPL_TILING_KEY(STRIDEDSLICEGRAD_TPL_MICRO_PURE64);
                } else if (allIdx64 == 1U) {
                    tilingKey = GET_TPL_TILING_KEY(STRIDEDSLICEGRAD_TPL_MICRO_MASK64);
                } else {
                    tilingKey = GET_TPL_TILING_KEY(STRIDEDSLICEGRAD_TPL_MICRO_MASK);
                }
            }
        } else {
            tilingKey = GET_TPL_TILING_KEY(STRIDEDSLICEGRAD_TPL_MICRO_COLD);
        }
        blockDim = 1U;
    } else {
        bool genIdCand = (rank >= 1 && rank <= 8 && dyRank == rank && totalNum == dyTotal &&
                          specLen <= rank && hasEllipNewMask == 0U && hasShrinkMask == 0U);
        if (genIdCand) {
            for (int64_t i = 0; i < rank; ++i) {
                if (outD[i] != dyD[i]) { genIdCand = false; break; }
            }
        }
        tilingKey = genIdCand ? GET_TPL_TILING_KEY(STRIDEDSLICEGRAD_TPL_GEN_ID)
                              : GET_TPL_TILING_KEY(STRIDEDSLICEGRAD_TPL_GEN);
        blockDim = (rank <= 0) ? 1U : CalcSteppedBlockDim(totalBytes + dyBytes, totalBytes, coreNum);
    }

    tiling.meta0 = (static_cast<uint32_t>(rank) & 0x1FU)
                 | ((static_cast<uint32_t>(dyRank) & 0x1FU) << 5)
                 | ((static_cast<uint32_t>(specLen) & 0x1FU) << 10)
                 | ((eShift & 0x3U) << 15)
                 | (bIs64 << 17)
                 | (eIs64 << 18)
                 | (sIs64 << 19)
                 | (hasAnyMask << 20)
                 | ((blockDim & 0x3FU) << 21)
                 | (hasEllipNewMask << 27)
                 | (hasShrinkMask << 28)
                 | (allIdx32 << 29)
                 | (allIdx64 << 30);

    std::memcpy(rawTiling->GetData(), &tiling, sizeof(StridedSliceGradTilingData));
    rawTiling->SetDataSize(sizeof(StridedSliceGradTilingData));

    context->SetBlockDim(blockDim);
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForStridedSliceGrad([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct StridedSliceGradCompileInfo {};

IMPL_OP_OPTILING(StridedSliceGrad)
    .Tiling(StridedSliceGradTilingFunc)
    .TilingParse<StridedSliceGradCompileInfo>(TilingParseForStridedSliceGrad);

} // namespace optiling
