/*


























*/

#include <string>

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/concat_d_tiling_data.h"
#include "../op_kernel/concat_d_tiling_key.h"

namespace optiling {

//
constexpr uint32_t WS_SYS_SIZE = 0U;

//
constexpr int64_t kAttrIndexConcatDim = 0;

//
constexpr int64_t kUbBudgetPercent = 90;
constexpr int64_t kUbBufferCount = 3;
constexpr int64_t kJointMetadataReserve = 8192;

/*

*/
constexpr int64_t kCoreBlocksPerCoreTarget = 5;
constexpr int64_t kCoreNumFloor = 2;

//
//
//

static const char *GeomErrorCode(concatd_geom::Status status)
{
    switch (status) {
    case concatd_geom::kErrRankTooLarge:
        return "E-4 RANK_TOO_LARGE";
    case concatd_geom::kErrInvalidConcatDim:
        return "E-5 INVALID_CONCAT_DIM";
    case concatd_geom::kErrShapeMismatch:
        return "E-6 SHAPE_MISMATCH";
    case concatd_geom::kErrOverflow:
        return "E-7 TILING_OVERFLOW";
    default:
        return "E-1 INVALID_INPUT_NUM";
    }
}

//
//
static std::string ShapeToText(const int64_t *dims, int64_t dimNum)
{
    std::string text = "[";
    for (int64_t k = 0; k < dimNum; ++k) {
        if (k > 0) {
            text += ",";
        }
        text += std::to_string(dims[k]);
    }
    text += "]";
    return text;
}

//
//
//

static inline int64_t ElementBytes(ge::DataType dtype)
{
    int64_t bytes = static_cast<int64_t>(ge::GetSizeByDataType(dtype));
    if (bytes != CONCATD_ELEM_BYTES_1B && bytes != CONCATD_ELEM_BYTES_2B &&
        bytes != CONCATD_ELEM_BYTES_4B && bytes != CONCATD_ELEM_BYTES_8B) {
        return 0;
    }
    return bytes;
}

//
//
//

static ge::graphStatus GetPlatformInfo(gert::TilingContext *context, uint64_t &ubSize, int64_t &coreNum,
                                        uint64_t &sysWorkspaceSize)
{
    fe::PlatFormInfos *platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = static_cast<int64_t>(ascendcPlatform.GetCoreNumAiv());
    OP_CHECK_IF(coreNum <= 0,
                OP_LOGE(context, "[E-10 PLATFORM_INFO_INVALID] GetCoreNumAiv() returned %ld", coreNum),
                return ge::GRAPH_FAILED);
    ubSize = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "[E-10 PLATFORM_INFO_INVALID] GetCoreMemSize(UB) returned 0"),
                return ge::GRAPH_FAILED);
    sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    return ge::GRAPH_SUCCESS;
}

//
//
//
//
//
//
//
//
//
//
//

static ge::graphStatus GetWorkspaceSize(gert::TilingContext *context, uint64_t sysWorkspaceSize)
{
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = static_cast<size_t>(WS_SYS_SIZE);
    OP_LOGD(context, "[ConcatD tiling] workspace: user=%lu sys(libApi)=%lu (sys not required: pure DataCopy op)",
            static_cast<unsigned long>(WS_SYS_SIZE), static_cast<unsigned long>(sysWorkspaceSize));
    return ge::GRAPH_SUCCESS;
}

//
//
//

static ge::graphStatus ConcatDTilingFunc(gert::TilingContext *context)
{
    //
    uint64_t ubSize = 0;
    int64_t coreNum = 0;
    uint64_t sysWorkspaceSize = 0;
    OP_CHECK_IF(GetPlatformInfo(context, ubSize, coreNum, sysWorkspaceSize) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "[E-10 PLATFORM_INFO_INVALID] platform info is invalid"),
                return ge::GRAPH_FAILED);

    //
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const int64_t *concatDimPtr = attrs->GetAttrPointer<int64_t>(kAttrIndexConcatDim);
    OP_CHECK_NULL_WITH_CONTEXT(context, concatDimPtr);
    const int64_t concatDimAttr = *concatDimPtr;

    //
    auto computeNodeInfo = context->GetComputeNodeInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, computeNodeInfo);
    auto instanceInfo = computeNodeInfo->GetInputInstanceInfo(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, instanceInfo);
    const int64_t inputNum = static_cast<int64_t>(instanceInfo->GetInstanceNum());
    OP_CHECK_IF(inputNum < 1, OP_LOGE(context, "[E-1 INVALID_INPUT_NUM] inputNum=%ld < 1", inputNum),
                return ge::GRAPH_FAILED);

    //
    auto firstDesc = context->GetDynamicInputDesc(0, 0);
    OP_CHECK_NULL_WITH_CONTEXT(context, firstDesc);
    const ge::DataType dtype = firstDesc->GetDataType();
    const int64_t elemBytes = ElementBytes(dtype);
    OP_CHECK_IF(elemBytes == 0,
                OP_LOGE(context, "[E-2 MIXED_DTYPE] unsupported dtype for the 1/2/4/8-byte channels, dtype=%d",
                        static_cast<int32_t>(dtype)),
                return ge::GRAPH_FAILED);

    //
    auto baseShapePtr = context->GetDynamicInputShape(0, 0);
    OP_CHECK_NULL_WITH_CONTEXT(context, baseShapePtr);
    const gert::Shape baseShape = baseShapePtr->GetStorageShape();

    //
    //
    //
    const int64_t baseRawDimNum = static_cast<int64_t>(baseShape.GetDimNum());
    OP_CHECK_IF(baseRawDimNum > CONCATD_MAX_RANK,
                OP_LOGE(context, "[E-4 RANK_TOO_LARGE] rank=%ld exceeds CONCATD_MAX_RANK=%ld (project self-imposed limit)",
                        baseRawDimNum, CONCATD_MAX_RANK),
                return ge::GRAPH_FAILED);
    int64_t baseRawDims[CONCATD_MAX_RANK] = {0};
    for (int64_t k = 0; k < baseRawDimNum; ++k) {
        baseRawDims[k] = baseShape.GetDim(static_cast<size_t>(k));
    }
    int64_t baseDims[CONCATD_MAX_RANK] = {0};
    const int64_t rank = concatd_geom::FillNormalizedDims(baseRawDims, baseRawDimNum, baseDims, CONCATD_MAX_RANK);
    OP_CHECK_IF(rank < 1, OP_LOGE(context, "[E-1 INVALID_INPUT_NUM] cannot normalize input 0 rank"),
                return ge::GRAPH_FAILED);

    //
    int64_t concatDim = 0;
    OP_CHECK_IF(!concatd_geom::NormalizeConcatDim(concatDimAttr, rank, concatDim),
                OP_LOGE(context, "[E-5 INVALID_CONCAT_DIM] concat_dim=%ld is out of range [0, %ld)", concatDimAttr,
                        rank),
                return ge::GRAPH_FAILED);

    //
    int64_t outer = 0;
    int64_t inner = 0;
    concatd_geom::Status geomStatus = concatd_geom::ComputeOuterInner(baseDims, rank, concatDim, outer, inner);
    OP_CHECK_IF(geomStatus != concatd_geom::kOk,
                OP_LOGE(context, "[%s] outer/inner product overflows (rank=%ld concatDim=%ld)",
                        GeomErrorCode(geomStatus), rank, concatDim),
                return ge::GRAPH_FAILED);

    //
    //
    int64_t axisLenTotal = 0;
    int64_t maxRunElems = 0;
    bool allRunsAligned = true;
    int64_t planPrefix[129] = {};
    int64_t planTotal = 0;
    const bool makePlan = rank >= 2 && inputNum > 8 && inputNum <= 64;
    const bool makeGenericPrefix = rank >= 2 && inputNum > 64 && inputNum <= 128;
    const bool makeSmallPrefix = rank >= 2 && inputNum >= 2 && inputNum <= 8;
    //
    const bool inspectUniformFlat = !makePlan && outer == 1 &&
        inputNum > 8 && inputNum <= 256;
    const bool makeFlatPrefix = outer == 1 && inputNum >= 1 && inputNum <= 128;
    bool fixedFlatShapes = makeFlatPrefix;
    bool uniformFlatShapes = inspectUniformFlat;
    int64_t uniformRunElems = -1;
    int64_t smallPositiveInputs = 0;

    for (int64_t i = 0; i < inputNum; ++i) {
        //
        auto desc = context->GetDynamicInputDesc(0, i);
        OP_CHECK_NULL_WITH_CONTEXT(context, desc);
        OP_CHECK_IF(desc->GetDataType() != dtype,
                    OP_LOGE(context, "[E-2 MIXED_DTYPE] input %ld dtype=%d differs from input 0 dtype=%d", i,
                            static_cast<int32_t>(desc->GetDataType()), static_cast<int32_t>(dtype)),
                    return ge::GRAPH_FAILED);

        auto shapePtr = context->GetDynamicInputShape(0, i);
        OP_CHECK_NULL_WITH_CONTEXT(context, shapePtr);
        const gert::Shape shape = shapePtr->GetStorageShape();
        //
        const int64_t rawDimNum = static_cast<int64_t>(shape.GetDimNum());
        if (fixedFlatShapes && (rawDimNum != rank ||
            shapePtr->GetOriginShape().GetDimNum() != rank)) fixedFlatShapes = false;
        //
        if (uniformFlatShapes &&
            (rawDimNum != rank || shapePtr->GetOriginShape().GetDimNum() != rank)) {
            uniformFlatShapes = false;
        }
        OP_CHECK_IF(rawDimNum > CONCATD_MAX_RANK,
                    OP_LOGE(context, "[E-4 RANK_TOO_LARGE] input %ld rank=%ld exceeds CONCATD_MAX_RANK=%ld", i,
                            rawDimNum, CONCATD_MAX_RANK),
                    return ge::GRAPH_FAILED);
        int64_t rawDims[CONCATD_MAX_RANK] = {0};
        for (int64_t k = 0; k < rawDimNum; ++k) {
            rawDims[k] = shape.GetDim(static_cast<size_t>(k));
        }
        int64_t dims[CONCATD_MAX_RANK] = {0};
        const int64_t dimNum = concatd_geom::FillNormalizedDims(rawDims, rawDimNum, dims, CONCATD_MAX_RANK);
        OP_CHECK_IF(dimNum < 1, OP_LOGE(context, "[E-1 INVALID_INPUT_NUM] cannot normalize input %ld rank", i),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(dimNum != rank,
                    OP_LOGE(context, "[E-3 RANK_MISMATCH] input %ld rank=%ld differs from input 0 rank=%ld", i, dimNum,
                            rank),
                    return ge::GRAPH_FAILED);

        //
        for (int64_t k = 0; k < rank; ++k) {
            OP_CHECK_IF(dims[k] < 0, OP_LOGE(context, "[E-6 SHAPE_MISMATCH] input %ld dim %ld is unknown", i, k),
                        return ge::GRAPH_FAILED);
            //
            if (k != concatDim) {
                OP_CHECK_IF(dims[k] != baseDims[k],
                            OP_LOGE(context, "[E-6 SHAPE_MISMATCH] input %ld dim %ld = %ld differs from input 0 = %ld",
                                    i, k, dims[k], baseDims[k]),
                            return ge::GRAPH_FAILED);
            }
        }

        //
        int64_t elems = 0;
        geomStatus = concatd_geom::ComputeElems(dims, rank, elems);
        OP_CHECK_IF(geomStatus != concatd_geom::kOk,
                    OP_LOGE(context, "[%s] input %ld element count overflows", GeomErrorCode(geomStatus), i),
                    return ge::GRAPH_FAILED);

        //
        const int64_t axisLen = dims[concatDim];
        OP_CHECK_IF(!concatd_geom::SafeAdd(axisLenTotal, axisLen, axisLenTotal),
                    OP_LOGE(context, "[E-7 TILING_OVERFLOW] axisLenTotal overflows"), return ge::GRAPH_FAILED);

        //
        int64_t runLen = 0;
        geomStatus = concatd_geom::ComputeRunLen(elems, axisLen, inner, runLen);
        OP_CHECK_IF(geomStatus != concatd_geom::kOk,
                    OP_LOGE(context, "[%s] runLen overflows at input %ld", GeomErrorCode(geomStatus), i),
                    return ge::GRAPH_FAILED);
        //
        if (inputNum <= 8 && runLen > 0) {
            ++smallPositiveInputs;
            if (runLen > maxRunElems) maxRunElems = runLen;
        }
        if (inspectUniformFlat) {
            if (i == 0) uniformRunElems = runLen;
            else if (uniformRunElems != runLen) uniformFlatShapes = false;
        }
        if (makePlan || makeGenericPrefix || makeSmallPrefix || makeFlatPrefix) {
            if (runLen > maxRunElems) {
                maxRunElems = runLen;
            }
            OP_CHECK_IF(!concatd_geom::SafeAdd(planTotal, runLen, planTotal),
                        OP_LOGE(context, "plan prefix overflow"), return ge::GRAPH_FAILED);
            planPrefix[i + 1] = planTotal;
        }
        if (!concatd_geom::RunBytesAligned(runLen, elemBytes)) {
            allRunsAligned = false;
        }
    }

    //
    int64_t outputRowElems = 0;
    int64_t totalElems = 0;
    int64_t totalBytes = 0;
    geomStatus = concatd_geom::ComputeOutputGeometry(axisLenTotal, inner, outer, elemBytes, outputRowElems,
                                                      totalElems, totalBytes);
    OP_CHECK_IF(geomStatus != concatd_geom::kOk,
                OP_LOGE(context, "[%s] output geometry overflows", GeomErrorCode(geomStatus)),
                return ge::GRAPH_FAILED);

    //
    if (!concatd_geom::RunBytesAligned(outputRowElems, elemBytes)) {
        allRunsAligned = false;
    }

    //
    //
    //
    //
    //
    //
    //
    //
    //
    //
    {
        const gert::StorageShape *declaredShape = context->GetOutputShape(0);
        if (declaredShape != nullptr) {
            const gert::Shape &declaredOrigin = declaredShape->GetOriginShape();
            const int64_t rawDeclaredDimNum = static_cast<int64_t>(declaredOrigin.GetDimNum());
            if (rawDeclaredDimNum >= 0 && rawDeclaredDimNum <= CONCATD_MAX_RANK) {
                int64_t declaredRawDims[CONCATD_MAX_RANK] = {0};
                for (int64_t k = 0; k < rawDeclaredDimNum; ++k) {
                    declaredRawDims[k] = declaredOrigin.GetDim(static_cast<size_t>(k));
                }
                int64_t declaredDims[CONCATD_MAX_RANK] = {0};
                const int64_t declaredRank =
                    concatd_geom::FillNormalizedDims(declaredRawDims, rawDeclaredDimNum, declaredDims, CONCATD_MAX_RANK);
                if (declaredRank >= 1) {
                    int64_t derivedDims[CONCATD_MAX_RANK] = {0};
                    for (int64_t k = 0; k < rank; ++k) {
                        derivedDims[k] = (k == concatDim) ? axisLenTotal : baseDims[k];
                    }
                    if (declaredRank != rank) {
                        OP_LOGE(context,
                                "[E-12 OUTPUT_SHAPE_MISMATCH] declared rank=%ld differs from derived rank=%ld "
                                "(declared=[%s] derived=[%s])",
                                declaredRank, rank, ShapeToText(declaredDims, declaredRank).c_str(),
                                ShapeToText(derivedDims, rank).c_str());
                        return ge::GRAPH_FAILED;
                    }
                    for (int64_t k = 0; k < rank; ++k) {
                        if (declaredDims[k] < 0) {
                            continue;  //
                        }
                        if (declaredDims[k] != derivedDims[k]) {
                            OP_LOGE(context,
                                    "[E-12 OUTPUT_SHAPE_MISMATCH] dim %ld declared=%ld differs from derived=%ld "
                                    "(declared=[%s] derived=[%s])",
                                    k, declaredDims[k], derivedDims[k], ShapeToText(declaredDims, declaredRank).c_str(),
                                    ShapeToText(derivedDims, rank).c_str());
                            return ge::GRAPH_FAILED;
                        }
                    }
                }
            }
        }
    }


    //
    const int64_t alignElems = CONCATD_BLOCK_BYTES / elemBytes;  //
    int64_t tileElems = 0;
    OP_CHECK_IF(ubSize > static_cast<uint64_t>(CONCATD_GEOM_INT64_MAX / kUbBudgetPercent),
                OP_LOGE(context, "[E-9 UB_BUDGET_EXCEEDED] UB budget overflow"),
                return ge::GRAPH_FAILED);
    //
    //
    //
    //
    //
    //
    //
    //
    const int64_t genericPayloadLimit = elemBytes == 4 ? 256 * 1024 : 1024 * 1024;
    const bool mayCacheGeneric = makeGenericPrefix && allRunsAligned &&
        totalBytes > 0 && totalBytes <= genericPayloadLimit &&
        outer >= 2 && outer <= 128;
    const int64_t genericListReserve = mayCacheGeneric
        ? ((8 + inputNum * (rank + 2) * 8 + 31) / 32) * 32 : 0;
    const int64_t metadataReserve = genericListReserve > kJointMetadataReserve &&
        genericListReserve <= 12288 ? genericListReserve : kJointMetadataReserve;
    const int64_t payloadBudget = static_cast<int64_t>(ubSize) * kUbBudgetPercent / 100 -
                                  metadataReserve;
    OP_CHECK_IF(payloadBudget < kUbBufferCount * CONCATD_BLOCK_BYTES,
                OP_LOGE(context, "[E-9 UB_BUDGET_EXCEEDED] insufficient UB"),
                return ge::GRAPH_FAILED);
    const int64_t tileBytes = payloadBudget / kUbBufferCount / CONCATD_BLOCK_BYTES * CONCATD_BLOCK_BYTES;
    tileElems = tileBytes / elemBytes;

    //
    int64_t flags = 0;
    int64_t usedCoreNum = 1;
    int64_t tailElems = 0;
    int64_t tilingOuter = outer;
    int64_t tilingInner = inner;
    int64_t tilingAxisLenTotal = axisLenTotal;

    if (totalElems == 0) {
        //
        flags |= CONCATD_FLAG_EMPTY_OUTPUT;
        tilingOuter = 1;
        tilingInner = 1;
        tilingAxisLenTotal = 0;
        outputRowElems = 0;
        totalElems = 0;
        totalBytes = 0;
        usedCoreNum = 1;
        tailElems = 0;
    } else {
        geomStatus = concatd_geom::ComputeUsedCoreNum(coreNum, totalElems, elemBytes, usedCoreNum);
        OP_CHECK_IF(geomStatus != concatd_geom::kOk,
                    OP_LOGE(context, "[E-8 INVALID_CORE_NUM] usedCoreNum=%ld (coreNum=%ld)", usedCoreNum, coreNum),
                    return ge::GRAPH_FAILED);
        {
            //
            const int64_t totalBlocksQ = totalBytes / CONCATD_BLOCK_BYTES +
                                         ((totalBytes % CONCATD_BLOCK_BYTES) != 0 ? 1 : 0);
            int64_t byGranularity = totalBlocksQ / kCoreBlocksPerCoreTarget;
            if (byGranularity < kCoreNumFloor) {
                byGranularity = kCoreNumFloor;
            }
            if (byGranularity < usedCoreNum) {  //
                usedCoreNum = byGranularity;
            }
        }
        tailElems = totalElems % tileElems;
        if (allRunsAligned) {
            flags |= CONCATD_FLAG_ALIGNED_RUNS;
        }
    }

    //
    const bool jointInputGeometry = makePlan && totalElems > 0 && planTotal == outputRowElems &&
        allRunsAligned && outer >= 2 && outer <= CONCATD_JOINT_GROUP_MAX_ROWS && maxRunElems > 0 &&
        maxRunElems <= 8192 / elemBytes && maxRunElems <= tileElems &&
        outputRowElems <= 4294967295LL / elemBytes;
    //
    bool jointInputPlan = jointInputGeometry && outer <= 128;
    bool jointStripePlan = false;
    bool jointCapacityPlan = false;
    bool jointInputCapacityPlan = false;
    //
    //
    const bool preferInputCapacity = inputNum == 64 &&
        (elemBytes == 1 || elemBytes == 4) &&
        maxRunElems == 128 / elemBytes && planTotal == 64 * (128 / elemBytes) &&
        totalBytes >= 16LL * 1024 * 1024 && totalBytes <= 24LL * 1024 * 1024;

    bool jointGroupPlan = jointInputGeometry && inputNum >= 16 &&
                          maxRunElems <= 128 / elemBytes;
    if (jointGroupPlan) {
        int64_t maxGroupElems = 0;
        int64_t positiveGroups = 0;
        for (int64_t i = 0; i < inputNum; i += CONCATD_JOINT_GROUP_INPUTS) {
            const int64_t last = i + CONCATD_JOINT_GROUP_INPUTS < inputNum
                ? i + CONCATD_JOINT_GROUP_INPUTS : inputNum;
            const int64_t groupElems = planPrefix[last] - planPrefix[i];
            if (groupElems > maxGroupElems) maxGroupElems = groupElems;
            if (groupElems > 0) ++positiveGroups;
        }
        //
        //
        jointGroupPlan = maxGroupElems > 0 && maxGroupElems <= tileElems / 2;
        const int64_t groupCount = (inputNum + CONCATD_JOINT_GROUP_INPUTS - 1) /
                                  CONCATD_JOINT_GROUP_INPUTS;
        if (jointGroupPlan) {
            //
            //
            const int64_t capacityRows = tileElems / maxGroupElems;
            const bool capacityHeavy = outer / capacityRows >= 4;
            const bool sparseGroups = positiveGroups * 2 <= groupCount &&
                outer / CONCATD_JOINT_STRIPE_MIN_ROWS >= 4;
            jointStripePlan = (outer > 128 || maxGroupElems > tileElems / outer) &&
                              (capacityHeavy || sparseGroups);
            if (jointStripePlan) {
                //
                //
                const int64_t capacityGroupInputs = preferInputCapacity
                    ? CONCATD_CAPACITY_GROUP_INPUTS : CONCATD_JOINT_GROUP_INPUTS;
                int64_t capacityTasks = 0;
                for (int64_t i = 0; i < inputNum; i += capacityGroupInputs) {
                    const int64_t last = i + capacityGroupInputs < inputNum
                        ? i + capacityGroupInputs : inputNum;
                    const int64_t width = planPrefix[last] - planPrefix[i];
                    if (width == 0) continue;
                    int64_t chunkRows = tileElems / width;
                    if (chunkRows > CONCATD_JOINT_GROUP_MAX_ROWS) {
                        chunkRows = CONCATD_JOINT_GROUP_MAX_ROWS;
                    }
                    capacityTasks += outer / chunkRows + (outer % chunkRows != 0 ? 1 : 0);
                }
                jointCapacityPlan = capacityTasks >= 2 * usedCoreNum;
                jointInputCapacityPlan = preferInputCapacity && jointCapacityPlan;
                if (!jointCapacityPlan && preferInputCapacity) {
                    //
                    //
                    capacityTasks = 0;
                    for (int64_t i = 0; i < inputNum; i += CONCATD_JOINT_GROUP_INPUTS) {
                        const int64_t last = i + CONCATD_JOINT_GROUP_INPUTS < inputNum
                            ? i + CONCATD_JOINT_GROUP_INPUTS : inputNum;
                        const int64_t width = planPrefix[last] - planPrefix[i];
                        if (width == 0) continue;
                        int64_t chunkRows = tileElems / width;
                        if (chunkRows > CONCATD_JOINT_GROUP_MAX_ROWS) {
                            chunkRows = CONCATD_JOINT_GROUP_MAX_ROWS;
                        }
                        capacityTasks += outer / chunkRows + (outer % chunkRows != 0 ? 1 : 0);
                    }
                    jointCapacityPlan = capacityTasks >= 2 * usedCoreNum;
                }
                if (!jointCapacityPlan) {
                //
                //
                int64_t stripes = usedCoreNum / positiveGroups +
                    (usedCoreNum % positiveGroups != 0 ? 1 : 0);
                int64_t byRows = outer / CONCATD_JOINT_STRIPE_MIN_ROWS;
                if (byRows < 1) byRows = 1;
                if (stripes > byRows) stripes = byRows;
                if (stripes > CONCATD_JOINT_STRIPE_MAX_COUNT) {
                    stripes = CONCATD_JOINT_STRIPE_MAX_COUNT;
                }
                const int64_t tasks = positiveGroups * stripes;
                if (usedCoreNum > tasks) usedCoreNum = tasks;
                }
            } else {
                if (usedCoreNum > groupCount) usedCoreNum = groupCount;
                //
                //
                //
                //
                const int64_t maxGroupBytes = maxGroupElems * elemBytes;
                //
                //
                //
                if (positiveGroups == groupCount && groupCount % 2 == 0 &&
                    maxGroupBytes > 0 && outer <= 8192 / maxGroupBytes) {
                    const int64_t pairedOwners = groupCount / 2 + groupCount % 2;
                    if (usedCoreNum > pairedOwners) usedCoreNum = pairedOwners;
                }
            }
        }
    }
    if (jointGroupPlan) {
        jointInputPlan = true;
    }

    if (jointInputCapacityPlan) {
        //
        //
        const int64_t twoSlotBytes = payloadBudget / 2 / CONCATD_BLOCK_BYTES *
                                     CONCATD_BLOCK_BYTES;
        const int64_t twoSlotElems = twoSlotBytes / elemBytes;
        if (twoSlotElems > tileElems) {
            int64_t largerTasks = 0;
            for (int64_t i = 0; i < inputNum; i += CONCATD_CAPACITY_GROUP_INPUTS) {
                const int64_t last = i + CONCATD_CAPACITY_GROUP_INPUTS < inputNum
                    ? i + CONCATD_CAPACITY_GROUP_INPUTS : inputNum;
                const int64_t width = planPrefix[last] - planPrefix[i];
                if (width == 0) continue;
                int64_t chunkRows = twoSlotElems / width;
                if (chunkRows > CONCATD_JOINT_GROUP_MAX_ROWS) {
                    chunkRows = CONCATD_JOINT_GROUP_MAX_ROWS;
                }
                largerTasks += outer / chunkRows + (outer % chunkRows != 0 ? 1 : 0);
            }
            if (largerTasks >= 2 * usedCoreNum) {
                tileElems = twoSlotElems;
                tailElems = totalElems % tileElems;
            }
        }
    }

    if (jointInputCapacityPlan) {
        //
        //
        //
        int64_t commonWidth = 0;
        int64_t positiveGroups = 0;
        bool equalWidths = true;
        for (int64_t i = 0; i < inputNum; i += CONCATD_CAPACITY_GROUP_INPUTS) {
            const int64_t last = i + CONCATD_CAPACITY_GROUP_INPUTS < inputNum
                ? i + CONCATD_CAPACITY_GROUP_INPUTS : inputNum;
            const int64_t width = planPrefix[last] - planPrefix[i];
            if (width == 0) continue;
            if (commonWidth == 0) commonWidth = width;
            else if (width != commonWidth) equalWidths = false;
            ++positiveGroups;
        }
        if (equalWidths && commonWidth > 0 && positiveGroups > 0) {
            int64_t gcdA = usedCoreNum;
            int64_t gcdB = positiveGroups;
            while (gcdB != 0) {
                const int64_t remainder = gcdA % gcdB;
                gcdA = gcdB;
                gcdB = remainder;
            }
            const int64_t waveQuantum = usedCoreNum / gcdA;
            const int64_t oldRows = tileElems / commonWidth < CONCATD_JOINT_GROUP_MAX_ROWS
                ? tileElems / commonWidth : CONCATD_JOINT_GROUP_MAX_ROWS;
            const int64_t oldChunks = outer / oldRows + (outer % oldRows != 0 ? 1 : 0);
            const int64_t roundedChunks = (oldChunks / waveQuantum +
                (oldChunks % waveQuantum != 0 ? 1 : 0)) * waveQuantum;
            const int64_t balancedRows = outer / roundedChunks +
                (outer % roundedChunks != 0 ? 1 : 0);
            const int64_t actualChunks = outer / balancedRows +
                (outer % balancedRows != 0 ? 1 : 0);
            const int64_t oldTasks = positiveGroups * oldChunks;
            const int64_t oldOwnedRows = (oldTasks / usedCoreNum +
                (oldTasks % usedCoreNum != 0 ? 1 : 0)) * oldRows;
            const int64_t newOwnedRows = (positiveGroups * roundedChunks / usedCoreNum) *
                                        balancedRows;
            //
            //
            //
            if (balancedRows >= 2 && balancedRows <= oldRows &&
                actualChunks == roundedChunks && positiveGroups * roundedChunks >= 2 * usedCoreNum &&
                roundedChunks * 2 <= oldChunks * 3 && newOwnedRows < oldOwnedRows) {
                tileElems = balancedRows * commonWidth;
                tailElems = totalElems % tileElems;
            }
        }
    }

    if (jointInputCapacityPlan) {
        flags |= CONCATD_FLAG_INPUT_CAPACITY;
    }

    //
    //
    const bool vectorReorderPlan = jointCapacityPlan && inputNum == 64 &&
        (elemBytes == 1 || elemBytes == 4) && outer >= 512 &&
        maxRunElems == 128 / elemBytes && planTotal == 64 * (128 / elemBytes);
    if (vectorReorderPlan) {
        const int64_t stageBytes = payloadBudget / 4 / CONCATD_BLOCK_BYTES *
                                   CONCATD_BLOCK_BYTES;
        const int64_t stageElems = stageBytes / elemBytes;
        const int64_t groupElems = 4 * (128 / elemBytes);
        const int64_t stageRows = stageElems / groupElems;
        if (stageRows >= 2 && stageRows <= 255) {
            tileElems = stageRows * groupElems;
            tailElems = totalElems % tileElems;
            jointInputCapacityPlan = false;
            flags &= ~CONCATD_FLAG_INPUT_CAPACITY;
            flags |= CONCATD_FLAG_VECTOR_REORDER;
        }
    }

    //
    //
    //
    //
    if (!makePlan && totalBytes > 0 && totalBytes <= 256 * 1024 &&
        allRunsAligned) {
        const int64_t payloadOwners = totalBytes / (64 * 1024) +
            (totalBytes % (64 * 1024) != 0 ? 1 : 0);
        const int64_t smallOwners = payloadOwners < 2 ? 2 : payloadOwners;
        if (usedCoreNum > smallOwners) usedCoreNum = smallOwners;
    }

    //
    //
    //
    //
    if (!makePlan && !allRunsAligned && inputNum <= 8 &&
        totalBytes > 0 && totalBytes <= 32 * 1024 &&
        outer >= 2 && outer <= 128 && smallPositiveInputs > 0 &&
        maxRunElems > 0 && maxRunElems <= 128 / elemBytes) {
        int64_t owners = 2;
        while (owners < smallPositiveInputs && owners < 8) owners *= 2;
        if (usedCoreNum > owners) usedCoreNum = owners;
    }

    //
    //
    //
    const int64_t genericListBytes = makeGenericPrefix
        ? 8 + inputNum * (rank + 2) * 8 : 0;
    //
    const bool uniformFlat = uniformFlatShapes && !makePlan &&
        totalBytes > 0 && totalBytes <= genericPayloadLimit && allRunsAligned &&
        outer == 1 && uniformRunElems > 0 &&
        uniformRunElems <= 8192 / elemBytes && uniformRunElems <= tileElems;
    if (uniformFlat && uniformRunElems <= 1024 / elemBytes) {
        int64_t owners = (inputNum + 7) / 8;
        if (owners < 2) owners = 2;
        if (owners > coreNum) owners = coreNum;
        const int64_t blocks = totalBytes / CONCATD_BLOCK_BYTES +
            (totalBytes % CONCATD_BLOCK_BYTES != 0 ? 1 : 0);
        if (owners > blocks) owners = blocks;
        usedCoreNum = owners;
    }
    const bool genericHostPrefix = !uniformFlat && makeGenericPrefix &&
        totalBytes > 0 && totalBytes <= genericPayloadLimit && allRunsAligned &&
        outer >= 1 && outer <= 128 && planTotal == outputRowElems &&
        outputRowElems > 0 && outputRowElems <= 4294967295LL &&
        maxRunElems > 0 && maxRunElems <= 8192 / elemBytes &&
        maxRunElems <= tileElems && genericListBytes <= 12288 &&
        genericListBytes <= tileElems * elemBytes;
    if (genericHostPrefix) {
        flags |= CONCATD_FLAG_GENERIC_PREFIX;
        //
        //
        if (outer == 1 && maxRunElems <= 1024 / elemBytes) {
            int64_t positiveInputs = 0;
            for (int64_t input = 0; input < inputNum; ++input) {
                if (planPrefix[input + 1] > planPrefix[input]) ++positiveInputs;
            }
            int64_t target = (positiveInputs + 7) / 8;
            if (target < 2) target = 2;
            if (target > coreNum) target = coreNum;
            const int64_t blocks = totalBytes / CONCATD_BLOCK_BYTES +
                (totalBytes % CONCATD_BLOCK_BYTES != 0 ? 1 : 0);
            if (target > blocks) target = blocks;
            usedCoreNum = target;
        }
    }

    //
    //
    const bool broadFlatPrefix = makeFlatPrefix && fixedFlatShapes &&
        !uniformFlat && !genericHostPrefix && totalBytes > 0 &&
        totalBytes <= genericPayloadLimit && planTotal == outputRowElems &&
        outputRowElems > 0 && outputRowElems <= 4294967295LL &&
        maxRunElems > 0 && maxRunElems <= tileElems;
    if (broadFlatPrefix) {
        flags |= CONCATD_FLAG_GENERIC_PREFIX;
        int64_t positive = 0;
        for (int64_t idx = 0; idx < inputNum; ++idx)
            if (planPrefix[idx + 1] > planPrefix[idx]) ++positive;
        int64_t owners = (positive + 7) / 8;
        if (owners < 2) owners = 2;
        if (owners > coreNum) owners = coreNum;
        const int64_t blocks = (totalBytes + 31) / 32;
        if (owners > blocks) owners = blocks;
        usedCoreNum = owners;
    }

    //
    //
    //
    //
    //
    if (genericHostPrefix && outer >= 2 && maxRunElems <= 128 / elemBytes) {
        constexpr int64_t genericGroupInputs = 8;
        const int64_t groupCount = (inputNum + genericGroupInputs - 1) /
                                   genericGroupInputs;
        constexpr int64_t originalOwners = 4;
        //
        //
        //
        const int64_t ownerTarget = groupCount > 3 * originalOwners
            ? (groupCount + 1) / 2 : originalOwners;
        bool denseGroups = groupCount >= originalOwners;
        for (int64_t first = 0; denseGroups && first < inputNum;
             first += genericGroupInputs) {
            const int64_t last = first + genericGroupInputs < inputNum
                ? first + genericGroupInputs : inputNum;
            const int64_t width = planPrefix[last] - planPrefix[first];
            if (width <= 0 || width > tileElems / 2) denseGroups = false;
        }
        if (denseGroups) {
            //
            //
            //
            flags |= CONCATD_FLAG_GENERIC_GROUP_CERT;
            //
            //
            bool mergedGroupsFit = inputNum > 96;
            for (int64_t first = 0; mergedGroupsFit && first < inputNum; first += 16) {
                const int64_t last = first + 16 < inputNum ? first + 16 : inputNum;
                const int64_t width = planPrefix[last] - planPrefix[first];
                if (width <= 0 || width > tileElems / outer) mergedGroupsFit = false;
            }
            if (mergedGroupsFit) flags |= CONCATD_FLAG_GENERIC_GROUP16;
            const int64_t owners = coreNum < ownerTarget ? coreNum : ownerTarget;
            //
            if (totalBytes > 256 * 1024 || usedCoreNum < owners) usedCoreNum = owners;
        }
    }

    //
    //
    //
    //
    const bool smallGrouped = makeSmallPrefix && inputNum >= 4 && totalBytes > 0 &&
        totalBytes <= 1024 * 1024 && allRunsAligned &&
        outer >= 2 && outer <= CONCATD_JOINT_GROUP_MAX_ROWS &&
        maxRunElems > 0 && maxRunElems <= 128 / elemBytes &&
        planTotal == outputRowElems && outputRowElems <= tileElems / 2;
    if (smallGrouped && usedCoreNum > outer) usedCoreNum = outer;

    //
    ConcatDTilingData *tiling = context->GetTilingData<ConcatDTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    tiling->ifaceVersion = CONCATD_IFACE_VERSION;
    tiling->elemBytes = elemBytes;
    tiling->workspaceBytes = static_cast<int64_t>(WS_SYS_SIZE);
    tiling->rank = rank;
    tiling->concatDim = concatDim;
    tiling->outer = tilingOuter;
    tiling->inner = tilingInner;
    tiling->axisLenTotal = tilingAxisLenTotal;
    tiling->outputRowElems = outputRowElems;
    tiling->totalElems = totalElems;
    tiling->totalBytes = totalBytes;
    tiling->usedCoreNum = usedCoreNum;
    tiling->tileElems = tileElems;
    tiling->tailElems = tailElems;
    tiling->flags = flags;
    tiling->inputNum = inputNum;
    tiling->planInputNum = ((makePlan || smallGrouped) && totalElems > 0 &&
        planTotal == outputRowElems) ? inputNum : 0;
    if (genericHostPrefix || broadFlatPrefix) {
        for (int64_t word = 0; word <= 64; ++word) {
            const int64_t first = word * 2;
            const uint64_t low = first <= inputNum
                ? static_cast<uint64_t>(planPrefix[first]) : 0ULL;
            const uint64_t high = first + 1 <= inputNum
                ? static_cast<uint64_t>(planPrefix[first + 1]) : 0ULL;
            tiling->planPrefix[word] = static_cast<int64_t>(low | (high << 32));
        }
        context->GetRawTilingData()->SetDataSize(sizeof(ConcatDTilingData));
    } else if (tiling->planInputNum != 0) {
        if (smallGrouped) context->GetRawTilingData()->SetDataSize(sizeof(ConcatDTilingData));
        for (int64_t i = 0; i <= 64; ++i) {
            tiling->planPrefix[i] = planPrefix[i];
        }
    } else {
        //
        context->GetRawTilingData()->SetDataSize(sizeof(ConcatDBaseTilingData));
    }

    //
    uint64_t tilingKey = GET_TPL_TILING_KEY(CONCATD_TPL_SCH_MODE_BYTE);
    if ((flags & CONCATD_FLAG_ALIGNED_RUNS) != 0 && (flags & CONCATD_FLAG_EMPTY_OUTPUT) == 0) {
        tilingKey = GET_TPL_TILING_KEY(CONCATD_TPL_SCH_MODE_BLOCK);
    }
    if (tiling->planInputNum != 0) {
        tilingKey = (flags & CONCATD_FLAG_ALIGNED_RUNS) != 0 ? GET_TPL_TILING_KEY(3) : GET_TPL_TILING_KEY(2);
        if (jointInputPlan) {
            tilingKey = jointCapacityPlan ? GET_TPL_TILING_KEY(CONCATD_TPL_SCH_MODE_CAPACITY)
                : (jointStripePlan ? GET_TPL_TILING_KEY(CONCATD_TPL_SCH_MODE_STRIPE)
                : (jointGroupPlan ? GET_TPL_TILING_KEY(CONCATD_TPL_SCH_MODE_GROUP)
                                  : GET_TPL_TILING_KEY(CONCATD_TPL_SCH_MODE_INPUT)));
        }
    }
    //
    //
    if (genericHostPrefix && outer == 1) {
        tilingKey = GET_TPL_TILING_KEY(CONCATD_TPL_SCH_MODE_FLAT);
    }
    if (uniformFlat) {
        tilingKey = GET_TPL_TILING_KEY(CONCATD_TPL_SCH_MODE_UNIFORM);
    }
    if (smallGrouped) {
        tilingKey = GET_TPL_TILING_KEY(CONCATD_TPL_SCH_MODE_SMALL_GROUPED);
    }
    //
    if (makePlan && !allRunsAligned && totalBytes > 0 &&
        totalBytes <= 1024 * 1024 && outer >= 128 && outer <= 4095 &&
        maxRunElems > 0 && maxRunElems <= 128 / elemBytes &&
        planTotal == outputRowElems) {
        tilingKey = GET_TPL_TILING_KEY(CONCATD_TPL_SCH_MODE_SHORT_PLAN);
    }
    if (broadFlatPrefix) {
        tilingKey = GET_TPL_TILING_KEY(CONCATD_TPL_SCH_MODE_GENERAL_FLAT);
    }
    if (broadFlatPrefix && !allRunsAligned) {
        tilingKey = GET_TPL_TILING_KEY(CONCATD_TPL_SCH_MODE_COMPACT_FLAT);
    }
    context->SetTilingKey(tilingKey);

    //
    context->SetBlockDim(static_cast<uint32_t>(usedCoreNum));
    OP_CHECK_IF(GetWorkspaceSize(context, sysWorkspaceSize) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "[E-11 TILING_DATA_UNAVAILABLE] workspace size query failed"),
                return ge::GRAPH_FAILED);

    OP_LOGD(context,
            "[ConcatD tiling] iface=v%ld rank=%ld concatDim=%ld outer=%ld inner=%ld axisLenTotal=%ld "
            "outputRowElems=%ld totalElems=%ld totalBytes=%ld elemBytes=%ld usedCoreNum=%ld tileElems=%ld "
            "tailElems=%ld flags=0x%lx inputNum=%ld alignElems=%ld tilingKey=%lu",
            tiling->ifaceVersion, tiling->rank, tiling->concatDim, tiling->outer, tiling->inner,
            tiling->axisLenTotal, tiling->outputRowElems, tiling->totalElems, tiling->totalBytes,
            tiling->elemBytes, tiling->usedCoreNum, tiling->tileElems, tiling->tailElems, tiling->flags,
            tiling->inputNum, alignElems, static_cast<unsigned long>(tilingKey));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForConcatD(gert::TilingParseContext *context)
{
    (void)context;
    return ge::GRAPH_SUCCESS;
}

struct ConcatDCompileInfo {};

IMPL_OP_OPTILING(ConcatD).Tiling(ConcatDTilingFunc).TilingParse<ConcatDCompileInfo>(TilingParseForConcatD);

} //
