/*

















*/

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "op_common/log/log.h"
#include "../op_kernel/concat_d_tiling_data.h"

using namespace ge;

namespace ops {

//
constexpr int64_t kConcatDimAttrIndex = 0;

//
constexpr int64_t kUnknownDim = -1;

static ge::graphStatus InferShapeConcatD(gert::InferShapeContext *context)
{
    //
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const int64_t *concatDimPtr = attrs->GetAttrPointer<int64_t>(kConcatDimAttrIndex);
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
    gert::Shape *outShape = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, outShape);

    //
    const gert::Shape *baseShape = context->GetDynamicInputShape(0, 0);
    OP_CHECK_NULL_WITH_CONTEXT(context, baseShape);

    //
    //
    //
    const int64_t baseRawDimNum = static_cast<int64_t>(baseShape->GetDimNum());
    OP_CHECK_IF(baseRawDimNum > CONCATD_MAX_RANK,
                OP_LOGE(context, "[E-4 RANK_TOO_LARGE] rank=%ld exceeds CONCATD_MAX_RANK=%ld "
                                 "(project self-imposed limit, see design-assumptions.md UA-03)",
                        baseRawDimNum, CONCATD_MAX_RANK),
                return ge::GRAPH_FAILED);
    int64_t baseRawDims[CONCATD_MAX_RANK] = {0};
    for (int64_t k = 0; k < baseRawDimNum; ++k) {
        baseRawDims[k] = baseShape->GetDim(static_cast<size_t>(k));
    }
    int64_t baseDims[CONCATD_MAX_RANK] = {0};
    const int64_t rank = concatd_geom::FillNormalizedDims(baseRawDims, baseRawDimNum, baseDims, CONCATD_MAX_RANK);
    OP_CHECK_IF(rank < 1, OP_LOGE(context, "[E-1 INVALID_INPUT_NUM] cannot normalize input 0 rank"),
                return ge::GRAPH_FAILED);

    //
    int64_t concatDim = concatDimAttr;
    if (concatDim < 0) {
        concatDim = concatDim + rank;
    }
    OP_CHECK_IF(concatDim < 0 || concatDim >= rank,
                OP_LOGE(context, "[E-5 INVALID_CONCAT_DIM] concat_dim=%ld is out of range [0, %ld) "
                                 "after normalization",
                        concatDimAttr, rank),
                return ge::GRAPH_FAILED);

    //
    //
    int64_t outDims[CONCATD_MAX_RANK] = {0};
    for (int64_t k = 0; k < rank; ++k) {
        outDims[k] = baseDims[k];
    }
    int64_t axisLenTotal = 0;
    bool axisUnknown = false;

    for (int64_t i = 0; i < inputNum; ++i) {
        const gert::Shape *shape = context->GetDynamicInputShape(0, i);
        OP_CHECK_NULL_WITH_CONTEXT(context, shape);
        //
        const int64_t rawDimNum = static_cast<int64_t>(shape->GetDimNum());
        OP_CHECK_IF(rawDimNum > CONCATD_MAX_RANK,
                    OP_LOGE(context, "[E-4 RANK_TOO_LARGE] input %ld rank=%ld exceeds CONCATD_MAX_RANK=%ld", i,
                            rawDimNum, CONCATD_MAX_RANK),
                    return ge::GRAPH_FAILED);
        int64_t rawDims[CONCATD_MAX_RANK] = {0};
        for (int64_t k = 0; k < rawDimNum; ++k) {
            rawDims[k] = shape->GetDim(static_cast<size_t>(k));
        }
        int64_t dims[CONCATD_MAX_RANK] = {0};
        const int64_t dimNum = concatd_geom::FillNormalizedDims(rawDims, rawDimNum, dims, CONCATD_MAX_RANK);
        OP_CHECK_IF(dimNum < 1, OP_LOGE(context, "[E-1 INVALID_INPUT_NUM] cannot normalize input %ld rank", i),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(dimNum != rank,
                    OP_LOGE(context, "[E-3 RANK_MISMATCH] input %ld rank=%ld differs from input 0 rank=%ld", i,
                            dimNum, rank),
                    return ge::GRAPH_FAILED);

        for (int64_t k = 0; k < rank; ++k) {
            const int64_t dim = dims[k];
            if (k == concatDim) {
                //
                if (dim == kUnknownDim) {
                    axisUnknown = true;
                } else {
                    axisLenTotal += dim;
                }
                continue;
            }
            //
            if (dim == kUnknownDim || baseDims[k] == kUnknownDim) {
                continue;
            }
            OP_CHECK_IF(dim != baseDims[k],
                        OP_LOGE(context, "[E-6 SHAPE_MISMATCH] input %ld dim %ld = %ld differs from input 0 = %ld "
                                         "(non-concat dims must match)",
                                i, k, dim, baseDims[k]),
                        return ge::GRAPH_FAILED);
        }
    }

    //
    *outShape = *baseShape;
    if (outShape->GetDimNum() == 0) {
        //
        outShape->AppendDim(1);
    }
    for (int64_t k = 0; k < rank; ++k) {
        if (k == concatDim) {
            outDims[k] = axisUnknown ? kUnknownDim : axisLenTotal;
        } else if (outDims[k] == kUnknownDim) {
            //
            for (int64_t i = 1; i < inputNum; ++i) {
                const gert::Shape *shape = context->GetDynamicInputShape(0, i);
                OP_CHECK_NULL_WITH_CONTEXT(context, shape);
                //
                //
                if (shape->GetDimNum() == 0) {
                    continue;
                }
                const int64_t dim = shape->GetDim(static_cast<size_t>(k));
                if (dim != kUnknownDim) {
                    outDims[k] = dim;
                    break;
                }
            }
        }
        outShape->SetDim(static_cast<size_t>(k), outDims[k]);
    }

    OP_LOGD(context, "[ConcatD infershape] rank=%ld concatDim=%ld (attr=%ld) axisLenTotal=%ld inputNum=%ld",
            rank, concatDim, concatDimAttr, axisLenTotal, inputNum);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(ConcatD).InferShape(InferShapeConcatD);

//
//
//
//
//

static ge::graphStatus InferDataTypeForConcatD(gert::InferDataTypeContext *context)
{
    //
    auto inputDesc = context->GetDynamicInputDesc(0, 0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    const ge::DataType inputDataType = inputDesc->GetDataType();

    context->SetOutputDataType(0, inputDataType);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP(ConcatD).InferDataType(InferDataTypeForConcatD);

} //
