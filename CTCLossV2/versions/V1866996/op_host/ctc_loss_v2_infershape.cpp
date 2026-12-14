/*!
 * \file ctc_loss_v2_infershape.cpp
 * \brief CtcLossV2 InferShape & InferDataType
 */
#include <algorithm>
#include <cstdint>
#include <limits>
#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "exe_graph/runtime/infer_datatype_context.h"
#include "exe_graph/runtime/tensor.h"

namespace ops {
static ge::graphStatus InferShapeCtcLossV2(gert::InferShapeContext* context)
{
    const auto* logProbs = context->GetInputShape(0);
    const auto* targets = context->GetInputShape(1);
    auto* lossOut = context->GetOutputShape(0);
    auto* alphaOut = context->GetOutputShape(1);
    if (!logProbs || !targets || !lossOut || !alphaOut ||
        logProbs->GetDimNum() != 3 ||
        (targets->GetDimNum() != 1 && targets->GetDimNum() != 2)) {
        return ge::GRAPH_FAILED;
    }

    const int64_t timeSteps = logProbs->GetDim(0);
    const int64_t batchSize = logProbs->GetDim(1);
    int64_t maxTargetLen = -1;

    const auto* targetLengths = context->GetInputTensor(3);
    if (targetLengths &&
        targetLengths->GetPlacement() == gert::TensorPlacement::kOnHost &&
        targetLengths->GetShapeSize() == batchSize) {
        maxTargetLen = 0;
        const auto dt = targetLengths->GetDataType();
        if (dt == ge::DT_INT32 && targetLengths->GetData<int32_t>()) {
            const int32_t* ptr = targetLengths->GetData<int32_t>();
            for (int64_t n = 0; n < batchSize; ++n) {
                const int64_t v = ptr[n];
                if (v < 0 || v > (std::numeric_limits<int64_t>::max() - 1) / 2) {
                    return ge::GRAPH_FAILED;
                }
                maxTargetLen = std::max(maxTargetLen, v);
            }
        } else if (dt == ge::DT_INT64 && targetLengths->GetData<int64_t>()) {
            const int64_t* ptr = targetLengths->GetData<int64_t>();
            for (int64_t n = 0; n < batchSize; ++n) {
                const int64_t v = ptr[n];
                if (v < 0 || v > (std::numeric_limits<int64_t>::max() - 1) / 2) {
                    return ge::GRAPH_FAILED;
                }
                maxTargetLen = std::max(maxTargetLen, v);
            }
        } else {
            return ge::GRAPH_FAILED;
        }
    }

    lossOut->SetDimNum(1);
    lossOut->SetDim(0, batchSize);

    alphaOut->SetDimNum(3);
    alphaOut->SetDim(0, batchSize);
    alphaOut->SetDim(1, timeSteps);
    alphaOut->SetDim(2, maxTargetLen < 0 ? -1 : (2 * maxTargetLen + 1));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferTypeCtcLossV2(gert::InferDataTypeContext* context)
{
    if (!context || context->GetInputDataType(0) != ge::DT_FLOAT) {
        return ge::GRAPH_FAILED;
    }
    context->SetOutputDataType(0, ge::DT_FLOAT);
    context->SetOutputDataType(1, ge::DT_FLOAT);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(CtcLossV2)
    .InferShape(InferShapeCtcLossV2)
    .InferDataType(InferTypeCtcLossV2)
    .InputsDataDependency({3});
} // namespace ops
