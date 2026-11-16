/*!
 * \file confusion_transpose_d_infershape.cpp
 * \brief ConfusionTransposeD 形状推导
 *
 * 输出形状：
 *   tf=true  : finalShape = shape 属性（允许一个 -1，按元素总数反推）
 *   tf=false : finalShape = [shape[perm[k]]]
 * 与 Tiling 共用同一份契约解析（confusion_transpose_d_shape.h），避免两处口径漂移。
 */
#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
#define CTD_HOST_ONLY
#include "../op_kernel/confusion_transpose_d_tiling_data.h"

using namespace ge;

namespace ops {

static graphStatus InferShapeConfusionTransposeD(gert::InferShapeContext* context)
{
    const gert::Shape* xShapePtr = context->GetInputShape(0);
    if (xShapePtr == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    if (attrs == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::TypedContinuousVector<int64_t>* permVec = attrs->GetListInt(0);
    const gert::TypedContinuousVector<int64_t>* shapeVec = attrs->GetListInt(1);
    const bool* tfPtr = attrs->GetAttrPointer<bool>(2);
    if (permVec == nullptr || shapeVec == nullptr || tfPtr == nullptr) {
        return ge::GRAPH_FAILED;
    }

    int64_t xRank = static_cast<int64_t>(xShapePtr->GetDimNum());
    int64_t xDims[ctd::kMaxDim] = {0};
    if (xRank > ctd::kMaxDim) {
        return ge::GRAPH_FAILED;
    }
    for (int64_t i = 0; i < xRank; ++i) {
        xDims[i] = xShapePtr->GetDim(i);
    }
    int64_t permLen = static_cast<int64_t>(permVec->GetSize());
    int64_t shapeLen = static_cast<int64_t>(shapeVec->GetSize());
    if (permLen > ctd::kMaxDim || shapeLen > ctd::kMaxDim) {
        return ge::GRAPH_FAILED;
    }
    int64_t permArr[ctd::kMaxDim] = {0};
    int64_t shapeArr[ctd::kMaxDim] = {0};
    const int64_t* permData = static_cast<const int64_t*>(permVec->GetData());
    const int64_t* shapeData = static_cast<const int64_t*>(shapeVec->GetData());
    for (int64_t i = 0; i < permLen; ++i) {
        permArr[i] = permData[i];
    }
    for (int64_t i = 0; i < shapeLen; ++i) {
        shapeArr[i] = shapeData[i];
    }

    ctd::Problem problem;
    std::string err;
    if (!ctd::Resolve(xDims, xRank, permArr, permLen, shapeArr, shapeLen, *tfPtr, problem, err)) {
        return ge::GRAPH_FAILED;
    }

    gert::Shape* yShape = context->GetOutputShape(0);
    if (yShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    yShape->SetDimNum(0);
    for (int64_t i = 0; i < problem.finalRank; ++i) {
        yShape->AppendDim(problem.finalShape[i]);
    }
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(ConfusionTransposeD).InferShape(InferShapeConfusionTransposeD);

}  // namespace ops
