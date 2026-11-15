#include <cstring>
#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
namespace ops {
static ge::graphStatus InferShapeMultilabelMarginLoss(gert::InferShapeContext* context)
{
    const auto* x = context->GetInputShape(0);
    const auto* target = context->GetInputShape(1);
    auto* y = context->GetOutputShape(0);
    auto* counts = context->GetOutputShape(1);
    if (x == nullptr || target == nullptr || y == nullptr || counts == nullptr ||
        (x->GetDimNum() != 1 && x->GetDimNum() != 2) || x->GetDimNum() != target->GetDimNum()) {
        return ge::GRAPH_FAILED;
    }
    for (size_t axis = 0; axis < x->GetDimNum(); ++axis) {
        if (x->GetDim(axis) >= 0 && target->GetDim(axis) >= 0 && x->GetDim(axis) != target->GetDim(axis)) {
            return ge::GRAPH_FAILED;
        }
    }
    const auto* attrs = context->GetAttrs();
    const char* reduction = attrs == nullptr ? nullptr : attrs->GetAttrPointer<char>(0);
    if (reduction == nullptr) { reduction = "mean"; }
    if (std::strcmp(reduction, "none") != 0 && std::strcmp(reduction, "mean") != 0 &&
        std::strcmp(reduction, "sum") != 0) { return ge::GRAPH_FAILED; }
    y->SetDimNum(1);
    y->SetDim(0, std::strcmp(reduction, "none") == 0 && x->GetDimNum() == 2 ? x->GetDim(0) : 1);
    *counts = *x;
    return ge::GRAPH_SUCCESS;
}
static ge::graphStatus InferDataTypeMultilabelMarginLoss(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(0, context->GetInputDataType(0));
    context->SetOutputDataType(1, ge::DT_INT32);
    return ge::GRAPH_SUCCESS;
}
IMPL_OP_INFERSHAPE(MultilabelMarginLoss).InferShape(InferShapeMultilabelMarginLoss)
    .InferDataType(InferDataTypeMultilabelMarginLoss);
}  // namespace ops
