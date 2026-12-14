#include <cstring>
#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
namespace ops {
static ge::graphStatus InferShapeMultilabelMarginLoss(gert::InferShapeContext* ctx) {
    const auto* x = ctx->GetInputShape(0);
    const auto* t = ctx->GetInputShape(1);
    auto* y = ctx->GetOutputShape(0);
    auto* count = ctx->GetOutputShape(1);
    if (!x || !t || !y || !count || x->GetDimNum() != t->GetDimNum() ||
        (x->GetDimNum() != 1 && x->GetDimNum() != 2)) return ge::GRAPH_FAILED;
    if (x->GetDimNum() == 2 && x->GetDim(0) >= 0 && t->GetDim(0) >= 0 &&
        x->GetDim(0) != t->GetDim(0)) return ge::GRAPH_FAILED;
    const auto* attrs = ctx->GetAttrs();
    const char* reduction = attrs ? attrs->GetAttrPointer<char>(0) : nullptr;
    if (!reduction) reduction = "mean";
    if (std::strcmp(reduction,"none") && std::strcmp(reduction,"mean") &&
        std::strcmp(reduction,"sum")) return ge::GRAPH_FAILED;
    y->SetDimNum(1);
    y->SetDim(0, !std::strcmp(reduction,"none") && x->GetDimNum()==2 ? x->GetDim(0) : 1);
    *count = *x;
    return ge::GRAPH_SUCCESS;
}
IMPL_OP_INFERSHAPE(MultilabelMarginLoss).InferShape(InferShapeMultilabelMarginLoss);
}
