/*!
 * \file layer_norm_v3_infershape.cpp
 * \brief LayerNormV3 shape and dtype inference.
 */
#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "exe_graph/runtime/infer_datatype_context.h"
#include "../op_kernel/layer_norm_v3_tiling_data.h"

namespace ops {
static ge::graphStatus InferShapeLayerNormV3(gert::InferShapeContext* context)
{
    const auto* x = context->GetInputShape(0);
    auto* y = context->GetOutputShape(0);
    const auto* attrs = context->GetAttrs();
    if (x == nullptr || y == nullptr || attrs == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto* beginNormAxis = attrs->GetAttrPointer<int64_t>(0);
    const auto* beginParamsAxis = attrs->GetAttrPointer<int64_t>(1);
    if (beginNormAxis == nullptr || beginParamsAxis == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const auto rank = static_cast<int64_t>(x->GetDimNum());
    gert::Shape stats = *x;
    const bool unknownRank = rank == 1 && x->GetDim(0) == -2;
    if (!unknownRank) {
        const int64_t normAxis = LnV3::NormalizeAxis(*beginNormAxis, rank);
        if (normAxis < 0 || LnV3::NormalizeAxis(*beginParamsAxis, rank) < 0) {
            return ge::GRAPH_FAILED;
        }
        for (int64_t axis = normAxis; axis < rank; ++axis) {
            stats.SetDim(axis, 1);
        }
    }

    *y = *x;
    for (size_t i = 1; i < 3; ++i) {
        auto* output = context->GetOutputShape(i);
        if (output != nullptr) {
            *output = stats;
        }
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeLayerNormV3(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(0, context->GetInputDataType(0));
    const auto xType = context->GetInputDataType(0);
    context->SetOutputDataType(1, xType);
    context->SetOutputDataType(2, xType);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(LayerNormV3)
    .InferShape(InferShapeLayerNormV3)
    .InferDataType(InferDataTypeLayerNormV3);
}  // namespace ops
