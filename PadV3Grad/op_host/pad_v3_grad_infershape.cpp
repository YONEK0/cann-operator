#include <cstdint>
#include <limits>
#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "exe_graph/runtime/infer_datatype_context.h"
#include "exe_graph/runtime/tensor.h"
namespace ops {
static ge::graphStatus InferShapePadV3Grad(gert::InferShapeContext* context) {
    const auto* x=context->GetInputShape(0);
    const auto* ps=context->GetInputShape(1);
    auto* y=context->GetOutputShape(0);
    if (!x||!ps||!y||x->GetDimNum()<1||x->GetDimNum()>8) return ge::GRAPH_FAILED;
    const size_t rank=x->GetDimNum();
    if (ps->GetShapeSize()>=0 && ps->GetShapeSize()!=static_cast<int64_t>(2*rank)) return ge::GRAPH_FAILED;
    const auto* attrs=context->GetAttrs();
    const bool* c=attrs?attrs->GetAttrPointer<bool>(1):nullptr;
    const bool paired=c?*c:true;
    const auto* pads=context->GetInputTensor(1);
    const bool host=pads && pads->GetPlacement()==gert::TensorPlacement::kOnHost &&
        pads->GetShapeSize()==static_cast<int64_t>(2*rank);
    y->SetDimNum(rank);
    for (size_t d=0;d<rank;++d) {
        int64_t dim=-1;
        if (host && x->GetDim(d)>=0) {
            const size_t a=paired?2*d:d, b=paired?a+1:d+rank;
            int64_t f,t;
            if (pads->GetDataType()==ge::DT_INT32 && pads->GetData<int32_t>()) {
                f=pads->GetData<int32_t>()[a]; t=pads->GetData<int32_t>()[b];
            } else if (pads->GetDataType()==ge::DT_INT64 && pads->GetData<int64_t>()) {
                f=pads->GetData<int64_t>()[a]; t=pads->GetData<int64_t>()[b];
            } else return ge::GRAPH_FAILED;
            const __int128 result=static_cast<__int128>(x->GetDim(d))-f-t;
            if (result<0 || result>std::numeric_limits<int64_t>::max()) return ge::GRAPH_FAILED;
            dim=static_cast<int64_t>(result);
        }
        y->SetDim(d,dim);
    }
    return ge::GRAPH_SUCCESS;
}
static ge::graphStatus InferTypePadV3Grad(gert::InferDataTypeContext* context) {
    auto t=context->GetInputDataType(0);
    if (t!=ge::DT_FLOAT16 && t!=ge::DT_FLOAT && t!=ge::DT_BF16) return ge::GRAPH_FAILED;
    context->SetOutputDataType(0,t); return ge::GRAPH_SUCCESS;
}
IMPL_OP_INFERSHAPE(PadV3Grad).InferShape(InferShapePadV3Grad)
    .InferDataType(InferTypePadV3Grad).InputsDataDependency({1});
}
