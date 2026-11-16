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
    const auto* probs = context->GetInputShape(0);
    const auto* targets = context->GetInputShape(1);
    auto* loss = context->GetOutputShape(0);
    auto* alpha = context->GetOutputShape(1);
    if (!probs || !targets || !loss || !alpha || probs->GetDimNum() != 3 ||
        (targets->GetDimNum() != 1 && targets->GetDimNum() != 2)) {
        return ge::GRAPH_FAILED;
    }
    const int64_t batch = probs->GetDim(1);
    int64_t longest = -1;
    const auto* lengths = context->GetInputTensor(3);
    if (lengths && lengths->GetPlacement() == gert::TensorPlacement::kOnHost &&
        lengths->GetShapeSize() == batch) {
        longest = 0;
        for (int64_t n = 0; n < batch; ++n) {
            int64_t value;
            if (lengths->GetDataType() == ge::DT_INT32 && lengths->GetData<int32_t>()) {
                value = lengths->GetData<int32_t>()[n];
            } else if (lengths->GetDataType() == ge::DT_INT64 && lengths->GetData<int64_t>()) {
                value = lengths->GetData<int64_t>()[n];
            } else {
                return ge::GRAPH_FAILED;
            }
            if (value < 0 || value > (std::numeric_limits<int64_t>::max() - 1) / 2) {
                return ge::GRAPH_FAILED;
            }
            longest = std::max(longest, value);
        }
    }
    loss->SetDimNum(1);
    loss->SetDim(0, batch);
    alpha->SetDimNum(3);
    alpha->SetDim(0, batch);
    alpha->SetDim(1, probs->GetDim(0));
    alpha->SetDim(2, longest < 0 ? -1 : 2 * longest + 1);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferTypeCtcLossV2(gert::InferDataTypeContext* context)
{
    if (context->GetInputDataType(0) != ge::DT_FLOAT) return ge::GRAPH_FAILED;
    context->SetOutputDataType(0, ge::DT_FLOAT);
    context->SetOutputDataType(1, ge::DT_FLOAT);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(CtcLossV2)
    .InferShape(InferShapeCtcLossV2)
    .InferDataType(InferTypeCtcLossV2)
    .InputsDataDependency({3});
} // namespace ops
