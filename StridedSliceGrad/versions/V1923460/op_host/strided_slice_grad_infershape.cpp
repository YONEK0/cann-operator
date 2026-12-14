/*!
 * \file strided_slice_grad_infershape.cpp
 * \brief StridedSliceGrad 算子形状推导：输出 y 的形状 = 常量输入 shape 的数值
 */
#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "op_common/log/log.h"

using namespace ge;

namespace ops {
namespace {
constexpr size_t IN_SHAPE_IDX = 0;
constexpr size_t IN_DY_IDX = 4;
constexpr size_t OUT_Y_IDX = 0;
constexpr int64_t MAX_OUT_DIM = 8;

template <typename T>
bool SetOutShapeFromConstInput(gert::InferShapeContext* context, gert::Shape* out)
{
    auto tensor = context->GetInputTensor(IN_SHAPE_IDX);
    if (tensor == nullptr) {
        return false;
    }
    const T* data = tensor->GetData<T>();
    if (data == nullptr) {
        return false;
    }
    const int64_t len = tensor->GetShapeSize();
    if (len < 0 || len > MAX_OUT_DIM) {
        return false;
    }
    out->SetDimNum(0);
    for (int64_t i = 0; i < len; ++i) {
        out->AppendDim(static_cast<int64_t>(data[i]));
    }
    return true;
}
} // namespace

static ge::graphStatus InferShapeStridedSliceGrad(gert::InferShapeContext* context)
{
    gert::Shape* yShape = context->GetOutputShape(OUT_Y_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);
    auto shapeDesc = context->GetInputDesc(IN_SHAPE_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, shapeDesc);

    bool ok = false;
    if (shapeDesc->GetDataType() == ge::DT_INT64) {
        ok = SetOutShapeFromConstInput<int64_t>(context, yShape);
    } else if (shapeDesc->GetDataType() == ge::DT_INT32) {
        ok = SetOutShapeFromConstInput<int32_t>(context, yShape);
    }
    if (!ok) {
        // 常量值不可用时无法推导具体维度：退化为与 dy 同 rank 的未知形状
        const gert::Shape* dyShape = context->GetInputShape(IN_DY_IDX);
        if (dyShape != nullptr) {
            const size_t dyRank = dyShape->GetDimNum();
            yShape->SetDimNum(dyRank);
            for (size_t i = 0; i < dyRank; ++i) {
                yShape->SetDim(i, -1);
            }
        }
    }
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(StridedSliceGrad)
    .InferShape(InferShapeStridedSliceGrad)
    .InputsDataDependency({0, 1, 2, 3});

} // namespace ops
