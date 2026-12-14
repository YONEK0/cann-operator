#include <string>
#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "op_common/log/log.h"

using namespace ge;

namespace ops {
namespace {
constexpr size_t IN_X_IDX = 0;
constexpr size_t IN_PADDINGS_IDX = 1;
constexpr size_t OUT_Y_IDX = 0;
constexpr int64_t MAX_RANK = 8;

bool GetPaddings(gert::InferShapeContext* context, ge::DataType dtype, int64_t* pads, int64_t& elemCount)
{
    auto tensor = context->GetInputTensor(IN_PADDINGS_IDX);
    if (tensor == nullptr) return false;
    elemCount = tensor->GetShapeSize();
    if (elemCount < 0 || elemCount > 2 * MAX_RANK) return false;
    if (dtype == ge::DT_INT64) {
        const int64_t* data = tensor->GetData<int64_t>();
        if (data == nullptr) return false;
        for (int64_t i = 0; i < elemCount; ++i) pads[i] = data[i];
    } else {
        const int32_t* data = tensor->GetData<int32_t>();
        if (data == nullptr) return false;
        for (int64_t i = 0; i < elemCount; ++i) pads[i] = static_cast<int64_t>(data[i]);
    }
    return true;
}
} // namespace

static ge::graphStatus InferShapePadV3Grad(gert::InferShapeContext* context)
{
    const gert::Shape* xShape = context->GetInputShape(IN_X_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    gert::Shape* yShape = context->GetOutputShape(OUT_Y_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);

    const size_t rank = xShape->GetDimNum();
    if (rank == 0 || rank > static_cast<size_t>(MAX_RANK)) {
        *yShape = *xShape;
        return ge::GRAPH_SUCCESS;
    }

    int64_t pads[2 * MAX_RANK] = {0};
    int64_t elemCount = 0;
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    const bool* contigPtr = (attrs != nullptr) ? attrs->GetAttrPointer<bool>(1) : nullptr;
    const bool contig = (contigPtr == nullptr) ? true : (*contigPtr);

    auto padsDesc = context->GetInputDesc(IN_PADDINGS_IDX);
    bool ok = (padsDesc != nullptr) && GetPaddings(context, padsDesc->GetDataType(), pads, elemCount);
    if (!ok) {
        yShape->SetDimNum(rank);
        for (size_t i = 0; i < rank; ++i) yShape->SetDim(i, -1);
        return ge::GRAPH_SUCCESS;
    }

    yShape->SetDimNum(rank);
    for (size_t i = 0; i < rank; ++i) {
        const int64_t fi = contig ? static_cast<int64_t>(2 * i) : static_cast<int64_t>(i);
        const int64_t bi = contig ? static_cast<int64_t>(2 * i + 1) : static_cast<int64_t>(rank + i);
        const int64_t pf = (fi < elemCount) ? pads[fi] : 0;
        const int64_t pb = (bi < elemCount) ? pads[bi] : 0;
        const int64_t dim = xShape->GetDim(i) - pf - pb;
        yShape->SetDim(i, (dim > 0) ? dim : 0);
    }
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(PadV3Grad).InferShape(InferShapePadV3Grad).InputsDataDependency({1});
} // namespace ops
