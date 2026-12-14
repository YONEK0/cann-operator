#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <climits>
#include <limits>
#include <utility>
#include <vector>

namespace {
namespace concat_d_plan {
// BEGIN EMBEDDED PLAN
constexpr uint64_t LIMIT = static_cast<uint64_t>(INT64_MAX);
inline uint64_t Gcd(uint64_t a, uint64_t b) {
    while (b != 0) {
        const uint64_t remainder = a % b;
        a = b;
        b = remainder;
    }
    return a;
}
inline bool Mul(uint64_t a, uint64_t b, uint64_t& result) {
    if (b != 0 && a > LIMIT / b) return false;
    result = a * b; return true;
}
// -1 = unknown dimension, [-2] = unknown rank.
inline bool Infer(const std::vector<std::vector<int64_t>>& inputs, int64_t axis,
                  std::vector<int64_t>& output, bool allowUnknown = true) {
    if (inputs.empty()) return false;
    const std::vector<int64_t>* base = nullptr;
    bool unknownRank = false;
    for (const auto& shape : inputs) {
        if (shape.size() == 1 && shape[0] == -2 && allowUnknown) { unknownRank = true; continue; }
        if (shape.empty() || shape.size() > 25) return false;
        for (int64_t d : shape) if (d < (allowUnknown ? -1 : 0)) return false;
        if (base == nullptr) base = &shape;
    }
    if (base == nullptr) { output = {-2}; return allowUnknown; }
    int64_t rank = static_cast<int64_t>(base->size());
    if (axis < -rank || axis >= rank) return false;
    if (axis < 0) axis += rank;
    output = *base;
    uint64_t sum = 0;
    bool unknownAxis = unknownRank;
    for (const auto& shape : inputs) {
        if (shape.size() == 1 && shape[0] == -2 && allowUnknown) continue;
        if (shape.size() != base->size()) return false;
        for (int64_t d = 0; d < rank; ++d) {
            if (d == axis) continue;
            if (output[d] >= 0 && shape[d] >= 0 && output[d] != shape[d]) return false;
            if (output[d] < 0 && shape[d] >= 0) output[d] = shape[d];
        }
        if (shape[axis] < 0) unknownAxis = true;
        else {
            if (sum > LIMIT - static_cast<uint64_t>(shape[axis])) return false;
            sum += shape[axis];
        }
    }
    output[axis] = unknownAxis ? -1 : static_cast<int64_t>(sum);
    return true;
}
// END EMBEDDED PLAN
} // namespace concat_d_plan
} // namespace
namespace ops {
static ge::graphStatus InferShapeConcatD(gert::InferShapeContext* context) {
    if (context == nullptr || context->GetAttrs() == nullptr || context->GetComputeNodeInfo() == nullptr)
        return ge::GRAPH_FAILED;
    const auto* instances = context->GetComputeNodeInfo()->GetInputInstanceInfo(0);
    const auto* axis = context->GetAttrs()->GetAttrPointer<int64_t>(0);
    auto* output = context->GetOutputShape(0);
    if (instances == nullptr || axis == nullptr || output == nullptr) return ge::GRAPH_FAILED;
    std::vector<std::vector<int64_t>> shapes;
    for (size_t i = 0; i < instances->GetInstanceNum(); ++i) {
        const auto* input = context->GetDynamicInputShape(0, i);
        if (input == nullptr) return ge::GRAPH_FAILED;
        std::vector<int64_t> dims;
        for (size_t d = 0; d < input->GetDimNum(); ++d) dims.push_back(input->GetDim(d));
        shapes.push_back(std::move(dims));
    }
    std::vector<int64_t> dims;
    if (!concat_d_plan::Infer(shapes, *axis, dims)) return ge::GRAPH_FAILED;
    output->SetDimNum(dims.size());
    for (size_t d = 0; d < dims.size(); ++d) output->SetDim(d, dims[d]);
    return ge::GRAPH_SUCCESS;
}
IMPL_OP_INFERSHAPE(ConcatD).InferShape(InferShapeConcatD);
} // namespace ops