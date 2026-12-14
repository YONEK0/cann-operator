/*!
 * \file confusion_transpose_d_infershape.cpp
 * \brief Shape and dtype inference for the fused reshape/transpose operator.
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "exe_graph/runtime/infer_datatype_context.h"
/*!
 * \file confusion_transpose_d_shape_utils.h
 * \brief Shared reshape/transpose validation, independent of CANN runtime APIs.
 */

#ifndef CONFUSION_TRANSPOSE_D_SHAPE_UTILS_H
#define CONFUSION_TRANSPOSE_D_SHAPE_UTILS_H

#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace confusion_transpose_d {

constexpr size_t kMaxRank = 8;

struct ShapePlan {
    std::vector<int64_t> outputShape;
    // Logical shape immediately before the transpose.
    std::vector<int64_t> transposeShape;
    std::vector<int64_t> permutation;
    // This linear order also describes the result after a final reshape.
    std::vector<int64_t> outputDims;
    std::vector<int64_t> inputStrides;
    int64_t totalNum = 0;
    bool dynamic = false;
};

inline bool ShapeElementCount(const std::vector<int64_t>& shape, bool allowUnknown,
                              int64_t& count, bool& dynamic, std::string& error)
{
    bool hasZero = false;
    dynamic = false;
    for (const int64_t dim : shape) {
        if (dim < 0) {
            if (dim != -1 || !allowUnknown) {
                error = "input dimensions must be nonnegative at tiling time";
                return false;
            }
            dynamic = true;
        }
        hasZero = hasZero || dim == 0;
    }
    if (hasZero) {
        count = 0;
        return true;
    }
    count = 1;
    for (const int64_t dim : shape) {
        if (dim > 0) {
            if (count > std::numeric_limits<int64_t>::max() / dim) {
                error = "tensor element count exceeds int64 range";
                return false;
            }
            count *= dim;
        }
    }
    if (dynamic) {
        count = -1;
    }
    return true;
}

inline bool ResolveReshape(const std::vector<int64_t>& requested, int64_t totalNum,
                           std::vector<int64_t>& resolved, std::string& error)
{
    resolved = requested;
    int64_t inferredAxis = -1;
    bool hasZero = false;
    for (size_t i = 0; i < requested.size(); ++i) {
        const int64_t dim = requested[i];
        if (dim == -1) {
            if (inferredAxis != -1) {
                error = "shape may contain at most one inferred dimension";
                return false;
            }
            inferredAxis = static_cast<int64_t>(i);
        } else if (dim < 0) {
            error = "shape dimensions must be nonnegative or -1";
            return false;
        }
        hasZero = hasZero || dim == 0;
    }
    int64_t knownProduct = hasZero ? 0 : 1;
    if (!hasZero) {
        for (const int64_t dim : requested) {
            if (dim > 0) {
                if (knownProduct > std::numeric_limits<int64_t>::max() / dim) {
                    error = "reshape element count exceeds int64 range";
                    return false;
                }
                knownProduct *= dim;
            }
        }
    }
    if (inferredAxis >= 0) {
        if (knownProduct == 0) {
            error = "cannot infer a reshape dimension when known dimensions multiply to zero";
            return false;
        }
        if (totalNum >= 0) {
            if (totalNum % knownProduct != 0) {
                error = "reshape dimensions do not divide the input element count";
                return false;
            }
            resolved[static_cast<size_t>(inferredAxis)] = totalNum / knownProduct;
        }
    } else if (totalNum >= 0 && knownProduct != totalNum) {
        error = "reshape must preserve the input element count";
        return false;
    }
    return true;
}

inline bool NormalizePermutation(const std::vector<int64_t>& requested, size_t rank,
                                 std::vector<int64_t>& permutation, std::string& error)
{
    if (requested.size() != rank) {
        error = "perm length must equal the rank of the tensor being transposed";
        return false;
    }
    permutation.resize(rank);
    std::vector<bool> seen(rank, false);
    for (size_t i = 0; i < rank; ++i) {
        int64_t axis = requested[i];
        if (axis < 0) {
            axis += static_cast<int64_t>(rank);
        }
        if (axis < 0 || axis >= static_cast<int64_t>(rank) || seen[static_cast<size_t>(axis)]) {
            error = "perm must contain each axis exactly once";
            return false;
        }
        permutation[i] = axis;
        seen[static_cast<size_t>(axis)] = true;
    }
    return true;
}

inline bool BuildShapePlan(const std::vector<int64_t>& inputShape,
                           const std::vector<int64_t>& permutation,
                           const std::vector<int64_t>& reshapeShape, bool transposeFirst,
                           ShapePlan& plan, std::string& error, bool allowUnknown = false)
{
    plan = ShapePlan{};
    error.clear();
    if (inputShape.size() > kMaxRank || permutation.size() > kMaxRank || reshapeShape.size() > kMaxRank) {
        error = "ConfusionTransposeD supports at most eight dimensions";
        return false;
    }
    const bool unknownRank = inputShape.size() == 1 && inputShape[0] == -2;
    if (unknownRank) {
        if (!allowUnknown) {
            error = "input rank must be known at tiling time";
            return false;
        }
        plan.totalNum = -1;
        plan.dynamic = true;
    } else if (!ShapeElementCount(inputShape, allowUnknown, plan.totalNum, plan.dynamic, error)) {
        return false;
    }

    std::vector<int64_t> resolvedShape;
    if (!ResolveReshape(reshapeShape, plan.totalNum, resolvedShape, error)) {
        return false;
    }
    if (transposeFirst) {
        plan.transposeShape = unknownRank ? std::vector<int64_t>(permutation.size(), -1) : inputShape;
    } else {
        plan.transposeShape = resolvedShape;
    }
    if (!NormalizePermutation(permutation, plan.transposeShape.size(), plan.permutation, error)) {
        return false;
    }
    plan.outputDims.resize(plan.permutation.size());
    plan.inputStrides.assign(plan.permutation.size(), 0);
    std::vector<int64_t> strides(plan.permutation.size(), 0);
    if (!plan.dynamic && plan.totalNum > 0) {
        int64_t stride = 1;
        for (size_t i = plan.transposeShape.size(); i > 0; --i) {
            strides[i - 1] = stride;
            stride *= plan.transposeShape[i - 1];
        }
    }
    for (size_t i = 0; i < plan.permutation.size(); ++i) {
        const size_t axis = static_cast<size_t>(plan.permutation[i]);
        plan.outputDims[i] = plan.transposeShape[axis];
        plan.inputStrides[i] = strides[axis];
    }
    plan.outputShape = transposeFirst ? resolvedShape : plan.outputDims;
    return true;
}

} // namespace confusion_transpose_d

#endif // CONFUSION_TRANSPOSE_D_SHAPE_UTILS_H


namespace ops {

static ge::graphStatus InferShapeConfusionTransposeD(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape* inputShape = context->GetInputShape(0);
    gert::Shape* outputShape = context->GetOutputShape(0);
    const auto* attrs = context->GetAttrs();
    if (inputShape == nullptr || outputShape == nullptr || attrs == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto* permAttr = attrs->GetListInt(0);
    const auto* shapeAttr = attrs->GetListInt(1);
    const auto* transposeFirst = attrs->GetBool(2);
    if (permAttr == nullptr || shapeAttr == nullptr || transposeFirst == nullptr) {
        return ge::GRAPH_FAILED;
    }
    std::vector<int64_t> inputDims;
    inputDims.reserve(inputShape->GetDimNum());
    for (size_t i = 0; i < inputShape->GetDimNum(); ++i) {
        inputDims.push_back(inputShape->GetDim(i));
    }
    std::vector<int64_t> permutation;
    for (size_t i = 0; i < permAttr->GetSize(); ++i) {
        permutation.push_back(permAttr->GetData()[i]);
    }
    std::vector<int64_t> reshapeShape;
    for (size_t i = 0; i < shapeAttr->GetSize(); ++i) {
        reshapeShape.push_back(shapeAttr->GetData()[i]);
    }
    confusion_transpose_d::ShapePlan plan;
    std::string error;
    if (!confusion_transpose_d::BuildShapePlan(inputDims, permutation, reshapeShape,
                                              *transposeFirst, plan, error, true)) {
        return ge::GRAPH_FAILED;
    }
    outputShape->SetDimNum(plan.outputShape.size());
    for (size_t i = 0; i < plan.outputShape.size(); ++i) {
        outputShape->SetDim(i, plan.outputShape[i]);
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeConfusionTransposeD(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    context->SetOutputDataType(0, context->GetInputDataType(0));
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(ConfusionTransposeD)
    .InferShape(InferShapeConfusionTransposeD)
    .InferDataType(InferDataTypeConfusionTransposeD);

} // namespace ops
