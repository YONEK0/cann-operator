// [题目4 LayerNormV3] 本文件应整文件覆盖 --> op_host/layer_norm_v3_infershape.cpp  （由 tools/gen_web_submission.py 生成，勿与其它题目混用）
//
// * \file layer_norm_v3_infershape.cpp
// * \brief LayerNormV3 算子形状推导实现
// *
// * y      : 与 x 同形状
// * mean   : x 的形状把 [begin_norm_axis, rank) 这些维置 1
// * rstd   : 同 mean
//
#include <cstdint>

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "exe_graph/runtime/infer_datatype_context.h"
#include "../op_kernel/layer_norm_v3_tiling_data.h"

/*!
 * \file layer_norm_v3_shape_utils.h
 * \brief LayerNormV3 的轴解析、形状推导与归一化参数规划（不依赖 CANN 运行时）
 *
 * 语义与内置 TBE LayerNormV3 一致：
 *   mean/rstd 沿 x 的 [begin_norm_axis, rank) 这些轴统计，形状为 x 的形状把该区间各维置 1；
 *   y = (x - mean) * rstd * gamma + beta，gamma/beta 的形状为 x[begin_params_axis:]。
 *
 * gamma/beta 对一行（归一化块）的作用可以写成
 *     gammaIndex(j) = paramPlaneBase(row) + j % paramLength
 * 其中 paramLength 是一行内的重复周期，paramPlaneBase(row) = (row % paramPlane) * rowLength。
 * 这个统一形式覆盖了 begin_params_axis 与 begin_norm_axis 相等、更小、更大三种情况。
 */


#include <cstdint>
#include <limits>
#include <string>


namespace layer_norm_v3 {

constexpr int64_t kMaxRank = LAYERNORMV3_MAX_RANK;

//! 归一化行/列拆分结果
struct ShapePlan {
    int32_t mappedRank = 0;
    int64_t paramStride[kMaxRank] = {};
    int64_t rank = 0;          // x 的维度数
    int64_t normAxis = 0;      // 归一化起始轴（已归一化到 [0, rank]）
    int64_t paramsAxis = 0;    // 参数起始轴（已归一化到 [0, rank]）
    int64_t rows = 1;          // 归一化行数
    int64_t rowLength = 1;     // 每行元素数
    int64_t paramPlane = 1;    // 共享同一块参数的连续行数
    int64_t paramLength = 1;   // 参数在一行内的重复周期
    int64_t paramNum = 1;      // gamma/beta 元素总数
};

inline int64_t NormalizeAxis(int64_t axis, int64_t rank)
{
    return axis < 0 ? axis + rank : axis;
}

//! 只做轴合法性判断，供 infershape 使用（不涉及元素个数，容忍 -1 动态维）
inline bool ResolveNormAxis(int64_t rank, int64_t beginNormAxis, int64_t& normAxisOut)
{
    const int64_t axis = NormalizeAxis(beginNormAxis, rank);
    if (axis < 0 || axis > rank) {
        return false;
    }
    normAxisOut = axis;
    return true;
}

inline bool ProductOf(const int64_t* shape, int64_t begin, int64_t end, int64_t& product, std::string& error)
{
    product = 1;
    for (int64_t d = begin; d < end; ++d) {
        if (shape[d] < 0) {
            error = "dynamic shapes are not supported at tiling time";
            return false;
        }
        if (shape[d] != 0 && product > std::numeric_limits<int64_t>::max() / shape[d]) {
            error = "element count exceeds int64 range";
            return false;
        }
        product *= shape[d];
    }
    return true;
}

/*!
 * \brief 解析 x / gamma 形状与两个轴属性，得到分块规划所需的全部静态信息
 * \param paramShape gamma（与 beta 同形状）的维度；paramRank 为 0 表示标量广播
 */
inline bool ResolvePlan(const int64_t* xShape, int64_t rank, const int64_t* paramShape, int64_t paramRank,
                        int64_t beginNormAxis, int64_t beginParamsAxis, ShapePlan& plan, std::string& error)
{
    error.clear();
    plan = ShapePlan{};
    if (xShape == nullptr) {
        error = "x shape is missing";
        return false;
    }
    if (rank < 0 || rank > kMaxRank) {
        error = "input rank must be in [0, 8]";
        return false;
    }
    const int64_t normAxis = NormalizeAxis(beginNormAxis, rank);
    const int64_t paramsAxis = NormalizeAxis(beginParamsAxis, rank);
    if (normAxis < 0 || normAxis > rank) {
        error = "begin_norm_axis is out of range";
        return false;
    }
    if (paramsAxis < 0 || paramsAxis > rank) {
        error = "begin_params_axis is out of range";
        return false;
    }
    plan.rank = rank;
    plan.normAxis = normAxis;
    plan.paramsAxis = paramsAxis;
    if (!ProductOf(xShape, 0, normAxis, plan.rows, error)) {
        return false;
    }
    if (!ProductOf(xShape, normAxis, rank, plan.rowLength, error)) {
        return false;
    }

    if (paramRank < 0 || paramRank > rank) {
        error = "parameter rank cannot exceed x rank";
        return false;
    }
    if (paramRank == 0) {
        return true;  // scalar maps to index zero for every element
    } else {
        if (paramShape == nullptr) {
            error = "gamma shape is missing";
            return false;
        }
        if (!ProductOf(paramShape, 0, paramRank, plan.paramNum, error)) {
            return false;
        }
        // The reference appends singleton dimensions until the parameter rank
        // reaches the normalization rank, then uses NumPy broadcasting.
        const int64_t suffix = rank - paramRank;
        const int64_t first = suffix > normAxis ? normAxis : suffix;
        bool referenceFits = true;
        bool exactSuffix = (suffix == paramsAxis);
        for (int64_t d = 0; d < paramRank; ++d) {
            referenceFits &= paramShape[d] == 1 || paramShape[d] == xShape[first + d];
            exactSuffix = exactSuffix && paramShape[d] == xShape[suffix + d];
        }
        if (referenceFits && plan.paramNum == 1) {
            return true;
        }
        if (referenceFits && (!exactSuffix || (first != paramsAxis && plan.paramNum > 1))) {
            plan.mappedRank = static_cast<int32_t>(rank);
            int64_t stride = 1;
            for (int64_t d = paramRank; d-- > 0;) {
                plan.paramStride[first + d] = paramShape[d] == 1 ? 0 : stride;
                stride *= paramShape[d];
            }
            plan.paramLength = plan.paramNum;
            return true;
        }
        if (!exactSuffix) {
            error = "parameter dimensions cannot broadcast to x";
            return false;
        }
    }

    if (paramsAxis < normAxis) {
        // 参数覆盖的维度比归一化块更长：参数逐行整块下发
        int64_t plane = 1;
        if (!ProductOf(xShape, paramsAxis, normAxis, plane, error)) {
            return false;
        }
        plan.paramPlane = plane;
        plan.paramLength = plan.rowLength;
        if (plan.rowLength > 0 && plan.paramNum != plane * plan.rowLength) {
            error = "gamma/beta element count does not match the normalized block";
            return false;
        }
        return true;
    }
    // 参数覆盖的是归一化块末尾的一段：在一行内以 paramLength 为周期重复
    int64_t inner = 1;
    if (!ProductOf(xShape, normAxis, paramsAxis, inner, error)) {
        return false;
    }
    plan.paramPlane = 1;
    if (plan.rowLength == 0) {
        plan.paramLength = plan.paramNum > 0 ? plan.paramNum : 1;
        return true;
    }
    if (inner <= 0 || plan.rowLength % inner != 0) {
        error = "normalized block is not divisible by the parameter block";
        return false;
    }
    plan.paramLength = plan.rowLength / inner;
    if (plan.paramNum != plan.paramLength) {
        error = "gamma/beta element count does not match the parameter block";
        return false;
    }
    return true;
}

} // namespace layer_norm_v3

using namespace ge;

namespace ops {

static ge::graphStatus InferShapeLayerNormV3(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape* xShape = context->GetInputShape(0);
    if (xShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const int64_t rank = static_cast<int64_t>(xShape->GetDimNum());
    if (rank > layer_norm_v3::kMaxRank) {
        return ge::GRAPH_FAILED;
    }
    const auto* attrs = context->GetAttrs();
    if (attrs == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const int64_t* beginNormAxis = attrs->GetInt(0);
    if (beginNormAxis == nullptr) {
        return ge::GRAPH_FAILED;
    }
    int64_t normAxis = 0;
    if (!layer_norm_v3::ResolveNormAxis(rank, *beginNormAxis, normAxis)) {
        return ge::GRAPH_FAILED;
    }

    gert::Shape* yShape = context->GetOutputShape(0);
    if (yShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    *yShape = *xShape;

    for (size_t index = 1; index < 3; ++index) {
        gert::Shape* statShape = context->GetOutputShape(index);
        if (statShape == nullptr) {
            continue;  // Optional output omitted by the caller.
        }
        statShape->SetDimNum(static_cast<size_t>(rank));
        for (int64_t d = 0; d < rank; ++d) {
            const int64_t dim = (d < normAxis) ? xShape->GetDim(static_cast<size_t>(d)) : 1;
            statShape->SetDim(static_cast<size_t>(d), dim);
        }
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeLayerNormV3(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const ge::DataType xDtype = context->GetInputDataType(0);
    for (size_t index = 0; index < 3; ++index) {
        context->SetOutputDataType(index, xDtype);
    }
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(LayerNormV3).InferShape(InferShapeLayerNormV3).InferDataType(InferDataTypeLayerNormV3);

} // namespace ops

// [文件结束] op_host/layer_norm_v3_infershape.cpp（上面这一行是文件最后一行）
