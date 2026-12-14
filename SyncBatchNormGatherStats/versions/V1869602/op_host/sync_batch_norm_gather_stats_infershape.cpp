/*!
 * \file sync_batch_norm_gather_stats_infershape.cpp
 * \brief SyncBatchNormGatherStats 算子形状推导实现
 *
 * 4 个输出 batch_mean / batch_invstd / new_mean / new_variance 的形状都等于
 * mean（第 4 个输入，index 3）的形状，即 [C]（逐通道统计量）。
 * 注意 total_sum / total_square_sum 的形状是 [N, C]（N 为设备维，本套用例恒为 1），
 * 因此不能简单地 output_i = input_i。
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"

using namespace ge;

namespace ops {

static ge::graphStatus InferShapeSyncBatchNormGatherStats(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }

    // mean 是第 4 个输入（index 3），输出形状与其完全一致
    const gert::Shape* mean_shape = context->GetInputShape(3);
    if (mean_shape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    for (size_t i = 0; i < 4; i++) {
        gert::Shape* output_shape = context->GetOutputShape(i);
        if (output_shape == nullptr) {
            return ge::GRAPH_FAILED;
        }
        *output_shape = *mean_shape;
    }
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(SyncBatchNormGatherStats).InferShape(InferShapeSyncBatchNormGatherStats);

} // namespace ops
