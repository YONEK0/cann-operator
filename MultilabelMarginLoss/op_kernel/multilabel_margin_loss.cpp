#include "multilabel_margin_loss.h"
template <uint32_t schMode>
__global__ __aicore__ void multilabel_margin_loss(GM_ADDR x, GM_ADDR target, GM_ADDR y,
    GM_ADDR is_target, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(MultilabelMarginLossTilingData);
    GET_TILING_DATA_WITH_STRUCT(MultilabelMarginLossTilingData, data, tiling);
    // Hardware SyncAll requires the FFTS-capable vector task type on Ascend910B.
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
    GM_ADDR userWorkspace = workspace == nullptr ? nullptr : AscendC::GetUserWorkspace(workspace);
    if constexpr (schMode == MLML_TINY_PAIRS_FP32) {
        NsMultilabelMarginLoss::MultilabelMarginLoss<float> op;
        op.Init(x, target, y, is_target, userWorkspace, data); op.ProcessTinyPairs();
    } else if constexpr (schMode == MLML_FP32) {
        NsMultilabelMarginLoss::MultilabelMarginLoss<float> op;
        op.Init(x, target, y, is_target, userWorkspace, data); op.Process();
    } else if constexpr (schMode == MLML_FP16) {
        NsMultilabelMarginLoss::MultilabelMarginLoss<half> op;
        op.Init(x, target, y, is_target, userWorkspace, data); op.Process();
    } else if constexpr (schMode == MLML_BF16) {
        NsMultilabelMarginLoss::MultilabelMarginLoss<bfloat16_t> op;
        op.Init(x, target, y, is_target, userWorkspace, data); op.Process();
    } else if constexpr (schMode == MLML_SIMPLE_FP32) {
        NsMultilabelMarginLoss::MultilabelMarginLoss<float, true> op;
        op.Init(x, target, y, is_target, userWorkspace, data); op.Process();
    } else if constexpr (schMode == MLML_SIMPLE_FP16) {
        NsMultilabelMarginLoss::MultilabelMarginLoss<half, true> op;
        op.Init(x, target, y, is_target, userWorkspace, data); op.Process();
    } else if constexpr (schMode == MLML_SIMPLE_BF16) {
        NsMultilabelMarginLoss::MultilabelMarginLoss<bfloat16_t, true> op;
        op.Init(x, target, y, is_target, userWorkspace, data); op.Process();
    } else if constexpr (schMode == MLML_BATCH_FP32) {
        NsMultilabelMarginLoss::MultilabelMarginLoss<float, false, true> op;
        op.Init(x, target, y, is_target, userWorkspace, data); op.Process();
    } else if constexpr (schMode == MLML_BATCH_FP16) {
        NsMultilabelMarginLoss::MultilabelMarginLoss<half, false, true> op;
        op.Init(x, target, y, is_target, userWorkspace, data); op.Process();
    } else if constexpr (schMode == MLML_BATCH_BF16) {
        NsMultilabelMarginLoss::MultilabelMarginLoss<bfloat16_t, false, true> op;
        op.Init(x, target, y, is_target, userWorkspace, data); op.Process();
    } else if constexpr (schMode == MLML_BATCH32_FP32) {
        NsMultilabelMarginLoss::MultilabelMarginLoss<float, false, true, 32> op;
        op.Init(x, target, y, is_target, userWorkspace, data); op.Process();
    } else if constexpr (schMode == MLML_BATCH16_FP32) {
        NsMultilabelMarginLoss::MultilabelMarginLoss<float, false, true, 16> op;
        op.Init(x, target, y, is_target, userWorkspace, data); op.Process();
    } else if constexpr (schMode == MLML_BATCH32_FP16) {
        NsMultilabelMarginLoss::MultilabelMarginLoss<half, false, true, 32> op;
        op.Init(x, target, y, is_target, userWorkspace, data); op.Process();
    } else if constexpr (schMode == MLML_BATCH32_BF16) {
        NsMultilabelMarginLoss::MultilabelMarginLoss<bfloat16_t, false, true, 32> op;
        op.Init(x, target, y, is_target, userWorkspace, data); op.Process();
    } else if constexpr (schMode == MLML_BATCH16_FP16) {
        NsMultilabelMarginLoss::MultilabelMarginLoss<half, false, true, 16> op;
        op.Init(x, target, y, is_target, userWorkspace, data); op.Process();
    } else if constexpr (schMode == MLML_BATCH8_FP32) {
        NsMultilabelMarginLoss::MultilabelMarginLoss<float, false, true, 8> op;
        op.Init(x, target, y, is_target, userWorkspace, data); op.Process();
    } else if constexpr (schMode == MLML_SORTED_BATCH8_FP32) {
        NsMultilabelMarginLoss::MultilabelMarginLoss<float, false, true, 8, true> op;
        op.Init(x, target, y, is_target, userWorkspace, data); op.Process();
    } else if constexpr (schMode == MLML_SORTED_BATCH_FP32) {
        if (data.columns <= 127) {
            NsMultilabelMarginLoss::MultilabelMarginLoss<float, false, true, 32, true> op;
            op.Init(x, target, y, is_target, userWorkspace, data); op.Process();
        } else if (data.columns <= 255) {
            NsMultilabelMarginLoss::MultilabelMarginLoss<DTYPE_X, false, true, 16, true> op;
            op.Init(x, target, y, is_target, userWorkspace, data); op.Process();
        } else {
            NsMultilabelMarginLoss::MultilabelMarginLoss<float, false, true, 8, true> op;
            op.Init(x, target, y, is_target, userWorkspace, data); op.Process();
        }
    } else {
        NsMultilabelMarginLoss::MultilabelMarginLoss<bfloat16_t, false, true, 16> op;
        op.Init(x, target, y, is_target, userWorkspace, data); op.Process();
    }
    // The mixed-task wrapper initializes this register, including single-core paths.
    AscendC::SetSyncBaseAddr(0);
}
