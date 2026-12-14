#include "multilabel_margin_loss.h"

template <uint32_t schMode>
__global__ __aicore__ void multilabel_margin_loss(
    GM_ADDR x, GM_ADDR target, GM_ADDR y, GM_ADDR is_target, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(MultilabelMarginLossTilingData);
    const __gm__ MultilabelMarginLossTilingData* td =
        reinterpret_cast<const __gm__ MultilabelMarginLossTilingData*>(tiling);

    if constexpr (schMode == MML_TPL_MICRO) {
        (void)workspace;
        NsMultilabelMarginLoss::RunMicro<DTYPE_X>(x, target, y, is_target, td);
    } else if constexpr (schMode == MML_TPL_AIV_TINY_1ROW) {
        (void)workspace;
        NsMultilabelMarginLoss::RunAivTiny1RowC64<DTYPE_X>(x, target, y, is_target, td);
    } else if constexpr (schMode == MML_TPL_AIV_TINY_C16) {
        (void)workspace;
        NsMultilabelMarginLoss::RunAivTinyC16<DTYPE_X>(x, target, y, is_target, td);
    } else if constexpr (schMode == MML_TPL_AIV_TINY_C32) {
        (void)workspace;
        NsMultilabelMarginLoss::RunAivTinyC32<DTYPE_X>(x, target, y, is_target, td);
    } else if constexpr (schMode == MML_TPL_AIV_TINY_C64) {
        (void)workspace;
        NsMultilabelMarginLoss::RunAivTinyC64<DTYPE_X>(x, target, y, is_target, td);
    } else if constexpr (schMode == MML_TPL_AIV_TINY_WIDE) {
        (void)workspace;
        NsMultilabelMarginLoss::RunAivTinyWide<DTYPE_X>(x, target, y, is_target, td);
    } else if constexpr (schMode == MML_TPL_AIV_MULTI) {
        (void)workspace;
        NsMultilabelMarginLoss::RunAivMulti<DTYPE_X>(x, target, y, is_target, td);
    } else if constexpr (schMode == MML_TPL_MIX_REDUCE) {
        NsMultilabelMarginLoss::RunMixReduce<DTYPE_X>(x, target, y, is_target, workspace, td);
    } else {
        NsMultilabelMarginLoss::RunStreamHuge<DTYPE_X>(x, target, y, is_target, workspace, td);
    }
}
