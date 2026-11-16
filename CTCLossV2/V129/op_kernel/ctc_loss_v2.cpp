#include "ctc_loss_v2.h"

template <uint32_t schMode>
__global__ __aicore__ void ctc_loss_v2(
    GM_ADDR log_probs, GM_ADDR targets, GM_ADDR input_lengths, GM_ADDR target_lengths,
    GM_ADDR neg_log_likelihood, GM_ADDR log_alpha, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(CtcLossV2TilingData);
    GET_TILING_DATA_WITH_STRUCT(CtcLossV2TilingData, tilingData, tiling);
    NsCtcLossV2::CtcLossV2<DTYPE_TARGETS, DTYPE_TARGET_LENGTHS,
        schMode == CTCLOSSV2_TPL_SCH_MODE_0,
        schMode == CTCLOSSV2_TPL_SCH_MODE_2 || schMode == CTCLOSSV2_TPL_SCH_MODE_5 ||
            schMode == CTCLOSSV2_TPL_SCH_MODE_7 || schMode == CTCLOSSV2_TPL_SCH_MODE_9,
        schMode == CTCLOSSV2_TPL_SCH_MODE_3 || schMode == CTCLOSSV2_TPL_SCH_MODE_6,
        schMode >= CTCLOSSV2_TPL_SCH_MODE_4, schMode == CTCLOSSV2_TPL_SCH_MODE_7,
        DTYPE_INPUT_LENGTHS, schMode == CTCLOSSV2_TPL_SCH_MODE_8,
        schMode == CTCLOSSV2_TPL_SCH_MODE_9> op;
    op.Init(log_probs, targets, input_lengths, target_lengths, neg_log_likelihood, log_alpha, &tilingData);
    op.Process();
}
