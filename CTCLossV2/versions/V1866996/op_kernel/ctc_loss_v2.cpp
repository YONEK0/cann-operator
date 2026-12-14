#include "ctc_loss_v2.h"

template <uint32_t schMode>
__global__ __aicore__ void ctc_loss_v2(
    GM_ADDR log_probs, GM_ADDR targets, GM_ADDR input_lengths, GM_ADDR target_lengths,
    GM_ADDR neg_log_likelihood, GM_ADDR log_alpha, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(CtcLossV2TilingData);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
    const __gm__ CtcLossV2TilingData* tdGm = reinterpret_cast<const __gm__ CtcLossV2TilingData*>(tiling);
    if constexpr (schMode == CTCLOSSV2_TPL_SCH_EMPTY) {
        (void)workspace;
        NsCtcLossV2Micro::RunEmptyMicro<DTYPE_INPUT_LENGTHS, DTYPE_TARGET_LENGTHS>(
            log_probs, input_lengths, target_lengths, neg_log_likelihood, log_alpha, tdGm);
    } else if constexpr (schMode == CTCLOSSV2_TPL_SCH_SMALL_TINY) {
        (void)workspace;
        const int64_t blkIdx = AscendC::GetBlockIdx();
        if (blkIdx < tdGm->batch) {
            NsCtcLossV2Micro::RunSmallFastTiny<DTYPE_TARGETS, DTYPE_INPUT_LENGTHS, DTYPE_TARGET_LENGTHS>(
                log_probs, targets, input_lengths, target_lengths, neg_log_likelihood, log_alpha, tdGm, blkIdx);
        }
    } else if constexpr (schMode == CTCLOSSV2_TPL_SCH_SMALL_FAST) {
        (void)workspace;
        const int64_t blkIdx = AscendC::GetBlockIdx();
        if (blkIdx < tdGm->batch) {
            NsCtcLossV2Micro::RunSmallFastCore<DTYPE_TARGETS, DTYPE_INPUT_LENGTHS, DTYPE_TARGET_LENGTHS>(
                log_probs, targets, input_lengths, target_lengths, neg_log_likelihood, log_alpha, tdGm, blkIdx);
        }
    } else if constexpr (schMode == CTCLOSSV2_TPL_SCH_BATCH_LOCKSTEP) {
        (void)workspace;
        NsCtcLossV2Lockstep::RunBatchLockstep<DTYPE_TARGETS, DTYPE_INPUT_LENGTHS, DTYPE_TARGET_LENGTHS>(
            log_probs, targets, input_lengths, target_lengths, neg_log_likelihood, log_alpha, tdGm);
    } else {
        if constexpr (schMode == CTCLOSSV2_TPL_SCH_GENERAL_SMALLC) {
            if (__builtin_expect(tdGm->reserved > 0U, 1)) {
                const int64_t blkIdx = AscendC::GetBlockIdx();
                if (blkIdx >= tdGm->batch ||
                    NsCtcLossV2Lockstep::RunMediumFastMicro<DTYPE_TARGETS, DTYPE_INPUT_LENGTHS, DTYPE_TARGET_LENGTHS>(
                        log_probs, targets, input_lengths, target_lengths,
                        neg_log_likelihood, log_alpha, tdGm, blkIdx)) {
                    return;
                }
            }
        }
        NsCtcLossV2::CtcLossV2<DTYPE_TARGETS, DTYPE_INPUT_LENGTHS, DTYPE_TARGET_LENGTHS, schMode> op;
        op.Init(log_probs, targets, input_lengths, target_lengths,
                neg_log_likelihood, log_alpha, workspace, tdGm);
        op.Process();
        if constexpr (schMode == CTCLOSSV2_TPL_SCH_TEMPORAL_SPLIT ||
                      schMode == CTCLOSSV2_TPL_SCH_TIME_SCAN ||
                      schMode == CTCLOSSV2_TPL_SCH_BANDED_SCAN) {
            AscendC::SetSyncBaseAddr(0);
        }
    }
}
