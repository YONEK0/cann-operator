#ifndef MULTILABEL_MARGIN_LOSS_TILING_KEY_H
#define MULTILABEL_MARGIN_LOSS_TILING_KEY_H

#include <cstdint>
#include "ascendc/host_api/tiling/template_argument.h"

constexpr uint32_t MML_TPL_MICRO          = 0U; // N==0 or N<=8, C<=8, K<=8 (~1.2KB 1D-DMA + L1D scalar!)
constexpr uint32_t MML_TPL_AIV_TINY_1ROW  = 1U; // N==1, C<=64, K<=64 (~1.9KB dedicated 1-row leaf!)
constexpr uint32_t MML_TPL_AIV_TINY_C16   = 2U; // 2<=N<=16, C<=16, K<=16 (~3.9KB 4-row-packed leaf!)
constexpr uint32_t MML_TPL_AIV_TINY_C32   = 3U; // 2<=N<=16, C<=32, K<=32 (~3.8KB 2-row-packed leaf!)
constexpr uint32_t MML_TPL_AIV_TINY_C64   = 4U; // 2<=N<=8, C<=64, K<=64 or N<=16, C<=32, K<=64
constexpr uint32_t MML_TPL_AIV_TINY_WIDE  = 5U; // 1-core C>64 or K>64 (incl 1x65..256 100% PIPE_V!)
constexpr uint32_t MML_TPL_AIV_MULTI      = 6U; // Multi-core AIV_ONLY reduction==none
constexpr uint32_t MML_TPL_MIX_REDUCE     = 7U; // Multi-core soft-sync reduction/split
constexpr uint32_t MML_TPL_STREAM_HUGE    = 8U; // Non-resident C>16384 streaming

ASCENDC_TPL_ARGS_DECL(
    MultilabelMarginLoss,
    ASCENDC_TPL_UINT_DECL(
        schMode, 4, ASCENDC_TPL_UI_LIST,
        0, 1, 2, 3, 4, 5, 6, 7, 8));

ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_UINT_SEL(
            schMode, ASCENDC_TPL_UI_LIST,
            0, 1, 2, 3, 4, 5, 6, 7, 8)));

#endif // MULTILABEL_MARGIN_LOSS_TILING_KEY_H
