/*!
 * \file quant_update_scatter_tiling_key.h
 * \brief Tiling template key definitions (7 isolated schedule templates per dtype binary).
 */
#ifndef __QUANTUPDATESCATTER_TILING_KEY_H__
#define __QUANTUPDATESCATTER_TILING_KEY_H__

#include "ascendc/host_api/tiling/template_argument.h"

#define QUS_TPL_MICRO_C64_P1  0
#define QUS_TPL_MICRO_C64     1
#define QUS_TPL_MICRO_WIDE    2
#define QUS_TPL_MICRO_ROWPAR  3
#define QUS_TPL_MICRO_PAR     4
#define QUS_TPL_FUSED_UB_AL32 5
#define QUS_TPL_GENERAL       6

ASCENDC_TPL_ARGS_DECL(
    QuantUpdateScatter,
    ASCENDC_TPL_UINT_DECL(
        schMode, 7, ASCENDC_TPL_UI_LIST,
        QUS_TPL_MICRO_C64_P1, QUS_TPL_MICRO_C64, QUS_TPL_MICRO_WIDE,
        QUS_TPL_MICRO_ROWPAR, QUS_TPL_MICRO_PAR,
        QUS_TPL_FUSED_UB_AL32, QUS_TPL_GENERAL));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_UINT_SEL(
        schMode, ASCENDC_TPL_UI_LIST,
        QUS_TPL_MICRO_C64_P1, QUS_TPL_MICRO_C64, QUS_TPL_MICRO_WIDE,
        QUS_TPL_MICRO_ROWPAR, QUS_TPL_MICRO_PAR,
        QUS_TPL_FUSED_UB_AL32, QUS_TPL_GENERAL)));

#endif // __QUANTUPDATESCATTER_TILING_KEY_H__
