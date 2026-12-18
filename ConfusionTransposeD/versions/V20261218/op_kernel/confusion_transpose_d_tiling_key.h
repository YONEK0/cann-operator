/*!
 * \file confusion_transpose_d_tiling_key.h
 * \brief 9 slim bare-CCE template modes (single binary via DataTypeForBinQuery).
 */

#ifndef __CONFUSIONTRANSPOSED_TILING_KEY_H__
#define __CONFUSIONTRANSPOSED_TILING_KEY_H__

#include "ascendc/host_api/tiling/template_argument.h"

#define CTD_TPL_IDENTITY      0
#define CTD_TPL_TINY_GATHER   1
#define CTD_TPL_BLOCK_ALIGNED 2
#define CTD_TPL_PLANE_GATHER  3
#define CTD_TPL_MAT_B8        4
#define CTD_TPL_MAT_B16       5
#define CTD_TPL_MAT_B32       6
#define CTD_TPL_MAT_B64_GEN   7
#define CTD_TPL_PERIODIC      8

ASCENDC_TPL_ARGS_DECL(
    ConfusionTransposeD,
    ASCENDC_TPL_UINT_DECL(
        schMode, 4, ASCENDC_TPL_UI_LIST,
        CTD_TPL_IDENTITY,
        CTD_TPL_TINY_GATHER,
        CTD_TPL_BLOCK_ALIGNED,
        CTD_TPL_PLANE_GATHER,
        CTD_TPL_MAT_B8,
        CTD_TPL_MAT_B16,
        CTD_TPL_MAT_B32,
        CTD_TPL_MAT_B64_GEN,
        CTD_TPL_PERIODIC));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_UINT_SEL(
        schMode, ASCENDC_TPL_UI_LIST,
        CTD_TPL_IDENTITY,
        CTD_TPL_TINY_GATHER,
        CTD_TPL_BLOCK_ALIGNED,
        CTD_TPL_PLANE_GATHER,
        CTD_TPL_MAT_B8,
        CTD_TPL_MAT_B16,
        CTD_TPL_MAT_B32,
        CTD_TPL_MAT_B64_GEN,
        CTD_TPL_PERIODIC)));

#endif
