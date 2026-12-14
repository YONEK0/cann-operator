/*!
 * \file p_relu_grad_update_tiling_key.h
 * \brief Tiling 模板参数定义（七轨调度隔离，dtype 由 DTYPE_GRADS 分发）
 *
 * schMode 调度模式（3-bit, 0..6）：
 *   0 -> SCH_TINY_SCALAR    (<=2048 标量权重或 C==1，零 wv 微核)
 *   1 -> SCH_FLAT_1D        (大 shape 1D 连续大块 + Ping-Pong + 权重 UB 表)
 *   2 -> SCH_PERIODIC       (大 shape 小 inner 周期权重物化 + Ping-Pong)
 *   3 -> SCH_ROWS_GENERAL   (大 inner 分块 / 非对齐 2D / ROW 权重 / 空张量兜底)
 *   4 -> SCH_TINY_INNER1    (<=2048 inner==1 或 ROW 权重，零标量循环 + 1-shot Adds)
 *   5 -> SCH_TINY_ALIGNED   (<=2048 32B 对齐小 shape，纯 DataCopy + 1-shot Adds)
 *   6 -> SCH_TINY_UNALIGNED (<=2048 任意非对齐小 shape，Copy2D + FillWeightRange 零 SetValue)
 */

#ifndef __PRELUGRADUPDATE_TILING_KEY_H__
#define __PRELUGRADUPDATE_TILING_KEY_H__

#include "ascendc/host_api/tiling/template_argument.h"

#define PRELUGRADUPDATE_TPL_SCH_MODE_0 0
#define PRELUGRADUPDATE_TPL_SCH_MODE_1 1
#define PRELUGRADUPDATE_TPL_SCH_MODE_2 2
#define PRELUGRADUPDATE_TPL_SCH_MODE_3 3
#define PRELUGRADUPDATE_TPL_SCH_MODE_4 4
#define PRELUGRADUPDATE_TPL_SCH_MODE_5 5
#define PRELUGRADUPDATE_TPL_SCH_MODE_6 6

ASCENDC_TPL_ARGS_DECL(
    PReluGradUpdate,
    ASCENDC_TPL_UINT_DECL(schMode, 3, ASCENDC_TPL_UI_LIST,
                          PRELUGRADUPDATE_TPL_SCH_MODE_0,
                          PRELUGRADUPDATE_TPL_SCH_MODE_1,
                          PRELUGRADUPDATE_TPL_SCH_MODE_2,
                          PRELUGRADUPDATE_TPL_SCH_MODE_3,
                          PRELUGRADUPDATE_TPL_SCH_MODE_4,
                          PRELUGRADUPDATE_TPL_SCH_MODE_5,
                          PRELUGRADUPDATE_TPL_SCH_MODE_6));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_UINT_SEL(schMode, ASCENDC_TPL_UI_LIST,
                         PRELUGRADUPDATE_TPL_SCH_MODE_0,
                         PRELUGRADUPDATE_TPL_SCH_MODE_1,
                         PRELUGRADUPDATE_TPL_SCH_MODE_2,
                         PRELUGRADUPDATE_TPL_SCH_MODE_3,
                         PRELUGRADUPDATE_TPL_SCH_MODE_4,
                         PRELUGRADUPDATE_TPL_SCH_MODE_5,
                         PRELUGRADUPDATE_TPL_SCH_MODE_6)));

#endif
