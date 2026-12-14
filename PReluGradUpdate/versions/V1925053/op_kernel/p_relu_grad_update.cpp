/*!
 * \file p_relu_grad_update.cpp
 * \brief PReluGradUpdate 算子 kernel 入口（七轨调度分发）
 */

#include "p_relu_grad_update.h"

#ifndef DTYPE_GRADS
#define DTYPE_GRADS float
#endif

template <uint32_t schMode>
__global__ __aicore__ void p_relu_grad_update(
    GM_ADDR grads, GM_ADDR features, GM_ADDR weights,
    GM_ADDR dx, GM_ADDR update, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(PReluGradUpdateTilingData);
    (void)workspace;
    const __gm__ PReluGradUpdateTilingData* td =
        reinterpret_cast<const __gm__ PReluGradUpdateTilingData*>(tiling);

    if constexpr (schMode == PRELUGRADUPDATE_TPL_SCH_MODE_0) {
        NsPReluGradUpdate::RunTinyScalar<DTYPE_GRADS>(grads, features, weights, dx, update, td);
    } else if constexpr (schMode == PRELUGRADUPDATE_TPL_SCH_MODE_4) {
        NsPReluGradUpdate::RunTinyInner1<DTYPE_GRADS>(grads, features, weights, dx, update, td);
    } else if constexpr (schMode == PRELUGRADUPDATE_TPL_SCH_MODE_5) {
        NsPReluGradUpdate::RunTinyAligned<DTYPE_GRADS>(grads, features, weights, dx, update, td);
    } else if constexpr (schMode == PRELUGRADUPDATE_TPL_SCH_MODE_6) {
        NsPReluGradUpdate::RunTinyUnaligned<DTYPE_GRADS>(grads, features, weights, dx, update, td);
    } else if constexpr (schMode == PRELUGRADUPDATE_TPL_SCH_MODE_1) {
        NsPReluGradUpdate::RunFlat1D<DTYPE_GRADS>(grads, features, weights, dx, update, td);
    } else if constexpr (schMode == PRELUGRADUPDATE_TPL_SCH_MODE_2) {
        NsPReluGradUpdate::RunPeriodic<DTYPE_GRADS>(grads, features, weights, dx, update, td);
    } else {
        NsPReluGradUpdate::RunRowsGeneral<DTYPE_GRADS>(grads, features, weights, dx, update, td);
    }
}
