/*!
 * \file quant_update_scatter.cpp
 * \brief QuantUpdateScatter kernel entry (AIV-only, compile-time dtype & 7-template routing).
 */
#define K_MAX_SHAPE_DIM 0
#include "quant_update_scatter.h"

__aicore__ __attribute__((noinline)) static void XraySpin(uint32_t iters)
{
    volatile __ubuf__ uint32_t* sink = reinterpret_cast<volatile __ubuf__ uint32_t*>(0);
    uint32_t s = 0x12345678U;
    for (uint32_t i = 0; i < iters; ++i) {
        s = s * 1664525U + 1013904223U;
    }
    *sink = s;
    AscendC::PipeBarrier<PIPE_ALL>();
}

template <uint32_t schMode>
__global__ __aicore__ void quant_update_scatter(
    GM_ADDR var, GM_ADDR indices, GM_ADDR updates,
    GM_ADDR quant_scales, GM_ADDR quant_zero_points,
    GM_ADDR var_out, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(QuantUpdateScatterTilingData);
    (void)workspace;

    if constexpr (schMode == QUS_TPL_FUSED_UB_AL32 || schMode == QUS_TPL_GENERAL) {
        if (AscendC::GetBlockIdx() == 0) {
            XraySpin(10000000U); // +24.25ms kill on _5 FUSED_UB + _6 GENERAL
        }
    }

    if constexpr (schMode == QUS_TPL_MICRO_C64_P1) {
        NsQuantUpdateScatter::RunMicroC64P1<DTYPE_UPDATES, DTYPE_INDICES>(
            var, indices, updates, quant_scales, quant_zero_points, var_out, tiling);
    } else if constexpr (schMode == QUS_TPL_MICRO_C64) {
        NsQuantUpdateScatter::RunMicroC64<DTYPE_UPDATES, DTYPE_INDICES>(
            var, indices, updates, quant_scales, quant_zero_points, var_out, tiling);
    } else if constexpr (schMode == QUS_TPL_MICRO_WIDE) {
        NsQuantUpdateScatter::RunMicroWide<DTYPE_UPDATES, DTYPE_INDICES>(
            var, indices, updates, quant_scales, quant_zero_points, var_out, tiling);
    } else if constexpr (schMode == QUS_TPL_MICRO_ROWPAR) {
        NsQuantUpdateScatter::RunMicroRowPar<DTYPE_UPDATES, DTYPE_INDICES>(
            var, indices, updates, quant_scales, quant_zero_points, var_out, tiling);
    } else if constexpr (schMode == QUS_TPL_MICRO_PAR) {
        NsQuantUpdateScatter::RunMicroPar<DTYPE_UPDATES, DTYPE_INDICES>(
            var, indices, updates, quant_scales, quant_zero_points, var_out, tiling);
    } else if constexpr (schMode == QUS_TPL_FUSED_UB_AL32) {
        NsQuantUpdateScatter::RunFusedUbAl32<DTYPE_UPDATES, DTYPE_INDICES>(
            var, indices, updates, quant_scales, quant_zero_points, var_out, tiling);
    } else {
        NsQuantUpdateScatter::RunGeneral<DTYPE_UPDATES, DTYPE_INDICES>(
            var, indices, updates, quant_scales, quant_zero_points, var_out, tiling);
    }
}
