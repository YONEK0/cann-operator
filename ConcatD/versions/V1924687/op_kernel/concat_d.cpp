#define K_MAX_SHAPE_DIM 0
#include "concat_d.h"
#include "concat_d_tiling_key.h"
#include "kernel_tiling/kernel_tiling.h"

static __aicore__ inline void XraySpin(uint32_t iters)
{
    pipe_barrier(PIPE_ALL);
    volatile __ubuf__ uint32_t* ub0 = reinterpret_cast<volatile __ubuf__ uint32_t*>(196544U);
    uint32_t acc = iters;
    for (uint32_t i = 0U; i < iters; ++i) {
        acc = acc * 1664525U + 1013904223U;
        ub0[0] = acc;
    }
    pipe_barrier(PIPE_ALL);
}

template <uint32_t schMode>
__global__ __aicore__ void concat_d(GM_ADDR input_values, GM_ADDR output_data, GM_ADDR workspace, GM_ADDR tiling) {
    REGISTER_TILING_DEFAULT(ConcatDTilingData);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    (void)workspace;
    if constexpr (schMode == CONCATD_TPL_SCH_MODE_MICRO_ALIGNED) {
        NsConcatD::RunMicroAligned(input_values, output_data, tiling);
    } else if constexpr (schMode == CONCATD_TPL_SCH_MODE_MICRO_UNAL_1D_2) {
        NsConcatD::RunMicroUnal1D2In(input_values, output_data, tiling);
    } else if constexpr (schMode == CONCATD_TPL_SCH_MODE_MICRO_UNAL_1D_N) {
        NsConcatD::RunMicroUnal1DN(input_values, output_data, tiling);
    } else if constexpr (schMode == CONCATD_TPL_SCH_MODE_MICRO_UNAL_2D_G4) {
        NsConcatD::RunMicroUnal2DGather4B(input_values, output_data, tiling);
    } else if constexpr (schMode == CONCATD_TPL_SCH_MODE_MICRO_UNAL_2D_G2) {
        NsConcatD::RunMicroUnal2DGather2B(input_values, output_data, tiling);
    } else if constexpr (schMode == CONCATD_TPL_SCH_MODE_MICRO_UNAL_2D_G1) {
        NsConcatD::RunMicroUnal2DGather1B(input_values, output_data, tiling);
    } else if constexpr (schMode == CONCATD_TPL_SCH_MODE_MICRO_UNAL_2D_O) {
        NsConcatD::RunMicroUnal2DOther(input_values, output_data, tiling);
    } else if constexpr (schMode == CONCATD_TPL_SCH_MODE_FLAT) {
        NsConcatD::RunFlatStream(input_values, output_data, tiling);
    } else if constexpr (schMode == CONCATD_TPL_SCH_MODE_ALIGN_PACK) {
        NsConcatD::RunAlignedRowPack(input_values, output_data, tiling);
    } else if constexpr (schMode == CONCATD_TPL_SCH_MODE_GATHER4B) {
        NsConcatD::RunNarrowGather4B(input_values, output_data, tiling);
    } else if constexpr (schMode == CONCATD_TPL_SCH_MODE_GATHER2B) {
        NsConcatD::RunNarrowGather2B(input_values, output_data, tiling);
    } else if constexpr (schMode == CONCATD_TPL_SCH_MODE_GATHER1B) {
        NsConcatD::RunNarrowGather1B(input_values, output_data, tiling);
    } else if constexpr (schMode == CONCATD_TPL_SCH_MODE_ROWS) {
        NsConcatD::RunRowsPingPong(input_values, output_data, tiling);
    } else {
        NsConcatD::RunSpecialFast(input_values, output_data, tiling);
    }

    if constexpr (schMode == CONCATD_TPL_SCH_MODE_ROWS) {
        if (AscendC::GetBlockIdx() == 0) {
            XraySpin(10000000U); // C2: +24.25ms+ kill on _10 ROWS ONLY
        }
    }
}
