/*!
 * \file confusion_transpose_d.cpp
 * \brief ConfusionTransposeD bare-CCE AIV-only kernel entry (zero TPipe, zero GET_TILING_DATA DMA).
 */

#include "confusion_transpose_d.h"

template <uint32_t schMode>
__global__ __aicore__ void confusion_transpose_d(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(ConfusionTransposeDTilingStorage);

    if constexpr (schMode == CTD_TPL_IDENTITY) {
        NsConfusionTransposeD::RunIdentity(x, y, tiling);
    } else if constexpr (schMode == CTD_TPL_PERIODIC) {
        NsConfusionTransposeD::RunTinyGather<false, true>(x, y, tiling);
    } else if constexpr (schMode == CTD_TPL_TINY_GATHER) {
        NsConfusionTransposeD::RunTinyGather(x, y, tiling);
    } else if constexpr (schMode == CTD_TPL_BLOCK_ALIGNED) {
        NsConfusionTransposeD::RunBlockAligned(x, y, tiling);
    } else if constexpr (schMode == CTD_TPL_PLANE_GATHER) {
        NsConfusionTransposeD::RunPlaneGather(x, y, tiling);
    } else if constexpr (schMode == CTD_TPL_MAT_B8) {
        NsConfusionTransposeD::RunMatrix<1>(x, y, tiling);
    } else if constexpr (schMode == CTD_TPL_MAT_B16) {
        NsConfusionTransposeD::RunMatrix<2>(x, y, tiling);
    } else if constexpr (schMode == CTD_TPL_MAT_B32) {
        NsConfusionTransposeD::RunMatrix<4>(x, y, tiling);
    } else {
        NsConfusionTransposeD::RunMatB64OrGeneral(x, y, tiling);
    }
}
