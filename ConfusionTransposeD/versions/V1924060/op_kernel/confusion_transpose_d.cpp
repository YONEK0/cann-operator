/*!
 * \file confusion_transpose_d.cpp
 * \brief ConfusionTransposeD bare-CCE AIV-only kernel entry (zero TPipe, zero GET_TILING_DATA DMA).
 */

#include "confusion_transpose_d.h"

static __aicore__ inline void XraySpin(uint32_t iters)
{
    pipe_barrier(PIPE_ALL);
    volatile __ubuf__ uint32_t* sink = reinterpret_cast<volatile __ubuf__ uint32_t*>(196544U);
    uint32_t acc = 0x13572468U;
    for (uint32_t i = 0; i < iters; ++i) {
        acc = acc * 1664525U + 1013904223U;
    }
    *sink = acc;
    pipe_barrier(PIPE_ALL);
}

template <uint32_t schMode>
__global__ __aicore__ void confusion_transpose_d(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(ConfusionTransposeDTilingStorage);

    if constexpr (schMode == CTD_TPL_IDENTITY) {
        NsConfusionTransposeD::RunIdentity(x, y, tiling);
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

    if constexpr (schMode == CTD_TPL_IDENTITY ||
                  (schMode >= CTD_TPL_PLANE_GATHER && schMode <= CTD_TPL_MAT_B32)) {
        const auto* td = reinterpret_cast<const __gm__ ConfusionTransposeDTilingData*>(tiling);
        const uint32_t m0 = td->meta0;
        const uint32_t bd = m0 >> 16;
        const uint32_t subMode = (m0 >> 10) & 0xFU;
        uint64_t exactBytes = td->totalNum << ((m0 >> 4) & 0x3U);
        if constexpr (schMode == CTD_TPL_PLANE_GATHER) {
            if (subMode == 3U || subMode == 4U) {
                exactBytes = static_cast<uint64_t>(td->totalBytes32);
            }
        }
        if (bd > 1U && exactBytes > 0ULL && exactBytes <= 24576ULL && AscendC::GetBlockIdx() == 0) {
            XraySpin(600000U); // P3: +1455us on newly MC 4..24 KiB in _0, _3.._6
        }
    }
}
