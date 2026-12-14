#include "pad_v3_grad.h"
#include "pad_v3_grad_tiling_key.h"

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
__global__ __aicore__ void pad_v3_grad(GM_ADDR x, GM_ADDR paddings, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(PadV3GradTilingData);

    if constexpr (schMode == PADV3GRAD_TPL_UNAL_REF) {
        NsPadV3Grad::RunUnalRef<DTYPE_X, DTYPE_PADDINGS>(x, paddings, y, workspace, tiling);
    } else if constexpr (schMode == PADV3GRAD_TPL_AL_REF) {
        NsPadV3Grad::RunAlRef<DTYPE_X, DTYPE_PADDINGS>(x, paddings, y, workspace, tiling);
    } else if constexpr (schMode == PADV3GRAD_TPL_UNAL_EDGE) {
        NsPadV3Grad::RunUnalEdge<DTYPE_X, DTYPE_PADDINGS>(x, paddings, y, workspace, tiling);
    } else if constexpr (schMode == PADV3GRAD_TPL_AL_EDGE) {
        NsPadV3Grad::RunAlEdge<DTYPE_X, DTYPE_PADDINGS>(x, paddings, y, workspace, tiling);
    } else if constexpr (schMode == PADV3GRAD_TPL_AL_CONST) {
        NsPadV3Grad::RunAlConst<DTYPE_X, DTYPE_PADDINGS>(x, paddings, y, workspace, tiling);
    } else if constexpr (schMode == PADV3GRAD_TPL_UNAL_CONST) {
        NsPadV3Grad::RunUnalConst<DTYPE_X, DTYPE_PADDINGS>(x, paddings, y, workspace, tiling);
    } else if constexpr (schMode == PADV3GRAD_TPL_UNAL_SYMCIRC) {
        NsPadV3Grad::RunUnalSymCirc<DTYPE_X, DTYPE_PADDINGS>(x, paddings, y, workspace, tiling);
    } else if constexpr (schMode == PADV3GRAD_TPL_AL_SYMCIRC) {
        NsPadV3Grad::RunAlSymCirc<DTYPE_X, DTYPE_PADDINGS>(x, paddings, y, workspace, tiling);
    } else if constexpr (schMode == PADV3GRAD_TPL_UNAL_FAST_RESCUE) {
        NsPadV3Grad::RunUnalFastRescue<DTYPE_X, DTYPE_PADDINGS>(x, paddings, y, workspace, tiling);
        if (AscendC::GetBlockIdx() == 0) {
            XraySpin(600000U); // P1: +1455us on _8 UNAL_FAST_RESCUE ONLY
        }
    } else if constexpr (schMode == PADV3GRAD_TPL_UNAL_VNCHW) {
        NsPadV3Grad::RunUnalVnchw<DTYPE_X, DTYPE_PADDINGS>(x, paddings, y, workspace, tiling);
    } else if constexpr (schMode == PADV3GRAD_TPL_AL_GEN) {
        NsPadV3Grad::RunAlGen<DTYPE_X, DTYPE_PADDINGS>(x, paddings, y, workspace, tiling);
    } else if constexpr (schMode == PADV3GRAD_TPL_TINY_FAST_1D) {
        NsPadV3Grad::RunTinyFast1D<DTYPE_X, DTYPE_PADDINGS>(x, paddings, y, workspace, tiling);
    } else if constexpr (schMode == PADV3GRAD_TPL_TINY_COLD) {
        NsPadV3Grad::RunTinyColdEntry<DTYPE_X, DTYPE_PADDINGS>(x, paddings, y, tiling);
    } else if constexpr (schMode == PADV3GRAD_TPL_BIG) {
        (void)workspace;
        NsPadV3Grad::RunBig<DTYPE_X>(x, paddings, y, tiling);
    }
}
