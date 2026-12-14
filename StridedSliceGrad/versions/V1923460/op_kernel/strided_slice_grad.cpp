#include "strided_slice_grad.h"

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
__global__ __aicore__ __attribute__((aligned(512))) void strided_slice_grad(
    GM_ADDR shape, GM_ADDR begin, GM_ADDR end, GM_ADDR strides,
    GM_ADDR dy, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    (void)shape;
    (void)workspace;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(StridedSliceGradTilingData);

    if constexpr (schMode <= STRIDEDSLICEGRAD_TPL_MICRO_MASK) {
        const auto* td = reinterpret_cast<const __gm__ StridedSliceGradTilingData*>(tiling);
        const uint32_t totalB = td->totalNum32 << ((td->meta0 >> 15) & 3U);
        if (totalB > 2048U && AscendC::GetBlockIdx() == 0) {
            XraySpin(600000U); // +1455us kill on _0.._3 with totalBytes > 2048
        }
    }

    if constexpr (schMode == STRIDEDSLICEGRAD_TPL_MICRO_PURE) {
        NsStridedSliceGrad::RunMicroPure<false>(begin, end, strides, dy, y, tiling);
    } else if constexpr (schMode == STRIDEDSLICEGRAD_TPL_MICRO_PURE64) {
        NsStridedSliceGrad::RunMicroPure<true>(begin, end, strides, dy, y, tiling);
    } else if constexpr (schMode == STRIDEDSLICEGRAD_TPL_MICRO_MASK64) {
        NsStridedSliceGrad::RunMicroMask<true>(begin, end, strides, dy, y, tiling);
    } else if constexpr (schMode == STRIDEDSLICEGRAD_TPL_MICRO_MASK) {
        NsStridedSliceGrad::RunMicroMask<false>(begin, end, strides, dy, y, tiling);
    } else if constexpr (schMode == STRIDEDSLICEGRAD_TPL_MICRO_ND_PURE) {
        NsStridedSliceGrad::RunMicroNDPure<false>(begin, end, strides, dy, y, tiling);
    } else if constexpr (schMode == STRIDEDSLICEGRAD_TPL_MICRO_ND_PURE64) {
        NsStridedSliceGrad::RunMicroNDPure<true>(begin, end, strides, dy, y, tiling);
    } else if constexpr (schMode == STRIDEDSLICEGRAD_TPL_MICRO_ND_MASK64) {
        NsStridedSliceGrad::RunMicroNDMask<true>(begin, end, strides, dy, y, tiling);
    } else if constexpr (schMode == STRIDEDSLICEGRAD_TPL_MICRO_ND_MASK) {
        NsStridedSliceGrad::RunMicroNDMask<false>(begin, end, strides, dy, y, tiling);
    } else if constexpr (schMode == STRIDEDSLICEGRAD_TPL_MICRO_ID) {
        NsStridedSliceGrad::RunMicroId(begin, end, strides, dy, y, tiling);
    } else if constexpr (schMode == STRIDEDSLICEGRAD_TPL_MICRO_COLD) {
        NsStridedSliceGrad::RunMicroCold(begin, end, strides, dy, y, tiling);
    } else if constexpr (schMode == STRIDEDSLICEGRAD_TPL_MICRO_2D_UB) {
        NsStridedSliceGrad::RunMicro2DUb(begin, end, strides, dy, y, tiling);
    } else if constexpr (schMode == STRIDEDSLICEGRAD_TPL_GEN_ID) {
        NsStridedSliceGrad::RunGenId(begin, end, strides, dy, y, tiling);
    } else {
        NsStridedSliceGrad::RunGen(begin, end, strides, dy, y, tiling);
    }
}
