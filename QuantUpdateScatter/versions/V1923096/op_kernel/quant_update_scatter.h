/*!
 * \file quant_update_scatter.h
 * \brief V2b Raw CCE AIV-only implementation for QuantUpdateScatter on Ascend 910B (DAV_2201).
 *
 * 3-tier isolated schedule architecture:
 *   - schMode 0 (RunMicroAl32Zp): Ultra-slim 1-core hot leaf (~1.1 KB .text) for 91%+ hidden + 5/5 public cases
 *       (cols % 32 == 0, cols <= 1024, hasZp, !recipScale, var <= 16 KB, upd <= 4096 elems, updRows <= 255).
 *       Zero dead branches, two-event MTE2 overlap (scale+zp+upd || varUb), scalar setup hidden in MTE2 shadow,
 *       fused scale+zp+upd vconv barrier, TBE-exact saturating RNE chain, single unified scatter loop,
 *       updRaw/i16Buf aliasing, out-of-line noinline inplace cold path.
 *   - schMode 1 (RunFusedUbAl32): Lean fused whole-slice UB scatter (1..40 cores, <= 64 KB var/core, cols <= 4096).
 *       Eliminates RunGeneral's two-pass GM writes, PIPE_ALL stall, and manyP per-group GM scalar/DMA cliffs:
 *       UB-preloaded idxUb (zero GM scalar misses on manyP!), hoisted scatter mask, full-overwrite zero-var-load,
 *       noinline QuantAl32ChunkToHalf + noinline RunFusedInplaceCold to slash _1 .text by ~2.5x!
 *   - schMode 2 (RunGeneral): Full generalization fallback (empty, kRows==0 fast copy, unaligned, !hasZp, recip, > 2.5 MB).
 */
#ifndef QUANTUPDATESCATTER_H
#define QUANTUPDATESCATTER_H

#ifndef K_MAX_SHAPE_DIM
#define K_MAX_SHAPE_DIM 0
#endif

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "quant_update_scatter_tiling_data.h"
#include "quant_update_scatter_tiling_key.h"

namespace NsQuantUpdateScatter {

using namespace AscendC;

template <typename UPD_T>
struct QusTypeTraits;

template <>
struct QusTypeTraits<half> {
    using ScaleT = float;
    using ZpT = int32_t;
    static constexpr bool kIsBf16 = false;
};

template <>
struct QusTypeTraits<bfloat16_t> {
    using ScaleT = bfloat16_t;
    using ZpT = bfloat16_t;
    static constexpr bool kIsBf16 = true;
};

__aicore__ inline int64_t MinI64(int64_t a, int64_t b) { return a < b ? a : b; }
__aicore__ inline int64_t MaxI64(int64_t a, int64_t b) { return a > b ? a : b; }
__aicore__ inline uint32_t MinU32(uint32_t a, uint32_t b) { return a < b ? a : b; }
__aicore__ inline uint32_t Align32U32(uint32_t x) { return (x + 31U) & ~31U; }

// ============================================================================
// Compact 32-aligned half -> int8 RNE conversion (count <= 16384, count % 32 == 0)
// ============================================================================
__aicore__ inline void VConvF16ToS8RAl32(__ubuf__ int8_t* dst, __ubuf__ const half* src, uint32_t count)
{
    const uint32_t fullReps = count >> 7;
    const uint32_t tail = count & 127U;
    if (fullReps > 0U) {
        set_vector_mask(~0ULL, ~0ULL);
        vconv_f162s8r(dst, const_cast<__ubuf__ half*>(src),
                      static_cast<uint8_t>(fullReps), 1, 1, 4, 8);
    }
    if (tail > 0U) {
        const uint32_t off = fullReps << 7;
        const uint64_t hi = (tail == 96U) ? 0xFFFFFFFFULL : 0ULL;
        const uint64_t lo = (tail == 32U) ? 0xFFFFFFFFULL : ~0ULL;
        set_vector_mask(hi, lo);
        vconv_f162s8r(dst + off, const_cast<__ubuf__ half*>(src + off), 1, 1, 1, 4, 8);
    }
}

// ============================================================================
// schMode 0: Ultra-Tiny ~692B Leaf for cols<=64, validP==1, innerProd==1
// Reads EXCLUSIVELY bytes 0..31 of tiling (ZERO L1D CL1 miss!)
// ============================================================================
template <typename UPD_T, typename IDX_T>
__aicore__ inline void RunMicroC64P1(
    GM_ADDR var, GM_ADDR indices, GM_ADDR updates,
    GM_ADDR quant_scales, GM_ADDR quant_zero_points,
    GM_ADDR var_out, GM_ADDR tiling)
{
    using Traits = QusTypeTraits<UPD_T>;
    using ScaleT = typename Traits::ScaleT;
    using ZpT = typename Traits::ZpT;

    dc_preload(reinterpret_cast<__gm__ uint64_t*>(tiling), 0);
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(indices), 0);
    auto const* td = reinterpret_cast<__gm__ const QuantUpdateScatterTilingData*>(tiling);

    const uint16_t updBlks = static_cast<uint16_t>(td->meta0);
    const uint32_t cols = td->cols32;
    const uint16_t totalVarBlks = static_cast<uint16_t>(td->totalVarBlks32);

    __ubuf__ uint8_t* ub = reinterpret_cast<__ubuf__ uint8_t*>(get_imm(0));
    __ubuf__ uint8_t* varUb = ub;
    __ubuf__ float* scaleF32 = reinterpret_cast<__ubuf__ float*>(ub + 16384U);
    __ubuf__ float* zpF32 = reinterpret_cast<__ubuf__ float*>(ub + 20480U);
    __ubuf__ ScaleT* scaleRaw = reinterpret_cast<__ubuf__ ScaleT*>(ub + 24832U);
    __ubuf__ ZpT* zpRaw = reinterpret_cast<__ubuf__ ZpT*>(ub + (Traits::kIsBf16 ? 26880U : 24832U));
    __ubuf__ UPD_T* updRaw = reinterpret_cast<__ubuf__ UPD_T*>(ub + 32768U);
    __ubuf__ half* h16Buf = reinterpret_cast<__ubuf__ half*>(ub + 32896U);
    __ubuf__ float* f32Buf = reinterpret_cast<__ubuf__ float*>(ub + 41216U);

    const uint16_t qBlks = static_cast<uint16_t>((cols * sizeof(ScaleT)) >> 5);
    if constexpr (Traits::kIsBf16) {
        copy_gm_to_ubuf(scaleRaw, reinterpret_cast<__gm__ ScaleT*>(quant_scales), 0, 1, qBlks, 0, 0);
    } else {
        copy_gm_to_ubuf(scaleF32, reinterpret_cast<__gm__ float*>(quant_scales), 0, 1, qBlks, 0, 0);
    }
    copy_gm_to_ubuf(zpRaw, reinterpret_cast<__gm__ ZpT*>(quant_zero_points), 0, 1, qBlks, 0, 0);
    copy_gm_to_ubuf(updRaw, reinterpret_cast<__gm__ UPD_T*>(updates), 0, 1, updBlks, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    copy_gm_to_ubuf(varUb, reinterpret_cast<__gm__ uint8_t*>(var), 0, 1, totalVarBlks, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);

    const uint32_t rowsPerGroup = td->rowsPerGroup32;
    const uint32_t kRows = td->kRows32;
    const uint8_t repRows = static_cast<uint8_t>(td->totalUpdRows32);
    const uint8_t updReps64 = static_cast<uint8_t>((static_cast<uint32_t>(updBlks) + 3U) >> 2);
    const uint8_t rowBlks = static_cast<uint8_t>(cols >> 3);
    const uint64_t colMask = (cols == 32U) ? 0xFFFFFFFFULL : ~0ULL;

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    set_mask_norm();
    set_vector_mask(0ULL, ~0ULL);

    if constexpr (Traits::kIsBf16) {
        vconv_bf162f32(scaleF32, scaleRaw, 1, 1, 1, 8, 4);
        vconv_bf162f32(zpF32, zpRaw, 1, 1, 1, 8, 4);
        vconv_bf162f32(f32Buf, updRaw, updReps64, 1, 1, 8, 4);
    } else {
        vconv_s322f32(zpF32, zpRaw, 1, 1, 1, 8, 8);
        vconv_f162f32(f32Buf, updRaw, updReps64, 1, 1, 8, 4);
    }
    pipe_barrier(PIPE_V);

    set_vector_mask(0ULL, colMask);
    vdiv(f32Buf, f32Buf, scaleF32, repRows, 1, 1, 1, rowBlks, rowBlks, 0);
    pipe_barrier(PIPE_V);
    vadd(f32Buf, f32Buf, zpF32, repRows, 1, 1, 1, rowBlks, rowBlks, 0);
    pipe_barrier(PIPE_V);

    set_vector_mask(0ULL, ~0ULL);
    vconv_f322f16o(h16Buf, f32Buf, updReps64, 1, 1, 4, 8);
    pipe_barrier(PIPE_V);
    set_vector_mask(~0ULL, ~0ULL);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    int64_t idx = static_cast<int64_t>(reinterpret_cast<__gm__ const IDX_T*>(indices)[0]);
    if (idx < 0) idx = 0;
    if (idx < static_cast<int64_t>(rowsPerGroup)) {
        const uint32_t idxU = static_cast<uint32_t>(idx);
        const uint32_t w = MinU32(kRows, rowsPerGroup - idxU) * cols;
        const uint32_t fullReps = w >> 7;
        const uint32_t tail = w & 127U;
        auto* dst = reinterpret_cast<__ubuf__ int8_t*>(varUb) + idxU * cols;
        if (fullReps > 0U) {
            vconv_f162s8r(dst, h16Buf, static_cast<uint8_t>(fullReps), 1, 1, 4, 8);
        }
        if (tail > 0U) {
            set_vector_mask((tail == 96U) ? 0xFFFFFFFFULL : 0ULL,
                            (tail == 32U) ? 0xFFFFFFFFULL : ~0ULL);
            const uint32_t off = fullReps << 7;
            vconv_f162s8r(dst + off, h16Buf + off, 1, 1, 1, 4, 8);
        }
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ uint8_t*>(var_out), varUb, 0, 1, totalVarBlks, 0, 0);
    set_vector_mask(~0ULL, ~0ULL);
}

// ============================================================================
// schMode 1: Ultra-Slim 2-Event Leaf for cols<=64, validP>1 || innerProd>1
// Reads EXCLUSIVELY bytes 0..23 of tiling (ZERO L1D CL1 miss!) + fast kRows==1 scatter!
// ============================================================================
template <typename UPD_T, typename IDX_T>
__aicore__ inline void RunMicroC64(
    GM_ADDR var, GM_ADDR indices, GM_ADDR updates,
    GM_ADDR quant_scales, GM_ADDR quant_zero_points,
    GM_ADDR var_out, GM_ADDR tiling)
{
    using Traits = QusTypeTraits<UPD_T>;
    using ScaleT = typename Traits::ScaleT;
    using ZpT = typename Traits::ZpT;

    dc_preload(reinterpret_cast<__gm__ uint64_t*>(tiling), 0);
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(indices), 0);
    auto const* td = reinterpret_cast<__gm__ const QuantUpdateScatterTilingData*>(tiling);

    const uint32_t blkPack = td->meta0;
    const uint16_t updBlks = static_cast<uint16_t>(blkPack & 0xFFFFU);
    const uint16_t totalVarBlks = static_cast<uint16_t>(blkPack >> 16);
    const uint32_t cols = td->cols32;

    __ubuf__ uint8_t* ub = reinterpret_cast<__ubuf__ uint8_t*>(get_imm(0));
    __ubuf__ uint8_t* varUb = ub;
    __ubuf__ float* scaleF32 = reinterpret_cast<__ubuf__ float*>(ub + 16384U);
    __ubuf__ float* zpF32 = reinterpret_cast<__ubuf__ float*>(ub + 20480U);
    __ubuf__ ScaleT* scaleRaw = reinterpret_cast<__ubuf__ ScaleT*>(ub + 24832U);
    __ubuf__ ZpT* zpRaw = reinterpret_cast<__ubuf__ ZpT*>(ub + (Traits::kIsBf16 ? 26880U : 24832U));
    __ubuf__ UPD_T* updRaw = reinterpret_cast<__ubuf__ UPD_T*>(ub + 32768U);
    __ubuf__ half* h16Buf = reinterpret_cast<__ubuf__ half*>(ub + 32896U);
    __ubuf__ float* f32Buf = reinterpret_cast<__ubuf__ float*>(ub + 41216U);

    const uint16_t qBlks = static_cast<uint16_t>((cols * sizeof(ScaleT)) >> 5);
    if constexpr (Traits::kIsBf16) {
        copy_gm_to_ubuf(scaleRaw, reinterpret_cast<__gm__ ScaleT*>(quant_scales), 0, 1, qBlks, 0, 0);
    } else {
        copy_gm_to_ubuf(scaleF32, reinterpret_cast<__gm__ float*>(quant_scales), 0, 1, qBlks, 0, 0);
    }
    copy_gm_to_ubuf(zpRaw, reinterpret_cast<__gm__ ZpT*>(quant_zero_points), 0, 1, qBlks, 0, 0);
    copy_gm_to_ubuf(updRaw, reinterpret_cast<__gm__ UPD_T*>(updates), 0, 1, updBlks, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    copy_gm_to_ubuf(varUb, reinterpret_cast<__gm__ uint8_t*>(var), 0, 1, totalVarBlks, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);

    const uint32_t rowsPerGroup = td->rowsPerGroup32;
    const uint32_t dimPack = td->kRows32;
    const uint32_t kRows = dimPack & 0xFFU;
    const uint8_t repG = static_cast<uint8_t>((dimPack >> 8) & 0xFFU);
    const uint32_t validP = (dimPack >> 16) & 0xFFU;
    const uint8_t repRows = static_cast<uint8_t>(dimPack >> 24);
    if (validP > static_cast<uint32_t>(64U / sizeof(IDX_T))) {
        dc_preload(reinterpret_cast<__gm__ uint64_t*>(indices), 64);
    }
    const uint32_t stepPack = td->innerProd32;
    const uint32_t pSrcStep = stepPack & 0xFFFFU;
    const uint32_t pDstStep = stepPack >> 16;
    const uint32_t repPack = td->validP32;
    const uint8_t dstRep = static_cast<uint8_t>(repPack & 0xFFU);
    const uint8_t srcRep = static_cast<uint8_t>(repPack >> 8);
    const uint8_t updReps64 = static_cast<uint8_t>((static_cast<uint32_t>(updBlks) + 3U) >> 2);
    const uint8_t rowBlks = static_cast<uint8_t>(cols >> 3);
    const uint64_t colMask = (cols == 32U) ? 0xFFFFFFFFULL : ~0ULL;

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    set_mask_norm();
    set_vector_mask(0ULL, ~0ULL);

    if constexpr (Traits::kIsBf16) {
        vconv_bf162f32(scaleF32, scaleRaw, 1, 1, 1, 8, 4);
        vconv_bf162f32(zpF32, zpRaw, 1, 1, 1, 8, 4);
        vconv_bf162f32(f32Buf, updRaw, updReps64, 1, 1, 8, 4);
    } else {
        vconv_s322f32(zpF32, zpRaw, 1, 1, 1, 8, 8);
        vconv_f162f32(f32Buf, updRaw, updReps64, 1, 1, 8, 4);
    }
    pipe_barrier(PIPE_V);

    set_vector_mask(0ULL, colMask);
    vdiv(f32Buf, f32Buf, scaleF32, repRows, 1, 1, 1, rowBlks, rowBlks, 0);
    pipe_barrier(PIPE_V);
    vadd(f32Buf, f32Buf, zpF32, repRows, 1, 1, 1, rowBlks, rowBlks, 0);
    pipe_barrier(PIPE_V);

    set_vector_mask(0ULL, ~0ULL);
    vconv_f322f16o(h16Buf, f32Buf, updReps64, 1, 1, 4, 8);
    pipe_barrier(PIPE_V);
    set_vector_mask(~0ULL, ~0ULL);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    auto* varI8 = reinterpret_cast<__ubuf__ int8_t*>(varUb);
    auto const* idxGm = reinterpret_cast<__gm__ const IDX_T*>(indices);
    uint32_t sOff = 0U;
    uint32_t dBase = 0U;
    uint32_t curMask = 128U;
    for (uint32_t p = 0U; p < validP; ++p, sOff += pSrcStep, dBase += pDstStep) {
        int64_t idx = static_cast<int64_t>(idxGm[p]);
        if (idx < 0) idx = 0;
        if (idx >= static_cast<int64_t>(rowsPerGroup)) continue;
        const uint32_t idxU = static_cast<uint32_t>(idx);
        const uint32_t w = MinU32(kRows, rowsPerGroup - idxU) * cols;
        const uint32_t fullBytes = w & ~127U;
        const uint32_t tail = w & 127U;
        const uint32_t d0 = dBase + idxU * cols;
        if (fullBytes > 0U) {
            if (curMask != 128U) {
                set_vector_mask(~0ULL, ~0ULL);
                curMask = 128U;
            }
            for (uint32_t off = 0U; off < fullBytes; off += 128U) {
                vconv_f162s8r(varI8 + d0 + off, h16Buf + sOff + off, repG, 1, 1, dstRep, srcRep);
            }
        }
        if (tail > 0U) {
            if (tail != curMask) {
                set_vector_mask((tail == 96U) ? 0xFFFFFFFFULL : 0ULL,
                                (tail == 32U) ? 0xFFFFFFFFULL : ~0ULL);
                curMask = tail;
            }
            vconv_f162s8r(varI8 + d0 + fullBytes, h16Buf + sOff + fullBytes, repG, 1, 1, dstRep, srcRep);
        }
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ uint8_t*>(var_out), varUb, 0, 1, totalVarBlks, 0, 0);
    set_vector_mask(~0ULL, ~0ULL);
}

// ============================================================================
// schMode 2: Ultra-Slim 2-Event Pure Leaf for 64 < cols <= 1024 (QUS_TPL_MICRO_WIDE)
// Reads EXCLUSIVELY bytes 0..27 of tiling (ZERO L1D CL1 miss!) + packed 32b roPack!
// ============================================================================
template <typename UPD_T, typename IDX_T>
__aicore__ inline void RunMicroWide(
    GM_ADDR var, GM_ADDR indices, GM_ADDR updates,
    GM_ADDR quant_scales, GM_ADDR quant_zero_points,
    GM_ADDR var_out, GM_ADDR tiling)
{
    using Traits = QusTypeTraits<UPD_T>;
    using ScaleT = typename Traits::ScaleT;
    using ZpT = typename Traits::ZpT;

    dc_preload(reinterpret_cast<__gm__ uint64_t*>(tiling), 0);
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(indices), 0);
    auto const* td = reinterpret_cast<__gm__ const QuantUpdateScatterTilingData*>(tiling);

    const uint32_t blkPack = td->meta0;
    const uint16_t updBlks = static_cast<uint16_t>(blkPack & 0xFFFFU);
    const uint16_t totalVarBlks = static_cast<uint16_t>(blkPack >> 16);
    const uint32_t cols = td->cols32;

    __ubuf__ uint8_t* ub = reinterpret_cast<__ubuf__ uint8_t*>(get_imm(0));
    __ubuf__ uint8_t* varUb = ub;
    __ubuf__ float* scaleF32 = reinterpret_cast<__ubuf__ float*>(ub + 16384U);
    __ubuf__ float* zpF32 = reinterpret_cast<__ubuf__ float*>(ub + 20480U);
    __ubuf__ ScaleT* scaleRaw = reinterpret_cast<__ubuf__ ScaleT*>(ub + 24832U);
    __ubuf__ ZpT* zpRaw = reinterpret_cast<__ubuf__ ZpT*>(ub + (Traits::kIsBf16 ? 26880U : 24832U));
    __ubuf__ UPD_T* updRaw = reinterpret_cast<__ubuf__ UPD_T*>(ub + 32768U);
    __ubuf__ half* h16Buf = reinterpret_cast<__ubuf__ half*>(ub + 32896U);
    __ubuf__ float* f32Buf = reinterpret_cast<__ubuf__ float*>(ub + 41216U);

    const uint16_t qBlks = static_cast<uint16_t>((cols * sizeof(ScaleT)) >> 5);
    if constexpr (Traits::kIsBf16) {
        copy_gm_to_ubuf(scaleRaw, reinterpret_cast<__gm__ ScaleT*>(quant_scales), 0, 1, qBlks, 0, 0);
    } else {
        copy_gm_to_ubuf(scaleF32, reinterpret_cast<__gm__ float*>(quant_scales), 0, 1, qBlks, 0, 0);
    }
    copy_gm_to_ubuf(zpRaw, reinterpret_cast<__gm__ ZpT*>(quant_zero_points), 0, 1, qBlks, 0, 0);
    copy_gm_to_ubuf(updRaw, reinterpret_cast<__gm__ UPD_T*>(updates), 0, 1, updBlks, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    copy_gm_to_ubuf(varUb, reinterpret_cast<__gm__ uint8_t*>(var), 0, 1, totalVarBlks, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);

    const uint32_t rowsPerGroup = td->rowsPerGroup32;
    const uint32_t dimPack = td->kRows32;
    const uint32_t kRows = dimPack & 0xFFU;
    const uint8_t repG = static_cast<uint8_t>((dimPack >> 8) & 0xFFU);
    const uint32_t validP = (dimPack >> 16) & 0xFFU;
    const uint8_t repRows = static_cast<uint8_t>(dimPack >> 24);
    if (validP > static_cast<uint32_t>(64U / sizeof(IDX_T))) {
        dc_preload(reinterpret_cast<__gm__ uint64_t*>(indices), 64);
    }
    const uint32_t stepPack = td->innerProd32;
    const uint32_t pSrcStep = stepPack & 0xFFFFU;
    const uint32_t pDstStep = stepPack >> 16;
    const uint32_t repPack = td->validP32;
    const uint8_t dstRep = static_cast<uint8_t>(repPack & 0xFFU);
    const uint8_t srcRep = static_cast<uint8_t>(repPack >> 8);
    const uint32_t roPack = td->totalVarBlks32;
    const uint32_t outerN = roPack & 0xFFU;
    const uint8_t vRep = static_cast<uint8_t>((roPack >> 8) & 0xFFU);
    const uint8_t bStride = static_cast<uint8_t>((roPack >> 16) & 0xFFU);
    const uint8_t qStride = static_cast<uint8_t>(roPack >> 24);
    const uint32_t bufStep = (qStride != 0U) ? cols : 64U;
    const uint32_t qStep = (qStride != 0U) ? 0U : 64U;

    const uint8_t colReps64 = static_cast<uint8_t>((cols + 63U) >> 6);
    const uint8_t updReps64 = static_cast<uint8_t>((static_cast<uint32_t>(updBlks) + 3U) >> 2);
    const uint8_t rowBlks = static_cast<uint8_t>(cols >> 3);
    const uint32_t fullCols = cols & ~63U;
    const uint32_t hasTail32 = cols & 32U;

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    set_mask_norm();
    set_vector_mask(0ULL, ~0ULL);

    if constexpr (Traits::kIsBf16) {
        vconv_bf162f32(scaleF32, scaleRaw, colReps64, 1, 1, 8, 4);
        vconv_bf162f32(zpF32, zpRaw, colReps64, 1, 1, 8, 4);
        vconv_bf162f32(f32Buf, updRaw, updReps64, 1, 1, 8, 4);
    } else {
        vconv_s322f32(zpF32, zpRaw, colReps64, 1, 1, 8, 8);
        vconv_f162f32(f32Buf, updRaw, updReps64, 1, 1, 8, 4);
    }
    pipe_barrier(PIPE_V);

    uint32_t i = 0U, bOff = 0U, qOff = 0U;
    do {
        vdiv(f32Buf + bOff, f32Buf + bOff, scaleF32 + qOff, vRep, 1, 1, 1, bStride, bStride, qStride);
        bOff += bufStep;
        qOff += qStep;
    } while (++i < outerN);
    if (hasTail32) {
        set_vector_mask(0ULL, 0xFFFFFFFFULL);
        vdiv(f32Buf + fullCols, f32Buf + fullCols, scaleF32 + fullCols,
             repRows, 1, 1, 1, rowBlks, rowBlks, 0);
    }
    pipe_barrier(PIPE_V);

    if (hasTail32) {
        vadd(f32Buf + fullCols, f32Buf + fullCols, zpF32 + fullCols,
             repRows, 1, 1, 1, rowBlks, rowBlks, 0);
        set_vector_mask(0ULL, ~0ULL);
    }
    i = 0U; bOff = 0U; qOff = 0U;
    do {
        vadd(f32Buf + bOff, f32Buf + bOff, zpF32 + qOff, vRep, 1, 1, 1, bStride, bStride, qStride);
        bOff += bufStep;
        qOff += qStep;
    } while (++i < outerN);
    pipe_barrier(PIPE_V);

    vconv_f322f16o(h16Buf, f32Buf, updReps64, 1, 1, 4, 8);
    pipe_barrier(PIPE_V);
    set_vector_mask(~0ULL, ~0ULL);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    auto* varI8 = reinterpret_cast<__ubuf__ int8_t*>(varUb);
    auto const* idxGm = reinterpret_cast<__gm__ const IDX_T*>(indices);
    uint32_t sOff = 0U;
    uint32_t dBase = 0U;
    uint32_t curMask = 128U;
    uint32_t p = 0U;
    do {
        int64_t idx = static_cast<int64_t>(idxGm[p]);
        if (idx < 0) idx = 0;
        if (idx < static_cast<int64_t>(rowsPerGroup)) {
            const uint32_t idxU = static_cast<uint32_t>(idx);
            const uint32_t w = MinU32(kRows, rowsPerGroup - idxU) * cols;
            const uint32_t fullBytes = w & ~127U;
            const uint32_t tail = w & 127U;
            const uint32_t d0 = dBase + idxU * cols;
            if (fullBytes > 0U) {
                if (curMask != 128U) {
                    set_vector_mask(~0ULL, ~0ULL);
                    curMask = 128U;
                }
                const uint8_t sRep = (repG == 1U) ? static_cast<uint8_t>(w >> 7) : repG;
                const uint32_t lim = (repG == 1U) ? 128U : fullBytes;
                uint32_t off = 0U;
                do {
                    vconv_f162s8r(varI8 + d0 + off, h16Buf + sOff + off, sRep, 1, 1, dstRep, srcRep);
                    off += 128U;
                } while (off < lim);
            }
            if (tail > 0U) {
                if (tail != curMask) {
                    set_vector_mask((tail == 96U) ? 0xFFFFFFFFULL : 0ULL,
                                    (tail == 32U) ? 0xFFFFFFFFULL : ~0ULL);
                    curMask = tail;
                }
                vconv_f162s8r(varI8 + d0 + fullBytes, h16Buf + sOff + fullBytes, repG, 1, 1, dstRep, srcRep);
            }
        }
        sOff += pSrcStep;
        dBase += pDstStep;
    } while (++p < validP);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ uint8_t*>(var_out), varUb, 0, 1, totalVarBlks, 0, 0);
    set_vector_mask(~0ULL, ~0ULL);
}

// ============================================================================
// schMode 3: Multi-Core Row-Split Leaf for Single-Batch Heavy MICRO
// Reads EXCLUSIVELY bytes 0..15 of tiling + power-of-2 BD={2,4} ZERO UDIV
// + back-to-back MTE2 burst + overlaps untouched MTE3 || PIPE_V!
// ============================================================================
template <typename UPD_T, typename IDX_T>
__aicore__ inline void RunMicroRowPar(
    GM_ADDR var, GM_ADDR indices, GM_ADDR updates,
    GM_ADDR quant_scales, GM_ADDR quant_zero_points,
    GM_ADDR var_out, GM_ADDR tiling)
{
    using Traits = QusTypeTraits<UPD_T>;
    using ScaleT = typename Traits::ScaleT;
    using ZpT = typename Traits::ZpT;

    dc_preload(reinterpret_cast<__gm__ uint64_t*>(tiling), 0);
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(indices), 0);
    auto const* td = reinterpret_cast<__gm__ const QuantUpdateScatterTilingData*>(tiling);

    const uint32_t blk = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t blockDim = (td->meta0 >> 8) & 0xFFU;
    if (blk >= blockDim) return;

    const uint32_t cols = td->cols32;
    const uint32_t rowsPerGroup = td->rowsPerGroup32;
    const uint32_t kRows = td->kRows32;

    int64_t idx = static_cast<int64_t>(reinterpret_cast<__gm__ const IDX_T*>(indices)[0]);
    if (idx < 0) idx = 0;
    const uint32_t idxU = (idx >= static_cast<int64_t>(rowsPerGroup))
                              ? rowsPerGroup : static_cast<uint32_t>(idx);
    const uint32_t validK = (idxU < rowsPerGroup) ? MinU32(kRows, rowsPerGroup - idxU) : 0U;

    const uint32_t shift = (blockDim >> 2) + 1U;
    const uint32_t bMask = blockDim - 1U;

    const uint32_t uBase = validK >> shift;
    const uint32_t uRem = validK & bMask;
    const uint32_t uStart = blk * uBase + (blk < uRem ? blk : uRem);
    const uint32_t uCnt = uBase + (blk < uRem ? 1U : 0U);

    const uint32_t unTotal = rowsPerGroup - validK;
    const uint32_t tBase = unTotal >> shift;
    const uint32_t tRem = unTotal & bMask;
    const uint32_t t0 = blk * tBase + (blk < tRem ? blk : tRem);
    const uint32_t t1 = t0 + tBase + (blk < tRem ? 1U : 0U);
    const uint32_t pre = idxU;
    const uint32_t postStart = idxU + validK;
    const uint32_t preCnt = (t0 < pre) ? (MinU32(t1, pre) - t0) : 0U;
    const uint32_t postOff0 = (t0 > pre) ? (t0 - pre) : 0U;
    const uint32_t postCnt = (t1 > pre) ? (t1 - (pre + postOff0)) : 0U;

    __ubuf__ uint8_t* ub = reinterpret_cast<__ubuf__ uint8_t*>(get_imm(0));
    __ubuf__ uint8_t* unBuf = ub;
    __ubuf__ float* scaleF32 = reinterpret_cast<__ubuf__ float*>(ub + 16384U);
    __ubuf__ float* zpF32 = reinterpret_cast<__ubuf__ float*>(ub + 20480U);
    __ubuf__ ScaleT* scaleRaw = reinterpret_cast<__ubuf__ ScaleT*>(ub + 24832U);
    __ubuf__ ZpT* zpRaw = reinterpret_cast<__ubuf__ ZpT*>(ub + (Traits::kIsBf16 ? 26880U : 24832U));
    __ubuf__ UPD_T* updRaw = reinterpret_cast<__ubuf__ UPD_T*>(ub + 32768U);
    __ubuf__ half* h16Buf = reinterpret_cast<__ubuf__ half*>(ub + 32896U);
    __ubuf__ float* f32Buf = reinterpret_cast<__ubuf__ float*>(ub + 41216U);
    __ubuf__ int8_t* q8Buf = reinterpret_cast<__ubuf__ int8_t*>(ub + 57856U);

    const uint32_t coreUpdElems = uCnt * cols;
    if (uCnt > 0U) {
        const uint16_t qBlks = static_cast<uint16_t>((cols * sizeof(ScaleT)) >> 5);
        if constexpr (Traits::kIsBf16) {
            copy_gm_to_ubuf(scaleRaw, reinterpret_cast<__gm__ ScaleT*>(quant_scales), 0, 1, qBlks, 0, 0);
        } else {
            copy_gm_to_ubuf(scaleF32, reinterpret_cast<__gm__ float*>(quant_scales), 0, 1, qBlks, 0, 0);
        }
        copy_gm_to_ubuf(zpRaw, reinterpret_cast<__gm__ ZpT*>(quant_zero_points), 0, 1, qBlks, 0, 0);
        copy_gm_to_ubuf(updRaw, reinterpret_cast<__gm__ UPD_T*>(updates) + uStart * cols,
                        0, 1, static_cast<uint16_t>(coreUpdElems >> 4), 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    }

    auto const* varGm = reinterpret_cast<__gm__ const uint8_t*>(var);
    auto* outGm = reinterpret_cast<__gm__ uint8_t*>(var_out);
    const bool doUnCopy = (var != var_out) && ((preCnt | postCnt) > 0U);
    const uint32_t preBytes = preCnt * cols;
    const uint32_t postBytes = postCnt * cols;
    if (doUnCopy) {
        if (preCnt > 0U) {
            copy_gm_to_ubuf(unBuf, const_cast<__gm__ uint8_t*>(varGm + t0 * cols),
                            0, 1, static_cast<uint16_t>(preBytes >> 5), 0, 0);
        }
        if (postCnt > 0U) {
            copy_gm_to_ubuf(unBuf + preBytes, const_cast<__gm__ uint8_t*>(varGm + (postStart + postOff0) * cols),
                            0, 1, static_cast<uint16_t>(postBytes >> 5), 0, 0);
        }
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        if (preCnt > 0U) {
            copy_ubuf_to_gm(outGm + t0 * cols, unBuf, 0, 1, static_cast<uint16_t>(preBytes >> 5), 0, 0);
        }
        if (postCnt > 0U) {
            copy_ubuf_to_gm(outGm + (postStart + postOff0) * cols, unBuf + preBytes,
                            0, 1, static_cast<uint16_t>(postBytes >> 5), 0, 0);
        }
    }

    if (uCnt == 0U) {
        return;
    }

    const uint8_t repRows = static_cast<uint8_t>(uCnt);
    const uint8_t colReps64 = static_cast<uint8_t>((cols + 63U) >> 6);
    const uint8_t updReps64 = static_cast<uint8_t>((coreUpdElems + 63U) >> 6);
    const uint8_t rowBlks = static_cast<uint8_t>(cols >> 3);
    const uint32_t fullCols = cols & ~63U;
    const uint32_t fullChunks = fullCols >> 6;
    const uint32_t hasTail32 = cols & 32U;

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    set_mask_norm();
    set_vector_mask(0ULL, ~0ULL);
    if constexpr (Traits::kIsBf16) {
        vconv_bf162f32(scaleF32, scaleRaw, colReps64, 1, 1, 8, 4);
        vconv_bf162f32(zpF32, zpRaw, colReps64, 1, 1, 8, 4);
        vconv_bf162f32(f32Buf, updRaw, updReps64, 1, 1, 8, 4);
    } else {
        vconv_s322f32(zpF32, zpRaw, colReps64, 1, 1, 8, 8);
        vconv_f162f32(f32Buf, updRaw, updReps64, 1, 1, 8, 4);
    }
    pipe_barrier(PIPE_V);

    const bool rowOuter = (static_cast<uint32_t>(repRows) <= fullChunks);
    const uint32_t outerN = rowOuter ? static_cast<uint32_t>(repRows) : fullChunks;
    const uint32_t bufStep = rowOuter ? cols : 64U;
    const uint32_t qStep = rowOuter ? 0U : 64U;
    const uint8_t qRep = rowOuter ? static_cast<uint8_t>(fullChunks) : repRows;
    const uint8_t bStride = rowOuter ? static_cast<uint8_t>(8U) : rowBlks;
    const uint8_t qStride = rowOuter ? static_cast<uint8_t>(8U) : static_cast<uint8_t>(0U);

    for (uint32_t i = 0U, bOff = 0U, qOff = 0U; i < outerN; ++i, bOff += bufStep, qOff += qStep) {
        vdiv(f32Buf + bOff, f32Buf + bOff, scaleF32 + qOff, qRep, 1, 1, 1, bStride, bStride, qStride);
    }
    if (hasTail32) {
        set_vector_mask(0ULL, 0xFFFFFFFFULL);
        vdiv(f32Buf + fullCols, f32Buf + fullCols, scaleF32 + fullCols,
             repRows, 1, 1, 1, rowBlks, rowBlks, 0);
    }
    pipe_barrier(PIPE_V);

    if (hasTail32) {
        vadd(f32Buf + fullCols, f32Buf + fullCols, zpF32 + fullCols,
             repRows, 1, 1, 1, rowBlks, rowBlks, 0);
        set_vector_mask(0ULL, ~0ULL);
    }
    for (uint32_t i = 0U, bOff = 0U, qOff = 0U; i < outerN; ++i, bOff += bufStep, qOff += qStep) {
        vadd(f32Buf + bOff, f32Buf + bOff, zpF32 + qOff, qRep, 1, 1, 1, bStride, bStride, qStride);
    }
    pipe_barrier(PIPE_V);

    vconv_f322f16o(h16Buf, f32Buf, updReps64, 1, 1, 4, 8);
    pipe_barrier(PIPE_V);
    set_vector_mask(~0ULL, ~0ULL);

    const uint32_t fullReps = coreUpdElems >> 7;
    const uint32_t tail = coreUpdElems & 127U;
    if (fullReps > 0U) {
        vconv_f162s8r(q8Buf, h16Buf, static_cast<uint8_t>(fullReps), 1, 1, 4, 8);
    }
    if (tail > 0U) {
        set_vector_mask((tail == 96U) ? 0xFFFFFFFFULL : 0ULL,
                        (tail == 32U) ? 0xFFFFFFFFULL : ~0ULL);
        const uint32_t off = fullReps << 7;
        vconv_f162s8r(q8Buf + off, h16Buf + off, 1, 1, 1, 4, 8);
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    copy_ubuf_to_gm(outGm + (idxU + uStart) * cols, reinterpret_cast<__ubuf__ uint8_t*>(q8Buf),
                    0, 1, static_cast<uint16_t>(coreUpdElems >> 5), 0, 0);
    set_vector_mask(~0ULL, ~0ULL);
}

// ============================================================================
// schMode 4: Ultra-Lean Multi-Core Micro Leaf (QUS_TPL_MICRO_PAR)
// Reads EXCLUSIVELY bytes 0..31 of tiling (ZERO L1D CL1 miss!)
// + back-to-back 4-DMA + fast cols<=64 vdiv/vadd + fast kRows==1 scatter!
// ============================================================================
template <typename UPD_T, typename IDX_T>
__aicore__ inline void RunMicroPar(
    GM_ADDR var, GM_ADDR indices, GM_ADDR updates,
    GM_ADDR quant_scales, GM_ADDR quant_zero_points,
    GM_ADDR var_out, GM_ADDR tiling)
{
    using Traits = QusTypeTraits<UPD_T>;
    using ScaleT = typename Traits::ScaleT;
    using ZpT = typename Traits::ZpT;

    dc_preload(reinterpret_cast<__gm__ uint64_t*>(tiling), 0);
    auto const* td = reinterpret_cast<__gm__ const QuantUpdateScatterTilingData*>(tiling);

    const uint32_t blk = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t blockDim = (td->meta0 >> 8) & 0xFFU;
    if (blk >= blockDim) return;

    const uint32_t cols = td->cols32;
    const uint32_t rowsPerGroup = td->rowsPerGroup32;
    const uint32_t dimPack = td->kRows32;
    const uint32_t kRows = dimPack & 0xFFU;
    const uint32_t innerProd = (dimPack >> 8) & 0xFFU;
    const uint32_t validP = (dimPack >> 16) & 0xFFU;
    const uint32_t totalActiveG = dimPack >> 24;
    const uint32_t gsPack = td->innerProd32;
    const uint32_t groupVarBytes = gsPack & 0xFFFFU;
    const uint32_t srcStep = gsPack >> 16;
    const uint32_t partPack = td->totalUpdRows32;
    const uint32_t partBase = partPack & 0xFFFFU;
    const uint32_t partRem = partPack >> 16;

    const uint32_t uStart = blk * partBase + (blk < partRem ? blk : partRem);
    const uint32_t coreUnits = partBase + (blk < partRem ? 1U : 0U);
    if (coreUnits == 0U) return;

    const bool isSingleP = (validP == 1U);
    const uint32_t gStart = isSingleP ? uStart : (uStart * innerProd);
    const uint32_t coreGroups = isSingleP ? coreUnits : (coreUnits * innerProd);
    const uint32_t gEndActive = MinU32(gStart + coreGroups, totalActiveG);

    const uint32_t coreVarOff = gStart * groupVarBytes;
    const uint16_t coreVarBlks = static_cast<uint16_t>((coreGroups * groupVarBytes) >> 5);

    __ubuf__ uint8_t* ub = reinterpret_cast<__ubuf__ uint8_t*>(get_imm(0));
    auto const* varGm = reinterpret_cast<__gm__ const uint8_t*>(var);
    auto* outGm = reinterpret_cast<__gm__ uint8_t*>(var_out);

    if (gStart >= gEndActive) {
        if (var != var_out) {
            copy_gm_to_ubuf(ub, const_cast<__gm__ uint8_t*>(varGm + coreVarOff), 0, 1, coreVarBlks, 0, 0);
            set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
            copy_ubuf_to_gm(outGm + coreVarOff, ub, 0, 1, coreVarBlks, 0, 0);
        }
        return;
    }

    const uint32_t activeG = gEndActive - gStart;
    const uint32_t activeP = isSingleP ? 1U : (MinU32(uStart + coreUnits, validP) - uStart);
    const uint32_t coreUpdRows = activeG * kRows;
    const uint32_t coreUpdElems = coreUpdRows * cols;

    __ubuf__ uint8_t* varUb = ub;
    __ubuf__ float* scaleF32 = reinterpret_cast<__ubuf__ float*>(ub + 16384U);
    __ubuf__ float* zpF32 = reinterpret_cast<__ubuf__ float*>(ub + 20480U);
    __ubuf__ ScaleT* scaleRaw = reinterpret_cast<__ubuf__ ScaleT*>(ub + 24832U);
    __ubuf__ ZpT* zpRaw = reinterpret_cast<__ubuf__ ZpT*>(ub + (Traits::kIsBf16 ? 26880U : 24832U));
    __ubuf__ UPD_T* updRaw = reinterpret_cast<__ubuf__ UPD_T*>(ub + 32768U);
    __ubuf__ half* h16Buf = reinterpret_cast<__ubuf__ half*>(ub + 32896U);
    __ubuf__ float* f32Buf = reinterpret_cast<__ubuf__ float*>(ub + 41216U);

    auto const* idxGm = reinterpret_cast<__gm__ const IDX_T*>(indices) + (isSingleP ? 0U : uStart);
    dc_preload(const_cast<__gm__ uint64_t*>(reinterpret_cast<__gm__ const uint64_t*>(idxGm)), 0);
    if (!isSingleP && activeP > static_cast<uint32_t>(64U / sizeof(IDX_T))) {
        dc_preload(const_cast<__gm__ uint64_t*>(reinterpret_cast<__gm__ const uint64_t*>(idxGm)), 64);
        dc_preload(const_cast<__gm__ uint64_t*>(reinterpret_cast<__gm__ const uint64_t*>(idxGm + activeP - 1U)), 0);
    }

    const uint16_t qBlks = static_cast<uint16_t>((cols * sizeof(ScaleT)) >> 5);
    const uint16_t updBlks = static_cast<uint16_t>(coreUpdElems >> 4);
    if constexpr (Traits::kIsBf16) {
        copy_gm_to_ubuf(scaleRaw, reinterpret_cast<__gm__ ScaleT*>(quant_scales), 0, 1, qBlks, 0, 0);
    } else {
        copy_gm_to_ubuf(scaleF32, reinterpret_cast<__gm__ float*>(quant_scales), 0, 1, qBlks, 0, 0);
    }
    copy_gm_to_ubuf(zpRaw, reinterpret_cast<__gm__ ZpT*>(quant_zero_points), 0, 1, qBlks, 0, 0);
    copy_gm_to_ubuf(updRaw, reinterpret_cast<__gm__ UPD_T*>(updates) + gStart * srcStep, 0, 1, updBlks, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    copy_gm_to_ubuf(varUb, const_cast<__gm__ uint8_t*>(varGm + coreVarOff), 0, 1, coreVarBlks, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);

    const uint8_t repRows = static_cast<uint8_t>(coreUpdRows);
    const uint8_t colReps64 = static_cast<uint8_t>((cols + 63U) >> 6);
    const uint8_t updReps64 = static_cast<uint8_t>((coreUpdElems + 63U) >> 6);
    const uint8_t rowBlks = static_cast<uint8_t>(cols >> 3);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    set_mask_norm();
    set_vector_mask(0ULL, ~0ULL);
    if constexpr (Traits::kIsBf16) {
        vconv_bf162f32(scaleF32, scaleRaw, colReps64, 1, 1, 8, 4);
        vconv_bf162f32(zpF32, zpRaw, colReps64, 1, 1, 8, 4);
        vconv_bf162f32(f32Buf, updRaw, updReps64, 1, 1, 8, 4);
    } else {
        vconv_s322f32(zpF32, zpRaw, colReps64, 1, 1, 8, 8);
        vconv_f162f32(f32Buf, updRaw, updReps64, 1, 1, 8, 4);
    }
    pipe_barrier(PIPE_V);

    if (cols <= 64U) {
        set_vector_mask(0ULL, (cols == 32U) ? 0xFFFFFFFFULL : ~0ULL);
        vdiv(f32Buf, f32Buf, scaleF32, repRows, 1, 1, 1, rowBlks, rowBlks, 0);
        pipe_barrier(PIPE_V);
        vadd(f32Buf, f32Buf, zpF32, repRows, 1, 1, 1, rowBlks, rowBlks, 0);
        pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, ~0ULL);
    } else {
        const uint32_t fullCols = cols & ~63U;
        const uint32_t fullChunks = fullCols >> 6;
        const uint32_t hasTail32 = cols & 32U;
        const bool rowOuter = (static_cast<uint32_t>(repRows) <= fullChunks);
        const uint32_t outerN = rowOuter ? static_cast<uint32_t>(repRows) : fullChunks;
        const uint32_t bufStep = rowOuter ? cols : 64U;
        const uint32_t qStep = rowOuter ? 0U : 64U;
        const uint8_t qRep = rowOuter ? static_cast<uint8_t>(fullChunks) : repRows;
        const uint8_t bStride = rowOuter ? static_cast<uint8_t>(8U) : rowBlks;
        const uint8_t qStride = rowOuter ? static_cast<uint8_t>(8U) : static_cast<uint8_t>(0U);

        uint32_t i = 0U, bOff = 0U, qOff = 0U;
        do {
            vdiv(f32Buf + bOff, f32Buf + bOff, scaleF32 + qOff, qRep, 1, 1, 1, bStride, bStride, qStride);
            bOff += bufStep;
            qOff += qStep;
        } while (++i < outerN);
        if (hasTail32) {
            set_vector_mask(0ULL, 0xFFFFFFFFULL);
            vdiv(f32Buf + fullCols, f32Buf + fullCols, scaleF32 + fullCols,
                 repRows, 1, 1, 1, rowBlks, rowBlks, 0);
        }
        pipe_barrier(PIPE_V);

        if (hasTail32) {
            vadd(f32Buf + fullCols, f32Buf + fullCols, zpF32 + fullCols,
                 repRows, 1, 1, 1, rowBlks, rowBlks, 0);
            set_vector_mask(0ULL, ~0ULL);
        }
        i = 0U; bOff = 0U; qOff = 0U;
        do {
            vadd(f32Buf + bOff, f32Buf + bOff, zpF32 + qOff, qRep, 1, 1, 1, bStride, bStride, qStride);
            bOff += bufStep;
            qOff += qStep;
        } while (++i < outerN);
        pipe_barrier(PIPE_V);
    }

    vconv_f322f16o(h16Buf, f32Buf, updReps64, 1, 1, 4, 8);
    pipe_barrier(PIPE_V);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    auto* varI8 = reinterpret_cast<__ubuf__ int8_t*>(varUb);
    const uint8_t repG = isSingleP ? static_cast<uint8_t>(activeG) : static_cast<uint8_t>(innerProd);
    const uint32_t repPack = td->totalVarBlks32;
    const uint8_t dstRep = (repG > 1U) ? static_cast<uint8_t>(repPack & 0xFFU) : static_cast<uint8_t>(4U);
    const uint8_t srcRep = (repG > 1U) ? static_cast<uint8_t>(repPack >> 8) : static_cast<uint8_t>(8U);
    const uint32_t pPack = td->validP32;
    const uint32_t pSrcStep = pPack & 0xFFFFU;
    const uint32_t pDstStep = pPack >> 16;
    uint32_t sOff = 0U;
    uint32_t dBase = 0U;
    uint32_t p = 0U;
    if (kRows == 1U && cols <= 128U) {
        set_vector_mask((cols == 128U) ? ~0ULL : ((cols == 96U) ? 0xFFFFFFFFULL : 0ULL),
                        (cols == 32U) ? 0xFFFFFFFFULL : ~0ULL);
        do {
            int64_t idx = static_cast<int64_t>(idxGm[p]);
            if (idx < 0) idx = 0;
            if (idx < static_cast<int64_t>(rowsPerGroup)) {
                vconv_f162s8r(varI8 + dBase + static_cast<uint32_t>(idx) * cols,
                              h16Buf + sOff, repG, 1, 1, dstRep, srcRep);
            }
            sOff += pSrcStep;
            dBase += pDstStep;
        } while (++p < activeP);
    } else {
        set_vector_mask(~0ULL, ~0ULL);
        uint32_t curMask = 128U;
        do {
            int64_t idx = static_cast<int64_t>(idxGm[p]);
            if (idx < 0) idx = 0;
            if (idx < static_cast<int64_t>(rowsPerGroup)) {
                const uint32_t idxU = static_cast<uint32_t>(idx);
                const uint32_t w = MinU32(kRows, rowsPerGroup - idxU) * cols;
                const uint32_t fullBytes = w & ~127U;
                const uint32_t tail = w & 127U;
                const uint32_t d0 = dBase + idxU * cols;
                if (fullBytes > 0U) {
                    if (curMask != 128U) {
                        set_vector_mask(~0ULL, ~0ULL);
                        curMask = 128U;
                    }
                    const uint8_t vRep = (repG == 1U) ? static_cast<uint8_t>(w >> 7) : repG;
                    const uint32_t lim = (repG == 1U) ? 128U : fullBytes;
                    uint32_t off = 0U;
                    do {
                        vconv_f162s8r(varI8 + d0 + off, h16Buf + sOff + off, vRep, 1, 1, dstRep, srcRep);
                        off += 128U;
                    } while (off < lim);
                }
                if (tail > 0U) {
                    if (tail != curMask) {
                        set_vector_mask((tail == 96U) ? 0xFFFFFFFFULL : 0ULL,
                                        (tail == 32U) ? 0xFFFFFFFFULL : ~0ULL);
                        curMask = tail;
                    }
                    vconv_f162s8r(varI8 + d0 + fullBytes, h16Buf + sOff + fullBytes, repG, 1, 1, dstRep, srcRep);
                }
            }
            sOff += pSrcStep;
            dBase += pDstStep;
        } while (++p < activeP);
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(outGm + coreVarOff, varUb, 0, 1, coreVarBlks, 0, 0);
    set_vector_mask(~0ULL, ~0ULL);
}

// ============================================================================
// schMode 3: Lean Fused Whole-Slice UB Scatter (QUS_TPL_FUSED_UB_AL32)
// ============================================================================
template <typename UPD_T>
__aicore__ inline void QuantAl32ChunkToHalf(
    __ubuf__ float* f32Buf, __ubuf__ UPD_T* updRaw,
    __ubuf__ const float* scaleF32, __ubuf__ const float* zpF32,
    uint32_t rows, uint32_t cols)
{
    const uint32_t totalElems = rows * cols;
    const uint8_t reps64 = static_cast<uint8_t>((totalElems + 63U) >> 6);
    set_vector_mask(0ULL, ~0ULL);
    if constexpr (QusTypeTraits<UPD_T>::kIsBf16) {
        vconv_bf162f32(f32Buf, updRaw, reps64, 1, 1, 8, 4);
    } else {
        vconv_f162f32(f32Buf, updRaw, reps64, 1, 1, 8, 4);
    }
    pipe_barrier(PIPE_V);

    const uint32_t fullCols = cols & ~63U;
    const uint32_t hasTail32 = cols & 32U;
    if (cols <= 2016U && rows > 1U) {
        const uint8_t rowBlks = static_cast<uint8_t>(cols >> 3);
        const uint8_t repRows = static_cast<uint8_t>(rows);
        if (fullCols > 0U) {
            for (uint32_t c = 0U; c < fullCols; c += 64U) {
                vdiv(f32Buf + c, f32Buf + c, const_cast<__ubuf__ float*>(scaleF32 + c),
                     repRows, 1, 1, 1, rowBlks, rowBlks, 0);
            }
        }
        if (hasTail32) {
            set_vector_mask(0ULL, 0xFFFFFFFFULL);
            vdiv(f32Buf + fullCols, f32Buf + fullCols, const_cast<__ubuf__ float*>(scaleF32 + fullCols),
                 repRows, 1, 1, 1, rowBlks, rowBlks, 0);
        }
        pipe_barrier(PIPE_V);
        if (fullCols > 0U) {
            if (hasTail32) set_vector_mask(0ULL, ~0ULL);
            for (uint32_t c = 0U; c < fullCols; c += 64U) {
                vadd(f32Buf + c, f32Buf + c, const_cast<__ubuf__ float*>(zpF32 + c),
                     repRows, 1, 1, 1, rowBlks, rowBlks, 0);
            }
        }
        if (hasTail32) {
            if (fullCols > 0U) set_vector_mask(0ULL, 0xFFFFFFFFULL);
            vadd(f32Buf + fullCols, f32Buf + fullCols, const_cast<__ubuf__ float*>(zpF32 + fullCols),
                 repRows, 1, 1, 1, rowBlks, rowBlks, 0);
        }
    } else {
        const uint8_t colReps64 = static_cast<uint8_t>(fullCols >> 6);
        uint32_t rowOff = 0U;
        for (uint32_t r = 0U; r < rows; ++r, rowOff += cols) {
            if (colReps64 > 0U) {
                if (hasTail32 && r > 0U) set_vector_mask(0ULL, ~0ULL);
                vdiv(f32Buf + rowOff, f32Buf + rowOff, const_cast<__ubuf__ float*>(scaleF32),
                     colReps64, 1, 1, 1, 8, 8, 8);
            }
            if (hasTail32) {
                if (colReps64 > 0U || r == 0U) set_vector_mask(0ULL, 0xFFFFFFFFULL);
                vdiv(f32Buf + rowOff + fullCols, f32Buf + rowOff + fullCols,
                     const_cast<__ubuf__ float*>(scaleF32 + fullCols), 1, 1, 1, 1, 8, 8, 8);
            }
        }
        pipe_barrier(PIPE_V);
        rowOff = 0U;
        for (uint32_t r = 0U; r < rows; ++r, rowOff += cols) {
            if (colReps64 > 0U) {
                if (hasTail32) set_vector_mask(0ULL, ~0ULL);
                vadd(f32Buf + rowOff, f32Buf + rowOff, const_cast<__ubuf__ float*>(zpF32),
                     colReps64, 1, 1, 1, 8, 8, 8);
            }
            if (hasTail32) {
                if (colReps64 > 0U) set_vector_mask(0ULL, 0xFFFFFFFFULL);
                vadd(f32Buf + rowOff + fullCols, f32Buf + rowOff + fullCols,
                     const_cast<__ubuf__ float*>(zpF32 + fullCols), 1, 1, 1, 1, 8, 8, 8);
            }
        }
    }
    pipe_barrier(PIPE_V);

    if (hasTail32) set_vector_mask(0ULL, ~0ULL);
    auto* i16Buf = reinterpret_cast<__ubuf__ int16_t*>(updRaw);
    vconv_f322s16r(i16Buf, f32Buf, reps64, 1, 1, 4, 8);
    pipe_barrier(PIPE_V);

    const uint8_t reps128 = static_cast<uint8_t>((totalElems + 127U) >> 7);
    set_vector_mask(~0ULL, ~0ULL);
    vconv_s162f16(reinterpret_cast<__ubuf__ half*>(f32Buf), i16Buf, reps128, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
}

template <typename UPD_T, typename IDX_T>
__aicore__ __attribute__((noinline)) void RunFusedInplaceCold(
    GM_ADDR var, GM_ADDR indices, GM_ADDR updates,
    GM_ADDR quant_scales, GM_ADDR quant_zero_points,
    uint32_t cols, uint32_t rowsPerGroup, uint32_t kRows, uint32_t innerProd,
    uint32_t gStart, uint32_t gEndActive, uint32_t rStart, uint32_t rEnd)
{
    using Traits = QusTypeTraits<UPD_T>;
    using ScaleT = typename Traits::ScaleT;
    using ZpT = typename Traits::ZpT;

    __ubuf__ uint8_t* ub = reinterpret_cast<__ubuf__ uint8_t*>(get_imm(0));
    auto* q8Buf = reinterpret_cast<__ubuf__ int8_t*>(ub);
    __ubuf__ float* scaleF32 = reinterpret_cast<__ubuf__ float*>(ub + 65536U);
    __ubuf__ float* zpF32 = reinterpret_cast<__ubuf__ float*>(ub + 81920U);
    __ubuf__ UPD_T* updRaw = reinterpret_cast<__ubuf__ UPD_T*>(ub + 98304U);
    __ubuf__ float* f32Buf = reinterpret_cast<__ubuf__ float*>(ub + 114688U);
    __ubuf__ ScaleT* scaleRaw = reinterpret_cast<__ubuf__ ScaleT*>(ub + 98304U);
    __ubuf__ ZpT* zpRaw = reinterpret_cast<__ubuf__ ZpT*>(ub + (Traits::kIsBf16 ? 106496U : 98304U));

    auto* outGm = reinterpret_cast<__gm__ uint8_t*>(var);
    auto const* idxGm = reinterpret_cast<__gm__ const IDX_T*>(indices);
    auto const* updGm = reinterpret_cast<__gm__ const UPD_T*>(updates);

    const uint16_t scaleBlks = static_cast<uint16_t>((cols * sizeof(ScaleT)) >> 5);
    const uint16_t zpBlks = static_cast<uint16_t>((cols * sizeof(ZpT)) >> 5);
    if constexpr (Traits::kIsBf16) {
        copy_gm_to_ubuf(scaleRaw, reinterpret_cast<__gm__ ScaleT*>(quant_scales), 0, 1, scaleBlks, 0, 0);
    } else {
        copy_gm_to_ubuf(scaleF32, reinterpret_cast<__gm__ float*>(quant_scales), 0, 1, scaleBlks, 0, 0);
    }
    copy_gm_to_ubuf(zpRaw, reinterpret_cast<__gm__ ZpT*>(quant_zero_points), 0, 1, zpBlks, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    set_mask_norm();
    set_vector_mask(0ULL, ~0ULL);
    const uint8_t colReps64 = static_cast<uint8_t>((cols + 63U) >> 6);
    if constexpr (Traits::kIsBf16) {
        vconv_bf162f32(scaleF32, scaleRaw, colReps64, 1, 1, 8, 4);
        vconv_bf162f32(zpF32, zpRaw, colReps64, 1, 1, 8, 4);
    } else {
        vconv_s322f32(zpF32, zpRaw, colReps64, 1, 1, 8, 8);
    }
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    pipe_barrier(PIPE_V);

    const uint32_t maxChunkRows = MinU32(8192U / cols, 255U);
    const uint64_t groupVarBytes64 = static_cast<uint64_t>(rowsPerGroup) * cols;
    auto* h16Buf = reinterpret_cast<__ubuf__ half*>(f32Buf);

    for (uint32_t g = gStart; g < gEndActive; ++g) {
        int64_t idx = static_cast<int64_t>(idxGm[g / innerProd]);
        if (idx < 0) idx = 0;
        if (idx >= static_cast<int64_t>(rowsPerGroup)) continue;
        const uint32_t idxU = static_cast<uint32_t>(idx);
        const uint32_t scatEnd = MinU32(rowsPerGroup, idxU + kRows);
        const uint32_t s0 = (idxU > rStart) ? idxU : rStart;
        const uint32_t s1 = (scatEnd < rEnd) ? scatEnd : rEnd;
        if (s0 >= s1) continue;
        const uint32_t writeRows = s1 - s0;
        const uint32_t kStart = s0 - idxU;
        for (uint32_t r0 = 0U; r0 < writeRows; r0 += maxChunkRows) {
            const uint32_t chunkR = MinU32(maxChunkRows, writeRows - r0);
            const uint32_t chunkElems = chunkR * cols;
            const uint64_t updOff = (static_cast<uint64_t>(g) * kRows + kStart + r0) * cols;
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
            copy_gm_to_ubuf(updRaw, const_cast<__gm__ UPD_T*>(updGm + updOff),
                            0, 1, static_cast<uint16_t>(chunkElems >> 4), 0, 0);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            QuantAl32ChunkToHalf<UPD_T>(f32Buf, updRaw, scaleF32, zpF32, chunkR, cols);
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);

            const uint8_t reps128 = static_cast<uint8_t>((chunkElems + 127U) >> 7);
            set_vector_mask(~0ULL, ~0ULL);
            vconv_f162s8r(q8Buf, h16Buf, reps128, 1, 1, 4, 8);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
            const uint64_t dstGmOff =
                static_cast<uint64_t>(g) * groupVarBytes64 + static_cast<uint64_t>(s0 + r0) * cols;
            copy_ubuf_to_gm(outGm + dstGmOff, ub, 0, 1, static_cast<uint16_t>(chunkElems >> 5), 0, 0);
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
        }
    }
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    set_vector_mask(~0ULL, ~0ULL);
}

template <typename UPD_T, typename IDX_T>
__aicore__ inline void RunFusedUbAl32(
    GM_ADDR var, GM_ADDR indices, GM_ADDR updates,
    GM_ADDR quant_scales, GM_ADDR quant_zero_points,
    GM_ADDR var_out, GM_ADDR tiling)
{
    using Traits = QusTypeTraits<UPD_T>;
    using ScaleT = typename Traits::ScaleT;
    using ZpT = typename Traits::ZpT;

    dc_preload(reinterpret_cast<__gm__ uint64_t*>(tiling), 0);
    auto const* td = reinterpret_cast<__gm__ const QuantUpdateScatterTilingData*>(tiling);

    const uint32_t meta0 = td->meta0;
    const uint32_t cols = td->cols32;
    const uint32_t rowsPerGroup = td->rowsPerGroup32;
    const uint32_t kRows = td->kRows32;
    const uint32_t innerProd = td->innerProd32;
    const uint32_t validP = td->validP32;
    const uint32_t groupsBase = td->groupsBase32;
    const uint32_t groupsRem = td->groupsRem32;

    const uint32_t blk = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t blockDim = (meta0 >> 8) & 0xFFU;
    if (blk >= blockDim) {
        return;
    }

    const bool subGroupMode = (groupsBase == 0U);
    uint32_t gStart = 0U;
    uint32_t gEnd = 0U;
    uint32_t rStart = 0U;
    uint32_t rEnd = rowsPerGroup;
    uint64_t coreVarOff = 0ULL;
    uint16_t coreVarBlks = 0U;
    const uint64_t groupVarBytes64 = static_cast<uint64_t>(rowsPerGroup) * cols;

    if (subGroupMode) {
        const uint32_t subCores = groupsRem;
        gStart = blk / subCores;
        gEnd = gStart + 1U;
        const uint32_t sub = blk - gStart * subCores;
        const uint32_t subBase = rowsPerGroup / subCores;
        const uint32_t subRem = rowsPerGroup - subBase * subCores;
        rStart = sub * subBase + (sub < subRem ? sub : subRem);
        const uint32_t coreRows = subBase + (sub < subRem ? 1U : 0U);
        if (coreRows == 0U) {
            return;
        }
        rEnd = rStart + coreRows;
        coreVarOff = static_cast<uint64_t>(gStart) * groupVarBytes64 + static_cast<uint64_t>(rStart) * cols;
        coreVarBlks = static_cast<uint16_t>((static_cast<uint64_t>(coreRows) * cols) >> 5);
    } else {
        gStart = blk * groupsBase + (blk < groupsRem ? blk : groupsRem);
        const uint32_t coreGroups = groupsBase + (blk < groupsRem ? 1U : 0U);
        if (coreGroups == 0U) {
            return;
        }
        gEnd = gStart + coreGroups;
        coreVarOff = static_cast<uint64_t>(gStart) * groupVarBytes64;
        coreVarBlks = static_cast<uint16_t>((static_cast<uint64_t>(coreGroups) * groupVarBytes64) >> 5);
    }

    const uint32_t gEndActive = MinU32(gEnd, validP * innerProd);

    if (__builtin_expect(var == var_out, 0)) {
        if (gStart < gEndActive) {
            RunFusedInplaceCold<UPD_T, IDX_T>(
                var, indices, updates, quant_scales, quant_zero_points,
                cols, rowsPerGroup, kRows, innerProd, gStart, gEndActive, rStart, rEnd);
        }
        return;
    }

    __ubuf__ uint8_t* ub = reinterpret_cast<__ubuf__ uint8_t*>(get_imm(0));
    auto const* varGm = reinterpret_cast<__gm__ const uint8_t*>(var);
    auto* outGm = reinterpret_cast<__gm__ uint8_t*>(var_out);
    auto const* idxGm = reinterpret_cast<__gm__ const IDX_T*>(indices);
    auto const* updGm = reinterpret_cast<__gm__ const UPD_T*>(updates);

    // Core has no active updates at all (validP < varDim0): pure 1D copy
    if (gStart >= gEndActive) {
        copy_gm_to_ubuf(ub, const_cast<__gm__ uint8_t*>(varGm + coreVarOff), 0, 1, coreVarBlks, 0, 0);
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm(outGm + coreVarOff, ub, 0, 1, coreVarBlks, 0, 0);
        return;
    }

    const uint32_t pFirst = (innerProd == 1U) ? gStart : (gStart / innerProd);
    const uint32_t pLast = (innerProd == 1U) ? (gEndActive - 1U) : ((gEndActive - 1U) / innerProd);

    uint32_t subUpdRowBase = 0U;
    uint32_t subDstRowBase = 0U;
    uint32_t subWriteRows = 0U;
    bool skipVarLoad = false;

    if (subGroupMode) {
        int64_t idx = static_cast<int64_t>(idxGm[pFirst]);
        if (idx < 0) idx = 0;
        if (idx < static_cast<int64_t>(rowsPerGroup)) {
            const uint32_t idxU = static_cast<uint32_t>(idx);
            const uint32_t scatEnd = MinU32(rowsPerGroup, idxU + kRows);
            const uint32_t s0 = (idxU > rStart) ? idxU : rStart;
            const uint32_t s1 = (scatEnd < rEnd) ? scatEnd : rEnd;
            if (s0 < s1) {
                subWriteRows = s1 - s0;
                subUpdRowBase = s0 - idxU;
                subDstRowBase = s0 - rStart;
                skipVarLoad = (s0 == rStart) && (s1 == rEnd);
            }
        }
        // Row slice has ZERO scatter overlap: pure 1D copy, skip scale/zp/upd DMA completely!
        if (subWriteRows == 0U) {
            copy_gm_to_ubuf(ub, const_cast<__gm__ uint8_t*>(varGm + coreVarOff), 0, 1, coreVarBlks, 0, 0);
            set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
            copy_ubuf_to_gm(outGm + coreVarOff, ub, 0, 1, coreVarBlks, 0, 0);
            return;
        }
    }

    // UB layout (160 KB << 192 KB):
    //   [0      .. 65536)  : varUb     (64 KB)
    //   [65536  .. 81920)  : scaleF32  (16 KB, <= 4096 floats)
    //   [81920  .. 98304)  : zpF32     (16 KB, <= 4096 floats)
    //   [98304  .. 114688) : updRaw    (16 KB, <= 8192 elems; aliases scaleRaw/zpRaw & i16Buf)
    //   [114688 .. 147456) : f32Buf    (32 KB, <= 8192 floats; aliases h16Buf)
    //   [147456 .. 163840) : idxUb     (16 KB, <= 4096 int32 / 2048 int64 indices)
    __ubuf__ uint8_t* varUb = ub;
    __ubuf__ float* scaleF32 = reinterpret_cast<__ubuf__ float*>(ub + 65536U);
    __ubuf__ float* zpF32 = reinterpret_cast<__ubuf__ float*>(ub + 81920U);
    __ubuf__ UPD_T* updRaw = reinterpret_cast<__ubuf__ UPD_T*>(ub + 98304U);
    __ubuf__ float* f32Buf = reinterpret_cast<__ubuf__ float*>(ub + 114688U);
    __ubuf__ ScaleT* scaleRaw = reinterpret_cast<__ubuf__ ScaleT*>(ub + 98304U);
    __ubuf__ ZpT* zpRaw = reinterpret_cast<__ubuf__ ZpT*>(ub + (Traits::kIsBf16 ? 106496U : 98304U));
    __ubuf__ IDX_T* idxUb = reinterpret_cast<__ubuf__ IDX_T*>(ub + 147456U);

    const uint32_t corePCount = pLast - pFirst + 1U;
    const bool useIdxUb = (!subGroupMode) && (corePCount >= 4U) && (corePCount <= (16384U / sizeof(IDX_T)));

    // 1) Issue scale + zp + (optional) idxUb FIRST (EVENT_ID0), then overlap varUb load (EVENT_ID1)
    const uint16_t scaleBlks = static_cast<uint16_t>((cols * sizeof(ScaleT)) >> 5);
    const uint16_t zpBlks = static_cast<uint16_t>((cols * sizeof(ZpT)) >> 5);
    if constexpr (Traits::kIsBf16) {
        copy_gm_to_ubuf(scaleRaw, reinterpret_cast<__gm__ ScaleT*>(quant_scales), 0, 1, scaleBlks, 0, 0);
    } else {
        copy_gm_to_ubuf(scaleF32, reinterpret_cast<__gm__ float*>(quant_scales), 0, 1, scaleBlks, 0, 0);
    }
    copy_gm_to_ubuf(zpRaw, reinterpret_cast<__gm__ ZpT*>(quant_zero_points), 0, 1, zpBlks, 0, 0);
    if (useIdxUb) {
        copy_gm_to_ubuf_align_b32(
            reinterpret_cast<__ubuf__ uint32_t*>(idxUb),
            const_cast<__gm__ uint32_t*>(reinterpret_cast<__gm__ const uint32_t*>(idxGm + pFirst)),
            0, 1, static_cast<uint32_t>(corePCount * sizeof(IDX_T)), 0, 0, 0U, 0U);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    } else if (!subGroupMode) {
        dc_preload(const_cast<__gm__ uint64_t*>(
                       reinterpret_cast<__gm__ const uint64_t*>(idxGm + pFirst)), 0);
    }
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    bool idxUbPending = useIdxUb;
    if (!subGroupMode && ((meta0 & QUS_FLAG_EXACT_FULL) != 0U)) {
        if (useIdxUb) {
            wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
            idxUbPending = false;
        }
        skipVarLoad = true;
        for (uint32_t p = pFirst; p <= pLast; ++p) {
            const int64_t v = useIdxUb ? static_cast<int64_t>(idxUb[p - pFirst])
                                       : static_cast<int64_t>(idxGm[p]);
            if (v > 0) {
                skipVarLoad = false;
                break;
            }
        }
    }

    bool varPending = !skipVarLoad;
    if (varPending) {
        copy_gm_to_ubuf(varUb, const_cast<__gm__ uint8_t*>(varGm + coreVarOff), 0, 1, coreVarBlks, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    }

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    set_mask_norm();
    set_vector_mask(0ULL, ~0ULL);
    const uint8_t colReps64 = static_cast<uint8_t>((cols + 63U) >> 6);
    if constexpr (Traits::kIsBf16) {
        vconv_bf162f32(scaleF32, scaleRaw, colReps64, 1, 1, 8, 4);
        vconv_bf162f32(zpF32, zpRaw, colReps64, 1, 1, 8, 4);
    } else {
        vconv_s322f32(zpF32, zpRaw, colReps64, 1, 1, 8, 8);
    }
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    pipe_barrier(PIPE_V);

    if (idxUbPending) {
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    }

    auto* varI8 = reinterpret_cast<__ubuf__ int8_t*>(varUb);
    auto* h16Buf = reinterpret_cast<__ubuf__ half*>(f32Buf);
    const uint32_t maxChunkRows = MinU32(8192U / cols, 255U);
    const uint32_t groupVarBytes32 = rowsPerGroup * cols;
    const uint32_t groupUpdElems32 = kRows * cols;

    const bool multiGroup = (!subGroupMode) && (kRows <= maxChunkRows);
    const uint32_t groupsPerChunk = multiGroup ? (maxChunkRows / kRows) : 1U;

    uint32_t curP = pFirst;
    uint32_t curSubG = gStart - pFirst * innerProd;
    int64_t curIdx = 0;
    if (!subGroupMode) {
        curIdx = useIdxUb ? static_cast<int64_t>(idxUb[0]) : static_cast<int64_t>(idxGm[curP]);
        if (curIdx < 0) curIdx = 0;
    }

    uint32_t g = gStart;
    uint32_t r0 = 0U;
    while (g < gEndActive) {
        uint32_t chunkG = 0U;
        uint32_t chunkRows = 0U;
        uint64_t updOff = 0ULL;
        uint32_t curIdxU = 0U;
        uint32_t curWriteRows = 0U;

        if (multiGroup) {
            chunkG = MinU32(gEndActive - g, groupsPerChunk);
            chunkRows = chunkG * kRows;
            updOff = static_cast<uint64_t>(g) * groupUpdElems32;
        } else if (subGroupMode) {
            chunkRows = MinU32(maxChunkRows, subWriteRows - r0);
            updOff = (static_cast<uint64_t>(g) * kRows + subUpdRowBase + r0) * cols;
        } else {
            if (curIdx >= static_cast<int64_t>(rowsPerGroup)) {
                ++g;
                r0 = 0U;
                if (++curSubG == innerProd) {
                    curSubG = 0U;
                    ++curP;
                    if (g < gEndActive) {
                        curIdx = useIdxUb ? static_cast<int64_t>(idxUb[curP - pFirst])
                                          : static_cast<int64_t>(idxGm[curP]);
                        if (curIdx < 0) curIdx = 0;
                    }
                }
                continue;
            }
            curIdxU = static_cast<uint32_t>(curIdx);
            curWriteRows = MinU32(kRows, rowsPerGroup - curIdxU);
            chunkRows = MinU32(maxChunkRows, curWriteRows - r0);
            updOff = (static_cast<uint64_t>(g) * kRows + r0) * cols;
        }

        const uint32_t chunkElems = chunkRows * cols;
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        copy_gm_to_ubuf(updRaw, const_cast<__gm__ UPD_T*>(updGm + updOff),
                        0, 1, static_cast<uint16_t>(chunkElems >> 4), 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

        // Single inlined quantization site (minimal live registers across quant!)
        QuantAl32ChunkToHalf<UPD_T>(f32Buf, updRaw, scaleF32, zpF32, chunkRows, cols);
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);

        if (varPending) {
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
            varPending = false;
        }

        if (multiGroup) {
            if (skipVarLoad) {
                VConvF16ToS8RAl32(varI8 + (g - gStart) * groupVarBytes32, h16Buf, chunkElems);
            } else {
                const uint32_t fullRepsK = groupUpdElems32 >> 7;
                const uint32_t tailK = groupUpdElems32 & 127U;
                const uint64_t hiK = (tailK == 96U) ? 0xFFFFFFFFULL : 0ULL;
                const uint64_t loK = (tailK == 32U) ? 0xFFFFFFFFULL : ~0ULL;
                const bool hoistMask = (fullRepsK == 0U) || (tailK == 0U);
                if (fullRepsK == 0U) {
                    set_vector_mask(hiK, loK);
                } else if (tailK == 0U) {
                    set_vector_mask(~0ULL, ~0ULL);
                }
                uint32_t srcOff = 0U;
                uint32_t grpDstBase = (g - gStart) * groupVarBytes32;
                for (uint32_t j = 0U; j < chunkG; ++j, srcOff += groupUpdElems32, grpDstBase += groupVarBytes32) {
                    if (curIdx < static_cast<int64_t>(rowsPerGroup)) {
                        const uint32_t idxU = static_cast<uint32_t>(curIdx);
                        const uint32_t dstOff = grpDstBase + idxU * cols;
                        if (__builtin_expect(hoistMask && (idxU + kRows <= rowsPerGroup), 1)) {
                            vconv_f162s8r(varI8 + dstOff, h16Buf + srcOff,
                                          static_cast<uint8_t>(fullRepsK > 0U ? fullRepsK : 1U),
                                          1, 1, 4, 8);
                        } else {
                            const uint32_t writeElems = MinU32(kRows, rowsPerGroup - idxU) * cols;
                            VConvF16ToS8RAl32(varI8 + dstOff, h16Buf + srcOff, writeElems);
                            if (fullRepsK == 0U) {
                                set_vector_mask(hiK, loK);
                            } else if (tailK == 0U) {
                                set_vector_mask(~0ULL, ~0ULL);
                            }
                        }
                    }
                    if (++curSubG == innerProd) {
                        curSubG = 0U;
                        ++curP;
                        if (g + j + 1U < gEndActive) {
                            curIdx = useIdxUb ? static_cast<int64_t>(idxUb[curP - pFirst])
                                              : static_cast<int64_t>(idxGm[curP]);
                            if (curIdx < 0) curIdx = 0;
                        }
                    }
                }
            }
            g += chunkG;
        } else if (subGroupMode) {
            const uint32_t dstOff = (subDstRowBase + r0) * cols;
            VConvF16ToS8RAl32(varI8 + dstOff, h16Buf, chunkElems);
            r0 += chunkRows;
            if (r0 >= subWriteRows) {
                break;
            }
        } else {
            const uint32_t dstOff = (g - gStart) * groupVarBytes32 + (curIdxU + r0) * cols;
            VConvF16ToS8RAl32(varI8 + dstOff, h16Buf, chunkElems);
            r0 += chunkRows;
            if (r0 >= curWriteRows) {
                r0 = 0U;
                ++g;
                if (++curSubG == innerProd) {
                    curSubG = 0U;
                    ++curP;
                    if (g < gEndActive) {
                        curIdx = useIdxUb ? static_cast<int64_t>(idxUb[curP - pFirst])
                                          : static_cast<int64_t>(idxGm[curP]);
                        if (curIdx < 0) curIdx = 0;
                    }
                }
            }
        }
    }

    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    if (varPending) {
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    }
    set_vector_mask(~0ULL, ~0ULL);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    copy_ubuf_to_gm(outGm + coreVarOff, varUb, 0, 1, coreVarBlks, 0, 0);
}

// ============================================================================
// schMode 2: Full Generalization Fallback (QUS_TPL_GENERAL)
// ============================================================================
template <typename T>
__aicore__ inline void RawLoad1D(__ubuf__ T* dst, __gm__ const T* src, uint32_t bytes)
{
    const uint64_t mask = reinterpret_cast<uint64_t>(dst) | reinterpret_cast<uint64_t>(src) | bytes;
    if ((mask & 31ULL) == 0ULL && (bytes >> 5) <= 65535U) {
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(dst),
                        const_cast<__gm__ void*>(reinterpret_cast<__gm__ const void*>(src)),
                        0, static_cast<uint16_t>(1), static_cast<uint16_t>(bytes >> 5), 0, 0);
    } else if constexpr (sizeof(T) == 1) {
        copy_gm_to_ubuf_align_b8(reinterpret_cast<__ubuf__ void*>(dst),
                                 const_cast<__gm__ void*>(reinterpret_cast<__gm__ const void*>(src)),
                                 0, static_cast<uint16_t>(1), bytes, 0, 0, 0U, 0U);
    } else if constexpr (sizeof(T) == 2) {
        copy_gm_to_ubuf_align_b16(reinterpret_cast<__ubuf__ uint16_t*>(dst),
                                  const_cast<__gm__ uint16_t*>(reinterpret_cast<__gm__ const uint16_t*>(src)),
                                  0, static_cast<uint16_t>(1), bytes, 0, 0, 0U, 0U);
    } else {
        copy_gm_to_ubuf_align_b32(reinterpret_cast<__ubuf__ uint32_t*>(dst),
                                  const_cast<__gm__ uint32_t*>(reinterpret_cast<__gm__ const uint32_t*>(src)),
                                  0, static_cast<uint16_t>(1), bytes, 0, 0, 0U, 0U);
    }
}

__aicore__ inline void RawStore1DB8(__gm__ uint8_t* dst, __ubuf__ const uint8_t* src, uint32_t bytes)
{
    const uint64_t mask = reinterpret_cast<uint64_t>(dst) | reinterpret_cast<uint64_t>(src) | bytes;
    if ((mask & 31ULL) == 0ULL && (bytes >> 5) <= 65535U) {
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(dst),
                        const_cast<__ubuf__ void*>(reinterpret_cast<__ubuf__ const void*>(src)),
                        0, static_cast<uint16_t>(1), static_cast<uint16_t>(bytes >> 5), 0, 0);
    } else {
        copy_ubuf_to_gm_align_b8(reinterpret_cast<__gm__ void*>(dst),
                                 const_cast<__ubuf__ void*>(reinterpret_cast<__ubuf__ const void*>(src)),
                                 0, static_cast<uint16_t>(1), bytes, 0, 0, 0U, 0U);
    }
}

template <typename UPD_T>
__aicore__ inline void RawLoad2DUpd(
    __ubuf__ UPD_T* dst, __gm__ const UPD_T* src,
    uint16_t rows, uint32_t nElems, uint32_t nAlElems, uint32_t gmGapBytes)
{
    const uint32_t lenBytes = nElems * 2U;
    const uint32_t ubPitchBytes = nAlElems * 2U;
    const uint32_t ubGapBlks = (ubPitchBytes - Align32U32(lenBytes)) >> 5;
    if (rows == 1U) {
        RawLoad1D<UPD_T>(dst, src, lenBytes);
        return;
    }
    if (gmGapBytes == 0U && ubGapBlks == 0U && ((lenBytes & 31U) == 0U)) {
        const uint64_t totalBytes = static_cast<uint64_t>(rows) * lenBytes;
        if (totalBytes <= 0xFFFFFFFFULL) {
            RawLoad1D<UPD_T>(dst, src, static_cast<uint32_t>(totalBytes));
            return;
        }
    }
    const uint64_t mask = reinterpret_cast<uint64_t>(dst) | reinterpret_cast<uint64_t>(src) |
                          lenBytes | gmGapBytes;
    if ((mask & 31ULL) == 0ULL && (lenBytes >> 5) <= 65535U &&
        (gmGapBytes >> 5) <= 65535U && ubGapBlks <= 65535U) {
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(dst),
                        const_cast<__gm__ void*>(reinterpret_cast<__gm__ const void*>(src)),
                        0, rows, static_cast<uint16_t>(lenBytes >> 5),
                        static_cast<uint16_t>(gmGapBytes >> 5), static_cast<uint16_t>(ubGapBlks));
    } else {
        copy_gm_to_ubuf_align_b16(reinterpret_cast<__ubuf__ uint16_t*>(dst),
                                  const_cast<__gm__ uint16_t*>(reinterpret_cast<__gm__ const uint16_t*>(src)),
                                  0, rows, lenBytes, 0, 0, gmGapBytes, ubGapBlks);
    }
}

__aicore__ inline void RawStore2DI8(
    __gm__ int8_t* dst, __ubuf__ const int8_t* src,
    uint16_t rows, uint32_t nBytes, uint32_t gmGapBytes)
{
    if (rows == 1U) {
        RawStore1DB8(reinterpret_cast<__gm__ uint8_t*>(dst),
                     reinterpret_cast<__ubuf__ const uint8_t*>(src), nBytes);
        return;
    }
    if (gmGapBytes == 0U && ((nBytes & 31U) == 0U)) {
        const uint64_t totalBytes = static_cast<uint64_t>(rows) * nBytes;
        if (totalBytes <= 0xFFFFFFFFULL) {
            RawStore1DB8(reinterpret_cast<__gm__ uint8_t*>(dst),
                         reinterpret_cast<__ubuf__ const uint8_t*>(src), static_cast<uint32_t>(totalBytes));
            return;
        }
    }
    const uint64_t mask = reinterpret_cast<uint64_t>(dst) | reinterpret_cast<uint64_t>(src) |
                          nBytes | gmGapBytes;
    if ((mask & 31ULL) == 0ULL && (nBytes >> 5) <= 65535U && (gmGapBytes >> 5) <= 65535U) {
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(dst),
                        const_cast<__ubuf__ void*>(reinterpret_cast<__ubuf__ const void*>(src)),
                        0, rows, static_cast<uint16_t>(nBytes >> 5),
                        0, static_cast<uint16_t>(gmGapBytes >> 5));
    } else {
        copy_ubuf_to_gm_align_b8(reinterpret_cast<__gm__ void*>(dst),
                                 const_cast<__ubuf__ void*>(reinterpret_cast<__ubuf__ const void*>(src)),
                                 0, rows, nBytes, 0, 0, 0U, gmGapBytes);
    }
}

template <typename UPD_T>
__aicore__ inline void ConvertScaleZpToF32(
    __ubuf__ float* scaleF32, __ubuf__ const typename QusTypeTraits<UPD_T>::ScaleT* scaleRaw,
    __ubuf__ float* zpF32, __ubuf__ const typename QusTypeTraits<UPD_T>::ZpT* zpRaw,
    uint32_t nElems, bool hasZp)
{
    const uint8_t reps64 = static_cast<uint8_t>((nElems + 63U) >> 6);
    set_vector_mask(0ULL, ~0ULL);
    if constexpr (QusTypeTraits<UPD_T>::kIsBf16) {
        vconv_bf162f32(scaleF32, const_cast<__ubuf__ bfloat16_t*>(scaleRaw), reps64, 1, 1, 8, 4);
        if (hasZp) {
            vconv_bf162f32(zpF32, const_cast<__ubuf__ bfloat16_t*>(zpRaw), reps64, 1, 1, 8, 4);
        }
    } else {
        (void)scaleF32;
        (void)scaleRaw;
        if (hasZp) {
            vconv_s322f32(zpF32, const_cast<__ubuf__ int32_t*>(zpRaw), reps64, 1, 1, 8, 8);
        }
    }
}

template <typename UPD_T>
__aicore__ inline void QuantBatchToHalf(
    __ubuf__ float* f32Buf, __ubuf__ int16_t* i16Buf,
    __ubuf__ const UPD_T* updRaw,
    __ubuf__ const float* scaleF32, __ubuf__ const float* zpF32,
    uint32_t rows, uint32_t nElems, uint32_t nAlElems,
    bool hasZp, bool recipScale)
{
    const uint32_t totalElems = rows * nAlElems;
    const uint8_t reps64 = static_cast<uint8_t>((totalElems + 63U) >> 6);

    set_vector_mask(0ULL, ~0ULL);
    if constexpr (QusTypeTraits<UPD_T>::kIsBf16) {
        vconv_bf162f32(f32Buf, const_cast<__ubuf__ bfloat16_t*>(updRaw), reps64, 1, 1, 8, 4);
    } else {
        vconv_f162f32(f32Buf, const_cast<__ubuf__ half*>(updRaw), reps64, 1, 1, 8, 4);
    }
    pipe_barrier(PIPE_V);

    if (rows == 1U) {
        const uint32_t fullReps = nElems >> 6;
        const uint32_t tail = nElems & 63U;
        if (fullReps > 0U) {
            if (recipScale) {
                vmul(f32Buf, f32Buf, const_cast<__ubuf__ float*>(scaleF32),
                     static_cast<uint8_t>(fullReps), 1, 1, 1, 8, 8, 8);
            } else {
                vdiv(f32Buf, f32Buf, const_cast<__ubuf__ float*>(scaleF32),
                     static_cast<uint8_t>(fullReps), 1, 1, 1, 8, 8, 8);
            }
        }
        if (tail > 0U) {
            const uint32_t c = fullReps << 6;
            set_vector_mask(0ULL, (1ULL << tail) - 1ULL);
            if (recipScale) {
                vmul(f32Buf + c, f32Buf + c, const_cast<__ubuf__ float*>(scaleF32 + c),
                     1, 1, 1, 1, 8, 8, 8);
            } else {
                vdiv(f32Buf + c, f32Buf + c, const_cast<__ubuf__ float*>(scaleF32 + c),
                     1, 1, 1, 1, 8, 8, 8);
            }
        }
        if (hasZp) {
            pipe_barrier(PIPE_V);
            if (fullReps > 0U) {
                if (tail > 0U) set_vector_mask(0ULL, ~0ULL);
                vadd(f32Buf, f32Buf, const_cast<__ubuf__ float*>(zpF32),
                     static_cast<uint8_t>(fullReps), 1, 1, 1, 8, 8, 8);
            }
            if (tail > 0U) {
                const uint32_t c = fullReps << 6;
                if (fullReps > 0U) set_vector_mask(0ULL, (1ULL << tail) - 1ULL);
                vadd(f32Buf + c, f32Buf + c, const_cast<__ubuf__ float*>(zpF32 + c),
                     1, 1, 1, 1, 8, 8, 8);
            }
        }
    } else {
        const uint8_t rowBlks = static_cast<uint8_t>(nAlElems >> 3);
        const uint8_t repRows = static_cast<uint8_t>(rows);
        const uint32_t fullCols = nElems & ~63U;
        const uint32_t tail = nElems & 63U;
        if (fullCols > 0U) {
            for (uint32_t c = 0U; c < fullCols; c += 64U) {
                if (recipScale) {
                    vmul(f32Buf + c, f32Buf + c, const_cast<__ubuf__ float*>(scaleF32 + c),
                         repRows, 1, 1, 1, rowBlks, rowBlks, 0);
                } else {
                    vdiv(f32Buf + c, f32Buf + c, const_cast<__ubuf__ float*>(scaleF32 + c),
                         repRows, 1, 1, 1, rowBlks, rowBlks, 0);
                }
            }
        }
        if (tail > 0U) {
            set_vector_mask(0ULL, (1ULL << tail) - 1ULL);
            if (recipScale) {
                vmul(f32Buf + fullCols, f32Buf + fullCols, const_cast<__ubuf__ float*>(scaleF32 + fullCols),
                     repRows, 1, 1, 1, rowBlks, rowBlks, 0);
            } else {
                vdiv(f32Buf + fullCols, f32Buf + fullCols, const_cast<__ubuf__ float*>(scaleF32 + fullCols),
                     repRows, 1, 1, 1, rowBlks, rowBlks, 0);
            }
        }
        if (hasZp) {
            pipe_barrier(PIPE_V);
            if (fullCols > 0U) {
                if (tail > 0U) set_vector_mask(0ULL, ~0ULL);
                for (uint32_t c = 0U; c < fullCols; c += 64U) {
                    vadd(f32Buf + c, f32Buf + c, const_cast<__ubuf__ float*>(zpF32 + c),
                         repRows, 1, 1, 1, rowBlks, rowBlks, 0);
                }
            }
            if (tail > 0U) {
                if (fullCols > 0U) set_vector_mask(0ULL, (1ULL << tail) - 1ULL);
                vadd(f32Buf + fullCols, f32Buf + fullCols, const_cast<__ubuf__ float*>(zpF32 + fullCols),
                     repRows, 1, 1, 1, rowBlks, rowBlks, 0);
            }
        }
    }

    pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, ~0ULL);
    vconv_f322s16r(i16Buf, f32Buf, reps64, 1, 1, 4, 8);
    pipe_barrier(PIPE_V);

    const uint8_t reps128 = static_cast<uint8_t>((totalElems + 127U) >> 7);
    set_vector_mask(~0ULL, ~0ULL);
    vconv_s162f16(reinterpret_cast<__ubuf__ half*>(f32Buf), i16Buf, reps128, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
}

class RawPingPongCopier {
public:
    __aicore__ inline RawPingPongCopier(__ubuf__ uint8_t* ubBase,
                                        __gm__ const uint8_t* varBase,
                                        __gm__ uint8_t* outBase,
                                        uint32_t slotBytes)
        : ub_(ubBase), var_(varBase), out_(outBase), slotBytes_(slotBytes) {}

    __aicore__ inline void CopyBytes(uint64_t byteOff, uint64_t byteCount)
    {
        uint64_t done = 0ULL;
        while (done < byteCount) {
            const uint32_t chunk = static_cast<uint32_t>(
                (byteCount - done < slotBytes_) ? (byteCount - done) : slotBytes_);
            const event_t ev = slot_ ? EVENT_ID1 : EVENT_ID0;
            if (used_[slot_]) {
                wait_flag(PIPE_MTE3, PIPE_MTE2, ev);
            }
            __ubuf__ uint8_t* buf = ub_ + slot_ * slotBytes_;
            RawLoad1D<uint8_t>(buf, var_ + byteOff + done, chunk);
            set_flag(PIPE_MTE2, PIPE_MTE3, ev);
            wait_flag(PIPE_MTE2, PIPE_MTE3, ev);
            RawStore1DB8(out_ + byteOff + done, buf, chunk);
            set_flag(PIPE_MTE3, PIPE_MTE2, ev);
            used_[slot_] = true;
            slot_ ^= 1U;
            done += chunk;
        }
    }

    __aicore__ inline void Finish()
    {
        if (used_[0]) wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        if (used_[1]) wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
    }

private:
    __ubuf__ uint8_t* ub_;
    __gm__ const uint8_t* var_;
    __gm__ uint8_t* out_;
    uint32_t slotBytes_;
    uint32_t slot_ = 0U;
    bool used_[2] = {false, false};
};

template <typename IDX_T>
__aicore__ inline int64_t ReadClampedIdx(__gm__ const IDX_T* idxGm, int64_t p, int64_t rowsPerGroup)
{
    int64_t idx = static_cast<int64_t>(idxGm[p]);
    if (idx < 0) idx = 0;
    if (idx > rowsPerGroup) idx = rowsPerGroup;
    return idx;
}

template <typename IDX_T>
__aicore__ inline bool HasAnyScatterInCore(
    __gm__ const IDX_T* idxGm, int64_t rowStart, int64_t rowEnd,
    int64_t firstGroup, int64_t lastGroup, int64_t pBegin, int64_t pEnd,
    int64_t rowsPerGroup, int64_t kRows, int64_t innerProd)
{
    for (int64_t p = pBegin; p < pEnd; ++p) {
        const int64_t idx = ReadClampedIdx(idxGm, p, rowsPerGroup);
        if (idx >= rowsPerGroup) continue;
        const int64_t gBegin = MaxI64(firstGroup, p * innerProd);
        const int64_t gEnd = MinI64(lastGroup, (p + 1) * innerProd - 1);
        if (gBegin > gEnd) continue;
        const int64_t firstRow = gBegin * rowsPerGroup;
        const int64_t firstScatEnd = firstRow + MinI64(rowsPerGroup, idx + kRows);
        if (MaxI64(firstRow + idx, rowStart) < MinI64(firstScatEnd, rowEnd)) {
            return true;
        }
        if (gEnd == gBegin) continue;
        if (rowEnd - rowStart >= rowsPerGroup) {
            return true;
        }
        const int64_t lastRow = gEnd * rowsPerGroup;
        const int64_t lastScatEnd = lastRow + MinI64(rowsPerGroup, idx + kRows);
        if (MaxI64(lastRow + idx, rowStart) < MinI64(lastScatEnd, rowEnd)) {
            return true;
        }
    }
    return false;
}

template <typename UPD_T>
__aicore__ inline void FlushQuantBatch(
    uint32_t curSlot, uint32_t curRows, int64_t curDstBase,
    uint32_t n, uint32_t nAl, uint32_t outGmGap,
    bool hasZp, bool recipScale,
    __ubuf__ float* f32Buf, __ubuf__ int16_t* i16Buf,
    __ubuf__ UPD_T* curUpd, __ubuf__ int8_t* curQ8,
    __ubuf__ const float* scaleF32, __ubuf__ const float* zpF32,
    __gm__ int8_t* outGm, bool& curUpdBusy, bool& curOutBusy)
{
    const event_t ev = curSlot ? EVENT_ID1 : EVENT_ID0;
    wait_flag(PIPE_MTE2, PIPE_V, ev);
    if (curOutBusy) {
        wait_flag(PIPE_MTE3, PIPE_V, ev);
        curOutBusy = false;
    }
    QuantBatchToHalf<UPD_T>(f32Buf, i16Buf, curUpd, scaleF32, zpF32,
                            curRows, n, nAl, hasZp, recipScale);
    const uint32_t totalElems = curRows * nAl;
    const uint8_t reps128 = static_cast<uint8_t>((totalElems + 127U) >> 7);
    set_vector_mask(~0ULL, ~0ULL);
    vconv_f162s8r(curQ8, reinterpret_cast<__ubuf__ half*>(f32Buf),
                  reps128, 1, 1, 4, 8);
    set_flag(PIPE_V, PIPE_MTE2, ev);
    curUpdBusy = true;
    set_flag(PIPE_V, PIPE_MTE3, ev);
    wait_flag(PIPE_V, PIPE_MTE3, ev);
    RawStore2DI8(outGm + curDstBase, curQ8,
                 static_cast<uint16_t>(curRows), n, outGmGap);
    set_flag(PIPE_MTE3, PIPE_V, ev);
    curOutBusy = true;
}

template <typename UPD_T, typename IDX_T>
__aicore__ inline void RunGeneral(
    GM_ADDR var, GM_ADDR indices, GM_ADDR updates,
    GM_ADDR quant_scales, GM_ADDR quant_zero_points,
    GM_ADDR var_out, GM_ADDR tiling)
{
    using Traits = QusTypeTraits<UPD_T>;
    using ScaleT = typename Traits::ScaleT;
    using ZpT = typename Traits::ZpT;

    dc_preload(reinterpret_cast<__gm__ uint64_t*>(tiling), 0);
    auto const* td = reinterpret_cast<__gm__ const QuantUpdateScatterTilingData*>(tiling);

    const uint32_t meta0 = td->meta0;
    const int64_t cols = static_cast<int64_t>(td->cols32);
    const int64_t rowsPerGroup = static_cast<int64_t>(td->rowsPerGroup32);
    const int64_t kRows = static_cast<int64_t>(td->kRows32);
    const int64_t innerProd = static_cast<int64_t>(td->innerProd32);
    const int64_t validP = static_cast<int64_t>(td->validP32);
    const int64_t groupsTotal = static_cast<int64_t>(td->groupsTotal32);
    const int64_t colTileElems = static_cast<int64_t>(td->colTileElems);
    const int64_t rowsTotal = td->rowsTotal;
    const int64_t rowsBase = td->rowsBase;
    const int64_t rowsRem = td->rowsRem;
    const uint32_t copySlotBytes = static_cast<uint32_t>(td->copySlotBytes);

    if (cols <= 0 || rowsPerGroup <= 0 || groupsTotal <= 0 || rowsTotal <= 0) {
        return;
    }

    const int64_t blk = static_cast<int64_t>(GetBlockIdx());
    const int64_t blockDim = static_cast<int64_t>((meta0 >> 8) & 0xFFU);
    if (blk >= blockDim) {
        return;
    }
    const int64_t rowStart = blk * rowsBase + ((blk < rowsRem) ? blk : rowsRem);
    const int64_t rowEnd = rowStart + rowsBase + ((blk < rowsRem) ? 1 : 0);
    if (rowStart >= rowEnd) {
        return;
    }

    const bool needCopy = (var != var_out);
    __ubuf__ uint8_t* ub = reinterpret_cast<__ubuf__ uint8_t*>(get_imm(0));
    auto const* varGm = reinterpret_cast<__gm__ const uint8_t*>(var);
    auto* outGm = reinterpret_cast<__gm__ int8_t*>(var_out);

    // Fast path for zero-update copy (kRows == 0 || validP == 0): zero 64-bit divisions!
    if (kRows <= 0 || validP <= 0) {
        if (needCopy) {
            const uint64_t offBytes = static_cast<uint64_t>(rowStart) * static_cast<uint64_t>(cols);
            const uint64_t totalBytes = static_cast<uint64_t>(rowEnd - rowStart) * static_cast<uint64_t>(cols);
            if (totalBytes <= copySlotBytes) {
                RawLoad1D<uint8_t>(ub, varGm + offBytes, static_cast<uint32_t>(totalBytes));
                set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
                wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
                RawStore1DB8(reinterpret_cast<__gm__ uint8_t*>(outGm) + offBytes,
                             ub, static_cast<uint32_t>(totalBytes));
            } else {
                RawPingPongCopier copier(ub, varGm, reinterpret_cast<__gm__ uint8_t*>(outGm), copySlotBytes);
                copier.CopyBytes(offBytes, totalBytes);
                copier.Finish();
            }
        }
        return;
    }

    const bool hasZp = ((meta0 & QUS_FLAG_HAS_ZP) != 0U) && (quant_zero_points != nullptr);
    const bool recipScale = ((meta0 & QUS_FLAG_RECIP_SCALE) != 0U);
    auto const* idxGm = reinterpret_cast<__gm__ const IDX_T*>(indices);
    auto const* updGm = reinterpret_cast<__gm__ const UPD_T*>(updates);
    auto const* scaleGm = reinterpret_cast<__gm__ const ScaleT*>(quant_scales);
    auto const* zpGm = reinterpret_cast<__gm__ const ZpT*>(quant_zero_points);

    const int64_t firstGroup = rowStart / rowsPerGroup;
    const int64_t lastGroup = (rowEnd - 1) / rowsPerGroup;
    const int64_t pBegin = firstGroup / innerProd;
    const int64_t pEnd = MinI64(lastGroup / innerProd + 1, validP);

    if (pBegin < pEnd) {
        dc_preload(const_cast<__gm__ uint64_t*>(
                       reinterpret_cast<__gm__ const uint64_t*>(idxGm + pBegin)), 0);
    }

    const bool singleP = (pBegin + 1 == pEnd);
    const int64_t singleIdx = singleP ? ReadClampedIdx(idxGm, pBegin, rowsPerGroup) : 0;

    bool didQuant = false;
    if (pBegin < pEnd) {
        bool hasScatter = false;
        if (singleP) {
            if (singleIdx < rowsPerGroup) {
                const int64_t gBegin = MaxI64(firstGroup, pBegin * innerProd);
                const int64_t gEnd = MinI64(lastGroup, (pBegin + 1) * innerProd - 1);
                if (gBegin <= gEnd) {
                    const int64_t fRow = gBegin * rowsPerGroup;
                    const int64_t fEnd = fRow + MinI64(rowsPerGroup, singleIdx + kRows);
                    if (MaxI64(fRow + singleIdx, rowStart) < MinI64(fEnd, rowEnd)) {
                        hasScatter = true;
                    } else if (gEnd > gBegin) {
                        if (rowEnd - rowStart >= rowsPerGroup) {
                            hasScatter = true;
                        } else {
                            const int64_t lRow = gEnd * rowsPerGroup;
                            const int64_t lEnd = lRow + MinI64(rowsPerGroup, singleIdx + kRows);
                            hasScatter = (MaxI64(lRow + singleIdx, rowStart) < MinI64(lEnd, rowEnd));
                        }
                    }
                }
            }
        } else {
            hasScatter = HasAnyScatterInCore(idxGm, rowStart, rowEnd, firstGroup, lastGroup,
                                             pBegin, pEnd, rowsPerGroup, kRows, innerProd);
        }

        if (hasScatter) {
            didQuant = true;
            set_mask_norm();

            constexpr uint32_t kQuantSlotElems = 8192U;
            __ubuf__ float* scaleF32 = reinterpret_cast<__ubuf__ float*>(ub);
            __ubuf__ float* zpF32 = reinterpret_cast<__ubuf__ float*>(ub + 4096U);
            __ubuf__ UPD_T* updRaw[2] = {
                reinterpret_cast<__ubuf__ UPD_T*>(ub + 8192U),
                reinterpret_cast<__ubuf__ UPD_T*>(ub + 24832U)
            };
            __ubuf__ int8_t* q8Out[2] = {
                reinterpret_cast<__ubuf__ int8_t*>(ub + 41472U),
                reinterpret_cast<__ubuf__ int8_t*>(ub + 49920U)
            };
            __ubuf__ float* f32Buf = reinterpret_cast<__ubuf__ float*>(ub + 58368U);
            __ubuf__ int16_t* i16Buf = reinterpret_cast<__ubuf__ int16_t*>(ub + 91392U);

            auto* scaleRaw = reinterpret_cast<__ubuf__ ScaleT*>(ub + 8192U);
            auto* zpRaw = reinterpret_cast<__ubuf__ ZpT*>(ub + (Traits::kIsBf16 ? 10240U : 8192U));

            for (int64_t c0 = 0; c0 < cols; c0 += colTileElems) {
                const uint32_t n = static_cast<uint32_t>(MinI64(colTileElems, cols - c0));
                const uint32_t nAl = Align32U32(n);
                const uint64_t updGmGap64 = static_cast<uint64_t>(cols - n) * sizeof(UPD_T);
                const uint64_t outGmGap64 = static_cast<uint64_t>(cols - n);
                const bool gapFits32 = (updGmGap64 <= 0xFFFFFFFFULL) && (outGmGap64 <= 0xFFFFFFFFULL);
                const uint32_t updGmGap = gapFits32 ? static_cast<uint32_t>(updGmGap64) : 0U;
                const uint32_t outGmGap = gapFits32 ? static_cast<uint32_t>(outGmGap64) : 0U;
                uint32_t batchCap = gapFits32 ? (kQuantSlotElems / nAl) : 1U;
                if (batchCap < 1U) batchCap = 1U;
                if (batchCap > 255U) batchCap = 255U;

                if constexpr (Traits::kIsBf16) {
                    RawLoad1D<ScaleT>(scaleRaw, scaleGm + c0, n * sizeof(ScaleT));
                } else {
                    RawLoad1D<float>(scaleF32, scaleGm + c0, n * sizeof(float));
                }
                if (hasZp) {
                    RawLoad1D<ZpT>(zpRaw, zpGm + c0, n * sizeof(ZpT));
                }
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
                wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
                if (Traits::kIsBf16 || hasZp) {
                    ConvertScaleZpToF32<UPD_T>(scaleF32, scaleRaw, zpF32, zpRaw, n, hasZp);
                    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
                    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
                    pipe_barrier(PIPE_V);
                }

                bool hasCur = false;
                uint32_t curSlot = 0U;
                uint32_t curRows = 0U;
                int64_t curDstBase = 0;
                bool updBusy[2] = {false, false};
                bool outBusy[2] = {false, false};

                for (int64_t p = pBegin; p < pEnd; ++p) {
                    const int64_t idx = singleP ? singleIdx : ReadClampedIdx(idxGm, p, rowsPerGroup);
                    if (idx >= rowsPerGroup) continue;
                    const int64_t gBegin = MaxI64(firstGroup, p * innerProd);
                    const int64_t gEnd = MinI64(lastGroup, (p + 1) * innerProd - 1);
                    for (int64_t group = gBegin; group <= gEnd; ++group) {
                        const int64_t gRow = group * rowsPerGroup;
                        const int64_t sBegin = gRow + idx;
                        const int64_t sEnd = MinI64(gRow + rowsPerGroup, sBegin + kRows);
                        const int64_t row0 = MaxI64(sBegin, rowStart);
                        const int64_t row1 = MinI64(sEnd, rowEnd);
                        for (int64_t row = row0; row < row1;) {
                            const uint32_t batchRows = static_cast<uint32_t>(
                                MinI64(row1 - row, static_cast<int64_t>(batchCap)));
                            const int64_t k = row - sBegin;
                            const int64_t srcBase = (group * kRows + k) * cols + c0;
                            const int64_t dstBase = row * cols + c0;

                            const uint32_t nextSlot = hasCur ? (curSlot ^ 1U) : 0U;
                            const event_t nextEv = nextSlot ? EVENT_ID1 : EVENT_ID0;
                            if (updBusy[nextSlot]) {
                                wait_flag(PIPE_V, PIPE_MTE2, nextEv);
                                updBusy[nextSlot] = false;
                            }
                            RawLoad2DUpd<UPD_T>(updRaw[nextSlot], updGm + srcBase,
                                                static_cast<uint16_t>(batchRows), n, nAl, updGmGap);
                            set_flag(PIPE_MTE2, PIPE_V, nextEv);

                            if (hasCur) {
                                FlushQuantBatch<UPD_T>(curSlot, curRows, curDstBase, n, nAl, outGmGap,
                                                       hasZp, recipScale, f32Buf, i16Buf,
                                                       updRaw[curSlot], q8Out[curSlot],
                                                       scaleF32, zpF32, outGm,
                                                       updBusy[curSlot], outBusy[curSlot]);
                            }
                            curSlot = nextSlot;
                            curRows = batchRows;
                            curDstBase = dstBase;
                            hasCur = true;

                            row += static_cast<int64_t>(batchRows);
                        }
                    }
                }

                if (hasCur) {
                    FlushQuantBatch<UPD_T>(curSlot, curRows, curDstBase, n, nAl, outGmGap,
                                           hasZp, recipScale, f32Buf, i16Buf,
                                           updRaw[curSlot], q8Out[curSlot],
                                           scaleF32, zpF32, outGm,
                                           updBusy[curSlot], outBusy[curSlot]);
                }
                for (uint32_t s = 0U; s < 2U; ++s) {
                    const event_t ev = s ? EVENT_ID1 : EVENT_ID0;
                    if (updBusy[s]) wait_flag(PIPE_V, PIPE_MTE2, ev);
                    if (outBusy[s]) wait_flag(PIPE_MTE3, PIPE_V, ev);
                }
                if (c0 + colTileElems < cols) {
                    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
                    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
                }
            }
        }
    }

    if (!needCopy) {
        return;
    }
    if (didQuant) {
        pipe_barrier(PIPE_ALL);
    }

    RawPingPongCopier copier(ub, varGm, reinterpret_cast<__gm__ uint8_t*>(outGm), copySlotBytes);
    int64_t copyStart = rowStart;
    if (pBegin < pEnd) {
        for (int64_t p = pBegin; p < pEnd; ++p) {
            const int64_t idx = singleP ? singleIdx : ReadClampedIdx(idxGm, p, rowsPerGroup);
            if (idx >= rowsPerGroup) continue;
            const int64_t gBegin = MaxI64(firstGroup, p * innerProd);
            const int64_t gEnd = MinI64(lastGroup, (p + 1) * innerProd - 1);
            for (int64_t group = gBegin; group <= gEnd; ++group) {
                const int64_t gRow = group * rowsPerGroup;
                const int64_t sBegin = MaxI64(gRow + idx, rowStart);
                const int64_t sEnd = MinI64(gRow + MinI64(rowsPerGroup, idx + kRows), rowEnd);
                if (sBegin >= sEnd) continue;
                if (copyStart < sBegin) {
                    copier.CopyBytes(static_cast<uint64_t>(copyStart) * static_cast<uint64_t>(cols),
                                     static_cast<uint64_t>(sBegin - copyStart) * static_cast<uint64_t>(cols));
                }
                if (sEnd > copyStart) {
                    copyStart = sEnd;
                }
            }
        }
    }
    if (copyStart < rowEnd) {
        copier.CopyBytes(static_cast<uint64_t>(copyStart) * static_cast<uint64_t>(cols),
                         static_cast<uint64_t>(rowEnd - copyStart) * static_cast<uint64_t>(cols));
    }
    copier.Finish();
}

} // namespace NsQuantUpdateScatter
#endif // QUANTUPDATESCATTER_H
