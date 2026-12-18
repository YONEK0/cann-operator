/*!
 * \file confusion_transpose_d.h
 * \brief Pure bare-CCE AIV-only engines for ConfusionTransposeD (Ascend 910B / DAV_2201).
 *        V4: 100% Pure-Leaf (zero non-tail calls), razor-slim _1 & _2 leaves,
 *            no ResetVecMask tail stall in _2, 2D TiledM RunPlaneGatherTiledM (slays M>4095 & unaligned BERT!),
 *            zero-division 4D-8D matrix plane odometer, and multi-plane coalesced RunGeneralContig!
 */

#ifndef CONFUSIONTRANSPOSED_H
#define CONFUSIONTRANSPOSED_H

#define K_MAX_SHAPE_DIM 0
#include "kernel_operator.h"
#include "confusion_transpose_d_tiling_data.h"
#include "confusion_transpose_d_tiling_key.h"

namespace NsConfusionTransposeD {

using namespace AscendC;

constexpr uint32_t UB_TOTAL_BYTES  = 196608U;
constexpr uint32_t UB_MASK0_OFFSET = 196096U; // 256B disjoint mask buffer 0
constexpr uint32_t UB_MASK1_OFFSET = 196352U; // 256B disjoint mask buffer 1

// ============================================================================
// Basic integer helpers
// ============================================================================
__aicore__ inline uint32_t MinU32(uint32_t a, uint32_t b) { return a < b ? a : b; }
__aicore__ inline uint64_t MinU64(uint64_t a, uint64_t b) { return a < b ? a : b; }
__aicore__ inline uint32_t AlignUpU32(uint32_t x, uint32_t a) { return ((x + a - 1U) / a) * a; }

__aicore__ inline void CoreRangeU32(uint32_t total, uint32_t core, uint32_t cores,
                                    uint32_t& begin, uint32_t& end)
{
    const uint32_t q = total / cores;
    const uint32_t r = total % cores;
    begin = core * q + (core < r ? core : r);
    end = begin + q + (core < r ? 1U : 0U);
}

__aicore__ inline void CoreRangeU64(uint64_t total, uint64_t core, uint64_t cores,
                                    uint64_t& begin, uint64_t& end)
{
    const uint64_t q = total / cores;
    const uint64_t r = total % cores;
    begin = core * q + (core < r ? core : r);
    end = begin + q + (core < r ? 1ULL : 0ULL);
}

__aicore__ inline void PreloadTiling0(__gm__ const ConfusionTransposeDTilingData* td)
{
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(const_cast<__gm__ ConfusionTransposeDTilingData*>(td)), 0);
}

// ============================================================================
// Raw DAV_2201 DMA Primitives (100% inline — ZERO non-tail bl calls!)
// ============================================================================
template <uint32_t MinAlign = 1U>
__aicore__ inline void RawLoad1D(__ubuf__ uint8_t* dst, __gm__ const uint8_t* src, uint32_t bytes)
{
    const uint64_t mask = reinterpret_cast<uint64_t>(dst) | reinterpret_cast<uint64_t>(src) | bytes;
    if ((mask & 31ULL) == 0ULL && (bytes >> 5) <= 65535U) {
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(dst),
                        const_cast<__gm__ void*>(reinterpret_cast<__gm__ const void*>(src)),
                        0, 1, static_cast<uint16_t>(bytes >> 5), 0, 0);
    } else if constexpr (MinAlign >= 4U) {
        if (__builtin_expect((mask & 3ULL) == 0ULL, 1)) {
            copy_gm_to_ubuf_align_b32(reinterpret_cast<__ubuf__ uint32_t*>(dst),
                                      const_cast<__gm__ uint32_t*>(reinterpret_cast<__gm__ const uint32_t*>(src)),
                                      0, 1, bytes, 0, 0, 0U, 0U);
        } else {
            copy_gm_to_ubuf_align_b8(dst, const_cast<__gm__ uint8_t*>(src), 0, 1, bytes, 0, 0, 0U, 0U);
        }
    } else if constexpr (MinAlign == 2U) {
        if ((mask & 3ULL) == 0ULL) {
            copy_gm_to_ubuf_align_b32(reinterpret_cast<__ubuf__ uint32_t*>(dst),
                                      const_cast<__gm__ uint32_t*>(reinterpret_cast<__gm__ const uint32_t*>(src)),
                                      0, 1, bytes, 0, 0, 0U, 0U);
        } else if (__builtin_expect((mask & 1ULL) == 0ULL, 1)) {
            copy_gm_to_ubuf_align_b16(reinterpret_cast<__ubuf__ uint16_t*>(dst),
                                      const_cast<__gm__ uint16_t*>(reinterpret_cast<__gm__ const uint16_t*>(src)),
                                      0, 1, bytes, 0, 0, 0U, 0U);
        } else {
            copy_gm_to_ubuf_align_b8(dst, const_cast<__gm__ uint8_t*>(src), 0, 1, bytes, 0, 0, 0U, 0U);
        }
    } else {
        if ((mask & 3ULL) == 0ULL) {
            copy_gm_to_ubuf_align_b32(reinterpret_cast<__ubuf__ uint32_t*>(dst),
                                      const_cast<__gm__ uint32_t*>(reinterpret_cast<__gm__ const uint32_t*>(src)),
                                      0, 1, bytes, 0, 0, 0U, 0U);
        } else if ((mask & 1ULL) == 0ULL) {
            copy_gm_to_ubuf_align_b16(reinterpret_cast<__ubuf__ uint16_t*>(dst),
                                      const_cast<__gm__ uint16_t*>(reinterpret_cast<__gm__ const uint16_t*>(src)),
                                      0, 1, bytes, 0, 0, 0U, 0U);
        } else {
            copy_gm_to_ubuf_align_b8(dst, const_cast<__gm__ uint8_t*>(src), 0, 1, bytes, 0, 0, 0U, 0U);
        }
    }
}

template <uint32_t MinAlign = 1U>
__aicore__ inline void RawStore1D(__gm__ uint8_t* dst, __ubuf__ const uint8_t* src, uint32_t bytes)
{
    const uint64_t mask = reinterpret_cast<uint64_t>(dst) | reinterpret_cast<uint64_t>(src) | bytes;
    if ((mask & 31ULL) == 0ULL && (bytes >> 5) <= 65535U) {
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(dst),
                        const_cast<__ubuf__ void*>(reinterpret_cast<__ubuf__ const void*>(src)),
                        0, 1, static_cast<uint16_t>(bytes >> 5), 0, 0);
    } else if constexpr (MinAlign >= 4U) {
        if (__builtin_expect((mask & 3ULL) == 0ULL, 1)) {
            copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ uint32_t*>(dst),
                                      const_cast<__ubuf__ uint32_t*>(reinterpret_cast<__ubuf__ const uint32_t*>(src)),
                                      0, 1, bytes, 0, 0, 0U, 0U);
        } else {
            copy_ubuf_to_gm_align_b8(dst, const_cast<__ubuf__ uint8_t*>(src), 0, 1, bytes, 0, 0, 0U, 0U);
        }
    } else if constexpr (MinAlign == 2U) {
        if ((mask & 3ULL) == 0ULL) {
            copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ uint32_t*>(dst),
                                      const_cast<__ubuf__ uint32_t*>(reinterpret_cast<__ubuf__ const uint32_t*>(src)),
                                      0, 1, bytes, 0, 0, 0U, 0U);
        } else if (__builtin_expect((mask & 1ULL) == 0ULL, 1)) {
            copy_ubuf_to_gm_align_b16(reinterpret_cast<__gm__ uint16_t*>(dst),
                                      const_cast<__ubuf__ uint16_t*>(reinterpret_cast<__ubuf__ const uint16_t*>(src)),
                                      0, 1, bytes, 0, 0, 0U, 0U);
        } else {
            copy_ubuf_to_gm_align_b8(dst, const_cast<__ubuf__ uint8_t*>(src), 0, 1, bytes, 0, 0, 0U, 0U);
        }
    } else {
        if ((mask & 3ULL) == 0ULL) {
            copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ uint32_t*>(dst),
                                      const_cast<__ubuf__ uint32_t*>(reinterpret_cast<__ubuf__ const uint32_t*>(src)),
                                      0, 1, bytes, 0, 0, 0U, 0U);
        } else if ((mask & 1ULL) == 0ULL) {
            copy_ubuf_to_gm_align_b16(reinterpret_cast<__gm__ uint16_t*>(dst),
                                      const_cast<__ubuf__ uint16_t*>(reinterpret_cast<__ubuf__ const uint16_t*>(src)),
                                      0, 1, bytes, 0, 0, 0U, 0U);
        } else {
            copy_ubuf_to_gm_align_b8(dst, const_cast<__ubuf__ uint8_t*>(src), 0, 1, bytes, 0, 0, 0U, 0U);
        }
    }
}

template <uint32_t MinAlign = 1U>
__aicore__ inline void RawLoad2D(__ubuf__ uint8_t* dst, __gm__ const uint8_t* src,
                                 uint32_t rows, uint32_t rowBytes,
                                 uint64_t gmRowStrideBytes, uint32_t ubPitchBytes)
{
    const uint32_t alignedRow = AlignUpU32(rowBytes, 32U);
    const uint32_t ubGapBlks = (ubPitchBytes - alignedRow) >> 5;
    if (rows == 1U) {
        RawLoad1D<MinAlign>(dst, src, rowBytes);
        return;
    }
    const uint64_t gmGap64 = gmRowStrideBytes - static_cast<uint64_t>(rowBytes);
    if (gmGap64 == 0ULL && ubGapBlks == 0U && (rowBytes & 31U) == 0U) {
        const uint64_t tot = static_cast<uint64_t>(rows) * rowBytes;
        if (tot <= 0xFFFFFFFFULL) {
            RawLoad1D<MinAlign>(dst, src, static_cast<uint32_t>(tot));
            return;
        }
    }
    if (__builtin_expect(gmGap64 <= 0xFFFFFFFFULL && rows <= 4095U, 1)) {
        const uint32_t gmGap = static_cast<uint32_t>(gmGap64);
        const uint64_t mask = reinterpret_cast<uint64_t>(dst) | reinterpret_cast<uint64_t>(src) |
                              rowBytes | gmGap;
        if ((mask & 31ULL) == 0ULL && (rowBytes >> 5) <= 65535U &&
            (gmGap >> 5) <= 65535U && ubGapBlks <= 65535U) {
            copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(dst),
                            const_cast<__gm__ void*>(reinterpret_cast<__gm__ const void*>(src)),
                            0, static_cast<uint16_t>(rows), static_cast<uint16_t>(rowBytes >> 5),
                            static_cast<uint16_t>(gmGap >> 5), static_cast<uint16_t>(ubGapBlks));
        } else if constexpr (MinAlign >= 4U) {
            if (__builtin_expect((mask & 3ULL) == 0ULL, 1)) {
                copy_gm_to_ubuf_align_b32(reinterpret_cast<__ubuf__ uint32_t*>(dst),
                                          const_cast<__gm__ uint32_t*>(reinterpret_cast<__gm__ const uint32_t*>(src)),
                                          0, static_cast<uint16_t>(rows), rowBytes, 0, 0, gmGap, ubGapBlks);
            } else {
                copy_gm_to_ubuf_align_b8(dst, const_cast<__gm__ uint8_t*>(src),
                                         0, static_cast<uint16_t>(rows), rowBytes, 0, 0, gmGap, ubGapBlks);
            }
        } else if constexpr (MinAlign == 2U) {
            if ((mask & 3ULL) == 0ULL) {
                copy_gm_to_ubuf_align_b32(reinterpret_cast<__ubuf__ uint32_t*>(dst),
                                          const_cast<__gm__ uint32_t*>(reinterpret_cast<__gm__ const uint32_t*>(src)),
                                          0, static_cast<uint16_t>(rows), rowBytes, 0, 0, gmGap, ubGapBlks);
            } else if (__builtin_expect((mask & 1ULL) == 0ULL, 1)) {
                copy_gm_to_ubuf_align_b16(reinterpret_cast<__ubuf__ uint16_t*>(dst),
                                          const_cast<__gm__ uint16_t*>(reinterpret_cast<__gm__ const uint16_t*>(src)),
                                          0, static_cast<uint16_t>(rows), rowBytes, 0, 0, gmGap, ubGapBlks);
            } else {
                copy_gm_to_ubuf_align_b8(dst, const_cast<__gm__ uint8_t*>(src),
                                         0, static_cast<uint16_t>(rows), rowBytes, 0, 0, gmGap, ubGapBlks);
            }
        } else {
            if ((mask & 3ULL) == 0ULL) {
                copy_gm_to_ubuf_align_b32(reinterpret_cast<__ubuf__ uint32_t*>(dst),
                                          const_cast<__gm__ uint32_t*>(reinterpret_cast<__gm__ const uint32_t*>(src)),
                                          0, static_cast<uint16_t>(rows), rowBytes, 0, 0, gmGap, ubGapBlks);
            } else if ((mask & 1ULL) == 0ULL) {
                copy_gm_to_ubuf_align_b16(reinterpret_cast<__ubuf__ uint16_t*>(dst),
                                          const_cast<__gm__ uint16_t*>(reinterpret_cast<__gm__ const uint16_t*>(src)),
                                          0, static_cast<uint16_t>(rows), rowBytes, 0, 0, gmGap, ubGapBlks);
            } else {
                copy_gm_to_ubuf_align_b8(dst, const_cast<__gm__ uint8_t*>(src),
                                         0, static_cast<uint16_t>(rows), rowBytes, 0, 0, gmGap, ubGapBlks);
            }
        }
        return;
    }
    for (uint32_t r = 0U; r < rows; ++r) {
        RawLoad1D<MinAlign>(dst + static_cast<uint64_t>(r) * ubPitchBytes,
                            src + static_cast<uint64_t>(r) * gmRowStrideBytes, rowBytes);
    }
}

template <uint32_t MinAlign = 1U>
__aicore__ inline void RawStore2D(__gm__ uint8_t* dst, __ubuf__ const uint8_t* src,
                                  uint32_t rows, uint32_t rowBytes,
                                  uint64_t gmRowStrideBytes, uint32_t ubPitchBytes)
{
    const uint32_t alignedRow = AlignUpU32(rowBytes, 32U);
    const uint32_t ubGapBlks = (ubPitchBytes - alignedRow) >> 5;
    if (rows == 1U) {
        RawStore1D<MinAlign>(dst, src, rowBytes);
        return;
    }
    const uint64_t gmGap64 = gmRowStrideBytes - static_cast<uint64_t>(rowBytes);
    if (gmGap64 == 0ULL && ubGapBlks == 0U && (rowBytes & 31U) == 0U) {
        const uint64_t tot = static_cast<uint64_t>(rows) * rowBytes;
        if (tot <= 0xFFFFFFFFULL) {
            RawStore1D<MinAlign>(dst, src, static_cast<uint32_t>(tot));
            return;
        }
    }
    if (__builtin_expect(gmGap64 <= 0xFFFFFFFFULL && rows <= 4095U, 1)) {
        const uint32_t gmGap = static_cast<uint32_t>(gmGap64);
        const uint64_t mask = reinterpret_cast<uint64_t>(dst) | reinterpret_cast<uint64_t>(src) |
                              rowBytes | gmGap;
        if ((mask & 31ULL) == 0ULL && (rowBytes >> 5) <= 65535U &&
            ubGapBlks <= 65535U && (gmGap >> 5) <= 65535U) {
            copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(dst),
                            const_cast<__ubuf__ void*>(reinterpret_cast<__ubuf__ const void*>(src)),
                            0, static_cast<uint16_t>(rows), static_cast<uint16_t>(rowBytes >> 5),
                            static_cast<uint16_t>(ubGapBlks), static_cast<uint16_t>(gmGap >> 5));
        } else if constexpr (MinAlign >= 4U) {
            if (__builtin_expect((mask & 3ULL) == 0ULL, 1)) {
                copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ uint32_t*>(dst),
                                          const_cast<__ubuf__ uint32_t*>(reinterpret_cast<__ubuf__ const uint32_t*>(src)),
                                          0, static_cast<uint16_t>(rows), rowBytes, 0, 0, ubGapBlks, gmGap);
            } else {
                copy_ubuf_to_gm_align_b8(dst, const_cast<__ubuf__ uint8_t*>(src),
                                         0, static_cast<uint16_t>(rows), rowBytes, 0, 0, ubGapBlks, gmGap);
            }
        } else if constexpr (MinAlign == 2U) {
            if ((mask & 3ULL) == 0ULL) {
                copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ uint32_t*>(dst),
                                          const_cast<__ubuf__ uint32_t*>(reinterpret_cast<__ubuf__ const uint32_t*>(src)),
                                          0, static_cast<uint16_t>(rows), rowBytes, 0, 0, ubGapBlks, gmGap);
            } else if (__builtin_expect((mask & 1ULL) == 0ULL, 1)) {
                copy_ubuf_to_gm_align_b16(reinterpret_cast<__gm__ uint16_t*>(dst),
                                          const_cast<__ubuf__ uint16_t*>(reinterpret_cast<__ubuf__ const uint16_t*>(src)),
                                          0, static_cast<uint16_t>(rows), rowBytes, 0, 0, ubGapBlks, gmGap);
            } else {
                copy_ubuf_to_gm_align_b8(dst, const_cast<__ubuf__ uint8_t*>(src),
                                         0, static_cast<uint16_t>(rows), rowBytes, 0, 0, ubGapBlks, gmGap);
            }
        } else {
            if ((mask & 3ULL) == 0ULL) {
                copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ uint32_t*>(dst),
                                          const_cast<__ubuf__ uint32_t*>(reinterpret_cast<__ubuf__ const uint32_t*>(src)),
                                          0, static_cast<uint16_t>(rows), rowBytes, 0, 0, ubGapBlks, gmGap);
            } else if ((mask & 1ULL) == 0ULL) {
                copy_ubuf_to_gm_align_b16(reinterpret_cast<__gm__ uint16_t*>(dst),
                                          const_cast<__ubuf__ uint16_t*>(reinterpret_cast<__ubuf__ const uint16_t*>(src)),
                                          0, static_cast<uint16_t>(rows), rowBytes, 0, 0, ubGapBlks, gmGap);
            } else {
                copy_ubuf_to_gm_align_b8(dst, const_cast<__ubuf__ uint8_t*>(src),
                                         0, static_cast<uint16_t>(rows), rowBytes, 0, 0, ubGapBlks, gmGap);
            }
        }
        return;
    }
    for (uint32_t r = 0U; r < rows; ++r) {
        RawStore1D<MinAlign>(dst + static_cast<uint64_t>(r) * gmRowStrideBytes,
                             src + static_cast<uint64_t>(r) * ubPitchBytes, rowBytes);
    }
}

// ============================================================================
// Raw Vector Primitives (vadds, vgather, vconv, vreducev2)
// ============================================================================
__aicore__ inline void VecAddsI32(__ubuf__ int32_t* dst, __ubuf__ int32_t* src, int32_t sc, uint32_t n)
{
    set_mask_norm();
    uint32_t off = 0U;
    while (n - off >= 64U) {
        uint32_t reps = (n - off) >> 6;
        if (reps > 255U) reps = 255U;
        set_vector_mask(0, ~uint64_t(0));
        vadds(dst + off, src + off, sc, static_cast<uint8_t>(reps), 1, 1, 8, 8);
        off += reps << 6;
    }
    const uint32_t rem = n - off;
    if (rem > 0U) {
        set_vector_mask(0, (uint64_t(1) << rem) - 1ULL);
        vadds(dst + off, src + off, sc, 1, 1, 1, 8, 8);
    }
}

__aicore__ inline void VecGatherU32(__ubuf__ uint32_t* dst, uint32_t baseAddr,
                                    __ubuf__ uint32_t* idx, uint32_t n)
{
    set_mask_norm();
    uint32_t off = 0U;
    while (n - off >= 64U) {
        uint32_t reps = (n - off) >> 6;
        if (reps > 255U) reps = 255U;
        set_vector_mask(0, ~uint64_t(0));
        vgather(dst + off, idx + off, baseAddr, 8U, static_cast<uint8_t>(reps));
        off += reps << 6;
    }
    const uint32_t rem = n - off;
    if (rem > 0U) {
        set_vector_mask(0, (uint64_t(1) << rem) - 1ULL);
        vgather(dst + off, idx + off, baseAddr, 8U, 1);
    }
}

__aicore__ inline void VecGatherB16(__ubuf__ uint16_t* dst, uint32_t baseAddr,
                                    __ubuf__ uint32_t* idx, uint32_t n)
{
    set_mask_norm();
    uint32_t off = 0U;
    while (n - off >= 128U) {
        uint32_t reps = (n - off) >> 7;
        if (reps > 255U) reps = 255U;
        set_vector_mask(~uint64_t(0), ~uint64_t(0));
        vgather(dst + off, idx + off, baseAddr, 8U, static_cast<uint8_t>(reps));
        off += reps << 7;
    }
    const uint32_t rem = n - off;
    if (rem > 0U) {
        if (rem >= 64U) {
            const uint64_t hi = (rem == 128U) ? ~uint64_t(0) : ((uint64_t(1) << (rem - 64U)) - 1ULL);
            set_vector_mask(hi, ~uint64_t(0));
        } else {
            set_vector_mask(0, (uint64_t(1) << rem) - 1ULL);
        }
        vgather(dst + off, idx + off, baseAddr, 8U, 1);
    }
}

__aicore__ inline void TinyGatherU32(__ubuf__ uint32_t* dst, uint32_t baseAddr,
                                     __ubuf__ uint32_t* idx, uint32_t n)
{
    set_mask_norm();
    const uint32_t reps = n >> 6;
    const uint32_t off = reps << 6;
    if (reps > 0U) {
        set_vector_mask(0, ~uint64_t(0));
        vgather(dst, idx, baseAddr, 8U, static_cast<uint8_t>(reps));
    }
    const uint32_t rem = n - off;
    if (rem > 0U) {
        set_vector_mask(0, (uint64_t(1) << rem) - 1ULL);
        vgather(dst + off, idx + off, baseAddr, 8U, 1);
    }
}

__aicore__ inline void TinyGatherB16(__ubuf__ uint16_t* dst, uint32_t baseAddr,
                                     __ubuf__ uint32_t* idx, uint32_t n)
{
    set_mask_norm();
    const uint32_t reps = n >> 7;
    const uint32_t off = reps << 7;
    if (reps > 0U) {
        set_vector_mask(~uint64_t(0), ~uint64_t(0));
        vgather(dst, idx, baseAddr, 8U, static_cast<uint8_t>(reps));
    }
    const uint32_t rem = n - off;
    if (rem > 0U) {
        if (rem >= 64U) {
            set_vector_mask((uint64_t(1) << (rem - 64U)) - 1ULL, ~uint64_t(0));
        } else {
            set_vector_mask(0, (uint64_t(1) << rem) - 1ULL);
        }
        vgather(dst + off, idx + off, baseAddr, 8U, 1);
    }
}

__aicore__ inline void ConvS8ToF16(__ubuf__ half* dst, __ubuf__ int8_t* src, uint32_t n)
{
    const uint32_t n128 = AlignUpU32(n, 128U);
    set_mask_norm();
    set_vector_mask(~uint64_t(0), ~uint64_t(0));
    uint32_t off = 0U;
    while (off < n128) {
        uint32_t reps = (n128 - off) >> 7;
        if (reps > 255U) reps = 255U;
        vconv_s82f16(dst + off, src + off, static_cast<uint8_t>(reps), 1, 1, 8, 4);
        off += reps << 7;
    }
}

__aicore__ inline void ConvF16ToS8(__ubuf__ int8_t* dst, __ubuf__ half* src, uint32_t n)
{
    const uint32_t n128 = AlignUpU32(n, 128U);
    set_mask_norm();
    set_vector_mask(~uint64_t(0), ~uint64_t(0));
    uint32_t off = 0U;
    while (off < n128) {
        uint32_t reps = (n128 - off) >> 7;
        if (reps > 255U) reps = 255U;
        vconv_f162s8r(dst + off, src + off, static_cast<uint8_t>(reps), 1, 1, 4, 8);
        off += reps << 7;
    }
}

__aicore__ inline void ResetVecMask()
{
    set_mask_norm();
    set_vector_mask(~uint64_t(0), ~uint64_t(0));
}

__aicore__ inline void DoubleRowsI32(__ubuf__ int32_t* buf, uint32_t rowAl, uint32_t numRows, int32_t rowStep)
{
    uint32_t done = 1U;
    while (done < numRows) {
        const uint32_t add = MinU32(done, numRows - done);
        VecAddsI32(buf + done * rowAl, buf, static_cast<int32_t>(done) * rowStep, add * rowAl);
        pipe_barrier(PIPE_V);
        done += add;
    }
}

__aicore__ inline void FillArithU32(__ubuf__ uint32_t* dst, uint32_t len, uint32_t step)
{
    auto* dst64 = reinterpret_cast<__ubuf__ uint64_t*>(dst);
    const uint32_t s2 = step + step;
    const uint32_t s3 = s2 + step;
    const uint32_t s4 = s2 + s2;
    const uint32_t s5 = s4 + step;
    const uint32_t s6 = s4 + s2;
    const uint32_t s7 = s4 + s3;
    dst64[0] = (static_cast<uint64_t>(step) << 32);
    dst64[1] = static_cast<uint64_t>(s2) | (static_cast<uint64_t>(s3) << 32);
    dst64[2] = static_cast<uint64_t>(s4) | (static_cast<uint64_t>(s5) << 32);
    dst64[3] = static_cast<uint64_t>(s6) | (static_cast<uint64_t>(s7) << 32);
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    if (len > 8U) {
        const uint32_t chunks = (len + 7U) >> 3;
        DoubleRowsI32(reinterpret_cast<__ubuf__ int32_t*>(dst), 8U, chunks, static_cast<int32_t>(step << 3));
    }
}

__aicore__ inline void BuildBitMask(__ubuf__ uint32_t* maskBuf, uint32_t rowLen, uint32_t rowAl)
{
    const uint32_t nWords = (rowAl + 31U) >> 5;
    const uint32_t nWordsAl = AlignUpU32(nWords, 8U);
    auto* m64 = reinterpret_cast<__ubuf__ uint64_t*>(maskBuf);
    for (uint32_t w = 0U; w < nWordsAl; w += 2U) {
        const uint32_t b0 = w << 5;
        const uint32_t w0 = (b0 + 32U <= rowLen) ? 0xFFFFFFFFU
                          : ((b0 < rowLen) ? ((1U << (rowLen - b0)) - 1U) : 0U);
        const uint32_t b1 = (w + 1U) << 5;
        const uint32_t w1 = (b1 + 32U <= rowLen) ? 0xFFFFFFFFU
                          : ((b1 < rowLen) ? ((1U << (rowLen - b1)) - 1U) : 0U);
        m64[w >> 1] = static_cast<uint64_t>(w0) | (static_cast<uint64_t>(w1) << 32);
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
}

__aicore__ inline void BuildBitMaskRepB16(__ubuf__ uint32_t* maskBuf, uint32_t rowLenEl, uint32_t rowAlEl)
{
    auto* m64 = reinterpret_cast<__ubuf__ uint64_t*>(maskBuf);
    if (rowAlEl == 16U) {
        const uint64_t m = (1ULL << rowLenEl) - 1ULL;
        const uint64_t r = m * 0x0001000100010001ULL;
        m64[0] = r;
        m64[1] = r;
        set_flag(PIPE_S, PIPE_V, EVENT_ID2);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID2);
    } else if (rowAlEl == 32U) {
        const uint64_t m = (1ULL << rowLenEl) - 1ULL;
        const uint64_t r = m | (m << 32);
        m64[0] = r;
        m64[1] = r;
        set_flag(PIPE_S, PIPE_V, EVENT_ID2);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID2);
    } else if (rowAlEl == 64U) {
        const uint64_t m = (1ULL << rowLenEl) - 1ULL;
        m64[0] = m;
        m64[1] = m;
        set_flag(PIPE_S, PIPE_V, EVENT_ID2);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID2);
    } else if (rowAlEl == 128U) {
        m64[0] = (rowLenEl >= 64U) ? ~0ULL : ((1ULL << rowLenEl) - 1ULL);
        m64[1] = (rowLenEl > 64U) ? ((1ULL << (rowLenEl - 64U)) - 1ULL) : 0ULL;
        set_flag(PIPE_S, PIPE_V, EVENT_ID2);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID2);
    } else {
        BuildBitMask(maskBuf, rowLenEl, rowAlEl);
    }
}

__aicore__ inline void BuildBitMaskRepB32(__ubuf__ uint32_t* maskBuf, uint32_t rowLenEl, uint32_t rowAlEl)
{
    auto* m64 = reinterpret_cast<__ubuf__ uint64_t*>(maskBuf);
    if (rowAlEl == 8U) {
        const uint64_t m = (1ULL << rowLenEl) - 1ULL;
        m64[0] = m * 0x0101010101010101ULL;
        m64[1] = 0ULL;
        set_flag(PIPE_S, PIPE_V, EVENT_ID2);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID2);
    } else if (rowAlEl == 16U) {
        const uint64_t m = (1ULL << rowLenEl) - 1ULL;
        m64[0] = m * 0x0001000100010001ULL;
        m64[1] = 0ULL;
        set_flag(PIPE_S, PIPE_V, EVENT_ID2);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID2);
    } else if (rowAlEl == 32U) {
        const uint64_t m = (1ULL << rowLenEl) - 1ULL;
        m64[0] = m | (m << 32);
        m64[1] = 0ULL;
        set_flag(PIPE_S, PIPE_V, EVENT_ID2);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID2);
    } else if (rowAlEl == 64U) {
        m64[0] = (1ULL << rowLenEl) - 1ULL;
        m64[1] = 0ULL;
        set_flag(PIPE_S, PIPE_V, EVENT_ID2);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID2);
    } else {
        BuildBitMask(maskBuf, rowLenEl, rowAlEl);
    }
}

__aicore__ inline void FastPackB16(__ubuf__ uint16_t* dst, __ubuf__ uint16_t* src,
                                   __ubuf__ uint16_t* maskBuf, uint32_t numRows,
                                   uint32_t rowLenEl, uint32_t rowAlEl)
{
    if (rowAlEl == 16U || rowAlEl == 32U || rowAlEl == 64U || rowAlEl == 128U) {
        const uint32_t k = 128U / rowAlEl;
        const uint32_t batchRows = ((numRows % k) == 0U) ? numRows : (numRows & ~15U);
        if (batchRows > 0U) {
            set_mask_norm();
            set_vector_mask(~uint64_t(0), ~uint64_t(0));
            vreducev2(dst, src, maskBuf, static_cast<uint16_t>(batchRows / k), 1U, 0U, 8U, 0U);
        }
        const uint32_t rem = numRows - batchRows;
        if (rem > 0U) {
            if (batchRows > 0U) pipe_barrier(PIPE_V);
            set_mask_count();
            set_vector_mask(0, static_cast<uint64_t>(rowAlEl));
            vreducev2(dst + batchRows * rowLenEl, src + batchRows * rowAlEl, maskBuf,
                      static_cast<uint16_t>(rem), 1U, 0U, static_cast<uint16_t>(rowAlEl >> 4), 0U);
        }
    } else {
        set_mask_count();
        set_vector_mask(0, static_cast<uint64_t>(rowAlEl));
        vreducev2(dst, src, maskBuf, static_cast<uint16_t>(numRows), 1U, 0U,
                  static_cast<uint16_t>(rowAlEl >> 4), 0U);
    }
}

__aicore__ inline void FastPackB32(__ubuf__ uint32_t* dst, __ubuf__ uint32_t* src,
                                   __ubuf__ uint32_t* maskBuf, uint32_t numRows,
                                   uint32_t rowLenEl, uint32_t rowAlEl)
{
    if (rowAlEl == 8U || rowAlEl == 16U || rowAlEl == 32U || rowAlEl == 64U) {
        const uint32_t k = 64U / rowAlEl;
        const uint32_t batchRows = ((numRows % k) == 0U) ? numRows : (numRows & ~7U);
        if (batchRows > 0U) {
            set_mask_norm();
            set_vector_mask(0, ~uint64_t(0));
            vreducev2(dst, src, maskBuf, static_cast<uint16_t>(batchRows / k), 1U, 0U, 8U, 0U);
        }
        const uint32_t rem = numRows - batchRows;
        if (rem > 0U) {
            if (batchRows > 0U) pipe_barrier(PIPE_V);
            set_mask_count();
            set_vector_mask(0, static_cast<uint64_t>(rowAlEl));
            vreducev2(dst + batchRows * rowLenEl, src + batchRows * rowAlEl, maskBuf,
                      static_cast<uint16_t>(rem), 1U, 0U, static_cast<uint16_t>(rowAlEl >> 3), 0U);
        }
    } else {
        set_mask_count();
        set_vector_mask(0, static_cast<uint64_t>(rowAlEl));
        vreducev2(dst, src, maskBuf, static_cast<uint16_t>(numRows), 1U, 0U,
                  static_cast<uint16_t>(rowAlEl >> 3), 0U);
    }
}

__aicore__ inline void PackRowsU32(__ubuf__ uint32_t* dst, __ubuf__ uint32_t* src,
                                   __ubuf__ uint32_t* maskBuf, uint32_t numRows,
                                   uint32_t rowLen, uint32_t rowAl)
{
    BuildBitMask(maskBuf, rowLen, rowAl);
    set_mask_count();
    set_vector_mask(0, static_cast<uint64_t>(rowAl));
    vreducev2(dst, src, maskBuf, static_cast<uint16_t>(numRows), 1U, 0U,
              static_cast<uint16_t>(rowAl >> 3), 0U);
    pipe_barrier(PIPE_V);
    set_mask_norm();
    set_vector_mask(0, ~uint64_t(0));
}

__aicore__ inline void DoubleUnalignedRows(
    __ubuf__ uint32_t* dst, __ubuf__ uint32_t* scratch, __ubuf__ uint32_t* maskBuf,
    uint32_t rowLen, uint32_t rowAl, uint32_t numRows, uint32_t rowStep)
{
    if (numRows <= 1U) {
        VecAddsI32(reinterpret_cast<__ubuf__ int32_t*>(dst),
                   reinterpret_cast<__ubuf__ int32_t*>(scratch), 0, rowLen);
        pipe_barrier(PIPE_V);
        return;
    }
    const uint32_t g = (rowLen & 1U) ? 8U : ((rowLen & 2U) ? 4U : 2U);
    const uint32_t packN = MinU32(numRows, g);
    if (packN > 1U) {
        DoubleRowsI32(reinterpret_cast<__ubuf__ int32_t*>(scratch), rowAl, packN, static_cast<int32_t>(rowStep));
    }
    PackRowsU32(dst, scratch, maskBuf, packN, rowLen, rowAl);
    if (numRows > g) {
        const uint32_t superLen = g * rowLen;
        const uint32_t numSuper = numRows / g;
        if (numSuper > 1U) {
            DoubleRowsI32(reinterpret_cast<__ubuf__ int32_t*>(dst), superLen, numSuper,
                          static_cast<int32_t>(g * rowStep));
        }
        const uint32_t done = numSuper * g;
        const uint32_t rem = numRows - done;
        if (rem > 0U) {
            VecAddsI32(reinterpret_cast<__ubuf__ int32_t*>(dst + done * rowLen),
                       reinterpret_cast<__ubuf__ int32_t*>(dst),
                       static_cast<int32_t>(done * rowStep), rem * rowLen);
            pipe_barrier(PIPE_V);
        }
    }
}

template <bool SingleM = false>
__aicore__ inline bool BuildPlaneIdx(
    __ubuf__ uint32_t* idxUb, __ubuf__ uint32_t* scratchUb,
    uint32_t scratchCapU32, __ubuf__ uint32_t* mask0, __ubuf__ uint32_t* mask1,
    uint32_t M, uint32_t N, uint32_t C,
    uint32_t inRowStep, uint32_t inColStep, uint32_t elemStep)
{
    const uint32_t rowLen = SingleM ? C : (M * C);
    const uint32_t rowAl = AlignUpU32(rowLen, 8U);
    const bool alignedRow = (rowLen == rowAl) || (N <= 1U);
    const uint32_t gRow = (rowLen & 1U) ? 8U : ((rowLen & 2U) ? 4U : ((rowLen & 4U) ? 2U : 1U));
    const uint32_t packN = MinU32(N, gRow);
    const bool canPackN = alignedRow || (rowAl <= 2040U && (packN * rowAl <= scratchCapU32));
    if (!canPackN) {
        uint32_t pos = 0U;
        uint32_t nBase = 0U;
        for (uint32_t n = 0U; n < N; ++n) {
            uint32_t mBase = nBase;
            for (uint32_t m = 0U; m < M; ++m) {
                uint32_t cBase = mBase;
                for (uint32_t c = 0U; c < C; ++c) {
                    idxUb[pos++] = cBase;
                    cBase += elemStep;
                }
                mBase += inRowStep;
            }
            nBase += inColStep;
        }
        set_flag(PIPE_S, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
        return false;
    }

    __ubuf__ uint32_t* target = alignedRow ? idxUb : scratchUb;
    bool usedScratch = !alignedRow;

    if constexpr (SingleM) {
        FillArithU32(target, C, elemStep);
    } else if (C == 1U) {
        FillArithU32(target, M, inRowStep);
    } else if (M == 1U) {
        FillArithU32(target, C, elemStep);
    } else if (rowLen <= 32U) {
        uint32_t tmp[32];
        uint32_t pos = 0U;
        uint32_t mBase = 0U;
        for (uint32_t m = 0U; m < M; ++m) {
            uint32_t cBase = mBase;
            for (uint32_t c = 0U; c < C; ++c) {
                tmp[pos++] = cBase;
                cBase += elemStep;
            }
            mBase += inRowStep;
        }
        while (pos < rowAl) tmp[pos++] = 0U;
        auto* dst64 = reinterpret_cast<__ubuf__ uint64_t*>(target);
        for (uint32_t k = 0U; k < rowAl; k += 2U) {
            dst64[k >> 1] = static_cast<uint64_t>(tmp[k]) | (static_cast<uint64_t>(tmp[k + 1U]) << 32);
        }
        set_flag(PIPE_S, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    } else {
        const uint32_t cAl = AlignUpU32(C, 8U);
        if (C == cAl) {
            FillArithU32(target, C, elemStep);
            if (M > 1U) {
                DoubleRowsI32(reinterpret_cast<__ubuf__ int32_t*>(target), C, M, static_cast<int32_t>(inRowStep));
            }
        } else if (cAl <= 2040U && M <= 65535U && (M * cAl <= scratchCapU32)) {
            usedScratch = true;
            FillArithU32(scratchUb, C, elemStep);
            if (M > 1U) {
                DoubleRowsI32(reinterpret_cast<__ubuf__ int32_t*>(scratchUb), cAl, M, static_cast<int32_t>(inRowStep));
            }
            PackRowsU32(idxUb, scratchUb, mask0, M, C, cAl);
            if (!alignedRow) {
                VecAddsI32(reinterpret_cast<__ubuf__ int32_t*>(scratchUb),
                           reinterpret_cast<__ubuf__ int32_t*>(idxUb), 0, rowLen);
                pipe_barrier(PIPE_V);
            }
        } else {
            uint32_t pos = 0U;
            uint32_t mBase = 0U;
            for (uint32_t m = 0U; m < M; ++m) {
                uint32_t cBase = mBase;
                for (uint32_t c = 0U; c < C; ++c) {
                    target[pos++] = cBase;
                    cBase += elemStep;
                }
                mBase += inRowStep;
            }
            while (pos < rowAl) target[pos++] = 0U;
            set_flag(PIPE_S, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
        }
    }

    if (N > 1U) {
        if (alignedRow) {
            DoubleRowsI32(reinterpret_cast<__ubuf__ int32_t*>(idxUb), rowLen, N, static_cast<int32_t>(inColStep));
        } else if constexpr (SingleM) {
            DoubleUnalignedRows(idxUb, scratchUb, mask1, rowLen, rowAl, N, inColStep);
        } else if (N * rowAl <= scratchCapU32 && N <= 65535U) {
            DoubleRowsI32(reinterpret_cast<__ubuf__ int32_t*>(scratchUb), rowAl, N, static_cast<int32_t>(inColStep));
            PackRowsU32(idxUb, scratchUb, mask1, N, rowLen, rowAl);
        } else {
            DoubleUnalignedRows(idxUb, scratchUb, mask1, rowLen, rowAl, N, inColStep);
        }
    }
    return usedScratch;
}

// ============================================================================
// Bare-CCE VA-Register Hardware VNCHWCONV Transpose Primitives (B8 / B16 / B32)
// ============================================================================
__aicore__ inline void SetVa16Linear(uint64_t base, uint64_t step, bool isDst)
{
    uint64_t a0[8], a1[8];
    uint64_t p = base;
    a0[0] = p; p += step; a0[1] = p; p += step; a0[2] = p; p += step; a0[3] = p; p += step;
    a0[4] = p; p += step; a0[5] = p; p += step; a0[6] = p; p += step; a0[7] = p; p += step;
    a1[0] = p; p += step; a1[1] = p; p += step; a1[2] = p; p += step; a1[3] = p; p += step;
    a1[4] = p; p += step; a1[5] = p; p += step; a1[6] = p; p += step; a1[7] = p; p += step;
    if (isDst) {
        set_va_reg_sb(VA0, a0);
        set_va_reg_sb(VA1, a1);
    } else {
        set_va_reg_sb(VA2, a0);
        set_va_reg_sb(VA3, a1);
    }
}

__aicore__ inline void SetVaDst16B32(uint64_t base, uint64_t outPitch)
{
    uint64_t d0[8], d1[8];
    uint64_t p = base;
    d0[0] = p; d0[1] = p + 32ULL; p += outPitch;
    d0[2] = p; d0[3] = p + 32ULL; p += outPitch;
    d0[4] = p; d0[5] = p + 32ULL; p += outPitch;
    d0[6] = p; d0[7] = p + 32ULL; p += outPitch;
    d1[0] = p; d1[1] = p + 32ULL; p += outPitch;
    d1[2] = p; d1[3] = p + 32ULL; p += outPitch;
    d1[4] = p; d1[5] = p + 32ULL; p += outPitch;
    d1[6] = p; d1[7] = p + 32ULL; p += outPitch;
    set_va_reg_sb(VA0, d0);
    set_va_reg_sb(VA1, d1);
}

__aicore__ inline void TransposeTileB8(__ubuf__ uint8_t* dst, __ubuf__ uint8_t* src,
                                       uint32_t validRows, uint32_t validCols,
                                       uint32_t inPitch, uint32_t outPitch)
{
    const uint64_t srcBase = reinterpret_cast<uint64_t>(src);
    const uint64_t dstBase = reinterpret_cast<uint64_t>(dst);
    const uint32_t nR32Lo = (validRows + 31U) >> 5;
    const uint32_t nC32Lo = (validCols + 31U) >> 5;
    const uint32_t nC32Hi = (validCols > 16U) ? ((validCols - 16U + 31U) >> 5) : 0U;
    const uint16_t dRepLo = (nC32Lo > 1U) ? static_cast<uint16_t>(outPitch) : 0U;
    const uint16_t sRepLo = (nC32Lo > 1U) ? 1U : 0U;
    const uint16_t dRepHi = (nC32Hi > 1U) ? static_cast<uint16_t>(outPitch) : 0U;
    const uint16_t sRepHi = (nC32Hi > 1U) ? 1U : 0U;

    for (uint32_t rb = 0U; rb < nR32Lo; ++rb) {
        const uint64_t sAddr = srcBase + static_cast<uint64_t>(rb) * 32ULL * inPitch;
        const uint64_t dAddr = dstBase + static_cast<uint64_t>(rb) * 32ULL;
        SetVa16Linear(sAddr, inPitch, false);
        SetVa16Linear(dAddr, outPitch, true);
        scatter_vnchwconv_b8(VA0, VA2, static_cast<uint8_t>(nC32Lo), dRepLo, sRepLo, false, false);
        if (nC32Hi > 0U) {
            SetVa16Linear(dAddr + 16ULL * outPitch, outPitch, true);
            scatter_vnchwconv_b8(VA0, VA2, static_cast<uint8_t>(nC32Hi), dRepHi, sRepHi, false, true);
        }
    }

    if (validRows > 16U) {
        pipe_barrier(PIPE_V);
        const uint32_t nR32Hi = (validRows - 16U + 31U) >> 5;
        for (uint32_t rb = 0U; rb < nR32Hi; ++rb) {
            const uint64_t sAddr = srcBase + (static_cast<uint64_t>(rb) * 32ULL + 16ULL) * inPitch;
            const uint64_t dAddr = dstBase + static_cast<uint64_t>(rb) * 32ULL;
            SetVa16Linear(sAddr, inPitch, false);
            SetVa16Linear(dAddr, outPitch, true);
            scatter_vnchwconv_b8(VA0, VA2, static_cast<uint8_t>(nC32Lo), dRepLo, sRepLo, true, false);
            if (nC32Hi > 0U) {
                SetVa16Linear(dAddr + 16ULL * outPitch, outPitch, true);
                scatter_vnchwconv_b8(VA0, VA2, static_cast<uint8_t>(nC32Hi), dRepHi, sRepHi, true, true);
            }
        }
    }
}

__aicore__ inline void TransposeTileB16(__ubuf__ uint8_t* dst, __ubuf__ uint8_t* src,
                                        uint32_t validRows, uint32_t validCols,
                                        uint32_t inPitch, uint32_t outPitch)
{
    const uint64_t srcBase = reinterpret_cast<uint64_t>(src);
    const uint64_t dstBase = reinterpret_cast<uint64_t>(dst);
    const uint32_t nR16 = (validRows + 15U) >> 4;
    const uint32_t nC16 = (validCols + 15U) >> 4;

    if (nC16 >= nR16) {
        const uint16_t sRep = (nC16 > 1U) ? 1U : 0U;
        const uint16_t dRep = (nC16 > 1U) ? static_cast<uint16_t>(outPitch >> 1) : 0U;
        for (uint32_t rb = 0U; rb < nR16; ++rb) {
            SetVa16Linear(srcBase + static_cast<uint64_t>(rb) * 16ULL * inPitch, inPitch, false);
            SetVa16Linear(dstBase + static_cast<uint64_t>(rb) * 32ULL, outPitch, true);
            scatter_vnchwconv_b16(VA0, VA2, static_cast<uint8_t>(nC16), dRep, sRep);
        }
    } else {
        const uint16_t sRep = (nR16 > 1U) ? static_cast<uint16_t>(inPitch >> 1) : 0U;
        const uint16_t dRep = (nR16 > 1U) ? 1U : 0U;
        for (uint32_t cb = 0U; cb < nC16; ++cb) {
            SetVa16Linear(srcBase + static_cast<uint64_t>(cb) * 32ULL, inPitch, false);
            SetVa16Linear(dstBase + static_cast<uint64_t>(cb) * 16ULL * outPitch, outPitch, true);
            scatter_vnchwconv_b16(VA0, VA2, static_cast<uint8_t>(nR16), dRep, sRep);
        }
    }
}

__aicore__ inline void TransposeTileB32(__ubuf__ uint8_t* dst, __ubuf__ uint8_t* src,
                                        uint32_t validRows, uint32_t validCols,
                                        uint32_t inPitch, uint32_t outPitch)
{
    const uint64_t srcBase = reinterpret_cast<uint64_t>(src);
    const uint64_t dstBase = reinterpret_cast<uint64_t>(dst);
    const uint32_t nR16 = (validRows + 15U) >> 4;
    const uint32_t nC8 = (validCols + 7U) >> 3;

    if (nC8 >= nR16) {
        const uint16_t sRep = (nC8 > 1U) ? 1U : 0U;
        const uint16_t dRep = (nC8 > 1U) ? static_cast<uint16_t>(outPitch >> 2) : 0U;
        for (uint32_t rb = 0U; rb < nR16; ++rb) {
            SetVa16Linear(srcBase + static_cast<uint64_t>(rb) * 16ULL * inPitch, inPitch, false);
            SetVaDst16B32(dstBase + static_cast<uint64_t>(rb) * 64ULL, outPitch);
            scatter_vnchwconv_b32(VA0, VA2, static_cast<uint8_t>(nC8), dRep, sRep);
        }
    } else {
        const uint16_t sRep = (nR16 > 1U) ? static_cast<uint16_t>(inPitch >> 1) : 0U;
        const uint16_t dRep = (nR16 > 1U) ? 2U : 0U;
        for (uint32_t cb = 0U; cb < nC8; ++cb) {
            SetVa16Linear(srcBase + static_cast<uint64_t>(cb) * 32ULL, inPitch, false);
            SetVaDst16B32(dstBase + static_cast<uint64_t>(cb) * 8ULL * outPitch, outPitch);
            scatter_vnchwconv_b32(VA0, VA2, static_cast<uint8_t>(nR16), dRep, sRep);
        }
    }
}

__aicore__ inline uint64_t DstOrSinkB64(uint64_t dBase, uint64_t sinkBase, uint32_t remTileC,
                                        uint32_t outPitch, uint32_t cLo, uint32_t cHi, uint32_t slot)
{
    const uint32_t c = (cHi << 2) | cLo;
    return (c < remTileC) ? (dBase + static_cast<uint64_t>(c) * outPitch)
                          : (sinkBase + static_cast<uint64_t>(slot) * 512ULL);
}

__aicore__ inline __attribute__((noinline, cold)) void TransposeTileB64PartialCold(
    uint64_t sBase, uint64_t dBase, uint64_t tmpBase, uint64_t sinkBase,
    uint32_t remTileC, uint32_t nR4, uint16_t inRep, uint32_t outPitch)
{
    const uint32_t nC4 = remTileC >> 2;
    const uint8_t p1Rep = static_cast<uint8_t>(nR4 << 2);
    const uint8_t p2Rep = static_cast<uint8_t>(nR4);
    const uint16_t p2SRep = (nR4 > 1U) ? 80U : 0U;
    const uint16_t p2DRep = (nR4 > 1U) ? 1U : 0U;

    uint64_t a0[8], a1[8], d0[8], d1[8];
    a0[0] = sBase;
    a0[1] = sBase + ((1U < nC4) ? 32ULL : 0ULL);
    a0[2] = sBase + ((2U < nC4) ? 64ULL : 0ULL);
    a0[3] = sBase + ((3U < nC4) ? 96ULL : 0ULL);
    a0[4] = sBase + ((4U < nC4) ? 128ULL : 0ULL);
    a0[5] = sBase + ((5U < nC4) ? 160ULL : 0ULL);
    a0[6] = sBase + ((6U < nC4) ? 192ULL : 0ULL);
    a0[7] = sBase + ((7U < nC4) ? 224ULL : 0ULL);
    a1[0] = sBase + ((8U < nC4) ? 256ULL : 0ULL);
    a1[1] = sBase + ((9U < nC4) ? 288ULL : 0ULL);
    a1[2] = sBase + ((10U < nC4) ? 320ULL : 0ULL);
    a1[3] = sBase + ((11U < nC4) ? 352ULL : 0ULL);
    a1[4] = sBase + ((12U < nC4) ? 384ULL : 0ULL);
    a1[5] = sBase + ((13U < nC4) ? 416ULL : 0ULL);
    a1[6] = sBase + ((14U < nC4) ? 448ULL : 0ULL);
    a1[7] = sBase + ((15U < nC4) ? 480ULL : 0ULL);
    set_va_reg_sb(VA2, a0);
    set_va_reg_sb(VA3, a1);
    SetVa16Linear(tmpBase, 32ULL, true);
    scatter_vnchwconv_b32(VA0, VA2, p1Rep, 20U, inRep);
    pipe_barrier(PIPE_V);

    #pragma unroll(1)
    for (uint32_t cLo = 0U; cLo < 4U; ++cLo) {
        const uint64_t tOff = tmpBase + static_cast<uint64_t>(cLo) * 128ULL;
        a0[0] = tOff;           a0[1] = tOff + 64ULL;
        a0[2] = tOff + 640ULL;  a0[3] = tOff + 704ULL;
        a0[4] = tOff + 1280ULL; a0[5] = tOff + 1344ULL;
        a0[6] = tOff + 1920ULL; a0[7] = tOff + 1984ULL;
        a1[0] = tOff + 32ULL;   a1[1] = tOff + 96ULL;
        a1[2] = tOff + 672ULL;  a1[3] = tOff + 736ULL;
        a1[4] = tOff + 1312ULL; a1[5] = tOff + 1376ULL;
        a1[6] = tOff + 1952ULL; a1[7] = tOff + 2016ULL;
        set_va_reg_sb(VA2, a0);
        set_va_reg_sb(VA3, a1);

        d0[0] = DstOrSinkB64(dBase, sinkBase, remTileC, outPitch, cLo, 0U, 0U);
        d0[1] = DstOrSinkB64(dBase, sinkBase, remTileC, outPitch, cLo, 8U, 1U);
        d0[2] = DstOrSinkB64(dBase, sinkBase, remTileC, outPitch, cLo, 1U, 2U);
        d0[3] = DstOrSinkB64(dBase, sinkBase, remTileC, outPitch, cLo, 9U, 3U);
        d0[4] = DstOrSinkB64(dBase, sinkBase, remTileC, outPitch, cLo, 2U, 4U);
        d0[5] = DstOrSinkB64(dBase, sinkBase, remTileC, outPitch, cLo, 10U, 5U);
        d0[6] = DstOrSinkB64(dBase, sinkBase, remTileC, outPitch, cLo, 3U, 6U);
        d0[7] = DstOrSinkB64(dBase, sinkBase, remTileC, outPitch, cLo, 11U, 7U);
        d1[0] = DstOrSinkB64(dBase, sinkBase, remTileC, outPitch, cLo, 4U, 8U);
        d1[1] = DstOrSinkB64(dBase, sinkBase, remTileC, outPitch, cLo, 12U, 9U);
        d1[2] = DstOrSinkB64(dBase, sinkBase, remTileC, outPitch, cLo, 5U, 10U);
        d1[3] = DstOrSinkB64(dBase, sinkBase, remTileC, outPitch, cLo, 13U, 11U);
        d1[4] = DstOrSinkB64(dBase, sinkBase, remTileC, outPitch, cLo, 6U, 12U);
        d1[5] = DstOrSinkB64(dBase, sinkBase, remTileC, outPitch, cLo, 14U, 13U);
        d1[6] = DstOrSinkB64(dBase, sinkBase, remTileC, outPitch, cLo, 7U, 14U);
        d1[7] = DstOrSinkB64(dBase, sinkBase, remTileC, outPitch, cLo, 15U, 15U);
        set_va_reg_sb(VA0, d0);
        set_va_reg_sb(VA1, d1);
        scatter_vnchwconv_b32(VA0, VA2, p2Rep, p2DRep, p2SRep);
    }
}

__aicore__ inline void TransposeTileB64(__ubuf__ uint8_t* dst, __ubuf__ uint8_t* src,
                                        __ubuf__ uint8_t* tmp,
                                        uint32_t validRows, uint32_t validCols,
                                        uint32_t tileCols,
                                        uint32_t inPitch, uint32_t outPitch)
{
    const uint64_t srcBase = reinterpret_cast<uint64_t>(src);
    const uint64_t dstBase = reinterpret_cast<uint64_t>(dst);
    const uint64_t tmpBase = reinterpret_cast<uint64_t>(tmp);
    const uint64_t sinkBase = tmpBase + 40960ULL;
    const uint16_t inRep = static_cast<uint16_t>(inPitch >> 5);
    const uint64_t outStep4 = static_cast<uint64_t>(outPitch) << 2;

    uint64_t a0[8], a1[8], d0[8], d1[8];
    for (uint32_t r0 = 0U; r0 < validRows; r0 += 64U) {
        const uint32_t curR = MinU32(64U, validRows - r0);
        const uint32_t nR4 = (curR + 3U) >> 2;
        const uint8_t p1Rep = static_cast<uint8_t>(nR4 << 2);
        const uint8_t p2Rep = static_cast<uint8_t>(nR4);
        const uint16_t p2SRep = (nR4 > 1U) ? 80U : 0U;
        const uint16_t p2DRep = (nR4 > 1U) ? 1U : 0U;

        for (uint32_t c0 = 0U; c0 < validCols; c0 += 64U) {
            if (r0 > 0U || c0 > 0U) pipe_barrier(PIPE_V);
            const uint32_t remTileC = MinU32(64U, tileCols - c0);
            const uint64_t sBase = srcBase + static_cast<uint64_t>(r0) * inPitch + static_cast<uint64_t>(c0) * 8ULL;
            const uint64_t dBase = dstBase + static_cast<uint64_t>(c0) * outPitch + static_cast<uint64_t>(r0) * 8ULL;

            if (__builtin_expect(remTileC < 64U, 0)) {
                TransposeTileB64PartialCold(sBase, dBase, tmpBase, sinkBase, remTileC, nR4, inRep, outPitch);
                continue;
            }

            // Pass 1: ONE scatter_vnchwconv_b32 (repeat = 4*nR4 <= 64) for entire 64x64 chunk!
            SetVa16Linear(sBase, 32ULL, false);
            SetVa16Linear(tmpBase, 32ULL, true);
            scatter_vnchwconv_b32(VA0, VA2, p1Rep, 20U, inRep);
            pipe_barrier(PIPE_V);

            // Pass 2: ONLY 4 scatter_vnchwconv_b32 (c_lo = 0..3, repeat = nR4 <= 16), 100% register VA!
            #pragma unroll(1)
            for (uint32_t cLo = 0U; cLo < 4U; ++cLo) {
                const uint64_t tOff = tmpBase + static_cast<uint64_t>(cLo) * 128ULL;
                a0[0] = tOff;           a0[1] = tOff + 64ULL;
                a0[2] = tOff + 640ULL;  a0[3] = tOff + 704ULL;
                a0[4] = tOff + 1280ULL; a0[5] = tOff + 1344ULL;
                a0[6] = tOff + 1920ULL; a0[7] = tOff + 1984ULL;
                a1[0] = tOff + 32ULL;   a1[1] = tOff + 96ULL;
                a1[2] = tOff + 672ULL;  a1[3] = tOff + 736ULL;
                a1[4] = tOff + 1312ULL; a1[5] = tOff + 1376ULL;
                a1[6] = tOff + 1952ULL; a1[7] = tOff + 2016ULL;
                set_va_reg_sb(VA2, a0);
                set_va_reg_sb(VA3, a1);

                uint64_t q0 = dBase + static_cast<uint64_t>(cLo) * outPitch;
                uint64_t q1 = q0 + (outStep4 << 3);
                d0[0] = q0; d0[1] = q1; q0 += outStep4; q1 += outStep4;
                d0[2] = q0; d0[3] = q1; q0 += outStep4; q1 += outStep4;
                d0[4] = q0; d0[5] = q1; q0 += outStep4; q1 += outStep4;
                d0[6] = q0; d0[7] = q1; q0 += outStep4; q1 += outStep4;
                d1[0] = q0; d1[1] = q1; q0 += outStep4; q1 += outStep4;
                d1[2] = q0; d1[3] = q1; q0 += outStep4; q1 += outStep4;
                d1[4] = q0; d1[5] = q1; q0 += outStep4; q1 += outStep4;
                d1[6] = q0; d1[7] = q1;
                set_va_reg_sb(VA0, d0);
                set_va_reg_sb(VA1, d1);
                scatter_vnchwconv_b32(VA0, VA2, p2Rep, p2DRep, p2SRep);
            }
        }
    }
}

// ============================================================================
// TEMPLATE 0: CTD_TPL_IDENTITY (~416B PURE LEAF + noinline multi-core tail call)
// ============================================================================
__aicore__ inline __attribute__((noinline)) void RunIdentityMultiCore(GM_ADDR x, GM_ADDR y, GM_ADDR tiling)
{
    auto const* td = reinterpret_cast<__gm__ const ConfusionTransposeDTilingData*>(tiling);
    const uint32_t blockDim = td->meta0 >> 16;
    const uint32_t bytes32 = td->totalBytes32;

    if (((td->meta0 >> 10) & 15U) == 1U) {
        const uint32_t start = static_cast<uint32_t>(GetBlockIdx()) * td->p0;
        if (start >= bytes32) return;
        const uint32_t len = MinU32(td->p0, bytes32 - start);
        auto* buf = reinterpret_cast<__ubuf__ uint8_t*>(get_imm(0));
        copy_gm_to_ubuf_align_b8(buf, x + start, 0, 1, len, 0, 0, 0U, 0U);
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm_align_b8(y + start, buf, 0, 1, len, 0, 0, 0U, 0U);
        return;
    }
    uint64_t byteBeg = 0ULL, byteEnd = 0ULL;
    if (__builtin_expect(bytes32 != 0U, 1)) {
        const uint32_t totalBlks = (bytes32 + 31U) >> 5;
        uint32_t b32 = 0U, e32 = 0U;
        CoreRangeU32(totalBlks, static_cast<uint32_t>(GetBlockIdx()), blockDim, b32, e32);
        byteBeg = static_cast<uint64_t>(b32) << 5;
        byteEnd = MinU64(static_cast<uint64_t>(e32) << 5, bytes32);
    } else {
        const uint64_t totalBytes = td->aux0;
        if (totalBytes == 0ULL) return;
        const uint64_t totalBlks = (totalBytes + 31ULL) >> 5;
        uint64_t blkBeg = 0ULL, blkEnd = 0ULL;
        CoreRangeU64(totalBlks, static_cast<uint64_t>(GetBlockIdx()), static_cast<uint64_t>(blockDim), blkBeg, blkEnd);
        byteBeg = blkBeg << 5;
        byteEnd = MinU64(blkEnd << 5, totalBytes);
    }
    if (byteBeg >= byteEnd) return;

    constexpr uint32_t CHUNK = 98304U;
    auto* xGm = reinterpret_cast<__gm__ const uint8_t*>(x);
    auto* yGm = reinterpret_cast<__gm__ uint8_t*>(y);
    auto* ubBase = reinterpret_cast<__ubuf__ uint8_t*>(get_imm(0));
    __ubuf__ uint8_t* bufs[2] = {ubBase, ubBase + CHUNK};
    const bool ptrAl32 = (((reinterpret_cast<uint64_t>(x) | reinterpret_cast<uint64_t>(y)) & 31ULL) == 0ULL);
    bool used[2] = {false, false};
    uint32_t p = 0U;

    for (uint64_t off = byteBeg; off < byteEnd; off += CHUNK) {
        const uint32_t cur = static_cast<uint32_t>(MinU64(CHUNK, byteEnd - off));
        const event_t ev = (p == 0U) ? EVENT_ID0 : EVENT_ID1;
        if (used[p]) wait_flag(PIPE_MTE3, PIPE_MTE2, ev);
        if (__builtin_expect(ptrAl32 && (cur & 31U) == 0U, 1)) {
            copy_gm_to_ubuf(bufs[p], const_cast<__gm__ uint8_t*>(xGm + off), 0, 1, static_cast<uint16_t>(cur >> 5), 0, 0);
            set_flag(PIPE_MTE2, PIPE_MTE3, ev);
            wait_flag(PIPE_MTE2, PIPE_MTE3, ev);
            copy_ubuf_to_gm(yGm + off, bufs[p], 0, 1, static_cast<uint16_t>(cur >> 5), 0, 0);
        } else {
            RawLoad1D<1U>(bufs[p], xGm + off, cur);
            set_flag(PIPE_MTE2, PIPE_MTE3, ev);
            wait_flag(PIPE_MTE2, PIPE_MTE3, ev);
            RawStore1D<1U>(yGm + off, bufs[p], cur);
        }
        set_flag(PIPE_MTE3, PIPE_MTE2, ev);
        used[p] = true;
        p ^= 1U;
    }
    if (used[0]) wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    if (used[1]) wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
}

__aicore__ inline void RunIdentity(GM_ADDR x, GM_ADDR y, GM_ADDR tiling)
{
    auto const* td = reinterpret_cast<__gm__ const ConfusionTransposeDTilingData*>(tiling);
    PreloadTiling0(td);

    const uint32_t meta0 = td->meta0;
    const uint32_t bytes32 = td->totalBytes32;
    if (__builtin_expect((meta0 & 0x3C00U) != 0U, 0)) {
        RunIdentityMultiCore(x, y, tiling);
        return;
    }
    if (__builtin_expect(bytes32 == 0U, 0)) return;
    auto* ub0 = reinterpret_cast<__ubuf__ uint8_t*>(get_imm(0));
    const uint64_t alMask = reinterpret_cast<uint64_t>(x) | reinterpret_cast<uint64_t>(y) | bytes32;
    if (__builtin_expect((alMask & 31ULL) == 0ULL, 1)) {
        const uint16_t blks = static_cast<uint16_t>(bytes32 >> 5);
        copy_gm_to_ubuf(ub0, x, 0, 1, blks, 0, 0);
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm(y, ub0, 0, 1, blks, 0, 0);
    } else if ((alMask & 3ULL) == 0ULL) {
        copy_gm_to_ubuf_align_b32(reinterpret_cast<__ubuf__ uint32_t*>(ub0),
                                  reinterpret_cast<__gm__ uint32_t*>(x), 0, 1, bytes32, 0, 0, 0U, 0U);
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ uint32_t*>(y),
                                  reinterpret_cast<__ubuf__ uint32_t*>(ub0), 0, 1, bytes32, 0, 0, 0U, 0U);
    } else if ((alMask & 1ULL) == 0ULL) {
        copy_gm_to_ubuf_align_b16(reinterpret_cast<__ubuf__ uint16_t*>(ub0),
                                  reinterpret_cast<__gm__ uint16_t*>(x), 0, 1, bytes32, 0, 0, 0U, 0U);
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm_align_b16(reinterpret_cast<__gm__ uint16_t*>(y),
                                  reinterpret_cast<__ubuf__ uint16_t*>(ub0), 0, 1, bytes32, 0, 0, 0U, 0U);
    } else {
        copy_gm_to_ubuf_align_b8(ub0, reinterpret_cast<__gm__ uint8_t*>(x), 0, 1, bytes32, 0, 0, 0U, 0U);
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm_align_b8(reinterpret_cast<__gm__ uint8_t*>(y), ub0, 0, 1, bytes32, 0, 0, 0U, 0U);
    }
}

// ============================================================================
// TEMPLATE 1: CTD_TPL_TINY_GATHER (Ultra-slim ~760B PURE LEAF — 0 calls, 0 loops!)
//   Exact unpadded idxBytesAl (512B for 120-elem vis, 96B for tiny, 3840B for 945-elem!)
//   Host-precomputed reps, convReps, and 128-bit tail mask (maskLo/maskHi) in Cache Line 0!
// ============================================================================
template <bool batched = false, bool periodic = false, bool split = false>
__aicore__ inline void RunTinyGather(GM_ADDR x, GM_ADDR y, GM_ADDR tiling)
{
    auto const* td = reinterpret_cast<__gm__ const ConfusionTransposeDTilingData*>(tiling);
    PreloadTiling0(td);

    uint32_t totalBytes = td->totalBytes32;
    if constexpr (batched) {
        const uint32_t off = td->p3 * static_cast<uint32_t>(GetBlockIdx());
        x += off;
        y += off;
        totalBytes = MinU32(td->p3, totalBytes - off);
    }
    const uint32_t p0 = td->p0;
    const uint32_t gElemW = p0 & 0xFFU;
    uint32_t idxBytesAl = p0 >> 16;
    constexpr uint32_t inSz = 8192U; // <= 2048 lanes of at most 4 B
    auto* offGm = reinterpret_cast<__gm__ uint8_t*>(tiling) + CTD_TINY_OFFSETS_OFFSET;

    const uint32_t inputBytes = totalBytes;
    if constexpr (split) {
        const uint32_t step = td->p1;
        const uint32_t first = static_cast<uint32_t>(GetBlockIdx()) * step;
        const uint32_t count = MinU32(step, (inputBytes >> (gElemW >> 1)) - first);
        y += first * gElemW;
        offGm += first * 4U;
        totalBytes = count * gElemW;
        idxBytesAl = count * 4U;
    }
    auto* ub = reinterpret_cast<__ubuf__ uint8_t*>(get_imm(0));
    auto* outUb = ub + inSz;
    auto* idxUb = reinterpret_cast<__ubuf__ uint32_t*>(outUb + inSz);

    // Effective gather widths are 1, 2 or 4 bytes.
    const uint32_t units = totalBytes >> (gElemW >> 1);
    constexpr uint32_t idxSpace = 8192U;
    auto* end = reinterpret_cast<__ubuf__ uint8_t*>(idxUb) + idxSpace;
    if constexpr (periodic) {
        const uint32_t m = ((p0 >> 8) & 255U);
        auto* seed = reinterpret_cast<__ubuf__ uint32_t*>(outUb);
        copy_gm_to_ubuf_align_b32(seed, reinterpret_cast<__gm__ uint32_t*>(offGm), 0, 1, idxBytesAl, 0, 0, 0U, 0U);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        copy_gm_to_ubuf_align_b8(ub, x, 0, 1, inputBytes, 0, 0, 0U, 0U);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        const uint32_t reps = (idxBytesAl - m * 4U) >> 5;
        set_mask_norm();
        set_vector_mask(0, ~uint64_t(0) >> (64U - m));
        vadd(reinterpret_cast<__ubuf__ int32_t*>(idxUb), reinterpret_cast<__ubuf__ int32_t*>(seed),
             reinterpret_cast<__ubuf__ int32_t*>(seed + m), static_cast<uint8_t>(reps), 1, 1, 0,
             static_cast<uint8_t>(m >> 3), 0, 1);
        pipe_barrier(PIPE_V);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    } else {
        copy_gm_to_ubuf_align_b8(ub, reinterpret_cast<__gm__ uint8_t*>(x), 0, 1, inputBytes, 0, 0, 0U, 0U);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        copy_gm_to_ubuf_align_b32(idxUb, reinterpret_cast<__gm__ uint32_t*>(offGm), 0, 1, idxBytesAl, 0, 0, 0U, 0U);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    }
    set_mask_count();
    set_vector_mask(0, split && gElemW == 1U ? inputBytes : units);
    auto* wide = reinterpret_cast<__ubuf__ half*>(end);
    if (gElemW == 1U) {
        vconv_s82f16(wide, reinterpret_cast<__ubuf__ int8_t*>(ub), 1, 1, 1, 8, 4);
        pipe_barrier(PIPE_V);
        if constexpr (split) set_vector_mask(0, units);
    }
    if constexpr (!periodic) wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    if (gElemW == 4U) {
        vgather(reinterpret_cast<__ubuf__ uint32_t*>(outUb), idxUb,
                static_cast<uint32_t>(reinterpret_cast<uint64_t>(ub)), 8U, 1);
    } else {
        auto* input = gElemW == 1U ? reinterpret_cast<__ubuf__ uint8_t*>(wide) : ub;
        auto* dst = gElemW == 1U ? reinterpret_cast<__ubuf__ uint16_t*>(wide + inSz)
                                 : reinterpret_cast<__ubuf__ uint16_t*>(outUb);
        vgather(dst, idxUb, static_cast<uint32_t>(reinterpret_cast<uint64_t>(input)), 8U, 1);
        if (gElemW == 1U) {
            pipe_barrier(PIPE_V);
            vconv_f162s8r(reinterpret_cast<__ubuf__ int8_t*>(outUb), wide + inSz, 1, 1, 1, 4, 8);
        }
    }
    set_mask_norm();
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm_align_b8(reinterpret_cast<__gm__ uint8_t*>(y), outUb, 0, 1, totalBytes, 0, 0, 0U, 0U);
    set_vector_mask(~uint64_t(0), ~uint64_t(0));
}

// ============================================================================
// TEMPLATE 2: CTD_TPL_BLOCK_ALIGNED (Razor-slim ~2 KB PURE LEAF — NO ResetVecMask stall!)
//   subMode 0: WholeTensor (<=16KB) & Tiled BMNC (copy_ub2ub only -> ZERO VECTOR_MASK stall!)
//   subMode 1: RunBlockAlignedWholeGeneral (entry-point tail call)
//   subMode 2: RunBlockAligned32BVec (cBlks==1, tM*tN>=256 -> 8x vadds +0, entry-point tail call!)
// ============================================================================
__aicore__ inline void UbBlockTranspose32BVec(__ubuf__ uint8_t* dst, __ubuf__ uint8_t* src,
                                              uint32_t tm, uint32_t tn)
{
    auto* d32 = reinterpret_cast<__ubuf__ int32_t*>(dst);
    auto* s32 = reinterpret_cast<__ubuf__ int32_t*>(src);
    set_mask_norm();
    if (tm <= tn) {
        const uint8_t dBlk = static_cast<uint8_t>(tm);
        const uint8_t dRep = static_cast<uint8_t>(tm << 3);
        for (uint32_t m = 0U; m < tm; ++m) {
            auto* sp = s32 + (m * tn) * 8U;
            auto* dp = d32 + m * 8U;
            uint32_t off = 0U;
            while (tn - off >= 8U) {
                uint32_t reps = (tn - off) >> 3;
                if (reps > 255U) reps = 255U;
                set_vector_mask(0, ~uint64_t(0));
                vadds(dp + off * tm * 8U, sp + off * 8U, 0, static_cast<uint8_t>(reps), dBlk, 1, dRep, 8);
                off += reps << 3;
            }
            const uint32_t rem = tn - off;
            if (rem > 0U) {
                set_vector_mask(0, (uint64_t(1) << (rem << 3)) - 1ULL);
                vadds(dp + off * tm * 8U, sp + off * 8U, 0, 1, dBlk, 1, dRep, 8);
            }
        }
    } else {
        const uint8_t sBlk = static_cast<uint8_t>(tn);
        const uint8_t sRep = static_cast<uint8_t>(tn << 3);
        for (uint32_t n = 0U; n < tn; ++n) {
            auto* sp = s32 + n * 8U;
            auto* dp = d32 + (n * tm) * 8U;
            uint32_t off = 0U;
            while (tm - off >= 8U) {
                uint32_t reps = (tm - off) >> 3;
                if (reps > 255U) reps = 255U;
                set_vector_mask(0, ~uint64_t(0));
                vadds(dp + off * 8U, sp + off * tn * 8U, 0, static_cast<uint8_t>(reps), 1, sBlk, 8, sRep);
                off += reps << 3;
            }
            const uint32_t rem = tm - off;
            if (rem > 0U) {
                set_vector_mask(0, (uint64_t(1) << (rem << 3)) - 1ULL);
                vadds(dp + off * 8U, sp + off * tn * 8U, 0, 1, 1, sBlk, 8, sRep);
            }
        }
    }
}

__aicore__ inline void UbBlockTranspose(__ubuf__ uint8_t* dst, __ubuf__ uint8_t* src,
                                        uint32_t tm, uint32_t tn, uint32_t cBlks)
{
    const uint32_t cBytes = cBlks << 5;
    if (tm <= tn) {
        const uint16_t dstGap = static_cast<uint16_t>((tm - 1U) * cBlks);
        for (uint32_t m = 0U; m < tm; ++m) {
            copy_ubuf_to_ubuf(dst + static_cast<uint64_t>(m) * cBytes,
                              src + static_cast<uint64_t>(m) * tn * cBytes,
                              0, static_cast<uint16_t>(tn), static_cast<uint16_t>(cBlks),
                              0, dstGap);
        }
    } else {
        const uint16_t srcGap = static_cast<uint16_t>((tn - 1U) * cBlks);
        for (uint32_t n = 0U; n < tn; ++n) {
            copy_ubuf_to_ubuf(dst + static_cast<uint64_t>(n) * tm * cBytes,
                              src + static_cast<uint64_t>(n) * cBytes,
                              0, static_cast<uint16_t>(tm), static_cast<uint16_t>(cBlks),
                              srcGap, 0);
        }
    }
}

__aicore__ inline uint64_t DecodeOuterPlaneInBytes(
    __gm__ const ConfusionTransposeDTilingData* td, uint32_t outerRank, uint64_t planeIdx)
{
    uint64_t off = 0ULL;
    for (int32_t a = static_cast<int32_t>(outerRank) - 1; a >= 0; --a) {
        const uint64_t d = static_cast<uint64_t>(td->outDims[a]);
        const uint64_t c = planeIdx % d;
        planeIdx /= d;
        off += c * static_cast<uint64_t>(td->inputStrides[a]);
    }
    return off;
}

__aicore__ inline __attribute__((noinline, cold)) void RunBlockAlignedWholeGeneral(
    GM_ADDR x, GM_ADDR y, GM_ADDR tiling)
{
    auto const* td = reinterpret_cast<__gm__ const ConfusionTransposeDTilingData*>(tiling);
    const uint32_t totalBytes = td->totalBytes32;
    const uint32_t cBlks = td->p0;
    const uint32_t batchDim = td->p1;
    const uint32_t srcGapBlks = td->p2;
    const uint32_t outerCount = td->p3;
    const uint32_t outerRank = td->p4;
    const uint32_t outSliceBytes = td->p5;

    auto* xGm = reinterpret_cast<__gm__ const uint8_t*>(x);
    auto* yGm = reinterpret_cast<__gm__ uint8_t*>(y);
    auto* ub = reinterpret_cast<__ubuf__ uint8_t*>(get_imm(0));
    auto* inUb = ub;
    auto* outUb = ub + AlignUpU32(totalBytes, 32U);

    RawLoad1D<4U>(inUb, xGm, totalBytes);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    uint32_t dims[CONFUSION_TRANSPOSE_MAX_DIMS];
    uint32_t strides[CONFUSION_TRANSPOSE_MAX_DIMS];
    uint32_t coord[CONFUSION_TRANSPOSE_MAX_DIMS];
    for (uint32_t a = 0U; a < outerRank; ++a) {
        dims[a] = static_cast<uint32_t>(td->outDims[a]);
        strides[a] = static_cast<uint32_t>(td->inputStrides[a]);
        coord[a] = 0U;
    }

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    uint32_t inOff = 0U;
    uint32_t outOff = 0U;
    for (uint32_t s = 0U; s < outerCount; ++s) {
        copy_ubuf_to_ubuf(outUb + outOff, inUb + inOff, 0,
                          static_cast<uint16_t>(batchDim), static_cast<uint16_t>(cBlks),
                          static_cast<uint16_t>(srcGapBlks), 0);
        outOff += outSliceBytes;
        for (int32_t a = static_cast<int32_t>(outerRank) - 1; a >= 0; --a) {
            coord[a] += 1U;
            inOff += strides[a];
            if (coord[a] < dims[a]) break;
            inOff -= dims[a] * strides[a];
            coord[a] = 0U;
        }
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    RawStore1D<4U>(yGm, outUb, totalBytes);
}

__aicore__ inline __attribute__((noinline, cold)) void RunBlockAligned32BVec(
    GM_ADDR x, GM_ADDR y, GM_ADDR tiling)
{
    auto const* td = reinterpret_cast<__gm__ const ConfusionTransposeDTilingData*>(tiling);
    const uint32_t meta0 = td->meta0;
    const bool fastContig32 = ((meta0 >> 15) & 1U) != 0U;
    const uint32_t blockDim = meta0 >> 16;
    const uint32_t tasks32 = td->totalBytes32;
    const uint32_t p0 = td->p0;
    const uint32_t tM = p0 & 0xFFFU;
    const uint32_t tN = (p0 >> 12) & 0xFFFU;
    const uint32_t outerRank = (p0 >> 24) & 0xFU;
    const uint32_t nMTiles = td->p2;
    const uint32_t nNTiles = td->p3;

    uint64_t M = 0ULL, N = 0ULL;
    uint64_t tBeg = 0ULL, tEnd = 0ULL;
    uint32_t ni = 0U, mi = 0U;
    uint64_t plane = 0ULL;

    if (__builtin_expect(fastContig32, 1)) {
        M = static_cast<uint64_t>(td->p4);
        N = static_cast<uint64_t>(td->p5);
        uint32_t b32 = 0U, e32 = 0U;
        CoreRangeU32(tasks32, static_cast<uint32_t>(GetBlockIdx()), blockDim, b32, e32);
        if (b32 >= e32) return;
        tBeg = b32; tEnd = e32;
        uint32_t tmp = b32;
        ni = tmp % nNTiles; tmp /= nNTiles;
        mi = tmp % nMTiles; tmp /= nMTiles;
        plane = tmp;
    } else {
        M = td->aux0;
        N = td->aux1;
        CoreRangeU64(td->taskNum, static_cast<uint64_t>(GetBlockIdx()), static_cast<uint64_t>(blockDim), tBeg, tEnd);
        if (tBeg >= tEnd) return;
        uint64_t tmp = tBeg;
        ni = static_cast<uint32_t>(tmp % nNTiles); tmp /= nNTiles;
        mi = static_cast<uint32_t>(tmp % nMTiles); tmp /= nMTiles;
        plane = tmp;
    }

    const uint64_t inRowStrideB = N << 5;
    const uint64_t outRowStrideB = M << 5;
    const uint64_t planeBytes = M * inRowStrideB;
    uint64_t planeInOff = fastContig32 ? (plane * planeBytes)
                        : ((outerRank == 0U) ? 0ULL : DecodeOuterPlaneInBytes(td, outerRank, plane));

    auto* xGm = reinterpret_cast<__gm__ const uint8_t*>(x);
    auto* yGm = reinterpret_cast<__gm__ uint8_t*>(y);
    auto* ub = reinterpret_cast<__ubuf__ uint8_t*>(get_imm(0));
    const uint32_t bufBytes = (tM * tN) << 5;
    __ubuf__ uint8_t* inBuf[2] = {ub, ub + bufBytes};
    __ubuf__ uint8_t* outBuf[2] = {ub + 2U * bufBytes, ub + 3U * bufBytes};

    bool inUsed[2] = {false, false};
    bool outUsed[2] = {false, false};
    uint32_t p = 0U;

    for (uint64_t t = tBeg; t < tEnd; ++t) {
        const uint64_t m0 = static_cast<uint64_t>(mi) * tM;
        const uint64_t n0 = static_cast<uint64_t>(ni) * tN;
        const uint32_t curM = static_cast<uint32_t>(MinU64(tM, M - m0));
        const uint32_t curN = static_cast<uint32_t>(MinU64(tN, N - n0));
        const uint64_t inOff = planeInOff + m0 * inRowStrideB + (n0 << 5);
        const uint64_t outOff = plane * planeBytes + n0 * outRowStrideB + (m0 << 5);

        const event_t ev = (p == 0U) ? EVENT_ID0 : EVENT_ID1;
        if (inUsed[p]) wait_flag(PIPE_V, PIPE_MTE2, ev);
        RawLoad2D<4U>(inBuf[p], xGm + inOff, curM, curN << 5, inRowStrideB, curN << 5);
        set_flag(PIPE_MTE2, PIPE_V, ev);
        inUsed[p] = true;

        if (outUsed[p]) wait_flag(PIPE_MTE3, PIPE_V, ev);
        wait_flag(PIPE_MTE2, PIPE_V, ev);
        if (curM * curN >= 64U && MinU32(curM, curN) <= 31U) {
            UbBlockTranspose32BVec(outBuf[p], inBuf[p], curM, curN);
        } else {
            UbBlockTranspose(outBuf[p], inBuf[p], curM, curN, 1U);
        }
        set_flag(PIPE_V, PIPE_MTE2, ev);
        set_flag(PIPE_V, PIPE_MTE3, ev);
        outUsed[p] = true;

        wait_flag(PIPE_V, PIPE_MTE3, ev);
        RawStore2D<4U>(yGm + outOff, outBuf[p], curN, curM << 5, outRowStrideB, curM << 5);
        set_flag(PIPE_MTE3, PIPE_V, ev);

        p ^= 1U;
        if (++ni == nNTiles) {
            ni = 0U;
            if (++mi == nMTiles) {
                mi = 0U;
                ++plane;
                if (t + 1ULL < tEnd && outerRank > 0U) {
                    planeInOff = fastContig32 ? (plane * planeBytes)
                                              : DecodeOuterPlaneInBytes(td, outerRank, plane);
                }
            }
        }
    }
    if (inUsed[0])  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    if (inUsed[1])  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    if (outUsed[0]) wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    if (outUsed[1]) wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
    ResetVecMask();
}

__aicore__ inline __attribute__((noinline)) void RunBlockAlignedQkv(
    GM_ADDR x, GM_ADDR y, GM_ADDR tiling)
{
    auto const* td = reinterpret_cast<__gm__ const ConfusionTransposeDTilingData*>(tiling);
    const uint32_t meta0 = td->meta0;
    const bool is2103 = ((meta0 >> 15) & 1U) != 0U;
    const uint32_t blockDim = meta0 >> 16;
    const uint32_t tasks = td->totalBytes32;
    const uint32_t p0 = td->p0;
    const uint32_t tM = p0 & 0xFFFFU;
    const uint32_t cBlks = p0 >> 16;
    const uint32_t p1 = td->p1;
    const uint32_t Q = p1 & 0xFFFFU;
    const uint32_t H = p1 >> 16;
    const uint32_t M = td->p2;
    const uint32_t B = td->p3;
    const uint32_t nMTiles = td->p4;
    const bool useVec32B = (td->p5 != 0U);
    const uint32_t N = Q * H;

    uint32_t tBeg = 0U, tEnd = 0U;
    CoreRangeU32(tasks, static_cast<uint32_t>(GetBlockIdx()), blockDim, tBeg, tEnd);
    if (tBeg >= tEnd) return;

    uint32_t b = tBeg / nMTiles;
    uint32_t mi = tBeg % nMTiles;

    const uint32_t cBytes = cBlks << 5;
    const uint32_t bufBytes = AlignUpU32(tM * N * cBytes, 128U);
    auto* ub = reinterpret_cast<__ubuf__ uint8_t*>(get_imm(0));
    __ubuf__ uint8_t* inBuf[2] = {ub, ub + bufBytes};
    __ubuf__ uint8_t* outBuf[2] = {ub + 2U * bufBytes, ub + 3U * bufBytes};

    auto* xGm = reinterpret_cast<__gm__ const uint8_t*>(x);
    auto* yGm = reinterpret_cast<__gm__ uint8_t*>(y);
    const uint64_t inRowStrideB = static_cast<uint64_t>(N) * cBytes;
    const uint64_t outRowStrideB = static_cast<uint64_t>(M) * cBytes;
    const uint64_t bInBytes = static_cast<uint64_t>(M) * inRowStrideB;
    const uint64_t bhOutBytes = static_cast<uint64_t>(H) * outRowStrideB;
    const uint64_t in2103StrideB = static_cast<uint64_t>(B) * inRowStrideB;
    const uint64_t out2103StrideB = static_cast<uint64_t>(B) * outRowStrideB;

    bool inUsed[2] = {false, false};
    bool outUsed[2] = {false, false};
    uint32_t p = 0U;

    for (uint32_t t = tBeg; t < tEnd; ++t) {
        const uint32_t m0 = mi * tM;
        const uint32_t curM = MinU32(tM, M - m0);
        const uint32_t curOutRowB = curM * cBytes;

        const event_t ev = (p == 0U) ? EVENT_ID0 : EVENT_ID1;
        if (inUsed[p]) wait_flag(PIPE_V, PIPE_MTE2, ev);
        if (!is2103) {
            const uint64_t inOff = static_cast<uint64_t>(b) * bInBytes + static_cast<uint64_t>(m0) * inRowStrideB;
            RawLoad1D<4U>(inBuf[p], xGm + inOff, curM * static_cast<uint32_t>(inRowStrideB));
        } else {
            const uint64_t inOff = static_cast<uint64_t>(b) * inRowStrideB + static_cast<uint64_t>(m0) * in2103StrideB;
            RawLoad2D<4U>(inBuf[p], xGm + inOff, curM, static_cast<uint32_t>(inRowStrideB),
                          in2103StrideB, static_cast<uint32_t>(inRowStrideB));
        }
        set_flag(PIPE_MTE2, PIPE_V, ev);
        inUsed[p] = true;

        if (outUsed[p]) wait_flag(PIPE_MTE3, PIPE_V, ev);
        wait_flag(PIPE_MTE2, PIPE_V, ev);
        if (useVec32B && curM >= 2U) {
            UbBlockTranspose32BVec(outBuf[p], inBuf[p], curM, N);
        } else {
            UbBlockTranspose(outBuf[p], inBuf[p], curM, N, cBlks);
        }
        set_flag(PIPE_V, PIPE_MTE2, ev);
        set_flag(PIPE_V, PIPE_MTE3, ev);
        outUsed[p] = true;

        wait_flag(PIPE_V, PIPE_MTE3, ev);
        if (!is2103) {
            const uint64_t qUbStep = static_cast<uint64_t>(H) * curOutRowB;
            for (uint32_t q = 0U; q < Q; ++q) {
                const uint64_t yOff = (static_cast<uint64_t>(q) * B + b) * bhOutBytes + static_cast<uint64_t>(m0) * cBytes;
                RawStore2D<4U>(yGm + yOff, outBuf[p] + q * qUbStep, H, curOutRowB, outRowStrideB, curOutRowB);
            }
        } else {
            const uint64_t yOff = static_cast<uint64_t>(b) * outRowStrideB + static_cast<uint64_t>(m0) * cBytes;
            RawStore2D<4U>(yGm + yOff, outBuf[p], H, curOutRowB, out2103StrideB, curOutRowB);
        }
        set_flag(PIPE_MTE3, PIPE_V, ev);

        p ^= 1U;
        if (++mi == nMTiles) {
            mi = 0U;
            ++b;
        }
    }
    if (inUsed[0])  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    if (inUsed[1])  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    if (outUsed[0]) wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    if (outUsed[1]) wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
}

__aicore__ inline void RunBlockAligned(GM_ADDR x, GM_ADDR y, GM_ADDR tiling)
{
    auto const* td = reinterpret_cast<__gm__ const ConfusionTransposeDTilingData*>(tiling);
    PreloadTiling0(td);

    const uint32_t meta0 = td->meta0;
    const uint32_t subMode = (meta0 >> 10) & 0xFU;
    if (__builtin_expect(subMode == 1U, 0)) {
        RunBlockAlignedWholeGeneral(x, y, tiling);
        return;
    }
    if (__builtin_expect(subMode == 2U, 0)) {
        RunBlockAligned32BVec(x, y, tiling);
        return;
    }
    if (__builtin_expect(subMode == 3U, 0)) {
        RunBlockAlignedQkv(x, y, tiling);
        return;
    }

    const bool wholeTensor = ((meta0 >> 14) & 1U) != 0U;
    auto* xGm = reinterpret_cast<__gm__ const uint8_t*>(x);
    auto* yGm = reinterpret_cast<__gm__ uint8_t*>(y);
    auto* ub = reinterpret_cast<__ubuf__ uint8_t*>(get_imm(0));

    // Hot single-core whole-tensor leaf (<= 16 KiB aligned BMNC): ZERO vector mask ops!
    if (__builtin_expect(wholeTensor, 0)) {
        const uint32_t totalBytes = td->totalBytes32;
        const uint32_t B = td->p0;
        const uint32_t M = td->p1;
        const uint32_t N = td->p2;
        const uint32_t cBlks = td->p3;
        const uint32_t planeBytes = M * N * (cBlks << 5);
        auto* inUb = ub;
        auto* outUb = ub + AlignUpU32(totalBytes, 32U);
        RawLoad1D<4U>(inUb, xGm, totalBytes);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        for (uint32_t b = 0U; b < B; ++b) {
            UbBlockTranspose(outUb + b * planeBytes, inUb + b * planeBytes, M, N, cBlks);
        }
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        RawStore1D<4U>(yGm, outUb, totalBytes);
        return;
    }

    // Double-buffered tiled Block-Matrix (razor-slim PURE LEAF, ZERO ResetVecMask tail stall!)
    const bool fastContig32 = ((meta0 >> 15) & 1U) != 0U;
    const uint32_t blockDim = meta0 >> 16;
    const uint32_t tasks32 = td->totalBytes32;
    const uint32_t p0 = td->p0;
    const uint32_t tM = p0 & 0xFFFU;
    const uint32_t tN = (p0 >> 12) & 0xFFFU;
    const uint32_t outerRank = (p0 >> 24) & 0xFU;
    const uint32_t cBlks = td->p1;
    const uint32_t nMTiles = td->p2;
    const uint32_t nNTiles = td->p3;

    uint64_t M = 0ULL, N = 0ULL;
    uint64_t tBeg = 0ULL, tEnd = 0ULL;
    uint32_t ni = 0U, mi = 0U;
    uint64_t plane = 0ULL;

    if (__builtin_expect(fastContig32, 1)) {
        M = static_cast<uint64_t>(td->p4);
        N = static_cast<uint64_t>(td->p5);
        uint32_t b32 = 0U, e32 = 0U;
        CoreRangeU32(tasks32, static_cast<uint32_t>(GetBlockIdx()), blockDim, b32, e32);
        if (b32 >= e32) return;
        tBeg = b32; tEnd = e32;
        uint32_t tmp = b32;
        ni = tmp % nNTiles; tmp /= nNTiles;
        mi = tmp % nMTiles; tmp /= nMTiles;
        plane = tmp;
    } else {
        M = td->aux0;
        N = td->aux1;
        CoreRangeU64(td->taskNum, static_cast<uint64_t>(GetBlockIdx()), static_cast<uint64_t>(blockDim), tBeg, tEnd);
        if (tBeg >= tEnd) return;
        uint64_t tmp = tBeg;
        ni = static_cast<uint32_t>(tmp % nNTiles); tmp /= nNTiles;
        mi = static_cast<uint32_t>(tmp % nMTiles); tmp /= nMTiles;
        plane = tmp;
    }

    const uint64_t cBytes = static_cast<uint64_t>(cBlks) << 5;
    const uint64_t inRowBlks = N * cBlks;
    const uint64_t outRowBlks = M * cBlks;
    const uint64_t inRowStrideB = inRowBlks << 5;
    const uint64_t outRowStrideB = outRowBlks << 5;
    const uint64_t planeBytes = M * inRowStrideB;

    uint64_t planeInOff = fastContig32 ? (plane * planeBytes)
                        : ((outerRank == 0U) ? 0ULL : DecodeOuterPlaneInBytes(td, outerRank, plane));

    const uint32_t bufBytes = tM * tN * static_cast<uint32_t>(cBytes);
    __ubuf__ uint8_t* inBuf[2] = {ub, ub + bufBytes};
    __ubuf__ uint8_t* outBuf[2] = {ub + 2U * bufBytes, ub + 3U * bufBytes};

    const bool ptrAl32 = (((reinterpret_cast<uint64_t>(x) | reinterpret_cast<uint64_t>(y)) & 31ULL) == 0ULL);
    const bool fastLoad = ptrAl32 && (inRowBlks <= 65535ULL);
    const bool fastStore = ptrAl32 && (outRowBlks <= 65535ULL);

    bool inUsed[2] = {false, false};
    bool outUsed[2] = {false, false};
    uint32_t p = 0U;

    for (uint64_t t = tBeg; t < tEnd; ++t) {
        const uint64_t m0 = static_cast<uint64_t>(mi) * tM;
        const uint64_t n0 = static_cast<uint64_t>(ni) * tN;
        const uint32_t curM = static_cast<uint32_t>(MinU64(tM, M - m0));
        const uint32_t curN = static_cast<uint32_t>(MinU64(tN, N - n0));
        const uint64_t inOff = planeInOff + m0 * inRowStrideB + n0 * cBytes;
        const uint64_t outOff = plane * planeBytes + n0 * outRowStrideB + m0 * cBytes;

        const event_t ev = (p == 0U) ? EVENT_ID0 : EVENT_ID1;
        if (inUsed[p]) wait_flag(PIPE_V, PIPE_MTE2, ev);
        if (__builtin_expect(fastLoad, 1)) {
            const uint16_t rowBlks = static_cast<uint16_t>(curN * cBlks);
            if (curM == 1U || curN == N) {
                copy_gm_to_ubuf(inBuf[p], const_cast<__gm__ uint8_t*>(xGm + inOff),
                                0, 1, static_cast<uint16_t>(curM * rowBlks), 0, 0);
            } else {
                copy_gm_to_ubuf(inBuf[p], const_cast<__gm__ uint8_t*>(xGm + inOff),
                                0, static_cast<uint16_t>(curM), rowBlks,
                                static_cast<uint16_t>(inRowBlks - rowBlks), 0);
            }
        } else {
            const uint32_t rowB = curN * static_cast<uint32_t>(cBytes);
            const uint64_t gap = inRowStrideB - rowB;
            if (ptrAl32 && gap <= 0xFFFFFFFFULL) {
                copy_gm_to_ubuf_align_b32(reinterpret_cast<__ubuf__ uint32_t*>(inBuf[p]),
                                          const_cast<__gm__ uint32_t*>(reinterpret_cast<__gm__ const uint32_t*>(xGm + inOff)),
                                          0, static_cast<uint16_t>(curM), rowB, 0, 0, static_cast<uint32_t>(gap), 0U);
            } else {
                for (uint32_t r = 0U; r < curM; ++r) {
                    RawLoad1D<1U>(inBuf[p] + static_cast<uint64_t>(r) * rowB, xGm + inOff + r * inRowStrideB, rowB);
                }
            }
        }
        set_flag(PIPE_MTE2, PIPE_V, ev);
        inUsed[p] = true;

        if (outUsed[p]) wait_flag(PIPE_MTE3, PIPE_V, ev);
        wait_flag(PIPE_MTE2, PIPE_V, ev);
        UbBlockTranspose(outBuf[p], inBuf[p], curM, curN, cBlks);
        set_flag(PIPE_V, PIPE_MTE2, ev);
        set_flag(PIPE_V, PIPE_MTE3, ev);
        outUsed[p] = true;

        wait_flag(PIPE_V, PIPE_MTE3, ev);
        if (__builtin_expect(fastStore, 1)) {
            const uint16_t rowBlks = static_cast<uint16_t>(curM * cBlks);
            if (curN == 1U || curM == M) {
                copy_ubuf_to_gm(yGm + outOff, outBuf[p],
                                0, 1, static_cast<uint16_t>(curN * rowBlks), 0, 0);
            } else {
                copy_ubuf_to_gm(yGm + outOff, outBuf[p],
                                0, static_cast<uint16_t>(curN), rowBlks,
                                0, static_cast<uint16_t>(outRowBlks - rowBlks));
            }
        } else {
            const uint32_t rowB = curM * static_cast<uint32_t>(cBytes);
            const uint64_t gap = outRowStrideB - rowB;
            if (ptrAl32 && gap <= 0xFFFFFFFFULL) {
                copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ uint32_t*>(yGm + outOff),
                                          reinterpret_cast<__ubuf__ uint32_t*>(outBuf[p]),
                                          0, static_cast<uint16_t>(curN), rowB, 0, 0, 0U, static_cast<uint32_t>(gap));
            } else {
                for (uint32_t r = 0U; r < curN; ++r) {
                    RawStore1D<1U>(yGm + outOff + r * outRowStrideB, outBuf[p] + static_cast<uint64_t>(r) * rowB, rowB);
                }
            }
        }
        set_flag(PIPE_MTE3, PIPE_V, ev);

        p ^= 1U;
        if (++ni == nNTiles) {
            ni = 0U;
            if (++mi == nMTiles) {
                mi = 0U;
                ++plane;
                if (t + 1ULL < tEnd && outerRank > 0U) {
                    planeInOff = fastContig32 ? (plane * planeBytes)
                                              : DecodeOuterPlaneInBytes(td, outerRank, plane);
                }
            }
        }
    }
    if (inUsed[0])  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    if (inUsed[1])  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    if (outUsed[0]) wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    if (outUsed[1]) wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
}

// ============================================================================
// TEMPLATE 3: CTD_TPL_PLANE_GATHER (100% PURE LEAF — only entry-point tail calls!)
//   subMode 0/1: Short unaligned BMNC & Skinny-Row (tN tiled / wholeIn)
//   subMode 2:   Skinny-Col Gather (tail call)
//   subMode 3/4: Multi-Group Host-Planned Batch-K Gather (tail call)
//   subMode 5:   Tiled-M 1D-Burst BMNC Gather (slays M>4095, unaligned BERT h40/h36/h24, un_nonb_98k_s!)
// ============================================================================
__aicore__ inline bool ReplicateGroupIdx(__ubuf__ uint32_t* idxUb, __ubuf__ uint32_t* scratchUb,
                                         __ubuf__ uint32_t* mask0, uint32_t groupElems,
                                         uint32_t K, uint32_t stepScaled)
{
    if (K <= 1U) return false;
    const uint32_t gAl = AlignUpU32(groupElems, 8U);
    if (groupElems == gAl) {
        DoubleRowsI32(reinterpret_cast<__ubuf__ int32_t*>(idxUb), groupElems, K, static_cast<int32_t>(stepScaled));
        return false;
    }
    VecAddsI32(reinterpret_cast<__ubuf__ int32_t*>(scratchUb),
               reinterpret_cast<__ubuf__ int32_t*>(idxUb), 0, groupElems);
    pipe_barrier(PIPE_V);
    DoubleRowsI32(reinterpret_cast<__ubuf__ int32_t*>(scratchUb), gAl, K, static_cast<int32_t>(stepScaled));
    PackRowsU32(idxUb, scratchUb, mask0, K, groupElems, gAl);
    return true;
}

__aicore__ inline __attribute__((noinline, cold)) void RunMultiGroupGather(
    GM_ADDR x, GM_ADDR y, GM_ADDR tiling)
{
    auto const* td = reinterpret_cast<__gm__ const ConfusionTransposeDTilingData*>(tiling);
    const uint32_t meta0 = td->meta0;
    const uint32_t subMode = (meta0 >> 10) & 0xFU;
    const bool dblBuf = ((meta0 >> 14) & 1U) != 0U;
    const bool multiAxis = ((meta0 >> 15) & 1U) != 0U;
    const uint32_t blockDim = meta0 >> 16;
    const uint32_t gElemW = td->p0;
    const uint32_t groupElems = td->p1;
    const uint32_t groupBytes = td->p2;
    const uint32_t groups = td->p3;
    const uint32_t groupStrideScaled = td->p4;
    const uint32_t p5Val = td->p5;
    const uint32_t K = p5Val & 0xFFFFU;
    const uint32_t outerAxes = p5Val >> 16;

    uint32_t gBeg = 0U, gEnd = 0U;
    const bool slab = subMode == 7U;
    if (slab) {
        const uint32_t t = GetBlockIdx(), parts = td->aux0, extent = td->aux1;
        const uint32_t base = (t / parts) * extent;
        gBeg = base + (t % parts) * K;
        gEnd = MinU32(base + extent, gBeg + K);
    } else {
        CoreRangeU32(groups, static_cast<uint32_t>(GetBlockIdx()), blockDim, gBeg, gEnd);
    }
    if (gBeg >= gEnd) return;

    auto* xGm = reinterpret_cast<__gm__ const uint8_t*>(x);
    auto* yGm = reinterpret_cast<__gm__ uint8_t*>(y);
    auto* offGm = reinterpret_cast<__gm__ const uint8_t*>(tiling) +
                  (multiAxis ? static_cast<uint32_t>(sizeof(ConfusionTransposeDTilingData)) : CTD_TINY_OFFSETS_OFFSET);
    auto* ub = reinterpret_cast<__ubuf__ uint8_t*>(get_imm(0));
    auto* mask0 = reinterpret_cast<__ubuf__ uint32_t*>(ub + UB_MASK0_OFFSET);
    const uint32_t idxBytesAl1 = AlignUpU32((slab ? K : 1U) * groupElems * 4U, 32U);
    const uint32_t idxSz = AlignUpU32(AlignUpU32((K * groupElems) << 2, 32U), 128U);

    if (subMode == 3U) {
        const uint32_t bufSz = AlignUpU32(K * groupBytes, 128U);
        __ubuf__ uint8_t* inBuf[2] = {ub, dblBuf ? (ub + bufSz) : ub};
        const uint32_t outBase = dblBuf ? (2U * bufSz) : bufSz;
        __ubuf__ uint8_t* outBuf[2] = {ub + outBase, dblBuf ? (ub + outBase + bufSz) : (ub + outBase)};
        const uint32_t idxBase = outBase + (dblBuf ? (2U * bufSz) : bufSz);
        auto* idxUb = reinterpret_cast<__ubuf__ uint32_t*>(ub + idxBase);
        auto* wideInUb = reinterpret_cast<__ubuf__ half*>(ub + idxBase + idxSz);
        auto* wideOutUb = wideInUb + bufSz;

        RawLoad1D<4U>(reinterpret_cast<__ubuf__ uint8_t*>(idxUb), offGm, idxBytesAl1);
        if (K > 1U) {
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
            const uint32_t stepScaled = (gElemW == 1U) ? (groupBytes << 1) : groupBytes;
            if (ReplicateGroupIdx(idxUb, reinterpret_cast<__ubuf__ uint32_t*>(ub), mask0, groupElems, K, stepScaled)) {
                set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
                wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
            }
        } else {
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
        }

        bool inUsed[2] = {false, false};
        bool outUsed[2] = {false, false};
        uint32_t p = 0U;
        for (uint32_t g = gBeg; g < gEnd; g += K) {
            const uint32_t curK = MinU32(K, gEnd - g);
            const uint32_t curBytes = curK * groupBytes;
            const uint32_t curElems = curK * groupElems;
            const event_t ev = (p == 0U) ? EVENT_ID0 : EVENT_ID1;
            if (inUsed[p]) wait_flag(PIPE_V, PIPE_MTE2, ev);
            RawLoad1D<1U>(inBuf[p], xGm + static_cast<uint64_t>(g) * groupBytes, curBytes);
            set_flag(PIPE_MTE2, PIPE_V, ev);
            inUsed[p] = true;

            if (outUsed[p]) wait_flag(PIPE_MTE3, PIPE_V, ev);
            if (K == 1U && g == gBeg) wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
            wait_flag(PIPE_MTE2, PIPE_V, ev);
            if (gElemW == 4U) {
                VecGatherU32(reinterpret_cast<__ubuf__ uint32_t*>(outBuf[p]),
                             static_cast<uint32_t>(reinterpret_cast<uint64_t>(inBuf[p])), idxUb, curElems);
            } else if (gElemW == 2U) {
                VecGatherB16(reinterpret_cast<__ubuf__ uint16_t*>(outBuf[p]),
                             static_cast<uint32_t>(reinterpret_cast<uint64_t>(inBuf[p])), idxUb, curElems);
            } else {
                if (g > gBeg) pipe_barrier(PIPE_V);
                ConvS8ToF16(wideInUb, reinterpret_cast<__ubuf__ int8_t*>(inBuf[p]), curBytes);
                pipe_barrier(PIPE_V);
                VecGatherB16(reinterpret_cast<__ubuf__ uint16_t*>(wideOutUb),
                             static_cast<uint32_t>(reinterpret_cast<uint64_t>(wideInUb)), idxUb, curElems);
                pipe_barrier(PIPE_V);
                ConvF16ToS8(reinterpret_cast<__ubuf__ int8_t*>(outBuf[p]), wideOutUb, curElems);
            }
            set_flag(PIPE_V, PIPE_MTE2, ev);
            set_flag(PIPE_V, PIPE_MTE3, ev);
            outUsed[p] = true;

            wait_flag(PIPE_V, PIPE_MTE3, ev);
            RawStore1D<1U>(yGm + static_cast<uint64_t>(g) * groupBytes, outBuf[p], curBytes);
            set_flag(PIPE_MTE3, PIPE_V, ev);
            if (dblBuf) p ^= 1U;
        }
        if (inUsed[0])  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        if (inUsed[1])  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
        if (outUsed[0]) wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        if (outUsed[1]) wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
        ResetVecMask();
        return;
    }

    const uint32_t totalBytes = td->totalBytes32;
    const uint32_t inSz = AlignUpU32(totalBytes, 128U);
    const uint32_t outSz = AlignUpU32(K * groupBytes, 128U);
    auto* inUb = ub;
    __ubuf__ uint8_t* outs[2] = {ub + inSz, dblBuf ? (ub + inSz + outSz) : (ub + inSz)};
    const uint32_t idxBase = inSz + (dblBuf ? (2U * outSz) : outSz);
    auto* idxUb = reinterpret_cast<__ubuf__ uint32_t*>(ub + idxBase);
    auto* wideInUb = reinterpret_cast<__ubuf__ half*>(ub + idxBase + idxSz);
    auto* wideOutUb = wideInUb + inSz;

    RawLoad1D<1U>(inUb, xGm, totalBytes);
    RawLoad1D<4U>(reinterpret_cast<__ubuf__ uint8_t*>(idxUb), offGm, idxBytesAl1);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    if (K > 1U && !slab) {
        ReplicateGroupIdx(idxUb, reinterpret_cast<__ubuf__ uint32_t*>(outs[0]),
                          mask0, groupElems, K, groupStrideScaled);
        pipe_barrier(PIPE_V);
    }
    if (gElemW == 1U) {
        ConvS8ToF16(wideInUb, reinterpret_cast<__ubuf__ int8_t*>(inUb), totalBytes);
        pipe_barrier(PIPE_V);
    }
    const uint32_t srcBaseAddr = static_cast<uint32_t>(
        reinterpret_cast<uint64_t>((gElemW == 1U) ? reinterpret_cast<__ubuf__ uint8_t*>(wideInUb) : inUb));

    uint32_t mDims[CONFUSION_TRANSPOSE_MAX_DIMS];
    uint32_t mStrides[CONFUSION_TRANSPOSE_MAX_DIMS];
    uint32_t mCoord[CONFUSION_TRANSPOSE_MAX_DIMS];
    uint32_t curGroupInOff = 0U;
    if (__builtin_expect(multiAxis, 0)) {
        for (uint32_t a = 0U; a < outerAxes; ++a) {
            mDims[a] = static_cast<uint32_t>(td->outDims[a]);
            mStrides[a] = static_cast<uint32_t>(td->inputStrides[a]);
        }
        uint32_t remG = gBeg;
        for (int32_t a = static_cast<int32_t>(outerAxes) - 1; a >= 0; --a) {
            const uint32_t d = mDims[a];
            const uint32_t c = remG % d;
            remG /= d;
            mCoord[a] = c;
            curGroupInOff += c * mStrides[a];
        }
    }

    bool used[2] = {false, false};
    uint32_t p = 0U;
    for (uint32_t g = gBeg; g < gEnd; g += K) {
        const uint32_t curK = MinU32(K, gEnd - g);
        const uint32_t curBytes = curK * groupBytes;
        const uint32_t curElems = curK * groupElems;
        const event_t ev = (p == 0U) ? EVENT_ID0 : EVENT_ID1;
        if (used[p]) wait_flag(PIPE_MTE3, PIPE_V, ev);
        const uint32_t curAddr = srcBaseAddr + (multiAxis ? curGroupInOff : (g * groupStrideScaled));
        if (gElemW == 4U) {
            VecGatherU32(reinterpret_cast<__ubuf__ uint32_t*>(outs[p]), curAddr, idxUb, curElems);
        } else if (gElemW == 2U) {
            VecGatherB16(reinterpret_cast<__ubuf__ uint16_t*>(outs[p]), curAddr, idxUb, curElems);
        } else {
            if (g > gBeg) pipe_barrier(PIPE_V);
            VecGatherB16(reinterpret_cast<__ubuf__ uint16_t*>(wideOutUb), curAddr, idxUb, curElems);
            pipe_barrier(PIPE_V);
            ConvF16ToS8(reinterpret_cast<__ubuf__ int8_t*>(outs[p]), wideOutUb, curElems);
        }
        set_flag(PIPE_V, PIPE_MTE3, ev);
        wait_flag(PIPE_V, PIPE_MTE3, ev);
        RawStore1D<1U>(yGm + static_cast<uint64_t>(g) * groupBytes, outs[p], curBytes);
        set_flag(PIPE_MTE3, PIPE_V, ev);
        used[p] = true;
        if (dblBuf) p ^= 1U;
        if (__builtin_expect(multiAxis && g + K < gEnd, 0)) {
            const uint32_t lastA = outerAxes - 1U;
            mCoord[lastA] += K;
            curGroupInOff += K * mStrides[lastA];
            for (int32_t a = static_cast<int32_t>(lastA); a >= 0; --a) {
                if (mCoord[a] < mDims[a]) break;
                curGroupInOff -= mDims[a] * mStrides[a];
                mCoord[a] = 0U;
                if (a > 0) {
                    mCoord[a - 1] += 1U;
                    curGroupInOff += mStrides[a - 1];
                }
            }
        }
    }
    if (used[0]) wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    if (used[1]) wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
    ResetVecMask();
}

__aicore__ inline __attribute__((noinline)) void RunSkinnyColGather(
    GM_ADDR x, GM_ADDR y, GM_ADDR tiling)
{
    auto const* td = reinterpret_cast<__gm__ const ConfusionTransposeDTilingData*>(tiling);
    const uint32_t meta0 = td->meta0;
    const bool dblBuf = ((meta0 >> 14) & 1U) != 0U;
    const bool outerContig = ((meta0 >> 15) & 1U) != 0U;
    const uint32_t blockDim = meta0 >> 16;
    const uint32_t tasks32 = td->totalBytes32;
    const uint32_t rows = td->p0;
    const uint32_t p1 = td->p1;
    const uint32_t cols = p1 & 0xFFFFU;
    const uint32_t elemBytes = (p1 >> 16) & 0xFFU;
    const uint32_t outerRank = (p1 >> 24) & 0xFU;
    const uint32_t tR = td->p2;
    const uint32_t outRowPitch = td->p3;
    const uint32_t nRTiles = td->p4;

    uint64_t tBeg = 0ULL, tEnd = 0ULL;
    uint64_t plane = 0ULL;
    uint32_t ri = 0U;
    if (__builtin_expect(tasks32 != 0U, 1)) {
        uint32_t b32 = 0U, e32 = 0U;
        CoreRangeU32(tasks32, static_cast<uint32_t>(GetBlockIdx()), blockDim, b32, e32);
        if (b32 >= e32) return;
        tBeg = b32; tEnd = e32;
        plane = b32 / nRTiles;
        ri = b32 % nRTiles;
    } else {
        CoreRangeU64(td->taskNum, static_cast<uint64_t>(GetBlockIdx()), static_cast<uint64_t>(blockDim), tBeg, tEnd);
        if (tBeg >= tEnd) return;
        plane = tBeg / nRTiles;
        ri = static_cast<uint32_t>(tBeg % nRTiles);
    }

    const uint32_t inBufSz = AlignUpU32(tR * cols * elemBytes, 128U);
    const uint32_t outBufSz = AlignUpU32(cols * outRowPitch, 128U);
    const uint32_t idxElems = (elemBytes == 8U) ? (tR << 1) : tR;
    const uint32_t idxBufSz = AlignUpU32(idxElems << 2, 128U);

    auto* ub = reinterpret_cast<__ubuf__ uint8_t*>(get_imm(0));
    __ubuf__ uint8_t* inBuf[2] = {ub, dblBuf ? (ub + inBufSz) : ub};
    const uint32_t outBaseOff = dblBuf ? (2U * inBufSz) : inBufSz;
    __ubuf__ uint8_t* outBuf[2] = {ub + outBaseOff, dblBuf ? (ub + outBaseOff + outBufSz) : (ub + outBaseOff)};
    const uint32_t idxBaseOff = outBaseOff + (dblBuf ? (2U * outBufSz) : outBufSz);
    auto* idxUb = reinterpret_cast<__ubuf__ uint32_t*>(ub + idxBaseOff);
    auto* wideInUb = reinterpret_cast<__ubuf__ half*>(ub + idxBaseOff + idxBufSz);
    auto* wideOutUb = wideInUb + inBufSz;

    auto* xGm = reinterpret_cast<__gm__ const uint8_t*>(x);
    auto* yGm = reinterpret_cast<__gm__ uint8_t*>(y);
    const uint64_t outGmRowStrideB = static_cast<uint64_t>(rows) * elemBytes;
    const uint64_t planeBytes = static_cast<uint64_t>(cols) * outGmRowStrideB;
    uint64_t planeInOff = (outerRank == 0U) ? 0ULL
                        : (outerContig ? (plane * planeBytes)
                                       : DecodeOuterPlaneInBytes(td, outerRank, plane));

    // Overlap tile-0 GM->UB load with idxUb vector generation!
    bool inUsed[2] = {false, false};
    bool outUsed[2] = {false, false};
    {
        const uint32_t r00 = ri * tR;
        const uint32_t curR0 = MinU32(tR, rows - r00);
        const uint64_t inOff0 = planeInOff + static_cast<uint64_t>(r00) * cols * elemBytes;
        RawLoad1D<1U>(inBuf[0], xGm + inOff0, curR0 * cols * elemBytes);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        inUsed[0] = true;
    }

    if (elemBytes == 8U) {
        auto* dst64 = reinterpret_cast<__ubuf__ uint64_t*>(idxUb);
        const uint32_t step = cols << 3;
        const uint32_t s2 = step + step;
        const uint32_t s3 = s2 + step;
        dst64[0] = (static_cast<uint64_t>(4U) << 32);
        dst64[1] = static_cast<uint64_t>(step) | (static_cast<uint64_t>(step + 4U) << 32);
        dst64[2] = static_cast<uint64_t>(s2) | (static_cast<uint64_t>(s2 + 4U) << 32);
        dst64[3] = static_cast<uint64_t>(s3) | (static_cast<uint64_t>(s3 + 4U) << 32);
        set_flag(PIPE_S, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
        if (tR > 4U) {
            DoubleRowsI32(reinterpret_cast<__ubuf__ int32_t*>(idxUb), 8U, (tR + 3U) >> 2, static_cast<int32_t>(step << 2));
        }
    } else {
        const uint32_t scale = (elemBytes == 4U) ? 4U : 2U;
        FillArithU32(idxUb, tR, cols * scale);
    }

    uint32_t p = 0U;

    for (uint64_t t = tBeg; t < tEnd; ++t) {
        const uint32_t r0 = ri * tR;
        const uint32_t curR = MinU32(tR, rows - r0);
        const uint32_t curInBytes = curR * cols * elemBytes;
        const uint64_t inOff = planeInOff + static_cast<uint64_t>(r0) * cols * elemBytes;
        const uint64_t outOff = plane * planeBytes + static_cast<uint64_t>(r0) * elemBytes;

        const event_t ev = (p == 0U) ? EVENT_ID0 : EVENT_ID1;
        if (t > tBeg) {
            if (inUsed[p]) wait_flag(PIPE_V, PIPE_MTE2, ev);
            RawLoad1D<1U>(inBuf[p], xGm + inOff, curInBytes);
            set_flag(PIPE_MTE2, PIPE_V, ev);
            inUsed[p] = true;
        }

        if (outUsed[p]) wait_flag(PIPE_MTE3, PIPE_V, ev);
        wait_flag(PIPE_MTE2, PIPE_V, ev);
        if (elemBytes == 4U) {
            const uint32_t inBase = static_cast<uint32_t>(reinterpret_cast<uint64_t>(inBuf[p]));
            for (uint32_t c = 0U; c < cols; ++c) {
                VecGatherU32(reinterpret_cast<__ubuf__ uint32_t*>(outBuf[p] + c * outRowPitch),
                             inBase + (c << 2), idxUb, curR);
            }
        } else if (elemBytes == 2U) {
            const uint32_t inBase = static_cast<uint32_t>(reinterpret_cast<uint64_t>(inBuf[p]));
            for (uint32_t c = 0U; c < cols; ++c) {
                VecGatherB16(reinterpret_cast<__ubuf__ uint16_t*>(outBuf[p] + c * outRowPitch),
                             inBase + (c << 1), idxUb, curR);
            }
        } else if (elemBytes == 8U) {
            const uint32_t inBase = static_cast<uint32_t>(reinterpret_cast<uint64_t>(inBuf[p]));
            for (uint32_t c = 0U; c < cols; ++c) {
                VecGatherU32(reinterpret_cast<__ubuf__ uint32_t*>(outBuf[p] + c * outRowPitch),
                             inBase + (c << 3), idxUb, curR << 1);
            }
        } else {
            if (t > tBeg) pipe_barrier(PIPE_V);
            ConvS8ToF16(wideInUb, reinterpret_cast<__ubuf__ int8_t*>(inBuf[p]), curInBytes);
            pipe_barrier(PIPE_V);
            const uint32_t inBase = static_cast<uint32_t>(reinterpret_cast<uint64_t>(wideInUb));
            for (uint32_t c = 0U; c < cols; ++c) {
                if (c > 0U) pipe_barrier(PIPE_V);
                VecGatherB16(reinterpret_cast<__ubuf__ uint16_t*>(wideOutUb),
                             inBase + (c << 1), idxUb, curR);
                pipe_barrier(PIPE_V);
                ConvF16ToS8(reinterpret_cast<__ubuf__ int8_t*>(outBuf[p] + c * outRowPitch), wideOutUb, curR);
            }
        }
        set_flag(PIPE_V, PIPE_MTE2, ev);
        set_flag(PIPE_V, PIPE_MTE3, ev);
        outUsed[p] = true;

        wait_flag(PIPE_V, PIPE_MTE3, ev);
        RawStore2D<1U>(yGm + outOff, outBuf[p], cols, curR * elemBytes, outGmRowStrideB, outRowPitch);
        set_flag(PIPE_MTE3, PIPE_V, ev);

        if (dblBuf) p ^= 1U;
        if (++ri == nRTiles) {
            ri = 0U;
            ++plane;
            if (t + 1ULL < tEnd && outerRank > 0U) {
                planeInOff = outerContig ? (plane * planeBytes)
                                         : DecodeOuterPlaneInBytes(td, outerRank, plane);
            }
        }
    }
    if (inUsed[0])  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    if (inUsed[1])  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    if (outUsed[0]) wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    if (outUsed[1]) wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
    ResetVecMask();
}

// NEW V4: Tiled-M 1D-Burst BMNC Gather (subMode == 5 in _3, 100% PURE LEAF!)
//   1D contiguous load of [curM, N, C] + shared 1-row [tM, cEff] gather + wide 32B-aligned store!
// Lean V4 Tiled-M 1D-Burst BMNC Gather (subMode == 5 in _3, 100% PURE LEAF!)
__aicore__ inline __attribute__((noinline)) void RunPlaneGatherTiledM(
    GM_ADDR x, GM_ADDR y, GM_ADDR tiling)
{
    auto const* td = reinterpret_cast<__gm__ const ConfusionTransposeDTilingData*>(tiling);
    const uint32_t meta0 = td->meta0;
    const bool dblBuf = ((meta0 >> 14) & 1U) != 0U;
    const bool outerContig = ((meta0 >> 15) & 1U) != 0U;
    const uint32_t blockDim = meta0 >> 16;
    const uint32_t tasks32 = td->totalBytes32;
    const uint32_t p0 = td->p0;
    const uint32_t tM = p0 & 0xFFFFU;
    const uint32_t N = p0 >> 16;
    const uint32_t M = td->p1;
    const uint32_t p2 = td->p2;
    const uint32_t cEff = p2 & 0xFFFFU;
    const uint32_t gElemW = (p2 >> 16) & 0xFFU;
    const uint32_t outerRank = (p2 >> 24) & 0xFU;
    const uint32_t p3 = td->p3;
    const uint32_t cBytes = p3 & 0xFFFFU;
    const uint32_t outRowPitch = p3 >> 16;
    const uint32_t nMTiles = td->p4;

    uint64_t tBeg = 0ULL, tEnd = 0ULL;
    uint64_t plane = 0ULL;
    uint32_t mi = 0U;
    if (__builtin_expect(tasks32 != 0U, 1)) {
        uint32_t b32 = 0U, e32 = 0U;
        CoreRangeU32(tasks32, static_cast<uint32_t>(GetBlockIdx()), blockDim, b32, e32);
        if (b32 >= e32) return;
        tBeg = b32; tEnd = e32;
        plane = b32 / nMTiles;
        mi = b32 % nMTiles;
    } else {
        CoreRangeU64(td->taskNum, static_cast<uint64_t>(GetBlockIdx()), static_cast<uint64_t>(blockDim), tBeg, tEnd);
        if (tBeg >= tEnd) return;
        plane = tBeg / nMTiles;
        mi = static_cast<uint32_t>(tBeg % nMTiles);
    }

    const uint32_t inRowStrideB32 = N * cBytes;
    const uint32_t inBufSz = AlignUpU32(tM * inRowStrideB32, 128U);
    const uint32_t outBufSz = AlignUpU32(N * outRowPitch, 128U);
    const uint32_t idxElems = tM * cEff;
    const uint32_t idxBufSz = AlignUpU32(idxElems << 2, 128U);

    auto* ub = reinterpret_cast<__ubuf__ uint8_t*>(get_imm(0));
    __ubuf__ uint8_t* inBuf[2] = {ub, dblBuf ? (ub + inBufSz) : ub};
    const uint32_t outBaseOff = dblBuf ? (2U * inBufSz) : inBufSz;
    __ubuf__ uint8_t* outBuf[2] = {ub + outBaseOff, dblBuf ? (ub + outBaseOff + outBufSz) : (ub + outBaseOff)};
    const uint32_t idxBaseOff = outBaseOff + (dblBuf ? (2U * outBufSz) : outBufSz);
    auto* idxUb = reinterpret_cast<__ubuf__ uint32_t*>(ub + idxBaseOff);
    auto* wideInUb = reinterpret_cast<__ubuf__ half*>(ub + idxBaseOff + idxBufSz);
    auto* wideOutUb = wideInUb + inBufSz;
    auto* mask0 = reinterpret_cast<__ubuf__ uint32_t*>(ub + UB_MASK0_OFFSET);
    auto* mask1 = reinterpret_cast<__ubuf__ uint32_t*>(ub + UB_MASK1_OFFSET);

    auto* xGm = reinterpret_cast<__gm__ const uint8_t*>(x);
    auto* yGm = reinterpret_cast<__gm__ uint8_t*>(y);
    const uint64_t outGmRowStrideB = static_cast<uint64_t>(M) * cBytes;
    const uint64_t planeBytes = static_cast<uint64_t>(N) * outGmRowStrideB;
    uint64_t planeInOff = (outerRank == 0U) ? 0ULL
                        : (outerContig ? (plane * planeBytes)
                                       : DecodeOuterPlaneInBytes(td, outerRank, plane));

    bool inUsed[2] = {false, false};
    bool outUsed[2] = {false, false};

    const uint32_t scale = (gElemW == 1U) ? 2U : 1U;
    const bool usedScratch = BuildPlaneIdx<true>(
        idxUb, reinterpret_cast<__ubuf__ uint32_t*>(ub), idxBaseOff >> 2, mask0, mask1,
        1U, tM, cEff, 0U, inRowStrideB32 * scale, gElemW * scale);
    if (usedScratch) {
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
    }

    uint32_t p = 0U;

    for (uint64_t t = tBeg; t < tEnd; ++t) {
        const uint32_t m0 = mi * tM;
        const uint32_t curM = MinU32(tM, M - m0);
        const uint32_t curInBytes = curM * inRowStrideB32;
        const uint32_t curOutRowB = curM * cBytes;
        const uint32_t curElems = curM * cEff;
        const uint64_t inOff = planeInOff + static_cast<uint64_t>(m0) * inRowStrideB32;
        const uint64_t outOff = plane * planeBytes + static_cast<uint64_t>(m0) * cBytes;

        const event_t ev = (p == 0U) ? EVENT_ID0 : EVENT_ID1;
        if (inUsed[p]) wait_flag(PIPE_V, PIPE_MTE2, ev);
        RawLoad1D<1U>(inBuf[p], xGm + inOff, curInBytes);
        set_flag(PIPE_MTE2, PIPE_V, ev);
        inUsed[p] = true;

        if (outUsed[p]) wait_flag(PIPE_MTE3, PIPE_V, ev);
        wait_flag(PIPE_MTE2, PIPE_V, ev);
        if (gElemW == 4U) {
            const uint32_t inBase = static_cast<uint32_t>(reinterpret_cast<uint64_t>(inBuf[p]));
            for (uint32_t n = 0U; n < N; ++n) {
                VecGatherU32(reinterpret_cast<__ubuf__ uint32_t*>(outBuf[p] + n * outRowPitch),
                             inBase + n * cBytes, idxUb, curElems);
            }
        } else if (gElemW == 2U) {
            const uint32_t inBase = static_cast<uint32_t>(reinterpret_cast<uint64_t>(inBuf[p]));
            for (uint32_t n = 0U; n < N; ++n) {
                VecGatherB16(reinterpret_cast<__ubuf__ uint16_t*>(outBuf[p] + n * outRowPitch),
                             inBase + n * cBytes, idxUb, curElems);
            }
        } else {
            if (t > tBeg) pipe_barrier(PIPE_V);
            ConvS8ToF16(wideInUb, reinterpret_cast<__ubuf__ int8_t*>(inBuf[p]), curInBytes);
            pipe_barrier(PIPE_V);
            const uint32_t inBase = static_cast<uint32_t>(reinterpret_cast<uint64_t>(wideInUb));
            const uint32_t cStep = cBytes << 1;
            for (uint32_t n = 0U; n < N; ++n) {
                if (n > 0U) pipe_barrier(PIPE_V);
                VecGatherB16(reinterpret_cast<__ubuf__ uint16_t*>(wideOutUb),
                             inBase + n * cStep, idxUb, curElems);
                pipe_barrier(PIPE_V);
                ConvF16ToS8(reinterpret_cast<__ubuf__ int8_t*>(outBuf[p] + n * outRowPitch), wideOutUb, curOutRowB);
            }
        }
        set_flag(PIPE_V, PIPE_MTE2, ev);
        set_flag(PIPE_V, PIPE_MTE3, ev);
        outUsed[p] = true;

        wait_flag(PIPE_V, PIPE_MTE3, ev);
        RawStore2D<1U>(yGm + outOff, outBuf[p], N, curOutRowB, outGmRowStrideB, outRowPitch);
        set_flag(PIPE_MTE3, PIPE_V, ev);

        if (dblBuf) p ^= 1U;
        if (++mi == nMTiles) {
            mi = 0U;
            ++plane;
            if (t + 1ULL < tEnd && outerRank > 0U) {
                planeInOff = outerContig ? (plane * planeBytes)
                                         : DecodeOuterPlaneInBytes(td, outerRank, plane);
            }
        }
    }
    if (inUsed[0])  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    if (inUsed[1])  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    if (outUsed[0]) wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    if (outUsed[1]) wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
    ResetVecMask();
}

// Extended Tiled-M Gather (subMode == 6 in _3): unaligned QKV, 4D 2103, and 2D M>4095 & N>64!
__aicore__ inline __attribute__((noinline)) void RunPlaneGatherExt(
    GM_ADDR x, GM_ADDR y, GM_ADDR tiling)
{
    auto const* td = reinterpret_cast<__gm__ const ConfusionTransposeDTilingData*>(tiling);
    const uint32_t meta0 = td->meta0;
    const bool dblBuf = ((meta0 >> 14) & 1U) != 0U;
    const bool outerContig = ((meta0 >> 15) & 1U) != 0U;
    const uint32_t blockDim = meta0 >> 16;
    const uint32_t tasks32 = td->totalBytes32;
    const uint32_t p0 = td->p0;
    const uint32_t tM = p0 & 0xFFFFU;
    const uint32_t tN = p0 >> 16;
    const uint32_t M = td->p1;
    const uint32_t p2 = td->p2;
    const uint32_t cEff = p2 & 0xFFFFU;
    const uint32_t gElemW = (p2 >> 16) & 0xFFU;
    const uint32_t outerRank = (p2 >> 24) & 0xFU;
    const uint32_t p3 = td->p3;
    const uint32_t cBytes = p3 & 0xFFFFU;
    const uint32_t outRowPitch = p3 >> 16;
    const uint32_t nMTiles = td->p4;
    const uint32_t qkvPack = td->p5;
    const uint32_t qDim = qkvPack & 0xFFFFU;
    const uint32_t bDim = qkvPack >> 16;
    const bool is2103 = (qDim == 0xFFFFU);
    const bool isQkv = (qDim != 0U && !is2103);
    const uint64_t aux0 = td->aux0;
    const bool is2D = (aux0 != 0ULL);
    const uint32_t fullN = is2D ? static_cast<uint32_t>(aux0 & 0xFFFFFFFFULL) : tN;
    const uint32_t nNTiles = is2D ? static_cast<uint32_t>(aux0 >> 32) : 1U;

    uint64_t tBeg = 0ULL, tEnd = 0ULL;
    uint64_t plane = 0ULL;
    uint32_t mi = 0U, ni = 0U;
    if (__builtin_expect(tasks32 != 0U, 1)) {
        uint32_t b32 = 0U, e32 = 0U;
        CoreRangeU32(tasks32, static_cast<uint32_t>(GetBlockIdx()), blockDim, b32, e32);
        if (b32 >= e32) return;
        tBeg = b32; tEnd = e32;
        uint32_t tmp = b32;
        ni = tmp % nNTiles; tmp /= nNTiles;
        mi = tmp % nMTiles;
        plane = tmp / nMTiles;
    } else {
        CoreRangeU64(td->taskNum, static_cast<uint64_t>(GetBlockIdx()), static_cast<uint64_t>(blockDim), tBeg, tEnd);
        if (tBeg >= tEnd) return;
        uint64_t tmp = tBeg;
        ni = static_cast<uint32_t>(tmp % nNTiles); tmp /= nNTiles;
        mi = static_cast<uint32_t>(tmp % nMTiles);
        plane = tmp / nMTiles;
    }

    const uint32_t inUbRowPitch = (is2D || is2103) ? AlignUpU32(tN * cBytes, 32U) : (tN * cBytes);
    const uint64_t fullInRowStrideB = is2103 ? (static_cast<uint64_t>(bDim) * tN * cBytes)
                                             : (static_cast<uint64_t>(fullN) * cBytes);
    const uint32_t inBufSz = AlignUpU32(tM * inUbRowPitch, 128U);
    const uint32_t outBufSz = AlignUpU32(tN * outRowPitch, 128U);
    const uint32_t idxElems = tM * cEff;
    const uint32_t idxBufSz = AlignUpU32(idxElems << 2, 128U);

    auto* ub = reinterpret_cast<__ubuf__ uint8_t*>(get_imm(0));
    __ubuf__ uint8_t* inBuf[2] = {ub, dblBuf ? (ub + inBufSz) : ub};
    const uint32_t outBaseOff = dblBuf ? (2U * inBufSz) : inBufSz;
    __ubuf__ uint8_t* outBuf[2] = {ub + outBaseOff, dblBuf ? (ub + outBaseOff + outBufSz) : (ub + outBaseOff)};
    const uint32_t idxBaseOff = outBaseOff + (dblBuf ? (2U * outBufSz) : outBufSz);
    auto* idxUb = reinterpret_cast<__ubuf__ uint32_t*>(ub + idxBaseOff);
    auto* wideInUb = reinterpret_cast<__ubuf__ half*>(ub + idxBaseOff + idxBufSz);
    auto* wideOutUb = wideInUb + inBufSz;
    auto* mask0 = reinterpret_cast<__ubuf__ uint32_t*>(ub + UB_MASK0_OFFSET);
    auto* mask1 = reinterpret_cast<__ubuf__ uint32_t*>(ub + UB_MASK1_OFFSET);

    auto* xGm = reinterpret_cast<__gm__ const uint8_t*>(x);
    auto* yGm = reinterpret_cast<__gm__ uint8_t*>(y);
    const uint64_t outGmRowStrideB = static_cast<uint64_t>(M) * cBytes;
    const uint64_t out2103RowStrideB = static_cast<uint64_t>(bDim) * outGmRowStrideB;
    const uint64_t planeBytes = static_cast<uint64_t>(fullN) * outGmRowStrideB;
    uint64_t planeInOff = (is2103 || outerRank == 0U) ? 0ULL
                        : (outerContig ? (plane * planeBytes)
                                       : DecodeOuterPlaneInBytes(td, outerRank, plane));

    bool inUsed[2] = {false, false};
    bool outUsed[2] = {false, false};

    const uint32_t scale = (gElemW == 1U) ? 2U : 1U;
    const bool usedScratch = BuildPlaneIdx<true>(
        idxUb, reinterpret_cast<__ubuf__ uint32_t*>(ub), idxBaseOff >> 2, mask0, mask1,
        1U, tM, cEff, 0U, inUbRowPitch * scale, gElemW * scale);
    if (usedScratch) {
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
    }

    uint32_t p = 0U;

    for (uint64_t t = tBeg; t < tEnd; ++t) {
        const uint32_t m0 = mi * tM;
        const uint32_t n0 = ni * tN;
        const uint32_t curM = MinU32(tM, M - m0);
        const uint32_t curN = MinU32(tN, fullN - n0);
        const uint32_t curInUbBytes = curM * inUbRowPitch;
        const uint32_t curOutRowB = curM * cBytes;
        const uint32_t curElems = curM * cEff;

        const event_t ev = (p == 0U) ? EVENT_ID0 : EVENT_ID1;
        if (inUsed[p]) wait_flag(PIPE_V, PIPE_MTE2, ev);
        if (is2103) {
            const uint64_t inOff = plane * (static_cast<uint64_t>(tN) * cBytes) + static_cast<uint64_t>(m0) * fullInRowStrideB;
            RawLoad2D<1U>(inBuf[p], xGm + inOff, curM, tN * cBytes, fullInRowStrideB, inUbRowPitch);
        } else if (!is2D) {
            const uint64_t inOff = planeInOff + static_cast<uint64_t>(m0) * fullInRowStrideB;
            RawLoad1D<1U>(inBuf[p], xGm + inOff, curInUbBytes);
        } else {
            const uint64_t inOff = planeInOff + static_cast<uint64_t>(m0) * fullInRowStrideB + static_cast<uint64_t>(n0) * cBytes;
            RawLoad2D<1U>(inBuf[p], xGm + inOff, curM, curN * cBytes, fullInRowStrideB, inUbRowPitch);
        }
        set_flag(PIPE_MTE2, PIPE_V, ev);
        inUsed[p] = true;

        if (outUsed[p]) wait_flag(PIPE_MTE3, PIPE_V, ev);
        wait_flag(PIPE_MTE2, PIPE_V, ev);
        if (gElemW == 4U) {
            const uint32_t inBase = static_cast<uint32_t>(reinterpret_cast<uint64_t>(inBuf[p]));
            for (uint32_t n = 0U; n < curN; ++n) {
                VecGatherU32(reinterpret_cast<__ubuf__ uint32_t*>(outBuf[p] + n * outRowPitch),
                             inBase + n * cBytes, idxUb, curElems);
            }
        } else if (gElemW == 2U) {
            const uint32_t inBase = static_cast<uint32_t>(reinterpret_cast<uint64_t>(inBuf[p]));
            for (uint32_t n = 0U; n < curN; ++n) {
                VecGatherB16(reinterpret_cast<__ubuf__ uint16_t*>(outBuf[p] + n * outRowPitch),
                             inBase + n * cBytes, idxUb, curElems);
            }
        } else {
            if (t > tBeg) pipe_barrier(PIPE_V);
            ConvS8ToF16(wideInUb, reinterpret_cast<__ubuf__ int8_t*>(inBuf[p]), curInUbBytes);
            pipe_barrier(PIPE_V);
            const uint32_t inBase = static_cast<uint32_t>(reinterpret_cast<uint64_t>(wideInUb));
            const uint32_t cStep = cBytes << 1;
            for (uint32_t n = 0U; n < curN; ++n) {
                if (n > 0U) pipe_barrier(PIPE_V);
                VecGatherB16(reinterpret_cast<__ubuf__ uint16_t*>(wideOutUb),
                             inBase + n * cStep, idxUb, curElems);
                pipe_barrier(PIPE_V);
                ConvF16ToS8(reinterpret_cast<__ubuf__ int8_t*>(outBuf[p] + n * outRowPitch), wideOutUb, curOutRowB);
            }
        }
        set_flag(PIPE_V, PIPE_MTE2, ev);
        set_flag(PIPE_V, PIPE_MTE3, ev);
        outUsed[p] = true;

        wait_flag(PIPE_V, PIPE_MTE3, ev);
        if (is2103) {
            const uint64_t yOff = plane * outGmRowStrideB + static_cast<uint64_t>(m0) * cBytes;
            RawStore2D<1U>(yGm + yOff, outBuf[p], tN, curOutRowB, out2103RowStrideB, outRowPitch);
        } else if (isQkv) {
            const uint32_t hDim = tN / qDim;
            const uint64_t bhOutBytes = static_cast<uint64_t>(hDim) * outGmRowStrideB;
            for (uint32_t q = 0U; q < qDim; ++q) {
                const uint64_t yOff = (static_cast<uint64_t>(q) * bDim + plane) * bhOutBytes + static_cast<uint64_t>(m0) * cBytes;
                RawStore2D<1U>(yGm + yOff, outBuf[p] + static_cast<uint64_t>(q) * hDim * outRowPitch,
                               hDim, curOutRowB, outGmRowStrideB, outRowPitch);
            }
        } else {
            const uint64_t outOff = plane * planeBytes + static_cast<uint64_t>(n0) * outGmRowStrideB + static_cast<uint64_t>(m0) * cBytes;
            RawStore2D<1U>(yGm + outOff, outBuf[p], curN, curOutRowB, outGmRowStrideB, outRowPitch);
        }
        set_flag(PIPE_MTE3, PIPE_V, ev);

        if (dblBuf) p ^= 1U;
        if (++ni == nNTiles) {
            ni = 0U;
            if (++mi == nMTiles) {
                mi = 0U;
                ++plane;
                if (t + 1ULL < tEnd && !is2103 && outerRank > 0U) {
                    planeInOff = outerContig ? (plane * planeBytes)
                                             : DecodeOuterPlaneInBytes(td, outerRank, plane);
                }
            }
        }
    }
    if (inUsed[0])  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    if (inUsed[1])  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    if (outUsed[0]) wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    if (outUsed[1]) wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
    ResetVecMask();
}

__aicore__ inline void RunPlaneGather(GM_ADDR x, GM_ADDR y, GM_ADDR tiling)
{
    auto const* td = reinterpret_cast<__gm__ const ConfusionTransposeDTilingData*>(tiling);
    PreloadTiling0(td);

    const uint32_t meta0 = td->meta0;
    const uint32_t subMode = (meta0 >> 10) & 0xFU;
    if (subMode == 12U) {
        const uint32_t id = GetBlockIdx(), desc = td->p0, elem = desc & 255U;
        const uint32_t stride = td->p1 & 65535U, extent = td->p2 & 65535U;
        const uint32_t splits = td->p4, outer = id / splits;
        const uint32_t span = td->p2 >> 16, first = (id % splits) * span;
        const uint32_t groups = MinU32(span, extent - first);
        const uint32_t bytes = groups * td->totalBytes32;
        const uint32_t base = outer * (td->p1 >> 16) + first * stride;
        const uint32_t units = bytes >> (elem >> 1);
        auto* src = reinterpret_cast<__ubuf__ uint8_t*>(get_imm(0));
        auto* dst = src + 32768U;
        auto* idx = reinterpret_cast<__ubuf__ uint32_t*>(src + 40960U);
        auto* wide = reinterpret_cast<__ubuf__ half*>(src + 49152U);
        auto* wideOut = wide + 32768U;
        set_mask_count();
        const uint32_t size = td->p5;
        copy_gm_to_ubuf_align_b8(src, x, 0, 1, size, 0, 0, 0U, 0U);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        copy_gm_to_ubuf_align_b32(idx, reinterpret_cast<__gm__ uint32_t*>(tiling + sizeof(ConfusionTransposeDTilingData)),
            0, 1, desc >> 16, 0, 0, 0U, 0U);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        if (elem == 1U) {
            set_vector_mask(0, size);
            vconv_s82f16(wide, reinterpret_cast<__ubuf__ int8_t*>(src), 1, 1, 1, 8, 4);
            pipe_barrier(PIPE_V);
        }
        set_vector_mask(0, units);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        if (elem == 4U)
            vgather(reinterpret_cast<__ubuf__ uint32_t*>(dst), idx, base, 8U, 1);
        else if (elem == 2U)
            vgather(reinterpret_cast<__ubuf__ uint16_t*>(dst), idx, base, 8U, 1);
        else {
            vgather(reinterpret_cast<__ubuf__ uint16_t*>(wideOut), idx, 49152U + 2U * base, 8U, 1);
            pipe_barrier(PIPE_V);
            vconv_f162s8r(reinterpret_cast<__ubuf__ int8_t*>(dst), wideOut, 1, 1, 1, 4, 8);
        }
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm_align_b8(y + (outer * extent + first) * td->totalBytes32, dst, 0, 1, bytes, 0, 0, 0U, 0U);
        ResetVecMask();
        return;
    }
    if (subMode == 9U) {
        const uint32_t id = GetBlockIdx(), spanBytes = td->totalBytes32, desc = td->p0;
        const bool last = id + 1 == (meta0 >> 16);
        const uint32_t bytes = last ? td->p3 : spanBytes;
        auto* ub = reinterpret_cast<__ubuf__ uint8_t*>(get_imm(0));
        auto* dst = ub + 32768;
        auto* idx = reinterpret_cast<__ubuf__ uint32_t*>(dst + 8192);
        copy_gm_to_ubuf_align_b8(ub, x + id * td->p1, 0, 1, last ? td->p4 : td->p2, 0, 0, 0U, 0U);
        copy_gm_to_ubuf_align_b32(idx, reinterpret_cast<__gm__ uint32_t*>(tiling + CTD_TINY_OFFSETS_OFFSET),
                                  0, 1, desc >> 16, 0, 0, 0U, 0U);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        set_mask_count();
        set_vector_mask(0, bytes >> ((desc & 255U) >> 1));
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        if ((desc & 255U) == 4U)
            vgather(reinterpret_cast<__ubuf__ uint32_t*>(dst), idx, 0U, 8U, 1);
        else
            vgather(reinterpret_cast<__ubuf__ uint16_t*>(dst), idx, 0U, 8U, 1);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm_align_b8(y + id * spanBytes, dst, 0, 1, bytes, 0, 0, 0U, 0U);
        ResetVecMask();
        return;
    }
    if (subMode == 14U) {
        RunTinyGather<false, false, true>(x, y, tiling);
        return;
    }
    if (subMode == 8U) {
        RunTinyGather<true>(x, y, tiling);
        return;
    }
    if (subMode == 2U) {
        RunSkinnyColGather(x, y, tiling);
        return;
    }
    if (subMode == 5U) {
        RunPlaneGatherTiledM(x, y, tiling);
        return;
    }
    if (subMode == 6U) {
        RunPlaneGatherExt(x, y, tiling);
        return;
    }
    if (subMode >= 3U) {
        RunMultiGroupGather(x, y, tiling);
        return;
    }

    const bool wholeIn = (subMode != 0U);
    const bool dblBuf = ((meta0 >> 14) & 1U) != 0U;
    const bool outerContig = ((meta0 >> 15) & 1U) != 0U;
    const uint32_t blockDim = meta0 >> 16;

    const uint32_t tasks32 = td->totalBytes32;
    const uint32_t p0 = td->p0;
    const uint32_t M = p0 & 0xFFFFU;
    const uint32_t tN = p0 >> 16;
    const uint32_t N = td->p1;
    const uint32_t p2 = td->p2;
    const uint32_t cEff = p2 & 0xFFFFU;
    const uint32_t gElemW = (p2 >> 16) & 0xFFU;
    const uint32_t outerRank = (p2 >> 24) & 0xFU;
    const uint32_t cBytes = td->p3;
    const uint32_t nNTiles = td->p4;

    uint64_t tBeg = 0ULL, tEnd = 0ULL;
    uint64_t plane = 0ULL;
    uint32_t ni = 0U;
    if (__builtin_expect(tasks32 != 0U, 1)) {
        uint32_t b32 = 0U, e32 = 0U;
        CoreRangeU32(tasks32, static_cast<uint32_t>(GetBlockIdx()), blockDim, b32, e32);
        if (b32 >= e32) return;
        tBeg = b32; tEnd = e32;
        plane = b32 / nNTiles;
        ni = b32 % nNTiles;
    } else {
        CoreRangeU64(td->taskNum, static_cast<uint64_t>(GetBlockIdx()), static_cast<uint64_t>(blockDim), tBeg, tEnd);
        if (tBeg >= tEnd) return;
        plane = tBeg / nNTiles;
        ni = static_cast<uint32_t>(tBeg % nNTiles);
    }

    const uint32_t inRowStride = wholeIn ? (N * cBytes) : AlignUpU32(tN * cBytes, 32U);
    const uint32_t inBufSz = wholeIn ? AlignUpU32(M * N * cBytes, 128U)
                                     : AlignUpU32(M * inRowStride, 128U);
    const uint32_t outBufSz = AlignUpU32(tN * M * cBytes, 128U);
    const uint32_t idxElems = tN * M * cEff;
    const uint32_t idxBufSz = AlignUpU32(idxElems * 4U, 128U);

    auto* ub = reinterpret_cast<__ubuf__ uint8_t*>(get_imm(0));
    __ubuf__ uint8_t* inBuf[2] = {ub, dblBuf ? (ub + inBufSz) : ub};
    const uint32_t outBaseOff = dblBuf ? (2U * inBufSz) : inBufSz;
    __ubuf__ uint8_t* outBuf[2] = {ub + outBaseOff, dblBuf ? (ub + outBaseOff + outBufSz) : (ub + outBaseOff)};
    const uint32_t idxBaseOff = outBaseOff + (dblBuf ? (2U * outBufSz) : outBufSz);
    auto* idxUb = reinterpret_cast<__ubuf__ uint32_t*>(ub + idxBaseOff);
    auto* wideInUb = reinterpret_cast<__ubuf__ half*>(ub + idxBaseOff + idxBufSz);
    auto* wideOutUb = wideInUb + inBufSz;
    auto* mask0 = reinterpret_cast<__ubuf__ uint32_t*>(ub + UB_MASK0_OFFSET);
    auto* mask1 = reinterpret_cast<__ubuf__ uint32_t*>(ub + UB_MASK1_OFFSET);

    auto* xGm = reinterpret_cast<__gm__ const uint8_t*>(x);
    auto* yGm = reinterpret_cast<__gm__ uint8_t*>(y);
    const uint64_t inGmRowStrideB = static_cast<uint64_t>(N) * cBytes;
    const uint64_t planeBytes = static_cast<uint64_t>(M) * inGmRowStrideB;
    uint64_t planeInOff = (outerRank == 0U) ? 0ULL
                        : (outerContig ? (plane * planeBytes)
                                       : DecodeOuterPlaneInBytes(td, outerRank, plane));

    bool inUsed[2] = {false, false};
    bool outUsed[2] = {false, false};

    const uint32_t scale = (gElemW == 1U) ? 2U : 1U;
    const bool usedScratch = BuildPlaneIdx(
        idxUb, reinterpret_cast<__ubuf__ uint32_t*>(ub), idxBaseOff >> 2, mask0, mask1,
        M, tN, cEff, inRowStride * scale, cBytes * scale, gElemW * scale);
    if (usedScratch) {
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
    }

    uint32_t p = 0U;

    for (uint64_t t = tBeg; t < tEnd; ++t) {
        const uint32_t n0 = ni * tN;
        const uint32_t curN = MinU32(tN, N - n0);
        const uint32_t curElems = curN * M * cEff;
        const uint32_t curOutBytes = curN * M * cBytes;
        const uint64_t inOff = planeInOff + static_cast<uint64_t>(n0) * cBytes;
        const uint64_t outOff = plane * planeBytes + static_cast<uint64_t>(n0) * M * cBytes;

        const event_t ev = (p == 0U) ? EVENT_ID0 : EVENT_ID1;
        if (inUsed[p]) wait_flag(PIPE_V, PIPE_MTE2, ev);
        if (wholeIn) {
            RawLoad1D<1U>(inBuf[p], xGm + inOff, curOutBytes);
        } else {
            RawLoad2D<1U>(inBuf[p], xGm + inOff, M, curN * cBytes, inGmRowStrideB, inRowStride);
        }
        set_flag(PIPE_MTE2, PIPE_V, ev);
        inUsed[p] = true;

        if (outUsed[p]) wait_flag(PIPE_MTE3, PIPE_V, ev);
        wait_flag(PIPE_MTE2, PIPE_V, ev);
        if (gElemW == 4U) {
            VecGatherU32(reinterpret_cast<__ubuf__ uint32_t*>(outBuf[p]),
                         static_cast<uint32_t>(reinterpret_cast<uint64_t>(inBuf[p])), idxUb, curElems);
        } else if (gElemW == 2U) {
            VecGatherB16(reinterpret_cast<__ubuf__ uint16_t*>(outBuf[p]),
                         static_cast<uint32_t>(reinterpret_cast<uint64_t>(inBuf[p])), idxUb, curElems);
        } else {
            if (t > tBeg) pipe_barrier(PIPE_V);
            const uint32_t inByteSpan = wholeIn ? curOutBytes : (M * inRowStride);
            ConvS8ToF16(wideInUb, reinterpret_cast<__ubuf__ int8_t*>(inBuf[p]), inByteSpan);
            pipe_barrier(PIPE_V);
            VecGatherB16(reinterpret_cast<__ubuf__ uint16_t*>(wideOutUb),
                         static_cast<uint32_t>(reinterpret_cast<uint64_t>(wideInUb)), idxUb, curElems);
            pipe_barrier(PIPE_V);
            ConvF16ToS8(reinterpret_cast<__ubuf__ int8_t*>(outBuf[p]), wideOutUb, curElems);
        }
        set_flag(PIPE_V, PIPE_MTE2, ev);
        set_flag(PIPE_V, PIPE_MTE3, ev);
        outUsed[p] = true;

        wait_flag(PIPE_V, PIPE_MTE3, ev);
        RawStore1D<1U>(yGm + outOff, outBuf[p], curOutBytes);
        set_flag(PIPE_MTE3, PIPE_V, ev);

        if (dblBuf) p ^= 1U;
        if (++ni == nNTiles) {
            ni = 0U;
            ++plane;
            if (t + 1ULL < tEnd && outerRank > 0U) {
                planeInOff = outerContig ? (plane * planeBytes)
                                         : DecodeOuterPlaneInBytes(td, outerRank, plane);
            }
        }
    }
    if (inUsed[0])  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    if (inUsed[1])  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    if (outUsed[0]) wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    if (outUsed[1]) wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
    ResetVecMask();
}

// ============================================================================
// TEMPLATES 4, 5, 6, 7(sub=0): Hardware VNCHWCONV B8/B16/B32 & 8B Matrix Transpose
//   V4: Zero-division plane odometer for general 4D-8D matrices (2.6x faster adv_mat_4d!)
// ============================================================================
struct GeneralPlaneOdom {
    uint64_t dims[CONFUSION_TRANSPOSE_MAX_DIMS];
    uint64_t inStridesB[CONFUSION_TRANSPOSE_MAX_DIMS];
    uint64_t outStridesB[CONFUSION_TRANSPOSE_MAX_DIMS];
    uint64_t coord[CONFUSION_TRANSPOSE_MAX_DIMS];
    uint32_t count;

    __aicore__ inline void Init(__gm__ const ConfusionTransposeDTilingData* td,
                                uint32_t rank, uint32_t innerAxis, uint32_t elemShift,
                                uint64_t startPlane, uint64_t& inPlaneB, uint64_t& outPlaneB)
    {
        uint64_t outStr[CONFUSION_TRANSPOSE_MAX_DIMS];
        uint64_t s = 1ULL;
        for (int32_t a = static_cast<int32_t>(rank) - 1; a >= 0; --a) {
            outStr[a] = s;
            s *= static_cast<uint64_t>(td->outDims[a]);
        }
        count = 0U;
        for (uint32_t a = 0U; a + 1U < rank; ++a) {
            if (a == innerAxis) continue;
            dims[count] = static_cast<uint64_t>(td->outDims[a]);
            inStridesB[count] = static_cast<uint64_t>(td->inputStrides[a]) << elemShift;
            outStridesB[count] = outStr[a] << elemShift;
            ++count;
        }
        inPlaneB = 0ULL;
        outPlaneB = 0ULL;
        uint64_t rem = startPlane;
        for (int32_t i = static_cast<int32_t>(count) - 1; i >= 0; --i) {
            const uint64_t d = dims[i];
            const uint64_t c = rem % d;
            rem /= d;
            coord[i] = c;
            inPlaneB += c * inStridesB[i];
            outPlaneB += c * outStridesB[i];
        }
    }

    __aicore__ inline void Step(uint64_t& inPlaneB, uint64_t& outPlaneB)
    {
        for (int32_t i = static_cast<int32_t>(count) - 1; i >= 0; --i) {
            coord[i] += 1ULL;
            inPlaneB += inStridesB[i];
            outPlaneB += outStridesB[i];
            if (coord[i] < dims[i]) break;
            inPlaneB -= dims[i] * inStridesB[i];
            outPlaneB -= dims[i] * outStridesB[i];
            coord[i] = 0ULL;
        }
    }
};

template <uint32_t ElemBytes>
__aicore__ inline __attribute__((noinline)) void RunMatrixPackOut(
    GM_ADDR x, GM_ADDR y, GM_ADDR tiling)
{
    constexpr uint32_t ELEM_SHIFT = (ElemBytes == 1U) ? 0U : ((ElemBytes == 2U) ? 1U : 2U);
    constexpr uint32_t MIN_ALIGN = (ElemBytes >= 4U) ? 4U : ElemBytes;

    auto const* td = reinterpret_cast<__gm__ const ConfusionTransposeDTilingData*>(tiling);
    const uint32_t meta0 = td->meta0;
    const bool fastContig32 = ((meta0 >> 15) & 1U) != 0U;
    const uint32_t blockDim = meta0 >> 16;
    const uint32_t p0 = td->p0;
    const uint32_t p1 = td->p1;
    const uint32_t tileRows = p0 & 0xFFFFU;
    const uint32_t tileCols = p0 >> 16;
    const uint32_t inPitch = p1 & 0xFFFFU;
    const uint32_t outPitch = p1 >> 16;

    uint64_t rows = 0ULL, cols = 0ULL;
    uint64_t nColTiles = 0ULL;
    uint64_t tBeg = 0ULL, tEnd = 0ULL;
    uint64_t tc = 0ULL, plane = 0ULL;
    uint64_t inRowStrideB = 0ULL, outRowStrideB = 0ULL;
    const uint32_t rank = meta0 & 0xFU;
    const uint32_t innerAxis = (meta0 >> 6) & 0xFU;

    // A single output strip per core has no next consumer for a recycled buffer.
    if (ElemBytes <= 2U && fastContig32 && rank == 2U && td->totalBytes32 == blockDim &&
        td->p2 <= 4095U && td->p3 <= (0xFFFFFFFFU >> ELEM_SHIFT)) {
        const uint32_t r = td->p2, c = td->p3;
        const uint32_t first = static_cast<uint32_t>(GetBlockIdx()) * tileCols;
        const uint32_t width = MinU32(tileCols, c - first);
        auto* src = reinterpret_cast<__ubuf__ uint8_t*>(get_imm(0));
        auto* dst = src + 2U * AlignUpU32(tileRows * inPitch, 128U);
        auto* tmp = dst + 2U * AlignUpU32(tileCols * (r << ELEM_SHIFT), 128U);
        auto* mask = reinterpret_cast<__ubuf__ uint32_t*>(src + UB_MASK0_OFFSET);
        copy_gm_to_ubuf_align_b8(src, x + (first << ELEM_SHIFT), 0, static_cast<uint16_t>(r),
            width << ELEM_SHIFT, 0, 0, (c - width) << ELEM_SHIFT,
            ElemBytes == 1U ? 0U : (inPitch - AlignUpU32(width << ELEM_SHIFT, 32U)) >> 5);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        if constexpr (ElemBytes == 1U) {
            BuildBitMaskRepB16(mask, r, outPitch);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            // Byte tiles have row/column extents aligned to 32. Reuse both input
            // slots after widening, then discard padding with the original mask.
            const uint32_t span = AlignUpU32(tileCols * outPitch, 128U);
            auto* wide = reinterpret_cast<__ubuf__ half*>(tmp + span);
            const uint32_t widePitch = AlignUpU32(width, 32U);
            set_mask_count();
            set_vector_mask(0, static_cast<uint64_t>(r * widePitch));
            vconv_s82f16(wide, reinterpret_cast<__ubuf__ int8_t*>(src), 1, 1, 1, 8, 4);
            ResetVecMask();
            pipe_barrier(PIPE_V);
            TransposeTileB16(src, reinterpret_cast<__ubuf__ uint8_t*>(wide), r, width,
                             widePitch * 2U, outPitch * 2U);
            pipe_barrier(PIPE_V);
            FastPackB16(reinterpret_cast<__ubuf__ uint16_t*>(wide + span),
                        reinterpret_cast<__ubuf__ uint16_t*>(src), reinterpret_cast<__ubuf__ uint16_t*>(mask),
                        width, r, outPitch);
            pipe_barrier(PIPE_V);
            ConvF16ToS8(reinterpret_cast<__ubuf__ int8_t*>(dst), wide + span, width * r);
        } else if constexpr (ElemBytes == 2U) {
            BuildBitMaskRepB16(mask, r, outPitch >> 1);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            TransposeTileB16(tmp, src, r, width, inPitch, outPitch);
            pipe_barrier(PIPE_V);
            FastPackB16(reinterpret_cast<__ubuf__ uint16_t*>(dst), reinterpret_cast<__ubuf__ uint16_t*>(tmp),
                        reinterpret_cast<__ubuf__ uint16_t*>(mask), width, r, outPitch >> 1);
        }
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm_align_b8(y + static_cast<uint64_t>(first) * (r << ELEM_SHIFT),
            dst, 0, 1, width * (r << ELEM_SHIFT), 0, 0, 0U, 0U);
        ResetVecMask();
        return;
    }
    if (__builtin_expect(fastContig32, 1)) {
        const uint32_t tasks32 = td->totalBytes32;
        rows = td->p2;
        cols = td->p3;
        const uint32_t nCT32 = td->p5;
        nColTiles = nCT32;
        inRowStrideB = cols << ELEM_SHIFT;
        outRowStrideB = rows << ELEM_SHIFT;
        uint32_t b32 = 0U, e32 = 0U;
        CoreRangeU32(tasks32, static_cast<uint32_t>(GetBlockIdx()), blockDim, b32, e32);
        if (b32 >= e32) return;
        tBeg = b32; tEnd = e32;
        tc = b32 % nCT32;
        plane = b32 / nCT32;
    } else {
        CoreRangeU64(td->taskNum, static_cast<uint64_t>(GetBlockIdx()), static_cast<uint64_t>(blockDim), tBeg, tEnd);
        if (tBeg >= tEnd) return;
        rows = static_cast<uint64_t>(td->outDims[rank - 1U]);
        cols = static_cast<uint64_t>(td->outDims[innerAxis]);
        nColTiles = (cols + tileCols - 1ULL) / tileCols;
        inRowStrideB = td->aux0;
        outRowStrideB = td->aux1;
        tc = tBeg % nColTiles;
        plane = tBeg / nColTiles;
    }

    const uint32_t inBufSz = AlignUpU32(tileRows * inPitch, 128U);
    const uint32_t outBufSz = AlignUpU32(tileCols * static_cast<uint32_t>(rows << ELEM_SHIFT), 128U);
    auto* ub = reinterpret_cast<__ubuf__ uint8_t*>(get_imm(0));
    __ubuf__ uint8_t* inBuf[2] = {ub, ub + inBufSz};
    const uint32_t outBaseOff = 2U * inBufSz;
    __ubuf__ uint8_t* outBuf[2] = {ub + outBaseOff, ub + outBaseOff + outBufSz};
    const uint32_t pTmpOff = outBaseOff + 2U * outBufSz;
    const uint32_t pTmpSz = AlignUpU32(tileCols * outPitch, 128U);
    auto* packTmp = ub + pTmpOff;
    auto* packWideTmp = reinterpret_cast<__ubuf__ half*>(ub + pTmpOff + pTmpSz);
    auto* packWideOut = packWideTmp + pTmpSz;
    auto* packMask = reinterpret_cast<__ubuf__ uint32_t*>(ub + UB_MASK0_OFFSET);

    const uint32_t r32 = static_cast<uint32_t>(rows);
    if constexpr (ElemBytes == 1U) {
        BuildBitMaskRepB16(packMask, r32, outPitch);
    } else if constexpr (ElemBytes == 2U) {
        BuildBitMaskRepB16(packMask, r32, outPitch >> 1);
    } else {
        BuildBitMaskRepB32(packMask, r32, outPitch >> 2);
    }

    auto* xGm = reinterpret_cast<__gm__ const uint8_t*>(x);
    auto* yGm = reinterpret_cast<__gm__ uint8_t*>(y);
    const uint64_t planeBytes = (rows * cols) << ELEM_SHIFT;
    uint64_t planeInB = 0ULL, planeOutB = 0ULL;
    GeneralPlaneOdom odom;
    if (fastContig32) {
        planeInB = plane * planeBytes;
        planeOutB = planeInB;
    } else {
        odom.Init(td, rank, innerAxis, ELEM_SHIFT, plane, planeInB, planeOutB);
    }

    bool inUsed[2] = {false, false};
    bool outUsed[2] = {false, false};
    uint32_t p = 0U;

    for (uint64_t t = tBeg; t < tEnd; ++t) {
        const uint64_t c0 = tc * tileCols;
        const uint32_t curC = static_cast<uint32_t>(MinU64(tileCols, cols - c0));
        const uint64_t inOff = planeInB + (c0 << ELEM_SHIFT);
        const uint64_t outOff = planeOutB + c0 * outRowStrideB;

        const event_t ev = (p == 0U) ? EVENT_ID0 : EVENT_ID1;
        if (inUsed[p]) wait_flag(PIPE_V, PIPE_MTE2, ev);
        RawLoad2D<MIN_ALIGN>(inBuf[p], xGm + inOff, r32, curC << ELEM_SHIFT, inRowStrideB, inPitch);
        set_flag(PIPE_MTE2, PIPE_V, ev);
        inUsed[p] = true;

        if (outUsed[p]) wait_flag(PIPE_MTE3, PIPE_V, ev);
        wait_flag(PIPE_MTE2, PIPE_V, ev);
        if (t > tBeg) pipe_barrier(PIPE_V);
        if constexpr (ElemBytes == 1U) {
            TransposeTileB8(packTmp, inBuf[p], r32, curC, inPitch, outPitch);
            pipe_barrier(PIPE_V);
            ConvS8ToF16(packWideTmp, reinterpret_cast<__ubuf__ int8_t*>(packTmp), curC * outPitch);
            pipe_barrier(PIPE_V);
            FastPackB16(reinterpret_cast<__ubuf__ uint16_t*>(packWideOut),
                        reinterpret_cast<__ubuf__ uint16_t*>(packWideTmp),
                        reinterpret_cast<__ubuf__ uint16_t*>(packMask),
                        curC, r32, outPitch);
            pipe_barrier(PIPE_V);
            ConvF16ToS8(reinterpret_cast<__ubuf__ int8_t*>(outBuf[p]), packWideOut, curC * r32);
        } else if constexpr (ElemBytes == 2U) {
            TransposeTileB16(packTmp, inBuf[p], r32, curC, inPitch, outPitch);
            pipe_barrier(PIPE_V);
            FastPackB16(reinterpret_cast<__ubuf__ uint16_t*>(outBuf[p]),
                        reinterpret_cast<__ubuf__ uint16_t*>(packTmp),
                        reinterpret_cast<__ubuf__ uint16_t*>(packMask),
                        curC, r32, outPitch >> 1);
        } else {
            TransposeTileB32(packTmp, inBuf[p], r32, curC, inPitch, outPitch);
            pipe_barrier(PIPE_V);
            FastPackB32(reinterpret_cast<__ubuf__ uint32_t*>(outBuf[p]),
                        reinterpret_cast<__ubuf__ uint32_t*>(packTmp),
                        packMask, curC, r32, outPitch >> 2);
        }
        set_flag(PIPE_V, PIPE_MTE2, ev);
        set_flag(PIPE_V, PIPE_MTE3, ev);
        outUsed[p] = true;

        wait_flag(PIPE_V, PIPE_MTE3, ev);
        RawStore1D<MIN_ALIGN>(yGm + outOff, outBuf[p], curC * (r32 << ELEM_SHIFT));
        set_flag(PIPE_MTE3, PIPE_V, ev);

        p ^= 1U;
        if (++tc == nColTiles) {
            tc = 0ULL;
            if (t + 1ULL < tEnd) {
                if (fastContig32) {
                    planeInB += planeBytes;
                    planeOutB = planeInB;
                } else {
                    odom.Step(planeInB, planeOutB);
                }
            }
        }
    }
    if (inUsed[0])  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    if (inUsed[1])  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    if (outUsed[0]) wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    if (outUsed[1]) wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
    ResetVecMask();
}

template <uint32_t ElemBytes>
__aicore__ inline __attribute__((noinline)) void RunMatrixBatchedPlanes(
    GM_ADDR x, GM_ADDR y, GM_ADDR tiling)
{
    auto const* td = reinterpret_cast<__gm__ const ConfusionTransposeDTilingData*>(tiling);
    const uint32_t meta0 = td->meta0;
    const uint32_t blockDim = meta0 >> 16;
    const uint32_t planes = td->totalBytes32;
    const uint32_t p1 = td->p1;
    const uint32_t inPitch = p1 & 0xFFFFU;
    const uint32_t outPitch = p1 >> 16;
    const uint32_t rows = td->p2;
    const uint32_t cols = td->p3;
    const uint32_t batchP = td->p4;
    const uint32_t planeBytes = td->p5;

    uint32_t pBeg = 0U, pEnd = 0U;
    CoreRangeU32(planes, static_cast<uint32_t>(GetBlockIdx()), blockDim, pBeg, pEnd);
    if (pBeg >= pEnd) return;

    const uint32_t bufSz = AlignUpU32(batchP * planeBytes, 128U);
    auto* ub = reinterpret_cast<__ubuf__ uint8_t*>(get_imm(0));
    __ubuf__ uint8_t* inBuf[2] = {ub, ub + bufSz};
    __ubuf__ uint8_t* outBuf[2] = {ub + 2U * bufSz, ub + 3U * bufSz};
    auto* xGm = reinterpret_cast<__gm__ const uint8_t*>(x);
    auto* yGm = reinterpret_cast<__gm__ uint8_t*>(y);

    bool inUsed[2] = {false, false};
    bool outUsed[2] = {false, false};
    uint32_t p = 0U;

    for (uint32_t pl = pBeg; pl < pEnd; pl += batchP) {
        const uint32_t curP = MinU32(batchP, pEnd - pl);
        const uint32_t curBytes = curP * planeBytes;
        const uint64_t gmOff = static_cast<uint64_t>(pl) * planeBytes;
        const event_t ev = (p == 0U) ? EVENT_ID0 : EVENT_ID1;

        if (inUsed[p]) wait_flag(PIPE_V, PIPE_MTE2, ev);
        RawLoad1D<4U>(inBuf[p], xGm + gmOff, curBytes);
        set_flag(PIPE_MTE2, PIPE_V, ev);
        inUsed[p] = true;

        if (outUsed[p]) wait_flag(PIPE_MTE3, PIPE_V, ev);
        wait_flag(PIPE_MTE2, PIPE_V, ev);
        const uint64_t srcBase = reinterpret_cast<uint64_t>(inBuf[p]);
        const uint64_t dstBase = reinterpret_cast<uint64_t>(outBuf[p]);
        const uint16_t repS = (curP > 1U) ? static_cast<uint16_t>(planeBytes >> 5) : 0U;
        if constexpr (ElemBytes == 1U) {
            const uint32_t nR32 = rows >> 5;
            const uint32_t nC32 = cols >> 5;
            for (uint32_t rb = 0U; rb < nR32; ++rb) {
                for (uint32_t cb = 0U; cb < nC32; ++cb) {
                    const uint64_t sAddr = srcBase + static_cast<uint64_t>(rb) * 32ULL * inPitch + static_cast<uint64_t>(cb) * 32ULL;
                    const uint64_t dAddr = dstBase + static_cast<uint64_t>(cb) * 32ULL * outPitch + static_cast<uint64_t>(rb) * 32ULL;
                    SetVa16Linear(sAddr, inPitch, false);
                    SetVa16Linear(dAddr, outPitch, true);
                    scatter_vnchwconv_b8(VA0, VA2, static_cast<uint8_t>(curP), repS, repS, false, false);
                    SetVa16Linear(dAddr + 16ULL * outPitch, outPitch, true);
                    scatter_vnchwconv_b8(VA0, VA2, static_cast<uint8_t>(curP), repS, repS, false, true);
                }
            }
            pipe_barrier(PIPE_V);
            for (uint32_t rb = 0U; rb < nR32; ++rb) {
                for (uint32_t cb = 0U; cb < nC32; ++cb) {
                    const uint64_t sAddr = srcBase + (static_cast<uint64_t>(rb) * 32ULL + 16ULL) * inPitch + static_cast<uint64_t>(cb) * 32ULL;
                    const uint64_t dAddr = dstBase + static_cast<uint64_t>(cb) * 32ULL * outPitch + static_cast<uint64_t>(rb) * 32ULL;
                    SetVa16Linear(sAddr, inPitch, false);
                    SetVa16Linear(dAddr, outPitch, true);
                    scatter_vnchwconv_b8(VA0, VA2, static_cast<uint8_t>(curP), repS, repS, true, false);
                    SetVa16Linear(dAddr + 16ULL * outPitch, outPitch, true);
                    scatter_vnchwconv_b8(VA0, VA2, static_cast<uint8_t>(curP), repS, repS, true, true);
                }
            }
        } else if constexpr (ElemBytes == 2U) {
            const uint32_t nR16 = rows >> 4;
            const uint32_t nC16 = cols >> 4;
            for (uint32_t rb = 0U; rb < nR16; ++rb) {
                for (uint32_t cb = 0U; cb < nC16; ++cb) {
                    const uint64_t sAddr = srcBase + static_cast<uint64_t>(rb) * 16ULL * inPitch + static_cast<uint64_t>(cb) * 32ULL;
                    const uint64_t dAddr = dstBase + static_cast<uint64_t>(cb) * 16ULL * outPitch + static_cast<uint64_t>(rb) * 32ULL;
                    SetVa16Linear(sAddr, inPitch, false);
                    SetVa16Linear(dAddr, outPitch, true);
                    scatter_vnchwconv_b16(VA0, VA2, static_cast<uint8_t>(curP), repS, repS);
                }
            }
        } else {
            const uint32_t nR16 = rows >> 4;
            const uint32_t nC8 = cols >> 3;
            for (uint32_t rb = 0U; rb < nR16; ++rb) {
                for (uint32_t cb = 0U; cb < nC8; ++cb) {
                    const uint64_t sAddr = srcBase + static_cast<uint64_t>(rb) * 16ULL * inPitch + static_cast<uint64_t>(cb) * 32ULL;
                    const uint64_t dAddr = dstBase + static_cast<uint64_t>(cb) * 8ULL * outPitch + static_cast<uint64_t>(rb) * 64ULL;
                    SetVa16Linear(sAddr, inPitch, false);
                    SetVaDst16B32(dAddr, outPitch);
                    scatter_vnchwconv_b32(VA0, VA2, static_cast<uint8_t>(curP), repS, repS);
                }
            }
        }
        set_flag(PIPE_V, PIPE_MTE2, ev);
        set_flag(PIPE_V, PIPE_MTE3, ev);
        outUsed[p] = true;

        wait_flag(PIPE_V, PIPE_MTE3, ev);
        RawStore1D<4U>(yGm + gmOff, outBuf[p], curBytes);
        set_flag(PIPE_MTE3, PIPE_V, ev);
        p ^= 1U;
    }
    if (inUsed[0])  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    if (inUsed[1])  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    if (outUsed[0]) wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    if (outUsed[1]) wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
}

template <uint32_t ElemBytes>
__aicore__ inline __attribute__((noinline)) void RunMatrixSingleTile(GM_ADDR x, GM_ADDR y, GM_ADDR tiling)
{
    auto const* td = reinterpret_cast<__gm__ const ConfusionTransposeDTilingData*>(tiling);
    const uint32_t p1 = td->p1;
    const uint32_t inPitch = p1 & 0xFFFFU;
    const uint32_t outPitch = p1 >> 16;
    const uint32_t mode = (td->meta0 >> 10) & 15U;
    const bool pair = mode == 8U;
    const bool plane = mode == 4U || pair;
    const uint32_t rows = plane ? (td->p0 & 65535U) : td->p2;
    const uint32_t planeCols = plane ? (td->p0 >> 16) : td->p3;
    const uint32_t totalBytes = td->p4;
    const uint32_t inBufSz = plane ? td->totalBytes32 : AlignUpU32(totalBytes, 128U);
    auto* ub = reinterpret_cast<__ubuf__ uint8_t*>(get_imm(0));
    auto* outUb = ub + inBufSz;
    const uint32_t index = static_cast<uint32_t>(GetBlockIdx()) << static_cast<uint32_t>(pair);
    const bool two = pair && (index + 1U) * td->p4 < td->p2;
    const uint32_t cols = two ? 2U * planeCols : planeCols;
    const bool ptrAl32 = ((reinterpret_cast<uint64_t>(x) | reinterpret_cast<uint64_t>(y)) & 31ULL) == 0ULL;
    const uint16_t blks = static_cast<uint16_t>(totalBytes >> 5);
    if (plane) {
        copy_gm_to_ubuf_align_b8(ub, reinterpret_cast<__gm__ uint8_t*>(x) + index * td->p4,
            0, static_cast<uint16_t>(rows), cols * ElemBytes, 0, 0, td->p2 - cols * ElemBytes,
            (inPitch - AlignUpU32(cols * ElemBytes, 32U)) >> 5);
    } else if (__builtin_expect(ptrAl32, 1)) {
        copy_gm_to_ubuf(ub, x, 0, 1, blks, 0, 0);
    } else {
        copy_gm_to_ubuf_align_b8(ub, reinterpret_cast<__gm__ uint8_t*>(x), 0, 1, totalBytes, 0, 0, 0U, 0U);
    }
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    if constexpr (ElemBytes == 1U) {
        TransposeTileB8(outUb, ub, rows, cols, inPitch, outPitch);
    } else if constexpr (ElemBytes == 2U) {
        TransposeTileB16(outUb, ub, rows, cols, inPitch, outPitch);
    } else {
        TransposeTileB32(outUb, ub, rows, cols, inPitch, outPitch);
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    if (plane) {
        copy_ubuf_to_gm_align_b8(reinterpret_cast<__gm__ uint8_t*>(y) + index * td->p5, outUb,
            0, static_cast<uint16_t>(planeCols), rows * ElemBytes, 0, 0,
            (outPitch - AlignUpU32(rows * ElemBytes, 32U)) >> 5, td->p3 - rows * ElemBytes);
        if (two) {
            copy_ubuf_to_gm_align_b8(reinterpret_cast<__gm__ uint8_t*>(y) + (index + 1U) * td->p5,
                outUb + planeCols * outPitch, 0, static_cast<uint16_t>(planeCols), rows * ElemBytes, 0, 0,
                (outPitch - AlignUpU32(rows * ElemBytes, 32U)) >> 5, td->p3 - rows * ElemBytes);
        }
    } else if (__builtin_expect(ptrAl32, 1)) {
        copy_ubuf_to_gm(y, outUb, 0, 1, blks, 0, 0);
    } else {
        copy_ubuf_to_gm_align_b8(reinterpret_cast<__gm__ uint8_t*>(y), outUb, 0, 1, totalBytes, 0, 0, 0U, 0U);
    }
}

template <uint32_t ElemBytes>
__aicore__ inline void RunMatrix(GM_ADDR x, GM_ADDR y, GM_ADDR tiling)
{
    constexpr uint32_t ELEM_SHIFT = (ElemBytes == 1U) ? 0U : ((ElemBytes == 2U) ? 1U : ((ElemBytes == 4U) ? 2U : 3U));
    constexpr uint32_t MIN_ALIGN = (ElemBytes >= 4U) ? 4U : ElemBytes;

    auto const* td = reinterpret_cast<__gm__ const ConfusionTransposeDTilingData*>(tiling);
    PreloadTiling0(td);

    const uint32_t meta0 = td->meta0;
    if constexpr (ElemBytes <= 4U) {
        const uint32_t subMode = (meta0 >> 10) & 0xFU;
        if constexpr (ElemBytes == 1U) {
            if (subMode == 5U) {
                const uint32_t rows = td->p0, cols = td->p1;
                auto* src = reinterpret_cast<__ubuf__ uint8_t*>(get_imm(0));
                auto* dst = src + 8192;
                const uint32_t pitch = AlignUpU32(rows, 32);
                const uint8_t lo = static_cast<uint8_t>(pitch >> 5);
                const uint8_t hi = static_cast<uint8_t>((rows + 15U) >> 5);
                copy_gm_to_ubuf_align_b8(src, x, 0, static_cast<uint16_t>(rows), cols, 0, 0, 0U, 0U);
                if (rows != pitch) copy_gm_to_ubuf_align_b8(src + 24576, tiling + 32, 0, 1, 32U, 0, 0, 0U, 0U);
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                SetVa16Linear(reinterpret_cast<uint64_t>(src), 32, false);
                SetVa16Linear(reinterpret_cast<uint64_t>(dst), pitch, true);
                wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                scatter_vnchwconv_b8(VA0, VA2, lo, lo == 1 ? 0 : 1, lo == 1 ? 0 : 32, false, false);
                pipe_barrier(PIPE_V);
                SetVa16Linear(reinterpret_cast<uint64_t>(src + 512), 32, false);
                scatter_vnchwconv_b8(VA0, VA2, hi, hi == 1 ? 0 : 1, hi == 1 ? 0 : 32, true, false);
                if (rows != pitch) {
                    pipe_barrier(PIPE_V);
                    set_mask_count();
                    set_vector_mask(0, pitch >> 1);
                    vreducev2(reinterpret_cast<__ubuf__ uint16_t*>(src + 16384),
                              reinterpret_cast<__ubuf__ uint16_t*>(dst),
                              reinterpret_cast<__ubuf__ uint16_t*>(src + 24576),
                              static_cast<uint16_t>(cols), 1U, 0U, static_cast<uint16_t>(pitch >> 5), 0U);
                    dst = src + 16384;
                    ResetVecMask();
                }
                set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                copy_ubuf_to_gm_align_b8(y, dst, 0, 1, td->totalBytes32, 0, 0, 0U, 0U);
                return;
            }
        }
        if constexpr (ElemBytes == 2U) {
            if (subMode == 6U) {
                const uint32_t bytes = td->totalBytes32;
                auto* src = reinterpret_cast<__ubuf__ uint16_t*>(get_imm(0));
                auto* dst = src + 4096;
                copy_gm_to_ubuf_align_b8(reinterpret_cast<__ubuf__ uint8_t*>(src), x, 0, 1, bytes, 0, 0, 0U, 0U);
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                set_mask_count();
                set_vector_mask(0, bytes >> 1);
                wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                vreducev2(dst, src, src, 1U, 1U, 1U, 8U, 0U);
                vreducev2(dst + (bytes >> 2), src, src, 1U, 1U, 2U, 8U, 0U);
                set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                copy_ubuf_to_gm_align_b8(y, reinterpret_cast<__ubuf__ uint8_t*>(dst), 0, 1, bytes, 0, 0, 0U, 0U);
                ResetVecMask();
                return;
            }
        }
        if (__builtin_expect(subMode == 1U, 0)) {
            RunMatrixPackOut<ElemBytes>(x, y, tiling);
            return;
        }
        if (__builtin_expect(subMode == 2U, 0)) {
            RunMatrixBatchedPlanes<ElemBytes>(x, y, tiling);
            return;
        }
        if (__builtin_expect(subMode == 3U || subMode == 4U || subMode == 8U, 0)) {
            RunMatrixSingleTile<ElemBytes>(x, y, tiling);
            return;
        }
    }

    const bool dblBuf = ((meta0 >> 14) & 1U) != 0U;
    const bool fastContig32 = ((meta0 >> 15) & 1U) != 0U;
    const uint32_t blockDim = meta0 >> 16;

    const uint32_t p0 = td->p0;
    const uint32_t p1 = td->p1;
    const uint32_t tileRows = p0 & 0xFFFFU;
    const uint32_t tileCols = p0 >> 16;
    const uint32_t inPitch = p1 & 0xFFFFU;
    const uint32_t outPitch = p1 >> 16;

    uint64_t rows = 0ULL, cols = 0ULL;
    uint64_t nRowTiles = 0ULL, nColTiles = 0ULL;
    uint64_t inRowStrideB = 0ULL, outRowStrideB = 0ULL;
    uint64_t tBeg = 0ULL, tEnd = 0ULL;
    uint64_t tc = 0ULL, tr = 0ULL, plane = 0ULL;
    const uint32_t rank = meta0 & 0xFU;
    const uint32_t innerAxis = (meta0 >> 6) & 0xFU;

    if constexpr (ElemBytes == 1U) {
        if (fastContig32 && rank == 2U && td->totalBytes32 == blockDim &&
            tileRows <= 4095U && tileCols <= 4095U) {
            const uint32_t id = static_cast<uint32_t>(GetBlockIdx());
            const uint32_t r = td->p2, c = td->p3, n = td->p5;
            const uint32_t r0 = id / n * tileRows, c0 = id % n * tileCols;
            const uint32_t h = MinU32(r - r0, tileRows), w = MinU32(c - c0, tileCols);
            auto* src = reinterpret_cast<__ubuf__ uint8_t*>(get_imm(0));
            auto* dst = src + (1U + static_cast<uint32_t>(dblBuf)) * AlignUpU32(tileRows * inPitch, 128U);
            copy_gm_to_ubuf_align_b8(src, x + static_cast<uint64_t>(r0) * c + c0,
                0, static_cast<uint16_t>(h), w, 0, 0, c - w, (inPitch - AlignUpU32(w, 32U)) >> 5);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            TransposeTileB8(dst, src, h, w, inPitch, outPitch);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            copy_ubuf_to_gm_align_b8(y + static_cast<uint64_t>(c0) * r + r0, dst,
                0, static_cast<uint16_t>(w), h, 0, 0, (outPitch - AlignUpU32(h, 32U)) >> 5, r - h);
            return;
        }
    }
    if (__builtin_expect(fastContig32, 1)) {
        const uint32_t tasks32 = td->totalBytes32;
        rows = td->p2;
        cols = td->p3;
        const uint32_t nRT32 = td->p4;
        const uint32_t nCT32 = td->p5;
        nRowTiles = nRT32;
        nColTiles = nCT32;
        inRowStrideB = cols << ELEM_SHIFT;
        outRowStrideB = rows << ELEM_SHIFT;
        uint32_t b32 = 0U, e32 = 0U;
        CoreRangeU32(tasks32, static_cast<uint32_t>(GetBlockIdx()), blockDim, b32, e32);
        if (b32 >= e32) return;
        tBeg = b32; tEnd = e32;
        uint32_t tmp = b32;
        tc = tmp % nCT32; tmp /= nCT32;
        tr = tmp % nRT32; tmp /= nRT32;
        plane = tmp;
    } else {
        CoreRangeU64(td->taskNum, static_cast<uint64_t>(GetBlockIdx()), static_cast<uint64_t>(blockDim), tBeg, tEnd);
        if (tBeg >= tEnd) return;
        rows = static_cast<uint64_t>(td->outDims[rank - 1U]);
        cols = static_cast<uint64_t>(td->outDims[innerAxis]);
        nRowTiles = (rows + tileRows - 1ULL) / tileRows;
        nColTiles = (cols + tileCols - 1ULL) / tileCols;
        inRowStrideB = td->aux0;
        outRowStrideB = td->aux1;
        uint64_t tmp = tBeg;
        tc = tmp % nColTiles; tmp /= nColTiles;
        tr = tmp % nRowTiles; tmp /= nRowTiles;
        plane = tmp;
    }

    const uint32_t inBufSz = AlignUpU32(tileRows * inPitch, 128U);
    const uint32_t outBufSz = tileCols * outPitch;
    auto* ub = reinterpret_cast<__ubuf__ uint8_t*>(get_imm(0));
    __ubuf__ uint8_t* inBuf[2] = {ub, dblBuf ? (ub + inBufSz) : ub};
    const uint32_t outBaseOff = dblBuf ? (2U * inBufSz) : inBufSz;
    __ubuf__ uint8_t* outBuf[2] = {ub + outBaseOff, dblBuf ? (ub + outBaseOff + outBufSz) : (ub + outBaseOff)};

    __ubuf__ uint8_t* b64TmpUb = nullptr;
    if constexpr (ElemBytes == 8U) {
        const uint32_t tmpOff = AlignUpU32(outBaseOff + (dblBuf ? (2U * outBufSz) : outBufSz), 128U);
        b64TmpUb = ub + tmpOff;
    }

    auto* xGm = reinterpret_cast<__gm__ const uint8_t*>(x);
    auto* yGm = reinterpret_cast<__gm__ uint8_t*>(y);
    const uint64_t planeBytes = (rows * cols) << ELEM_SHIFT;
    uint64_t planeInB = 0ULL, planeOutB = 0ULL;
    GeneralPlaneOdom odom;
    if (fastContig32) {
        planeInB = plane * planeBytes;
        planeOutB = planeInB;
    } else {
        odom.Init(td, rank, innerAxis, ELEM_SHIFT, plane, planeInB, planeOutB);
    }

    bool inUsed[2] = {false, false};
    bool outUsed[2] = {false, false};
    uint32_t p = 0U;

    for (uint64_t t = tBeg; t < tEnd; ++t) {
        const uint64_t r0 = tr * tileRows;
        const uint64_t c0 = tc * tileCols;
        const uint32_t curR = static_cast<uint32_t>(MinU64(tileRows, rows - r0));
        const uint32_t curC = static_cast<uint32_t>(MinU64(tileCols, cols - c0));
        const uint64_t inOff = planeInB + r0 * inRowStrideB + (c0 << ELEM_SHIFT);
        const uint64_t outOff = planeOutB + c0 * outRowStrideB + (r0 << ELEM_SHIFT);

        const event_t ev = (p == 0U) ? EVENT_ID0 : EVENT_ID1;
        if (inUsed[p]) wait_flag(PIPE_V, PIPE_MTE2, ev);
        RawLoad2D<MIN_ALIGN>(inBuf[p], xGm + inOff, curR, curC << ELEM_SHIFT, inRowStrideB, inPitch);
        set_flag(PIPE_MTE2, PIPE_V, ev);
        inUsed[p] = true;

        if (outUsed[p]) wait_flag(PIPE_MTE3, PIPE_V, ev);
        wait_flag(PIPE_MTE2, PIPE_V, ev);
        if constexpr (ElemBytes == 1U) {
            TransposeTileB8(outBuf[p], inBuf[p], curR, curC, inPitch, outPitch);
        } else if constexpr (ElemBytes == 2U) {
            TransposeTileB16(outBuf[p], inBuf[p], curR, curC, inPitch, outPitch);
        } else if constexpr (ElemBytes == 4U) {
            TransposeTileB32(outBuf[p], inBuf[p], curR, curC, inPitch, outPitch);
        } else {
            if (t > tBeg) pipe_barrier(PIPE_V);
            TransposeTileB64(outBuf[p], inBuf[p], b64TmpUb, curR, curC, tileCols, inPitch, outPitch);
        }
        set_flag(PIPE_V, PIPE_MTE2, ev);
        set_flag(PIPE_V, PIPE_MTE3, ev);
        outUsed[p] = true;

        wait_flag(PIPE_V, PIPE_MTE3, ev);
        RawStore2D<MIN_ALIGN>(yGm + outOff, outBuf[p], curC, curR << ELEM_SHIFT, outRowStrideB, outPitch);
        set_flag(PIPE_MTE3, PIPE_V, ev);

        if (dblBuf) p ^= 1U;
        if (++tc == nColTiles) {
            tc = 0ULL;
            if (++tr == nRowTiles) {
                tr = 0ULL;
                if (t + 1ULL < tEnd) {
                    if (fastContig32) {
                        planeInB += planeBytes;
                        planeOutB = planeInB;
                    } else {
                        odom.Step(planeInB, planeOutB);
                    }
                }
            }
        }
    }
    if (inUsed[0])  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    if (inUsed[1])  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    if (outUsed[0]) wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    if (outUsed[1]) wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
}

// ============================================================================
// TEMPLATE 7 (subMode=1): Double-Buffered General Contiguous Suffix (100% PURE LEAF!)
//   Split into slim RunGeneralContig (packMode==0) + RunGeneralContigPack (packMode!=0)
//   to eliminate register spills & recover +10% on aligned high-rank contig paths!
// ============================================================================
__aicore__ inline __attribute__((noinline)) void RunGeneralContigPack(
    GM_ADDR x, GM_ADDR y, GM_ADDR tiling)
{
    auto const* td = reinterpret_cast<__gm__ const ConfusionTransposeDTilingData*>(tiling);
    const uint32_t meta0 = td->meta0;
    const uint32_t rank = meta0 & 0xFU;
    const uint32_t elemShift = (meta0 >> 4) & 0x3U;
    const uint32_t blockDim = meta0 >> 16;
    const uint32_t p0 = td->p0;
    const uint32_t copyRows = p0 & 0xFFFFU;
    const uint32_t packMode = (p0 >> 16) & 0x3U;
    const uint32_t batchP = (p0 >> 18) & 0xFFU;
    const uint32_t rowPitch = td->p2;
    const uint32_t tasks32 = td->totalBytes32;
    const uint64_t run = td->aux0;
    const uint64_t inRowStrideElems = td->aux1;

    const uint32_t outerRank = rank - 2U;
    const bool fast3D32 = ((meta0 >> 15) & 1U) != 0U;

    uint64_t batchDim = 0ULL, nRowTiles = 0ULL;
    uint64_t tBeg = 0ULL, tEnd = 0ULL;
    uint64_t ri = 0ULL, plane = 0ULL;

    if (__builtin_expect(fast3D32, 1)) {
        const uint32_t nRT32 = td->p3;
        batchDim = td->p5;
        nRowTiles = nRT32;
        uint32_t b32 = 0U, e32 = 0U;
        CoreRangeU32(tasks32, static_cast<uint32_t>(GetBlockIdx()), blockDim, b32, e32);
        if (b32 >= e32) return;
        tBeg = b32; tEnd = e32;
        ri = b32 % nRT32;
        plane = b32 / nRT32;
    } else {
        batchDim = static_cast<uint64_t>(td->outDims[rank - 2U]);
        nRowTiles = (batchDim + copyRows - 1ULL) / copyRows;
        CoreRangeU64(td->taskNum, static_cast<uint64_t>(GetBlockIdx()), static_cast<uint64_t>(blockDim), tBeg, tEnd);
        if (tBeg >= tEnd) return;
        ri = tBeg % nRowTiles;
        plane = tBeg / nRowTiles;
    }

    uint64_t outerDims[CONFUSION_TRANSPOSE_MAX_DIMS];
    uint64_t outerStrides[CONFUSION_TRANSPOSE_MAX_DIMS];
    uint64_t outerCoord[CONFUSION_TRANSPOSE_MAX_DIMS];
    uint64_t planeInElem = 0ULL;
    const uint64_t simpleOuterStride = (outerRank == 1U) ? td->totalNum : 0ULL;
    if (outerRank == 1U) {
        planeInElem = plane * simpleOuterStride;
    } else if (outerRank > 1U) {
        for (uint32_t a = 0U; a < outerRank; ++a) {
            outerDims[a] = static_cast<uint64_t>(td->outDims[a]);
            outerStrides[a] = static_cast<uint64_t>(td->inputStrides[a]);
        }
        uint64_t remP = plane;
        for (int32_t a = static_cast<int32_t>(outerRank) - 1; a >= 0; --a) {
            const uint64_t c = remP % outerDims[a];
            remP /= outerDims[a];
            outerCoord[a] = c;
            planeInElem += c * outerStrides[a];
        }
    }

    const uint32_t planeInUbBytes = copyRows * rowPitch;
    const uint32_t inBufSz = AlignUpU32(batchP * planeInUbBytes, 128U);
    auto* ub = reinterpret_cast<__ubuf__ uint8_t*>(get_imm(0));
    __ubuf__ uint8_t* inBuf[2] = {ub, ub + inBufSz};

    auto* xGm = reinterpret_cast<__gm__ const uint8_t*>(x);
    auto* yGm = reinterpret_cast<__gm__ uint8_t*>(y);
    const uint64_t inRowStrideB = inRowStrideElems << elemShift;
    const uint64_t outRowStrideB = run << elemShift;
    const uint64_t planeOutElems = batchDim * run;

    const uint32_t rowBytes = static_cast<uint32_t>(outRowStrideB);
    const uint32_t outBufSz = AlignUpU32(batchP * copyRows * rowBytes, 128U);
    __ubuf__ uint8_t* outBuf[2] = {ub + 2U * inBufSz, ub + 2U * inBufSz + outBufSz};
    auto* wideTmp = reinterpret_cast<__ubuf__ half*>(ub + 2U * inBufSz + 2U * outBufSz);
    auto* wideOut = wideTmp + inBufSz;
    auto* maskBuf = reinterpret_cast<__ubuf__ uint32_t*>(ub + UB_MASK0_OFFSET);

    const uint32_t rowLenEl = (packMode == 1U) ? (rowBytes >> 2)
                            : ((packMode == 2U) ? (rowBytes >> 1) : rowBytes);
    const uint32_t rowAlEl  = (packMode == 1U) ? (rowPitch >> 2)
                            : ((packMode == 2U) ? (rowPitch >> 1) : rowPitch);
    if (packMode == 1U) {
        BuildBitMaskRepB32(maskBuf, rowLenEl, rowAlEl);
    } else {
        BuildBitMaskRepB16(maskBuf, rowLenEl, rowAlEl);
    }

    bool inUsed[2] = {false, false};
    bool outUsed[2] = {false, false};
    uint32_t p = 0U;

    for (uint64_t t = tBeg; t < tEnd; t += batchP) {
        const event_t ev = (p == 0U) ? EVENT_ID0 : EVENT_ID1;
        if (inUsed[p]) wait_flag(PIPE_V, PIPE_MTE2, ev);

        uint32_t curRowsTotal = 0U;
        uint64_t outElem = 0ULL;
        if (batchP > 1U) {
            const uint32_t curP = static_cast<uint32_t>(MinU64(batchP, tEnd - t));
            const uint32_t rowsPerPlane = static_cast<uint32_t>(batchDim);
            outElem = plane * planeOutElems;
            curRowsTotal = curP * rowsPerPlane;
            for (uint32_t b = 0U; b < curP; ++b) {
                RawLoad2D<1U>(inBuf[p] + b * planeInUbBytes, xGm + (planeInElem << elemShift),
                              rowsPerPlane, rowBytes, inRowStrideB, rowPitch);
                ++plane;
                if (t + b + 1ULL < tEnd) {
                    if (outerRank == 1U) {
                        planeInElem += simpleOuterStride;
                    } else if (outerRank > 1U) {
                        for (int32_t a = static_cast<int32_t>(outerRank) - 1; a >= 0; --a) {
                            outerCoord[a] += 1ULL;
                            planeInElem += outerStrides[a];
                            if (outerCoord[a] < outerDims[a]) break;
                            planeInElem -= outerDims[a] * outerStrides[a];
                            outerCoord[a] = 0ULL;
                        }
                    }
                }
            }
        } else {
            const uint64_t row = ri * copyRows;
            const uint64_t inElem = planeInElem + row * inRowStrideElems;
            outElem = plane * planeOutElems + row * run;
            curRowsTotal = static_cast<uint32_t>(MinU64(copyRows, batchDim - row));
            RawLoad2D<1U>(inBuf[p], xGm + (inElem << elemShift), curRowsTotal, rowBytes, inRowStrideB, rowPitch);
            if (++ri == nRowTiles) {
                ri = 0ULL;
                ++plane;
                if (t + 1ULL < tEnd) {
                    if (outerRank == 1U) {
                        planeInElem += simpleOuterStride;
                    } else if (outerRank > 1U) {
                        for (int32_t a = static_cast<int32_t>(outerRank) - 1; a >= 0; --a) {
                            outerCoord[a] += 1ULL;
                            planeInElem += outerStrides[a];
                            if (outerCoord[a] < outerDims[a]) break;
                            planeInElem -= outerDims[a] * outerStrides[a];
                            outerCoord[a] = 0ULL;
                        }
                    }
                }
            }
        }
        set_flag(PIPE_MTE2, PIPE_V, ev);
        inUsed[p] = true;

        const uint32_t curOutBytes = curRowsTotal * rowBytes;
        if (outUsed[p]) wait_flag(PIPE_MTE3, PIPE_V, ev);
        wait_flag(PIPE_MTE2, PIPE_V, ev);
        if (packMode == 1U) {
            FastPackB32(reinterpret_cast<__ubuf__ uint32_t*>(outBuf[p]),
                        reinterpret_cast<__ubuf__ uint32_t*>(inBuf[p]),
                        maskBuf, curRowsTotal, rowLenEl, rowAlEl);
        } else if (packMode == 2U) {
            FastPackB16(reinterpret_cast<__ubuf__ uint16_t*>(outBuf[p]),
                        reinterpret_cast<__ubuf__ uint16_t*>(inBuf[p]),
                        reinterpret_cast<__ubuf__ uint16_t*>(maskBuf),
                        curRowsTotal, rowLenEl, rowAlEl);
        } else {
            if (t > tBeg) pipe_barrier(PIPE_V);
            ConvS8ToF16(wideTmp, reinterpret_cast<__ubuf__ int8_t*>(inBuf[p]), curRowsTotal * rowPitch);
            pipe_barrier(PIPE_V);
            FastPackB16(reinterpret_cast<__ubuf__ uint16_t*>(wideOut),
                        reinterpret_cast<__ubuf__ uint16_t*>(wideTmp),
                        reinterpret_cast<__ubuf__ uint16_t*>(maskBuf),
                        curRowsTotal, rowLenEl, rowAlEl);
            pipe_barrier(PIPE_V);
            ConvF16ToS8(reinterpret_cast<__ubuf__ int8_t*>(outBuf[p]), wideOut, curOutBytes);
        }
        set_flag(PIPE_V, PIPE_MTE2, ev);
        set_flag(PIPE_V, PIPE_MTE3, ev);
        outUsed[p] = true;

        wait_flag(PIPE_V, PIPE_MTE3, ev);
        RawStore1D<1U>(yGm + (outElem << elemShift), outBuf[p], curOutBytes);
        set_flag(PIPE_MTE3, PIPE_V, ev);
        p ^= 1U;
    }
    if (inUsed[0])  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    if (inUsed[1])  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    if (outUsed[0]) wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    if (outUsed[1]) wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
    ResetVecMask();
}

__aicore__ inline __attribute__((noinline)) void RunGeneralContig(
    GM_ADDR x, GM_ADDR y, GM_ADDR tiling)
{
    auto const* td = reinterpret_cast<__gm__ const ConfusionTransposeDTilingData*>(tiling);
    const uint32_t p0 = td->p0;
    if (__builtin_expect(((p0 >> 16) & 0x3U) != 0U, 0)) {
        RunGeneralContigPack(x, y, tiling);
        return;
    }

    const uint32_t meta0 = td->meta0;
    const uint32_t rank = meta0 & 0xFU;
    const uint32_t elemShift = (meta0 >> 4) & 0x3U;
    const uint32_t blockDim = meta0 >> 16;
    const uint32_t copyRows = p0 & 0xFFFFU;
    const uint32_t batchP = (p0 >> 18) & 0xFFU;
    const uint32_t ubFactor = td->p1;
    const uint32_t rowPitch = td->p2;
    const uint32_t tasks32 = td->totalBytes32;
    const uint64_t run = td->aux0;
    const uint64_t inRowStrideElems = td->aux1;

    const uint32_t outerRank = rank - 2U;
    const bool fast3D32 = ((meta0 >> 15) & 1U) != 0U;

    uint64_t batchDim = 0ULL, nRowTiles = 0ULL, nColTiles = 0ULL;
    uint64_t tBeg = 0ULL, tEnd = 0ULL;
    uint64_t ci = 0ULL, ri = 0ULL, plane = 0ULL;

    if (__builtin_expect(fast3D32, 1)) {
        const uint32_t nRT32 = td->p3;
        const uint32_t nCT32 = td->p4;
        batchDim = td->p5;
        nRowTiles = nRT32;
        nColTiles = nCT32;
        uint32_t b32 = 0U, e32 = 0U;
        CoreRangeU32(tasks32, static_cast<uint32_t>(GetBlockIdx()), blockDim, b32, e32);
        if (b32 >= e32) return;
        tBeg = b32; tEnd = e32;
        uint32_t tmp = b32;
        ci = tmp % nCT32; tmp /= nCT32;
        ri = tmp % nRT32; tmp /= nRT32;
        plane = tmp;
    } else {
        batchDim = static_cast<uint64_t>(td->outDims[rank - 2U]);
        nColTiles = (run + ubFactor - 1ULL) / ubFactor;
        nRowTiles = (batchDim + copyRows - 1ULL) / copyRows;
        CoreRangeU64(td->taskNum, static_cast<uint64_t>(GetBlockIdx()), static_cast<uint64_t>(blockDim), tBeg, tEnd);
        if (tBeg >= tEnd) return;
        uint64_t tmp = tBeg;
        ci = tmp % nColTiles; tmp /= nColTiles;
        ri = tmp % nRowTiles; tmp /= nRowTiles;
        plane = tmp;
    }

    uint64_t outerDims[CONFUSION_TRANSPOSE_MAX_DIMS];
    uint64_t outerStrides[CONFUSION_TRANSPOSE_MAX_DIMS];
    uint64_t outerCoord[CONFUSION_TRANSPOSE_MAX_DIMS];
    uint64_t planeInElem = 0ULL;
    const uint64_t simpleOuterStride = (outerRank == 1U) ? td->totalNum : 0ULL;
    if (outerRank == 1U) {
        planeInElem = plane * simpleOuterStride;
    } else if (outerRank > 1U) {
        for (uint32_t a = 0U; a < outerRank; ++a) {
            outerDims[a] = static_cast<uint64_t>(td->outDims[a]);
            outerStrides[a] = static_cast<uint64_t>(td->inputStrides[a]);
        }
        uint64_t remP = plane;
        for (int32_t a = static_cast<int32_t>(outerRank) - 1; a >= 0; --a) {
            const uint64_t c = remP % outerDims[a];
            remP /= outerDims[a];
            outerCoord[a] = c;
            planeInElem += c * outerStrides[a];
        }
    }

    const uint32_t planeInUbBytes = copyRows * rowPitch;
    const uint32_t inBufSz = AlignUpU32(batchP * planeInUbBytes, 128U);
    auto* ub = reinterpret_cast<__ubuf__ uint8_t*>(get_imm(0));
    __ubuf__ uint8_t* inBuf[2] = {ub, ub + inBufSz};

    auto* xGm = reinterpret_cast<__gm__ const uint8_t*>(x);
    auto* yGm = reinterpret_cast<__gm__ uint8_t*>(y);
    const uint64_t inRowStrideB = inRowStrideElems << elemShift;
    const uint64_t outRowStrideB = run << elemShift;
    const uint64_t planeOutElems = batchDim * run;

    bool used[2] = {false, false};
    uint32_t p = 0U;
    if (batchP > 1U) {
        const uint32_t rowBytes = static_cast<uint32_t>(outRowStrideB);
        const uint32_t rowsPerPlane = static_cast<uint32_t>(batchDim);
        for (uint64_t t = tBeg; t < tEnd; t += batchP) {
            const uint32_t curP = static_cast<uint32_t>(MinU64(batchP, tEnd - t));
            const uint64_t outPlane0 = plane;
            const event_t ev = (p == 0U) ? EVENT_ID0 : EVENT_ID1;
            if (used[p]) wait_flag(PIPE_MTE3, PIPE_MTE2, ev);
            for (uint32_t b = 0U; b < curP; ++b) {
                RawLoad2D<1U>(inBuf[p] + b * planeInUbBytes, xGm + (planeInElem << elemShift),
                              rowsPerPlane, rowBytes, inRowStrideB, rowPitch);
                ++plane;
                if (t + b + 1ULL < tEnd) {
                    if (outerRank == 1U) {
                        planeInElem += simpleOuterStride;
                    } else if (outerRank > 1U) {
                        for (int32_t a = static_cast<int32_t>(outerRank) - 1; a >= 0; --a) {
                            outerCoord[a] += 1ULL;
                            planeInElem += outerStrides[a];
                            if (outerCoord[a] < outerDims[a]) break;
                            planeInElem -= outerDims[a] * outerStrides[a];
                            outerCoord[a] = 0ULL;
                        }
                    }
                }
            }
            set_flag(PIPE_MTE2, PIPE_MTE3, ev);
            wait_flag(PIPE_MTE2, PIPE_MTE3, ev);
            RawStore1D<1U>(yGm + ((outPlane0 * planeOutElems) << elemShift), inBuf[p], curP * planeInUbBytes);
            set_flag(PIPE_MTE3, PIPE_MTE2, ev);
            used[p] = true;
            p ^= 1U;
        }
    } else {
        for (uint64_t t = tBeg; t < tEnd; ++t) {
            const uint64_t col = ci * ubFactor;
            const uint64_t row = ri * copyRows;
            const uint64_t inElem = planeInElem + row * inRowStrideElems + col;
            const uint64_t outElem = plane * planeOutElems + row * run + col;
            const uint32_t curRows = static_cast<uint32_t>(MinU64(copyRows, batchDim - row));
            const uint32_t curCols = static_cast<uint32_t>(MinU64(ubFactor, run - col));
            const uint32_t rowBytes = curCols << elemShift;

            const event_t ev = (p == 0U) ? EVENT_ID0 : EVENT_ID1;
            if (used[p]) wait_flag(PIPE_MTE3, PIPE_MTE2, ev);
            RawLoad2D<1U>(inBuf[p], xGm + (inElem << elemShift), curRows, rowBytes, inRowStrideB, rowPitch);
            set_flag(PIPE_MTE2, PIPE_MTE3, ev);
            wait_flag(PIPE_MTE2, PIPE_MTE3, ev);
            RawStore2D<1U>(yGm + (outElem << elemShift), inBuf[p], curRows, rowBytes, outRowStrideB, rowPitch);
            set_flag(PIPE_MTE3, PIPE_MTE2, ev);
            used[p] = true;
            p ^= 1U;

            if (++ci == nColTiles) {
                ci = 0ULL;
                if (++ri == nRowTiles) {
                    ri = 0ULL;
                    ++plane;
                    if (t + 1ULL < tEnd) {
                        if (outerRank == 1U) {
                            planeInElem += simpleOuterStride;
                        } else if (outerRank > 1U) {
                            for (int32_t a = static_cast<int32_t>(outerRank) - 1; a >= 0; --a) {
                                outerCoord[a] += 1ULL;
                                planeInElem += outerStrides[a];
                                if (outerCoord[a] < outerDims[a]) break;
                                planeInElem -= outerDims[a] * outerStrides[a];
                                outerCoord[a] = 0ULL;
                            }
                        }
                    }
                }
            }
        }
    }
    if (used[0]) wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    if (used[1]) wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
}

__aicore__ inline void RunMatB64OrGeneral(GM_ADDR x, GM_ADDR y, GM_ADDR tiling)
{
    auto const* td = reinterpret_cast<__gm__ const ConfusionTransposeDTilingData*>(tiling);
    PreloadTiling0(td);
    const uint32_t subMode = (td->meta0 >> 10) & 0xFU;
    if (subMode == 3U) {
        const uint32_t cols = td->totalBytes32, rows = td->p0, w = td->p1;
        const uint32_t first = static_cast<uint32_t>(GetBlockIdx()) * td->p2;
        const uint32_t n = MinU32(td->p2, cols - first), pitch = AlignUpU32(w, 32U);
        auto* src = x + first * w;
        auto* ub = reinterpret_cast<__ubuf__ uint8_t*>(get_imm(0));
        if (td->p2 < rows) {
            for (uint32_t j = 0; j < n; ++j)
                copy_gm_to_ubuf_align_b8(ub + j * td->p3, src + j * w, 0, static_cast<uint16_t>(rows),
                                         w, 0, 0, (cols - 1U) * w, 0U);
        } else {
            for (uint32_t j = 0; j < rows; ++j)
                copy_gm_to_ubuf_align_b8(ub + j * pitch, src + j * cols * w, 0, static_cast<uint16_t>(n),
                                         w, 0, 0, 0U, (td->p3 - pitch) >> 5);
        }
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        auto* out = y + first * rows * w;
        if (w == pitch)
            copy_ubuf_to_gm_align_b8(out, ub, 0, 1, n * rows * w, 0, 0, 0U, 0U);
        else
            copy_ubuf_to_gm_align_b8(out, ub, 0, static_cast<uint16_t>(n * rows), w, 0, 0, 0U, 0U);
        return;
    }
    if (subMode == 2U) {
        const uint32_t first = static_cast<uint32_t>(GetBlockIdx()) * td->p5;
        const uint32_t n = MinU32(td->p5, td->totalBytes32 - first);
        auto* ub = reinterpret_cast<__ubuf__ uint8_t*>(get_imm(0));
        for (uint32_t j = 0; j < n; ++j) {
            auto* buf = ub + j * 32768U;
            const uint32_t plane = first + j;
            copy_gm_to_ubuf_align_b8(buf, x + plane * td->p3, 0, static_cast<uint16_t>(td->p0), td->p1,
                                     0, 0, td->p2, 0);
            set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
            copy_ubuf_to_gm_align_b8(y + plane * td->p4, buf, 0, static_cast<uint16_t>(td->p0), td->p1,
                                     0, 0, 0, 0);
        }
        return;
    }
    if (subMode == 0U) {
        RunMatrix<8>(x, y, tiling);
    } else {
        RunGeneralContig(x, y, tiling);
    }
}

} // namespace NsConfusionTransposeD
#endif
