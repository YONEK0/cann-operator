#ifndef __PADV3GRAD_H__
#define __PADV3GRAD_H__

#define K_MAX_SHAPE_DIM 0
#include "kernel_operator.h"
#include "pad_v3_grad_tiling_data.h"
#include "pad_v3_grad_tiling_key.h"

namespace NsPadV3Grad {

using namespace AscendC;

constexpr uint32_t MODE_CONSTANT  = 0U;
constexpr uint32_t MODE_EDGE      = 1U;
constexpr uint32_t MODE_REFLECT   = 2U;
constexpr uint32_t MODE_SYMMETRIC = 3U;
constexpr uint32_t MODE_CIRCULAR  = 4U;

constexpr int32_t MAX_SEGS = 64;

// ============================================================================
// Basic math & index mapping helpers
// ============================================================================
__aicore__ inline int64_t MinI64(int64_t a, int64_t b) { return a < b ? a : b; }
__aicore__ inline int64_t MaxI64(int64_t a, int64_t b) { return a > b ? a : b; }
__aicore__ inline int32_t MinI32(int32_t a, int32_t b) { return a < b ? a : b; }
__aicore__ inline int32_t MaxI32(int32_t a, int32_t b) { return a > b ? a : b; }
__aicore__ inline int64_t AlignUpI64(int64_t x, int64_t a) { return ((x + a - 1) / a) * a; }
__aicore__ inline int32_t AlignUpI32(int32_t x, int32_t a) { return ((x + a - 1) / a) * a; }
__aicore__ inline int32_t AlignUp8(int32_t x)  { return (x + 7) & ~7; }
__aicore__ inline int32_t AlignUp16(int32_t x) { return (x + 15) & ~15; }
__aicore__ inline int64_t CeilDivI64(int64_t a, int64_t b) { return (a + b - 1) / b; }

__aicore__ inline int32_t Gran8(int32_t x)
{
    return ((x & 7) == 0) ? 1 : (((x & 3) == 0) ? 2 : (((x & 1) == 0) ? 4 : 8));
}

__aicore__ inline int64_t GcdI64(int64_t a, int64_t b)
{
    while (b != 0) {
        int64_t t = a % b;
        a = b;
        b = t;
    }
    return a > 0 ? a : 1;
}

__aicore__ inline int64_t FloorMod64(int64_t a, int64_t m)
{
    int64_t r = a % m;
    return (r < 0) ? (r + m) : r;
}

__aicore__ inline int32_t FloorMod32(int32_t a, int32_t m)
{
    int32_t r = a % m;
    return (r < 0) ? (r + m) : r;
}

__aicore__ inline int32_t MapIdx32(int32_t j, int32_t outL, int32_t padF, uint32_t mode)
{
    const int32_t t = j - padF;
    if (mode == MODE_CONSTANT) return (t >= 0 && t < outL) ? t : -1;
    if (outL == 1) return 0;
    if (mode == MODE_EDGE) {
        if (t < 0) return 0;
        if (t >= outL) return outL - 1;
        return t;
    }
    if (mode == MODE_REFLECT) {
        if (t >= 0 && t < outL) return t;
        if (t < 0 && -t < outL) return -t;
        const int32_t P = 2 * (outL - 1);
        if (t >= outL && t <= P) return P - t;
        const int32_t k = FloorMod32(t, P);
        return (k < outL) ? k : (P - k);
    }
    if (mode == MODE_SYMMETRIC) {
        if (t >= 0 && t < outL) return t;
        if (t < 0 && -1 - t < outL) return -1 - t;
        const int32_t P = 2 * outL;
        if (t >= outL && t < P) return P - 1 - t;
        const int32_t k = FloorMod32(t, P);
        return (k < outL) ? k : (P - 1 - k);
    }
    if (t >= 0 && t < outL) return t;
    if (t < 0 && t + outL >= 0) return t + outL;
    if (t >= outL && t - outL < outL) return t - outL;
    return FloorMod32(t, outL);
}

__aicore__ inline bool IsSinglePeriodAxis(int64_t pf, int64_t pb, int64_t outL, uint32_t mode)
{
    if (pf < 0 || pb < 0 || outL <= 0) return false;
    if (outL == 1 || mode == MODE_EDGE) return true;
    if (mode == MODE_REFLECT) return (pf < outL && pb < outL);
    if (mode == MODE_SYMMETRIC || mode == MODE_CIRCULAR) return (pf <= outL && pb <= outL);
    return false;
}

struct AxisSeg {
    int64_t s0;
    int64_t d0;
    int64_t len;
    int32_t dir; // +1 forward, -1 reverse, 0 reduce-to-single-dst
};

__aicore__ inline bool NextAxisSegment(
    int64_t& j, int64_t inL, int64_t outL, int64_t padF, uint32_t mode, AxisSeg& seg)
{
    if (j >= inL || outL <= 0) return false;
    if (mode == MODE_CONSTANT) {
        int64_t s0 = MaxI64(0, padF);
        int64_t s1 = MinI64(inL, padF + outL);
        if (j <= s0 && s0 < s1) {
            seg = {s0, s0 - padF, s1 - s0, 1};
            j = inL;
            return true;
        }
        j = inL;
        return false;
    }
    if (outL == 1) {
        seg = {j, 0, inL - j, 0};
        j = inL;
        return true;
    }
    if (mode == MODE_EDGE) {
        if (j < padF) {
            int64_t e = MinI64(inL, padF);
            seg = {j, 0, e - j, 0};
            j = e;
            return true;
        }
        if (j < padF + outL) {
            int64_t e = MinI64(inL, padF + outL);
            seg = {j, j - padF, e - j, 1};
            j = e;
            return true;
        }
        seg = {j, outL - 1, inL - j, 0};
        j = inL;
        return true;
    }
    if (mode == MODE_CIRCULAR) {
        int64_t k = FloorMod64(j - padF, outL);
        int64_t len = MinI64(inL - j, outL - k);
        seg = {j, k, len, 1};
        j += len;
        return true;
    }
    if (mode == MODE_REFLECT) {
        int64_t P = 2 * (outL - 1);
        int64_t k = FloorMod64(j - padF, P);
        if (k < outL - 1) {
            int64_t len = MinI64(inL - j, (outL - 1) - k);
            seg = {j, k, len, 1};
            j += len;
            return true;
        }
        int64_t len = MinI64(inL - j, P - k);
        int64_t d0 = (P - k) - (len - 1);
        seg = {j, d0, len, -1};
        j += len;
        return true;
    }
    int64_t P = 2 * outL;
    int64_t k = FloorMod64(j - padF, P);
    if (k < outL) {
        int64_t len = MinI64(inL - j, outL - k);
        seg = {j, k, len, 1};
        j += len;
        return true;
    }
    int64_t len = MinI64(inL - j, P - k);
    int64_t d0 = P - k - len;
    seg = {j, d0, len, -1};
    j += len;
    return true;
}

// ============================================================================
// Direct Scalar L1 DCache Metadata & Paddings Reader (dc_preload, ZERO dcci!)
// ============================================================================
__aicore__ inline void PreloadPadsCache(GM_ADDR paddings, uint32_t pBytes)
{
    auto* base = reinterpret_cast<__gm__ uint64_t*>(paddings);
    dc_preload(base, 0);
    if (pBytes > 64U) dc_preload(base, 64);
}

struct CollapsedDesc {
    int32_t cRank;
    int64_t inD[PADV3GRAD_MAX_RANK];
    int64_t outD[PADV3GRAD_MAX_RANK];
    int64_t padF[PADV3GRAD_MAX_RANK];
    int64_t padB[PADV3GRAD_MAX_RANK];
    int64_t inTotal;
    int64_t outTotal;
    uint32_t mode;
    bool allZeroPad;
    bool hasNegPad;
    bool valid;
};

__aicore__ inline __attribute__((noinline)) void ParseAndCollapseScalar(
    GM_ADDR paddings, __gm__ const PadV3GradTilingData* td, __ubuf__ uint8_t* ub, CollapsedDesc& desc)
{
    (void)ub;
    desc.valid = false;
    desc.allZeroPad = true;
    desc.hasNegPad = false;
    desc.inTotal = 1;
    desc.outTotal = 1;
    desc.cRank = 0;

    const uint32_t meta0 = td->meta0;
    const int32_t rank = static_cast<int32_t>(meta0 & 0xFU);
    desc.mode = (meta0 >> 4) & 0xFU;
    const bool is64 = ((meta0 >> 8) & 1U) != 0U;
    const bool contig = ((meta0 >> 9) & 1U) != 0U;
    const uint32_t padsElems = (meta0 >> 12) & 0xFFU;
    if (rank < 1 || rank > PADV3GRAD_MAX_RANK) return;

    const uint32_t pBytes = padsElems * (is64 ? 8U : 4U);
    if (pBytes > 0U) PreloadPadsCache(paddings, pBytes);

    auto const* p32 = reinterpret_cast<__gm__ const int32_t*>(paddings);
    auto const* p64 = reinterpret_cast<__gm__ const int64_t*>(paddings);

    int32_t c = 0;
    for (int32_t d = 0; d < rank; ++d) {
        const int32_t fi = contig ? (2 * d) : d;
        const int32_t bi = contig ? (2 * d + 1) : (rank + d);
        int64_t f = 0, b = 0;
        if (static_cast<uint32_t>(fi) < padsElems) f = is64 ? p64[fi] : static_cast<int64_t>(p32[fi]);
        if (static_cast<uint32_t>(bi) < padsElems) b = is64 ? p64[bi] : static_cast<int64_t>(p32[bi]);
        const int64_t id = td->xDims[d];
        const int64_t od = id - f - b;
        if (id <= 0 || od <= 0) return;
        desc.inTotal *= id;
        desc.outTotal *= od;
        if (f != 0 || b != 0) desc.allZeroPad = false;
        if (f < 0 || b < 0) desc.hasNegPad = true;

        const bool unpad = (f == 0 && b == 0);
        if (unpad && id == 1) continue;
        if (c > 0 && unpad && desc.padF[c - 1] == 0 && desc.padB[c - 1] == 0) {
            desc.inD[c - 1] *= id;
            desc.outD[c - 1] *= od;
        } else {
            desc.inD[c] = id;
            desc.outD[c] = od;
            desc.padF[c] = f;
            desc.padB[c] = b;
            ++c;
        }
    }
    if (c == 0) {
        c = 1;
        desc.inD[0] = 1; desc.outD[0] = 1; desc.padF[0] = 0; desc.padB[0] = 0;
    }
    desc.cRank = c;
    desc.valid = true;
}

// ============================================================================
// Raw 910B (DAV_2201) DMA & Vector Primitives (ZERO TPipe / GlobalTensor!)
// ============================================================================
template <typename T>
__aicore__ inline __gm__ T* MaybeL2Bypass(__gm__ T* ptr, int64_t inTotal, int64_t outTotal)
{
    (void)inTotal;
    (void)outTotal;
    return ptr;
}

template <typename T>
__aicore__ inline void RawLoad1D(__ubuf__ T* dst, __gm__ T* src, uint32_t bytes)
{
    const uint64_t mask = reinterpret_cast<uint64_t>(dst) | reinterpret_cast<uint64_t>(src) | bytes;
    if ((mask & 31ULL) == 0ULL && (bytes >> 5) <= 65535U) {
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(dst), reinterpret_cast<__gm__ void*>(src),
                        0, 1, static_cast<uint16_t>(bytes >> 5), 0, 0);
    } else if constexpr (sizeof(T) == 2) {
        copy_gm_to_ubuf_align_b16(reinterpret_cast<__ubuf__ uint16_t*>(dst),
                                  reinterpret_cast<__gm__ uint16_t*>(src), 0, 1, bytes, 0, 0, 0, 0);
    } else {
        copy_gm_to_ubuf_align_b32(reinterpret_cast<__ubuf__ uint32_t*>(dst),
                                  reinterpret_cast<__gm__ uint32_t*>(src), 0, 1, bytes, 0, 0, 0, 0);
    }
}

template <typename T>
__aicore__ inline void RawStore1D(__gm__ T* dst, __ubuf__ T* src, uint32_t bytes)
{
    const uint64_t mask = reinterpret_cast<uint64_t>(dst) | reinterpret_cast<uint64_t>(src) | bytes;
    if ((mask & 31ULL) == 0ULL && (bytes >> 5) <= 65535U) {
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(dst), reinterpret_cast<__ubuf__ void*>(src),
                        0, 1, static_cast<uint16_t>(bytes >> 5), 0, 0);
    } else if constexpr (sizeof(T) == 2) {
        copy_ubuf_to_gm_align_b16(reinterpret_cast<__gm__ uint16_t*>(dst),
                                  reinterpret_cast<__ubuf__ uint16_t*>(src), 0, 1, bytes, 0, 0, 0, 0);
    } else {
        copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ uint32_t*>(dst),
                                  reinterpret_cast<__ubuf__ uint32_t*>(src), 0, 1, bytes, 0, 0, 0, 0);
    }
}

template <typename T>
__aicore__ inline void RawLoad2DPad(
    __ubuf__ T* dst, __gm__ T* src, uint16_t nBurst, uint32_t lenBytes,
    uint8_t leftPad, uint8_t rightPad, uint32_t gmGapBytes, uint32_t ubGapBlks)
{
    if (leftPad == 0U && rightPad == 0U && gmGapBytes == 0U && ubGapBlks == 0U) {
        const uint64_t totalBytes = static_cast<uint64_t>(nBurst) * lenBytes;
        if (totalBytes <= 0xFFFFFFFFULL && ((lenBytes & 31U) == 0U)) {
            RawLoad1D<T>(dst, src, static_cast<uint32_t>(totalBytes));
            return;
        }
    }
    if (leftPad == 0U && rightPad == 0U) {
        const uint64_t mask = reinterpret_cast<uint64_t>(dst) | reinterpret_cast<uint64_t>(src) |
                              lenBytes | gmGapBytes;
        if ((mask & 31ULL) == 0ULL && (lenBytes >> 5) <= 65535U &&
            (gmGapBytes >> 5) <= 65535U && ubGapBlks <= 65535U) {
            copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(dst), reinterpret_cast<__gm__ void*>(src),
                            0, nBurst, static_cast<uint16_t>(lenBytes >> 5),
                            static_cast<uint16_t>(gmGapBytes >> 5), static_cast<uint16_t>(ubGapBlks));
            return;
        }
    }
    if constexpr (sizeof(T) == 2) {
        copy_gm_to_ubuf_align_b16(reinterpret_cast<__ubuf__ uint16_t*>(dst),
                                  reinterpret_cast<__gm__ uint16_t*>(src),
                                  0, nBurst, lenBytes, leftPad, rightPad, gmGapBytes, ubGapBlks);
    } else {
        copy_gm_to_ubuf_align_b32(reinterpret_cast<__ubuf__ uint32_t*>(dst),
                                  reinterpret_cast<__gm__ uint32_t*>(src),
                                  0, nBurst, lenBytes, leftPad, rightPad, gmGapBytes, ubGapBlks);
    }
}

template <typename T>
__aicore__ inline void RawStore2D(
    __gm__ T* dst, __ubuf__ T* src, uint16_t nBurst, uint32_t lenBytes,
    uint32_t ubGapBlks, uint32_t gmGapBytes = 0U)
{
    if (ubGapBlks == 0U && gmGapBytes == 0U && ((lenBytes & 31U) == 0U)) {
        const uint64_t totalBytes = static_cast<uint64_t>(nBurst) * lenBytes;
        if (totalBytes <= 0xFFFFFFFFULL) {
            RawStore1D<T>(dst, src, static_cast<uint32_t>(totalBytes));
            return;
        }
    }
    const uint64_t mask = reinterpret_cast<uint64_t>(dst) | reinterpret_cast<uint64_t>(src) |
                          lenBytes | gmGapBytes;
    if ((mask & 31ULL) == 0ULL && (lenBytes >> 5) <= 65535U &&
        ubGapBlks <= 65535U && (gmGapBytes >> 5) <= 65535U) {
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(dst), reinterpret_cast<__ubuf__ void*>(src),
                        0, nBurst, static_cast<uint16_t>(lenBytes >> 5),
                        static_cast<uint16_t>(ubGapBlks), static_cast<uint16_t>(gmGapBytes >> 5));
        return;
    }
    if constexpr (sizeof(T) == 2) {
        copy_ubuf_to_gm_align_b16(reinterpret_cast<__gm__ uint16_t*>(dst),
                                  reinterpret_cast<__ubuf__ uint16_t*>(src),
                                  0, nBurst, lenBytes, 0, 0, ubGapBlks, gmGapBytes);
    } else {
        copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ uint32_t*>(dst),
                                  reinterpret_cast<__ubuf__ uint32_t*>(src),
                                  0, nBurst, lenBytes, 0, 0, ubGapBlks, gmGapBytes);
    }
}

// ============================================================================
// Raw Vector Primitives
// ============================================================================
__aicore__ inline void VecAddF32(__ubuf__ float* dst, __ubuf__ float* s0, __ubuf__ float* s1, int32_t n)
{
    set_mask_norm();
    int32_t off = 0;
    while (n - off >= 64) {
        int32_t reps = (n - off) >> 6;
        if (reps > 255) reps = 255;
        set_vector_mask(0, ~uint64_t(0));
        vadd(dst + off, s0 + off, s1 + off, static_cast<uint8_t>(reps), 1, 1, 1, 8, 8, 8);
        off += reps << 6;
    }
    const int32_t rem = n - off;
    if (rem > 0) {
        set_vector_mask(0, (uint64_t(1) << rem) - 1ULL);
        vadd(dst + off, s0 + off, s1 + off, 1, 1, 1, 1, 8, 8, 8);
    }
}

__aicore__ inline void VecCopyF32(__ubuf__ float* dst, __ubuf__ float* src, int32_t n)
{
    set_mask_norm();
    int32_t off = 0;
    while (n - off >= 64) {
        int32_t reps = (n - off) >> 6;
        if (reps > 255) reps = 255;
        set_vector_mask(0, ~uint64_t(0));
        vadds(dst + off, src + off, 0.0f, static_cast<uint8_t>(reps), 1, 1, 8, 8);
        off += reps << 6;
    }
    const int32_t rem = n - off;
    if (rem > 0) {
        set_vector_mask(0, (uint64_t(1) << rem) - 1ULL);
        vadds(dst + off, src + off, 0.0f, 1, 1, 1, 8, 8);
    }
}

__aicore__ inline void VecDupF32(__ubuf__ float* dst, float val, int32_t n)
{
    set_mask_norm();
    int32_t off = 0;
    while (n - off >= 64) {
        int32_t reps = (n - off) >> 6;
        if (reps > 255) reps = 255;
        set_vector_mask(0, ~uint64_t(0));
        vector_dup(dst + off, val, static_cast<uint8_t>(reps), 1, 1, 8, 8);
        off += reps << 6;
    }
    const int32_t rem = n - off;
    if (rem > 0) {
        set_vector_mask(0, (uint64_t(1) << rem) - 1ULL);
        vector_dup(dst + off, val, 1, 1, 1, 8, 8);
    }
}

__aicore__ inline void VecDupZeroT(__ubuf__ uint8_t* dst, int32_t bytes)
{
    VecDupF32(reinterpret_cast<__ubuf__ float*>(dst), 0.0f, (bytes + 3) >> 2);
}

__aicore__ inline void VecAddsI32(__ubuf__ int32_t* dst, __ubuf__ int32_t* src, int32_t sc, int32_t n)
{
    set_mask_norm();
    int32_t off = 0;
    while (n - off >= 64) {
        int32_t reps = (n - off) >> 6;
        if (reps > 255) reps = 255;
        set_vector_mask(0, ~uint64_t(0));
        vadds(dst + off, src + off, sc, static_cast<uint8_t>(reps), 1, 1, 8, 8);
        off += reps << 6;
    }
    const int32_t rem = n - off;
    if (rem > 0) {
        set_vector_mask(0, (uint64_t(1) << rem) - 1ULL);
        vadds(dst + off, src + off, sc, 1, 1, 1, 8, 8);
    }
}

__aicore__ inline void VecMinsI32(__ubuf__ int32_t* dst, __ubuf__ int32_t* src, int32_t sc, int32_t n)
{
    set_mask_norm();
    int32_t off = 0;
    while (n - off >= 64) {
        int32_t reps = (n - off) >> 6;
        if (reps > 255) reps = 255;
        set_vector_mask(0, ~uint64_t(0));
        vmins(dst + off, src + off, sc, static_cast<uint8_t>(reps), 1, 1, 8, 8);
        off += reps << 6;
    }
    const int32_t rem = n - off;
    if (rem > 0) {
        set_vector_mask(0, (uint64_t(1) << rem) - 1ULL);
        vmins(dst + off, src + off, sc, 1, 1, 1, 8, 8);
    }
}

__aicore__ inline void VecGatherF32(__ubuf__ float* dst, __ubuf__ float* src, __ubuf__ uint32_t* idx, int32_t n)
{
    set_mask_norm();
    const uint32_t baseAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(src));
    int32_t off = 0;
    while (n - off >= 64) {
        int32_t reps = (n - off) >> 6;
        if (reps > 255) reps = 255;
        set_vector_mask(0, ~uint64_t(0));
        vgather(reinterpret_cast<__ubuf__ uint32_t*>(dst + off), idx + off, baseAddr, 8U, static_cast<uint8_t>(reps));
        off += reps << 6;
    }
    const int32_t rem = n - off;
    if (rem > 0) {
        set_vector_mask(0, (uint64_t(1) << rem) - 1ULL);
        vgather(reinterpret_cast<__ubuf__ uint32_t*>(dst + off), idx + off, baseAddr, 8U, 1);
    }
}

__aicore__ inline void VecGatherB16(__ubuf__ uint16_t* dst, __ubuf__ uint16_t* src, __ubuf__ uint32_t* idx, int32_t n)
{
    set_mask_norm();
    const uint32_t baseAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(src));
    int32_t off = 0;
    while (n - off >= 128) {
        int32_t reps = (n - off) >> 7;
        if (reps > 255) reps = 255;
        set_vector_mask(~uint64_t(0), ~uint64_t(0));
        vgather(dst + off, idx + off, baseAddr, 8U, static_cast<uint8_t>(reps));
        off += reps << 7;
    }
    const int32_t rem = n - off;
    if (rem > 0) {
        if (rem >= 64) {
            const uint64_t hi = (rem == 128) ? ~uint64_t(0) : ((uint64_t(1) << (rem - 64)) - 1ULL);
            set_vector_mask(hi, ~uint64_t(0));
        } else {
            set_vector_mask(0, (uint64_t(1) << rem) - 1ULL);
        }
        vgather(dst + off, idx + off, baseAddr, 8U, 1);
    }
}

// Native-dtype Gather: 128 halfs/repeat (b16) OR 64 floats/repeat (b32) — ZERO interior Cast for f16!
template <typename T>
__aicore__ inline void VecGatherT(__ubuf__ T* dst, __ubuf__ T* src, __ubuf__ uint32_t* idx, int32_t n)
{
    if constexpr (sizeof(T) == 2) {
        VecGatherB16(reinterpret_cast<__ubuf__ uint16_t*>(dst), reinterpret_cast<__ubuf__ uint16_t*>(src), idx, n);
    } else {
        VecGatherF32(reinterpret_cast<__ubuf__ float*>(dst), reinterpret_cast<__ubuf__ float*>(src), idx, n);
    }
}

__aicore__ inline void ConvF16ToF32(__ubuf__ float* dst, __ubuf__ half* src, int32_t n)
{
    set_mask_norm();
    int32_t off = 0;
    while (n - off >= 64) {
        int32_t r = (n - off) >> 6;
        if (r > 255) r = 255;
        set_vector_mask(0, ~uint64_t(0));
        vconv_f162f32(dst + off, src + off, static_cast<uint8_t>(r), 1, 1, 8, 4);
        off += r << 6;
    }
    const int32_t rem = n - off;
    if (rem > 0) {
        set_vector_mask(0, (uint64_t(1) << rem) - 1ULL);
        vconv_f162f32(dst + off, src + off, 1, 1, 1, 8, 4);
    }
}

__aicore__ inline void ConvF32ToF16(__ubuf__ half* dst, __ubuf__ float* src, int32_t n)
{
    set_mask_norm();
    int32_t off = 0;
    while (n - off >= 64) {
        int32_t r = (n - off) >> 6;
        if (r > 255) r = 255;
        set_vector_mask(0, ~uint64_t(0));
        vconv_f322f16(dst + off, src + off, static_cast<uint8_t>(r), 1, 1, 4, 8);
        off += r << 6;
    }
    const int32_t rem = n - off;
    if (rem > 0) {
        set_vector_mask(0, (uint64_t(1) << rem) - 1ULL);
        vconv_f322f16(dst + off, src + off, 1, 1, 1, 4, 8);
    }
}

// ============================================================================
// Ultra-Compact Single-Instruction Vector Ops for n <= 8192 (64-elem padded UB)
// Zero while-loops, zero noinline calls (~16 bytes inline!)
// ============================================================================
__aicore__ inline void VecAddSmall(__ubuf__ float* dst, __ubuf__ float* s0, __ubuf__ float* s1, int32_t n)
{
    set_mask_norm();
    set_vector_mask(0, ~uint64_t(0));
    vadd(dst, s0, s1, static_cast<uint8_t>((n + 63) >> 6), 1, 1, 1, 8, 8, 8);
}

__aicore__ inline void VecAddsSmall(__ubuf__ int32_t* dst, __ubuf__ int32_t* src, int32_t sc, int32_t n)
{
    set_mask_norm();
    set_vector_mask(0, ~uint64_t(0));
    vadds(dst, src, sc, static_cast<uint8_t>((n + 63) >> 6), 1, 1, 8, 8);
}

__aicore__ inline void VecMinsSmall(__ubuf__ int32_t* dst, __ubuf__ int32_t* src, int32_t sc, int32_t n)
{
    set_mask_norm();
    set_vector_mask(0, ~uint64_t(0));
    vmins(dst, src, sc, static_cast<uint8_t>((n + 63) >> 6), 1, 1, 8, 8);
}

__aicore__ inline void VecDupSmall(__ubuf__ float* dst, float val, int32_t n)
{
    set_mask_norm();
    set_vector_mask(0, ~uint64_t(0));
    vector_dup(dst, val, static_cast<uint8_t>((n + 63) >> 6), 1, 1, 8, 8);
}

__aicore__ inline void ConvF16ToF32Small(__ubuf__ float* dst, __ubuf__ half* src, int32_t n)
{
    set_mask_norm();
    set_vector_mask(0, ~uint64_t(0));
    vconv_f162f32(dst, src, static_cast<uint8_t>((n + 63) >> 6), 1, 1, 8, 4);
}

__aicore__ inline void ConvF32ToF16Small(__ubuf__ half* dst, __ubuf__ float* src, int32_t n)
{
    set_mask_norm();
    set_vector_mask(0, ~uint64_t(0));
    vconv_f322f16(dst, src, static_cast<uint8_t>((n + 63) >> 6), 1, 1, 4, 8);
}

__aicore__ inline void VecGatherSmall(__ubuf__ float* dst, __ubuf__ float* src, __ubuf__ uint32_t* idx, int32_t n)
{
    set_mask_norm();
    const uint32_t baseAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(src));
    const int32_t reps = n >> 6;
    if (reps > 0) {
        set_vector_mask(0, ~uint64_t(0));
        vgather(reinterpret_cast<__ubuf__ uint32_t*>(dst), idx, baseAddr, 8U, static_cast<uint8_t>(reps));
    }
    const int32_t off = reps << 6;
    const int32_t rem = n - off;
    if (rem > 0) {
        set_vector_mask(0, (uint64_t(1) << rem) - 1ULL);
        vgather(reinterpret_cast<__ubuf__ uint32_t*>(dst + off), idx + off, baseAddr, 8U, 1);
    }
}

// 1-row (or 64-elem grouped for strideW=8/16/32) bitmask for vreducev2
__aicore__ inline __attribute__((noinline)) int32_t BuildRowMaskVReduce(__ubuf__ uint32_t* maskBuf, int32_t outW, int32_t strideW)
{
    if (strideW == 8 || strideW == 16 || strideW == 32) {
        const uint32_t m1 = (outW >= 32) ? 0xFFFFFFFFU : ((1U << outW) - 1U);
        uint32_t w0 = m1;
        if (strideW == 8) w0 = m1 | (m1 << 8) | (m1 << 16) | (m1 << 24);
        else if (strideW == 16) w0 = m1 | (m1 << 16);
        maskBuf[0] = w0;
        maskBuf[1] = w0;
        for (int32_t w = 2; w < 8; ++w) maskBuf[w] = 0U;
        return 64 / strideW; // superRows per 64-elem repeat
    }
    const int32_t nWords = (strideW + 31) >> 5;
    const int32_t nWordsAl = AlignUpI32(nWords, 8);
    for (int32_t w = 0; w < nWordsAl; ++w) {
        const int32_t bit0 = w << 5;
        if (bit0 + 32 <= outW) {
            maskBuf[w] = 0xFFFFFFFFU;
        } else if (bit0 < outW) {
            maskBuf[w] = (1U << (outW - bit0)) - 1U;
        } else {
            maskBuf[w] = 0U;
        }
    }
    return 1;
}

// 1-row (or 64-elem grouped) bitmask for strideW <= 64 (ZERO loops, ~80 B!)
__aicore__ inline int32_t BuildRowMask64(__ubuf__ uint32_t* maskBuf, int32_t outW, int32_t strideW)
{
    const uint32_t m0 = (outW >= 32) ? 0xFFFFFFFFU : ((1U << outW) - 1U);
    if (strideW == 8 || strideW == 16 || strideW == 32) {
        const uint32_t w0 = (strideW == 8) ? (m0 * 0x01010101U) : ((strideW == 16) ? (m0 | (m0 << 16)) : m0);
        maskBuf[0] = w0;
        maskBuf[1] = w0;
        return 64 / strideW;
    }
    maskBuf[0] = m0;
    maskBuf[1] = (outW > 32) ? ((outW >= 64) ? 0xFFFFFFFFU : ((1U << (outW - 32)) - 1U)) : 0U;
    return 1;
}

// Ultra-compact branchless mask for _0 (strideW in {8,16,24,32}, outW < strideW -> outW <= 31!):
// Returns rowShift in {0,1,2,3} via single CLZ (ZERO division, ZERO branches!)
__aicore__ inline int32_t BuildRowMask32Clz(__ubuf__ uint32_t* maskBuf, int32_t outW, int32_t strideW)
{
    const uint32_t m0 = (1U << outW) - 1U;
    const bool isPow2 = (strideW & (strideW - 1)) == 0; // true for 8,16,32; false for 24!
    const uint32_t w0 = (strideW == 8) ? (m0 * 0x01010101U) : ((strideW == 16) ? (m0 | (m0 << 16)) : m0);
    maskBuf[0] = w0;
    maskBuf[1] = isPow2 ? w0 : 0U;
    return isPow2 ? (__builtin_clz(static_cast<uint32_t>(strideW)) - 25) : 0;
}

// 100% INLINE mask builder for ANY strideW -> ZERO mid-function noinline calls -> TRUE LEAF _1/_2!
__aicore__ inline int32_t BuildRowMaskInlineClz(__ubuf__ uint32_t* maskBuf, int32_t outW, int32_t strideW)
{
    if (__builtin_expect(strideW <= 64, 1)) {
        const uint32_t m0 = (outW >= 32) ? 0xFFFFFFFFU : ((1U << outW) - 1U);
        const bool grpOk = (strideW < 64) && ((strideW & (strideW - 1)) == 0);
        if (grpOk) {
            const uint32_t w0 = (strideW == 8) ? (m0 * 0x01010101U) : ((strideW == 16) ? (m0 | (m0 << 16)) : m0);
            maskBuf[0] = w0;
            maskBuf[1] = w0;
            return __builtin_clz(static_cast<uint32_t>(strideW)) - 25;
        }
        maskBuf[0] = m0;
        maskBuf[1] = (outW > 32) ? ((outW >= 64) ? 0xFFFFFFFFU : ((1U << (outW - 32)) - 1U)) : 0U;
        return 0;
    }
    const int32_t nW = AlignUp8((strideW + 31) >> 5);
    #pragma clang loop unroll(disable)
    for (int32_t w = 0; w < nW; ++w) {
        const int32_t rem = outW - (w << 5);
        maskBuf[w] = (rem >= 32) ? 0xFFFFFFFFU : ((rem > 0) ? ((1U << rem) - 1U) : 0U);
    }
    return 0;
}

// 1-plane bitmask for vreducev2: streaming write-only (ZERO UB reads, ZERO stack array!)
__aicore__ inline void BuildPlaneMaskVReduce(
    __ubuf__ uint32_t* maskBuf, int32_t inH, int32_t pfH, int32_t outH, int32_t outW, int32_t strideW)
{
    const uint32_t nWordsAl = static_cast<uint32_t>(AlignUpI32((inH * strideW + 31) >> 5, 8));
    uint32_t curW = 0U, curV = 0U;
    #pragma clang loop unroll(disable)
    for (int32_t r = pfH; r < pfH + outH; ++r) {
        const uint32_t b0 = static_cast<uint32_t>(r * strideW);
        const uint32_t b1 = b0 + static_cast<uint32_t>(outW);
        const uint32_t w0 = b0 >> 5;
        const uint32_t w1 = (b1 - 1U) >> 5;
        #pragma clang loop unroll(disable)
        while (curW < w0) { maskBuf[curW++] = curV; curV = 0U; }
        if (w0 == w1) {
            const uint32_t len = b1 - b0;
            curV |= (((len == 32U) ? 0xFFFFFFFFU : ((1U << len) - 1U)) << (b0 & 31U));
        } else {
            maskBuf[curW++] = curV | (0xFFFFFFFFU << (b0 & 31U));
            #pragma clang loop unroll(disable)
            while (curW < w1) maskBuf[curW++] = 0xFFFFFFFFU;
            const uint32_t remB = b1 & 31U;
            curV = (remB == 0U) ? 0xFFFFFFFFU : ((1U << remB) - 1U);
        }
    }
    #pragma clang loop unroll(disable)
    while (curW < nWordsAl) { maskBuf[curW++] = curV; curV = 0U; }
}

__aicore__ inline void RunVReduceF32(
    __ubuf__ float* dst, __ubuf__ float* src, __ubuf__ uint32_t* maskBuf, int32_t elemPerRep, int32_t reps)
{
    set_mask_count();
    set_vector_mask(0, static_cast<uint64_t>(elemPerRep));
    vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(dst),
              reinterpret_cast<__ubuf__ uint32_t*>(src),
              maskBuf, static_cast<uint16_t>(reps), 1U, 0U,
              static_cast<uint16_t>(elemPerRep >> 3), 0U);
    set_mask_norm();
    set_vector_mask(0, ~uint64_t(0));
}

__aicore__ inline void RawVecColFold(
    __ubuf__ float* base, __ubuf__ float* sumUb, __ubuf__ float* brcUb,
    uint8_t nR, uint8_t rowBlksU8, int32_t sBlk, uint64_t srcMask, int32_t dBlk, uint64_t dstMask)
{
    set_mask_norm();
    set_vector_mask(0, srcMask);
    vcadd(sumUb, base + sBlk, nR, 1, 1, rowBlksU8, false);
    pipe_barrier(PIPE_V);
    set_vector_mask(0, ~uint64_t(0));
    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(brcUb),
          reinterpret_cast<__ubuf__ uint32_t*>(sumUb),
          1, 8, static_cast<uint8_t>((static_cast<uint32_t>(nR) + 7U) >> 3));
    pipe_barrier(PIPE_V);
    set_vector_mask(0, dstMask);
    vadd(base + dBlk, base + dBlk, brcUb, nR, 1, 1, 1, rowBlksU8, rowBlksU8, 1);
    pipe_barrier(PIPE_V);
}

// Chunked column-range sum-and-add for MODE_EDGE of ANY width (supports padW > 56!)
__aicore__ inline __attribute__((noinline)) void RawVecColFoldRange(
    __ubuf__ float* base, __ubuf__ float* sumUb, __ubuf__ float* brcUb,
    uint8_t nR, uint8_t rowBlksU8, int32_t colStart, int32_t colCnt, int32_t dCol)
{
    const int32_t dBlk = (dCol >> 3) << 3;
    const uint64_t dMask = uint64_t(1) << (dCol & 7);
    int32_t c = colStart;
    const int32_t cEnd = colStart + colCnt;
    while (c < cEnd) {
        const int32_t sBlk = (c >> 3) << 3;
        const int32_t bit0 = c & 7;
        const int32_t take = MinI32(cEnd - c, 64 - bit0);
        const uint64_t sMask = (take == 64) ? ~uint64_t(0) : (((uint64_t(1) << take) - 1ULL) << bit0);
        RawVecColFold(base, sumUb, brcUb, nR, rowBlksU8, sBlk, sMask, dBlk, dMask);
        c += take;
    }
}

__aicore__ inline __attribute__((noinline)) void ReduceSumF32InPlace(__ubuf__ float* buf, __ubuf__ float* outScalarUb, int32_t n)
{
    const int32_t nAl = AlignUpI32(n, 8);
    if (nAl > n) {
        const int32_t tailBase = n & ~7;
        const int32_t keep = n - tailBase;
        const uint64_t zeroMask = 0xFFULL ^ ((uint64_t(1) << keep) - 1ULL);
        set_mask_norm();
        set_vector_mask(0, zeroMask);
        vector_dup(buf + tailBase, 0.0f, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
    int32_t cur = nAl;
    while (cur > 64) {
        int32_t halfN = (cur >> 1) & ~7;
        if (halfN == 0) break;
        int32_t hiN = cur - halfN;
        VecAddF32(buf, buf, buf + hiN, halfN);
        pipe_barrier(PIPE_V);
        cur = hiN;
    }
    set_mask_norm();
    set_vector_mask(0, (cur == 64) ? ~uint64_t(0) : ((uint64_t(1) << cur) - 1ULL));
    vcadd(outScalarUb, buf, 1, 1, 1, 8, false);
    pipe_barrier(PIPE_V);
}

// ============================================================================
// Zero-Stack Direct VA-Register Hardware 16x8 VNCHWCONV Float Transpose
// ============================================================================
__aicore__ inline void SetVaSrc16(uint64_t b, uint64_t sr)
{
    uint64_t s0[8] = {
        b, b + sr, b + 2 * sr, b + 3 * sr,
        b + 4 * sr, b + 5 * sr, b + 6 * sr, b + 7 * sr
    };
    uint64_t b8 = b + 8 * sr;
    uint64_t s1[8] = {
        b8, b8 + sr, b8 + 2 * sr, b8 + 3 * sr,
        b8 + 4 * sr, b8 + 5 * sr, b8 + 6 * sr, b8 + 7 * sr
    };
    set_va_reg_sb(VA2, s0);
    set_va_reg_sb(VA3, s1);
}

__aicore__ inline void SetVaDst16(uint64_t d, uint64_t dr)
{
    uint64_t d0[8] = {
        d, d + 32ULL,
        d + dr, d + dr + 32ULL,
        d + 2 * dr, d + 2 * dr + 32ULL,
        d + 3 * dr, d + 3 * dr + 32ULL
    };
    uint64_t d4 = d + 4 * dr;
    uint64_t d1[8] = {
        d4, d4 + 32ULL,
        d4 + dr, d4 + dr + 32ULL,
        d4 + 2 * dr, d4 + 2 * dr + 32ULL,
        d4 + 3 * dr, d4 + 3 * dr + 32ULL
    };
    set_va_reg_sb(VA0, d0);
    set_va_reg_sb(VA1, d1);
}

__aicore__ inline void SetVaSrc16Slim(uint64_t b, uint64_t sr)
{
    uint64_t s0[8], s1[8];
    uint64_t p = b;
    s0[0] = p; p += sr; s0[1] = p; p += sr; s0[2] = p; p += sr; s0[3] = p; p += sr;
    s0[4] = p; p += sr; s0[5] = p; p += sr; s0[6] = p; p += sr; s0[7] = p; p += sr;
    s1[0] = p; p += sr; s1[1] = p; p += sr; s1[2] = p; p += sr; s1[3] = p; p += sr;
    s1[4] = p; p += sr; s1[5] = p; p += sr; s1[6] = p; p += sr; s1[7] = p;
    set_va_reg_sb(VA2, s0);
    set_va_reg_sb(VA3, s1);
}

__aicore__ inline void SetVaDst16Slim(uint64_t d, uint64_t dr)
{
    uint64_t d0[8], d1[8];
    uint64_t p = d;
    d0[0] = p; d0[1] = p + 32ULL; p += dr;
    d0[2] = p; d0[3] = p + 32ULL; p += dr;
    d0[4] = p; d0[5] = p + 32ULL; p += dr;
    d0[6] = p; d0[7] = p + 32ULL; p += dr;
    d1[0] = p; d1[1] = p + 32ULL; p += dr;
    d1[2] = p; d1[3] = p + 32ULL; p += dr;
    d1[4] = p; d1[5] = p + 32ULL; p += dr;
    d1[6] = p; d1[7] = p + 32ULL;
    set_va_reg_sb(VA0, d0);
    set_va_reg_sb(VA1, d1);
}

__aicore__ inline void VecAddRowSlim(__ubuf__ float* dst, __ubuf__ float* src, int32_t rowStr, uint8_t repB, uint8_t pBU8)
{
    if (rowStr <= 64) {
        set_vector_mask(0, (rowStr == 64) ? ~uint64_t(0) : ((uint64_t(1) << rowStr) - 1ULL));
        vadd(dst, dst, src, repB, 1, 1, 1, pBU8, pBU8, pBU8);
    } else {
        const int32_t f64 = rowStr >> 6;
        const int32_t r64 = rowStr & 63;
        set_vector_mask(0, ~uint64_t(0));
        vadd(dst, dst, src, static_cast<uint8_t>(f64), 1, 1, 1, 8, 8, 8);
        if (r64 > 0) {
            set_vector_mask(0, (uint64_t(1) << r64) - 1ULL);
            vadd(dst + (f64 << 6), dst + (f64 << 6), src + (f64 << 6), 1, 1, 1, 1, 8, 8, 8);
        }
    }
}

__aicore__ inline __attribute__((noinline)) void TransposeF32(
    __ubuf__ float* dstPtr, __ubuf__ float* srcPtr,
    int64_t rows, int64_t cols, int64_t srcStride)
{
    const int64_t rowsAl16 = AlignUpI64(rows, 16);
    const int64_t nColBlks = CeilDivI64(cols, 8);
    const int64_t nFull16 = rows / 16;
    const int64_t remRows = rows - nFull16 * 16;
    const uint64_t srcBase = reinterpret_cast<uint64_t>(srcPtr);
    const uint64_t dstBase = reinterpret_cast<uint64_t>(dstPtr);
    const uint64_t srcRowBytes = static_cast<uint64_t>(srcStride) * 4ULL;
    const uint64_t dstRowBytes = static_cast<uint64_t>(rowsAl16) * 4ULL;

    if (nFull16 > 0) {
        if (nColBlks >= nFull16 && nColBlks <= 255) {
            const uint16_t sRep = (nColBlks > 1) ? 1U : 0U;
            const uint16_t dRep = (nColBlks > 1) ? static_cast<uint16_t>(rowsAl16) : 0U;
            const uint64_t srcStep = 16ULL * srcRowBytes;
            for (int64_t rb = 0; rb < nFull16; ++rb) {
                SetVaSrc16(srcBase + static_cast<uint64_t>(rb) * srcStep, srcRowBytes);
                SetVaDst16(dstBase + static_cast<uint64_t>(rb) * 64ULL, dstRowBytes);
                scatter_vnchwconv_b32(VA0, VA2, static_cast<uint8_t>(nColBlks), dRep, sRep);
            }
        } else {
            const uint16_t sRep = (nFull16 > 1) ? static_cast<uint16_t>(2 * srcStride) : 0U;
            const uint16_t dRep = (nFull16 > 1) ? 2U : 0U;
            const uint64_t dstStep = 8ULL * dstRowBytes;
            for (int64_t t = 0; t < nColBlks; ++t) {
                SetVaSrc16(srcBase + static_cast<uint64_t>(t) * 32ULL, srcRowBytes);
                SetVaDst16(dstBase + static_cast<uint64_t>(t) * dstStep, dstRowBytes);
                scatter_vnchwconv_b32(VA0, VA2, static_cast<uint8_t>(nFull16), dRep, sRep);
            }
        }
    }
    if (remRows > 0) {
        const uint64_t rBaseAddr = srcBase + static_cast<uint64_t>(nFull16 * 16) * srcRowBytes;
        const uint64_t dOff = static_cast<uint64_t>(nFull16 * 16) * 4ULL;
        const uint64_t dstStep = 8ULL * dstRowBytes;
        for (int64_t c0 = 0; c0 < nColBlks; c0 += 255) {
            const int64_t cnt = MinI64(255, nColBlks - c0);
            const uint64_t sb = rBaseAddr + static_cast<uint64_t>(c0) * 32ULL;
            uint64_t s0[8] = {
                sb,
                (1 < remRows) ? (sb + srcRowBytes) : sb,
                (2 < remRows) ? (sb + 2 * srcRowBytes) : sb,
                (3 < remRows) ? (sb + 3 * srcRowBytes) : sb,
                (4 < remRows) ? (sb + 4 * srcRowBytes) : sb,
                (5 < remRows) ? (sb + 5 * srcRowBytes) : sb,
                (6 < remRows) ? (sb + 6 * srcRowBytes) : sb,
                (7 < remRows) ? (sb + 7 * srcRowBytes) : sb
            };
            uint64_t s1[8] = {
                (8  < remRows) ? (sb + 8  * srcRowBytes) : sb,
                (9  < remRows) ? (sb + 9  * srcRowBytes) : sb,
                (10 < remRows) ? (sb + 10 * srcRowBytes) : sb,
                (11 < remRows) ? (sb + 11 * srcRowBytes) : sb,
                (12 < remRows) ? (sb + 12 * srcRowBytes) : sb,
                (13 < remRows) ? (sb + 13 * srcRowBytes) : sb,
                (14 < remRows) ? (sb + 14 * srcRowBytes) : sb,
                (15 < remRows) ? (sb + 15 * srcRowBytes) : sb
            };
            set_va_reg_sb(VA2, s0);
            set_va_reg_sb(VA3, s1);
            SetVaDst16(dstBase + static_cast<uint64_t>(c0) * dstStep + dOff, dstRowBytes);
            const uint16_t sRep = (cnt > 1) ? 1U : 0U;
            const uint16_t dRep = (cnt > 1) ? static_cast<uint16_t>(rowsAl16) : 0U;
            scatter_vnchwconv_b32(VA0, VA2, static_cast<uint8_t>(cnt), dRep, sRep);
        }
    }
    pipe_barrier(PIPE_V);
}

__aicore__ inline __attribute__((noinline)) void FoldRowsF32(
    __ubuf__ float* buf, int64_t outLen, int64_t pf, int64_t pb, int64_t rowStride, uint32_t mode)
{
    if (pf == 0 && pb == 0) return;
    const bool isEdge = (mode == MODE_EDGE) || (outLen == 1);
    if (isEdge) {
        if (pf >= 4 || pb >= 4) {
            int64_t remF = pf, remB = pb;
            const int64_t bBase = pf + outLen;
            while (remF > 1 || remB > 1) {
                if (remF > 1) {
                    int64_t halfF = remF >> 1;
                    int64_t hiF = remF - halfF;
                    VecAddF32(buf, buf, buf + hiF * rowStride, static_cast<int32_t>(halfF * rowStride));
                    remF = hiF;
                }
                if (remB > 1) {
                    int64_t halfB = remB >> 1;
                    int64_t hiB = remB - halfB;
                    VecAddF32(buf + bBase * rowStride, buf + bBase * rowStride,
                              buf + (bBase + hiB) * rowStride, static_cast<int32_t>(halfB * rowStride));
                    remB = hiB;
                }
                pipe_barrier(PIPE_V);
            }
            if (pf > 0) {
                VecAddF32(buf + pf * rowStride, buf + pf * rowStride, buf, static_cast<int32_t>(rowStride));
                if (outLen == 1 && pb > 0) pipe_barrier(PIPE_V);
            }
            if (pb > 0) {
                VecAddF32(buf + (pf + outLen - 1) * rowStride, buf + (pf + outLen - 1) * rowStride,
                          buf + bBase * rowStride, static_cast<int32_t>(rowStride));
            }
            pipe_barrier(PIPE_V);
            return;
        }
        for (int32_t k = 0; k < static_cast<int32_t>(pf); ++k) {
            VecAddF32(buf + pf * rowStride, buf + pf * rowStride, buf + k * rowStride, static_cast<int32_t>(rowStride));
            pipe_barrier(PIPE_V);
        }
        for (int32_t k = 0; k < static_cast<int32_t>(pb); ++k) {
            int32_t sk = static_cast<int32_t>(pf + outLen) + k;
            VecAddF32(buf + (pf + outLen - 1) * rowStride, buf + (pf + outLen - 1) * rowStride,
                      buf + sk * rowStride, static_cast<int32_t>(rowStride));
            pipe_barrier(PIPE_V);
        }
        return;
    }
    if (mode == MODE_CIRCULAR && pf <= outLen && pb <= outLen) {
        const bool disjoint = (pf + pb <= outLen);
        if (pf > 0) {
            VecAddF32(buf + outLen * rowStride, buf + outLen * rowStride, buf, static_cast<int32_t>(pf * rowStride));
            if (!disjoint && pb > 0) pipe_barrier(PIPE_V);
        }
        if (pb > 0) {
            VecAddF32(buf + pf * rowStride, buf + pf * rowStride, buf + (pf + outLen) * rowStride,
                      static_cast<int32_t>(pb * rowStride));
        }
        pipe_barrier(PIPE_V);
        return;
    }
    const bool needPerF = (pf >= outLen);
    if (pf > 0) {
        for (int32_t k = 0; k < static_cast<int32_t>(pf); ++k) {
            int32_t d = MapIdx32(k, static_cast<int32_t>(outLen), static_cast<int32_t>(pf), mode);
            VecAddF32(buf + (pf + d) * rowStride, buf + (pf + d) * rowStride, buf + k * rowStride,
                      static_cast<int32_t>(rowStride));
            if (needPerF) pipe_barrier(PIPE_V);
        }
        if (!needPerF) pipe_barrier(PIPE_V);
    }
    const bool needPerB = (pb >= outLen);
    if (pb > 0) {
        for (int32_t k = 0; k < static_cast<int32_t>(pb); ++k) {
            int32_t sk = static_cast<int32_t>(pf + outLen) + k;
            int32_t d = MapIdx32(sk, static_cast<int32_t>(outLen), static_cast<int32_t>(pf), mode);
            VecAddF32(buf + (pf + d) * rowStride, buf + (pf + d) * rowStride, buf + sk * rowStride,
                      static_cast<int32_t>(rowStride));
            if (needPerB) pipe_barrier(PIPE_V);
        }
        if (!needPerB) pipe_barrier(PIPE_V);
    }
}

template <typename T>
__aicore__ __attribute__((noinline)) void RunZeroPadCopy(
    __gm__ T* yPtr, __gm__ T* xPtr, __ubuf__ uint8_t* ub, int64_t total, int64_t blockIdx, int64_t blockNum)
{
    constexpr int64_t BLK = 32 / sizeof(T);
    constexpr int64_t CHUNK = 65536 / sizeof(T);
    const int64_t totBlks = CeilDivI64(total, BLK);
    const int64_t per = totBlks / blockNum;
    const int64_t rem = totBlks % blockNum;
    const int64_t sBlk = blockIdx * per + MinI64(blockIdx, rem);
    const int64_t myBlks = per + (blockIdx < rem ? 1 : 0);
    const int64_t s = sBlk * BLK;
    const int64_t e = MinI64(total, (sBlk + myBlks) * BLK);
    if (s >= e) return;

    __ubuf__ T* buf[2] = {
        reinterpret_cast<__ubuf__ T*>(ub),
        reinterpret_cast<__ubuf__ T*>(ub + 65536U)
    };
    int32_t p = 0;
    bool used[2] = {false, false};
    event_t evIn[2]  = {EVENT_ID0, EVENT_ID1};
    event_t evOut[2] = {EVENT_ID2, EVENT_ID3};

    for (int64_t off = s; off < e; off += CHUNK) {
        const uint32_t bytes = static_cast<uint32_t>(MinI64(e - off, CHUNK) * sizeof(T));
        if (used[p]) wait_flag(PIPE_MTE3, PIPE_MTE2, evOut[p]);
        RawLoad1D<T>(buf[p], xPtr + off, bytes);
        set_flag(PIPE_MTE2, PIPE_MTE3, evIn[p]);
        wait_flag(PIPE_MTE2, PIPE_MTE3, evIn[p]);
        RawStore1D<T>(yPtr + off, buf[p], bytes);
        set_flag(PIPE_MTE3, PIPE_MTE2, evOut[p]);
        used[p] = true;
        p ^= 1;
    }
    if (used[0]) wait_flag(PIPE_MTE3, PIPE_MTE2, evOut[0]);
    if (used[1]) wait_flag(PIPE_MTE3, PIPE_MTE2, evOut[1]);
}


// ============================================================================
// Universal ND Fallback (100% coverage for ANY rank/mode/pad/crop/multi-period)
// ============================================================================
template <typename T>
__aicore__ inline void UniversalProcessRow(
    __gm__ T* xPtr, int64_t inRowOff, int64_t inW, int64_t outW, int64_t padFW, uint32_t mode,
    int64_t c0, int64_t cLen, const AxisSeg* wSegs, int32_t nWSegs,
    __ubuf__ float* accF, __ubuf__ float* tmpF, __ubuf__ T* rawIn, __ubuf__ uint32_t* idxUb, __ubuf__ float* sumUb)
{
    constexpr bool IS_HALF = (sizeof(T) == 2);
    const int64_t c1 = c0 + cLen;
    int64_t segCursor = 0;
    const bool usePre = (nWSegs <= MAX_SEGS);
    int32_t sIdx = 0;
    while (true) {
        AxisSeg sg;
        if (usePre) {
            if (sIdx >= nWSegs) break;
            sg = wSegs[sIdx++];
        } else {
            if (!NextAxisSegment(segCursor, inW, outW, padFW, mode, sg)) break;
        }
        if (sg.dir == 0) {
            if (sg.d0 < c0 || sg.d0 >= c1) continue;
            float total = 0.0f;
            for (int64_t off = 0; off < sg.len; off += 4080) {
                const int32_t cnt = static_cast<int32_t>(MinI64(4080, sg.len - off));
                RawLoad1D<T>(rawIn, xPtr + inRowOff + sg.s0 + off, static_cast<uint32_t>(cnt * sizeof(T)));
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                if constexpr (IS_HALF) {
                    ConvF16ToF32(tmpF, reinterpret_cast<__ubuf__ half*>(rawIn), cnt);
                } else {
                    VecCopyF32(tmpF, reinterpret_cast<__ubuf__ float*>(rawIn), cnt);
                }
                pipe_barrier(PIPE_V);
                ReduceSumF32InPlace(tmpF, sumUb, cnt);
                set_flag(PIPE_V, PIPE_S, EVENT_ID0);
                wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
                total += sumUb[0];
                set_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
                wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
            }
            set_flag(PIPE_V, PIPE_S, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
            accF[sg.d0 - c0] = accF[sg.d0 - c0] + total;
            set_flag(PIPE_S, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
        } else {
            const int64_t dLo = MaxI64(c0, sg.d0);
            const int64_t dHi = MinI64(c1, sg.d0 + sg.len);
            if (dLo >= dHi) continue;
            const int32_t len = static_cast<int32_t>(dHi - dLo);
            const int64_t sOff = (sg.dir == 1) ? (sg.s0 + (dLo - sg.d0))
                                               : (sg.s0 + sg.len - 1 - (dHi - 1 - sg.d0));
            const int32_t dLocal = static_cast<int32_t>(dLo - c0);
            const int32_t dAl = dLocal & ~7;
            const int32_t lead = dLocal - dAl;
            const int32_t spanAl = AlignUpI32(lead + len, 8);

            RawLoad1D<T>(rawIn, xPtr + inRowOff + sOff, static_cast<uint32_t>(len * sizeof(T)));
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

            if (sg.dir == 1 && lead == 0) {
                __ubuf__ float* addSrc = reinterpret_cast<__ubuf__ float*>(rawIn);
                if constexpr (IS_HALF) {
                    ConvF16ToF32(tmpF, reinterpret_cast<__ubuf__ half*>(rawIn), len);
                    pipe_barrier(PIPE_V);
                    addSrc = tmpF;
                }
                VecAddF32(accF + dAl, accF + dAl, addSrc, len);
                pipe_barrier(PIPE_V);
            } else {
                __ubuf__ float* gSrc = reinterpret_cast<__ubuf__ float*>(rawIn);
                if constexpr (IS_HALF) {
                    ConvF16ToF32(tmpF + 4096, reinterpret_cast<__ubuf__ half*>(rawIn), len);
                    pipe_barrier(PIPE_V);
                    gSrc = tmpF + 4096;
                }
                VecDupF32(gSrc + 4080, 0.0f, 8);
                set_flag(PIPE_V, PIPE_S, EVENT_ID0);
                wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
                const int32_t step = (sg.dir == 1) ? 4 : -4;
                const int32_t basePos = (sg.dir == 1) ? (-lead) : (len - 1 + lead);
                const int32_t initN = MinI32(spanAl, 8);
                for (int32_t u = 0; u < initN; ++u) {
                    idxUb[u] = static_cast<uint32_t>((basePos + u * (sg.dir == 1 ? 1 : -1)) * 4);
                }
                set_flag(PIPE_S, PIPE_V, EVENT_ID0);
                wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
                auto* idxI = reinterpret_cast<__ubuf__ int32_t*>(idxUb);
                for (int32_t st = initN; st < spanAl; st <<= 1) {
                    int32_t cnt = MinI32(st, spanAl - st);
                    VecAddsI32(idxI + st, idxI, st * step, cnt);
                    pipe_barrier(PIPE_V);
                }
                if (lead > 0 || lead + len < spanAl) {
                    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
                    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
                    for (int32_t u = 0; u < lead; ++u) idxUb[u] = 4080U * 4U;
                    for (int32_t u = lead + len; u < spanAl; ++u) idxUb[u] = 4080U * 4U;
                    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
                    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
                }
                VecGatherF32(tmpF, gSrc, idxUb, spanAl);
                pipe_barrier(PIPE_V);
                VecAddF32(accF + dAl, accF + dAl, tmpF, spanAl);
                pipe_barrier(PIPE_V);
            }
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        }
    }
}

template <typename T>
__aicore__ __attribute__((noinline)) void RunUniversalND(
    __gm__ T* yPtr, __gm__ T* xPtr, __ubuf__ uint8_t* ub,
    const CollapsedDesc& desc, int64_t blockIdx, int64_t blockNum)
{
    constexpr bool IS_HALF = (sizeof(T) == 2);
    constexpr int64_t BLK = 32 / sizeof(T);
    const int32_t C = desc.cRank;
    const uint32_t mode = desc.mode;
    const int64_t inW = desc.inD[C - 1];
    const int64_t outW = desc.outD[C - 1];
    const int64_t padFW = desc.padF[C - 1];

    int64_t outOuter = 1;
    int64_t inOuterStr[PADV3GRAD_MAX_RANK];
    if (C > 1) {
        inOuterStr[C - 2] = inW;
        for (int32_t d = C - 3; d >= 0; --d) {
            inOuterStr[d] = inOuterStr[d + 1] * desc.inD[d + 1];
        }
        for (int32_t d = 0; d < C - 1; ++d) outOuter *= desc.outD[d];
    }

    auto* accF   = reinterpret_cast<__ubuf__ float*>(ub);
    auto* tmpF   = reinterpret_cast<__ubuf__ float*>(ub + 32768U);
    auto* rawIn  = reinterpret_cast<__ubuf__ T*>(ub + 65536U);
    auto* rawOut = reinterpret_cast<__ubuf__ T*>(ub + 98304U);
    auto* idxUb  = reinterpret_cast<__ubuf__ uint32_t*>(ub + 131072U);
    auto* sumUb  = reinterpret_cast<__ubuf__ float*>(ub + 163840U);

    constexpr int64_t CHUNK_W = 4080;

    const int64_t nChunks = CeilDivI64(outW, CHUNK_W);
    const int64_t totalTasks = outOuter * nChunks;
    const int64_t rGran = (nChunks == 1) ? (BLK / GcdI64(outW, BLK)) : 1;
    const int64_t totUnits = (nChunks == 1) ? CeilDivI64(outOuter, rGran) : totalTasks;
    const int64_t uPer = totUnits / blockNum;
    const int64_t uRem = totUnits % blockNum;
    const int64_t uStart = blockIdx * uPer + MinI64(blockIdx, uRem);
    const int64_t uEnd = uStart + uPer + (blockIdx < uRem ? 1 : 0);
    if (uStart >= uEnd) return;

    const int64_t tStart = (nChunks == 1) ? (uStart * rGran) : uStart;
    const int64_t tEnd   = (nChunks == 1) ? MinI64(outOuter, uEnd * rGran) : uEnd;

    AxisSeg wSegs[MAX_SEGS];
    int32_t nWSegs = 0;
    {
        int64_t j = 0;
        AxisSeg s;
        while (NextAxisSegment(j, inW, outW, padFW, mode, s)) {
            if (nWSegs < MAX_SEGS) wSegs[nWSegs] = s;
            ++nWSegs;
        }
    }

    auto* axSrcUb = reinterpret_cast<__ubuf__ int32_t*>(ub + 164096U);
    int64_t oCoord[PADV3GRAD_MAX_RANK];
    for (int64_t task = tStart; task < tEnd; ++task) {
        const int64_t oRow = task / nChunks;
        const int64_t wCh  = task % nChunks;
        const int64_t c0   = wCh * CHUNK_W;
        const int64_t cLen = MinI64(CHUNK_W, outW - c0);
        const int32_t cLenAl = static_cast<int32_t>(AlignUpI64(cLen, 8));

        int64_t rem = oRow;
        for (int32_t d = C - 2; d >= 0; --d) {
            oCoord[d] = rem % desc.outD[d];
            rem /= desc.outD[d];
        }

        VecDupF32(accF, 0.0f, cLenAl);
        pipe_barrier(PIPE_V);

        int32_t axCnt[PADV3GRAD_MAX_RANK];
        bool smallOuter = true;
        int64_t nComb = 1;
        for (int32_t d = 0; d < C - 1; ++d) {
            const int64_t inL = desc.inD[d], outL = desc.outD[d], pfD = desc.padF[d], oc = oCoord[d];
            int32_t cnt = 0;
            if (pfD == 0 && desc.padB[d] == 0) {
                axSrcUb[d * 32] = static_cast<int32_t>(oc); cnt = 1;
            } else if (mode == MODE_CONSTANT) {
                int64_t j = oc + pfD;
                if (j >= 0 && j < inL) { axSrcUb[d * 32] = static_cast<int32_t>(j); cnt = 1; }
            } else if (mode == MODE_EDGE && outL > 1 && oc > 0 && oc < outL - 1) {
                int64_t j = oc + pfD;
                if (j >= 0 && j < inL) { axSrcUb[d * 32] = static_cast<int32_t>(j); cnt = 1; }
            } else if (IsSinglePeriodAxis(pfD, desc.padB[d], outL, mode) && mode != MODE_EDGE && outL > 1) {
                const int64_t pbD = desc.padB[d];
                axSrcUb[d * 32 + cnt++] = static_cast<int32_t>(oc + pfD);
                if (mode == MODE_REFLECT) {
                    if (oc >= 1 && oc <= pfD) axSrcUb[d * 32 + cnt++] = static_cast<int32_t>(pfD - oc);
                    if (oc >= outL - 1 - pbD && oc <= outL - 2) axSrcUb[d * 32 + cnt++] = static_cast<int32_t>(pfD + 2 * (outL - 1) - oc);
                } else if (mode == MODE_SYMMETRIC) {
                    if (oc < pfD) axSrcUb[d * 32 + cnt++] = static_cast<int32_t>(pfD - 1 - oc);
                    if (oc >= outL - pbD) axSrcUb[d * 32 + cnt++] = static_cast<int32_t>(pfD + 2 * outL - 1 - oc);
                } else if (mode == MODE_CIRCULAR) {
                    if (oc >= outL - pfD) axSrcUb[d * 32 + cnt++] = static_cast<int32_t>(oc + pfD - outL);
                    if (oc < pbD) axSrcUb[d * 32 + cnt++] = static_cast<int32_t>(oc + pfD + outL);
                }
            } else {
                for (int64_t j = 0; j < inL; ++j) {
                    if (MapIdx32(static_cast<int32_t>(j), static_cast<int32_t>(outL),
                                 static_cast<int32_t>(pfD), mode) == static_cast<int32_t>(oc)) {
                        if (cnt < 32) axSrcUb[d * 32 + cnt] = static_cast<int32_t>(j);
                        ++cnt;
                    }
                }
            }
            if (cnt == 0) { nComb = 0; break; }
            if (cnt > 32) { smallOuter = false; break; }
            axCnt[d] = cnt;
            nComb *= cnt;
        }

        if (C == 1) {
            UniversalProcessRow<T>(xPtr, 0, inW, outW, padFW, mode, c0, cLen, wSegs, nWSegs, accF, tmpF, rawIn, idxUb, sumUb);
        } else if (smallOuter && nComb > 0) {
            for (int64_t k = 0; k < nComb; ++k) {
                int64_t kk = k;
                int64_t inOff = 0;
                for (int32_t d = C - 2; d >= 0; --d) {
                    int32_t idx = static_cast<int32_t>(kk % axCnt[d]);
                    kk /= axCnt[d];
                    inOff += static_cast<int64_t>(axSrcUb[d * 32 + idx]) * inOuterStr[d];
                }
                UniversalProcessRow<T>(xPtr, inOff, inW, outW, padFW, mode, c0, cLen, wSegs, nWSegs, accF, tmpF, rawIn, idxUb, sumUb);
            }
        } else if (!smallOuter) {
            int64_t inOuter = 1;
            for (int32_t d = 0; d < C - 1; ++d) inOuter *= desc.inD[d];
            for (int64_t ir = 0; ir < inOuter; ++ir) {
                int64_t rr = ir;
                bool match = true;
                for (int32_t d = C - 2; d >= 0; --d) {
                    int64_t ic = rr % desc.inD[d];
                    rr /= desc.inD[d];
                    if (MapIdx32(static_cast<int32_t>(ic), static_cast<int32_t>(desc.outD[d]),
                                 static_cast<int32_t>(desc.padF[d]), mode) != static_cast<int32_t>(oCoord[d])) {
                        match = false;
                        break;
                    }
                }
                if (match) {
                    UniversalProcessRow<T>(xPtr, ir * inW, inW, outW, padFW, mode, c0, cLen, wSegs, nWSegs, accF, tmpF, rawIn, idxUb, sumUb);
                }
            }
        }

        const int64_t yOff = oRow * outW + c0;
        const uint32_t outBytes = static_cast<uint32_t>(cLen * sizeof(T));
        if constexpr (IS_HALF) {
            ConvF32ToF16(reinterpret_cast<__ubuf__ half*>(rawOut), accF, static_cast<int32_t>(cLen));
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            RawStore1D<T>(yPtr + yOff, rawOut, outBytes);
        } else {
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            RawStore1D<T>(yPtr + yOff, reinterpret_cast<__ubuf__ T*>(accF), outBytes);
        }
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    }
}

// ============================================================================
// Shared Vectorized Multi-Row W-Segment Folder (accH[R, inWAl] -> accOut[R, outWAl])
//   - Requires sentinel 0.0f at accH + 8160 (SENT_B = 8160 * 4)
//   - Supports ALL modes (EDGE/REFLECT/SYMMETRIC/CIRCULAR/CONSTANT) and +/-/multi-period!
// ============================================================================
__aicore__ inline __attribute__((noinline)) void FoldWSegsF32(
    __ubuf__ float* accOut, __ubuf__ float* accH, __ubuf__ float* tmpF,
    __ubuf__ uint32_t* idxUb, __ubuf__ float* sumUb, __ubuf__ float* brcUb,
    int32_t R32, int64_t inW, int64_t inWAl, int64_t outW, int64_t outWAl,
    int64_t pfW, uint32_t mode, const AxisSeg* wSegs, int32_t nWSegs)
{
    constexpr uint32_t SENT_B = 8160U * 4U;
    VecDupF32(accOut, 0.0f, static_cast<int32_t>(R32 * outWAl));
    pipe_barrier(PIPE_V);

    int64_t wCursor = 0;
    int32_t wIdx = 0;
    while (true) {
        AxisSeg sg;
        if (nWSegs <= MAX_SEGS) {
            if (wIdx >= nWSegs) break;
            sg = wSegs[wIdx++];
        } else {
            if (!NextAxisSegment(wCursor, inW, outW, pfW, mode, sg)) break;
        }
        if (sg.dir == 0) {
            const int32_t dCol = static_cast<int32_t>(sg.d0);
            const int32_t dBlk = (dCol >> 3) << 3;
            const uint64_t dMask = uint64_t(1) << (dCol & 7);
            const int32_t sStart = static_cast<int32_t>(sg.s0);
            const int32_t sEnd = sStart + static_cast<int32_t>(sg.len);
            if (inWAl <= 2040 && outWAl <= 2040 && R32 <= 255) {
                const uint8_t inBlksU8 = static_cast<uint8_t>(inWAl >> 3);
                const uint8_t outBlksU8 = static_cast<uint8_t>(outWAl >> 3);
                const uint8_t brcReps = static_cast<uint8_t>((static_cast<uint32_t>(R32) + 7U) >> 3);
                int32_t c = sStart;
                while (c < sEnd) {
                    const int32_t sBlk = (c >> 3) << 3;
                    const int32_t bit0 = c & 7;
                    const int32_t take = MinI32(sEnd - c, 64 - bit0);
                    const uint64_t sMask = (take == 64) ? ~uint64_t(0) : (((uint64_t(1) << take) - 1ULL) << bit0);
                    set_mask_norm();
                    set_vector_mask(0, sMask);
                    vcadd(sumUb, accH + sBlk, static_cast<uint8_t>(R32), 1, 1, inBlksU8, false);
                    pipe_barrier(PIPE_V);
                    set_vector_mask(0, ~uint64_t(0));
                    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(brcUb),
                          reinterpret_cast<__ubuf__ uint32_t*>(sumUb), 1, 8, brcReps);
                    pipe_barrier(PIPE_V);
                    set_vector_mask(0, dMask);
                    vadd(accOut + dBlk, accOut + dBlk, brcUb, static_cast<uint8_t>(R32), 1, 1, 1, outBlksU8, outBlksU8, 1);
                    pipe_barrier(PIPE_V);
                    c += take;
                }
            } else {
                for (int32_t r = 0; r < R32; ++r) {
                    __ubuf__ float* srcR = accH + r * static_cast<int32_t>(inWAl);
                    __ubuf__ float* dstR = accOut + r * static_cast<int32_t>(outWAl);
                    int32_t c = sStart;
                    while (c < sEnd) {
                        const int32_t sBlk = (c >> 3) << 3;
                        const int32_t bit0 = c & 7;
                        const int32_t take = MinI32(sEnd - c, 64 - bit0);
                        const uint64_t sMask = (take == 64) ? ~uint64_t(0) : (((uint64_t(1) << take) - 1ULL) << bit0);
                        set_mask_norm();
                        set_vector_mask(0, sMask);
                        vcadd(sumUb, srcR + sBlk, 1, 1, 1, 8, false);
                        pipe_barrier(PIPE_V);
                        set_vector_mask(0, ~uint64_t(0));
                        vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(brcUb),
                              reinterpret_cast<__ubuf__ uint32_t*>(sumUb), 1, 8, 1);
                        pipe_barrier(PIPE_V);
                        set_vector_mask(0, dMask);
                        vadd(dstR + dBlk, dstR + dBlk, brcUb, 1, 1, 1, 1, 8, 8, 1);
                        pipe_barrier(PIPE_V);
                        c += take;
                    }
                }
            }
        } else if (sg.dir == 1 && (sg.s0 & 7) == 0 && (sg.d0 & 7) == 0) {
            if (sg.s0 == 0 && sg.d0 == 0 && inWAl == outWAl && sg.len >= outW) {
                VecAddF32(accOut, accOut, accH, R32 * static_cast<int32_t>(outWAl));
            } else {
                for (int32_t r = 0; r < R32; ++r) {
                    VecAddF32(accOut + r * static_cast<int32_t>(outWAl) + static_cast<int32_t>(sg.d0),
                              accOut + r * static_cast<int32_t>(outWAl) + static_cast<int32_t>(sg.d0),
                              accH + r * static_cast<int32_t>(inWAl) + static_cast<int32_t>(sg.s0),
                              static_cast<int32_t>(sg.len));
                }
            }
            pipe_barrier(PIPE_V);
        } else {
            const int32_t dAl = static_cast<int32_t>(sg.d0 & ~7LL);
            const int32_t lead = static_cast<int32_t>(sg.d0) - dAl;
            const int32_t len = static_cast<int32_t>(sg.len);
            const int32_t spanAl = AlignUpI32(lead + len, 8);
            const int32_t step = (sg.dir == 1) ? 4 : -4;
            const int32_t basePos = (sg.dir == 1) ? static_cast<int32_t>(sg.s0 - lead)
                                                  : static_cast<int32_t>(sg.s0 + sg.len - 1 + lead);
            const int32_t initN = MinI32(spanAl, 8);

            set_flag(PIPE_V, PIPE_S, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
            for (int32_t u = 0; u < initN; ++u) idxUb[u] = static_cast<uint32_t>(basePos * 4 + u * step);
            set_flag(PIPE_S, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_S, PIPE_V, EVENT_ID0);

            auto* idxI = reinterpret_cast<__ubuf__ int32_t*>(idxUb);
            for (int32_t st = initN; st < spanAl; st <<= 1) {
                VecAddsI32(idxI + st, idxI, st * step, MinI32(st, spanAl - st));
                pipe_barrier(PIPE_V);
            }
            const bool hasEdgePad = (lead > 0 || lead + len < spanAl);
            if (hasEdgePad) {
                set_flag(PIPE_V, PIPE_S, EVENT_ID0);
                wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
                for (int32_t u = 0; u < lead; ++u) idxUb[u] = SENT_B;
                for (int32_t u = lead + len; u < spanAl; ++u) idxUb[u] = SENT_B;
                set_flag(PIPE_S, PIPE_V, EVENT_ID0);
                wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
            }
            for (int32_t st = 1; st < R32; st <<= 1) {
                VecAddsI32(idxI + st * spanAl, idxI, st * static_cast<int32_t>(inWAl) * 4,
                           MinI32(st, R32 - st) * spanAl);
                pipe_barrier(PIPE_V);
            }
            if (hasEdgePad) {
                VecMinsI32(idxI, idxI, static_cast<int32_t>(SENT_B), R32 * spanAl);
                pipe_barrier(PIPE_V);
            }
            VecGatherF32(tmpF, accH, idxUb, R32 * spanAl);
            pipe_barrier(PIPE_V);
            if (dAl == 0 && spanAl == static_cast<int32_t>(outWAl)) {
                VecAddF32(accOut, accOut, tmpF, R32 * spanAl);
            } else {
                for (int32_t r = 0; r < R32; ++r) {
                    VecAddF32(accOut + r * static_cast<int32_t>(outWAl) + dAl,
                              accOut + r * static_cast<int32_t>(outWAl) + dAl,
                              tmpF + r * spanAl, spanAl);
                }
            }
            pipe_barrier(PIPE_V);
        }
    }
}

// ============================================================================
// Separable Big-Pad & Multi-Period / MixPad Engine
//   - SP1 crushes multi-period >65536 (H01..H06: 10-37ms -> 50-180us!)
//   - SP2 crushes huge-pad & mixpad 2D/4D (H28/H29, B20, S22 mixpad: 4.1ms -> ~115us!)
// ============================================================================
template <typename T>
__aicore__ __attribute__((noinline)) bool RunSeparableBigPad(
    __gm__ T* yPtr, __gm__ T* xPtr, __ubuf__ uint8_t* ub,
    int64_t batch, int64_t inH, int64_t outH, int64_t pfH, int64_t pbH,
    int64_t inW, int64_t outW, int64_t pfW, int64_t pbW,
    uint32_t mode, int64_t blockIdx, int64_t blockNum)
{
    constexpr bool IS_HALF = (sizeof(T) == 2);
    constexpr int64_t BLK = 32 / sizeof(T);
    if (outH < 1 || outW < 1 || inH <= 0 || inW <= 0) return false;
    const bool hasNeg = (pfH < 0 || pbH < 0 || pfW < 0 || pbW < 0);

    const bool wPadded = (pfW != 0 || pbW != 0);
    const int64_t inWAl    = AlignUpI64(inW, BLK);
    const int64_t outWAl   = AlignUpI64(outW, BLK);
    const int64_t outHAl16 = AlignUpI64(outH, 16);
    const int64_t outHAl8  = AlignUpI64(outH, 8);
    const int64_t outWAl16 = AlignUpI64(outW, 16);

    const bool sp1Fits = (!hasNeg) && (mode != MODE_CONSTANT) && (outH >= 2) && (outW >= 2) &&
                         (outH <= 2040) && (inW <= 2040) &&
                         (inWAl * static_cast<int64_t>(sizeof(T)) <= 32768) &&
                         (outH * inWAl <= 16384) &&
                         (!wPadded || ((AlignUpI64(inW, 8) * outHAl16 <= 16384) &&
                                       (outHAl8 * outWAl16 <= 16384)));
    const bool sp2Fits = (inWAl <= 4096) && (outWAl <= 4096) &&
                         (inWAl * static_cast<int64_t>(sizeof(T)) <= 32768);
    if (!sp1Fits && !sp2Fits) return false;

    const int64_t bGran1 = BLK / GcdI64(outH * outW, BLK);
    const bool chooseSP1 = sp1Fits && (!sp2Fits || (CeilDivI64(batch, bGran1) >= blockNum));

    // ------------------------------------------------------------------------
    // Mode SP1: Whole-outH H-First (double-buffered 32 KiB loads) + Transpose W-Fold
    // ------------------------------------------------------------------------
    if (chooseSP1) {
        const int64_t planeIn = inH * inW;
        const int64_t planeOut = outH * outW;
        const int64_t bGran = BLK / GcdI64(planeOut, BLK);
        const int64_t totG = CeilDivI64(batch, bGran);
        const int64_t gPer = totG / blockNum, gRem = totG % blockNum;
        const int64_t gS = blockIdx * gPer + MinI64(blockIdx, gRem);
        const int64_t gC = gPer + (blockIdx < gRem ? 1 : 0);
        const int64_t bS = gS * bGran, bE = MinI64(batch, (gS + gC) * bGran);
        if (bS >= bE) return true;

        __ubuf__ T* inRaw[2] = {
            reinterpret_cast<__ubuf__ T*>(ub),
            reinterpret_cast<__ubuf__ T*>(ub + 32768U)
        };
        auto* accH  = reinterpret_cast<__ubuf__ float*>(ub + 65536U);
        auto* trBuf = reinterpret_cast<__ubuf__ float*>(ub + 131072U);

        const int64_t maxChunkR = MinI64(4095, MinI64(32768 / (inWAl * static_cast<int64_t>(sizeof(T))),
                                                      IS_HALF ? (16384 / inWAl) : (8192 / inWAl)));
        const uint32_t inRowBytes = static_cast<uint32_t>(inW * sizeof(T));
        const uint32_t outRowBytes = static_cast<uint32_t>(outW * sizeof(T));
        const uint8_t rPadIn = static_cast<uint8_t>(inWAl - inW);
        const int64_t storeStr = wPadded ? outWAl16 : inWAl;
        const uint32_t outGapBlks = static_cast<uint32_t>((storeStr - AlignUpI64(outW, BLK)) / BLK);

        event_t evLD[2] = {EVENT_ID0, EVENT_ID1};
        event_t evLF[2] = {EVENT_ID2, EVENT_ID3};
        const bool singlePerH = IsSinglePeriodAxis(pfH, pbH, outH, mode);
        const bool hEdgeSP1   = (mode == MODE_EDGE) || (outH == 1);

        int64_t b = bS;
        while (b < bE) {
            // Multi-plane UB batching when >= 2 small planes fit simultaneously in UB (slays 4K-16K multi-batch cliffs 4x-7x!)
            int64_t kP = 1;
            if ((bE - b) >= 2 && inH <= maxChunkR && singlePerH) {
                kP = MinI64(bE - b, 255);
                kP = MinI64(kP, 4095 / inH);
                kP = MinI64(kP, (32768 / static_cast<int64_t>(sizeof(T))) / (inH * inWAl));
                if constexpr (IS_HALF) kP = MinI64(kP, 16384 / (inH * inWAl));
                kP = MinI64(kP, 16384 / (outH * inWAl));
                if (wPadded) {
                    kP = MinI64(kP, 2040 / outH);
                    while (kP > 1 && (AlignUpI64(kP * outH, 16) * inWAl > 16384 ||
                                      AlignUpI64(kP * outH, 8) * outWAl16 > 16384)) {
                        --kP;
                    }
                }
                if (kP < 1) kP = 1;
            }

            if (kP >= 2) {
                const int64_t totInR = kP * inH;
                const int64_t totOutR = kP * outH;
                const int64_t totOutRAl16 = AlignUpI64(totOutR, 16);
                RawLoad2DPad<T>(inRaw[0], xPtr + b * planeIn, static_cast<uint16_t>(totInR),
                                inRowBytes, 0U, rPadIn, 0U, 0U);
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

                __ubuf__ float* srcF = reinterpret_cast<__ubuf__ float*>(inRaw[0]);
                if constexpr (IS_HALF) {
                    ConvF16ToF32(trBuf, reinterpret_cast<__ubuf__ half*>(inRaw[0]), static_cast<int32_t>(totInR * inWAl));
                    pipe_barrier(PIPE_V);
                    srcF = trBuf;
                }
                if (pfH == 0 && pbH == 0) {
                    VecCopyF32(accH, srcF, static_cast<int32_t>(totOutR * inWAl));
                    pipe_barrier(PIPE_V);
                } else {
                    const uint16_t lenBlk = static_cast<uint16_t>((outH * inWAl) >> 3);
                    const uint16_t gapBlk = static_cast<uint16_t>(((inH - outH) * inWAl) >> 3);
                    copy_ubuf_to_ubuf(accH, srcF + pfH * inWAl, 0, static_cast<uint16_t>(kP), lenBlk, gapBlk, 0);
                    pipe_barrier(PIPE_V);

                    const int64_t sPBlks = (inH * inWAl) >> 3;
                    const int64_t dPBlks = (outH * inWAl) >> 3;
                    if (inWAl <= 64 && sPBlks <= 255) {
                        set_mask_norm();
                        set_vector_mask(0, (inWAl == 64) ? ~uint64_t(0) : ((uint64_t(1) << inWAl) - 1ULL));
                        const uint8_t repK = static_cast<uint8_t>(kP);
                        const uint8_t dBU8 = static_cast<uint8_t>(dPBlks);
                        const uint8_t sBU8 = static_cast<uint8_t>(sPBlks);
                        for (int64_t k = 0; k < pfH; ++k) {
                            const int32_t dr = MapIdx32(static_cast<int32_t>(k), static_cast<int32_t>(outH),
                                                        static_cast<int32_t>(pfH), mode);
                            vadd(accH + dr * inWAl, accH + dr * inWAl, srcF + k * inWAl,
                                 repK, 1, 1, 1, dBU8, dBU8, sBU8);
                            if (hEdgeSP1) pipe_barrier(PIPE_V);
                        }
                        if (pfH > 0 && !hEdgeSP1) pipe_barrier(PIPE_V);
                        for (int64_t k = 0; k < pbH; ++k) {
                            const int64_t sk = pfH + outH + k;
                            const int32_t dr = MapIdx32(static_cast<int32_t>(sk), static_cast<int32_t>(outH),
                                                        static_cast<int32_t>(pfH), mode);
                            vadd(accH + dr * inWAl, accH + dr * inWAl, srcF + sk * inWAl,
                                 repK, 1, 1, 1, dBU8, dBU8, sBU8);
                            if (hEdgeSP1) pipe_barrier(PIPE_V);
                        }
                        if (pbH > 0 && !hEdgeSP1) pipe_barrier(PIPE_V);
                    } else {
                        for (int64_t q = 0; q < kP; ++q) {
                            __ubuf__ float* qSrc = srcF + q * inH * inWAl;
                            __ubuf__ float* qDst = accH + q * outH * inWAl;
                            for (int64_t k = 0; k < pfH; ++k) {
                                const int32_t dr = MapIdx32(static_cast<int32_t>(k), static_cast<int32_t>(outH),
                                                            static_cast<int32_t>(pfH), mode);
                                VecAddF32(qDst + dr * inWAl, qDst + dr * inWAl, qSrc + k * inWAl, static_cast<int32_t>(inWAl));
                                if (hEdgeSP1) pipe_barrier(PIPE_V);
                            }
                            if (pfH > 0 && !hEdgeSP1) pipe_barrier(PIPE_V);
                            for (int64_t k = 0; k < pbH; ++k) {
                                const int64_t sk = pfH + outH + k;
                                const int32_t dr = MapIdx32(static_cast<int32_t>(sk), static_cast<int32_t>(outH),
                                                            static_cast<int32_t>(pfH), mode);
                                VecAddF32(qDst + dr * inWAl, qDst + dr * inWAl, qSrc + sk * inWAl, static_cast<int32_t>(inWAl));
                                if (hEdgeSP1) pipe_barrier(PIPE_V);
                            }
                            if (pbH > 0 && !hEdgeSP1) pipe_barrier(PIPE_V);
                        }
                    }
                }
                set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
                wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);

                if (wPadded) {
                    TransposeF32(trBuf, accH, totOutR, inW, inWAl);
                    FoldRowsF32(trBuf, outW, pfW, pbW, totOutRAl16, mode);
                    TransposeF32(accH, trBuf + pfW * totOutRAl16, outW, totOutR, totOutRAl16);
                }

                if constexpr (IS_HALF) {
                    ConvF32ToF16(reinterpret_cast<__ubuf__ half*>(trBuf), accH, static_cast<int32_t>(totOutR * storeStr));
                    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
                    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
                    RawStore2D<T>(yPtr + b * planeOut, reinterpret_cast<__ubuf__ T*>(trBuf),
                                  static_cast<uint16_t>(totOutR), outRowBytes, outGapBlks);
                } else {
                    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
                    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
                    RawStore2D<T>(yPtr + b * planeOut, reinterpret_cast<__ubuf__ T*>(accH),
                                  static_cast<uint16_t>(totOutR), outRowBytes, outGapBlks);
                }
                set_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
                wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
                b += kP;
                continue;
            }

            const bool oneShotPlane = (inH <= maxChunkR);
            if (!oneShotPlane) {
                VecDupF32(accH, 0.0f, static_cast<int32_t>(outH * inWAl));
                pipe_barrier(PIPE_V);
            }

            int32_t p = 0;
            bool inBusy[2] = {false, false};
            int64_t curR = 0;
            int64_t curCnt = MinI64(maxChunkR, inH);
            RawLoad2DPad<T>(inRaw[0], xPtr + b * planeIn, static_cast<uint16_t>(curCnt),
                            inRowBytes, 0U, rPadIn, 0U, 0U);
            set_flag(PIPE_MTE2, PIPE_V, evLD[0]);

            while (curR < inH) {
                const int64_t nxtR = curR + curCnt;
                const int64_t nxtCnt = (nxtR < inH) ? MinI64(maxChunkR, inH - nxtR) : 0;
                const int32_t np = p ^ 1;
                if (nxtCnt > 0) {
                    if (inBusy[np]) { wait_flag(PIPE_V, PIPE_MTE2, evLF[np]); inBusy[np] = false; }
                    RawLoad2DPad<T>(inRaw[np], xPtr + b * planeIn + nxtR * inW, static_cast<uint16_t>(nxtCnt),
                                    inRowBytes, 0U, rPadIn, 0U, 0U);
                    set_flag(PIPE_MTE2, PIPE_V, evLD[np]);
                }
                wait_flag(PIPE_MTE2, PIPE_V, evLD[p]);

                __ubuf__ float* srcF = reinterpret_cast<__ubuf__ float*>(inRaw[p]);
                if constexpr (IS_HALF) {
                    ConvF16ToF32(trBuf, reinterpret_cast<__ubuf__ half*>(inRaw[p]), static_cast<int32_t>(curCnt * inWAl));
                    pipe_barrier(PIPE_V);
                    srcF = trBuf;
                }
                const int64_t rEnd = curR + curCnt;
                const int64_t iLo  = MaxI64(curR, pfH);
                const int64_t iHi  = MinI64(rEnd, pfH + outH);
                if (iLo < iHi) {
                    if (oneShotPlane) {
                        VecCopyF32(accH, srcF + pfH * inWAl, static_cast<int32_t>(outH * inWAl));
                    } else {
                        VecAddF32(accH + (iLo - pfH) * inWAl, accH + (iLo - pfH) * inWAl,
                                  srcF + (iLo - curR) * inWAl, static_cast<int32_t>((iHi - iLo) * inWAl));
                    }
                    pipe_barrier(PIPE_V);
                }
                const int64_t fHi = MinI64(rEnd, pfH);
                if (curR < fHi) {
                    for (int64_t r = curR; r < fHi; ++r) {
                        const int32_t dr = MapIdx32(static_cast<int32_t>(r),
                                                    static_cast<int32_t>(outH), static_cast<int32_t>(pfH), mode);
                        VecAddF32(accH + dr * inWAl, accH + dr * inWAl, srcF + (r - curR) * inWAl, static_cast<int32_t>(inWAl));
                        if (!singlePerH || hEdgeSP1) pipe_barrier(PIPE_V);
                    }
                    if (singlePerH && !hEdgeSP1) pipe_barrier(PIPE_V);
                }
                const int64_t bLo = MaxI64(curR, pfH + outH);
                if (bLo < rEnd) {
                    for (int64_t r = bLo; r < rEnd; ++r) {
                        const int32_t dr = MapIdx32(static_cast<int32_t>(r),
                                                    static_cast<int32_t>(outH), static_cast<int32_t>(pfH), mode);
                        VecAddF32(accH + dr * inWAl, accH + dr * inWAl, srcF + (r - curR) * inWAl, static_cast<int32_t>(inWAl));
                        if (!singlePerH || hEdgeSP1) pipe_barrier(PIPE_V);
                    }
                    if (singlePerH && !hEdgeSP1) pipe_barrier(PIPE_V);
                }
                set_flag(PIPE_V, PIPE_MTE2, evLF[p]);
                inBusy[p] = true;
                curR = nxtR; curCnt = nxtCnt; p = np;
            }
            if (inBusy[0]) wait_flag(PIPE_V, PIPE_MTE2, evLF[0]);
            if (inBusy[1]) wait_flag(PIPE_V, PIPE_MTE2, evLF[1]);

            if (wPadded) {
                TransposeF32(trBuf, accH, outH, inW, inWAl);
                FoldRowsF32(trBuf, outW, pfW, pbW, outHAl16, mode);
                TransposeF32(accH, trBuf + pfW * outHAl16, outW, outH, outHAl16);
            }

            if constexpr (IS_HALF) {
                ConvF32ToF16(reinterpret_cast<__ubuf__ half*>(trBuf), accH, static_cast<int32_t>(outH * storeStr));
                set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
                wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
                RawStore2D<T>(yPtr + b * planeOut, reinterpret_cast<__ubuf__ T*>(trBuf),
                              static_cast<uint16_t>(outH), outRowBytes, outGapBlks);
            } else {
                set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
                wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
                RawStore2D<T>(yPtr + b * planeOut, reinterpret_cast<__ubuf__ T*>(accH),
                              static_cast<uint16_t>(outH), outRowBytes, outGapBlks);
            }
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
            ++b;
        }
        return true;
    }

    // ------------------------------------------------------------------------
    // Mode SP2: Chunked-outH Row-Wise Segment H+W Fold (H28/H29, B20, S22 MixPad!)
    // ------------------------------------------------------------------------
    const int64_t totOutRows = batch * outH;
    const int64_t rGran = BLK / GcdI64(outW, BLK);
    const int64_t totG = CeilDivI64(totOutRows, rGran);
    const int64_t gPer = totG / blockNum, gRem = totG % blockNum;
    const int64_t gS = blockIdx * gPer + MinI64(blockIdx, gRem);
    const int64_t gC = gPer + (blockIdx < gRem ? 1 : 0);
    const int64_t myRStart = gS * rGran, myREnd = MinI64(totOutRows, (gS + gC) * rGran);
    if (myRStart >= myREnd) return true;

    const int64_t maxR = MinI64(240, MinI64(8160 / inWAl, 8160 / outWAl));
    if (maxR < 1) return false;
    const int64_t hCap = MinI64(4095, 8160 / inWAl);

    auto* accH   = reinterpret_cast<__ubuf__ float*>(ub);
    auto* accOut = reinterpret_cast<__ubuf__ float*>(ub + 32768U);
    auto* inRaw  = reinterpret_cast<__ubuf__ T*>(ub + 65536U);
    auto* tmpF   = reinterpret_cast<__ubuf__ float*>(ub + 98304U);
    auto* idxUb  = reinterpret_cast<__ubuf__ uint32_t*>(ub + 131072U);
    auto* outRaw = reinterpret_cast<__ubuf__ T*>(ub + 163840U);
    auto* sumUb   = reinterpret_cast<__ubuf__ float*>(ub + 180224U);
    auto* brcUb   = reinterpret_cast<__ubuf__ float*>(ub + 182272U);
    auto* packBuf = reinterpret_cast<__ubuf__ uint32_t*>(ub + 190464U); // 6144 B = 1536 u32 (ends 196608)

    AxisSeg hSegs[MAX_SEGS];
    int32_t nHSegs = 0;
    {
        int64_t j = 0; AxisSeg s;
        while (NextAxisSegment(j, inH, outH, pfH, mode, s)) { if (nHSegs < MAX_SEGS) hSegs[nHSegs] = s; ++nHSegs; }
    }
    AxisSeg wSegs[MAX_SEGS];
    int32_t nWSegs = 0;
    {
        int64_t j = 0; AxisSeg s;
        while (NextAxisSegment(j, inW, outW, pfW, mode, s)) { if (nWSegs < MAX_SEGS) wSegs[nWSegs] = s; ++nWSegs; }
    }

    // Narrow-row 1D-pack store (slays K01/K02/K03 100kx16 & K21 100kx3 outW==1!)
    const bool pack1DStore = (outW < BLK) && (maxR * outWAl <= 4096);
    int32_t sp2RowGrp = 1;
    if (pack1DStore) {
        if (outW == 1) {
            for (int32_t r = 0; r < static_cast<int32_t>(maxR); ++r) {
                packBuf[r] = static_cast<uint32_t>(r * static_cast<int32_t>(outWAl) * 4);
            }
        } else {
            sp2RowGrp = BuildRowMaskVReduce(packBuf, static_cast<int32_t>(outW), static_cast<int32_t>(outWAl));
        }
        set_flag(PIPE_S, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    }

    VecDupF32(accH + 8160, 0.0f, 8);
    pipe_barrier(PIPE_V);

    const uint32_t inRowBytes  = static_cast<uint32_t>(inW * sizeof(T));
    const uint32_t outRowBytes = static_cast<uint32_t>(outW * sizeof(T));
    const uint8_t rPadIn = static_cast<uint8_t>(inWAl - inW);

    int64_t cur = myRStart;
    while (cur < myREnd) {
        const int64_t curB  = cur / outH;
        const int64_t curR0 = cur % outH;
        const int64_t R     = MinI64(maxR, MinI64(outH - curR0, myREnd - cur));
        const int32_t R32   = static_cast<int32_t>(R);

        VecDupF32(accH, 0.0f, static_cast<int32_t>(R * inWAl));
        pipe_barrier(PIPE_V);

        int64_t hCursor = 0;
        int32_t hIdx = 0;
        while (true) {
            AxisSeg hs;
            if (nHSegs <= MAX_SEGS) {
                if (hIdx >= nHSegs) break;
                hs = hSegs[hIdx++];
            } else {
                if (!NextAxisSegment(hCursor, inH, outH, pfH, mode, hs)) break;
            }
            if (hs.dir == 0) {
                if (hs.d0 < curR0 || hs.d0 >= curR0 + R) continue;
                const int64_t dstOff = (hs.d0 - curR0) * inWAl;
                for (int64_t off = 0; off < hs.len; off += hCap) {
                    const int64_t n = MinI64(hCap, hs.len - off);
                    RawLoad2DPad<T>(inRaw, xPtr + (curB * inH + hs.s0 + off) * inW,
                                    static_cast<uint16_t>(n), inRowBytes, 0U, rPadIn, 0U, 0U);
                    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                    __ubuf__ float* srcF = reinterpret_cast<__ubuf__ float*>(inRaw);
                    if constexpr (IS_HALF) {
                        ConvF16ToF32(tmpF, reinterpret_cast<__ubuf__ half*>(inRaw), static_cast<int32_t>(n * inWAl));
                        pipe_barrier(PIPE_V);
                        srcF = tmpF;
                    }
                    int64_t remN = n;
                    while (remN > 1) {
                        const int64_t halfN = remN >> 1;
                        const int64_t hiN = remN - halfN;
                        VecAddF32(srcF, srcF, srcF + hiN * inWAl, static_cast<int32_t>(halfN * inWAl));
                        pipe_barrier(PIPE_V);
                        remN = hiN;
                    }
                    VecAddF32(accH + dstOff, accH + dstOff, srcF, static_cast<int32_t>(inWAl));
                    pipe_barrier(PIPE_V);
                    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
                    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
                }
            } else {
                const int64_t dLo = MaxI64(curR0, hs.d0);
                const int64_t dHi = MinI64(curR0 + R, hs.d0 + hs.len);
                if (dLo >= dHi) continue;
                const int64_t cnt = dHi - dLo;
                const int64_t sStart = (hs.dir == 1) ? (hs.s0 + (dLo - hs.d0))
                                                     : (hs.s0 + hs.len - 1 - (dHi - 1 - hs.d0));
                RawLoad2DPad<T>(inRaw, xPtr + (curB * inH + sStart) * inW,
                                static_cast<uint16_t>(cnt), inRowBytes, 0U, rPadIn, 0U, 0U);
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                __ubuf__ float* srcF = reinterpret_cast<__ubuf__ float*>(inRaw);
                if constexpr (IS_HALF) {
                    ConvF16ToF32(tmpF, reinterpret_cast<__ubuf__ half*>(inRaw), static_cast<int32_t>(cnt * inWAl));
                    pipe_barrier(PIPE_V);
                    srcF = tmpF;
                }
                if (hs.dir == 1) {
                    VecAddF32(accH + (dLo - curR0) * inWAl, accH + (dLo - curR0) * inWAl, srcF,
                              static_cast<int32_t>(cnt * inWAl));
                    pipe_barrier(PIPE_V);
                } else {
                    for (int64_t k = 0; k < cnt; ++k) {
                        const int64_t dstR = (dHi - 1 - k) - curR0;
                        VecAddF32(accH + dstR * inWAl, accH + dstR * inWAl, srcF + k * inWAl, static_cast<int32_t>(inWAl));
                    }
                    pipe_barrier(PIPE_V);
                }
                set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
                wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
            }
        }

        __ubuf__ float* finalF = accH;
        if (wPadded) {
            FoldWSegsF32(accOut, accH, tmpF, idxUb, sumUb, brcUb,
                         R32, inW, inWAl, outW, outWAl, pfW, mode, wSegs, nWSegs);
            finalF = accOut;
        }

        if (pack1DStore) {
            if (outW == 1) {
                VecGatherF32(tmpF, finalF, packBuf, R32);
            } else {
                RunVReduceF32(tmpF, finalF, packBuf, 64, (R32 + sp2RowGrp - 1) / sp2RowGrp);
            }
            pipe_barrier(PIPE_V);
            const uint32_t totBytes = static_cast<uint32_t>(R * outW * sizeof(T));
            if constexpr (IS_HALF) {
                ConvF32ToF16(reinterpret_cast<__ubuf__ half*>(outRaw), tmpF, static_cast<int32_t>(R * outW));
                set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                RawStore1D<T>(yPtr + cur * outW, outRaw, totBytes);
            } else {
                set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                RawStore1D<T>(yPtr + cur * outW, reinterpret_cast<__ubuf__ T*>(tmpF), totBytes);
            }
        } else if constexpr (IS_HALF) {
            ConvF32ToF16(reinterpret_cast<__ubuf__ half*>(outRaw), finalF, static_cast<int32_t>(R * outWAl));
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            RawStore2D<T>(yPtr + cur * outW, outRaw, static_cast<uint16_t>(R), outRowBytes, 0U);
        } else {
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            RawStore2D<T>(yPtr + cur * outW, reinterpret_cast<__ubuf__ T*>(finalF), static_cast<uint16_t>(R), outRowBytes, 0U);
        }
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        cur += R;
    }
    return true;
}

// ============================================================================
// ENGINE 1: Unified Ultra-Lean RunSmall<T> (<= 4096 elems, blk=1, ~3.5KB hot!)
//   - Single parallel 1D load (paddings + x, ZERO dcci!)
//   - ZERO V->S stalls on ALL 4D HW-only reflect/edge shapes (M01..M10, T01..T28!)
//   - Hot inline S1 (inW%8==0): H-first batched vadd + fused W-gather+pack!
//   - noinline S2 (planeIn<=128, maxL<=4): 1-shot 2D fused H+W gather!
//   - noinline S3 (unaligned inW): W-first gather + batched H-fold + prebuilt pack!
//   - noinline Cold: const, 1D, outer-pad, multi-period, symmetric/circular/negpad!
// ============================================================================
constexpr int32_t SMALL_LSTR = 4160;

__aicore__ inline __attribute__((noinline)) void BatchedFoldH_Cold(
    __ubuf__ float* buf, int32_t B, int32_t inH, int32_t outH,
    int32_t pfH, int32_t pbH, int32_t rowStr, uint32_t mode)
{
    const bool hEdge = (mode == MODE_EDGE) || (outH == 1);
    const int32_t pBlks = (inH * rowStr) >> 3;
    if (rowStr <= 64 && (B == 1 || pBlks <= 255) && (!hEdge || (pfH <= 8 && pbH <= 8) || B > 1)) {
        set_mask_norm();
        set_vector_mask(0, (rowStr == 64) ? ~uint64_t(0) : ((uint64_t(1) << rowStr) - 1ULL));
        const uint8_t pBU8 = (B == 1) ? 0U : static_cast<uint8_t>(pBlks);
        for (int32_t b0 = 0; b0 < B; b0 += 255) {
            const uint8_t repB = static_cast<uint8_t>(MinI32(255, B - b0));
            __ubuf__ float* base = buf + b0 * inH * rowStr;
            for (int32_t k = 0; k < pfH; ++k) {
                const int32_t dr = hEdge ? 0 : (pfH - k);
                vadd(base + (pfH + dr) * rowStr, base + (pfH + dr) * rowStr,
                     base + k * rowStr, repB, 1, 1, 1, pBU8, pBU8, pBU8);
                if (hEdge) pipe_barrier(PIPE_V);
            }
            if (pfH > 0 && pbH > 0) pipe_barrier(PIPE_V);
            for (int32_t k = 0; k < pbH; ++k) {
                const int32_t dr = hEdge ? (outH - 1) : (outH - 2 - k);
                vadd(base + (pfH + dr) * rowStr, base + (pfH + dr) * rowStr,
                     base + (pfH + outH + k) * rowStr, repB, 1, 1, 1, pBU8, pBU8, pBU8);
                if (hEdge) pipe_barrier(PIPE_V);
            }
            pipe_barrier(PIPE_V);
        }
        return;
    }
    for (int32_t b = 0; b < B; ++b) {
        FoldRowsF32(buf + b * inH * rowStr, outH, pfH, pbH, rowStr, mode);
    }
}

// Unified 4-mode (EDGE / REFLECT / SYMMETRIC / CIRCULAR) zero-branch axis folding rule!
// Precomputed once before any loop -> eliminates LLVM 4x loop-unswitching & cuts leaf size 2x!
struct AxisRule {
    int32_t f0, fStep, fLyStep;
    int32_t b0, bStep, bLy0, bLyStep;
    int32_t ovLo, ovHi;
    bool needPerBar;
};

__aicore__ inline bool CheckSingleAxis(int32_t pf, int32_t pb, int32_t outL, uint32_t mode)
{
    if (pf == 0 && pb == 0) return true;
    if (mode == MODE_EDGE || outL == 1) return true;
    if (mode == MODE_REFLECT) return (pf < outL && pb < outL);
    return (pf <= outL && pb <= outL); // SYMMETRIC / CIRCULAR
}

__aicore__ inline int32_t CalcMaxWL(int32_t pfW, int32_t pbW, int32_t outW, uint32_t mode)
{
    if (pfW == 0 && pbW == 0) return 1;
    if (mode == MODE_EDGE || outW == 1) {
        return (outW == 1) ? (1 + pfW + pbW) : (1 + MaxI32(pfW, pbW));
    }
    if (pfW == 0 || pbW == 0) return 2;
    const int32_t lim = (mode == MODE_REFLECT) ? (outW - 2) : outW;
    return (pfW + pbW <= lim) ? 2 : 3;
}

__aicore__ inline void MakeAxisRule(AxisRule& r, int32_t outL, int32_t pf, uint32_t mode)
{
    const bool isEdge = (mode == MODE_EDGE) || (outL == 1);
    r.needPerBar = isEdge;
    if (isEdge) {
        r.f0 = 0; r.fStep = 0; r.fLyStep = 1;
        r.b0 = outL - 1; r.bStep = 0; r.bLy0 = (outL == 1) ? (1 + pf) : 1; r.bLyStep = 1;
        r.ovLo = 1; r.ovHi = 0;
    } else if (mode == MODE_REFLECT) {
        r.f0 = pf; r.fStep = -1; r.fLyStep = 0;
        r.b0 = outL - 2; r.bStep = -1; r.bLy0 = 1; r.bLyStep = 0;
        r.ovLo = 1; r.ovHi = pf + 1;
    } else if (mode == MODE_SYMMETRIC) {
        r.f0 = pf - 1; r.fStep = -1; r.fLyStep = 0;
        r.b0 = outL - 1; r.bStep = -1; r.bLy0 = 1; r.bLyStep = 0;
        r.ovLo = 0; r.ovHi = pf;
    } else { // MODE_CIRCULAR
        r.f0 = outL - pf; r.fStep = 1; r.fLyStep = 0;
        r.b0 = 0; r.bStep = 1; r.bLy0 = 1; r.bLyStep = 0;
        r.ovLo = outL - pf; r.ovHi = outL;
    }
}

__aicore__ inline void FoldH_Slim(
    __ubuf__ float* buf, int32_t B, int32_t inH, int32_t outH,
    int32_t pfH, int32_t pbH, int32_t rowStr, const AxisRule& hr)
{
    set_mask_norm();
    set_vector_mask(0, (rowStr == 64) ? ~uint64_t(0) : ((uint64_t(1) << rowStr) - 1ULL));
    const uint8_t pBU8 = (B == 1) ? 0U : static_cast<uint8_t>((inH * rowStr) >> 3);
    const uint8_t repB = static_cast<uint8_t>(B);
    #pragma clang loop unroll(disable)
    for (int32_t k = 0; k < pfH; ++k) {
        const int32_t dr = hr.f0 + k * hr.fStep;
        vadd(buf + (pfH + dr) * rowStr, buf + (pfH + dr) * rowStr,
             buf + k * rowStr, repB, 1, 1, 1, pBU8, pBU8, pBU8);
        if (hr.needPerBar) pipe_barrier(PIPE_V);
    }
    if (pfH > 0 && pbH > 0 && !hr.needPerBar) pipe_barrier(PIPE_V);
    const int32_t bBase = pfH + outH;
    #pragma clang loop unroll(disable)
    for (int32_t k = 0; k < pbH; ++k) {
        const int32_t dr = hr.b0 + k * hr.bStep;
        vadd(buf + (pfH + dr) * rowStr, buf + (pfH + dr) * rowStr,
             buf + (bBase + k) * rowStr, repB, 1, 1, 1, pBU8, pBU8, pBU8);
        if (hr.needPerBar) pipe_barrier(PIPE_V);
    }
    if (!hr.needPerBar) pipe_barrier(PIPE_V);
}

__aicore__ inline void BatchedFoldH_Small(
    __ubuf__ float* buf, int32_t B, int32_t inH, int32_t outH,
    int32_t pfH, int32_t pbH, int32_t rowStr, uint32_t mode)
{
    if (pfH == 0 && pbH == 0) return;
    const bool hEdge = (mode == MODE_EDGE) || (outH == 1);
    const int32_t pBlks = (inH * rowStr) >> 3;
    if (rowStr <= 64 && (B == 1 || pBlks <= 255) && B <= 255 &&
        CheckSingleAxis(pfH, pbH, outH, mode) && (!hEdge || (pfH <= 32 && pbH <= 32) || B > 1)) {
        AxisRule hr;
        MakeAxisRule(hr, outH, pfH, mode);
        FoldH_Slim(buf, B, inH, outH, pfH, pbH, rowStr, hr);
        return;
    }
    BatchedFoldH_Cold(buf, B, inH, outH, pfH, pbH, rowStr, mode);
}

// Write-only row fill [0..outW) of idx[0..maxWL-1] for ALL 4 single-period modes!
// ZERO branches inside loops -> LLVM cannot unswitch -> ~2.5 KB total leaf size!
__aicore__ inline void FillWRow_Slim(
    __ubuf__ uint32_t* dst, int32_t layerStride, int32_t maxWL,
    int32_t baseRowElemOff, int32_t outW, int32_t pfW, int32_t pbW, const AxisRule& wr, uint32_t sentB)
{
    #pragma clang loop unroll(disable)
    for (int32_t c = 0; c < outW; ++c) {
        dst[c] = static_cast<uint32_t>((baseRowElemOff + pfW + c) * 4);
    }
    #pragma clang loop unroll(disable)
    for (int32_t ly = 1; ly < maxWL; ++ly) {
        __ubuf__ uint32_t* cur = dst + ly * layerStride;
        #pragma clang loop unroll(disable)
        for (int32_t c = 0; c < outW; ++c) cur[c] = sentB;
    }
    #pragma clang loop unroll(disable)
    for (int32_t k = 0; k < pfW; ++k) {
        const int32_t dc = wr.f0 + k * wr.fStep;
        const int32_t ly = 1 + k * wr.fLyStep;
        dst[ly * layerStride + dc] = static_cast<uint32_t>((baseRowElemOff + k) * 4);
    }
    #pragma clang loop unroll(disable)
    for (int32_t k = 0; k < pbW; ++k) {
        const int32_t dc = wr.b0 + k * wr.bStep;
        const int32_t ly = wr.bLy0 + k * wr.bLyStep + ((dc >= wr.ovLo && dc < wr.ovHi) ? 1 : 0);
        dst[ly * layerStride + dc] = static_cast<uint32_t>((baseRowElemOff + pfW + outW + k) * 4);
    }
}

template <typename T>
__aicore__ inline void StoreSmallFinal(GM_ADDR y, __ubuf__ float* fOut, __ubuf__ T* oUb, int32_t outTot)
{
    if constexpr (sizeof(T) == 2) {
        ConvF32ToF16Small(oUb, fOut, outTot);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        RawStore1D<T>(reinterpret_cast<__gm__ T*>(y), oUb, static_cast<uint32_t>(outTot) * 2U);
    } else {
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        RawStore1D<T>(reinterpret_cast<__gm__ T*>(y), reinterpret_cast<__ubuf__ T*>(fOut),
                      static_cast<uint32_t>(outTot) * 4U);
    }
    set_vector_mask(~uint64_t(0), ~uint64_t(0));
}

// Cold S1 helper: inW%8==0 with EDGE (pfW>3||pbW>3) OR wide REFLECT (outW>256, e.g. 4x1024!)
template <typename T>
__aicore__ __attribute__((noinline)) bool RunSmallS1EdgeOrWide(
    GM_ADDR y, __ubuf__ T* xRawUb, __ubuf__ float* fA, __ubuf__ float* fB, __ubuf__ float* fOut,
    __ubuf__ uint32_t* idxBase, __ubuf__ uint32_t* maskBuf, __ubuf__ T* oUb,
    __ubuf__ float* sumUb, __ubuf__ float* brcUb,
    int32_t B, int32_t inH, int32_t outH, int32_t pfH, int32_t pbH,
    int32_t inW, int32_t outW, int32_t pfW, int32_t pbW, uint32_t mode)
{
    constexpr bool IS_HALF = (sizeof(T) == 2);
    const int32_t inTot = B * inH * inW;
    const int32_t planeIn = inH * inW;
    const int32_t planeOut = outH * outW;
    const int32_t outTot = B * planeOut;
    const bool wEdge = (mode == MODE_EDGE) || (outW == 1);
    const int32_t ubRowFBlks = inW >> 3;

    // 1. EDGE with pfW/pbW > 3 (T10 32x32 edg4, T13 64x64 edg8, S32 1x16x16x16 edg4!)
    if (wEdge && ubRowFBlks <= 255) {
        // 1a. Many-row narrow/medium EDGE (S32 1x16x16x16 edg4): TransposeF32 + tree FoldRowsF32 beats 14-cyc vcadd 2x!
        const int32_t RR = B * outH;
        const int32_t RAl16 = AlignUpI32(RR, 16);
        const int32_t RAl8 = AlignUpI32(RR, 8);
        const int32_t outWAl16 = AlignUpI32(outW, 16);
        if (RR >= 64 && inW <= 64 && outW >= 2 && (pfW > 0 || pbW > 0) &&
            (inW * RAl16) <= 12288 && (RAl8 * outWAl16) <= 12288) {
            int32_t rowGrpT = 1;
            if (outW != outWAl16) {
                rowGrpT = BuildRowMaskVReduce(maskBuf, outW, outWAl16);
                set_flag(PIPE_S, PIPE_V, EVENT_ID0);
                wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
            }
            __ubuf__ float* fRaw = fA;
            if constexpr (IS_HALF) { ConvF16ToF32Small(fA, xRawUb, inTot); pipe_barrier(PIPE_V); }
            else { fRaw = reinterpret_cast<__ubuf__ float*>(xRawUb); }
            BatchedFoldH_Small(fRaw, B, inH, outH, pfH, pbH, inW, mode);
            __ubuf__ float* hSrc = fRaw;
            if (pfH > 0 || pbH > 0) {
                if (B == 1) {
                    hSrc = fRaw + pfH * inW;
                } else {
                    hSrc = fB;
                    for (int32_t b = 0; b < B; ++b) {
                        VecCopyF32(fB + b * outH * inW, fRaw + (b * inH + pfH) * inW, outH * inW);
                    }
                    pipe_barrier(PIPE_V);
                }
            }
            auto* trBuf = reinterpret_cast<__ubuf__ float*>(idxBase);           // 48 KiB = 12288 f32
            auto* backBuf = reinterpret_cast<__ubuf__ float*>(idxBase + 12288); // 48 KiB = 12288 f32
            TransposeF32(trBuf, hSrc, RR, inW, inW);
            FoldRowsF32(trBuf, outW, pfW, pbW, RAl16, mode);
            TransposeF32(backBuf, trBuf + pfW * RAl16, outW, RR, RAl16);
            if (outW == outWAl16) {
                StoreSmallFinal<T>(y, backBuf, oUb, outTot);
            } else {
                if (rowGrpT > 1) RunVReduceF32(fOut, backBuf, maskBuf, 64, (RR + rowGrpT - 1) / rowGrpT);
                else RunVReduceF32(fOut, backBuf, maskBuf, outWAl16, RR);
                pipe_barrier(PIPE_V);
                StoreSmallFinal<T>(y, fOut, oUb, outTot);
            }
            return true;
        }
        const int32_t rGran = static_cast<int32_t>(8 / GcdI64(outW, 8));
        const bool directStore = (B == 1 && pfW == 0 && outW == inW);
        const bool wideRamp = (!directStore) && (rGran == 1 && outW <= 4096);
        const bool planeMaskOk = (!directStore) && (!wideRamp) && (inH * inW <= 4096);
        if (!directStore && !wideRamp && !planeMaskOk) return false;
        if (wideRamp) {
            const uint32_t rB = static_cast<uint32_t>((pfH * inW + pfW) * 4);
            for (int32_t c = 0; c < 8; ++c) idxBase[c] = rB + static_cast<uint32_t>(c * 4);
        } else if (planeMaskOk) {
            const int32_t totBits = inH * inW;
            const int32_t nWordsAl = AlignUpI32((totBits + 31) >> 5, 8);
            for (int32_t w = 0; w < nWordsAl; ++w) maskBuf[w] = 0U;
            for (int32_t r = pfH; r < pfH + outH; ++r) {
                const uint32_t b0 = static_cast<uint32_t>(r * inW + pfW);
                const uint32_t b1 = b0 + static_cast<uint32_t>(outW);
                const uint32_t w0 = b0 >> 5, w1 = (b1 - 1U) >> 5;
                if (w0 == w1) {
                    const uint32_t len = b1 - b0;
                    maskBuf[w0] = maskBuf[w0] | (((len == 32U) ? 0xFFFFFFFFU : ((1U << len) - 1U)) << (b0 & 31U));
                } else {
                    maskBuf[w0] = maskBuf[w0] | (0xFFFFFFFFU << (b0 & 31U));
                    for (uint32_t w = w0 + 1U; w < w1; ++w) maskBuf[w] = 0xFFFFFFFFU;
                    const uint32_t remB = b1 & 31U;
                    maskBuf[w1] = maskBuf[w1] | (remB == 0U ? 0xFFFFFFFFU : ((1U << remB) - 1U));
                }
            }
        }
        set_flag(PIPE_S, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
        __ubuf__ float* fRaw = fA;
        if constexpr (IS_HALF) { ConvF16ToF32Small(fA, xRawUb, inTot); pipe_barrier(PIPE_V); }
        else { fRaw = reinterpret_cast<__ubuf__ float*>(xRawUb); }

        BatchedFoldH_Small(fRaw, B, inH, outH, pfH, pbH, inW, mode);

        const int32_t totRows = B * inH;
        const uint8_t rowBlksU8 = static_cast<uint8_t>(ubRowFBlks);
        for (int32_t rOff = 0; rOff < totRows; rOff += 255) {
            const uint8_t nR = static_cast<uint8_t>(MinI32(255, totRows - rOff));
            __ubuf__ float* base = fRaw + rOff * inW;
            if (pfW > 0) {
                if (pfW <= 56) RawVecColFold(base, sumUb, brcUb, nR, rowBlksU8, 0, (uint64_t(1) << pfW) - 1ULL, (pfW >> 3) << 3, uint64_t(1) << (pfW & 7));
                else RawVecColFoldRange(base, sumUb, brcUb, nR, rowBlksU8, 0, pfW, pfW);
            }
            if (pbW > 0) {
                const int32_t sc = pfW + outW, bit0 = sc & 7, dCol = sc - 1;
                if (bit0 + pbW <= 64) RawVecColFold(base, sumUb, brcUb, nR, rowBlksU8, (sc >> 3) << 3, ((pbW == 64) ? ~uint64_t(0) : (((uint64_t(1) << pbW) - 1ULL) << bit0)), (dCol >> 3) << 3, uint64_t(1) << (dCol & 7));
                else RawVecColFoldRange(base, sumUb, brcUb, nR, rowBlksU8, sc, pbW, dCol);
            }
        }
        if (directStore) {
            StoreSmallFinal<T>(y, fRaw + pfH * inW, oUb, outTot);
            return true;
        }
        if (wideRamp) {
            auto* i0 = reinterpret_cast<__ubuf__ int32_t*>(idxBase);
            for (int32_t st = 8; st < outW; st <<= 1) { VecAddsSmall(i0 + st, i0, st * 4, MinI32(st, outW - st)); pipe_barrier(PIPE_V); }
            for (int32_t st = 1; st < outH; st <<= 1) { VecAddsSmall(i0 + st * outW, i0, st * inW * 4, MinI32(st, outH - st) * outW); pipe_barrier(PIPE_V); }
            for (int32_t st = 1; st < B; st <<= 1) { VecAddsSmall(i0 + st * planeOut, i0, st * planeIn * 4, MinI32(st, B - st) * planeOut); pipe_barrier(PIPE_V); }
            VecGatherSmall(fOut, fRaw, idxBase, outTot);
            pipe_barrier(PIPE_V);
        } else {
            RunVReduceF32(fOut, fRaw, maskBuf, inH * inW, B);
            pipe_barrier(PIPE_V);
        }
        StoreSmallFinal<T>(y, fOut, oUb, outTot);
        return true;
    }

    // 2. Wide REFLECT (e.g. T25 1x1x4x1024 ref16, outW>128!): Vector-built idx0 + sparse idx1 + vreducev2!
    const int32_t strideW = AlignUpI32(outW, 8);
    if (!wEdge && pfW < outW && pbW < outW && B * outH * strideW <= 4096) {
        const bool disj = (pfW == 0 || pbW == 0 || (pfW + pbW <= outW - 2));
        const int32_t maxWL = disj ? 2 : 3;
        constexpr uint32_t SENT_B = 4096U * 4U;
        const uint32_t r0B = static_cast<uint32_t>((pfH * inW + pfW) * 4);
        for (int32_t c = 0; c < 8; ++c) idxBase[c] = r0B + static_cast<uint32_t>(c * 4);
        int32_t rowGrp = 1;
        if (outW != strideW) rowGrp = BuildRowMaskVReduce(maskBuf, outW, strideW);
        set_flag(PIPE_S, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID0);

        __ubuf__ float* fRaw = fA;
        if constexpr (IS_HALF) { ConvF16ToF32Small(fA, xRawUb, inTot); pipe_barrier(PIPE_V); }
        else { fRaw = reinterpret_cast<__ubuf__ float*>(xRawUb); }
        VecDupSmall(fRaw + 4096, 0.0f, 64);
        BatchedFoldH_Small(fRaw, B, inH, outH, pfH, pbH, inW, mode);

        auto* i0 = reinterpret_cast<__ubuf__ int32_t*>(idxBase);
        for (int32_t st = 8; st < strideW; st <<= 1) { VecAddsSmall(i0 + st, i0, st * 4, MinI32(st, strideW - st)); pipe_barrier(PIPE_V); }
        #pragma clang loop unroll(disable)
        for (int32_t ly = 1; ly < maxWL; ++ly) {
            set_mask_norm(); set_vector_mask(0, ~uint64_t(0));
            vector_dup(reinterpret_cast<__ubuf__ int32_t*>(idxBase + ly * SMALL_LSTR),
                       static_cast<int32_t>(SENT_B), static_cast<uint8_t>((strideW + 63) >> 6), 1, 1, 8, 8);
        }
        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        #pragma clang loop unroll(disable)
        for (int32_t c = outW; c < strideW; ++c) idxBase[c] = SENT_B;
        __ubuf__ uint32_t* ly1 = idxBase + SMALL_LSTR;
        #pragma clang loop unroll(disable)
        for (int32_t k = 0; k < pfW; ++k) ly1[pfW - k] = static_cast<uint32_t>((pfH * inW + k) * 4);
        #pragma clang loop unroll(disable)
        for (int32_t k = 0; k < pbW; ++k) {
            const int32_t dc = outW - 2 - k;
            const uint32_t v = static_cast<uint32_t>((pfH * inW + pfW + outW + k) * 4);
            if (dc >= 1 && dc <= pfW) idxBase[2 * SMALL_LSTR + dc] = v;
            else ly1[dc] = v;
        }
        set_flag(PIPE_S, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
        const int32_t totAl = B * outH * strideW;
        #pragma clang loop unroll(disable)
        for (int32_t st = 1; st < outH; st <<= 1) {
            const int32_t cnt = MinI32(st, outH - st) * strideW;
            const int32_t d = st * inW * 4;
            #pragma clang loop unroll(disable)
            for (int32_t ly = 0; ly < maxWL; ++ly) {
                auto* p = reinterpret_cast<__ubuf__ int32_t*>(idxBase + ly * SMALL_LSTR);
                VecAddsSmall(p + st * strideW, p, d, cnt);
            }
            pipe_barrier(PIPE_V);
        }
        #pragma clang loop unroll(disable)
        for (int32_t st = 1; st < B; st <<= 1) {
            const int32_t cnt = MinI32(st, B - st) * outH * strideW;
            const int32_t d = st * planeIn * 4;
            #pragma clang loop unroll(disable)
            for (int32_t ly = 0; ly < maxWL; ++ly) {
                auto* p = reinterpret_cast<__ubuf__ int32_t*>(idxBase + ly * SMALL_LSTR);
                VecAddsSmall(p + st * outH * strideW, p, d, cnt);
            }
            pipe_barrier(PIPE_V);
        }
        #pragma clang loop unroll(disable)
        for (int32_t ly = 0; ly < maxWL; ++ly) {
            auto* p = reinterpret_cast<__ubuf__ int32_t*>(idxBase + ly * SMALL_LSTR);
            VecMinsSmall(p, p, static_cast<int32_t>(SENT_B), totAl);
        }
        pipe_barrier(PIPE_V);
        __ubuf__ float* dstG = (outW == strideW) ? fOut : fB;
        __ubuf__ float* tmpG = (outW == strideW) ? fB : fOut;
        #pragma clang loop unroll(disable)
        for (int32_t ly = 0; ly < maxWL; ++ly) {
            VecGatherSmall((ly == 0) ? dstG : tmpG, fRaw, idxBase + ly * SMALL_LSTR, totAl);
            pipe_barrier(PIPE_V);
            if (ly > 0) { VecAddSmall(dstG, dstG, tmpG, totAl); pipe_barrier(PIPE_V); }
        }
        if (outW != strideW) {
            const int32_t nR = B * outH;
            if (rowGrp > 1) RunVReduceF32(fOut, fB, maskBuf, 64, (nR + rowGrp - 1) / rowGrp);
            else RunVReduceF32(fOut, fB, maskBuf, strideW, nR);
            pipe_barrier(PIPE_V);
        }
        StoreSmallFinal<T>(y, fOut, oUb, outTot);
        return true;
    }
    return false;
}

// Subpath S2 (noinline): 1-shot 2D Fused H+W Gather for tiny high-batch planes (16x16x4x4, 32x16x4x2!)
template <typename T>
__aicore__ __attribute__((noinline)) bool RunSmallS2_2DGather(
    GM_ADDR y, __ubuf__ T* xRawUb, __ubuf__ float* fA, __ubuf__ float* fB, __ubuf__ float* fOut,
    __ubuf__ uint32_t* idxBase, __ubuf__ T* oUb,
    int32_t B, int32_t inH, int32_t outH, int32_t pfH, int32_t inW, int32_t outW, int32_t pfW, uint32_t mode)
{
    constexpr bool IS_HALF = (sizeof(T) == 2);
    const int32_t planeIn = inH * inW;
    const int32_t planeOut = outH * outW;
    const int32_t inTot = B * planeIn;
    const int32_t outTot = B * planeOut;
    if (planeIn > 128 || planeOut > 64 || outTot > 4096) return false;

    uint8_t cntArr[64];
    int8_t drArr[128], dcArr[128];
    uint16_t srcOff[4][64];
    for (int32_t r = 0; r < inH; ++r) drArr[r] = static_cast<int8_t>(MapIdx32(r, outH, pfH, mode));
    for (int32_t c = 0; c < inW; ++c) dcArr[c] = static_cast<int8_t>(MapIdx32(c, outW, pfW, mode));
    for (int32_t i = 0; i < planeOut; ++i) {
        cntArr[i] = 0;
        srcOff[0][i] = 0xFFFFU; srcOff[1][i] = 0xFFFFU; srcOff[2][i] = 0xFFFFU; srcOff[3][i] = 0xFFFFU;
    }
    int32_t maxL = 0;
    for (int32_t r = 0; r < inH; ++r) {
        const int32_t dr = drArr[r];
        if (dr < 0) continue;
        const int32_t dRow = dr * outW;
        const int32_t sRow = r * inW;
        for (int32_t c = 0; c < inW; ++c) {
            const int32_t dc = dcArr[c];
            if (dc < 0) continue;
            const int32_t pos = dRow + dc;
            const int32_t ly = static_cast<int32_t>(cntArr[pos]);
            if (ly >= 4) return false;
            cntArr[pos] = static_cast<uint8_t>(ly + 1);
            srcOff[ly][pos] = static_cast<uint16_t>((sRow + c) * 4);
            if (ly + 1 > maxL) maxL = ly + 1;
        }
    }
    if (maxL <= 0) return false;

    constexpr uint32_t SENT_B = 4096U * 4U;
    const int32_t pGran = (B > 1) ? MinI32(B, static_cast<int32_t>(8 / GcdI64(planeOut, 8))) : 1;
    for (int32_t ly = 0; ly < maxL; ++ly) {
        __ubuf__ uint32_t* t = idxBase + ly * SMALL_LSTR;
        for (int32_t p = 0; p < pGran; ++p) {
            const uint32_t pOffB = static_cast<uint32_t>(p * planeIn * 4);
            const int32_t base = p * planeOut;
            for (int32_t i = 0; i < planeOut; ++i) {
                const uint16_t s = srcOff[ly][i];
                t[base + i] = (s == 0xFFFFU) ? SENT_B : (static_cast<uint32_t>(s) + pOffB);
            }
        }
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);

    __ubuf__ float* fRaw = fA;
    if constexpr (IS_HALF) { ConvF16ToF32Small(fA, xRawUb, inTot); pipe_barrier(PIPE_V); }
    else { fRaw = reinterpret_cast<__ubuf__ float*>(xRawUb); }
    VecDupSmall(fRaw + 4096, 0.0f, 64);

    for (int32_t st = pGran; st < B; st <<= 1) {
        const int32_t cnt = MinI32(st, B - st) * planeOut;
        const int32_t d = st * planeIn * 4;
        for (int32_t ly = 0; ly < maxL; ++ly) {
            auto* t = reinterpret_cast<__ubuf__ int32_t*>(idxBase + ly * SMALL_LSTR);
            VecAddsSmall(t + st * planeOut, t, d, cnt);
        }
        pipe_barrier(PIPE_V);
    }
    for (int32_t ly = 1; ly < maxL; ++ly) {
        auto* t = reinterpret_cast<__ubuf__ int32_t*>(idxBase + ly * SMALL_LSTR);
        VecMinsSmall(t, t, static_cast<int32_t>(SENT_B), outTot);
    }
    pipe_barrier(PIPE_V);

    VecGatherSmall(fOut, fRaw, idxBase, outTot);
    pipe_barrier(PIPE_V);
    for (int32_t ly = 1; ly < maxL; ++ly) {
        VecGatherSmall(fB, fRaw, idxBase + ly * SMALL_LSTR, outTot);
        pipe_barrier(PIPE_V);
        VecAddSmall(fOut, fOut, fB, outTot);
        pipe_barrier(PIPE_V);
    }
    StoreSmallFinal<T>(y, fOut, oUb, outTot);
    return true;
}

// Forward declaration so RunSmallFallback can accelerate outer-padded fallbacks before RunUniversalND
template <typename T>
__aicore__ __attribute__((noinline)) bool RunTiledOuterPad(
    __gm__ T* yPtr, __gm__ T* xPtr, __ubuf__ uint8_t* ub,
    const CollapsedDesc& desc, int64_t blockIdx, int64_t blockNum);

// Shared fallback for RunSmallCold: tries RunSeparableBigPad / RunTiledOuterPad before RunUniversalND
template <typename T>
__aicore__ inline void RunSmallFallback(
    GM_ADDR y, GM_ADDR x, GM_ADDR paddings, __gm__ const PadV3GradTilingData* td, __ubuf__ uint8_t* ub)
{
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    CollapsedDesc desc;
    ParseAndCollapseScalar(paddings, td, ub, desc);
    if (!desc.valid) return;
    auto* yPtr = reinterpret_cast<__gm__ T*>(y);
    auto* xPtr = reinterpret_cast<__gm__ T*>(x);
    if (desc.cRank >= 2) {
        bool outerUnpad = true;
        for (int32_t d = 0; d < desc.cRank - 2; ++d) {
            if (desc.padF[d] != 0 || desc.padB[d] != 0) outerUnpad = false;
        }
        if (outerUnpad) {
            int64_t bCnt = 1;
            for (int32_t d = 0; d < desc.cRank - 2; ++d) bCnt *= desc.outD[d];
            if (RunSeparableBigPad<T>(yPtr, xPtr, ub, bCnt,
                                      desc.inD[desc.cRank - 2], desc.outD[desc.cRank - 2],
                                      desc.padF[desc.cRank - 2], desc.padB[desc.cRank - 2],
                                      desc.inD[desc.cRank - 1], desc.outD[desc.cRank - 1],
                                      desc.padF[desc.cRank - 1], desc.padB[desc.cRank - 1],
                                      desc.mode, 0, 1)) {
                return;
            }
        } else if (desc.cRank >= 3 && RunTiledOuterPad<T>(yPtr, xPtr, ub, desc, 0, 1)) {
            return;
        }
    }
    RunUniversalND<T>(yPtr, xPtr, ub, desc, 0, 1);
}

// Cold noinline helper for UB-resident Negative/Mixed Pad (S53/S54: 8.7us -> ~4.2us)
template <typename T>
__aicore__ __attribute__((noinline)) bool RunSmallNegPad(
    GM_ADDR y, __ubuf__ uint8_t* ub, __ubuf__ T* xRawUb,
    int32_t B, int32_t inH, int32_t outH, int32_t pfH, int32_t pbH,
    int32_t inW, int32_t outW, int32_t pfW, int32_t pbW, uint32_t mode)
{
    constexpr bool IS_HALF = (sizeof(T) == 2);
    const int32_t totRows = B * inH;
    const int32_t inTot = totRows * inW;
    const int32_t outTot = B * outH * outW;
    const int32_t inWAl = AlignUpI32(inW, 8), outWAl = AlignUpI32(outW, 8);
    const bool wPadN = (pfW != 0 || pbW != 0);
    if (B * inH * inWAl > 8192 || B * outH * inWAl > 4096 || (wPadN && B * outH * outWAl > 4096)) return false;

    auto* fA      = reinterpret_cast<__ubuf__ float*>(ub + 16896U);
    auto* fB      = reinterpret_cast<__ubuf__ float*>(ub + 66048U);
    auto* fOut    = reinterpret_cast<__ubuf__ float*>(ub + 115200U);
    auto* idxUb   = reinterpret_cast<__ubuf__ uint32_t*>(ub + 132608U);
    auto* oUb     = reinterpret_cast<__ubuf__ T*>(ub + 165376U);
    auto* sumUb   = reinterpret_cast<__ubuf__ float*>(ub + 173568U);
    auto* maskBuf = reinterpret_cast<__ubuf__ uint32_t*>(ub + 174592U);
    auto* brcUb   = reinterpret_cast<__ubuf__ float*>(ub + 176640U);

    if ((inW & 7) != 0) {
        for (int32_t c = 0; c < inW; ++c) idxUb[c] = static_cast<uint32_t>(c * 4);
        for (int32_t c = inW; c < inWAl; ++c) idxUb[c] = 0U;
    }
    const int32_t packStrN = wPadN ? outWAl : inWAl;
    int32_t rowGrpN = 1;
    if (outW != packStrN) rowGrpN = BuildRowMaskVReduce(maskBuf, outW, packStrN);
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);

    __ubuf__ float* fRaw = fA;
    if constexpr (IS_HALF) { ConvF16ToF32(fA, xRawUb, inTot); pipe_barrier(PIPE_V); }
    else { fRaw = reinterpret_cast<__ubuf__ float*>(xRawUb); }

    __ubuf__ float* hIn = fRaw;
    __ubuf__ float* accH = (fRaw == fA) ? fB : fA;
    if ((inW & 7) != 0) {
        auto* idxI = reinterpret_cast<__ubuf__ int32_t*>(idxUb);
        for (int32_t st = 1; st < totRows; st <<= 1) {
            VecAddsI32(idxI + st * inWAl, idxI, st * inW * 4, MinI32(st, totRows - st) * inWAl);
            pipe_barrier(PIPE_V);
        }
        hIn = (fRaw == fA) ? fB : fA;
        accH = (hIn == fA) ? fB : fA;
        VecGatherF32(hIn, fRaw, idxUb, totRows * inWAl);
        pipe_barrier(PIPE_V);
    }

    VecDupF32(accH, 0.0f, B * outH * inWAl);
    VecDupF32(accH + 8160, 0.0f, 8);
    pipe_barrier(PIPE_V);

    int64_t jH = 0;
    AxisSeg hs;
    while (NextAxisSegment(jH, inH, outH, pfH, mode, hs)) {
        for (int32_t b = 0; b < B; ++b) {
            __ubuf__ float* dP = accH + b * outH * inWAl;
            __ubuf__ float* sP = hIn + b * inH * inWAl;
            if (hs.dir == 1) {
                VecAddF32(dP + hs.d0 * inWAl, dP + hs.d0 * inWAl, sP + hs.s0 * inWAl,
                          static_cast<int32_t>(hs.len) * inWAl);
            } else if (hs.dir == -1) {
                for (int32_t k = 0; k < static_cast<int32_t>(hs.len); ++k) {
                    const int32_t dr = static_cast<int32_t>(hs.d0 + hs.len - 1) - k;
                    VecAddF32(dP + dr * inWAl, dP + dr * inWAl, sP + (hs.s0 + k) * inWAl, inWAl);
                }
            } else {
                for (int32_t k = 0; k < static_cast<int32_t>(hs.len); ++k) {
                    VecAddF32(dP + hs.d0 * inWAl, dP + hs.d0 * inWAl, sP + (hs.s0 + k) * inWAl, inWAl);
                    pipe_barrier(PIPE_V);
                }
            }
        }
        pipe_barrier(PIPE_V);
    }

    __ubuf__ float* resN = accH;
    if (wPadN) {
        AxisSeg wSegs[MAX_SEGS];
        int32_t nWSegs = 0;
        { int64_t j = 0; AxisSeg s; while (NextAxisSegment(j, inW, outW, pfW, mode, s)) { if (nWSegs < MAX_SEGS) wSegs[nWSegs] = s; ++nWSegs; } }
        resN = (accH == fA) ? fB : fA;
        FoldWSegsF32(resN, accH, fOut, idxUb, sumUb, brcUb,
                     B * outH, inW, inWAl, outW, outWAl, pfW, mode, wSegs, nWSegs);
    }
    if (outW == packStrN) {
        StoreSmallFinal<T>(y, resN, oUb, outTot);
    } else {
        const int32_t nR = B * outH;
        if (rowGrpN > 1) RunVReduceF32(fOut, resN, maskBuf, 64, (nR + rowGrpN - 1) / rowGrpN);
        else RunVReduceF32(fOut, resN, maskBuf, packStrN, nR);
        pipe_barrier(PIPE_V);
        StoreSmallFinal<T>(y, fOut, oUb, outTot);
    }
    return true;
}

// Cold noinline helper for UB-resident W-reduce to outW==1 + 1D H-fold (S45 109->5us, S51 10->5us!)
template <typename T>
__aicore__ __attribute__((noinline)) bool RunSmallW1Cold(
    GM_ADDR y, __ubuf__ uint8_t* ub, __ubuf__ T* xRawUb,
    int32_t B, int32_t inH, int32_t outH, int32_t pfH, int32_t inW, uint32_t mode)
{
    constexpr bool IS_HALF = (sizeof(T) == 2);
    const int32_t totRows = B * inH;
    const int32_t inTot = totRows * inW;
    const int32_t outTot = B * outH;
    const int32_t outHAl = AlignUpI32(outH, 8);
    if (totRows > 4096 || outTot > 4096 || B * outHAl > 12288) return false;

    auto* fA      = reinterpret_cast<__ubuf__ float*>(ub + 16896U);
    auto* fB      = reinterpret_cast<__ubuf__ float*>(ub + 66048U);
    auto* fOut    = reinterpret_cast<__ubuf__ float*>(ub + 115200U);
    auto* idxUb   = reinterpret_cast<__ubuf__ uint32_t*>(ub + 132608U);
    auto* oUb     = reinterpret_cast<__ubuf__ T*>(ub + 165376U);
    auto* sumUb   = reinterpret_cast<__ubuf__ float*>(ub + 173568U);
    auto* maskBuf = reinterpret_cast<__ubuf__ uint32_t*>(ub + 174592U);

    const int32_t initR = MinI32(totRows, 8);
    for (int32_t r = 0; r < initR; ++r) idxUb[r] = static_cast<uint32_t>(r * inW * 4);
    int32_t rowGrp3b = 1;
    if (B > 1 && outH != outHAl) rowGrp3b = BuildRowMaskVReduce(maskBuf, outH, outHAl);
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);

    __ubuf__ float* fRaw = fA;
    if constexpr (IS_HALF) { ConvF16ToF32(fA, xRawUb, inTot); pipe_barrier(PIPE_V); }
    else { fRaw = reinterpret_cast<__ubuf__ float*>(xRawUb); }

    auto* idxI = reinterpret_cast<__ubuf__ int32_t*>(idxUb);
    for (int32_t st = initR; st < totRows; st <<= 1) {
        VecAddsI32(idxI + st, idxI, st * inW * 4, MinI32(st, totRows - st));
        pipe_barrier(PIPE_V);
    }
    VecGatherF32(fB, fRaw, idxUb, totRows);
    pipe_barrier(PIPE_V);
    for (int32_t c = 1; c < inW; ++c) {
        VecAddsI32(idxI, idxI, 4, totRows);
        pipe_barrier(PIPE_V);
        VecGatherF32(fOut, fRaw, idxUb, totRows);
        pipe_barrier(PIPE_V);
        VecAddF32(fB, fB, fOut, totRows);
        pipe_barrier(PIPE_V);
    }
    VecDupF32(fB + 4096, 0.0f, 8);
    VecDupF32(fA, 0.0f, B * outHAl);
    pipe_barrier(PIPE_V);

    AxisSeg hSegs[MAX_SEGS];
    int32_t nHSegs = 0;
    { int64_t j = 0; AxisSeg s; while (NextAxisSegment(j, inH, outH, pfH, mode, s)) { if (nHSegs < MAX_SEGS) hSegs[nHSegs] = s; ++nHSegs; } }
    if (nHSegs > MAX_SEGS) return false;
    for (int32_t b = 0; b < B; ++b) {
        const int32_t bIn = b * inH;
        __ubuf__ float* bOut = fA + b * outHAl;
        for (int32_t s = 0; s < nHSegs; ++s) {
            const AxisSeg& sg = hSegs[s];
            if (sg.dir == 0) {
                const int32_t len = static_cast<int32_t>(sg.len), lenAl = AlignUpI32(len, 8);
                set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
                for (int32_t k = 0; k < len; ++k) idxUb[k] = static_cast<uint32_t>((bIn + sg.s0 + k) * 4);
                for (int32_t k = len; k < lenAl; ++k) idxUb[k] = 4096U * 4U;
                set_flag(PIPE_S, PIPE_V, EVENT_ID0); wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
                VecGatherF32(fOut, fB, idxUb, lenAl); pipe_barrier(PIPE_V);
                ReduceSumF32InPlace(fOut, sumUb, lenAl);
                set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
                bOut[sg.d0] = bOut[sg.d0] + sumUb[0];
                set_flag(PIPE_S, PIPE_V, EVENT_ID0); wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
            } else if (sg.dir == 1 && ((bIn + sg.s0) & 7) == 0 && (sg.d0 & 7) == 0) {
                VecAddF32(bOut + sg.d0, bOut + sg.d0, fB + bIn + sg.s0, static_cast<int32_t>(sg.len));
                pipe_barrier(PIPE_V);
            } else {
                const int32_t dAl = static_cast<int32_t>(sg.d0 & ~7LL), lead = static_cast<int32_t>(sg.d0) - dAl;
                const int32_t len = static_cast<int32_t>(sg.len), spanAl = AlignUpI32(lead + len, 8);
                const int32_t step = (sg.dir == 1) ? 4 : -4;
                const int32_t basePos = (sg.dir == 1) ? static_cast<int32_t>(bIn + sg.s0 - lead)
                                                      : static_cast<int32_t>(bIn + sg.s0 + sg.len - 1 + lead);
                const int32_t initN = MinI32(spanAl, 8);
                set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
                for (int32_t u = 0; u < initN; ++u) idxUb[u] = static_cast<uint32_t>(basePos * 4 + u * step);
                set_flag(PIPE_S, PIPE_V, EVENT_ID0); wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
                for (int32_t st = initN; st < spanAl; st <<= 1) {
                    VecAddsI32(idxI + st, idxI, st * step, MinI32(st, spanAl - st)); pipe_barrier(PIPE_V);
                }
                if (lead > 0 || lead + len < spanAl) {
                    set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
                    for (int32_t u = 0; u < lead; ++u) idxUb[u] = 4096U * 4U;
                    for (int32_t u = lead + len; u < spanAl; ++u) idxUb[u] = 4096U * 4U;
                    set_flag(PIPE_S, PIPE_V, EVENT_ID0); wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
                }
                VecGatherF32(fOut, fB, idxUb, spanAl); pipe_barrier(PIPE_V);
                VecAddF32(bOut + dAl, bOut + dAl, fOut, spanAl); pipe_barrier(PIPE_V);
            }
        }
    }
    if (B == 1 || outH == outHAl) {
        StoreSmallFinal<T>(y, fA, oUb, outTot);
    } else {
        if (rowGrp3b > 1) RunVReduceF32(fOut, fA, maskBuf, 64, (B + rowGrp3b - 1) / rowGrp3b);
        else RunVReduceF32(fOut, fA, maskBuf, outHAl, B);
        pipe_barrier(PIPE_V);
        StoreSmallFinal<T>(y, fOut, oUb, outTot);
    }
    return true;
}

// Cold helper: 1D / Const / Outer-Pad (rank<=8 axis-by-axis!) / Multi-Period Transpose / Symmetric / Circular / NegPad (<= 4096)
template <typename T>
__aicore__ __attribute__((noinline)) void RunSmallCold(
    GM_ADDR x, GM_ADDR paddings, GM_ADDR y, __gm__ const PadV3GradTilingData* td,
    __ubuf__ uint8_t* ub, __ubuf__ T* xRawUb,
    int32_t R, uint32_t mode, bool is64, bool contig, uint32_t padsElems, int32_t xTotalHost)
{
    constexpr bool IS_HALF = (sizeof(T) == 2);
    auto* fA      = reinterpret_cast<__ubuf__ float*>(ub + 16896U);   // 48 KiB = 12288 f32
    auto* fB      = reinterpret_cast<__ubuf__ float*>(ub + 66048U);   // 48 KiB = 12288 f32
    auto* fOut    = reinterpret_cast<__ubuf__ float*>(ub + 115200U);  // 17 KiB = 4352 f32 (extra headroom for vreducev2)
    auto* idxUb   = reinterpret_cast<__ubuf__ uint32_t*>(ub + 132608U); // 32 KiB = 8192 u32
    auto* oUb     = reinterpret_cast<__ubuf__ T*>(ub + 165376U);
    auto* sumUb   = reinterpret_cast<__ubuf__ float*>(ub + 173568U);
    auto* maskBuf = reinterpret_cast<__ubuf__ uint32_t*>(ub + 174592U); // 2 KiB = 512 u32
    auto* brcUb   = reinterpret_cast<__ubuf__ float*>(ub + 176640U);    // 8 KiB (ends 184832)
    auto const* p32 = reinterpret_cast<__gm__ const int32_t*>(paddings);
    auto const* p64 = reinterpret_cast<__gm__ const int64_t*>(paddings);

    bool ok = (R >= 1 && R <= PADV3GRAD_MAX_RANK);
    int32_t inD[PADV3GRAD_MAX_RANK], outD[PADV3GRAD_MAX_RANK], pf[PADV3GRAD_MAX_RANK], pb[PADV3GRAD_MAX_RANK];
    int32_t inTot = 1, outTot = 1;
    bool outerPadded = false;
    bool hasNeg = false;
    bool allZero = true;
    if (ok) {
        int32_t cR = 0;
        for (int32_t d = 0; d < R; ++d) {
            const int32_t id = static_cast<int32_t>(td->xDims[d]);
            const int32_t fi = contig ? (2 * d) : d;
            const int32_t bi = contig ? (2 * d + 1) : (R + d);
            const int32_t f = (static_cast<uint32_t>(fi) < padsElems) ? (is64 ? static_cast<int32_t>(p64[fi]) : p32[fi]) : 0;
            const int32_t b = (static_cast<uint32_t>(bi) < padsElems) ? (is64 ? static_cast<int32_t>(p64[bi]) : p32[bi]) : 0;
            const int32_t od = id - f - b;
            if (id <= 0 || od <= 0) { ok = false; break; }
            inTot *= id;
            outTot *= od;
            if (f < 0 || b < 0) hasNeg = true;
            if (f != 0 || b != 0) allZero = false;
            const bool unpad = (f == 0 && b == 0);
            if (unpad && id == 1) continue;
            if (cR > 0 && unpad && pf[cR - 1] == 0 && pb[cR - 1] == 0) {
                inD[cR - 1] *= id;
                outD[cR - 1] *= od;
            } else {
                inD[cR] = id; outD[cR] = od; pf[cR] = f; pb[cR] = b;
                ++cR;
            }
        }
        if (ok) {
            if (cR == 0) { cR = 1; inD[0] = 1; outD[0] = 1; pf[0] = 0; pb[0] = 0; }
            R = cR;
            for (int32_t d = 0; d < R - 2; ++d) {
                if (pf[d] != 0 || pb[d] != 0) outerPadded = true;
            }
        }
    }
    if (!ok || inTot != xTotalHost || outTot > 4096) {
        RunSmallFallback<T>(y, x, paddings, td, ub);
        return;
    }
    if (allZero) {
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        RawStore1D<T>(reinterpret_cast<__gm__ T*>(y), xRawUb, static_cast<uint32_t>(outTot) * sizeof(T));
        return;
    }

    int32_t inW = inD[R - 1], outW = outD[R - 1], pfW = pf[R - 1], pbW = pb[R - 1];
    int32_t totRows = inTot / inW;

    // C0: Negative / Mixed Pad in UB (offloaded to noinline RunSmallNegPad to keep RunSmallCold slim!)
    if (hasNeg) {
        if (!outerPadded && R >= 2 &&
            RunSmallNegPad<T>(y, ub, xRawUb, totRows / inD[R - 2], inD[R - 2], outD[R - 2],
                              pf[R - 2], pb[R - 2], inW, outW, pfW, pbW, mode)) {
            return;
        }
        RunSmallFallback<T>(y, x, paddings, td, ub);
        return;
    }

    // C1: Constant mode 1-shot Gather (B12 = 2.64us!)
    if (mode == MODE_CONSTANT && !outerPadded) {
        const int32_t inH = (R >= 2) ? inD[R - 2] : 1;
        const int32_t outH = (R >= 2) ? outD[R - 2] : 1;
        const int32_t pfH = (R >= 2) ? pf[R - 2] : 0;
        const int32_t B = totRows / inH;
        const int32_t planeOut = outH * outW;
        if (B == 1 && outH == 1) {
            const int32_t startEl = pfH * inW + pfW;
            constexpr int32_t BLK_T = IS_HALF ? 16 : 8;
            if ((startEl & (BLK_T - 1)) == 0) {
                set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                RawStore1D<T>(reinterpret_cast<__gm__ T*>(y), xRawUb + startEl,
                              static_cast<uint32_t>(outW) * sizeof(T));
                return;
            }
            const int32_t initN = MinI32(outW, 8);
            for (int32_t c = 0; c < initN; ++c) idxUb[c] = static_cast<uint32_t>((startEl + c) * 4);
            set_flag(PIPE_S, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
            auto* idxI = reinterpret_cast<__ubuf__ int32_t*>(idxUb);
            for (int32_t st = initN; st < outW; st <<= 1) {
                VecAddsI32(idxI + st, idxI, st * 4, MinI32(st, outW - st));
                pipe_barrier(PIPE_V);
            }
        } else {
            const int32_t rGran = static_cast<int32_t>(8 / GcdI64(outW, 8));
            const int32_t pGran = (B > 1) ? MinI32(B, static_cast<int32_t>(8 / GcdI64(planeOut, 8))) : 1;
            if (pGran == 1 && outH >= rGran) {
                #pragma clang loop unroll(disable)
                for (int32_t r = 0; r < rGran; ++r) {
                    const uint32_t rB = static_cast<uint32_t>(((pfH + r) * inW + pfW) * 4);
                    #pragma clang loop unroll(disable)
                    for (int32_t c = 0; c < outW; ++c) idxUb[r * outW + c] = rB + static_cast<uint32_t>(c * 4);
                }
                set_flag(PIPE_S, PIPE_V, EVENT_ID0);
                wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
                auto* idxI = reinterpret_cast<__ubuf__ int32_t*>(idxUb);
                #pragma clang loop unroll(disable)
                for (int32_t st = rGran; st < outH; st <<= 1) {
                    VecAddsI32(idxI + st * outW, idxI, st * inW * 4, MinI32(st, outH - st) * outW);
                    pipe_barrier(PIPE_V);
                }
                #pragma clang loop unroll(disable)
                for (int32_t st = 1; st < B; st <<= 1) {
                    VecAddsI32(idxI + st * planeOut, idxI, st * inH * inW * 4, MinI32(st, B - st) * planeOut);
                    pipe_barrier(PIPE_V);
                }
            } else {
                #pragma clang loop unroll(disable)
                for (int32_t b = 0; b < pGran; ++b) {
                    #pragma clang loop unroll(disable)
                    for (int32_t r = 0; r < outH; ++r) {
                        const uint32_t rB = static_cast<uint32_t>(((b * inH + pfH + r) * inW + pfW) * 4);
                        const int32_t oB = b * planeOut + r * outW;
                        #pragma clang loop unroll(disable)
                        for (int32_t c = 0; c < outW; ++c) idxUb[oB + c] = rB + static_cast<uint32_t>(c * 4);
                    }
                }
                set_flag(PIPE_S, PIPE_V, EVENT_ID0);
                wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
                auto* idxI = reinterpret_cast<__ubuf__ int32_t*>(idxUb);
                #pragma clang loop unroll(disable)
                for (int32_t st = pGran; st < B; st <<= 1) {
                    VecAddsI32(idxI + st * planeOut, idxI, st * inH * inW * 4, MinI32(st, B - st) * planeOut);
                    pipe_barrier(PIPE_V);
                }
            }
        }
        __ubuf__ float* fSrc = fA;
        if constexpr (IS_HALF) { ConvF16ToF32(fA, xRawUb, inTot); pipe_barrier(PIPE_V); }
        else { fSrc = reinterpret_cast<__ubuf__ float*>(xRawUb); }
        VecGatherF32(fOut, fSrc, idxUb, outTot);
        pipe_barrier(PIPE_V);
        StoreSmallFinal<T>(y, fOut, oUb, outTot);
        return;
    }

    // C2: Pure 1D (totRows == 1, also covers 1x1xNx1 collapsed to 1D!)
    if (totRows == 1 && mode != MODE_CONSTANT) {
        __ubuf__ float* fRaw1D = fA;
        if constexpr (IS_HALF) { ConvF16ToF32(fA, xRawUb, inW); pipe_barrier(PIPE_V); }
        else { fRaw1D = reinterpret_cast<__ubuf__ float*>(xRawUb); }
        // Fast 1D outW==1 full reduction (slays U24 1D 4095 outW=1: 10.75->2.9us!)
        if (outW == 1) {
            if constexpr (!IS_HALF) { VecCopyF32(fA, fRaw1D, inW); pipe_barrier(PIPE_V); }
            ReduceSumF32InPlace(fA, sumUb, inW);
            StoreSmallFinal<T>(y, sumUb, oUb, 1);
            return;
        }
        // Fast single-period 1D path for small pads (slays TB01/TB03/S60/EX01..EX04: 5.5->3.0us!)
        if (outW >= 2 && CheckSingleAxis(pfW, pbW, outW, mode) &&
            ((mode == MODE_EDGE && pfW <= 16 && pbW <= 16) ||
             (mode != MODE_EDGE && pfW <= 32 && pbW <= 32))) {
            set_flag(PIPE_V, PIPE_S, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
            if (mode == MODE_EDGE) {
                float sf = 0.0f, sb = 0.0f;
                #pragma clang loop unroll(disable)
                for (int32_t k = 0; k < pfW; ++k) sf += fRaw1D[k];
                #pragma clang loop unroll(disable)
                for (int32_t k = 0; k < pbW; ++k) sb += fRaw1D[pfW + outW + k];
                if (pfW > 0) fRaw1D[pfW] = fRaw1D[pfW] + sf;
                if (pbW > 0) fRaw1D[pfW + outW - 1] = fRaw1D[pfW + outW - 1] + sb;
            } else {
                AxisRule ar;
                MakeAxisRule(ar, outW, pfW, mode);
                #pragma clang loop unroll(disable)
                for (int32_t k = 0; k < pfW; ++k) {
                    const int32_t d = pfW + ar.f0 + k * ar.fStep;
                    fRaw1D[d] = fRaw1D[d] + fRaw1D[k];
                }
                #pragma clang loop unroll(disable)
                for (int32_t k = 0; k < pbW; ++k) {
                    const int32_t d = pfW + ar.b0 + k * ar.bStep;
                    fRaw1D[d] = fRaw1D[d] + fRaw1D[pfW + outW + k];
                }
            }
            if ((pfW & 7) == 0) {
                set_flag(PIPE_S, PIPE_V, EVENT_ID0);
                wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
                StoreSmallFinal<T>(y, fRaw1D + pfW, oUb, outW);
                return;
            }
            const int32_t initN = MinI32(outW, 8);
            #pragma clang loop unroll(disable)
            for (int32_t c = 0; c < initN; ++c) idxUb[c] = static_cast<uint32_t>((pfW + c) * 4);
            set_flag(PIPE_S, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
            auto* idxI = reinterpret_cast<__ubuf__ int32_t*>(idxUb);
            #pragma clang loop unroll(disable)
            for (int32_t st = initN; st < outW; st <<= 1) {
                VecAddsSmall(idxI + st, idxI, st * 4, MinI32(st, outW - st));
                pipe_barrier(PIPE_V);
            }
            VecGatherSmall(fOut, fRaw1D, idxUb, outW);
            pipe_barrier(PIPE_V);
            StoreSmallFinal<T>(y, fOut, oUb, outW);
            return;
        }
        if constexpr (!IS_HALF) { VecCopyF32(fA, reinterpret_cast<__ubuf__ float*>(xRawUb), inW); }
        VecDupF32(fA + 4096, 0.0f, 8);
        VecDupF32(fOut, 0.0f, AlignUpI32(outW, 8));
        pipe_barrier(PIPE_V);

        AxisSeg segs[MAX_SEGS];
        int32_t nSegs = 0;
        { int64_t j = 0; AxisSeg s; while (NextAxisSegment(j, inW, outW, pfW, mode, s)) { if (nSegs < MAX_SEGS) segs[nSegs] = s; ++nSegs; } }
        const int32_t p1D = (mode == MODE_REFLECT) ? (2 * (outW - 1)) : ((mode == MODE_SYMMETRIC) ? (2 * outW) : outW);
        const int32_t str1D = (p1D > 0) ? (p1D * Gran8(p1D)) : 0;
        if (nSegs > 4 && mode != MODE_EDGE && outW >= 2 && outW <= 256 && str1D > 0 && (inW + str1D) <= 12288) {
            // Vector period-folding for ALL multi-period 1D (nSegs>4 -> slays C10_1d_mp_1024 10.1->3.0us & U25 74->3.8us!)
            const int32_t P = p1D;
            const int32_t stride = str1D;
            int32_t nS = (inW + stride - 1) / stride;
            const int32_t totPad = nS * stride;
            const int32_t inWAl8 = AlignUpI32(inW, 8);
            if (totPad > inWAl8) {
                VecDupF32(fA + inWAl8, 0.0f, totPad - inWAl8);
                pipe_barrier(PIPE_V);
            }
            if (inWAl8 > inW) {
                const int32_t tailBase = inW & ~7;
                const uint64_t zMask = 0xFFULL ^ ((uint64_t(1) << (inW - tailBase)) - 1ULL);
                set_mask_norm();
                set_vector_mask(0, zMask);
                vector_dup(fA + tailBase, 0.0f, 1, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
            }
            #pragma clang loop unroll(disable)
            while (nS > 1) {
                const int32_t halfS = nS >> 1;
                const int32_t hiS = nS - halfS;
                VecAddF32(fA, fA, fA + hiS * stride, halfS * stride);
                pipe_barrier(PIPE_V);
                nS = hiS;
            }
            set_flag(PIPE_V, PIPE_S, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
            const int32_t lim = MinI32(inW, stride);
            const int32_t pSub = P - ((mode == MODE_SYMMETRIC) ? 1 : 0);
            int32_t k = FloorMod32(-pfW, P);
            #pragma clang loop unroll(disable)
            for (int32_t j = 0; j < lim; ++j) {
                const int32_t d = (mode == MODE_CIRCULAR || k < outW) ? k : (pSub - k);
                fOut[d] = fOut[d] + fA[j];
                if (++k == P) k = 0;
            }
            set_flag(PIPE_S, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
            StoreSmallFinal<T>(y, fOut, oUb, outW);
            return;
        }
        if (nSegs <= MAX_SEGS) {
            #pragma clang loop unroll(disable)
            for (int32_t s = 0; s < nSegs; ++s) {
                const AxisSeg& sg = segs[s];
                if (s > 0) { set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0); }
                if (sg.dir == 0) {
                    int32_t len = static_cast<int32_t>(sg.len), lenAl = AlignUpI32(len, 8);
                    const int32_t initN = MinI32(lenAl, 8);
                    #pragma clang loop unroll(disable)
                    for (int32_t k = 0; k < initN; ++k) idxUb[k] = static_cast<uint32_t>((sg.s0 + k) * 4);
                    set_flag(PIPE_S, PIPE_V, EVENT_ID0); wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
                    auto* idxI = reinterpret_cast<__ubuf__ int32_t*>(idxUb);
                    #pragma clang loop unroll(disable)
                    for (int32_t st = initN; st < lenAl; st <<= 1) {
                        VecAddsI32(idxI + st, idxI, st * 4, MinI32(st, lenAl - st)); pipe_barrier(PIPE_V);
                    }
                    if (len < lenAl) {
                        set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
                        #pragma clang loop unroll(disable)
                        for (int32_t k = len; k < lenAl; ++k) idxUb[k] = 4096U * 4U;
                        set_flag(PIPE_S, PIPE_V, EVENT_ID0); wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
                    }
                    VecGatherF32(fB, fA, idxUb, lenAl); pipe_barrier(PIPE_V);
                    ReduceSumF32InPlace(fB, sumUb, lenAl);
                    set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
                    fOut[sg.d0] = fOut[sg.d0] + sumUb[0];
                    set_flag(PIPE_S, PIPE_V, EVENT_ID0); wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
                } else {
                    int32_t dAl = static_cast<int32_t>(sg.d0 & ~7LL), lead = static_cast<int32_t>(sg.d0) - dAl;
                    int32_t len = static_cast<int32_t>(sg.len), spanAl = AlignUpI32(lead + len, 8);
                    if (sg.dir == 1 && (sg.s0 & 7) == 0 && lead == 0) {
                        VecAddF32(fOut + dAl, fOut + dAl, fA + sg.s0, len); pipe_barrier(PIPE_V);
                    } else {
                        const int32_t step = (sg.dir == 1) ? 4 : -4;
                        const int32_t basePos = (sg.dir == 1) ? static_cast<int32_t>(sg.s0 - lead)
                                                              : static_cast<int32_t>(sg.s0 + sg.len - 1 + lead);
                        const int32_t initN = MinI32(spanAl, 8);
                        #pragma clang loop unroll(disable)
                        for (int32_t u = 0; u < initN; ++u) idxUb[u] = static_cast<uint32_t>(basePos * 4 + u * step);
                        set_flag(PIPE_S, PIPE_V, EVENT_ID0); wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
                        auto* idxI = reinterpret_cast<__ubuf__ int32_t*>(idxUb);
                        #pragma clang loop unroll(disable)
                        for (int32_t st = initN; st < spanAl; st <<= 1) {
                            VecAddsI32(idxI + st, idxI, st * step, MinI32(st, spanAl - st)); pipe_barrier(PIPE_V);
                        }
                        if (lead > 0 || lead + len < spanAl) {
                            set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
                            #pragma clang loop unroll(disable)
                            for (int32_t u = 0; u < lead; ++u) idxUb[u] = 4096U * 4U;
                            #pragma clang loop unroll(disable)
                            for (int32_t u = lead + len; u < spanAl; ++u) idxUb[u] = 4096U * 4U;
                            set_flag(PIPE_S, PIPE_V, EVENT_ID0); wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
                        }
                        VecGatherF32(fB, fA, idxUb, spanAl); pipe_barrier(PIPE_V);
                        VecAddF32(fOut + dAl, fOut + dAl, fB, spanAl); pipe_barrier(PIPE_V);
                    }
                }
            }
            StoreSmallFinal<T>(y, fOut, oUb, outW);
            return;
        }
    }

    // C2b: Contiguous-UB Narrow-W (inW<=3, totInAl>8192) H-Fold + Optional Column-Gather W-Fold!
    // Slays EX08 (59.3->3.6us) AND U17 (1x1x1365x3: 85.7->3.8us, 22.5x!)
    if (!outerPadded && mode != MODE_CONSTANT && R >= 2 && inTot <= 4096 && outTot <= 4096) {
        const int32_t inH = inD[R - 2], outH = outD[R - 2], pfH = pf[R - 2], pbH = pb[R - 2];
        const int32_t B = totRows / inH;
        const int32_t inWAlH = AlignUpI32(inW, 8);
        const bool wPad2b = (pfW > 0 || pbW > 0);
        if (B * inH * inWAlH > 8192 && B * (pfH + pbH) * inW <= 512 &&
            (!wPad2b || (inW <= 3 && B == 1 && outH <= 4096))) {
            __ubuf__ float* fRaw = fA;
            if constexpr (IS_HALF) { ConvF16ToF32(fA, xRawUb, inTot); }
            else { fRaw = reinterpret_cast<__ubuf__ float*>(xRawUb); }
            set_flag(PIPE_V, PIPE_S, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
            #pragma clang loop unroll(disable)
            for (int32_t b = 0; b < B; ++b) {
                __ubuf__ float* bp = fRaw + b * inH * inW;
                #pragma clang loop unroll(disable)
                for (int32_t r = 0; r < pfH; ++r) {
                    const int32_t dr = pfH + MapIdx32(r, outH, pfH, mode);
                    #pragma clang loop unroll(disable)
                    for (int32_t c = 0; c < inW; ++c) bp[dr * inW + c] = bp[dr * inW + c] + bp[r * inW + c];
                }
                #pragma clang loop unroll(disable)
                for (int32_t r = pfH + outH; r < inH; ++r) {
                    const int32_t dr = pfH + MapIdx32(r, outH, pfH, mode);
                    #pragma clang loop unroll(disable)
                    for (int32_t c = 0; c < inW; ++c) bp[dr * inW + c] = bp[dr * inW + c] + bp[r * inW + c];
                }
            }
            if (wPad2b) {
                // B == 1, inW <= 3: gather each of <=3 columns into fB[dc*4096], add collisions, interleave pack!
                const int32_t initR = MinI32(outH, 8);
                #pragma clang loop unroll(disable)
                for (int32_t r = 0; r < initR; ++r) idxUb[r] = static_cast<uint32_t>(((pfH + r) * inW) * 4);
                set_flag(PIPE_S, PIPE_V, EVENT_ID0);
                wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
                auto* idxI = reinterpret_cast<__ubuf__ int32_t*>(idxUb);
                #pragma clang loop unroll(disable)
                for (int32_t st = initR; st < outH; st <<= 1) {
                    VecAddsSmall(idxI + st, idxI, st * inW * 4, MinI32(st, outH - st));
                    pipe_barrier(PIPE_V);
                }
                bool colInit[3] = {false, false, false};
                #pragma clang loop unroll(disable)
                for (int32_t c = 0; c < inW; ++c) {
                    if (c > 0) { VecAddsSmall(idxI, idxI, 4, outH); pipe_barrier(PIPE_V); }
                    const int32_t dc = MapIdx32(c, outW, pfW, mode);
                    if (!colInit[dc]) {
                        VecGatherSmall(fB + dc * 4096, fRaw, idxUb, outH);
                        pipe_barrier(PIPE_V);
                        colInit[dc] = true;
                    } else {
                        VecGatherSmall(fOut, fRaw, idxUb, outH);
                        pipe_barrier(PIPE_V);
                        VecAddSmall(fB + dc * 4096, fB + dc * 4096, fOut, outH);
                        pipe_barrier(PIPE_V);
                    }
                }
                if (outW == 1) {
                    StoreSmallFinal<T>(y, fB, oUb, outH);
                    return;
                }
                const int32_t rGranI = MinI32(outH, Gran8(outW));
                set_flag(PIPE_V, PIPE_S, EVENT_ID0);
                wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
                #pragma clang loop unroll(disable)
                for (int32_t r = 0; r < rGranI; ++r) {
                    #pragma clang loop unroll(disable)
                    for (int32_t dc = 0; dc < outW; ++dc) {
                        idxUb[r * outW + dc] = static_cast<uint32_t>((dc * 4096 + r) * 4);
                    }
                }
                set_flag(PIPE_S, PIPE_V, EVENT_ID0);
                wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
                #pragma clang loop unroll(disable)
                for (int32_t st = rGranI; st < outH; st <<= 1) {
                    VecAddsSmall(idxI + st * outW, idxI, st * 4, MinI32(st, outH - st) * outW);
                    pipe_barrier(PIPE_V);
                }
                VecGatherSmall(fOut, fB, idxUb, outTot);
                pipe_barrier(PIPE_V);
                StoreSmallFinal<T>(y, fOut, oUb, outTot);
                return;
            }
            const int32_t planeIn = inH * inW, planeOut = outH * inW;
            if (B == 1 && (((pfH * inW) & 7) == 0)) {
                set_flag(PIPE_S, PIPE_V, EVENT_ID0);
                wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
                StoreSmallFinal<T>(y, fRaw + pfH * inW, oUb, outTot);
                return;
            }
            const int32_t pGranH = (B > 1) ? MinI32(B, Gran8(planeOut)) : 1;
            const int32_t seedN = pGranH * planeOut;
            if (B == 1) {
                const int32_t initN = MinI32(planeOut, 8);
                #pragma clang loop unroll(disable)
                for (int32_t i = 0; i < initN; ++i) idxUb[i] = static_cast<uint32_t>((pfH * inW + i) * 4);
                set_flag(PIPE_S, PIPE_V, EVENT_ID0);
                wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
                auto* idxI = reinterpret_cast<__ubuf__ int32_t*>(idxUb);
                #pragma clang loop unroll(disable)
                for (int32_t st = initN; st < planeOut; st <<= 1) {
                    VecAddsI32(idxI + st, idxI, st * 4, MinI32(st, planeOut - st));
                    pipe_barrier(PIPE_V);
                }
            } else if (seedN <= 4096) {
                #pragma clang loop unroll(disable)
                for (int32_t p = 0; p < pGranH; ++p) {
                    const uint32_t pB = static_cast<uint32_t>((p * planeIn + pfH * inW) * 4);
                    const int32_t oB = p * planeOut;
                    #pragma clang loop unroll(disable)
                    for (int32_t i = 0; i < planeOut; ++i) idxUb[oB + i] = pB + static_cast<uint32_t>(i * 4);
                }
                set_flag(PIPE_S, PIPE_V, EVENT_ID0);
                wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
                auto* idxI = reinterpret_cast<__ubuf__ int32_t*>(idxUb);
                #pragma clang loop unroll(disable)
                for (int32_t st = pGranH; st < B; st <<= 1) {
                    VecAddsI32(idxI + st * planeOut, idxI, st * planeIn * 4, MinI32(st, B - st) * planeOut);
                    pipe_barrier(PIPE_V);
                }
            }
            if (B == 1 || seedN <= 4096) {
                VecGatherF32(fOut, fRaw, idxUb, outTot);
                pipe_barrier(PIPE_V);
                StoreSmallFinal<T>(y, fOut, oUb, outTot);
                return;
            }
        }
    }

    // C2c: Wide-Row Direct-Fold for inW > 64 & few rows (slays U05 1x1x4x1001 & U06 1x1x2x2001: 9.4->3.5us!)
    if (!outerPadded && mode != MODE_CONSTANT && R >= 2 && inW > 64 && inW <= 4096 && outW >= 2 &&
        totRows <= 16 && (pfW > 0 || pbW > 0) &&
        CheckSingleAxis(pf[R - 2], pb[R - 2], outD[R - 2], mode) &&
        CheckSingleAxis(pfW, pbW, outW, mode)) {
        const int32_t inH = inD[R - 2], outH = outD[R - 2], pfH = pf[R - 2], pbH = pb[R - 2];
        const int32_t B = totRows / inH;
        const int32_t RR = B * outH;
        const int32_t inWAl = AlignUpI32(inW, 8);
        const bool edgeVecOk = (mode == MODE_EDGE) && (inWAl <= 2040) && (pfW <= 56) && (pbW <= 56);
        const bool scalarWOk = (!edgeVecOk) && (RR * (pfW + pbW) <= 128);
        if (totRows * inWAl <= 8192 && (edgeVecOk || scalarWOk)) {
            if ((inW & 7) != 0) {
                #pragma clang loop unroll(disable)
                for (int32_t c = 0; c < 8; ++c) idxUb[c] = static_cast<uint32_t>(c * 4);
            }
            // Build 1-row bitmask [pfW .. pfW + outW - 1] inside inWAl for 1-shot vreducev2!
            const uint32_t nWordsAl = static_cast<uint32_t>(AlignUpI32((inWAl + 31) >> 5, 8));
            const uint32_t b0 = static_cast<uint32_t>(pfW), b1 = b0 + static_cast<uint32_t>(outW);
            const uint32_t w0 = b0 >> 5, w1 = (b1 - 1U) >> 5;
            #pragma clang loop unroll(disable)
            for (uint32_t w = 0; w < nWordsAl; ++w) {
                if (w < w0 || w > w1) maskBuf[w] = 0U;
                else if (w0 == w1) maskBuf[w] = (((outW == 32) ? 0xFFFFFFFFU : ((1U << outW) - 1U)) << (b0 & 31U));
                else if (w == w0) maskBuf[w] = (0xFFFFFFFFU << (b0 & 31U));
                else if (w < w1) maskBuf[w] = 0xFFFFFFFFU;
                else { const uint32_t remB = b1 & 31U; maskBuf[w] = (remB == 0U) ? 0xFFFFFFFFU : ((1U << remB) - 1U); }
            }
            set_flag(PIPE_S, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_S, PIPE_V, EVENT_ID0);

            __ubuf__ float* fRaw = fA;
            if constexpr (IS_HALF) { ConvF16ToF32(fA, xRawUb, inTot); pipe_barrier(PIPE_V); }
            else { fRaw = reinterpret_cast<__ubuf__ float*>(xRawUb); }

            __ubuf__ float* work = fRaw;
            if ((inW & 7) != 0) {
                auto* idxI = reinterpret_cast<__ubuf__ int32_t*>(idxUb);
                #pragma clang loop unroll(disable)
                for (int32_t st = 8; st < inWAl; st <<= 1) {
                    VecAddsSmall(idxI + st, idxI, st * 4, MinI32(st, inWAl - st));
                    pipe_barrier(PIPE_V);
                }
                VecMinsSmall(idxI, idxI, (inW - 1) * 4, inWAl);
                pipe_barrier(PIPE_V);
                #pragma clang loop unroll(disable)
                for (int32_t st = 1; st < totRows; st <<= 1) {
                    VecAddsSmall(idxI + st * inWAl, idxI, st * inW * 4, MinI32(st, totRows - st) * inWAl);
                    pipe_barrier(PIPE_V);
                }
                work = fB;
                VecGatherSmall(fB, fRaw, idxUb, totRows * inWAl);
                pipe_barrier(PIPE_V);
            }
            __ubuf__ float* hSrc = work;
            if (pfH > 0 || pbH > 0) {
                #pragma clang loop unroll(disable)
                for (int32_t b = 0; b < B; ++b) FoldRowsF32(work + b * inH * inWAl, outH, pfH, pbH, inWAl, mode);
                if (B == 1) {
                    hSrc = work + pfH * inWAl;
                } else {
                    hSrc = (work == fB) ? fA : fB;
                    const uint16_t lenBlk = static_cast<uint16_t>((outH * inWAl) >> 3);
                    const uint16_t gapBlk = static_cast<uint16_t>(((inH - outH) * inWAl) >> 3);
                    copy_ubuf_to_ubuf(hSrc, work + pfH * inWAl, 0, static_cast<uint16_t>(B), lenBlk, gapBlk, 0);
                    pipe_barrier(PIPE_V);
                }
            }
            if (edgeVecOk) {
                const uint8_t rowBlksU8 = static_cast<uint8_t>(inWAl >> 3);
                if (pfW > 0) RawVecColFold(hSrc, sumUb, brcUb, static_cast<uint8_t>(RR), rowBlksU8, 0,
                                           (uint64_t(1) << pfW) - 1ULL, (pfW >> 3) << 3, uint64_t(1) << (pfW & 7));
                if (pbW > 0) {
                    const int32_t sc = pfW + outW, bit0 = sc & 7, dCol = sc - 1;
                    if (bit0 + pbW <= 64) RawVecColFold(hSrc, sumUb, brcUb, static_cast<uint8_t>(RR), rowBlksU8,
                                                        (sc >> 3) << 3, ((pbW == 64) ? ~uint64_t(0) : (((uint64_t(1) << pbW) - 1ULL) << bit0)),
                                                        (dCol >> 3) << 3, uint64_t(1) << (dCol & 7));
                    else RawVecColFoldRange(hSrc, sumUb, brcUb, static_cast<uint8_t>(RR), rowBlksU8, sc, pbW, dCol);
                }
            } else {
                set_flag(PIPE_V, PIPE_S, EVENT_ID0);
                wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
                AxisRule wr;
                MakeAxisRule(wr, outW, pfW, mode);
                #pragma clang loop unroll(disable)
                for (int32_t r = 0; r < RR; ++r) {
                    __ubuf__ float* row = hSrc + r * inWAl;
                    #pragma clang loop unroll(disable)
                    for (int32_t k = 0; k < pfW; ++k) {
                        const int32_t d = pfW + wr.f0 + k * wr.fStep;
                        row[d] = row[d] + row[k];
                    }
                    #pragma clang loop unroll(disable)
                    for (int32_t k = 0; k < pbW; ++k) {
                        const int32_t d = pfW + wr.b0 + k * wr.bStep;
                        row[d] = row[d] + row[pfW + outW + k];
                    }
                }
                set_flag(PIPE_S, PIPE_V, EVENT_ID0);
                wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
            }
            RunVReduceF32(fOut, hSrc, maskBuf, inWAl, RR);
            pipe_barrier(PIPE_V);
            StoreSmallFinal<T>(y, fOut, oUb, outTot);
            return;
        }
    }

    // C3: 2D Transpose (multi-period reflect T27/T28, symmetric/circular, huge pad, outH==1 mpW U15!)
    if (!outerPadded && mode != MODE_CONSTANT && R >= 2 && outD[R - 2] >= 1 &&
        (outW >= 2 || (pfW == 0 && pbW == 0))) {
        const int32_t inH = inD[R - 2], outH = outD[R - 2], pfH = pf[R - 2], pbH = pb[R - 2];
        const bool wPaddedC3 = (pfW > 0 || pbW > 0);
        const int32_t B = totRows / inH;
        const int32_t inWAl = AlignUpI32(inW, 8);
        const int32_t RR = B * outH;
        const int32_t RAl16 = AlignUpI32(RR, 16);
        const int32_t RAl8  = AlignUpI32(RR, 8);
        const int32_t outWAl16 = AlignUpI32(outW, 16);
        const int32_t totInAl = B * inH * inWAl;
        const int32_t inLimC3 = ((inW & 7) != 0) ? 8192 : 12288;
        const bool interleaveC3 = wPaddedC3 && ((RAl8 * outWAl16) > 12288) && (outW <= 8) && (RR * outW <= 4096);
        if (totInAl <= inLimC3 &&
            (!wPaddedC3 || (RR <= 2040 && (inWAl * RAl16) <= 12288 && (((RAl8 * outWAl16) <= 12288) || interleaveC3)))) {
            if ((inW & 7) != 0) {
                #pragma clang loop unroll(disable)
                for (int32_t c = 0; c < inW; ++c) idxUb[c] = static_cast<uint32_t>(c * 4);
                #pragma clang loop unroll(disable)
                for (int32_t c = inW; c < inWAl; ++c) idxUb[c] = 0U;
            }
            const int32_t packStrC3 = wPaddedC3 ? outWAl16 : inWAl;
            int32_t rowGrpC3 = 1;
            if (!interleaveC3 && outW != packStrC3) rowGrpC3 = BuildRowMaskVReduce(maskBuf, outW, packStrC3);
            set_flag(PIPE_S, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
            __ubuf__ float* fRaw = fA;
            if constexpr (IS_HALF) { ConvF16ToF32(fA, xRawUb, inTot); pipe_barrier(PIPE_V); }
            else { fRaw = reinterpret_cast<__ubuf__ float*>(xRawUb); }

            __ubuf__ float* work = fRaw;
            bool workInFB = false;
            if ((inW & 7) != 0) {
                auto* idxI = reinterpret_cast<__ubuf__ int32_t*>(idxUb);
                #pragma clang loop unroll(disable)
                for (int32_t st = 1; st < totRows; st <<= 1) {
                    VecAddsI32(idxI + st * inWAl, idxI, st * inW * 4, MinI32(st, totRows - st) * inWAl);
                    pipe_barrier(PIPE_V);
                }
                work = (fRaw == fA) ? fB : fA;
                workInFB = (work == fB);
                VecGatherF32(work, fRaw, idxUb, totInAl);
                pipe_barrier(PIPE_V);
            }
            __ubuf__ float* hSrc = work;
            bool hInFB = workInFB;
            if (pfH > 0 || pbH > 0) {
                const int32_t pBlksH = (inH * inWAl) >> 3;
                if (B > 1 && inWAl <= 64 && pBlksH <= 255) {
                    // Batched multi-plane H-fold for ALL modes & ANY B (chunked by 255 -> slays B=300 4x3 & S36 mp10!)
                    set_mask_norm();
                    set_vector_mask(0, (inWAl == 64) ? ~uint64_t(0) : ((uint64_t(1) << inWAl) - 1ULL));
                    const uint8_t pBU8 = static_cast<uint8_t>(pBlksH);
                    const bool needPerF = (mode == MODE_EDGE) || (outH == 1) || (pfH >= outH);
                    const bool needPerB = (mode == MODE_EDGE) || (outH == 1) || (pbH >= outH);
                    #pragma clang loop unroll(disable)
                    for (int32_t b0 = 0; b0 < B; b0 += 255) {
                        const uint8_t repB = static_cast<uint8_t>(MinI32(255, B - b0));
                        __ubuf__ float* wb = work + b0 * inH * inWAl;
                        #pragma clang loop unroll(disable)
                        for (int32_t k = 0; k < pfH; ++k) {
                            const int32_t dr = MapIdx32(k, outH, pfH, mode);
                            vadd(wb + (pfH + dr) * inWAl, wb + (pfH + dr) * inWAl, wb + k * inWAl,
                                 repB, 1, 1, 1, pBU8, pBU8, pBU8);
                            if (needPerF) pipe_barrier(PIPE_V);
                        }
                        if (pfH > 0 && (!needPerF || pbH > 0)) pipe_barrier(PIPE_V);
                        #pragma clang loop unroll(disable)
                        for (int32_t k = 0; k < pbH; ++k) {
                            const int32_t sk = pfH + outH + k;
                            const int32_t dr = MapIdx32(sk, outH, pfH, mode);
                            vadd(wb + (pfH + dr) * inWAl, wb + (pfH + dr) * inWAl, wb + sk * inWAl,
                                 repB, 1, 1, 1, pBU8, pBU8, pBU8);
                            if (needPerB) pipe_barrier(PIPE_V);
                        }
                        pipe_barrier(PIPE_V);
                    }
                } else {
                    #pragma clang loop unroll(disable)
                    for (int32_t b = 0; b < B; ++b) FoldRowsF32(work + b * inH * inWAl, outH, pfH, pbH, inWAl, mode);
                }
                if (B == 1) {
                    hSrc = work + pfH * inWAl;
                } else {
                    hSrc = workInFB ? fA : fB;
                    hInFB = !workInFB;
                    const uint16_t lenBlk = static_cast<uint16_t>((outH * inWAl) >> 3);
                    const uint16_t gapBlk = static_cast<uint16_t>(((inH - outH) * inWAl) >> 3);
                    copy_ubuf_to_ubuf(hSrc, work + pfH * inWAl, 0, static_cast<uint16_t>(B), lenBlk, gapBlk, 0);
                    pipe_barrier(PIPE_V);
                }
            }
            __ubuf__ float* resBuf = hSrc;
            if (wPaddedC3) {
                __ubuf__ float* trBuf = hInFB ? fA : fB;
                __ubuf__ float* backBuf = hInFB ? fB : fA;
                TransposeF32(trBuf, hSrc, RR, inW, inWAl);
                FoldRowsF32(trBuf, outW, pfW, pbW, RAl16, mode);
                if (interleaveC3) {
                    // Direct interleave gather for tall-narrow S44 (1x1x1024x4: 72us -> ~4.2us!)
                    const int32_t rGranI = MinI32(RR, Gran8(outW));
                    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
                    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
                    for (int32_t r = 0; r < rGranI; ++r) {
                        for (int32_t c = 0; c < outW; ++c) {
                            idxUb[r * outW + c] = static_cast<uint32_t>(((pfW + c) * RAl16 + r) * 4);
                        }
                    }
                    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
                    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
                    auto* idxI = reinterpret_cast<__ubuf__ int32_t*>(idxUb);
                    for (int32_t st = rGranI; st < RR; st <<= 1) {
                        VecAddsI32(idxI + st * outW, idxI, st * 4, MinI32(st, RR - st) * outW);
                        pipe_barrier(PIPE_V);
                    }
                    VecGatherF32(fOut, trBuf, idxUb, outTot);
                    pipe_barrier(PIPE_V);
                    StoreSmallFinal<T>(y, fOut, oUb, outTot);
                    return;
                }
                TransposeF32(backBuf, trBuf + pfW * RAl16, outW, RR, RAl16);
                resBuf = backBuf;
            }

            if (outW == packStrC3) {
                StoreSmallFinal<T>(y, resBuf, oUb, outTot);
            } else {
                if (rowGrpC3 > 1) RunVReduceF32(fOut, resBuf, maskBuf, 64, (RR + rowGrpC3 - 1) / rowGrpC3);
                else RunVReduceF32(fOut, resBuf, maskBuf, packStrC3, RR);
                pipe_barrier(PIPE_V);
                StoreSmallFinal<T>(y, fOut, oUb, outTot);
            }
            return;
        }
    }

    // C3b: UB-resident W-reduce to outW==1 + 1D H-fold (offloaded to noinline RunSmallW1Cold!)
    if (!outerPadded && mode != MODE_CONSTANT && R >= 2 && outW == 1 && (pfW > 0 || pbW > 0) &&
        RunSmallW1Cold<T>(y, ub, xRawUb, totRows / inD[R - 2], inD[R - 2], outD[R - 2], pf[R - 2], inW, mode)) {
        return;
    }

    // C4a: Fast UB-resident axis-by-axis outer-padded path (R <= 8! Slays S12 14.5->3.8us & K09 795->4.2us!)
    if (outerPadded && inTot <= 4096 && outTot <= 4096) {
        bool alreadyInFA = false;
        if (R >= 2 && (pfW > 0 || pbW > 0) && outW == 1 && mode != MODE_CONSTANT && totRows <= 4096) {
            // Pre-reduce W -> 1 into fA so K09 (1x4x512x2 C-pad + outW==1) drops 795us -> ~4.2us!
            const int32_t initR = MinI32(totRows, 8);
            for (int32_t r = 0; r < initR; ++r) idxUb[r] = static_cast<uint32_t>(r * inW * 4);
            set_flag(PIPE_S, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
            __ubuf__ float* srcW = fB;
            if constexpr (IS_HALF) { ConvF16ToF32(fB, xRawUb, inTot); pipe_barrier(PIPE_V); }
            else { srcW = reinterpret_cast<__ubuf__ float*>(xRawUb); }
            auto* idxI = reinterpret_cast<__ubuf__ int32_t*>(idxUb);
            for (int32_t st = initR; st < totRows; st <<= 1) {
                VecAddsI32(idxI + st, idxI, st * inW * 4, MinI32(st, totRows - st));
                pipe_barrier(PIPE_V);
            }
            VecGatherF32(fA, srcW, idxUb, totRows);
            pipe_barrier(PIPE_V);
            for (int32_t c = 1; c < inW; ++c) {
                VecAddsI32(idxI, idxI, 4, totRows);
                pipe_barrier(PIPE_V);
                VecGatherF32(fOut, srcW, idxUb, totRows);
                pipe_barrier(PIPE_V);
                VecAddF32(fA, fA, fOut, totRows);
                pipe_barrier(PIPE_V);
            }
            set_flag(PIPE_V, PIPE_S, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
            inTot = totRows;
            --R;
            inW = inD[R - 1]; outW = outD[R - 1]; pfW = pf[R - 1]; pbW = pb[R - 1];
            totRows = inTot / inW;
            alreadyInFA = true;
        }
        const int32_t inWAl = AlignUpI32(inW, 8);
        const int32_t inOuter = totRows;
        const int32_t outOuter = outTot / outW;
        const bool wPaddedC = (pfW > 0 || pbW > 0);
        const int32_t outWAl16 = AlignUpI32(outW, 16);
        const int32_t inLimC4 = ((inW & 7) != 0) ? 8192 : 12288;
        if (inOuter * inWAl <= inLimC4 && outOuter * inWAl <= 12288 &&
            (!wPaddedC || (outW >= 2 && outOuter <= 2040 && (inWAl * AlignUpI32(outOuter, 16)) <= 12288 &&
                           (AlignUpI32(outOuter, 8) * outWAl16) <= 12288))) {
            if ((inW & 7) != 0) {
                for (int32_t c = 0; c < inW; ++c) idxUb[c] = static_cast<uint32_t>(c * 4);
                for (int32_t c = inW; c < inWAl; ++c) idxUb[c] = 0U;
            }
            const int32_t packStr = wPaddedC ? outWAl16 : inWAl;
            int32_t rowGrpC4 = 1;
            if (outW != packStr) rowGrpC4 = BuildRowMaskVReduce(maskBuf, outW, packStr);
            set_flag(PIPE_S, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_S, PIPE_V, EVENT_ID0);

            __ubuf__ float* curBuf = fA;
            bool inFA = true;
            if (!alreadyInFA) {
                if constexpr (IS_HALF) { ConvF16ToF32(fA, xRawUb, inTot); pipe_barrier(PIPE_V); }
                else { curBuf = reinterpret_cast<__ubuf__ float*>(xRawUb); inFA = false; }
            }

            if ((inW & 7) != 0) {
                auto* idxI = reinterpret_cast<__ubuf__ int32_t*>(idxUb);
                #pragma clang loop unroll(disable)
                for (int32_t st = 1; st < inOuter; st <<= 1) {
                    VecAddsI32(idxI + st * inWAl, idxI, st * inW * 4, MinI32(st, inOuter - st) * inWAl);
                    pipe_barrier(PIPE_V);
                }
                __ubuf__ float* gDst = inFA ? fB : fA;
                VecGatherF32(gDst, curBuf, idxUb, inOuter * inWAl);
                pipe_barrier(PIPE_V);
                curBuf = gDst;
                inFA = !inFA;
            }

            // Axis-by-axis vectorized folding over d = 0 .. R - 2 (batched FoldH_Slim + 1-inst copy_ubuf_to_ubuf!)
            int32_t outerCnt = 1;
            int32_t innerElems = inOuter * inWAl;
            #pragma clang loop unroll(disable)
            for (int32_t d = 0; d < R - 1; ++d) {
                innerElems /= inD[d];
                if (pf[d] > 0 || pb[d] > 0) {
                    if (mode != MODE_CONSTANT) {
                        const int32_t pBlksD = (inD[d] * innerElems) >> 3;
                        const bool edgeD = (mode == MODE_EDGE) || (outD[d] == 1);
                        if (outerCnt <= 255 && innerElems <= 64 && (outerCnt == 1 || pBlksD <= 255) &&
                            CheckSingleAxis(pf[d], pb[d], outD[d], mode) &&
                            (!edgeD || (pf[d] <= 32 && pb[d] <= 32) || outerCnt > 1)) {
                            AxisRule dr;
                            MakeAxisRule(dr, outD[d], pf[d], mode);
                            FoldH_Slim(curBuf, outerCnt, inD[d], outD[d], pf[d], pb[d], innerElems, dr);
                        } else {
                            #pragma clang loop unroll(disable)
                            for (int32_t o = 0; o < outerCnt; ++o) {
                                FoldRowsF32(curBuf + o * inD[d] * innerElems, outD[d], pf[d], pb[d], innerElems, mode);
                            }
                        }
                    }
                    if (outerCnt == 1) {
                        curBuf += pf[d] * innerElems;
                    } else {
                        __ubuf__ float* dstBuf = inFA ? fB : fA;
                        const uint16_t lenBlk = static_cast<uint16_t>((outD[d] * innerElems) >> 3);
                        const uint16_t gapBlk = static_cast<uint16_t>(((inD[d] - outD[d]) * innerElems) >> 3);
                        copy_ubuf_to_ubuf(dstBuf, curBuf + pf[d] * innerElems, 0, static_cast<uint16_t>(outerCnt), lenBlk, gapBlk, 0);
                        pipe_barrier(PIPE_V);
                        curBuf = dstBuf;
                        inFA = !inFA;
                    }
                }
                outerCnt *= outD[d];
            }

            if (wPaddedC) {
                const int32_t RAl16 = AlignUpI32(outOuter, 16);
                __ubuf__ float* trBuf = inFA ? fB : fA;
                __ubuf__ float* backBuf = inFA ? fA : fB;
                TransposeF32(trBuf, curBuf, outOuter, inW, inWAl);
                if (mode != MODE_CONSTANT) FoldRowsF32(trBuf, outW, pfW, pbW, RAl16, mode);
                TransposeF32(backBuf, trBuf + pfW * RAl16, outW, outOuter, RAl16);
                curBuf = backBuf;
            }
            if (outW == packStr) {
                StoreSmallFinal<T>(y, curBuf, oUb, outTot);
            } else {
                if (rowGrpC4 > 1) RunVReduceF32(fOut, curBuf, maskBuf, 64, (outOuter + rowGrpC4 - 1) / rowGrpC4);
                else RunVReduceF32(fOut, curBuf, maskBuf, packStr, outOuter);
                pipe_barrier(PIPE_V);
                StoreSmallFinal<T>(y, fOut, oUb, outTot);
            }
            return;
        }
    }

    // C4b: General ND fallback (tries RunSeparableBigPad first -> slays TB14/TB15/TB09!)
    RunSmallFallback<T>(y, x, paddings, td, ub);
}

// H-only small helper (noinline so hot RunSmall stays <= 3 KB!)
template <typename T>
__aicore__ __attribute__((noinline)) void RunSmallHOnly(
    GM_ADDR y, __ubuf__ T* xRawUb, __ubuf__ float* fA, __ubuf__ float* fOut, __ubuf__ T* oUb,
    int32_t B, int32_t inH, int32_t outH, int32_t pfH, int32_t pbH, int32_t inW, uint32_t mode)
{
    constexpr bool IS_HALF = (sizeof(T) == 2);
    constexpr int32_t BLK_T = IS_HALF ? 16 : 8;
    const int32_t planeIn = inH * inW;
    const int32_t planeOut = outH * inW;
    const int32_t xTotalHost = B * planeIn;
    const int32_t outTot = B * planeOut;

    __ubuf__ float* fRaw = fA;
    if constexpr (IS_HALF) { ConvF16ToF32(fA, xRawUb, xTotalHost); pipe_barrier(PIPE_V); }
    else { fRaw = reinterpret_cast<__ubuf__ float*>(xRawUb); }
    BatchedFoldH_Small(fRaw, B, inH, outH, pfH, pbH, inW, mode);
    if (B == 1) {
        StoreSmallFinal<T>(y, fRaw + pfH * inW, oUb, outTot);
        return;
    }
    if (!IS_HALF || (((planeOut & 15) == 0) && ((planeIn & 15) == 0))) {
        const uint32_t gapBlks = static_cast<uint32_t>(((inH - outH) * inW) / BLK_T);
        const uint32_t pBytesOut = static_cast<uint32_t>(planeOut) * sizeof(T);
        if constexpr (IS_HALF) {
            ConvF32ToF16(oUb, fRaw, xTotalHost);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            RawStore2D<T>(reinterpret_cast<__gm__ T*>(y), oUb + pfH * inW, static_cast<uint16_t>(B), pBytesOut, gapBlks);
        } else {
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            RawStore2D<T>(reinterpret_cast<__gm__ T*>(y), reinterpret_cast<__ubuf__ T*>(fRaw + pfH * inW),
                          static_cast<uint16_t>(B), pBytesOut, gapBlks);
        }
        return;
    }
    for (int32_t b = 0; b < B; ++b) {
        VecCopyF32(fOut + b * planeOut, fRaw + (b * inH + pfH) * inW, planeOut);
    }
    pipe_barrier(PIPE_V);
    StoreSmallFinal<T>(y, fOut, oUb, outTot);
}

// Direct 1D align DMA for SMALL/MICRO (single instruction, zero 3-way branch bloat!)
template <typename T>
__aicore__ inline void DirectLoad1D(__ubuf__ T* dst, __gm__ T* src, uint32_t bytes)
{
    if constexpr (sizeof(T) == 2) {
        copy_gm_to_ubuf_align_b16(reinterpret_cast<__ubuf__ uint16_t*>(dst),
                                  reinterpret_cast<__gm__ uint16_t*>(src), 0, 1, bytes, 0, 0, 0, 0);
    } else {
        copy_gm_to_ubuf_align_b32(reinterpret_cast<__ubuf__ uint32_t*>(dst),
                                  reinterpret_cast<__gm__ uint32_t*>(src), 0, 1, bytes, 0, 0, 0, 0);
    }
}

template <typename T>
__aicore__ inline void DirectStore1D(__gm__ T* dst, __ubuf__ T* src, uint32_t bytes)
{
    if constexpr (sizeof(T) == 2) {
        copy_ubuf_to_gm_align_b16(reinterpret_cast<__gm__ uint16_t*>(dst),
                                  reinterpret_cast<__ubuf__ uint16_t*>(src), 0, 1, bytes, 0, 0, 0, 0);
    } else {
        copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ uint32_t*>(dst),
                                  reinterpret_cast<__ubuf__ uint32_t*>(src), 0, 1, bytes, 0, 0, 0, 0);
    }
    set_vector_mask(~uint64_t(0), ~uint64_t(0));
}


template <typename P>
__aicore__ inline int32_t ReadPadAt(__gm__ const P* pGm, int32_t idx, uint32_t padsElems)
{
    return (static_cast<uint32_t>(idx) < padsElems) ? static_cast<int32_t>(pGm[idx]) : 0;
}

// Compact inline H-fold helper for MICRO (B <= 128, rowStr <= 64, pBlks <= 56)
__aicore__ inline void MicroFoldH(
    __ubuf__ float* buf, int32_t B, int32_t inH, int32_t outH,
    int32_t pfH, int32_t pbH, int32_t rowStr, bool hEdge)
{
    set_mask_norm();
    set_vector_mask(0, (rowStr == 64) ? ~uint64_t(0) : ((uint64_t(1) << rowStr) - 1ULL));
    const uint8_t pBU8 = static_cast<uint8_t>((inH * rowStr) >> 3);
    const uint8_t repB = static_cast<uint8_t>(B);
    for (int32_t k = 0; k < pfH; ++k) {
        const int32_t dr = hEdge ? 0 : (pfH - k);
        vadd(buf + (pfH + dr) * rowStr, buf + (pfH + dr) * rowStr, buf + k * rowStr, repB, 1, 1, 1, pBU8, pBU8, pBU8);
        if (hEdge) pipe_barrier(PIPE_V);
    }
    if (pfH > 0 && pbH > 0) pipe_barrier(PIPE_V);
    for (int32_t k = 0; k < pbH; ++k) {
        const int32_t dr = hEdge ? (outH - 1) : (outH - 2 - k);
        vadd(buf + (pfH + dr) * rowStr, buf + (pfH + dr) * rowStr, buf + (pfH + outH + k) * rowStr, repB, 1, 1, 1, pBU8, pBU8, pBU8);
        if (hEdge) pipe_barrier(PIPE_V);
    }
    pipe_barrier(PIPE_V);
}


template <typename T>
__aicore__ __attribute__((noinline)) void RunConstStrip(
    __gm__ T* yPtr, __gm__ T* xPtr, __ubuf__ uint8_t* ub,
    const CollapsedDesc& desc, int64_t blockIdx, int64_t blockNum)
{
    constexpr int64_t BLK = 32 / sizeof(T);
    const int32_t C = desc.cRank;
    bool outerPadded = false;
    int64_t batch = 1;
    for (int32_t d = 0; d < C - 2; ++d) {
        if (desc.padF[d] != 0 || desc.padB[d] != 0) outerPadded = true;
        batch *= desc.outD[d];
    }
    const int64_t inH  = (C >= 2) ? desc.inD[C - 2] : 1;
    const int64_t outH = (C >= 2) ? desc.outD[C - 2] : 1;
    const int64_t pfH  = (C >= 2) ? desc.padF[C - 2] : 0;
    const int64_t inW  = desc.inD[C - 1], outW = desc.outD[C - 1];
    const int64_t pfW  = desc.padF[C - 1], pbW = desc.padB[C - 1];
    const int64_t planeIn = inH * inW, planeOut = outH * outW;

    int64_t inOuterStr[PADV3GRAD_MAX_RANK];
    if (C >= 3) {
        inOuterStr[C - 3] = planeIn;
        for (int32_t d = C - 4; d >= 0; --d) inOuterStr[d] = inOuterStr[d + 1] * desc.inD[d + 1];
    }

    if (pfW == 0 && pbW == 0) {
        constexpr int64_t CHUNK = 65536 / sizeof(T);
        __ubuf__ T* buf[2] = { reinterpret_cast<__ubuf__ T*>(ub), reinterpret_cast<__ubuf__ T*>(ub + 65536U) };
        int32_t p = 0; bool used[2] = {false, false};
        event_t evIn[2] = {EVENT_ID0, EVENT_ID1}, evOut[2] = {EVENT_ID2, EVENT_ID3};

        if ((planeOut & (BLK - 1)) == 0 && batch < blockNum && planeOut > 4096) {
            constexpr int64_t PAR_CH = 32768 / sizeof(T);
            const int64_t nCh = CeilDivI64(planeOut, PAR_CH);
            const int64_t totT = batch * nCh;
            const int64_t tPer = totT / blockNum, tRem = totT % blockNum;
            const int64_t tS = blockIdx * tPer + MinI64(blockIdx, tRem);
            const int64_t tE = tS + tPer + (blockIdx < tRem ? 1 : 0);
            for (int64_t t = tS; t < tE; ++t) {
                const int64_t b = t / nCh, ch = t % nCh;
                const int64_t off = ch * PAR_CH;
                const uint32_t bytes = static_cast<uint32_t>(MinI64(PAR_CH, planeOut - off) * sizeof(T));
                int64_t baseIn = b * planeIn;
                if (outerPadded) {
                    int64_t rem = b; baseIn = 0;
                    for (int32_t d = C - 3; d >= 0; --d) {
                        const int64_t oc = rem % desc.outD[d]; rem /= desc.outD[d];
                        baseIn += (oc + desc.padF[d]) * inOuterStr[d];
                    }
                }
                if (used[p]) wait_flag(PIPE_MTE3, PIPE_MTE2, evOut[p]);
                RawLoad1D<T>(buf[p], xPtr + baseIn + pfH * inW + off, bytes);
                set_flag(PIPE_MTE2, PIPE_MTE3, evIn[p]);
                wait_flag(PIPE_MTE2, PIPE_MTE3, evIn[p]);
                RawStore1D<T>(yPtr + b * planeOut + off, buf[p], bytes);
                set_flag(PIPE_MTE3, PIPE_MTE2, evOut[p]);
                used[p] = true; p ^= 1;
            }
        } else {
            const int64_t bGran = BLK / GcdI64(planeOut, BLK);
            const int64_t totG = CeilDivI64(batch, bGran);
            const int64_t gPer = totG / blockNum, gRem = totG % blockNum;
            const int64_t gS = blockIdx * gPer + MinI64(blockIdx, gRem);
            const int64_t gC = gPer + (blockIdx < gRem ? 1 : 0);
            const int64_t bS = gS * bGran, bE = MinI64(batch, (gS + gC) * bGran);
            for (int64_t b = bS; b < bE; ++b) {
                int64_t baseIn = b * planeIn;
                if (outerPadded) {
                    int64_t rem = b; baseIn = 0;
                    for (int32_t d = C - 3; d >= 0; --d) {
                        const int64_t oc = rem % desc.outD[d]; rem /= desc.outD[d];
                        baseIn += (oc + desc.padF[d]) * inOuterStr[d];
                    }
                }
                for (int64_t off = 0; off < planeOut; off += CHUNK) {
                    const uint32_t bytes = static_cast<uint32_t>(MinI64(CHUNK, planeOut - off) * sizeof(T));
                    if (used[p]) wait_flag(PIPE_MTE3, PIPE_MTE2, evOut[p]);
                    RawLoad1D<T>(buf[p], xPtr + baseIn + pfH * inW + off, bytes);
                    set_flag(PIPE_MTE2, PIPE_MTE3, evIn[p]);
                    wait_flag(PIPE_MTE2, PIPE_MTE3, evIn[p]);
                    RawStore1D<T>(yPtr + b * planeOut + off, buf[p], bytes);
                    set_flag(PIPE_MTE3, PIPE_MTE2, evOut[p]);
                    used[p] = true; p ^= 1;
                }
            }
        }
        if (used[0]) wait_flag(PIPE_MTE3, PIPE_MTE2, evOut[0]);
        if (used[1]) wait_flag(PIPE_MTE3, PIPE_MTE2, evOut[1]);
        return;
    }

    const int64_t outWAl = AlignUpI64(outW, BLK);
    const int64_t rowBytesAl = outWAl * sizeof(T);
    if (rowBytesAl <= 65536 && (inW - outW) * sizeof(T) <= 0xFFFFFFFFULL) {
        const int64_t totR = batch * outH;
        const int64_t rGran = BLK / GcdI64(outW, BLK);
        const int64_t totG = CeilDivI64(totR, rGran);
        const int64_t gPer = totG / blockNum, gRem = totG % blockNum;
        const int64_t gS = blockIdx * gPer + MinI64(blockIdx, gRem);
        const int64_t gC = gPer + (blockIdx < gRem ? 1 : 0);
        const int64_t rStart = gS * rGran, rEnd = MinI64(totR, (gS + gC) * rGran);
        const int64_t maxR = MinI64(4095, 65536 / rowBytesAl);
        __ubuf__ T* buf[2] = { reinterpret_cast<__ubuf__ T*>(ub), reinterpret_cast<__ubuf__ T*>(ub + 65536U) };
        int32_t p = 0; bool used[2] = {false, false};
        event_t evIn[2] = {EVENT_ID0, EVENT_ID1}, evOut[2] = {EVENT_ID2, EVENT_ID3};
        const uint32_t lenB = static_cast<uint32_t>(outW * sizeof(T));
        const uint32_t gmGapB = static_cast<uint32_t>((inW - outW) * sizeof(T));
        const uint8_t rPad = static_cast<uint8_t>(outWAl - outW);

        int64_t cur = rStart;
        while (cur < rEnd) {
            const int64_t b = cur / outH, rInP = cur % outH;
            const int64_t R = MinI64(maxR, MinI64(outH - rInP, rEnd - cur));
            int64_t baseIn = b * planeIn;
            if (outerPadded) {
                int64_t rem = b; baseIn = 0;
                for (int32_t d = C - 3; d >= 0; --d) {
                    const int64_t oc = rem % desc.outD[d]; rem /= desc.outD[d];
                    baseIn += (oc + desc.padF[d]) * inOuterStr[d];
                }
            }
            if (used[p]) wait_flag(PIPE_MTE3, PIPE_MTE2, evOut[p]);
            RawLoad2DPad<T>(buf[p], xPtr + baseIn + (pfH + rInP) * inW + pfW,
                            static_cast<uint16_t>(R), lenB, 0U, rPad, gmGapB, 0U);
            set_flag(PIPE_MTE2, PIPE_MTE3, evIn[p]);
            wait_flag(PIPE_MTE2, PIPE_MTE3, evIn[p]);
            RawStore2D<T>(yPtr + cur * outW, buf[p], static_cast<uint16_t>(R), lenB, 0U);
            set_flag(PIPE_MTE3, PIPE_MTE2, evOut[p]);
            used[p] = true; p ^= 1;
            cur += R;
        }
        if (used[0]) wait_flag(PIPE_MTE3, PIPE_MTE2, evOut[0]);
        if (used[1]) wait_flag(PIPE_MTE3, PIPE_MTE2, evOut[1]);
        return;
    }
    RunUniversalND<T>(yPtr, xPtr, ub, desc, blockIdx, blockNum);
}

// Double-Buffered Chunked Wide H-Only Engine (slays S02 N-pad-only & huge C/D-pad-only!)
template <typename T>
__aicore__ __attribute__((noinline)) bool RunWideHOnly(
    __gm__ T* yPtr, __gm__ T* xPtr, __ubuf__ uint8_t* ub,
    int64_t effBatch, int64_t effInH, int64_t effOutH, int64_t pfH, int64_t pbH,
    int64_t inW, uint32_t mode, int64_t blockIdx, int64_t blockNum)
{
    constexpr bool IS_HALF = (sizeof(T) == 2);
    constexpr int64_t BLK = 32 / sizeof(T);
    constexpr int64_t CHUNK = IS_HALF ? 8192 : 4096;
    if (effOutH <= 0 || inW <= 0 || mode == MODE_CONSTANT) return false;
    if ((inW & (BLK - 1)) != 0) return false;

    const int64_t nChunks = CeilDivI64(inW, CHUNK);
    const int64_t totTasks = effBatch * effOutH * nChunks;
    const int64_t tPer = totTasks / blockNum, tRem = totTasks % blockNum;
    const int64_t tS = blockIdx * tPer + MinI64(blockIdx, tRem);
    const int64_t tE = tS + tPer + (blockIdx < tRem ? 1 : 0);
    if (tS >= tE) return true;

    // 192 KiB exact disjoint UB layout:
    // inRaw[2]: 2 x 16 KiB = 32 KiB; accF: 32 KiB (8192 f32); tmpF: 32 KiB; outRaw[2]: 2 x 16 KiB
    __ubuf__ T* inRaw[2]  = { reinterpret_cast<__ubuf__ T*>(ub), reinterpret_cast<__ubuf__ T*>(ub + 16384U) };
    auto* accF            = reinterpret_cast<__ubuf__ float*>(ub + 32768U);
    auto* tmpF            = reinterpret_cast<__ubuf__ float*>(ub + 65536U);
    __ubuf__ T* outRaw[2] = { reinterpret_cast<__ubuf__ T*>(ub + 98304U), reinterpret_cast<__ubuf__ T*>(ub + 114688U) };

    const int64_t planeIn = effInH * inW, planeOut = effOutH * inW;
    int32_t op = 0;
    bool outBusy[2] = {false, false};
    event_t evSD[2] = {EVENT_ID4, EVENT_ID5}, evSR[2] = {EVENT_ID6, EVENT_ID7};

    for (int64_t t = tS; t < tE; ++t) {
        const int64_t cIdx = t % nChunks;
        const int64_t oRow = t / nChunks;
        const int64_t b = oRow / effOutH, r = oRow % effOutH;
        const int64_t c0 = cIdx * CHUNK;
        const int64_t cLen = MinI64(CHUNK, inW - c0);
        const uint32_t cBytes = static_cast<uint32_t>(cLen * sizeof(T));

        int32_t srcRows[32];
        int32_t nSrc = 0;
        if (mode == MODE_EDGE && effOutH > 1 && r > 0 && r < effOutH - 1) {
            srcRows[0] = static_cast<int32_t>(r + pfH); nSrc = 1;
        } else if (IsSinglePeriodAxis(pfH, pbH, effOutH, mode) && mode != MODE_EDGE && effOutH > 1) {
            srcRows[nSrc++] = static_cast<int32_t>(r + pfH);
            if (mode == MODE_REFLECT) {
                if (r >= 1 && r <= pfH) srcRows[nSrc++] = static_cast<int32_t>(pfH - r);
                if (r >= effOutH - 1 - pbH && r <= effOutH - 2) srcRows[nSrc++] = static_cast<int32_t>(pfH + 2 * (effOutH - 1) - r);
            } else if (mode == MODE_SYMMETRIC) {
                if (r < pfH) srcRows[nSrc++] = static_cast<int32_t>(pfH - 1 - r);
                if (r >= effOutH - pbH) srcRows[nSrc++] = static_cast<int32_t>(pfH + 2 * effOutH - 1 - r);
            } else if (mode == MODE_CIRCULAR) {
                if (r >= effOutH - pfH) srcRows[nSrc++] = static_cast<int32_t>(r + pfH - effOutH);
                if (r < pbH) srcRows[nSrc++] = static_cast<int32_t>(r + pfH + effOutH);
            }
        } else {
            for (int64_t j = 0; j < effInH; ++j) {
                if (MapIdx32(static_cast<int32_t>(j), static_cast<int32_t>(effOutH), static_cast<int32_t>(pfH), mode) == static_cast<int32_t>(r)) {
                    if (nSrc < 32) srcRows[nSrc] = static_cast<int32_t>(j);
                    ++nSrc;
                }
            }
        }
        if (nSrc == 0 || nSrc > 32) {
            if (outBusy[0]) wait_flag(PIPE_MTE3, PIPE_S, evSD[0]);
            if (outBusy[1]) wait_flag(PIPE_MTE3, PIPE_S, evSD[1]);
            return false;
        }

        if (outBusy[op]) { wait_flag(PIPE_MTE3, PIPE_S, evSD[op]); outBusy[op] = false; }

        if (nSrc == 1) {
            RawLoad1D<T>(outRaw[op], xPtr + b * planeIn + static_cast<int64_t>(srcRows[0]) * inW + c0, cBytes);
            set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
            RawStore1D<T>(yPtr + b * planeOut + r * inW + c0, outRaw[op], cBytes);
            set_flag(PIPE_MTE3, PIPE_S, evSD[op]);
            outBusy[op] = true;
            op ^= 1;
            continue;
        }

        int32_t ip = 0;
        bool inBusy[2] = {false, false};
        event_t evLD[2] = {EVENT_ID0, EVENT_ID1}, evLF[2] = {EVENT_ID2, EVENT_ID3};
        RawLoad1D<T>(inRaw[0], xPtr + b * planeIn + static_cast<int64_t>(srcRows[0]) * inW + c0, cBytes);
        set_flag(PIPE_MTE2, PIPE_V, evLD[0]);
        for (int32_t k = 0; k < nSrc; ++k) {
            const int32_t nip = ip ^ 1;
            if (k + 1 < nSrc) {
                if (inBusy[nip]) { wait_flag(PIPE_V, PIPE_MTE2, evLF[nip]); inBusy[nip] = false; }
                RawLoad1D<T>(inRaw[nip], xPtr + b * planeIn + static_cast<int64_t>(srcRows[k + 1]) * inW + c0, cBytes);
                set_flag(PIPE_MTE2, PIPE_V, evLD[nip]);
            }
            wait_flag(PIPE_MTE2, PIPE_V, evLD[ip]);
            if constexpr (IS_HALF) {
                ConvF16ToF32((k == 0) ? accF : tmpF, reinterpret_cast<__ubuf__ half*>(inRaw[ip]), static_cast<int32_t>(cLen));
                pipe_barrier(PIPE_V);
                if (k > 0) { VecAddF32(accF, accF, tmpF, static_cast<int32_t>(cLen)); pipe_barrier(PIPE_V); }
            } else {
                if (k == 0) VecCopyF32(accF, reinterpret_cast<__ubuf__ float*>(inRaw[ip]), static_cast<int32_t>(cLen));
                else VecAddF32(accF, accF, reinterpret_cast<__ubuf__ float*>(inRaw[ip]), static_cast<int32_t>(cLen));
                pipe_barrier(PIPE_V);
            }
            set_flag(PIPE_V, PIPE_MTE2, evLF[ip]);
            inBusy[ip] = true;
            ip = nip;
        }
        if (inBusy[0]) wait_flag(PIPE_V, PIPE_MTE2, evLF[0]);
        if (inBusy[1]) wait_flag(PIPE_V, PIPE_MTE2, evLF[1]);

        if constexpr (IS_HALF) {
            ConvF32ToF16(reinterpret_cast<__ubuf__ half*>(outRaw[op]), accF, static_cast<int32_t>(cLen));
            set_flag(PIPE_V, PIPE_MTE3, evSR[op]); wait_flag(PIPE_V, PIPE_MTE3, evSR[op]);
            RawStore1D<T>(yPtr + b * planeOut + r * inW + c0, outRaw[op], cBytes);
        } else {
            VecCopyF32(reinterpret_cast<__ubuf__ float*>(outRaw[op]), accF, static_cast<int32_t>(cLen));
            set_flag(PIPE_V, PIPE_MTE3, evSR[op]); wait_flag(PIPE_V, PIPE_MTE3, evSR[op]);
            RawStore1D<T>(yPtr + b * planeOut + r * inW + c0, outRaw[op], cBytes);
        }
        set_flag(PIPE_MTE3, PIPE_S, evSD[op]);
        outBusy[op] = true;
        op ^= 1;
    }
    if (outBusy[0]) wait_flag(PIPE_MTE3, PIPE_S, evSD[0]);
    if (outBusy[1]) wait_flag(PIPE_MTE3, PIPE_S, evSD[1]);
    return true;
}


// ============================================================================
// Tiled Outer-Padded 3D/4D/5D Engine (G3b: slays S03/S04/S05/S07 45x-55x + outer mixpad!)
// ============================================================================
template <typename T>
__aicore__ __attribute__((noinline)) bool RunTiledOuterPad(
    __gm__ T* yPtr, __gm__ T* xPtr, __ubuf__ uint8_t* ub,
    const CollapsedDesc& desc, int64_t blockIdx, int64_t blockNum)
{
    constexpr bool IS_HALF = (sizeof(T) == 2);
    constexpr int64_t BLK = 32 / sizeof(T);
    const int32_t C = desc.cRank;
    const uint32_t mode = desc.mode;
    if (C < 3) return false;
    const int64_t inH = desc.inD[C - 2], outH = desc.outD[C - 2], pfH = desc.padF[C - 2];
    const int64_t inW = desc.inD[C - 1], outW = desc.outD[C - 1], pfW = desc.padF[C - 1], pbW = desc.padB[C - 1];
    const int64_t inWAl = AlignUpI64(inW, BLK), outWAl = AlignUpI64(outW, BLK);
    if (inWAl > 4096 || outWAl > 4096 || inWAl * static_cast<int64_t>(sizeof(T)) > 32768) return false;

    // Pre-verify every non-range outer dim has <= 64 sources per output index (edge/outL==1 use unlimited ranges!)
    int64_t outOuter = 1;
    int64_t inOuterStr[PADV3GRAD_MAX_RANK];
    inOuterStr[C - 3] = inH * inW;
    for (int32_t d = C - 4; d >= 0; --d) inOuterStr[d] = inOuterStr[d + 1] * desc.inD[d + 1];
    for (int32_t d = 0; d < C - 2; ++d) {
        outOuter *= desc.outD[d];
        const int64_t inL = desc.inD[d], outL = desc.outD[d];
        if (mode != MODE_CONSTANT && mode != MODE_EDGE && outL > 1) {
            const int64_t worst = CeilDivI64(inL, MaxI64(1, outL - 1)) + 2;
            if (worst > 64) return false;
        }
    }

    const bool dbl = (inWAl * static_cast<int64_t>(sizeof(T)) <= 16384);
    const int64_t maxInElems = dbl ? (16384 / static_cast<int64_t>(sizeof(T))) : (32768 / static_cast<int64_t>(sizeof(T)));
    const int64_t maxR = MinI64(240, MinI64(maxInElems / inWAl, MinI64(8160 / inWAl, 8160 / outWAl)));
    if (maxR < 1) return false;
    const int64_t hCap = MinI64(4095, MinI64(maxInElems / inWAl, 8160 / inWAl));

    const int64_t totOutRows = outOuter * outH;
    const int64_t rGran = BLK / GcdI64(outW, BLK);
    const int64_t totG = CeilDivI64(totOutRows, rGran);
    const int64_t gPer = totG / blockNum, gRem = totG % blockNum;
    const int64_t gS = blockIdx * gPer + MinI64(blockIdx, gRem);
    const int64_t gC = gPer + (blockIdx < gRem ? 1 : 0);
    const int64_t myRStart = gS * rGran, myREnd = MinI64(totOutRows, (gS + gC) * rGran);
    if (myRStart >= myREnd) return true;

    auto* accH    = reinterpret_cast<__ubuf__ float*>(ub);             // 32 KiB (sentinel +8160)
    auto* accOut  = reinterpret_cast<__ubuf__ float*>(ub + 32768U);    // 32 KiB
    __ubuf__ T* inRaw[2] = {
        reinterpret_cast<__ubuf__ T*>(ub + 65536U),
        reinterpret_cast<__ubuf__ T*>(ub + (dbl ? 81920U : 65536U))
    };
    auto* tmpF    = reinterpret_cast<__ubuf__ float*>(ub + 98304U);    // 32 KiB
    auto* idxUb   = reinterpret_cast<__ubuf__ uint32_t*>(ub + 131072U); // 32 KiB
    auto* outRaw  = reinterpret_cast<__ubuf__ T*>(ub + 163840U);       // 16 KiB
    auto* sumUb   = reinterpret_cast<__ubuf__ float*>(ub + 180224U);   // 2 KiB
    auto* brcUb   = reinterpret_cast<__ubuf__ float*>(ub + 182272U);   // 8 KiB (ends 190464 < 196608)

    AxisSeg hSegs[MAX_SEGS];
    int32_t nHSegs = 0;
    { int64_t j = 0; AxisSeg s; while (NextAxisSegment(j, inH, outH, pfH, mode, s)) { if (nHSegs < MAX_SEGS) hSegs[nHSegs] = s; ++nHSegs; } }
    AxisSeg wSegs[MAX_SEGS];
    int32_t nWSegs = 0;
    { int64_t j = 0; AxisSeg s; while (NextAxisSegment(j, inW, outW, pfW, mode, s)) { if (nWSegs < MAX_SEGS) wSegs[nWSegs] = s; ++nWSegs; } }

    VecDupF32(accH + 8160, 0.0f, 8);
    pipe_barrier(PIPE_V);

    const bool wPadded = (pfW != 0 || pbW != 0);
    const uint32_t inRowBytes = static_cast<uint32_t>(inW * sizeof(T));
    const uint32_t outRowBytes = static_cast<uint32_t>(outW * sizeof(T));
    const uint8_t rPadIn = static_cast<uint8_t>(inWAl - inW);

    int32_t axSrc[PADV3GRAD_MAX_RANK][64];
    int32_t axStart[PADV3GRAD_MAX_RANK];
    bool axIsRange[PADV3GRAD_MAX_RANK];
    int32_t axCnt[PADV3GRAD_MAX_RANK];
    int64_t lastOIdx = -1;
    int64_t nComb = 0;

    int64_t cur = myRStart;
    while (cur < myREnd) {
        const int64_t oIdx  = cur / outH;
        const int64_t curR0 = cur % outH;
        const int64_t R     = MinI64(maxR, MinI64(outH - curR0, myREnd - cur));
        const int32_t R32   = static_cast<int32_t>(R);

        if (oIdx != lastOIdx) {
            lastOIdx = oIdx;
            int64_t rem = oIdx;
            int64_t oCoord[PADV3GRAD_MAX_RANK];
            for (int32_t d = C - 3; d >= 0; --d) { oCoord[d] = rem % desc.outD[d]; rem /= desc.outD[d]; }
            nComb = 1;
            for (int32_t d = 0; d < C - 2; ++d) {
                const int64_t inL = desc.inD[d], outL = desc.outD[d], pfD = desc.padF[d], oc = oCoord[d];
                int32_t cnt = 0;
                axIsRange[d] = false;
                axStart[d] = 0;
                if (pfD == 0 && desc.padB[d] == 0) {
                    axIsRange[d] = true; axStart[d] = static_cast<int32_t>(oc); cnt = 1;
                } else if (mode == MODE_CONSTANT) {
                    const int64_t j = oc + pfD;
                    if (j >= 0 && j < inL) { axIsRange[d] = true; axStart[d] = static_cast<int32_t>(j); cnt = 1; }
                } else if (outL == 1) {
                    axIsRange[d] = true; axStart[d] = 0; cnt = static_cast<int32_t>(inL);
                } else if (mode == MODE_EDGE) {
                    axIsRange[d] = true;
                    if (oc == 0) {
                        const int64_t hi = MinI64(inL - 1, pfD);
                        if (hi >= 0) { axStart[d] = 0; cnt = static_cast<int32_t>(hi + 1); }
                    } else if (oc == outL - 1) {
                        const int64_t lo = MaxI64(0, pfD + outL - 1);
                        if (lo < inL) { axStart[d] = static_cast<int32_t>(lo); cnt = static_cast<int32_t>(inL - lo); }
                    } else {
                        const int64_t j = oc + pfD;
                        if (j >= 0 && j < inL) { axStart[d] = static_cast<int32_t>(j); cnt = 1; }
                    }
                } else {
                    for (int64_t j = 0; j < inL; ++j) {
                        if (MapIdx32(static_cast<int32_t>(j), static_cast<int32_t>(outL),
                                     static_cast<int32_t>(pfD), mode) == static_cast<int32_t>(oc)) {
                            if (cnt < 64) axSrc[d][cnt] = static_cast<int32_t>(j);
                            ++cnt;
                        }
                    }
                }
                if (cnt == 0) { nComb = 0; break; }
                axCnt[d] = cnt;
                nComb *= cnt;
            }
        }

        if (nComb == 0) {
            VecDupZeroT(reinterpret_cast<__ubuf__ uint8_t*>(outRaw), static_cast<int32_t>(R * outWAl * sizeof(T)));
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
            RawStore2D<T>(yPtr + cur * outW, outRaw, static_cast<uint16_t>(R), outRowBytes, 0U);
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID4); wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
            cur += R;
            continue;
        }

        VecDupF32(accH, 0.0f, static_cast<int32_t>(R * inWAl));
        pipe_barrier(PIPE_V);

        int64_t hCursor = 0;
        int32_t hIdx = 0;
        while (true) {
            AxisSeg hs;
            if (nHSegs <= MAX_SEGS) { if (hIdx >= nHSegs) break; hs = hSegs[hIdx++]; }
            else { if (!NextAxisSegment(hCursor, inH, outH, pfH, mode, hs)) break; }

            if (hs.dir == 0) {
                if (hs.d0 < curR0 || hs.d0 >= curR0 + R) continue;
                const int64_t dstOff = (hs.d0 - curR0) * inWAl;
                for (int64_t k = 0; k < nComb; ++k) {
                    int64_t kk = k, outerInOff = 0;
                    for (int32_t d = C - 3; d >= 0; --d) {
                        const int32_t ix = static_cast<int32_t>(kk % axCnt[d]); kk /= axCnt[d];
                        const int32_t srcD = axIsRange[d] ? (axStart[d] + ix) : axSrc[d][ix];
                        outerInOff += static_cast<int64_t>(srcD) * inOuterStr[d];
                    }
                    for (int64_t off = 0; off < hs.len; off += hCap) {
                        const int64_t n = MinI64(hCap, hs.len - off);
                        RawLoad2DPad<T>(inRaw[0], xPtr + outerInOff + (hs.s0 + off) * inW,
                                        static_cast<uint16_t>(n), inRowBytes, 0U, rPadIn, 0U, 0U);
                        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                        __ubuf__ float* srcF = reinterpret_cast<__ubuf__ float*>(inRaw[0]);
                        if constexpr (IS_HALF) {
                            ConvF16ToF32(tmpF, reinterpret_cast<__ubuf__ half*>(inRaw[0]), static_cast<int32_t>(n * inWAl));
                            pipe_barrier(PIPE_V);
                            srcF = tmpF;
                        }
                        int64_t remN = n;
                        while (remN > 1) {
                            const int64_t hN = remN >> 1, hiN = remN - hN;
                            VecAddF32(srcF, srcF, srcF + hiN * inWAl, static_cast<int32_t>(hN * inWAl));
                            pipe_barrier(PIPE_V);
                            remN = hiN;
                        }
                        VecAddF32(accH + dstOff, accH + dstOff, srcF, static_cast<int32_t>(inWAl));
                        pipe_barrier(PIPE_V);
                        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
                    }
                }
            } else {
                const int64_t dLo = MaxI64(curR0, hs.d0), dHi = MinI64(curR0 + R, hs.d0 + hs.len);
                if (dLo >= dHi) continue;
                const int64_t cnt = dHi - dLo;
                const int64_t sStart = (hs.dir == 1) ? (hs.s0 + (dLo - hs.d0))
                                                     : (hs.s0 + hs.len - 1 - (dHi - 1 - hs.d0));
                event_t evLD[2] = {EVENT_ID0, EVENT_ID1}, evLF[2] = {EVENT_ID2, EVENT_ID3};
                bool inB[2] = {false, false};
                int32_t p = 0;

                int64_t curOff = 0;
                {
                    int64_t kk = 0;
                    for (int32_t d = C - 3; d >= 0; --d) {
                        const int32_t ix = static_cast<int32_t>(kk % axCnt[d]); kk /= axCnt[d];
                        const int32_t srcD = axIsRange[d] ? (axStart[d] + ix) : axSrc[d][ix];
                        curOff += static_cast<int64_t>(srcD) * inOuterStr[d];
                    }
                }
                RawLoad2DPad<T>(inRaw[0], xPtr + curOff + sStart * inW, static_cast<uint16_t>(cnt), inRowBytes, 0U, rPadIn, 0U, 0U);
                set_flag(PIPE_MTE2, PIPE_V, evLD[0]);

                for (int64_t k = 0; k < nComb; ++k) {
                    const int32_t np = dbl ? (p ^ 1) : 0;
                    int64_t nxtOff = 0;
                    if (k + 1 < nComb) {
                        int64_t kk = k + 1;
                        for (int32_t d = C - 3; d >= 0; --d) {
                            const int32_t ix = static_cast<int32_t>(kk % axCnt[d]); kk /= axCnt[d];
                            const int32_t srcD = axIsRange[d] ? (axStart[d] + ix) : axSrc[d][ix];
                            nxtOff += static_cast<int64_t>(srcD) * inOuterStr[d];
                        }
                        if (dbl) {
                            if (inB[np]) { wait_flag(PIPE_V, PIPE_MTE2, evLF[np]); inB[np] = false; }
                            RawLoad2DPad<T>(inRaw[np], xPtr + nxtOff + sStart * inW, static_cast<uint16_t>(cnt), inRowBytes, 0U, rPadIn, 0U, 0U);
                            set_flag(PIPE_MTE2, PIPE_V, evLD[np]);
                        }
                    }
                    wait_flag(PIPE_MTE2, PIPE_V, evLD[p]);
                    __ubuf__ float* srcF = reinterpret_cast<__ubuf__ float*>(inRaw[p]);
                    if constexpr (IS_HALF) {
                        ConvF16ToF32(tmpF, reinterpret_cast<__ubuf__ half*>(inRaw[p]), static_cast<int32_t>(cnt * inWAl));
                        pipe_barrier(PIPE_V);
                        srcF = tmpF;
                    }
                    if (hs.dir == 1) {
                        VecAddF32(accH + (dLo - curR0) * inWAl, accH + (dLo - curR0) * inWAl, srcF, static_cast<int32_t>(cnt * inWAl));
                        pipe_barrier(PIPE_V);
                    } else {
                        for (int64_t r = 0; r < cnt; ++r) {
                            const int64_t dstR = (dHi - 1 - r) - curR0;
                            VecAddF32(accH + dstR * inWAl, accH + dstR * inWAl, srcF + r * inWAl, static_cast<int32_t>(inWAl));
                        }
                        pipe_barrier(PIPE_V);
                    }
                    set_flag(PIPE_V, PIPE_MTE2, evLF[p]); inB[p] = true;
                    if (k + 1 < nComb && !dbl) {
                        wait_flag(PIPE_V, PIPE_MTE2, evLF[0]); inB[0] = false;
                        RawLoad2DPad<T>(inRaw[0], xPtr + nxtOff + sStart * inW, static_cast<uint16_t>(cnt), inRowBytes, 0U, rPadIn, 0U, 0U);
                        set_flag(PIPE_MTE2, PIPE_V, evLD[0]);
                    }
                    p = np;
                }
                if (inB[0]) wait_flag(PIPE_V, PIPE_MTE2, evLF[0]);
                if (inB[1]) wait_flag(PIPE_V, PIPE_MTE2, evLF[1]);
            }
        }

        __ubuf__ float* finalF = accH;
        if (wPadded) {
            FoldWSegsF32(accOut, accH, tmpF, idxUb, sumUb, brcUb,
                         R32, inW, inWAl, outW, outWAl, pfW, mode, wSegs, nWSegs);
            finalF = accOut;
        }
        if constexpr (IS_HALF) {
            ConvF32ToF16(reinterpret_cast<__ubuf__ half*>(outRaw), finalF, static_cast<int32_t>(R * outWAl));
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
            RawStore2D<T>(yPtr + cur * outW, outRaw, static_cast<uint16_t>(R), outRowBytes, 0U);
        } else {
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
            RawStore2D<T>(yPtr + cur * outW, reinterpret_cast<__ubuf__ T*>(finalF), static_cast<uint16_t>(R), outRowBytes, 0U);
        }
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID4); wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
        cur += R;
    }
    return true;
}



// ============================================================================
// Shared 4-Arg Cold Trampoline (exact 4 GM_ADDR args -> ZERO-STACK TAIL CALL from leaf engines!)
// Expects x already DMA-launched via DirectLoad1D into ub + 0 with PIPE_MTE2->PIPE_V EVENT_ID1!
// ============================================================================
template <typename T, typename P>
__aicore__ __attribute__((noinline)) void RunSmallColdTrampoline(
    GM_ADDR x, GM_ADDR paddings, GM_ADDR y, GM_ADDR tiling)
{
    constexpr bool IS_PAD64 = (sizeof(P) == 8);
    auto const* td = reinterpret_cast<__gm__ const PadV3GradTilingData*>(tiling);
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(const_cast<__gm__ PadV3GradTilingData*>(td)), 64);
    auto* ub      = reinterpret_cast<__ubuf__ uint8_t*>(get_imm(0));
    auto* xRawUb  = reinterpret_cast<__ubuf__ T*>(ub);                 // 16640 B
    auto* fA      = reinterpret_cast<__ubuf__ float*>(ub + 16640U);    // 16640 B
    auto* fB      = reinterpret_cast<__ubuf__ float*>(ub + 33280U);    // 24576 B
    auto* fOut    = reinterpret_cast<__ubuf__ float*>(ub + 57856U);    // 16640 B
    auto* oUb     = reinterpret_cast<__ubuf__ T*>(ub + 74496U);        // 8192 B
    auto* maskBuf = reinterpret_cast<__ubuf__ uint32_t*>(ub + 82688U); // 2048 B
    auto* sumUb   = reinterpret_cast<__ubuf__ float*>(ub + 84736U);    // 1024 B
    auto* brcUb   = reinterpret_cast<__ubuf__ float*>(ub + 85760U);    // 2048 B
    auto* idxBase = reinterpret_cast<__ubuf__ uint32_t*>(ub + 87808U);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);

    const int32_t xTotalHost = static_cast<int32_t>(td->xTotal32);
    const uint32_t meta0     = td->meta0;
    const int32_t B          = static_cast<int32_t>(td->batch32);
    const int32_t inH        = static_cast<int32_t>(td->inH32);
    const int32_t inW        = static_cast<int32_t>(td->inW32);
    const int32_t R          = static_cast<int32_t>(meta0 & 0xFU);
    const uint32_t mode      = (meta0 >> 4) & 0xFU;
    const bool contig        = ((meta0 >> 9) & 1U) != 0U;
    const bool outerSame     = ((meta0 >> 11) & 1U) != 0U;
    const uint32_t padsElems = (meta0 >> 12) & 0xFFU;
    if (R < 1 || R > PADV3GRAD_MAX_RANK || xTotalHost <= 0 || xTotalHost > 4096) return;

    const uint32_t pBytes = padsElems * static_cast<uint32_t>(sizeof(P));
    if (pBytes > 64U) dc_preload(reinterpret_cast<__gm__ uint64_t*>(paddings), 64);

    bool hot = (R >= 2) && (mode >= 1U && mode <= 4U) && (R == 2 || outerSame);
    auto const* pGm = reinterpret_cast<__gm__ const P*>(paddings);
    if (hot) {
        #pragma clang loop unroll(disable)
        for (int32_t d = 0; d < R - 2; ++d) {
            if (ReadPadAt(pGm, contig ? 2 * d : d, padsElems) != 0 ||
                ReadPadAt(pGm, contig ? 2 * d + 1 : R + d, padsElems) != 0) { hot = false; break; }
        }
    }
    if (hot && B > 0 && B * inH * inW == xTotalHost) {
        const int32_t hD = R - 2, wD = R - 1;
        const int32_t pfH = ReadPadAt(pGm, contig ? 2 * hD : hD, padsElems);
        const int32_t pbH = ReadPadAt(pGm, contig ? 2 * hD + 1 : R + hD, padsElems);
        const int32_t pfW = ReadPadAt(pGm, contig ? 2 * wD : wD, padsElems);
        const int32_t pbW = ReadPadAt(pGm, contig ? 2 * wD + 1 : R + wD, padsElems);
        const int32_t outH = inH - pfH - pbH, outW = inW - pfW - pbW;
        const int32_t outTot = B * outH * outW;
        if (pfH == 0 && pbH == 0 && pfW == 0 && pbW == 0) {
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            DirectStore1D<T>(reinterpret_cast<__gm__ T*>(y), xRawUb, static_cast<uint32_t>(xTotalHost) * sizeof(T));
            return;
        }
        if (pfH >= 0 && pbH >= 0 && pfW >= 0 && pbW >= 0 && outH > 0 && outW > 0 && outTot <= 4096 && (B * inH > 1)) {
            const bool isEdg = (mode == MODE_EDGE);
            const bool hPadded = (pfH > 0 || pbH > 0), wPadded = (pfW > 0 || pbW > 0);
            const bool singleH = CheckSingleAxis(pfH, pbH, outH, mode);
            const bool singleW = CheckSingleAxis(pfW, pbW, outW, mode);
            const bool hFirst = ((inW & 7) == 0);
            if (singleH && singleW) {
                if (hFirst && !wPadded) {
                    RunSmallHOnly<T>(y, xRawUb, fA, fOut, oUb, B, inH, outH, pfH, pbH, inW, mode);
                    return;
                }
                if (!hFirst && (mode == MODE_REFLECT || mode == MODE_EDGE) && (inH * inW <= 128) && (outH * outW <= 64) && B >= 16) {
                    const bool skipS2 = isEdg && ((1 + MaxI32(pfH, pbH)) * (1 + MaxI32(pfW, pbW)) > 4);
                    if (!skipS2 && RunSmallS2_2DGather<T>(y, xRawUb, fA, fB, fOut, idxBase, oUb,
                                                          B, inH, outH, pfH, inW, outW, pfW, mode)) {
                        return;
                    }
                }
                if (hFirst && wPadded && (mode == MODE_REFLECT || mode == MODE_EDGE) &&
                    RunSmallS1EdgeOrWide<T>(y, xRawUb, fA, fB, fOut, idxBase, maskBuf, oUb, sumUb, brcUb,
                                            B, inH, outH, pfH, pbH, inW, outW, pfW, pbW, mode)) {
                    return;
                }
            }
        }
    }
    RunSmallCold<T>(x, paddings, y, td, ub, xRawUb, R, mode, IS_PAD64, contig, padsElems, xTotalHost);
}

// 5-arg cold trampoline matching __global__ ABI + __attribute__((noinline, cold))
// Eliminates non-leaf callee-saved stack spills on hot path (~0.00 us vs pure leaf!)
template <typename T, typename P>
__aicore__ __attribute__((noinline, cold)) void RunCold5(
    GM_ADDR x, GM_ADDR paddings, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    RunSmallColdTrampoline<T, P>(x, paddings, y, tiling);
}

// ============================================================================
// Compact inline vreducev2 for leaf engines (f32 / b16)
// ============================================================================
__aicore__ inline void RunVReduceLeaf(
    __ubuf__ float* dst, __ubuf__ float* src, __ubuf__ uint32_t* maskBuf, uint32_t elemPerRep, uint32_t reps)
{
    set_mask_count();
    set_vector_mask(0, static_cast<uint64_t>(elemPerRep));
    vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(dst),
              reinterpret_cast<__ubuf__ uint32_t*>(src),
              maskBuf, static_cast<uint16_t>(reps), 1U, 0U,
              static_cast<uint16_t>(elemPerRep >> 3), 0U);
    set_mask_norm();
}

__aicore__ inline void RunVReduceLeafB16(
    __ubuf__ uint16_t* dst, __ubuf__ uint16_t* src, __ubuf__ uint32_t* maskBuf, uint32_t elemPerRep, uint32_t reps)
{
    set_mask_count();
    set_vector_mask(0, static_cast<uint64_t>(elemPerRep));
    vreducev2(dst, src, reinterpret_cast<__ubuf__ uint16_t*>(maskBuf),
              static_cast<uint16_t>(reps), 1U, 0U,
              static_cast<uint16_t>(elemPerRep >> 4), 0U);
    set_mask_norm();
}

__aicore__ inline void BuildConstShiftMaskF32(
    __ubuf__ uint32_t* maskBuf, int32_t pfW, int32_t outW, int32_t rowW, int32_t nR,
    uint32_t& vrElem, uint32_t& vrReps)
{
    if (__builtin_expect(rowW <= 64, 1)) {
        if (rowW == 8) {
            const uint32_t m = (((1U << outW) - 1U) << pfW);
            const uint32_t w = m * 0x01010101U;
            maskBuf[0] = w; maskBuf[1] = w;
            vrElem = 64U; vrReps = static_cast<uint32_t>((nR + 7) >> 3);
        } else if (rowW == 16) {
            const uint32_t m = (((1U << outW) - 1U) << pfW);
            const uint32_t w = m | (m << 16);
            maskBuf[0] = w; maskBuf[1] = w;
            vrElem = 64U; vrReps = static_cast<uint32_t>((nR + 3) >> 2);
        } else if (rowW == 32) {
            const uint32_t m = (outW >= 32) ? 0xFFFFFFFFU : (((1U << outW) - 1U) << pfW);
            maskBuf[0] = m; maskBuf[1] = m;
            vrElem = 64U; vrReps = static_cast<uint32_t>((nR + 1) >> 1);
        } else {
            const uint64_t m64 = ((outW >= 64) ? ~uint64_t(0) : (((uint64_t(1) << outW) - 1ULL) << pfW));
            maskBuf[0] = static_cast<uint32_t>(m64);
            maskBuf[1] = static_cast<uint32_t>(m64 >> 32);
            vrElem = static_cast<uint32_t>(rowW); vrReps = static_cast<uint32_t>(nR);
        }
    } else {
        const int32_t nW = AlignUp8((rowW + 31) >> 5);
        const int32_t b0 = pfW, b1 = pfW + outW;
        #pragma clang loop unroll(disable)
        for (int32_t w = 0; w < nW; ++w) {
            const int32_t lo = w << 5, hi = lo + 32;
            const int32_t s = MaxI32(lo, b0), e = MinI32(hi, b1);
            maskBuf[w] = (s < e) ? (((e - s == 32) ? 0xFFFFFFFFU : ((1U << (e - s)) - 1U)) << (s - lo)) : 0U;
        }
        vrElem = static_cast<uint32_t>(rowW); vrReps = static_cast<uint32_t>(nR);
    }
}

__aicore__ inline void BuildConstShiftMaskB16(
    __ubuf__ uint32_t* maskBuf, int32_t pfW, int32_t outW, int32_t rowW, int32_t nR,
    uint32_t& vrElem, uint32_t& vrReps)
{
    if (__builtin_expect(rowW <= 64, 1)) {
        if (rowW == 16) {
            const uint32_t m = (((1U << outW) - 1U) << pfW);
            const uint32_t w = m | (m << 16);
            maskBuf[0] = w; maskBuf[1] = w; maskBuf[2] = w; maskBuf[3] = w;
            vrElem = 128U; vrReps = static_cast<uint32_t>((nR + 7) >> 3);
        } else if (rowW == 32) {
            const uint32_t m = (outW >= 32) ? 0xFFFFFFFFU : (((1U << outW) - 1U) << pfW);
            maskBuf[0] = m; maskBuf[1] = m; maskBuf[2] = m; maskBuf[3] = m;
            vrElem = 128U; vrReps = static_cast<uint32_t>((nR + 3) >> 2);
        } else if (rowW == 64) {
            const uint64_t m64 = ((outW >= 64) ? ~uint64_t(0) : (((uint64_t(1) << outW) - 1ULL) << pfW));
            const uint32_t lo = static_cast<uint32_t>(m64), hi = static_cast<uint32_t>(m64 >> 32);
            maskBuf[0] = lo; maskBuf[1] = hi; maskBuf[2] = lo; maskBuf[3] = hi;
            vrElem = 128U; vrReps = static_cast<uint32_t>((nR + 1) >> 1);
        } else {
            const uint64_t m64 = ((outW >= 64) ? ~uint64_t(0) : (((uint64_t(1) << outW) - 1ULL) << pfW));
            maskBuf[0] = static_cast<uint32_t>(m64);
            maskBuf[1] = static_cast<uint32_t>(m64 >> 32);
            vrElem = static_cast<uint32_t>(rowW); vrReps = static_cast<uint32_t>(nR);
        }
    } else {
        const int32_t nW = AlignUp8((rowW + 31) >> 5);
        const int32_t b0 = pfW, b1 = pfW + outW;
        #pragma clang loop unroll(disable)
        for (int32_t w = 0; w < nW; ++w) {
            const int32_t lo = w << 5, hi = lo + 32;
            const int32_t s = MaxI32(lo, b0), e = MinI32(hi, b1);
            maskBuf[w] = (s < e) ? (((e - s == 32) ? 0xFFFFFFFFU : ((1U << (e - s)) - 1U)) << (s - lo)) : 0U;
        }
        vrElem = static_cast<uint32_t>(rowW); vrReps = static_cast<uint32_t>(nR);
    }
}

// ============================================================================
// ENGINE 0 (OFFSET 0x0000): Sub-2KB Pure REFLECT Unaligned Leaf (Page-0 Resident!)
// ============================================================================
template <typename T, typename P>
__aicore__ inline void RunUnalRef(GM_ADDR x, GM_ADDR paddings, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    constexpr bool IS_HALF = (sizeof(T) == 2);
    constexpr int32_t lstr = 7296;
    auto const* td = reinterpret_cast<__gm__ const PadV3GradTilingData*>(tiling);
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(const_cast<__gm__ PadV3GradTilingData*>(td)), 0);
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(paddings), 0);

    const int32_t xTotal = static_cast<int32_t>(td->xTotal32);
    auto* ub      = reinterpret_cast<__ubuf__ uint8_t*>(get_imm(0));
    auto* xRawUb  = reinterpret_cast<__ubuf__ T*>(ub);                  // 16640 B (dead after gather -> fPack 33280B!)
    auto* fA      = reinterpret_cast<__ubuf__ float*>(ub + 16640U);     // 16640 B
    auto* fB      = reinterpret_cast<__ubuf__ float*>(ub + 33280U);     // 33280 B = 8320 f32
    auto* fOut    = reinterpret_cast<__ubuf__ float*>(ub + 66560U);     // 33280 B = 8320 f32
    auto* oUb     = reinterpret_cast<__ubuf__ T*>(ub + 99840U);         // 8192 B = 4096 f16
    auto* maskBuf = reinterpret_cast<__ubuf__ uint32_t*>(ub + 108032U); // 256 B
    auto* idxBase = reinterpret_cast<__ubuf__ uint32_t*>(ub + 108288U); // 88320 B = 22080 u32

    DirectLoad1D<T>(xRawUb, reinterpret_cast<__gm__ T*>(x), static_cast<uint32_t>(xTotal) * sizeof(T));
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);

    const uint32_t meta0   = td->meta0;
    const int32_t B        = static_cast<int32_t>(td->batch32);
    const int32_t inH      = static_cast<int32_t>(td->inH32);
    const int32_t inW      = static_cast<int32_t>(td->inW32);
    const int32_t outHHost = static_cast<int32_t>(td->outH32);
    const int32_t outWHost = static_cast<int32_t>(td->outW32);
    const int32_t R        = static_cast<int32_t>(meta0 & 0xFU);
    const bool contig      = ((meta0 >> 9) & 1U) != 0U;
    if constexpr (sizeof(P) == 8) {
        if (R > 4) dc_preload(reinterpret_cast<__gm__ uint64_t*>(paddings), 64);
    }

    auto const* pGm = reinterpret_cast<__gm__ const P*>(paddings);
    const int32_t pStr = contig ? 2 : 1, pBack = contig ? 1 : R;
    int32_t outerOr = 0, fi = 0;
    #pragma clang loop unroll(disable)
    for (int32_t d = 0; d < R - 2; ++d) {
        outerOr |= static_cast<int32_t>(pGm[fi]) | static_cast<int32_t>(pGm[fi + pBack]);
        fi += pStr;
    }
    const int32_t pfH = static_cast<int32_t>(pGm[fi]);
    const int32_t pbH = static_cast<int32_t>(pGm[fi + pBack]);
    fi += pStr;
    const int32_t pfW = static_cast<int32_t>(pGm[fi]);
    const int32_t pbW = static_cast<int32_t>(pGm[fi + pBack]);

    const int32_t outH = inH - pfH - pbH, outW = inW - pfW - pbW;
    const bool hPadded = (pfH | pbH) != 0, wPadded = (pfW | pbW) != 0;
    const int32_t negOr = pfH | pbH | pfW | pbW;
    if (__builtin_expect((negOr <= 0) || (outerOr != 0) || (outH != outHHost) || (outW != outWHost) ||
                         (pfH >= outH) || (pbH >= outH) || (pfW >= outW) || (pbW >= outW), 0)) {
        RunCold5<T, P>(x, paddings, y, workspace, tiling);
        return;
    }

    const int32_t maxWL = !wPadded ? 1 : ((pfW == 0 || pbW == 0 || outW <= 2 || (pfW + pbW <= outW - 2)) ? 2 : 3);
    const int32_t strideW = static_cast<int32_t>(td->hotAux0 & 0xFFFFU);
    const uint32_t aux1   = td->hotAux1;
    const int32_t totAl   = static_cast<int32_t>(aux1 & 0xFFFFU);

    constexpr uint32_t SENT_B = 4096U * 4U;
    constexpr uint64_t SENT_PAIR = (static_cast<uint64_t>(SENT_B) << 32) | static_cast<uint64_t>(SENT_B);
    uint32_t curOff = static_cast<uint32_t>(pfW * 4);
    #pragma clang loop unroll(disable)
    for (int32_t c = 0; c < strideW; ++c) {
        idxBase[c] = (c < outW) ? curOff : 0U;
        curOff += 4U;
    }
    const int32_t halfStr = strideW >> 1;
    __ubuf__ uint32_t* lyPtr = idxBase + lstr;
    #pragma clang loop unroll(disable)
    for (int32_t ly = 1; ly < maxWL; ++ly) {
        auto* t64 = reinterpret_cast<__ubuf__ uint64_t*>(lyPtr);
        #pragma clang loop unroll(disable)
        for (int32_t c = 0; c < halfStr; ++c) t64[c] = SENT_PAIR;
        lyPtr += lstr;
    }
    int32_t dc = pfW;
    #pragma clang loop unroll(disable)
    for (int32_t k = 0; k < pfW; ++k) {
        idxBase[lstr + dc] = static_cast<uint32_t>(k * 4);
        --dc;
    }
    dc = outW - 2;
    #pragma clang loop unroll(disable)
    for (int32_t k = 0; k < pbW; ++k) {
        const int32_t ly = (dc >= 1 && dc <= pfW) ? 2 : 1;
        idxBase[ly * lstr + dc] = static_cast<uint32_t>((pfW + outW + k) * 4);
        --dc;
    }

    if (outW != strideW) {
        maskBuf[0] = td->rowMask0;
        maskBuf[1] = td->rowMask1;
    }

    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);

    set_mask_norm();
    set_vector_mask(0, ~uint64_t(0));
    int32_t stEl = strideW;
    int32_t dOff = inW * 4;
    #pragma clang loop unroll(disable)
    while (stEl < totAl) {
        const int32_t rem = totAl - stEl;
        const int32_t cnt = (stEl < rem) ? stEl : rem;
        const uint8_t reps = static_cast<uint8_t>((cnt + 63) >> 6);
        auto* t = reinterpret_cast<__ubuf__ int32_t*>(idxBase);
        #pragma clang loop unroll(disable)
        for (int32_t ly = 0; ly < maxWL; ++ly) {
            vadds(t + stEl, t, dOff, reps, 1, 1, 8, 8);
            t += lstr;
        }
        pipe_barrier(PIPE_V);
        stEl <<= 1;
        dOff <<= 1;
    }
    const uint8_t alReps = static_cast<uint8_t>(aux1 >> 16);
    {
        auto* t = reinterpret_cast<__ubuf__ int32_t*>(idxBase);
        #pragma clang loop unroll(disable)
        for (int32_t ly = 0; ly < maxWL; ++ly) {
            if (ly > 0) vmins(t, t, static_cast<int32_t>(SENT_B), alReps, 1, 1, 8, 8);
            vector_dup(t + totAl, 0, 1, 1, 1, 8, 8);
            t += lstr;
        }
    }

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    __ubuf__ float* fRaw = fA;
    if constexpr (IS_HALF) {
        vconv_f162f32(fA, xRawUb, static_cast<uint8_t>((xTotal + 63) >> 6), 1, 1, 8, 4);
    } else {
        fRaw = reinterpret_cast<__ubuf__ float*>(xRawUb);
    }
    vector_dup(fRaw + 4096, 0.0f, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);

    const uint32_t rawBaseAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(fRaw));
    __ubuf__ uint32_t* gIdx = idxBase;
    #pragma clang loop unroll(disable)
    for (int32_t ly = 0; ly < maxWL; ++ly) {
        __ubuf__ uint32_t* gDst = reinterpret_cast<__ubuf__ uint32_t*>((ly == 0) ? fB : fOut);
        vgather(gDst, gIdx, rawBaseAddr, 8U, alReps);
        if (ly > 0) {
            pipe_barrier(PIPE_V);
            vadd(fB, fB, fOut, alReps, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
        }
        gIdx += lstr;
    }
    if (maxWL == 1) pipe_barrier(PIPE_V);

    if (hPadded) {
        set_vector_mask(0, (uint64_t(1) << strideW) - 1ULL);
        const uint8_t repB = static_cast<uint8_t>(B);
        const uint8_t pBU8 = (B == 1) ? 0U : static_cast<uint8_t>(td->hotAux2 >> 16);
        #pragma clang loop unroll(disable)
        for (int32_t side = 0; side < 2; ++side) {
            const int32_t cnt = (side == 0) ? pfH : pbH;
            __ubuf__ float* dPtr = fB + (pfH + ((side == 0) ? pfH : (outH - 2))) * strideW;
            __ubuf__ float* sPtr = fB + ((side == 0) ? 0 : (pfH + outH)) * strideW;
            #pragma clang loop unroll(disable)
            for (int32_t k = 0; k < cnt; ++k) {
                vadd(dPtr, dPtr, sPtr, repB, 1, 1, 1, pBU8, pBU8, pBU8);
                dPtr -= strideW;
                sPtr += strideW;
            }
            if (cnt > 0) pipe_barrier(PIPE_V);
        }
    }

    __ubuf__ float* rowSrc = fB + pfH * strideW;
    if (hPadded && B > 1) {
        auto* fPack = reinterpret_cast<__ubuf__ float*>(ub);
        const uint16_t lenBlk = static_cast<uint16_t>((outH * strideW) >> 3);
        const uint16_t gapBlk = static_cast<uint16_t>(((inH - outH) * strideW) >> 3);
        copy_ubuf_to_ubuf(fPack, rowSrc, 0, static_cast<uint16_t>(B), lenBlk, gapBlk, 0);
        if (outW != strideW || IS_HALF) pipe_barrier(PIPE_V);
        rowSrc = fPack;
    }

    __ubuf__ float* finalF = rowSrc;
    if (outW != strideW) {
        RunVReduceLeaf(fOut, rowSrc, maskBuf, td->vrElem32, td->vrReps32);
        if constexpr (IS_HALF) pipe_barrier(PIPE_V);
        finalF = fOut;
    }

    const uint32_t outTot = td->outTot32;
    if constexpr (IS_HALF) {
        set_vector_mask(0, ~uint64_t(0));
        vconv_f322f16(oUb, finalF, static_cast<uint8_t>((outTot + 63U) >> 6), 1, 1, 4, 8);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        DirectStore1D<T>(reinterpret_cast<__gm__ T*>(y), oUb, outTot * 2U);
    } else {
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        DirectStore1D<T>(reinterpret_cast<__gm__ T*>(y), reinterpret_cast<__ubuf__ T*>(finalF), outTot * 4U);
    }
}

// ============================================================================
// ENGINE 1 (PAGE-0 RESIDENT): Sub-2KB Pure REFLECT Aligned Narrow Leaf
// ============================================================================
template <typename T, typename P>
__aicore__ inline void RunAlRef(GM_ADDR x, GM_ADDR paddings, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    constexpr bool IS_HALF = (sizeof(T) == 2);
    auto const* td = reinterpret_cast<__gm__ const PadV3GradTilingData*>(tiling);
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(const_cast<__gm__ PadV3GradTilingData*>(td)), 0);
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(paddings), 0);

    const int32_t xTotal = static_cast<int32_t>(td->xTotal32);
    auto* ub      = reinterpret_cast<__ubuf__ uint8_t*>(get_imm(0));
    auto* xUb     = reinterpret_cast<__ubuf__ T*>(ub);                  // 16640 B
    auto* fA      = reinterpret_cast<__ubuf__ float*>(ub + 16640U);     // 16640 B
    auto* packUb  = reinterpret_cast<__ubuf__ float*>(ub + 33280U);     // 16640 B
    auto* trUb    = reinterpret_cast<__ubuf__ float*>(ub + 49920U);     // 49152 B
    auto* bkUb    = reinterpret_cast<__ubuf__ float*>(ub + 99072U);     // 49152 B
    auto* fOut    = reinterpret_cast<__ubuf__ float*>(ub + 148224U);    // 16640 B
    auto* oUb     = reinterpret_cast<__ubuf__ T*>(ub + 164864U);        // 8192 B
    auto* maskBuf = reinterpret_cast<__ubuf__ uint32_t*>(ub + 173056U); // 256 B

    DirectLoad1D<T>(xUb, reinterpret_cast<__gm__ T*>(x), static_cast<uint32_t>(xTotal) * sizeof(T));
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);

    const uint32_t meta0   = td->meta0;
    const int32_t B        = static_cast<int32_t>(td->batch32);
    const int32_t inH      = static_cast<int32_t>(td->inH32);
    const int32_t inW      = static_cast<int32_t>(td->inW32);
    const int32_t outHHost = static_cast<int32_t>(td->outH32);
    const int32_t outWHost = static_cast<int32_t>(td->outW32);
    const int32_t R        = static_cast<int32_t>(meta0 & 0xFU);
    const bool contig      = ((meta0 >> 9) & 1U) != 0U;
    if constexpr (sizeof(P) == 8) {
        if (R > 4) dc_preload(reinterpret_cast<__gm__ uint64_t*>(paddings), 64);
    }

    auto const* pGm = reinterpret_cast<__gm__ const P*>(paddings);
    const int32_t pStr = contig ? 2 : 1, pBack = contig ? 1 : R;
    int32_t outerOr = 0, fi = 0;
    #pragma clang loop unroll(disable)
    for (int32_t d = 0; d < R - 2; ++d) {
        outerOr |= static_cast<int32_t>(pGm[fi]) | static_cast<int32_t>(pGm[fi + pBack]);
        fi += pStr;
    }
    const int32_t pfH = static_cast<int32_t>(pGm[fi]);
    const int32_t pbH = static_cast<int32_t>(pGm[fi + pBack]);
    fi += pStr;
    const int32_t pfW = static_cast<int32_t>(pGm[fi]);
    const int32_t pbW = static_cast<int32_t>(pGm[fi + pBack]);

    const int32_t outH = inH - pfH - pbH, outW = inW - pfW - pbW;
    const int32_t negOr = pfH | pbH | pfW | pbW;
    if (__builtin_expect((negOr <= 0) || (outerOr != 0) || (outH != outHHost) || (outW != outWHost) ||
                         (pfH >= outH) || (pbH >= outH) || (pfW >= outW) || (pbW >= outW), 0)) {
        RunCold5<T, P>(x, paddings, y, workspace, tiling);
        return;
    }

    const uint32_t aux0    = td->hotAux0;
    const int32_t RAl16    = static_cast<int32_t>(aux0 & 0xFFFFU);
    const int32_t outWAl16 = static_cast<int32_t>(aux0 >> 16);
    const int32_t RAl8     = static_cast<int32_t>(td->hotAux2 & 0xFFFFU);
    const bool hPadded     = (pfH | pbH) != 0, wPadded = (pfW | pbW) != 0;
    const bool needVRed    = wPadded && (outW != outWAl16);
    if (needVRed) {
        maskBuf[0] = td->rowMask0;
        maskBuf[1] = td->rowMask1;
        set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    }

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    set_mask_norm();
    __ubuf__ float* hSrc = fA;
    if constexpr (IS_HALF) {
        set_vector_mask(0, ~uint64_t(0));
        vconv_f162f32(fA, xUb, static_cast<uint8_t>((xTotal + 63) >> 6), 1, 1, 8, 4);
        pipe_barrier(PIPE_V);
    } else {
        hSrc = reinterpret_cast<__ubuf__ float*>(xUb);
    }

    __ubuf__ float* finalF = hSrc;
    #pragma clang loop unroll(disable)
    for (int32_t pass = 0; pass < 2; ++pass) {
        const bool isH       = (pass == 0);
        __ubuf__ float* buf  = isH ? hSrc : trUb;
        const int32_t outL   = isH ? outH : outW;
        const int32_t pf     = isH ? pfH : pfW;
        const int32_t pb     = isH ? pbH : pbW;
        const int32_t rowStr = isH ? inW : RAl16;

        if ((pf | pb) != 0) {
            const uint8_t repB = isH ? static_cast<uint8_t>(B) : 1U;
            const uint8_t pBU8 = (isH && B > 1) ? static_cast<uint8_t>((inH * inW) >> 3) : 0U;
            set_vector_mask(0, (rowStr == 64) ? ~uint64_t(0) : ((uint64_t(1) << rowStr) - 1ULL));
            #pragma clang loop unroll(disable)
            for (int32_t side = 0; side < 2; ++side) {
                const int32_t cnt = (side == 0) ? pf : pb;
                __ubuf__ float* dPtr = buf + (pf + ((side == 0) ? pf : (outL - 2))) * rowStr;
                __ubuf__ float* sPtr = buf + ((side == 0) ? 0 : (pf + outL)) * rowStr;
                #pragma clang loop unroll(disable)
                for (int32_t k = 0; k < cnt; ++k) {
                    vadd(dPtr, dPtr, sPtr, repB, 1, 1, 1, pBU8, pBU8, pBU8);
                    dPtr -= rowStr;
                    sPtr += rowStr;
                }
                if (cnt > 0) pipe_barrier(PIPE_V);
            }
        }

        if (isH) {
            if (hPadded) {
                if (B == 1) {
                    hSrc = hSrc + pfH * inW;
                } else {
                    const uint16_t lenBlk = static_cast<uint16_t>((outH * inW) >> 3);
                    const uint16_t gapBlk = static_cast<uint16_t>(((inH - outH) * inW) >> 3);
                    copy_ubuf_to_ubuf(packUb, hSrc + pfH * inW, 0, static_cast<uint16_t>(B), lenBlk, gapBlk, 0);
                    if (wPadded || IS_HALF) pipe_barrier(PIPE_V);
                    hSrc = packUb;
                }
            }
            if (!wPadded) { finalF = hSrc; break; }
        }

        const int32_t nStrips   = isH ? (RAl16 >> 4) : (outWAl16 >> 4);
        const uint8_t nColBlks  = static_cast<uint8_t>(isH ? (inW >> 3) : (RAl8 >> 3));
        const int32_t dstStride = isH ? RAl16 : outWAl16;
        const uint16_t sRep     = (nColBlks > 1U) ? 1U : 0U;
        const uint16_t dRep     = (nColBlks > 1U) ? static_cast<uint16_t>(dstStride) : 0U;
        uint64_t sp             = reinterpret_cast<uint64_t>(isH ? hSrc : (trUb + pfW * RAl16));
        uint64_t dp             = reinterpret_cast<uint64_t>(isH ? trUb : bkUb);
        const uint64_t sRowB    = static_cast<uint64_t>(rowStr) * 4ULL;
        const uint64_t dRowB    = static_cast<uint64_t>(dstStride) * 4ULL;
        const uint64_t sStep    = 16ULL * sRowB;
        #pragma clang loop unroll(disable)
        for (int32_t st = 0; st < nStrips; ++st) {
            SetVaSrc16Slim(sp, sRowB);
            SetVaDst16Slim(dp, dRowB);
            scatter_vnchwconv_b32(VA0, VA2, nColBlks, dRep, sRep);
            sp += sStep;
            dp += 64ULL;
        }
        if (isH || needVRed || IS_HALF) pipe_barrier(PIPE_V);
        finalF = bkUb;
    }

    if (needVRed) {
        wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
        RunVReduceLeaf(fOut, bkUb, maskBuf, td->vrElem32, td->vrReps32);
        if constexpr (IS_HALF) pipe_barrier(PIPE_V);
        finalF = fOut;
    }

    const uint32_t outTot = td->outTot32;
    if constexpr (IS_HALF) {
        set_vector_mask(0, ~uint64_t(0));
        vconv_f322f16(oUb, finalF, static_cast<uint8_t>((outTot + 63U) >> 6), 1, 1, 4, 8);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        DirectStore1D<T>(reinterpret_cast<__gm__ T*>(y), oUb, outTot * 2U);
    } else {
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        DirectStore1D<T>(reinterpret_cast<__gm__ T*>(y), reinterpret_cast<__ubuf__ T*>(finalF), outTot * 4U);
    }
}

// ============================================================================
// ENGINE 2: Ultra-Slim Pure EDGE Unaligned Leaf (bLoop==1, lstr==5440)
// ============================================================================
template <typename T, typename P>
__aicore__ inline void RunUnalEdge(GM_ADDR x, GM_ADDR paddings, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    constexpr bool IS_HALF = (sizeof(T) == 2);
    constexpr int32_t lstr = 5440;
    auto const* td = reinterpret_cast<__gm__ const PadV3GradTilingData*>(tiling);
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(const_cast<__gm__ PadV3GradTilingData*>(td)), 0);
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(paddings), 0);

    const int32_t xTotal = static_cast<int32_t>(td->xTotal32);
    auto* ub      = reinterpret_cast<__ubuf__ uint8_t*>(get_imm(0));
    auto* xRawUb  = reinterpret_cast<__ubuf__ T*>(ub);                  // 16640 B
    auto* fA      = reinterpret_cast<__ubuf__ float*>(ub + 16640U);     // 16640 B
    auto* fB      = reinterpret_cast<__ubuf__ float*>(ub + 33280U);     // 33280 B
    auto* fOut    = reinterpret_cast<__ubuf__ float*>(ub + 66560U);     // 33280 B
    auto* oUb     = reinterpret_cast<__ubuf__ T*>(ub + 99840U);         // 8192 B
    auto* maskBuf = reinterpret_cast<__ubuf__ uint32_t*>(ub + 108032U); // 256 B
    auto* idxBase = reinterpret_cast<__ubuf__ uint32_t*>(ub + 108288U); // 88320 B

    DirectLoad1D<T>(xRawUb, reinterpret_cast<__gm__ T*>(x), static_cast<uint32_t>(xTotal) * sizeof(T));
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);

    const uint32_t meta0   = td->meta0;
    const int32_t B        = static_cast<int32_t>(td->batch32);
    const int32_t inH      = static_cast<int32_t>(td->inH32);
    const int32_t inW      = static_cast<int32_t>(td->inW32);
    const int32_t outHHost = static_cast<int32_t>(td->outH32);
    const int32_t outWHost = static_cast<int32_t>(td->outW32);
    const int32_t R        = static_cast<int32_t>(meta0 & 0xFU);
    const bool contig      = ((meta0 >> 9) & 1U) != 0U;
    if constexpr (sizeof(P) == 8) {
        if (R > 4) dc_preload(reinterpret_cast<__gm__ uint64_t*>(paddings), 64);
    }

    auto const* pGm = reinterpret_cast<__gm__ const P*>(paddings);
    const int32_t pStr = contig ? 2 : 1, pBack = contig ? 1 : R;
    int32_t outerOr = 0, fi = 0;
    #pragma clang loop unroll(disable)
    for (int32_t d = 0; d < R - 2; ++d) {
        outerOr |= static_cast<int32_t>(pGm[fi]) | static_cast<int32_t>(pGm[fi + pBack]);
        fi += pStr;
    }
    const int32_t pfH = static_cast<int32_t>(pGm[fi]);
    const int32_t pbH = static_cast<int32_t>(pGm[fi + pBack]);
    fi += pStr;
    const int32_t pfW = static_cast<int32_t>(pGm[fi]);
    const int32_t pbW = static_cast<int32_t>(pGm[fi + pBack]);

    const int32_t outH = inH - pfH - pbH, outW = inW - pfW - pbW;
    const bool hPadded = (pfH | pbH) != 0;
    const int32_t maxWL = 1 + MaxI32(pfW, pbW);
    const int32_t negOr = pfH | pbH | pfW | pbW;
    if (__builtin_expect((negOr <= 0) || (outerOr != 0) || (outH != outHHost) || (outW != outWHost) ||
                         (maxWL > 4) || (hPadded && B == 1 && (pfH > 32 || pbH > 32)), 0)) {
        RunCold5<T, P>(x, paddings, y, workspace, tiling);
        return;
    }

    const int32_t strideW = static_cast<int32_t>(td->hotAux0 & 0xFFFFU);
    const uint32_t aux1   = td->hotAux1;
    const int32_t totAl   = static_cast<int32_t>(aux1 & 0xFFFFU);

    constexpr uint32_t SENT_B = 4096U * 4U;
    constexpr uint64_t SENT_PAIR = (static_cast<uint64_t>(SENT_B) << 32) | static_cast<uint64_t>(SENT_B);
    uint32_t curOff = static_cast<uint32_t>(pfW * 4);
    #pragma clang loop unroll(disable)
    for (int32_t c = 0; c < strideW; ++c) {
        idxBase[c] = (c < outW) ? curOff : 0U;
        curOff += 4U;
    }
    const int32_t halfStr = strideW >> 1;
    __ubuf__ uint32_t* lyPtr = idxBase + lstr;
    #pragma clang loop unroll(disable)
    for (int32_t ly = 1; ly < maxWL; ++ly) {
        auto* t64 = reinterpret_cast<__ubuf__ uint64_t*>(lyPtr);
        #pragma clang loop unroll(disable)
        for (int32_t c = 0; c < halfStr; ++c) t64[c] = SENT_PAIR;
        lyPtr += lstr;
    }
    #pragma clang loop unroll(disable)
    for (int32_t k = 0; k < pfW; ++k) {
        idxBase[(1 + k) * lstr] = static_cast<uint32_t>(k * 4);
    }
    #pragma clang loop unroll(disable)
    for (int32_t k = 0; k < pbW; ++k) {
        idxBase[(1 + k) * lstr + (outW - 1)] = static_cast<uint32_t>((pfW + outW + k) * 4);
    }

    if (outW != strideW) {
        maskBuf[0] = td->rowMask0;
        maskBuf[1] = td->rowMask1;
    }

    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);

    set_mask_norm();
    set_vector_mask(0, ~uint64_t(0));
    int32_t stEl = strideW;
    int32_t dOff = inW * 4;
    #pragma clang loop unroll(disable)
    while (stEl < totAl) {
        const int32_t rem = totAl - stEl;
        const int32_t cnt = (stEl < rem) ? stEl : rem;
        const uint8_t reps = static_cast<uint8_t>((cnt + 63) >> 6);
        auto* t = reinterpret_cast<__ubuf__ int32_t*>(idxBase);
        #pragma clang loop unroll(disable)
        for (int32_t ly = 0; ly < maxWL; ++ly) {
            vadds(t + stEl, t, dOff, reps, 1, 1, 8, 8);
            t += lstr;
        }
        pipe_barrier(PIPE_V);
        stEl <<= 1;
        dOff <<= 1;
    }
    const uint8_t alReps = static_cast<uint8_t>(aux1 >> 16);
    {
        auto* t = reinterpret_cast<__ubuf__ int32_t*>(idxBase);
        #pragma clang loop unroll(disable)
        for (int32_t ly = 0; ly < maxWL; ++ly) {
            if (ly > 0) vmins(t, t, static_cast<int32_t>(SENT_B), alReps, 1, 1, 8, 8);
            vector_dup(t + totAl, 0, 1, 1, 1, 8, 8);
            t += lstr;
        }
    }

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    __ubuf__ float* fRaw = fA;
    if constexpr (IS_HALF) {
        vconv_f162f32(fA, xRawUb, static_cast<uint8_t>((xTotal + 63) >> 6), 1, 1, 8, 4);
    } else {
        fRaw = reinterpret_cast<__ubuf__ float*>(xRawUb);
    }
    vector_dup(fRaw + 4096, 0.0f, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);

    const uint32_t rawBaseAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(fRaw));
    __ubuf__ uint32_t* gIdx = idxBase;
    #pragma clang loop unroll(disable)
    for (int32_t ly = 0; ly < maxWL; ++ly) {
        __ubuf__ uint32_t* gDst = reinterpret_cast<__ubuf__ uint32_t*>((ly == 0) ? fB : fOut);
        vgather(gDst, gIdx, rawBaseAddr, 8U, alReps);
        if (ly > 0) {
            pipe_barrier(PIPE_V);
            vadd(fB, fB, fOut, alReps, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
        }
        gIdx += lstr;
    }
    if (maxWL == 1) pipe_barrier(PIPE_V);

    if (hPadded) {
        set_vector_mask(0, (uint64_t(1) << strideW) - 1ULL);
        const uint8_t repB = static_cast<uint8_t>(B);
        const uint8_t pBU8 = (B == 1) ? 0U : static_cast<uint8_t>(td->hotAux2 >> 16);
        #pragma clang loop unroll(disable)
        for (int32_t side = 0; side < 2; ++side) {
            const int32_t cnt = (side == 0) ? pfH : pbH;
            __ubuf__ float* dPtr = fB + (pfH + ((side == 0) ? 0 : (outH - 1))) * strideW;
            __ubuf__ float* sPtr = fB + ((side == 0) ? 0 : (pfH + outH)) * strideW;
            #pragma clang loop unroll(disable)
            for (int32_t k = 0; k < cnt; ++k) {
                vadd(dPtr, dPtr, sPtr, repB, 1, 1, 1, pBU8, pBU8, pBU8);
                pipe_barrier(PIPE_V);
                sPtr += strideW;
            }
        }
    }

    __ubuf__ float* rowSrc = fB + pfH * strideW;
    if (hPadded && B > 1) {
        auto* fPack = reinterpret_cast<__ubuf__ float*>(ub);
        const uint16_t lenBlk = static_cast<uint16_t>((outH * strideW) >> 3);
        const uint16_t gapBlk = static_cast<uint16_t>(((inH - outH) * strideW) >> 3);
        copy_ubuf_to_ubuf(fPack, rowSrc, 0, static_cast<uint16_t>(B), lenBlk, gapBlk, 0);
        if (outW != strideW || IS_HALF) pipe_barrier(PIPE_V);
        rowSrc = fPack;
    }

    __ubuf__ float* finalF = rowSrc;
    if (outW != strideW) {
        RunVReduceLeaf(fOut, rowSrc, maskBuf, td->vrElem32, td->vrReps32);
        if constexpr (IS_HALF) pipe_barrier(PIPE_V);
        finalF = fOut;
    }

    const uint32_t outTot = td->outTot32;
    if constexpr (IS_HALF) {
        set_vector_mask(0, ~uint64_t(0));
        vconv_f322f16(oUb, finalF, static_cast<uint8_t>((outTot + 63U) >> 6), 1, 1, 4, 8);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        DirectStore1D<T>(reinterpret_cast<__gm__ T*>(y), oUb, outTot * 2U);
    } else {
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        DirectStore1D<T>(reinterpret_cast<__gm__ T*>(y), reinterpret_cast<__ubuf__ T*>(finalF), outTot * 4U);
    }
}

// ============================================================================
// ENGINE 3: Sub-2KB Pure EDGE Aligned Narrow Leaf (inW<=64, rAl16<=64, bLoop==1)
// ============================================================================
template <typename T, typename P>
__aicore__ inline void RunAlEdge(GM_ADDR x, GM_ADDR paddings, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    constexpr bool IS_HALF = (sizeof(T) == 2);
    auto const* td = reinterpret_cast<__gm__ const PadV3GradTilingData*>(tiling);
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(const_cast<__gm__ PadV3GradTilingData*>(td)), 0);
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(paddings), 0);

    const int32_t xTotal = static_cast<int32_t>(td->xTotal32);
    auto* ub      = reinterpret_cast<__ubuf__ uint8_t*>(get_imm(0));
    auto* xUb     = reinterpret_cast<__ubuf__ T*>(ub);                  // 16640 B
    auto* fA      = reinterpret_cast<__ubuf__ float*>(ub + 16640U);     // 16640 B
    auto* packUb  = reinterpret_cast<__ubuf__ float*>(ub + 33280U);     // 16640 B
    auto* trUb    = reinterpret_cast<__ubuf__ float*>(ub + 49920U);     // 49152 B
    auto* bkUb    = reinterpret_cast<__ubuf__ float*>(ub + 99072U);     // 49152 B
    auto* fOut    = reinterpret_cast<__ubuf__ float*>(ub + 148224U);    // 16640 B
    auto* oUb     = reinterpret_cast<__ubuf__ T*>(ub + 164864U);        // 8192 B
    auto* maskBuf = reinterpret_cast<__ubuf__ uint32_t*>(ub + 173056U); // 256 B

    DirectLoad1D<T>(xUb, reinterpret_cast<__gm__ T*>(x), static_cast<uint32_t>(xTotal) * sizeof(T));
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);

    const uint32_t meta0   = td->meta0;
    const int32_t B        = static_cast<int32_t>(td->batch32);
    const int32_t inH      = static_cast<int32_t>(td->inH32);
    const int32_t inW      = static_cast<int32_t>(td->inW32);
    const int32_t outHHost = static_cast<int32_t>(td->outH32);
    const int32_t outWHost = static_cast<int32_t>(td->outW32);
    const int32_t R        = static_cast<int32_t>(meta0 & 0xFU);
    const bool contig      = ((meta0 >> 9) & 1U) != 0U;
    if constexpr (sizeof(P) == 8) {
        if (R > 4) dc_preload(reinterpret_cast<__gm__ uint64_t*>(paddings), 64);
    }

    auto const* pGm = reinterpret_cast<__gm__ const P*>(paddings);
    const int32_t pStr = contig ? 2 : 1, pBack = contig ? 1 : R;
    int32_t outerOr = 0, fi = 0;
    #pragma clang loop unroll(disable)
    for (int32_t d = 0; d < R - 2; ++d) {
        outerOr |= static_cast<int32_t>(pGm[fi]) | static_cast<int32_t>(pGm[fi + pBack]);
        fi += pStr;
    }
    const int32_t pfH = static_cast<int32_t>(pGm[fi]);
    const int32_t pbH = static_cast<int32_t>(pGm[fi + pBack]);
    fi += pStr;
    const int32_t pfW = static_cast<int32_t>(pGm[fi]);
    const int32_t pbW = static_cast<int32_t>(pGm[fi + pBack]);

    const int32_t outH = inH - pfH - pbH, outW = inW - pfW - pbW;
    const bool hPadded = (pfH | pbH) != 0, wPadded = (pfW | pbW) != 0;
    const int32_t negOr = pfH | pbH | pfW | pbW;
    if (__builtin_expect((negOr <= 0) || (outerOr != 0) || (outH != outHHost) || (outW != outWHost) ||
                         (hPadded && B == 1 && (pfH > 32 || pbH > 32)), 0)) {
        RunCold5<T, P>(x, paddings, y, workspace, tiling);
        return;
    }

    const uint32_t aux0    = td->hotAux0;
    const int32_t RAl16    = static_cast<int32_t>(aux0 & 0xFFFFU);
    const int32_t outWAl16 = static_cast<int32_t>(aux0 >> 16);
    const int32_t RAl8     = static_cast<int32_t>(td->hotAux2 & 0xFFFFU);
    const bool needVRed    = wPadded && (outW != outWAl16);
    if (needVRed) {
        maskBuf[0] = td->rowMask0;
        maskBuf[1] = td->rowMask1;
        set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    }

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    set_mask_norm();
    __ubuf__ float* hSrc = fA;
    if constexpr (IS_HALF) {
        set_vector_mask(0, ~uint64_t(0));
        vconv_f162f32(fA, xUb, static_cast<uint8_t>((xTotal + 63) >> 6), 1, 1, 8, 4);
        pipe_barrier(PIPE_V);
    } else {
        hSrc = reinterpret_cast<__ubuf__ float*>(xUb);
    }

    __ubuf__ float* finalF = hSrc;
    #pragma clang loop unroll(disable)
    for (int32_t pass = 0; pass < 2; ++pass) {
        const bool isH       = (pass == 0);
        __ubuf__ float* buf  = isH ? hSrc : trUb;
        const int32_t outL   = isH ? outH : outW;
        const int32_t pf     = isH ? pfH : pfW;
        const int32_t pb     = isH ? pbH : pbW;
        const int32_t rowStr = isH ? inW : RAl16;

        if ((pf | pb) != 0) {
            const uint8_t repB = isH ? static_cast<uint8_t>(B) : 1U;
            const uint8_t pBU8 = (isH && B > 1) ? static_cast<uint8_t>((inH * inW) >> 3) : 0U;
            set_vector_mask(0, (rowStr == 64) ? ~uint64_t(0) : ((uint64_t(1) << rowStr) - 1ULL));
            #pragma clang loop unroll(disable)
            for (int32_t side = 0; side < 2; ++side) {
                const int32_t cnt = (side == 0) ? pf : pb;
                __ubuf__ float* dPtr = buf + (pf + ((side == 0) ? 0 : (outL - 1))) * rowStr;
                __ubuf__ float* sPtr = buf + ((side == 0) ? 0 : (pf + outL)) * rowStr;
                #pragma clang loop unroll(disable)
                for (int32_t k = 0; k < cnt; ++k) {
                    vadd(dPtr, dPtr, sPtr, repB, 1, 1, 1, pBU8, pBU8, pBU8);
                    pipe_barrier(PIPE_V);
                    sPtr += rowStr;
                }
            }
        }

        if (isH) {
            if (hPadded) {
                if (B == 1) {
                    hSrc = hSrc + pfH * inW;
                } else {
                    const uint16_t lenBlk = static_cast<uint16_t>((outH * inW) >> 3);
                    const uint16_t gapBlk = static_cast<uint16_t>(((inH - outH) * inW) >> 3);
                    copy_ubuf_to_ubuf(packUb, hSrc + pfH * inW, 0, static_cast<uint16_t>(B), lenBlk, gapBlk, 0);
                    if (wPadded || IS_HALF) pipe_barrier(PIPE_V);
                    hSrc = packUb;
                }
            }
            if (!wPadded) { finalF = hSrc; break; }
        }

        const int32_t nStrips   = isH ? (RAl16 >> 4) : (outWAl16 >> 4);
        const uint8_t nColBlks  = static_cast<uint8_t>(isH ? (inW >> 3) : (RAl8 >> 3));
        const int32_t dstStride = isH ? RAl16 : outWAl16;
        const uint16_t sRep     = (nColBlks > 1U) ? 1U : 0U;
        const uint16_t dRep     = (nColBlks > 1U) ? static_cast<uint16_t>(dstStride) : 0U;
        uint64_t sp             = reinterpret_cast<uint64_t>(isH ? hSrc : (trUb + pfW * RAl16));
        uint64_t dp             = reinterpret_cast<uint64_t>(isH ? trUb : bkUb);
        const uint64_t sRowB    = static_cast<uint64_t>(rowStr) * 4ULL;
        const uint64_t dRowB    = static_cast<uint64_t>(dstStride) * 4ULL;
        const uint64_t sStep    = 16ULL * sRowB;
        #pragma clang loop unroll(disable)
        for (int32_t st = 0; st < nStrips; ++st) {
            SetVaSrc16Slim(sp, sRowB);
            SetVaDst16Slim(dp, dRowB);
            scatter_vnchwconv_b32(VA0, VA2, nColBlks, dRep, sRep);
            sp += sStep;
            dp += 64ULL;
        }
        if (isH || needVRed || IS_HALF) pipe_barrier(PIPE_V);
        finalF = bkUb;
    }

    if (needVRed) {
        wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
        RunVReduceLeaf(fOut, bkUb, maskBuf, td->vrElem32, td->vrReps32);
        if constexpr (IS_HALF) pipe_barrier(PIPE_V);
        finalF = fOut;
    }

    const uint32_t outTot = td->outTot32;
    if constexpr (IS_HALF) {
        set_vector_mask(0, ~uint64_t(0));
        vconv_f322f16(oUb, finalF, static_cast<uint8_t>((outTot + 63U) >> 6), 1, 1, 4, 8);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        DirectStore1D<T>(reinterpret_cast<__gm__ T*>(y), oUb, outTot * 2U);
    } else {
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        DirectStore1D<T>(reinterpret_cast<__gm__ T*>(y), reinterpret_cast<__ubuf__ T*>(finalF), outTot * 4U);
    }
}

// ============================================================================
template <typename T, typename P>
__aicore__ inline void RunAlSymCirc(GM_ADDR x, GM_ADDR paddings, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    constexpr bool IS_HALF = (sizeof(T) == 2);
    auto const* td = reinterpret_cast<__gm__ const PadV3GradTilingData*>(tiling);
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(const_cast<__gm__ PadV3GradTilingData*>(td)), 0);
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(paddings), 0);

    const int32_t xTotal = static_cast<int32_t>(td->xTotal32);
    auto* ub      = reinterpret_cast<__ubuf__ uint8_t*>(get_imm(0));
    auto* xUb     = reinterpret_cast<__ubuf__ T*>(ub);                  // 16640 B
    auto* fA      = reinterpret_cast<__ubuf__ float*>(ub + 16640U);     // 16640 B
    auto* packUb  = reinterpret_cast<__ubuf__ float*>(ub + 33280U);     // 16640 B
    auto* trUb    = reinterpret_cast<__ubuf__ float*>(ub + 49920U);     // 49152 B
    auto* bkUb    = reinterpret_cast<__ubuf__ float*>(ub + 99072U);     // 49152 B
    auto* fOut    = reinterpret_cast<__ubuf__ float*>(ub + 148224U);    // 16640 B
    auto* oUb     = reinterpret_cast<__ubuf__ T*>(ub + 164864U);        // 8192 B
    auto* maskBuf = reinterpret_cast<__ubuf__ uint32_t*>(ub + 173056U); // 256 B

    DirectLoad1D<T>(xUb, reinterpret_cast<__gm__ T*>(x), static_cast<uint32_t>(xTotal) * sizeof(T));
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);

    const uint32_t meta0   = td->meta0;
    const int32_t B        = static_cast<int32_t>(td->batch32);
    const int32_t inH      = static_cast<int32_t>(td->inH32);
    const int32_t inW      = static_cast<int32_t>(td->inW32);
    const int32_t outHHost = static_cast<int32_t>(td->outH32);
    const int32_t outWHost = static_cast<int32_t>(td->outW32);
    const int32_t R        = static_cast<int32_t>(meta0 & 0xFU);
    const uint32_t mode    = (meta0 >> 4) & 0xFU;
    const bool contig      = ((meta0 >> 9) & 1U) != 0U;
    if constexpr (sizeof(P) == 8) {
        if (R > 4) dc_preload(reinterpret_cast<__gm__ uint64_t*>(paddings), 64);
    }

    auto const* pGm = reinterpret_cast<__gm__ const P*>(paddings);
    const int32_t pStr = contig ? 2 : 1, pBack = contig ? 1 : R;
    int32_t outerOr = 0, fi = 0;
    #pragma clang loop unroll(disable)
    for (int32_t d = 0; d < R - 2; ++d) {
        outerOr |= static_cast<int32_t>(pGm[fi]) | static_cast<int32_t>(pGm[fi + pBack]);
        fi += pStr;
    }
    const int32_t pfH = static_cast<int32_t>(pGm[fi]);
    const int32_t pbH = static_cast<int32_t>(pGm[fi + pBack]);
    fi += pStr;
    const int32_t pfW = static_cast<int32_t>(pGm[fi]);
    const int32_t pbW = static_cast<int32_t>(pGm[fi + pBack]);

    const int32_t outH = inH - pfH - pbH, outW = inW - pfW - pbW;
    const int32_t negOr = pfH | pbH | pfW | pbW;
    if (__builtin_expect((negOr <= 0) || (outerOr != 0) || (outH != outHHost) || (outW != outWHost) ||
                         (pfH > outH) || (pbH > outH) || (pfW > outW) || (pbW > outW), 0)) {
        RunCold5<T, P>(x, paddings, y, workspace, tiling);
        return;
    }

    const uint32_t aux0    = td->hotAux0;
    const int32_t RAl16    = static_cast<int32_t>(aux0 & 0xFFFFU);
    const int32_t outWAl16 = static_cast<int32_t>(aux0 >> 16);
    const int32_t RAl8     = static_cast<int32_t>(td->hotAux2 & 0xFFFFU);
    const bool isCirc      = (mode == MODE_CIRCULAR);
    const bool hPadded     = (pfH | pbH) != 0, wPadded = (pfW | pbW) != 0;
    const bool needVRed    = wPadded && (outW != outWAl16);
    if (needVRed) {
        maskBuf[0] = td->rowMask0;
        maskBuf[1] = td->rowMask1;
        set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    }

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    set_mask_norm();
    __ubuf__ float* hSrc = fA;
    if constexpr (IS_HALF) {
        set_vector_mask(0, ~uint64_t(0));
        vconv_f162f32(fA, xUb, static_cast<uint8_t>((xTotal + 63) >> 6), 1, 1, 8, 4);
        pipe_barrier(PIPE_V);
    } else {
        hSrc = reinterpret_cast<__ubuf__ float*>(xUb);
    }

    __ubuf__ float* finalF = hSrc;
    #pragma clang loop unroll(disable)
    for (int32_t pass = 0; pass < 2; ++pass) {
        const bool isH       = (pass == 0);
        __ubuf__ float* buf  = isH ? hSrc : trUb;
        const int32_t outL   = isH ? outH : outW;
        const int32_t pf     = isH ? pfH : pfW;
        const int32_t pb     = isH ? pbH : pbW;
        const int32_t rowStr = isH ? inW : RAl16;

        if ((pf | pb) != 0) {
            const uint8_t repB = isH ? static_cast<uint8_t>(B) : 1U;
            const uint8_t pBU8 = (isH && B > 1) ? static_cast<uint8_t>((inH * inW) >> 3) : 0U;
            const int32_t f0   = isCirc ? (outL - pf) : (pf - 1);
            const int32_t b0   = isCirc ? 0 : (outL - 1);
            const int32_t dInc = isCirc ? rowStr : -rowStr;
            set_vector_mask(0, (rowStr == 64) ? ~uint64_t(0) : ((uint64_t(1) << rowStr) - 1ULL));
            #pragma clang loop unroll(disable)
            for (int32_t side = 0; side < 2; ++side) {
                const int32_t cnt = (side == 0) ? pf : pb;
                __ubuf__ float* dPtr = buf + (pf + ((side == 0) ? f0 : b0)) * rowStr;
                __ubuf__ float* sPtr = buf + ((side == 0) ? 0 : (pf + outL)) * rowStr;
                #pragma clang loop unroll(disable)
                for (int32_t k = 0; k < cnt; ++k) {
                    vadd(dPtr, dPtr, sPtr, repB, 1, 1, 1, pBU8, pBU8, pBU8);
                    dPtr += dInc;
                    sPtr += rowStr;
                }
                if (cnt > 0) pipe_barrier(PIPE_V);
            }
        }

        if (isH) {
            if (hPadded) {
                if (B == 1) {
                    hSrc = hSrc + pfH * inW;
                } else {
                    const uint16_t lenBlk = static_cast<uint16_t>((outH * inW) >> 3);
                    const uint16_t gapBlk = static_cast<uint16_t>(((inH - outH) * inW) >> 3);
                    copy_ubuf_to_ubuf(packUb, hSrc + pfH * inW, 0, static_cast<uint16_t>(B), lenBlk, gapBlk, 0);
                    if (wPadded || IS_HALF) pipe_barrier(PIPE_V);
                    hSrc = packUb;
                }
            }
            if (!wPadded) { finalF = hSrc; break; }
        }

        const int32_t nStrips   = isH ? (RAl16 >> 4) : (outWAl16 >> 4);
        const uint8_t nColBlks  = static_cast<uint8_t>(isH ? (inW >> 3) : (RAl8 >> 3));
        const int32_t dstStride = isH ? RAl16 : outWAl16;
        const uint16_t sRep     = (nColBlks > 1U) ? 1U : 0U;
        const uint16_t dRep     = (nColBlks > 1U) ? static_cast<uint16_t>(dstStride) : 0U;
        uint64_t sp             = reinterpret_cast<uint64_t>(isH ? hSrc : (trUb + pfW * RAl16));
        uint64_t dp             = reinterpret_cast<uint64_t>(isH ? trUb : bkUb);
        const uint64_t sRowB    = static_cast<uint64_t>(rowStr) * 4ULL;
        const uint64_t dRowB    = static_cast<uint64_t>(dstStride) * 4ULL;
        const uint64_t sStep    = 16ULL * sRowB;
        #pragma clang loop unroll(disable)
        for (int32_t st = 0; st < nStrips; ++st) {
            SetVaSrc16Slim(sp, sRowB);
            SetVaDst16Slim(dp, dRowB);
            scatter_vnchwconv_b32(VA0, VA2, nColBlks, dRep, sRep);
            sp += sStep;
            dp += 64ULL;
        }
        if (isH || needVRed || IS_HALF) pipe_barrier(PIPE_V);
        finalF = bkUb;
    }

    if (needVRed) {
        wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
        RunVReduceLeaf(fOut, bkUb, maskBuf, td->vrElem32, td->vrReps32);
        if constexpr (IS_HALF) pipe_barrier(PIPE_V);
        finalF = fOut;
    }

    const uint32_t outTot = td->outTot32;
    if constexpr (IS_HALF) {
        set_vector_mask(0, ~uint64_t(0));
        vconv_f322f16(oUb, finalF, static_cast<uint8_t>((outTot + 63U) >> 6), 1, 1, 4, 8);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        DirectStore1D<T>(reinterpret_cast<__gm__ T*>(y), oUb, outTot * 2U);
    } else {
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        DirectStore1D<T>(reinterpret_cast<__gm__ T*>(y), reinterpret_cast<__ubuf__ T*>(finalF), outTot * 4U);
    }
}

// ============================================================================
// ENGINE 2: V29a Ultra-Slim Host-Precomputed True-Leaf Unaligned VNCHWCONV Engine
// ============================================================================
// ENGINE 8: Ultra-Slim Cost-Model-Gated Zero-VNCHWCONV Rescue Leaf (strideW<=64, REF/EDGE!)
//   - Rescues outH==1, totAl in (7232..8192], EDGE totAl in (5376..8192], and outW in [33..64]!
//   - Strictly single-mask (strideW<=64) -> ~2.25 KB, ZERO bloat to _0.._7!
// ============================================================================
template <typename T, typename P>
__aicore__ inline void RunUnalFastRescue(GM_ADDR x, GM_ADDR paddings, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    constexpr bool IS_HALF = (sizeof(T) == 2);
    auto const* td = reinterpret_cast<__gm__ const PadV3GradTilingData*>(tiling);
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(const_cast<__gm__ PadV3GradTilingData*>(td)), 0);
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(paddings), 0);

    const int32_t xTotal = static_cast<int32_t>(td->xTotal32);
    auto* ub      = reinterpret_cast<__ubuf__ uint8_t*>(get_imm(0));
    auto* xRawUb  = reinterpret_cast<__ubuf__ T*>(ub);                  // 16640 B (aliases fPack 33280B after gather!)
    auto* fA      = reinterpret_cast<__ubuf__ float*>(ub + 16640U);     // 16640 B
    auto* fB      = reinterpret_cast<__ubuf__ float*>(ub + 33280U);     // 33280 B = 8320 f32
    auto* fOut    = reinterpret_cast<__ubuf__ float*>(ub + 66560U);     // 33280 B = 8320 f32
    auto* oUb     = reinterpret_cast<__ubuf__ T*>(ub + 99840U);         // 8192 B = 4096 f16
    auto* maskBuf = reinterpret_cast<__ubuf__ uint32_t*>(ub + 108032U); // 256 B
    auto* idxBase = reinterpret_cast<__ubuf__ uint32_t*>(ub + 108288U); // 88320 B = 22080 u32

    DirectLoad1D<T>(xRawUb, reinterpret_cast<__gm__ T*>(x), static_cast<uint32_t>(xTotal) * sizeof(T));
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);

    const uint32_t meta0   = td->meta0;
    const int32_t B        = static_cast<int32_t>(td->batch32);
    const int32_t inH      = static_cast<int32_t>(td->inH32);
    const int32_t inW      = static_cast<int32_t>(td->inW32);
    const int32_t outHHost = static_cast<int32_t>(td->outH32);
    const int32_t outWHost = static_cast<int32_t>(td->outW32);
    const int32_t R        = static_cast<int32_t>(meta0 & 0xFU);
    const uint32_t mode    = (meta0 >> 4) & 0xFU;
    const bool contig      = ((meta0 >> 9) & 1U) != 0U;
    if constexpr (sizeof(P) == 8) {
        if (R > 4) dc_preload(reinterpret_cast<__gm__ uint64_t*>(paddings), 64);
    }

    auto const* pGm = reinterpret_cast<__gm__ const P*>(paddings);
    const int32_t pStr = contig ? 2 : 1, pBack = contig ? 1 : R;
    int32_t outerOr = 0, fi = 0;
    #pragma clang loop unroll(disable)
    for (int32_t d = 0; d < R - 2; ++d) {
        outerOr |= static_cast<int32_t>(pGm[fi]) | static_cast<int32_t>(pGm[fi + pBack]);
        fi += pStr;
    }
    const int32_t pfH = static_cast<int32_t>(pGm[fi]);
    const int32_t pbH = static_cast<int32_t>(pGm[fi + pBack]);
    fi += pStr;
    const int32_t pfW = static_cast<int32_t>(pGm[fi]);
    const int32_t pbW = static_cast<int32_t>(pGm[fi + pBack]);

    const int32_t outH = inH - pfH - pbH, outW = inW - pfW - pbW;
    const bool isEdg   = (mode == MODE_EDGE);
    const bool hPadded = (pfH | pbH) != 0, wPadded = (pfW | pbW) != 0;
    const bool hEdge   = isEdg || (outH == 1);
    const bool singleH = hEdge || (pfH < outH && pbH < outH);
    const bool singleW = isEdg || (pfW < outW && pbW < outW);
    const int32_t maxWL = !wPadded ? 1 : (isEdg ? (1 + MaxI32(pfW, pbW))
                                                : ((pfW == 0 || pbW == 0 || outW <= 2 || (pfW + pbW <= outW - 2)) ? 2 : 3));
    const int32_t strideW = static_cast<int32_t>(td->hotAux0 & 0xFFFFU);
    const uint32_t aux1   = td->hotAux1;
    const int32_t totAl   = static_cast<int32_t>(aux1 & 0xFFFFU);
    const int32_t lstr    = (maxWL <= 2) ? 10880 : ((maxWL == 3) ? 7296 : 5440);
    const int32_t negOr   = pfH | pbH | pfW | pbW;

    if (__builtin_expect((negOr <= 0) || (outerOr != 0) || (outH != outHHost) || (outW != outWHost) ||
                         !singleH || !singleW || (maxWL > 4) || (totAl > (lstr - 64)) ||
                         (hPadded && hEdge && B == 1 && (pfH > 32 || pbH > 32)), 0)) {
        RunCold5<T, P>(x, paddings, y, workspace, tiling);
        return;
    }

    constexpr uint32_t SENT_B = 4096U * 4U;
    constexpr uint64_t SENT_PAIR = (static_cast<uint64_t>(SENT_B) << 32) | static_cast<uint64_t>(SENT_B);
    uint32_t curOff = static_cast<uint32_t>(pfW * 4);
    #pragma clang loop unroll(disable)
    for (int32_t c = 0; c < strideW; ++c) {
        idxBase[c] = (c < outW) ? curOff : 0U;
        curOff += 4U;
    }
    const int32_t halfStr = strideW >> 1;
    __ubuf__ uint32_t* lyPtr = idxBase + lstr;
    #pragma clang loop unroll(disable)
    for (int32_t ly = 1; ly < maxWL; ++ly) {
        auto* t64 = reinterpret_cast<__ubuf__ uint64_t*>(lyPtr);
        #pragma clang loop unroll(disable)
        for (int32_t c = 0; c < halfStr; ++c) t64[c] = SENT_PAIR;
        lyPtr += lstr;
    }
    if (!isEdg) {
        int32_t dc = pfW;
        #pragma clang loop unroll(disable)
        for (int32_t k = 0; k < pfW; ++k) {
            idxBase[lstr + dc] = static_cast<uint32_t>(k * 4);
            --dc;
        }
        dc = outW - 2;
        #pragma clang loop unroll(disable)
        for (int32_t k = 0; k < pbW; ++k) {
            const int32_t ly = (dc >= 1 && dc <= pfW) ? 2 : 1;
            idxBase[ly * lstr + dc] = static_cast<uint32_t>((pfW + outW + k) * 4);
            --dc;
        }
    } else {
        #pragma clang loop unroll(disable)
        for (int32_t k = 0; k < pfW; ++k) idxBase[(1 + k) * lstr] = static_cast<uint32_t>(k * 4);
        #pragma clang loop unroll(disable)
        for (int32_t k = 0; k < pbW; ++k) idxBase[(1 + k) * lstr + (outW - 1)] = static_cast<uint32_t>((pfW + outW + k) * 4);
    }

    if (outW != strideW) {
        maskBuf[0] = td->rowMask0;
        maskBuf[1] = td->rowMask1;
    }

    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);

    set_mask_norm();
    set_vector_mask(0, ~uint64_t(0));
    int32_t stEl = strideW;
    int32_t dOff = inW * 4;
    #pragma clang loop unroll(disable)
    while (stEl < totAl) {
        const int32_t rem = totAl - stEl;
        const int32_t cnt = (stEl < rem) ? stEl : rem;
        const uint8_t reps = static_cast<uint8_t>((cnt + 63) >> 6);
        auto* t = reinterpret_cast<__ubuf__ int32_t*>(idxBase);
        #pragma clang loop unroll(disable)
        for (int32_t ly = 0; ly < maxWL; ++ly) {
            vadds(t + stEl, t, dOff, reps, 1, 1, 8, 8);
            t += lstr;
        }
        pipe_barrier(PIPE_V);
        stEl <<= 1;
        dOff <<= 1;
    }
    const uint8_t alReps = static_cast<uint8_t>(aux1 >> 16);
    {
        auto* t = reinterpret_cast<__ubuf__ int32_t*>(idxBase);
        #pragma clang loop unroll(disable)
        for (int32_t ly = 0; ly < maxWL; ++ly) {
            if (ly > 0) vmins(t, t, static_cast<int32_t>(SENT_B), alReps, 1, 1, 8, 8);
            if ((totAl & 63) != 0) vector_dup(t + totAl, 0, 1, 1, 1, 8, 8);
            t += lstr;
        }
    }

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    __ubuf__ float* fRaw = fA;
    if constexpr (IS_HALF) {
        vconv_f162f32(fA, xRawUb, static_cast<uint8_t>((xTotal + 63) >> 6), 1, 1, 8, 4);
    } else {
        fRaw = reinterpret_cast<__ubuf__ float*>(xRawUb);
    }
    vector_dup(fRaw + 4096, 0.0f, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);

    const uint32_t rawBaseAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(fRaw));
    __ubuf__ uint32_t* gIdx = idxBase;
    #pragma clang loop unroll(disable)
    for (int32_t ly = 0; ly < maxWL; ++ly) {
        __ubuf__ uint32_t* gDst = reinterpret_cast<__ubuf__ uint32_t*>((ly == 0) ? fB : fOut);
        vgather(gDst, gIdx, rawBaseAddr, 8U, alReps);
        if (ly > 0) {
            pipe_barrier(PIPE_V);
            vadd(fB, fB, fOut, alReps, 1, 1, 1, 8, 8, 8);
            if ((ly + 1 < maxWL) || hPadded || (outW != strideW) || IS_HALF) pipe_barrier(PIPE_V);
        }
        gIdx += lstr;
    }
    if (maxWL == 1 && (hPadded || (outW != strideW) || IS_HALF)) pipe_barrier(PIPE_V);

    if (hPadded) {
        set_vector_mask(0, (strideW == 64) ? ~uint64_t(0) : ((uint64_t(1) << strideW) - 1ULL));
        const uint32_t aux2 = td->hotAux2;
        const int32_t planeAl = static_cast<int32_t>(aux2 & 0xFFFFU);
        const int32_t pBlks   = static_cast<int32_t>(aux2 >> 16);
        const bool batchVec   = (B == 1) || (pBlks <= 255);
        const int32_t bLoop   = batchVec ? 1 : B;
        const uint8_t repB    = batchVec ? static_cast<uint8_t>(B) : 1U;
        const uint8_t pBU8    = (B == 1 || !batchVec) ? 0U : static_cast<uint8_t>(pBlks);
        const int32_t hF0     = hEdge ? 0 : pfH;
        const int32_t hB0     = hEdge ? (outH - 1) : (outH - 2);
        const int32_t dInc    = hEdge ? 0 : -strideW;
        __ubuf__ float* base  = fB;
        #pragma clang loop unroll(disable)
        for (int32_t b = 0; b < bLoop; ++b) {
            #pragma clang loop unroll(disable)
            for (int32_t side = 0; side < 2; ++side) {
                const int32_t cnt = (side == 0) ? pfH : pbH;
                __ubuf__ float* dPtr = base + (pfH + ((side == 0) ? hF0 : hB0)) * strideW;
                __ubuf__ float* sPtr = base + ((side == 0) ? 0 : (pfH + outH)) * strideW;
                #pragma clang loop unroll(disable)
                for (int32_t k = 0; k < cnt; ++k) {
                    vadd(dPtr, dPtr, sPtr, repB, 1, 1, 1, pBU8, pBU8, pBU8);
                    if (hEdge) pipe_barrier(PIPE_V);
                    dPtr += dInc;
                    sPtr += strideW;
                }
                if (cnt > 0 && !hEdge) pipe_barrier(PIPE_V);
            }
            base += planeAl;
        }
    }

    __ubuf__ float* rowSrc = fB + pfH * strideW;
    if (hPadded && B > 1) {
        auto* fPack = reinterpret_cast<__ubuf__ float*>(ub);
        const uint16_t lenBlk = static_cast<uint16_t>((outH * strideW) >> 3);
        const uint16_t gapBlk = static_cast<uint16_t>(((inH - outH) * strideW) >> 3);
        copy_ubuf_to_ubuf(fPack, rowSrc, 0, static_cast<uint16_t>(B), lenBlk, gapBlk, 0);
        if (outW != strideW || IS_HALF) pipe_barrier(PIPE_V);
        rowSrc = fPack;
    }

    __ubuf__ float* finalF = rowSrc;
    if (outW != strideW) {
        RunVReduceLeaf(fOut, rowSrc, maskBuf, td->vrElem32, td->vrReps32);
        if constexpr (IS_HALF) pipe_barrier(PIPE_V);
        finalF = fOut;
    }

    const uint32_t outTot = td->outTot32;
    if constexpr (IS_HALF) {
        set_vector_mask(0, ~uint64_t(0));
        vconv_f322f16(oUb, finalF, static_cast<uint8_t>((outTot + 63U) >> 6), 1, 1, 4, 8);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        DirectStore1D<T>(reinterpret_cast<__gm__ T*>(y), oUb, outTot * 2U);
    } else {
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        DirectStore1D<T>(reinterpret_cast<__gm__ T*>(y), reinterpret_cast<__ubuf__ T*>(finalF), outTot * 4U);
    }
}

// ============================================================================
// ENGINE 9: Slimmed Unaligned VNCHWCONV Leaf (FP32/tail barrier elision + binary-tree outW==1 + narrow paired EDGE!)
// ============================================================================
template <typename T, typename P>
__aicore__ inline void RunUnalVnchw(GM_ADDR x, GM_ADDR paddings, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    constexpr bool IS_HALF = (sizeof(T) == 2);
    auto const* td = reinterpret_cast<__gm__ const PadV3GradTilingData*>(tiling);
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(const_cast<__gm__ PadV3GradTilingData*>(td)), 0);
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(paddings), 0);

    const int32_t xTotal = static_cast<int32_t>(td->xTotal32);
    auto* ub      = reinterpret_cast<__ubuf__ uint8_t*>(get_imm(0));
    auto* xUb     = reinterpret_cast<__ubuf__ T*>(ub);                  // 16640 B (aliases packUb/bkUb after gather!)
    auto* fA      = reinterpret_cast<__ubuf__ float*>(ub + 16640U);     // 16640 B
    auto* fB      = reinterpret_cast<__ubuf__ float*>(ub + 33280U);     // 32768 B = 8192 f32
    auto* trUb    = reinterpret_cast<__ubuf__ float*>(ub + 66048U);     // 49152 B = 12288 f32 (aliases idxUb 32KB!)
    auto* fOut    = reinterpret_cast<__ubuf__ float*>(ub + 115200U);    // 16640 B
    auto* oUb     = reinterpret_cast<__ubuf__ T*>(ub + 131840U);        // 8192 B
    auto* maskBuf = reinterpret_cast<__ubuf__ uint32_t*>(ub + 140032U); // 256 B

    DirectLoad1D<T>(xUb, reinterpret_cast<__gm__ T*>(x), static_cast<uint32_t>(xTotal) * sizeof(T));
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);

    const uint32_t meta0   = td->meta0;
    const int32_t B        = static_cast<int32_t>(td->batch32);
    const int32_t inH      = static_cast<int32_t>(td->inH32);
    const int32_t inW      = static_cast<int32_t>(td->inW32);
    const int32_t outHHost = static_cast<int32_t>(td->outH32);
    const int32_t outWHost = static_cast<int32_t>(td->outW32);
    const int32_t R        = static_cast<int32_t>(meta0 & 0xFU);
    const uint32_t mode    = (meta0 >> 4) & 0xFU;
    const bool contig      = ((meta0 >> 9) & 1U) != 0U;
    if constexpr (sizeof(P) == 8) {
        if (R > 4) dc_preload(reinterpret_cast<__gm__ uint64_t*>(paddings), 64);
    }

    auto const* pGm = reinterpret_cast<__gm__ const P*>(paddings);
    const int32_t pStr = contig ? 2 : 1, pBack = contig ? 1 : R;
    int32_t outerOr = 0;
    int32_t fi = 0;
    #pragma clang loop unroll(disable)
    for (int32_t d = 0; d < R - 2; ++d) {
        outerOr |= static_cast<int32_t>(pGm[fi]) | static_cast<int32_t>(pGm[fi + pBack]);
        fi += pStr;
    }
    const int32_t pfH = static_cast<int32_t>(pGm[fi]);
    const int32_t pbH = static_cast<int32_t>(pGm[fi + pBack]);
    fi += pStr;
    const int32_t pfW = static_cast<int32_t>(pGm[fi]);
    const int32_t pbW = static_cast<int32_t>(pGm[fi + pBack]);

    const int32_t outH = inH - pfH - pbH, outW = inW - pfW - pbW;
    const uint32_t aux0    = td->hotAux0;
    const uint32_t aux1    = td->hotAux1;
    const uint32_t aux2    = td->hotAux2;
    const int32_t RAl16    = static_cast<int32_t>(aux0 & 0xFFFFU);
    const int32_t outWAl16 = static_cast<int32_t>(aux0 >> 16);
    const int32_t inWAl    = static_cast<int32_t>(aux1 & 0xFFFFU);
    const int32_t RAl8     = static_cast<int32_t>(aux2 & 0xFFFFU);
    const int32_t packW    = static_cast<int32_t>(aux2 >> 16);
    const bool hPadded = (pfH | pbH) != 0, wPadded = (pfW | pbW) != 0;
    const int32_t limH = (mode == 2U) ? (outH - 1) : outH;
    const int32_t limW = (mode == 2U) ? (outW - 1) : outW;
    const bool singleH = (mode == 1U) || (outH == 1) || (pfH <= limH && pbH <= limH);
    const bool singleW = (mode == 1U) || (outW == 1) || (pfW <= limW && pbW <= limW);
    const int32_t negOr = pfH | pbH | pfW | pbW;

    if (__builtin_expect((negOr <= 0) || (outerOr != 0) || (outH != outHHost) || (outW != outWHost) ||
                         !singleH || !singleW ||
                         (hPadded && ((mode == 1U) || (outH == 1)) && B == 1 && (pfH > 32 || pbH > 32)) ||
                         (wPadded && outW > 1 && (pfW + outWAl16) * RAl16 > 12288), 0)) {
        RunCold5<T, P>(x, paddings, y, workspace, tiling);
        return;
    }

    auto* idxUb = reinterpret_cast<__ubuf__ uint32_t*>(trUb);
    #pragma clang loop unroll(disable)
    for (int32_t c = 0; c < 8; ++c) {
        idxUb[c] = (c < inW) ? static_cast<uint32_t>(c * 4) : 0U;
    }

    const bool needVRed = (outW != packW) && !(wPadded && outW == 1);
    if (needVRed) {
        if (__builtin_expect(packW <= 64, 1)) {
            maskBuf[0] = td->rowMask0;
            maskBuf[1] = td->rowMask1;
        } else {
            const int32_t nW = AlignUp8((packW + 31) >> 5);
            #pragma clang loop unroll(disable)
            for (int32_t w = 0; w < nW; ++w) {
                const int32_t rem = outW - (w << 5);
                maskBuf[w] = (rem >= 32) ? 0xFFFFFFFFU : ((rem > 0) ? ((1U << rem) - 1U) : 0U);
            }
        }
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);

    set_mask_norm();
    set_vector_mask(0, ~uint64_t(0));
    auto* idxI = reinterpret_cast<__ubuf__ int32_t*>(idxUb);
    if (inWAl > 8) {
        #pragma clang loop unroll(disable)
        for (int32_t st = 8; st < inWAl; st <<= 1) {
            const int32_t rem = inWAl - st;
            const int32_t cnt = (st < rem) ? st : rem;
            vadds(idxI + st, idxI, st * 4, static_cast<uint8_t>((cnt + 63) >> 6), 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
        }
        vmins(idxI, idxI, (inW - 1) * 4, static_cast<uint8_t>((inWAl + 63) >> 6), 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
    const int32_t totInAl = B * inH * inWAl;
    int32_t stEl = inWAl;
    int32_t dOff = inW * 4;
    #pragma clang loop unroll(disable)
    while (stEl < totInAl) {
        const int32_t rem = totInAl - stEl;
        const int32_t cnt = (stEl < rem) ? stEl : rem;
        vadds(idxI + stEl, idxI, dOff, static_cast<uint8_t>((cnt + 63) >> 6), 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        stEl <<= 1;
        dOff <<= 1;
    }
    const bool needIdxTail = ((totInAl & 63) != 0);
    if (needIdxTail) vector_dup(idxI + totInAl, 0, 1, 1, 1, 8, 8);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    __ubuf__ float* fRaw = fA;
    if constexpr (IS_HALF) {
        vconv_f162f32(fA, xUb, static_cast<uint8_t>((xTotal + 63) >> 6), 1, 1, 8, 4);
        pipe_barrier(PIPE_V);
    } else {
        fRaw = reinterpret_cast<__ubuf__ float*>(xUb);
        if (needIdxTail) pipe_barrier(PIPE_V);
    }

    vgather(reinterpret_cast<__ubuf__ uint32_t*>(fB), idxUb,
            static_cast<uint32_t>(reinterpret_cast<uint64_t>(fRaw)), 8U,
            static_cast<uint8_t>((totInAl + 63) >> 6));
    pipe_barrier(PIPE_V);

    auto* bkUb = reinterpret_cast<__ubuf__ float*>(ub); // 66048 B = 16512 f32, disjoint from trUb!
    __ubuf__ float* hSrc = fB;
    __ubuf__ float* finalF = fB;

    #pragma clang loop unroll(disable)
    for (int32_t pass = 0; pass < 2; ++pass) {
        const bool isH       = (pass == 0);
        __ubuf__ float* buf  = isH ? hSrc : trUb;
        const int32_t bCnt   = isH ? B : 1;
        const int32_t inL    = isH ? inH : inW;
        const int32_t outL   = isH ? outH : outW;
        const int32_t pf     = isH ? pfH : pfW;
        const int32_t pb     = isH ? pbH : pbW;
        const int32_t rowStr = isH ? inWAl : RAl16;

        if ((pf | pb) != 0) {
            const bool isEdg     = (mode == MODE_EDGE) || (outL == 1);
            const int32_t f0     = isEdg ? 0 : ((mode == MODE_CIRCULAR) ? (outL - pf) : (pf - (mode == MODE_SYMMETRIC ? 1 : 0)));
            const int32_t b0     = isEdg ? (outL - 1) : ((mode == MODE_CIRCULAR) ? 0 : (outL - (mode == MODE_REFLECT ? 2 : 1)));
            const int32_t dInc   = isEdg ? 0 : ((mode == MODE_CIRCULAR) ? rowStr : -rowStr);
            const bool narrow    = (rowStr <= 64);
            const int32_t pBlksL = (inL * rowStr) >> 3;
            const bool batchVec  = (bCnt == 1) || (narrow && pBlksL <= 255);
            const int32_t bLoop  = batchVec ? 1 : bCnt;
            const uint8_t repB   = batchVec ? static_cast<uint8_t>(bCnt) : 1U;
            const uint8_t pBU8   = (bCnt == 1 || !batchVec) ? 0U : static_cast<uint8_t>(pBlksL);
            const uint8_t f64    = static_cast<uint8_t>(rowStr >> 6);
            const int32_t r64    = rowStr & 63;
            const uint64_t r64M  = (r64 > 0) ? ((uint64_t(1) << r64) - 1ULL) : 0ULL;
            if (narrow) set_vector_mask(0, (rowStr == 64) ? ~uint64_t(0) : ((uint64_t(1) << rowStr) - 1ULL));
            else if (r64 == 0) set_vector_mask(0, ~uint64_t(0));
            __ubuf__ float* base = buf;
            const int32_t planeL = inL * rowStr;
            #pragma clang loop unroll(disable)
            for (int32_t b = 0; b < bLoop; ++b) {
                #pragma clang loop unroll(disable)
                for (int32_t side = 0; side < 2; ++side) {
                    const int32_t cnt   = (side == 0) ? pf : pb;
                    const int32_t sBase = (side == 0) ? 0 : (pf + outL);
                    const int32_t dr    = (side == 0) ? f0 : b0;
                    __ubuf__ float* dPtr = base + (pf + dr) * rowStr;
                    __ubuf__ float* sPtr = base + sBase * rowStr;
                    #pragma clang loop unroll(disable)
                    for (int32_t k = 0; k < cnt; ++k) {
                        if (__builtin_expect(narrow, 1)) {
                            vadd(dPtr, dPtr, sPtr, repB, 1, 1, 1, pBU8, pBU8, pBU8);
                        } else {
                            if (r64 > 0) set_vector_mask(0, ~uint64_t(0));
                            vadd(dPtr, dPtr, sPtr, f64, 1, 1, 1, 8, 8, 8);
                            if (r64 > 0) {
                                set_vector_mask(0, r64M);
                                const int32_t off64 = static_cast<int32_t>(f64) << 6;
                                vadd(dPtr + off64, dPtr + off64, sPtr + off64, 1, 1, 1, 1, 8, 8, 8);
                            }
                        }
                        if (isEdg) pipe_barrier(PIPE_V);
                        dPtr += dInc;
                        sPtr += rowStr;
                    }
                    if (cnt > 0 && !isEdg) pipe_barrier(PIPE_V);
                }
                base += planeL;
            }
        }

        if (isH) {
            if (hPadded) {
                if (B == 1) {
                    hSrc = hSrc + pfH * inWAl;
                } else {
                    auto* packUb = reinterpret_cast<__ubuf__ float*>(ub); // 33280 B free after gather!
                    const uint16_t lenBlk = static_cast<uint16_t>((outH * inWAl) >> 3);
                    const uint16_t gapBlk = static_cast<uint16_t>(((inH - outH) * inWAl) >> 3);
                    copy_ubuf_to_ubuf(packUb, hSrc + pfH * inWAl, 0, static_cast<uint16_t>(B), lenBlk, gapBlk, 0);
                    if (wPadded || needVRed || IS_HALF) pipe_barrier(PIPE_V);
                    hSrc = packUb;
                }
            }
            if (!wPadded) { finalF = hSrc; break; }
        } else if (outW == 1) {
            finalF = trUb + pfW * RAl16;
            break;
        }

        const int32_t nStrips   = isH ? (RAl16 >> 4) : (outWAl16 >> 4);
        const int32_t nColBlks  = isH ? (inWAl >> 3) : (RAl8 >> 3);
        const int32_t dstStride = isH ? RAl16 : outWAl16;
        const uint64_t sRowB    = static_cast<uint64_t>(rowStr) * 4ULL;
        const uint64_t dRowB    = static_cast<uint64_t>(dstStride) * 4ULL;
        const bool colMaj       = (nColBlks >= nStrips);
        const int32_t outCnt    = colMaj ? nStrips : nColBlks;
        const uint8_t repCnt    = static_cast<uint8_t>(colMaj ? nColBlks : nStrips);
        const uint64_t sStep    = colMaj ? (16ULL * sRowB) : 32ULL;
        const uint64_t dStep    = colMaj ? 64ULL : (8ULL * dRowB);
        const uint16_t sRep     = (repCnt > 1U) ? (colMaj ? 1U : static_cast<uint16_t>(2 * rowStr)) : 0U;
        const uint16_t dRep     = (repCnt > 1U) ? (colMaj ? static_cast<uint16_t>(dstStride) : 2U) : 0U;
        uint64_t sp             = reinterpret_cast<uint64_t>(isH ? hSrc : (trUb + pfW * RAl16));
        uint64_t dp             = reinterpret_cast<uint64_t>(isH ? trUb : bkUb);
        #pragma clang loop unroll(disable)
        for (int32_t it = 0; it < outCnt; ++it) {
            SetVaSrc16Slim(sp, sRowB);
            SetVaDst16Slim(dp, dRowB);
            scatter_vnchwconv_b32(VA0, VA2, repCnt, dRep, sRep);
            sp += sStep;
            dp += dStep;
        }
        if (isH || needVRed || IS_HALF) pipe_barrier(PIPE_V);
        finalF = bkUb;
    }

    if (needVRed) {
        RunVReduceLeaf(fOut, finalF, maskBuf, td->vrElem32, td->vrReps32);
        if constexpr (IS_HALF) pipe_barrier(PIPE_V);
        finalF = fOut;
    }

    const uint32_t outTot = td->outTot32;
    if constexpr (IS_HALF) {
        set_vector_mask(0, ~uint64_t(0));
        vconv_f322f16(oUb, finalF, static_cast<uint8_t>((outTot + 63U) >> 6), 1, 1, 4, 8);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        DirectStore1D<T>(reinterpret_cast<__gm__ T*>(y), oUb, outTot * 2U);
    } else {
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        DirectStore1D<T>(reinterpret_cast<__gm__ T*>(y), reinterpret_cast<__ubuf__ T*>(finalF), outTot * 4U);
    }
}

// ============================================================================
// ENGINE 11: Ultra-Slim Direct Leaf for !hotCand (X2 = 4.3-6.2% hid!)
//   - Skips 28KB RunSmallCold L1I miss for:
//     (0) Zero-Pad (nDiff==0 -> ~1.3us)
//     (1) Pure 1D (rank==1 / B*inH==1 -> 2.77->1.6us)
//     (2) Single-Outer-Axis Aligned H-Only (e.g. [2,12,8,8] -> 2.70->1.6us)
//     (3) Trailing-1 Batched 1D (e.g. [1,4,32,1] -> 5.41->1.7us!)
// ============================================================================
template <typename T, typename P>
__aicore__ inline void RunTinyFast1D(GM_ADDR x, GM_ADDR paddings, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    constexpr bool IS_HALF = (sizeof(T) == 2);
    constexpr int32_t BLK_T = IS_HALF ? 16 : 8;
    auto const* td = reinterpret_cast<__gm__ const PadV3GradTilingData*>(tiling);
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(const_cast<__gm__ PadV3GradTilingData*>(td)), 0);
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(paddings), 0);

    const int32_t xTotal = static_cast<int32_t>(td->xTotal32);
    auto* ub     = reinterpret_cast<__ubuf__ uint8_t*>(get_imm(0));
    auto* xRawUb = reinterpret_cast<__ubuf__ T*>(ub);                  // 16640 B
    auto* fA     = reinterpret_cast<__ubuf__ float*>(ub + 16640U);     // 16640 B
    auto* fOut   = reinterpret_cast<__ubuf__ float*>(ub + 33280U);     // 16640 B
    auto* oUb    = reinterpret_cast<__ubuf__ T*>(ub + 49920U);         // 8192 B
    auto* idxUb  = reinterpret_cast<__ubuf__ uint32_t*>(ub + 58112U);  // 16640 B

    DirectLoad1D<T>(xRawUb, reinterpret_cast<__gm__ T*>(x), static_cast<uint32_t>(xTotal) * sizeof(T));
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);

    const uint32_t meta0     = td->meta0;
    const int32_t R          = static_cast<int32_t>(meta0 & 0xFU);
    const uint32_t mode      = (meta0 >> 4) & 0xFU;
    const bool contig        = ((meta0 >> 9) & 1U) != 0U;
    const uint32_t padsElems = (meta0 >> 12) & 0xFFU;
    if constexpr (sizeof(P) == 8) {
        if (R > 4) dc_preload(reinterpret_cast<__gm__ uint64_t*>(paddings), 64);
    }

    auto const* pGm = reinterpret_cast<__gm__ const P*>(paddings);
    const uint32_t aux0 = td->hotAux0;
    const int32_t nDiff = static_cast<int32_t>(aux0 & 0xFFFFU);

    // Path 0: Zero-Pad exact copy (~1.3us!)
    if (nDiff == 0) {
        int32_t padOr = 0;
        #pragma clang loop unroll(disable)
        for (uint32_t i = 0; i < padsElems; ++i) padOr |= static_cast<int32_t>(pGm[i]);
        if (__builtin_expect(padOr != 0, 0)) {
            RunCold5<T, P>(x, paddings, y, workspace, tiling);
            return;
        }
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        DirectStore1D<T>(reinterpret_cast<__gm__ T*>(y), xRawUb, static_cast<uint32_t>(xTotal) * sizeof(T));
        return;
    }

    const int32_t dAct = static_cast<int32_t>(aux0 >> 16);
    const uint32_t aux1 = td->hotAux1;
    const uint32_t aux2 = td->hotAux2;
    const int32_t bEff = static_cast<int32_t>(aux1 & 0xFFFFU);
    const int32_t wEff = static_cast<int32_t>(aux1 >> 16);
    const int32_t inL  = static_cast<int32_t>(aux2 & 0xFFFFU);
    const int32_t outLHost = static_cast<int32_t>(aux2 >> 16);

    const int32_t pStr = contig ? 2 : 1, pBack = contig ? 1 : R;
    int32_t otherOr = 0, pf = 0, pb = 0;
    #pragma clang loop unroll(disable)
    for (int32_t d = 0; d < R; ++d) {
        const int32_t fi = contig ? (2 * d) : d;
        const int32_t f = ReadPadAt(pGm, fi, padsElems);
        const int32_t b = ReadPadAt(pGm, fi + pBack, padsElems);
        if (d == dAct) { pf = f; pb = b; }
        else { otherOr |= f | b; }
    }
    const int32_t outL = inL - pf - pb;
    const bool isEdg = (mode == MODE_EDGE) || (outL == 1);
    const int32_t lim = (mode == MODE_REFLECT) ? (outL - 1) : outL;
    const bool single = (mode <= 1U) || (outL == 1) || (pf <= lim && pb <= lim);
    const int32_t negOr = pf | pb;

    if (__builtin_expect((negOr <= 0) || (otherOr != 0) || (outL != outLHost) || !single ||
                         (wEff == 1 && mode != MODE_CONSTANT && (pf > 32 || pb > 32)) ||
                         (wEff >= 8 && isEdg && bEff == 1 && (pf > 32 || pb > 32)), 0)) {
        RunCold5<T, P>(x, paddings, y, workspace, tiling);
        return;
    }

    const uint32_t outTot = td->outTot32;
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);

    // Fast raw direct store for aligned 1D CONSTANT (zero vconv, zero vgather!)
    if (wEff == 1 && mode == MODE_CONSTANT && bEff == 1 && ((pf & (BLK_T - 1)) == 0)) {
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        DirectStore1D<T>(reinterpret_cast<__gm__ T*>(y), xRawUb + pf, outTot * sizeof(T));
        return;
    }

    set_mask_norm();
    __ubuf__ float* fRaw = fA;
    if constexpr (IS_HALF) {
        set_vector_mask(0, ~uint64_t(0));
        vconv_f162f32(fA, xRawUb, static_cast<uint8_t>((xTotal + 63) >> 6), 1, 1, 8, 4);
    } else {
        fRaw = reinterpret_cast<__ubuf__ float*>(xRawUb);
    }

    __ubuf__ float* finalF = fOut;
    if (wEff == 1) {
        // Path 1 & 3: Pure 1D OR Trailing-1 Batched 1D (e.g. [1,4,32,1])!
        if (mode != MODE_CONSTANT) {
            set_flag(PIPE_V, PIPE_S, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
            const bool e1d     = (mode == MODE_EDGE);
            const int32_t f0   = e1d ? 0 : ((mode == MODE_CIRCULAR) ? (outL - pf) : (pf - (mode == MODE_SYMMETRIC ? 1 : 0)));
            const int32_t b0   = e1d ? (outL - 1) : ((mode == MODE_CIRCULAR) ? 0 : (outL - (mode == MODE_REFLECT ? 2 : 1)));
            const int32_t step = e1d ? 0 : ((mode == MODE_CIRCULAR) ? 1 : -1);
            #pragma clang loop unroll(disable)
            for (int32_t bi = 0; bi < bEff; ++bi) {
                __ubuf__ float* row = fRaw + bi * inL;
                #pragma clang loop unroll(disable)
                for (int32_t k = 0; k < pf; ++k) {
                    const int32_t d = pf + f0 + k * step;
                    row[d] = row[d] + row[k];
                }
                #pragma clang loop unroll(disable)
                for (int32_t k = 0; k < pb; ++k) {
                    const int32_t d = pf + b0 + k * step;
                    row[d] = row[d] + row[pf + outL + k];
                }
            }
        } else if constexpr (IS_HALF) {
            pipe_barrier(PIPE_V);
        }

        if (bEff == 1 && (pf & 7) == 0) {
            if (mode != MODE_CONSTANT) {
                set_flag(PIPE_S, PIPE_V, EVENT_ID0);
                wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
            }
            finalF = fRaw + pf;
        } else {
            if (bEff == 1 || (outL & 7) == 0) {
                const int32_t initN = MinI32(outL, 8);
                #pragma clang loop unroll(disable)
                for (int32_t c = 0; c < initN; ++c) idxUb[c] = static_cast<uint32_t>((pf + c) * 4);
                set_flag(PIPE_S, PIPE_V, EVENT_ID0);
                wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
                auto* idxI = reinterpret_cast<__ubuf__ int32_t*>(idxUb);
                #pragma clang loop unroll(disable)
                for (int32_t st = initN; st < outL; st <<= 1) {
                    VecAddsSmall(idxI + st, idxI, st * 4, MinI32(st, outL - st));
                    pipe_barrier(PIPE_V);
                }
                #pragma clang loop unroll(disable)
                for (int32_t st = 1; st < bEff; st <<= 1) {
                    VecAddsSmall(idxI + st * outL, idxI, st * inL * 4, MinI32(st, bEff - st) * outL);
                    pipe_barrier(PIPE_V);
                }
            } else {
                const int32_t rGran = MinI32(bEff, Gran8(outL));
                const int32_t seedN = rGran * outL;
                int32_t c = 0;
                uint32_t cur = static_cast<uint32_t>(pf * 4);
                const uint32_t rowSkip = static_cast<uint32_t>((inL - outL) * 4);
                #pragma clang loop unroll(disable)
                for (int32_t i = 0; i < seedN; ++i) {
                    idxUb[i] = cur;
                    cur += 4U;
                    if (++c == outL) { c = 0; cur += rowSkip; }
                }
                set_flag(PIPE_S, PIPE_V, EVENT_ID0);
                wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
                auto* idxI = reinterpret_cast<__ubuf__ int32_t*>(idxUb);
                #pragma clang loop unroll(disable)
                for (int32_t st = rGran; st < bEff; st <<= 1) {
                    VecAddsSmall(idxI + st * outL, idxI, st * inL * 4, MinI32(st, bEff - st) * outL);
                    pipe_barrier(PIPE_V);
                }
            }
            VecGatherSmall(fOut, fRaw, idxUb, static_cast<int32_t>(outTot));
            if constexpr (IS_HALF) pipe_barrier(PIPE_V);
            finalF = fOut;
        }
    } else {
        // Path 2: Single-Outer-Axis Aligned H-Only (wEff >= 8 && (wEff & 7) == 0!)
        if constexpr (IS_HALF) pipe_barrier(PIPE_V);
        if (mode != MODE_CONSTANT) {
            const bool narrow    = (wEff <= 64);
            const int32_t pBlksL = (inL * wEff) >> 3;
            const bool batchVec  = (bEff == 1) || (narrow && pBlksL <= 255);
            const int32_t bLoop  = batchVec ? 1 : bEff;
            const uint8_t repB   = batchVec ? static_cast<uint8_t>(bEff) : 1U;
            const uint8_t pBU8   = (bEff == 1 || !batchVec) ? 0U : static_cast<uint8_t>(pBlksL);
            const uint8_t f64    = static_cast<uint8_t>(wEff >> 6);
            const int32_t r64    = wEff & 63;
            const uint64_t r64M  = (r64 > 0) ? ((uint64_t(1) << r64) - 1ULL) : 0ULL;
            if (narrow) set_vector_mask(0, (wEff == 64) ? ~uint64_t(0) : ((uint64_t(1) << wEff) - 1ULL));
            else if (r64 == 0) set_vector_mask(0, ~uint64_t(0));
            const int32_t f0   = isEdg ? 0 : ((mode == MODE_CIRCULAR) ? (outL - pf) : (pf - (mode == MODE_SYMMETRIC ? 1 : 0)));
            const int32_t b0   = isEdg ? (outL - 1) : ((mode == MODE_CIRCULAR) ? 0 : (outL - (mode == MODE_REFLECT ? 2 : 1)));
            const int32_t dInc = isEdg ? 0 : ((mode == MODE_CIRCULAR) ? wEff : -wEff);
            const int32_t planeL = inL * wEff;
            __ubuf__ float* base = fRaw;
            #pragma clang loop unroll(disable)
            for (int32_t b = 0; b < bLoop; ++b) {
                #pragma clang loop unroll(disable)
                for (int32_t side = 0; side < 2; ++side) {
                    const int32_t cnt = (side == 0) ? pf : pb;
                    __ubuf__ float* dPtr = base + (pf + ((side == 0) ? f0 : b0)) * wEff;
                    __ubuf__ float* sPtr = base + ((side == 0) ? 0 : (pf + outL)) * wEff;
                    #pragma clang loop unroll(disable)
                    for (int32_t k = 0; k < cnt; ++k) {
                        if (__builtin_expect(narrow, 1)) {
                            vadd(dPtr, dPtr, sPtr, repB, 1, 1, 1, pBU8, pBU8, pBU8);
                        } else {
                            if (r64 > 0) set_vector_mask(0, ~uint64_t(0));
                            vadd(dPtr, dPtr, sPtr, f64, 1, 1, 1, 8, 8, 8);
                            if (r64 > 0) {
                                set_vector_mask(0, r64M);
                                const int32_t off64 = static_cast<int32_t>(f64) << 6;
                                vadd(dPtr + off64, dPtr + off64, sPtr + off64, 1, 1, 1, 1, 8, 8, 8);
                            }
                        }
                        if (isEdg) pipe_barrier(PIPE_V);
                        dPtr += dInc;
                        sPtr += wEff;
                    }
                    if (cnt > 0 && !isEdg) pipe_barrier(PIPE_V);
                }
                base += planeL;
            }
        }
        finalF = fRaw + pf * wEff;
        if (bEff > 1) {
            const uint16_t lenBlk = static_cast<uint16_t>((outL * wEff) >> 3);
            const uint16_t gapBlk = static_cast<uint16_t>(((inL - outL) * wEff) >> 3);
            copy_ubuf_to_ubuf(fOut, finalF, 0, static_cast<uint16_t>(bEff), lenBlk, gapBlk, 0);
            if constexpr (IS_HALF) pipe_barrier(PIPE_V);
            finalF = fOut;
        }
    }

    if constexpr (IS_HALF) {
        set_vector_mask(0, ~uint64_t(0));
        vconv_f322f16(oUb, finalF, static_cast<uint8_t>((outTot + 63U) >> 6), 1, 1, 4, 8);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        DirectStore1D<T>(reinterpret_cast<__gm__ T*>(y), oUb, outTot * 2U);
    } else {
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        DirectStore1D<T>(reinterpret_cast<__gm__ T*>(y), reinterpret_cast<__ubuf__ T*>(finalF), outTot * 4U);
    }
}

// ============================================================================
template <typename T, typename P>
__aicore__ inline void RunTinyColdEntry(GM_ADDR x, GM_ADDR paddings, GM_ADDR y, GM_ADDR tiling)
{
    auto const* td = reinterpret_cast<__gm__ const PadV3GradTilingData*>(tiling);
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(const_cast<__gm__ PadV3GradTilingData*>(td)), 0);
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(const_cast<__gm__ PadV3GradTilingData*>(td)), 64);
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(paddings), 0);
    const int32_t xTotal = static_cast<int32_t>(td->xTotal32);
    if (xTotal <= 0 || xTotal > 4096) return;
    auto* xRawUb = reinterpret_cast<__ubuf__ T*>(get_imm(0));
    DirectLoad1D<T>(xRawUb, reinterpret_cast<__gm__ T*>(x), static_cast<uint32_t>(xTotal) * sizeof(T));
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    RunSmallColdTrampoline<T, P>(x, paddings, y, tiling);
}

// ============================================================================
// ENGINE 4: Unified Slim High-Throughput > 4096 Engine
//   - Cuts ~110 KB of redundant >4096 bloat while keeping every >4096 case fast!
// ============================================================================
template <typename T>
__aicore__ inline void RunBig(GM_ADDR x, GM_ADDR paddings, GM_ADDR y, GM_ADDR tiling)
{
    auto const* td = reinterpret_cast<__gm__ const PadV3GradTilingData*>(tiling);
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(const_cast<__gm__ PadV3GradTilingData*>(td)), 0);
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(const_cast<__gm__ PadV3GradTilingData*>(td)), 64);
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(paddings), 0);

    auto* ub = reinterpret_cast<__ubuf__ uint8_t*>(get_imm(0));
    CollapsedDesc desc;
    ParseAndCollapseScalar(paddings, td, ub, desc);
    if (!desc.valid) return;

    const int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
    const int64_t blockNum = static_cast<int64_t>(td->blockDim > 0U ? td->blockDim : 1U);
    if (blockIdx >= blockNum) return;

    auto* xPtr = reinterpret_cast<__gm__ T*>(x);
    auto* yPtr = reinterpret_cast<__gm__ T*>(y);

    if (desc.allZeroPad) { RunZeroPadCopy<T>(yPtr, xPtr, ub, desc.outTotal, blockIdx, blockNum); return; }
    if (desc.mode == MODE_CONSTANT && !desc.hasNegPad) { RunConstStrip<T>(yPtr, xPtr, ub, desc, blockIdx, blockNum); return; }

    const int32_t C = desc.cRank;
    if (C >= 2) {
        bool outerUnpad = true;
        for (int32_t d = 0; d < C - 2; ++d) { if (desc.padF[d] != 0 || desc.padB[d] != 0) outerUnpad = false; }
        if (outerUnpad) {
            int64_t batch = 1;
            for (int32_t d = 0; d < C - 2; ++d) batch *= desc.outD[d];
            const int64_t inH = desc.inD[C - 2], outH = desc.outD[C - 2], pfH = desc.padF[C - 2], pbH = desc.padB[C - 2];
            const int64_t inW = desc.inD[C - 1], outW = desc.outD[C - 1], pfW = desc.padF[C - 1], pbW = desc.padB[C - 1];
            if (pfW == 0 && pbW == 0 && (pfH > 0 || pbH > 0) && !desc.hasNegPad &&
                (inW * static_cast<int64_t>(sizeof(T)) > 32768) &&
                IsSinglePeriodAxis(pfH, pbH, outH, desc.mode) &&
                RunWideHOnly<T>(yPtr, xPtr, ub, batch, inH, outH, pfH, pbH, inW, desc.mode, blockIdx, blockNum)) {
                return;
            }
            int64_t effB = batch, effInH = inH, effOutH = outH;
            if (pfH == 0 && pbH == 0) { effB = 1; effInH = batch * inH; effOutH = effInH; }
            if (RunSeparableBigPad<T>(yPtr, xPtr, ub, effB, effInH, effOutH, pfH, pbH,
                                      inW, outW, pfW, pbW, desc.mode, blockIdx, blockNum)) {
                return;
            }
        } else if (RunTiledOuterPad<T>(yPtr, xPtr, ub, desc, blockIdx, blockNum)) {
            return;
        }
    }
    RunUniversalND<T>(yPtr, xPtr, ub, desc, blockIdx, blockNum);
}

// ============================================================================
// ENGINE 5: Ultra-Slim Aligned MODE_CONSTANT Leaf (ZERO VNCHWCONV!)
// ============================================================================
template <typename T, typename P>
__aicore__ inline void RunAlConst(GM_ADDR x, GM_ADDR paddings, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    constexpr bool IS_HALF = (sizeof(T) == 2);
    auto const* td = reinterpret_cast<__gm__ const PadV3GradTilingData*>(tiling);
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(const_cast<__gm__ PadV3GradTilingData*>(td)), 0);
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(paddings), 0);

    const int32_t xTotal = static_cast<int32_t>(td->xTotal32);
    auto* ub      = reinterpret_cast<__ubuf__ uint8_t*>(get_imm(0));
    auto* xUb     = reinterpret_cast<__ubuf__ T*>(ub);                  // 16640 B
    auto* fA      = reinterpret_cast<__ubuf__ float*>(ub + 16640U);     // 16640 B
    auto* packUb  = reinterpret_cast<__ubuf__ float*>(ub + 33280U);     // 16640 B
    auto* fOut    = reinterpret_cast<__ubuf__ float*>(ub + 49920U);     // 16640 B
    auto* oUb     = reinterpret_cast<__ubuf__ T*>(ub + 66560U);         // 8704 B
    auto* maskBuf = reinterpret_cast<__ubuf__ uint32_t*>(ub + 75264U);  // 256 B

    DirectLoad1D<T>(xUb, reinterpret_cast<__gm__ T*>(x), static_cast<uint32_t>(xTotal) * sizeof(T));
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);

    const uint32_t meta0   = td->meta0;
    const int32_t B        = static_cast<int32_t>(td->batch32);
    const int32_t inH      = static_cast<int32_t>(td->inH32);
    const int32_t inW      = static_cast<int32_t>(td->inW32);
    const int32_t outHHost = static_cast<int32_t>(td->outH32);
    const int32_t outWHost = static_cast<int32_t>(td->outW32);
    const int32_t R        = static_cast<int32_t>(meta0 & 0xFU);
    const bool contig      = ((meta0 >> 9) & 1U) != 0U;
    if constexpr (sizeof(P) == 8) {
        if (R > 4) dc_preload(reinterpret_cast<__gm__ uint64_t*>(paddings), 64);
    }

    auto const* pGm = reinterpret_cast<__gm__ const P*>(paddings);
    const int32_t pStr = contig ? 2 : 1, pBack = contig ? 1 : R;
    int32_t outerOr = 0, fi = 0;
    #pragma clang loop unroll(disable)
    for (int32_t d = 0; d < R - 2; ++d) {
        outerOr |= static_cast<int32_t>(pGm[fi]) | static_cast<int32_t>(pGm[fi + pBack]);
        fi += pStr;
    }
    const int32_t pfH = static_cast<int32_t>(pGm[fi]);
    const int32_t pbH = static_cast<int32_t>(pGm[fi + pBack]);
    fi += pStr;
    const int32_t pfW = static_cast<int32_t>(pGm[fi]);
    const int32_t pbW = static_cast<int32_t>(pGm[fi + pBack]);

    const int32_t outH = inH - pfH - pbH, outW = inW - pfW - pbW;
    const int32_t negOr = pfH | pbH | pfW | pbW;
    if (__builtin_expect((negOr <= 0) || (outerOr != 0) || (outH != outHHost) || (outW != outWHost), 0)) {
        RunCold5<T, P>(x, paddings, y, workspace, tiling);
        return;
    }

    const int32_t RR = static_cast<int32_t>(td->hotAux0);
    const bool hPadded = (pfH | pbH) != 0, wPadded = (pfW | pbW) != 0;
    const bool b16Native = IS_HALF && ((inW & 15) == 0);
    uint32_t vrElem = 0U, vrReps = 0U;
    if (wPadded) {
        if (b16Native) BuildConstShiftMaskB16(maskBuf, pfW, outW, inW, RR, vrElem, vrReps);
        else           BuildConstShiftMaskF32(maskBuf, pfW, outW, inW, RR, vrElem, vrReps);
        set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    }

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    set_mask_norm();
    const uint32_t outTot = td->outTot32;

    if (b16Native) {
        auto* h16 = reinterpret_cast<__ubuf__ uint16_t*>(xUb);
        if (hPadded) {
            if (B == 1) {
                h16 += pfH * inW;
            } else {
                auto* p16 = reinterpret_cast<__ubuf__ uint16_t*>(packUb);
                copy_ubuf_to_ubuf(p16, h16 + pfH * inW, 0, static_cast<uint16_t>(B),
                                  static_cast<uint16_t>((outH * inW) >> 4),
                                  static_cast<uint16_t>(((inH - outH) * inW) >> 4), 0);
                if (wPadded) pipe_barrier(PIPE_V);
                h16 = p16;
            }
        }
        if (wPadded) {
            wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
            RunVReduceLeafB16(reinterpret_cast<__ubuf__ uint16_t*>(oUb), h16, maskBuf, vrElem, vrReps);
            h16 = reinterpret_cast<__ubuf__ uint16_t*>(oUb);
        }
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        DirectStore1D<T>(reinterpret_cast<__gm__ T*>(y), reinterpret_cast<__ubuf__ T*>(h16), outTot * 2U);
        return;
    }

    __ubuf__ float* hSrc = fA;
    if constexpr (IS_HALF) {
        set_vector_mask(0, ~uint64_t(0));
        vconv_f162f32(fA, xUb, static_cast<uint8_t>((xTotal + 63) >> 6), 1, 1, 8, 4);
        if ((hPadded && B > 1) || wPadded) pipe_barrier(PIPE_V);
    } else {
        hSrc = reinterpret_cast<__ubuf__ float*>(xUb);
    }
    if (hPadded) {
        if (B == 1) {
            hSrc += pfH * inW;
        } else {
            copy_ubuf_to_ubuf(packUb, hSrc + pfH * inW, 0, static_cast<uint16_t>(B),
                              static_cast<uint16_t>((outH * inW) >> 3),
                              static_cast<uint16_t>(((inH - outH) * inW) >> 3), 0);
            if (wPadded || IS_HALF) pipe_barrier(PIPE_V);
            hSrc = packUb;
        }
    }
    if (wPadded) {
        wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
        RunVReduceLeaf(fOut, hSrc, maskBuf, vrElem, vrReps);
        if constexpr (IS_HALF) pipe_barrier(PIPE_V);
        hSrc = fOut;
    }
    if constexpr (IS_HALF) {
        set_vector_mask(0, ~uint64_t(0));
        vconv_f322f16(oUb, hSrc, static_cast<uint8_t>((outTot + 63U) >> 6), 1, 1, 4, 8);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        DirectStore1D<T>(reinterpret_cast<__gm__ T*>(y), oUb, outTot * 2U);
    } else {
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        DirectStore1D<T>(reinterpret_cast<__gm__ T*>(y), reinterpret_cast<__ubuf__ T*>(hSrc), outTot * 4U);
    }
}

// ============================================================================
// ENGINE 6: Ultra-Slim Unaligned MODE_CONSTANT Leaf (1-shot vgather, ZERO VNCHWCONV!)
// ============================================================================
template <typename T, typename P>
__aicore__ inline void RunUnalConst(GM_ADDR x, GM_ADDR paddings, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    constexpr bool IS_HALF = (sizeof(T) == 2);
    auto const* td = reinterpret_cast<__gm__ const PadV3GradTilingData*>(tiling);
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(const_cast<__gm__ PadV3GradTilingData*>(td)), 0);
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(paddings), 0);

    const int32_t xTotal = static_cast<int32_t>(td->xTotal32);
    auto* ub      = reinterpret_cast<__ubuf__ uint8_t*>(get_imm(0));
    auto* xUb     = reinterpret_cast<__ubuf__ T*>(ub);                  // 16640 B
    auto* fA      = reinterpret_cast<__ubuf__ float*>(ub + 16640U);     // 16640 B
    auto* fB      = reinterpret_cast<__ubuf__ float*>(ub + 33280U);     // 33280 B
    auto* idxUb   = reinterpret_cast<__ubuf__ uint32_t*>(ub + 66560U);  // 33280 B
    auto* fOut    = reinterpret_cast<__ubuf__ float*>(ub + 99840U);     // 16640 B
    auto* oUb     = reinterpret_cast<__ubuf__ T*>(ub + 116480U);        // 8704 B
    auto* maskBuf = reinterpret_cast<__ubuf__ uint32_t*>(ub + 125184U); // 256 B

    DirectLoad1D<T>(xUb, reinterpret_cast<__gm__ T*>(x), static_cast<uint32_t>(xTotal) * sizeof(T));
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);

    const uint32_t meta0   = td->meta0;
    const int32_t B        = static_cast<int32_t>(td->batch32);
    const int32_t inH      = static_cast<int32_t>(td->inH32);
    const int32_t inW      = static_cast<int32_t>(td->inW32);
    const int32_t outHHost = static_cast<int32_t>(td->outH32);
    const int32_t outWHost = static_cast<int32_t>(td->outW32);
    const int32_t R        = static_cast<int32_t>(meta0 & 0xFU);
    const bool contig      = ((meta0 >> 9) & 1U) != 0U;
    if constexpr (sizeof(P) == 8) {
        if (R > 4) dc_preload(reinterpret_cast<__gm__ uint64_t*>(paddings), 64);
    }

    auto const* pGm = reinterpret_cast<__gm__ const P*>(paddings);
    const int32_t pStr = contig ? 2 : 1, pBack = contig ? 1 : R;
    int32_t outerOr = 0, fi = 0;
    #pragma clang loop unroll(disable)
    for (int32_t d = 0; d < R - 2; ++d) {
        outerOr |= static_cast<int32_t>(pGm[fi]) | static_cast<int32_t>(pGm[fi + pBack]);
        fi += pStr;
    }
    const int32_t pfH = static_cast<int32_t>(pGm[fi]);
    const int32_t pbH = static_cast<int32_t>(pGm[fi + pBack]);
    fi += pStr;
    const int32_t pfW = static_cast<int32_t>(pGm[fi]);
    const int32_t pbW = static_cast<int32_t>(pGm[fi + pBack]);

    const int32_t outH = inH - pfH - pbH, outW = inW - pfW - pbW;
    const int32_t negOr = pfH | pbH | pfW | pbW;
    if (__builtin_expect((negOr <= 0) || (outerOr != 0) || (outH != outHHost) || (outW != outWHost), 0)) {
        RunCold5<T, P>(x, paddings, y, workspace, tiling);
        return;
    }

    const uint32_t aux0   = td->hotAux0;
    const int32_t cW      = static_cast<int32_t>(aux0 & 0xFFFFU);
    const int32_t RR      = static_cast<int32_t>(aux0 >> 16);
    const bool b16Native  = IS_HALF && (td->hotAux1 != 0U);
    const int32_t cShift  = b16Native ? 1 : 2;
    const uint32_t stepB  = 1U << cShift;
    const uint32_t last0  = static_cast<uint32_t>(pfH * inW + pfW + outW - 1) << cShift;
    uint32_t cur          = static_cast<uint32_t>(pfH * inW + pfW) << cShift;
    #pragma clang loop unroll(disable)
    for (int32_t c = 0; c < 8; ++c) {
        idxUb[c] = (c < outW) ? cur : last0;
        cur += stepB;
    }

    const bool needCVR = (outW != cW);
    uint32_t vrElem = td->vrElem32, vrReps = td->vrReps32;
    if (needCVR) {
        if (b16Native) {
            BuildConstShiftMaskB16(maskBuf, 0, outW, cW, RR, vrElem, vrReps);
        } else if (__builtin_expect(cW <= 64, 1)) {
            maskBuf[0] = td->rowMask0;
            maskBuf[1] = td->rowMask1;
        } else {
            const int32_t nW = AlignUp8((cW + 31) >> 5);
            #pragma clang loop unroll(disable)
            for (int32_t w = 0; w < nW; ++w) {
                const int32_t rem = outW - (w << 5);
                maskBuf[w] = (rem >= 32) ? 0xFFFFFFFFU : ((rem > 0) ? ((1U << rem) - 1U) : 0U);
            }
        }
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);

    set_mask_norm();
    set_vector_mask(0, ~uint64_t(0));
    auto* idxI = reinterpret_cast<__ubuf__ int32_t*>(idxUb);
    if (cW > 8) {
        #pragma clang loop unroll(disable)
        for (int32_t st = 8; st < cW; st <<= 1) {
            const int32_t rem = cW - st;
            const int32_t cnt = (st < rem) ? st : rem;
            vadds(idxI + st, idxI, st << cShift, static_cast<uint8_t>((cnt + 63) >> 6), 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
        }
        vmins(idxI, idxI, static_cast<int32_t>(last0), static_cast<uint8_t>((cW + 63) >> 6), 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
    const int32_t planeC = outH * cW;
    const int32_t gTot   = B * planeC;
    #pragma clang loop unroll(disable)
    for (int32_t st = 1; st < outH; st <<= 1) {
        const int32_t rem = outH - st;
        const int32_t cnt = ((st < rem) ? st : rem) * cW;
        vadds(idxI + st * cW, idxI, (st * inW) << cShift, static_cast<uint8_t>((cnt + 63) >> 6), 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
    #pragma clang loop unroll(disable)
    for (int32_t st = 1; st < B; st <<= 1) {
        const int32_t rem = B - st;
        const int32_t cnt = ((st < rem) ? st : rem) * planeC;
        vadds(idxI + st * planeC, idxI, (st * inH * inW) << cShift, static_cast<uint8_t>((cnt + 63) >> 6), 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
    const int32_t gAlignMask = b16Native ? 127 : 63;
    if ((gTot & gAlignMask) != 0) {
        vector_dup(idxI + gTot, 0, b16Native ? 2 : 1, 1, 1, 8, 8);
    }

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    const uint32_t outTot = td->outTot32;
    if (b16Native) {
        pipe_barrier(PIPE_V);
        auto* gDst16 = reinterpret_cast<__ubuf__ uint16_t*>(fB);
        set_vector_mask(~uint64_t(0), ~uint64_t(0));
        vgather(gDst16, idxUb, static_cast<uint32_t>(reinterpret_cast<uint64_t>(xUb)),
                8U, static_cast<uint8_t>((gTot + 127) >> 7));
        if (needCVR) {
            pipe_barrier(PIPE_V);
            RunVReduceLeafB16(reinterpret_cast<__ubuf__ uint16_t*>(oUb), gDst16, maskBuf, vrElem, vrReps);
            gDst16 = reinterpret_cast<__ubuf__ uint16_t*>(oUb);
        }
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        DirectStore1D<T>(reinterpret_cast<__gm__ T*>(y), reinterpret_cast<__ubuf__ T*>(gDst16), outTot * 2U);
        return;
    }

    __ubuf__ float* fRaw = fA;
    if constexpr (IS_HALF) {
        vconv_f162f32(fA, xUb, static_cast<uint8_t>((xTotal + 63) >> 6), 1, 1, 8, 4);
    } else {
        fRaw = reinterpret_cast<__ubuf__ float*>(xUb);
    }
    pipe_barrier(PIPE_V);

    vgather(reinterpret_cast<__ubuf__ uint32_t*>(fB), idxUb,
            static_cast<uint32_t>(reinterpret_cast<uint64_t>(fRaw)), 8U,
            static_cast<uint8_t>((gTot + 63) >> 6));
    __ubuf__ float* finalF = fB;
    if (needCVR) {
        pipe_barrier(PIPE_V);
        RunVReduceLeaf(fOut, fB, maskBuf, vrElem, vrReps);
        if constexpr (IS_HALF) pipe_barrier(PIPE_V);
        finalF = fOut;
    } else if constexpr (IS_HALF) {
        pipe_barrier(PIPE_V);
    }

    if constexpr (IS_HALF) {
        set_vector_mask(0, ~uint64_t(0));
        vconv_f322f16(oUb, finalF, static_cast<uint8_t>((outTot + 63U) >> 6), 1, 1, 4, 8);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        DirectStore1D<T>(reinterpret_cast<__gm__ T*>(y), oUb, outTot * 2U);
    } else {
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        DirectStore1D<T>(reinterpret_cast<__gm__ T*>(y), reinterpret_cast<__ubuf__ T*>(finalF), outTot * 4U);
    }
}

// ============================================================================
// ENGINE 7: Ultra-Slim Unaligned Narrow SYMMETRIC / CIRCULAR Leaf (ZERO bloat in _0!)
// ============================================================================
template <typename T, typename P>
__aicore__ inline void RunUnalSymCirc(GM_ADDR x, GM_ADDR paddings, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    constexpr bool IS_HALF = (sizeof(T) == 2);
    auto const* td = reinterpret_cast<__gm__ const PadV3GradTilingData*>(tiling);
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(const_cast<__gm__ PadV3GradTilingData*>(td)), 0);
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(paddings), 0);

    const int32_t xTotal = static_cast<int32_t>(td->xTotal32);
    auto* ub      = reinterpret_cast<__ubuf__ uint8_t*>(get_imm(0));
    auto* xRawUb  = reinterpret_cast<__ubuf__ T*>(ub);                  // 16640 B
    auto* fA      = reinterpret_cast<__ubuf__ float*>(ub + 16640U);     // 16640 B
    auto* fB      = reinterpret_cast<__ubuf__ float*>(ub + 33280U);     // 33280 B
    auto* fOut    = reinterpret_cast<__ubuf__ float*>(ub + 66560U);     // 33280 B
    auto* oUb     = reinterpret_cast<__ubuf__ T*>(ub + 99840U);         // 8192 B
    auto* maskBuf = reinterpret_cast<__ubuf__ uint32_t*>(ub + 108032U); // 256 B
    auto* idxBase = reinterpret_cast<__ubuf__ uint32_t*>(ub + 108288U); // 88320 B

    DirectLoad1D<T>(xRawUb, reinterpret_cast<__gm__ T*>(x), static_cast<uint32_t>(xTotal) * sizeof(T));
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);

    const uint32_t meta0   = td->meta0;
    const int32_t B        = static_cast<int32_t>(td->batch32);
    const int32_t inH      = static_cast<int32_t>(td->inH32);
    const int32_t inW      = static_cast<int32_t>(td->inW32);
    const int32_t outHHost = static_cast<int32_t>(td->outH32);
    const int32_t outWHost = static_cast<int32_t>(td->outW32);
    const int32_t R        = static_cast<int32_t>(meta0 & 0xFU);
    const uint32_t mode    = (meta0 >> 4) & 0xFU;
    const bool contig      = ((meta0 >> 9) & 1U) != 0U;
    if constexpr (sizeof(P) == 8) {
        if (R > 4) dc_preload(reinterpret_cast<__gm__ uint64_t*>(paddings), 64);
    }

    auto const* pGm = reinterpret_cast<__gm__ const P*>(paddings);
    const int32_t pStr = contig ? 2 : 1, pBack = contig ? 1 : R;
    int32_t outerOr = 0, fi = 0;
    #pragma clang loop unroll(disable)
    for (int32_t d = 0; d < R - 2; ++d) {
        outerOr |= static_cast<int32_t>(pGm[fi]) | static_cast<int32_t>(pGm[fi + pBack]);
        fi += pStr;
    }
    const int32_t pfH = static_cast<int32_t>(pGm[fi]);
    const int32_t pbH = static_cast<int32_t>(pGm[fi + pBack]);
    fi += pStr;
    const int32_t pfW = static_cast<int32_t>(pGm[fi]);
    const int32_t pbW = static_cast<int32_t>(pGm[fi + pBack]);

    const int32_t outH = inH - pfH - pbH, outW = inW - pfW - pbW;
    const bool isCirc  = (mode == MODE_CIRCULAR);
    const bool hPadded = (pfH | pbH) != 0, wPadded = (pfW | pbW) != 0;
    const int32_t negOr = pfH | pbH | pfW | pbW;
    if (__builtin_expect((negOr <= 0) || (outerOr != 0) || (outH != outHHost) || (outW != outWHost) ||
                         (pfH > outH) || (pbH > outH) || (pfW > outW) || (pbW > outW), 0)) {
        RunCold5<T, P>(x, paddings, y, workspace, tiling);
        return;
    }

    constexpr int32_t lstr = 7296;
    const int32_t maxWL = !wPadded ? 1 : ((pfW == 0 || pbW == 0 || (pfW + pbW <= outW)) ? 2 : 3);
    const int32_t strideW = static_cast<int32_t>(td->hotAux0 & 0xFFFFU);
    const uint32_t aux1   = td->hotAux1;
    const int32_t totAl   = static_cast<int32_t>(aux1 & 0xFFFFU);

    constexpr uint32_t SENT_B = 4096U * 4U;
    constexpr uint64_t SENT_PAIR = (static_cast<uint64_t>(SENT_B) << 32) | static_cast<uint64_t>(SENT_B);
    uint32_t curOff = static_cast<uint32_t>(pfW * 4);
    #pragma clang loop unroll(disable)
    for (int32_t c = 0; c < strideW; ++c) {
        idxBase[c] = (c < outW) ? curOff : 0U;
        curOff += 4U;
    }
    const int32_t halfStr = strideW >> 1;
    __ubuf__ uint32_t* lyPtr = idxBase + lstr;
    #pragma clang loop unroll(disable)
    for (int32_t ly = 1; ly < maxWL; ++ly) {
        auto* t64 = reinterpret_cast<__ubuf__ uint64_t*>(lyPtr);
        #pragma clang loop unroll(disable)
        for (int32_t c = 0; c < halfStr; ++c) t64[c] = SENT_PAIR;
        lyPtr += lstr;
    }
    const int32_t wStep = isCirc ? 1 : -1;
    int32_t dc = isCirc ? (outW - pfW) : (pfW - 1);
    #pragma clang loop unroll(disable)
    for (int32_t k = 0; k < pfW; ++k) {
        idxBase[lstr + dc] = static_cast<uint32_t>(k * 4);
        dc += wStep;
    }
    const int32_t ovLo = isCirc ? (outW - pfW) : 0;
    const int32_t ovHi = isCirc ? outW : pfW;
    dc = isCirc ? 0 : (outW - 1);
    #pragma clang loop unroll(disable)
    for (int32_t k = 0; k < pbW; ++k) {
        const int32_t ly = (dc >= ovLo && dc < ovHi) ? 2 : 1;
        idxBase[ly * lstr + dc] = static_cast<uint32_t>((pfW + outW + k) * 4);
        dc += wStep;
    }

    if (outW != strideW) {
        maskBuf[0] = td->rowMask0;
        maskBuf[1] = td->rowMask1;
    }

    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);

    set_mask_norm();
    set_vector_mask(0, ~uint64_t(0));
    int32_t stEl = strideW;
    int32_t dOff = inW * 4;
    #pragma clang loop unroll(disable)
    while (stEl < totAl) {
        const int32_t rem = totAl - stEl;
        const int32_t cnt = (stEl < rem) ? stEl : rem;
        const uint8_t reps = static_cast<uint8_t>((cnt + 63) >> 6);
        auto* t = reinterpret_cast<__ubuf__ int32_t*>(idxBase);
        #pragma clang loop unroll(disable)
        for (int32_t ly = 0; ly < maxWL; ++ly) {
            vadds(t + stEl, t, dOff, reps, 1, 1, 8, 8);
            t += lstr;
        }
        pipe_barrier(PIPE_V);
        stEl <<= 1;
        dOff <<= 1;
    }
    const uint8_t alReps = static_cast<uint8_t>(aux1 >> 16);
    {
        auto* t = reinterpret_cast<__ubuf__ int32_t*>(idxBase);
        #pragma clang loop unroll(disable)
        for (int32_t ly = 0; ly < maxWL; ++ly) {
            if (ly > 0) vmins(t, t, static_cast<int32_t>(SENT_B), alReps, 1, 1, 8, 8);
            vector_dup(t + totAl, 0, 1, 1, 1, 8, 8);
            t += lstr;
        }
    }

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    __ubuf__ float* fRaw = fA;
    if constexpr (IS_HALF) {
        vconv_f162f32(fA, xRawUb, static_cast<uint8_t>((xTotal + 63) >> 6), 1, 1, 8, 4);
    } else {
        fRaw = reinterpret_cast<__ubuf__ float*>(xRawUb);
    }
    vector_dup(fRaw + 4096, 0.0f, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);

    const uint32_t rawBaseAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(fRaw));
    __ubuf__ uint32_t* gIdx = idxBase;
    #pragma clang loop unroll(disable)
    for (int32_t ly = 0; ly < maxWL; ++ly) {
        __ubuf__ uint32_t* gDst = reinterpret_cast<__ubuf__ uint32_t*>((ly == 0) ? fB : fOut);
        vgather(gDst, gIdx, rawBaseAddr, 8U, alReps);
        if (ly > 0) {
            pipe_barrier(PIPE_V);
            vadd(fB, fB, fOut, alReps, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
        }
        gIdx += lstr;
    }
    if (maxWL == 1) pipe_barrier(PIPE_V);

    if (hPadded) {
        set_vector_mask(0, (uint64_t(1) << strideW) - 1ULL);
        const uint8_t repB = static_cast<uint8_t>(B);
        const uint8_t pBU8 = (B == 1) ? 0U : static_cast<uint8_t>(td->hotAux2 >> 16);
        const int32_t hF0  = isCirc ? (outH - pfH) : (pfH - 1);
        const int32_t hB0  = isCirc ? 0 : (outH - 1);
        const int32_t dInc = isCirc ? strideW : -strideW;
        #pragma clang loop unroll(disable)
        for (int32_t side = 0; side < 2; ++side) {
            const int32_t cnt = (side == 0) ? pfH : pbH;
            __ubuf__ float* dPtr = fB + (pfH + ((side == 0) ? hF0 : hB0)) * strideW;
            __ubuf__ float* sPtr = fB + ((side == 0) ? 0 : (pfH + outH)) * strideW;
            #pragma clang loop unroll(disable)
            for (int32_t k = 0; k < cnt; ++k) {
                vadd(dPtr, dPtr, sPtr, repB, 1, 1, 1, pBU8, pBU8, pBU8);
                dPtr += dInc;
                sPtr += strideW;
            }
            if (cnt > 0) pipe_barrier(PIPE_V);
        }
    }

    __ubuf__ float* rowSrc = fB + pfH * strideW;
    if (hPadded && B > 1) {
        auto* fPack = reinterpret_cast<__ubuf__ float*>(ub);
        const uint16_t lenBlk = static_cast<uint16_t>((outH * strideW) >> 3);
        const uint16_t gapBlk = static_cast<uint16_t>(((inH - outH) * strideW) >> 3);
        copy_ubuf_to_ubuf(fPack, rowSrc, 0, static_cast<uint16_t>(B), lenBlk, gapBlk, 0);
        if (outW != strideW || IS_HALF) pipe_barrier(PIPE_V);
        rowSrc = fPack;
    }

    __ubuf__ float* finalF = rowSrc;
    if (outW != strideW) {
        RunVReduceLeaf(fOut, rowSrc, maskBuf, td->vrElem32, td->vrReps32);
        if constexpr (IS_HALF) pipe_barrier(PIPE_V);
        finalF = fOut;
    }

    const uint32_t outTot = td->outTot32;
    if constexpr (IS_HALF) {
        set_vector_mask(0, ~uint64_t(0));
        vconv_f322f16(oUb, finalF, static_cast<uint8_t>((outTot + 63U) >> 6), 1, 1, 4, 8);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        DirectStore1D<T>(reinterpret_cast<__gm__ T*>(y), oUb, outTot * 2U);
    } else {
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        DirectStore1D<T>(reinterpret_cast<__gm__ T*>(y), reinterpret_cast<__ubuf__ T*>(finalF), outTot * 4U);
    }
}

// ============================================================================
// ENGINE 8: General Aligned Non-Constant Leaf (wide inW<=768, tall rAl8<=2040, outW==1)
// ============================================================================
template <typename T, typename P>
__aicore__ inline void RunAlGen(GM_ADDR x, GM_ADDR paddings, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    constexpr bool IS_HALF = (sizeof(T) == 2);
    auto const* td = reinterpret_cast<__gm__ const PadV3GradTilingData*>(tiling);
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(const_cast<__gm__ PadV3GradTilingData*>(td)), 0);
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(paddings), 0);

    const int32_t xTotal = static_cast<int32_t>(td->xTotal32);
    auto* ub      = reinterpret_cast<__ubuf__ uint8_t*>(get_imm(0));
    auto* xUb     = reinterpret_cast<__ubuf__ T*>(ub);                  // 16640 B
    auto* fA      = reinterpret_cast<__ubuf__ float*>(ub + 16640U);     // 16640 B
    auto* packUb  = reinterpret_cast<__ubuf__ float*>(ub + 33280U);     // 16640 B
    auto* trUb    = reinterpret_cast<__ubuf__ float*>(ub + 49920U);     // 49152 B = 12288 f32
    auto* bkUb    = reinterpret_cast<__ubuf__ float*>(ub + 99072U);     // 49152 B = 12288 f32
    auto* fOut    = reinterpret_cast<__ubuf__ float*>(ub + 148224U);    // 16640 B
    auto* oUb     = reinterpret_cast<__ubuf__ T*>(ub + 164864U);        // 8192 B
    auto* maskBuf = reinterpret_cast<__ubuf__ uint32_t*>(ub + 173056U); // 256 B

    DirectLoad1D<T>(xUb, reinterpret_cast<__gm__ T*>(x), static_cast<uint32_t>(xTotal) * sizeof(T));
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);

    const uint32_t meta0   = td->meta0;
    const int32_t B        = static_cast<int32_t>(td->batch32);
    const int32_t inH      = static_cast<int32_t>(td->inH32);
    const int32_t inW      = static_cast<int32_t>(td->inW32);
    const int32_t outHHost = static_cast<int32_t>(td->outH32);
    const int32_t outWHost = static_cast<int32_t>(td->outW32);
    const int32_t R        = static_cast<int32_t>(meta0 & 0xFU);
    const uint32_t mode    = (meta0 >> 4) & 0xFU;
    const bool contig      = ((meta0 >> 9) & 1U) != 0U;
    if constexpr (sizeof(P) == 8) {
        if (R > 4) dc_preload(reinterpret_cast<__gm__ uint64_t*>(paddings), 64);
    }

    auto const* pGm = reinterpret_cast<__gm__ const P*>(paddings);
    const int32_t pStr = contig ? 2 : 1, pBack = contig ? 1 : R;
    int32_t outerOr = 0, fi = 0;
    #pragma clang loop unroll(disable)
    for (int32_t d = 0; d < R - 2; ++d) {
        outerOr |= static_cast<int32_t>(pGm[fi]) | static_cast<int32_t>(pGm[fi + pBack]);
        fi += pStr;
    }
    const int32_t pfH = static_cast<int32_t>(pGm[fi]);
    const int32_t pbH = static_cast<int32_t>(pGm[fi + pBack]);
    fi += pStr;
    const int32_t pfW = static_cast<int32_t>(pGm[fi]);
    const int32_t pbW = static_cast<int32_t>(pGm[fi + pBack]);

    const int32_t outH = inH - pfH - pbH, outW = inW - pfW - pbW;
    const uint32_t aux0    = td->hotAux0;
    const uint32_t aux2    = td->hotAux2;
    const int32_t RAl16    = static_cast<int32_t>(aux0 & 0xFFFFU);
    const int32_t outWAl16 = static_cast<int32_t>(aux0 >> 16);
    const int32_t RAl8     = static_cast<int32_t>(aux2 & 0xFFFFU);
    const bool hPadded = (pfH | pbH) != 0, wPadded = (pfW | pbW) != 0;
    const int32_t limH = (mode == 2U) ? (outH - 1) : outH;
    const int32_t limW = (mode == 2U) ? (outW - 1) : outW;
    const bool singleH = (mode <= 1U) || (outH == 1) || (pfH <= limH && pbH <= limH);
    const bool singleW = (mode <= 1U) || (outW == 1) || (pfW <= limW && pbW <= limW);
    const int32_t negOr = pfH | pbH | pfW | pbW;

    if (__builtin_expect((negOr <= 0) || (outerOr != 0) || (outH != outHHost) || (outW != outWHost) ||
                         !singleH || !singleW ||
                         (hPadded && ((mode == 1U) || (outH == 1)) && B == 1 && (pfH > 32 || pbH > 32)) ||
                         (wPadded && outW > 1 && (pfW + outWAl16) * RAl16 > 12288), 0)) {
        RunCold5<T, P>(x, paddings, y, workspace, tiling);
        return;
    }

    const bool needVRed = wPadded && (outW > 1) && (outW != outWAl16);
    if (needVRed) {
        if (__builtin_expect(outWAl16 <= 64, 1)) {
            maskBuf[0] = td->rowMask0;
            maskBuf[1] = td->rowMask1;
        } else {
            const int32_t nW = AlignUp8((outWAl16 + 31) >> 5);
            #pragma clang loop unroll(disable)
            for (int32_t w = 0; w < nW; ++w) {
                const int32_t rem = outW - (w << 5);
                maskBuf[w] = (rem >= 32) ? 0xFFFFFFFFU : ((rem > 0) ? ((1U << rem) - 1U) : 0U);
            }
        }
        set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    }

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    set_mask_norm();
    __ubuf__ float* hSrc = fA;
    if constexpr (IS_HALF) {
        set_vector_mask(0, ~uint64_t(0));
        vconv_f162f32(fA, xUb, static_cast<uint8_t>((xTotal + 63) >> 6), 1, 1, 8, 4);
        pipe_barrier(PIPE_V);
    } else {
        hSrc = reinterpret_cast<__ubuf__ float*>(xUb);
    }

    __ubuf__ float* finalF = hSrc;
    #pragma clang loop unroll(disable)
    for (int32_t pass = 0; pass < 2; ++pass) {
        const bool isH       = (pass == 0);
        __ubuf__ float* buf  = isH ? hSrc : trUb;
        const int32_t bCnt   = isH ? B : 1;
        const int32_t inL    = isH ? inH : inW;
        const int32_t outL   = isH ? outH : outW;
        const int32_t pf     = isH ? pfH : pfW;
        const int32_t pb     = isH ? pbH : pbW;
        const int32_t rowStr = isH ? inW : RAl16;

        if ((pf | pb) != 0) {
            const bool isEdg     = (mode == MODE_EDGE) || (outL == 1);
            const int32_t f0     = isEdg ? 0 : ((mode == MODE_CIRCULAR) ? (outL - pf) : (pf - (mode == MODE_SYMMETRIC ? 1 : 0)));
            const int32_t b0     = isEdg ? (outL - 1) : ((mode == MODE_CIRCULAR) ? 0 : (outL - (mode == MODE_REFLECT ? 2 : 1)));
            const int32_t dInc   = isEdg ? 0 : ((mode == MODE_CIRCULAR) ? rowStr : -rowStr);
            const bool narrow    = (rowStr <= 64);
            const int32_t pBlksL = (inL * rowStr) >> 3;
            const bool batchVec  = (bCnt == 1) || (narrow && pBlksL <= 255);
            const int32_t bLoop  = batchVec ? 1 : bCnt;
            const uint8_t repB   = batchVec ? static_cast<uint8_t>(bCnt) : 1U;
            const uint8_t pBU8   = (bCnt == 1 || !batchVec) ? 0U : static_cast<uint8_t>(pBlksL);
            const uint8_t f64    = static_cast<uint8_t>(rowStr >> 6);
            const int32_t r64    = rowStr & 63;
            const uint64_t r64M  = (r64 > 0) ? ((uint64_t(1) << r64) - 1ULL) : 0ULL;
            if (narrow) set_vector_mask(0, (rowStr == 64) ? ~uint64_t(0) : ((uint64_t(1) << rowStr) - 1ULL));
            __ubuf__ float* base = buf;
            const int32_t planeL = inL * rowStr;
            #pragma clang loop unroll(disable)
            for (int32_t b = 0; b < bLoop; ++b) {
                #pragma clang loop unroll(disable)
                for (int32_t side = 0; side < 2; ++side) {
                    const int32_t cnt   = (side == 0) ? pf : pb;
                    const int32_t sBase = (side == 0) ? 0 : (pf + outL);
                    const int32_t dr    = (side == 0) ? f0 : b0;
                    __ubuf__ float* dPtr = base + (pf + dr) * rowStr;
                    __ubuf__ float* sPtr = base + sBase * rowStr;
                    #pragma clang loop unroll(disable)
                    for (int32_t k = 0; k < cnt; ++k) {
                        if (__builtin_expect(narrow, 1)) {
                            vadd(dPtr, dPtr, sPtr, repB, 1, 1, 1, pBU8, pBU8, pBU8);
                        } else {
                            set_vector_mask(0, ~uint64_t(0));
                            vadd(dPtr, dPtr, sPtr, f64, 1, 1, 1, 8, 8, 8);
                            if (r64 > 0) {
                                set_vector_mask(0, r64M);
                                const int32_t off64 = static_cast<int32_t>(f64) << 6;
                                vadd(dPtr + off64, dPtr + off64, sPtr + off64, 1, 1, 1, 1, 8, 8, 8);
                            }
                        }
                        if (isEdg) pipe_barrier(PIPE_V);
                        dPtr += dInc;
                        sPtr += rowStr;
                    }
                    if (cnt > 0 && !isEdg) pipe_barrier(PIPE_V);
                }
                base += planeL;
            }
        }

        if (isH) {
            if (hPadded) {
                if (B == 1) {
                    hSrc = hSrc + pfH * inW;
                } else {
                    const uint16_t lenBlk = static_cast<uint16_t>((outH * inW) >> 3);
                    const uint16_t gapBlk = static_cast<uint16_t>(((inH - outH) * inW) >> 3);
                    copy_ubuf_to_ubuf(packUb, hSrc + pfH * inW, 0, static_cast<uint16_t>(B), lenBlk, gapBlk, 0);
                    if (wPadded || IS_HALF) pipe_barrier(PIPE_V);
                    hSrc = packUb;
                }
            }
            if (!wPadded) { finalF = hSrc; break; }
        } else if (outW == 1) {
            finalF = trUb + pfW * RAl16;
            break;
        }

        const int32_t nStrips   = isH ? (RAl16 >> 4) : (outWAl16 >> 4);
        const int32_t nColBlks  = isH ? (inW >> 3) : (RAl8 >> 3);
        const int32_t dstStride = isH ? RAl16 : outWAl16;
        const uint64_t sRowB    = static_cast<uint64_t>(rowStr) * 4ULL;
        const uint64_t dRowB    = static_cast<uint64_t>(dstStride) * 4ULL;
        const bool colMaj       = (nColBlks >= nStrips);
        const int32_t outCnt    = colMaj ? nStrips : nColBlks;
        const uint8_t repCnt    = static_cast<uint8_t>(colMaj ? nColBlks : nStrips);
        const uint64_t sStep    = colMaj ? (16ULL * sRowB) : 32ULL;
        const uint64_t dStep    = colMaj ? 64ULL : (8ULL * dRowB);
        const uint16_t sRep     = (repCnt > 1U) ? (colMaj ? 1U : static_cast<uint16_t>(2 * rowStr)) : 0U;
        const uint16_t dRep     = (repCnt > 1U) ? (colMaj ? static_cast<uint16_t>(dstStride) : 2U) : 0U;
        uint64_t sp             = reinterpret_cast<uint64_t>(isH ? hSrc : (trUb + pfW * RAl16));
        uint64_t dp             = reinterpret_cast<uint64_t>(isH ? trUb : bkUb);
        #pragma clang loop unroll(disable)
        for (int32_t it = 0; it < outCnt; ++it) {
            SetVaSrc16Slim(sp, sRowB);
            SetVaDst16Slim(dp, dRowB);
            scatter_vnchwconv_b32(VA0, VA2, repCnt, dRep, sRep);
            sp += sStep;
            dp += dStep;
        }
        if (isH || needVRed || IS_HALF) pipe_barrier(PIPE_V);
        finalF = bkUb;
    }

    if (needVRed) {
        wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
        RunVReduceLeaf(fOut, bkUb, maskBuf, td->vrElem32, td->vrReps32);
        if constexpr (IS_HALF) pipe_barrier(PIPE_V);
        finalF = fOut;
    }

    const uint32_t outTot = td->outTot32;
    if constexpr (IS_HALF) {
        set_vector_mask(0, ~uint64_t(0));
        vconv_f322f16(oUb, finalF, static_cast<uint8_t>((outTot + 63U) >> 6), 1, 1, 4, 8);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        DirectStore1D<T>(reinterpret_cast<__gm__ T*>(y), oUb, outTot * 2U);
    } else {
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        DirectStore1D<T>(reinterpret_cast<__gm__ T*>(y), reinterpret_cast<__ubuf__ T*>(finalF), outTot * 4U);
    }
}

} // namespace NsPadV3Grad

#endif // __PADV3GRAD_H__
