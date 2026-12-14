#ifndef STRIDED_SLICE_GRAD_H
#define STRIDED_SLICE_GRAD_H

#define K_MAX_SHAPE_DIM 0
#include "kernel_operator.h"
#include "strided_slice_grad_tiling_data.h"
#include "strided_slice_grad_tiling_key.h"

namespace NsStridedSliceGrad {

using namespace AscendC;

constexpr int32_t MAX_DIM  = STRIDEDSLICEGRAD_MAX_DIM_NUM;
constexpr int32_t MAX_SPEC = STRIDEDSLICEGRAD_MAX_SPEC_LEN;

// ============================================================================
// Basic scalar math helpers
// ============================================================================
__aicore__ inline int64_t MinI64(int64_t a, int64_t b) { return a < b ? a : b; }
__aicore__ inline int64_t MaxI64(int64_t a, int64_t b) { return a > b ? a : b; }
__aicore__ inline int32_t MinI32(int32_t a, int32_t b) { return a < b ? a : b; }
__aicore__ inline int32_t MaxI32(int32_t a, int32_t b) { return a > b ? a : b; }
__aicore__ inline int64_t AlignUpI64(int64_t x, int64_t a) { return ((x + a - 1) / a) * a; }
__aicore__ inline int32_t AlignUpI32(int32_t x, int32_t a) { return ((x + a - 1) / a) * a; }
__aicore__ inline uint32_t AlignUpU32(uint32_t x, uint32_t a) { return ((x + a - 1U) / a) * a; }
__aicore__ inline int64_t CeilDivI64(int64_t a, int64_t b) { return (a + b - 1) / b; }

__aicore__ inline int64_t CeilDivSigned(int64_t a, int64_t b)
{
    return (a >= 0) ? ((a + b - 1) / b) : (-((-a) / b));
}

__aicore__ inline int64_t FloorDivSigned(int64_t a, int64_t b)
{
    return (a >= 0) ? (a / b) : (-(((-a) + b - 1) / b));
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

__aicore__ inline int64_t LcmI64(int64_t a, int64_t b)
{
    return (a / GcdI64(a, b)) * b;
}

// ============================================================================
// Raw 910B (DAV_2201) DMA & Vector Primitives (ZERO TPipe / GlobalTensor!)
// ============================================================================
__aicore__ inline void RawLoad1D(__ubuf__ uint8_t* dst, __gm__ uint8_t* src, uint32_t bytes)
{
    if (bytes == 0U) return;
    const uint64_t mask = reinterpret_cast<uint64_t>(dst) | reinterpret_cast<uint64_t>(src) | bytes;
    if ((mask & 31ULL) == 0ULL && (bytes >> 5) <= 65535U) {
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(dst), reinterpret_cast<__gm__ void*>(src),
                        0, 1, static_cast<uint16_t>(bytes >> 5), 0, 0);
    } else {
        copy_gm_to_ubuf_align_b8(dst, src, 0, 1, bytes, 0, 0, 0, 0);
    }
}

__aicore__ inline void RawStore1D(__gm__ uint8_t* dst, __ubuf__ uint8_t* src, uint32_t bytes)
{
    if (bytes == 0U) return;
    const uint64_t mask = reinterpret_cast<uint64_t>(dst) | reinterpret_cast<uint64_t>(src) | bytes;
    if ((mask & 31ULL) == 0ULL && (bytes >> 5) <= 65535U) {
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(dst), reinterpret_cast<__ubuf__ void*>(src),
                        0, 1, static_cast<uint16_t>(bytes >> 5), 0, 0);
    } else {
        copy_ubuf_to_gm_align_b8(dst, src, 0, 1, bytes, 0, 0, 0, 0);
    }
}

__aicore__ inline void VecDupI32(__ubuf__ int32_t* dst, int32_t val, int32_t n)
{
    if (n <= 0) return;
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

__aicore__ inline void VecDupZeroBytes(__ubuf__ uint8_t* dst, uint32_t bytes)
{
    const int32_t n = AlignUpI32(static_cast<int32_t>((bytes + 3U) >> 2), 8);
    VecDupI32(reinterpret_cast<__ubuf__ int32_t*>(dst), 0, n);
}

__aicore__ inline void VecAddsI32(__ubuf__ int32_t* dst, __ubuf__ int32_t* src, int32_t sc, int32_t n)
{
    if (n <= 0) return;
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
    if (n <= 0) return;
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

__aicore__ inline void VecMaxsI32(__ubuf__ int32_t* dst, __ubuf__ int32_t* src, int32_t sc, int32_t n)
{
    if (n <= 0) return;
    set_mask_norm();
    int32_t off = 0;
    while (n - off >= 64) {
        int32_t reps = (n - off) >> 6;
        if (reps > 255) reps = 255;
        set_vector_mask(0, ~uint64_t(0));
        vmaxs(dst + off, src + off, sc, static_cast<uint8_t>(reps), 1, 1, 8, 8);
        off += reps << 6;
    }
    const int32_t rem = n - off;
    if (rem > 0) {
        set_vector_mask(0, (uint64_t(1) << rem) - 1ULL);
        vmaxs(dst + off, src + off, sc, 1, 1, 1, 8, 8);
    }
}

__aicore__ inline void VecGatherB32(__ubuf__ uint32_t* dst, __ubuf__ uint32_t* src, __ubuf__ uint32_t* idx, int32_t n)
{
    if (n <= 0) return;
    set_mask_norm();
    const uint32_t baseAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(src));
    int32_t off = 0;
    while (n - off >= 64) {
        int32_t reps = (n - off) >> 6;
        if (reps > 255) reps = 255;
        set_vector_mask(0, ~uint64_t(0));
        vgather(dst + off, idx + off, baseAddr, 8U, static_cast<uint8_t>(reps));
        off += reps << 6;
    }
    const int32_t rem = n - off;
    if (rem > 0) {
        set_vector_mask(0, (uint64_t(1) << rem) - 1ULL);
        vgather(dst + off, idx + off, baseAddr, 8U, 1);
    }
}

__aicore__ inline void VecGatherB16(__ubuf__ uint16_t* dst, __ubuf__ uint16_t* src, __ubuf__ uint32_t* idx, int32_t n)
{
    if (n <= 0) return;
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

__aicore__ inline void VecGatherByWidth(__ubuf__ uint8_t* dst, __ubuf__ uint8_t* src,
                                        __ubuf__ uint32_t* idx, int32_t eB, int32_t n)
{
    if (eB == 4) {
        VecGatherB32(reinterpret_cast<__ubuf__ uint32_t*>(dst),
                     reinterpret_cast<__ubuf__ uint32_t*>(src), idx, n);
    } else {
        VecGatherB16(reinterpret_cast<__ubuf__ uint16_t*>(dst),
                     reinterpret_cast<__ubuf__ uint16_t*>(src), idx, n);
    }
}

// Bit-exact uint8 <-> half conversion (every uint8 0..255 is exact in IEEE-754 fp16!)
__aicore__ inline void VecU8ToF16(__ubuf__ half* dst, __ubuf__ uint8_t* src, int32_t n)
{
    if (n <= 0) return;
    set_mask_norm();
    int32_t off = 0;
    while (n - off >= 128) {
        int32_t reps = (n - off) >> 7;
        if (reps > 255) reps = 255;
        set_vector_mask(~uint64_t(0), ~uint64_t(0));
        vconv_u82f16(dst + off, src + off, static_cast<uint8_t>(reps), 1, 1, 8, 4);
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
        vconv_u82f16(dst + off, src + off, 1, 1, 1, 8, 4);
    }
}

__aicore__ inline void VecF16ToU8(__ubuf__ uint8_t* dst, __ubuf__ half* src, int32_t n)
{
    if (n <= 0) return;
    set_mask_norm();
    int32_t off = 0;
    while (n - off >= 128) {
        int32_t reps = (n - off) >> 7;
        if (reps > 255) reps = 255;
        set_vector_mask(~uint64_t(0), ~uint64_t(0));
        vconv_f162u8(dst + off, src + off, static_cast<uint8_t>(reps), 1, 1, 4, 8);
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
        vconv_f162u8(dst + off, src + off, 1, 1, 1, 4, 8);
    }
}

// ============================================================================
// SlicePlan & Scalar L1-DCache Parser (ZERO MTE2 DMA for begin/end/strides!)
// ============================================================================
struct DimParam {
    int64_t outDim;
    int64_t start;
    int64_t step;
    int64_t count;
    int64_t dyStride;
};

struct SlicePlan {
    int32_t cRank;
    int32_t elemBytes;
    int64_t totalNum;
    int64_t dyTotal;
    bool isEmpty;
    bool isIdentity;
    DimParam d[MAX_DIM];
};

__aicore__ inline void NormalizeSlice1D(int64_t st, int64_t en, int64_t sp, int64_t dim,
                                        int64_t& outStart, int64_t& outStep, int64_t& outCount)
{
    if (sp == 0) sp = 1;
    if (__builtin_expect(sp == 1, 1)) {
        if (st < 0) st += dim;
        if (st < 0) st = 0;
        else if (st > dim) st = dim;
        if (en < 0) en += dim;
        if (en < 0) en = 0;
        else if (en > dim) en = dim;
        outStart = st;
        outStep = 1;
        outCount = (en > st) ? (en - st) : 0;
        return;
    }
    if (sp > 0) {
        if (st < 0) st += dim;
        if (st < 0) st = 0;
        else if (st > dim) st = dim;
        if (en < 0) en += dim;
        if (en < 0) en = 0;
        else if (en > dim) en = dim;
        outStart = st;
        outStep = sp;
        outCount = (en > st) ? ((en - st + sp - 1) / sp) : 0;
    } else {
        if (st < 0) st += dim;
        if (st < -1) st = -1;
        else if (st > dim - 1) st = dim - 1;
        if (en < 0) en += dim;
        if (en < -1) en = -1;
        else if (en > dim - 1) en = dim - 1;
        outStart = st;
        outStep = sp;
        if (sp == -1) {
            outCount = (st > en) ? (st - en) : 0;
        } else {
            const int64_t s2 = -sp;
            outCount = (st > en) ? ((st - en + s2 - 1) / s2) : 0;
        }
    }
}

__aicore__ inline __attribute__((noinline, cold)) void NormalizeSliceNonUnit_I32(
    int64_t st64, int64_t en64, int64_t sp64, int32_t dim,
    int32_t& outStart, int32_t& outStep, int32_t& outCount)
{
    if (sp64 == 0) sp64 = 1;
    if (sp64 > 0) {
        int32_t st = (st64 < -dim) ? 0 : ((st64 > dim) ? dim : static_cast<int32_t>(st64));
        if (st < 0) st += dim;
        int32_t en = (en64 < -dim) ? 0 : ((en64 > dim) ? dim : static_cast<int32_t>(en64));
        if (en < 0) en += dim;
        outStart = st;
        if (en <= st) {
            outStep = 1;
            outCount = 0;
        } else if (sp64 >= static_cast<int64_t>(en - st)) {
            outStep = 1;
            outCount = 1;
        } else {
            const int32_t sp = static_cast<int32_t>(sp64);
            outStep = sp;
            outCount = (en - st + sp - 1) / sp;
        }
    } else {
        int32_t st = (st64 < -dim - 1) ? -1 : ((st64 > dim - 1) ? (dim - 1) : static_cast<int32_t>(st64));
        if (st < 0) st += dim;
        if (st < -1) st = -1;
        int32_t en = (en64 < -dim - 1) ? -1 : ((en64 > dim - 1) ? (dim - 1) : static_cast<int32_t>(en64));
        if (en < 0) en += dim;
        if (en < -1) en = -1;
        outStart = st;
        if (st <= en) {
            outStep = -1;
            outCount = 0;
        } else if (sp64 == -1) {
            outStep = -1;
            outCount = st - en;
        } else if (sp64 <= -static_cast<int64_t>(st - en)) {
            outStep = 1;
            outCount = 1;
        } else {
            const int32_t s2 = static_cast<int32_t>(-sp64);
            outStep = -s2;
            outCount = (st - en + s2 - 1) / s2;
        }
    }
}

__aicore__ inline void NormalizeSlice1D_I32(
    int64_t st64, int64_t en64, int64_t sp64, int32_t dim,
    int32_t& outStart, int32_t& outStep, int32_t& outCount)
{
    if (__builtin_expect(sp64 == 1, 1)) {
        int32_t st = (st64 < -dim) ? 0 : ((st64 > dim) ? dim : static_cast<int32_t>(st64));
        if (st < 0) st += dim;
        int32_t en = (en64 < -dim) ? 0 : ((en64 > dim) ? dim : static_cast<int32_t>(en64));
        if (en < 0) en += dim;
        outStart = st;
        outStep = 1;
        outCount = (en > st) ? (en - st) : 0;
        return;
    }
    NormalizeSliceNonUnit_I32(st64, en64, sp64, dim, outStart, outStep, outCount);
}

__aicore__ inline int64_t ReadGmIdx(GM_ADDR ptr, int32_t i, bool is64)
{
    if (is64) {
        return reinterpret_cast<__gm__ const int64_t*>(ptr)[i];
    }
    return static_cast<int64_t>(reinterpret_cast<__gm__ const int32_t*>(ptr)[i]);
}

__aicore__ inline int64_t GetOutDim(__gm__ const StridedSliceGradTilingData* td, int32_t d)
{
    if (d == 0) return static_cast<int64_t>(td->outD0);
    if (d == 1) return static_cast<int64_t>(td->outD1);
    if (d == 2) return static_cast<int64_t>(td->outD2);
    if (d == 3) return static_cast<int64_t>(td->outD3);
    return static_cast<int64_t>(td->outShapeHi[d - 4]);
}

__aicore__ inline int64_t GetDyDim(__gm__ const StridedSliceGradTilingData* td, int32_t d)
{
    if (d == 0) return static_cast<int64_t>(td->dyD0);
    if (d == 1) return static_cast<int64_t>(td->dyD1);
    if (d == 2) return static_cast<int64_t>(td->dyD2);
    if (d == 3) return static_cast<int64_t>(td->dyD3);
    return static_cast<int64_t>(td->dyShapeHi[d - 4]);
}

__aicore__ inline void FinalizeAndCollapsePlan(DimParam* raw, int32_t rank, SlicePlan& plan)
{
    for (int32_t d = 0; d < rank; ++d) {
        if (raw[d].outDim <= 0 || raw[d].count <= 0) {
            plan.isEmpty = true;
            return;
        }
    }

    int32_t cr = 0;
    for (int32_t d = 0; d < rank; ++d) {
        if (raw[d].outDim == 1) continue;
        plan.d[cr] = raw[d];
        if (plan.d[cr].count == 1) plan.d[cr].step = 1;
        ++cr;
    }
    if (cr == 0) {
        plan.d[0] = {1, 0, 1, 1, 1};
        cr = 1;
    }

    // Right-to-left collapsing:
    //   Rule A: step==1 followed by full dim with compatible dyStride merges!
    //   Rule B: two adjacent single-element dims (count==1 && count==1) merge into one single-element dim!
    for (int32_t d = cr - 2; d >= 0; --d) {
        DimParam& cur = plan.d[d];
        DimParam& nxt = plan.d[d + 1];
        const bool nxtFull = (nxt.start == 0 && nxt.step == 1 && nxt.count == nxt.outDim);
        const bool strOk = (cur.count == 1) || (cur.dyStride == nxt.dyStride * nxt.count);
        if (nxtFull && cur.step == 1 && strOk) {
            cur.outDim *= nxt.outDim;
            cur.start *= nxt.outDim;
            cur.count *= nxt.count;
            cur.dyStride = nxt.dyStride;
            for (int32_t j = d + 1; j < cr - 1; ++j) plan.d[j] = plan.d[j + 1];
            --cr;
        } else if (cur.count == 1 && nxt.count == 1) {
            cur.outDim *= nxt.outDim;
            cur.start = cur.start * nxt.outDim + nxt.start;
            cur.step = 1;
            cur.count = 1;
            cur.dyStride = 0;
            for (int32_t j = d + 1; j < cr - 1; ++j) plan.d[j] = plan.d[j + 1];
            --cr;
        }
    }

    if (plan.d[cr - 1].count == 1) plan.d[cr - 1].dyStride = 1;

    plan.cRank = cr;
    if (cr == 1 && plan.d[0].start == 0 && plan.d[0].step == 1 &&
        plan.d[0].count == plan.d[0].outDim &&
        (plan.d[0].count == 1 || plan.d[0].dyStride == 1) &&
        plan.dyTotal == plan.totalNum) {
        plan.isIdentity = true;
    }
}

// Optional 8-byte -> 4-byte folding for vgather engines (when innermost dim is step==1)
__aicore__ inline void Fold8BTo4B(SlicePlan& plan)
{
    if (plan.elemBytes != 8 || plan.cRank <= 0 || plan.isEmpty) return;
    int32_t cr = plan.cRank;
    DimParam& last = plan.d[cr - 1];
    if (last.step == 1 && (last.count == 1 || last.dyStride == 1)) {
        for (int32_t d = 0; d < cr - 1; ++d) {
            plan.d[d].dyStride *= 2;
        }
        last.outDim *= 2;
        last.start *= 2;
        last.count *= 2;
        last.dyStride = 1;
        plan.elemBytes = 4;
        plan.totalNum *= 2;
        plan.dyTotal *= 2;
        for (int32_t d = cr - 2; d >= 0; --d) {
            DimParam& cur = plan.d[d];
            DimParam& nxt = plan.d[d + 1];
            const bool nxtFull = (nxt.start == 0 && nxt.step == 1 && nxt.count == nxt.outDim);
            const bool strOk = (cur.count == 1) || (cur.dyStride == nxt.dyStride * nxt.count);
            if (nxtFull && cur.step == 1 && strOk) {
                cur.outDim *= nxt.outDim;
                cur.start *= nxt.outDim;
                cur.count *= nxt.count;
                cur.dyStride = nxt.dyStride;
                for (int32_t j = d + 1; j < cr - 1; ++j) plan.d[j] = plan.d[j + 1];
                --cr;
            }
        }
        if (plan.d[cr - 1].count == 1) plan.d[cr - 1].dyStride = 1;
        plan.cRank = cr;
    }
}

__aicore__ inline bool CheckDyContiguous(const SlicePlan& plan, int32_t fromDim)
{
    int64_t expStr = 1;
    for (int32_t d = plan.cRank - 1; d >= fromDim; --d) {
        if (plan.d[d].count > 1 && plan.d[d].dyStride != expStr) return false;
        expStr *= plan.d[d].count;
    }
    return true;
}

// Cold path for masks / specLen != rank / rank > 4 / _numpy_impl fallback (keeps hot leaf .text tiny!)
__aicore__ inline __attribute__((noinline)) void ParsePlanCold(
    GM_ADDR begin, GM_ADDR end, GM_ADDR strides,
    __gm__ const StridedSliceGradTilingData* td, uint32_t meta0, SlicePlan& plan)
{
    const int32_t rank    = static_cast<int32_t>(meta0 & 0x1FU);
    const int32_t dyRank  = static_cast<int32_t>((meta0 >> 5) & 0x1FU);
    int32_t specLen       = static_cast<int32_t>((meta0 >> 10) & 0x1FU);
    if (specLen > MAX_SPEC) specLen = MAX_SPEC;
    const bool bIs64      = ((meta0 >> 17) & 1U) != 0U;
    const bool eIs64      = ((meta0 >> 18) & 1U) != 0U;
    const bool sIs64      = ((meta0 >> 19) & 1U) != 0U;

    dc_preload(reinterpret_cast<__gm__ uint64_t*>(const_cast<__gm__ StridedSliceGradTilingData*>(td)), 32);
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(const_cast<__gm__ StridedSliceGradTilingData*>(td)), 64);
    if (rank > 4 || dyRank > 4) {
        dc_preload(reinterpret_cast<__gm__ uint64_t*>(const_cast<__gm__ StridedSliceGradTilingData*>(td)), 96);
        dc_preload(reinterpret_cast<__gm__ uint64_t*>(const_cast<__gm__ StridedSliceGradTilingData*>(td)), 128);
        dc_preload(reinterpret_cast<__gm__ uint64_t*>(const_cast<__gm__ StridedSliceGradTilingData*>(td)), 160);
    }
    if (specLen > 8) {
        if (bIs64) dc_preload(reinterpret_cast<__gm__ uint64_t*>(begin), 64);
        if (eIs64) dc_preload(reinterpret_cast<__gm__ uint64_t*>(end), 64);
        if (sIs64) dc_preload(reinterpret_cast<__gm__ uint64_t*>(strides), 64);
    }

    int64_t beginV[MAX_SPEC], endV[MAX_SPEC], strideV[MAX_SPEC];
    for (int32_t i = 0; i < specLen; ++i) {
        beginV[i]  = ReadGmIdx(begin, i, bIs64);
        endV[i]    = ReadGmIdx(end, i, eIs64);
        strideV[i] = ReadGmIdx(strides, i, sIs64);
    }

    int64_t dyStr[MAX_DIM];
    int64_t acc = 1;
    for (int32_t d = dyRank - 1; d >= 0; --d) {
        dyStr[d] = acc;
        acc *= GetDyDim(td, d);
    }

    const int64_t bMask  = static_cast<int64_t>(td->masks[0]);
    const int64_t eMask  = static_cast<int64_t>(td->masks[1]);
    const int64_t elMask = static_cast<int64_t>(td->masks[2]);
    const int64_t nMask  = static_cast<int64_t>(td->masks[3]);
    const int64_t sMask  = static_cast<int64_t>(td->masks[4]);

    DimParam raw[MAX_DIM];
    int64_t expD[MAX_DIM];
    int32_t expN = 0;

    bool directOk = false;
    if ((bMask | eMask | elMask | nMask | sMask) == 0 && specLen == rank && dyRank == rank) {
        directOk = true;
        for (int32_t d = 0; d < rank; ++d) {
            const int64_t dim = GetOutDim(td, d);
            raw[d].outDim = dim;
            raw[d].dyStride = dyStr[d];
            NormalizeSlice1D(beginV[d], endV[d], strideV[d], dim, raw[d].start, raw[d].step, raw[d].count);
            if (raw[d].count != GetDyDim(td, d)) directOk = false;
        }
    }

    if (!directOk) {
        int64_t nConsume = 0;
        for (int32_t i = 0; i < specLen; ++i) {
            if (((nMask >> i) & 1LL) == 0 && ((elMask >> i) & 1LL) == 0) ++nConsume;
        }
        int32_t yDim = 0, dyDim = 0;
        expN = 0;
        bool ellipsisDone = false;
        for (int32_t i = 0; i < specLen; ++i) {
            if (((nMask >> i) & 1LL) != 0) {
                if (expN < MAX_DIM) expD[expN++] = 1;
                ++dyDim;
                continue;
            }
            if (((elMask >> i) & 1LL) != 0 && !ellipsisDone) {
                ellipsisDone = true;
                int64_t expand = static_cast<int64_t>(rank) - nConsume;
                for (int64_t e = 0; e < expand && yDim < rank; ++e) {
                    const int64_t dim = GetOutDim(td, yDim);
                    raw[yDim] = {dim, 0, 1, dim, (dyDim < dyRank) ? dyStr[dyDim] : 0};
                    if (expN < MAX_DIM) expD[expN++] = dim;
                    ++yDim;
                    ++dyDim;
                }
                continue;
            }
            if (yDim >= rank) break;
            const int64_t dim = GetOutDim(td, yDim);
            if (((sMask >> i) & 1LL) != 0) {
                int64_t hit = (((bMask >> i) & 1LL) != 0) ? 0 : beginV[i];
                if (hit < 0) hit += dim;
                if (hit < 0) hit = 0;
                if (dim > 0 && hit > dim - 1) hit = dim - 1;
                raw[yDim] = {dim, hit, 1, (dim > 0) ? 1 : 0, 0};
                ++yDim;
                continue;
            }
            const int64_t sp = strideV[i];
            const int64_t st = (((bMask >> i) & 1LL) != 0) ? ((sp > 0) ? 0 : (dim - 1)) : beginV[i];
            const int64_t en = (((eMask >> i) & 1LL) != 0) ? ((sp > 0) ? dim : (-dim - 1)) : endV[i];
            raw[yDim].outDim = dim;
            raw[yDim].dyStride = (dyDim < dyRank) ? dyStr[dyDim] : 0;
            NormalizeSlice1D(st, en, sp, dim, raw[yDim].start, raw[yDim].step, raw[yDim].count);
            if (expN < MAX_DIM) expD[expN++] = raw[yDim].count;
            ++yDim;
            ++dyDim;
        }
        for (int32_t d = yDim; d < rank; ++d) {
            const int64_t dim = GetOutDim(td, d);
            raw[d] = {dim, 0, 1, dim, (dyDim < dyRank) ? dyStr[dyDim] : 0};
            if (expN < MAX_DIM) expD[expN++] = dim;
            ++dyDim;
        }

        // Exact _numpy_impl fallback check (matches samples/reference.py)
        bool tfMatch = (expN == dyRank);
        if (tfMatch) {
            for (int32_t i = 0; i < dyRank; ++i) {
                if (expD[i] != GetDyDim(td, i)) { tfMatch = false; break; }
            }
        }
        if (!tfMatch) {
            const int32_t l = (specLen < rank) ? specLen : rank;
            int32_t n = 0;
            bool npMatch = true;
            for (int32_t i = 0; i < l; ++i) {
                if (((sMask >> i) & 1LL) != 0) continue;
                const int64_t dim = GetOutDim(td, i);
                const int64_t st = (((bMask >> i) & 1LL) != 0) ? 0 : beginV[i];
                const int64_t en = (((eMask >> i) & 1LL) != 0) ? dim : endV[i];
                int64_t ts, tsp, tcnt;
                NormalizeSlice1D(st, en, strideV[i], dim, ts, tsp, tcnt);
                if (n >= dyRank || tcnt != GetDyDim(td, n)) { npMatch = false; break; }
                ++n;
            }
            if (npMatch) {
                for (int32_t i = l; i < rank; ++i) {
                    if (n >= dyRank || GetOutDim(td, i) != GetDyDim(td, n)) { npMatch = false; break; }
                    ++n;
                }
            }
            if (npMatch && n == dyRank) {
                int32_t dIdx = 0;
                for (int32_t i = 0; i < l; ++i) {
                    const int64_t dim = GetOutDim(td, i);
                    if (((sMask >> i) & 1LL) != 0) {
                        int64_t hit = beginV[i];
                        if (hit < 0) hit += dim;
                        if (hit < 0) hit = 0;
                        if (dim > 0 && hit > dim - 1) hit = dim - 1;
                        raw[i] = {dim, hit, 1, (dim > 0) ? 1 : 0, 0};
                        continue;
                    }
                    const int64_t st = (((bMask >> i) & 1LL) != 0) ? 0 : beginV[i];
                    const int64_t en = (((eMask >> i) & 1LL) != 0) ? dim : endV[i];
                    raw[i].outDim = dim;
                    raw[i].dyStride = (dIdx < dyRank) ? dyStr[dIdx] : 0;
                    NormalizeSlice1D(st, en, strideV[i], dim, raw[i].start, raw[i].step, raw[i].count);
                    ++dIdx;
                }
                for (int32_t i = l; i < rank; ++i) {
                    const int64_t dim = GetOutDim(td, i);
                    raw[i] = {dim, 0, 1, dim, (dIdx < dyRank) ? dyStr[dIdx] : 0};
                    ++dIdx;
                }
            }
        }
    }

    FinalizeAndCollapsePlan(raw, rank, plan);
}

// Hot fast-path scalar plan builder (Cache Line 0 only for 1D..4D, handles begin/end/shrink masks inline!)
__aicore__ inline void BuildPlanScalar(
    GM_ADDR begin, GM_ADDR end, GM_ADDR strides,
    __gm__ const StridedSliceGradTilingData* td, uint32_t meta0,
    int64_t totalNum, int64_t dyTotal, SlicePlan& plan)
{
    const int32_t rank    = static_cast<int32_t>(meta0 & 0x1FU);
    const int32_t dyRank  = static_cast<int32_t>((meta0 >> 5) & 0x1FU);
    const int32_t specLen = static_cast<int32_t>((meta0 >> 10) & 0x1FU);
    const int32_t eShift  = static_cast<int32_t>((meta0 >> 15) & 0x3U);
    const bool bIs64      = ((meta0 >> 17) & 1U) != 0U;
    const bool eIs64      = ((meta0 >> 18) & 1U) != 0U;
    const bool sIs64      = ((meta0 >> 19) & 1U) != 0U;
    const bool hasAnyMask = ((meta0 >> 20) & 1U) != 0U;
    const bool hasElNew   = ((meta0 >> 27) & 1U) != 0U;

    plan.elemBytes  = 1 << eShift;
    plan.totalNum   = totalNum;
    plan.dyTotal    = dyTotal;
    plan.isEmpty    = (totalNum <= 0 || dyTotal <= 0);
    plan.isIdentity = false;
    plan.cRank      = rank;
    if (rank <= 0 || plan.isEmpty) return;

    if (__builtin_expect(!hasElNew && rank <= 4 && specLen == rank, 1)) {
        const int64_t outD[4] = {
            static_cast<int64_t>(td->outD0), static_cast<int64_t>(td->outD1),
            static_cast<int64_t>(td->outD2), static_cast<int64_t>(td->outD3)
        };
        const int64_t dyD[4] = {
            static_cast<int64_t>(td->dyD0), static_cast<int64_t>(td->dyD1),
            static_cast<int64_t>(td->dyD2), static_cast<int64_t>(td->dyD3)
        };
        int64_t dyStr[4] = {0, 0, 0, 0};
        int64_t acc = 1;
        for (int32_t d = dyRank - 1; d >= 0; --d) {
            dyStr[d] = acc;
            acc *= dyD[d];
        }
        DimParam raw[4];
        bool ok = true;
        if (__builtin_expect(!hasAnyMask && dyRank == rank, 1)) {
            for (int32_t d = 0; d < rank; ++d) {
                const int64_t b = ReadGmIdx(begin, d, bIs64);
                const int64_t e = ReadGmIdx(end, d, eIs64);
                const int64_t s = ReadGmIdx(strides, d, sIs64);
                raw[d].outDim = outD[d];
                raw[d].dyStride = dyStr[d];
                NormalizeSlice1D(b, e, s, outD[d], raw[d].start, raw[d].step, raw[d].count);
                if (raw[d].count != dyD[d]) ok = false;
            }
        } else {
            // Fast inline begin_mask + end_mask + shrink_axis_mask (all in Cache Line 0 via mMask4!)
            const uint32_t m4   = td->mMask4;
            const int32_t bMask = static_cast<int32_t>(m4 & 0xFFU);
            const int32_t eMask = static_cast<int32_t>((m4 >> 8) & 0xFFU);
            const int32_t sMask = static_cast<int32_t>((m4 >> 16) & 0xFFU);
            int32_t dyIdx = 0;
            for (int32_t d = 0; d < rank; ++d) {
                const int64_t dim = outD[d];
                if (((sMask >> d) & 1) != 0) {
                    int64_t hit = (((bMask >> d) & 1) != 0) ? 0 : ReadGmIdx(begin, d, bIs64);
                    if (hit < 0) hit += dim;
                    if (hit < 0) hit = 0;
                    if (dim > 0 && hit > dim - 1) hit = dim - 1;
                    raw[d] = {dim, hit, 1, (dim > 0) ? 1 : 0, 0};
                    continue;
                }
                const int64_t s = ReadGmIdx(strides, d, sIs64);
                const int64_t b = (((bMask >> d) & 1) != 0) ? ((s > 0) ? 0 : (dim - 1)) : ReadGmIdx(begin, d, bIs64);
                const int64_t e = (((eMask >> d) & 1) != 0) ? ((s > 0) ? dim : (-dim - 1)) : ReadGmIdx(end, d, eIs64);
                raw[d].outDim = dim;
                raw[d].dyStride = (dyIdx < dyRank) ? dyStr[dyIdx] : 0;
                NormalizeSlice1D(b, e, s, dim, raw[d].start, raw[d].step, raw[d].count);
                if (dyIdx >= dyRank || raw[d].count != dyD[dyIdx]) ok = false;
                ++dyIdx;
            }
            if (dyIdx != dyRank) ok = false;
        }
        if (__builtin_expect(ok, 1)) {
            FinalizeAndCollapsePlan(raw, rank, plan);
            return;
        }
    }
    ParsePlanCold(begin, end, strides, td, meta0, plan);
}

// ============================================================================
// Vectorized 1D Gather Index Row Builder (ZERO scalar loop for step=1,-1,2..64,-64..-2!)
//   - Works for BOTH sentByte == 0 (below baseByteOff>=32) AND sentByte > 0 (above maxValid)!
//   - When gIdxUntouched == true: avoids V_S wait completely on step==±1!
// ============================================================================
__aicore__ inline void FillLinearI32Raw(__ubuf__ int32_t* dst, int32_t firstVal, int32_t delta, int32_t count, bool needVS)
{
    if (needVS) {
        set_flag(PIPE_V, PIPE_S, EVENT_ID7);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID7);
    }
    for (int32_t i = 0; i < 8; ++i) {
        dst[i] = firstVal + i * delta;
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID7);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID7);
    for (int32_t st = 8; st < count; st <<= 1) {
        const int32_t vCnt = MinI32(st, count - st);
        VecAddsI32(dst + st, dst, st * delta, vCnt);
        pipe_barrier(PIPE_V);
    }
}

__aicore__ inline __attribute__((noinline)) void Build1DGatherRowVec(
    __ubuf__ uint32_t* gIdx, int64_t outW, int64_t start, int64_t step, int64_t count,
    int64_t dyStride, int32_t eB, uint32_t baseByteOff, uint32_t sentByte,
    bool preZeroed, bool gIdxUntouched, bool keepNegSent = false)
{
    const int32_t outWAl = AlignUpI32(static_cast<int32_t>(outW), 16);
    auto* gI = reinterpret_cast<__ubuf__ int32_t*>(gIdx);
    const int32_t fillSentI = keepNegSent ? (-0x30000000) : static_cast<int32_t>(sentByte);
    const uint32_t fillSentU = static_cast<uint32_t>(fillSentI);

    if (count <= 0) {
        if (!preZeroed) {
            VecDupI32(gI, fillSentI, outWAl);
            pipe_barrier(PIPE_V);
        }
        return;
    }

    const int32_t dyStepB = static_cast<int32_t>(dyStride * eB);
    const int64_t stepAbs = (step > 0) ? step : (-step);

    // Fast Path 1: Contiguous step == 1 or step == -1 with count >= 16 (ZERO V_S stall when untouched!)
    if ((step == 1 || step == -1) && count >= 16) {
        const int64_t lo = (step == 1) ? start : (start - (count - 1));
        const int64_t hi = (step == 1) ? (start + count) : (start + 1);
        const int64_t aLo = AlignUpI64(lo, 8);
        const int64_t aHi = (hi / 8) * 8;
        if (aHi > aLo) {
            const int32_t delta = (step == 1) ? dyStepB : (-dyStepB);
            const int32_t firstVal = static_cast<int32_t>(baseByteOff) +
                                     static_cast<int32_t>(((step == 1) ? (aLo - lo) : (start - aLo)) * dyStepB);
            if (!preZeroed && gIdxUntouched) {
                for (int32_t i = 0; i < 8; ++i) gI[aLo + i] = firstVal + i * delta;
                int64_t preDupEnd = aLo;
                if (aLo > lo) {
                    const int64_t hBlk = aLo - 8;
                    for (int64_t c = hBlk; c < lo; ++c) gIdx[c] = fillSentU;
                    for (int64_t c = lo; c < aLo; ++c) {
                        const int64_t k = (step == 1) ? (c - lo) : (start - c);
                        gIdx[c] = baseByteOff + static_cast<uint32_t>(k * dyStepB);
                    }
                    preDupEnd = hBlk;
                }
                int64_t postDupStart = aHi;
                if (hi > aHi) {
                    for (int64_t c = aHi; c < hi; ++c) {
                        const int64_t k = (step == 1) ? (c - lo) : (start - c);
                        gIdx[c] = baseByteOff + static_cast<uint32_t>(k * dyStepB);
                    }
                    const int64_t tEnd = MinI64(static_cast<int64_t>(outWAl), aHi + 8);
                    for (int64_t c = hi; c < tEnd; ++c) gIdx[c] = fillSentU;
                    postDupStart = tEnd;
                }
                set_flag(PIPE_S, PIPE_V, EVENT_ID7);
                wait_flag(PIPE_S, PIPE_V, EVENT_ID7);
                if (preDupEnd > 0) VecDupI32(gI, fillSentI, static_cast<int32_t>(preDupEnd));
                if (postDupStart < outWAl) {
                    VecDupI32(gI + postDupStart, fillSentI,
                              outWAl - static_cast<int32_t>(postDupStart));
                }
                const int32_t vTotal = static_cast<int32_t>(aHi - aLo);
                for (int32_t st = 8; st < vTotal; st <<= 1) {
                    VecAddsI32(gI + aLo + st, gI + aLo, st * delta, MinI32(st, vTotal - st));
                    pipe_barrier(PIPE_V);
                }
                if (preDupEnd > 0 || postDupStart < outWAl) pipe_barrier(PIPE_V);
                return;
            }
            if (!preZeroed) {
                VecDupI32(gI, fillSentI, outWAl);
                pipe_barrier(PIPE_V);
            }
            set_flag(PIPE_V, PIPE_S, EVENT_ID7);
            wait_flag(PIPE_V, PIPE_S, EVENT_ID7);
            for (int32_t i = 0; i < 8; ++i) gI[aLo + i] = firstVal + i * delta;
            for (int64_t c = lo; c < aLo; ++c) {
                const int64_t k = (step == 1) ? (c - lo) : (start - c);
                gIdx[c] = baseByteOff + static_cast<uint32_t>(k * dyStepB);
            }
            for (int64_t c = aHi; c < hi; ++c) {
                const int64_t k = (step == 1) ? (c - lo) : (start - c);
                gIdx[c] = baseByteOff + static_cast<uint32_t>(k * dyStepB);
            }
            set_flag(PIPE_S, PIPE_V, EVENT_ID7);
            wait_flag(PIPE_S, PIPE_V, EVENT_ID7);
            const int32_t vTotal = static_cast<int32_t>(aHi - aLo);
            for (int32_t st = 8; st < vTotal; st <<= 1) {
                VecAddsI32(gI + aLo + st, gI + aLo, st * delta, MinI32(st, vTotal - st));
                pipe_barrier(PIPE_V);
            }
            return;
        }
    }

    if (!preZeroed) {
        VecDupI32(gI, fillSentI, outWAl);
        pipe_barrier(PIPE_V);
    }

    // Fast Path 2: Vector Periodic Doubling for ANY stepAbs in [2..64] when >= 2 periods fit!
    if (stepAbs >= 2 && stepAbs <= 64 && count >= 16) {
        const int64_t lo = (step > 0) ? start : (start + (count - 1) * step);
        const int64_t hi = (step > 0) ? (start + (count - 1) * step + 1) : (start + 1);
        const int64_t aLo = AlignUpI64(lo, 8);
        const int64_t P = LcmI64(stepAbs, 8);
        const int64_t nFullP = (hi > aLo) ? ((hi - aLo) / P) : 0;
        if (P <= 256 && nFullP >= 2) {
            const int64_t coverEnd = aLo + nFullP * P;
            const int32_t coverLen = static_cast<int32_t>(nFullP * P);
            const int32_t sentWork = (sentByte == 0U || keepNegSent) ? (-0x30000000) : 0x30000000;

            set_flag(PIPE_V, PIPE_S, EVENT_ID7);
            wait_flag(PIPE_V, PIPE_S, EVENT_ID7);
            for (int64_t i = 0; i < P; ++i) gI[aLo + i] = sentWork;

            if (step > 0) {
                for (int64_t k = 0; k < count; ++k) {
                    const int64_t c = start + k * step;
                    if (c >= aLo) break;
                    gIdx[c] = baseByteOff + static_cast<uint32_t>(k * dyStepB);
                }
                int64_t k0 = CeilDivSigned(aLo - start, step);
                if (k0 < 0) k0 = 0;
                for (int64_t k = k0; k < count; ++k) {
                    const int64_t c = start + k * step;
                    if (c >= aLo + P) break;
                    gI[c] = static_cast<int32_t>(baseByteOff) + static_cast<int32_t>(k * dyStepB);
                }
                int64_t kT = CeilDivSigned(coverEnd - start, step);
                if (kT < 0) kT = 0;
                for (int64_t k = kT; k < count; ++k) {
                    const int64_t c = start + k * step;
                    if (c >= hi) break;
                    gIdx[c] = baseByteOff + static_cast<uint32_t>(k * dyStepB);
                }
            } else {
                for (int64_t k = count - 1; k >= 0; --k) {
                    const int64_t c = start + k * step;
                    if (c >= aLo) break;
                    gIdx[c] = baseByteOff + static_cast<uint32_t>(k * dyStepB);
                }
                int64_t kHi0 = FloorDivSigned(start - aLo, stepAbs);
                if (kHi0 >= count) kHi0 = count - 1;
                for (int64_t k = kHi0; k >= 0; --k) {
                    const int64_t c = start + k * step;
                    if (c >= aLo + P) break;
                    if (c >= aLo) gI[c] = static_cast<int32_t>(baseByteOff) + static_cast<int32_t>(k * dyStepB);
                }
                int64_t kHiT = FloorDivSigned(start - coverEnd, stepAbs);
                if (kHiT >= count) kHiT = count - 1;
                for (int64_t k = kHiT; k >= 0; --k) {
                    const int64_t c = start + k * step;
                    if (c >= hi) break;
                    if (c >= coverEnd) gIdx[c] = baseByteOff + static_cast<uint32_t>(k * dyStepB);
                }
            }
            set_flag(PIPE_S, PIPE_V, EVENT_ID7);
            wait_flag(PIPE_S, PIPE_V, EVENT_ID7);

            const int32_t hitsPerP = static_cast<int32_t>(P / stepAbs);
            const int32_t stepDelta = (step > 0) ? (hitsPerP * dyStepB) : (-(hitsPerP * dyStepB));
            for (int32_t st = static_cast<int32_t>(P); st < coverLen; st <<= 1) {
                const int32_t vCnt = MinI32(st, coverLen - st);
                const int32_t mult = st / static_cast<int32_t>(P);
                VecAddsI32(gI + aLo + st, gI + aLo, mult * stepDelta, vCnt);
                pipe_barrier(PIPE_V);
            }
            if (!keepNegSent) {
                if (sentByte == 0U) {
                    VecMaxsI32(gI + aLo, gI + aLo, 0, coverLen);
                } else {
                    VecMinsI32(gI + aLo, gI + aLo, static_cast<int32_t>(sentByte), coverLen);
                }
                pipe_barrier(PIPE_V);
            }
            return;
        }
    }

    // General scalar scatter of ONLY active hits (small count or huge stride!)
    set_flag(PIPE_V, PIPE_S, EVENT_ID7);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID7);
    for (int64_t k = 0; k < count; ++k) {
        const int64_t c = start + k * step;
        if (c >= 0 && c < outW) {
            gIdx[c] = baseByteOff + static_cast<uint32_t>(k * dyStepB);
        }
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID7);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID7);
}

// 8-byte native Gather index builder: writes 2*outW u32 byte offsets (each 8B element = pair [off, off+4])
__aicore__ inline __attribute__((noinline)) void Build1DGatherRow8B(
    __ubuf__ uint32_t* gIdx, int64_t outW, int64_t start, int64_t step, int64_t count,
    int64_t dyStride, uint32_t baseByteOff, uint32_t sentByte, bool preZeroed, bool keepNegSent = false)
{
    const int32_t outW2 = static_cast<int32_t>(outW * 2);
    const int32_t outW2Al = AlignUpI32(outW2, 16);
    auto* gI = reinterpret_cast<__ubuf__ int32_t*>(gIdx);
    const int32_t fillSentI = keepNegSent ? (-0x30000000) : static_cast<int32_t>(sentByte);

    if (!preZeroed) {
        VecDupI32(gI, fillSentI, outW2Al);
        pipe_barrier(PIPE_V);
    }
    if (count <= 0) return;

    const int32_t dyStepB = static_cast<int32_t>(dyStride * 8);
    const int64_t stepAbs = (step > 0) ? step : (-step);

    // Vector periodic doubling at u32 granularity (2 u32s per 8B element!)
    if (stepAbs <= 32 && count >= 8) {
        const int64_t lo = (step > 0) ? start : (start + (count - 1) * step);
        const int64_t hi = (step > 0) ? (start + (count - 1) * step + 1) : (start + 1);
        const int64_t aLo2 = AlignUpI64(lo * 2, 8);
        const int64_t P2 = LcmI64(2 * stepAbs, 8);
        const int64_t nFullP = (hi * 2 > aLo2) ? ((hi * 2 - aLo2) / P2) : 0;
        if (P2 <= 256 && nFullP >= 2) {
            const int64_t coverEnd2 = aLo2 + nFullP * P2;
            const int32_t coverLen2 = static_cast<int32_t>(nFullP * P2);
            const int32_t sentWork = (sentByte == 0U || keepNegSent) ? (-0x30000000) : 0x30000000;

            set_flag(PIPE_V, PIPE_S, EVENT_ID7);
            wait_flag(PIPE_V, PIPE_S, EVENT_ID7);
            for (int64_t i = 0; i < P2; ++i) gI[aLo2 + i] = sentWork;

            const int64_t aLoE = aLo2 >> 1;
            const int64_t pEndE = (aLo2 + P2) >> 1;
            const int64_t covEndE = coverEnd2 >> 1;
            if (step > 0) {
                for (int64_t k = 0; k < count; ++k) {
                    const int64_t c = start + k * step;
                    if (c >= aLoE) break;
                    const uint32_t off = baseByteOff + static_cast<uint32_t>(k * dyStepB);
                    gIdx[2 * c] = off;
                    gIdx[2 * c + 1] = off + 4U;
                }
                int64_t k0 = CeilDivSigned(aLoE - start, step);
                if (k0 < 0) k0 = 0;
                for (int64_t k = k0; k < count; ++k) {
                    const int64_t c = start + k * step;
                    if (c >= pEndE) break;
                    const int32_t off = static_cast<int32_t>(baseByteOff) + static_cast<int32_t>(k * dyStepB);
                    gI[2 * c] = off;
                    gI[2 * c + 1] = off + 4;
                }
                int64_t kT = CeilDivSigned(covEndE - start, step);
                if (kT < 0) kT = 0;
                for (int64_t k = kT; k < count; ++k) {
                    const int64_t c = start + k * step;
                    if (c >= hi) break;
                    const uint32_t off = baseByteOff + static_cast<uint32_t>(k * dyStepB);
                    gIdx[2 * c] = off;
                    gIdx[2 * c + 1] = off + 4U;
                }
            } else {
                for (int64_t k = count - 1; k >= 0; --k) {
                    const int64_t c = start + k * step;
                    if (c >= aLoE) break;
                    const uint32_t off = baseByteOff + static_cast<uint32_t>(k * dyStepB);
                    gIdx[2 * c] = off;
                    gIdx[2 * c + 1] = off + 4U;
                }
                int64_t kHi0 = FloorDivSigned(start - aLoE, stepAbs);
                if (kHi0 >= count) kHi0 = count - 1;
                for (int64_t k = kHi0; k >= 0; --k) {
                    const int64_t c = start + k * step;
                    if (c >= pEndE) break;
                    if (c >= aLoE) {
                        const int32_t off = static_cast<int32_t>(baseByteOff) + static_cast<int32_t>(k * dyStepB);
                        gI[2 * c] = off;
                        gI[2 * c + 1] = off + 4;
                    }
                }
                int64_t kHiT = FloorDivSigned(start - covEndE, stepAbs);
                if (kHiT >= count) kHiT = count - 1;
                for (int64_t k = kHiT; k >= 0; --k) {
                    const int64_t c = start + k * step;
                    if (c >= hi) break;
                    if (c >= covEndE) {
                        const uint32_t off = baseByteOff + static_cast<uint32_t>(k * dyStepB);
                        gIdx[2 * c] = off;
                        gIdx[2 * c + 1] = off + 4U;
                    }
                }
            }
            set_flag(PIPE_S, PIPE_V, EVENT_ID7);
            wait_flag(PIPE_S, PIPE_V, EVENT_ID7);

            const int32_t hitsPerP = static_cast<int32_t>(P2 / (2 * stepAbs));
            const int32_t stepDelta = (step > 0) ? (hitsPerP * dyStepB) : (-(hitsPerP * dyStepB));
            for (int32_t st = static_cast<int32_t>(P2); st < coverLen2; st <<= 1) {
                const int32_t vCnt = MinI32(st, coverLen2 - st);
                const int32_t mult = st / static_cast<int32_t>(P2);
                VecAddsI32(gI + aLo2 + st, gI + aLo2, mult * stepDelta, vCnt);
                pipe_barrier(PIPE_V);
            }
            if (!keepNegSent) {
                if (sentByte == 0U) {
                    VecMaxsI32(gI + aLo2, gI + aLo2, 0, coverLen2);
                } else {
                    VecMinsI32(gI + aLo2, gI + aLo2, static_cast<int32_t>(sentByte), coverLen2);
                }
                pipe_barrier(PIPE_V);
            }
            return;
        }
    }

    set_flag(PIPE_V, PIPE_S, EVENT_ID7);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID7);
    for (int64_t k = 0; k < count; ++k) {
        const int64_t c = start + k * step;
        if (c >= 0 && c < outW) {
            const uint32_t off = baseByteOff + static_cast<uint32_t>(k * dyStepB);
            gIdx[2 * c] = off;
            gIdx[2 * c + 1] = off + 4U;
        }
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID7);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID7);
}

// ============================================================================
// Common Burst Zero-Fill & Double-Buffered Copy Primitives
// ============================================================================
__aicore__ inline void PartitionRange32B(
    int64_t totalBytes, int64_t blockIdx, int64_t blockNum, int64_t& bStart, int64_t& bEnd)
{
    const int64_t totalBlks = CeilDivI64(totalBytes, 32);
    const int64_t per = totalBlks / blockNum;
    const int64_t rem = totalBlks % blockNum;
    const int64_t sBlk = blockIdx * per + MinI64(blockIdx, rem);
    const int64_t cnt = per + (blockIdx < rem ? 1 : 0);
    bStart = sBlk * 32;
    bEnd = MinI64(totalBytes, (sBlk + cnt) * 32);
}

__aicore__ inline void BlastZeroBytesRaw(
    __gm__ uint8_t* yGm, __ubuf__ uint8_t* zeroUb, int64_t byteOff, int64_t nBytes, int64_t zCap)
{
    int64_t done = 0;
    while (done < nBytes) {
        const int64_t cur = MinI64(nBytes - done, zCap);
        RawStore1D(yGm + byteOff + done, zeroUb, static_cast<uint32_t>(cur));
        done += cur;
    }
}

__aicore__ inline void CopyBytesDoubleBufRaw(
    __gm__ uint8_t* yGm, __gm__ uint8_t* dyGm,
    __ubuf__ uint8_t* buf0, __ubuf__ uint8_t* buf1,
    int64_t dstOff, int64_t srcOff, int64_t nBytes, int64_t chunkCap)
{
    if (nBytes <= 0) return;
    if (nBytes <= chunkCap) {
        RawLoad1D(buf0, dyGm + srcOff, static_cast<uint32_t>(nBytes));
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        RawStore1D(yGm + dstOff, buf0, static_cast<uint32_t>(nBytes));
        return;
    }

    // Zero-stack unrolled 2-phase ping-pong (compile-time EVENT_ID0..3, ZERO GM stack arrays!)
    RawLoad1D(buf0, dyGm + srcOff, static_cast<uint32_t>(chunkCap));
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    bool act1 = false;
    int64_t done = 0;
    while (true) {
        const int64_t cur0 = MinI64(nBytes - done, chunkCap);
        const int64_t next1 = done + cur0;
        if (next1 < nBytes) {
            const int64_t cur1 = MinI64(nBytes - next1, chunkCap);
            if (act1) wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID3);
            RawLoad1D(buf1, dyGm + srcOff + next1, static_cast<uint32_t>(cur1));
            set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
        }
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        RawStore1D(yGm + dstOff + done, buf0, static_cast<uint32_t>(cur0));
        if (next1 >= nBytes) {
            if (act1) wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID3);
            break;
        }
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);
        done = next1;

        const int64_t cur1 = MinI64(nBytes - done, chunkCap);
        const int64_t next0 = done + cur1;
        if (next0 < nBytes) {
            const int64_t cur0n = MinI64(nBytes - next0, chunkCap);
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);
            RawLoad1D(buf0, dyGm + srcOff + next0, static_cast<uint32_t>(cur0n));
            set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        }
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
        RawStore1D(yGm + dstOff + done, buf1, static_cast<uint32_t>(cur1));
        if (next0 >= nBytes) {
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);
            break;
        }
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID3);
        act1 = true;
        done = next0;
    }
}

// ============================================================================
// TEMPLATE 0: ULTRA-SLIM EMPTY / ALL-ZERO FILL (~1 KB .text, ZERO index read!)
// ============================================================================
__aicore__ inline void RunEmptyZero(GM_ADDR y, GM_ADDR tiling)
{
    auto const* td = reinterpret_cast<__gm__ const StridedSliceGradTilingData*>(tiling);
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(const_cast<__gm__ StridedSliceGradTilingData*>(td)), 0);

    const uint32_t meta0 = td->meta0;
    const int32_t eShift = static_cast<int32_t>((meta0 >> 15) & 0x3U);
    const int64_t blockDim = static_cast<int64_t>((meta0 >> 21) & 0x3FU);
    const int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
    if (blockIdx >= blockDim) return;

    int64_t totalNum = static_cast<int64_t>(td->totalNum32);
    if (totalNum == 0) {
        dc_preload(reinterpret_cast<__gm__ uint64_t*>(const_cast<__gm__ StridedSliceGradTilingData*>(td)), 96);
        totalNum = td->totalNum64;
    }
    if (totalNum <= 0) return;

    const int64_t totalBytes = totalNum << eShift;
    int64_t bStart = 0, bEnd = 0;
    PartitionRange32B(totalBytes, blockIdx, blockDim, bStart, bEnd);
    if (bStart >= bEnd) return;

    auto* zeroUb = reinterpret_cast<__ubuf__ uint8_t*>(get_imm(0));
    constexpr int64_t ZCAP = 65536;
    const int64_t fillB = MinI64(bEnd - bStart, ZCAP);
    VecDupZeroBytes(zeroUb, static_cast<uint32_t>(fillB));
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    BlastZeroBytesRaw(reinterpret_cast<__gm__ uint8_t*>(y), zeroUb, bStart, bEnd - bStart, ZCAP);
}

// ============================================================================
// Unified Packed Bottom-Up ND log2-Doubling Gather Engine (<= 16 KiB, ALL 1B/2B/4B/8B!)
//   - Innermost-first arrays: idx 0 = pW (innermost), idx 1 = pR, ..., idx cr-1 = outermost!
//   - Universal lcm(superW, 8) packed doubling: ZERO padding, ZERO CompactPaddedRows, ZERO scalar odometer cliff!
//   - Immediately fires dy MTE2 load overlapped with gIdx construction!
// ============================================================================
// Cold helper 1 for MicroGatherEngine: tiny-active scatter in UB (dyTotal <= 6)
__aicore__ inline __attribute__((noinline, cold)) void MicroGatherTinyScatter(
    __gm__ uint8_t* dyGm, __gm__ uint8_t* yGm, __ubuf__ uint8_t* ub,
    const int32_t* inOut, const int32_t* inStart, const int32_t* inStep,
    const int32_t* inCnt, const int32_t* inDyStr,
    int32_t cr, int32_t eB, uint32_t totalBytes, uint32_t dyBytes)
{
    RawLoad1D(ub, dyGm, dyBytes);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
    auto* outUb = ub + 16704U;
    VecDupZeroBytes(outUb, totalBytes);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);

    int32_t outStr[MAX_DIM], kIdx[MAX_DIM], stepY[MAX_DIM];
    outStr[0] = 1;
    for (int32_t d = 1; d < cr; ++d) outStr[d] = outStr[d - 1] * inOut[d - 1];
    int32_t totalAct = 1, curY = 0;
    for (int32_t d = 0; d < cr; ++d) {
        kIdx[d] = 0;
        stepY[d] = inStep[d] * outStr[d];
        curY += inStart[d] * outStr[d];
        totalAct *= inCnt[d];
    }
    int32_t curDy = 0;
    for (int32_t a = 0; a < totalAct; ++a) {
        if (eB == 1)      outUb[curY] = ub[curDy];
        else if (eB == 2) reinterpret_cast<__ubuf__ uint16_t*>(outUb)[curY] = reinterpret_cast<__ubuf__ uint16_t*>(ub)[curDy];
        else if (eB == 4) reinterpret_cast<__ubuf__ uint32_t*>(outUb)[curY] = reinterpret_cast<__ubuf__ uint32_t*>(ub)[curDy];
        else              reinterpret_cast<__ubuf__ uint64_t*>(outUb)[curY] = reinterpret_cast<__ubuf__ uint64_t*>(ub)[curDy];
        for (int32_t d = 0; d < cr; ++d) {
            if (++kIdx[d] < inCnt[d]) {
                curY  += stepY[d];
                curDy += inDyStr[d];
                break;
            }
            curY  -= (inCnt[d] - 1) * stepY[d];
            curDy -= (inCnt[d] - 1) * inDyStr[d];
            kIdx[d] = 0;
        }
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    RawStore1D(yGm, outUb, totalBytes);
}

// Cold helper 2 for MicroGatherEngine: unaligned-curLen ((curLen & 7) != 0) lcm(superW, 8) doubling!
__aicore__ inline __attribute__((noinline, cold)) void MicroGatherUnalignedDim(
    __ubuf__ int32_t* curBuf, __ubuf__ int32_t* nxtBuf, __ubuf__ uint8_t* ub,
    const int32_t* loOut, int32_t d, int32_t cr,
    int32_t curLen, int32_t nextLen, int32_t dOut, int32_t dCnt, int32_t spAbs,
    int32_t superW, int32_t baseOff, int32_t dyOff0, int32_t stepDyB,
    int32_t& rampOff, int32_t& rampLenAl)
{
    constexpr int32_t sentWork = -0x30000000;
    const int32_t g         = static_cast<int32_t>(GcdI64(superW, 8));
    const int32_t grp       = 8 / g;
    const int32_t P         = grp * superW;
    const int32_t wStart    = AlignUpI32(baseOff, 8);
    const int32_t lastValid = baseOff + (dCnt - 1) * superW + curLen;
    const int32_t rSeedEnd  = MinI32(dCnt, (wStart + P - baseOff + superW - 1) / superW);

    if (!(spAbs == 1 && dCnt == dOut)) {
        VecDupI32(nxtBuf, sentWork, AlignUpI32(nextLen, 16));
        pipe_barrier(PIPE_V);
    }
    if (curLen <= 16 || curLen > 8192) {
        set_flag(PIPE_V, PIPE_S, EVENT_ID7);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID7);
        for (int32_t r = 0; r < rSeedEnd; ++r) {
            const int32_t dstBase = baseOff + r * superW;
            const int32_t addB    = dyOff0 + r * stepDyB;
            for (int32_t j = 0; j < curLen; ++j) {
                nxtBuf[dstBase + j] = curBuf[j] + addB;
            }
        }
        set_flag(PIPE_S, PIPE_V, EVENT_ID7);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID7);
    } else {
        auto* rampI = reinterpret_cast<__ubuf__ int32_t*>(ub + 16768U);
        if (rampLenAl == 0) {
            int32_t maxRampLen = curLen;
            int32_t simLen = nextLen;
            for (int32_t dd = d + 1; dd < cr; ++dd) {
                if (loOut[dd] > 1 && (simLen & 7) != 0 && simLen > 16 && simLen <= 8192 && simLen > maxRampLen) {
                    maxRampLen = simLen;
                }
                simLen *= loOut[dd];
            }
            rampLenAl = AlignUpI32(maxRampLen, 8);
            for (int32_t i = 0; i < 8; ++i) rampI[i] = i << 2;
            set_flag(PIPE_S, PIPE_V, EVENT_ID7);
            wait_flag(PIPE_S, PIPE_V, EVENT_ID7);
            for (int32_t st = 8; st < rampLenAl; st <<= 1) {
                VecAddsI32(rampI + st, rampI, st << 2, MinI32(st, rampLenAl - st));
                pipe_barrier(PIPE_V);
            }
            rampOff = 0;
        }
        bool anyMis = false;
        for (int32_t r = 0; r < rSeedEnd; ++r) {
            const int32_t dstBase = baseOff + r * superW;
            const int32_t addB    = dyOff0 + r * stepDyB;
            const int32_t rem     = dstBase & 7;
            if (rem == 0) {
                VecAddsI32(nxtBuf + dstBase, curBuf, addB, curLen);
                pipe_barrier(PIPE_V);
            } else {
                anyMis = true;
                const int32_t head   = 8 - rem;
                const int32_t aDst   = dstBase + head;
                const int32_t remLen = curLen - head;
                if ((head << 2) != rampOff) {
                    VecAddsI32(rampI, rampI, (head << 2) - rampOff, rampLenAl);
                    pipe_barrier(PIPE_V);
                    rampOff = head << 2;
                }
                VecGatherB32(reinterpret_cast<__ubuf__ uint32_t*>(nxtBuf + aDst),
                             reinterpret_cast<__ubuf__ uint32_t*>(curBuf),
                             reinterpret_cast<__ubuf__ uint32_t*>(rampI), remLen);
                pipe_barrier(PIPE_V);
                if (addB != 0) {
                    VecAddsI32(nxtBuf + aDst, nxtBuf + aDst, addB, remLen);
                    pipe_barrier(PIPE_V);
                }
            }
        }
        if (anyMis) {
            set_flag(PIPE_V, PIPE_S, EVENT_ID7);
            wait_flag(PIPE_V, PIPE_S, EVENT_ID7);
            for (int32_t r = 0; r < rSeedEnd; ++r) {
                const int32_t dstBase = baseOff + r * superW;
                const int32_t rem     = dstBase & 7;
                if (rem != 0) {
                    const int32_t head = 8 - rem;
                    const int32_t addB = dyOff0 + r * stepDyB;
                    for (int32_t j = 0; j < head; ++j) {
                        nxtBuf[dstBase + j] = curBuf[j] + addB;
                    }
                }
            }
            set_flag(PIPE_S, PIPE_V, EVENT_ID7);
            wait_flag(PIPE_S, PIPE_V, EVENT_ID7);
        }
    }

    if (wStart + P < lastValid) {
        const int32_t coverLen = lastValid - wStart;
        const int32_t pDyDelta = grp * stepDyB;
        for (int32_t st = P; st < coverLen; st <<= 1) {
            const int32_t vCnt = MinI32(st, coverLen - st);
            const int32_t mult = st / P;
            VecAddsI32(nxtBuf + wStart + st, nxtBuf + wStart, mult * pDyDelta, vCnt);
            pipe_barrier(PIPE_V);
        }
    }
}

__aicore__ inline __attribute__((noinline)) void MicroGatherEngine(
    __gm__ uint8_t* dyGm, __gm__ uint8_t* yGm, __ubuf__ uint8_t* ub,
    const int32_t* inOut, const int32_t* inStart, const int32_t* inStep,
    const int32_t* inCnt, const int32_t* inDyStr,
    int32_t cr, int32_t eB, int32_t totalNum, int32_t dyTotal)
{
    const uint32_t totalBytes = static_cast<uint32_t>(totalNum * eB);
    const uint32_t dyBytes    = static_cast<uint32_t>(dyTotal * eB);

    // Fast tiny-active scatter in UB (dyTotal <= 6: cold helper keeps hot MicroGatherEngine lean!)
    if (__builtin_expect(dyTotal <= 6, 0)) {
        MicroGatherTinyScatter(dyGm, yGm, ub, inOut, inStart, inStep, inCnt, inDyStr, cr, eB, totalBytes, dyBytes);
        return;
    }

    // Immediately fire dy MTE2 load overlapped with gIdx construction!
    const uint32_t dyLoadOff = (eB == 1) ? 0U : 32U;
    RawLoad1D(ub + dyLoadOff, dyGm, dyBytes);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    // Local mutable dims (for optional 8B -> 4B fold)
    int32_t loOut[MAX_DIM], loStart[MAX_DIM], loStep[MAX_DIM], loCnt[MAX_DIM], loDyStr[MAX_DIM];
    for (int32_t d = 0; d < cr; ++d) {
        loOut[d]   = inOut[d];
        loStart[d] = inStart[d];
        loStep[d]  = inStep[d];
        loCnt[d]   = inCnt[d];
        loDyStr[d] = inDyStr[d];
    }
    if (eB == 8 && loStep[0] == 1 && (loCnt[0] == 1 || loDyStr[0] == 1)) {
        loOut[0] *= 2;
        loStart[0] *= 2;
        loCnt[0] *= 2;
        loDyStr[0] = 1;
        for (int32_t d = 1; d < cr; ++d) loDyStr[d] *= 2;
        totalNum *= 2;
        dyTotal *= 2;
        eB = 4;
    }

    const bool is1B     = (eB == 1);
    const bool is8BPair = (eB == 8);
    const int32_t gEB     = is1B ? 2 : (is8BPair ? 4 : eB);
    const int32_t dyUnitB = is1B ? 2 : eB;

    // Disjoint UB layout (178.1 KiB <= 192 KiB, supports FULL 16 KiB packed for ALL 1B/2B/4B/8B!)
    auto* dyRaw = ub;                                              // [0 .. 16704)
    auto* dyF16 = reinterpret_cast<__ubuf__ half*>(ub + 16704U);   // [16704 .. 50112) (also outUb for 2B/4B/8B!)
    auto* outUb = ub + 16704U;
    auto* bufA  = reinterpret_cast<__ubuf__ int32_t*>(ub + 50112U);  // [50112 .. 116224) (64 KiB + pad)
    auto* bufB  = reinterpret_cast<__ubuf__ int32_t*>(ub + 116224U); // [116224 .. 182336) (64 KiB + pad)

    // Zero 32B sentinel at byte 0 of gather source buffer!
    VecDupI32(reinterpret_cast<__ubuf__ int32_t*>(is1B ? reinterpret_cast<__ubuf__ uint8_t*>(dyF16) : dyRaw), 0, 8);

    const int32_t outW   = loOut[0];
    const int32_t outWU  = is8BPair ? (outW * 2) : outW;
    const int32_t totalU = is8BPair ? (totalNum * 2) : totalNum;

    auto* curBuf = bufA;
    auto* nxtBuf = bufB;

    if (cr == 1) {
        if (is8BPair) {
            Build1DGatherRow8B(reinterpret_cast<__ubuf__ uint32_t*>(curBuf), outW,
                               loStart[0], loStep[0], loCnt[0], loDyStr[0], 32U, 0U, false, false);
        } else {
            Build1DGatherRowVec(reinterpret_cast<__ubuf__ uint32_t*>(curBuf), outW,
                                loStart[0], loStep[0], loCnt[0], loDyStr[0], gEB, 32U, 0U, false, true, false);
        }
    } else {
        constexpr int32_t sentWork = -0x30000000;
        const int32_t dyStep0 = loDyStr[0] * dyUnitB;
        int32_t curLen = outWU;

        if (outWU <= 32) {
            for (int32_t i = 0; i < outWU; ++i) curBuf[i] = sentWork;
            for (int32_t k = 0; k < loCnt[0]; ++k) {
                const int32_t c = loStart[0] + k * loStep[0];
                const int32_t off = 32 + k * dyStep0;
                if (is8BPair) {
                    curBuf[2 * c]     = off;
                    curBuf[2 * c + 1] = off + 4;
                } else {
                    curBuf[c] = off;
                }
            }
            set_flag(PIPE_S, PIPE_V, EVENT_ID7);
            wait_flag(PIPE_S, PIPE_V, EVENT_ID7);
        } else if (is8BPair) {
            VecDupI32(curBuf, sentWork, AlignUpI32(outWU, 16));
            pipe_barrier(PIPE_V);
            Build1DGatherRow8B(reinterpret_cast<__ubuf__ uint32_t*>(curBuf), outW,
                               loStart[0], loStep[0], loCnt[0], loDyStr[0], 32U, 0U, true, true);
        } else {
            Build1DGatherRowVec(reinterpret_cast<__ubuf__ uint32_t*>(curBuf), outWU,
                                loStart[0], loStep[0], loCnt[0], loDyStr[0], gEB, 32U, 0U, false, true, true);
        }

        int32_t rampOff = 0;
        int32_t rampLenAl = 0;

        // Universal Packed Bottom-Up ND log2-Doubling for outer dims [1 .. cr-1]!
        //   - Aligned (curLen & 7) == 0: pure 32B-aligned VecAddsI32 doubling (hot inline!).
        //   - Unaligned (curLen & 7) != 0: cold noinline helper keeps hot L1I ~4 KB slimmer!
        for (int32_t d = 1; d < cr; ++d) {
            const int32_t dOut = loOut[d];
            if (dOut == 1) continue;
            const int32_t dSt  = loStart[d];
            const int32_t dSp  = loStep[d];
            const int32_t dCnt = loCnt[d];
            const int32_t dDyB = loDyStr[d] * dyUnitB;

            const int32_t nextLen  = dOut * curLen;
            const int32_t spAbs    = (dSp > 0) ? dSp : (-dSp);
            const int32_t superW   = spAbs * curLen;
            const int32_t actStart = (dSp > 0) ? dSt : (dSt + (dCnt - 1) * dSp);
            const int32_t baseOff  = actStart * curLen;
            const int32_t dyOff0   = (dSp > 0) ? 0 : ((dCnt - 1) * dDyB);
            const int32_t stepDyB  = (dSp > 0) ? dDyB : (-dDyB);

            if (__builtin_expect((curLen & 7) == 0, 1)) {
                if (dSp == 1 && dSt == 0 && dCnt == dOut) {
                    for (int32_t st = 1; st < dOut; st <<= 1) {
                        VecAddsI32(curBuf + st * curLen, curBuf, st * dDyB, MinI32(st, dOut - st) * curLen);
                        pipe_barrier(PIPE_V);
                    }
                    curLen = nextLen;
                    continue;
                }
                if (!(spAbs == 1 && dCnt == dOut)) {
                    VecDupI32(nxtBuf, sentWork, AlignUpI32(nextLen, 16));
                    pipe_barrier(PIPE_V);
                }
                VecAddsI32(nxtBuf + baseOff, curBuf, dyOff0, curLen);
                pipe_barrier(PIPE_V);
                for (int32_t st = 1; st < dCnt; st <<= 1) {
                    const int32_t rem  = dCnt - st;
                    const int32_t cnt  = MinI32(st, rem);
                    const int32_t vCnt = (cnt == rem) ? ((cnt - 1) * superW + curLen) : (cnt * superW);
                    VecAddsI32(nxtBuf + baseOff + st * superW, nxtBuf + baseOff, st * stepDyB, vCnt);
                    pipe_barrier(PIPE_V);
                }
            } else {
                MicroGatherUnalignedDim(curBuf, nxtBuf, ub, loOut, d, cr,
                                        curLen, nextLen, dOut, dCnt, spAbs, superW, baseOff,
                                        dyOff0, stepDyB, rampOff, rampLenAl);
            }
            auto* tmp = curBuf; curBuf = nxtBuf; nxtBuf = tmp;
            curLen = nextLen;
        }
        VecMaxsI32(curBuf, curBuf, 0, AlignUpI32(curLen, 16));
        pipe_barrier(PIPE_V);
    }

    auto* gIdxU = reinterpret_cast<__ubuf__ uint32_t*>(curBuf);
    auto* scratchUb = reinterpret_cast<__ubuf__ uint8_t*>(nxtBuf);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    pipe_barrier(PIPE_V);

    if (is1B) {
        VecU8ToF16(dyF16 + 16, dyRaw, dyTotal);
        pipe_barrier(PIPE_V);
        VecGatherB16(reinterpret_cast<__ubuf__ uint16_t*>(scratchUb),
                     reinterpret_cast<__ubuf__ uint16_t*>(dyF16), gIdxU, totalNum);
        pipe_barrier(PIPE_V);
        VecF16ToU8(dyRaw, reinterpret_cast<__ubuf__ half*>(scratchUb), totalNum);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        RawStore1D(yGm, dyRaw, totalBytes);
        return;
    }

    VecGatherByWidth(outUb, dyRaw, gIdxU, gEB, totalU);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    RawStore1D(yGm, outUb, totalBytes);
}

// ============================================================================
// Shared Contiguous Micro Execution Tail (for RunMicroCold & RunMicroFast fallback)
// ============================================================================
__aicore__ inline __attribute__((noinline)) void RunMicroFromSlicePlan(
    __gm__ uint8_t* dyGm, __gm__ uint8_t* yGm, __ubuf__ uint8_t* ub,
    const SlicePlan& plan, int32_t eShift, uint32_t totalBytes, bool outUbZeroPending)
{
    auto* outUb = ub;
    auto* dyUb  = ub + 16704U;

    if (plan.isEmpty) {
        if (outUbZeroPending) wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        else VecDupZeroBytes(outUb, totalBytes);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        RawStore1D(yGm, outUb, totalBytes);
        return;
    }
    if (plan.isIdentity) {
        if (outUbZeroPending) wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        RawLoad1D(dyUb, dyGm, totalBytes);
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
        RawStore1D(yGm, dyUb, totalBytes);
        return;
    }

    const int32_t C = plan.cRank;
    const DimParam& pW = plan.d[C - 1];

    // 1D contiguous -> Direct-to-UB mov_pad + 1 MTE3
    if (C == 1 && pW.step == 1 && (pW.count == 1 || pW.dyStride == 1)) {
        const uint32_t startB = static_cast<uint32_t>(pW.start << eShift);
        const uint32_t countB = static_cast<uint32_t>(pW.count << eShift);
        const uint32_t alStartB = startB & ~31U;
        const uint8_t leftPad  = static_cast<uint8_t>(startB - alStartB);
        const uint32_t spanEndB = AlignUpU32(static_cast<uint32_t>(leftPad) + countB, 32U);
        const uint8_t rightPad = static_cast<uint8_t>(spanEndB - (static_cast<uint32_t>(leftPad) + countB));
        if (!outUbZeroPending) {
            VecDupZeroBytes(outUb, totalBytes);
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        }
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        set_mov_pad_val(static_cast<uint64_t>(0));
        copy_gm_to_ubuf_align_b8(outUb + alStartB, dyGm, 0, 1U, countB, leftPad, rightPad, 0U, 0U);
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
        RawStore1D(yGm, outUb, totalBytes);
        return;
    }

    // 2D/ND contiguous -> Direct-to-UB mov_pad (strictly burst-capped!) or guarded 2D-DMA (<= 72 rows!)
    if (C >= 2 && pW.step == 1 && plan.d[C - 2].step >= 1 && CheckDyContiguous(plan, 0)) {
        const DimParam& pR = plan.d[C - 2];
        const int32_t outB   = static_cast<int32_t>(pW.outDim << eShift);
        const int32_t startB = static_cast<int32_t>(pW.start  << eShift);
        const int32_t countB = static_cast<int32_t>(pW.count  << eShift);
        const int32_t nRows  = static_cast<int32_t>(pR.count);
        int32_t nPlanes = 1;
        for (int32_t d = 0; d < C - 2; ++d) nPlanes *= static_cast<int32_t>(plan.d[d].count);
        const int32_t totActRows = nPlanes * nRows;

        if ((outB & 31) == 0 &&
            ((nPlanes == 1 && (nRows <= 16 || (countB >= 64 && nRows <= 64))) ||
             (nPlanes <= 4 && totActRows <= 16 && countB >= 32))) {
            const int32_t alStartB = startB & ~31;
            const uint8_t leftPad  = static_cast<uint8_t>(startB - alStartB);
            const int32_t spanEndB = AlignUpI32(static_cast<int32_t>(leftPad) + countB, 32);
            const uint8_t rightPad = static_cast<uint8_t>(spanEndB - (static_cast<int32_t>(leftPad) + countB));
            const int32_t ubGapBlks = (static_cast<int32_t>(pR.step) * outB - spanEndB) >> 5;
            if (ubGapBlks >= 0 && ubGapBlks <= 65535) {
                if (!outUbZeroPending) {
                    VecDupZeroBytes(outUb, totalBytes);
                    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
                }
                wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
                set_mov_pad_val(static_cast<uint64_t>(0));
                if (C == 2) {
                    copy_gm_to_ubuf_align_b8(
                        outUb + static_cast<int32_t>(pR.start) * outB + alStartB, dyGm, 0,
                        static_cast<uint16_t>(nRows), static_cast<uint32_t>(countB),
                        leftPad, rightPad, 0U, static_cast<uint16_t>(ubGapBlks));
                } else {
                    const int32_t outerN = C - 2;
                    int32_t outPlStr[MAX_DIM], kIdx[MAX_DIM], stepB[MAX_DIM];
                    outPlStr[outerN - 1] = static_cast<int32_t>(pR.outDim) * outB;
                    for (int32_t d = outerN - 2; d >= 0; --d) {
                        outPlStr[d] = outPlStr[d + 1] * static_cast<int32_t>(plan.d[d + 1].outDim);
                    }
                    int32_t curUbOff = static_cast<int32_t>(pR.start) * outB + alStartB;
                    for (int32_t d = 0; d < outerN; ++d) {
                        kIdx[d] = 0;
                        stepB[d] = static_cast<int32_t>(plan.d[d].step) * outPlStr[d];
                        curUbOff += static_cast<int32_t>(plan.d[d].start) * outPlStr[d];
                    }
                    const int32_t planeDyB = nRows * countB;
                    for (int32_t p = 0; p < nPlanes; ++p) {
                        copy_gm_to_ubuf_align_b8(
                            outUb + curUbOff, dyGm + p * planeDyB, 0,
                            static_cast<uint16_t>(nRows), static_cast<uint32_t>(countB),
                            leftPad, rightPad, 0U, static_cast<uint16_t>(ubGapBlks));
                        for (int32_t d = outerN - 1; d >= 0; --d) {
                            if (++kIdx[d] < plan.d[d].count) {
                                curUbOff += stepB[d];
                                break;
                            }
                            curUbOff -= static_cast<int32_t>(plan.d[d].count - 1) * stepB[d];
                            kIdx[d] = 0;
                        }
                    }
                }
                set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
                wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
                RawStore1D(yGm, outUb, totalBytes);
                return;
            }
        }
        // GUARDED 2B: Fast 2D-DMA for totActRows <= 72 && nPlanes <= 32 (beats cold Gather on X10/MC_5d/MC_ellip/MC_newaxis!)
        const int32_t dstGap = static_cast<int32_t>(pR.step) * outB - countB;
        const int32_t rowUbB = AlignUpI32(countB, 32);
        if (dstGap >= 0 && nPlanes <= 32 && totActRows <= 72 && totActRows * rowUbB <= 131072) {
            if (!outUbZeroPending) {
                VecDupZeroBytes(outUb, totalBytes);
                set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
            }
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
            copy_gm_to_ubuf_align_b8(
                dyUb, dyGm, 0, static_cast<uint16_t>(totActRows), static_cast<uint32_t>(countB), 0, 0, 0, 0);
            set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
            RawStore1D(yGm, outUb, totalBytes);
            pipe_barrier(PIPE_MTE3);
            wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
            const int32_t dstOff = static_cast<int32_t>(pR.start) * outB + startB;
            if (C == 2) {
                copy_ubuf_to_gm_align_b8(
                    yGm + dstOff, dyUb, 0,
                    static_cast<uint16_t>(nRows), static_cast<uint32_t>(countB),
                    0, 0, 0, static_cast<uint32_t>(dstGap));
            } else {
                const int32_t outerN = C - 2;
                int32_t outPlStr[MAX_DIM], kIdx[MAX_DIM], stepB[MAX_DIM];
                outPlStr[outerN - 1] = static_cast<int32_t>(pR.outDim) * outB;
                for (int32_t d = outerN - 2; d >= 0; --d) {
                    outPlStr[d] = outPlStr[d + 1] * static_cast<int32_t>(plan.d[d + 1].outDim);
                }
                int32_t curYOff = dstOff;
                for (int32_t d = 0; d < outerN; ++d) {
                    kIdx[d] = 0;
                    stepB[d] = static_cast<int32_t>(plan.d[d].step) * outPlStr[d];
                    curYOff += static_cast<int32_t>(plan.d[d].start) * outPlStr[d];
                }
                const int32_t planeUbB = nRows * rowUbB;
                for (int32_t p = 0; p < nPlanes; ++p) {
                    copy_ubuf_to_gm_align_b8(
                        yGm + curYOff, dyUb + p * planeUbB, 0,
                        static_cast<uint16_t>(nRows), static_cast<uint32_t>(countB),
                        0, 0, 0, static_cast<uint32_t>(dstGap));
                    for (int32_t d = outerN - 1; d >= 0; --d) {
                        if (++kIdx[d] < plan.d[d].count) {
                            curYOff += stepB[d];
                            break;
                        }
                        curYOff -= static_cast<int32_t>(plan.d[d].count - 1) * stepB[d];
                        kIdx[d] = 0;
                    }
                }
            }
            return;
        }
    }

    if (outUbZeroPending) wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);

    // Reverse SlicePlan into innermost-first int32 arrays for unified MicroGatherEngine!
    int32_t cOut[MAX_DIM], cStart[MAX_DIM], cStep[MAX_DIM], cCnt[MAX_DIM], cDyStr[MAX_DIM];
    for (int32_t d = 0; d < C; ++d) {
        const DimParam& pd = plan.d[C - 1 - d];
        cOut[d]   = static_cast<int32_t>(pd.outDim);
        cStart[d] = static_cast<int32_t>(pd.start);
        cStep[d]  = static_cast<int32_t>(pd.step);
        cCnt[d]   = static_cast<int32_t>(pd.count);
        cDyStr[d] = static_cast<int32_t>(pd.dyStride);
    }
    MicroGatherEngine(dyGm, yGm, ub, cOut, cStart, cStep, cCnt, cDyStr,
                      C, plan.elemBytes, static_cast<int32_t>(plan.totalNum), static_cast<int32_t>(plan.dyTotal));
}

// ============================================================================
// Dual Zero-Spill Pure-Leaf Micro Fast Helpers (<= 16 KiB, ZERO non-leaf spills!)
// ============================================================================
// Ultra-lean MICRO-only 1D DMA helpers (1 <= bytes <= 16384, UB pointer guaranteed 32B-aligned!)
__aicore__ inline void MicroLoad1D(__ubuf__ uint8_t* dst, __gm__ uint8_t* src, uint32_t bytes)
{
    if (((reinterpret_cast<uint64_t>(src) | bytes) & 31ULL) == 0ULL) {
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(dst), reinterpret_cast<__gm__ void*>(src),
                        0, 1, static_cast<uint16_t>(bytes >> 5), 0, 0);
    } else {
        copy_gm_to_ubuf_align_b8(dst, src, 0, 1, bytes, 0, 0, 0, 0);
    }
}

__aicore__ inline void MicroStore1D(__gm__ uint8_t* dst, __ubuf__ uint8_t* src, uint32_t bytes)
{
    if (((reinterpret_cast<uint64_t>(dst) | bytes) & 31ULL) == 0ULL) {
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(dst), reinterpret_cast<__ubuf__ void*>(src),
                        0, 1, static_cast<uint16_t>(bytes >> 5), 0, 0);
    } else {
        copy_ubuf_to_gm_align_b8(dst, src, 0, 1, bytes, 0, 0, 0, 0);
    }
}

// Single-instruction micro tail zeroing for bytes [2048 .. AlignUp(totalBytes, 256)) (<= 16384 <= 16704 UB slack!)
__aicore__ inline void MicroZeroTailAfter2K(__ubuf__ int32_t* outI32, uint32_t totalBytes)
{
    if (__builtin_expect(totalBytes > 2048U, 0)) {
        vector_dup(outI32 + 512, 0, static_cast<uint8_t>((totalBytes - 1793U) >> 8), 1, 1, 8, 8);
    }
}

// Cycle-1 speculative Dual-DMA: overlaps BOTH dyUb MTE2 AND yGm zero-fill MTE3 with L1I misses & for(d) loop!
__aicore__ inline __attribute__((always_inline)) void MicroBeginDualDma(
    __ubuf__ uint8_t* dyUb, __ubuf__ uint8_t* outUb,
    __gm__ uint8_t* dyGm, __gm__ uint8_t* yGm,
    __gm__ const StridedSliceGradTilingData* td, uint32_t meta0)
{
    const uint32_t plPack = td->preLoadPack;
    if (__builtin_expect(plPack != 0U, 1)) {
        const uint32_t preCntB  = plPack & 0xFFFFU;
        const uint32_t preNRows = plPack >> 16;
        copy_gm_to_ubuf_align_b8(dyUb, dyGm, 0, static_cast<uint16_t>(preNRows), preCntB, 0, 0, 0, 0);
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
        const uint32_t eShift     = (meta0 >> 15) & 0x3U;
        const uint32_t totalBytes = td->totalNum32 << eShift;
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        if (__builtin_expect(totalBytes > 2048U, 0)) {
            vector_dup(reinterpret_cast<__ubuf__ int32_t*>(outUb) + 512, 0,
                       static_cast<uint8_t>((totalBytes - 1793U) >> 8), 1, 1, 8, 8);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        }
        MicroStore1D(yGm, outUb, totalBytes);
    }
}

__aicore__ inline __attribute__((noinline, cold)) void RunMicroCold(
    GM_ADDR begin, GM_ADDR end, GM_ADDR strides, GM_ADDR dy, GM_ADDR y, GM_ADDR tiling);

// 512B-aligned 6-arg Micro Cold Trampoline (called ONLY after speculative DMA drain — zero pending flags!)
__aicore__ inline __attribute__((noinline, cold, aligned(512))) void RunMicroCold6(
    GM_ADDR begin, GM_ADDR end, GM_ADDR strides, GM_ADDR dy, GM_ADDR y, GM_ADDR tiling)
{
    auto const* td = reinterpret_cast<__gm__ const StridedSliceGradTilingData*>(tiling);
    const uint32_t meta0      = td->meta0;
    const int32_t rank        = static_cast<int32_t>(meta0 & 0x1FU);
    const int32_t dyRank      = static_cast<int32_t>((meta0 >> 5) & 0x1FU);
    const int32_t specLen     = static_cast<int32_t>((meta0 >> 10) & 0x1FU);
    const int32_t eShift      = static_cast<int32_t>((meta0 >> 15) & 0x3U);
    const bool bIs64          = ((meta0 >> 17) & 1U) != 0U;
    const bool eIs64          = ((meta0 >> 18) & 1U) != 0U;
    const bool sIs64          = ((meta0 >> 19) & 1U) != 0U;
    const bool hasAnyMask     = ((meta0 >> 20) & 1U) != 0U;
    const bool hasElNew       = ((meta0 >> 27) & 1U) != 0U;
    const bool allIdx32       = ((meta0 >> 29) & 1U) != 0U;
    const int32_t totalNum    = static_cast<int32_t>(td->totalNum32);
    const int32_t dyTotal     = static_cast<int32_t>(td->dyTotal32);
    const uint32_t totalBytes = static_cast<uint32_t>(totalNum << eShift);

    auto* ub   = reinterpret_cast<__ubuf__ uint8_t*>(get_imm(0));
    auto* dyGm = reinterpret_cast<__gm__ uint8_t*>(dy);
    auto* yGm  = reinterpret_cast<__gm__ uint8_t*>(y);

    if (__builtin_expect(!hasElNew && rank <= 4 && dyRank <= 4 && specLen <= rank, 1)) {
        const uint64_t outPack = *reinterpret_cast<__gm__ const uint64_t*>(td->mOutD);
        const uint64_t dyPack  = *reinterpret_cast<__gm__ const uint64_t*>(td->mDyD);
        const uint32_t mMask4  = hasAnyMask ? td->mMask4 : 0U;
        const uint32_t bMask   = mMask4 & 0xFFU;
        const uint32_t eMask   = (mMask4 >> 8) & 0xFFU;
        const uint32_t sMask   = (mMask4 >> 16) & 0xFFU;
        auto const* bPtr32 = reinterpret_cast<__gm__ const int32_t*>(begin);
        auto const* ePtr32 = reinterpret_cast<__gm__ const int32_t*>(end);
        auto const* sPtr32 = reinterpret_cast<__gm__ const int32_t*>(strides);

        int32_t cOut[4] = {1, 1, 1, 1};
        int32_t cSt[4]  = {0, 0, 0, 0};
        int32_t cSp[4]  = {1, 1, 1, 1};
        int32_t cCn[4]  = {1, 1, 1, 1};
        int32_t cDs[4]  = {1, 1, 1, 1};
        int32_t cr = 0;
        int32_t dyIdx = dyRank - 1;
        int32_t dyAcc = 1;
        bool ok = true;
        bool isEmpty = false;

        for (int32_t d = rank - 1; d >= 0; --d) {
            const int32_t dim = static_cast<int32_t>((outPack >> (d * 16)) & 0xFFFFULL);
            int32_t st = 0, sp = 1, cnt = dim, ds = 0;
            if (d >= specLen) {
                const int32_t expDy = (dyIdx >= 0) ? static_cast<int32_t>((dyPack >> (dyIdx * 16)) & 0xFFFFULL) : -1;
                if (cnt != expDy) { ok = false; break; }
                ds = dyAcc; dyAcc *= cnt; --dyIdx;
            } else if (hasAnyMask && ((sMask >> d) & 1U) != 0U) {
                const int64_t hit64 = (((bMask >> d) & 1U) != 0U)
                    ? 0LL
                    : (allIdx32 ? static_cast<int64_t>(bPtr32[d]) : ReadGmIdx(begin, d, bIs64));
                int32_t hit = (hit64 < -dim) ? 0 : ((hit64 > dim - 1) ? (dim - 1) : static_cast<int32_t>(hit64));
                if (hit < 0) hit += dim;
                if (hit < 0) hit = 0;
                if (dim > 0 && hit > dim - 1) hit = dim - 1;
                st = hit; sp = 1; cnt = (dim > 0) ? 1 : 0; ds = 0;
            } else {
                if (__builtin_expect(allIdx32, 1)) {
                    const int32_t sp32 = sPtr32[d];
                    int32_t b32 = (hasAnyMask && ((bMask >> d) & 1U)) ? ((sp32 > 0) ? 0 : (dim - 1)) : bPtr32[d];
                    int32_t e32 = (hasAnyMask && ((eMask >> d) & 1U)) ? ((sp32 > 0) ? dim : (-dim - 1)) : ePtr32[d];
                    if (sp32 == 1) {
                        if (b32 < 0) b32 += dim;
                        if (b32 < 0) b32 = 0; else if (b32 > dim) b32 = dim;
                        if (e32 < 0) e32 += dim;
                        if (e32 < 0) e32 = 0; else if (e32 > dim) e32 = dim;
                        st = b32; sp = 1; cnt = (e32 > b32) ? (e32 - b32) : 0;
                    } else if (sp32 == 2) {
                        if (b32 < 0) b32 += dim;
                        if (b32 < 0) b32 = 0; else if (b32 > dim) b32 = dim;
                        if (e32 < 0) e32 += dim;
                        if (e32 < 0) e32 = 0; else if (e32 > dim) e32 = dim;
                        st = b32; sp = 2; cnt = (e32 > b32) ? ((e32 - b32 + 1) >> 1) : 0;
                    } else if (sp32 == -1) {
                        if (b32 < 0) b32 += dim;
                        if (b32 < -1) b32 = -1; else if (b32 >= dim) b32 = dim - 1;
                        if (e32 < 0) e32 += dim;
                        if (e32 < -1) e32 = -1; else if (e32 >= dim) e32 = dim - 1;
                        st = b32; sp = -1; cnt = (b32 > e32) ? (b32 - e32) : 0;
                    } else {
                        NormalizeSliceNonUnit_I32(static_cast<int64_t>(b32), static_cast<int64_t>(e32),
                                                  static_cast<int64_t>(sp32), dim, st, sp, cnt);
                    }
                } else {
                    const int64_t sp64 = ReadGmIdx(strides, d, sIs64);
                    const int64_t b64  = (hasAnyMask && ((bMask >> d) & 1U)) ? ((sp64 > 0) ? 0LL : static_cast<int64_t>(dim - 1)) : ReadGmIdx(begin, d, bIs64);
                    const int64_t e64  = (hasAnyMask && ((eMask >> d) & 1U)) ? ((sp64 > 0) ? static_cast<int64_t>(dim) : static_cast<int64_t>(-dim - 1)) : ReadGmIdx(end, d, eIs64);
                    NormalizeSlice1D_I32(b64, e64, sp64, dim, st, sp, cnt);
                }
                const int32_t expDy = (dyIdx >= 0) ? static_cast<int32_t>((dyPack >> (dyIdx * 16)) & 0xFFFFULL) : -1;
                if (cnt != expDy) { ok = false; break; }
                ds = dyAcc; dyAcc *= cnt; --dyIdx;
            }
            if (dim <= 0 || cnt <= 0) { isEmpty = true; break; }
            if (dim == 1) continue;
            if (cnt == 1) sp = 1;
            if (cr == 0) {
                cOut[0] = dim; cSt[0] = st; cSp[0] = sp; cCn[0] = cnt; cDs[0] = ds; cr = 1;
            } else {
                const int32_t p = cr - 1;
                if (cSt[p] == 0 && cSp[p] == 1 && cCn[p] == cOut[p] && sp == 1 && (cnt == 1 || ds == cDs[p] * cCn[p])) {
                    cSt[p] = st * cOut[p]; cOut[p] = dim * cOut[p]; cCn[p] = cnt * cCn[p];
                } else if (cnt == 1 && cCn[p] == 1) {
                    cSt[p] = st * cOut[p] + cSt[p]; cOut[p] = dim * cOut[p]; cSp[p] = 1; cCn[p] = 1; cDs[p] = 0;
                } else {
                    cOut[cr] = dim; cSt[cr] = st; cSp[cr] = sp; cCn[cr] = cnt; cDs[cr] = ds; ++cr;
                }
            }
        }
        if (ok && !isEmpty && dyIdx != -1) ok = false;
        if (ok) {
            if (isEmpty) {
                if (totalBytes > 0U) {
                    VecDupZeroBytes(ub, totalBytes);
                    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
                    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
                    RawStore1D(yGm, ub, totalBytes);
                }
                return;
            }
            if (cr == 0) cr = 1;
            if (cCn[0] == 1) cDs[0] = 1;
            MicroGatherEngine(dyGm, yGm, ub, cOut, cSt, cSp, cCn, cDs, cr, 1 << eShift, totalNum, dyTotal);
            return;
        }
    }
    RunMicroCold(begin, end, strides, dy, y, tiling);
}

// Ultra-lean ~80B cold trampoline shared by ALL 8 hot leaves (_0.._7): saves -64B per leaf (-512B total) with pure 6-arg tail-call!
__aicore__ inline __attribute__((noinline, cold)) void RunMicroDrainAndCold6(
    GM_ADDR begin, GM_ADDR end, GM_ADDR strides, GM_ADDR dy, GM_ADDR y, GM_ADDR tiling)
{
    auto const* td = reinterpret_cast<__gm__ const StridedSliceGradTilingData*>(tiling);
    if (td->preLoadPack != 0U) {
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
        pipe_barrier(PIPE_MTE3);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
    } else {
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
    }
    RunMicroCold6(begin, end, strides, dy, y, tiling);
}

// Shared ultra-slim 1D/2D execution tail for _0.._3 (dyUb MTE2 & yGm zero MTE3 ALREADY finished in Cycle 1!)
//   Identity handled by dedicated <1KB RunMicroId -> ZERO dead Identity branch in _0.._3!
__aicore__ inline __attribute__((always_inline)) bool ExecMicro2DLeaf(
    __gm__ uint8_t* yGm, __ubuf__ uint8_t* dyUb,
    __gm__ const StridedSliceGradTilingData* td,
    int32_t cr, int32_t o0, int32_t st0, int32_t cn0,
    int32_t st1, int32_t sp1, int32_t cn1)
{
    const uint32_t plPack = td->preLoadPack;
    if (__builtin_expect(plPack == 0U, 0)) return false;
    const int32_t eShift = static_cast<int32_t>((td->meta0 >> 15) & 0x3U);
    const int32_t countB = cn0 << eShift;
    const int32_t nRows  = (cr == 2) ? cn1 : 1;
    const int32_t outB   = o0 << eShift;
    const int32_t dstGap = (cr == 2 && cn1 > 1) ? (sp1 * outB - countB) : 0;
    if (__builtin_expect(static_cast<uint32_t>(countB) == (plPack & 0xFFFFU) &&
                         static_cast<uint32_t>(nRows) == (plPack >> 16) &&
                         dstGap >= 0, 1)) {
        const int32_t mpRowBaseB = (cr == 2) ? (st1 * outB + (st0 << eShift)) : (st0 << eShift);
        pipe_barrier(PIPE_MTE3);
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
        copy_ubuf_to_gm_align_b8(
            yGm + mpRowBaseB, dyUb, 0,
            static_cast<uint16_t>(nRows), static_cast<uint32_t>(countB),
            0, 0, 0, static_cast<uint32_t>(dstGap));
        return true;
    }
    return false;
}

// ============================================================================
// TEMPLATES 0 & 1: SUB-1.3KB CYCLE-1 DUAL-DMA PURE MICRO LEAVES (cr<=2, i32/i64, <= 16 KiB!)
// ============================================================================
template <bool IDX64>
__aicore__ inline void RunMicroPure(
    GM_ADDR begin, GM_ADDR end, GM_ADDR strides, GM_ADDR dy, GM_ADDR y, GM_ADDR tiling)
{
    if (GetBlockIdx() != 0) return;

    auto const* td = reinterpret_cast<__gm__ const StridedSliceGradTilingData*>(tiling);
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(const_cast<__gm__ StridedSliceGradTilingData*>(td)), 0);
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(begin), 0);
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(end), 0);
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(strides), 0);

    auto* outUb = reinterpret_cast<__ubuf__ uint8_t*>(get_imm(0));
    auto* dyUb  = outUb + 16704U;
    auto* dyGm  = reinterpret_cast<__gm__ uint8_t*>(dy);
    auto* yGm   = reinterpret_cast<__gm__ uint8_t*>(y);

    set_mask_norm();
    set_vector_mask(0, ~uint64_t(0));
    vector_dup(reinterpret_cast<__ubuf__ int32_t*>(outUb), 0, 8, 1, 1, 8, 8);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);

    const uint32_t meta0 = td->meta0;
    MicroBeginDualDma(dyUb, outUb, dyGm, yGm, td, meta0);

    const int32_t rank = static_cast<int32_t>(meta0 & 0x1FU);
    if (rank < 1 || rank > 4) __builtin_unreachable();
    const uint64_t outPack = *reinterpret_cast<__gm__ const uint64_t*>(td->mOutD);
    const uint64_t dyPack  = *reinterpret_cast<__gm__ const uint64_t*>(td->mDyD);

    int32_t o0 = 1, st0 = 0, cn0 = 1;
    int32_t o1 = 1, st1 = 0, sp1 = 1, cn1 = 1;
    int32_t cr = 0;

    #pragma clang loop unroll(disable)
    for (int32_t d = rank - 1; d >= 0; --d) {
        const int32_t dim = static_cast<int32_t>((outPack >> (d * 16)) & 0xFFFFULL);
        int32_t st, en, sp = 1, cnt;
        if constexpr (IDX64) {
            const int64_t sp64 = reinterpret_cast<__gm__ const int64_t*>(strides)[d];
            const int64_t b64  = reinterpret_cast<__gm__ const int64_t*>(begin)[d];
            const int64_t e64  = reinterpret_cast<__gm__ const int64_t*>(end)[d];
            st = (b64 < -dim) ? 0 : ((b64 > dim) ? dim : static_cast<int32_t>(b64));
            if (st < 0) st += dim;
            en = (e64 < -dim) ? 0 : ((e64 > dim) ? dim : static_cast<int32_t>(e64));
            if (en < 0) en += dim;
            cnt = en - st;
            if (__builtin_expect(cnt <= 0, 0)) goto cold_fallback;
            if (__builtin_expect(sp64 != 1, 0)) {
                if (sp64 == 2) {
                    sp = 2;
                    cnt = (cnt + 1) >> 1;
                } else if (sp64 > 2 && sp64 >= static_cast<int64_t>(cnt)) {
                    cnt = 1;
                } else {
                    goto cold_fallback;
                }
            }
        } else {
            sp = reinterpret_cast<__gm__ const int32_t*>(strides)[d];
            st = reinterpret_cast<__gm__ const int32_t*>(begin)[d];
            if (st < 0) st += dim;
            if (st < 0) st = 0; else if (st > dim) st = dim;
            en = reinterpret_cast<__gm__ const int32_t*>(end)[d];
            if (en < 0) en += dim;
            if (en < 0) en = 0; else if (en > dim) en = dim;
            cnt = en - st;
            if (__builtin_expect(cnt <= 0, 0)) goto cold_fallback;
            if (__builtin_expect(sp != 1, 0)) {
                if (sp == 2) {
                    cnt = (cnt + 1) >> 1;
                } else if (sp > 2 && sp >= cnt) {
                    cnt = 1;
                    sp = 1;
                } else {
                    goto cold_fallback;
                }
            }
        }
        const int32_t expDy = static_cast<int32_t>((dyPack >> (d * 16)) & 0xFFFFULL);
        if (__builtin_expect(cnt != expDy, 0)) goto cold_fallback;
        if (__builtin_expect(dim == 1, 0)) continue;

        if (cr == 0) {
            if (__builtin_expect(sp != 1, 0)) goto cold_fallback;
            o0 = dim; st0 = st; cn0 = cnt; cr = 1;
        } else if (cr == 1) {
            if (sp == 1 && st0 == 0 && cn0 == o0) {
                st0 = st * o0; o0 = dim * o0; cn0 = cnt * cn0;
            } else if (__builtin_expect(cnt == 1 && cn0 == 1, 0)) {
                st0 = st * o0 + st0; o0 = dim * o0;
            } else {
                o1 = dim; st1 = st; sp1 = sp; cn1 = cnt; cr = 2;
            }
        } else {
            if (sp == 1 && st1 == 0 && sp1 == 1 && cn1 == o1) {
                st1 = st * o1; o1 = dim * o1; cn1 = cnt * cn1;
            } else if (__builtin_expect(cnt == 1 && cn1 == 1, 0)) {
                st1 = st * o1 + st1; o1 = dim * o1; sp1 = 1;
            } else {
                goto cold_fallback;
            }
        }
    }

    if (__builtin_expect(cr == 0, 0)) cr = 1;
    if (__builtin_expect(ExecMicro2DLeaf(yGm, dyUb, td, cr, o0, st0, cn0, st1, sp1, cn1), 1)) {
        return;
    }

cold_fallback:
    RunMicroDrainAndCold6(begin, end, strides, dy, y, tiling);
}

// ============================================================================
// TEMPLATES 2 & 3: SUB-1.6KB CYCLE-1 DUAL-DMA MASKED / INT64 MICRO LEAVES (cr<=2, <= 16 KiB!)
// ============================================================================
template <bool ALL64>
__aicore__ inline void RunMicroMask(
    GM_ADDR begin, GM_ADDR end, GM_ADDR strides, GM_ADDR dy, GM_ADDR y, GM_ADDR tiling)
{
    if (GetBlockIdx() != 0) return;

    auto const* td = reinterpret_cast<__gm__ const StridedSliceGradTilingData*>(tiling);
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(const_cast<__gm__ StridedSliceGradTilingData*>(td)), 0);
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(begin), 0);
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(end), 0);
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(strides), 0);

    auto* outUb = reinterpret_cast<__ubuf__ uint8_t*>(get_imm(0));
    auto* dyUb  = outUb + 16704U;
    auto* dyGm  = reinterpret_cast<__gm__ uint8_t*>(dy);
    auto* yGm   = reinterpret_cast<__gm__ uint8_t*>(y);

    set_mask_norm();
    set_vector_mask(0, ~uint64_t(0));
    vector_dup(reinterpret_cast<__ubuf__ int32_t*>(outUb), 0, 8, 1, 1, 8, 8);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);

    const uint32_t meta0 = td->meta0;
    MicroBeginDualDma(dyUb, outUb, dyGm, yGm, td, meta0);

    const int32_t rank     = static_cast<int32_t>(meta0 & 0x1FU);
    if (rank < 1 || rank > 4) __builtin_unreachable();
    int32_t dyIdx          = static_cast<int32_t>((meta0 >> 5) & 0x1FU) - 1;
    const int32_t specLen  = static_cast<int32_t>((meta0 >> 10) & 0x1FU);
    const uint64_t outPack = *reinterpret_cast<__gm__ const uint64_t*>(td->mOutD);
    const uint64_t dyPack  = *reinterpret_cast<__gm__ const uint64_t*>(td->mDyD);
    const uint32_t mMask4  = td->mMask4;

    int32_t o0 = 1, st0 = 0, cn0 = 1;
    int32_t o1 = 1, st1 = 0, sp1 = 1, cn1 = 1;
    int32_t cr = 0;

    #pragma clang loop unroll(disable)
    for (int32_t d = rank - 1; d >= 0; --d) {
        const int32_t dim = static_cast<int32_t>((outPack >> (d * 16)) & 0xFFFFULL);
        int32_t st = 0, sp = 1, cnt = dim;

        if (__builtin_expect(d >= specLen, 0)) {
            const int32_t expDy = (dyIdx >= 0) ? static_cast<int32_t>((dyPack >> (dyIdx * 16)) & 0xFFFFULL) : -1;
            if (__builtin_expect(cnt != expDy, 0)) goto cold_fallback;
            --dyIdx;
        } else {
            const uint32_t dm = mMask4 >> d;
            if (__builtin_expect((dm & 0x10000U) != 0U, 0)) {
                const int64_t hit64 = ((dm & 1U) != 0U)
                    ? 0LL
                    : (ALL64 ? reinterpret_cast<__gm__ const int64_t*>(begin)[d]
                             : ReadGmIdx(begin, d, ((meta0 >> 17) & 1U) != 0U));
                int32_t hit = (hit64 < -dim) ? 0 : ((hit64 > dim - 1) ? (dim - 1) : static_cast<int32_t>(hit64));
                if (hit < 0) hit += dim;
                st = hit;
                cnt = (dim > 0) ? 1 : 0;
            } else {
                const int64_t sp64 = ALL64
                    ? reinterpret_cast<__gm__ const int64_t*>(strides)[d]
                    : ReadGmIdx(strides, d, ((meta0 >> 19) & 1U) != 0U);
                const int64_t b64 = ((dm & 1U) != 0U)
                    ? 0LL
                    : (ALL64 ? reinterpret_cast<__gm__ const int64_t*>(begin)[d]
                             : ReadGmIdx(begin, d, ((meta0 >> 17) & 1U) != 0U));
                const int64_t e64 = ((dm & 0x100U) != 0U)
                    ? static_cast<int64_t>(dim)
                    : (ALL64 ? reinterpret_cast<__gm__ const int64_t*>(end)[d]
                             : ReadGmIdx(end, d, ((meta0 >> 18) & 1U) != 0U));
                st = (b64 < -dim) ? 0 : ((b64 > dim) ? dim : static_cast<int32_t>(b64));
                if (st < 0) st += dim;
                int32_t en = (e64 < -dim) ? 0 : ((e64 > dim) ? dim : static_cast<int32_t>(e64));
                if (en < 0) en += dim;
                cnt = en - st;
                if (__builtin_expect(cnt <= 0, 0)) goto cold_fallback;
                if (__builtin_expect(sp64 != 1, 0)) {
                    if (sp64 == 2) {
                        sp = 2;
                        cnt = (cnt + 1) >> 1;
                    } else if (sp64 > 2 && sp64 >= static_cast<int64_t>(cnt)) {
                        cnt = 1;
                    } else {
                        goto cold_fallback;
                    }
                }
                const int32_t expDy = (dyIdx >= 0) ? static_cast<int32_t>((dyPack >> (dyIdx * 16)) & 0xFFFFULL) : -1;
                if (__builtin_expect(cnt != expDy, 0)) goto cold_fallback;
                --dyIdx;
            }
        }

        if (__builtin_expect(dim <= 0 || cnt <= 0, 0)) goto cold_fallback;
        if (__builtin_expect(dim == 1, 0)) continue;
        if (cnt == 1) sp = 1;

        if (cr == 0) {
            if (__builtin_expect(sp != 1, 0)) goto cold_fallback;
            o0 = dim; st0 = st; cn0 = cnt; cr = 1;
        } else if (cr == 1) {
            if (sp == 1 && st0 == 0 && cn0 == o0) {
                st0 = st * o0; o0 = dim * o0; cn0 = cnt * cn0;
            } else if (__builtin_expect(cnt == 1 && cn0 == 1, 0)) {
                st0 = st * o0 + st0; o0 = dim * o0;
            } else {
                o1 = dim; st1 = st; sp1 = sp; cn1 = cnt; cr = 2;
            }
        } else {
            if (sp == 1 && st1 == 0 && sp1 == 1 && cn1 == o1) {
                st1 = st * o1; o1 = dim * o1; cn1 = cnt * cn1;
            } else if (__builtin_expect(cnt == 1 && cn1 == 1, 0)) {
                st1 = st * o1 + st1; o1 = dim * o1; sp1 = 1;
            } else {
                goto cold_fallback;
            }
        }
    }

    if (__builtin_expect(dyIdx != -1, 0)) goto cold_fallback;
    if (__builtin_expect(cr == 0, 0)) cr = 1;
    if (__builtin_expect(ExecMicro2DLeaf(yGm, dyUb, td, cr, o0, st0, cn0, st1, sp1, cn1), 1)) {
        return;
    }

cold_fallback:
    RunMicroDrainAndCold6(begin, end, strides, dy, y, tiling);
}

// Shared unified 3D/4D FP2B execution tail for _4.._7 (single MTE3 site, unpacked fast path!)
__aicore__ inline __attribute__((always_inline)) bool ExecMicroNDLeaf(
    __gm__ uint8_t* yGm, __ubuf__ uint8_t* dyUb,
    __gm__ const StridedSliceGradTilingData* td,
    int32_t cr, int32_t o0, int32_t st0, int32_t cn0,
    int32_t o1, int32_t st1, int32_t sp1, int32_t cn1,
    int32_t o2, int32_t st2, int32_t sp2, int32_t cn2,
    int32_t st3, int32_t sp3, int32_t cn3)
{
    const uint32_t plPack = td->preLoadPack;
    if (__builtin_expect(plPack == 0U, 0)) return false;
    const int32_t eShift     = static_cast<int32_t>((td->meta0 >> 15) & 0x3U);
    const int32_t outB       = o0  << eShift;
    const int32_t countB     = cn0 << eShift;
    const int32_t rowStrideB = sp1 * outB;
    const int32_t n3         = (cr == 3) ? 1 : cn3;
    const int32_t nPlanes    = n3 * cn2;
    const int32_t totActRows = nPlanes * cn1;
    const int32_t dstGap     = rowStrideB - countB;
    if (__builtin_expect(static_cast<uint32_t>(countB) == (plPack & 0xFFFFU) &&
                         static_cast<uint32_t>(totActRows) == (plPack >> 16) &&
                         dstGap >= 0 && nPlanes <= 32, 1)) {
        pipe_barrier(PIPE_MTE3);
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
        const int32_t rowUbB     = (countB + 31) & ~31;
        const int32_t baseRowOff = st1 * outB + (st0 << eShift);
        const int32_t planeUbB   = cn1 * rowUbB;
        const int32_t plStr2     = o1 * outB;
        const int32_t st2B       = sp2 * plStr2;
        const int32_t plStr3     = o2 * plStr2;
        const int32_t st3B       = sp3 * plStr3;
        int32_t pIdx  = 0;
        int32_t base3 = ((cr == 3) ? 0 : (st3 * plStr3)) + baseRowOff;
        #pragma clang loop unroll(disable)
        for (int32_t k3 = 0; k3 < n3; ++k3) {
            int32_t curYOff = base3 + st2 * plStr2;
            #pragma clang loop unroll(disable)
            for (int32_t k2 = 0; k2 < cn2; ++k2) {
                copy_ubuf_to_gm_align_b8(
                    yGm + curYOff, dyUb + pIdx * planeUbB, 0,
                    static_cast<uint16_t>(cn1), static_cast<uint32_t>(countB),
                    0, 0, 0, static_cast<uint32_t>(dstGap));
                curYOff += st2B;
                ++pIdx;
            }
            base3 += st3B;
        }
        return true;
    }
    return false;
}

// ============================================================================
// TEMPLATES 4 & 5: ULTRA-LEAN 3D/4D PURE MICRO LEAVES (i32 / i64)
// ============================================================================
template <bool IDX64>
__aicore__ inline void RunMicroNDPure(
    GM_ADDR begin, GM_ADDR end, GM_ADDR strides, GM_ADDR dy, GM_ADDR y, GM_ADDR tiling)
{
    if (GetBlockIdx() != 0) return;

    auto const* td = reinterpret_cast<__gm__ const StridedSliceGradTilingData*>(tiling);
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(const_cast<__gm__ StridedSliceGradTilingData*>(td)), 0);
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(begin), 0);
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(end), 0);
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(strides), 0);

    auto* outUb = reinterpret_cast<__ubuf__ uint8_t*>(get_imm(0));
    auto* dyUb  = outUb + 16704U;
    auto* dyGm  = reinterpret_cast<__gm__ uint8_t*>(dy);
    auto* yGm   = reinterpret_cast<__gm__ uint8_t*>(y);

    set_mask_norm();
    set_vector_mask(0, ~uint64_t(0));
    vector_dup(reinterpret_cast<__ubuf__ int32_t*>(outUb), 0, 8, 1, 1, 8, 8);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);

    const uint32_t meta0 = td->meta0;
    MicroBeginDualDma(dyUb, outUb, dyGm, yGm, td, meta0);

    const int32_t rank     = static_cast<int32_t>(meta0 & 0x1FU);
    if (rank < 3 || rank > 4) __builtin_unreachable();
    const uint64_t outPack = *reinterpret_cast<__gm__ const uint64_t*>(td->mOutD);
    const uint64_t dyPack  = *reinterpret_cast<__gm__ const uint64_t*>(td->mDyD);

    int32_t o0 = 1, st0 = 0, cn0 = 1;
    int32_t o1 = 1, st1 = 0, sp1 = 1, cn1 = 1;
    int32_t o2 = 1, st2 = 0, sp2 = 1, cn2 = 1;
    int32_t st3 = 0, sp3 = 1, cn3 = 1;
    int32_t cr = 0;

    #pragma clang loop unroll(disable)
    for (int32_t d = rank - 1; d >= 0; --d) {
        const int32_t dim = static_cast<int32_t>((outPack >> (d * 16)) & 0xFFFFULL);
        int32_t st, en, sp = 1, cnt;
        if constexpr (!IDX64) {
            sp = reinterpret_cast<__gm__ const int32_t*>(strides)[d];
            st = reinterpret_cast<__gm__ const int32_t*>(begin)[d];
            if (st < 0) st += dim;
            if (st < 0) st = 0; else if (st > dim) st = dim;
            en = reinterpret_cast<__gm__ const int32_t*>(end)[d];
            if (en < 0) en += dim;
            if (en < 0) en = 0; else if (en > dim) en = dim;
            cnt = en - st;
            if (__builtin_expect(cnt <= 0, 0)) goto cold_fallback;
            if (__builtin_expect(sp != 1, 0)) {
                if (sp == 2) { cnt = (cnt + 1) >> 1; }
                else if (sp > 2 && sp >= cnt) { cnt = 1; sp = 1; }
                else goto cold_fallback;
            }
        } else {
            const int64_t sp64 = reinterpret_cast<__gm__ const int64_t*>(strides)[d];
            const int64_t b64  = reinterpret_cast<__gm__ const int64_t*>(begin)[d];
            const int64_t e64  = reinterpret_cast<__gm__ const int64_t*>(end)[d];
            st = (b64 < -dim) ? 0 : ((b64 > dim) ? dim : static_cast<int32_t>(b64));
            if (st < 0) st += dim;
            en = (e64 < -dim) ? 0 : ((e64 > dim) ? dim : static_cast<int32_t>(e64));
            if (en < 0) en += dim;
            cnt = en - st;
            if (__builtin_expect(cnt <= 0, 0)) goto cold_fallback;
            if (__builtin_expect(sp64 != 1, 0)) {
                if (sp64 == 2) { sp = 2; cnt = (cnt + 1) >> 1; }
                else if (sp64 > 2 && sp64 >= static_cast<int64_t>(cnt)) { cnt = 1; }
                else goto cold_fallback;
            }
        }
        const int32_t expDy = static_cast<int32_t>((dyPack >> (d * 16)) & 0xFFFFULL);
        if (__builtin_expect(cnt != expDy, 0)) goto cold_fallback;
        if (__builtin_expect(dim == 1, 0)) continue;

        if (cr == 0) {
            if (__builtin_expect(sp != 1, 0)) goto cold_fallback;
            o0 = dim; st0 = st; cn0 = cnt; cr = 1;
        } else if (cr == 1) {
            if (sp == 1 && st0 == 0 && cn0 == o0) {
                st0 = st * o0; o0 = dim * o0; cn0 = cnt * cn0;
            } else if (__builtin_expect(cnt == 1 && cn0 == 1, 0)) {
                st0 = st * o0 + st0; o0 = dim * o0;
            } else {
                o1 = dim; st1 = st; sp1 = sp; cn1 = cnt; cr = 2;
            }
        } else if (cr == 2) {
            if (sp == 1 && st1 == 0 && sp1 == 1 && cn1 == o1) {
                st1 = st * o1; o1 = dim * o1; cn1 = cnt * cn1;
            } else if (__builtin_expect(cnt == 1 && cn1 == 1, 0)) {
                st1 = st * o1 + st1; o1 = dim * o1; sp1 = 1;
            } else {
                o2 = dim; st2 = st; sp2 = sp; cn2 = cnt; cr = 3;
            }
        } else {
            if (sp == 1 && st2 == 0 && sp2 == 1 && cn2 == o2) {
                st2 = st * o2; o2 = dim * o2; cn2 = cnt * cn2;
            } else if (__builtin_expect(cnt == 1 && cn2 == 1, 0)) {
                st2 = st * o2 + st2; o2 = dim * o2; sp2 = 1;
            } else {
                st3 = st; sp3 = sp; cn3 = cnt; cr = 4;
            }
            break;
        }
    }

    if (__builtin_expect(cr >= 3 && ExecMicroNDLeaf(yGm, dyUb, td, cr,
            o0, st0, cn0, o1, st1, sp1, cn1, o2, st2, sp2, cn2, st3, sp3, cn3), 1)) {
        return;
    }

cold_fallback:
    RunMicroDrainAndCold6(begin, end, strides, dy, y, tiling);
}

// ============================================================================
// TEMPLATES 6 & 7: ULTRA-LEAN 3D/4D MASKED MICRO LEAVES (ALL64 / MIXED)
// ============================================================================
template <bool ALL64>
__aicore__ inline void RunMicroNDMask(
    GM_ADDR begin, GM_ADDR end, GM_ADDR strides, GM_ADDR dy, GM_ADDR y, GM_ADDR tiling)
{
    if (GetBlockIdx() != 0) return;

    auto const* td = reinterpret_cast<__gm__ const StridedSliceGradTilingData*>(tiling);
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(const_cast<__gm__ StridedSliceGradTilingData*>(td)), 0);
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(begin), 0);
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(end), 0);
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(strides), 0);

    auto* outUb = reinterpret_cast<__ubuf__ uint8_t*>(get_imm(0));
    auto* dyUb  = outUb + 16704U;
    auto* dyGm  = reinterpret_cast<__gm__ uint8_t*>(dy);
    auto* yGm   = reinterpret_cast<__gm__ uint8_t*>(y);

    set_mask_norm();
    set_vector_mask(0, ~uint64_t(0));
    vector_dup(reinterpret_cast<__ubuf__ int32_t*>(outUb), 0, 8, 1, 1, 8, 8);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);

    const uint32_t meta0 = td->meta0;
    MicroBeginDualDma(dyUb, outUb, dyGm, yGm, td, meta0);

    const int32_t rank     = static_cast<int32_t>(meta0 & 0x1FU);
    if (rank < 3 || rank > 4) __builtin_unreachable();
    int32_t dyIdx          = static_cast<int32_t>((meta0 >> 5) & 0x1FU) - 1;
    const int32_t specLen  = static_cast<int32_t>((meta0 >> 10) & 0x1FU);
    const uint64_t outPack = *reinterpret_cast<__gm__ const uint64_t*>(td->mOutD);
    const uint64_t dyPack  = *reinterpret_cast<__gm__ const uint64_t*>(td->mDyD);
    const uint32_t mMask4  = td->mMask4;

    int32_t o0 = 1, st0 = 0, cn0 = 1;
    int32_t o1 = 1, st1 = 0, sp1 = 1, cn1 = 1;
    int32_t o2 = 1, st2 = 0, sp2 = 1, cn2 = 1;
    int32_t st3 = 0, sp3 = 1, cn3 = 1;
    int32_t cr = 0;

    #pragma clang loop unroll(disable)
    for (int32_t d = rank - 1; d >= 0; --d) {
        const int32_t dim = static_cast<int32_t>((outPack >> (d * 16)) & 0xFFFFULL);
        int32_t st = 0, sp = 1, cnt = dim;

        if (__builtin_expect(d >= specLen, 0)) {
            const int32_t expDy = (dyIdx >= 0) ? static_cast<int32_t>((dyPack >> (dyIdx * 16)) & 0xFFFFULL) : -1;
            if (__builtin_expect(cnt != expDy, 0)) goto cold_fallback;
            --dyIdx;
        } else {
            const uint32_t dm = mMask4 >> d;
            if (__builtin_expect((dm & 0x10000U) != 0U, 0)) {
                const int64_t hit64 = ((dm & 1U) != 0U)
                    ? 0LL
                    : (ALL64 ? reinterpret_cast<__gm__ const int64_t*>(begin)[d]
                             : ReadGmIdx(begin, d, ((meta0 >> 17) & 1U) != 0U));
                int32_t hit = (hit64 < -dim) ? 0 : ((hit64 > dim - 1) ? (dim - 1) : static_cast<int32_t>(hit64));
                if (hit < 0) hit += dim;
                st = hit;
                cnt = (dim > 0) ? 1 : 0;
            } else {
                const int64_t sp64 = ALL64
                    ? reinterpret_cast<__gm__ const int64_t*>(strides)[d]
                    : ReadGmIdx(strides, d, ((meta0 >> 19) & 1U) != 0U);
                const int64_t b64  = ((dm & 1U) != 0U)
                    ? 0LL
                    : (ALL64 ? reinterpret_cast<__gm__ const int64_t*>(begin)[d]
                             : ReadGmIdx(begin, d, ((meta0 >> 17) & 1U) != 0U));
                const int64_t e64  = ((dm & 0x100U) != 0U)
                    ? static_cast<int64_t>(dim)
                    : (ALL64 ? reinterpret_cast<__gm__ const int64_t*>(end)[d]
                             : ReadGmIdx(end, d, ((meta0 >> 18) & 1U) != 0U));
                st = (b64 < -dim) ? 0 : ((b64 > dim) ? dim : static_cast<int32_t>(b64));
                if (st < 0) st += dim;
                int32_t en = (e64 < -dim) ? 0 : ((e64 > dim) ? dim : static_cast<int32_t>(e64));
                if (en < 0) en += dim;
                cnt = en - st;
                if (__builtin_expect(cnt <= 0, 0)) goto cold_fallback;
                if (__builtin_expect(sp64 != 1, 0)) {
                    if (sp64 == 2) {
                        sp = 2;
                        cnt = (cnt + 1) >> 1;
                    } else if (sp64 > 2 && sp64 >= static_cast<int64_t>(cnt)) {
                        cnt = 1;
                    } else {
                        goto cold_fallback;
                    }
                }
                const int32_t expDy = (dyIdx >= 0) ? static_cast<int32_t>((dyPack >> (dyIdx * 16)) & 0xFFFFULL) : -1;
                if (__builtin_expect(cnt != expDy, 0)) goto cold_fallback;
                --dyIdx;
            }
        }

        if (__builtin_expect(dim <= 0 || cnt <= 0, 0)) goto cold_fallback;
        if (__builtin_expect(dim == 1, 0)) continue;
        if (cnt == 1) sp = 1;

        if (cr == 0) {
            if (__builtin_expect(sp != 1, 0)) goto cold_fallback;
            o0 = dim; st0 = st; cn0 = cnt; cr = 1;
        } else if (cr == 1) {
            if (sp == 1 && st0 == 0 && cn0 == o0) {
                st0 = st * o0; o0 = dim * o0; cn0 = cnt * cn0;
            } else if (__builtin_expect(cnt == 1 && cn0 == 1, 0)) {
                st0 = st * o0 + st0; o0 = dim * o0;
            } else {
                o1 = dim; st1 = st; sp1 = sp; cn1 = cnt; cr = 2;
            }
        } else if (cr == 2) {
            if (sp == 1 && st1 == 0 && sp1 == 1 && cn1 == o1) {
                st1 = st * o1; o1 = dim * o1; cn1 = cnt * cn1;
            } else if (__builtin_expect(cnt == 1 && cn1 == 1, 0)) {
                st1 = st * o1 + st1; o1 = dim * o1; sp1 = 1;
            } else {
                o2 = dim; st2 = st; sp2 = sp; cn2 = cnt; cr = 3;
            }
        } else {
            if (sp == 1 && st2 == 0 && sp2 == 1 && cn2 == o2) {
                st2 = st * o2; o2 = dim * o2; cn2 = cnt * cn2;
            } else if (__builtin_expect(cnt == 1 && cn2 == 1, 0)) {
                st2 = st * o2 + st2; o2 = dim * o2; sp2 = 1;
            } else {
                st3 = st; sp3 = sp; cn3 = cnt; cr = 4;
            }
            break;
        }
    }

    if (__builtin_expect(dyIdx == -1 && cr >= 3 && ExecMicroNDLeaf(yGm, dyUb, td, cr,
            o0, st0, cn0, o1, st1, sp1, cn1, o2, st2, sp2, cn2, st3, sp3, cn3), 1)) {
        return;
    }

cold_fallback:
    RunMicroDrainAndCold6(begin, end, strides, dy, y, tiling);
}

// ============================================================================
// TEMPLATE 8: SUB-1KB ZERO-PIPE_V CYCLE-1 PRELOAD MICRO IDENTITY LEAF (<= 16 KiB!)
// ============================================================================
__aicore__ inline void RunMicroId(
    GM_ADDR begin, GM_ADDR end, GM_ADDR strides, GM_ADDR dy, GM_ADDR y, GM_ADDR tiling)
{
    if (GetBlockIdx() != 0) return;

    auto const* td = reinterpret_cast<__gm__ const StridedSliceGradTilingData*>(tiling);
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(const_cast<__gm__ StridedSliceGradTilingData*>(td)), 0);
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(begin), 0);
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(end), 0);
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(strides), 0);

    auto* dyUb = reinterpret_cast<__ubuf__ uint8_t*>(get_imm(16704));
    auto* dyGm = reinterpret_cast<__gm__ uint8_t*>(dy);
    auto* yGm  = reinterpret_cast<__gm__ uint8_t*>(y);

    const uint32_t totalBytes = td->preLoadPack;
    MicroLoad1D(dyUb, dyGm, totalBytes);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);

    const uint32_t meta0   = td->meta0;
    const int32_t specLen  = static_cast<int32_t>((meta0 >> 10) & 0x1FU);
    const uint32_t mMask4  = td->mMask4;
    const uint64_t outPack = *reinterpret_cast<__gm__ const uint64_t*>(td->mOutD);
    const bool all32       = ((meta0 >> 29) & 1U) != 0U;
    const bool all64       = ((meta0 >> 30) & 1U) != 0U;

    #pragma clang loop unroll(disable)
    for (int32_t d = 0; d < specLen; ++d) {
        const int32_t dim = static_cast<int32_t>((outPack >> (d * 16)) & 0xFFFFULL);
        if (dim <= 1) continue;
        const uint32_t dm = mMask4 >> d;
        if (__builtin_expect((dm & 0x10000U) != 0U, 0)) goto cold_fallback;
        int64_t sp, b, e;
        if (all32) {
            sp = static_cast<int64_t>(reinterpret_cast<__gm__ const int32_t*>(strides)[d]);
            b  = ((dm & 1U) != 0U) ? 0LL : static_cast<int64_t>(reinterpret_cast<__gm__ const int32_t*>(begin)[d]);
            e  = ((dm & 0x100U) != 0U) ? static_cast<int64_t>(dim) : static_cast<int64_t>(reinterpret_cast<__gm__ const int32_t*>(end)[d]);
        } else if (all64) {
            sp = reinterpret_cast<__gm__ const int64_t*>(strides)[d];
            b  = ((dm & 1U) != 0U) ? 0LL : reinterpret_cast<__gm__ const int64_t*>(begin)[d];
            e  = ((dm & 0x100U) != 0U) ? static_cast<int64_t>(dim) : reinterpret_cast<__gm__ const int64_t*>(end)[d];
        } else {
            sp = ReadGmIdx(strides, d, ((meta0 >> 19) & 1U) != 0U);
            b  = ((dm & 1U) != 0U) ? 0LL : ReadGmIdx(begin, d, ((meta0 >> 17) & 1U) != 0U);
            e  = ((dm & 0x100U) != 0U) ? static_cast<int64_t>(dim) : ReadGmIdx(end, d, ((meta0 >> 18) & 1U) != 0U);
        }
        if (__builtin_expect(sp != 1, 0)) goto cold_fallback;
        if (b < 0) b += dim;
        if (b < 0) b = 0; else if (b > dim) b = dim;
        if (e < 0) e += dim;
        if (e < 0) e = 0; else if (e > dim) e = dim;
        if (__builtin_expect(b != 0 || e != dim, 0)) goto cold_fallback;
    }

    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
    MicroStore1D(yGm, dyUb, totalBytes);
    return;

cold_fallback:
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
    RunMicroCold6(begin, end, strides, dy, y, tiling);
}

// ============================================================================
// TEMPLATE 9: ISOLATED MICRO COLD LEAF (<= 16 KiB with rank>4 / ellipsis / new_axis / specLen>rank)
// ============================================================================
__aicore__ inline __attribute__((noinline, cold)) void RunMicroCold(
    GM_ADDR begin, GM_ADDR end, GM_ADDR strides, GM_ADDR dy, GM_ADDR y, GM_ADDR tiling)
{
    if (GetBlockIdx() != 0) return;

    auto const* td = reinterpret_cast<__gm__ const StridedSliceGradTilingData*>(tiling);
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(const_cast<__gm__ StridedSliceGradTilingData*>(td)), 0);
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(const_cast<__gm__ StridedSliceGradTilingData*>(td)), 64);
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(const_cast<__gm__ StridedSliceGradTilingData*>(td)), 96);
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(const_cast<__gm__ StridedSliceGradTilingData*>(td)), 128);
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(begin), 0);
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(end), 0);
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(strides), 0);

    const uint32_t meta0      = td->meta0;
    const int32_t eShift      = static_cast<int32_t>((meta0 >> 15) & 0x3U);
    const uint32_t totalNum   = td->totalNum32;
    const uint32_t dyTotal    = td->dyTotal32;
    const uint32_t totalBytes = totalNum << eShift;

    auto* ub = reinterpret_cast<__ubuf__ uint8_t*>(get_imm(0));

    // Speculative Cycle-1 2 KiB zeroing overlapped with ParsePlanCold for <= 2 KiB cold micro cases!
    const bool preZero = (totalBytes > 0U && totalBytes <= 2048U);
    if (preZero) {
        set_mask_norm();
        set_vector_mask(0, ~uint64_t(0));
        vector_dup(reinterpret_cast<__ubuf__ int32_t*>(ub), 0, 8, 1, 1, 8, 8);
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    }

    SlicePlan plan;
    plan.elemBytes  = 1 << eShift;
    plan.totalNum   = static_cast<int64_t>(totalNum);
    plan.dyTotal    = static_cast<int64_t>(dyTotal);
    plan.isEmpty    = (totalNum == 0U || dyTotal == 0U);
    plan.isIdentity = false;
    plan.cRank      = static_cast<int32_t>(meta0 & 0x1FU);
    if (!plan.isEmpty) {
        ParsePlanCold(begin, end, strides, td, meta0, plan);
    }
    RunMicroFromSlicePlan(reinterpret_cast<__gm__ uint8_t*>(dy),
                          reinterpret_cast<__gm__ uint8_t*>(y),
                          ub, plan, eShift, totalBytes, preZero);
}

// ============================================================================
// TEMPLATE 12: DEDICATED SINGLE-LOAD + UB-ASSEMBLE + SINGLE-STORE 2D MICRO ENGINE (totActRows > 72!)
//   - Slim ~1.8KB entry (fast i32 unmasked parse + inline vcopy), Path B & general parse noinline!
//   - Zero-stall gI builder (NO 64KB VecDupI32, NO PIPE_V->PIPE_S stall, P>=64 min doubling)!
//   - ZERO bytes added to hot templates _0.._8!
// ============================================================================
__aicore__ inline __attribute__((noinline, cold)) void Micro2DUbGather1B(
    __gm__ uint8_t* yGm, __ubuf__ uint8_t* ub, __ubuf__ half* dyF16,
    __ubuf__ half* outF16, __ubuf__ uint32_t* gIdxU,
    int32_t dyTotal, int32_t totalNum, uint32_t totalBytes)
{
    VecU8ToF16(dyF16 + 16, ub + 32U, dyTotal);
    pipe_barrier(PIPE_V);
    VecGatherB16(reinterpret_cast<__ubuf__ uint16_t*>(outF16),
                 reinterpret_cast<__ubuf__ uint16_t*>(dyF16), gIdxU, totalNum);
    pipe_barrier(PIPE_V);
    VecF16ToU8(ub, outF16, totalNum);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    MicroStore1D(yGm, ub, totalBytes);
}

__aicore__ inline __attribute__((noinline)) void Micro2DUbGather(
    __gm__ uint8_t* yGm, __ubuf__ uint8_t* ub,
    int32_t eShift, int32_t totalNum, int32_t dyTotal, uint32_t totalBytes,
    int32_t o0, int32_t st0, int32_t sp0, int32_t cn0,
    int32_t o1, int32_t st1, int32_t sp1, int32_t cn1)
{
    const int32_t eB     = 1 << eShift;
    const int32_t outB   = o0 << eShift;
    const int32_t startB = st0 << eShift;
    const int32_t countB = cn0 << eShift;

    bool use1B = false;
    bool is8BPair = false;
    int32_t gEB = 4;
    int32_t W = 1, stW = 0, spW = 1, cntW = 1;
    if (sp0 == 1) {
        if (((outB | startB | countB) & 3) == 0) {
            gEB = 4; W = outB >> 2; stW = startB >> 2; cntW = countB >> 2;
        } else if (((outB | startB | countB) & 1) == 0) {
            gEB = 2; W = outB >> 1; stW = startB >> 1; cntW = countB >> 1;
        } else {
            use1B = true; gEB = 2; W = outB; stW = startB; cntW = countB;
        }
    } else {
        use1B    = (eB == 1);
        is8BPair = (eB == 8);
        gEB      = use1B ? 2 : (is8BPair ? 4 : eB);
        W        = is8BPair ? (o0 * 2) : o0;
        stW      = st0;
        spW      = sp0;
        cntW     = cn0;
    }

    const int32_t totalU   = o1 * W;
    const int32_t totalUAl = AlignUpI32(totalU, 16);
    auto* outUb  = ub + 16704U;
    auto* dyF16  = reinterpret_cast<__ubuf__ half*>(ub + 16704U);
    auto* gI     = reinterpret_cast<__ubuf__ int32_t*>(ub + 50112U);
    auto* outF16 = reinterpret_cast<__ubuf__ half*>(ub + 116224U);
    constexpr int32_t sentWork = -0x30000000;

    // Zero 32B sentinel on PIPE_V (disjoint from gI -> overlaps with scalar seeding!)
    VecDupI32(reinterpret_cast<__ubuf__ int32_t*>(use1B ? reinterpret_cast<__ubuf__ uint8_t*>(dyF16) : ub), 0, 8);

    const int32_t spAbs     = (sp1 > 0) ? sp1 : (-sp1);
    const int32_t superW    = spAbs * W;
    const int32_t actStart  = (sp1 > 0) ? st1 : (st1 + (cn1 - 1) * sp1);
    const int32_t baseOff   = actStart * W;
    const int32_t dyUnitB   = use1B ? 2 : (is8BPair ? 8 : gEB);
    const int32_t dyRowB    = cntW * dyUnitB;
    const int32_t dyOff0    = (sp1 > 0) ? 32 : (32 + (cn1 - 1) * dyRowB);
    const int32_t stepDyB   = (sp1 > 0) ? dyRowB : (-dyRowB);

    const int32_t g         = ((superW & 7) == 0) ? 8 : (((superW & 3) == 0) ? 4 : (((superW & 1) == 0) ? 2 : 1));
    const int32_t grp       = 8 / g;
    const int32_t P         = grp * superW;
    const int32_t wStart    = AlignUpI32(baseOff, 8);
    const int32_t lastValid = baseOff + (cn1 - 1) * superW + W;
    const int32_t preBlk    = baseOff & ~7;
    const int32_t postBlk   = AlignUpI32(lastValid, 8);
    const int32_t rSeedEnd  = MinI32(cn1, (wStart + P - baseOff + superW - 1) / superW);
    const bool partialDup   = (wStart + P < lastValid);

    if (__builtin_expect(partialDup, 1)) {
        const int32_t seedDupLen = AlignUpI32(wStart + P - preBlk, 8);
        VecDupI32(gI + preBlk, sentWork, seedDupLen);
    } else {
        VecDupI32(gI, sentWork, totalUAl);
    }
    set_flag(PIPE_V, PIPE_S, EVENT_ID7);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID7);
    if (partialDup) {
        for (int32_t i = lastValid; i < postBlk; ++i) gI[i] = 0;
    }

    if (__builtin_expect(spW == 1, 1)) {
        for (int32_t r = 0; r < rSeedEnd; ++r) {
            auto* dst = gI + baseOff + r * superW + stW;
            int32_t curOff = dyOff0 + r * stepDyB;
            for (int32_t kw = 0; kw < cntW; ++kw) {
                dst[kw] = curOff;
                curOff += gEB;
            }
        }
    } else if (is8BPair) {
        for (int32_t r = 0; r < rSeedEnd; ++r) {
            auto* dst = gI + baseOff + r * superW;
            int32_t curOff = dyOff0 + r * stepDyB;
            for (int32_t kw = 0; kw < cntW; ++kw) {
                const int32_t c = stW + kw * spW;
                dst[2 * c]     = curOff;
                dst[2 * c + 1] = curOff + 4;
                curOff += 8;
            }
        }
    } else {
        for (int32_t r = 0; r < rSeedEnd; ++r) {
            auto* dst = gI + baseOff + r * superW;
            int32_t curOff = dyOff0 + r * stepDyB;
            for (int32_t kw = 0; kw < cntW; ++kw) {
                dst[stW + kw * spW] = curOff;
                curOff += gEB;
            }
        }
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID7);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID7);

    if (partialDup) {
        if (preBlk > 0) VecDupI32(gI, 0, preBlk);
        if (postBlk < totalUAl) VecDupI32(gI + postBlk, 0, totalUAl - postBlk);
        const int32_t coverLen = lastValid - wStart;
        int32_t dAdd = grp * stepDyB;
        for (int32_t st = P; st < coverLen; st <<= 1) {
            const int32_t vCnt = MinI32(st, coverLen - st);
            VecAddsI32(gI + wStart + st, gI + wStart, dAdd, vCnt);
            pipe_barrier(PIPE_V);
            dAdd += dAdd;
        }
        VecMaxsI32(gI + preBlk, gI + preBlk, 0, postBlk - preBlk);
    } else {
        VecMaxsI32(gI, gI, 0, totalUAl);
    }
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    pipe_barrier(PIPE_V);

    auto* gIdxU = reinterpret_cast<__ubuf__ uint32_t*>(gI);
    if (__builtin_expect(use1B, 0)) {
        Micro2DUbGather1B(yGm, ub, dyF16, outF16, gIdxU, dyTotal, totalNum, totalBytes);
        return;
    }

    VecGatherByWidth(outUb, ub, gIdxU, gEB, totalU);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    MicroStore1D(yGm, outUb, totalBytes);
}

__aicore__ inline __attribute__((noinline, cold)) bool Micro2DUbParseGeneral(
    GM_ADDR begin, GM_ADDR end, GM_ADDR strides,
    __gm__ const StridedSliceGradTilingData* td, uint32_t meta0,
    int32_t& o0, int32_t& st0, int32_t& sp0, int32_t& cn0,
    int32_t& o1, int32_t& st1, int32_t& sp1, int32_t& cn1)
{
    const int32_t rank    = static_cast<int32_t>(meta0 & 0x1FU);
    const int32_t dyRank  = static_cast<int32_t>((meta0 >> 5) & 0x1FU);
    const int32_t specLen = static_cast<int32_t>((meta0 >> 10) & 0x1FU);
    const bool bIs64      = ((meta0 >> 17) & 1U) != 0U;
    const bool eIs64      = ((meta0 >> 18) & 1U) != 0U;
    const bool sIs64      = ((meta0 >> 19) & 1U) != 0U;
    const bool hasAnyMask = ((meta0 >> 20) & 1U) != 0U;
    const bool allIdx32   = ((meta0 >> 29) & 1U) != 0U;
    const uint64_t outPack = *reinterpret_cast<__gm__ const uint64_t*>(td->mOutD);
    const uint64_t dyPack  = *reinterpret_cast<__gm__ const uint64_t*>(td->mDyD);
    const uint32_t mMask4  = hasAnyMask ? td->mMask4 : 0U;
    const uint32_t bMask   = mMask4 & 0xFFU;
    const uint32_t eMask   = (mMask4 >> 8) & 0xFFU;
    const uint32_t sMask   = (mMask4 >> 16) & 0xFFU;
    auto const* bPtr32 = reinterpret_cast<__gm__ const int32_t*>(begin);
    auto const* ePtr32 = reinterpret_cast<__gm__ const int32_t*>(end);
    auto const* sPtr32 = reinterpret_cast<__gm__ const int32_t*>(strides);

    int32_t ds0 = 1, ds1 = 1, cr = 0;
    int32_t dyIdx = dyRank - 1, dyAcc = 1;
    for (int32_t d = rank - 1; d >= 0; --d) {
        const int32_t dim = static_cast<int32_t>((outPack >> (d * 16)) & 0xFFFFULL);
        int32_t st = 0, sp = 1, cnt = dim, ds = 0;
        if (d >= specLen) {
            const int32_t expDy = (dyIdx >= 0) ? static_cast<int32_t>((dyPack >> (dyIdx * 16)) & 0xFFFFULL) : -1;
            if (cnt != expDy) return false;
            ds = dyAcc; dyAcc *= cnt; --dyIdx;
        } else if (hasAnyMask && ((sMask >> d) & 1U) != 0U) {
            const int64_t hit64 = (((bMask >> d) & 1U) != 0U)
                ? 0LL
                : (allIdx32 ? static_cast<int64_t>(bPtr32[d]) : ReadGmIdx(begin, d, bIs64));
            int32_t hit = (hit64 < -dim) ? 0 : ((hit64 > dim - 1) ? (dim - 1) : static_cast<int32_t>(hit64));
            if (hit < 0) hit += dim;
            if (hit < 0) hit = 0;
            if (dim > 0 && hit > dim - 1) hit = dim - 1;
            st = hit; sp = 1; cnt = (dim > 0) ? 1 : 0; ds = 0;
        } else {
            const int64_t sp64 = allIdx32 ? static_cast<int64_t>(sPtr32[d]) : ReadGmIdx(strides, d, sIs64);
            const int64_t b64  = (hasAnyMask && ((bMask >> d) & 1U)) ? ((sp64 > 0) ? 0LL : static_cast<int64_t>(dim - 1))
                               : (allIdx32 ? static_cast<int64_t>(bPtr32[d]) : ReadGmIdx(begin, d, bIs64));
            const int64_t e64  = (hasAnyMask && ((eMask >> d) & 1U)) ? ((sp64 > 0) ? static_cast<int64_t>(dim) : static_cast<int64_t>(-dim - 1))
                               : (allIdx32 ? static_cast<int64_t>(ePtr32[d]) : ReadGmIdx(end, d, eIs64));
            NormalizeSlice1D_I32(b64, e64, sp64, dim, st, sp, cnt);
            const int32_t expDy = (dyIdx >= 0) ? static_cast<int32_t>((dyPack >> (dyIdx * 16)) & 0xFFFFULL) : -1;
            if (cnt != expDy) return false;
            ds = dyAcc; dyAcc *= cnt; --dyIdx;
        }
        if (dim <= 0 || cnt <= 0) return false;
        if (dim == 1) continue;
        if (cnt == 1) sp = 1;
        if (cr == 0) {
            o0 = dim; st0 = st; sp0 = sp; cn0 = cnt; ds0 = ds; cr = 1;
        } else if (cr == 1) {
            if (st0 == 0 && sp0 == 1 && cn0 == o0 && sp == 1 && (cnt == 1 || ds == ds0 * cn0)) {
                st0 = st * o0; o0 = dim * o0; cn0 = cnt * cn0;
            } else if (cnt == 1 && cn0 == 1) {
                st0 = st * o0 + st0; o0 = dim * o0; sp0 = 1; ds0 = 0;
            } else {
                o1 = dim; st1 = st; sp1 = sp; cn1 = cnt; ds1 = ds; cr = 2;
            }
        } else {
            if (st1 == 0 && sp1 == 1 && cn1 == o1 && sp == 1 && (cnt == 1 || ds == ds1 * cn1)) {
                st1 = st * o1; o1 = dim * o1; cn1 = cnt * cn1;
            } else if (cnt == 1 && cn1 == 1) {
                st1 = st * o1 + st1; o1 = dim * o1; sp1 = 1; ds1 = 0;
            } else {
                return false;
            }
        }
    }
    return (dyIdx == -1 && cr == 2 && (cn0 <= 1 || ds0 == 1) && (cn1 <= 1 || ds1 == cn0));
}

__aicore__ inline void RunMicro2DUb(
    GM_ADDR begin, GM_ADDR end, GM_ADDR strides, GM_ADDR dy, GM_ADDR y, GM_ADDR tiling)
{
    if (GetBlockIdx() != 0) return;

    auto const* td = reinterpret_cast<__gm__ const StridedSliceGradTilingData*>(tiling);
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(const_cast<__gm__ StridedSliceGradTilingData*>(td)), 0);
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(begin), 0);
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(end), 0);
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(strides), 0);

    auto* ub   = reinterpret_cast<__ubuf__ uint8_t*>(get_imm(0));
    auto* dyGm = reinterpret_cast<__gm__ uint8_t*>(dy);
    auto* yGm  = reinterpret_cast<__gm__ uint8_t*>(y);

    // Cycle-1 single 1D contiguous load of ALL dy bytes into ub + 32 (overlapped with scalar parse!)
    const uint32_t dyBytes = td->preLoadPack;
    MicroLoad1D(ub + 32U, dyGm, dyBytes);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    const uint32_t meta0      = td->meta0;
    const int32_t rank        = static_cast<int32_t>(meta0 & 0x1FU);
    const int32_t dyRank      = static_cast<int32_t>((meta0 >> 5) & 0x1FU);
    const int32_t specLen     = static_cast<int32_t>((meta0 >> 10) & 0x1FU);
    const int32_t eShift      = static_cast<int32_t>((meta0 >> 15) & 0x3U);
    const bool hasAnyMask     = ((meta0 >> 20) & 1U) != 0U;
    const bool allIdx32       = ((meta0 >> 29) & 1U) != 0U;
    const int32_t totalNum    = static_cast<int32_t>(td->totalNum32);
    const int32_t dyTotal     = static_cast<int32_t>(td->dyTotal32);
    const uint32_t totalBytes = static_cast<uint32_t>(totalNum << eShift);

    int32_t o0 = 1, st0 = 0, sp0 = 1, cn0 = 1;
    int32_t o1 = 1, st1 = 0, sp1 = 1, cn1 = 1;
    bool parsed = false;

    if (__builtin_expect(allIdx32 && !hasAnyMask && dyRank == rank && specLen == rank, 1)) {
        const uint64_t outPack = *reinterpret_cast<__gm__ const uint64_t*>(td->mOutD);
        const uint64_t dyPack  = *reinterpret_cast<__gm__ const uint64_t*>(td->mDyD);
        auto const* bPtr32 = reinterpret_cast<__gm__ const int32_t*>(begin);
        auto const* ePtr32 = reinterpret_cast<__gm__ const int32_t*>(end);
        auto const* sPtr32 = reinterpret_cast<__gm__ const int32_t*>(strides);
        int32_t cr = 0;
        bool ok = true;
        #pragma clang loop unroll(disable)
        for (int32_t d = rank - 1; d >= 0; --d) {
            const int32_t dim = static_cast<int32_t>((outPack >> (d * 16)) & 0xFFFFULL);
            int32_t sp = sPtr32[d];
            if (__builtin_expect(sp != 1 && sp != 2, 0)) { ok = false; break; }
            int32_t st = bPtr32[d];
            if (st < 0) st += dim;
            if (st < 0) st = 0; else if (st > dim) st = dim;
            int32_t en = ePtr32[d];
            if (en < 0) en += dim;
            if (en < 0) en = 0; else if (en > dim) en = dim;
            int32_t cnt = en - st;
            if (__builtin_expect(cnt <= 0, 0)) { ok = false; break; }
            if (sp == 2) cnt = (cnt + 1) >> 1;
            const int32_t expDy = static_cast<int32_t>((dyPack >> (d * 16)) & 0xFFFFULL);
            if (__builtin_expect(cnt != expDy, 0)) { ok = false; break; }
            if (__builtin_expect(dim == 1, 0)) continue;
            if (cnt == 1) sp = 1;
            if (cr == 0) {
                o0 = dim; st0 = st; sp0 = sp; cn0 = cnt; cr = 1;
            } else if (cr == 1) {
                if (sp == 1 && st0 == 0 && sp0 == 1 && cn0 == o0) {
                    st0 = st * o0; o0 = dim * o0; cn0 = cnt * cn0;
                } else if (cnt == 1 && cn0 == 1) {
                    st0 = st * o0 + st0; o0 = dim * o0; sp0 = 1;
                } else {
                    o1 = dim; st1 = st; sp1 = sp; cn1 = cnt; cr = 2;
                }
            } else {
                if (sp == 1 && st1 == 0 && sp1 == 1 && cn1 == o1) {
                    st1 = st * o1; o1 = dim * o1; cn1 = cnt * cn1;
                } else if (cnt == 1 && cn1 == 1) {
                    st1 = st * o1 + st1; o1 = dim * o1; sp1 = 1;
                } else {
                    ok = false; break;
                }
            }
        }
        parsed = (ok && cr == 2);
    }

    if (__builtin_expect(!parsed, 0)) {
        if (!Micro2DUbParseGeneral(begin, end, strides, td, meta0,
                                   o0, st0, sp0, cn0, o1, st1, sp1, cn1)) {
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            set_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
            wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
            RunMicroCold6(begin, end, strides, dy, y, tiling);
            return;
        }
    }

    const int32_t outB   = o0 << eShift;
    const int32_t startB = st0 << eShift;
    const int32_t countB = cn0 << eShift;

    // Path A: Ultra-fast 32B-aligned 2D vcopy (single 1D MTE2 + 1..2 vcopy + single 1D MTE3!)
    if (sp0 == 1 && sp1 >= 1 && ((outB | startB | countB) & 31) == 0 &&
        countB <= 256 && sp1 * outB <= 8160) {
        auto* outUb = ub + 16704U;
        VecDupZeroBytes(outUb, totalBytes);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        pipe_barrier(PIPE_V);
        const int32_t rowStrideB = sp1 * outB;
        const uint64_t vMask = (countB == 256) ? ~uint64_t(0) : ((uint64_t(1) << (countB >> 2)) - 1ULL);
        const uint8_t dstRep = static_cast<uint8_t>(rowStrideB >> 5);
        const uint8_t srcRep = static_cast<uint8_t>(countB >> 5);
        set_mask_norm();
        set_vector_mask(0, vMask);
        int32_t rem = cn1;
        int32_t dstOff = st1 * outB + startB;
        int32_t srcOff = 32;
        while (rem > 0) {
            const int32_t cur = MinI32(rem, 255);
            vcopy(reinterpret_cast<__ubuf__ uint32_t*>(outUb + dstOff),
                  reinterpret_cast<__ubuf__ uint32_t*>(ub + srcOff),
                  static_cast<uint8_t>(cur), 1, 1, dstRep, srcRep);
            rem -= cur;
            dstOff += cur * rowStrideB;
            srcOff += cur * countB;
        }
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        MicroStore1D(yGm, outUb, totalBytes);
        return;
    }

    Micro2DUbGather(yGm, ub, eShift, totalNum, dyTotal, totalBytes,
                    o0, st0, sp0, cn0, o1, st1, sp1, cn1);
}

// ============================================================================
// TEMPLATE 3: HIGH-BANDWIDTH BARE-CCE MULTI-CORE GENERAL ENGINE (> 16 KiB + 0D)
// ============================================================================
__aicore__ inline bool EvalOuterRow(const SlicePlan& plan, int32_t outerC, int64_t r, int64_t& dyBase)
{
    dyBase = 0;
    int64_t rem = r;
    for (int32_t d = outerC - 1; d >= 0; --d) {
        const DimParam& p = plan.d[d];
        const int64_t idx = rem % p.outDim;
        rem /= p.outDim;
        const int64_t delta = idx - p.start;
        if (p.step == 1) {
            if (delta < 0 || delta >= p.count) return false;
            dyBase += delta * p.dyStride;
        } else if (p.step > 0) {
            if (delta < 0 || (delta % p.step) != 0) return false;
            const int64_t k = delta / p.step;
            if (k >= p.count) return false;
            dyBase += k * p.dyStride;
        } else {
            const int64_t s2 = -p.step;
            const int64_t nd = -delta;
            if (nd < 0 || (nd % s2) != 0) return false;
            const int64_t k = nd / s2;
            if (k >= p.count) return false;
            dyBase += k * p.dyStride;
        }
    }
    return true;
}

// Engine G0: All-Zero 64 KiB Burst
__aicore__ inline __attribute__((noinline)) void GenRunAllZero(
    __gm__ uint8_t* yGm, __ubuf__ uint8_t* ub, int64_t totalBytes, int64_t blockIdx, int64_t blockNum)
{
    int64_t bStart = 0, bEnd = 0;
    PartitionRange32B(totalBytes, blockIdx, blockNum, bStart, bEnd);
    if (bStart >= bEnd) return;
    constexpr int64_t ZCAP = 65536;
    VecDupZeroBytes(ub, static_cast<uint32_t>(MinI64(bEnd - bStart, ZCAP)));
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    BlastZeroBytesRaw(yGm, ub, bStart, bEnd - bStart, ZCAP);
}

// Engine G1: Identity Full Copy (multi-chunk out-of-line + ultra-slim single-chunk inline in RunGen!)
__aicore__ inline __attribute__((noinline)) void GenRunIdentity(
    __gm__ uint8_t* yGm, __gm__ uint8_t* dyGm, __ubuf__ uint8_t* ub,
    int64_t totalBytes, int64_t blockIdx, int64_t blockNum)
{
    int64_t bStart = 0, bEnd = 0;
    PartitionRange32B(totalBytes, blockIdx, blockNum, bStart, bEnd);
    if (bStart >= bEnd) return;
    CopyBytesDoubleBufRaw(yGm, dyGm, ub, ub + 65600U, bStart, bStart, bEnd - bStart, 65536);
}

__aicore__ inline __attribute__((noinline, cold)) void GenRunScalar0D(
    __gm__ uint8_t* yGm, __gm__ uint8_t* dyGm, __ubuf__ uint8_t* ub,
    int32_t eShift, int64_t dyTotal, int64_t blockIdx)
{
    if (blockIdx != 0) return;
    const uint32_t eb = 1U << eShift;
    if (dyTotal > 0) {
        RawLoad1D(ub, dyGm, eb);
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        RawStore1D(yGm, ub, eb);
    } else {
        VecDupZeroBytes(ub, 32U);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        RawStore1D(yGm, ub, eb);
    }
}

// Engine G2: Collapsed 1D step==1 Slice
__aicore__ inline __attribute__((noinline)) void GenRun1DSlice(
    __gm__ uint8_t* yGm, __gm__ uint8_t* dyGm, __ubuf__ uint8_t* ub,
    const SlicePlan& plan, int64_t blockIdx, int64_t blockNum)
{
    const int64_t eB = plan.elemBytes;
    const int64_t totalBytes = plan.totalNum * eB;
    int64_t bStart = 0, bEnd = 0;
    PartitionRange32B(totalBytes, blockIdx, blockNum, bStart, bEnd);
    if (bStart >= bEnd) return;

    const int64_t sLo = plan.d[0].start * eB;
    const int64_t sHi = (plan.d[0].start + plan.d[0].count) * eB;
    const int64_t dLo = MaxI64(bStart, sLo);
    const int64_t dHi = MinI64(bEnd, sHi);

    if (dLo > bStart || bEnd > dHi || dLo >= dHi) {
        constexpr int64_t ZCAP = 32768;
        const int64_t maxZ = (dLo >= dHi) ? (bEnd - bStart) : MaxI64(dLo - bStart, bEnd - dHi);
        VecDupZeroBytes(ub, static_cast<uint32_t>(MinI64(maxZ, ZCAP)));
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID5);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID5);
        if (dLo >= dHi) {
            BlastZeroBytesRaw(yGm, ub, bStart, bEnd - bStart, ZCAP);
            return;
        }
        if (dLo > bStart) BlastZeroBytesRaw(yGm, ub, bStart, dLo - bStart, ZCAP);
        if (bEnd > dHi)   BlastZeroBytesRaw(yGm, ub, dHi, bEnd - dHi, ZCAP);
    }
    CopyBytesDoubleBufRaw(yGm, dyGm, ub + 32832U, ub + 98432U, dLo, dLo - sLo, dHi - dLo, 65536);
}

// Engine G_SPARSE: Zero-division odometer UB tile assembly for truly sparse dy (dyTotal <= 256)!
//   Crushes st_002 (8D u8 64KB, dy=256B), st_004 (6D bf16 31KB, dy=64), st_008 (4D i32 521KB, dy=16)!
__aicore__ inline __attribute__((noinline)) void GenRunSparseTileUB(
    __gm__ uint8_t* yGm, __gm__ uint8_t* dyGm, __ubuf__ uint8_t* ub,
    const SlicePlan& plan, int64_t blockIdx, int64_t blockNum)
{
    const int32_t C = plan.cRank;
    const int64_t eB = plan.elemBytes;
    const int64_t blkElems = MaxI64(1, 32 / eB);
    const int64_t totalBlks = CeilDivI64(plan.totalNum, blkElems);
    const int64_t per = totalBlks / blockNum;
    const int64_t rem = totalBlks % blockNum;
    const int64_t sBlk = blockIdx * per + MinI64(blockIdx, rem);
    const int64_t cnt = per + (blockIdx < rem ? 1 : 0);
    const int64_t posStart = sBlk * blkElems;
    const int64_t posEnd   = MinI64(plan.totalNum, (sBlk + cnt) * blkElems);
    if (posStart >= posEnd) return;

    int64_t outStr[MAX_DIM];
    outStr[C - 1] = 1;
    for (int32_t d = C - 2; d >= 0; --d) outStr[d] = outStr[d + 1] * plan.d[d + 1].outDim;

    int64_t actLo = 0, actHi = 0;
    int64_t totalAct = 1;
    for (int32_t d = 0; d < C; ++d) {
        const DimParam& p = plan.d[d];
        const int64_t last = p.start + (p.count - 1) * p.step;
        actLo += MinI64(p.start, last) * outStr[d];
        actHi += MaxI64(p.start, last) * outStr[d];
        totalAct *= p.count;
    }
    actHi += 1;

    const int64_t ovLo = MaxI64(posStart, (actLo / blkElems) * blkElems);
    const int64_t ovHi = MinI64(posEnd, AlignUpI64(actHi, blkElems));

    auto* zeroUb = ub;          // [0 .. 32768)
    auto* dyUb   = ub + 32832U; // [32832 .. 65664)
    auto* outUb0 = ub + 65728U; // [65728 .. 98496)
    auto* outUb1 = ub + 98560U; // [98560 .. 131328)
    __ubuf__ uint8_t* outUb[2] = {outUb0, outUb1};

    constexpr int64_t ZCAP = 32768;
    if (ovLo >= ovHi) {
        VecDupZeroBytes(zeroUb, static_cast<uint32_t>(MinI64((posEnd - posStart) * eB, ZCAP)));
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        BlastZeroBytesRaw(yGm, zeroUb, posStart * eB, (posEnd - posStart) * eB, ZCAP);
        return;
    }

    // Load ALL of dy ONCE (<= 256 elems!) while zeroing zeroUb!
    RawLoad1D(dyUb, dyGm, static_cast<uint32_t>(plan.dyTotal * eB));
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID6);

    if (ovLo > posStart || posEnd > ovHi) {
        const int64_t maxZ = MaxI64(ovLo - posStart, posEnd - ovHi);
        VecDupZeroBytes(zeroUb, static_cast<uint32_t>(MinI64(maxZ * eB, ZCAP)));
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID5);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID5);
        if (ovLo > posStart) BlastZeroBytesRaw(yGm, zeroUb, posStart * eB, (ovLo - posStart) * eB, ZCAP);
        if (posEnd > ovHi)   BlastZeroBytesRaw(yGm, zeroUb, ovHi * eB, (posEnd - ovHi) * eB, ZCAP);
    }

    // Precompute <= 256 active (yPos, dyOff) pairs ONCE in L1D-cached stack arrays (ZERO UB scalar stall!)
    int64_t hitY[256];
    int32_t hitDy[256];
    int32_t nLocalHits = 0;
    {
        int64_t kIdx[MAX_DIM];
        int64_t stepY[MAX_DIM];
        int64_t baseY = 0;
        for (int32_t d = 0; d < C; ++d) {
            kIdx[d] = 0;
            stepY[d] = plan.d[d].step * outStr[d];
            baseY += plan.d[d].start * outStr[d];
        }
        int64_t curY = baseY;
        int64_t curDy = 0;
        for (int64_t a = 0; a < totalAct; ++a) {
            if (curY >= ovLo && curY < ovHi) {
                hitY[nLocalHits]  = curY;
                hitDy[nLocalHits] = static_cast<int32_t>(curDy);
                ++nLocalHits;
            }
            for (int32_t d = C - 1; d >= 0; --d) {
                if (++kIdx[d] < plan.d[d].count) {
                    curY  += stepY[d];
                    curDy += plan.d[d].dyStride;
                    break;
                }
                curY  -= (plan.d[d].count - 1) * stepY[d];
                curDy -= (plan.d[d].count - 1) * plan.d[d].dyStride;
                kIdx[d] = 0;
            }
        }
    }

    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID6);

    if (nLocalHits == 0) {
        VecDupZeroBytes(zeroUb, static_cast<uint32_t>(MinI64((ovHi - ovLo) * eB, ZCAP)));
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        BlastZeroBytesRaw(yGm, zeroUb, ovLo * eB, (ovHi - ovLo) * eB, ZCAP);
        return;
    }

    const int64_t chunkElems = (32768 / eB) & ~(blkElems - 1);
    int32_t ping = 0;
    bool act[2] = {false, false};
    event_t evM3V[2] = {EVENT_ID0, EVENT_ID1};
    event_t evSM3[2] = {EVENT_ID2, EVENT_ID3};

    for (int64_t cLo = ovLo; cLo < ovHi; cLo += chunkElems) {
        const int64_t cHi = MinI64(ovHi, cLo + chunkElems);
        const uint32_t cBytes = static_cast<uint32_t>((cHi - cLo) * eB);

        if (act[ping]) wait_flag(PIPE_MTE3, PIPE_V, evM3V[ping]);
        VecDupZeroBytes(outUb[ping], cBytes);
        set_flag(PIPE_V, PIPE_S, EVENT_ID4);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID4);

        for (int32_t h = 0; h < nLocalHits; ++h) {
            const int64_t yp = hitY[h];
            if (yp >= cLo && yp < cHi) {
                const int64_t dstI = yp - cLo;
                const int32_t srcI = hitDy[h];
                if (eB == 1)      outUb[ping][dstI] = dyUb[srcI];
                else if (eB == 2) reinterpret_cast<__ubuf__ uint16_t*>(outUb[ping])[dstI] = reinterpret_cast<__ubuf__ uint16_t*>(dyUb)[srcI];
                else if (eB == 4) reinterpret_cast<__ubuf__ uint32_t*>(outUb[ping])[dstI] = reinterpret_cast<__ubuf__ uint32_t*>(dyUb)[srcI];
                else              reinterpret_cast<__ubuf__ uint64_t*>(outUb[ping])[dstI] = reinterpret_cast<__ubuf__ uint64_t*>(dyUb)[srcI];
            }
        }

        set_flag(PIPE_S, PIPE_MTE3, evSM3[ping]);
        wait_flag(PIPE_S, PIPE_MTE3, evSM3[ping]);
        RawStore1D(yGm + cLo * eB, outUb[ping], cBytes);
        set_flag(PIPE_MTE3, PIPE_V, evM3V[ping]);
        act[ping] = true;
        ping ^= 1;
    }
    if (act[0]) wait_flag(PIPE_MTE3, PIPE_V, evM3V[0]);
    if (act[1]) wait_flag(PIPE_MTE3, PIPE_V, evM3V[1]);
}

// Helper: Vector Gather of `count` elements from `dyUb` -> `outUb` supporting 1B (u8<->f16), 2B, 4B, AND 8B!
//   Note: For 1B, `dyF16` and `outF16` are scratch f16 buffers (already having sentinel at `sentByte` in `dyF16`!).
__aicore__ inline void GenGatherChunk(
    __ubuf__ uint8_t* outRaw, __ubuf__ uint8_t* dyRaw,
    __ubuf__ half* outF16, __ubuf__ half* dyF16,
    __ubuf__ uint32_t* gIdx, int32_t eB, int32_t dyElems, int32_t outElems, bool dyAt32)
{
    if (eB == 1) {
        const int32_t dyF16Off = dyAt32 ? 16 : 0; // 32B = 16 halfs!
        VecU8ToF16(dyF16 + dyF16Off, dyRaw, dyElems);
        pipe_barrier(PIPE_V);
        VecGatherB16(reinterpret_cast<__ubuf__ uint16_t*>(outF16),
                     reinterpret_cast<__ubuf__ uint16_t*>(dyF16), gIdx, outElems);
        pipe_barrier(PIPE_V);
        VecF16ToU8(outRaw, outF16, outElems);
    } else if (eB == 2) {
        VecGatherB16(reinterpret_cast<__ubuf__ uint16_t*>(outRaw),
                     reinterpret_cast<__ubuf__ uint16_t*>(dyRaw), gIdx, outElems);
    } else if (eB == 4) {
        VecGatherB32(reinterpret_cast<__ubuf__ uint32_t*>(outRaw),
                     reinterpret_cast<__ubuf__ uint32_t*>(dyRaw), gIdx, outElems);
    } else {
        // 8B: 2*outElems u32 gathers
        VecGatherB32(reinterpret_cast<__ubuf__ uint32_t*>(outRaw),
                     reinterpret_cast<__ubuf__ uint32_t*>(dyRaw), gIdx, outElems * 2);
    }
}

// Engine G3: Collapsed 1D Strided / Reversed (1B / 2B / 4B / 8B, stepAbs up to 256!)
__aicore__ inline __attribute__((noinline)) bool GenTryRun1DStrided(
    __gm__ uint8_t* yGm, __gm__ uint8_t* dyGm, __ubuf__ uint8_t* ub,
    const SlicePlan& plan, int64_t blockIdx, int64_t blockNum)
{
    const int32_t eB = plan.elemBytes;
    const int64_t blkElems = MaxI64(1, 32 / eB);
    const DimParam& p0 = plan.d[0];
    const int64_t step = p0.step;
    const int64_t stepAbs = (step > 0) ? step : (-step);
    const int64_t maxTile = (eB == 2) ? 8192 : ((eB == 8) ? 2048 : 4096);

    const int64_t totalBlks = CeilDivI64(plan.totalNum, blkElems);
    const int64_t per = totalBlks / blockNum;
    const int64_t rem = totalBlks % blockNum;
    const int64_t sBlk = blockIdx * per + MinI64(blockIdx, rem);
    const int64_t cnt = per + (blockIdx < rem ? 1 : 0);
    const int64_t cStart = sBlk * blkElems;
    const int64_t cEnd   = MinI64(plan.totalNum, (sBlk + cnt) * blkElems);
    if (cStart >= cEnd) return true;

    const int64_t actLo = (step > 0) ? p0.start : (p0.start + (p0.count - 1) * step);
    const int64_t actHi = (step > 0) ? (p0.start + (p0.count - 1) * step + 1) : (p0.start + 1);
    const int64_t lo = MaxI64(cStart, actLo);
    const int64_t hi = MinI64(cEnd, actHi);

    auto* zeroUb = ub; // [0 .. 32768)
    if (lo > cStart || cEnd > hi || lo >= hi) {
        constexpr int64_t ZCAP = 32768;
        VecDupZeroBytes(zeroUb, static_cast<uint32_t>(MinI64((cEnd - cStart) * eB, ZCAP)));
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID7);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID7);
        if (lo >= hi) {
            BlastZeroBytesRaw(yGm, zeroUb, cStart * eB, (cEnd - cStart) * eB, ZCAP);
            return true;
        }
        if (lo > cStart) BlastZeroBytesRaw(yGm, zeroUb, cStart * eB, (lo - cStart) * eB, ZCAP);
        if (cEnd > hi)   BlastZeroBytesRaw(yGm, zeroUb, hi * eB, (cEnd - hi) * eB, ZCAP);
    }

    // Ultra-sparse 1D (stepAbs > 256 or period > maxTile): chunked 32KB UB zero + sparse scatter!
    const int64_t period = LcmI64(stepAbs, blkElems);
    if (stepAbs > 256 || period > maxTile) {
        auto* outUb = ub + 32832U; // 32 KB
        auto* dyUb  = ub + 65664U; // 32 KB
        const int64_t chElems = 32768 / eB;
        for (int64_t pos = lo; pos < hi; pos += chElems) {
            const int64_t n = MinI64(hi - pos, chElems);
            int64_t kLo = 0, kHi = 0;
            if (step > 0) {
                kLo = CeilDivSigned(pos - p0.start, step);
                kHi = CeilDivSigned(pos + n - p0.start, step);
            } else {
                kLo = CeilDivSigned(p0.start - (pos + n) + 1, stepAbs);
                const int64_t tt = p0.start - pos;
                kHi = (tt < 0) ? 0 : (tt / stepAbs + 1);
            }
            if (kLo < 0) kLo = 0;
            if (kHi > p0.count) kHi = p0.count;
            const int64_t m = kHi - kLo;
            if (m <= 0) {
                VecDupZeroBytes(outUb, static_cast<uint32_t>(n * eB));
                set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                RawStore1D(yGm + pos * eB, outUb, static_cast<uint32_t>(n * eB));
                set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
                wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
                continue;
            }
            RawLoad1D(dyUb, dyGm + kLo * eB, static_cast<uint32_t>(m * eB));
            set_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
            VecDupZeroBytes(outUb, static_cast<uint32_t>(n * eB));
            set_flag(PIPE_V, PIPE_S, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
            wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
            for (int64_t j = 0; j < m; ++j) {
                const int64_t dstI = (p0.start + (kLo + j) * step) - pos;
                if (dstI >= 0 && dstI < n) {
                    if (eB == 1)      outUb[dstI] = dyUb[j];
                    else if (eB == 2) reinterpret_cast<__ubuf__ uint16_t*>(outUb)[dstI] = reinterpret_cast<__ubuf__ uint16_t*>(dyUb)[j];
                    else if (eB == 4) reinterpret_cast<__ubuf__ uint32_t*>(outUb)[dstI] = reinterpret_cast<__ubuf__ uint32_t*>(dyUb)[j];
                    else              reinterpret_cast<__ubuf__ uint64_t*>(outUb)[dstI] = reinterpret_cast<__ubuf__ uint64_t*>(dyUb)[j];
                }
            }
            set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
            set_flag(PIPE_S, PIPE_MTE2, EVENT_ID1);
            wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
            RawStore1D(yGm + pos * eB, outUb, static_cast<uint32_t>(n * eB));
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID1);
        }
        return true;
    }

    // UB layout (disjoint for 1B and 2B/4B/8B, all <= 165 KiB!)
    __ubuf__ uint8_t* dyUb[2];
    __ubuf__ uint8_t* outUb[2];
    __ubuf__ half* dyF16[2]  = {nullptr, nullptr};
    __ubuf__ half* outF16[2] = {nullptr, nullptr};
    __ubuf__ uint32_t* gIdx  = nullptr;

    if (eB == 1) {
        dyUb[0]   = ub + 32832U;  dyUb[1]   = ub + 37248U;
        dyF16[0]  = reinterpret_cast<__ubuf__ half*>(ub + 41664U);
        dyF16[1]  = reinterpret_cast<__ubuf__ half*>(ub + 50432U);
        outF16[0] = reinterpret_cast<__ubuf__ half*>(ub + 59200U);
        outF16[1] = reinterpret_cast<__ubuf__ half*>(ub + 67968U);
        outUb[0]  = ub + 76736U;  outUb[1]  = ub + 81152U;
        gIdx      = reinterpret_cast<__ubuf__ uint32_t*>(ub + 85568U);
        VecDupI32(reinterpret_cast<__ubuf__ int32_t*>(dyF16[0]), 0, 8);
        VecDupI32(reinterpret_cast<__ubuf__ int32_t*>(dyF16[1]), 0, 8);
    } else {
        dyUb[0]   = ub + 32832U;  dyUb[1]   = ub + 49792U;
        outUb[0]  = ub + 66752U;  outUb[1]  = ub + 83712U;
        gIdx      = reinterpret_cast<__ubuf__ uint32_t*>(ub + 100672U);
        VecDupI32(reinterpret_cast<__ubuf__ int32_t*>(dyUb[0]), 0, 8);
        VecDupI32(reinterpret_cast<__ubuf__ int32_t*>(dyUb[1]), 0, 8);
    }
    pipe_barrier(PIPE_V);

    const int64_t TILE = (maxTile / period) * period;
    const int64_t hitsPerTile = TILE / stepAbs;
    const int64_t actLen = hi - lo;
    const int64_t kFirst = (step > 0) ? CeilDivSigned(lo - p0.start, step) : ((p0.start - lo) / stepAbs);
    const int64_t phase  = (p0.start + kFirst * step) - lo;
    const int64_t nFull  = actLen / TILE;

    const int32_t gEB = (eB == 1) ? 2 : eB;
    const int32_t dyOffB = (eB == 1) ? 0 : 32; // For 1B, dyRaw loads at offset 0 and vconv puts it at dyF16+16 (32B)!

    if (nFull > 0) {
        // Build full-tile gIdx ONCE with zero-sentinel at byte 0 and data starting at byte 32!
        if (eB == 8) {
            const int64_t stT = (step > 0) ? phase : (phase + (hitsPerTile - 1) * stepAbs);
            Build1DGatherRow8B(gIdx, TILE, stT, step, hitsPerTile, 1, 32U, 0U, false);
        } else {
            const int64_t stT = (step > 0) ? phase : (phase + (hitsPerTile - 1) * stepAbs);
            Build1DGatherRowVec(gIdx, TILE, stT, step, hitsPerTile, 1, gEB, 32U, 0U, false, false);
        }

        event_t evM2V[2]  = {EVENT_ID0, EVENT_ID1};
        event_t evVM3[2]  = {EVENT_ID2, EVENT_ID3};
        event_t evVM2[2]  = {EVENT_ID4, EVENT_ID5};
        event_t evM3V[2]  = {EVENT_ID6, EVENT_ID7};
        bool act[2] = {false, false};
        const uint32_t dyChunkB  = static_cast<uint32_t>(hitsPerTile * eB);
        const uint32_t outChunkB = static_cast<uint32_t>(TILE * eB);

        const int64_t src0 = (step > 0) ? kFirst : (kFirst - hitsPerTile + 1);
        RawLoad1D(dyUb[0] + dyOffB, dyGm + src0 * eB, dyChunkB);
        set_flag(PIPE_MTE2, PIPE_V, evM2V[0]);

        int32_t ping = 0;
        for (int64_t t = 0; t < nFull; ++t) {
            const int32_t np = ping ^ 1;
            if (t + 1 < nFull) {
                if (act[np]) wait_flag(PIPE_V, PIPE_MTE2, evVM2[np]);
                const int64_t nt = t + 1;
                const int64_t srcN = (step > 0) ? (kFirst + nt * hitsPerTile) : (kFirst - (nt + 1) * hitsPerTile + 1);
                RawLoad1D(dyUb[np] + dyOffB, dyGm + srcN * eB, dyChunkB);
                set_flag(PIPE_MTE2, PIPE_V, evM2V[np]);
            }
            wait_flag(PIPE_MTE2, PIPE_V, evM2V[ping]);
            if (act[ping]) wait_flag(PIPE_MTE3, PIPE_V, evM3V[ping]);
            GenGatherChunk(outUb[ping], dyUb[ping], outF16[ping], dyF16[ping],
                           gIdx, eB, static_cast<int32_t>(hitsPerTile), static_cast<int32_t>(TILE), true);
            set_flag(PIPE_V, PIPE_MTE2, evVM2[ping]);
            set_flag(PIPE_V, PIPE_MTE3, evVM3[ping]);
            wait_flag(PIPE_V, PIPE_MTE3, evVM3[ping]);
            RawStore1D(yGm + (lo + t * TILE) * eB, outUb[ping], outChunkB);
            set_flag(PIPE_MTE3, PIPE_V, evM3V[ping]);
            act[ping] = true;
            ping = np;
        }
        for (int32_t p = 0; p < 2; ++p) {
            if (act[p]) {
                wait_flag(PIPE_V, PIPE_MTE2, evVM2[p]);
                wait_flag(PIPE_MTE3, PIPE_V, evM3V[p]);
            }
        }
    }

    const int64_t tailPos = lo + nFull * TILE;
    const int64_t tailLen = hi - tailPos;
    if (tailLen > 0) {
        int64_t kLoT = 0, kHiT = 0;
        if (step > 0) {
            kLoT = CeilDivSigned(tailPos - p0.start, step);
            kHiT = CeilDivSigned(hi - p0.start, step);
        } else {
            kLoT = CeilDivSigned(p0.start - hi + 1, stepAbs);
            const int64_t tt = p0.start - tailPos;
            kHiT = (tt < 0) ? 0 : (tt / stepAbs + 1);
        }
        if (kLoT < 0) kLoT = 0;
        if (kHiT > p0.count) kHiT = p0.count;
        const int64_t dyCnt = kHiT - kLoT;
        if (dyCnt > 0) {
            RawLoad1D(dyUb[0] + dyOffB, dyGm + kLoT * eB, static_cast<uint32_t>(dyCnt * eB));
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            if (eB == 8) {
                Build1DGatherRow8B(gIdx, tailLen, (p0.start + kLoT * step) - tailPos, step, dyCnt, 1, 32U, 0U, false);
            } else {
                Build1DGatherRowVec(gIdx, tailLen, (p0.start + kLoT * step) - tailPos, step, dyCnt, 1, gEB, 32U, 0U, false, false);
            }
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    pipe_barrier(PIPE_V);
            GenGatherChunk(outUb[0], dyUb[0], outF16[0], dyF16[0],
                           gIdx, eB, static_cast<int32_t>(dyCnt), static_cast<int32_t>(tailLen), true);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            RawStore1D(yGm + tailPos * eB, outUb[0], static_cast<uint32_t>(tailLen * eB));
        } else {
            VecDupZeroBytes(outUb[0], static_cast<uint32_t>(tailLen * eB));
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            RawStore1D(yGm + tailPos * eB, outUb[0], static_cast<uint32_t>(tailLen * eB));
        }
    }
    return true;
}

__aicore__ inline void Build2DPlane0Gather(
    __ubuf__ uint32_t* gIdx, __ubuf__ uint32_t* rowTpl,
    const DimParam& pH, const DimParam& pW, int32_t eB, int32_t gEB, int64_t outWU, uint32_t sentB)
{
    const int64_t outW = pW.outDim;
    auto* gI = reinterpret_cast<__ubuf__ int32_t*>(gIdx);
    auto* rtI = reinterpret_cast<__ubuf__ int32_t*>(rowTpl);
    if ((outWU & 7) == 0 && pH.count >= 2) {
        if (eB == 8) Build1DGatherRow8B(rowTpl, outW, pW.start, pW.step, pW.count, 1, 0U, sentB, false);
        else         Build1DGatherRowVec(rowTpl, outW, pW.start, pW.step, pW.count, 1, gEB, 0U, sentB, false, false);
        for (int64_t kh = 0; kh < pH.count; ++kh) {
            const int64_t r = pH.start + kh * pH.step;
            VecAddsI32(gI + r * outWU, rtI, static_cast<int32_t>(kh * pW.count * gEB), static_cast<int32_t>(outWU));
        }
        pipe_barrier(PIPE_V);
    } else {
        set_flag(PIPE_V, PIPE_S, EVENT_ID7);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID7);
        for (int64_t kh = 0; kh < pH.count; ++kh) {
            const int64_t rOff = (pH.start + kh * pH.step) * outW;
            const int64_t dOff = kh * pW.count;
            for (int64_t kw = 0; kw < pW.count; ++kw) {
                const int64_t pos = rOff + pW.start + kw * pW.step;
                const uint32_t off = static_cast<uint32_t>((dOff + kw) * gEB);
                if (eB == 8) { gIdx[2 * pos] = off; gIdx[2 * pos + 1] = off + 4U; }
                else         { gIdx[pos] = off; }
            }
        }
        set_flag(PIPE_S, PIPE_V, EVENT_ID7);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID7);
    }
}

// Engine G4b-1: 2D-Plane Double-Buffered Gather (supports 1B/2B/4B/8B + partial outer C==3 step==1!)
__aicore__ inline __attribute__((noinline)) bool GenTryRun2DPlaneGather(
    __gm__ uint8_t* yGm, __gm__ uint8_t* dyGm, __ubuf__ uint8_t* ub,
    const SlicePlan& plan, int64_t blockIdx, int64_t blockNum)
{
    const int32_t C = plan.cRank;
    if (C < 3) return false;
    const int32_t eB = plan.elemBytes;
    const int64_t maxTile = (eB == 2) ? 8192 : ((eB == 8) ? 2048 : 4096);
    const DimParam& pH = plan.d[C - 2];
    const DimParam& pW = plan.d[C - 1];
    const int64_t outH = pH.outDim;
    const int64_t outW = pW.outDim;
    const int64_t planeOut = outH * outW;
    const int64_t planeDy  = pH.count * pW.count;
    if (planeOut > maxTile || planeDy > maxTile || pH.dyStride != pW.count) return false;

    int64_t totalPlanes = 1;
    for (int32_t d = 0; d < C - 2; ++d) totalPlanes *= plan.d[d].outDim;
    if (totalPlanes < 2) return false;

    const int64_t blkElems = MaxI64(1, 32 / eB);
    const int64_t pGran = blkElems / GcdI64(planeOut, blkElems);
    const int64_t totalGrps = CeilDivI64(totalPlanes, pGran);
    if (totalGrps < blockNum && totalPlanes < blockNum) return false;

    const int64_t gPer = totalGrps / blockNum;
    const int64_t gRem = totalGrps % blockNum;
    const int64_t gStart = blockIdx * gPer + MinI64(blockIdx, gRem);
    const int64_t gCnt = gPer + (blockIdx < gRem ? 1 : 0);
    const int64_t pStart = gStart * pGran;
    const int64_t pEnd   = MinI64(totalPlanes, (gStart + gCnt) * pGran);
    if (pStart >= pEnd) return true;

    const bool outerStep1 = (C == 3) && (plan.d[0].step == 1) && (plan.d[0].dyStride == planeDy);

    __ubuf__ uint8_t* zeroUb = ub;
    __ubuf__ uint8_t* dyUb[2];
    __ubuf__ uint8_t* outUb[2];
    __ubuf__ half* dyF16[2]  = {nullptr, nullptr};
    __ubuf__ half* outF16[2] = {nullptr, nullptr};
    __ubuf__ uint32_t* gIdx  = nullptr;
    __ubuf__ uint32_t* rowTpl = nullptr;

    if (eB == 1) {
        dyUb[0]   = ub + 32832U;  dyUb[1]   = ub + 37248U;
        dyF16[0]  = reinterpret_cast<__ubuf__ half*>(ub + 41664U);
        dyF16[1]  = reinterpret_cast<__ubuf__ half*>(ub + 50432U);
        outF16[0] = reinterpret_cast<__ubuf__ half*>(ub + 59200U);
        outF16[1] = reinterpret_cast<__ubuf__ half*>(ub + 67968U);
        outUb[0]  = ub + 76736U;  outUb[1]  = ub + 81152U;
        gIdx      = reinterpret_cast<__ubuf__ uint32_t*>(ub + 85568U);
        rowTpl    = reinterpret_cast<__ubuf__ uint32_t*>(ub + 102528U);
    } else {
        dyUb[0]   = ub + 32832U;  dyUb[1]   = ub + 49792U;
        outUb[0]  = ub + 66752U;  outUb[1]  = ub + 83712U;
        gIdx      = reinterpret_cast<__ubuf__ uint32_t*>(ub + 100672U);
        rowTpl    = reinterpret_cast<__ubuf__ uint32_t*>(ub + 134016U);
    }

    const int32_t gEB = (eB == 1) ? 2 : eB;
    const int64_t u32PerElem = (eB == 8) ? 2 : 1;
    const int64_t planeOutU = planeOut * u32PerElem;
    const int64_t outWU = outW * u32PerElem;

    event_t evM2V[2]  = {EVENT_ID0, EVENT_ID1};
    event_t evVM3[2]  = {EVENT_ID2, EVENT_ID3};
    event_t evVM2[2]  = {EVENT_ID4, EVENT_ID5};
    event_t evM3V[2]  = {EVENT_ID6, EVENT_ID7};
    bool act[2] = {false, false};

    if (outerStep1) {
        const int64_t actLo = plan.d[0].start;
        const int64_t actHi = plan.d[0].start + plan.d[0].count;
        const int64_t loP = MaxI64(pStart, actLo);
        const int64_t hiP = MinI64(pEnd, actHi);
        if (loP > pStart || pEnd > hiP || loP >= hiP) {
            VecDupZeroBytes(zeroUb, static_cast<uint32_t>(MinI64((pEnd - pStart) * planeOut * eB, 32768)));
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID7);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID7);
            if (loP >= hiP) {
                BlastZeroBytesRaw(yGm, zeroUb, pStart * planeOut * eB, (pEnd - pStart) * planeOut * eB, 32768);
                return true;
            }
            if (loP > pStart) BlastZeroBytesRaw(yGm, zeroUb, pStart * planeOut * eB, (loP - pStart) * planeOut * eB, 32768);
            if (pEnd > hiP)   BlastZeroBytesRaw(yGm, zeroUb, hiP * planeOut * eB, (pEnd - hiP) * planeOut * eB, 32768);
        }

        const int64_t K = MinI64(hiP - loP, MinI64(maxTile / planeOut, maxTile / MaxI64(1, planeDy)));
        const uint32_t highSent = AlignUpU32(static_cast<uint32_t>(K * planeDy * gEB), 32U);
        if (eB == 1) {
            VecDupI32(reinterpret_cast<__ubuf__ int32_t*>(reinterpret_cast<__ubuf__ uint8_t*>(dyF16[0]) + highSent), 0, 8);
            VecDupI32(reinterpret_cast<__ubuf__ int32_t*>(reinterpret_cast<__ubuf__ uint8_t*>(dyF16[1]) + highSent), 0, 8);
        } else {
            VecDupI32(reinterpret_cast<__ubuf__ int32_t*>(dyUb[0] + highSent), 0, 8);
            VecDupI32(reinterpret_cast<__ubuf__ int32_t*>(dyUb[1] + highSent), 0, 8);
        }
        const int32_t gTotAl = AlignUpI32(static_cast<int32_t>(K * planeOutU), 16);
        auto* gI = reinterpret_cast<__ubuf__ int32_t*>(gIdx);
        VecDupI32(gI, static_cast<int32_t>(highSent), gTotAl);
        pipe_barrier(PIPE_V);

        if (K == 1 || (planeOutU & 7) == 0) {
            Build2DPlane0Gather(gIdx, rowTpl, pH, pW, eB, gEB, outWU, highSent);
            for (int64_t st = 1; st < K; st <<= 1) {
                const int64_t vCnt = MinI64(st, K - st) * planeOutU;
                VecAddsI32(gI + st * planeOutU, gI, static_cast<int32_t>(st * planeDy * gEB), static_cast<int32_t>(vCnt));
                pipe_barrier(PIPE_V);
            }
            VecMinsI32(gI, gI, static_cast<int32_t>(highSent), gTotAl);
            pipe_barrier(PIPE_V);
        } else {
            const int64_t pAl = 8 / GcdI64(planeOutU, 8);
            const int64_t seedK = MinI64(K, pAl);
            set_flag(PIPE_V, PIPE_S, EVENT_ID7);
            wait_flag(PIPE_V, PIPE_S, EVENT_ID7);
            for (int64_t kp = 0; kp < seedK; ++kp) {
                const int64_t pOff = kp * planeOut;
                const uint32_t dAdd = static_cast<uint32_t>(kp * planeDy * gEB);
                for (int64_t kh = 0; kh < pH.count; ++kh) {
                    const int64_t rOff = pOff + (pH.start + kh * pH.step) * outW;
                    const uint32_t dOff = dAdd + static_cast<uint32_t>(kh * pW.count * gEB);
                    for (int64_t kw = 0; kw < pW.count; ++kw) {
                        const int64_t pos = rOff + pW.start + kw * pW.step;
                        const uint32_t off = dOff + static_cast<uint32_t>(kw * gEB);
                        if (eB == 8) { gIdx[2 * pos] = off; gIdx[2 * pos + 1] = off + 4U; }
                        else         { gIdx[pos] = off; }
                    }
                }
            }
            set_flag(PIPE_S, PIPE_V, EVENT_ID7);
            wait_flag(PIPE_S, PIPE_V, EVENT_ID7);
            for (int64_t st = seedK; st < K; st <<= 1) {
                const int64_t vCnt = MinI64(st, K - st) * planeOutU;
                VecAddsI32(gI + st * planeOutU, gI, static_cast<int32_t>(st * planeDy * gEB), static_cast<int32_t>(vCnt));
                pipe_barrier(PIPE_V);
            }
            VecMinsI32(gI, gI, static_cast<int32_t>(highSent), gTotAl);
            pipe_barrier(PIPE_V);
        }

        const int64_t curK0 = MinI64(K, hiP - loP);
        RawLoad1D(dyUb[0], dyGm + (loP - actLo) * planeDy * eB, static_cast<uint32_t>(curK0 * planeDy * eB));
        set_flag(PIPE_MTE2, PIPE_V, evM2V[0]);
        int32_t ping = 0;
        for (int64_t curP = loP; curP < hiP; curP += K) {
            const int64_t curK = MinI64(K, hiP - curP);
            const int64_t nextP = curP + curK;
            const int32_t np = ping ^ 1;
            if (nextP < hiP) {
                const int64_t nextK = MinI64(K, hiP - nextP);
                if (act[np]) wait_flag(PIPE_V, PIPE_MTE2, evVM2[np]);
                RawLoad1D(dyUb[np], dyGm + (nextP - actLo) * planeDy * eB, static_cast<uint32_t>(nextK * planeDy * eB));
                set_flag(PIPE_MTE2, PIPE_V, evM2V[np]);
            }
            wait_flag(PIPE_MTE2, PIPE_V, evM2V[ping]);
            if (act[ping]) wait_flag(PIPE_MTE3, PIPE_V, evM3V[ping]);
            GenGatherChunk(outUb[ping], dyUb[ping], outF16[ping], dyF16[ping],
                           gIdx, eB, static_cast<int32_t>(curK * planeDy), static_cast<int32_t>(curK * planeOut), false);
            set_flag(PIPE_V, PIPE_MTE2, evVM2[ping]);
            set_flag(PIPE_V, PIPE_MTE3, evVM3[ping]);
            wait_flag(PIPE_V, PIPE_MTE3, evVM3[ping]);
            RawStore1D(yGm + curP * planeOut * eB, outUb[ping], static_cast<uint32_t>(curK * planeOut * eB));
            set_flag(PIPE_MTE3, PIPE_V, evM3V[ping]);
            act[ping] = true;
            ping = np;
        }
        for (int32_t p = 0; p < 2; ++p) {
            if (act[p]) {
                wait_flag(PIPE_V, PIPE_MTE2, evVM2[p]);
                wait_flag(PIPE_MTE3, PIPE_V, evM3V[p]);
            }
        }
        return true;
    }

    // General outer C >= 3
    const uint32_t highSent = AlignUpU32(static_cast<uint32_t>(planeDy * gEB), 32U);
    if (eB == 1) {
        VecDupI32(reinterpret_cast<__ubuf__ int32_t*>(reinterpret_cast<__ubuf__ uint8_t*>(dyF16[0]) + highSent), 0, 8);
        VecDupI32(reinterpret_cast<__ubuf__ int32_t*>(reinterpret_cast<__ubuf__ uint8_t*>(dyF16[1]) + highSent), 0, 8);
    } else {
        VecDupI32(reinterpret_cast<__ubuf__ int32_t*>(dyUb[0] + highSent), 0, 8);
        VecDupI32(reinterpret_cast<__ubuf__ int32_t*>(dyUb[1] + highSent), 0, 8);
    }
    VecDupZeroBytes(zeroUb, static_cast<uint32_t>(MinI64((pEnd - pStart) * planeOut * eB, 32768)));
    const int32_t gTotAl = AlignUpI32(static_cast<int32_t>(planeOutU), 16);
    auto* gI = reinterpret_cast<__ubuf__ int32_t*>(gIdx);
    VecDupI32(gI, static_cast<int32_t>(highSent), gTotAl);
    pipe_barrier(PIPE_V);
    Build2DPlane0Gather(gIdx, rowTpl, pH, pW, eB, gEB, outWU, highSent);
    VecMinsI32(gI, gI, static_cast<int32_t>(highSent), gTotAl);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID7);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID7);

    int32_t ping = 0;
    int64_t zStart = -1, zEnd = -1;
    const int64_t planeOutB = planeOut * eB;
    const uint32_t planeDyBU  = static_cast<uint32_t>(planeDy * eB);
    const uint32_t planeOutBU = static_cast<uint32_t>(planeOutB);
    for (int64_t curP = pStart; curP < pEnd; ++curP) {
        int64_t dyBase = 0;
        if (!EvalOuterRow(plan, C - 2, curP, dyBase)) {
            if (zStart < 0) zStart = curP;
            zEnd = curP + 1;
            continue;
        }
        if (zStart >= 0) {
            BlastZeroBytesRaw(yGm, zeroUb, zStart * planeOutB, (zEnd - zStart) * planeOutB, 32768);
            zStart = -1;
        }
        if (act[ping]) {
            wait_flag(PIPE_V, PIPE_MTE2, evVM2[ping]);
            wait_flag(PIPE_MTE3, PIPE_V, evM3V[ping]);
        }
        RawLoad1D(dyUb[ping], dyGm + dyBase * eB, planeDyBU);
        set_flag(PIPE_MTE2, PIPE_V, evM2V[ping]);
        wait_flag(PIPE_MTE2, PIPE_V, evM2V[ping]);
        GenGatherChunk(outUb[ping], dyUb[ping], outF16[ping], dyF16[ping],
                       gIdx, eB, static_cast<int32_t>(planeDy), static_cast<int32_t>(planeOut), false);
        set_flag(PIPE_V, PIPE_MTE2, evVM2[ping]);
        set_flag(PIPE_V, PIPE_MTE3, evVM3[ping]);
        wait_flag(PIPE_V, PIPE_MTE3, evVM3[ping]);
        RawStore1D(yGm + curP * planeOutB, outUb[ping], planeOutBU);
        set_flag(PIPE_MTE3, PIPE_V, evM3V[ping]);
        act[ping] = true;
        ping ^= 1;
    }
    if (zStart >= 0) BlastZeroBytesRaw(yGm, zeroUb, zStart * planeOutB, (zEnd - zStart) * planeOutB, 32768);
    for (int32_t p = 0; p < 2; ++p) {
        if (act[p]) {
            wait_flag(PIPE_V, PIPE_MTE2, evVM2[p]);
            wait_flag(PIPE_MTE3, PIPE_V, evM3V[p]);
        }
    }
    return true;
}

// Helpers for GenTryRunMultiRowGather (keeps .text lean so 16-40 core L1I stays compact!)
__aicore__ inline __attribute__((noinline)) void GenBuildPlaneSuperGIdx(
    __ubuf__ uint32_t* gIdx, __ubuf__ uint8_t* dyUb0, __ubuf__ uint8_t* dyUb1,
    __ubuf__ half* dyF16_0, __ubuf__ half* dyF16_1,
    const DimParam& pW, int32_t eB, int32_t gEB,
    int64_t outW, int64_t outWU, int64_t dyW,
    int64_t stR, int64_t stRAbs, int64_t superOutU, int64_t nS, int64_t phaseR = 0)
{
    const uint32_t sent = AlignUpU32(static_cast<uint32_t>(nS * dyW * gEB), 32U);
    if (eB == 1) {
        VecDupI32(reinterpret_cast<__ubuf__ int32_t*>(reinterpret_cast<__ubuf__ uint8_t*>(dyF16_0) + sent), 0, 8);
        VecDupI32(reinterpret_cast<__ubuf__ int32_t*>(reinterpret_cast<__ubuf__ uint8_t*>(dyF16_1) + sent), 0, 8);
    } else {
        VecDupI32(reinterpret_cast<__ubuf__ int32_t*>(dyUb0 + sent), 0, 8);
        VecDupI32(reinterpret_cast<__ubuf__ int32_t*>(dyUb1 + sent), 0, 8);
    }
    const int32_t gAl = AlignUpI32(static_cast<int32_t>(nS * superOutU), 16);
    auto* gI = reinterpret_cast<__ubuf__ int32_t*>(gIdx);
    const int32_t sentWork = 0x30000000;
    VecDupI32(gI, sentWork, gAl);
    pipe_barrier(PIPE_V);
    const int64_t dyOff0  = (stR > 0) ? 0 : ((nS - 1) * dyW * gEB);
    const int32_t dyStepS = static_cast<int32_t>((stR > 0) ? (dyW * gEB) : (-(dyW * gEB)));
    if ((outWU & 7) == 0) {
        if (eB == 8) Build1DGatherRow8B(gIdx + phaseR * outWU, outW, pW.start, pW.step, pW.count, 1, static_cast<uint32_t>(dyOff0), static_cast<uint32_t>(sentWork), true);
        else         Build1DGatherRowVec(gIdx + phaseR * outWU, outW, pW.start, pW.step, pW.count, 1, gEB, static_cast<uint32_t>(dyOff0), static_cast<uint32_t>(sentWork), true, false);
        for (int64_t st = 1; st < nS; st <<= 1) {
            const int64_t vCnt = MinI64(st, nS - st) * superOutU;
            VecAddsI32(gI + st * superOutU, gI, static_cast<int32_t>(st) * dyStepS, static_cast<int32_t>(vCnt));
            pipe_barrier(PIPE_V);
        }
    } else {
        const int64_t sAl = 8 / GcdI64(superOutU, 8);
        const int64_t seedS = MinI64(nS, sAl);
        set_flag(PIPE_V, PIPE_S, EVENT_ID7);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID7);
        for (int64_t s = 0; s < seedS; ++s) {
            const int64_t rOff = (s * stRAbs + phaseR) * outW;
            const uint32_t dOff = static_cast<uint32_t>(dyOff0 + s * dyStepS);
            for (int64_t kw = 0; kw < pW.count; ++kw) {
                const int64_t pos = rOff + pW.start + kw * pW.step;
                const uint32_t off = dOff + static_cast<uint32_t>(kw * gEB);
                if (eB == 8) { gIdx[2 * pos] = off; gIdx[2 * pos + 1] = off + 4U; }
                else         { gIdx[pos] = off; }
            }
        }
        set_flag(PIPE_S, PIPE_V, EVENT_ID7);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID7);
        for (int64_t st = seedS; st < nS; st <<= 1) {
            const int64_t vCnt = MinI64(st, nS - st) * superOutU;
            VecAddsI32(gI + st * superOutU, gI, static_cast<int32_t>(st) * dyStepS, static_cast<int32_t>(vCnt));
            pipe_barrier(PIPE_V);
        }
    }
    VecMinsI32(gI, gI, static_cast<int32_t>(sent), gAl);
    pipe_barrier(PIPE_V);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID7);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID7);
}

__aicore__ inline __attribute__((noinline)) void GenFlushZeroRows(
    __gm__ uint8_t* yGm, __ubuf__ uint8_t* zeroUb, int64_t outWB, int64_t& zLo, int64_t& zHi)
{
    if (zLo >= 0) {
        BlastZeroBytesRaw(yGm, zeroUb, zLo * outWB, (zHi - zLo) * outWB, 32768);
        zLo = -1;
    }
}

__aicore__ inline __attribute__((noinline)) void GenAddZeroRows(
    __gm__ uint8_t* yGm, __ubuf__ uint8_t* zeroUb, int64_t outWB, int64_t& zLo, int64_t& zHi,
    int64_t za, int64_t zb)
{
    if (za >= zb) return;
    if (zLo < 0) { zLo = za; zHi = zb; }
    else if (za == zHi) { zHi = zb; }
    else { BlastZeroBytesRaw(yGm, zeroUb, zLo * outWB, (zHi - zLo) * outWB, 32768); zLo = za; zHi = zb; }
}

// Engine G4b-2: Multi-Row / Super-Row Double-Buffered Gather!
//   Supports 1B/2B/4B/8B + partial outer step==1 + positive & negative outer step [1..64] + C>=3 planes + unaligned outW!
__aicore__ inline __attribute__((noinline)) bool GenTryRunMultiRowGather(
    __gm__ uint8_t* yGm, __gm__ uint8_t* dyGm, __ubuf__ uint8_t* ub,
    const SlicePlan& plan, int64_t blockIdx, int64_t blockNum)
{
    const int32_t C = plan.cRank;
    const int32_t eB = plan.elemBytes;
    const int64_t maxTile = (eB == 2) ? 8192 : ((eB == 8) ? 2048 : 4096);
    const DimParam& pW = plan.d[C - 1];
    const int64_t outW = pW.outDim;
    const int64_t dyW  = pW.count;
    if (outW > maxTile || dyW > maxTile) return false;
    if (pW.step == 1 && pW.count == outW && outW * eB >= 1024 && ((outW * eB) & 31) == 0) return false;

    int64_t totalRows = 1;
    for (int32_t d = 0; d < C - 1; ++d) totalRows *= plan.d[d].outDim;
    if (totalRows < 2) return false;

    const int64_t blkElems = MaxI64(1, 32 / eB);
    const int64_t rGran = blkElems / GcdI64(outW, blkElems);
    const int64_t totalGrps = CeilDivI64(totalRows, rGran);
    if (totalGrps < 1) return false;

    const int64_t gPer = totalGrps / blockNum;
    const int64_t gRem = totalGrps % blockNum;
    const int64_t gStart = blockIdx * gPer + MinI64(blockIdx, gRem);
    const int64_t gCnt = gPer + (blockIdx < gRem ? 1 : 0);
    const int64_t rStart = gStart * rGran;
    const int64_t rEnd   = MinI64(totalRows, (gStart + gCnt) * rGran);
    if (rStart >= rEnd) return true;

    __ubuf__ uint8_t* zeroUb = ub;
    __ubuf__ uint8_t* dyUb[2];
    __ubuf__ uint8_t* outUb[2];
    __ubuf__ half* dyF16[2]  = {nullptr, nullptr};
    __ubuf__ half* outF16[2] = {nullptr, nullptr};
    __ubuf__ uint32_t* gIdx  = nullptr;

    if (eB == 1) {
        dyUb[0]   = ub + 32832U;  dyUb[1]   = ub + 37248U;
        dyF16[0]  = reinterpret_cast<__ubuf__ half*>(ub + 41664U);
        dyF16[1]  = reinterpret_cast<__ubuf__ half*>(ub + 50432U);
        outF16[0] = reinterpret_cast<__ubuf__ half*>(ub + 59200U);
        outF16[1] = reinterpret_cast<__ubuf__ half*>(ub + 67968U);
        outUb[0]  = ub + 76736U;  outUb[1]  = ub + 81152U;
        gIdx      = reinterpret_cast<__ubuf__ uint32_t*>(ub + 85568U);
    } else {
        dyUb[0]   = ub + 32832U;  dyUb[1]   = ub + 49792U;
        outUb[0]  = ub + 66752U;  outUb[1]  = ub + 83712U;
        gIdx      = reinterpret_cast<__ubuf__ uint32_t*>(ub + 100672U);
    }

    const int32_t gEB = (eB == 1) ? 2 : eB;
    const int64_t u32PerElem = (eB == 8) ? 2 : 1;
    const int64_t outWU = outW * u32PerElem;

    const bool rowsStep1 = (C == 2) && (plan.d[0].step == 1) && (plan.d[0].dyStride == dyW);
    const int64_t st0Abs = (C == 2) ? ((plan.d[0].step > 0) ? plan.d[0].step : (-plan.d[0].step)) : 0;
    const bool superRow2D = (!rowsStep1) && (C == 2) && (st0Abs >= 1) && (st0Abs <= 64) &&
                            (plan.d[0].dyStride == dyW) && (st0Abs * outW <= maxTile);

    event_t evM2V[2]  = {EVENT_ID0, EVENT_ID1};
    event_t evVM3[2]  = {EVENT_ID2, EVENT_ID3};
    event_t evVM2[2]  = {EVENT_ID4, EVENT_ID5};
    event_t evM3V[2]  = {EVENT_ID6, EVENT_ID7};
    bool act[2] = {false, false};

    // Sub-case A: C==2, d[0].step == 1 (ANY start/count! Handles S04, C02, C03, L04, F03!)
    if (rowsStep1) {
        const int64_t actLoR = plan.d[0].start;
        const int64_t actHiR = plan.d[0].start + plan.d[0].count;
        const int64_t loR = MaxI64(rStart, actLoR);
        const int64_t hiR = MinI64(rEnd, actHiR);
        if (loR > rStart || rEnd > hiR || loR >= hiR) {
            VecDupZeroBytes(zeroUb, static_cast<uint32_t>(MinI64((rEnd - rStart) * outW * eB, 32768)));
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID7);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID7);
            if (loR >= hiR) {
                BlastZeroBytesRaw(yGm, zeroUb, rStart * outW * eB, (rEnd - rStart) * outW * eB, 32768);
                return true;
            }
            if (loR > rStart) BlastZeroBytesRaw(yGm, zeroUb, rStart * outW * eB, (loR - rStart) * outW * eB, 32768);
            if (rEnd > hiR)   BlastZeroBytesRaw(yGm, zeroUb, hiR * outW * eB, (rEnd - hiR) * outW * eB, 32768);
        }

        const int64_t R = MinI64(hiR - loR, MinI64(maxTile / outW, maxTile / MaxI64(1, dyW)));
        const uint32_t highSent = AlignUpU32(static_cast<uint32_t>(R * dyW * gEB), 32U);
        if (eB == 1) {
            VecDupI32(reinterpret_cast<__ubuf__ int32_t*>(reinterpret_cast<__ubuf__ uint8_t*>(dyF16[0]) + highSent), 0, 8);
            VecDupI32(reinterpret_cast<__ubuf__ int32_t*>(reinterpret_cast<__ubuf__ uint8_t*>(dyF16[1]) + highSent), 0, 8);
        } else {
            VecDupI32(reinterpret_cast<__ubuf__ int32_t*>(dyUb[0] + highSent), 0, 8);
            VecDupI32(reinterpret_cast<__ubuf__ int32_t*>(dyUb[1] + highSent), 0, 8);
        }
        const int32_t gTotAl = AlignUpI32(static_cast<int32_t>(R * outWU), 16);
        auto* gI = reinterpret_cast<__ubuf__ int32_t*>(gIdx);
        VecDupI32(gI, static_cast<int32_t>(highSent), gTotAl);
        pipe_barrier(PIPE_V);

        if ((outWU & 7) == 0) {
            if (eB == 8) Build1DGatherRow8B(gIdx, outW, pW.start, pW.step, pW.count, 1, 0U, highSent, true);
            else         Build1DGatherRowVec(gIdx, outW, pW.start, pW.step, pW.count, 1, gEB, 0U, highSent, true, false);
            for (int64_t st = 1; st < R; st <<= 1) {
                const int64_t vCnt = MinI64(st, R - st) * outWU;
                VecAddsI32(gI + st * outWU, gI, static_cast<int32_t>(st * dyW * gEB), static_cast<int32_t>(vCnt));
                pipe_barrier(PIPE_V);
            }
            VecMinsI32(gI, gI, static_cast<int32_t>(highSent), gTotAl);
            pipe_barrier(PIPE_V);
        } else {
            const int64_t rAl = 8 / GcdI64(outWU, 8);
            const int64_t seedR = MinI64(R, rAl);
            set_flag(PIPE_V, PIPE_S, EVENT_ID7);
            wait_flag(PIPE_V, PIPE_S, EVENT_ID7);
            for (int64_t r = 0; r < seedR; ++r) {
                const int64_t rOff = r * outW;
                const uint32_t dOff = static_cast<uint32_t>(r * dyW * gEB);
                for (int64_t kw = 0; kw < pW.count; ++kw) {
                    const int64_t pos = rOff + pW.start + kw * pW.step;
                    const uint32_t off = dOff + static_cast<uint32_t>(kw * gEB);
                    if (eB == 8) { gIdx[2 * pos] = off; gIdx[2 * pos + 1] = off + 4U; }
                    else         { gIdx[pos] = off; }
                }
            }
            set_flag(PIPE_S, PIPE_V, EVENT_ID7);
            wait_flag(PIPE_S, PIPE_V, EVENT_ID7);
            for (int64_t st = seedR; st < R; st <<= 1) {
                const int64_t vCnt = MinI64(st, R - st) * outWU;
                VecAddsI32(gI + st * outWU, gI, static_cast<int32_t>(st * dyW * gEB), static_cast<int32_t>(vCnt));
                pipe_barrier(PIPE_V);
            }
            if (R > seedR) {
                VecMinsI32(gI, gI, static_cast<int32_t>(highSent), gTotAl);
                pipe_barrier(PIPE_V);
            }
        }

        const int64_t curR0 = MinI64(R, hiR - loR);
        RawLoad1D(dyUb[0], dyGm + (loR - actLoR) * dyW * eB, static_cast<uint32_t>(curR0 * dyW * eB));
        set_flag(PIPE_MTE2, PIPE_V, evM2V[0]);
        int32_t ping = 0;
        for (int64_t curR = loR; curR < hiR; curR += R) {
            const int64_t cR = MinI64(R, hiR - curR);
            const int64_t nextR = curR + cR;
            const int32_t np = ping ^ 1;
            if (nextR < hiR) {
                const int64_t nR = MinI64(R, hiR - nextR);
                if (act[np]) wait_flag(PIPE_V, PIPE_MTE2, evVM2[np]);
                RawLoad1D(dyUb[np], dyGm + (nextR - actLoR) * dyW * eB, static_cast<uint32_t>(nR * dyW * eB));
                set_flag(PIPE_MTE2, PIPE_V, evM2V[np]);
            }
            wait_flag(PIPE_MTE2, PIPE_V, evM2V[ping]);
            if (act[ping]) wait_flag(PIPE_MTE3, PIPE_V, evM3V[ping]);
            GenGatherChunk(outUb[ping], dyUb[ping], outF16[ping], dyF16[ping],
                           gIdx, eB, static_cast<int32_t>(cR * dyW), static_cast<int32_t>(cR * outW), false);
            set_flag(PIPE_V, PIPE_MTE2, evVM2[ping]);
            set_flag(PIPE_V, PIPE_MTE3, evVM3[ping]);
            wait_flag(PIPE_V, PIPE_MTE3, evVM3[ping]);
            RawStore1D(yGm + curR * outW * eB, outUb[ping], static_cast<uint32_t>(cR * outW * eB));
            set_flag(PIPE_MTE3, PIPE_V, evM3V[ping]);
            act[ping] = true;
            ping = np;
        }
        for (int32_t p = 0; p < 2; ++p) {
            if (act[p]) {
                wait_flag(PIPE_V, PIPE_MTE2, evVM2[p]);
                wait_flag(PIPE_MTE3, PIPE_V, evM3V[p]);
            }
        }
        return true;
    }

    // Sub-case B: 2D regular outer stride (BOTH positive & negative step, |step| in [1..8], aligned & unaligned!)
    if (superRow2D) {
        const DimParam& pR = plan.d[0];
        const int64_t stR = pR.step;
        const int64_t stRAbs = st0Abs;
        const int64_t actLoR = (stR > 0) ? pR.start : (pR.start + (pR.count - 1) * stR);
        const int64_t actHiR = (stR > 0) ? (pR.start + (pR.count - 1) * stR + 1) : (pR.start + 1);
        const int64_t loR = MaxI64(rStart, actLoR);
        const int64_t hiR = MinI64(rEnd, actHiR);

        VecDupZeroBytes(zeroUb, static_cast<uint32_t>(MinI64((rEnd - rStart) * outW * eB, 32768)));
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID7);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID7);
        if (loR >= hiR) {
            BlastZeroBytesRaw(yGm, zeroUb, rStart * outW * eB, (rEnd - rStart) * outW * eB, 32768);
            return true;
        }
        if (loR > rStart) BlastZeroBytesRaw(yGm, zeroUb, rStart * outW * eB, (loR - rStart) * outW * eB, 32768);
        if (rEnd > hiR)   BlastZeroBytesRaw(yGm, zeroUb, hiR * outW * eB, (rEnd - hiR) * outW * eB, 32768);

        const int64_t kFirst = (stR > 0) ? CeilDivSigned(loR - pR.start, stR) : ((pR.start - loR) / stRAbs);
        const int64_t rHit0  = pR.start + kFirst * stR;
        const int64_t phaseR = rHit0 - loR; // 0 .. stRAbs - 1
        const int64_t superOut  = stRAbs * outW;
        const int64_t superOutU = stRAbs * outWU;
        const int64_t availS = (hiR - loR) / stRAbs;
        const int64_t S = MinI64(availS, MinI64(maxTile / superOut, maxTile / MaxI64(1, dyW)));
        const int64_t nFullS = (S >= 1) ? (availS / S) : 0;

        if (nFullS > 0 && S >= 1) {
            const uint32_t highSent = AlignUpU32(static_cast<uint32_t>(S * dyW * gEB), 32U);
            if (eB == 1) {
                VecDupI32(reinterpret_cast<__ubuf__ int32_t*>(reinterpret_cast<__ubuf__ uint8_t*>(dyF16[0]) + highSent), 0, 8);
                VecDupI32(reinterpret_cast<__ubuf__ int32_t*>(reinterpret_cast<__ubuf__ uint8_t*>(dyF16[1]) + highSent), 0, 8);
            } else {
                VecDupI32(reinterpret_cast<__ubuf__ int32_t*>(dyUb[0] + highSent), 0, 8);
                VecDupI32(reinterpret_cast<__ubuf__ int32_t*>(dyUb[1] + highSent), 0, 8);
            }
            const int32_t gTotAl = AlignUpI32(static_cast<int32_t>(S * superOutU), 16);
            auto* gI = reinterpret_cast<__ubuf__ int32_t*>(gIdx);

            // Use 0x30000000 work sentinel so BOTH +delta and -delta log2 doubling work cleanly with vmins(highSent)!
            const int32_t sentWork = 0x30000000;
            VecDupI32(gI, sentWork, gTotAl);
            pipe_barrier(PIPE_V);

            const int64_t dyRowOff0 = (stR > 0) ? 0 : ((S - 1) * dyW * gEB);
            const int32_t dyStepS   = static_cast<int32_t>((stR > 0) ? (dyW * gEB) : (-(dyW * gEB)));

            if ((outWU & 7) == 0) {
                if (eB == 8) Build1DGatherRow8B(gIdx + phaseR * outWU, outW, pW.start, pW.step, pW.count, 1, static_cast<uint32_t>(dyRowOff0), static_cast<uint32_t>(sentWork), true);
                else         Build1DGatherRowVec(gIdx + phaseR * outWU, outW, pW.start, pW.step, pW.count, 1, gEB, static_cast<uint32_t>(dyRowOff0), static_cast<uint32_t>(sentWork), true, false);
                for (int64_t st = 1; st < S; st <<= 1) {
                    const int64_t vCnt = MinI64(st, S - st) * superOutU;
                    VecAddsI32(gI + st * superOutU, gI, static_cast<int32_t>(st) * dyStepS, static_cast<int32_t>(vCnt));
                    pipe_barrier(PIPE_V);
                }
            } else {
                const int64_t sAl = 8 / GcdI64(superOutU, 8);
                const int64_t seedS = MinI64(S, sAl);
                set_flag(PIPE_V, PIPE_S, EVENT_ID7);
                wait_flag(PIPE_V, PIPE_S, EVENT_ID7);
                for (int64_t s = 0; s < seedS; ++s) {
                    const int64_t rOff = (s * stRAbs + phaseR) * outW;
                    const uint32_t dOff = static_cast<uint32_t>(dyRowOff0 + s * dyStepS);
                    for (int64_t kw = 0; kw < pW.count; ++kw) {
                        const int64_t pos = rOff + pW.start + kw * pW.step;
                        const uint32_t off = dOff + static_cast<uint32_t>(kw * gEB);
                        if (eB == 8) { gIdx[2 * pos] = off; gIdx[2 * pos + 1] = off + 4U; }
                        else         { gIdx[pos] = off; }
                    }
                }
                set_flag(PIPE_S, PIPE_V, EVENT_ID7);
                wait_flag(PIPE_S, PIPE_V, EVENT_ID7);
                for (int64_t st = seedS; st < S; st <<= 1) {
                    const int64_t vCnt = MinI64(st, S - st) * superOutU;
                    VecAddsI32(gI + st * superOutU, gI, static_cast<int32_t>(st) * dyStepS, static_cast<int32_t>(vCnt));
                    pipe_barrier(PIPE_V);
                }
            }
            VecMinsI32(gI, gI, static_cast<int32_t>(highSent), gTotAl);
            pipe_barrier(PIPE_V);

            const uint32_t dyBlkB  = static_cast<uint32_t>(S * dyW * eB);
            const uint32_t outBlkB = static_cast<uint32_t>(S * superOut * eB);
            const int64_t srcR0 = (stR > 0) ? kFirst : (kFirst - S + 1);
            RawLoad1D(dyUb[0], dyGm + srcR0 * dyW * eB, dyBlkB);
            set_flag(PIPE_MTE2, PIPE_V, evM2V[0]);
            int32_t ping = 0;
            for (int64_t t = 0; t < nFullS; ++t) {
                const int32_t np = ping ^ 1;
                if (t + 1 < nFullS) {
                    if (act[np]) wait_flag(PIPE_V, PIPE_MTE2, evVM2[np]);
                    const int64_t nt = t + 1;
                    const int64_t srcRN = (stR > 0) ? (kFirst + nt * S) : (kFirst - (nt + 1) * S + 1);
                    RawLoad1D(dyUb[np], dyGm + srcRN * dyW * eB, dyBlkB);
                    set_flag(PIPE_MTE2, PIPE_V, evM2V[np]);
                }
                wait_flag(PIPE_MTE2, PIPE_V, evM2V[ping]);
                if (act[ping]) wait_flag(PIPE_MTE3, PIPE_V, evM3V[ping]);
                GenGatherChunk(outUb[ping], dyUb[ping], outF16[ping], dyF16[ping],
                               gIdx, eB, static_cast<int32_t>(S * dyW), static_cast<int32_t>(S * superOut), false);
                set_flag(PIPE_V, PIPE_MTE2, evVM2[ping]);
                set_flag(PIPE_V, PIPE_MTE3, evVM3[ping]);
                wait_flag(PIPE_V, PIPE_MTE3, evVM3[ping]);
                RawStore1D(yGm + (loR + t * S * stRAbs) * outW * eB, outUb[ping], outBlkB);
                set_flag(PIPE_MTE3, PIPE_V, evM3V[ping]);
                act[ping] = true;
                ping = np;
            }
            for (int32_t p = 0; p < 2; ++p) {
                if (act[p]) {
                    wait_flag(PIPE_V, PIPE_MTE2, evVM2[p]);
                    wait_flag(PIPE_MTE3, PIPE_V, evM3V[p]);
                    act[p] = false;
                }
            }
        }

        // Batched remS super-block tail (reuses noinline GenBuildPlaneSuperGIdx -> zero code bloat!)
        const int64_t remS = (S >= 1) ? (availS - nFullS * S) : 0;
        if (remS > 0) {
            const int64_t rOffBase = loR + nFullS * S * stRAbs;
            const int64_t srcRem = (stR > 0) ? (kFirst + nFullS * S) : (kFirst - (nFullS * S + remS) + 1);
            if (stR < 0) {
                GenBuildPlaneSuperGIdx(gIdx, dyUb[0], dyUb[1], dyF16[0], dyF16[1],
                                       pW, eB, gEB, outW, outWU, dyW, stR, stRAbs, superOutU, remS, phaseR);
            }
            RawLoad1D(dyUb[0], dyGm + srcRem * dyW * eB, static_cast<uint32_t>(remS * dyW * eB));
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            pipe_barrier(PIPE_V);
            GenGatherChunk(outUb[0], dyUb[0], outF16[0], dyF16[0],
                           gIdx, eB, static_cast<int32_t>(remS * dyW), static_cast<int32_t>(remS * superOut), false);
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            RawStore1D(yGm + rOffBase * outW * eB, outUb[0], static_cast<uint32_t>(remS * superOut * eB));
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        }

        // Tail rows (<= stRAbs - 1 rows!)
        const int64_t tailR = loR + availS * stRAbs;
        if (tailR < hiR) {
            const uint32_t rowSent = AlignUpU32(static_cast<uint32_t>(dyW * gEB), 32U);
            if (eB == 1) VecDupI32(reinterpret_cast<__ubuf__ int32_t*>(reinterpret_cast<__ubuf__ uint8_t*>(dyF16[0]) + rowSent), 0, 8);
            else         VecDupI32(reinterpret_cast<__ubuf__ int32_t*>(dyUb[0] + rowSent), 0, 8);
            if (eB == 8) Build1DGatherRow8B(gIdx, outW, pW.start, pW.step, pW.count, 1, 0U, rowSent, false);
            else         Build1DGatherRowVec(gIdx, outW, pW.start, pW.step, pW.count, 1, gEB, 0U, rowSent, false, false);
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID7);
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID7);

            int64_t zS = -1, zE = -1;
            for (int64_t r = tailR; r < hiR; ++r) {
                int64_t dyBase = 0;
                if (!EvalOuterRow(plan, 1, r, dyBase)) {
                    if (zS < 0) zS = r;
                    zE = r + 1;
                    continue;
                }
                if (zS >= 0) {
                    BlastZeroBytesRaw(yGm, zeroUb, zS * outW * eB, (zE - zS) * outW * eB, 32768);
                    zS = -1;
                }
                RawLoad1D(dyUb[0], dyGm + dyBase * eB, static_cast<uint32_t>(dyW * eB));
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                pipe_barrier(PIPE_V);
                GenGatherChunk(outUb[0], dyUb[0], outF16[0], dyF16[0],
                               gIdx, eB, static_cast<int32_t>(dyW), static_cast<int32_t>(outW), false);
                set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                RawStore1D(yGm + r * outW * eB, outUb[0], static_cast<uint32_t>(outW * eB));
                set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
                wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            }
            if (zS >= 0) BlastZeroBytesRaw(yGm, zeroUb, zS * outW * eB, (zE - zS) * outW * eB, 32768);
        }
        return true;
    }

    // Sub-case C0: C >= 3 Multi-Row Plane-Batched Gather (crushes [16,64,128], [16,512,16] when planeOut > maxTile!)
    if (C >= 3 && CheckDyContiguous(plan, C - 2)) {
        const DimParam& pR   = plan.d[C - 2];
        const int64_t outH   = pR.outDim;
        const int64_t stR    = pR.step;
        const int64_t stRAbs = (stR > 0) ? stR : (-stR);
        const int64_t superOut  = stRAbs * outW;
        const int64_t superOutU = stRAbs * outWU;
        if (stRAbs >= 1 && stRAbs <= 64 && superOut <= maxTile) {
            const int64_t S = MinI64(pR.count, MinI64(maxTile / superOut, maxTile / MaxI64(1, dyW)));
            if (S >= 2) {
                VecDupZeroBytes(zeroUb, static_cast<uint32_t>(MinI64((rEnd - rStart) * outW * eB, 32768)));
                set_flag(PIPE_V, PIPE_MTE3, EVENT_ID7);
                wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID7);

                GenBuildPlaneSuperGIdx(gIdx, dyUb[0], dyUb[1], dyF16[0], dyF16[1],
                                       pW, eB, gEB, outW, outWU, dyW, stR, stRAbs, superOutU, S);
                int64_t builtNegS = S;

                const int64_t actLoR = (stR > 0) ? pR.start : (pR.start + (pR.count - 1) * stR);
                const int64_t actHiR = (stR > 0) ? (pR.start + (pR.count - 1) * stR + 1) : (pR.start + 1);
                const int64_t outWB  = outW * eB;
                const int64_t pLo    = rStart / outH;
                const int64_t pHi    = (rEnd - 1) / outH;

                int64_t zLo = -1, zHi = -1;
                int32_t ping = 0;
                for (int64_t p = pLo; p <= pHi; ++p) {
                    const int64_t pBase = p * outH;
                    const int64_t hLo = (p == pLo) ? (rStart - pBase) : 0;
                    const int64_t hHi = (p == pHi) ? (rEnd - pBase) : outH;
                    int64_t dyBase = 0;
                    if (!EvalOuterRow(plan, C - 2, p, dyBase)) {
                        GenAddZeroRows(yGm, zeroUb, outWB, zLo, zHi, pBase + hLo, pBase + hHi);
                        continue;
                    }
                    const int64_t loR = MaxI64(hLo, actLoR);
                    const int64_t hiR = MinI64(hHi, actHiR);
                    if (loR >= hiR) {
                        GenAddZeroRows(yGm, zeroUb, outWB, zLo, zHi, pBase + hLo, pBase + hHi);
                        continue;
                    }
                    const int64_t kFirst = (stR > 0) ? CeilDivSigned(loR - pR.start, stR) : ((pR.start - loR) / stRAbs);
                    const int64_t rHit0  = pR.start + kFirst * stR;
                    if (rHit0 >= hiR) {
                        GenAddZeroRows(yGm, zeroUb, outWB, zLo, zHi, pBase + hLo, pBase + hHi);
                        continue;
                    }
                    const int64_t nHits    = (hiR - 1 - rHit0) / stRAbs + 1;
                    const int64_t rHitLast = rHit0 + (nHits - 1) * stRAbs;
                    GenAddZeroRows(yGm, zeroUb, outWB, zLo, zHi, pBase + hLo, pBase + rHit0);
                    GenFlushZeroRows(yGm, zeroUb, outWB, zLo, zHi);

                    for (int64_t h = 0; h < nHits; ) {
                        const int64_t curS = MinI64(S, nHits - h);
                        if (stR < 0 && curS != builtNegS) {
                            for (int32_t q = 0; q < 2; ++q) {
                                if (act[q]) {
                                    wait_flag(PIPE_V, PIPE_MTE2, evVM2[q]);
                                    wait_flag(PIPE_MTE3, PIPE_V, evM3V[q]);
                                    act[q] = false;
                                }
                            }
                            GenBuildPlaneSuperGIdx(gIdx, dyUb[0], dyUb[1], dyF16[0], dyF16[1],
                                                   pW, eB, gEB, outW, outWU, dyW, stR, stRAbs, superOutU, curS, 0);
                            builtNegS = curS;
                        }
                        const int64_t spanRows = (h + curS < nHits) ? (curS * stRAbs) : ((curS - 1) * stRAbs + 1);
                        const int64_t srcR = (stR > 0) ? (kFirst + h) : (kFirst - (h + curS) + 1);
                        if (act[ping]) {
                            wait_flag(PIPE_V, PIPE_MTE2, evVM2[ping]);
                            wait_flag(PIPE_MTE3, PIPE_V, evM3V[ping]);
                        }
                        RawLoad1D(dyUb[ping], dyGm + (dyBase + srcR * dyW) * eB, static_cast<uint32_t>(curS * dyW * eB));
                        set_flag(PIPE_MTE2, PIPE_V, evM2V[ping]);
                        wait_flag(PIPE_MTE2, PIPE_V, evM2V[ping]);
                        GenGatherChunk(outUb[ping], dyUb[ping], outF16[ping], dyF16[ping],
                                       gIdx, eB, static_cast<int32_t>(curS * dyW), static_cast<int32_t>(spanRows * outW), false);
                        set_flag(PIPE_V, PIPE_MTE2, evVM2[ping]);
                        set_flag(PIPE_V, PIPE_MTE3, evVM3[ping]);
                        wait_flag(PIPE_V, PIPE_MTE3, evVM3[ping]);
                        RawStore1D(yGm + (pBase + rHit0 + h * stRAbs) * outWB, outUb[ping], static_cast<uint32_t>(spanRows * outWB));
                        set_flag(PIPE_MTE3, PIPE_V, evM3V[ping]);
                        act[ping] = true;
                        ping ^= 1;
                        h += curS;
                    }
                    GenAddZeroRows(yGm, zeroUb, outWB, zLo, zHi, pBase + rHitLast + 1, pBase + hHi);
                }
                GenFlushZeroRows(yGm, zeroUb, outWB, zLo, zHi);
                for (int32_t q = 0; q < 2; ++q) {
                    if (act[q]) {
                        wait_flag(PIPE_V, PIPE_MTE2, evVM2[q]);
                        wait_flag(PIPE_MTE3, PIPE_V, evM3V[q]);
                    }
                }
                return true;
            }
        }
    }

    // Sub-case C: General multi-dim outer rows (coalesced zero rows + double-buffered 1-row Gather)
    const uint32_t rowSent = AlignUpU32(static_cast<uint32_t>(dyW * gEB), 32U);
    if (eB == 1) {
        VecDupI32(reinterpret_cast<__ubuf__ int32_t*>(reinterpret_cast<__ubuf__ uint8_t*>(dyF16[0]) + rowSent), 0, 8);
        VecDupI32(reinterpret_cast<__ubuf__ int32_t*>(reinterpret_cast<__ubuf__ uint8_t*>(dyF16[1]) + rowSent), 0, 8);
    } else {
        VecDupI32(reinterpret_cast<__ubuf__ int32_t*>(dyUb[0] + rowSent), 0, 8);
        VecDupI32(reinterpret_cast<__ubuf__ int32_t*>(dyUb[1] + rowSent), 0, 8);
    }
    VecDupZeroBytes(zeroUb, static_cast<uint32_t>(MinI64((rEnd - rStart) * outW * eB, 32768)));
    if (eB == 8) Build1DGatherRow8B(gIdx, outW, pW.start, pW.step, pW.count, 1, 0U, rowSent, false);
    else         Build1DGatherRowVec(gIdx, outW, pW.start, pW.step, pW.count, 1, gEB, 0U, rowSent, false, false);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID7);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID7);

    int32_t ping = 0;
    int64_t zStart = -1, zEnd = -1;
    const int64_t outWB = outW * eB;
    const uint32_t dyWBU  = static_cast<uint32_t>(dyW * eB);
    const uint32_t outWBU = static_cast<uint32_t>(outWB);
    if (C == 2) {
        // Direct-step 2D row loop (zero per-row 64-bit modulo! Crushes st0Abs > 64 like [65536,8] s100: 53.6us -> ~5us!)
        const DimParam& pR = plan.d[0];
        const int64_t stR  = pR.step;
        const int64_t stRA = (stR > 0) ? stR : (-stR);
        const int64_t actLoR = (stR > 0) ? pR.start : (pR.start + (pR.count - 1) * stR);
        const int64_t actHiR = (stR > 0) ? (pR.start + (pR.count - 1) * stR + 1) : (pR.start + 1);
        const int64_t loR = MaxI64(rStart, actLoR);
        const int64_t hiR = MinI64(rEnd, actHiR);
        int64_t prevZ = rStart;
        if (loR < hiR) {
            const int64_t kFirst = (stR > 0) ? CeilDivSigned(loR - pR.start, stR) : ((pR.start - loR) / stRA);
            int64_t r = pR.start + kFirst * stR;
            int64_t k = kFirst;
            const int64_t dk = (stR > 0) ? 1 : -1;
            while (r < hiR) {
                if (r > prevZ) BlastZeroBytesRaw(yGm, zeroUb, prevZ * outWB, (r - prevZ) * outWB, 32768);
                if (act[ping]) {
                    wait_flag(PIPE_V, PIPE_MTE2, evVM2[ping]);
                    wait_flag(PIPE_MTE3, PIPE_V, evM3V[ping]);
                }
                RawLoad1D(dyUb[ping], dyGm + (k * pR.dyStride) * eB, dyWBU);
                set_flag(PIPE_MTE2, PIPE_V, evM2V[ping]);
                wait_flag(PIPE_MTE2, PIPE_V, evM2V[ping]);
                GenGatherChunk(outUb[ping], dyUb[ping], outF16[ping], dyF16[ping],
                               gIdx, eB, static_cast<int32_t>(dyW), static_cast<int32_t>(outW), false);
                set_flag(PIPE_V, PIPE_MTE2, evVM2[ping]);
                set_flag(PIPE_V, PIPE_MTE3, evVM3[ping]);
                wait_flag(PIPE_V, PIPE_MTE3, evVM3[ping]);
                RawStore1D(yGm + r * outWB, outUb[ping], outWBU);
                set_flag(PIPE_MTE3, PIPE_V, evM3V[ping]);
                act[ping] = true;
                ping ^= 1;
                prevZ = r + 1;
                r += stRA;
                k += dk;
            }
        }
        if (prevZ < rEnd) BlastZeroBytesRaw(yGm, zeroUb, prevZ * outWB, (rEnd - prevZ) * outWB, 32768);
    } else {
        for (int64_t r = rStart; r < rEnd; ++r) {
            int64_t dyBase = 0;
            if (!EvalOuterRow(plan, C - 1, r, dyBase)) {
                if (zStart < 0) zStart = r;
                zEnd = r + 1;
                continue;
            }
            if (zStart >= 0) {
                BlastZeroBytesRaw(yGm, zeroUb, zStart * outWB, (zEnd - zStart) * outWB, 32768);
                zStart = -1;
            }
            if (act[ping]) {
                wait_flag(PIPE_V, PIPE_MTE2, evVM2[ping]);
                wait_flag(PIPE_MTE3, PIPE_V, evM3V[ping]);
            }
            RawLoad1D(dyUb[ping], dyGm + dyBase * eB, dyWBU);
            set_flag(PIPE_MTE2, PIPE_V, evM2V[ping]);
            wait_flag(PIPE_MTE2, PIPE_V, evM2V[ping]);
            GenGatherChunk(outUb[ping], dyUb[ping], outF16[ping], dyF16[ping],
                           gIdx, eB, static_cast<int32_t>(dyW), static_cast<int32_t>(outW), false);
            set_flag(PIPE_V, PIPE_MTE2, evVM2[ping]);
            set_flag(PIPE_V, PIPE_MTE3, evVM3[ping]);
            wait_flag(PIPE_V, PIPE_MTE3, evVM3[ping]);
            RawStore1D(yGm + r * outWB, outUb[ping], outWBU);
            set_flag(PIPE_MTE3, PIPE_V, evM3V[ping]);
            act[ping] = true;
            ping ^= 1;
        }
        if (zStart >= 0) BlastZeroBytesRaw(yGm, zeroUb, zStart * outWB, (zEnd - zStart) * outWB, 32768);
    }
    for (int32_t p = 0; p < 2; ++p) {
        if (act[p]) {
            wait_flag(PIPE_V, PIPE_MTE2, evVM2[p]);
            wait_flag(PIPE_MTE3, PIPE_V, evM3V[p]);
        }
    }
    return true;
}

// Engine G4b-3: Wide Strided Inner Row Tiled Gather (fixes F02 [16, 8192] s2: 35.5us -> ~4.5us!)
__aicore__ inline __attribute__((noinline)) bool GenTryRunWideRowStrided(
    __gm__ uint8_t* yGm, __gm__ uint8_t* dyGm, __ubuf__ uint8_t* ub,
    const SlicePlan& plan, int64_t blockIdx, int64_t blockNum)
{
    const int32_t C = plan.cRank;
    const int32_t eB = plan.elemBytes;
    const DimParam& pW = plan.d[C - 1];
    const int64_t outW = pW.outDim;
    const int64_t step = pW.step;
    const int64_t stepAbs = (step > 0) ? step : (-step);
    const int64_t maxTile = (eB == 2) ? 8192 : ((eB == 8) ? 2048 : 4096);
    if (stepAbs > 256 || outW <= maxTile) return false;

    const int64_t blkElems = MaxI64(1, 32 / eB);
    const int64_t totalBlks = CeilDivI64(plan.totalNum, blkElems);
    const int64_t per = totalBlks / blockNum;
    const int64_t rem = totalBlks % blockNum;
    const int64_t sBlk = blockIdx * per + MinI64(blockIdx, rem);
    const int64_t cnt = per + (blockIdx < rem ? 1 : 0);
    const int64_t posStart = sBlk * blkElems;
    const int64_t posEnd   = MinI64(plan.totalNum, (sBlk + cnt) * blkElems);
    if (posStart >= posEnd) return true;

    __ubuf__ uint8_t* zeroUb = ub;
    __ubuf__ uint8_t* dyUb   = ub + 32832U;
    __ubuf__ uint8_t* outUb  = (eB == 1) ? (ub + 76736U) : (ub + 66752U);
    __ubuf__ half* dyF16     = (eB == 1) ? reinterpret_cast<__ubuf__ half*>(ub + 41664U) : nullptr;
    __ubuf__ half* outF16    = (eB == 1) ? reinterpret_cast<__ubuf__ half*>(ub + 59200U) : nullptr;
    __ubuf__ uint32_t* gIdx  = reinterpret_cast<__ubuf__ uint32_t*>((eB == 1) ? (ub + 85568U) : (ub + 100672U));

    const int32_t gEB = (eB == 1) ? 2 : eB;
    const int32_t dyOffB = (eB == 1) ? 0 : 32;
    VecDupZeroBytes(zeroUb, static_cast<uint32_t>(MinI64((posEnd - posStart) * eB, 32768)));
    if (eB == 1) VecDupI32(reinterpret_cast<__ubuf__ int32_t*>(dyF16), 0, 8);
    else         VecDupI32(reinterpret_cast<__ubuf__ int32_t*>(dyUb), 0, 8);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID5);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID5);

    int64_t pendZStart = -1, pendZEnd = -1;
    int64_t pos = posStart;
    while (pos < posEnd) {
        const int64_t r = pos / outW;
        const int64_t col = pos - r * outW;
        const int64_t segLen = MinI64(outW - col, posEnd - pos);

        int64_t dyBase = 0;
        if (!EvalOuterRow(plan, C - 1, r, dyBase)) {
            if (pendZStart < 0) pendZStart = pos;
            pendZEnd = pos + segLen;
            pos += segLen;
            continue;
        }
        if (pendZStart >= 0) {
            BlastZeroBytesRaw(yGm, zeroUb, pendZStart * eB, (pendZEnd - pendZStart) * eB, 32768);
            pendZStart = -1;
        }

        int64_t c0 = 0;
        while (c0 < segLen) {
            const int64_t n = MinI64(segLen - c0, maxTile);
            const int64_t loC = col + c0;
            const int64_t hiC = loC + n;
            int64_t kLo = 0, kHi = 0;
            if (step > 0) {
                kLo = CeilDivSigned(loC - pW.start, step);
                kHi = CeilDivSigned(hiC - pW.start, step);
            } else {
                kLo = CeilDivSigned(pW.start - hiC + 1, stepAbs);
                const int64_t tt = pW.start - loC;
                kHi = (tt < 0) ? 0 : (tt / stepAbs + 1);
            }
            if (kLo < 0) kLo = 0;
            if (kHi > pW.count) kHi = pW.count;
            const int64_t dyCnt = kHi - kLo;
            if (dyCnt <= 0) {
                BlastZeroBytesRaw(yGm, zeroUb, (pos + c0) * eB, n * eB, 32768);
                c0 += n;
                continue;
            }
            RawLoad1D(dyUb + dyOffB, dyGm + (dyBase + kLo) * eB, static_cast<uint32_t>(dyCnt * eB));
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            if (eB == 8) Build1DGatherRow8B(gIdx, n, (pW.start + kLo * step) - loC, step, dyCnt, 1, 32U, 0U, false);
            else         Build1DGatherRowVec(gIdx, n, (pW.start + kLo * step) - loC, step, dyCnt, 1, gEB, 32U, 0U, false, false);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    pipe_barrier(PIPE_V);
            GenGatherChunk(outUb, dyUb, outF16, dyF16, gIdx, eB, static_cast<int32_t>(dyCnt), static_cast<int32_t>(n), true);
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            RawStore1D(yGm + (pos + c0) * eB, outUb, static_cast<uint32_t>(n * eB));
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
            c0 += n;
        }
        pos += segLen;
    }
    if (pendZStart >= 0) BlastZeroBytesRaw(yGm, zeroUb, pendZStart * eB, (pendZEnd - pendZStart) * eB, 32768);
    return true;
}

// Engine G4a: Large Inner-Row step==1 Block/Slice Copy
__aicore__ inline __attribute__((noinline)) void GenRunBlockSlice(
    __gm__ uint8_t* yGm, __gm__ uint8_t* dyGm, __ubuf__ uint8_t* ub,
    const SlicePlan& plan, int64_t blockIdx, int64_t blockNum)
{
    const int32_t C = plan.cRank;
    const int64_t eB = plan.elemBytes;
    const int64_t blkElems = MaxI64(1, 32 / eB);
    const int64_t totalBlks = CeilDivI64(plan.totalNum, blkElems);
    const int64_t per = totalBlks / blockNum;
    const int64_t rem = totalBlks % blockNum;
    const int64_t sBlk = blockIdx * per + MinI64(blockIdx, rem);
    const int64_t cnt = per + (blockIdx < rem ? 1 : 0);
    const int64_t posStart = sBlk * blkElems;
    const int64_t posEnd   = MinI64(plan.totalNum, (sBlk + cnt) * blkElems);
    if (posStart >= posEnd) return;

    auto* zeroUb = ub;
    auto* buf0   = ub + 32832U;
    auto* buf1   = ub + 98432U;
    constexpr int64_t ZCAP = 32768;
    VecDupZeroBytes(zeroUb, static_cast<uint32_t>(MinI64((posEnd - posStart) * eB, ZCAP)));
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID5);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID5);

    const DimParam& pW = plan.d[C - 1];
    const int64_t outW = pW.outDim;
    int64_t pendZStart = -1, pendZEnd = -1;
    int64_t pos = posStart;
    while (pos < posEnd) {
        const int64_t r = pos / outW;
        const int64_t col = pos - r * outW;
        const int64_t segLen = MinI64(outW - col, posEnd - pos);

        int64_t dyBase = 0;
        if (!EvalOuterRow(plan, C - 1, r, dyBase)) {
            if (pendZStart < 0) pendZStart = pos;
            pendZEnd = pos + segLen;
            pos += segLen;
            continue;
        }
        const int64_t dLo = MaxI64(col, pW.start);
        const int64_t dHi = MinI64(col + segLen, pW.start + pW.count);
        if (dLo >= dHi) {
            if (pendZStart < 0) pendZStart = pos;
            pendZEnd = pos + segLen;
            pos += segLen;
            continue;
        }
        const int64_t preZ = dLo - col;
        if (preZ > 0) {
            if (pendZStart < 0) pendZStart = pos;
            pendZEnd = pos + preZ;
        }
        if (pendZStart >= 0) {
            BlastZeroBytesRaw(yGm, zeroUb, pendZStart * eB, (pendZEnd - pendZStart) * eB, ZCAP);
            pendZStart = -1;
        }
        const int64_t copyDst = pos + preZ;
        const int64_t copySrc = dyBase + (dLo - pW.start);
        const int64_t copyElems = dHi - dLo;
        CopyBytesDoubleBufRaw(yGm, dyGm, buf0, buf1, copyDst * eB, copySrc * eB, copyElems * eB, 65536);

        const int64_t sufZ = (col + segLen) - dHi;
        if (sufZ > 0) {
            pendZStart = copyDst + copyElems;
            pendZEnd = pos + segLen;
        }
        pos += segLen;
    }
    if (pendZStart >= 0) {
        BlastZeroBytesRaw(yGm, zeroUb, pendZStart * eB, (pendZEnd - pendZStart) * eB, ZCAP);
    }
}

// Engine G5: Universal Fallback (scalar L1D read for non-unit dyStride -> ZERO per-element MTE2 stall!)
__aicore__ inline __attribute__((noinline)) void GenRunUniversalFallback(
    __gm__ uint8_t* yGm, __gm__ uint8_t* dyGm, __ubuf__ uint8_t* ub,
    const SlicePlan& plan, int64_t blockIdx, int64_t blockNum)
{
    const int32_t C = plan.cRank;
    const int64_t eB = plan.elemBytes;
    const int64_t blkElems = MaxI64(1, 32 / eB);
    const int64_t totalBlks = CeilDivI64(plan.totalNum, blkElems);
    const int64_t per = totalBlks / blockNum;
    const int64_t rem = totalBlks % blockNum;
    const int64_t sBlk = blockIdx * per + MinI64(blockIdx, rem);
    const int64_t cnt = per + (blockIdx < rem ? 1 : 0);
    const int64_t posStart = sBlk * blkElems;
    const int64_t posEnd   = MinI64(plan.totalNum, (sBlk + cnt) * blkElems);
    if (posStart >= posEnd) return;

    auto* zeroUb = ub;
    auto* outUb  = ub + 32832U;
    auto* dyUb   = ub + 98432U;
    constexpr int64_t ZCAP = 32768;
    const int64_t tileElems = 65536 / eB;
    VecDupZeroBytes(zeroUb, static_cast<uint32_t>(MinI64((posEnd - posStart) * eB, ZCAP)));
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID5);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID5);

    const DimParam& pW = plan.d[C - 1];
    const int64_t outW = pW.outDim;
    const int64_t stepAbs = (pW.step > 0) ? pW.step : (-pW.step);

    int64_t pendZStart = -1, pendZEnd = -1;
    int64_t pos = posStart;
    while (pos < posEnd) {
        const int64_t r = pos / outW;
        const int64_t col = pos - r * outW;
        const int64_t segLen = MinI64(outW - col, posEnd - pos);

        int64_t dyBase = 0;
        const bool rowAct = (C == 1) ? true : EvalOuterRow(plan, C - 1, r, dyBase);
        if (!rowAct) {
            if (pendZStart < 0) pendZStart = pos;
            pendZEnd = pos + segLen;
            pos += segLen;
            continue;
        }
        if (pendZStart >= 0) {
            BlastZeroBytesRaw(yGm, zeroUb, pendZStart * eB, (pendZEnd - pendZStart) * eB, ZCAP);
            pendZStart = -1;
        }

        int64_t c0 = 0;
        while (c0 < segLen) {
            const int64_t n = MinI64(segLen - c0, tileElems);
            const int64_t loC = col + c0;
            const int64_t hiC = loC + n;
            int64_t kLo = 0, kHi = 0;
            if (pW.step > 0) {
                kLo = CeilDivSigned(loC - pW.start, pW.step);
                kHi = CeilDivSigned(hiC - pW.start, pW.step);
            } else {
                kLo = CeilDivSigned(pW.start - hiC + 1, stepAbs);
                const int64_t tt = pW.start - loC;
                kHi = (tt < 0) ? 0 : (tt / stepAbs + 1);
            }
            if (kLo < 0) kLo = 0;
            if (kHi > pW.count) kHi = pW.count;
            if (kLo >= kHi) {
                BlastZeroBytesRaw(yGm, zeroUb, (pos + c0) * eB, n * eB, ZCAP);
                c0 += n;
                continue;
            }
            VecDupZeroBytes(outUb, static_cast<uint32_t>(n * eB));
            set_flag(PIPE_V, PIPE_S, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_S, EVENT_ID0);

            if (pW.dyStride == 1) {
                int64_t d = kLo;
                while (d < kHi) {
                    const int64_t m = MinI64(kHi - d, tileElems);
                    RawLoad1D(dyUb, dyGm + (dyBase + d) * eB, static_cast<uint32_t>(m * eB));
                    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
                    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
                    for (int64_t j = 0; j < m; ++j) {
                        const int64_t dstI = (pW.start + (d + j) * pW.step) - loC;
                        if (dstI >= 0 && dstI < n) {
                            if (eB == 1)      outUb[dstI] = dyUb[j];
                            else if (eB == 2) reinterpret_cast<__ubuf__ uint16_t*>(outUb)[dstI] = reinterpret_cast<__ubuf__ uint16_t*>(dyUb)[j];
                            else if (eB == 4) reinterpret_cast<__ubuf__ uint32_t*>(outUb)[dstI] = reinterpret_cast<__ubuf__ uint32_t*>(dyUb)[j];
                            else              reinterpret_cast<__ubuf__ uint64_t*>(outUb)[dstI] = reinterpret_cast<__ubuf__ uint64_t*>(dyUb)[j];
                        }
                    }
                    d += m;
                }
            } else {
                // Direct scalar L1 DCache read (ZERO per-element MTE2 DMA + MTE2->S stall!)
                for (int64_t k = kLo; k < kHi; ++k) {
                    const int64_t dstI = (pW.start + k * pW.step) - loC;
                    if (dstI < 0 || dstI >= n) continue;
                    const int64_t gIdxE = dyBase + k * pW.dyStride;
                    if (eB == 1)      outUb[dstI] = dyGm[gIdxE];
                    else if (eB == 2) reinterpret_cast<__ubuf__ uint16_t*>(outUb)[dstI] = reinterpret_cast<__gm__ uint16_t*>(dyGm)[gIdxE];
                    else if (eB == 4) reinterpret_cast<__ubuf__ uint32_t*>(outUb)[dstI] = reinterpret_cast<__gm__ uint32_t*>(dyGm)[gIdxE];
                    else              reinterpret_cast<__ubuf__ uint64_t*>(outUb)[dstI] = reinterpret_cast<__gm__ uint64_t*>(dyGm)[gIdxE];
                }
            }
            set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
            RawStore1D(yGm + (pos + c0) * eB, outUb, static_cast<uint32_t>(n * eB));
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
            c0 += n;
        }
        pos += segLen;
    }
    if (pendZStart >= 0) BlastZeroBytesRaw(yGm, zeroUb, pendZStart * eB, (pendZEnd - pendZStart) * eB, ZCAP);
}

__aicore__ inline void MovPadFlushZero(
    __gm__ uint8_t* yGm, __ubuf__ uint8_t* zeroUb,
    int64_t outB, int64_t rangeB, int64_t zCap,
    bool& zeroUbReady, int64_t& zLo, int64_t& zHi)
{
    if (zLo < 0) return;
    if (!zeroUbReady) {
        VecDupZeroBytes(zeroUb, static_cast<uint32_t>(MinI64(rangeB, zCap)));
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID6);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID6);
        zeroUbReady = true;
    }
    BlastZeroBytesRaw(yGm, zeroUb, zLo * outB, (zHi - zLo) * outB, zCap);
    zLo = -1;
}

__aicore__ inline void MovPadAddZero(
    __gm__ uint8_t* yGm, __ubuf__ uint8_t* zeroUb,
    int64_t outB, int64_t rangeB, int64_t zCap,
    bool& zeroUbReady, int64_t& zLo, int64_t& zHi, int64_t a, int64_t b)
{
    if (a >= b) return;
    if (zLo < 0) {
        zLo = a; zHi = b;
    } else if (a == zHi) {
        zHi = b;
    } else {
        MovPadFlushZero(yGm, zeroUb, outB, rangeB, zCap, zeroUbReady, zLo, zHi);
        zLo = a; zHi = b;
    }
}

// Engine G_MOVPAD: Single-Write Hardware 2D mov_pad Double-Buffered Engine!
//   Pareto-gated to avoid 48B MTE2 burst storms (G14/G19/G22/X12) & tiny 2D overlap loss (G01/G04),
//   while crushing C>=3 (G02/G03/G05/G08..G13/G16/G17/X13/X15/X16) & large C==2 with SINGLE GM write!
__aicore__ inline __attribute__((noinline)) bool GenTryRunMovPadContig(
    __gm__ uint8_t* yGm, __gm__ uint8_t* dyGm, __ubuf__ uint8_t* ub,
    const SlicePlan& plan, int64_t blockIdx, int64_t blockNum)
{
    const int32_t C = plan.cRank;
    if (C < 2) return false;
    const DimParam& pW = plan.d[C - 1];
    const DimParam& pR = plan.d[C - 2];
    if (pW.step != 1 || pR.step < 1) return false;
    if (!CheckDyContiguous(plan, C - 2)) return false;

    const int64_t eB     = plan.elemBytes;
    const int64_t outB   = pW.outDim * eB;
    const int64_t startB = pW.start  * eB;
    const int64_t countB = pW.count  * eB;
    const int64_t totB   = plan.totalNum * eB;
    if ((outB & 31) != 0 || countB <= 0 || outB > 65536) return false;
    if (!((C >= 3 && (countB >= 64 || totB <= 65536)) || (C == 2 && countB >= 64 && totB > 262144))) return false;

    const int64_t outH = pR.outDim;
    if (C >= 3 && outH * outB < 1024) return false;

    const int64_t rowStrideB = pR.step * outB;
    if (pR.step > 1 && rowStrideB > 32768) return false;

    const int64_t alStartB  = startB & ~31LL;
    const uint8_t leftPad   = static_cast<uint8_t>(startB - alStartB);
    const int64_t spanEndB  = AlignUpI64(static_cast<int64_t>(leftPad) + countB, 32);
    const uint8_t rightPad  = static_cast<uint8_t>(spanEndB - (static_cast<int64_t>(leftPad) + countB));
    const int64_t ubGapBlks = (rowStrideB - spanEndB) >> 5;
    if (ubGapBlks < 0 || ubGapBlks > 65535) return false;

    int64_t totalPlanes = 1;
    for (int32_t d = 0; d < C - 2; ++d) totalPlanes *= plan.d[d].outDim;
    const int64_t totalRows = totalPlanes * outH;
    if (totalRows < 2 && blockNum > 1) return false;

    const int64_t rPer   = totalRows / blockNum;
    const int64_t rRem   = totalRows % blockNum;
    const int64_t rStart = blockIdx * rPer + MinI64(blockIdx, rRem);
    const int64_t rCnt   = rPer + (blockIdx < rRem ? 1 : 0);
    const int64_t rEnd   = rStart + rCnt;
    if (rStart >= rEnd) return true;

    auto* zeroUb = ub;
    __ubuf__ uint8_t* outUb[2] = {ub + 32832U, ub + 98432U};
    constexpr int64_t ZCAP = 32768;
    bool zeroUbReady = false;
    const int64_t rangeB = (rEnd - rStart) * outB;

    const int64_t chunkK = MinI64(4095, 65536 / rowStrideB);
    const bool needUbZero = (pR.step > 1) || (countB < outB);
    const int64_t pLo = rStart / outH;
    const int64_t pHi = (rEnd - 1) / outH;

    event_t evVM2[2] = {EVENT_ID0, EVENT_ID1};
    event_t evL[2]   = {EVENT_ID2, EVENT_ID3};
    event_t evS[2]   = {EVENT_ID4, EVENT_ID5};
    bool act[2]      = {false, false};
    bool hasPend     = false;
    int32_t pendBuf  = 0;
    int64_t pendDst  = 0;
    uint32_t pendB   = 0;
    int32_t ping     = 0;
    int64_t zLo = -1, zHi = -1;

    set_mov_pad_val(static_cast<uint64_t>(0));

    for (int64_t p = pLo; p <= pHi; ++p) {
        const int64_t hLo = (p == pLo) ? (rStart - p * outH) : 0;
        const int64_t hHi = (p == pHi) ? (rEnd - p * outH) : outH;
        const int64_t pRowBase = p * outH;
        int64_t dyBase = 0;
        if (C >= 3 && !EvalOuterRow(plan, C - 2, p, dyBase)) {
            MovPadAddZero(yGm, zeroUb, outB, rangeB, ZCAP, zeroUbReady, zLo, zHi, pRowBase + hLo, pRowBase + hHi);
            continue;
        }
        const int64_t kLo = MaxI64(0, CeilDivSigned(hLo - pR.start, pR.step));
        const int64_t kHi = MinI64(pR.count, CeilDivSigned(hHi - pR.start, pR.step));
        if (kLo >= kHi) {
            MovPadAddZero(yGm, zeroUb, outB, rangeB, ZCAP, zeroUbReady, zLo, zHi, pRowBase + hLo, pRowBase + hHi);
            continue;
        }
        const int64_t firstActH = pR.start + kLo * pR.step;
        const int64_t lastActH  = pR.start + (kHi - 1) * pR.step;
        MovPadAddZero(yGm, zeroUb, outB, rangeB, ZCAP, zeroUbReady, zLo, zHi, pRowBase + hLo, pRowBase + firstActH);
        MovPadFlushZero(yGm, zeroUb, outB, rangeB, ZCAP, zeroUbReady, zLo, zHi);

        const int64_t dyPlaneB = dyBase * eB;
        for (int64_t k = kLo; k < kHi; k += chunkK) {
            const int64_t cur = MinI64(kHi - k, chunkK);
            const int64_t chunkRows = (k + cur < kHi) ? (cur * pR.step) : ((cur - 1) * pR.step + 1);
            const uint32_t chunkB   = static_cast<uint32_t>(chunkRows * outB);
            const int64_t dstRow    = pRowBase + pR.start + k * pR.step;

            if (act[ping]) wait_flag(PIPE_MTE3, PIPE_V, evS[ping]);
            if (needUbZero) {
                VecDupZeroBytes(outUb[ping], chunkB);
            }
            set_flag(PIPE_V, PIPE_MTE2, evVM2[ping]);
            wait_flag(PIPE_V, PIPE_MTE2, evVM2[ping]);
            copy_gm_to_ubuf_align_b8(
                outUb[ping] + alStartB, dyGm + dyPlaneB + k * countB, 0,
                static_cast<uint16_t>(cur), static_cast<uint32_t>(countB),
                leftPad, rightPad, 0U, static_cast<uint16_t>(ubGapBlks));
            set_flag(PIPE_MTE2, PIPE_MTE3, evL[ping]);

            if (hasPend) {
                wait_flag(PIPE_MTE2, PIPE_MTE3, evL[pendBuf]);
                RawStore1D(yGm + pendDst, outUb[pendBuf], pendB);
                set_flag(PIPE_MTE3, PIPE_V, evS[pendBuf]);
                act[pendBuf] = true;
            }
            pendBuf = ping;
            pendDst = dstRow * outB;
            pendB   = chunkB;
            hasPend = true;
            ping ^= 1;
        }
        MovPadAddZero(yGm, zeroUb, outB, rangeB, ZCAP, zeroUbReady, zLo, zHi, pRowBase + lastActH + 1, pRowBase + hHi);
    }

    if (hasPend) {
        wait_flag(PIPE_MTE2, PIPE_MTE3, evL[pendBuf]);
        RawStore1D(yGm + pendDst, outUb[pendBuf], pendB);
        set_flag(PIPE_MTE3, PIPE_V, evS[pendBuf]);
        act[pendBuf] = true;
    }
    MovPadFlushZero(yGm, zeroUb, outB, rangeB, ZCAP, zeroUbReady, zLo, zHi);
    if (act[0]) wait_flag(PIPE_MTE3, PIPE_V, evS[0]);
    if (act[1]) wait_flag(PIPE_MTE3, PIPE_V, evS[1]);
    return true;
}

// Engine G_2DDMA: Hardware Byte-Granularity Double-Buffered 2D-DMA for pW.step==1 && pR.step>=1!
//   Crushes D01/D02 (last-dim shrink), C02/C03/L04 (unaligned 2D), F03 (1B narrow), C04/C06/D06/D08!
__aicore__ inline __attribute__((noinline)) bool GenTryRun2DDmaContig(
    __gm__ uint8_t* yGm, __gm__ uint8_t* dyGm, __ubuf__ uint8_t* ub,
    const SlicePlan& plan, int64_t blockIdx, int64_t blockNum)
{
    const int32_t C = plan.cRank;
    if (C < 2) return false;
    const DimParam& pW = plan.d[C - 1];
    const DimParam& pR = plan.d[C - 2];
    if (pW.step != 1 || pR.step < 1) return false;
    if (!CheckDyContiguous(plan, C - 2)) return false;

    const int64_t eB     = plan.elemBytes;
    const int64_t outB   = pW.outDim * eB;
    const int64_t startB = pW.start  * eB;
    const int64_t countB = pW.count  * eB;
    const int64_t dstGap = pR.step * outB - countB;
    const int64_t rowUbB = AlignUpI64(countB, 32);
    if (countB <= 0 || rowUbB > 65536 || dstGap < 0 || dstGap > 0x7FFFFFFFLL) return false;

    auto* zeroUb = ub;
    __ubuf__ uint8_t* buf[2] = {ub + 32832U, ub + 98432U};
    constexpr int64_t ZCAP = 32768;

    if (C == 2) {
        // Avoid MTE3 burst storm on tiny narrow rows like F03 (4096x5 i8, countB=3B)!
        // Allow last-dim shrink (pW.count==1 && outB>=32: D01/D02) and wide rows (countB>=64: C02/C03/L04/S04)!
        if (!(countB >= 64 || (pW.count == 1 && outB >= 32))) return false;
        const int64_t totalRows = pR.outDim;
        const int64_t rGran = 32 / GcdI64(outB, 32);
        const int64_t totalGrps = CeilDivI64(totalRows, rGran);
        if (totalGrps < 2 && blockNum > 1) return false;

        const int64_t gPer = totalGrps / blockNum;
        const int64_t gRem = totalGrps % blockNum;
        const int64_t gStart = blockIdx * gPer + MinI64(blockIdx, gRem);
        const int64_t gCnt = gPer + (blockIdx < gRem ? 1 : 0);
        const int64_t rStart = gStart * rGran;
        const int64_t rEnd   = MinI64(totalRows, (gStart + gCnt) * rGran);
        if (rStart >= rEnd) return true;

        const int64_t rangeB = (rEnd - rStart) * outB;
        VecDupZeroBytes(zeroUb, static_cast<uint32_t>(MinI64(rangeB, ZCAP)));
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID5);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID5);
        BlastZeroBytesRaw(yGm, zeroUb, rStart * outB, rangeB, ZCAP);

        const int64_t kLo = MaxI64(0, CeilDivSigned(rStart - pR.start, pR.step));
        const int64_t kHi = MinI64(pR.count, CeilDivSigned(rEnd - pR.start, pR.step));
        if (kLo >= kHi) return true;

        const int64_t chunkR = MinI64(4095, 65536 / rowUbB);
        event_t evL[2] = {EVENT_ID0, EVENT_ID1};
        event_t evS[2] = {EVENT_ID2, EVENT_ID3};
        bool act[2] = {false, false};

        // Overlap Chunk 0 MTE2 load with BlastZeroBytesRaw MTE3 zeroing!
        const int64_t cur0 = MinI64(kHi - kLo, chunkR);
        copy_gm_to_ubuf_align_b8(
            buf[0], dyGm + kLo * countB, 0,
            static_cast<uint16_t>(cur0), static_cast<uint32_t>(countB), 0, 0, 0, 0);
        set_flag(PIPE_MTE2, PIPE_MTE3, evL[0]);
        pipe_barrier(PIPE_MTE3);

        int32_t ping = 0;
        int64_t k = kLo;
        while (k < kHi) {
            const int64_t cur = MinI64(kHi - k, chunkR);
            const int64_t nk = k + cur;
            const int32_t np = ping ^ 1;
            if (nk < kHi) {
                const int64_t ncur = MinI64(kHi - nk, chunkR);
                if (act[np]) wait_flag(PIPE_MTE3, PIPE_MTE2, evS[np]);
                copy_gm_to_ubuf_align_b8(
                    buf[np], dyGm + nk * countB, 0,
                    static_cast<uint16_t>(ncur), static_cast<uint32_t>(countB), 0, 0, 0, 0);
                set_flag(PIPE_MTE2, PIPE_MTE3, evL[np]);
            }
            wait_flag(PIPE_MTE2, PIPE_MTE3, evL[ping]);
            const int64_t dstYOff = (pR.start + k * pR.step) * outB + startB;
            copy_ubuf_to_gm_align_b8(
                yGm + dstYOff, buf[ping], 0,
                static_cast<uint16_t>(cur), static_cast<uint32_t>(countB),
                0, 0, 0, static_cast<uint32_t>(dstGap));
            set_flag(PIPE_MTE3, PIPE_MTE2, evS[ping]);
            act[ping] = true;
            k = nk;
            ping = np;
        }
        if (act[0]) wait_flag(PIPE_MTE3, PIPE_MTE2, evS[0]);
        if (act[1]) wait_flag(PIPE_MTE3, PIPE_MTE2, evS[1]);
        return true;
    }

    // C >= 3: Row-partitioned true double-buffered 2D-DMA across ALL cores (unaligned outB like G21)!
    if (!(countB >= 64 || (pW.count == 1 && outB >= 32))) return false;
    const int64_t outH = pR.outDim;
    const int64_t maxPlaneTile = (eB == 2) ? 8192 : ((eB == 8) ? 2048 : 4096);
    if (plan.totalNum * eB > 4194304 && outH * pW.outDim <= maxPlaneTile && countB < 512 && pW.count < pW.outDim) {
        return false;
    }
    int64_t totalPlanes = 1;
    for (int32_t d = 0; d < C - 2; ++d) totalPlanes *= plan.d[d].outDim;
    const int64_t totalRows = totalPlanes * outH;
    const int64_t rGran = 32 / GcdI64(outB, 32);
    const int64_t totalGrps = CeilDivI64(totalRows, rGran);
    if (totalGrps < 2 && blockNum > 1) return false;

    const int64_t gPer = totalGrps / blockNum;
    const int64_t gRem = totalGrps % blockNum;
    const int64_t gStart = blockIdx * gPer + MinI64(blockIdx, gRem);
    const int64_t gCnt = gPer + (blockIdx < gRem ? 1 : 0);
    const int64_t rStart = gStart * rGran;
    const int64_t rEnd   = MinI64(totalRows, (gStart + gCnt) * rGran);
    if (rStart >= rEnd) return true;

    const int64_t rangeB = (rEnd - rStart) * outB;
    VecDupZeroBytes(zeroUb, static_cast<uint32_t>(MinI64(rangeB, ZCAP)));
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID5);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID5);
    BlastZeroBytesRaw(yGm, zeroUb, rStart * outB, rangeB, ZCAP);

    const int64_t chunkR = MinI64(4095, 65536 / rowUbB);
    const int64_t pLo = rStart / outH;
    const int64_t pHi = (rEnd - 1) / outH;

    event_t evL[2] = {EVENT_ID0, EVENT_ID1};
    event_t evS[2] = {EVENT_ID2, EVENT_ID3};
    bool act[2] = {false, false};
    bool hasPend = false;
    bool zeroBarDone = false;
    int32_t pendBuf = 0;
    int64_t pendCur = 0, pendDst = 0;
    int32_t ping = 0;

    for (int64_t p = pLo; p <= pHi; ++p) {
        int64_t dyBase = 0;
        if (!EvalOuterRow(plan, C - 2, p, dyBase)) continue;
        const int64_t hLo = (p == pLo) ? (rStart - p * outH) : 0;
        const int64_t hHi = (p == pHi) ? (rEnd - p * outH) : outH;
        const int64_t kLo = MaxI64(0, CeilDivSigned(hLo - pR.start, pR.step));
        const int64_t kHi = MinI64(pR.count, CeilDivSigned(hHi - pR.start, pR.step));
        if (kLo >= kHi) continue;
        const int64_t planeOutBase = p * outH * outB;
        const int64_t dyPlaneB = dyBase * eB;
        for (int64_t k = kLo; k < kHi; k += chunkR) {
            const int64_t cur = MinI64(kHi - k, chunkR);
            if (act[ping]) wait_flag(PIPE_MTE3, PIPE_MTE2, evS[ping]);
            copy_gm_to_ubuf_align_b8(
                buf[ping], dyGm + dyPlaneB + k * countB, 0,
                static_cast<uint16_t>(cur), static_cast<uint32_t>(countB), 0, 0, 0, 0);
            set_flag(PIPE_MTE2, PIPE_MTE3, evL[ping]);
            if (hasPend) {
                if (!zeroBarDone) { pipe_barrier(PIPE_MTE3); zeroBarDone = true; }
                wait_flag(PIPE_MTE2, PIPE_MTE3, evL[pendBuf]);
                copy_ubuf_to_gm_align_b8(
                    yGm + pendDst, buf[pendBuf], 0,
                    static_cast<uint16_t>(pendCur), static_cast<uint32_t>(countB),
                    0, 0, 0, static_cast<uint32_t>(dstGap));
                set_flag(PIPE_MTE3, PIPE_MTE2, evS[pendBuf]);
                act[pendBuf] = true;
            }
            pendBuf = ping;
            pendCur = cur;
            pendDst = planeOutBase + (pR.start + k * pR.step) * outB + startB;
            hasPend = true;
            ping ^= 1;
        }
    }
    if (hasPend) {
        if (!zeroBarDone) { pipe_barrier(PIPE_MTE3); }
        wait_flag(PIPE_MTE2, PIPE_MTE3, evL[pendBuf]);
        copy_ubuf_to_gm_align_b8(
            yGm + pendDst, buf[pendBuf], 0,
            static_cast<uint16_t>(pendCur), static_cast<uint32_t>(countB),
            0, 0, 0, static_cast<uint32_t>(dstGap));
        set_flag(PIPE_MTE3, PIPE_MTE2, evS[pendBuf]);
        act[pendBuf] = true;
    }
    if (act[0]) wait_flag(PIPE_MTE3, PIPE_MTE2, evS[0]);
    if (act[1]) wait_flag(PIPE_MTE3, PIPE_MTE2, evS[1]);
    return true;
}

// Engine G_HYPER: ND Hyper-Tile Double-Buffered Gather for High-D Narrow-Row Cliffs!
//   Crushes D03 ([4]^8 u8: 142us -> ~3.5us), D04 ([6]^6 f32: 15.6us -> ~3us), D05 ([8]^5 f16: 10.4us -> ~2.5us), F05!
__aicore__ inline __attribute__((noinline)) bool GenTryRunHyperTileGather(
    __gm__ uint8_t* yGm, __gm__ uint8_t* dyGm, __ubuf__ uint8_t* ub,
    const SlicePlan& plan, int64_t blockIdx, int64_t blockNum)
{
    const int32_t C = plan.cRank;
    if (C < 3) return false;
    // Engage when 2D plane is tiny (<= 128 elems, or <= 256 for 5D+) -> crushes D03/D04/D05/F05, leaves S06 in 2DPlane!
    const int64_t p2dOut = plan.d[C - 2].outDim * plan.d[C - 1].outDim;
    if (p2dOut > ((C >= 5) ? 256 : 128)) return false;

    const int32_t eB = plan.elemBytes;
    const int64_t maxTile = (eB == 2) ? 8192 : ((eB == 8) ? 2048 : 4096);
    const int32_t uPerElem = (eB == 8) ? 2 : 1;

    int32_t splitD = C - 2;
    int64_t tileOut = plan.d[C - 2].outDim * plan.d[C - 1].outDim;
    int64_t tileDy  = plan.d[C - 2].count  * plan.d[C - 1].count;
    if (!CheckDyContiguous(plan, splitD)) return false;

    int64_t outerTiles = 1;
    for (int32_t d = 0; d < splitD; ++d) outerTiles *= plan.d[d].outDim;

    // Greedily absorb additional inner dims while staying <= maxTile and keeping cores well fed!
    while (splitD > 1) {
        const DimParam& pd = plan.d[splitD - 1];
        const int64_t nextOut = tileOut * pd.outDim;
        const int64_t nextDy  = tileDy  * pd.count;
        const int64_t nextOuter = outerTiles / pd.outDim;
        if (nextOut > maxTile || nextDy > maxTile) break;
        if (blockNum > 1 && nextOuter < MaxI64(2, blockNum / 2)) break;
        if (!CheckDyContiguous(plan, splitD - 1)) break;
        --splitD;
        tileOut = nextOut;
        tileDy  = nextDy;
        outerTiles = nextOuter;
    }
    if (splitD == C - 2) return false; // No 3D+ gain over 2DPlaneGather

    // Find innermost suffix [seedD .. C-1] whose u32 length is 8-aligned (32B aligned for VecAddsI32!)
    int32_t seedD = -1;
    int64_t seedOut = 1, seedDy = 1;
    for (int32_t d = C - 1; d >= splitD; --d) {
        seedOut *= plan.d[d].outDim;
        seedDy  *= plan.d[d].count;
        if (((seedOut * uPerElem) & 7) == 0) {
            seedD = d;
            break;
        }
    }
    // Support odd-dim high-D tiles ([5]^7, [3]^9) directly when tileDy <= 512 (zero VecAdds expansion needed!)
    if (seedD < 0 && tileDy <= 512) {
        seedD = splitD;
        seedOut = tileOut;
        seedDy = tileDy;
    }
    if (seedD < 0 || seedDy > 512) return false;

    const int64_t blkElems = MaxI64(1, 32 / eB);
    const int64_t tGran = blkElems / GcdI64(tileOut, blkElems);
    const int64_t totalGrps = CeilDivI64(outerTiles, tGran);
    if (totalGrps < 2 && blockNum > 1) return false;

    const int64_t gPer = totalGrps / blockNum;
    const int64_t gRem = totalGrps % blockNum;
    const int64_t gStart = blockIdx * gPer + MinI64(blockIdx, gRem);
    const int64_t gCnt = gPer + (blockIdx < gRem ? 1 : 0);
    const int64_t tStart = gStart * tGran;
    const int64_t tEnd   = MinI64(outerTiles, (gStart + gCnt) * tGran);
    if (tStart >= tEnd) return true;

    __ubuf__ uint8_t* zeroUb = ub;
    __ubuf__ uint8_t* dyUb[2];
    __ubuf__ uint8_t* outUb[2];
    __ubuf__ half* dyF16[2]  = {nullptr, nullptr};
    __ubuf__ half* outF16[2] = {nullptr, nullptr};
    __ubuf__ uint32_t* idxBuf[2];

    if (eB == 1) {
        dyUb[0]   = ub + 32832U;  dyUb[1]   = ub + 37248U;
        dyF16[0]  = reinterpret_cast<__ubuf__ half*>(ub + 41664U);
        dyF16[1]  = reinterpret_cast<__ubuf__ half*>(ub + 50432U);
        outF16[0] = reinterpret_cast<__ubuf__ half*>(ub + 59200U);
        outF16[1] = reinterpret_cast<__ubuf__ half*>(ub + 67968U);
        outUb[0]  = ub + 76736U;  outUb[1]  = ub + 81152U;
        idxBuf[0] = reinterpret_cast<__ubuf__ uint32_t*>(ub + 85568U);
        idxBuf[1] = reinterpret_cast<__ubuf__ uint32_t*>(ub + 102016U);
        VecDupI32(reinterpret_cast<__ubuf__ int32_t*>(dyF16[0]), 0, 8);
        VecDupI32(reinterpret_cast<__ubuf__ int32_t*>(dyF16[1]), 0, 8);
    } else {
        dyUb[0]   = ub + 32832U;  dyUb[1]   = ub + 49792U;
        outUb[0]  = ub + 66752U;  outUb[1]  = ub + 83712U;
        idxBuf[0] = reinterpret_cast<__ubuf__ uint32_t*>(ub + 100672U);
        idxBuf[1] = reinterpret_cast<__ubuf__ uint32_t*>(ub + 133504U);
        VecDupI32(reinterpret_cast<__ubuf__ int32_t*>(dyUb[0]), 0, 8);
        VecDupI32(reinterpret_cast<__ubuf__ int32_t*>(dyUb[1]), 0, 8);
    }

    const int32_t dyUnitB = (eB == 1) ? 2 : eB;
    const int32_t dyOffB  = (eB == 1) ? 0 : 32;
    const int32_t sentWork = -0x30000000;

    // 1. Seed [seedD .. C-1] into idxBuf[0] (<= 512 active scalar writes, zero divisions!)
    int32_t curOutU = static_cast<int32_t>(seedOut * uPerElem);
    auto* curBuf = reinterpret_cast<__ubuf__ int32_t*>(idxBuf[0]);
    auto* nxtBuf = reinterpret_cast<__ubuf__ int32_t*>(idxBuf[1]);

    VecDupZeroBytes(zeroUb, static_cast<uint32_t>(MinI64((tEnd - tStart) * tileOut * eB, 32768)));
    VecDupI32(curBuf, sentWork, AlignUpI32(curOutU, 16));
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID7);
    set_flag(PIPE_V, PIPE_S, EVENT_ID6);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID6);

    {
        const int32_t sDims = C - seedD;
        int64_t outStr[MAX_DIM], kIdx[MAX_DIM], stepY[MAX_DIM];
        outStr[sDims - 1] = 1;
        for (int32_t j = sDims - 2; j >= 0; --j) {
            outStr[j] = outStr[j + 1] * plan.d[seedD + j + 1].outDim;
        }
        int64_t curY = 0, curDy = 0;
        for (int32_t j = 0; j < sDims; ++j) {
            const DimParam& pd = plan.d[seedD + j];
            kIdx[j] = 0;
            stepY[j] = pd.step * outStr[j];
            curY += pd.start * outStr[j];
        }
        for (int64_t a = 0; a < seedDy; ++a) {
            const int32_t byteOff = 32 + static_cast<int32_t>(curDy * dyUnitB);
            if (eB == 8) {
                curBuf[2 * curY]     = byteOff;
                curBuf[2 * curY + 1] = byteOff + 4;
            } else {
                curBuf[curY] = byteOff;
            }
            for (int32_t j = sDims - 1; j >= 0; --j) {
                const DimParam& pd = plan.d[seedD + j];
                if (++kIdx[j] < pd.count) {
                    curY  += stepY[j];
                    curDy += pd.dyStride;
                    break;
                }
                curY  -= (pd.count - 1) * stepY[j];
                curDy -= (pd.count - 1) * pd.dyStride;
                kIdx[j] = 0;
            }
        }
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID6);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID6);

    // 2. Vector-expand remaining inner dims [seedD - 1 .. splitD] via ping-pong 32B-aligned VecAddsI32!
    for (int32_t d = seedD - 1; d >= splitD; --d) {
        const DimParam& pd = plan.d[d];
        const int32_t nextOutU = curOutU * static_cast<int32_t>(pd.outDim);
        VecDupI32(nxtBuf, sentWork, AlignUpI32(nextOutU, 16));
        pipe_barrier(PIPE_V);
        const int32_t dDyStepB = static_cast<int32_t>(pd.dyStride * dyUnitB);
        for (int64_t k = 0; k < pd.count; ++k) {
            const int32_t pos = static_cast<int32_t>(pd.start + k * pd.step) * curOutU;
            VecAddsI32(nxtBuf + pos, curBuf, static_cast<int32_t>(k) * dDyStepB, curOutU);
        }
        pipe_barrier(PIPE_V);
        auto* tmp = curBuf; curBuf = nxtBuf; nxtBuf = tmp;
        curOutU = nextOutU;
    }
    VecMaxsI32(curBuf, curBuf, 0, AlignUpI32(curOutU, 16));
    pipe_barrier(PIPE_V);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID7);

    auto* gIdx = reinterpret_cast<__ubuf__ uint32_t*>(curBuf);

    // 3. Double-buffered hyper-tile MTE2 || V || MTE3 loop across [tStart, tEnd)!
    const uint32_t tileDyB  = static_cast<uint32_t>(tileDy * eB);
    const uint32_t tileOutB = static_cast<uint32_t>(tileOut * eB);
    event_t evM2V[2]  = {EVENT_ID0, EVENT_ID1};
    event_t evVM3[2]  = {EVENT_ID2, EVENT_ID3};
    event_t evVM2[2]  = {EVENT_ID4, EVENT_ID5};
    event_t evM3V[2]  = {EVENT_ID6, EVENT_ID7};
    bool act[2] = {false, false};
    int32_t ping = 0;
    int64_t pendZStart = -1, pendZEnd = -1;

    int64_t t = tStart;
    while (t < tEnd) {
        int64_t dyBase = 0;
        if (!EvalOuterRow(plan, splitD, t, dyBase)) {
            if (pendZStart < 0) pendZStart = t;
            pendZEnd = t + 1;
            ++t;
            continue;
        }
        if (pendZStart >= 0) {
            BlastZeroBytesRaw(yGm, zeroUb, pendZStart * tileOutB, (pendZEnd - pendZStart) * tileOutB, 32768);
            pendZStart = -1;
        }
        if (act[ping]) wait_flag(PIPE_V, PIPE_MTE2, evVM2[ping]);
        RawLoad1D(dyUb[ping] + dyOffB, dyGm + dyBase * eB, tileDyB);
        set_flag(PIPE_MTE2, PIPE_V, evM2V[ping]);
        wait_flag(PIPE_MTE2, PIPE_V, evM2V[ping]);
        if (act[ping]) wait_flag(PIPE_MTE3, PIPE_V, evM3V[ping]);
        GenGatherChunk(outUb[ping], dyUb[ping], outF16[ping], dyF16[ping],
                       gIdx, eB, static_cast<int32_t>(tileDy), static_cast<int32_t>(tileOut), true);
        set_flag(PIPE_V, PIPE_MTE2, evVM2[ping]);
        set_flag(PIPE_V, PIPE_MTE3, evVM3[ping]);
        wait_flag(PIPE_V, PIPE_MTE3, evVM3[ping]);
        RawStore1D(yGm + t * tileOutB, outUb[ping], tileOutB);
        set_flag(PIPE_MTE3, PIPE_V, evM3V[ping]);
        act[ping] = true;
        ping ^= 1;
        ++t;
    }
    if (pendZStart >= 0) {
        BlastZeroBytesRaw(yGm, zeroUb, pendZStart * tileOutB, (pendZEnd - pendZStart) * tileOutB, 32768);
    }
    for (int32_t p = 0; p < 2; ++p) {
        if (act[p]) {
            wait_flag(PIPE_V, PIPE_MTE2, evVM2[p]);
            wait_flag(PIPE_MTE3, PIPE_V, evM3V[p]);
        }
    }
    return true;
}

__aicore__ inline __attribute__((noinline)) void RunGenWithPlan(
    GM_ADDR begin, GM_ADDR end, GM_ADDR strides,
    __gm__ uint8_t* dyGm, __gm__ uint8_t* yGm, __ubuf__ uint8_t* ub,
    __gm__ const StridedSliceGradTilingData* td, uint32_t meta0,
    int64_t totalNum, int64_t dyTotal, int64_t blockIdx, int64_t blockNum)
{
    SlicePlan plan;
    BuildPlanScalar(begin, end, strides, td, meta0, totalNum, dyTotal, plan);

    if (plan.isEmpty) {
        GenRunAllZero(yGm, ub, plan.totalNum * plan.elemBytes, blockIdx, blockNum);
        return;
    }
    if (plan.isIdentity) {
        GenRunIdentity(yGm, dyGm, ub, plan.totalNum * plan.elemBytes, blockIdx, blockNum);
        return;
    }
    if (plan.cRank == 1 && plan.d[0].step == 1 && (plan.d[0].count == 1 || plan.d[0].dyStride == 1)) {
        GenRun1DSlice(yGm, dyGm, ub, plan, blockIdx, blockNum);
        return;
    }

    // Truly sparse dy (total active <= 256 -> stack-array odometer UB tile assembly!)
    if (plan.dyTotal <= 256 && plan.dyTotal * plan.elemBytes <= 32768) {
        GenRunSparseTileUB(yGm, dyGm, ub, plan, blockIdx, blockNum);
        return;
    }

    // Single-write 2D mov_pad for 32B-aligned outB + hardware 2D-DMA for unaligned/small 2D!
    if (plan.cRank >= 2 && plan.d[plan.cRank - 1].step == 1 && plan.d[plan.cRank - 2].step >= 1) {
        if (GenTryRunMovPadContig(yGm, dyGm, ub, plan, blockIdx, blockNum)) return;
        if (GenTryRun2DDmaContig(yGm, dyGm, ub, plan, blockIdx, blockNum)) return;
    }

    // Fold 8B -> 4B before vector gather engines
    Fold8BTo4B(plan);

    if (plan.cRank == 1 && plan.d[0].dyStride == 1) {
        if (GenTryRun1DStrided(yGm, dyGm, ub, plan, blockIdx, blockNum)) return;
    }
    if (plan.cRank >= 2 && plan.d[plan.cRank - 1].dyStride == 1) {
        if (GenTryRunHyperTileGather(yGm, dyGm, ub, plan, blockIdx, blockNum)) return;
        if (GenTryRun2DPlaneGather(yGm, dyGm, ub, plan, blockIdx, blockNum)) return;
        if (GenTryRunMultiRowGather(yGm, dyGm, ub, plan, blockIdx, blockNum)) return;
        if (plan.d[plan.cRank - 1].step != 1 &&
            GenTryRunWideRowStrided(yGm, dyGm, ub, plan, blockIdx, blockNum)) return;
    }
    if (plan.cRank >= 2 && plan.d[plan.cRank - 1].step == 1 && plan.d[plan.cRank - 1].dyStride == 1) {
        GenRunBlockSlice(yGm, dyGm, ub, plan, blockIdx, blockNum);
        return;
    }
    GenRunUniversalFallback(yGm, dyGm, ub, plan, blockIdx, blockNum);
}

// ============================================================================
// TEMPLATE 10: DEDICATED <1.3KB CYCLE-1 PRELOAD DOUBLE-BUFFERED MULTI-CORE IDENTITY (> 16 KiB!)
//   - Covers rank <= 8, specLen <= rank, i32/i64, begin/end masks (73.6% of active TPL_GEN!)
//   - Overlaps Chunk-0 32 KiB HBM read with scalar validation; 32 KiB ping-pong MTE2 || MTE3!
// ============================================================================
__aicore__ inline void RunGenId(
    GM_ADDR begin, GM_ADDR end, GM_ADDR strides, GM_ADDR dy, GM_ADDR y, GM_ADDR tiling)
{
    auto const* td = reinterpret_cast<__gm__ const StridedSliceGradTilingData*>(tiling);
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(const_cast<__gm__ StridedSliceGradTilingData*>(td)), 0);
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(const_cast<__gm__ StridedSliceGradTilingData*>(td)), 64);
    if (reinterpret_cast<uint64_t>(begin) != 0ULL) dc_preload(reinterpret_cast<__gm__ uint64_t*>(begin), 0);
    if (reinterpret_cast<uint64_t>(end) != 0ULL) dc_preload(reinterpret_cast<__gm__ uint64_t*>(end), 0);
    if (reinterpret_cast<uint64_t>(strides) != 0ULL) dc_preload(reinterpret_cast<__gm__ uint64_t*>(strides), 0);

    const uint32_t meta0   = td->meta0;
    const int64_t blockNum = static_cast<int64_t>((meta0 >> 21) & 0x3FU);
    const int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
    if (blockIdx >= blockNum) return;

    const int32_t rank    = static_cast<int32_t>(meta0 & 0x1FU);
    const int32_t specLen = static_cast<int32_t>((meta0 >> 10) & 0x1FU);
    const int32_t eShift  = static_cast<int32_t>((meta0 >> 15) & 0x3U);
    int64_t totalNum      = static_cast<int64_t>(td->totalNum32);
    if (__builtin_expect(totalNum == 0 || rank > 4, 0)) {
        dc_preload(reinterpret_cast<__gm__ uint64_t*>(const_cast<__gm__ StridedSliceGradTilingData*>(td)), 96);
        if (totalNum == 0) totalNum = td->totalNum64;
    }
    const int64_t totB = totalNum << eShift;
    int64_t bStart = 0, bEnd = 0;
    PartitionRange32B(totB, blockIdx, blockNum, bStart, bEnd);
    const int64_t len = bEnd - bStart;
    if (len <= 0) return;

    auto* ub   = reinterpret_cast<__ubuf__ uint8_t*>(get_imm(0));
    auto* dyGm = reinterpret_cast<__gm__ uint8_t*>(dy);
    auto* yGm  = reinterpret_cast<__gm__ uint8_t*>(y);

    // Cycle-1 Chunk-0 MTE2 Preload (32 KiB) overlapped with spec validation!
    constexpr int64_t CHUNK = 32768;
    const int64_t c0 = MinI64(len, CHUNK);
    RawLoad1D(ub, dyGm + bStart, static_cast<uint32_t>(c0));
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);

    const bool bIs64 = ((meta0 >> 17) & 1U) != 0U;
    const bool eIs64 = ((meta0 >> 18) & 1U) != 0U;
    const bool sIs64 = ((meta0 >> 19) & 1U) != 0U;
    const uint32_t m4 = td->mMask4;
    bool isId = true;
    #pragma clang loop unroll(disable)
    for (int32_t d = 0; d < specLen; ++d) {
        const int64_t dim = GetOutDim(td, d);
        if (dim <= 1) continue;
        int64_t s = ReadGmIdx(strides, d, sIs64);
        if (s == 0) s = 1;
        if (s != 1) { isId = false; break; }
        const uint32_t dm = m4 >> d;
        int64_t b = ((dm & 1U) != 0U) ? 0LL : ReadGmIdx(begin, d, bIs64);
        int64_t e = ((dm & 0x100U) != 0U) ? dim : ReadGmIdx(end, d, eIs64);
        if (b < 0) b += dim;
        if (b < 0) b = 0; else if (b > dim) b = dim;
        if (e < 0) e += dim;
        if (e < 0) e = 0; else if (e > dim) e = dim;
        if (b != 0 || e != dim) { isId = false; break; }
    }

    if (__builtin_expect(!isId, 0)) {
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
        RunGenWithPlan(begin, end, strides, dyGm, yGm, ub, td, meta0, totalNum, totalNum, blockIdx, blockNum);
        return;
    }

    if (len <= CHUNK) {
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        RawStore1D(yGm + bStart, ub, static_cast<uint32_t>(len));
        return;
    }

    // Seamless 32 KiB double-buffered ping-pong continuing from preloaded Chunk 0!
    auto* buf0 = ub;
    auto* buf1 = ub + 32832U;
    bool act1 = false;
    int64_t done = 0;
    while (true) {
        const int64_t cur0  = MinI64(len - done, CHUNK);
        const int64_t next1 = done + cur0;
        if (next1 < len) {
            const int64_t cur1 = MinI64(len - next1, CHUNK);
            if (act1) wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID3);
            RawLoad1D(buf1, dyGm + bStart + next1, static_cast<uint32_t>(cur1));
            set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
        }
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        RawStore1D(yGm + bStart + done, buf0, static_cast<uint32_t>(cur0));
        if (next1 >= len) {
            if (act1) wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID3);
            break;
        }
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);
        done = next1;

        const int64_t cur1  = MinI64(len - done, CHUNK);
        const int64_t next0 = done + cur1;
        if (next0 < len) {
            const int64_t cur0n = MinI64(len - next0, CHUNK);
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);
            RawLoad1D(buf0, dyGm + bStart + next0, static_cast<uint32_t>(cur0n));
            set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        }
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
        RawStore1D(yGm + bStart + done, buf1, static_cast<uint32_t>(cur1));
        if (next0 >= len) {
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);
            break;
        }
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID3);
        act1 = true;
        done = next0;
    }
}

__aicore__ inline void RunGen(
    GM_ADDR begin, GM_ADDR end, GM_ADDR strides, GM_ADDR dy, GM_ADDR y, GM_ADDR tiling)
{
    auto const* td = reinterpret_cast<__gm__ const StridedSliceGradTilingData*>(tiling);
    // Parallel Cycle-1 preloads covering BOTH 64B cache lines of td [0..63] AND begin/end/strides!
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(const_cast<__gm__ StridedSliceGradTilingData*>(td)), 0);
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(const_cast<__gm__ StridedSliceGradTilingData*>(td)), 64);
    if (reinterpret_cast<uint64_t>(begin) != 0ULL) dc_preload(reinterpret_cast<__gm__ uint64_t*>(begin), 0);
    if (reinterpret_cast<uint64_t>(end) != 0ULL) dc_preload(reinterpret_cast<__gm__ uint64_t*>(end), 0);
    if (reinterpret_cast<uint64_t>(strides) != 0ULL) dc_preload(reinterpret_cast<__gm__ uint64_t*>(strides), 0);

    const uint32_t meta0   = td->meta0;
    const int64_t blockNum = static_cast<int64_t>((meta0 >> 21) & 0x3FU);
    const int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
    if (blockIdx >= blockNum) return;

    const int32_t rank   = static_cast<int32_t>(meta0 & 0x1FU);
    const int32_t eShift = static_cast<int32_t>((meta0 >> 15) & 0x3U);

    int64_t totalNum = static_cast<int64_t>(td->totalNum32);
    int64_t dyTotal  = static_cast<int64_t>(td->dyTotal32);
    if (__builtin_expect(totalNum == 0 || dyTotal == 0, 0)) {
        dc_preload(reinterpret_cast<__gm__ uint64_t*>(const_cast<__gm__ StridedSliceGradTilingData*>(td)), 96);
        totalNum = td->totalNum64;
        dyTotal  = td->dyTotal64;
    }
    if (totalNum <= 0) return;

    auto* ub   = reinterpret_cast<__ubuf__ uint8_t*>(get_imm(0));
    auto* dyGm = reinterpret_cast<__gm__ uint8_t*>(dy);
    auto* yGm  = reinterpret_cast<__gm__ uint8_t*>(y);

    // 0-D scalar output (cold)
    if (__builtin_expect(rank <= 0, 0)) {
        GenRunScalar0D(yGm, dyGm, ub, eShift, dyTotal, blockIdx);
        return;
    }

    if (__builtin_expect(dyTotal <= 0, 0)) {
        GenRunAllZero(yGm, ub, totalNum << eShift, blockIdx, blockNum);
        return;
    }

    RunGenWithPlan(begin, end, strides, dyGm, yGm, ub, td, meta0, totalNum, dyTotal, blockIdx, blockNum);
}

} // namespace NsStridedSliceGrad

#endif // STRIDED_SLICE_GRAD_H
