#ifndef SYNCBATCHNORMGATHERSTATS_H
#define SYNCBATCHNORMGATHERSTATS_H

#include "kernel_operator.h"
#include "sync_batch_norm_gather_stats_tiling_data.h"
#include "sync_batch_norm_gather_stats_tiling_key.h"

namespace NsSyncBatchNormGatherStats {

__aicore__ inline float BitsToFloat(uint32_t u)
{
    union { uint32_t u; float f; } c;
    c.u = u;
    return c.f;
}

__aicore__ inline float MakeF32Inf()
{
    union { uint32_t u; float f; } c;
    c.u = 0x7F800000U;
    return c.f;
}

__aicore__ inline bool IsPow2PosF32(float x)
{
    union { uint32_t u; float f; } c;
    c.f = x;
    return (c.u > 0U) && (c.u < 0x7F800000U) && ((c.u & 0x007FFFFFU) == 0U);
}

__aicore__ inline void Split12(float x, float& hi, float& lo)
{
    union { uint32_t u; float f; } c;
    c.f = x;
    c.u &= 0xFFFFF000U;
    hi = c.f;
    lo = x - hi;
}

__aicore__ inline void TwoProd(float a, float b, float& p, float& e)
{
    p = a * b;
    float ah, al, bh, bl;
    Split12(a, ah, al);
    Split12(b, bh, bl);
    e = ((ah * bh - p) + ah * bl + al * bh) + al * bl;
}

__aicore__ inline void FastTwoSum(float a, float b, float& s, float& e)
{
    s = a + b;
    e = b - (s - a);
}

struct ExactCoef {
    float tHi, tLo, tHiA, tHiB;
    float sHi, sLo, sHiA, sHiB;
    bool valid;
};

__aicore__ inline float ReadSampleCountFromUb(__ubuf__ const int32_t* ubCnt, bool isI64)
{
    int32_t lo = ubCnt[0];
    float n = static_cast<float>(lo);
    if (isI64) {
        int32_t hi = ubCnt[1];
        if (hi != 0 || lo < 0) {
            float loF = static_cast<float>(lo);
            if (lo < 0) loF += 4294967296.0f;
            n = static_cast<float>(hi) * 4294967296.0f + loF;
        }
    }
    return n;
}

__aicore__ inline void BuildExactCoef(float n, float momHi, float momLo,
                                      float sHi, uint32_t sLoBits, uint32_t sHiABits, ExactCoef& ec)
{
    ec.valid = false;
    if (__builtin_expect(n > 1.0f && n < 16777216.0f, 1)) {
        float nm1 = n - 1.0f;
        float uHi = n / nm1;
        float uP, uE;
        TwoProd(uHi, nm1, uP, uE);
        float uLo = ((n - uP) - uE) / nm1;
        float p, e;
        TwoProd(momHi, uHi, p, e);
        float q = e + (momHi * uLo + momLo * uHi);
        FastTwoSum(p, q, ec.tHi, ec.tLo);
        Split12(ec.tHi, ec.tHiA, ec.tHiB);
        float sHiA = BitsToFloat(sHiABits);
        ec.sHi = sHi;
        ec.sLo = BitsToFloat(sLoBits);
        ec.sHiA = sHiA;
        ec.sHiB = sHi - sHiA;
        ec.valid = true;
    }
}

__aicore__ inline void BuildExactCoef(float n, float momHi, float momLo, ExactCoef& ec)
{
    ec.valid = false;
    if (n > 1.0f && n < 16777216.0f) {
        float nm1 = n - 1.0f;
        float uHi = n / nm1;
        float uP, uE;
        TwoProd(uHi, nm1, uP, uE);
        float uLo = ((n - uP) - uE) / nm1;
        float p, e;
        TwoProd(momHi, uHi, p, e);
        float q = e + (momHi * uLo + momLo * uHi);
        FastTwoSum(p, q, ec.tHi, ec.tLo);
        Split12(ec.tHi, ec.tHiA, ec.tHiB);
        float s0 = 1.0f - momHi;
        float sErr = -momHi - (s0 - 1.0f);
        FastTwoSum(s0, sErr - momLo, ec.sHi, ec.sLo);
        Split12(ec.sHi, ec.sHiA, ec.sHiB);
        ec.valid = true;
    }
}

static __aicore__ inline float NoOptF(float x) { volatile float t = x; return t; }

__aicore__ inline float ExactNewVarOne(float v, float vr, const ExactCoef& ec)
{
    union { uint32_t u; float f; } cv;
    cv.f = v;
    cv.u &= 0xFFFFF000U;
    float vh = cv.f;
    float vl = v - vh;
    float aHi = NoOptF(v * ec.tHi);
    float p0 = NoOptF(vh * ec.tHiA);
    float aE = ((NoOptF(p0 - aHi) + vh * ec.tHiB) + vl * ec.tHiA) + vl * ec.tHiB;
    float aLo = aE + v * ec.tLo;
    float b1 = NoOptF(vr * ec.sHiA);
    float b2 = vr * ec.sHiB;
    float bHi = NoOptF(b1 + b2);
    float bLo = (b2 - NoOptF(bHi - b1)) + vr * ec.sLo;
    float s = NoOptF(aHi + bHi);
    float bb = NoOptF(s - aHi);
    float t = NoOptF(s - bb);
    float err = ((aHi - t) + (bHi - bb)) + (aLo + bLo);
    return static_cast<float>(static_cast<half>(NoOptF(s + err)));
}

// 7 槽位零别名向量 Dekker 内核体（供 RunTinyExactLeaf 内联 1-repeat 与 RunBulk 慢回退共用）
template <bool FusedBi, bool BiFp32>
static __aicore__ __attribute__((always_inline)) inline void DekkerNewVarVec7Body(
    __ubuf__ float* dstNv, __ubuf__ float* varRes, __ubuf__ float* vrF,
    __ubuf__ float* s0, __ubuf__ float* s1, __ubuf__ float* s2, __ubuf__ float* s3,
    __ubuf__ float* s4, __ubuf__ float* s5, __ubuf__ float* s6,
    __ubuf__ uint32_t* ubSplitMask, uint8_t rep, ExactCoef ec,
    __ubuf__ float* biSrc = nullptr, __ubuf__ half* biHalf = nullptr, __ubuf__ float* biDstF = nullptr)
{
    set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
    vand(reinterpret_cast<__ubuf__ uint16_t*>(s0),
         reinterpret_cast<__ubuf__ uint16_t*>(varRes),
         reinterpret_cast<__ubuf__ uint16_t*>(ubSplitMask), rep, 1, 1, 1, 8, 8, 0);
    set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
    pipe_barrier(PIPE_V);
    vsub(s1, varRes, s0, rep, 1, 1, 1, 8, 8, 8);
    vmuls(s2, varRes, ec.tHi, rep, 1, 1, 8, 8);
    vmuls(s3, s0, ec.tHiA, rep, 1, 1, 8, 8);
    vmuls(s4, s0, ec.tHiB, rep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vmuls(s5, s1, ec.tHiA, rep, 1, 1, 8, 8);
    vmuls(s6, s1, ec.tHiB, rep, 1, 1, 8, 8);
    vsub(s3, s3, s2, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(s4, s4, s5, rep, 1, 1, 1, 8, 8, 8);
    vmuls(s5, varRes, ec.tLo, rep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(s3, s3, s4, rep, 1, 1, 1, 8, 8, 8);
    vadd(s6, s6, s5, rep, 1, 1, 1, 8, 8, 8);
    vmuls(s0, vrF, ec.sHiA, rep, 1, 1, 8, 8);
    vmuls(s1, vrF, ec.sHiB, rep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(s3, s3, s6, rep, 1, 1, 1, 8, 8, 8); // aLo=s3, aHi=s2
    vmuls(s4, vrF, ec.sLo, rep, 1, 1, 8, 8);
    vadd(s5, s0, s1, rep, 1, 1, 1, 8, 8, 8); // bHi=s5
    pipe_barrier(PIPE_V);
    vsub(s6, s5, s0, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(s6, s1, s6, rep, 1, 1, 1, 8, 8, 8);
    vadd(s0, s2, s5, rep, 1, 1, 1, 8, 8, 8); // s=s0
    pipe_barrier(PIPE_V);
    vadd(s6, s6, s4, rep, 1, 1, 1, 8, 8, 8); // bLo=s6
    vsub(s1, s0, s2, rep, 1, 1, 1, 8, 8, 8); // bb=s1
    pipe_barrier(PIPE_V);
    vsub(s4, s0, s1, rep, 1, 1, 1, 8, 8, 8); // t=s4
    vsub(s5, s5, s1, rep, 1, 1, 1, 8, 8, 8); // eb=s5
    vadd(s3, s3, s6, rep, 1, 1, 1, 8, 8, 8); // aLo+bLo=s3
    pipe_barrier(PIPE_V);
    vsub(s2, s2, s4, rep, 1, 1, 1, 8, 8, 8); // ea=s2
    vadd(s3, s3, s5, rep, 1, 1, 1, 8, 8, 8); // eb+(aLo+bLo)=s3
    pipe_barrier(PIPE_V);
    vadd(s2, s2, s3, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(s0, s0, s2, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    auto* hDst = reinterpret_cast<__ubuf__ half*>(s6);
    vconv_f322f16(hDst, s0, rep, 1, 1, 4, 8);
    if constexpr (FusedBi) {
        vconv_f322f16(biHalf, biSrc, rep, 1, 1, 4, 8);
    }
    pipe_barrier(PIPE_V);
    vconv_f162f32(dstNv, hDst, rep, 1, 1, 8, 4);
    if constexpr (FusedBi && BiFp32) {
        vconv_f162f32(biDstF, biHalf, rep, 1, 1, 8, 4);
    }
}

static __aicore__ __attribute__((noinline)) void DekkerNewVarVec7(
    __ubuf__ float* dstNv, __ubuf__ float* varRes, __ubuf__ float* vrF,
    __ubuf__ float* s0, __ubuf__ float* s1, __ubuf__ float* s2, __ubuf__ float* s3,
    __ubuf__ float* s4, __ubuf__ float* s5, __ubuf__ float* s6,
    __ubuf__ uint32_t* ubSplitMask, uint8_t rep, ExactCoef ec)
{
    DekkerNewVarVec7Body<false, false>(dstNv, varRes, vrF, s0, s1, s2, s3, s4, s5, s6, ubSplitMask, rep, ec);
}

// 抽离慢路径：单遍收集坏位（<=32 走标量 Dekker，>32 立即早退转向量 Dekker），缩小 RunBulk I-cache 体积
static __aicore__ __attribute__((noinline)) void FilterFixSlowPath(
    __ubuf__ float* outNv, __ubuf__ float* fSq, __ubuf__ float* fVr,
    __ubuf__ float* fSum, __ubuf__ float* fMn,
    __ubuf__ float* ubT0, __ubuf__ float* ubT1, __ubuf__ float* ubT2, __ubuf__ float* ubT3,
    __ubuf__ half* ubHalf, __ubuf__ uint32_t* ubSplitMask, __ubuf__ uint64_t* ubMask,
    uint8_t rep, uint32_t curNum, bool fullTile, bool relMte2, ExactCoef ec)
{
    uint16_t badIdx[32];
    uint32_t badCnt = 0U;
    bool tooMany = false;
    for (uint32_t w = 0U; w < static_cast<uint32_t>(rep); ++w) {
        const uint32_t baseIdx = w << 6;
        uint64_t m = ~ubMask[w];
        if (!fullTile && (baseIdx + 64U > curNum)) {
            m &= ((1ULL << (curNum - baseIdx)) - 1ULL);
        }
        while (m != 0ULL) {
            if (badCnt == 32U) {
                tooMany = true;
                break;
            }
            uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(m));
            badIdx[badCnt++] = static_cast<uint16_t>(baseIdx + bit);
            m &= (m - 1ULL);
        }
        if (tooMany) break;
    }
    if (tooMany) {
        DekkerNewVarVec7(outNv, fSq, fVr, fSum, fMn, ubT0, ubT1, ubT2, ubT3,
                         reinterpret_cast<__ubuf__ float*>(ubHalf), ubSplitMask, rep, ec);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    } else if (badCnt > 0U) {
        for (uint32_t k = 0U; k < badCnt; ++k) {
            uint32_t idx = static_cast<uint32_t>(badIdx[k]);
            outNv[idx] = ExactNewVarOne(fSq[idx], fVr[idx], ec);
        }
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID2);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID2);
        if (relMte2) {
            set_flag(PIPE_S, PIPE_MTE2, EVENT_ID2);
            wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID2);
        }
    }
}

template <typename T>
__aicore__ inline void CopyGm2Ub(__ubuf__ T* dst, __gm__ const T* src, uint32_t elems, bool aligned32)
{
    uint32_t bytes = elems * static_cast<uint32_t>(sizeof(T));
    if (aligned32) {
        copy_gm_to_ubuf(dst, const_cast<__gm__ T*>(src), 0, 1, bytes >> 5, 0, 0);
    } else if constexpr (sizeof(T) == 4) {
        copy_gm_to_ubuf_align_b32(dst, const_cast<__gm__ T*>(src), 0, 1, bytes, 0, 0, 0, 0);
    } else {
        copy_gm_to_ubuf_align_b16(dst, const_cast<__gm__ T*>(src), 0, 1, bytes, 0, 0, 0, 0);
    }
}

template <typename T>
__aicore__ inline void CopyUb2Gm(__gm__ T* dst, __ubuf__ const T* src, uint32_t elems, bool aligned32)
{
    uint32_t bytes = elems * static_cast<uint32_t>(sizeof(T));
    if (aligned32) {
        copy_ubuf_to_gm(dst, const_cast<__ubuf__ T*>(src), 0, 1, bytes >> 5, 0, 0);
    } else if constexpr (sizeof(T) == 4) {
        copy_ubuf_to_gm_align_b32(dst, const_cast<__ubuf__ T*>(src), 0, 1, bytes, 0, 0, 0, 0);
    } else {
        copy_ubuf_to_gm_align_b16(dst, const_cast<__ubuf__ T*>(src), 0, 1, bytes, 0, 0, 0, 0);
    }
}

// 极小 C 纯叶子直线 Vector 核：0 函数调用、0 栈帧、0 分支、仅读 Cache Line 0
template <typename T>
__aicore__ __attribute__((always_inline)) inline void RunTinyLeaf(
    GM_ADDR total_sum, GM_ADDR total_square_sum, GM_ADDR sample_count,
    GM_ADDR mean, GM_ADDR variance, GM_ADDR batch_mean, GM_ADDR batch_invstd,
    GM_ADDR new_mean, GM_ADDR new_variance, GM_ADDR tiling)
{
    auto const* td = reinterpret_cast<__gm__ const SyncBatchNormGatherStatsTilingData*>(tiling);
    uint32_t bytesT = td->bytesT;
    uint32_t bytesF = td->bytesF;
    float momHi = td->momentumHi;
    float oneMinusHi = td->oneMinusHi;
    float eps = td->eps;

    auto* ubSum  = reinterpret_cast<__ubuf__ float*>(get_imm(0));
    auto* ubSq   = reinterpret_cast<__ubuf__ float*>(get_imm(256));
    auto* ubMn   = reinterpret_cast<__ubuf__ float*>(get_imm(512));
    auto* ubVr   = reinterpret_cast<__ubuf__ float*>(get_imm(768));
    auto* ubHalf = reinterpret_cast<__ubuf__ half*>(get_imm(1024));
    auto* ubOut0 = reinterpret_cast<__ubuf__ float*>(get_imm(1536));
    auto* ubOut1 = reinterpret_cast<__ubuf__ float*>(get_imm(1792));
    auto* ubOut2 = reinterpret_cast<__ubuf__ float*>(get_imm(2048));
    auto* ubOut3 = reinterpret_cast<__ubuf__ float*>(get_imm(2304));
    auto* ubT0   = reinterpret_cast<__ubuf__ float*>(get_imm(2560));
    auto* ubT1   = reinterpret_cast<__ubuf__ float*>(get_imm(2816));
    auto* ubN    = reinterpret_cast<__ubuf__ float*>(get_imm(3072));
    auto* ubOne  = reinterpret_cast<__ubuf__ float*>(get_imm(3328));

    auto* ubCnt  = reinterpret_cast<__ubuf__ int32_t*>(get_imm(3584));
    copy_gm_to_ubuf_align_b32(ubCnt, reinterpret_cast<__gm__ int32_t*>(sample_count), 0, 1, 4, 0, 0, 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    if constexpr (sizeof(T) == 4) {
        copy_gm_to_ubuf_align_b32(ubSum, reinterpret_cast<__gm__ float*>(total_sum), 0, 1, bytesT, 0, 0, 0, 0);
        copy_gm_to_ubuf_align_b32(ubSq, reinterpret_cast<__gm__ float*>(total_square_sum), 0, 1, bytesT, 0, 0, 0, 0);
        copy_gm_to_ubuf_align_b32(ubMn, reinterpret_cast<__gm__ float*>(mean), 0, 1, bytesT, 0, 0, 0, 0);
        copy_gm_to_ubuf_align_b32(ubVr, reinterpret_cast<__gm__ float*>(variance), 0, 1, bytesT, 0, 0, 0, 0);
    } else {
        copy_gm_to_ubuf_align_b16(ubHalf, reinterpret_cast<__gm__ half*>(total_sum), 0, 1, bytesT, 0, 0, 0, 0);
        copy_gm_to_ubuf_align_b16(ubHalf + 64, reinterpret_cast<__gm__ half*>(total_square_sum), 0, 1, bytesT, 0, 0, 0, 0);
        copy_gm_to_ubuf_align_b16(ubHalf + 128, reinterpret_cast<__gm__ half*>(mean), 0, 1, bytesT, 0, 0, 0, 0);
        copy_gm_to_ubuf_align_b16(ubHalf + 192, reinterpret_cast<__gm__ half*>(variance), 0, 1, bytesT, 0, 0, 0, 0);
    }
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
    vector_dup(ubOne, 1.0f, 1, 1, 1, 8, 0);
    // 先压入不依赖 sample_count 的 PIPE_V 预处理，与 Scalar 等待 MTE2 及标量 fdiv 跨流水线重叠
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    if constexpr (sizeof(T) == 4) {
        vconv_f322f16(ubHalf, ubSum, 4, 1, 1, 4, 8);
        pipe_barrier(PIPE_V);
    }
    vconv_f162f32(ubSum, ubHalf, 4, 1, 1, 8, 4);
    pipe_barrier(PIPE_V);
    vmuls(ubT0, ubMn, oneMinusHi, 2, 1, 1, 8, 8);

    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    float n = static_cast<float>(ubCnt[0]);
    vector_dup(ubN, n, 1, 1, 1, 8, 0);
    pipe_barrier(PIPE_V);

    vdiv(ubSum, ubSum, ubN, 2, 1, 1, 1, 8, 8, 0);
    pipe_barrier(PIPE_V);

    vmul(ubOut1, ubSum, ubSum, 1, 1, 1, 1, 8, 8, 8);
    vmuls(ubOut2, ubSum, momHi, 1, 1, 1, 8, 8);
    vconv_f322f16(ubHalf, ubSum, 1, 1, 1, 4, 8);
    pipe_barrier(PIPE_V);

    vsub(ubSq, ubSq, ubOut1, 1, 1, 1, 1, 8, 8, 8);
    vadd(ubOut2, ubT0, ubOut2, 1, 1, 1, 1, 8, 8, 8);
    if constexpr (sizeof(T) == 4) {
        vconv_f162f32(ubOut0, ubHalf, 1, 1, 1, 8, 4);
    }
    pipe_barrier(PIPE_V);

    vadds(ubOut1, ubSq, eps, 1, 1, 1, 8, 8);
    vconv_f322f16(ubHalf + 128, ubOut2, 1, 1, 1, 4, 8);
    // 标量除法下沉至 vdiv->vmul->vsub->vadds 发射之后，完全藏入 PIPE_V 飞行阴影
    float unbias = (n == 1.0f) ? (MakeF32Inf() * momHi) : ((n / (n - 1.0f)) * momHi);
    vmuls(ubOut3, ubSq, unbias, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);

    vsqrt(ubOut1, ubOut1, 1, 1, 1, 8, 8);
    vadd(ubOut3, ubT1, ubOut3, 1, 1, 1, 1, 8, 8, 8);
    vconv_f162f32(ubOut2, ubHalf + 128, 1, 1, 1, 8, 4);
    pipe_barrier(PIPE_V);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);

    vdiv(ubOut1, ubOne, ubOut1, 1, 1, 1, 1, 8, 8, 8);
    vconv_f322f16(ubHalf + 192, ubOut3, 1, 1, 1, 4, 8);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    if constexpr (sizeof(T) == 4) {
        copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ float*>(batch_mean), ubOut0, 0, 1, bytesT, 0, 0, 0, 0);
    } else {
        copy_ubuf_to_gm_align_b16(reinterpret_cast<__gm__ half*>(batch_mean), ubHalf, 0, 1, bytesT, 0, 0, 0, 0);
    }
    copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ float*>(new_mean), ubOut2, 0, 1, bytesF, 0, 0, 0, 0);
    pipe_barrier(PIPE_V);

    vconv_f322f16(ubHalf + 64, ubOut1, 1, 1, 1, 4, 8);
    vconv_f162f32(ubOut3, ubHalf + 192, 1, 1, 1, 8, 4);
    if constexpr (sizeof(T) == 4) {
        pipe_barrier(PIPE_V);
        vconv_f162f32(ubOut1, ubHalf + 64, 1, 1, 1, 8, 4);
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    if constexpr (sizeof(T) == 4) {
        copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ float*>(batch_invstd), ubOut1, 0, 1, bytesT, 0, 0, 0, 0);
    } else {
        copy_ubuf_to_gm_align_b16(reinterpret_cast<__gm__ half*>(batch_invstd), ubHalf + 64, 0, 1, bytesT, 0, 0, 0, 0);
    }
    copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ float*>(new_variance), ubOut3, 0, 1, bytesF, 0, 0, 0, 0);
}

// 极小 C 精确 Dekker 纯叶子核（1 <= C <= 64, exactMom，兼容 i32/i64）：
// BuildExactCoef 与 4 输入 DMA 并行重叠，直接无分支执行 1-repeat 硬件 Dekker（零过滤、零 V->S 同步、仅读 Cache Line 0）
template <typename T>
__aicore__ __attribute__((always_inline)) inline void RunTinyExactLeaf(
    GM_ADDR total_sum, GM_ADDR total_square_sum, GM_ADDR sample_count,
    GM_ADDR mean, GM_ADDR variance, GM_ADDR batch_mean, GM_ADDR batch_invstd,
    GM_ADDR new_mean, GM_ADDR new_variance, GM_ADDR tiling)
{
    auto const* td = reinterpret_cast<__gm__ const SyncBatchNormGatherStatsTilingData*>(tiling);
    uint32_t bytesT = td->bytesT;
    uint32_t bytesF = td->bytesF;
    float momHi = td->momentumHi;
    float oneMinusHi = td->oneMinusHi;
    float eps = td->eps;
    float momLo = td->momentumLo;
    uint32_t cntBytes = td->ubFactor;
    bool isI64 = (cntBytes == 8U);
    uint64_t packedS = static_cast<uint64_t>(td->blockFactor);
    uint32_t sLoBits = static_cast<uint32_t>(packedS & 0xFFFFFFFFULL);
    uint32_t sHiABits = static_cast<uint32_t>(packedS >> 32);

    auto* ubSum  = reinterpret_cast<__ubuf__ float*>(get_imm(0));
    auto* ubSq   = reinterpret_cast<__ubuf__ float*>(get_imm(256));
    auto* ubMn   = reinterpret_cast<__ubuf__ float*>(get_imm(512));
    auto* ubVr   = reinterpret_cast<__ubuf__ float*>(get_imm(768));
    auto* ubHalf = reinterpret_cast<__ubuf__ half*>(get_imm(1024));
    auto* ubOut0 = reinterpret_cast<__ubuf__ float*>(get_imm(1536));
    auto* ubOut1 = reinterpret_cast<__ubuf__ float*>(get_imm(1792));
    auto* ubOut2 = reinterpret_cast<__ubuf__ float*>(get_imm(2048));
    auto* ubOut3 = reinterpret_cast<__ubuf__ float*>(get_imm(2304));
    auto* ubT0   = reinterpret_cast<__ubuf__ float*>(get_imm(2560));
    auto* ubT1   = reinterpret_cast<__ubuf__ float*>(get_imm(2816));
    auto* ubN    = reinterpret_cast<__ubuf__ float*>(get_imm(3072));
    auto* ubOne  = reinterpret_cast<__ubuf__ float*>(get_imm(3328));
    auto* ubCnt  = reinterpret_cast<__ubuf__ int32_t*>(get_imm(3584));
    auto* ubSplitMask = reinterpret_cast<__ubuf__ uint32_t*>(get_imm(3840));
    auto* sBase  = reinterpret_cast<__ubuf__ float*>(get_imm(4096));

    copy_gm_to_ubuf_align_b32(ubCnt, reinterpret_cast<__gm__ int32_t*>(sample_count), 0, 1, cntBytes, 0, 0, 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    if constexpr (sizeof(T) == 4) {
        copy_gm_to_ubuf_align_b32(ubSum, reinterpret_cast<__gm__ float*>(total_sum), 0, 1, bytesT, 0, 0, 0, 0);
        copy_gm_to_ubuf_align_b32(ubSq, reinterpret_cast<__gm__ float*>(total_square_sum), 0, 1, bytesT, 0, 0, 0, 0);
        copy_gm_to_ubuf_align_b32(ubMn, reinterpret_cast<__gm__ float*>(mean), 0, 1, bytesT, 0, 0, 0, 0);
        copy_gm_to_ubuf_align_b32(ubVr, reinterpret_cast<__gm__ float*>(variance), 0, 1, bytesT, 0, 0, 0, 0);
    } else {
        copy_gm_to_ubuf_align_b16(ubHalf, reinterpret_cast<__gm__ half*>(total_sum), 0, 1, bytesT, 0, 0, 0, 0);
        copy_gm_to_ubuf_align_b16(ubHalf + 64, reinterpret_cast<__gm__ half*>(total_square_sum), 0, 1, bytesT, 0, 0, 0, 0);
        copy_gm_to_ubuf_align_b16(ubHalf + 128, reinterpret_cast<__gm__ half*>(mean), 0, 1, bytesT, 0, 0, 0, 0);
        copy_gm_to_ubuf_align_b16(ubHalf + 192, reinterpret_cast<__gm__ half*>(variance), 0, 1, bytesT, 0, 0, 0, 0);
    }
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    uint32_t splitMask = 0xFFFFF000U;
    set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
    vector_dup(ubOne, 1.0f, 1, 1, 1, 8, 0);
    vector_dup(ubSplitMask, splitMask, 1, 1, 1, 8, 0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    if constexpr (sizeof(T) == 4) {
        vconv_f322f16(ubHalf, ubSum, 4, 1, 1, 4, 8);
        pipe_barrier(PIPE_V);
    }
    vconv_f162f32(ubSum, ubHalf, 4, 1, 1, 8, 4);
    pipe_barrier(PIPE_V);
    vmuls(ubT0, ubMn, oneMinusHi, 2, 1, 1, 8, 8);

    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    float n = ReadSampleCountFromUb(ubCnt, isI64);
    vector_dup(ubN, n, 1, 1, 1, 8, 0);
    pipe_barrier(PIPE_V);

    vdiv(ubSum, ubSum, ubN, 2, 1, 1, 1, 8, 8, 0);
    pipe_barrier(PIPE_V);

    vmul(ubOut1, ubSum, ubSum, 1, 1, 1, 1, 8, 8, 8);
    vmuls(ubOut2, ubSum, momHi, 1, 1, 1, 8, 8);
    vconv_f322f16(ubHalf, ubSum, 1, 1, 1, 4, 8);
    pipe_barrier(PIPE_V);

    vsub(ubSq, ubSq, ubOut1, 1, 1, 1, 1, 8, 8, 8);
    vadd(ubOut2, ubT0, ubOut2, 1, 1, 1, 1, 8, 8, 8);
    if constexpr (sizeof(T) == 4) {
        vconv_f162f32(ubOut0, ubHalf, 1, 1, 1, 8, 4);
    }
    pipe_barrier(PIPE_V);

    vadds(ubOut1, ubSq, eps, 1, 1, 1, 8, 8);
    vconv_f322f16(ubHalf + 128, ubOut2, 1, 1, 1, 4, 8);
    pipe_barrier(PIPE_V);

    vsqrt(ubOut1, ubOut1, 1, 1, 1, 8, 8);
    vconv_f162f32(ubOut2, ubHalf + 128, 1, 1, 1, 8, 4);
    pipe_barrier(PIPE_V);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);

    vdiv(ubOut1, ubOne, ubOut1, 1, 1, 1, 1, 8, 8, 8);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    if constexpr (sizeof(T) == 4) {
        copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ float*>(batch_mean), ubOut0, 0, 1, bytesT, 0, 0, 0, 0);
    } else {
        copy_ubuf_to_gm_align_b16(reinterpret_cast<__gm__ half*>(batch_mean), ubHalf, 0, 1, bytesT, 0, 0, 0, 0);
    }
    copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ float*>(new_mean), ubOut2, 0, 1, bytesF, 0, 0, 0, 0);
    // 将 BuildExactCoef（双标量除法 + TwoProd）全部下沉至 7 拍主干 PIPE_V 与 bm/nm DMA 发射之后
    ExactCoef ec;
    BuildExactCoef(n, momHi, momLo, oneMinusHi, sLoBits, sHiABits, ec);
    if (__builtin_expect(ec.valid, 1)) {
        DekkerNewVarVec7Body<true, (sizeof(T) == 4)>(
            ubOut3, ubSq, ubVr,
            sBase, sBase + 64, sBase + 128, sBase + 192, sBase + 256, sBase + 320, sBase + 384,
            ubSplitMask, 1, ec, ubOut1, ubHalf + 64, ubOut1);
    } else {
        float unbias = (n == 1.0f) ? (MakeF32Inf() * td->momentum) : ((n / (n - 1.0f)) * momHi);
        vmuls(ubOut3, ubSq, unbias, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vconv_f322f16(ubHalf + 64, ubOut1, 1, 1, 1, 4, 8);
        vadd(ubOut3, ubT1, ubOut3, 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vconv_f322f16(ubHalf + 192, ubOut3, 1, 1, 1, 4, 8);
        if constexpr (sizeof(T) == 4) {
            vconv_f162f32(ubOut1, ubHalf + 64, 1, 1, 1, 8, 4);
        }
        pipe_barrier(PIPE_V);
        vconv_f162f32(ubOut3, ubHalf + 192, 1, 1, 1, 8, 4);
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    if constexpr (sizeof(T) == 4) {
        copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ float*>(batch_invstd), ubOut1, 0, 1, bytesT, 0, 0, 0, 0);
    } else {
        copy_ubuf_to_gm_align_b16(reinterpret_cast<__gm__ half*>(batch_invstd), ubHalf + 64, 0, 1, bytesT, 0, 0, 0, 0);
    }
    copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ float*>(new_variance), ubOut3, 0, 1, bytesF, 0, 0, 0, 0);
}

// 小 C 纯叶子直线 Vector 核（1..64 i64 及 65..511 i32/i64，且 !exactMom）：
// 零循环、零 BL、零双缓冲、零 Dekker、仅读 Cache Line 0、全立即数 UB 偏移
template <typename T>
__aicore__ __attribute__((always_inline)) inline void RunSmallLeaf(
    GM_ADDR total_sum, GM_ADDR total_square_sum, GM_ADDR sample_count,
    GM_ADDR mean, GM_ADDR variance, GM_ADDR batch_mean, GM_ADDR batch_invstd,
    GM_ADDR new_mean, GM_ADDR new_variance, GM_ADDR tiling)
{
    auto const* td = reinterpret_cast<__gm__ const SyncBatchNormGatherStatsTilingData*>(tiling);
    uint32_t bytesT = td->bytesT;
    uint32_t bytesF = td->bytesF;
    float momHi = td->momentumHi;
    float oneMinusHi = td->oneMinusHi;
    float eps = td->eps;
    uint32_t cntBytes = td->ubFactor;
    bool isI64 = (cntBytes == 8U);
    uint8_t rep = static_cast<uint8_t>(((bytesF >> 2) + 63U) >> 6);

    auto* ubSum  = reinterpret_cast<__ubuf__ float*>(get_imm(0));
    auto* ubSq   = reinterpret_cast<__ubuf__ float*>(get_imm(2048));
    auto* ubMn   = reinterpret_cast<__ubuf__ float*>(get_imm(4096));
    auto* ubVr   = reinterpret_cast<__ubuf__ float*>(get_imm(6144));
    auto* ubHalf = reinterpret_cast<__ubuf__ half*>(get_imm(8192));
    auto* ubOut0 = reinterpret_cast<__ubuf__ float*>(get_imm(12288));
    auto* ubOut1 = reinterpret_cast<__ubuf__ float*>(get_imm(14336));
    auto* ubOut2 = reinterpret_cast<__ubuf__ float*>(get_imm(16384));
    auto* ubOut3 = reinterpret_cast<__ubuf__ float*>(get_imm(18432));
    auto* ubT0   = reinterpret_cast<__ubuf__ float*>(get_imm(20480));
    auto* ubT1   = reinterpret_cast<__ubuf__ float*>(get_imm(22528));
    auto* ubN    = reinterpret_cast<__ubuf__ float*>(get_imm(24576));
    auto* ubOne  = reinterpret_cast<__ubuf__ float*>(get_imm(24832));
    auto* ubCnt  = reinterpret_cast<__ubuf__ int32_t*>(get_imm(25088));

    copy_gm_to_ubuf_align_b32(ubCnt, reinterpret_cast<__gm__ int32_t*>(sample_count), 0, 1, cntBytes, 0, 0, 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    if constexpr (sizeof(T) == 4) {
        copy_gm_to_ubuf_align_b32(ubSum, reinterpret_cast<__gm__ float*>(total_sum), 0, 1, bytesT, 0, 0, 0, 0);
        copy_gm_to_ubuf_align_b32(ubSq, reinterpret_cast<__gm__ float*>(total_square_sum), 0, 1, bytesT, 0, 0, 0, 0);
        copy_gm_to_ubuf_align_b32(ubMn, reinterpret_cast<__gm__ float*>(mean), 0, 1, bytesT, 0, 0, 0, 0);
        copy_gm_to_ubuf_align_b32(ubVr, reinterpret_cast<__gm__ float*>(variance), 0, 1, bytesT, 0, 0, 0, 0);
    } else {
        copy_gm_to_ubuf_align_b16(ubHalf, reinterpret_cast<__gm__ half*>(total_sum), 0, 1, bytesT, 0, 0, 0, 0);
        copy_gm_to_ubuf_align_b16(ubHalf + 512, reinterpret_cast<__gm__ half*>(total_square_sum), 0, 1, bytesT, 0, 0, 0, 0);
        copy_gm_to_ubuf_align_b16(ubHalf + 1024, reinterpret_cast<__gm__ half*>(mean), 0, 1, bytesT, 0, 0, 0, 0);
        copy_gm_to_ubuf_align_b16(ubHalf + 1536, reinterpret_cast<__gm__ half*>(variance), 0, 1, bytesT, 0, 0, 0, 0);
    }
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
    vector_dup(ubOne, 1.0f, 1, 1, 1, 8, 0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    if constexpr (sizeof(T) == 4) {
        vconv_f322f16(ubHalf, ubSum, rep, 1, 1, 4, 8);
        vconv_f322f16(ubHalf + 512, ubSq, rep, 1, 1, 4, 8);
        vconv_f322f16(ubHalf + 1024, ubMn, rep, 1, 1, 4, 8);
        vconv_f322f16(ubHalf + 1536, ubVr, rep, 1, 1, 4, 8);
        pipe_barrier(PIPE_V);
    }
    vconv_f162f32(ubSum, ubHalf, rep, 1, 1, 8, 4);
    vconv_f162f32(ubSq, ubHalf + 512, rep, 1, 1, 8, 4);
    vconv_f162f32(ubMn, ubHalf + 1024, rep, 1, 1, 8, 4);
    vconv_f162f32(ubVr, ubHalf + 1536, rep, 1, 1, 8, 4);
    pipe_barrier(PIPE_V);
    vmuls(ubT0, ubMn, oneMinusHi, rep, 1, 1, 8, 8);
    vmuls(ubT1, ubVr, oneMinusHi, rep, 1, 1, 8, 8);

    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    float n = ReadSampleCountFromUb(ubCnt, isI64);
    vector_dup(ubN, n, 1, 1, 1, 8, 0);
    pipe_barrier(PIPE_V);

    vdiv(ubSum, ubSum, ubN, rep, 1, 1, 1, 8, 8, 0);
    vdiv(ubSq, ubSq, ubN, rep, 1, 1, 1, 8, 8, 0);
    pipe_barrier(PIPE_V);

    vmul(ubOut1, ubSum, ubSum, rep, 1, 1, 1, 8, 8, 8);
    vmuls(ubOut2, ubSum, momHi, rep, 1, 1, 8, 8);
    vconv_f322f16(ubHalf, ubSum, rep, 1, 1, 4, 8);
    pipe_barrier(PIPE_V);

    vsub(ubSq, ubSq, ubOut1, rep, 1, 1, 1, 8, 8, 8);
    vadd(ubOut2, ubT0, ubOut2, rep, 1, 1, 1, 8, 8, 8);
    if constexpr (sizeof(T) == 4) {
        vconv_f162f32(ubOut0, ubHalf, rep, 1, 1, 8, 4);
    }
    pipe_barrier(PIPE_V);

    vadds(ubOut1, ubSq, eps, rep, 1, 1, 8, 8);
    vconv_f322f16(ubHalf + 1024, ubOut2, rep, 1, 1, 4, 8);
    float unbias = (n == 1.0f) ? (MakeF32Inf() * momHi) : ((n / (n - 1.0f)) * momHi);
    vmuls(ubOut3, ubSq, unbias, rep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);

    vsqrt(ubOut1, ubOut1, rep, 1, 1, 8, 8);
    vadd(ubOut3, ubT1, ubOut3, rep, 1, 1, 1, 8, 8, 8);
    vconv_f162f32(ubOut2, ubHalf + 1024, rep, 1, 1, 8, 4);
    pipe_barrier(PIPE_V);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);

    vdiv(ubOut1, ubOne, ubOut1, rep, 1, 1, 1, 8, 0, 8);
    vconv_f322f16(ubHalf + 1536, ubOut3, rep, 1, 1, 4, 8);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    if constexpr (sizeof(T) == 4) {
        copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ float*>(batch_mean), ubOut0, 0, 1, bytesT, 0, 0, 0, 0);
    } else {
        copy_ubuf_to_gm_align_b16(reinterpret_cast<__gm__ half*>(batch_mean), ubHalf, 0, 1, bytesT, 0, 0, 0, 0);
    }
    copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ float*>(new_mean), ubOut2, 0, 1, bytesF, 0, 0, 0, 0);
    pipe_barrier(PIPE_V);

    vconv_f322f16(ubHalf + 512, ubOut1, rep, 1, 1, 4, 8);
    vconv_f162f32(ubOut3, ubHalf + 1536, rep, 1, 1, 8, 4);
    if constexpr (sizeof(T) == 4) {
        pipe_barrier(PIPE_V);
        vconv_f162f32(ubOut1, ubHalf + 512, rep, 1, 1, 8, 4);
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    if constexpr (sizeof(T) == 4) {
        copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ float*>(batch_invstd), ubOut1, 0, 1, bytesT, 0, 0, 0, 0);
    } else {
        copy_ubuf_to_gm_align_b16(reinterpret_cast<__gm__ half*>(batch_invstd), ubHalf + 512, 0, 1, bytesT, 0, 0, 0, 0);
    }
    copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ float*>(new_variance), ubOut3, 0, 1, bytesF, 0, 0, 0, 0);
}

// 中/大 C 裸双缓冲 Vector 核：DMA 读 sample_count（无 40 核 dcci 广播风暴）+
// Vector vand 256B->32B 掩码归约（4 次并发标量读）+ 7 槽位零别名向量 Dekker 兜底
template <typename T>
__aicore__ __attribute__((always_inline)) inline void RunBulk(
    GM_ADDR total_sum, GM_ADDR total_square_sum, GM_ADDR sample_count,
    GM_ADDR mean, GM_ADDR variance, GM_ADDR batch_mean, GM_ADDR batch_invstd,
    GM_ADDR new_mean, GM_ADDR new_variance, GM_ADDR tiling)
{
    auto const* td = reinterpret_cast<__gm__ const SyncBatchNormGatherStatsTilingData*>(tiling);
    const int64_t totalNum = td->totalNum;
    if (totalNum <= 0) return;
    const int64_t blockIdx = static_cast<int64_t>(AscendC::GetBlockIdx());
    const int64_t bigCore = static_cast<int64_t>(td->bigCoreNum);
    const int64_t bigF = td->blockFactor;
    const int64_t smallF = td->tailBlockFactor;
    const int64_t offset = (blockIdx < bigCore)
        ? (blockIdx * bigF)
        : (bigCore * bigF + (blockIdx - bigCore) * smallF);
    if (offset >= totalNum) return;
    const int64_t myLen = (blockIdx < bigCore) ? bigF : smallF;
    const int64_t remain = (totalNum - offset < myLen) ? (totalNum - offset) : myLen;
    if (remain <= 0) return;

    const uint32_t ubl = td->ubFactor;
    const uint32_t fBytes = ubl * 4U;
    const uint32_t tBytes = ubl * static_cast<uint32_t>(sizeof(T));
    const uint32_t hBytes = ubl * 2U;

    auto* gmSum = reinterpret_cast<__gm__ const T*>(total_sum);
    auto* gmSq  = reinterpret_cast<__gm__ const T*>(total_square_sum);
    auto* gmMn  = reinterpret_cast<__gm__ const T*>(mean);
    auto* gmVr  = reinterpret_cast<__gm__ const T*>(variance);
    auto* gmBm  = reinterpret_cast<__gm__ T*>(batch_mean);
    auto* gmBi  = reinterpret_cast<__gm__ T*>(batch_invstd);
    auto* gmNm  = reinterpret_cast<__gm__ float*>(new_mean);
    auto* gmNv  = reinterpret_cast<__gm__ float*>(new_variance);

    uint32_t curOff = 0U;
    __ubuf__ T* inBuf[2];
    inBuf[0] = reinterpret_cast<__ubuf__ T*>(get_imm(0) + curOff); curOff += 4U * tBytes;
    inBuf[1] = reinterpret_cast<__ubuf__ T*>(get_imm(0) + curOff); curOff += 4U * tBytes;

    __ubuf__ T* outTBuf[2];
    __ubuf__ float* outFBuf[2];
    outTBuf[0] = reinterpret_cast<__ubuf__ T*>(get_imm(0) + curOff); curOff += 2U * tBytes;
    outFBuf[0] = reinterpret_cast<__ubuf__ float*>(get_imm(0) + curOff); curOff += 2U * fBytes;
    outTBuf[1] = reinterpret_cast<__ubuf__ T*>(get_imm(0) + curOff); curOff += 2U * tBytes;
    outFBuf[1] = reinterpret_cast<__ubuf__ float*>(get_imm(0) + curOff); curOff += 2U * fBytes;

    __ubuf__ float* fWorkBase = nullptr;
    if constexpr (sizeof(T) == 2) {
        fWorkBase = reinterpret_cast<__ubuf__ float*>(get_imm(0) + curOff);
        curOff += 4U * fBytes;
    }
    auto* ubT0   = reinterpret_cast<__ubuf__ float*>(get_imm(0) + curOff); curOff += fBytes;
    auto* ubT1   = reinterpret_cast<__ubuf__ float*>(get_imm(0) + curOff); curOff += fBytes;
    auto* ubT2   = reinterpret_cast<__ubuf__ float*>(get_imm(0) + curOff); curOff += fBytes;
    auto* ubT3   = reinterpret_cast<__ubuf__ float*>(get_imm(0) + curOff); curOff += fBytes;
    auto* ubHalf = reinterpret_cast<__ubuf__ half*>(get_imm(0) + curOff);
    curOff += (sizeof(T) == 4) ? (4U * hBytes) : (2U * hBytes);
    auto* ubN    = reinterpret_cast<__ubuf__ float*>(get_imm(0) + curOff); curOff += 256U;
    auto* ubOne  = reinterpret_cast<__ubuf__ float*>(get_imm(0) + curOff); curOff += 256U;
    auto* ubMinNorm = reinterpret_cast<__ubuf__ float*>(get_imm(0) + curOff); curOff += 256U;
    auto* ubExpMask = reinterpret_cast<__ubuf__ uint32_t*>(get_imm(0) + curOff); curOff += 256U;
    auto* ubSplitMask = reinterpret_cast<__ubuf__ uint32_t*>(get_imm(0) + curOff); curOff += 256U;
    auto* ubMask = reinterpret_cast<__ubuf__ uint64_t*>(get_imm(0) + curOff); curOff += 256U;
    auto* ubRed  = reinterpret_cast<__ubuf__ uint64_t*>(get_imm(0) + curOff); curOff += 256U;
    auto* ubCnt  = reinterpret_cast<__ubuf__ int32_t*>(get_imm(0) + curOff);

    const uint32_t flags = td->flags;
    const bool isI64 = (flags & 1U) != 0U;
    const bool needExact = (flags & 4U) != 0U;
    copy_gm_to_ubuf_align_b32(ubCnt, reinterpret_cast<__gm__ int32_t*>(sample_count), 0, 1, isI64 ? 8U : 4U, 0, 0, 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);

    constexpr uint32_t kAlignElem = (sizeof(T) == 4) ? 8U : 16U;
    const int64_t tiles = (remain <= static_cast<int64_t>(ubl)) ? 1 : ((remain + static_cast<int64_t>(ubl) - 1) / static_cast<int64_t>(ubl));

    auto issueCopyIn = [&](int64_t gmOff, uint32_t num, int32_t slot) __aicore__ {
        const bool al = ((num & (kAlignElem - 1U)) == 0U);
        __ubuf__ T* dst = inBuf[slot];
        CopyGm2Ub(dst, gmSum + gmOff, num, al);
        CopyGm2Ub(dst + ubl, gmSq + gmOff, num, al);
        CopyGm2Ub(dst + 2U * ubl, gmMn + gmOff, num, al);
        CopyGm2Ub(dst + 3U * ubl, gmVr + gmOff, num, al);
        set_flag(PIPE_MTE2, PIPE_V, slot == 0 ? EVENT_ID0 : EVENT_ID1);
    };

    int64_t curGmOff = offset;
    uint32_t curNum = static_cast<uint32_t>((remain < static_cast<int64_t>(ubl)) ? remain : static_cast<int64_t>(ubl));
    issueCopyIn(curGmOff, curNum, 0);

    float momHi = td->momentumHi;
    float momLo = td->momentumLo;
    float oneMinusHi = td->oneMinusHi;
    float eps = td->eps;

    set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
    vector_dup(ubOne, 1.0f, 1, 1, 1, 8, 0);
    if (needExact) {
        float minNorm = 1.220703125e-4f; // 2^-13 (0x39000000): 经 (u-1)&0x7F800000 乘 2^-11 得精确 min half-ulp
        uint32_t expMask = 0x7F800000U;
        uint32_t splitMask = 0xFFFFF000U;
        uint32_t allOnes = 0xFFFFFFFFU;
        vector_dup(ubMinNorm, minNorm, 1, 1, 1, 8, 0);
        vector_dup(ubExpMask, expMask, 1, 1, 1, 8, 0);
        vector_dup(ubSplitMask, splitMask, 1, 1, 1, 8, 0);
        vector_dup(reinterpret_cast<__ubuf__ uint32_t*>(ubMask), allOnes, 1, 1, 1, 8, 0);
    }

    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
    float n = ReadSampleCountFromUb(ubCnt, isI64);
    const bool pow2N = IsPow2PosF32(n);
    float invN = pow2N ? (1.0f / n) : 0.0f;
    ExactCoef ec;
    ec.valid = false;
    if (needExact) {
        BuildExactCoef(n, momHi, momLo, ec);
    }
    float tFast = ec.valid ? ec.tHi : ((n == 1.0f) ? (MakeF32Inf() * td->momentum) : ((n / (n - 1.0f)) * momHi));
    float sFast = ec.valid ? ec.sHi : oneMinusHi;
    vector_dup(ubN, n, 1, 1, 1, 8, 0);

    const uint8_t repFull = static_cast<uint8_t>(ubl >> 6);
    for (int64_t i = 0; i < tiles; ++i) {
        const int32_t cur = static_cast<int32_t>(i & 1);
        const int32_t nxt = cur ^ 1;
        const event_t evCur = (cur == 0) ? EVENT_ID0 : EVENT_ID1;
        const event_t evNxt = (nxt == 0) ? EVENT_ID0 : EVENT_ID1;
        const bool hasNext = (i + 1 < tiles);
        const int64_t nxtGmOff = curGmOff + static_cast<int64_t>(curNum);
        const int64_t nxtRem = remain - (nxtGmOff - offset);
        const uint32_t nxtNum = hasNext
            ? static_cast<uint32_t>((nxtRem < static_cast<int64_t>(ubl)) ? nxtRem : static_cast<int64_t>(ubl))
            : 0U;

        if (hasNext) {
            if (i >= 1) wait_flag(PIPE_V, PIPE_MTE2, evNxt);
            issueCopyIn(nxtGmOff, nxtNum, nxt);
        }

        const uint8_t rep = static_cast<uint8_t>((curNum + 63U) >> 6);
        const bool fullTile = (curNum == ubl);
        const bool fullRep = (rep == repFull);

        __ubuf__ float* fSum;
        if constexpr (sizeof(T) == 4) fSum = inBuf[cur];
        else fSum = fWorkBase;
        __ubuf__ float* fSq = fSum + ubl;
        __ubuf__ float* fMn = fSum + 2U * ubl;
        __ubuf__ float* fVr = fSum + 3U * ubl;

        wait_flag(PIPE_MTE2, PIPE_V, evCur);
        if constexpr (sizeof(T) == 4) {
            if (fullRep) {
                uint8_t r4 = static_cast<uint8_t>(repFull * 4U);
                vconv_f322f16(ubHalf, fSum, r4, 1, 1, 4, 8);
                pipe_barrier(PIPE_V);
                vconv_f162f32(fSum, ubHalf, r4, 1, 1, 8, 4);
            } else {
                vconv_f322f16(ubHalf, fSum, rep, 1, 1, 4, 8);
                vconv_f322f16(ubHalf + ubl, fSq, rep, 1, 1, 4, 8);
                vconv_f322f16(ubHalf + 2U * ubl, fMn, rep, 1, 1, 4, 8);
                vconv_f322f16(ubHalf + 3U * ubl, fVr, rep, 1, 1, 4, 8);
                pipe_barrier(PIPE_V);
                vconv_f162f32(fSum, ubHalf, rep, 1, 1, 8, 4);
                vconv_f162f32(fSq, ubHalf + ubl, rep, 1, 1, 8, 4);
                vconv_f162f32(fMn, ubHalf + 2U * ubl, rep, 1, 1, 8, 4);
                vconv_f162f32(fVr, ubHalf + 3U * ubl, rep, 1, 1, 8, 4);
            }
        } else {
            if (fullRep) {
                vconv_f162f32(fSum, inBuf[cur], static_cast<uint8_t>(repFull * 4U), 1, 1, 8, 4);
            } else {
                vconv_f162f32(fSum, inBuf[cur], rep, 1, 1, 8, 4);
                vconv_f162f32(fSq, inBuf[cur] + ubl, rep, 1, 1, 8, 4);
                vconv_f162f32(fMn, inBuf[cur] + 2U * ubl, rep, 1, 1, 8, 4);
                vconv_f162f32(fVr, inBuf[cur] + 3U * ubl, rep, 1, 1, 8, 4);
            }
            if (i + 2 < tiles) set_flag(PIPE_V, PIPE_MTE2, evCur);
        }
        pipe_barrier(PIPE_V);

        if (i >= 2) wait_flag(PIPE_MTE3, PIPE_V, evCur);
        __ubuf__ T* outBm = outTBuf[cur];
        __ubuf__ T* outBi = outTBuf[cur] + ubl;
        __ubuf__ float* outNm = outFBuf[cur];
        __ubuf__ float* outNv = outFBuf[cur] + ubl;

        if (pow2N) {
            if (fullRep) vmuls(fSum, fSum, invN, static_cast<uint8_t>(repFull * 2U), 1, 1, 8, 8);
            else { vmuls(fSum, fSum, invN, rep, 1, 1, 8, 8); vmuls(fSq, fSq, invN, rep, 1, 1, 8, 8); }
        } else {
            if (fullRep) vdiv(fSum, fSum, ubN, static_cast<uint8_t>(repFull * 2U), 1, 1, 1, 8, 8, 0);
            else { vdiv(fSum, fSum, ubN, rep, 1, 1, 1, 8, 8, 0); vdiv(fSq, fSq, ubN, rep, 1, 1, 1, 8, 8, 0); }
        }
        vmuls(fMn, fMn, oneMinusHi, rep, 1, 1, 8, 8);
        vmuls(ubT1, fVr, sFast, rep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);

        vmul(ubT0, fSum, fSum, rep, 1, 1, 1, 8, 8, 8);
        vmuls(ubT2, fSum, momHi, rep, 1, 1, 8, 8);
        if constexpr (sizeof(T) == 4) vconv_f322f16(ubHalf, fSum, rep, 1, 1, 4, 8);
        else vconv_f322f16(outBm, fSum, rep, 1, 1, 4, 8);
        pipe_barrier(PIPE_V);

        vsub(fSq, fSq, ubT0, rep, 1, 1, 1, 8, 8, 8);
        vadd(fMn, fMn, ubT2, rep, 1, 1, 1, 8, 8, 8);
        if constexpr (sizeof(T) == 4) vconv_f162f32(outBm, ubHalf, rep, 1, 1, 8, 4);
        pipe_barrier(PIPE_V);

        vadds(ubT2, fSq, eps, rep, 1, 1, 8, 8);
        vmuls(ubT0, fSq, tFast, rep, 1, 1, 8, 8);
        vconv_f322f16(ubHalf, fMn, rep, 1, 1, 4, 8);
        pipe_barrier(PIPE_V);

        vsqrt(ubT2, ubT2, rep, 1, 1, 8, 8);
        vadd(ubT3, ubT0, ubT1, rep, 1, 1, 1, 8, 8, 8);
        vconv_f162f32(outNm, ubHalf, rep, 1, 1, 8, 4);
        pipe_barrier(PIPE_V);

        vdiv(ubT2, ubOne, ubT2, rep, 1, 1, 1, 8, 0, 8);
        vconv_f322f16(ubHalf + ubl, ubT3, rep, 1, 1, 4, 8);
        pipe_barrier(PIPE_V);

        vconv_f162f32(outNv, ubHalf + ubl, rep, 1, 1, 8, 4);
        if constexpr (sizeof(T) == 4) vconv_f322f16(ubHalf, ubT2, rep, 1, 1, 4, 8);
        else vconv_f322f16(outBi, ubT2, rep, 1, 1, 4, 8);

        const bool alT = ((curNum & (kAlignElem - 1U)) == 0U);
        const bool alF = ((curNum & 7U) == 0U);

        if (ec.valid) {
            float errScale = 1.9371509552001953e-7f; // 2^-22 = 4 * 2^-24 (> 3.02 * 2^-24 严格上界)
            float halfScale = 4.8828125e-4f;        // 2^-11
            int32_t negOne = -1;
            vabs(ubT0, ubT0, rep, 1, 1, 8, 8);
            vabs(ubT1, ubT1, rep, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            if constexpr (sizeof(T) == 4) {
                vconv_f162f32(outBi, ubHalf, rep, 1, 1, 8, 4);
            }
            set_flag(PIPE_V, PIPE_MTE3, evCur);
            vsub(ubT3, ubT3, outNv, rep, 1, 1, 1, 8, 8, 8);
            vadd(ubT0, ubT0, ubT1, rep, 1, 1, 1, 8, 8, 8);
            vabs(ubT1, outNv, rep, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vabs(ubT3, ubT3, rep, 1, 1, 8, 8);
            vmuls(ubT0, ubT0, errScale, rep, 1, 1, 8, 8);
            vmax(ubT1, ubT1, ubMinNorm, rep, 1, 1, 1, 8, 8, 0);
            pipe_barrier(PIPE_V);
            vadd(ubT0, ubT3, ubT0, rep, 1, 1, 1, 8, 8, 8);
            vadds(reinterpret_cast<__ubuf__ int32_t*>(ubT1),
                  reinterpret_cast<__ubuf__ int32_t*>(ubT1), negOne, rep, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
            vand(reinterpret_cast<__ubuf__ uint16_t*>(ubT1),
                 reinterpret_cast<__ubuf__ uint16_t*>(ubT1),
                 reinterpret_cast<__ubuf__ uint16_t*>(ubExpMask), rep, 1, 1, 1, 8, 8, 0);
            set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            pipe_barrier(PIPE_V);
            vmuls(ubT1, ubT1, halfScale, rep, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vcmpv_gt(reinterpret_cast<__ubuf__ uint8_t*>(ubMask), ubT1, ubT0, rep, 1, 1, 1, 1, 8, 8);
            if (__builtin_expect(fullTile, 1)) {
                auto* m16 = reinterpret_cast<__ubuf__ uint16_t*>(ubMask);
                auto* r16 = reinterpret_cast<__ubuf__ uint16_t*>(ubRed);
                pipe_barrier(PIPE_V);
                vand(r16, m16, m16 + 64, 1, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                set_vector_mask(0ULL, 0x00000000FFFFFFFFULL);
                vand(r16, r16, r16 + 32, 1, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                set_vector_mask(0ULL, 0x000000000000FFFFULL);
                vand(r16, r16, r16 + 16, 1, 1, 1, 1, 8, 8, 8);
                set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            }
            set_flag(PIPE_V, PIPE_S, EVENT_ID0);
            // 与 PIPE_V Filtered 校验及 V->S 同步并行，提前写出 bm/bi/nm（占输出带宽 75%）
            wait_flag(PIPE_V, PIPE_MTE3, evCur);
            CopyUb2Gm(gmBm + curGmOff, outBm, curNum, alT);
            CopyUb2Gm(gmBi + curGmOff, outBi, curNum, alT);
            CopyUb2Gm(gmNm + curGmOff, outNm, curNum, alF);
            wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
            if (__builtin_expect(fullTile, 1)) {
                uint64_t allOk = ubRed[0] & ubRed[1] & ubRed[2] & ubRed[3];
                if (__builtin_expect(allOk != 0xFFFFFFFFFFFFFFFFULL, 0)) {
                    FilterFixSlowPath(outNv, fSq, fVr, fSum, fMn, ubT0, ubT1, ubT2, ubT3,
                                      ubHalf, ubSplitMask, ubMask, rep, curNum, true, (sizeof(T) == 4) && (i + 2 < tiles), ec);
                }
            } else {
                FilterFixSlowPath(outNv, fSq, fVr, fSum, fMn, ubT0, ubT1, ubT2, ubT3,
                                  ubHalf, ubSplitMask, ubMask, rep, curNum, false, (sizeof(T) == 4) && (i + 2 < tiles), ec);
            }
            if constexpr (sizeof(T) == 4) {
                if (i + 2 < tiles) set_flag(PIPE_V, PIPE_MTE2, evCur);
            }
            CopyUb2Gm(gmNv + curGmOff, outNv, curNum, alF);
        } else {
            if constexpr (sizeof(T) == 4) {
                pipe_barrier(PIPE_V);
                vconv_f162f32(outBi, ubHalf, rep, 1, 1, 8, 4);
                if (i + 2 < tiles) set_flag(PIPE_V, PIPE_MTE2, evCur);
            }
            set_flag(PIPE_V, PIPE_MTE3, evCur);
            wait_flag(PIPE_V, PIPE_MTE3, evCur);
            CopyUb2Gm(gmBm + curGmOff, outBm, curNum, alT);
            CopyUb2Gm(gmBi + curGmOff, outBi, curNum, alT);
            CopyUb2Gm(gmNm + curGmOff, outNm, curNum, alF);
            CopyUb2Gm(gmNv + curGmOff, outNv, curNum, alF);
        }

        if (i + 2 < tiles) set_flag(PIPE_MTE3, PIPE_V, evCur);
        curGmOff = nxtGmOff;
        curNum = nxtNum;
    }
}

} // namespace NsSyncBatchNormGatherStats
#endif
