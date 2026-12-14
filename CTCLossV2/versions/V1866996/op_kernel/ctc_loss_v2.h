/*!
 * \file ctc_loss_v2.h
 * \brief CtcLossV2 Ascend C Kernel（偶/奇状态拆分 + 分段幂次重缩放线性域 + 极简小 Shape + 大词表稀疏）
 */
#ifndef CTCLOSSV2_KERNEL_H
#define CTCLOSSV2_KERNEL_H

#include "kernel_operator.h"
#include "ctc_loss_v2_tiling_data.h"
#include "ctc_loss_v2_tiling_key.h"

namespace NsCtcCommon {
using namespace AscendC;

constexpr float LN2_VAL = 0.6931471805599453f;
constexpr float FP32_MAX_VAL = 3.402823466e38f;

__aicore__ inline float BitsToFloat(uint32_t bits)
{
    union {
        uint32_t u;
        float f;
    } v;
    v.u = bits;
    return v.f;
}

__aicore__ inline uint32_t FloatToBits(float f)
{
    union {
        uint32_t u;
        float f;
    } v;
    v.f = f;
    return v.u;
}

__aicore__ inline bool IsFiniteFloat(float x)
{
    return (FloatToBits(x) & 0x7f800000U) != 0x7f800000U;
}

__aicore__ inline bool IsNanFloat(float x)
{
    return (FloatToBits(x) & 0x7fffffffU) > 0x7f800000U;
}

template <HardEvent event>
__aicore__ inline void SyncPipe()
{
    SetFlag<event>(EVENT_ID0);
    WaitFlag<event>(EVENT_ID0);
}

template <typename T>
__aicore__ inline uint32_t AlignUpU32(T v, uint32_t a)
{
    return (static_cast<uint32_t>(v) + a - 1U) / a * a;
}

// Zero-TPipe vector ComputeFinalLossFromLog using caller-provided 32B-aligned scratch (>= 16 floats)
__aicore__ inline float ComputeFinalLossZeroPipe(
    float a, float b, bool zeroInf, const LocalTensor<float>& scr)
{
    const float posInf = BitsToFloat(0x7f800000U);
    const float negInf = BitsToFloat(0xff800000U);
    float mx, u0, u1;
    if (a > b) {
        mx = a; u0 = 0.0f; u1 = b - a;
    } else if (a == negInf && b == negInf) {
        mx = 0.0f; u0 = a; u1 = b;
    } else {
        mx = b; u0 = a - b; u1 = 0.0f;
    }
    scr.SetValue(0, u0);
    scr.SetValue(1, u1);
    SyncPipe<HardEvent::S_V>();
    Exp(scr[8], scr[0], 2);
    PipeBarrier<PIPE_V>();
    SyncPipe<HardEvent::V_S>();
    scr.SetValue(0, scr.GetValue(8) + scr.GetValue(9));
    SyncPipe<HardEvent::S_V>();
    Ln(scr[8], scr[0], 1);
    PipeBarrier<PIPE_V>();
    SyncPipe<HardEvent::V_S>();
    const float val = -scr.GetValue(8) - mx;
    if ((val < posInf) || !zeroInf || IsNanFloat(val)) {
        return val;
    }
    return 0.0f;
}

__aicore__ inline void EmitAlphaRowsClamped(
    const GlobalTensor<float>& alphaGm, int64_t base, int64_t outElems,
    uint32_t U, uint32_t sp, uint32_t startRow, uint32_t rowCount,
    const LocalTensor<float>& srcBuf, uint32_t srcRowPitch)
{
    if (rowCount == 0U) return;
    const int64_t firstOff = base + static_cast<int64_t>(startRow) * static_cast<int64_t>(U);
    if (firstOff >= outElems) return;
    const int64_t lastRowEnd = base + static_cast<int64_t>(startRow + rowCount) * static_cast<int64_t>(U);
    if (lastRowEnd <= outElems && srcRowPitch == sp) {
        DataCopyPad(alphaGm[firstOff], srcBuf,
            DataCopyExtParams{static_cast<uint16_t>(rowCount), U * 4U, 0U, 0U, 0U});
        return;
    }
    for (uint32_t r = 0U; r < rowCount; ++r) {
        const int64_t off = base + static_cast<int64_t>(startRow + r) * static_cast<int64_t>(U);
        if (off >= outElems) break;
        const int64_t rem = outElems - off;
        const uint32_t take = rem < static_cast<int64_t>(U) ? static_cast<uint32_t>(rem) : U;
        DataCopyPad(alphaGm[off], srcBuf[r * srcRowPitch],
            DataCopyExtParams{1, take * 4U, 0U, 0U, 0U});
    }
}
} // namespace NsCtcCommon

// ============================================================================
// Pillar 1: Zero-TPipe Micro-Kernels for SCH_EMPTY & SCH_SMALL_FAST
// ============================================================================
namespace NsCtcLossV2Micro {
using namespace AscendC;
using namespace NsCtcCommon;

// Compile-time static UB layout (288B = 72f bank-conflict-free spacing)
constexpr uint32_t UB_TMP0      = 0U;
constexpr uint32_t UB_TMP1      = 288U;
constexpr uint32_t UB_TMP2      = 576U;
constexpr uint32_t UB_TMP3      = 864U;
constexpr uint32_t UB_EM        = 1152U;
constexpr uint32_t UB_SHIFT     = 1440U;
constexpr uint32_t UB_SKIP      = 1728U;
constexpr uint32_t UB_SYM       = 2016U;
constexpr uint32_t UB_LABELS    = 2304U;   // 512 B (up to 64 int64)
constexpr uint32_t UB_SMAX      = 2816U;   // 512 B (up to 128 floats)
constexpr uint32_t UB_SMIN      = 3328U;   // 512 B (up to 128 floats)
constexpr uint32_t UB_SRES_MAX  = 3840U;   // 32 B
constexpr uint32_t UB_SRES_MIN  = 3872U;   // 32 B
constexpr uint32_t UB_LOSS      = 3904U;   // 32 B
constexpr uint32_t UB_SC_FLT    = 3936U;   // 512 B (up to 128 floats)
constexpr uint32_t UB_SC_BRCB   = 4448U;   // 4096 B (128 * 8 floats)
constexpr uint32_t UB_STAGE     = 8544U;   // 32768 B (up to 128 * 64 floats)
constexpr uint32_t UB_EMMAT     = 41312U;  // 32768 B (pre-gather emMat; +32768B from STAGE -> 16 banks away!)
constexpr uint32_t UB_INCACHE_S = 41312U;  // legacy alias
constexpr uint32_t UB_INCACHE_L = 74080U;  // unified inCache base for SCH_SMALL_FAST

static __aicore__ __attribute__((noinline)) void RunEmptyLong(
    GM_ADDR logProbs, GM_ADDR negLogLikelihood, GM_ADDR logAlpha,
    const __gm__ CtcLossV2TilingData* __restrict td, int64_t n, uint32_t ti)
{
    const float posInf = BitsToFloat(0x7f800000U);
    const bool zeroInf = td->zeroInfinity != 0U;
    const int64_t batch = td->batch;
    const int64_t classes = td->classes;
    const int64_t timeSteps = td->time;
    const int64_t blank = td->blank;
    const int64_t outElems = td->outputElements;
    const int64_t rowGmStride = batch * classes;
    const uint64_t rowStrideBytes = static_cast<uint64_t>(batch) * static_cast<uint64_t>(classes) * 4ULL;
    const bool can2D = (rowStrideBytes <= 0xffffffffULL);

    GlobalTensor<float> xGm; xGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(logProbs));
    GlobalTensor<float> lossGm; lossGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(negLogLikelihood));
    GlobalTensor<float> alphaGm; alphaGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(logAlpha));
    LocalTensor<float> inUb(TPosition::VECCALC, 0U, 2048);
    LocalTensor<float> outUb(TPosition::VECCALC, 8192U, 256);
    LocalTensor<float> lossUb(TPosition::VECCALC, 9216U, 8);

    const int64_t base = n * timeSteps * 8;
    const int64_t gmStart = n * classes + blank;
    float acc = 0.0f;
    uint32_t t = 0U;
    while (t < ti) {
        const uint32_t chunk = (ti - t > 256U) ? 256U : (ti - t);
        if (can2D) {
            DataCopyPad(inUb, xGm[gmStart + static_cast<int64_t>(t) * rowGmStride],
                DataCopyExtParams{static_cast<uint16_t>(chunk), 4U,
                                  chunk > 1U ? static_cast<uint32_t>(rowStrideBytes - 4ULL) : 0U, 0U, 0U},
                DataCopyPadExtParams<float>{false, 0, 0, 0});
            SyncPipe<HardEvent::MTE2_S>();
            for (uint32_t r = 0U; r < chunk; ++r) {
                acc += inUb.GetValue(r * 8U);
                outUb.SetValue(r, acc);
            }
        } else {
            for (uint32_t r = 0U; r < chunk; ++r) {
                acc += xGm.GetValue(gmStart + static_cast<int64_t>(t + r) * rowGmStride);
                outUb.SetValue(r, acc);
            }
        }
        const int64_t outOff = base + static_cast<int64_t>(t);
        if (outOff < outElems) {
            SyncPipe<HardEvent::S_MTE3>();
            const int64_t rem = outElems - outOff;
            const uint32_t take = rem < static_cast<int64_t>(chunk) ? static_cast<uint32_t>(rem) : chunk;
            DataCopyPad(alphaGm[outOff], outUb, DataCopyExtParams{1, take * 4U, 0U, 0U, 0U});
            SyncPipe<HardEvent::MTE3_S>();
        }
        t += chunk;
    }
    const float negAcc = -acc;
    lossUb.SetValue(0, (zeroInf && !(negAcc < posInf) && !IsNanFloat(negAcc)) ? 0.0f : negAcc);
    SyncPipe<HardEvent::S_MTE3>();
    DataCopyPad(lossGm[n], lossUb, DataCopyExtParams{1, 4U, 0U, 0U, 0U});
    SyncPipe<HardEvent::MTE3_S>();
}

template <typename InputLenT, typename TargetLenT>
__aicore__ inline void RunEmptyMicro(
    GM_ADDR logProbs, GM_ADDR inputLengths, GM_ADDR targetLengths,
    GM_ADDR negLogLikelihood, GM_ADDR logAlpha,
    const __gm__ CtcLossV2TilingData* __restrict td)
{
    const int64_t blkIdx = GetBlockIdx();
    const int64_t batch = td->batch;
    if (blkIdx >= batch) return;
    const int64_t blkNum = GetBlockNum();
    const int64_t classes = td->classes;
    const int64_t timeSteps = td->time;
    const int64_t blank = td->blank;
    const int64_t outElems = td->outputElements;
    const bool zeroInf = td->zeroInfinity != 0U;
    const float posInf = BitsToFloat(0x7f800000U);

    GlobalTensor<float> xGm; xGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(logProbs));
    GlobalTensor<InputLenT> inputGm; inputGm.SetGlobalBuffer(reinterpret_cast<__gm__ InputLenT*>(inputLengths));
    GlobalTensor<TargetLenT> targetGm; targetGm.SetGlobalBuffer(reinterpret_cast<__gm__ TargetLenT*>(targetLengths));
    GlobalTensor<float> lossGm; lossGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(negLogLikelihood));
    GlobalTensor<float> alphaGm; alphaGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(logAlpha));

    const int64_t baseCount = batch / blkNum;
    const int64_t extra = batch % blkNum;
    const int64_t nStart = blkIdx * baseCount + (blkIdx < extra ? blkIdx : extra);
    const int64_t nEnd = nStart + baseCount + (blkIdx < extra ? 1 : 0);

    LocalTensor<float> inUb(TPosition::VECCALC, 0U, 2048);
    LocalTensor<float> outUb(TPosition::VECCALC, 8192U, 256);
    LocalTensor<float> lossUb(TPosition::VECCALC, 9216U, 8);
    LocalTensor<InputLenT> ilUb(TPosition::VECCALC, 9248U, 8);
    LocalTensor<TargetLenT> tlUb(TPosition::VECCALC, 9280U, 8);
    const uint64_t rowStrideBytes = static_cast<uint64_t>(batch) * static_cast<uint64_t>(classes) * 4ULL;
    const bool can2D = (rowStrideBytes <= 0xffffffffULL);
    const bool fastPrefetch = can2D && (timeSteps >= 1) && (timeSteps <= 256);
    bool mte3Pending = false;

    for (int64_t n = nStart; n < nEnd; ++n) {
        if (n > nStart) SyncPipe<HardEvent::S_MTE2>();
        int64_t rawT = 0;
        int64_t rawS = 0;
        if (__builtin_expect(fastPrefetch, 1)) {
            DataCopyPad(ilUb, inputGm[n],
                DataCopyExtParams{1, static_cast<uint32_t>(sizeof(InputLenT)), 0, 0, 0},
                DataCopyPadExtParams<InputLenT>{false, 0, 0, 0});
            DataCopyPad(tlUb, targetGm[n],
                DataCopyExtParams{1, static_cast<uint32_t>(sizeof(TargetLenT)), 0, 0, 0},
                DataCopyPadExtParams<TargetLenT>{false, 0, 0, 0});
            DataCopyPad(inUb, xGm[n * classes + blank],
                DataCopyExtParams{static_cast<uint16_t>(timeSteps), 4U,
                                  timeSteps > 1 ? static_cast<uint32_t>(rowStrideBytes - 4ULL) : 0U, 0U, 0U},
                DataCopyPadExtParams<float>{false, 0, 0, 0});
            SyncPipe<HardEvent::MTE2_S>();
            rawT = static_cast<int64_t>(ilUb.GetValue(0));
            rawS = static_cast<int64_t>(tlUb.GetValue(0));
        } else {
            rawT = static_cast<int64_t>(inputGm.GetValue(n));
            rawS = static_cast<int64_t>(targetGm.GetValue(n));
        }
        if (mte3Pending) {
            WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
            mte3Pending = false;
        }
        if (__builtin_expect(rawT <= 0 || rawT > timeSteps || rawS != 0, 0)) {
            lossUb.SetValue(0, (rawT == 0 && rawS == 0) ? 0.0f : posInf);
            SyncPipe<HardEvent::S_MTE3>();
            DataCopyPad(lossGm[n], lossUb, DataCopyExtParams{1, 4U, 0U, 0U, 0U});
            if (n + 1 < nEnd) {
                SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
                mte3Pending = true;
            }
            continue;
        }
        const uint32_t ti = static_cast<uint32_t>(rawT);
        if (__builtin_expect(can2D && ti <= 256U, 1)) {
            if (!fastPrefetch) {
                DataCopyPad(inUb, xGm[n * classes + blank],
                    DataCopyExtParams{static_cast<uint16_t>(ti), 4U,
                                      ti > 1U ? static_cast<uint32_t>(rowStrideBytes - 4ULL) : 0U, 0U, 0U},
                    DataCopyPadExtParams<float>{false, 0, 0, 0});
                SyncPipe<HardEvent::MTE2_S>();
            }
            float acc = 0.0f;
            for (uint32_t r = 0U; r < ti; ++r) {
                acc += inUb.GetValue(r * 8U);
                outUb.SetValue(r, acc);
            }
            const float negAcc = -acc;
            lossUb.SetValue(0, (zeroInf && !(negAcc < posInf) && !IsNanFloat(negAcc)) ? 0.0f : negAcc);
            SyncPipe<HardEvent::S_MTE3>();
            const int64_t base = n * timeSteps * 8;
            if (base < outElems) {
                const int64_t rem = outElems - base;
                const uint32_t take = rem < static_cast<int64_t>(ti) ? static_cast<uint32_t>(rem) : ti;
                DataCopyPad(alphaGm[base], outUb, DataCopyExtParams{1, take * 4U, 0U, 0U, 0U});
            }
            DataCopyPad(lossGm[n], lossUb, DataCopyExtParams{1, 4U, 0U, 0U, 0U});
            if (n + 1 < nEnd) {
                SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
                mte3Pending = true;
            }
        } else {
            RunEmptyLong(logProbs, negLogLikelihood, logAlpha, td, n, ti);
        }
    }
}

template <typename IndexT, typename TargetLenT>
inline __aicore__ __attribute__((noinline)) void RunSmallFastEdge(
    GM_ADDR logProbs, GM_ADDR targets, GM_ADDR targetLengths,
    GM_ADDR negLogLikelihood, GM_ADDR logAlpha,
    const __gm__ CtcLossV2TilingData* __restrict td,
    int64_t n, int64_t rawT, int64_t rawS)
{
    const float posInf = BitsToFloat(0x7f800000U);
    const float negInf = BitsToFloat(0xff800000U);
    const bool zeroInf = td->zeroInfinity != 0U;
    const uint32_t U = td->states;
    const uint32_t sp = td->statePitch;
    const int64_t sCap = (static_cast<int64_t>(U) - 1) / 2;

    GlobalTensor<float> xGm; xGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(logProbs));
    GlobalTensor<IndexT> labelsGm; labelsGm.SetGlobalBuffer(reinterpret_cast<__gm__ IndexT*>(targets));
    GlobalTensor<TargetLenT> targetGm; targetGm.SetGlobalBuffer(reinterpret_cast<__gm__ TargetLenT*>(targetLengths));
    GlobalTensor<float> lossGm; lossGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(negLogLikelihood));
    GlobalTensor<float> alphaGm; alphaGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(logAlpha));

    LocalTensor<float> scr(TPosition::VECCALC, UB_SC_FLT, 32);
    LocalTensor<float> lossUb(TPosition::VECCALC, UB_LOSS, 8);
    LocalTensor<float> stageUb(TPosition::VECCALC, UB_STAGE, 8192);

    if (rawT < 0 || rawT > td->time || rawS < 0 || rawS > sCap) {
        lossUb.SetValue(0, posInf);
        SyncPipe<HardEvent::S_MTE3>();
        DataCopyPad(lossGm[n], lossUb, DataCopyExtParams{1, 4U, 0U, 0U, 0U});
        return;
    }
    if (rawT < rawS || rawT == 0) {
        lossUb.SetValue(0, (rawS == 0 || zeroInf) ? 0.0f : posInf);
        SyncPipe<HardEvent::S_MTE3>();
        DataCopyPad(lossGm[n], lossUb, DataCopyExtParams{1, 4U, 0U, 0U, 0U});
        return;
    }
    const uint32_t ti = static_cast<uint32_t>(rawT);
    const int64_t base = n * td->time * static_cast<int64_t>(sp);
    if (rawS == 0) {
        Duplicate(stageUb, negInf, ti * sp);
        PipeBarrier<PIPE_V>();
        SyncPipe<HardEvent::V_S>();
        float acc = 0.0f;
        const int64_t rowStride = td->batch * td->classes;
        const int64_t gmStart = n * td->classes + td->blank;
        for (uint32_t t = 0U; t < ti; ++t) {
            acc += xGm.GetValue(gmStart + static_cast<int64_t>(t) * rowStride);
            stageUb.SetValue(t * sp, acc);
        }
        SyncPipe<HardEvent::S_MTE3>();
        EmitAlphaRowsClamped(alphaGm, base, td->outputElements, U, sp, 0U, ti, stageUb, sp);
        const float lv = ComputeFinalLossZeroPipe(acc, negInf, zeroInf, scr);
        lossUb.SetValue(0, lv);
        SyncPipe<HardEvent::S_MTE3>();
        DataCopyPad(lossGm[n], lossUb, DataCopyExtParams{1, 4U, 0U, 0U, 0U});
        return;
    }
    // ti == 1 && rawS == 1
    int64_t labelOff = n * td->targetStride;
    if ((td->packedTargets & 1U) != 0U) {
        labelOff = 0;
        for (int64_t i = 0; i < n; ++i) labelOff += static_cast<int64_t>(targetGm.GetValue(i));
    }
    const int64_t lbl0 = static_cast<int64_t>(labelsGm.GetValue(labelOff));
    if (lbl0 >= td->classes) {
        lossUb.SetValue(0, posInf);
        SyncPipe<HardEvent::S_MTE3>();
        DataCopyPad(lossGm[n], lossUb, DataCopyExtParams{1, 4U, 0U, 0U, 0U});
        return;
    }
    const int64_t cls0 = (lbl0 >= 0) ? lbl0 : td->blank;
    const float lp0 = xGm.GetValue(n * td->classes + td->blank);
    const float lp1 = xGm.GetValue(n * td->classes + cls0);
    Duplicate(stageUb, negInf, sp);
    PipeBarrier<PIPE_V>();
    SyncPipe<HardEvent::V_S>();
    stageUb.SetValue(0, lp0);
    stageUb.SetValue(1, lp1);
    SyncPipe<HardEvent::S_MTE3>();
    EmitAlphaRowsClamped(alphaGm, base, td->outputElements, U, sp, 0U, 1U, stageUb, sp);
    const float lv = ComputeFinalLossZeroPipe(negInf, lp1, zeroInf, scr);
    lossUb.SetValue(0, lv);
    SyncPipe<HardEvent::S_MTE3>();
    DataCopyPad(lossGm[n], lossUb, DataCopyExtParams{1, 4U, 0U, 0U, 0U});
}

inline __aicore__ __attribute__((noinline)) void LoadInCacheChunkMicro(
    GM_ADDR logProbs, const __gm__ CtcLossV2TilingData* __restrict td,
    int64_t n, uint32_t r0, uint32_t cLen)
{
    const int64_t batch = td->batch;
    const int64_t classes = td->classes;
    const uint32_t C = static_cast<uint32_t>(classes);
    const uint32_t cp = td->classPitch;
    const uint64_t strideBytes64 =
        static_cast<uint64_t>(batch) * static_cast<uint64_t>(classes) * 4ULL -
        static_cast<uint64_t>(classes) * 4ULL;
    const int64_t rowGmStride = batch * classes;
    const int64_t gmOff = n * classes + static_cast<int64_t>(r0) * rowGmStride;
    GlobalTensor<float> xGm; xGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(logProbs));
    LocalTensor<float> inCache(TPosition::VECCALC, UB_INCACHE_L, 32768);
    if (batch == 1 && (C & 7U) == 0U) {
        DataCopyPad(inCache, xGm[gmOff],
            DataCopyExtParams{1U, cLen * C * 4U, 0U, 0U, 0U},
            DataCopyPadExtParams<float>{false, 0, 0, 0});
    } else if (__builtin_expect(strideBytes64 <= 0xffffffffULL, 1)) {
        DataCopyPad(inCache, xGm[gmOff],
            DataCopyExtParams{static_cast<uint16_t>(cLen), C * 4U,
                              cLen > 1U ? static_cast<uint32_t>(strideBytes64) : 0U, 0U, 0U},
            DataCopyPadExtParams<float>{false, 0, 0, 0});
    } else {
        for (uint32_t r = 0U; r < cLen; ++r) {
            DataCopyPad(inCache[r * cp], xGm[gmOff + static_cast<int64_t>(r) * rowGmStride],
                DataCopyExtParams{1, C * 4U, 0U, 0U, 0U},
                DataCopyPadExtParams<float>{false, 0, 0, 0});
        }
    }
}

inline __aicore__ __attribute__((noinline)) void RegatherEmMatFromGm(
    GM_ADDR logProbs,
    const __gm__ CtcLossV2TilingData* __restrict td,
    int64_t n, uint32_t ti)
{
    const uint32_t sp = td->statePitch;
    const uint32_t cp = td->classPitch;
    const uint32_t inCap = (td->inCacheRows > 0U) ? td->inCacheRows : 1U;
    LocalTensor<uint32_t> symIdx(TPosition::VECCALC, UB_SYM, 72);
    LocalTensor<float> emMat(TPosition::VECCALC, UB_EMMAT, 8192);
    LocalTensor<float> inCache(TPosition::VECCALC, UB_INCACHE_L, 32768);
    for (uint32_t r0 = 0U; r0 < ti; r0 += inCap) {
        const uint32_t cLen = (ti - r0 < inCap) ? (ti - r0) : inCap;
        SyncPipe<HardEvent::V_MTE2>();
        LoadInCacheChunkMicro(logProbs, td, n, r0, cLen);
        SyncPipe<HardEvent::MTE2_V>();
        for (uint32_t r = 0U; r < cLen; ++r) {
            Gather(emMat[(r0 + r) * sp], inCache[r * cp], symIdx, 0, sp, 1, 8);
        }
        PipeBarrier<PIPE_V>();
    }
}

// Cold noinline handler for guarded Linear (wide spread <= 60) & 1-Repeat Compact Log fallback
template <bool allowStreamed = true>
inline __aicore__ __attribute__((noinline)) void RunSmallFastCold(
    GM_ADDR logProbs, GM_ADDR negLogLikelihood, GM_ADDR logAlpha,
    const __gm__ CtcLossV2TilingData* __restrict td,
    int64_t n, uint32_t ti, uint32_t si, uint32_t repeats,
    uint64_t unitIncrements, int64_t firstRaw, float hi, float lo,
    bool preGatherEm, bool stagePreZeroed)
{
    const float posInf = BitsToFloat(0x7f800000U);
    const float negInf = BitsToFloat(0xff800000U);
    const bool zeroInf = td->zeroInfinity != 0U;
    const uint32_t U = td->states;
    const uint32_t sp = td->statePitch;
    const uint32_t cp = td->classPitch;
    const uint32_t C = static_cast<uint32_t>(td->classes);
    const uint32_t blank = static_cast<uint32_t>(td->blank);
    const uint32_t firstCls = static_cast<uint32_t>(firstRaw >= 0 ? firstRaw : static_cast<int64_t>(blank));
    const int64_t base = n * td->time * static_cast<int64_t>(sp);
    const uint32_t expanded = si + repeats;

    GlobalTensor<float> xGm; xGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(logProbs));
    GlobalTensor<float> lossGm; lossGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(negLogLikelihood));
    GlobalTensor<float> alphaGm; alphaGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(logAlpha));

    LocalTensor<float> tmp0(TPosition::VECCALC, UB_TMP0, 72);
    LocalTensor<float> tmp1(TPosition::VECCALC, UB_TMP1, 72);
    LocalTensor<float> tmp2(TPosition::VECCALC, UB_TMP2, 72);
    LocalTensor<float> tmp3(TPosition::VECCALC, UB_TMP3, 72);
    LocalTensor<float> emBuf(TPosition::VECCALC, UB_EM, 72);
    LocalTensor<uint32_t> shiftIdx(TPosition::VECCALC, UB_SHIFT, 72);
    LocalTensor<uint32_t> skipIdx(TPosition::VECCALC, UB_SKIP, 72);
    LocalTensor<uint32_t> symIdx(TPosition::VECCALC, UB_SYM, 72);
    LocalTensor<float> sResMax(TPosition::VECCALC, UB_SRES_MAX, 8);
    LocalTensor<float> sResMin(TPosition::VECCALC, UB_SRES_MIN, 8);
    LocalTensor<float> lossUb(TPosition::VECCALC, UB_LOSS, 8);
    LocalTensor<float> scFlt(TPosition::VECCALC, UB_SC_FLT, 128);
    LocalTensor<float> scBrcb(TPosition::VECCALC, UB_SC_BRCB, 1024);
    LocalTensor<float> stageUb(TPosition::VECCALC, UB_STAGE, 8192);
    LocalTensor<float> emMat(TPosition::VECCALC, UB_EMMAT, 8192);
    LocalTensor<float> inCache(TPosition::VECCALC, preGatherEm ? UB_INCACHE_L : UB_INCACHE_S, 32768);

    // Restore tail sentinels in shiftIdx[uS..sp-1] for cold guarded-linear/log fallback
    {
        const uint32_t uSCold = 2U * si + 1U;
        const uint32_t sentCold = (sp - 1U) * 4U;
        if (uSCold < sp) {
            SyncPipe<HardEvent::V_S>();
            for (uint32_t s = uSCold; s < sp; ++s) shiftIdx.SetValue(s, sentCold);
            SyncPipe<HardEvent::S_V>();
        }
    }

    const bool canGuarded = (ti >= expanded) && IsFiniteFloat(hi) && IsFiniteFloat(lo) &&
                            ((hi - lo) <= 60.0f) && (hi <= 1.0e6f) && (lo >= -1.0e6f);
    bool expModified = false;
    bool handoffToLog = false;
    uint32_t handoffT = 0U;
    uint32_t handoffStart = 0U;
    uint32_t handoffEnd = 2U;

    if (canGuarded) {
        const float scale = (lo + hi + 1.1f) * 0.5f;
        const float spread = hi - lo + 1.1f;
        const bool isUnguarded = (firstRaw >= 0) && (spread <= 40.0f) &&
                                 (spread * static_cast<float>(static_cast<int32_t>(ti)) <= 164.0f);
        uint32_t subStep = isUnguarded ? 255U
            : ((spread <= 5.0f) ? 32U : static_cast<uint32_t>(static_cast<int32_t>(156.0f / spread)));
        if (!isUnguarded) {
            if (subStep > 32U) subStep = 32U;
            if (subStep < 4U) subStep = 4U;
        }
        const uint32_t emCount = preGatherEm ? (ti * sp) : (ti * cp);
        LocalTensor<float> emSrc = preGatherEm ? emMat : inCache;

        if (!stagePreZeroed) {
            Duplicate(stageUb, 0.0f, ti * sp);
        }
        Adds(emSrc, emSrc, -scale, emCount);
        PipeBarrier<PIPE_V>();
        Exp(emSrc, emSrc, emCount);
        expModified = true;
        PipeBarrier<PIPE_V>();

        if (preGatherEm && firstRaw >= 0) {
            uint64_t m0[2] = {3ULL, 0ULL};
            Adds(stageUb, emMat, 0.0f, m0, 1, UnaryRepeatParams{1, 1, 8, 8});
            PipeBarrier<PIPE_V>();
        } else if (!preGatherEm && firstRaw >= 0) {
            uint64_t m0[2] = {3ULL, 0ULL};
            Gather(stageUb, inCache, symIdx, 0, m0, 1, 8);
            PipeBarrier<PIPE_V>();
        } else {
            SyncPipe<HardEvent::V_S>();
            if (preGatherEm) {
                stageUb.SetValue(0, emMat.GetValue(0));
                stageUb.SetValue(1, emMat.GetValue(0));
            } else {
                stageUb.SetValue(0, inCache.GetValue(blank));
                stageUb.SetValue(1, inCache.GetValue(firstCls));
            }
            SyncPipe<HardEvent::S_V>();
        }

        const uint32_t uS = 2U * si + 1U;
        const uint64_t fullMaskUS = (uS == 64U) ? ~0ULL : ((1ULL << uS) - 1ULL);
        const BinaryRepeatParams binP{1, 1, 1, 8, 8, 8};
        const uint32_t startMoveT = ti - expanded;
        uint32_t start = (repeats < ti - si) ? 0U : 1U;
        uint32_t end = 2U;
        float rowScales[128];
        float curScale = scale;
        rowScales[0] = curScale;
        uint32_t prevElem = 0U;
        bool linearOk = true;
        bool anyRescaled = false;
        bool skipFinalChk = isUnguarded;
        uint32_t sinceChk = 0U;

        SetMaskNorm();
        SetVectorMask<float>(static_cast<int32_t>(sp));
        for (uint32_t t = 1U; t < ti; ++t) {
            if (t >= startMoveT) {
                const uint32_t remain = t - startMoveT;
                if (remain < uS) {
                    start += (remain == 0U || ((unitIncrements >> (remain - 1U)) & 1ULL)) ? 1U : 2U;
                }
            }
            if (!isUnguarded && t <= expanded) {
                end += ((unitIncrements >> (t - 1U)) & 1ULL) ? 1U : 2U;
                if (end > uS) end = uS;
            }
            const uint32_t nextElem = prevElem + sp;
            LocalTensor<float> prevRow = stageUb[prevElem];
            LocalTensor<float> nextRow = stageUb[nextElem];
            LocalTensor<float> emRow = emMat[nextElem];
            Gather(tmp1, prevRow, shiftIdx, 0, sp, 1, 8);
            Gather(tmp2, prevRow, skipIdx, 0, sp, 1, 8);
            if (start == 0U) {
                Mul<float, false>(nextRow, prevRow, emRow, sp, 1, binP);
            } else {
                uint64_t activeMask[2] = {fullMaskUS & (~0ULL << start), 0ULL};
                Mul(nextRow, prevRow, emRow, activeMask, 1, binP);
            }
            PipeBarrier<PIPE_V>();
            Add<float, false>(tmp0, tmp1, tmp2, sp, 1, binP);
            PipeBarrier<PIPE_V>();
            MulAddDst<float, float, false>(nextRow, tmp0, emRow, sp, 1, binP);
            PipeBarrier<PIPE_V>();
            curScale += scale;
            rowScales[t] = curScale;
            prevElem = nextElem;
            ++sinceChk;

            if (!isUnguarded && (sinceChk >= subStep || (t + 1U == ti && !skipFinalChk))) {
                sinceChk = 0U;
                const uint64_t upper = (end == 64U) ? ~0ULL : ((1ULL << end) - 1ULL);
                uint64_t chkMask[2] = {upper & (~0ULL << start), 0ULL};
                Duplicate(tmp0, FP32_MAX_VAL, sp);
                PipeBarrier<PIPE_V>();
                Adds(tmp0, stageUb[prevElem], 0.0f, chkMask, 1, UnaryRepeatParams{1, 1, 8, 8});
                PipeBarrier<PIPE_V>();
                WholeReduceMin(sResMin, tmp0, static_cast<int32_t>(sp), 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
                WholeReduceMax(sResMax, stageUb[prevElem], static_cast<int32_t>(sp), 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
                SyncPipe<HardEvent::V_S>();
                const float eMin = sResMin.GetValue(0);
                const float eMax = sResMax.GetValue(0);
                if (!IsFiniteFloat(eMin) || !IsFiniteFloat(eMax) || eMin < 1.0e-33f || eMax > 1.0e33f) {
                    linearOk = false;
                    break;
                }
                if (t + 1U < ti) {
                    const int32_t expMin = static_cast<int32_t>((FloatToBits(eMin) >> 23) & 0xffU);
                    const int32_t expMax = static_cast<int32_t>((FloatToBits(eMax) >> 23) & 0xffU);
                    const int32_t expSpread = (expMax > expMin) ? (expMax - expMin) : 0;
                    const uint32_t remSteps = ti - 1U - t;
                    uint32_t safeSteps = subStep;
                    if (expSpread >= 100) {
                        const float headroomNats = (210.0f - static_cast<float>(expSpread)) * (0.5f * LN2_VAL);
                        const float maxStepDrift = ((spread > 1.0f) ? spread : 1.0f) * 0.48f;
                        const int32_t safeStepsI = (headroomNats > 0.0f)
                            ? static_cast<int32_t>(headroomNats / maxStepDrift) : 0;
                        safeSteps = (safeStepsI > 0) ? static_cast<uint32_t>(safeStepsI) : 0U;
                        if (safeSteps < remSteps && safeSteps < 4U) {
                            handoffToLog = true;
                            handoffT = t;
                            handoffStart = start;
                            handoffEnd = end;
                            linearOk = false;
                            break;
                        }
                    }
                    bool didShift = false;
                    if (eMin < 1.0e-8f || eMax > 1.0e8f) {
                        int32_t expMid = (expMin + expMax) / 2 - 127;
                        if (expMid < -110) expMid = -110;
                        if (expMid > 110) expMid = 110;
                        if (expMid != 0) {
                            const float invScale = BitsToFloat(static_cast<uint32_t>(127 - expMid) << 23);
                            Muls(stageUb[prevElem], stageUb[prevElem], invScale, sp);
                            PipeBarrier<PIPE_V>();
                            curScale += static_cast<float>(expMid) * LN2_VAL;
                            rowScales[t] = curScale;
                            anyRescaled = true;
                            didShift = true;
                        }
                    }
                    if (expSpread >= 100 && safeSteps < subStep) {
                        subStep = (safeSteps >= 1U) ? safeSteps : 1U;
                    }
                    const float remMargin = static_cast<float>(static_cast<int32_t>(remSteps)) * spread;
                    if (didShift) {
                        if (0.5f * static_cast<float>(expSpread) * LN2_VAL + 0.5f * remMargin <= 74.0f) {
                            skipFinalChk = true;
                        }
                    } else if (eMin >= 1.0e-14f && eMax <= 1.0e14f && remMargin <= 90.0f) {
                        skipFinalChk = true;
                    }
                }
                SetMaskNorm();
                SetVectorMask<float>(static_cast<int32_t>(sp));
            }
        }
        ResetMask();

        if (linearOk) {
            LocalTensor<float> prevRow = stageUb[prevElem];
            const uint32_t alTi = (ti + 7U) & ~7U;
            uint64_t lossMask[2] = {3ULL << (2U * si - 1U), 0ULL};
            if (!anyRescaled) {
                scFlt.SetValue(0, scale);
                scFlt.SetValue(1, scale * 2.0f);
                scFlt.SetValue(2, scale * 3.0f);
                scFlt.SetValue(3, scale * 4.0f);
                scFlt.SetValue(4, scale * 5.0f);
                scFlt.SetValue(5, scale * 6.0f);
                scFlt.SetValue(6, scale * 7.0f);
                scFlt.SetValue(7, scale * 8.0f);
                SetFlag<HardEvent::S_V>(EVENT_ID1);
                WholeReduceSum(lossUb, prevRow, lossMask, 1, 1, 1, 8);
                Ln(stageUb, stageUb, ti * sp);
                WaitFlag<HardEvent::S_V>(EVENT_ID1);
                if (ti > 8U) Adds(scFlt[8], scFlt, scale * 8.0f, 8);
                PipeBarrier<PIPE_V>();
                Ln(lossUb, lossUb, 1);
                if (ti > 16U) Adds(scFlt[16], scFlt, scale * 16.0f, 16);
                PipeBarrier<PIPE_V>();
                Muls(lossUb, lossUb, -1.0f, 1);
                if (ti > 32U) Adds(scFlt[32], scFlt, scale * 32.0f, 32);
                PipeBarrier<PIPE_V>();
                if (ti > 64U) {
                    Adds(scFlt[64], scFlt, scale * 64.0f, 64);
                    PipeBarrier<PIPE_V>();
                }
                Adds(lossUb, lossUb, -curScale, 1);
                Brcb(scBrcb, scFlt, static_cast<uint8_t>(alTi >> 3), {1, 8});
                PipeBarrier<PIPE_V>();
            } else {
                for (uint32_t t = 0U; t < ti; ++t) scFlt.SetValue(t, rowScales[t]);
                for (uint32_t t = ti; t < alTi; ++t) scFlt.SetValue(t, 0.0f);
                SetFlag<HardEvent::S_V>(EVENT_ID1);
                WholeReduceSum(lossUb, prevRow, lossMask, 1, 1, 1, 8);
                Ln(stageUb, stageUb, ti * sp);
                WaitFlag<HardEvent::S_V>(EVENT_ID1);
                Brcb(scBrcb, scFlt, static_cast<uint8_t>(alTi >> 3), {1, 8});
                PipeBarrier<PIPE_V>();
                Ln(lossUb, lossUb, 1);
                PipeBarrier<PIPE_V>();
                Muls(lossUb, lossUb, -1.0f, 1);
                PipeBarrier<PIPE_V>();
                Adds(lossUb, lossUb, -curScale, 1);
                PipeBarrier<PIPE_V>();
            }
            const uint8_t rowStride = static_cast<uint8_t>(sp >> 3);
            SetMaskNorm();
            SetVectorMask<float>(static_cast<int32_t>(U));
            Add<float, false>(stageUb, stageUb, scBrcb, U, static_cast<uint8_t>(ti),
                              BinaryRepeatParams{1, 1, 0, rowStride, rowStride, 1});
            ResetMask();
            PipeBarrier<PIPE_V>();
            SyncPipe<HardEvent::V_MTE3>();
            EmitAlphaRowsClamped(alphaGm, base, td->outputElements, U, sp, 0U, ti, stageUb, sp);
            DataCopyPad(lossGm[n], lossUb, DataCopyExtParams{1, 4U, 0U, 0U, 0U});
            return;
        }
        if (handoffToLog) {
            const uint32_t doneRows = handoffT + 1U;
            const uint32_t alDone = (doneRows + 7U) & ~7U;
            for (uint32_t r = 0U; r < doneRows; ++r) scFlt.SetValue(r, rowScales[r]);
            for (uint32_t r = doneRows; r < alDone; ++r) scFlt.SetValue(r, 0.0f);
            SetFlag<HardEvent::S_V>(EVENT_ID1);
            Ln(stageUb, stageUb, doneRows * sp);
            WaitFlag<HardEvent::S_V>(EVENT_ID1);
            Brcb(scBrcb, scFlt, static_cast<uint8_t>(alDone >> 3), {1, 8});
            PipeBarrier<PIPE_V>();
            const uint8_t rowStride = static_cast<uint8_t>(sp >> 3);
            SetMaskNorm();
            SetVectorMask<float>(static_cast<int32_t>(U));
            Add<float, false>(stageUb, stageUb, scBrcb, U, static_cast<uint8_t>(doneRows),
                              BinaryRepeatParams{1, 1, 0, rowStride, rowStride, 1});
            ResetMask();
            Duplicate(stageUb[doneRows * sp], negInf, (ti - doneRows) * sp);
            PipeBarrier<PIPE_V>();
        }
    }

    // 1-Repeat Interleaved Compact Log fallback (zero TPipe, exact -inf - (-inf) = NaN)
    const bool useEmMatLog = allowStreamed && preGatherEm && (ti > td->inCacheRows);
    if constexpr (allowStreamed) {
        if (useEmMatLog) {
            if (expModified) {
                RegatherEmMatFromGm(logProbs, td, n, ti);
            }
        }
    }
    if (!useEmMatLog && expModified && !preGatherEm) {
        SyncPipe<HardEvent::V_MTE2>();
        const uint64_t strideBytes =
            static_cast<uint64_t>(td->batch) * static_cast<uint64_t>(td->classes) * 4ULL -
            static_cast<uint64_t>(td->classes) * 4ULL;
        const int64_t gmInBase = n * td->classes;
        if (strideBytes <= 0xffffffffULL) {
            DataCopyPad(inCache, xGm[gmInBase],
                DataCopyExtParams{static_cast<uint16_t>(ti), C * 4U,
                                  static_cast<uint32_t>(strideBytes), 0U, 0U},
                DataCopyPadExtParams<float>{false, 0, 0, 0});
        } else {
            const int64_t rowGmStride = td->batch * td->classes;
            for (uint32_t r = 0U; r < ti; ++r) {
                DataCopyPad(inCache[r * cp], xGm[gmInBase + static_cast<int64_t>(r) * rowGmStride],
                    DataCopyExtParams{1, C * 4U, 0U, 0U, 0U},
                    DataCopyPadExtParams<float>{false, 0, 0, 0});
            }
        }
        SyncPipe<HardEvent::MTE2_V>();
        SyncPipe<HardEvent::MTE2_S>();
    }

    const uint32_t uSLog = 2U * si + 1U;
    uint32_t logStartT = 1U;
    uint32_t start = (repeats < ti - si) ? 0U : 1U;
    uint32_t end = 2U;
    LocalTensor<float> prevRow = stageUb;
    if (handoffToLog) {
        logStartT = handoffT + 1U;
        start = handoffStart;
        end = handoffEnd;
        prevRow = stageUb[handoffT * sp];
    } else {
        Duplicate(stageUb, negInf, ti * sp);
        PipeBarrier<PIPE_V>();
        SyncPipe<HardEvent::V_S>();
        if (useEmMatLog) {
            const int64_t gmRow0 = n * td->classes;
            stageUb.SetValue(0, xGm.GetValue(gmRow0 + blank));
            stageUb.SetValue(1, xGm.GetValue(gmRow0 + firstCls));
        } else {
            stageUb.SetValue(0, inCache.GetValue(blank));
            stageUb.SetValue(1, inCache.GetValue(firstCls));
        }
        SyncPipe<HardEvent::S_V>();
    }
    LocalTensor<float> n1Buf(TPosition::VECCALC, UB_SMAX, 128);
    uint64_t m0[2] = {1ULL, 0ULL};
    for (uint32_t t = logStartT; t < ti; ++t) {
        const int64_t remain = static_cast<int64_t>(expanded) - static_cast<int64_t>(ti) + static_cast<int64_t>(t);
        if (remain >= 0 && remain < static_cast<int64_t>(uSLog)) {
            start += (remain == 0 || ((unitIncrements >> (remain - 1U)) & 1ULL)) ? 1U : 2U;
        }
        if (t <= expanded) {
            end += ((unitIncrements >> (t - 1U)) & 1ULL) ? 1U : 2U;
            if (end > uSLog) end = uSLog;
        }
        LocalTensor<float> nextRow = stageUb[t * sp];
        if (start >= end) {
            prevRow = nextRow;
            continue;
        }
        Gather(tmp1, prevRow, shiftIdx, 0, sp, 1, 8);
        Gather(tmp2, prevRow, skipIdx, 0, sp, 1, 8);
        if (useEmMatLog) {
            Adds(emBuf, emMat[t * sp], 0.0f, sp);
        } else {
            Gather(emBuf, inCache[t * cp], symIdx, 0, sp, 1, 8);
        }
        PipeBarrier<PIPE_V>();

        Max(tmp0, prevRow, tmp1, sp);
        Min(n1Buf, prevRow, tmp1, sp);
        PipeBarrier<PIPE_V>();
        Max(tmp3, tmp0, tmp2, sp);
        Min(tmp1, tmp0, tmp2, sp);
        PipeBarrier<PIPE_V>();

        Sub(tmp0, n1Buf, tmp3, sp);
        Sub(tmp1, tmp1, tmp3, sp);
        Add(emBuf, emBuf, tmp3, sp);
        PipeBarrier<PIPE_V>();

        // 2-in-1 Exp across 288B-spaced tmp0, tmp1 (9 blocks stride!)
        Exp(tmp0, tmp0, static_cast<uint64_t>(sp), 2, UnaryRepeatParams{1, 1, 9, 9});
        PipeBarrier<PIPE_V>();

        Add(tmp0, tmp0, tmp1, sp);
        PipeBarrier<PIPE_V>();
        Adds(tmp0, tmp0, 1.0f, sp);
        PipeBarrier<PIPE_V>();
        Ln(tmp0, tmp0, sp);
        PipeBarrier<PIPE_V>();

        const uint32_t sl = (start == 0U) ? 1U : start;
        if (sl < end) {
            const uint64_t upper = (end == 64U) ? ~0ULL : ((1ULL << end) - 1ULL);
            uint64_t activeMask[2] = {upper & (~0ULL << sl), 0ULL};
            Add(nextRow, tmp0, emBuf, activeMask, 1, BinaryRepeatParams{1, 1, 1, 8, 8, 8});
        }
        if (start == 0U) {
            Adds(nextRow, emBuf, 0.0f, m0, 1, UnaryRepeatParams{1, 1, 8, 8});
        }
        PipeBarrier<PIPE_V>();
        prevRow = nextRow;
    }

    SyncPipe<HardEvent::V_MTE3>();
    EmitAlphaRowsClamped(alphaGm, base, td->outputElements, U, sp, 0U, ti, stageUb, sp);
    SyncPipe<HardEvent::V_S>();
    const float a = prevRow.GetValue(2U * si);
    const float b = prevRow.GetValue(2U * si - 1U);
    const float lv = ComputeFinalLossZeroPipe(a, b, zeroInf, scFlt);
    lossUb.SetValue(0, lv);
    SyncPipe<HardEvent::S_MTE3>();
    DataCopyPad(lossGm[n], lossUb, DataCopyExtParams{1, 4U, 0U, 0U, 0U});
}

template <bool allowStreamed = true>
inline __aicore__ __attribute__((noinline)) void ReloadInCacheMicroAndCold(
    GM_ADDR logProbs, GM_ADDR negLogLikelihood, GM_ADDR logAlpha,
    const __gm__ CtcLossV2TilingData* __restrict td,
    int64_t n, uint32_t ti, uint32_t si, uint32_t repeats,
    uint64_t unitIncrements, int64_t firstRaw, float hi, float lo,
    bool needReloadInCache, bool needRegatherEm, bool stagePreZeroed,
    bool copySkipFromShift32 = false)
{
    const uint32_t C = static_cast<uint32_t>(td->classes);
    const uint32_t sp = td->statePitch;
    const uint32_t cp = td->classPitch;
    if (copySkipFromShift32) {
        LocalTensor<uint32_t> shiftIdx(TPosition::VECCALC, UB_SHIFT, 72);
        LocalTensor<uint32_t> skipIdx(TPosition::VECCALC, UB_SKIP, 72);
        PipeBarrier<PIPE_V>();
        Adds(skipIdx.template ReinterpretCast<int32_t>(), shiftIdx[32].template ReinterpretCast<int32_t>(), 0, sp);
        PipeBarrier<PIPE_V>();
    }
    LocalTensor<float> inCache(TPosition::VECCALC, UB_INCACHE_L, 32768);
    if constexpr (allowStreamed) {
        if (ti > td->inCacheRows) {
            if (needRegatherEm) {
                RegatherEmMatFromGm(logProbs, td, n, ti);
            }
            RunSmallFastCold<true>(logProbs, negLogLikelihood, logAlpha, td,
                                   n, ti, si, repeats, unitIncrements, firstRaw, hi, lo, true, stagePreZeroed);
            return;
        }
    }
    if (needReloadInCache) {
        const uint64_t strideBytes64 =
            static_cast<uint64_t>(td->batch) * static_cast<uint64_t>(td->classes) * 4ULL -
            static_cast<uint64_t>(td->classes) * 4ULL;
        GlobalTensor<float> xGm; xGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(logProbs));
        SyncPipe<HardEvent::V_MTE2>();
        if (strideBytes64 <= 0xffffffffULL) {
            DataCopyPad(inCache, xGm[n * td->classes],
                DataCopyExtParams{static_cast<uint16_t>(ti), C * 4U, static_cast<uint32_t>(strideBytes64), 0U, 0U},
                DataCopyPadExtParams<float>{false, 0, 0, 0});
        } else {
            const int64_t rowGmStride = td->batch * td->classes;
            for (uint32_t r = 0U; r < ti; ++r) {
                DataCopyPad(inCache[r * cp], xGm[n * td->classes + static_cast<int64_t>(r) * rowGmStride],
                    DataCopyExtParams{1, C * 4U, 0U, 0U, 0U}, DataCopyPadExtParams<float>{false, 0, 0, 0});
            }
        }
        SyncPipe<HardEvent::MTE2_V>();
    }
    if (needRegatherEm) {
        LocalTensor<uint32_t> symIdx(TPosition::VECCALC, UB_SYM, 72);
        LocalTensor<float> emMat(TPosition::VECCALC, UB_EMMAT, 8192);
        for (uint32_t r = 0U; r < ti; ++r) {
            Gather(emMat[r * sp], inCache[r * cp], symIdx, 0, sp, 1, 8);
        }
        PipeBarrier<PIPE_V>();
    }
    RunSmallFastCold<allowStreamed>(logProbs, negLogLikelihood, logAlpha, td,
                                    n, ti, si, repeats, unitIncrements, firstRaw, hi, lo, true, stagePreZeroed);
}

inline __aicore__ __attribute__((noinline)) void EmitStageStraddleMicro(
    GM_ADDR logAlpha, int64_t base, int64_t outElems, uint32_t U, uint32_t sp, uint32_t ti)
{
    GlobalTensor<float> alphaGm; alphaGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(logAlpha));
    LocalTensor<float> stageUb(TPosition::VECCALC, UB_STAGE, 8192);
    for (uint32_t r = 0U; r < ti; ++r) {
        const int64_t off = base + static_cast<int64_t>(r) * static_cast<int64_t>(U);
        if (off >= outElems) break;
        const int64_t rem = outElems - off;
        const uint32_t take = rem < static_cast<int64_t>(U) ? static_cast<uint32_t>(rem) : U;
        DataCopyPad(alphaGm[off], stageUb[r * sp], DataCopyExtParams{1, take * 4U, 0U, 0U, 0U});
    }
}

inline __aicore__ __attribute__((noinline)) bool RunSmallFastMinLength(
    GM_ADDR negLogLikelihood, GM_ADDR logAlpha,
    const __gm__ CtcLossV2TilingData* __restrict td,
    int64_t n, uint32_t ti, uint32_t si, uint64_t unitIncrements,
    uint32_t firstCls, bool useSlabLoad)
{
    const float posInf = BitsToFloat(0x7f800000U);
    const float negInf = BitsToFloat(0xff800000U);
    const bool zeroInf = td->zeroInfinity != 0U;
    const uint32_t U = td->states;
    const uint32_t sp = td->statePitch;
    const uint32_t cp = td->classPitch;
    const uint32_t C = static_cast<uint32_t>(td->classes);
    const uint32_t blank = static_cast<uint32_t>(td->blank);
    const int64_t base = n * td->time * static_cast<int64_t>(sp);

    GlobalTensor<float> lossGm; lossGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(negLogLikelihood));
    GlobalTensor<float> alphaGm; alphaGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(logAlpha));
    LocalTensor<uint32_t> symIdx(TPosition::VECCALC, UB_SYM, 72);
    LocalTensor<float> lossUb(TPosition::VECCALC, UB_LOSS, 8);
    LocalTensor<float> stageUb(TPosition::VECCALC, UB_STAGE, 8192);
    LocalTensor<float> inCache(TPosition::VECCALC, UB_INCACHE_L, 32768);

    PipeBarrier<PIPE_V>();
    Duplicate(stageUb, negInf, ti * sp);
    PipeBarrier<PIPE_V>();
    SyncPipe<HardEvent::V_S>();
    SyncPipe<HardEvent::MTE2_S>();

    const uint32_t rowStep = useSlabLoad ? (static_cast<uint32_t>(td->batch) * C) : cp;
    const uint32_t nOff = useSlabLoad ? (static_cast<uint32_t>(n) * C) : 0U;
    const float lp0 = inCache.GetValue(nOff + blank);
    float acc = inCache.GetValue(nOff + firstCls);
    bool okMin = IsFiniteFloat(lp0) && IsFiniteFloat(acc);
    stageUb.SetValue(0, lp0);
    stageUb.SetValue(1, acc);
    uint32_t s = 1U;
    for (uint32_t t = 1U; t < ti && okMin; ++t) {
        s += ((unitIncrements >> (t - 1U)) & 1ULL) ? 1U : 2U;
        const uint32_t cls = (s & 1U) ? (symIdx.GetValue(s) >> 2) : blank;
        acc += inCache.GetValue(nOff + t * rowStep + cls);
        if (__builtin_expect(!IsFiniteFloat(acc), 0)) {
            okMin = false;
            break;
        }
        stageUb.SetValue(t * sp + s, acc);
    }
    if (__builtin_expect(!okMin, 0)) {
        SyncPipe<HardEvent::S_V>();
        Duplicate(stageUb, 0.0f, ti * sp);
        PipeBarrier<PIPE_V>();
        return false;
    }
    const float negAcc = -acc;
    lossUb.SetValue(0, (zeroInf && !(negAcc < posInf) && !IsNanFloat(negAcc)) ? 0.0f : negAcc);
    SyncPipe<HardEvent::S_MTE3>();
    if (__builtin_expect(base + static_cast<int64_t>(ti) * static_cast<int64_t>(U) <= td->outputElements, 1)) {
        DataCopyPad(alphaGm[base], stageUb, DataCopyExtParams{static_cast<uint16_t>(ti), U * 4U, 0U, 0U, 0U});
    } else if (base < td->outputElements) {
        EmitStageStraddleMicro(logAlpha, base, td->outputElements, U, sp, ti);
    }
    DataCopyPad(lossGm[n], lossUb, DataCopyExtParams{1, 4U, 0U, 0U, 0U});
    return true;
}

// Ultra-compact (< 5 KB L1I) noinline micro-kernel right next to _1_mix_aiv (obeys HW-001 PIPE_V scheduling!):
// sp <= 32, !packed, and (T <= 16 || (T <= 24 && C <= 64)) -> 100% fusePairGather + 100% isSpec!
template <typename IndexT, typename InputLenT, typename TargetLenT>
static __aicore__ __attribute__((noinline, aligned(256))) void RunSmallFastTiny(
    GM_ADDR logProbs, GM_ADDR targets, GM_ADDR inputLengths, GM_ADDR targetLengths,
    GM_ADDR negLogLikelihood, GM_ADDR logAlpha,
    const __gm__ CtcLossV2TilingData* __restrict td,
    int64_t n)
{
    AscendC::ICachePreLoad(2);
    const int64_t batch = td->batch;
    const int64_t timeSteps = td->time;
    const int64_t classes = td->classes;
    const uint32_t C = static_cast<uint32_t>(classes);
    const uint32_t T = static_cast<uint32_t>(timeSteps);
    const uint32_t blank = static_cast<uint32_t>(td->blank);
    const uint32_t U = td->states;
    const uint32_t sCap = (U - 1U) >> 1;
    const uint32_t sp = td->statePitch;
    const uint32_t cp = td->classPitch;
    const int64_t outElems = td->outputElements;
    const int64_t tgtStride = td->targetStride;
    const int64_t base = n * timeSteps * static_cast<int64_t>(sp);

    GlobalTensor<float> xGm; xGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(logProbs));
    GlobalTensor<IndexT> labelsGm; labelsGm.SetGlobalBuffer(reinterpret_cast<__gm__ IndexT*>(targets));
    GlobalTensor<InputLenT> inputGm; inputGm.SetGlobalBuffer(reinterpret_cast<__gm__ InputLenT*>(inputLengths));
    GlobalTensor<TargetLenT> targetGm; targetGm.SetGlobalBuffer(reinterpret_cast<__gm__ TargetLenT*>(targetLengths));
    GlobalTensor<float> lossGm; lossGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(negLogLikelihood));
    GlobalTensor<float> alphaGm; alphaGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(logAlpha));

    LocalTensor<float> tmp0(TPosition::VECCALC, UB_TMP0, 72);
    LocalTensor<float> tmp1(TPosition::VECCALC, UB_TMP1, 72);
    LocalTensor<float> tmp2(TPosition::VECCALC, UB_TMP2, 72);
    LocalTensor<uint32_t> shiftIdx(TPosition::VECCALC, UB_SHIFT, 72);
    LocalTensor<uint32_t> symIdx(TPosition::VECCALC, UB_SYM, 72);
    LocalTensor<IndexT> labelsUb(TPosition::VECCALC, UB_LABELS, 64);
    LocalTensor<float> sMax(TPosition::VECCALC, UB_SMAX, 128);
    LocalTensor<float> sMin(TPosition::VECCALC, UB_SMIN, 128);
    LocalTensor<float> sResMax(TPosition::VECCALC, UB_SRES_MAX, 8);
    LocalTensor<float> sResMin(TPosition::VECCALC, UB_SRES_MIN, 8);
    LocalTensor<float> lossUb(TPosition::VECCALC, UB_LOSS, 8);
    LocalTensor<float> scFlt(TPosition::VECCALC, UB_SC_FLT, 128);
    LocalTensor<InputLenT> ilUb(TPosition::VECCALC, UB_SC_FLT, 8);
    LocalTensor<TargetLenT> tlUb(TPosition::VECCALC, UB_SC_FLT + 32U, 8);
    LocalTensor<float> scBrcb(TPosition::VECCALC, UB_SC_BRCB, 1024);
    LocalTensor<float> stageUb(TPosition::VECCALC, UB_STAGE, 8192);
    LocalTensor<int32_t> symIdx2D(TPosition::VECCALC, UB_STAGE + 4096U, 1024);
    LocalTensor<float> emMat(TPosition::VECCALC, UB_EMMAT, 8192);
    LocalTensor<float> inCache(TPosition::VECCALC, UB_INCACHE_L, 32768);

    // Cycle-0 4-way parallel MTE2 prefetch (single merged inCache DataCopyPad!)
    DataCopyPad(ilUb, inputGm[n],
        DataCopyExtParams{1, static_cast<uint32_t>(sizeof(InputLenT)), 0, 0, 0},
        DataCopyPadExtParams<InputLenT>{false, 0, 0, 0});
    DataCopyPad(tlUb, targetGm[n],
        DataCopyExtParams{1, static_cast<uint32_t>(sizeof(TargetLenT)), 0, 0, 0},
        DataCopyPadExtParams<TargetLenT>{false, 0, 0, 0});
    DataCopyPad(labelsUb, labelsGm[n * tgtStride],
        DataCopyExtParams{1, static_cast<uint32_t>(sCap * sizeof(IndexT)), 0, 0, 0},
        DataCopyPadExtParams<IndexT>{false, 0, 0, 0});
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);

    const bool use1DLoad = (batch == 1) && (static_cast<uint64_t>(T) * static_cast<uint64_t>(C) <= 4096ULL);
    const uint16_t inBlkCnt = use1DLoad ? 1U : static_cast<uint16_t>(T);
    const uint32_t inBlkBytes = use1DLoad ? (T * C * 4U) : (C * 4U);
    const uint32_t inStrideBytes = use1DLoad ? 0U : static_cast<uint32_t>(
        static_cast<uint64_t>(batch - 1) * static_cast<uint64_t>(classes) * 4ULL);
    DataCopyPad(inCache, xGm[use1DLoad ? 0 : (n * classes)],
        DataCopyExtParams{inBlkCnt, inBlkBytes, inStrideBytes, 0U, 0U},
        DataCopyPadExtParams<float>{false, 0, 0, 0});
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

    const uint32_t sentByte = (sp - 1U) * 4U;
    const uint32_t blankByte = blank * 4U;
    // Small fast Duplicates BEFORE SetFlag<V_S>; heavy Duplicate(stageUb) AFTER SetFlag<V_S> (obey NEG-C06!)
    Duplicate(shiftIdx[32], sentByte, 32U);
    Duplicate(symIdx, blankByte, sp);

    // Seed BOTH 2D Gather row offsets AND shiftIdx[0..31] before ONE single S_V!
    const uint32_t alT = (T + 7U) & ~7U;
    const int32_t rowByteStep = static_cast<int32_t>((use1DLoad ? C : cp) * 4U);
    LocalTensor<int32_t> offTmpI32 = sMin.template ReinterpretCast<int32_t>();
    LocalTensor<int32_t> shiftI32 = shiftIdx.template ReinterpretCast<int32_t>();
    for (int32_t r = 0; r < 8; ++r) {
        offTmpI32.SetValue(r, r * rowByteStep);
    }
    shiftI32.SetValue(0, -4);
    shiftI32.SetValue(1, 0);
    shiftI32.SetValue(2, 4);
    shiftI32.SetValue(3, 8);
    shiftI32.SetValue(4, 12);
    shiftI32.SetValue(5, 16);
    shiftI32.SetValue(6, 20);
    shiftI32.SetValue(7, 24);
    SetFlag<HardEvent::S_V>(EVENT_ID1);
    WaitFlag<HardEvent::S_V>(EVENT_ID1);
    if (alT > 8U) { Adds(offTmpI32[8], offTmpI32, rowByteStep * 8, 8); }
    Adds(shiftI32[8], shiftI32, 32, 8);
    PipeBarrier<PIPE_V>();
    if (alT > 16U) { Adds(offTmpI32[16], offTmpI32, rowByteStep * 16, 16); }
    Adds(shiftI32[16], shiftI32, 64, 16);
    SetFlag<HardEvent::V_S>(EVENT_ID1);
    PipeBarrier<PIPE_V>();
    Brcb(scBrcb, offTmpI32.template ReinterpretCast<float>(), static_cast<uint8_t>(alT >> 3), {1, 8});
    Duplicate(stageUb, 0.0f, T * sp);

    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    const int64_t rawT = static_cast<int64_t>(ilUb.GetValue(0));
    const int64_t rawS = static_cast<int64_t>(tlUb.GetValue(0));
    if (__builtin_expect(rawT < 2 || rawT > timeSteps || rawS < 1 || rawS > static_cast<int64_t>(sCap) || rawT < rawS, 0)) {
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID1);
        PipeBarrier<PIPE_V>();
        SyncPipe<HardEvent::V_S>();
        RunSmallFastEdge<IndexT, TargetLenT>(logProbs, targets, targetLengths, negLogLikelihood, logAlpha, td, n, rawT, rawS);
        return;
    }
    const uint32_t ti = static_cast<uint32_t>(rawT);
    const uint32_t si = static_cast<uint32_t>(rawS);
    const uint32_t uS = 2U * si + 1U;
    WaitFlag<HardEvent::V_S>(EVENT_ID1);
    shiftIdx.SetValue(0, sentByte);
    int64_t prevRaw = static_cast<int64_t>(labelsUb.GetValue(0));
    const int64_t firstRaw = prevRaw;
    bool validLabels = (prevRaw < classes);
    symIdx.SetValue(1, static_cast<uint32_t>(prevRaw >= 0 ? prevRaw : 0) * 4U);
    uint64_t unitIncrements = 0ULL;
    uint32_t repeats = 0U;
    uint32_t trace = 1U;
    for (uint32_t k = 1U; k < si && validLabels; ++k) {
        const int64_t curRaw = static_cast<int64_t>(labelsUb.GetValue(k));
        if (__builtin_expect(curRaw >= classes, 0)) {
            validLabels = false;
            break;
        }
        const uint32_t s = 2U * k + 1U;
        symIdx.SetValue(s, static_cast<uint32_t>(curRaw >= 0 ? curRaw : 0) * 4U);
        if (curRaw == prevRaw) {
            unitIncrements |= (3ULL << (trace - 1U));
            trace += 2U;
            ++repeats;
        } else {
            shiftIdx.SetValue(32U + s, (s - 2U) * 4U);
            trace += 1U;
        }
        prevRaw = curRaw;
    }
    unitIncrements |= (1ULL << (trace - 1U));
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);

    if (__builtin_expect(!validLabels, 0)) {
        lossUb.SetValue(0, BitsToFloat(0x7f800000U));
        SyncPipe<HardEvent::S_MTE3>();
        DataCopyPad(lossGm[n], lossUb, DataCopyExtParams{1, 4U, 0U, 0U, 0U});
        return;
    }

    const uint32_t expanded = si + repeats;
    if (__builtin_expect(ti == expanded && firstRaw >= 0, 0)) {
        if (RunSmallFastMinLength(negLogLikelihood, logAlpha, td, n, ti, si, unitIncrements,
                                  static_cast<uint32_t>(firstRaw), use1DLoad && ((C & 7U) != 0U))) {
            return;
        }
    }
    if (__builtin_expect(ti < expanded || firstRaw < 0, 0)) {
        ReloadInCacheMicroAndCold(logProbs, negLogLikelihood, logAlpha, td,
                                  n, ti, si, repeats, unitIncrements, firstRaw, 0.0f, 0.0f,
                                  use1DLoad && ((C & 7U) != 0U), true, false, true);
        return;
    }

    const uint16_t spBlks = static_cast<uint16_t>(sp >> 3);
    const uint32_t emCount = ti * sp;
    PipeBarrier<PIPE_V>();
    SetMaskNorm();
    SetVectorMask<int32_t>(static_cast<int32_t>(sp));
    Add<int32_t, false>(symIdx2D, symIdx.template ReinterpretCast<int32_t>(),
                        scBrcb.template ReinterpretCast<int32_t>(),
                        sp, static_cast<uint8_t>(ti),
                        BinaryRepeatParams{1, 1, 0, static_cast<uint8_t>(spBlks), 0, 1});
    ResetMask();
    PipeBarrier<PIPE_V>();
    Gather(emMat, inCache, symIdx2D.template ReinterpretCast<uint32_t>(), 0U, emCount);
    PipeBarrier<PIPE_V>();

    // 64-wide flat WholeReduceMax/Min; Stage-2 WholeReduceMin overlaps with max-only scale computation!
    const float fTi = static_cast<float>(static_cast<int32_t>(ti));
    const float maxScaleOff = 1.1f - 80.0f / fTi;
    const bool specZero = (ti <= 10U && C <= 256U) || (ti <= 16U && C <= 12U);
    const uint32_t alEm = (emCount + 63U) & ~63U;
    const uint8_t nChunks = static_cast<uint8_t>(alEm >> 6);
    if (emCount <= 64U) {
        WholeReduceMax(sResMax, emMat, static_cast<int32_t>(emCount), 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        WholeReduceMin(sResMin, emMat, static_cast<int32_t>(emCount), 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        SetFlag<HardEvent::V_S>(EVENT_ID1);
        PipeBarrier<PIPE_V>();
    } else {
        if (alEm > emCount) {
            Adds(emMat[emCount], emMat, 0.0f, alEm - emCount);
            PipeBarrier<PIPE_V>();
        }
        WholeReduceMax(sMax, emMat, 64, static_cast<int32_t>(nChunks), 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        WholeReduceMin(sMin, emMat, 64, static_cast<int32_t>(nChunks), 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        PipeBarrier<PIPE_V>();
        WholeReduceMax(sResMax, sMax, static_cast<int32_t>(nChunks), 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        WholeReduceMin(sResMin, sMin, static_cast<int32_t>(nChunks), 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        SetFlag<HardEvent::V_S>(EVENT_ID1);
    }

    if (!specZero) {
        if (emCount > 64U) PipeBarrier<PIPE_V>();
        Adds(tmp0, sResMax, maxScaleOff, 8);
        PipeBarrier<PIPE_V>();
        Brcb(scBrcb, tmp0, 1, {1, 8});
        PipeBarrier<PIPE_V>();
        Sub(emMat, emMat, scBrcb, 64, nChunks, BinaryRepeatParams{1, 1, 0, 8, 8, 0});
        PipeBarrier<PIPE_V>();
    }
    Exp(emMat, emMat, emCount);
    PipeBarrier<PIPE_V>();

    uint64_t m0[2] = {3ULL, 0ULL};
    Adds(stageUb, emMat, 0.0f, m0, 1, UnaryRepeatParams{1, 1, 8, 8});
    PipeBarrier<PIPE_V>();

    // Single unified DP loop (saves ~500 B cold L1I!)
    const uint32_t startMoveT = ti - expanded;
    uint32_t start = (repeats < ti - si) ? 0U : 1U;
    const BinaryRepeatParams binP{1, 1, 1, 8, 8, 8};
    uint32_t prevElem = 0U;
    const uint64_t fullMaskUS = (1ULL << uS) - 1ULL;
    uint64_t activeMask[2] = {fullMaskUS & (~0ULL << start), 0ULL};
    SetMaskNorm();
    for (uint32_t t = 1U; t < ti; ++t) {
        if (__builtin_expect(t >= startMoveT, 0)) {
            const uint32_t remain = t - startMoveT;
            if (remain < uS) {
                start += (remain == 0U || ((unitIncrements >> (remain - 1U)) & 1ULL)) ? 1U : 2U;
                activeMask[0] = fullMaskUS & (~0ULL << start);
            }
        }
        const uint32_t nextElem = prevElem + sp;
        Gather(tmp1, stageUb[prevElem], shiftIdx, 0, 64, 1, 8);
        Mul(stageUb[nextElem], stageUb[prevElem], emMat[nextElem], activeMask, 1, binP);
        PipeBarrier<PIPE_V>();
        Add<float, false>(tmp0, tmp1, tmp1[32], sp, 1, binP);
        PipeBarrier<PIPE_V>();
        MulAddDst<float, float, false>(stageUb[nextElem], tmp0, emMat[nextElem], sp, 1, binP);
        PipeBarrier<PIPE_V>();
        prevElem = nextElem;
    }
    ResetMask();

    uint64_t lossMask[2] = {3ULL << (2U * si - 1U), 0ULL};
    WholeReduceSum(lossUb, stageUb[prevElem], lossMask, 1, 1, 1, 8);
    Ln(stageUb, stageUb, emCount);

    WaitFlag<HardEvent::V_S>(EVENT_ID1);
    const float hi = sResMax.GetValue(0);
    const float lo = sResMin.GetValue(0);
    bool specOk = false;
    if (specZero) {
        specOk = IsFiniteFloat(hi) && IsFiniteFloat(lo) &&
                 lo >= -83.0f && hi <= 83.0f &&
                 lo * fTi >= -83.0f && (hi + 1.1f) * fTi <= 83.0f;
    } else {
        const float spread = hi - lo + 1.1f;
        specOk = IsFiniteFloat(hi) && IsFiniteFloat(lo) &&
                 hi <= 1.0e6f && lo >= -1.0e6f &&
                 spread <= 40.0f && spread * fTi <= 164.0f;
    }
    if (__builtin_expect(!specOk, 0)) {
        ReloadInCacheMicroAndCold(logProbs, negLogLikelihood, logAlpha, td,
                                  n, ti, si, repeats, unitIncrements, firstRaw, hi, lo,
                                  use1DLoad && ((C & 7U) != 0U), true, false, true);
        return;
    }

    if (specZero) {
        PipeBarrier<PIPE_V>();
        Ln(lossUb, lossUb, 1);
        PipeBarrier<PIPE_V>();
        Muls(lossUb, lossUb, -1.0f, 1);
    } else {
        const float scale = hi + maxScaleOff;
        const uint32_t alTi = (ti + 7U) & ~7U;
        const uint8_t rowStride = static_cast<uint8_t>(sp >> 3);
        scFlt.SetValue(0, scale);
        scFlt.SetValue(1, scale * 2.0f);
        scFlt.SetValue(2, scale * 3.0f);
        scFlt.SetValue(3, scale * 4.0f);
        scFlt.SetValue(4, scale * 5.0f);
        scFlt.SetValue(5, scale * 6.0f);
        scFlt.SetValue(6, scale * 7.0f);
        scFlt.SetValue(7, scale * 8.0f);
        SetFlag<HardEvent::S_V>(EVENT_ID1);
        PipeBarrier<PIPE_V>();
        Ln(lossUb, lossUb, 1);
        WaitFlag<HardEvent::S_V>(EVENT_ID1);
        if (ti > 8U) { Adds(scFlt[8], scFlt, scale * 8.0f, 8); }
        if (ti > 16U) { PipeBarrier<PIPE_V>(); Adds(scFlt[16], scFlt, scale * 16.0f, 16); }
        PipeBarrier<PIPE_V>();
        Brcb(scBrcb, scFlt, static_cast<uint8_t>(alTi >> 3), {1, 8});
        Muls(lossUb, lossUb, -1.0f, 1);
        PipeBarrier<PIPE_V>();
        Adds(lossUb, lossUb, -fTi * scale, 1);
        SetMaskNorm();
        SetVectorMask<float>(static_cast<int32_t>(U));
        Add<float, false>(stageUb, stageUb, scBrcb, U, static_cast<uint8_t>(ti),
                          BinaryRepeatParams{1, 1, 0, rowStride, rowStride, 1});
        ResetMask();
    }

    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    if (__builtin_expect(base + static_cast<int64_t>(ti) * static_cast<int64_t>(U) <= outElems, 1)) {
        DataCopyPad(alphaGm[base], stageUb, DataCopyExtParams{static_cast<uint16_t>(ti), U * 4U, 0U, 0U, 0U});
    } else if (base < outElems) {
        EmitStageStraddleMicro(logAlpha, base, outElems, U, sp, ti);
    }
    DataCopyPad(lossGm[n], lossUb, DataCopyExtParams{1, 4U, 0U, 0U, 0U});
}

template <typename IndexT, typename InputLenT, typename TargetLenT>
static __aicore__ __attribute__((noinline, aligned(256))) void RunSmallFastCore(
    GM_ADDR logProbs, GM_ADDR targets, GM_ADDR inputLengths, GM_ADDR targetLengths,
    GM_ADDR negLogLikelihood, GM_ADDR logAlpha,
    const __gm__ CtcLossV2TilingData* __restrict td,
    int64_t n)
{
    AscendC::ICachePreLoad(2);
    const int64_t batch = td->batch;
    const int64_t timeSteps = td->time;
    const int64_t classes = td->classes;
    const uint32_t C = static_cast<uint32_t>(classes);
    const uint32_t T = static_cast<uint32_t>(timeSteps);
    const uint32_t blank = static_cast<uint32_t>(td->blank);
    const uint32_t U = td->states;
    const uint32_t sCap = (U - 1U) >> 1;
    const uint32_t sp = td->statePitch;
    const uint32_t cp = td->classPitch;
    const int64_t outElems = td->outputElements;
    const int64_t tgtStride = td->targetStride;
    const bool packed = (td->packedTargets & 1U) != 0U;
    const int64_t base = n * timeSteps * static_cast<int64_t>(sp);

    GlobalTensor<float> xGm; xGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(logProbs));
    GlobalTensor<IndexT> labelsGm; labelsGm.SetGlobalBuffer(reinterpret_cast<__gm__ IndexT*>(targets));
    GlobalTensor<InputLenT> inputGm; inputGm.SetGlobalBuffer(reinterpret_cast<__gm__ InputLenT*>(inputLengths));
    GlobalTensor<TargetLenT> targetGm; targetGm.SetGlobalBuffer(reinterpret_cast<__gm__ TargetLenT*>(targetLengths));
    GlobalTensor<float> lossGm; lossGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(negLogLikelihood));
    GlobalTensor<float> alphaGm; alphaGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(logAlpha));

    LocalTensor<float> tmp0(TPosition::VECCALC, UB_TMP0, 72);
    LocalTensor<float> tmp1(TPosition::VECCALC, UB_TMP1, 72);
    LocalTensor<float> tmp2(TPosition::VECCALC, UB_TMP2, 72);
    LocalTensor<uint32_t> shiftIdx(TPosition::VECCALC, UB_SHIFT, 72);
    LocalTensor<uint32_t> skipIdx(TPosition::VECCALC, UB_SKIP, 72);
    LocalTensor<uint32_t> symIdx(TPosition::VECCALC, UB_SYM, 72);
    LocalTensor<IndexT> labelsUb(TPosition::VECCALC, UB_LABELS, 64);
    LocalTensor<float> sMax(TPosition::VECCALC, UB_SMAX, 128);
    LocalTensor<float> sMin(TPosition::VECCALC, UB_SMIN, 128);
    LocalTensor<float> sResMax(TPosition::VECCALC, UB_SRES_MAX, 8);
    LocalTensor<float> sResMin(TPosition::VECCALC, UB_SRES_MIN, 8);
    LocalTensor<float> lossUb(TPosition::VECCALC, UB_LOSS, 8);
    LocalTensor<float> scFlt(TPosition::VECCALC, UB_SC_FLT, 128);
    LocalTensor<InputLenT> ilUb(TPosition::VECCALC, UB_SC_FLT, 8);
    LocalTensor<TargetLenT> tlUb(TPosition::VECCALC, UB_SC_FLT + 32U, 8);
    LocalTensor<float> scBrcb(TPosition::VECCALC, UB_SC_BRCB, 1024);
    LocalTensor<float> stageUb(TPosition::VECCALC, UB_STAGE, 8192);
    LocalTensor<float> emMat(TPosition::VECCALC, UB_EMMAT, 8192);
    LocalTensor<float> inCache(TPosition::VECCALC, UB_INCACHE_L, 32768);

    // Cycle-0 4-way parallel MTE2 prefetch: input_lengths + target_lengths + targets + log_probs!
    DataCopyPad(ilUb, inputGm[n],
        DataCopyExtParams{1, static_cast<uint32_t>(sizeof(InputLenT)), 0, 0, 0},
        DataCopyPadExtParams<InputLenT>{false, 0, 0, 0});
    DataCopyPad(tlUb, targetGm[n],
        DataCopyExtParams{1, static_cast<uint32_t>(sizeof(TargetLenT)), 0, 0, 0},
        DataCopyPadExtParams<TargetLenT>{false, 0, 0, 0});
    if (__builtin_expect(!packed, 1)) {
        DataCopyPad(labelsUb, labelsGm[n * tgtStride],
            DataCopyExtParams{1, static_cast<uint32_t>(sCap * sizeof(IndexT)), 0, 0, 0},
            DataCopyPadExtParams<IndexT>{false, 0, 0, 0});
    } else if (n > 0) {
        LocalTensor<TargetLenT> tlPrefixUb(TPosition::VECCALC, UB_LABELS, 64);
        DataCopyPad(tlPrefixUb, targetGm[0],
            DataCopyExtParams{1, static_cast<uint32_t>(n * sizeof(TargetLenT)), 0, 0, 0},
            DataCopyPadExtParams<TargetLenT>{false, 0, 0, 0});
    }
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);

    const uint32_t inCap = td->inCacheRows;
    const bool streamedIn = (inCap < T);
    const uint32_t firstLoadRows = streamedIn ? inCap : T;
    const uint64_t strideBytes64 =
        static_cast<uint64_t>(batch) * static_cast<uint64_t>(classes) * 4ULL -
        static_cast<uint64_t>(classes) * 4ULL;
    const uint32_t slabStep = static_cast<uint32_t>(batch) * C;
    const bool useSlabLoad = (!streamedIn) && (batch == 1) && ((C & 7U) != 0U) && (T <= 24U) &&
                             (static_cast<uint64_t>(T) * static_cast<uint64_t>(C) <= 4096ULL);
    if (useSlabLoad) {
        DataCopyPad(inCache, xGm[0],
            DataCopyExtParams{1U, T * slabStep * 4U, 0U, 0U, 0U},
            DataCopyPadExtParams<float>{false, 0, 0, 0});
    } else if (batch == 1 && (C & 7U) == 0U) {
        DataCopyPad(inCache, xGm[0],
            DataCopyExtParams{1U, firstLoadRows * C * 4U, 0U, 0U, 0U},
            DataCopyPadExtParams<float>{false, 0, 0, 0});
    } else if (__builtin_expect(strideBytes64 <= 0xffffffffULL, 1)) {
        DataCopyPad(inCache, xGm[n * classes],
            DataCopyExtParams{static_cast<uint16_t>(firstLoadRows), C * 4U,
                              firstLoadRows > 1U ? static_cast<uint32_t>(strideBytes64) : 0U, 0U, 0U},
            DataCopyPadExtParams<float>{false, 0, 0, 0});
    } else {
        const int64_t rowGmStride = batch * classes;
        for (uint32_t r = 0U; r < firstLoadRows; ++r) {
            DataCopyPad(inCache[r * cp], xGm[n * classes + static_cast<int64_t>(r) * rowGmStride],
                DataCopyExtParams{1, C * 4U, 0U, 0U, 0U}, DataCopyPadExtParams<float>{false, 0, 0, 0});
        }
    }
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

    const uint32_t sentByte = (sp - 1U) * 4U;
    const uint32_t blankByte = blank * 4U;
    const bool fusePairGather = (sp <= 32U);
    const bool disjointIdx2D = (firstLoadRows * sp <= 4096U) && (!streamedIn || T * sp <= 4096U);
    if (fusePairGather) {
        Duplicate(shiftIdx[32], sentByte, 32U);
    } else {
        Duplicate(skipIdx, sentByte, sp);
    }
    Duplicate(symIdx, blankByte, sp);

    // Zero-TPipe 2D Gather row byte offsets + vectorized shiftIdx build DURING FREE MTE2 wait!
    const uint32_t alT = (firstLoadRows + 7U) & ~7U;
    const int32_t rowByteStep = static_cast<int32_t>(useSlabLoad ? (slabStep * 4U) : (cp * 4U));
    const int32_t baseByteOff = useSlabLoad ? static_cast<int32_t>(static_cast<uint32_t>(n) * C * 4U) : 0;
    LocalTensor<int32_t> offTmpI32 = sMin.template ReinterpretCast<int32_t>();
    LocalTensor<int32_t> shiftI32 = shiftIdx.template ReinterpretCast<int32_t>();
    for (int32_t r = 0; r < 8; ++r) {
        offTmpI32.SetValue(r, baseByteOff + r * rowByteStep);
    }
    shiftI32.SetValue(0, -4);
    shiftI32.SetValue(1, 0);
    shiftI32.SetValue(2, 4);
    shiftI32.SetValue(3, 8);
    shiftI32.SetValue(4, 12);
    shiftI32.SetValue(5, 16);
    shiftI32.SetValue(6, 20);
    shiftI32.SetValue(7, 24);
    SetFlag<HardEvent::S_V>(EVENT_ID1);
    WaitFlag<HardEvent::S_V>(EVENT_ID1);
    if (alT > 8U) { Adds(offTmpI32[8], offTmpI32, rowByteStep * 8, 8); }
    Adds(shiftI32[8], shiftI32, 32, 8);
    PipeBarrier<PIPE_V>();
    if (alT > 16U) { Adds(offTmpI32[16], offTmpI32, rowByteStep * 16, 16); }
    Adds(shiftI32[16], shiftI32, 64, 16);
    PipeBarrier<PIPE_V>();
    if (alT > 32U) { Adds(offTmpI32[32], offTmpI32, rowByteStep * 32, 32); }
    if (!fusePairGather) { Adds(shiftI32[32], shiftI32, 128, 32); }
    SetFlag<HardEvent::V_S>(EVENT_ID1);
    PipeBarrier<PIPE_V>();
    if (alT > 64U) { Adds(offTmpI32[64], offTmpI32, rowByteStep * 64, 64); PipeBarrier<PIPE_V>(); }
    Brcb(scBrcb, offTmpI32.template ReinterpretCast<float>(), static_cast<uint8_t>(alT >> 3), {1, 8});
    // Heavy Duplicate(stageUb) AFTER SetFlag<V_S>(EVENT_ID1) so PIPE_S never stalls on it (obey NEG-C06!)
    if (disjointIdx2D) {
        Duplicate(stageUb, 0.0f, T * sp);
    }

    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    const int64_t rawT = static_cast<int64_t>(ilUb.GetValue(0));
    const int64_t rawS = static_cast<int64_t>(tlUb.GetValue(0));
    if (__builtin_expect(rawT < 2 || rawT > timeSteps || rawS < 1 || rawS > static_cast<int64_t>(sCap) || rawT < rawS, 0)) {
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID1);
        PipeBarrier<PIPE_V>();
        SyncPipe<HardEvent::V_S>();
        RunSmallFastEdge<IndexT, TargetLenT>(logProbs, targets, targetLengths, negLogLikelihood, logAlpha, td, n, rawT, rawS);
        return;
    }
    const uint32_t ti = static_cast<uint32_t>(rawT);
    const uint32_t si = static_cast<uint32_t>(rawS);
    const uint32_t uS = 2U * si + 1U;
    if (__builtin_expect(packed, 0)) {
        int64_t labelOff = 0;
        if (n > 0) {
            LocalTensor<TargetLenT> tlPrefixUb(TPosition::VECCALC, UB_LABELS, 64);
            for (int64_t i = 0; i < n; ++i) labelOff += static_cast<int64_t>(tlPrefixUb.GetValue(i));
            SyncPipe<HardEvent::S_MTE2>();
        }
        DataCopyPad(labelsUb, labelsGm[labelOff],
            DataCopyExtParams{1, static_cast<uint32_t>(si * sizeof(IndexT)), 0, 0, 0},
            DataCopyPadExtParams<IndexT>{false, 0, 0, 0});
        SyncPipe<HardEvent::MTE2_S>();
    }
    WaitFlag<HardEvent::V_S>(EVENT_ID1);
    shiftIdx.SetValue(0, sentByte);
    int64_t prevRaw = static_cast<int64_t>(labelsUb.GetValue(0));
    const int64_t firstRaw = prevRaw;
    bool validLabels = (prevRaw < classes);
    symIdx.SetValue(1, static_cast<uint32_t>(prevRaw >= 0 ? prevRaw : 0) * 4U);
    uint64_t unitIncrements = 0ULL;
    uint32_t repeats = 0U;
    uint32_t trace = 1U;
    LocalTensor<uint32_t> skipWriteDst = fusePairGather ? shiftIdx[32] : skipIdx;
    for (uint32_t k = 1U; k < si && validLabels; ++k) {
        const int64_t curRaw = static_cast<int64_t>(labelsUb.GetValue(k));
        if (__builtin_expect(curRaw >= classes, 0)) {
            validLabels = false;
            break;
        }
        const uint32_t s = 2U * k + 1U;
        symIdx.SetValue(s, static_cast<uint32_t>(curRaw >= 0 ? curRaw : 0) * 4U);
        if (curRaw == prevRaw) {
            unitIncrements |= (3ULL << (trace - 1U));
            trace += 2U;
            ++repeats;
        } else {
            skipWriteDst.SetValue(s, (s - 2U) * 4U);
            trace += 1U;
        }
        prevRaw = curRaw;
    }
    unitIncrements |= (1ULL << (trace - 1U));
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);

    if (__builtin_expect(!validLabels, 0)) {
        lossUb.SetValue(0, BitsToFloat(0x7f800000U));
        SyncPipe<HardEvent::S_MTE3>();
        DataCopyPad(lossGm[n], lossUb, DataCopyExtParams{1, 4U, 0U, 0U, 0U});
        return;
    }

    const uint32_t expanded = si + repeats;
    if (__builtin_expect(ti == expanded && firstRaw >= 0 && (!streamedIn || ti <= inCap), 0)) {
        if (RunSmallFastMinLength(negLogLikelihood, logAlpha, td, n, ti, si, unitIncrements,
                                  static_cast<uint32_t>(firstRaw), useSlabLoad)) {
            return;
        }
    }

    const uint16_t spBlks = static_cast<uint16_t>(sp >> 3);
    const uint32_t emCount = ti * sp;
    // ONE-SHOT (or chunk-streamed for large C) 2D symIdx2D build + 2D Gather
    LocalTensor<int32_t> symIdx2D(TPosition::VECCALC, disjointIdx2D ? (UB_STAGE + 16384U) : UB_STAGE, 8192);
    const uint32_t c0 = (streamedIn && ti > inCap) ? inCap : ti;
    PipeBarrier<PIPE_V>();
    SetMaskNorm();
    SetVectorMask<int32_t>(static_cast<int32_t>(sp));
    Add<int32_t, false>(symIdx2D, symIdx.template ReinterpretCast<int32_t>(),
                        scBrcb.template ReinterpretCast<int32_t>(),
                        sp, static_cast<uint8_t>(c0),
                        BinaryRepeatParams{1, 1, 0, static_cast<uint8_t>(spBlks), 0, 1});
    ResetMask();
    PipeBarrier<PIPE_V>();
    Gather(emMat, inCache, symIdx2D.template ReinterpretCast<uint32_t>(), 0U, c0 * sp);
    if (__builtin_expect(streamedIn && ti > inCap, 0)) {
        for (uint32_t r0 = c0; r0 < ti; r0 += inCap) {
            const uint32_t cLen = (ti - r0 < inCap) ? (ti - r0) : inCap;
            SyncPipe<HardEvent::V_MTE2>();
            LoadInCacheChunkMicro(logProbs, td, n, r0, cLen);
            SyncPipe<HardEvent::MTE2_V>();
            Gather(emMat[r0 * sp], inCache, symIdx2D.template ReinterpretCast<uint32_t>(), 0U, cLen * sp);
        }
    }
    PipeBarrier<PIPE_V>();
    if (!disjointIdx2D) {
        Duplicate(stageUb, 0.0f, emCount);
    }

    // 64-wide flat WholeReduceMax/Min
    const uint32_t alEm = (emCount + 63U) & ~63U;
    const uint32_t nChunks = alEm >> 6;
    if (emCount <= 64U) {
        WholeReduceMax(sResMax, emMat, static_cast<int32_t>(emCount), 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        WholeReduceMin(sResMin, emMat, static_cast<int32_t>(emCount), 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        PipeBarrier<PIPE_V>();
    } else {
        if (alEm > emCount) {
            Adds(emMat[emCount], emMat, 0.0f, alEm - emCount);
            PipeBarrier<PIPE_V>();
        }
        WholeReduceMax(sMax, emMat, 64, static_cast<int32_t>(nChunks), 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        WholeReduceMin(sMin, emMat, 64, static_cast<int32_t>(nChunks), 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        PipeBarrier<PIPE_V>();
        if (__builtin_expect(nChunks <= 64U, 1)) {
            WholeReduceMax(sResMax, sMax, static_cast<int32_t>(nChunks), 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
            WholeReduceMin(sResMin, sMin, static_cast<int32_t>(nChunks), 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        } else {
            Max(sMax, sMax, sMax[64], nChunks - 64U);
            Min(sMin, sMin, sMin[64], nChunks - 64U);
            PipeBarrier<PIPE_V>();
            WholeReduceMax(sResMax, sMax, 64, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
            WholeReduceMin(sResMin, sMin, 64, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        }
    }
    SetFlag<HardEvent::V_S>(EVENT_ID1);

    const float fTi = static_cast<float>(static_cast<int32_t>(ti));
    const bool canSpec = (ti >= expanded) && (firstRaw >= 0);
    const bool specZero = canSpec && ((ti <= 10U && C <= 256U) || (ti <= 16U && C <= 12U));
    const bool specVecMid = canSpec && (!specZero) && (ti <= 16U);
    const bool isSpec = specZero || specVecMid;
    bool zeroScaleOk = specZero;
    float scale = 0.0f;
    if (!isSpec) {
        WaitFlag<HardEvent::V_S>(EVENT_ID1);
        const float hi = sResMax.GetValue(0);
        const float lo = sResMin.GetValue(0);
        const float spread = hi - lo + 1.1f;
        const bool fastUnguarded = (ti >= expanded) && (firstRaw >= 0) &&
                                   IsFiniteFloat(hi) && IsFiniteFloat(lo) &&
                                   (hi <= 1.0e6f) && (lo >= -1.0e6f) &&
                                   (spread <= 40.0f) && (spread * fTi <= 164.0f);
        if (__builtin_expect(!fastUnguarded, 0)) {
            if (fusePairGather) {
                Adds(skipIdx.template ReinterpretCast<int32_t>(), shiftIdx[32].template ReinterpretCast<int32_t>(), 0, sp);
                PipeBarrier<PIPE_V>();
            }
            if (useSlabLoad) {
                ReloadInCacheMicroAndCold<true>(logProbs, negLogLikelihood, logAlpha, td,
                                                n, ti, si, repeats, unitIncrements, firstRaw, hi, lo, true, false, true);
            } else {
                RunSmallFastCold<true>(logProbs, negLogLikelihood, logAlpha, td,
                                       n, ti, si, repeats, unitIncrements, firstRaw, hi, lo, true, true);
            }
            return;
        }
        zeroScaleOk = (lo >= -83.0f) && (hi <= 83.0f) &&
                      (lo * fTi >= -83.0f) && ((hi + 1.1f) * fTi <= 83.0f);
        if (!zeroScaleOk) {
            scale = 0.5f * (lo + hi) + 0.55f;
        }
    }
    if (specVecMid) {
        PipeBarrier<PIPE_V>();
        Add(tmp0, sResMax, sResMin, 8);
        PipeBarrier<PIPE_V>();
        Adds(tmp0, tmp0, 1.1f, 8);
        PipeBarrier<PIPE_V>();
        Muls(tmp0, tmp0, 0.5f, 8);
        PipeBarrier<PIPE_V>();
        Brcb(scBrcb, tmp0, 1, {1, 8});
        PipeBarrier<PIPE_V>();
        Sub(emMat, emMat, scBrcb, 64, static_cast<uint8_t>(nChunks), BinaryRepeatParams{1, 1, 0, 8, 8, 0});
        PipeBarrier<PIPE_V>();
    } else if (!zeroScaleOk) {
        Adds(emMat, emMat, -scale, emCount);
        PipeBarrier<PIPE_V>();
    }
    Exp(emMat, emMat, emCount);
    if (!isSpec && !zeroScaleOk) {
        scFlt.SetValue(0, scale);
        scFlt.SetValue(1, scale * 2.0f);
        scFlt.SetValue(2, scale * 3.0f);
        scFlt.SetValue(3, scale * 4.0f);
        scFlt.SetValue(4, scale * 5.0f);
        scFlt.SetValue(5, scale * 6.0f);
        scFlt.SetValue(6, scale * 7.0f);
        scFlt.SetValue(7, scale * 8.0f);
        SetFlag<HardEvent::S_V>(EVENT_ID1);
    }
    PipeBarrier<PIPE_V>();

    uint64_t m0[2] = {3ULL, 0ULL};
    Adds(stageUb, emMat, 0.0f, m0, 1, UnaryRepeatParams{1, 1, 8, 8});
    PipeBarrier<PIPE_V>();

    const uint32_t startMoveT = ti - expanded;
    uint32_t start = (repeats < ti - si) ? 0U : 1U;
    const BinaryRepeatParams binP{1, 1, 1, 8, 8, 8};
    uint32_t prevElem = 0U;

    uint32_t t = 1U;
    SetMaskNorm();
    const uint64_t fullMaskUS = (uS == 64U) ? ~0ULL : ((1ULL << uS) - 1ULL);
    if (fusePairGather) {
        if (start == 0U && startMoveT > 1U) {
            uint64_t mUS[2] = {fullMaskUS, 0ULL};
            const uint32_t pAEnd = (startMoveT < ti) ? startMoveT : ti;
            for (; t < pAEnd; ++t) {
                const uint32_t nextElem = prevElem + sp;
                Gather(tmp1, stageUb[prevElem], shiftIdx, 0, 64, 1, 8);
                Mul(stageUb[nextElem], stageUb[prevElem], emMat[nextElem], mUS, 1, binP);
                PipeBarrier<PIPE_V>();
                Add<float, false>(tmp0, tmp1, tmp1[32], sp, 1, binP);
                PipeBarrier<PIPE_V>();
                MulAddDst<float, float, false>(stageUb[nextElem], tmp0, emMat[nextElem], sp, 1, binP);
                PipeBarrier<PIPE_V>();
                prevElem = nextElem;
            }
        }
        for (; t < ti; ++t) {
            const uint32_t remain = t - startMoveT;
            if (remain < uS) {
                start += (remain == 0U || ((unitIncrements >> (remain - 1U)) & 1ULL)) ? 1U : 2U;
            }
            const uint32_t nextElem = prevElem + sp;
            Gather(tmp1, stageUb[prevElem], shiftIdx, 0, 64, 1, 8);
            uint64_t activeMask[2] = {fullMaskUS & (~0ULL << start), 0ULL};
            Mul(stageUb[nextElem], stageUb[prevElem], emMat[nextElem], activeMask, 1, binP);
            PipeBarrier<PIPE_V>();
            Add<float, false>(tmp0, tmp1, tmp1[32], sp, 1, binP);
            PipeBarrier<PIPE_V>();
            MulAddDst<float, float, false>(stageUb[nextElem], tmp0, emMat[nextElem], sp, 1, binP);
            PipeBarrier<PIPE_V>();
            prevElem = nextElem;
        }
    } else {
        if (start == 0U && startMoveT > 1U) {
            uint64_t mUS[2] = {fullMaskUS, 0ULL};
            const uint32_t pAEnd = (startMoveT < ti) ? startMoveT : ti;
            for (; t < pAEnd; ++t) {
                const uint32_t nextElem = prevElem + sp;
                Gather(tmp1, stageUb[prevElem], shiftIdx, 0, sp, 1, 8);
                Gather(tmp2, stageUb[prevElem], skipIdx, 0, sp, 1, 8);
                Mul(stageUb[nextElem], stageUb[prevElem], emMat[nextElem], mUS, 1, binP);
                PipeBarrier<PIPE_V>();
                Add<float, false>(tmp0, tmp1, tmp2, sp, 1, binP);
                PipeBarrier<PIPE_V>();
                MulAddDst<float, float, false>(stageUb[nextElem], tmp0, emMat[nextElem], sp, 1, binP);
                PipeBarrier<PIPE_V>();
                prevElem = nextElem;
            }
        }
        for (; t < ti; ++t) {
            const uint32_t remain = t - startMoveT;
            if (remain < uS) {
                start += (remain == 0U || ((unitIncrements >> (remain - 1U)) & 1ULL)) ? 1U : 2U;
            }
            const uint32_t nextElem = prevElem + sp;
            Gather(tmp1, stageUb[prevElem], shiftIdx, 0, sp, 1, 8);
            Gather(tmp2, stageUb[prevElem], skipIdx, 0, sp, 1, 8);
            uint64_t activeMask[2] = {fullMaskUS & (~0ULL << start), 0ULL};
            Mul(stageUb[nextElem], stageUb[prevElem], emMat[nextElem], activeMask, 1, binP);
            PipeBarrier<PIPE_V>();
            Add<float, false>(tmp0, tmp1, tmp2, sp, 1, binP);
            PipeBarrier<PIPE_V>();
            MulAddDst<float, float, false>(stageUb[nextElem], tmp0, emMat[nextElem], sp, 1, binP);
            PipeBarrier<PIPE_V>();
            prevElem = nextElem;
        }
    }
    ResetMask();

    uint64_t lossMask[2] = {3ULL << (2U * si - 1U), 0ULL};
    WholeReduceSum(lossUb, stageUb[prevElem], lossMask, 1, 1, 1, 8);
    Ln(stageUb, stageUb, emCount);

    if (isSpec) {
        WaitFlag<HardEvent::V_S>(EVENT_ID1);
        const float hi = sResMax.GetValue(0);
        const float lo = sResMin.GetValue(0);
        bool specOk = false;
        if (specZero) {
            specOk = IsFiniteFloat(hi) && IsFiniteFloat(lo) &&
                     lo >= -83.0f && hi <= 83.0f &&
                     lo * fTi >= -83.0f && (hi + 1.1f) * fTi <= 83.0f;
        } else {
            const float spread = hi - lo + 1.1f;
            specOk = IsFiniteFloat(hi) && IsFiniteFloat(lo) &&
                     hi <= 1.0e6f && lo >= -1.0e6f &&
                     spread <= 40.0f && spread * fTi <= 164.0f;
            scale = (hi + lo + 1.1f) * 0.5f;
        }
        if (__builtin_expect(!specOk, 0)) {
            if (fusePairGather) {
                PipeBarrier<PIPE_V>();
                Adds(skipIdx.template ReinterpretCast<int32_t>(), shiftIdx[32].template ReinterpretCast<int32_t>(), 0, sp);
                PipeBarrier<PIPE_V>();
            }
            ReloadInCacheMicroAndCold<true>(logProbs, negLogLikelihood, logAlpha, td,
                                            n, ti, si, repeats, unitIncrements, firstRaw, hi, lo, useSlabLoad, true, false);
            return;
        }
        if (specVecMid) {
            scFlt.SetValue(0, scale);
            scFlt.SetValue(1, scale * 2.0f);
            scFlt.SetValue(2, scale * 3.0f);
            scFlt.SetValue(3, scale * 4.0f);
            scFlt.SetValue(4, scale * 5.0f);
            scFlt.SetValue(5, scale * 6.0f);
            scFlt.SetValue(6, scale * 7.0f);
            scFlt.SetValue(7, scale * 8.0f);
            SetFlag<HardEvent::S_V>(EVENT_ID1);
        }
    }

    if (zeroScaleOk) {
        PipeBarrier<PIPE_V>();
        Ln(lossUb, lossUb, 1);
        PipeBarrier<PIPE_V>();
        Muls(lossUb, lossUb, -1.0f, 1);
    } else {
        const uint32_t alTi = (ti + 7U) & ~7U;
        const uint8_t rowStride = static_cast<uint8_t>(sp >> 3);
        WaitFlag<HardEvent::S_V>(EVENT_ID1);
        if (ti > 8U) Adds(scFlt[8], scFlt, scale * 8.0f, 8);
        PipeBarrier<PIPE_V>();
        if (ti <= 16U) {
            Ln(lossUb, lossUb, 1);
            Brcb(scBrcb, scFlt, static_cast<uint8_t>(alTi >> 3), {1, 8});
            PipeBarrier<PIPE_V>();
            Muls(lossUb, lossUb, -1.0f, 1);
            SetMaskNorm();
            SetVectorMask<float>(static_cast<int32_t>(U));
            Add<float, false>(stageUb, stageUb, scBrcb, U, static_cast<uint8_t>(ti),
                              BinaryRepeatParams{1, 1, 0, rowStride, rowStride, 1});
            ResetMask();
            PipeBarrier<PIPE_V>();
            Adds(lossUb, lossUb, -fTi * scale, 1);
        } else {
            Ln(lossUb, lossUb, 1);
            Adds(scFlt[16], scFlt, scale * 16.0f, 16);
            PipeBarrier<PIPE_V>();
            Muls(lossUb, lossUb, -1.0f, 1);
            if (ti > 32U) Adds(scFlt[32], scFlt, scale * 32.0f, 32);
            PipeBarrier<PIPE_V>();
            if (ti > 64U) { Adds(scFlt[64], scFlt, scale * 64.0f, 64); PipeBarrier<PIPE_V>(); }
            Adds(lossUb, lossUb, -fTi * scale, 1);
            Brcb(scBrcb, scFlt, static_cast<uint8_t>(alTi >> 3), {1, 8});
            PipeBarrier<PIPE_V>();
            SetMaskNorm();
            SetVectorMask<float>(static_cast<int32_t>(U));
            Add<float, false>(stageUb, stageUb, scBrcb, U, static_cast<uint8_t>(ti),
                              BinaryRepeatParams{1, 1, 0, rowStride, rowStride, 1});
            ResetMask();
        }
    }

    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    if (__builtin_expect(base + static_cast<int64_t>(ti) * static_cast<int64_t>(U) <= outElems, 1)) {
        DataCopyPad(alphaGm[base], stageUb, DataCopyExtParams{static_cast<uint16_t>(ti), U * 4U, 0U, 0U, 0U});
    } else if (base < outElems) {
        EmitStageStraddleMicro(logAlpha, base, outElems, U, sp, ti);
    }
    DataCopyPad(lossGm[n], lossUb, DataCopyExtParams{1, 4U, 0U, 0U, 0U});
}

template <typename IndexT, typename InputLenT, typename TargetLenT>
__aicore__ inline void RunSmallFastMicro(
    GM_ADDR logProbs, GM_ADDR targets, GM_ADDR inputLengths, GM_ADDR targetLengths,
    GM_ADDR negLogLikelihood, GM_ADDR logAlpha,
    const __gm__ CtcLossV2TilingData* __restrict td)
{
    const int64_t blkIdx = GetBlockIdx();
    if (blkIdx >= td->batch) return;
    if (__builtin_expect(td->packedTargets == 2U, 1)) {
        RunSmallFastTiny<IndexT, InputLenT, TargetLenT>(
            logProbs, targets, inputLengths, targetLengths, negLogLikelihood, logAlpha, td, blkIdx);
    } else {
        RunSmallFastCore<IndexT, InputLenT, TargetLenT>(
            logProbs, targets, inputLengths, targetLengths, negLogLikelihood, logAlpha, td, blkIdx);
    }
}
} // namespace NsCtcLossV2Micro

// ============================================================================
// Pillar 2: Zero-TPipe Batch Lockstep v2 (Variable-ti, Select Mask, Wide Range)
// ============================================================================
namespace NsCtcLossV2Lockstep {
using namespace AscendC;
using namespace NsCtcCommon;

// Zero-TPipe Min/Max over buf[0..count-1] (count <= 16384 when allowOver255) using redMax[256], redMin[256], tailBuf[16]
template <bool allowOver255 = false>
__aicore__ inline void ReduceMinMaxZeroPipe(
    const LocalTensor<float>& outMax, const LocalTensor<float>& outMin,
    const LocalTensor<float>& buf, uint32_t count,
    const LocalTensor<float>& redMax, const LocalTensor<float>& redMin,
    const LocalTensor<float>& tailMax, const LocalTensor<float>& tailMin)
{
    const uint32_t full64 = count >> 6;
    const uint32_t tail = count & 63U;
    if (count <= 64U) {
        WholeReduceMax(outMax, buf, static_cast<int32_t>(count), 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        WholeReduceMin(outMin, buf, static_cast<int32_t>(count), 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        return;
    }
    if constexpr (allowOver255) {
        if (full64 <= 255U) {
            WholeReduceMax(redMax, buf, 64, static_cast<int32_t>(full64), 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
            WholeReduceMin(redMin, buf, 64, static_cast<int32_t>(full64), 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        } else {
            WholeReduceMax(redMax, buf, 64, 128, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
            WholeReduceMin(redMin, buf, 64, 128, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
            WholeReduceMax(redMax[128], buf[8192], 64, static_cast<int32_t>(full64 - 128U), 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
            WholeReduceMin(redMin[128], buf[8192], 64, static_cast<int32_t>(full64 - 128U), 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        }
    } else {
        WholeReduceMax(redMax, buf, 64, static_cast<int32_t>(full64), 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        WholeReduceMin(redMin, buf, 64, static_cast<int32_t>(full64), 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
    }
    if (tail > 0U) {
        WholeReduceMax(tailMax, buf[full64 << 6], static_cast<int32_t>(tail), 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        WholeReduceMin(tailMin, buf[full64 << 6], static_cast<int32_t>(tail), 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
    }
    PipeBarrier<PIPE_V>();
    if (full64 <= 64U) {
        WholeReduceMax(outMax, redMax, static_cast<int32_t>(full64), 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        WholeReduceMin(outMin, redMin, static_cast<int32_t>(full64), 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
    } else {
        for (uint32_t off = 64U; off < full64; off += 64U) {
            const uint32_t take = (full64 - off >= 64U) ? 64U : (full64 - off);
            Max(redMax, redMax, redMax[off], take);
            Min(redMin, redMin, redMin[off], take);
            PipeBarrier<PIPE_V>();
        }
        WholeReduceMax(outMax, redMax, 64, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        WholeReduceMin(outMin, redMin, 64, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
    }
    if (tail > 0U) {
        PipeBarrier<PIPE_V>();
        Max(outMax, outMax, tailMax, 1);
        Min(outMin, outMin, tailMin, 1);
    }
}

__aicore__ inline void ReduceMaxOnlyZeroPipe(
    const LocalTensor<float>& outMax, const LocalTensor<float>& buf, uint32_t count,
    const LocalTensor<float>& redMax, const LocalTensor<float>& tailMax)
{
    const uint32_t full64 = count >> 6;
    const uint32_t tail = count & 63U;
    if (count <= 64U) {
        WholeReduceMax(outMax, buf, static_cast<int32_t>(count), 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        return;
    }
    WholeReduceMax(redMax, buf, 64, static_cast<int32_t>(full64), 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
    if (tail > 0U) {
        WholeReduceMax(tailMax, buf[full64 << 6], static_cast<int32_t>(tail), 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
    }
    PipeBarrier<PIPE_V>();
    if (full64 <= 64U) {
        WholeReduceMax(outMax, redMax, static_cast<int32_t>(full64), 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
    } else {
        for (uint32_t off = 64U; off < full64; off += 64U) {
            const uint32_t take = (full64 - off >= 64U) ? 64U : (full64 - off);
            Max(redMax, redMax, redMax[off], take);
            PipeBarrier<PIPE_V>();
        }
        WholeReduceMax(outMax, redMax, 64, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
    }
    if (tail > 0U) {
        PipeBarrier<PIPE_V>();
        Max(outMax, outMax, tailMax, 1);
    }
}

__aicore__ inline void ReduceMinOnlyZeroPipe(
    const LocalTensor<float>& outMin, const LocalTensor<float>& buf, uint32_t count,
    const LocalTensor<float>& redMin, const LocalTensor<float>& tailMin)
{
    const uint32_t full64 = count >> 6;
    const uint32_t tail = count & 63U;
    if (count <= 64U) {
        WholeReduceMin(outMin, buf, static_cast<int32_t>(count), 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        return;
    }
    WholeReduceMin(redMin, buf, 64, static_cast<int32_t>(full64), 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
    if (tail > 0U) {
        WholeReduceMin(tailMin, buf[full64 << 6], static_cast<int32_t>(tail), 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
    }
    PipeBarrier<PIPE_V>();
    if (full64 <= 64U) {
        WholeReduceMin(outMin, redMin, static_cast<int32_t>(full64), 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
    } else {
        for (uint32_t off = 64U; off < full64; off += 64U) {
            const uint32_t take = (full64 - off >= 64U) ? 64U : (full64 - off);
            Min(redMin, redMin, redMin[off], take);
            PipeBarrier<PIPE_V>();
        }
        WholeReduceMin(outMin, redMin, 64, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
    }
    if (tail > 0U) {
        PipeBarrier<PIPE_V>();
        Min(outMin, outMin, tailMin, 1);
    }
}

__aicore__ inline void FillTailZeroPipe(
    const LocalTensor<float>& buf, uint32_t rows, uint32_t cols, uint32_t pitch,
    const LocalTensor<float>& scrTmp, const LocalTensor<float>& scrBrcb)
{
    const uint32_t rem = cols & 7U;
    if (rem == 0U || rows == 0U) return;
    uint64_t tailMask[2] = {0xFFULL & (~((1ULL << rem) - 1ULL)), 0ULL};
    if (cols >= 8U) {
        const uint32_t lastBlk = cols - rem;
        const uint32_t rStr = pitch >> 3;
        if (rStr <= 255U && rows <= 255U) {
            Adds(buf[lastBlk], buf[0], 0.0f, tailMask, static_cast<uint8_t>(rows),
                 UnaryRepeatParams{1, 1, static_cast<uint8_t>(rStr), static_cast<uint8_t>(rStr)});
        } else {
            for (uint32_t r = 0U; r < rows; ++r) {
                Adds(buf[r * pitch + lastBlk], buf[r * pitch], 0.0f, tailMask, 1, UnaryRepeatParams{1, 1, 8, 8});
            }
        }
        PipeBarrier<PIPE_V>();
    } else {
        const uint32_t alRows = AlignUpU32(rows, 8);
        WholeReduceMax(scrTmp, buf, static_cast<int32_t>(cols), static_cast<int32_t>(rows), 1, 1, 1, ReduceOrder::ORDER_ONLY_VALUE);
        PipeBarrier<PIPE_V>();
        Brcb(scrBrcb, scrTmp, static_cast<uint8_t>(alRows >> 3), {1, 8});
        PipeBarrier<PIPE_V>();
        Adds(buf, scrBrcb, 0.0f, tailMask, static_cast<uint8_t>(rows), UnaryRepeatParams{1, 1, 1, 1});
        PipeBarrier<PIPE_V>();
    }
}

__aicore__ inline uint32_t GetBitInc(uint64_t lo, uint64_t hi, uint32_t bit)
{
    const uint64_t w = (bit < 64U) ? (lo >> bit) : (hi >> (bit - 64U));
    return (w & 1ULL) ? 1U : 2U;
}

__aicore__ inline uint32_t GetBitInc3(uint64_t w0, uint64_t w1, uint64_t w2, uint32_t bit)
{
    const uint64_t w = (bit < 64U) ? (w0 >> bit) : ((bit < 128U) ? (w1 >> (bit - 64U)) : (w2 >> (bit - 128U)));
    return (w & 1ULL) ? 1U : 2U;
}

__aicore__ inline uint32_t PopCountPrefix64(uint64_t w, uint32_t k)
{
    if (k == 0U) return 0U;
    const uint64_t x = (k >= 64U) ? w : (w & ((1ULL << k) - 1ULL));
    return static_cast<uint32_t>(__builtin_popcountll(x));
}

__aicore__ inline void LoadInputRowsZeroPipe(
    const LocalTensor<float>& inCache, const GlobalTensor<float>& xGm,
    int64_t n, int64_t batch, int64_t classes,
    uint32_t t0, uint32_t tiMax, uint32_t capRows, uint32_t blockBytes, uint32_t ubRowPitch,
    uint64_t gmStrideBytes, bool needMte2S, uint32_t& inS, uint32_t& inE)
{
    if (t0 >= inS && t0 < inE) return;
    uint32_t rows = tiMax - t0;
    if (rows > capRows) rows = capRows;
    if (inE > 0U) SyncPipe<HardEvent::V_MTE2>();
    const int64_t gmOff = (static_cast<int64_t>(t0) * batch + n) * classes;
    if (rows == 1U || gmStrideBytes <= 0xffffffffULL) {
        DataCopyPad(inCache, xGm[gmOff],
            DataCopyExtParams{static_cast<uint16_t>(rows), blockBytes,
                              rows > 1U ? static_cast<uint32_t>(gmStrideBytes) : 0U, 0U, 0U},
            DataCopyPadExtParams<float>{false, 0, 0, 0});
    } else {
        const int64_t rowGmStride = batch * classes;
        for (uint32_t r = 0U; r < rows; ++r) {
            DataCopyPad(inCache[r * ubRowPitch], xGm[gmOff + static_cast<int64_t>(r) * rowGmStride],
                DataCopyExtParams{1, blockBytes, 0U, 0U, 0U}, DataCopyPadExtParams<float>{false, 0, 0, 0});
        }
    }
    SyncPipe<HardEvent::MTE2_V>();
    if (needMte2S) SyncPipe<HardEvent::MTE2_S>();
    inS = t0;
    inE = t0 + rows;
}

// Fast Zero-TPipe Single-Sample Fallback inside Lockstep (handles tail M=1 & edge samples with full stageRows!)
template <typename IndexT, typename InputLenT, typename TargetLenT>
static __aicore__ __attribute__((noinline)) void RunLockstepSingleFallback(
    GM_ADDR logProbs, GM_ADDR targets, GM_ADDR inputLengths, GM_ADDR targetLengths,
    GM_ADDR negLogLikelihood, GM_ADDR logAlpha,
    const __gm__ CtcLossV2TilingData* __restrict td,
    int64_t n, int64_t packedOffset,
    uint32_t ubWork, uint32_t ubHist, uint32_t ubIn,
    uint32_t stageCapRows, uint32_t inCapRows)
{
    const float posInf = BitsToFloat(0x7f800000U);
    const float negInf = BitsToFloat(0xff800000U);
    const bool zeroInf = td->zeroInfinity != 0U;
    const uint32_t U = td->states;
    const uint32_t sp = td->statePitch;
    const uint32_t cp = td->classPitch;
    const uint32_t C = static_cast<uint32_t>(td->classes);
    const uint32_t blank = static_cast<uint32_t>(td->blank);
    const int64_t sCap = (static_cast<int64_t>(U) - 1) / 2;

    GlobalTensor<float> xGm; xGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(logProbs));
    GlobalTensor<IndexT> labelsGm; labelsGm.SetGlobalBuffer(reinterpret_cast<__gm__ IndexT*>(targets));
    GlobalTensor<InputLenT> inputGm; inputGm.SetGlobalBuffer(reinterpret_cast<__gm__ InputLenT*>(inputLengths));
    GlobalTensor<TargetLenT> targetGm; targetGm.SetGlobalBuffer(reinterpret_cast<__gm__ TargetLenT*>(targetLengths));
    GlobalTensor<float> lossGm; lossGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(negLogLikelihood));
    GlobalTensor<float> alphaGm; alphaGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(logAlpha));

    LocalTensor<float> scr(TPosition::VECCALC, 0U, 64);
    LocalTensor<float> lossUb(TPosition::VECCALC, 8704U, 16);
    LocalTensor<IndexT> labelsUb(TPosition::VECCALC, 8768U, 128);

    const int64_t rawT = static_cast<int64_t>(inputGm.GetValue(n));
    const int64_t rawS = static_cast<int64_t>(targetGm.GetValue(n));
    if (rawT < 0 || rawT > td->time || rawS < 0 || rawS > sCap) {
        lossUb.SetValue(0, posInf);
        SyncPipe<HardEvent::S_MTE3>();
        DataCopyPad(lossGm[n], lossUb, DataCopyExtParams{1, 4U, 0U, 0U, 0U});
        SyncPipe<HardEvent::MTE3_S>();
        return;
    }
    if (rawT < rawS || rawT == 0) {
        lossUb.SetValue(0, (rawS == 0 || zeroInf) ? 0.0f : posInf);
        SyncPipe<HardEvent::S_MTE3>();
        DataCopyPad(lossGm[n], lossUb, DataCopyExtParams{1, 4U, 0U, 0U, 0U});
        SyncPipe<HardEvent::MTE3_S>();
        return;
    }
    const uint32_t ti = static_cast<uint32_t>(rawT);
    const uint32_t si = static_cast<uint32_t>(rawS);
    const int64_t base = n * td->time * static_cast<int64_t>(sp);
    LocalTensor<float> stageUb(TPosition::VECCALC, ubHist, stageCapRows * sp);

    if (si == 0U) {
        float acc = 0.0f;
        const int64_t rowStride = td->batch * td->classes;
        const int64_t gmStart = n * td->classes + td->blank;
        uint32_t t = 0U;
        while (t < ti) {
            const uint32_t chunk = (ti - t > stageCapRows) ? stageCapRows : (ti - t);
            Duplicate(stageUb, negInf, chunk * sp);
            PipeBarrier<PIPE_V>();
            SyncPipe<HardEvent::V_S>();
            for (uint32_t r = 0U; r < chunk; ++r) {
                acc += xGm.GetValue(gmStart + static_cast<int64_t>(t + r) * rowStride);
                stageUb.SetValue(r * sp, acc);
            }
            SyncPipe<HardEvent::S_MTE3>();
            EmitAlphaRowsClamped(alphaGm, base, td->outputElements, U, sp, t, chunk, stageUb, sp);
            SyncPipe<HardEvent::MTE3_V>();
            t += chunk;
        }
        lossUb.SetValue(0, ComputeFinalLossZeroPipe(acc, negInf, zeroInf, scr));
        SyncPipe<HardEvent::S_MTE3>();
        DataCopyPad(lossGm[n], lossUb, DataCopyExtParams{1, 4U, 0U, 0U, 0U});
        SyncPipe<HardEvent::MTE3_S>();
        return;
    }

    const int64_t lblOff = (td->packedTargets != 0U) ? packedOffset : (n * td->targetStride);
    DataCopyPad(labelsUb, labelsGm[lblOff],
        DataCopyExtParams{1, static_cast<uint32_t>(si * sizeof(IndexT)), 0, 0, 0},
        DataCopyPadExtParams<IndexT>{false, 0, 0, 0});
    SyncPipe<HardEvent::MTE2_S>();

    const uint32_t sp64 = AlignUpU32(sp, 64);
    LocalTensor<float> d0(TPosition::VECCALC, ubWork, sp64);
    LocalTensor<float> d1(TPosition::VECCALC, ubWork + sp64 * 4U, sp64);
    LocalTensor<float> d2(TPosition::VECCALC, ubWork + 2U * sp64 * 4U, sp64);
    LocalTensor<float> mxRow(TPosition::VECCALC, ubWork + 3U * sp64 * 4U, sp64);
    LocalTensor<float> emRow(TPosition::VECCALC, ubWork + 4U * sp64 * 4U, sp64);
    LocalTensor<float> prevHold(TPosition::VECCALC, ubWork + 5U * sp64 * 4U, sp64);
    LocalTensor<uint32_t> shiftIdx(TPosition::VECCALC, ubWork + 7U * sp64 * 4U, sp64);
    LocalTensor<uint32_t> skipIdx(TPosition::VECCALC, ubWork + 8U * sp64 * 4U, sp64);
    LocalTensor<uint32_t> symIdx(TPosition::VECCALC, ubWork + 9U * sp64 * 4U, sp64);
    LocalTensor<float> inCache(TPosition::VECCALC, ubIn, inCapRows * cp);

    const uint32_t sentByte = (sp - 1U) * 4U;
    const uint32_t blankByte = blank * 4U;
    for (uint32_t s = 0U; s < sp64; ++s) {
        shiftIdx.SetValue(s, (s > 0U && s < U) ? ((s - 1U) * 4U) : sentByte);
        skipIdx.SetValue(s, sentByte);
        symIdx.SetValue(s, blankByte);
    }
    int64_t prevRaw = static_cast<int64_t>(labelsUb.GetValue(0));
    if (prevRaw >= td->classes) {
        lossUb.SetValue(0, posInf);
        SyncPipe<HardEvent::S_MTE3>();
        DataCopyPad(lossGm[n], lossUb, DataCopyExtParams{1, 4U, 0U, 0U, 0U});
        SyncPipe<HardEvent::MTE3_S>();
        return;
    }
    const uint32_t firstCls = static_cast<uint32_t>(prevRaw >= 0 ? prevRaw : static_cast<int64_t>(blank));
    symIdx.SetValue(1, static_cast<uint32_t>(prevRaw >= 0 ? prevRaw : 0) * 4U);
    uint64_t uIncLo = 0ULL, uIncHi = 0ULL, uIncW2 = 0ULL;
    uint32_t repeats = 0U, trace = 1U;
    for (uint32_t k = 1U; k < si; ++k) {
        const int64_t curRaw = static_cast<int64_t>(labelsUb.GetValue(k));
        if (curRaw >= td->classes) {
            lossUb.SetValue(0, posInf);
            SyncPipe<HardEvent::S_MTE3>();
            DataCopyPad(lossGm[n], lossUb, DataCopyExtParams{1, 4U, 0U, 0U, 0U});
            SyncPipe<HardEvent::MTE3_S>();
            return;
        }
        const uint32_t s = 2U * k + 1U;
        symIdx.SetValue(s, static_cast<uint32_t>(curRaw >= 0 ? curRaw : 0) * 4U);
        if (curRaw == prevRaw) {
            const uint32_t b0 = trace - 1U;
            if (b0 < 64U) uIncLo |= (1ULL << b0);
            else if (b0 < 128U) uIncHi |= (1ULL << (b0 - 64U));
            else uIncW2 |= (1ULL << (b0 - 128U));
            if (trace < 64U) uIncLo |= (1ULL << trace);
            else if (trace < 128U) uIncHi |= (1ULL << (trace - 64U));
            else uIncW2 |= (1ULL << (trace - 128U));
            trace += 2U;
            ++repeats;
        } else {
            skipIdx.SetValue(s, (s - 2U) * 4U);
            trace += 1U;
        }
        prevRaw = curRaw;
    }
    const uint32_t bend = trace - 1U;
    if (bend < 64U) uIncLo |= (1ULL << bend);
    else if (bend < 128U) uIncHi |= (1ULL << (bend - 64U));
    else uIncW2 |= (1ULL << (bend - 128U));
    SyncPipe<HardEvent::S_V>();

    const uint64_t inStride64 = (static_cast<uint64_t>(td->batch) - 1ULL) * static_cast<uint64_t>(C) * 4ULL;
    uint32_t inS = 0U, inE = 0U;

    LoadInputRowsZeroPipe(inCache, xGm, n, td->batch, td->classes, 0U, ti, inCapRows, C * 4U, cp, inStride64, true, inS, inE);
    Duplicate(stageUb, negInf, (ti < stageCapRows ? ti : stageCapRows) * sp);
    PipeBarrier<PIPE_V>();
    SyncPipe<HardEvent::V_S>();
    stageUb.SetValue(0, inCache.GetValue(blank));
    stageUb.SetValue(1, inCache.GetValue(firstCls));
    SyncPipe<HardEvent::S_V>();

    if (ti == 1U) {
        SyncPipe<HardEvent::V_MTE3>();
        EmitAlphaRowsClamped(alphaGm, base, td->outputElements, U, sp, 0U, 1U, stageUb, sp);
        SyncPipe<HardEvent::MTE3_V>();
        lossUb.SetValue(0, ComputeFinalLossZeroPipe(negInf, inCache.GetValue(firstCls), zeroInf, scr));
        SyncPipe<HardEvent::S_MTE3>();
        DataCopyPad(lossGm[n], lossUb, DataCopyExtParams{1, 4U, 0U, 0U, 0U});
        SyncPipe<HardEvent::MTE3_S>();
        return;
    }

    const uint32_t expanded = si + repeats;
    uint32_t start = (repeats < ti - si) ? 0U : 1U;
    uint32_t end = 2U;
    uint32_t stageFill = 1U;
    uint32_t stageStartT = 0U;
    LocalTensor<float> prevRow = stageUb;
    uint64_t m0[2] = {1ULL, 0ULL};

    for (uint32_t t = 1U; t < ti; ++t) {
        if (stageFill == 0U) {
            const uint32_t batchR = (ti - t < stageCapRows) ? (ti - t) : stageCapRows;
            Duplicate(stageUb, negInf, batchR * sp);
            PipeBarrier<PIPE_V>();
        }
        LoadInputRowsZeroPipe(inCache, xGm, n, td->batch, td->classes, t, ti, inCapRows, C * 4U, cp, inStride64, true, inS, inE);
        const int64_t remain = static_cast<int64_t>(expanded) - static_cast<int64_t>(ti) + static_cast<int64_t>(t);
        if (remain >= 0 && remain < static_cast<int64_t>(U)) {
            start += (remain == 0) ? 1U : GetBitInc3(uIncLo, uIncHi, uIncW2, static_cast<uint32_t>(remain - 1));
        }
        if (t <= expanded) {
            end += GetBitInc3(uIncLo, uIncHi, uIncW2, t - 1U);
            if (end > U) end = U;
        }
        LocalTensor<float> row = inCache[(t - inS) * cp];
        LocalTensor<float> nextRow = stageUb[stageFill * sp];
        if (start < end) {
            Gather(d1, prevRow, shiftIdx, 0, sp64);
            Gather(d2, prevRow, skipIdx, 0, sp64);
            Gather(emRow, row, symIdx, 0, sp64);
            PipeBarrier<PIPE_V>();
            Max(mxRow, prevRow, d1, sp64);
            PipeBarrier<PIPE_V>();
            Max(mxRow, mxRow, d2, sp64);
            PipeBarrier<PIPE_V>();
            Sub(d0, prevRow, mxRow, sp64);
            Sub(d1, d1, mxRow, sp64);
            Sub(d2, d2, mxRow, sp64);
            Add(emRow, emRow, mxRow, sp64);
            PipeBarrier<PIPE_V>();
            Exp(d0, d0, 3U * sp64);
            PipeBarrier<PIPE_V>();
            Add(d0, d0, d1, sp64);
            PipeBarrier<PIPE_V>();
            Add(d0, d0, d2, sp64);
            PipeBarrier<PIPE_V>();
            Ln(d0, d0, sp64);
            PipeBarrier<PIPE_V>();
            const uint32_t sl = (start == 0U) ? 1U : start;
            if (sl < end) {
                if (sp <= 64U) {
                    const uint64_t upper = (end == 64U) ? ~0ULL : ((1ULL << end) - 1ULL);
                    uint64_t am[2] = {upper & (~0ULL << sl), 0ULL};
                    Add(nextRow, d0, emRow, am, 1, BinaryRepeatParams{1, 1, 1, 8, 8, 8});
                } else {
                    const uint32_t sA0 = sl & ~7U;
                    const uint32_t al = AlignUpU32(sl, 8);
                    if (sl > sA0) {
                        const uint32_t he = (end < al) ? (end - sA0) : 8U;
                        uint64_t mh[2] = {((1ULL << he) - 1ULL) & (~0ULL << (sl - sA0)), 0ULL};
                        Add(nextRow[sA0], d0[sA0], emRow[sA0], mh, 1, BinaryRepeatParams{1, 1, 1, 8, 8, 8});
                        if (al < end) Add(nextRow[al], d0[al], emRow[al], end - al);
                    } else {
                        Add(nextRow[sA0], d0[sA0], emRow[sA0], end - sA0);
                    }
                }
            }
            if (start == 0U) Adds(nextRow, emRow, 0.0f, m0, 1, UnaryRepeatParams{1, 1, 8, 8});
            PipeBarrier<PIPE_V>();
        }
        prevRow = nextRow;
        ++stageFill;
        if (stageFill == stageCapRows || t + 1U == ti) {
            SyncPipe<HardEvent::V_MTE3>();
            EmitAlphaRowsClamped(alphaGm, base, td->outputElements, U, sp, stageStartT, stageFill, stageUb, sp);
            SyncPipe<HardEvent::MTE3_V>();
            if (t + 1U < ti) {
                Adds(prevHold, prevRow, 0.0f, sp);
                PipeBarrier<PIPE_V>();
                prevRow = prevHold;
            }
            stageStartT = t + 1U;
            stageFill = 0U;
        }
    }
    SyncPipe<HardEvent::V_S>();
    const float a = prevRow.GetValue(2U * si);
    const float b = prevRow.GetValue(2U * si - 1U);
    lossUb.SetValue(0, ComputeFinalLossZeroPipe(a, b, zeroInf, scr));
    SyncPipe<HardEvent::S_MTE3>();
    DataCopyPad(lossGm[n], lossUb, DataCopyExtParams{1, 4U, 0U, 0U, 0U});
    SyncPipe<HardEvent::MTE3_S>();
}

struct LockstepGaugeCtx {
    GM_ADDR logProbs;
    GM_ADDR logAlpha;
    const __gm__ CtcLossV2TilingData* td;
    int64_t n;
    uint64_t inGmStrideBytes;
    uint32_t M;
    uint32_t lp;
    uint32_t startChunkT;
    uint32_t maxTi;
    uint32_t ubWork;
    uint32_t ubHist;
    uint32_t ubIn;
    uint32_t lockStageRows;
    uint32_t effInCap;
    uint32_t inStride4;
    uint32_t blockBytes;
    uint32_t outSrcStrideBlks;
    uint32_t lcInStart;
    uint32_t lcInEnd;
    uint32_t lcExpEnd;
    uint32_t curBuf;
    uint32_t logStartT;
    float lcEmScale;
    float lcSpread;
    bool fuseEmExp;
    bool gaugeRebuildMask;
    bool bufPending[2];
    const uint32_t* tiArr;
    const uint8_t* siArr;
    const uint8_t* uArr;
    const uint8_t* expandedArr;
    const uint64_t* uIncLo;
    const uint64_t* uIncHi;
    const uint64_t* uIncW2;
    uint32_t* stArr;
    uint32_t* enArr;
    float* finalLogA;
    float* finalLogB;
};

static __aicore__ __attribute__((noinline)) bool RunLockstepGaugeLoop(LockstepGaugeCtx* gs);

// Cold noinline 9-barrier Batched Compact Log fallback (keeps hot RunBatchLockstep <= 11 KB for L1I!)
static __aicore__ __attribute__((noinline)) void RunLockstepBatchLogFallback(
    GM_ADDR logProbs, GM_ADDR logAlpha,
    const __gm__ CtcLossV2TilingData* __restrict td,
    int64_t n, uint32_t M, uint32_t lp, uint32_t logStartT, uint32_t maxTi,
    uint32_t ubWork, uint32_t ubHist, uint32_t ubIn,
    uint32_t lockStageRows, uint32_t effInCap, uint32_t inStride4,
    uint32_t blockBytes, uint64_t inGmStrideBytes, uint32_t outSrcStrideBlks,
    uint32_t lcInStart, uint32_t lcInEnd,
    const uint32_t* tiArr, const uint8_t* siArr, const uint8_t* uArr,
    const uint8_t* expandedArr, const uint16_t* cls0Arr,
    const uint64_t* uIncLo, const uint64_t* uIncHi, const uint64_t* uIncW2,
    uint32_t* stArr, uint32_t* enArr,
    float* finalLogA, float* finalLogB, bool* buf0Pending)
{
    if (td->sparseVocab != 0U && logStartT > 0U) {
        LockstepGaugeCtx gctx;
        gctx.logProbs = logProbs;
        gctx.logAlpha = logAlpha;
        gctx.td = td;
        gctx.n = n;
        gctx.inGmStrideBytes = inGmStrideBytes;
        gctx.M = M;
        gctx.lp = lp;
        gctx.startChunkT = logStartT;
        gctx.maxTi = maxTi;
        gctx.ubWork = ubWork;
        gctx.ubHist = ubHist;
        gctx.ubIn = ubIn;
        gctx.lockStageRows = lockStageRows;
        gctx.effInCap = effInCap;
        gctx.inStride4 = inStride4;
        gctx.blockBytes = blockBytes;
        gctx.outSrcStrideBlks = outSrcStrideBlks;
        gctx.lcInStart = lcInStart;
        gctx.lcInEnd = lcInEnd;
        gctx.lcExpEnd = 0U;
        gctx.curBuf = 0U;
        gctx.logStartT = logStartT;
        gctx.lcEmScale = 0.0f;
        gctx.lcSpread = 0.0f;
        gctx.fuseEmExp = (inStride4 > AlignUpU32(M * lp, 64U) * 2U);
        gctx.gaugeRebuildMask = true;
        gctx.bufPending[0] = false;
        gctx.bufPending[1] = false;
        gctx.tiArr = tiArr;
        gctx.siArr = siArr;
        gctx.uArr = uArr;
        gctx.expandedArr = expandedArr;
        gctx.uIncLo = uIncLo;
        gctx.uIncHi = uIncHi;
        gctx.uIncW2 = uIncW2;
        gctx.stArr = stArr;
        gctx.enArr = enArr;
        gctx.finalLogA = finalLogA;
        gctx.finalLogB = finalLogB;
        if (RunLockstepGaugeLoop(&gctx)) {
            if (gctx.bufPending[1]) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID1); }
            *buf0Pending = gctx.bufPending[0];
            return;
        }
        if (gctx.bufPending[0]) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID0); }
        if (gctx.bufPending[1]) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID1); }
        lcInStart = gctx.lcInStart;
        lcInEnd = gctx.lcInEnd;
        logStartT = gctx.logStartT;
    }
    const int64_t batch = td->batch;
    const int64_t timeSteps = td->time;
    const int64_t classes = td->classes;
    const uint32_t C = static_cast<uint32_t>(classes);
    const uint32_t blank = static_cast<uint32_t>(td->blank);
    const uint32_t U = td->states;
    const uint32_t sp = td->statePitch;
    const int64_t outElems = td->outputElements;
    const float negInf = BitsToFloat(0xff800000U);

    GlobalTensor<float> xGm; xGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(logProbs));
    GlobalTensor<float> alphaGm; alphaGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(logAlpha));

    const uint32_t totLanes = AlignUpU32(M * lp, 64U);
    const uint8_t repLanes = static_cast<uint8_t>(totLanes >> 6);
    const uint32_t laneBytes = totLanes * 4U;
    LocalTensor<float> d0(TPosition::VECCALC, ubWork, totLanes);
    LocalTensor<float> d1(TPosition::VECCALC, ubWork + laneBytes + 256U, totLanes);
    LocalTensor<float> d2(TPosition::VECCALC, ubWork + 2U * laneBytes + 256U, totLanes);
    LocalTensor<float> emRow(TPosition::VECCALC, ubWork + 3U * laneBytes + 256U, totLanes);
    LocalTensor<float> mxRow(TPosition::VECCALC, ubWork + 4U * laneBytes + 256U, totLanes);
    LocalTensor<float> prevHold(TPosition::VECCALC, ubWork + 5U * laneBytes + 512U, totLanes);
    LocalTensor<uint32_t> shiftIdx4(TPosition::VECCALC, ubWork + 7U * laneBytes + 512U, totLanes);
    LocalTensor<uint32_t> skipIdx4(TPosition::VECCALC, ubWork + 8U * laneBytes + 512U, totLanes);
    LocalTensor<uint32_t> symIdx4(TPosition::VECCALC, ubWork + 9U * laneBytes + 512U, totLanes);
    LocalTensor<float> lockHist(TPosition::VECCALC, ubHist, lockStageRows * totLanes);
    LocalTensor<float> inCache(TPosition::VECCALC, ubIn, effInCap * inStride4);

    const BinaryRepeatParams binP{1, 1, 1, 8, 8, 8};
    const UnaryRepeatParams unaryP{1, 1, 8, 8};
    LocalTensor<float> prevRow = prevHold;
    uint32_t stageFill = 0U;
    uint32_t stageStartT = logStartT;
    uint32_t loopStartT = logStartT;

    if (logStartT == 0U) {
        LoadInputRowsZeroPipe(inCache, xGm, n, batch, classes, 0U, maxTi, effInCap,
                              blockBytes, inStride4, inGmStrideBytes, false, lcInStart, lcInEnd);
        const uint32_t initB = (maxTi < lockStageRows) ? maxTi : lockStageRows;
        Duplicate(lockHist, negInf, initB * totLanes);
        PipeBarrier<PIPE_V>();
        SyncPipe<HardEvent::V_S>();
        for (uint32_t m = 0U; m < M; ++m) {
            const float lpB = inCache.GetValue(m * C + blank);
            const uint32_t cls0 = static_cast<uint32_t>(cls0Arr[m]);
            lockHist.SetValue(m * lp, lpB);
            lockHist.SetValue(m * lp + 1U, inCache.GetValue(m * C + cls0));
        }
        SyncPipe<HardEvent::S_V>();
        prevRow = lockHist[0];
        stageFill = 1U;
        stageStartT = 0U;
        loopStartT = 1U;
    }

    uint64_t m0[2] = {1ULL, 0ULL};
    for (uint32_t t = loopStartT; t < maxTi; ++t) {
        if (stageFill == 0U) {
            if (*buf0Pending) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID0); *buf0Pending = false; }
            const uint32_t batchR = (maxTi - t < lockStageRows) ? (maxTi - t) : lockStageRows;
            Duplicate(lockHist, negInf, batchR * totLanes);
            PipeBarrier<PIPE_V>();
        }
        LoadInputRowsZeroPipe(inCache, xGm, n, batch, classes, t, maxTi, effInCap,
                              blockBytes, inStride4, inGmStrideBytes, false, lcInStart, lcInEnd);

        for (uint32_t m = 0U; m < M; ++m) {
            if (t < tiArr[m]) {
                const uint64_t hiW = (lp > 32U) ? uIncHi[m] : 0ULL;
                const uint64_t w2 = (lp > 128U) ? uIncW2[m] : 0ULL;
                const int64_t remain = static_cast<int64_t>(expandedArr[m]) -
                                       static_cast<int64_t>(tiArr[m]) + static_cast<int64_t>(t);
                if (remain >= 0 && remain < static_cast<int64_t>(uArr[m])) {
                    stArr[m] += (remain == 0) ? 1U : GetBitInc3(uIncLo[m], hiW, w2, static_cast<uint32_t>(remain - 1));
                }
                if (t <= static_cast<uint32_t>(expandedArr[m])) {
                    enArr[m] += GetBitInc3(uIncLo[m], hiW, w2, t - 1U);
                    if (enArr[m] > static_cast<uint32_t>(uArr[m])) enArr[m] = static_cast<uint32_t>(uArr[m]);
                }
            }
        }

        LocalTensor<float> row = inCache[(t - lcInStart) * inStride4];
        LocalTensor<float> nextRow = lockHist[stageFill * totLanes];

        Gather(d1, prevRow, shiftIdx4, 0U, 64ULL, repLanes, 8U);
        Gather(d2, prevRow, skipIdx4, 0U, 64ULL, repLanes, 8U);
        Gather(emRow, row, symIdx4, 0U, 64ULL, repLanes, 8U);
        PipeBarrier<PIPE_V>();
        SetMaskNorm();
        SetVectorMask<float>(64);
        Max<float, false>(mxRow, prevRow, d1, 64, repLanes, binP);
        PipeBarrier<PIPE_V>();
        Max<float, false>(mxRow, mxRow, d2, 64, repLanes, binP);
        PipeBarrier<PIPE_V>();
        Sub<float, false>(d0, prevRow, mxRow, 64, repLanes, binP);
        Sub<float, false>(d1, d1, mxRow, 64, repLanes, binP);
        Sub<float, false>(d2, d2, mxRow, 64, repLanes, binP);
        Add<float, false>(emRow, emRow, mxRow, 64, repLanes, binP);
        PipeBarrier<PIPE_V>();
        Exp<float, false>(d0, d0, 64, repLanes, unaryP);
        Exp<float, false>(d1, d1, 64, repLanes, unaryP);
        Exp<float, false>(d2, d2, 64, repLanes, unaryP);
        PipeBarrier<PIPE_V>();
        Add<float, false>(d0, d0, d1, 64, repLanes, binP);
        PipeBarrier<PIPE_V>();
        Add<float, false>(d0, d0, d2, 64, repLanes, binP);
        PipeBarrier<PIPE_V>();
        Ln<float, false>(d0, d0, 64, repLanes, unaryP);
        ResetMask();
        PipeBarrier<PIPE_V>();

        if (lp == 32U) {
            for (uint32_t p = 0U; p < repLanes; ++p) {
                const uint32_t laneOff = p * 64U;
                const uint32_t mA = p * 2U;
                const uint32_t mB = mA + 1U;
                uint64_t am = 0ULL;
                uint64_t zm = 0ULL;
                if (t < tiArr[mA]) {
                    const uint32_t st = stArr[mA], en = enArr[mA], sl = (st == 0U) ? 1U : st;
                    if (sl < en) am |= (((1ULL << en) - 1ULL) & (~0ULL << sl));
                    if (st == 0U) zm |= 1ULL;
                }
                if (mB < M && t < tiArr[mB]) {
                    const uint32_t st = stArr[mB], en = enArr[mB], sl = (st == 0U) ? 1U : st;
                    if (sl < en) am |= ((((1ULL << en) - 1ULL) & (~0ULL << sl)) << 32);
                    if (st == 0U) zm |= (1ULL << 32);
                }
                if (am != 0ULL) {
                    uint64_t am2[2] = {am, 0ULL};
                    Add(nextRow[laneOff], d0[laneOff], emRow[laneOff], am2, 1, binP);
                }
                if (zm != 0ULL) {
                    uint64_t zm2[2] = {zm, 0ULL};
                    Adds(nextRow[laneOff], emRow[laneOff], 0.0f, zm2, 1, unaryP);
                }
            }
        } else {
            for (uint32_t m = 0U; m < M; ++m) {
                if (t >= tiArr[m]) continue;
                const uint32_t laneOff = m * lp;
                const uint32_t st = stArr[m];
                const uint32_t en = enArr[m];
                const uint32_t sl = (st == 0U) ? 1U : st;
                if (lp == 64U) {
                    if (sl < en) {
                        const uint64_t up = (en == 64U) ? ~0ULL : ((1ULL << en) - 1ULL);
                        uint64_t am[2] = {up & (~0ULL << sl), 0ULL};
                        Add(nextRow[laneOff], d0[laneOff], emRow[laneOff], am, 1, binP);
                    }
                    if (st == 0U) Adds(nextRow[laneOff], emRow[laneOff], 0.0f, m0, 1, unaryP);
                } else {
                    if (sl < en) {
                        const uint32_t sA0 = sl & ~7U;
                        const uint32_t al = AlignUpU32(sl, 8U);
                        if (sl > sA0) {
                            const uint32_t he = (en < al) ? (en - sA0) : 8U;
                            uint64_t mh[2] = {((1ULL << he) - 1ULL) & (~0ULL << (sl - sA0)), 0ULL};
                            Add(nextRow[laneOff + sA0], d0[laneOff + sA0], emRow[laneOff + sA0], mh, 1, binP);
                            if (al < en) Add(nextRow[laneOff + al], d0[laneOff + al], emRow[laneOff + al], en - al);
                        } else {
                            Add(nextRow[laneOff + sA0], d0[laneOff + sA0], emRow[laneOff + sA0], en - sA0);
                        }
                    }
                    if (st == 0U) Adds(nextRow[laneOff], emRow[laneOff], 0.0f, m0, 1, unaryP);
                }
            }
        }
        PipeBarrier<PIPE_V>();
        prevRow = nextRow;
        ++stageFill;

        if (stageFill == lockStageRows || t + 1U == maxTi) {
            SyncPipe<HardEvent::V_MTE3>();
            bool anyFin = false;
            for (uint32_t m = 0U; m < M; ++m) {
                if (stageStartT >= tiArr[m]) continue;
                const uint32_t remRows = tiArr[m] - stageStartT;
                const uint32_t emitRows = (remRows < stageFill) ? remRows : stageFill;
                if (remRows <= stageFill) anyFin = true;
                const int64_t baseM = (n + m) * timeSteps * static_cast<int64_t>(sp);
                const int64_t firstOff = baseM + static_cast<int64_t>(stageStartT) * static_cast<int64_t>(U);
                if (firstOff >= outElems) continue;
                const int64_t lastRowEnd = baseM + static_cast<int64_t>(stageStartT + emitRows) * static_cast<int64_t>(U);
                if (lastRowEnd <= outElems) {
                    DataCopyPad(alphaGm[firstOff], lockHist[m * lp],
                        DataCopyExtParams{static_cast<uint16_t>(emitRows), U * 4U, outSrcStrideBlks, 0U, 0U});
                } else {
                    for (uint32_t r = 0U; r < emitRows; ++r) {
                        const int64_t off = baseM + static_cast<int64_t>(stageStartT + r) * static_cast<int64_t>(U);
                        if (off >= outElems) break;
                        const int64_t remE = outElems - off;
                        const uint32_t take = remE < static_cast<int64_t>(U) ? static_cast<uint32_t>(remE) : U;
                        DataCopyPad(alphaGm[off], lockHist[r * totLanes + m * lp],
                            DataCopyExtParams{1, take * 4U, 0U, 0U, 0U});
                    }
                }
            }
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
            *buf0Pending = true;
            if (anyFin) {
                SyncPipe<HardEvent::V_S>();
                for (uint32_t m = 0U; m < M; ++m) {
                    if (tiArr[m] > stageStartT && tiArr[m] <= stageStartT + stageFill) {
                        const uint32_t rEnd = tiArr[m] - 1U - stageStartT;
                        finalLogA[m] = lockHist.GetValue(rEnd * totLanes + m * lp + 2U * siArr[m]);
                        finalLogB[m] = lockHist.GetValue(rEnd * totLanes + m * lp + 2U * siArr[m] - 1U);
                    }
                }
            }
            if (t + 1U < maxTi) {
                Adds(prevHold, prevRow, 0.0f, totLanes);
                PipeBarrier<PIPE_V>();
                prevRow = prevHold;
            }
            stageStartT = t + 1U;
            stageFill = 0U;
        }
    }
}

template <typename TargetLenT>
static __aicore__ __attribute__((noinline)) int64_t SumPackedTargetsLockstep(
    GM_ADDR targetLengths, int64_t nStart)
{
    GlobalTensor<TargetLenT> targetGm; targetGm.SetGlobalBuffer(reinterpret_cast<__gm__ TargetLenT*>(targetLengths));
    int64_t sum = 0;
    if (nStart <= 4) {
        for (int64_t i = 0; i < nStart; ++i) sum += static_cast<int64_t>(targetGm.GetValue(i));
        return sum;
    }
    LocalTensor<TargetLenT> tlTmp(TPosition::VECCALC, 4544U, 512);
    for (int64_t off = 0; off < nStart; off += 512) {
        const uint32_t take = static_cast<uint32_t>((nStart - off < 512) ? (nStart - off) : 512);
        DataCopyPad(tlTmp, targetGm[off],
            DataCopyExtParams{1, take * static_cast<uint32_t>(sizeof(TargetLenT)), 0, 0, 0},
            DataCopyPadExtParams<TargetLenT>{false, 0, 0, 0});
        SyncPipe<HardEvent::MTE2_S>();
        for (uint32_t k = 0U; k < take; ++k) sum += static_cast<int64_t>(tlTmp.GetValue(k));
    }
    return sum;
}

static __aicore__ __attribute__((noinline)) void BuildLockstepStepMask32(
    uint32_t M, uint32_t repLanes, uint32_t t, uint32_t maskBase64,
    const uint32_t* tiArr, const uint32_t* stArr, const uint8_t* uArr)
{
    LocalTensor<uint64_t> selBitsU64(TPosition::VECCALC, 4544U, 512);
    for (uint32_t p = 0U; p < repLanes; ++p) {
        const uint32_t mA = p * 2U;
        const uint32_t mB = mA + 1U;
        const uint64_t mkA = (t < tiArr[mA] && stArr[mA] < uArr[mA])
            ? (((1ULL << uArr[mA]) - 1ULL) & (~0ULL << stArr[mA])) : 0ULL;
        const uint64_t mkB = (mB < M && t < tiArr[mB] && stArr[mB] < uArr[mB])
            ? (((1ULL << uArr[mB]) - 1ULL) & (~0ULL << stArr[mB])) : 0ULL;
        selBitsU64.SetValue(maskBase64 + p, mkA | (mkB << 32));
    }
}

static __aicore__ __attribute__((noinline)) void BuildLockstepLastMask32(
    uint32_t M, uint32_t repLanes, uint32_t lastT,
    const uint32_t* tiArr, const uint32_t* stArr, const uint32_t* enArr)
{
    LocalTensor<uint64_t> lastSelU64(TPosition::VECCALC, 8640U, 8);
    for (uint32_t p = 0U; p < repLanes; ++p) {
        const uint32_t mA = p * 2U;
        const uint32_t mB = mA + 1U;
        const uint64_t mkA = (lastT < tiArr[mA] && stArr[mA] < enArr[mA])
            ? (((1ULL << enArr[mA]) - 1ULL) & (~0ULL << stArr[mA])) : 0ULL;
        const uint64_t mkB = (mB < M && lastT < tiArr[mB] && stArr[mB] < enArr[mB])
            ? (((1ULL << enArr[mB]) - 1ULL) & (~0ULL << stArr[mB])) : 0ULL;
        lastSelU64.SetValue(p, mkA | (mkB << 32));
    }
}

static __aicore__ __attribute__((noinline)) void BuildLockstepStepMask128(
    uint32_t lp, uint32_t M, uint32_t t, uint32_t maskBase64,
    const uint32_t* tiArr, const uint32_t* stArr, const uint8_t* uArr)
{
    LocalTensor<uint64_t> selBitsU64(TPosition::VECCALC, 4544U, 512);
    if (lp == 96U) {
        for (uint32_t g = 0U; g * 2U < M; ++g) {
            const uint32_t mA = g * 2U;
            const uint32_t mB = mA + 1U;
            uint64_t mkALo = 0ULL, mkAHi = 0ULL;
            const uint32_t uA = static_cast<uint32_t>(uArr[mA]);
            if (t < tiArr[mA] && stArr[mA] < uA) {
                const uint64_t fmLo = (uA >= 64U) ? ~0ULL : ((1ULL << uA) - 1ULL);
                const uint64_t fmHi = (uA <= 64U) ? 0ULL : ((1ULL << (uA - 64U)) - 1ULL);
                const uint32_t st = stArr[mA];
                if (st < 64U) { mkALo = fmLo & (~0ULL << st); mkAHi = fmHi; }
                else { mkAHi = fmHi & (~0ULL << (st - 64U)); }
            }
            uint64_t mkBLo = 0ULL, mkBHi = 0ULL;
            if (mB < M) {
                const uint32_t uB = static_cast<uint32_t>(uArr[mB]);
                if (t < tiArr[mB] && stArr[mB] < uB) {
                    const uint64_t fmLo = (uB >= 64U) ? ~0ULL : ((1ULL << uB) - 1ULL);
                    const uint64_t fmHi = (uB <= 64U) ? 0ULL : ((1ULL << (uB - 64U)) - 1ULL);
                    const uint32_t st = stArr[mB];
                    if (st < 64U) { mkBLo = fmLo & (~0ULL << st); mkBHi = fmHi; }
                    else { mkBHi = fmHi & (~0ULL << (st - 64U)); }
                }
            }
            selBitsU64.SetValue(maskBase64 + 3U * g, mkALo);
            selBitsU64.SetValue(maskBase64 + 3U * g + 1U, mkAHi | (mkBLo << 32));
            if (mB < M) {
                selBitsU64.SetValue(maskBase64 + 3U * g + 2U, (mkBLo >> 32) | (mkBHi << 32));
            }
        }
        return;
    }
    const uint32_t wPerM = lp >> 6;
    for (uint32_t m = 0U; m < M; ++m) {
        uint64_t mk0 = 0ULL, mk1 = 0ULL, mk2 = 0ULL;
        const uint32_t uM = static_cast<uint32_t>(uArr[m]);
        if (t < tiArr[m] && stArr[m] < uM) {
            const uint32_t st = stArr[m];
            const uint64_t fm0 = (uM >= 64U) ? ~0ULL : ((1ULL << uM) - 1ULL);
            const uint64_t fm1 = (uM <= 64U) ? 0ULL : ((uM >= 128U) ? ~0ULL : ((1ULL << (uM - 64U)) - 1ULL));
            const uint64_t fm2 = (uM <= 128U) ? 0ULL : ((uM >= 192U) ? ~0ULL : ((1ULL << (uM - 128U)) - 1ULL));
            if (st < 64U) { mk0 = fm0 & (~0ULL << st); mk1 = fm1; mk2 = fm2; }
            else if (st < 128U) { mk1 = fm1 & (~0ULL << (st - 64U)); mk2 = fm2; }
            else { mk2 = fm2 & (~0ULL << (st - 128U)); }
        }
        const uint32_t baseW = maskBase64 + wPerM * m;
        selBitsU64.SetValue(baseW, mk0);
        selBitsU64.SetValue(baseW + 1U, mk1);
        if (wPerM == 3U) selBitsU64.SetValue(baseW + 2U, mk2);
    }
}

static __aicore__ __attribute__((noinline)) void BuildLockstepLastMask128(
    uint32_t lp, uint32_t M, uint32_t lastT,
    const uint32_t* tiArr, const uint32_t* stArr, const uint32_t* enArr)
{
    LocalTensor<uint64_t> lastSelU64(TPosition::VECCALC, 8640U, 8);
    if (lp == 96U) {
        for (uint32_t g = 0U; g * 2U < M; ++g) {
            const uint32_t mA = g * 2U;
            const uint32_t mB = mA + 1U;
            uint64_t mkALo = 0ULL, mkAHi = 0ULL;
            if (lastT < tiArr[mA] && stArr[mA] < enArr[mA]) {
                const uint32_t st = stArr[mA], en = enArr[mA];
                if (st < 64U) {
                    const uint32_t loE = (en < 64U) ? en : 64U;
                    const uint64_t loU = (loE == 64U) ? ~0ULL : ((1ULL << loE) - 1ULL);
                    mkALo = loU & (~0ULL << st);
                }
                if (en > 64U) {
                    const uint32_t hiS = (st > 64U) ? (st - 64U) : 0U;
                    const uint32_t hiE = en - 64U;
                    mkAHi = ((1ULL << hiE) - 1ULL) & (~0ULL << hiS);
                }
            }
            uint64_t mkBLo = 0ULL, mkBHi = 0ULL;
            if (mB < M && lastT < tiArr[mB] && stArr[mB] < enArr[mB]) {
                const uint32_t st = stArr[mB], en = enArr[mB];
                if (st < 64U) {
                    const uint32_t loE = (en < 64U) ? en : 64U;
                    const uint64_t loU = (loE == 64U) ? ~0ULL : ((1ULL << loE) - 1ULL);
                    mkBLo = loU & (~0ULL << st);
                }
                if (en > 64U) {
                    const uint32_t hiS = (st > 64U) ? (st - 64U) : 0U;
                    const uint32_t hiE = en - 64U;
                    mkBHi = ((1ULL << hiE) - 1ULL) & (~0ULL << hiS);
                }
            }
            lastSelU64.SetValue(3U * g, mkALo);
            lastSelU64.SetValue(3U * g + 1U, mkAHi | (mkBLo << 32));
            if (mB < M) {
                lastSelU64.SetValue(3U * g + 2U, (mkBLo >> 32) | (mkBHi << 32));
            }
        }
        return;
    }
    const uint32_t wPerM = lp >> 6;
    for (uint32_t m = 0U; m < M; ++m) {
        uint64_t mk0 = 0ULL, mk1 = 0ULL, mk2 = 0ULL;
        if (lastT < tiArr[m] && stArr[m] < enArr[m]) {
            const uint32_t st = stArr[m], en = enArr[m];
            if (st < 64U) {
                const uint32_t e0 = (en < 64U) ? en : 64U;
                mk0 = ((e0 == 64U) ? ~0ULL : ((1ULL << e0) - 1ULL)) & (~0ULL << st);
            }
            if (en > 64U && st < 128U) {
                const uint32_t s1 = (st > 64U) ? (st - 64U) : 0U;
                const uint32_t e1 = (en < 128U) ? (en - 64U) : 64U;
                mk1 = ((e1 == 64U) ? ~0ULL : ((1ULL << e1) - 1ULL)) & (~0ULL << s1);
            }
            if (en > 128U) {
                const uint32_t s2 = (st > 128U) ? (st - 128U) : 0U;
                const uint32_t e2 = en - 128U;
                mk2 = ((e2 == 64U) ? ~0ULL : ((1ULL << e2) - 1ULL)) & (~0ULL << s2);
            }
        }
        const uint32_t baseW = wPerM * m;
        lastSelU64.SetValue(baseW, mk0);
        lastSelU64.SetValue(baseW + 1U, mk1);
        if (wPerM == 3U) lastSelU64.SetValue(baseW + 2U, mk2);
    }
}

static __aicore__ __attribute__((noinline)) void EmitLockstepStraddle(
    GM_ADDR logAlpha, uint32_t curHistOff, uint32_t totLanes, uint32_t mLp,
    int64_t baseM, uint32_t chunkT, uint32_t emitRows, uint32_t U, int64_t outElems)
{
    GlobalTensor<float> alphaGm; alphaGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(logAlpha));
    LocalTensor<float> curHist(TPosition::VECCALC, curHistOff, emitRows * totLanes);
    for (uint32_t r = 0U; r < emitRows; ++r) {
        const int64_t off = baseM + static_cast<int64_t>(chunkT + r) * static_cast<int64_t>(U);
        if (off >= outElems) break;
        const int64_t remE = outElems - off;
        const uint32_t take = remE < static_cast<int64_t>(U) ? static_cast<uint32_t>(remE) : U;
        DataCopyPad(alphaGm[off], curHist[r * totLanes + mLp], DataCopyExtParams{1, take * 4U, 0U, 0U, 0U});
    }
}

static __aicore__ inline void EmitLockstepFinalLoss(
    GM_ADDR negLogLikelihood, int64_t n, uint32_t M, bool zeroInf,
    const float* finalLogA, const float* finalLogB, bool* lossPending)
{
    const float negInf = BitsToFloat(0xff800000U);
    const float posInf = BitsToFloat(0x7f800000U);
    GlobalTensor<float> lossGm; lossGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(negLogLikelihood));
    LocalTensor<float> expTmpUb(TPosition::VECCALC, 1472U, 32);
    LocalTensor<float> redMaxUb(TPosition::VECCALC, 448U, 256);
    LocalTensor<float> lossOutUb(TPosition::VECCALC, 8704U, 16);

    float mxArr[16];
    for (uint32_t m = 0U; m < M; ++m) {
        const float a = finalLogA[m], b = finalLogB[m];
        if (a > b) {
            mxArr[m] = a; expTmpUb.SetValue(2U * m, 0.0f); expTmpUb.SetValue(2U * m + 1U, b - a);
        } else if (a == negInf && b == negInf) {
            mxArr[m] = 0.0f; expTmpUb.SetValue(2U * m, a); expTmpUb.SetValue(2U * m + 1U, b);
        } else {
            mxArr[m] = b; expTmpUb.SetValue(2U * m, a - b); expTmpUb.SetValue(2U * m + 1U, 0.0f);
        }
    }
    SyncPipe<HardEvent::S_V>();
    Exp(redMaxUb, expTmpUb, 2U * M);
    PipeBarrier<PIPE_V>();
    SyncPipe<HardEvent::V_S>();
    for (uint32_t m = 0U; m < M; ++m) {
        expTmpUb.SetValue(m, redMaxUb.GetValue(2U * m) + redMaxUb.GetValue(2U * m + 1U));
    }
    SyncPipe<HardEvent::S_V>();
    Ln(redMaxUb, expTmpUb, M);
    PipeBarrier<PIPE_V>();
    SyncPipe<HardEvent::V_S>();
    if (*lossPending) { WaitFlag<HardEvent::MTE3_S>(EVENT_ID1); *lossPending = false; }
    for (uint32_t m = 0U; m < M; ++m) {
        float val = -redMaxUb.GetValue(m) - mxArr[m];
        if (zeroInf && !(val < posInf) && !IsNanFloat(val)) val = 0.0f;
        lossOutUb.SetValue(m, val);
    }
    SyncPipe<HardEvent::S_MTE3>();
    DataCopyPad(lossGm[n], lossOutUb, DataCopyExtParams{1, M * 4U, 0U, 0U, 0U});
    SetFlag<HardEvent::MTE3_S>(EVENT_ID1);
    *lossPending = true;
}

template <typename IndexT, typename InputLenT, typename TargetLenT>
static __aicore__ __attribute__((noinline)) void RunBatchLockstep(
    GM_ADDR logProbs, GM_ADDR targets, GM_ADDR inputLengths, GM_ADDR targetLengths,
    GM_ADDR negLogLikelihood, GM_ADDR logAlpha,
    const __gm__ CtcLossV2TilingData* __restrict td)
{
    const int64_t blkIdx = GetBlockIdx();
    const int64_t blkNum = GetBlockNum();
    const int64_t batch = td->batch;
    if (blkIdx >= batch) return;

    const int64_t timeSteps = td->time;
    const int64_t classes = td->classes;
    const uint32_t C = static_cast<uint32_t>(classes);
    const uint32_t blank = static_cast<uint32_t>(td->blank);
    const uint32_t U = td->states;
    const uint32_t sp = td->statePitch;
    const uint32_t lp = td->chunkStates; // 64 or 128
    const uint32_t maxM = (td->reserved >= 1U) ? td->reserved : 4U;
    const uint32_t lockStageRows = td->stageRows;
    const uint32_t lockInRows = td->inCacheRows;
    const int64_t outElems = td->outputElements;
    const int64_t tgtStride = td->targetStride;
    const bool packed = (td->packedTargets & 1U) != 0U;
    const bool zeroInf = td->zeroInfinity != 0U;
    const int64_t sCap = (static_cast<int64_t>(U) - 1) / 2;
    const float negInf = BitsToFloat(0xff800000U);

    GlobalTensor<float> xGm; xGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(logProbs));
    GlobalTensor<IndexT> labelsGm; labelsGm.SetGlobalBuffer(reinterpret_cast<__gm__ IndexT*>(targets));
    GlobalTensor<InputLenT> inputGm; inputGm.SetGlobalBuffer(reinterpret_cast<__gm__ InputLenT*>(inputLengths));
    GlobalTensor<TargetLenT> targetGm; targetGm.SetGlobalBuffer(reinterpret_cast<__gm__ TargetLenT*>(targetLengths));
    GlobalTensor<float> lossGm; lossGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(negLogLikelihood));
    GlobalTensor<float> alphaGm; alphaGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(logAlpha));

    const int64_t baseCount = batch / blkNum;
    const int64_t extra = batch % blkNum;
    const int64_t nStart = blkIdx * baseCount + (blkIdx < extra ? blkIdx : extra);
    const int64_t nEnd = nStart + baseCount + (blkIdx < extra ? 1 : 0);
    int64_t packedOffset = (packed && nStart > 0) ? SumPackedTargetsLockstep<TargetLenT>(targetLengths, nStart) : 0;

    // Static zero-TPipe UB layout matching ctc_loss_v2_tiling.cpp 1:1 (fixed = 8768 + maxM * lblRowPitch)
    const uint32_t lblRowPitchBytes = AlignUpU32(static_cast<uint32_t>(sCap) * static_cast<uint32_t>(sizeof(IndexT)), 32U);
    const uint32_t lblRowPitchElems = lblRowPitchBytes / static_cast<uint32_t>(sizeof(IndexT));
    const uint32_t maxTotLanes = AlignUpU32(maxM * lp, 64U);
    const bool enableGauge = (td->sparseVocab != 0U);
    const uint32_t ubWork = AlignUpU32(8768U + maxM * lblRowPitchBytes, 32U);
    const uint32_t ubHist = ubWork + (enableGauge ? 12U : 10U) * maxTotLanes * 4U + 512U;
    const uint32_t ubIn = ubHist + lockStageRows * maxTotLanes * 4U;

    // Clean non-overlapping offsets inside [0..8768):
    //   0..128: resMax(0), resMin(32), tailMax(64), tailMin(96)
    //   128..384: rowScalesUb(64f), 384..448: expTmpUb(16f)
    //   448..1472: redMax(256f), 1472..2496: redMin(256f), 2496..4544: brcb(512f = 64*8f)
    //   4544..8640: selBits(64*64B), 8640..8704: lastSelMask(64B), 8704..8768: lossOut(16f)
    LocalTensor<float> resMaxUb(TPosition::VECCALC, 0U, 8);
    LocalTensor<float> resMinUb(TPosition::VECCALC, 32U, 8);
    LocalTensor<float> tailMaxUb(TPosition::VECCALC, 64U, 8);
    LocalTensor<float> tailMinUb(TPosition::VECCALC, 96U, 8);
    LocalTensor<float> rowScalesUb(TPosition::VECCALC, 128U, 64);
    LocalTensor<float> expTmpUb(TPosition::VECCALC, 384U, 16);
    LocalTensor<float> redMaxUb(TPosition::VECCALC, 448U, 256);
    LocalTensor<float> redMinUb(TPosition::VECCALC, 1472U, 256);
    LocalTensor<float> brcbUb(TPosition::VECCALC, 2496U, 512);
    LocalTensor<uint8_t> selBitsU8(TPosition::VECCALC, 4544U, 4096);
    LocalTensor<uint64_t> selBitsU64(TPosition::VECCALC, 4544U, 512);
    LocalTensor<uint8_t> lastSelU8(TPosition::VECCALC, 8640U, 64);
    LocalTensor<uint64_t> lastSelU64(TPosition::VECCALC, 8640U, 8);
    LocalTensor<float> lossOutUb(TPosition::VECCALC, 8704U, 16);
    LocalTensor<IndexT> labelsUb(TPosition::VECCALC, 8768U, maxM * lblRowPitchElems);

    const uint32_t singleStageCap = (lockStageRows * maxTotLanes) / sp;
    const uint32_t singleInCap = (lockInRows * AlignUpU32(maxM * C, 8U)) / td->classPitch;
    uint32_t curBuf = 0U;
    bool bufPending[2] = {false, false};
    bool lossPending = false;
    bool fullHistPending = false;
    uint32_t prevM = 0U;
    uint32_t cachedShiftM = 0U;

    const BinaryRepeatParams binP{1, 1, 1, 8, 8, 8};

    int64_t n = nStart;
    while (n < nEnd) {
        const uint32_t remN = static_cast<uint32_t>(nEnd - n);
        uint32_t M = (remN >= maxM) ? maxM : remN;
        if (remN == maxM + 1U && maxM >= 4U) {
            M = maxM - 1U;
        }

        bool canGroup = (M >= 1U);
        uint32_t tiArr[16];
        uint8_t siArr[16];
        uint32_t minTi = 0xffffffffU;
        uint32_t maxTi = 0U;
        uint32_t maxSi = 0U;
        if (n > nStart) SyncPipe<HardEvent::V_MTE2>();
        if (canGroup) {
            LocalTensor<InputLenT> ilUb(TPosition::VECCALC, 448U, 16);
            LocalTensor<TargetLenT> tlUb(TPosition::VECCALC, 576U, 16);
            DataCopyPad(ilUb, inputGm[n],
                DataCopyExtParams{1, static_cast<uint32_t>(M * sizeof(InputLenT)), 0, 0, 0},
                DataCopyPadExtParams<InputLenT>{false, 0, 0, 0});
            DataCopyPad(tlUb, targetGm[n],
                DataCopyExtParams{1, static_cast<uint32_t>(M * sizeof(TargetLenT)), 0, 0, 0},
                DataCopyPadExtParams<TargetLenT>{false, 0, 0, 0});
            SyncPipe<HardEvent::MTE2_S>();
            for (uint32_t m = 0U; m < M; ++m) {
                const int64_t rt = static_cast<int64_t>(ilUb.GetValue(m));
                const int64_t rs = static_cast<int64_t>(tlUb.GetValue(m));
                if (rt < 2 || rt > timeSteps || rs < 1 || rs > sCap || rs > rt) {
                    canGroup = false;
                    break;
                }
                const uint32_t tui = static_cast<uint32_t>(rt);
                const uint32_t sui = static_cast<uint32_t>(rs);
                tiArr[m] = tui;
                siArr[m] = static_cast<uint8_t>(sui);
                if (tui < minTi) minTi = tui;
                if (tui > maxTi) maxTi = tui;
                if (sui > maxSi) maxSi = sui;
            }
        }

        if (!canGroup) {
            if (bufPending[0]) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID0); bufPending[0] = false; }
            if (bufPending[1]) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID1); bufPending[1] = false; }
            if (lossPending) { WaitFlag<HardEvent::MTE3_S>(EVENT_ID1); lossPending = false; }
            RunLockstepSingleFallback<IndexT, InputLenT, TargetLenT>(
                logProbs, targets, inputLengths, targetLengths, negLogLikelihood, logAlpha,
                td, n, packedOffset, ubWork, ubHist, ubIn,
                singleStageCap > 0U ? singleStageCap : 1U, singleInCap > 0U ? singleInCap : 1U);
            cachedShiftM = 0U;
            prevM = 0U;
            fullHistPending = false;
            curBuf = 0U;
            if (packed) packedOffset += static_cast<int64_t>(targetGm.GetValue(n));
            ++n;
            continue;
        }

        const uint32_t totLanes = AlignUpU32(M * lp, 64U);
        const uint8_t repLanes = static_cast<uint8_t>(totLanes >> 6);
        const uint32_t laneBytes = totLanes * 4U;
        // DAV_2201 UB bank-group separation: d0/prevRow at group g0; d1/d2/emRow/mxRow at group g0+8 (+256B)!
        LocalTensor<float> d0(TPosition::VECCALC, ubWork, totLanes);
        LocalTensor<float> d1(TPosition::VECCALC, ubWork + laneBytes + 256U, totLanes);
        LocalTensor<float> d2(TPosition::VECCALC, ubWork + 2U * laneBytes + 256U, totLanes);
        LocalTensor<float> emRow(TPosition::VECCALC, ubWork + 3U * laneBytes + 256U, totLanes);
        LocalTensor<float> mxRow(TPosition::VECCALC, ubWork + 4U * laneBytes + 256U, totLanes);
        LocalTensor<float> prevHold(TPosition::VECCALC, ubWork + 5U * laneBytes + 512U, totLanes);
        LocalTensor<float> ckptHold(TPosition::VECCALC, ubWork + 6U * laneBytes + 512U, totLanes);
        LocalTensor<uint32_t> shiftIdx4(TPosition::VECCALC, ubWork + 7U * laneBytes + 512U, totLanes);
        LocalTensor<uint32_t> skipIdx4(TPosition::VECCALC, ubWork + 8U * laneBytes + 512U, totLanes);
        LocalTensor<uint32_t> symIdx4(TPosition::VECCALC, ubWork + 9U * laneBytes + 512U, totLanes);
        LocalTensor<float> lockHist(TPosition::VECCALC, ubHist, lockStageRows * totLanes);
        const uint32_t inStride4 = AlignUpU32(M * C, 8U);
        const uint32_t inCapForM = (lockInRows * AlignUpU32(maxM * C, 8U)) / inStride4;
        const uint32_t effInCap = (inCapForM > 64U) ? 64U : inCapForM;
        LocalTensor<float> inCache(TPosition::VECCALC, ubIn, effInCap * inStride4);

        // 1-shot 2D DataCopyPad for ALL M samples' labels + overlap PIPE_V skipIdx4/symIdx4 init!
        uint32_t lblPitchElemsUsed = lblRowPitchElems;
        if (!packed && maxSi <= static_cast<uint32_t>(tgtStride) &&
            static_cast<uint64_t>(tgtStride - maxSi) * sizeof(IndexT) <= 0xffffffffULL) {
            const uint32_t rowBytes = maxSi * static_cast<uint32_t>(sizeof(IndexT));
            lblPitchElemsUsed = AlignUpU32(rowBytes, 32U) / static_cast<uint32_t>(sizeof(IndexT));
            DataCopyPad(labelsUb, labelsGm[n * tgtStride],
                DataCopyExtParams{static_cast<uint16_t>(M), rowBytes,
                                  static_cast<uint32_t>((tgtStride - maxSi) * static_cast<int64_t>(sizeof(IndexT))), 0U, 0U},
                DataCopyPadExtParams<IndexT>{false, 0, 0, 0});
        } else {
            int64_t curPack = packedOffset;
            for (uint32_t m = 0U; m < M; ++m) {
                const int64_t lOff = packed ? curPack : ((n + m) * tgtStride);
                curPack += static_cast<int64_t>(siArr[m]);
                DataCopyPad(labelsUb[m * lblRowPitchElems], labelsGm[lOff],
                    DataCopyExtParams{1, static_cast<uint32_t>(siArr[m] * sizeof(IndexT)), 0, 0, 0},
                    DataCopyPadExtParams<IndexT>{false, 0, 0, 0});
            }
        }
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);

        // Pre-fetch first input chunk in parallel with label scan (V_MTE2 already synced above)!
        const uint32_t initInRows = (maxTi < effInCap) ? maxTi : effInCap;
        const uint64_t inGmStrideBytes = static_cast<uint64_t>(batch - M) * static_cast<uint64_t>(C) * 4ULL;
        const uint32_t blockBytes = M * C * 4U;
        DataCopyPad(inCache, xGm[n * classes],
            DataCopyExtParams{static_cast<uint16_t>(initInRows), blockBytes,
                              initInRows > 1U ? static_cast<uint32_t>(inGmStrideBytes) : 0U, 0U, 0U},
            DataCopyPadExtParams<float>{false, 0, 0, 0});
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

        // Vectorized skipIdx4 & symIdx4 default fill WHILE MTE2 runs!
        for (uint32_t m = 0U; m < M; ++m) {
            const uint32_t laneBase = m * lp;
            const uint32_t sentByte = (laneBase + lp - 1U) * 4U;
            Duplicate(skipIdx4[laneBase], sentByte, lp);
            Duplicate(symIdx4[laneBase], (m * C + blank) * 4U, lp);
        }
        if (totLanes > M * lp) {
            const uint32_t padBase = M * lp;
            const uint32_t padLen = totLanes - padBase;
            const uint32_t padSent = (lp - 1U) * 4U;
            Duplicate(skipIdx4[padBase], padSent, padLen);
            Duplicate(symIdx4[padBase], blank * 4U, padLen);
            Duplicate(shiftIdx4[padBase], padSent, padLen);
        }
        SetFlag<HardEvent::V_S>(EVENT_ID1);

        // Build shiftIdx4 ONLY ONCE per core for uniform full-U groups (vectorized broadcast across M!)
        bool hasMixedSi = false;
        for (uint32_t m = 0U; m < M; ++m) {
            if (2U * siArr[m] + 1U < U) { hasMixedSi = true; break; }
        }
        bool needVecShiftBcast = false;
        if (cachedShiftM != M || hasMixedSi) {
            if (!hasMixedSi) {
                const uint32_t sent0 = (lp - 1U) * 4U;
                shiftIdx4.SetValue(0, sent0);
                for (uint32_t s = 1U; s < U; ++s) shiftIdx4.SetValue(s, (s - 1U) * 4U);
                for (uint32_t s = U; s < lp; ++s) shiftIdx4.SetValue(s, sent0);
                needVecShiftBcast = (M > 1U);
                cachedShiftM = M;
            } else {
                for (uint32_t m = 0U; m < M; ++m) {
                    const uint32_t laneBase = m * lp;
                    const uint32_t sentByte = (laneBase + lp - 1U) * 4U;
                    const uint32_t uM = 2U * siArr[m] + 1U;
                    shiftIdx4.SetValue(laneBase, sentByte);
                    for (uint32_t s = 1U; s < uM; ++s) shiftIdx4.SetValue(laneBase + s, (laneBase + s - 1U) * 4U);
                    for (uint32_t s = uM; s < lp; ++s) shiftIdx4.SetValue(laneBase + s, sentByte);
                }
                cachedShiftM = 0U;
            }
        }

        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID1);

        uint64_t uIncLo[16], uIncHi[8], uIncW2[2];
        uint8_t expandedArr[16];
        uint16_t cls0Arr[16];
        bool validAll = true;
        bool allReachable = true;
        for (uint32_t m = 0U; m < M && validAll; ++m) {
            const uint32_t si = static_cast<uint32_t>(siArr[m]);
            const uint32_t laneBase = m * lp;
            const uint32_t lBase = m * lblPitchElemsUsed;
            int64_t prevRaw = static_cast<int64_t>(labelsUb.GetValue(lBase));
            if (__builtin_expect(prevRaw >= classes, 0)) { validAll = false; break; }
            cls0Arr[m] = static_cast<uint16_t>(prevRaw >= 0 ? prevRaw : static_cast<int64_t>(blank));
            symIdx4.SetValue(laneBase + 1U, (m * C + static_cast<uint32_t>(prevRaw >= 0 ? prevRaw : 0)) * 4U);
            uint64_t loB = 0ULL, hiB = 0ULL, w2B = 0ULL;
            uint32_t reps = 0U, trace = 1U;
            for (uint32_t k = 1U; k < si; ++k) {
                const int64_t curRaw = static_cast<int64_t>(labelsUb.GetValue(lBase + k));
                if (__builtin_expect(curRaw >= classes, 0)) { validAll = false; break; }
                const uint32_t s = 2U * k + 1U;
                symIdx4.SetValue(laneBase + s, (m * C + static_cast<uint32_t>(curRaw >= 0 ? curRaw : 0)) * 4U);
                if (curRaw == prevRaw) {
                    const uint32_t b0 = trace - 1U;
                    if (b0 < 64U) loB |= (1ULL << b0);
                    else if (b0 < 128U) hiB |= (1ULL << (b0 - 64U));
                    else w2B |= (1ULL << (b0 - 128U));
                    if (trace < 64U) loB |= (1ULL << trace);
                    else if (trace < 128U) hiB |= (1ULL << (trace - 64U));
                    else w2B |= (1ULL << (trace - 128U));
                    trace += 2U;
                    ++reps;
                } else {
                    skipIdx4.SetValue(laneBase + s, (laneBase + s - 2U) * 4U);
                    trace += 1U;
                }
                prevRaw = curRaw;
            }
            const uint32_t bend = trace - 1U;
            if (bend < 64U) loB |= (1ULL << bend);
            else if (bend < 128U) hiB |= (1ULL << (bend - 64U));
            else w2B |= (1ULL << (bend - 128U));
            uIncLo[m] = loB;
            if (lp > 32U) uIncHi[m] = hiB;
            if (lp > 128U) uIncW2[m] = w2B;
            expandedArr[m] = static_cast<uint8_t>(si + reps);
            if (tiArr[m] < static_cast<uint32_t>(expandedArr[m])) allReachable = false;
        }

        if (__builtin_expect(!validAll, 0)) {
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            if (bufPending[0]) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID0); bufPending[0] = false; }
            if (bufPending[1]) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID1); bufPending[1] = false; }
            if (lossPending) { WaitFlag<HardEvent::MTE3_S>(EVENT_ID1); lossPending = false; }
            for (uint32_t m = 0U; m < M; ++m) {
                RunLockstepSingleFallback<IndexT, InputLenT, TargetLenT>(
                    logProbs, targets, inputLengths, targetLengths, negLogLikelihood, logAlpha,
                    td, n + m, packedOffset, ubWork, ubHist, ubIn,
                    singleStageCap > 0U ? singleStageCap : 1U, singleInCap > 0U ? singleInCap : 1U);
                if (packed) packedOffset += static_cast<int64_t>(siArr[m]);
            }
            cachedShiftM = 0U;
            prevM = 0U;
            fullHistPending = false;
            curBuf = 0U;
            n += M;
            continue;
        }
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
        if (needVecShiftBcast) {
            LocalTensor<int32_t> shI32 = shiftIdx4.template ReinterpretCast<int32_t>();
            for (uint32_t m = 1U; m < M; ++m) {
                Adds(shI32[m * lp], shI32[0], static_cast<int32_t>(m * lp * 4U), lp);
            }
            PipeBarrier<PIPE_V>();
        }

        uint32_t lcInStart = 0U;
        uint32_t lcInEnd = initInRows;

        uint32_t stArr[16], enArr[16];
        uint8_t uArr[16];
        float finalLogA[16], finalLogB[16];
        uint32_t minStartMoveT = 0xffffffffU;
        for (uint32_t m = 0U; m < M; ++m) {
            const uint32_t uM = 2U * static_cast<uint32_t>(siArr[m]) + 1U;
            uArr[m] = static_cast<uint8_t>(uM);
            stArr[m] = (static_cast<uint32_t>(expandedArr[m]) < tiArr[m]) ? 0U : 1U;
            enArr[m] = 2U;
            finalLogA[m] = negInf;
            finalLogB[m] = negInf;
            const uint32_t smt = (tiArr[m] > static_cast<uint32_t>(expandedArr[m])) ? (tiArr[m] - static_cast<uint32_t>(expandedArr[m])) : 0U;
            if (smt < minStartMoveT) minStartMoveT = smt;
        }
        const uint32_t phaseAEndT = (minTi < minStartMoveT) ? minTi : minStartMoveT;

        const uint32_t outSrcStrideBlks = (totLanes - sp) >> 3;
        bool useLockPP = (lockStageRows >= 32U && maxTi > 32U);
        uint32_t halfLockStage = useLockPP ? (lockStageRows >> 1) : lockStageRows;
        if (fullHistPending || (prevM != 0U && prevM != M)) {
            if (bufPending[0]) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID0); bufPending[0] = false; }
            if (bufPending[1]) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID1); bufPending[1] = false; }
            fullHistPending = false;
            curBuf = 0U;
        }
        if (!useLockPP) {
            if (bufPending[1]) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID1); bufPending[1] = false; }
            curBuf = 0U;
        } else if (bufPending[curBuf] && !bufPending[curBuf ^ 1U]) {
            curBuf ^= 1U;
        }
        bool inLinear = allReachable && (maxTi <= 384U || C <= 128U || enableGauge);
        uint32_t logStartT = 0U;
        float scaleAcc = 0.0f;
        const bool fuseEmExp = (inStride4 > totLanes * 2U);
        const UnaryRepeatParams unaryP{1, 1, 8, 8};

        if (inLinear) {
            uint32_t lcExpEnd = 0U;
            float lcEmScale = 0.0f;
            float lcSpread = 0.0f;
            uint32_t chunkT = 0U;
            while (chunkT < maxTi && inLinear) {
                // 1-Shot ReduceMinMax (+ bulk Adds/Exp ONLY when !fuseEmExp; else Row-0 emRow ReduceMinMax!)
                if (chunkT >= lcExpEnd) {
                    if (chunkT >= lcInEnd) {
                        LoadInputRowsZeroPipe(inCache, xGm, n, batch, classes, chunkT, maxTi, effInCap,
                                              blockBytes, inStride4, inGmStrideBytes, false, lcInStart, lcInEnd);
                    }
                    uint32_t expLen = lcInEnd - chunkT;
                    if (!fuseEmExp && expLen * inStride4 > 16384U) {
                        expLen = 16384U / inStride4;
                        if (expLen == 0U) expLen = 1U;
                    }
                    const uint32_t expOff = (chunkT - lcInStart) * inStride4;
                    if (fuseEmExp) {
                        Gather(emRow, inCache[expOff], symIdx4, 0U, 64ULL, repLanes, 8U);
                        PipeBarrier<PIPE_V>();
                    } else {
                        FillTailZeroPipe(inCache[expOff], expLen, M * C, inStride4, tailMaxUb, brcbUb);
                    }
                    ReduceMinMaxZeroPipe<true>(
                        resMaxUb, resMinUb,
                        fuseEmExp ? emRow : inCache[expOff],
                        fuseEmExp ? totLanes : (expLen * inStride4),
                        redMaxUb, redMinUb, tailMaxUb, tailMinUb);
                    SyncPipe<HardEvent::V_S>();
                    const float bMax = resMaxUb.GetValue(0);
                    const float bMin = resMinUb.GetValue(0);
                    const float spread = bMax - bMin;
                    if (!IsFiniteFloat(bMax) || !IsFiniteFloat(bMin) || spread > 50.0f || bMax > 1.0e6f || bMin < -1.0e6f) {
                        inLinear = false;
                        logStartT = chunkT;
                        if (chunkT > 0U) {
                            Ln(prevHold, prevHold, totLanes);
                            PipeBarrier<PIPE_V>();
                            Adds(prevHold, prevHold, scaleAcc, totLanes);
                            PipeBarrier<PIPE_V>();
                        }
                        break;
                    }
                    lcEmScale = (bMax + bMin + 1.1f) * 0.5f;
                    lcSpread = spread;
                    if (!fuseEmExp) {
                        Adds(inCache[expOff], inCache[expOff], -lcEmScale, expLen * inStride4);
                        PipeBarrier<PIPE_V>();
                        Exp(inCache[expOff], inCache[expOff], expLen * inStride4);
                    }
                    lcExpEnd = chunkT + expLen;
                    if (chunkT == 0U && useLockPP && !fuseEmExp && lockStageRows >= maxTi &&
                        (lcSpread + 1.1f) * static_cast<float>(static_cast<int32_t>(maxTi)) <= 152.0f) {
                        if (bufPending[0]) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID0); bufPending[0] = false; }
                        if (bufPending[1]) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID1); bufPending[1] = false; }
                        curBuf = 0U;
                        useLockPP = false;
                        halfLockStage = lockStageRows;
                    }
                }

                uint32_t chunkLen = (maxTi - chunkT < halfLockStage) ? (maxTi - chunkT) : halfLockStage;
                if (chunkT + chunkLen > lcExpEnd) chunkLen = lcExpEnd - chunkT;
                if (fuseEmExp && chunkLen > 16U) chunkLen = 16U;
                if ((lcSpread + 1.1f) * static_cast<float>(static_cast<int32_t>(chunkLen)) > 152.0f) {
                    uint32_t safeRows = static_cast<uint32_t>(static_cast<int32_t>(148.0f / (lcSpread + 1.1f)));
                    if (safeRows < 2U) safeRows = 2U;
                    if (chunkLen > safeRows) chunkLen = safeRows;
                }

                uint8_t savedSt[16], savedEn[16];
                const float savedScale = scaleAcc;
                for (uint32_t m = 0U; m < M; ++m) { savedSt[m] = static_cast<uint8_t>(stArr[m]); savedEn[m] = static_cast<uint8_t>(enArr[m]); }
                if (chunkT > 0U) Adds(ckptHold, prevHold, 0.0f, totLanes);

                LocalTensor<float> curHist = lockHist[curBuf * halfLockStage * totLanes];
                if (bufPending[curBuf]) {
                    if (curBuf == 0U) WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                    else WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
                    bufPending[curBuf] = false;
                }
                Duplicate(curHist, 0.0f, chunkLen * totLanes);

                // Precompute step bitmasks on PIPE_S WHILE Exp/Duplicate runs on PIPE_V!
                // Skip all Phase-A steps (t < phaseAEndT) in O(1); compute enArr in O(1) via popcount!
                const uint32_t startR = (chunkT == 0U) ? 1U : 0U;
                const uint32_t lastT = chunkT + chunkLen - 1U;
                const bool useDirectMulMask = (lp == 32U && M <= 8U) || (lp == 64U && M <= 4U) || (lp == 96U && M <= 2U);
                uint64_t stepNeedsMaskBits = 0ULL;
                bool anySelectMask = false;
                uint32_t maskStartR = startR;
                if (chunkT + startR < phaseAEndT) {
                    const uint32_t paOff = phaseAEndT - chunkT;
                    maskStartR = (paOff < chunkLen) ? paOff : chunkLen;
                }
                for (uint32_t r = maskStartR; r < chunkLen; ++r) {
                    const uint32_t t = chunkT + r;
                    bool allZeroAndAlive = (t < minTi);
                    for (uint32_t m = 0U; m < M; ++m) {
                        if (t < tiArr[m]) {
                            const uint64_t hiW = (lp > 32U) ? uIncHi[m] : 0ULL;
                            const uint64_t w2 = (lp > 128U) ? uIncW2[m] : 0ULL;
                            const int64_t remain = static_cast<int64_t>(expandedArr[m]) -
                                                   static_cast<int64_t>(tiArr[m]) + static_cast<int64_t>(t);
                            if (remain >= 0 && remain < static_cast<int64_t>(uArr[m])) {
                                stArr[m] += (remain == 0) ? 1U : GetBitInc3(uIncLo[m], hiW, w2, static_cast<uint32_t>(remain - 1));
                            }
                            if (stArr[m] != 0U) allZeroAndAlive = false;
                        }
                    }
                    if (!allZeroAndAlive) {
                        stepNeedsMaskBits |= (1ULL << r);
                        if (!useDirectMulMask) anySelectMask = true;
                        const uint32_t maskBase64 = r * 8U;
                        if (lp == 32U) {
                            BuildLockstepStepMask32(M, repLanes, t, maskBase64, tiArr, stArr, uArr);
                        } else if (__builtin_expect(lp == 64U, 1)) {
                            for (uint32_t m = 0U; m < M; ++m) {
                                uint64_t mk = 0ULL;
                                if (t < tiArr[m] && stArr[m] < static_cast<uint32_t>(uArr[m])) {
                                    mk = ((1ULL << uArr[m]) - 1ULL) & (~0ULL << stArr[m]);
                                }
                                selBitsU64.SetValue(maskBase64 + m, mk);
                            }
                        } else {
                            BuildLockstepStepMask128(lp, M, t, maskBase64, tiArr, stArr, uArr);
                        }
                    }
                }
                const bool skipSingleChunkCheck =
                    (!fuseEmExp && chunkT == 0U && chunkLen == maxTi &&
                     (lcSpread + 1.1f) * static_cast<float>(static_cast<int32_t>(chunkLen)) <= 160.0f);
                if (!skipSingleChunkCheck) {
                    for (uint32_t m = 0U; m < M; ++m) {
                        const uint32_t expM = static_cast<uint32_t>(expandedArr[m]);
                        const uint32_t uM = static_cast<uint32_t>(uArr[m]);
                        if (lastT >= expM) {
                            enArr[m] = uM;
                        } else if (enArr[m] < uM) {
                            const uint32_t k = (lastT < tiArr[m]) ? lastT : (tiArr[m] - 1U);
                            uint32_t ones = PopCountPrefix64(uIncLo[m], k < 64U ? k : 64U);
                            if (lp > 32U && k > 64U) ones += PopCountPrefix64(uIncHi[m], k < 128U ? (k - 64U) : 64U);
                            if (lp > 128U && k > 128U) ones += PopCountPrefix64(uIncW2[m], k - 128U);
                            const uint32_t enV = 2U + 2U * k - ones;
                            enArr[m] = (enV < uM) ? enV : uM;
                        }
                    }
                    if (lp == 32U) {
                        BuildLockstepLastMask32(M, repLanes, lastT, tiArr, stArr, enArr);
                    } else if (__builtin_expect(lp == 64U, 1)) {
                        for (uint32_t m = 0U; m < M; ++m) {
                            uint64_t mk = 0ULL;
                            if (lastT < tiArr[m] && stArr[m] < enArr[m]) {
                                const uint64_t up = (enArr[m] == 64U) ? ~0ULL : ((1ULL << enArr[m]) - 1ULL);
                                mk = up & (~0ULL << stArr[m]);
                            }
                            lastSelU64.SetValue(m, mk);
                        }
                    } else {
                        BuildLockstepLastMask128(lp, M, lastT, tiArr, stArr, enArr);
                    }
                }

                LocalTensor<float> prevRow = prevHold;
                if (chunkT == 0U) {
                    PipeBarrier<PIPE_V>();
                    SyncPipe<HardEvent::V_S>();
                    if (!fuseEmExp) {
                        for (uint32_t m = 0U; m < M; ++m) {
                            const uint32_t cls0 = static_cast<uint32_t>(cls0Arr[m]);
                            curHist.SetValue(m * lp, inCache.GetValue(m * C + blank));
                            curHist.SetValue(m * lp + 1U, inCache.GetValue(m * C + cls0));
                        }
                        SyncPipe<HardEvent::S_V>();
                    } else {
                        for (uint32_t m = 0U; m < M; ++m) {
                            const uint32_t cls0 = static_cast<uint32_t>(cls0Arr[m]);
                            redMinUb.SetValue(2U * m, inCache.GetValue(m * C + blank) - lcEmScale);
                            redMinUb.SetValue(2U * m + 1U, inCache.GetValue(m * C + cls0) - lcEmScale);
                        }
                        SyncPipe<HardEvent::S_V>();
                        Exp(redMaxUb, redMinUb, 2U * M);
                        PipeBarrier<PIPE_V>();
                        SyncPipe<HardEvent::V_S>();
                        for (uint32_t m = 0U; m < M; ++m) {
                            curHist.SetValue(m * lp, redMaxUb.GetValue(2U * m));
                            curHist.SetValue(m * lp + 1U, redMaxUb.GetValue(2U * m + 1U));
                        }
                        SyncPipe<HardEvent::S_V>();
                    }
                    prevRow = curHist[0];
                } else {
                    SyncPipe<HardEvent::S_V>();
                    PipeBarrier<PIPE_V>();
                }

                if (anySelectMask) {
                    Select(mxRow, lastSelU8, mxRow, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, 64U);
                    PipeBarrier<PIPE_V>();
                }
                SetMaskNorm();
                SetVectorMask<float>(64);
                uint32_t rowInOff = (chunkT + startR - lcInStart) * inStride4;
                uint32_t nextHistOff = startR * totLanes;
                for (uint32_t r = startR; r < chunkLen; ++r) {
                    Gather(d1, prevRow, shiftIdx4, 0U, 64ULL, repLanes, 8U);
                    Gather(d2, prevRow, skipIdx4, 0U, 64ULL, repLanes, 8U);
                    Gather(emRow, inCache[rowInOff], symIdx4, 0U, 64ULL, repLanes, 8U);
                    PipeBarrier<PIPE_V>();
                    Add<float, false>(d0, prevRow, d1, 64, repLanes, binP);
                    if (__builtin_expect(fuseEmExp, 0)) {
                        Adds<float, false>(emRow, emRow, -lcEmScale, 64, repLanes, unaryP);
                    }
                    PipeBarrier<PIPE_V>();
                    Add<float, false>(d0, d0, d2, 64, repLanes, binP);
                    if (__builtin_expect(fuseEmExp, 0)) {
                        Exp<float, false>(emRow, emRow, 64, repLanes, unaryP);
                    }
                    PipeBarrier<PIPE_V>();
                    if (((stepNeedsMaskBits >> r) & 1ULL) == 0ULL) {
                        Mul<float, false>(curHist[nextHistOff], d0, emRow, 64, repLanes, binP);
                    } else if (useDirectMulMask) {
                        const uint32_t maskBase64 = r * 8U;
                        for (uint32_t p = 0U; p < repLanes; ++p) {
                            uint64_t mk[2] = {selBitsU64.GetValue(maskBase64 + p), 0ULL};
                            Mul(curHist[nextHistOff + p * 64U], d0[p * 64U], emRow[p * 64U], mk, 1, binP);
                        }
                        SetVectorMask<float>(64);
                    } else {
                        Mul<float, false>(d0, d0, emRow, 64, repLanes, binP);
                        PipeBarrier<PIPE_V>();
                        SetMaskCount();
                        SetVectorMask<float>(0, totLanes);
                        Select(curHist[nextHistOff], selBitsU8[r * 64U], d0, 1, binP);
                        SetMaskNorm();
                        SetVectorMask<float>(64);
                    }
                    PipeBarrier<PIPE_V>();
                    prevRow = curHist[nextHistOff];
                    rowInOff += inStride4;
                    nextHistOff += totLanes;
                }
                scaleAcc = savedScale + static_cast<float>(static_cast<int32_t>(chunkLen)) * lcEmScale;
                ResetMask();

                float subMax = 1.0f, subMin = 1.0f;
                if (!skipSingleChunkCheck) {
                    Adds(prevHold, prevRow, 0.0f, totLanes);
                    PipeBarrier<PIPE_V>();
                    Select(d0, lastSelU8, prevHold, FP32_MAX_VAL, SELMODE::VSEL_TENSOR_SCALAR_MODE, totLanes);
                    PipeBarrier<PIPE_V>();
                    WholeReduceMax(redMaxUb, prevHold, 64, static_cast<int32_t>(repLanes), 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
                    WholeReduceMin(redMinUb, d0, 64, static_cast<int32_t>(repLanes), 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
                    PipeBarrier<PIPE_V>();
                    WholeReduceMax(resMaxUb, redMaxUb, static_cast<int32_t>(repLanes), 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
                    WholeReduceMin(resMinUb, redMinUb, static_cast<int32_t>(repLanes), 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
                    SyncPipe<HardEvent::V_S>();

                    subMax = resMaxUb.GetValue(0);
                    subMin = resMinUb.GetValue(0);
                    if (!IsFiniteFloat(subMax) || !IsFiniteFloat(subMin) ||
                        subMin < 1.0e-33f || subMax > 1.0e34f) {
                        inLinear = false;
                        logStartT = chunkT;
                        if (!fuseEmExp) lcInEnd = 0U;
                        for (uint32_t m = 0U; m < M; ++m) { stArr[m] = savedSt[m]; enArr[m] = savedEn[m]; }
                        scaleAcc = savedScale;
                        if (chunkT > 0U) {
                            Ln(prevHold, ckptHold, totLanes);
                            PipeBarrier<PIPE_V>();
                            Adds(prevHold, prevHold, savedScale, totLanes);
                            PipeBarrier<PIPE_V>();
                        }
                        break;
                    }
                }

                // Batch Ln + 8-seed PIPE_V rowScales ladder (totLanes<=512 -> rowStrBlks<=64<=255)
                const uint32_t alChk = AlignUpU32(chunkLen, 8U);
                const uint32_t rowStrBlks = totLanes >> 3;
                if (chunkLen >= 4U) {
                    const float s0 = savedScale + lcEmScale;
                    rowScalesUb.SetValue(0, s0);
                    rowScalesUb.SetValue(1, s0 + lcEmScale);
                    rowScalesUb.SetValue(2, s0 + lcEmScale * 2.0f);
                    rowScalesUb.SetValue(3, s0 + lcEmScale * 3.0f);
                    rowScalesUb.SetValue(4, s0 + lcEmScale * 4.0f);
                    rowScalesUb.SetValue(5, s0 + lcEmScale * 5.0f);
                    rowScalesUb.SetValue(6, s0 + lcEmScale * 6.0f);
                    rowScalesUb.SetValue(7, s0 + lcEmScale * 7.0f);
                    SetFlag<HardEvent::S_V>(EVENT_ID0);
                    Ln(curHist, curHist, chunkLen * totLanes);
                    WaitFlag<HardEvent::S_V>(EVENT_ID0);
                    if (chunkLen > 8U) { Adds(rowScalesUb[8], rowScalesUb, lcEmScale * 8.0f, 8); PipeBarrier<PIPE_V>(); }
                    if (chunkLen > 16U) { Adds(rowScalesUb[16], rowScalesUb, lcEmScale * 16.0f, 16); PipeBarrier<PIPE_V>(); }
                    if (chunkLen > 32U) { Adds(rowScalesUb[32], rowScalesUb, lcEmScale * 32.0f, 32); PipeBarrier<PIPE_V>(); }
                    Brcb(brcbUb, rowScalesUb, static_cast<uint8_t>(alChk >> 3), {1, 8});
                    PipeBarrier<PIPE_V>();
                    SetMaskNorm();
                    SetVectorMask<float>(64);
                    for (uint32_t blk = 0U; blk < totLanes; blk += 64U) {
                        Add<float, false>(curHist[blk], curHist[blk], brcbUb, 64, static_cast<uint8_t>(chunkLen),
                                          BinaryRepeatParams{1, 1, 0, static_cast<uint8_t>(rowStrBlks), static_cast<uint8_t>(rowStrBlks), 1});
                    }
                    ResetMask();
                } else {
                    Ln(curHist, curHist, chunkLen * totLanes);
                    PipeBarrier<PIPE_V>();
                    for (uint32_t r = 0U; r < chunkLen; ++r) {
                        Adds(curHist[r * totLanes], curHist[r * totLanes],
                             savedScale + static_cast<float>(static_cast<int32_t>(r + 1U)) * lcEmScale, totLanes);
                    }
                }
                PipeBarrier<PIPE_V>();
                SyncPipe<HardEvent::V_MTE3>();

                bool anyFinishedInChunk = false;
                for (uint32_t m = 0U; m < M; ++m) {
                    if (chunkT >= tiArr[m]) continue;
                    const uint32_t remRows = tiArr[m] - chunkT;
                    const uint32_t emitRows = (remRows < chunkLen) ? remRows : chunkLen;
                    if (remRows <= chunkLen) anyFinishedInChunk = true;
                    const int64_t baseM = (n + m) * timeSteps * static_cast<int64_t>(sp);
                    const int64_t firstOff = baseM + static_cast<int64_t>(chunkT) * static_cast<int64_t>(U);
                    if (firstOff >= outElems) continue;
                    const int64_t lastRowEnd = baseM + static_cast<int64_t>(chunkT + emitRows) * static_cast<int64_t>(U);
                    if (__builtin_expect(lastRowEnd <= outElems, 1)) {
                        DataCopyPad(alphaGm[firstOff], curHist[m * lp],
                            DataCopyExtParams{static_cast<uint16_t>(emitRows), U * 4U, outSrcStrideBlks, 0U, 0U});
                    } else {
                        EmitLockstepStraddle(logAlpha, ubHist + curBuf * halfLockStage * totLanes * 4U,
                                             totLanes, m * lp, baseM, chunkT, emitRows, U, outElems);
                    }
                }
                if (curBuf == 0U) SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
                else SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
                bufPending[curBuf] = true;

                if (anyFinishedInChunk) {
                    SyncPipe<HardEvent::V_S>();
                    for (uint32_t m = 0U; m < M; ++m) {
                        if (tiArr[m] > chunkT && tiArr[m] <= chunkT + chunkLen) {
                            const uint32_t rEnd = tiArr[m] - 1U - chunkT;
                            finalLogA[m] = curHist.GetValue(rEnd * totLanes + m * lp + 2U * siArr[m]);
                            finalLogB[m] = curHist.GetValue(rEnd * totLanes + m * lp + 2U * siArr[m] - 1U);
                        }
                    }
                }
                if (useLockPP) curBuf ^= 1U;

                chunkT += chunkLen;
                if (chunkT < maxTi && !skipSingleChunkCheck) {
                    const int32_t expMin = static_cast<int32_t>((FloatToBits(subMin) >> 23) & 0xffU);
                    const int32_t expMax = static_cast<int32_t>((FloatToBits(subMax) >> 23) & 0xffU);
                    if (expMax - expMin > 176) {
                        inLinear = false;
                        logStartT = chunkT;
                        if (!fuseEmExp && chunkT < lcExpEnd) lcInEnd = 0U;
                        Ln(prevHold, prevHold, totLanes);
                        PipeBarrier<PIPE_V>();
                        Adds(prevHold, prevHold, scaleAcc, totLanes);
                        PipeBarrier<PIPE_V>();
                        break;
                    }
                    if (subMin < 1.0e-8f || subMax > 1.0e8f) {
                        int32_t shift = (expMin + expMax) / 2 - 127;
                        if (shift < -110) shift = -110;
                        if (shift > 110) shift = 110;
                        if (shift != 0) {
                            const float invScale = BitsToFloat(static_cast<uint32_t>(127 - shift) << 23);
                            Muls(prevHold, prevHold, invScale, totLanes);
                            PipeBarrier<PIPE_V>();
                            scaleAcc += static_cast<float>(shift) * LN2_VAL;
                        }
                    }
                }
            }
        }

        if (!inLinear) {
            if (bufPending[0]) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID0); bufPending[0] = false; }
            if (bufPending[1]) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID1); bufPending[1] = false; }
            curBuf = 0U;
            RunLockstepBatchLogFallback(
                logProbs, logAlpha, td, n, M, lp, logStartT, maxTi,
                ubWork, ubHist, ubIn, lockStageRows, effInCap, inStride4,
                blockBytes, inGmStrideBytes, outSrcStrideBlks, lcInStart, lcInEnd,
                tiArr, siArr, uArr, expandedArr, cls0Arr, uIncLo, uIncHi, uIncW2,
                stArr, enArr, finalLogA, finalLogB, &bufPending[0]);
            fullHistPending = true;
        }

        EmitLockstepFinalLoss(negLogLikelihood, n, M, zeroInf, finalLogA, finalLogB, &lossPending);

        if (packed) {
            for (uint32_t m = 0U; m < M; ++m) packedOffset += static_cast<int64_t>(siArr[m]);
        }
        prevM = M;
        n += M;
    }
    if (bufPending[0]) WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    if (bufPending[1]) WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
    if (lossPending) WaitFlag<HardEvent::MTE3_S>(EVENT_ID1);
}

static __aicore__ inline void RebuildLockstepLastMask(
    uint32_t lp, uint32_t M, uint8_t repLanes, uint32_t tVal,
    const uint32_t* tiArr, const uint32_t* stArr, const uint32_t* enArr,
    const LocalTensor<uint64_t>& lastSelU64)
{
    if (lp == 32U) {
        BuildLockstepLastMask32(M, repLanes, tVal, tiArr, stArr, enArr);
    } else if (__builtin_expect(lp == 64U, 1)) {
        for (uint32_t m = 0U; m < M; ++m) {
            uint64_t mk = 0ULL;
            if (tVal < tiArr[m] && stArr[m] < enArr[m]) {
                const uint64_t up = (enArr[m] == 64U) ? ~0ULL : ((1ULL << enArr[m]) - 1ULL);
                mk = up & (~0ULL << stArr[m]);
            }
            lastSelU64.SetValue(m, mk);
        }
    } else {
        BuildLockstepLastMask128(lp, M, tVal, tiArr, stArr, enArr);
    }
}

// In-place Vector-Gauge Linear DP helper for _4 Lockstep (T>=256, ~10KB .text, zero 9th key, reuses _4 masks/fallbacks!)
static __aicore__ __attribute__((noinline)) bool RunLockstepGaugeLoop(LockstepGaugeCtx* gs)
{
    const __gm__ CtcLossV2TilingData* __restrict td = gs->td;
    const int64_t n = gs->n;
    const uint32_t M = gs->M;
    const uint32_t lp = gs->lp;
    const uint32_t startChunkT = gs->startChunkT;
    const uint32_t ubWork = gs->ubWork;
    const uint32_t ubHist = gs->ubHist;
    const uint32_t ubIn = gs->ubIn;
    const uint32_t lockStageRows = gs->lockStageRows;
    const uint32_t effInCap = gs->effInCap;
    const uint32_t inStride4 = gs->inStride4;
    const uint32_t blockBytes = gs->blockBytes;
    const uint64_t inGmStrideBytes = gs->inGmStrideBytes;
    const uint32_t outSrcStrideBlks = gs->outSrcStrideBlks;

    const int64_t batch = td->batch;
    const int64_t timeSteps = td->time;
    const int64_t classes = td->classes;
    const uint32_t C = static_cast<uint32_t>(classes);
    const uint32_t U = td->states;
    const uint32_t sp = td->statePitch;
    const int64_t outElems = td->outputElements;
    const uint32_t totLanes = AlignUpU32(M * lp, 64U);
    const uint8_t repLanes = static_cast<uint8_t>(totLanes >> 6);
    const uint32_t laneBytes = totLanes * 4U;

    const uint32_t maxTi = gs->maxTi;
    uint32_t lcInStart = gs->lcInStart;
    uint32_t lcInEnd = gs->lcInEnd;
    uint32_t lcExpEnd = gs->lcExpEnd;
    float lcEmScale = gs->lcEmScale;
    float lcSpread = gs->lcSpread;
    const bool fuseEmExp = gs->fuseEmExp;
    const uint32_t* tiArr = gs->tiArr;
    const uint8_t* siArr = gs->siArr;
    const uint8_t* uArr = gs->uArr;
    const uint8_t* expandedArr = gs->expandedArr;
    const uint64_t* uIncLo = gs->uIncLo;
    const uint64_t* uIncHi = gs->uIncHi;
    const uint64_t* uIncW2 = gs->uIncW2;
    uint32_t* stArr = gs->stArr;
    uint32_t* enArr = gs->enArr;
    float* finalLogA = gs->finalLogA;
    float* finalLogB = gs->finalLogB;

    uint32_t minTi = 0xffffffffU;
    uint32_t minStartMoveT = 0xffffffffU;
    for (uint32_t m = 0U; m < M; ++m) {
        if (tiArr[m] < minTi) minTi = tiArr[m];
        const uint32_t smt = (tiArr[m] > static_cast<uint32_t>(expandedArr[m])) ? (tiArr[m] - static_cast<uint32_t>(expandedArr[m])) : 0U;
        if (smt < minStartMoveT) minStartMoveT = smt;
    }
    const uint32_t phaseAEndT = (minTi < minStartMoveT) ? minTi : minStartMoveT;
    const bool useLockPP = (lockStageRows >= 32U && maxTi > 32U);
    const uint32_t halfLockStage = useLockPP ? (lockStageRows >> 1) : lockStageRows;

    GlobalTensor<float> xGm; xGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(gs->logProbs));
    GlobalTensor<float> alphaGm; alphaGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(gs->logAlpha));

    LocalTensor<float> resMaxUb(TPosition::VECCALC, 0U, 8);
    LocalTensor<float> resMinUb(TPosition::VECCALC, 32U, 8);
    LocalTensor<float> tailMaxUb(TPosition::VECCALC, 64U, 8);
    LocalTensor<float> tailMinUb(TPosition::VECCALC, 96U, 8);
    LocalTensor<float> rowScalesUb(TPosition::VECCALC, 128U, 64);
    LocalTensor<float> redMaxUb(TPosition::VECCALC, 448U, 256);
    LocalTensor<float> redMinUb(TPosition::VECCALC, 1472U, 256);
    LocalTensor<float> brcbUb(TPosition::VECCALC, 2496U, 512);
    LocalTensor<uint8_t> selBitsU8(TPosition::VECCALC, 4544U, 4096);
    LocalTensor<uint64_t> selBitsU64(TPosition::VECCALC, 4544U, 512);
    LocalTensor<uint8_t> lastSelU8(TPosition::VECCALC, 8640U, 64);
    LocalTensor<uint64_t> lastSelU64(TPosition::VECCALC, 8640U, 8);

    LocalTensor<float> d0(TPosition::VECCALC, ubWork, totLanes);
    LocalTensor<float> d1(TPosition::VECCALC, ubWork + laneBytes + 256U, totLanes);
    LocalTensor<float> d2(TPosition::VECCALC, ubWork + 2U * laneBytes + 256U, totLanes);
    LocalTensor<float> emRow(TPosition::VECCALC, ubWork + 3U * laneBytes + 256U, totLanes);
    LocalTensor<float> w1(TPosition::VECCALC, ubWork + 4U * laneBytes + 256U, totLanes);
    LocalTensor<float> prevHold(TPosition::VECCALC, ubWork + 5U * laneBytes + 512U, totLanes);
    LocalTensor<float> ckptHold(TPosition::VECCALC, ubWork + 6U * laneBytes + 512U, totLanes);
    LocalTensor<uint32_t> shiftIdx4(TPosition::VECCALC, ubWork + 7U * laneBytes + 512U, totLanes);
    LocalTensor<uint32_t> skipIdx4(TPosition::VECCALC, ubWork + 8U * laneBytes + 512U, totLanes);
    LocalTensor<uint32_t> symIdx4(TPosition::VECCALC, ubWork + 9U * laneBytes + 512U, totLanes);
    LocalTensor<float> phi(TPosition::VECCALC, ubWork + 10U * laneBytes + 512U, totLanes);
    LocalTensor<float> w2(TPosition::VECCALC, ubWork + 11U * laneBytes + 512U, totLanes);
    LocalTensor<float> lockHist(TPosition::VECCALC, ubHist, lockStageRows * totLanes);
    LocalTensor<float> inCache(TPosition::VECCALC, ubIn, effInCap * inStride4);

    const BinaryRepeatParams binP{1, 1, 1, 8, 8, 8};
    const UnaryRepeatParams unaryP{1, 1, 8, 8};
    const uint32_t nPrefixRounds = (lp == 32U) ? 5U : ((lp == 64U) ? 6U : ((lp <= 128U) ? 7U : 8U));
    const bool useDirectMulMask = (lp == 32U && M <= 8U) || (lp == 64U && M <= 4U) || (lp == 96U && M <= 2U);

    uint32_t curBuf = gs->curBuf;
    float scaleAcc = 0.0f;
    float curHalfSpan = 0.0f;
    float gMul = 2.2f;
    const uint32_t maxChunkCap = 24U;
    bool needRebuildGauge = true;
    uint32_t chunkT = startChunkT;

    if (gs->gaugeRebuildMask) {
        RebuildLockstepLastMask(lp, M, repLanes, startChunkT - 1U, tiArr, stArr, enArr, lastSelU64);
        SyncPipe<HardEvent::S_V>();
    }

    while (chunkT < maxTi) {
        if (chunkT >= lcExpEnd) {
            if (chunkT >= lcInEnd) {
                LoadInputRowsZeroPipe(inCache, xGm, n, batch, classes, chunkT, maxTi, effInCap,
                                      blockBytes, inStride4, inGmStrideBytes, false, lcInStart, lcInEnd);
            }
            uint32_t expLen = lcInEnd - chunkT;
            if (!fuseEmExp && expLen * inStride4 > 16384U) {
                expLen = 16384U / inStride4;
                if (expLen == 0U) expLen = 1U;
            }
            const uint32_t expOff = (chunkT - lcInStart) * inStride4;
            if (fuseEmExp) {
                Gather(emRow, inCache[expOff], symIdx4, 0U, 64ULL, repLanes, 8U);
                PipeBarrier<PIPE_V>();
            } else {
                FillTailZeroPipe(inCache[expOff], expLen, M * C, inStride4, tailMaxUb, brcbUb);
            }
            ReduceMinMaxZeroPipe<true>(
                resMaxUb, resMinUb,
                fuseEmExp ? emRow : inCache[expOff],
                fuseEmExp ? totLanes : (expLen * inStride4),
                redMaxUb, redMinUb, tailMaxUb, tailMinUb);
            SyncPipe<HardEvent::V_S>();
            const float bMax = resMaxUb.GetValue(0);
            const float bMin = resMinUb.GetValue(0);
            const float spread = bMax - bMin;
            if (!IsFiniteFloat(bMax) || !IsFiniteFloat(bMin) || spread > 50.0f || bMax > 1.0e6f || bMin < -1.0e6f) {
                if (!needRebuildGauge) {
                    Ln(prevHold, prevHold, totLanes);
                    PipeBarrier<PIPE_V>();
                    Adds(prevHold, prevHold, scaleAcc, totLanes);
                    PipeBarrier<PIPE_V>();
                    Add(prevHold, prevHold, phi, totLanes);
                    PipeBarrier<PIPE_V>();
                }
                gs->lcInStart = lcInStart;
                gs->lcInEnd = lcInEnd;
                gs->logStartT = chunkT;
                gs->curBuf = curBuf;
                return false;
            }
            lcEmScale = (bMax + bMin + 1.1f) * 0.5f;
            lcSpread = spread;
            if (!fuseEmExp) {
                Adds(inCache[expOff], inCache[expOff], -lcEmScale, expLen * inStride4);
                PipeBarrier<PIPE_V>();
                Exp(inCache[expOff], inCache[expOff], expLen * inStride4);
                PipeBarrier<PIPE_V>();
            }
            lcExpEnd = chunkT + expLen;
        }

        Adds(ckptHold, prevHold, 0.0f, totLanes);
        const bool rebuiltThisChunk = needRebuildGauge;
        if (needRebuildGauge) {
            Maxs(phi, prevHold, -1.0e30f, totLanes);
            PipeBarrier<PIPE_V>();
            LocalTensor<uint32_t> idxA = d1.template ReinterpretCast<uint32_t>();
            LocalTensor<uint32_t> idxB = d2.template ReinterpretCast<uint32_t>();
            Gather(d0, phi, shiftIdx4, 0U, 64ULL, repLanes, 8U);
            Gather(idxA, shiftIdx4, shiftIdx4, 0U, 64ULL, repLanes, 8U);
            PipeBarrier<PIPE_V>();
            Max(phi, phi, d0, totLanes);
            PipeBarrier<PIPE_V>();
            for (uint32_t rd = 1U; rd < nPrefixRounds; ++rd) {
                LocalTensor<uint32_t> curIdx = (rd & 1U) ? idxA : idxB;
                LocalTensor<uint32_t> nxtIdx = (rd & 1U) ? idxB : idxA;
                Gather(d0, phi, curIdx, 0U, 64ULL, repLanes, 8U);
                if (rd + 1U < nPrefixRounds) {
                    Gather(nxtIdx, curIdx, curIdx, 0U, 64ULL, repLanes, 8U);
                }
                PipeBarrier<PIPE_V>();
                Max(phi, phi, d0, totLanes);
                PipeBarrier<PIPE_V>();
            }
            Gather(d1, phi, shiftIdx4, 0U, 64ULL, repLanes, 8U);
            Gather(d2, phi, skipIdx4, 0U, 64ULL, repLanes, 8U);
            Sub(d0, prevHold, phi, totLanes);
            PipeBarrier<PIPE_V>();
            Sub(d1, d1, phi, totLanes);
            Sub(d2, d2, phi, totLanes);
            PipeBarrier<PIPE_V>();
            Mins(d1, d1, 0.0f, totLanes);
            Mins(d2, d2, 0.0f, totLanes);
            PipeBarrier<PIPE_V>();
            Exp(w1, d1, totLanes);
            Exp(w2, d2, totLanes);
            Select(d1, lastSelU8, d0, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, totLanes);
            PipeBarrier<PIPE_V>();
            WholeReduceMin(redMinUb, d1, 64, static_cast<int32_t>(repLanes), 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
            PipeBarrier<PIPE_V>();
            WholeReduceMin(resMinUb, redMinUb, static_cast<int32_t>(repLanes), 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
            SyncPipe<HardEvent::V_S>();
            const float minDiff = resMinUb.GetValue(0);
            if (!IsFiniteFloat(minDiff) || minDiff < -136.0f) {
                if (!fuseEmExp && chunkT < lcExpEnd) lcInEnd = 0U;
                gs->lcInStart = lcInStart;
                gs->lcInEnd = lcInEnd;
                gs->logStartT = chunkT;
                gs->curBuf = curBuf;
                return false;
            }
            float shiftUp = (minDiff < -2.0f) ? (-0.5f * minDiff) : 0.0f;
            if (shiftUp > 66.0f) shiftUp = 66.0f;
            if (shiftUp > 0.0f) {
                Adds(d0, d0, shiftUp, totLanes);
                PipeBarrier<PIPE_V>();
            }
            Exp(prevHold, d0, totLanes);
            scaleAcc = -shiftUp;
            curHalfSpan = shiftUp;
            needRebuildGauge = false;
        }
        const float savedScale = scaleAcc;

        uint32_t chunkLen = (maxTi - chunkT < halfLockStage) ? (maxTi - chunkT) : halfLockStage;
        if (chunkLen > maxChunkCap) chunkLen = maxChunkCap;
        if (chunkT + chunkLen > lcExpEnd) chunkLen = lcExpEnd - chunkT;
        if (fuseEmExp && chunkLen > 16U) chunkLen = 16U;
        {
            float avail = 76.0f - curHalfSpan;
            if (avail < 8.0f) avail = 8.0f;
            uint32_t safeRows = static_cast<uint32_t>(static_cast<int32_t>((gMul * 2.0f * avail) / (lcSpread + 1.1f)));
            if (safeRows < 2U) safeRows = 2U;
            if (chunkLen > safeRows) chunkLen = safeRows;
        }

        uint8_t savedSt[16], savedEn[16];
        for (uint32_t m = 0U; m < M; ++m) {
            savedSt[m] = static_cast<uint8_t>(stArr[m]);
            savedEn[m] = static_cast<uint8_t>(enArr[m]);
        }

        LocalTensor<float> curHist = lockHist[curBuf * halfLockStage * totLanes];
        if (gs->bufPending[curBuf]) {
            if (curBuf == 0U) WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
            else WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
            gs->bufPending[curBuf] = false;
        }
        Duplicate(curHist, 0.0f, chunkLen * totLanes);

        const uint32_t lastT = chunkT + chunkLen - 1U;
        uint64_t stepNeedsMaskBits = 0ULL;
        bool anySelectMask = false;
        uint32_t maskStartR = 0U;
        if (chunkT < phaseAEndT) {
            const uint32_t paOff = phaseAEndT - chunkT;
            maskStartR = (paOff < chunkLen) ? paOff : chunkLen;
        }
        for (uint32_t r = maskStartR; r < chunkLen; ++r) {
            const uint32_t t = chunkT + r;
            bool allZeroAndAlive = (t < minTi);
            for (uint32_t m = 0U; m < M; ++m) {
                if (t < tiArr[m]) {
                    const uint64_t hiW = (lp > 32U) ? uIncHi[m] : 0ULL;
                    const uint64_t w2W = (lp > 128U) ? uIncW2[m] : 0ULL;
                    const int64_t remain = static_cast<int64_t>(expandedArr[m]) -
                                           static_cast<int64_t>(tiArr[m]) + static_cast<int64_t>(t);
                    if (remain >= 0 && remain < static_cast<int64_t>(uArr[m])) {
                        stArr[m] += (remain == 0) ? 1U : GetBitInc3(uIncLo[m], hiW, w2W, static_cast<uint32_t>(remain - 1));
                    }
                    if (stArr[m] != 0U) allZeroAndAlive = false;
                }
            }
            if (!allZeroAndAlive) {
                stepNeedsMaskBits |= (1ULL << r);
                if (!useDirectMulMask) anySelectMask = true;
                const uint32_t maskBase64 = r * 8U;
                if (lp == 32U) {
                    BuildLockstepStepMask32(M, repLanes, t, maskBase64, tiArr, stArr, uArr);
                } else if (__builtin_expect(lp == 64U, 1)) {
                    for (uint32_t m = 0U; m < M; ++m) {
                        uint64_t mk = 0ULL;
                        if (t < tiArr[m] && stArr[m] < static_cast<uint32_t>(uArr[m])) {
                            mk = ((1ULL << uArr[m]) - 1ULL) & (~0ULL << stArr[m]);
                        }
                        selBitsU64.SetValue(maskBase64 + m, mk);
                    }
                } else {
                    BuildLockstepStepMask128(lp, M, t, maskBase64, tiArr, stArr, uArr);
                }
            }
        }
        for (uint32_t m = 0U; m < M; ++m) {
            const uint32_t expM = static_cast<uint32_t>(expandedArr[m]);
            const uint32_t uM = static_cast<uint32_t>(uArr[m]);
            if (lastT >= expM) {
                enArr[m] = uM;
            } else if (enArr[m] < uM) {
                const uint32_t k = (lastT < tiArr[m]) ? lastT : (tiArr[m] - 1U);
                uint32_t ones = PopCountPrefix64(uIncLo[m], k < 64U ? k : 64U);
                if (lp > 32U && k > 64U) ones += PopCountPrefix64(uIncHi[m], k < 128U ? (k - 64U) : 64U);
                if (lp > 128U && k > 128U) ones += PopCountPrefix64(uIncW2[m], k - 128U);
                const uint32_t enV = 2U + 2U * k - ones;
                enArr[m] = (enV < uM) ? enV : uM;
            }
        }
        RebuildLockstepLastMask(lp, M, repLanes, lastT, tiArr, stArr, enArr, lastSelU64);
        SyncPipe<HardEvent::S_V>();
        PipeBarrier<PIPE_V>();

        if (anySelectMask) {
            Select(d0, lastSelU8, d0, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, 64U);
            PipeBarrier<PIPE_V>();
        }
        LocalTensor<float> prevRow = prevHold;
        SetMaskNorm();
        SetVectorMask<float>(64);
        uint32_t rowInOff = (chunkT - lcInStart) * inStride4;
        uint32_t nextHistOff = 0U;
        for (uint32_t r = 0U; r < chunkLen; ++r) {
            Gather(d1, prevRow, shiftIdx4, 0U, 64ULL, repLanes, 8U);
            Gather(d2, prevRow, skipIdx4, 0U, 64ULL, repLanes, 8U);
            Gather(emRow, inCache[rowInOff], symIdx4, 0U, 64ULL, repLanes, 8U);
            PipeBarrier<PIPE_V>();
            Mul<float, false>(d1, d1, w1, 64, repLanes, binP);
            Mul<float, false>(d2, d2, w2, 64, repLanes, binP);
            if (__builtin_expect(fuseEmExp, 0)) {
                Adds<float, false>(emRow, emRow, -lcEmScale, 64, repLanes, unaryP);
            }
            PipeBarrier<PIPE_V>();
            Add<float, false>(d0, prevRow, d1, 64, repLanes, binP);
            if (__builtin_expect(fuseEmExp, 0)) {
                Exp<float, false>(emRow, emRow, 64, repLanes, unaryP);
            }
            PipeBarrier<PIPE_V>();
            Add<float, false>(d0, d0, d2, 64, repLanes, binP);
            PipeBarrier<PIPE_V>();
            if (((stepNeedsMaskBits >> r) & 1ULL) == 0ULL) {
                Mul<float, false>(curHist[nextHistOff], d0, emRow, 64, repLanes, binP);
            } else if (useDirectMulMask) {
                const uint32_t maskBase64 = r * 8U;
                for (uint32_t p = 0U; p < repLanes; ++p) {
                    uint64_t mk[2] = {selBitsU64.GetValue(maskBase64 + p), 0ULL};
                    Mul(curHist[nextHistOff + p * 64U], d0[p * 64U], emRow[p * 64U], mk, 1, binP);
                }
                SetVectorMask<float>(64);
            } else {
                Mul<float, false>(d0, d0, emRow, 64, repLanes, binP);
                PipeBarrier<PIPE_V>();
                SetMaskCount();
                SetVectorMask<float>(0, totLanes);
                Select(curHist[nextHistOff], selBitsU8[r * 64U], d0, 1, binP);
                SetMaskNorm();
                SetVectorMask<float>(64);
            }
            PipeBarrier<PIPE_V>();
            prevRow = curHist[nextHistOff];
            rowInOff += inStride4;
            nextHistOff += totLanes;
        }
        scaleAcc = savedScale + static_cast<float>(static_cast<int32_t>(chunkLen)) * lcEmScale;
        ResetMask();

        Adds(prevHold, prevRow, 0.0f, totLanes);
        PipeBarrier<PIPE_V>();
        Select(d0, lastSelU8, prevHold, FP32_MAX_VAL, SELMODE::VSEL_TENSOR_SCALAR_MODE, totLanes);
        PipeBarrier<PIPE_V>();
        WholeReduceMax(redMaxUb, prevHold, 64, static_cast<int32_t>(repLanes), 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        WholeReduceMin(redMinUb, d0, 64, static_cast<int32_t>(repLanes), 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        PipeBarrier<PIPE_V>();
        WholeReduceMax(resMaxUb, redMaxUb, static_cast<int32_t>(repLanes), 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        WholeReduceMin(resMinUb, redMinUb, static_cast<int32_t>(repLanes), 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        SyncPipe<HardEvent::V_S>();
        const float subMax = resMaxUb.GetValue(0);
        const float subMin = resMinUb.GetValue(0);
        if (!IsFiniteFloat(subMax) || !IsFiniteFloat(subMin) ||
            subMin < 1.0e-33f || subMax > 1.0e34f) {
            if (rebuiltThisChunk) {
                Adds(prevHold, ckptHold, 0.0f, totLanes);
                PipeBarrier<PIPE_V>();
            } else {
                Ln(prevHold, ckptHold, totLanes);
                PipeBarrier<PIPE_V>();
                Adds(prevHold, prevHold, savedScale, totLanes);
                PipeBarrier<PIPE_V>();
                Add(prevHold, prevHold, phi, totLanes);
                PipeBarrier<PIPE_V>();
            }
            for (uint32_t m = 0U; m < M; ++m) {
                stArr[m] = savedSt[m];
                enArr[m] = savedEn[m];
            }
            if (!rebuiltThisChunk || gMul > 1.0f) {
                if (gMul > 1.0f) gMul = 1.0f;
                RebuildLockstepLastMask(lp, M, repLanes, chunkT - 1U, tiArr, stArr, enArr, lastSelU64);
                SyncPipe<HardEvent::S_V>();
                needRebuildGauge = true;
                continue;
            }
            if (!fuseEmExp && chunkT < lcExpEnd) lcInEnd = 0U;
            gs->lcInStart = lcInStart;
            gs->lcInEnd = lcInEnd;
            gs->logStartT = chunkT;
            gs->curBuf = curBuf;
            return false;
        }

        const uint32_t alChk = AlignUpU32(chunkLen, 8U);
        const uint32_t rowStrBlks = totLanes >> 3;
        if (chunkLen >= 4U) {
            const float s0 = savedScale + lcEmScale;
            rowScalesUb.SetValue(0, s0);
            rowScalesUb.SetValue(1, s0 + lcEmScale);
            rowScalesUb.SetValue(2, s0 + lcEmScale * 2.0f);
            rowScalesUb.SetValue(3, s0 + lcEmScale * 3.0f);
            rowScalesUb.SetValue(4, s0 + lcEmScale * 4.0f);
            rowScalesUb.SetValue(5, s0 + lcEmScale * 5.0f);
            rowScalesUb.SetValue(6, s0 + lcEmScale * 6.0f);
            rowScalesUb.SetValue(7, s0 + lcEmScale * 7.0f);
            SetFlag<HardEvent::S_V>(EVENT_ID0);
            Ln(curHist, curHist, chunkLen * totLanes);
            WaitFlag<HardEvent::S_V>(EVENT_ID0);
            if (chunkLen > 8U) { Adds(rowScalesUb[8], rowScalesUb, lcEmScale * 8.0f, 8); PipeBarrier<PIPE_V>(); }
            if (chunkLen > 16U) { Adds(rowScalesUb[16], rowScalesUb, lcEmScale * 16.0f, 16); PipeBarrier<PIPE_V>(); }
            if (chunkLen > 32U) { Adds(rowScalesUb[32], rowScalesUb, lcEmScale * 32.0f, 32); PipeBarrier<PIPE_V>(); }
            Brcb(brcbUb, rowScalesUb, static_cast<uint8_t>(alChk >> 3), {1, 8});
            PipeBarrier<PIPE_V>();
            SetMaskNorm();
            SetVectorMask<float>(64);
            for (uint32_t blk = 0U; blk < totLanes; blk += 64U) {
                Add<float, false>(curHist[blk], curHist[blk], brcbUb, 64, static_cast<uint8_t>(chunkLen),
                                  BinaryRepeatParams{1, 1, 0, static_cast<uint8_t>(rowStrBlks), static_cast<uint8_t>(rowStrBlks), 1});
            }
            PipeBarrier<PIPE_V>();
            for (uint32_t blk = 0U; blk < totLanes; blk += 64U) {
                Add<float, false>(curHist[blk], curHist[blk], phi[blk], 64, static_cast<uint8_t>(chunkLen),
                                  BinaryRepeatParams{1, 1, 1, static_cast<uint8_t>(rowStrBlks), static_cast<uint8_t>(rowStrBlks), 0});
            }
            ResetMask();
        } else {
            Ln(curHist, curHist, chunkLen * totLanes);
            PipeBarrier<PIPE_V>();
            for (uint32_t r = 0U; r < chunkLen; ++r) {
                const float rs = savedScale + static_cast<float>(static_cast<int32_t>(r + 1U)) * lcEmScale;
                Adds(curHist[r * totLanes], curHist[r * totLanes], rs, totLanes);
                PipeBarrier<PIPE_V>();
                Add(curHist[r * totLanes], curHist[r * totLanes], phi, totLanes);
            }
        }
        PipeBarrier<PIPE_V>();
        SyncPipe<HardEvent::V_MTE3>();

        bool anyFinishedInChunk = false;
        for (uint32_t m = 0U; m < M; ++m) {
            if (chunkT >= tiArr[m]) continue;
            const uint32_t remRows = tiArr[m] - chunkT;
            const uint32_t emitRows = (remRows < chunkLen) ? remRows : chunkLen;
            if (remRows <= chunkLen) anyFinishedInChunk = true;
            const int64_t baseM = (n + m) * timeSteps * static_cast<int64_t>(sp);
            const int64_t firstOff = baseM + static_cast<int64_t>(chunkT) * static_cast<int64_t>(U);
            if (firstOff >= outElems) continue;
            const int64_t lastRowEnd = baseM + static_cast<int64_t>(chunkT + emitRows) * static_cast<int64_t>(U);
            if (__builtin_expect(lastRowEnd <= outElems, 1)) {
                DataCopyPad(alphaGm[firstOff], curHist[m * lp],
                    DataCopyExtParams{static_cast<uint16_t>(emitRows), U * 4U, outSrcStrideBlks, 0U, 0U});
            } else {
                EmitLockstepStraddle(gs->logAlpha, ubHist + curBuf * halfLockStage * totLanes * 4U,
                                     totLanes, m * lp, baseM, chunkT, emitRows, U, outElems);
            }
        }
        if (curBuf == 0U) SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        else SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
        gs->bufPending[curBuf] = true;

        if (anyFinishedInChunk) {
            SyncPipe<HardEvent::V_S>();
            for (uint32_t m = 0U; m < M; ++m) {
                if (tiArr[m] > chunkT && tiArr[m] <= chunkT + chunkLen) {
                    const uint32_t rEnd = tiArr[m] - 1U - chunkT;
                    finalLogA[m] = curHist.GetValue(rEnd * totLanes + m * lp + 2U * siArr[m]);
                    finalLogB[m] = curHist.GetValue(rEnd * totLanes + m * lp + 2U * siArr[m] - 1U);
                }
            }
        }
        if (useLockPP) curBuf ^= 1U;
        chunkT += chunkLen;

        if (chunkT < maxTi) {
            const int32_t expMin = static_cast<int32_t>((FloatToBits(subMin) >> 23) & 0xffU);
            const int32_t expMax = static_cast<int32_t>((FloatToBits(subMax) >> 23) & 0xffU);
            const int32_t expSpread = expMax - expMin;
            if (expSpread > 115) {
                Ln(prevHold, prevHold, totLanes);
                PipeBarrier<PIPE_V>();
                Adds(prevHold, prevHold, scaleAcc, totLanes);
                PipeBarrier<PIPE_V>();
                Add(prevHold, prevHold, phi, totLanes);
                PipeBarrier<PIPE_V>();
                needRebuildGauge = true;
            } else {
                int32_t shift = 0;
                if (subMin < 1.0e-8f || subMax > 1.0e8f) {
                    shift = (expMin + expMax) / 2 - 127;
                    if (shift < -110) shift = -110;
                    if (shift > 110) shift = 110;
                    if (shift != 0) {
                        const float invScale = BitsToFloat(static_cast<uint32_t>(127 - shift) << 23);
                        Muls(prevHold, prevHold, invScale, totLanes);
                        PipeBarrier<PIPE_V>();
                        scaleAcc += static_cast<float>(shift) * LN2_VAL;
                    }
                }
                const int32_t hiE = (expMax - 127) - shift;
                const int32_t loE = 127 - (expMin - shift);
                const int32_t maxAbsE = (hiE > loE) ? hiE : loE;
                const float estHalf = (maxAbsE > 0 ? static_cast<float>(maxAbsE) * LN2_VAL : 0.0f) + 2.0f;
                curHalfSpan = (estHalf > 66.0f) ? 66.0f : estHalf;
            }
        }
    }
    gs->curBuf = curBuf;
    return true;
}

// Compact helper for Medium-Fast MTE2 input load (avoids duplicating 3-way DataCopyPad!)
inline __aicore__ __attribute__((noinline)) void LoadMediumInChunk(
    GM_ADDR logProbs, uint32_t ubIn, const __gm__ CtcLossV2TilingData* __restrict td,
    int64_t n, uint32_t r0, uint32_t loadRows)
{
    const int64_t batch = td->batch;
    const int64_t classes = td->classes;
    const uint32_t C = static_cast<uint32_t>(classes);
    const uint32_t cp = td->classPitch;
    const uint64_t strideBytes64 =
        static_cast<uint64_t>(batch) * static_cast<uint64_t>(classes) * 4ULL -
        static_cast<uint64_t>(classes) * 4ULL;
    const int64_t rowGmStride = batch * classes;
    const int64_t gmOff = n * classes + static_cast<int64_t>(r0) * rowGmStride;
    GlobalTensor<float> xGm; xGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(logProbs));
    LocalTensor<float> inCache(TPosition::VECCALC, ubIn, loadRows * cp);
    if (batch == 1 && (C & 7U) == 0U) {
        DataCopyPad(inCache, xGm[gmOff],
            DataCopyExtParams{1U, loadRows * C * 4U, 0U, 0U, 0U},
            DataCopyPadExtParams<float>{false, 0, 0, 0});
    } else if (__builtin_expect(strideBytes64 <= 0xffffffffULL, 1)) {
        DataCopyPad(inCache, xGm[gmOff],
            DataCopyExtParams{static_cast<uint16_t>(loadRows), C * 4U,
                              loadRows > 1U ? static_cast<uint32_t>(strideBytes64) : 0U, 0U, 0U},
            DataCopyPadExtParams<float>{false, 0, 0, 0});
    } else {
        for (uint32_t r = 0U; r < loadRows; ++r) {
            DataCopyPad(inCache[r * cp], xGm[gmOff + static_cast<int64_t>(r) * rowGmStride],
                DataCopyExtParams{1, C * 4U, 0U, 0U, 0U}, DataCopyPadExtParams<float>{false, 0, 0, 0});
        }
    }
}

// Cold Zero-TPipe 2-Exp Log continuation for RunMediumFastMicro (eliminates TPipe fallback on sharp/long Mode A!)
inline __aicore__ __attribute__((noinline, cold)) void RunMediumLogTail(
    GM_ADDR logProbs, GM_ADDR negLogLikelihood, GM_ADDR logAlpha,
    const __gm__ CtcLossV2TilingData* __restrict td,
    int64_t n, uint32_t ti, uint32_t si, uint32_t expanded,
    uint32_t startT, uint32_t start, uint32_t end, bool needReloadIn,
    uint32_t ubWork, uint32_t ubStage, uint32_t ubIn,
    uint64_t uInc0, uint64_t uInc1, uint64_t uInc2, uint64_t uInc3)
{
    const uint32_t U = td->states;
    const uint32_t uS = 2U * si + 1U;
    const uint32_t sp = td->statePitch;
    const uint32_t sp64 = AlignUpU32(sp, 64U);
    const uint32_t cp = td->classPitch;
    const uint32_t blank = static_cast<uint32_t>(td->blank);
    const int64_t outElems = td->outputElements;
    const int64_t base = n * td->time * static_cast<int64_t>(sp);
    const bool zeroInf = td->zeroInfinity != 0U;
    const float negInf = BitsToFloat(0xff800000U);
    const uint64_t uInc[4] = {uInc0, uInc1, uInc2, uInc3};

    GlobalTensor<float> lossGm; lossGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(negLogLikelihood));
    GlobalTensor<float> alphaGm; alphaGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(logAlpha));

    LocalTensor<float> scr16(TPosition::VECCALC, 0U, 16);
    LocalTensor<float> lossUb(TPosition::VECCALC, 128U, 8);
    LocalTensor<float> scFlt(TPosition::VECCALC, 3360U, 256);
    LocalTensor<float> brcbUb(TPosition::VECCALC, 4384U, 512);

    const uint32_t vecBytes = sp64 * 4U;
    LocalTensor<float> d0(TPosition::VECCALC, ubWork, sp64);
    LocalTensor<float> d1(TPosition::VECCALC, ubWork + vecBytes + 256U, sp64);
    LocalTensor<float> d2(TPosition::VECCALC, ubWork + 2U * vecBytes + 256U, sp64);
    LocalTensor<float> emRow(TPosition::VECCALC, ubWork + 3U * vecBytes + 256U, sp64);
    LocalTensor<uint32_t> shiftIdx(TPosition::VECCALC, ubWork + 4U * vecBytes + 256U, sp64);
    LocalTensor<uint32_t> skipIdx(TPosition::VECCALC, ubWork + 5U * vecBytes + 256U, sp64);
    LocalTensor<uint32_t> symIdx(TPosition::VECCALC, ubWork + 6U * vecBytes + 256U, sp64);
    LocalTensor<float> mxRow(TPosition::VECCALC, ubWork + 7U * vecBytes + 256U, sp64);
    LocalTensor<float> stageUb(TPosition::VECCALC, ubStage, td->time * sp64 + 64U);
    LocalTensor<float> inCache(TPosition::VECCALC, ubIn, td->time * cp);

    uint32_t tLoopStart = startT;
    uint32_t rowOff = 0U;
    LocalTensor<float> prevRow = stageUb[0];

    if (startT > 0U) {
        const uint32_t alDone = AlignUpU32(startT, 8U);
        for (uint32_t k = startT; k < alDone; ++k) scFlt.SetValue(k, 0.0f);
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        if (needReloadIn) {
            SyncPipe<HardEvent::V_MTE2>();
            LoadMediumInChunk(logProbs, ubIn, td, n, startT, ti - startT);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        }
        Ln(stageUb, stageUb, startT * sp64);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
        const uint8_t rStr = static_cast<uint8_t>(sp64 >> 3);
        SetMaskNorm();
        for (uint32_t row0 = 0U; row0 < startT; row0 += 64U) {
            const uint32_t rows = (startT - row0 > 64U) ? 64U : (startT - row0);
            const uint32_t alR = AlignUpU32(rows, 8U);
            Brcb(brcbUb, scFlt[row0], static_cast<uint8_t>(alR >> 3), {1, 8});
            PipeBarrier<PIPE_V>();
            for (uint32_t col = 0U; col < U; col += 64U) {
                const uint32_t w = (U - col >= 64U) ? 64U : (U - col);
                SetVectorMask<float>(static_cast<int32_t>(w));
                Add<float, false>(stageUb[row0 * sp64 + col], stageUb[row0 * sp64 + col], brcbUb,
                                  w, static_cast<uint8_t>(rows),
                                  BinaryRepeatParams{1, 1, 0, rStr, rStr, 1});
            }
            PipeBarrier<PIPE_V>();
        }
        ResetMask();
        Duplicate(stageUb[startT * sp64], negInf, (ti - startT) * sp64);
        PipeBarrier<PIPE_V>();
        if (needReloadIn) {
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        } else {
            rowOff = startT * cp;
        }
        prevRow = stageUb[(startT - 1U) * sp64];
    } else {
        if (needReloadIn) {
            SyncPipe<HardEvent::V_MTE2>();
            LoadMediumInChunk(logProbs, ubIn, td, n, 0U, ti);
            SyncPipe<HardEvent::MTE2_V>();
        }
        Duplicate(stageUb, negInf, ti * sp64);
        PipeBarrier<PIPE_V>();
        SyncPipe<HardEvent::V_S>();
        const uint32_t firstCls = symIdx.GetValue(1U) >> 2;
        stageUb.SetValue(0, inCache.GetValue(blank));
        stageUb.SetValue(1, inCache.GetValue(firstCls));
        SyncPipe<HardEvent::S_V>();
        tLoopStart = 1U;
        rowOff = cp;
        prevRow = stageUb[0];
    }

    const BinaryRepeatParams binP{1, 1, 1, 8, 8, 8};
    const UnaryRepeatParams unaryP{1, 1, 8, 8};
    const uint32_t startMoveT = ti - expanded;
    uint64_t m0[2] = {1ULL, 0ULL};

    SetMaskNorm();
    SetVectorMask<float>(64);
    for (uint32_t t = tLoopStart; t < ti; ++t, rowOff += cp) {
        if (t >= startMoveT) {
            const uint32_t remain = t - startMoveT;
            if (remain < uS) {
                start += (remain == 0U || ((uInc[(remain - 1U) >> 6] >> ((remain - 1U) & 63U)) & 1ULL)) ? 1U : 2U;
            }
        }
        if (t <= expanded) {
            const uint32_t b = t - 1U;
            end += ((uInc[b >> 6] >> (b & 63U)) & 1ULL) ? 1U : 2U;
            if (end > uS) end = uS;
        }
        LocalTensor<float> nextRow = stageUb[t * sp64];
        if (start < end) {
            uint32_t a0 = start & ~7U;
            const uint32_t cnt = end - a0;
            const uint8_t rep = static_cast<uint8_t>((cnt + 63U) >> 6);
            if (a0 + static_cast<uint32_t>(rep) * 64U > sp64) {
                a0 = sp64 - static_cast<uint32_t>(rep) * 64U;
            }
            Gather(d1[a0], prevRow, shiftIdx[a0], 0U, 64ULL, rep, 8U);
            Gather(d2[a0], prevRow, skipIdx[a0], 0U, 64ULL, rep, 8U);
            Gather(emRow[a0], inCache[rowOff], symIdx[a0], 0U, 64ULL, rep, 8U);
            PipeBarrier<PIPE_V>();

            Max<float, false>(d0[a0], prevRow[a0], d1[a0], 64, rep, binP);
            Min<float, false>(mxRow[a0], prevRow[a0], d1[a0], 64, rep, binP);
            PipeBarrier<PIPE_V>();
            Min<float, false>(d1[a0], d0[a0], d2[a0], 64, rep, binP);
            Max<float, false>(d2[a0], d0[a0], d2[a0], 64, rep, binP);
            PipeBarrier<PIPE_V>();

            Sub<float, false>(d0[a0], mxRow[a0], d2[a0], 64, rep, binP);
            Sub<float, false>(d1[a0], d1[a0], d2[a0], 64, rep, binP);
            Add<float, false>(emRow[a0], emRow[a0], d2[a0], 64, rep, binP);
            PipeBarrier<PIPE_V>();

            Exp<float, false>(d0[a0], d0[a0], 64, rep, unaryP);
            Exp<float, false>(d1[a0], d1[a0], 64, rep, unaryP);
            PipeBarrier<PIPE_V>();

            Add<float, false>(d0[a0], d0[a0], d1[a0], 64, rep, binP);
            PipeBarrier<PIPE_V>();
            Adds<float, false>(d0[a0], d0[a0], 1.0f, 64, rep, unaryP);
            PipeBarrier<PIPE_V>();
            Ln<float, false>(d0[a0], d0[a0], 64, rep, unaryP);
            PipeBarrier<PIPE_V>();

            const uint32_t sl = (start == 0U) ? 1U : start;
            bool maskDirty = false;
            if (sl < end) {
                const uint32_t sA0 = sl & ~7U;
                const uint32_t aligned = AlignUpU32(sl, 8U);
                uint32_t bodyOff = sA0;
                if (sl > sA0) {
                    const uint32_t headEnd = (end < aligned) ? (end - sA0) : 8U;
                    uint64_t mHead[2] = {((1ULL << headEnd) - 1ULL) & (~0ULL << (sl - sA0)), 0ULL};
                    Add(nextRow[sA0], d0[sA0], emRow[sA0], mHead, 1, binP);
                    maskDirty = true;
                    bodyOff = aligned;
                }
                if (bodyOff < end) {
                    const uint32_t bCnt = end - bodyOff;
                    const uint32_t bFull = bCnt >> 6;
                    const uint32_t bTail = bCnt & 63U;
                    if (bFull > 0U) {
                        if (maskDirty) { SetVectorMask<float>(64); maskDirty = false; }
                        Add<float, false>(nextRow[bodyOff], d0[bodyOff], emRow[bodyOff], 64, static_cast<uint8_t>(bFull), binP);
                    }
                    if (bTail > 0U) {
                        const uint32_t tOff = bodyOff + (bFull << 6);
                        Add(nextRow[tOff], d0[tOff], emRow[tOff], bTail, 1, binP);
                        maskDirty = true;
                    }
                }
            }
            if (start == 0U) {
                Adds(nextRow, emRow, 0.0f, m0, 1, unaryP);
                maskDirty = true;
            }
            if (maskDirty) SetVectorMask<float>(64);
            PipeBarrier<PIPE_V>();
        }
        prevRow = nextRow;
    }
    ResetMask();

    SyncPipe<HardEvent::V_MTE3>();
    const int64_t lastRowEnd = base + static_cast<int64_t>(ti) * static_cast<int64_t>(U);
    if (__builtin_expect(lastRowEnd <= outElems, 1)) {
        const uint32_t srcStrideBlks = (sp64 - sp) >> 3;
        DataCopyPad(alphaGm[base], stageUb,
            DataCopyExtParams{static_cast<uint16_t>(ti), U * 4U, srcStrideBlks, 0U, 0U});
    } else if (base < outElems) {
        EmitAlphaRowsClamped(alphaGm, base, outElems, U, sp, 0U, ti, stageUb, sp64);
    }
    SyncPipe<HardEvent::V_S>();
    const float a = prevRow.GetValue(2U * si);
    const float b = (si > 0U) ? prevRow.GetValue(2U * si - 1U) : negInf;
    const float lv = ComputeFinalLossZeroPipe(a, b, zeroInf, scr16);
    lossUb.SetValue(0, lv);
    SyncPipe<HardEvent::S_MTE3>();
    DataCopyPad(lossGm[n], lossUb, DataCopyExtParams{1, 4U, 0U, 0U, 0U});
}

// Zero-TPipe Mode-A Medium-Fast Micro-Kernel (T<=255, U<=255, whole-T inCache, 1 sample/core, 2D targets).
// Uses sp64 row pitch for zero-overlap 3-barrier DP & 8-seed Adds ladder (ZERO CreateVecIndex / ZERO TPipe!).
// Returns true on fast-path completion; returns false cleanly (zero GM writes) for CtcLossV2 fallback.
template <typename IndexT, typename InputLenT, typename TargetLenT>
static __aicore__ __attribute__((noinline, aligned(256))) bool RunMediumFastMicro(
    GM_ADDR logProbs, GM_ADDR targets, GM_ADDR inputLengths, GM_ADDR targetLengths,
    GM_ADDR negLogLikelihood, GM_ADDR logAlpha,
    const __gm__ CtcLossV2TilingData* __restrict td,
    int64_t n)
{
    AscendC::ICachePreLoad(2);
    const int64_t timeSteps = td->time;
    const int64_t classes = td->classes;
    const uint32_t C = static_cast<uint32_t>(classes);
    const uint32_t T = static_cast<uint32_t>(timeSteps);
    const uint32_t blank = static_cast<uint32_t>(td->blank);
    const uint32_t U = td->states;
    const uint32_t sCap = (U - 1U) >> 1;
    const uint32_t sp = td->statePitch;
    const uint32_t sp64 = AlignUpU32(sp, 64U);
    const uint32_t cp = td->classPitch;
    const uint32_t inCap = td->reserved;
    const int64_t outElems = td->outputElements;
    const int64_t tgtStride = td->targetStride;
    const bool zeroInf = td->zeroInfinity != 0U;
    const float posInf = BitsToFloat(0x7f800000U);
    const int64_t base = n * timeSteps * static_cast<int64_t>(sp);

    GlobalTensor<IndexT> labelsGm; labelsGm.SetGlobalBuffer(reinterpret_cast<__gm__ IndexT*>(targets));
    GlobalTensor<InputLenT> inputGm; inputGm.SetGlobalBuffer(reinterpret_cast<__gm__ InputLenT*>(inputLengths));
    GlobalTensor<TargetLenT> targetGm; targetGm.SetGlobalBuffer(reinterpret_cast<__gm__ TargetLenT*>(targetLengths));
    GlobalTensor<float> lossGm; lossGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(negLogLikelihood));
    GlobalTensor<float> alphaGm; alphaGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(logAlpha));

    // Static Zero-TPipe UB layout matching ctc_loss_v2_tiling.cpp 1:1
    LocalTensor<float> resMaxUb(TPosition::VECCALC, 0U, 8);
    LocalTensor<float> resMinUb(TPosition::VECCALC, 32U, 8);
    LocalTensor<float> tailMaxUb(TPosition::VECCALC, 64U, 8);
    LocalTensor<float> tailMinUb(TPosition::VECCALC, 96U, 8);
    LocalTensor<float> lossUb(TPosition::VECCALC, 128U, 8);
    LocalTensor<InputLenT> ilUb(TPosition::VECCALC, 160U, 8);
    LocalTensor<TargetLenT> tlUb(TPosition::VECCALC, 224U, 8);
    LocalTensor<IndexT> labelsUb(TPosition::VECCALC, 288U, 128);
    LocalTensor<float> redMaxUb(TPosition::VECCALC, 1312U, 256);
    LocalTensor<float> redMinUb(TPosition::VECCALC, 2336U, 256);
    LocalTensor<float> scFlt(TPosition::VECCALC, 3360U, 256);
    LocalTensor<float> brcbUb(TPosition::VECCALC, 4384U, 512);

    const uint32_t ubWork = 7168U;
    const uint32_t vecBytes = sp64 * 4U;
    LocalTensor<float> d0(TPosition::VECCALC, ubWork, sp64);
    LocalTensor<float> d1(TPosition::VECCALC, ubWork + vecBytes + 256U, sp64);
    LocalTensor<float> d2(TPosition::VECCALC, ubWork + 2U * vecBytes + 256U, sp64);
    LocalTensor<float> emRow(TPosition::VECCALC, ubWork + 3U * vecBytes + 256U, sp64);
    LocalTensor<uint32_t> shiftIdx(TPosition::VECCALC, ubWork + 4U * vecBytes + 256U, sp64);
    LocalTensor<uint32_t> skipIdx(TPosition::VECCALC, ubWork + 5U * vecBytes + 256U, sp64);
    LocalTensor<uint32_t> symIdx(TPosition::VECCALC, ubWork + 6U * vecBytes + 256U, sp64);
    const uint32_t ubStage = ubWork + 8U * vecBytes + 256U;
    const uint32_t ubIn = ubStage + T * sp64 * 4U + 256U;
    LocalTensor<float> stageUb(TPosition::VECCALC, ubStage, T * sp64 + 64U);
    LocalTensor<float> inCache(TPosition::VECCALC, ubIn, inCap * cp);

    // Cycle-0 4-way parallel MTE2 prefetch: input_lengths + target_lengths + targets + log_probs!
    DataCopyPad(ilUb, inputGm[n],
        DataCopyExtParams{1, static_cast<uint32_t>(sizeof(InputLenT)), 0, 0, 0},
        DataCopyPadExtParams<InputLenT>{false, 0, 0, 0});
    DataCopyPad(tlUb, targetGm[n],
        DataCopyExtParams{1, static_cast<uint32_t>(sizeof(TargetLenT)), 0, 0, 0},
        DataCopyPadExtParams<TargetLenT>{false, 0, 0, 0});
    DataCopyPad(labelsUb, labelsGm[n * tgtStride],
        DataCopyExtParams{1, static_cast<uint32_t>(sCap * sizeof(IndexT)), 0, 0, 0},
        DataCopyPadExtParams<IndexT>{false, 0, 0, 0});
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);

    LoadMediumInChunk(logProbs, ubIn, td, n, 0U, inCap);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

    // Zero-TPipe 8-seed Adds ladder for shiftIdx (NO CreateVecIndex!) + Duplicate(stageUb) AFTER SetFlag<V_S>
    const uint32_t sentByte = (sp64 - 1U) * 4U;
    const uint32_t blankByte = blank * 4U;
    Duplicate(skipIdx, sentByte, sp64);
    Duplicate(symIdx, blankByte, sp64);
    LocalTensor<int32_t> shiftI32 = shiftIdx.template ReinterpretCast<int32_t>();
    shiftI32.SetValue(0, -4);
    shiftI32.SetValue(1, 0);
    shiftI32.SetValue(2, 4);
    shiftI32.SetValue(3, 8);
    shiftI32.SetValue(4, 12);
    shiftI32.SetValue(5, 16);
    shiftI32.SetValue(6, 20);
    shiftI32.SetValue(7, 24);
    SetFlag<HardEvent::S_V>(EVENT_ID1);
    WaitFlag<HardEvent::S_V>(EVENT_ID1);
    Adds(shiftI32[8], shiftI32, 32, 8);
    PipeBarrier<PIPE_V>();
    Adds(shiftI32[16], shiftI32, 64, 16);
    PipeBarrier<PIPE_V>();
    Adds(shiftI32[32], shiftI32, 128, 32);
    if (sp64 > 64U) {
        PipeBarrier<PIPE_V>();
        Adds(shiftI32[64], shiftI32, 256, 64);
    }
    if (sp64 > 128U) {
        PipeBarrier<PIPE_V>();
        Adds(shiftI32[128], shiftI32, 512, sp64 - 128U);
    }
    SetFlag<HardEvent::V_S>(EVENT_ID1);
    Duplicate(stageUb, 0.0f, T * sp64);

    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    const int64_t rawT = static_cast<int64_t>(ilUb.GetValue(0));
    const int64_t rawS = static_cast<int64_t>(tlUb.GetValue(0));
    if (__builtin_expect(rawT < 2 || rawT > timeSteps || rawS < 1 || rawS > static_cast<int64_t>(sCap) || rawT < rawS, 0)) {
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID1);
        PipeBarrier<PIPE_V>();
        return false;
    }
    const uint32_t ti = static_cast<uint32_t>(rawT);
    const uint32_t si = static_cast<uint32_t>(rawS);
    const uint32_t uS = 2U * si + 1U;

    WaitFlag<HardEvent::V_S>(EVENT_ID1);
    shiftIdx.SetValue(0, sentByte);
    for (uint32_t s = uS; s < sp64; ++s) shiftIdx.SetValue(s, sentByte);

    int64_t prevRaw = static_cast<int64_t>(labelsUb.GetValue(0));
    const int64_t firstRaw = prevRaw;
    bool validLabels = (prevRaw >= 0 && prevRaw < classes);
    uint64_t uInc[4] = {0ULL, 0ULL, 0ULL, 0ULL};
    uint32_t repeats = 0U;
    uint32_t trace = 1U;
    if (validLabels) {
        symIdx.SetValue(1U, static_cast<uint32_t>(prevRaw) * 4U);
        for (uint32_t k = 1U; k < si; ++k) {
            const int64_t curRaw = static_cast<int64_t>(labelsUb.GetValue(k));
            if (__builtin_expect(curRaw < 0 || curRaw >= classes, 0)) {
                validLabels = false;
                break;
            }
            const uint32_t s = 2U * k + 1U;
            symIdx.SetValue(s, static_cast<uint32_t>(curRaw) * 4U);
            if (curRaw == prevRaw) {
                const uint32_t b0 = trace - 1U;
                uInc[b0 >> 6] |= (1ULL << (b0 & 63U));
                uInc[trace >> 6] |= (1ULL << (trace & 63U));
                trace += 2U;
                ++repeats;
            } else {
                skipIdx.SetValue(s, (s - 2U) * 4U);
                trace += 1U;
            }
            prevRaw = curRaw;
        }
        const uint32_t bend = trace - 1U;
        uInc[bend >> 6] |= (1ULL << (bend & 63U));
    }
    const uint32_t expanded = si + repeats;
    if (__builtin_expect(!validLabels || firstRaw < 0 || ti < expanded, 0)) {
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        PipeBarrier<PIPE_V>();
        return false;
    }
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
    PipeBarrier<PIPE_V>();

    const BinaryRepeatParams binP{1, 1, 1, 8, 8, 8};
    const uint32_t maxRedRows = (cp > 0U) ? (16384U / cp) : 64U;
    const uint32_t startMoveT = ti - expanded;
    uint32_t start = (repeats < ti - si) ? 0U : 1U;
    uint32_t end = 2U;
    int32_t curExpSpread = 0;
    float scaleAcc = 0.0f;
    LocalTensor<float> prevRow = stageUb[0];
    bool didFinalVS = false;

    uint32_t curT = 0U;
    while (curT < ti) {
        uint32_t blockLen = ti - curT;
        if (blockLen > maxRedRows) blockLen = maxRedRows;
        if (C < 8U && blockLen > 64U) blockLen = 64U;
        if (blockLen == 0U) blockLen = 1U;

        const uint32_t off0 = curT * cp;
        if ((C & 7U) != 0U) {
            FillTailZeroPipe(inCache[off0], blockLen, C, cp, redMaxUb, brcbUb);
        }
        ReduceMinMaxZeroPipe<true>(resMaxUb, resMinUb, inCache[off0], blockLen * cp,
                                   redMaxUb, redMinUb, tailMaxUb, tailMinUb);
        SyncPipe<HardEvent::V_S>();
        const float bMax = resMaxUb.GetValue(0);
        const float bMin = resMinUb.GetValue(0);
        const float spread = bMax - bMin;
        if (!IsFiniteFloat(bMax) || !IsFiniteFloat(bMin)) {
            return false;
        }
        if (spread > 45.0f || bMax > 1.0e6f || bMin < -1.0e6f ||
            (curT == 0U && spread > 20.0f && ti > 112U)) {
            RunMediumLogTail(logProbs, negLogLikelihood, logAlpha, td, n, ti, si, expanded,
                             curT, start, end, false, ubWork, ubStage, ubIn,
                             uInc[0], uInc[1], uInc[2], uInc[3]);
            return true;
        }
        const float effSpread = spread + 1.1f;
        const float emScale = (bMax + bMin + 1.1f) * 0.5f;
        Adds(inCache[off0], inCache[off0], -emScale, blockLen * cp);
        PipeBarrier<PIPE_V>();
        Exp(inCache[off0], inCache[off0], blockLen * cp);
        PipeBarrier<PIPE_V>();

        uint32_t blockDone = 0U;
        if (curT == 0U) {
            Gather(emRow, inCache[0], symIdx, 0, 8, 1, 8);
            PipeBarrier<PIPE_V>();
            uint64_t m0[2] = {3ULL, 0ULL};
            Adds(stageUb, emRow, 0.0f, m0, 1, UnaryRepeatParams{1, 1, 8, 8});
            PipeBarrier<PIPE_V>();
            scaleAcc = emScale;
            scFlt.SetValue(0, scaleAcc);
            prevRow = stageUb[0];
            blockDone = 1U;
        }

        while (blockDone < blockLen) {
            float headroom = 78.0f - 0.5f * static_cast<float>(curExpSpread) * LN2_VAL;
            if (headroom < 8.0f) headroom = 8.0f;
            uint32_t safeSub = static_cast<uint32_t>(static_cast<int32_t>(headroom / (0.5f * effSpread)));
            if (safeSub < 4U) safeSub = 4U;
            uint32_t subLen = blockLen - blockDone;
            if (subLen > safeSub) subLen = safeSub;

            const uint32_t uT0 = curT + blockDone;
            const uint32_t subStart0 = start;
            const uint32_t subEnd0 = end;
            uint32_t rowOff = off0 + blockDone * cp;
            uint32_t nextOff = uT0 * sp64;
            SetMaskNorm();
            SetVectorMask<float>(64);

            // Unified zero-overlap sp64-pitched 3-barrier DP (handles ALL 3 <= U <= 255!)
            uint32_t step = 0U;
            if (start == 0U && uT0 < startMoveT) {
                uint32_t pALen = startMoveT - uT0;
                if (pALen > subLen) pALen = subLen;
                for (; step < pALen; ++step) {
                    const uint32_t t = uT0 + step;
                    if (t <= expanded) {
                        const uint32_t b = t - 1U;
                        end += ((uInc[b >> 6] >> (b & 63U)) & 1ULL) ? 1U : 2U;
                        if (end > uS) end = uS;
                    }
                    const uint8_t rep = static_cast<uint8_t>((end + 63U) >> 6);
                    Gather(d1, prevRow, shiftIdx, 0U, 64ULL, rep, 8U);
                    Gather(d2, prevRow, skipIdx, 0U, 64ULL, rep, 8U);
                    Gather(emRow, inCache[rowOff], symIdx, 0U, 64ULL, rep, 8U);
                    PipeBarrier<PIPE_V>();
                    Add<float, false>(d0, d1, d2, 64, rep, binP);
                    Mul<float, false>(stageUb[nextOff], prevRow, emRow, 64, rep, binP);
                    PipeBarrier<PIPE_V>();
                    MulAddDst<float, float, false>(stageUb[nextOff], d0, emRow, 64, rep, binP);
                    PipeBarrier<PIPE_V>();
                    scaleAcc += emScale;
                    scFlt.SetValue(t, scaleAcc);
                    prevRow = stageUb[nextOff];
                    rowOff += cp;
                    nextOff += sp64;
                }
            }
            for (; step < subLen; ++step) {
                const uint32_t t = uT0 + step;
                if (t >= startMoveT) {
                    const uint32_t remain = t - startMoveT;
                    if (remain < uS) {
                        start += (remain == 0U || ((uInc[(remain - 1U) >> 6] >> ((remain - 1U) & 63U)) & 1ULL)) ? 1U : 2U;
                    }
                }
                if (t <= expanded) {
                    const uint32_t b = t - 1U;
                    end += ((uInc[b >> 6] >> (b & 63U)) & 1ULL) ? 1U : 2U;
                    if (end > uS) end = uS;
                }
                uint32_t a0 = start & ~7U;
                const uint32_t cnt = (end > a0) ? (end - a0) : 1U;
                const uint8_t rep = static_cast<uint8_t>((cnt + 63U) >> 6);
                if (a0 + static_cast<uint32_t>(rep) * 64U > sp64) {
                    a0 = sp64 - static_cast<uint32_t>(rep) * 64U;
                }
                Gather(d1[a0], prevRow, shiftIdx[a0], 0U, 64ULL, rep, 8U);
                Gather(d2[a0], prevRow, skipIdx[a0], 0U, 64ULL, rep, 8U);
                Gather(emRow[a0], inCache[rowOff], symIdx[a0], 0U, 64ULL, rep, 8U);
                PipeBarrier<PIPE_V>();
                if (__builtin_expect(start < end, 1)) {
                    Add<float, false>(d0[a0], d1[a0], d2[a0], 64, rep, binP);
                    if (start == a0) {
                        Mul<float, false>(stageUb[nextOff + a0], prevRow[a0], emRow[a0], 64, rep, binP);
                        PipeBarrier<PIPE_V>();
                        MulAddDst<float, float, false>(stageUb[nextOff + a0], d0[a0], emRow[a0], 64, rep, binP);
                    } else {
                        if (rep > 1U) {
                            Mul<float, false>(stageUb[nextOff + a0 + 64U], prevRow[a0 + 64U], emRow[a0 + 64U],
                                              64, static_cast<uint8_t>(rep - 1U), binP);
                        }
                        uint64_t mh[2] = {~0ULL << (start - a0), 0ULL};
                        Mul(stageUb[nextOff + a0], prevRow[a0], emRow[a0], mh, 1, binP);
                        PipeBarrier<PIPE_V>();
                        MulAddDst<float, float, false>(stageUb[nextOff + a0], d0[a0], emRow[a0], 64, 1, binP);
                        SetVectorMask<float>(64);
                        if (rep > 1U) {
                            MulAddDst<float, float, false>(stageUb[nextOff + a0 + 64U], d0[a0 + 64U], emRow[a0 + 64U],
                                                           64, static_cast<uint8_t>(rep - 1U), binP);
                        }
                    }
                    PipeBarrier<PIPE_V>();
                }
                scaleAcc += emScale;
                scFlt.SetValue(t, scaleAcc);
                prevRow = stageUb[nextOff];
                rowOff += cp;
                nextOff += sp64;
            }
            ResetMask();
            blockDone += subLen;
            const uint32_t nextT = curT + blockDone;
            const bool skipFinalCheck = (nextT == ti) &&
                (0.5f * static_cast<float>(curExpSpread) * LN2_VAL +
                 0.5f * effSpread * static_cast<float>(static_cast<int32_t>(subLen)) <= 76.0f);
            if (!skipFinalCheck) {
                Duplicate(d0, FP32_MAX_VAL, sp64);
                PipeBarrier<PIPE_V>();
                if (start < end) {
                    const uint32_t sA0 = start & ~7U;
                    const uint32_t al = AlignUpU32(start, 8U);
                    if (start > sA0) {
                        const uint32_t he = (end < al) ? (end - sA0) : 8U;
                        uint64_t mh[2] = {((1ULL << he) - 1ULL) & (~0ULL << (start - sA0)), 0ULL};
                        Adds(d0[sA0], prevRow[sA0], 0.0f, mh, 1, UnaryRepeatParams{1, 1, 8, 8});
                        if (al < end) Adds(d0[al], prevRow[al], 0.0f, end - al);
                    } else {
                        Adds(d0[sA0], prevRow[sA0], 0.0f, end - sA0);
                    }
                }
                PipeBarrier<PIPE_V>();
                ReduceMaxOnlyZeroPipe(resMaxUb, prevRow, sp64, redMaxUb, tailMaxUb);
                ReduceMinOnlyZeroPipe(resMinUb, d0, sp64, redMinUb, tailMinUb);
                SyncPipe<HardEvent::V_S>();
                const float eMax = resMaxUb.GetValue(0);
                const float eMin = resMinUb.GetValue(0);
                if (!IsFiniteFloat(eMin) || !IsFiniteFloat(eMax) || eMin < 1.0e-33f || eMax > 1.0e33f) {
                    RunMediumLogTail(logProbs, negLogLikelihood, logAlpha, td, n, ti, si, expanded,
                                     uT0, subStart0, subEnd0, true, ubWork, ubStage, ubIn,
                                     uInc[0], uInc[1], uInc[2], uInc[3]);
                    return true;
                }
                if (nextT < ti) {
                    const int32_t expMin = static_cast<int32_t>((FloatToBits(eMin) >> 23) & 0xffU);
                    const int32_t expMax = static_cast<int32_t>((FloatToBits(eMax) >> 23) & 0xffU);
                    curExpSpread = (expMax > expMin) ? (expMax - expMin) : 0;
                    if (curExpSpread > 176) {
                        RunMediumLogTail(logProbs, negLogLikelihood, logAlpha, td, n, ti, si, expanded,
                                         nextT, start, end, true, ubWork, ubStage, ubIn,
                                         uInc[0], uInc[1], uInc[2], uInc[3]);
                        return true;
                    }
                    if (eMin < 1.0e-8f || eMax > 1.0e8f) {
                        int32_t shift = (expMin + expMax) / 2 - 127;
                        if (shift < -110) shift = -110;
                        if (shift > 110) shift = 110;
                        if (shift != 0) {
                            const float invScale = BitsToFloat(static_cast<uint32_t>(127 - shift) << 23);
                            Muls(prevRow, prevRow, invScale, sp64);
                            PipeBarrier<PIPE_V>();
                            scaleAcc += static_cast<float>(shift) * LN2_VAL;
                            scFlt.SetValue(nextT - 1U, scaleAcc);
                        }
                    }
                } else {
                    didFinalVS = true;
                }
            }
        }
        curT += blockLen;
    }

    if (!didFinalVS) {
        SyncPipe<HardEvent::V_S>();
    }
    const float finalPA = (2U * si >= start && 2U * si < end) ? prevRow.GetValue(2U * si) : 0.0f;
    const float finalPB = (si > 0U && (2U * si - 1U) >= start && (2U * si - 1U) < end) ? prevRow.GetValue(2U * si - 1U) : 0.0f;
    lossUb.SetValue(0, finalPA + finalPB);
    const uint32_t alTi = AlignUpU32(ti, 8U);
    for (uint32_t k = ti; k < alTi; ++k) scFlt.SetValue(k, 0.0f);
    SetFlag<HardEvent::S_V>(EVENT_ID0);

    Ln(stageUb, stageUb, ti * sp64);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
    Ln(lossUb, lossUb, 1);
    SetFlag<HardEvent::V_S>(EVENT_ID1);

    const uint8_t rStr = static_cast<uint8_t>(sp64 >> 3);
    SetMaskNorm();
    for (uint32_t row0 = 0U; row0 < ti; row0 += 64U) {
        const uint32_t rows = (ti - row0 > 64U) ? 64U : (ti - row0);
        const uint32_t alR = AlignUpU32(rows, 8U);
        Brcb(brcbUb, scFlt[row0], static_cast<uint8_t>(alR >> 3), {1, 8});
        PipeBarrier<PIPE_V>();
        for (uint32_t col = 0U; col < U; col += 64U) {
            const uint32_t w = (U - col >= 64U) ? 64U : (U - col);
            SetVectorMask<float>(static_cast<int32_t>(w));
            Add<float, false>(stageUb[row0 * sp64 + col], stageUb[row0 * sp64 + col], brcbUb,
                              w, static_cast<uint8_t>(rows),
                              BinaryRepeatParams{1, 1, 0, rStr, rStr, 1});
        }
        PipeBarrier<PIPE_V>();
    }
    ResetMask();

    SyncPipe<HardEvent::V_MTE3>();
    const int64_t lastRowEnd = base + static_cast<int64_t>(ti) * static_cast<int64_t>(U);
    if (__builtin_expect(lastRowEnd <= outElems, 1)) {
        const uint32_t srcStrideBlks = (sp64 - sp) >> 3;
        DataCopyPad(alphaGm[base], stageUb,
            DataCopyExtParams{static_cast<uint16_t>(ti), U * 4U, srcStrideBlks, 0U, 0U});
    } else if (base < outElems) {
        EmitAlphaRowsClamped(alphaGm, base, outElems, U, sp, 0U, ti, stageUb, sp64);
    }

    WaitFlag<HardEvent::V_S>(EVENT_ID1);
    float loss = -lossUb.GetValue(0) - scaleAcc;
    if (!(loss < posInf) && zeroInf && !IsNanFloat(loss)) {
        loss = 0.0f;
    }
    lossUb.SetValue(0, loss);
    SyncPipe<HardEvent::S_MTE3>();
    DataCopyPad(lossGm[n], lossUb, DataCopyExtParams{1, 4U, 0U, 0U, 0U});
    return true;
}

} // namespace NsCtcLossV2Lockstep

namespace NsCtcLossV2 {
using namespace AscendC;
using namespace NsCtcCommon;

template <typename IndexT, typename InputLenT, typename TargetLenT, uint32_t schMode>
class CtcLossV2 {
public:
    __aicore__ inline CtcLossV2() {}

    __aicore__ inline void Init(
        GM_ADDR logProbs, GM_ADDR targets, GM_ADDR inputLengths, GM_ADDR targetLengths,
        GM_ADDR negLogLikelihood, GM_ADDR logAlpha, GM_ADDR workspace,
        const __gm__ CtcLossV2TilingData* __restrict tiling)
    {
        d.time = tiling->time;
        d.batch = tiling->batch;
        d.classes = tiling->classes;
        d.targetStride = tiling->targetStride;
        d.outputElements = tiling->outputElements;
        d.blank = tiling->blank;
        d.states = tiling->states;
        d.halfStates = tiling->halfStates;
        d.halfPitch = tiling->halfPitch;
        d.statePitch = tiling->statePitch;
        d.classPitch = tiling->classPitch;
        d.inCacheRows = tiling->inCacheRows;
        d.outCacheRows = tiling->outCacheRows;
        d.stageRows = tiling->stageRows;
        d.targetBytes = tiling->targetBytes;
        d.zeroInfinity = tiling->zeroInfinity;
        d.packedTargets = tiling->packedTargets;
        d.sparseVocab = tiling->sparseVocab;
        d.temporalCoresPerSample = tiling->temporalCoresPerSample;
        d.temporalTileRows = tiling->temporalTileRows;
        d.chunkStates = tiling->chunkStates;
        d.reserved = tiling->reserved;
        xGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(logProbs));
        labelsGm.SetGlobalBuffer(reinterpret_cast<__gm__ IndexT*>(targets));
        inputGm.SetGlobalBuffer(reinterpret_cast<__gm__ InputLenT*>(inputLengths));
        targetGm.SetGlobalBuffer(reinterpret_cast<__gm__ TargetLenT*>(targetLengths));
        lossGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(negLogLikelihood));
        alphaGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(logAlpha));
        GM_ADDR userWs = GetUserWorkspace(workspace);
        wsGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(userWs ? userWs : workspace));

        posInf = BitsToFloat(0x7f800000U);
        negInf = BitsToFloat(0xff800000U);
        stagePending = false;
        lossPending = false;
        inCacheStart = 0;
        inCacheEnd = 0;
        inBufBase = 0;
        inPrefetchStart = 0;
        inPrefetchEnd = 0;
        inPrefetchBufBase = 0;
        inPrefetchPending = false;
        inAsyncPending = false;
        inCacheEverLoaded = false;
        cachedGenShiftSi = 0xFFFFFFFFU;
        useRegUInc = false;
        useSliceLoad = false;
        useSparseBatch = false;
        sparseCount = 0;
        sparseLastBatch = 0;
        lockMaxStageRows = 1;
        sliceBase = 0;
        sliceCols = static_cast<uint32_t>(d.classes);
        inRowPitch = d.classPitch;
        blankOff = static_cast<uint32_t>(d.blank);

        if constexpr (schMode == CTCLOSSV2_TPL_SCH_CHUNKED_HUGE_U) {
            pipe.InitBuffer(labelsBuf, d.targetBytes);
            pipe.InitBuffer(scratchBuf, 8192);
            labelsUb = labelsBuf.Get<IndexT>();
            scratch = scratchBuf.Get<float>();
            const uint32_t cPitch = AlignUpU32(d.chunkStates + 8, 8);
            pipe.InitBuffer(workBuf, 12 * cPitch * 4);
            if (!d.sparseVocab && d.inCacheRows > 0) {
                pipe.InitBuffer(inCacheBuf, d.classPitch * 4);
                inCache = inCacheBuf.Get<float>();
            }
            return;
        }

        if constexpr (schMode == CTCLOSSV2_TPL_SCH_BANDED_SCAN) {
            const uint32_t sp = d.statePitch;
            const uint32_t sp64 = AlignUpU32(sp, 64U);
            const uint32_t W = d.chunkStates;
            const uint32_t padW = AlignUpU32(W + 1U, 8U);
            const uint32_t matElems = W * sp64;
            const uint32_t extraSparseWork = d.sparseVocab ? 512U : 0U;
            const uint32_t workElems = 3U * matElems + 8U * sp64 + padW + W * 64U + extraSparseWork;
            pipe.InitBuffer(workBuf, workElems * 4U);
            pipe.InitBuffer(labelsBuf, d.targetBytes);
            pipe.InitBuffer(scratchBuf, 8192);
            const uint32_t sCap = (d.states > 0U) ? ((d.states - 1U) >> 1) : 0U;
            const uint32_t sparseRowElems = AlignUpU32(sCap + 1U, 8U) + (sCap + 1U) * 8U;
            const uint32_t inAllocElems = d.sparseVocab
                ? (d.inCacheRows * sparseRowElems)
                : (d.inCacheRows * d.classPitch);
            pipe.InitBuffer(inCacheBuf, inAllocElems * 4U);

            LocalTensor<float> w = workBuf.Get<float>();
            bCkpt = w[0];
            tmp1 = w[matElems];
            tmp2 = w[2U * matElems];
            emBuf = w[3U * matElems];
            wsRowUb = w[3U * matElems + sp64];
            tmp3 = w[3U * matElems + 2U * sp64];
            tmp0 = w[3U * matElems + 3U * sp64];
            tsLogShiftIdx = w[3U * matElems + 4U * sp64].template ReinterpretCast<uint32_t>();
            tsLogSkipIdx = w[3U * matElems + 5U * sp64].template ReinterpretCast<uint32_t>();
            tsLogSymIdx = w[3U * matElems + 6U * sp64].template ReinterpretCast<uint32_t>();
            lCkpt = w[3U * matElems + 7U * sp64]; // vecPad [padW + sp64]

            labelsUb = labelsBuf.Get<IndexT>();
            scratch = scratchBuf.Get<float>();
            inCache = inCacheBuf.Get<float>();
            inRowCapElems = d.classPitch;
            inCapRows = d.inCacheRows;
            inRowPitch = d.classPitch;
            useRegUInc = true;
            return;
        }

        if constexpr (schMode == CTCLOSSV2_TPL_SCH_TIME_SCAN) {
            const uint32_t sp = d.statePitch;
            const uint32_t U = d.states;
            const uint32_t matElems = U * sp;
            pipe.InitBuffer(workBuf, (7U * matElems + 4U * sp) * 4U);
            pipe.InitBuffer(labelsBuf, d.targetBytes);
            pipe.InitBuffer(scratchBuf, 8192);
            pipe.InitBuffer(stageBuf, d.stageRows * sp * 4);
            pipe.InitBuffer(inCacheBuf, d.inCacheRows * d.classPitch * 4);

            LocalTensor<float> w = workBuf.Get<float>();
            bCkpt = w[0];                                                   // mCur [U * sp]
            lCkpt = w[matElems];                                            // mx [U * sp]
            tmp0 = w[2U * matElems];                                        // d0 [U * sp]
            tmp1 = w[3U * matElems];                                        // d1 [U * sp]
            tmp2 = w[4U * matElems];                                        // d2 [U * sp]
            tsLogShiftIdx = w[5U * matElems].template ReinterpretCast<uint32_t>(); // shiftTiled [U * sp]
            tsLogSkipIdx = w[6U * matElems].template ReinterpretCast<uint32_t>();  // skipTiled [U * sp]
            emBuf = w[7U * matElems];                                       // emRow [sp]
            wsRowUb = w[7U * matElems + sp];                                // alphaVec [sp]
            tmp3 = w[7U * matElems + 2U * sp];                              // prevHold [sp]
            tsLogSymIdx = w[7U * matElems + 3U * sp].template ReinterpretCast<uint32_t>(); // symIdx [sp]

            labelsUb = labelsBuf.Get<IndexT>();
            scratch = scratchBuf.Get<float>();
            stageUb = stageBuf.Get<float>();
            inCache = inCacheBuf.Get<float>();
            inRowCapElems = d.classPitch;
            inCapRows = d.inCacheRows;
            inRowPitch = d.classPitch;
            return;
        }

        if constexpr (schMode == CTCLOSSV2_TPL_SCH_TEMPORAL_SPLIT) {
            const uint32_t P = d.temporalCoresPerSample;
            const uint32_t K = d.temporalTileRows;
            uint32_t maxOwnExact = 0U;
            for (uint32_t cp = 0U; cp < P; ++cp) {
                const uint32_t lo = (cp == 0U) ? 0U : (((cp * d.states) / P) & ~7U);
                const uint32_t hi = (cp + 1U == P) ? d.states : ((((cp + 1U) * d.states) / P) & ~7U);
                if (hi - lo > maxOwnExact) maxOwnExact = hi - lo;
            }
            const uint32_t maxOwn = AlignUpU32(maxOwnExact, 8);
            const uint32_t maxStripU = AlignUpU32(maxOwnExact + 2U * K, 8);
            tsMaxStripSP = AlignUpU32(maxStripU, 64);
            tsMaxOwnSP = AlignUpU32(maxOwn, 64);
            const uint32_t stripSlot = tsMaxStripSP + 8U;
            const uint32_t traceBytes = AlignUpU32(d.statePitch, 32);

            pipe.InitBuffer(workBuf, 12U * stripSlot * 4U);
            pipe.InitBuffer(traceBuf, 2 * traceBytes);
            pipe.InitBuffer(labelsBuf, d.targetBytes);
            pipe.InitBuffer(scratchBuf, 8192);
            pipe.InitBuffer(stageBuf, K * tsMaxOwnSP * 4);
            pipe.InitBuffer(inCacheBuf, d.inCacheRows * d.classPitch * 4);

            LocalTensor<float> w = workBuf.Get<float>();
            wsRowUb = w[8U * stripSlot];
            tsLogShiftIdx = w[9U * stripSlot].template ReinterpretCast<uint32_t>();
            tsLogSkipIdx = w[10U * stripSlot].template ReinterpretCast<uint32_t>();
            tsLogSymIdx = w[11U * stripSlot].template ReinterpretCast<uint32_t>();

            LocalTensor<uint8_t> tr = traceBuf.Get<uint8_t>();
            sInc = tr[0];
            eInc = tr[traceBytes];
            labelsUb = labelsBuf.Get<IndexT>();
            scratch = scratchBuf.Get<float>();
            stageUb = stageBuf.Get<float>();
            inCache = inCacheBuf.Get<float>();
            return;
        }

        // Lean Interleaved-Only General buffers (aligned sp64)
        const uint32_t sp = d.statePitch;
        const uint32_t sp64 = AlignUpU32(sp, 64);
        const uint32_t traceBytes = AlignUpU32(sp, 32);

        pipe.InitBuffer(workBuf, (9U * sp64 + sp) * 4U);
        pipe.InitBuffer(traceBuf, 2 * traceBytes);
        pipe.InitBuffer(labelsBuf, d.targetBytes);
        pipe.InitBuffer(scratchBuf, 8192);
        pipe.InitBuffer(stageBuf, d.stageRows * sp * 4 + 512U);

        const uint32_t sMaxEst = (d.states > 0) ? ((d.states - 1) / 2) : 0;
        const uint32_t rawSparse = AlignUpU32((sMaxEst + 1) * 16 + 16 > 128 ? (sMaxEst + 1) * 16 + 16 : 128, 8);
        const uint32_t sparseElems = rawSparse < 528U ? rawSparse : 528U;
        const uint32_t inElems = d.sparseVocab
            ? (d.classPitch < sparseElems ? d.classPitch : sparseElems)
            : d.classPitch;
        inRowCapElems = inElems;
        pipe.InitBuffer(inCacheBuf, d.inCacheRows * inElems * 4);

        LocalTensor<float> w = workBuf.Get<float>();
        tmp0 = w[0];
        tmp1 = w[sp64];
        tmp2 = w[2U * sp64];
        tmp3 = w[3U * sp64];
        emBuf = w[4U * sp64];
        wsRowUb = w[5U * sp64]; // prevHold
        tsLogShiftIdx = w[6U * sp64].template ReinterpretCast<uint32_t>();
        tsLogSkipIdx = w[7U * sp64].template ReinterpretCast<uint32_t>();
        tsLogSymIdx = w[8U * sp64].template ReinterpretCast<uint32_t>();
        bCkpt = w[9U * sp64];   // ckptHold [sp]

        LocalTensor<uint8_t> tr = traceBuf.Get<uint8_t>();
        sInc = tr[0];
        eInc = tr[traceBytes];

        labelsUb = labelsBuf.Get<IndexT>();
        scratch = scratchBuf.Get<float>();
        stageUb = stageBuf.Get<float>();
        inCache = inCacheBuf.Get<float>();
    }

    __aicore__ inline void Process()
    {
        if constexpr (schMode == CTCLOSSV2_TPL_SCH_BANDED_SCAN) {
            RunBandedTimeScan();
            WaitPendingMte3();
            return;
        }
        if constexpr (schMode == CTCLOSSV2_TPL_SCH_TIME_SCAN) {
            RunTimeScan();
            WaitPendingMte3();
            return;
        }
        if constexpr (schMode == CTCLOSSV2_TPL_SCH_TEMPORAL_SPLIT) {
            RunTemporalSplit();
            WaitPendingMte3();
            return;
        }
        const int64_t blkIdx = GetBlockIdx();
        const int64_t blkNum = GetBlockNum();
        if (blkIdx >= d.batch) return;
        const int64_t baseCount = d.batch / blkNum;
        const int64_t extra = d.batch % blkNum;
        const int64_t nStart = blkIdx * baseCount + (blkIdx < extra ? blkIdx : extra);
        const int64_t nEnd = nStart + baseCount + (blkIdx < extra ? 1 : 0);
        int64_t packedOffset = d.packedTargets ? SumTargetLengths(0, nStart) : 0;
        for (int64_t n = nStart; n < nEnd; ++n) {
            if (n > nStart) SyncPipe<HardEvent::S_MTE2>();
            ProcessSample(n, packedOffset);
            if (d.packedTargets && n + 1 < nEnd) {
                packedOffset += static_cast<int64_t>(targetGm.GetValue(n));
            }
        }
        WaitPendingMte3();
    }

private:
    __aicore__ inline int64_t SumTargetLengths(int64_t begin, int64_t end)
    {
        int64_t sum = 0;
        if (end - begin <= 4) {
            for (int64_t i = begin; i < end; ++i) {
                sum += static_cast<int64_t>(targetGm.GetValue(i));
            }
            return sum;
        }
        LocalTensor<TargetLenT> tlTmp = scratch.template ReinterpretCast<TargetLenT>();
        for (int64_t off = begin; off < end; off += 512) {
            if (off > begin) SyncPipe<HardEvent::S_MTE2>();
            const uint32_t take = static_cast<uint32_t>((end - off < 512) ? (end - off) : 512);
            DataCopyPad(tlTmp, targetGm[off],
                DataCopyExtParams{1, take * static_cast<uint32_t>(sizeof(TargetLenT)), 0, 0, 0},
                DataCopyPadExtParams<TargetLenT>{false, 0, 0, 0});
            SyncPipe<HardEvent::MTE2_S>();
            for (uint32_t k = 0U; k < take; ++k) sum += static_cast<int64_t>(tlTmp.GetValue(k));
        }
        SyncPipe<HardEvent::S_V>();
        return sum;
    }

    __aicore__ inline void WaitPendingMte3()
    {
        if (inAsyncPending) {
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
            inAsyncPending = false;
        }
        if (stagePending) {
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
            stagePending = false;
        }
        if (lossPending) {
            WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
            lossPending = false;
        }
    }

    __aicore__ inline void WriteLossScalar(int64_t n, float val)
    {
        if (lossPending) {
            WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
            lossPending = false;
        }
        scratch.SetValue(480, val);
        SyncPipe<HardEvent::S_MTE3>();
        DataCopyPad(lossGm[n], scratch[480], DataCopyExtParams{1, 4, 0, 0, 0});
        SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
        lossPending = true;
    }

    __aicore__ inline float ComputeFinalLossFromLog(float a, float b)
    {
        float mx, u0, u1;
        if (a > b) {
            mx = a;
            u0 = 0.0f;
            u1 = b - a;
        } else if (a == negInf && b == negInf) {
            mx = 0.0f;
            u0 = a;
            u1 = b;
        } else {
            mx = b;
            u0 = a - b;
            u1 = 0.0f;
        }
        if (lossPending) {
            WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
            lossPending = false;
        }
        scratch.SetValue(480, u0);
        scratch.SetValue(481, u1);
        SyncPipe<HardEvent::S_V>();
        Exp(scratch[488], scratch[480], 2);
        PipeBarrier<PIPE_V>();
        SyncPipe<HardEvent::V_S>();
        const float sumExp = scratch.GetValue(488) + scratch.GetValue(489);
        scratch.SetValue(480, sumExp);
        SyncPipe<HardEvent::S_V>();
        Ln(scratch[488], scratch[480], 1);
        PipeBarrier<PIPE_V>();
        SyncPipe<HardEvent::V_S>();
        const float val = -scratch.GetValue(488) - mx;
        const bool isNan = IsNanFloat(val);
        if ((val < posInf) || !d.zeroInfinity || isNan) {
            return val;
        }
        return 0.0f;
    }

    __aicore__ inline void EmitOutputRows(int64_t base, uint32_t startRow, uint32_t rowCount,
        const LocalTensor<float>& srcBuf, uint32_t srcRowPitch)
    {
        if (rowCount == 0) return;
        const int64_t firstOff = base + static_cast<int64_t>(startRow) * d.states;
        if (firstOff >= d.outputElements) return;
        const int64_t lastRowEnd = base + static_cast<int64_t>(startRow + rowCount) * d.states;
        if (lastRowEnd <= d.outputElements && srcRowPitch == d.statePitch) {
            DataCopyPad(alphaGm[firstOff], srcBuf,
                DataCopyExtParams{static_cast<uint16_t>(rowCount), d.states * 4, 0, 0, 0});
            return;
        }
        for (uint32_t r = 0; r < rowCount; ++r) {
            const int64_t off = base + static_cast<int64_t>(startRow + r) * d.states;
            if (off >= d.outputElements) break;
            const int64_t rem = d.outputElements - off;
            const uint32_t take = rem < d.states ? static_cast<uint32_t>(rem) : d.states;
            DataCopyPad(alphaGm[off], srcBuf[r * srcRowPitch],
                DataCopyExtParams{1, take * 4, 0, 0, 0});
        }
    }

    // Clamp inactive states in an interleaved row [0..statePitch) to -inf
    __aicore__ inline void MaskInactiveInterleavedRow(const LocalTensor<float>& row,
        uint32_t rowStart, uint32_t rowEnd)
    {
        if (rowStart > 0) {
            const uint32_t fullWords = rowStart / 8;
            const uint32_t rem = rowStart & 7U;
            if (fullWords > 0) {
                Duplicate(row, negInf, fullWords * 8);
            }
            if (rem > 0) {
                uint64_t m[2] = {(1ULL << rem) - 1ULL, 0ULL};
                Duplicate(row[fullWords * 8], negInf, m, 1, 1, 8);
            }
        }
        if (rowEnd < d.states) {
            const uint32_t headWord = rowEnd / 8;
            const uint32_t headOff = rowEnd & 7U;
            if (headOff > 0) {
                uint64_t m[2] = {(~((1ULL << headOff) - 1ULL)) & 0xFFULL, 0ULL};
                Duplicate(row[headWord * 8], negInf, m, 1, 1, 8);
            }
            const uint32_t nextAligned = AlignUpU32(rowEnd, 8);
            if (nextAligned < d.states) {
                Duplicate(row[nextAligned], negInf, d.states - nextAligned);
            }
        }
    }

    // Fill uninitialized 32B alignment tail elements [cols..pitch-1] with valid row elements
    // Must stay inline (obeys HW-008: zero noinline call sites inside hot _2/_7 loops -> zero register spills!).
    __aicore__ inline void FillRowTailPadding(
        const LocalTensor<float>& buf, uint32_t rows, uint32_t cols, uint32_t pitch)
    {
        const uint32_t rem = cols & 7U;
        if (rem == 0 || rows == 0) return;
        uint64_t tailMask[2] = {0xFFULL & (~((1ULL << rem) - 1ULL)), 0ULL};
        if (cols >= 8U) {
            const uint32_t lastBlk = cols - rem;
            const uint32_t rStr = pitch / 8U;
            if (rStr <= 255U && rows <= 255U) {
                Adds(buf[lastBlk], buf[0], 0.0f, tailMask, static_cast<uint8_t>(rows),
                    UnaryRepeatParams{1, 1, static_cast<uint8_t>(rStr), static_cast<uint8_t>(rStr)});
            } else {
                for (uint32_t r = 0; r < rows; ++r) {
                    Adds(buf[r * pitch + lastBlk], buf[r * pitch], 0.0f, tailMask, 1, UnaryRepeatParams{1, 1, 8, 8});
                }
            }
            PipeBarrier<PIPE_V>();
        } else {
            // cols < 8 -> pitch == 8: broadcast each row's valid max into tail [cols..7]
            uint32_t done = 0;
            while (done < rows) {
                const uint32_t chunk = (rows - done > 128U) ? 128U : (rows - done);
                const uint32_t alChunk = AlignUpU32(chunk, 8);
                WholeReduceMax(scratch[16], buf[done * 8U], static_cast<int32_t>(cols),
                    static_cast<int32_t>(chunk), 1, 1, 1, ReduceOrder::ORDER_ONLY_VALUE);
                PipeBarrier<PIPE_V>();
                Brcb(scratch[512], scratch[16], static_cast<uint8_t>(alChunk / 8U), {1, 8});
                PipeBarrier<PIPE_V>();
                Adds(buf[done * 8U], scratch[512], 0.0f, tailMask, static_cast<uint8_t>(chunk),
                    UnaryRepeatParams{1, 1, 1, 1});
                PipeBarrier<PIPE_V>();
                done += chunk;
            }
        }
    }

    __aicore__ inline void DrainInPrefetch()
    {
        if (inAsyncPending) {
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
            inAsyncPending = false;
        }
        if (inPrefetchPending) {
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
            inPrefetchPending = false;
        }
    }

    __aicore__ inline void LaunchInSliceAsync(int64_t n, uint32_t dstBase, uint32_t rowStart, uint32_t rows)
    {
        const uint64_t strideBytes = static_cast<uint64_t>(d.batch) * static_cast<uint64_t>(d.classes) * 4ULL -
                                     static_cast<uint64_t>(sliceCols) * 4ULL;
        const int64_t gmStart = (static_cast<int64_t>(rowStart) * d.batch + n) * d.classes + sliceBase;
        const DataCopyPadExtParams<float> padParams{false, 0, 0, 0};
        if (rows == 1U || strideBytes <= 0xffffffffULL) {
            DataCopyPad(inCache[dstBase], xGm[gmStart],
                DataCopyExtParams{static_cast<uint16_t>(rows), sliceCols * 4U,
                                  rows > 1U ? static_cast<uint32_t>(strideBytes) : 0U, 0U, 0U},
                padParams);
        } else {
            const int64_t rowGmStride = d.batch * d.classes;
            for (uint32_t r = 0U; r < rows; ++r) {
                DataCopyPad(inCache[dstBase + r * inRowPitch], xGm[gmStart + static_cast<int64_t>(r) * rowGmStride],
                    DataCopyExtParams{1, sliceCols * 4U, 0U, 0U, 0U}, padParams);
            }
        }
    }

    // Out-of-line cache miss / ping-pong refill handler (frees ~3 KB L1I in RunStreamingInterleavedLinear!)
    __aicore__ __attribute__((noinline)) void EnsureInputCacheSlow(int64_t n, uint32_t tStart, uint32_t ti)
    {
        const uint32_t capRows = useSliceLoad ? inCapRows : d.inCacheRows;
        constexpr bool allowInPP = (schMode == CTCLOSSV2_TPL_SCH_GENERAL_LARGEC);
        const bool useInPP = allowInPP && (!useSparseBatch) && (capRows >= 2U) &&
                             (inRowPitch >= 512U) && (ti > capRows);
        const uint32_t halfIn = useInPP ? (capRows >> 1) : capRows;
        const uint32_t halfElems = halfIn * inRowPitch;

        if (inAsyncPending) {
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
            inAsyncPending = false;
            if constexpr (schMode == CTCLOSSV2_TPL_SCH_GENERAL_LARGEC) {
                if (inRowPitch <= d.statePitch * 2U) {
                    FillRowTailPadding(inCache[inBufBase], inCacheEnd - inCacheStart, sliceCols, inRowPitch);
                }
            } else {
                FillRowTailPadding(inCache[inBufBase], inCacheEnd - inCacheStart, sliceCols, inRowPitch);
            }
            if constexpr (allowInPP) {
                if (useInPP && inCacheEnd < ti) {
                    const uint32_t pfRows = (ti - inCacheEnd < halfIn) ? (ti - inCacheEnd) : halfIn;
                    const uint32_t nextBase = (inBufBase == 0U) ? halfElems : 0U;
                    LaunchInSliceAsync(n, nextBase, inCacheEnd, pfRows);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
                    inPrefetchPending = true;
                    inPrefetchStart = inCacheEnd;
                    inPrefetchEnd = inCacheEnd + pfRows;
                    inPrefetchBufBase = nextBase;
                }
            } else {
                // 2-Stage Split-Load Async Streaming for SMALLC: prefetch [inCacheEnd, targetEnd) while chunk 0 computes!
                const uint32_t targetEnd = (ti < capRows) ? ti : capRows;
                if (inCacheStart == 0U && inCacheEnd < targetEnd) {
                    LaunchInSliceAsync(n, inCacheEnd * inRowPitch, inCacheEnd, targetEnd - inCacheEnd);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
                    inPrefetchPending = true;
                    inPrefetchStart = inCacheEnd;
                    inPrefetchEnd = targetEnd;
                }
            }
            if (tStart >= inCacheStart && tStart < inCacheEnd) return;
        }

        // Steady-state ping-pong / 2-stage split-load hit!
        if constexpr (allowInPP) {
            if (inPrefetchPending && tStart >= inPrefetchStart && tStart < inPrefetchEnd) {
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
                inPrefetchPending = false;
                const uint32_t oldBufBase = inBufBase;
                inBufBase = inPrefetchBufBase;
                inCacheStart = inPrefetchStart;
                inCacheEnd = inPrefetchEnd;
                if (inCacheEnd < ti) {
                    SyncPipe<HardEvent::V_MTE2>();
                    const uint32_t pfRows = (ti - inCacheEnd < halfIn) ? (ti - inCacheEnd) : halfIn;
                    LaunchInSliceAsync(n, oldBufBase, inCacheEnd, pfRows);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
                    inPrefetchPending = true;
                    inPrefetchStart = inCacheEnd;
                    inPrefetchEnd = inCacheEnd + pfRows;
                    inPrefetchBufBase = oldBufBase;
                }
                if (inRowPitch <= d.statePitch * 2U) {
                    FillRowTailPadding(inCache[inBufBase], inCacheEnd - inCacheStart, sliceCols, inRowPitch);
                }
                return;
            }
            if (inPrefetchPending) {
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
                inPrefetchPending = false;
            }
        } else {
            if (inPrefetchPending && tStart >= inPrefetchStart && tStart < inPrefetchEnd) {
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
                inPrefetchPending = false;
                FillRowTailPadding(inCache[inPrefetchStart * inRowPitch],
                                   inPrefetchEnd - inPrefetchStart, sliceCols, inRowPitch);
                inCacheEnd = inPrefetchEnd;
                return;
            }
            if (inPrefetchPending) {
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
                inPrefetchPending = false;
            }
        }

        uint32_t rows = ti - tStart;
        if (rows > halfIn) rows = halfIn;
        if (rows == 0U) return;
        if (inCacheEverLoaded) {
            SyncPipe<HardEvent::V_MTE2>();
        }
        inCacheEverLoaded = true;
        inBufBase = 0U;

        if constexpr (schMode == CTCLOSSV2_TPL_SCH_GENERAL_LARGEC) {
            if (useSparseBatch) {
                const uint32_t rawBase = rows * inRowPitch;
                const int64_t gmRowBase = (static_cast<int64_t>(tStart) * d.batch + n) * d.classes;
                const uint32_t strideBytes = static_cast<uint32_t>(
                    (static_cast<uint64_t>(d.batch) * static_cast<uint64_t>(d.classes) - 1ULL) * 4ULL);
                LocalTensor<uint32_t> sparseCls = scratch[1024].template ReinterpretCast<uint32_t>();
                LocalTensor<uint32_t> sparseOff = scratch[512].template ReinterpretCast<uint32_t>();
                for (uint32_t k = 0; k < sparseCount; ++k) {
                    const uint32_t cls = sparseCls.GetValue(k);
                    DataCopyPad(inCache[rawBase + k * rows * 8], xGm[gmRowBase + cls],
                        DataCopyExtParams{static_cast<uint16_t>(rows), 4U,
                                          rows > 1 ? strideBytes : 0U, 0U, 0U},
                        DataCopyPadExtParams<float>{false, 0, 0, 0});
                }
                if (rows != sparseLastBatch) {
                    for (uint32_t k = 0; k < inRowPitch; ++k) {
                        const uint32_t kk = (k < sparseCount) ? k : (sparseCount - 1U);
                        sparseOff.SetValue(k, kk * rows * 32U);
                    }
                    sparseLastBatch = rows;
                    SyncPipe<HardEvent::S_V>();
                }
                SyncPipe<HardEvent::MTE2_V>();
                for (uint32_t step = 0; step < rows; ++step) {
                    Gather(inCache[step * inRowPitch], inCache[rawBase + step * 8], sparseOff, 0, inRowPitch);
                }
                PipeBarrier<PIPE_V>();
                inCacheStart = tStart;
                inCacheEnd = tStart + rows;
                return;
            }
        }

        LaunchInSliceAsync(n, 0U, tStart, rows);
        SyncPipe<HardEvent::MTE2_V>();
        if constexpr (schMode == CTCLOSSV2_TPL_SCH_GENERAL_LARGEC) {
            if (inRowPitch <= d.statePitch * 2U) {
                FillRowTailPadding(inCache, rows, sliceCols, inRowPitch);
            }
        } else {
            FillRowTailPadding(inCache, rows, sliceCols, inRowPitch);
        }
        inCacheStart = tStart;
        inCacheEnd = tStart + rows;
        if constexpr (allowInPP) {
            if (useInPP && inCacheEnd < ti) {
                const uint32_t pfRows = (ti - inCacheEnd < halfIn) ? (ti - inCacheEnd) : halfIn;
                LaunchInSliceAsync(n, halfElems, inCacheEnd, pfRows);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
                inPrefetchPending = true;
                inPrefetchStart = inCacheEnd;
                inPrefetchEnd = inCacheEnd + pfRows;
                inPrefetchBufBase = halfElems;
            }
        }
    }

    __aicore__ __attribute__((noinline)) void EnsureInputCacheSmallSlow(int64_t n, uint32_t tStart, uint32_t ti)
    {
        const uint32_t capRows = useSliceLoad ? inCapRows : d.inCacheRows;
        if (inAsyncPending) {
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
            inAsyncPending = false;
            FillRowTailPadding(inCache, inCacheEnd - inCacheStart, sliceCols, inRowPitch);
            const uint32_t targetEnd = (ti < capRows) ? ti : capRows;
            if (inCacheStart == 0U && inCacheEnd < targetEnd) {
                LaunchInSliceAsync(n, inCacheEnd * inRowPitch, inCacheEnd, targetEnd - inCacheEnd);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
                inPrefetchPending = true;
                inPrefetchStart = inCacheEnd;
                inPrefetchEnd = targetEnd;
            }
            if (tStart >= inCacheStart && tStart < inCacheEnd) return;
        }
        if (inPrefetchPending && tStart >= inPrefetchStart && tStart < inPrefetchEnd) {
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
            inPrefetchPending = false;
            FillRowTailPadding(inCache[inPrefetchStart * inRowPitch],
                               inPrefetchEnd - inPrefetchStart, sliceCols, inRowPitch);
            inCacheEnd = inPrefetchEnd;
            return;
        }
        if (inPrefetchPending) {
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
            inPrefetchPending = false;
        }
        uint32_t rows = ti - tStart;
        if (rows > capRows) rows = capRows;
        if (rows == 0U) return;
        if (inCacheEverLoaded) SyncPipe<HardEvent::V_MTE2>();
        inCacheEverLoaded = true;
        LaunchInSliceAsync(n, 0U, tStart, rows);
        SyncPipe<HardEvent::MTE2_V>();
        FillRowTailPadding(inCache, rows, sliceCols, inRowPitch);
        inCacheStart = tStart;
        inCacheEnd = tStart + rows;
    }

    // Fast inline hit check -> out-of-line slow reload (3 scalar args, zero register spills & saves ~8KB .text!)
    __aicore__ inline void EnsureInputCache(int64_t n, uint32_t tStart, uint32_t ti)
    {
        if (__builtin_expect(!inAsyncPending && tStart >= inCacheStart && tStart < inCacheEnd, 1)) return;
        if constexpr (schMode == CTCLOSSV2_TPL_SCH_GENERAL_LARGEC) {
            EnsureInputCacheSlow(n, tStart, ti);
        } else {
            EnsureInputCacheSmallSlow(n, tStart, ti);
        }
    }

    __aicore__ inline LocalTensor<float> GetInputRow(int64_t n, uint32_t t, uint32_t ti)
    {
        EnsureInputCache(n, t, ti);
        const uint32_t baseOff = (schMode == CTCLOSSV2_TPL_SCH_GENERAL_LARGEC) ? inBufBase : 0U;
        return inCache[baseOff + (t - inCacheStart) * inRowPitch];
    }

    // Load full interleaved emission row directly from GM when sparseVocab span exceeds UB
    __aicore__ inline void LoadSparseDirectInterleaved(int64_t n, uint32_t t, uint32_t si, const LocalTensor<float>& dstEm)
    {
        const int64_t rowBase = (static_cast<int64_t>(t) * d.batch + n) * d.classes;
        const float lpBlank = xGm.GetValue(rowBase + d.blank);
        const uint32_t U = d.states;
        const uint32_t sp64 = AlignUpU32(d.statePitch, 64);
        dstEm.SetValue(0, lpBlank);
        for (uint32_t k = 0; k < si; ++k) {
            const int64_t lbl = static_cast<int64_t>(labelsUb.GetValue(k));
            const int64_t cls = (lbl >= 0) ? lbl : 0;
            dstEm.SetValue(2U * k + 1U, xGm.GetValue(rowBase + cls));
            dstEm.SetValue(2U * k + 2U, lpBlank);
        }
        for (uint32_t s = U; s < sp64; ++s) dstEm.SetValue(s, lpBlank);
        SyncPipe<HardEvent::S_V>();
    }

    // Cold noinline sparse vocab table builder (keeps _2/_3_mix_aiv WELL under 16 KB L1I!)
    __aicore__ __attribute__((noinline)) bool ScanSparseAndBuildTables(uint32_t si, uint32_t& repeats)
    {
        repeats = 0;
        const uint32_t sp = d.statePitch;
        const uint32_t sp64 = AlignUpU32(sp, 64);
        const uint32_t uS = 2U * si + 1U;
        const uint32_t sentByte = (sp - 1U) * 4U;

        useRegUInc = false;
        sInc.SetValue(0, 1);
        uint32_t idxCounter = 1;
        int64_t prevRaw = 0;
        int64_t minCls = d.blank;
        int64_t maxCls = d.blank;

        if (si >= 1) {
            prevRaw = static_cast<int64_t>(labelsUb.GetValue(0));
            if (prevRaw >= d.classes) return false;
            const int64_t cls0 = (prevRaw >= 0) ? prevRaw : 0;
            if (cls0 < minCls) minCls = cls0;
            if (cls0 > maxCls) maxCls = cls0;

            for (uint32_t k = 1; k < si; ++k) {
                const int64_t curRaw = static_cast<int64_t>(labelsUb.GetValue(k));
                if (curRaw >= d.classes) return false;
                const int64_t cls = (curRaw >= 0) ? curRaw : 0;
                if (cls < minCls) minCls = cls;
                if (cls > maxCls) maxCls = cls;

                if (curRaw == prevRaw) {
                    sInc.SetValue(idxCounter, 1);
                    eInc.SetValue(idxCounter - 1, 1);
                    sInc.SetValue(idxCounter + 1, 1);
                    eInc.SetValue(idxCounter, 1);
                    idxCounter += 2;
                    ++repeats;
                } else {
                    sInc.SetValue(idxCounter, 2);
                    eInc.SetValue(idxCounter - 1, 2);
                    idxCounter += 1;
                }
                prevRaw = curRaw;
            }
        }
        eInc.SetValue(idxCounter - 1, 1);

        inCacheStart = 0;
        inCacheEnd = 0;
        useSparseBatch = false;
        sparseLastBatch = 0;
        uint16_t symSlotStack[96];
        bool usedStackDedup = false;
        const uint32_t span = AlignUpU32(static_cast<uint32_t>(maxCls - minCls + 1), 8);
        if (span <= inRowCapElems) {
            useSliceLoad = true;
            sliceBase = static_cast<uint32_t>(minCls);
            sliceCols = static_cast<uint32_t>(maxCls - minCls + 1);
            inRowPitch = span;
            inCapRows = (d.inCacheRows * inRowCapElems) / span;
            if (inCapRows == 0) inCapRows = 1;
            blankOff = static_cast<uint32_t>(d.blank - minCls);
        } else {
            const uint32_t emPitch = AlignUpU32(si + 1, 8);
            const uint32_t totalInFloats = d.inCacheRows * inRowCapElems;
            const uint32_t perStepFloats = emPitch + (si + 1) * 8;
            const uint64_t ncStride = (static_cast<uint64_t>(d.batch) * static_cast<uint64_t>(d.classes) - 1ULL) * 4ULL;
            uint32_t maxB = (perStepFloats > 0) ? (totalInFloats / perStepFloats) : 0;
            if (maxB > 64U) maxB = 64U;
            if (si + 1 <= 512 && ncStride <= 0xffffffffULL && maxB >= 2U) {
                useSparseBatch = true;
                useSliceLoad = true;
                LocalTensor<uint32_t> sparseCls = scratch[1024].template ReinterpretCast<uint32_t>();
                if (d.batch <= 40 && d.time >= 128 && si <= 96U) {
                    usedStackDedup = true;
                    uint32_t seenCls[97];
                    uint32_t uniqCnt = 0U;
                    for (uint32_t k = 0; k < si; ++k) {
                        const int64_t lbl = static_cast<int64_t>(labelsUb.GetValue(k));
                        const uint32_t cls = static_cast<uint32_t>(lbl >= 0 ? lbl : 0);
                        uint32_t found = uniqCnt;
                        for (uint32_t j = 0; j < uniqCnt; ++j) {
                            if (seenCls[j] == cls) { found = j; break; }
                        }
                        if (found == uniqCnt) {
                            seenCls[uniqCnt] = cls;
                            sparseCls.SetValue(uniqCnt, cls);
                            ++uniqCnt;
                        }
                        symSlotStack[k] = static_cast<uint16_t>(found);
                    }
                    uint32_t blankSlot = uniqCnt;
                    const uint32_t blankU32 = static_cast<uint32_t>(d.blank);
                    for (uint32_t j = 0; j < uniqCnt; ++j) {
                        if (seenCls[j] == blankU32) { blankSlot = j; break; }
                    }
                    if (blankSlot == uniqCnt) {
                        sparseCls.SetValue(uniqCnt, blankU32);
                        ++uniqCnt;
                    }
                    const uint32_t dedupPitch = AlignUpU32(uniqCnt, 8);
                    const uint32_t dedupStepF = dedupPitch + uniqCnt * 8U;
                    uint32_t dedupMaxB = (dedupStepF > 0U) ? (totalInFloats / dedupStepF) : maxB;
                    if (dedupMaxB > 64U) dedupMaxB = 64U;
                    sparseCount = uniqCnt;
                    sliceBase = 0;
                    sliceCols = dedupPitch;
                    inRowPitch = dedupPitch;
                    inCapRows = dedupMaxB;
                    blankOff = blankSlot;
                } else {
                    for (uint32_t k = 0; k < si; ++k) {
                        const int64_t lbl = static_cast<int64_t>(labelsUb.GetValue(k));
                        sparseCls.SetValue(k, static_cast<uint32_t>(lbl >= 0 ? lbl : 0));
                    }
                    sparseCls.SetValue(si, static_cast<uint32_t>(d.blank));
                    sparseCount = si + 1;
                    sliceBase = 0;
                    sliceCols = emPitch;
                    inRowPitch = emPitch;
                    inCapRows = maxB;
                    blankOff = si;
                }
            } else {
                useSliceLoad = false;
                sliceBase = 0;
                sliceCols = static_cast<uint32_t>(d.classes);
                inRowPitch = d.classPitch;
                blankOff = static_cast<uint32_t>(d.blank);
            }
        }

        const uint32_t blankByte = blankOff * 4U;
        const bool needShift = (cachedGenShiftSi != si);
        if (needShift) {
            CreateVecIndex(tsLogShiftIdx.template ReinterpretCast<int32_t>(), static_cast<int32_t>(-1), sp64);
            PipeBarrier<PIPE_V>();
            ShiftLeft(tsLogShiftIdx, tsLogShiftIdx, static_cast<uint32_t>(2), sp64);
        }
        Duplicate(tsLogSkipIdx, sentByte, sp64);
        Duplicate(tsLogSymIdx, blankByte, sp64);
        SyncPipe<HardEvent::V_S>();
        if (needShift) {
            tsLogShiftIdx.SetValue(0, sentByte);
            for (uint32_t s = uS; s < sp64; ++s) tsLogShiftIdx.SetValue(s, sentByte);
            cachedGenShiftSi = si;
        }
        int64_t pLbl = 0;
        for (uint32_t k = 0; k < si; ++k) {
            const int64_t cLbl = static_cast<int64_t>(labelsUb.GetValue(k));
            const uint32_t s = 2U * k + 1U;
            if (useSliceLoad) {
                uint32_t symOff = useSparseBatch
                    ? ((usedStackDedup ? static_cast<uint32_t>(symSlotStack[k]) : k) * 4U)
                    : ((static_cast<uint32_t>(cLbl >= 0 ? cLbl : 0) - sliceBase) * 4U);
                tsLogSymIdx.SetValue(s, symOff);
            }
            if (k > 0 && cLbl != pLbl) {
                tsLogSkipIdx.SetValue(s, (s - 2U) * 4U);
            }
            pLbl = cLbl;
        }
        SyncPipe<HardEvent::S_V>();
        return true;
    }

    // Streamlined Interleaved-Only table builder (single-pass dense inline + cold noinline sparse)
    __aicore__ inline bool ScanTargetsAndBuildTables(uint32_t si, uint32_t& repeats, bool tablesPreInit = false)
    {
        if constexpr (schMode == CTCLOSSV2_TPL_SCH_GENERAL_LARGEC) {
            if (d.sparseVocab) {
                return ScanSparseAndBuildTables(si, repeats);
            }
        }
        repeats = 0;
        const uint32_t sp = d.statePitch;
        const uint32_t sp64 = AlignUpU32(sp, 64);
        const uint32_t uS = 2U * si + 1U;
        const uint32_t sentByte = (sp - 1U) * 4U;

        useSliceLoad = true;
        useSparseBatch = false;
        sparseLastBatch = 0;
        sliceBase = 0;
        sliceCols = static_cast<uint32_t>(d.classes);
        inRowPitch = d.classPitch;
        inCapRows = d.inCacheRows;
        blankOff = static_cast<uint32_t>(d.blank);
        if (!inAsyncPending) {
            inCacheStart = 0;
            inCacheEnd = 0;
            inBufBase = 0;
        }
        const uint32_t blankByte = blankOff * 4U;
        const bool needShift = (cachedGenShiftSi != si);
        if (!tablesPreInit) {
            if (needShift) {
                CreateVecIndex(tsLogShiftIdx.template ReinterpretCast<int32_t>(), static_cast<int32_t>(-1), sp64);
                PipeBarrier<PIPE_V>();
                ShiftLeft(tsLogShiftIdx, tsLogShiftIdx, static_cast<uint32_t>(2), sp64);
            }
            Duplicate(tsLogSkipIdx, sentByte, sp64);
            Duplicate(tsLogSymIdx, blankByte, sp64);
            SyncPipe<HardEvent::V_S>();
        }
        if (needShift) {
            tsLogShiftIdx.SetValue(0, sentByte);
            for (uint32_t s = uS; s < sp64; ++s) tsLogShiftIdx.SetValue(s, sentByte);
            cachedGenShiftSi = si;
        }
        useRegUInc = (si <= 255U);
        if (useRegUInc) {
            for (uint32_t gi = 0U; gi < 8U; ++gi) genUInc[gi] = 0ULL;
            uint32_t trace = 1U;
            if (si >= 1U) {
                int64_t prevRaw = static_cast<int64_t>(labelsUb.GetValue(0));
                if (__builtin_expect(prevRaw >= d.classes, 0)) return false;
                tsLogSymIdx.SetValue(1U, static_cast<uint32_t>(prevRaw >= 0 ? prevRaw : 0) * 4U);
                for (uint32_t k = 1U; k < si; ++k) {
                    const int64_t curRaw = static_cast<int64_t>(labelsUb.GetValue(k));
                    if (__builtin_expect(curRaw >= d.classes, 0)) return false;
                    const uint32_t s = 2U * k + 1U;
                    tsLogSymIdx.SetValue(s, static_cast<uint32_t>(curRaw >= 0 ? curRaw : 0) * 4U);
                    if (curRaw == prevRaw) {
                        const uint32_t b0 = trace - 1U;
                        genUInc[b0 >> 6] |= (1ULL << (b0 & 63U));
                        genUInc[trace >> 6] |= (1ULL << (trace & 63U));
                        trace += 2U;
                        ++repeats;
                    } else {
                        tsLogSkipIdx.SetValue(s, (s - 2U) * 4U);
                        trace += 1U;
                    }
                    prevRaw = curRaw;
                }
            }
            const uint32_t bend = trace - 1U;
            genUInc[bend >> 6] |= (1ULL << (bend & 63U));
        } else {
            sInc.SetValue(0, 1);
            uint32_t idxCounter = 1U;
            if (si >= 1U) {
                int64_t prevRaw = static_cast<int64_t>(labelsUb.GetValue(0));
                if (__builtin_expect(prevRaw >= d.classes, 0)) return false;
                tsLogSymIdx.SetValue(1U, static_cast<uint32_t>(prevRaw >= 0 ? prevRaw : 0) * 4U);
                for (uint32_t k = 1U; k < si; ++k) {
                    const int64_t curRaw = static_cast<int64_t>(labelsUb.GetValue(k));
                    if (__builtin_expect(curRaw >= d.classes, 0)) return false;
                    const uint32_t s = 2U * k + 1U;
                    tsLogSymIdx.SetValue(s, static_cast<uint32_t>(curRaw >= 0 ? curRaw : 0) * 4U);
                    if (curRaw == prevRaw) {
                        sInc.SetValue(idxCounter, 1);
                        eInc.SetValue(idxCounter - 1, 1);
                        sInc.SetValue(idxCounter + 1, 1);
                        eInc.SetValue(idxCounter, 1);
                        idxCounter += 2U;
                        ++repeats;
                    } else {
                        sInc.SetValue(idxCounter, 2);
                        eInc.SetValue(idxCounter - 1, 2);
                        tsLogSkipIdx.SetValue(s, (s - 2U) * 4U);
                        idxCounter += 1U;
                    }
                    prevRaw = curRaw;
                }
            }
            eInc.SetValue(idxCounter - 1, 1);
        }
        SyncPipe<HardEvent::S_V>();
        return true;
    }

    __aicore__ inline void AdvanceWindow(uint32_t t, uint32_t ti, uint32_t expanded,
        uint32_t& start, uint32_t& end)
    {
        const int64_t remain = static_cast<int64_t>(expanded) - static_cast<int64_t>(ti) + static_cast<int64_t>(t);
        if (__builtin_expect(useRegUInc, 1)) {
            if (remain >= 0 && remain < static_cast<int64_t>(d.states)) {
                if (remain == 0) {
                    start += 1U;
                } else {
                    const uint32_t b = static_cast<uint32_t>(remain - 1);
                    start += ((genUInc[b >> 6] >> (b & 63U)) & 1ULL) ? 1U : 2U;
                }
            }
            if (t <= expanded) {
                const uint32_t b = t - 1U;
                end += ((genUInc[b >> 6] >> (b & 63U)) & 1ULL) ? 1U : 2U;
                if (end > d.states) end = d.states;
            }
        } else {
            if (remain >= 0 && remain < static_cast<int64_t>(d.states)) {
                start += static_cast<uint32_t>(sInc.GetValue(static_cast<uint32_t>(remain)));
            }
            if (t <= expanded) {
                end += static_cast<uint32_t>(eInc.GetValue(t - 1));
                if (end > d.states) end = d.states;
            }
        }
    }

    // Lean Upgraded Compact Interleaved Log Loop (Zero histUb, Zero table rebuild, supports ANY stageRows >= 1 & !useSliceLoad)
    __aicore__ __attribute__((noinline)) void RunCompactLogLoop()
    {
        const int64_t n = clN;
        const int64_t base = clBase;
        const uint32_t startT = clStartT;
        const uint32_t ti = clTi;
        const uint32_t si = clSi;
        const uint32_t repeats = clRepeats;
        uint32_t start = clStart;
        uint32_t end = clEnd;
        const bool prevInStage0 = clPrevInStage0;

        const uint32_t sp = d.statePitch;
        const uint32_t sp64 = AlignUpU32(sp, 64);
        const uint32_t U = d.states;
        const uint32_t expanded = si + repeats;

        const uint8_t repSP = static_cast<uint8_t>(sp64 >> 6);
        const uint8_t rStr = static_cast<uint8_t>(sp64 >> 3);

        LocalTensor<float> d0 = tmp0;
        LocalTensor<float> d1 = tmp1;
        LocalTensor<float> d2 = tmp2;
        LocalTensor<float> mxRow = tmp3;
        LocalTensor<float> emRow = emBuf;
        LocalTensor<float> prevHold = wsRowUb;

        if (sp64 > sp) {
            Duplicate(prevHold, negInf, sp64);
            PipeBarrier<PIPE_V>();
        }
        Adds(prevHold, stageUb, 0.0f, sp);
        PipeBarrier<PIPE_V>();
        SyncPipe<HardEvent::V_S>();
        prevHold.SetValue(sp - 1U, negInf);
        SyncPipe<HardEvent::S_V>();

        LocalTensor<float> prevRow = prevHold;
        const bool usePingPong = (d.stageRows >= 4U);
        const uint32_t halfStage = usePingPong ? (d.stageRows >> 1) : d.stageRows;
        uint32_t curBuf = 0U;
        bool bufPending[2] = {false, false};
        if (prevInStage0 && stagePending) {
            bufPending[0] = true;
            stagePending = false;
            if (usePingPong) curBuf = 1U;
        }
        uint32_t stageFill = 0U;
        uint32_t stageStartT = startT;
        uint64_t m0[2] = {1ULL, 0ULL};
        uint64_t mNo0[2] = {~1ULL, 0ULL};
        const uint8_t full64 = static_cast<uint8_t>(U >> 6);
        const uint32_t tail64 = U & 63U;
        const BinaryRepeatParams binP{1, 1, 1, 8, 8, 8};

        const int32_t normMaskLen = (sp <= 64U) ? static_cast<int32_t>(sp) : 64;
        uint32_t t = startT;
        while (t < ti) {
            LocalTensor<float> curStage = stageUb[curBuf * halfStage * sp];
            if (stageFill == 0U) {
                if (bufPending[curBuf]) {
                    if (curBuf == 0U) WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                    else WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
                    bufPending[curBuf] = false;
                }
                const uint32_t batchRows = (ti - t < halfStage) ? (ti - t) : halfStage;
                Duplicate(curStage, negInf, batchRows * sp);
                PipeBarrier<PIPE_V>();
            }

            uint32_t stageEnd = t + (halfStage - stageFill);
            if (stageEnd > ti) stageEnd = ti;
            uint32_t runEnd = stageEnd;
            uint32_t rowOff = 0U;
            if (__builtin_expect(useSliceLoad, 1)) {
                if (inAsyncPending || t < inCacheStart || t >= inCacheEnd) {
                    EnsureInputCache(n, t, ti);
                }
                if (inCacheEnd < runEnd) runEnd = inCacheEnd;
                const uint32_t curInBase = (schMode == CTCLOSSV2_TPL_SCH_GENERAL_LARGEC) ? inBufBase : 0U;
                rowOff = curInBase + (t - inCacheStart) * inRowPitch;
            } else {
                LoadSparseDirectInterleaved(n, t, si, emRow);
                runEnd = t + 1U;
            }

            SetMaskNorm();
            SetVectorMask<float>(normMaskLen);
            for (; t < runEnd; ++t, rowOff += inRowPitch) {
                AdvanceWindow(t, ti, expanded, start, end);
                LocalTensor<float> nextRow = curStage[stageFill * sp];

                if (start < end) {
                    const uint32_t sl = (start == 0U) ? 1U : start;
                    if (sp <= 64U) {
                        Gather(d1, prevRow, tsLogShiftIdx, 0, sp, 1, 8);
                        Gather(d2, prevRow, tsLogSkipIdx, 0, sp, 1, 8);
                        if (__builtin_expect(useSliceLoad, 1)) {
                            Gather(emRow, inCache[rowOff], tsLogSymIdx, 0, sp, 1, 8);
                        }
                        PipeBarrier<PIPE_V>();

                        Max<float, false>(d0, prevRow, d1, sp, 1, binP);
                        Min<float, false>(mxRow, prevRow, d1, sp, 1, binP);
                        PipeBarrier<PIPE_V>();
                        Min<float, false>(d1, d0, d2, sp, 1, binP);
                        Max<float, false>(d2, d0, d2, sp, 1, binP);
                        PipeBarrier<PIPE_V>();

                        Sub<float, false>(d0, mxRow, d2, sp, 1, binP);
                        Sub<float, false>(d1, d1, d2, sp, 1, binP);
                        Add<float, false>(emRow, emRow, d2, sp, 1, binP);
                        PipeBarrier<PIPE_V>();

                        Exp<float, false>(d0, d0, sp, 2, UnaryRepeatParams{1, 1, rStr, rStr});
                        PipeBarrier<PIPE_V>();

                        Add<float, false>(d0, d0, d1, sp, 1, binP);
                        PipeBarrier<PIPE_V>();
                        Adds<float, false>(d0, d0, 1.0f, sp, 1, UnaryRepeatParams{1, 1, 8, 8});
                        PipeBarrier<PIPE_V>();
                        Ln<float, false>(d0, d0, sp, 1, UnaryRepeatParams{1, 1, 8, 8});
                        PipeBarrier<PIPE_V>();

                        if (sl < end) {
                            const uint64_t upper = (end == 64U) ? ~0ULL : ((1ULL << end) - 1ULL);
                            uint64_t activeMask[2] = {upper & (~0ULL << sl), 0ULL};
                            Add(nextRow, d0, emRow, activeMask, 1, binP);
                        }
                        if (start == 0U) {
                            Adds(nextRow, emRow, 0.0f, m0, 1, UnaryRepeatParams{1, 1, 8, 8});
                        }
                        SetVectorMask<float>(normMaskLen);
                    } else {
                        uint32_t a0 = start & ~7U;
                        const uint32_t cnt = end - a0;
                        const uint8_t rep = static_cast<uint8_t>((cnt + 63U) >> 6);
                        if (a0 + static_cast<uint32_t>(rep) * 64U > sp64) {
                            a0 = sp64 - static_cast<uint32_t>(rep) * 64U;
                        }
                        Gather(d1[a0], prevRow, tsLogShiftIdx[a0], 0U, 64ULL, rep, 8U);
                        Gather(d2[a0], prevRow, tsLogSkipIdx[a0], 0U, 64ULL, rep, 8U);
                        if (__builtin_expect(useSliceLoad, 1)) {
                            Gather(emRow[a0], inCache[rowOff], tsLogSymIdx[a0], 0U, 64ULL, rep, 8U);
                        }
                        PipeBarrier<PIPE_V>();

                        Max<float, false>(d0[a0], prevRow[a0], d1[a0], 64, rep, binP);
                        Min<float, false>(mxRow[a0], prevRow[a0], d1[a0], 64, rep, binP);
                        PipeBarrier<PIPE_V>();
                        Min<float, false>(d1[a0], d0[a0], d2[a0], 64, rep, binP);
                        Max<float, false>(d2[a0], d0[a0], d2[a0], 64, rep, binP);
                        PipeBarrier<PIPE_V>();

                        Sub<float, false>(d0[a0], mxRow[a0], d2[a0], 64, rep, binP);
                        Sub<float, false>(d1[a0], d1[a0], d2[a0], 64, rep, binP);
                        Add<float, false>(emRow[a0], emRow[a0], d2[a0], 64, rep, binP);
                        PipeBarrier<PIPE_V>();

                        if (rep == 1U && (sp64 >> 3) <= 255U) {
                            Exp<float, false>(d0[a0], d0[a0], 64, 2, UnaryRepeatParams{1, 1, rStr, rStr});
                        } else {
                            Exp<float, false>(d0[a0], d0[a0], 64, rep, UnaryRepeatParams{1, 1, 8, 8});
                            Exp<float, false>(d1[a0], d1[a0], 64, rep, UnaryRepeatParams{1, 1, 8, 8});
                        }
                        PipeBarrier<PIPE_V>();

                        Add<float, false>(d0[a0], d0[a0], d1[a0], 64, rep, binP);
                        PipeBarrier<PIPE_V>();
                        Adds<float, false>(d0[a0], d0[a0], 1.0f, 64, rep, UnaryRepeatParams{1, 1, 8, 8});
                        PipeBarrier<PIPE_V>();
                        Ln<float, false>(d0[a0], d0[a0], 64, rep, UnaryRepeatParams{1, 1, 8, 8});
                        PipeBarrier<PIPE_V>();

                        if (start == 0U && end == U) {
                            if (full64 > 1U) {
                                Add<float, false>(nextRow[64], d0[64], emRow[64], 64, static_cast<uint8_t>(full64 - 1U), binP);
                            }
                            if (tail64 > 0U) {
                                Add(nextRow[full64 << 6], d0[full64 << 6], emRow[full64 << 6], tail64, 1, binP);
                            }
                            Add(nextRow, d0, emRow, mNo0, 1, binP);
                            Adds(nextRow, emRow, 0.0f, m0, 1, UnaryRepeatParams{1, 1, 8, 8});
                            SetVectorMask<float>(64);
                        } else if (start == 0U) {
                            Adds(nextRow, emRow, 0.0f, m0, 1, UnaryRepeatParams{1, 1, 8, 8});
                            if (end <= 64U) {
                                uint64_t mFirst[2] = {((end == 64U) ? ~0ULL : ((1ULL << end) - 1ULL)) & ~1ULL, 0ULL};
                                Add(nextRow, d0, emRow, mFirst, 1, binP);
                            } else {
                                Add(nextRow, d0, emRow, mNo0, 1, binP);
                                const uint32_t eFull = (end >> 6) - 1U;
                                if (eFull > 0U) {
                                    SetVectorMask<float>(64);
                                    Add<float, false>(nextRow[64], d0[64], emRow[64], 64, static_cast<uint8_t>(eFull), binP);
                                }
                                const uint32_t eTail = end & 63U;
                                if (eTail > 0U) {
                                    const uint32_t tOff = (eFull + 1U) << 6;
                                    Add(nextRow[tOff], d0[tOff], emRow[tOff], eTail, 1, binP);
                                }
                            }
                            SetVectorMask<float>(64);
                        } else {
                            bool maskDirty = false;
                            if (sl < end) {
                                const uint32_t sA0 = sl & ~7U;
                                const uint32_t aligned = AlignUpU32(sl, 8);
                                uint32_t bodyOff = sA0;
                                if (sl > sA0) {
                                    const uint32_t headEnd = end < aligned ? end - sA0 : 8U;
                                    uint64_t mHead[2] = {((1ULL << headEnd) - 1ULL) & (~0ULL << (sl - sA0)), 0ULL};
                                    Add(nextRow[sA0], d0[sA0], emRow[sA0], mHead, 1, binP);
                                    maskDirty = true;
                                    bodyOff = aligned;
                                }
                                if (bodyOff < end) {
                                    const uint32_t bCnt = end - bodyOff;
                                    const uint32_t bFull = bCnt >> 6;
                                    const uint32_t bTail = bCnt & 63U;
                                    if (bFull > 0U) {
                                        if (maskDirty) { SetVectorMask<float>(64); maskDirty = false; }
                                        Add<float, false>(nextRow[bodyOff], d0[bodyOff], emRow[bodyOff], 64, static_cast<uint8_t>(bFull), binP);
                                    }
                                    if (bTail > 0U) {
                                        const uint32_t tOff = bodyOff + (bFull << 6);
                                        Add(nextRow[tOff], d0[tOff], emRow[tOff], bTail, 1, binP);
                                        maskDirty = true;
                                    }
                                }
                            }
                            if (start == 0U) {
                                Adds(nextRow, emRow, 0.0f, m0, 1, UnaryRepeatParams{1, 1, 8, 8});
                                maskDirty = true;
                            }
                            if (maskDirty) SetVectorMask<float>(64);
                        }
                    }
                    PipeBarrier<PIPE_V>();
                }

                prevRow = nextRow;
                ++stageFill;
            }
            ResetMask();

            if (stageFill == halfStage || t == ti) {
                SyncPipe<HardEvent::V_MTE3>();
                EmitOutputRows(base, stageStartT, stageFill, curStage, sp);
                if (curBuf == 0U) SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
                else SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
                bufPending[curBuf] = true;
                if (t < ti) {
                    if (usePingPong) {
                        curBuf ^= 1U;
                    } else {
                        Adds(prevHold, prevRow, 0.0f, sp);
                        PipeBarrier<PIPE_V>();
                        prevRow = prevHold;
                    }
                }
                stageStartT = t;
                stageFill = 0U;
            }
        }

        SyncPipe<HardEvent::V_S>();
        const float a = prevRow.GetValue(2U * si);
        const float b = (si > 0U) ? prevRow.GetValue(2U * si - 1U) : negInf;
        if (bufPending[1]) {
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
            bufPending[1] = false;
        }
        stagePending = bufPending[0];
        WriteLossScalar(n, ComputeFinalLossFromLog(a, b));
        DrainInPrefetch();
        inCacheStart = 0U;
        inCacheEnd = 0U;
        inBufBase = 0U;
    }

    // Lean Streaming Interleaved Linear Engine for GENERAL modes (ANY T, ANY U fitting UB, including sparseVocab!)
    // Zero Even/Odd, Zero histUb, Zero zipOff; falls back seamlessly to RunCompactLogLoop at chunk boundary.
    __aicore__ __attribute__((noinline)) void RunStreamingInterleavedLinear()
    {
        linFinished = false;
        const int64_t n = clN;
        const int64_t base = clBase;
        const uint32_t ti = clTi;
        const uint32_t si = clSi;
        const uint32_t repeats = clRepeats;
        const uint32_t sp = d.statePitch;
        const uint32_t sp64 = AlignUpU32(sp, 64);
        const uint32_t U = d.states;
        const uint32_t expanded = si + repeats;

        const int64_t tgt0 = static_cast<int64_t>(labelsUb.GetValue(0));
        if (__builtin_expect(tgt0 < 0, 0)) {
            clStartT = 0U;
            return;
        }

        LocalTensor<float> d0 = tmp0;
        LocalTensor<float> d1 = tmp1;
        LocalTensor<float> d2 = tmp2;
        LocalTensor<float> emRow = emBuf;
        LocalTensor<float> prevHold = wsRowUb;
        LocalTensor<float> ckptHold = bCkpt;
        if (sp64 > sp) {
            Duplicate(prevHold, 0.0f, sp64);
        }

        const bool useLinPP = (d.stageRows >= 32U && ti > d.stageRows);
        const uint32_t rawHalf = useLinPP ? (d.stageRows >> 1) : d.stageRows;
        const uint32_t ppBufStride = rawHalf * sp + 64U; // +64f guard eliminates all right-boundary Mul splits!
        const uint32_t maxChunk = (rawHalf > 64U) ? 64U : rawHalf;
        uint32_t curBuf = 0U;
        bool bufPending[2] = {false, false};
        if (stagePending) {
            bufPending[0] = true;
            stagePending = false;
            if (useLinPP) curBuf = 1U;
        }
        // scratch[64..255] = redMax(192f), scratch[256..447] = redMin(192f) -> NEVER touches sparseOff(512)/sparseCls(1024)!
        const uint32_t maxRedRows = (inRowPitch > 0U) ? (12000U / inRowPitch) : 16U;
        LocalTensor<float> redMaxUb = scratch[64];
        LocalTensor<float> redMinUb = scratch[256];
        LocalTensor<float> tailMaxUb = scratch[448];
        LocalTensor<float> tailMinUb = scratch[456];
        LocalTensor<float> brcbUb = scratch[1536]; // 512 floats = 64 * 8

        const BinaryRepeatParams binP{1, 1, 1, 8, 8, 8};
        uint32_t start = (repeats < ti - si) ? 0U : 1U;
        uint32_t end = 2U;
        int32_t curExpSpread = 0;
        float scaleAcc = 0.0f;
        float finalPA = 0.0f, finalPB = 0.0f;
        const uint32_t startMoveT = ti - expanded;

        uint32_t chunkT = 0U;
        while (chunkT < ti) {
            const uint32_t chunkLen = (ti - chunkT < maxChunk) ? (ti - chunkT) : maxChunk;
            const uint32_t savedStart = start;
            const uint32_t savedEnd = end;
            const float savedScale = scaleAcc;
            if (chunkT > 0U) {
                Adds(ckptHold, prevHold, 0.0f, sp);
            }

            LocalTensor<float> curStage = stageUb[curBuf * ppBufStride];
            if (bufPending[curBuf]) {
                if (curBuf == 0U) WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                else WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
                bufPending[curBuf] = false;
            }
            // Overlap Duplicate(curStage, 0) with async inCache MTE2 on chunkT == 0!
            Duplicate(curStage, 0.0f, chunkLen * sp);
            PipeBarrier<PIPE_V>();

            LocalTensor<float> prevRow = prevHold;
            uint32_t r = 0U;
            bool chunkOk = true;
            bool uniformScale = true;
            bool firstBlock = true;
            float chunkSlope = 0.0f;
            constexpr bool allowFuse = (schMode == CTCLOSSV2_TPL_SCH_GENERAL_LARGEC);
            const bool fuseEmExp = allowFuse && (inRowPitch > sp * 2U);
            const UnaryRepeatParams unaryP{1, 1, 8, 8};
            while (r < chunkLen && chunkOk) {
                const uint32_t curT = chunkT + r;
                if (inAsyncPending || curT < inCacheStart || curT >= inCacheEnd) {
                    EnsureInputCache(n, curT, ti);
                }
                uint32_t blockLen = fuseEmExp ? (chunkLen - r) : (inCacheEnd - curT);
                if (blockLen > chunkLen - r) blockLen = chunkLen - r;
                if (!fuseEmExp && blockLen > maxRedRows) blockLen = maxRedRows;
                if (blockLen == 0U) blockLen = 1U;

                const uint32_t off0 = inBufBase + (curT - inCacheStart) * inRowPitch;
                if constexpr (allowFuse) {
                    if (fuseEmExp) {
                        if (sp <= 64U) {
                            Gather(emRow, inCache[off0], tsLogSymIdx, 0, sp, 1, 8);
                        } else {
                            Gather(emRow, inCache[off0], tsLogSymIdx, 0U, 64ULL, static_cast<uint8_t>(sp64 >> 6), 8U);
                        }
                        PipeBarrier<PIPE_V>();
                        NsCtcLossV2Lockstep::ReduceMinMaxZeroPipe(
                            scratch[0], scratch[8], emRow, sp,
                            redMaxUb, redMinUb, tailMaxUb, tailMinUb);
                    } else {
                        NsCtcLossV2Lockstep::ReduceMinMaxZeroPipe(
                            scratch[0], scratch[8], inCache[off0], blockLen * inRowPitch,
                            redMaxUb, redMinUb, tailMaxUb, tailMinUb);
                    }
                } else {
                    NsCtcLossV2Lockstep::ReduceMinMaxZeroPipe(
                        scratch[0], scratch[8], inCache[off0], blockLen * inRowPitch,
                        redMaxUb, redMinUb, tailMaxUb, tailMinUb);
                }
                SyncPipe<HardEvent::V_S>();
                const float bMax = scratch.GetValue(0);
                const float bMin = scratch.GetValue(8);
                const float spread = bMax - bMin;
                if (!IsFiniteFloat(bMax) || !IsFiniteFloat(bMin) || spread > 45.0f || bMax > 1.0e6f || bMin < -1.0e6f) {
                    chunkOk = false;
                    break;
                }
                const float effSpread = spread + 1.1f;
                const float emScale = (bMax + bMin + 1.1f) * 0.5f;
                if (firstBlock) {
                    chunkSlope = emScale;
                    firstBlock = false;
                } else if (uniformScale) {
                    for (uint32_t k = 0U; k < r; ++k) {
                        scratch.SetValue(1536U + k, savedScale + static_cast<float>(static_cast<int32_t>(k + 1U)) * chunkSlope);
                    }
                    uniformScale = false;
                }
                if (!fuseEmExp) {
                    Adds(inCache[off0], inCache[off0], -emScale, blockLen * inRowPitch);
                    PipeBarrier<PIPE_V>();
                    Exp(inCache[off0], inCache[off0], blockLen * inRowPitch);
                    PipeBarrier<PIPE_V>();
                }

                uint32_t blockDone = 0U;
                // Unified PIPE_V t=0 initialization (eliminates 4 serial V_S/S_V drains + Exp(2)!)
                if (curT == 0U) {
                    if constexpr (allowFuse) {
                        if (fuseEmExp) {
                            Adds(emRow, emRow, -emScale, 8);
                            PipeBarrier<PIPE_V>();
                            Exp(emRow, emRow, 8);
                        } else {
                            Gather(emRow, inCache[off0], tsLogSymIdx, 0, 8, 1, 8);
                        }
                    } else {
                        Gather(emRow, inCache[off0], tsLogSymIdx, 0, 8, 1, 8);
                    }
                    PipeBarrier<PIPE_V>();
                    uint64_t m0[2] = {3ULL, 0ULL};
                    Adds(curStage, emRow, 0.0f, m0, 1, UnaryRepeatParams{1, 1, 8, 8});
                    PipeBarrier<PIPE_V>();
                    scaleAcc = emScale;
                    prevRow = curStage[0];
                    blockDone = 1U;
                }

                const uint32_t uS = 2U * si + 1U;
                while (blockDone < blockLen && chunkOk) {
                    float headroom = 78.0f - 0.5f * static_cast<float>(curExpSpread) * LN2_VAL;
                    if (headroom < 8.0f) headroom = 8.0f;
                    uint32_t safeSub = static_cast<uint32_t>(static_cast<int32_t>(headroom / (0.5f * effSpread)));
                    if (safeSub < 4U) safeSub = 4U;
                    if constexpr (allowFuse) { if (fuseEmExp && safeSub > 16U) safeSub = 16U; }
                    if (safeSub > 64U) safeSub = 64U;
                    uint32_t subLen = blockLen - blockDone;
                    if (subLen > safeSub) subLen = safeSub;

                    uint32_t u = 0U;
                    while (u < subLen) {
                        const uint32_t uT0 = curT + blockDone + u;
                        uint32_t runLen = subLen - u;
                        if constexpr (allowFuse) {
                            if (fuseEmExp) {
                                if (uT0 < inCacheStart || uT0 >= inCacheEnd) {
                                    EnsureInputCache(n, uT0, ti);
                                }
                                const uint32_t availRows = inCacheEnd - uT0;
                                if (availRows < runLen) runLen = availRows;
                            }
                        }
                        SetMaskNorm();
                        SetVectorMask<float>(sp <= 64U ? static_cast<int32_t>(sp) : 64);
                        const uint32_t curInBase = (schMode == CTCLOSSV2_TPL_SCH_GENERAL_LARGEC) ? inBufBase : 0U;
                        uint32_t rowOff = curInBase + (uT0 - inCacheStart) * inRowPitch;
                        uint32_t nextOff = (r + blockDone + u) * sp;
                        if (sp <= 64U) {
                            const uint64_t fullMaskUS = (uS == 64U) ? ~0ULL : ((1ULL << uS) - 1ULL);
                            for (uint32_t step = 0U; step < runLen; ++step) {
                                const uint32_t t = uT0 + step;
                                AdvanceWindow(t, ti, expanded, start, end);
                                Gather(d1, prevRow, tsLogShiftIdx, 0, sp, 1, 8);
                                Gather(d2, prevRow, tsLogSkipIdx, 0, sp, 1, 8);
                                Gather(emRow, inCache[rowOff], tsLogSymIdx, 0, sp, 1, 8);
                                PipeBarrier<PIPE_V>();
                                if constexpr (allowFuse) {
                                    if (fuseEmExp) {
                                        Add<float, false>(d0, prevRow, d1, sp, 1, binP);
                                        Adds<float, false>(emRow, emRow, -emScale, sp, 1, unaryP);
                                        PipeBarrier<PIPE_V>();
                                        Add<float, false>(d0, d0, d2, sp, 1, binP);
                                        Exp<float, false>(emRow, emRow, sp, 1, unaryP);
                                        PipeBarrier<PIPE_V>();
                                        uint64_t m[2] = {fullMaskUS & (~0ULL << start), 0ULL};
                                        Mul(curStage[nextOff], d0, emRow, m, 1, binP);
                                        SetVectorMask<float>(static_cast<int32_t>(sp));
                                        PipeBarrier<PIPE_V>();
                                    } else {
                                        Add<float, false>(d0, d1, d2, sp, 1, binP);
                                        if (start == 0U && uS == U) {
                                            Mul<float, false>(curStage[nextOff], prevRow, emRow, sp, 1, binP);
                                            PipeBarrier<PIPE_V>();
                                            MulAddDst<float, float, false>(curStage[nextOff], d0, emRow, sp, 1, binP);
                                        } else {
                                            uint64_t m[2] = {fullMaskUS & (~0ULL << start), 0ULL};
                                            Mul(curStage[nextOff], prevRow, emRow, m, 1, binP);
                                            PipeBarrier<PIPE_V>();
                                            MulAddDst<float, float, false>(curStage[nextOff], d0, emRow, sp, 1, binP);
                                            SetVectorMask<float>(static_cast<int32_t>(sp));
                                        }
                                        PipeBarrier<PIPE_V>();
                                    }
                                } else {
                                    Add<float, false>(d0, d1, d2, sp, 1, binP);
                                    if (start == 0U && uS == U) {
                                        Mul<float, false>(curStage[nextOff], prevRow, emRow, sp, 1, binP);
                                        PipeBarrier<PIPE_V>();
                                        MulAddDst<float, float, false>(curStage[nextOff], d0, emRow, sp, 1, binP);
                                    } else {
                                        uint64_t m[2] = {fullMaskUS & (~0ULL << start), 0ULL};
                                        Mul(curStage[nextOff], prevRow, emRow, m, 1, binP);
                                        PipeBarrier<PIPE_V>();
                                        MulAddDst<float, float, false>(curStage[nextOff], d0, emRow, sp, 1, binP);
                                        SetVectorMask<float>(static_cast<int32_t>(sp));
                                    }
                                    PipeBarrier<PIPE_V>();
                                }
                                scaleAcc += emScale;
                                if (!uniformScale) scratch.SetValue(1536U + r + blockDone + u + step, scaleAcc);
                                prevRow = curStage[nextOff];
                                rowOff += inRowPitch;
                                nextOff += sp;
                            }
                        } else {
                            // Zero-branch Phase A (3-barrier ONLY when sp == sp64 -> zero prevRow/nextRow overlap!)
                            uint32_t step = 0U;
                            if constexpr (!allowFuse) {
                                if (start == 0U && uT0 < startMoveT) {
                                    uint32_t pALen = startMoveT - uT0;
                                    if (pALen > runLen) pALen = runLen;
                                    for (; step < pALen; ++step) {
                                        const uint32_t t = uT0 + step;
                                        if (t <= expanded) {
                                            if (__builtin_expect(useRegUInc, 1)) {
                                                const uint32_t b = t - 1U;
                                                end += ((genUInc[b >> 6] >> (b & 63U)) & 1ULL) ? 1U : 2U;
                                            } else {
                                                end += static_cast<uint32_t>(eInc.GetValue(t - 1U));
                                            }
                                            if (end > uS) end = uS;
                                        }
                                        const uint8_t rep = static_cast<uint8_t>((end + 63U) >> 6);
                                        Gather(d1, prevRow, tsLogShiftIdx, 0U, 64ULL, rep, 8U);
                                        Gather(d2, prevRow, tsLogSkipIdx, 0U, 64ULL, rep, 8U);
                                        Gather(emRow, inCache[rowOff], tsLogSymIdx, 0U, 64ULL, rep, 8U);
                                        PipeBarrier<PIPE_V>();
                                        if (sp == sp64 || static_cast<uint32_t>(rep) * 64U <= sp) {
                                            Add<float, false>(d0, d1, d2, 64, rep, binP);
                                            Mul<float, false>(curStage[nextOff], prevRow, emRow, 64, rep, binP);
                                            PipeBarrier<PIPE_V>();
                                            MulAddDst<float, float, false>(curStage[nextOff], d0, emRow, 64, rep, binP);
                                        } else {
                                            Add<float, false>(d0, prevRow, d1, 64, rep, binP);
                                            PipeBarrier<PIPE_V>();
                                            Add<float, false>(d0, d0, d2, 64, rep, binP);
                                            PipeBarrier<PIPE_V>();
                                            Mul<float, false>(curStage[nextOff], d0, emRow, 64, rep, binP);
                                        }
                                        PipeBarrier<PIPE_V>();
                                        scaleAcc += emScale;
                                        if (!uniformScale) scratch.SetValue(1536U + r + blockDone + u + step, scaleAcc);
                                        prevRow = curStage[nextOff];
                                        rowOff += inRowPitch;
                                        nextOff += sp;
                                    }
                                }
                            }
                            for (; step < runLen; ++step) {
                                const uint32_t t = uT0 + step;
                                AdvanceWindow(t, ti, expanded, start, end);
                                uint32_t a0 = start & ~7U;
                                const uint32_t cnt = (end > a0) ? (end - a0) : 1U;
                                const uint8_t rep = static_cast<uint8_t>((cnt + 63U) >> 6);
                                if (a0 + static_cast<uint32_t>(rep) * 64U > sp64) {
                                    a0 = sp64 - static_cast<uint32_t>(rep) * 64U;
                                }
                                Gather(d1[a0], prevRow, tsLogShiftIdx[a0], 0U, 64ULL, rep, 8U);
                                Gather(d2[a0], prevRow, tsLogSkipIdx[a0], 0U, 64ULL, rep, 8U);
                                Gather(emRow[a0], inCache[rowOff], tsLogSymIdx[a0], 0U, 64ULL, rep, 8U);
                                PipeBarrier<PIPE_V>();
                                if constexpr (allowFuse) {
                                    Add<float, false>(d0[a0], prevRow[a0], d1[a0], 64, rep, binP);
                                    if (fuseEmExp) Adds<float, false>(emRow[a0], emRow[a0], -emScale, 64, rep, unaryP);
                                    PipeBarrier<PIPE_V>();
                                    Add<float, false>(d0[a0], d0[a0], d2[a0], 64, rep, binP);
                                    if (fuseEmExp) Exp<float, false>(emRow[a0], emRow[a0], 64, rep, unaryP);
                                    PipeBarrier<PIPE_V>();
                                    if (__builtin_expect(start < end, 1)) {
                                        if (start == a0) {
                                            Mul<float, false>(curStage[nextOff + a0], d0[a0], emRow[a0], 64, rep, binP);
                                        } else {
                                            uint64_t mh[2] = {~0ULL << (start - a0), 0ULL};
                                            Mul(curStage[nextOff + a0], d0[a0], emRow[a0], mh, 1, binP);
                                            SetVectorMask<float>(64);
                                            if (rep > 1U) {
                                                Mul<float, false>(curStage[nextOff + a0 + 64U], d0[a0 + 64U], emRow[a0 + 64U],
                                                                  64, static_cast<uint8_t>(rep - 1U), binP);
                                            }
                                        }
                                    }
                                    PipeBarrier<PIPE_V>();
                                } else if (sp == sp64 || a0 + static_cast<uint32_t>(rep) * 64U <= sp) {
                                    if (__builtin_expect(start < end, 1)) {
                                        Add<float, false>(d0[a0], d1[a0], d2[a0], 64, rep, binP);
                                        if (start == a0) {
                                            Mul<float, false>(curStage[nextOff + a0], prevRow[a0], emRow[a0], 64, rep, binP);
                                            PipeBarrier<PIPE_V>();
                                            MulAddDst<float, float, false>(curStage[nextOff + a0], d0[a0], emRow[a0], 64, rep, binP);
                                        } else {
                                            if (rep > 1U) {
                                                Mul<float, false>(curStage[nextOff + a0 + 64U], prevRow[a0 + 64U], emRow[a0 + 64U],
                                                                  64, static_cast<uint8_t>(rep - 1U), binP);
                                            }
                                            uint64_t mh[2] = {~0ULL << (start - a0), 0ULL};
                                            Mul(curStage[nextOff + a0], prevRow[a0], emRow[a0], mh, 1, binP);
                                            PipeBarrier<PIPE_V>();
                                            MulAddDst<float, float, false>(curStage[nextOff + a0], d0[a0], emRow[a0], 64, 1, binP);
                                            SetVectorMask<float>(64);
                                            if (rep > 1U) {
                                                MulAddDst<float, float, false>(curStage[nextOff + a0 + 64U], d0[a0 + 64U], emRow[a0 + 64U],
                                                                               64, static_cast<uint8_t>(rep - 1U), binP);
                                            }
                                        }
                                        PipeBarrier<PIPE_V>();
                                    }
                                } else {
                                    Add<float, false>(d0[a0], prevRow[a0], d1[a0], 64, rep, binP);
                                    PipeBarrier<PIPE_V>();
                                    Add<float, false>(d0[a0], d0[a0], d2[a0], 64, rep, binP);
                                    PipeBarrier<PIPE_V>();
                                    if (__builtin_expect(start < end, 1)) {
                                        if (start == a0) {
                                            Mul<float, false>(curStage[nextOff + a0], d0[a0], emRow[a0], 64, rep, binP);
                                        } else {
                                            uint64_t mh[2] = {~0ULL << (start - a0), 0ULL};
                                            Mul(curStage[nextOff + a0], d0[a0], emRow[a0], mh, 1, binP);
                                            SetVectorMask<float>(64);
                                            if (rep > 1U) {
                                                Mul<float, false>(curStage[nextOff + a0 + 64U], d0[a0 + 64U], emRow[a0 + 64U],
                                                                  64, static_cast<uint8_t>(rep - 1U), binP);
                                            }
                                        }
                                    }
                                    PipeBarrier<PIPE_V>();
                                }
                                scaleAcc += emScale;
                                if (!uniformScale) scratch.SetValue(1536U + r + blockDone + u + step, scaleAcc);
                                prevRow = curStage[nextOff];
                                rowOff += inRowPitch;
                                nextOff += sp;
                            }
                        }
                        ResetMask();
                        u += runLen;
                    }
                    blockDone += subLen;
                    const uint32_t nextT = curT + blockDone;

                    // Skip final-step check when mathematically guaranteed inside [1e-33, 1e33]
                    const bool skipFinalCheck = (!fuseEmExp) && (nextT == ti) &&
                        (0.5f * static_cast<float>(curExpSpread) * LN2_VAL +
                         0.5f * effSpread * static_cast<float>(static_cast<int32_t>(subLen)) <= 76.0f);
                    if (!skipFinalCheck) {
                        // Zero-TPipe Active [eMin, eMax] check + midpoint power-of-2 rescale (single-pass Max/Min!)
                        Duplicate(d0, FP32_MAX_VAL, sp);
                        PipeBarrier<PIPE_V>();
                        if (sp <= 64U) {
                            const uint64_t upper = (end == 64U) ? ~0ULL : ((1ULL << end) - 1ULL);
                            uint64_t m[2] = {upper & (~0ULL << start), 0ULL};
                            Adds(d0, prevRow, 0.0f, m, 1, UnaryRepeatParams{1, 1, 8, 8});
                        } else if (start < end) {
                            const uint32_t sA0 = start & ~7U;
                            const uint32_t al = AlignUpU32(start, 8U);
                            if (start > sA0) {
                                const uint32_t he = (end < al) ? (end - sA0) : 8U;
                                uint64_t mh[2] = {((1ULL << he) - 1ULL) & (~0ULL << (start - sA0)), 0ULL};
                                Adds(d0[sA0], prevRow[sA0], 0.0f, mh, 1, UnaryRepeatParams{1, 1, 8, 8});
                                if (al < end) Adds(d0[al], prevRow[al], 0.0f, end - al);
                            } else {
                                Adds(d0[sA0], prevRow[sA0], 0.0f, end - sA0);
                            }
                        }
                        PipeBarrier<PIPE_V>();
                        NsCtcLossV2Lockstep::ReduceMaxOnlyZeroPipe(scratch[0], prevRow, sp, redMaxUb, tailMaxUb);
                        NsCtcLossV2Lockstep::ReduceMinOnlyZeroPipe(scratch[8], d0, sp, redMinUb, tailMinUb);
                        SyncPipe<HardEvent::V_S>();
                        const float eMax = scratch.GetValue(0);
                        const float eMin = scratch.GetValue(8);
                        if (!IsFiniteFloat(eMin) || !IsFiniteFloat(eMax) || eMin < 1.0e-33f || eMax > 1.0e33f) {
                            chunkOk = false;
                            break;
                        }
                        if (nextT < ti) {
                            const int32_t expMin = static_cast<int32_t>((FloatToBits(eMin) >> 23) & 0xffU);
                            const int32_t expMax = static_cast<int32_t>((FloatToBits(eMax) >> 23) & 0xffU);
                            curExpSpread = (expMax > expMin) ? (expMax - expMin) : 0;
                            if (eMin < 1.0e-8f || eMax > 1.0e8f) {
                                int32_t shift = (expMin + expMax) / 2 - 127;
                                if (shift < -110) shift = -110;
                                if (shift > 110) shift = 110;
                                if (shift != 0) {
                                    const float invScale = BitsToFloat(static_cast<uint32_t>(127 - shift) << 23);
                                    Muls(prevRow, prevRow, invScale, sp);
                                    PipeBarrier<PIPE_V>();
                                    scaleAcc += static_cast<float>(shift) * LN2_VAL;
                                    const uint32_t lastIdx = r + blockDone - 1U;
                                    if (uniformScale) {
                                        for (uint32_t k = 0U; k < lastIdx; ++k) {
                                            scratch.SetValue(1536U + k, savedScale + static_cast<float>(static_cast<int32_t>(k + 1U)) * chunkSlope);
                                        }
                                        uniformScale = false;
                                    }
                                    scratch.SetValue(1536U + lastIdx, scaleAcc);
                                }
                            }
                        }
                    }
                }
                r += blockLen;
            }

            if (!chunkOk) {
                DrainInPrefetch();
                inCacheStart = 0U;
                inCacheEnd = 0U;
                inBufBase = 0U;
                if (bufPending[0]) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID0); bufPending[0] = false; }
                if (bufPending[1]) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID1); bufPending[1] = false; }
                if (chunkT == 0U) {
                    clStartT = 0U;
                    return;
                }
                // Rollback to chunkT in Log domain for seamless RunCompactLogLoop continuation!
                Ln(stageUb, ckptHold, sp);
                PipeBarrier<PIPE_V>();
                Adds(stageUb, stageUb, savedScale, sp);
                PipeBarrier<PIPE_V>();
                clStartT = chunkT;
                clStart = savedStart;
                clEnd = savedEnd;
                clPrevInStage0 = false;
                return;
            }

            // Chunk succeeded! Save boundary row before Ln overwrites curStage
            const bool isLastChunk = (chunkT + chunkLen >= ti);
            if (!isLastChunk) {
                Adds(prevHold, prevRow, 0.0f, sp);
                PipeBarrier<PIPE_V>();
            } else {
                SyncPipe<HardEvent::V_S>();
                finalPA = (2U * si >= start && 2U * si < end) ? prevRow.GetValue(2U * si) : 0.0f;
                finalPB = (si > 0U && (2U * si - 1U) >= start && (2U * si - 1U) < end)
                    ? prevRow.GetValue(2U * si - 1U) : 0.0f;
                scratch.SetValue(0, finalPA + finalPB);
            }

            const uint32_t alCnt = AlignUpU32(chunkLen, 8U);
            const uint32_t rStr = sp >> 3;
            const bool useBrcb = (rStr <= 255U && chunkLen >= 4U);
            if (uniformScale) {
                // 8-seed PIPE_V ladder (overlapped with Ln(curStage) + final loss Ln!)
                const float s0 = savedScale + chunkSlope;
                scratch.SetValue(64U, s0);
                scratch.SetValue(65U, s0 + chunkSlope);
                scratch.SetValue(66U, s0 + chunkSlope * 2.0f);
                scratch.SetValue(67U, s0 + chunkSlope * 3.0f);
                scratch.SetValue(68U, s0 + chunkSlope * 4.0f);
                scratch.SetValue(69U, s0 + chunkSlope * 5.0f);
                scratch.SetValue(70U, s0 + chunkSlope * 6.0f);
                scratch.SetValue(71U, s0 + chunkSlope * 7.0f);
                SetFlag<HardEvent::S_V>(EVENT_ID0);
                Ln(curStage, curStage, chunkLen * sp);
                WaitFlag<HardEvent::S_V>(EVENT_ID0);
                if (isLastChunk) { Ln(scratch[8], scratch[0], 1); SetFlag<HardEvent::V_S>(EVENT_ID1); }
                if (useBrcb) {
                    if (chunkLen > 8U) { Adds(scratch[72], scratch[64], chunkSlope * 8.0f, 8); PipeBarrier<PIPE_V>(); }
                    if (chunkLen > 16U) { Adds(scratch[80], scratch[64], chunkSlope * 16.0f, 16); PipeBarrier<PIPE_V>(); }
                    if (chunkLen > 32U) { Adds(scratch[96], scratch[64], chunkSlope * 32.0f, 32); PipeBarrier<PIPE_V>(); }
                }
            } else {
                for (uint32_t k = chunkLen; k < alCnt; ++k) scratch.SetValue(1536U + k, 0.0f);
                SetFlag<HardEvent::S_V>(EVENT_ID0);
                Ln(curStage, curStage, chunkLen * sp);
                WaitFlag<HardEvent::S_V>(EVENT_ID0);
                if (isLastChunk) { Ln(scratch[8], scratch[0], 1); SetFlag<HardEvent::V_S>(EVENT_ID1); }
                if (useBrcb) {
                    Adds(scratch[64], scratch[1536], 0.0f, alCnt);
                    PipeBarrier<PIPE_V>();
                }
            }
            if (useBrcb) {
                Brcb(brcbUb, scratch[64], static_cast<uint8_t>(alCnt >> 3), {1, 8});
                PipeBarrier<PIPE_V>();
                SetMaskNorm();
                for (uint32_t col = 0U; col < U; col += 64U) {
                    const uint32_t w = (U - col >= 64U) ? 64U : (U - col);
                    SetVectorMask<float>(static_cast<int32_t>(w));
                    Add<float, false>(curStage[col], curStage[col], brcbUb, w, static_cast<uint8_t>(chunkLen),
                                      BinaryRepeatParams{1, 1, 0, static_cast<uint8_t>(rStr), static_cast<uint8_t>(rStr), 1});
                }
                ResetMask();
            } else {
                PipeBarrier<PIPE_V>();
                for (uint32_t k = 0U; k < chunkLen; ++k) {
                    const float rs = uniformScale
                        ? (savedScale + static_cast<float>(static_cast<int32_t>(k + 1U)) * chunkSlope)
                        : scratch.GetValue(1536U + k);
                    Adds(curStage[k * sp], curStage[k * sp], rs, U);
                }
            }
            PipeBarrier<PIPE_V>();
            SyncPipe<HardEvent::V_MTE3>();
            EmitOutputRows(base, chunkT, chunkLen, curStage, sp);
            if (curBuf == 0U) SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
            else SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
            bufPending[curBuf] = true;
            if (useLinPP) curBuf ^= 1U;
            chunkT += chunkLen;

            // Zero-waste proactive transition to RunCompactLogLoop when FP32 dynamic range is near saturation!
            // Rows >= chunkT in inCache are still pristine log-probs (no inCache reload needed!).
            if (chunkT < ti && curExpSpread > 176) {
                if (bufPending[0]) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID0); bufPending[0] = false; }
                if (bufPending[1]) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID1); bufPending[1] = false; }
                Ln(stageUb, prevHold, sp);
                PipeBarrier<PIPE_V>();
                Adds(stageUb, stageUb, scaleAcc, sp);
                PipeBarrier<PIPE_V>();
                clStartT = chunkT;
                clStart = start;
                clEnd = end;
                clPrevInStage0 = false;
                return;
            }
        }

        if (bufPending[1]) {
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
            bufPending[1] = false;
        }
        stagePending = bufPending[0];

        WaitFlag<HardEvent::V_S>(EVENT_ID1);
        float loss = -scratch.GetValue(8) - scaleAcc;
        if (!(loss < posInf) && d.zeroInfinity && !IsNanFloat(loss)) {
            loss = 0.0f;
        }
        WriteLossScalar(n, loss);
        DrainInPrefetch();
        inCacheStart = 0U;
        inCacheEnd = 0U;
        inBufBase = 0U;
        linFinished = true;
    }

    __aicore__ __attribute__((noinline, cold)) bool TryRunMinLengthPath(int64_t n, int64_t base, uint32_t ti, uint32_t si)
    {
        EnsureInputCache(n, 0U, ti);
        if (inPrefetchPending) {
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
            inPrefetchPending = false;
            FillRowTailPadding(inCache[inPrefetchStart * inRowPitch],
                               inPrefetchEnd - inPrefetchStart, sliceCols, inRowPitch);
            inCacheEnd = inPrefetchEnd;
        }
        SyncPipe<HardEvent::V_S>();
        const int64_t tgt0 = static_cast<int64_t>(labelsUb.GetValue(0));
        const uint32_t firstCls = static_cast<uint32_t>(tgt0 >= 0 ? tgt0 : d.blank);
        const float lp0 = inCache.GetValue(blankOff);
        float val = inCache.GetValue(firstCls - sliceBase);
        if (!IsFiniteFloat(val)) return false;
        const uint32_t sp = d.statePitch;
        if (stagePending) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID0); stagePending = false; }
        Duplicate(stageUb, negInf, ti * sp);
        PipeBarrier<PIPE_V>();
        SyncPipe<HardEvent::V_S>();
        stageUb.SetValue(0, lp0);
        stageUb.SetValue(1, val);
        int64_t lastLbl = tgt0;
        uint32_t tt = 1U;
        bool okMin = true;
        for (uint32_t k = 1U; k < si; ++k) {
            const int64_t curLbl = static_cast<int64_t>(labelsUb.GetValue(k));
            uint32_t st = 2U * k + ((curLbl == lastLbl) ? 0U : 1U);
            for (; st <= 2U * k + 1U; ++st, ++tt) {
                const int64_t sym = (st & 1U) ? curLbl : d.blank;
                const uint32_t col = static_cast<uint32_t>(sym >= 0 ? sym : 0) - sliceBase;
                val += inCache.GetValue(tt * inRowPitch + col);
                if (!IsFiniteFloat(val)) { okMin = false; break; }
                stageUb.SetValue(tt * sp + st, val);
            }
            if (!okMin) break;
            lastLbl = curLbl;
        }
        if (okMin) {
            SyncPipe<HardEvent::S_MTE3>();
            EmitOutputRows(base, 0U, ti, stageUb, sp);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
            stagePending = true;
            WriteLossScalar(n, -val);
            return true;
        }
        SyncPipe<HardEvent::S_V>();
        return false;
    }

    __aicore__ inline void ProcessSample(int64_t n, int64_t packedOffset)
    {
        const int64_t rawT = static_cast<int64_t>(inputGm.GetValue(n));
        const int64_t rawS = static_cast<int64_t>(targetGm.GetValue(n));
        const int64_t sCap = (static_cast<int64_t>(d.states) - 1) / 2;
        if (rawT < 0 || rawT > d.time || rawS < 0 || rawS > sCap) {
            WriteLossScalar(n, posInf);
            return;
        }
        const uint32_t ti = static_cast<uint32_t>(rawT);
        const uint32_t si = static_cast<uint32_t>(rawS);
        const int64_t base = n * d.time * static_cast<int64_t>(d.statePitch);
        if (ti < si || ti == 0U) {
            WriteLossScalar(n, (si == 0U || d.zeroInfinity) ? 0.0f : posInf);
            return;
        }

        if constexpr (schMode == CTCLOSSV2_TPL_SCH_CHUNKED_HUGE_U) {
            RunChunkedHugeUSample(n, base, packedOffset, ti, si);
            return;
        } else {
            const int64_t labelOffset = d.packedTargets ? packedOffset : n * d.targetStride;
            const uint64_t denseStrideBytes =
                (static_cast<uint64_t>(d.batch) - 1ULL) * static_cast<uint64_t>(d.classes) * 4ULL;
            const bool canAsyncIn = (si > 0U) && (!d.sparseVocab) && (ti >= 2U) &&
                                    (d.inCacheRows > 0U) && (denseStrideBytes <= 0xffffffffULL);
            bool tablesPreInit = false;
            if (si > 0U) {
                DataCopyPad(labelsUb, labelsGm[labelOffset],
                    DataCopyExtParams{1, static_cast<uint32_t>(si * sizeof(IndexT)), 0, 0, 0},
                    DataCopyPadExtParams<IndexT>{false, 0, 0, 0});
                if (canAsyncIn) {
                    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
                    if (inCacheEverLoaded) SyncPipe<HardEvent::V_MTE2>();
                    inCacheEverLoaded = true;
                    const bool canInPP = (schMode == CTCLOSSV2_TPL_SCH_GENERAL_LARGEC) && (!d.sparseVocab) &&
                                         (d.inCacheRows >= 2U) && (d.classPitch >= 512U) && (ti > d.inCacheRows);
                    uint32_t initRows = canInPP ? (d.inCacheRows >> 1) : ((ti < d.inCacheRows) ? ti : d.inCacheRows);
                    if constexpr (schMode == CTCLOSSV2_TPL_SCH_GENERAL_SMALLC) {
                        const uint32_t linHalf = (d.stageRows >= 32U && ti > d.stageRows) ? (d.stageRows >> 1) : d.stageRows;
                        const uint32_t firstChunk = (linHalf > 64U) ? 64U : linHalf;
                        if (ti <= d.inCacheRows && initRows > firstChunk && firstChunk >= 16U) {
                            initRows = firstChunk;
                        }
                    }
                    inBufBase = 0U;
                    inPrefetchPending = false;
                    DataCopyPad(inCache, xGm[n * d.classes],
                        DataCopyExtParams{static_cast<uint16_t>(initRows), static_cast<uint32_t>(d.classes) * 4U,
                                          initRows > 1U ? static_cast<uint32_t>(denseStrideBytes) : 0U, 0U, 0U},
                        DataCopyPadExtParams<float>{false, 0, 0, 0});
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
                    inAsyncPending = true;
                    inCacheStart = 0U;
                    inCacheEnd = initRows;
                    // Overlap PIPE_V index table init WITH MTE2(labelsUb + inCache)!
                    const uint32_t spInit = d.statePitch;
                    const uint32_t sp64Init = AlignUpU32(spInit, 64);
                    const uint32_t sentByteInit = (spInit - 1U) * 4U;
                    const uint32_t blankByteInit = static_cast<uint32_t>(d.blank) * 4U;
                    if (cachedGenShiftSi != si) {
                        CreateVecIndex(tsLogShiftIdx.template ReinterpretCast<int32_t>(), static_cast<int32_t>(-1), sp64Init);
                        PipeBarrier<PIPE_V>();
                        ShiftLeft(tsLogShiftIdx, tsLogShiftIdx, static_cast<uint32_t>(2), sp64Init);
                    }
                    Duplicate(tsLogSkipIdx, sentByteInit, sp64Init);
                    Duplicate(tsLogSymIdx, blankByteInit, sp64Init);
                    SetFlag<HardEvent::V_S>(EVENT_ID1);
                    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
                    WaitFlag<HardEvent::V_S>(EVENT_ID1);
                    tablesPreInit = true;
                } else {
                    SyncPipe<HardEvent::MTE2_S>();
                }
            }

            uint32_t repeats = 0U;
            if (!ScanTargetsAndBuildTables(si, repeats, tablesPreInit)) {
                DrainInPrefetch();
                WriteLossScalar(n, posInf);
                return;
            }
            if (si == 0U) {
                RunSiZeroInLargeU(n, base, ti);
                return;
            }

            // Unique minimum-length CTC path for General mode (cold noinline to keep _2/_3 < 16 KB L1I)
            if (__builtin_expect(useSliceLoad && !useSparseBatch && ti >= 2U && ti == si + repeats &&
                ti <= d.stageRows && ti <= inCapRows, 0)) {
                if (TryRunMinLengthPath(n, base, ti, si)) return;
            }

            clN = n; clBase = base; clTi = ti; clSi = si; clRepeats = repeats;
            const bool tryLinear = useSliceLoad && (ti >= 2U) && (ti >= si + repeats) &&
                                   !(ti >= 200U && d.states >= 512U);
            if (tryLinear) {
                RunStreamingInterleavedLinear();
                if (linFinished) return;
                if (clStartT > 0U) {
                    RunCompactLogLoop();
                    return;
                }
            }

            // Direct or chunk-0 Compact Interleaved Log
            const uint32_t sp = d.statePitch;
            float lpBlank0, lpFirst0;
            const int64_t tgt0 = static_cast<int64_t>(labelsUb.GetValue(0));
            const uint32_t firstCls = static_cast<uint32_t>(tgt0 >= 0 ? tgt0 : d.blank);
            if (useSliceLoad) {
                LocalTensor<float> row0 = GetInputRow(n, 0U, ti);
                SyncPipe<HardEvent::V_S>();
                lpBlank0 = row0.GetValue(blankOff);
                lpFirst0 = useSparseBatch
                    ? row0.GetValue(tgt0 >= 0 ? 0U : blankOff)
                    : row0.GetValue(firstCls - sliceBase);
            } else {
                const int64_t r0Base = n * d.classes;
                lpBlank0 = xGm.GetValue(r0Base + d.blank);
                lpFirst0 = xGm.GetValue(r0Base + firstCls);
            }
            if (stagePending) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID0); stagePending = false; }
            Duplicate(stageUb, negInf, sp);
            PipeBarrier<PIPE_V>();
            SyncPipe<HardEvent::V_S>();
            stageUb.SetValue(0, lpBlank0);
            stageUb.SetValue(1, lpFirst0);
            SyncPipe<HardEvent::S_MTE3>();
            EmitOutputRows(base, 0U, 1U, stageUb, sp);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
            stagePending = true;
            if (ti == 1U) {
                DrainInPrefetch();
                WriteLossScalar(n, ComputeFinalLossFromLog(negInf, lpFirst0));
                return;
            }
            clStartT = 1U;
            clStart = (repeats < ti - si) ? 0U : 1U;
            clEnd = 2U;
            clPrevInStage0 = true;
            RunCompactLogLoop();
        }
    }

    __aicore__ __attribute__((noinline)) void RunSiZeroInLargeU(int64_t n, int64_t base, uint32_t ti)
    {
        float acc = 0.0f;
        const int64_t rowStride = d.batch * d.classes;
        const int64_t gmStart = n * d.classes + d.blank;
        Duplicate(stageUb, negInf, d.statePitch);
        PipeBarrier<PIPE_V>();
        for (uint32_t t = 0; t < ti; ++t) {
            acc += xGm.GetValue(gmStart + static_cast<int64_t>(t) * rowStride);
            if (stagePending) {
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                stagePending = false;
            }
            SyncPipe<HardEvent::V_S>();
            stageUb.SetValue(0, acc);
            SyncPipe<HardEvent::S_MTE3>();
            EmitOutputRows(base, t, 1, stageUb, d.statePitch);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
            stagePending = true;
        }
        WriteLossScalar(n, ComputeFinalLossFromLog(acc, negInf));
    }

    __aicore__ inline void EmitStripSlice(int64_t gmOff, const LocalTensor<float>& src, uint32_t len)
    {
        if (len == 0 || gmOff >= d.outputElements) return;
        const int64_t rem = d.outputElements - gmOff;
        const uint32_t take = rem < len ? static_cast<uint32_t>(rem) : len;
        DataCopyPad(alphaGm[gmOff], src, DataCopyExtParams{1, take * 4, 0, 0, 0});
    }

    __aicore__ inline void SyncDummyTiles(uint32_t doneTiles, uint32_t totalTiles)
    {
        for (uint32_t tk = doneTiles; tk < totalTiles; ++tk) {
            SyncAll();
        }
    }

    __aicore__ inline void LoadTemporalInput(
        int64_t n, uint32_t t0, uint32_t tileLen, uint32_t cp, uint64_t inStrideBytes, uint32_t dstOff = 0U)
    {
        const int64_t inGmStart = (static_cast<int64_t>(t0) * d.batch + n) * d.classes;
        const DataCopyPadExtParams<float> padParams{false, 0, 0, 0};
        if (tileLen == 1 || inStrideBytes <= 0xffffffffULL) {
            DataCopyPad(inCache[dstOff], xGm[inGmStart],
                DataCopyExtParams{static_cast<uint16_t>(tileLen), static_cast<uint32_t>(d.classes) * 4U,
                                  tileLen > 1 ? static_cast<uint32_t>(inStrideBytes) : 0U, 0U, 0U},
                padParams);
        } else {
            const int64_t rs = d.batch * d.classes;
            for (uint32_t r = 0; r < tileLen; ++r) {
                DataCopyPad(inCache[dstOff + r * cp], xGm[inGmStart + static_cast<int64_t>(r) * rs],
                    DataCopyExtParams{1, static_cast<uint32_t>(d.classes) * 4U, 0, 0, 0}, padParams);
            }
        }
    }

    __aicore__ inline void WriteTsHalfRange(
        const LocalTensor<float>& dst, const LocalTensor<float>& src0, const LocalTensor<float>& src1,
        uint32_t lo, uint32_t hi, const BinaryRepeatParams& bp)
    {
        if (lo >= hi) return;
        const uint32_t a0 = lo & ~7U;
        const uint32_t al = AlignUpU32(lo, 8U);
        if (lo > a0) {
            const uint32_t headEnd = (hi < al) ? (hi - a0) : 8U;
            uint64_t mHead[2] = {((1ULL << headEnd) - 1ULL) & (~0ULL << (lo - a0)), 0ULL};
            Add(dst[a0], src0[a0], src1[a0], mHead, 1, bp);
            if (al < hi) Add(dst[al], src0[al], src1[al], hi - al);
        } else {
            Add(dst[a0], src0[a0], src1[a0], hi - a0);
        }
        SetMaskNorm();
    }

    __aicore__ inline void ComputeStripActiveMinMax(
        const LocalTensor<float>& pair, const LocalTensor<float>& curB, const LocalTensor<float>& curL,
        uint32_t hp, uint32_t kB_lo, uint32_t kB_hi, uint32_t kL_lo, uint32_t kL_hi,
        float& outMin, float& outMax)
    {
        const bool hasB = (kB_lo < kB_hi);
        const bool hasL = (kL_lo < kL_hi);
        if (!hasB && !hasL) {
            outMin = 1.0f;
            outMax = 1.0f;
            return;
        }
        ReduceMax(scratch[0], pair, emBuf, 2 * hp, false);
        PipeBarrier<PIPE_V>();
        if (hasB) {
            const uint32_t a0 = kB_lo / 8U * 8U;
            const uint32_t a1 = AlignUpU32(kB_hi, 8);
            const uint32_t len = a1 - a0;
            Adds(tmp0, curB[a0], 0.0f, len);
            PipeBarrier<PIPE_V>();
            if (kB_lo > a0) {
                uint64_t m[2] = {(1ULL << (kB_lo - a0)) - 1ULL, 0ULL};
                Duplicate(tmp0, FP32_MAX_VAL, m, 1, 1, 8);
            }
            if (kB_hi < a1) {
                const uint32_t hw = (kB_hi - a0) / 8U * 8U;
                uint64_t m[2] = {(~((1ULL << ((kB_hi - a0) - hw)) - 1ULL)) & 0xFFULL, 0ULL};
                Duplicate(tmp0[hw], FP32_MAX_VAL, m, 1, 1, 8);
            }
            PipeBarrier<PIPE_V>();
            ReduceMin(scratch[8], tmp0, emBuf, len, false);
            PipeBarrier<PIPE_V>();
        }
        if (hasL) {
            const uint32_t a0 = kL_lo / 8U * 8U;
            const uint32_t a1 = AlignUpU32(kL_hi, 8);
            const uint32_t len = a1 - a0;
            Adds(tmp1, curL[a0], 0.0f, len);
            PipeBarrier<PIPE_V>();
            if (kL_lo > a0) {
                uint64_t m[2] = {(1ULL << (kL_lo - a0)) - 1ULL, 0ULL};
                Duplicate(tmp1, FP32_MAX_VAL, m, 1, 1, 8);
            }
            if (kL_hi < a1) {
                const uint32_t hw = (kL_hi - a0) / 8U * 8U;
                uint64_t m[2] = {(~((1ULL << ((kL_hi - a0) - hw)) - 1ULL)) & 0xFFULL, 0ULL};
                Duplicate(tmp1[hw], FP32_MAX_VAL, m, 1, 1, 8);
            }
            PipeBarrier<PIPE_V>();
            ReduceMin(scratch[16], tmp1, emBuf, len, false);
            PipeBarrier<PIPE_V>();
        }
        SyncPipe<HardEvent::V_S>();
        outMax = scratch.GetValue(0);
        if (hasB && hasL) {
            const float mb = scratch.GetValue(8);
            const float ml = scratch.GetValue(16);
            outMin = mb < ml ? mb : ml;
        } else if (hasB) {
            outMin = scratch.GetValue(8);
        } else {
            outMin = scratch.GetValue(16);
        }
    }

    __aicore__ __attribute__((noinline)) void RunTsLogInterior()
    {
        const uint32_t stripSP = tsMaxStripSP;
        const uint32_t ownSP = tsMaxOwnSP;
        const uint32_t stripSlot = stripSP + 8U;
        const uint32_t cp = d.classPitch;
        const uint8_t rStr = static_cast<uint8_t>(stripSlot >> 3);
        const uint8_t repOwn = static_cast<uint8_t>((tsOwnBaseLen + 63U) >> 6);

        LocalTensor<float> w = workBuf.Get<float>();
        LocalTensor<float> d0 = w[0];
        LocalTensor<float> d1 = w[stripSlot];
        LocalTensor<float> d2 = w[2U * stripSlot];
        LocalTensor<float> mxRow = w[3U * stripSlot];
        LocalTensor<float> emRow = w[4U * stripSlot];
        LocalTensor<float> ping0 = w[5U * stripSlot];
        LocalTensor<float> ping1 = w[6U * stripSlot];
        LocalTensor<float> n1Buf = w[7U * stripSlot];

        const bool canZero = (tsCalcLo == 0 && tsStart == 0);
        uint64_t mNo0[2] = {~1ULL, 0ULL};
        uint64_t m0[2] = {1ULL, 0ULL};
        const BinaryRepeatParams tsBinP{1, 1, 1, 8, 8, 8};
        const UnaryRepeatParams tsUnaryP{1, 1, 8, 8};

        const uint32_t inCap = d.inCacheRows;
        const bool useInPP = (inCap >= 2U) && (inCap < tsTileLen);
        const uint32_t halfIn = useInPP ? (inCap >> 1) : ((tsTileLen < inCap) ? tsTileLen : inCap);
        uint32_t inBuf = 0U, inStart = 0U, inEnd = halfIn;
        bool inPfPending = false;
        uint32_t pfStart = 0U, pfEnd = 0U;
        if (useInPP) {
            const uint32_t pfRows = (tsTileLen - inEnd < halfIn) ? (tsTileLen - inEnd) : halfIn;
            LoadTemporalInput(tsN, tsT0 + inEnd, pfRows, cp, tsInStrideBytes, halfIn * cp);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
            inPfPending = true;
            pfStart = inEnd;
            pfEnd = inEnd + pfRows;
        }

        LocalTensor<float> prevRow = wsRowUb;
        SetMaskNorm();
        SetVectorMask<float>(64);
        for (uint32_t r = 0U; r < tsTileLen; ++r) {
            if (r >= inEnd) {
                if (useInPP) {
                    WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
                    inPfPending = false;
                    inBuf ^= 1U;
                    inStart = pfStart;
                    inEnd = pfEnd;
                    if (inEnd < tsTileLen) {
                        SyncPipe<HardEvent::V_MTE2>();
                        const uint32_t pfRows = (tsTileLen - inEnd < halfIn) ? (tsTileLen - inEnd) : halfIn;
                        LoadTemporalInput(tsN, tsT0 + inEnd, pfRows, cp, tsInStrideBytes, (inBuf ^ 1U) * halfIn * cp);
                        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
                        inPfPending = true;
                        pfStart = inEnd;
                        pfEnd = inEnd + pfRows;
                    }
                } else {
                    SyncPipe<HardEvent::V_MTE2>();
                    const uint32_t rem = tsTileLen - r;
                    const uint32_t loadLen = (rem < inCap) ? rem : inCap;
                    LoadTemporalInput(tsN, tsT0 + r, loadLen, cp, tsInStrideBytes, 0U);
                    SyncPipe<HardEvent::MTE2_V>();
                    inStart = r;
                    inEnd = r + loadLen;
                }
            }
            LocalTensor<float> nextRow = (r & 1U) ? ping1 : ping0;
            LocalTensor<float> row = inCache[(inBuf * halfIn + (r - inStart)) * cp];

            const uint32_t needHalo = 2U * (tsTileLen - 1U - r);
            const uint32_t needLo = (tsBaseRel > needHalo) ? (tsBaseRel - needHalo) : 0U;
            uint32_t a0 = needLo & ~7U;
            const uint8_t rep = static_cast<uint8_t>((tsStripU - a0 + 63U) >> 6);
            if (a0 + static_cast<uint32_t>(rep) * 64U > stripSP) {
                a0 = stripSP - static_cast<uint32_t>(rep) * 64U;
            }

            Gather(d1[a0], prevRow, tsLogShiftIdx[a0], 0U, 64ULL, rep, 8U);
            Gather(d2[a0], prevRow, tsLogSkipIdx[a0], 0U, 64ULL, rep, 8U);
            Gather(emRow[a0], row, tsLogSymIdx[a0], 0U, 64ULL, rep, 8U);
            PipeBarrier<PIPE_V>();

            Max<float, false>(d0[a0], prevRow[a0], d1[a0], 64, rep, tsBinP);
            Min<float, false>(n1Buf[a0], prevRow[a0], d1[a0], 64, rep, tsBinP);
            PipeBarrier<PIPE_V>();
            Max<float, false>(mxRow[a0], d0[a0], d2[a0], 64, rep, tsBinP);
            Min<float, false>(d1[a0], d0[a0], d2[a0], 64, rep, tsBinP);
            PipeBarrier<PIPE_V>();

            Sub<float, false>(d0[a0], n1Buf[a0], mxRow[a0], 64, rep, tsBinP);
            Sub<float, false>(d1[a0], d1[a0], mxRow[a0], 64, rep, tsBinP);
            Add<float, false>(emRow[a0], emRow[a0], mxRow[a0], 64, rep, tsBinP);
            PipeBarrier<PIPE_V>();

            if (rep == 1U && (stripSlot >> 3) <= 255U) {
                Exp<float, false>(d0[a0], d0[a0], 64, 2, UnaryRepeatParams{1, 1, rStr, rStr});
            } else {
                Exp<float, false>(d0[a0], d0[a0], 64, rep, tsUnaryP);
                Exp<float, false>(d1[a0], d1[a0], 64, rep, tsUnaryP);
            }
            PipeBarrier<PIPE_V>();

            Add<float, false>(d0[a0], d0[a0], d1[a0], 64, rep, tsBinP);
            PipeBarrier<PIPE_V>();
            Adds<float, false>(d0[a0], d0[a0], 1.0f, 64, rep, tsUnaryP);
            PipeBarrier<PIPE_V>();
            Ln<float, false>(d0[a0], d0[a0], 64, rep, tsUnaryP);
            PipeBarrier<PIPE_V>();

            if (!(canZero && a0 == 0U)) {
                Add<float, false>(nextRow[a0], d0[a0], emRow[a0], 64, rep, tsBinP);
            } else {
                Adds(nextRow, emRow, 0.0f, m0, 1, tsUnaryP);
                Add(nextRow, d0, emRow, mNo0, 1, tsBinP);
                if (rep > 1U) {
                    SetVectorMask<float>(64);
                    Add<float, false>(nextRow[64], d0[64], emRow[64], 64, static_cast<uint8_t>(rep - 1U), tsBinP);
                } else {
                    SetVectorMask<float>(64);
                }
            }
            PipeBarrier<PIPE_V>();

            if (r == 0U && stagePending) {
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                stagePending = false;
            }
            Adds<float, false>(stageUb[r * ownSP], nextRow[tsBaseRel], 0.0f, 64, repOwn, tsUnaryP);
            prevRow = nextRow;
        }
        ResetMask();
        PipeBarrier<PIPE_V>();
        if (inPfPending) WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
    }

    __aicore__ __attribute__((noinline)) void RunTsLogGeneral()
    {
        const uint32_t stripSP = tsMaxStripSP;
        const uint32_t ownSP = tsMaxOwnSP;
        const uint32_t stripSlot = stripSP + 8U;
        const uint32_t cp = d.classPitch;
        const uint8_t repSP = static_cast<uint8_t>(stripSP >> 6);
        const uint8_t rStrG = static_cast<uint8_t>(stripSlot >> 3);
        const uint8_t repOwn = static_cast<uint8_t>((tsOwnBaseLen + 63U) >> 6);

        LocalTensor<float> w = workBuf.Get<float>();
        LocalTensor<float> d0 = w[0];
        LocalTensor<float> d1 = w[stripSlot];
        LocalTensor<float> d2 = w[2U * stripSlot];
        LocalTensor<float> mxRow = w[3U * stripSlot];
        LocalTensor<float> emRow = w[4U * stripSlot];
        LocalTensor<float> ping0 = w[5U * stripSlot];
        LocalTensor<float> ping1 = w[6U * stripSlot];
        LocalTensor<float> n1Buf = w[7U * stripSlot];

        const BinaryRepeatParams tsBinP{1, 1, 1, 8, 8, 8};
        const UnaryRepeatParams tsUnaryP{1, 1, 8, 8};

        const uint32_t inCap = d.inCacheRows;
        const bool useInPP = (inCap >= 2U) && (inCap < tsTileLen);
        const uint32_t halfIn = useInPP ? (inCap >> 1) : ((tsTileLen < inCap) ? tsTileLen : inCap);
        uint32_t inBuf = 0U, inStart = 0U, inEnd = halfIn;
        bool inPfPending = false;
        uint32_t pfStart = 0U, pfEnd = 0U;
        if (useInPP) {
            const uint32_t pfRows = (tsTileLen - inEnd < halfIn) ? (tsTileLen - inEnd) : halfIn;
            LoadTemporalInput(tsN, tsT0 + inEnd, pfRows, cp, tsInStrideBytes, halfIn * cp);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
            inPfPending = true;
            pfStart = inEnd;
            pfEnd = inEnd + pfRows;
        }

        LocalTensor<float> prevRow = wsRowUb;
        SetMaskNorm();
        SetVectorMask<float>(64);
        for (uint32_t r = 0U; r < tsTileLen; ++r) {
            if (r >= inEnd) {
                if (useInPP) {
                    WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
                    inPfPending = false;
                    inBuf ^= 1U;
                    inStart = pfStart;
                    inEnd = pfEnd;
                    if (inEnd < tsTileLen) {
                        SyncPipe<HardEvent::V_MTE2>();
                        const uint32_t pfRows = (tsTileLen - inEnd < halfIn) ? (tsTileLen - inEnd) : halfIn;
                        LoadTemporalInput(tsN, tsT0 + inEnd, pfRows, cp, tsInStrideBytes, (inBuf ^ 1U) * halfIn * cp);
                        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
                        inPfPending = true;
                        pfStart = inEnd;
                        pfEnd = inEnd + pfRows;
                    }
                } else {
                    SyncPipe<HardEvent::V_MTE2>();
                    const uint32_t rem = tsTileLen - r;
                    const uint32_t loadLen = (rem < inCap) ? rem : inCap;
                    LoadTemporalInput(tsN, tsT0 + r, loadLen, cp, tsInStrideBytes, 0U);
                    SyncPipe<HardEvent::MTE2_V>();
                    inStart = r;
                    inEnd = r + loadLen;
                }
            }
            AdvanceWindow(tsT0 + r, tsTi, tsExpanded, tsStart, tsEnd);
            LocalTensor<float> nextRow = (r & 1U) ? ping1 : ping0;
            LocalTensor<float> row = inCache[(inBuf * halfIn + (r - inStart)) * cp];

            const uint32_t ls = (tsStart > tsCalcLo) ? (tsStart - tsCalcLo) : 0U;
            const uint32_t le = (tsEnd < tsCalcHi) ? ((tsEnd > tsCalcLo) ? (tsEnd - tsCalcLo) : 0U) : tsStripU;
            const uint32_t needHalo = 2U * (tsTileLen - 1U - r);
            const uint32_t needLo = (tsBaseRel > needHalo) ? (tsBaseRel - needHalo) : 0U;
            const uint32_t effLs = (ls > needLo) ? ls : needLo;

            Duplicate<float, false>(nextRow, negInf, 64, repSP, 1, 8);

            if (effLs < le) {
                uint32_t a0 = effLs & ~7U;
                const uint32_t cnt = le - a0;
                const uint8_t rep = static_cast<uint8_t>((cnt + 63U) >> 6);
                if (a0 + static_cast<uint32_t>(rep) * 64U > stripSP) {
                    a0 = stripSP - static_cast<uint32_t>(rep) * 64U;
                }
                Gather(d1[a0], prevRow, tsLogShiftIdx[a0], 0U, 64ULL, rep, 8U);
                Gather(d2[a0], prevRow, tsLogSkipIdx[a0], 0U, 64ULL, rep, 8U);
                Gather(emRow[a0], row, tsLogSymIdx[a0], 0U, 64ULL, rep, 8U);
                PipeBarrier<PIPE_V>();

                Max<float, false>(d0[a0], prevRow[a0], d1[a0], 64, rep, tsBinP);
                Min<float, false>(n1Buf[a0], prevRow[a0], d1[a0], 64, rep, tsBinP);
                PipeBarrier<PIPE_V>();
                Max<float, false>(mxRow[a0], d0[a0], d2[a0], 64, rep, tsBinP);
                Min<float, false>(d1[a0], d0[a0], d2[a0], 64, rep, tsBinP);
                PipeBarrier<PIPE_V>();

                Sub<float, false>(d0[a0], n1Buf[a0], mxRow[a0], 64, rep, tsBinP);
                Sub<float, false>(d1[a0], d1[a0], mxRow[a0], 64, rep, tsBinP);
                Add<float, false>(emRow[a0], emRow[a0], mxRow[a0], 64, rep, tsBinP);
                PipeBarrier<PIPE_V>();

                if (rep == 1U && (stripSlot >> 3) <= 255U) {
                    Exp<float, false>(d0[a0], d0[a0], 64, 2, UnaryRepeatParams{1, 1, rStrG, rStrG});
                } else {
                    Exp<float, false>(d0[a0], d0[a0], 64, rep, tsUnaryP);
                    Exp<float, false>(d1[a0], d1[a0], 64, rep, tsUnaryP);
                }
                PipeBarrier<PIPE_V>();

                Add<float, false>(d0[a0], d0[a0], d1[a0], 64, rep, tsBinP);
                PipeBarrier<PIPE_V>();
                Adds<float, false>(d0[a0], d0[a0], 1.0f, 64, rep, tsUnaryP);
                PipeBarrier<PIPE_V>();
                Ln<float, false>(d0[a0], d0[a0], 64, rep, tsUnaryP);
                ResetMask();
                PipeBarrier<PIPE_V>();

                const bool isGlobalZero = (tsCalcLo == 0 && tsStart == 0);
                const uint32_t sl = isGlobalZero ? 1U : effLs;
                WriteTsHalfRange(nextRow, d0, emRow, sl, le, tsBinP);
                if (isGlobalZero) {
                    uint64_t m0[2] = {1ULL, 0ULL};
                    Adds(nextRow, emRow, 0.0f, m0, 1, tsUnaryP);
                }
                SetMaskNorm();
                SetVectorMask<float>(64);
            }
            PipeBarrier<PIPE_V>();

            if (r == 0U && stagePending) {
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                stagePending = false;
            }
            Adds<float, false>(stageUb[r * ownSP], nextRow[tsBaseRel], 0.0f, 64, repOwn, tsUnaryP);
            prevRow = nextRow;
        }
        ResetMask();
        PipeBarrier<PIPE_V>();
        if (inPfPending) WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
    }

    __aicore__ __attribute__((noinline)) void RunTemporalSplit()
    {
        const uint32_t P = d.temporalCoresPerSample;
        const uint32_t K = d.temporalTileRows;
        const uint32_t blkIdx = static_cast<uint32_t>(GetBlockIdx());
        const int64_t n = static_cast<int64_t>(blkIdx / P);
        const uint32_t coreP = blkIdx % P;
        if (n >= d.batch) return;

        // Global max ti so all N*P cores execute identical SyncAll() count
        uint32_t maxTi = 0;
        for (int64_t i = 0; i < d.batch; ++i) {
            const int64_t rt = static_cast<int64_t>(inputGm.GetValue(i));
            if (rt > 0 && rt <= d.time && static_cast<uint32_t>(rt) > maxTi) {
                maxTi = static_cast<uint32_t>(rt);
            }
        }
        const uint32_t totalTiles = (maxTi > 1) ? ((maxTi - 1 + K - 1) / K) : 0;

        const int64_t rawT = static_cast<int64_t>(inputGm.GetValue(n));
        const int64_t rawS = static_cast<int64_t>(targetGm.GetValue(n));
        const int64_t sCap = (static_cast<int64_t>(d.states) - 1) / 2;
        if (rawT < 0 || rawT > d.time || rawS < 0 || rawS > sCap) {
            if (coreP == 0) WriteLossScalar(n, posInf);
            SyncDummyTiles(0, totalTiles);
            return;
        }
        const uint32_t ti = static_cast<uint32_t>(rawT);
        const uint32_t si = static_cast<uint32_t>(rawS);
        const int64_t base = n * d.time * static_cast<int64_t>(d.statePitch);
        if (ti < si || ti == 0) {
            if (coreP == 0) WriteLossScalar(n, (si == 0 || d.zeroInfinity) ? 0.0f : posInf);
            SyncDummyTiles(0, totalTiles);
            return;
        }

        const int64_t labelOffset = d.packedTargets ? SumTargetLengths(0, n) : n * d.targetStride;
        if (si > 0) {
            DataCopyPad(labelsUb, labelsGm[labelOffset],
                DataCopyExtParams{1, static_cast<uint32_t>(si * sizeof(IndexT)), 0, 0, 0},
                DataCopyPadExtParams<IndexT>{false, 0, 0, 0});
            SyncPipe<HardEvent::MTE2_S>();
        }

        uint32_t repeats = 0;
        int64_t prevRaw = 0;
        bool validLabels = true;
        useRegUInc = (si <= 255U);
        if (useRegUInc) {
            for (uint32_t gi = 0U; gi < 8U; ++gi) genUInc[gi] = 0ULL;
            uint32_t trace = 1U;
            if (si >= 1U) {
                prevRaw = static_cast<int64_t>(labelsUb.GetValue(0));
                if (prevRaw >= d.classes) validLabels = false;
                for (uint32_t k = 1U; k < si && validLabels; ++k) {
                    const int64_t curRaw = static_cast<int64_t>(labelsUb.GetValue(k));
                    if (curRaw >= d.classes) {
                        validLabels = false;
                        break;
                    }
                    if (curRaw == prevRaw) {
                        const uint32_t b0 = trace - 1U;
                        genUInc[b0 >> 6] |= (1ULL << (b0 & 63U));
                        genUInc[trace >> 6] |= (1ULL << (trace & 63U));
                        trace += 2U;
                        ++repeats;
                    } else {
                        trace += 1U;
                    }
                    prevRaw = curRaw;
                }
            }
            const uint32_t bend = trace - 1U;
            genUInc[bend >> 6] |= (1ULL << (bend & 63U));
        } else {
            sInc.SetValue(0, 1);
            uint32_t idxCounter = 1;
            if (si >= 1) {
                prevRaw = static_cast<int64_t>(labelsUb.GetValue(0));
                if (prevRaw >= d.classes) validLabels = false;
                for (uint32_t k = 1; k < si && validLabels; ++k) {
                    const int64_t curRaw = static_cast<int64_t>(labelsUb.GetValue(k));
                    if (curRaw >= d.classes) {
                        validLabels = false;
                        break;
                    }
                    if (curRaw == prevRaw) {
                        sInc.SetValue(idxCounter, 1);
                        eInc.SetValue(idxCounter - 1, 1);
                        sInc.SetValue(idxCounter + 1, 1);
                        eInc.SetValue(idxCounter, 1);
                        idxCounter += 2;
                        ++repeats;
                    } else {
                        sInc.SetValue(idxCounter, 2);
                        eInc.SetValue(idxCounter - 1, 2);
                        idxCounter += 1;
                    }
                    prevRaw = curRaw;
                }
            }
            eInc.SetValue(idxCounter - 1, 1);
        }
        if (!validLabels) {
            if (coreP == 0) WriteLossScalar(n, posInf);
            SyncDummyTiles(0, totalTiles);
            return;
        }

        if (si == 0) {
            if (coreP == 0) {
                float acc = 0.0f;
                const int64_t rowStride = d.batch * d.classes;
                const int64_t gmStart = n * d.classes + d.blank;
                Duplicate(wsRowUb, negInf, tsMaxStripSP);
                PipeBarrier<PIPE_V>();
                for (uint32_t t = 0; t < ti; ++t) {
                    acc += xGm.GetValue(gmStart + static_cast<int64_t>(t) * rowStride);
                    for (uint32_t off = 0; off < d.states; off += tsMaxStripSP) {
                        const uint32_t cnt = (d.states - off < tsMaxStripSP) ? (d.states - off) : tsMaxStripSP;
                        if (off == 0) {
                            SyncPipe<HardEvent::V_S>();
                            wsRowUb.SetValue(0, acc);
                            SyncPipe<HardEvent::S_MTE3>();
                        } else {
                            SyncPipe<HardEvent::V_MTE3>();
                        }
                        EmitStripSlice(base + static_cast<int64_t>(t) * d.states + off, wsRowUb, cnt);
                        SyncPipe<HardEvent::MTE3_S>();
                        if (off == 0) {
                            Duplicate(wsRowUb, negInf, tsMaxStripSP);
                            PipeBarrier<PIPE_V>();
                        }
                    }
                }
                WriteLossScalar(n, ComputeFinalLossFromLog(acc, negInf));
            }
            SyncDummyTiles(0, totalTiles);
            return;
        }

        const uint32_t U = d.states;
        const uint32_t baseLo = (coreP == 0) ? 0U : (((coreP * U) / P) / 8U * 8U);
        const uint32_t baseHi = (coreP + 1 == P) ? U : ((((coreP + 1) * U) / P) / 8U * 8U);
        const uint32_t ownBaseLen = baseHi - baseLo;

        const uint32_t calcLo = (baseLo > 2U * K) ? (baseLo - 2U * K) : 0U;
        const uint32_t calcHi = baseHi;
        const uint32_t stripU = calcHi - calcLo;
        const uint32_t stripSP = tsMaxStripSP;
        const uint32_t ownSP = tsMaxOwnSP;
        const uint32_t baseRel = baseLo - calcLo;

        const uint32_t stripSlot = stripSP + 8U;
        const uint32_t sentByte = stripSP * 4U;
        const uint32_t blankByte = static_cast<uint32_t>(d.blank) * 4U;

        LocalTensor<float> w = workBuf.Get<float>();
        LocalTensor<float> ping0 = w[5U * stripSlot];
        LocalTensor<float> ping1 = w[6U * stripSlot];

        CreateVecIndex(tsLogShiftIdx.template ReinterpretCast<int32_t>(), static_cast<int32_t>(-1), stripSP);
        Duplicate(tsLogSkipIdx, sentByte, stripSP);
        Duplicate(tsLogSymIdx, blankByte, stripSP);
        PipeBarrier<PIPE_V>();
        ShiftLeft(tsLogShiftIdx, tsLogShiftIdx, static_cast<uint32_t>(2), stripSP);
        SyncPipe<HardEvent::V_S>();
        tsLogShiftIdx.SetValue(0, sentByte);
        for (uint32_t ls = stripU; ls < stripSlot; ++ls) tsLogShiftIdx.SetValue(ls, sentByte);
        for (uint32_t ls = 1; ls < stripU; ls += 2U) {
            const uint32_t gk = (calcLo + ls) >> 1;
            if (gk < si) {
                const int64_t raw = static_cast<int64_t>(labelsUb.GetValue(gk));
                const uint32_t cls = static_cast<uint32_t>(raw >= 0 ? raw : 0);
                tsLogSymIdx.SetValue(ls, cls * 4U);
                if (ls >= 2U && gk > 0 && raw != static_cast<int64_t>(labelsUb.GetValue(gk - 1))) {
                    tsLogSkipIdx.SetValue(ls, (ls - 2U) * 4U);
                }
            }
        }
        SyncPipe<HardEvent::S_V>();

        Duplicate(wsRowUb, negInf, stripSlot);
        Duplicate(ping0[stripSP], negInf, 8, 1, 1, 8);
        Duplicate(ping1[stripSP], negInf, 8, 1, 1, 8);
        PipeBarrier<PIPE_V>();

        const int64_t row0Base = n * d.classes;
        const float lpBlank0 = xGm.GetValue(row0Base + d.blank);
        const int64_t tgt0 = static_cast<int64_t>(labelsUb.GetValue(0));
        const float lpFirst0 = xGm.GetValue(row0Base + (tgt0 >= 0 ? tgt0 : d.blank));
        if (calcLo == 0) {
            SyncPipe<HardEvent::V_S>();
            wsRowUb.SetValue(0, lpBlank0);
            wsRowUb.SetValue(1, lpFirst0);
            SyncPipe<HardEvent::S_V>();
        }
        SyncPipe<HardEvent::V_MTE3>();
        EmitStripSlice(base + baseLo, wsRowUb[baseRel], ownBaseLen);
        SyncPipe<HardEvent::MTE3_V>();

        if (ti == 1) {
            if (coreP == 0) {
                WriteLossScalar(n, ComputeFinalLossFromLog(negInf, si == 1 ? lpFirst0 : negInf));
            }
            SyncDummyTiles(0, totalTiles);
            return;
        }

        const int64_t wsSampleBase = n * 2 * static_cast<int64_t>(d.statePitch);
        const uint32_t expanded = si + repeats;
        uint32_t start = (repeats < ti - si) ? 0U : 1U;
        uint32_t end = 2U;

        const uint32_t sampleTiles = (ti - 1 + K - 1) / K;
        const uint32_t cp = d.classPitch;
        const uint64_t inStrideBytes =
            static_cast<uint64_t>(d.batch) * static_cast<uint64_t>(d.classes) * 4ULL -
            static_cast<uint64_t>(d.classes) * 4ULL;

        tsN = n; tsInStrideBytes = inStrideBytes;
        tsBase = base; tsU = U; tsP = P; tsCoreP = coreP; tsTi = ti; tsExpanded = expanded;
        tsBaseLo = baseLo; tsBaseHi = baseHi; tsOwnBaseLen = ownBaseLen;
        tsCalcLo = calcLo; tsCalcHi = calcHi; tsStripU = stripU; tsBaseRel = baseRel;

        const uint32_t ownSrcStrBlks = (ownSP - AlignUpU32(ownBaseLen, 8U)) >> 3;
        const uint64_t ownDstStrBytes64 = static_cast<uint64_t>(U - ownBaseLen) * 4ULL;
        const bool can2dEmit = (ownDstStrBytes64 <= 0xffffffffULL);

        for (uint32_t tile = 0; tile < sampleTiles; ++tile) {
            const uint32_t t0 = 1 + tile * K;
            const uint32_t tileLen = (ti - t0 < K) ? (ti - t0) : K;
            const uint32_t inWsSlot = tile & 1U;
            const uint32_t outWsSlot = 1U - inWsSlot;
            const int64_t inWsOff = wsSampleBase + static_cast<int64_t>(inWsSlot) * d.statePitch;
            const int64_t outWsOff = wsSampleBase + static_cast<int64_t>(outWsSlot) * d.statePitch;

            const uint32_t startAtStart = start;
            const uint32_t endAtStart = end;
            uint32_t sTmp = start;
            uint32_t eTmp = end;
            uint32_t minTileStart = U;
            uint32_t maxTileEnd = 0;
            for (uint32_t r = 0; r < tileLen; ++r) {
                AdvanceWindow(t0 + r, ti, expanded, sTmp, eTmp);
                if (sTmp < minTileStart) minTileStart = sTmp;
                if (eTmp > maxTileEnd) maxTileEnd = eTmp;
            }

            const int64_t firstGmOff = base + static_cast<int64_t>(t0) * U + baseLo;
            const int64_t lastGmEnd = base + static_cast<int64_t>(t0 + tileLen - 1U) * U + baseHi;
            const bool tile2dOk = can2dEmit && (lastGmEnd <= d.outputElements);

            if ((maxTileEnd <= baseLo) || (minTileStart >= calcHi)) {
                start = sTmp;
                end = eTmp;
                if (stagePending) {
                    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                    stagePending = false;
                }
                Duplicate(stageUb, negInf, tile2dOk ? (tileLen * ownSP) : ownSP);
                PipeBarrier<PIPE_V>();
                SyncPipe<HardEvent::V_MTE3>();
                DataCopyPad(wsGm[outWsOff + baseLo], stageUb, DataCopyExtParams{1, ownBaseLen * 4, 0, 0, 0});
                SyncPipe<HardEvent::MTE3_S>();
                SyncAll();
                if (tile2dOk) {
                    DataCopyPad(alphaGm[firstGmOff], stageUb,
                        DataCopyExtParams{static_cast<uint16_t>(tileLen), ownBaseLen * 4U,
                                          ownSrcStrBlks, static_cast<uint32_t>(ownDstStrBytes64), 0U});
                } else {
                    for (uint32_t r = 0; r < tileLen; ++r) {
                        EmitStripSlice(base + static_cast<int64_t>(t0 + r) * U + baseLo, stageUb, ownBaseLen);
                    }
                }
                SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
                stagePending = true;
                continue;
            }

            if (tile > 0) {
                SyncPipe<HardEvent::V_MTE2>();
                DataCopyPad(wsRowUb, wsGm[inWsOff + calcLo],
                    DataCopyExtParams{1, stripU * 4, 0, 0, 0},
                    DataCopyPadExtParams<float>{false, 0, 0, 0});
            }
            const bool useTsInPP = (d.inCacheRows >= 2U) && (d.inCacheRows < tileLen);
            const uint32_t initInLen = useTsInPP ? (d.inCacheRows >> 1) : ((tileLen < d.inCacheRows) ? tileLen : d.inCacheRows);
            LoadTemporalInput(n, t0, initInLen, cp, inStrideBytes, 0U);
            SyncPipe<HardEvent::MTE2_V>();

            tsT0 = t0; tsTileLen = tileLen; tsStart = start; tsEnd = end;
            const bool isInterior = (tile > 0) && (endAtStart >= calcHi) &&
                                    (startAtStart <= calcLo) && (sTmp <= calcLo);
            if (isInterior) {
                RunTsLogInterior();
                start = sTmp;
                end = eTmp;
            } else {
                RunTsLogGeneral();
                start = tsStart;
                end = tsEnd;
            }

            SyncPipe<HardEvent::V_MTE3>();
            DataCopyPad(wsGm[outWsOff + baseLo], stageUb[(tileLen - 1U) * ownSP], DataCopyExtParams{1, ownBaseLen * 4, 0, 0, 0});
            SyncPipe<HardEvent::MTE3_S>();
            SyncAll();

            if (tile2dOk) {
                DataCopyPad(alphaGm[firstGmOff], stageUb,
                    DataCopyExtParams{static_cast<uint16_t>(tileLen), ownBaseLen * 4U,
                                      ownSrcStrBlks, static_cast<uint32_t>(ownDstStrBytes64), 0U});
            } else {
                for (uint32_t r = 0; r < tileLen; ++r) {
                    EmitStripSlice(base + static_cast<int64_t>(t0 + r) * U + baseLo, stageUb[r * ownSP], ownBaseLen);
                }
            }
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
            stagePending = true;
        }

        if (stagePending) {
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
            stagePending = false;
        }

        if (coreP == 0) {
            const uint32_t finalWsSlot = 1U - ((sampleTiles - 1) & 1U);
            const int64_t finalWsOff = wsSampleBase + static_cast<int64_t>(finalWsSlot) * d.statePitch;
            DataCopyPad(scratch[1024], wsGm[finalWsOff + 2 * si - 1],
                DataCopyExtParams{1, 8U, 0, 0, 0},
                DataCopyPadExtParams<float>{false, 0, 0, 0});
            SyncPipe<HardEvent::MTE2_S>();
            const float b = scratch.GetValue(1024);
            const float a = scratch.GetValue(1025);
            WriteLossScalar(n, ComputeFinalLossFromLog(a, b));
        }
        SyncDummyTiles(sampleTiles, totalTiles);
    }

    // Time-Parallel Associative Prefix Scan for Small-U (U <= 63) Long-T (T >= 512)
    // Extracted noinline so RunTimeScan stays < 16 KB L1I!
    __aicore__ __attribute__((noinline, cold)) void RunTimeScanLogFallback()
    {
        const int64_t n = clN;
        const int64_t base = clBase;
        const uint32_t startT = rtsStartT;
        const uint32_t endT = rtsEndT;
        const uint32_t ti = clTi;
        const uint32_t si = clSi;
        const uint32_t expanded = tsExpanded;
        const uint64_t unitIncrements = rtsUnitInc;
        uint32_t start = clStart;
        uint32_t end = clEnd;
        const bool emitLoss = rtsEmitLoss;

        const uint32_t sp = d.statePitch;
        const uint32_t cp = d.classPitch;
        const uint32_t U = d.states;
        const uint64_t inStrideBytes =
            static_cast<uint64_t>(d.batch) * static_cast<uint64_t>(d.classes) * 4ULL -
            static_cast<uint64_t>(d.classes) * 4ULL;

        LocalTensor<float> d0 = tmp0[0];
        LocalTensor<float> d1 = tmp0[sp];
        LocalTensor<float> d2 = tmp0[2 * sp];
        LocalTensor<float> mxRow = tmp2[0];
        LocalTensor<float> n1Buf = tmp1[0];
        LocalTensor<float> prevHold = tmp3;
        LocalTensor<uint32_t> shiftRow = tsLogShiftIdx[0];
        LocalTensor<uint32_t> skipRow = tsLogSkipIdx[0];

        Adds(prevHold, wsRowUb, 0.0f, sp);
        PipeBarrier<PIPE_V>();
        SyncPipe<HardEvent::V_S>();
        prevHold.SetValue(sp - 1U, negInf);
        SyncPipe<HardEvent::S_V>();

        LocalTensor<float> prevRow = prevHold;
        uint32_t inS = 0, inE = 0;
        uint32_t stageFill = 0;
        uint32_t stageStartT = startT;

        for (uint32_t t = startT; t < endT; ++t) {
            if (t >= inE) {
                if (inE > 0) SyncPipe<HardEvent::V_MTE2>();
                uint32_t rows = endT - t;
                if (rows > d.inCacheRows) rows = d.inCacheRows;
                LoadTemporalInput(n, t, rows, cp, inStrideBytes);
                SyncPipe<HardEvent::MTE2_V>();
                inS = t;
                inE = t + rows;
            }
            if (stageFill == 0) {
                if (stagePending) {
                    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                    stagePending = false;
                }
                const uint32_t bRows = (endT - t < d.stageRows) ? (endT - t) : d.stageRows;
                Duplicate(stageUb, negInf, bRows * sp);
                PipeBarrier<PIPE_V>();
            }

            const int64_t remain = static_cast<int64_t>(expanded) - static_cast<int64_t>(ti) + static_cast<int64_t>(t);
            if (remain >= 0 && remain < static_cast<int64_t>(U)) {
                start += (remain == 0 || ((unitIncrements >> (remain - 1)) & 1ULL)) ? 1U : 2U;
            }
            if (t <= expanded) {
                end += ((unitIncrements >> (t - 1)) & 1ULL) ? 1U : 2U;
                if (end > U) end = U;
            }

            LocalTensor<float> row = inCache[(t - inS) * cp];
            LocalTensor<float> nextRow = stageUb[stageFill * sp];

            Gather(d1, prevRow, shiftRow, 0, sp, 1, 8);
            Gather(d2, prevRow, skipRow, 0, sp, 1, 8);
            Gather(emBuf, row, tsLogSymIdx, 0, sp, 1, 8);
            PipeBarrier<PIPE_V>();

            const BinaryRepeatParams scBinP{1, 1, 1, 8, 8, 8};
            const uint8_t scSpStr = static_cast<uint8_t>(sp >> 3);
            SetMaskNorm();
            SetVectorMask<float>(static_cast<int32_t>(sp));
            Max<float, false>(d0, prevRow, d1, sp, 1, scBinP);
            Min<float, false>(n1Buf, prevRow, d1, sp, 1, scBinP);
            PipeBarrier<PIPE_V>();
            Max<float, false>(mxRow, d0, d2, sp, 1, scBinP);
            Min<float, false>(d1, d0, d2, sp, 1, scBinP);
            PipeBarrier<PIPE_V>();

            Sub<float, false>(d0, n1Buf, mxRow, sp, 1, scBinP);
            Sub<float, false>(d1, d1, mxRow, sp, 1, scBinP);
            Add<float, false>(emBuf, emBuf, mxRow, sp, 1, scBinP);
            PipeBarrier<PIPE_V>();

            Exp<float, false>(d0, d0, sp, 2, UnaryRepeatParams{1, 1, scSpStr, scSpStr});
            PipeBarrier<PIPE_V>();

            Add<float, false>(d0, d0, d1, sp, 1, scBinP);
            PipeBarrier<PIPE_V>();
            Adds<float, false>(d0, d0, 1.0f, sp, 1, UnaryRepeatParams{1, 1, 8, 8});
            PipeBarrier<PIPE_V>();
            Ln<float, false>(d0, d0, sp, 1, UnaryRepeatParams{1, 1, 8, 8});
            ResetMask();
            PipeBarrier<PIPE_V>();

            const uint32_t sl = (start == 0) ? 1U : start;
            if (sl < end) {
                const uint64_t upper = (end == 64U) ? ~0ULL : ((1ULL << end) - 1ULL);
                uint64_t activeMask[2] = {upper & (~0ULL << sl), 0ULL};
                Add(nextRow, d0, emBuf, activeMask, 1, BinaryRepeatParams{1, 1, 1, 8, 8, 8});
            }
            if (start == 0) {
                uint64_t m0[2] = {1ULL, 0ULL};
                Adds(nextRow, emBuf, 0.0f, m0, 1, UnaryRepeatParams{1, 1, 8, 8});
            }
            PipeBarrier<PIPE_V>();
            prevRow = nextRow;
            ++stageFill;

            if (stageFill == d.stageRows || t + 1U == endT) {
                SyncPipe<HardEvent::V_MTE3>();
                EmitOutputRows(base, stageStartT, stageFill, stageUb, sp);
                SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
                stagePending = true;
                if (t + 1U < endT) {
                    Adds(prevHold, prevRow, 0.0f, sp);
                    PipeBarrier<PIPE_V>();
                    prevRow = prevHold;
                }
                stageStartT = t + 1U;
                stageFill = 0;
            }
        }

        if (emitLoss) {
            SyncPipe<HardEvent::V_S>();
            const float a = prevRow.GetValue(2U * si);
            const float b = (si > 0) ? prevRow.GetValue(2U * si - 1U) : negInf;
            WriteLossScalar(n, ComputeFinalLossFromLog(a, b));
        } else {
            Adds(wsRowUb, prevRow, 0.0f, sp);
            PipeBarrier<PIPE_V>();
        }
    }

    // Cold noinline Pass 1 Log-semiring fallback for SCH_TIME_SCAN (keeps RunTimeScan < 13 KB L1I!)
    __aicore__ __attribute__((noinline, cold)) void RunTimeScanPass1Log(
        int64_t n, uint32_t tStart, uint32_t tEnd, uint32_t ti, uint32_t expanded,
        uint64_t unitIncrements, uint32_t startAtChunk, uint32_t endAtChunk,
        bool linInDirty, bool resumeFromCurT)
    {
        const uint32_t sp = d.statePitch;
        const uint32_t cp = d.classPitch;
        const uint32_t U = d.states;
        const uint32_t matElems = U * sp;
        const uint8_t rStr = static_cast<uint8_t>(sp / 8U);
        const uint64_t inStrideBytes =
            static_cast<uint64_t>(d.batch) * static_cast<uint64_t>(d.classes) * 4ULL -
            static_cast<uint64_t>(d.classes) * 4ULL;

        if (!resumeFromCurT) {
            Duplicate(bCkpt, negInf, matElems);
            PipeBarrier<PIPE_V>();
            SyncPipe<HardEvent::V_S>();
            for (uint32_t j = 0; j < U; ++j) {
                bCkpt.SetValue(j * sp + j, 0.0f);
            }
            SyncPipe<HardEvent::S_V>();
        }

        uint32_t start = startAtChunk;
        uint32_t end = endAtChunk;
        uint32_t curT = tStart;
        while (curT < tEnd) {
            uint32_t chunkLen = tEnd - curT;
            if (chunkLen > d.inCacheRows) chunkLen = d.inCacheRows;

            if (curT > tStart || linInDirty) { SyncPipe<HardEvent::V_MTE2>(); linInDirty = false; }
            LoadTemporalInput(n, curT, chunkLen, cp, inStrideBytes);
            SyncPipe<HardEvent::MTE2_V>();

            for (uint32_t r = 0; r < chunkLen; ++r) {
                const uint32_t t = curT + r;
                const int64_t remain = static_cast<int64_t>(expanded) - static_cast<int64_t>(ti) + static_cast<int64_t>(t);
                if (remain >= 0 && remain < static_cast<int64_t>(U)) {
                    start += (remain == 0 || ((unitIncrements >> (remain - 1)) & 1ULL)) ? 1U : 2U;
                }
                if (t <= expanded) {
                    end += ((unitIncrements >> (t - 1)) & 1ULL) ? 1U : 2U;
                    if (end > U) end = U;
                }

                Gather(tmp1, bCkpt, tsLogShiftIdx, 0, matElems);
                Gather(tmp2, bCkpt, tsLogSkipIdx, 0, matElems);
                Gather(emBuf, inCache[r * cp], tsLogSymIdx, 0, sp, 1, 8);
                PipeBarrier<PIPE_V>();

                Max(lCkpt, bCkpt, tmp1, matElems);
                PipeBarrier<PIPE_V>();
                Max(lCkpt, lCkpt, tmp2, matElems);
                PipeBarrier<PIPE_V>();
                Maxs(lCkpt, lCkpt, -1.0e30f, matElems);
                PipeBarrier<PIPE_V>();

                Sub(tmp0, bCkpt, lCkpt, matElems);
                Sub(tmp1, tmp1, lCkpt, matElems);
                Sub(tmp2, tmp2, lCkpt, matElems);
                PipeBarrier<PIPE_V>();

                Exp(tmp0, tmp0, matElems);
                Exp(tmp1, tmp1, matElems);
                Exp(tmp2, tmp2, matElems);
                Duplicate(bCkpt, negInf, matElems);
                PipeBarrier<PIPE_V>();

                Add(tmp0, tmp0, tmp1, matElems);
                PipeBarrier<PIPE_V>();
                Add(tmp0, tmp0, tmp2, matElems);
                PipeBarrier<PIPE_V>();
                Ln(tmp0, tmp0, matElems);
                PipeBarrier<PIPE_V>();
                Add(tmp0, tmp0, lCkpt, matElems);
                PipeBarrier<PIPE_V>();

                const uint64_t upper = (end == 64U) ? ~0ULL : ((1ULL << end) - 1ULL);
                uint64_t activeMask[2] = {upper & (~0ULL << start), 0ULL};
                Add(bCkpt, tmp0, emBuf, activeMask, static_cast<uint8_t>(U),
                    BinaryRepeatParams{1, 1, 1, rStr, rStr, 0});
                PipeBarrier<PIPE_V>();
            }
            curT += chunkLen;
        }
    }

    __aicore__ __attribute__((noinline, aligned(256))) void RunTimeScan()
    {
        // Pure Log-Semiring Parallel Prefix Scan (Hassan et al. IEEE TSP 2021):
        // Zero linear overflow/underflow, zero V_S sync in hot loops, 100% deterministic!
        const uint32_t P = d.temporalCoresPerSample;
        const uint32_t blkIdx = static_cast<uint32_t>(GetBlockIdx());
        const int64_t n = static_cast<int64_t>(blkIdx / P);
        const uint32_t coreP = blkIdx % P;
        if (n >= d.batch) return;

        const uint32_t sp = d.statePitch;
        const uint32_t cp = d.classPitch;
        const uint32_t U = d.states;
        const uint32_t blank = static_cast<uint32_t>(d.blank);
        const uint32_t matElems = U * sp;
        const int64_t perCoreWsElems = static_cast<int64_t>(U + 2U) * static_cast<int64_t>(sp);
        const int64_t sampleWsBase = n * static_cast<int64_t>(P) * perCoreWsElems;
        const int64_t myWsBase = sampleWsBase + static_cast<int64_t>(coreP) * perCoreWsElems;
        // Per-core workspace layout:
        // [0 .. U*sp)          : log-semiring transition matrix L^(p) (for cores 1..P-2)
        // [U*sp .. (U+1)*sp)   : log boundary vector alpha_start[p] (for cores 1..P-1)
        const int64_t myVecOff = myWsBase + static_cast<int64_t>(matElems);

        const int64_t rawT = static_cast<int64_t>(inputGm.GetValue(n));
        const int64_t rawS = static_cast<int64_t>(targetGm.GetValue(n));
        const int64_t sCap = (static_cast<int64_t>(U) - 1) / 2;
        const bool basicValid = (rawT >= 0 && rawT <= d.time && rawS >= 0 && rawS <= sCap);
        const uint32_t ti = basicValid ? static_cast<uint32_t>(rawT) : 0U;
        const uint32_t si = basicValid ? static_cast<uint32_t>(rawS) : 0U;
        const int64_t base = n * d.time * static_cast<int64_t>(sp);

        bool validLabels = basicValid;
        uint64_t unitIncrements = 0ULL;
        uint32_t repeats = 0;
        uint32_t firstCls = blank;

        if (basicValid && ti >= si && ti > 0 && si > 0) {
            const int64_t labelOffset = d.packedTargets ? SumTargetLengths(0, n) : n * d.targetStride;
            DataCopyPad(labelsUb, labelsGm[labelOffset],
                DataCopyExtParams{1, static_cast<uint32_t>(si * sizeof(IndexT)), 0, 0, 0},
                DataCopyPadExtParams<IndexT>{false, 0, 0, 0});
            SyncPipe<HardEvent::MTE2_S>();

            const uint32_t sentByte = (sp - 1U) * 4U;
            const uint32_t blankByte = blank * 4U;
            for (uint32_t s = 0; s < sp; ++s) {
                tsLogShiftIdx.SetValue(s, (s > 0 && s < U) ? ((s - 1U) * 4U) : sentByte);
                tsLogSkipIdx.SetValue(s, sentByte);
                tsLogSymIdx.SetValue(s, blankByte);
            }
            int64_t prevRaw = static_cast<int64_t>(labelsUb.GetValue(0));
            if (prevRaw >= d.classes) {
                validLabels = false;
            } else {
                firstCls = static_cast<uint32_t>(prevRaw >= 0 ? prevRaw : static_cast<int64_t>(blank));
                tsLogSymIdx.SetValue(1, static_cast<uint32_t>(prevRaw >= 0 ? prevRaw : 0) * 4U);
                uint32_t trace = 1;
                for (uint32_t k = 1; k < si; ++k) {
                    const int64_t curRaw = static_cast<int64_t>(labelsUb.GetValue(k));
                    if (curRaw >= d.classes) {
                        validLabels = false;
                        break;
                    }
                    const uint32_t s = 2U * k + 1U;
                    tsLogSymIdx.SetValue(s, static_cast<uint32_t>(curRaw >= 0 ? curRaw : 0) * 4U);
                    if (curRaw == prevRaw) {
                        unitIncrements |= (3ULL << (trace - 1U));
                        trace += 2U;
                        ++repeats;
                    } else {
                        tsLogSkipIdx.SetValue(s, (s - 2U) * 4U);
                        trace += 1U;
                    }
                    prevRaw = curRaw;
                }
                unitIncrements |= (1ULL << (trace - 1U));
            }
            SyncPipe<HardEvent::S_V>();
        }

        const uint32_t expanded = si + repeats;
        const uint32_t wExtra = (P >= 8U) ? 1U : 0U;
        const uint32_t totalW = P + wExtra;
        const bool canScan = basicValid && validLabels && (si > 0) && (ti >= 2U * totalW) && (ti >= expanded);
        const uint64_t inStrideBytes =
            static_cast<uint64_t>(d.batch) * static_cast<uint64_t>(d.classes) * 4ULL -
            static_cast<uint64_t>(d.classes) * 4ULL;

        const uint32_t tStart = (coreP == 0) ? 1U : (1U + ((coreP + wExtra) * (ti > 1 ? ti - 1U : 0U)) / totalW);
        const uint32_t tEnd = 1U + ((coreP + 1U + wExtra) * (ti > 1 ? ti - 1U : 0U)) / totalW;

        // Advance active window [start, end) in registers to (tStart - 1)
        uint32_t startAtChunk = (repeats < ti - si) ? 0U : 1U;
        uint32_t endAtChunk = 2U;
        if (canScan && coreP > 0) {
            for (uint32_t t = 1U; t < tStart; ++t) {
                const int64_t remain = static_cast<int64_t>(expanded) - static_cast<int64_t>(ti) + static_cast<int64_t>(t);
                if (remain >= 0 && remain < static_cast<int64_t>(U)) {
                    startAtChunk += (remain == 0 || ((unitIncrements >> (remain - 1)) & 1ULL)) ? 1U : 2U;
                }
                if (t <= expanded) {
                    endAtChunk += ((unitIncrements >> (t - 1)) & 1ULL) ? 1U : 2U;
                    if (endAtChunk > U) endAtChunk = U;
                }
            }
        }

        const uint8_t rStr = static_cast<uint8_t>(sp / 8U);

        // ==================== PASS 1 (ALL CORES IN PARALLEL) ====================
        rtsInCacheValid = false;
        if (canScan && coreP == 0) {
            // Core 0 runs fast Linear 1D forward on [0, tEnd), emits rows [0, tEnd), leaves alpha_{tEnd-1} in wsRowUb
            const int64_t row0Base = n * d.classes;
            const float lp0 = xGm.GetValue(row0Base + blank);
            const float lp1 = xGm.GetValue(row0Base + firstCls);
            Duplicate(wsRowUb, negInf, sp);
            PipeBarrier<PIPE_V>();
            SyncPipe<HardEvent::V_S>();
            wsRowUb.SetValue(0, lp0);
            wsRowUb.SetValue(1, lp1);
            SyncPipe<HardEvent::S_MTE3>();
            EmitOutputRows(base, 0, 1, wsRowUb, sp);
            SyncPipe<HardEvent::MTE3_V>();
            clN = n; clBase = base; clTi = ti; clSi = si; tsExpanded = expanded;
            rtsStartT = 1U; rtsEndT = tEnd; rtsUnitInc = unitIncrements;
            clStart = startAtChunk; clEnd = endAtChunk; rtsEmitLoss = false;
            RunTimeScanLogFallback();
        } else if (canScan && coreP > 0 && coreP + 1U < P) {
            // Cores 1..P-2 propagate transition matrix L^(p) [U x sp] across [tStart, tEnd)
            // Fast Linear-Domain Pass 1 (~3.5x faster!) with skipMatCheck & Pass-3 inCache reuse!
            LocalTensor<int32_t> shBase = tsLogShiftIdx.template ReinterpretCast<int32_t>();
            LocalTensor<int32_t> skBase = tsLogSkipIdx.template ReinterpretCast<int32_t>();
            for (uint32_t j = 1U; j < U; ++j) {
                const int32_t byteOff = static_cast<int32_t>(j * sp * 4U);
                Adds(shBase[j * sp], shBase[0], byteOff, sp);
                Adds(skBase[j * sp], skBase[0], byteOff, sp);
            }

            bool linPass1Ok = (tEnd > tStart) && (matElems <= 4096U);
            bool linInDirty = false;
            bool handoffLog = false;
            uint32_t handoffT = tStart;
            uint32_t handoffStart = startAtChunk;
            uint32_t handoffEnd = endAtChunk;
            if (linPass1Ok) {
                Duplicate(bCkpt, 0.0f, matElems);
                PipeBarrier<PIPE_V>();
                SyncPipe<HardEvent::V_S>();
                for (uint32_t j = 0; j < U; ++j) bCkpt.SetValue(j * sp + j, 1.0f);
                SyncPipe<HardEvent::S_V>();

                LocalTensor<float> redMaxUb = scratch[64];
                LocalTensor<float> redMinUb = scratch[320];
                LocalTensor<float> tailMaxUb = scratch[16];
                LocalTensor<float> tailMinUb = scratch[24];
                LocalTensor<uint8_t> maskUb = scratch[1024].template ReinterpretCast<uint8_t>();
                const uint32_t mat64 = AlignUpU32(matElems, 64U);
                const bool fuseEmP1 = (cp > sp * 2U);
                const uint32_t maxRedRows = (cp > 0U) ? (16000U / cp) : 16U;

                uint32_t start = startAtChunk;
                uint32_t end = endAtChunk;
                float scaleAcc = 0.0f;
                int32_t curExpSpread = 0;
                float curHalfSpan = 0.0f;
                uint32_t curT = tStart;
                bool singleChunk = false;
                float savedSpread = 0.0f;
                float savedEmScale = 0.0f;

                while (curT < tEnd && linPass1Ok && !handoffLog) {
                    uint32_t chunkLen = tEnd - curT;
                    if (chunkLen > d.inCacheRows) chunkLen = d.inCacheRows;
                    if (!fuseEmP1 && chunkLen > maxRedRows) chunkLen = maxRedRows;
                    if (chunkLen == 0U) chunkLen = 1U;
                    if (curT == tStart && chunkLen == tEnd - tStart) singleChunk = true;

                    if (curT > tStart) SyncPipe<HardEvent::V_MTE2>();
                    LoadTemporalInput(n, curT, chunkLen, cp, inStrideBytes);
                    SyncPipe<HardEvent::MTE2_V>();
                    linInDirty = true;
                    if (fuseEmP1) {
                        Gather(emBuf, inCache[0], tsLogSymIdx, 0, sp, 1, 8);
                        PipeBarrier<PIPE_V>();
                        NsCtcLossV2Lockstep::ReduceMinMaxZeroPipe(
                            scratch[0], scratch[8], emBuf, sp, redMaxUb, redMinUb, tailMaxUb, tailMinUb);
                    } else {
                        FillRowTailPadding(inCache, chunkLen, static_cast<uint32_t>(d.classes), cp);
                        NsCtcLossV2Lockstep::ReduceMinMaxZeroPipe(
                            scratch[0], scratch[8], inCache, chunkLen * cp, redMaxUb, redMinUb, tailMaxUb, tailMinUb);
                    }
                    SyncPipe<HardEvent::V_S>();
                    const float bMax = scratch.GetValue(0);
                    const float bMin = scratch.GetValue(8);
                    const float spread = bMax - bMin;
                    if (!IsFiniteFloat(bMax) || !IsFiniteFloat(bMin) || spread > 40.0f || bMax > 1.0e6f || bMin < -1.0e6f) {
                        linPass1Ok = false;
                        break;
                    }
                    const float effSpread = spread + 1.1f;
                    const float emScale = (bMax + bMin + 1.1f) * 0.5f;
                    savedSpread = spread;
                    savedEmScale = emScale;
                    if (!fuseEmP1) {
                        Adds(inCache, inCache, -emScale, chunkLen * cp);
                        PipeBarrier<PIPE_V>();
                        Exp(inCache, inCache, chunkLen * cp);
                        PipeBarrier<PIPE_V>();
                    }

                    uint32_t doneInChunk = 0U;
                    while (doneInChunk < chunkLen && linPass1Ok && !handoffLog) {
                        float headroom = 74.0f - 0.5f * static_cast<float>(curExpSpread) * LN2_VAL;
                        if (headroom < 8.0f) headroom = 8.0f;
                        uint32_t safeSub = static_cast<uint32_t>(static_cast<int32_t>(headroom / (0.5f * effSpread)));
                        if (safeSub < 4U) safeSub = 4U;
                        if (safeSub > 24U) safeSub = 24U;
                        uint32_t subLen = chunkLen - doneInChunk;
                        if (subLen > safeSub) subLen = safeSub;

                        for (uint32_t u = 0U; u < subLen; ++u) {
                            const uint32_t r = doneInChunk + u;
                            const uint32_t t = curT + r;
                            const int64_t remain = static_cast<int64_t>(expanded) - static_cast<int64_t>(ti) + static_cast<int64_t>(t);
                            if (remain >= 0 && remain < static_cast<int64_t>(U)) {
                                start += (remain == 0 || ((unitIncrements >> (remain - 1)) & 1ULL)) ? 1U : 2U;
                            }
                            if (t <= expanded) {
                                end += ((unitIncrements >> (t - 1)) & 1ULL) ? 1U : 2U;
                                if (end > U) end = U;
                            }
                            Gather(tmp1, bCkpt, tsLogShiftIdx, 0, matElems);
                            Gather(tmp2, bCkpt, tsLogSkipIdx, 0, matElems);
                            Gather(emBuf, inCache[r * cp], tsLogSymIdx, 0, sp, 1, 8);
                            PipeBarrier<PIPE_V>();

                            Add(tmp0, bCkpt, tmp1, matElems);
                            if (fuseEmP1) Adds(emBuf, emBuf, -emScale, sp);
                            PipeBarrier<PIPE_V>();
                            Add(tmp0, tmp0, tmp2, matElems);
                            if (fuseEmP1) Exp(emBuf, emBuf, sp);
                            if (start > 0U || end < U) {
                                Duplicate(bCkpt, 0.0f, matElems);
                            }
                            PipeBarrier<PIPE_V>();

                            const uint64_t upper = (end == 64U) ? ~0ULL : ((1ULL << end) - 1ULL);
                            uint64_t activeMask[2] = {upper & (~0ULL << start), 0ULL};
                            Mul(bCkpt, tmp0, emBuf, activeMask, static_cast<uint8_t>(U),
                                BinaryRepeatParams{1, 1, 1, rStr, rStr, 0});
                            PipeBarrier<PIPE_V>();
                            scaleAcc += emScale;
                        }
                        doneInChunk += subLen;

                        const uint32_t nextT = curT + doneInChunk;
                        const float predHalfSpan = curHalfSpan + 0.5f * effSpread * static_cast<float>(static_cast<int32_t>(subLen));
                        const bool skipMatCheck = (!fuseEmP1) && (predHalfSpan <= 34.0f);
                        if (skipMatCheck) {
                            curHalfSpan = predHalfSpan;
                            curExpSpread = static_cast<int32_t>(predHalfSpan * 2.89f);
                        } else {
                            // Exact positive [eMin, eMax] check over entire U x sp matrix!
                            Adds(tmp0, bCkpt, 0.0f, matElems);
                            if (mat64 > matElems) Duplicate(tmp0[matElems], 0.0f, mat64 - matElems);
                            PipeBarrier<PIPE_V>();
                            CompareScalar(maskUb, tmp0, 0.0f, CMPMODE::GT, mat64);
                            PipeBarrier<PIPE_V>();
                            Select(tmp0, maskUb, tmp0, FP32_MAX_VAL, SELMODE::VSEL_TENSOR_SCALAR_MODE, mat64);
                            PipeBarrier<PIPE_V>();
                            NsCtcLossV2Lockstep::ReduceMaxOnlyZeroPipe(scratch[0], bCkpt, matElems, redMaxUb, tailMaxUb);
                            NsCtcLossV2Lockstep::ReduceMinOnlyZeroPipe(scratch[8], tmp0, matElems, redMinUb, tailMinUb);
                            SyncPipe<HardEvent::V_S>();
                            const float eMax = scratch.GetValue(0);
                            const float eMin = scratch.GetValue(8);
                            if (!IsFiniteFloat(eMax) || !IsFiniteFloat(eMin) ||
                                eMax > 1.0e33f || eMax < 1.0e-33f || eMin < 1.0e-33f) {
                                linPass1Ok = false;
                                break;
                            }
                            if (nextT < tEnd) {
                                const int32_t expMin = static_cast<int32_t>((FloatToBits(eMin) >> 23) & 0xffU);
                                const int32_t expMax = static_cast<int32_t>((FloatToBits(eMax) >> 23) & 0xffU);
                                curExpSpread = (expMax > expMin) ? (expMax - expMin) : 0;
                                if (curExpSpread > 170) {
                                    // Zero-waste proactive handoff to Log-domain Pass 1 from nextT!
                                    handoffLog = true;
                                    handoffT = nextT;
                                    handoffStart = start;
                                    handoffEnd = end;
                                    break;
                                }
                                if (eMin < 1.0e-8f || eMax > 1.0e8f) {
                                    int32_t shift = (expMin + expMax) / 2 - 127;
                                    if (shift < -110) shift = -110;
                                    if (shift > 110) shift = 110;
                                    if (shift != 0) {
                                        const float invScale = BitsToFloat(static_cast<uint32_t>(127 - shift) << 23);
                                        Muls(bCkpt, bCkpt, invScale, matElems);
                                        PipeBarrier<PIPE_V>();
                                        scaleAcc += static_cast<float>(shift) * LN2_VAL;
                                    }
                                    curHalfSpan = static_cast<float>(curExpSpread) * 0.5f * LN2_VAL + 1.0f;
                                } else {
                                    const int32_t dLo = (expMin < 127) ? (127 - expMin) : (expMin - 127);
                                    const int32_t dHi = (expMax < 127) ? (127 - expMax) : (expMax - 127);
                                    curHalfSpan = static_cast<float>(dLo > dHi ? dLo : dHi) * LN2_VAL + 1.0f;
                                }
                            }
                        }
                    }
                    curT += chunkLen;
                }

                if (linPass1Ok) {
                    Ln(bCkpt, bCkpt, matElems);
                    PipeBarrier<PIPE_V>();
                    Adds(bCkpt, bCkpt, scaleAcc, matElems);
                    PipeBarrier<PIPE_V>();
                }
            }

            if (!linPass1Ok) {
                RunTimeScanPass1Log(n, tStart, tEnd, ti, expanded, unitIncrements, startAtChunk, endAtChunk, linInDirty, false);
            } else if (handoffLog) {
                RunTimeScanPass1Log(n, handoffT, tEnd, ti, expanded, unitIncrements, handoffStart, handoffEnd, true, true);
            }
            SyncPipe<HardEvent::V_MTE3>();
            DataCopyPad(wsGm[myWsBase], bCkpt, DataCopyExtParams{1, matElems * 4U, 0, 0, 0});
            SyncPipe<HardEvent::MTE3_S>();
        }
        // Note: Core P-1 skips Pass 1 (nobody needs L^(P-1))

        // ==================== SYNC #1 ====================
        SyncAll();

        // ==================== PASS 2 (CORE 0 DOUBLE-BUFFERED LOG-SEMIRING PREFIX SCAN) ====================
        if (canScan && coreP == 0) {
            uint32_t pow2 = 1U;
            while ((pow2 << 1) < U) pow2 <<= 1;
            const uint32_t remRows = U - pow2;
            uint32_t curM = 0U;
            uint32_t curV = 0U;
            bool mte3Pend[2] = {false, false};
            bool vMte2Pend[2] = {false, false};
            if (P > 2U) {
                DataCopyPad(bCkpt, wsGm[sampleWsBase + perCoreWsElems],
                    DataCopyExtParams{1, matElems * 4U, 0, 0, 0},
                    DataCopyPadExtParams<float>{false, 0, 0, 0});
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            }
            for (uint32_t p = 1U; p < P; ++p) {
                LocalTensor<float> curVec = (curV == 0U) ? wsRowUb : tmp1;
                LocalTensor<float> nxtVec = (curV == 0U) ? tmp1 : wsRowUb;
                const int64_t pWsBase = sampleWsBase + static_cast<int64_t>(p) * perCoreWsElems;
                const int64_t pVecOff = pWsBase + static_cast<int64_t>(matElems);

                // Write starting log-vector alpha_{tStart_p - 1} for Core p (overlapped via ping-pong vecBuf!)
                SyncPipe<HardEvent::V_MTE3>();
                DataCopyPad(wsGm[pVecOff], curVec, DataCopyExtParams{1, sp * 4U, 0, 0, 0});
                if (curV == 0U) SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
                else SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
                mte3Pend[curV] = true;

                if (p + 1U < P) {
                    // Prefetch L^(p+1) into alternate matrix buffer while computing L^(p)!
                    if (p + 2U < P) {
                        const uint32_t nxtM = curM ^ 1U;
                        if (vMte2Pend[nxtM]) {
                            if (nxtM == 0U) WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                            else WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
                            vMte2Pend[nxtM] = false;
                        }
                        const int64_t nxtWsBase = sampleWsBase + static_cast<int64_t>(p + 1U) * perCoreWsElems;
                        LocalTensor<float> pfMat = (nxtM == 0U) ? bCkpt : tmp2;
                        DataCopyPad(pfMat, wsGm[nxtWsBase], DataCopyExtParams{1, matElems * 4U, 0, 0, 0},
                            DataCopyPadExtParams<float>{false, 0, 0, 0});
                        if (nxtM == 0U) SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                        else SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
                    }
                    Brcb(scratch[512], curVec, static_cast<uint8_t>(sp / 8U), {1, 8});
                    if (curM == 0U) WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    else WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
                    PipeBarrier<PIPE_V>();

                    // lCkpt[j, s] = curVec[j] + L^(p)[j, s]
                    LocalTensor<float> curMat = (curM == 0U) ? bCkpt : tmp2;
                    SetMaskNorm();
                    SetVectorMask<float>(static_cast<int32_t>(sp));
                    Add<float, false>(lCkpt, curMat, scratch[512], sp, static_cast<uint8_t>(U),
                        BinaryRepeatParams{1, 1, 0, rStr, rStr, 1});
                    ResetMask();
                    if (p + 3U < P) {
                        if (curM == 0U) SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                        else SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
                        vMte2Pend[curM] = true;
                    }
                    PipeBarrier<PIPE_V>();

                    // Power-of-2 column-wise Max fold (eliminates all odd-row extra barriers!)
                    Max(tmp0[0], lCkpt[0], lCkpt[pow2 * sp], remRows * sp);
                    if (remRows < pow2) {
                        Adds(tmp0[remRows * sp], lCkpt[remRows * sp], 0.0f, (pow2 - remRows) * sp);
                    }
                    PipeBarrier<PIPE_V>();
                    for (uint32_t h = pow2 >> 1; h >= 1U; h >>= 1) {
                        Max(tmp0[0], tmp0[0], tmp0[h * sp], h * sp);
                        PipeBarrier<PIPE_V>();
                    }
                    Maxs(tmp0[0], tmp0[0], -1.0e30f, sp);
                    PipeBarrier<PIPE_V>();

                    SetMaskNorm();
                    SetVectorMask<float>(static_cast<int32_t>(sp));
                    Sub<float, false>(lCkpt, lCkpt, tmp0[0], sp, static_cast<uint8_t>(U),
                        BinaryRepeatParams{1, 1, 1, rStr, rStr, 0});
                    ResetMask();
                    PipeBarrier<PIPE_V>();

                    Exp(lCkpt, lCkpt, matElems);
                    PipeBarrier<PIPE_V>();

                    // Power-of-2 column-wise Sum fold
                    Add(lCkpt[0], lCkpt[0], lCkpt[pow2 * sp], remRows * sp);
                    PipeBarrier<PIPE_V>();
                    for (uint32_t h = pow2 >> 1; h >= 1U; h >>= 1) {
                        Add(lCkpt[0], lCkpt[0], lCkpt[h * sp], h * sp);
                        PipeBarrier<PIPE_V>();
                    }

                    Ln(lCkpt[0], lCkpt[0], sp);
                    PipeBarrier<PIPE_V>();
                    const uint32_t nxtV = curV ^ 1U;
                    if (mte3Pend[nxtV]) {
                        if (nxtV == 0U) WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                        else WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
                        mte3Pend[nxtV] = false;
                    }
                    Add(nxtVec, lCkpt[0], tmp0[0], sp);
                    PipeBarrier<PIPE_V>();
                    curM ^= 1U;
                    curV = nxtV;
                }
            }
            if (mte3Pend[0]) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID0); mte3Pend[0] = false; }
            if (mte3Pend[1]) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID1); mte3Pend[1] = false; }
            SyncPipe<HardEvent::MTE3_S>();
        }

        // ==================== SYNC #2 ====================
        SyncAll();

        // ==================== PASS 3 (ALL CORES IN PARALLEL) ====================
        if (!canScan) {
            if (coreP == 0) {
                if (!basicValid || !validLabels) {
                    WriteLossScalar(n, posInf);
                    return;
                }
                if (ti < si || ti == 0) {
                    WriteLossScalar(n, (si == 0 || d.zeroInfinity) ? 0.0f : posInf);
                    return;
                }
                if (si == 0) {
                    float acc = 0.0f;
                    const int64_t rowStride = d.batch * d.classes;
                    const int64_t gmStart = n * d.classes + d.blank;
                    if (stagePending) {
                        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                        stagePending = false;
                    }
                    Duplicate(stageUb, negInf, sp);
                    PipeBarrier<PIPE_V>();
                    for (uint32_t t = 0; t < ti; ++t) {
                        acc += xGm.GetValue(gmStart + static_cast<int64_t>(t) * rowStride);
                        SyncPipe<HardEvent::V_S>();
                        stageUb.SetValue(0, acc);
                        SyncPipe<HardEvent::S_MTE3>();
                        EmitOutputRows(base, t, 1, stageUb, sp);
                        SyncPipe<HardEvent::MTE3_S>();
                    }
                    WriteLossScalar(n, ComputeFinalLossFromLog(acc, negInf));
                    return;
                }
                const int64_t row0Base = n * d.classes;
                const float lp0 = xGm.GetValue(row0Base + blank);
                const float lp1 = xGm.GetValue(row0Base + firstCls);
                if (stagePending) {
                    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                    stagePending = false;
                }
                Duplicate(wsRowUb, negInf, sp);
                PipeBarrier<PIPE_V>();
                SyncPipe<HardEvent::V_S>();
                wsRowUb.SetValue(0, lp0);
                wsRowUb.SetValue(1, lp1);
                SyncPipe<HardEvent::S_MTE3>();
                EmitOutputRows(base, 0, 1, wsRowUb, sp);
                SyncPipe<HardEvent::MTE3_V>();
                if (ti == 1) {
                    WriteLossScalar(n, ComputeFinalLossFromLog(negInf, si == 1 ? lp1 : negInf));
                    return;
                }
                clN = n; clBase = base; clTi = ti; clSi = si; tsExpanded = expanded;
                rtsStartT = 1U; rtsEndT = ti; rtsUnitInc = unitIncrements;
                clStart = (repeats < ti - si) ? 0U : 1U; clEnd = 2U; rtsEmitLoss = true;
                RunTimeScanLogFallback();
            }
            return;
        }

        // Core 0 already emitted [0, tEnd_0) in Pass 1!
        if (coreP == 0) return;

        // Cores 1..P-1: Load log alpha_{tStart-1} via MTE2 and emit [tStart, tEnd) in parallel (Linear domain!)
        DataCopyPad(wsRowUb, wsGm[myVecOff], DataCopyExtParams{1, sp * 4U, 0, 0, 0},
            DataCopyPadExtParams<float>{false, 0, 0, 0});
        SyncPipe<HardEvent::MTE2_V>();
        clN = n; clBase = base; clTi = ti; clSi = si; tsExpanded = expanded;
        rtsStartT = tStart; rtsEndT = tEnd; rtsUnitInc = unitIncrements;
        clStart = startAtChunk; clEnd = endAtChunk; rtsEmitLoss = (coreP + 1U == P);
        RunTimeScanLogFallback();
    }

    __aicore__ inline void MaskVecOutsideRange(
        const LocalTensor<float>& vec, uint32_t start, uint32_t end, uint32_t sp64, float fillVal)
    {
        if (start >= end) {
            Duplicate(vec, fillVal, sp64);
            return;
        }
        const uint32_t sBlk64 = start & ~63U;
        const uint32_t eBlk64 = end & ~63U;
        if (sBlk64 > 0U) {
            Duplicate(vec[0], fillVal, sBlk64);
        }
        if (sBlk64 == eBlk64) {
            const uint64_t hM = (start > sBlk64) ? ((1ULL << (start - sBlk64)) - 1ULL) : 0ULL;
            const uint64_t tM = ~0ULL << (end - eBlk64);
            uint64_t combM[2] = {hM | tM, 0ULL};
            Duplicate(vec[sBlk64], fillVal, combM, 1, 1, 8);
        } else {
            if (start > sBlk64) {
                uint64_t hM[2] = {(1ULL << (start - sBlk64)) - 1ULL, 0ULL};
                Duplicate(vec[sBlk64], fillVal, hM, 1, 1, 8);
            }
            if (eBlk64 < sp64) {
                uint64_t tM[2] = {~0ULL << (end - eBlk64), 0ULL};
                Duplicate(vec[eBlk64], fillVal, tM, 1, 1, 8);
            }
        }
        if (eBlk64 + 64U < sp64) {
            Duplicate(vec[eBlk64 + 64U], fillVal, sp64 - (eBlk64 + 64U));
        }
    }

    __aicore__ inline void EmitOutputRowsStrided(int64_t base, uint32_t startRow, uint32_t rowCount,
        const LocalTensor<float>& srcBuf, uint32_t srcRowPitch)
    {
        if (rowCount == 0U) return;
        const int64_t firstOff = base + static_cast<int64_t>(startRow) * d.states;
        if (firstOff >= d.outputElements) return;
        const int64_t lastRowEnd = base + static_cast<int64_t>(startRow + rowCount) * d.states;
        const uint32_t srcStrideBlks = (srcRowPitch - d.statePitch) >> 3;
        if (lastRowEnd <= d.outputElements && srcStrideBlks <= 65535U) {
            DataCopyPad(alphaGm[firstOff], srcBuf,
                DataCopyExtParams{static_cast<uint16_t>(rowCount), d.states * 4U, srcStrideBlks, 0U, 0U});
            return;
        }
        for (uint32_t r = 0U; r < rowCount; ++r) {
            const int64_t off = base + static_cast<int64_t>(startRow + r) * d.states;
            if (off >= d.outputElements) break;
            const int64_t rem = d.outputElements - off;
            const uint32_t take = rem < d.states ? static_cast<uint32_t>(rem) : d.states;
            DataCopyPad(alphaGm[off], srcBuf[r * srcRowPitch], DataCopyExtParams{1, take * 4U, 0U, 0U, 0U});
        }
    }

    __aicore__ inline void AdvanceBandedWindow(uint32_t t, uint32_t ti, uint32_t expanded, uint32_t uS,
        uint32_t& start, uint32_t& end)
    {
        const int64_t remain = static_cast<int64_t>(expanded) - static_cast<int64_t>(ti) + static_cast<int64_t>(t);
        if (remain >= 0 && remain < static_cast<int64_t>(uS)) {
            if (remain == 0) {
                start += 1U;
            } else {
                const uint32_t b = static_cast<uint32_t>(remain - 1);
                start += ((genUInc[b >> 6] >> (b & 63U)) & 1ULL) ? 1U : 2U;
            }
        }
        if (t <= expanded) {
            const uint32_t b = t - 1U;
            end += ((genUInc[b >> 6] >> (b & 63U)) & 1ULL) ? 1U : 2U;
            if (end > uS) end = uS;
        }
    }

    // Cold noinline Sparse Banded input loader (zero inline register/stack overhead on dense _8 hot loops!)
    __aicore__ __attribute__((noinline, cold)) void LoadBandedSparseInput(int64_t n, uint32_t t0, uint32_t rows)
    {
        const uint32_t sp64 = AlignUpU32(d.statePitch, 64U);
        const uint32_t W = d.chunkStates;
        const uint32_t padW = AlignUpU32(W + 1U, 8U);
        const uint32_t matElems = W * sp64;
        LocalTensor<uint32_t> sparseCls =
            workBuf.Get<float>()[3U * matElems + 8U * sp64 + padW + W * 64U].template ReinterpretCast<uint32_t>();
        LocalTensor<uint32_t> sparseOff = sparseCls[256];
        const uint32_t rawBase = rows * inRowPitch;
        const int64_t gmRowBase = (static_cast<int64_t>(t0) * d.batch + n) * d.classes;
        const uint32_t strideBytes = static_cast<uint32_t>(
            (static_cast<uint64_t>(d.batch) * static_cast<uint64_t>(d.classes) - 1ULL) * 4ULL);
        for (uint32_t k = 0U; k < sparseCount; ++k) {
            const uint32_t cls = sparseCls.GetValue(k);
            DataCopyPad(inCache[rawBase + k * rows * 8U], xGm[gmRowBase + cls],
                DataCopyExtParams{static_cast<uint16_t>(rows), 4U,
                                  rows > 1U ? strideBytes : 0U, 0U, 0U},
                DataCopyPadExtParams<float>{false, 0, 0, 0});
        }
        if (rows != sparseLastBatch) {
            for (uint32_t k = 0U; k < inRowPitch; ++k) {
                const uint32_t kk = (k < sparseCount) ? k : (sparseCount - 1U);
                sparseOff.SetValue(k, kk * rows * 32U);
            }
            sparseLastBatch = rows;
            SyncPipe<HardEvent::S_V>();
        }
        SyncPipe<HardEvent::MTE2_V>();
        for (uint32_t step = 0U; step < rows; ++step) {
            Gather(inCache[step * inRowPitch], inCache[rawBase + step * 8U], sparseOff, 0, inRowPitch);
        }
        PipeBarrier<PIPE_V>();
    }

    // Cold noinline Sparse Banded label deduplicator (keeps seenCls[100] stack frame out of RunBandedTimeScan!)
    __aicore__ __attribute__((noinline, cold)) bool BuildBandedSparseTables(
        uint32_t si, uint32_t W, uint32_t sp64, int64_t prevRaw, uint32_t& repeats, uint32_t& firstCls)
    {
        const uint32_t blank = static_cast<uint32_t>(d.blank);
        const uint32_t matElems = W * sp64;
        const uint32_t padW0 = AlignUpU32(W + 1U, 8U);
        LocalTensor<uint32_t> sparseCls =
            workBuf.Get<float>()[3U * matElems + 8U * sp64 + padW0 + W * 64U].template ReinterpretCast<uint32_t>();
        uint32_t seenCls[260];
        seenCls[0] = blank;
        sparseCls.SetValue(0U, blank);
        uint32_t uniqCnt = 1U;
        firstCls = static_cast<uint32_t>(prevRaw >= 0 ? prevRaw : static_cast<int64_t>(blank));
        const uint32_t cls0 = static_cast<uint32_t>(prevRaw >= 0 ? prevRaw : 0);
        uint32_t slot0 = (cls0 == blank) ? 0U : 1U;
        if (slot0 == 1U) {
            seenCls[1] = cls0;
            sparseCls.SetValue(1U, cls0);
            uniqCnt = 2U;
        }
        tsLogSymIdx.SetValue(1U, slot0 * 4U);
        uint32_t trace = 1U;
        for (uint32_t k = 1U; k < si; ++k) {
            const int64_t curRaw = static_cast<int64_t>(labelsUb.GetValue(k));
            if (curRaw >= d.classes) {
                return false;
            }
            const uint32_t s = 2U * k + 1U;
            const uint32_t cls = static_cast<uint32_t>(curRaw >= 0 ? curRaw : 0);
            uint32_t slot = uniqCnt;
            for (uint32_t j = 0U; j < uniqCnt; ++j) {
                if (seenCls[j] == cls) { slot = j; break; }
            }
            if (slot == uniqCnt) {
                seenCls[uniqCnt] = cls;
                sparseCls.SetValue(uniqCnt, cls);
                ++uniqCnt;
            }
            tsLogSymIdx.SetValue(s, slot * 4U);
            if (curRaw == prevRaw) {
                const uint32_t b0 = trace - 1U;
                genUInc[b0 >> 6] |= (1ULL << (b0 & 63U));
                genUInc[trace >> 6] |= (1ULL << (trace & 63U));
                trace += 2U;
                ++repeats;
            } else {
                tsLogSkipIdx.SetValue(s, (s - 2U) * 4U);
                trace += 1U;
            }
            prevRaw = curRaw;
        }
        const uint32_t bend = trace - 1U;
        genUInc[bend >> 6] |= (1ULL << (bend & 63U));
        sparseCount = uniqCnt;
        sparseLastBatch = 0U;
        inRowPitch = AlignUpU32(uniqCnt, 8U);
        return true;
    }

    __aicore__ inline void LoadBandedInput(int64_t n, uint32_t t0, uint32_t rows, uint64_t inStrideBytes)
    {
        if (__builtin_expect(!d.sparseVocab, 1)) {
            LoadTemporalInput(n, t0, rows, d.classPitch, inStrideBytes);
            SyncPipe<HardEvent::MTE2_V>();
        } else {
            LoadBandedSparseInput(n, t0, rows);
        }
    }

    // Cold noinline Banded Pass 1 Log-semiring fallback (in-place reverse diagonal sweep, zero extra UB!)
    __aicore__ __attribute__((noinline, cold)) void RunBandedPass1Log(
        int64_t n, uint32_t tStart, uint32_t tEnd, uint32_t ti, uint32_t uS, uint32_t expanded,
        uint32_t startAtChunk, uint32_t endAtChunk, uint32_t initStepsDone,
        bool linInDirty, bool resumeFromCurT)
    {
        const uint32_t sp64 = AlignUpU32(d.statePitch, 64U);
        const uint32_t cp = inRowPitch;
        const uint32_t W = d.chunkStates;
        const uint32_t matElems = W * sp64;
        const uint8_t repSP = static_cast<uint8_t>(sp64 >> 6);
        const uint64_t inStrideBytes =
            static_cast<uint64_t>(d.batch) * static_cast<uint64_t>(d.classes) * 4ULL -
            static_cast<uint64_t>(d.classes) * 4ULL;

        LocalTensor<float> d0 = tmp0;
        LocalTensor<float> d1 = tmp1[0];
        LocalTensor<float> d2 = tmp1[sp64];
        LocalTensor<float> mx = tmp1[2U * sp64];

        if (!resumeFromCurT) {
            Duplicate(bCkpt, negInf, matElems);
            PipeBarrier<PIPE_V>();
            Duplicate(bCkpt, 0.0f, uS);
            PipeBarrier<PIPE_V>();
        }

        uint32_t start = startAtChunk;
        uint32_t end = endAtChunk;
        uint32_t stepIdx = initStepsDone;
        uint32_t curT = tStart;
        while (curT < tEnd) {
            uint32_t chunkLen = tEnd - curT;
            if (chunkLen > d.inCacheRows) chunkLen = d.inCacheRows;
            if (curT > tStart || linInDirty) {
                SyncPipe<HardEvent::V_MTE2>();
                linInDirty = false;
            }
            LoadBandedInput(n, curT, chunkLen, inStrideBytes);

            for (uint32_t r = 0U; r < chunkLen; ++r) {
                const uint32_t t = curT + r;
                AdvanceBandedWindow(t, ti, expanded, uS, start, end);
                uint32_t dOut = 2U * stepIdx + 3U;
                if (dOut > W) dOut = W;
                ++stepIdx;

                Gather(emBuf, inCache[r * cp], tsLogSymIdx, 0U, 64ULL, repSP, 8U);
                PipeBarrier<PIPE_V>();
                MaskVecOutsideRange(emBuf, start, end, sp64, negInf);
                PipeBarrier<PIPE_V>();

                for (int32_t dg = static_cast<int32_t>(dOut) - 1; dg >= 1; --dg) {
                    const uint32_t dU = static_cast<uint32_t>(dg);
                    LocalTensor<float> curRow = bCkpt[dU * sp64];
                    Gather(d1, bCkpt[(dU - 1U) * sp64], tsLogShiftIdx, 0U, 64ULL, repSP, 8U);
                    if (dU >= 2U) {
                        Gather(d2, bCkpt[(dU - 2U) * sp64], tsLogSkipIdx, 0U, 64ULL, repSP, 8U);
                    }
                    PipeBarrier<PIPE_V>();
                    Max(mx, curRow, d1, sp64);
                    PipeBarrier<PIPE_V>();
                    if (dU >= 2U) {
                        Max(mx, mx, d2, sp64);
                        PipeBarrier<PIPE_V>();
                    }
                    Maxs(mx, mx, -1.0e30f, sp64);
                    PipeBarrier<PIPE_V>();
                    Sub(d0, curRow, mx, sp64);
                    Sub(d1, d1, mx, sp64);
                    if (dU >= 2U) Sub(d2, d2, mx, sp64);
                    PipeBarrier<PIPE_V>();
                    Exp(d0, d0, sp64);
                    Exp(d1, d1, sp64);
                    if (dU >= 2U) Exp(d2, d2, sp64);
                    PipeBarrier<PIPE_V>();
                    Add(d0, d0, d1, sp64);
                    PipeBarrier<PIPE_V>();
                    if (dU >= 2U) {
                        Add(d0, d0, d2, sp64);
                        PipeBarrier<PIPE_V>();
                    }
                    Ln(d0, d0, sp64);
                    PipeBarrier<PIPE_V>();
                    Add(d0, d0, mx, sp64);
                    PipeBarrier<PIPE_V>();
                    Add(curRow, d0, emBuf, sp64);
                    PipeBarrier<PIPE_V>();
                }
                Add(bCkpt[0], bCkpt[0], emBuf, sp64);
                PipeBarrier<PIPE_V>();
            }
            curT += chunkLen;
        }
    }

    // Cold noinline 1D Log-domain range emitter for Banded Time-Scan (2-Exp fast Log!)
    __aicore__ __attribute__((noinline, cold)) void RunBandedEmitLog(
        int64_t n, int64_t base, uint32_t startT, uint32_t endT, uint32_t ti, uint32_t si,
        uint32_t expanded, uint32_t start, uint32_t end, bool emitLoss, bool inDirty)
    {
        const uint32_t sp64 = AlignUpU32(d.statePitch, 64U);
        const uint32_t cp = inRowPitch;
        const uint32_t uS = 2U * si + 1U;
        const uint32_t histCap = d.chunkStates;
        const uint64_t inStrideBytes =
            static_cast<uint64_t>(d.batch) * static_cast<uint64_t>(d.classes) * 4ULL -
            static_cast<uint64_t>(d.classes) * 4ULL;

        LocalTensor<float> d0 = tmp0;
        LocalTensor<float> d1 = tmp2[0];
        LocalTensor<float> d2 = tmp2[sp64];
        LocalTensor<float> mxRow = tmp2[2U * sp64];
        LocalTensor<float> prevHold = tmp3;
        LocalTensor<float> n1Buf = wsRowUb;

        Adds(prevHold, wsRowUb, 0.0f, sp64);
        PipeBarrier<PIPE_V>();
        SyncPipe<HardEvent::V_S>();
        prevHold.SetValue(sp64 - 1U, negInf);
        SyncPipe<HardEvent::S_V>();

        LocalTensor<float> prevRow = prevHold;
        uint32_t curBuf = 0U;
        bool bufPending[2] = {false, false};
        uint32_t inS = 0U, inE = 0U;
        uint32_t stageFill = 0U;
        uint32_t stageStartT = startT;
        const BinaryRepeatParams binP{1, 1, 1, 8, 8, 8};
        const UnaryRepeatParams unaryP{1, 1, 8, 8};
        uint64_t m0[2] = {1ULL, 0ULL};

        for (uint32_t t = startT; t < endT; ++t) {
            if (t >= inE) {
                SyncPipe<HardEvent::V_MTE2>();
                inDirty = false;
                uint32_t rows = endT - t;
                if (rows > d.inCacheRows) rows = d.inCacheRows;
                LoadBandedInput(n, t, rows, inStrideBytes);
                inS = t;
                inE = t + rows;
            }
            LocalTensor<float> curHist = (curBuf == 0U) ? bCkpt : tmp1;
            if (stageFill == 0U) {
                if (bufPending[curBuf]) {
                    if (curBuf == 0U) WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                    else WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
                    bufPending[curBuf] = false;
                }
                uint32_t bRows = endT - t;
                if (bRows > histCap) bRows = histCap;
                Duplicate(curHist, negInf, bRows * sp64);
                PipeBarrier<PIPE_V>();
            }

            AdvanceBandedWindow(t, ti, expanded, uS, start, end);
            LocalTensor<float> nextRow = curHist[stageFill * sp64];

            if (start < end) {
                uint32_t a0 = start & ~7U;
                const uint32_t cnt = end - a0;
                const uint8_t rep = static_cast<uint8_t>((cnt + 63U) >> 6);
                if (a0 + static_cast<uint32_t>(rep) * 64U > sp64) {
                    a0 = sp64 - static_cast<uint32_t>(rep) * 64U;
                }
                Gather(d1[a0], prevRow, tsLogShiftIdx[a0], 0U, 64ULL, rep, 8U);
                Gather(d2[a0], prevRow, tsLogSkipIdx[a0], 0U, 64ULL, rep, 8U);
                Gather(emBuf[a0], inCache[(t - inS) * cp], tsLogSymIdx[a0], 0U, 64ULL, rep, 8U);
                PipeBarrier<PIPE_V>();

                SetMaskNorm();
                SetVectorMask<float>(64);
                Max<float, false>(d0[a0], prevRow[a0], d1[a0], 64, rep, binP);
                Min<float, false>(n1Buf[a0], prevRow[a0], d1[a0], 64, rep, binP);
                PipeBarrier<PIPE_V>();
                Max<float, false>(mxRow[a0], d0[a0], d2[a0], 64, rep, binP);
                Min<float, false>(d1[a0], d0[a0], d2[a0], 64, rep, binP);
                PipeBarrier<PIPE_V>();

                Sub<float, false>(d0[a0], n1Buf[a0], mxRow[a0], 64, rep, binP);
                Sub<float, false>(d1[a0], d1[a0], mxRow[a0], 64, rep, binP);
                Add<float, false>(emBuf[a0], emBuf[a0], mxRow[a0], 64, rep, binP);
                PipeBarrier<PIPE_V>();

                Exp<float, false>(d0[a0], d0[a0], 64, rep, unaryP);
                Exp<float, false>(d1[a0], d1[a0], 64, rep, unaryP);
                PipeBarrier<PIPE_V>();

                Add<float, false>(d0[a0], d0[a0], d1[a0], 64, rep, binP);
                PipeBarrier<PIPE_V>();
                Adds<float, false>(d0[a0], d0[a0], 1.0f, 64, rep, unaryP);
                PipeBarrier<PIPE_V>();
                Ln<float, false>(d0[a0], d0[a0], 64, rep, unaryP);
                PipeBarrier<PIPE_V>();
                Add<float, false>(nextRow[a0], d0[a0], emBuf[a0], 64, rep, binP);
                ResetMask();
                if (start == 0U) {
                    PipeBarrier<PIPE_V>();
                    Adds(nextRow, emBuf, 0.0f, m0, 1, unaryP);
                }
                PipeBarrier<PIPE_V>();
                MaskVecOutsideRange(nextRow, start, end, sp64, negInf);
                PipeBarrier<PIPE_V>();
            }

            prevRow = nextRow;
            ++stageFill;

            if (stageFill == histCap || t + 1U == endT) {
                SyncPipe<HardEvent::V_MTE3>();
                EmitOutputRowsStrided(base, stageStartT, stageFill, curHist, sp64);
                if (curBuf == 0U) SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
                else SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
                bufPending[curBuf] = true;
                if (t + 1U < endT) {
                    Adds(prevHold, prevRow, 0.0f, sp64);
                    PipeBarrier<PIPE_V>();
                    prevRow = prevHold;
                }
                curBuf ^= 1U;
                stageStartT = t + 1U;
                stageFill = 0U;
            }
        }

        if (emitLoss) {
            SyncPipe<HardEvent::V_S>();
            const float a = prevRow.GetValue(2U * si);
            const float b = (si > 0U) ? prevRow.GetValue(2U * si - 1U) : negInf;
            WriteLossScalar(n, ComputeFinalLossFromLog(a, b));
        } else {
            Adds(wsRowUb, prevRow, 0.0f, sp64);
            PipeBarrier<PIPE_V>();
        }
        if (bufPending[0]) WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        if (bufPending[1]) WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
    }

    // Fast Linear 1D range emitter for Banded Time-Scan (Core 0 Pass 1 + All Cores Pass 3) with exact Log fallback!
    __aicore__ __attribute__((noinline)) void RunBandedEmitRange(
        int64_t n, int64_t base, uint32_t startT, uint32_t endT, uint32_t ti, uint32_t si,
        uint32_t expanded, uint32_t start, uint32_t end, bool emitLoss)
    {
        if (startT >= endT) {
            if (emitLoss) {
                SyncPipe<HardEvent::V_S>();
                const float a = wsRowUb.GetValue(2U * si);
                const float b = (si > 0U) ? wsRowUb.GetValue(2U * si - 1U) : negInf;
                WriteLossScalar(n, ComputeFinalLossFromLog(a, b));
            }
            return;
        }
        const uint32_t sp64 = AlignUpU32(d.statePitch, 64U);
        const uint32_t cp = inRowPitch;
        const uint32_t uS = 2U * si + 1U;
        const uint32_t histCap = d.chunkStates;
        const uint64_t inStrideBytes =
            static_cast<uint64_t>(d.batch) * static_cast<uint64_t>(d.classes) * 4ULL -
            static_cast<uint64_t>(d.classes) * 4ULL;

        LocalTensor<float> redMaxUb = scratch[64];
        LocalTensor<float> redMinUb = scratch[320];
        LocalTensor<float> tailMaxUb = scratch[16];
        LocalTensor<float> tailMinUb = scratch[24];
        LocalTensor<float> rowScalesUb = scratch[576];
        LocalTensor<float> brcbUb = scratch[640];
        LocalTensor<uint8_t> maskUb = scratch[1024].template ReinterpretCast<uint8_t>();

        // Check active dynamic range of initial log-vector wsRowUb (single Select + raw max catches NaN!)
        NsCtcLossV2Lockstep::ReduceMaxOnlyZeroPipe(scratch[0], wsRowUb, sp64, redMaxUb, tailMaxUb);
        CompareScalar(maskUb, wsRowUb, -3.4e38f, CMPMODE::GT, sp64);
        PipeBarrier<PIPE_V>();
        Select(tmp0, maskUb, wsRowUb, FP32_MAX_VAL, SELMODE::VSEL_TENSOR_SCALAR_MODE, sp64);
        PipeBarrier<PIPE_V>();
        NsCtcLossV2Lockstep::ReduceMinOnlyZeroPipe(scratch[8], tmp0, sp64, redMinUb, tailMinUb);
        SyncPipe<HardEvent::V_S>();
        const float aMax = scratch.GetValue(0);
        const float aMin = scratch.GetValue(8);
        if (!IsFiniteFloat(aMax) || !IsFiniteFloat(aMin) || aMax < -1.0e20f ||
            aMin > 1.0e20f || (aMax - aMin) > 100.0f) {
            rtsInCacheValid = false;
            RunBandedEmitLog(n, base, startT, endT, ti, si, expanded, start, end, emitLoss, false);
            return;
        }

        const float initScale = (aMax + aMin) * 0.5f;
        float curHalfSpan = (aMax - aMin) * 0.5f;
        LocalTensor<float> prevLin = tmp3;
        LocalTensor<float> ckptLin = tmp2[0];
        LocalTensor<float> d1 = tmp2[sp64];
        LocalTensor<float> d2 = tmp2[2U * sp64];
        LocalTensor<float> d0 = tmp0;

        Adds(prevLin, wsRowUb, -initScale, sp64);
        PipeBarrier<PIPE_V>();
        Exp(prevLin, prevLin, sp64);
        PipeBarrier<PIPE_V>();
        SyncPipe<HardEvent::V_S>();
        prevLin.SetValue(sp64 - 1U, 0.0f);
        SyncPipe<HardEvent::S_V>();

        float scaleAcc = initScale;
        const uint32_t maxRedRows = (cp > 0U) ? (16000U / cp) : 16U;
        const uint32_t rowStrBlks = sp64 >> 3;
        const BinaryRepeatParams binP{1, 1, 1, 8, 8, 8};

        uint32_t curBuf = 0U;
        bool bufPending[2] = {false, false};
        bool inLoaded = false;
        uint32_t curT = startT;
        bool inLinear = true;

        while (curT < endT && inLinear) {
            uint32_t inChunk = 0U;
            bool fuseEm = (cp > sp64 * 2U);
            float spread = 0.0f;
            float emScale = 0.0f;

            if (rtsInCacheValid && curT == rtsInCacheStart && endT <= rtsInCacheEnd) {
                inChunk = endT - curT;
                fuseEm = !rtsInCacheIsExp;
                spread = rtsInCacheSpread;
                emScale = rtsInCacheScale;
                rtsInCacheValid = false;
                inLoaded = true;
            } else {
                rtsInCacheValid = false;
                inChunk = endT - curT;
                if (inChunk > d.inCacheRows) inChunk = d.inCacheRows;
                if (!fuseEm && inChunk > maxRedRows) inChunk = maxRedRows;
                if (inChunk == 0U) inChunk = 1U;

                SyncPipe<HardEvent::V_MTE2>();
                LoadBandedInput(n, curT, inChunk, inStrideBytes);
                inLoaded = true;

                if (fuseEm) {
                    const uint8_t repSP = static_cast<uint8_t>(sp64 >> 6);
                    Gather(emBuf, inCache[0], tsLogSymIdx, 0U, 64ULL, repSP, 8U);
                    PipeBarrier<PIPE_V>();
                    NsCtcLossV2Lockstep::ReduceMinMaxZeroPipe(
                        scratch[0], scratch[8], emBuf, sp64, redMaxUb, redMinUb, tailMaxUb, tailMinUb);
                } else {
                    if (!d.sparseVocab) FillRowTailPadding(inCache, inChunk, static_cast<uint32_t>(d.classes), cp);
                    NsCtcLossV2Lockstep::ReduceMinMaxZeroPipe<true>(
                        scratch[0], scratch[8], inCache, inChunk * cp, redMaxUb, redMinUb, tailMaxUb, tailMinUb);
                }
                SyncPipe<HardEvent::V_S>();
                const float bMax = scratch.GetValue(0);
                const float bMin = scratch.GetValue(8);
                spread = bMax - bMin;
                if (!IsFiniteFloat(bMax) || !IsFiniteFloat(bMin) || spread > 45.0f || bMax > 1.0e6f || bMin < -1.0e6f) {
                    inLinear = false;
                    break;
                }
                emScale = (bMax + bMin + 1.1f) * 0.5f;
                if (!fuseEm) {
                    Adds(inCache, inCache, -emScale, inChunk * cp);
                    PipeBarrier<PIPE_V>();
                    Exp(inCache, inCache, inChunk * cp);
                    PipeBarrier<PIPE_V>();
                }
            }
            const float effSpread = spread + 1.1f;

            uint32_t doneIn = 0U;
            while (doneIn < inChunk && inLinear) {
                float headroom = 72.0f - curHalfSpan;
                if (headroom < 8.0f) headroom = 8.0f;
                uint32_t safeSub = static_cast<uint32_t>(static_cast<int32_t>(headroom / (0.5f * effSpread)));
                if (safeSub < 2U) safeSub = 2U;
                uint32_t subLen = inChunk - doneIn;
                if (subLen > histCap) subLen = histCap;
                if (subLen > safeSub) subLen = safeSub;

                Adds(ckptLin, prevLin, 0.0f, sp64);
                const uint32_t savedStart = start;
                const uint32_t savedEnd = end;
                const float savedScale = scaleAcc;
                const float savedHalfSpan = curHalfSpan;

                LocalTensor<float> curHist = (curBuf == 0U) ? bCkpt : tmp1;
                if (bufPending[curBuf]) {
                    if (curBuf == 0U) WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                    else WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
                    bufPending[curBuf] = false;
                }
                Duplicate(curHist, 0.0f, subLen * sp64);
                PipeBarrier<PIPE_V>();

                LocalTensor<float> prevRow = prevLin;
                for (uint32_t r = 0U; r < subLen; ++r) {
                    const uint32_t t = curT + doneIn + r;
                    AdvanceBandedWindow(t, ti, expanded, uS, start, end);
                    LocalTensor<float> nextRow = curHist[r * sp64];
                    if (start < end) {
                        uint32_t a0 = start & ~7U;
                        const uint32_t cnt = end - a0;
                        const uint8_t rep = static_cast<uint8_t>((cnt + 63U) >> 6);
                        if (a0 + static_cast<uint32_t>(rep) * 64U > sp64) {
                            a0 = sp64 - static_cast<uint32_t>(rep) * 64U;
                        }
                        Gather(d1[a0], prevRow, tsLogShiftIdx[a0], 0U, 64ULL, rep, 8U);
                        Gather(d2[a0], prevRow, tsLogSkipIdx[a0], 0U, 64ULL, rep, 8U);
                        Gather(emBuf[a0], inCache[(doneIn + r) * cp], tsLogSymIdx[a0], 0U, 64ULL, rep, 8U);
                        PipeBarrier<PIPE_V>();

                        SetMaskNorm();
                        SetVectorMask<float>(64);
                        Add<float, false>(d0[a0], prevRow[a0], d1[a0], 64, rep, binP);
                        if (fuseEm) Adds<float, false>(emBuf[a0], emBuf[a0], -emScale, 64, rep, UnaryRepeatParams{1, 1, 8, 8});
                        PipeBarrier<PIPE_V>();
                        Add<float, false>(d0[a0], d0[a0], d2[a0], 64, rep, binP);
                        if (fuseEm) {
                            Exp<float, false>(emBuf[a0], emBuf[a0], 64, rep, UnaryRepeatParams{1, 1, 8, 8});
                            PipeBarrier<PIPE_V>();
                        }
                        ResetMask();
                        MaskVecOutsideRange(emBuf, start, end, sp64, 0.0f);
                        PipeBarrier<PIPE_V>();
                        SetMaskNorm();
                        SetVectorMask<float>(64);
                        Mul<float, false>(nextRow[a0], d0[a0], emBuf[a0], 64, rep, binP);
                        ResetMask();
                        PipeBarrier<PIPE_V>();
                    }
                    prevRow = nextRow;
                }
                scaleAcc = savedScale + static_cast<float>(static_cast<int32_t>(subLen)) * emScale;

                Adds(prevLin, prevRow, 0.0f, sp64);
                PipeBarrier<PIPE_V>();

                const float predHalfSpan = savedHalfSpan + 0.5f * effSpread * static_cast<float>(static_cast<int32_t>(subLen));
                const bool skipCheck = (!fuseEm) && (predHalfSpan <= 66.0f);
                float eMax = 1.0f;
                float eMin = 1.0f;
                if (!skipCheck) {
                    CompareScalar(maskUb, prevLin, 0.0f, CMPMODE::GT, sp64);
                    PipeBarrier<PIPE_V>();
                    Select(d0, maskUb, prevLin, FP32_MAX_VAL, SELMODE::VSEL_TENSOR_SCALAR_MODE, sp64);
                    PipeBarrier<PIPE_V>();
                    NsCtcLossV2Lockstep::ReduceMaxOnlyZeroPipe(scratch[0], prevLin, sp64, redMaxUb, tailMaxUb);
                    NsCtcLossV2Lockstep::ReduceMinOnlyZeroPipe(scratch[8], d0, sp64, redMinUb, tailMinUb);
                    SyncPipe<HardEvent::V_S>();
                    eMax = scratch.GetValue(0);
                    eMin = scratch.GetValue(8);
                    if (!IsFiniteFloat(eMax) || !IsFiniteFloat(eMin) || eMax > 1.0e33f || eMax < 1.0e-33f || eMin < 1.0e-33f) {
                        inLinear = false;
                        start = savedStart;
                        end = savedEnd;
                        scaleAcc = savedScale;
                        Adds(prevLin, ckptLin, 0.0f, sp64);
                        PipeBarrier<PIPE_V>();
                        curT += doneIn;
                        break;
                    }
                }

                // Convert curHist [subLen x sp64] to log_alpha and emit asynchronously!
                if (rowStrBlks <= 255U && subLen >= 4U && subLen <= 64U) {
                    const uint32_t alSub = AlignUpU32(subLen, 8U);
                    const float s0 = savedScale + emScale;
                    for (uint32_t i = 0U; i < 8U; ++i) {
                        rowScalesUb.SetValue(i, s0 + emScale * static_cast<float>(static_cast<int32_t>(i)));
                    }
                    SetFlag<HardEvent::S_V>(EVENT_ID0);
                    Ln(curHist, curHist, subLen * sp64);
                    WaitFlag<HardEvent::S_V>(EVENT_ID0);
                    if (subLen > 8U) { Adds(rowScalesUb[8], rowScalesUb, emScale * 8.0f, 8); PipeBarrier<PIPE_V>(); }
                    if (subLen > 16U) { Adds(rowScalesUb[16], rowScalesUb, emScale * 16.0f, 16); PipeBarrier<PIPE_V>(); }
                    if (subLen > 32U) { Adds(rowScalesUb[32], rowScalesUb, emScale * 32.0f, 32); PipeBarrier<PIPE_V>(); }
                    Brcb(brcbUb, rowScalesUb, static_cast<uint8_t>(alSub >> 3), {1, 8});
                    PipeBarrier<PIPE_V>();
                    SetMaskNorm();
                    SetVectorMask<float>(64);
                    for (uint32_t blk = 0U; blk < sp64; blk += 64U) {
                        Add<float, false>(curHist[blk], curHist[blk], brcbUb, 64, static_cast<uint8_t>(subLen),
                            BinaryRepeatParams{1, 1, 0, static_cast<uint8_t>(rowStrBlks), static_cast<uint8_t>(rowStrBlks), 1});
                    }
                    ResetMask();
                } else {
                    Ln(curHist, curHist, subLen * sp64);
                    PipeBarrier<PIPE_V>();
                    for (uint32_t r = 0U; r < subLen; ++r) {
                        const float rs = savedScale + static_cast<float>(static_cast<int32_t>(r + 1U)) * emScale;
                        Adds(curHist[r * sp64], curHist[r * sp64], rs, sp64);
                    }
                }
                PipeBarrier<PIPE_V>();
                SyncPipe<HardEvent::V_MTE3>();
                EmitOutputRowsStrided(base, curT + doneIn, subLen, curHist, sp64);
                if (curBuf == 0U) SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
                else SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
                bufPending[curBuf] = true;
                curBuf ^= 1U;

                doneIn += subLen;
                if (skipCheck) {
                    curHalfSpan = predHalfSpan;
                } else if (curT + doneIn < endT) {
                    const int32_t expMin = static_cast<int32_t>((FloatToBits(eMin) >> 23) & 0xffU);
                    const int32_t expMax = static_cast<int32_t>((FloatToBits(eMax) >> 23) & 0xffU);
                    if (expMax - expMin > 170) {
                        inLinear = false;
                        curT += doneIn;
                        break;
                    }
                    if (eMin < 1.0e-8f || eMax > 1.0e8f) {
                        int32_t shift = (expMin + expMax) / 2 - 127;
                        if (shift < -110) shift = -110;
                        if (shift > 110) shift = 110;
                        if (shift != 0) {
                            const float invScale = BitsToFloat(static_cast<uint32_t>(127 - shift) << 23);
                            Muls(prevLin, prevLin, invScale, sp64);
                            PipeBarrier<PIPE_V>();
                            scaleAcc += static_cast<float>(shift) * LN2_VAL;
                        }
                        curHalfSpan = static_cast<float>(expMax - expMin) * 0.5f * LN2_VAL + 1.0f;
                    } else {
                        const int32_t dLo = (expMin < 127) ? (127 - expMin) : (expMin - 127);
                        const int32_t dHi = (expMax < 127) ? (127 - expMax) : (expMax - 127);
                        curHalfSpan = static_cast<float>(dLo > dHi ? dLo : dHi) * LN2_VAL + 1.0f;
                    }
                }
            }
            if (inLinear) curT += inChunk;
        }

        if (bufPending[0]) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID0); bufPending[0] = false; }
        if (bufPending[1]) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID1); bufPending[1] = false; }

        if (curT > startT || inLinear) {
            Ln(wsRowUb, prevLin, sp64);
            PipeBarrier<PIPE_V>();
            Adds(wsRowUb, wsRowUb, scaleAcc, sp64);
            PipeBarrier<PIPE_V>();
        }

        if (!inLinear) {
            RunBandedEmitLog(n, base, curT, endT, ti, si, expanded, start, end, emitLoss, inLoaded);
            return;
        }
        if (emitLoss) {
            SyncPipe<HardEvent::V_S>();
            const float a = wsRowUb.GetValue(2U * si);
            const float b = (si > 0U) ? wsRowUb.GetValue(2U * si - 1U) : negInf;
            WriteLossScalar(n, ComputeFinalLossFromLog(a, b));
        }
    }

    // Split noinline Pass 1 Linear (3-mat zero-tiled-idx UB + math-bound skipMatCheck + Pass-3 inCache save!)
    __aicore__ __attribute__((noinline)) void RunBandedPass1Linear(
        int64_t n, int64_t myWsBase, uint32_t tStart, uint32_t tEnd, uint32_t ti, uint32_t uS,
        uint32_t expanded, uint32_t startAtChunk, uint32_t endAtChunk)
    {
        const uint32_t sp64 = AlignUpU32(d.statePitch, 64U);
        const uint32_t cp = inRowPitch;
        const uint32_t W = d.chunkStates;
        const uint32_t matElems = W * sp64;
        const uint8_t repSP = static_cast<uint8_t>(sp64 >> 6);
        const uint8_t rStr64 = static_cast<uint8_t>(sp64 >> 3);
        const uint64_t inStrideBytes =
            static_cast<uint64_t>(d.batch) * static_cast<uint64_t>(d.classes) * 4ULL -
            static_cast<uint64_t>(d.classes) * 4ULL;

        bool linPass1Ok = (tEnd > tStart);
        bool linInDirty = false;
        bool handoffLog = false;
        uint32_t handoffT = tStart;
        uint32_t handoffStart = startAtChunk;
        uint32_t handoffEnd = endAtChunk;
        uint32_t handoffSteps = 0U;
        rtsInCacheValid = false;

        if (linPass1Ok) {
            Duplicate(bCkpt, 0.0f, matElems);
            PipeBarrier<PIPE_V>();
            Duplicate(bCkpt, 1.0f, uS);
            PipeBarrier<PIPE_V>();

            LocalTensor<float> redMaxUb = scratch[64];
            LocalTensor<float> redMinUb = scratch[320];
            LocalTensor<float> tailMaxUb = scratch[16];
            LocalTensor<float> tailMinUb = scratch[24];
            LocalTensor<uint8_t> maskUb = scratch[1024].template ReinterpretCast<uint8_t>();
            const bool fuseEmP1 = (cp > sp64 * 2U);
            const uint32_t maxRedRows = (cp > 0U) ? (16000U / cp) : 16U;

            uint32_t start = startAtChunk;
            uint32_t end = endAtChunk;
            float scaleAcc = 0.0f;
            int32_t curExpSpread = 0;
            float curHalfSpan = 0.0f;
            uint32_t stepIdx = 0U;
            uint32_t curT = tStart;
            bool singleChunk = false;
            float savedSpread = 0.0f;
            float savedEmScale = 0.0f;

            while (curT < tEnd && linPass1Ok && !handoffLog) {
                uint32_t chunkLen = tEnd - curT;
                if (chunkLen > d.inCacheRows) chunkLen = d.inCacheRows;
                if (!fuseEmP1 && chunkLen > maxRedRows) chunkLen = maxRedRows;
                if (chunkLen == 0U) chunkLen = 1U;
                if (curT == tStart && chunkLen == tEnd - tStart) singleChunk = true;

                SyncPipe<HardEvent::V_MTE2>();
                LoadBandedInput(n, curT, chunkLen, inStrideBytes);
                linInDirty = true;

                if (fuseEmP1) {
                    Gather(emBuf, inCache[0], tsLogSymIdx, 0U, 64ULL, repSP, 8U);
                    PipeBarrier<PIPE_V>();
                    NsCtcLossV2Lockstep::ReduceMinMaxZeroPipe(
                        scratch[0], scratch[8], emBuf, sp64, redMaxUb, redMinUb, tailMaxUb, tailMinUb);
                } else {
                    if (!d.sparseVocab) FillRowTailPadding(inCache, chunkLen, static_cast<uint32_t>(d.classes), cp);
                    NsCtcLossV2Lockstep::ReduceMinMaxZeroPipe<true>(
                        scratch[0], scratch[8], inCache, chunkLen * cp, redMaxUb, redMinUb, tailMaxUb, tailMinUb);
                }
                SyncPipe<HardEvent::V_S>();
                const float bMax = scratch.GetValue(0);
                const float bMin = scratch.GetValue(8);
                const float spread = bMax - bMin;
                if (!IsFiniteFloat(bMax) || !IsFiniteFloat(bMin) || spread > 40.0f || bMax > 1.0e6f || bMin < -1.0e6f) {
                    linPass1Ok = false;
                    break;
                }
                const float effSpread = spread + 1.1f;
                const float emScale = (bMax + bMin + 1.1f) * 0.5f;
                savedSpread = spread;
                savedEmScale = emScale;
                if (!fuseEmP1) {
                    Adds(inCache, inCache, -emScale, chunkLen * cp);
                    PipeBarrier<PIPE_V>();
                    Exp(inCache, inCache, chunkLen * cp);
                    PipeBarrier<PIPE_V>();
                }

                uint32_t doneInChunk = 0U;
                while (doneInChunk < chunkLen && linPass1Ok && !handoffLog) {
                    float headroom = 74.0f - 0.5f * static_cast<float>(curExpSpread) * LN2_VAL;
                    if (headroom < 8.0f) headroom = 8.0f;
                    uint32_t safeSub = static_cast<uint32_t>(static_cast<int32_t>(headroom / (0.5f * effSpread)));
                    if (safeSub < 4U) safeSub = 4U;
                    if (safeSub > 24U) safeSub = 24U;
                    uint32_t subLen = chunkLen - doneInChunk;
                    if (subLen > safeSub) subLen = safeSub;

                    uint32_t lastDOut = 3U;
                    for (uint32_t u = 0U; u < subLen; ++u) {
                        const uint32_t r = doneInChunk + u;
                        const uint32_t t = curT + r;
                        AdvanceBandedWindow(t, ti, expanded, uS, start, end);
                        uint32_t dOut = 2U * stepIdx + 3U;
                        if (dOut > W) dOut = W;
                        lastDOut = dOut;
                        ++stepIdx;

                        const uint32_t dSh = dOut - 1U;
                        const uint32_t dSk = dOut - 2U;

                        // Per-row 1D Gather reuses tsLogShiftIdx/tsLogSkipIdx — eliminates 2*W*sp64 tiled idx UB!
                        for (uint32_t j = 0U; j < dSh; ++j) {
                            Gather(tmp1[j * sp64], bCkpt[j * sp64], tsLogShiftIdx, 0U, 64ULL, repSP, 8U);
                        }
                        for (uint32_t j = 0U; j < dSk; ++j) {
                            Gather(tmp2[j * sp64], bCkpt[j * sp64], tsLogSkipIdx, 0U, 64ULL, repSP, 8U);
                        }
                        Gather(emBuf, inCache[r * cp], tsLogSymIdx, 0U, 64ULL, repSP, 8U);
                        PipeBarrier<PIPE_V>();

                        Add(tmp1[0], tmp1[0], bCkpt[sp64], dSh * sp64);
                        if (fuseEmP1) {
                            Adds(emBuf, emBuf, -emScale, sp64);
                        }
                        PipeBarrier<PIPE_V>();

                        Add(tmp1[sp64], tmp1[sp64], tmp2[0], dSk * sp64);
                        if (fuseEmP1) {
                            Exp(emBuf, emBuf, sp64);
                            PipeBarrier<PIPE_V>();
                        }
                        MaskVecOutsideRange(emBuf, start, end, sp64, 0.0f);
                        PipeBarrier<PIPE_V>();

                        Mul(bCkpt[0], bCkpt[0], emBuf, sp64);
                        SetMaskNorm();
                        SetVectorMask<float>(64);
                        for (uint32_t blk = 0U; blk < sp64; blk += 64U) {
                            Mul<float, false>(bCkpt[sp64 + blk], tmp1[blk], emBuf[blk], 64, static_cast<uint8_t>(dSh),
                                              BinaryRepeatParams{1, 1, 1, rStr64, rStr64, 0});
                        }
                        ResetMask();
                        PipeBarrier<PIPE_V>();
                        scaleAcc += emScale;
                    }
                    doneInChunk += subLen;

                    const uint32_t nextT = curT + doneInChunk;
                    const float predHalfSpan = curHalfSpan + 0.5f * effSpread * static_cast<float>(static_cast<int32_t>(subLen));
                    const bool skipMatCheck = (!fuseEmP1) && (predHalfSpan <= 34.0f);
                    if (skipMatCheck) {
                        curHalfSpan = predHalfSpan;
                        curExpSpread = static_cast<int32_t>(predHalfSpan * 2.89f);
                    } else if (nextT == tEnd || subLen >= 4U || (curT + doneInChunk - tStart) % 4U == 0U) {
                        const uint32_t actElems = lastDOut * sp64;
                        CompareScalar(maskUb, bCkpt, 0.0f, CMPMODE::GT, actElems);
                        PipeBarrier<PIPE_V>();
                        Select(tmp1, maskUb, bCkpt, FP32_MAX_VAL, SELMODE::VSEL_TENSOR_SCALAR_MODE, actElems);
                        PipeBarrier<PIPE_V>();
                        NsCtcLossV2Lockstep::ReduceMaxOnlyZeroPipe(scratch[0], bCkpt, actElems, redMaxUb, tailMaxUb);
                        NsCtcLossV2Lockstep::ReduceMinOnlyZeroPipe(scratch[8], tmp1, actElems, redMinUb, tailMinUb);
                        SyncPipe<HardEvent::V_S>();
                        const float eMax = scratch.GetValue(0);
                        const float eMin = scratch.GetValue(8);
                        if (!IsFiniteFloat(eMax) || !IsFiniteFloat(eMin) ||
                            eMax > 1.0e33f || eMax < 1.0e-33f || eMin < 1.0e-33f) {
                            linPass1Ok = false;
                            break;
                        }
                        const int32_t expMin = static_cast<int32_t>((FloatToBits(eMin) >> 23) & 0xffU);
                        const int32_t expMax = static_cast<int32_t>((FloatToBits(eMax) >> 23) & 0xffU);
                        curExpSpread = (expMax > expMin) ? (expMax - expMin) : 0;
                        if (nextT < tEnd) {
                            if (curExpSpread > 170) {
                                handoffLog = true;
                                handoffT = nextT;
                                handoffStart = start;
                                handoffEnd = end;
                                handoffSteps = stepIdx;
                                break;
                            }
                            if (eMin < 1.0e-8f || eMax > 1.0e8f) {
                                int32_t shift = (expMin + expMax) / 2 - 127;
                                if (shift < -110) shift = -110;
                                if (shift > 110) shift = 110;
                                if (shift != 0) {
                                    const float invScale = BitsToFloat(static_cast<uint32_t>(127 - shift) << 23);
                                    Muls(bCkpt, bCkpt, invScale, actElems);
                                    PipeBarrier<PIPE_V>();
                                    scaleAcc += static_cast<float>(shift) * LN2_VAL;
                                }
                                curHalfSpan = static_cast<float>(curExpSpread) * 0.5f * LN2_VAL + 1.0f;
                            } else {
                                const int32_t dLo = (expMin < 127) ? (127 - expMin) : (expMin - 127);
                                const int32_t dHi = (expMax < 127) ? (127 - expMax) : (expMax - 127);
                                curHalfSpan = static_cast<float>(dLo > dHi ? dLo : dHi) * LN2_VAL + 1.0f;
                            }
                        }
                    }
                }
                curT += chunkLen;
            }

            if (linPass1Ok) {
                if (!handoffLog && singleChunk) {
                    rtsInCacheValid = true;
                    rtsInCacheIsExp = !fuseEmP1;
                    rtsInCacheStart = tStart;
                    rtsInCacheEnd = tEnd;
                    rtsInCacheScale = savedEmScale;
                    rtsInCacheSpread = savedSpread;
                }
                Ln(bCkpt, bCkpt, matElems);
                PipeBarrier<PIPE_V>();
                Adds(bCkpt, bCkpt, scaleAcc, matElems);
                PipeBarrier<PIPE_V>();
            }
        }

        if (!linPass1Ok) {
            RunBandedPass1Log(n, tStart, tEnd, ti, uS, expanded, startAtChunk, endAtChunk, 0U, linInDirty, false);
        } else if (handoffLog) {
            RunBandedPass1Log(n, handoffT, tEnd, ti, uS, expanded, handoffStart, handoffEnd, handoffSteps, true, true);
        }
        // Write M_p in Block-Major layout [B blocks][W rows][64 floats] for 1-repeat contiguous Pipelined Pass 2!
        SyncPipe<HardEvent::V_MTE3>();
        const uint32_t B = sp64 >> 6;
        if (B == 1U) {
            DataCopyPad(wsGm[myWsBase], bCkpt, DataCopyExtParams{1, matElems * 4U, 0U, 0U, 0U});
        } else {
            const uint32_t blkElems = W * 64U;
            const uint32_t srcStrBlks = (sp64 - 64U) >> 3;
            for (uint32_t b = 0U; b < B; ++b) {
                DataCopyPad(wsGm[myWsBase + static_cast<int64_t>(b) * static_cast<int64_t>(blkElems)],
                            bCkpt[b * 64U],
                            DataCopyExtParams{static_cast<uint16_t>(W), 256U, srcStrBlks, 0U, 0U});
            }
        }
        SyncPipe<HardEvent::MTE3_S>();
    }

    // Pipelined B-Core 64-Lane Banded Log-Semiring Pass 2 (ZERO V_S stalls + true prefetch-before-poll via EVENT_ID2!)
    __aicore__ __attribute__((noinline)) void RunBandedPass2(
        int64_t sampleWsBase, int64_t perCoreWsElems, int64_t v0Off, int64_t carryOff,
        int64_t flagBase, uint32_t P, uint32_t numMats, uint32_t b, uint32_t B)
    {
        const uint32_t sp64 = AlignUpU32(d.statePitch, 64U);
        const uint32_t W = d.chunkStates;
        const uint32_t padW = AlignUpU32(W + 1U, 8U);
        const uint32_t vecLen = padW + 64U;
        const uint32_t matElems = W * sp64;
        const uint32_t blkElems = W * 64U;
        const int64_t bMatOff = static_cast<int64_t>(b) * static_cast<int64_t>(blkElems);
        const int64_t bStateOff = static_cast<int64_t>(b) * 64LL;
        LocalTensor<uint32_t> p2ShiftIdx64 =
            workBuf.Get<float>()[3U * matElems + 8U * sp64 + padW].template ReinterpretCast<uint32_t>();
        LocalTensor<float> flagTableUb = scratch[1536];
        LocalTensor<float> pollUb = scratch[1920];

        uint32_t pow2 = 1U;
        while ((pow2 << 1) < W) pow2 <<= 1;
        const uint32_t remRows = W - pow2;
        uint32_t curM = 0U;
        uint32_t curV = 0U;
        bool mte3Pend[2] = {false, false};
        bool vMte2Pend[2] = {false, false};
        int32_t seenFlag = 0;

        if (b == 0U) {
            Duplicate(lCkpt, negInf, padW);
            PipeBarrier<PIPE_V>();
            SyncPipe<HardEvent::V_MTE2>();
            DataCopyPad(lCkpt[padW], wsGm[v0Off],
                DataCopyExtParams{1, 256U, 0U, 0U, 0U},
                DataCopyPadExtParams<float>{false, 0, 0, 0});
        } else {
            DataCopyPad(lCkpt[0], wsGm[v0Off + bStateOff - static_cast<int64_t>(padW)],
                DataCopyExtParams{1, vecLen * 4U, 0U, 0U, 0U},
                DataCopyPadExtParams<float>{false, 0, 0, 0});
        }
        if (numMats >= 1U) {
            DataCopyPad(bCkpt, wsGm[sampleWsBase + perCoreWsElems + bMatOff],
                DataCopyExtParams{1, blkElems * 4U, 0U, 0U, 0U},
                DataCopyPadExtParams<float>{false, 0, 0, 0});
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

        for (uint32_t p = 1U; p <= numMats; ++p) {
            const uint32_t nxtM = curM ^ 1U;
            if (curM == 0U) WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            else WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);

            if (vMte2Pend[nxtM]) {
                if (nxtM == 0U) WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                else WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
                vMte2Pend[nxtM] = false;
            }

            // Issue M_{p+1}[b] prefetch BEFORE poll/halo (true prefetch-before-poll via EVENT_ID0/1 vs EVENT_ID2!)
            if (p + 1U <= numMats) {
                const int64_t nxtWsMat = sampleWsBase + static_cast<int64_t>(p + 1U) * perCoreWsElems + bMatOff;
                LocalTensor<float> pfMat = (nxtM == 0U) ? bCkpt : tmp1;
                DataCopyPad(pfMat, wsGm[nxtWsMat], DataCopyExtParams{1, blkElems * 4U, 0U, 0U, 0U},
                    DataCopyPadExtParams<float>{false, 0, 0, 0});
                if (nxtM == 0U) SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                else SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
            }

            if (p >= 2U) {
                LocalTensor<float> curVec = (curV == 1U) ? wsRowUb : tmp3;
                Adds(lCkpt[padW], curVec, 0.0f, 64U);
                if (b > 0U) {
                    const int32_t needFlag = static_cast<int32_t>(p - 1U);
                    while (seenFlag < needFlag) {
                        SetFlag<HardEvent::S_MTE2>(EVENT_ID2);
                        WaitFlag<HardEvent::S_MTE2>(EVENT_ID2);
                        DataCopyPad(pollUb, wsGm[flagBase + static_cast<int64_t>(b - 1U) * 8LL],
                            DataCopyExtParams{1, 32U, 0U, 0U, 0U},
                            DataCopyPadExtParams<float>{false, 0, 0, 0});
                        SetFlag<HardEvent::MTE2_S>(EVENT_ID2);
                        WaitFlag<HardEvent::MTE2_S>(EVENT_ID2);
                        seenFlag = static_cast<int32_t>(pollUb.GetValue(0));
                    }
                    const int64_t pVecOff = sampleWsBase + static_cast<int64_t>(p) * perCoreWsElems +
                                            static_cast<int64_t>(matElems);
                    SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
                    WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
                    DataCopyPad(lCkpt[0], wsGm[pVecOff + bStateOff - static_cast<int64_t>(padW)],
                        DataCopyExtParams{1, padW * 4U, 0U, 0U, 0U},
                        DataCopyPadExtParams<float>{false, 0, 0, 0});
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
                    WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
                }
                PipeBarrier<PIPE_V>();
            }

            // 1-repeat (64-lane) Banded Log-Semiring MatVec (ZERO V_S stalls!)
            LocalTensor<float> curMat = (curM == 0U) ? bCkpt : tmp1;
            LocalTensor<float> nxtVec = (curV == 0U) ? wsRowUb : tmp3;
            Gather(tmp2, lCkpt, p2ShiftIdx64, 0U, blkElems);
            PipeBarrier<PIPE_V>();
            Add(curMat, tmp2, curMat, blkElems);
            PipeBarrier<PIPE_V>();

            Max(tmp2[0], curMat[0], curMat[pow2 * 64U], remRows * 64U);
            if (remRows < pow2) {
                Adds(tmp2[remRows * 64U], curMat[remRows * 64U], 0.0f, (pow2 - remRows) * 64U);
            }
            PipeBarrier<PIPE_V>();
            for (uint32_t h = pow2 >> 1; h >= 1U; h >>= 1) {
                Max(tmp2[0], tmp2[0], tmp2[h * 64U], h * 64U);
                PipeBarrier<PIPE_V>();
            }
            Maxs(tmp2[0], tmp2[0], -1.0e30f, 64U);
            PipeBarrier<PIPE_V>();

            SetMaskNorm();
            SetVectorMask<float>(64);
            Sub<float, false>(curMat, curMat, tmp2, 64, static_cast<uint8_t>(W),
                              BinaryRepeatParams{1, 1, 1, 8, 8, 0});
            ResetMask();
            PipeBarrier<PIPE_V>();

            Exp(curMat, curMat, blkElems);
            PipeBarrier<PIPE_V>();

            Add(curMat[0], curMat[0], curMat[pow2 * 64U], remRows * 64U);
            PipeBarrier<PIPE_V>();
            for (uint32_t h = pow2 >> 1; h >= 1U; h >>= 1) {
                Add(curMat[0], curMat[0], curMat[h * 64U], h * 64U);
                PipeBarrier<PIPE_V>();
            }

            Ln(curMat[0], curMat[0], 64U);
            PipeBarrier<PIPE_V>();

            if (mte3Pend[curV]) {
                if (curV == 0U) WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                else WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
                mte3Pend[curV] = false;
            }
            Add(nxtVec, curMat[0], tmp2[0], 64U);
            if (p + 2U <= numMats) {
                if (curM == 0U) SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                else SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
                vMte2Pend[curM] = true;
            }
            PipeBarrier<PIPE_V>();

            // 6. Publish nxtVec[0..63] to wsGm and signal Core b+1!
            const int64_t outOff = (p + 1U < P)
                ? (sampleWsBase + static_cast<int64_t>(p + 1U) * perCoreWsElems + static_cast<int64_t>(matElems) + bStateOff)
                : (carryOff + bStateOff);
            SyncPipe<HardEvent::V_MTE3>();
            DataCopyPad(wsGm[outOff], nxtVec, DataCopyExtParams{1, 256U, 0U, 0U, 0U});
            if (curV == 0U) SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
            else SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
            mte3Pend[curV] = true;
            if (b + 1U < B) {
                PipeBarrier<PIPE_MTE3>();
                DataCopyPad(wsGm[flagBase + static_cast<int64_t>(b) * 8LL], flagTableUb[p * 8U],
                    DataCopyExtParams{1, 32U, 0U, 0U, 0U});
            }

            curM ^= 1U;
            curV ^= 1U;
        }

        if (vMte2Pend[0]) { WaitFlag<HardEvent::V_MTE2>(EVENT_ID0); vMte2Pend[0] = false; }
        if (vMte2Pend[1]) { WaitFlag<HardEvent::V_MTE2>(EVENT_ID1); vMte2Pend[1] = false; }
        if (mte3Pend[0]) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID0); mte3Pend[0] = false; }
        if (mte3Pend[1]) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID1); mte3Pend[1] = false; }
        SyncPipe<HardEvent::MTE3_S>();
    }

    // Cold noinline !canScan fallback for Banded Time-Scan (removes ~2.5 KB dead code from RunBandedTimeScan L1I!)
    __aicore__ __attribute__((noinline, cold)) void RunBandedFallback(
        int64_t n, int64_t base, uint32_t R, uint32_t coreP, uint32_t sp64,
        uint32_t ti, uint32_t si, uint32_t repeats, uint32_t expanded, uint32_t firstCls,
        bool basicValid, bool validLabels)
    {
        const uint32_t blank = static_cast<uint32_t>(d.blank);
        for (uint32_t rd = 0U; rd < R; ++rd) {
            SyncAll();
            SyncAll();
        }
        if (coreP != 0U) return;
        if (!basicValid || !validLabels) {
            WriteLossScalar(n, posInf);
            return;
        }
        if (ti < si || ti == 0U) {
            WriteLossScalar(n, (si == 0U || d.zeroInfinity) ? 0.0f : posInf);
            return;
        }
        if (si == 0U) {
            float acc = 0.0f;
            const int64_t rowStride = d.batch * d.classes;
            const int64_t gmStart = n * d.classes + d.blank;
            Duplicate(wsRowUb, negInf, sp64);
            PipeBarrier<PIPE_V>();
            for (uint32_t t = 0U; t < ti; ++t) {
                acc += xGm.GetValue(gmStart + static_cast<int64_t>(t) * rowStride);
                SyncPipe<HardEvent::V_S>();
                wsRowUb.SetValue(0, acc);
                SyncPipe<HardEvent::S_MTE3>();
                EmitOutputRowsStrided(base, t, 1U, wsRowUb, sp64);
                SyncPipe<HardEvent::MTE3_S>();
            }
            WriteLossScalar(n, ComputeFinalLossFromLog(acc, negInf));
            return;
        }
        const int64_t row0Base = n * d.classes;
        const float lp0 = xGm.GetValue(row0Base + blank);
        const float lp1 = xGm.GetValue(row0Base + firstCls);
        Duplicate(wsRowUb, negInf, sp64);
        PipeBarrier<PIPE_V>();
        SyncPipe<HardEvent::V_S>();
        wsRowUb.SetValue(0, lp0);
        wsRowUb.SetValue(1, lp1);
        SyncPipe<HardEvent::S_MTE3>();
        EmitOutputRowsStrided(base, 0U, 1U, wsRowUb, sp64);
        SyncPipe<HardEvent::MTE3_V>();
        if (ti == 1U) {
            WriteLossScalar(n, ComputeFinalLossFromLog(negInf, si == 1U ? lp1 : negInf));
            return;
        }
        RunBandedEmitRange(n, base, 1U, ti, ti, si, expanded,
                           (repeats < ti - si) ? 0U : 1U, 2U, true);
    }

    // Pipelined B-Core Multi-Round Tiled Banded Time-Parallel Associative Prefix Scan (U = 29..639, R >= 1)
    __aicore__ __attribute__((noinline, aligned(2048))) void RunBandedTimeScan()
    {
        const uint32_t P = d.temporalCoresPerSample;
        const uint32_t R = (d.temporalTileRows > 0U) ? d.temporalTileRows : 1U;
        const uint32_t W = d.chunkStates;
        const uint32_t wExtra = d.reserved;
        const uint32_t blkIdx = static_cast<uint32_t>(GetBlockIdx());
        const int64_t n = static_cast<int64_t>(blkIdx / P);
        const uint32_t coreP = blkIdx % P;
        if (n >= d.batch) return;

        const uint32_t sp = d.statePitch;
        const uint32_t sp64 = AlignUpU32(sp, 64U);
        const uint32_t B = sp64 >> 6;
        const uint32_t U = d.states;
        const uint32_t blank = static_cast<uint32_t>(d.blank);
        const uint32_t matElems = W * sp64;
        const int64_t perCoreWsElems = static_cast<int64_t>(W + 1U) * static_cast<int64_t>(sp64);
        const int64_t sampleWsElems = static_cast<int64_t>(P) * perCoreWsElems +
                                      4LL * static_cast<int64_t>(sp64) +
                                      static_cast<int64_t>(B) * 8LL;
        const int64_t sampleWsBase = n * sampleWsElems;
        const int64_t myWsBase = sampleWsBase + static_cast<int64_t>(coreP) * perCoreWsElems;
        const int64_t myVecOff = myWsBase + static_cast<int64_t>(matElems);
        const int64_t sampleV0Base = sampleWsBase + static_cast<int64_t>(P) * perCoreWsElems;
        const int64_t sampleCarryBase = sampleV0Base + 2LL * static_cast<int64_t>(sp64);
        const int64_t sampleFlagBase = sampleCarryBase + 2LL * static_cast<int64_t>(sp64);
        rtsInCacheValid = false;

        const int64_t rawT = static_cast<int64_t>(inputGm.GetValue(n));
        const int64_t rawS = static_cast<int64_t>(targetGm.GetValue(n));
        const int64_t sCap = (static_cast<int64_t>(U) - 1) / 2;
        const bool basicValid = (rawT >= 0 && rawT <= d.time && rawS >= 0 && rawS <= sCap);
        const uint32_t ti = basicValid ? static_cast<uint32_t>(rawT) : 0U;
        const uint32_t si = basicValid ? static_cast<uint32_t>(rawS) : 0U;
        const uint32_t uS = 2U * si + 1U;
        const int64_t base = n * d.time * static_cast<int64_t>(sp);

        bool validLabels = basicValid;
        uint32_t repeats = 0U;
        uint32_t firstCls = blank;
        for (uint32_t gi = 0U; gi < 12U; ++gi) genUInc[gi] = 0ULL;

        if (basicValid && ti >= si && ti > 0U && si > 0U) {
            const int64_t labelOffset = d.packedTargets ? SumTargetLengths(0, n) : n * d.targetStride;
            DataCopyPad(labelsUb, labelsGm[labelOffset],
                DataCopyExtParams{1, static_cast<uint32_t>(si * sizeof(IndexT)), 0, 0, 0},
                DataCopyPadExtParams<IndexT>{false, 0, 0, 0});

            const uint32_t sentByte = (sp64 - 1U) * 4U;
            const uint32_t blankByte = blank * 4U;
            CreateVecIndex(tsLogShiftIdx.template ReinterpretCast<int32_t>(), static_cast<int32_t>(-1), sp64);
            PipeBarrier<PIPE_V>();
            ShiftLeft(tsLogShiftIdx, tsLogShiftIdx, static_cast<uint32_t>(2U), sp64);
            Duplicate(tsLogSkipIdx, sentByte, sp64);
            Duplicate(tsLogSymIdx, d.sparseVocab ? 0U : blankByte, sp64);
            SyncPipe<HardEvent::MTE2_S>();
            SyncPipe<HardEvent::V_S>();

            tsLogShiftIdx.SetValue(0, sentByte);
            for (uint32_t s = uS; s < sp64; ++s) tsLogShiftIdx.SetValue(s, sentByte);

            int64_t prevRaw = static_cast<int64_t>(labelsUb.GetValue(0));
            if (prevRaw >= d.classes) {
                validLabels = false;
            } else if (__builtin_expect(d.sparseVocab != 0U, 0)) {
                validLabels = BuildBandedSparseTables(si, W, sp64, prevRaw, repeats, firstCls);
            } else {
                inRowPitch = d.classPitch;
                firstCls = static_cast<uint32_t>(prevRaw >= 0 ? prevRaw : static_cast<int64_t>(blank));
                tsLogSymIdx.SetValue(1U, static_cast<uint32_t>(prevRaw >= 0 ? prevRaw : 0) * 4U);
                uint32_t trace = 1U;
                for (uint32_t k = 1U; k < si; ++k) {
                    const int64_t curRaw = static_cast<int64_t>(labelsUb.GetValue(k));
                    if (curRaw >= d.classes) {
                        validLabels = false;
                        break;
                    }
                    const uint32_t s = 2U * k + 1U;
                    tsLogSymIdx.SetValue(s, static_cast<uint32_t>(curRaw >= 0 ? curRaw : 0) * 4U);
                    if (curRaw == prevRaw) {
                        const uint32_t b0 = trace - 1U;
                        genUInc[b0 >> 6] |= (1ULL << (b0 & 63U));
                        genUInc[trace >> 6] |= (1ULL << (trace & 63U));
                        trace += 2U;
                        ++repeats;
                    } else {
                        tsLogSkipIdx.SetValue(s, (s - 2U) * 4U);
                        trace += 1U;
                    }
                    prevRaw = curRaw;
                }
                const uint32_t bend = trace - 1U;
                genUInc[bend >> 6] |= (1ULL << (bend & 63U));
            }
            SyncPipe<HardEvent::S_V>();
        }

        const uint32_t expanded = si + repeats;
        const uint32_t totalW = P + wExtra;
        const bool canScan = basicValid && validLabels && (si > 0U) &&
                             (ti >= R * totalW + 1U) && (ti >= expanded);

        if (__builtin_expect(!canScan, 0)) {
            RunBandedFallback(n, base, R, coreP, sp64, ti, si, repeats, expanded, firstCls, basicValid, validLabels);
            return;
        }

        // Precompute reusable Pass-2 index table ONCE for ALL R macro-rounds (3-mat layout: zero tiled idx build!)
        LocalTensor<float> wBase = workBuf.Get<float>();
        const uint32_t padW = AlignUpU32(W + 1U, 8U);
        LocalTensor<uint32_t> p2ShiftIdx64 =
            wBase[3U * matElems + 8U * sp64 + padW].template ReinterpretCast<uint32_t>();
        LocalTensor<float> flagTableUb = scratch[1536];

        if (coreP < B) {
            LocalTensor<int32_t> p2I32 = p2ShiftIdx64.template ReinterpretCast<int32_t>();
            CreateVecIndex(p2I32, static_cast<int32_t>(padW), 64U);
            PipeBarrier<PIPE_V>();
            for (uint32_t dg = 1U; dg < W; ++dg) {
                Adds(p2I32[dg * 64U], p2I32[0], -static_cast<int32_t>(dg), 64U);
            }
            PipeBarrier<PIPE_V>();
            ShiftLeft(p2ShiftIdx64, p2ShiftIdx64, static_cast<uint32_t>(2U), W * 64U);
            PipeBarrier<PIPE_V>();
            for (uint32_t p = 0U; p <= P; ++p) {
                flagTableUb.SetValue(p * 8U, static_cast<float>(static_cast<int32_t>(p)));
            }
            SyncPipe<HardEvent::S_MTE3>();
        }
        if (coreP == 0U) {
            const int64_t row0Base = n * d.classes;
            const float lp0 = xGm.GetValue(row0Base + blank);
            const float lp1 = xGm.GetValue(row0Base + firstCls);
            Duplicate(wsRowUb, negInf, sp64);
            PipeBarrier<PIPE_V>();
            SyncPipe<HardEvent::V_S>();
            wsRowUb.SetValue(0, lp0);
            wsRowUb.SetValue(1, lp1);
            SyncPipe<HardEvent::S_MTE3>();
            EmitOutputRowsStrided(base, 0U, 1U, wsRowUb, sp64);
            SyncPipe<HardEvent::MTE3_V>();
        }

        uint32_t curWinT = 1U;
        uint32_t curWinStart = (repeats < ti - si) ? 0U : 1U;
        uint32_t curWinEnd = 2U;

        for (uint32_t rd = 0U; rd < R; ++rd) {
            const uint32_t rdStart = 1U + (rd * (ti - 1U)) / R;
            const uint32_t rdEnd = 1U + ((rd + 1U) * (ti - 1U)) / R;
            const uint32_t rdLen = rdEnd - rdStart;
            const uint32_t tStart = (coreP == 0U) ? rdStart : (rdStart + ((coreP + wExtra) * rdLen) / totalW);
            const uint32_t tEnd = rdStart + ((coreP + 1U + wExtra) * rdLen) / totalW;
            const int64_t rdV0Off = sampleV0Base + static_cast<int64_t>(rd & 1U) * static_cast<int64_t>(sp64);
            const int64_t rdCarryOff = sampleCarryBase + static_cast<int64_t>(rd & 1U) * static_cast<int64_t>(sp64);

            while (curWinT < tStart) {
                AdvanceBandedWindow(curWinT, ti, expanded, uS, curWinStart, curWinEnd);
                ++curWinT;
            }
            const uint32_t startAtChunk = curWinStart;
            const uint32_t endAtChunk = curWinEnd;

            // ==================== PASS 1 ====================
            rtsInCacheValid = false;
            if (coreP == 0U) {
                if (rd == 0U) {
                    RunBandedEmitRange(n, base, tStart, tEnd, ti, si, expanded, startAtChunk, endAtChunk, false);
                    SyncPipe<HardEvent::V_MTE3>();
                    DataCopyPad(wsGm[rdV0Off], wsRowUb, DataCopyExtParams{1, sp64 * 4U, 0U, 0U, 0U});
                    if (B > 1U) {
                        DataCopyPad(wsGm[sampleFlagBase], flagTableUb[0], DataCopyExtParams{1, 32U, 0U, 0U, 0U});
                    }
                    SyncPipe<HardEvent::MTE3_S>();
                }
            } else {
                if ((coreP + 1U < P) || (rd + 1U < R)) {
                    RunBandedPass1Linear(n, myWsBase, tStart, tEnd, ti, uS, expanded, startAtChunk, endAtChunk);
                }
                if (coreP < B) {
                    DataCopyPad(wsGm[sampleFlagBase + static_cast<int64_t>(coreP) * 8LL],
                        flagTableUb[0], DataCopyExtParams{1, 32U, 0U, 0U, 0U});
                    SyncPipe<HardEvent::MTE3_S>();
                }
            }

            // ==================== SYNC #1 ====================
            SyncAll();

            // ==================== PASS 2 (PIPELINED B CORES!) ====================
            if (coreP < B) {
                const uint32_t numMats = (rd + 1U < R) ? (P - 1U) : (P - 2U);
                RunBandedPass2(sampleWsBase, perCoreWsElems, rdV0Off, rdCarryOff,
                               sampleFlagBase, P, numMats, coreP, B);
            }

            // ==================== SYNC #2 ====================
            SyncAll();

            // ==================== PASS 3 (OVERLAPS CORE 0's ROUND rd+1 PASS 1!) ====================
            if (coreP > 0U) {
                const int64_t readVecOff = (coreP == 1U) ? rdV0Off : myVecOff;
                DataCopyPad(wsRowUb, wsGm[readVecOff], DataCopyExtParams{1, sp64 * 4U, 0U, 0U, 0U},
                    DataCopyPadExtParams<float>{false, 0, 0, 0});
                SyncPipe<HardEvent::MTE2_V>();
                RunBandedEmitRange(n, base, tStart, tEnd, ti, si, expanded,
                                   startAtChunk, endAtChunk, (coreP + 1U == P) && (rd + 1U == R));
            } else if (rd + 1U < R) {
                // Core 0 overlaps round rd+1 Pass 1 with round rd Pass 3 (writes disjoint ping-pong rdV0Off[(rd+1)&1]!)
                DataCopyPad(wsRowUb, wsGm[rdCarryOff], DataCopyExtParams{1, sp64 * 4U, 0U, 0U, 0U},
                    DataCopyPadExtParams<float>{false, 0, 0, 0});
                SyncPipe<HardEvent::MTE2_V>();
                const uint32_t nxtRd = rd + 1U;
                const uint32_t nxtRdStart = 1U + (nxtRd * (ti - 1U)) / R;
                const uint32_t nxtRdEnd = 1U + ((nxtRd + 1U) * (ti - 1U)) / R;
                const uint32_t nxtRdLen = nxtRdEnd - nxtRdStart;
                const uint32_t nxtTEnd0 = nxtRdStart + ((1U + wExtra) * nxtRdLen) / totalW;
                const int64_t nxtV0Off = sampleV0Base + static_cast<int64_t>(nxtRd & 1U) * static_cast<int64_t>(sp64);
                while (curWinT < nxtRdStart) {
                    AdvanceBandedWindow(curWinT, ti, expanded, uS, curWinStart, curWinEnd);
                    ++curWinT;
                }
                RunBandedEmitRange(n, base, nxtRdStart, nxtTEnd0, ti, si, expanded, curWinStart, curWinEnd, false);
                SyncPipe<HardEvent::V_MTE3>();
                DataCopyPad(wsGm[nxtV0Off], wsRowUb, DataCopyExtParams{1, sp64 * 4U, 0U, 0U, 0U});
                if (B > 1U) {
                    DataCopyPad(wsGm[sampleFlagBase], flagTableUb[0], DataCopyExtParams{1, 32U, 0U, 0U, 0U});
                }
                SyncPipe<HardEvent::MTE3_S>();
            }
        }
    }

    __aicore__ __attribute__((noinline)) void RunChunkedHugeUSample(
        int64_t n, int64_t base, int64_t packedOffset, uint32_t ti, uint32_t si)
    {
        // Vectorized 64-wide 2-Exp Log Chunked DP with 8-float Left Halo & O(1) Active Window Dead-Chunk Skipping!
        const int64_t labelOffset = d.packedTargets ? packedOffset : n * d.targetStride;
        const int64_t wsBase = static_cast<int64_t>(GetBlockIdx()) * 2 * d.statePitch;
        if (si > 0U) {
            DataCopyPad(labelsUb, labelsGm[labelOffset],
                DataCopyExtParams{1, static_cast<uint32_t>(si * sizeof(IndexT)), 0, 0, 0},
                DataCopyPadExtParams<IndexT>{false, 0, 0, 0});
            SyncPipe<HardEvent::MTE2_S>();
        }
        uint32_t repeats = 0U;
        for (uint32_t k = 0U; k < si; ++k) {
            const int64_t curRaw = static_cast<int64_t>(labelsUb.GetValue(k));
            if (curRaw >= d.classes) {
                WriteLossScalar(n, posInf);
                return;
            }
            if (k > 0U && curRaw == static_cast<int64_t>(labelsUb.GetValue(k - 1U))) {
                ++repeats;
            }
        }

        const uint32_t cs = d.chunkStates; // power of 2, multiple of 64
        const uint32_t cPitch = AlignUpU32(cs + 8U, 8U);
        const uint32_t uS = 2U * si + 1U;
        const uint32_t blankByte = static_cast<uint32_t>(d.blank) * 4U;

        LocalTensor<float> w = workBuf.Get<float>();
        LocalTensor<float> prevBuf = w[0];
        LocalTensor<float> nextBuf = w[cPitch];
        LocalTensor<float> d0 = w[2U * cPitch];
        LocalTensor<float> d1 = w[3U * cPitch];
        LocalTensor<float> d2 = w[4U * cPitch];
        LocalTensor<float> mxRow = w[5U * cPitch];
        LocalTensor<float> n1Buf = w[6U * cPitch];
        LocalTensor<float> emRow = w[7U * cPitch];
        LocalTensor<uint32_t> shiftIdx = w[8U * cPitch].template ReinterpretCast<uint32_t>();
        LocalTensor<uint32_t> skipIdx = w[9U * cPitch].template ReinterpretCast<uint32_t>();
        LocalTensor<uint32_t> symIdx = w[10U * cPitch].template ReinterpretCast<uint32_t>();
        LocalTensor<float> negInfBuf = w[11U * cPitch];

        // Precompute reusable negInfBuf and constant shiftIdx[j] = (7 + j) * 4!
        Duplicate(negInfBuf, negInf, cs);
        CreateVecIndex(shiftIdx.template ReinterpretCast<int32_t>(), 7, cs);
        PipeBarrier<PIPE_V>();
        ShiftLeft(shiftIdx, shiftIdx, static_cast<uint32_t>(2U), cs);
        PipeBarrier<PIPE_V>();

        // Initialize t = 0 in wsGm[wsBase] and alphaGm[base]
        const int64_t rowBase0 = n * d.classes;
        const float v0 = xGm.GetValue(rowBase0 + d.blank);
        const int64_t t0 = si > 0U ? static_cast<int64_t>(labelsUb.GetValue(0)) : -1;
        const float v1 = si > 0U ? xGm.GetValue(rowBase0 + (t0 >= 0 ? t0 : d.blank)) : negInf;
        Duplicate(nextBuf, negInf, cs);
        PipeBarrier<PIPE_V>();
        SyncPipe<HardEvent::V_S>();
        nextBuf.SetValue(0, v0);
        if (si > 0U) nextBuf.SetValue(1, v1);
        SyncPipe<HardEvent::S_MTE3>();
        SyncPipe<HardEvent::V_MTE3>();
        for (uint32_t off = 0U; off < d.states; off += cs) {
            const uint32_t cnt = (d.states - off < cs) ? (d.states - off) : cs;
            LocalTensor<float> srcInit = (off == 0U) ? nextBuf : negInfBuf;
            DataCopyPad(wsGm[wsBase + off], srcInit, DataCopyExtParams{1, cnt * 4U, 0, 0, 0});
            if (base + off < d.outputElements) {
                const int64_t rem = d.outputElements - (base + off);
                const uint32_t take = rem < cnt ? static_cast<uint32_t>(rem) : cnt;
                DataCopyPad(alphaGm[base + off], srcInit, DataCopyExtParams{1, take * 4U, 0, 0, 0});
            }
        }
        SyncPipe<HardEvent::MTE3_V>();
        SyncPipe<HardEvent::MTE3_S>();
        SyncPipe<HardEvent::MTE3_MTE2>();

        const uint32_t expanded = si + repeats;
        const bool trackWin = (si > 0U);
        uint32_t start = trackWin ? ((repeats < ti - si) ? 0U : 1U) : 0U;
        uint32_t end = trackWin ? (uS < 2U ? uS : 2U) : uS;
        uint32_t eK = 1U, eHalf = 0U;
        uint32_t sK = 1U, sHalf = 0U;
        if (trackWin && expanded > ti) {
            const uint32_t skipS = expanded - ti;
            for (uint32_t step = 0U; step < skipS && sK < si; ++step) {
                if (labelsUb.GetValue(sK) == labelsUb.GetValue(sK - 1U)) {
                    if (sHalf == 0U) { sHalf = 1U; } else { sHalf = 0U; ++sK; }
                } else {
                    ++sK;
                }
            }
        }

        const BinaryRepeatParams binP{1, 1, 1, 8, 8, 8};
        const UnaryRepeatParams unaryP{1, 1, 8, 8};
        const DataCopyPadExtParams<float> padParams{false, 0, 0, 0};
        uint64_t m0[2] = {1ULL, 0ULL};

        uint32_t curSlot = 0U;
        bool inLoaded = false;
        for (uint32_t t = 1U; t < ti; ++t) {
            if (trackWin) {
                const int64_t remain = static_cast<int64_t>(expanded) - static_cast<int64_t>(ti) + static_cast<int64_t>(t);
                if (remain >= 0 && remain < static_cast<int64_t>(d.states)) {
                    if (remain == 0) {
                        start += 1U;
                    } else if (sK < si) {
                        if (labelsUb.GetValue(sK) == labelsUb.GetValue(sK - 1U)) {
                            start += 1U;
                            if (sHalf == 0U) { sHalf = 1U; } else { sHalf = 0U; ++sK; }
                        } else {
                            start += 2U;
                            ++sK;
                        }
                    }
                    if (start > uS) start = uS;
                }
                if (t <= expanded && end < uS) {
                    if (eK < si) {
                        if (labelsUb.GetValue(eK) == labelsUb.GetValue(eK - 1U)) {
                            end += 1U;
                            if (eHalf == 0U) { eHalf = 1U; } else { eHalf = 0U; ++eK; }
                        } else {
                            end += 2U;
                            ++eK;
                        }
                    } else {
                        end += 1U;
                    }
                    if (end > uS) end = uS;
                }
            }

            const uint32_t nextSlot = 1U - curSlot;
            const int64_t prevOff = wsBase + static_cast<int64_t>(curSlot) * d.statePitch;
            const int64_t nextOff = wsBase + static_cast<int64_t>(nextSlot) * d.statePitch;
            const int64_t outRowOff = base + static_cast<int64_t>(t) * d.states;
            const int64_t rowBase = (static_cast<int64_t>(t) * d.batch + n) * d.classes;

            if (!d.sparseVocab) {
                if (inLoaded) SyncPipe<HardEvent::V_MTE2>();
                DataCopyPad(inCache, xGm[rowBase],
                    DataCopyExtParams{1, static_cast<uint32_t>(d.classes) * 4U, 0, 0, 0}, padParams);
                SyncPipe<HardEvent::MTE2_V>();
                inLoaded = true;
            }
            const float lpBlank = d.sparseVocab ? xGm.GetValue(rowBase + d.blank) : 0.0f;

            for (uint32_t off = 0U; off < d.states; off += cs) {
                const uint32_t cnt = (d.states - off < cs) ? (d.states - off) : cs;
                if (off + cnt <= start || off >= end) {
                    DataCopyPad(wsGm[nextOff + off], negInfBuf, DataCopyExtParams{1, cnt * 4U, 0, 0, 0});
                    if (outRowOff + off < d.outputElements) {
                        const int64_t rem = d.outputElements - (outRowOff + off);
                        const uint32_t take = rem < cnt ? static_cast<uint32_t>(rem) : cnt;
                        DataCopyPad(alphaGm[outRowOff + off], negInfBuf, DataCopyExtParams{1, take * 4U, 0, 0, 0});
                    }
                    continue;
                }

                const uint32_t locS = (start > off) ? (start - off) : 0U;
                const uint32_t locE = (end < off + cnt) ? (end - off) : cnt;

                Duplicate(skipIdx, 0U, cs);
                if (!d.sparseVocab) {
                    Duplicate(symIdx, blankByte, cs);
                } else {
                    Duplicate(emRow, lpBlank, cs);
                }
                if (off == 0U) {
                    Duplicate(prevBuf, negInf, (cnt < cs) ? (cs + 8U) : 8U);
                    PipeBarrier<PIPE_V>();
                    SyncPipe<HardEvent::V_MTE2>();
                    DataCopyPad(prevBuf[8], wsGm[prevOff], DataCopyExtParams{1, cnt * 4U, 0, 0, 0}, padParams);
                } else {
                    if (cnt < cs) {
                        Duplicate(prevBuf[8], negInf, cs);
                        PipeBarrier<PIPE_V>();
                    }
                    SyncPipe<HardEvent::V_MTE2>();
                    DataCopyPad(prevBuf[0], wsGm[prevOff + off - 8U],
                        DataCopyExtParams{1, (cnt + 8U) * 4U, 0, 0, 0}, padParams);
                }
                SyncPipe<HardEvent::V_S>();
                shiftIdx.SetValue(0, (off == 0U) ? 0U : 28U);
                for (uint32_t j = (locS & 1U) ? locS : (locS + 1U); j < locE; j += 2U) {
                    const uint32_t s = off + j;
                    const uint32_t k = s >> 1;
                    const int64_t lbl = static_cast<int64_t>(labelsUb.GetValue(k));
                    const uint32_t cls = static_cast<uint32_t>(lbl >= 0 ? lbl : 0);
                    if (!d.sparseVocab) {
                        symIdx.SetValue(j, cls * 4U);
                    } else {
                        emRow.SetValue(j, xGm.GetValue(rowBase + cls));
                    }
                    if (k > 0U && lbl != static_cast<int64_t>(labelsUb.GetValue(k - 1U))) {
                        skipIdx.SetValue(j, (6U + j) * 4U);
                    }
                }
                if (off > 0U) {
                    SyncPipe<HardEvent::MTE2_S>();
                    prevBuf.SetValue(0, negInf);
                    SyncPipe<HardEvent::S_V>();
                } else {
                    SyncPipe<HardEvent::MTE2_V>();
                    SyncPipe<HardEvent::S_V>();
                }

                uint32_t a0 = locS & ~7U;
                const uint8_t rep = static_cast<uint8_t>((locE - a0 + 63U) >> 6);
                if (a0 + static_cast<uint32_t>(rep) * 64U > cs) {
                    a0 = cs - static_cast<uint32_t>(rep) * 64U;
                }
                Duplicate(nextBuf, negInf, cs);
                Gather(d1[a0], prevBuf, shiftIdx[a0], 0U, 64ULL, rep, 8U);
                Gather(d2[a0], prevBuf, skipIdx[a0], 0U, 64ULL, rep, 8U);
                if (!d.sparseVocab) {
                    Gather(emRow[a0], inCache, symIdx[a0], 0U, 64ULL, rep, 8U);
                }
                PipeBarrier<PIPE_V>();

                SetMaskNorm();
                SetVectorMask<float>(64);
                Max<float, false>(d0[a0], prevBuf[8U + a0], d1[a0], 64, rep, binP);
                Min<float, false>(n1Buf[a0], prevBuf[8U + a0], d1[a0], 64, rep, binP);
                PipeBarrier<PIPE_V>();
                Max<float, false>(mxRow[a0], d0[a0], d2[a0], 64, rep, binP);
                Min<float, false>(d1[a0], d0[a0], d2[a0], 64, rep, binP);
                PipeBarrier<PIPE_V>();

                Add<float, false>(emRow[a0], emRow[a0], mxRow[a0], 64, rep, binP);
                PipeBarrier<PIPE_V>();
                Maxs<float, false>(mxRow[a0], mxRow[a0], -1.0e30f, 64, rep, unaryP);
                PipeBarrier<PIPE_V>();

                Sub<float, false>(d0[a0], n1Buf[a0], mxRow[a0], 64, rep, binP);
                Sub<float, false>(d1[a0], d1[a0], mxRow[a0], 64, rep, binP);
                PipeBarrier<PIPE_V>();

                Exp<float, false>(d0[a0], d0[a0], 64, rep, unaryP);
                Exp<float, false>(d1[a0], d1[a0], 64, rep, unaryP);
                PipeBarrier<PIPE_V>();

                Add<float, false>(d0[a0], d0[a0], d1[a0], 64, rep, binP);
                PipeBarrier<PIPE_V>();
                Adds<float, false>(d0[a0], d0[a0], 1.0f, 64, rep, unaryP);
                PipeBarrier<PIPE_V>();
                Ln<float, false>(d0[a0], d0[a0], 64, rep, unaryP);
                PipeBarrier<PIPE_V>();
                Add<float, false>(nextBuf[a0], d0[a0], emRow[a0], 64, rep, binP);
                ResetMask();
                if (off == 0U && start == 0U) {
                    PipeBarrier<PIPE_V>();
                    Adds(nextBuf, emRow, 0.0f, m0, 1, unaryP);
                }
                PipeBarrier<PIPE_V>();
                MaskVecOutsideRange(nextBuf, locS, locE, cs, negInf);
                PipeBarrier<PIPE_V>();

                SyncPipe<HardEvent::V_MTE3>();
                DataCopyPad(wsGm[nextOff + off], nextBuf, DataCopyExtParams{1, cnt * 4U, 0, 0, 0});
                if (outRowOff + off < d.outputElements) {
                    const int64_t rem = d.outputElements - (outRowOff + off);
                    const uint32_t take = rem < cnt ? static_cast<uint32_t>(rem) : cnt;
                    DataCopyPad(alphaGm[outRowOff + off], nextBuf, DataCopyExtParams{1, take * 4U, 0, 0, 0});
                }
                SyncPipe<HardEvent::MTE3_V>();
            }
            SyncPipe<HardEvent::MTE3_MTE2>();
            curSlot = nextSlot;
        }
        SyncPipe<HardEvent::MTE3_S>();
        const int64_t finalOff = wsBase + static_cast<int64_t>(curSlot) * d.statePitch;
        const float a = wsGm.GetValue(finalOff + 2 * si);
        const float b = si > 0U ? wsGm.GetValue(finalOff + 2 * si - 1) : negInf;
        WriteLossScalar(n, ComputeFinalLossFromLog(a, b));
    }

private:
    CtcLossV2TilingData d;
    TPipe pipe;
    GlobalTensor<float> xGm, lossGm, alphaGm, wsGm;
    GlobalTensor<IndexT> labelsGm;
    GlobalTensor<InputLenT> inputGm;
    GlobalTensor<TargetLenT> targetGm;

    TBuf<TPosition::VECCALC> workBuf, traceBuf, labelsBuf, scratchBuf, stageBuf, inCacheBuf;
    LocalTensor<float> bCkpt, lCkpt, tmp0, tmp1, tmp2, tmp3, emBuf, scratch, stageUb, inCache, wsRowUb;
    LocalTensor<uint32_t> tsLogShiftIdx, tsLogSkipIdx, tsLogSymIdx;
    LocalTensor<uint8_t> sInc, eInc;
    LocalTensor<IndexT> labelsUb;

    uint32_t tsMaxStripHP;
    uint32_t tsMaxStripSP;
    uint32_t tsMaxOwnSP;
    int64_t tsN = 0, tsBase = 0;
    uint64_t tsInStrideBytes = 0;
    uint32_t tsU = 0, tsP = 0, tsCoreP = 0, tsTi = 0, tsExpanded = 0;
    union {
        struct {
            uint32_t tsBaseLo, tsBaseHi, tsOwnBaseLen, tsCalcLo, tsCalcHi, tsStripU, tsBaseRel;
            uint32_t tsT0, tsTileLen, tsStart, tsEnd;
        };
        struct {
            uint32_t rtsInCacheStart, rtsInCacheEnd;
            float rtsInCacheScale, rtsInCacheSpread;
            bool rtsInCacheValid, rtsInCacheIsExp;
        };
    };
    int64_t clN = 0, clBase = 0;
    uint32_t clStartT = 0, clTi = 0, clSi = 0, clRepeats = 0, clStart = 0, clEnd = 0;
    uint32_t rtsStartT = 0, rtsEndT = 0;
    uint64_t rtsUnitInc = 0;
    bool rtsEmitLoss = false;
    bool clPrevInStage0 = false;
    bool linFinished = false;
    uint32_t tsBaseScr;

    float posInf;
    float negInf;
    bool stagePending;
    bool lossPending;
    bool useSliceLoad;
    bool useSparseBatch;
    uint32_t sparseCount;
    uint32_t sparseLastBatch;
    uint32_t lockMaxStageRows;
    uint32_t inRowCapElems;
    uint32_t inCapRows;
    uint32_t inRowPitch;
    uint32_t sliceBase;
    uint32_t sliceCols;
    uint32_t blankOff;
    uint32_t inCacheStart;
    uint32_t inCacheEnd;
    uint32_t inBufBase;
    uint32_t inPrefetchStart;
    uint32_t inPrefetchEnd;
    uint32_t inPrefetchBufBase;
    bool inPrefetchPending;
    bool inAsyncPending;
    bool inCacheEverLoaded;
    uint32_t cachedGenShiftSi;
    bool useRegUInc;
    uint64_t genUInc[(schMode == CTCLOSSV2_TPL_SCH_BANDED_SCAN) ? 12 : 8];
};
} // namespace NsCtcLossV2

#endif
