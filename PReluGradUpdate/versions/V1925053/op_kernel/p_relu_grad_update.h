/*!
 * \file p_relu_grad_update.h
 * \brief PReluGradUpdate 算子 Zero-TPipe 七轨调度实现
 *
 * 语义（对齐内置 TBE ops_legacy/dynamic/prelu_grad_update.py）：
 *     dx     = (features > 0) ? grads : weights[c] * grads
 *     update = (features > 0) ? 0     : features * grads
 * features == 0 / NaN 走 negative 分支；fp32/fp16 原生计算（fp16 经 50/50 线上与本地 0-ULP 验证），bf16 升 fp32 计算后 CAST_RINT 回写。
 */

#ifndef PRELUGRADUPDATE_H
#define PRELUGRADUPDATE_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "p_relu_grad_update_tiling_data.h"
#include "p_relu_grad_update_tiling_key.h"

namespace NsPReluGradUpdate {

using namespace AscendC;

constexpr int64_t CMP_UNIT_ELEMS = 128;
constexpr int64_t ALIGN_BYTES = 32;
constexpr int64_t MAX_CACHED_WEIGHTS = 2048;
constexpr int64_t TINY_SCALAR_WEIGHT_THRESH = 8;

template <typename T>
struct ComputeTraits {
    using Type = float;
    static constexpr bool Native = IsSameType<T, float>::value;
    static constexpr uint32_t VecElems = 64u;
};

template <>
struct ComputeTraits<half> {
    using Type = half;
    static constexpr bool Native = true;
    static constexpr uint32_t VecElems = 128u;
};

template <typename T>
__aicore__ inline LocalTensor<T> MakeUb(uint32_t byteAddr, uint32_t elemCount)
{
    LocalTensor<T> t;
    TBuffAddr addr;
    addr.logicPos = static_cast<uint8_t>(TPosition::VECCALC);
    addr.bufferAddr = byteAddr;
#if ASCENDC_CPU_DEBUG
    addr.dataLen = elemCount * static_cast<uint32_t>(sizeof(T));
    addr.absAddr = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(byteAddr));
#else
    (void)elemCount;
#endif
    t.SetAddr(addr);
    return t;
}

__aicore__ inline uint32_t Align32(uint32_t bytes)
{
    return (bytes + 31u) & ~31u;
}

__aicore__ inline void BalancedCoreRange(
    int64_t blockIdx, int64_t totalTiles, int64_t usedCoreNum,
    int64_t& begin, int64_t& end)
{
    const int64_t baseTiles = totalTiles / usedCoreNum;
    const int64_t remTiles = totalTiles % usedCoreNum;
    begin = blockIdx * baseTiles + ((blockIdx < remTiles) ? blockIdx : remTiles);
    end = begin + baseTiles + ((blockIdx < remTiles) ? 1 : 0);
}

template <typename T>
__aicore__ inline T ZeroOf()
{
    if constexpr (IsSameType<T, bfloat16_t>::value) {
        union Bf16ZeroUnion {
            uint16_t u;
            bfloat16_t b;
        } z;
        z.u = 0;
        return z.b;
    } else {
        return static_cast<T>(0);
    }
}

template <typename CT>
__aicore__ inline CT ZeroCompute()
{
    return static_cast<CT>(0.0f);
}

template <typename T>
__aicore__ inline typename ComputeTraits<T>::Type LoadWeightScalar(const GlobalTensor<T>& weightsGm, int64_t idx)
{
    if constexpr (IsSameType<T, bfloat16_t>::value) {
        const __gm__ uint16_t* raw = reinterpret_cast<const __gm__ uint16_t*>(weightsGm.GetPhyAddr());
        union Bf16ToFloatUnion {
            uint32_t u;
            float f;
        } cvt;
        cvt.u = static_cast<uint32_t>(raw[idx]) << 16;
        return cvt.f;
    } else {
        return weightsGm.GetValue(static_cast<uint64_t>(idx));
    }
}

template <typename T>
__aicore__ inline typename ComputeTraits<T>::Type ReadWeightFromUb(
    const LocalTensor<T>& wRaw, const LocalTensor<uint16_t>& wRawU16, uint32_t idx)
{
    if constexpr (IsSameType<T, bfloat16_t>::value) {
        (void)wRaw;
        union Bf16ToFloatUnion {
            uint32_t u;
            float f;
        } cvt;
        cvt.u = static_cast<uint32_t>(wRawU16.GetValue(idx)) << 16;
        return cvt.f;
    } else {
        (void)wRawU16;
        return wRaw.GetValue(idx);
    }
}

template <typename T>
__aicore__ inline void CopyIn1D(const LocalTensor<T>& dst, const GlobalTensor<T>& src,
                                int64_t srcElemOff, int64_t elems)
{
    DataCopyExtParams params;
    params.blockCount = 1;
    params.blockLen = static_cast<uint32_t>(elems * static_cast<int64_t>(sizeof(T)));
    params.srcStride = 0;
    params.dstStride = 0;
    params.rsv = 0;
    DataCopyPadExtParams<T> padParams{false, 0, 0, ZeroOf<T>()};
    DataCopyPad(dst, src[static_cast<uint64_t>(srcElemOff)], params, padParams);
}

template <typename T>
__aicore__ inline void CopyOut1D(const GlobalTensor<T>& dst, int64_t dstElemOff,
                                 const LocalTensor<T>& src, int64_t elems)
{
    DataCopyExtParams params;
    params.blockCount = 1;
    params.blockLen = static_cast<uint32_t>(elems * static_cast<int64_t>(sizeof(T)));
    params.srcStride = 0;
    params.dstStride = 0;
    params.rsv = 0;
    DataCopyPad(dst[static_cast<uint64_t>(dstElemOff)], src, params);
}

template <typename T>
__aicore__ inline void CopyIn2D(const LocalTensor<T>& dst, const GlobalTensor<T>& src,
                                int64_t srcElemOff, int64_t rows, int64_t rowElems,
                                int64_t srcRowStrideElems, int64_t ubRowElems)
{
    const int64_t elemBytes = static_cast<int64_t>(sizeof(T));
    DataCopyExtParams params;
    params.blockCount = static_cast<uint16_t>(rows);
    params.blockLen = static_cast<uint32_t>(rowElems * elemBytes);
    const int64_t srcGap = srcRowStrideElems - rowElems;
    params.srcStride = static_cast<uint32_t>(srcGap > 0 ? srcGap * elemBytes : 0);
    params.dstStride = static_cast<uint32_t>(((ubRowElems - rowElems) * elemBytes) / ALIGN_BYTES);
    params.rsv = 0;
    DataCopyPadExtParams<T> padParams{false, 0, 0, ZeroOf<T>()};
    DataCopyPad(dst, src[static_cast<uint64_t>(srcElemOff)], params, padParams);
}

template <typename T>
__aicore__ inline void CopyOut2D(const GlobalTensor<T>& dst, int64_t dstElemOff,
                                 const LocalTensor<T>& src, int64_t rows, int64_t rowElems,
                                 int64_t dstRowStrideElems, int64_t ubRowElems)
{
    const int64_t elemBytes = static_cast<int64_t>(sizeof(T));
    DataCopyExtParams params;
    params.blockCount = static_cast<uint16_t>(rows);
    params.blockLen = static_cast<uint32_t>(rowElems * elemBytes);
    params.srcStride = static_cast<uint32_t>(((ubRowElems - rowElems) * elemBytes) / ALIGN_BYTES);
    const int64_t dstGap = dstRowStrideElems - rowElems;
    params.dstStride = static_cast<uint32_t>(dstGap > 0 ? dstGap * elemBytes : 0);
    params.rsv = 0;
    DataCopyPad(dst[static_cast<uint64_t>(dstElemOff)], src, params);
}

__aicore__ inline void MakeHalfMask128(uint32_t off, uint32_t len, uint64_t mask[2])
{
    const uint32_t end = off + len;
    const uint32_t loEnd = (end < 64u) ? end : 64u;
    mask[0] = (off < 64u)
        ? (((loEnd - off == 64u) ? ~0ULL : ((1ULL << (loEnd - off)) - 1ULL)) << off)
        : 0ULL;
    const uint32_t hiStart = (off > 64u) ? (off - 64u) : 0u;
    const uint32_t hiEnd = (end > 64u) ? (end - 64u) : 0u;
    mask[1] = (hiEnd > hiStart)
        ? (((hiEnd - hiStart == 64u) ? ~0ULL : ((1ULL << (hiEnd - hiStart)) - 1ULL)) << hiStart)
        : 0ULL;
}

// 用位掩码 Duplicate 填充任意区间 dst[start .. start + len - 1]，零 SetValue / 零 S_V 同步
template <typename CT>
__aicore__ inline void FillWeightRange(const LocalTensor<CT>& dst, int64_t start, int64_t len, CT w)
{
    if constexpr (IsSameType<CT, half>::value) {
        const int64_t headOff = start & 127;
        if (headOff + len <= 128) {
            uint64_t mask[2];
            MakeHalfMask128(static_cast<uint32_t>(headOff), static_cast<uint32_t>(len), mask);
            Duplicate(dst[static_cast<uint32_t>(start & ~127LL)], w, mask, 1, 1, 8);
            return;
        }
        int64_t pos = start;
        const int64_t end = start + len;
        if (headOff != 0) {
            const int64_t take = 128 - headOff;
            uint64_t mask[2];
            MakeHalfMask128(static_cast<uint32_t>(headOff), static_cast<uint32_t>(take), mask);
            Duplicate(dst[static_cast<uint32_t>(pos & ~127LL)], w, mask, 1, 1, 8);
            pos += take;
        }
        const int64_t fullChunks = (end - pos) >> 7;
        if (fullChunks > 0) {
            int64_t rem = fullChunks;
            while (rem > 0) {
                const int64_t step = (rem > 255) ? 255 : rem;
                Duplicate(dst[static_cast<uint32_t>(pos)], w, static_cast<uint64_t>(128),
                          static_cast<uint8_t>(step), 1, 8);
                pos += step << 7;
                rem -= step;
            }
        }
        const int64_t tail = end - pos;
        if (tail > 0) {
            uint64_t mask[2];
            MakeHalfMask128(0u, static_cast<uint32_t>(tail), mask);
            Duplicate(dst[static_cast<uint32_t>(pos)], w, mask, 1, 1, 8);
        }
    } else {
        const int64_t headOff = start & 63;
        if (headOff + len <= 64) {
            const uint64_t bits = (len == 64)
                ? ~0ULL
                : (((1ULL << static_cast<uint32_t>(len)) - 1ULL) << static_cast<uint32_t>(headOff));
            uint64_t mask[2] = {bits, 0ULL};
            Duplicate(dst[static_cast<uint32_t>(start & ~63LL)], w, mask, 1, 1, 8);
            return;
        }
        int64_t pos = start;
        const int64_t end = start + len;
        if (headOff != 0) {
            const int64_t take = 64 - headOff;
            const uint64_t bits = ((1ULL << static_cast<uint32_t>(take)) - 1ULL) << static_cast<uint32_t>(headOff);
            uint64_t mask[2] = {bits, 0ULL};
            Duplicate(dst[static_cast<uint32_t>(pos & ~63LL)], w, mask, 1, 1, 8);
            pos += take;
        }
        const int64_t fullChunks = (end - pos) >> 6;
        if (fullChunks > 0) {
            int64_t rem = fullChunks;
            while (rem > 0) {
                const int64_t step = (rem > 255) ? 255 : rem;
                Duplicate(dst[static_cast<uint32_t>(pos)], w, static_cast<uint64_t>(64),
                          static_cast<uint8_t>(step), 1, 8);
                pos += step << 6;
                rem -= step;
            }
        }
        const int64_t tail = end - pos;
        if (tail > 0) {
            const uint64_t bits = (1ULL << static_cast<uint32_t>(tail)) - 1ULL;
            uint64_t mask[2] = {bits, 0ULL};
            Duplicate(dst[static_cast<uint32_t>(pos)], w, mask, 1, 1, 8);
        }
    }
}

// 用 O(1) 硬件向量指令 Brcb (+ GatherMask) 将 wSrc[0..chanNum-1] 展开为单周期 dst[0..chanNum*inner-1]
// 要求：
//   - half: inner in [2..15] 或 inner in {16, 32, 48, 64}，且 CeilAlign(chanNum, 8) * 16 <= tmpMaxElems (当需 GatherMask 时)
//   - float: inner in [2..15] 或 inner in {8, 16, 24, 32}
// 返回 true 表示已用纯向量展开完成（零标量循环 / 零 FillWeightRange），false 表示走回退路径
template <typename CT>
__aicore__ inline bool ExpandSinglePeriodBrcb(
    const LocalTensor<CT>& dst, const LocalTensor<CT>& wSrc,
    const LocalTensor<CT>& tmpBuf, uint32_t patOff,
    int64_t chanNum, int64_t inner, int64_t tmpMaxElems)
{
    constexpr int64_t alignCompute = ALIGN_BYTES / static_cast<int64_t>(sizeof(CT)); // 8(f32), 16(f16)
    const int64_t rep8 = (chanNum + 7) >> 3;
    if (rep8 <= 0 || rep8 > 255) {
        return false;
    }
    const uint8_t repU8 = static_cast<uint8_t>(rep8);

    // 情况 1: inner 是 32B 块的 1..4 倍（f32: 8/16/24/32, f16: 16/32/48/64）-> 直接 K 次 Brcb，零 GatherMask
    if ((inner & (alignCompute - 1)) == 0) {
        const int64_t kBlocks = inner / alignCompute;
        if (kBlocks >= 1 && kBlocks <= 4 && (rep8 * 8 * inner) <= tmpMaxElems) {
            const BrcbRepeatParams brp(static_cast<uint16_t>(kBlocks), static_cast<uint16_t>(8 * kBlocks));
            for (int64_t k = 0; k < kBlocks; ++k) {
                Brcb(dst[static_cast<uint32_t>(k * alignCompute)], wSrc, repU8, brp);
            }
            return true;
        }
        return false;
    }

    // 情况 2: half 且 inner in [2..15] -> 1 次 Brcb(每通道 16 half) + 1 次 GatherMask(uint16_t 位掩码)
    if constexpr (IsSameType<CT, half>::value) {
        if (inner >= 2 && inner <= 15 && (rep8 * 128) <= tmpMaxElems) {
            Brcb(tmpBuf, wSrc, repU8, BrcbRepeatParams(1, 8));
            const uint16_t patVal = static_cast<uint16_t>((1u << static_cast<uint32_t>(inner)) - 1u);
            const uint32_t patElems = static_cast<uint32_t>(((chanNum + 15) / 16) * 16);
            LocalTensor<uint16_t> patU16 = MakeUb<uint16_t>(patOff, patElems);
            Duplicate(patU16, patVal, patElems);
            PipeBarrier<PIPE_V>();
            uint64_t rsvdCnt = 0;
            GatherMask(dst, tmpBuf, patU16, true, static_cast<uint32_t>(chanNum * 16),
                       GatherMaskParams(1, 1, 8, 0), rsvdCnt);
            return true;
        }
        return false;
    } else {
        // 情况 3a: float 且 inner in [2..7] -> 1 次 Brcb(每通道 8 float) + 1 次 GatherMask(uint32_t 位掩码)
        if (inner >= 2 && inner <= 7 && (rep8 * 64) <= tmpMaxElems) {
            Brcb(tmpBuf, wSrc, repU8, BrcbRepeatParams(1, 8));
            const uint32_t byteMask = (1u << static_cast<uint32_t>(inner)) - 1u;
            const uint32_t patVal = byteMask * 0x01010101u;
            const uint32_t patWords = static_cast<uint32_t>((((chanNum + 3) / 4 + 7) / 8) * 8);
            LocalTensor<uint32_t> patU32 = MakeUb<uint32_t>(patOff, patWords);
            Duplicate(patU32, patVal, patWords);
            PipeBarrier<PIPE_V>();
            uint64_t rsvdCnt = 0;
            GatherMask(dst, tmpBuf, patU32, true, static_cast<uint32_t>(chanNum * 8),
                       GatherMaskParams(1, 1, 8, 0), rsvdCnt);
            return true;
        }
        // 情况 3b: float 且 inner in [9..15] -> 2 次 Brcb(每通道 16 float) + 1 次 GatherMask(uint32_t 位掩码)
        if (inner >= 9 && inner <= 15 && (rep8 * 128) <= tmpMaxElems) {
            const BrcbRepeatParams brp(2, 16);
            Brcb(tmpBuf, wSrc, repU8, brp);
            Brcb(tmpBuf[8], wSrc, repU8, brp);
            const uint32_t halfMask = (1u << static_cast<uint32_t>(inner)) - 1u;
            const uint32_t patVal = halfMask | (halfMask << 16);
            const uint32_t patWords = static_cast<uint32_t>((((chanNum + 1) / 2 + 7) / 8) * 8);
            LocalTensor<uint32_t> patU32 = MakeUb<uint32_t>(patOff, patWords);
            Duplicate(patU32, patVal, patWords);
            PipeBarrier<PIPE_V>();
            uint64_t rsvdCnt = 0;
            GatherMask(dst, tmpBuf, patU32, true, static_cast<uint32_t>(chanNum * 16),
                       GatherMaskParams(1, 1, 8, 0), rsvdCnt);
            return true;
        }
        return false;
    }
}

// 利用 srcRepStride=0 步长 Adds 或逐行 Adds 将 wv[0..copyElems-1] 广播到第 1..rows-1 行（自动选指令数更少的路径）
template <typename CT>
__aicore__ inline void BroadcastPeriodRows(
    const LocalTensor<CT>& wv, uint32_t copyElems, uint32_t ubStride, int64_t rows)
{
    if (rows <= 1) {
        return;
    }
    constexpr uint32_t vecElems = 256u / static_cast<uint32_t>(sizeof(CT));
    const CT z = ZeroCompute<CT>();
    const int64_t copies = rows - 1;
    const int64_t colIters = static_cast<int64_t>((copyElems + vecElems - 1u) / vecElems);
    const int64_t repStrideBlks = (static_cast<int64_t>(ubStride) * static_cast<int64_t>(sizeof(CT))) >> 5;
    if (copies <= colIters || repStrideBlks <= 0 || repStrideBlks > 255) {
        for (int64_t r = 1; r < rows; ++r) {
            Adds(wv[static_cast<uint32_t>(r) * ubStride], wv, z, copyElems);
        }
    } else {
        const UnaryRepeatParams rp(1, 1, static_cast<uint8_t>(repStrideBlks), 0);
        int64_t done = 0;
        while (done < copies) {
            const int64_t step = (copies - done > 255) ? 255 : (copies - done);
            const uint32_t rowBase = static_cast<uint32_t>(done + 1) * ubStride;
            for (uint32_t col = 0u; col < copyElems; col += vecElems) {
                const uint32_t m = (copyElems - col > vecElems) ? vecElems : (copyElems - col);
                Adds(wv[rowBase + col], wv[col], z, static_cast<uint64_t>(m), static_cast<uint8_t>(step), rp);
            }
            done += step;
        }
    }
}

// The mask allocation in each tiny microkernel reserves one extra aligned block.
template <typename CT>
__aicore__ inline void SelectTinyPair(
    const LocalTensor<CT>& dx, const LocalTensor<CT>& upd,
    const LocalTensor<CT>& grads, const LocalTensor<CT>& zero,
    const LocalTensor<uint8_t>& mask, uint32_t nCmp, uint32_t n)
{
    LocalTensor<uint32_t> ptr = mask[Align32(nCmp / 8u)].template ReinterpretCast<uint32_t>();
    const uint32_t maskAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(mask.GetPhyAddr()));
    Duplicate(ptr, maskAddr, 8);
    PipeBarrier<PIPE_V>();
    SetCmpMask(ptr);
    PipeBarrier<PIPE_V>();
    SetMaskCount();
    SetVectorMask<CT, MaskMode::COUNTER>(n);
    Select<CT, SELMODE::VSEL_TENSOR_TENSOR_MODE>(dx, grads, dx, 1, BinaryRepeatParams{});
    Select<CT, SELMODE::VSEL_TENSOR_TENSOR_MODE>(upd, zero, upd, 1, BinaryRepeatParams{});
    ResetMask();
    SetMaskNorm();
}

template <typename T, bool SharedSelectMask = false>
__aicore__ inline void ComputeVectorBlock(
    const LocalTensor<T>& gLoc, const LocalTensor<T>& fLoc,
    const LocalTensor<T>& dxLoc, const LocalTensor<T>& updLoc,
    const LocalTensor<typename ComputeTraits<T>::Type>& wv,
    const LocalTensor<typename ComputeTraits<T>::Type>& zero,
    const LocalTensor<uint8_t>& mask,
    const LocalTensor<float>& gF, const LocalTensor<float>& fF,
    const LocalTensor<float>& dxF, const LocalTensor<float>& updF,
    int64_t elems, bool scalarWeight, typename ComputeTraits<T>::Type w0)
{
    const uint32_t n = static_cast<uint32_t>(elems);
    const uint32_t nCmp = static_cast<uint32_t>((elems + CMP_UNIT_ELEMS - 1) / CMP_UNIT_ELEMS * CMP_UNIT_ELEMS);

    if constexpr (ComputeTraits<T>::Native) {
        (void)gF;
        (void)fF;
        (void)dxF;
        (void)updF;
        Compares(mask, fLoc, static_cast<T>(0), CMPMODE::GT, nCmp);
        if (scalarWeight) {
            Muls(dxLoc, gLoc, w0, n);
        } else {
            Mul(dxLoc, gLoc, wv, n);
        }
        Mul(updLoc, fLoc, gLoc, n);
        PipeBarrier<PIPE_V>();
        if constexpr (SharedSelectMask) {
            SelectTinyPair<T>(dxLoc, updLoc, gLoc, zero, mask, nCmp, n);
        } else {
        Select(dxLoc, mask, gLoc, dxLoc, SELMODE::VSEL_TENSOR_TENSOR_MODE, n);
        Select(updLoc, mask, zero, updLoc, SELMODE::VSEL_TENSOR_TENSOR_MODE, n);
        }
    } else {
        Cast(gF, gLoc, RoundMode::CAST_NONE, n);
        Cast(fF, fLoc, RoundMode::CAST_NONE, n);
        PipeBarrier<PIPE_V>();
        Compares(mask, fF, 0.0f, CMPMODE::GT, nCmp);
        if (scalarWeight) {
            Muls(dxF, gF, w0, n);
        } else {
            Mul(dxF, gF, wv, n);
        }
        Mul(updF, fF, gF, n);
        PipeBarrier<PIPE_V>();
        if constexpr (SharedSelectMask) {
            SelectTinyPair<float>(dxF, updF, gF, zero, mask, nCmp, n);
        } else {
        Select(dxF, mask, gF, dxF, SELMODE::VSEL_TENSOR_TENSOR_MODE, n);
        Select(updF, mask, zero, updF, SELMODE::VSEL_TENSOR_TENSOR_MODE, n);
        }
        PipeBarrier<PIPE_V>();
        Cast(dxLoc, dxF, RoundMode::CAST_RINT, n);
        Cast(updLoc, updF, RoundMode::CAST_RINT, n);
    }
}

template <typename T>
__aicore__ inline void PreloadWeightTable(
    const LocalTensor<typename ComputeTraits<T>::Type>& wTable,
    const LocalTensor<T>& wRawScratch,
    const GlobalTensor<T>& weightsGm, int64_t chanNum)
{
    if constexpr (ComputeTraits<T>::Native) {
        (void)wRawScratch;
        CopyIn1D(wTable, weightsGm, 0, chanNum);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    } else {
        CopyIn1D(wRawScratch, weightsGm, 0, chanNum);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Cast(wTable, wRawScratch, RoundMode::CAST_NONE, static_cast<uint32_t>(chanNum));
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
    }
}

// ============================================================================
// SCH_MODE 0: 单核单发超轻微核 — 标量权重或 C==1 (totalNum <= 2048，零 wv)
// ============================================================================
template <typename T>
__aicore__ inline void RunTinyScalar(
    GM_ADDR grads, GM_ADDR features, GM_ADDR weights,
    GM_ADDR dx, GM_ADDR update, const __gm__ PReluGradUpdateTilingData* td)
{
    using CT = typename ComputeTraits<T>::Type;
    // Tiny scalar dispatch guarantees valid nonempty weights. Issue one cache
    // line of prefetch before the independent tiling read, not after it.
    GlobalTensor<uint64_t> weightCache;
    weightCache.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(weights));
    DataCachePreload(weightCache, static_cast<int16_t>(0));
    AscendC::ICachePreLoad(2);
    if (GetBlockIdx() != 0) {
        return;
    }
    const int64_t totalNum = td->totalNum;
    if (totalNum <= 0) {
        return;
    }

    GlobalTensor<T> gradsGm, featuresGm, weightsGm, dxGm, updGm;
    gradsGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(grads));
    featuresGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(features));
    weightsGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(weights));
    dxGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(dx));
    updGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(update));

    const uint32_t n = static_cast<uint32_t>(totalNum);
    const uint32_t nCmp = static_cast<uint32_t>((totalNum + CMP_UNIT_ELEMS - 1) / CMP_UNIT_ELEMS * CMP_UNIT_ELEMS);
    const uint32_t rawStep = Align32(nCmp * static_cast<uint32_t>(sizeof(T))) + 32u;
    const uint32_t compStep = Align32(nCmp * static_cast<uint32_t>(sizeof(CT))) + 32u;
    const uint32_t maskStep = Align32(nCmp / 8u) + 32u;

    uint32_t off = 0u;
    LocalTensor<T> gLoc = MakeUb<T>(off, nCmp); off += rawStep;
    LocalTensor<T> fLoc = MakeUb<T>(off, nCmp); off += rawStep;
    LocalTensor<T> dxLoc = MakeUb<T>(off, nCmp); off += rawStep;
    LocalTensor<T> updLoc = MakeUb<T>(off, nCmp); off += rawStep;
    LocalTensor<CT> zero = MakeUb<CT>(off, nCmp); off += compStep;
    LocalTensor<uint8_t> mask = MakeUb<uint8_t>(off, maskStep * 8u); off += maskStep;

    LocalTensor<float> gF, fF, dxF, updF;
    if constexpr (!ComputeTraits<T>::Native) {
        gF = MakeUb<float>(off, nCmp); off += compStep;
        fF = MakeUb<float>(off, nCmp); off += compStep;
        dxF = MakeUb<float>(off, nCmp); off += compStep;
        updF = MakeUb<float>(off, nCmp); off += compStep;
    }

    const bool aligned = ((totalNum * static_cast<int64_t>(sizeof(T))) & (ALIGN_BYTES - 1)) == 0;
    if (aligned) {
        DataCopy(gLoc, gradsGm, n);
        DataCopy(fLoc, featuresGm, n);
    } else {
        CopyIn1D(gLoc, gradsGm, 0, totalNum);
        CopyIn1D(fLoc, featuresGm, 0, totalNum);
    }
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

    Duplicate(zero, ZeroCompute<CT>(), n);
    const CT w0 = LoadWeightScalar<T>(weightsGm, 0);

    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

    ComputeVectorBlock<T, true>(gLoc, fLoc, dxLoc, updLoc, zero, zero, mask,
                          gF, fF, dxF, updF, totalNum, true, w0);

    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    if (aligned) {
        DataCopy(dxGm, dxLoc, n);
        DataCopy(updGm, updLoc, n);
    } else {
        CopyOut1D(dxGm, 0, dxLoc, totalNum);
        CopyOut1D(updGm, 0, updLoc, totalNum);
    }
}

// ============================================================================
// SCH_MODE 4: 单核微核 — inner==1 或 ROW 权重 (零标量循环 + 1-shot Adds)
// ============================================================================
template <typename T>
__aicore__ inline void RunTinyInner1(
    GM_ADDR grads, GM_ADDR features, GM_ADDR weights,
    GM_ADDR dx, GM_ADDR update, const __gm__ PReluGradUpdateTilingData* td)
{
    using CT = typename ComputeTraits<T>::Type;
    AscendC::ICachePreLoad(2);
    if (GetBlockIdx() != 0) {
        return;
    }
    const int64_t totalNum = td->totalNum;
    if (totalNum <= 0) {
        return;
    }
    const int64_t outer = td->outerNum > 0 ? td->outerNum : 1;
    const int64_t chanNum = td->channelNum > 0 ? td->channelNum : 1;
    const int64_t inner = td->innerNum > 0 ? td->innerNum : 1;
    const int64_t rowLen = chanNum * inner;
    constexpr int64_t alignIn = ALIGN_BYTES / static_cast<int64_t>(sizeof(T));
    const int64_t ubRow = (rowLen + alignIn - 1) / alignIn * alignIn;
    // One vector holds a complete source row. Compact repetitions into a flat weight vector.
    const bool compact = rowLen != ubRow && outer > 1 && outer <= 255 &&
                         rowLen <= 256 / static_cast<int64_t>(sizeof(CT));
    const int64_t nUb = compact ? totalNum : outer * ubRow;
    const bool useDataCopy = (ubRow == rowLen);

    GlobalTensor<T> gradsGm, featuresGm, weightsGm, dxGm, updGm;
    gradsGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(grads));
    featuresGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(features));
    weightsGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(weights));
    dxGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(dx));
    updGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(update));

    const uint32_t nUb32 = static_cast<uint32_t>(nUb);
    const uint32_t nCmp = static_cast<uint32_t>((nUb + CMP_UNIT_ELEMS - 1) / CMP_UNIT_ELEMS * CMP_UNIT_ELEMS);
    const uint32_t rawStep = Align32(nCmp * static_cast<uint32_t>(sizeof(T))) + 32u;
    const uint32_t compStep = Align32(nCmp * static_cast<uint32_t>(sizeof(CT))) + 32u;
    const uint32_t maskStep = Align32(nCmp / 8u) + 32u;

    uint32_t off = 0u;
    LocalTensor<T> gLoc = MakeUb<T>(off, nCmp); off += rawStep;
    LocalTensor<T> fLoc = MakeUb<T>(off, nCmp); off += rawStep;
    LocalTensor<T> dxLoc = MakeUb<T>(off, nCmp); off += rawStep;
    LocalTensor<T> updLoc = MakeUb<T>(off, nCmp); off += rawStep;
    LocalTensor<CT> zero = MakeUb<CT>(off, nCmp); off += compStep;
    LocalTensor<CT> wv = MakeUb<CT>(off, nCmp); off += compStep;
    LocalTensor<uint8_t> mask = MakeUb<uint8_t>(off, maskStep * 8u); off += maskStep;

    LocalTensor<float> gF, fF, dxF, updF;
    LocalTensor<T> wRaw;
    if constexpr (!ComputeTraits<T>::Native) {
        gF = MakeUb<float>(off, nCmp); off += compStep;
        fF = MakeUb<float>(off, nCmp); off += compStep;
        dxF = MakeUb<float>(off, nCmp); off += compStep;
        updF = MakeUb<float>(off, nCmp); off += compStep;
        wRaw = MakeUb<T>(off, static_cast<uint32_t>(ubRow));
    }

    // weights 先发 EVENT_ID1，g/f 随后发 EVENT_ID0；权重 Cast+Broadcast 与 g/f MTE2 完全重叠
    if constexpr (ComputeTraits<T>::Native) {
        if (useDataCopy) {
            DataCopy(wv, weightsGm, static_cast<uint32_t>(rowLen));
        } else {
            if (compact) {
                CopyIn1D(dxLoc, weightsGm, 0, rowLen);
            } else {
                CopyIn1D(wv, weightsGm, 0, rowLen);
            }
        }
    } else {
        if (useDataCopy) {
            DataCopy(wRaw, weightsGm, static_cast<uint32_t>(rowLen));
        } else {
            CopyIn1D(wRaw, weightsGm, 0, rowLen);
        }
    }
    SetFlag<HardEvent::MTE2_V>(EVENT_ID1);

    if (useDataCopy) {
        DataCopy(gLoc, gradsGm, nUb32);
        DataCopy(fLoc, featuresGm, nUb32);
    } else if (compact || outer == 1) {
        CopyIn1D(gLoc, gradsGm, 0, totalNum);
        CopyIn1D(fLoc, featuresGm, 0, totalNum);
    } else {
        CopyIn2D(gLoc, gradsGm, 0, outer, rowLen, rowLen, ubRow);
        CopyIn2D(fLoc, featuresGm, 0, outer, rowLen, rowLen, ubRow);
    }
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

    Duplicate(zero, ZeroCompute<CT>(), nUb32);

    WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);

    if constexpr (!ComputeTraits<T>::Native) {
        if (compact) {
            Cast(dxF, wRaw, RoundMode::CAST_NONE, static_cast<uint32_t>(rowLen));
        } else {
            Cast(wv, wRaw, RoundMode::CAST_NONE, static_cast<uint32_t>(rowLen));
        }
        PipeBarrier<PIPE_V>();
    }
    if (compact) {
        // Repeat the same source (stride zero). The source scratch is dead before dx is produced.
        uint64_t reserved = 0;
        const GatherMaskParams rp(1, static_cast<uint16_t>(outer), 0, 0);
        if constexpr (ComputeTraits<T>::Native) {
            GatherMask(wv, dxLoc, static_cast<uint8_t>(7), true, static_cast<uint32_t>(rowLen), rp, reserved);
        } else {
            GatherMask(wv, dxF, static_cast<uint8_t>(7), true, static_cast<uint32_t>(rowLen), rp, reserved);
        }
        PipeBarrier<PIPE_V>();
    } else if (outer > 1) {
        BroadcastPeriodRows<CT>(wv, static_cast<uint32_t>(rowLen), static_cast<uint32_t>(ubRow), outer);
        PipeBarrier<PIPE_V>();
    }

    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

    ComputeVectorBlock<T, true>(gLoc, fLoc, dxLoc, updLoc, wv, zero, mask,
                          gF, fF, dxF, updF, nUb, false, ZeroCompute<CT>());

    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    if (useDataCopy) {
        DataCopy(dxGm, dxLoc, nUb32);
        DataCopy(updGm, updLoc, nUb32);
    } else if (compact || outer == 1) {
        CopyOut1D(dxGm, 0, dxLoc, totalNum);
        CopyOut1D(updGm, 0, updLoc, totalNum);
    } else {
        CopyOut2D(dxGm, 0, dxLoc, outer, rowLen, rowLen, ubRow);
        CopyOut2D(updGm, 0, updLoc, outer, rowLen, rowLen, ubRow);
    }
}

// ============================================================================
// SCH_MODE 5: 单核微核 — 32B 对齐小 shape (纯 DataCopy + 1-shot Adds)
// ============================================================================
template <typename T>
__aicore__ inline void RunTinyAligned(
    GM_ADDR grads, GM_ADDR features, GM_ADDR weights,
    GM_ADDR dx, GM_ADDR update, const __gm__ PReluGradUpdateTilingData* td)
{
    using CT = typename ComputeTraits<T>::Type;
    AscendC::ICachePreLoad(2);
    if (GetBlockIdx() != 0) {
        return;
    }
    const int64_t totalNum = td->totalNum;
    if (totalNum <= 0) {
        return;
    }
    const int64_t outer = td->outerNum > 0 ? td->outerNum : 1;
    const int64_t chanNum = td->channelNum > 0 ? td->channelNum : 1;
    const int64_t inner = td->innerNum > 0 ? td->innerNum : 1;
    const int64_t periodLen = chanNum * inner;

    GlobalTensor<T> gradsGm, featuresGm, weightsGm, dxGm, updGm;
    gradsGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(grads));
    featuresGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(features));
    weightsGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(weights));
    dxGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(dx));
    updGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(update));

    const uint32_t n = static_cast<uint32_t>(totalNum);
    constexpr int64_t alignCompute = ALIGN_BYTES / static_cast<int64_t>(sizeof(CT));
    const int64_t rep8 = (chanNum + 7) >> 3;
    const int64_t kBlocks = inner / alignCompute;
    const bool useBrcb = (kBlocks >= 1 && kBlocks <= 4) && (rep8 <= 255);
    const int64_t wvMinElems = useBrcb ? ((rep8 * 8 * inner > totalNum) ? (rep8 * 8 * inner) : totalNum) : totalNum;
    const uint32_t nCmp = static_cast<uint32_t>((totalNum + CMP_UNIT_ELEMS - 1) / CMP_UNIT_ELEMS * CMP_UNIT_ELEMS);
    const uint32_t wvCap = static_cast<uint32_t>((wvMinElems + CMP_UNIT_ELEMS - 1) / CMP_UNIT_ELEMS * CMP_UNIT_ELEMS);
    const uint32_t rawStep = Align32(nCmp * static_cast<uint32_t>(sizeof(T))) + 32u;
    const uint32_t compStep = Align32(nCmp * static_cast<uint32_t>(sizeof(CT))) + 32u;
    const uint32_t wvStep = Align32(wvCap * static_cast<uint32_t>(sizeof(CT))) + 32u;
    const uint32_t maskStep = Align32(nCmp / 8u) + 32u;

    uint32_t off = 0u;
    LocalTensor<T> gLoc = MakeUb<T>(off, nCmp); off += rawStep;
    LocalTensor<T> fLoc = MakeUb<T>(off, nCmp); off += rawStep;
    LocalTensor<T> dxLoc = MakeUb<T>(off, nCmp); off += rawStep;
    LocalTensor<T> updLoc = MakeUb<T>(off, nCmp); off += rawStep;
    LocalTensor<CT> zero = MakeUb<CT>(off, nCmp); off += compStep;
    LocalTensor<CT> wv = MakeUb<CT>(off, wvCap); off += wvStep;
    LocalTensor<uint8_t> mask = MakeUb<uint8_t>(off, maskStep * 8u); off += maskStep;

    LocalTensor<float> gF, fF, dxF, updF;
    if constexpr (!ComputeTraits<T>::Native) {
        gF = MakeUb<float>(off, nCmp); off += compStep;
        fF = MakeUb<float>(off, nCmp); off += compStep;
        dxF = MakeUb<float>(off, nCmp); off += compStep;
        updF = MakeUb<float>(off, nCmp); off += compStep;
    }

    const uint32_t wRawOff = off;
    const uint32_t wRawElems = static_cast<uint32_t>(rep8 * 8);
    const uint32_t wRawStep = Align32(wRawElems * static_cast<uint32_t>(sizeof(T))) + 32u;
    LocalTensor<T> wRaw = MakeUb<T>(wRawOff, wRawElems); off += wRawStep;
    LocalTensor<uint16_t> wRawU16 = MakeUb<uint16_t>(wRawOff, wRawElems);
    LocalTensor<CT> wComp = MakeUb<CT>(off, wRawElems);

    if (useBrcb) {
        CopyIn1D(wRaw, weightsGm, 0, chanNum);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
        DataCopy(gLoc, gradsGm, n);
        DataCopy(fLoc, featuresGm, n);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

        Duplicate(zero, ZeroCompute<CT>(), n);

        WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);

        if constexpr (ComputeTraits<T>::Native) {
            const BrcbRepeatParams brp(static_cast<uint16_t>(kBlocks), static_cast<uint16_t>(8 * kBlocks));
            for (int64_t k = 0; k < kBlocks; ++k) {
                Brcb(wv[static_cast<uint32_t>(k * alignCompute)], wRaw, static_cast<uint8_t>(rep8), brp);
            }
        } else {
            Cast(wComp, wRaw, RoundMode::CAST_NONE, static_cast<uint32_t>(chanNum));
            PipeBarrier<PIPE_V>();
            const BrcbRepeatParams brp(static_cast<uint16_t>(kBlocks), static_cast<uint16_t>(8 * kBlocks));
            for (int64_t k = 0; k < kBlocks; ++k) {
                Brcb(wv[static_cast<uint32_t>(k * alignCompute)], wComp, static_cast<uint8_t>(rep8), brp);
            }
        }
        if (outer > 1) {
            PipeBarrier<PIPE_V>();
            BroadcastPeriodRows<CT>(wv, static_cast<uint32_t>(periodLen), static_cast<uint32_t>(periodLen), outer);
        }
        PipeBarrier<PIPE_V>();

        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    } else {
        const bool useDmaW = ComputeTraits<T>::Native || (chanNum > TINY_SCALAR_WEIGHT_THRESH);
        if (useDmaW) {
            CopyIn1D(wRaw, weightsGm, 0, chanNum);
            SetFlag<HardEvent::MTE2_S>(EVENT_ID1);
        }
        DataCopy(gLoc, gradsGm, n);
        DataCopy(fLoc, featuresGm, n);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

        Duplicate(zero, ZeroCompute<CT>(), n);

        const uint32_t inner32 = static_cast<uint32_t>(inner);
        if (useDmaW) {
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID1);
            uint32_t dstOff = 0u;
            for (uint32_t c = 0u; c < static_cast<uint32_t>(chanNum); ++c) {
                const CT w = ReadWeightFromUb<T>(wRaw, wRawU16, c);
                Duplicate(wv[dstOff], w, inner32);
                dstOff += inner32;
            }
        } else {
            uint32_t dstOff = 0u;
            for (int64_t c = 0; c < chanNum; ++c) {
                const CT w = LoadWeightScalar<T>(weightsGm, c);
                Duplicate(wv[dstOff], w, inner32);
                dstOff += inner32;
            }
        }

        if (outer > 1) {
            PipeBarrier<PIPE_V>();
            BroadcastPeriodRows<CT>(wv, static_cast<uint32_t>(periodLen), static_cast<uint32_t>(periodLen), outer);
        }
        PipeBarrier<PIPE_V>();

        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    }

    ComputeVectorBlock<T, true>(gLoc, fLoc, dxLoc, updLoc, wv, zero, mask,
                          gF, fF, dxF, updF, totalNum, false, ZeroCompute<CT>());

    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(dxGm, dxLoc, n);
    DataCopy(updGm, updLoc, n);
}

// ============================================================================
// SCH_MODE 6: 单核微核 — 任意非对齐小 shape (Copy2D + FillWeightRange 零 SetValue)
// ============================================================================
template <typename CT>
__aicore__ inline void ExpandTinyPeriodBrcb32(
    const LocalTensor<CT>& dst, const LocalTensor<CT>& wSrc,
    const LocalTensor<CT>& tmpBuf, uint32_t patOff, int64_t chanNum, int64_t inner)
{
    constexpr int64_t alignCompute = ALIGN_BYTES / static_cast<int64_t>(sizeof(CT));
    const int64_t rep8 = (chanNum + 7) >> 3;
    const uint8_t repU8 = static_cast<uint8_t>(rep8);
    constexpr int64_t blocks = 32 / alignCompute;
    const BrcbRepeatParams brp(static_cast<uint16_t>(blocks), static_cast<uint16_t>(8 * blocks));
    for (int64_t k = 0; k < blocks; ++k) {
        Brcb(tmpBuf[static_cast<uint32_t>(k * alignCompute)], wSrc, repU8, brp);
    }
    const uint32_t patVal = (1u << static_cast<uint32_t>(inner)) - 1u;
    const uint32_t patWords = static_cast<uint32_t>(rep8 * 8);
    LocalTensor<uint32_t> patU32 = MakeUb<uint32_t>(patOff, patWords);
    Duplicate(patU32, patVal, patWords);
    PipeBarrier<PIPE_V>();
    uint64_t rsvdCnt = 0;
    if constexpr (IsSameType<CT, half>::value) {
        LocalTensor<uint16_t> patU16 = MakeUb<uint16_t>(patOff, patWords * 2);
        GatherMask(dst, tmpBuf, patU16, true, static_cast<uint32_t>(chanNum * 32),
                   GatherMaskParams(1, 1, 8, 0), rsvdCnt);
    } else {
        GatherMask(dst, tmpBuf, patU32, true, static_cast<uint32_t>(chanNum * 32),
                   GatherMaskParams(1, 1, 8, 0), rsvdCnt);
    }
}

template <typename T>
__aicore__ inline void RunTinyUnaligned(
    GM_ADDR grads, GM_ADDR features, GM_ADDR weights,
    GM_ADDR dx, GM_ADDR update, const __gm__ PReluGradUpdateTilingData* td)
{
    using CT = typename ComputeTraits<T>::Type;
    AscendC::ICachePreLoad(2);
    if (GetBlockIdx() != 0) {
        return;
    }
    const int64_t totalNum = td->totalNum;
    if (totalNum <= 0) {
        return;
    }
    const int64_t outer = td->outerNum > 0 ? td->outerNum : 1;
    const int64_t chanNum = td->channelNum > 0 ? td->channelNum : 1;
    const int64_t inner = td->innerNum > 0 ? td->innerNum : 1;
    const int64_t periodLen = chanNum * inner;
    constexpr int64_t alignIn = ALIGN_BYTES / static_cast<int64_t>(sizeof(T));
    const int64_t ubPeriod = (periodLen + alignIn - 1) / alignIn * alignIn;
    // For a short unaligned period, replicate only the live lanes and use flat DMA.
    const bool compact = periodLen != ubPeriod && outer > 1 && outer <= 255 &&
                         periodLen <= 256 / static_cast<int64_t>(sizeof(CT));
    const int64_t nUb = compact ? totalNum : outer * ubPeriod;
    const bool useDataCopy = (ubPeriod == periodLen);

    GlobalTensor<T> gradsGm, featuresGm, weightsGm, dxGm, updGm;
    gradsGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(grads));
    featuresGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(features));
    weightsGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(weights));
    dxGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(dx));
    updGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(update));

    const uint32_t nUb32 = static_cast<uint32_t>(nUb);
    const uint32_t nCmp = static_cast<uint32_t>((nUb + CMP_UNIT_ELEMS - 1) / CMP_UNIT_ELEMS * CMP_UNIT_ELEMS);
    const uint32_t rawStep = Align32(nCmp * static_cast<uint32_t>(sizeof(T))) + 32u;
    const uint32_t compStep = Align32(nCmp * static_cast<uint32_t>(sizeof(CT))) + 32u;
    const uint32_t maskStep = Align32(nCmp / 8u) + 32u;

    uint32_t off = 0u;
    LocalTensor<T> gLoc = MakeUb<T>(off, nCmp); off += rawStep;
    LocalTensor<T> fLoc = MakeUb<T>(off, nCmp); off += rawStep;
    LocalTensor<T> dxLoc = MakeUb<T>(off, nCmp); off += rawStep;
    LocalTensor<T> updLoc = MakeUb<T>(off, nCmp); off += rawStep;
    LocalTensor<CT> zero = MakeUb<CT>(off, nCmp); off += compStep;
    LocalTensor<CT> wv = MakeUb<CT>(off, nCmp); off += compStep;
    LocalTensor<uint8_t> mask = MakeUb<uint8_t>(off, maskStep * 8u); off += maskStep;

    LocalTensor<float> gF, fF, dxF, updF;
    if constexpr (!ComputeTraits<T>::Native) {
        gF = MakeUb<float>(off, nCmp); off += compStep;
        fF = MakeUb<float>(off, nCmp); off += compStep;
        dxF = MakeUb<float>(off, nCmp); off += compStep;
        updF = MakeUb<float>(off, nCmp); off += compStep;
    }

    LocalTensor<CT> firstRow = wv;
    if (compact) {
        // dx storage is idle until the broadcast and its vector fence are complete.
        if constexpr (ComputeTraits<T>::Native) {
            firstRow = dxLoc;
        } else {
            firstRow = dxF;
        }
    }
    const uint32_t wRawOff = off;
    const int64_t rep8 = (chanNum + 7) >> 3;
    const uint32_t wRawElems = static_cast<uint32_t>(rep8 * 8);
    const uint32_t wRawStep = Align32(wRawElems * static_cast<uint32_t>(sizeof(T))) + 32u;
    LocalTensor<T> wRaw = MakeUb<T>(wRawOff, wRawElems); off += wRawStep;
    LocalTensor<uint16_t> wRawU16 = MakeUb<uint16_t>(wRawOff, wRawElems);
    LocalTensor<CT> wComp = MakeUb<CT>(off, wRawElems);
    if constexpr (!ComputeTraits<T>::Native) {
        off += Align32(wRawElems * static_cast<uint32_t>(sizeof(CT))) + 32u;
    }

    constexpr int64_t BRCB_TMP_MAX = 4096;
    const bool canBrcb32 = (inner >= 17 && inner <= 31 && rep8 * 256 <= BRCB_TMP_MAX && (ComputeTraits<T>::Native || chanNum >= 7));
    const bool canBrcb = canBrcb32 || ((rep8 <= 255) &&
                         ((IsSameType<CT, half>::value && inner >= 2 && inner <= 15 && rep8 * 128 <= BRCB_TMP_MAX) ||
                          (!IsSameType<CT, half>::value &&
                           ((inner >= 2 && inner <= 8 && rep8 * 64 <= BRCB_TMP_MAX) ||
                            (inner >= 9 && inner <= 15 && rep8 * 128 <= BRCB_TMP_MAX)))));

    const uint32_t patOff = off;
    off += 1024u;
    // tmpBuf 仅在 ComputeVectorBlock 之前使用，可独立占用尾段 UB（上限 <= 16KB，总 UB < 165KB）
    const int64_t tmpElems = canBrcb32 ? rep8 * 256 : canBrcb
        ? (IsSameType<CT, half>::value || inner >= 9 ? (rep8 * 128) : (rep8 * 64))
        : 64;
    LocalTensor<CT> tmpBuf = MakeUb<CT>(off, static_cast<uint32_t>(tmpElems));

    const bool useDmaW = chanNum > TINY_SCALAR_WEIGHT_THRESH;
    if (canBrcb || useDmaW) {
        CopyIn1D(wRaw, weightsGm, 0, chanNum);
        if (canBrcb) {
            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
        } else {
            SetFlag<HardEvent::MTE2_S>(EVENT_ID1);
        }
    }
    if (useDataCopy) {
        DataCopy(gLoc, gradsGm, nUb32);
        DataCopy(fLoc, featuresGm, nUb32);
    } else if (compact || outer == 1) {
        CopyIn1D(gLoc, gradsGm, 0, totalNum);
        CopyIn1D(fLoc, featuresGm, 0, totalNum);
    } else {
        CopyIn2D(gLoc, gradsGm, 0, outer, periodLen, periodLen, ubPeriod);
        CopyIn2D(fLoc, featuresGm, 0, outer, periodLen, periodLen, ubPeriod);
    }
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

    Duplicate(zero, ZeroCompute<CT>(), nUb32);

    if (canBrcb) {
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);

        if constexpr (ComputeTraits<T>::Native) {
            if (canBrcb32) {
                ExpandTinyPeriodBrcb32<CT>(firstRow, wRaw, tmpBuf, patOff, chanNum, inner);
            } else {
                ExpandSinglePeriodBrcb<CT>(firstRow, wRaw, tmpBuf, patOff, chanNum, inner, BRCB_TMP_MAX);
            }
        } else {
            Cast(wComp, wRaw, RoundMode::CAST_NONE, static_cast<uint32_t>(chanNum));
            PipeBarrier<PIPE_V>();
            if (canBrcb32) {
                ExpandTinyPeriodBrcb32<CT>(firstRow, wComp, tmpBuf, patOff, chanNum, inner);
            } else {
                ExpandSinglePeriodBrcb<CT>(firstRow, wComp, tmpBuf, patOff, chanNum, inner, BRCB_TMP_MAX);
            }
        }
    } else {
        // 仅构建单周期 wv[0..periodLen-1]，全程位掩码 Duplicate 零 SetValue / 零 S_V
        if (useDmaW) {
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID1);
            int64_t pos = 0;
            for (uint32_t c = 0u; c < static_cast<uint32_t>(chanNum); ++c) {
                const CT w = ReadWeightFromUb<T>(wRaw, wRawU16, c);
                FillWeightRange<CT>(firstRow, pos, inner, w);
                pos += inner;
            }
        } else {
            int64_t pos = 0;
            for (int64_t c = 0; c < chanNum; ++c) {
                const CT w = LoadWeightScalar<T>(weightsGm, c);
                FillWeightRange<CT>(firstRow, pos, inner, w);
                pos += inner;
            }
        }
    }
    if (outer > 1) {
        PipeBarrier<PIPE_V>();
        if (compact) {
            uint64_t reserved = 0;
            GatherMask(wv, firstRow, static_cast<uint8_t>(7), true, static_cast<uint32_t>(periodLen),
                       GatherMaskParams(1, static_cast<uint16_t>(outer), 0, 0), reserved);
        } else {
            BroadcastPeriodRows<CT>(wv, static_cast<uint32_t>(periodLen), static_cast<uint32_t>(ubPeriod), outer);
        }
    }
    PipeBarrier<PIPE_V>();

    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

    ComputeVectorBlock<T, true>(gLoc, fLoc, dxLoc, updLoc, wv, zero, mask,
                          gF, fF, dxF, updF, nUb, false, ZeroCompute<CT>());

    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    if (useDataCopy) {
        DataCopy(dxGm, dxLoc, nUb32);
        DataCopy(updGm, updLoc, nUb32);
    } else if (compact || outer == 1) {
        CopyOut1D(dxGm, 0, dxLoc, totalNum);
        CopyOut1D(updGm, 0, updLoc, totalNum);
    } else {
        CopyOut2D(dxGm, 0, dxLoc, outer, periodLen, periodLen, ubPeriod);
        CopyOut2D(updGm, 0, updLoc, outer, periodLen, periodLen, ubPeriod);
    }
}

template <typename T>
__aicore__ inline void IssueFlatTileIn(
    const LocalTensor<T>& gDst, const LocalTensor<T>& fDst,
    const GlobalTensor<T>& gradsGm, const GlobalTensor<T>& featuresGm,
    int64_t tileIdx, int64_t groupRuns, int64_t totalRuns, int64_t inner, bool aligned1D)
{
    const int64_t runBase = tileIdx * groupRuns;
    int64_t runs = totalRuns - runBase;
    if (runs > groupRuns) {
        runs = groupRuns;
    }
    const int64_t elemOff = runBase * inner;
    const int64_t tileElems = runs * inner;
    if (aligned1D) {
        DataCopy(gDst, gradsGm[static_cast<uint64_t>(elemOff)], static_cast<uint32_t>(tileElems));
        DataCopy(fDst, featuresGm[static_cast<uint64_t>(elemOff)], static_cast<uint32_t>(tileElems));
    } else {
        CopyIn1D(gDst, gradsGm, elemOff, tileElems);
        CopyIn1D(fDst, featuresGm, elemOff, tileElems);
    }
}

// ============================================================================
// SCH_MODE 1: 1D 对齐连续大块 + Ping-Pong + 权重 UB 缓存 + 原生 fp16
// ============================================================================
template <typename T>
__aicore__ __attribute__((noinline)) void RunFlat1D(
    GM_ADDR grads, GM_ADDR features, GM_ADDR weights,
    GM_ADDR dx, GM_ADDR update, const __gm__ PReluGradUpdateTilingData* td)
{
    using CT = typename ComputeTraits<T>::Type;
    const int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
    const int64_t usedCoreNum = static_cast<int64_t>(td->usedCoreNum);
    if (td->totalNum <= 0 || usedCoreNum <= 0 || blockIdx >= usedCoreNum) {
        return;
    }
    int64_t begin = 0;
    int64_t end = 0;
    BalancedCoreRange(blockIdx, td->totalTiles, usedCoreNum, begin, end);
    if (begin >= end) {
        return;
    }

    const int64_t inner = td->innerNum;
    const int64_t chanNum = td->channelNum > 0 ? td->channelNum : 1;
    const int64_t totalRuns = td->outerNum * chanNum;
    const int64_t groupRuns = td->blockRows > 0 ? td->blockRows : 1;
    const int64_t ubFactor = td->ubFactor;
    const bool scalarWeight = (td->weightMode == PRELU_WEIGHT_SCALAR);
    const bool cacheWeights = !scalarWeight && (chanNum <= MAX_CACHED_WEIGHTS);

    GlobalTensor<T> gradsGm, featuresGm, weightsGm, dxGm, updGm;
    gradsGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(grads));
    featuresGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(features));
    weightsGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(weights));
    dxGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(dx));
    updGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(update));

    const uint32_t slotElems = static_cast<uint32_t>(ubFactor + CMP_UNIT_ELEMS);
    const uint32_t rawStep = Align32(slotElems * static_cast<uint32_t>(sizeof(T))) + 32u;
    const uint32_t compStep = Align32(slotElems * static_cast<uint32_t>(sizeof(CT))) + 32u;
    const uint32_t maskStep = Align32(slotElems / 8u) + 32u;

    uint32_t off = 0u;
    LocalTensor<T> gSlot[2], fSlot[2], dxSlot[2], updSlot[2];
    for (int32_t s = 0; s < 2; ++s) {
        gSlot[s] = MakeUb<T>(off, slotElems); off += rawStep;
        fSlot[s] = MakeUb<T>(off, slotElems); off += rawStep;
        dxSlot[s] = MakeUb<T>(off, slotElems); off += rawStep;
        updSlot[s] = MakeUb<T>(off, slotElems); off += rawStep;
    }
    LocalTensor<CT> wv = MakeUb<CT>(off, slotElems); off += compStep;
    LocalTensor<CT> zero = MakeUb<CT>(off, slotElems); off += compStep;
    LocalTensor<uint8_t> mask = MakeUb<uint8_t>(off, maskStep * 8u); off += maskStep;

    LocalTensor<float> gF, fF, dxF, updF;
    uint32_t gFOff = 0u;
    if constexpr (!ComputeTraits<T>::Native) {
        gFOff = off;
        gF = MakeUb<float>(off, slotElems); off += compStep;
        fF = MakeUb<float>(off, slotElems); off += compStep;
        dxF = MakeUb<float>(off, slotElems); off += compStep;
        updF = MakeUb<float>(off, slotElems); off += compStep;
    }
    const uint32_t wTblElems = static_cast<uint32_t>(cacheWeights ? chanNum : 8);
    LocalTensor<CT> wTable = MakeUb<CT>(off, wTblElems);

    Duplicate(zero, ZeroCompute<CT>(), static_cast<uint32_t>(ubFactor));
    CT w0 = ZeroCompute<CT>();
    if (scalarWeight) {
        w0 = LoadWeightScalar<T>(weightsGm, 0);
    } else if (cacheWeights) {
        PreloadWeightTable<T>(wTable, MakeUb<T>(gFOff, wTblElems), weightsGm, chanNum);
    }

    const bool aligned1D = ((inner * static_cast<int64_t>(sizeof(T))) & (ALIGN_BYTES - 1)) == 0;
    constexpr int64_t vecUnit = static_cast<int64_t>(ComputeTraits<T>::VecElems);
    constexpr int64_t vecShift = IsSameType<CT, half>::value ? 7 : 6;
    constexpr int64_t alignCompute = ALIGN_BYTES / static_cast<int64_t>(sizeof(CT));
    const bool directMuls = !scalarWeight && ((inner & (vecUnit - 1)) == 0) && (inner > 0) && ((inner >> vecShift) <= 255);
    const bool alignedInnerW = ((inner & (alignCompute - 1)) == 0);

    IssueFlatTileIn(gSlot[0], fSlot[0], gradsGm, featuresGm, begin, groupRuns, totalRuns, inner, aligned1D);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID1);

    const int64_t count = end - begin;
    for (int64_t iter = 0; iter < count; ++iter) {
        const int64_t t = begin + iter;
        const int32_t slot = static_cast<int32_t>(iter & 1);
        const int32_t nextSlot = slot ^ 1;
        const event_t slotEv = static_cast<event_t>(slot);
        const event_t nextEv = static_cast<event_t>(nextSlot);

        if (iter + 1 < count) {
            WaitFlag<HardEvent::V_MTE2>(nextEv);
            IssueFlatTileIn(gSlot[nextSlot], fSlot[nextSlot], gradsGm, featuresGm,
                            t + 1, groupRuns, totalRuns, inner, aligned1D);
            SetFlag<HardEvent::MTE2_V>(nextEv);
        }

        const int64_t runBase = t * groupRuns;
        int64_t runs = totalRuns - runBase;
        if (runs > groupRuns) {
            runs = groupRuns;
        }
        const int64_t elemOff = runBase * inner;
        const int64_t tileElems = runs * inner;

        WaitFlag<HardEvent::MTE2_V>(slotEv);
        WaitFlag<HardEvent::MTE3_V>(slotEv);

        if (scalarWeight) {
            ComputeVectorBlock<T>(gSlot[slot], fSlot[slot], dxSlot[slot], updSlot[slot],
                                  wv, zero, mask, gF, fF, dxF, updF, tileElems, true, w0);
        } else if (runs == 1) {
            const uint32_t c0 = static_cast<uint32_t>(runBase % chanNum);
            const CT wSingle = cacheWeights ? wTable.GetValue(c0)
                                            : LoadWeightScalar<T>(weightsGm, static_cast<int64_t>(c0));
            ComputeVectorBlock<T>(gSlot[slot], fSlot[slot], dxSlot[slot], updSlot[slot],
                                  wv, zero, mask, gF, fF, dxF, updF, tileElems, true, wSingle);
        } else if (directMuls) {
            const uint32_t n = static_cast<uint32_t>(tileElems);
            const uint32_t nCmp = static_cast<uint32_t>((tileElems + CMP_UNIT_ELEMS - 1) / CMP_UNIT_ELEMS * CMP_UNIT_ELEMS);
            const int32_t chan32 = static_cast<int32_t>(chanNum);
            int32_t c = static_cast<int32_t>(runBase % chanNum);
            const uint32_t inner32 = static_cast<uint32_t>(inner);
            const uint8_t repVec = static_cast<uint8_t>(inner >> vecShift);
            const UnaryRepeatParams rp(1, 1, 8, 8);

            if constexpr (ComputeTraits<T>::Native) {
                Compares(mask, fSlot[slot], static_cast<T>(0), CMPMODE::GT, nCmp);
                Mul(updSlot[slot], fSlot[slot], gSlot[slot], n);
                const CT wFirst = cacheWeights ? wTable.GetValue(static_cast<uint32_t>(c))
                                               : LoadWeightScalar<T>(weightsGm, c);
                Muls<T, true>(dxSlot[slot], gSlot[slot], wFirst, static_cast<uint64_t>(vecUnit), repVec, rp);
                if (++c == chan32) {
                    c = 0;
                }
                uint32_t wOff = inner32;
                for (int64_t r = 1; r < runs; ++r) {
                    const CT w = cacheWeights ? wTable.GetValue(static_cast<uint32_t>(c))
                                              : LoadWeightScalar<T>(weightsGm, c);
                    Muls<T, false>(dxSlot[slot][wOff], gSlot[slot][wOff], w, static_cast<uint64_t>(vecUnit), repVec, rp);
                    wOff += inner32;
                    if (++c == chan32) {
                        c = 0;
                    }
                }
                PipeBarrier<PIPE_V>();
                Select(dxSlot[slot], mask, gSlot[slot], dxSlot[slot], SELMODE::VSEL_TENSOR_TENSOR_MODE, n);
                Select(updSlot[slot], mask, zero, updSlot[slot], SELMODE::VSEL_TENSOR_TENSOR_MODE, n);
            } else {
                Cast(gF, gSlot[slot], RoundMode::CAST_NONE, n);
                Cast(fF, fSlot[slot], RoundMode::CAST_NONE, n);
                PipeBarrier<PIPE_V>();
                Compares(mask, fF, 0.0f, CMPMODE::GT, nCmp);
                Mul(updF, fF, gF, n);
                const float wFirst = cacheWeights ? wTable.GetValue(static_cast<uint32_t>(c))
                                                  : LoadWeightScalar<T>(weightsGm, c);
                Muls<float, true>(dxF, gF, wFirst, static_cast<uint64_t>(64), repVec, rp);
                if (++c == chan32) {
                    c = 0;
                }
                uint32_t wOff = inner32;
                for (int64_t r = 1; r < runs; ++r) {
                    const float w = cacheWeights ? wTable.GetValue(static_cast<uint32_t>(c))
                                                 : LoadWeightScalar<T>(weightsGm, c);
                    Muls<float, false>(dxF[wOff], gF[wOff], w, static_cast<uint64_t>(64), repVec, rp);
                    wOff += inner32;
                    if (++c == chan32) {
                        c = 0;
                    }
                }
                PipeBarrier<PIPE_V>();
                Select(dxF, mask, gF, dxF, SELMODE::VSEL_TENSOR_TENSOR_MODE, n);
                Select(updF, mask, zero, updF, SELMODE::VSEL_TENSOR_TENSOR_MODE, n);
                PipeBarrier<PIPE_V>();
                Cast(dxSlot[slot], dxF, RoundMode::CAST_RINT, n);
                Cast(updSlot[slot], updF, RoundMode::CAST_RINT, n);
            }
        } else {
            const int32_t chan32 = static_cast<int32_t>(chanNum);
            int32_t c = static_cast<int32_t>(runBase % chanNum);
            if (alignedInnerW) {
                const uint32_t inner32 = static_cast<uint32_t>(inner);
                uint32_t wOff = 0u;
                for (int64_t r = 0; r < runs; ++r) {
                    const CT w = cacheWeights ? wTable.GetValue(static_cast<uint32_t>(c))
                                              : LoadWeightScalar<T>(weightsGm, c);
                    Duplicate(wv[wOff], w, inner32);
                    wOff += inner32;
                    if (++c == chan32) {
                        c = 0;
                    }
                }
            } else {
                int64_t wOff = 0;
                for (int64_t r = 0; r < runs; ++r) {
                    const CT w = cacheWeights ? wTable.GetValue(static_cast<uint32_t>(c))
                                              : LoadWeightScalar<T>(weightsGm, c);
                    FillWeightRange<CT>(wv, wOff, inner, w);
                    wOff += inner;
                    if (++c == chan32) {
                        c = 0;
                    }
                }
            }
            PipeBarrier<PIPE_V>();
            ComputeVectorBlock<T>(gSlot[slot], fSlot[slot], dxSlot[slot], updSlot[slot],
                                  wv, zero, mask, gF, fF, dxF, updF, tileElems, false, ZeroCompute<CT>());
        }

        SetFlag<HardEvent::V_MTE2>(slotEv);
        SetFlag<HardEvent::V_MTE3>(slotEv);
        WaitFlag<HardEvent::V_MTE3>(slotEv);
        if (aligned1D) {
            DataCopy(dxGm[static_cast<uint64_t>(elemOff)], dxSlot[slot], static_cast<uint32_t>(tileElems));
            DataCopy(updGm[static_cast<uint64_t>(elemOff)], updSlot[slot], static_cast<uint32_t>(tileElems));
        } else {
            CopyOut1D(dxGm, elemOff, dxSlot[slot], tileElems);
            CopyOut1D(updGm, elemOff, updSlot[slot], tileElems);
        }
        SetFlag<HardEvent::MTE3_V>(slotEv);
    }

    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
}

template <typename T>
__aicore__ inline void IssuePeriodicTileIn(
    const LocalTensor<T>& gDst, const LocalTensor<T>& fDst,
    const GlobalTensor<T>& gradsGm, const GlobalTensor<T>& featuresGm,
    int64_t tileIdx, int64_t periodsPerTile, int64_t outerNum,
    int64_t chanNum, int64_t periodLen, int64_t alignedPeriod, bool use2dPad)
{
    const int64_t outerBase = tileIdx * periodsPerTile;
    int64_t periods = outerNum - outerBase;
    if (periods > periodsPerTile) {
        periods = periodsPerTile;
    }
    const int64_t elemOff = outerBase * periodLen;
    if (use2dPad) {
        CopyIn2D(gDst, gradsGm, elemOff, periods, chanNum, chanNum, alignedPeriod);
        CopyIn2D(fDst, featuresGm, elemOff, periods, chanNum, chanNum, alignedPeriod);
    } else {
        const int64_t tileElems = periods * periodLen;
        CopyIn1D(gDst, gradsGm, elemOff, tileElems);
        CopyIn1D(fDst, featuresGm, elemOff, tileElems);
    }
}

// ============================================================================
// SCH_MODE 2: 小 inner 周期权重物化 + Ping-Pong + 原生 fp16
// ============================================================================
template <typename T>
__aicore__ __attribute__((noinline)) void RunPeriodic(
    GM_ADDR grads, GM_ADDR features, GM_ADDR weights,
    GM_ADDR dx, GM_ADDR update, const __gm__ PReluGradUpdateTilingData* td)
{
    using CT = typename ComputeTraits<T>::Type;
    const int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
    const int64_t usedCoreNum = static_cast<int64_t>(td->usedCoreNum);
    if (td->totalNum <= 0 || usedCoreNum <= 0 || blockIdx >= usedCoreNum) {
        return;
    }
    int64_t begin = 0;
    int64_t end = 0;
    BalancedCoreRange(blockIdx, td->totalTiles, usedCoreNum, begin, end);
    if (begin >= end) {
        return;
    }

    const int64_t inner = td->innerNum;
    const int64_t chanNum = td->channelNum > 0 ? td->channelNum : 1;
    const int64_t periodLen = chanNum * inner;
    const int64_t alignedPeriod = (td->alignedPeriod > 0) ? static_cast<int64_t>(td->alignedPeriod) : periodLen;
    const int64_t periodsPerTile = td->blockRows > 0 ? td->blockRows : 1;
    const int64_t ubFactor = td->ubFactor;
    const bool scalarWeight = (td->weightMode == PRELU_WEIGHT_SCALAR);
    const bool use2dInner1 = (inner == 1) && !scalarWeight && (chanNum <= MAX_CACHED_WEIGHTS);
    const bool use2dPad = use2dInner1 && (alignedPeriod != periodLen);

    GlobalTensor<T> gradsGm, featuresGm, weightsGm, dxGm, updGm;
    gradsGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(grads));
    featuresGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(features));
    weightsGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(weights));
    dxGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(dx));
    updGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(update));

    const uint32_t slotElems = static_cast<uint32_t>(ubFactor + CMP_UNIT_ELEMS);
    const uint32_t rawStep = Align32(slotElems * static_cast<uint32_t>(sizeof(T))) + 32u;
    const uint32_t compStep = Align32(slotElems * static_cast<uint32_t>(sizeof(CT))) + 32u;
    const uint32_t maskStep = Align32(slotElems / 8u) + 32u;

    uint32_t off = 0u;
    LocalTensor<T> gSlot[2], fSlot[2], dxSlot[2], updSlot[2];
    for (int32_t s = 0; s < 2; ++s) {
        gSlot[s] = MakeUb<T>(off, slotElems); off += rawStep;
        fSlot[s] = MakeUb<T>(off, slotElems); off += rawStep;
        dxSlot[s] = MakeUb<T>(off, slotElems); off += rawStep;
        updSlot[s] = MakeUb<T>(off, slotElems); off += rawStep;
    }
    const uint32_t wpatStep = Align32(static_cast<uint32_t>(alignedPeriod + 128) * static_cast<uint32_t>(sizeof(CT))) + 32u;
    LocalTensor<CT> wpat = MakeUb<CT>(off, static_cast<uint32_t>(alignedPeriod + 128)); off += wpatStep;
    LocalTensor<CT> wv = MakeUb<CT>(off, slotElems); off += compStep;
    LocalTensor<CT> zero = MakeUb<CT>(off, slotElems); off += compStep;
    LocalTensor<uint8_t> mask = MakeUb<uint8_t>(off, maskStep * 8u); off += maskStep;

    LocalTensor<float> gF, fF, dxF, updF;
    uint32_t gFOff = 0u;
    if constexpr (!ComputeTraits<T>::Native) {
        gFOff = off;
        gF = MakeUb<float>(off, slotElems); off += compStep;
        fF = MakeUb<float>(off, slotElems); off += compStep;
        dxF = MakeUb<float>(off, slotElems); off += compStep;
        updF = MakeUb<float>(off, slotElems); off += compStep;
    }

    Duplicate(zero, ZeroCompute<CT>(), static_cast<uint32_t>(ubFactor));
    CT w0 = ZeroCompute<CT>();
    if (scalarWeight) {
        w0 = LoadWeightScalar<T>(weightsGm, 0);
    } else {
        if (use2dInner1) {
            if constexpr (ComputeTraits<T>::Native) {
                CopyIn1D(wpat, weightsGm, 0, chanNum);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            } else {
                LocalTensor<T> wRawScratch = MakeUb<T>(gFOff, static_cast<uint32_t>(chanNum));
                CopyIn1D(wRawScratch, weightsGm, 0, chanNum);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                Cast(wpat, wRawScratch, RoundMode::CAST_NONE, static_cast<uint32_t>(chanNum));
                PipeBarrier<PIPE_V>();
            }
        } else {
            const int64_t rep = alignedPeriod / periodLen;
            const int64_t rep8 = (chanNum + 7) >> 3;
            const bool canBrcbPer = (chanNum <= MAX_CACHED_WEIGHTS) && (rep8 <= 255) &&
                                    ((IsSameType<CT, half>::value && inner >= 2 && inner <= 15 && rep8 * 128 <= static_cast<int64_t>(slotElems)) ||
                                     (!IsSameType<CT, half>::value &&
                                      ((inner >= 2 && inner <= 8 && rep8 * 64 <= static_cast<int64_t>(slotElems)) ||
                                       (inner >= 9 && inner <= 15 && rep8 * 128 <= static_cast<int64_t>(slotElems)))));
            if (canBrcbPer) {
                // 复用 gSlot[0]/fSlot[0] 与 wv 作为 Init 临时缓冲（尚无 MTE2 在途）：零标量循环构建 wpat
                LocalTensor<CT> wSrc = MakeUb<CT>(0u, static_cast<uint32_t>(rep8 * 8));
                if constexpr (ComputeTraits<T>::Native) {
                    CopyIn1D(wSrc, weightsGm, 0, chanNum);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                } else {
                    LocalTensor<T> wRawScratch = MakeUb<T>(gFOff, static_cast<uint32_t>(chanNum));
                    CopyIn1D(wRawScratch, weightsGm, 0, chanNum);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    Cast(wSrc, wRawScratch, RoundMode::CAST_NONE, static_cast<uint32_t>(chanNum));
                    PipeBarrier<PIPE_V>();
                }
                const uint32_t patOffPer = Align32(static_cast<uint32_t>(rep8 * 8) * static_cast<uint32_t>(sizeof(CT))) + 32u;
                ExpandSinglePeriodBrcb<CT>(wpat, wSrc, wv, patOffPer, chanNum, inner, static_cast<int64_t>(slotElems));
                if (rep > 1) {
                    PipeBarrier<PIPE_V>();
                    const CT zPer = ZeroCompute<CT>();
                    // 将单周期 wpat[0..periodLen-1] 拼接 rep 份，若 periodLen 非 32B 对齐则逐次偏移（用 Fill 或 Adds）
                    // 注意 Adds 要求 dst 32B 对齐：利用 GatherMask 一次从 1 份展开或直接做 rep 次 Brcb+GatherMask 到 wpat?
                    // 当 periodLen 非 32B 对齐时，重复构造 wSrc 拷贝 rep 份后一次 Brcb+GatherMask 即可零对齐限制！
                    const int64_t totalC = rep * chanNum;
                    const int64_t rep8All = (totalC + 7) >> 3;
                    if (rep8All <= 255 && ((IsSameType<CT, half>::value || inner >= 9) ? (rep8All * 128) : (rep8All * 64)) <= static_cast<int64_t>(slotElems) &&
                        static_cast<uint32_t>(totalC * static_cast<int64_t>(sizeof(CT))) + 1024u < rawStep * 2u) {
                        // 把 wSrc 拼成 rep 份（若 chanNum 32B 对齐直接 Adds，否则逐元素标量仅 rep*chanNum 次但 chanNum 很小）
                        constexpr int64_t alignComp = ALIGN_BYTES / static_cast<int64_t>(sizeof(CT));
                        if ((chanNum & (alignComp - 1)) == 0) {
                            for (int64_t r = 1; r < rep; ++r) {
                                Adds(wSrc[static_cast<uint32_t>(r * chanNum)], wSrc, zPer, static_cast<uint32_t>(chanNum));
                            }
                            PipeBarrier<PIPE_V>();
                            const uint32_t patOffAll = Align32(static_cast<uint32_t>(rep8All * 8) * static_cast<uint32_t>(sizeof(CT))) + 32u;
                            ExpandSinglePeriodBrcb<CT>(wpat, wSrc, wv, patOffAll, totalC, inner, static_cast<int64_t>(slotElems));
                        } else {
                            // chanNum 非 32B 对齐且 rep > 1：回退到 wv 标量表 + FillWeightRange（仅占极少奇通道）
                            SetFlag<HardEvent::V_S>(EVENT_ID0);
                            WaitFlag<HardEvent::V_S>(EVENT_ID0);
                            int64_t base = periodLen;
                            for (int64_t r = 1; r < rep; ++r) {
                                for (int64_t c = 0; c < chanNum; ++c) {
                                    FillWeightRange<CT>(wpat, base, inner, wSrc.GetValue(static_cast<uint32_t>(c)));
                                    base += inner;
                                }
                            }
                            SetFlag<HardEvent::S_V>(EVENT_ID0);
                            WaitFlag<HardEvent::S_V>(EVENT_ID0);
                        }
                    } else if ((periodLen & (ALIGN_BYTES / static_cast<int64_t>(sizeof(CT)) - 1)) == 0) {
                        for (int64_t r = 1; r < rep; ++r) {
                            Adds(wpat[static_cast<uint32_t>(r * periodLen)], wpat, zPer, static_cast<uint32_t>(periodLen));
                        }
                    } else {
                        SetFlag<HardEvent::V_S>(EVENT_ID0);
                        WaitFlag<HardEvent::V_S>(EVENT_ID0);
                        int64_t base = periodLen;
                        for (int64_t r = 1; r < rep; ++r) {
                            for (int64_t c = 0; c < chanNum; ++c) {
                                FillWeightRange<CT>(wpat, base, inner, wSrc.GetValue(static_cast<uint32_t>(c)));
                                base += inner;
                            }
                        }
                        SetFlag<HardEvent::S_V>(EVENT_ID0);
                        WaitFlag<HardEvent::S_V>(EVENT_ID0);
                    }
                }
                PipeBarrier<PIPE_V>();
            } else {
                const uint32_t wTblElems = static_cast<uint32_t>(chanNum <= MAX_CACHED_WEIGHTS ? chanNum : 8);
                LocalTensor<CT> wTable = wv;
                if (chanNum <= MAX_CACHED_WEIGHTS) {
                    PreloadWeightTable<T>(wTable, MakeUb<T>(gFOff, wTblElems), weightsGm, chanNum);
                }
                int64_t base = 0;
                for (int64_t r = 0; r < rep; ++r) {
                    for (int64_t c = 0; c < chanNum; ++c) {
                        const CT w = (chanNum <= MAX_CACHED_WEIGHTS)
                                         ? wTable.GetValue(static_cast<uint32_t>(c))
                                         : LoadWeightScalar<T>(weightsGm, c);
                        FillWeightRange<CT>(wpat, base, inner, w);
                        base += inner;
                    }
                }
                SetFlag<HardEvent::S_V>(EVENT_ID0);
                WaitFlag<HardEvent::S_V>(EVENT_ID0);
                PipeBarrier<PIPE_V>();
            }
        }

        const uint32_t ap32 = static_cast<uint32_t>(alignedPeriod);
        const uint32_t copyElems = use2dPad ? static_cast<uint32_t>(chanNum) : ap32;
        const int64_t prefillCopies = use2dPad
            ? periodsPerTile
            : ((periodsPerTile * periodLen + alignedPeriod - 1) / alignedPeriod);
        const int64_t repStrideBlks = (alignedPeriod * static_cast<int64_t>(sizeof(CT))) >> 5;
        constexpr uint32_t vecElems = ComputeTraits<T>::VecElems;
        const CT z = ZeroCompute<CT>();
        if (prefillCopies > 0 && prefillCopies <= 255 && repStrideBlks > 0 && repStrideBlks <= 255 &&
            static_cast<uint64_t>(prefillCopies - 1) * ap32 + copyElems <= slotElems) {
            const UnaryRepeatParams rp(1, 1, static_cast<uint8_t>(repStrideBlks), 0);
            for (uint32_t col = 0u; col < copyElems; col += vecElems) {
                const uint32_t m = (copyElems - col > vecElems) ? vecElems : (copyElems - col);
                Adds(wv[col], wpat[col], z, static_cast<uint64_t>(m), static_cast<uint8_t>(prefillCopies), rp);
            }
        } else {
            uint32_t wOff = 0u;
            for (int64_t k = 0; k < prefillCopies; ++k) {
                if (wOff + copyElems <= slotElems) {
                    Adds(wv[wOff], wpat, z, copyElems);
                }
                wOff += ap32;
            }
        }
        PipeBarrier<PIPE_V>();
    }

    IssuePeriodicTileIn(gSlot[0], fSlot[0], gradsGm, featuresGm, begin,
                        periodsPerTile, td->outerNum, chanNum, periodLen, alignedPeriod, use2dPad);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID1);

    const int64_t count = end - begin;
    for (int64_t iter = 0; iter < count; ++iter) {
        const int64_t t = begin + iter;
        const int32_t slot = static_cast<int32_t>(iter & 1);
        const int32_t nextSlot = slot ^ 1;
        const event_t slotEv = static_cast<event_t>(slot);
        const event_t nextEv = static_cast<event_t>(nextSlot);

        if (iter + 1 < count) {
            WaitFlag<HardEvent::V_MTE2>(nextEv);
            IssuePeriodicTileIn(gSlot[nextSlot], fSlot[nextSlot], gradsGm, featuresGm,
                                t + 1, periodsPerTile, td->outerNum, chanNum, periodLen, alignedPeriod, use2dPad);
            SetFlag<HardEvent::MTE2_V>(nextEv);
        }

        const int64_t outerBase = t * periodsPerTile;
        int64_t periods = td->outerNum - outerBase;
        if (periods > periodsPerTile) {
            periods = periodsPerTile;
        }
        const int64_t elemOff = outerBase * periodLen;
        const int64_t tileElems = use2dPad ? (periods * alignedPeriod) : (periods * periodLen);

        WaitFlag<HardEvent::MTE2_V>(slotEv);
        WaitFlag<HardEvent::MTE3_V>(slotEv);

        ComputeVectorBlock<T>(gSlot[slot], fSlot[slot], dxSlot[slot], updSlot[slot],
                              wv, zero, mask, gF, fF, dxF, updF, tileElems, scalarWeight, w0);

        SetFlag<HardEvent::V_MTE2>(slotEv);
        SetFlag<HardEvent::V_MTE3>(slotEv);
        WaitFlag<HardEvent::V_MTE3>(slotEv);
        if (use2dPad) {
            CopyOut2D(dxGm, elemOff, dxSlot[slot], periods, chanNum, chanNum, alignedPeriod);
            CopyOut2D(updGm, elemOff, updSlot[slot], periods, chanNum, chanNum, alignedPeriod);
        } else {
            CopyOut1D(dxGm, elemOff, dxSlot[slot], tileElems);
            CopyOut1D(updGm, elemOff, updSlot[slot], tileElems);
        }
        SetFlag<HardEvent::MTE3_V>(slotEv);
    }

    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
}

struct RowsGeneralTileDesc {
    int64_t elemOff;
    int64_t rows;
    int64_t rowElems;
    int64_t rowStrideElems;
    int64_t ubRowElems;
    int64_t weightIdxBase;
    int64_t weightStride;
    int64_t wVecOff;
    bool perRowWeight;
};

__aicore__ inline RowsGeneralTileDesc DecodeRowsGeneralTile(
    int64_t t, int32_t mode, int64_t outer, int64_t chanNum, int64_t inner, int64_t ubFactor,
    int64_t groupRuns, int64_t chunksPerRun, int64_t totalRuns, int64_t ubRowElemsRun,
    int64_t blockRows, int64_t rowBlocks, int64_t ubRowElemsChan,
    int64_t colChunk, int64_t alignElems, bool scalarWeight, bool useVec)
{
    RowsGeneralTileDesc d;
    if (mode == PRELU_TILING_MODE_RUN) {
        if (chunksPerRun > 1) {
            const int64_t run = t / chunksPerRun;
            const int64_t k = t - run * chunksPerRun;
            int64_t n = inner - k * ubFactor;
            if (n > ubFactor) {
                n = ubFactor;
            }
            const int64_t c = scalarWeight ? 0 : (run % chanNum);
            d.elemOff = run * inner + k * ubFactor;
            d.rows = 1;
            d.rowElems = n;
            d.rowStrideElems = n;
            d.ubRowElems = n;
            d.weightIdxBase = c;
            d.weightStride = 0;
            d.wVecOff = useVec ? (c * inner + k * ubFactor) : 0;
            d.perRowWeight = false;
        } else {
            const int64_t runBase = t * groupRuns;
            int64_t runs = totalRuns - runBase;
            if (runs > groupRuns) {
                runs = groupRuns;
            }
            d.elemOff = runBase * inner;
            d.rows = runs;
            d.rowElems = inner;
            d.rowStrideElems = inner;
            d.ubRowElems = ubRowElemsRun;
            d.weightIdxBase = scalarWeight ? 0 : runBase;
            d.weightStride = scalarWeight ? 0 : 1;
            d.wVecOff = useVec ? ((runBase % chanNum) * inner) : 0;
            d.perRowWeight = true;
        }
    } else if (colChunk > 0) {
        const int64_t cBlock = t / rowBlocks;
        const int64_t rb = t - cBlock * rowBlocks;
        const int64_t cBegin = cBlock * colChunk;
        int64_t cElems = chanNum - cBegin;
        if (cElems > colChunk) {
            cElems = colChunk;
        }
        const int64_t rowBegin = rb * blockRows;
        int64_t rows = outer - rowBegin;
        if (rows > blockRows) {
            rows = blockRows;
        }
        d.elemOff = rowBegin * chanNum + cBegin;
        d.rows = rows;
        d.rowElems = cElems;
        d.rowStrideElems = chanNum;
        d.ubRowElems = ((cElems + alignElems - 1) / alignElems) * alignElems;
        d.weightIdxBase = scalarWeight ? 0 : cBegin;
        d.weightStride = 0;
        d.wVecOff = scalarWeight ? 0 : cBegin;
        d.perRowWeight = false;
    } else {
        const int64_t c = t / rowBlocks;
        const int64_t rb = t - c * rowBlocks;
        const int64_t rowBegin = rb * blockRows;
        int64_t rows = outer - rowBegin;
        if (rows > blockRows) {
            rows = blockRows;
        }
        d.elemOff = (rowBegin * chanNum + c) * inner;
        d.rows = rows;
        d.rowElems = inner;
        d.rowStrideElems = chanNum * inner;
        d.ubRowElems = ubRowElemsChan;
        d.weightIdxBase = scalarWeight ? 0 : c;
        d.weightStride = 0;
        d.wVecOff = useVec ? (c * inner) : 0;
        d.perRowWeight = false;
    }
    return d;
}

template <typename T>
__aicore__ inline void IssueRowsGeneralTileIn(
    const LocalTensor<T>& gDst, const LocalTensor<T>& fDst,
    const GlobalTensor<T>& gradsGm, const GlobalTensor<T>& featuresGm,
    const RowsGeneralTileDesc& tdTile)
{
    CopyIn2D(gDst, gradsGm, tdTile.elemOff, tdTile.rows, tdTile.rowElems, tdTile.rowStrideElems, tdTile.ubRowElems);
    CopyIn2D(fDst, featuresGm, tdTile.elemOff, tdTile.rows, tdTile.rowElems, tdTile.rowStrideElems, tdTile.ubRowElems);
}

// ============================================================================
// SCH_MODE 3: 通用兜底 + Ping-Pong + 原生 fp16
// ============================================================================
template <typename T>
__aicore__ __attribute__((noinline)) void RunRowsGeneral(
    GM_ADDR grads, GM_ADDR features, GM_ADDR weights,
    GM_ADDR dx, GM_ADDR update, const __gm__ PReluGradUpdateTilingData* td)
{
    using CT = typename ComputeTraits<T>::Type;
    const int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
    const int64_t usedCoreNum = static_cast<int64_t>(td->usedCoreNum);
    if (td->totalNum <= 0 || usedCoreNum <= 0 || blockIdx >= usedCoreNum) {
        return;
    }
    int64_t begin = 0;
    int64_t end = 0;
    BalancedCoreRange(blockIdx, td->totalTiles, usedCoreNum, begin, end);
    if (begin >= end) {
        return;
    }

    const int64_t inner = td->innerNum;
    const int64_t chanNum = td->channelNum > 0 ? td->channelNum : 1;
    const int64_t outer = td->outerNum;
    const int64_t ubFactor = td->ubFactor;
    const bool useVec = (td->weightMode == PRELU_WEIGHT_ROW);
    const bool scalarWeight = (td->weightMode == PRELU_WEIGHT_SCALAR);

    GlobalTensor<T> gradsGm, featuresGm, weightsGm, dxGm, updGm;
    gradsGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(grads));
    featuresGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(features));
    weightsGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(weights));
    dxGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(dx));
    updGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(update));

    const uint32_t slotElems = static_cast<uint32_t>(ubFactor + CMP_UNIT_ELEMS);
    const uint32_t rawStep = Align32(slotElems * static_cast<uint32_t>(sizeof(T))) + 32u;
    const uint32_t compStep = Align32(slotElems * static_cast<uint32_t>(sizeof(CT))) + 32u;
    const uint32_t maskStep = Align32(slotElems / 8u) + 32u;

    uint32_t off = 0u;
    LocalTensor<T> gSlot[2], fSlot[2], dxSlot[2], updSlot[2];
    for (int32_t s = 0; s < 2; ++s) {
        gSlot[s] = MakeUb<T>(off, slotElems); off += rawStep;
        fSlot[s] = MakeUb<T>(off, slotElems); off += rawStep;
        dxSlot[s] = MakeUb<T>(off, slotElems); off += rawStep;
        updSlot[s] = MakeUb<T>(off, slotElems); off += rawStep;
    }
    LocalTensor<CT> wVec = MakeUb<CT>(off, slotElems); off += compStep;
    LocalTensor<CT> zero = MakeUb<CT>(off, slotElems); off += compStep;
    LocalTensor<uint8_t> mask = MakeUb<uint8_t>(off, maskStep * 8u); off += maskStep;

    LocalTensor<float> gF, fF, dxF, updF;
    uint32_t gFOff = 0u;
    if constexpr (!ComputeTraits<T>::Native) {
        gFOff = off;
        gF = MakeUb<float>(off, slotElems); off += compStep;
        fF = MakeUb<float>(off, slotElems); off += compStep;
        dxF = MakeUb<float>(off, slotElems); off += compStep;
        updF = MakeUb<float>(off, slotElems); off += compStep;
    }

    const bool cacheWeights = !scalarWeight && !useVec && (chanNum <= MAX_CACHED_WEIGHTS);
    const uint32_t wTblElems = static_cast<uint32_t>(cacheWeights ? chanNum : 8);
    LocalTensor<CT> wTable = MakeUb<CT>(off, wTblElems);
    if (cacheWeights) {
        PreloadWeightTable<T>(wTable, MakeUb<T>(gFOff, wTblElems), weightsGm, chanNum);
    }
    LocalTensor<T> wRaw = MakeUb<T>(gFOff, slotElems);

    Duplicate(zero, ZeroCompute<CT>(), static_cast<uint32_t>(ubFactor));

    const int64_t alignElems = ALIGN_BYTES / static_cast<int64_t>(sizeof(T));
    const int32_t mode = td->mode;
    const int64_t colChunk = (mode == PRELU_TILING_MODE_CHAN && inner == 1 && !useVec && td->tilesPerRun > 0)
                                 ? td->tilesPerRun
                                 : 0;
    const bool colChunkMode = (colChunk > 0);
    const bool loadTileWeights = useVec || (colChunkMode && !scalarWeight);
    const CT w0Scalar = scalarWeight ? LoadWeightScalar<T>(weightsGm, 0) : ZeroCompute<CT>();

    const int64_t groupRuns = td->blockRows > 0 ? td->blockRows : 1;
    const int64_t chunksPerRun = td->tilesPerRun > 0 ? td->tilesPerRun : 1;
    const int64_t totalRuns = outer * chanNum;
    const int64_t ubRowElemsRun = (groupRuns > 1) ? ((inner + alignElems - 1) / alignElems * alignElems) : inner;
    const int64_t blockRows = td->blockRows > 0 ? td->blockRows : 1;
    const int64_t rowBlocks = td->rowBlocks > 0 ? td->rowBlocks : 1;
    const int64_t ubRowElemsChan = (inner + alignElems - 1) / alignElems * alignElems;

    const RowsGeneralTileDesc firstTile = DecodeRowsGeneralTile(
        begin, mode, outer, chanNum, inner, ubFactor,
        groupRuns, chunksPerRun, totalRuns, ubRowElemsRun,
        blockRows, rowBlocks, ubRowElemsChan, colChunk, alignElems, scalarWeight, useVec);
    IssueRowsGeneralTileIn(gSlot[0], fSlot[0], gradsGm, featuresGm, firstTile);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID1);

    const int64_t count = end - begin;
    for (int64_t iter = 0; iter < count; ++iter) {
        const int64_t t = begin + iter;
        const int32_t slot = static_cast<int32_t>(iter & 1);
        const int32_t nextSlot = slot ^ 1;
        const event_t slotEv = static_cast<event_t>(slot);
        const event_t nextEv = static_cast<event_t>(nextSlot);

        const RowsGeneralTileDesc curTile = DecodeRowsGeneralTile(
            t, mode, outer, chanNum, inner, ubFactor,
            groupRuns, chunksPerRun, totalRuns, ubRowElemsRun,
            blockRows, rowBlocks, ubRowElemsChan, colChunk, alignElems, scalarWeight, useVec);

        if (!loadTileWeights) {
            if (iter + 1 < count) {
                const RowsGeneralTileDesc nextTile = DecodeRowsGeneralTile(
                    t + 1, mode, outer, chanNum, inner, ubFactor,
                    groupRuns, chunksPerRun, totalRuns, ubRowElemsRun,
                    blockRows, rowBlocks, ubRowElemsChan, colChunk, alignElems, scalarWeight, useVec);
                WaitFlag<HardEvent::V_MTE2>(nextEv);
                IssueRowsGeneralTileIn(gSlot[nextSlot], fSlot[nextSlot], gradsGm, featuresGm, nextTile);
                SetFlag<HardEvent::MTE2_V>(nextEv);
            }
            WaitFlag<HardEvent::MTE2_V>(slotEv);
        } else {
            WaitFlag<HardEvent::MTE2_V>(slotEv);
            // Shared weight UB is protected until previous vector compute completes.
            if (iter > 0) {
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
            }
            const int64_t wLoadElems = colChunkMode ? curTile.rowElems : (curTile.rows * curTile.rowElems);
            if constexpr (ComputeTraits<T>::Native) {
                CopyIn1D(wVec, weightsGm, curTile.wVecOff, wLoadElems);
            } else {
                CopyIn1D(wRaw, weightsGm, curTile.wVecOff, wLoadElems);
            }
            SetFlag<HardEvent::MTE2_V>(slotEv);
            WaitFlag<HardEvent::MTE2_V>(slotEv);

            if (iter + 1 < count) {
                const RowsGeneralTileDesc nextTile = DecodeRowsGeneralTile(
                    t + 1, mode, outer, chanNum, inner, ubFactor,
                    groupRuns, chunksPerRun, totalRuns, ubRowElemsRun,
                    blockRows, rowBlocks, ubRowElemsChan, colChunk, alignElems, scalarWeight, useVec);
                WaitFlag<HardEvent::V_MTE2>(nextEv);
                IssueRowsGeneralTileIn(gSlot[nextSlot], fSlot[nextSlot], gradsGm, featuresGm, nextTile);
                SetFlag<HardEvent::MTE2_V>(nextEv);
            }

            if constexpr (!ComputeTraits<T>::Native) {
                Cast(wVec, wRaw, RoundMode::CAST_NONE, static_cast<uint32_t>(wLoadElems));
                PipeBarrier<PIPE_V>();
            }
            if (colChunkMode && curTile.rows > 1) {
                BroadcastPeriodRows<CT>(wVec, static_cast<uint32_t>(curTile.rowElems),
                                        static_cast<uint32_t>(curTile.ubRowElems), curTile.rows);
                PipeBarrier<PIPE_V>();
            }
        }

        WaitFlag<HardEvent::MTE3_V>(slotEv);

        const int64_t totalUbElems = curTile.rows * curTile.ubRowElems;
        bool useScalarMul = false;
        CT wScalar = w0Scalar;
        if (scalarWeight) {
            useScalarMul = true;
        } else if (curTile.perRowWeight) {
            if (!loadTileWeights) {
                const int32_t chan32 = static_cast<int32_t>(chanNum);
                int32_t c = static_cast<int32_t>(curTile.weightIdxBase % chanNum);
                const int32_t wStride32 = static_cast<int32_t>(curTile.weightStride);
                const uint32_t rowStep32 = static_cast<uint32_t>(curTile.ubRowElems);
                uint32_t dstOff = 0u;
                for (int64_t r = 0; r < curTile.rows; ++r) {
                    const CT w = cacheWeights ? wTable.GetValue(static_cast<uint32_t>(c))
                                              : LoadWeightScalar<T>(weightsGm, c);
                    Duplicate(wVec[dstOff], w, rowStep32);
                    dstOff += rowStep32;
                    c += wStride32;
                    if (c >= chan32) {
                        c %= chan32;
                    }
                }
                PipeBarrier<PIPE_V>();
            }
        } else if (!loadTileWeights) {
            useScalarMul = true;
            const int64_t c = curTile.weightIdxBase % chanNum;
            wScalar = cacheWeights ? wTable.GetValue(static_cast<uint32_t>(c))
                                   : LoadWeightScalar<T>(weightsGm, c);
        }

        ComputeVectorBlock<T>(gSlot[slot], fSlot[slot], dxSlot[slot], updSlot[slot],
                              wVec, zero, mask,
                              gF, fF, dxF, updF, totalUbElems, useScalarMul, wScalar);

        if (loadTileWeights && iter + 1 < count) {
            SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
        }
        SetFlag<HardEvent::V_MTE2>(slotEv);
        SetFlag<HardEvent::V_MTE3>(slotEv);
        WaitFlag<HardEvent::V_MTE3>(slotEv);
        CopyOut2D(dxGm, curTile.elemOff, dxSlot[slot], curTile.rows, curTile.rowElems, curTile.rowStrideElems, curTile.ubRowElems);
        CopyOut2D(updGm, curTile.elemOff, updSlot[slot], curTile.rows, curTile.rowElems, curTile.rowStrideElems, curTile.ubRowElems);
        SetFlag<HardEvent::MTE3_V>(slotEv);
    }

    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
}

} // namespace NsPReluGradUpdate
#endif // PRELUGRADUPDATE_H
