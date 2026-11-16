#ifndef CTCLOSSV2_H
#define CTCLOSSV2_H
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "ctc_loss_v2_tiling_data.h"
#include "ctc_loss_v2_tiling_key.h"

namespace NsCtcLossV2 {
using namespace AscendC;

template <HardEvent event>
__aicore__ inline void Sync()
{
    SetFlag<event>(EVENT_ID0);
    WaitFlag<event>(EVENT_ID0);
}

template <typename Index, typename Length, bool Empty, bool BroadcastShift = false,
          bool PrefetchInput = false, bool ReuseSmallShift = false, bool EarlyProbe = false,
          typename InputLength = Index, bool SingleSmall = false, bool LongBatch = false>
class CtcLossV2 {
public:
    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR labels, GM_ADDR inputLengths, GM_ADDR targetLengths,
        GM_ADDR loss, GM_ADDR alpha, const CtcLossV2TilingData* tiling)
    {
        d = *tiling;
        xGm.SetGlobalBuffer((__gm__ float*)x);
        labelsGm.SetGlobalBuffer((__gm__ Index*)labels);
        inputGm.SetGlobalBuffer((__gm__ InputLength*)inputLengths);
        targetGm.SetGlobalBuffer((__gm__ Length*)targetLengths);
        lossGm.SetGlobalBuffer((__gm__ float*)loss);
        alphaGm.SetGlobalBuffer((__gm__ float*)alpha);
        const uint32_t inputOffset = 12 * d.statePitch + d.targetBytes / 4;
        const uint32_t scalarOffset = inputOffset + d.cacheRows * d.classPitch;
        const uint32_t outputOffset = scalarOffset + 64;
        pipe.InitBuffer(stateBuf, (outputOffset + d.outputCacheRows * d.statePitch) * 4);
        auto f = stateBuf.Get<float>();
        prev = f;
        next = f[d.statePitch];
        a = f[2 * d.statePitch];
        b = f[3 * d.statePitch];
        c = f[4 * d.statePitch];
        mx = f[5 * d.statePitch];
        emission = f[6 * d.statePitch];
        auto ix = stateBuf.Get<uint32_t>();
        shift = ix[7 * d.statePitch];
        skip = ix[8 * d.statePitch];
        symbols = ix[9 * d.statePitch];
        sInc = stateBuf.Get<int32_t>()[10 * d.statePitch];
        eInc = stateBuf.Get<int32_t>()[11 * d.statePitch];
        labelsUb = f[12 * d.statePitch].template ReinterpretCast<Index>();
        inputUb = f[inputOffset];
        scalar = f[scalarOffset];
        if (d.outputCacheRows) outputUb = f[outputOffset];
        union { uint32_t u; float f; } bits;
        bits.u = 0xff800000U;
        negInf = bits.f;
        shiftReady = false;
        outputPending = false;
    }

    __aicore__ inline void Process()
    {
        int64_t packedOffset = d.packedTargets ? SumTargetLengths(0, GetBlockIdx()) : 0;
        for (int64_t n = GetBlockIdx(); n < d.batch; n += GetBlockNum()) {
            ProcessSample(n, packedOffset);
            if (d.packedTargets && n + GetBlockNum() < d.batch) {
                packedOffset += SumTargetLengths(n, n + GetBlockNum());
            }
        }
    }

private:
    __aicore__ inline int64_t SumTargetLengths(int64_t begin, int64_t end)
    {
        int64_t sum = 0;
        for (int64_t i = begin; i < end; ++i) sum += targetGm.GetValue(i);
        return sum;
    }

    __aicore__ inline void WriteLoss(int64_t n, float value)
    {
        scalar.SetValue(0, value);
        Sync<HardEvent::S_MTE3>();
        DataCopyPad(lossGm[n], scalar, DataCopyExtParams{1, 4, 0, 0, 0});
        Sync<HardEvent::MTE3_S>();
    }

    __aicore__ inline void WriteRow(LocalTensor<float> row, int64_t offset)
    {
        if (d.outputCacheRows) return;
        if (offset >= d.outputElements) return;
        uint32_t count = d.states;
        if (d.outputElements - offset < count) count = d.outputElements - offset;
        Sync<HardEvent::V_MTE3>();
        DataCopyPad(alphaGm[offset], row, DataCopyExtParams{1, count * 4, 0, 0, 0});
        Sync<HardEvent::MTE3_V>();
    }

    __aicore__ inline void DrainOutput()
    {
        if (outputPending) {
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
            outputPending = false;
        }
    }

    __aicore__ inline void WriteCache(
        int64_t base, uint32_t rows, uint32_t slot = 0, bool deferred = false)
    {
        DrainOutput();
        if (!d.outputCacheRows || base >= d.outputElements) return;
        const int64_t available = d.outputElements - base;
        uint32_t fullRows = rows;
        if (available / d.states < fullRows) fullRows = available / d.states;
        Sync<HardEvent::V_MTE3>();
        if (fullRows) {
            DataCopyPad(alphaGm[base], outputUb[slot * d.statePitch],
                DataCopyExtParams{static_cast<uint16_t>(fullRows), d.states * 4, 1, 0, 0});
        }
        if (fullRows < rows && available % d.states) {
            DataCopyPad(alphaGm[base + static_cast<int64_t>(fullRows) * d.states],
                outputUb[(slot + fullRows) * d.statePitch],
                DataCopyExtParams{1, static_cast<uint32_t>(available % d.states) * 4, 0, 0, 0});
        }
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        outputPending = true;
        if (!deferred) DrainOutput();
    }

    __aicore__ inline LocalTensor<float> LoadRow(
        int64_t n, uint32_t t, uint32_t length, bool deferStartup = false)
    {
        const uint32_t localRow = t % d.cacheRows;
        if (localRow == 0) {
            Sync<HardEvent::V_MTE2>();
            uint32_t rows = length - t;
            if (rows > d.cacheRows) rows = d.cacheRows;
            const uint64_t stride = (d.batch - 1) * d.classes * 4;
            if (stride <= 0xffffffffU) {
                DataCopyPad(inputUb, xGm[(static_cast<int64_t>(t) * d.batch + n) * d.classes],
                    DataCopyExtParams{static_cast<uint16_t>(rows), static_cast<uint32_t>(d.classes * 4),
                                      static_cast<uint32_t>(stride), 0, 0},
                    DataCopyPadExtParams<float>{false, 0, 0, 0});
            } else {
                for (uint32_t r = 0; r < rows; ++r) {
                    DataCopyPad(inputUb[r * d.classPitch],
                        xGm[((static_cast<int64_t>(t) + r) * d.batch + n) * d.classes],
                        DataCopyExtParams{1, static_cast<uint32_t>(d.classes * 4), 0, 0, 0},
                        DataCopyPadExtParams<float>{false, 0, 0, 0});
                }
            }
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            if (!deferStartup) WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        }
        return inputUb[localRow * d.classPitch];
    }

    __aicore__ inline LocalTensor<float> LoadPrefetchedRow(
        int64_t n, uint32_t t, uint32_t length, bool& inputPending)
    {
        const uint32_t halfRows = d.cacheRows / 2;
        // An odd cache's last startup row is unused by the two-half cycle.
        const uint32_t cycleRows = 2 * halfRows;
        if (t % halfRows == 0) {
            // Row zero loaded both halves through the unchanged V33 loader.
            if (inputPending) {
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
                inputPending = false;
            }
            if (length - t > halfRows) {
                const uint32_t begin = t + halfRows;
                uint32_t rows = length - begin;
                if (rows > halfRows) rows = halfRows;
                auto destination = inputUb[(begin % cycleRows) * d.classPitch];
                // The opposite half's previous V readers must finish before reuse.
                SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
                const uint64_t stride = (d.batch - 1) * d.classes * 4;
                if (stride <= 0xffffffffU) {
                    DataCopyPad(destination,
                        xGm[(static_cast<int64_t>(begin) * d.batch + n) * d.classes],
                        DataCopyExtParams{static_cast<uint16_t>(rows),
                            static_cast<uint32_t>(d.classes * 4),
                            static_cast<uint32_t>(stride), 0, 0},
                        DataCopyPadExtParams<float>{false, 0, 0, 0});
                } else {
                    for (uint32_t r = 0; r < rows; ++r) {
                        DataCopyPad(destination[r * d.classPitch],
                            xGm[((static_cast<int64_t>(begin) + r) * d.batch + n) * d.classes],
                            DataCopyExtParams{1, static_cast<uint32_t>(d.classes * 4), 0, 0, 0},
                            DataCopyPadExtParams<float>{false, 0, 0, 0});
                    }
                }
                SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
                inputPending = true;
            }
        }
        return inputUb[(t % cycleRows) * d.classPitch];
    }

    __aicore__ inline bool EmptyPath(int64_t n, int64_t base, uint32_t ti, uint32_t si)
    {
        if (d.states != 1 || si != 0 || !d.outputCacheRows) return false;
        const uint64_t stride = (static_cast<uint64_t>(d.batch) * d.classes - 1) * 4;
        if (stride > 0xffffffffU) return false;
        uint32_t capacity = d.cacheRows * d.classPitch / 8;
        const uint32_t outputCapacity = d.outputCacheRows * d.statePitch;
        if (capacity > outputCapacity) capacity = outputCapacity;
        if (capacity > 4095) capacity = 4095;
        float value = 0.0f;
        for (uint32_t begin = 0; begin < ti;) {
            uint32_t rows = ti - begin;
            if (rows > capacity) rows = capacity;
            // Only the blank column is live, with one aligned UB block per value.
            Sync<HardEvent::S_MTE2>();
            DataCopyPad(inputUb,
                xGm[(static_cast<int64_t>(begin) * d.batch + n) * d.classes + d.blank],
                DataCopyExtParams{static_cast<uint16_t>(rows), 4,
                    static_cast<uint32_t>(stride), 0, 0},
                DataCopyPadExtParams<float>{false, 0, 0, 0});
            Sync<HardEvent::MTE2_S>();
            uint32_t r = 0;
            if (begin == 0) {
                value = inputUb.GetValue(0);
                outputUb.SetValue(0, value);
                r = 1;
            }
            for (; r < rows; ++r) {
                value += inputUb.GetValue(r * 8);
                outputUb.SetValue(r, value);
            }
            const int64_t offset = base + begin;
            if (offset < d.outputElements) {
                const int64_t available = d.outputElements - offset;
                const uint32_t count = available < rows ? static_cast<uint32_t>(available) : rows;
                Sync<HardEvent::S_MTE3>();
                DataCopyPad(alphaGm[offset], outputUb, DataCopyExtParams{1, count * 4, 0, 0, 0});
                Sync<HardEvent::MTE3_S>();
            }
            begin += rows;
        }
        WriteLoss(n, d.zeroInfinity && value == negInf ? 0.0f : -value);
        return true;
    }

    __aicore__ inline bool MinimumPath(
        int64_t n, int64_t base, uint32_t ti, uint32_t si)
    {
        if constexpr (SingleSmall) return FastMinimumPath(n, base, ti, si);
        uint32_t repeats = 0;
        for (uint32_t i = 1; i < si; ++i) {
            const int64_t label = labelsUb.GetValue(i);
            if (label >= d.classes) return false;
            repeats += label == labelsUb.GetValue(i - 1);
        }
        if (ti != si + repeats) return false;
        float value = prev.GetValue(1);
        if (!(value >= -3.402823466e38f && value <= 3.402823466e38f)) return false;
        uint32_t state = 1;
        for (uint32_t t = 1; t < ti; ++t) {
            if ((state & 1) && state / 2 + 1 < si &&
                labelsUb.GetValue(state / 2) == labelsUb.GetValue(state / 2 + 1)) {
                ++state;
            } else {
                state += (state & 1) ? 2 : 1;
            }
            const int64_t label = (state & 1) ? labelsUb.GetValue(state / 2) : d.blank;
            value += inputUb.GetValue(t * d.classPitch + (label < 0 ? 0 : label));
            if (!(value >= -3.402823466e38f && value <= 3.402823466e38f)) {
                // Discard the partial fast-path result before the exact special-value path.
                Sync<HardEvent::S_V>();
                Duplicate(outputUb, negInf, d.outputCacheRows * d.statePitch);
                Sync<HardEvent::V_S>();
                prev.SetValue(0, inputUb.GetValue(d.blank));
                const int64_t label = labelsUb.GetValue(0);
                prev.SetValue(1, inputUb.GetValue(label < 0 ? d.blank : label));
                Sync<HardEvent::S_V>();
                return false;
            }
            outputUb.SetValue(t * d.statePitch + state, value);
        }
        Sync<HardEvent::S_V>();
        WriteCache(base, ti);
        WriteLoss(n, -value);
        return true;
    }

    __aicore__ inline bool FastMinimumPath(
        int64_t n, int64_t base, uint32_t ti, uint32_t si)
    {
        uint32_t repeats = 0;
        int64_t lastLabel = labelsUb.GetValue(0);
        for (uint32_t i = 1; i < si; ++i) {
            const int64_t label = labelsUb.GetValue(i);
            if (label >= d.classes) return false;
            repeats += label == lastLabel;
            lastLabel = label;
        }
        if (ti != si + repeats) return false;
        float value = prev.GetValue(1);
        if (!(value >= -3.402823466e38f && value <= 3.402823466e38f)) return false;
        lastLabel = labelsUb.GetValue(0);
        uint32_t t = 1;
        for (uint32_t i = 1; i < si; ++i) {
            const int64_t label = labelsUb.GetValue(i);
            uint32_t state = 2 * i + (label == lastLabel ? 0 : 1);
            for (; state <= 2 * i + 1; ++state, ++t) {
                const int64_t symbol = (state & 1) ? label : d.blank;
                value += inputUb.GetValue(t * d.classPitch + (symbol < 0 ? 0 : symbol));
                if (!(value >= -3.402823466e38f && value <= 3.402823466e38f)) {
                    // Discard the partial fast-path result before the exact special-value path.
                    Sync<HardEvent::S_V>();
                    Duplicate(outputUb, negInf, d.outputCacheRows * d.statePitch);
                    Sync<HardEvent::V_S>();
                    prev.SetValue(0, inputUb.GetValue(d.blank));
                    const int64_t firstLabel = labelsUb.GetValue(0);
                    prev.SetValue(1, inputUb.GetValue(firstLabel < 0 ? d.blank : firstLabel));
                    Sync<HardEvent::S_V>();
                    return false;
                }
                outputUb.SetValue(t * d.statePitch + state, value);
            }
            lastLabel = label;
        }
        Sync<HardEvent::S_V>();
        WriteCache(base, ti);
        WriteLoss(n, -value);
        return true;
    }

    template <ReduceType Mode>
    __aicore__ inline void GatePartial(
        LocalTensor<float> work, uint32_t count, uint32_t offset)
    {
        const uint32_t full = count / 64;
        const uint32_t tail = count % 64;
        if (full) {
            ReduceRepeat<Mode>(work, inputUb[offset], 64, full, 2, 1, 8,
                ReduceOrder::ORDER_ONLY_VALUE);
        }
        if (tail) {
            ReduceRepeat<Mode>(work[2 * full], inputUb[offset + 64 * full],
                tail, 1, 2, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        }
    }

    __aicore__ inline void GateStatistics(uint32_t count, uint32_t offset = 0)
    {
        // Each scratch slice holds at most 16 values at an eight-byte stride.
        // The transition rows are dead until the probability gate has finished.
        auto minWork = a;
        auto maxWork = c;
        auto sumWork = scalar[32];
        GatePartial<ReduceType::MIN>(minWork, count, offset);
        GatePartial<ReduceType::MAX>(maxWork, count, offset);
        GatePartial<ReduceType::SUM>(sumWork, count, offset);
        PipeBarrier<PIPE_V>();
        const uint32_t full = count / 64;
        const uint32_t tail = count % 64;
        const uint32_t groups = full + (tail != 0);
        uint64_t mask[2] = {0x5555555555555555ULL &
            ((uint64_t(1) << (2 * groups)) - 1), 0};
        ReduceRepeat<ReduceType::MIN>(scalar, minWork, mask, 1, 1, 1, 8,
            ReduceOrder::ORDER_ONLY_VALUE);
        ReduceRepeat<ReduceType::MAX>(scalar[8], maxWork, mask, 1, 1, 1, 8,
            ReduceOrder::ORDER_ONLY_VALUE);
        ReduceRepeat<ReduceType::SUM>(scalar[16], sumWork, mask, 1, 1, 1, 8,
            ReduceOrder::ORDER_ONLY_VALUE);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void RecoverProbabilityPrefix(
        int64_t n, uint32_t ti, uint32_t si, uint32_t repeats, float scale,
        uint32_t& resumeT, uint32_t& resumeStart, uint32_t& resumeEnd)
    {
        uint32_t start = repeats < ti - si ? 0 : 1;
        uint32_t end = 2;
        for (uint32_t t = 0; t < ti; ++t) {
            if (t) {
                const int64_t remain = static_cast<int64_t>(si) + repeats - ti + t;
                if (remain >= 0 && remain < d.states) start += sInc.GetValue(remain);
                if (t <= si + repeats) end += eInc.GetValue(t - 1);
                if (end > d.states) end = d.states;
            }
            const uint64_t upper = end == 64 ? ~uint64_t(0) : (uint64_t(1) << end) - 1;
            uint64_t mask[2] = {t ? upper & (~uint64_t(0) << start) : uint64_t(3), 0};
            // All emissions are consumed. The full input cache holds 8*ti scratch floats.
            ReduceRepeat<ReduceType::MIN>(inputUb[8 * t], outputUb[t * d.statePitch],
                mask, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
            ReduceRepeat<ReduceType::MAX>(inputUb[8 * t + 2], outputUb[t * d.statePitch],
                mask, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        }
        Sync<HardEvent::V_S>();
        start = repeats < ti - si ? 0 : 1;
        end = 2;
        uint32_t validRows = 0;
        for (uint32_t t = 0; t < ti; ++t) {
            if (t) {
                const int64_t remain = static_cast<int64_t>(si) + repeats - ti + t;
                if (remain >= 0 && remain < d.states) start += sInc.GetValue(remain);
                if (t <= si + repeats) end += eInc.GetValue(t - 1);
                if (end > d.states) end = d.states;
            }
            const float smallest = inputUb.GetValue(8 * t);
            const float largest = inputUb.GetValue(8 * t + 2);
            if (!(smallest >= 1.175494351e-38f && largest <= 8.0e37f)) break;
            validRows = t + 1;
            resumeStart = start;
            resumeEnd = end;
        }
        if (validRows == 0 || validRows >= ti) {
            Sync<HardEvent::S_MTE2>();
            LoadRow(n, 0, ti);
            Sync<HardEvent::MTE2_S>();
            Duplicate(outputUb, negInf, d.outputCacheRows * d.statePitch);
            Sync<HardEvent::V_S>();
            prev.SetValue(0, inputUb.GetValue(d.blank));
            const int64_t firstLabel = labelsUb.GetValue(0);
            prev.SetValue(1, inputUb.GetValue(firstLabel < 0 ? d.blank : firstLabel));
            Sync<HardEvent::S_V>();
            resumeT = 1;
            resumeStart = repeats < ti - si ? 0 : 1;
            resumeEnd = 2;
            return;
        }
        Ln(outputUb, outputUb, validRows * d.statePitch);
        PipeBarrier<PIPE_V>();
        for (uint32_t t = 0; t < validRows; ++t) {
            auto row = outputUb[t * d.statePitch];
            Adds(row, row, static_cast<float>(static_cast<int32_t>(t + 1)) * scale, d.states);
        }
        Duplicate(outputUb[validRows * d.statePitch], negInf,
            (d.outputCacheRows - validRows) * d.statePitch);
        // Complete scratch scalar reads and all vector work before restoring raw input.
        Sync<HardEvent::S_MTE2>();
        LoadRow(n, 0, ti);
        prev = outputUb[(validRows - 1) * d.statePitch];
        resumeT = validRows;
    }

    __aicore__ inline bool ProbabilityPath(
        int64_t n, int64_t base, uint32_t ti, uint32_t si, uint32_t repeats,
        uint32_t& resumeT, uint32_t& resumeStart, uint32_t& resumeEnd)
    {
        const uint32_t inputCount = ti * d.classPitch;
        if (d.outputCacheRows < ti || d.cacheRows < ti || si == 0 || ti < si + repeats ||
            ti < 2 || ti > 64 || inputCount > 4096 || d.states > 64) return false;
        float lo, hi, sum;
        if (inputCount <= 1024) {
            GateStatistics(inputCount);
            Sync<HardEvent::V_S>();
            lo = scalar.GetValue(0);
            hi = scalar.GetValue(8);
            sum = scalar.GetValue(16);
        } else {
            lo = 64.0f;
            hi = -64.0f;
            sum = 0.0f;
            for (uint32_t begin = 0; begin < inputCount; begin += 1024) {
                uint32_t count = inputCount - begin;
                if (count > 1024) count = 1024;
                // Reuse the bounded gate scratch only after the scalar reads.
                Sync<HardEvent::S_V>();
                GateStatistics(count, begin);
                Sync<HardEvent::V_S>();
                const float partLo = scalar.GetValue(0);
                const float partHi = scalar.GetValue(8);
                const float partSum = scalar.GetValue(16);
                if (!(partLo >= -64.0f && partHi <= 64.0f && partSum == partSum)) {
                    return false;
                }
                if (partLo < lo) lo = partLo;
                if (partHi > hi) hi = partHi;
            }
        }
        // The conservative span test or the later reachable-band extrema protect
        // every intermediate output. Infeasible paths retain the log-domain route.
        if (!(lo >= -64.0f && hi <= 64.0f && sum == sum)) return false;
        const bool guarded = (hi - lo + 1.1f) *
            static_cast<float>(static_cast<int32_t>(ti)) > 150.0f;
        const float scale = (lo + hi + 1.1f) * 0.5f;
        if constexpr (EarlyProbe) {
            if (guarded && d.batch == GetBlockNum() &&
                (hi - lo + 1.1f) * static_cast<float>(static_cast<int32_t>(ti - si - repeats)) > 168.0f) {
                const uint32_t probeRows = ti - si - repeats;
                const int64_t firstLabel = labelsUb.GetValue(0);
                const uint32_t firstClass = firstLabel < 0 ? d.blank : firstLabel;
                float blankPath = 0.0f, labelPath = 0.0f;
                for (uint32_t t = 0; t < probeRows; t += 8) {
                    const uint32_t remaining = probeRows - t;
                    const float weight = static_cast<float>(static_cast<int32_t>(remaining < 8 ? remaining : 8));
                    blankPath += (inputUb.GetValue(t * d.classPitch + d.blank) - scale) * weight;
                    labelPath += (inputUb.GetValue(t * d.classPitch + firstClass) - scale) * weight;
                    // Admission heuristic only: rejection retains the untouched log input/state.
                    if (blankPath < -84.0f || labelPath > 84.0f) return false;
                }
                Sync<HardEvent::S_V>();
            }
        }
        Adds(inputUb, inputUb, -scale, inputCount);
        Duplicate(outputUb, 0.0f, d.outputCacheRows * d.statePitch);
        PipeBarrier<PIPE_V>();
        Exp(inputUb, inputUb, inputCount);
        Sync<HardEvent::V_S>();
        outputUb.SetValue(0, inputUb.GetValue(d.blank));
        const int64_t label = labelsUb.GetValue(0);
        outputUb.SetValue(1, inputUb.GetValue(label < 0 ? d.blank : label));
        Sync<HardEvent::S_V>();
        LocalTensor<float> probability = outputUb;
        if (guarded) {
            Duplicate(a, 3.402823466e38f, d.states);
            Duplicate(b, 0.0f, d.states);
            PipeBarrier<PIPE_V>();
            uint64_t seedMask[2] = {3, 0};
            Min(a, a, probability, seedMask, 1, BinaryRepeatParams{1, 1, 1, 8, 8, 8});
            Max(b, b, probability, seedMask, 1, BinaryRepeatParams{1, 1, 1, 8, 8, 8});
            PipeBarrier<PIPE_V>();
        }
        uint32_t start = repeats < ti - si ? 0 : 1;
        uint32_t end = 2;
        for (uint32_t t = 1; t < ti; ++t) {
            const int64_t remain = static_cast<int64_t>(si) + repeats - ti + t;
            if (remain >= 0 && remain < d.states) start += sInc.GetValue(remain);
            if (t <= si + repeats) end += eInc.GetValue(t - 1);
            if (end > d.states) end = d.states;
            Gather(c, probability, shift, 0, d.states, 1, 8);
            Gather(mx, probability, skip, 0, d.states, 1, 8);
            Gather(emission, inputUb[t * d.classPitch], symbols, 0, d.states, 1, 8);
            PipeBarrier<PIPE_V>();
            Add<float, false>(c, c, mx, d.states, 1, BinaryRepeatParams{1, 1, 1, 8, 8, 8});
            PipeBarrier<PIPE_V>();
            Add<float, false>(c, c, probability, d.states, 1, BinaryRepeatParams{1, 1, 1, 8, 8, 8});
            PipeBarrier<PIPE_V>();
            const uint64_t upper = end == 64 ? ~uint64_t(0) : (uint64_t(1) << end) - 1;
            uint64_t mask[2] = {upper & (~uint64_t(0) << start), 0};
            auto current = outputUb[t * d.statePitch];
            Mul(current, c, emission, mask, 1, BinaryRepeatParams{1, 1, 1, 8, 8, 8});
            PipeBarrier<PIPE_V>();
            if (guarded) {
                // Only the reachable band must be positive; other states stay zero.
                Min(a, a, current, mask, 1, BinaryRepeatParams{1, 1, 1, 8, 8, 8});
                Max(b, b, current, mask, 1, BinaryRepeatParams{1, 1, 1, 8, 8, 8});
                PipeBarrier<PIPE_V>();
            }
            probability = current;
            if constexpr (LongBatch) {
                if (guarded && ti >= 56 && (t == 31 || (t == 55 && ti > 56))) {
                    Sync<HardEvent::V_S>();
                    const float smallest = a.GetValue(0);
                    const float largest = b.GetValue(1);
                    const bool invalid = !(smallest >= 1.175494351e-38f && largest <= 8.0e37f);
                    Sync<HardEvent::S_V>();
                    if (invalid) break;
                }
            }
        }
        if (guarded) {
            ReduceRepeat<ReduceType::MIN>(scalar[16], a, d.states, 1, 1, 1, 8,
                ReduceOrder::ORDER_ONLY_VALUE);
            ReduceRepeat<ReduceType::MAX>(scalar[24], b, d.states, 1, 1, 1, 8,
                ReduceOrder::ORDER_ONLY_VALUE);
            Sync<HardEvent::V_S>();
            const float smallest = scalar.GetValue(16);
            const float largest = scalar.GetValue(24);
            if (!(smallest >= 1.175494351e-38f && largest <= 8.0e37f)) {
                RecoverProbabilityPrefix(n, ti, si, repeats, scale,
                    resumeT, resumeStart, resumeEnd);
                return false;
            }
        }
        Sync<HardEvent::V_S>();
        const bool broadcastShift = BroadcastShift && ti >= 16 && (ti & 7) == 0;
        auto lossLog = broadcastShift ? a : scalar;
        lossLog.SetValue(0, probability.GetValue(2 * si) + probability.GetValue(2 * si - 1));
        if (broadcastShift) {
            // The gate and transition phases no longer need these scalar slots.
            for (uint32_t t = 0; t < ti; ++t) {
                scalar.SetValue(t, static_cast<float>(static_cast<int32_t>(t + 1)) * scale);
            }
        }
        Sync<HardEvent::S_V>();
        Ln(lossLog, lossLog, 1);
        Ln(outputUb, outputUb, ti * d.statePitch);
        if (broadcastShift) {
            // All input emissions are consumed; reuse their cache for eight copies per row.
            Brcb(inputUb, scalar, static_cast<uint8_t>(ti / 8), {1, 8});
        }
        PipeBarrier<PIPE_V>();
        SetMaskNorm();
        SetVectorMask<float>(static_cast<int32_t>(d.states));
        if (broadcastShift) {
            const uint8_t rowStride = d.statePitch / 8;
            Add<float, false>(outputUb, outputUb, inputUb, d.states,
                static_cast<uint8_t>(ti), BinaryRepeatParams{1, 1, 0, rowStride, rowStride, 1});
        } else {
            for (uint32_t t = 0; t < ti; ++t) {
                auto output = outputUb[t * d.statePitch];
                Adds<float, false>(output, output,
                    static_cast<float>(static_cast<int32_t>(t + 1)) * scale,
                    d.states, 1, UnaryRepeatParams{1, 1, 8, 8});
            }
        }
        ResetMask();
        WriteCache(base, ti);
        Sync<HardEvent::V_S>();
        WriteLoss(n, -lossLog.GetValue(0) - static_cast<float>(static_cast<int32_t>(ti)) * scale);
        return true;
    }

    __aicore__ inline void LogTransition(LocalTensor<float> row, uint32_t start, uint32_t end)
    {
        if (d.states <= 64) {
            Gather(b, prev, shift, 0, d.states, 1, 8);
            Gather(c, prev, skip, 0, d.states, 1, 8);
            Gather(emission, row, symbols, 0, d.states, 1, 8);
            PipeBarrier<PIPE_V>();
            const BinaryRepeatParams binary{1, 1, 1, 8, 8, 8};
            const UnaryRepeatParams unary{1, 1, 8, 8};
            Max<float, false>(mx, prev, b, d.states, 1, binary);
            PipeBarrier<PIPE_V>();
            Max<float, false>(mx, mx, c, d.states, 1, binary);
            PipeBarrier<PIPE_V>();
            Sub<float, false>(a, prev, mx, d.states, 1, binary);
            const uint8_t transitionStride = d.statePitch / 8;
            Sub<float, false>(b, b, mx, d.states, 2,
                BinaryRepeatParams{1, 1, 1, transitionStride, transitionStride, 0});
            PipeBarrier<PIPE_V>();
            // The three transition buffers occupy consecutive state-pitch rows.
            Exp<float, false>(a, a, d.states, 3,
                UnaryRepeatParams{1, 1, transitionStride, transitionStride});
            PipeBarrier<PIPE_V>();
            Add<float, false>(a, a, b, d.states, 1, binary);
            PipeBarrier<PIPE_V>();
            Add<float, false>(a, a, c, d.states, 1, binary);
            PipeBarrier<PIPE_V>();
            Ln<float, false>(a, a, d.states, 1, unary);
            PipeBarrier<PIPE_V>();
            Add<float, false>(a, a, mx, d.states, 1, binary);
            ResetMask();
        } else {
            const uint32_t first = start / 8 * 8;
            if (end <= first) return;
            const uint32_t count = end - first;
            auto pa = a[first];
            auto pb = b[first];
            auto pc = c[first];
            auto pm = mx[first];
            auto pp = prev[first];
            Gather(pb, prev, shift[first], 0, count);
            Gather(pc, prev, skip[first], 0, count);
            Gather(emission[first], row, symbols[first], 0, count);
            PipeBarrier<PIPE_V>();
            Max(pm, pp, pb, count);
            PipeBarrier<PIPE_V>();
            Max(pm, pm, pc, count);
            PipeBarrier<PIPE_V>();
            Sub(pa, pp, pm, count);
            if (count <= 64 && d.statePitch <= 2040) {
                const uint8_t stride = d.statePitch / 8;
                Sub(pb, pb, pm, count, 2, BinaryRepeatParams{1, 1, 1, stride, stride, 0});
            } else {
                Sub(pb, pb, pm, count);
                Sub(pc, pc, pm, count);
            }
            PipeBarrier<PIPE_V>();
            if (count <= 128 && d.statePitch <= 2040) {
                const uint8_t transitionStride = d.statePitch / 8;
                const UnaryRepeatParams unary{1, 1, transitionStride, transitionStride};
                const uint32_t head = count < 64 ? count : 64;
                Exp(pa, pa, head, 3, unary);
                if (count > 64) Exp(pa[64], pa[64], count - 64, 3, unary);
            } else if (count * 2 >= d.statePitch) {
                Exp(a, a, 3 * d.statePitch);
            } else {
                Exp(pa, pa, count);
                Exp(pb, pb, count);
                Exp(pc, pc, count);
            }
            PipeBarrier<PIPE_V>();
            Add(pa, pa, pb, count);
            PipeBarrier<PIPE_V>();
            Add(pa, pa, pc, count);
            PipeBarrier<PIPE_V>();
            Ln(pa, pa, count);
            PipeBarrier<PIPE_V>();
            Add(pa, pa, pm, count);
        }
    }

    __aicore__ inline void ProcessSample(int64_t n, int64_t packedOffset)
    {
        int64_t rawT, rawS;
        if constexpr (BroadcastShift && !EarlyProbe) {
            rawT = inputGm.GetValue(n);
            rawS = targetGm.GetValue(n);
        } else {
            auto inputLength = scalar.ReinterpretCast<InputLength>();
            auto targetLength = scalar[8].ReinterpretCast<Length>();
            DataCopyPad(inputLength, inputGm[n],
                DataCopyExtParams{1, sizeof(InputLength), 0, 0, 0},
                DataCopyPadExtParams<InputLength>{false, 0, 0, 0});
            DataCopyPad(targetLength, targetGm[n],
                DataCopyExtParams{1, sizeof(Length), 0, 0, 0},
                DataCopyPadExtParams<Length>{false, 0, 0, 0});
            Sync<HardEvent::MTE2_S>();
            rawT = inputLength.GetValue(0);
            rawS = targetLength.GetValue(0);
        }
        const int64_t capacity = (d.states - 1) / 2;
        if (rawT < 0 || rawT > d.time || rawS < 0 || rawS > capacity) {
            WriteLoss(n, -negInf);
            return;
        }
        uint32_t ti = rawT, si = rawS;
        // Never reproduce the legacy TBE's writes beyond the output allocation.
        const int64_t base = n * d.time * ((d.states + 7) / 8 * 8);
        if (ti < si || ti == 0) {
            WriteLoss(n, (si == 0 || d.zeroInfinity) ? 0.0f : -negInf);
            return;
        }
        const int64_t labelOffset = d.packedTargets ? packedOffset : n * d.targetStride;
        if constexpr (Empty) {
            if (EmptyPath(n, base, ti, si)) return;
        }
        if (si > 0) {
            DataCopyPad(labelsUb, labelsGm[labelOffset],
                DataCopyExtParams{1, static_cast<uint32_t>(si * sizeof(Index)), 0, 0, 0},
                DataCopyPadExtParams<Index>{false, 0, 0, 0});
        }
        auto row = inputUb;
        if constexpr (SingleSmall) row = LoadRow(n, 0, ti, true);
        if (d.outputCacheRows) {
            prev = outputUb;
            next = outputUb[d.statePitch];
            Duplicate(outputUb, negInf, d.outputCacheRows * d.statePitch);
        } else {
            Duplicate(prev, negInf, d.statePitch);
            Duplicate(next, negInf, d.statePitch);
        }
        if constexpr (SingleSmall) WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Sync<HardEvent::MTE2_S>();
        Sync<HardEvent::V_S>();
        if (si && labelsUb.GetValue(0) >= d.classes) { WriteLoss(n, -negInf); return; }
        if constexpr (!SingleSmall) {
            row = LoadRow(n, 0, ti);
            Sync<HardEvent::MTE2_S>();
        }
        prev.SetValue(0, row.GetValue(d.blank));
        if (si > 0) {
            const int64_t label = labelsUb.GetValue(0);
            prev.SetValue(1, row.GetValue(label < 0 ? d.blank : label));
        }
        if (si && ti < 2 * si && d.outputCacheRows >= ti && d.cacheRows >= ti) {
            if (MinimumPath(n, base, ti, si)) return;
        }
        const uint32_t sentinel = (d.statePitch - 1) * 4;
        if constexpr (ReuseSmallShift) {
            if (!shiftReady) {
                for (uint32_t s = 0; s < d.states; ++s) {
                    shift.SetValue(s, s ? (s - 1) * 4 : sentinel);
                }
                shiftReady = true;
            }
            Duplicate(symbols, static_cast<uint32_t>(d.blank * 4), d.states);
            Duplicate(skip, sentinel, d.states);
            Sync<HardEvent::V_S>();
            if (si) {
                const int64_t symbol = labelsUb.GetValue(0);
                symbols.SetValue(1, static_cast<uint32_t>(symbol < 0 ? 0 : symbol) * 4);
            }
        } else {
            Duplicate(sInc, int32_t(0), d.statePitch);
            Duplicate(eInc, int32_t(0), d.statePitch);
            Sync<HardEvent::V_S>();
        }
        uint32_t repeats = 0, trace = 1;
        sInc.SetValue(0, 1);
        for (uint32_t i = 1; i < si; ++i) {
            const int64_t currentLabel = labelsUb.GetValue(i);
            if (currentLabel >= d.classes) { WriteLoss(n, -negInf); return; }
            const bool sameLabel = currentLabel == labelsUb.GetValue(i - 1);
            if constexpr (ReuseSmallShift) {
                symbols.SetValue(2 * i + 1,
                    static_cast<uint32_t>(currentLabel < 0 ? 0 : currentLabel) * 4);
                if (!sameLabel) skip.SetValue(2 * i + 1, (2 * i - 1) * 4);
            }
            if (sameLabel) {
                sInc.SetValue(trace, 1);
                sInc.SetValue(trace + 1, 1);
                eInc.SetValue(trace - 1, 1);
                eInc.SetValue(trace, 1);
                trace += 2;
                ++repeats;
            } else {
                sInc.SetValue(trace, 2);
                eInc.SetValue(trace - 1, 2);
                ++trace;
            }
        }
        eInc.SetValue(trace - 1, 1);
        if (d.states <= 64) {
            if constexpr (!ReuseSmallShift) {
                for (uint32_t s = 0; s < d.states; ++s) {
                    int64_t symbol = d.blank;
                    if ((s & 1) && s / 2 < si) symbol = labelsUb.GetValue(s / 2);
                    symbols.SetValue(s, static_cast<uint32_t>(symbol < 0 ? 0 : symbol) * 4);
                    shift.SetValue(s, s ? (s - 1) * 4 : sentinel);
                    const bool canSkip = (s & 1) && s > 1 && s / 2 < si &&
                        labelsUb.GetValue(s / 2) != labelsUb.GetValue(s / 2 - 1);
                    skip.SetValue(s, canSkip ? (s - 2) * 4 : sentinel);
                }
            }
        } else {
            if (!shiftReady) {
                CreateVecIndex(shift.ReinterpretCast<int32_t>(), int32_t(-1), d.states);
                PipeBarrier<PIPE_V>();
                ShiftLeft(shift, shift, uint32_t(2), d.states);
                Sync<HardEvent::V_S>();
                shift.SetValue(0, sentinel);
                shiftReady = true;
            }
            Duplicate(symbols, static_cast<uint32_t>(d.blank * 4), d.states);
            Duplicate(skip, sentinel, d.states);
            Sync<HardEvent::V_S>();
            for (uint32_t i = 0; i < si; ++i) {
                const int64_t symbol = labelsUb.GetValue(i);
                symbols.SetValue(2 * i + 1, static_cast<uint32_t>(symbol < 0 ? 0 : symbol) * 4);
                if (i && symbol != labelsUb.GetValue(i - 1)) {
                    skip.SetValue(2 * i + 1, (2 * i - 1) * 4);
                }
            }
        }
        Sync<HardEvent::S_V>();
        uint32_t resumeT = 1;
        uint32_t start = repeats < ti - si ? 0 : 1;
        uint32_t end = si ? 2 : 1;
        if (ProbabilityPath(n, base, ti, si, repeats, resumeT, start, end)) return;
        WriteRow(prev, base);
        const bool deferredOutput = d.outputCacheRows >= 4 &&
            d.outputCacheRows < ti && (d.outputCacheRows & 1) == 0;
        const uint32_t groupRows = deferredOutput ? d.outputCacheRows / 2 : d.outputCacheRows;
        const bool prefetchedInput = PrefetchInput && d.cacheRows >= 2 && d.cacheRows < ti;
        bool inputPending = false;
        for (uint32_t t = resumeT; t < ti; ++t) {
            if (d.outputCacheRows) next = outputUb[(t % d.outputCacheRows) * d.statePitch];
            const int64_t remain = static_cast<int64_t>(si) + repeats - ti + t;
            if (remain >= 0 && remain < d.states) start += sInc.GetValue(remain);
            if (t <= si + repeats) end += eInc.GetValue(t - 1);
            if (end > d.states) end = d.states;
            row = prefetchedInput ? LoadPrefetchedRow(n, t, ti, inputPending) : LoadRow(n, t, ti);
            LogTransition(row, start, end);
            if (!d.outputCacheRows) {
                Duplicate(next, negInf, d.statePitch);
            } else if (t >= d.outputCacheRows) {
                const uint32_t slot = t % d.outputCacheRows;
                if (deferredOutput) {
                    if (slot % groupRows == 0) {
                        Duplicate(next, negInf, groupRows * d.statePitch);
                    }
                } else if (slot == 0) {
                    Duplicate(next, negInf, d.statePitch);
                } else if (slot == 1) {
                    // Row zero has consumed the previous ring's last row.
                    Duplicate(outputUb[d.statePitch], negInf,
                        (d.outputCacheRows - 1) * d.statePitch);
                }
            }
            PipeBarrier<PIPE_V>();
            if (start == 0) {
                uint64_t firstMask[2] = {1, 0};
                Add(next, prev, emission, firstMask, 1, BinaryRepeatParams{1, 1, 1, 8, 8, 8});
            }
            uint32_t begin = start > 1 ? start : 1;
            if (d.states <= 64 && begin < end) {
                const uint64_t upper = end == 64 ? ~uint64_t(0) : (uint64_t(1) << end) - 1;
                uint64_t mask[2] = {upper & (~uint64_t(0) << begin), 0};
                Add(next, a, emission, mask, 1,
                    BinaryRepeatParams{1, 1, 1, 8, 8, 8});
            } else if (begin < end) {
                const uint32_t aligned = (begin + 7) / 8 * 8;
                if (aligned != begin) {
                    const uint32_t first = begin / 8 * 8;
                    const uint32_t high = end < aligned ? end - first : 8;
                    uint64_t mask[2] = {
                        ((uint64_t(1) << high) - 1) & (~uint64_t(0) << (begin - first)), 0};
                    Add(next[first], a[first], emission[first], mask, 1,
                        BinaryRepeatParams{1, 1, 1, 8, 8, 8});
                }
                if (aligned < end) {
                    Add(next[aligned], a[aligned], emission[aligned], end - aligned);
                }
            }
            PipeBarrier<PIPE_V>();
            WriteRow(next, base + static_cast<int64_t>(t) * d.states);
            auto swap = prev;
            prev = next;
            if (!d.outputCacheRows) next = swap;
            if (d.outputCacheRows && (t + 1) % groupRows == 0) {
                const uint32_t first = t + 1 - groupRows;
                WriteCache(base + static_cast<int64_t>(first) * d.states,
                    groupRows, first % d.outputCacheRows, deferredOutput);
            }
        }
        // Normally consumed at the final half boundary; never wait on an unissued DMA.
        if (inputPending) WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
        if (d.outputCacheRows) {
            const uint32_t tail = ti % groupRows;
            if (tail) WriteCache(base + static_cast<int64_t>(ti - tail) * d.states,
                tail, (ti - tail) % d.outputCacheRows);
        }
        DrainOutput();
        Sync<HardEvent::V_S>();
        const float v0 = prev.GetValue(2 * si);
        const float v1 = si ? prev.GetValue(2 * si - 1) : negInf;
        float maximum;
        if (v0 > v1) {
            maximum = v0;
            scalar.SetValue(0, 0.0f);
            scalar.SetValue(1, v1 - v0);
        } else if (v0 == negInf && v1 == negInf) {
            WriteLoss(n, d.zeroInfinity ? 0.0f : -negInf);
            return;
        } else {
            maximum = v1;
            scalar.SetValue(0, v0 - v1);
            scalar.SetValue(1, 0.0f);
        }
        Sync<HardEvent::S_V>();
        Exp(scalar, scalar, 2);
        Sync<HardEvent::V_S>();
        const float sum = scalar.GetValue(0) + scalar.GetValue(1);
        scalar.SetValue(0, sum);
        Sync<HardEvent::S_V>();
        Ln(scalar, scalar, 1);
        Sync<HardEvent::V_S>();
        float value = -scalar.GetValue(0) - maximum;
        if (d.zeroInfinity && value == -negInf) value = 0;
        WriteLoss(n, value);
    }

    TPipe pipe;
    TBuf<QuePosition::VECCALC> stateBuf;
    GlobalTensor<float> xGm, lossGm, alphaGm;
    GlobalTensor<Index> labelsGm;
    GlobalTensor<InputLength> inputGm;
    GlobalTensor<Length> targetGm;
    LocalTensor<float> prev, next, a, b, c, mx, emission, inputUb, scalar, outputUb;
    LocalTensor<Index> labelsUb;
    LocalTensor<uint32_t> shift, skip, symbols;
    LocalTensor<int32_t> sInc, eInc;
    CtcLossV2TilingData d;
    float negInf;
    bool shiftReady;
    bool outputPending;
};
} // namespace NsCtcLossV2
#endif
