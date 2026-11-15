#ifndef MULTILABEL_MARGIN_LOSS_H
#define MULTILABEL_MARGIN_LOSS_H
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "multilabel_margin_loss_tiling_data.h"
#include "multilabel_margin_loss_tiling_key.h"
namespace NsMultilabelMarginLoss {
using namespace AscendC;
template <typename T, bool Simple = false, bool Batched = false, uint32_t BatchRows = 64, bool Sorted = false>
class MultilabelMarginLoss {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR target, GM_ADDR y, GM_ADDR counts, GM_ADDR workspace,
        const MultilabelMarginLossTilingData& data)
    {
        d_ = data;
        xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x));
        targetGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(target));
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y));
        countsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(counts));
        partialGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace));
        const uint32_t bytes = d_.tileElems * sizeof(float);
        pipe_.InitBuffer(raw_, d_.tileElems * sizeof(T));
        pipe_.InitBuffer(target_, bytes);
        pipe_.InitBuffer(counts_, bytes);
        pipe_.InitBuffer(x_, bytes);
        pipe_.InitBuffer(base_, bytes * (Simple ? 1 : 2));
        if constexpr (!Simple) { pipe_.InitBuffer(mask_, bytes * 2); }
        pipe_.InitBuffer(acc_, bytes * 2);
        pipe_.InitBuffer(reduce_, bytes);
        pipe_.InitBuffer(result_, Batched ? 256 : 32);
        pipe_.InitBuffer(output_, Sorted ? 256 : (Batched ? 64 * sizeof(T) : 32));
        const uint32_t partialSlots = d_.rowPhases > 1 && d_.reduction == 0 && d_.coreCount < 8 ?
            8 : d_.coreCount;
        pipe_.InitBuffer(partials_, 32 * partialSlots);
        if constexpr (Batched) {
            if (d_.columns != 1 && !Sorted) { InitBatchOffsets(); }
        }
    }
    __aicore__ inline void Process()
    {
        if constexpr (Batched) {
            if (d_.columns == 1) { ProcessSingleClass(); return; }
        }
        if constexpr (!Batched && !Simple) {
            if (d_.lanesPerRow > 1) { ProcessSplitRow(); return; }
        }
        const uint64_t first = GetBlockIdx() * d_.rowsPerCore;
        const uint64_t end = Min64(d_.rows, first + d_.rowsPerCore);
        float total = 0.0f;
        if constexpr (Batched) {
            for (uint64_t row = first; row < end; row += BatchRows) {
                if constexpr (Sorted) {
                    total += ProcessSortedBatch(row, static_cast<uint32_t>(Min64(BatchRows, end - row)));
                } else {
                    total += ProcessBatch(row, static_cast<uint32_t>(Min64(BatchRows, end - row)));
                }
            }
        } else {
        const uint64_t phases = Simple ? 1 : d_.rowPhases;
        for (uint64_t phase = 0; phase < phases; ++phase) {
        const uint64_t phaseFirst = phases == 1 ? first :
            first + (phase + phases - first % phases) % phases;
        for (uint64_t row = phaseFirst; row < end; row += phases) {
            const float rawLoss = ProcessRow(row);
            if constexpr (Simple && !IsSameType<T, float>::value) {
                if (d_.reduction == 0 && d_.columns != 0 &&
                    (d_.columns & (d_.columns - 1)) != 0) {
                    WriteLoss(row, rawLoss, true);
                    continue;
                }
            }
            const float loss = rawLoss * d_.inverseColumns;
            if (d_.reduction == 0) {
                if constexpr (!Simple) {
                    if (d_.rowPhases > 1) { StorePhaseLoss(row, loss); }
                    else { WriteLoss(row, loss); }
                } else { WriteLoss(row, loss); }
            }
            else { total += loss; }
        }
        if constexpr (!Simple) {
            // All blocks reach the same boundary after their MTE3 writes
            // have completed, even if their parity subset contains no rows.
            if (phase + 1 < phases) { SyncAll(); }
        }
        }
        }
        if constexpr (!Batched && !Simple) {
            if (d_.rowPhases > 1 && d_.reduction == 0) {
                WritePhaseLosses();
                return;
            }
        }
        if (d_.reduction != 0) {
            if (d_.coreCount > 1) {
                auto partials = partials_.Get<float>();
                Duplicate(partials, 0.0f, 8);
                Sync<HardEvent::V_S>();
                partials.SetValue(0, total);
                Sync<HardEvent::S_MTE3>();
                CopyOut(partialGm_, GetBlockIdx() * 8, partials, 8);
                Sync<HardEvent::MTE3_S>();
                SyncAll();
                if (GetBlockIdx() != 0) { return; }
                CopyIn(partials, partialGm_, 0, d_.coreCount * 8);
                Sync<HardEvent::MTE2_V>();
                total = Sum(partials, d_.coreCount * 8);
            }
            if (d_.reduction == 1) { total *= d_.inverseRows; }
            WriteLoss(0, total);
        }
    }
    __aicore__ inline void ProcessTinyPairs()
    {
        // Host admits one FP32 core, N=2..8 and C=4..8. Each row owns
        // an 8x8 pair matrix: [other class, target-prefix position].
        const uint32_t rows = static_cast<uint32_t>(d_.rows);
        const uint32_t columns = static_cast<uint32_t>(d_.columns);
        const uint32_t size = rows * 64;
        const uint32_t take = rows * columns;
        const uint32_t pack = (take + 63) / 64 * 64;
        auto scores = x_.Get<float>();
        auto labels = counts_.Get<float>();
        auto row = base_.Get<float>();
        auto classes = row[d_.tileElems];
        auto position = acc_.Get<float>();
        auto temp = position[d_.tileElems];
        auto active = mask_.Get<float>();
        auto rowValue = active[d_.tileElems];
        auto scratch = reduce_.Get<float>();
        auto offsets = target_.Get<int32_t>();
        auto bits = raw_.Get<uint8_t>();
        auto loss = result_.Get<float>();
        CopyIn(counts_.Get<int32_t>(), targetGm_, 0, take);
        CopyIn(scores, xGm_, 0, take);
        Sync<HardEvent::MTE2_V>();
        CreateVecIndex(offsets, int32_t(0), size);
        PipeBarrier<PIPE_V>();
        Cast(scratch, offsets, RoundMode::CAST_NONE, size);
        PipeBarrier<PIPE_V>();
        Muls(row, scratch, 1.0f / 64.0f, size);
        PipeBarrier<PIPE_V>();
        Cast(offsets, row, RoundMode::CAST_FLOOR, size);
        PipeBarrier<PIPE_V>();
        Cast(row, offsets, RoundMode::CAST_NONE, size);
        PipeBarrier<PIPE_V>();
        Muls(temp, row, 64.0f, size);
        PipeBarrier<PIPE_V>();
        Sub(position, scratch, temp, size);
        PipeBarrier<PIPE_V>();
        Muls(classes, position, 1.0f / 8.0f, size);
        PipeBarrier<PIPE_V>();
        Cast(offsets, classes, RoundMode::CAST_FLOOR, size);
        PipeBarrier<PIPE_V>();
        Cast(classes, offsets, RoundMode::CAST_NONE, size);
        PipeBarrier<PIPE_V>();
        Muls(temp, classes, 8.0f, size);
        PipeBarrier<PIPE_V>();
        Sub(position, position, temp, size);
        PipeBarrier<PIPE_V>();
        Mins(temp, position, static_cast<float>(static_cast<int32_t>(columns - 1)), size);
        Muls(rowValue, row, static_cast<float>(static_cast<int32_t>(columns)), size);
        PipeBarrier<PIPE_V>();
        Add(temp, temp, rowValue, size);
        PipeBarrier<PIPE_V>();
        Muls(temp, temp, 4.0f, size);
        PipeBarrier<PIPE_V>();
        Cast(offsets, temp, RoundMode::CAST_FLOOR, size);
        Cast(scratch, counts_.Get<int32_t>(), RoundMode::CAST_NONE, take);
        PipeBarrier<PIPE_V>();
        Gather(labels, scratch, target_.Get<uint32_t>(), 0, size);
        PipeBarrier<PIPE_V>();
        CompareScalar(bits, labels, 0.0f, CMPMODE::LT, size);
        PipeBarrier<PIPE_V>();
        Select(temp, bits, position, static_cast<float>(static_cast<int32_t>(columns)),
            SELMODE::VSEL_TENSOR_SCALAR_MODE, size);
        PipeBarrier<PIPE_V>();
        WholeReduceMin(loss, temp, int32_t(64), rows, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        PipeBarrier<PIPE_V>();
        Muls(temp, row, 4.0f, size);
        PipeBarrier<PIPE_V>();
        Cast(offsets, temp, RoundMode::CAST_FLOOR, size);
        PipeBarrier<PIPE_V>();
        Gather(rowValue, loss, target_.Get<uint32_t>(), 0, size);
        PipeBarrier<PIPE_V>();
        Compare(bits, position, rowValue, CMPMODE::LT, size);
        Duplicate(active, 1.0f, size);
        PipeBarrier<PIPE_V>();
        Select(active, bits, active, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, size);
        PipeBarrier<PIPE_V>();
        CompareScalar(bits, labels, 0.0f, CMPMODE::GE, size);
        PipeBarrier<PIPE_V>();
        Select(active, bits, active, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, size);
        PipeBarrier<PIPE_V>();
        CompareScalar(bits, labels, static_cast<float>(static_cast<int32_t>(columns)), CMPMODE::LT, size);
        PipeBarrier<PIPE_V>();
        Select(active, bits, active, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, size);
        PipeBarrier<PIPE_V>();
        CompareScalar(bits, classes, static_cast<float>(static_cast<int32_t>(columns)), CMPMODE::LT, size);
        PipeBarrier<PIPE_V>();
        Select(active, bits, active, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, size);
        PipeBarrier<PIPE_V>();
        Compare(bits, labels, classes, CMPMODE::EQ, size);
        PipeBarrier<PIPE_V>();
        Select(temp, bits, active, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, size);
        PipeBarrier<PIPE_V>();
        WholeReduceSum(scratch, temp, int32_t(8), rows * 8, 1, 1, 1);
        PipeBarrier<PIPE_V>();
        // Pack the [row,8] multiplicities to the original [row,C] output.
        CreateVecIndex(offsets, int32_t(0), pack);
        PipeBarrier<PIPE_V>();
        Cast(temp, offsets, RoundMode::CAST_NONE, pack);
        PipeBarrier<PIPE_V>();
        Mins(temp, temp, static_cast<float>(static_cast<int32_t>(take - 1)), pack);
        PipeBarrier<PIPE_V>();
        Muls(rowValue, temp, 1.0f / static_cast<float>(static_cast<int32_t>(columns)), pack);
        PipeBarrier<PIPE_V>();
        Cast(offsets, rowValue, RoundMode::CAST_RINT, pack);
        PipeBarrier<PIPE_V>();
        Cast(rowValue, offsets, RoundMode::CAST_NONE, pack);
        PipeBarrier<PIPE_V>();
        Muls(position, rowValue, static_cast<float>(static_cast<int32_t>(columns)), pack);
        PipeBarrier<PIPE_V>();
        Compare(bits, position, temp, CMPMODE::GT, pack);
        Adds(position, rowValue, -1.0f, pack);
        PipeBarrier<PIPE_V>();
        Select(rowValue, bits, position, rowValue, SELMODE::VSEL_TENSOR_TENSOR_MODE, pack);
        PipeBarrier<PIPE_V>();
        Muls(position, rowValue, static_cast<float>(static_cast<int32_t>(columns)), pack);
        PipeBarrier<PIPE_V>();
        Sub(temp, temp, position, pack);
        Muls(rowValue, rowValue, 8.0f, pack);
        PipeBarrier<PIPE_V>();
        Add(temp, temp, rowValue, pack);
        PipeBarrier<PIPE_V>();
        Muls(temp, temp, 4.0f, pack);
        PipeBarrier<PIPE_V>();
        Cast(offsets, temp, RoundMode::CAST_FLOOR, pack);
        PipeBarrier<PIPE_V>();
        Gather(temp, scratch, target_.Get<uint32_t>(), 0, pack);
        PipeBarrier<PIPE_V>();
        Cast(offsets, temp, RoundMode::CAST_RINT, take);
        Sync<HardEvent::V_MTE3>();
        CopyOut(countsGm_, 0, offsets, take);
        Sync<HardEvent::MTE3_V>();
        Muls(temp, row, 8.0f, size);
        PipeBarrier<PIPE_V>();
        Add(temp, temp, classes, size);
        PipeBarrier<PIPE_V>();
        Muls(temp, temp, 4.0f, size);
        PipeBarrier<PIPE_V>();
        Cast(offsets, temp, RoundMode::CAST_FLOOR, size);
        PipeBarrier<PIPE_V>();
        Gather(rowValue, scratch, target_.Get<uint32_t>(), 0, size);
        PipeBarrier<PIPE_V>();
        CompareScalar(bits, rowValue, 0.0f, CMPMODE::EQ, size);
        PipeBarrier<PIPE_V>();
        Select(active, bits, active, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, size);
        Mins(temp, classes, static_cast<float>(static_cast<int32_t>(columns - 1)), size);
        Muls(position, row, static_cast<float>(static_cast<int32_t>(columns)), size);
        PipeBarrier<PIPE_V>();
        Add(temp, temp, position, size);
        PipeBarrier<PIPE_V>();
        Muls(temp, temp, 4.0f, size);
        PipeBarrier<PIPE_V>();
        Cast(offsets, temp, RoundMode::CAST_FLOOR, size);
        PipeBarrier<PIPE_V>();
        Gather(rowValue, scores, target_.Get<uint32_t>(), 0, size);
        Maxs(temp, labels, 0.0f, size);
        PipeBarrier<PIPE_V>();
        Mins(temp, temp, static_cast<float>(static_cast<int32_t>(columns - 1)), size);
        PipeBarrier<PIPE_V>();
        Add(temp, temp, position, size);
        PipeBarrier<PIPE_V>();
        Muls(temp, temp, 4.0f, size);
        PipeBarrier<PIPE_V>();
        Cast(offsets, temp, RoundMode::CAST_FLOOR, size);
        PipeBarrier<PIPE_V>();
        Gather(temp, scores, target_.Get<uint32_t>(), 0, size);
        Adds(rowValue, rowValue, 1.0f, size);
        PipeBarrier<PIPE_V>();
        Sub(rowValue, rowValue, temp, size);
        PipeBarrier<PIPE_V>();
        Maxs(rowValue, rowValue, 0.0f, size);
        CompareScalar(bits, active, 0.0f, CMPMODE::GT, size);
        PipeBarrier<PIPE_V>();
        Select(rowValue, bits, rowValue, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, size);
        PipeBarrier<PIPE_V>();
        WholeReduceSum(loss, rowValue, int32_t(64), rows, 1, 1, 8);
        Duplicate(temp, static_cast<float>(static_cast<int32_t>(columns)), 8);
        PipeBarrier<PIPE_V>();
        Div(loss, loss, temp, rows);
        if (d_.reduction == 0) {
            Sync<HardEvent::V_MTE3>();
            CopyOut(yGm_, 0, loss, rows);
            Sync<HardEvent::MTE3_S>();
        } else {
            float total = Sum(loss, rows);
            if (d_.reduction == 1) { total *= d_.inverseRows; }
            WriteLoss(0, total);
        }
        ResetMask();
    }
private:
    __aicore__ inline void StorePhaseLoss(uint64_t row, float loss)
    {
        auto result = result_.Get<float>();
        Duplicate(result, 0.0f, 8);
        Sync<HardEvent::V_S>();
        result.SetValue(0, loss);
        Sync<HardEvent::S_MTE3>();
        CopyOut(partialGm_, row * 8, result, 8);
        Sync<HardEvent::MTE3_S>();
    }
    __aicore__ inline void WritePhaseLosses()
    {
        // A private 32-byte slot holds each row. All count and private-loss
        // stores complete before complete 32-byte output groups are read.
        SyncAll();
        constexpr uint32_t rowsPerBlock = 32 / sizeof(T);
        auto partials = partials_.Get<float>();
        auto result = x_.Get<float>();
        auto offsets = target_.Get<uint32_t>();
        Sync<HardEvent::V_S>();
        for (uint32_t i = 0; i < rowsPerBlock; ++i) { offsets.SetValue(i, i * 32); }
        Sync<HardEvent::S_V>();
        for (uint64_t first = uint64_t(GetBlockIdx()) * rowsPerBlock; first < d_.rows;
            first += uint64_t(d_.coreCount) * rowsPerBlock) {
            const uint32_t take = static_cast<uint32_t>(Min64(rowsPerBlock, d_.rows - first));
            Duplicate(partials, 0.0f, rowsPerBlock * 8);
            Sync<HardEvent::V_MTE2>();
            CopyIn(partials, partialGm_, first * 8, take * 8);
            Sync<HardEvent::MTE2_V>();
            Gather(result, partials, offsets, 0, rowsPerBlock);
            if constexpr (IsSameType<T, float>::value) {
                Sync<HardEvent::V_MTE3>();
                CopyOut(yGm_, first, result, take);
            } else {
                PipeBarrier<PIPE_V>();
                Cast(output_.Get<T>(), result, RoundMode::CAST_RINT, take);
                Sync<HardEvent::V_MTE3>();
                CopyOut(yGm_, first, output_.Get<T>(), take);
            }
            Sync<HardEvent::MTE3_S>();
        }
        ResetMask();
    }
    // For medium FP32 rows, sort independent power-of-two rows and query all
    // classes together. Existing buffers retain their original total capacity.
    __aicore__ inline void InitSortedMap()
    {
        const uint32_t size = d_.tileElems;
        const uint32_t pitch = size / BatchRows;
        auto classes = base_.Get<float>();
        auto rowBase = classes[size];
        auto index = acc_.Get<float>();
        auto temp = index[size];
        auto offsets = target_.Get<int32_t>();
        CreateVecIndex(offsets, int32_t(0), size);
        PipeBarrier<PIPE_V>();
        Cast(index, offsets, RoundMode::CAST_NONE, size);
        PipeBarrier<PIPE_V>();
        Muls(temp, index, 1.0f / static_cast<float>(static_cast<int32_t>(pitch)), size);
        PipeBarrier<PIPE_V>();
        Cast(offsets, temp, RoundMode::CAST_FLOOR, size);
        PipeBarrier<PIPE_V>();
        Cast(rowBase, offsets, RoundMode::CAST_NONE, size);
        PipeBarrier<PIPE_V>();
        Muls(rowBase, rowBase, static_cast<float>(static_cast<int32_t>(pitch)), size);
        PipeBarrier<PIPE_V>();
        Sub(classes, index, rowBase, size);
        Muls(index, rowBase, static_cast<float>(static_cast<int32_t>(d_.columns)) /
            static_cast<float>(static_cast<int32_t>(pitch)), size);
        Mins(temp, classes, static_cast<float>(static_cast<int32_t>(d_.columns - 1)), size);
        PipeBarrier<PIPE_V>();
        Add(temp, temp, index, size);
        PipeBarrier<PIPE_V>();
        Muls(temp, temp, 4.0f, size);
        PipeBarrier<PIPE_V>();
        Cast(offsets, temp, RoundMode::CAST_FLOOR, size);
        PipeBarrier<PIPE_V>();
    }
    __aicore__ inline void SortBatchRows(const LocalTensor<float>& values,
        const LocalTensor<float>& extracted)
    {
        const uint32_t size = d_.tileElems;
        const uint32_t pitch = size / BatchRows;
        auto proposals = mask_.Get<float>();
        auto merged = acc_.Get<float>();
        auto indices = target_.Get<uint32_t>();
        CreateVecIndex(target_.Get<int32_t>(), int32_t(0), size);
        PipeBarrier<PIPE_V>();
        Sort32(proposals, values, indices, size / 32);
        PipeBarrier<PIPE_V>();
        uint32_t consumed[4] = {0, 0, 0, 0};
        bool inProposals = true;
        uint32_t length = 32;
        for (; length * 4 <= pitch; length *= 4) {
            auto source = inProposals ? proposals : merged;
            auto destination = inProposals ? merged : proposals;
            const uint16_t lengths[4] = {static_cast<uint16_t>(length), static_cast<uint16_t>(length),
                static_cast<uint16_t>(length), static_cast<uint16_t>(length)};
            MrgSortSrcList<float> list(source, source[GetSortOffset<float>(length)],
                source[GetSortOffset<float>(length * 2)], source[GetSortOffset<float>(length * 3)]);
            MrgSort<float, false>(destination, list, lengths, consumed, 15, size / (length * 4));
            PipeBarrier<PIPE_V>();
            inProposals = !inProposals;
        }
        if (length < pitch) {
            auto source = inProposals ? proposals : merged;
            auto destination = inProposals ? merged : proposals;
            const uint16_t two[4] = {static_cast<uint16_t>(length), static_cast<uint16_t>(length), 0, 0};
            for (uint32_t row = 0; row < BatchRows; ++row) {
                const uint32_t first = GetSortOffset<float>(row * pitch);
                MrgSortSrcList<float> list(source[first], source[first + GetSortOffset<float>(length)],
                    source[first], source[first]);
                MrgSort<float, false>(destination[first], list, two, consumed, 3, 1);
            }
            PipeBarrier<PIPE_V>();
            inProposals = !inProposals;
        }
        Extract(extracted, indices, inProposals ? proposals : merged, size / 32);
        PipeBarrier<PIPE_V>();
    }
    __aicore__ inline void SortedRowBounds(const LocalTensor<float>& sorted,
        const LocalTensor<float>& queries, CMPMODE comparison)
    {
        const uint32_t size = d_.tileElems;
        const uint32_t pitch = size / BatchRows;
        auto bound = mask_.Get<float>();
        auto candidate = bound[size];
        auto gathered = reduce_.Get<float>();
        auto offsets = target_.Get<int32_t>();
        auto bits = raw_.Get<uint8_t>();
        const uint32_t bitStride = size / 8;
        Duplicate(bound, 0.0f, size);
        for (uint32_t step = pitch; step > 0; step /= 2) {
            Adds(candidate, bound, static_cast<float>(static_cast<int32_t>(step)), size);
            PipeBarrier<PIPE_V>();
            Mins(gathered, candidate, static_cast<float>(static_cast<int32_t>(pitch)), size);
            PipeBarrier<PIPE_V>();
            Adds(gathered, gathered, -1.0f, size);
            PipeBarrier<PIPE_V>();
            Add(gathered, gathered, base_.Get<float>()[size], size);
            PipeBarrier<PIPE_V>();
            Muls(gathered, gathered, 4.0f, size);
            PipeBarrier<PIPE_V>();
            Cast(offsets, gathered, RoundMode::CAST_FLOOR, size);
            PipeBarrier<PIPE_V>();
            Gather(gathered, sorted, target_.Get<uint32_t>(), 0, size);
            PipeBarrier<PIPE_V>();
            Compare(bits, gathered, queries, comparison, size);
            CompareScalar(bits[bitStride], candidate, static_cast<float>(static_cast<int32_t>(pitch)), CMPMODE::LE, size);
            PipeBarrier<PIPE_V>();
            And(raw_.Get<uint16_t>(), raw_.Get<uint16_t>(), raw_.Get<uint16_t>()[bitStride / 2], size / 16);
            PipeBarrier<PIPE_V>();
            Select(bound, bits, candidate, bound, SELMODE::VSEL_TENSOR_TENSOR_MODE, size);
            PipeBarrier<PIPE_V>();
        }
    }
    __aicore__ inline float ProcessSortedBatch(uint64_t row, uint32_t rows)
    {
        const uint32_t size = d_.tileElems;
        const uint32_t pitch = size / BatchRows;
        const uint32_t columns = static_cast<uint32_t>(d_.columns);
        const uint32_t take = rows * columns;
        auto classes = base_.Get<float>();
        auto rowBase = classes[size];
        auto counts = counts_.Get<float>();
        auto temp = acc_.Get<float>();
        auto candidate = temp[size];
        auto bits = raw_.Get<uint8_t>();
        auto offsets = target_.Get<int32_t>();
        InitSortedMap();
        Duplicate(counts_.Get<int32_t>(), int32_t(-1), size);
        if constexpr (IsSameType<T, float>::value) { Duplicate(raw_.Get<float>(), 0.0f, size); }
        else { Duplicate(acc_.Get<float>(), 0.0f, size); }
        Sync<HardEvent::V_MTE2>();
        CopyIn(counts_.Get<int32_t>(), targetGm_, row * columns, take);
        CopyIn(raw_.Get<T>(), xGm_, row * columns, take);
        Sync<HardEvent::MTE2_V>();
        if constexpr (IsSameType<T, float>::value) {
            Gather(x_.Get<float>(), raw_.Get<float>(), target_.Get<uint32_t>(), 0, size);
        } else {
            Cast(acc_.Get<float>(), raw_.Get<T>(), RoundMode::CAST_NONE, take);
            PipeBarrier<PIPE_V>();
            Gather(x_.Get<float>(), acc_.Get<float>(), target_.Get<uint32_t>(), 0, size);
            PipeBarrier<PIPE_V>();
        }
        Gather(acc_.Get<int32_t>(), counts_.Get<int32_t>(), target_.Get<uint32_t>(), 0, size);
        PipeBarrier<PIPE_V>();
        Cast(counts, acc_.Get<int32_t>(), RoundMode::CAST_NONE, size);
        PipeBarrier<PIPE_V>();
        Abs(temp, x_.Get<float>(), size);
        Compare(bits, x_.Get<float>(), x_.Get<float>(), CMPMODE::NE, size);
        Duplicate(candidate, 10001.0f, size);
        PipeBarrier<PIPE_V>();
        Select(temp, bits, candidate, temp, SELMODE::VSEL_TENSOR_TENSOR_MODE, size);
        PipeBarrier<PIPE_V>();
        ReduceMax(result_.Get<float>(), temp, reduce_.Get<float>(), size, false);
        Sync<HardEvent::V_S>();
        const float bound = result_.Get<float>().GetValue(0);
        Sync<HardEvent::S_V>();
        const float scoreLimit = IsSameType<T, float>::value ? 10000.0f : 8.0f;
        if (!(bound >= 0.0f && bound < scoreLimit)) {
            if constexpr (BatchRows >= 16) {
                InitBatchOffsets();
                return ProcessBatch(row, rows);
            } else {
                // A 256..511-class fallback cannot use uint8 class repeats.
                float total = 0.0f;
                for (uint32_t i = 0; i < rows; ++i) {
                    const float loss = ProcessRow(row + i) * d_.inverseColumns;
                    if (d_.reduction == 0) { WriteLoss(row + i, loss); }
                    else { total += loss; }
                }
                return total;
            }
        }
        CompareScalar(bits, counts, 0.0f, CMPMODE::LT, size);
        PipeBarrier<PIPE_V>();
        Select(temp, bits, classes, static_cast<float>(static_cast<int32_t>(columns)),
            SELMODE::VSEL_TENSOR_SCALAR_MODE, size);
        PipeBarrier<PIPE_V>();
        for (uint32_t step = pitch / 2; step > 0; step /= 2) {
            Adds(candidate, classes, static_cast<float>(static_cast<int32_t>(step)), size);
            PipeBarrier<PIPE_V>();
            Mins(candidate, candidate, static_cast<float>(static_cast<int32_t>(pitch - 1)), size);
            PipeBarrier<PIPE_V>();
            Add(candidate, candidate, rowBase, size);
            PipeBarrier<PIPE_V>();
            Muls(candidate, candidate, 4.0f, size);
            PipeBarrier<PIPE_V>();
            Cast(offsets, candidate, RoundMode::CAST_FLOOR, size);
            PipeBarrier<PIPE_V>();
            Gather(candidate, temp, target_.Get<uint32_t>(), 0, size);
            PipeBarrier<PIPE_V>();
            Min(temp, temp, candidate, size);
            PipeBarrier<PIPE_V>();
        }
        Muls(candidate, rowBase, 4.0f, size);
        PipeBarrier<PIPE_V>();
        Cast(offsets, candidate, RoundMode::CAST_FLOOR, size);
        PipeBarrier<PIPE_V>();
        Gather(candidate, temp, target_.Get<uint32_t>(), 0, size);
        PipeBarrier<PIPE_V>();
        ReduceMax(result_.Get<float>(), candidate, reduce_.Get<float>(), size, false);
        Sync<HardEvent::V_S>();
        const uint32_t maxPrefix = static_cast<uint32_t>(static_cast<int32_t>(
            result_.Get<float>().GetValue(0)));
        const bool empty = maxPrefix == 0;
        Sync<HardEvent::S_V>();
        if (empty) {
            // The entire batch has an empty target prefix. No target sorting
            // or hinge queries are needed; both outputs are exactly zero.
            Duplicate(counts_.Get<int32_t>(), int32_t(0), size);
            Duplicate(output_.Get<float>(), 0.0f, 64);
            Sync<HardEvent::V_MTE3>();
            CopyOut(countsGm_, row * columns, counts_.Get<int32_t>(), take);
            if (d_.reduction == 0) { CopyOut(yGm_, row, output_.Get<T>(), rows); }
            Sync<HardEvent::MTE3_V>();
            return 0.0f;
        }
        if constexpr (BatchRows >= 16 && IsSameType<T, float>::value) {
            if (columns <= 255 && maxPrefix <= 8) {
                // Prefix detection has already completed. The generic SoA
                // path performs O(prefix*C) work without sorting two arrays.
                InitBatchOffsets();
                return ProcessBatch(row, rows);
            }
        }
        Compare(bits, classes, candidate, CMPMODE::LT, size);
        PipeBarrier<PIPE_V>();
        Select(counts, bits, counts, -1.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, size);
        PipeBarrier<PIPE_V>();
        SortBatchRows(counts, counts);
        SortedRowBounds(counts, classes, CMPMODE::GE);
        // H(c)=number of sorted targets >=c. counts(c)=H(c)-H(c+1).
        // This entry only admits 129..255 columns in a 256-value row, so the
        // next-class query exists for every real class, including C-1.
        Adds(candidate, classes, 1.0f, size);
        PipeBarrier<PIPE_V>();
        Mins(candidate, candidate, static_cast<float>(static_cast<int32_t>(pitch - 1)), size);
        PipeBarrier<PIPE_V>();
        Add(candidate, candidate, rowBase, size);
        PipeBarrier<PIPE_V>();
        Muls(candidate, candidate, 4.0f, size);
        PipeBarrier<PIPE_V>();
        Cast(offsets, candidate, RoundMode::CAST_FLOOR, size);
        PipeBarrier<PIPE_V>();
        Gather(temp, mask_.Get<float>(), target_.Get<uint32_t>(), 0, size);
        PipeBarrier<PIPE_V>();
        Sub(counts, mask_.Get<float>(), temp, size);
        PipeBarrier<PIPE_V>();
        // Pack the padded rows back to the original contiguous output layout.
        CreateVecIndex(offsets, int32_t(0), size);
        PipeBarrier<PIPE_V>();
        Cast(temp, offsets, RoundMode::CAST_NONE, size);
        PipeBarrier<PIPE_V>();
        Mins(temp, temp, static_cast<float>(static_cast<int32_t>(BatchRows * columns - 1)), size);
        PipeBarrier<PIPE_V>();
        Muls(candidate, temp, 1.0f / static_cast<float>(static_cast<int32_t>(columns)), size);
        PipeBarrier<PIPE_V>();
        Cast(offsets, candidate, RoundMode::CAST_RINT, size);
        PipeBarrier<PIPE_V>();
        Cast(candidate, offsets, RoundMode::CAST_NONE, size);
        PipeBarrier<PIPE_V>();
        Muls(reduce_.Get<float>(), candidate, static_cast<float>(static_cast<int32_t>(columns)), size);
        PipeBarrier<PIPE_V>();
        Compare(bits, reduce_.Get<float>(), temp, CMPMODE::GT, size);
        Adds(mask_.Get<float>(), candidate, -1.0f, size);
        PipeBarrier<PIPE_V>();
        Select(candidate, bits, mask_.Get<float>(), candidate, SELMODE::VSEL_TENSOR_TENSOR_MODE, size);
        PipeBarrier<PIPE_V>();
        Muls(reduce_.Get<float>(), candidate, static_cast<float>(static_cast<int32_t>(columns)), size);
        PipeBarrier<PIPE_V>();
        Sub(temp, temp, reduce_.Get<float>(), size);
        Muls(candidate, candidate, static_cast<float>(static_cast<int32_t>(pitch)), size);
        PipeBarrier<PIPE_V>();
        Add(temp, temp, candidate, size);
        PipeBarrier<PIPE_V>();
        Muls(temp, temp, 4.0f, size);
        PipeBarrier<PIPE_V>();
        Cast(offsets, temp, RoundMode::CAST_FLOOR, size);
        Cast(acc_.Get<int32_t>(), counts, RoundMode::CAST_RINT, size);
        PipeBarrier<PIPE_V>();
        Gather(acc_.Get<int32_t>()[size], acc_.Get<int32_t>(), target_.Get<uint32_t>(), 0, size);
        Sync<HardEvent::V_MTE3>();
        CopyOut(countsGm_, row * columns, acc_.Get<int32_t>()[size], take);
        Sync<HardEvent::MTE3_V>();
        Adds(reduce_.Get<float>(), x_.Get<float>(), 1.0f, size);
        CompareScalar(bits, counts, 0.0f, CMPMODE::EQ, size);
        PipeBarrier<PIPE_V>();
        Select(reduce_.Get<float>(), bits, reduce_.Get<float>(), -3.402823466e+38f,
            SELMODE::VSEL_TENSOR_SCALAR_MODE, size);
        CompareScalar(bits, classes, static_cast<float>(static_cast<int32_t>(columns)), CMPMODE::LT, size);
        PipeBarrier<PIPE_V>();
        Select(reduce_.Get<float>(), bits, reduce_.Get<float>(), -3.402823466e+38f,
            SELMODE::VSEL_TENSOR_SCALAR_MODE, size);
        PipeBarrier<PIPE_V>();
        SortBatchRows(reduce_.Get<float>(), reduce_.Get<float>());
        Adds(mask_.Get<float>(), reduce_.Get<float>(), 0.0f, size);
        PipeBarrier<PIPE_V>();
        PrepareSortedBatchPrefix();
        QuerySortedBatch(rows);
        auto loss = output_.Get<float>();
        if constexpr (!IsSameType<T, float>::value) {
            // A conservative forward-error allowance protects BF16 narrowing
            // midpoints. Ambiguous batches retain the established pairwise
            // SoA computation and its division order.
            auto lowerBits = acc_.Get<uint32_t>();
            auto upperBits = acc_.Get<int32_t>()[64];
            auto midpoint = mask_.Get<float>();
            auto distance = reduce_.Get<float>();
            ShiftRight(lowerBits, output_.Get<uint32_t>(), uint32_t(16), 64);
            PipeBarrier<PIPE_V>();
            ShiftLeft(lowerBits, lowerBits, uint32_t(16), 64);
            PipeBarrier<PIPE_V>();
            Adds(upperBits, acc_.Get<int32_t>(), int32_t(0x10000), 64);
            PipeBarrier<PIPE_V>();
            Add(midpoint, acc_.Get<float>(), acc_.Get<float>()[64], 64);
            PipeBarrier<PIPE_V>();
            Muls(midpoint, midpoint, 0.5f, 64);
            PipeBarrier<PIPE_V>();
            Sub(distance, loss, midpoint, 64);
            PipeBarrier<PIPE_V>();
            Abs(distance, distance, 64);
            PipeBarrier<PIPE_V>();
            Sync<HardEvent::V_S>();
            const float allowance = static_cast<float>(static_cast<int32_t>(columns)) *
                (2.0f * bound + 2.0f) * (1.0f / 262144.0f);
            float saved[BatchRows];
            bool refine[BatchRows];
            for (uint32_t i = 0; i < rows; ++i) {
                saved[i] = loss.GetValue(i);
                refine[i] = !(distance.GetValue(i) > allowance);
            }
            for (uint32_t i = 0; i < rows; ++i) {
                if (refine[i]) { saved[i] = RefineSortedBatchRow(row + i); }
            }
            Sync<HardEvent::V_S>();
            for (uint32_t i = 0; i < rows; ++i) { loss.SetValue(i, saved[i]); }
            Sync<HardEvent::S_V>();
        }
        if (d_.reduction == 0) {
            if constexpr (IsSameType<T, float>::value) {
                Sync<HardEvent::V_MTE3>();
                CopyOut(yGm_, row, output_.Get<T>(), rows);
            } else {
                Cast(result_.Get<T>(), loss, RoundMode::CAST_RINT, rows);
                Sync<HardEvent::V_MTE3>();
                CopyOut(yGm_, row, result_.Get<T>(), rows);
            }
            Sync<HardEvent::MTE3_V>();
            return 0.0f;
        }
        return Sum(loss, rows);
    }
    __aicore__ inline float RefineSortedBatchRow(uint64_t row)
    {
        // Reproduce the established SoA pair order for one ambiguous row.
        // Counts have already been published by ProcessSortedBatch.
        const uint32_t columns = static_cast<uint32_t>(d_.columns);
        const uint32_t align = (columns + 63) / 64 * 64;
        auto counts = counts_.Get<int32_t>();
        auto scores = x_.Get<float>();
        auto base = base_.Get<float>();
        auto sums = acc_.Get<float>();
        auto temp = sums[d_.tileElems];
        auto bits = raw_.Get<uint8_t>();
        Duplicate(counts, int32_t(0), align);
        Duplicate(sums, 0.0f, align);
        Sync<HardEvent::V_MTE2>();
        CopyIn(counts, countsGm_, row * columns, columns);
        CopyIn(raw_.Get<T>(), xGm_, row * columns, columns);
        Sync<HardEvent::MTE2_V>();
        Cast(scores, raw_.Get<T>(), RoundMode::CAST_NONE, columns);
        Cast(reduce_.Get<float>(), counts, RoundMode::CAST_NONE, align);
        PipeBarrier<PIPE_V>();
        Adds(base, scores, 1.0f, columns);
        CompareScalar(bits, reduce_.Get<float>(), 0.0f, CMPMODE::EQ, align);
        Sync<HardEvent::V_S>();
        for (uint32_t label = 0; label < columns; ++label) {
            const int32_t weight = counts.GetValue(label);
            if (weight == 0) { continue; }
            const float score = scores.GetValue(label);
            Adds(temp, base, -score, columns);
            PipeBarrier<PIPE_V>();
            Maxs(temp, temp, 0.0f, columns);
            PipeBarrier<PIPE_V>();
            Select(temp, bits, temp, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, columns);
            PipeBarrier<PIPE_V>();
            Muls(temp, temp, static_cast<float>(weight), columns);
            PipeBarrier<PIPE_V>();
            Add(sums, sums, temp, columns);
            PipeBarrier<PIPE_V>();
        }
        // Gather preserves the same odd-length pair tree without unaligned
        // vector source bases once the live class count falls below sixteen.
        auto offsets = target_.Get<int32_t>();
        for (uint32_t remaining = columns; remaining > 1; remaining = (remaining + 1) / 2) {
            const uint32_t half = (remaining + 1) / 2;
            const uint32_t take = remaining - half;
            CreateVecIndex(offsets, static_cast<int32_t>(half), take);
            PipeBarrier<PIPE_V>();
            ShiftLeft(target_.Get<uint32_t>(), target_.Get<uint32_t>(), uint32_t(2), take);
            PipeBarrier<PIPE_V>();
            Gather(temp, sums, target_.Get<uint32_t>(), 0, take);
            PipeBarrier<PIPE_V>();
            Add(sums, sums, temp, take);
            PipeBarrier<PIPE_V>();
        }
        Duplicate(reduce_.Get<float>(), static_cast<float>(static_cast<int32_t>(columns)), 8);
        PipeBarrier<PIPE_V>();
        Div(sums, sums, reduce_.Get<float>(), 1);
        Sync<HardEvent::V_S>();
        const float value = sums.GetValue(0);
        ResetMask();
        return value;
    }

    __aicore__ inline void PrepareSortedBatchPrefix()
    {
        const uint32_t size = d_.tileElems;
        const uint32_t pitch = size / BatchRows;
        auto sorted = mask_.Get<float>();
        auto prefix = sorted[size];
        auto classes = base_.Get<float>();
        auto rowBase = classes[size];
        auto temp = acc_.Get<float>();
        auto candidate = temp[size];
        auto gathered = reduce_.Get<float>();
        auto offsets = target_.Get<int32_t>();
        auto bits = raw_.Get<uint8_t>();
        Adds(candidate, classes, -1.0f, size);
        PipeBarrier<PIPE_V>();
        Maxs(candidate, candidate, 0.0f, size);
        PipeBarrier<PIPE_V>();
        Add(candidate, candidate, rowBase, size);
        PipeBarrier<PIPE_V>();
        Muls(candidate, candidate, 4.0f, size);
        PipeBarrier<PIPE_V>();
        Cast(offsets, candidate, RoundMode::CAST_FLOOR, size);
        PipeBarrier<PIPE_V>();
        Gather(gathered, sorted, target_.Get<uint32_t>(), 0, size);
        PipeBarrier<PIPE_V>();
        Sub(temp, gathered, sorted, size);
        CompareScalar(bits, sorted, -10001.0f, CMPMODE::GT, size);
        PipeBarrier<PIPE_V>();
        Select(temp, bits, temp, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, size);
        PipeBarrier<PIPE_V>();
        Mul(prefix, temp, classes, size);
        PipeBarrier<PIPE_V>();
        for (uint32_t step = 1; step < pitch; step *= 2) {
            Adds(candidate, classes, -static_cast<float>(static_cast<int32_t>(step)), size);
            PipeBarrier<PIPE_V>();
            Maxs(candidate, candidate, 0.0f, size);
            PipeBarrier<PIPE_V>();
            Add(candidate, candidate, rowBase, size);
            PipeBarrier<PIPE_V>();
            Muls(candidate, candidate, 4.0f, size);
            PipeBarrier<PIPE_V>();
            Cast(offsets, candidate, RoundMode::CAST_FLOOR, size);
            PipeBarrier<PIPE_V>();
            Gather(gathered, prefix, target_.Get<uint32_t>(), 0, size);
            CompareScalar(bits, classes, static_cast<float>(static_cast<int32_t>(step)), CMPMODE::GE, size);
            PipeBarrier<PIPE_V>();
            Select(gathered, bits, gathered, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, size);
            PipeBarrier<PIPE_V>();
            Add(prefix, prefix, gathered, size);
            PipeBarrier<PIPE_V>();
        }
    }
    __aicore__ inline void QuerySortedBatch(uint32_t rows)
    {
        const uint32_t size = d_.tileElems;
        const uint32_t pitch = size / BatchRows;
        const uint32_t chunks = pitch / 64;
        auto sorted = mask_.Get<float>();
        auto prefix = sorted[size];
        auto bound = acc_.Get<float>();
        auto candidate = bound[size];
        auto gathered = reduce_.Get<float>();
        auto offsets = target_.Get<int32_t>();
        auto bits = raw_.Get<uint8_t>();
        const uint32_t bitStride = size / 8;
        Duplicate(bound, 0.0f, size);
        for (uint32_t step = pitch; step > 0; step /= 2) {
            Adds(candidate, bound, static_cast<float>(static_cast<int32_t>(step)), size);
            PipeBarrier<PIPE_V>();
            Mins(gathered, candidate, static_cast<float>(static_cast<int32_t>(pitch)), size);
            PipeBarrier<PIPE_V>();
            Adds(gathered, gathered, -1.0f, size);
            PipeBarrier<PIPE_V>();
            Add(gathered, gathered, base_.Get<float>()[size], size);
            PipeBarrier<PIPE_V>();
            Muls(gathered, gathered, 4.0f, size);
            PipeBarrier<PIPE_V>();
            Cast(offsets, gathered, RoundMode::CAST_FLOOR, size);
            PipeBarrier<PIPE_V>();
            Gather(gathered, sorted, target_.Get<uint32_t>(), 0, size);
            PipeBarrier<PIPE_V>();
            Compare(bits, gathered, x_.Get<float>(), CMPMODE::GT, size);
            CompareScalar(bits[bitStride], candidate, static_cast<float>(static_cast<int32_t>(pitch)), CMPMODE::LE, size);
            PipeBarrier<PIPE_V>();
            And(raw_.Get<uint16_t>(), raw_.Get<uint16_t>(), raw_.Get<uint16_t>()[bitStride / 2], size / 16);
            PipeBarrier<PIPE_V>();
            Select(bound, bits, candidate, bound, SELMODE::VSEL_TENSOR_TENSOR_MODE, size);
            PipeBarrier<PIPE_V>();
        }
        Adds(candidate, bound, -1.0f, size);
        PipeBarrier<PIPE_V>();
        Maxs(candidate, candidate, 0.0f, size);
        PipeBarrier<PIPE_V>();
        Add(candidate, candidate, base_.Get<float>()[size], size);
        PipeBarrier<PIPE_V>();
        Muls(candidate, candidate, 4.0f, size);
        PipeBarrier<PIPE_V>();
        Cast(offsets, candidate, RoundMode::CAST_FLOOR, size);
        PipeBarrier<PIPE_V>();
        Gather(gathered, sorted, target_.Get<uint32_t>(), 0, size);
        PipeBarrier<PIPE_V>();
        Sub(gathered, gathered, x_.Get<float>(), size);
        PipeBarrier<PIPE_V>();
        Mul(gathered, gathered, bound, size);
        Gather(candidate, prefix, target_.Get<uint32_t>(), 0, size);
        PipeBarrier<PIPE_V>();
        Add(candidate, candidate, gathered, size);
        PipeBarrier<PIPE_V>();
        Maxs(candidate, candidate, 0.0f, size);
        CompareScalar(bits, bound, 0.0f, CMPMODE::GT, size);
        PipeBarrier<PIPE_V>();
        Select(candidate, bits, candidate, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, size);
        PipeBarrier<PIPE_V>();
        Mul(candidate, candidate, counts_.Get<float>(), size);
        PipeBarrier<PIPE_V>();
        WholeReduceSum(result_.Get<float>(), candidate, int32_t(64), size / 64, 1, 1, 8);
        if (chunks >= 8) {
            Duplicate(output_.Get<float>(), 0.0f, 64);
            PipeBarrier<PIPE_V>();
            WholeReduceSum(output_.Get<float>(), result_.Get<float>(), static_cast<int32_t>(chunks),
                BatchRows, 1, 1, chunks / 8);
            PipeBarrier<PIPE_V>();
        } else {
        CreateVecIndex(offsets, int32_t(0), 64);
        PipeBarrier<PIPE_V>();
        Cast(mask_.Get<float>(), offsets, RoundMode::CAST_NONE, 64);
        PipeBarrier<PIPE_V>();
        Mins(mask_.Get<float>(), mask_.Get<float>(), static_cast<float>(static_cast<int32_t>(BatchRows - 1)), 64);
        PipeBarrier<PIPE_V>();
        Muls(mask_.Get<float>(), mask_.Get<float>(), static_cast<float>(static_cast<int32_t>(chunks)), 64);
        Duplicate(output_.Get<float>(), 0.0f, 64);
        PipeBarrier<PIPE_V>();
        for (uint32_t chunk = 0; chunk < chunks; ++chunk) {
            Adds(bound, mask_.Get<float>(), static_cast<float>(static_cast<int32_t>(chunk)), 64);
            PipeBarrier<PIPE_V>();
            Muls(bound, bound, 4.0f, 64);
            PipeBarrier<PIPE_V>();
            Cast(offsets, bound, RoundMode::CAST_FLOOR, 64);
            PipeBarrier<PIPE_V>();
            Gather(bound, result_.Get<float>(), target_.Get<uint32_t>(), 0, 64);
            PipeBarrier<PIPE_V>();
            Add(output_.Get<float>(), output_.Get<float>(), bound, 64);
            PipeBarrier<PIPE_V>();
        }
        }
        Duplicate(result_.Get<float>(), static_cast<float>(static_cast<int32_t>(d_.columns)), 64);
        PipeBarrier<PIPE_V>();
        Div(output_.Get<float>(), output_.Get<float>(), result_.Get<float>(), 64);
        PipeBarrier<PIPE_V>();
    }
    // With one class every hinge term is excluded. Only target membership remains.
    __aicore__ inline void ProcessSingleClass()
    {
        const uint64_t first = GetBlockIdx() * d_.rowsPerCore;
        const uint64_t end = Min64(d_.rows, first + d_.rowsPerCore);
        auto target = target_.Get<int32_t>();
        auto values = x_.Get<float>();
        auto counts = counts_.Get<int32_t>();
        auto ones = base_.Get<float>();
        auto bits = reduce_.Get<uint8_t>();
        for (uint64_t row = first; row < end; row += d_.tileElems) {
            const uint32_t take = static_cast<uint32_t>(Min64(d_.tileElems, end - row));
            const uint32_t align = (take + 63) / 64 * 64;
            Duplicate(target, int32_t(-1), align);
            Sync<HardEvent::V_MTE2>();
            CopyIn(target, targetGm_, row, take);
            Sync<HardEvent::MTE2_V>();
            Cast(values, target, RoundMode::CAST_NONE, align);
            Duplicate(ones, 1.0f, align);
            PipeBarrier<PIPE_V>();
            CompareScalar(bits, values, 0.0f, CMPMODE::EQ, align);
            PipeBarrier<PIPE_V>();
            Select(values, bits, ones, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, align);
            PipeBarrier<PIPE_V>();
            Cast(counts, values, RoundMode::CAST_RINT, align);
            Sync<HardEvent::V_MTE3>();
            CopyOut(countsGm_, row, counts, take);
            Sync<HardEvent::MTE3_V>();
            if (d_.reduction == 0) {
                Duplicate(values, 0.0f, align);
                PipeBarrier<PIPE_V>();
                if constexpr (IsSameType<T, float>::value) { Adds(raw_.Get<T>(), values, 0.0f, take); }
                else { Cast(raw_.Get<T>(), values, RoundMode::CAST_RINT, take); }
                Sync<HardEvent::V_MTE3>();
                CopyOut(yGm_, row, raw_.Get<T>(), take);
                Sync<HardEvent::MTE3_V>();
            }
        }
        if (d_.reduction != 0 && GetBlockIdx() == 0) { WriteLoss(0, 0.0f); }
    }
    // Layout [class, BatchRows] makes each lane an independent sample.
    // Padded classes are never included in the output or the loss.
    __aicore__ inline void InitBatchOffsets()
    {
        const uint32_t size = d_.tileElems;
        const float columns = static_cast<float>(static_cast<int32_t>(d_.columns));
        auto index = x_.Get<float>();
        auto quotient = counts_.Get<float>();
        auto temp = acc_.Get<float>();
        auto integer = target_.Get<int32_t>();
        // The map comparison needs ceil(tileElems / 8) packed bytes, which
        // exceeds output_ for wide batches. raw_ is idle until input DMA.
        auto bits = raw_.Get<uint8_t>();
        CreateVecIndex(integer, int32_t(0), size);
        PipeBarrier<PIPE_V>();
        Cast(index, integer, RoundMode::CAST_NONE, size);
        PipeBarrier<PIPE_V>();
        Muls(quotient, index, 1.0f / static_cast<float>(static_cast<int32_t>(BatchRows)), size);
        PipeBarrier<PIPE_V>();
        Cast(integer, quotient, RoundMode::CAST_FLOOR, size);
        PipeBarrier<PIPE_V>();
        Cast(quotient, integer, RoundMode::CAST_NONE, size);
        PipeBarrier<PIPE_V>();
        Muls(temp, quotient, static_cast<float>(static_cast<int32_t>(BatchRows)), size);
        PipeBarrier<PIPE_V>();
        Sub(temp, index, temp, size);
        PipeBarrier<PIPE_V>();
        Muls(temp, temp, columns, size);
        PipeBarrier<PIPE_V>();
        Add(temp, temp, quotient, size);
        PipeBarrier<PIPE_V>();
        Muls(temp, temp, 4.0f, size);
        PipeBarrier<PIPE_V>();
        Cast(base_.Get<int32_t>(), temp, RoundMode::CAST_RINT, size);
        // Round the small quotient to nearest, then correct to floor using exact products.
        Muls(quotient, index, 1.0f / columns, size);
        PipeBarrier<PIPE_V>();
        Cast(integer, quotient, RoundMode::CAST_RINT, size);
        PipeBarrier<PIPE_V>();
        Cast(quotient, integer, RoundMode::CAST_NONE, size);
        PipeBarrier<PIPE_V>();
        Muls(temp, quotient, columns, size);
        PipeBarrier<PIPE_V>();
        Compare(bits, temp, index, CMPMODE::GT, size);
        Adds(temp, quotient, -1.0f, size);
        PipeBarrier<PIPE_V>();
        Select(quotient, bits, temp, quotient, SELMODE::VSEL_TENSOR_TENSOR_MODE, size);
        PipeBarrier<PIPE_V>();
        Muls(temp, quotient, columns, size);
        PipeBarrier<PIPE_V>();
        Sub(temp, index, temp, size);
        PipeBarrier<PIPE_V>();
        Muls(temp, temp, static_cast<float>(static_cast<int32_t>(BatchRows)), size);
        PipeBarrier<PIPE_V>();
        Add(temp, temp, quotient, size);
        PipeBarrier<PIPE_V>();
        Muls(temp, temp, 4.0f, size);
        PipeBarrier<PIPE_V>();
        Cast(base_.Get<int32_t>()[size], temp, RoundMode::CAST_RINT, size);
        Sync<HardEvent::V_MTE2>();
    }
    __aicore__ inline float ProcessBatch(uint64_t row, uint32_t rows)
    {
        const uint32_t size = d_.tileElems;
        const uint32_t columns = static_cast<uint32_t>(d_.columns);
        const uint32_t take = rows * columns;
        auto target = target_.Get<int32_t>();
        auto aos = acc_.Get<float>();
        auto temp = aos[64];
        auto targetFloat = mask_.Get<float>();
        auto active = targetFloat[size];
        auto counts = counts_.Get<float>();
        auto x = x_.Get<float>();
        auto loss = result_.Get<float>();
        auto bits = output_.Get<uint8_t>();
        // Defined padding makes every gather and full vector repeat legal on the tail.
        Duplicate(target, int32_t(-1), size);
        Duplicate(aos, 0.0f, size);
        Sync<HardEvent::V_MTE2>();
        CopyIn(target, targetGm_, row * columns, take);
        CopyIn(raw_.Get<T>(), xGm_, row * columns, take);
        Sync<HardEvent::MTE2_V>();
        if constexpr (IsSameType<T, float>::value) { Adds(aos, raw_.Get<T>(), 0.0f, take); }
        else { Cast(aos, raw_.Get<T>(), RoundMode::CAST_NONE, take); }
        PipeBarrier<PIPE_V>();
        Gather(x, aos, base_.Get<uint32_t>(), 0, size);
        Gather(acc_.Get<int32_t>()[size], target, base_.Get<uint32_t>(), 0, size);
        PipeBarrier<PIPE_V>();
        Cast(targetFloat, acc_.Get<int32_t>()[size], RoundMode::CAST_NONE, size);
        PipeBarrier<PIPE_V>();
        const bool tiny = d_.rows >= 2 && d_.rows <= 8;
        if (columns <= 8 && !tiny) {
        Duplicate(aos, 1.0f, 64);
        Duplicate(loss, 0.0f, 64);
        PipeBarrier<PIPE_V>();
        for (uint32_t p = 0; p < columns; ++p) {
            CompareScalar(bits, targetFloat[p * 64], 0.0f, CMPMODE::GE, 64);
            PipeBarrier<PIPE_V>();
            Select(aos, bits, aos, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, 64);
            PipeBarrier<PIPE_V>();
            Adds(active[p * 64], aos, 0.0f, 64);
            PipeBarrier<PIPE_V>();
        }
        }
        if (columns > 8 || tiny) {
            ComputeBatchWide(columns);
        } else {
        for (uint32_t label = 0; label < columns; ++label) {
            auto weight = counts[label * 64];
            Duplicate(weight, 0.0f, 64);
            for (uint32_t p = 0; p < columns; ++p) {
                CompareScalar(bits, targetFloat[p * 64], static_cast<float>(static_cast<int32_t>(label)), CMPMODE::EQ, 64);
                PipeBarrier<PIPE_V>();
                Select(temp, bits, active[p * 64], 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, 64);
                PipeBarrier<PIPE_V>();
                Add(weight, weight, temp, 64);
                PipeBarrier<PIPE_V>();
            }
        }
        for (uint32_t label = 0; label < columns; ++label) {
            for (uint32_t other = 0; other < columns; ++other) {
                if (label == other) { continue; }
                CompareScalar(bits, counts[other * 64], 0.0f, CMPMODE::EQ, 64);
                Adds(temp, x[other * 64], 1.0f, 64);
                PipeBarrier<PIPE_V>();
                Sub(temp, temp, x[label * 64], 64);
                PipeBarrier<PIPE_V>();
                Maxs(temp, temp, 0.0f, 64);
                PipeBarrier<PIPE_V>();
                Select(temp, bits, temp, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, 64);
                PipeBarrier<PIPE_V>();
                Mul(temp, temp, counts[label * 64], 64);
                CompareScalar(bits, counts[label * 64], 0.0f, CMPMODE::GT, 64);
                PipeBarrier<PIPE_V>();
                Select(temp, bits, temp, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, 64);
                PipeBarrier<PIPE_V>();
                Add(loss, loss, temp, 64);
                PipeBarrier<PIPE_V>();
            }
        }
        }
        Cast(target, counts, RoundMode::CAST_RINT, size);
        PipeBarrier<PIPE_V>();
        Gather(acc_.Get<int32_t>(), target, base_.Get<uint32_t>()[size], 0, size);
        // Division avoids reciprocal-multiply bias at FP16/BF16 rounding midpoints.
        Duplicate(mask_.Get<float>(), static_cast<float>(static_cast<int32_t>(columns)), 64);
        PipeBarrier<PIPE_V>();
        Div(loss, loss, mask_.Get<float>(), 64);
        Sync<HardEvent::V_MTE3>();
        CopyOut(countsGm_, row * columns, acc_.Get<int32_t>(), take);
        Sync<HardEvent::MTE3_V>();
        if (d_.reduction == 0) {
            if constexpr (IsSameType<T, float>::value) { Adds(output_.Get<T>(), loss, 0.0f, rows); }
            else { Cast(output_.Get<T>(), loss, RoundMode::CAST_RINT, rows); }
            Sync<HardEvent::V_MTE3>();
            CopyOut(yGm_, row, output_.Get<T>(), rows);
            Sync<HardEvent::MTE3_V>();
            return 0.0f;
        }
        return Sum(loss, rows);
    }
    // Broadcast independent rows over the class axis in one vector instruction.
    // This removes the C*C small-vector issue loop without changing pair semantics.
    __aicore__ inline void ComputeBatchWide(uint32_t columns)
    {
        const uint32_t size = d_.tileElems;
        const uint8_t repeats = static_cast<uint8_t>(columns);
        const uint64_t mask64 = BatchRows;
        constexpr uint16_t rowBlocks = BatchRows / 8;
        const uint32_t bitStride = (size / 8 + 31) / 32 * 32;
        auto temp = acc_.Get<float>();
        auto weight = temp[size];
        auto target = mask_.Get<float>();
        auto active = target[size];
        auto counts = counts_.Get<float>();
        auto bits = raw_.Get<uint8_t>();
        auto loss = result_.Get<float>();
        // The original target and reduce scratch are dead until the final outputs.
        auto classes = reduce_.Get<float>();
        auto indices = target_.Get<int32_t>();
        CreateVecIndex(indices, int32_t(0), size);
        PipeBarrier<PIPE_V>();
        Cast(classes, indices, RoundMode::CAST_NONE, size);
        PipeBarrier<PIPE_V>();
        Muls(classes, classes, 1.0f / static_cast<float>(static_cast<int32_t>(BatchRows)), size);
        PipeBarrier<PIPE_V>();
        Cast(indices, classes, RoundMode::CAST_FLOOR, size);
        PipeBarrier<PIPE_V>();
        Cast(classes, indices, RoundMode::CAST_NONE, size);
        PipeBarrier<PIPE_V>();
        // Find each row's first negative label with a class-axis minimum.
        // Odd class counts keep the unpaired middle block in the live prefix.
        CompareScalar(bits, target, 0.0f, CMPMODE::LT, size);
        PipeBarrier<PIPE_V>();
        Select(temp, bits, classes, static_cast<float>(static_cast<int32_t>(columns)),
            SELMODE::VSEL_TENSOR_SCALAR_MODE, size);
        PipeBarrier<PIPE_V>();
        for (uint32_t remaining = columns; remaining > 1; remaining = (remaining + 1) / 2) {
            const uint32_t half = (remaining + 1) / 2;
            Min(temp, temp, temp[half * BatchRows], (remaining - half) * BatchRows);
            PipeBarrier<PIPE_V>();
        }
        // target_ is dead after the class-index conversion; classes stay live.
        ReduceMax(loss, temp, target_.Get<float>(), BatchRows, false);
        Sync<HardEvent::V_S>();
        const uint32_t prefix = static_cast<uint32_t>(static_cast<int32_t>(loss.GetValue(0)));
        Sync<HardEvent::S_V>();
        if constexpr (BatchRows != 64) {
            // Rounded class padding is read by full-vector comparisons.
            Duplicate(active, 0.0f, size);
            PipeBarrier<PIPE_V>();
        }
        Sub(active, classes, temp, mask64, repeats, {1, 1, 1, rowBlocks, rowBlocks, 0});
        PipeBarrier<PIPE_V>();
        CompareScalar(bits, active, 0.0f, CMPMODE::LT, size);
        Duplicate(active, 1.0f, size);
        Duplicate(loss, 0.0f, 64);
        PipeBarrier<PIPE_V>();
        Select(active, bits, active, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, size);
        if constexpr (BatchRows == 64 && IsSameType<T, float>::value) {
            // Class ids are nonnegative. Masking the label once makes every
            // later equality comparison ignore positions after the first stop.
            Select(target, bits, target, -1.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, size);
        }
        Duplicate(counts, 0.0f, size);
        PipeBarrier<PIPE_V>();
        for (uint32_t p = 0; p < prefix; ++p) {
            if constexpr (BatchRows == 64) {
                Sub(temp, target[p * BatchRows], classes, mask64, repeats, {1, 1, 1, rowBlocks, 0, rowBlocks});
            } else {
                BroadcastBatchRows(target_.Get<float>(), target[p * BatchRows]);
                Sub(temp, target_.Get<float>(), classes, uint64_t(64), static_cast<uint8_t>(size / 64),
                    {1, 1, 1, 8, 0, 8});
            }
            PipeBarrier<PIPE_V>();
            CompareScalar(bits, temp, 0.0f, CMPMODE::EQ, size);
            Duplicate(temp, 1.0f, size);
            PipeBarrier<PIPE_V>();
            Select(temp, bits, temp, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, size);
            PipeBarrier<PIPE_V>();
            if constexpr (BatchRows != 64 || !IsSameType<T, float>::value) {
                if constexpr (BatchRows == 64) {
                    Mul(temp, temp, active[p * BatchRows], mask64, repeats, {1, 1, 1, rowBlocks, rowBlocks, 0});
                } else {
                    BroadcastBatchRows(target_.Get<float>(), active[p * BatchRows]);
                    Mul(temp, temp, target_.Get<float>(), uint64_t(64), static_cast<uint8_t>(size / 64),
                        {1, 1, 1, 8, 8, 0});
                }
                PipeBarrier<PIPE_V>();
            }
            Add(counts, counts, temp, size);
            PipeBarrier<PIPE_V>();
        }
        if (prefix == 0) { return; }
        if constexpr (IsSameType<T, float>::value) {
            // Short prefixes can sum target occurrences directly. Duplicates
            // naturally repeat their hinge terms; low-precision rounding keeps
            // the established class-weighted path.
            if (prefix <= columns / 2) { AccumulateBatchPrefix(columns, prefix); return; }
        }
        // Prefix masks are dead; these buffers now hold score+1 and pair sums.
        Adds(target, x_.Get<float>(), 1.0f, size);
        Duplicate(active, 0.0f, size);
        CompareScalar(bits, counts, 0.0f, CMPMODE::EQ, size);
        PipeBarrier<PIPE_V>();
        for (uint32_t label = 0; label < columns; ++label) {
            if constexpr (BatchRows == 64) {
                Sub(temp, target, x_.Get<float>()[label * BatchRows], mask64, repeats, {1, 1, 1, rowBlocks, rowBlocks, 0});
                Add(weight, counts[label * BatchRows], loss, mask64, repeats, {1, 1, 1, rowBlocks, 0, 0});
            } else {
                BroadcastBatchRows(target_.Get<float>(), x_.Get<float>()[label * BatchRows]);
                BroadcastBatchRows(target_.Get<float>()[64], counts[label * BatchRows]);
                Sub(temp, target, target_.Get<float>(), uint64_t(64), static_cast<uint8_t>(size / 64),
                    {1, 1, 1, 8, 8, 0});
                Add(weight, target_.Get<float>()[64], loss, uint64_t(64), static_cast<uint8_t>(size / 64),
                    {1, 1, 1, 8, 0, 0});
            }
            PipeBarrier<PIPE_V>();
            Maxs(temp, temp, 0.0f, size);
            CompareScalar(bits[bitStride], weight, 0.0f, CMPMODE::GT, size);
            PipeBarrier<PIPE_V>();
            Select(temp, bits, temp, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, size);
            PipeBarrier<PIPE_V>();
            Mul(temp, temp, weight, size);
            PipeBarrier<PIPE_V>();
            Select(temp, bits[bitStride], temp, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, size);
            PipeBarrier<PIPE_V>();
            Add(active, active, temp, size);
            PipeBarrier<PIPE_V>();
        }
        ReduceBatchClasses(loss, active, columns);
    }
    __aicore__ inline void BroadcastBatchRows(const LocalTensor<float>& dst, const LocalTensor<float>& src)
    {
        // The original class-index buffer is dead after the prefix reduction.
        // Repeat the B-row pattern once across 64 lanes, then process complete
        // vector repeats instead of issuing C repeats with only B lanes live.
        Add(dst, src, result_.Get<float>(), uint64_t(BatchRows), static_cast<uint8_t>(64 / BatchRows),
            {1, 1, 1, BatchRows / 8, 0, 0});
        PipeBarrier<PIPE_V>();
    }
    __aicore__ inline void ReduceBatchClasses(const LocalTensor<float>& loss,
        const LocalTensor<float>& sums, uint32_t columns)
    {
        if constexpr ((BatchRows == 64 && !IsSameType<T, float>::value) || IsSameType<T, half>::value) {
            // Preserve FP16's established class accumulation order. Changing
            // this order can cross a narrowing midpoint after FP32 rounding.
            for (uint32_t label = 0; label < columns; ++label) {
                Add(loss, loss, sums[label * BatchRows], BatchRows);
                PipeBarrier<PIPE_V>();
            }
        } else {
            // Pairwise class reduction avoids a long serial FP32 sum before
            // the FP16/BF16 cast, and keeps odd unpaired classes live.
            for (uint32_t remaining = columns; remaining > 1; remaining = (remaining + 1) / 2) {
                const uint32_t half = (remaining + 1) / 2;
                Add(sums, sums, sums[half * BatchRows], (remaining - half) * BatchRows);
                PipeBarrier<PIPE_V>();
            }
            Adds(loss, sums, 0.0f, BatchRows);
            PipeBarrier<PIPE_V>();
        }
    }
    __aicore__ inline void AccumulateBatchPrefix(uint32_t columns, uint32_t prefix)
    {
        const uint32_t size = d_.tileElems;
        const uint64_t mask64 = BatchRows;
        constexpr uint16_t rowBlocks = BatchRows / 8;
        const uint8_t repeats = static_cast<uint8_t>(columns);
        const uint32_t bitStride = (size / 8 + 31) / 32 * 32;
        auto target = mask_.Get<float>();
        auto active = target[size];
        auto base = reduce_.Get<float>();
        auto temp = acc_.Get<float>();
        auto weight = temp[size];
        auto index = target_.Get<int32_t>();
        auto sums = x_.Get<float>();
        auto loss = result_.Get<float>();
        auto bits = raw_.Get<uint8_t>();
        // SoA score offset = clamped_label * BatchRows * 4 + row * 4.
        CreateVecIndex(index, int32_t(0), size);
        Muls(temp, base, -static_cast<float>(static_cast<int32_t>(BatchRows * 4)), size);
        PipeBarrier<PIPE_V>();
        Cast(weight, index, RoundMode::CAST_NONE, size);
        PipeBarrier<PIPE_V>();
        Muls(weight, weight, 4.0f, size);
        PipeBarrier<PIPE_V>();
        Add(temp, temp, weight, size);
        Maxs(weight, target, 0.0f, size);
        PipeBarrier<PIPE_V>();
        Mins(weight, weight, static_cast<float>(static_cast<int32_t>(columns - 1)), size);
        PipeBarrier<PIPE_V>();
        Muls(weight, weight, static_cast<float>(static_cast<int32_t>(BatchRows * 4)), size);
        PipeBarrier<PIPE_V>();
        Add(temp, temp, weight, size);
        PipeBarrier<PIPE_V>();
        Cast(index, temp, RoundMode::CAST_FLOOR, size);
        PipeBarrier<PIPE_V>();
        Gather(target, sums, target_.Get<uint32_t>(), 0, size);
        Adds(base, sums, 1.0f, size);
        PipeBarrier<PIPE_V>();
        // All original scores have now been consumed, so x_ holds pair sums.
        Duplicate(sums, 0.0f, size);
        CompareScalar(bits, counts_.Get<float>(), 0.0f, CMPMODE::EQ, size);
        PipeBarrier<PIPE_V>();
        for (uint32_t p = 0; p < prefix; ++p) {
            if constexpr (BatchRows == 64) {
                Sub(temp, base, target[p * BatchRows], mask64, repeats, {1, 1, 1, rowBlocks, rowBlocks, 0});
                Add(weight, active[p * BatchRows], loss, mask64, repeats, {1, 1, 1, rowBlocks, 0, 0});
            } else {
                BroadcastBatchRows(target_.Get<float>(), target[p * BatchRows]);
                BroadcastBatchRows(target_.Get<float>()[64], active[p * BatchRows]);
                Sub(temp, base, target_.Get<float>(), uint64_t(64), static_cast<uint8_t>(size / 64),
                    {1, 1, 1, 8, 8, 0});
                Add(weight, target_.Get<float>()[64], loss, uint64_t(64), static_cast<uint8_t>(size / 64),
                    {1, 1, 1, 8, 0, 0});
            }
            PipeBarrier<PIPE_V>();
            Maxs(temp, temp, 0.0f, size);
            CompareScalar(bits[bitStride], weight, 0.0f, CMPMODE::GT, size);
            PipeBarrier<PIPE_V>();
            Select(temp, bits, temp, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, size);
            PipeBarrier<PIPE_V>();
            Select(temp, bits[bitStride], temp, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, size);
            PipeBarrier<PIPE_V>();
            Add(sums, sums, temp, size);
            PipeBarrier<PIPE_V>();
        }
        ReduceBatchClasses(loss, sums, columns);
    }
    __aicore__ inline void ProcessSplitRow()
    {
        const uint64_t row = GetBlockIdx() / d_.lanesPerRow;
        const float loss = ProcessRow(row) * d_.inverseColumns;
        auto partials = partials_.Get<float>();
        Duplicate(partials, 0.0f, 8);
        Sync<HardEvent::V_S>();
        partials.SetValue(0, loss);
        Sync<HardEvent::S_MTE3>();
        CopyOut(partialGm_, GetBlockIdx() * 8, partials, 8);
        Sync<HardEvent::MTE3_S>();
        SyncAll();
        if (GetBlockIdx() != 0) { return; }
        CopyIn(partials, partialGm_, 0, d_.coreCount * 8);
        Sync<HardEvent::MTE2_S>();
        float total = 0.0f;
        for (uint64_t r = 0; r < d_.rows; ++r) {
            float value = 0.0f;
            for (uint32_t lane = 0; lane < d_.lanesPerRow; ++lane) {
                value += partials.GetValue((r * d_.lanesPerRow + lane) * 8);
            }
            if (d_.reduction == 0) { WriteLoss(r, value); }
            else { total += value; }
        }
        if (d_.reduction != 0) {
            WriteLoss(0, d_.reduction == 1 ? total * d_.inverseRows : total);
        }
    }
    __aicore__ inline uint64_t Min64(uint64_t a, uint64_t b) { return a < b ? a : b; }
    template <HardEvent event> __aicore__ inline void Sync()
    {
        const auto id = pipe_.FetchEventID(event);
        SetFlag<event>(id); WaitFlag<event>(id);
    }
    template <typename U> __aicore__ inline void CopyIn(const LocalTensor<U>& dst, const GlobalTensor<U>& src,
        uint64_t offset, uint32_t count)
    {
        if (count * sizeof(U) % 32 == 0 && offset % (32 / sizeof(U)) == 0) {
            DataCopy(dst, src[offset], count);
            return;
        }
        const DataCopyExtParams transfer{1, static_cast<uint32_t>(count * sizeof(U)), 0, 0, 0};
        DataCopyPad(dst, src[offset], transfer, DataCopyPadExtParams<U>{});
    }
    template <typename U> __aicore__ inline void CopyOut(const GlobalTensor<U>& dst, uint64_t offset,
        const LocalTensor<U>& src, uint32_t count)
    {
        if (count * sizeof(U) % 32 == 0 && offset % (32 / sizeof(U)) == 0) {
            DataCopy(dst[offset], src, count);
            return;
        }
        const DataCopyExtParams transfer{1, static_cast<uint32_t>(count * sizeof(U)), 0, 0, 0};
        DataCopyPad(dst[offset], src, transfer);
    }
    __aicore__ inline void LoadX(uint64_t offset, uint32_t count)
    {
        auto raw = raw_.Get<T>();
        auto x = x_.Get<float>();
        if constexpr (!Simple) {
            if (count % 64 != 0) { Duplicate(x, 0.0f, (count + 63) / 64 * 64); }
        }
        CopyIn(raw, xGm_, offset, count);
        Sync<HardEvent::MTE2_V>();
        if constexpr (IsSameType<T, float>::value) { Adds(x, raw, 0.0f, count); }
        else { Cast(x, raw, RoundMode::CAST_NONE, count); }
        Sync<HardEvent::V_S>();
    }
    __aicore__ inline float Sum(const LocalTensor<float>& src, uint32_t count)
    {
        auto result = result_.Get<float>();
        PipeBarrier<PIPE_V>();
        ReduceSum(result, src, reduce_.Get<float>(), count);
        Sync<HardEvent::V_S>();
        return result.GetValue(0);
    }
    __aicore__ inline void WriteLoss(uint64_t row, float value, bool divideColumns = false)
    {
        auto result = result_.Get<float>();
        auto output = output_.Get<T>();
        result.SetValue(0, value);
        if constexpr (IsSameType<T, float>::value) {
            // FP32 needs no conversion: send the scalar result directly.
            Sync<HardEvent::S_MTE3>();
            CopyOut(yGm_, row, result, 1);
        } else {
            Sync<HardEvent::S_V>();
            if constexpr (Simple) {
                if (divideColumns) {
                    // Preserve tie-to-even when a non-power-of-two divisor lands on a
                    // low-precision midpoint; reciprocal multiplication can cross it.
                    Duplicate(acc_.Get<float>(), static_cast<float>(static_cast<int32_t>(d_.columns)), 8);
                    PipeBarrier<PIPE_V>();
                    Div(result, result, acc_.Get<float>(), 1);
                    PipeBarrier<PIPE_V>();
                }
            }
            Cast(output, result, RoundMode::CAST_RINT, 1);
            Sync<HardEvent::V_MTE3>();
            CopyOut(yGm_, row, output, 1);
        }
        Sync<HardEvent::MTE3_S>();
    }

    // Integer class IDs are represented exactly for columns <= 2^24.
    // Sort one input target tile, then query the two equality bounds in parallel.
    __aicore__ inline void CountSortedLabels(uint32_t count, CMPMODE comparison)
    {
        const uint32_t size = d_.tileElems;
        const uint32_t align = (count + 63) / 64 * 64;
        auto bound = acc_.Get<float>();
        auto candidate = bound[size];
        auto gathered = reduce_.Get<float>();
        auto bits = raw_.Get<uint8_t>();
        const uint32_t maskOffset = (size / 8 + 31) / 32 * 32;
        Duplicate(bound, 0.0f, align);
        for (uint32_t step = size; step > 0; step /= 2) {
            Adds(candidate, bound, static_cast<float>(static_cast<int32_t>(step)), align);
            PipeBarrier<PIPE_V>();
            Mins(gathered, candidate, static_cast<float>(static_cast<int32_t>(size)), align);
            PipeBarrier<PIPE_V>();
            Adds(gathered, gathered, -1.0f, align);
            PipeBarrier<PIPE_V>();
            Muls(gathered, gathered, 4.0f, align);
            PipeBarrier<PIPE_V>();
            Cast(target_.Get<int32_t>(), gathered, RoundMode::CAST_FLOOR, align);
            PipeBarrier<PIPE_V>();
            Gather(gathered, base_.Get<float>(), target_.Get<uint32_t>(), 0, align);
            PipeBarrier<PIPE_V>();
            Compare(bits, gathered, x_.Get<float>(), comparison, align);
            CompareScalar(bits[maskOffset], candidate, static_cast<float>(static_cast<int32_t>(size)), CMPMODE::LE, align);
            PipeBarrier<PIPE_V>();
            And(raw_.Get<uint16_t>(), raw_.Get<uint16_t>(), raw_.Get<uint16_t>()[maskOffset / 2], align / 16);
            PipeBarrier<PIPE_V>();
            Select(bound, bits, candidate, bound, SELMODE::VSEL_TENSOR_TENSOR_MODE, align);
            PipeBarrier<PIPE_V>();
        }
    }
    __aicore__ inline void BuildSortedCounts(uint64_t row, uint64_t begin, uint32_t count)
    {
        const uint32_t size = d_.tileElems;
        auto values = acc_.Get<float>();
        auto candidate = values[size];
        auto target = target_.Get<int32_t>();
        auto counts = counts_.Get<int32_t>();
        auto bits = raw_.Get<uint8_t>();
        auto scratch = base_.Get<float>();
        Duplicate(counts, int32_t(0), size);
        PipeBarrier<PIPE_V>();
        for (uint64_t p = 0; p < d_.columns; p += size) {
            const uint32_t take = static_cast<uint32_t>(Min64(size, d_.columns - p));
            Sync<HardEvent::V_MTE2>();
            CopyIn(target, targetGm_, row * d_.columns + p, take);
            Sync<HardEvent::MTE2_V>();
            Duplicate(values, -1.0f, size);
            PipeBarrier<PIPE_V>();
            Cast(values, target, RoundMode::CAST_NONE, take);
            PipeBarrier<PIPE_V>();
            CreateVecIndex(target, int32_t(0), size);
            PipeBarrier<PIPE_V>();
            CompareScalar(bits, values, 0.0f, CMPMODE::LT, size);
            Cast(candidate, target, RoundMode::CAST_NONE, size);
            PipeBarrier<PIPE_V>();
            Select(candidate, bits, candidate, static_cast<float>(static_cast<int32_t>(take)),
                SELMODE::VSEL_TENSOR_SCALAR_MODE, size);
            PipeBarrier<PIPE_V>();
            ReduceMin(result_.Get<float>(), candidate, reduce_.Get<float>(), size, false);
            Sync<HardEvent::V_S>();
            const uint32_t prefix = static_cast<uint32_t>(static_cast<int32_t>(result_.Get<float>().GetValue(0)));
            if (prefix > 0) {
                Cast(candidate, target, RoundMode::CAST_NONE, size);
                PipeBarrier<PIPE_V>();
                CompareScalar(bits, candidate, static_cast<float>(static_cast<int32_t>(prefix)), CMPMODE::LT, size);
                PipeBarrier<PIPE_V>();
                Select(values, bits, values, -1.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, size);
                PipeBarrier<PIPE_V>();
                Sort<float, true>(mask_.Get<float>(), values, target_.Get<uint32_t>(), scratch, size / 32);
                PipeBarrier<PIPE_V>();
                Extract(base_.Get<float>(), acc_.Get<uint32_t>(), mask_.Get<float>(), size / 32);
                CreateVecIndex(target, static_cast<int32_t>(begin), size);
                PipeBarrier<PIPE_V>();
                Cast(x_.Get<float>(), target, RoundMode::CAST_NONE, size);
                PipeBarrier<PIPE_V>();
                CountSortedLabels(count, CMPMODE::GE);
                // H(c)-H(c+1) gives the exact multiplicity. Adjacent class
                // queries share the same integer boundary; only H(end) needs
                // a separate scalar search of the already sorted UB values.
                Sync<HardEvent::V_S>();
                uint32_t lo = 0;
                uint32_t hi = size;
                const float endClass = static_cast<float>(static_cast<int32_t>(begin + count));
                while (lo < hi) {
                    const uint32_t mid = lo + (hi - lo) / 2;
                    if (base_.Get<float>().GetValue(mid) >= endClass) { lo = mid + 1; }
                    else { hi = mid; }
                }
                Sync<HardEvent::S_V>();
                CreateVecIndex(target, int32_t(1), size);
                PipeBarrier<PIPE_V>();
                Cast(candidate, target, RoundMode::CAST_NONE, size);
                PipeBarrier<PIPE_V>();
                Mins(candidate, candidate, static_cast<float>(static_cast<int32_t>(count - 1)), size);
                PipeBarrier<PIPE_V>();
                Muls(candidate, candidate, 4.0f, size);
                PipeBarrier<PIPE_V>();
                Cast(target, candidate, RoundMode::CAST_FLOOR, size);
                PipeBarrier<PIPE_V>();
                Gather(candidate, values, target_.Get<uint32_t>(), 0, size);
                Sync<HardEvent::V_S>();
                candidate.SetValue(count - 1, static_cast<float>(static_cast<int32_t>(lo)));
                Sync<HardEvent::S_V>();
                Sub(values, values, candidate, count);
                PipeBarrier<PIPE_V>();
                Cast(reduce_.Get<int32_t>(), values, RoundMode::CAST_RINT, (count + 63) / 64 * 64);
                PipeBarrier<PIPE_V>();
                Add(counts, counts, reduce_.Get<int32_t>(), count);
                PipeBarrier<PIPE_V>();
            }
            if (prefix < take) { break; }
        }
        if (d_.columns <= size) {
            Cast(values, counts, RoundMode::CAST_NONE, size);
            PipeBarrier<PIPE_V>();
            CompareScalar(bits, values, 0.0f, CMPMODE::GT, size);
            Duplicate(values, 1.0f, size);
            PipeBarrier<PIPE_V>();
            Select(values, bits, values, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, size);
            uniqueCount_ = static_cast<uint32_t>(static_cast<int32_t>(Sum(values, count)));
        }
        if (d_.columns > d_.tileElems || d_.lanesPerRow == 1 || GetBlockIdx() % d_.lanesPerRow == 0) {
            Sync<HardEvent::V_MTE3>();
            CopyOut(countsGm_, row * d_.columns + begin, counts, count);
            Sync<HardEvent::MTE3_S>();
        }
    }

    __aicore__ inline void BuildResidentCounts(uint64_t row, uint32_t count)
    {
        auto counts = counts_.Get<int32_t>();
        auto target = target_.Get<int32_t>();
        Duplicate(counts, int32_t(0), d_.tileElems);
        CopyIn(target, targetGm_, row * d_.columns, count);
        Sync<HardEvent::MTE2_S>();
        Sync<HardEvent::V_S>();
        uniqueCount_ = 0;
        const uint32_t limit = count < 8 ? count : 8;
        uint32_t i = 0;
        for (; i < limit; ++i) {
            const int32_t label = target.GetValue(i);
            if (label < 0) { break; }
            if (static_cast<uint32_t>(label) >= count) { continue; }
            const int32_t previous = counts.GetValue(label);
            if (previous == 0) { target.SetValue(uniqueCount_++, label); }
            counts.SetValue(label, previous + 1);
        }
        if (i == 8 && count > 8 && target.GetValue(8) >= 0) {
            // A short prefix stays scalar; longer prefixes use a bounded vector probe.
            // The compacted first eight positions remain nonnegative.
            auto values = acc_.Get<float>();
            auto positions = values[d_.tileElems];
            auto bits = raw_.Get<uint8_t>();
            Sync<HardEvent::S_V>();
            Cast(values, target, RoundMode::CAST_NONE, 128);
            CreateVecIndex(mask_.Get<int32_t>(), int32_t(0), 128);
            PipeBarrier<PIPE_V>();
            Cast(positions, mask_.Get<int32_t>(), RoundMode::CAST_NONE, 128);
            CompareScalar(bits, values, 0.0f, CMPMODE::LT, 128);
            PipeBarrier<PIPE_V>();
            Select(positions, bits, positions, 65.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, 128);
            PipeBarrier<PIPE_V>();
            ReduceMin(result_.Get<float>(), positions, reduce_.Get<float>(), 128, false);
            Sync<HardEvent::V_S>();
            const uint32_t prefix = static_cast<uint32_t>(static_cast<int32_t>(result_.Get<float>().GetValue(0)));
            if (prefix >= 65) {
                denseCounts_ = true;
                BuildSortedCounts(row, 0, count);
                return;
            }
            for (; i < prefix; ++i) {
                const int32_t label = target.GetValue(i);
                if (static_cast<uint32_t>(label) >= count) { continue; }
                const int32_t previous = counts.GetValue(label);
                if (previous == 0) { target.SetValue(uniqueCount_++, label); }
                counts.SetValue(label, previous + 1);
            }
        }
        if (d_.lanesPerRow == 1 || GetBlockIdx() % d_.lanesPerRow == 0) {
            Sync<HardEvent::S_MTE3>();
            CopyOut(countsGm_, row * d_.columns, counts, count);
            Sync<HardEvent::MTE3_S>();
        }
    }
    __aicore__ inline void BuildCounts(uint64_t row, uint64_t begin, uint32_t count)
    {
        auto counts = counts_.Get<int32_t>();
        auto target = target_.Get<int32_t>();
        denseCounts_ = false;
        if constexpr (!Simple) {
        if (d_.columns <= d_.tileElems) {
            BuildResidentCounts(row, count);
            return;
        }
        if (d_.columns > d_.tileElems && d_.columns <= 16777216) {
            CopyIn(target, targetGm_, row * d_.columns, 65);
            Sync<HardEvent::MTE2_S>();
            firstLabel_ = target.GetValue(0);
            uint32_t prefix = 0;
            while (prefix < 65 && target.GetValue(prefix) >= 0) { ++prefix; }
            if (prefix == 65) {
                denseCounts_ = true;
                BuildSortedCounts(row, begin, count);
                return;
            }
        }
        }
        Duplicate(counts, int32_t(0), d_.tileElems);
        Sync<HardEvent::V_S>();
        uniqueCount_ = 0;
        bool stopped = false;
        for (uint64_t p = 0; p < d_.columns && !stopped; p += d_.tileElems) {
            const uint32_t take = static_cast<uint32_t>(Min64(d_.tileElems, d_.columns - p));
            CopyIn(target, targetGm_, row * d_.columns + p, take);
            Sync<HardEvent::MTE2_S>();
            for (uint32_t i = 0; i < take; ++i) {
                const int32_t label = target.GetValue(i);
                if (p == 0 && i == 0) { firstLabel_ = label; }
                if (label < 0) { stopped = true; break; }
                if (static_cast<uint64_t>(label) >= begin && static_cast<uint64_t>(label) - begin < count) {
                    const uint32_t index = static_cast<uint32_t>(label - begin);
                    const int32_t previous = counts.GetValue(index);
                    if (d_.columns <= d_.tileElems && previous == 0) {
                        // Compact into the already-consumed prefix, never overwriting an unread label.
                        target.SetValue(uniqueCount_++, label);
                    }
                    counts.SetValue(index, previous + 1);
                }
            }
        }
        if (d_.columns > d_.tileElems || d_.lanesPerRow == 1 || GetBlockIdx() % d_.lanesPerRow == 0) {
            Sync<HardEvent::S_MTE3>();
            CopyOut(countsGm_, row * d_.columns + begin, counts, count);
            Sync<HardEvent::MTE3_S>();
        }
    }
    __aicore__ inline void PrepareNonTargets(uint64_t offset, uint32_t count)
    {
        auto counts = counts_.Get<int32_t>();
        auto mask = acc_.Get<float>()[d_.tileElems];
        auto base = base_.Get<float>();
        LoadX(offset, count);
        Adds(base, x_.Get<float>(), 1.0f, count);
        // FP32 CompareScalar's count overload operates on complete 256-byte repeats.
        const uint32_t compareCount = (count + 63) / 64 * 64;
        Cast(mask, counts, RoundMode::CAST_NONE, compareCount);
        PipeBarrier<PIPE_V>();
        // The reduction scratch holds packed membership bits until all pairs have consumed them.
        CompareScalar(reduce_.Get<uint8_t>(), mask, 0.0f, CMPMODE::EQ, compareCount);
        Duplicate(acc_.Get<float>(), 0.0f, count);
        Sync<HardEvent::V_S>();
    }
    __aicore__ inline void AccumulateTargets(uint32_t targetCount, uint32_t count)
    {
        auto counts = counts_.Get<int32_t>();
        auto x = x_.Get<float>();
        auto temp = acc_.Get<float>()[d_.tileElems];
        auto acc = acc_.Get<float>();
        const bool resident = d_.columns <= d_.tileElems;
        const bool compact = resident && !denseCounts_;
        const uint32_t end = compact ? uniqueCount_ : targetCount;
        const uint32_t first = resident ? GetBlockIdx() % d_.lanesPerRow : 0;
        const uint32_t step = resident ? d_.lanesPerRow : 1;
        for (uint32_t index = first; index < end; index += step) {
            const uint32_t label = compact ? static_cast<uint32_t>(target_.Get<int32_t>().GetValue(index)) : index;
            const int32_t weight = counts.GetValue(label);
            if (weight == 0) { continue; }
            const float score = x.GetValue(label);
            Adds(temp, base_.Get<float>(), -score, count);
            PipeBarrier<PIPE_V>();
            Maxs(temp, temp, 0.0f, count);
            PipeBarrier<PIPE_V>();
            // Select also clears excluded NaN/Inf lanes; multiplication by zero cannot do that.
            Select(temp, reduce_.Get<uint8_t>(), temp, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, count);
            PipeBarrier<PIPE_V>();
            Muls(temp, temp, static_cast<float>(weight), count);
            PipeBarrier<PIPE_V>();
            Add(acc, acc, temp, count);
            PipeBarrier<PIPE_V>();
        }
    }
    __aicore__ inline int32_t CacheSparseScores(uint64_t row)
    {
        constexpr uint32_t limit = 64;
        auto target = target_.Get<int32_t>();
        const uint64_t offset = row * d_.columns;
        CopyIn(target, targetGm_, offset, limit + 1);
        Sync<HardEvent::MTE2_S>();
        uint32_t prefix = 0;
        while (prefix <= limit && target.GetValue(prefix) >= 0) { ++prefix; }
        if (prefix > limit) { return -1; }
        auto scores = mask_.Get<float>();
        uint32_t size = 0;
        for (uint32_t i = 0; i < prefix; ++i) {
            const int32_t label = target.GetValue(i);
            if (static_cast<uint64_t>(label) >= d_.columns) { continue; }
            LoadX(offset + static_cast<uint32_t>(label), 1);
            scores.SetValue(size++, x_.Get<float>().GetValue(0));
        }
        return static_cast<int32_t>(size);
    }
    __aicore__ inline void AccumulateCached(uint32_t labels, uint32_t count)
    {
        auto temp = acc_.Get<float>()[d_.tileElems];
        auto acc = acc_.Get<float>();
        auto base = base_.Get<float>();
        auto scores = mask_.Get<float>();
        for (uint32_t label = 0; label < labels; ++label) {
            Adds(temp, base, -scores.GetValue(label), count);
            PipeBarrier<PIPE_V>();
            Maxs(temp, temp, 0.0f, count);
            PipeBarrier<PIPE_V>();
            Select(temp, reduce_.Get<uint8_t>(), temp, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, count);
            PipeBarrier<PIPE_V>();
            Add(acc, acc, temp, count);
            PipeBarrier<PIPE_V>();
        }
    }
    __aicore__ inline bool BoundedScores(uint32_t count)
    {
        auto scratch = acc_.Get<float>();
        Abs(scratch, x_.Get<float>(), count);
        PipeBarrier<PIPE_V>();
        ReduceMax(result_.Get<float>(), scratch, reduce_.Get<float>(), count, false);
        Sync<HardEvent::V_S>();
        const float bound = result_.Get<float>().GetValue(0);
        return bound >= 0.0f && bound < 10000.0f;
    }
    // S is descending (x_other+1). P[k-1] = sum(t*(S[t-1]-S[t]), t=1..k-1).
    // All prefix terms are nonnegative, avoiding cancellation in near-zero losses.
    // Buffers reused after Sort: base=S, mask=P, acc={indices,candidate}, target=offsets.
    __aicore__ inline uint32_t PrepareSorted(uint32_t count)
    {
        const uint32_t size = d_.tileElems;
        auto values = acc_.Get<float>();
        auto candidate = values[size];
        auto sorted = mask_.Get<float>();
        auto scratch = base_.Get<float>();
        auto offsets = target_.Get<int32_t>();
        auto bits = raw_.Get<uint8_t>();
        Sync<HardEvent::S_V>();
        Cast(values, counts_.Get<int32_t>(), RoundMode::CAST_NONE, size);
        PipeBarrier<PIPE_V>();
        CompareScalar(bits, values, 0.0f, CMPMODE::EQ, size);
        Duplicate(values, 1.0f, size);
        PipeBarrier<PIPE_V>();
        Select(values, bits, values, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, size);
        const uint32_t others = static_cast<uint32_t>(static_cast<int32_t>(Sum(values, count)));
        if (others == 0) { return 0; }
        Duplicate(values, -3.402823466e+38f, size);
        PipeBarrier<PIPE_V>();
        Adds(values, x_.Get<float>(), 1.0f, count);
        PipeBarrier<PIPE_V>();
        Select(values, bits, values, -3.402823466e+38f, SELMODE::VSEL_TENSOR_SCALAR_MODE, size);
        CreateVecIndex(offsets, int32_t(0), size);
        PipeBarrier<PIPE_V>();
        // dav_c220 Concat aliases the plain value tensor; Sort32 accepts it directly.
        Sort<float, true>(sorted, values, target_.Get<uint32_t>(), scratch, size / 32);
        PipeBarrier<PIPE_V>();
        Extract(scratch, acc_.Get<uint32_t>(), sorted, size / 32);
        PipeBarrier<PIPE_V>();
        // Proposal storage is no longer live. Reuse it for the prefix array.
        CreateVecIndex(offsets, int32_t(0), size);
        PipeBarrier<PIPE_V>();
        Cast(values, offsets, RoundMode::CAST_NONE, size);
        PipeBarrier<PIPE_V>();
        CompareScalar(bits, values, static_cast<float>(static_cast<int32_t>(others)), CMPMODE::LT, size);
        PipeBarrier<PIPE_V>();
        Adds(candidate, values, -1.0f, size);
        PipeBarrier<PIPE_V>();
        Maxs(candidate, candidate, 0.0f, size);
        PipeBarrier<PIPE_V>();
        Muls(candidate, candidate, 4.0f, size);
        PipeBarrier<PIPE_V>();
        Cast(offsets, candidate, RoundMode::CAST_FLOOR, size);
        PipeBarrier<PIPE_V>();
        Gather(reduce_.Get<float>(), scratch, target_.Get<uint32_t>(), 0, size);
        PipeBarrier<PIPE_V>();
        Sub(candidate, reduce_.Get<float>(), scratch, size);
        PipeBarrier<PIPE_V>();
        Select(candidate, bits, candidate, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, size);
        PipeBarrier<PIPE_V>();
        Mul(sorted, candidate, values, size);
        PipeBarrier<PIPE_V>();
        for (uint32_t step = 1; step < size; step *= 2) {
            Adds(candidate, values, -static_cast<float>(static_cast<int32_t>(step)), size);
            PipeBarrier<PIPE_V>();
            Maxs(candidate, candidate, 0.0f, size);
            PipeBarrier<PIPE_V>();
            Muls(candidate, candidate, 4.0f, size);
            PipeBarrier<PIPE_V>();
            Cast(offsets, candidate, RoundMode::CAST_FLOOR, size);
            PipeBarrier<PIPE_V>();
            Gather(reduce_.Get<float>(), sorted, target_.Get<uint32_t>(), 0, size);
            CompareScalar(bits, values, static_cast<float>(static_cast<int32_t>(step)), CMPMODE::GE, size);
            PipeBarrier<PIPE_V>();
            Select(reduce_.Get<float>(), bits, reduce_.Get<float>(), 0.0f,
                SELMODE::VSEL_TENSOR_SCALAR_MODE, size);
            PipeBarrier<PIPE_V>();
            Add(sorted, sorted, reduce_.Get<float>(), size);
            PipeBarrier<PIPE_V>();
        }
        // raw_ holds packed vector masks until the prefix scan is complete.
        // The next LoadX may overwrite raw_ via MTE2; close this reuse edge here.
        Sync<HardEvent::V_MTE2>();
        return others;
    }
    __aicore__ inline float QuerySorted(uint32_t count, uint32_t start, uint32_t others)
    {
        const uint32_t size = d_.tileElems;
        const uint32_t align = (count + 63) / 64 * 64;
        auto scores = x_.Get<float>()[start];
        auto weights = counts_.Get<int32_t>()[start];
        auto bound = acc_.Get<float>();
        auto candidate = bound[size];
        auto offsets = target_.Get<int32_t>();
        auto gathered = reduce_.Get<float>();
        auto bits = raw_.Get<uint8_t>();
        Sync<HardEvent::V_S>();
        const float last = base_.Get<float>().GetValue(size - 1);
        Duplicate(bound, 0.0f, align);
        // A power-of-two search covers counts [0,size-1] without clamping.
        // The final comparison handles the single remaining all-greater outcome.
        for (uint32_t step = size / 2; step > 0; step /= 2) {
            Adds(candidate, bound, static_cast<float>(static_cast<int32_t>(step)), align);
            PipeBarrier<PIPE_V>();
            Adds(gathered, candidate, -1.0f, align);
            PipeBarrier<PIPE_V>();
            Muls(gathered, gathered, 4.0f, align);
            PipeBarrier<PIPE_V>();
            Cast(offsets, gathered, RoundMode::CAST_FLOOR, align);
            PipeBarrier<PIPE_V>();
            Gather(gathered, base_.Get<float>(), target_.Get<uint32_t>(), 0, align);
            PipeBarrier<PIPE_V>();
            Compare(bits, gathered, scores, CMPMODE::GT, align);
            PipeBarrier<PIPE_V>();
            Select(bound, bits, candidate, bound, SELMODE::VSEL_TENSOR_TENSOR_MODE, align);
            PipeBarrier<PIPE_V>();
        }
        CompareScalar(bits, scores, last, CMPMODE::LT, align);
        Duplicate(candidate, static_cast<float>(static_cast<int32_t>(size)), align);
        PipeBarrier<PIPE_V>();
        Select(bound, bits, candidate, bound, SELMODE::VSEL_TENSOR_TENSOR_MODE, align);
        PipeBarrier<PIPE_V>();
        Mins(bound, bound, static_cast<float>(static_cast<int32_t>(others)), align);
        PipeBarrier<PIPE_V>();
        Adds(candidate, bound, -1.0f, align);
        PipeBarrier<PIPE_V>();
        Maxs(candidate, candidate, 0.0f, align);
        PipeBarrier<PIPE_V>();
        Muls(candidate, candidate, 4.0f, align);
        PipeBarrier<PIPE_V>();
        Cast(offsets, candidate, RoundMode::CAST_FLOOR, align);
        PipeBarrier<PIPE_V>();
        Gather(candidate, base_.Get<float>(), target_.Get<uint32_t>(), 0, align);
        PipeBarrier<PIPE_V>();
        Sub(candidate, candidate, scores, align);
        PipeBarrier<PIPE_V>();
        Mul(candidate, candidate, bound, align);
        Gather(gathered, mask_.Get<float>(), target_.Get<uint32_t>(), 0, align);
        PipeBarrier<PIPE_V>();
        Add(candidate, gathered, candidate, align);
        PipeBarrier<PIPE_V>();
        Maxs(candidate, candidate, 0.0f, align);
        CompareScalar(bits, bound, 0.0f, CMPMODE::GT, align);
        PipeBarrier<PIPE_V>();
        Select(candidate, bits, candidate, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, align);
        Cast(bound, weights, RoundMode::CAST_NONE, align);
        PipeBarrier<PIPE_V>();
        Mul(candidate, candidate, bound, align);
        return Sum(candidate, count);
    }
    __aicore__ inline void ReadCounts(uint64_t offset, uint32_t count)
    {
        if (count != d_.tileElems) {
            Duplicate(counts_.Get<int32_t>(), int32_t(0), d_.tileElems);
            Sync<HardEvent::V_MTE2>();
        }
        CopyIn(counts_.Get<int32_t>(), countsGm_, offset, count);
    }
    __aicore__ inline float LegacyTile(uint64_t offset, uint64_t begin, uint32_t count)
    {
        ReadCounts(offset + begin, count);
        Sync<HardEvent::MTE2_V>();
        PrepareNonTargets(offset + begin, count);
        for (uint64_t labels = 0; labels < d_.columns; labels += d_.tileElems) {
            const uint32_t take = static_cast<uint32_t>(Min64(d_.tileElems, d_.columns - labels));
            ReadCounts(offset + labels, take);
            LoadX(offset + labels, take);
            AccumulateTargets(take, count);
            Sync<HardEvent::V_MTE2>();
        }
        return Sum(acc_.Get<float>(), count);
    }

    __aicore__ inline float ProcessRow(uint64_t row)
    {
        if (d_.columns == 0) { return 0.0f; }
        const uint64_t offset = row * d_.columns;
        if constexpr (Simple) {
            const uint32_t count = static_cast<uint32_t>(d_.columns);
            BuildCounts(row, 0, count);
            if (uniqueCount_ == 0 || uniqueCount_ == count) { return 0.0f; }
            PrepareNonTargets(offset, count);
            AccumulateTargets(count, count);
            return Sum(acc_.Get<float>(), count);
        } else {
        if (d_.columns <= d_.tileElems) {
            const uint32_t count = static_cast<uint32_t>(d_.columns);
            BuildCounts(row, 0, count);
            if (uniqueCount_ == 0 || uniqueCount_ == count) { return 0.0f; }
            if (count >= 256 && uniqueCount_ >= 32) {
                LoadX(offset, count);
                if (BoundedScores(count)) {
                    const uint32_t others = PrepareSorted(count);
                    const uint32_t perLane = ((count + d_.lanesPerRow - 1) / d_.lanesPerRow + 63) / 64 * 64;
                    const uint32_t start = (GetBlockIdx() % d_.lanesPerRow) * perLane;
                    if (start >= count) { return 0.0f; }
                    return QuerySorted(static_cast<uint32_t>(Min64(perLane, count - start)), start, others);
                }
            }
            PrepareNonTargets(offset, count);
            AccumulateTargets(count, count);
            return Sum(acc_.Get<float>(), count);
        }
        const uint32_t lane = GetBlockIdx() % d_.lanesPerRow;
        const uint64_t stride = uint64_t(d_.tileElems) * d_.lanesPerRow;
        const uint64_t firstTile = uint64_t(lane) * d_.tileElems;
        if (d_.lanesPerRow > 1) {
            for (uint64_t begin = firstTile; begin < d_.columns; begin += stride) {
                BuildCounts(row, begin, static_cast<uint32_t>(Min64(d_.tileElems, d_.columns - begin)));
            }
            // All rows and lanes arrive before any row-dependent cache/fallback branch.
            SyncAll();
        }
        // Cache a short terminated prefix once, independently of the class count.
        const int32_t cached = CacheSparseScores(row);
        if (cached >= 0) {
            float loss = 0.0f;
            for (uint64_t begin = firstTile; begin < d_.columns; begin += stride) {
                const uint32_t count = static_cast<uint32_t>(Min64(d_.tileElems, d_.columns - begin));
                if (d_.lanesPerRow == 1) { BuildCounts(row, begin, count); }
                if (cached == 0) { continue; }
                if (d_.lanesPerRow > 1) { ReadCounts(offset + begin, count); }
                PrepareNonTargets(offset + begin, count);
                AccumulateCached(static_cast<uint32_t>(cached), count);
                loss += Sum(acc_.Get<float>(), count);
            }
            return loss;
        }
        // Dense tiled path: sort each owned non-target tile and batch all target queries.
        if (d_.lanesPerRow == 1) {
            for (uint64_t begin = 0; begin < d_.columns; begin += d_.tileElems) {
                BuildCounts(row, begin, static_cast<uint32_t>(Min64(d_.tileElems, d_.columns - begin)));
            }
        }
        float loss = 0.0f;
        for (uint64_t begin = firstTile; begin < d_.columns; begin += stride) {
            const uint32_t count = static_cast<uint32_t>(Min64(d_.tileElems, d_.columns - begin));
            ReadCounts(offset + begin, count);
            LoadX(offset + begin, count);
            if (!BoundedScores(count)) {
                loss += LegacyTile(offset, begin, count);
                continue;
            }
            const uint32_t others = PrepareSorted(count);
            if (others == 0) { continue; }
            float value = 0.0f;
            bool valid = true;
            for (uint64_t labels = 0; labels < d_.columns; labels += d_.tileElems) {
                const uint32_t take = static_cast<uint32_t>(Min64(d_.tileElems, d_.columns - labels));
                ReadCounts(offset + labels, take);
                LoadX(offset + labels, take);
                if (!BoundedScores(take)) { valid = false; break; }
                value += QuerySorted(take, 0, others);
            }
            loss += valid ? value : LegacyTile(offset, begin, count);
        }
        return loss;
        }
    }
    TPipe pipe_;
    uint32_t uniqueCount_ = 0;
    int32_t firstLabel_ = -1;
    bool denseCounts_ = false;
    MultilabelMarginLossTilingData d_;
    GlobalTensor<T> xGm_, yGm_;
    GlobalTensor<int32_t> targetGm_, countsGm_;
    GlobalTensor<float> partialGm_;
    TBuf<TPosition::VECCALC> raw_, target_, counts_, x_, base_, mask_, acc_, reduce_;
    TBuf<TPosition::VECCALC> result_, output_, partials_;
};
}  // namespace NsMultilabelMarginLoss
#endif
