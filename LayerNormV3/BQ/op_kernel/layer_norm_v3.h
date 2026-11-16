#ifndef LAYERNORMV3_KERNEL_H
#define LAYERNORMV3_KERNEL_H

#include <cfloat>
#include <type_traits>
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "layer_norm_v3_tiling_data.h"

namespace LnV3 {
using namespace AscendC;

template <typename X, typename Affine, bool Fixed48 = false, uint32_t FixedBatch = 32, bool SharedBatch = false>
class Kernel {
    static constexpr uint32_t kBatchRows = Fixed48 ? FixedBatch : LnV3::kShortBatchRows;
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR y, GM_ADDR mean, GM_ADDR rstd,
        const LayerNormV3TilingData& data, TPipe& pipe)
    {
        tiling_ = &data;
        firstRow_ = static_cast<uint64_t>(GetBlockIdx()) * data.rowsPerCore;
        if (firstRow_ >= data.rows) {
            return;
        }
        endRow_ = firstRow_ + Min(data.rows - firstRow_, data.rowsPerCore);
        writeMean_ = mean != nullptr;
        writeRstd_ = rstd != nullptr;
        if (writeMean_) {
            mean_.SetGlobalBuffer(reinterpret_cast<__gm__ X*>(mean), data.rows);
        }
        if (writeRstd_) {
            rstd_.SetGlobalBuffer(reinterpret_cast<__gm__ X*>(rstd), data.rows);
        }
        if (data.columns != 0) {
            const uint64_t elements = data.rows * data.columns;
            x_.SetGlobalBuffer(reinterpret_cast<__gm__ X*>(x), elements);
            y_.SetGlobalBuffer(reinterpret_cast<__gm__ X*>(y), elements);
            gamma_.SetGlobalBuffer(reinterpret_cast<__gm__ Affine*>(gamma), data.affineElems);
            beta_.SetGlobalBuffer(reinterpret_cast<__gm__ Affine*>(beta), data.affineElems);
            invColumns_ = data.inverseColumns;
        }
        if constexpr (SharedBatch) {
            InitShortBatch(pipe);
            return;
        }
        if constexpr (Fixed48) {
            shortRowStride_ = 48;
            pipe.InitBuffer(input_, 1, (FixedBatch * 48 + 96) * sizeof(float));
            pipe.InitBuffer(output_, 1, (FixedBatch * 48 + 2 * FixedBatch) * sizeof(float));
            pipe.InitBuffer(work_, FixedBatch * 48 * sizeof(float));
            pipe.InitBuffer(statBatch_, 2 * FixedBatch * sizeof(float));
            pipe.InitBuffer(reduceWork_, FixedBatch * kBlockBytes);
            pipe.InitBuffer(reduceResult_, FixedBatch * sizeof(float));
            pipe.InitBuffer(shortScratch_, FixedBatch * sizeof(float));
            return;
        }
        if (data.shortBatchRows != 0) {
            InitShortBatch(pipe);
            return;
        }

        if (writeMean_ || writeRstd_) {
            pipe.InitBuffer(statBatch_, 2 * kStatsBatchRows * sizeof(float));
        }
        const uint32_t outputBytes = data.tileElems * sizeof(X);
        const uint32_t statBytes = kStatsBatchRows * sizeof(X);
        pipe.InitBuffer(output_, 1, outputBytes > statBytes ? outputBytes : statBytes);
        if (data.columns == 0) {
            return;
        }
        constexpr uint32_t inputElemBytes = sizeof(X) > sizeof(Affine) ? sizeof(X) : sizeof(Affine);
        const uint32_t floatBytes = data.tileElems * sizeof(float);
        pipe.InitBuffer(input_, 1, data.tileElems * inputElemBytes);
        pipe.InitBuffer(values_, floatBytes);
        pipe.InitBuffer(work_, floatBytes);
        constexpr uint32_t kReduceAlign = kFloatRepeat * kFloatBlockElems;
        const uint32_t reduceBytes = (data.tileElems + kReduceAlign - 1) / kReduceAlign * kBlockBytes;
        pipe.InitBuffer(reduceWork_, reduceBytes);
        pipe.InitBuffer(reduceResult_, kBlockBytes);
        if constexpr (!std::is_same_v<Affine, float>) {
            if (writeMean_ || writeRstd_) {
                pipe.InitBuffer(narrowStat_, kBlockBytes);
            }
        }
        if (data.cacheAffine != 0) {
            const auto span = static_cast<uint32_t>(data.affineSpan);
            const uint32_t cacheBytes = (span + kFloatBlockElems - 1) / kFloatBlockElems * kBlockBytes;
            pipe.InitBuffer(gammaCache_, cacheBytes);
            pipe.InitBuffer(betaCache_, cacheBytes);
        }
    }

    __aicore__ inline void Process()
    {
        if (firstRow_ >= endRow_) {
            return;
        }
        if constexpr (SharedBatch) {
            ProcessShortBatches();
            return;
        }
        if constexpr (Fixed48) {
            for (uint64_t first = firstRow_; first < endRow_;) {
                const auto rows = static_cast<uint32_t>(Min(endRow_ - first, FixedBatch));
                if (rows == FixedBatch) {
                    ProcessShortBatch<FixedBatch, 48>(first, rows, 48);
                } else {
                    ProcessShortBatch<0, 48>(first, rows, 48);
                }
                first += rows;
            }
            return;
        }
        if (tiling_->shortBatchRows != 0) {
            ProcessShortBatches();
            return;
        }
        if (tiling_->columns == 0 && !writeMean_ && !writeRstd_) {
            return;
        }
        if (tiling_->affineElems == 1 && tiling_->columns != 0) {
            auto work = work_.Get<float>();
            LoadAffine(work, gamma_, 0, 1);
            scalarGamma_ = ReadScalar(work);
            LoadAffine(work, beta_, 0, 1);
            scalarBeta_ = ReadScalar(work);
        } else if (tiling_->cacheAffine != 0) {
            const auto count = static_cast<uint32_t>(tiling_->affineSpan);
            LoadAffine(gammaCache_.Get<float>(), gamma_, 0, count);
            LoadAffine(betaCache_.Get<float>(), beta_, 0, count);
        }

        for (uint64_t first = firstRow_; first < endRow_;) {
            const auto count = static_cast<uint32_t>(Min(endRow_ - first, kStatsBatchRows));
            for (uint32_t i = 0; i < count; ++i) {
                const RowStats stats = ProcessRow(first + i);
                if (writeMean_) {
                    statBatch_.Get<float>().SetValue(i, stats.mean);
                }
                if (writeRstd_) {
                    statBatch_.Get<float>().SetValue(kStatsBatchRows + i, stats.rstd);
                }
            }
            if (writeMean_ || writeRstd_) {
                StoreStats(first, count);
            }
            first += count;
        }
    }

private:
    struct RowStats {
        float mean;
        float rstd;
    };

    __aicore__ inline static uint64_t Min(uint64_t lhs, uint64_t rhs)
    {
        return lhs < rhs ? lhs : rhs;
    }

    __aicore__ inline void InitShortBatch(TPipe& pipe)
    {
        constexpr uint32_t blockElems = kBlockBytes / sizeof(X);
        const auto columns = static_cast<uint32_t>(tiling_->columns);
        shortRowStride_ = (columns + blockElems - 1) / blockElems * blockElems;
        const uint32_t elems = shortRowStride_ * tiling_->shortBatchRows;
        const uint32_t rawBytes = elems * sizeof(X);
        const uint32_t floatBytes = elems * sizeof(float);
        const uint32_t affineBytes = (columns + kFloatBlockElems - 1) / kFloatBlockElems * kBlockBytes;
        // FP32 width 48 packs affine inputs and statistics into the queue epochs.
        const bool fused48 = std::is_same_v<X, float> && columns == 48;
        pipe.InitBuffer(input_, 1, rawBytes + (fused48 ? 2 * 48 * sizeof(float) : 0));
        pipe.InitBuffer(output_, 1, rawBytes + (fused48 ? 2 * kBatchRows * sizeof(float) : 0));
        if constexpr (!std::is_same_v<X, float>) {
            pipe.InitBuffer(values_, floatBytes);
        }
        pipe.InitBuffer(work_, floatBytes);
        pipe.InitBuffer(statBatch_, 2 * kBatchRows * sizeof(float));
        pipe.InitBuffer(reduceWork_, kBatchRows * kBlockBytes);
        pipe.InitBuffer(reduceResult_, kBatchRows * sizeof(float));
        pipe.InitBuffer(shortScratch_, kBatchRows * sizeof(float));
        pipe.InitBuffer(gammaCache_, affineBytes);
        pipe.InitBuffer(betaCache_, affineBytes);
        if constexpr (std::is_same_v<X, bfloat16_t>) {
            if (tiling_->shortTranspose != 0) {
                const uint32_t packedRows = (tiling_->shortBatchRows + kFloatBlockElems - 1) /
                    kFloatBlockElems * kFloatBlockElems;
                const uint32_t packedBytes = packedRows * columns * sizeof(float);
                pipe.InitBuffer(packedOffsets_, packedBytes);
                pipe.InitBuffer(packedValues_, packedBytes);
            }
        }
    }

    template <HardEvent event>
    __aicore__ inline void Sync()
    {
        const auto id = GetTPipePtr()->FetchEventID(event);
        SetFlag<event>(id);
        WaitFlag<event>(id);
    }

    template <typename T>
    __aicore__ inline static void CopyIn(const LocalTensor<T>& dst, const GlobalTensor<T>& src,
        uint64_t offset, uint32_t count)
    {
        const uint32_t bytes = count * sizeof(T);
        if (bytes % kBlockBytes == 0 && offset % (kBlockBytes / sizeof(T)) == 0) {
            DataCopy(dst, src[offset], count);
        } else {
            const DataCopyExtParams transfer{1, bytes, 0, 0, 0};
            DataCopyPad(dst, src[offset], transfer, DataCopyPadExtParams<T>{});
        }
    }

    template <typename T>
    __aicore__ inline static void CopyOut(const GlobalTensor<T>& dst, uint64_t offset,
        const LocalTensor<T>& src, uint32_t count)
    {
        const uint32_t bytes = count * sizeof(T);
        if (bytes % kBlockBytes == 0 && offset % (kBlockBytes / sizeof(T)) == 0) {
            DataCopy(dst[offset], src, count);
        } else {
            const DataCopyExtParams transfer{1, bytes, 0, 0, 0};
            DataCopyPad(dst[offset], src, transfer);
        }
    }

    template <bool toGm>
    __aicore__ inline void CopyShortRows(const LocalTensor<X>& local, uint64_t offset, uint32_t rows,
        uint32_t columns)
    {
        if (columns == shortRowStride_) {
            if constexpr (toGm) {
                CopyOut(y_, offset, local, rows * columns);
            } else {
                CopyIn(local, x_, offset, rows * columns);
            }
            return;
        }
        const uint32_t rowBytes = columns * sizeof(X);
        const DataCopyExtParams transfer{static_cast<uint16_t>(rows), rowBytes, 0, 0, 0};
        if constexpr (toGm) {
            DataCopyPad(y_[offset], local, transfer);
        } else {
            DataCopyPad(local, x_[offset], transfer, DataCopyPadExtParams<X>{});
        }
    }

    __aicore__ inline void ReduceShortRows(const LocalTensor<float>& dst,
        const LocalTensor<float>& src, uint32_t rows, uint32_t columns, uint8_t strideBlocks)
    {
        const uint32_t head = columns < kFloatRepeat ? columns : kFloatRepeat;
        WholeReduceSum(dst, src, head, rows, 1, 1, strideBlocks);
        PipeBarrier<PIPE_V>();
        if (columns > kFloatRepeat) {
            const auto tail = shortScratch_.Get<float>();
            WholeReduceSum(tail, src[kFloatRepeat], columns - kFloatRepeat, rows, 1, 1, strideBlocks);
            PipeBarrier<PIPE_V>();
            Add(dst, dst, tail, rows);
            PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void MeanShortRows(const LocalTensor<float>& means, const LocalTensor<float>& x,
        const LocalTensor<float>& work, uint32_t rows, uint32_t columns, uint8_t strideBlocks)
    {
        if constexpr (std::is_same_v<X, float>) {
            Muls(work, x, invColumns_, rows * shortRowStride_);
            PipeBarrier<PIPE_V>();
            ReduceShortRows(means, work, rows, columns, strideBlocks);
            PipeBarrier<PIPE_V>();
        } else {
            ReduceShortRows(means, x, rows, columns, strideBlocks);
            Sync<HardEvent::V_S>();
            uint32_t overflowRows = 0;
            for (uint32_t i = 0; i < rows; ++i) {
                // Divide the sum directly to preserve 16-bit mean rounding ties.
                const float mean = means.GetValue(i) / tiling_->columnsFloat;
                if constexpr (std::is_same_v<X, bfloat16_t>) {
                    if (!(mean >= -FLT_MAX && mean <= FLT_MAX)) {
                        overflowRows |= 1u << i;
                        continue;
                    }
                }
                means.SetValue(i, mean);
            }
            Sync<HardEvent::S_V>();
            if constexpr (std::is_same_v<X, bfloat16_t>) {
                if (overflowRows != 0) {
                    // Recompute the mean of exceptional rows with the scale applied before summation.
                    for (uint32_t i = 0; i < rows; ++i) {
                        if ((overflowRows & (1u << i)) == 0) {
                            continue;
                        }
                        const auto row = x[i * shortRowStride_];
                        const float anchor = row.GetValue(0);
                        // Sum residuals around an input value so a constant BF16
                        // row does not acquire a huge residual from scale-first rounding.
                        Muls(work, row, 0.5f, columns);
                        PipeBarrier<PIPE_V>();
                        Adds(work, work, -anchor * 0.5f, columns);
                        PipeBarrier<PIPE_V>();
                        Muls(work, work, invColumns_, columns);
                        PipeBarrier<PIPE_V>();
                        // Binary vector operations require an aligned destination.
                        const auto overflowMean = reduceResult_.Get<float>();
                        ReduceShortRows(overflowMean, work, 1, columns, strideBlocks);
                        Sync<HardEvent::V_S>();
                        means.SetValue(i, (anchor * 0.5f + overflowMean.GetValue(0)) * 2.0f);
                        Sync<HardEvent::S_V>();
                    }
                }
            }
        }
    }

    __aicore__ inline void RecenterShortRows(const LocalTensor<float>& x, const LocalTensor<float>& means,
        const LocalTensor<float>& rstds, uint32_t rows, uint32_t columns)
    {
        if constexpr (std::is_same_v<Affine, float>) {
            // Preserve one ratio per row across exceptional-row refinement.
            const auto ratios = shortScratch_.Get<float>();
            Mul(ratios, means, rstds, rows);
            PipeBarrier<PIPE_V>();
            // A small sum of nonnegative squares rules out every |ratio| > 128.
            // Keep a factor-of-two margin and retain the row scan for NaN/Inf.
            const auto squares = work_.Get<float>();
            const auto total = reduceResult_.Get<float>();
            Mul(squares, ratios, ratios, rows);
            PipeBarrier<PIPE_V>();
            WholeReduceSum(total, squares, rows, 1, 1, 1, 1);
            PipeBarrier<PIPE_V>();
            Sync<HardEvent::V_S>();
            if (total.GetValue(0) <= 8192.0f) {
                return;
            }
            bool updated = false;
            for (uint32_t i = 0; i < rows; ++i) {
                const float ratio = ratios.GetValue(i);
                if (!(ratio < -128.0f || ratio > 128.0f)) {
                    continue;
                }
                const RowStats stats{means.GetValue(i), rstds.GetValue(i)};
                auto row = x[i * shortRowStride_];
                float correction;
                if constexpr (std::is_same_v<X, float>) {
                    if (columns == 48) {
                        auto residualSum = reduceResult_.Get<float>();
                        ReduceSum(residualSum, row, reduceWork_.Get<float>(), columns);
                        correction = ReadScalar(residualSum) / tiling_->columnsFloat;
                    } else {
                        correction = Mean(row, columns, false);
                    }
                } else {
                    correction = Mean(row, columns, false);
                }
                const float refined = stats.mean + correction;
                if (refined != stats.mean) {
                    const float rstd = CenterAndReduce(row, refined - stats.mean, columns, true);
                    means.SetValue(i, refined);
                    rstds.SetValue(i, rstd);
                    updated = true;
                }
            }
            if (updated) {
                Sync<HardEvent::S_V>();
            }
        }
    }

    template <uint32_t FixedRows = 0, uint32_t FixedColumns = 0>
    __aicore__ inline void ProcessShortBatch(uint64_t first, uint32_t dynamicRows, uint32_t dynamicColumns)
    {
        const uint32_t rows = FixedRows != 0 ? FixedRows : dynamicRows;
        const uint32_t columns = FixedColumns != 0 ? FixedColumns : dynamicColumns;
        constexpr uint32_t xBlock = kBlockBytes / sizeof(X);
        const uint32_t rowStride = FixedColumns != 0 ?
            (FixedColumns + xBlock - 1) / xBlock * xBlock : shortRowStride_;
        const uint64_t offset = first * columns;
        auto input = input_.AllocTensor<X>();
        if constexpr (FixedColumns == 48 && std::is_same_v<X, float>) {
            CopyIn(input, gamma_, 0, 48);
            CopyIn(input[48], beta_, 0, 48);
            CopyIn(input[96], x_, offset, rows * columns);
        } else {
            CopyShortRows<false>(input, offset, rows, columns);
        }
        input_.EnQue(input);
        input = input_.DeQue<X>();
        const uint32_t elems = rows * rowStride;
        LocalTensor<float> x;
        if constexpr (std::is_same_v<X, float>) {
            x = FixedColumns == 48 ? input[96] : input;
        } else {
            x = values_.Get<float>();
            ToFloat(x, input, elems);
        }

        LocalTensor<float> gamma;
        LocalTensor<float> beta;
        if constexpr (FixedColumns == 48 && std::is_same_v<X, float>) {
            gamma = input;
            beta = input[48];
        } else {
            gamma = gammaCache_.Get<float>();
            beta = betaCache_.Get<float>();
        }
        const auto work = work_.Get<float>();
        const auto means = statBatch_.Get<float>();
        const auto rstds = means[kBatchRows];
        const auto broadcast = reduceWork_.Get<float>();
        const auto stride = static_cast<uint8_t>(rowStride / kFloatBlockElems);
        constexpr uint32_t blockElems = kFloatBlockElems;
        const auto broadcastRepeats = static_cast<uint8_t>((rows + blockElems - 1) / blockElems);
        // Each row advances to a new statistic block while reusing the same affine vector.
        const BinaryRepeatParams rowScalar{1, 1, 0, stride, stride, 1};
        const BinaryRepeatParams sharedAffine{1, 1, 1, stride, stride, 0};
        if (rows % blockElems != 0) {
            Duplicate(means, 0.0f, 2 * kBatchRows);
            PipeBarrier<PIPE_V>();
        }
        if constexpr (FixedColumns == 48 && std::is_same_v<X, float>) {
            Muls(work, x, invColumns_, rows * rowStride);
            PipeBarrier<PIPE_V>();
            WholeReduceSum(means, work, columns, rows, 1, 1, stride);
            PipeBarrier<PIPE_V>();
        } else {
            MeanShortRows(means, x, work, rows, columns, stride);
        }
        Brcb(broadcast, means, broadcastRepeats, {1, blockElems});
        PipeBarrier<PIPE_V>();
        for (uint32_t col = 0; col < columns; col += kFloatRepeat) {
            const auto count = static_cast<uint32_t>(Min(columns - col, kFloatRepeat));
            Sub(x[col], x[col], broadcast, count, rows, rowScalar);
        }
        PipeBarrier<PIPE_V>();
        Mul(work, x, x, elems);
        PipeBarrier<PIPE_V>();
        Muls(work, work, invColumns_, elems);
        PipeBarrier<PIPE_V>();
        if constexpr (FixedColumns == 48 && std::is_same_v<X, float>) {
            WholeReduceSum(rstds, work, columns, rows, 1, 1, stride);
        } else {
            ReduceShortRows(rstds, work, rows, columns, stride);
        }
        PipeBarrier<PIPE_V>();
        Adds(rstds, rstds, tiling_->epsilon, rows);
        PipeBarrier<PIPE_V>();
        if constexpr (Fixed48) {
            RefinedReciprocalSqrt48(rstds, rows);
        } else {
            AccurateReciprocalSqrt(rstds, rows);
        }
        RecenterShortRows(x, means, rstds, rows, columns);

        Brcb(broadcast, rstds, broadcastRepeats, {1, blockElems});
        PipeBarrier<PIPE_V>();
        for (uint32_t col = 0; col < columns; col += kFloatRepeat) {
            const auto count = static_cast<uint32_t>(Min(columns - col, kFloatRepeat));
            Mul(x[col], x[col], broadcast, count, rows, rowScalar);
        }
        PipeBarrier<PIPE_V>();
        for (uint32_t col = 0; col < columns; col += kFloatRepeat) {
            const auto count = static_cast<uint32_t>(Min(columns - col, kFloatRepeat));
            Mul(x[col], x[col], gamma[col], count, rows, sharedAffine);
        }
        PipeBarrier<PIPE_V>();
        auto output = output_.AllocTensor<X>();
        if constexpr (std::is_same_v<X, float>) {
            for (uint32_t col = 0; col < columns; col += kFloatRepeat) {
                const auto count = static_cast<uint32_t>(Min(columns - col, kFloatRepeat));
                Add(output[col], x[col], beta[col], count, rows, sharedAffine);
            }
        } else {
            for (uint32_t col = 0; col < columns; col += kFloatRepeat) {
                const auto count = static_cast<uint32_t>(Min(columns - col, kFloatRepeat));
                Add(x[col], x[col], beta[col], count, rows, sharedAffine);
            }
            PipeBarrier<PIPE_V>();
            FromFloat(output, x, elems);
        }
        if constexpr (FixedColumns == 48 && std::is_same_v<X, float>) {
            if (writeMean_) {
                Adds(output[elems], means, 0.0f, rows);
            }
            if (writeRstd_) {
                Adds(output[elems + kBatchRows], rstds, 0.0f, rows);
            }
        }
        output_.EnQue(output);
        input_.FreeTensor(input);
        output = output_.DeQue<X>();
        if constexpr (FixedColumns == 48 && std::is_same_v<X, float>) {
            CopyOut(y_, offset, output, rows * columns);
            if (writeMean_) {
                CopyOut(mean_, first, output[elems], rows);
            }
            if (writeRstd_) {
                CopyOut(rstd_, first, output[elems + kBatchRows], rows);
            }
        } else {
            CopyShortRows<true>(output, offset, rows, columns);
        }
        output_.FreeTensor(output);
        if constexpr (FixedColumns != 48 || !std::is_same_v<X, float>) {
            if (writeMean_) {
                StoreStat(mean_, first, means, rows);
            }
            if (writeRstd_) {
                StoreStat(rstd_, first, rstds, rows);
            }
        }
        if (writeMean_ || writeRstd_) {
            PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void PrepareBfloatPackedOffsets(uint32_t rows, uint32_t columns)
    {
        if (packedRowsPrepared_ == rows) {
            return;
        }
        const uint32_t packedRows = (rows + kFloatBlockElems - 1) / kFloatBlockElems * kFloatBlockElems;
        const auto offsets = packedOffsets_.Get<int32_t>();
        Sync<HardEvent::V_S>();
        // At most 32 base offsets. Padded lanes address an existing row.
        for (uint32_t row = 0; row < packedRows; ++row) {
            offsets.SetValue(row, row < rows ? row * shortRowStride_ * sizeof(float) : 0);
        }
        Sync<HardEvent::S_V>();
        // Build all later columns on V; destinations are independent and
        // reuse the immutable base column. No elementwise offset table loop.
        for (uint32_t col = 1; col < columns; ++col) {
            Adds(offsets[col * packedRows], offsets, static_cast<int32_t>(col * sizeof(float)), packedRows);
        }
        PipeBarrier<PIPE_V>();
        packedRowsPrepared_ = rows;
    }

    __aicore__ inline void BfloatOrderedMean(const LocalTensor<float>& dst,
        const LocalTensor<float>& matrix, uint32_t rows, uint32_t columns)
    {
        const bool packed = tiling_->shortTranspose != 0;
        const uint32_t packedRows = (rows + kFloatBlockElems - 1) / kFloatBlockElems * kFloatBlockElems;
        const auto offsets = reduceWork_.Get<uint32_t>();
        if (packed) {
            PrepareBfloatPackedOffsets(rows, columns);
            Gather(packedValues_.Get<float>(), matrix, packedOffsets_.Get<uint32_t>(), 0,
                columns * packedRows);
            PipeBarrier<PIPE_V>();
        } else {
            Sync<HardEvent::V_S>();
            for (uint32_t row = 0; row < rows; ++row) {
                offsets.SetValue(row, row * shortRowStride_ * sizeof(float));
            }
            Sync<HardEvent::S_V>();
        }
        const auto column = shortScratch_.Get<float>();
        const auto rounded = reduceResult_.Get<bfloat16_t>();
        Duplicate(dst, 0.0f, rows);
        PipeBarrier<PIPE_V>();
        for (uint32_t col = 0; col < columns; ++col) {
            if (packed) {
                Add(dst, dst, packedValues_.Get<float>()[col * packedRows], rows);
            } else {
                Gather(column, matrix, offsets, col * sizeof(float), rows);
                PipeBarrier<PIPE_V>();
                Add(dst, dst, column, rows);
            }
            PipeBarrier<PIPE_V>();
            RoundBfloatTensor(dst, rounded, rows);
        }
        Duplicate(column, tiling_->columnsFloat, rows);
        PipeBarrier<PIPE_V>();
        Div(dst, dst, column, rows);
        PipeBarrier<PIPE_V>();
        RoundBfloatTensor(dst, rounded, rows);
    }

    __aicore__ inline void ProcessBfloatBatch(uint64_t first, uint32_t rows, uint32_t columns)
    {
        const uint32_t elems = rows * shortRowStride_;
        const auto x = values_.Get<float>();
        const auto work = work_.Get<float>();
        const auto means = statBatch_.Get<float>();
        const auto rstds = means[kBatchRows];
        const auto broadcast = reduceWork_.Get<float>();
        const auto stride = static_cast<uint8_t>(shortRowStride_ / kFloatBlockElems);
        const auto repeats = static_cast<uint8_t>((rows + kFloatBlockElems - 1) / kFloatBlockElems);
        const BinaryRepeatParams rowScalar{1, 1, 0, stride, stride, 1};
        const BinaryRepeatParams sharedAffine{1, 1, 1, stride, stride, 0};
        auto raw = input_.AllocTensor<X>();
        CopyShortRows<false>(raw, first * columns, rows, columns);
        input_.EnQue(raw);
        raw = input_.DeQue<X>();
        ToFloat(x, raw, elems);
        Duplicate(means, 0.0f, 2 * kBatchRows);
        PipeBarrier<PIPE_V>();
        BfloatOrderedMean(means, x, rows, columns);
        Brcb(broadcast, means, repeats, {1, kFloatBlockElems});
        PipeBarrier<PIPE_V>();
        for (uint32_t col = 0; col < columns; col += kFloatRepeat) {
            const auto count = static_cast<uint32_t>(Min(columns - col, kFloatRepeat));
            Sub(x[col], x[col], broadcast, count, rows, rowScalar);
        }
        PipeBarrier<PIPE_V>();
        RoundBfloatTensor(x, work_.Get<bfloat16_t>(), elems);
        Mul(work, x, x, elems);
        PipeBarrier<PIPE_V>();
        RoundBfloatTensor(work, values_.Get<bfloat16_t>(), elems);
        BfloatOrderedMean(rstds, work, rows, columns);
        Adds(rstds, rstds, tiling_->epsilon, rows);
        PipeBarrier<PIPE_V>();
        AccurateReciprocalSqrt(rstds, rows);
        ToFloat(x, raw, elems);
        input_.FreeTensor(raw);
        Brcb(broadcast, means, repeats, {1, kFloatBlockElems});
        PipeBarrier<PIPE_V>();
        for (uint32_t col = 0; col < columns; col += kFloatRepeat) {
            const auto count = static_cast<uint32_t>(Min(columns - col, kFloatRepeat));
            Sub(x[col], x[col], broadcast, count, rows, rowScalar);
        }
        PipeBarrier<PIPE_V>();
        RoundBfloatTensor(x, work_.Get<bfloat16_t>(), elems);
        Brcb(broadcast, rstds, repeats, {1, kFloatBlockElems});
        PipeBarrier<PIPE_V>();
        for (uint32_t col = 0; col < columns; col += kFloatRepeat) {
            const auto count = static_cast<uint32_t>(Min(columns - col, kFloatRepeat));
            Mul(x[col], x[col], broadcast, count, rows, rowScalar);
        }
        PipeBarrier<PIPE_V>();
        for (uint32_t col = 0; col < columns; col += kFloatRepeat) {
            const auto count = static_cast<uint32_t>(Min(columns - col, kFloatRepeat));
            Mul(x[col], x[col], gammaCache_.Get<float>()[col], count, rows, sharedAffine);
        }
        PipeBarrier<PIPE_V>();
        for (uint32_t col = 0; col < columns; col += kFloatRepeat) {
            const auto count = static_cast<uint32_t>(Min(columns - col, kFloatRepeat));
            Add(x[col], x[col], betaCache_.Get<float>()[col], count, rows, sharedAffine);
        }
        PipeBarrier<PIPE_V>();
        auto output = output_.AllocTensor<X>();
        FromFloat(output, x, elems);
        output_.EnQue(output);
        output = output_.DeQue<X>();
        CopyShortRows<true>(output, first * columns, rows, columns);
        output_.FreeTensor(output);
        if (writeMean_) {
            StoreStat(mean_, first, means, rows);
        }
        if (writeRstd_) {
            StoreStat(rstd_, first, rstds, rows);
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void ProcessShortBatches()
    {
        const auto columns = static_cast<uint32_t>(tiling_->columns);
        if (!std::is_same_v<X, float> || columns != 48) {
            LoadAffine(gammaCache_.Get<float>(), gamma_, 0, columns);
            LoadAffine(betaCache_.Get<float>(), beta_, 0, columns);
        }
        for (uint64_t first = firstRow_; first < endRow_;) {
            const auto rows = static_cast<uint32_t>(Min(endRow_ - first, tiling_->shortBatchRows));
            if constexpr (std::is_same_v<X, bfloat16_t>) {
                ProcessBfloatBatch(first, rows, columns);
            } else if constexpr (std::is_same_v<X, float>) {
                if (columns == 48 && rows == 32) {
                    ProcessShortBatch<32, 48>(first, rows, columns);
                } else if (columns == 48) {
                    ProcessShortBatch<0, 48>(first, rows, columns);
                } else {
                    ProcessShortBatch<>(first, rows, columns);
                }
            } else {
                ProcessShortBatch<>(first, rows, columns);
            }
            first += rows;
        }
    }

    template <bool toGm>
    __aicore__ inline void CopyNz(const LocalTensor<X>& local, uint64_t offset, uint32_t count)
    {
        // Physical order is [batch, N1, M1, M0, N0]. Transfer one logical row at a time.
        const uint32_t inner = tiling_->nzInnerWidth;
        const uint64_t height = tiling_->nzHeight;
        const uint64_t width = tiling_->nzWidth;
        const uint32_t blockBytes = inner * sizeof(X);
        const uint64_t strideBytes = (height - 1) * blockBytes;
        for (uint32_t done = 0; done < count;) {
            const uint64_t logical = offset + done;
            const uint64_t col = logical % width;
            const uint64_t row = logical / width;
            const uint64_t batch = row / height;
            const uint64_t physical = ((batch * (width / inner) + col / inner) * height + row % height) * inner;
            const uint64_t blocks = strideBytes > UINT32_MAX ? 1 : Min(count - done, width - col) / inner;
            const uint32_t stride = blocks == 1 ? 0 : static_cast<uint32_t>(strideBytes);
            const DataCopyExtParams transfer{static_cast<uint16_t>(blocks), blockBytes,
                toGm ? 0 : stride, toGm ? stride : 0, 0};
            if constexpr (toGm) {
                DataCopyPad(y_[physical], local[done], transfer);
            } else {
                DataCopyPad(local[done], x_[physical], transfer, DataCopyPadExtParams<X>{});
            }
            done += static_cast<uint32_t>(blocks) * inner;
        }
    }

    template <typename T>
    __aicore__ inline static void ToFloat(const LocalTensor<float>& dst, const LocalTensor<T>& src, uint32_t count)
    {
        if constexpr (std::is_same_v<T, float>) {
            Adds(dst, src, 0.0f, count);
        } else {
            Cast(dst, src, RoundMode::CAST_NONE, count);
        }
        PipeBarrier<PIPE_V>();
    }

    template <typename T>
    __aicore__ inline static void FromFloat(const LocalTensor<T>& dst, const LocalTensor<float>& src, uint32_t count)
    {
        if constexpr (std::is_same_v<T, float>) {
            Adds(dst, src, 0.0f, count);
        } else {
            Cast(dst, src, RoundMode::CAST_RINT, count);
        }
    }

    __aicore__ inline void LoadX(const LocalTensor<float>& dst, uint64_t offset, uint32_t count)
    {
        auto raw = input_.AllocTensor<X>();
        if (tiling_->nzWidth == 0) {
            CopyIn(raw, x_, offset, count);
        } else {
            CopyNz<false>(raw, offset, count);
        }
        input_.EnQue(raw);
        raw = input_.DeQue<X>();
        ToFloat(dst, raw, count);
        input_.FreeTensor(raw);
    }

    __aicore__ inline void LoadAffine(const LocalTensor<float>& dst, const GlobalTensor<Affine>& src,
        uint64_t offset, uint32_t count)
    {
        auto raw = input_.AllocTensor<Affine>();
        CopyIn(raw, src, offset, count);
        input_.EnQue(raw);
        raw = input_.DeQue<Affine>();
        ToFloat(dst, raw, count);
        input_.FreeTensor(raw);
    }

    __aicore__ inline float ReadScalar(const LocalTensor<float>& tensor)
    {
        Sync<HardEvent::V_S>();
        return tensor.GetValue(0);
    }

    __aicore__ inline void RefinedReciprocalSqrt48(const LocalTensor<float>& value, uint32_t count)
    {
        const auto estimate = reduceResult_.Get<float>();
        const auto factor = shortScratch_.Get<float>();
        const auto mask = work_.Get<uint8_t>();
        Rsqrt(estimate, value, count);
        PipeBarrier<PIPE_V>();
        // Multiply a*y first: y*y can overflow for a tiny positive variance.
        Mul(factor, value, estimate, count);
        PipeBarrier<PIPE_V>();
        Mul(factor, factor, estimate, count);
        PipeBarrier<PIPE_V>();
        Muls(factor, factor, -0.5f, count);
        PipeBarrier<PIPE_V>();
        Adds(factor, factor, 1.5f, count);
        PipeBarrier<PIPE_V>();
        // Zero/infinite/NaN inputs make the Newton factor NaN. Preserve the
        // intrinsic result for those lanes rather than inf*NaN or 0*NaN.
        Compares(mask, factor, 0.0f, CMPMODE::GT, static_cast<uint64_t>(count), 1,
            UnaryRepeatParams{1, 1, 8, 8});
        Mul(value, estimate, factor, count);
        PipeBarrier<PIPE_V>();
        Select(value, mask, value, estimate, SELMODE::VSEL_TENSOR_TENSOR_MODE,
            static_cast<uint64_t>(count), 1, BinaryRepeatParams{1, 1, 1, 8, 8, 8});
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void AccurateReciprocalSqrt(const LocalTensor<float>& value, uint32_t count)
    {
        // The 910B Rsqrt intrinsic alone does not meet the FP32 output tolerance.
        Sqrt(value, value, count);
        PipeBarrier<PIPE_V>();
        const auto ones = work_.Get<float>();
        Duplicate(ones, 1.0f, count);
        PipeBarrier<PIPE_V>();
        Div(value, ones, value, count);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline float ReadStat(const LocalTensor<float>& value, bool reciprocalStd, bool round)
    {
        PipeBarrier<PIPE_V>();
        if (reciprocalStd) {
            Adds(value, value, tiling_->epsilon, 1);
            PipeBarrier<PIPE_V>();
            AccurateReciprocalSqrt(value, 1);
            PipeBarrier<PIPE_V>();
        }
        // Keep the working statistics in FP32. Narrowing belongs to StoreStat;
        // the CANN 9.1.0 device reference uses the unrounded statistics for y.
        (void)round;
        return ReadScalar(value);
    }

    __aicore__ inline float Reduce(const LocalTensor<float>& src, uint32_t count, bool finalStat, bool reciprocalStd)
    {
        auto result = reduceResult_.Get<float>();
        ReduceSum(result, src, reduceWork_.Get<float>(), count);
        return ReadStat(result, reciprocalStd, finalStat);
    }

    __aicore__ inline float FinishPartialStat(float value, bool reciprocalStd)
    {
        if constexpr (std::is_same_v<Affine, float>) {
            if (!reciprocalStd) {
                return value;
            }
        }
        auto result = reduceResult_.Get<float>();
        result.SetValue(0, value);
        Sync<HardEvent::S_V>();
        return ReadStat(result, reciprocalStd, true);
    }

    __aicore__ inline float Mean(const LocalTensor<float>& x, uint32_t count, bool finalStat)
    {
        auto work = work_.Get<float>();
        if constexpr (!std::is_same_v<X, float>) {
            if (tiling_->columns <= tiling_->tileElems) {
                // Sum the 16-bit inputs before dividing to preserve mean rounding ties.
                ReduceSum(work, x, reduceWork_.Get<float>(), count);
                PipeBarrier<PIPE_V>();
                const float mean = ReadScalar(work) / tiling_->columnsFloat;
                if constexpr (std::is_same_v<X, bfloat16_t>) {
                    // Large BF16 values can overflow the FP32 sum. Scale first in that case.
                    if (mean <= FLT_MAX && mean >= -FLT_MAX) {
                        return finalStat ? FinishPartialStat(mean, false) : mean;
                    }
                    const float anchor = ReadScalar(x);
                    Muls(work, x, 0.5f, count);
                    PipeBarrier<PIPE_V>();
                    Adds(work, work, -anchor * 0.5f, count);
                    PipeBarrier<PIPE_V>();
                    Muls(work, work, invColumns_, count);
                    PipeBarrier<PIPE_V>();
                    const float centeredMean = (anchor * 0.5f + Reduce(work, count, false, false)) * 2.0f;
                    return finalStat ? FinishPartialStat(centeredMean, false) : centeredMean;
                } else {
                    return finalStat ? FinishPartialStat(mean, false) : mean;
                }
            }
        }
        Muls(work, x, invColumns_, count);
        PipeBarrier<PIPE_V>();
        return Reduce(work, count, finalStat, false);
    }

    __aicore__ inline float CenterAndReduce(const LocalTensor<float>& x, float mean, uint32_t count, bool finalStat)
    {
        auto work = work_.Get<float>();
        Adds(x, x, -mean, count);
        PipeBarrier<PIPE_V>();
        Mul(work, x, x, count);
        PipeBarrier<PIPE_V>();
        Muls(work, work, invColumns_, count);
        PipeBarrier<PIPE_V>();
        return Reduce(work, count, finalStat, finalStat);
    }

    __aicore__ inline uint64_t AffineOffset(uint64_t offset) const
    {
        uint64_t param = offset % tiling_->affineSpan;
        for (uint32_t i = 0; i < tiling_->affineAxisCount; ++i) {
            const auto& axis = tiling_->affineAxes[i];
            param += (offset / axis.inputStride % axis.extent) * axis.paramStride;
        }
        return param;
    }

    __aicore__ inline void ApplyAffine(const LocalTensor<float>& values, uint64_t offset, uint32_t count)
    {
        if (tiling_->affineElems == 1) {
            Muls(values, values, scalarGamma_, count);
            PipeBarrier<PIPE_V>();
            Adds(values, values, scalarBeta_, count);
            return;
        }
        if (tiling_->cacheAffine != 0) {
            Mul(values, values, gammaCache_.Get<float>(), count);
            PipeBarrier<PIPE_V>();
            Add(values, values, betaCache_.Get<float>(), count);
            return;
        }
        const uint64_t param = AffineOffset(offset);
        auto work = work_.Get<float>();
        if (tiling_->constantSpan > 1) {
            LoadAffine(work, gamma_, param, 1);
            Muls(values, values, ReadScalar(work), count);
            PipeBarrier<PIPE_V>();
            LoadAffine(work, beta_, param, 1);
            Adds(values, values, ReadScalar(work), count);
        } else {
            LoadAffine(work, gamma_, param, count);
            Mul(values, values, work, count);
            PipeBarrier<PIPE_V>();
            LoadAffine(work, beta_, param, count);
            Add(values, values, work, count);
        }
    }

    __aicore__ inline void StoreY(const LocalTensor<float>& values, uint64_t offset, uint32_t count)
    {
        auto raw = output_.AllocTensor<X>();
        FromFloat(raw, values, count);
        PipeBarrier<PIPE_V>();
        output_.EnQue(raw);
        raw = output_.DeQue<X>();
        if (tiling_->nzWidth == 0) {
            CopyOut(y_, offset, raw, count);
        } else {
            CopyNz<true>(raw, offset, count);
        }
        output_.FreeTensor(raw);
    }

    __aicore__ inline void StoreStat(const GlobalTensor<X>& dst, uint64_t offset,
        const LocalTensor<float>& src, uint32_t count)
    {
        auto raw = output_.AllocTensor<X>();
        FromFloat(raw, src, count);
        output_.EnQue(raw);
        raw = output_.DeQue<X>();
        CopyOut(dst, offset, raw, count);
        output_.FreeTensor(raw);
    }

    __aicore__ inline void StoreStats(uint64_t offset, uint32_t count)
    {
        Sync<HardEvent::S_V>();
        const auto stats = statBatch_.Get<float>();
        if (writeMean_) {
            StoreStat(mean_, offset, stats, count);
        }
        if (writeRstd_) {
            StoreStat(rstd_, offset, stats[kStatsBatchRows], count);
        }
        Sync<HardEvent::V_S>();
    }

    __aicore__ inline void NormalizeAndStore(const LocalTensor<float>& x, uint64_t offset, uint32_t count, float rstd)
    {
        Muls(x, x, rstd, count);
        PipeBarrier<PIPE_V>();
        ApplyAffine(x, offset, count);
        PipeBarrier<PIPE_V>();
        StoreY(x, offset, count);
    }

    __aicore__ inline RowStats ProcessRow(uint64_t row)
    {
        if constexpr (std::is_same_v<X, bfloat16_t>) {
            return ProcessBfloatRow(row);
        }
        const uint64_t columns = tiling_->columns;
        if (columns == 0) {
            const float nan = __builtin_nanf("");
            return {nan, nan};
        }

        const uint64_t offset = row * columns;
        const uint64_t tile = tiling_->tileElems;
        const uint64_t affineRun = tiling_->constantSpan > 1 ? tiling_->constantSpan : tiling_->affineSpan;
        auto x = values_.Get<float>();
        const bool rowFits = columns <= tile;
        RowStats stats;
        if (rowFits) {
            const auto count = static_cast<uint32_t>(columns);
            LoadX(x, offset, count);
            stats.mean = Mean(x, count, true);
            stats.rstd = CenterAndReduce(x, stats.mean, count, true);
            if (NeedsRecentering(stats)) {
                const float refined = stats.mean + Mean(x, count, false);
                if (refined != stats.mean) {
                    stats.rstd = CenterAndReduce(x, refined - stats.mean, count, true);
                    stats.mean = refined;
                }
            }
        } else {
            stats.mean = FinishPartialStat(MeanFromGm(x, offset, 0.0f), false);
            stats.rstd = RstdFromGm(x, offset, stats.mean);
            if (NeedsRecentering(stats)) {
                const float refined = stats.mean + MeanFromGm(x, offset, stats.mean);
                if (refined != stats.mean) {
                    stats.mean = refined;
                    stats.rstd = RstdFromGm(x, offset, stats.mean);
                }
            }
        }

        const bool reuseRow = rowFits && (columns <= affineRun || affineRun % kFloatBlockElems == 0);
        for (uint64_t col = 0; col < columns;) {
            const uint64_t start = offset + col;
            const uint64_t beforeBroadcast = affineRun - start % affineRun;
            const auto count = static_cast<uint32_t>(Min(Min(columns - col, tile), beforeBroadcast));
            auto part = reuseRow ? x[static_cast<uint32_t>(col)] : x;
            if (!reuseRow) {
                LoadX(part, start, count);
                Adds(part, part, -stats.mean, count);
                PipeBarrier<PIPE_V>();
            }
            NormalizeAndStore(part, start, count, stats.rstd);
            col += count;
        }
        return stats;
    }

    __aicore__ inline static float RoundBfloat(float value)
    {
        union FloatWord {
            float value;
            uint32_t bits;
        } word;
        word.value = value;
        if ((word.bits & 0x7f800000u) == 0x7f800000u) {
            if ((word.bits & 0x007fffffu) != 0) {
                word.bits |= 0x00400000u;
            }
            word.bits &= 0xffff0000u;
        } else {
            word.bits = (word.bits + 0x7fffu + ((word.bits >> 16) & 1u)) & 0xffff0000u;
        }
        return word.value;
    }

    __aicore__ inline void RoundBfloatTensor(const LocalTensor<float>& value,
        const LocalTensor<bfloat16_t>& scratch, uint32_t count)
    {
        Cast(scratch, value, RoundMode::CAST_RINT, count);
        PipeBarrier<PIPE_V>();
        Cast(value, scratch, RoundMode::CAST_NONE, count);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline RowStats ProcessBfloatRow(uint64_t row)
    {
        const uint64_t columns = tiling_->columns;
        if (columns == 0) {
            const float nan = __builtin_nanf("");
            return {nan, nan};
        }
        const uint64_t offset = row * columns;
        const uint64_t tile = tiling_->tileElems;
        const auto x = values_.Get<float>();
        const auto work = work_.Get<float>();
        const uint64_t affineRun = tiling_->constantSpan > 1 ? tiling_->constantSpan : tiling_->affineSpan;
        if (columns <= tile && (columns <= affineRun || affineRun % kFloatBlockElems == 0)) {
            // Retain the original narrow input through both reductions.
            // The queue slot is released before ApplyAffine can allocate it.
            const auto count = static_cast<uint32_t>(columns);
            auto raw = input_.AllocTensor<X>();
            if (tiling_->nzWidth == 0) {
                CopyIn(raw, x_, offset, count);
            } else {
                CopyNz<false>(raw, offset, count);
            }
            input_.EnQue(raw);
            raw = input_.DeQue<X>();
            ToFloat(x, raw, count);
            Sync<HardEvent::V_S>();
            float sum = 0.0f;
            for (uint32_t i = 0; i < count; ++i) {
                sum = RoundBfloat(sum + x.GetValue(i));
            }
            const float mean = RoundBfloat(sum / tiling_->columnsFloat);
            Adds(x, x, -mean, count);
            PipeBarrier<PIPE_V>();
            RoundBfloatTensor(x, work_.Get<bfloat16_t>(), count);
            Mul(work, x, x, count);
            PipeBarrier<PIPE_V>();
            RoundBfloatTensor(work, values_.Get<bfloat16_t>(), count);
            Sync<HardEvent::V_S>();
            float squaredSum = 0.0f;
            for (uint32_t i = 0; i < count; ++i) {
                squaredSum = RoundBfloat(squaredSum + work.GetValue(i));
            }
            const float variance = RoundBfloat(squaredSum / tiling_->columnsFloat);
            const float rstd = FinishPartialStat(variance, true);
            ToFloat(x, raw, count);
            input_.FreeTensor(raw);
            Adds(x, x, -mean, count);
            PipeBarrier<PIPE_V>();
            RoundBfloatTensor(x, work_.Get<bfloat16_t>(), count);
            for (uint32_t col = 0; col < count;) {
                const uint64_t start = offset + col;
                const auto part = static_cast<uint32_t>(Min(count - col, affineRun - start % affineRun));
                NormalizeAndStore(x[col], start, part, rstd);
                col += part;
            }
            return {mean, RoundBfloat(rstd)};
        }
        float sum = 0.0f;
        for (uint64_t col = 0; col < columns; col += tile) {
            const auto count = static_cast<uint32_t>(Min(columns - col, tile));
            LoadX(x, offset + col, count);
            Sync<HardEvent::V_S>();
            // The supplied NumPy bfloat16 reference rounds each reduction addition.
            for (uint32_t i = 0; i < count; ++i) {
                sum = RoundBfloat(sum + x.GetValue(i));
            }
        }
        const float mean = RoundBfloat(sum / tiling_->columnsFloat);
        float squaredSum = 0.0f;
        for (uint64_t col = 0; col < columns; col += tile) {
            const auto count = static_cast<uint32_t>(Min(columns - col, tile));
            LoadX(x, offset + col, count);
            Adds(x, x, -mean, count);
            PipeBarrier<PIPE_V>();
            RoundBfloatTensor(x, work_.Get<bfloat16_t>(), count);
            Mul(work, x, x, count);
            PipeBarrier<PIPE_V>();
            RoundBfloatTensor(work, values_.Get<bfloat16_t>(), count);
            Sync<HardEvent::V_S>();
            for (uint32_t i = 0; i < count; ++i) {
                squaredSum = RoundBfloat(squaredSum + work.GetValue(i));
            }
        }
        const float variance = RoundBfloat(squaredSum / tiling_->columnsFloat);
        const float rstd = FinishPartialStat(variance, true);
        for (uint64_t col = 0; col < columns;) {
            const uint64_t start = offset + col;
            const uint64_t beforeBroadcast = affineRun - start % affineRun;
            const auto count = static_cast<uint32_t>(Min(Min(columns - col, tile), beforeBroadcast));
            LoadX(x, start, count);
            Adds(x, x, -mean, count);
            PipeBarrier<PIPE_V>();
            RoundBfloatTensor(x, work_.Get<bfloat16_t>(), count);
            NormalizeAndStore(x, start, count, rstd);
            col += count;
        }
        return {mean, RoundBfloat(rstd)};
    }

    __aicore__ inline static bool NeedsRecentering(const RowStats& stats)
    {
        if constexpr (std::is_same_v<Affine, float>) {
            // Normalization can amplify FP32 mean roundoff on nearly constant rows.
            const float ratio = stats.mean * stats.rstd;
            return ratio < -128.0f || ratio > 128.0f;
        } else {
            return false;
        }
    }

    __aicore__ inline float MeanFromGm(const LocalTensor<float>& x, uint64_t offset, float center)
    {
        const uint64_t columns = tiling_->columns;
        const uint64_t tile = tiling_->tileElems;
        float mean = 0.0f;
        for (uint64_t col = 0; col < columns; col += tile) {
            const auto count = static_cast<uint32_t>(Min(columns - col, tile));
            LoadX(x, offset + col, count);
            if (center != 0.0f) {
                Adds(x, x, -center, count);
                PipeBarrier<PIPE_V>();
            }
            mean += Mean(x, count, false);
        }
        return mean;
    }

    __aicore__ inline float RstdFromGm(const LocalTensor<float>& x, uint64_t offset, float mean)
    {
        const uint64_t columns = tiling_->columns;
        const uint64_t tile = tiling_->tileElems;
        float variance = 0.0f;
        for (uint64_t col = 0; col < columns; col += tile) {
            const auto count = static_cast<uint32_t>(Min(columns - col, tile));
            LoadX(x, offset + col, count);
            variance += CenterAndReduce(x, mean, count, false);
        }
        return FinishPartialStat(variance, true);
    }

    const LayerNormV3TilingData* tiling_ = nullptr;
    uint64_t firstRow_ = 0;
    uint64_t endRow_ = 0;
    float invColumns_ = 0.0f;
    float scalarGamma_ = 0.0f;
    float scalarBeta_ = 0.0f;
    uint32_t shortRowStride_ = 0;
    uint32_t packedRowsPrepared_ = 0;
    bool writeMean_ = false;
    bool writeRstd_ = false;

    TQue<QuePosition::VECIN, 1> input_;
    TQue<QuePosition::VECOUT, 1> output_;
    TBuf<QuePosition::VECCALC> values_;
    TBuf<QuePosition::VECCALC> work_;
    TBuf<QuePosition::VECCALC> reduceWork_;
    TBuf<QuePosition::VECCALC> reduceResult_;
    TBuf<QuePosition::VECCALC> narrowStat_;
    TBuf<QuePosition::VECCALC> shortScratch_;
    TBuf<QuePosition::VECCALC> packedOffsets_;
    TBuf<QuePosition::VECCALC> packedValues_;
    TBuf<QuePosition::VECCALC> statBatch_;
    TBuf<QuePosition::VECCALC> gammaCache_;
    TBuf<QuePosition::VECCALC> betaCache_;
    GlobalTensor<X> x_;
    GlobalTensor<X> y_;
    GlobalTensor<Affine> gamma_;
    GlobalTensor<Affine> beta_;
    GlobalTensor<X> mean_;
    GlobalTensor<X> rstd_;
};
}  // namespace LnV3

#endif
