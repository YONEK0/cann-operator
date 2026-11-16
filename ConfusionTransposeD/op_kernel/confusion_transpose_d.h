/*!
 * \file confusion_transpose_d.h
 * \brief ConfusionTransposeD kernel 实现
 *
 * Host 侧按归约后的排列与 dtype 选择：
 *   COPY   ：纯连续搬运（rank==1 / 恒等排列），按 32B 对齐元素块多核切分；
 *   N_LAST ：输出尾轴在输入侧仍连续，逐输出行整行连续搬；
 *   CUT    ：矩阵切片，8/16/32-bit 使用 TransDataTo5HD，64-bit 使用双字 Gather；
 *   PACKED ：输入前缀子空间重排为输出连续尾部；
 *   BLOCK_ROW：保留短连续尾部，将整段数据作为小块转置；
 *   SMALL  ：小张量按 Host 索引表直接 Gather。
 * 所有路径都是 1 读 + 1 写，无中间全局内存往返。
 *
 * DMA 走 TQue；索引表搬入以 MTE2_V 事件同步，向量依赖使用 PIPE_V。
 */
#ifndef CONFUSIONTRANSPOSED_H
#define CONFUSIONTRANSPOSED_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "confusion_transpose_d_tiling_data.h"
#include "confusion_transpose_d_tiling_key.h"
/*!
 * \file confusion_transpose_d_cut.h
 * \brief CUT 模式：按「输出尾轴来源轴 a」切成 Left 个 (La × Sa) 矩阵，片上 16×16 分块转置。
 *
 * 数据流：
 *   GM(La×Sa 矩阵) --DataCopyPad 多行--> UB 行主序 tile(rt×ct)
 *   --TransDataTo5HD(16 行一组)--> UB 列主序(ct 行，每行 rt 个元素)
 *   --DataCopyPad 按列(或整批)--> GM 输出（每列落点由 rest 轴步长算出）
 *
 * dtype 路径：
 *   16-bit：直接转置；
 *   8-bit ：Cast 到 half（int8/uint8 值域可被 half 精确表示，往返按位无损）后复用 16-bit 转置；
 *   32-bit：TransDataTo5HD 的 dstStrideFactor=2 布局（一个 32B block 8 个元素，跨两个 block）。
 */
#ifndef CONFUSIONTRANSPOSED_CUT_H
#define CONFUSIONTRANSPOSED_CUT_H

#include "kernel_operator.h"
#include "confusion_transpose_d_tiling_data.h"

namespace NsConfusionTransposeD {

using namespace AscendC;

constexpr int32_t CUT_TRANSELEM = 16;
constexpr int32_t CUT_BLOCK_BYTES = 32;
constexpr int32_t CTD_MODE_BLOCK_ROW = 5;

template <HardEvent readyEvent = HardEvent::MTE2_V>
__aicore__ inline void LoadGatherSeed(TPipe* pipe, GM_ADDR tiling,
                                     LocalTensor<int32_t> indices, uint32_t count)
{
    GlobalTensor<uint32_t> seed;
    seed.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(tiling + CTD_SEED_OFFSET), count);
    DataCopyExtParams params{1, count * 4, 0, 0, 0};
    DataCopyPadExtParams<uint32_t> padding{false, 0, 0, 0};
    DataCopyPad(indices.ReinterpretCast<uint32_t>(), seed, params, padding);
    if constexpr (readyEvent == HardEvent::MTE2_S) {
        const auto event = static_cast<event_t>(pipe->FetchEventID(HardEvent::MTE2_S));
        SetFlag<HardEvent::MTE2_S>(event);
        WaitFlag<HardEvent::MTE2_S>(event);
    } else {
        const auto event = static_cast<event_t>(pipe->FetchEventID(HardEvent::MTE2_V));
        SetFlag<HardEvent::MTE2_V>(event);
        WaitFlag<HardEvent::MTE2_V>(event);
    }
}

template <typename T, bool groupedRows = false,
          typename Plan = ConfusionTransposeDTilingData, bool matrixOnly = false>
class ConfusionTransposeDCut {
public:
    __aicore__ inline ConfusionTransposeDCut() = default;

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const Plan* tilingData,
                               TPipe* pipe, GM_ADDR tilingGm)
    {
        tiling_ = tilingData;
        pipe_ = pipe;
        outputSlotCount_ = 0;
        outputSlot0Known_ = false;
        blockIdx_ = static_cast<int64_t>(GetBlockIdx());
        xGm_.SetGlobalBuffer((__gm__ T*)x, tilingData->totalElems);
        yGm_.SetGlobalBuffer((__gm__ T*)y, tilingData->totalElems);
        const uint32_t tileElems = static_cast<uint32_t>(tilingData->cutTileRows * tilingData->cutTileColsAlign);
        const uint32_t outElems = static_cast<uint32_t>(tilingData->cutTileCols * tilingData->cutTileRowsAlign);
        pipe->InitBuffer(inQue_, tilingData->cutInputBuffers, static_cast<uint32_t>(tileElems * sizeof(T)));
        pipe->InitBuffer(outQue_, tilingData->cutOutputBuffers, static_cast<uint32_t>(outElems * sizeof(T)));
        if constexpr (sizeof(T) == 1) {
            pipe->InitBuffer(halfIn_, static_cast<uint32_t>(tileElems * sizeof(half)));
            pipe->InitBuffer(halfOut_, static_cast<uint32_t>(outElems * sizeof(half)));
        }
        if constexpr (sizeof(T) == 8 || groupedRows) {
            constexpr uint32_t words = sizeof(T) == 8 ? 2 : 1;
            if constexpr (matrixOnly && !groupedRows && sizeof(T) == 8) {
                columnGather_ = tilingData->cutColTiles == 1 && tilingData->cutSa <= 3 &&
                    tilingData->totalElems * sizeof(T) >= 64 * 1024 &&
                    tilingData->totalElems * sizeof(T) <= 128 * 1024;
            }
            const uint32_t offsetElems = columnGather_ ?
                static_cast<uint32_t>(tilingData->cutTileRows) : outElems;
            pipe->InitBuffer(gatherOffsets_, offsetElems * words * sizeof(uint32_t));
            InitGather(tilingGm);
        }

    }

    __aicore__ inline void Process()
    {
        if (tiling_->totalElems == 0) {
            DrainOutputSlots();
            return;
        }
        const int64_t rowTiles = tiling_->cutRowTiles;
        const int64_t colTiles = tiling_->cutColTiles;
        const int64_t perL = rowTiles * colTiles;
        int64_t tileStart = blockIdx_ * tiling_->cutTilesPerCore;
        if (blockIdx_ < tiling_->tailCores) {
            tileStart += blockIdx_;
        } else {
            tileStart += tiling_->tailCores;
        }
        int64_t tileEnd = tileStart + tiling_->cutTilesPerCore;
        if (blockIdx_ < tiling_->tailCores) {
            ++tileEnd;
        }
        // A core with one tile cannot overwrite an earlier output allocation.
        if (tileEnd - tileStart > 1) {
            outputSlotCount_ = tiling_->cutOutputBuffers == 2 ? 2 : 1;
            for (int32_t slot = 0; slot < outputSlotCount_; ++slot) {
                outputDone_[slot] =
                    static_cast<event_t>(pipe_->AllocEventID<HardEvent::MTE3_S>());
                outputPending_[slot] = false;
            }
        }
        if constexpr (matrixOnly && !groupedRows && sizeof(T) == 8) {
            if (colTiles == 1) {
                for (int64_t tile = tileStart; tile < tileEnd; ++tile) {
                    ProcessTile(0, tile * tiling_->cutTileRows, 0);
                }
                DrainOutputSlots();
                return;
            }
        }
        for (int64_t tile = tileStart; tile < tileEnd; ++tile) {
            const int64_t l = tile / perL;
            const int64_t rem = tile % perL;
            const int64_t rIdx = rem / colTiles;
            const int64_t cIdx = rem % colTiles;
            ProcessTile(l, rIdx * tiling_->cutTileRows, cIdx * tiling_->cutTileCols);
        }
        DrainOutputSlots();
    }

private:
    __aicore__ inline int32_t WaitOutputReuse(LocalTensor<T> dst)
    {
        int32_t slot = 0;
        if (outputSlotCount_ == 2) {
            const uint64_t address = reinterpret_cast<uint64_t>(dst.GetPhyAddr());
            // Bind completion to the physical allocation returned by the queue.
            if (!outputSlot0Known_) {
                outputSlot0Address_ = address;
                outputSlot0Known_ = true;
            } else if (address != outputSlot0Address_) {
                slot = 1;
            }
        }
        if (outputPending_[slot]) {
            WaitFlag<HardEvent::MTE3_S>(outputDone_[slot]);
            outputPending_[slot] = false;
        }
        return slot;
    }

    __aicore__ inline void DrainOutputSlots()
    {
        for (int32_t slot = 0; slot < outputSlotCount_; ++slot) {
            if (outputPending_[slot]) {
                WaitFlag<HardEvent::MTE3_S>(outputDone_[slot]);
                outputPending_[slot] = false;
            }
            pipe_->ReleaseEventID<HardEvent::MTE3_S>(outputDone_[slot]);
        }
        outputSlotCount_ = 0;
    }

    __aicore__ inline int64_t AxisOffset(int64_t l, int64_t rr, bool inputSide) const
    {
        if constexpr (matrixOnly) {
            return inputSide ? rr : rr * tiling_->cutLa;
        } else {
            int64_t off = 0;
            int64_t rem = rr;
            for (int64_t k = tiling_->cutRestCount - 1; k >= 0; --k) {
                int64_t d = tiling_->cutRestAxis[k];
                if (d > tiling_->cutAxis) {
                    int64_t dim = tiling_->inShape[d];
                    int64_t coord = rem % dim;
                    rem /= dim;
                    off += coord * (inputSide ? tiling_->inStride[d] : tiling_->cutRestMul[k]);
                }
            }
            int64_t lrem = l;
            for (int64_t k = tiling_->cutRestCount - 1; k >= 0; --k) {
                int64_t d = tiling_->cutRestAxis[k];
                if (d < tiling_->cutAxis) {
                    int64_t dim = tiling_->inShape[d];
                    int64_t coord = lrem % dim;
                    lrem /= dim;
                    off += coord * (inputSide ? tiling_->inStride[d] : tiling_->cutRestMul[k]);
                }
            }
            return off;
        }
    }

    __aicore__ inline int64_t InputBase(int64_t l, int64_t rr) const { return AxisOffset(l, rr, true); }
    __aicore__ inline int64_t OutputBase(int64_t l, int64_t rr) const { return AxisOffset(l, rr, false); }

    __aicore__ inline void ProcessTile(int64_t l, int64_t r0, int64_t c0)
    {
        const int64_t rt = tiling_->cutTileRows;
        const int64_t ct = tiling_->cutTileCols;
        const int64_t rtAlign = tiling_->cutTileRowsAlign;
        const int64_t la = tiling_->cutLa;
        const int64_t sa = tiling_->cutSa;
        const int64_t validRows = (la - r0) < rt ? (la - r0) : rt;
        const int64_t validCols = (sa - c0) < ct ? (sa - c0) : ct;
        if (validRows <= 0 || validCols <= 0) {
            return;
        }
        const int64_t srcBaseIn = InputBase(l, c0) + r0 * sa;

        LocalTensor<T> src = inQue_.AllocTensor<T>();
        CopyIn(src, srcBaseIn, validRows, validCols, tiling_->cutTileColsAlign);
        inQue_.EnQue(src);
        LocalTensor<T> dst = outQue_.AllocTensor<T>();
        LocalTensor<T> srcIn = inQue_.DeQue<T>();
        const int32_t outputSlot = WaitOutputReuse(dst);
        const int64_t computeCols = matrixOnly && !groupedRows && sizeof(T) == 8 ? validCols : ct;
        Compute(srcIn, dst, rt, computeCols, rtAlign);
        inQue_.FreeTensor(srcIn);
        outQue_.EnQue(dst);
        LocalTensor<T> dstOut = outQue_.DeQue<T>();
        CopyOut(dstOut, l, r0, c0, validRows, validCols, rt);
        if (outputSlotCount_ != 0) {
            SetFlag<HardEvent::MTE3_S>(outputDone_[outputSlot]);
            outputPending_[outputSlot] = true;
        }
        outQue_.FreeTensor(dstOut);
    }

    __aicore__ inline void CopyIn(LocalTensor<T> inputTile, int64_t srcBase, int64_t validRows, int64_t validCols,
                                  int64_t ct)
    {
        DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        if constexpr (matrixOnly && !groupedRows && sizeof(T) == 8) {
            if (tiling_->cutColTiles == 1 && ct == tiling_->cutSa &&
                tiling_->cutSa * sizeof(T) <= 128) {
                DataCopyExtParams contiguous{
                    1, static_cast<uint32_t>(validRows * validCols * sizeof(T)), 0, 0, 0};
                DataCopyPad(inputTile, xGm_[srcBase], contiguous, padParams);
                return;
            }
        }
        const uint32_t bytes = static_cast<uint32_t>(validCols * sizeof(T));
        const uint32_t paddedBytes = (bytes + 31) / 32 * 32;
        const uint64_t sourceGap = static_cast<uint64_t>(tiling_->cutSa - validCols) * sizeof(T);
        if (sourceGap > 0xffffffffULL) {
            DataCopyExtParams rowParams{1, bytes, 0, 0, 0};
            for (int64_t row = 0; row < validRows; ++row) {
                DataCopyPad(inputTile[row * ct], xGm_[srcBase + row * tiling_->cutSa], rowParams, padParams);
            }
            return;
        }
        DataCopyExtParams params{
            static_cast<uint16_t>(validRows), bytes,
            static_cast<uint32_t>(sourceGap),
            static_cast<uint32_t>((ct * sizeof(T) - paddedBytes) / 32), 0};
        DataCopyPad(inputTile, xGm_[srcBase], params, padParams);
    }

    __aicore__ inline void Compute(LocalTensor<T> src, LocalTensor<T> dst, int64_t rt, int64_t ct, int64_t rtAlign)
    {
        if constexpr (groupedRows) {
            const uint32_t count = static_cast<uint32_t>(rt * ct);
            auto offsets = gatherOffsets_.Get<uint32_t>();
            if constexpr (sizeof(T) == 1) {
                auto input = halfIn_.Get<half>();
                auto output = halfOut_.Get<half>();
                Cast(input, src, RoundMode::CAST_NONE,
                     static_cast<uint32_t>(rt * tiling_->cutTileColsAlign));
                PipeBarrier<PIPE_V>();
                Gather(output, input, offsets, 0, count);
                PipeBarrier<PIPE_V>();
                Cast(dst, output, RoundMode::CAST_RINT, count);
            } else if constexpr (sizeof(T) == 2) {
                Gather(dst.template ReinterpretCast<uint16_t>(), src.template ReinterpretCast<uint16_t>(),
                       offsets, 0, count);
            } else {
                constexpr uint32_t words = sizeof(T) == 8 ? 2 : 1;
                Gather(dst.template ReinterpretCast<uint32_t>(), src.template ReinterpretCast<uint32_t>(),
                       offsets, 0, count * words);
            }
            return;
        }
        if constexpr (sizeof(T) == 1) {
            Compute8(src, dst, rt, ct, rtAlign);
        } else if constexpr (sizeof(T) == 2) {
            // bf16/int16/uint16/half 统一按 uint16_t 位视图转置（纯位搬运，规避 dtype 特化差异）
            Transpose16U16(src.template ReinterpretCast<uint16_t>(), dst.template ReinterpretCast<uint16_t>(),
                           rt, ct, tiling_->cutTileColsAlign);
        } else if constexpr (sizeof(T) == 4) {
            Transpose32(src, dst, rt, ct, tiling_->cutTileColsAlign);
        } else {
            if constexpr (matrixOnly && !groupedRows) {
                if (columnGather_) {
                    auto source = src.template ReinterpretCast<uint32_t>();
                    auto output = dst.template ReinterpretCast<uint32_t>();
                    auto offsets = gatherOffsets_.Get<uint32_t>();
                    const uint32_t rowWords = static_cast<uint32_t>(rt * 2);
                    for (uint32_t col = 0; col < static_cast<uint32_t>(ct); ++col) {
                        Gather(output[col * rowWords], source, offsets,
                               col * sizeof(T), rowWords);
                    }
                    return;
                }
            }
            Gather(dst.template ReinterpretCast<uint32_t>(), src.template ReinterpretCast<uint32_t>(),
                   gatherOffsets_.Get<uint32_t>(), 0, static_cast<uint32_t>(rt * ct * 2));
        }
    }

    __aicore__ inline void InitGather(GM_ADDR tilingGm)
    {
        const int32_t rows = static_cast<int32_t>(tiling_->cutTileRows);
        int32_t channels = 1;
        if constexpr (groupedRows) {
            channels = static_cast<int32_t>(tiling_->rowLen);
        }
        int32_t cols = static_cast<int32_t>(tiling_->cutTileCols) / channels;
        if constexpr (matrixOnly && !groupedRows && sizeof(T) == 8) {
            if (tiling_->cutSa < cols) {
                cols = static_cast<int32_t>(tiling_->cutSa);
            }
        }
        const int32_t words = rows * channels * (sizeof(T) == 8 ? 2 : 1);
        const int32_t groupBytes = channels * (sizeof(T) == 1 ? 2 : sizeof(T));
        auto offsets = gatherOffsets_.Get<int32_t>();
        LoadGatherSeed(pipe_, tilingGm, offsets, static_cast<uint32_t>(words));
        if (columnGather_) {
            return;
        }
        for (int32_t filled = 1; filled < cols; filled *= 2) {
            const int32_t groups = (cols - filled < filled) ? cols - filled : filled;
            Adds(offsets[filled * words], offsets, filled * groupBytes, static_cast<uint32_t>(groups * words));
            PipeBarrier<PIPE_V>();
        }
    }

    // Repeat along the longer tile dimension to reduce address-list setup.
    __aicore__ inline void Transpose16U16(LocalTensor<uint16_t> src, LocalTensor<uint16_t> dst,
                                        int64_t rt, int64_t ct, int64_t inputPitch)
    {
        TransDataTo5HDParams params;
        params.dstHighHalf = false;
        params.srcHighHalf = false;
        if (ct > rt) {
            for (int64_t row = 0; row < rt; row += CUT_TRANSELEM) {
                for (int64_t col = 0; col < ct; col += 255 * CUT_TRANSELEM) {
                    const int64_t remaining = (ct - col) / CUT_TRANSELEM;
                    params.repeatTimes = static_cast<uint8_t>(remaining < 255 ? remaining : 255);
                    params.dstRepStride = params.repeatTimes == 1 ? 0 : static_cast<uint16_t>(rt);
                    params.srcRepStride = params.repeatTimes == 1 ? 0 : 1;
                    uint64_t srcList[CUT_TRANSELEM];
                    uint64_t dstList[CUT_TRANSELEM];
                    for (int64_t i = 0; i < CUT_TRANSELEM; ++i) {
                        srcList[i] = reinterpret_cast<uint64_t>(src[(row + i) * inputPitch + col].GetPhyAddr());
                        dstList[i] = reinterpret_cast<uint64_t>(dst[(col + i) * rt + row].GetPhyAddr());
                    }
                    TransDataTo5HD<uint16_t>(dstList, srcList, params);
                }
            }
            return;
        }
        params.repeatTimes = static_cast<uint8_t>(rt / CUT_TRANSELEM);
        params.dstRepStride = (params.repeatTimes == 1) ? 0 : 1;
        params.srcRepStride = (params.repeatTimes == 1) ? 0 : static_cast<uint16_t>(inputPitch);
        for (int64_t j = 0; j < ct / CUT_TRANSELEM; ++j) {
            uint64_t srcList[CUT_TRANSELEM];
            for (int64_t i = 0; i < CUT_TRANSELEM; ++i) {
                srcList[i] = reinterpret_cast<uint64_t>(src[i * inputPitch + j * CUT_TRANSELEM].GetPhyAddr());
            }
            uint64_t dstList[CUT_TRANSELEM];
            for (int64_t i = 0; i < CUT_TRANSELEM; ++i) {
                dstList[i] = reinterpret_cast<uint64_t>(dst[(i + j * CUT_TRANSELEM) * rt].GetPhyAddr());
            }
            TransDataTo5HD<uint16_t>(dstList, srcList, params);
        }
    }

    // 32-bit：一个 32B block 8 个元素，dst 每行拆成前后两个 8 元素半区
    __aicore__ inline void Transpose32(LocalTensor<T> src, LocalTensor<T> dst,
                                     int64_t rt, int64_t ct, int64_t inputPitch)
    {
        constexpr int64_t blockElem = CUT_BLOCK_BYTES / sizeof(T);   // 8
        constexpr int64_t dstStrideFactor = 2;
        TransDataTo5HDParams params;
        params.dstHighHalf = false;
        params.srcHighHalf = false;
        if (ct / blockElem > rt / CUT_TRANSELEM) {
            for (int64_t row = 0; row < rt; row += CUT_TRANSELEM) {
                for (int64_t col = 0; col < ct; col += 255 * blockElem) {
                    const int64_t remaining = (ct - col) / blockElem;
                    params.repeatTimes = static_cast<uint8_t>(remaining < 255 ? remaining : 255);
                    params.dstRepStride = params.repeatTimes == 1 ? 0 : static_cast<uint16_t>(rt);
                    params.srcRepStride = params.repeatTimes == 1 ? 0 : 1;
                    uint64_t srcList[CUT_TRANSELEM];
                    uint64_t dstList[CUT_TRANSELEM];
                    for (int64_t i = 0; i < CUT_TRANSELEM; ++i) {
                        srcList[i] = reinterpret_cast<uint64_t>(src[(row + i) * inputPitch + col].GetPhyAddr());
                    }
                    for (int64_t k = 0; k < CUT_TRANSELEM / dstStrideFactor; ++k) {
                        dstList[dstStrideFactor * k] =
                            reinterpret_cast<uint64_t>(dst[(col + k) * rt + row].GetPhyAddr());
                        dstList[dstStrideFactor * k + 1] =
                            reinterpret_cast<uint64_t>(dst[(col + k) * rt + row + blockElem].GetPhyAddr());
                    }
                    TransDataTo5HD<T>(dstList, srcList, params);
                }
            }
            return;
        }
        params.repeatTimes = static_cast<uint8_t>(rt / CUT_TRANSELEM);
        params.dstRepStride = (params.repeatTimes == 1) ? 0 : dstStrideFactor;
        params.srcRepStride = (params.repeatTimes == 1) ? 0 : static_cast<uint16_t>(inputPitch / blockElem * CUT_TRANSELEM);
        for (int64_t j = 0; j < ct / blockElem; ++j) {
            uint64_t srcList[CUT_TRANSELEM];
            for (int64_t i = 0; i < CUT_TRANSELEM; ++i) {
                srcList[i] = reinterpret_cast<uint64_t>(src[i * inputPitch + j * blockElem].GetPhyAddr());
            }
            uint64_t dstList[CUT_TRANSELEM];
            for (int64_t k = 0; k < CUT_TRANSELEM / dstStrideFactor; ++k) {
                dstList[dstStrideFactor * k] =
                    reinterpret_cast<uint64_t>(dst[(k + j * blockElem) * rt].GetPhyAddr());
                dstList[dstStrideFactor * k + 1] =
                    reinterpret_cast<uint64_t>(dst[(k + j * blockElem) * rt + blockElem].GetPhyAddr());
            }
            TransDataTo5HD<T>(dstList, srcList, params);
        }
    }

    // 8-bit：整块 Cast 到 half（值域精确）→ 16-bit 转置 → Cast 回
    __aicore__ inline void Compute8(LocalTensor<T> src, LocalTensor<T> dst, int64_t rt, int64_t ct, int64_t rtAlign)
    {
        LocalTensor<half> hIn = halfIn_.Get<half>();
        LocalTensor<half> hOut = halfOut_.Get<half>();
        const int64_t inCount = rt * ct;
        const int64_t outCount = ct * rtAlign;
        Cast(hIn, src, RoundMode::CAST_NONE, static_cast<uint32_t>(inCount));
        PipeBarrier<PIPE_V>();
        Transpose16Half(hIn, hOut, rt, ct);
        PipeBarrier<PIPE_V>();
        Cast(dst, hOut, RoundMode::CAST_RINT, static_cast<uint32_t>(outCount));
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void Transpose16Half(LocalTensor<half> src, LocalTensor<half> dst, int64_t rt, int64_t ct)
    {
        Transpose16U16(src.ReinterpretCast<uint16_t>(), dst.ReinterpretCast<uint16_t>(), rt, ct, ct);
    }

    __aicore__ inline void CopyOut(LocalTensor<T> dst, int64_t l, int64_t r0, int64_t c0, int64_t validRows,
                                   int64_t validCols, int64_t rt)
    {
        CopyOutRows<groupedRows>(dst, l, r0, c0, validRows, validCols, rt);
    }

    template <bool blockRows>
    __aicore__ inline void CopyOutRows(LocalTensor<T> dst, int64_t l, int64_t r0, int64_t c0, int64_t validRows,
                                     int64_t validCols, int64_t rt)
    {
        int64_t channels = 1;
        if constexpr (blockRows) {
            channels = tiling_->rowLen;
        }
        const uint32_t bytes = static_cast<uint32_t>(validRows * channels * sizeof(T));
        const uint32_t sourceGap = static_cast<uint32_t>((rt * channels * sizeof(T) - (bytes + 31) / 32 * 32) / 32);
        if constexpr (matrixOnly && !blockRows && sizeof(T) == 8) {
            const uint64_t gap = static_cast<uint64_t>(tiling_->cutLa - validRows) * sizeof(T);
            if (gap <= 0xffffffffULL) {
                DataCopyExtParams params{
                    static_cast<uint16_t>(validCols), bytes, sourceGap, static_cast<uint32_t>(gap), 0};
                DataCopyPad(yGm_[c0 * tiling_->cutLa + r0], dst, params);
                return;
            }
        }
        int64_t lastDim = tiling_->cutSa;
        if constexpr (!matrixOnly) {
            lastDim = tiling_->inShape[tiling_->rank - (blockRows ? 2 : 1)];
        }
        const int64_t columns = validCols / channels;
        int64_t column = 0;
        while (column < columns) {
            // Within one input last-axis row the output stride is constant.
            int64_t run = lastDim - (c0 / channels + column) % lastDim;
            if (run > columns - column) {
                run = columns - column;
            }
            const int64_t base = OutputBase(l, c0 + column * channels) + r0 * channels;
            uint32_t destinationGap = 0;
            if (run > 1) {
                const int64_t delta = OutputBase(l, c0 + (column + 1) * channels) + r0 * channels - base;
                const uint64_t gap = static_cast<uint64_t>(delta - validRows * channels) * sizeof(T);
                if (gap > 0xffffffffULL) {
                    run = 1;
                } else {
                    destinationGap = static_cast<uint32_t>(gap);
                }
            }
            DataCopyExtParams params{static_cast<uint16_t>(run), bytes, sourceGap, destinationGap, 0};
            DataCopyPad(yGm_[base], dst[column * rt * channels], params);
            column += run;
        }
    }

private:
    TPipe* pipe_ = nullptr;
    TQue<TPosition::VECIN, 1> inQue_;
    TQue<TPosition::VECOUT, 1> outQue_;
    TBuf<TPosition::VECCALC> halfIn_;
    TBuf<TPosition::VECCALC> halfOut_;
    TBuf<TPosition::VECCALC> gatherOffsets_;
    GlobalTensor<T> xGm_;
    GlobalTensor<T> yGm_;
    const Plan* tiling_ = nullptr;
    bool columnGather_ = false;
    int64_t blockIdx_ = 0;
    int32_t outputSlotCount_ = 0;
    event_t outputDone_[2] = {};
    bool outputPending_[2] = {false, false};
    uint64_t outputSlot0Address_ = 0;
    bool outputSlot0Known_ = false;
};

}  // namespace NsConfusionTransposeD
#endif  // CONFUSIONTRANSPOSED_CUT_H


namespace NsConfusionTransposeD {

using namespace AscendC;

constexpr int32_t CTD_MODE_COPY = 0;
constexpr int32_t CTD_MODE_N_LAST = 1;
constexpr int32_t CTD_MODE_CUT = 2;
constexpr int32_t CTD_MODE_PACKED = 4;
constexpr int64_t CTD_MAX_BLOCK_COUNT = 4095;

template <typename T, bool copyOnly>
class ConfusionTransposeDSmall {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR tiling)
    {
        auto* data = reinterpret_cast<__gm__ ConfusionTransposeDSmallTilingData*>(tiling);
        count_ = data->totalElems;
        units_ = data->unitCount;
        xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x), count_);
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y), count_);
        offsetsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(tiling) + 8, units_);
        const uint32_t bytes = (count_ * sizeof(T) + 31) / 32 * 32;
        if constexpr (copyOnly) {
            pipe_.InitBuffer(copyQue_, 1, bytes);
            return;
        }
        pipe_.InitBuffer(inQue_, 1, bytes);
        pipe_.InitBuffer(outQue_, 1, bytes);
        pipe_.InitBuffer(offsetQue_, 1, (units_ * 4 + 31) / 32 * 32);
        if constexpr (sizeof(T) == 1) {
            pipe_.InitBuffer(halfIn_, (count_ * 2 + 31) / 32 * 32);
            pipe_.InitBuffer(halfOut_, (count_ * 2 + 31) / 32 * 32);
        }
    }

    __aicore__ inline void Process()
    {
        if constexpr (copyOnly) {
            auto input = copyQue_.template AllocTensor<T>();
            DataCopyExtParams params{1, static_cast<uint32_t>(count_ * sizeof(T)), 0, 0, 0};
            DataCopyPadExtParams<T> padding{false, 0, 0, 0};
            DataCopyPad(input, xGm_, params, padding);
            copyQue_.EnQue(input);
            auto output = copyQue_.template DeQue<T>();
            DataCopyPad(yGm_, output, params);
            copyQue_.FreeTensor(output);
            return;
        }
        auto offsets = offsetQue_.AllocTensor<uint32_t>();
        DataCopyExtParams offsetParams{1, units_ * 4, 0, 0, 0};
        DataCopyPadExtParams<uint32_t> offsetPadding{false, 0, 0, 0};
        DataCopyPad(offsets, offsetsGm_, offsetParams, offsetPadding);
        offsetQue_.EnQue(offsets);
        auto input = inQue_.AllocTensor<T>();
        DataCopyExtParams dataParams{1, static_cast<uint32_t>(count_ * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> padding{false, 0, 0, 0};
        DataCopyPad(input, xGm_, dataParams, padding);
        inQue_.EnQue(input);
        input = inQue_.DeQue<T>();
        offsets = offsetQue_.DeQue<uint32_t>();
        auto output = outQue_.AllocTensor<T>();
        if constexpr (sizeof(T) == 1) {
            auto halfInput = halfIn_.Get<half>();
            auto halfOutput = halfOut_.Get<half>();
            Cast(halfInput, input, RoundMode::CAST_NONE, count_);
            PipeBarrier<PIPE_V>();
            Gather(halfOutput, halfInput, offsets, 0, count_);
            PipeBarrier<PIPE_V>();
            Cast(output, halfOutput, RoundMode::CAST_RINT, count_);
        } else if constexpr (sizeof(T) == 2) {
            Gather(output.template ReinterpretCast<uint16_t>(), input.template ReinterpretCast<uint16_t>(),
                   offsets, 0, units_);
        } else {
            Gather(output.template ReinterpretCast<uint32_t>(), input.template ReinterpretCast<uint32_t>(),
                   offsets, 0, units_);
        }
        outQue_.EnQue(output);
        inQue_.FreeTensor(input);
        offsetQue_.FreeTensor(offsets);
        output = outQue_.DeQue<T>();
        DataCopyPad(yGm_, output, dataParams);
        outQue_.FreeTensor(output);
    }

private:
    TPipe pipe_;
    TQueBind<QuePosition::VECIN, QuePosition::VECOUT, 1> copyQue_;
    TQue<TPosition::VECIN, 1> inQue_;
    TQue<TPosition::VECIN, 1> offsetQue_;
    TQue<TPosition::VECOUT, 1> outQue_;
    TBuf<TPosition::VECCALC> halfIn_;
    TBuf<TPosition::VECCALC> halfOut_;
    GlobalTensor<T> xGm_;
    GlobalTensor<T> yGm_;
    GlobalTensor<uint32_t> offsetsGm_;
    uint32_t count_ = 0;
    uint32_t units_ = 0;
};

template <typename T, bool native = false>
class ConfusionTransposeDPacked {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const ConfusionTransposeDPackedTilingData* td,
                               TPipe* pipe, GM_ADDR tilingGm)
    {
        td_ = td;
        outputPipe_ = pipe;
        x_.SetGlobalBuffer((__gm__ T*)x, td->totalElems);
        y_.SetGlobalBuffer((__gm__ T*)y, td->totalElems);
        const uint32_t count = static_cast<uint32_t>(td->cutLa * td->cutTileCols);
        const uint32_t inputCount = static_cast<uint32_t>(td->cutLa * td->cutTileColsAlign);
        pipe->InitBuffer(input_, td->cutInputBuffers, inputCount * sizeof(T));
        pipe->InitBuffer(output_, td->cutOutputBuffers, count * sizeof(T));
        if constexpr (native) {
            pipe->InitBuffer(offset_, td_->packedRepeatRows * sizeof(uint32_t));
            LoadGatherSeed<HardEvent::MTE2_S>(pipe, tilingGm, offset_.Get<int32_t>(), td_->packedRepeatRows);
            return;
        }
        pipe->InitBuffer(offset_, count * words_ * sizeof(uint32_t));
        auto offsets = offset_.Get<int32_t>();
        const int64_t rows = td_->cutLa;
        const int64_t cols = td_->cutTileCols;
        const uint32_t rowWords = static_cast<uint32_t>(rows * words_);
        LoadGatherSeed(pipe, tilingGm, offsets, rowWords);
        for (int32_t filled = 1; filled < cols; filled *= 2) {
            const int32_t groups = (cols - filled < filled) ? static_cast<int32_t>(cols - filled) : filled;
            Adds(offsets[filled * rowWords], offsets, static_cast<int32_t>(filled * sizeof(T)),
                 static_cast<uint32_t>(groups) * rowWords);
            PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void Process()
    {
        const int64_t block = GetBlockIdx();
        const int64_t start = block * td_->cutTilesPerCore +
                              ((block < td_->tailCores) ? block : td_->tailCores);
        const int64_t end = start + td_->cutTilesPerCore + (block < td_->tailCores ? 1 : 0);
        const int64_t last = td_->inShape[td_->rank - 1];
        const int64_t rows = td_->cutLa;
        const int64_t cols = td_->cutTileCols;
        const uint32_t slotCapacity = td_->cutOutputBuffers;
        event_t outputDone[2];
        uint64_t outputAddress[2] = {0, 0};
        bool outputPending[2] = {false, false};
        uint32_t outputSlots = 0;
        for (uint32_t slot = 0; slot < slotCapacity; ++slot) {
            outputDone[slot] = static_cast<event_t>(outputPipe_->AllocEventID<HardEvent::MTE3_S>());
        }
        for (int64_t tile = start; tile < end; ++tile) {
            const int64_t col = tile % td_->cutColTiles * cols;
            const int64_t inputBase = tile / td_->cutColTiles * last + col;
            const int64_t valid = (last - col < cols) ? last - col : cols;
            auto src = input_.template AllocTensor<T>();
            const uint32_t rowBytes = static_cast<uint32_t>(valid * sizeof(T));
            const uint32_t paddedBytes = (rowBytes + 31) / 32 * 32;
            DataCopyExtParams inParams{static_cast<uint16_t>(rows), rowBytes,
                static_cast<uint32_t>((td_->cutSa - valid) * sizeof(T)),
                static_cast<uint32_t>((td_->cutTileColsAlign * sizeof(T) - paddedBytes) / 32), 0};
            DataCopyPadExtParams<T> pad{false, 0, 0, 0};
            DataCopyPad(src, x_[inputBase], inParams, pad);
            input_.EnQue(src);
            src = input_.template DeQue<T>();
            auto dst = output_.template AllocTensor<T>();
            const uint64_t address = reinterpret_cast<uint64_t>(dst.GetPhyAddr());
            uint32_t slot = 0;
            while (slot < outputSlots && outputAddress[slot] != address) {
                ++slot;
            }
            if (slot == outputSlots) {
                outputAddress[slot] = address;
                ++outputSlots;
            }
            // Acquire completion before any vector write to this allocation.
            if (outputPending[slot]) {
                WaitFlag<HardEvent::MTE3_S>(outputDone[slot]);
                outputPending[slot] = false;
            }
            if constexpr (native) {
                if constexpr (sizeof(T) == 2) {
                    TransposePacked(src.template ReinterpretCast<uint16_t>(), dst.template ReinterpretCast<uint16_t>());
                } else {
                    TransposePacked(src.template ReinterpretCast<uint32_t>(), dst.template ReinterpretCast<uint32_t>());
                }
            } else if constexpr (sizeof(T) == 2) {
                Gather(dst.template ReinterpretCast<uint16_t>(), src.template ReinterpretCast<uint16_t>(),
                       offset_.Get<uint32_t>(), 0, static_cast<uint32_t>(valid * rows));
            } else {
                Gather(dst.template ReinterpretCast<uint32_t>(), src.template ReinterpretCast<uint32_t>(),
                       offset_.Get<uint32_t>(), 0, static_cast<uint32_t>(valid * rows * words_));
            }
            input_.FreeTensor(src);
            output_.EnQue(dst);
            dst = output_.template DeQue<T>();
            const int64_t outputDelta = td_->cutRestMul[td_->rank - 1];
            int64_t remaining = inputBase;
            int64_t outputBase = 0;
            for (int64_t d = static_cast<int64_t>(td_->rank) - 1; d >= 0; --d) {
                outputBase += (remaining % td_->inShape[d]) * td_->cutRestMul[d];
                remaining /= td_->inShape[d];
            }
            DataCopyExtParams outParams{static_cast<uint16_t>(valid),
                static_cast<uint32_t>(rows * sizeof(T)), 0,
                static_cast<uint32_t>((outputDelta - rows) * sizeof(T)), 0};
            DataCopyPad(y_[outputBase], dst, outParams);
            SetFlag<HardEvent::MTE3_S>(outputDone[slot]);
            outputPending[slot] = true;
            output_.FreeTensor(dst);
        }
        for (uint32_t slot = 0; slot < slotCapacity; ++slot) {
            if (outputPending[slot]) {
                WaitFlag<HardEvent::MTE3_S>(outputDone[slot]);
                outputPending[slot] = false;
            }
            outputPipe_->ReleaseEventID<HardEvent::MTE3_S>(outputDone[slot]);
        }
    }

private:
    template <typename Storage>
    __aicore__ inline void TransposePacked(LocalTensor<Storage> src, LocalTensor<Storage> dst)
    {
        constexpr uint32_t blockElems = 32 / sizeof(Storage);
        const uint32_t rows = static_cast<uint32_t>(td_->cutLa);
        const uint32_t cols = static_cast<uint32_t>(td_->cutTileCols);
        const uint32_t pitch = static_cast<uint32_t>(td_->cutTileColsAlign);
        const uint32_t columnBlocks = cols / blockElems;
        if (columnBlocks > td_->packedRepeatCount && columnBlocks <= 255) {
            TransposePackedColumns(src, dst, columnBlocks);
            return;
        }
        auto sourceOffsets = offset_.Get<uint32_t>();
        TransDataTo5HDParams params;
        params.dstHighHalf = false;
        params.srcHighHalf = false;
        params.repeatTimes = static_cast<uint8_t>(td_->packedRepeatCount);
        // Each repeat advances one input-prefix row and one output-prefix group.
        params.dstRepStride = params.repeatTimes == 1 ? 0 : td_->packedRepeatRows / blockElems;
        params.srcRepStride = params.repeatTimes == 1 ? 0 : pitch / blockElems;
        for (uint32_t group = 0; group < td_->packedRepeatRows; group += 16) {
            uint32_t sourceElements[16];
            for (uint32_t row = 0; row < 16; ++row) {
                // Metadata only; Init waits for MTE2_S before these scalar reads.
                sourceElements[row] = sourceOffsets.GetValue(group + row) / sizeof(Storage);
            }
            for (uint32_t col = 0; col < cols; col += blockElems) {
                uint64_t srcList[16];
                uint64_t dstList[16];
                for (uint32_t row = 0; row < 16; ++row) {
                    srcList[row] = reinterpret_cast<uint64_t>(src[sourceElements[row] + col].GetPhyAddr());
                }
                if constexpr (sizeof(Storage) == 2) {
                    for (uint32_t row = 0; row < 16; ++row) {
                        dstList[row] = reinterpret_cast<uint64_t>(dst[(col + row) * rows + group].GetPhyAddr());
                    }
                } else {
                    for (uint32_t row = 0; row < 8; ++row) {
                        dstList[2 * row] =
                            reinterpret_cast<uint64_t>(dst[(col + row) * rows + group].GetPhyAddr());
                        dstList[2 * row + 1] =
                            reinterpret_cast<uint64_t>(dst[(col + row) * rows + group + 8].GetPhyAddr());
                    }
                }
                TransDataTo5HD<Storage>(dstList, srcList, params);
            }
        }
    }

    template <typename Storage>
    __aicore__ inline void TransposePackedColumns(LocalTensor<Storage> src, LocalTensor<Storage> dst,
                                                 uint32_t columnBlocks)
    {
        const uint32_t rows = static_cast<uint32_t>(td_->cutLa);
        const uint32_t pitch = static_cast<uint32_t>(td_->cutTileColsAlign);
        const uint32_t repeatRows = td_->packedRepeatRows;
        auto sourceOffsets = offset_.Get<uint32_t>();
        TransDataTo5HDParams params;
        params.dstHighHalf = false;
        params.srcHighHalf = false;
        params.repeatTimes = static_cast<uint8_t>(columnBlocks);
        params.dstRepStride = params.repeatTimes == 1 ? 0 : static_cast<uint16_t>(rows);
        params.srcRepStride = params.repeatTimes == 1 ? 0 : 1;
        for (uint32_t group = 0; group < repeatRows; group += 16) {
            uint32_t sourceElements[16];
            for (uint32_t row = 0; row < 16; ++row) {
                sourceElements[row] = sourceOffsets.GetValue(group + row) / sizeof(Storage);
            }
            for (uint32_t prefix = 0; prefix < td_->packedRepeatCount; ++prefix) {
                const uint32_t outputGroup = prefix * repeatRows + group;
                uint64_t srcList[16];
                uint64_t dstList[16];
                for (uint32_t row = 0; row < 16; ++row) {
                    srcList[row] =
                        reinterpret_cast<uint64_t>(src[sourceElements[row] + prefix * pitch].GetPhyAddr());
                }
                if constexpr (sizeof(Storage) == 2) {
                    for (uint32_t row = 0; row < 16; ++row) {
                        dstList[row] = reinterpret_cast<uint64_t>(dst[row * rows + outputGroup].GetPhyAddr());
                    }
                } else {
                    for (uint32_t row = 0; row < 8; ++row) {
                        dstList[2 * row] =
                            reinterpret_cast<uint64_t>(dst[row * rows + outputGroup].GetPhyAddr());
                        dstList[2 * row + 1] =
                            reinterpret_cast<uint64_t>(dst[row * rows + outputGroup + 8].GetPhyAddr());
                    }
                }
                TransDataTo5HD<Storage>(dstList, srcList, params);
            }
        }
    }

    static constexpr int32_t words_ = sizeof(T) == 8 ? 2 : 1;
    TQue<TPosition::VECIN, 1> input_;
    TQue<TPosition::VECOUT, 1> output_;
    TBuf<TPosition::VECCALC> offset_;
    GlobalTensor<T> x_;
    GlobalTensor<T> y_;
    const ConfusionTransposeDPackedTilingData* td_ = nullptr;
    TPipe* outputPipe_ = nullptr;
};

template <typename T>
class ConfusionTransposeDNLast {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const ConfusionTransposeDNLastTilingData* tilingData)
    {
        tiling_ = tilingData;
        blockIdx_ = static_cast<int64_t>(GetBlockIdx());
        xGm_.SetGlobalBuffer((__gm__ T*)x, tilingData->totalElems);
        yGm_.SetGlobalBuffer((__gm__ T*)y, tilingData->totalElems);
        pipe_.InitBuffer(que_, tilingData->buffers, static_cast<uint32_t>(tilingData->ubElem * sizeof(T)));
    }

    __aicore__ inline void Process()
    {
        if (tiling_->totalElems == 0) {
            return;
        }
        if (TryProcessSourceLinear()) {
            return;
        }
        ProcessRows();
    }

private:
    __aicore__ inline bool TryProcessSourceLinear()
    {
        const int64_t rank = static_cast<int64_t>(tiling_->rank);
        const int64_t rowLen = tiling_->rowLen;
        if (rank < 2 || rank > CTD_MAX_DIM - 1 || rowLen <= 0 || tiling_->buffers != 2) {
            return false;
        }
        const int64_t rowBytes = rowLen * static_cast<int64_t>(sizeof(T));
        if (rowBytes < 256 || rowBytes > 1024 || rowBytes % 32 != 0 ||
            tiling_->totalElems < (16 * 1024 * 1024) / static_cast<int64_t>(sizeof(T))) {
            return false;
        }

        // [prefix, slow, fast, row] -> [prefix, fast, slow, row].
        const int64_t fastRows = tiling_->rowShape[rank - 2];
        const int64_t slowRows = tiling_->rowShape[rank - 1];
        if (fastRows < 16 || slowRows < 2 || tiling_->rowStride[rank - 2] != rowLen ||
            tiling_->rowStride[rank - 1] != fastRows * rowLen) {
            return false;
        }
        const int64_t planeRows = slowRows * fastRows;
        int64_t expectedStride = planeRows * rowLen;
        for (int64_t axis = rank - 3; axis >= 0; --axis) {
            if (tiling_->rowStride[axis] != expectedStride) {
                return false;
            }
            expectedStride *= tiling_->rowShape[axis];
        }
        if (expectedStride != tiling_->totalElems) {
            return false;
        }
        const int64_t destinationGap = (slowRows - 1) * rowBytes;
        if (destinationGap > 0xffffffffLL) {
            return false;
        }

        int64_t capacity = tiling_->ubElem / rowLen;
        if (capacity > CTD_MAX_BLOCK_COUNT) {
            capacity = CTD_MAX_BLOCK_COUNT;
        }
        const int64_t byteLimitRows = 0x1fffffLL / rowBytes;
        if (capacity > byteLimitRows) {
            capacity = byteLimitRows;
        }
        if (capacity < fastRows) {
            return false;
        }
        const int64_t batchRows = capacity / fastRows * fastRows;
        if (tiling_->rowsPerCore <= batchRows) {
            return false;
        }
        ProcessSourceLinear(fastRows, slowRows, batchRows, destinationGap);
        return true;
    }

    __aicore__ inline void ProcessSourceLinear(int64_t fastRows, int64_t slowRows,
                                              int64_t batchRows, int64_t destinationGap)
    {
        int64_t rowStart = blockIdx_ * tiling_->rowsPerCore;
        rowStart += blockIdx_ < tiling_->tailCores ? blockIdx_ : tiling_->tailCores;
        const int64_t rowEnd = rowStart + tiling_->rowsPerCore +
                               (blockIdx_ < tiling_->tailCores ? 1 : 0);
        const int64_t rowLen = tiling_->rowLen;
        const uint32_t rowBytes = static_cast<uint32_t>(rowLen * sizeof(T));
        const int64_t planeRows = slowRows * fastRows;
        DataCopyPadExtParams<T> padParams{false, 0, 0, 0};

        // Input-row ownership maps bijectively to aligned output rows.
        int64_t row = rowStart;
        while (row < rowEnd) {
            int64_t count = batchRows;
            const int64_t fastOffset = row % fastRows;
            if (fastOffset != 0) {
                count = fastRows - fastOffset;
            }
            if (count > rowEnd - row) {
                count = rowEnd - row;
            }
            LocalTensor<T> local = que_.AllocTensor<T>();
            DataCopyExtParams inParams{1, static_cast<uint32_t>(count * rowBytes), 0, 0, 0};
            DataCopyPad(local, xGm_[row * rowLen], inParams, padParams);
            que_.EnQue(local);
            LocalTensor<T> out = que_.DeQue<T>();

            int64_t consumed = 0;
            while (consumed < count) {
                const int64_t inputRow = row + consumed;
                const int64_t plane = inputRow / planeRows;
                const int64_t inner = inputRow % planeRows;
                const int64_t slow = inner / fastRows;
                const int64_t fast = inner % fastRows;
                int64_t run = fastRows - fast;
                if (run > count - consumed) {
                    run = count - consumed;
                }
                const int64_t dstRow = plane * planeRows + fast * slowRows + slow;
                DataCopyExtParams outParams{static_cast<uint16_t>(run), rowBytes, 0,
                    static_cast<uint32_t>(destinationGap), 0};
                DataCopyPad(yGm_[dstRow * rowLen], out[consumed * rowLen], outParams);
                consumed += run;
            }
            que_.FreeTensor(out);
            row += count;
        }
    }

    __aicore__ inline void CopySeg(int64_t srcElem, int64_t dstElem, int64_t len)
    {
        const uint32_t bytes = static_cast<uint32_t>(len * static_cast<int64_t>(sizeof(T)));
        LocalTensor<T> local = que_.AllocTensor<T>();
        DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        DataCopyExtParams inParams{1, bytes, 0, 0, 0};
        DataCopyPad(local, xGm_[srcElem], inParams, padParams);
        que_.EnQue(local);
        LocalTensor<T> out = que_.DeQue<T>();
        DataCopyExtParams outParams{1, bytes, 0, 0, 0};
        DataCopyPad(yGm_[dstElem], out, outParams);
        que_.FreeTensor(out);
    }

    __aicore__ inline int64_t RowSrc(int64_t row) const
    {
        int64_t rem = row;
        int64_t src = 0;
        for (int64_t k = static_cast<int64_t>(tiling_->rank) - 1; k >= 0; --k) {
            const int64_t dim = tiling_->rowShape[k];
            const int64_t coord = rem % dim;
            rem /= dim;
            src += coord * tiling_->rowStride[k];
        }
        return src;
    }

    __aicore__ inline void CopyRows(int64_t srcElem, int64_t dstElem, int64_t rows, int64_t srcGapBytes)
    {
        const uint32_t rowBytes = static_cast<uint32_t>(tiling_->rowLen * static_cast<int64_t>(sizeof(T)));
        LocalTensor<T> local = que_.AllocTensor<T>();
        DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        DataCopyExtParams inParams{static_cast<uint16_t>(rows), rowBytes, static_cast<uint32_t>(srcGapBytes), 0, 0};
        DataCopyPad(local, xGm_[srcElem], inParams, padParams);
        que_.EnQue(local);
        LocalTensor<T> out = que_.DeQue<T>();
        DataCopyExtParams outParams{1, static_cast<uint32_t>(rows * rowBytes), 0, 0, 0};
        if (rowBytes % 32 != 0) {
            outParams.blockCount = static_cast<uint16_t>(rows);
            outParams.blockLen = rowBytes;
        }
        DataCopyPad(yGm_[dstElem], out, outParams);
        que_.FreeTensor(out);
    }

    __aicore__ inline void ProcessRows()
    {
        int64_t rowStart = blockIdx_ * tiling_->rowsPerCore;
        if (blockIdx_ < tiling_->tailCores) {
            rowStart += blockIdx_;
        } else {
            rowStart += tiling_->tailCores;
        }
        int64_t rowEnd = rowStart + tiling_->rowsPerCore;
        if (blockIdx_ < tiling_->tailCores) {
            ++rowEnd;
        }
        const int64_t rowLen = tiling_->rowLen;
        const int64_t rowBytes = rowLen * static_cast<int64_t>(sizeof(T));
        const int64_t rowPitch = (rowBytes + 31) / 32 * 32;
        const int64_t bufferBytes = tiling_->ubElem * static_cast<int64_t>(sizeof(T));
        int64_t maxBatch = bufferBytes / rowPitch;
        if (maxBatch < 1) {
            maxBatch = 1;
        }
        if (maxBatch > CTD_MAX_BLOCK_COUNT) {
            maxBatch = CTD_MAX_BLOCK_COUNT;
        }
        const bool canBatch = rowPitch <= bufferBytes;
        int64_t row = rowStart;
        while (row < rowEnd) {
            const int64_t src = RowSrc(row);
            int64_t run = 1;
            int64_t delta = 0;
            if (canBatch) {
                const int64_t axis = static_cast<int64_t>(tiling_->rank) - 1;
                delta = tiling_->rowStride[axis];
                const int64_t gap = (delta - rowLen) * static_cast<int64_t>(sizeof(T));
                if (delta >= rowLen && gap <= 0xffffffffLL) {
                    run = tiling_->rowShape[axis] - row % tiling_->rowShape[axis];
                    if (run > rowEnd - row) {
                        run = rowEnd - row;
                    }
                    if (run > maxBatch) {
                        run = maxBatch;
                    }
                }
            }
            if (run > 1) {
                const int64_t srcGapBytes = (delta - rowLen) * static_cast<int64_t>(sizeof(T));
                CopyRows(src, row * rowLen, run, srcGapBytes);
            } else {
                const int64_t dst = row * rowLen;
                for (int64_t c = 0; c < rowLen; c += tiling_->ubElem) {
                    int64_t len = tiling_->ubElem;
                    if (c + len > rowLen) {
                        len = rowLen - c;
                    }
                    CopySeg(src + c, dst + c, len);
                }
            }
            row += run;
        }
    }

    TPipe pipe_;
    TQueBind<QuePosition::VECIN, QuePosition::VECOUT, 1> que_;
    GlobalTensor<T> xGm_;
    GlobalTensor<T> yGm_;
    const ConfusionTransposeDNLastTilingData* tiling_ = nullptr;
    int64_t blockIdx_ = 0;
};

template <typename T>
class ConfusionTransposeD {
public:
    __aicore__ inline ConfusionTransposeD() = default;

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const ConfusionTransposeDTilingData* tilingData,
                               GM_ADDR tilingGm)
    {
        tiling_ = tilingData;
        blockIdx_ = static_cast<int64_t>(GetBlockIdx());
        xGm_.SetGlobalBuffer((__gm__ T*)x, tilingData->totalElems);
        yGm_.SetGlobalBuffer((__gm__ T*)y, tilingData->totalElems);
        if (tilingData->mode == CTD_MODE_CUT) {
            cut_.Init(x, y, tilingData, &pipe_, tilingGm);
        } else {
            const uint32_t buffers = tilingData->cutInputBuffers;
            pipe_.InitBuffer(que_, buffers, static_cast<uint32_t>(tilingData->ubElem * sizeof(T)));
        }
    }

    __aicore__ inline void Process()
    {
        if (blockIdx_ >= tiling_->blockDim) {
            return;
        }
        if (tiling_->totalElems == 0) {
            return;
        }
        if (tiling_->mode == CTD_MODE_COPY) {
            ProcessCopy();
        } else if (tiling_->mode == CTD_MODE_N_LAST) {
            ProcessRows();
        } else if (tiling_->mode == CTD_MODE_CUT) {
            cut_.Process();
        }
    }

private:
    // 一次 GM→UB→GM 连续搬 len 个元素
    __aicore__ inline void CopySeg(int64_t srcElem, int64_t dstElem, int64_t len)
    {
        const uint32_t bytes = static_cast<uint32_t>(len * static_cast<int64_t>(sizeof(T)));
        LocalTensor<T> local = que_.AllocTensor<T>();
        DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        DataCopyExtParams inParams{1, bytes, 0, 0, 0};
        DataCopyPad(local, xGm_[srcElem], inParams, padParams);
        que_.EnQue(local);
        LocalTensor<T> out = que_.DeQue<T>();
        DataCopyExtParams outParams{1, bytes, 0, 0, 0};
        DataCopyPad(yGm_[dstElem], out, outParams);
        que_.FreeTensor(out);
    }

    __aicore__ inline void ProcessCopy()
    {
        int64_t align = 32 / static_cast<int64_t>(sizeof(T));
        if (align < 1) {
            align = 1;
        }
        int64_t start = blockIdx_ * tiling_->elemPerCore;
        if (blockIdx_ < tiling_->tailCores) {
            start += blockIdx_ * align;
        } else {
            start += tiling_->tailCores * align;
        }
        int64_t count = tiling_->elemPerCore;
        if (blockIdx_ < tiling_->tailCores) {
            count += align;
        }
        int64_t end = start + count;
        if (end > tiling_->totalElems) {
            end = tiling_->totalElems;
        }
        for (int64_t s = start; s < end; s += tiling_->ubElem) {
            int64_t len = tiling_->ubElem;
            if (s + len > end) {
                len = end - s;
            }
            CopySeg(s, s, len);
        }
    }

    __aicore__ inline int64_t RowSrc(int64_t row) const
    {
        int64_t rem = row;
        int64_t src = 0;
        for (int64_t k = tiling_->rank - 2; k >= 0; --k) {
            int64_t dim = tiling_->outShape[k];
            int64_t coord = rem % dim;
            rem /= dim;
            src += coord * tiling_->inStride[tiling_->perm[k]];
        }
        return src;
    }

    // 一次 GM→UB 多行 + UB→GM 连续：rows 行 × rowLen 元素
    __aicore__ inline void CopyRows(int64_t srcElem, int64_t dstElem, int64_t rows, int64_t srcGapBytes)
    {
        const uint32_t rowBytes = static_cast<uint32_t>(tiling_->rowLen * static_cast<int64_t>(sizeof(T)));
        LocalTensor<T> local = que_.AllocTensor<T>();
        DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        DataCopyExtParams inParams{static_cast<uint16_t>(rows), rowBytes, static_cast<uint32_t>(srcGapBytes), 0, 0};
        DataCopyPad(local, xGm_[srcElem], inParams, padParams);
        que_.EnQue(local);
        LocalTensor<T> out = que_.DeQue<T>();
        DataCopyExtParams outParams{1, static_cast<uint32_t>(rows * rowBytes), 0, 0, 0};
        if (rowBytes % 32 != 0) {
            outParams.blockCount = static_cast<uint16_t>(rows);
            outParams.blockLen = rowBytes;
        }
        DataCopyPad(yGm_[dstElem], out, outParams);
        que_.FreeTensor(out);
    }

    __aicore__ inline void ProcessRows()
    {
        int64_t rowStart = blockIdx_ * tiling_->rowsPerCore;
        if (blockIdx_ < tiling_->tailCores) {
            rowStart += blockIdx_;
        } else {
            rowStart += tiling_->tailCores;
        }
        int64_t rowEnd = rowStart + tiling_->rowsPerCore;
        if (blockIdx_ < tiling_->tailCores) {
            ++rowEnd;
        }
        const int64_t rowLen = tiling_->rowLen;
        const int64_t rowBytes = rowLen * static_cast<int64_t>(sizeof(T));
        const int64_t rowPitch = (rowBytes + 31) / 32 * 32;
        const int64_t bufferBytes = tiling_->ubElem * static_cast<int64_t>(sizeof(T));
        int64_t maxBatch = bufferBytes / rowPitch;
        if (maxBatch < 1) {
            maxBatch = 1;
        }
        if (maxBatch > CTD_MAX_BLOCK_COUNT) {
            maxBatch = CTD_MAX_BLOCK_COUNT;
        }
        const bool canBatch = rowPitch <= bufferBytes;
        int64_t row = rowStart;
        while (row < rowEnd) {
            const int64_t src = RowSrc(row);
            int64_t run = 1;
            int64_t delta = 0;
            if (canBatch) {
                const int64_t axis = tiling_->rank - 2;
                delta = tiling_->inStride[tiling_->perm[axis]];
                const int64_t gap = (delta - rowLen) * static_cast<int64_t>(sizeof(T));
                if (delta >= rowLen && gap <= 0xffffffffLL) {
                    run = tiling_->outShape[axis] - row % tiling_->outShape[axis];
                    if (run > rowEnd - row) {
                        run = rowEnd - row;
                    }
                    if (run > maxBatch) {
                        run = maxBatch;
                    }
                }
            }
            if (run > 1) {
                const int64_t srcGapBytes = (delta - rowLen) * static_cast<int64_t>(sizeof(T));
                CopyRows(src, row * rowLen, run, srcGapBytes);
            } else {
                const int64_t dst = row * rowLen;
                for (int64_t c = 0; c < rowLen; c += tiling_->ubElem) {
                    int64_t len = tiling_->ubElem;
                    if (c + len > rowLen) {
                        len = rowLen - c;
                    }
                    CopySeg(src + c, dst + c, len);
                }
            }
            row += run;
        }
    }

private:
    TPipe pipe_;
    TQueBind<QuePosition::VECIN, QuePosition::VECOUT, 1> que_;
    ConfusionTransposeDCut<T> cut_;
    GlobalTensor<T> xGm_;
    GlobalTensor<T> yGm_;
    const ConfusionTransposeDTilingData* tiling_ = nullptr;
    int64_t blockIdx_ = 0;
};

}  // namespace NsConfusionTransposeD
#endif  // CONFUSIONTRANSPOSED_H
