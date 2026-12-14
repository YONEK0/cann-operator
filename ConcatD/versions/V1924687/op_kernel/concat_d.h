#ifndef CONCATD_H
#define CONCATD_H

#ifndef K_MAX_SHAPE_DIM
#define K_MAX_SHAPE_DIM 0
#endif

#include "kernel_operator.h"
#include "kernel_operator_list_tensor_intf.h"
#include "concat_d_tiling_data.h"

namespace NsConcatD {

using namespace AscendC;

__aicore__ inline uint64_t MinU64(uint64_t a, uint64_t b) { return a < b ? a : b; }
__aicore__ inline uint32_t MinU32(uint32_t a, uint32_t b) { return a < b ? a : b; }
__aicore__ inline uint32_t Align32U32(uint32_t v) { return (v + 31U) & ~31U; }
// Skew gather stage stride by +32B when Align32(rows * w) is a multiple of 256B (avoids 8/16-way UB bank conflicts!)
__aicore__ inline uint32_t StageStride32(uint32_t v) {
    const uint32_t a = (v + 31U) & ~31U;
    return ((a & 255U) == 0U && a > 0U) ? (a + 32U) : a;
}

// ---- Raw 910B (dav_c220) DMA primitives: zero GlobalTensor / DataCopyPad overhead ----
__aicore__ inline __gm__ const uint8_t* MaybeL2Bypass(__gm__ const uint8_t* ptr, bool bypass) {
    if (!bypass) return ptr;
    return reinterpret_cast<__gm__ const uint8_t*>(
        L2CacheAlter<uint8_t, CacheRwMode::READ>(
            const_cast<__gm__ uint8_t*>(ptr), CacheMode::CACHE_MODE_DISABLE));
}

__aicore__ inline void Load1D(__ubuf__ uint8_t* dst, __gm__ const uint8_t* src, uint32_t bytes) {
    const uint64_t mask = reinterpret_cast<uint64_t>(dst) | reinterpret_cast<uint64_t>(src) | bytes;
    if ((mask & 31ULL) == 0ULL && (bytes >> 5) <= 65535U) {
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(dst),
                        const_cast<__gm__ void*>(reinterpret_cast<__gm__ const void*>(src)),
                        0, static_cast<uint16_t>(1), static_cast<uint16_t>(bytes >> 5), 0, 0);
    } else {
        copy_gm_to_ubuf_align_b8(reinterpret_cast<__ubuf__ void*>(dst),
                                 const_cast<__gm__ void*>(reinterpret_cast<__gm__ const void*>(src)),
                                 0, static_cast<uint16_t>(1), bytes,
                                 static_cast<uint8_t>(0), static_cast<uint8_t>(0),
                                 static_cast<uint32_t>(0), static_cast<uint32_t>(0));
    }
}

__aicore__ inline void Store1D(__gm__ uint8_t* dst, __ubuf__ const uint8_t* src, uint32_t bytes) {
    const uint64_t mask = reinterpret_cast<uint64_t>(dst) | reinterpret_cast<uint64_t>(src) | bytes;
    if ((mask & 31ULL) == 0ULL && (bytes >> 5) <= 65535U) {
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(dst),
                        const_cast<__ubuf__ void*>(reinterpret_cast<__ubuf__ const void*>(src)),
                        0, static_cast<uint16_t>(1), static_cast<uint16_t>(bytes >> 5), 0, 0);
    } else {
        copy_ubuf_to_gm_align_b8(reinterpret_cast<__gm__ void*>(dst),
                                 const_cast<__ubuf__ void*>(reinterpret_cast<__ubuf__ const void*>(src)),
                                 0, static_cast<uint16_t>(1), bytes,
                                 static_cast<uint8_t>(0), static_cast<uint8_t>(0),
                                 static_cast<uint32_t>(0), static_cast<uint32_t>(0));
    }
}

// Lean 32B-aligned-width DMA helpers for MicroAligned (safe for unaligned GM view pointers!)
__aicore__ inline void Load2DAlignedW(__ubuf__ uint8_t* dst, __gm__ const uint8_t* src,
                                      uint16_t rows, uint32_t widthBytes, uint16_t dstGapBlk32) {
    if ((reinterpret_cast<uint64_t>(src) & 31ULL) == 0ULL) {
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(dst),
                        const_cast<__gm__ void*>(reinterpret_cast<__gm__ const void*>(src)),
                        0, rows, static_cast<uint16_t>(widthBytes >> 5), 0, dstGapBlk32);
    } else {
        copy_gm_to_ubuf_align_b8(reinterpret_cast<__ubuf__ void*>(dst),
                                 const_cast<__gm__ void*>(reinterpret_cast<__gm__ const void*>(src)),
                                 0, rows, widthBytes,
                                 static_cast<uint8_t>(0), static_cast<uint8_t>(0),
                                 static_cast<uint32_t>(0), static_cast<uint32_t>(dstGapBlk32));
    }
}

__aicore__ inline void Store1DAlignedW(__gm__ uint8_t* dst, __ubuf__ const uint8_t* src, uint32_t bytes) {
    if ((reinterpret_cast<uint64_t>(dst) & 31ULL) == 0ULL) {
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(dst),
                        const_cast<__ubuf__ void*>(reinterpret_cast<__ubuf__ const void*>(src)),
                        0, static_cast<uint16_t>(1), static_cast<uint16_t>(bytes >> 5), 0, 0);
    } else {
        copy_ubuf_to_gm_align_b8(reinterpret_cast<__gm__ void*>(dst),
                                 const_cast<__ubuf__ void*>(reinterpret_cast<__ubuf__ const void*>(src)),
                                 0, static_cast<uint16_t>(1), bytes,
                                 static_cast<uint8_t>(0), static_cast<uint8_t>(0),
                                 static_cast<uint32_t>(0), static_cast<uint32_t>(0));
    }
}

__aicore__ inline void Load2D(__ubuf__ uint8_t* dst, __gm__ const uint8_t* src,
                              uint16_t rows, uint32_t widthBytes, uint32_t dstGapBlk32) {
    if (rows == 1U && dstGapBlk32 == 0U) {
        Load1D(dst, src, widthBytes);
        return;
    }
    const uint64_t mask = reinterpret_cast<uint64_t>(dst) | reinterpret_cast<uint64_t>(src) | widthBytes;
    if ((mask & 31ULL) == 0ULL && (widthBytes >> 5) <= 65535U && dstGapBlk32 <= 65535U) {
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(dst),
                        const_cast<__gm__ void*>(reinterpret_cast<__gm__ const void*>(src)),
                        0, rows, static_cast<uint16_t>(widthBytes >> 5), 0,
                        static_cast<uint16_t>(dstGapBlk32));
    } else {
        copy_gm_to_ubuf_align_b8(reinterpret_cast<__ubuf__ void*>(dst),
                                 const_cast<__gm__ void*>(reinterpret_cast<__gm__ const void*>(src)),
                                 0, rows, widthBytes,
                                 static_cast<uint8_t>(0), static_cast<uint8_t>(0),
                                 static_cast<uint32_t>(0), static_cast<uint32_t>(dstGapBlk32));
    }
}

__aicore__ inline void Store2D(__gm__ uint8_t* dst, __ubuf__ const uint8_t* src,
                               uint16_t rows, uint32_t widthBytes, uint32_t dstGapBytes) {
    if (rows == 1U) {
        Store1D(dst, src, widthBytes);
        return;
    }
    const uint64_t mask = reinterpret_cast<uint64_t>(dst) | reinterpret_cast<uint64_t>(src) |
                          widthBytes | dstGapBytes;
    if ((mask & 31ULL) == 0ULL && (widthBytes >> 5) <= 65535U && (dstGapBytes >> 5) <= 65535U) {
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(dst),
                        const_cast<__ubuf__ void*>(reinterpret_cast<__ubuf__ const void*>(src)),
                        0, rows, static_cast<uint16_t>(widthBytes >> 5), 0,
                        static_cast<uint16_t>(dstGapBytes >> 5));
    } else {
        copy_ubuf_to_gm_align_b8(reinterpret_cast<__gm__ void*>(dst),
                                 const_cast<__ubuf__ void*>(reinterpret_cast<__ubuf__ const void*>(src)),
                                 0, rows, widthBytes,
                                 static_cast<uint8_t>(0), static_cast<uint8_t>(0),
                                 static_cast<uint32_t>(0), dstGapBytes);
    }
}

// Fast direct pointer array from CANN ListTensorDesc GM header:
// header[0] is byte offset from `inputs` base to contiguous uint64_t data pointer array.
__aicore__ inline __gm__ const uint64_t* InputPtrTable(GM_ADDR inputs) {
    auto const* hdr = reinterpret_cast<__gm__ const uint64_t*>(inputs);
    return hdr + (hdr[0] >> 3);
}

__aicore__ inline void PreloadColdMetaL1(GM_ADDR tiling, __gm__ const uint64_t* gmPtrs,
                                         uint32_t inputCount, bool useCached) {
    if (!useCached) return;
    if (inputCount > CONCAT_D_HEADER_WIDTHS) {
        auto* extBase = const_cast<__gm__ uint64_t*>(reinterpret_cast<__gm__ const uint64_t*>(
            reinterpret_cast<__gm__ const uint8_t*>(tiling) + sizeof(ConcatDHeader)));
        const uint32_t extBytes = inputCount * 4U;
        for (uint32_t off = 0U; off < extBytes; off += 256U) {
            dc_preload(extBase, static_cast<int64_t>(off));
        }
    }
    if (inputCount <= CONCAT_D_MAX_CACHED_INPUTS) {
        auto* ptrBase = const_cast<__gm__ uint64_t*>(gmPtrs);
        const uint32_t ptrBytes = inputCount * 8U;
        for (uint32_t off = 0U; off < ptrBytes; off += 256U) {
            dc_preload(ptrBase, static_cast<int64_t>(off));
        }
    }
}

__aicore__ inline uint32_t GetCachedWidth(__gm__ const ConcatDHeader* h,
                                          __gm__ const uint32_t* extW,
                                          uint32_t i) {
    return (i < CONCAT_D_HEADER_WIDTHS) ? h->cachedWidths[i] : extW[i];
}

__aicore__ inline void GetWidthAndPtr(bool useCached,
                                      __gm__ const ConcatDHeader* h,
                                      __gm__ const uint32_t* extW,
                                      __gm__ const uint64_t* gmPtrs,
                                      ListTensorDesc& listDesc,
                                      uint32_t i,
                                      uint64_t& wOut,
                                      __gm__ const uint8_t*& pOut) {
    if (useCached) {
        wOut = GetCachedWidth(h, extW, i);
        pOut = reinterpret_cast<__gm__ const uint8_t*>(gmPtrs[i]);
    } else {
        uint64_t shape[25];
        TensorDesc<uint8_t> desc;
        desc.SetShapeAddr(shape);
        listDesc.GetDesc(desc, i);
        wOut = desc.GetShape(static_cast<uint32_t>(h->axis64)) * h->innerBytes64;
        pOut = desc.GetDataPtr();
    }
}

// ---- Zero-RMW Seam-OR UB Coalescing Primitives (works for ANY byte alignment 1..31!) ----
// Invariant: pieces are appended sequentially with monotonically non-decreasing `dstOff` starting at 0.
// Every 32B block's first writer uses MTE2 with rightPad=0-filled; subsequent partial writes into the
// same 32B block load into seamUb with leftPad/rightPad=0 and are merged via 1-cycle PIPE_V `vor`!
__aicore__ inline void SeamOrAppendPiece(__ubuf__ uint8_t* outUb,
                                         __ubuf__ uint8_t* seamUb,
                                         uint16_t* seamBlk,
                                         uint32_t& seamCnt,
                                         uint32_t& dstOff,
                                         __gm__ const uint8_t* src,
                                         uint32_t cnt) {
    const uint32_t q = dstOff >> 5;
    const uint32_t r = dstOff & 31U;
    if (r == 0U) {
        const uint32_t rem32 = cnt & 31U;
        if (rem32 == 0U) {
            Load1D(outUb + dstOff, src, cnt);
        } else {
            copy_gm_to_ubuf_align_b8(
                reinterpret_cast<__ubuf__ void*>(outUb + dstOff),
                const_cast<__gm__ void*>(reinterpret_cast<__gm__ const void*>(src)),
                0, static_cast<uint16_t>(1), cnt,
                static_cast<uint8_t>(0), static_cast<uint8_t>(32U - rem32),
                static_cast<uint32_t>(0), static_cast<uint32_t>(0));
        }
    } else {
        const uint32_t head = MinU32(cnt, 32U - r);
        const uint32_t rPad = 32U - r - head;
        copy_gm_to_ubuf_align_b8(
            reinterpret_cast<__ubuf__ void*>(seamUb + (seamCnt << 5)),
            const_cast<__gm__ void*>(reinterpret_cast<__gm__ const void*>(src)),
            0, static_cast<uint16_t>(1), head,
            static_cast<uint8_t>(r), static_cast<uint8_t>(rPad),
            static_cast<uint32_t>(0), static_cast<uint32_t>(0));
        seamBlk[seamCnt] = static_cast<uint16_t>(q);
        ++seamCnt;
        if (cnt > head) {
            const uint32_t tail = cnt - head;
            const uint32_t rem32 = tail & 31U;
            __ubuf__ uint8_t* dstTail = outUb + ((q + 1U) << 5);
            __gm__ const uint8_t* srcTail = src + head;
            if (rem32 == 0U) {
                Load1D(dstTail, srcTail, tail);
            } else {
                copy_gm_to_ubuf_align_b8(
                    reinterpret_cast<__ubuf__ void*>(dstTail),
                    const_cast<__gm__ void*>(reinterpret_cast<__gm__ const void*>(srcTail)),
                    0, static_cast<uint16_t>(1), tail,
                    static_cast<uint8_t>(0), static_cast<uint8_t>(32U - rem32),
                    static_cast<uint32_t>(0), static_cast<uint32_t>(0));
            }
        }
    }
    dstOff += cnt;
}

__aicore__ inline void SeamOrMergeAndStore(__gm__ uint8_t* outGm,
                                           __ubuf__ uint8_t* outUb,
                                           __ubuf__ uint8_t* seamUb,
                                           const uint16_t* seamBlk,
                                           uint32_t seamCnt,
                                           uint32_t totalBytes) {
    if (seamCnt == 0U) {
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        Store1D(outGm, outUb, totalBytes);
        return;
    }
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    set_mask_norm();
    set_vector_mask(0ULL, 0xFFFFULL);
    uint32_t prevBlk = 0xFFFFFFFFU;
    for (uint32_t k = 0U; k < seamCnt; ++k) {
        const uint32_t blk = static_cast<uint32_t>(seamBlk[k]);
        if (blk == prevBlk) {
            pipe_barrier(PIPE_V);
        }
        __ubuf__ uint16_t* dst16 = reinterpret_cast<__ubuf__ uint16_t*>(outUb + (blk << 5));
        __ubuf__ uint16_t* src16 = reinterpret_cast<__ubuf__ uint16_t*>(seamUb + (k << 5));
        vor(dst16, dst16, src16, 1, 1, 1, 1, 8, 8, 8);
        prevBlk = blk;
    }
    set_vector_mask(~0ULL, ~0ULL);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    Store1D(outGm, outUb, totalBytes);
}

// Raw 2-slot ping-pong DMA copier (MTE2 || MTE3 overlap, zero TPipe/TQue overhead!)
class RawPingPongCopier {
public:
    __aicore__ inline RawPingPongCopier(__ubuf__ uint8_t* ubBase, __gm__ uint8_t* outBase,
                                        uint32_t slotBytes, bool l2Bypass)
        : ub_(ubBase), out_(outBase), slotBytes_(slotBytes), l2Bypass_(l2Bypass) {}

    __aicore__ inline void Copy1D(__gm__ const uint8_t* src, uint64_t dstOff, uint64_t bytes) {
        __gm__ const uint8_t* s = MaybeL2Bypass(src, l2Bypass_);
        uint64_t done = 0;
        while (done < bytes) {
            const uint32_t chunk = static_cast<uint32_t>(MinU64(bytes - done, slotBytes_));
            const event_t ev = slot_ ? EVENT_ID1 : EVENT_ID0;
            if (used_[slot_]) {
                wait_flag(PIPE_MTE3, PIPE_MTE2, ev);
            }
            __ubuf__ uint8_t* buf = ub_ + slot_ * slotBytes_;
            Load1D(buf, s + done, chunk);
            set_flag(PIPE_MTE2, PIPE_MTE3, ev);
            wait_flag(PIPE_MTE2, PIPE_MTE3, ev);
            Store1D(out_ + dstOff + done, buf, chunk);
            set_flag(PIPE_MTE3, PIPE_MTE2, ev);
            used_[slot_] = true;
            slot_ ^= 1U;
            done += chunk;
        }
    }

    __aicore__ inline void Copy2D(__gm__ const uint8_t* src, uint64_t dstOff,
                                  uint16_t rows, uint32_t widthBytes, uint32_t dstGapBytes) {
        __gm__ const uint8_t* s = MaybeL2Bypass(src, l2Bypass_);
        const event_t ev = slot_ ? EVENT_ID1 : EVENT_ID0;
        if (used_[slot_]) {
            wait_flag(PIPE_MTE3, PIPE_MTE2, ev);
        }
        __ubuf__ uint8_t* buf = ub_ + slot_ * slotBytes_;
        Load2D(buf, s, rows, widthBytes, 0U);
        set_flag(PIPE_MTE2, PIPE_MTE3, ev);
        wait_flag(PIPE_MTE2, PIPE_MTE3, ev);
        Store2D(out_ + dstOff, buf, rows, widthBytes, dstGapBytes);
        set_flag(PIPE_MTE3, PIPE_MTE2, ev);
        used_[slot_] = true;
        slot_ ^= 1U;
    }

    __aicore__ inline void Finish() {
        if (used_[0]) wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        if (used_[1]) wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
    }

private:
    __ubuf__ uint8_t* ub_;
    __gm__ uint8_t* out_;
    uint32_t slotBytes_;
    bool l2Bypass_;
    uint32_t slot_ = 0U;
    bool used_[2] = {false, false};
};

// Raw vector int32 addition helpers (32B-aligned dst/a/b, count <= 16320 -> fullReps <= 255!)
__aicore__ inline void VAddI32(__ubuf__ int32_t* dst, __ubuf__ int32_t* a,
                               __ubuf__ int32_t* b, uint32_t count) {
    const uint32_t fullReps = count >> 6;
    if (fullReps > 0U) {
        set_vector_mask(0ULL, ~0ULL);
        vadd(dst, a, b, static_cast<uint8_t>(fullReps), 1, 1, 1, 8, 8, 8);
    }
    const uint32_t tail = count & 63U;
    if (tail > 0U) {
        const uint32_t off = fullReps << 6;
        set_vector_mask(0ULL, (1ULL << tail) - 1ULL);
        vadd(dst + off, a + off, b + off, 1, 1, 1, 1, 8, 8, 8);
    }
}

__aicore__ inline void VAddsI32(__ubuf__ int32_t* dst, __ubuf__ int32_t* src,
                                int32_t scalarVal, uint32_t count) {
    const uint32_t fullReps = count >> 6;
    if (fullReps > 0U) {
        set_vector_mask(0ULL, ~0ULL);
        vadds(dst, src, scalarVal, static_cast<uint8_t>(fullReps), 1, 1, 8, 8);
    }
    const uint32_t tail = count & 63U;
    if (tail > 0U) {
        const uint32_t off = fullReps << 6;
        set_vector_mask(0ULL, (1ULL << tail) - 1ULL);
        vadds(dst + off, src + off, scalarVal, 1, 1, 1, 8, 8);
    }
}

// Masked vgather helpers: eliminates 44-127 scalar UB zero-pad writes on every gather kernel!
__aicore__ inline void VGather4B(__ubuf__ uint32_t* dst, __ubuf__ uint32_t* idx,
                                 uint32_t baseAddr, uint32_t count) {
    const uint32_t fullReps = count >> 6;
    if (fullReps > 0U) {
        set_vector_mask(0ULL, ~0ULL);
        vgather(dst, idx, baseAddr, 8, static_cast<uint8_t>(fullReps));
    }
    const uint32_t tail = count & 63U;
    if (tail > 0U) {
        const uint32_t off = fullReps << 6;
        set_vector_mask(0ULL, (1ULL << tail) - 1ULL);
        vgather(dst + off, idx + off, baseAddr, 8, 1);
    }
}

__aicore__ inline void VGather2B(__ubuf__ uint16_t* dst, __ubuf__ uint32_t* idx,
                                 uint32_t baseAddr, uint32_t count) {
    const uint32_t fullReps = count >> 7;
    if (fullReps > 0U) {
        set_vector_mask(~0ULL, ~0ULL);
        vgather(dst, idx, baseAddr, 8, static_cast<uint8_t>(fullReps));
    }
    const uint32_t tail = count & 127U;
    if (tail > 0U) {
        const uint32_t off = fullReps << 7;
        const uint64_t mLo = (tail >= 64U) ? ~0ULL : ((1ULL << tail) - 1ULL);
        const uint64_t mHi = (tail > 64U) ? ((1ULL << (tail - 64U)) - 1ULL) : 0ULL;
        set_vector_mask(mHi, mLo);
        vgather(dst + off, idx + off, baseAddr, 8, 1);
        set_vector_mask(~0ULL, ~0ULL);
    }
}

// Doubling-only helpers (shared by host-precomputed sub=2/3 AND device-built BuildDenseGatherIndexFast!)
__aicore__ inline void DoubleGatherIdxVAdds(__ubuf__ int32_t* idxBuf, uint32_t seedRows,
                                            uint32_t buildRows, uint32_t rowElems,
                                            uint32_t rowStrideByte) {
    set_mask_norm();
    uint32_t built = seedRows;
    while (built < buildRows) {
        const uint32_t take = MinU32(built, buildRows - built);
        VAddsI32(idxBuf + built * rowElems, idxBuf,
                 static_cast<int32_t>(built * rowStrideByte), take * rowElems);
        pipe_barrier(PIPE_V);
        built += take;
    }
}

__aicore__ inline void DoubleGatherIdxPingPong(__ubuf__ int32_t* idxBuf,
                                               __ubuf__ int32_t* stepBufA,
                                               __ubuf__ int32_t* stepBufB,
                                               uint32_t seedRows, uint32_t buildRows,
                                               uint32_t rowElems) {
    set_mask_norm();
    uint32_t built = seedRows;
    __ubuf__ int32_t* stepCur = stepBufA;
    __ubuf__ int32_t* stepNxt = stepBufB;
    while (built < buildRows) {
        const uint32_t take = MinU32(built, buildRows - built);
        VAddI32(idxBuf + built * rowElems, idxBuf, stepCur, take * rowElems);
        if (built + take < buildRows) {
            const uint32_t curElems = built * rowElems;
            const uint32_t nextRows = MinU32(built << 1, buildRows - built - take);
            const uint32_t nextElems = nextRows * rowElems;
            const uint32_t firstElems = MinU32(curElems, nextElems);
            VAddI32(stepNxt, stepCur, stepCur, firstElems);
            if (nextElems > curElems) {
                VAddI32(stepNxt + curElems, stepCur, stepCur, nextElems - curElems);
            }
        }
        pipe_barrier(PIPE_V);
        __ubuf__ int32_t* tmp = stepCur;
        stepCur = stepNxt;
        stepNxt = tmp;
        built += take;
    }
}

// Seed-only helper (no doubling code inlined twice -> keeps _3/_4/_5 lean ~2.2 KB!)
// Returns true if doubling is needed (buildRows > seedRows), setting outSeedRows and outFirstW.
template <uint32_t kElemShift, uint32_t kByteScale>
__aicore__ inline bool SeedGatherIndexOnly(
    uint32_t inputCount, uint32_t buildRows, uint32_t stageRows, uint32_t gRows, uint32_t rowElems,
    bool allEqWidth, __gm__ const uint32_t* wArr,
    __ubuf__ int32_t* idxBuf, __ubuf__ int32_t* stepBufA,
    uint32_t& outSeedRows, uint32_t& outFirstW) {
    constexpr uint32_t elemStep = (1U << kElemShift) * kByteScale;
    const uint32_t totalElems = buildRows * rowElems;

    uint32_t seedRows = buildRows;
    if (totalElems > 64U && buildRows > gRows) {
        seedRows = gRows;
    }
    const bool needDouble = (buildRows > seedRows);
    const bool useVadds = needDouble && allEqWidth;
    uint32_t firstW = 0U;

    uint32_t colBase = 0U;
    uint32_t stOff = 0U;
    for (uint32_t i = 0U; i < inputCount; ++i) {
        const uint32_t wBytes = wArr[i];
        if (wBytes == 0U) continue;
        if (firstW == 0U) firstW = wBytes;
        const uint32_t wElems = wBytes >> kElemShift;
        const uint32_t baseByte = stOff * kByteScale;
        const uint32_t rowStrideByte = wBytes * kByteScale;
        const int32_t stepVal = static_cast<int32_t>(seedRows * rowStrideByte);
        for (uint32_t r = 0U; r < seedRows; ++r) {
            __ubuf__ int32_t* dIdx = idxBuf + r * rowElems + colBase;
            uint32_t cur = baseByte + r * rowStrideByte;
            if (needDouble && !useVadds) {
                __ubuf__ int32_t* dStep = stepBufA + r * rowElems + colBase;
                for (uint32_t c = 0U; c < wElems; ++c) {
                    dIdx[c] = static_cast<int32_t>(cur);
                    dStep[c] = stepVal;
                    cur += elemStep;
                }
            } else {
                for (uint32_t c = 0U; c < wElems; ++c) {
                    dIdx[c] = static_cast<int32_t>(cur);
                    cur += elemStep;
                }
            }
        }
        colBase += wElems;
        stOff += StageStride32(stageRows * wBytes);
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID4);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID4);
    outSeedRows = seedRows;
    outFirstW = firstW;
    return needDouble;
}

template <uint32_t kElemShift, uint32_t kByteScale>
__aicore__ inline void BuildDenseGatherIndexFast(
    uint32_t inputCount, uint32_t buildRows, uint32_t stageRows, uint32_t gRows, uint32_t rowElems,
    bool allEqWidth,
    __gm__ const uint32_t* wArr,
    __ubuf__ int32_t* idxBuf, __ubuf__ int32_t* stepBufA, __ubuf__ int32_t* stepBufB) {
    uint32_t seedRows = buildRows;
    uint32_t firstW = 0U;
    if (SeedGatherIndexOnly<kElemShift, kByteScale>(inputCount, buildRows, stageRows, gRows, rowElems,
                                                    allEqWidth, wArr, idxBuf, stepBufA, seedRows, firstW)) {
        if (allEqWidth) {
            DoubleGatherIdxVAdds(idxBuf, seedRows, buildRows, rowElems, firstW * kByteScale);
        } else {
            DoubleGatherIdxPingPong(idxBuf, stepBufA, stepBufB, seedRows, buildRows, rowElems);
        }
    }
    set_mask_norm();
    set_vector_mask(~0ULL, ~0ULL);
}

__aicore__ inline void ReadNarrowStage(__ubuf__ uint8_t* ub, uint32_t stageSlotBytes,
                                       uint32_t inputCount, uint32_t batch,
                                       __gm__ const uint32_t* wArr,
                                       __gm__ const uint64_t* gmPtrs,
                                       bool l2Bypass,
                                       uint64_t row, uint32_t n, uint32_t slot) {
    __ubuf__ uint8_t* st = ub + slot * stageSlotBytes;
    uint32_t stOff = 0U;
    for (uint32_t i = 0U; i < inputCount; ++i) {
        const uint32_t w = wArr[i];
        if (w == 0U) continue;
        auto const* src = MaybeL2Bypass(reinterpret_cast<__gm__ const uint8_t*>(gmPtrs[i]), l2Bypass);
        Load1D(st + stOff, src + row * static_cast<uint64_t>(w), n * w);
        stOff += StageStride32(batch * w);
    }
    set_flag(PIPE_MTE2, PIPE_V, slot ? EVENT_ID1 : EVENT_ID0);
}

// ============================================================================
// schMode 1: MicroAligned — Ultra-Slim 32B-Aligned Standalone Leaf (~650 B!)
// ============================================================================
__aicore__ inline void RunMicroAligned(GM_ADDR inputs, GM_ADDR output, GM_ADDR tiling) {
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(const_cast<__gm__ uint8_t*>(
                   reinterpret_cast<__gm__ const uint8_t*>(tiling))), 0);
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(const_cast<__gm__ uint8_t*>(
                   reinterpret_cast<__gm__ const uint8_t*>(inputs))), 0);

    auto const* h = reinterpret_cast<__gm__ const ConcatDHeader*>(tiling);
    auto const* gmPtrs = InputPtrTable(inputs);
    dc_preload(const_cast<__gm__ uint64_t*>(gmPtrs), 0);
    const uint32_t meta0 = h->meta0;
    const uint32_t nIn = CONCAT_D_UNPACK_NIN(meta0);
    const uint32_t totalBytes = h->totalBytes32;
    const uint16_t rows = static_cast<uint16_t>(h->outerCount32);

    __ubuf__ uint8_t* ub = reinterpret_cast<__ubuf__ uint8_t*>(get_imm(0));
    __gm__ uint8_t* outGm = reinterpret_cast<__gm__ uint8_t*>(output);

    if (nIn == 2U) {
        const uint32_t w0 = h->cachedWidths[0];
        const uint32_t w1 = h->cachedWidths[1];
        auto const* p0 = reinterpret_cast<__gm__ const uint8_t*>(gmPtrs[0]);
        auto const* p1 = reinterpret_cast<__gm__ const uint8_t*>(gmPtrs[1]);
        Load2DAlignedW(ub, p0, rows, w0, static_cast<uint16_t>(w1 >> 5));
        Load2DAlignedW(ub + w0, p1, rows, w1, static_cast<uint16_t>(w0 >> 5));
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        Store1DAlignedW(outGm, ub, totalBytes);
        return;
    }

    const uint32_t outRowBytes = h->outputRowBytes32;
    __gm__ const uint32_t* wArr = h->cachedWidths;
    if (nIn > CONCAT_D_HEADER_WIDTHS) {
        PreloadColdMetaL1(tiling, gmPtrs, nIn, true);
        wArr = reinterpret_cast<__gm__ const uint32_t*>(
            reinterpret_cast<__gm__ const uint8_t*>(tiling) + sizeof(ConcatDHeader));
    }
    uint32_t prefix = 0U;
    for (uint32_t i = 0U; i < nIn; ++i) {
        const uint32_t w = wArr[i];
        if (w == 0U) continue;
        auto const* src = reinterpret_cast<__gm__ const uint8_t*>(gmPtrs[i]);
        Load2DAlignedW(ub + prefix, src, rows, w, static_cast<uint16_t>((outRowBytes - w) >> 5));
        prefix += w;
    }
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    Store1DAlignedW(outGm, ub, totalBytes);
}

// ============================================================================
// schMode 8: MicroUnal1D2In — Ultra-Slim Zero-RMW 1D 2-Input Seam-OR Leaf (~700 B!)
// ============================================================================
__aicore__ inline void RunMicroUnal1D2In(GM_ADDR inputs, GM_ADDR output, GM_ADDR tiling) {
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(const_cast<__gm__ uint8_t*>(
                   reinterpret_cast<__gm__ const uint8_t*>(tiling))), 0);
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(const_cast<__gm__ uint8_t*>(
                   reinterpret_cast<__gm__ const uint8_t*>(inputs))), 0);

    auto const* h = reinterpret_cast<__gm__ const ConcatDHeader*>(tiling);
    auto const* gmPtrs = InputPtrTable(inputs);
    dc_preload(const_cast<__gm__ uint64_t*>(gmPtrs), 0);
    const uint32_t totalBytes = h->totalBytes32;
    const uint32_t w0 = h->cachedWidths[0];
    const uint32_t w1 = h->cachedWidths[1];
    const uint32_t r0 = w0 & 31U;
    const uint32_t q0 = w0 >> 5;

    __ubuf__ uint8_t* ub = reinterpret_cast<__ubuf__ uint8_t*>(get_imm(0));
    __gm__ uint8_t* outGm = reinterpret_cast<__gm__ uint8_t*>(output);
    auto const* p0 = reinterpret_cast<__gm__ const uint8_t*>(gmPtrs[0]);
    auto const* p1 = reinterpret_cast<__gm__ const uint8_t*>(gmPtrs[1]);

    if (r0 == 0U) {
        // w0 is 32B-aligned -> p0 and p1 land directly contiguous in UB -> ONE Store1D!
        Load1D(ub, p0, w0);
        Load1D(ub + w0, p1, w1);
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        Store1D(outGm, ub, totalBytes);
        return;
    }

    if ((q0 == 0U && w1 <= 512U) || w1 <= 32U - r0) {
        // Exactly 2 MTE2 loads + 1-cycle vor seam merge -> ONE contiguous Store1D (zero partial-line RMW!)
        __ubuf__ uint8_t* ubTmp = ub + 65536U;
        set_mov_pad_val(static_cast<uint64_t>(0));
        if (q0 == 0U) {
            const uint32_t endRem = (r0 + w1) & 31U;
            const uint8_t rPad1 = static_cast<uint8_t>(endRem ? (32U - endRem) : 0U);
            copy_gm_to_ubuf_align_b8(
                reinterpret_cast<__ubuf__ void*>(ubTmp),
                const_cast<__gm__ void*>(reinterpret_cast<__gm__ const void*>(p0)),
                0, static_cast<uint16_t>(1), r0,
                static_cast<uint8_t>(0), static_cast<uint8_t>(32U - r0),
                static_cast<uint32_t>(0), static_cast<uint32_t>(0));
            copy_gm_to_ubuf_align_b8(
                reinterpret_cast<__ubuf__ void*>(ub),
                const_cast<__gm__ void*>(reinterpret_cast<__gm__ const void*>(p1)),
                0, static_cast<uint16_t>(1), w1,
                static_cast<uint8_t>(r0), rPad1,
                static_cast<uint32_t>(0), static_cast<uint32_t>(0));
        } else {
            copy_gm_to_ubuf_align_b8(
                reinterpret_cast<__ubuf__ void*>(ub),
                const_cast<__gm__ void*>(reinterpret_cast<__gm__ const void*>(p0)),
                0, static_cast<uint16_t>(1), w0,
                static_cast<uint8_t>(0), static_cast<uint8_t>(32U - r0),
                static_cast<uint32_t>(0), static_cast<uint32_t>(0));
            copy_gm_to_ubuf_align_b8(
                reinterpret_cast<__ubuf__ void*>(ubTmp),
                const_cast<__gm__ void*>(reinterpret_cast<__gm__ const void*>(p1)),
                0, static_cast<uint16_t>(1), w1,
                static_cast<uint8_t>(r0), static_cast<uint8_t>(32U - r0 - w1),
                static_cast<uint32_t>(0), static_cast<uint32_t>(0));
        }
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        set_mask_norm();
        set_vector_mask(0ULL, 0xFFFFULL);
        __ubuf__ uint16_t* seamDst = reinterpret_cast<__ubuf__ uint16_t*>(ub + (q0 << 5));
        vor(seamDst, seamDst, reinterpret_cast<__ubuf__ uint16_t*>(ubTmp), 1, 1, 1, 1, 8, 8, 8);
        set_vector_mask(~0ULL, ~0ULL);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        Store1D(outGm, ub, totalBytes);
        return;
    }

    // Large 2-input (w0 >= 32 and w1 > 32 - r0): overlapped MTE2 || MTE3 with direct align_b8 (zero dead aligned branches!)
    const uint32_t off1 = Align32U32(w0);
    copy_gm_to_ubuf_align_b8(reinterpret_cast<__ubuf__ void*>(ub),
                             const_cast<__gm__ void*>(reinterpret_cast<__gm__ const void*>(p0)),
                             0, static_cast<uint16_t>(1), w0, 0, 0, 0, 0);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    Load1D(ub + off1, p1, w1);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm_align_b8(reinterpret_cast<__gm__ void*>(outGm),
                             reinterpret_cast<__ubuf__ void*>(ub),
                             0, static_cast<uint16_t>(1), w0, 0, 0, 0, 0);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
    copy_ubuf_to_gm_align_b8(reinterpret_cast<__gm__ void*>(outGm + w0),
                             reinterpret_cast<__ubuf__ void*>(ub + off1),
                             0, static_cast<uint16_t>(1), w1, 0, 0, 0, 0);
}

// ============================================================================
// schMode 9: MicroUnal1DN — Zero-RMW 1D N-Input Seam-OR Leaf (nIn = 3..256, <= 32 KiB)
// ============================================================================
__aicore__ inline void RunMicroUnal1DN(GM_ADDR inputs, GM_ADDR output, GM_ADDR tiling) {
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(const_cast<__gm__ uint8_t*>(
                   reinterpret_cast<__gm__ const uint8_t*>(tiling))), 0);
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(const_cast<__gm__ uint8_t*>(
                   reinterpret_cast<__gm__ const uint8_t*>(inputs))), 0);

    auto const* h = reinterpret_cast<__gm__ const ConcatDHeader*>(tiling);
    auto const* gmPtrs = InputPtrTable(inputs);
    dc_preload(const_cast<__gm__ uint64_t*>(gmPtrs), 0);
    const uint32_t meta0 = h->meta0;
    const uint32_t nIn = CONCAT_D_UNPACK_NIN(meta0);
    const uint32_t totalBytes = h->totalBytes32;

    __gm__ const uint32_t* wArr = h->cachedWidths;
    if (nIn > CONCAT_D_HEADER_WIDTHS) {
        PreloadColdMetaL1(tiling, gmPtrs, nIn, true);
        wArr = reinterpret_cast<__gm__ const uint32_t*>(
            reinterpret_cast<__gm__ const uint8_t*>(tiling) + sizeof(ConcatDHeader));
    }

    __ubuf__ uint8_t* ub = reinterpret_cast<__ubuf__ uint8_t*>(get_imm(0));
    __ubuf__ uint8_t* seamUb = ub + 32768U;                           // 8 KiB (256 x 32B)
    uint16_t seamBlk[CONCAT_D_MAX_CACHED_INPUTS];                     // L1D (1-cycle read, zero UB read stall!)

    set_mov_pad_val(static_cast<uint64_t>(0));
    uint32_t dstOff = 0U;
    uint32_t seamCnt = 0U;
    for (uint32_t i = 0U; i < nIn; ++i) {
        const uint32_t w = wArr[i];
        if (w == 0U) continue;
        auto const* src = reinterpret_cast<__gm__ const uint8_t*>(gmPtrs[i]);
        SeamOrAppendPiece(ub, seamUb, seamBlk, seamCnt, dstOff, src, w);
    }
    SeamOrMergeAndStore(reinterpret_cast<__gm__ uint8_t*>(output), ub, seamUb, seamBlk, seamCnt, totalBytes);
}

// ============================================================================
// schMode 3/4: MicroUnal2DGather4B / 2B — Ultra-Slim Page-0 1-Shot vgather
//   sub==1: Host-precomputed full idx in tiling+128 -> ZERO scalar loop, ZERO PIPE_S->V, 1 vgather!
//   sub==2: Host-precomputed seedIdx -> MTE2 Load1D + VAddsI32 doubling!
//   sub==3: Host-precomputed seedIdx+seedStep -> MTE2 Load1D + Ping-Pong VAddI32 doubling!
//   sub==0: Fallback device BuildDenseGatherIndexFast (nIn > 8 or large !allEqWidth seed)
// ============================================================================
template <bool kIs4B>
__aicore__ inline void RunMicroUnal2DGatherImpl(GM_ADDR inputs, GM_ADDR output, GM_ADDR tiling) {
    constexpr uint32_t kOutOff   = 24576U;  // 16.25 KiB (24576..41216)
    constexpr uint32_t kIdxOff   = 41216U;  // 4B: 16.25 KiB (..57856); 2B: 32.5 KiB (..74496)
    constexpr uint32_t kStepAOff = kIs4B ? 57856U : 74496U;
    constexpr uint32_t kStepBOff = kIs4B ? 74496U : 107776U; // <= 141056 <= 143360

    dc_preload(reinterpret_cast<__gm__ uint64_t*>(const_cast<__gm__ uint8_t*>(
                   reinterpret_cast<__gm__ const uint8_t*>(tiling))), 0);
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(const_cast<__gm__ uint8_t*>(
                   reinterpret_cast<__gm__ const uint8_t*>(inputs))), 0);

    auto const* h = reinterpret_cast<__gm__ const ConcatDHeader*>(tiling);
    const uint32_t meta0 = h->meta0;
    const uint32_t nIn = CONCAT_D_UNPACK_NIN(meta0);
    const uint32_t sub = CONCAT_D_UNPACK_SUBMODE(meta0);
    const uint32_t flags = CONCAT_D_UNPACK_FLAGS(meta0);
    const bool allEqWidth = (flags & CONCAT_D_FLAG_ALL_EQ_WIDTH) != 0U;
    const uint32_t totalBytes = h->totalBytes32;
    const uint32_t rows = h->outerCount32;
    const uint32_t gRows = h->param0;
    const uint32_t rowElems = h->param1;
    const uint32_t totalElems = rows * rowElems;
    auto const* gmPtrs = InputPtrTable(inputs);
    dc_preload(const_cast<__gm__ uint64_t*>(gmPtrs), 0);

    __ubuf__ uint8_t* ub = reinterpret_cast<__ubuf__ uint8_t*>(get_imm(0));
    __ubuf__ int32_t* idxBuf = reinterpret_cast<__ubuf__ int32_t*>(ub + kIdxOff);
    __ubuf__ int32_t* stepBufA = reinterpret_cast<__ubuf__ int32_t*>(ub + kStepAOff);
    __ubuf__ int32_t* stepBufB = reinterpret_cast<__ubuf__ int32_t*>(ub + kStepBOff);
    __ubuf__ uint32_t* idxU32 = reinterpret_cast<__ubuf__ uint32_t*>(idxBuf);
    const uint32_t stageAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(ub));

    // Issue tiny host-precomputed index load FIRST with EVENT_ID1 so doubling overlaps large input MTE2 loads!
    auto const* extGm = reinterpret_cast<__gm__ const uint8_t*>(tiling) + sizeof(ConcatDHeader);
    if (sub == 1U) {
        Load1D(reinterpret_cast<__ubuf__ uint8_t*>(idxBuf), extGm, Align32U32(totalElems << 2));
    } else if (sub >= 2U) {
        const uint32_t seedBytes = Align32U32((gRows * rowElems) << 2);
        Load1D(reinterpret_cast<__ubuf__ uint8_t*>(idxBuf), extGm, seedBytes);
        if (sub == 3U) {
            Load1D(reinterpret_cast<__ubuf__ uint8_t*>(stepBufA), extGm + 512U, seedBytes);
        }
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    }

    __gm__ const uint32_t* wArr = h->cachedWidths;
    if (nIn == 2U) {
        const uint32_t b0 = rows * h->cachedWidths[0];
        const uint32_t b1 = rows * h->cachedWidths[1];
        Load1D(ub, reinterpret_cast<__gm__ const uint8_t*>(gmPtrs[0]), b0);
        Load1D(ub + StageStride32(b0), reinterpret_cast<__gm__ const uint8_t*>(gmPtrs[1]), b1);
    } else {
        if (nIn > CONCAT_D_HEADER_WIDTHS) {
            PreloadColdMetaL1(tiling, gmPtrs, nIn, true);
            wArr = reinterpret_cast<__gm__ const uint32_t*>(extGm);
        }
        uint32_t stOff = 0U;
        for (uint32_t i = 0U; i < nIn; ++i) {
            const uint32_t w = wArr[i];
            if (w == 0U) continue;
            auto const* src = reinterpret_cast<__gm__ const uint8_t*>(gmPtrs[i]);
            Load1D(ub + stOff, src, rows * w);
            stOff += StageStride32(rows * w);
        }
    }
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    // Single shared doubling path (zero duplicate code -> lean ~2.2 KB leaf!): runs IN PARALLEL with input MTE2!
    bool needDouble = (sub >= 2U);
    uint32_t seedRows = gRows;
    uint32_t firstW = h->param2;
    if (sub == 0U) {
        if constexpr (kIs4B) {
            needDouble = SeedGatherIndexOnly<2U, 1U>(nIn, rows, rows, gRows, rowElems, allEqWidth,
                                                     wArr, idxBuf, stepBufA, seedRows, firstW);
        } else {
            needDouble = SeedGatherIndexOnly<1U, 1U>(nIn, rows, rows, gRows, rowElems, allEqWidth,
                                                     wArr, idxBuf, stepBufA, seedRows, firstW);
        }
    } else if (sub >= 2U) {
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    }
    if (needDouble) {
        if (allEqWidth) {
            DoubleGatherIdxVAdds(idxBuf, seedRows, rows, rowElems, firstW);
        } else {
            DoubleGatherIdxPingPong(idxBuf, stepBufA, stepBufB, seedRows, rows, rowElems);
        }
    }

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    set_mask_norm();
    if constexpr (kIs4B) {
        VGather4B(reinterpret_cast<__ubuf__ uint32_t*>(ub + kOutOff), idxU32, stageAddr, totalElems);
        set_vector_mask(~0ULL, ~0ULL);
    } else {
        VGather2B(reinterpret_cast<__ubuf__ uint16_t*>(ub + kOutOff), idxU32, stageAddr, totalElems);
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    Store1D(reinterpret_cast<__gm__ uint8_t*>(output), ub + kOutOff, totalBytes);
}

__aicore__ inline void RunMicroUnal2DGather4B(GM_ADDR inputs, GM_ADDR output, GM_ADDR tiling) {
    RunMicroUnal2DGatherImpl<true>(inputs, output, tiling);
}
__aicore__ inline void RunMicroUnal2DGather2B(GM_ADDR inputs, GM_ADDR output, GM_ADDR tiling) {
    RunMicroUnal2DGatherImpl<false>(inputs, output, tiling);
}

// ============================================================================
// schMode 5: MicroUnal2DGather1B — Standalone Lean 1B Single-Tile vconv+vgather+vconv Leaf
// ============================================================================
__aicore__ inline void RunMicroUnal2DGather1B(GM_ADDR inputs, GM_ADDR output, GM_ADDR tiling) {
    constexpr uint32_t kHalfStageOff = 24576U;  // 48 KiB (24576..73728)
    constexpr uint32_t kHalfPackOff  = 73728U;  // 20.5 KiB (73728..94464)
    constexpr uint32_t kRawPackOff   = 94464U;  // 10.5 KiB (94464..104960)
    constexpr uint32_t kIdxOff       = 104960U; // 41.5 KiB (104960..146432)
    constexpr uint32_t kStepAOff     = 24576U;  // 40 KiB (reuses halfStage during index build!)
    constexpr uint32_t kStepBOff     = 146432U; // 41.5 KiB (146432..187904 <= 192000)

    dc_preload(reinterpret_cast<__gm__ uint64_t*>(const_cast<__gm__ uint8_t*>(
                   reinterpret_cast<__gm__ const uint8_t*>(tiling))), 0);
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(const_cast<__gm__ uint8_t*>(
                   reinterpret_cast<__gm__ const uint8_t*>(inputs))), 0);

    auto const* h = reinterpret_cast<__gm__ const ConcatDHeader*>(tiling);
    auto const* gmPtrs = InputPtrTable(inputs);
    dc_preload(const_cast<__gm__ uint64_t*>(gmPtrs), 0);
    const uint32_t meta0 = h->meta0;
    const uint32_t nIn = CONCAT_D_UNPACK_NIN(meta0);
    const uint32_t sub = CONCAT_D_UNPACK_SUBMODE(meta0);
    const uint32_t flags = CONCAT_D_UNPACK_FLAGS(meta0);
    const bool allEqWidth = (flags & CONCAT_D_FLAG_ALL_EQ_WIDTH) != 0U;
    const uint32_t totalBytes = h->totalBytes32;
    const uint32_t rows = h->outerCount32;
    const uint32_t gRows = h->param0;
    const uint32_t rowElems = h->param1;

    __ubuf__ uint8_t* ub = reinterpret_cast<__ubuf__ uint8_t*>(get_imm(0));
    __ubuf__ int32_t* idxBuf = reinterpret_cast<__ubuf__ int32_t*>(ub + kIdxOff);
    __ubuf__ int32_t* stepBufA = reinterpret_cast<__ubuf__ int32_t*>(ub + kStepAOff);
    __ubuf__ int32_t* stepBufB = reinterpret_cast<__ubuf__ int32_t*>(ub + kStepBOff);
    auto const* extGm = reinterpret_cast<__gm__ const uint8_t*>(tiling) + sizeof(ConcatDHeader);

    if (sub == 1U) {
        Load1D(reinterpret_cast<__ubuf__ uint8_t*>(idxBuf), extGm, Align32U32(totalBytes << 2));
    } else if (sub >= 2U) {
        const uint32_t seedBytes = Align32U32((gRows * rowElems) << 2);
        Load1D(reinterpret_cast<__ubuf__ uint8_t*>(idxBuf), extGm, seedBytes);
        if (sub == 3U) {
            Load1D(reinterpret_cast<__ubuf__ uint8_t*>(stepBufA), extGm + 512U, seedBytes);
        }
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    }

    __gm__ const uint32_t* wArr = h->cachedWidths;
    if (nIn > CONCAT_D_HEADER_WIDTHS) {
        PreloadColdMetaL1(tiling, gmPtrs, nIn, true);
        wArr = reinterpret_cast<__gm__ const uint32_t*>(extGm);
    }
    uint32_t stOff = 0U;
    for (uint32_t i = 0U; i < nIn; ++i) {
        const uint32_t w = wArr[i];
        if (w == 0U) continue;
        auto const* src = reinterpret_cast<__gm__ const uint8_t*>(gmPtrs[i]);
        Load1D(ub + stOff, src, rows * w);
        stOff += StageStride32(rows * w);
    }
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    bool needDouble = (sub >= 2U);
    uint32_t seedRows = gRows;
    uint32_t firstW = h->param2;
    if (sub == 0U) {
        needDouble = SeedGatherIndexOnly<0U, 2U>(nIn, rows, rows, gRows, rowElems, allEqWidth,
                                                 wArr, idxBuf, stepBufA, seedRows, firstW);
    } else if (sub >= 2U) {
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    }
    if (needDouble) {
        if (allEqWidth) {
            DoubleGatherIdxVAdds(idxBuf, seedRows, rows, rowElems, firstW << 1);
        } else {
            DoubleGatherIdxPingPong(idxBuf, stepBufA, stepBufB, seedRows, rows, rowElems);
        }
    }

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    set_mask_norm();
    set_vector_mask(~0ULL, ~0ULL);
    __ubuf__ half* halfStage = reinterpret_cast<__ubuf__ half*>(ub + kHalfStageOff);
    __ubuf__ half* halfPack  = reinterpret_cast<__ubuf__ half*>(ub + kHalfPackOff);
    __ubuf__ int8_t* rawPack = reinterpret_cast<__ubuf__ int8_t*>(ub + kRawPackOff);
    const uint32_t repsStage = (stOff + 127U) >> 7;
    const uint32_t repsPack = (totalBytes + 127U) >> 7;
    vconv_s82f16(halfStage, reinterpret_cast<__ubuf__ int8_t*>(ub), static_cast<uint8_t>(repsStage), 1, 1, 8, 4);
    pipe_barrier(PIPE_V);
    VGather2B(reinterpret_cast<__ubuf__ uint16_t*>(halfPack), reinterpret_cast<__ubuf__ uint32_t*>(idxBuf),
              static_cast<uint32_t>(reinterpret_cast<uint64_t>(halfStage)), totalBytes);
    pipe_barrier(PIPE_V);
    vconv_f162s8r(rawPack, halfPack, static_cast<uint8_t>(repsPack), 1, 1, 4, 8);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    Store1D(reinterpret_cast<__gm__ uint8_t*>(output), reinterpret_cast<__ubuf__ const uint8_t*>(rawPack), totalBytes);
}

// ============================================================================
// schMode 11: MicroUnal2DOther — RowSeamOR (2) / Fallback (3)
// ============================================================================
__aicore__ inline void RunMicroUnal2DOther(GM_ADDR inputs, GM_ADDR output, GM_ADDR tiling) {
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(const_cast<__gm__ uint8_t*>(
                   reinterpret_cast<__gm__ const uint8_t*>(tiling))), 0);
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(const_cast<__gm__ uint8_t*>(
                   reinterpret_cast<__gm__ const uint8_t*>(inputs))), 0);

    auto const* h = reinterpret_cast<__gm__ const ConcatDHeader*>(tiling);
    auto const* gmPtrs = InputPtrTable(inputs);
    dc_preload(const_cast<__gm__ uint64_t*>(gmPtrs), 0);
    const uint32_t meta0 = h->meta0;
    const uint32_t nIn = CONCAT_D_UNPACK_NIN(meta0);
    const uint32_t sub = CONCAT_D_UNPACK_SUBMODE(meta0);
    const uint32_t totalBytes = h->totalBytes32;
    const uint32_t rows = h->outerCount32;
    const uint32_t outRowBytes = h->outputRowBytes32;

    __gm__ const uint32_t* wArr = h->cachedWidths;
    if (nIn > CONCAT_D_HEADER_WIDTHS) {
        PreloadColdMetaL1(tiling, gmPtrs, nIn, true);
        wArr = reinterpret_cast<__gm__ const uint32_t*>(
            reinterpret_cast<__gm__ const uint8_t*>(tiling) + sizeof(ConcatDHeader));
    }

    __ubuf__ uint8_t* ub = reinterpret_cast<__ubuf__ uint8_t*>(get_imm(0));
    __gm__ uint8_t* outGm = reinterpret_cast<__gm__ uint8_t*>(output);

    if (sub == 2U) {
        // Row-Wise Seam-OR (narrow-row micro 2D, outputRowBytes <= 256B, rows * activeInputs <= 256)
        __ubuf__ uint8_t* seamUb = ub + 16384U;                            // 8 KiB (256 x 32B)
        uint16_t seamBlk[CONCAT_D_MAX_CACHED_INPUTS];                      // L1D!
        set_mov_pad_val(static_cast<uint64_t>(0));
        uint32_t dstOff = 0U;
        uint32_t seamCnt = 0U;
        for (uint32_t r = 0U; r < rows; ++r) {
            for (uint32_t i = 0U; i < nIn; ++i) {
                const uint32_t w = wArr[i];
                if (w == 0U) continue;
                auto const* src = reinterpret_cast<__gm__ const uint8_t*>(gmPtrs[i]) + r * w;
                SeamOrAppendPiece(ub, seamUb, seamBlk, seamCnt, dstOff, src, w);
            }
        }
        SeamOrMergeAndStore(outGm, ub, seamUb, seamBlk, seamCnt, totalBytes);
        return;
    }

    // sub == 3U: Rare 2D fallback (high fan-in + wide rows exceeding Seam-OR budget)
    const uint16_t rows16 = static_cast<uint16_t>(rows);
    uint32_t off = 0U;
    for (uint32_t i = 0U; i < nIn; ++i) {
        const uint32_t w = wArr[i];
        if (w == 0U) continue;
        auto const* src = reinterpret_cast<__gm__ const uint8_t*>(gmPtrs[i]);
        Load2D(ub + off, src, rows16, w, 0U);
        off += Align32U32(w) * rows;
    }
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    off = 0U;
    uint32_t prefix = 0U;
    for (uint32_t i = 0U; i < nIn; ++i) {
        const uint32_t w = wArr[i];
        if (w == 0U) continue;
        Store2D(outGm + prefix, ub + off, rows16, w, outRowBytes - w);
        off += Align32U32(w) * rows;
        prefix += w;
    }
}

// ============================================================================
// schMode 2: FlatStream — Multi-Core Quotient-Remainder Byte Split + Raw Ping-Pong
// ============================================================================
__aicore__ inline void RunFlatStream(GM_ADDR inputs, GM_ADDR output, GM_ADDR tiling) {
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(const_cast<__gm__ uint8_t*>(
                   reinterpret_cast<__gm__ const uint8_t*>(tiling))), 0);
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(const_cast<__gm__ uint8_t*>(
                   reinterpret_cast<__gm__ const uint8_t*>(inputs))), 0);

    auto const* h = reinterpret_cast<__gm__ const ConcatDHeader*>(tiling);
    auto const* extW = reinterpret_cast<__gm__ const uint32_t*>(
        reinterpret_cast<__gm__ const uint8_t*>(tiling) + sizeof(ConcatDHeader));
    auto const* gmPtrs = InputPtrTable(inputs);

    const uint32_t meta0 = h->meta0;
    const uint32_t flags = CONCAT_D_UNPACK_FLAGS(meta0);
    const bool useExt64 = (flags & CONCAT_D_FLAG_USE_EXT64) != 0U;
    const bool useCached = (flags & CONCAT_D_FLAG_HAS_CACHED) != 0U;
    const bool l2Bypass = (flags & CONCAT_D_FLAG_L2_BYPASS) != 0U;
    const uint32_t inputCount = useExt64 ? h->fullInputCount : CONCAT_D_UNPACK_NIN(meta0);
    const uint32_t cores = useExt64 ? h->fullCores : CONCAT_D_UNPACK_CORES(meta0);
    const uint64_t totalBytes = useExt64 ? h->totalBytes64 : static_cast<uint64_t>(h->totalBytes32);
    const uint64_t outerCount = useExt64 ? h->outerCount64 : static_cast<uint64_t>(h->outerCount32);
    const uint64_t outRowBytes = useExt64 ? h->outputRowBytes64 : static_cast<uint64_t>(h->outputRowBytes32);
    const uint32_t slotBytes = h->tileBytes;
    const uint64_t quantum = h->param0;

    const uint64_t core = static_cast<uint64_t>(GetBlockIdx());
    if (core >= cores || totalBytes == 0ULL) return;

    PreloadColdMetaL1(tiling, gmPtrs, inputCount, useCached);

    const uint64_t totalUnits = (totalBytes + quantum - 1ULL) / quantum;
    const uint64_t baseU = totalUnits / cores;
    const uint64_t extraU = totalUnits % cores;
    const uint64_t uBegin = core * baseU + MinU64(core, extraU);
    const uint64_t uCount = baseU + (core < extraU ? 1ULL : 0ULL);
    const uint64_t start = uBegin * quantum;
    if (start >= totalBytes || uCount == 0ULL) return;
    const uint64_t stop = MinU64(totalBytes, (uBegin + uCount) * quantum);

    __ubuf__ uint8_t* ub = reinterpret_cast<__ubuf__ uint8_t*>(get_imm(0));
    RawPingPongCopier copier(ub, reinterpret_cast<__gm__ uint8_t*>(output), slotBytes, l2Bypass);

    ListTensorDesc listDesc;
    if (!useCached) {
        listDesc.Init(reinterpret_cast<__gm__ void*>(inputs));
    }

    uint64_t row = (outerCount == 1ULL) ? 0ULL : (start / outRowBytes);
    uint64_t col = start - row * outRowBytes;
    uint64_t pos = start;
    while (pos < stop) {
        for (uint32_t i = 0U; i < inputCount && pos < stop; ++i) {
            uint64_t w = 0ULL;
            __gm__ const uint8_t* srcPtr = nullptr;
            GetWidthAndPtr(useCached, h, extW, gmPtrs, listDesc, i, w, srcPtr);
            if (col >= w) {
                col -= w;
                continue;
            }
            const uint64_t take = MinU64(w - col, stop - pos);
            if (take > 0ULL) {
                copier.Copy1D(srcPtr + row * w + col, pos, take);
                pos += take;
            }
            col = 0ULL;
        }
        ++row;
    }
    copier.Finish();
}

// ============================================================================
// schMode 3: AlignedRowPack — Zero-Vector 2D MTE2 -> 1D MTE3 Pack (Ping-Pong!)
// ============================================================================
__aicore__ inline void RunAlignedRowPack(GM_ADDR inputs, GM_ADDR output, GM_ADDR tiling) {
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(const_cast<__gm__ uint8_t*>(
                   reinterpret_cast<__gm__ const uint8_t*>(tiling))), 0);
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(const_cast<__gm__ uint8_t*>(
                   reinterpret_cast<__gm__ const uint8_t*>(inputs))), 0);

    auto const* h = reinterpret_cast<__gm__ const ConcatDHeader*>(tiling);
    auto const* extW = reinterpret_cast<__gm__ const uint32_t*>(
        reinterpret_cast<__gm__ const uint8_t*>(tiling) + sizeof(ConcatDHeader));
    auto const* gmPtrs = InputPtrTable(inputs);

    const uint32_t meta0 = h->meta0;
    const uint32_t flags = CONCAT_D_UNPACK_FLAGS(meta0);
    const bool useExt64 = (flags & CONCAT_D_FLAG_USE_EXT64) != 0U;
    const bool l2Bypass = (flags & CONCAT_D_FLAG_L2_BYPASS) != 0U;
    const uint32_t inputCount = useExt64 ? h->fullInputCount : CONCAT_D_UNPACK_NIN(meta0);
    const uint32_t cores = useExt64 ? h->fullCores : CONCAT_D_UNPACK_CORES(meta0);
    const uint64_t outerCount = useExt64 ? h->outerCount64 : static_cast<uint64_t>(h->outerCount32);
    const uint32_t outRowBytes = h->outputRowBytes32;
    const uint32_t slotBytes = h->tileBytes;
    const uint32_t batch = h->param0;

    const uint64_t core = static_cast<uint64_t>(GetBlockIdx());
    if (core >= cores) return;

    PreloadColdMetaL1(tiling, gmPtrs, inputCount, true);

    const uint64_t baseR = outerCount / cores;
    const uint64_t extraR = outerCount % cores;
    const uint64_t rBegin = core * baseR + MinU64(core, extraR);
    const uint64_t rEnd = rBegin + baseR + (core < extraR ? 1ULL : 0ULL);
    if (rBegin >= rEnd) return;

    __gm__ const uint32_t* wArr = (inputCount <= CONCAT_D_HEADER_WIDTHS) ? h->cachedWidths : extW;
    __ubuf__ uint8_t* ub = reinterpret_cast<__ubuf__ uint8_t*>(get_imm(0));
    __gm__ uint8_t* outGm = reinterpret_cast<__gm__ uint8_t*>(output);
    uint32_t tileIdx = 0U;

    // Register-cached 2-input fast path: zero GM metadata re-reads across tiles!
    if (inputCount == 2U) {
        const uint32_t w0 = wArr[0];
        const uint32_t w1 = wArr[1];
        auto const* p0 = MaybeL2Bypass(reinterpret_cast<__gm__ const uint8_t*>(gmPtrs[0]), l2Bypass);
        auto const* p1 = MaybeL2Bypass(reinterpret_cast<__gm__ const uint8_t*>(gmPtrs[1]), l2Bypass);
        const uint32_t gap0 = (outRowBytes - w0) >> 5;
        const uint32_t gap1 = (outRowBytes - w1) >> 5;
        for (uint64_t row = rBegin; row < rEnd; row += batch, ++tileIdx) {
            const uint32_t n = static_cast<uint32_t>(MinU64(batch, rEnd - row));
            const uint32_t slot = tileIdx & 1U;
            const event_t ev = slot ? EVENT_ID1 : EVENT_ID0;
            if (tileIdx >= 2U) {
                wait_flag(PIPE_MTE3, PIPE_MTE2, ev);
            }
            __ubuf__ uint8_t* slotUb = ub + slot * slotBytes;
            if (w0 > 0U) Load2D(slotUb, p0 + row * static_cast<uint64_t>(w0), static_cast<uint16_t>(n), w0, gap0);
            if (w1 > 0U) Load2D(slotUb + w0, p1 + row * static_cast<uint64_t>(w1), static_cast<uint16_t>(n), w1, gap1);
            set_flag(PIPE_MTE2, PIPE_MTE3, ev);
            wait_flag(PIPE_MTE2, PIPE_MTE3, ev);
            Store1D(outGm + row * static_cast<uint64_t>(outRowBytes), slotUb, n * outRowBytes);
            set_flag(PIPE_MTE3, PIPE_MTE2, ev);
        }
    } else {
        for (uint64_t row = rBegin; row < rEnd; row += batch, ++tileIdx) {
            const uint32_t n = static_cast<uint32_t>(MinU64(batch, rEnd - row));
            const uint32_t slot = tileIdx & 1U;
            const event_t ev = slot ? EVENT_ID1 : EVENT_ID0;
            if (tileIdx >= 2U) {
                wait_flag(PIPE_MTE3, PIPE_MTE2, ev);
            }
            __ubuf__ uint8_t* slotUb = ub + slot * slotBytes;
            uint32_t prefix = 0U;
            for (uint32_t i = 0U; i < inputCount; ++i) {
                const uint32_t w = wArr[i];
                if (w == 0U) continue;
                auto const* src = MaybeL2Bypass(reinterpret_cast<__gm__ const uint8_t*>(gmPtrs[i]), l2Bypass);
                Load2D(slotUb + prefix, src + row * static_cast<uint64_t>(w),
                       static_cast<uint16_t>(n), w, (outRowBytes - w) >> 5);
                prefix += w;
            }
            set_flag(PIPE_MTE2, PIPE_MTE3, ev);
            wait_flag(PIPE_MTE2, PIPE_MTE3, ev);
            Store1D(outGm + row * static_cast<uint64_t>(outRowBytes), slotUb, n * outRowBytes);
            set_flag(PIPE_MTE3, PIPE_MTE2, ev);
        }
    }
    if (tileIdx >= 1U) wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    if (tileIdx >= 2U) wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
}

// ============================================================================
// schMode 4/6/7: NarrowGather — Zero-Stack 3-Stage MTE2 || V || MTE3 (4B/2B/1B!)
// ============================================================================
__aicore__ inline void RunNarrowGather4B(GM_ADDR inputs, GM_ADDR output, GM_ADDR tiling) {
    constexpr uint32_t kStageSlot = 36864U;   // 36 KiB x 2 = 72 KiB (0..73728)
    constexpr uint32_t kPackSlot  = 32768U;   // 32 KiB x 2 = 64 KiB (73728..139264)
    constexpr uint32_t kIndexOff  = 139264U;  // 32.25 KiB (139264..172288 <= 196608)

    dc_preload(reinterpret_cast<__gm__ uint64_t*>(const_cast<__gm__ uint8_t*>(
                   reinterpret_cast<__gm__ const uint8_t*>(tiling))), 0);
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(const_cast<__gm__ uint8_t*>(
                   reinterpret_cast<__gm__ const uint8_t*>(inputs))), 0);

    auto const* h = reinterpret_cast<__gm__ const ConcatDHeader*>(tiling);
    auto const* extW = reinterpret_cast<__gm__ const uint32_t*>(
        reinterpret_cast<__gm__ const uint8_t*>(tiling) + sizeof(ConcatDHeader));
    auto const* gmPtrs = InputPtrTable(inputs);
    dc_preload(const_cast<__gm__ uint64_t*>(gmPtrs), 0);

    const uint32_t meta0 = h->meta0;
    const uint32_t flags = CONCAT_D_UNPACK_FLAGS(meta0);
    const bool useExt64 = (flags & CONCAT_D_FLAG_USE_EXT64) != 0U;
    const bool l2Bypass = (flags & CONCAT_D_FLAG_L2_BYPASS) != 0U;
    const bool allEqWidth = (flags & CONCAT_D_FLAG_ALL_EQ_WIDTH) != 0U;
    const uint32_t inputCount = useExt64 ? h->fullInputCount : CONCAT_D_UNPACK_NIN(meta0);
    const uint32_t cores = useExt64 ? h->fullCores : CONCAT_D_UNPACK_CORES(meta0);
    const uint32_t rowAlign = CONCAT_D_UNPACK_ROWALIGN(meta0);
    const uint64_t outerCount = useExt64 ? h->outerCount64 : static_cast<uint64_t>(h->outerCount32);
    const uint32_t outRowBytes = h->outputRowBytes32;
    const uint32_t rowElems = outRowBytes >> 2;
    const uint32_t batch = h->param0;
    const uint32_t gRows = h->param1;

    uint64_t rBegin = 0ULL;
    uint64_t rEnd = outerCount;
    if (cores > 1U) {
        const uint64_t core = static_cast<uint64_t>(GetBlockIdx());
        if (core >= cores) return;
        const uint64_t totalUnits = (outerCount + rowAlign - 1ULL) / rowAlign;
        const uint64_t baseU = totalUnits / cores;
        const uint64_t extraU = totalUnits % cores;
        const uint64_t uBegin = core * baseU + MinU64(core, extraU);
        const uint64_t uCount = baseU + (core < extraU ? 1ULL : 0ULL);
        rBegin = uBegin * rowAlign;
        if (rBegin >= outerCount || uCount == 0ULL) return;
        rEnd = MinU64(outerCount, (uBegin + uCount) * rowAlign);
    }

    if (inputCount > CONCAT_D_HEADER_WIDTHS) {
        PreloadColdMetaL1(tiling, gmPtrs, inputCount, true);
    }

    __gm__ const uint32_t* wArr = (inputCount <= CONCAT_D_HEADER_WIDTHS) ? h->cachedWidths : extW;
    __ubuf__ uint8_t* ub = reinterpret_cast<__ubuf__ uint8_t*>(get_imm(0));
    __ubuf__ int32_t* idxBuf = reinterpret_cast<__ubuf__ int32_t*>(ub + kIndexOff);
    __ubuf__ int32_t* stepBufA = reinterpret_cast<__ubuf__ int32_t*>(ub + 2U * kStageSlot);
    __ubuf__ int32_t* stepBufB = reinterpret_cast<__ubuf__ int32_t*>(ub + 2U * kStageSlot + kPackSlot);
    __gm__ uint8_t* outGm = reinterpret_cast<__gm__ uint8_t*>(output);
    __ubuf__ uint32_t* idxU32 = reinterpret_cast<__ubuf__ uint32_t*>(idxBuf);

    const uint32_t firstN = static_cast<uint32_t>(MinU64(batch, rEnd - rBegin));
    ReadNarrowStage(ub, kStageSlot, inputCount, batch, wArr, gmPtrs, l2Bypass, rBegin, firstN, 0U);

    const uint32_t buildRows = (rEnd - rBegin <= batch) ? firstN : batch;
    BuildDenseGatherIndexFast<2U, 1U>(inputCount, buildRows, batch, gRows, rowElems, allEqWidth,
                                      wArr, idxBuf, stepBufA, stepBufB);

    if (rEnd - rBegin <= batch) {
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        __ubuf__ uint32_t* packedSlot = reinterpret_cast<__ubuf__ uint32_t*>(ub + 2U * kStageSlot);
        const uint32_t stageAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(ub));
        VGather4B(packedSlot, idxU32, stageAddr, firstN * rowElems);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
        Store1D(outGm + rBegin * static_cast<uint64_t>(outRowBytes),
                reinterpret_cast<__ubuf__ const uint8_t*>(packedSlot), firstN * outRowBytes);
        set_vector_mask(~0ULL, ~0ULL);
        return;
    }

    uint32_t tileIdx = 0U;
    for (uint64_t row = rBegin; row < rEnd; row += batch, ++tileIdx) {
        const uint32_t n = static_cast<uint32_t>(MinU64(batch, rEnd - row));
        const uint32_t slot = tileIdx & 1U;
        const event_t evIn = slot ? EVENT_ID1 : EVENT_ID0;
        const event_t evOut = slot ? EVENT_ID3 : EVENT_ID2;

        if (row + batch < rEnd) {
            const uint32_t nxtSlot = slot ^ 1U;
            if (tileIdx >= 1U) {
                wait_flag(PIPE_V, PIPE_MTE2, nxtSlot ? EVENT_ID1 : EVENT_ID0);
            }
            const uint32_t nxtN = static_cast<uint32_t>(MinU64(batch, rEnd - (row + batch)));
            ReadNarrowStage(ub, kStageSlot, inputCount, batch, wArr, gmPtrs, l2Bypass,
                            row + batch, nxtN, nxtSlot);
        }

        wait_flag(PIPE_MTE2, PIPE_V, evIn);
        if (tileIdx >= 2U) {
            wait_flag(PIPE_MTE3, PIPE_V, evOut);
        }

        __ubuf__ uint8_t* stageSlot = ub + slot * kStageSlot;
        __ubuf__ uint32_t* packedSlot = reinterpret_cast<__ubuf__ uint32_t*>(
            ub + 2U * kStageSlot + slot * kPackSlot);
        const uint32_t stageAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(stageSlot));
        VGather4B(packedSlot, idxU32, stageAddr, n * rowElems);
        set_flag(PIPE_V, PIPE_MTE2, evIn);
        set_flag(PIPE_V, PIPE_MTE3, evOut);
        wait_flag(PIPE_V, PIPE_MTE3, evOut);
        Store1D(outGm + row * static_cast<uint64_t>(outRowBytes),
                reinterpret_cast<__ubuf__ const uint8_t*>(packedSlot), n * outRowBytes);
        set_flag(PIPE_MTE3, PIPE_V, evOut);
    }

    const uint32_t usedSlots = tileIdx < 2U ? tileIdx : 2U;
    for (uint32_t s = 0U; s < usedSlots; ++s) {
        wait_flag(PIPE_V, PIPE_MTE2, s ? EVENT_ID1 : EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_V, s ? EVENT_ID3 : EVENT_ID2);
    }
    set_vector_mask(~0ULL, ~0ULL);
}

__aicore__ inline void RunNarrowGather2B(GM_ADDR inputs, GM_ADDR output, GM_ADDR tiling) {
    constexpr uint32_t kStageSlot = 24576U;   // 24 KiB x 2 = 48 KiB (0..49152)
    constexpr uint32_t kPackSlot  = 20480U;   // 20 KiB x 2 = 40 KiB (49152..90112)
    constexpr uint32_t kIndexOff  = 90112U;   // 41.25 KiB (90112..131584 <= 196608)

    dc_preload(reinterpret_cast<__gm__ uint64_t*>(const_cast<__gm__ uint8_t*>(
                   reinterpret_cast<__gm__ const uint8_t*>(tiling))), 0);
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(const_cast<__gm__ uint8_t*>(
                   reinterpret_cast<__gm__ const uint8_t*>(inputs))), 0);

    auto const* h = reinterpret_cast<__gm__ const ConcatDHeader*>(tiling);
    auto const* extW = reinterpret_cast<__gm__ const uint32_t*>(
        reinterpret_cast<__gm__ const uint8_t*>(tiling) + sizeof(ConcatDHeader));
    auto const* gmPtrs = InputPtrTable(inputs);
    dc_preload(const_cast<__gm__ uint64_t*>(gmPtrs), 0);

    const uint32_t meta0 = h->meta0;
    const uint32_t flags = CONCAT_D_UNPACK_FLAGS(meta0);
    const bool useExt64 = (flags & CONCAT_D_FLAG_USE_EXT64) != 0U;
    const bool l2Bypass = (flags & CONCAT_D_FLAG_L2_BYPASS) != 0U;
    const bool allEqWidth = (flags & CONCAT_D_FLAG_ALL_EQ_WIDTH) != 0U;
    const uint32_t inputCount = useExt64 ? h->fullInputCount : CONCAT_D_UNPACK_NIN(meta0);
    const uint32_t cores = useExt64 ? h->fullCores : CONCAT_D_UNPACK_CORES(meta0);
    const uint32_t rowAlign = CONCAT_D_UNPACK_ROWALIGN(meta0);
    const uint64_t outerCount = useExt64 ? h->outerCount64 : static_cast<uint64_t>(h->outerCount32);
    const uint32_t outRowBytes = h->outputRowBytes32;
    const uint32_t rowElems = outRowBytes >> 1;
    const uint32_t batch = h->param0;
    const uint32_t gRows = h->param1;

    uint64_t rBegin = 0ULL;
    uint64_t rEnd = outerCount;
    if (cores > 1U) {
        const uint64_t core = static_cast<uint64_t>(GetBlockIdx());
        if (core >= cores) return;
        const uint64_t totalUnits = (outerCount + rowAlign - 1ULL) / rowAlign;
        const uint64_t baseU = totalUnits / cores;
        const uint64_t extraU = totalUnits % cores;
        const uint64_t uBegin = core * baseU + MinU64(core, extraU);
        const uint64_t uCount = baseU + (core < extraU ? 1ULL : 0ULL);
        rBegin = uBegin * rowAlign;
        if (rBegin >= outerCount || uCount == 0ULL) return;
        rEnd = MinU64(outerCount, (uBegin + uCount) * rowAlign);
    }

    if (inputCount > CONCAT_D_HEADER_WIDTHS) {
        PreloadColdMetaL1(tiling, gmPtrs, inputCount, true);
    }

    __gm__ const uint32_t* wArr = (inputCount <= CONCAT_D_HEADER_WIDTHS) ? h->cachedWidths : extW;
    __ubuf__ uint8_t* ub = reinterpret_cast<__ubuf__ uint8_t*>(get_imm(0));
    __ubuf__ int32_t* idxBuf = reinterpret_cast<__ubuf__ int32_t*>(ub + kIndexOff);
    __ubuf__ int32_t* stepBufA = reinterpret_cast<__ubuf__ int32_t*>(ub + 2U * kStageSlot);
    __ubuf__ int32_t* stepBufB = reinterpret_cast<__ubuf__ int32_t*>(ub + 131584U); // 40 KiB free (..172544 <= 188416)
    __gm__ uint8_t* outGm = reinterpret_cast<__gm__ uint8_t*>(output);
    __ubuf__ uint32_t* idxU32 = reinterpret_cast<__ubuf__ uint32_t*>(idxBuf);

    const uint32_t firstN = static_cast<uint32_t>(MinU64(batch, rEnd - rBegin));
    ReadNarrowStage(ub, kStageSlot, inputCount, batch, wArr, gmPtrs, l2Bypass, rBegin, firstN, 0U);

    const uint32_t buildRows = (rEnd - rBegin <= batch) ? firstN : batch;
    BuildDenseGatherIndexFast<1U, 1U>(inputCount, buildRows, batch, gRows, rowElems, allEqWidth,
                                      wArr, idxBuf, stepBufA, stepBufB);

    if (rEnd - rBegin <= batch) {
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        __ubuf__ uint16_t* packedSlot = reinterpret_cast<__ubuf__ uint16_t*>(ub + 2U * kStageSlot);
        const uint32_t stageAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(ub));
        VGather2B(packedSlot, idxU32, stageAddr, firstN * rowElems);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
        Store1D(outGm + rBegin * static_cast<uint64_t>(outRowBytes),
                reinterpret_cast<__ubuf__ const uint8_t*>(packedSlot), firstN * outRowBytes);
        return;
    }

    uint32_t tileIdx = 0U;
    for (uint64_t row = rBegin; row < rEnd; row += batch, ++tileIdx) {
        const uint32_t n = static_cast<uint32_t>(MinU64(batch, rEnd - row));
        const uint32_t slot = tileIdx & 1U;
        const event_t evIn = slot ? EVENT_ID1 : EVENT_ID0;
        const event_t evOut = slot ? EVENT_ID3 : EVENT_ID2;

        if (row + batch < rEnd) {
            const uint32_t nxtSlot = slot ^ 1U;
            if (tileIdx >= 1U) {
                wait_flag(PIPE_V, PIPE_MTE2, nxtSlot ? EVENT_ID1 : EVENT_ID0);
            }
            const uint32_t nxtN = static_cast<uint32_t>(MinU64(batch, rEnd - (row + batch)));
            ReadNarrowStage(ub, kStageSlot, inputCount, batch, wArr, gmPtrs, l2Bypass,
                            row + batch, nxtN, nxtSlot);
        }

        wait_flag(PIPE_MTE2, PIPE_V, evIn);
        if (tileIdx >= 2U) {
            wait_flag(PIPE_MTE3, PIPE_V, evOut);
        }

        __ubuf__ uint8_t* stageSlot = ub + slot * kStageSlot;
        __ubuf__ uint16_t* packedSlot = reinterpret_cast<__ubuf__ uint16_t*>(
            ub + 2U * kStageSlot + slot * kPackSlot);
        const uint32_t stageAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(stageSlot));
        VGather2B(packedSlot, idxU32, stageAddr, n * rowElems);
        set_flag(PIPE_V, PIPE_MTE2, evIn);
        set_flag(PIPE_V, PIPE_MTE3, evOut);
        wait_flag(PIPE_V, PIPE_MTE3, evOut);
        Store1D(outGm + row * static_cast<uint64_t>(outRowBytes),
                reinterpret_cast<__ubuf__ const uint8_t*>(packedSlot), n * outRowBytes);
        set_flag(PIPE_MTE3, PIPE_V, evOut);
    }

    const uint32_t usedSlots = tileIdx < 2U ? tileIdx : 2U;
    for (uint32_t s = 0U; s < usedSlots; ++s) {
        wait_flag(PIPE_V, PIPE_MTE2, s ? EVENT_ID1 : EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_V, s ? EVENT_ID3 : EVENT_ID2);
    }
}

__aicore__ inline void RunNarrowGather1B(GM_ADDR inputs, GM_ADDR output, GM_ADDR tiling) {
    constexpr uint32_t kRawStageSlot = 12288U;  // 12 KiB x 2 = 24 KiB (0..24576)
    constexpr uint32_t kHalfStageOff = 24576U;  // 24 KiB (24576..49152)
    constexpr uint32_t kHalfPackOff  = 49152U;  // 20 KiB (49152..69632)
    constexpr uint32_t kRawPackOff   = 69632U;  // 10 KiB x 2 = 20 KiB (69632..90112)
    constexpr uint32_t kRawPackSlot  = 10240U;
    constexpr uint32_t kIndexOff     = 90112U;  // 41.25 KiB (90112..131584 <= 196608)

    dc_preload(reinterpret_cast<__gm__ uint64_t*>(const_cast<__gm__ uint8_t*>(
                   reinterpret_cast<__gm__ const uint8_t*>(tiling))), 0);
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(const_cast<__gm__ uint8_t*>(
                   reinterpret_cast<__gm__ const uint8_t*>(inputs))), 0);

    auto const* h = reinterpret_cast<__gm__ const ConcatDHeader*>(tiling);
    auto const* extW = reinterpret_cast<__gm__ const uint32_t*>(
        reinterpret_cast<__gm__ const uint8_t*>(tiling) + sizeof(ConcatDHeader));
    auto const* gmPtrs = InputPtrTable(inputs);
    dc_preload(const_cast<__gm__ uint64_t*>(gmPtrs), 0);

    const uint32_t meta0 = h->meta0;
    const uint32_t flags = CONCAT_D_UNPACK_FLAGS(meta0);
    const bool useExt64 = (flags & CONCAT_D_FLAG_USE_EXT64) != 0U;
    const bool l2Bypass = (flags & CONCAT_D_FLAG_L2_BYPASS) != 0U;
    const bool allEqWidth = (flags & CONCAT_D_FLAG_ALL_EQ_WIDTH) != 0U;
    const uint32_t inputCount = useExt64 ? h->fullInputCount : CONCAT_D_UNPACK_NIN(meta0);
    const uint32_t cores = useExt64 ? h->fullCores : CONCAT_D_UNPACK_CORES(meta0);
    const uint32_t rowAlign = CONCAT_D_UNPACK_ROWALIGN(meta0);
    const uint64_t outerCount = useExt64 ? h->outerCount64 : static_cast<uint64_t>(h->outerCount32);
    const uint32_t outRowBytes = h->outputRowBytes32;
    const uint32_t rowElems = outRowBytes;
    const uint32_t batch = h->param0;
    const uint32_t gRows = h->param1;
    const uint32_t totalRawStage = h->tileBytes;
    const uint32_t repsStage = (totalRawStage + 127U) >> 7;

    uint64_t rBegin = 0ULL;
    uint64_t rEnd = outerCount;
    if (cores > 1U) {
        const uint64_t core = static_cast<uint64_t>(GetBlockIdx());
        if (core >= cores) return;
        const uint64_t totalUnits = (outerCount + rowAlign - 1ULL) / rowAlign;
        const uint64_t baseU = totalUnits / cores;
        const uint64_t extraU = totalUnits % cores;
        const uint64_t uBegin = core * baseU + MinU64(core, extraU);
        const uint64_t uCount = baseU + (core < extraU ? 1ULL : 0ULL);
        rBegin = uBegin * rowAlign;
        if (rBegin >= outerCount || uCount == 0ULL) return;
        rEnd = MinU64(outerCount, (uBegin + uCount) * rowAlign);
    }

    if (inputCount > CONCAT_D_HEADER_WIDTHS) {
        PreloadColdMetaL1(tiling, gmPtrs, inputCount, true);
    }

    __gm__ const uint32_t* wArr = (inputCount <= CONCAT_D_HEADER_WIDTHS) ? h->cachedWidths : extW;
    __ubuf__ uint8_t* ub = reinterpret_cast<__ubuf__ uint8_t*>(get_imm(0));
    __ubuf__ int32_t* idxBuf = reinterpret_cast<__ubuf__ int32_t*>(ub + kIndexOff);
    __ubuf__ int32_t* stepBufA = reinterpret_cast<__ubuf__ int32_t*>(ub + kHalfStageOff);
    __ubuf__ int32_t* stepBufB = reinterpret_cast<__ubuf__ int32_t*>(ub + 131584U); // 40 KiB free (..172544 <= 188416)
    __ubuf__ half* halfStage = reinterpret_cast<__ubuf__ half*>(ub + kHalfStageOff);
    __ubuf__ half* halfPack  = reinterpret_cast<__ubuf__ half*>(ub + kHalfPackOff);
    __ubuf__ uint16_t* halfPackU16 = reinterpret_cast<__ubuf__ uint16_t*>(ub + kHalfPackOff);
    __ubuf__ uint32_t* idxU32 = reinterpret_cast<__ubuf__ uint32_t*>(idxBuf);
    const uint32_t halfStageAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(halfStage));
    __gm__ uint8_t* outGm = reinterpret_cast<__gm__ uint8_t*>(output);

    const uint32_t firstN = static_cast<uint32_t>(MinU64(batch, rEnd - rBegin));
    ReadNarrowStage(ub, kRawStageSlot, inputCount, batch, wArr, gmPtrs, l2Bypass, rBegin, firstN, 0U);

    const uint32_t buildRows = (rEnd - rBegin <= batch) ? firstN : batch;
    BuildDenseGatherIndexFast<0U, 2U>(inputCount, buildRows, batch, gRows, rowElems, allEqWidth,
                                      wArr, idxBuf, stepBufA, stepBufB);

    if (rEnd - rBegin <= batch) {
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        __ubuf__ int8_t* rawStage = reinterpret_cast<__ubuf__ int8_t*>(ub);
        __ubuf__ int8_t* rawPack  = reinterpret_cast<__ubuf__ int8_t*>(ub + kRawPackOff);
        const uint32_t repsPack = (firstN * rowElems + 127U) >> 7;
        vconv_s82f16(halfStage, rawStage, static_cast<uint8_t>(repsStage), 1, 1, 8, 4);
        pipe_barrier(PIPE_V);
        VGather2B(halfPackU16, idxU32, halfStageAddr, firstN * rowElems);
        pipe_barrier(PIPE_V);
        vconv_f162s8r(rawPack, halfPack, static_cast<uint8_t>(repsPack), 1, 1, 4, 8);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
        Store1D(outGm + rBegin * static_cast<uint64_t>(outRowBytes),
                reinterpret_cast<__ubuf__ const uint8_t*>(rawPack), firstN * outRowBytes);
        return;
    }

    uint32_t tileIdx = 0U;
    for (uint64_t row = rBegin; row < rEnd; row += batch, ++tileIdx) {
        const uint32_t n = static_cast<uint32_t>(MinU64(batch, rEnd - row));
        const uint32_t slot = tileIdx & 1U;
        const event_t evIn = slot ? EVENT_ID1 : EVENT_ID0;
        const event_t evOut = slot ? EVENT_ID3 : EVENT_ID2;

        if (row + batch < rEnd) {
            const uint32_t nxtSlot = slot ^ 1U;
            if (tileIdx >= 1U) {
                wait_flag(PIPE_V, PIPE_MTE2, nxtSlot ? EVENT_ID1 : EVENT_ID0);
            }
            const uint32_t nxtN = static_cast<uint32_t>(MinU64(batch, rEnd - (row + batch)));
            ReadNarrowStage(ub, kRawStageSlot, inputCount, batch, wArr, gmPtrs, l2Bypass,
                            row + batch, nxtN, nxtSlot);
        }

        wait_flag(PIPE_MTE2, PIPE_V, evIn);
        if (tileIdx >= 2U) {
            wait_flag(PIPE_MTE3, PIPE_V, evOut);
        }

        __ubuf__ int8_t* rawStage = reinterpret_cast<__ubuf__ int8_t*>(ub + slot * kRawStageSlot);
        __ubuf__ int8_t* rawPack  = reinterpret_cast<__ubuf__ int8_t*>(ub + kRawPackOff + slot * kRawPackSlot);
        const uint32_t repsPack = (n * rowElems + 127U) >> 7;

        vconv_s82f16(halfStage, rawStage, static_cast<uint8_t>(repsStage), 1, 1, 8, 4);
        set_flag(PIPE_V, PIPE_MTE2, evIn);
        pipe_barrier(PIPE_V);
        VGather2B(halfPackU16, idxU32, halfStageAddr, n * rowElems);
        pipe_barrier(PIPE_V);
        vconv_f162s8r(rawPack, halfPack, static_cast<uint8_t>(repsPack), 1, 1, 4, 8);
        set_flag(PIPE_V, PIPE_MTE3, evOut);
        wait_flag(PIPE_V, PIPE_MTE3, evOut);
        Store1D(outGm + row * static_cast<uint64_t>(outRowBytes),
                reinterpret_cast<__ubuf__ const uint8_t*>(rawPack), n * outRowBytes);
        set_flag(PIPE_MTE3, PIPE_V, evOut);
    }

    const uint32_t usedSlots = tileIdx < 2U ? tileIdx : 2U;
    for (uint32_t s = 0U; s < usedSlots; ++s) {
        wait_flag(PIPE_V, PIPE_MTE2, s ? EVENT_ID1 : EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_V, s ? EVENT_ID3 : EVENT_ID2);
    }
}

// ============================================================================
// schMode 5: RowsPingPong — General 2-Slot Raw Ping-Pong Multi-Row Fallback
// ============================================================================
__aicore__ inline void RunRowsPingPong(GM_ADDR inputs, GM_ADDR output, GM_ADDR tiling) {
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(const_cast<__gm__ uint8_t*>(
                   reinterpret_cast<__gm__ const uint8_t*>(tiling))), 0);
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(const_cast<__gm__ uint8_t*>(
                   reinterpret_cast<__gm__ const uint8_t*>(inputs))), 0);

    auto const* h = reinterpret_cast<__gm__ const ConcatDHeader*>(tiling);
    auto const* extW = reinterpret_cast<__gm__ const uint32_t*>(
        reinterpret_cast<__gm__ const uint8_t*>(tiling) + sizeof(ConcatDHeader));
    auto const* gmPtrs = InputPtrTable(inputs);

    const uint32_t meta0 = h->meta0;
    const uint32_t flags = CONCAT_D_UNPACK_FLAGS(meta0);
    const bool useExt64 = (flags & CONCAT_D_FLAG_USE_EXT64) != 0U;
    const bool useCached = (flags & CONCAT_D_FLAG_HAS_CACHED) != 0U;
    const bool l2Bypass = (flags & CONCAT_D_FLAG_L2_BYPASS) != 0U;
    const uint32_t inputCount = useExt64 ? h->fullInputCount : CONCAT_D_UNPACK_NIN(meta0);
    const uint32_t cores = useExt64 ? h->fullCores : CONCAT_D_UNPACK_CORES(meta0);
    const uint32_t rowAlign = CONCAT_D_UNPACK_ROWALIGN(meta0);
    const uint64_t outerCount = useExt64 ? h->outerCount64 : static_cast<uint64_t>(h->outerCount32);
    const uint64_t outRowBytes = useExt64 ? h->outputRowBytes64 : static_cast<uint64_t>(h->outputRowBytes32);
    const uint32_t slotBytes = h->tileBytes;

    const uint64_t core = static_cast<uint64_t>(GetBlockIdx());
    if (core >= cores) return;

    PreloadColdMetaL1(tiling, gmPtrs, inputCount, useCached);

    const uint64_t totalUnits = (outerCount + rowAlign - 1ULL) / rowAlign;
    const uint64_t baseU = totalUnits / cores;
    const uint64_t extraU = totalUnits % cores;
    const uint64_t uBegin = core * baseU + MinU64(core, extraU);
    const uint64_t uCount = baseU + (core < extraU ? 1ULL : 0ULL);
    const uint64_t rBegin = uBegin * rowAlign;
    if (rBegin >= outerCount || uCount == 0ULL) return;
    const uint64_t rEnd = MinU64(outerCount, (uBegin + uCount) * rowAlign);

    __ubuf__ uint8_t* ub = reinterpret_cast<__ubuf__ uint8_t*>(get_imm(0));

    // sub == 1U: Ping-Pong Row-Seam-OR for wide unaligned multi-row (eliminates strided Store2D GM RMW!)
    if (CONCAT_D_UNPACK_SUBMODE(meta0) == 1U) {
        constexpr uint32_t kOutSlot  = 40960U;  // 40 KiB x 2 = 80 KiB (0..81920)
        constexpr uint32_t kSeamOff  = 81920U;  // 8 KiB x 2 = 16 KiB (81920..98304 <= 102400)
        constexpr uint32_t kSeamSlot = 8192U;
        const uint32_t batch = h->param0;
        const uint32_t outRow32 = static_cast<uint32_t>(outRowBytes);
        __gm__ const uint32_t* wArr = (inputCount <= CONCAT_D_HEADER_WIDTHS) ? h->cachedWidths : extW;
        __gm__ uint8_t* outGm = reinterpret_cast<__gm__ uint8_t*>(output);
        uint16_t seamBlk[CONCAT_D_MAX_CACHED_INPUTS];

        set_mov_pad_val(static_cast<uint64_t>(0));
        uint32_t tileIdx = 0U;
        for (uint64_t row = rBegin; row < rEnd; row += batch, ++tileIdx) {
            const uint32_t n = static_cast<uint32_t>(MinU64(batch, rEnd - row));
            const uint32_t slot = tileIdx & 1U;
            const event_t ev = slot ? EVENT_ID1 : EVENT_ID0;
            if (tileIdx >= 2U) {
                wait_flag(PIPE_MTE3, PIPE_MTE2, ev);
            }
            __ubuf__ uint8_t* outSlot = ub + slot * kOutSlot;
            __ubuf__ uint8_t* seamSlot = ub + kSeamOff + slot * kSeamSlot;
            uint32_t dstOff = 0U;
            uint32_t seamCnt = 0U;
            for (uint32_t r = 0U; r < n; ++r) {
                const uint64_t curRow = row + r;
                for (uint32_t i = 0U; i < inputCount; ++i) {
                    const uint32_t w = wArr[i];
                    if (w == 0U) continue;
                    auto const* src = MaybeL2Bypass(
                        reinterpret_cast<__gm__ const uint8_t*>(gmPtrs[i]) + curRow * static_cast<uint64_t>(w),
                        l2Bypass);
                    SeamOrAppendPiece(outSlot, seamSlot, seamBlk, seamCnt, dstOff, src, w);
                }
            }
            if (seamCnt == 0U) {
                set_flag(PIPE_MTE2, PIPE_MTE3, ev);
                wait_flag(PIPE_MTE2, PIPE_MTE3, ev);
            } else {
                set_flag(PIPE_MTE2, PIPE_V, ev);
                wait_flag(PIPE_MTE2, PIPE_V, ev);
                set_mask_norm();
                set_vector_mask(0ULL, 0xFFFFULL);
                uint32_t prevBlk = 0xFFFFFFFFU;
                for (uint32_t k = 0U; k < seamCnt; ++k) {
                    const uint32_t blk = static_cast<uint32_t>(seamBlk[k]);
                    if (blk == prevBlk) {
                        pipe_barrier(PIPE_V);
                    }
                    __ubuf__ uint16_t* dst16 = reinterpret_cast<__ubuf__ uint16_t*>(outSlot + (blk << 5));
                    __ubuf__ uint16_t* src16 = reinterpret_cast<__ubuf__ uint16_t*>(seamSlot + (k << 5));
                    vor(dst16, dst16, src16, 1, 1, 1, 1, 8, 8, 8);
                    prevBlk = blk;
                }
                set_vector_mask(~0ULL, ~0ULL);
                set_flag(PIPE_V, PIPE_MTE3, ev);
                wait_flag(PIPE_V, PIPE_MTE3, ev);
            }
            Store1D(outGm + row * outRowBytes, outSlot, n * outRow32);
            set_flag(PIPE_MTE3, PIPE_MTE2, ev);
        }
        if (tileIdx >= 1U) wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        if (tileIdx >= 2U) wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
        return;
    }

    RawPingPongCopier copier(ub, reinterpret_cast<__gm__ uint8_t*>(output), slotBytes, l2Bypass);

    ListTensorDesc listDesc;
    if (!useCached) {
        listDesc.Init(reinterpret_cast<__gm__ void*>(inputs));
    }

    uint64_t prefix = 0ULL;
    for (uint32_t i = 0U; i < inputCount; ++i) {
        uint64_t w = 0ULL;
        __gm__ const uint8_t* srcPtr = nullptr;
        GetWidthAndPtr(useCached, h, extW, gmPtrs, listDesc, i, w, srcPtr);
        if (w == 0ULL) continue;
        const uint32_t w32 = static_cast<uint32_t>(w);
        const uint32_t padded = Align32U32(w32);
        const uint64_t batch = MinU64(slotBytes / padded, 4095ULL);
        const uint32_t dstGap = static_cast<uint32_t>(outRowBytes - w);
        for (uint64_t row = rBegin; row < rEnd; ) {
            const uint16_t cnt = static_cast<uint16_t>(MinU64(batch, rEnd - row));
            copier.Copy2D(srcPtr + row * w, row * outRowBytes + prefix, cnt, w32, dstGap);
            row += cnt;
        }
        prefix += w;
    }
    copier.Finish();
}

// ============================================================================
// schMode 0: SpecialFast — Empty (0) / SingleActiveInput (1) / HighFaninTinyFlat Seam-OR (2)
// ============================================================================
__aicore__ inline void RunSpecialFast(GM_ADDR inputs, GM_ADDR output, GM_ADDR tiling) {
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(const_cast<__gm__ uint8_t*>(
                   reinterpret_cast<__gm__ const uint8_t*>(tiling))), 0);
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(const_cast<__gm__ uint8_t*>(
                   reinterpret_cast<__gm__ const uint8_t*>(inputs))), 0);

    auto const* h = reinterpret_cast<__gm__ const ConcatDHeader*>(tiling);
    const uint32_t meta0 = h->meta0;
    const uint32_t sub = CONCAT_D_UNPACK_SUBMODE(meta0);
    const uint32_t flags = CONCAT_D_UNPACK_FLAGS(meta0);
    const bool useExt64 = (flags & CONCAT_D_FLAG_USE_EXT64) != 0U;
    const uint64_t totalBytes = useExt64 ? h->totalBytes64 : static_cast<uint64_t>(h->totalBytes32);
    if (sub == 0U || totalBytes == 0ULL) return;

    __ubuf__ uint8_t* ub = reinterpret_cast<__ubuf__ uint8_t*>(get_imm(0));

    if (sub == 1U) {
        const uint32_t cores = useExt64 ? h->fullCores : CONCAT_D_UNPACK_CORES(meta0);
        const uint32_t slotBytes = h->tileBytes;
        const uint32_t activeIdx = h->param1;
        auto const* gmPtrs = InputPtrTable(inputs);

        // Ultra-lean 1-shot fast path: zero RawPingPongCopier, zero 64-bit division!
        if (cores == 1U && totalBytes <= slotBytes) {
            auto const* srcPtr = reinterpret_cast<__gm__ const uint8_t*>(gmPtrs[activeIdx]);
            const uint32_t len32 = static_cast<uint32_t>(totalBytes);
            Load1D(ub, srcPtr, len32);
            set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
            Store1D(reinterpret_cast<__gm__ uint8_t*>(output), ub, len32);
            return;
        }

        const uint64_t core = static_cast<uint64_t>(GetBlockIdx());
        if (core >= cores) return;

        const uint64_t quantum = h->param0;
        const bool l2Bypass = (flags & CONCAT_D_FLAG_L2_BYPASS) != 0U;
        auto const* srcPtr = reinterpret_cast<__gm__ const uint8_t*>(gmPtrs[activeIdx]);

        const uint64_t totalUnits = (totalBytes + quantum - 1ULL) / quantum;
        const uint64_t baseU = totalUnits / cores;
        const uint64_t extraU = totalUnits % cores;
        const uint64_t uBegin = core * baseU + MinU64(core, extraU);
        const uint64_t uCount = baseU + (core < extraU ? 1ULL : 0ULL);
        const uint64_t start = uBegin * quantum;
        if (start >= totalBytes || uCount == 0ULL) return;
        const uint64_t stop = MinU64(totalBytes, (uBegin + uCount) * quantum);

        RawPingPongCopier copier(ub, reinterpret_cast<__gm__ uint8_t*>(output), slotBytes, l2Bypass);
        copier.Copy1D(srcPtr + start, start, stop - start);
        copier.Finish();
        return;
    }

    // sub == 2: HighFaninTinyFlat — Vectorized Seam-OR (replaces scalar byte loop!)
    // outUb: [0..65536), seamUb: [65536..73728), seamBlk: [73728..74240)
    auto const* extW = reinterpret_cast<__gm__ const uint32_t*>(
        reinterpret_cast<__gm__ const uint8_t*>(tiling) + sizeof(ConcatDHeader));
    auto const* gmPtrs = InputPtrTable(inputs);

    const uint32_t inputCount = CONCAT_D_UNPACK_NIN(meta0);
    const uint32_t cores = CONCAT_D_UNPACK_CORES(meta0);
    const uint64_t core = static_cast<uint64_t>(GetBlockIdx());
    if (core >= cores) return;

    PreloadColdMetaL1(tiling, gmPtrs, inputCount, true);

    const uint64_t totalUnits = (totalBytes + 31ULL) >> 5;
    const uint64_t baseU = totalUnits / cores;
    const uint64_t extraU = totalUnits % cores;
    const uint64_t uBegin = core * baseU + MinU64(core, extraU);
    const uint64_t uCount = baseU + (core < extraU ? 1ULL : 0ULL);
    const uint64_t b0 = uBegin << 5;
    if (b0 >= totalBytes || uCount == 0ULL) return;
    const uint64_t b1 = MinU64(totalBytes, (uBegin + uCount) << 5);
    const uint32_t outLen = static_cast<uint32_t>(b1 - b0);

    __gm__ const uint32_t* wArr = (inputCount <= CONCAT_D_HEADER_WIDTHS) ? h->cachedWidths : extW;
    __ubuf__ uint8_t* seamUb = ub + 65536U;
    uint16_t seamBlk[CONCAT_D_MAX_CACHED_INPUTS]; // L1D!

    set_mov_pad_val(static_cast<uint64_t>(0));
    uint32_t dstOff = 0U;
    uint32_t seamCnt = 0U;
    uint64_t prefix = 0ULL;
    for (uint32_t i = 0U; i < inputCount; ++i) {
        const uint32_t w = wArr[i];
        const uint64_t nextPref = prefix + w;
        if (w > 0U && nextPref > b0 && prefix < b1) {
            const uint64_t ovL = prefix > b0 ? prefix : b0;
            const uint64_t ovR = nextPref < b1 ? nextPref : b1;
            const uint32_t cnt = static_cast<uint32_t>(ovR - ovL);
            auto const* src = reinterpret_cast<__gm__ const uint8_t*>(gmPtrs[i]) + (ovL - prefix);
            SeamOrAppendPiece(ub, seamUb, seamBlk, seamCnt, dstOff, src, cnt);
        }
        prefix = nextPref;
        if (prefix >= b1) break;
    }
    SeamOrMergeAndStore(reinterpret_cast<__gm__ uint8_t*>(output) + b0, ub, seamUb, seamBlk, seamCnt, outLen);
}

} // namespace NsConcatD

#endif
