/*




















*/
#ifndef CONCAT_D_H_
#define CONCAT_D_H_

#include "kernel_operator.h"
#include "kernel_operator_list_tensor_intf.h"

#include "concat_d_tiling_data.h"
#include "concat_d_tiling_key.h"

namespace NsConcatD
{
using namespace AscendC;

//
constexpr int32_t CONCATD_BUFFER_NUM = 3;
//
constexpr int64_t CONCATD_ALIGN_BYTES = 32;
//
constexpr int64_t CONCATD_INT64_MAX = 9223372036854775807LL;

//
static_assert(sizeof(ConcatDTilingData) == 656, "iface-v1 ConcatDTilingData must be 128 bytes");
static_assert(CONCATD_MAX_RANK == 8, "CONCATD_MAX_RANK must be 8");

//
//
//
//
//
//
//
//
//
//
//
#ifndef CONCATD_FASTPATH_ENABLE
#define CONCATD_FASTPATH_ENABLE 1
#endif
#ifndef CONCATD_FASTPATH_TRACE
#define CONCATD_FASTPATH_TRACE 0
#endif
#ifndef CONCATD_FAST_BATCH_MAX_ROWS
#define CONCATD_FAST_BATCH_MAX_ROWS 16
#endif
//
//
constexpr int32_t CONCATD_FAST_MAX_BLOCK_COUNT = 4095;
constexpr int64_t CONCATD_FAST_MAX_BLOCK_LEN = 2097151;   //
//
constexpr int64_t CONCATD_FAST_MAX_UINT32 = 4294967295LL;
//
//
//
//
constexpr int32_t CONCATD_FAST_DESIGN_MAX_ROWS = 128;
//
constexpr int64_t CONCATD_FAST_GATE_RUN_BYTES = 128;
constexpr int32_t CONCATD_FAST_ADAPTIVE_MAX_ROWS = 128;

//
//
constexpr int32_t CONCATD_FAST_MAX_INPUTS = 8;

//
//
//
//
//
//
//
//
//
//
//
constexpr int32_t CONCATD_ASM_MAX_INPUTS = 8;
constexpr int32_t CONCATD_ASM_MAX_BATCH_ROWS = 16;
//
//
//
//
constexpr int64_t CONCATD_ASM_MAX_RUN_BYTES = 4 * CONCATD_ALIGN_BYTES;
//
static_assert(CONCATD_FAST_BATCH_MAX_ROWS <= CONCATD_FAST_MAX_BLOCK_COUNT,
              "CONCATD_FAST_BATCH_MAX_ROWS must not exceed DataCopyPad blockCount limit (4095)");
static_assert(CONCATD_FAST_BATCH_MAX_ROWS <= CONCATD_FAST_DESIGN_MAX_ROWS,
              "CONCATD_FAST_BATCH_MAX_ROWS must not exceed the 2D strided design cap (128)");
static_assert(CONCATD_FAST_ADAPTIVE_MAX_ROWS <= CONCATD_FAST_DESIGN_MAX_ROWS,
              "CONCATD_FAST_ADAPTIVE_MAX_ROWS must not exceed the 2D strided design cap (128)");
static_assert(CONCATD_FAST_ADAPTIVE_MAX_ROWS <= CONCATD_FAST_MAX_BLOCK_COUNT,
              "CONCATD_FAST_ADAPTIVE_MAX_ROWS must not exceed DataCopyPad blockCount limit (4095)");

//
//
constexpr uint32_t CONCATD_FP_SUB_NONE = 0;             //
constexpr uint32_t CONCATD_FP_SUB_UB_CAPACITY = 1;      //
constexpr uint32_t CONCATD_FP_SUB_RUNBYTES_LIMIT = 2;   //
constexpr uint32_t CONCATD_FP_SUB_DSTSTRIDE_LIMIT = 3;   //
constexpr uint32_t CONCATD_FP_SUB_RUNBYTES_INVALID = 4;  //
constexpr uint32_t CONCATD_FP_SUB_BLOCK_COUNT_OVER = 5;  //
constexpr uint32_t CONCATD_FP_SUB_BATCH_BYTES_LIMIT = 6;//

//
//
#define CONCATD_KLOG(...) \
    do                    \
    {                     \
    } while (0)

__aicore__ inline int64_t CDMax(int64_t a, int64_t b)
{
    return a > b ? a : b;
}

__aicore__ inline int64_t CDMin(int64_t a, int64_t b)
{
    return a < b ? a : b;
}

//
//
__aicore__ inline bool CDIsAligned32(uint64_t addr)
{
    return (addr & static_cast<uint64_t>(CONCATD_ALIGN_BYTES - 1)) == 0ULL;
}

/*






















*/
__aicore__ inline int32_t ConcatDListCountGuard(uint64_t dataPtrOffset, uint32_t dim, int64_t inputNum,
                                               int64_t* realNum)
{
    const uint64_t descWords = (dim == 0U) ? 2ULL : (static_cast<uint64_t>(dim) + 1ULL);
    const uint64_t descBytes = descWords * 8ULL;
    *realNum = -1;
    if (dataPtrOffset < 8ULL) {
        return (dim == 0U) ? 1 : 0;
    }
    if (((dataPtrOffset - 8ULL) % descBytes) != 0ULL) {
        return (dim == 0U) ? 1 : 0;
    }
    *realNum = static_cast<int64_t>((dataPtrOffset - 8ULL) / descBytes);
    if (dim == 0U) {
        return 1;  //
    }
    return (*realNum == inputNum) ? 1 : 0;
}

/*



*/
template <uint32_t schMode, typename T, bool planMode, bool inputMode, bool groupMode, bool stripeMode, bool capacityMode, bool inputCapacityMode, bool vectorReorderMode = false, bool flatPrefixMode = false, bool uniformFlatMode = false, bool smallGroupedMode = false, bool shortPlanMode = false, bool broadFlatMode = false>
class ConcatDImpl
{
public:
    static_assert(!inputCapacityMode || capacityMode, "input capacity requires capacity scheduling");
    static_assert(!vectorReorderMode || (capacityMode && !inputCapacityMode),
                  "vector reorder requires its own capacity contract");
    static constexpr int32_t kPayloadSlots = vectorReorderMode ? 4 :
        (inputCapacityMode ? 2 : CONCATD_BUFFER_NUM);
    __aicore__ inline void Init(GM_ADDR inputValues, GM_ADDR outputData, const ConcatDBaseTilingData* tiling, const int64_t* planPrefix = nullptr)
    {
        tiling_ = tiling;
        planPrefix_ = planPrefix;
        elemBytes_ = tiling->elemBytes;
        tileElems_ = tiling->tileElems;
        outputBase_ = reinterpret_cast<__gm__ uint8_t*>(outputData);
        inputList_ = ListTensorDesc(reinterpret_cast<__gm__ void*>(inputValues));
        //
        listRaw_ = reinterpret_cast<__gm__ uint64_t*>(inputValues);
#ifdef CONCATD_EVIDENCE_DUMP
        //
        sizeBeforeShapeAddr_ = inputList_.GetSize();
#endif
        desc_.SetShapeAddr(shapeBuf_);

        //
        //
        //
        {
            __gm__ uint64_t* listHeader = reinterpret_cast<__gm__ uint64_t*>(inputValues);
            dataPtrOffset_ = listHeader[0];
            const uint64_t dimWord = listHeader[1];
            listDim_ = static_cast<uint32_t>(dimWord & 0xFFFFFFFFULL);
            //
            //
            //
            //
            //
            //
            //
            //
            //
            //
            //
            //
            //
            //
            if (listDim_ <= 1U) {
                //
                //
                if constexpr (!uniformFlatMode) ParseRawList();
            }
            int64_t guardInputNum = static_cast<int64_t>(tiling->inputNum);
#ifdef CONCATD_FAULT_GUARD
            //
            //
            guardInputNum += 1;
#endif
            int64_t realNum = -1;
            if (listDim_ == 0U && listModel_ != 0) {
                //
                realNum = static_cast<int64_t>(listTensorCount_);
                guardOk_ = true;
            } else {
                guardOk_ = (ConcatDListCountGuard(dataPtrOffset_, listDim_, guardInputNum, &realNum) != 0);
                if constexpr (!planMode && schMode == CONCATD_TPL_SCH_MODE_BYTE) {
                    //
                    //
                    //
                    //
                    //
                    if (!guardOk_ && listDim_ == 1U && listModel_ != 0 &&
                        listHasZeroDim_ && listTensorCount_ == guardInputNum) {
                        realNum = static_cast<int64_t>(listTensorCount_);
                        guardOk_ = true;
                    }
                }
            }
            listRealNum_ = realNum;
            guardExpectedNum_ = guardInputNum;
        }

        //
        initOk_ = false;
        if (elemBytes_ != 1 && elemBytes_ != 2 && elemBytes_ != 4 && elemBytes_ != 8) {
            return;
        }
        if (tileElems_ < 1) {
            return;
        }
        if (tileElems_ > (CONCATD_INT64_MAX / elemBytes_)) {
            return;
        }
        const int64_t tileBytes = tileElems_ * elemBytes_;
        if (tileBytes > 0xFFFFFFFFLL) {
            return;
        }
        if constexpr (!vectorReorderMode) {
            pipe_.InitBuffer(copyQueue_, kPayloadSlots, static_cast<uint32_t>(tileBytes));
        }
        initOk_ = true;
        if constexpr (planMode) {
            //
            //
            //
            bool cacheList = !inputMode || groupMode;
            if constexpr (groupMode) {
                if constexpr (stripeMode) {
                    //
                    cacheList = true;
                } else {
                //
                const int64_t launched = static_cast<int64_t>(GetBlockNum());
                const int64_t index = static_cast<int64_t>(GetBlockIdx());
                const int64_t actual = CDMin(launched, tiling_->usedCoreNum);
                const int64_t inputNum = tiling_->inputNum;
                const int64_t rows = tiling_->outer;
                const int64_t rowElems = tiling_->outputRowElems;
                //
                if (launched > 0 && tiling_->usedCoreNum > 0 &&
                    launched <= tiling_->usedCoreNum && index >= 0 && index < actual &&
                    inputNum >= 16 && inputNum <= 64 &&
                    (tiling_->flags & CONCATD_FLAG_ALIGNED_RUNS) != 0 &&
                    CDIsAligned32(reinterpret_cast<uint64_t>(outputBase_)) &&
                    rows >= 2 && rows <= CONCATD_JOINT_GROUP_MAX_ROWS && rowElems > 0 &&
                    rowElems <= CONCATD_FAST_MAX_UINT32 / elemBytes_ &&
                    rowElems * elemBytes_ % CONCATD_ALIGN_BYTES == 0 &&
                    rowElems <= CONCATD_INT64_MAX / rows &&
                    rowElems * rows == tiling_->totalElems) {
                    const int64_t groupCount = (inputNum + CONCATD_JOINT_GROUP_INPUTS - 1) /
                                              CONCATD_JOINT_GROUP_INPUTS;
                    //
                    cacheList = index < groupCount && groupCount - index > actual;
                }
            
                }
            }
            if (cacheList) {
                InitPlanListCache(tileBytes);
            }
        } else {
            //
            //
            //
            if (tiling_->inputNum > 64 && tiling_->inputNum <= 128 &&
                tiling_->rank >= 2 && tiling_->rank <= CONCATD_MAX_RANK &&
                listDim_ == static_cast<uint32_t>(tiling_->rank) &&
                tiling_->outer >= 2 && tiling_->outer <= 128 &&
                tiling_->totalBytes > 0 &&
                tiling_->totalBytes <= (sizeof(T) == 4 ? 256 * 1024 : 1024 * 1024) &&
                (tiling_->flags & CONCATD_FLAG_ALIGNED_RUNS) != 0 &&
                CDIsAligned32(reinterpret_cast<uint64_t>(outputBase_))) {
                InitPlanListCache<128, 12288>(tileBytes);
            }
        }
    }

    __aicore__ inline void Process()
    {
        if (!initOk_) {
            return;
        }
        //
        //
        if (tiling_->ifaceVersion != CONCATD_IFACE_VERSION) {
            CONCATD_KLOG("[concat_d] K-1 ifaceVersion mismatch: %d\n", static_cast<int32_t>(tiling_->ifaceVersion));
            return;
        }
        //
#ifdef CONCATD_EVIDENCE_DUMP
        if (GetBlockIdx() == 0) {
            CONCATD_KLOG("[concat_d] EVIDENCE GUARD n_real=%d inputNum=%d expected=%d dataPtrOffsetLo=%u dim=%u guardOk=%d\n",
                         static_cast<int32_t>(listRealNum_), static_cast<int32_t>(tiling_->inputNum),
                         static_cast<int32_t>(guardExpectedNum_),
                         static_cast<uint32_t>(dataPtrOffset_ & 0xFFFFFFFFULL), static_cast<uint32_t>(listDim_),
                         static_cast<int32_t>(guardOk_ ? 1 : 0));
            CONCATD_KLOG("[concat_d] EVIDENCE LIST model=%d tensors=%d hasZero=%d ptrWords=%u\n",
                         static_cast<int32_t>(listModel_), static_cast<int32_t>(listTensorCount_),
                         static_cast<int32_t>(listHasZeroDim_ ? 1 : 0),
                         static_cast<uint32_t>(listPtrWords_ & 0xFFFFFFFFULL));
        }
#endif
        if (!guardOk_) {
            CONCATD_KLOG("[concat_d] GUARD BLOCK: list n_real=%d != expected inputNum=%d (tiling inputNum=%d, dataPtrOffsetLo=%u dim=%u)\n",
                         static_cast<int32_t>(listRealNum_), static_cast<int32_t>(guardExpectedNum_),
                         static_cast<int32_t>(tiling_->inputNum),
                         static_cast<uint32_t>(dataPtrOffset_ & 0xFFFFFFFFULL), static_cast<uint32_t>(listDim_));
            return;
        }
        //
        if ((tiling_->flags & CONCATD_FLAG_EMPTY_OUTPUT) != 0) {
            return;
        }
        //
        if (elemBytes_ != 1 && elemBytes_ != 2 && elemBytes_ != 4 && elemBytes_ != 8) {
            CONCATD_KLOG("[concat_d] K-2 elemBytes invalid\n");
            return;
        }
        //
        constexpr int64_t allowedFlags = CONCATD_FLAG_EMPTY_OUTPUT | CONCATD_FLAG_ALIGNED_RUNS |
            (inputCapacityMode ? CONCATD_FLAG_INPUT_CAPACITY : 0) |
            (vectorReorderMode ? CONCATD_FLAG_VECTOR_REORDER : 0) |
            (!planMode ? (CONCATD_FLAG_GENERIC_PREFIX |
                         CONCATD_FLAG_GENERIC_GROUP_CERT |
                         CONCATD_FLAG_GENERIC_GROUP16) : 0);
        if ((tiling_->flags & ~allowedFlags) != 0) {
            CONCATD_KLOG("[concat_d] K-3 unknown flags: %d\n", static_cast<int32_t>(tiling_->flags));
            return;
        }
        //
        alignedRuns_ = (tiling_->flags & CONCATD_FLAG_ALIGNED_RUNS) != 0;
        //
        const int64_t rank = tiling_->rank;
        if (rank < 1 || rank > CONCATD_MAX_RANK) {
            CONCATD_KLOG("[concat_d] K-5 rank invalid: %d\n", static_cast<int32_t>(rank));
            return;
        }
        //
        const int64_t concatDim = tiling_->concatDim;
        if (concatDim < 0 || concatDim >= rank) {
            CONCATD_KLOG("[concat_d] K-6 concatDim invalid: %d\n", static_cast<int32_t>(concatDim));
            return;
        }
        //
        if (tiling_->outer < 1 || tiling_->inner < 1 || tiling_->outputRowElems < 1) {
            CONCATD_KLOG("[concat_d] K-7 geometry invalid\n");
            return;
        }
        //
        //
        const bool rawPath = (listModel_ != 0) && (listDim_ == 0U || listHasZeroDim_);
        maxRunBytes_ = CONCATD_FAST_GATE_RUN_BYTES + 1;  //
        if constexpr (!uniformFlatMode && !smallGroupedMode) {
        if (alignedRuns_ && tiling_->inputNum <= CONCATD_FAST_MAX_INPUTS &&
            tiling_->outer >= 2 && !rawPath) {
            int64_t maxRb = 0;
            bool ok = true;
            for (int32_t idx = 0; idx < tiling_->inputNum; ++idx) {
                inputList_.GetDesc(desc_, static_cast<uint32_t>(idx));
                const int64_t axisLen = desc_.GetShape(static_cast<uint32_t>(concatDim));
                if (axisLen < 0) {
                    ok = false;
                    break;
                }
                const int64_t rb = axisLen * tiling_->inner * elemBytes_;
                if (rb > maxRb) {
                    maxRb = rb;
                }
            }
            if (ok) {
                maxRunBytes_ = maxRb;
            }
        }
        }
        //
        if (tiling_->workspaceBytes != 0) {
            CONCATD_KLOG("[concat_d] K-8 workspaceBytes must be 0\n");
            return;
        }
        //
#ifdef CONCATD_EVIDENCE_DUMP
        //
        if (GetBlockIdx() == 0) {
            CONCATD_KLOG("[concat_d] EVIDENCE n_in_tiling=%d getsize_before_shapeaddr=%d getsize_after=%d\n",
                         static_cast<int32_t>(tiling_->inputNum), static_cast<int32_t>(sizeBeforeShapeAddr_),
                         static_cast<int32_t>(inputList_.GetSize()));
            GlobalTensor<uint64_t> rawList;
            rawList.SetGlobalBuffer(listRaw_, 8);
            for (uint32_t w = 0; w < 8; ++w) {
                const uint64_t v = rawList.GetValue(w);
                CONCATD_KLOG("[concat_d] EVIDENCE raw[%u]=%u:%u\n", w, static_cast<uint32_t>(v >> 32),
                             static_cast<uint32_t>(v & 0xFFFFFFFFULL));
            }
        }
#endif
        //
        //
        //
        //
        //
        const int32_t listSize = inputList_.GetSize();
        const int32_t inputNum = static_cast<int32_t>(tiling_->inputNum);
        if (inputNum < 1) {
            CONCATD_KLOG("[concat_d] K-9 invalid inputNum: %d\n", inputNum);
            return;
        }
        //
        //
        if (listSize != inputNum && GetBlockIdx() == 0) {
            CONCATD_KLOG("[concat_d] K-9 note: listSize=%d != inputNum=%d (GetSize 非张量个数，按 tiling 枚举)\n",
                         listSize, inputNum);
        }
        //
        blockNum_ = static_cast<int64_t>(GetBlockNum());
        blockIdx_ = static_cast<int64_t>(GetBlockIdx());
        if (blockNum_ > tiling_->usedCoreNum) {
            CONCATD_KLOG("[concat_d] K-10 blockNum > usedCoreNum\n");
            return;
        }
        if (tiling_->usedCoreNum < 1) {
            return;
        }

        //
        const int64_t alignElems = CONCATD_ALIGN_BYTES / elemBytes_;
        const int64_t totalBytes = tiling_->totalBytes;
        const int64_t totalBlocks = (totalBytes + (CONCATD_ALIGN_BYTES - 1)) / CONCATD_ALIGN_BYTES;
        //
        int64_t coreCount = tiling_->usedCoreNum;
        if (coreCount > blockNum_) {
            coreCount = blockNum_;
        }
        if (coreCount < 1) {
            return;
        }
        //
        //
        if (!CDIsAligned32(reinterpret_cast<uint64_t>(outputBase_))) {
            if (blockIdx_ != 0) {
                return;
            }
            coreCount = 1;
        }
        const int64_t base = totalBlocks / coreCount;
        const int64_t rem = totalBlocks % coreCount;
        const int64_t startBlock = blockIdx_ * base + (blockIdx_ < rem ? blockIdx_ : rem);
        const int64_t blockCount = base + (blockIdx_ < rem ? 1 : 0);
        const int64_t endBlock = startBlock + blockCount;
        startElem_ = startBlock * alignElems;
        endElem_ = CDMin(endBlock * alignElems, tiling_->totalElems);
        if (startElem_ >= endElem_) {
            //
            return;
        }

        if constexpr (smallGroupedMode) {
            if (TrySmallGrouped(inputNum, concatDim, coreCount)) return;
        }
        if constexpr (uniformFlatMode) {
            ProcessUniformFlat(inputNum, concatDim);
            return;
        }
        if constexpr (planMode) {
            if (planPrefix_ != nullptr && inputNum > 8 && inputNum <= 64 &&
                listDim_ == static_cast<uint32_t>(rank) && !rawPath) {
                ProcessPlan(inputNum, concatDim);
            }
        } else {

        //
        const int64_t outer = tiling_->outer;
        const int64_t inner = tiling_->inner;
        const int64_t outputRowElems = tiling_->outputRowElems;
        rowElems_ = outputRowElems;  //
        if constexpr (flatPrefixMode) {
            //
            if (outer == 1 && planPrefix_ != nullptr &&
                inputNum > (broadFlatMode ? 0 : 64) && inputNum <= 128 &&
                (tiling_->flags & CONCATD_FLAG_GENERIC_PREFIX) != 0 &&
                listDim_ == static_cast<uint32_t>(rank) && !rawPath) {
                ProcessPlan(inputNum, concatDim);
            }
            return;
        }
        if (TryGenericInputRows(inputNum, concatDim)) {
            return;
        }
        int64_t prefix = 0;  //
        //
        //
        //
        //
        uint64_t rawOff = 1ULL;
        for (int32_t idx = 0; idx < inputNum; ++idx) {
            int64_t effRank = rank;
            if (rawPath) {
                //
                uint64_t d = 0ULL;
                bool have = (rawOff < listPtrWords_);
                if (have) {
                    d = listRaw_[rawOff] & 0xFFFFFFFFULL;
                    if (d > static_cast<uint64_t>(CONCATD_MAX_RANK)) {
                        have = false;
                    }
                }
                if (!have) {
                    shapeBuf_[0] = 1ULL;  //
                    effRank = 1;
                } else if (d == 0ULL) {
                    shapeBuf_[0] = 1ULL;  //
                    effRank = 1;
                    rawOff += (listModel_ == 1) ? 1ULL : 2ULL;
                } else {
                    for (uint64_t k = 0; k < d; ++k) {
                        shapeBuf_[k] = listRaw_[rawOff + 1ULL + k];
                    }
                    effRank = static_cast<int64_t>(d);
                    rawOff += 1ULL + d;
                }
            } else if (planListCached_) {
                const uint64_t descOff = 1ULL + static_cast<uint64_t>(idx) *
                    (listDim_ + 1ULL);
                if ((ReadPlanListWord(descOff) & 0xffffffffULL) !=
                    static_cast<uint64_t>(rank)) return;
                for (int64_t k = 0; k < rank; ++k) {
                    shapeBuf_[k] = ReadPlanListWord(descOff + 1ULL + k);
                }
                effRank = rank;
            } else {
                inputList_.GetDesc(desc_, static_cast<uint32_t>(idx));
                for (int64_t k = 0; k < rank; ++k) {
                    shapeBuf_[k] = desc_.GetShape(static_cast<uint32_t>(k));
                }
                effRank = rank;
            }
            //
            int64_t elems = 1;
            bool shapeBad = false;
            for (int64_t k = 0; k < effRank; ++k) {
                const int64_t dim = static_cast<int64_t>(shapeBuf_[k]);
                if (dim < 0) {
                    shapeBad = true;
                    break;
                }
                if (dim != 0 && elems > (CONCATD_INT64_MAX / dim)) {
                    shapeBad = true;
                    break;
                }
                elems = elems * dim;
            }
            if (shapeBad) {
                CONCATD_KLOG("[concat_d] K-12 invalid shape of input %d\n", idx);
                return;
            }
            //
            if (elems == 0) {
                continue;
            }
            if (concatDim < 0 || concatDim >= effRank) {
                CONCATD_KLOG("[concat_d] K-12 concat axis out of range on input %d\n", idx);
                return;
            }
            const int64_t axisLen = static_cast<int64_t>(shapeBuf_[concatDim]);
            if (axisLen < 0) {
                CONCATD_KLOG("[concat_d] K-12 invalid concat axis of input %d\n", idx);
                return;
            }
            if (axisLen != 0 && inner > (CONCATD_INT64_MAX / axisLen)) {
                CONCATD_KLOG("[concat_d] K-12 run length overflow on input %d\n", idx);
                return;
            }
            const int64_t runLen = axisLen * inner;  //
            if (runLen <= 0) {
                continue;
            }
            //
            if (outer > (CONCATD_INT64_MAX / axisLen)) {
                return;
            }
            const int64_t expect = (outer * axisLen) * inner;
            if (expect != elems) {
                CONCATD_KLOG("[concat_d] shape mismatch on input %d\n", idx);
                return;
            }

            //
            int64_t oLo = 0;
            int64_t oHi = -1;
            {
                const int64_t numLo = startElem_ - prefix - runLen;
                if (numLo >= 0) {
                    oLo = numLo / outputRowElems + 1;
                }
                const int64_t numHi = endElem_ - prefix;
                if (numHi > 0) {
                    oHi = (numHi - 1) / outputRowElems;
                }
                if (oHi > outer - 1) {
                    oHi = outer - 1;
                }
                if (oLo > oHi) {
                    prefix += runLen;
                    continue;
                }
            }

            __gm__ uint8_t* srcBase = planListCached_
                ? reinterpret_cast<__gm__ uint8_t*>(
                    ReadPlanListWord(dataPtrOffset_ / 8ULL + idx))
                : inputList_.GetDataPtr<uint8_t>(static_cast<uint32_t>(idx));
#ifdef CONCATD_EVIDENCE_DUMP
            if (GetBlockIdx() == 0) {
                CONCATD_KLOG("[concat_d] EVIDENCE input[%d] shape0=%d elems=%d axisLen=%d effRank=%d rawPath=%d srcptr=%u:%u\n", idx,
                             static_cast<int32_t>(shapeBuf_[0]), static_cast<int32_t>(elems),
                             static_cast<int32_t>(axisLen), static_cast<int32_t>(effRank),
                             static_cast<int32_t>(rawPath ? 1 : 0),
                             static_cast<uint32_t>(reinterpret_cast<uint64_t>(srcBase) >> 32),
                             static_cast<uint32_t>(reinterpret_cast<uint64_t>(srcBase) & 0xFFFFFFFFULL));
            }
#endif
            if (srcBase == nullptr) {
                CONCATD_KLOG("[concat_d] null source pointer of input %d\n", idx);
                prefix += runLen;
                continue;
            }

            if (prefix == 0 && runLen == outputRowElems) {
                //
                const int64_t segStart = CDMax(startElem_, oLo * outputRowElems);
                const int64_t segEnd = CDMin(endElem_, (oHi + 1) * outputRowElems);
                if (segStart < segEnd) {
                    CopySegment(srcBase, segStart, segStart, segEnd - segStart);
                }
            } else {
                //
                int64_t fastFirst = oLo;
                int64_t fastLast = oHi;
                bool fastDone = false;
                if (alignedRuns_) {
                    //
                    //
                    fastDone = (static_cast<int32_t>(tiling_->inputNum) <= CONCATD_FAST_MAX_INPUTS ||
                                planListCached_) &&
                               TryFastRowsBatch(idx, srcBase, oLo, oHi, prefix, runLen, fastFirst, fastLast);
                } else {
                    //
                    //
                    fastDone = TryShortRowsBatch(idx, srcBase, oLo, oHi, prefix, runLen, fastFirst, fastLast);
                }
                if (fastDone) {
                    //
                    for (int64_t o = oLo; o < fastFirst; ++o) {
                        CopyResidualRow(o, srcBase, prefix, runLen);
                    }
                    if (fastLast < oHi) {
                        for (int64_t o = fastLast + 1; o <= oHi; ++o) {
                            CopyResidualRow(o, srcBase, prefix, runLen);
                        }
                    }
                } else {
                    for (int64_t o = oLo; o <= oHi; ++o) {
                        CopyResidualRow(o, srcBase, prefix, runLen);
                    }
                }
            }
            if (!CDIsAligned32(reinterpret_cast<uint64_t>(outputBase_)) && lastWriteValid_) {
                //
                PipeBarrier<PIPE_MTE3>();
                lastWriteValid_ = false;
            }
            prefix += runLen;
        }
        }
    }

private:
    //
    //
    //
    template <int32_t maxInputs = 64, uint32_t maxCacheBytes = 8192>
    __aicore__ inline void InitPlanListCache(int64_t tileBytes)
    {
        const uint64_t listBytes = dataPtrOffset_ + 8ULL * tiling_->inputNum;
        const uint64_t cacheBytes = (listBytes + 31ULL) / 32ULL * 32ULL;
        //
        if (guardOk_ && listDim_ >= 2U && listDim_ <= CONCATD_MAX_RANK &&
            tiling_->inputNum >= 16 && tiling_->inputNum <= maxInputs &&
            cacheBytes <= static_cast<uint64_t>(tileBytes) &&
            cacheBytes <= static_cast<uint64_t>(maxCacheBytes)) {
            pipe_.InitBuffer(planListBuf_, static_cast<uint32_t>(cacheBytes));
            planList_ = planListBuf_.Get<uint64_t>();
            GlobalTensor<uint64_t> listGm;
            listGm.SetGlobalBuffer(listRaw_, static_cast<uint32_t>(listBytes / 8ULL));
            const DataCopyExtParams params{1, static_cast<uint32_t>(listBytes), 0, 0, 0};
            const DataCopyPadExtParams<uint64_t> padding{false, 0, 0, 0};
            DataCopyPad(planList_, listGm, params, padding);
            const auto eventId = pipe_.FetchEventID(HardEvent::MTE2_S);
            SetFlag<HardEvent::MTE2_S>(eventId);
            WaitFlag<HardEvent::MTE2_S>(eventId);
            planListCached_ = true;
        }
    }

    //
    //
    __aicore__ inline bool TrySmallGrouped(int32_t inputNum, int64_t concatDim,
                                          int64_t coreCount)
    {
        const int64_t rows = tiling_->outer;
        const int64_t row = tiling_->outputRowElems;
        if (inputNum < 2 || inputNum > 8 || planPrefix_ == nullptr ||
            !alignedRuns_ || tiling_->rank < 2 ||
            listDim_ != static_cast<uint32_t>(tiling_->rank) ||
            rows < 2 || rows > CONCATD_JOINT_GROUP_MAX_ROWS ||
            !CDIsAligned32(reinterpret_cast<uint64_t>(outputBase_))) return false;
        if (coreCount < 1 || coreCount > rows || blockIdx_ < 0 ||
            blockIdx_ >= coreCount || row <= 0 || row > tileElems_ / 2 ||
            row > CONCATD_INT64_MAX / rows ||
            row * rows != tiling_->totalElems ||
            tiling_->totalElems > CONCATD_INT64_MAX / elemBytes_ ||
            tiling_->totalElems * elemBytes_ != tiling_->totalBytes ||
            planPrefix_[0] != 0 || planPrefix_[inputNum] != row) return true;
        const int64_t rowBytes = row * elemBytes_;
        if (rowBytes <= 0 || rowBytes % CONCATD_ALIGN_BYTES != 0 ||
            rowBytes > CONCATD_FAST_MAX_BLOCK_LEN) return true;
        __gm__ uint8_t* sources[8] = {};
        int64_t runs[8] = {};
        uint32_t offsets[8] = {};
        uint32_t runBytes[8] = {};
        uint32_t inputGaps[8] = {};
        //
        for (int32_t idx = 0; idx < inputNum; ++idx) {
            const int64_t begin = planPrefix_[idx];
            const int64_t next = planPrefix_[idx + 1];
            if (begin < 0 || next < begin || next > row) return true;
            const int64_t run = next - begin;
            if (run > 128 / elemBytes_ || run % tiling_->inner != 0 ||
                begin * elemBytes_ % CONCATD_ALIGN_BYTES != 0 ||
                run * elemBytes_ % CONCATD_ALIGN_BYTES != 0) return true;
            const uint64_t descOff = 1ULL + static_cast<uint64_t>(idx) *
                (static_cast<uint64_t>(listDim_) + 1ULL);
            const uint64_t rank = ReadPlanListWord(descOff) & 0xffffffffULL;
            const int64_t axis = static_cast<int64_t>(
                ReadPlanListWord(descOff + 1ULL + concatDim));
            if (rank != listDim_ || axis < 0 ||
                axis != run / tiling_->inner) return true;
            runs[idx] = run;
            offsets[idx] = static_cast<uint32_t>(begin);
            runBytes[idx] = static_cast<uint32_t>(run * elemBytes_);
            inputGaps[idx] = static_cast<uint32_t>(
                (rowBytes - runBytes[idx]) / CONCATD_ALIGN_BYTES);
            if (run == 0) continue;
            sources[idx] = inputList_.GetDataPtr<uint8_t>(static_cast<uint32_t>(idx));
            if (sources[idx] == nullptr) return true;
        }
        const int64_t base = rows / coreCount;
        const int64_t remainder = rows % coreCount;
        const int64_t beginRow = blockIdx_ * base + CDMin(blockIdx_, remainder);
        const int64_t ownedRows = base + (blockIdx_ < remainder ? 1 : 0);
        const int64_t rowsPerChunk = CDMin(tileElems_ / row,
            CDMin(static_cast<int64_t>(CONCATD_FAST_MAX_BLOCK_COUNT),
                  static_cast<int64_t>(CONCATD_FAST_MAX_BLOCK_LEN) / rowBytes));
        if (rowsPerChunk < 1) return true;
        const DataCopyPadExtParams<T> padding{false, 0, 0, 0};
        int64_t finished = 0;
        while (finished < ownedRows) {
            const int64_t firstRow = beginRow + finished;
            const int64_t chunkRows = CDMin(rowsPerChunk, ownedRows - finished);
            LocalTensor<T> local = copyQueue_.template AllocTensor<T>();
            for (int32_t idx = 0; idx < inputNum; ++idx) {
                if (runs[idx] == 0) continue;
                GlobalTensor<T> source;
                source.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(sources[idx]) +
                    firstRow * runs[idx], chunkRows * runs[idx]);
                const DataCopyExtParams inParams{
                    static_cast<uint16_t>(chunkRows), runBytes[idx], 0, inputGaps[idx], 0};
                DataCopyPad(local[offsets[idx]], source, inParams, padding);
            }
            copyQueue_.EnQue(local);
            LocalTensor<T> ready = copyQueue_.template DeQue<T>();
            GlobalTensor<T> target;
            target.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(outputBase_) +
                firstRow * row, chunkRows * row);
            const DataCopyExtParams outParams{
                1, static_cast<uint32_t>(chunkRows * rowBytes), 0, 0, 0};
            DataCopyPad(target, ready, outParams);
            copyQueue_.FreeTensor(ready);
            finished += chunkRows;
        }
        return true;
    }

    __aicore__ inline void ProcessUniformFlat(int32_t inputNum, int64_t concatDim)
    {
        const int64_t row = tiling_->outputRowElems;
        const int64_t inner = tiling_->inner;
        if (inputNum <= 8 || inputNum > 256 || tiling_->outer != 1 ||
            listDim_ != static_cast<uint32_t>(tiling_->rank) || !alignedRuns_ ||
            row <= 0 || row != tiling_->totalElems || inner <= 0 ||
            row > CONCATD_INT64_MAX / elemBytes_ ||
            row * elemBytes_ != tiling_->totalBytes || row % inputNum != 0) {
            return;
        }
        const int64_t run = row / inputNum;
        if (run <= 0 || run > 8192 / elemBytes_ || run > tileElems_ ||
            run % inner != 0 || run * elemBytes_ % CONCATD_ALIGN_BYTES != 0) {
            return;
        }
        //
        //
        int64_t pos = startElem_;
        int64_t idx = pos / run;
        int64_t inputOffset = pos - idx * run;
        while (pos < endElem_ && idx < inputNum) {
            const uint64_t descOff = 1ULL + static_cast<uint64_t>(idx) *
                (listDim_ + 1ULL);
            const uint64_t actualRank = ReadPlanListWord(descOff) & 0xffffffffULL;
            const int64_t axisLen = static_cast<int64_t>(
                ReadPlanListWord(descOff + 1ULL + concatDim));
            if (actualRank != listDim_ || axisLen != run / inner) break;
            __gm__ uint8_t* src = reinterpret_cast<__gm__ uint8_t*>(
                ReadPlanListWord(dataPtrOffset_ / 8ULL + idx));
            if (src == nullptr) break;
            const int64_t count = CDMin(endElem_ - pos, run - inputOffset);
            AppendPlanSegment(src, inputOffset, pos, count);
            pos += count;
            inputOffset = 0;
            ++idx;
        }
        //
        FlushPlanGroup();
    }

    //
    //
    __aicore__ inline bool TryPlanShortRows(int32_t inputNum, int64_t concatDim)
    {
        const int64_t rows = tiling_->outer;
        const int64_t row = rowElems_;
        if (inputNum < 9 || inputNum > 64 || alignedRuns_ ||
            listDim_ != static_cast<uint32_t>(tiling_->rank) ||
            rows < 128 || rows > 4095 ||
            !CDIsAligned32(reinterpret_cast<uint64_t>(outputBase_))) return false;
        if (row <= 0 || row > CONCATD_INT64_MAX / rows ||
            rows * row != tiling_->totalElems ||
            tiling_->totalBytes < 1 || tiling_->totalBytes > 1024 * 1024 ||
            tiling_->totalElems > CONCATD_INT64_MAX / elemBytes_ ||
            tiling_->totalElems * elemBytes_ != tiling_->totalBytes) return true;
        __gm__ uint8_t* sources[64] = {};
        for (int32_t idx = 0; idx < inputNum; ++idx) {
            const int64_t begin = planPrefix_[idx];
            const int64_t next = planPrefix_[idx + 1];
            if (begin < 0 || next < begin || next > row) return true;
            const int64_t run = next - begin;
            if (run > 128 / elemBytes_ || run % tiling_->inner != 0) return true;
            const uint64_t descOff = 1ULL + static_cast<uint64_t>(idx) *
                (static_cast<uint64_t>(listDim_) + 1ULL);
            const uint64_t rank = ReadPlanListWord(descOff) & 0xffffffffULL;
            const int64_t axis = static_cast<int64_t>(
                ReadPlanListWord(descOff + 1ULL + concatDim));
            if (rank != listDim_ || axis < 0 || axis != run / tiling_->inner) return true;
            if (run == 0) continue;
            sources[idx] = planListCached_ ? reinterpret_cast<__gm__ uint8_t*>(
                ReadPlanListWord(dataPtrOffset_ / 8ULL + idx)) :
                inputList_.GetDataPtr<uint8_t>(static_cast<uint32_t>(idx));
            if (sources[idx] == nullptr) return true;
        }
        for (int32_t idx = 0; idx < inputNum; ++idx) {
            const int64_t prefix = planPrefix_[idx];
            const int64_t run = planPrefix_[idx + 1] - prefix;
            if (run == 0) continue;
            int64_t first = 0;
            const int64_t before = startElem_ - prefix - run;
            if (before >= 0) first = before / row + 1;
            int64_t last = -1;
            const int64_t after = endElem_ - prefix;
            if (after > 0) last = CDMin(rows - 1, (after - 1) / row);
            if (first > last) continue;
            if (prefix == 0 && run == row) {
                const int64_t begin = CDMax(startElem_, first * row);
                const int64_t end = CDMin(endElem_, (last + 1) * row);
                if (begin < end) CopySegment(sources[idx], begin, begin, end - begin);
            } else {
                int64_t fastFirst = first;
                int64_t fastLast = last;
                if (TryShortRowsBatch(idx, sources[idx], first, last, prefix, run,
                                      fastFirst, fastLast)) {
                    for (int64_t r = first; r < fastFirst; ++r)
                        CopyResidualRow(r, sources[idx], prefix, run);
                    for (int64_t r = fastLast + 1; r <= last; ++r)
                        CopyResidualRow(r, sources[idx], prefix, run);
                } else {
                    for (int64_t r = first; r <= last; ++r)
                        CopyResidualRow(r, sources[idx], prefix, run);
                }
            }
            //
            //
            if (lastWriteValid_) {
                PipeBarrier<PIPE_MTE3>();
                lastWriteValid_ = false;
            }
        }
        return true;
    }

    __aicore__ inline void ProcessPlan(int32_t inputNum, int64_t concatDim)
    {
        const int64_t rowElems = tiling_->outputRowElems;
        rowElems_ = rowElems;
        if (planPrefix_[0] != 0 || planPrefix_[inputNum] != rowElems) {
            return;
        }
        if constexpr (shortPlanMode) {
            if (TryPlanShortRows(inputNum, concatDim)) return;
        }
        if constexpr (inputMode) {
            if (TryPlanInputRows(inputNum, concatDim)) {
                return;
            }
        }
        if constexpr (vectorReorderMode) {
            //
            //
            //
            pipe_.InitBuffer(copyQueue_, kPayloadSlots,
                static_cast<uint32_t>(tileElems_ * elemBytes_));
        }
        int64_t pos = startElem_;
        int64_t rowIndex = pos / rowElems;
        int64_t rowBase = rowIndex * rowElems;
        const int64_t col = pos - rowBase;
        //
        int32_t lo = 0;
        int32_t hi = inputNum;
        while (lo < hi) {
            const int32_t mid = lo + (hi - lo) / 2;
            if (planPrefix_[mid + 1] <= col) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if (lo >= inputNum) {
            return;
        }
        int32_t idx = lo;
        while (pos < endElem_) {
            if (idx == inputNum) {
                //
                if (pos - rowBase != rowElems) {
                    break;
                }
                rowBase += rowElems;
                ++rowIndex;
                idx = 0;
            }
            const int64_t prefix = planPrefix_[idx];
            const int64_t next = planPrefix_[idx + 1];
            if (prefix < 0 || next < prefix || next > rowElems) {
                break;
            }
            const int64_t runLen = next - prefix;
            if (runLen == 0) {
                ++idx;
                continue;
            }
            const int64_t rowOffset = pos - rowBase;
            if (rowOffset < prefix || rowOffset >= next) {
                break;
            }
            //
            const uint64_t descOff = 1ULL + static_cast<uint64_t>(idx) * (listDim_ + 1ULL);
            const uint64_t dim = ReadPlanListWord(descOff) & 0xffffffffULL;
            const int64_t axisLen = static_cast<int64_t>(ReadPlanListWord(descOff + 1ULL + concatDim));
            if (dim != listDim_ || axisLen < 0 || axisLen != runLen / tiling_->inner ||
                runLen % tiling_->inner != 0) {
                break;
            }
            __gm__ uint8_t* src = planListCached_
                ? reinterpret_cast<__gm__ uint8_t*>(ReadPlanListWord(dataPtrOffset_ / 8ULL + idx))
                : inputList_.GetDataPtr<uint8_t>(static_cast<uint32_t>(idx));
            if (src == nullptr) {
                break;
            }
            //
            const int64_t countElems = CDMin(endElem_ - pos, next - rowOffset);
            const int64_t srcElemOff = rowIndex * runLen + rowOffset - prefix;
            if constexpr (schMode == CONCATD_TPL_SCH_MODE_BLOCK) {
                AppendPlanSegment(src, srcElemOff, pos, countElems);
            } else {
                CopySegment(src, srcElemOff, pos, countElems);
            }
            pos += countElems;
            ++idx;
        }
        if constexpr (schMode == CONCATD_TPL_SCH_MODE_BLOCK) {
            //
            FlushPlanGroup();
        }
    }

    //
    //
    //
    __aicore__ inline void FlushPlanGroup()
    {
        if (planGroupElems_ == 0) {
            return;
        }
        copyQueue_.EnQue(planGroup_);
        LocalTensor<T> ready = copyQueue_.template DeQue<T>();
        GlobalTensor<T> dst;
        dst.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(outputBase_) + planGroupStart_,
                            static_cast<uint32_t>(planGroupElems_));
        const DataCopyParams params{
            1, static_cast<uint16_t>(planGroupElems_ * elemBytes_ / CONCATD_ALIGN_BYTES), 0, 0};
        DataCopy(dst, ready, params);
        copyQueue_.FreeTensor(ready);
        planGroupElems_ = 0;
    }

    __aicore__ inline void AppendPlanSegment(__gm__ uint8_t* srcBase, int64_t srcElemOff,
                                           int64_t dstElemOff, int64_t countElems)
    {
        __gm__ uint8_t* src = srcBase + srcElemOff * elemBytes_;
        __gm__ uint8_t* dst = outputBase_ + dstElemOff * elemBytes_;
        if (!CDIsAligned32(reinterpret_cast<uint64_t>(src)) ||
            !CDIsAligned32(reinterpret_cast<uint64_t>(dst)) ||
            (countElems * elemBytes_) % CONCATD_ALIGN_BYTES != 0 ||
            (planGroupElems_ != 0 && planGroupStart_ + planGroupElems_ != dstElemOff)) {
            FlushPlanGroup();
            CopySegment(srcBase, srcElemOff, dstElemOff, countElems);
            return;
        }
        int64_t done = 0;
        while (done < countElems) {
            if (planGroupElems_ == 0) {
                planGroup_ = copyQueue_.template AllocTensor<T>();
                planGroupStart_ = dstElemOff + done;
            }
            const int64_t chunk = CDMin(countElems - done, tileElems_ - planGroupElems_);
            GlobalTensor<T> source;
            source.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(src) + done,
                                   static_cast<uint32_t>(chunk));
            const DataCopyParams params{
                1, static_cast<uint16_t>(chunk * elemBytes_ / CONCATD_ALIGN_BYTES), 0, 0};
            DataCopy(planGroup_[static_cast<uint32_t>(planGroupElems_)], source, params);
            planGroupElems_ += chunk;
            done += chunk;
            if (planGroupElems_ == tileElems_) {
                FlushPlanGroup();
            }
        }
    }

    //
    //
    //
    __aicore__ inline bool TryGenericInputRows(int32_t inputNum, int64_t concatDim)
    {
        if (!planListCached_ || inputNum <= 64 || inputNum > 128) return false;
        const int64_t rank = tiling_->rank;
        const int64_t outer = tiling_->outer;
        const int64_t inner = tiling_->inner;
        if (rank < 2 || rank > CONCATD_MAX_RANK || outer < 2 || outer > 128 ||
            listDim_ != static_cast<uint32_t>(rank) ||
            concatDim < 0 || concatDim >= rank) return false;
        if ((tiling_->flags & CONCATD_FLAG_GENERIC_PREFIX) != 0 &&
            planPrefix_ != nullptr) {
            //
            //
            //
            //
            if (planPrefix_[0] != 0 || planPrefix_[inputNum] != rowElems_) return false;
            constexpr int32_t genericGroupInputs = 8;
            //
            //
            //
            //
            if ((tiling_->flags & CONCATD_FLAG_GENERIC_GROUP_CERT) != 0 &&
                alignedRuns_ && CDIsAligned32(reinterpret_cast<uint64_t>(outputBase_)) &&
                rowElems_ > 0 && rowElems_ <= CONCATD_FAST_MAX_UINT32 / elemBytes_ &&
                (rowElems_ * elemBytes_) % CONCATD_ALIGN_BYTES == 0 &&
                rowElems_ <= CONCATD_INT64_MAX / outer &&
                rowElems_ * outer == tiling_->totalElems) {
                if ((tiling_->flags & CONCATD_FLAG_GENERIC_GROUP16) != 0) {
                    return CopyPlanGroups<16>(inputNum, concatDim, outer,
                        rowElems_ * elemBytes_);
                }
                return CopyPlanGroups<genericGroupInputs>(inputNum, concatDim, outer,
                    rowElems_ * elemBytes_);
            }
            bool grouped = true;
            for (int32_t idx = 0; idx < inputNum; ++idx) {
                const int64_t first = planPrefix_[idx];
                const int64_t next = planPrefix_[idx + 1];
                if (first < 0 || next < first || next > rowElems_) return false;
                const int64_t run = next - first;
                if (run > 8192 / elemBytes_ || run > tileElems_ ||
                    (run * elemBytes_) % CONCATD_ALIGN_BYTES != 0) return false;
                //
                //
                //
                if (run > 128 / elemBytes_) grouped = false;
                if ((idx + 1) % genericGroupInputs == 0 || idx + 1 == inputNum) {
                    const int32_t firstInput =
                        (idx / genericGroupInputs) * genericGroupInputs;
                    if (next - planPrefix_[firstInput] > tileElems_ / 2) grouped = false;
                }
            }
            if (grouped && alignedRuns_ &&
                CDIsAligned32(reinterpret_cast<uint64_t>(outputBase_)) &&
                rowElems_ > 0 && rowElems_ <= CONCATD_FAST_MAX_UINT32 / elemBytes_ &&
                (rowElems_ * elemBytes_) % CONCATD_ALIGN_BYTES == 0 &&
                rowElems_ <= CONCATD_INT64_MAX / outer &&
                rowElems_ * outer == tiling_->totalElems) {
                return CopyPlanGroups<genericGroupInputs>(inputNum, concatDim, outer,
                    rowElems_ * elemBytes_);
            }
            return TryPlanInputRows(inputNum, concatDim);
        }
        int64_t prefixes[129] = {};
        for (int32_t idx = 0; idx < inputNum; ++idx) {
            const uint64_t descOff = 1ULL + static_cast<uint64_t>(idx) *
                (listDim_ + 1ULL);
            if ((ReadPlanListWord(descOff) & 0xffffffffULL) !=
                static_cast<uint64_t>(rank)) return true;
            int64_t elems = 1;
            int64_t axisLen = 0;
            for (int64_t dim = 0; dim < rank; ++dim) {
                const int64_t length = static_cast<int64_t>(
                    ReadPlanListWord(descOff + 1ULL + dim));
                if (length < 0 || (length != 0 &&
                    elems > CONCATD_INT64_MAX / length)) return true;
                elems *= length;
                if (dim == concatDim) axisLen = length;
            }
            if (axisLen != 0 && inner > CONCATD_INT64_MAX / axisLen) return true;
            const int64_t run = axisLen * inner;
            if (run > CONCATD_INT64_MAX / outer || run * outer != elems) return true;
            if (run > CONCATD_INT64_MAX - prefixes[idx]) return true;
            prefixes[idx + 1] = prefixes[idx] + run;
            //
            if (run > 8192 / elemBytes_ || run > tileElems_ ||
                (run * elemBytes_) % CONCATD_ALIGN_BYTES != 0) return false;
            if (run > 0 && ReadPlanListWord(dataPtrOffset_ / 8ULL + idx) == 0ULL)
                return true;
        }
        if (prefixes[inputNum] != rowElems_) return true;
        const int64_t* savedPrefix = planPrefix_;
        planPrefix_ = prefixes;
        const bool done = TryPlanInputRows(inputNum, concatDim);
        planPrefix_ = savedPrefix;
        return done;
    }

    //
    //
    __aicore__ inline bool TryPlanInputRows(int32_t inputNum, int64_t concatDim)
    {
        const int64_t rows = tiling_->outer;
        const int64_t maxRows = groupMode ? CONCATD_JOINT_GROUP_MAX_ROWS : 128;
        if (!alignedRuns_ || rows < 2 || rows > maxRows ||
            !CDIsAligned32(reinterpret_cast<uint64_t>(outputBase_))) {
            return false;
        }
        const int64_t rowBytes = rowElems_ * elemBytes_;
        if (rowBytes <= 0 || rowBytes > CONCATD_FAST_MAX_UINT32 ||
            rowBytes % CONCATD_ALIGN_BYTES != 0 ||
            rowElems_ > CONCATD_INT64_MAX / rows ||
            rowElems_ * rows != tiling_->totalElems) {
            return false;
        }
        if constexpr (groupMode) {
            return CopyPlanGroups(inputNum, concatDim, rows, rowBytes);
        }
        int64_t pos = startElem_;
        int32_t lo = 0, hi = inputNum;
        while (lo < hi) {
            const int32_t mid = lo + (hi - lo) / 2;
            const int64_t next = planPrefix_[mid + 1];
            if (next < 0 || next > rowElems_) return true;
            if (next * rows <= pos) lo = mid + 1;
            else hi = mid;
        }
        const int64_t tileBytes = tileElems_ * elemBytes_;
        for (int32_t idx = lo; idx < inputNum && pos < endElem_; ++idx) {
            const int64_t prefix = planPrefix_[idx];
            const int64_t next = planPrefix_[idx + 1];
            if (prefix < 0 || next < prefix || next > rowElems_) return true;
            const int64_t runLen = next - prefix;
            if (runLen == 0) continue;
            const int64_t runBytes = runLen * elemBytes_;
            if (runBytes > 8192 || runBytes > tileBytes ||
                runBytes % CONCATD_ALIGN_BYTES != 0 ||
                prefix * elemBytes_ % CONCATD_ALIGN_BYTES != 0) return true;
            const uint64_t descOff = 1ULL + static_cast<uint64_t>(idx) * (listDim_ + 1ULL);
            const uint64_t dim = ReadPlanListWord(descOff) & 0xffffffffULL;
            const int64_t axisLen = static_cast<int64_t>(ReadPlanListWord(descOff + 1ULL + concatDim));
            if (dim != listDim_ || axisLen < 0 ||
                axisLen != runLen / tiling_->inner || runLen % tiling_->inner != 0) return true;
            __gm__ uint8_t* src = planListCached_
                ? reinterpret_cast<__gm__ uint8_t*>(ReadPlanListWord(dataPtrOffset_ / 8ULL + idx))
                : inputList_.GetDataPtr<uint8_t>(static_cast<uint32_t>(idx));
            if (src == nullptr) return true;
            const int64_t inputStart = prefix * rows;
            const int64_t finish = CDMin(endElem_, next * rows);
            if (pos < inputStart || finish < pos) return true;
            int64_t srcOffset = pos - inputStart;
            int64_t remaining = finish - pos;
            int64_t firstRow = srcOffset / runLen;
            const int64_t column = srcOffset - firstRow * runLen;
            if (column != 0) {
                const int64_t head = CDMin(remaining, runLen - column);
                CopySegment(src, srcOffset, firstRow * rowElems_ + prefix + column, head);
                remaining -= head;
                srcOffset += head;
                ++firstRow;
            }
            const int64_t rowsPerBatch = tileBytes / runBytes;
            while (remaining >= runLen) {
                const int64_t batchRows = CDMin(rowsPerBatch, remaining / runLen);
                CopyPlanInputRows(src, prefix, runLen, firstRow, batchRows, rowBytes);
                const int64_t copied = batchRows * runLen;
                remaining -= copied;
                srcOffset += copied;
                firstRow += batchRows;
            }
            if (remaining != 0) {
                CopySegment(src, srcOffset, firstRow * rowElems_ + prefix, remaining);
            }
            pos = finish;
        }
        return true;
    }

    //
    //
    template <int32_t groupInputs = CONCATD_JOINT_GROUP_INPUTS>
    __aicore__ inline bool CopyPlanGroups(int32_t inputNum, int64_t concatDim,
                                         int64_t rows, int64_t rowBytes)
    {
        const int64_t coreCount = CDMin(blockNum_, tiling_->usedCoreNum);
        if (coreCount < 1) return false;
        const int64_t groupCount = (inputNum + groupInputs - 1) /
                                  groupInputs;
        if constexpr (stripeMode) {
            int64_t maxWidth = 0;
            int64_t positiveGroups = 0;
            for (int64_t group = 0; group < groupCount; ++group) {
                const int32_t first = static_cast<int32_t>(group * groupInputs);
                const int32_t last = first + groupInputs < inputNum
                    ? first + groupInputs : inputNum;
                const int64_t begin = planPrefix_[first];
                const int64_t end = planPrefix_[last];
                if (begin < 0 || end < begin || end > rowElems_) return true;
                const int64_t width = end - begin;
                if (width > maxWidth) maxWidth = width;
                if (width > 0) ++positiveGroups;
            }
            return CopyPlanGroupStripes(inputNum, concatDim, rows, rowBytes,
                                       positiveGroups, maxWidth);
        }
        for (int64_t group = blockIdx_; group < groupCount; group += coreCount) {
            const int32_t first = static_cast<int32_t>(group * groupInputs);
            const int32_t last = first + groupInputs < inputNum
                ? first + groupInputs : inputNum;
            const int64_t prefix = planPrefix_[first];
            const int64_t next = planPrefix_[last];
            if (prefix < 0 || next < prefix || next > rowElems_) return true;
            const int64_t width = next - prefix;
            if (width == 0) continue;
            const int64_t widthBytes = width * elemBytes_;
            if (widthBytes % CONCATD_ALIGN_BYTES != 0 ||
                prefix * elemBytes_ % CONCATD_ALIGN_BYTES != 0 ||
                width > tileElems_ / 2) return true;
            const int64_t rowsPerChunk = CDMin(rows, CDMin(tileElems_ / width,
                static_cast<int64_t>(CONCATD_FAST_MAX_BLOCK_COUNT)));
            __gm__ uint8_t* sources[groupInputs] = {};
            int64_t runs[groupInputs] = {};
            int64_t offsets[groupInputs] = {};
            for (int32_t idx = first; idx < last; ++idx) {
                const int32_t slot = idx - first;
                const int64_t begin = planPrefix_[idx];
                const int64_t end = planPrefix_[idx + 1];
                if (begin < prefix || end < begin || end > next) return true;
                runs[slot] = end - begin;
                offsets[slot] = begin - prefix;
                const int64_t runBytes = runs[slot] * elemBytes_;
                if (runBytes > 128 || runBytes % CONCATD_ALIGN_BYTES != 0) return true;
                if (runs[slot] == 0) continue;
                const uint64_t descOff = 1ULL + static_cast<uint64_t>(idx) * (listDim_ + 1ULL);
                const uint64_t dim = ReadPlanListWord(descOff) & 0xffffffffULL;
                const int64_t axisLen = static_cast<int64_t>(ReadPlanListWord(descOff + 1ULL + concatDim));
                if (dim != listDim_ || axisLen < 0 || axisLen != runs[slot] / tiling_->inner ||
                    runs[slot] % tiling_->inner != 0) return true;
                sources[slot] = planListCached_
                    ? reinterpret_cast<__gm__ uint8_t*>(ReadPlanListWord(dataPtrOffset_ / 8ULL + idx))
                    : inputList_.GetDataPtr<uint8_t>(static_cast<uint32_t>(idx));
                if (sources[slot] == nullptr) return true;
            }
            const DataCopyPadExtParams<T> padding{false, 0, 0, 0};
            for (int64_t firstRow = 0; firstRow < rows;) {
                const int64_t chunkRows = CDMin(rowsPerChunk, rows - firstRow);
                LocalTensor<T> local = copyQueue_.template AllocTensor<T>();
                for (int32_t slot = 0; slot < last - first; ++slot) {
                    if (runs[slot] == 0) continue;
                    const uint32_t runBytes = static_cast<uint32_t>(runs[slot] * elemBytes_);
                    GlobalTensor<T> source;
                    source.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(sources[slot]) +
                        firstRow * runs[slot], chunkRows * runs[slot]);
                    //
                    const DataCopyExtParams inParams{static_cast<uint16_t>(chunkRows), runBytes, 0,
                        static_cast<uint32_t>((widthBytes - runBytes) / CONCATD_ALIGN_BYTES), 0};
                    DataCopyPad(local[static_cast<uint32_t>(offsets[slot])], source, inParams, padding);
                }
                copyQueue_.EnQue(local);
                LocalTensor<T> ready = copyQueue_.template DeQue<T>();
                GlobalTensor<T> target;
                target.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(outputBase_) +
                    firstRow * rowElems_ + prefix, (chunkRows - 1) * rowElems_ + width);
                const DataCopyExtParams outParams{static_cast<uint16_t>(chunkRows),
                    static_cast<uint32_t>(widthBytes), 0,
                    static_cast<uint32_t>(rowBytes - widthBytes), 0};
                DataCopyPad(target, ready, outParams);
                //
                copyQueue_.FreeTensor(ready);
                firstRow += chunkRows;
            }
        }
        return true;
    }

    //
    //
    __aicore__ inline bool CopyPlanGroupStripes(int32_t inputNum, int64_t concatDim,
                                               int64_t rows, int64_t rowBytes,
                                               int64_t positiveGroups, int64_t maxWidth)
    {
        if (inputNum < 16 || inputNum > 64 || positiveGroups < 1 ||
            maxWidth < 1 || maxWidth > tileElems_ / 2) return true;
        __gm__ uint8_t* sources[64] = {};
        for (int32_t idx = 0; idx < inputNum; ++idx) {
            const int64_t begin = planPrefix_[idx];
            const int64_t end = planPrefix_[idx + 1];
            if (begin < 0 || end < begin || end > rowElems_) return true;
            const int64_t run = end - begin;
            if (run > 128 / elemBytes_ ||
                begin * elemBytes_ % CONCATD_ALIGN_BYTES != 0 ||
                run * elemBytes_ % CONCATD_ALIGN_BYTES != 0 ||
                run % tiling_->inner != 0) return true;
            const uint64_t descOff = 1ULL + static_cast<uint64_t>(idx) * (listDim_ + 1ULL);
            const uint64_t dim = ReadPlanListWord(descOff) & 0xffffffffULL;
            const int64_t axisLen = static_cast<int64_t>(
                ReadPlanListWord(descOff + 1ULL + concatDim));
            if (dim != listDim_ || axisLen < 0 || axisLen != run / tiling_->inner) {
                return true;
            }
            if (run == 0) continue;
            sources[idx] = planListCached_
                ? reinterpret_cast<__gm__ uint8_t*>(
                    ReadPlanListWord(dataPtrOffset_ / 8ULL + idx))
                : inputList_.GetDataPtr<uint8_t>(static_cast<uint32_t>(idx));
            if (sources[idx] == nullptr) return true;
        }
        const int64_t planned = tiling_->usedCoreNum;
        const int64_t coreCount = CDMin(blockNum_, planned);
        if (coreCount < 1 || blockIdx_ < 0 || blockIdx_ >= coreCount) return true;
        if constexpr (capacityMode) {
            if constexpr (vectorReorderMode) {
                return CopyPlanVectorReorderTasks(inputNum, rows, rowBytes, coreCount, sources);
            } else if constexpr (inputCapacityMode) {
                return CopyPlanInputCapacityTasks(inputNum, rows, rowBytes, coreCount, sources);
            } else {
                return CopyPlanGroupCapacityTasks(inputNum, rows, rowBytes, coreCount, sources);
            }
        }
        int64_t stripes = planned / positiveGroups +
            (planned % positiveGroups != 0 ? 1 : 0);
        const int64_t byRows = CDMax(1, rows / CONCATD_JOINT_STRIPE_MIN_ROWS);
        stripes = CDMin(stripes, CDMin(byRows, CONCATD_JOINT_STRIPE_MAX_COUNT));
        const int64_t baseRows = rows / stripes;
        const int64_t extraRows = rows % stripes;
        const int64_t groupCount = (inputNum + CONCATD_JOINT_GROUP_INPUTS - 1) /
                                  CONCATD_JOINT_GROUP_INPUTS;
        //
        int32_t positiveFirst[16] = {};
        int32_t positive = 0;
        for (int64_t group = 0; group < groupCount; ++group) {
            const int32_t first = static_cast<int32_t>(group * CONCATD_JOINT_GROUP_INPUTS);
            const int32_t last = first + CONCATD_JOINT_GROUP_INPUTS < inputNum
                ? first + CONCATD_JOINT_GROUP_INPUTS : inputNum;
            if (planPrefix_[last] > planPrefix_[first]) {
                positiveFirst[positive++] = first;
            }
        }
        const DataCopyPadExtParams<T> padding{false, 0, 0, 0};
        const int64_t taskCount = positiveGroups * stripes;
        //
        for (int64_t task = blockIdx_; task < taskCount; task += coreCount) {
            const int32_t first = positiveFirst[task / stripes];
            const int32_t last = first + CONCATD_JOINT_GROUP_INPUTS < inputNum
                ? first + CONCATD_JOINT_GROUP_INPUTS : inputNum;
            const int64_t stripe = task % stripes;
            const int64_t prefix = planPrefix_[first];
            const int64_t width = planPrefix_[last] - prefix;
            const int64_t widthBytes = width * elemBytes_;
            const int64_t rowsPerChunk = CDMin(tileElems_ / width,
                static_cast<int64_t>(CONCATD_FAST_MAX_BLOCK_COUNT));
            int64_t runs[CONCATD_JOINT_GROUP_INPUTS] = {};
            uint32_t offsets[CONCATD_JOINT_GROUP_INPUTS] = {};
            uint32_t runBytes[CONCATD_JOINT_GROUP_INPUTS] = {};
            uint32_t inputGaps[CONCATD_JOINT_GROUP_INPUTS] = {};
            for (int32_t idx = first; idx < last; ++idx) {
                const int32_t slot = idx - first;
                const int64_t begin = planPrefix_[idx];
                runs[slot] = planPrefix_[idx + 1] - begin;
                offsets[slot] = static_cast<uint32_t>(begin - prefix);
                runBytes[slot] = static_cast<uint32_t>(runs[slot] * elemBytes_);
                inputGaps[slot] = static_cast<uint32_t>(
                    (widthBytes - runBytes[slot]) / CONCATD_ALIGN_BYTES);
            }
            const uint32_t outputBytes = static_cast<uint32_t>(widthBytes);
            const uint32_t outputGap = static_cast<uint32_t>(rowBytes - widthBytes);
            const int64_t firstRow = stripe * baseRows + CDMin(stripe, extraRows);
            const int64_t endRow = firstRow + baseRows + (stripe < extraRows ? 1 : 0);
            for (int64_t row = firstRow; row < endRow;) {
                const int64_t chunkRows = CDMin(rowsPerChunk, endRow - row);
                LocalTensor<T> local = copyQueue_.template AllocTensor<T>();
                for (int32_t slot = 0; slot < last - first; ++slot) {
                    if (runs[slot] == 0) continue;
                    GlobalTensor<T> source;
                    source.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(sources[first + slot]) +
                        row * runs[slot], chunkRows * runs[slot]);
                    const DataCopyExtParams inParams{static_cast<uint16_t>(chunkRows),
                        runBytes[slot], 0, inputGaps[slot], 0};
                    DataCopyPad(local[offsets[slot]], source, inParams, padding);
                }
                copyQueue_.EnQue(local);
                LocalTensor<T> ready = copyQueue_.template DeQue<T>();
                GlobalTensor<T> target;
                target.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(outputBase_) +
                    row * rowElems_ + prefix, (chunkRows - 1) * rowElems_ + width);
                const DataCopyExtParams outParams{static_cast<uint16_t>(chunkRows),
                    outputBytes, 0, outputGap, 0};
                DataCopyPad(target, ready, outParams);
                copyQueue_.FreeTensor(ready);
                row += chunkRows;
            }
        }
        //
        return true;
    }

    //
    //
    __aicore__ inline bool CopyPlanGroupCapacityTasks(int32_t inputNum, int64_t rows,
        int64_t rowBytes, int64_t coreCount, __gm__ uint8_t** sources)
    {
        int64_t taskBase = 0;
        const DataCopyPadExtParams<T> padding{false, 0, 0, 0};
        for (int32_t first = 0; first < inputNum; first += CONCATD_JOINT_GROUP_INPUTS) {
            const int32_t last = first + CONCATD_JOINT_GROUP_INPUTS < inputNum
                ? first + CONCATD_JOINT_GROUP_INPUTS : inputNum;
            const int64_t prefix = planPrefix_[first];
            const int64_t width = planPrefix_[last] - prefix;
            if (width == 0) continue;
            const int64_t widthBytes = width * elemBytes_;
            const int64_t rowsPerChunk = CDMin(tileElems_ / width,
                static_cast<int64_t>(CONCATD_FAST_MAX_BLOCK_COUNT));
            const int64_t chunks = rows / rowsPerChunk + (rows % rowsPerChunk != 0 ? 1 : 0);
            const int64_t baseOwner = taskBase % coreCount;
            const int64_t firstChunk = blockIdx_ >= baseOwner
                ? blockIdx_ - baseOwner : blockIdx_ + coreCount - baseOwner;
            taskBase += chunks;
            if (firstChunk >= chunks) continue;
            int64_t runs[CONCATD_JOINT_GROUP_INPUTS] = {};
            uint32_t offsets[CONCATD_JOINT_GROUP_INPUTS] = {};
            uint32_t runBytes[CONCATD_JOINT_GROUP_INPUTS] = {};
            uint32_t inputGaps[CONCATD_JOINT_GROUP_INPUTS] = {};
            for (int32_t idx = first; idx < last; ++idx) {
                const int32_t slot = idx - first;
                const int64_t begin = planPrefix_[idx];
                runs[slot] = planPrefix_[idx + 1] - begin;
                offsets[slot] = static_cast<uint32_t>(begin - prefix);
                runBytes[slot] = static_cast<uint32_t>(runs[slot] * elemBytes_);
                inputGaps[slot] = static_cast<uint32_t>(
                    (widthBytes - runBytes[slot]) / CONCATD_ALIGN_BYTES);
            }
            const uint32_t outputBytes = static_cast<uint32_t>(widthBytes);
            const uint32_t outputGap = static_cast<uint32_t>(rowBytes - widthBytes);
            for (int64_t chunk = firstChunk; chunk < chunks; chunk += coreCount) {
                const int64_t row = chunk * rowsPerChunk;
                const int64_t chunkRows = CDMin(rowsPerChunk, rows - row);
                LocalTensor<T> local = copyQueue_.template AllocTensor<T>();
                for (int32_t slot = 0; slot < last - first; ++slot) {
                    if (runs[slot] == 0) continue;
                    GlobalTensor<T> source;
                    source.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(sources[first + slot]) +
                        row * runs[slot], chunkRows * runs[slot]);
                    const DataCopyExtParams inParams{static_cast<uint16_t>(chunkRows),
                        runBytes[slot], 0, inputGaps[slot], 0};
                    DataCopyPad(local[offsets[slot]], source, inParams, padding);
                }
                copyQueue_.EnQue(local);
                LocalTensor<T> ready = copyQueue_.template DeQue<T>();
                GlobalTensor<T> target;
                target.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(outputBase_) +
                    row * rowElems_ + prefix, (chunkRows - 1) * rowElems_ + width);
                const DataCopyExtParams outParams{static_cast<uint16_t>(chunkRows),
                    outputBytes, 0, outputGap, 0};
                DataCopyPad(target, ready, outParams);
                copyQueue_.FreeTensor(ready);
            }
        }
        return true;
    }

    __aicore__ inline bool CopyPlanVectorReorderTasks(int32_t inputNum, int64_t rows,
        int64_t rowBytes, int64_t coreCount, __gm__ uint8_t** sources)
    {
        static_assert(CONCATD_JOINT_GROUP_INPUTS == 4, "J33 four-input row interleave");
        const int64_t run = 128 / elemBytes_;
        const int64_t width = 4 * run;
        const int64_t rowsPerChunk = tileElems_ / width;
        //
        if (inputNum != 64 || rows < 512 || rowsPerChunk < 2 ||
            rowsPerChunk > 255 || rowBytes != 8192 ||
            (elemBytes_ != 1 && elemBytes_ != 4)) return true;
        for (int32_t idx = 0; idx < inputNum; ++idx) {
            if (planPrefix_[idx + 1] - planPrefix_[idx] != run) return true;
        }
        TQue<QuePosition::VECIN, 2> inputQueue;
        TQue<QuePosition::VECOUT, 2> outputQueue;
        const uint32_t stageBytes = static_cast<uint32_t>(tileElems_ * elemBytes_);
        pipe_.InitBuffer(inputQueue, 2, stageBytes);
        pipe_.InitBuffer(outputQueue, 2, stageBytes);
        const int64_t chunks = rows / rowsPerChunk + (rows % rowsPerChunk != 0 ? 1 : 0);
        const DataCopyPadExtParams<T> padding{false, 0, 0, 0};
        //
        //
        int64_t taskBase = 0;
        for (int32_t first = 0; first < inputNum; first += 4) {
            const int64_t prefix = planPrefix_[first];
            const int64_t baseOwner = taskBase % coreCount;
            const int64_t firstChunk = blockIdx_ >= baseOwner
                ? blockIdx_ - baseOwner : blockIdx_ + coreCount - baseOwner;
            taskBase += chunks;
            for (int64_t chunk = firstChunk; chunk < chunks; chunk += coreCount) {
                const int64_t row = chunk * rowsPerChunk;
                const int64_t chunkRows = CDMin(rowsPerChunk, rows - row);
                LocalTensor<T> slabs = inputQueue.template AllocTensor<T>();
                for (int32_t slot = 0; slot < 4; ++slot) {
                    GlobalTensor<T> source;
                    source.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(sources[first + slot]) +
                        row * run, chunkRows * run);
                    const DataCopyExtParams inParams{1,
                        static_cast<uint32_t>(chunkRows * 128), 0, 0, 0};
                    DataCopyPad(slabs[static_cast<uint32_t>(slot * chunkRows * run)],
                                source, inParams, padding);
                }
                inputQueue.EnQue(slabs);
                LocalTensor<T> inputReady = inputQueue.template DeQue<T>();
                LocalTensor<T> interleaved = outputQueue.template AllocTensor<T>();
                LocalTensor<uint16_t> inWords = inputReady.template ReinterpretCast<uint16_t>();
                LocalTensor<uint16_t> outWords = interleaved.template ReinterpretCast<uint16_t>();
                const CopyRepeatParams repeats{1, 1, 16, 4};
                for (int32_t slot = 0; slot < 4; ++slot) {
                    Copy(outWords[static_cast<uint32_t>(slot * 64)],
                         inWords[static_cast<uint32_t>(slot * chunkRows * 64)],
                         static_cast<uint64_t>(64), static_cast<uint8_t>(chunkRows), repeats);
                }
                outputQueue.EnQue(interleaved);
                inputQueue.FreeTensor(inputReady);
                LocalTensor<T> outputReady = outputQueue.template DeQue<T>();
                GlobalTensor<T> target;
                target.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(outputBase_) +
                    row * rowElems_ + prefix, (chunkRows - 1) * rowElems_ + width);
                const DataCopyExtParams outParams{static_cast<uint16_t>(chunkRows),
                    512, 0, static_cast<uint32_t>(rowBytes - 512), 0};
                DataCopyPad(target, outputReady, outParams);
                outputQueue.FreeTensor(outputReady);
            }
        }
        return true;
    }

    __aicore__ inline bool CopyPlanInputCapacityTasks(int32_t inputNum, int64_t rows,
        int64_t rowBytes, int64_t coreCount, __gm__ uint8_t** sources)
    {
        static_assert(CONCATD_CAPACITY_GROUP_INPUTS == 1, "J31 contiguous input task contract");
        //
        //
        int64_t taskBase = 0;
        const DataCopyPadExtParams<T> padding{false, 0, 0, 0};
        for (int32_t input = 0; input < inputNum; ++input) {
            const int64_t prefix = planPrefix_[input];
            const int64_t run = planPrefix_[input + 1] - prefix;
            if (run == 0) continue;
            const int64_t runBytes = run * elemBytes_;
            const int64_t rowsPerChunk = CDMin(tileElems_ / run,
                static_cast<int64_t>(CONCATD_FAST_MAX_BLOCK_COUNT));
            const int64_t chunks = rows / rowsPerChunk + (rows % rowsPerChunk != 0 ? 1 : 0);
            const int64_t baseOwner = taskBase % coreCount;
            const int64_t firstChunk = blockIdx_ >= baseOwner
                ? blockIdx_ - baseOwner : blockIdx_ + coreCount - baseOwner;
            taskBase += chunks;
            if (firstChunk >= chunks) continue;
            const uint32_t outputBytes = static_cast<uint32_t>(runBytes);
            const uint32_t outputGap = static_cast<uint32_t>(rowBytes - runBytes);
            for (int64_t chunk = firstChunk; chunk < chunks; chunk += coreCount) {
                const int64_t row = chunk * rowsPerChunk;
                const int64_t chunkRows = CDMin(rowsPerChunk, rows - row);
                LocalTensor<T> local = copyQueue_.template AllocTensor<T>();
                GlobalTensor<T> source;
                source.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(sources[input]) +
                    row * run, chunkRows * run);
                const DataCopyExtParams inParams{1,
                    static_cast<uint32_t>(chunkRows * runBytes), 0, 0, 0};
                DataCopyPad(local, source, inParams, padding);
                copyQueue_.EnQue(local);
                LocalTensor<T> ready = copyQueue_.template DeQue<T>();
                GlobalTensor<T> target;
                target.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(outputBase_) +
                    row * rowElems_ + prefix, (chunkRows - 1) * rowElems_ + run);
                const DataCopyExtParams outParams{static_cast<uint16_t>(chunkRows),
                    outputBytes, 0, outputGap, 0};
                DataCopyPad(target, ready, outParams);
                copyQueue_.FreeTensor(ready);
            }
        }
        return true;
    }

    __aicore__ inline void CopyPlanInputRows(__gm__ uint8_t* src, int64_t prefix,
                                             int64_t runLen, int64_t firstRow,
                                             int64_t rows, int64_t rowBytes)
    {
        const uint32_t runBytes = static_cast<uint32_t>(runLen * elemBytes_);
        const uint32_t inputBytes = static_cast<uint32_t>(rows * runBytes);
        GlobalTensor<T> srcGm;
        GlobalTensor<T> dstGm;
        srcGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(src) + firstRow * runLen, rows * runLen);
        dstGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(outputBase_) + firstRow * rowElems_ + prefix,
                             (rows - 1) * rowElems_ + runLen);
        LocalTensor<T> local = copyQueue_.template AllocTensor<T>();
        const DataCopyExtParams inParams{1, inputBytes, 0, 0, 0};
        const DataCopyPadExtParams<T> padding{false, 0, 0, 0};
        DataCopyPad(local, srcGm, inParams, padding);
        copyQueue_.EnQue(local);
        LocalTensor<T> outLocal = copyQueue_.template DeQue<T>();
        const DataCopyExtParams outParams{static_cast<uint16_t>(rows), runBytes, 0,
                                         static_cast<uint32_t>(rowBytes - runBytes), 0};
        DataCopyPad(dstGm, outLocal, outParams);
        copyQueue_.FreeTensor(outLocal);
    }

    __aicore__ inline uint64_t ReadPlanListWord(uint64_t index)
    {
        //
        return planListCached_ ? planList_.GetValue(static_cast<uint32_t>(index)) : listRaw_[index];
    }

    /*


*/
    __aicore__ inline void CopyResidualRow(int64_t o, __gm__ uint8_t* srcBase, int64_t prefix, int64_t runLen)
    {
        const int64_t rowBase = o * rowElems_;
        const int64_t runStart = rowBase + prefix;
        const int64_t runEnd = runStart + runLen;
        const int64_t segStart = CDMax(startElem_, runStart);
        const int64_t segEnd = CDMin(endElem_, runEnd);
        if (segStart >= segEnd) {
            return;
        }
        //
        const int64_t srcElemOff = o * runLen + (segStart - runStart);
        CopySegment(srcBase, srcElemOff, segStart, segEnd - segStart);
    }

    /*

*/
    __aicore__ inline void CopySegment(__gm__ uint8_t* srcBase, int64_t srcElemOff, int64_t dstElemOff,
                                       int64_t countElems)
    {
        int64_t done = 0;
        while (done < countElems) {
            const int64_t remain = countElems - done;
            const int64_t chunk = (remain > tileElems_) ? tileElems_ : remain;
            const uint32_t bytes = static_cast<uint32_t>(chunk * elemBytes_);
            __gm__ uint8_t* src = srcBase + ((srcElemOff + done) * elemBytes_);
            __gm__ uint8_t* dst = outputBase_ + ((dstElemOff + done) * elemBytes_);
            CopyChunk(src, dst, bytes);
            done += chunk;
        }
    }

    /*

*/
    __aicore__ inline void CopyChunk(__gm__ uint8_t* src, __gm__ uint8_t* dst, uint32_t bytes)
    {
        if constexpr (schMode == CONCATD_TPL_SCH_MODE_BLOCK) {
            //
            if ((bytes % static_cast<uint32_t>(CONCATD_ALIGN_BYTES)) == 0 &&
                CDIsAligned32(reinterpret_cast<uint64_t>(src)) &&
                CDIsAligned32(reinterpret_cast<uint64_t>(dst))) {
                CopyChunkBlock(src, dst, bytes);
                return;
            }
            //
        }
        CopyChunkPad(src, dst, bytes);
    }

    /*


*/
    __aicore__ inline void CopyChunkPad(__gm__ uint8_t* src, __gm__ uint8_t* dst, uint32_t bytes)
    {
        //
        //
        //
        //
        //
        //
        if (static_cast<int64_t>(bytes) > CONCATD_FAST_MAX_BLOCK_LEN) {
            CONCATD_KLOG("[concat_d] FATAL-W02 blockLen overflow: bytes=%u limit=%d (copy aborted)\n",
                         bytes, static_cast<int32_t>(CONCATD_FAST_MAX_BLOCK_LEN));
            return;
        }
        //
        //
        //
        //
        //
        const uint64_t dstAddr = reinterpret_cast<uint64_t>(dst);
        if (lastWriteValid_ &&
            (((lastWriteEndAddr_ - 1ULL) / CONCATD_ALIGN_BYTES) == (dstAddr / CONCATD_ALIGN_BYTES))) {
            PipeBarrier<PIPE_MTE3>();
        }
        lastWriteValid_ = true;
        lastWriteEndAddr_ = dstAddr + static_cast<uint64_t>(bytes);

        const uint32_t elemCount = bytes / static_cast<uint32_t>(sizeof(T));
        GlobalTensor<T> srcGm;
        GlobalTensor<T> dstGm;
        srcGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(src), elemCount);
        dstGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(dst), elemCount);

        LocalTensor<T> local = copyQueue_.template AllocTensor<T>();
        const DataCopyExtParams copyParams{1, bytes, 0, 0, 0};
        const DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
#ifdef CONCATD_EVIDENCE_DUMP
        if (GetBlockIdx() == 0) {
            CONCATD_KLOG("[concat_d] CDPATH pad bytes=%u\n", bytes);
        }
#endif
        DataCopyPad(local, srcGm, copyParams, padParams);
        copyQueue_.EnQue(local);
        LocalTensor<T> outLocal = copyQueue_.template DeQue<T>();
        DataCopyPad(dstGm, outLocal, copyParams);
        copyQueue_.FreeTensor(outLocal);
    }

    /*

*/
    __aicore__ inline void CopyChunkBlock(__gm__ uint8_t* src, __gm__ uint8_t* dst, uint32_t bytes)
    {
        //
        //
        //
        //
        //
        if ((static_cast<uint32_t>(bytes) / CONCATD_ALIGN_BYTES) > 65535U) {
            CONCATD_KLOG("[concat_d] FATAL-W01 blockLen(uint16 blocks) overflow: bytes=%u blocks=%u limit=65535 (copy aborted)\n",
                         bytes, static_cast<uint32_t>(bytes / CONCATD_ALIGN_BYTES));
            return;
        }
        const uint32_t elemCount = bytes / static_cast<uint32_t>(sizeof(T));
        GlobalTensor<T> srcGm;
        GlobalTensor<T> dstGm;
        srcGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(src), elemCount);
        dstGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(dst), elemCount);

        LocalTensor<T> local = copyQueue_.template AllocTensor<T>();
        const DataCopyParams copyParams{1, static_cast<uint16_t>(bytes / CONCATD_ALIGN_BYTES), 0, 0};
#ifdef CONCATD_EVIDENCE_DUMP
        if (GetBlockIdx() == 0) {
            CONCATD_KLOG("[concat_d] CDPATH block bytes=%u\n", bytes);
        }
#endif
        DataCopy(local, srcGm, copyParams);
        copyQueue_.EnQue(local);
        LocalTensor<T> outLocal = copyQueue_.template DeQue<T>();
        DataCopy(dstGm, outLocal, copyParams);
        copyQueue_.FreeTensor(outLocal);
    }

    /*






































*/
    __aicore__ inline bool TryFastRowsBatch(int32_t idx, __gm__ uint8_t* srcBase, int64_t oLo, int64_t oHi,
                                            int64_t prefix, int64_t runLen, int64_t& fastFirst, int64_t& fastLast)
    {
#if CONCATD_FASTPATH_ENABLE
        fastFirst = oLo;
        fastLast = oHi;
        //
        //
        //
        //
        //
        //
        //
        if (!alignedRuns_) {
            FastTraceMiss(idx, 1);
            return false;
        }
        const int64_t runBytes = runLen * elemBytes_;
        const int64_t rowBytesOut = rowElems_ * elemBytes_;
        if (runBytes <= 0) {
            //
            FastTraceMiss(idx, 5, CONCATD_FP_SUB_RUNBYTES_INVALID, runBytes, 0);
            return false;
        }
        if ((runBytes % CONCATD_ALIGN_BYTES) != 0 || (rowBytesOut % CONCATD_ALIGN_BYTES) != 0) {
            FastTraceMiss(idx, 1);
            return false;
        }
        //
        //
        //
        //
        //
        if (!CDIsAligned32(reinterpret_cast<uint64_t>(srcBase)) ||
            !CDIsAligned32(reinterpret_cast<uint64_t>(outputBase_))) {
            FastTraceMiss(idx, 2);
            return false;
        }
        //
        if (oHi - oLo + 1 < 2) {
            FastTraceMiss(idx, 3);
            return false;
        }
        //
        int64_t fFirst = oLo;
        const int64_t aStart = startElem_ - prefix;
        if (aStart > 0) {
            fFirst = (aStart + rowElems_ - 1) / rowElems_;  //
            if (fFirst < oLo) {
                fFirst = oLo;
            }
        }
        int64_t fLast = oHi;
        const int64_t bEnd = endElem_ - prefix - runLen;
        if (bEnd >= 0) {
            fLast = bEnd / rowElems_;  //
            if (fLast > oHi) {
                fLast = oHi;
            }
        } else {
            fLast = oLo - 1;
        }
        if (fFirst > fLast) {
            FastTraceMiss(idx, 4);
            return false;
        }
        const int64_t rows = fLast - fFirst + 1;
        if (rows < 2) {
            FastTraceMiss(idx, 3);
            return false;
        }
        //
        const int64_t tileBytes = tileElems_ * elemBytes_;
        //
        //
        //
        if (runBytes > CONCATD_FAST_MAX_BLOCK_LEN) {
            FastTraceMiss(idx, 5, CONCATD_FP_SUB_RUNBYTES_LIMIT, runBytes, CONCATD_FAST_MAX_BLOCK_LEN);
            return false;
        }
        //
        //
        //
        //
        const int64_t dstGapBytes = rowBytesOut - runBytes;
        if (dstGapBytes > CONCATD_FAST_MAX_UINT32) {
            FastTraceMiss(idx, 5, CONCATD_FP_SUB_DSTSTRIDE_LIMIT, dstGapBytes, CONCATD_FAST_MAX_UINT32);
            return false;
        }
        int64_t batchRows = tileBytes / runBytes;
        //
        //
        //
        //
        //
        const int64_t maxRowsByBytes = CONCATD_FAST_MAX_BLOCK_LEN / runBytes;
        if (batchRows > maxRowsByBytes) {
            batchRows = maxRowsByBytes;
        }
        const int64_t batchCap = (maxRunBytes_ <= CONCATD_FAST_GATE_RUN_BYTES)
                                     ? static_cast<int64_t>(CONCATD_FAST_ADAPTIVE_MAX_ROWS)
                                     : static_cast<int64_t>(CONCATD_FAST_BATCH_MAX_ROWS);
        if (batchRows > batchCap) {
            batchRows = batchCap;
        }
        //
        //
        //
        if (batchRows > static_cast<int64_t>(CONCATD_FAST_MAX_BLOCK_COUNT)) {
            FastTraceMiss(idx, 5, CONCATD_FP_SUB_BLOCK_COUNT_OVER, batchRows, CONCATD_FAST_MAX_BLOCK_COUNT);
            return false;
        }
        if (batchRows > rows) {
            batchRows = rows;
        }
        if (batchRows < 2) {
            //
            //
            //
            if (maxRowsByBytes < 2) {
                FastTraceMiss(idx, 5, CONCATD_FP_SUB_BATCH_BYTES_LIMIT, 2 * runBytes, CONCATD_FAST_MAX_BLOCK_LEN);
            } else {
                FastTraceMiss(idx, 5, CONCATD_FP_SUB_UB_CAPACITY, 2 * runBytes, tileBytes);
            }
            return false;
        }
        //
        const int64_t srcRowBaseElem = fFirst * runLen;
        const int64_t dstRowBaseElem = fFirst * rowElems_ + prefix;
        int64_t done = 0;
        int64_t batches = 0;
        while (done < rows) {
            const int64_t n = (rows - done < batchRows) ? (rows - done) : batchRows;
            __gm__ uint8_t* src = srcBase + ((srcRowBaseElem + done * runLen) * elemBytes_);
            __gm__ uint8_t* dst = outputBase_ + ((dstRowBaseElem + done * rowElems_) * elemBytes_);
            const int64_t srcSpanElems = n * runLen;
            const int64_t dstSpanElems = (n - 1) * rowElems_ + runLen;
            CopyRowsBatch(src, dst, n, runBytes, dstGapBytes, srcSpanElems, dstSpanElems);
            done += n;
            batches += 1;
        }
        fastFirst = fFirst;
        fastLast = fLast;
        //
        //
        FastTraceHit(idx, rows, batchRows, batches, runBytes, batchRows * runBytes, tileBytes, dstGapBytes);
        return true;
#else
        (void)idx;
        (void)srcBase;
        (void)oLo;
        (void)oHi;
        (void)prefix;
        (void)runLen;
        (void)fastFirst;
        (void)fastLast;
        return false;
#endif
    }

    /*

*/
    __aicore__ inline void CopyRowsBatch(__gm__ uint8_t* src, __gm__ uint8_t* dst, int64_t rows,
                                         int64_t runBytes, int64_t dstGapBytes, int64_t srcSpanElems,
                                         int64_t dstSpanElems)
    {
        //
        //
        const uint64_t dstAddr = reinterpret_cast<uint64_t>(dst);
        if (lastWriteValid_ &&
            (((lastWriteEndAddr_ - 1ULL) / CONCATD_ALIGN_BYTES) == (dstAddr / CONCATD_ALIGN_BYTES))) {
            PipeBarrier<PIPE_MTE3>();
        }
        const uint32_t blockCount = static_cast<uint32_t>(rows);
        const uint32_t bytes = static_cast<uint32_t>(runBytes);
        GlobalTensor<T> srcGm;
        GlobalTensor<T> dstGm;
        srcGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(src), static_cast<uint64_t>(srcSpanElems));
        dstGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(dst), static_cast<uint64_t>(dstSpanElems));

        LocalTensor<T> local = copyQueue_.template AllocTensor<T>();
        //
        const DataCopyExtParams inParams{static_cast<uint16_t>(blockCount), bytes, 0, 0, 0};
        const DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        DataCopyPad(local, srcGm, inParams, padParams);
        copyQueue_.EnQue(local);
        LocalTensor<T> outLocal = copyQueue_.template DeQue<T>();
        //
        const DataCopyExtParams outParams{static_cast<uint16_t>(blockCount), bytes, 0,
                                           static_cast<uint32_t>(dstGapBytes), 0};
        DataCopyPad(dstGm, outLocal, outParams);
        copyQueue_.FreeTensor(outLocal);

        //
        lastWriteValid_ = true;
        lastWriteEndAddr_ = dstAddr + static_cast<uint64_t>(blockCount - 1U) *
                                         static_cast<uint64_t>(runBytes + dstGapBytes) +
                             static_cast<uint64_t>(runBytes);
    }

    /*
























*/
    __aicore__ inline bool TryShortRowsBatch(int32_t idx, __gm__ uint8_t* srcBase, int64_t oLo, int64_t oHi,
                                             int64_t prefix, int64_t runLen, int64_t& fastFirst, int64_t& fastLast)
    {
        fastFirst = oLo;
        fastLast = oHi;
        (void)idx;  //
        //
        const int32_t inputLimit = shortPlanMode ? 64 : CONCATD_ASM_MAX_INPUTS;
        if (static_cast<int32_t>(tiling_->inputNum) > inputLimit) {
            return false;
        }
        const int64_t runBytes = runLen * elemBytes_;
        const int64_t rowBytesOut = rowElems_ * elemBytes_;
        //
        //
        if (runBytes <= 0 || runBytes > CONCATD_ASM_MAX_RUN_BYTES) {
            return false;
        }
        //
        const int64_t dstGapBytes = rowBytesOut - runBytes;
        if (dstGapBytes < 0 || dstGapBytes > CONCATD_FAST_MAX_UINT32) {
            return false;
        }
        //
        if (!CDIsAligned32(reinterpret_cast<uint64_t>(outputBase_))) {
            return false;
        }
        //
        if (oHi - oLo + 1 < 2) {
            return false;
        }
        //
        int64_t fFirst = oLo;
        const int64_t aStart = startElem_ - prefix;
        if (aStart > 0) {
            fFirst = (aStart + rowElems_ - 1) / rowElems_;  //
            if (fFirst < oLo) {
                fFirst = oLo;
            }
        }
        int64_t fLast = oHi;
        const int64_t bEnd = endElem_ - prefix - runLen;
        if (bEnd >= 0) {
            fLast = bEnd / rowElems_;  //
            if (fLast > oHi) {
                fLast = oHi;
            }
        } else {
            fLast = oLo - 1;
        }
        if (fFirst > fLast) {
            return false;
        }
        const int64_t rows = fLast - fFirst + 1;
        if (rows < 2) {
            return false;
        }
        //
        //
        //
        const int64_t tileBytes = tileElems_ * elemBytes_;
        const int64_t ubRowPitchBytes =
            ((runBytes + CONCATD_ALIGN_BYTES - 1) / CONCATD_ALIGN_BYTES) * CONCATD_ALIGN_BYTES;
        if (tileBytes < 2 * ubRowPitchBytes) {
            return false;  //
        }
        int64_t batchRows = shortPlanMode ? 128 :
            static_cast<int64_t>(CONCATD_ASM_MAX_BATCH_ROWS);
        if (batchRows > rows) {
            batchRows = rows;
        }
        if (batchRows * ubRowPitchBytes > tileBytes) {
            batchRows = tileBytes / ubRowPitchBytes;
        }
        if (batchRows < 2) {
            return false;
        }
        //
        const int64_t srcRowBaseElem = fFirst * runLen;
        const int64_t dstRowBaseElem = fFirst * rowElems_ + prefix;
        //
        //
        //
        //
        //
        if (lastWriteValid_) {
            PipeBarrier<PIPE_MTE3>();
            lastWriteValid_ = false;
        }
        int64_t done = 0;
        while (done < rows) {
            const int64_t n = (rows - done < batchRows) ? (rows - done) : batchRows;
            CopyShortRowsBatch(srcBase + ((srcRowBaseElem + done * runLen) * elemBytes_),
                               outputBase_ + ((dstRowBaseElem + done * rowElems_) * elemBytes_), n, runBytes,
                               dstGapBytes, runLen);
            done += n;
        }
        if (lastWriteValid_) {
            PipeBarrier<PIPE_MTE3>();
            lastWriteValid_ = false;
        }
        fastFirst = fFirst;
        fastLast = fLast;
        return true;
    }

    /*


*/
    __aicore__ inline void CopyShortRowsBatch(__gm__ uint8_t* src, __gm__ uint8_t* dst, int64_t rows,
                                              int64_t runBytes, int64_t dstGapBytes, int64_t runLenElems)
    {
        //
        const uint64_t dstAddr = reinterpret_cast<uint64_t>(dst);
        if (lastWriteValid_ &&
            (((lastWriteEndAddr_ - 1ULL) / CONCATD_ALIGN_BYTES) == (dstAddr / CONCATD_ALIGN_BYTES))) {
            PipeBarrier<PIPE_MTE3>();
        }
        const uint32_t blockCount = static_cast<uint32_t>(rows);
        const uint32_t bytes = static_cast<uint32_t>(runBytes);
        //
        //
        //
        const int64_t srcSpanElems = static_cast<int64_t>(rows) * runLenElems;
        const int64_t dstSpanElems = static_cast<int64_t>(rows - 1) * rowElems_ + runLenElems;
        GlobalTensor<T> srcGm;
        GlobalTensor<T> dstGm;
        srcGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(src), static_cast<uint64_t>(srcSpanElems));
        dstGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(dst), static_cast<uint64_t>(dstSpanElems));

        //
        //
        //
        //
        LocalTensor<T> local = copyQueue_.template AllocTensor<T>();
        //
        const DataCopyExtParams inParams{static_cast<uint16_t>(blockCount), bytes, 0, 0, 0};
        const DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        DataCopyPad(local, srcGm, inParams, padParams);
        copyQueue_.EnQue(local);
        LocalTensor<T> outLocal = copyQueue_.template DeQue<T>();
        //
        const DataCopyExtParams outParams{static_cast<uint16_t>(blockCount), bytes, 0,
                                           static_cast<uint32_t>(dstGapBytes), 0};
        DataCopyPad(dstGm, outLocal, outParams);
        copyQueue_.FreeTensor(outLocal);

        lastWriteValid_ = true;
        lastWriteEndAddr_ = dstAddr + static_cast<uint64_t>(blockCount - 1U) *
                                         static_cast<uint64_t>(runBytes + dstGapBytes) +
                             static_cast<uint64_t>(runBytes);
    }

    /*

*/
    __aicore__ inline void FastTraceHit(int32_t idx, int64_t rows, int64_t batchRows, int64_t batches,
                                        int64_t runBytes, int64_t batchBytes, int64_t ubTileBytes,
                                        int64_t dstGapBytes)
    {
#if CONCATD_FASTPATH_TRACE
        if (GetBlockIdx() == 0) {
            CONCATD_KLOG("[concat_d] FPATH HIT input=%d rows=%d batchRows=%d batches=%d runBytes=%d "
                         "batchBytes=%d ubTileBytes=%d srcStride=0 dstStride=%d\n",
                         idx, static_cast<int32_t>(rows), static_cast<int32_t>(batchRows),
                         static_cast<int32_t>(batches), static_cast<int32_t>(runBytes),
                         static_cast<int32_t>(batchBytes), static_cast<int32_t>(ubTileBytes),
                         static_cast<int32_t>(dstGapBytes));
        }
#else
        (void)idx;
        (void)rows;
        (void)batchRows;
        (void)batches;
        (void)runBytes;
        (void)batchBytes;
        (void)ubTileBytes;
        (void)dstGapBytes;
#endif
    }

    __aicore__ inline void FastTraceMiss(int32_t idx, int32_t reason, uint32_t sub = CONCATD_FP_SUB_NONE,
                                         int64_t v1 = 0, int64_t v2 = 0)
    {
#if CONCATD_FASTPATH_TRACE
        if (GetBlockIdx() == 0) {
            switch (sub) {
                case CONCATD_FP_SUB_UB_CAPACITY:
                    CONCATD_KLOG("[concat_d] FPATH MISS input=%d reason=%d sub=UB_CAPACITY needBytes=%d tileBytes=%d\n",
                                 idx, reason, static_cast<int32_t>(v1), static_cast<int32_t>(v2));
                    break;
                case CONCATD_FP_SUB_RUNBYTES_LIMIT:
                    CONCATD_KLOG("[concat_d] FPATH MISS input=%d reason=%d sub=RUNBYTES_LIMIT runBytes=%d limit=%d\n",
                                 idx, reason, static_cast<int32_t>(v1), static_cast<int32_t>(v2));
                    break;
                case CONCATD_FP_SUB_DSTSTRIDE_LIMIT:
                    CONCATD_KLOG("[concat_d] FPATH MISS input=%d reason=%d sub=DSTSTRIDE_LIMIT dstGapBytes=%d limit=%d\n",
                                 idx, reason, static_cast<int32_t>(v1), static_cast<int32_t>(v2));
                    break;
                case CONCATD_FP_SUB_RUNBYTES_INVALID:
                    CONCATD_KLOG("[concat_d] FPATH MISS input=%d reason=%d sub=RUNBYTES_INVALID runBytes=%d\n",
                                 idx, reason, static_cast<int32_t>(v1));
                    break;
                case CONCATD_FP_SUB_BLOCK_COUNT_OVER:
                    CONCATD_KLOG("[concat_d] FPATH MISS input=%d reason=%d sub=BLOCK_COUNT_OVER batchRows=%d limit=%d\n",
                                 idx, reason, static_cast<int32_t>(v1), static_cast<int32_t>(v2));
                    break;
                case CONCATD_FP_SUB_BATCH_BYTES_LIMIT:
                    CONCATD_KLOG("[concat_d] FPATH MISS input=%d reason=%d sub=BATCH_BYTES_LIMIT needBytes=%d limit=%d\n",
                                 idx, reason, static_cast<int32_t>(v1), static_cast<int32_t>(v2));
                    break;
                default:
                    CONCATD_KLOG("[concat_d] FPATH MISS input=%d reason=%d sub=NONE\n", idx, reason);
                    break;
            }
        }
#else
        (void)idx;
        (void)reason;
        (void)sub;
        (void)v1;
        (void)v2;
#endif
    }

    /*






*/

private:
    /*








*/
    __aicore__ inline void ParseRawList()
    {
        listModel_ = 0;
        listTensorCount_ = 0;
        listHasZeroDim_ = false;
        listPtrWords_ = 0ULL;
        if (listRaw_ == nullptr || dataPtrOffset_ < 16ULL || (dataPtrOffset_ % 8ULL) != 0ULL) {
            return;
        }
        const uint64_t ptrWords = dataPtrOffset_ / 8ULL;
        for (int32_t model = 1; model <= 2; ++model) {
            uint64_t off = 1ULL;
            int32_t cnt = 0;
            bool bad = false;
            bool hasZero = false;
            while (off < ptrWords) {
                const uint64_t d = listRaw_[off] & 0xFFFFFFFFULL;
                if (d > static_cast<uint64_t>(CONCATD_MAX_RANK)) {
                    bad = true;
                    break;
                }
                if (d == 0ULL) {
                    hasZero = true;
                }
                //
                off += (model == 1) ? (1ULL + d) : (1ULL + ((d > 0ULL) ? d : 1ULL));
                ++cnt;
                if (cnt > 1024) {
                    bad = true;
                    break;
                }
            }
            if (!bad && off == ptrWords && cnt > 0) {
                listModel_ = model;
                listTensorCount_ = cnt;
                listHasZeroDim_ = hasZero;
                listPtrWords_ = ptrWords;
                return;
            }
        }
    }

    TPipe pipe_;
    TQueBind<QuePosition::VECIN, QuePosition::VECOUT, kPayloadSlots> copyQueue_;
    LocalTensor<T> planGroup_;
    int64_t planGroupStart_ = 0;
    int64_t planGroupElems_ = 0;
    TBuf<QuePosition::VECCALC> planListBuf_;
    LocalTensor<uint64_t> planList_;
    bool planListCached_ = false;
    ListTensorDesc inputList_;
    TensorDesc<uint64_t> desc_;
    //
    uint64_t shapeBuf_[CONCATD_MAX_RANK];
    __gm__ uint8_t* outputBase_ = nullptr;
    const ConcatDBaseTilingData* tiling_ = nullptr;
    const int64_t* planPrefix_ = nullptr;
    int64_t elemBytes_ = 1;
    int64_t tileElems_ = 1;
    int64_t startElem_ = 0;
    int64_t endElem_ = 0;
    int64_t blockNum_ = 0;
    int64_t blockIdx_ = 0;
    bool initOk_ = false;
    bool lastWriteValid_ = false;
    uint64_t lastWriteEndAddr_ = 0ULL;
    //
    bool alignedRuns_ = false;
    //
    int64_t rowElems_ = 0;
    int64_t maxRunBytes_ = 0;  //
    //
    uint64_t dataPtrOffset_ = 0ULL;
    uint32_t listDim_ = 0U;
    int64_t listRealNum_ = -1;
    int64_t guardExpectedNum_ = -1;
    bool guardOk_ = false;
    //
    __gm__ uint64_t* listRaw_ = nullptr;
    uint64_t listPtrWords_ = 0ULL;   //
    int32_t listModel_ = 0;          //
    int32_t listTensorCount_ = 0;    //
    bool listHasZeroDim_ = false;    //
#ifdef CONCATD_EVIDENCE_DUMP
    //
    int32_t sizeBeforeShapeAddr_ = -1;
#endif
};

/*

*/

//
__aicore__ inline int64_t CDCompactPrefix(const __gm__ int64_t* source, int32_t idx)
{
    const uint64_t packed = static_cast<uint64_t>(source[17 + idx / 2]);
    return static_cast<uint32_t>((idx & 1) ? packed >> 32 : packed);
}

__aicore__ inline bool ConcatDCompactFlat(GM_ADDR input, GM_ADDR output,
    const ConcatDBaseTilingData* t, const __gm__ int64_t* packed)
{
    const int64_t n = t->inputNum;
    const int64_t eb = t->elemBytes;
    const int64_t bytes = t->totalBytes;
    if (input == nullptr || output == nullptr ||
        t->ifaceVersion != CONCATD_IFACE_VERSION || t->workspaceBytes != 0 ||
        n < 1 || n > 128 || t->rank < 1 || t->rank > CONCATD_MAX_RANK ||
        t->concatDim < 0 || t->concatDim >= t->rank ||
        (eb != 1 && eb != 2 && eb != 4 && eb != 8) ||
        t->outer != 1 || bytes < 1 || bytes > 1024 * 1024 ||
        t->totalElems < 1 || t->totalElems > bytes ||
        t->totalElems * eb != bytes || t->outputRowElems != t->totalElems ||
        t->inner < 1 || t->inner > t->totalElems ||
        t->totalElems % t->inner != 0 ||
        t->axisLenTotal != t->totalElems / t->inner ||
        t->tileElems < 1 || t->tileElems > 0xffffffffLL / eb ||
        (t->flags & CONCATD_FLAG_GENERIC_PREFIX) == 0 ||
        (t->flags & ~(CONCATD_FLAG_GENERIC_PREFIX | CONCATD_FLAG_ALIGNED_RUNS)) != 0)
        return true;
    const uint32_t tileBytes = static_cast<uint32_t>(t->tileElems * eb);
    if ((tileBytes & 31U) != 0) return true;
    //
    if ((t->flags & CONCATD_FLAG_ALIGNED_RUNS) != 0) return false;
    const __gm__ uint64_t* list = reinterpret_cast<const __gm__ uint64_t*>(input);
    const uint64_t dataOffset = list[0];
    const uint64_t rank = list[1] & 0xffffffffULL;
    //
    if (rank != static_cast<uint64_t>(t->rank) ||
        dataOffset != 8ULL + static_cast<uint64_t>(n) * (rank + 1ULL) * 8ULL)
        return false;
    if (CDCompactPrefix(packed, 0) != 0 ||
        CDCompactPrefix(packed, static_cast<int32_t>(n)) != t->totalElems) return true;
    const int64_t launched = static_cast<int64_t>(GetBlockNum());
    const int64_t core = static_cast<int64_t>(GetBlockIdx());
    if (launched < 1 || t->usedCoreNum < 1 || launched > t->usedCoreNum ||
        core < 0 || core >= launched) return true;
    int64_t owners = launched;
    if (!CDIsAligned32(reinterpret_cast<uint64_t>(output))) {
        if (core != 0) return true;
        owners = 1;
    }
    const int64_t blocks = (bytes + 31) / 32;
    const int64_t base = blocks / owners;
    const int64_t rem = blocks % owners;
    const int64_t first = core * base + CDMin(core, rem);
    int64_t pos = first * 32;
    const int64_t end = CDMin(bytes, (first + base + (core < rem ? 1 : 0)) * 32);
    if (pos >= end) return true;
    int32_t lo = 0;
    int32_t hi = static_cast<int32_t>(n);
    while (lo < hi) {
        const int32_t mid = lo + (hi - lo) / 2;
        if (CDCompactPrefix(packed, mid + 1) * eb <= pos) lo = mid + 1;
        else hi = mid;
    }
    TPipe pipe;
    TQueBind<QuePosition::VECIN, QuePosition::VECOUT, 1> queue;
    //
    pipe.InitBuffer(queue, 3, tileBytes);
    uint64_t lastBlock = 0;
    bool lastValid = false;
    const DataCopyPadExtParams<uint8_t> padding{false, 0, 0, 0};
    for (int32_t idx = lo; idx < n && pos < end; ++idx) {
        const int64_t beginElem = CDCompactPrefix(packed, idx);
        const int64_t nextElem = CDCompactPrefix(packed, idx + 1);
        if (beginElem < 0 || nextElem < beginElem || nextElem > t->totalElems) return true;
        if (beginElem == nextElem) continue;
        const int64_t begin = beginElem * eb;
        const int64_t next = nextElem * eb;
        const uint64_t desc = 1ULL + static_cast<uint64_t>(idx) * (rank + 1ULL);
        const int64_t run = nextElem - beginElem;
        if (pos < begin || pos >= next || run % t->inner != 0 ||
            (list[desc] & 0xffffffffULL) != rank ||
            static_cast<int64_t>(list[desc + 1ULL + t->concatDim]) != run / t->inner)
            return true;
        __gm__ uint8_t* src = reinterpret_cast<__gm__ uint8_t*>(
            list[dataOffset / 8ULL + static_cast<uint64_t>(idx)]);
        if (src == nullptr) return true;
        const int64_t stop = CDMin(end, next);
        while (pos < stop) {
            const uint32_t count = static_cast<uint32_t>(
                CDMin(stop - pos, static_cast<int64_t>(tileBytes)));
            GlobalTensor<uint8_t> source;
            GlobalTensor<uint8_t> target;
            source.SetGlobalBuffer(src + pos - begin, count);
            target.SetGlobalBuffer(output + pos, count);
            LocalTensor<uint8_t> local = queue.AllocTensor<uint8_t>();
            const DataCopyExtParams params{1, count, 0, 0, 0};
            DataCopyPad(local, source, params, padding);
            queue.EnQue(local);
            LocalTensor<uint8_t> ready = queue.DeQue<uint8_t>();
            const uint64_t address = reinterpret_cast<uint64_t>(output) + pos;
            if (lastValid && (address / 32ULL) == lastBlock)
                PipeBarrier<PIPE_MTE3>();
            DataCopyPad(target, ready, params);
            queue.FreeTensor(ready);
            lastBlock = (address + count - 1ULL) / 32ULL;
            lastValid = true;
            pos += count;
        }
    }
    return true;
}

template <uint32_t schMode, bool planMode = false, bool inputMode = false, bool groupMode = false, bool stripeMode = false, bool capacityMode = false, bool inputCapacityMode = false, bool vectorReorderMode = false, bool flatPrefixMode = false, bool uniformFlatMode = false, bool smallGroupedMode = false, bool shortPlanMode = false, bool broadFlatMode = false>
__aicore__ inline void ConcatDRun(GM_ADDR inputValues, GM_ADDR outputData, const ConcatDBaseTilingData* tiling, const int64_t* planPrefix = nullptr)
{
    const int64_t elemBytes = tiling->elemBytes;
#ifdef DTYPE_OUTPUT_DATA
    //
    //
    constexpr int64_t compiledBytes = sizeof(DTYPE_OUTPUT_DATA);
    static_assert(compiledBytes == 1 || compiledBytes == 2 ||
                  compiledBytes == 4 || compiledBytes == 8, "Unsupported payload width");
    if (elemBytes != compiledBytes) {
        return;
    }
    if constexpr (compiledBytes == 1) {
        ConcatDImpl<schMode, uint8_t, planMode, inputMode, groupMode, stripeMode, capacityMode, inputCapacityMode, vectorReorderMode, flatPrefixMode, uniformFlatMode, smallGroupedMode, shortPlanMode, broadFlatMode> op;
        op.Init(inputValues, outputData, tiling, planPrefix);
        op.Process();
    } else if constexpr (compiledBytes == 2) {
        ConcatDImpl<schMode, uint16_t, planMode, inputMode, groupMode, stripeMode, capacityMode, inputCapacityMode, vectorReorderMode, flatPrefixMode, uniformFlatMode, smallGroupedMode, shortPlanMode, broadFlatMode> op;
        op.Init(inputValues, outputData, tiling, planPrefix);
        op.Process();
    } else if constexpr (compiledBytes == 4) {
        ConcatDImpl<schMode, uint32_t, planMode, inputMode, groupMode, stripeMode, capacityMode, inputCapacityMode, vectorReorderMode, flatPrefixMode, uniformFlatMode, smallGroupedMode, shortPlanMode, broadFlatMode> op;
        op.Init(inputValues, outputData, tiling, planPrefix);
        op.Process();
    } else if constexpr (compiledBytes == 8) {
        ConcatDImpl<schMode, uint64_t, planMode, inputMode, groupMode, stripeMode, capacityMode, inputCapacityMode, vectorReorderMode, flatPrefixMode, uniformFlatMode, smallGroupedMode, shortPlanMode, broadFlatMode> op;
        op.Init(inputValues, outputData, tiling, planPrefix);
        op.Process();
    }
#else
    //
    if (elemBytes == 1) {
        ConcatDImpl<schMode, uint8_t, planMode, inputMode, groupMode, stripeMode, capacityMode, inputCapacityMode, vectorReorderMode, flatPrefixMode, uniformFlatMode, smallGroupedMode, shortPlanMode, broadFlatMode> op;
        op.Init(inputValues, outputData, tiling, planPrefix);
        op.Process();
    } else if (elemBytes == 2) {
        ConcatDImpl<schMode, uint16_t, planMode, inputMode, groupMode, stripeMode, capacityMode, inputCapacityMode, vectorReorderMode, flatPrefixMode, uniformFlatMode, smallGroupedMode, shortPlanMode, broadFlatMode> op;
        op.Init(inputValues, outputData, tiling, planPrefix);
        op.Process();
    } else if (elemBytes == 4) {
        ConcatDImpl<schMode, uint32_t, planMode, inputMode, groupMode, stripeMode, capacityMode, inputCapacityMode, vectorReorderMode, flatPrefixMode, uniformFlatMode, smallGroupedMode, shortPlanMode, broadFlatMode> op;
        op.Init(inputValues, outputData, tiling, planPrefix);
        op.Process();
    } else if (elemBytes == 8) {
        ConcatDImpl<schMode, uint64_t, planMode, inputMode, groupMode, stripeMode, capacityMode, inputCapacityMode, vectorReorderMode, flatPrefixMode, uniformFlatMode, smallGroupedMode, shortPlanMode, broadFlatMode> op;
        op.Init(inputValues, outputData, tiling, planPrefix);
        op.Process();
    }
#endif
}
}  //

#endif  //
