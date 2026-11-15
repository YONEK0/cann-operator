/*













*/

#ifndef CONCAT_D_TILING_DATA_H
#define CONCAT_D_TILING_DATA_H

#include <cstdint>

/**/

/**/
#define CONCATD_IFACE_VERSION 2

/**/

/**/
constexpr int64_t CONCATD_BLOCK_BYTES = 32;

/*






*/
constexpr int64_t CONCATD_MAX_RANK = 8;

/**/
/**/
constexpr int64_t CONCATD_FLAG_EMPTY_OUTPUT = 0x1;
/**/
constexpr int64_t CONCATD_FLAG_ALIGNED_RUNS = 0x2;
//
//
constexpr int64_t CONCATD_FLAG_INPUT_CAPACITY = 0x4;
//
constexpr int64_t CONCATD_FLAG_VECTOR_REORDER = 0x8;
//
//
//
constexpr int64_t CONCATD_FLAG_GENERIC_PREFIX = 0x10;
//
//
constexpr int64_t CONCATD_FLAG_GENERIC_GROUP_CERT = 0x20;
//
//
constexpr int64_t CONCATD_FLAG_GENERIC_GROUP16 = 0x40;


/**/
constexpr int64_t CONCATD_ELEM_BYTES_1B = 1;
constexpr int64_t CONCATD_ELEM_BYTES_2B = 2;
constexpr int64_t CONCATD_ELEM_BYTES_4B = 4;
constexpr int64_t CONCATD_ELEM_BYTES_8B = 8;

/**/

/*














*/
struct ConcatDBaseTilingData {
    /**/
    /**/
    int64_t ifaceVersion = 0;
    /**/
    int64_t elemBytes = 0;
    /**/
    int64_t workspaceBytes = 0;

    /**/
    /**/
    int64_t rank = 0;
    /**/
    int64_t concatDim = 0;
    /**/
    int64_t outer = 0;
    /**/
    int64_t inner = 0;
    /**/
    int64_t axisLenTotal = 0;
    /**/
    int64_t outputRowElems = 0;
    /**/
    int64_t totalElems = 0;
    /**/
    int64_t totalBytes = 0;

    /**/
    /**/
    int64_t usedCoreNum = 0;

    /**/
    /**/
    int64_t tileElems = 0;
    /**/
    int64_t tailElems = 0;

    /**/
    /**/
    int64_t flags = 0;
    /**/
    int64_t inputNum = 0;
};
static_assert(sizeof(ConcatDBaseTilingData) == 128, "base tiling must remain 128 bytes");

struct ConcatDTilingData {
    /**/
    /**/
    int64_t ifaceVersion = 0;
    /**/
    int64_t elemBytes = 0;
    /**/
    int64_t workspaceBytes = 0;

    /**/
    /**/
    int64_t rank = 0;
    /**/
    int64_t concatDim = 0;
    /**/
    int64_t outer = 0;
    /**/
    int64_t inner = 0;
    /**/
    int64_t axisLenTotal = 0;
    /**/
    int64_t outputRowElems = 0;
    /**/
    int64_t totalElems = 0;
    /**/
    int64_t totalBytes = 0;

    /**/
    /**/
    int64_t usedCoreNum = 0;

    /**/
    /**/
    int64_t tileElems = 0;
    /**/
    int64_t tailElems = 0;

    /**/
    /**/
    int64_t flags = 0;
    /**/
    int64_t inputNum = 0;
    //
    int64_t planInputNum = 0;
    int64_t planPrefix[65] = {};
};

/**/
static_assert(sizeof(ConcatDTilingData) == 656, "ConcatD tiling ABI changed: update interface-version.txt");

/*
*/
static_assert(__builtin_offsetof(ConcatDTilingData, ifaceVersion) == 0, "ConcatD tiling layout changed");
static_assert(__builtin_offsetof(ConcatDTilingData, elemBytes) == 8, "ConcatD tiling layout changed");
static_assert(__builtin_offsetof(ConcatDTilingData, workspaceBytes) == 16, "ConcatD tiling layout changed");
static_assert(__builtin_offsetof(ConcatDTilingData, rank) == 24, "ConcatD tiling layout changed");
static_assert(__builtin_offsetof(ConcatDTilingData, concatDim) == 32, "ConcatD tiling layout changed");
static_assert(__builtin_offsetof(ConcatDTilingData, outer) == 40, "ConcatD tiling layout changed");
static_assert(__builtin_offsetof(ConcatDTilingData, inner) == 48, "ConcatD tiling layout changed");
static_assert(__builtin_offsetof(ConcatDTilingData, axisLenTotal) == 56, "ConcatD tiling layout changed");
static_assert(__builtin_offsetof(ConcatDTilingData, outputRowElems) == 64, "ConcatD tiling layout changed");
static_assert(__builtin_offsetof(ConcatDTilingData, totalElems) == 72, "ConcatD tiling layout changed");
static_assert(__builtin_offsetof(ConcatDTilingData, totalBytes) == 80, "ConcatD tiling layout changed");
static_assert(__builtin_offsetof(ConcatDTilingData, usedCoreNum) == 88, "ConcatD tiling layout changed");
static_assert(__builtin_offsetof(ConcatDTilingData, tileElems) == 96, "ConcatD tiling layout changed");
static_assert(__builtin_offsetof(ConcatDTilingData, tailElems) == 104, "ConcatD tiling layout changed");
static_assert(__builtin_offsetof(ConcatDTilingData, flags) == 112, "ConcatD tiling layout changed");
static_assert(__builtin_offsetof(ConcatDTilingData, inputNum) == 120, "ConcatD tiling layout changed");


/*






*/
constexpr int64_t CONCATD_GEOM_INT64_MAX = 9223372036854775807LL;
//
constexpr int32_t CONCATD_JOINT_GROUP_INPUTS = 4;
//
constexpr int32_t CONCATD_CAPACITY_GROUP_INPUTS = 1;
//
constexpr int64_t CONCATD_JOINT_GROUP_MAX_ROWS = 4095;
//
constexpr int64_t CONCATD_JOINT_STRIPE_MIN_ROWS = 64;
constexpr int64_t CONCATD_JOINT_STRIPE_MAX_COUNT = 32;

namespace concatd_geom {

/**/
enum Status {
    kOk = 0,
    kErrInvalidParam = 1,   /**/
    kErrRankTooLarge = 2,   /**/
    kErrInvalidConcatDim = 3, /**/
    kErrShapeMismatch = 4,  /**/
    kErrOverflow = 5,       /**/
};

/**/
/**/
/**/

inline bool SafeMul(int64_t a, int64_t b, int64_t &out)
{
    if (a < 0 || b < 0) {
        return false;
    }
    if (a != 0 && b > CONCATD_GEOM_INT64_MAX / a) {
        return false;
    }
    out = a * b;
    return true;
}

inline bool SafeAdd(int64_t a, int64_t b, int64_t &out)
{
    if (a < 0 || b < 0) {
        return false;
    }
    if (b > CONCATD_GEOM_INT64_MAX - a) {
        return false;
    }
    out = a + b;
    return true;
}

/**/
/**/
/**/

/**/
inline int64_t NormalizeRank(int64_t dimNum)
{
    return (dimNum <= 0) ? 1 : dimNum;
}

/*












*/
inline int64_t FillNormalizedDims(const int64_t *srcDims, int64_t srcDimNum, int64_t *dstDims,
                                  int64_t dstCapacity)
{
    if (dstDims == nullptr || dstCapacity < 1) {
        return 0;
    }
    if (srcDimNum <= 0) {
        dstDims[0] = 1; /**/
        return 1;
    }
    if (srcDims == nullptr || srcDimNum > dstCapacity) {
        return 0;
    }
    for (int64_t k = 0; k < srcDimNum; ++k) {
        dstDims[k] = srcDims[k];
    }
    return srcDimNum;
}

/*




*/
inline bool NormalizeConcatDim(int64_t attr, int64_t rank, int64_t &out)
{
    int64_t dim = attr;
    if (dim < 0) {
        dim += rank;
    }
    if (dim < 0 || dim >= rank) {
        return false;
    }
    out = dim;
    return true;
}

/*






*/
inline Status ComputeOuterInner(const int64_t *dims, int64_t rank, int64_t concatDim, int64_t &outer, int64_t &inner)
{
    outer = 1;
    inner = 1;
    if (dims == nullptr || rank < 1 || concatDim < 0 || concatDim >= rank) {
        return kErrInvalidParam;
    }
    for (int64_t k = 0; k < concatDim; ++k) {
        if (dims[k] < 0 || !SafeMul(outer, dims[k], outer)) {
            return kErrOverflow;
        }
    }
    for (int64_t k = concatDim + 1; k < rank; ++k) {
        if (dims[k] < 0 || !SafeMul(inner, dims[k], inner)) {
            return kErrOverflow;
        }
    }
    return kOk;
}

/*


*/
inline Status ComputeElems(const int64_t *dims, int64_t rank, int64_t &elems)
{
    elems = 1;
    if (dims == nullptr || rank < 1) {
        return kErrInvalidParam;
    }
    for (int64_t k = 0; k < rank; ++k) {
        if (dims[k] < 0 || !SafeMul(elems, dims[k], elems)) {
            return kErrOverflow;
        }
    }
    return kOk;
}

/*




*/
inline Status ComputeRunLen(int64_t elems, int64_t axisLen, int64_t inner, int64_t &runLen)
{
    runLen = 0;
    if (elems < 0 || axisLen < 0 || inner < 0) {
        return kErrInvalidParam;
    }
    if (elems == 0) {
        return kOk; /**/
    }
    if (!SafeMul(axisLen, inner, runLen)) {
        return kErrOverflow;
    }
    return kOk;
}

/*


*/
inline bool RunBytesAligned(int64_t runLen, int64_t elemBytes)
{
    if (runLen < 0 || elemBytes <= 0) {
        return false;
    }
    int64_t bytes = 0;
    if (!SafeMul(runLen, elemBytes, bytes)) {
        return false;
    }
    return (bytes % CONCATD_BLOCK_BYTES) == 0;
}

/**/
/**/
/**/

/*




*/
inline Status ComputeUsedCoreNum(int64_t coreNum, int64_t totalElems, int64_t elemBytes, int64_t &usedCoreNum)
{
    usedCoreNum = 1;
    if (coreNum <= 0) {
        return kErrInvalidParam; /**/
    }
    if (totalElems == 0) {
        return kOk; /**/
    }
    if (elemBytes <= 0) {
        return kErrInvalidParam;
    }
    int64_t totalBytes = 0;
    if (!SafeMul(totalElems, elemBytes, totalBytes)) {
        return kErrOverflow;
    }
    const int64_t totalBlocks = (totalBytes + CONCATD_BLOCK_BYTES - 1) / CONCATD_BLOCK_BYTES;
    usedCoreNum = (coreNum < totalBlocks) ? coreNum : totalBlocks;
    if (usedCoreNum < 1) {
        return kErrInvalidParam;
    }
    return kOk;
}

/*









*/
inline void CoreBlockRange(int64_t coreIdx, int64_t usedCoreNum, int64_t totalBlocks, int64_t &startBlock,
                           int64_t &endBlock)
{
    startBlock = 0;
    endBlock = 0;
    if (usedCoreNum <= 0 || totalBlocks <= 0 || coreIdx < 0 || coreIdx >= usedCoreNum) {
        return;
    }
    const int64_t base = totalBlocks / usedCoreNum;
    const int64_t rem = totalBlocks % usedCoreNum;
    startBlock = coreIdx * base + ((coreIdx < rem) ? coreIdx : rem);
    const int64_t blockCount = base + ((coreIdx < rem) ? 1 : 0);
    endBlock = startBlock + blockCount;
}

/*


*/
inline void CoreElemRange(int64_t coreIdx, int64_t usedCoreNum, int64_t totalBlocks, int64_t alignElems,
                          int64_t totalElems, int64_t &startElem, int64_t &endElem)
{
    startElem = 0;
    endElem = 0;
    if (alignElems <= 0 || totalElems <= 0) {
        return;
    }
    int64_t startBlock = 0;
    int64_t endBlock = 0;
    CoreBlockRange(coreIdx, usedCoreNum, totalBlocks, startBlock, endBlock);
    startElem = startBlock * alignElems;
    endElem = endBlock * alignElems;
    if (endElem > totalElems) {
        endElem = totalElems;
    }
}

/**/
/**/
/**/

/*










*/
inline Status ComputeTileElems(int64_t ubSize, int64_t elemBytes, int64_t bufferCount, int64_t budgetPercent,
                               int64_t &tileElems)
{
    tileElems = 0;
    if (ubSize <= 0 || elemBytes <= 0 || bufferCount <= 0 || budgetPercent <= 0 || budgetPercent > 100) {
        return kErrInvalidParam; /**/
    }
    if (elemBytes != CONCATD_ELEM_BYTES_1B && elemBytes != CONCATD_ELEM_BYTES_2B &&
        elemBytes != CONCATD_ELEM_BYTES_4B && elemBytes != CONCATD_ELEM_BYTES_8B) {
        return kErrInvalidParam;
    }
    int64_t budget = 0;
    if (!SafeMul(ubSize, budgetPercent, budget)) {
        return kErrOverflow;
    }
    budget /= 100;

    int64_t bytesPerTile = 0;
    if (!SafeMul(bufferCount, elemBytes, bytesPerTile)) {
        return kErrOverflow;
    }
    if (budget < bytesPerTile) {
        return kErrInvalidParam; /**/
    }
    const int64_t rawElems = budget / bytesPerTile;
    const int64_t alignElems = CONCATD_BLOCK_BYTES / elemBytes;
    int64_t aligned = (rawElems / alignElems) * alignElems;
    if (aligned < alignElems) {
        aligned = alignElems;
    }
    int64_t tileBytes = 0;
    if (!SafeMul(aligned, elemBytes, tileBytes)) {
        return kErrOverflow;
    }
    if (tileBytes > budget) {
        return kErrInvalidParam;
    }
    tileElems = aligned;
    return kOk;
}

/**/
/**/
/**/

/*




*/
inline Status ComputeOutputGeometry(int64_t axisLenTotal, int64_t inner, int64_t outer, int64_t elemBytes,
                                    int64_t &outputRowElems, int64_t &totalElems, int64_t &totalBytes)
{
    outputRowElems = 0;
    totalElems = 0;
    totalBytes = 0;
    if (axisLenTotal < 0 || inner < 0 || outer < 0 || elemBytes <= 0) {
        return kErrInvalidParam;
    }
    if (!SafeMul(axisLenTotal, inner, outputRowElems)) {
        return kErrOverflow;
    }
    if (!SafeMul(outer, outputRowElems, totalElems)) {
        return kErrOverflow;
    }
    if (!SafeMul(totalElems, elemBytes, totalBytes)) {
        return kErrOverflow;
    }
    return kOk;
}

} //

#endif /**/
