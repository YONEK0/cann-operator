/*!
 * \file confusion_transpose_d_tiling.cpp
 * \brief ConfusionTransposeD Host Tiling (V4: slim leaves, TiledM BMNC, multi-axis groups, multi-plane GeneralContig).
 */

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/confusion_transpose_d_tiling_data.h"
#include "../op_kernel/confusion_transpose_d_tiling_key.h"

namespace confusion_transpose_d {

constexpr size_t kMaxRank = 8;
constexpr uint64_t kUbMaskReserve = 512ULL;

struct ShapePlan {
    std::vector<int64_t> outputShape;
    std::vector<int64_t> transposeShape;
    std::vector<int64_t> permutation;
    std::vector<int64_t> outputDims;
    std::vector<int64_t> inputStrides;
    int64_t totalNum = 0;
    bool dynamic = false;
};

inline int64_t CeilDiv(int64_t a, int64_t b)
{
    return a / b + (a % b != 0 ? 1 : 0);
}

inline int64_t AlignUp(int64_t x, int64_t a)
{
    return CeilDiv(x, a) * a;
}

inline uint64_t AlignUpU64(uint64_t x, uint64_t a)
{
    return ((x + a - 1ULL) / a) * a;
}

inline int64_t GcdI64(int64_t a, int64_t b)
{
    while (b != 0) {
        int64_t t = a % b;
        a = b;
        b = t;
    }
    return a > 0 ? a : 1;
}

inline int64_t BankSafePitch(int64_t rawBytes)
{
    int64_t p = AlignUp(rawBytes, 32);
    if (p >= 64 && (p & 63) == 0) {
        p += 32;
    }
    return p;
}

inline int64_t BankSafePitchB32Dst(int64_t rawBytes)
{
    int64_t p = AlignUp(rawBytes, 32);
    // SetVaDst16B32 accesses (m*p, m*p+32) for m=0..7 -> all 16 banks distinct iff (p/32)%4 == 2 (p%128 == 64)!
    const int64_t rem = p & 127;
    if (rem == 0) p += 64;
    else if (rem == 32) p += 32;
    else if (rem == 96) p += 96;
    return p;
}

inline uint32_t PackMeta0(uint32_t rank, uint32_t elemShift, uint32_t innerAxis,
                          uint32_t subMode, uint32_t flag0, uint32_t flag1, uint32_t blockDim)
{
    return (rank & 0xFU) |
           ((elemShift & 0x3U) << 4) |
           ((innerAxis & 0xFU) << 6) |
           ((subMode & 0xFU) << 10) |
           ((flag0 & 0x1U) << 14) |
           ((flag1 & 0x1U) << 15) |
           ((blockDim & 0xFFFFU) << 16);
}

inline uint32_t CalcBlockDim(int64_t totalBytes, int64_t taskNum, int64_t coreNum,
                             int64_t minBytesPerCore, int64_t singleCoreThreshold = 6144)
{
    if (taskNum <= 1 || totalBytes <= singleCoreThreshold) {
        return 1U;
    }
    int64_t byBytes = CeilDiv(totalBytes, minBytesPerCore);
    int64_t bd = std::min<int64_t>(coreNum, std::min<int64_t>(taskNum, byBytes));
    return static_cast<uint32_t>(std::max<int64_t>(1, bd));
}

inline bool ShapeElementCount(const std::vector<int64_t>& shape, bool allowUnknown,
                              int64_t& count, bool& dynamic, std::string& error)
{
    bool hasZero = false;
    dynamic = false;
    for (const int64_t dim : shape) {
        if (dim < 0) {
            if (dim != -1 || !allowUnknown) {
                error = "input dimensions must be nonnegative at tiling time";
                return false;
            }
            dynamic = true;
        }
        hasZero = hasZero || dim == 0;
    }
    if (hasZero) {
        count = 0;
        return true;
    }
    count = 1;
    for (const int64_t dim : shape) {
        if (dim > 0) {
            if (count > std::numeric_limits<int64_t>::max() / dim) {
                error = "tensor element count exceeds int64 range";
                return false;
            }
            count *= dim;
        }
    }
    if (dynamic) {
        count = -1;
    }
    return true;
}

inline bool ResolveReshape(const std::vector<int64_t>& requested, int64_t totalNum,
                           std::vector<int64_t>& resolved, std::string& error)
{
    resolved = requested;
    int64_t inferredAxis = -1;
    bool hasZero = false;
    for (size_t i = 0; i < requested.size(); ++i) {
        const int64_t dim = requested[i];
        if (dim == -1) {
            if (inferredAxis != -1) {
                error = "shape may contain at most one inferred dimension";
                return false;
            }
            inferredAxis = static_cast<int64_t>(i);
        } else if (dim < 0) {
            error = "shape dimensions must be nonnegative or -1";
            return false;
        }
        hasZero = hasZero || dim == 0;
    }
    int64_t knownProduct = hasZero ? 0 : 1;
    if (!hasZero) {
        for (const int64_t dim : requested) {
            if (dim > 0) {
                if (knownProduct > std::numeric_limits<int64_t>::max() / dim) {
                    error = "reshape element count exceeds int64 range";
                    return false;
                }
                knownProduct *= dim;
            }
        }
    }
    if (inferredAxis >= 0) {
        if (knownProduct == 0) {
            error = "cannot infer a reshape dimension when known dimensions multiply to zero";
            return false;
        }
        if (totalNum >= 0) {
            if (totalNum % knownProduct != 0) {
                error = "reshape dimensions do not divide the input element count";
                return false;
            }
            resolved[static_cast<size_t>(inferredAxis)] = totalNum / knownProduct;
        }
    } else if (totalNum >= 0 && knownProduct != totalNum) {
        error = "reshape must preserve the input element count";
        return false;
    }
    return true;
}

inline bool NormalizePermutation(const std::vector<int64_t>& requested, size_t rank,
                                 std::vector<int64_t>& permutation, std::string& error)
{
    if (requested.size() != rank) {
        error = "perm length must equal the rank of the tensor being transposed";
        return false;
    }
    permutation.resize(rank);
    std::vector<bool> seen(rank, false);
    for (size_t i = 0; i < rank; ++i) {
        int64_t axis = requested[i];
        if (axis < 0) {
            axis += static_cast<int64_t>(rank);
        }
        if (axis < 0 || axis >= static_cast<int64_t>(rank) || seen[static_cast<size_t>(axis)]) {
            error = "perm must contain each axis exactly once";
            return false;
        }
        permutation[i] = axis;
        seen[static_cast<size_t>(axis)] = true;
    }
    return true;
}

inline bool BuildShapePlan(const std::vector<int64_t>& inputShape,
                           const std::vector<int64_t>& permutation,
                           const std::vector<int64_t>& reshapeShape, bool transposeFirst,
                           ShapePlan& plan, std::string& error)
{
    plan = ShapePlan{};
    error.clear();
    if (inputShape.size() > kMaxRank || permutation.size() > kMaxRank || reshapeShape.size() > kMaxRank) {
        error = "ConfusionTransposeD supports at most eight dimensions";
        return false;
    }
    if (!ShapeElementCount(inputShape, false, plan.totalNum, plan.dynamic, error)) {
        return false;
    }
    std::vector<int64_t> resolvedShape;
    if (!ResolveReshape(reshapeShape, plan.totalNum, resolvedShape, error)) {
        return false;
    }
    plan.transposeShape = transposeFirst ? inputShape : resolvedShape;
    if (!NormalizePermutation(permutation, plan.transposeShape.size(), plan.permutation, error)) {
        return false;
    }
    plan.outputDims.resize(plan.permutation.size());
    plan.inputStrides.assign(plan.permutation.size(), 0);
    std::vector<int64_t> strides(plan.permutation.size(), 0);
    if (plan.totalNum > 0) {
        int64_t stride = 1;
        for (size_t i = plan.transposeShape.size(); i > 0; --i) {
            strides[i - 1] = stride;
            stride *= plan.transposeShape[i - 1];
        }
    }
    for (size_t i = 0; i < plan.permutation.size(); ++i) {
        const size_t axis = static_cast<size_t>(plan.permutation[i]);
        plan.outputDims[i] = plan.transposeShape[axis];
        plan.inputStrides[i] = strides[axis];
    }
    plan.outputShape = transposeFirst ? resolvedShape : plan.outputDims;
    return true;
}

inline int64_t PreferredMatTile(int64_t dim, int64_t maxTile)
{
    int64_t t = 16;
    while (t < dim && t < maxTile) {
        t *= 2;
    }
    return t;
}

// Zero-division odometer fills gather byte-offsets for axes [startAxis .. gRank-1] directly into dst!
inline void FillOdometerOffsets(int64_t gRank, int64_t startAxis, const int64_t* gDims,
                                const int64_t* gStridesScaled, int64_t groupElems, uint32_t* dst)
{
    // Extend complete suffixes by translation. The outermost axis may be a prefix.
    const int64_t last = gRank - 1;
    uint32_t count = static_cast<uint32_t>(gDims[last]);
    const uint32_t stride = static_cast<uint32_t>(gStridesScaled[last]);
    for (uint32_t j = 0; j < count; ++j) dst[j] = j * stride;
    for (int64_t a = last - 1; a >= startAxis && count < groupElems; --a) {
        const uint32_t extent = static_cast<uint32_t>(std::min<int64_t>(gDims[a], groupElems / count));
        uint32_t done = 1;
        while (done < extent) {
            const uint32_t copies = std::min(done, extent - done);
            const uint32_t add = done * static_cast<uint32_t>(gStridesScaled[a]);
            uint32_t* out = dst + done * count;
            for (uint32_t j = 0; j < copies * count; ++j) out[j] = dst[j] + add;
            done += copies;
        }
        count *= extent;
    }
}

inline bool PlanTiling(const ShapePlan& plan, int64_t elementBytes, int64_t coreNum,
                       uint64_t ubBytes, uint64_t rawCapacity, uint8_t* rawBytes,
                       uint32_t& dataSizeOut, uint32_t& blockDim, uint32_t& schMode,
                       std::string& error)
{
    auto& td = *reinterpret_cast<ConfusionTransposeDTilingData*>(rawBytes);
    td = ConfusionTransposeDTilingData{};
    dataSizeOut = sizeof(ConfusionTransposeDTilingData);
    blockDim = 1U;
    schMode = CTD_TPL_IDENTITY;
    error.clear();

    if (plan.dynamic || plan.totalNum < 0 || plan.outputDims.size() > CONFUSION_TRANSPOSE_MAX_DIMS ||
        plan.outputDims.size() != plan.inputStrides.size()) {
        error = "invalid static shape plan";
        return false;
    }
    uint32_t elemShift = 0;
    if (elementBytes == 1) elemShift = 0;
    else if (elementBytes == 2) elemShift = 1;
    else if (elementBytes == 4) elemShift = 2;
    else if (elementBytes == 8) elemShift = 3;
    else {
        error = "unsupported element byte width";
        return false;
    }
    if (coreNum <= 0 || ubBytes < 32768ULL) {
        error = "invalid platform info";
        return false;
    }
    if (plan.totalNum > std::numeric_limits<int64_t>::max() / elementBytes) {
        error = "byte count overflow";
        return false;
    }

    const int64_t totalBytes = plan.totalNum * elementBytes;
    td.totalNum = static_cast<uint64_t>(plan.totalNum);
    td.totalBytes32 = (totalBytes <= static_cast<int64_t>(UINT32_MAX))
                      ? static_cast<uint32_t>(totalBytes) : 0U;

    // -------------------------------------------------------------------------
    // 0. Empty tensor -> TPL_IDENTITY immediate return
    // -------------------------------------------------------------------------
    if (plan.totalNum == 0) {
        schMode = CTD_TPL_IDENTITY;
        blockDim = 1U;
        td.totalBytes32 = 0U;
        td.aux0 = 0ULL;
        td.meta0 = PackMeta0(1, elemShift, 0, 0, 0, 0, 1);
        return true;
    }

    // -------------------------------------------------------------------------
    // Canonical axis normalization: strip dim==1, merge adjacent contiguous axes
    // -------------------------------------------------------------------------
    int64_t rank = 0;
    int64_t outDims[CONFUSION_TRANSPOSE_MAX_DIMS] = {};
    int64_t inStrides[CONFUSION_TRANSPOSE_MAX_DIMS] = {};
    for (size_t i = 0; i < plan.outputDims.size(); ++i) {
        const int64_t d = plan.outputDims[i];
        const int64_t s = plan.inputStrides[i];
        if (d <= 0 || s <= 0) {
            error = "nonpositive dim/stride";
            return false;
        }
        if (d == 1) continue;
        if (rank > 0 && inStrides[rank - 1] == d * s) {
            outDims[rank - 1] *= d;
            inStrides[rank - 1] = s;
        } else {
            outDims[rank] = d;
            inStrides[rank] = s;
            ++rank;
        }
    }
    if (rank == 0) {
        rank = 1;
        outDims[0] = 1;
        inStrides[0] = 1;
    }
    for (int64_t i = 0; i < rank; ++i) {
        td.outDims[i] = outDims[i];
        td.inputStrides[i] = inStrides[i];
    }

    // -------------------------------------------------------------------------
    // 1. Identity / Pure Reshape (rank == 1)
    //    <= 12 KiB (1-core): ultra-slim ~416B pure leaf CTD_TPL_IDENTITY
    //    >  12 KiB (multi-core): CTD_TPL_IDENTITY subMode=2 -> noinline RunIdentityMultiCore!
    // -------------------------------------------------------------------------
    if (rank == 1 && inStrides[0] == 1) {
        td.aux0 = static_cast<uint64_t>(totalBytes);
        schMode = CTD_TPL_IDENTITY;
        if (totalBytes <= 12288) {
            blockDim = 1U;
            td.meta0 = PackMeta0(1, elemShift, 0, 0, 0, 0, 1U);
        } else {
            if (totalBytes <= 98304 && ubBytes >= 98304) {
                blockDim = static_cast<uint32_t>(std::min<int64_t>(coreNum, CeilDiv(totalBytes, 8192)));
                td.meta0 = PackMeta0(1, elemShift, 0, 1U, 0, 0, blockDim);
                td.p0 = static_cast<uint32_t>(AlignUp(CeilDiv(totalBytes, blockDim), 512));
                dataSizeOut = 32U;
                return true;
            }
            const int64_t nBlks32 = CeilDiv(totalBytes, 32);
            const int64_t minBpcId = (totalBytes <= 24576) ? 4096 : 8192;
            blockDim = CalcBlockDim(totalBytes, nBlks32, coreNum, minBpcId, 12288);
            td.meta0 = PackMeta0(1, elemShift, 0, 2U /*IDENTITY_MC*/, 0, 0, blockDim);
        }
        return true;
    }

    const int64_t lastAxis = rank - 1;
    const bool hasContigSuffix = (inStrides[lastAxis] == 1);
    const int64_t contigBytes = hasContigSuffix ? (outDims[lastAxis] * elementBytes) : 0;
    const bool isPlaneBMNC = hasContigSuffix && (rank >= 3) &&
                             (inStrides[rank - 3] == outDims[lastAxis]) &&
                             (inStrides[rank - 2] == outDims[rank - 3] * outDims[lastAxis]);

    // -------------------------------------------------------------------------
    // 2. Aligned Block-Matrix [..., M, N, C] -> [..., N, M, C], C_bytes % 32 == 0
    //    AND Whole-UB General 32B-Aligned ND (<= 16 KiB, ANY rank 2..8!)
    //    -> CTD_TPL_BLOCK_ALIGNED (single-cache-line fast path!)
    // -------------------------------------------------------------------------
    // Consecutive output planes are packed in UB by the cheaper input walk.
    if (rank == 3 && isPlaneBMNC && contigBytes >= 32 && contigBytes <= 4096 &&
        (contigBytes % 32 == 0 || contigBytes >= 256) &&
        totalBytes > 16384 && totalBytes <= INT32_MAX && ubBytes >= 16384 && outDims[1] <= 4095) {
        const int64_t pitch = AlignUp(contigBytes, 32), plane = outDims[1] * pitch;
        // An aligned record may use a larger band and one contiguous store.
        const int64_t target = (contigBytes % 32 == 0 ? 16384 : 8192) / plane;
        if (target >= 2) {
            const int64_t count = CeilDiv(outDims[0], target);
            const int64_t band = CeilDiv(outDims[0], count);
            if (count <= coreNum && std::min(band, outDims[1]) <= 8) {
                blockDim = static_cast<uint32_t>(count);
                schMode = CTD_TPL_MAT_B64_GEN;
                td.meta0 = PackMeta0(rank, elemShift, lastAxis, 3U, 0, 0, blockDim);
                td.totalBytes32 = static_cast<uint32_t>(outDims[0]);
                td.p0 = static_cast<uint32_t>(outDims[1]);
                td.p1 = static_cast<uint32_t>(contigBytes);
                td.p2 = static_cast<uint32_t>(band);
                td.p3 = static_cast<uint32_t>(plane);
                dataSizeOut = 32U;
                return true;
            }
        }
    }
    if (isPlaneBMNC && (contigBytes % 32 == 0) && contigBytes <= 49152) {
        const int64_t C = outDims[lastAxis];
        const int64_t M = outDims[rank - 2];
        const int64_t N = outDims[rank - 3];
        const int64_t CBlks = contigBytes / 32;
        const int64_t outerRank = rank - 3;
        int64_t planes = 1;
        for (int64_t a = 0; a < outerRank; ++a) planes *= outDims[a];
        const bool outerContig = (outerRank == 0) ||
                                 (outerRank == 1 && inStrides[0] == M * N * C);

        // Ultra-fast single-core whole-tensor leaf (<= 16 KiB aligned BMNC)
        if (outerContig && totalBytes <= 16384 && M <= 4095 && N <= 4095 &&
            static_cast<uint64_t>(totalBytes) * 2ULL <= ubBytes) {
            schMode = CTD_TPL_BLOCK_ALIGNED;
            blockDim = 1U;
            td.p0 = static_cast<uint32_t>(planes);
            td.p1 = static_cast<uint32_t>(M);
            td.p2 = static_cast<uint32_t>(N);
            td.p3 = static_cast<uint32_t>(CBlks);
            td.meta0 = PackMeta0(static_cast<uint32_t>(rank), elemShift, 0, 0 /*BMNC*/, 1 /*whole*/, 1, blockDim);
            return true;
        }

        // General double-buffered tiled Block-Matrix (2 in + 2 out <= ubBytes -> 1 buf <= 48 KiB)
        const int64_t maxTileBytes = std::min<int64_t>(49152, static_cast<int64_t>(ubBytes / 4));
        const int64_t maxElemsMN = maxTileBytes / contigBytes;
        if (maxElemsMN >= 1) {
            int64_t tM = 1;
            int64_t tN = 1;
            if (M <= 4095 && N <= 4095 && M <= maxElemsMN && N <= maxElemsMN / M) {
                tM = M;
                tN = N;
            } else if (M <= maxElemsMN && M <= 4095 && (M * M <= maxElemsMN || N > maxElemsMN)) {
                tM = M;
                tN = std::min<int64_t>(N, std::min<int64_t>(4095, maxElemsMN / tM));
            } else if (N <= maxElemsMN && N <= 4095 && N * N <= maxElemsMN) {
                tN = N;
                tM = std::min<int64_t>(M, std::min<int64_t>(4095, maxElemsMN / tN));
            } else {
                tM = 1;
                while ((tM * 2) * (tM * 2) <= maxElemsMN && (tM * 2) <= M && (tM * 2) <= 4095) {
                    tM *= 2;
                }
                if (CBlks == 1 && tM >= 32 && N >= 32) {
                    tM = 16;
                }
                tN = std::min<int64_t>(N, std::min<int64_t>(4095, maxElemsMN / tM));
            }

            const int64_t desiredCores = CalcBlockDim(totalBytes, totalBytes / contigBytes, coreNum, 8192, 16384);
            int64_t nMTiles = CeilDiv(M, tM);
            int64_t nNTiles = CeilDiv(N, tN);
            int64_t tasks = planes * nMTiles * nNTiles;
            if (tasks < desiredCores) {
                if (tN >= tM && tN > 4) {
                    int64_t needN = CeilDiv(desiredCores, planes * nMTiles);
                    int64_t newTN = std::max<int64_t>(4, CeilDiv(N, needN));
                    if (newTN < tN) {
                        tN = newTN;
                        nNTiles = CeilDiv(N, tN);
                        tasks = planes * nMTiles * nNTiles;
                    }
                } else if (tM > 4) {
                    int64_t needM = CeilDiv(desiredCores, planes * nNTiles);
                    int64_t newTM = std::max<int64_t>(4, CeilDiv(M, needM));
                    if (newTM < tM) {
                        tM = newTM;
                        nMTiles = CeilDiv(M, tM);
                        tasks = planes * nMTiles * nNTiles;
                    }
                }
            }

            // Wave-balancing for wide small-wave BMNC (waves <= 4, CBlks >= 8): shrink split axis when it strictly lowers max rows/core!
            if (contigBytes >= 256 && tasks > desiredCores && (tasks % desiredCores) != 0) {
                const int64_t waves = CeilDiv(tasks, desiredCores);
                if (waves <= 4) {
                    if (tM >= tN && tM > 4 && tM < M) {
                        const int64_t wantMTiles = CeilDiv(waves * desiredCores, planes * nNTiles);
                        const int64_t cand = std::max<int64_t>(4, CeilDiv(M, wantMTiles));
                        if (cand < tM && cand * contigBytes >= 512) {
                            const int64_t newMTiles = CeilDiv(M, cand);
                            const int64_t newTasks = planes * newMTiles * nNTiles;
                            const int64_t newWaves = CeilDiv(newTasks, desiredCores);
                            if (newWaves * cand < waves * tM) {
                                tM = cand;
                                nMTiles = newMTiles;
                                tasks = newTasks;
                            }
                        }
                    } else if (tN > 4 && tN < N) {
                        const int64_t wantNTiles = CeilDiv(waves * desiredCores, planes * nMTiles);
                        const int64_t cand = std::max<int64_t>(4, CeilDiv(N, wantNTiles));
                        if (cand < tN && cand * contigBytes >= 512) {
                            const int64_t newNTiles = CeilDiv(N, cand);
                            const int64_t newTasks = planes * nMTiles * newNTiles;
                            const int64_t newWaves = CeilDiv(newTasks, desiredCores);
                            if (newWaves * cand < waves * tN) {
                                tN = cand;
                                nNTiles = newNTiles;
                                tasks = newTasks;
                            }
                        }
                    }
                }
            }

            if (nMTiles <= static_cast<int64_t>(UINT32_MAX) &&
                nNTiles <= static_cast<int64_t>(UINT32_MAX)) {
                schMode = CTD_TPL_BLOCK_ALIGNED;
                blockDim = CalcBlockDim(totalBytes, tasks, coreNum, 8192, 16384);
                const bool fastContig32 = outerContig &&
                                          tasks <= static_cast<int64_t>(UINT32_MAX) &&
                                          M <= static_cast<int64_t>(UINT32_MAX) &&
                                          N <= static_cast<int64_t>(UINT32_MAX);
                td.totalBytes32 = fastContig32 ? static_cast<uint32_t>(tasks) : 0U;
                td.p0 = (static_cast<uint32_t>(tM) & 0xFFFU) |
                        ((static_cast<uint32_t>(tN) & 0xFFFU) << 12) |
                        ((static_cast<uint32_t>(outerRank) & 0xFU) << 24);
                td.p1 = static_cast<uint32_t>(CBlks);
                td.p2 = static_cast<uint32_t>(nMTiles);
                td.p3 = static_cast<uint32_t>(nNTiles);
                td.p4 = fastContig32 ? static_cast<uint32_t>(M) : 0U;
                td.p5 = fastContig32 ? static_cast<uint32_t>(N) : 0U;
                td.taskNum = static_cast<uint64_t>(tasks);
                td.aux0 = static_cast<uint64_t>(M);
                td.aux1 = static_cast<uint64_t>(N);
                for (int64_t a = 0; a < outerRank; ++a) {
                    td.inputStrides[a] = inStrides[a] * elementBytes;
                }
                const bool use32BVec = (CBlks == 1) && (tM * tN >= 256) &&
                                       (tM * tN * 32 <= static_cast<int64_t>(ubBytes / 4)) &&
                                       (std::min(tM, tN) >= 2) && (std::min(tM, tN) <= 31);
                td.meta0 = PackMeta0(static_cast<uint32_t>(rank), elemShift, 0,
                                     use32BVec ? 2U : 0U,
                                     0 /*tiled*/, fastContig32 ? 1U : 0U, blockDim);
                return true;
            }
        }
    }

    // 2a. Aligned 5D QKV [B, S, Q, H, C] -> [Q, B, H, S, C], 4D HBS [B, S, H, C] -> [H, B, S, C],
    //     AND 4D 2103 [A, B, D, C] -> [D, B, A, C]:
    //     Wide 1D/2D contiguous loads + in-UB block transpose + wide 2D stores -> 2-3x faster than GeneralContig!
    if (hasContigSuffix && (contigBytes % 32 == 0) && contigBytes <= 49152 && (rank == 4 || rank == 5)) {
        const int64_t C = outDims[lastAxis];
        int64_t Q = 0, B = 0, H = 0, S = 0;
        bool isQkvAligned = false;
        bool is2103Aligned = false;
        if (rank == 5 &&
            inStrides[2] == C &&
            inStrides[0] == outDims[2] * C &&
            inStrides[3] == outDims[0] * outDims[2] * C &&
            inStrides[1] == outDims[3] * outDims[0] * outDims[2] * C) {
            Q = outDims[0]; B = outDims[1]; H = outDims[2]; S = outDims[3];
            isQkvAligned = true;
        } else if (rank == 4 &&
                   inStrides[0] == C &&
                   inStrides[2] == outDims[0] * C &&
                   inStrides[1] == outDims[2] * outDims[0] * C) {
            Q = 1; B = outDims[1]; H = outDims[0]; S = outDims[2];
            isQkvAligned = true;
        } else if (rank == 4 &&
                   inStrides[0] == C &&
                   inStrides[1] == outDims[0] * C &&
                   inStrides[2] == outDims[1] * outDims[0] * C) {
            Q = 1; B = outDims[1]; H = outDims[0]; S = outDims[2];
            is2103Aligned = true;
        }
        const int64_t N = Q * H;
        const int64_t CBlks = contigBytes / 32;
        const bool stride2103Ok = !is2103Aligned ||
            (((B - 1) * N * contigBytes <= static_cast<int64_t>(UINT32_MAX)) &&
             (B * S * contigBytes <= static_cast<int64_t>(UINT32_MAX)));
        if ((isQkvAligned || is2103Aligned) && stride2103Ok && Q <= 65535 && H <= 65535 && N >= 2 && N <= 4095 &&
            S >= 2 && S <= static_cast<int64_t>(UINT32_MAX) &&
            B <= static_cast<int64_t>(UINT32_MAX) && CBlks <= 65535) {
            const int64_t maxTileBytes = std::min<int64_t>(49152, static_cast<int64_t>(ubBytes / 4));
            int64_t maxTM = std::min<int64_t>(S, std::min<int64_t>(4095, maxTileBytes / (N * contigBytes)));
            if (CBlks == 1 && N > 31 && maxTM > 31) {
                maxTM = 31;
            }
            if (maxTM >= 2) {
                int64_t tM = maxTM;
                if (CBlks == 1 && tM > 16 && B * CeilDiv(S, 16) >= coreNum) {
                    tM = 16;
                }
                const int64_t targetCores = CalcBlockDim(totalBytes, B * S, coreNum, 8192, 16384);
                if (B * CeilDiv(S, tM) < targetCores && tM > 2) {
                    const int64_t needMT = CeilDiv(targetCores, B);
                    tM = std::max<int64_t>(2, CeilDiv(S, needMT));
                    if (tM > maxTM) tM = maxTM;
                }
                const int64_t nMTiles = CeilDiv(S, tM);
                const int64_t tasks = B * nMTiles;
                if (tasks <= static_cast<int64_t>(UINT32_MAX) && nMTiles <= static_cast<int64_t>(UINT32_MAX)) {
                    schMode = CTD_TPL_BLOCK_ALIGNED;
                    blockDim = CalcBlockDim(totalBytes, tasks, coreNum, 8192, 16384);
                    const bool useVec32B = (CBlks == 1) && (tM * N >= 64) && (std::min(tM, N) <= 31);
                    td.totalBytes32 = static_cast<uint32_t>(tasks);
                    td.p0 = static_cast<uint32_t>(tM) | (static_cast<uint32_t>(CBlks) << 16);
                    td.p1 = static_cast<uint32_t>(Q) | (static_cast<uint32_t>(H) << 16);
                    td.p2 = static_cast<uint32_t>(S);
                    td.p3 = static_cast<uint32_t>(B);
                    td.p4 = static_cast<uint32_t>(nMTiles);
                    td.p5 = useVec32B ? 1U : 0U;
                    td.meta0 = PackMeta0(static_cast<uint32_t>(rank), elemShift, 0,
                                         3U /*QKV_ALIGNED*/, 1U, is2103Aligned ? 1U : 0U, blockDim);
                    return true;
                }
            }
        }
    }

    // 2b. Non-BMNC 32B-Aligned Contiguous Suffix (<= 16 KiB, ANY rank 2..8!)
    if (hasContigSuffix && (contigBytes % 32 == 0) && totalBytes <= 16384 &&
        static_cast<uint64_t>(totalBytes) * 2ULL <= ubBytes) {
        const int64_t cBlks = contigBytes / 32;
        const int64_t batchDim = outDims[lastAxis - 1];
        const int64_t inRowStrideB = inStrides[lastAxis - 1] * elementBytes;
        const int64_t outerRank = rank - 2;
        int64_t outerCount = 1;
        for (int64_t a = 0; a < outerRank; ++a) outerCount *= outDims[a];
        if (batchDim <= 4095 && inRowStrideB >= contigBytes &&
            ((inRowStrideB - contigBytes) >> 5) <= 65535 && cBlks <= 65535) {
            schMode = CTD_TPL_BLOCK_ALIGNED;
            blockDim = 1U;
            td.p0 = static_cast<uint32_t>(cBlks);
            td.p1 = static_cast<uint32_t>(batchDim);
            td.p2 = static_cast<uint32_t>((inRowStrideB - contigBytes) >> 5);
            td.p3 = static_cast<uint32_t>(outerCount);
            td.p4 = static_cast<uint32_t>(outerRank);
            td.p5 = static_cast<uint32_t>(batchDim * contigBytes);
            for (int64_t a = 0; a < outerRank; ++a) {
                td.inputStrides[a] = inStrides[a] * elementBytes;
            }
            td.meta0 = PackMeta0(static_cast<uint32_t>(rank), elemShift, 0, 1 /*WHOLE_GEN_ALIGNED*/, 1, 0, 1U);
            return true;
        }
    }

    // -------------------------------------------------------------------------
    // 3. Tiny / Small Whole-Tensor Gather -> CTD_TPL_TINY_GATHER (1 core)
    // -------------------------------------------------------------------------
    {
        int64_t gRank = 0;
        int64_t gDims[CONFUSION_TRANSPOSE_MAX_DIMS] = {};
        int64_t gStridesB[CONFUSION_TRANSPOSE_MAX_DIMS] = {};
        int64_t gElemW = 0;
        bool canCoalesce = true;

        if (hasContigSuffix) {
            gRank = rank;
            if (contigBytes % 4 == 0) gElemW = 4;
            else if (contigBytes % 2 == 0) gElemW = 2;
            else gElemW = 1;
            for (int64_t a = 0; a < rank; ++a) {
                gDims[a] = outDims[a];
                gStridesB[a] = inStrides[a] * elementBytes;
            }
            gDims[lastAxis] = contigBytes / gElemW;
            gStridesB[lastAxis] = gElemW;
        } else {
            if (elementBytes == 8) {
                if (rank < CONFUSION_TRANSPOSE_MAX_DIMS) {
                    gRank = rank + 1;
                    gElemW = 4;
                    for (int64_t a = 0; a < rank; ++a) {
                        gDims[a] = outDims[a];
                        gStridesB[a] = inStrides[a] * 8;
                    }
                    gDims[rank] = 2;
                    gStridesB[rank] = 4;
                } else {
                    canCoalesce = false;
                }
            } else {
                gRank = rank;
                gElemW = elementBytes;
                for (int64_t a = 0; a < rank; ++a) {
                    gDims[a] = outDims[a];
                    gStridesB[a] = inStrides[a] * elementBytes;
                }
            }
        }

        if (canCoalesce && totalBytes <= 16384) {
            const int64_t gElems = totalBytes / gElemW;
            const int64_t scale = (gElemW == 4) ? 4 : 2;
            // Escape >= 4KB aligned canonical 2D matrices to 0-div whole-matrix hardware VNCHWCONV!
            const bool matBankConflict = !hasContigSuffix && (rank == 2) && (elementBytes <= 4) &&
                                         (totalBytes >= 4096) && (outDims[0] >= 16) && (outDims[1] >= 16) &&
                                         ((outDims[0] * elementBytes) % 32 == 0) &&
                                         ((outDims[1] * elementBytes) % 32 == 0);
            const bool tinyOk = !matBankConflict &&
                                (gElems <= static_cast<int64_t>(CTD_TINY_MAX_ELEMS)) &&
                                (!hasContigSuffix || contigBytes % 32 != 0 || totalBytes <= 2048);

            if (tinyOk) {
                // One byte-wide column tile. Traverse 32-row blocks by hardware repeat.
                if (rank == 2 && elementBytes == 1 && inStrides[0] == 1 && inStrides[1] == outDims[0] &&
                    outDims[0] <= 16 && outDims[1] >= 32 && outDims[1] <= 256 &&
                    (outDims[1] & 1) == 0 && ubBytes >= 32768 && rawCapacity >= 64) {
                    schMode = CTD_TPL_MAT_B8;
                    blockDim = 1U;
                    td.meta0 = PackMeta0(rank, 0, 0, 5U, 0, 0, 1U);
                    td.p0 = static_cast<uint32_t>(outDims[1]);
                    td.p1 = static_cast<uint32_t>(outDims[0]);
                    auto* mask = reinterpret_cast<uint32_t*>(rawBytes + 32);
                    std::memset(mask, 0, 32);
                    for (uint32_t n = 0; n < td.p0 / 2U; ++n)
                        mask[n >> 5] |= 1U << (n & 31U);
                    dataSizeOut = 64U;
                    return true;
                }
                // Deinterleave two contiguous fields by selecting alternating halfwords.
                if (rank == 3 && hasContigSuffix && contigBytes == 2 && outDims[0] == 2 &&
                    inStrides[0] == outDims[2] && inStrides[1] == outDims[2] * outDims[0] &&
                    outDims[1] % 16 == 0 && ubBytes >= 16384 && rawCapacity >= 32) {
                    schMode = CTD_TPL_MAT_B16;
                    blockDim = 1U;
                    td.meta0 = PackMeta0(rank, elemShift, 0, 6U, 0, 0, 1U);
                    dataSizeOut = 32U;
                    return true;
                }
                const uint32_t idxBytesAl = static_cast<uint32_t>(AlignUp(gElems * 4, 32));
                const uint32_t payloadBytes = CTD_TINY_OFFSETS_OFFSET + idxBytesAl;
                const uint64_t inSz = AlignUpU64(static_cast<uint64_t>(totalBytes), 128ULL);
                const uint64_t idxSz = AlignUpU64(static_cast<uint64_t>(idxBytesAl), 128ULL);
                const uint64_t wideSz = (gElemW == 1) ? (inSz * 4ULL) : 0ULL;
                if (rawCapacity >= payloadBytes && (2ULL * inSz + idxSz + wideSz <= ubBytes && ubBytes >= 57344ULL)) {
                    int64_t gStridesScaled[CONFUSION_TRANSPOSE_MAX_DIMS] = {};
                    for (int64_t a = 0; a < gRank; ++a) {
                        gStridesScaled[a] = (gStridesB[a] / gElemW) * scale;
                    }
                    schMode = CTD_TPL_TINY_GATHER;
                    blockDim = 1U;
                    td.meta0 = PackMeta0(static_cast<uint32_t>(gRank), elemShift, 0, 0, 0, 0, 1U);
                    td.totalBytes32 = static_cast<uint32_t>(totalBytes);
                    td.p0 = static_cast<uint32_t>(gElemW) | (idxBytesAl << 16);
                    td.p1 = static_cast<uint32_t>(inSz);
                    td.p2 = td.p3 = td.p4 = td.p5 = 0;
                    auto* offDst = reinterpret_cast<uint32_t*>(rawBytes + CTD_TINY_OFFSETS_OFFSET);
                    FillOdometerOffsets(gRank, 0, gDims, gStridesScaled, gElems, offDst);
                    for (uint32_t z = static_cast<uint32_t>(gElems); z < (idxBytesAl >> 2); ++z) {
                        offDst[z] = 0U;
                    }
                    // Split at a whole suffix or a divisor of the next outer axis.
                    int64_t suffix = 1, span = 0, best = gElems;
                    for (int64_t ax = gRank - 1; ax >= 0 && suffix <= 64; --ax) {
                        const int64_t extent = gDims[ax];
                        for (int64_t m = 16; m <= 64; m += 8) {
                            if (m % suffix || m > extent * suffix) continue;
                            if (ax != 0 && (extent * suffix) % m) continue;
                            const int64_t count = CeilDiv(gElems, m);
                            if (count * m > CTD_TINY_MAX_ELEMS || m + 8 * count >= best) continue;
                            span = m;
                            best = m + 8 * count;
                        }
                        suffix *= extent;
                    }
                    if (span && best * 2 <= gElems) {
                        schMode = CTD_TPL_PERIODIC;
                        td.meta0 = PackMeta0(gRank, elemShift, 0, 11U, 0, 0, 1U);
                        const uint32_t reps = static_cast<uint32_t>(CeilDiv(gElems, span));
                        uint32_t base[128];
                        for (uint32_t j = 0; j < reps; ++j) base[j] = offDst[j * span];
                        for (uint32_t j = 0; j < reps; ++j)
                            for (uint32_t t = 0; t < 8; ++t) offDst[span + 8 * j + t] = base[j];
                        td.p0 = static_cast<uint32_t>(gElemW | (span << 8) | (best * 4 << 16));
                        dataSizeOut = CTD_TINY_OFFSETS_OFFSET + best * 4;
                        return true;
                    }
                    // For long irregular index streams, partition the table and
                    // output across two independent cores, retaining the entire input.
                    if (gElems > 1024 && coreNum >= 2) {
                        blockDim = 2U;
                        schMode = CTD_TPL_PLANE_GATHER;
                        td.meta0 = PackMeta0(gRank, elemShift, 0, 14U, 0, 0, blockDim);
                        td.p1 = static_cast<uint32_t>(AlignUp(CeilDiv(gElems, 2), 32));
                    }
                    dataSizeOut = payloadBytes;
                    return true;
                }
            }
        }

        // ---------------------------------------------------------------------
        // A slice is a translate of every other slice along the first output axis.
        // Gather from its exact bounding interval with a single shared offset table.
        if (canCoalesce && hasContigSuffix && gElemW >= 2 && gRank >= 3 &&
            totalBytes <= 32768 && ubBytes >= 49152) {
            const int64_t slice = totalBytes / gDims[0];
            const int64_t lanes = slice / gElemW;
            const int64_t span = std::min<int64_t>(gDims[0], CTD_TINY_MAX_ELEMS / lanes);
            const int64_t units = span * lanes;
            const int64_t len = AlignUp(units * 4, 32);
            if (span && CeilDiv(gDims[0], span) <= coreNum && rawCapacity >= CTD_TINY_OFFSETS_OFFSET + len) {
                blockDim = static_cast<uint32_t>(CeilDiv(gDims[0], span));
                const int64_t tail = gDims[0] - (blockDim - 1) * span;
                schMode = CTD_TPL_PLANE_GATHER;
                td.meta0 = PackMeta0(gRank, elemShift, 0, 9U, 0, 0, blockDim);
                td.totalBytes32 = static_cast<uint32_t>(slice * span);
                td.p0 = static_cast<uint32_t>(gElemW | (len << 16));
                td.p1 = static_cast<uint32_t>(gStridesB[0] * span);
                td.p2 = static_cast<uint32_t>(totalBytes - (gDims[0] - span) * gStridesB[0]);
                td.p3 = static_cast<uint32_t>(slice * tail);
                td.p4 = static_cast<uint32_t>(totalBytes - (gDims[0] - tail) * gStridesB[0]);
                auto* table = reinterpret_cast<uint32_t*>(rawBytes + CTD_TINY_OFFSETS_OFFSET);
                FillOdometerOffsets(gRank, 0, gDims, gStridesB, units, table);
                std::memset(table + units, 0, len - units * 4);
                dataSizeOut = CTD_TINY_OFFSETS_OFFSET + len;
                return true;
            }
        }
        // 3b. Multi-group outer-contiguous gather (multi-axis prefix + Batch-K!)
        // ---------------------------------------------------------------------
        // An entire leading band of a batched transpose is a single permutation.
        if (canCoalesce && gRank >= 2 && gStridesB[0] == totalBytes / gDims[0] &&
            totalBytes <= INT32_MAX && ubBytes >= 57344ULL) {
            const int64_t group = totalBytes / gDims[0] / gElemW;
            const int64_t limit = CTD_TINY_MAX_ELEMS / group;
            if (limit >= 2 && gDims[0] > limit) {
                const int64_t chunks = CeilDiv(gDims[0], limit);
                const int64_t span = CeilDiv(gDims[0], chunks);
                const int64_t units = span * group;
                const uint32_t len = static_cast<uint32_t>(AlignUp(units * 4, 32));
                if (chunks <= coreNum && span >= 2 && CTD_TINY_OFFSETS_OFFSET + len <= rawCapacity) {
                    int64_t scaled[CONFUSION_TRANSPOSE_MAX_DIMS] = {};
                    for (int64_t a = 0; a < gRank; ++a)
                        scaled[a] = gStridesB[a] * (gElemW == 1 ? 2 : 1);
                    auto* table = reinterpret_cast<uint32_t*>(rawBytes + CTD_TINY_OFFSETS_OFFSET);
                    FillOdometerOffsets(gRank, 0, gDims, scaled, units, table);
                    std::memset(table + units, 0, len - 4U * units);
                    blockDim = static_cast<uint32_t>(chunks);
                    schMode = CTD_TPL_PLANE_GATHER;
                    td.meta0 = PackMeta0(gRank, elemShift, 0, 8U, 0, 0, blockDim);
                    td.totalBytes32 = static_cast<uint32_t>(totalBytes);
                    td.p0 = static_cast<uint32_t>(gElemW) | (len << 16);
                    td.p3 = static_cast<uint32_t>(units * gElemW);
                    dataSizeOut = CTD_TINY_OFFSETS_OFFSET + len;
                    return true;
                }
            }
        }

        const bool wantMultiGroupContig = hasContigSuffix && (contigBytes % 32 != 0) && contigBytes < 64;
        const bool isAlignedBatchedMat = !hasContigSuffix && (elementBytes <= 4) &&
                                         (rank == 3) && (inStrides[1] == 1) &&
                                         (inStrides[2] == outDims[1]) &&
                                         (inStrides[0] == outDims[1] * outDims[2]) &&
                                         (outDims[2] % ((elementBytes == 1) ? 32 : 16) == 0) &&
                                         (outDims[1] % ((elementBytes == 1) ? 32 : ((elementBytes == 2) ? 16 : 8)) == 0) &&
                                         (outDims[2] * outDims[1] * elementBytes <= 8192) &&
                                         (outDims[0] >= 4) &&
                                         (outDims[0] <= static_cast<int64_t>(UINT32_MAX));
        bool wantMultiGroupMat = false;
        if (!hasContigSuffix && !isAlignedBatchedMat && canCoalesce && gRank >= 2) {
            int64_t innerA = -1;
            for (int64_t a = 0; a < rank; ++a) {
                if (inStrides[a] == 1) { innerA = a; break; }
            }
            const int64_t mRowsB = outDims[lastAxis] * elementBytes;
            const int64_t mColsB = (innerA >= 0) ? (outDims[innerA] * elementBytes) : mRowsB;
            wantMultiGroupMat = (totalBytes / gDims[0] <= 2048) || (rank >= 4) ||
                                (mRowsB < 32 || mColsB < 32);
        }
        if ((wantMultiGroupContig || wantMultiGroupMat) && canCoalesce && gRank >= 2) {
            int64_t splitAxis = -1;
            int64_t groups = 1;
            int64_t suffixBytes = totalBytes;
            for (int64_t a = 0; a < gRank - 1; ++a) {
                const int64_t nextSuffixBytes = suffixBytes / gDims[a];
                if (gStridesB[a] != nextSuffixBytes) break;
                groups *= gDims[a];
                suffixBytes = nextSuffixBytes;
                const int64_t candElems = suffixBytes / gElemW;
                if (groups >= 2 && candElems <= 2048) {
                    if (wantMultiGroupContig || suffixBytes <= 2048 ||
                        (rank >= 4 && suffixBytes <= 8192) || suffixBytes <= 8192) {
                        splitAxis = a + 1;
                        break;
                    }
                }
            }
            if (splitAxis > 0 && groups <= static_cast<int64_t>(UINT32_MAX)) {
                const int64_t groupBytes = suffixBytes;
                const int64_t groupElems = groupBytes / gElemW;
                const uint32_t idxBytesAl = static_cast<uint32_t>(AlignUp(groupElems * 4, 32));
                const uint32_t payloadBytes = CTD_TINY_OFFSETS_OFFSET + idxBytesAl;
                const uint64_t bufSz = AlignUpU64(static_cast<uint64_t>(groupBytes), 128ULL);
                const uint64_t idxSz = AlignUpU64(static_cast<uint64_t>(idxBytesAl), 128ULL);
                const uint64_t wideSz = (gElemW == 1) ? (AlignUpU64(static_cast<uint64_t>(groupElems), 128ULL) * 4ULL) : 0ULL;
                const bool dbl = (4ULL * bufSz + idxSz + wideSz <= ubBytes);
                const uint64_t ubNeed = (dbl ? 4ULL : 2ULL) * bufSz + idxSz + wideSz;
                if (rawCapacity >= payloadBytes && ubNeed <= ubBytes) {
                    const int64_t scale = (gElemW == 4) ? 4 : 2;
                    int64_t gStridesScaled[CONFUSION_TRANSPOSE_MAX_DIMS] = {};
                    for (int64_t a = 0; a < gRank; ++a) {
                        gStridesScaled[a] = (gStridesB[a] / gElemW) * scale;
                    }
                    schMode = CTD_TPL_PLANE_GATHER;
                    blockDim = CalcBlockDim(totalBytes, groups, coreNum, 2048, 4096);
                    const int64_t myMaxG = CeilDiv(groups, blockDim);
                    const int64_t gAl = AlignUp(groupElems, 8);
                    const bool gAligned = (groupElems == gAl);
                    const bool canRep = gAligned || (gAl <= 2040 && myMaxG >= 4);
                    const uint64_t ubCap = ubBytes - kUbMaskReserve;
                    auto fitsOuter = [&](int64_t k, bool dblTest) -> bool {
                        if (k > 1 && (!canRep || k * groupElems > 16384)) return false;
                        const uint64_t bSz = AlignUpU64(static_cast<uint64_t>(k * groupBytes), 128ULL);
                        const uint64_t iSz = AlignUpU64(AlignUpU64(static_cast<uint64_t>(k * groupElems) * 4ULL, 32ULL), 128ULL);
                        const uint64_t iBase = (dblTest ? 4ULL : 2ULL) * bSz;
                        const uint64_t wSz = (gElemW == 1) ? (bSz * 4ULL) : 0ULL;
                        if (iBase + iSz + wSz > ubCap) return false;
                        if (k > 1 && !gAligned && (static_cast<uint64_t>(k * gAl) * 4ULL) > iBase) return false;
                        return true;
                    };
                    int64_t batchK = 1;
                    bool useDbl = dbl;
                    if (myMaxG >= 2 && myMaxG <= 32 && fitsOuter(myMaxG, false)) {
                        batchK = myMaxG;
                        useDbl = false;
                    } else if (myMaxG >= 2) {
                        for (int64_t cand = std::min<int64_t>(myMaxG, 16); cand >= 2; --cand) {
                            if (fitsOuter(cand, true)) {
                                batchK = cand;
                                useDbl = true;
                                break;
                            }
                        }
                    }
                    td.meta0 = PackMeta0(static_cast<uint32_t>(gRank), elemShift, 0,
                                         3 /*OUTER_CONTIG_GROUPS*/, useDbl ? 1U : 0U, 0, blockDim);
                    td.totalBytes32 = static_cast<uint32_t>(std::min<int64_t>(totalBytes, UINT32_MAX));
                    td.p0 = static_cast<uint32_t>(gElemW);
                    td.p1 = static_cast<uint32_t>(groupElems);
                    td.p2 = static_cast<uint32_t>(groupBytes);
                    td.p3 = static_cast<uint32_t>(groups);
                    td.p4 = static_cast<uint32_t>(groupBytes);
                    td.p5 = static_cast<uint32_t>(batchK);
                    auto* offDst = reinterpret_cast<uint32_t*>(rawBytes + CTD_TINY_OFFSETS_OFFSET);
                    FillOdometerOffsets(gRank, splitAxis, gDims, gStridesScaled, groupElems, offDst);
                    for (uint32_t z = static_cast<uint32_t>(groupElems); z < (idxBytesAl >> 2); ++z) {
                        offDst[z] = 0U;
                    }
                    dataSizeOut = payloadBytes;
                    return true;
                }
            }
        }

        // ---------------------------------------------------------------------
        // 4. Short/Medium Unaligned BMNC & QKV Plane Gather [..., M, N, C] -> [..., N, M, C]
        //    Priority: (4.0) wholeIn when planes>=2/3*cores or <=16KB & C<64
        //              (4a)  RunPlaneGatherTiledM (subMode=5) for QKV, M>4095 (incl. 2D tN!), C=48..256B, or N<=64 & M>=N!
        //              (4.1) Tiled-N Plane Gather (subMode=0) for N>64 or skinny-M!
        // ---------------------------------------------------------------------
        bool isQkvUnaligned = false;
        bool is2103Unaligned = false;
        int64_t qkvQ = 0, qkvB = 0, qkvH = 0, qkvS = 0;
        if (!isPlaneBMNC && hasContigSuffix && (contigBytes % 32 != 0) && contigBytes <= 256 && canCoalesce &&
            (rank == 4 || rank == 5)) {
            const int64_t C0 = outDims[lastAxis];
            if (rank == 5 &&
                inStrides[2] == C0 &&
                inStrides[0] == outDims[2] * C0 &&
                inStrides[3] == outDims[0] * outDims[2] * C0 &&
                inStrides[1] == outDims[3] * outDims[0] * outDims[2] * C0) {
                qkvQ = outDims[0]; qkvB = outDims[1]; qkvH = outDims[2]; qkvS = outDims[3];
                isQkvUnaligned = (qkvQ <= 65534 && qkvB <= 65535 && qkvQ * qkvH >= 2 && qkvQ * qkvH <= 64);
            } else if (rank == 4 &&
                       inStrides[0] == C0 &&
                       inStrides[2] == outDims[0] * C0 &&
                       inStrides[1] == outDims[2] * outDims[0] * C0) {
                qkvQ = 1; qkvB = outDims[1]; qkvH = outDims[0]; qkvS = outDims[2];
                isQkvUnaligned = (qkvB <= 65535 && qkvH >= 2 && qkvH <= 64);
            } else if (rank == 4 &&
                       inStrides[0] == C0 &&
                       inStrides[1] == outDims[0] * C0 &&
                       inStrides[2] == outDims[1] * outDims[0] * C0) {
                qkvQ = 1; qkvB = outDims[1]; qkvH = outDims[0]; qkvS = outDims[2];
                is2103Unaligned = (qkvB <= 65535 && qkvH >= 2 && qkvH <= 64 &&
                                   ((qkvB - 1) * qkvH * contigBytes <= static_cast<int64_t>(UINT32_MAX)) &&
                                   (qkvB * qkvS * contigBytes <= static_cast<int64_t>(UINT32_MAX)));
            }
        }
        const bool isExtUnaligned = isQkvUnaligned || is2103Unaligned;

        if ((isPlaneBMNC || isExtUnaligned) && (contigBytes % 32 != 0) && contigBytes <= 256 && canCoalesce) {
            const int64_t M = isExtUnaligned ? qkvS : outDims[rank - 2];
            const int64_t N = isExtUnaligned ? (qkvQ * qkvH) : outDims[rank - 3];
            const int64_t C_eff = contigBytes / gElemW;
            const int64_t outerRank = isExtUnaligned ? 1 : (rank - 3);
            int64_t planes = isExtUnaligned ? qkvB : 1;
            if (!isExtUnaligned) {
                for (int64_t a = 0; a < outerRank; ++a) planes *= outDims[a];
            }
            const bool outerContig = isExtUnaligned || (outerRank == 0) ||
                                     (outerRank == 1 && inStrides[0] == M * N * outDims[lastAxis]);

            auto calcUbTN = [&](int64_t tn, bool dbl, bool& wholeIn) -> uint64_t {
                wholeIn = (tn == N);
                uint64_t inBuf = wholeIn
                    ? AlignUpU64(static_cast<uint64_t>(M * N * contigBytes), 128ULL)
                    : static_cast<uint64_t>(M) * AlignUpU64(static_cast<uint64_t>(tn * contigBytes), 32ULL);
                inBuf = AlignUpU64(inBuf, 128ULL);
                uint64_t outBuf = AlignUpU64(static_cast<uint64_t>(tn * M * contigBytes), 128ULL);
                uint64_t idxBuf = AlignUpU64(static_cast<uint64_t>(tn * M * C_eff) * 4ULL, 128ULL);
                uint64_t wideBuf = (gElemW == 1) ? (inBuf * 2ULL + outBuf * 2ULL) : 0ULL;
                uint64_t mult = dbl ? 2ULL : 1ULL;
                return mult * (inBuf + outBuf) + idxBuf + wideBuf + kUbMaskReserve;
            };

            const int64_t targetCoresPlane = CalcBlockDim(totalBytes, planes * std::max(M, N), coreNum, 4096, 6144);

            // 4.0 Whole-plane 1D-load + 1D-store (beats TiledM whenever planes fill >=2/3 cores or <= 16KB!)
            bool wDummy0 = false;
            if (!isExtUnaligned && contigBytes < 64 && M <= 4095 && N >= 2 && N <= 4095 &&
                static_cast<uint64_t>(M) * static_cast<uint64_t>(N) * static_cast<uint64_t>(C_eff) <= 32768ULL &&
                calcUbTN(N, true, wDummy0) <= ubBytes &&
                (planes * 3 >= targetCoresPlane * 2 || totalBytes <= 16384)) {
                schMode = CTD_TPL_PLANE_GATHER;
                blockDim = CalcBlockDim(totalBytes, planes, coreNum, 4096, 4096);
                td.totalBytes32 = (planes <= static_cast<int64_t>(UINT32_MAX)) ? static_cast<uint32_t>(planes) : 0U;
                td.p0 = static_cast<uint32_t>(M) | (static_cast<uint32_t>(N) << 16);
                td.p1 = static_cast<uint32_t>(N);
                td.p2 = static_cast<uint32_t>(C_eff) |
                        (static_cast<uint32_t>(gElemW) << 16) |
                        ((static_cast<uint32_t>(outerRank) & 0xFU) << 24);
                td.p3 = static_cast<uint32_t>(contigBytes);
                td.p4 = 1U;
                td.p5 = 0U;
                td.taskNum = static_cast<uint64_t>(planes);
                for (int64_t a = 0; a < outerRank; ++a) {
                    td.inputStrides[a] = inStrides[a] * elementBytes;
                }
                td.meta0 = PackMeta0(static_cast<uint32_t>(rank), elemShift, 0,
                                     1U /*wholeIn*/, 1U /*dblBuf*/,
                                     outerContig ? 1U : 0U, blockDim);
                return true;
            }

            // 4a. Tiled-M (subMode=5 lean BMNC) & Ext (subMode=6 QKV / 2103 / 2D M>4095 & N>64)!
            const bool need2DTile = !isExtUnaligned && (M > 4095) && (N > 64 || N * contigBytes > 4096);
            const bool useExtSub = isExtUnaligned || need2DTile;
            const bool wantTiledM = (isExtUnaligned && N * contigBytes <= 4096 && M >= 8 && M <= static_cast<int64_t>(UINT32_MAX)) ||
                                    (need2DTile && N <= static_cast<int64_t>(UINT32_MAX) && M <= static_cast<int64_t>(UINT32_MAX)) ||
                                    (!isExtUnaligned && (N >= 2 && N <= 64 && N * contigBytes <= 4096) &&
                                     (M >= 32 && M <= static_cast<int64_t>(UINT32_MAX)) &&
                                     (M > 4095 || contigBytes >= 64 || M >= N));
            if (wantTiledM) {
                const int64_t tN = need2DTile
                    ? std::min<int64_t>(N, std::min<int64_t>(64, std::max<int64_t>(4, 2048 / contigBytes)))
                    : N;
                const int64_t nNTiles = need2DTile ? CeilDiv(N, tN) : 1;
                const int64_t inUbRowPitch = (need2DTile || is2103Unaligned)
                    ? AlignUp(tN * contigBytes, 32) : (tN * contigBytes);
                const int64_t rowPitchAlign = (gElemW == 1) ? 128 : 32;
                const int64_t mAlign = 32 / GcdI64(32, contigBytes);
                const int64_t cAl = AlignUp(C_eff, 8);
                auto calcUbTM = [&](int64_t tm, bool dbl) -> uint64_t {
                    const uint64_t inBuf = AlignUpU64(static_cast<uint64_t>(tm * inUbRowPitch), 128ULL);
                    const uint64_t outPitch = AlignUpU64(static_cast<uint64_t>(tm * contigBytes),
                                                         static_cast<uint64_t>(rowPitchAlign));
                    if (outPitch > 65535ULL) return ubBytes + 1ULL;
                    const uint64_t outBuf = AlignUpU64(static_cast<uint64_t>(tN) * outPitch, 128ULL);
                    const uint64_t idxBuf = AlignUpU64(static_cast<uint64_t>(tm * C_eff) * 4ULL, 128ULL);
                    const uint64_t wideBuf = (gElemW == 1) ? (inBuf * 2ULL + outPitch * 2ULL) : 0ULL;
                    const uint64_t mult = dbl ? 2ULL : 1ULL;
                    if (C_eff != cAl && static_cast<uint64_t>(tm * cAl) * 4ULL > mult * (inBuf + outBuf)) {
                        return ubBytes + 1ULL;
                    }
                    return mult * (inBuf + outBuf) + idxBuf + wideBuf + kUbMaskReserve;
                };

                const int64_t maxCapTM = std::min<int64_t>(M, std::min<int64_t>(4095, 16384 / C_eff));
                int64_t lo = 1, hi = maxCapTM, maxDblTM = 0;
                while (lo <= hi) {
                    int64_t mid = lo + (hi - lo) / 2;
                    if (calcUbTM(mid, true) <= ubBytes) {
                        maxDblTM = mid;
                        lo = mid + 1;
                    } else {
                        hi = mid - 1;
                    }
                }
                bool useDblTM = true;
                int64_t maxFitTM = maxDblTM;
                if (maxFitTM < 4) {
                    int64_t lo2 = 1, hi2 = maxCapTM;
                    while (lo2 <= hi2) {
                        int64_t mid = lo2 + (hi2 - lo2) / 2;
                        if (calcUbTM(mid, false) <= ubBytes) {
                            maxFitTM = mid;
                            lo2 = mid + 1;
                        } else {
                            hi2 = mid - 1;
                        }
                    }
                    useDblTM = false;
                }

                if (maxFitTM >= 4) {
                    int64_t bestTM = maxFitTM;
                    const int64_t minTM = std::max<int64_t>(mAlign, CeilDiv(32, contigBytes));
                    const int64_t targetCoresTM = CalcBlockDim(totalBytes, planes * nNTiles * CeilDiv(M, minTM), coreNum, 2048, 8192);
                    int64_t curTasks = planes * nNTiles * CeilDiv(M, bestTM);
                    if (curTasks < targetCoresTM && bestTM > minTM) {
                        const int64_t needMTiles = CeilDiv(targetCoresTM, planes * nNTiles);
                        int64_t cand = AlignUp(CeilDiv(M, needMTiles), mAlign);
                        bestTM = std::min<int64_t>(maxFitTM, std::max<int64_t>(minTM, cand));
                    } else if (curTasks > targetCoresTM && (curTasks % targetCoresTM) != 0 && bestTM > minTM) {
                        const int64_t waves = CeilDiv(curTasks, targetCoresTM);
                        const int64_t wantMTiles = CeilDiv(waves * targetCoresTM, planes * nNTiles);
                        int64_t cand = AlignUp(CeilDiv(M, wantMTiles), mAlign);
                        if (cand >= minTM && cand < bestTM && cand * contigBytes >= 256) {
                            const int64_t newTasks = planes * nNTiles * CeilDiv(M, cand);
                            const int64_t newWaves = CeilDiv(newTasks, targetCoresTM);
                            if (newWaves * cand < waves * bestTM) {
                                bestTM = cand;
                            }
                        }
                    }
                    if (bestTM < M && bestTM >= mAlign) {
                        bestTM = (bestTM / mAlign) * mAlign;
                    }
                    const int64_t outRowPitch = AlignUp(bestTM * contigBytes, rowPitchAlign);
                    const int64_t nMTiles = CeilDiv(M, bestTM);
                    const int64_t tasks = planes * nMTiles * nNTiles;
                    const bool gap2DOk = !need2DTile || ((N - tN) * contigBytes <= static_cast<int64_t>(UINT32_MAX));
                    if (bestTM >= 2 && outRowPitch <= 65535 && calcUbTM(bestTM, useDblTM) <= ubBytes &&
                        gap2DOk && nMTiles <= static_cast<int64_t>(UINT32_MAX) &&
                        nNTiles <= static_cast<int64_t>(UINT32_MAX) &&
                        (isExtUnaligned || M > 4095 || tasks * 2 >= targetCoresTM)) {
                        schMode = CTD_TPL_PLANE_GATHER;
                        blockDim = CalcBlockDim(totalBytes, tasks, coreNum, 2048, 4096);
                        td.totalBytes32 = (tasks <= static_cast<int64_t>(UINT32_MAX)) ? static_cast<uint32_t>(tasks) : 0U;
                        td.p0 = static_cast<uint32_t>(bestTM) | (static_cast<uint32_t>(tN) << 16);
                        td.p1 = static_cast<uint32_t>(M);
                        td.p2 = static_cast<uint32_t>(C_eff) |
                                (static_cast<uint32_t>(gElemW) << 16) |
                                ((static_cast<uint32_t>(outerRank) & 0xFU) << 24);
                        td.p3 = static_cast<uint32_t>(contigBytes) | (static_cast<uint32_t>(outRowPitch) << 16);
                        td.p4 = static_cast<uint32_t>(nMTiles);
                        td.p5 = is2103Unaligned ? (0xFFFFU | (static_cast<uint32_t>(qkvB) << 16))
                              : (isQkvUnaligned ? (static_cast<uint32_t>(qkvQ) | (static_cast<uint32_t>(qkvB) << 16)) : 0U);
                        td.aux0 = need2DTile ? (static_cast<uint64_t>(N) | (static_cast<uint64_t>(nNTiles) << 32)) : 0ULL;
                        td.taskNum = static_cast<uint64_t>(tasks);
                        if (!isExtUnaligned) {
                            for (int64_t a = 0; a < outerRank; ++a) {
                                td.inputStrides[a] = inStrides[a] * elementBytes;
                            }
                        }
                        td.meta0 = PackMeta0(static_cast<uint32_t>(rank), elemShift, 0,
                                             useExtSub ? 6U /*TILED_M_EXT*/ : 5U /*TILED_M_BMNC*/,
                                             useDblTM ? 1U : 0U,
                                             outerContig ? 1U : 0U, blockDim);
                        return true;
                    }
                }
            }

            // 4.1 Tiled-N Plane Gather (subMode=0/1) for M <= 4095 (C < 64, or C in [64,256] when double-buffered >= 256B burst!)
            if (!isExtUnaligned && contigBytes <= 256 && M <= 4095 && N >= 2 && N <= static_cast<int64_t>(UINT32_MAX)) {
                int64_t bestTN = 0;
                bool bestDbl = true;
                bool bestWhole = false;
                const int64_t targetCores = CalcBlockDim(totalBytes, planes * N, coreNum, 4096, 6144);

                bool wDummy = false;
                if (contigBytes < 64 && N <= 4095 && calcUbTN(N, true, wDummy) <= ubBytes &&
                    (planes >= targetCores || totalBytes <= 65536)) {
                    bestTN = N;
                    bestDbl = true;
                    bestWhole = true;
                } else {
                    int64_t lo = 1, hi = std::min<int64_t>(N, 4095);
                    int64_t maxDblTN = 0;
                    while (lo <= hi) {
                        int64_t mid = lo + (hi - lo) / 2;
                        if (calcUbTN(mid, true, wDummy) <= ubBytes) {
                            maxDblTN = mid;
                            lo = mid + 1;
                        } else {
                            hi = mid - 1;
                        }
                    }
                    if (maxDblTN >= 2) {
                        bestTN = maxDblTN;
                        const int64_t minTN = std::max<int64_t>(4, CeilDiv(32, contigBytes));
                        if (planes * CeilDiv(N, bestTN) < targetCores && bestTN > minTN) {
                            int64_t needNTiles = CeilDiv(targetCores, planes);
                            bestTN = std::max<int64_t>(minTN, CeilDiv(N, needNTiles));
                            if (bestTN > maxDblTN) bestTN = maxDblTN;
                        }
                        bestDbl = true;
                        bestWhole = (bestTN == N);
                    } else if (contigBytes < 64 && N <= 4095 && calcUbTN(N, false, wDummy) <= ubBytes) {
                        bestTN = N;
                        bestDbl = false;
                        bestWhole = true;
                    } else if (contigBytes < 64) {
                        int64_t lo2 = 1, hi2 = std::min<int64_t>(N, 4095);
                        int64_t maxSglTN = 0;
                        while (lo2 <= hi2) {
                            int64_t mid = lo2 + (hi2 - lo2) / 2;
                            if (calcUbTN(mid, false, wDummy) <= ubBytes) {
                                maxSglTN = mid;
                                lo2 = mid + 1;
                            } else {
                                hi2 = mid - 1;
                            }
                        }
                        if (maxSglTN >= 2) {
                            bestTN = maxSglTN;
                            bestDbl = false;
                            bestWhole = (bestTN == N);
                        }
                    }
                }

                const bool wideOk = (contigBytes < 64) ||
                                    (bestDbl && bestTN >= 4 && bestTN * contigBytes >= 256);
                const int64_t inGmGapBytes = bestWhole ? 0 : (N - bestTN) * contigBytes;
                const int64_t nNTiles = (bestTN > 0) ? CeilDiv(N, bestTN) : 0;
                if (wideOk && bestTN >= 2 && inGmGapBytes <= static_cast<int64_t>(UINT32_MAX) &&
                    nNTiles <= static_cast<int64_t>(UINT32_MAX) &&
                    static_cast<uint64_t>(M) * static_cast<uint64_t>(bestTN) * static_cast<uint64_t>(C_eff) <= 32768ULL) {
                    const int64_t tasks = planes * nNTiles;
                    schMode = CTD_TPL_PLANE_GATHER;
                    blockDim = CalcBlockDim(totalBytes, tasks, coreNum, 4096, 16384);
                    td.totalBytes32 = (tasks <= static_cast<int64_t>(UINT32_MAX)) ? static_cast<uint32_t>(tasks) : 0U;
                    td.p0 = static_cast<uint32_t>(M) | (static_cast<uint32_t>(bestTN) << 16);
                    td.p1 = static_cast<uint32_t>(N);
                    td.p2 = static_cast<uint32_t>(C_eff) |
                            (static_cast<uint32_t>(gElemW) << 16) |
                            ((static_cast<uint32_t>(outerRank) & 0xFU) << 24);
                    td.p3 = static_cast<uint32_t>(contigBytes);
                    td.p4 = static_cast<uint32_t>(nNTiles);
                    td.p5 = 0U;
                    td.taskNum = static_cast<uint64_t>(tasks);
                    for (int64_t a = 0; a < outerRank; ++a) {
                        td.inputStrides[a] = inStrides[a] * elementBytes;
                    }
                    td.meta0 = PackMeta0(static_cast<uint32_t>(rank), elemShift, 0,
                                         bestWhole ? 1U : 0U, bestDbl ? 1U : 0U,
                                         outerContig ? 1U : 0U, blockDim);
                    return true;
                }
            }
        }

        // 4b. Non-canonical medium unaligned ND (<= 64 KiB, multi-axis strided prefix + 3D full reverse!)
        int64_t matPlaneBytes = totalBytes;
        int64_t innerA4b = -1;
        if (!hasContigSuffix && rank >= 3) {
            for (int64_t a = 0; a < rank; ++a) {
                if (inStrides[a] == 1) { innerA4b = a; break; }
            }
            if (innerA4b >= 0) {
                matPlaneBytes = outDims[lastAxis] * outDims[innerA4b] * elementBytes;
            }
        }
        const int64_t matPlaneCap = (totalBytes > 65536) ? 512 : 1024;
        const bool wantNdMulti = (hasContigSuffix && (contigBytes % 32 != 0) && contigBytes < 64) ||
                                 (!hasContigSuffix && (rank >= 4 || (rank == 3 && innerA4b == 0)) &&
                                  (matPlaneBytes <= matPlaneCap || outDims[lastAxis] * elementBytes < 32));
        if (wantNdMulti && canCoalesce && totalBytes <= 163840 && gRank >= 2) {
            int64_t splitAxis = -1;
            int64_t groups = 1;
            int64_t groupOutBytes = totalBytes;
            bool multiAxis = false;
            for (int64_t a = 0; a < gRank - 1; ++a) {
                if (a > 0 && gStridesB[a - 1] != gDims[a] * gStridesB[a]) break;
                groups *= gDims[a];
                groupOutBytes /= gDims[a];
                const int64_t candElems = groupOutBytes / gElemW;
                if (groups >= 2 && candElems <= 2048) {
                    splitAxis = a + 1;
                    break;
                }
            }
            if (splitAxis < 0) {
                groups = 1;
                groupOutBytes = totalBytes;
                for (int64_t a = 0; a < gRank - 1; ++a) {
                    groups *= gDims[a];
                    groupOutBytes /= gDims[a];
                    const int64_t candElems = groupOutBytes / gElemW;
                    if (groups >= 2 && candElems <= 2048) {
                        splitAxis = a + 1;
                        multiAxis = (splitAxis > 1);
                        break;
                    }
                }
            }
            if (splitAxis > 0) {
                const int64_t groupElems = groupOutBytes / gElemW;
                const uint32_t idxBytesAl = static_cast<uint32_t>(AlignUp(groupElems * 4, 32));
                const uint32_t offOffset = multiAxis
                    ? static_cast<uint32_t>(sizeof(ConfusionTransposeDTilingData))
                    : CTD_TINY_OFFSETS_OFFSET;
                const uint32_t payloadBytes = offOffset + idxBytesAl;
                const uint64_t inSz = AlignUpU64(static_cast<uint64_t>(totalBytes), 128ULL);
                const uint64_t outSz = AlignUpU64(static_cast<uint64_t>(groupOutBytes), 128ULL);
                const uint64_t idxSz = AlignUpU64(static_cast<uint64_t>(idxBytesAl), 128ULL);
                const uint64_t wideSz = (gElemW == 1) ? (inSz * 2ULL + outSz * 2ULL) : 0ULL;
                if (rawCapacity >= payloadBytes && inSz + 2ULL * outSz + idxSz + wideSz <= ubBytes) {
                    const int64_t scale = (gElemW == 4) ? 4 : 2;
                    int64_t gStridesScaled[CONFUSION_TRANSPOSE_MAX_DIMS] = {};
                    for (int64_t a = 0; a < gRank; ++a) {
                        gStridesScaled[a] = (gStridesB[a] / gElemW) * scale;
                    }
                    schMode = CTD_TPL_PLANE_GATHER;
                    const int64_t ndMinBpc = (totalBytes <= 24576 && groups >= 4) ? 2048 : 4096;
                    blockDim = CalcBlockDim(totalBytes, groups, coreNum, ndMinBpc, 4096);
                    const int64_t myMaxG = CeilDiv(groups, blockDim);
                    const int64_t gAl = AlignUp(groupElems, 8);
                    const bool gAligned = (groupElems == gAl);
                    const bool canRep = gAligned || (gAl <= 2040 && myMaxG >= 4);
                    const uint64_t ubCap = ubBytes - kUbMaskReserve;
                    const int64_t innerOuterDim = gDims[splitAxis - 1];
                    const bool uniformCoreG = (groups % blockDim == 0);
                    auto fitsNd = [&](int64_t k, bool dblTest) -> bool {
                        if (k > 1 && (!canRep || k * groupElems > 16384)) return false;
                        if (multiAxis && k > 1 && (!uniformCoreG || (innerOuterDim % k != 0) || (myMaxG % k != 0))) {
                            return false;
                        }
                        const uint64_t oSz = AlignUpU64(static_cast<uint64_t>(k * groupOutBytes), 128ULL);
                        const uint64_t iSz = AlignUpU64(AlignUpU64(static_cast<uint64_t>(k * groupElems) * 4ULL, 32ULL), 128ULL);
                        const uint64_t outTot = (dblTest ? 2ULL : 1ULL) * oSz;
                        const uint64_t wSz = (gElemW == 1) ? (inSz * 2ULL + oSz * 2ULL) : 0ULL;
                        if (inSz + outTot + iSz + wSz > ubCap) return false;
                        if (k > 1 && !gAligned && (static_cast<uint64_t>(k * gAl) * 4ULL) > outTot) return false;
                        return true;
                    };
                    int64_t batchK = 1;
                    bool useDbl = true;
                    if (myMaxG >= 2 && myMaxG <= 32 && fitsNd(myMaxG, false)) {
                        batchK = myMaxG;
                        useDbl = false;
                    } else if (myMaxG >= 2) {
                        for (int64_t cand = std::min<int64_t>(myMaxG, 16); cand >= 2; --cand) {
                            if (fitsNd(cand, true)) {
                                batchK = cand;
                                useDbl = true;
                                break;
                            }
                        }
                    }
                    // Give each core one contiguous slab that never crosses a group axis.
                    const int64_t maxK = std::min<int64_t>(innerOuterDim, CTD_TINY_MAX_ELEMS / groupElems);
                    const int64_t splits = CeilDiv(innerOuterDim, maxK);
                    const int64_t span = CeilDiv(innerOuterDim, splits);
                    const int64_t tiles = (groups / innerOuterDim) * splits;
                    const uint64_t extra = AlignUp(span * groupElems * 4, 32);
                    const uint64_t slabOut = AlignUp(span * groupOutBytes, 128);
                    const uint64_t slabBytes = inSz + slabOut + AlignUpU64(extra, 128ULL)
                        + (gElemW == 1 ? (inSz + slabOut) * 2ULL : 0ULL);
                    const bool slab = multiAxis && batchK == 1 && span > 1 && tiles <= coreNum &&
                        tiles <= 2LL * blockDim && rawCapacity >= offOffset + extra && slabBytes <= ubCap;
                    if (slab) {
                        blockDim = static_cast<uint32_t>(tiles);
                        batchK = span;
                        useDbl = false;
                    }
                    td.meta0 = PackMeta0(static_cast<uint32_t>(gRank), elemShift, 0,
                                         slab ? 7U : 4U, useDbl ? 1U : 0U,
                                         multiAxis ? 1U : 0U, blockDim);
                    td.totalBytes32 = static_cast<uint32_t>(totalBytes);
                    td.p0 = static_cast<uint32_t>(gElemW);
                    td.p1 = static_cast<uint32_t>(groupElems);
                    td.p2 = static_cast<uint32_t>(groupOutBytes);
                    td.p3 = static_cast<uint32_t>(groups);
                    td.p4 = static_cast<uint32_t>(gStridesScaled[splitAxis - 1]);
                    td.p5 = static_cast<uint32_t>(batchK) | (multiAxis ? (static_cast<uint32_t>(splitAxis) << 16) : 0U);
                    if (multiAxis) {
                        for (int64_t a = 0; a < splitAxis; ++a) {
                            td.outDims[a] = gDims[a];
                            td.inputStrides[a] = gStridesScaled[a];
                        }
                    }
                    auto* offDst = reinterpret_cast<uint32_t*>(rawBytes + offOffset);
                    FillOdometerOffsets(gRank, splitAxis, gDims, gStridesScaled, groupElems, offDst);
                    for (uint32_t z = static_cast<uint32_t>(groupElems); z < (idxBytesAl >> 2); ++z) {
                        offDst[z] = 0U;
                    }
                    dataSizeOut = payloadBytes;
                    if (slab) {
                        td.aux0 = splits;
                        td.aux1 = innerOuterDim;
                        for (int64_t t = 1; t < batchK; ++t)
                            for (int64_t z = 0; z < groupElems; ++z)
                                offDst[t * groupElems + z] = offDst[z] + t * td.p4;
                        dataSizeOut = offOffset + static_cast<uint32_t>(extra);
                        std::memset(offDst + batchK * groupElems, 0, extra - batchK * groupElems * 4);
                        // Two affine outer axes. Keep the table and its original alignment in place.
                        if (splitAxis == 2 && totalBytes <= 32768 && ubBytes >= 131072 &&
                            batchK * groupElems <= CTD_TINY_MAX_ELEMS && offOffset == sizeof(ConfusionTransposeDTilingData)) {
                            td.meta0 = PackMeta0(gRank, elemShift, 0, 12U, 0, 0, blockDim);
                            td.totalBytes32 = static_cast<uint32_t>(groupOutBytes);
                            td.p0 = static_cast<uint32_t>(gElemW | (extra << 16));
                            td.p1 = static_cast<uint32_t>(gStridesB[1] | (gStridesB[0] << 16));
                            td.p2 = static_cast<uint32_t>(innerOuterDim | (batchK << 16));
                            td.p3 = 0U;
                            td.p4 = static_cast<uint32_t>(splits);
                            td.p5 = static_cast<uint32_t>(totalBytes);
                        }
                    }
                    return true;
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // 5. General Contiguous Suffix Fallback -> CTD_TPL_MAT_B64_GEN (subMode = 1)
    //    Includes vreducev2 1D-packed store for multi-row unaligned runs!
    // -------------------------------------------------------------------------
    if (hasContigSuffix) {
        // Long runs amortize exact 2-D stores; no vector pack or per-plane odometer.
        if (rank == 3 && contigBytes >= 256 && totalBytes <= INT32_MAX &&
            outDims[1] <= 4095 && AlignUp(contigBytes, 32) * outDims[1] <= 32768 &&
            ubBytes >= 65536 && outDims[0] <= 2 * coreNum) {
            const int64_t batch = outDims[0] <= coreNum ? 1 : 2;
            blockDim = static_cast<uint32_t>(CeilDiv(outDims[0], batch));
            schMode = CTD_TPL_MAT_B64_GEN;
            td.meta0 = PackMeta0(rank, elemShift, lastAxis, 2U, 0, 0, blockDim);
            td.totalBytes32 = static_cast<uint32_t>(outDims[0]);
            td.p0 = static_cast<uint32_t>(outDims[1]);
            td.p1 = static_cast<uint32_t>(contigBytes);
            td.p2 = static_cast<uint32_t>(inStrides[1] * elementBytes - contigBytes);
            td.p3 = static_cast<uint32_t>(inStrides[0] * elementBytes);
            td.p4 = static_cast<uint32_t>(outDims[1] * contigBytes);
            td.p5 = static_cast<uint32_t>(batch);
            dataSizeOut = 32U;
            return true;
        }
        const uint64_t copyBytes = std::min<uint64_t>(98304ULL, (ubBytes / 2ULL) & ~127ULL);
        int64_t ubFactorElems = std::min<int64_t>(
            outDims[lastAxis],
            std::max<int64_t>(1, static_cast<int64_t>(copyBytes / static_cast<uint64_t>(elementBytes))));
        const int64_t rowPitch = AlignUp(ubFactorElems * elementBytes, 32);
        const int64_t batchDim = outDims[lastAxis - 1];
        int64_t copyRows = std::min<int64_t>(
            batchDim, std::min<int64_t>(4095, std::max<int64_t>(1, static_cast<int64_t>(copyBytes / static_cast<uint64_t>(rowPitch)))));

        // Enable vreducev2 1D-packed output when nColTiles == 1, unaligned contigBytes, batchDim >= 2!
        uint32_t packMode = 0U;
        if (ubFactorElems == outDims[lastAxis] && batchDim >= 2 && (contigBytes % 32 != 0)) {
            uint32_t candMode = 0U;
            if ((contigBytes % 4 == 0) && (rowPitch >> 2) <= 2040) candMode = 1U;
            else if ((contigBytes % 2 == 0) && (rowPitch >> 1) <= 2040) candMode = 2U;
            else if (rowPitch <= 2040) candMode = 3U;

            if (candMode != 0U) {
                auto packUb = [&](int64_t rows) -> uint64_t {
                    const uint64_t inB = AlignUpU64(static_cast<uint64_t>(rows * rowPitch), 128ULL);
                    const uint64_t outB = AlignUpU64(static_cast<uint64_t>(rows * contigBytes), 128ULL);
                    const uint64_t mult = (candMode == 3U) ? 4ULL : 2ULL;
                    return mult * (inB + outB) + kUbMaskReserve;
                };
                int64_t pRows = std::min<int64_t>(batchDim, 4095);
                // Binary search largest pRows that fits UB cleanly
                if (packUb(pRows) > ubBytes) {
                    int64_t lo = 1, hi = pRows;
                    pRows = 0;
                    while (lo <= hi) {
                        int64_t mid = lo + (hi - lo) / 2;
                        if (packUb(mid) <= ubBytes) {
                            pRows = mid;
                            lo = mid + 1;
                        } else {
                            hi = mid - 1;
                        }
                    }
                }
                if (pRows >= 2) {
                    packMode = candMode;
                    copyRows = pRows;
                }
            }
        }

        const int64_t nColTiles = CeilDiv(outDims[lastAxis], ubFactorElems);
        const int64_t nRowTiles = CeilDiv(batchDim, copyRows);
        const int64_t planes = plan.totalNum / outDims[lastAxis] / batchDim;
        const int64_t tasks = planes * nRowTiles * nColTiles;
        const int64_t outerRank = rank - 2;

        schMode = CTD_TPL_MAT_B64_GEN;
        const int64_t minBpc = (totalBytes <= 65536) ? 3072 : 4096;
        blockDim = CalcBlockDim(totalBytes, tasks, coreNum, minBpc, 6144);

        // V4: Multi-plane coalescing (batchP in p0[18:25], ALWAYS >= 1!)
        // Keep >= 2 ping-pong waves per core (batchP <= myMaxP / 2) so MTE2 & MTE3 stay overlapped!
        uint32_t batchP = 1U;
        if (nColTiles == 1 && nRowTiles == 1 && planes >= 2 &&
            (packMode != 0U || (contigBytes % 32 == 0)) &&
            batchDim * contigBytes < 4096) {
            const int64_t myMaxP = CeilDiv(planes, blockDim);
            const int64_t maxWaveBP = (packMode == 0U) ? 8 : 16;
            const int64_t maxBP = (myMaxP >= 4)
                ? std::min<int64_t>(
                      std::min<int64_t>(myMaxP / 2, maxWaveBP),
                      std::min<int64_t>(4095 / batchDim, 255))
                : 1;
            auto fitsBP = [&](int64_t bp) -> bool {
                const uint64_t inB = AlignUpU64(static_cast<uint64_t>(bp * batchDim * rowPitch), 128ULL);
                if (packMode == 0U) {
                    return 2ULL * inB <= ubBytes;
                }
                const uint64_t outB = AlignUpU64(static_cast<uint64_t>(bp * batchDim * contigBytes), 128ULL);
                const uint64_t mult = (packMode == 3U) ? 4ULL : 2ULL;
                return mult * (inB + outB) + kUbMaskReserve <= ubBytes;
            };
            for (int64_t cand = maxBP; cand >= 2; --cand) {
                if (fitsBP(cand)) {
                    batchP = static_cast<uint32_t>(cand);
                    break;
                }
            }
        }

        const bool fast3D32 = (tasks <= static_cast<int64_t>(UINT32_MAX)) &&
                              (nRowTiles <= static_cast<int64_t>(UINT32_MAX)) &&
                              (nColTiles <= static_cast<int64_t>(UINT32_MAX)) &&
                              (batchDim <= static_cast<int64_t>(UINT32_MAX));
        td.totalBytes32 = fast3D32 ? static_cast<uint32_t>(tasks) : 0U;
        td.totalNum = (outerRank == 1) ? static_cast<uint64_t>(inStrides[0]) : 0ULL;
        td.p0 = static_cast<uint32_t>(copyRows) | (packMode << 16) | (batchP << 18);
        td.p1 = static_cast<uint32_t>(ubFactorElems);
        td.p2 = static_cast<uint32_t>(rowPitch);
        td.p3 = static_cast<uint32_t>(std::min<int64_t>(nRowTiles, UINT32_MAX));
        td.p4 = static_cast<uint32_t>(std::min<int64_t>(nColTiles, UINT32_MAX));
        td.p5 = static_cast<uint32_t>(std::min<int64_t>(batchDim, UINT32_MAX));
        td.taskNum = static_cast<uint64_t>(tasks);
        td.aux0 = static_cast<uint64_t>(outDims[lastAxis]);
        td.aux1 = static_cast<uint64_t>(inStrides[lastAxis - 1]);
        td.meta0 = PackMeta0(static_cast<uint32_t>(rank), elemShift, static_cast<uint32_t>(lastAxis),
                             1 /*GEN_CONTIG*/, 1 /*doubleBuf*/, fast3D32 ? 1U : 0U, blockDim);
        return true;
    }

    // -------------------------------------------------------------------------
    // 6. Hardware Matrix Transpose (contiguousLength == 0)
    //    6a: Ultra-Skinny-Row (1B/2B/4B R <= 8 & 8B R <= 32) -> CTD_TPL_PLANE_GATHER
    //    6b: Skinny-Col (all widths, C <= 64) -> CTD_TPL_PLANE_GATHER (subMode=2)
    //    6c: Hardware VNCHWCONV B8/B16/B32 (+ subMode=1 PACK_CONTIG_OUT for R=9..64)
    //        & 8B Matrix Transpose
    // -------------------------------------------------------------------------
    int64_t innerAxis = -1;
    for (int64_t i = 0; i < rank; ++i) {
        if (inStrides[i] == 1) {
            innerAxis = i;
            break;
        }
    }
    if (innerAxis < 0) {
        error = "transpose plan missing contiguous input axis";
        return false;
    }
    const int64_t rows = outDims[lastAxis];
    const int64_t cols = outDims[innerAxis];
    const int64_t planes = plan.totalNum / rows / cols;
    const bool isCanonicalMatPlane = (innerAxis == rank - 2) && (inStrides[lastAxis] == cols);

    // 6a. Skinny-Row Matrix [..., R, C] -> [..., C, R] via CTD_TPL_PLANE_GATHER
    //     Handles 8B (R <= 32), 1B/2B/4B ultra-skinny unaligned (R <= 8, e.g. NCHW C=3 -> 2.8x faster than vreducev2!),
    //     AND R == 8 fp32 (32B aligned, where alignDim=16 would pad outPitch=64B and break 1D coalesced store in RunMatrix!)
    const bool wantPlaneSkinnyRow = isCanonicalMatPlane && cols >= 64 &&
                                    cols <= static_cast<int64_t>(UINT32_MAX) &&
                                    ((((rows * elementBytes) % 32 != 0) &&
                                      ((elementBytes == 8 && rows <= 32) || (elementBytes <= 4 && rows <= 8))) ||
                                     (elementBytes == 4 && rows == 8));
    if (wantPlaneSkinnyRow) {
        const int64_t M = rows;
        const int64_t N = cols;
        const int64_t gElemW = (elementBytes == 8) ? 4 : elementBytes;
        const int64_t cEff = (elementBytes == 8) ? 2 : 1;
        const int64_t cBytes = elementBytes;
        const int64_t outerRank = rank - 2;
        const bool outerContig = (outerRank == 0) ||
                                 (outerRank == 1 && inStrides[0] == rows * cols);
        auto calcUb = [&](int64_t tn, bool dbl, bool& wholeIn) -> uint64_t {
            wholeIn = (tn == N);
            uint64_t inBuf = wholeIn
                ? AlignUpU64(static_cast<uint64_t>(M * N * cBytes), 128ULL)
                : static_cast<uint64_t>(M) * AlignUpU64(static_cast<uint64_t>(tn * cBytes), 32ULL);
            inBuf = AlignUpU64(inBuf, 128ULL);
            uint64_t outBuf = AlignUpU64(static_cast<uint64_t>(tn * M * cBytes), 128ULL);
            uint64_t idxBuf = AlignUpU64(static_cast<uint64_t>(tn * M * cEff) * 4ULL, 128ULL);
            uint64_t wideBuf = (gElemW == 1) ? (inBuf * 2ULL + outBuf * 2ULL) : 0ULL;
            return (dbl ? 2ULL : 1ULL) * (inBuf + outBuf) + idxBuf + wideBuf + kUbMaskReserve;
        };
        const int64_t targetCores = CalcBlockDim(totalBytes, planes * (N / 16), coreNum, 4096, 8192);
        int64_t lo = 16, hi = std::min<int64_t>(N, std::min<int64_t>(4095, 32768 / (M * cEff)));
        int64_t maxDblTN = 0;
        bool wDummy = false;
        while (lo <= hi) {
            int64_t mid = lo + (hi - lo) / 2;
            if (calcUb(mid, true, wDummy) <= ubBytes) {
                maxDblTN = mid;
                lo = mid + 1;
            } else {
                hi = mid - 1;
            }
        }
        int64_t bestTN = maxDblTN;
        if (bestTN >= 16) {
            if (planes * CeilDiv(N, bestTN) < targetCores && bestTN > 64) {
                int64_t needTiles = CeilDiv(targetCores, planes);
                int64_t aligned = AlignUp(CeilDiv(N, needTiles), 16);
                bestTN = std::min<int64_t>(maxDblTN, std::max<int64_t>(64, aligned));
            } else {
                const int64_t curTasks = planes * CeilDiv(N, bestTN);
                if (curTasks > targetCores && (curTasks % targetCores) != 0 && bestTN > 64) {
                    const int64_t waves = CeilDiv(curTasks, targetCores);
                    const int64_t wantNTiles = CeilDiv(waves * targetCores, planes);
                    const int64_t cand = AlignUp(CeilDiv(N, wantNTiles), 16);
                    if (cand >= 64 && cand < bestTN) {
                        const int64_t newWaves = CeilDiv(planes * CeilDiv(N, cand), targetCores);
                        if (newWaves * cand < waves * bestTN) {
                            bestTN = cand;
                        }
                    }
                }
            }
            if (bestTN < N) {
                const int64_t step = std::max<int64_t>(4, 32 / elementBytes);
                if (bestTN >= step) bestTN = (bestTN / step) * step;
            }
            const bool bestWhole = (bestTN == N);
            const int64_t inGmGapBytes = bestWhole ? 0 : (N - bestTN) * cBytes;
            const int64_t nNTiles = CeilDiv(N, bestTN);
            if (bestTN >= 16 && calcUb(bestTN, true, wDummy) <= ubBytes &&
                inGmGapBytes <= static_cast<int64_t>(UINT32_MAX) &&
                nNTiles <= static_cast<int64_t>(UINT32_MAX) &&
                static_cast<uint64_t>(M) * static_cast<uint64_t>(bestTN) * static_cast<uint64_t>(cEff) <= 32768ULL) {
                const int64_t tasks = planes * nNTiles;
                schMode = CTD_TPL_PLANE_GATHER;
                blockDim = CalcBlockDim(totalBytes, tasks, coreNum, 4096, 4096);
                td.totalBytes32 = (tasks <= static_cast<int64_t>(UINT32_MAX)) ? static_cast<uint32_t>(tasks) : 0U;
                td.p0 = static_cast<uint32_t>(M) | (static_cast<uint32_t>(bestTN) << 16);
                td.p1 = static_cast<uint32_t>(N);
                td.p2 = static_cast<uint32_t>(cEff) |
                        (static_cast<uint32_t>(gElemW) << 16) |
                        ((static_cast<uint32_t>(outerRank) & 0xFU) << 24);
                td.p3 = static_cast<uint32_t>(cBytes);
                td.p4 = static_cast<uint32_t>(nNTiles);
                td.p5 = 0U;
                td.taskNum = static_cast<uint64_t>(tasks);
                for (int64_t a = 0; a < outerRank; ++a) {
                    td.inputStrides[a] = inStrides[a] * elementBytes;
                }
                td.meta0 = PackMeta0(static_cast<uint32_t>(rank), elemShift, 0,
                                     bestWhole ? 1U : 0U, 1 /*dblBuf*/,
                                     outerContig ? 1U : 0U, blockDim);
                return true;
            }
        }
    }

    // 6b. Skinny-Col Matrix [..., R, C] -> [..., C, R] (C <= 64, C*elemB unaligned, R >= 64)
    if (isCanonicalMatPlane && cols <= 64 && ((cols * elementBytes) % 32 != 0) && rows >= 64 &&
        (elementBytes > 4 || cols * elementBytes < 64)) {
        const int64_t outerRank = rank - 2;
        const bool outerContig = (outerRank == 0) ||
                                 (outerRank == 1 && inStrides[0] == rows * cols);
        const int64_t rowPitchAlign = (elementBytes == 1) ? 128 : 32;
        auto calcUbS2 = [&](int64_t tr, bool dbl) -> uint64_t {
            uint64_t inBuf = AlignUpU64(static_cast<uint64_t>(tr * cols * elementBytes), 128ULL);
            uint64_t outPitch = AlignUpU64(static_cast<uint64_t>(tr * elementBytes), static_cast<uint64_t>(rowPitchAlign));
            uint64_t outBuf = AlignUpU64(static_cast<uint64_t>(cols) * outPitch, 128ULL);
            uint64_t idxElems = (elementBytes == 8) ? static_cast<uint64_t>(tr * 2) : static_cast<uint64_t>(tr);
            uint64_t idxBuf = AlignUpU64(idxElems * 4ULL, 128ULL);
            uint64_t wideBuf = (elementBytes == 1)
                ? (inBuf * 2ULL + AlignUpU64(static_cast<uint64_t>(tr), 128ULL) * 2ULL)
                : 0ULL;
            return (dbl ? 2ULL : 1ULL) * (inBuf + outBuf) + idxBuf + wideBuf;
        };
        const int64_t targetCores = CalcBlockDim(totalBytes, planes * (rows / 32), coreNum, 4096, 8192);
        int64_t lo = 32, hi = std::min<int64_t>(rows, 2048);
        int64_t maxDblTR = 0;
        while (lo <= hi) {
            int64_t mid = lo + (hi - lo) / 2;
            if (calcUbS2(mid, true) <= ubBytes) {
                maxDblTR = mid;
                lo = mid + 1;
            } else {
                hi = mid - 1;
            }
        }
        int64_t bestTR = maxDblTR;
        if (bestTR >= 32) {
            if (planes * CeilDiv(rows, bestTR) < targetCores && bestTR > 64) {
                int64_t needTiles = CeilDiv(targetCores, planes);
                int64_t aligned = AlignUp(CeilDiv(rows, needTiles), std::max<int64_t>(32, 32 / elementBytes));
                bestTR = std::min<int64_t>(maxDblTR, std::max<int64_t>(64, aligned));
            }
            if (bestTR < rows) {
                const int64_t step = std::max<int64_t>(1, 32 / elementBytes);
                if (bestTR >= step) bestTR = (bestTR / step) * step;
            }
            const int64_t outRowPitch = AlignUp(bestTR * elementBytes, rowPitchAlign);
            const int64_t nRTiles = CeilDiv(rows, bestTR);
            const int64_t tasks = planes * nRTiles;
            if (bestTR >= 32 && calcUbS2(bestTR, true) <= ubBytes &&
                nRTiles <= static_cast<int64_t>(UINT32_MAX) &&
                rows <= static_cast<int64_t>(UINT32_MAX)) {
                schMode = CTD_TPL_PLANE_GATHER;
                blockDim = CalcBlockDim(totalBytes, tasks, coreNum, 4096, 4096);
                td.totalBytes32 = (tasks <= static_cast<int64_t>(UINT32_MAX)) ? static_cast<uint32_t>(tasks) : 0U;
                td.p0 = static_cast<uint32_t>(rows);
                td.p1 = static_cast<uint32_t>(cols) |
                        (static_cast<uint32_t>(elementBytes) << 16) |
                        ((static_cast<uint32_t>(outerRank) & 0xFU) << 24);
                td.p2 = static_cast<uint32_t>(bestTR);
                td.p3 = static_cast<uint32_t>(outRowPitch);
                td.p4 = static_cast<uint32_t>(nRTiles);
                td.p5 = 0U;
                td.taskNum = static_cast<uint64_t>(tasks);
                for (int64_t a = 0; a < outerRank; ++a) {
                    td.inputStrides[a] = inStrides[a] * elementBytes;
                }
                td.meta0 = PackMeta0(static_cast<uint32_t>(rank), elemShift, 0,
                                     2 /*SKINNY_COL_GATHER*/, 1 /*dblBuf*/,
                                     outerContig ? 1U : 0U, blockDim);
                return true;
            }
        }
    }

    // 6c. Hardware VNCHWCONV (B8/B16/B32) & 8B Matrix Transpose
    const int64_t alignDim = (elementBytes == 1) ? 32 : 16;

    // 6c-0. Multi-plane batched canonical aligned small matrix (1D bulk DMA + K hardware VNCHWCONV!)
    const int64_t planeBytes6c = rows * cols * elementBytes;
    if (elementBytes <= 4 && isCanonicalMatPlane && rank == 3 && inStrides[0] == rows * cols &&
        planes >= 4 && planes <= static_cast<int64_t>(UINT32_MAX) &&
        (rows % alignDim == 0) &&
        (cols % ((elementBytes == 1) ? 32 : ((elementBytes == 2) ? 16 : 8)) == 0) &&
        planeBytes6c <= 8192) {
        const uint32_t bdBat = CalcBlockDim(totalBytes, planes, coreNum, 4096, 8192);
        const int64_t myMaxP = CeilDiv(planes, bdBat);
        const int64_t maxCap = std::min<int64_t>(255LL, std::min<int64_t>(static_cast<int64_t>(ubBytes / 4ULL), 32768LL) / planeBytes6c);
        int64_t batchP = std::min<int64_t>(myMaxP, maxCap);
        if (myMaxP >= 4 && batchP > myMaxP / 2) {
            batchP = std::max<int64_t>(2, myMaxP / 2);
        }
        if (batchP >= 2 && (4ULL * AlignUpU64(static_cast<uint64_t>(batchP * planeBytes6c), 128ULL) <= ubBytes)) {
            blockDim = bdBat;
            if (elementBytes == 1) schMode = CTD_TPL_MAT_B8;
            else if (elementBytes == 2) schMode = CTD_TPL_MAT_B16;
            else schMode = CTD_TPL_MAT_B32;
            td.totalBytes32 = static_cast<uint32_t>(planes);
            td.p0 = static_cast<uint32_t>(rows) | (static_cast<uint32_t>(cols) << 16);
            td.p1 = static_cast<uint32_t>(cols * elementBytes) | (static_cast<uint32_t>(rows * elementBytes) << 16);
            td.p2 = static_cast<uint32_t>(rows);
            td.p3 = static_cast<uint32_t>(cols);
            td.p4 = static_cast<uint32_t>(batchP);
            td.p5 = static_cast<uint32_t>(planeBytes6c);
            td.taskNum = static_cast<uint64_t>(planes);
            td.meta0 = PackMeta0(static_cast<uint32_t>(rank), elemShift, static_cast<uint32_t>(innerAxis),
                                 2U /*BATCHED_PLANES*/, 1U /*dblBuf*/, 1U /*fastContig32*/, blockDim);
            return true;
        }
    }

    const bool wantPackOut = (elementBytes <= 4) && isCanonicalMatPlane &&
                             rows <= 64 && ((rows * elementBytes) % 32 != 0) && cols >= 64;

    int64_t tileRows = 16;
    int64_t tileCols = 16;
    int64_t inPitch = 32;
    int64_t outPitch = 32;
    bool dblBuf = true;
    uint32_t matSubMode = 0U;

    if (wantPackOut) {
        tileRows = AlignUp(rows, alignDim);
        outPitch = AlignUp(tileRows * elementBytes, 32);
        auto packUbNeeded = [&](int64_t tc, bool dbl) -> uint64_t {
            const uint64_t ip = static_cast<uint64_t>(AlignUp(tc * elementBytes, 32));
            const uint64_t inB = AlignUpU64(static_cast<uint64_t>(tileRows) * ip, 128ULL);
            const uint64_t outB = AlignUpU64(static_cast<uint64_t>(tc * rows * elementBytes), 128ULL);
            const uint64_t pTmp = AlignUpU64(static_cast<uint64_t>(tc * outPitch), 128ULL);
            const uint64_t wB = (elementBytes == 1) ? (pTmp * 2ULL + outB * 2ULL) : 0ULL;
            return (dbl ? 2ULL : 1ULL) * (inB + outB) + pTmp + wB + kUbMaskReserve;
        };
        int64_t maxTC = (elementBytes == 1) ? 512 : ((elementBytes == 2) ? 512 : 256);
        tileCols = PreferredMatTile(cols, maxTC);
        if (tileCols < alignDim) tileCols = alignDim;
        while (packUbNeeded(tileCols, true) > ubBytes && tileCols > alignDim) {
            tileCols /= 2;
        }
        const int64_t targetCores = CalcBlockDim(totalBytes, planes * CeilDiv(cols, 64), coreNum, 4096, 8192);
        while (planes * CeilDiv(cols, tileCols) * 4 < targetCores * 3 && tileCols > 64) {
            tileCols /= 2;
        }
        if (packUbNeeded(tileCols, true) <= ubBytes) {
            inPitch = AlignUp(tileCols * elementBytes, 32);
            dblBuf = true;
            matSubMode = 1U;
        }
    }

    if (matSubMode == 0U) {
        auto calcInPitch = [&](int64_t tc) -> int64_t {
            if (isCanonicalMatPlane && (elementBytes <= 4) && cols <= tc && ((cols * elementBytes) % 32 == 0)) {
                return AlignUp(tc * elementBytes, 32);
            }
            return BankSafePitch(tc * elementBytes);
        };
        auto calcOutPitch = [&](int64_t tr) -> int64_t {
            if (isCanonicalMatPlane && (elementBytes <= 4) && rows <= tr && ((rows * elementBytes) % 32 == 0)) {
                return AlignUp(tr * elementBytes, 32);
            }
            if (elementBytes == 4) {
                return BankSafePitchB32Dst(tr * elementBytes);
            }
            return BankSafePitch(tr * elementBytes);
        };
        auto matUbNeeded = [&](int64_t tr, int64_t tc, bool dbl) -> uint64_t {
            const uint64_t ip = static_cast<uint64_t>(calcInPitch(tc));
            const uint64_t op = static_cast<uint64_t>(calcOutPitch(tr));
            const uint64_t inB = AlignUpU64(static_cast<uint64_t>(tr) * ip, 128ULL);
            const uint64_t outB = static_cast<uint64_t>(tc) * op;
            const uint64_t buf = inB + outB;
            const uint64_t tmpB = (elementBytes == 8) ? ((tc % 64 == 0) ? 41088ULL : 49280ULL) : 0ULL;
            return (dbl ? 2ULL : 1ULL) * buf + tmpB;
        };

        const int64_t rAl = AlignUp(rows, alignDim);
        const int64_t cAl = AlignUp(cols, alignDim);
        const bool alignedSmall1Core = (planes == 1) && (totalBytes <= 8192) &&
                                       ((rows * elementBytes) % 32 == 0) &&
                                       ((cols * elementBytes) % 32 == 0);
        if (alignedSmall1Core && rAl <= 4095 && cAl <= 4095 &&
            matUbNeeded(rAl, cAl, false) <= ubBytes) {
            tileRows = rAl;
            tileCols = cAl;
            dblBuf = false;
        } else {
            int64_t maxTileDim = (elementBytes <= 2) ? 256 : ((elementBytes == 4) ? 128 : 64);
            // Allow tileRows up to 256 for 1B (256B MTE3), 128 for 2B/4B, 64 for 8B
            tileRows = PreferredMatTile(rows, (elementBytes == 1) ? 256 : std::min<int64_t>(maxTileDim, 128));
            tileCols = PreferredMatTile(cols, maxTileDim);
            if (tileRows < alignDim) tileRows = alignDim;
            if (tileCols < alignDim) tileCols = alignDim;

            // For 1B/2B: prefer halving tileCols first so MTE3 write burst (tileRows*elemB) stays >= 256B!
            // For 4B: tileRows=64 already gives 256B MTE3 & half as many vnchwconv calls (nR16=4, nC8=16),
            // so prefer 64x128 (then try upgrading tileRows 64->80 for 3-wave 80x128!).
            while (matUbNeeded(tileRows, tileCols, true) > ubBytes && (tileRows > alignDim || tileCols > alignDim)) {
                if (elementBytes <= 2) {
                    if (tileCols >= tileRows && tileCols > alignDim) tileCols /= 2;
                    else tileRows /= 2;
                } else {
                    if (tileRows >= tileCols && tileRows > alignDim) tileRows /= 2;
                    else tileCols /= 2;
                }
            }
            dblBuf = (matUbNeeded(tileRows, tileCols, true) <= ubBytes);
            if (!dblBuf) {
                while (matUbNeeded(tileRows, tileCols, false) > ubBytes && (tileRows > alignDim || tileCols > alignDim)) {
                    if (elementBytes <= 2) {
                        if (tileCols >= tileRows && tileCols > alignDim) tileCols /= 2;
                        else tileRows /= 2;
                    } else {
                        if (tileRows >= tileCols && tileRows > alignDim) tileRows /= 2;
                        else tileCols /= 2;
                    }
                }
            }
            if (matUbNeeded(tileRows, tileCols, dblBuf) > ubBytes) {
                error = "insufficient UB for matrix transpose";
                return false;
            }

            const int64_t targetCores = CalcBlockDim(totalBytes, totalBytes / (16 * 16 * elementBytes), coreNum, 4096, 4096);
            if (totalBytes < 131072) {
                // Balanced medium-matrix tiling: avoid 64+1 remainder cliffs (e.g. mat_65x67_f32 -> 48x48!)
                if (tileRows > rAl) tileRows = rAl;
                if (tileCols > cAl) tileCols = cAl;
                const int64_t medMin = std::max<int64_t>(alignDim, 32);
                while (planes * CeilDiv(rows, tileRows) * CeilDiv(cols, tileCols) < targetCores &&
                       (tileRows > medMin || tileCols > medMin)) {
                    if (tileRows >= tileCols && tileRows > medMin) {
                        const int64_t nextTiles = CeilDiv(rows, tileRows) + 1;
                        int64_t nextT = std::max<int64_t>(medMin, AlignUp(CeilDiv(rows, nextTiles), alignDim));
                        if (nextT >= tileRows) nextT = std::max<int64_t>(medMin, tileRows - alignDim);
                        tileRows = nextT;
                    } else if (tileCols > medMin) {
                        const int64_t nextTiles = CeilDiv(cols, tileCols) + 1;
                        int64_t nextT = std::max<int64_t>(medMin, AlignUp(CeilDiv(cols, nextTiles), alignDim));
                        if (nextT >= tileCols) nextT = std::max<int64_t>(medMin, tileCols - alignDim);
                        tileCols = nextT;
                    } else {
                        break;
                    }
                }
            } else {
                const int64_t minSplit = 64;
                // Only split large tiles when tasks < targetCores AND splitting strictly lowers max work per core!
                while (planes * CeilDiv(rows, tileRows) * CeilDiv(cols, tileCols) < targetCores &&
                       (tileRows > minSplit || tileCols > minSplit)) {
                    const int64_t curTasks = planes * CeilDiv(rows, tileRows) * CeilDiv(cols, tileCols);
                    const int64_t curWork = CeilDiv(curTasks, targetCores) * tileRows * tileCols;
                    int64_t nextR = tileRows, nextC = tileCols;
                    if (tileCols >= tileRows && tileCols > minSplit) nextC /= 2;
                    else if (tileRows > minSplit) nextR /= 2;
                    else break;
                    const int64_t newTasks = planes * CeilDiv(rows, nextR) * CeilDiv(cols, nextC);
                    const int64_t newWork = CeilDiv(newTasks, targetCores) * nextR * nextC;
                    if (newWork < curWork) {
                        tileRows = nextR;
                        tileCols = nextC;
                    } else {
                        break;
                    }
                }
            }
        }
        inPitch = calcInPitch(tileCols);
        outPitch = calcOutPitch(tileRows);
    }

    const int64_t nRowTiles = CeilDiv(rows, tileRows);
    const int64_t nColTiles = CeilDiv(cols, tileCols);
    const int64_t tasks = planes * nRowTiles * nColTiles;

    int64_t outStrideInner = 1;
    for (int64_t a = lastAxis; a > innerAxis; --a) {
        outStrideInner *= outDims[a];
    }

    const bool fastContig32 = isCanonicalMatPlane &&
                              ((rank == 2) || (rank == 3 && innerAxis == 1 && inStrides[0] == rows * cols)) &&
                              rows <= static_cast<int64_t>(UINT32_MAX) &&
                              cols <= static_cast<int64_t>(UINT32_MAX) &&
                              tasks <= static_cast<int64_t>(UINT32_MAX);

    blockDim = CalcBlockDim(totalBytes, tasks, coreNum, 4096, 4096);
    // Avoid a second pass for packed rows or a single dense 2-D tile grid.
    const bool grid = fastContig32 && planes == 1 && nRowTiles > 1 && nColTiles > 1;
    if ((matSubMode == 1U || grid) && tasks <= coreNum && tasks * 3 <= 4LL * blockDim)
        blockDim = static_cast<uint32_t>(tasks);
    if (elementBytes == 1) schMode = CTD_TPL_MAT_B8;
    else if (elementBytes == 2) schMode = CTD_TPL_MAT_B16;
    else if (elementBytes == 4) schMode = CTD_TPL_MAT_B32;
    else schMode = CTD_TPL_MAT_B64_GEN;

    // Map full row bands to independent affine planes. Preserve the tile height,
    // fuse the inner column grid only when all output bands have the same length.
    if (matSubMode == 0 && grid && rank == 2 && elementBytes <= 2 && totalBytes <= INT32_MAX &&
        rows % tileRows == 0 && cols * elementBytes <= 128 && tileRows <= 4095 && nRowTiles <= coreNum) {
        const int64_t pitch = BankSafePitch(cols * elementBytes);
        const int64_t bytes = AlignUp(tileRows * pitch, 128);
        if (bytes + AlignUp(cols, alignDim) * outPitch <= ubBytes && outPitch <= 65535) {
            blockDim = static_cast<uint32_t>(nRowTiles);
            td.meta0 = PackMeta0(rank, elemShift, innerAxis, 4U, 0, 0, blockDim);
            td.totalBytes32 = static_cast<uint32_t>(bytes);
            td.p0 = static_cast<uint32_t>(tileRows | (cols << 16));
            td.p1 = static_cast<uint32_t>(pitch | (outPitch << 16));
            td.p2 = static_cast<uint32_t>(cols * elementBytes);
            td.p3 = static_cast<uint32_t>(rows * elementBytes);
            td.p4 = static_cast<uint32_t>(tileRows * cols * elementBytes);
            td.p5 = static_cast<uint32_t>(tileRows * elementBytes);
            dataSizeOut = 32U;
            return true;
        }
    }

    const int64_t rAlCheck = AlignUp(rows, alignDim);
    const int64_t cAlCheck = AlignUp(cols, alignDim);
    if (elementBytes <= 4 && matSubMode == 0U && fastContig32 && tasks == 1 && blockDim == 1 &&
        planes == 1 && totalBytes <= 8192 && rows == rAlCheck && cols == cAlCheck &&
        inPitch == cols * elementBytes && outPitch == rows * elementBytes) {
        matSubMode = 3U;
        td.totalBytes32 = 1U;
        td.p0 = static_cast<uint32_t>(tileRows) | (static_cast<uint32_t>(tileCols) << 16);
        td.p1 = static_cast<uint32_t>(inPitch) | (static_cast<uint32_t>(outPitch) << 16);
        td.p2 = static_cast<uint32_t>(rows);
        td.p3 = static_cast<uint32_t>(cols);
        td.p4 = static_cast<uint32_t>(totalBytes);
        td.p5 = 1U;
        td.meta0 = PackMeta0(static_cast<uint32_t>(rank), elemShift, static_cast<uint32_t>(innerAxis),
                             3U /*SINGLE_TILE_1CORE*/, 0U, 1U, 1U);
        return true;
    }
    // Each independent plane fits in a single tile. All plane starts are affine.
    if (matSubMode == 0 && elementBytes <= 4 && rank == 3 && innerAxis < lastAxis &&
        nRowTiles == 1 && nColTiles == 1 && planes <= coreNum && totalBytes <= INT32_MAX &&
        tileRows <= 4095 && tileCols <= 4095 && inPitch <= 65535 && outPitch <= 65535) {
        blockDim = static_cast<uint32_t>(planes);
        td.meta0 = PackMeta0(rank, elemShift, innerAxis, 4U, 0, 0, blockDim);
        td.totalBytes32 = static_cast<uint32_t>(AlignUp(tileRows * inPitch, 128));
        td.p0 = static_cast<uint32_t>(rows) | (static_cast<uint32_t>(cols) << 16);
        td.p1 = static_cast<uint32_t>(inPitch) | (static_cast<uint32_t>(outPitch) << 16);
        td.p2 = static_cast<uint32_t>(inStrides[lastAxis] * elementBytes);
        td.p3 = static_cast<uint32_t>(outStrideInner * elementBytes);
        td.p4 = static_cast<uint32_t>(inStrides[1 - innerAxis] * elementBytes);
        td.p5 = static_cast<uint32_t>((innerAxis == 0 ? rows : rows * cols) * elementBytes);
        // For x[R,P,C] -> y[C,P,R], transpose adjacent planes as one R x (2*C) tile.
        // The last core may own just one plane. Output planes retain their original stride.
        if (planes >= 2 && innerAxis == 0 && td.p4 == cols * elementBytes &&
            td.p2 == planes * td.p4 && td.p3 == planes * td.p5 && 2 * cols * elementBytes <= 128) {
            const int64_t pairPitch = BankSafePitch(2 * cols * elementBytes);
            const int64_t pairIn = AlignUp(tileRows * pairPitch, 128);
            const int64_t outRows = AlignUp(2 * cols, 32 / elementBytes);
            if (pairIn + outRows * outPitch + kUbMaskReserve <= ubBytes) {
                blockDim = static_cast<uint32_t>((planes + 1) / 2);
                td.meta0 = PackMeta0(rank, elemShift, innerAxis, 8U, 0, 0, blockDim);
                td.totalBytes32 = static_cast<uint32_t>(pairIn);
                td.p1 = static_cast<uint32_t>(pairPitch) | (static_cast<uint32_t>(outPitch) << 16);
            }
        }
        dataSizeOut = 32U;
        return true;
    }

    td.totalBytes32 = fastContig32 ? static_cast<uint32_t>(tasks) : 0U;
    td.p0 = static_cast<uint32_t>(tileRows) | (static_cast<uint32_t>(tileCols) << 16);
    td.p1 = static_cast<uint32_t>(inPitch) | (static_cast<uint32_t>(outPitch) << 16);
    td.p2 = fastContig32 ? static_cast<uint32_t>(rows) : 0U;
    td.p3 = fastContig32 ? static_cast<uint32_t>(cols) : 0U;
    td.p4 = static_cast<uint32_t>(std::min<int64_t>(nRowTiles, UINT32_MAX));
    td.p5 = static_cast<uint32_t>(std::min<int64_t>(nColTiles, UINT32_MAX));
    td.taskNum = static_cast<uint64_t>(tasks);
    td.aux0 = static_cast<uint64_t>(inStrides[lastAxis] * elementBytes);
    td.aux1 = static_cast<uint64_t>(outStrideInner * elementBytes);
    td.meta0 = PackMeta0(static_cast<uint32_t>(rank), elemShift, static_cast<uint32_t>(innerAxis),
                         matSubMode, dblBuf ? 1U : 0U, fastContig32 ? 1U : 0U, blockDim);
    return true;
}

} // namespace confusion_transpose_d

namespace optiling {

constexpr uint32_t WS_SYS_SIZE = 0U;

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum == 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static int64_t GetElementBytes(ge::DataType dtype)
{
    switch (dtype) {
        case ge::DT_INT8:
        case ge::DT_UINT8:
            return 1;
        case ge::DT_FLOAT16:
        case ge::DT_BF16:
        case ge::DT_INT16:
        case ge::DT_UINT16:
            return 2;
        case ge::DT_FLOAT:
        case ge::DT_INT32:
        case ge::DT_UINT32:
            return 4;
        case ge::DT_INT64:
        case ge::DT_UINT64:
            return 8;
        default:
            return 0;
    }
}

static ge::graphStatus ConfusionTransposeDTilingFunc(gert::TilingContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    uint64_t ubSize = 0;
    int64_t coreNum = 0;
    OP_CHECK_IF(GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetPlatformInfo error"), return ge::GRAPH_FAILED);

    const auto* inputShape = context->GetInputShape(0);
    const auto* outputShape = context->GetOutputShape(0);
    const auto* inputDesc = context->GetInputDesc(0);
    const auto* outputDesc = context->GetOutputDesc(0);
    const auto* attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, outputShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    OP_CHECK_NULL_WITH_CONTEXT(context, outputDesc);
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const auto* permAttr = attrs->GetListInt(0);
    const auto* shapeAttr = attrs->GetListInt(1);
    const auto* transposeFirst = attrs->GetBool(2);
    OP_CHECK_NULL_WITH_CONTEXT(context, permAttr);
    OP_CHECK_NULL_WITH_CONTEXT(context, shapeAttr);
    OP_CHECK_NULL_WITH_CONTEXT(context, transposeFirst);

    const int64_t elementBytes = GetElementBytes(inputDesc->GetDataType());
    OP_CHECK_IF(elementBytes == 0 || outputDesc->GetDataType() != inputDesc->GetDataType(),
                OP_LOGE(context, "unsupported or mismatched dtype"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(inputDesc->GetStorageFormat() != ge::FORMAT_ND || outputDesc->GetStorageFormat() != ge::FORMAT_ND,
                OP_LOGE(context, "ConfusionTransposeD requires ND format"), return ge::GRAPH_FAILED);

    std::vector<int64_t> inputDims;
    const auto& storageShape = inputShape->GetStorageShape();
    inputDims.reserve(storageShape.GetDimNum());
    for (size_t i = 0; i < storageShape.GetDimNum(); ++i) {
        inputDims.push_back(storageShape.GetDim(i));
    }
    std::vector<int64_t> permutation;
    permutation.reserve(permAttr->GetSize());
    for (size_t i = 0; i < permAttr->GetSize(); ++i) {
        permutation.push_back(permAttr->GetData()[i]);
    }
    std::vector<int64_t> reshapeShape;
    reshapeShape.reserve(shapeAttr->GetSize());
    for (size_t i = 0; i < shapeAttr->GetSize(); ++i) {
        reshapeShape.push_back(shapeAttr->GetData()[i]);
    }

    confusion_transpose_d::ShapePlan plan;
    std::string error;
    OP_CHECK_IF(!confusion_transpose_d::BuildShapePlan(inputDims, permutation, reshapeShape,
                                                       *transposeFirst, plan, error),
                OP_LOGE(context, "invalid reshape/transpose: %s", error.c_str()), return ge::GRAPH_FAILED);

    const auto& outputStorageShape = outputShape->GetStorageShape();
    OP_CHECK_IF(outputStorageShape.GetDimNum() != plan.outputShape.size(),
                OP_LOGE(context, "output rank mismatch"), return ge::GRAPH_FAILED);
    for (size_t i = 0; i < plan.outputShape.size(); ++i) {
        OP_CHECK_IF(outputStorageShape.GetDim(i) != plan.outputShape[i],
                    OP_LOGE(context, "output shape mismatch"), return ge::GRAPH_FAILED);
    }

    auto* rawTiling = context->GetRawTilingData();
    OP_CHECK_NULL_WITH_CONTEXT(context, rawTiling);
    OP_CHECK_IF(rawTiling->GetCapacity() < sizeof(ConfusionTransposeDTilingData),
                OP_LOGE(context, "tiling capacity too small"), return ge::GRAPH_FAILED);
    auto* rawBytes = reinterpret_cast<uint8_t*>(rawTiling->GetData());
    OP_CHECK_NULL_WITH_CONTEXT(context, rawBytes);

    uint32_t blockDim = 1U;
    uint32_t schMode = CTD_TPL_IDENTITY;
    uint32_t dataSize = sizeof(ConfusionTransposeDTilingData);
    OP_CHECK_IF(!confusion_transpose_d::PlanTiling(plan, elementBytes, coreNum, ubSize,
                                                   rawTiling->GetCapacity(), rawBytes,
                                                   dataSize, blockDim, schMode, error),
                OP_LOGE(context, "PlanTiling failed: %s", error.c_str()), return ge::GRAPH_FAILED);

    rawTiling->SetDataSize(dataSize);

    uint64_t tilingKey = GET_TPL_TILING_KEY(CTD_TPL_IDENTITY);
    switch (schMode) {
        case CTD_TPL_IDENTITY:      tilingKey = GET_TPL_TILING_KEY(CTD_TPL_IDENTITY); break;
        case CTD_TPL_PERIODIC:      tilingKey = GET_TPL_TILING_KEY(CTD_TPL_PERIODIC); break;
        case CTD_TPL_TINY_GATHER:   tilingKey = GET_TPL_TILING_KEY(CTD_TPL_TINY_GATHER); break;
        case CTD_TPL_BLOCK_ALIGNED: tilingKey = GET_TPL_TILING_KEY(CTD_TPL_BLOCK_ALIGNED); break;
        case CTD_TPL_PLANE_GATHER:  tilingKey = GET_TPL_TILING_KEY(CTD_TPL_PLANE_GATHER); break;
        case CTD_TPL_MAT_B8:        tilingKey = GET_TPL_TILING_KEY(CTD_TPL_MAT_B8); break;
        case CTD_TPL_MAT_B16:       tilingKey = GET_TPL_TILING_KEY(CTD_TPL_MAT_B16); break;
        case CTD_TPL_MAT_B32:       tilingKey = GET_TPL_TILING_KEY(CTD_TPL_MAT_B32); break;
        default:                    tilingKey = GET_TPL_TILING_KEY(CTD_TPL_MAT_B64_GEN); break;
    }

    auto* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE;
    context->SetBlockDim(blockDim);
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForConfusionTransposeD([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct ConfusionTransposeDCompileInfo {};

IMPL_OP_OPTILING(ConfusionTransposeD)
    .Tiling(ConfusionTransposeDTilingFunc)
    .TilingParse<ConfusionTransposeDCompileInfo>(TilingParseForConfusionTransposeD);

} // namespace optiling
