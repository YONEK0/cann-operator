#include "register/op_def_registry.h"
#include "register/op_impl_registry.h"
#include "op_common/op_host/util/platform_util.h"
#include <algorithm>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>
#include "exe_graph/runtime/tiling_context.h"
#include "../op_kernel/concat_d_tiling_data.h"
#include "../op_kernel/concat_d_tiling_key.h"

namespace {
namespace concat_d_plan {

constexpr uint64_t LIMIT = static_cast<uint64_t>(INT64_MAX);
constexpr uint64_t MICRO_MAX_BYTES = 16384ULL;
constexpr uint64_t MICRO_1D_MAX_BYTES = 32768ULL;
constexpr uint64_t MICRO_UB_LIMIT = 176ULL * 1024ULL;
constexpr uint64_t PINGPONG_SLOT_MAX = 94ULL * 1024ULL;
constexpr uint64_t L2_BYPASS_THRESHOLD = 64ULL * 1024ULL * 1024ULL;

// NarrowGather UB limits (all strictly <= 192 KiB with generous meta headroom)
constexpr uint32_t G4_STAGE_SLOT = 36864U;   // 36 KiB x 2 = 72 KiB
constexpr uint32_t G4_MAX_ELEMS  = 8128U;    // align64 <= 8192 (32 KiB x 2 + 32 KiB idx)
constexpr uint32_t G2_STAGE_SLOT = 24576U;   // 24 KiB x 2 = 48 KiB
constexpr uint32_t G2_MAX_ELEMS  = 10112U;   // align128 <= 10240 (20 KiB x 2 + 40 KiB idx)
constexpr uint32_t G1_STAGE_SLOT = 12288U;   // 12 KiB x 2 = 24 KiB
constexpr uint32_t G1_MAX_ELEMS  = 10112U;   // align128 <= 10240 (10 KiB x 2 + 40 KiB idx)

inline uint64_t Gcd(uint64_t a, uint64_t b) {
    while (b != 0) {
        const uint64_t r = a % b;
        a = b;
        b = r;
    }
    return a;
}

inline uint64_t AlignUp(uint64_t v, uint64_t a) {
    return (v + a - 1ULL) / a * a;
}

// Skew per-input gather stage stride by +32B when Align32(rows * w) is a multiple of 256B
// (eliminates 8/16-way vgather UB bank conflicts across inputs on Ascend 910B!)
inline uint64_t StageStride32(uint64_t rawBytes) {
    const uint64_t a = (rawBytes + 31ULL) & ~31ULL;
    return ((a & 255ULL) == 0ULL && a > 0ULL) ? (a + 32ULL) : a;
}

// Hardware-matched core ramp for pure 1D DMA & AlignedRowPack on Ascend 910B4 (40 AIV):
// Keeps 16 KiB/core up to 8 cores (128 KiB -> 8), holds 8 cores through 512 KiB,
// 16 cores through 4.5 MiB (empirically verified: 40-core dispatch cliff costs +18..44% on 2M-4M!),
// and 40 cores at > 4.5 MiB.
inline uint64_t CalcUsefulCoresDma(uint64_t totalBytes, uint64_t maxCores) {
    if (totalBytes <= MICRO_MAX_BYTES) return 1ULL;
    if (totalBytes <= 131072ULL) return std::min<uint64_t>(maxCores, (totalBytes + 16383ULL) / 16384ULL);
    if (totalBytes <= 524288ULL) return std::min<uint64_t>(maxCores, 8ULL);
    if (totalBytes <= 4718592ULL) return std::min<uint64_t>(maxCores, 16ULL);
    return maxCores;
}

// General multi-row DMA fallback (RowsPingPong):
// 16 KiB/core through 256 KiB (16 cores), holds 16 cores through 4.5 MiB before jumping to 40 cores.
inline uint64_t CalcUsefulCoresRows(uint64_t totalBytes, uint64_t maxCores) {
    if (totalBytes <= MICRO_MAX_BYTES) return 1ULL;
    if (totalBytes <= 262144ULL) return std::min<uint64_t>(maxCores, (totalBytes + 16383ULL) / 16384ULL);
    if (totalBytes <= 4718592ULL) return std::min<uint64_t>(maxCores, 16ULL);
    return maxCores;
}

// Compute-heavier / unaligned-2D paths (Gather & Rows):
// Keeps full 16 KiB/core up to 16 cores (128K->8, 200K->13, 256K..1.5M->16),
// and ramps to 40 cores earlier (>= 1.5 MiB, or >= 512 KiB for 1B Gather's 3-op vconv+vgather+vconv).
inline uint64_t CalcUsefulCoresWork(uint64_t totalBytes, uint64_t maxCores, bool heavy1B = false) {
    if (totalBytes <= MICRO_MAX_BYTES) return 1ULL;
    const uint64_t by16K = (totalBytes + 16383ULL) / 16384ULL;
    if (heavy1B) {
        if (totalBytes <= 262144ULL) return std::min<uint64_t>(maxCores, by16K);
        if (totalBytes <= 524288ULL) return std::min<uint64_t>(maxCores, std::max<uint64_t>(16ULL, by16K));
        return std::min<uint64_t>(maxCores, by16K);
    }
    if (totalBytes <= 262144ULL) return std::min<uint64_t>(maxCores, by16K);
    if (totalBytes <= 1572864ULL) return std::min<uint64_t>(maxCores, 16ULL);
    return maxCores;
}

inline uint64_t CalcPingPongSlot(uint64_t perCoreBytes, uint64_t maxSlot) {
    if (perCoreBytes <= 262144ULL) return std::min<uint64_t>(maxSlot, 49152ULL);
    return maxSlot;
}

inline bool Mul(uint64_t a, uint64_t b, uint64_t& result) {
    if (b != 0 && a > LIMIT / b) return false;
    result = a * b;
    return true;
}

inline bool Infer(const std::vector<std::vector<int64_t>>& inputs, int64_t axis,
                  std::vector<int64_t>& output, bool allowUnknown = true) {
    if (inputs.empty()) return false;
    const std::vector<int64_t>* base = nullptr;
    bool unknownRank = false;
    for (const auto& shape : inputs) {
        if (shape.size() == 1 && shape[0] == -2 && allowUnknown) { unknownRank = true; continue; }
        if (shape.empty() || shape.size() > 25) return false;
        for (int64_t d : shape) if (d < (allowUnknown ? -1 : 0)) return false;
        if (base == nullptr) base = &shape;
    }
    if (base == nullptr) { output = {-2}; return allowUnknown; }
    int64_t rank = static_cast<int64_t>(base->size());
    if (axis < -rank || axis >= rank) return false;
    if (axis < 0) axis += rank;
    output = *base;
    uint64_t sum = 0;
    bool unknownAxis = unknownRank;
    for (const auto& shape : inputs) {
        if (shape.size() == 1 && shape[0] == -2 && allowUnknown) continue;
        if (shape.size() != base->size()) return false;
        for (int64_t d = 0; d < rank; ++d) {
            if (d == axis) continue;
            if (output[d] >= 0 && shape[d] >= 0 && output[d] != shape[d]) return false;
            if (output[d] < 0 && shape[d] >= 0) output[d] = shape[d];
        }
        if (shape[axis] < 0) unknownAxis = true;
        else {
            if (sum > LIMIT - static_cast<uint64_t>(shape[axis])) return false;
            sum += static_cast<uint64_t>(shape[axis]);
        }
    }
    output[axis] = unknownAxis ? -1 : static_cast<int64_t>(sum);
    return true;
}

struct NarrowCandidate {
    bool valid = false;
    uint32_t laneSubMode = 0; // 0=4B, 1=2B, 2=1B
    uint32_t batch = 0;
    uint32_t gRows = 1;
    uint32_t cores = 1;
    uint32_t totalStageBytes = 0;
};

inline NarrowCandidate TryPlanNarrowGather(
    uint64_t outerCount, uint64_t outputRowBytes, uint32_t rowAlign,
    const std::vector<uint64_t>& widths, uint64_t maxCores, uint64_t ubBytes,
    bool allMod4, bool allMod2, bool allEqWidth, uint64_t maxNonZeroW, bool allowMicro) {
    NarrowCandidate cand{};
    const uint64_t minOuter = allowMicro ? 8ULL : 16ULL;
    if (ubBytes < 188416ULL || outerCount < minOuter || outputRowBytes == 0 ||
        widths.size() > CONCAT_D_MAX_CACHED_INPUTS || maxNonZeroW > 1024ULL ||
        outputRowBytes > 8192ULL) {
        return cand;
    }

    uint32_t lane = 2U;
    uint32_t elemBytes = 1U;
    uint32_t stageCap = G1_STAGE_SLOT;
    uint32_t maxElems = G1_MAX_ELEMS;
    if (allMod4) {
        lane = 0U; elemBytes = 4U; stageCap = G4_STAGE_SLOT; maxElems = G4_MAX_ELEMS;
    } else if (allMod2) {
        lane = 1U; elemBytes = 2U; stageCap = G2_STAGE_SLOT; maxElems = G2_MAX_ELEMS;
    }

    const uint32_t rowElems = static_cast<uint32_t>(outputRowBytes / elemBytes);
    if (rowElems == 0U || rowElems > maxElems) return cand;

    const uint32_t gRows = static_cast<uint32_t>(8ULL / Gcd(rowElems, 8ULL));
    const uint64_t seedElems = static_cast<uint64_t>(gRows) * rowElems;
    if (seedElems > 2048ULL) return cand;
    if (maxNonZeroW > 512ULL && (!allEqWidth || seedElems > 640ULL)) return cand;
    if (allowMicro && seedElems > std::max<uint64_t>(256ULL, outerCount * 4ULL)) return cand;

    // Core partitioning on rowAlign-row units so adjacent cores never share a 32B GM block
    const uint64_t units = (outerCount + rowAlign - 1ULL) / rowAlign;
    const uint64_t totalBytes = outerCount * outputRowBytes;
    const uint64_t usefulByBytes = CalcUsefulCoresWork(totalBytes, maxCores, lane == 2U);
    uint64_t cores = std::min<uint64_t>(maxCores, std::min<uint64_t>(units, usefulByBytes));
    if (cores < 1ULL) cores = 1ULL;

    const uint64_t maxCoreUnits = (units + cores - 1ULL) / cores;
    const uint64_t maxCoreRows = std::min<uint64_t>(outerCount, maxCoreUnits * rowAlign);

    // Guard against expensive scalar index seeding when rows are wide & per-core row count is small;
    // allow equal-width cases with large per-core row count (>= 48, e.g. YOLO [1600,85]x3 & [1024,150]x2 -> -21..-29%!)
    if (!allowMicro && maxNonZeroW > 512ULL && maxCoreRows < 48ULL) {
        return cand;
    }
    if (!allowMicro && widths.size() <= 4ULL && seedElems > 512ULL && maxNonZeroW >= 128ULL &&
        !(allEqWidth && maxCoreRows >= 48ULL) && seedElems > maxCoreRows * 8ULL) {
        return cand;
    }

    auto stageBytesFor = [&](uint32_t b) -> uint64_t {
        uint64_t sum = 0;
        for (uint64_t w : widths) {
            if (w == 0) continue;
            sum += StageStride32(static_cast<uint64_t>(b) * w);
        }
        return sum;
    };

    uint32_t maxB = static_cast<uint32_t>(std::min<uint64_t>(maxElems / rowElems, 4095ULL));
    if (maxB < gRows) return cand;

    // Limit maxB so per-tile stage fits stageCap
    while (maxB >= gRows && stageBytesFor(maxB) > stageCap) {
        if (maxB > 256U) maxB = (maxB * 3U) / 4U;
        else --maxB;
    }
    if (maxB < gRows || stageBytesFor(maxB) > stageCap) return cand;

    // Clamp to maxCoreRows (keeping >= gRows so index table is always valid for any tile n <= batch)
    uint32_t batch = maxB;
    if (maxCoreRows < batch) {
        batch = static_cast<uint32_t>(std::max<uint64_t>(gRows, maxCoreRows));
    }
    // Prefer rowAlign multiple when larger than 2*rowAlign (keeps internal MTE3 writes 32B-aligned)
    if (batch >= rowAlign * 2U && batch < maxCoreRows) {
        uint32_t alignedB = (batch / rowAlign) * rowAlign;
        if (alignedB >= gRows) batch = alignedB;
    }
    const uint64_t stB = stageBytesFor(batch);
    if (stB > stageCap || static_cast<uint64_t>(batch) * rowElems > maxElems) return cand;

    cand.valid = true;
    cand.laneSubMode = lane;
    cand.batch = batch;
    cand.gRows = gRows;
    cand.cores = static_cast<uint32_t>(cores);
    cand.totalStageBytes = static_cast<uint32_t>(stB);
    return cand;
}

// Host-precomputed gather index builder into unused ConcatDTilingData::extWidths[256] (zero opParaSize bloat!)
// Only used when inputCount <= 8 (all widths already live in ConcatDHeader::cachedWidths[0..7]).
// Returns subMode: 1=full idx (<=256 elems, zero device loop/doubling!), 2=seedIdx+vadds, 3=seedIdx+seedStep, 0=fallback.
inline uint32_t TryFillPrecompGather(
    const std::vector<uint64_t>& widths, uint32_t rows, uint32_t gRows, uint32_t rowElems,
    uint32_t elemShift, uint32_t byteScale, bool allEqWidth, size_t tilingCapacity,
    ConcatDTilingData& plan, uint32_t& outExtU32) {
    outExtU32 = 0U;
    if (widths.size() > CONCAT_D_HEADER_WIDTHS) return 0U;
    const uint64_t totalElems = static_cast<uint64_t>(rows) * rowElems;
    const uint32_t elemStep = (1U << elemShift) * byteScale;
    uint32_t seedRows = rows;
    uint32_t sub = 1U;
    if (totalElems <= 256ULL) {
        seedRows = rows;
        sub = 1U;
    } else if (allEqWidth && rows > gRows && static_cast<uint64_t>(gRows) * rowElems <= 256ULL) {
        seedRows = gRows;
        sub = 2U;
    } else if (!allEqWidth && rows > gRows && static_cast<uint64_t>(gRows) * rowElems <= 128ULL) {
        seedRows = gRows;
        sub = 3U;
    } else {
        return 0U;
    }
    const uint32_t seedElems = seedRows * rowElems;
    const uint32_t needU32 = (sub == 3U) ? (128U + seedElems) : seedElems;
    if (AlignUp(sizeof(ConcatDHeader) + static_cast<uint64_t>(needU32) * sizeof(uint32_t), 32ULL) > tilingCapacity) {
        return 0U;
    }
    uint32_t colBase = 0U;
    uint32_t stOff = 0U;
    for (size_t i = 0; i < widths.size(); ++i) {
        const uint32_t wBytes = static_cast<uint32_t>(widths[i]);
        if (wBytes == 0U) continue;
        const uint32_t wElems = wBytes >> elemShift;
        const uint32_t baseByte = stOff * byteScale;
        const uint32_t rowStrideByte = wBytes * byteScale;
        const uint32_t stepVal = seedRows * rowStrideByte;
        for (uint32_t r = 0U; r < seedRows; ++r) {
            uint32_t cur = baseByte + r * rowStrideByte;
            const uint32_t pos = r * rowElems + colBase;
            for (uint32_t c = 0U; c < wElems; ++c) {
                plan.extWidths[pos + c] = cur;
                if (sub == 3U) {
                    plan.extWidths[128U + pos + c] = stepVal;
                }
                cur += elemStep;
            }
        }
        colBase += wElems;
        stOff += static_cast<uint32_t>(StageStride32(static_cast<uint64_t>(rows) * wBytes));
    }
    outExtU32 = needU32;
    return sub;
}

inline bool Build(const std::vector<std::vector<int64_t>>& shapes, int64_t axis,
                  uint64_t elementBytes, uint64_t ubBytes, uint64_t maxCores,
                  size_t tilingCapacity, ConcatDTilingData& plan,
                  uint32_t& outBlocks, uint32_t& outSchMode, size_t& outTilingBytes) {
    std::vector<int64_t> output;
    if (!Infer(shapes, axis, output, false) || maxCores == 0 || ubBytes < 4096 ||
        (elementBytes != 1 && elementBytes != 2 && elementBytes != 4 && elementBytes != 8)) {
        return false;
    }
    if (axis < 0) axis += static_cast<int64_t>(output.size());

    plan = {};
    auto& h = plan.hdr;
    const uint64_t axisU64 = static_cast<uint64_t>(axis);
    const uint32_t inputCount = static_cast<uint32_t>(shapes.size());
    uint64_t outerCount = 1ULL;
    uint64_t innerBytes = elementBytes;
    for (int64_t d = 0; d < axis; ++d) {
        if (!Mul(outerCount, static_cast<uint64_t>(output[d]), outerCount)) return false;
    }
    for (size_t d = static_cast<size_t>(axis + 1); d < output.size(); ++d) {
        if (!Mul(innerBytes, static_cast<uint64_t>(output[d]), innerBytes)) return false;
    }
    uint64_t outputRowBytes = 0ULL;
    uint64_t totalBytes = 0ULL;
    if (!Mul(static_cast<uint64_t>(output[axis]), innerBytes, outputRowBytes) ||
        !Mul(outerCount, outputRowBytes, totalBytes)) {
        return false;
    }

    std::vector<uint64_t> widths(shapes.size(), 0ULL);
    bool allAligned32 = true;
    bool allMod4 = true;
    bool allMod2 = true;
    bool allFitU32 = true;
    uint32_t activeInputs = 0U;
    uint32_t lastActiveIdx = 0U;
    uint64_t maxNonZeroW = 0ULL;
    uint64_t firstNonZeroW = 0ULL;
    bool allEqWidth = true;
    uint64_t microLocalBytes = 0ULL;
    uint64_t stage1DBytes = 0ULL;

    for (size_t i = 0; i < shapes.size(); ++i) {
        uint64_t w = 0ULL;
        if (!Mul(static_cast<uint64_t>(shapes[i][axis]), innerBytes, w)) return false;
        widths[i] = w;
        if (w > UINT32_MAX) allFitU32 = false;
        if (w > 0ULL) {
            ++activeInputs;
            lastActiveIdx = static_cast<uint32_t>(i);
            if (w > maxNonZeroW) maxNonZeroW = w;
            if (firstNonZeroW == 0ULL) firstNonZeroW = w;
            else if (w != firstNonZeroW) allEqWidth = false;
            if ((w & 31ULL) != 0ULL) allAligned32 = false;
            if ((w & 3ULL) != 0ULL) allMod4 = false;
            if ((w & 1ULL) != 0ULL) allMod2 = false;
            if (totalBytes > 0 && totalBytes <= MICRO_1D_MAX_BYTES && shapes.size() <= CONCAT_D_MAX_CACHED_INPUTS) {
                microLocalBytes += AlignUp(w, 32ULL) * outerCount;
                stage1DBytes += StageStride32(w * outerCount);
            }
        }
    }

    uint32_t flags = 0U;
    if (allAligned32) flags |= CONCAT_D_FLAG_ALL_ALIGNED32;
    if (allMod4)      flags |= CONCAT_D_FLAG_ALL_MOD4;
    if (allMod2)      flags |= CONCAT_D_FLAG_ALL_MOD2;
    if (allEqWidth && firstNonZeroW > 0ULL) flags |= CONCAT_D_FLAG_ALL_EQ_WIDTH;
    if (totalBytes >= L2_BYPASS_THRESHOLD) flags |= CONCAT_D_FLAG_L2_BYPASS;
    h.param2 = activeInputs;

    uint32_t cachedCount = 0U;
    if (allFitU32 && shapes.size() <= CONCAT_D_MAX_CACHED_INPUTS) {
        const size_t needBytes = (shapes.size() <= CONCAT_D_HEADER_WIDTHS)
                                     ? sizeof(ConcatDHeader)
                                     : static_cast<size_t>(AlignUp(
                                           sizeof(ConcatDHeader) + shapes.size() * sizeof(uint32_t), 32ULL));
        if (needBytes <= tilingCapacity) {
            cachedCount = inputCount;
            for (size_t i = 0; i < shapes.size(); ++i) {
                if (i < CONCAT_D_HEADER_WIDTHS) h.cachedWidths[i] = static_cast<uint32_t>(widths[i]);
                if (shapes.size() > CONCAT_D_HEADER_WIDTHS) plan.extWidths[i] = static_cast<uint32_t>(widths[i]);
            }
        }
    }

    // Standard 2-slot ping-pong UB slot budget (no UB meta buffer needed -> up to 94 KiB x 2!)
    const uint64_t ubReserve = std::min<uint64_t>(4096ULL, ubBytes / 16ULL);
    const uint64_t maxSlot = std::min<uint64_t>(PINGPONG_SLOT_MAX, ((ubBytes - ubReserve) / 2ULL / 32ULL) * 32ULL);
    if (maxSlot < 32ULL) return false;
    h.tileBytes = static_cast<uint32_t>(maxSlot);
    const uint32_t rowAlign = (outputRowBytes > 0ULL)
                                  ? static_cast<uint32_t>(32ULL / Gcd(outputRowBytes, 32ULL))
                                  : 1U;

    uint32_t precompExtU32 = 0U;
    auto Finalize = [&](uint32_t cores, uint32_t subMode, uint32_t extraFlags, uint32_t schMode) -> bool {
        uint32_t f = flags | extraFlags;
        if (cachedCount == inputCount) f |= CONCAT_D_FLAG_HAS_CACHED;
        const bool needExt64 = (totalBytes > UINT32_MAX) || (outerCount > UINT32_MAX) ||
                               (outputRowBytes > UINT32_MAX) || (inputCount > 511U) ||
                               (cores > 63U) || (cachedCount != inputCount);
        if (needExt64) f |= CONCAT_D_FLAG_USE_EXT64;
        h.meta0 = CONCAT_D_PACK_META0(inputCount, cores, rowAlign, subMode, f);
        h.totalBytes32 = static_cast<uint32_t>(totalBytes);
        h.outerCount32 = static_cast<uint32_t>(outerCount);
        h.outputRowBytes32 = static_cast<uint32_t>(outputRowBytes);
        if (needExt64) {
            h.totalBytes64 = totalBytes;
            h.outerCount64 = outerCount;
            h.innerBytes64 = innerBytes;
            h.outputRowBytes64 = outputRowBytes;
            h.axis64 = axisU64;
            h.fullInputCount = inputCount;
            h.fullCores = cores;
            h.cachedCount = cachedCount;
        }
        if (cachedCount == inputCount && inputCount > CONCAT_D_HEADER_WIDTHS) {
            outTilingBytes = static_cast<size_t>(
                AlignUp(sizeof(ConcatDHeader) + inputCount * sizeof(uint32_t), 32ULL));
        } else if (precompExtU32 > 0U) {
            outTilingBytes = static_cast<size_t>(
                AlignUp(sizeof(ConcatDHeader) + precompExtU32 * sizeof(uint32_t), 32ULL));
        } else if (needExt64) {
            outTilingBytes = sizeof(ConcatDHeader);
        } else {
            outTilingBytes = CONCAT_D_HOT_HEADER_BYTES; // 64B Cache Line 0!
        }
        outBlocks = cores;
        outSchMode = schMode;
        return true;
    };

    // ---- 0. Empty tensor -> SpecialFast subMode=0 ----
    if (totalBytes == 0ULL) {
        return Finalize(1U, 0U, 0U, CONCATD_TPL_SCH_MODE_SPECIAL);
    }

    // ---- 1. Single active input (inputCount == 1 OR activeInputs == 1) -> SpecialFast subMode=1 ----
    if (activeInputs == 1U) {
        const uint64_t quantum = (totalBytes >= 2ULL * 1024ULL * 1024ULL) ? 512ULL : 32ULL;
        const uint64_t units = (totalBytes + quantum - 1ULL) / quantum;
        const uint64_t useful = (totalBytes <= MICRO_1D_MAX_BYTES) ? 1ULL : CalcUsefulCoresDma(totalBytes, maxCores);
        const uint32_t cores = static_cast<uint32_t>(std::min<uint64_t>(maxCores, std::min<uint64_t>(units, useful)));
        const uint64_t perCoreBytes = (totalBytes + cores - 1ULL) / cores;
        h.tileBytes = static_cast<uint32_t>(CalcPingPongSlot(perCoreBytes, maxSlot));
        h.param0 = static_cast<uint32_t>(quantum);
        h.param1 = lastActiveIdx;
        return Finalize(cores, 1U, 0U, CONCATD_TPL_SCH_MODE_SPECIAL);
    }

    // ---- 2. High Fan-In Tiny Flat (outer == 1, many tiny unaligned inputs, avgW <= 64B, totalBytes <= 64 KiB) ----
    if (outerCount == 1ULL && !allAligned32 && inputCount >= 16U &&
        cachedCount == inputCount && totalBytes <= 65536ULL &&
        totalBytes <= static_cast<uint64_t>(inputCount) * 64ULL && ubBytes >= 184320ULL) {
        const uint64_t units = (totalBytes + 31ULL) / 32ULL;
        const uint64_t maxFaninCores = (totalBytes <= 32768ULL) ? 8ULL : 16ULL;
        const uint64_t wantByInputs = std::max<uint64_t>(2ULL, (inputCount + 15U) / 16U);
        const uint64_t wantByBytes = std::max<uint64_t>(2ULL, (totalBytes + 4095ULL) / 4096ULL);
        const uint32_t cores = static_cast<uint32_t>(
            std::min<uint64_t>(maxCores, std::min<uint64_t>(units, std::min<uint64_t>(maxFaninCores, std::max(wantByInputs, wantByBytes)))));
        const uint64_t maxCoreBytes = ((units + cores - 1ULL) / cores) * 32ULL;
        if (maxCoreBytes <= 65536ULL) {
            return Finalize(cores, 2U, 0U, CONCATD_TPL_SCH_MODE_SPECIAL);
        }
    }

    // ---- 3. MicroRaw (Single-Core Zero-TPipe Ultra-Slim Specialized Leaves) ----
    // 1D (outer==1): up to 32 KiB; 2D (outer>1): up to 16 KiB (keeps 2D 32KB in 2-core AlignedRowPack / Gather!)
    const uint64_t microLimit = (outerCount == 1ULL) ? MICRO_1D_MAX_BYTES : MICRO_MAX_BYTES;
    if (totalBytes <= microLimit && outerCount <= 4095ULL &&
        cachedCount == inputCount && outputRowBytes <= UINT32_MAX) {
        const uint64_t maxUb = std::min<uint64_t>(MICRO_UB_LIMIT, (ubBytes > 16384ULL ? ubBytes - 16384ULL : ubBytes / 2ULL));
        // 3a. All 32B-aligned -> ultra-slim standalone leaf MICRO_ALIGNED (_1)!
        if (allAligned32 && totalBytes <= maxUb) {
            h.tileBytes = static_cast<uint32_t>(totalBytes);
            return Finalize(1U, 0U, CONCAT_D_FLAG_MICRO_COALESCE, CONCATD_TPL_SCH_MODE_MICRO_ALIGNED);
        }
        // 3b. Unaligned 1D (outer == 1, <= 32 KiB) -> ultra-slim Page-0 Seam-OR leaves (_1 2-in, _2 N-in)!
        if (!allAligned32 && outerCount == 1ULL && ubBytes >= 73728ULL) {
            h.tileBytes = static_cast<uint32_t>(totalBytes);
            if (inputCount == 2U) {
                return Finalize(1U, 0U, CONCAT_D_FLAG_MICRO_1D_2IN, CONCATD_TPL_SCH_MODE_MICRO_UNAL_1D_2);
            }
            return Finalize(1U, 0U, 0U, CONCATD_TPL_SCH_MODE_MICRO_UNAL_1D_N);
        }
        // 3c. Unaligned 2D (outer >= 2, <= 16 KiB):
        //     - 4B/2B tiny-seed: ultra-lean Page-0 1-shot vgather (_3/_4, host-precomputed idx when nIn<=8!)
        //     - 1B tiny (<=16 pieces, outRow<=256B): Row-SeamOR (_6 sub=2) avoids 3-pass vconv+vgather+vconv
        //     - 1B <=10KB small-seed: standalone lean 1-shot vgather (_5, host-precomputed idx when nIn<=8!)
        //     - outer>=8 fallback (1B 10..16KB, odd rowElems>=33 seedElems>256!): single-core NarrowGather (_11/_12/_13)
        //     - Small-outer <=16 pieces (outRow<=256B): Row-SeamOR (_6 sub=2); else Load2D/Store2D (_6 sub=3)
        if (!allAligned32 && outerCount >= 2ULL) {
            if ((allMod4 || allMod2) && stage1DBytes <= 24576ULL && ubBytes >= 143360ULL) {
                const uint32_t elemShift = allMod4 ? 2U : 1U;
                const uint64_t rowElems = outputRowBytes >> elemShift;
                const uint64_t gRows = 8ULL / Gcd(rowElems, 8ULL);
                const uint64_t seedElems = std::min<uint64_t>(outerCount, gRows) * rowElems;
                const bool fastMicroOk = (outerCount == 2ULL)
                                             ? (outerCount * rowElems <= 64ULL)
                                             : (outerCount == 3ULL && activeInputs <= 3U)
                                                   ? (seedElems <= 64ULL)
                                                   : (seedElems <= 256ULL);
                if (fastMicroOk) {
                    const uint32_t sub = TryFillPrecompGather(
                        widths, static_cast<uint32_t>(outerCount), static_cast<uint32_t>(gRows),
                        static_cast<uint32_t>(rowElems), elemShift, 1U, (allEqWidth && firstNonZeroW > 0ULL),
                        tilingCapacity, plan, precompExtU32);
                    h.param0 = static_cast<uint32_t>(gRows);
                    h.param1 = static_cast<uint32_t>(rowElems);
                    h.param2 = static_cast<uint32_t>(firstNonZeroW);
                    h.tileBytes = static_cast<uint32_t>(stage1DBytes);
                    return Finalize(1U, sub, 0U,
                                    allMod4 ? CONCATD_TPL_SCH_MODE_MICRO_UNAL_2D_G4
                                            : CONCATD_TPL_SCH_MODE_MICRO_UNAL_2D_G2);
                }
            }
            if (!allMod2 && outputRowBytes <= 256ULL && outerCount * activeInputs <= 16ULL && ubBytes >= 65536ULL) {
                h.tileBytes = static_cast<uint32_t>(totalBytes);
                return Finalize(1U, 2U, 0U, CONCATD_TPL_SCH_MODE_MICRO_UNAL_2D_O);
            }
            if (!allMod2 && totalBytes <= 10240ULL && stage1DBytes <= 24576ULL && ubBytes >= 192000ULL) {
                const uint64_t rowElems = outputRowBytes;
                const uint64_t gRows = 8ULL / Gcd(rowElems, 8ULL);
                const uint64_t seedElems = std::min<uint64_t>(outerCount, gRows) * rowElems;
                if (seedElems <= 256ULL) {
                    const uint32_t sub = TryFillPrecompGather(
                        widths, static_cast<uint32_t>(outerCount), static_cast<uint32_t>(gRows),
                        static_cast<uint32_t>(rowElems), 0U, 2U, (allEqWidth && firstNonZeroW > 0ULL),
                        tilingCapacity, plan, precompExtU32);
                    h.param0 = static_cast<uint32_t>(gRows);
                    h.param1 = static_cast<uint32_t>(rowElems);
                    h.param2 = static_cast<uint32_t>(firstNonZeroW);
                    h.tileBytes = static_cast<uint32_t>(stage1DBytes);
                    return Finalize(1U, sub, 0U, CONCATD_TPL_SCH_MODE_MICRO_UNAL_2D_G1);
                }
            }
            if (outerCount >= 8ULL) {
                const NarrowCandidate nc = TryPlanNarrowGather(
                    outerCount, outputRowBytes, rowAlign, widths, 1ULL, ubBytes,
                    allMod4, allMod2, (allEqWidth && firstNonZeroW > 0ULL), maxNonZeroW, true);
                if (nc.valid) {
                    h.param0 = nc.batch;
                    h.param1 = nc.gRows;
                    h.tileBytes = nc.totalStageBytes;
                    const uint32_t sch = (nc.laneSubMode == 0U) ? CONCATD_TPL_SCH_MODE_GATHER4B
                                       : (nc.laneSubMode == 1U) ? CONCATD_TPL_SCH_MODE_GATHER2B
                                                                : CONCATD_TPL_SCH_MODE_GATHER1B;
                    return Finalize(1U, nc.laneSubMode, 0U, sch);
                }
            }
            if (outputRowBytes <= 256ULL && outerCount * activeInputs <= 16ULL && ubBytes >= 65536ULL) {
                h.tileBytes = static_cast<uint32_t>(totalBytes);
                return Finalize(1U, 2U, 0U, CONCATD_TPL_SCH_MODE_MICRO_UNAL_2D_O);
            }
            if (microLocalBytes <= maxUb) {
                h.tileBytes = static_cast<uint32_t>(microLocalBytes);
                return Finalize(1U, 3U, 0U, CONCATD_TPL_SCH_MODE_MICRO_UNAL_2D_O);
            }
        }
    }

    // ---- 4. AlignedRowPack (Zero-Vector 2D MTE2 -> 1D MTE3 Pack for 32B-aligned multi-row, up to 256 inputs!) ----
    if (outerCount >= 2ULL && allAligned32 && cachedCount == inputCount &&
        inputCount <= CONCAT_D_MAX_CACHED_INPUTS && outputRowBytes <= maxSlot &&
        (outerCount >= 16ULL || totalBytes < 262144ULL || outputRowBytes <= 16384ULL)) {
        const uint64_t useful = CalcUsefulCoresDma(totalBytes, maxCores);
        const uint32_t cores = static_cast<uint32_t>(std::min<uint64_t>(maxCores, std::min<uint64_t>(outerCount, useful)));
        const uint64_t perCoreBytes = (totalBytes + cores - 1ULL) / cores;
        uint64_t packSlot = maxSlot;
        if (perCoreBytes <= 262144ULL) {
            packSlot = std::min<uint64_t>(maxSlot, std::max<uint64_t>(outputRowBytes * 4ULL, 49152ULL));
            packSlot = (packSlot / 32ULL) * 32ULL;
        }
        const uint32_t batch = static_cast<uint32_t>(std::min<uint64_t>(4095ULL, packSlot / outputRowBytes));
        if (batch >= 1U) {
            h.tileBytes = static_cast<uint32_t>(packSlot);
            h.param0 = batch;
            return Finalize(cores, 0U, 0U, CONCATD_TPL_SCH_MODE_ALIGN_PACK);
        }
    }

    // ---- 5. NarrowGather (UB Vector vgather Row Assembly for narrow/unaligned multi-row!) ----
    if (outerCount >= 16ULL && !allAligned32 && cachedCount == inputCount) {
        const NarrowCandidate nc = TryPlanNarrowGather(
            outerCount, outputRowBytes, rowAlign, widths, maxCores, ubBytes,
            allMod4, allMod2, (allEqWidth && firstNonZeroW > 0ULL), maxNonZeroW, false);
        if (nc.valid) {
            h.param0 = nc.batch;
            h.param1 = nc.gRows;
            h.tileBytes = nc.totalStageBytes;
            const uint32_t sch = (nc.laneSubMode == 0U) ? CONCATD_TPL_SCH_MODE_GATHER4B
                               : (nc.laneSubMode == 1U) ? CONCATD_TPL_SCH_MODE_GATHER2B
                                                        : CONCATD_TPL_SCH_MODE_GATHER1B;
            return Finalize(nc.cores, nc.laneSubMode, 0U, sch);
        }
    }

    // ---- 6. Decide FlatStream vs RowsPingPong ----
    const uint64_t rowUnits = (outerCount + rowAlign - 1ULL) / rowAlign;
    const bool canRows = (outerCount > 1ULL) && (outputRowBytes <= UINT32_MAX) &&
                         (maxNonZeroW <= maxSlot);
    const bool preferFlat = (!canRows) ||
                            (outputRowBytes >= 16384ULL && rowUnits < maxCores && totalBytes >= 65536ULL) ||
                            (outputRowBytes >= 4096ULL && rowUnits < 8ULL && totalBytes >= 65536ULL);

    if (preferFlat) {
        const uint64_t quantum = (totalBytes >= 2ULL * 1024ULL * 1024ULL) ? 512ULL : 32ULL;
        const uint64_t units = (totalBytes + quantum - 1ULL) / quantum;
        uint64_t useful = CalcUsefulCoresDma(totalBytes, maxCores);
        if (outerCount == 1ULL && inputCount >= 32U && useful < 8ULL) {
            useful = std::min<uint64_t>(8ULL, std::max<uint64_t>(useful, inputCount / 8U));
        }
        const uint32_t cores = static_cast<uint32_t>(std::min<uint64_t>(maxCores, std::min<uint64_t>(units, useful)));
        const uint64_t perCoreBytes = (totalBytes + cores - 1ULL) / cores;
        h.tileBytes = static_cast<uint32_t>(CalcPingPongSlot(perCoreBytes, maxSlot));
        h.param0 = static_cast<uint32_t>(quantum);
        return Finalize(cores, 0U, 0U, CONCATD_TPL_SCH_MODE_FLAT);
    }

    // ---- 7. RowsPingPong (General 2-Slot Ping-Pong Multi-Row, sub=1 Ping-Pong Row-SeamOR for wide unaligned >=1KB!) ----
    const uint64_t useful = CalcUsefulCoresRows(totalBytes, maxCores);
    const uint32_t cores = static_cast<uint32_t>(std::min<uint64_t>(maxCores, std::min<uint64_t>(rowUnits, useful)));
    if (!allAligned32 && cachedCount == inputCount && activeInputs <= 32U &&
        outputRowBytes >= 2048ULL && outputRowBytes <= 40960ULL && maxNonZeroW >= 1024ULL &&
        ubBytes >= 102400ULL) {
        const uint64_t maxCoreUnits = (rowUnits + cores - 1ULL) / cores;
        const uint64_t maxCoreRows = std::min<uint64_t>(outerCount, maxCoreUnits * rowAlign);
        const uint64_t maxRowsByUb = 40960ULL / outputRowBytes;
        const uint64_t maxRowsBySeam = 255ULL / activeInputs;
        uint64_t b = std::min<uint64_t>(maxRowsByUb, maxRowsBySeam);
        if (b >= rowAlign) {
            b = (b / rowAlign) * rowAlign;
        }
        if (b >= 1ULL && (b >= rowAlign || maxCoreRows <= b)) {
            h.param0 = static_cast<uint32_t>(b);
            return Finalize(cores, 1U, 0U, CONCATD_TPL_SCH_MODE_ROWS);
        }
    }
    return Finalize(cores, 0U, 0U, CONCATD_TPL_SCH_MODE_ROWS);
}

} // namespace concat_d_plan
} // namespace

namespace optiling {

static uint64_t ElementBytes(ge::DataType type) {
    switch (type) {
        case ge::DT_INT8: case ge::DT_UINT8: return 1;
        case ge::DT_FLOAT16: case ge::DT_BF16: case ge::DT_INT16: case ge::DT_UINT16: return 2;
        case ge::DT_FLOAT: case ge::DT_INT32: case ge::DT_UINT32: return 4;
        case ge::DT_INT64: case ge::DT_UINT64: return 8;
        default: return 0;
    }
}

static ge::graphStatus ConcatDTilingFunc(gert::TilingContext* context) {
    if (context == nullptr || context->GetAttrs() == nullptr ||
        context->GetComputeNodeInfo() == nullptr || context->GetPlatformInfo() == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto* instances = context->GetComputeNodeInfo()->GetInputInstanceInfo(0);
    const auto* axis = context->GetAttrs()->GetAttrPointer<int64_t>(0);
    if (instances == nullptr || instances->GetInstanceNum() == 0 || axis == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto* firstDesc = context->GetDynamicInputDesc(0, 0);
    if (firstDesc == nullptr) return ge::GRAPH_FAILED;
    const uint64_t elemBytes = ElementBytes(firstDesc->GetDataType());
    if (elemBytes == 0) return ge::GRAPH_FAILED;

    const size_t nIn = instances->GetInstanceNum();
    std::vector<std::vector<int64_t>> shapes;
    shapes.reserve(nIn);
    for (size_t i = 0; i < nIn; ++i) {
        const auto* input = context->GetDynamicInputShape(0, i);
        const auto* desc = context->GetDynamicInputDesc(0, i);
        if (input == nullptr || desc == nullptr || desc->GetDataType() != firstDesc->GetDataType() ||
            desc->GetStorageFormat() != ge::FORMAT_ND) {
            return ge::GRAPH_FAILED;
        }
        const auto& s = input->GetStorageShape();
        std::vector<int64_t> dims(s.GetDimNum());
        for (size_t d = 0; d < s.GetDimNum(); ++d) dims[d] = s.GetDim(d);
        shapes.push_back(std::move(dims));
    }

    const auto* outputShape = context->GetOutputShape(0);
    const auto* outputDesc = context->GetOutputDesc(0);
    std::vector<int64_t> expected;
    if (outputShape == nullptr || outputDesc == nullptr ||
        outputDesc->GetDataType() != firstDesc->GetDataType() ||
        outputDesc->GetStorageFormat() != ge::FORMAT_ND ||
        !concat_d_plan::Infer(shapes, *axis, expected, false)) {
        return ge::GRAPH_FAILED;
    }
    if (outputShape->GetStorageShape().GetDimNum() != expected.size()) return ge::GRAPH_FAILED;
    for (size_t d = 0; d < expected.size(); ++d) {
        if (outputShape->GetStorageShape().GetDim(d) != expected[d]) return ge::GRAPH_FAILED;
    }

    platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
    uint64_t ubSize = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    const uint64_t maxCores = platform.GetCoreNumAiv();

    auto* raw = context->GetRawTilingData();
    if (raw == nullptr || raw->GetCapacity() < sizeof(ConcatDHeader)) return ge::GRAPH_FAILED;

    ConcatDTilingData plan{};
    uint32_t blockDim = 1;
    uint32_t schMode = 0;
    size_t tilingBytes = sizeof(ConcatDHeader);
    if (!concat_d_plan::Build(shapes, *axis, elemBytes, ubSize, maxCores, raw->GetCapacity(),
                              plan, blockDim, schMode, tilingBytes)) {
        return ge::GRAPH_FAILED;
    }

    auto* workspace = context->GetWorkspaceSizes(1);
    if (workspace == nullptr) return ge::GRAPH_FAILED;
    workspace[0] = 0;

    std::memcpy(raw->GetData(), &plan, tilingBytes);
    raw->SetDataSize(tilingBytes);
    context->SetBlockDim(blockDim);
    switch (schMode) {
        case CONCATD_TPL_SCH_MODE_MICRO_ALIGNED:
            context->SetTilingKey(GET_TPL_TILING_KEY(CONCATD_TPL_SCH_MODE_MICRO_ALIGNED)); break;
        case CONCATD_TPL_SCH_MODE_MICRO_UNAL_1D_2:
            context->SetTilingKey(GET_TPL_TILING_KEY(CONCATD_TPL_SCH_MODE_MICRO_UNAL_1D_2)); break;
        case CONCATD_TPL_SCH_MODE_MICRO_UNAL_1D_N:
            context->SetTilingKey(GET_TPL_TILING_KEY(CONCATD_TPL_SCH_MODE_MICRO_UNAL_1D_N)); break;
        case CONCATD_TPL_SCH_MODE_MICRO_UNAL_2D_G4:
            context->SetTilingKey(GET_TPL_TILING_KEY(CONCATD_TPL_SCH_MODE_MICRO_UNAL_2D_G4)); break;
        case CONCATD_TPL_SCH_MODE_MICRO_UNAL_2D_G2:
            context->SetTilingKey(GET_TPL_TILING_KEY(CONCATD_TPL_SCH_MODE_MICRO_UNAL_2D_G2)); break;
        case CONCATD_TPL_SCH_MODE_MICRO_UNAL_2D_G1:
            context->SetTilingKey(GET_TPL_TILING_KEY(CONCATD_TPL_SCH_MODE_MICRO_UNAL_2D_G1)); break;
        case CONCATD_TPL_SCH_MODE_MICRO_UNAL_2D_O:
            context->SetTilingKey(GET_TPL_TILING_KEY(CONCATD_TPL_SCH_MODE_MICRO_UNAL_2D_O)); break;
        case CONCATD_TPL_SCH_MODE_FLAT:
            context->SetTilingKey(GET_TPL_TILING_KEY(CONCATD_TPL_SCH_MODE_FLAT)); break;
        case CONCATD_TPL_SCH_MODE_ALIGN_PACK:
            context->SetTilingKey(GET_TPL_TILING_KEY(CONCATD_TPL_SCH_MODE_ALIGN_PACK)); break;
        case CONCATD_TPL_SCH_MODE_GATHER4B:
            context->SetTilingKey(GET_TPL_TILING_KEY(CONCATD_TPL_SCH_MODE_GATHER4B)); break;
        case CONCATD_TPL_SCH_MODE_GATHER2B:
            context->SetTilingKey(GET_TPL_TILING_KEY(CONCATD_TPL_SCH_MODE_GATHER2B)); break;
        case CONCATD_TPL_SCH_MODE_GATHER1B:
            context->SetTilingKey(GET_TPL_TILING_KEY(CONCATD_TPL_SCH_MODE_GATHER1B)); break;
        case CONCATD_TPL_SCH_MODE_ROWS:
            context->SetTilingKey(GET_TPL_TILING_KEY(CONCATD_TPL_SCH_MODE_ROWS)); break;
        default:
            context->SetTilingKey(GET_TPL_TILING_KEY(CONCATD_TPL_SCH_MODE_SPECIAL)); break;
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForConcatD(gert::TilingParseContext*) { return ge::GRAPH_SUCCESS; }
struct ConcatDCompileInfo {};
IMPL_OP_OPTILING(ConcatD).Tiling(ConcatDTilingFunc).TilingParse<ConcatDCompileInfo>(TilingParseForConcatD);

} // namespace optiling
