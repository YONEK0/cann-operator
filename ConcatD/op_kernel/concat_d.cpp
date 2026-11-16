/*
















*/
#include "concat_d.h"

template <uint32_t schMode>
__global__ __aicore__ void concat_d(GM_ADDR input_values, GM_ADDR output_data, GM_ADDR workspace, GM_ADDR tiling)
{
    //
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(ConcatDTilingData);
    if constexpr (schMode == CONCATD_TPL_SCH_MODE_SHORT_PLAN) {
        GET_TILING_DATA_WITH_STRUCT(ConcatDTilingData, planData, tiling);
        //
        ConcatDBaseTilingData baseData;
        baseData.ifaceVersion = planData.ifaceVersion;
        baseData.elemBytes = planData.elemBytes;
        baseData.workspaceBytes = planData.workspaceBytes;
        baseData.rank = planData.rank;
        baseData.concatDim = planData.concatDim;
        baseData.outer = planData.outer;
        baseData.inner = planData.inner;
        baseData.axisLenTotal = planData.axisLenTotal;
        baseData.outputRowElems = planData.outputRowElems;
        baseData.totalElems = planData.totalElems;
        baseData.totalBytes = planData.totalBytes;
        baseData.usedCoreNum = planData.usedCoreNum;
        baseData.tileElems = planData.tileElems;
        baseData.tailElems = planData.tailElems;
        baseData.flags = planData.flags;
        baseData.inputNum = planData.inputNum;
        if (planData.planInputNum != baseData.inputNum ||
            baseData.inputNum < 9 || baseData.inputNum > 64) return;
        NsConcatD::ConcatDRun<CONCATD_TPL_SCH_MODE_BYTE,
            true, false, false, false, false, false, false, false, false, false, true>(
            input_values, output_data, &baseData, planData.planPrefix);
    } else if constexpr (schMode == CONCATD_TPL_SCH_MODE_SMALL_GROUPED) {
        const __gm__ int64_t* source = reinterpret_cast<const __gm__ int64_t*>(tiling);
        ConcatDBaseTilingData baseData;
        baseData.ifaceVersion = source[0];
        baseData.elemBytes = source[1];
        baseData.workspaceBytes = source[2];
        baseData.rank = source[3];
        baseData.concatDim = source[4];
        baseData.outer = source[5];
        baseData.inner = source[6];
        baseData.axisLenTotal = source[7];
        baseData.outputRowElems = source[8];
        baseData.totalElems = source[9];
        baseData.totalBytes = source[10];
        baseData.usedCoreNum = source[11];
        baseData.tileElems = source[12];
        baseData.tailElems = source[13];
        baseData.flags = source[14];
        baseData.inputNum = source[15];
        if (baseData.inputNum < 2 || baseData.inputNum > 8 ||
            baseData.rank < 2 || baseData.rank > CONCATD_MAX_RANK ||
            baseData.outer < 2 || baseData.outer > CONCATD_JOINT_GROUP_MAX_ROWS ||
            (baseData.flags & CONCATD_FLAG_ALIGNED_RUNS) == 0 ||
            source[16] != baseData.inputNum) return;
        int64_t prefixes[9];
        for (int64_t idx = 0; idx <= baseData.inputNum; ++idx) {
            prefixes[idx] = source[17 + idx];
        }
        NsConcatD::ConcatDRun<CONCATD_TPL_SCH_MODE_BLOCK,
            false, false, false, false, false, false, false, false, false, true>(
            input_values, output_data, &baseData, prefixes);
    } else if constexpr (schMode == CONCATD_TPL_SCH_MODE_UNIFORM) {
        const __gm__ int64_t* source = reinterpret_cast<const __gm__ int64_t*>(tiling);
        ConcatDBaseTilingData baseData;
        baseData.ifaceVersion = source[0];
        baseData.elemBytes = source[1];
        baseData.workspaceBytes = source[2];
        baseData.rank = source[3];
        baseData.concatDim = source[4];
        baseData.outer = source[5];
        baseData.inner = source[6];
        baseData.axisLenTotal = source[7];
        baseData.outputRowElems = source[8];
        baseData.totalElems = source[9];
        baseData.totalBytes = source[10];
        baseData.usedCoreNum = source[11];
        baseData.tileElems = source[12];
        baseData.tailElems = source[13];
        baseData.flags = source[14];
        baseData.inputNum = source[15];
        if (baseData.outer != 1 || baseData.inputNum <= 8 ||
            baseData.inputNum > 256 || baseData.rank < 1 ||
            baseData.rank > CONCATD_MAX_RANK ||
            (baseData.flags & CONCATD_FLAG_ALIGNED_RUNS) == 0) {
            return;
        }
        NsConcatD::ConcatDRun<CONCATD_TPL_SCH_MODE_BLOCK,
            false, false, false, false, false, false, false, false, true>(
            input_values, output_data, &baseData);
    } else if constexpr (schMode == CONCATD_TPL_SCH_MODE_FLAT) {
        const __gm__ int64_t* source = reinterpret_cast<const __gm__ int64_t*>(tiling);
        ConcatDBaseTilingData baseData;
        baseData.ifaceVersion = source[0];
        baseData.elemBytes = source[1];
        baseData.workspaceBytes = source[2];
        baseData.rank = source[3];
        baseData.concatDim = source[4];
        baseData.outer = source[5];
        baseData.inner = source[6];
        baseData.axisLenTotal = source[7];
        baseData.outputRowElems = source[8];
        baseData.totalElems = source[9];
        baseData.totalBytes = source[10];
        baseData.usedCoreNum = source[11];
        baseData.tileElems = source[12];
        baseData.tailElems = source[13];
        baseData.flags = source[14];
        baseData.inputNum = source[15];
        if ((baseData.flags & CONCATD_FLAG_GENERIC_PREFIX) == 0 ||
            baseData.inputNum <= 64 || baseData.inputNum > 128 || baseData.outer != 1) {
            return;
        }
        int64_t prefixes[129];
        for (int64_t word = 0; word <= baseData.inputNum / 2; ++word) {
            const uint64_t packed = static_cast<uint64_t>(source[17 + word]);
            prefixes[2 * word] = static_cast<uint32_t>(packed);
            if (2 * word + 1 <= baseData.inputNum) {
                prefixes[2 * word + 1] = static_cast<uint32_t>(packed >> 32);
            }
        }
        NsConcatD::ConcatDRun<CONCATD_TPL_SCH_MODE_BLOCK,
            false, false, false, false, false, false, false, true>(
            input_values, output_data, &baseData, prefixes);
    } else if constexpr (schMode == CONCATD_TPL_SCH_MODE_GENERAL_FLAT) {
        const __gm__ int64_t* source = reinterpret_cast<const __gm__ int64_t*>(tiling);
        ConcatDBaseTilingData baseData;
        baseData.ifaceVersion = source[0];
        baseData.elemBytes = source[1];
        baseData.workspaceBytes = source[2];
        baseData.rank = source[3];
        baseData.concatDim = source[4];
        baseData.outer = source[5];
        baseData.inner = source[6];
        baseData.axisLenTotal = source[7];
        baseData.outputRowElems = source[8];
        baseData.totalElems = source[9];
        baseData.totalBytes = source[10];
        baseData.usedCoreNum = source[11];
        baseData.tileElems = source[12];
        baseData.tailElems = source[13];
        baseData.flags = source[14];
        baseData.inputNum = source[15];
        if ((baseData.flags & CONCATD_FLAG_GENERIC_PREFIX) == 0 ||
            baseData.inputNum < 1 || baseData.inputNum > 128 || baseData.outer != 1) {
            return;
        }
        int64_t prefixes[129];
        for (int64_t word = 0; word <= baseData.inputNum / 2; ++word) {
            const uint64_t packed = static_cast<uint64_t>(source[17 + word]);
            prefixes[2 * word] = static_cast<uint32_t>(packed);
            if (2 * word + 1 <= baseData.inputNum) {
                prefixes[2 * word + 1] = static_cast<uint32_t>(packed >> 32);
            }
        }
        NsConcatD::ConcatDRun<CONCATD_TPL_SCH_MODE_BLOCK,
            false, false, false, false, false, false, false, true,
            false, false, false, true>(
            input_values, output_data, &baseData, prefixes);
    } else if constexpr (schMode == CONCATD_TPL_SCH_MODE_COMPACT_FLAT) {
        const __gm__ int64_t* source = reinterpret_cast<const __gm__ int64_t*>(tiling);
        ConcatDBaseTilingData baseData;
        baseData.ifaceVersion = source[0];
        baseData.elemBytes = source[1];
        baseData.workspaceBytes = source[2];
        baseData.rank = source[3];
        baseData.concatDim = source[4];
        baseData.outer = source[5];
        baseData.inner = source[6];
        baseData.axisLenTotal = source[7];
        baseData.outputRowElems = source[8];
        baseData.totalElems = source[9];
        baseData.totalBytes = source[10];
        baseData.usedCoreNum = source[11];
        baseData.tileElems = source[12];
        baseData.tailElems = source[13];
        baseData.flags = source[14];
        baseData.inputNum = source[15];
        if ((baseData.flags & CONCATD_FLAG_GENERIC_PREFIX) == 0 ||
            baseData.inputNum < 1 || baseData.inputNum > 128 || baseData.outer != 1) {
            return;
        }
        if (NsConcatD::ConcatDCompactFlat(input_values, output_data,
            &baseData, source)) return;
        int64_t prefixes[129];
        for (int64_t word = 0; word <= baseData.inputNum / 2; ++word) {
            const uint64_t packed = static_cast<uint64_t>(source[17 + word]);
            prefixes[2 * word] = static_cast<uint32_t>(packed);
            if (2 * word + 1 <= baseData.inputNum) {
                prefixes[2 * word + 1] = static_cast<uint32_t>(packed >> 32);
            }
        }
        NsConcatD::ConcatDRun<CONCATD_TPL_SCH_MODE_BLOCK,
            false, false, false, false, false, false, false, true,
            false, false, false, true>(
            input_values, output_data, &baseData, prefixes);
    } else if constexpr (schMode >= 2) {
        GET_TILING_DATA_WITH_STRUCT(ConcatDTilingData, planData, tiling);
        //
        ConcatDBaseTilingData baseData;
        baseData.ifaceVersion = planData.ifaceVersion;
        baseData.elemBytes = planData.elemBytes;
        baseData.workspaceBytes = planData.workspaceBytes;
        baseData.rank = planData.rank;
        baseData.concatDim = planData.concatDim;
        baseData.outer = planData.outer;
        baseData.inner = planData.inner;
        baseData.axisLenTotal = planData.axisLenTotal;
        baseData.outputRowElems = planData.outputRowElems;
        baseData.totalElems = planData.totalElems;
        baseData.totalBytes = planData.totalBytes;
        baseData.usedCoreNum = planData.usedCoreNum;
        baseData.tileElems = planData.tileElems;
        baseData.tailElems = planData.tailElems;
        baseData.flags = planData.flags;
        baseData.inputNum = planData.inputNum;
        if constexpr (schMode == CONCATD_TPL_SCH_MODE_INPUT ||
                      schMode == CONCATD_TPL_SCH_MODE_GROUP ||
                      schMode == CONCATD_TPL_SCH_MODE_STRIPE ||
                      schMode == CONCATD_TPL_SCH_MODE_CAPACITY) {
            if constexpr (schMode == CONCATD_TPL_SCH_MODE_CAPACITY) {
                //
                //
                if ((baseData.flags & CONCATD_FLAG_VECTOR_REORDER) != 0) {
                    NsConcatD::ConcatDRun<CONCATD_TPL_SCH_MODE_BLOCK,
                        true, true, true, true, true, false, true>(
                        input_values, output_data, &baseData, planData.planPrefix);
                } else if ((baseData.flags & CONCATD_FLAG_INPUT_CAPACITY) != 0) {
                    NsConcatD::ConcatDRun<CONCATD_TPL_SCH_MODE_BLOCK,
                        true, true, true, true, true, true>(
                        input_values, output_data, &baseData, planData.planPrefix);
                } else {
                    NsConcatD::ConcatDRun<CONCATD_TPL_SCH_MODE_BLOCK,
                        true, true, true, true, true, false>(
                        input_values, output_data, &baseData, planData.planPrefix);
                }
            } else {
                NsConcatD::ConcatDRun<CONCATD_TPL_SCH_MODE_BLOCK, true, true,
                                     schMode != CONCATD_TPL_SCH_MODE_INPUT,
                                     schMode == CONCATD_TPL_SCH_MODE_STRIPE ||
                                         schMode == CONCATD_TPL_SCH_MODE_CAPACITY,
                                     schMode == CONCATD_TPL_SCH_MODE_CAPACITY>(
                    input_values, output_data, &baseData, planData.planPrefix);
            }
        } else {
            NsConcatD::ConcatDRun<schMode - 2, true>(input_values, output_data, &baseData, planData.planPrefix);
        }
    } else {
        //
        //
        const __gm__ int64_t* source = reinterpret_cast<const __gm__ int64_t*>(tiling);
        ConcatDBaseTilingData baseData;
        baseData.ifaceVersion = source[0];
        baseData.elemBytes = source[1];
        baseData.workspaceBytes = source[2];
        baseData.rank = source[3];
        baseData.concatDim = source[4];
        baseData.outer = source[5];
        baseData.inner = source[6];
        baseData.axisLenTotal = source[7];
        baseData.outputRowElems = source[8];
        baseData.totalElems = source[9];
        baseData.totalBytes = source[10];
        baseData.usedCoreNum = source[11];
        baseData.tileElems = source[12];
        baseData.tailElems = source[13];
        baseData.flags = source[14];
        baseData.inputNum = source[15];
        if ((baseData.flags & CONCATD_FLAG_GENERIC_PREFIX) != 0 &&
            baseData.inputNum > 64 && baseData.inputNum <= 128) {
            //
            //
            int64_t prefixes[129];
            //
            //
            //
            const int64_t launched = static_cast<int64_t>(AscendC::GetBlockNum());
            const int64_t core = static_cast<int64_t>(AscendC::GetBlockIdx());
            const int64_t row = baseData.outputRowElems;
            const int64_t bytes = baseData.elemBytes;
            const bool validBytes = bytes == 1 || bytes == 2 || bytes == 4 || bytes == 8;
            const bool ownedPrefixes =
                (baseData.flags & CONCATD_FLAG_GENERIC_GROUP_CERT) != 0 &&
                (baseData.flags & CONCATD_FLAG_ALIGNED_RUNS) != 0 &&
                NsConcatD::CDIsAligned32(reinterpret_cast<uint64_t>(output_data)) &&
                validBytes && baseData.rank >= 2 && baseData.rank <= CONCATD_MAX_RANK &&
                baseData.concatDim >= 0 && baseData.concatDim < baseData.rank &&
                baseData.outer >= 2 && baseData.outer <= 128 && baseData.inner >= 1 &&
                launched > 0 && launched <= baseData.usedCoreNum &&
                core >= 0 && core < launched &&
                row > 0 && row <= NsConcatD::CONCATD_FAST_MAX_UINT32 / bytes &&
                (row * bytes) % NsConcatD::CONCATD_ALIGN_BYTES == 0 &&
                row <= NsConcatD::CONCATD_INT64_MAX / baseData.outer &&
                row * baseData.outer == baseData.totalElems;
            if (ownedPrefixes) {
                const uint64_t firstPacked = static_cast<uint64_t>(source[17]);
                const uint64_t lastPacked = static_cast<uint64_t>(
                    source[17 + baseData.inputNum / 2]);
                prefixes[0] = static_cast<uint32_t>(firstPacked);
                prefixes[baseData.inputNum] = (baseData.inputNum & 1)
                    ? static_cast<uint32_t>(lastPacked >> 32)
                    : static_cast<uint32_t>(lastPacked);
                //
                const int64_t groupInputs =
                    (baseData.flags & CONCATD_FLAG_GENERIC_GROUP16) != 0 ? 16 : 8;
                const int64_t groups = (baseData.inputNum + groupInputs - 1) / groupInputs;
                for (int64_t group = core; group < groups; group += launched) {
                    const int64_t first = group * groupInputs;
                    const int64_t last = first + groupInputs < baseData.inputNum
                        ? first + groupInputs : baseData.inputNum;
                    for (int64_t word = first / 2; word <= last / 2; ++word) {
                        const uint64_t packed = static_cast<uint64_t>(source[17 + word]);
                        prefixes[2 * word] = static_cast<uint32_t>(packed);
                        if (2 * word + 1 <= baseData.inputNum) {
                            prefixes[2 * word + 1] = static_cast<uint32_t>(packed >> 32);
                        }
                    }
                }
            } else {
                for (int64_t word = 0; word <= baseData.inputNum / 2; ++word) {
                    const uint64_t packed = static_cast<uint64_t>(source[17 + word]);
                    prefixes[2 * word] = static_cast<uint32_t>(packed);
                    if (2 * word + 1 <= baseData.inputNum) {
                        prefixes[2 * word + 1] = static_cast<uint32_t>(packed >> 32);
                    }
                }
            }
            NsConcatD::ConcatDRun<schMode, false>(
                input_values, output_data, &baseData, prefixes);
        } else {
            NsConcatD::ConcatDRun<schMode, false>(input_values, output_data, &baseData);
        }
    }
}
