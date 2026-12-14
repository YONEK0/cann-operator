// [题目4 LayerNormV3] 本文件应整文件覆盖 --> op_host/layer_norm_v3_tiling.cpp  （由 tools/gen_web_submission.py 生成，勿与其它题目混用）
//
// * \file layer_norm_v3_tiling.cpp
// * \brief LayerNormV3 算子 Tiling 实现
// *
// * host 侧只依赖形状 / dtype / 三个属性，不读取任何输入数据；
// * 具体规划逻辑放在 layer_norm_v3_tiling_utils.h，便于本地 CPU 校验直接复用同一份代码。
//
#include <cstdint>
#include <exception>
#include <string>

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/layer_norm_v3_tiling_data.h"
#include "../op_kernel/layer_norm_v3_tiling_key.h"

/*!
 * \file layer_norm_v3_shape_utils.h
 * \brief LayerNormV3 的轴解析、形状推导与归一化参数规划（不依赖 CANN 运行时）
 *
 * 语义与内置 TBE LayerNormV3 一致：
 *   mean/rstd 沿 x 的 [begin_norm_axis, rank) 这些轴统计，形状为 x 的形状把该区间各维置 1；
 *   y = (x - mean) * rstd * gamma + beta，gamma/beta 的形状为 x[begin_params_axis:]。
 *
 * gamma/beta 对一行（归一化块）的作用可以写成
 *     gammaIndex(j) = paramPlaneBase(row) + j % paramLength
 * 其中 paramLength 是一行内的重复周期，paramPlaneBase(row) = (row % paramPlane) * rowLength。
 * 这个统一形式覆盖了 begin_params_axis 与 begin_norm_axis 相等、更小、更大三种情况。
 */


#include <cstdint>
#include <limits>
#include <string>


namespace layer_norm_v3 {

constexpr int64_t kMaxRank = LAYERNORMV3_MAX_RANK;

//! 归一化行/列拆分结果
struct ShapePlan {
    int32_t mappedRank = 0;
    int64_t paramStride[kMaxRank] = {};
    int64_t rank = 0;          // x 的维度数
    int64_t normAxis = 0;      // 归一化起始轴（已归一化到 [0, rank]）
    int64_t paramsAxis = 0;    // 参数起始轴（已归一化到 [0, rank]）
    int64_t rows = 1;          // 归一化行数
    int64_t rowLength = 1;     // 每行元素数
    int64_t paramPlane = 1;    // 共享同一块参数的连续行数
    int64_t paramLength = 1;   // 参数在一行内的重复周期
    int64_t paramNum = 1;      // gamma/beta 元素总数
};

inline int64_t NormalizeAxis(int64_t axis, int64_t rank)
{
    return axis < 0 ? axis + rank : axis;
}

//! 只做轴合法性判断，供 infershape 使用（不涉及元素个数，容忍 -1 动态维）
inline bool ResolveNormAxis(int64_t rank, int64_t beginNormAxis, int64_t& normAxisOut)
{
    const int64_t axis = NormalizeAxis(beginNormAxis, rank);
    if (axis < 0 || axis > rank) {
        return false;
    }
    normAxisOut = axis;
    return true;
}

inline bool ProductOf(const int64_t* shape, int64_t begin, int64_t end, int64_t& product, std::string& error)
{
    product = 1;
    for (int64_t d = begin; d < end; ++d) {
        if (shape[d] < 0) {
            error = "dynamic shapes are not supported at tiling time";
            return false;
        }
        if (shape[d] != 0 && product > std::numeric_limits<int64_t>::max() / shape[d]) {
            error = "element count exceeds int64 range";
            return false;
        }
        product *= shape[d];
    }
    return true;
}

inline void CanonicalizeMappedPlan(const int64_t* xShape, ShapePlan& plan)
{
    if (plan.mappedRank <= 0 || plan.rowLength <= 0 || plan.rows <= 0) {
        return;
    }
    int64_t s[kMaxRank] = {};
    bool outerZero = true;
    bool innerZero = true;
    for (int64_t d = 0; d < plan.rank; ++d) {
        s[d] = (xShape[d] <= 1) ? 0 : plan.paramStride[d];
        if (s[d] != 0) {
            if (d < plan.normAxis) outerZero = false;
            else innerZero = false;
        }
    }
    if (outerZero && innerZero) {
        plan.mappedRank = 0;
        plan.paramPlane = 1;
        plan.paramLength = 1;
        plan.paramNum = 1;
        return;
    }
    // Check contiguous suffix across inner dims [normAxis, rank)
    int64_t expIn = 1;
    bool inContig = true;
    int64_t dIn = plan.rank - 1;
    for (; dIn >= plan.normAxis; --dIn) {
        if (xShape[dIn] <= 1) continue;
        if (s[dIn] == expIn) {
            expIn *= xShape[dIn];
        } else {
            break;
        }
    }
    for (int64_t d = dIn; d >= plan.normAxis; --d) {
        if (s[d] != 0) {
            inContig = false;
            break;
        }
    }
    if (inContig && expIn == plan.rowLength) {
        if (outerZero) {
            plan.mappedRank = 0;
            plan.paramPlane = 1;
            plan.paramLength = plan.rowLength;
            plan.paramNum = plan.rowLength;
            return;
        }
        int64_t expOut = 1;
        int64_t dOut = plan.normAxis - 1;
        for (; dOut >= 0; --dOut) {
            if (xShape[dOut] <= 1) continue;
            if (s[dOut] == expOut * plan.rowLength) {
                expOut *= xShape[dOut];
            } else {
                break;
            }
        }
        bool outRestZero = true;
        for (int64_t d = dOut; d >= 0; --d) {
            if (s[d] != 0) {
                outRestZero = false;
                break;
            }
        }
        if (outRestZero && expOut >= 1) {
            plan.mappedRank = 0;
            plan.paramPlane = expOut;
            plan.paramLength = plan.rowLength;
            plan.paramNum = expOut * plan.rowLength;
            return;
        }
    } else if (outerZero && inContig && expIn > 1) {
        plan.mappedRank = 0;
        plan.paramPlane = 1;
        plan.paramLength = expIn;
        plan.paramNum = expIn;
        return;
    }
}

inline bool AnalyzeMappedFast(const int64_t* xDims, int64_t rank, int64_t normAx,
                              const int64_t* strides, int64_t rows, int64_t n,
                              bool& outerZero, bool& innerFull, int64_t& segLen, int64_t& segRep)
{
    outerZero = true;
    innerFull = false;
    segLen = 0;
    segRep = 0;
    if (rank <= 0 || rows <= 0 || n <= 0) return false;
    int64_t s[kMaxRank] = {};
    for (int64_t d = 0; d < rank; ++d) {
        s[d] = (xDims[d] <= 1) ? 0 : strides[d];
        if (s[d] < 0) return false;
        if (d < normAx && s[d] != 0) outerZero = false;
    }
    if (outerZero) {
        int64_t d = rank - 1;
        int64_t rep = 1;
        while (d >= normAx && s[d] == 0) {
            rep *= (xDims[d] > 0 ? xDims[d] : 1);
            --d;
        }
        int64_t len = 1;
        while (d >= normAx) {
            if (xDims[d] <= 1) { --d; continue; }
            if (s[d] == len) { len *= xDims[d]; --d; }
            else break;
        }
        bool restZero = true;
        for (; d >= normAx; --d) {
            if (s[d] != 0) { restZero = false; break; }
        }
        if (restZero && len >= 1 && rep >= 1) {
            segLen = len;
            segRep = rep;
        }
        return true;
    }
    int64_t expIn = 1;
    for (int64_t d = rank - 1; d >= normAx; --d) {
        if (xDims[d] <= 1) continue;
        if (s[d] != expIn) return false;
        expIn *= xDims[d];
    }
    if (expIn != n) return false;
    int64_t d = normAx - 1;
    int64_t rep = 1;
    while (d >= 0 && s[d] == 0) {
        rep *= (xDims[d] > 0 ? xDims[d] : 1);
        --d;
    }
    int64_t len = 1;
    while (d >= 0) {
        if (xDims[d] <= 1) { --d; continue; }
        if (s[d] == len * n) { len *= xDims[d]; --d; }
        else break;
    }
    for (; d >= 0; --d) {
        if (s[d] != 0) return false;
    }
    if (len >= 1 && rep >= 1) {
        innerFull = true;
        segLen = len;
        segRep = rep;
        return true;
    }
    return false;
}

/*!
 * \brief 解析 x / gamma 形状与两个轴属性，得到分块规划所需的全部静态信息
 * \param paramShape gamma（与 beta 同形状）的维度；paramRank 为 0 表示标量广播
 */
inline bool ResolvePlan(const int64_t* xShape, int64_t rank, const int64_t* paramShape, int64_t paramRank,
                        int64_t beginNormAxis, int64_t beginParamsAxis, ShapePlan& plan, std::string& error)
{
    error.clear();
    plan = ShapePlan{};
    if (xShape == nullptr) {
        error = "x shape is missing";
        return false;
    }
    if (rank < 0 || rank > kMaxRank) {
        error = "input rank must be in [0, 8]";
        return false;
    }
    const int64_t normAxis = NormalizeAxis(beginNormAxis, rank);
    const int64_t paramsAxis = NormalizeAxis(beginParamsAxis, rank);
    if (normAxis < 0 || normAxis > rank) {
        error = "begin_norm_axis is out of range";
        return false;
    }
    if (paramsAxis < 0 || paramsAxis > rank) {
        error = "begin_params_axis is out of range";
        return false;
    }
    plan.rank = rank;
    plan.normAxis = normAxis;
    plan.paramsAxis = paramsAxis;
    if (!ProductOf(xShape, 0, normAxis, plan.rows, error)) {
        return false;
    }
    if (!ProductOf(xShape, normAxis, rank, plan.rowLength, error)) {
        return false;
    }

    if (paramRank < 0 || paramRank > rank) {
        error = "parameter rank cannot exceed x rank";
        return false;
    }
    if (paramRank == 0) {
        return true;  // scalar maps to index zero for every element
    } else {
        if (paramShape == nullptr) {
            error = "gamma shape is missing";
            return false;
        }
        if (!ProductOf(paramShape, 0, paramRank, plan.paramNum, error)) {
            return false;
        }
        // The reference appends singleton dimensions until the parameter rank
        // reaches the normalization rank, then uses NumPy broadcasting.
        const int64_t suffix = rank - paramRank;
        const int64_t first = suffix > normAxis ? normAxis : suffix;
        bool referenceFits = true;
        bool exactSuffix = (suffix == paramsAxis);
        for (int64_t d = 0; d < paramRank; ++d) {
            referenceFits &= paramShape[d] == 1 || paramShape[d] == xShape[first + d];
            exactSuffix = exactSuffix && paramShape[d] == xShape[suffix + d];
        }
        if (referenceFits && plan.paramNum == 1) {
            return true;
        }
        if (referenceFits && (!exactSuffix || (first != paramsAxis && plan.paramNum > 1))) {
            plan.mappedRank = static_cast<int32_t>(rank);
            int64_t stride = 1;
            for (int64_t d = paramRank; d-- > 0;) {
                plan.paramStride[first + d] = paramShape[d] == 1 ? 0 : stride;
                stride *= paramShape[d];
            }
            plan.paramLength = plan.paramNum;
            CanonicalizeMappedPlan(xShape, plan);
            return true;
        }
        if (!exactSuffix) {
            error = "parameter dimensions cannot broadcast to x";
            return false;
        }
    }

    if (paramsAxis < normAxis) {
        // 参数覆盖的维度比归一化块更长：参数逐行整块下发
        int64_t plane = 1;
        if (!ProductOf(xShape, paramsAxis, normAxis, plane, error)) {
            return false;
        }
        plan.paramPlane = plane;
        plan.paramLength = plan.rowLength;
        if (plan.rowLength > 0 && plan.paramNum != plane * plan.rowLength) {
            error = "gamma/beta element count does not match the normalized block";
            return false;
        }
        return true;
    }
    // 参数覆盖的是归一化块末尾的一段：在一行内以 paramLength 为周期重复
    int64_t inner = 1;
    if (!ProductOf(xShape, normAxis, paramsAxis, inner, error)) {
        return false;
    }
    plan.paramPlane = 1;
    if (plan.rowLength == 0) {
        plan.paramLength = plan.paramNum > 0 ? plan.paramNum : 1;
        return true;
    }
    if (inner <= 0 || plan.rowLength % inner != 0) {
        error = "normalized block is not divisible by the parameter block";
        return false;
    }
    plan.paramLength = plan.rowLength / inner;
    if (plan.paramNum != plan.paramLength) {
        error = "gamma/beta element count does not match the parameter block";
        return false;
    }
    return true;
}

} // namespace layer_norm_v3

/*!
 * \file layer_norm_v3_tiling_utils.h
 * \brief LayerNormV3 的分核 / UB 分块 / 参数下发方式规划（op_host 与本地 CPU 校验共用）
 */


#include <cstdint>
#include <string>

#include "../op_kernel/layer_norm_v3_tiling_key.h"

namespace layer_norm_v3 {

constexpr int64_t kMaxUbFactor = 8192;

//! dtype 编码：0 -> float16，1 -> float32，2 -> bfloat16（与 tiling key 的 schMode 一致）
inline int64_t ElemBytesForDtype(int64_t dtypeCode)
{
    return dtypeCode == 1 ? 4 : 2;
}

inline int64_t TplSchModeForDtype(int64_t dtypeCode)
{
    if (dtypeCode == 0) {
        return LAYERNORMV3_TPL_SCH_MODE_0;
    }
    if (dtypeCode == 2) {
        return LAYERNORMV3_TPL_SCH_MODE_2;
    }
    return LAYERNORMV3_TPL_SCH_MODE_1;
}

inline int64_t MinInt64(int64_t a, int64_t b)
{
    return a < b ? a : b;
}

inline int64_t MaxInt64(int64_t a, int64_t b)
{
    return a > b ? a : b;
}

inline int64_t Align32Bytes(int64_t bytes)
{
    return (bytes + 31) / 32 * 32;
}

/*!
 * \brief 生成 TilingData
 *
 * UB 预算按最坏情况（每元素 2 份 T 双缓冲 + float 计算区 + 参数暂存）折算 ubFactor：
 *   inQueue 2*T、outQueue 2*T、fBuf/acc0/acc1/work 各 4B、pBuf 一份 T 一份 float。
 * 行内分块按“每行一次性铺满”优先，其次保证周期重复的参数块能整块落入 UB。
 */
inline bool BuildTiling(const int64_t* xShape, int64_t rank, const int64_t* paramShape, int64_t paramRank,
                        int64_t beginNormAxis, int64_t beginParamsAxis, double epsilon, int64_t dtypeCode,
                        int64_t coreNum, uint64_t ubBytes, LayerNormV3TilingData& tiling, uint32_t& blockDim,
                        std::string& error)
{
    error.clear();
    tiling = LayerNormV3TilingData{};
    blockDim = 1;
    if (dtypeCode < 0 || dtypeCode > 2) {
        error = "unsupported input dtype";
        return false;
    }
    if (coreNum <= 0) {
        error = "invalid vector core number";
        return false;
    }
    if (epsilon < 0.0) {
        error = "epsilon must not be negative";
        return false;
    }
    const int64_t elemBytes = ElemBytesForDtype(dtypeCode);
    const int64_t align = 32 / elemBytes;
    ShapePlan plan;
    if (!ResolvePlan(xShape, rank, paramShape, paramRank, beginNormAxis, beginParamsAxis, plan, error)) {
        return false;
    }

    // ---- gamma/beta 下发方式 -------------------------------------------------
    int64_t paramMode = LAYERNORMV3_PARAM_MODE_BLOCK;
    if (plan.mappedRank > 0) {
        paramMode = LAYERNORMV3_PARAM_MODE_MAPPED;
    } else if (plan.rowLength > 0) {
        if (plan.paramLength == 1 && plan.paramNum == 1) {
            paramMode = LAYERNORMV3_PARAM_MODE_SINGLE;
        } else if (plan.paramLength == plan.rowLength) {
            const bool alignedBase = (plan.paramPlane == 1) || (plan.rowLength % align == 0);
            paramMode = alignedBase ? LAYERNORMV3_PARAM_MODE_BLOCK : LAYERNORMV3_PARAM_MODE_SCALAR;
        } else if (plan.paramLength % align == 0) {
            paramMode = LAYERNORMV3_PARAM_MODE_PERIODIC;
        } else {
            paramMode = LAYERNORMV3_PARAM_MODE_SCALAR;
        }
    }

    // ---- 执行路径与 UB 分块 ---------------------------------------------------
    // 每元素字节数（分块路径）：in/out 各 2 份 T（4*T）+ f/acc0/acc1/sq/pF/pB 各 4B（24B）
    //                          + work 4B + 参数暂存 pBufT（T）；PERIODIC 预展开时再加两段 float（8B）
    // 每元素字节数（行缓存路径）：in/out 各 2 份 T（4*T）+ 参数暂存 1 份 T + f/d/pF/pB 各 4B（20B）
    const int64_t perElem = 4 * elemBytes + 28;
    const int64_t perElemRepeat = perElem + 8;
    const int64_t perElemCached = 5 * elemBytes + 20;
    //! 由每元素字节数反推分块上限。缓冲本身按 32B 对齐分配（kernel 侧 Align32Bytes），
    //! 所以元素数不必是 32B 的整数倍；只有参数周期相关的分块才需要对齐（见 planChunked）。
    const auto capacityOf = [ubBytes](int64_t bytesPerElem) -> int64_t {
        int64_t cap = (static_cast<int64_t>(ubBytes) - 512) / bytesPerElem;
        if (cap > kMaxUbFactor) {
            cap = kMaxUbFactor;
        }
        return cap;
    };
    const int64_t capacity = capacityOf(perElem);
    if (capacity < 1) {
        error = "UB size is too small for LayerNormV3";
        return false;
    }

    // 路径 A：一行能整块放进 UB —— 单趟、x 只读一次。
    // Block/Single 参数模式下 gamma/beta 整行驻留；Periodic 模式在核内按周期展开到整行。
    const bool cacheCapable = (paramMode != LAYERNORMV3_PARAM_MODE_SCALAR && paramMode != LAYERNORMV3_PARAM_MODE_MAPPED);
    int64_t rowCached = (cacheCapable && plan.rowLength > 0 && plan.rowLength <= capacityOf(perElemCached)) ? 1 : 0;
    int64_t ubFactor = capacity;
    bool repeatMode = false;   // PERIODIC 变体 A：整个周期在 UB 内预展开

    //! 分块路径的分块选择（含 PERIODIC 的两种变体）
    const auto planChunked = [&]() {
        ubFactor = capacity;
        repeatMode = false;
        if (paramMode == LAYERNORMV3_PARAM_MODE_PERIODIC ||
            (paramMode == LAYERNORMV3_PARAM_MODE_SCALAR && plan.paramPlane == 1 && plan.paramLength > 1 && plan.paramLength < plan.rowLength)) {
            const int64_t capacityRepeat = capacityOf(perElemRepeat);
            const int64_t alP = (dtypeCode == 0) ? 16 : 8;
            int64_t gP = alP, tP = plan.paramLength % alP;
            while (tP != 0) { const int64_t rP = gP % tP; gP = tP; tP = rP; }
            const int64_t bp = (plan.paramLength > 0) ? (plan.paramLength * (alP / gP)) : 0;
            if (bp > 0 && bp <= capacityRepeat) {
                ubFactor = bp * MaxInt64(capacityRepeat / bp, 1);
                repeatMode = true;
            } else if (paramMode == LAYERNORMV3_PARAM_MODE_PERIODIC) {
                // 变体 B：分块取周期的约数（且 32B 对齐），保证每块的参数切片不跨周期
                int64_t best = align;
                for (int64_t k = capacity / align; k >= 1; --k) {
                    if (plan.paramLength % (k * align) == 0) {
                        best = k * align;
                        break;
                    }
                }
                ubFactor = best;
            }
        }
        // 行内一次铺满优先（PERIODIC 时 rowLength 一定是周期与对齐的整数倍）
        if (plan.rowLength > 0 && plan.rowLength < ubFactor) {
            ubFactor = plan.rowLength;
        }
        if (ubFactor < 1) {
            ubFactor = 1;
        }
    };

    //! 给定 ubFactor 时的参数暂存上限、周期缓冲与精确 UB 用量（与 kernel 的 InitBuffer 一一对应）
    const auto computeUsage = [&](int64_t& pc, int64_t& rb) -> int64_t {
        if (rowCached != 0) {
            pc = (paramMode == LAYERNORMV3_PARAM_MODE_SINGLE) ? 1 : plan.paramLength;
            rb = 0;
            if (dtypeCode == 1) {
                // Same cached/chunked selection threshold as the reference.
                // FP32 f/dev alias the input/output queue buffers respectively.
                return Align32Bytes(2 * ubFactor * elemBytes) * 2 + Align32Bytes(ubFactor * elemBytes) +
                       Align32Bytes(4 * ubFactor) * 2 + Align32Bytes(4 * ubFactor + 32) + 256 +
                       (plan.rowLength <= 1024 ? 512 : 0);
            }
            return Align32Bytes(2 * ubFactor * elemBytes) * 2 + Align32Bytes(ubFactor * elemBytes) +
                   Align32Bytes(4 * ubFactor) * 4 + Align32Bytes(4 * ubFactor + 32) + 256;
        }
        if (paramMode == LAYERNORMV3_PARAM_MODE_SINGLE) {
            pc = 1;
        } else if (paramMode == LAYERNORMV3_PARAM_MODE_SCALAR) {
            pc = repeatMode ? plan.paramLength : ubFactor;
        } else if (paramMode == LAYERNORMV3_PARAM_MODE_PERIODIC && repeatMode) {
            pc = plan.paramLength;   // kernel 按 paramCap == paramLength 判定“整周期预展开”
        } else {
            pc = ubFactor;
        }
        rb = repeatMode ? 2 * Align32Bytes(ubFactor * 4) : 0;
        return Align32Bytes(2 * ubFactor * elemBytes) * 2 + Align32Bytes(4 * ubFactor) * 6 +
               Align32Bytes(4 * ubFactor + 32) + 256 + Align32Bytes(pc * elemBytes) +
               Align32Bytes(pc * 4) * (paramMode == LAYERNORMV3_PARAM_MODE_SCALAR ? 2 : 1) + rb;
    };

    if (rowCached != 0) {
        ubFactor = plan.rowLength;
    } else {
        planChunked();
    }
    int64_t paramCap = 0;
    int64_t repeatBytes = 0;
    int64_t usage = computeUsage(paramCap, repeatBytes);
    if (usage > static_cast<int64_t>(ubBytes) && rowCached != 0) {
        // 行缓存路径的固定开销（对齐取整）放不下：退回分块两趟
        rowCached = 0;
        planChunked();
        usage = computeUsage(paramCap, repeatBytes);
    }
    for (int32_t guard = 0; usage > static_cast<int64_t>(ubBytes) && guard < 32 && ubFactor > align; ++guard) {
        ubFactor = MaxInt64(ubFactor / 2 / align * align, align);
        usage = computeUsage(paramCap, repeatBytes);
    }
    if (usage > static_cast<int64_t>(ubBytes)) {
        error = "UB size is too small for the planned tile";
        return false;
    }

    // ---- 分核 ---------------------------------------------------------------
    int64_t blockFactor = 1;
    int64_t blocks = 1;
    if (plan.rows > 0 && plan.rowLength > 0) {
        // Rows are independent: expose all available row parallelism, including
        // small tensors. The kernel balances rows using the launch block count.
        int64_t maxBlocks = coreNum;
        if (maxBlocks > plan.rows) {
            maxBlocks = plan.rows;
        }
        if (maxBlocks < 1) {
            maxBlocks = 1;
        }
        blockFactor = (plan.rows + maxBlocks - 1) / maxBlocks;
        if (blockFactor < 1) {
            blockFactor = 1;
        }
        blocks = maxBlocks;
        if (blocks < 1) {
            blocks = 1;
        }
        if (blocks > coreNum) {
            blocks = coreNum;
        }
    } else {
        blockFactor = 0;
    }

    tiling.totalNum = plan.rows * plan.rowLength;
    tiling.blockFactor = blockFactor;
    tiling.ubFactor = ubFactor;
    tiling.rows = plan.rows;
    tiling.rowLength = plan.rowLength;
    tiling.paramLength = plan.paramLength;
    tiling.paramPlane = plan.paramPlane;
    tiling.paramCap = paramCap;
    tiling.paramNum = plan.paramNum;
    tiling.mappedRank = plan.mappedRank;
    for (int32_t d = 0; d < plan.mappedRank; ++d) {
        tiling.extent[d] = xShape[d];
        tiling.paramStride[d] = plan.paramStride[d];
    }
    tiling.paramMode = static_cast<int32_t>(paramMode);
    // Mode 2 is the FP32 vector-resident statistics path (same tiling ABI).
    // Target latency-bound short rows; keep the existing path for longer rows.
    tiling.rowCached = static_cast<int32_t>((rowCached != 0 && dtypeCode == 1 && plan.rowLength <= 1024) ? 2 : rowCached);
    // 2-byte dtypes (float16/bfloat16) can use the same short row-resident path; keep rowCached
    // truthiness untouched (it was already non-zero) so the generic path is unaffected.
    if (dtypeCode == 0 && rowCached != 0 && plan.rowLength > 0 && plan.rowLength <= 1024 &&
        paramMode == LAYERNORMV3_PARAM_MODE_BLOCK && plan.paramPlane == 1 && plan.mappedRank == 0) {
        tiling.rowCached = 2;
    }
    tiling.epsilon = static_cast<float>(epsilon);
    tiling.fastMode = 0;
    tiling.rows32 = static_cast<int32_t>(plan.rows);
    tiling.rowLen32 = static_cast<int32_t>(plan.rowLength);
    tiling.invN = (plan.rowLength > 0) ? (1.0f / static_cast<float>(plan.rowLength)) : 0.0f;
    tiling.planeAndFlags = static_cast<uint32_t>(plan.paramPlane) & 0x0fffffffU;
    blockDim = static_cast<uint32_t>(blocks);
    return true;
}

} // namespace layer_norm_v3

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;
using Ops::Base::FloorDiv;
using Ops::Base::FloorAlign;
using Ops::Base::GetUbBlockSize;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr size_t INDEX_X = 0;
constexpr size_t INDEX_GAMMA = 1;
constexpr size_t INDEX_BETA = 2;
constexpr size_t INDEX_BEGIN_NORM_AXIS = 0;
constexpr size_t INDEX_BEGIN_PARAMS_AXIS = 1;
constexpr size_t INDEX_EPSILON = 2;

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

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE;
    return ge::GRAPH_SUCCESS;
}

//! dtype 编码：0 -> float16，1 -> float32，2 -> bfloat16
static int64_t DtypeCodeOf(ge::DataType dtype)
{
    switch (dtype) {
        case ge::DT_FLOAT16:
            return 0;
        case ge::DT_FLOAT:
            return 1;
        case ge::DT_BF16:
            return 2;
        default:
            return -1;
    }
}

static inline void SetSplitKWs(gert::TilingContext* context, uint32_t bd)
{
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    const size_t sysWs = static_cast<size_t>(ascendcPlatform.GetLibApiWorkSpaceSize());
    size_t* ws = context->GetWorkspaceSizes(1);
    ws[0] = sysWs + ((static_cast<size_t>(bd) * 64U + 4095U) & ~static_cast<size_t>(4095U));
    context->SetScheduleMode(1U);
}

static int32_t PickSplitK(int64_t r, int64_t n, int64_t coreNum, int64_t minChunk)
{
    if (r <= 0 || coreNum < 2 || r * 2 > coreNum || n < minChunk * 4) return 1;
    int64_t g = coreNum / r;
    const int64_t mg = n / minChunk;
    if (g > mg) g = mg;
    if (g > 48) g = 48;
    return (g >= 2) ? static_cast<int32_t>(g) : 1;
}

static int32_t PickSplitKF32(int64_t r, int64_t n, int64_t coreNum)
{
    if (n < 24576 || (r >= 4 && n < 32768)) return 1;
    return PickSplitK(r, n, coreNum, 4096);
}

static uint32_t PickBlockDimF32(int64_t r, int64_t n, int64_t coreNum)
{
    if (n < 8 && r >= 16) {
        const int64_t grps = (r + 7) / 8;
        const int64_t gPer = (n == 1) ? 16 : ((n == 2) ? 8 : ((n <= 4) ? 4 : 2));
        int64_t t = (grps + gPer - 1) / gPer;
        if (t > grps) t = grps;
        if (t > coreNum) t = coreNum;
        if (t < 1) t = 1;
        return static_cast<uint32_t>(t);
    }
    const int64_t elems = r * n;
    int64_t target = 1;
    if (n >= 2048) {
        target = (elems <= 2048) ? 1 : r;
    } else if (n >= 512) {
        if (elems <= 1024) target = 1;
        else if (elems <= 4096) target = 4;
        else if (elems <= 8192) target = 8;
        else if (elems <= 65536) target = 16;
        else if (elems <= 131072) target = 32;
        else target = coreNum;
    } else if (n > 64) {
        if (elems <= 256) target = 1;
        else if (elems <= 1024) target = 4;
        else if (elems <= 20480) target = 8;
        else if (elems <= 65536) target = 16;
        else if (elems <= 262144) target = 32;
        else target = coreNum;
    } else {
        if (elems <= 512 && r <= 8) target = 1;
        else if (n <= 8 && r >= 32) target = (r + 15) / 16;
        else if (elems <= 1024) target = 4;
        else if (elems <= 20480) target = 8;
        else if (elems <= 131072) target = 16;
        else if (elems <= 524288) target = 32;
        else target = coreNum;
    }
    if (target > r) target = r;
    if (target > coreNum) target = coreNum;
    if (target > 1) { const int64_t mp = (r + target - 1) / target; target = (r + mp - 1) / mp; }
    if (n <= 256 && (target == 2 || target == 3)) target = (r >= 4 && coreNum >= 4) ? 4 : 1;
    if (target < 1) target = 1;
    return static_cast<uint32_t>(target);
}

static uint32_t PickBlockDimF16(int64_t r, int64_t n, int64_t coreNum)
{
    const int64_t elems = r * n;
    int64_t target = 1;
    if (n >= 2048) {
        target = (elems <= 2048) ? 1 : r;
    } else if (n >= 512) {
        if (elems <= 1024) target = 1;
        else if (elems <= 4096) target = 8;
        else if (elems <= 32768) target = 16;
        else if (elems <= 131072) target = 32;
        else target = coreNum;
    } else if (n > 64) {
        if (elems <= 256) target = 1;
        else if (elems <= 1024) target = 4;
        else if (elems <= 8192) target = 8;
        else if (elems <= 131072) target = 32;
        else target = coreNum;
    } else {
        if (elems <= 384 && r <= 8) target = 1;
        else if (n <= 8 && r >= 32) target = (r + 15) / 16;
        else if (elems <= 2048) target = 4;
        else if (elems <= 16384) target = 8;
        else if (elems <= 98304) target = 16;
        else if (elems <= 262144) target = 32;
        else target = coreNum;
    }
    if (target > r) target = r;
    if (target > coreNum) target = coreNum;
    if (target > 1) { const int64_t mp = (r + target - 1) / target; target = (r + mp - 1) / mp; }
    if (n <= 256 && (target == 2 || target == 3)) target = (r >= 4 && coreNum >= 4) ? 4 : 1;
    if (target < 1) target = 1;
    return static_cast<uint32_t>(target);
}

static uint32_t PickBlockDimBf16(int64_t r, int64_t n, int64_t coreNum, bool allowOneRow, uint64_t& tpl)
{
    if (allowOneRow && r <= coreNum) {
        tpl = 0ULL;
        return static_cast<uint32_t>(r);
    }
    tpl = 1ULL;
    if (r <= coreNum * 3) {
        int64_t t = (r < coreNum) ? r : coreNum;
        return static_cast<uint32_t>(t < 1 ? 1 : t);
    }
    // Keep rows/core <= 16 when cores allow so compact rp=16 1-pass transposed SIMD executes 1 16x16 tile.
    int64_t target = (r + 15) / 16;
    if (target < 8) target = 8;
    if (target > r / 4) target = r / 4;
    if (target > coreNum) target = coreNum;
    if (target < 1) target = 1;
    return static_cast<uint32_t>(target);
}

static ge::graphStatus LayerNormV3TilingImpl(gert::TilingContext* context)
{
    uint64_t ubSize = 0;
    int64_t coreNum = 0;
    OP_CHECK_IF(
        GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo error"),
        return ge::GRAPH_FAILED);

    OP_CHECK_IF(
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetWorkspaceSize error"),
        return ge::GRAPH_FAILED);

    const gert::StorageShape* xStorage = context->GetInputShape(INDEX_X);
    const gert::StorageShape* gammaStorage = context->GetInputShape(INDEX_GAMMA);
    OP_CHECK_NULL_WITH_CONTEXT(context, xStorage);
    OP_CHECK_NULL_WITH_CONTEXT(context, gammaStorage);

    const auto* betaStorage = context->GetInputShape(INDEX_BETA);
    OP_CHECK_NULL_WITH_CONTEXT(context, betaStorage);
    const auto& gammaDimsShape = gammaStorage->GetStorageShape();
    const auto& betaDimsShape = betaStorage->GetStorageShape();
    OP_CHECK_IF(gammaDimsShape.GetDimNum() != betaDimsShape.GetDimNum(),
                OP_LOGE(context, "gamma and beta ranks must match"), return ge::GRAPH_FAILED);
    for (size_t d = 0; d < gammaDimsShape.GetDimNum(); ++d) {
        OP_CHECK_IF(gammaDimsShape.GetDim(d) != betaDimsShape.GetDim(d),
                    OP_LOGE(context, "gamma and beta shapes must match"), return ge::GRAPH_FAILED);
    }

    const auto* xDesc = context->GetInputDesc(INDEX_X);
    OP_CHECK_NULL_WITH_CONTEXT(context, xDesc);
    const int64_t dtypeCode = DtypeCodeOf(xDesc->GetDataType());
    OP_CHECK_IF(
        dtypeCode < 0,
        OP_LOGE(context, "LayerNormV3 only supports float16/float32/bfloat16, got dtype %d",
                static_cast<int32_t>(xDesc->GetDataType())),
        return ge::GRAPH_FAILED);
    const auto* gammaDesc = context->GetInputDesc(INDEX_GAMMA);
    const auto* betaDesc = context->GetInputDesc(INDEX_BETA);
    OP_CHECK_NULL_WITH_CONTEXT(context, gammaDesc);
    OP_CHECK_NULL_WITH_CONTEXT(context, betaDesc);
    const auto paramType = gammaDesc->GetDataType();
    OP_CHECK_IF(paramType != betaDesc->GetDataType() ||
                    (paramType != xDesc->GetDataType() && paramType != ge::DT_FLOAT),
                OP_LOGE(context, "unsupported gamma/beta dtype combination"), return ge::GRAPH_FAILED);
    const auto* yDesc = context->GetOutputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, yDesc);
    OP_CHECK_IF(
        yDesc->GetDataType() != xDesc->GetDataType(),
        OP_LOGE(context, "output y dtype must match input x dtype"),
        return ge::GRAPH_FAILED);

    const gert::Shape& xShape = xStorage->GetStorageShape();
    const gert::Shape& gammaShape = gammaStorage->GetStorageShape();
    const int64_t rank = static_cast<int64_t>(xShape.GetDimNum());
    const int64_t gammaRank = static_cast<int64_t>(gammaShape.GetDimNum());
    OP_CHECK_IF(
        rank > layer_norm_v3::kMaxRank || gammaRank > layer_norm_v3::kMaxRank,
        OP_LOGE(context, "rank %ld is not supported (max %ld)", rank, layer_norm_v3::kMaxRank),
        return ge::GRAPH_FAILED);

    int64_t xDims[layer_norm_v3::kMaxRank] = {0};
    int64_t gammaDims[layer_norm_v3::kMaxRank] = {0};
    for (int64_t d = 0; d < rank; ++d) {
        xDims[d] = xShape.GetDim(static_cast<size_t>(d));
    }
    for (int64_t d = 0; d < gammaRank; ++d) {
        gammaDims[d] = gammaShape.GetDim(static_cast<size_t>(d));
    }

    const auto* attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const int64_t* beginNormAxis = attrs->GetInt(INDEX_BEGIN_NORM_AXIS);
    const int64_t* beginParamsAxis = attrs->GetInt(INDEX_BEGIN_PARAMS_AXIS);
    OP_CHECK_NULL_WITH_CONTEXT(context, beginNormAxis);
    OP_CHECK_NULL_WITH_CONTEXT(context, beginParamsAxis);
    const float* epsilonAttr = attrs->GetAttrPointer<float>(INDEX_EPSILON);
    const double epsilon = (epsilonAttr == nullptr) ? 1e-5 : static_cast<double>(*epsilonAttr);

    auto* rawTiling = context->GetRawTilingData();
    OP_CHECK_NULL_WITH_CONTEXT(context, rawTiling);
    OP_CHECK_IF(
        rawTiling->GetCapacity() < sizeof(LayerNormV3TilingData),
        OP_LOGE(context, "tiling data capacity %zu is too small for %zu bytes", rawTiling->GetCapacity(),
                sizeof(LayerNormV3TilingData)),
        return ge::GRAPH_FAILED);
    LayerNormV3TilingData* tiling = context->GetTilingData<LayerNormV3TilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    const bool isAf32 = (paramType != xDesc->GetDataType());
    // Fast host path: skip ResolvePlan / std::string / 240B memset for standard trailing-axis LayerNorm
    const int64_t normAx = (*beginNormAxis < 0) ? (*beginNormAxis + rank) : *beginNormAxis;
    const int64_t paramAx = (*beginParamsAxis < 0) ? (*beginParamsAxis + rank) : *beginParamsAxis;
    if (normAx >= 0 && normAx <= rank && paramAx == normAx && gammaRank == rank - normAx && gammaRank > 0 && epsilon >= 0.0) {
        bool match = true;
        int64_t r = 1, n = 1;
        for (int64_t d = 0; d < normAx; ++d) {
            if (xDims[d] <= 0 || r > 2000000000LL / xDims[d]) { match = false; break; }
            r *= xDims[d];
        }
        if (match) {
            for (int64_t d = 0; d < gammaRank; ++d) {
                const int64_t dim = xDims[normAx + d];
                if (dim <= 0 || dim != gammaDims[d] || n > 2000000000LL / dim) { match = false; break; }
                n *= dim;
            }
        }
        if (match && r <= 2000000000LL &&
            ((dtypeCode == 1 && !isAf32) ||
             (dtypeCode == 0 && (!isAf32 || n <= 4096)) ||
             (dtypeCode == 2 && n <= 4096))) {
            tiling->fastMode = 1;
            tiling->epsilon = static_cast<float>(epsilon);
            tiling->rows32 = static_cast<int32_t>(r);
            tiling->rowLen32 = static_cast<int32_t>(n);
            tiling->invN = 1.0f / static_cast<float>(n);
            tiling->planeAndFlags = 1U | (isAf32 ? (static_cast<uint32_t>(LNV3_FLAG_FP32_AFFINE) << 28) : 0U);
            tiling->totalNum = r * n;
            uint32_t bd = 1U;
            uint64_t tpl = 1ULL;
            if (dtypeCode == 1) {
                const int32_t sk = PickSplitKF32(r, n, coreNum);
                if (sk >= 2) {
                    bd = static_cast<uint32_t>(r * sk);
                    tiling->planeAndFlags = static_cast<uint32_t>(sk);
                    SetSplitKWs(context, bd);
                } else {
                    bd = PickBlockDimF32(r, n, coreNum);
                    const int64_t maxPer = (r + bd - 1) / bd;
                    if (n <= 64 && maxPer <= 200 && (n >= 8 || r < 16)) {
                        tpl = 0ULL;
                        tiling->fastMode = static_cast<int32_t>(r / bd);
                        tiling->planeAndFlags = static_cast<uint32_t>(r % bd);
                    }
                }
            } else if (dtypeCode == 0) {
                const int32_t sk = (!isAf32) ? PickSplitK(r, n, coreNum, 8192) : 1;
                if (sk >= 2) {
                    bd = static_cast<uint32_t>(r * sk);
                    tiling->planeAndFlags = static_cast<uint32_t>(sk);
                    SetSplitKWs(context, bd);
                } else {
                    bd = PickBlockDimF16(r, n, coreNum);
                    const int64_t maxPer = (r + bd - 1) / bd;
                    if (n <= 64 && maxPer <= 64) {
                        tpl = 0ULL;
                        tiling->fastMode = static_cast<int32_t>(r / bd);
                        tiling->planeAndFlags = static_cast<uint32_t>(r % bd);
                    }
                }
            } else {
                bd = PickBlockDimBf16(r, n, coreNum, true, tpl);
            }
            rawTiling->SetDataSize(32U);
            context->SetBlockDim(bd);
            context->SetTilingKey(GET_TPL_TILING_KEY(tpl));
            return ge::GRAPH_SUCCESS;
        }
    }

    uint32_t blockDim = 1;
    std::string error;
    OP_CHECK_IF(
        !layer_norm_v3::BuildTiling(xDims, rank, gammaDims, gammaRank, *beginNormAxis, *beginParamsAxis, epsilon,
                                    dtypeCode, coreNum, ubSize, *tiling, blockDim, error),
        OP_LOGE(context, "LayerNormV3 tiling failed: %s", error.c_str()),
        return ge::GRAPH_FAILED);
    tiling->fp32Affine = isAf32 ? 1 : 0;
    uint64_t tplMode = 2ULL;
    const int64_t r = tiling->rows;
    const int64_t n = tiling->rowLength;
    const int64_t pm = tiling->paramMode;
    const int64_t pp = tiling->paramPlane;
    const bool valid32 = (tiling->totalNum > 0 && r > 0 && r <= 2000000000LL && n > 0 &&
                          tiling->mappedRank == 0 && pp > 0 && pp < (1LL << 27));
    if (valid32 && n <= 2000000000LL) {
        const int64_t pLen = tiling->paramLength;
        const bool isBlockLike = (pm == LAYERNORMV3_PARAM_MODE_BLOCK) ||
                                 (pm == LAYERNORMV3_PARAM_MODE_SCALAR && pLen == n);
        const bool isSingle = (pm == LAYERNORMV3_PARAM_MODE_SINGLE);
        const bool isPer = (pp == 1 && pLen > 1 && pLen < n && pLen < (1LL << 27) &&
                            (pm == LAYERNORMV3_PARAM_MODE_PERIODIC || pm == LAYERNORMV3_PARAM_MODE_SCALAR));
        uint32_t flags = isAf32 ? static_cast<uint32_t>(LNV3_FLAG_FP32_AFFINE) : 0U;
        if (isSingle) flags |= static_cast<uint32_t>(LNV3_FLAG_SINGLE);
        else if (isPer) flags |= static_cast<uint32_t>(LNV3_FLAG_PERIODIC);
        else if (pp > 1) flags |= static_cast<uint32_t>(LNV3_FLAG_HAS_PLANE);
        const uint32_t pField = static_cast<uint32_t>(isPer ? pLen : pp) & 0x07ffffffU;
        const bool f32SglSk = (flags == static_cast<uint32_t>(LNV3_FLAG_SINGLE) && PickSplitKF32(r, n, coreNum) >= 2);
        if (dtypeCode == 1 && !isAf32 && (isBlockLike || isSingle || isPer) && (flags == 0U || n <= 4096 || f32SglSk)) {
            tiling->fastMode = 2;
            tiling->planeAndFlags = pField | (flags << 28);
            blockDim = PickBlockDimF32(r, n, coreNum);
            const int64_t maxPer = (r + blockDim - 1) / blockDim;
            if (isBlockLike && pp == 1 && n <= 64 && maxPer <= 200 && (n >= 8 || r < 16)) {
                tplMode = 0ULL;
                tiling->fastMode = static_cast<int32_t>(r / blockDim);
                tiling->planeAndFlags = static_cast<uint32_t>(r % blockDim);
            } else {
                const int32_t sk = (flags == 0U || f32SglSk) ? PickSplitKF32(r, n, coreNum) : 1;
                if (sk >= 2) {
                    blockDim = static_cast<uint32_t>(r * sk);
                    tiling->planeAndFlags = static_cast<uint32_t>(sk) | (flags << 28);
                    SetSplitKWs(context, blockDim);
                }
                tplMode = 1ULL;
            }
        } else if (dtypeCode == 0 && (isBlockLike || isSingle || isPer) && (flags == 0U || n <= 4096)) {
            tiling->fastMode = 2;
            tiling->planeAndFlags = pField | (flags << 28);
            blockDim = PickBlockDimF16(r, n, coreNum);
            const int64_t maxPer = (r + blockDim - 1) / blockDim;
            if (isBlockLike && pp == 1 && n <= 64 && maxPer <= 64) {
                tplMode = 0ULL;
                tiling->fastMode = static_cast<int32_t>(r / blockDim);
                tiling->planeAndFlags = static_cast<uint32_t>(r % blockDim);
            } else {
                const int32_t sk = (flags == 0U) ? PickSplitK(r, n, coreNum, 8192) : 1;
                if (sk >= 2) {
                    blockDim = static_cast<uint32_t>(r * sk);
                    tiling->planeAndFlags = static_cast<uint32_t>(sk);
                    SetSplitKWs(context, blockDim);
                }
                tplMode = 1ULL;
            }
        } else if (dtypeCode == 2 && n <= 4096 && (isBlockLike || isSingle || isPer)) {
            tiling->fastMode = 2;
            tiling->planeAndFlags = pField | (flags << 28);
            if (isBlockLike && pp == 1 && r <= coreNum) {
                blockDim = PickBlockDimBf16(r, n, coreNum, true, tplMode);
            } else if (pp > 1) {
                blockDim = static_cast<uint32_t>(r < coreNum ? r : coreNum);
                tplMode = 1ULL;
            } else {
                blockDim = PickBlockDimBf16(r, n, coreNum, false, tplMode);
                tplMode = 1ULL;
            }
        }
    } else if (tiling->totalNum > 0 && r > 0 && r <= 2000000000LL && n > 0 && tiling->mappedRank > 0) {
        bool outerZero = false, innerFull = false;
        int64_t segLen = 0, segRep = 0;
        const int64_t maxMapN = 4096;
        uint32_t flags = isAf32 ? static_cast<uint32_t>(LNV3_FLAG_FP32_AFFINE) : 0U;
        bool ok = false;
        uint32_t pField = 0U;
        if (layer_norm_v3::AnalyzeMappedFast(xDims, rank, normAx, tiling->paramStride, r, n,
                                             outerZero, innerFull, segLen, segRep)) {
            if (outerZero && n <= maxMapN) {
                flags |= static_cast<uint32_t>(LNV3_FLAG_PERIODIC);
                if (segLen >= 1 && segLen < 16384 && segRep > 1 && segRep < 8192) {
                    pField = (1U << 27) | static_cast<uint32_t>(segLen) | (static_cast<uint32_t>(segRep) << 14);
                } else {
                    pField = 0U;
                }
                ok = true;
            } else if (innerFull && segLen >= 1 && segLen < 16384 && segRep > 1 && segRep < 8192 && n <= 4096) {
                flags |= static_cast<uint32_t>(LNV3_FLAG_HAS_PLANE);
                pField = (1U << 27) | static_cast<uint32_t>(segLen) | (static_cast<uint32_t>(segRep) << 14);
                ok = true;
            }
        }
        if (!ok && n <= 4096) {
            bool inZero = true, inContigFull = true;
            int64_t expIn = 1;
            for (int64_t d = rank - 1; d >= normAx; --d) {
                const int64_t sd = (xDims[d] <= 1) ? 0 : tiling->paramStride[d];
                if (sd != 0) inZero = false;
                if (xDims[d] > 1) {
                    if (sd != expIn) inContigFull = false;
                    else expIn *= xDims[d];
                }
            }
            if (expIn != n) inContigFull = false;
            flags |= static_cast<uint32_t>(LNV3_FLAG_HAS_PLANE);
            if (inZero) flags |= static_cast<uint32_t>(LNV3_FLAG_SINGLE);
            else if (!inContigFull) flags |= static_cast<uint32_t>(LNV3_FLAG_PERIODIC);
            pField = 0U;
            ok = true;
        }
        if (ok) {
            tiling->fastMode = 2;
            tiling->planeAndFlags = pField | (flags << 28);
            const bool usesPlane = (flags & static_cast<uint32_t>(LNV3_FLAG_HAS_PLANE)) != 0U;
            const bool isMapOut = usesPlane && (pField == 0U);
            const uint32_t maxRowBd = static_cast<uint32_t>((r < coreNum ? r : coreNum) < 1 ? 1 : (r < coreNum ? r : coreNum));
            if (dtypeCode == 1 && !isAf32) {
                blockDim = isMapOut ? maxRowBd : PickBlockDimF32(r, n, coreNum);
                tplMode = 1ULL;
            } else if (dtypeCode == 0) {
                blockDim = isMapOut ? maxRowBd : PickBlockDimF16(r, n, coreNum);
                tplMode = 1ULL;
            } else if (dtypeCode == 2) {
                blockDim = usesPlane ? maxRowBd : PickBlockDimBf16(r, n, coreNum, false, tplMode);
                tplMode = 1ULL;
            }
        }
    } else if (tiling->totalNum <= 0) {
        tiling->fastMode = 0;
        blockDim = 1U;
        tplMode = 2ULL;
    }
    const bool needsFull = (tplMode == 2ULL && tiling->totalNum > 0) || (tiling->mappedRank > 0);
    rawTiling->SetDataSize(needsFull ? sizeof(LayerNormV3TilingData) : 32U);
    context->SetBlockDim(blockDim);
    context->SetTilingKey(GET_TPL_TILING_KEY(tplMode));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus LayerNormV3TilingFunc(gert::TilingContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    // 任何未预期异常都转成明确的失败码，避免异常穿过 C 边界
    try {
        return LayerNormV3TilingImpl(context);
    } catch (const std::exception& e) {
        OP_LOGE(context, "LayerNormV3 tiling threw: %s", e.what());
        return ge::GRAPH_FAILED;
    } catch (...) {
        OP_LOGE(context, "LayerNormV3 tiling threw unknown exception");
        return ge::GRAPH_FAILED;
    }
}

static ge::graphStatus TilingParseForLayerNormV3([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct LayerNormV3CompileInfo {};

IMPL_OP_OPTILING(LayerNormV3).Tiling(LayerNormV3TilingFunc).TilingParse<LayerNormV3CompileInfo>(TilingParseForLayerNormV3);

} // namespace optiling

// [文件结束] op_host/layer_norm_v3_tiling.cpp（上面这一行是文件最后一行）
