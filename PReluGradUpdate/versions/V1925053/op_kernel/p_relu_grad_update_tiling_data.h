/*!
 * \file p_relu_grad_update_tiling_data.h
 * \brief tiling data struct
 *
 * 语义（与内置 TBE ops_legacy/dynamic/prelu_grad_update.py 的 compare_zero_and_select 对齐）：
 *     dx     = (features > 0) ? grads : weights[c] * grads
 *     update = (features > 0) ? 0     : features * grads
 * 其中 c 为通道下标（axis = 1），weights 按 [1, C, 1, ...] 广播；
 * features == 0（以及 NaN）走 negative 分支。
 */

#ifndef _PRELUGRADUPDATE_TILING_DATA_H_
#define _PRELUGRADUPDATE_TILING_DATA_H_

constexpr int32_t PRELU_TILING_MODE_RUN = 0;       // 按 run（单个通道的一段连续元素）切 tile
constexpr int32_t PRELU_TILING_MODE_CHAN = 1;      // 按通道跨行（2D strided）切 tile
constexpr int32_t PRELU_TILING_MODE_PERIODIC = 2;  // 周期性权重：C*inner 为一个周期，整块 1D 搬运

constexpr int32_t PRELU_WEIGHT_SCALAR = 0;   // weights 只有 1 个元素
constexpr int32_t PRELU_WEIGHT_CHANNEL = 1;  // weights 长度 == channelNum
constexpr int32_t PRELU_WEIGHT_ROW = 2;      // weights 长度 == channelNum * innerNum

struct PReluGradUpdateTilingData {
    int64_t totalNum = 0;      // 输入元素总数
    int64_t outerNum = 0;      // N = 外维
    int64_t channelNum = 0;    // C = 通道数
    int64_t innerNum = 0;      // I = 通道内元素数
    int64_t ubFactor = 0;      // 单次 UB 计算的元素数上限（128 对齐）
    int64_t blockRows = 0;     // 单次搬运 run/row/period 数
    int64_t totalTiles = 0;    // 总 tile 数
    int64_t perCoreTiles = 0;  // 每核 tile 数
    int64_t rowBlocks = 0;     // MODE_CHAN：每个通道的行分块数
    int64_t tilesPerRun = 0;   // MODE_RUN：每个 run 的 tile 数
    int32_t mode = 0;          // PRELU_TILING_MODE_RUN / CHAN / PERIODIC
    int32_t weightMode = 0;    // PRELU_WEIGHT_SCALAR / CHANNEL / ROW
    int32_t usedCoreNum = 1;   // 实际使用的核数
    int32_t alignedPeriod = 0; // MODE_PERIODIC: 对齐到 8 floats 倍数的周期长度
};
#endif
