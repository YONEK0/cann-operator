#include "layer_norm_v3.h"
#include <cstddef>
#ifndef DTYPE_X
#define DTYPE_X float
#endif
#ifndef DTYPE_GAMMA
#define DTYPE_GAMMA DTYPE_X
#endif
using namespace AscendC;
template <uint32_t schMode>
__global__ __aicore__ void layer_norm_v3(GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR y,
GM_ADDR mean, GM_ADDR rstd, GM_ADDR workspace, GM_ADDR tiling)
{
KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
KERNEL_TASK_TYPE(1, KERNEL_TYPE_MIX_AIV_1_0);
REGISTER_TILING_DEFAULT(LayerNormV3TilingData);
constexpr bool kIsF32 = (sizeof(DTYPE_X) == 4);
constexpr bool kIsF16 = IsSameType<DTYPE_X, half>::value;
constexpr bool kAf32 = (!kIsF32) && (sizeof(DTYPE_GAMMA) == 4);
const __gm__ uint32_t* cl0 = reinterpret_cast<const __gm__ uint32_t*>(tiling);
if constexpr (schMode == 0U) {
const float eps = *reinterpret_cast<const __gm__ float*>(tiling + 4);
const int32_t rows = static_cast<int32_t>(cl0[2]);
const int32_t n = static_cast<int32_t>(cl0[3]);
const float invN = *reinterpret_cast<const __gm__ float*>(tiling + 16);
if constexpr (kIsF32) {
NsLayerNormV3::FastF32OneShot(x, gamma, beta, y, mean, rstd, rows, n,
static_cast<int32_t>(cl0[0]), static_cast<int32_t>(cl0[5]), invN, eps);
} else if constexpr (kIsF16) {
NsLayerNormV3::FastF16OneShot<kAf32>(x, gamma, beta, y, mean, rstd, rows, n,
static_cast<int32_t>(cl0[0]), static_cast<int32_t>(cl0[5]), invN, eps);
} else {
NsLayerNormV3::FastBf16OneRow<kAf32>(x, gamma, beta, y, mean, rstd, rows, n, eps);
}
} else if constexpr (schMode == 1U) {
const float eps = *reinterpret_cast<const __gm__ float*>(tiling + 4);
const int32_t rows = static_cast<int32_t>(cl0[2]);
const int32_t n = static_cast<int32_t>(cl0[3]);
const float invN = *reinterpret_cast<const __gm__ float*>(tiling + 16);
const uint32_t pf = cl0[5];
const int32_t pVal = static_cast<int32_t>(pf & 0x0fffffffU);
const int32_t flags = static_cast<int32_t>(pf >> 28);
if constexpr (kIsF32) {
NsLayerNormV3::FastF32General(x, gamma, beta, y, mean, rstd, rows, n, pVal, flags, invN, eps, tiling, workspace);
} else if constexpr (kIsF16) {
NsLayerNormV3::FastF16General<kAf32>(x, gamma, beta, y, mean, rstd, rows, n, pVal, flags, invN, eps, tiling, workspace);
} else {
NsLayerNormV3::FastBf16Multi<kAf32>(x, gamma, beta, y, mean, rstd, rows, n, pVal, flags, eps, tiling);
}
} else {
if (*reinterpret_cast<const __gm__ int64_t*>(tiling + 24) <= 0) {
return;
}
GET_TILING_DATA_WITH_STRUCT(LayerNormV3TilingData, tilingData, tiling);
NsLayerNormV3::LayerNormV3<DTYPE_X> op;
op.Init(x, gamma, beta, y, mean, rstd, &tilingData);
op.Process();
}
}
