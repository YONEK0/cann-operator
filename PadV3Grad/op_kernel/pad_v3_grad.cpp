#include "pad_v3_grad.h"
template <uint32_t schMode>
__global__ __aicore__ void pad_v3_grad(GM_ADDR x, GM_ADDR paddings, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
    REGISTER_TILING_DEFAULT(PadV3GradTilingData);
    GET_TILING_DATA_WITH_STRUCT(PadV3GradTilingData, td, tiling);
    NsPadV3Grad::PadV3Grad<DTYPE_X,DTYPE_PADDINGS,schMode> op;
    op.Init(x,paddings,y,&td);
    op.Process();
}
