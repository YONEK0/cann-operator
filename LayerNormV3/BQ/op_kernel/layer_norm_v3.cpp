/*!
 * \file layer_norm_v3.cpp
 * \brief LayerNormV3 kernel entry point.
 */
#include "layer_norm_v3.h"
#include "layer_norm_v3_tiling_key.h"

template <uint32_t schMode>
__global__ __aicore__ void layer_norm_v3(GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR y,
    GM_ADDR mean, GM_ADDR rstd, GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(LayerNormV3TilingData);
    AscendC::TPipe pipe;
    if constexpr (schMode == LAYERNORMV3_FP32_SHORT48 || schMode == LAYERNORMV3_FP32_SHORT48_64 ||
        schMode >= LAYERNORMV3_SHORT_FP16) {
        GET_TILING_DATA_WITH_STRUCT(LayerNormV3TilingHeader, head, tiling);
        // This is a complete local object. Only the fixed-path header fields
        // are read on this dispatch; affineAxes are unreachable and unused.
        LayerNormV3TilingData data;
        data.rows = head.rows;
        data.columns = head.columns;
        data.rowsPerCore = head.rowsPerCore;
        data.affineElems = head.affineElems;
        data.affineSpan = head.affineSpan;
        data.constantSpan = head.constantSpan;
        data.nzWidth = head.nzWidth;
        data.nzHeight = head.nzHeight;
        data.nzInnerWidth = head.nzInnerWidth;
        data.tileElems = head.tileElems;
        data.affineAxisCount = head.affineAxisCount;
        data.cacheAffine = head.cacheAffine;
        data.epsilon = head.epsilon;
        data.columnsFloat = head.columnsFloat;
        data.inverseColumns = head.inverseColumns;
        data.shortBatchRows = head.shortBatchRows;
        data.shortTranspose = head.shortTranspose;
        if constexpr (schMode < LAYERNORMV3_SHORT_FP16) {
            LnV3::Kernel<float, float, true, schMode == LAYERNORMV3_FP32_SHORT48_64 ? 64 : 32> op;
            op.Init(x, gamma, beta, y, mean, rstd, data, pipe);
            op.Process();
        } else {
            constexpr uint32_t baseMode = schMode - LAYERNORMV3_SHORT_FP16;
            using X = std::conditional_t<baseMode == LAYERNORMV3_FP32, float,
                std::conditional_t<baseMode == LAYERNORMV3_FP16 || baseMode == LAYERNORMV3_FP16_FP32,
                    half, bfloat16_t>>;
            using Affine = std::conditional_t<baseMode == LAYERNORMV3_FP16_FP32 ||
                baseMode == LAYERNORMV3_BF16_FP32, float, X>;
            LnV3::Kernel<X, Affine, false, 32, true> op;
            op.Init(x, gamma, beta, y, mean, rstd, data, pipe);
            op.Process();
        }
    } else {
        GET_TILING_DATA_WITH_STRUCT(LayerNormV3TilingData, data, tiling);
        using X = std::conditional_t<schMode == LAYERNORMV3_FP32, float,
            std::conditional_t<schMode == LAYERNORMV3_FP16 || schMode == LAYERNORMV3_FP16_FP32, half, bfloat16_t>>;
        using Affine = std::conditional_t<schMode == LAYERNORMV3_FP16_FP32 || schMode == LAYERNORMV3_BF16_FP32,
            float, X>;
        LnV3::Kernel<X, Affine> op;
        op.Init(x, gamma, beta, y, mean, rstd, data, pipe);
        op.Process();
    }
}
