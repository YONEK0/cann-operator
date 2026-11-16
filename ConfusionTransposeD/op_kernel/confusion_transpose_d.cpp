/*!
 * \file confusion_transpose_d.cpp
 * \brief ConfusionTransposeD 算子 kernel 入口
 *
 * 模板参数 schMode 由 TilingKey 携带（仅编码调度模式，与 dtype 无关）；
 * dtype 由 def.cpp 的 DataTypeList 驱动，经编译宏 DTYPE_X 实例化，共 11 种。
 */
#include "confusion_transpose_d.h"

template <uint32_t schMode>
__global__ __aicore__ void confusion_transpose_d(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(ConfusionTransposeDSeedTilingData);
    if constexpr (schMode == static_cast<uint32_t>(CONFUSIONTRANSPOSED_TPL_SCH_MODE_0)) {
        GET_TILING_DATA_WITH_STRUCT(ConfusionTransposeDTilingData, tilingData, tiling);
        NsConfusionTransposeD::ConfusionTransposeD<DTYPE_X> op;
        op.Init(x, y, &tilingData, tiling);
        op.Process();
    } else if constexpr (schMode == static_cast<uint32_t>(CONFUSIONTRANSPOSED_TPL_SCH_MODE_9)) {
        GET_TILING_DATA_WITH_STRUCT(ConfusionTransposeDMatrixTilingData, tilingData, tiling);
        AscendC::TPipe pipe;
        NsConfusionTransposeD::ConfusionTransposeDCut<
            DTYPE_X, false, ConfusionTransposeDMatrixTilingData, true> op;
        op.Init(x, y, &tilingData, &pipe, tiling);
        op.Process();
    } else if constexpr (schMode == static_cast<uint32_t>(CONFUSIONTRANSPOSED_TPL_SCH_MODE_8)) {
        GET_TILING_DATA_WITH_STRUCT(ConfusionTransposeDNLastTilingData, tilingData, tiling);
        NsConfusionTransposeD::ConfusionTransposeDNLast<DTYPE_X> op;
        op.Init(x, y, &tilingData);
        op.Process();
    } else if constexpr (schMode == static_cast<uint32_t>(CONFUSIONTRANSPOSED_TPL_SCH_MODE_7)) {
        GET_TILING_DATA_WITH_STRUCT(ConfusionTransposeDNarrowTilingData, plan, tiling);
        ConfusionTransposeDTilingData tilingData;
        tilingData.totalElems = plan.totalElems;
        tilingData.rank = 2;
        tilingData.inShape[0] = plan.la;
        tilingData.inShape[1] = plan.sa;
        tilingData.inStride[0] = plan.sa;
        tilingData.inStride[1] = 1;
        tilingData.cutLa = plan.la;
        tilingData.cutSa = plan.sa;
        tilingData.cutTileRows = plan.tileRows;
        tilingData.cutTileRowsAlign = plan.tileRows;
        tilingData.cutTileCols = plan.tileCols;
        tilingData.cutTileColsAlign = plan.inputPitch;
        tilingData.cutRowTiles = plan.rowTiles;
        tilingData.cutColTiles = plan.colTiles;
        tilingData.cutTilesPerCore = plan.tilesPerCore;
        tilingData.tailCores = plan.tailCores;
        tilingData.blockDim = plan.blockDim;
        tilingData.cutRestCount = 1;
        tilingData.cutRestAxis[0] = 1;
        tilingData.cutRestMul[0] = plan.la;
        tilingData.cutInputBuffers = plan.inputBuffers;
        tilingData.cutOutputBuffers = plan.outputBuffers;
        AscendC::TPipe pipe;
        NsConfusionTransposeD::ConfusionTransposeDCut<DTYPE_X> op;
        op.Init(x, y, &tilingData, &pipe, tiling);
        op.Process();
    } else if constexpr (schMode == static_cast<uint32_t>(CONFUSIONTRANSPOSED_TPL_SCH_MODE_3) ||
                         schMode == static_cast<uint32_t>(CONFUSIONTRANSPOSED_TPL_SCH_MODE_5)) {
        GET_TILING_DATA_WITH_STRUCT(ConfusionTransposeDPackedTilingData, tilingData, tiling);
        AscendC::TPipe pipe;
        constexpr bool native = schMode == static_cast<uint32_t>(CONFUSIONTRANSPOSED_TPL_SCH_MODE_5);
        NsConfusionTransposeD::ConfusionTransposeDPacked<DTYPE_X, native> op;
        op.Init(x, y, &tilingData, &pipe, tiling);
        op.Process();
    } else if constexpr (schMode == static_cast<uint32_t>(CONFUSIONTRANSPOSED_TPL_SCH_MODE_4) ||
                         schMode == static_cast<uint32_t>(CONFUSIONTRANSPOSED_TPL_SCH_MODE_6)) {
        GET_TILING_DATA_WITH_STRUCT(ConfusionTransposeDTilingData, tilingData, tiling);
        AscendC::TPipe pipe;
        constexpr bool grouped = schMode == static_cast<uint32_t>(CONFUSIONTRANSPOSED_TPL_SCH_MODE_4);
        NsConfusionTransposeD::ConfusionTransposeDCut<DTYPE_X, grouped> op;
        op.Init(x, y, &tilingData, &pipe, tiling);
        op.Process();
    } else {
        constexpr bool copyOnly = schMode == static_cast<uint32_t>(CONFUSIONTRANSPOSED_TPL_SCH_MODE_2);
        NsConfusionTransposeD::ConfusionTransposeDSmall<DTYPE_X, copyOnly> op;
        op.Init(x, y, tiling);
        op.Process();
    }
    if constexpr (schMode != static_cast<uint32_t>(CONFUSIONTRANSPOSED_TPL_SCH_MODE_2) &&
                  schMode != static_cast<uint32_t>(CONFUSIONTRANSPOSED_TPL_SCH_MODE_5) &&
                  schMode != static_cast<uint32_t>(CONFUSIONTRANSPOSED_TPL_SCH_MODE_8)) {
        AscendC::ResetMask();
    }
}
