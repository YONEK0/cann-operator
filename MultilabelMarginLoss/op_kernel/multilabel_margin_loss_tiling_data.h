#ifndef MULTILABEL_MARGIN_LOSS_TILING_DATA_H
#define MULTILABEL_MARGIN_LOSS_TILING_DATA_H
#include <cstdint>
struct MultilabelMarginLossTilingData {
    uint64_t rows;
    uint64_t columns;
    uint64_t rowsPerCore;
    uint32_t tileElems;
    uint32_t coreCount;
    uint32_t reduction;  // 0: none, 1: mean, 2: sum
    uint32_t lanesPerRow;
    float inverseColumns;
    float inverseRows;
    uint64_t rowPhases;
};
#endif
