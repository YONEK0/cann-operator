#ifndef MULTILABEL_MARGIN_LOSS_TILING_DATA_H
#define MULTILABEL_MARGIN_LOSS_TILING_DATA_H
#include <cstdint>

struct MultilabelMarginLossTilingData {
    // Cache Line 0 (32 B): ALL fields read by 1-core hot leaves (0..4)
    uint32_t meta0;
    uint32_t blockDim;
    uint32_t rows32;
    uint32_t classes32;
    uint32_t targetW32;
    uint32_t paramA;
    float    invC;
    float    invScale;

    // Cache Line 1 (32 B): multi-core params + sync epoch tokens (CL0+CL1 = ONLY 2 CLs!)
    uint32_t paramB;
    uint32_t tileCap;
    float    invN;
    uint32_t pad0;
    uint64_t pad2;
    uint64_t pad3;

    // Cache Line 2 (32 B): full 64-bit dimensions (only for STREAM_HUGE or >4B tensors)
    int64_t rows64;
    int64_t classes64;
    int64_t targetW64;
    int64_t totalNum64;
};

#endif // MULTILABEL_MARGIN_LOSS_TILING_DATA_H
