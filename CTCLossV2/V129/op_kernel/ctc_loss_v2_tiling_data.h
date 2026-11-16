#ifndef CTCLOSSV2_TILING_DATA_H
#define CTCLOSSV2_TILING_DATA_H
#include <cstdint>

struct CtcLossV2TilingData {
    int64_t time;
    int64_t batch;
    int64_t classes;
    int64_t targetStride;
    int64_t outputElements;
    int64_t blank;
    uint32_t states;
    uint32_t statePitch;
    uint32_t classPitch;
    uint32_t cacheRows;
    uint32_t targetBytes;
    uint32_t zeroInfinity;
    uint32_t packedTargets;
    uint32_t outputCacheRows;
};
#endif
