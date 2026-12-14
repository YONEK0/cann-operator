#ifndef CTCLOSSV2_TILING_DATA_H
#define CTCLOSSV2_TILING_DATA_H

#include <cstdint>

constexpr uint32_t CTC_TEMPORAL_DEFAULT_ROWS = 16;

struct CtcLossV2TilingData {
    // Cache Line 0 (bytes 0..63): ALL 10 fields read by RunSmallFastMicro + RunSmallFastTiny!
    int64_t time;
    int64_t batch;
    int64_t classes;
    int64_t targetStride;
    int64_t outputElements;
    int64_t blank;
    uint32_t states;
    uint32_t statePitch;
    uint32_t classPitch;
    uint32_t packedTargets;
    // Cache Line 1 (bytes 64..111): Secondary / multi-core fields
    uint32_t halfStates;
    uint32_t halfPitch;
    uint32_t inCacheRows;
    uint32_t outCacheRows;
    uint32_t stageRows;
    uint32_t targetBytes;
    uint32_t zeroInfinity;
    uint32_t sparseVocab;
    uint32_t temporalCoresPerSample;
    uint32_t temporalTileRows;
    uint32_t chunkStates;
    uint32_t reserved;
};

#endif
