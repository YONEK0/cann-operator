#ifndef _SYNCBATCHNORMGATHERSTATS_TILING_DATA_H_
#define _SYNCBATCHNORMGATHERSTATS_TILING_DATA_H_

#include <cstdint>

struct SyncBatchNormGatherStatsTilingData {
    // Cache Line 0 (0..31B): TINY/SMALL 纯叶子核仅读此单条 32B cache line
    uint32_t bytesT = 0;           // 0..3:  SINGLE=totalNum*sizeof(T) | BULK=bitcast<u32>(sLo)
    uint32_t bytesF = 0;           // 4..7:  SINGLE=totalNum*4         | BULK=bitcast<u32>(sHiA)
    float momentumHi = 0.1f;       // 8..11
    float oneMinusHi = 0.9f;       // 12..15 (恒等于 sHi)
    float eps = 1e-05f;            // 16..19
    float momentumLo = 0.0f;       // 20..23
    uint32_t ubFactor = 64;        // 24..27: SINGLE=cntBytes(4/8)     | BULK=ubFactor
    uint32_t flags = 0;            // 28..31: bit0=sampleCountIsI64, bit1=exactMom, bit2=needExact
    // Cache Line 1 (32..63B): 严守 64B，复用闲置字段传递 Host 原生 fp64 预拆 sLo/sHiA
    int64_t totalNum = 0;          // 32..39
    int64_t blockFactor = 64;      // 40..47: SINGLE=pack(sLo, sHiA)   | BULK=bigFactor
    int64_t tailBlockFactor = 64;  // 48..55: SINGLE=unused            | BULK=smallFactor
    uint32_t bigCoreNum = 1;       // 56..59
    float momentum = 0.1f;         // 60..63
};

#endif
