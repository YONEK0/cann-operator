#ifndef CONCAT_D_TILING_DATA_H
#define CONCAT_D_TILING_DATA_H
#include <cstdint>

constexpr uint32_t CONCAT_D_HEADER_WIDTHS = 8U;
constexpr uint32_t CONCAT_D_MAX_CACHED_INPUTS = 256U;
constexpr uint32_t CONCAT_D_HOT_HEADER_BYTES = 64U;

constexpr uint32_t CONCAT_D_FLAG_ALL_ALIGNED32  = 1U << 0;
constexpr uint32_t CONCAT_D_FLAG_L2_BYPASS      = 1U << 1;
constexpr uint32_t CONCAT_D_FLAG_ALL_MOD4       = 1U << 2;
constexpr uint32_t CONCAT_D_FLAG_ALL_MOD2       = 1U << 3;
constexpr uint32_t CONCAT_D_FLAG_MICRO_COALESCE = 1U << 4;
constexpr uint32_t CONCAT_D_FLAG_ALL_EQ_WIDTH   = 1U << 5;
constexpr uint32_t CONCAT_D_FLAG_HAS_CACHED     = 1U << 6;
constexpr uint32_t CONCAT_D_FLAG_USE_EXT64      = 1U << 7;
constexpr uint32_t CONCAT_D_FLAG_MICRO_1D_2IN   = 1U << 8;

// meta0 layout (32 bits):
//   [0:8]   inputCount (9b, 0..511)
//   [9:14]  cores      (6b, 0..63)
//   [15:20] rowAlign   (6b, 1..32)
//   [21:22] subMode    (2b, 0..3)
//   [23:31] flags      (9b)
#define CONCAT_D_PACK_META0(nIn, cores, rowAl, sub, flg) \
    ((static_cast<uint32_t>(nIn) & 0x1FFU) |             \
     ((static_cast<uint32_t>(cores) & 0x3FU) << 9) |     \
     ((static_cast<uint32_t>(rowAl) & 0x3FU) << 15) |    \
     ((static_cast<uint32_t>(sub) & 0x3U) << 21) |       \
     ((static_cast<uint32_t>(flg) & 0x1FFU) << 23))

#define CONCAT_D_UNPACK_NIN(m)      ((m) & 0x1FFU)
#define CONCAT_D_UNPACK_CORES(m)    (((m) >> 9) & 0x3FU)
#define CONCAT_D_UNPACK_ROWALIGN(m) (((m) >> 15) & 0x3FU)
#define CONCAT_D_UNPACK_SUBMODE(m)  (((m) >> 21) & 0x3U)
#define CONCAT_D_UNPACK_FLAGS(m)    (((m) >> 23) & 0x1FFU)

struct ConcatDHeader {
    // ---- Bytes 0..31 (Sector 0): ALL fields MicroRaw needs for nIn <= 4! ----
    uint32_t meta0 = 0;
    uint32_t totalBytes32 = 0;
    uint32_t outerCount32 = 0;
    uint32_t outputRowBytes32 = 0;
    uint32_t cachedWidths[CONCAT_D_HEADER_WIDTHS] = {}; // 16..47 (w[0..3] in 16..31, w[4..7] in 32..47)
    // ---- Bytes 48..63: Remaining hot params inside Cache Line 0 (64B total!) ----
    uint32_t tileBytes = 0;
    uint32_t param0 = 0;
    uint32_t param1 = 0;
    uint32_t param2 = 0;
    // ---- Bytes 64..127: Cold 64-bit extension (ONLY transferred/read when USE_EXT64 or nIn > 8) ----
    uint64_t totalBytes64 = 0;
    uint64_t outerCount64 = 0;
    uint64_t innerBytes64 = 0;
    uint64_t outputRowBytes64 = 0;
    uint64_t axis64 = 0;
    uint32_t fullInputCount = 0;
    uint32_t fullCores = 0;
    uint32_t cachedCount = 0;
    uint32_t pad[3] = {};
};
static_assert(sizeof(ConcatDHeader) == 128, "ConcatDHeader ABI must stay 128 bytes (32B aligned)");

struct ConcatDTilingData {
    ConcatDHeader hdr;
    uint32_t extWidths[CONCAT_D_MAX_CACHED_INPUTS] = {};
};
static_assert(sizeof(ConcatDTilingData) == 1152, "ConcatDTilingData ABI must fit within 4096 bytes");
#endif
