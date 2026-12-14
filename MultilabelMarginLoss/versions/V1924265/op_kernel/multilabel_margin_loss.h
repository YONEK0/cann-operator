#ifndef MULTILABEL_MARGIN_LOSS_H
#define MULTILABEL_MARGIN_LOSS_H
#define K_MAX_SHAPE_DIM 0
#include <cstdint>
#include <limits>
#include <type_traits>
#include "kernel_operator.h"
#include "multilabel_margin_loss_tiling_data.h"
#include "multilabel_margin_loss_tiling_key.h"
namespace NsMultilabelMarginLoss {
using namespace AscendC;
constexpr uint32_t MML_STRIPE_CAP = 2048U;
constexpr uint32_t MML_TGT_TILE   = 2048U;
constexpr uint32_t MML_TGT_BATCH  = 128U;
__aicore__ inline int64_t MinI64(int64_t a, int64_t b) { return a < b ? a : b; }
__aicore__ inline uint32_t MinU32(uint32_t a, uint32_t b) { return a < b ? a : b; }
__aicore__ inline uint32_t AlignUpU32(uint32_t x, uint32_t a) { return ((x + a - 1U) / a) * a; }
__aicore__ inline int64_t AlignUpI64(int64_t x, int64_t a) { return ((x + a - 1) / a) * a; }
__aicore__ inline __ubuf__ uint8_t* UbBase()
{
return reinterpret_cast<__ubuf__ uint8_t*>(get_imm(0));
}
template <typename T>
__aicore__ inline __ubuf__ T* UbPtr(uint32_t byteOff)
{
return reinterpret_cast<__ubuf__ T*>(UbBase() + byteOff);
}
__aicore__ inline void SyncMTE2ToS()  { set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0); wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0); }
__aicore__ inline void SyncMTE2ToV()  { set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); }
__aicore__ inline void SyncSToV()     { set_flag(PIPE_S, PIPE_V, EVENT_ID0); wait_flag(PIPE_S, PIPE_V, EVENT_ID0); }
__aicore__ inline void SyncVToS()     { set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0); }
__aicore__ inline void SyncSToMTE3()  { set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0); }
__aicore__ inline void SyncVToMTE3()  { set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); }
__aicore__ inline void SyncMTE3ToS()  { set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0); wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0); }
__aicore__ inline void SyncMTE3ToV()  { set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0); }
__aicore__ inline void SyncSToMTE2()  { set_flag(PIPE_S, PIPE_MTE2, EVENT_ID0); wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID0); }
__aicore__ inline void SyncVToMTE2()  { set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0); }
#if defined(__MSTX_DFX_REPORT__) && __has_include("sanitizer_report.h")
#include "sanitizer_report.h"
#define MML_SAN_FUSE_START() Sanitizer::SanitizerFuseScopeStart()
#define MML_SAN_FUSE_END()   Sanitizer::SanitizerFuseScopeEnd()
#define MML_SAN_BARRIER(n_)  do { Sanitizer::MstxCrossCoreBarrier b__{}; b__.usedCoreNum = (n_); Sanitizer::SanitizerReport(b__); } while (0)
#else
#define MML_SAN_FUSE_START()
#define MML_SAN_FUSE_END()
#define MML_SAN_BARRIER(n_)
#endif
__aicore__ inline void SoftBarrierPhase(
__gm__ uint32_t* wsPhaseGm, __ubuf__ uint32_t* ubBuf,
uint32_t blk, uint32_t blocks, uint64_t tokLo, uint64_t tokHi)
{
pipe_barrier(PIPE_ALL);
if (blocks <= 1U) return;
const uint32_t t0 = static_cast<uint32_t>(tokLo);
const uint32_t t1 = static_cast<uint32_t>(tokLo >> 32);
const uint32_t g0 = t0 ^ 0xA5A55A5AU;
const uint32_t g1 = t1 ^ 0x3C3CC3C3U;
(void)tokHi;
MML_SAN_FUSE_START();
if (blk != 0U) {
ubBuf[0] = t0; ubBuf[1] = t1; ubBuf[2] = 0U; ubBuf[3] = 0U;
ubBuf[4] = 0U; ubBuf[5] = 0U; ubBuf[6] = 0U; ubBuf[7] = 0U;
SyncSToMTE3();
copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(wsPhaseGm + blk * 8U),
reinterpret_cast<__ubuf__ void*>(ubBuf), 0, 1, 1, 0, 0);
set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
__ubuf__ uint32_t* pollUb = ubBuf + 8U;
while (true) {
copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(pollUb),
const_cast<__gm__ void*>(reinterpret_cast<const __gm__ void*>(wsPhaseGm + blocks * 8U)),
0, 1, 1, 0, 0);
SyncMTE2ToS();
const uint32_t diff = (pollUb[0] ^ g0) | (pollUb[1] ^ g1);
if (diff == 0U) break;
SyncSToMTE2();
volatile uint32_t spin = blk + 1U;
for (uint32_t sp = 0U; sp < 10U; ++sp) {
spin = spin * 1664525U + 1013904223U;
}
}
} else {
const uint32_t nPeers = blocks - 1U;
while (true) {
copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(ubBuf),
const_cast<__gm__ void*>(reinterpret_cast<const __gm__ void*>(wsPhaseGm + 8U)),
0, 1, static_cast<uint16_t>(nPeers), 0, 0);
SyncMTE2ToS();
uint32_t diff = 0U;
uint32_t b = 0U;
for (; b + 4U <= nPeers; b += 4U) {
const uint32_t a0 = ubBuf[(b + 0U) * 8U], c0 = ubBuf[(b + 0U) * 8U + 1U];
const uint32_t a1 = ubBuf[(b + 1U) * 8U], c1 = ubBuf[(b + 1U) * 8U + 1U];
const uint32_t a2 = ubBuf[(b + 2U) * 8U], c2 = ubBuf[(b + 2U) * 8U + 1U];
const uint32_t a3 = ubBuf[(b + 3U) * 8U], c3 = ubBuf[(b + 3U) * 8U + 1U];
diff |= (a0 ^ t0) | (c0 ^ t1) | (a1 ^ t0) | (c1 ^ t1) |
(a2 ^ t0) | (c2 ^ t1) | (a3 ^ t0) | (c3 ^ t1);
}
for (; b < nPeers; ++b) {
diff |= (ubBuf[b * 8U] ^ t0) | (ubBuf[b * 8U + 1U] ^ t1);
}
if (diff == 0U) break;
SyncSToMTE2();
}
ubBuf[0] = g0; ubBuf[1] = g1; ubBuf[2] = 0U; ubBuf[3] = 0U;
ubBuf[4] = 0U; ubBuf[5] = 0U; ubBuf[6] = 0U; ubBuf[7] = 0U;
SyncSToMTE3();
copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(wsPhaseGm + blocks * 8U),
reinterpret_cast<__ubuf__ void*>(ubBuf), 0, 1, 1, 0, 0);
}
MML_SAN_FUSE_END();
MML_SAN_BARRIER(blocks);
pipe_barrier(PIPE_ALL);
}
__aicore__ inline bool SoftFanInCore0(
__gm__ uint32_t* wsFlagGm, __gm__ uint32_t* clearBaseGm, uint32_t clearSlots,
__ubuf__ uint32_t* ubBuf, uint32_t blk, uint32_t blocks, uint64_t tokLo, uint64_t tokHi)
{
pipe_barrier(PIPE_ALL);
if (blocks <= 1U) return (blk == 0U);
const uint32_t t0 = static_cast<uint32_t>(tokLo);
const uint32_t t1 = static_cast<uint32_t>(tokLo >> 32);
(void)tokHi;
MML_SAN_FUSE_START();
if (blk != 0U) {
ubBuf[0] = t0; ubBuf[1] = t1; ubBuf[2] = 0U; ubBuf[3] = 0U;
ubBuf[4] = 0U; ubBuf[5] = 0U; ubBuf[6] = 0U; ubBuf[7] = 0U;
SyncSToMTE3();
copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(wsFlagGm + blk * 8U),
reinterpret_cast<__ubuf__ void*>(ubBuf), 0, 1, 1, 0, 0);
MML_SAN_FUSE_END();
MML_SAN_BARRIER(blocks);
set_vector_mask(~uint64_t(0), ~uint64_t(0));
pipe_barrier(PIPE_ALL);
return false;
}
const uint32_t nPeers = blocks - 1U;
while (true) {
copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(ubBuf),
const_cast<__gm__ void*>(reinterpret_cast<const __gm__ void*>(wsFlagGm + 8U)),
0, 1, static_cast<uint16_t>(nPeers), 0, 0);
SyncMTE2ToS();
uint32_t diff = 0U;
uint32_t b = 0U;
for (; b + 4U <= nPeers; b += 4U) {
const uint32_t a0 = ubBuf[(b + 0U) * 8U], c0 = ubBuf[(b + 0U) * 8U + 1U];
const uint32_t a1 = ubBuf[(b + 1U) * 8U], c1 = ubBuf[(b + 1U) * 8U + 1U];
const uint32_t a2 = ubBuf[(b + 2U) * 8U], c2 = ubBuf[(b + 2U) * 8U + 1U];
const uint32_t a3 = ubBuf[(b + 3U) * 8U], c3 = ubBuf[(b + 3U) * 8U + 1U];
diff |= (a0 ^ t0) | (c0 ^ t1) | (a1 ^ t0) | (c1 ^ t1) |
(a2 ^ t0) | (c2 ^ t1) | (a3 ^ t0) | (c3 ^ t1);
}
for (; b < nPeers; ++b) {
diff |= (ubBuf[b * 8U] ^ t0) | (ubBuf[b * 8U + 1U] ^ t1);
}
if (diff == 0U) break;
SyncSToMTE2();
}
SyncSToV();
const uint32_t clearIntsAl = AlignUpU32(clearSlots * 8U, 64U);
set_mask_norm();
set_vector_mask(0, ~uint64_t(0));
vector_dup(reinterpret_cast<__ubuf__ int32_t*>(ubBuf), 0, static_cast<uint8_t>(clearIntsAl >> 6), 1, 1, 8, 8);
SyncVToMTE3();
copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(clearBaseGm),
reinterpret_cast<__ubuf__ void*>(ubBuf), 0, 1, static_cast<uint16_t>(clearSlots), 0, 0);
MML_SAN_FUSE_END();
MML_SAN_BARRIER(blocks);
return true;
}
__aicore__ inline void KahanAdd(float& sum, float& corr, float val)
{
const float adjusted = val - corr;
const float next = sum + adjusted;
corr = (next - sum) - adjusted;
sum = next;
}
__aicore__ inline float Bf16BitsToF32(uint16_t h)
{
union { uint32_t u; float f; } v;
v.u = static_cast<uint32_t>(h) << 16;
return v.f;
}
__aicore__ inline uint16_t F32ToBf16BitsRne(float x)
{
union { float f; uint32_t u; } v;
v.f = x;
const uint32_t u = v.u;
if ((u & 0x7FFFFFFFU) > 0x7F800000U) {
return static_cast<uint16_t>((u >> 16) | 0x0040U);
}
const uint32_t lsb = (u >> 16) & 1U;
return static_cast<uint16_t>((u + 0x7FFFU + lsb) >> 16);
}
__aicore__ inline float F16BitsToF32(uint16_t h)
{
const uint32_t sign = static_cast<uint32_t>(h & 0x8000U) << 16;
const uint32_t exp  = (h >> 10) & 0x1FU;
uint32_t mant = h & 0x03FFU;
uint32_t out;
if (exp == 0U) {
if (mant == 0U) {
out = sign;
} else {
uint32_t e = 113U;
while ((mant & 0x0400U) == 0U) {
mant <<= 1;
--e;
}
mant &= 0x03FFU;
out = sign | (e << 23) | (mant << 13);
}
} else if (exp == 31U) {
out = sign | 0x7F800000U | (mant << 13);
} else {
out = sign | ((exp + 112U) << 23) | (mant << 13);
}
union { uint32_t u; float f; } v;
v.u = out;
return v.f;
}
__aicore__ inline uint16_t F32ToF16BitsRne(float x)
{
union { float f; uint32_t u; } v;
v.f = x;
const uint32_t u = v.u;
const uint16_t sign = static_cast<uint16_t>((u >> 16) & 0x8000U);
const uint32_t absU = u & 0x7FFFFFFFU;
if (absU > 0x7F800000U) {
return static_cast<uint16_t>(sign | 0x7E00U);
}
if (absU >= 0x477FF000U) {
return static_cast<uint16_t>(sign | 0x7C00U);
}
if (absU < 0x38800000U) {
if (absU < 0x33000000U) return sign;
const uint32_t exp = absU >> 23;
const uint32_t mant = (absU & 0x007FFFFFU) | 0x00800000U;
const uint32_t shift = 126U - exp;
const uint32_t halfBit = 1U << (shift - 1U);
const uint32_t mask = (1U << shift) - 1U;
const uint32_t rem = mant & mask;
uint32_t q = mant >> shift;
if (rem > halfBit || (rem == halfBit && (q & 1U))) ++q;
return static_cast<uint16_t>(sign | q);
}
const uint32_t exp = ((absU >> 23) - 112U) << 10;
const uint32_t mant = (absU >> 13) & 0x03FFU;
const uint32_t rem = absU & 0x1FFFU;
uint32_t h = exp | mant;
if (rem > 0x1000U || (rem == 0x1000U && (h & 1U))) ++h;
return static_cast<uint16_t>(sign | h);
}
template <typename T>
__aicore__ inline float LoadScalarX(const __gm__ T* base, int64_t idx)
{
if constexpr (std::is_same<T, float>::value) {
return base[idx];
} else if constexpr (std::is_same<T, half>::value) {
return static_cast<float>(base[idx]);
} else {
const auto* u16 = reinterpret_cast<const __gm__ uint16_t*>(base);
return Bf16BitsToF32(u16[idx]);
}
}
template <typename T>
__aicore__ inline void StoreScalarYUb(__ubuf__ T* dst, uint32_t idx, float val)
{
if constexpr (std::is_same<T, float>::value) {
dst[idx] = val;
} else if constexpr (std::is_same<T, half>::value) {
dst[idx] = static_cast<half>(val);
} else {
reinterpret_cast<__ubuf__ uint16_t*>(dst)[idx] = F32ToBf16BitsRne(val);
}
}
__aicore__ inline void PreloadGmPtr(const __gm__ void* ptr)
{
dc_preload(reinterpret_cast<__gm__ uint64_t*>(const_cast<__gm__ void*>(ptr)), static_cast<int64_t>(0));
}
__aicore__ inline void PreloadGmBounded(const __gm__ void* ptr, uint32_t bytes)
{
if (bytes == 0U) return;
const auto* base = reinterpret_cast<const __gm__ uint8_t*>(ptr);
for (uint32_t off = 0U; off < bytes; off += 64U) {
PreloadGmPtr(base + off);
}
}
template <typename T>
__aicore__ inline void RawLoad1D(__ubuf__ T* dst, const __gm__ T* src, uint32_t bytes)
{
if (bytes == 0U) return;
const uint64_t mask = reinterpret_cast<uint64_t>(dst) | reinterpret_cast<uint64_t>(src) | bytes;
if ((mask & 31ULL) == 0ULL && (bytes >> 5) <= 65535U) {
copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(dst),
const_cast<__gm__ void*>(reinterpret_cast<const __gm__ void*>(src)),
0, 1, static_cast<uint16_t>(bytes >> 5), 0, 0);
} else if constexpr (sizeof(T) == 2) {
copy_gm_to_ubuf_align_b16(reinterpret_cast<__ubuf__ uint16_t*>(dst),
const_cast<__gm__ uint16_t*>(reinterpret_cast<const __gm__ uint16_t*>(src)),
0, 1, bytes, 0, 0, 0, 0);
} else {
copy_gm_to_ubuf_align_b32(reinterpret_cast<__ubuf__ uint32_t*>(dst),
const_cast<__gm__ uint32_t*>(reinterpret_cast<const __gm__ uint32_t*>(src)),
0, 1, bytes, 0, 0, 0, 0);
}
}
template <typename T>
__aicore__ inline void RawStore1D(__gm__ T* dst, __ubuf__ T* src, uint32_t bytes)
{
if (bytes == 0U) return;
const uint64_t mask = reinterpret_cast<uint64_t>(dst) | reinterpret_cast<uint64_t>(src) | bytes;
if ((mask & 31ULL) == 0ULL && (bytes >> 5) <= 65535U) {
copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(dst), reinterpret_cast<__ubuf__ void*>(src),
0, 1, static_cast<uint16_t>(bytes >> 5), 0, 0);
} else if constexpr (sizeof(T) == 2) {
copy_ubuf_to_gm_align_b16(reinterpret_cast<__gm__ uint16_t*>(dst),
reinterpret_cast<__ubuf__ uint16_t*>(src),
0, 1, bytes, 0, 0, 0, 0);
} else {
copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ uint32_t*>(dst),
reinterpret_cast<__ubuf__ uint32_t*>(src),
0, 1, bytes, 0, 0, 0, 0);
}
}
template <typename T>
__aicore__ inline void SoftFanInSumAndStoreY(
__gm__ uint32_t* wsFlagGm, __gm__ T* yGm,
__ubuf__ uint32_t* ubBuf, __ubuf__ uint32_t* clearUb, __ubuf__ T* yOutUb,
uint32_t blk, uint32_t blocks, uint64_t tokLo,
float blkSum, uint32_t reduction, float invN)
{
pipe_barrier(PIPE_ALL);
if (blocks <= 1U) {
if (blk == 0U) {
float totalSum = (reduction == 1U) ? (blkSum * invN) : blkSum;
StoreScalarYUb<T>(yOutUb, 0U, totalSum);
SyncSToMTE3();
RawStore1D<T>(yGm, yOutUb, static_cast<uint32_t>(sizeof(T)));
set_vector_mask(~uint64_t(0), ~uint64_t(0));
pipe_barrier(PIPE_ALL);
}
return;
}
const uint32_t t0 = static_cast<uint32_t>(tokLo);
const uint32_t t1 = static_cast<uint32_t>(tokLo >> 32);
MML_SAN_FUSE_START();
if (blk != 0U) {
union { float f; uint32_t u; } fv;
fv.f = blkSum;
ubBuf[0] = t0; ubBuf[1] = t1; ubBuf[2] = fv.u; ubBuf[3] = 0U;
ubBuf[4] = 0U; ubBuf[5] = 0U; ubBuf[6] = 0U;   ubBuf[7] = 0U;
SyncSToMTE3();
copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(wsFlagGm + blk * 8U),
reinterpret_cast<__ubuf__ void*>(ubBuf), 0, 1, 1, 0, 0);
MML_SAN_FUSE_END();
MML_SAN_BARRIER(blocks);
set_vector_mask(~uint64_t(0), ~uint64_t(0));
pipe_barrier(PIPE_ALL);
return;
}
const uint32_t nPeers = blocks - 1U;
const uint32_t clearIntsAl = AlignUpU32(blocks * 8U, 64U);
set_mask_norm();
set_vector_mask(0, ~uint64_t(0));
vector_dup(reinterpret_cast<__ubuf__ int32_t*>(clearUb), 0, static_cast<uint8_t>(clearIntsAl >> 6), 1, 1, 8, 8);
while (true) {
copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(ubBuf),
const_cast<__gm__ void*>(reinterpret_cast<const __gm__ void*>(wsFlagGm + 8U)),
0, 1, static_cast<uint16_t>(nPeers), 0, 0);
SyncMTE2ToS();
uint32_t diff = 0U;
uint32_t b = 0U;
for (; b + 4U <= nPeers; b += 4U) {
const uint32_t a0 = ubBuf[(b + 0U) * 8U], c0 = ubBuf[(b + 0U) * 8U + 1U];
const uint32_t a1 = ubBuf[(b + 1U) * 8U], c1 = ubBuf[(b + 1U) * 8U + 1U];
const uint32_t a2 = ubBuf[(b + 2U) * 8U], c2 = ubBuf[(b + 2U) * 8U + 1U];
const uint32_t a3 = ubBuf[(b + 3U) * 8U], c3 = ubBuf[(b + 3U) * 8U + 1U];
diff |= (a0 ^ t0) | (c0 ^ t1) | (a1 ^ t0) | (c1 ^ t1) |
(a2 ^ t0) | (c2 ^ t1) | (a3 ^ t0) | (c3 ^ t1);
}
for (; b < nPeers; ++b) {
diff |= (ubBuf[b * 8U] ^ t0) | (ubBuf[b * 8U + 1U] ^ t1);
}
if (diff == 0U) break;
SyncSToMTE2();
}
MML_SAN_FUSE_END();
MML_SAN_BARRIER(blocks);
SyncVToMTE3();
copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(wsFlagGm),
reinterpret_cast<__ubuf__ void*>(clearUb), 0, 1, static_cast<uint16_t>(blocks), 0, 0);
float totalSum = blkSum, totalCorr = 0.0f;
for (uint32_t b = 0U; b < nPeers; ++b) {
union { uint32_t u; float f; } fv;
fv.u = ubBuf[b * 8U + 2U];
KahanAdd(totalSum, totalCorr, fv.f);
}
if (reduction == 1U) totalSum *= invN;
StoreScalarYUb<T>(yOutUb, 0U, totalSum);
SyncSToMTE3();
RawStore1D<T>(yGm, yOutUb, static_cast<uint32_t>(sizeof(T)));
set_vector_mask(~uint64_t(0), ~uint64_t(0));
pipe_barrier(PIPE_ALL);
}
template <typename T>
__aicore__ inline void RawLoad2D(__ubuf__ T* dst, const __gm__ T* src, uint16_t nBurst,
uint32_t lenBytes, uint32_t ubGapBlks)
{
if (nBurst == 0U || lenBytes == 0U) return;
if (ubGapBlks == 0U && ((lenBytes & 31U) == 0U)) {
const uint64_t total = static_cast<uint64_t>(nBurst) * lenBytes;
if (total <= 0xFFFFFFFFULL) {
RawLoad1D<T>(dst, src, static_cast<uint32_t>(total));
return;
}
}
const uint64_t mask = reinterpret_cast<uint64_t>(dst) | reinterpret_cast<uint64_t>(src) | lenBytes;
if ((mask & 31ULL) == 0ULL && (lenBytes >> 5) <= 65535U && ubGapBlks <= 65535U) {
copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(dst),
const_cast<__gm__ void*>(reinterpret_cast<const __gm__ void*>(src)),
0, nBurst, static_cast<uint16_t>(lenBytes >> 5), 0, static_cast<uint16_t>(ubGapBlks));
return;
}
if constexpr (sizeof(T) == 2) {
copy_gm_to_ubuf_align_b16(reinterpret_cast<__ubuf__ uint16_t*>(dst),
const_cast<__gm__ uint16_t*>(reinterpret_cast<const __gm__ uint16_t*>(src)),
0, nBurst, lenBytes, 0, 0, 0, ubGapBlks);
} else {
copy_gm_to_ubuf_align_b32(reinterpret_cast<__ubuf__ uint32_t*>(dst),
const_cast<__gm__ uint32_t*>(reinterpret_cast<const __gm__ uint32_t*>(src)),
0, nBurst, lenBytes, 0, 0, 0, ubGapBlks);
}
}
template <typename T>
__aicore__ inline void RawStore2D(__gm__ T* dst, __ubuf__ T* src, uint16_t nBurst,
uint32_t lenBytes, uint32_t ubGapBlks)
{
if (nBurst == 0U || lenBytes == 0U) return;
if (ubGapBlks == 0U && ((lenBytes & 31U) == 0U)) {
const uint64_t total = static_cast<uint64_t>(nBurst) * lenBytes;
if (total <= 0xFFFFFFFFULL) {
RawStore1D<T>(dst, src, static_cast<uint32_t>(total));
return;
}
}
const uint64_t mask = reinterpret_cast<uint64_t>(dst) | reinterpret_cast<uint64_t>(src) | lenBytes;
if ((mask & 31ULL) == 0ULL && (lenBytes >> 5) <= 65535U && ubGapBlks <= 65535U) {
copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(dst), reinterpret_cast<__ubuf__ void*>(src),
0, nBurst, static_cast<uint16_t>(lenBytes >> 5), static_cast<uint16_t>(ubGapBlks), 0);
return;
}
if constexpr (sizeof(T) == 2) {
copy_ubuf_to_gm_align_b16(reinterpret_cast<__gm__ uint16_t*>(dst),
reinterpret_cast<__ubuf__ uint16_t*>(src),
0, nBurst, lenBytes, 0, 0, ubGapBlks, 0);
} else {
copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ uint32_t*>(dst),
reinterpret_cast<__ubuf__ uint32_t*>(src),
0, nBurst, lenBytes, 0, 0, ubGapBlks, 0);
}
}
__aicore__ inline void VecDupF32(__ubuf__ float* dst, float val, uint32_t nAl)
{
set_mask_norm();
set_vector_mask(0, ~uint64_t(0));
uint32_t off = 0U;
uint32_t reps = nAl >> 6;
while (reps > 0U) {
const uint32_t r = reps > 255U ? 255U : reps;
vector_dup(dst + off, val, static_cast<uint8_t>(r), 1, 1, 8, 8);
off += r << 6;
reps -= r;
}
}
__aicore__ inline void VecDupI32(__ubuf__ int32_t* dst, int32_t val, uint32_t nAl)
{
set_mask_norm();
set_vector_mask(0, ~uint64_t(0));
uint32_t off = 0U;
uint32_t reps = nAl >> 6;
while (reps > 0U) {
const uint32_t r = reps > 255U ? 255U : reps;
vector_dup(dst + off, val, static_cast<uint8_t>(r), 1, 1, 8, 8);
off += r << 6;
reps -= r;
}
}
template <typename T>
__aicore__ inline void VecConvToF32(__ubuf__ float* dst, __ubuf__ T* src, uint32_t nAl)
{
if constexpr (std::is_same<T, float>::value) {
return;
} else {
set_mask_norm();
set_vector_mask(0, ~uint64_t(0));
uint32_t off = 0U;
uint32_t reps = nAl >> 6;
while (reps > 0U) {
const uint32_t r = reps > 255U ? 255U : reps;
if constexpr (std::is_same<T, half>::value) {
vconv_f162f32(dst + off, src + off, static_cast<uint8_t>(r), 1, 1, 8, 4);
} else {
vconv_bf162f32(dst + off, src + off, static_cast<uint8_t>(r), 1, 1, 8, 4);
}
off += r << 6;
reps -= r;
}
}
}
__aicore__ inline void VecAddsF32(__ubuf__ float* dst, __ubuf__ float* src, float sc, uint32_t nAl)
{
set_mask_norm();
set_vector_mask(0, ~uint64_t(0));
uint32_t off = 0U;
uint32_t reps = nAl >> 6;
while (reps > 0U) {
const uint32_t r = reps > 255U ? 255U : reps;
vadds(dst + off, src + off, sc, static_cast<uint8_t>(r), 1, 1, 8, 8);
off += r << 6;
reps -= r;
}
}
__aicore__ inline void VecBuildMaskAndMulAcc(
__ubuf__ float* acc0, __ubuf__ float* acc1, __ubuf__ float* maskUb,
__ubuf__ int32_t* countsSlice, uint32_t len, uint32_t lenAl)
{
const uint8_t reps = static_cast<uint8_t>(lenAl >> 6);
set_mask_norm();
set_vector_mask(0, ~uint64_t(0));
vadd(acc0, acc0, acc1, reps, 1, 1, 1, 8, 8, 8);
vconv_s322f32(maskUb, countsSlice, reps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vmins(maskUb, maskUb, 1.0f, reps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vmuls(maskUb, maskUb, -1.0f, reps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vadds(maskUb, maskUb, 1.0f, reps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
if (len < lenAl) {
const uint32_t blkStart = (len >> 6) << 6;
const uint32_t inBlk = len - blkStart;
if (inBlk > 0U) {
set_vector_mask(0, (~uint64_t(0)) << inBlk);
vector_dup(maskUb + blkStart, 0.0f, 1, 1, 1, 8, 8);
}
const uint32_t remStart = inBlk > 0U ? (blkStart + 64U) : len;
if (remStart < lenAl) {
set_vector_mask(0, ~uint64_t(0));
vector_dup(maskUb + remStart, 0.0f, static_cast<uint8_t>((lenAl - remStart) >> 6), 1, 1, 8, 8);
}
pipe_barrier(PIPE_V);
set_vector_mask(0, ~uint64_t(0));
}
vmul(acc0, acc0, maskUb, reps, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
}
__aicore__ inline float VecReduceSumStripe(__ubuf__ float* workUb, __ubuf__ float* srcUb, uint32_t lenAl)
{
const uint32_t reps = lenAl >> 6;
set_mask_norm();
set_vector_mask(0, ~uint64_t(0));
vcadd(workUb, srcUb, static_cast<uint8_t>(reps), 1, 1, 8, 0);
if (reps > 1U) {
pipe_barrier(PIPE_V);
const uint64_t m = (reps >= 64U) ? ~uint64_t(0) : ((uint64_t(1) << reps) - 1ULL);
set_vector_mask(0, m);
vcadd(workUb, workUb, 1, 1, 1, 8, 0);
}
SyncVToS();
return workUb[0];
}
template <bool UnitWeight>
__aicore__ inline void VecAccumulate4WayStack(
__ubuf__ float* plusUb, __ubuf__ float* acc0, __ubuf__ float* acc1,
__ubuf__ float* t0, __ubuf__ float* t1, __ubuf__ float* t2, __ubuf__ float* t3,
const float* negScores, const float* weights,
uint32_t nTgt, uint32_t lenAl)
{
const uint8_t reps = static_cast<uint8_t>(lenAl >> 6);
set_mask_norm();
set_vector_mask(0, ~uint64_t(0));
uint32_t i = 0U;
for (; i + 4U <= nTgt; i += 4U) {
float s0 = negScores[i + 0U];
float s1 = negScores[i + 1U];
float s2 = negScores[i + 2U];
float s3 = negScores[i + 3U];
vadds(t0, plusUb, s0, reps, 1, 1, 8, 8);
vadds(t1, plusUb, s1, reps, 1, 1, 8, 8);
vadds(t2, plusUb, s2, reps, 1, 1, 8, 8);
vadds(t3, plusUb, s3, reps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vrelu(t0, t0, reps, 1, 1, 8, 8);
vrelu(t1, t1, reps, 1, 1, 8, 8);
vrelu(t2, t2, reps, 1, 1, 8, 8);
vrelu(t3, t3, reps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
if constexpr (!UnitWeight) {
float w0 = weights[i + 0U];
float w1 = weights[i + 1U];
float w2 = weights[i + 2U];
float w3 = weights[i + 3U];
if ((w0 != 1.0f) | (w1 != 1.0f) | (w2 != 1.0f) | (w3 != 1.0f)) {
if (w0 != 1.0f) vmuls(t0, t0, w0, reps, 1, 1, 8, 8);
if (w1 != 1.0f) vmuls(t1, t1, w1, reps, 1, 1, 8, 8);
if (w2 != 1.0f) vmuls(t2, t2, w2, reps, 1, 1, 8, 8);
if (w3 != 1.0f) vmuls(t3, t3, w3, reps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
}
}
vadd(t0, t0, t1, reps, 1, 1, 1, 8, 8, 8);
vadd(t2, t2, t3, reps, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
vadd(acc0, acc0, t0, reps, 1, 1, 1, 8, 8, 8);
vadd(acc1, acc1, t2, reps, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
}
if (i + 2U <= nTgt) {
float s0 = negScores[i + 0U];
float s1 = negScores[i + 1U];
vadds(t0, plusUb, s0, reps, 1, 1, 8, 8);
vadds(t1, plusUb, s1, reps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vrelu(t0, t0, reps, 1, 1, 8, 8);
vrelu(t1, t1, reps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
if constexpr (!UnitWeight) {
float w0 = weights[i + 0U];
float w1 = weights[i + 1U];
if ((w0 != 1.0f) | (w1 != 1.0f)) {
if (w0 != 1.0f) vmuls(t0, t0, w0, reps, 1, 1, 8, 8);
if (w1 != 1.0f) vmuls(t1, t1, w1, reps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
}
}
vadd(acc0, acc0, t0, reps, 1, 1, 1, 8, 8, 8);
vadd(acc1, acc1, t1, reps, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
i += 2U;
}
if (i < nTgt) {
float s0 = negScores[i];
vadds(t0, plusUb, s0, reps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vrelu(t0, t0, reps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
if constexpr (!UnitWeight) {
float w0 = weights[i];
if (w0 != 1.0f) {
vmuls(t0, t0, w0, reps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
}
}
vadd(acc0, acc0, t0, reps, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
}
}
struct UbScanRes {
uint32_t validCount;
uint32_t uniqueCount;
bool hasDup;
bool overflow;
};
__aicore__ inline void ZeroU16Fast(uint16_t* dst, uint32_t count)
{
const uint64_t z = 0ULL;
uint32_t i = 0U;
for (; i + 4U <= count; i += 4U) {
__builtin_memcpy(dst + i, &z, 8U);
}
for (; i < count; ++i) dst[i] = 0U;
}
__aicore__ inline UbScanRes ScanTargetsToUbCounts(
const __gm__ int32_t* tRowGm, int64_t K, uint32_t C32,
__ubuf__ int32_t* countsUb, uint16_t* stackLbl, __ubuf__ int32_t* tTileUb,
uint16_t* persistentCnt = nullptr, bool* persistZeroed = nullptr)
{
UbScanRes res{0U, 0U, false, false};
if (K <= 0) return res;
const uint32_t fastLen = static_cast<uint32_t>(MinI64(K, 64));
PreloadGmBounded(tRowGm, fastLen * 4U);
bool earlyStop = false;
for (uint32_t p = 0U; p < fastLen; ++p) {
const int32_t lbl = tRowGm[p];
if (lbl < 0) { earlyStop = true; break; }
const uint32_t uLbl = static_cast<uint32_t>(lbl);
if (uLbl < C32) {
++res.validCount;
const int32_t prev = countsUb[uLbl];
if (prev == 0) {
if (res.uniqueCount < MML_TGT_BATCH) stackLbl[res.uniqueCount] = static_cast<uint16_t>(uLbl);
else res.overflow = true;
++res.uniqueCount;
} else {
res.hasDup = true;
}
countsUb[uLbl] = prev + 1;
}
}
if (!earlyStop && K > 64 && tRowGm[64] >= 0) {
if (C32 <= 8192U && K <= 65535 && persistentCnt != nullptr) {
uint16_t* localCnt = persistentCnt;
if (persistZeroed != nullptr && !(*persistZeroed)) {
ZeroU16Fast(localCnt, C32 + 1U);
*persistZeroed = true;
}
uint16_t extraTouched[640];
uint32_t nExtra = 0U;
for (uint32_t i = 0U; i < res.uniqueCount; ++i) {
const uint32_t u = static_cast<uint32_t>(stackLbl[i]);
localCnt[u] = static_cast<uint16_t>(countsUb[u]);
}
const uint32_t k32 = static_cast<uint32_t>(K);
bool stop = false;
const uint32_t midCap = MinU32(k32, 640U);
uint32_t p = 64U;
PreloadGmBounded(tRowGm + 64U, MinU32((midCap - 64U) * 4U, 256U));
for (; p < midCap; ++p) {
if (((p & 15U) == 0U) && (p + 64U < midCap)) PreloadGmPtr(tRowGm + p + 64U);
const int32_t lbl = tRowGm[p];
if (lbl < 0) { stop = true; break; }
const uint32_t uLbl = static_cast<uint32_t>(lbl);
if (uLbl < C32) {
++res.validCount;
const uint16_t prev = localCnt[uLbl];
if (prev == 0U) {
if (res.uniqueCount < MML_TGT_BATCH) {
stackLbl[res.uniqueCount] = static_cast<uint16_t>(uLbl);
} else {
res.overflow = true;
extraTouched[nExtra++] = static_cast<uint16_t>(uLbl);
}
++res.uniqueCount;
} else {
res.hasDup = true;
}
const uint16_t nextCnt = static_cast<uint16_t>(prev + 1U);
localCnt[uLbl] = nextCnt;
countsUb[uLbl] = static_cast<int32_t>(nextCnt);
}
}
if (!stop && p < k32) {
PreloadGmBounded(tRowGm + p, MinU32((k32 - p) * 4U, 256U));
if (!res.overflow) {
for (; p < k32 && !res.overflow; ++p) {
if (((p & 15U) == 0U) && (p + 64U < k32)) PreloadGmPtr(tRowGm + p + 64U);
const int32_t lbl = tRowGm[p];
if (lbl < 0) { stop = true; break; }
const uint32_t uLbl = static_cast<uint32_t>(lbl);
if (uLbl < C32) {
++res.validCount;
const uint16_t prev = localCnt[uLbl];
if (prev == 0U) {
if (res.uniqueCount < MML_TGT_BATCH) stackLbl[res.uniqueCount] = static_cast<uint16_t>(uLbl);
else res.overflow = true;
++res.uniqueCount;
} else {
res.hasDup = true;
}
localCnt[uLbl] = static_cast<uint16_t>(prev + 1U);
}
}
}
if (!stop && res.overflow) {
for (; p + 8U <= k32; p += 8U) {
if (((p & 15U) == 0U) && (p + 64U < k32)) PreloadGmPtr(tRowGm + p + 64U);
const int32_t l0 = tRowGm[p + 0U];
const int32_t l1 = tRowGm[p + 1U];
const int32_t l2 = tRowGm[p + 2U];
const int32_t l3 = tRowGm[p + 3U];
const int32_t l4 = tRowGm[p + 4U];
const int32_t l5 = tRowGm[p + 5U];
const int32_t l6 = tRowGm[p + 6U];
const int32_t l7 = tRowGm[p + 7U];
if ((l0 | l1 | l2 | l3 | l4 | l5 | l6 | l7) < 0) break;
const uint32_t u0 = (static_cast<uint32_t>(l0) < C32) ? static_cast<uint32_t>(l0) : C32;
const uint32_t u1 = (static_cast<uint32_t>(l1) < C32) ? static_cast<uint32_t>(l1) : C32;
const uint32_t u2 = (static_cast<uint32_t>(l2) < C32) ? static_cast<uint32_t>(l2) : C32;
const uint32_t u3 = (static_cast<uint32_t>(l3) < C32) ? static_cast<uint32_t>(l3) : C32;
const uint32_t u4 = (static_cast<uint32_t>(l4) < C32) ? static_cast<uint32_t>(l4) : C32;
const uint32_t u5 = (static_cast<uint32_t>(l5) < C32) ? static_cast<uint32_t>(l5) : C32;
const uint32_t u6 = (static_cast<uint32_t>(l6) < C32) ? static_cast<uint32_t>(l6) : C32;
const uint32_t u7 = (static_cast<uint32_t>(l7) < C32) ? static_cast<uint32_t>(l7) : C32;
localCnt[u0] += 1U; localCnt[u1] += 1U; localCnt[u2] += 1U; localCnt[u3] += 1U;
localCnt[u4] += 1U; localCnt[u5] += 1U; localCnt[u6] += 1U; localCnt[u7] += 1U;
}
for (; p < k32; ++p) {
const int32_t lbl = tRowGm[p];
if (lbl < 0) { stop = true; break; }
const uint32_t uLbl = static_cast<uint32_t>(lbl);
if (uLbl < C32) localCnt[uLbl] += 1U;
}
}
uint32_t uniq = 0U;
uint32_t j = 0U;
const uint64_t zero64 = 0ULL;
for (; j + 4U <= C32; j += 4U) {
uint64_t pack;
__builtin_memcpy(&pack, localCnt + j, 8U);
if (pack != 0ULL) {
__builtin_memcpy(localCnt + j, &zero64, 8U);
const uint32_t c0 = static_cast<uint32_t>(pack & 0xFFFFULL);
const uint32_t c1 = static_cast<uint32_t>((pack >> 16) & 0xFFFFULL);
const uint32_t c2 = static_cast<uint32_t>((pack >> 32) & 0xFFFFULL);
const uint32_t c3 = static_cast<uint32_t>(pack >> 48);
countsUb[j + 0U] = static_cast<int32_t>(c0);
countsUb[j + 1U] = static_cast<int32_t>(c1);
countsUb[j + 2U] = static_cast<int32_t>(c2);
countsUb[j + 3U] = static_cast<int32_t>(c3);
uniq += (c0 != 0U) + (c1 != 0U) + (c2 != 0U) + (c3 != 0U);
}
}
for (; j < C32; ++j) {
const uint32_t c0 = localCnt[j];
if (c0 != 0U) {
localCnt[j] = 0U;
countsUb[j] = static_cast<int32_t>(c0);
++uniq;
}
}
localCnt[C32] = 0U;
res.uniqueCount = uniq;
if (uniq > 0U) res.validCount = uniq;
} else {
const uint32_t nStack = MinU32(res.uniqueCount, MML_TGT_BATCH);
for (uint32_t i = 0U; i < nStack; ++i) localCnt[stackLbl[i]] = 0U;
for (uint32_t i = 0U; i < nExtra; ++i) localCnt[extraTouched[i]] = 0U;
}
} else {
const uint32_t midLen = static_cast<uint32_t>(MinI64(K, 16384));
PreloadGmBounded(tRowGm + 64, MinU32((midLen - 64U) * 4U, 256U));
for (uint32_t p = 64U; p < midLen; ++p) {
if (((p & 15U) == 0U) && (p + 64U < midLen)) PreloadGmPtr(tRowGm + p + 64U);
const int32_t lbl = tRowGm[p];
if (lbl < 0) { earlyStop = true; break; }
const uint32_t uLbl = static_cast<uint32_t>(lbl);
if (uLbl < C32) {
++res.validCount;
const int32_t prev = countsUb[uLbl];
if (prev == 0) {
if (res.uniqueCount < MML_TGT_BATCH) stackLbl[res.uniqueCount] = static_cast<uint16_t>(uLbl);
else res.overflow = true;
++res.uniqueCount;
} else {
res.hasDup = true;
}
countsUb[uLbl] = prev + 1;
}
}
if (!earlyStop && K > 16384) {
for (int64_t p = 16384; p < K; p += MML_TGT_TILE) {
const uint32_t sz = static_cast<uint32_t>(MinI64(MML_TGT_TILE, K - p));
RawLoad1D<int32_t>(tTileUb, tRowGm + p, sz * 4U);
SyncMTE2ToS();
bool stop = false;
for (uint32_t i = 0U; i < sz; ++i) {
const int32_t lbl = tTileUb[i];
if (lbl < 0) { stop = true; break; }
const uint32_t uLbl = static_cast<uint32_t>(lbl);
if (uLbl < C32) {
++res.validCount;
const int32_t prev = countsUb[uLbl];
if (prev == 0) {
if (res.uniqueCount < MML_TGT_BATCH) stackLbl[res.uniqueCount] = static_cast<uint16_t>(uLbl);
else res.overflow = true;
++res.uniqueCount;
} else {
res.hasDup = true;
}
countsUb[uLbl] = prev + 1;
}
}
SyncSToMTE2();
if (stop) break;
}
}
}
}
if (res.validCount > 0U) SyncSToV();
return res;
}
static __attribute__((noinline)) __aicore__ UbScanRes ScanTargetsDenseSingleRow(
const __gm__ int32_t* tRowGm, int64_t K, uint32_t C32,
__ubuf__ int32_t* countsUb, uint16_t* stackLbl, __ubuf__ int32_t* tTileUb)
{
alignas(8) uint16_t localCnt[8193];
bool z = false;
return ScanTargetsToUbCounts(tRowGm, K, C32, countsUb, stackLbl, tTileUb, localCnt, &z);
}
__aicore__ inline void StoreCountsSeamSafe(
__gm__ int32_t* cGm, __ubuf__ int32_t* ubSrc, int64_t gmStart, uint32_t count,
bool needSeam, __gm__ int32_t* seamSlotGm, __ubuf__ int32_t* seamTmpUb, uint32_t ubLead = 0U)
{
if (count == 0U) {
if (needSeam) {
seamTmpUb[7] = 0;
seamTmpUb[15] = 0;
SyncSToMTE3();
RawStore1D<int32_t>(seamSlotGm, seamTmpUb, 64U);
SyncMTE3ToS();
}
return;
}
if (!needSeam) {
SyncSToMTE3();
RawStore1D<int32_t>(cGm + gmStart, ubSrc, count * 4U);
SyncMTE3ToS();
return;
}
const int64_t gmEnd = gmStart + static_cast<int64_t>(count);
const int64_t alStart = AlignUpI64(gmStart, 8);
const int64_t alEnd = gmEnd & ~7LL;
uint32_t headCnt = 0U;
uint32_t tailCnt = 0U;
if (alStart < alEnd) {
headCnt = static_cast<uint32_t>(alStart - gmStart);
tailCnt = static_cast<uint32_t>(gmEnd - alEnd);
for (uint32_t i = 0U; i < headCnt; ++i) seamTmpUb[i] = ubSrc[ubLead + i];
const uint32_t tailOff = ubLead + static_cast<uint32_t>(alEnd - gmStart);
for (uint32_t i = 0U; i < tailCnt; ++i) seamTmpUb[8U + i] = ubSrc[tailOff + i];
seamTmpUb[7] = static_cast<int32_t>(headCnt);
seamTmpUb[15] = static_cast<int32_t>(tailCnt);
const uint32_t intLen = static_cast<uint32_t>(alEnd - alStart);
const uint32_t shift = ubLead + headCnt;
if (shift > 0U) {
uint32_t i = 0U;
for (; i + 8U <= intLen; i += 8U) {
const int32_t v0 = ubSrc[i + shift + 0U];
const int32_t v1 = ubSrc[i + shift + 1U];
const int32_t v2 = ubSrc[i + shift + 2U];
const int32_t v3 = ubSrc[i + shift + 3U];
const int32_t v4 = ubSrc[i + shift + 4U];
const int32_t v5 = ubSrc[i + shift + 5U];
const int32_t v6 = ubSrc[i + shift + 6U];
const int32_t v7 = ubSrc[i + shift + 7U];
ubSrc[i + 0U] = v0;
ubSrc[i + 1U] = v1;
ubSrc[i + 2U] = v2;
ubSrc[i + 3U] = v3;
ubSrc[i + 4U] = v4;
ubSrc[i + 5U] = v5;
ubSrc[i + 6U] = v6;
ubSrc[i + 7U] = v7;
}
for (; i < intLen; ++i) ubSrc[i] = ubSrc[i + shift];
}
SyncSToMTE3();
RawStore1D<int32_t>(seamSlotGm, seamTmpUb, 64U);
RawStore1D<int32_t>(cGm + alStart, ubSrc, intLen * 4U);
SyncMTE3ToS();
} else {
const int64_t mid = MinI64(alStart, gmEnd);
headCnt = static_cast<uint32_t>(mid - gmStart);
tailCnt = static_cast<uint32_t>(gmEnd - mid);
for (uint32_t i = 0U; i < headCnt; ++i) seamTmpUb[i] = ubSrc[ubLead + i];
for (uint32_t i = 0U; i < tailCnt; ++i) seamTmpUb[8U + i] = ubSrc[ubLead + headCnt + i];
seamTmpUb[7] = static_cast<int32_t>(headCnt);
seamTmpUb[15] = static_cast<int32_t>(tailCnt);
SyncSToMTE3();
RawStore1D<int32_t>(seamSlotGm, seamTmpUb, 64U);
SyncMTE3ToS();
}
}
__aicore__ inline void StitchSeamsBatchCore0(
__gm__ int32_t* cGm, __ubuf__ const int32_t* allSeamsUb,
uint32_t count, const int64_t* starts, const int64_t* ends,
bool disjointMin8, __ubuf__ int32_t* stageUb)
{
uint32_t nTail = 0U, nHead = 0U;
int64_t tailDst[64], headDst[64];
uint32_t tailBytes[64], headBytes[64];
for (uint32_t idx = 0U; idx < count; ++idx) {
const int64_t gmStart = starts[idx];
const int64_t gmEnd = ends[idx];
if (gmStart >= gmEnd) continue;
const __ubuf__ int32_t* slot = allSeamsUb + idx * 16U;
const uint32_t headCnt = static_cast<uint32_t>(slot[7]);
const uint32_t tailCnt = static_cast<uint32_t>(slot[15]);
const int64_t alStart = AlignUpI64(gmStart, 8);
const int64_t alEnd = gmEnd & ~7LL;
if (tailCnt > 0U) {
const int64_t tailPos = (alStart < alEnd) ? alEnd : MinI64(alStart, gmEnd);
for (uint32_t i = 0U; i < tailCnt; ++i) stageUb[nTail * 8U + i] = slot[8U + i];
tailDst[nTail] = tailPos;
tailBytes[nTail] = tailCnt * 4U;
++nTail;
}
if (headCnt > 0U) {
for (uint32_t i = 0U; i < headCnt; ++i) stageUb[(64U + nHead) * 8U + i] = slot[i];
headDst[nHead] = gmStart;
headBytes[nHead] = headCnt * 4U;
++nHead;
}
}
if (nTail == 0U && nHead == 0U) return;
SyncSToMTE3();
if (disjointMin8) {
for (uint32_t q = 0U; q < nTail; ++q) {
RawStore1D<int32_t>(cGm + tailDst[q], stageUb + q * 8U, tailBytes[q]);
}
if (nTail > 0U && nHead > 0U) pipe_barrier(PIPE_MTE3);
for (uint32_t q = 0U; q < nHead; ++q) {
RawStore1D<int32_t>(cGm + headDst[q], stageUb + (64U + q) * 8U, headBytes[q]);
}
} else {
for (uint32_t q = 0U; q < nTail; ++q) {
RawStore1D<int32_t>(cGm + tailDst[q], stageUb + q * 8U, tailBytes[q]);
pipe_barrier(PIPE_MTE3);
}
for (uint32_t q = 0U; q < nHead; ++q) {
RawStore1D<int32_t>(cGm + headDst[q], stageUb + (64U + q) * 8U, headBytes[q]);
pipe_barrier(PIPE_MTE3);
}
}
SyncMTE3ToS();
}
template <typename T>
__aicore__ inline void LoadXStripeToPlus(
__ubuf__ float* plusUb, __ubuf__ T* rawStageUb,
const __gm__ T* xGmSrc, uint32_t len, uint32_t lenAl)
{
if constexpr (std::is_same<T, float>::value) {
if (len < lenAl) {
VecDupF32(plusUb, 0.0f, lenAl);
SyncVToMTE2();
}
RawLoad1D<float>(plusUb, xGmSrc, len * 4U);
SyncMTE2ToV();
VecAddsF32(plusUb, plusUb, 1.0f, lenAl);
pipe_barrier(PIPE_V);
} else {
if (len < lenAl) {
VecDupI32(reinterpret_cast<__ubuf__ int32_t*>(rawStageUb), 0, AlignUpU32(lenAl >> 1, 64U));
SyncVToMTE2();
}
RawLoad1D<T>(rawStageUb, xGmSrc, len * 2U);
SyncMTE2ToV();
VecConvToF32<T>(plusUb, rawStageUb, lenAl);
pipe_barrier(PIPE_V);
VecAddsF32(plusUb, plusUb, 1.0f, lenAl);
pipe_barrier(PIPE_V);
}
}
__aicore__ inline void VecCopyBitsU16(__ubuf__ uint16_t* dst, __ubuf__ uint16_t* src, uint32_t nProposals)
{
set_mask_norm();
set_vector_mask(~uint64_t(0), ~uint64_t(0));
uint32_t off = 0U;
uint32_t reps = nProposals >> 5;
while (reps > 0U) {
const uint32_t r = reps > 255U ? 255U : reps;
vor(dst + off, src + off, src + off, static_cast<uint8_t>(r), 1, 1, 1, 8, 8, 8);
off += r << 7;
reps -= r;
}
set_vector_mask(0, ~uint64_t(0));
}
__aicore__ inline int64_t FindFirstNegL1D(const __gm__ int32_t* tRowGm, int64_t kBeg, int64_t kEnd)
{
if (kBeg >= kEnd) return kEnd;
const __gm__ int32_t* tBase = tRowGm + kBeg;
const int64_t len = kEnd - kBeg;
PreloadGmBounded(tBase, static_cast<uint32_t>(MinI64(len * 4, 256)));
int64_t p = 0;
if ((reinterpret_cast<uint64_t>(tBase) & 7ULL) == 0ULL) {
const __gm__ uint64_t* t64 = reinterpret_cast<const __gm__ uint64_t*>(tBase);
for (; p + 8 <= len; p += 8) {
if (((p & 15) == 0) && (p + 64 < len)) PreloadGmPtr(tBase + p + 64);
const uint64_t q0 = t64[(p >> 1) + 0];
const uint64_t q1 = t64[(p >> 1) + 1];
const uint64_t q2 = t64[(p >> 1) + 2];
const uint64_t q3 = t64[(p >> 1) + 3];
if (((q0 | q1 | q2 | q3) & 0x8000000080000000ULL) != 0ULL) break;
}
}
for (; p < len; ++p) {
if (tBase[p] < 0) return kBeg + p;
}
return kEnd;
}
__aicore__ inline void ScanTargetsToLocalCntOnly(
const __gm__ int32_t* tRowGm, int64_t K, uint32_t C32, uint16_t* localCnt)
{
const uint32_t k32 = static_cast<uint32_t>(K);
PreloadGmBounded(tRowGm, MinU32(k32 * 4U, 256U));
uint32_t p = 0U;
if ((reinterpret_cast<uint64_t>(tRowGm) & 7ULL) == 0ULL) {
const __gm__ uint64_t* t64 = reinterpret_cast<const __gm__ uint64_t*>(tRowGm);
const uint32_t nPairs = k32 >> 1;
uint32_t q = 0U;
for (; q + 4U <= nPairs; q += 4U) {
if (((q & 7U) == 0U) && (q + 32U < nPairs)) PreloadGmPtr(t64 + q + 32U);
const uint64_t v0 = t64[q + 0U];
const uint64_t v1 = t64[q + 1U];
const uint64_t v2 = t64[q + 2U];
const uint64_t v3 = t64[q + 3U];
if (((v0 | v1 | v2 | v3) & 0x8000000080000000ULL) != 0ULL) break;
const uint32_t u0 = static_cast<uint32_t>(v0);
const uint32_t u1 = static_cast<uint32_t>(v0 >> 32);
const uint32_t u2 = static_cast<uint32_t>(v1);
const uint32_t u3 = static_cast<uint32_t>(v1 >> 32);
const uint32_t u4 = static_cast<uint32_t>(v2);
const uint32_t u5 = static_cast<uint32_t>(v2 >> 32);
const uint32_t u6 = static_cast<uint32_t>(v3);
const uint32_t u7 = static_cast<uint32_t>(v3 >> 32);
++localCnt[(u0 < C32) ? u0 : C32];
++localCnt[(u1 < C32) ? u1 : C32];
++localCnt[(u2 < C32) ? u2 : C32];
++localCnt[(u3 < C32) ? u3 : C32];
++localCnt[(u4 < C32) ? u4 : C32];
++localCnt[(u5 < C32) ? u5 : C32];
++localCnt[(u6 < C32) ? u6 : C32];
++localCnt[(u7 < C32) ? u7 : C32];
}
p = q << 1;
} else {
for (; p + 8U <= k32; p += 8U) {
if (((p & 15U) == 0U) && (p + 64U < k32)) PreloadGmPtr(tRowGm + p + 64U);
const int32_t l0 = tRowGm[p + 0U];
const int32_t l1 = tRowGm[p + 1U];
const int32_t l2 = tRowGm[p + 2U];
const int32_t l3 = tRowGm[p + 3U];
const int32_t l4 = tRowGm[p + 4U];
const int32_t l5 = tRowGm[p + 5U];
const int32_t l6 = tRowGm[p + 6U];
const int32_t l7 = tRowGm[p + 7U];
if ((l0 | l1 | l2 | l3 | l4 | l5 | l6 | l7) < 0) break;
const uint32_t u0 = static_cast<uint32_t>(l0);
const uint32_t u1 = static_cast<uint32_t>(l1);
const uint32_t u2 = static_cast<uint32_t>(l2);
const uint32_t u3 = static_cast<uint32_t>(l3);
const uint32_t u4 = static_cast<uint32_t>(l4);
const uint32_t u5 = static_cast<uint32_t>(l5);
const uint32_t u6 = static_cast<uint32_t>(l6);
const uint32_t u7 = static_cast<uint32_t>(l7);
++localCnt[(u0 < C32) ? u0 : C32];
++localCnt[(u1 < C32) ? u1 : C32];
++localCnt[(u2 < C32) ? u2 : C32];
++localCnt[(u3 < C32) ? u3 : C32];
++localCnt[(u4 < C32) ? u4 : C32];
++localCnt[(u5 < C32) ? u5 : C32];
++localCnt[(u6 < C32) ? u6 : C32];
++localCnt[(u7 < C32) ? u7 : C32];
}
}
for (; p < k32; ++p) {
const int32_t lbl = tRowGm[p];
if (lbl < 0) break;
const uint32_t u = static_cast<uint32_t>(lbl);
if (u < C32) ++localCnt[u];
}
localCnt[C32] = 0U;
}
__aicore__ inline void VnchwTo8LanesB32(__ubuf__ float* dst, __ubuf__ float* src, uint32_t M)
{
const uint64_t sBase = reinterpret_cast<uint64_t>(src);
const uint64_t dBase = reinterpret_cast<uint64_t>(dst);
const uint64_t outPitch = static_cast<uint64_t>(M >> 3) * 4ULL;
const uint8_t rep = static_cast<uint8_t>(M >> 7);
uint64_t s0[8], s1[8], d0[8], d1[8];
for (uint32_t i = 0U; i < 8U; ++i) {
s0[i] = sBase + static_cast<uint64_t>(i) * 32ULL;
s1[i] = sBase + static_cast<uint64_t>(i + 8U) * 32ULL;
}
uint64_t p = dBase;
d0[0] = p; d0[1] = p + 32ULL; p += outPitch;
d0[2] = p; d0[3] = p + 32ULL; p += outPitch;
d0[4] = p; d0[5] = p + 32ULL; p += outPitch;
d0[6] = p; d0[7] = p + 32ULL; p += outPitch;
d1[0] = p; d1[1] = p + 32ULL; p += outPitch;
d1[2] = p; d1[3] = p + 32ULL; p += outPitch;
d1[4] = p; d1[5] = p + 32ULL; p += outPitch;
d1[6] = p; d1[7] = p + 32ULL;
set_va_reg_sb(VA2, s0);
set_va_reg_sb(VA3, s1);
set_va_reg_sb(VA0, d0);
set_va_reg_sb(VA1, d1);
const uint16_t dRep = (rep > 1U) ? 2U : 0U;
const uint16_t sRep = (rep > 1U) ? 16U : 0U;
scatter_vnchwconv_b32(VA0, VA2, rep, dRep, sRep);
}
__aicore__ inline void VnchwFrom8LanesPtrsB32(
__ubuf__ float* dst, const uint64_t laneAddrs[8], uint32_t M)
{
const uint64_t dBase = reinterpret_cast<uint64_t>(dst);
const uint8_t rep = static_cast<uint8_t>(M >> 7);
uint64_t s0[8], s1[8], d0[8], d1[8];
for (uint32_t i = 0U; i < 8U; ++i) {
s0[i] = laneAddrs[i];
s1[i] = laneAddrs[i] + 32ULL;
}
d0[0] = dBase + 0ULL  * 32ULL; d0[1] = dBase + 8ULL  * 32ULL;
d0[2] = dBase + 1ULL  * 32ULL; d0[3] = dBase + 9ULL  * 32ULL;
d0[4] = dBase + 2ULL  * 32ULL; d0[5] = dBase + 10ULL * 32ULL;
d0[6] = dBase + 3ULL  * 32ULL; d0[7] = dBase + 11ULL * 32ULL;
d1[0] = dBase + 4ULL  * 32ULL; d1[1] = dBase + 12ULL * 32ULL;
d1[2] = dBase + 5ULL  * 32ULL; d1[3] = dBase + 13ULL * 32ULL;
d1[4] = dBase + 6ULL  * 32ULL; d1[5] = dBase + 14ULL * 32ULL;
d1[6] = dBase + 7ULL  * 32ULL; d1[7] = dBase + 15ULL * 32ULL;
set_va_reg_sb(VA2, s0);
set_va_reg_sb(VA3, s1);
set_va_reg_sb(VA0, d0);
set_va_reg_sb(VA1, d1);
const uint16_t dRep = (rep > 1U) ? 16U : 0U;
const uint16_t sRep = (rep > 1U) ? 2U : 0U;
scatter_vnchwconv_b32(VA0, VA2, rep, dRep, sRep);
}
__aicore__ inline void VnchwFrom8LanesB32(__ubuf__ float* dst, __ubuf__ float* srcLanes, uint32_t M)
{
const uint64_t base = reinterpret_cast<uint64_t>(srcLanes);
const uint64_t pitch = static_cast<uint64_t>(M >> 3) * 4ULL;
uint64_t addrs[8];
for (uint32_t i = 0U; i < 8U; ++i) addrs[i] = base + static_cast<uint64_t>(i) * pitch;
VnchwFrom8LanesPtrsB32(dst, addrs, M);
}
__aicore__ inline void BuildRampAscI32Bytes(__ubuf__ int32_t* dst, uint32_t lenAl64)
{
set_mask_norm();
set_vector_mask(0, ~uint64_t(0));
vector_dup(dst, 0, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(0, 0xAAAAAAAAAAAAAAAAULL); vadds(dst, dst, 4,   1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
set_vector_mask(0, 0xCCCCCCCCCCCCCCCCULL); vadds(dst, dst, 8,   1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
set_vector_mask(0, 0xF0F0F0F0F0F0F0F0ULL); vadds(dst, dst, 16,  1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
set_vector_mask(0, 0xFF00FF00FF00FF00ULL); vadds(dst, dst, 32,  1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
set_vector_mask(0, 0xFFFF0000FFFF0000ULL); vadds(dst, dst, 64,  1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
set_vector_mask(0, 0xFFFFFFFF00000000ULL); vadds(dst, dst, 128, 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
set_vector_mask(0, ~uint64_t(0));
for (uint32_t span = 64U; span < lenAl64; span <<= 1) {
const uint32_t addLen = MinU32(span, lenAl64 - span);
vadds(dst + span, dst, static_cast<int32_t>(span << 2), static_cast<uint8_t>(addLen >> 6), 1, 1, 8, 8);
pipe_barrier(PIPE_V);
}
}
__aicore__ inline void VnchwShiftLeft1B32(
__ubuf__ float* dst, __ubuf__ float* src, uint32_t len, float fillLast,
__ubuf__ float* tmpLanes, __ubuf__ float* tmpSmall)
{
const uint32_t M_vn = AlignUpU32(len, 512U);
const uint32_t L = M_vn >> 3;
const uint8_t  lReps = static_cast<uint8_t>(L >> 6);
VnchwTo8LanesB32(tmpLanes, src, M_vn);
__ubuf__ int32_t* offByte = reinterpret_cast<__ubuf__ int32_t*>(dst);
BuildRampAscI32Bytes(offByte, L);
vadds(offByte, offByte, 4, lReps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vmins(offByte, offByte, static_cast<int32_t>((L - 1U) << 2), lReps, 1, 1, 8, 8, false, false);
pipe_barrier(PIPE_V);
vgather(reinterpret_cast<__ubuf__ uint32_t*>(tmpSmall),
reinterpret_cast<__ubuf__ uint32_t*>(offByte),
static_cast<uint32_t>(reinterpret_cast<uint64_t>(tmpLanes)), 8U, lReps);
pipe_barrier(PIPE_V);
set_vector_mask(0, 1ULL << 63);
vector_dup(tmpSmall + L - 64U, fillLast, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(0, ~uint64_t(0));
const uint64_t base = reinterpret_cast<uint64_t>(tmpLanes);
const uint64_t pitch = static_cast<uint64_t>(L) * 4ULL;
uint64_t addrs[8] = {
base + 1ULL * pitch, base + 2ULL * pitch, base + 3ULL * pitch,
base + 4ULL * pitch, base + 5ULL * pitch, base + 6ULL * pitch,
base + 7ULL * pitch, reinterpret_cast<uint64_t>(tmpSmall)
};
VnchwFrom8LanesPtrsB32(dst, addrs, M_vn);
pipe_barrier(PIPE_V);
}
__aicore__ inline void VnchwShiftRight1B32(
__ubuf__ float* dst, __ubuf__ float* src, uint32_t len, float fillFirst,
__ubuf__ float* tmpLanes, __ubuf__ float* tmpSmall)
{
const uint32_t M_vn = AlignUpU32(len, 512U);
const uint32_t L = M_vn >> 3;
const uint8_t  lReps = static_cast<uint8_t>(L >> 6);
VnchwTo8LanesB32(tmpLanes, src, M_vn);
__ubuf__ int32_t* offByte = reinterpret_cast<__ubuf__ int32_t*>(dst);
BuildRampAscI32Bytes(offByte, L);
vadds(offByte, offByte, -4, lReps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vmaxs(offByte, offByte, 0, lReps, 1, 1, 8, 8, false, false);
pipe_barrier(PIPE_V);
__ubuf__ float* lane7 = tmpLanes + 7U * L;
vgather(reinterpret_cast<__ubuf__ uint32_t*>(tmpSmall),
reinterpret_cast<__ubuf__ uint32_t*>(offByte),
static_cast<uint32_t>(reinterpret_cast<uint64_t>(lane7)), 8U, lReps);
pipe_barrier(PIPE_V);
set_vector_mask(0, 1ULL);
vector_dup(tmpSmall, fillFirst, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(0, ~uint64_t(0));
const uint64_t base = reinterpret_cast<uint64_t>(tmpLanes);
const uint64_t pitch = static_cast<uint64_t>(L) * 4ULL;
uint64_t addrs[8] = {
reinterpret_cast<uint64_t>(tmpSmall),
base + 0ULL * pitch, base + 1ULL * pitch, base + 2ULL * pitch,
base + 3ULL * pitch, base + 4ULL * pitch, base + 5ULL * pitch,
base + 6ULL * pitch
};
VnchwFrom8LanesPtrsB32(dst, addrs, M_vn);
pipe_barrier(PIPE_V);
}
__aicore__ inline void BuildRampAscF32(__ubuf__ float* dst, uint32_t lenAl64, float startVal)
{
set_mask_norm();
set_vector_mask(0, ~uint64_t(0));
vector_dup(dst, startVal, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(0, 0xAAAAAAAAAAAAAAAAULL); vadds(dst, dst, 1.0f,  1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
set_vector_mask(0, 0xCCCCCCCCCCCCCCCCULL); vadds(dst, dst, 2.0f,  1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
set_vector_mask(0, 0xF0F0F0F0F0F0F0F0ULL); vadds(dst, dst, 4.0f,  1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
set_vector_mask(0, 0xFF00FF00FF00FF00ULL); vadds(dst, dst, 8.0f,  1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
set_vector_mask(0, 0xFFFF0000FFFF0000ULL); vadds(dst, dst, 16.0f, 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
set_vector_mask(0, 0xFFFFFFFF00000000ULL); vadds(dst, dst, 32.0f, 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
set_vector_mask(0, ~uint64_t(0));
for (uint32_t span = 64U; span < lenAl64; span <<= 1) {
const uint32_t addLen = MinU32(span, lenAl64 - span);
vadds(dst + span, dst, static_cast<float>(static_cast<int32_t>(span)), static_cast<uint8_t>(addLen >> 6), 1, 1, 8, 8);
pipe_barrier(PIPE_V);
}
}
__aicore__ inline void BuildRampDescF32(__ubuf__ float* dst, uint32_t lenAl64, float startVal)
{
set_mask_norm();
set_vector_mask(0, ~uint64_t(0));
vector_dup(dst, startVal, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(0, 0xAAAAAAAAAAAAAAAAULL); vadds(dst, dst, -1.0f,  1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
set_vector_mask(0, 0xCCCCCCCCCCCCCCCCULL); vadds(dst, dst, -2.0f,  1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
set_vector_mask(0, 0xF0F0F0F0F0F0F0F0ULL); vadds(dst, dst, -4.0f,  1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
set_vector_mask(0, 0xFF00FF00FF00FF00ULL); vadds(dst, dst, -8.0f,  1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
set_vector_mask(0, 0xFFFF0000FFFF0000ULL); vadds(dst, dst, -16.0f, 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
set_vector_mask(0, 0xFFFFFFFF00000000ULL); vadds(dst, dst, -32.0f, 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
set_vector_mask(0, ~uint64_t(0));
for (uint32_t span = 64U; span < lenAl64; span <<= 1) {
const uint32_t addLen = MinU32(span, lenAl64 - span);
vadds(dst + span, dst, -static_cast<float>(static_cast<int32_t>(span)), static_cast<uint8_t>(addLen >> 6), 1, 1, 8, 8);
pipe_barrier(PIPE_V);
}
}
static __attribute__((noinline)) __aicore__ void PipeVHistCore(
__ubuf__ int32_t* outCounts, uint32_t nValid, uint32_t numSlots, bool accumulate,
__ubuf__ float* bufA, __ubuf__ float* bufB, __ubuf__ float* scratch)
{
__ubuf__ uint8_t* diffBits = reinterpret_cast<__ubuf__ uint8_t*>(scratch);
__ubuf__ uint8_t* keepBits = reinterpret_cast<__ubuf__ uint8_t*>(scratch + 256U);
__ubuf__ float*   tmpSmall = scratch + 512U;
const uint32_t nAl64 = AlignUpU32(nValid, 64U);
const uint8_t  nReps = static_cast<uint8_t>(nAl64 >> 6);
set_mask_norm();
set_vector_mask(0, ~uint64_t(0));
if (nValid < nAl64) {
const uint32_t blkStart = nAl64 - 64U;
const uint32_t inBlk = nValid - blkStart;
set_vector_mask(0, (~uint64_t(0)) << inBlk);
vector_dup(bufA + blkStart, -1.0f, 1, 1, 1, 8, 8);
set_vector_mask(0, ~uint64_t(0));
}
__ubuf__ uint32_t* dummyPay = reinterpret_cast<__ubuf__ uint32_t*>(bufA + 4096U);
vector_dup(reinterpret_cast<__ubuf__ int32_t*>(dummyPay), 0, nReps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
const uint32_t initRuns = nAl64 >> 5;
vbitsort(bufB, bufA, dummyPay, static_cast<uint8_t>(initRuns));
pipe_barrier(PIPE_V);
__ubuf__ float* curSrc = bufB;
__ubuf__ float* curDst = bufA;
uint32_t numRuns = initRuns;
uint32_t runLen = 32U;
uint32_t lastLen = 32U;
while (numRuns > 1U) {
const uint32_t fullGroups = numRuns >> 2;
const uint32_t remRuns = numRuns & 3U;
const uint32_t uniformGroups = (remRuns == 0U && lastLen != runLen) ? (fullGroups - 1U) : fullGroups;
const uint32_t stepF = runLen * 2U;
if (uniformGroups > 0U) {
__ubuf__ float* addr[4] = {curSrc, curSrc + stepF, curSrc + 2U * stepF, curSrc + 3U * stepF};
const uint64_t r64 = static_cast<uint64_t>(runLen);
const uint64_t src1 = r64 | (r64 << 16) | (r64 << 32) | (r64 << 48);
const uint64_t cfg = static_cast<uint64_t>(uniformGroups) | (0xFULL << 8);
vmrgsort4(curDst, addr, src1, cfg);
}
if (remRuns == 0U && lastLen != runLen) {
const uint32_t baseF = uniformGroups * 4U * stepF;
__ubuf__ float* addr[4] = {curSrc + baseF, curSrc + baseF + stepF,
curSrc + baseF + 2U * stepF, curSrc + baseF + 3U * stepF};
const uint64_t r64 = static_cast<uint64_t>(runLen);
const uint64_t src1 = r64 | (r64 << 16) | (r64 << 32) | (static_cast<uint64_t>(lastLen) << 48);
const uint64_t cfg = 1ULL | (0xFULL << 8);
vmrgsort4(curDst + baseF, addr, src1, cfg);
} else if (remRuns >= 2U) {
const uint32_t baseF = fullGroups * 4U * stepF;
__ubuf__ float* addr[4] = {
curSrc + baseF, curSrc + baseF + stepF,
curSrc + baseF + (remRuns >= 3U ? 2U * stepF : 0U), curSrc + baseF
};
const uint64_t r64 = static_cast<uint64_t>(runLen);
const uint64_t l64 = static_cast<uint64_t>(lastLen);
const uint64_t src1 = (remRuns == 2U) ? (r64 | (l64 << 16)) : (r64 | (r64 << 16) | (l64 << 32));
const uint64_t cfg = 1ULL | ((remRuns == 2U ? 0x3ULL : 0x7ULL) << 8);
vmrgsort4(curDst + baseF, addr, src1, cfg);
} else if (remRuns == 1U) {
const uint32_t baseF = fullGroups * 4U * stepF;
VecCopyBitsU16(reinterpret_cast<__ubuf__ uint16_t*>(curDst + baseF),
reinterpret_cast<__ubuf__ uint16_t*>(curSrc + baseF), lastLen);
}
pipe_barrier(PIPE_V);
if (remRuns == 0U) { lastLen = 3U * runLen + lastLen; numRuns = fullGroups; }
else { lastLen = (remRuns - 1U) * runLen + lastLen; numRuns = fullGroups + 1U; }
runLen <<= 2;
__ubuf__ float* tp = curSrc; curSrc = curDst; curDst = tp;
}
__ubuf__ float* sK = curDst;
set_mask_count();
set_vector_mask(0, static_cast<uint64_t>(nAl64) * 2ULL);
vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(sK),
reinterpret_cast<__ubuf__ uint32_t*>(curSrc),
reinterpret_cast<__ubuf__ uint32_t*>(curSrc), 1U, 1U, 1U, 8U, 1U);
pipe_barrier(PIPE_V);
set_mask_norm();
set_vector_mask(0, ~uint64_t(0));
if (nAl64 < 4096U) {
vector_dup(sK + nAl64, -1.0f, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
}
__ubuf__ float* sKNext = curSrc;
VnchwShiftLeft1B32(sKNext, sK, nAl64, -1.0f, curSrc + 4096U, tmpSmall);
vcmpv_gt(diffBits, sK, sKNext, nReps, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
__ubuf__ float* ramp1   = curSrc;
__ubuf__ float* endIdx  = curSrc + 4096U;
__ubuf__ float* uniqKey = curSrc + 8192U;
BuildRampAscF32(ramp1, nAl64, 1.0f);
set_mask_count();
set_vector_mask(0, static_cast<uint64_t>(nValid));
vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(endIdx),
reinterpret_cast<__ubuf__ uint32_t*>(ramp1),
reinterpret_cast<__ubuf__ uint32_t*>(diffBits), 1U, 1U, 0U, 8U, 0U);
vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(uniqKey),
reinterpret_cast<__ubuf__ uint32_t*>(sK),
reinterpret_cast<__ubuf__ uint32_t*>(diffBits), 1U, 1U, 0U, 8U, 0U);
SyncVToS();
const uint32_t U = static_cast<uint32_t>(get_rsvd_cnt());
set_mask_norm();
set_vector_mask(0, ~uint64_t(0));
const uint32_t uAl32 = AlignUpU32(U, 32U);
const uint32_t uAl64 = AlignUpU32(U, 64U);
const uint8_t  uReps = static_cast<uint8_t>(uAl64 >> 6);
__ubuf__ float* prevEnd = curDst;
VnchwShiftRight1B32(prevEnd, endIdx, uAl64, 0.0f, curDst + 4096U, tmpSmall);
vsub(endIdx, endIdx, prevEnd, uReps, 1, 1, 1, 8, 8, 8);
vadds(uniqKey, uniqKey, 0.25f, uReps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
__ubuf__ int32_t* runCntI32 = reinterpret_cast<__ubuf__ int32_t*>(curSrc);
vconv_f322s32r(runCntI32, endIdx, uReps, 1, 1, 8, 8);
if (U < uAl64) {
const uint32_t blkStart = uAl64 - 64U;
const uint32_t inBlk = U - blkStart;
set_vector_mask(0, (~uint64_t(0)) << inBlk);
vector_dup(uniqKey + blkStart, -1.0f, 1, 1, 1, 8, 8);
vector_dup(runCntI32 + blkStart, 0, 1, 1, 1, 8, 8);
set_vector_mask(0, ~uint64_t(0));
}
pipe_barrier(PIPE_V);
__ubuf__ float* stream0 = curDst;
__ubuf__ float* stream1 = curDst + 8192U;
vbitsort(stream1, uniqKey, reinterpret_cast<__ubuf__ uint32_t*>(runCntI32), static_cast<uint8_t>(uAl32 >> 5));
__ubuf__ float* clsKey = curSrc;
__ubuf__ int32_t* zeroPay = reinterpret_cast<__ubuf__ int32_t*>(curSrc + 4096U);
pipe_barrier(PIPE_V);
BuildRampDescF32(clsKey, numSlots, static_cast<float>(static_cast<int32_t>(numSlots - 1U)));
vector_dup(zeroPay, 0, static_cast<uint8_t>(numSlots >> 6), 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vbitsort(stream0, clsKey, reinterpret_cast<__ubuf__ uint32_t*>(zeroPay), static_cast<uint8_t>(numSlots >> 5));
pipe_barrier(PIPE_V);
const uint32_t len0a = numSlots >> 1;
const uint32_t len0b = numSlots - len0a;
if (U <= 2048U) {
__ubuf__ float* addr[4] = {stream0, stream0 + len0a * 2U, stream1, stream1};
const uint64_t src1 = static_cast<uint64_t>(len0a) |
(static_cast<uint64_t>(len0b) << 16) |
(static_cast<uint64_t>(U) << 32);
vmrgsort4(curSrc, addr, src1, 1ULL | (0x7ULL << 8));
} else {
const uint32_t len1a = U >> 1;
const uint32_t len1b = U - len1a;
__ubuf__ float* addr[4] = {stream0, stream0 + len0a * 2U, stream1, stream1 + len1a * 2U};
const uint64_t src1 = static_cast<uint64_t>(len0a) |
(static_cast<uint64_t>(len0b) << 16) |
(static_cast<uint64_t>(len1a) << 32) |
(static_cast<uint64_t>(len1b) << 48);
vmrgsort4(curSrc, addr, src1, 1ULL | (0xFULL << 8));
}
pipe_barrier(PIPE_V);
const uint32_t M_tot = numSlots + U;
const uint32_t M_al64 = AlignUpU32(M_tot, 64U);
__ubuf__ float* mergedKeys = curDst;
__ubuf__ uint32_t* mergedPay = reinterpret_cast<__ubuf__ uint32_t*>(curDst + 8192U);
set_mask_count();
set_vector_mask(0, static_cast<uint64_t>(M_tot) * 2ULL);
vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(mergedKeys),
reinterpret_cast<__ubuf__ uint32_t*>(curSrc),
reinterpret_cast<__ubuf__ uint32_t*>(curSrc), 1U, 1U, 1U, 8U, 1U);
vreducev2(mergedPay,
reinterpret_cast<__ubuf__ uint32_t*>(curSrc),
reinterpret_cast<__ubuf__ uint32_t*>(curSrc), 1U, 1U, 2U, 8U, 1U);
pipe_barrier(PIPE_V);
set_mask_norm();
set_vector_mask(0, ~uint64_t(0));
__ubuf__ float* prevKey = curSrc;
VnchwShiftRight1B32(prevKey, mergedKeys, M_tot, static_cast<float>(static_cast<int32_t>(numSlots)) + 1.0f,
curSrc + 8192U, tmpSmall);
vsub(prevKey, prevKey, mergedKeys, static_cast<uint8_t>(M_al64 >> 6), 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
vcmpvs_ge(keepBits, prevKey, 0.5f, static_cast<uint8_t>(M_al64 >> 6), 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_mask_count();
set_vector_mask(0, static_cast<uint64_t>(M_tot));
if (!accumulate) {
vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(outCounts),
mergedPay,
reinterpret_cast<__ubuf__ uint32_t*>(keepBits), 1U, 1U, 0U, 8U, 0U);
pipe_barrier(PIPE_V);
set_mask_norm();
set_vector_mask(0, ~uint64_t(0));
} else {
__ubuf__ int32_t* addTmp = reinterpret_cast<__ubuf__ int32_t*>(curSrc);
vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(addTmp),
mergedPay,
reinterpret_cast<__ubuf__ uint32_t*>(keepBits), 1U, 1U, 0U, 8U, 0U);
pipe_barrier(PIPE_V);
set_mask_norm();
set_vector_mask(0, ~uint64_t(0));
vadd(outCounts, outCounts, addTmp, static_cast<uint8_t>(numSlots >> 6), 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
}
}
template <bool IsBatched>
__aicore__ inline float VnchwAbelPostSort(
__ubuf__ float* curDst, __ubuf__ float* curSrc, __ubuf__ float* tmpChunkUb,
uint32_t M, uint32_t M_vn, uint32_t B, uint32_t rowStride, float invC,
__ubuf__ float* outRowLossUb)
{
const uint32_t L = M_vn >> 3;
const uint8_t  lReps = static_cast<uint8_t>(L >> 6);
const uint8_t  allReps = static_cast<uint8_t>(M >> 6);
const uint8_t  allVnReps = static_cast<uint8_t>(M_vn >> 6);
const uint32_t numBlks = M >> 6;
const uint32_t blksPerRow = rowStride >> 6;
__ubuf__ float*   kArr    = curDst;
__ubuf__ int32_t* wArrI32 = reinterpret_cast<__ubuf__ int32_t*>(curDst + M_vn);
__ubuf__ float*   wF32    = curDst + M_vn;
__ubuf__ float*   isNon   = curSrc;
set_mask_norm();
set_vector_mask(0, ~uint64_t(0));
vconv_s322f32(isNon, wArrI32, allReps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vrelu(wF32, isNon, allReps, 1, 1, 8, 8);
vabs(isNon, isNon, allReps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vmins(isNon, isNon, 1.0f, allReps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vmuls(isNon, isNon, -1.0f, allReps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vadds(isNon, isNon, 1.0f, allReps, 1, 1, 8, 8);
if (M < M_vn) {
const uint8_t padR = static_cast<uint8_t>((M_vn - M) >> 6);
vector_dup(kArr + M, 0.0f, padR, 1, 1, 8, 8);
vector_dup(wF32 + M, 0.0f, padR, 1, 1, 8, 8);
vector_dup(isNon + M, 0.0f, padR, 1, 1, 8, 8);
}
pipe_barrier(PIPE_V);
__ubuf__ float* kT  = curSrc;
__ubuf__ float* nT  = curSrc + M_vn;
__ubuf__ float* wT  = curDst;
__ubuf__ float* dkT = curDst + M_vn;
VnchwTo8LanesB32(nT, isNon, M_vn);
pipe_barrier(PIPE_V);
VnchwTo8LanesB32(kT, kArr, M_vn);
pipe_barrier(PIPE_V);
VnchwTo8LanesB32(wT, wF32, M_vn);
pipe_barrier(PIPE_V);
for (uint32_t c = 0U; c < 7U; ++c) {
vsubrelu(dkT + c * L, kT + c * L, kT + (c + 1U) * L, lReps, 1, 1, 1, 8, 8, 8);
}
vadd(nT + 1U * L, nT + 1U * L, nT + 0U * L, lReps, 1, 1, 1, 8, 8, 8);
vadd(nT + 3U * L, nT + 3U * L, nT + 2U * L, lReps, 1, 1, 1, 8, 8, 8);
vadd(nT + 5U * L, nT + 5U * L, nT + 4U * L, lReps, 1, 1, 1, 8, 8, 8);
vadd(nT + 7U * L, nT + 7U * L, nT + 6U * L, lReps, 1, 1, 1, 8, 8, 8);
vadd(wT + 1U * L, wT + 1U * L, wT + 0U * L, lReps, 1, 1, 1, 8, 8, 8);
vadd(wT + 3U * L, wT + 3U * L, wT + 2U * L, lReps, 1, 1, 1, 8, 8, 8);
vadd(wT + 5U * L, wT + 5U * L, wT + 4U * L, lReps, 1, 1, 1, 8, 8, 8);
vadd(wT + 7U * L, wT + 7U * L, wT + 6U * L, lReps, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
vadd(nT + 2U * L, nT + 2U * L, nT + 1U * L, lReps, 1, 1, 1, 8, 8, 8);
vadd(nT + 3U * L, nT + 3U * L, nT + 1U * L, lReps, 1, 1, 1, 8, 8, 8);
vadd(nT + 6U * L, nT + 6U * L, nT + 5U * L, lReps, 1, 1, 1, 8, 8, 8);
vadd(nT + 7U * L, nT + 7U * L, nT + 5U * L, lReps, 1, 1, 1, 8, 8, 8);
vadd(wT + 2U * L, wT + 2U * L, wT + 1U * L, lReps, 1, 1, 1, 8, 8, 8);
vadd(wT + 3U * L, wT + 3U * L, wT + 1U * L, lReps, 1, 1, 1, 8, 8, 8);
vadd(wT + 6U * L, wT + 6U * L, wT + 5U * L, lReps, 1, 1, 1, 8, 8, 8);
vadd(wT + 7U * L, wT + 7U * L, wT + 5U * L, lReps, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
vadd(nT + 4U * L, nT + 4U * L, nT + 3U * L, lReps, 1, 1, 1, 8, 8, 8);
vadd(nT + 5U * L, nT + 5U * L, nT + 3U * L, lReps, 1, 1, 1, 8, 8, 8);
vadd(nT + 6U * L, nT + 6U * L, nT + 3U * L, lReps, 1, 1, 1, 8, 8, 8);
vadd(nT + 7U * L, nT + 7U * L, nT + 3U * L, lReps, 1, 1, 1, 8, 8, 8);
vadd(wT + 4U * L, wT + 4U * L, wT + 3U * L, lReps, 1, 1, 1, 8, 8, 8);
vadd(wT + 5U * L, wT + 5U * L, wT + 3U * L, lReps, 1, 1, 1, 8, 8, 8);
vadd(wT + 6U * L, wT + 6U * L, wT + 3U * L, lReps, 1, 1, 1, 8, 8, 8);
vadd(wT + 7U * L, wT + 7U * L, wT + 3U * L, lReps, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
if (L == 64U) {
__ubuf__ float* carryN = tmpChunkUb + 0U;
__ubuf__ float* remW   = tmpChunkUb + 64U;
__ubuf__ float* shift1 = tmpChunkUb + 128U;
if (!IsBatched || B == 1U) {
__ubuf__ int32_t* offByte  = reinterpret_cast<__ubuf__ int32_t*>(tmpChunkUb + 192U);
__ubuf__ int32_t* offShift = reinterpret_cast<__ubuf__ int32_t*>(tmpChunkUb + 256U);
__ubuf__ float*   blkN     = tmpChunkUb + 320U;
__ubuf__ float*   blkW     = tmpChunkUb + 384U;
__ubuf__ float*   blkTmp   = tmpChunkUb + 448U;
__ubuf__ float*   blkTmp2  = tmpChunkUb + 512U;
__ubuf__ float*   totW     = tmpChunkUb + 576U;
BuildRampAscI32Bytes(offByte, 64U);
vadds(offShift, offByte, 4, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(0, 1ULL << 63);
vector_dup(offShift, static_cast<int32_t>(511U << 2), 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(0, ~uint64_t(0));
vgather(reinterpret_cast<__ubuf__ uint32_t*>(shift1),
reinterpret_cast<__ubuf__ uint32_t*>(offShift),
static_cast<uint32_t>(reinterpret_cast<uint64_t>(kT)), 8U, 1U);
vadds(blkN, nT + 7U * 64U, 0.0f, 1, 1, 1, 8, 8);
vadds(blkW, wT + 7U * 64U, 0.0f, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
static constexpr uint32_t kSh64[3] = {1U, 2U, 4U};
static constexpr uint64_t kMk64[3] = {~0x1ULL, ~0x3ULL, ~0xFULL};
for (uint32_t st = 0U; st < 3U; ++st) {
set_vector_mask(0, ~uint64_t(0));
vadds(offShift, offByte, -static_cast<int32_t>(kSh64[st] << 2), 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vmaxs(offShift, offShift, 0, 1, 1, 1, 8, 8, false, false);
pipe_barrier(PIPE_V);
set_vector_mask(0, kMk64[st]);
vgather(reinterpret_cast<__ubuf__ uint32_t*>(blkTmp),
reinterpret_cast<__ubuf__ uint32_t*>(offShift),
static_cast<uint32_t>(reinterpret_cast<uint64_t>(blkN)), 8U, 1U);
vgather(reinterpret_cast<__ubuf__ uint32_t*>(blkTmp2),
reinterpret_cast<__ubuf__ uint32_t*>(offShift),
static_cast<uint32_t>(reinterpret_cast<uint64_t>(blkW)), 8U, 1U);
pipe_barrier(PIPE_V);
vadd(blkN, blkN, blkTmp, 1, 1, 1, 1, 8, 8, 8);
vadd(blkW, blkW, blkTmp2, 1, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
}
set_vector_mask(0, (1ULL << 56) - 1ULL);
vadd(blkN + 8U, blkN + 8U, blkN, 1, 1, 1, 1, 8, 8, 8);
vadd(blkW + 8U, blkW + 8U, blkW, 1, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(0, (1ULL << 48) - 1ULL);
vadd(blkN + 16U, blkN + 16U, blkN, 1, 1, 1, 1, 8, 8, 8);
vadd(blkW + 16U, blkW + 16U, blkW, 1, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(0, (1ULL << 32) - 1ULL);
vadd(blkN + 32U, blkN + 32U, blkN, 1, 1, 1, 1, 8, 8, 8);
vadd(blkW + 32U, blkW + 32U, blkW, 1, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(0, ~uint64_t(0));
vector_dup(offShift, 252, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vgather(reinterpret_cast<__ubuf__ uint32_t*>(totW),
reinterpret_cast<__ubuf__ uint32_t*>(offShift),
static_cast<uint32_t>(reinterpret_cast<uint64_t>(blkW)), 8U, 1U);
pipe_barrier(PIPE_V);
vadds(offShift, offByte, -4, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vmaxs(offShift, offShift, 0, 1, 1, 1, 8, 8, false, false);
pipe_barrier(PIPE_V);
vgather(reinterpret_cast<__ubuf__ uint32_t*>(carryN),
reinterpret_cast<__ubuf__ uint32_t*>(offShift),
static_cast<uint32_t>(reinterpret_cast<uint64_t>(blkN)), 8U, 1U);
vgather(reinterpret_cast<__ubuf__ uint32_t*>(blkTmp),
reinterpret_cast<__ubuf__ uint32_t*>(offShift),
static_cast<uint32_t>(reinterpret_cast<uint64_t>(blkW)), 8U, 1U);
pipe_barrier(PIPE_V);
set_vector_mask(0, 1ULL);
vector_dup(carryN, 0.0f, 1, 1, 1, 8, 8);
vector_dup(blkTmp, 0.0f, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(0, ~uint64_t(0));
vsub(remW, totW, blkTmp, 1, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
} else {
SyncVToS();
const uint32_t validGroups = M >> 3;
const uint32_t rowGroups = rowStride >> 3;
for (uint32_t r = 0U; r < B; ++r) {
const uint32_t gBase = r * rowGroups;
float runN = 0.0f, runW = 0.0f;
float wPref[64];
for (uint32_t u = 0U; u < rowGroups; ++u) {
const uint32_t g = gBase + u;
carryN[g] = runN; runN += nT[7U * 64U + g];
wPref[u]  = runW; runW += wT[7U * 64U + g];
}
for (uint32_t u = 0U; u < rowGroups; ++u) remW[gBase + u] = runW - wPref[u];
}
for (uint32_t g = validGroups; g < 64U; ++g) { carryN[g] = 0.0f; remW[g] = 0.0f; }
for (uint32_t g = 0U; g < 63U; ++g) shift1[g] = kT[g + 1U];
shift1[63U] = kT[7U * 64U + 63U];
SyncSToV();
}
vsubrelu(dkT + 7U * 64U, kT + 7U * 64U, shift1, 1, 1, 1, 1, 8, 8, 8);
for (uint32_t c = 0U; c < 8U; ++c) {
vadd(nT + c * 64U, nT + c * 64U, carryN, 1, 1, 1, 1, 8, 8, 8);
vsub(wT + c * 64U, remW, wT + c * 64U, 1, 1, 1, 1, 8, 8, 8);
}
pipe_barrier(PIPE_V);
} else {
const uint32_t L_vn = (L <= 512U) ? 512U : 1024U;
const uint32_t L2 = L_vn >> 3;
const uint8_t  l2Reps = static_cast<uint8_t>(L2 >> 6);
__ubuf__ float* nT2      = tmpChunkUb + 0U;
__ubuf__ float* wT2      = tmpChunkUb + 1024U;
__ubuf__ float* k0T      = tmpChunkUb + 2048U;
__ubuf__ float* carryBuf = tmpChunkUb + 3072U;
if (L == L_vn) {
VnchwTo8LanesB32(nT2, nT + 7U * L, L_vn);
VnchwTo8LanesB32(wT2, wT + 7U * L, L_vn);
VnchwTo8LanesB32(k0T, kT, L_vn);
pipe_barrier(PIPE_V);
} else {
const uint8_t zR = static_cast<uint8_t>((L_vn - L) >> 6);
vadds(carryBuf, nT + 7U * L, 0.0f, lReps, 1, 1, 8, 8);
vector_dup(carryBuf + L, 0.0f, zR, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
VnchwTo8LanesB32(nT2, carryBuf, L_vn);
pipe_barrier(PIPE_V);
vadds(carryBuf, wT + 7U * L, 0.0f, lReps, 1, 1, 8, 8);
vector_dup(carryBuf + L, 0.0f, zR, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
VnchwTo8LanesB32(wT2, carryBuf, L_vn);
pipe_barrier(PIPE_V);
vadds(carryBuf, kT, 0.0f, lReps, 1, 1, 8, 8);
vector_dup(carryBuf + L, 0.0f, zR, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
VnchwTo8LanesB32(k0T, carryBuf, L_vn);
pipe_barrier(PIPE_V);
}
vadd(nT2 + 1U * L2, nT2 + 1U * L2, nT2 + 0U * L2, l2Reps, 1, 1, 1, 8, 8, 8);
vadd(nT2 + 3U * L2, nT2 + 3U * L2, nT2 + 2U * L2, l2Reps, 1, 1, 1, 8, 8, 8);
vadd(nT2 + 5U * L2, nT2 + 5U * L2, nT2 + 4U * L2, l2Reps, 1, 1, 1, 8, 8, 8);
vadd(nT2 + 7U * L2, nT2 + 7U * L2, nT2 + 6U * L2, l2Reps, 1, 1, 1, 8, 8, 8);
vadd(wT2 + 1U * L2, wT2 + 1U * L2, wT2 + 0U * L2, l2Reps, 1, 1, 1, 8, 8, 8);
vadd(wT2 + 3U * L2, wT2 + 3U * L2, wT2 + 2U * L2, l2Reps, 1, 1, 1, 8, 8, 8);
vadd(wT2 + 5U * L2, wT2 + 5U * L2, wT2 + 4U * L2, l2Reps, 1, 1, 1, 8, 8, 8);
vadd(wT2 + 7U * L2, wT2 + 7U * L2, wT2 + 6U * L2, l2Reps, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
vadd(nT2 + 2U * L2, nT2 + 2U * L2, nT2 + 1U * L2, l2Reps, 1, 1, 1, 8, 8, 8);
vadd(nT2 + 3U * L2, nT2 + 3U * L2, nT2 + 1U * L2, l2Reps, 1, 1, 1, 8, 8, 8);
vadd(nT2 + 6U * L2, nT2 + 6U * L2, nT2 + 5U * L2, l2Reps, 1, 1, 1, 8, 8, 8);
vadd(nT2 + 7U * L2, nT2 + 7U * L2, nT2 + 5U * L2, l2Reps, 1, 1, 1, 8, 8, 8);
vadd(wT2 + 2U * L2, wT2 + 2U * L2, wT2 + 1U * L2, l2Reps, 1, 1, 1, 8, 8, 8);
vadd(wT2 + 3U * L2, wT2 + 3U * L2, wT2 + 1U * L2, l2Reps, 1, 1, 1, 8, 8, 8);
vadd(wT2 + 6U * L2, wT2 + 6U * L2, wT2 + 5U * L2, l2Reps, 1, 1, 1, 8, 8, 8);
vadd(wT2 + 7U * L2, wT2 + 7U * L2, wT2 + 5U * L2, l2Reps, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
vadd(nT2 + 4U * L2, nT2 + 4U * L2, nT2 + 3U * L2, l2Reps, 1, 1, 1, 8, 8, 8);
vadd(nT2 + 5U * L2, nT2 + 5U * L2, nT2 + 3U * L2, l2Reps, 1, 1, 1, 8, 8, 8);
vadd(nT2 + 6U * L2, nT2 + 6U * L2, nT2 + 3U * L2, l2Reps, 1, 1, 1, 8, 8, 8);
vadd(nT2 + 7U * L2, nT2 + 7U * L2, nT2 + 3U * L2, l2Reps, 1, 1, 1, 8, 8, 8);
vadd(wT2 + 4U * L2, wT2 + 4U * L2, wT2 + 3U * L2, l2Reps, 1, 1, 1, 8, 8, 8);
vadd(wT2 + 5U * L2, wT2 + 5U * L2, wT2 + 3U * L2, l2Reps, 1, 1, 1, 8, 8, 8);
vadd(wT2 + 6U * L2, wT2 + 6U * L2, wT2 + 3U * L2, l2Reps, 1, 1, 1, 8, 8, 8);
vadd(wT2 + 7U * L2, wT2 + 7U * L2, wT2 + 3U * L2, l2Reps, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
__ubuf__ int32_t* offByte  = reinterpret_cast<__ubuf__ int32_t*>(kT + 0U * L);
__ubuf__ float*   k0Shift0 = kT + 1U * L;
__ubuf__ float*   carry64N = kT + 2U * L;
__ubuf__ float*   rem64W   = kT + 3U * L;
__ubuf__ int32_t* offShift = reinterpret_cast<__ubuf__ int32_t*>(kT + 4U * L);
__ubuf__ float*   blkTmp   = kT + 5U * L;
__ubuf__ float*   blkTmp2  = kT + 6U * L;
const bool isPow2Blks = (blksPerRow == 1U || blksPerRow == 2U || blksPerRow == 4U || blksPerRow == 8U || blksPerRow == 16U);
if (!IsBatched || isPow2Blks) {
BuildRampAscI32Bytes(offByte, L2);
vadds(offShift, offByte, 4, l2Reps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(0, 1ULL << 63);
vector_dup(offShift + L2 - 64U, static_cast<int32_t>((8U * L2 - 1U) << 2), 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(0, ~uint64_t(0));
vgather(reinterpret_cast<__ubuf__ uint32_t*>(k0Shift0),
reinterpret_cast<__ubuf__ uint32_t*>(offShift),
static_cast<uint32_t>(reinterpret_cast<uint64_t>(k0T)), 8U, l2Reps);
__ubuf__ float* blkN = carryBuf + 0U;
__ubuf__ float* blkW = carryBuf + 128U;
__ubuf__ float* totW = carryBuf + 256U;
vadds(blkN, nT2 + 7U * L2, 0.0f, l2Reps, 1, 1, 8, 8);
vadds(blkW, wT2 + 7U * L2, 0.0f, l2Reps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
if constexpr (!IsBatched) {
static constexpr uint32_t kSh[3] = {1U, 2U, 4U};
static constexpr uint64_t kMk[3] = {~0x1ULL, ~0x3ULL, ~0xFULL};
for (uint32_t st = 0U; st < 3U; ++st) {
set_vector_mask(0, ~uint64_t(0));
vadds(offShift, offByte, -static_cast<int32_t>(kSh[st] << 2), l2Reps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vmaxs(offShift, offShift, 0, l2Reps, 1, 1, 8, 8, false, false);
pipe_barrier(PIPE_V);
set_vector_mask(0, kMk[st]);
vgather(reinterpret_cast<__ubuf__ uint32_t*>(blkTmp),
reinterpret_cast<__ubuf__ uint32_t*>(offShift),
static_cast<uint32_t>(reinterpret_cast<uint64_t>(blkN)), 8U, l2Reps);
vgather(reinterpret_cast<__ubuf__ uint32_t*>(blkTmp2),
reinterpret_cast<__ubuf__ uint32_t*>(offShift),
static_cast<uint32_t>(reinterpret_cast<uint64_t>(blkW)), 8U, l2Reps);
pipe_barrier(PIPE_V);
vadd(blkN, blkN, blkTmp, l2Reps, 1, 1, 1, 8, 8, 8);
vadd(blkW, blkW, blkTmp2, l2Reps, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
}
set_vector_mask(0, (1ULL << 56) - 1ULL);
vadd(blkN + 8U, blkN + 8U, blkN, l2Reps, 1, 1, 1, 8, 8, 8);
vadd(blkW + 8U, blkW + 8U, blkW, l2Reps, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(0, (1ULL << 48) - 1ULL);
vadd(blkN + 16U, blkN + 16U, blkN, l2Reps, 1, 1, 1, 8, 8, 8);
vadd(blkW + 16U, blkW + 16U, blkW, l2Reps, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(0, (1ULL << 32) - 1ULL);
vadd(blkN + 32U, blkN + 32U, blkN, l2Reps, 1, 1, 1, 8, 8, 8);
vadd(blkW + 32U, blkW + 32U, blkW, l2Reps, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(0, ~uint64_t(0));
if (l2Reps == 2U) {
vector_dup(offShift, 252, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vgather(reinterpret_cast<__ubuf__ uint32_t*>(blkTmp),
reinterpret_cast<__ubuf__ uint32_t*>(offShift),
static_cast<uint32_t>(reinterpret_cast<uint64_t>(blkN)), 8U, 1U);
vgather(reinterpret_cast<__ubuf__ uint32_t*>(blkTmp2),
reinterpret_cast<__ubuf__ uint32_t*>(offShift),
static_cast<uint32_t>(reinterpret_cast<uint64_t>(blkW)), 8U, 1U);
pipe_barrier(PIPE_V);
vadd(blkN + 64U, blkN + 64U, blkTmp, 1, 1, 1, 1, 8, 8, 8);
vadd(blkW + 64U, blkW + 64U, blkTmp2, 1, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
}
vector_dup(offShift, static_cast<int32_t>((L2 - 1U) << 2), l2Reps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vgather(reinterpret_cast<__ubuf__ uint32_t*>(totW),
reinterpret_cast<__ubuf__ uint32_t*>(offShift),
static_cast<uint32_t>(reinterpret_cast<uint64_t>(blkW)), 8U, l2Reps);
pipe_barrier(PIPE_V);
vadds(offShift, offByte, -4, l2Reps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vmaxs(offShift, offShift, 0, l2Reps, 1, 1, 8, 8, false, false);
pipe_barrier(PIPE_V);
vgather(reinterpret_cast<__ubuf__ uint32_t*>(carry64N),
reinterpret_cast<__ubuf__ uint32_t*>(offShift),
static_cast<uint32_t>(reinterpret_cast<uint64_t>(blkN)), 8U, l2Reps);
vgather(reinterpret_cast<__ubuf__ uint32_t*>(blkTmp),
reinterpret_cast<__ubuf__ uint32_t*>(offShift),
static_cast<uint32_t>(reinterpret_cast<uint64_t>(blkW)), 8U, l2Reps);
pipe_barrier(PIPE_V);
set_vector_mask(0, 1ULL);
vector_dup(carry64N, 0.0f, 1, 1, 1, 8, 8);
vector_dup(blkTmp, 0.0f, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(0, ~uint64_t(0));
vsub(rem64W, totW, blkTmp, l2Reps, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
} else if (blksPerRow == 1U) {
vector_dup(carry64N, 0.0f, 1, 1, 1, 8, 8);
vadds(rem64W, blkW, 0.0f, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
} else {
static constexpr int32_t  kSegAnd[4] = {0xF8, 0xF0, 0xE0, 0xC0};
static constexpr int32_t  kSegOr[4]  = {0x00, 0x04, 0x0C, 0x1C};
static constexpr uint64_t kSegMk[4]  = {
0xAAAAAAAAAAAAAAAAULL, 0xCCCCCCCCCCCCCCCCULL,
0xF0F0F0F0F0F0F0F0ULL, 0xFF00FF00FF00FF00ULL
};
const uint32_t nLevels = (blksPerRow == 2U) ? 1U : ((blksPerRow == 4U) ? 2U : ((blksPerRow == 8U) ? 3U : 4U));
for (uint32_t lv = 0U; lv < nLevels; ++lv) {
set_vector_mask(0, ~uint64_t(0));
vector_dup(reinterpret_cast<__ubuf__ int32_t*>(blkTmp), kSegAnd[lv], 1, 1, 1, 8, 8);
vector_dup(reinterpret_cast<__ubuf__ int32_t*>(blkTmp2), kSegOr[lv], 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(~uint64_t(0), ~uint64_t(0));
vand(reinterpret_cast<__ubuf__ uint16_t*>(offShift),
reinterpret_cast<__ubuf__ uint16_t*>(offByte),
reinterpret_cast<__ubuf__ uint16_t*>(blkTmp), 1, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
vor(reinterpret_cast<__ubuf__ uint16_t*>(offShift),
reinterpret_cast<__ubuf__ uint16_t*>(offShift),
reinterpret_cast<__ubuf__ uint16_t*>(blkTmp2), 1, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(0, kSegMk[lv]);
vgather(reinterpret_cast<__ubuf__ uint32_t*>(blkTmp),
reinterpret_cast<__ubuf__ uint32_t*>(offShift),
static_cast<uint32_t>(reinterpret_cast<uint64_t>(blkN)), 8U, 1U);
vgather(reinterpret_cast<__ubuf__ uint32_t*>(blkTmp2),
reinterpret_cast<__ubuf__ uint32_t*>(offShift),
static_cast<uint32_t>(reinterpret_cast<uint64_t>(blkW)), 8U, 1U);
pipe_barrier(PIPE_V);
vadd(blkN, blkN, blkTmp, 1, 1, 1, 1, 8, 8, 8);
vadd(blkW, blkW, blkTmp2, 1, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
}
set_vector_mask(0, ~uint64_t(0));
vector_dup(reinterpret_cast<__ubuf__ int32_t*>(blkTmp), static_cast<int32_t>((blksPerRow - 1U) << 2), 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(~uint64_t(0), ~uint64_t(0));
vor(reinterpret_cast<__ubuf__ uint16_t*>(offShift),
reinterpret_cast<__ubuf__ uint16_t*>(offByte),
reinterpret_cast<__ubuf__ uint16_t*>(blkTmp), 1, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(0, ~uint64_t(0));
vgather(reinterpret_cast<__ubuf__ uint32_t*>(totW),
reinterpret_cast<__ubuf__ uint32_t*>(offShift),
static_cast<uint32_t>(reinterpret_cast<uint64_t>(blkW)), 8U, 1U);
pipe_barrier(PIPE_V);
vadds(offShift, offByte, -4, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vmaxs(offShift, offShift, 0, 1, 1, 1, 8, 8, false, false);
pipe_barrier(PIPE_V);
vgather(reinterpret_cast<__ubuf__ uint32_t*>(carry64N),
reinterpret_cast<__ubuf__ uint32_t*>(offShift),
static_cast<uint32_t>(reinterpret_cast<uint64_t>(blkN)), 8U, 1U);
vgather(reinterpret_cast<__ubuf__ uint32_t*>(blkTmp),
reinterpret_cast<__ubuf__ uint32_t*>(offShift),
static_cast<uint32_t>(reinterpret_cast<uint64_t>(blkW)), 8U, 1U);
pipe_barrier(PIPE_V);
const uint64_t firstLaneMask = (blksPerRow == 2U) ? 0x5555555555555555ULL
: ((blksPerRow == 4U) ? 0x1111111111111111ULL
: ((blksPerRow == 8U) ? 0x0101010101010101ULL : 0x0001000100010001ULL));
set_vector_mask(0, firstLaneMask);
vector_dup(carry64N, 0.0f, 1, 1, 1, 8, 8);
vector_dup(blkTmp, 0.0f, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(0, ~uint64_t(0));
vsub(rem64W, totW, blkTmp, 1, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
}
} else {
SyncVToS();
uint32_t h = 0U;
for (; h + 4U <= L2 - 1U; h += 4U) {
const float a0 = k0T[h + 1U], a1 = k0T[h + 2U], a2 = k0T[h + 3U], a3 = k0T[h + 4U];
k0Shift0[h + 0U] = a0; k0Shift0[h + 1U] = a1; k0Shift0[h + 2U] = a2; k0Shift0[h + 3U] = a3;
}
for (; h + 1U < L2; ++h) k0Shift0[h] = k0T[h + 1U];
k0Shift0[L2 - 1U] = k0T[7U * L2 + (L2 - 1U)];
for (uint32_t r = 0U; r < B; ++r) {
const uint32_t bBase = r * blksPerRow;
float runN = 0.0f, runW = 0.0f;
float wPref[16];
for (uint32_t k = 0U; k < blksPerRow; ++k) {
const uint32_t bi = bBase + k;
carry64N[bi] = runN; runN += nT2[7U * L2 + bi];
wPref[k]     = runW; runW += wT2[7U * L2 + bi];
}
for (uint32_t k = 0U; k < blksPerRow; ++k) rem64W[bBase + k] = runW - wPref[k];
}
for (uint32_t b = numBlks; b < L2; ++b) { carry64N[b] = 0.0f; rem64W[b] = 0.0f; }
SyncSToV();
}
const uint64_t k0Base = reinterpret_cast<uint64_t>(k0T);
const uint64_t k0Pitch = static_cast<uint64_t>(L2) * 4ULL;
uint64_t shiftAddrs[8] = {
k0Base + 1ULL * k0Pitch, k0Base + 2ULL * k0Pitch, k0Base + 3ULL * k0Pitch,
k0Base + 4ULL * k0Pitch, k0Base + 5ULL * k0Pitch, k0Base + 6ULL * k0Pitch,
k0Base + 7ULL * k0Pitch, reinterpret_cast<uint64_t>(k0Shift0)
};
VnchwFrom8LanesPtrsB32(carryBuf, shiftAddrs, L_vn);
pipe_barrier(PIPE_V);
vsubrelu(dkT + 7U * L, kT + 7U * L, carryBuf, lReps, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
__ubuf__ float* exN2  = k0T;
__ubuf__ float* remW2 = carryBuf;
vadds(exN2, carry64N, 0.0f, l2Reps, 1, 1, 8, 8);
vadds(remW2, rem64W, 0.0f, l2Reps, 1, 1, 8, 8);
for (uint32_t c = 1U; c < 8U; ++c) {
vadd(exN2 + c * L2, nT2 + (c - 1U) * L2, carry64N, l2Reps, 1, 1, 1, 8, 8, 8);
vsub(remW2 + c * L2, rem64W, wT2 + (c - 1U) * L2, l2Reps, 1, 1, 1, 8, 8, 8);
}
pipe_barrier(PIPE_V);
VnchwFrom8LanesB32(nT2, exN2, L_vn);
VnchwFrom8LanesB32(wT2, remW2, L_vn);
pipe_barrier(PIPE_V);
for (uint32_t c = 0U; c < 8U; ++c) {
vadd(nT + c * L, nT + c * L, nT2, lReps, 1, 1, 1, 8, 8, 8);
vsub(wT + c * L, wT2, wT + c * L, lReps, 1, 1, 1, 8, 8, 8);
}
pipe_barrier(PIPE_V);
}
vmul(dkT, dkT, nT, allVnReps, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
vmul(dkT, dkT, wT, allVnReps, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
vadd(dkT, dkT, dkT + 4U * L, static_cast<uint8_t>(4U * lReps), 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
vadd(dkT, dkT, dkT + 2U * L, static_cast<uint8_t>(2U * lReps), 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
vadd(dkT, dkT, dkT + 1U * L, lReps, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
if constexpr (!IsBatched) {
vcadd(tmpChunkUb, dkT, lReps, 1, 1, 8, 0);
pipe_barrier(PIPE_V);
const uint64_t lMask = (lReps >= 64U) ? ~uint64_t(0) : ((1ULL << lReps) - 1ULL);
set_vector_mask(0, lMask);
vcadd(tmpChunkUb, tmpChunkUb, 1, 1, 1, 8, 0);
set_vector_mask(0, ~uint64_t(0));
SyncVToS();
return tmpChunkUb[0];
} else {
if (lReps < 8U) {
vector_dup(tmpChunkUb, 0.0f, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
}
vcgadd(tmpChunkUb, dkT, lReps, 1, 1, 8);
if (blksPerRow == 1U || blksPerRow == 2U || blksPerRow == 4U || blksPerRow == 8U || blksPerRow == 16U) {
pipe_barrier(PIPE_V);
__ubuf__ float* cur = tmpChunkUb;
__ubuf__ float* alt = tmpChunkUb + 64U;
uint32_t rem = blksPerRow;
while (rem > 1U) {
vcpadd(alt, cur, 1, 1, 1, 8);
pipe_barrier(PIPE_V);
__ubuf__ float* tp = cur; cur = alt; alt = tp;
rem >>= 1;
}
const uint64_t bMask = (B >= 64U) ? ~uint64_t(0) : ((1ULL << B) - 1ULL);
set_vector_mask(0, bMask);
vmuls(outRowLossUb, cur, invC, 1, 1, 1, 8, 8);
set_vector_mask(0, ~uint64_t(0));
SyncVToS();
return 0.0f;
}
SyncVToS();
for (uint32_t r = 0U; r < B; ++r) {
const uint32_t bBase = r * blksPerRow;
float rAcc = 0.0f, rCorr = 0.0f;
for (uint32_t k = 0U; k < blksPerRow; ++k) KahanAdd(rAcc, rCorr, tmpChunkUb[bBase + k]);
outRowLossUb[r] = rAcc * invC;
}
return 0.0f;
}
}
template <uint32_t MaxBlks = 128U>
__aicore__ inline float EvalSortedCore(
__ubuf__ float* keysUb, __ubuf__ int32_t* cntUb, uint32_t cAl64,
__ubuf__ float* bufA, __ubuf__ float* bufB,
__ubuf__ int32_t* offUbOpt, __ubuf__ int32_t* offShiftOpt,
__ubuf__ float* isNonUbOpt, __ubuf__ float* tmpChunkUb, uint32_t chunkCap,
const __gm__ int32_t* nextTRowGm = nullptr, int64_t nextK = 0,
uint32_t nextC = 0U, uint16_t* nextLocalCnt = nullptr)
{
(void)offUbOpt; (void)offShiftOpt; (void)isNonUbOpt; (void)chunkCap;
__ubuf__ uint32_t* u32Cnt = reinterpret_cast<__ubuf__ uint32_t*>(cntUb);
const uint32_t initRuns = cAl64 >> 5;
if (initRuns <= 255U) {
vbitsort(bufA, keysUb, u32Cnt, static_cast<uint8_t>(initRuns));
} else {
vbitsort(bufA, keysUb, u32Cnt, 255U);
vbitsort(bufA + 255U * 64U, keysUb + 255U * 32U, u32Cnt + 255U * 32U, static_cast<uint8_t>(initRuns - 255U));
}
pipe_barrier(PIPE_V);
__ubuf__ float* curSrc = bufA;
__ubuf__ float* curDst = bufB;
uint32_t numRuns = initRuns;
uint32_t runLen = 32U;
uint32_t lastLen = 32U;
while (numRuns > 1U) {
const uint32_t fullGroups = numRuns >> 2;
const uint32_t remRuns = numRuns & 3U;
const uint32_t uniformGroups = (remRuns == 0U && lastLen != runLen) ? (fullGroups - 1U) : fullGroups;
const uint32_t stepF = runLen * 2U;
if (uniformGroups > 0U) {
__ubuf__ float* addr[4] = {curSrc, curSrc + stepF, curSrc + 2U * stepF, curSrc + 3U * stepF};
const uint64_t r64 = static_cast<uint64_t>(runLen);
const uint64_t src1 = r64 | (r64 << 16) | (r64 << 32) | (r64 << 48);
const uint64_t cfg = static_cast<uint64_t>(uniformGroups) | (0xFULL << 8);
vmrgsort4(curDst, addr, src1, cfg);
}
if (remRuns == 0U && lastLen != runLen) {
const uint32_t baseF = uniformGroups * 4U * stepF;
__ubuf__ float* addr[4] = {curSrc + baseF, curSrc + baseF + stepF,
curSrc + baseF + 2U * stepF, curSrc + baseF + 3U * stepF};
const uint64_t r64 = static_cast<uint64_t>(runLen);
const uint64_t src1 = r64 | (r64 << 16) | (r64 << 32) | (static_cast<uint64_t>(lastLen) << 48);
const uint64_t cfg = 1ULL | (0xFULL << 8);
vmrgsort4(curDst + baseF, addr, src1, cfg);
} else if (remRuns >= 2U) {
const uint32_t baseF = fullGroups * 4U * stepF;
__ubuf__ float* addr[4] = {
curSrc + baseF,
curSrc + baseF + stepF,
curSrc + baseF + (remRuns >= 3U ? 2U * stepF : 0U),
curSrc + baseF
};
const uint64_t r64 = static_cast<uint64_t>(runLen);
const uint64_t l64 = static_cast<uint64_t>(lastLen);
const uint64_t src1 = (remRuns == 2U)
? (r64 | (l64 << 16))
: (r64 | (r64 << 16) | (l64 << 32));
const uint64_t cfg = 1ULL | ((remRuns == 2U ? 0x3ULL : 0x7ULL) << 8);
vmrgsort4(curDst + baseF, addr, src1, cfg);
} else if (remRuns == 1U) {
const uint32_t baseF = fullGroups * 4U * stepF;
VecCopyBitsU16(reinterpret_cast<__ubuf__ uint16_t*>(curDst + baseF),
reinterpret_cast<__ubuf__ uint16_t*>(curSrc + baseF), lastLen);
}
pipe_barrier(PIPE_V);
if (remRuns == 0U) {
lastLen = 3U * runLen + lastLen;
numRuns = fullGroups;
} else {
lastLen = (remRuns - 1U) * runLen + lastLen;
numRuns = fullGroups + 1U;
}
runLen <<= 2;
__ubuf__ float* tmpPtr = curSrc;
curSrc = curDst;
curDst = tmpPtr;
}
const uint32_t M_vn = AlignUpU32(cAl64, 512U);
__ubuf__ float* kArr = curDst;
__ubuf__ int32_t* wArrI32 = reinterpret_cast<__ubuf__ int32_t*>(curDst + M_vn);
__ubuf__ uint32_t* srcU32 = reinterpret_cast<__ubuf__ uint32_t*>(curSrc);
set_mask_count();
set_vector_mask(0, static_cast<uint64_t>(cAl64) * 2ULL);
vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(kArr), srcU32, srcU32, 1U, 1U, 1U, 8U, 1U);
vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(wArrI32), srcU32, srcU32, 1U, 1U, 2U, 8U, 1U);
pipe_barrier(PIPE_V);
set_mask_norm();
set_vector_mask(0, ~uint64_t(0));
if (nextTRowGm != nullptr) {
ScanTargetsToLocalCntOnly(nextTRowGm, nextK, nextC, nextLocalCnt);
}
return VnchwAbelPostSort<false>(curDst, curSrc, tmpChunkUb, cAl64, M_vn, 1U, cAl64, 1.0f, nullptr);
}
template <typename T>
static __attribute__((noinline)) __aicore__ float EvalSortedRow(
const __gm__ T* xRowGm, uint32_t C32, __ubuf__ int32_t* countsFullUb,
const __gm__ int32_t* nextTRowGm = nullptr, int64_t nextK = 0, uint16_t* nextLocalCnt = nullptr)
{
__ubuf__ float* bufA       = UbPtr<float>(32768U);
__ubuf__ float* bufB       = UbPtr<float>(98304U);
__ubuf__ float* keysUb     = bufB;
__ubuf__ float* tmpChunkUb = UbPtr<float>(163840U);
const uint32_t cAl64 = AlignUpU32(C32, 64U);
if constexpr (std::is_same<T, float>::value) {
if (C32 < cAl64) { VecDupF32(keysUb, 0.0f, cAl64); SyncVToMTE2(); }
RawLoad1D<float>(keysUb, xRowGm, C32 * 4U);
SyncMTE2ToV();
} else {
__ubuf__ T* xStage = reinterpret_cast<__ubuf__ T*>(bufA);
if (C32 < cAl64) {
VecDupI32(reinterpret_cast<__ubuf__ int32_t*>(xStage), 0, AlignUpU32(cAl64 >> 1, 64U));
SyncVToMTE2();
}
RawLoad1D<T>(xStage, xRowGm, C32 * 2U);
SyncMTE2ToV();
VecConvToF32<T>(keysUb, xStage, cAl64);
pipe_barrier(PIPE_V);
}
set_mask_norm();
set_vector_mask(0, ~uint64_t(0));
const uint8_t allReps = static_cast<uint8_t>(cAl64 >> 6);
vconv_s322f32(bufA, countsFullUb, allReps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vmins(bufA, bufA, 1.0f, allReps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vmuls(bufA, bufA, -1.0f, allReps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vadds(bufA, bufA, 1.0f, allReps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vadd(keysUb, keysUb, bufA, allReps, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
if (C32 < cAl64) {
const uint32_t blkStart = cAl64 - 64U;
const uint32_t inBlk = C32 - blkStart;
set_vector_mask(0, (~uint64_t(0)) << inBlk);
vector_dup(keysUb + blkStart, 0.0f, 1, 1, 1, 8, 8);
vector_dup(countsFullUb + blkStart, -1, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(0, ~uint64_t(0));
}
const uint32_t chunkCap = (cAl64 > 4096U) ? 4096U : cAl64;
return EvalSortedCore<128U>(keysUb, countsFullUb, cAl64, bufA, bufB,
nullptr, nullptr, nullptr, tmpChunkUb, chunkCap,
nextTRowGm, nextK, C32, nextLocalCnt);
}
static __attribute__((noinline)) __aicore__ float EvalSortedRowFromUbSmall(
__ubuf__ float* rawR, __ubuf__ int32_t* cntR, uint32_t C32, uint32_t rowStride)
{
__ubuf__ int32_t* cntCopyUb  = UbPtr<int32_t>(122880U);
__ubuf__ float*   bufA       = UbPtr<float>(126976U);
__ubuf__ float*   bufB       = UbPtr<float>(135168U);
__ubuf__ float*   tmpChunkUb = UbPtr<float>(143360U);
const uint8_t allReps = static_cast<uint8_t>(rowStride >> 6);
SyncSToV();
set_mask_norm();
set_vector_mask(~uint64_t(0), ~uint64_t(0));
vor(reinterpret_cast<__ubuf__ uint16_t*>(cntCopyUb),
reinterpret_cast<__ubuf__ uint16_t*>(cntR),
reinterpret_cast<__ubuf__ uint16_t*>(cntR),
allReps, 1, 1, 1, 8, 8, 8);
set_vector_mask(0, ~uint64_t(0));
vconv_s322f32(bufA, cntR, allReps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vmins(bufA, bufA, 1.0f, allReps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vmuls(bufA, bufA, -1.0f, allReps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vadds(bufA, bufA, 1.0f, allReps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vadd(bufB, rawR, bufA, allReps, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
if (C32 < rowStride) {
SyncVToS();
const float sentKey = bufB[0];
for (uint32_t j = C32; j < rowStride; ++j) {
bufB[j] = sentKey;
cntCopyUb[j] = -1;
}
SyncSToV();
}
return EvalSortedCore<16U>(bufB, cntCopyUb, rowStride, bufA, bufB,
nullptr, nullptr, nullptr, tmpChunkUb, rowStride);
}
static __attribute__((noinline)) __aicore__ void EvalSortedBatchUb(
__ubuf__ float* xRawF32Ub, __ubuf__ int32_t* countsUb,
uint32_t B, uint32_t C32, uint32_t rowStride, float invC,
__ubuf__ float* outRowLossUb)
{
__ubuf__ int32_t* cntCopyUb  = UbPtr<int32_t>(32768U);
__ubuf__ float*   bufA       = UbPtr<float>(49152U);
__ubuf__ float*   bufB       = UbPtr<float>(81920U);
__ubuf__ float*   tmpChunkUb = UbPtr<float>(122880U);
const uint32_t totalAl = B * rowStride;
const uint8_t allReps = static_cast<uint8_t>(totalAl >> 6);
SyncSToV();
set_mask_norm();
set_vector_mask(~uint64_t(0), ~uint64_t(0));
vor(reinterpret_cast<__ubuf__ uint16_t*>(cntCopyUb),
reinterpret_cast<__ubuf__ uint16_t*>(countsUb),
reinterpret_cast<__ubuf__ uint16_t*>(countsUb),
allReps, 1, 1, 1, 8, 8, 8);
set_vector_mask(0, ~uint64_t(0));
vconv_s322f32(bufA, countsUb, allReps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vmins(bufA, bufA, 1.0f, allReps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vmuls(bufA, bufA, -1.0f, allReps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vadds(bufA, bufA, 1.0f, allReps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vadd(bufB, xRawF32Ub, bufA, allReps, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
if (C32 < rowStride) {
const uint32_t blkStart = rowStride - 64U;
const uint32_t inBlk = C32 - blkStart;
set_vector_mask(0, (~uint64_t(0)) << inBlk);
const uint8_t repStride = static_cast<uint8_t>(rowStride >> 3);
vector_dup(bufB + blkStart, 0.0f, static_cast<uint8_t>(B), 1, 1, repStride, 8);
vector_dup(cntCopyUb + blkStart, -1, static_cast<uint8_t>(B), 1, 1, repStride, 8);
pipe_barrier(PIPE_V);
set_vector_mask(0, ~uint64_t(0));
}
__ubuf__ uint32_t* u32Cnt = reinterpret_cast<__ubuf__ uint32_t*>(cntCopyUb);
vbitsort(bufA, bufB, u32Cnt, static_cast<uint8_t>(totalAl >> 5));
pipe_barrier(PIPE_V);
__ubuf__ float* curSrc = bufA;
__ubuf__ float* curDst = bufB;
const uint32_t runsPerRow = rowStride >> 5;
if ((runsPerRow & (runsPerRow - 1U)) == 0U) {
uint32_t numRuns = runsPerRow;
uint32_t runLen = 32U;
while (numRuns > 1U) {
const uint32_t stepF = runLen * 2U;
if (numRuns >= 4U) {
const uint32_t groups = B * (numRuns >> 2);
__ubuf__ float* addr[4] = {curSrc, curSrc + stepF, curSrc + 2U * stepF, curSrc + 3U * stepF};
const uint64_t r64 = static_cast<uint64_t>(runLen);
const uint64_t src1 = r64 | (r64 << 16) | (r64 << 32) | (r64 << 48);
const uint64_t cfg = static_cast<uint64_t>(groups) | (0xFULL << 8);
vmrgsort4(curDst, addr, src1, cfg);
numRuns >>= 2;
runLen <<= 2;
} else {
const uint64_t r64 = static_cast<uint64_t>(runLen);
const uint64_t src1 = r64 | (r64 << 16);
const uint64_t cfg = 1ULL | (0x3ULL << 8);
const uint32_t rowF = rowStride * 2U;
for (uint32_t r = 0U; r < B; ++r) {
__ubuf__ float* rSrc = curSrc + r * rowF;
__ubuf__ float* addr[4] = {rSrc, rSrc + stepF, rSrc, rSrc};
vmrgsort4(curDst + r * rowF, addr, src1, cfg);
}
numRuns = 1U;
runLen <<= 1;
}
pipe_barrier(PIPE_V);
__ubuf__ float* tmp = curSrc; curSrc = curDst; curDst = tmp;
}
} else {
uint32_t numRuns = runsPerRow;
uint32_t runLen = 32U;
uint32_t lastLen = 32U;
while (numRuns > 1U) {
const uint32_t fullGroups = numRuns >> 2;
const uint32_t remRuns = numRuns & 3U;
const uint32_t uniformGroups = (remRuns == 0U && lastLen != runLen) ? (fullGroups - 1U) : fullGroups;
const uint32_t stepF = runLen * 2U;
for (uint32_t r = 0U; r < B; ++r) {
__ubuf__ float* rSrc = curSrc + r * rowStride * 2U;
__ubuf__ float* rDst = curDst + r * rowStride * 2U;
if (uniformGroups > 0U) {
__ubuf__ float* addr[4] = {rSrc, rSrc + stepF, rSrc + 2U * stepF, rSrc + 3U * stepF};
const uint64_t r64 = static_cast<uint64_t>(runLen);
const uint64_t src1 = r64 | (r64 << 16) | (r64 << 32) | (r64 << 48);
const uint64_t cfg = static_cast<uint64_t>(uniformGroups) | (0xFULL << 8);
vmrgsort4(rDst, addr, src1, cfg);
}
if (remRuns == 0U && lastLen != runLen) {
const uint32_t baseF = uniformGroups * 4U * stepF;
__ubuf__ float* addr[4] = {rSrc + baseF, rSrc + baseF + stepF,
rSrc + baseF + 2U * stepF, rSrc + baseF + 3U * stepF};
const uint64_t r64 = static_cast<uint64_t>(runLen);
const uint64_t src1 = r64 | (r64 << 16) | (r64 << 32) | (static_cast<uint64_t>(lastLen) << 48);
const uint64_t cfg = 1ULL | (0xFULL << 8);
vmrgsort4(rDst + baseF, addr, src1, cfg);
} else if (remRuns >= 2U) {
const uint32_t baseF = fullGroups * 4U * stepF;
__ubuf__ float* addr[4] = {
rSrc + baseF, rSrc + baseF + stepF,
rSrc + baseF + (remRuns >= 3U ? 2U * stepF : 0U), rSrc + baseF};
const uint64_t r64 = static_cast<uint64_t>(runLen);
const uint64_t l64 = static_cast<uint64_t>(lastLen);
const uint64_t src1 = (remRuns == 2U)
? (r64 | (l64 << 16)) : (r64 | (r64 << 16) | (l64 << 32));
const uint64_t cfg = 1ULL | ((remRuns == 2U ? 0x3ULL : 0x7ULL) << 8);
vmrgsort4(rDst + baseF, addr, src1, cfg);
} else if (remRuns == 1U) {
const uint32_t baseF = fullGroups * 4U * stepF;
VecCopyBitsU16(reinterpret_cast<__ubuf__ uint16_t*>(rDst + baseF),
reinterpret_cast<__ubuf__ uint16_t*>(rSrc + baseF), lastLen);
}
}
pipe_barrier(PIPE_V);
if (remRuns == 0U) { lastLen = 3U * runLen + lastLen; numRuns = fullGroups; }
else { lastLen = (remRuns - 1U) * runLen + lastLen; numRuns = fullGroups + 1U; }
runLen <<= 2;
__ubuf__ float* tmp = curSrc; curSrc = curDst; curDst = tmp;
}
}
const uint32_t M_vn = AlignUpU32(totalAl, 512U);
__ubuf__ float* kArr = curDst;
__ubuf__ int32_t* wArrI32 = reinterpret_cast<__ubuf__ int32_t*>(curDst + M_vn);
__ubuf__ uint32_t* srcU32 = reinterpret_cast<__ubuf__ uint32_t*>(curSrc);
set_mask_count();
set_vector_mask(0, static_cast<uint64_t>(totalAl) * 2ULL);
vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(kArr), srcU32, srcU32, 1U, 1U, 1U, 8U, 1U);
vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(wArrI32), srcU32, srcU32, 1U, 1U, 2U, 8U, 1U);
pipe_barrier(PIPE_V);
set_mask_norm();
set_vector_mask(0, ~uint64_t(0));
(void)VnchwAbelPostSort<true>(curDst, curSrc, tmpChunkUb, totalAl, M_vn, B, rowStride, invC, outRowLossUb);
}
__aicore__ inline bool IsRowDenseProbe(const __gm__ int32_t* tRow, int64_t K, uint32_t probe)
{
if (K <= static_cast<int64_t>(probe)) return false;
if ((tRow[0] | tRow[1] | tRow[2] | tRow[3]) < 0) return false;
if ((tRow[probe >> 2] | tRow[probe >> 1] | tRow[probe]) < 0) return false;
return true;
}
template <typename T>
static __attribute__((noinline, cold)) __aicore__ void RunTinyColdZero(
__gm__ T* yGm, __gm__ int32_t* cGm, uint32_t totalC, uint32_t yBytes, uint32_t zeroReps)
{
__ubuf__ int32_t* zUb = UbPtr<int32_t>(0U);
set_mask_norm();
set_vector_mask(0, ~uint64_t(0));
vector_dup(zUb, 0, static_cast<uint8_t>(zeroReps), 1, 1, 8, 8);
SyncVToMTE3();
RawStore1D<int32_t>(cGm, zUb, totalC * 4U);
RawStore1D<T>(yGm, reinterpret_cast<__ubuf__ T*>(zUb), yBytes);
pipe_barrier(PIPE_ALL);
}
template <typename T>
static __attribute__((noinline, cold)) __aicore__ void RunMicroColdEmptyN(
__gm__ T* yGm, uint32_t reduction)
{
if (reduction == 0U) return;
__ubuf__ T* yUb = UbPtr<T>(0U);
const float val = (reduction == 1U) ? std::numeric_limits<float>::quiet_NaN() : 0.0f;
StoreScalarYUb<T>(yUb, 0U, val);
SyncSToMTE3();
RawStore1D<T>(yGm, yUb, static_cast<uint32_t>(sizeof(T)));
pipe_barrier(PIPE_ALL);
}
static __attribute__((noinline)) __aicore__ bool ScanDenseToUbSortOnly(
const __gm__ int32_t* tRowGm, int64_t K, uint32_t C32, uint32_t cAl64,
__ubuf__ int32_t* countsFullUb, __ubuf__ int32_t* tTileUb,
uint16_t* localCnt, bool* persistZeroed, bool* mte3Pending = nullptr, bool prescanned = false)
{
(void)tTileUb; (void)localCnt; (void)persistZeroed; (void)prescanned;
__ubuf__ float*   bufA      = UbPtr<float>(32768U);
__ubuf__ float*   bufB      = UbPtr<float>(98304U);
__ubuf__ float*   scratch   = UbPtr<float>(163840U);
__ubuf__ uint8_t* negBits   = UbPtr<uint8_t>(172032U);
__ubuf__ uint8_t* ltCBits   = UbPtr<uint8_t>(172544U);
__ubuf__ uint8_t* loBits    = UbPtr<uint8_t>(173056U);
__ubuf__ uint8_t* vldLoBits = UbPtr<uint8_t>(173568U);
__ubuf__ uint8_t* vldHiBits = UbPtr<uint8_t>(174080U);
__ubuf__ uint8_t* prefBits  = UbPtr<uint8_t>(174592U);
const bool twoHalves = (C32 > 4096U);
const uint32_t loSlots = twoHalves ? 4096U : cAl64;
const uint32_t hiSlots = twoHalves ? (cAl64 - 4096U) : 0U;
bool loInit = false;
bool hiInit = false;
bool anyValid = false;
bool stop = false;
SyncVToMTE2();
for (int64_t base = 0; base < K && !stop; base += 4096) {
if (base > 0 && tRowGm[base] < 0) break;
const uint32_t cLen = static_cast<uint32_t>(MinI64(4096, K - base));
const uint32_t cAl = AlignUpU32(cLen, 64U);
const uint8_t  cReps = static_cast<uint8_t>(cAl >> 6);
__ubuf__ int32_t* tI32 = reinterpret_cast<__ubuf__ int32_t*>(bufB);
__ubuf__ float*   tF32 = bufB + 4096U;
RawLoad1D<int32_t>(tI32, tRowGm + base, cLen * 4U);
SyncMTE2ToV();
set_mask_norm();
set_vector_mask(0, ~uint64_t(0));
vconv_s322f32(tF32, tI32, cReps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vcmpvs_lt(negBits, tF32, 0.0f, cReps, 1, 1, 8, 8);
vcmpvs_lt(ltCBits, tF32, static_cast<float>(static_cast<int32_t>(C32)), cReps, 1, 1, 8, 8);
if (twoHalves) {
vcmpvs_lt(loBits, tF32, 4096.0f, cReps, 1, 1, 8, 8);
}
SyncVToS();
__ubuf__ uint64_t* neg64  = reinterpret_cast<__ubuf__ uint64_t*>(negBits);
__ubuf__ uint64_t* pref64 = reinterpret_cast<__ubuf__ uint64_t*>(prefBits);
uint32_t prefWords = cReps;
uint64_t anyPref = 0ULL;
for (uint32_t w = 0U; w < cReps; ++w) {
const uint32_t rem = cLen - (w << 6);
const uint64_t wMask = (rem >= 64U) ? ~uint64_t(0) : ((1ULL << rem) - 1ULL);
const uint64_t nw = neg64[w];
const uint64_t nb = nw | (~wMask);
uint64_t pref = wMask;
if (nb != 0ULL) {
pref = ((nb & (~nb + 1ULL)) - 1ULL) & wMask;
if ((nw & wMask) != 0ULL) stop = true;
}
pref64[w] = pref;
anyPref |= pref;
if (stop) { prefWords = w + 1U; break; }
}
const uint32_t scanLen = MinU32(cLen, prefWords << 6);
if (anyPref == 0ULL) {
SyncSToMTE2();
continue;
}
SyncSToV();
set_vector_mask(~uint64_t(0), ~uint64_t(0));
vand(reinterpret_cast<__ubuf__ uint16_t*>(vldLoBits),
reinterpret_cast<__ubuf__ uint16_t*>(prefBits),
reinterpret_cast<__ubuf__ uint16_t*>(ltCBits), 2, 1, 1, 1, 8, 8, 8);
if (twoHalves) {
vnot(reinterpret_cast<__ubuf__ uint16_t*>(prefBits),
reinterpret_cast<__ubuf__ uint16_t*>(loBits), 2, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vand(reinterpret_cast<__ubuf__ uint16_t*>(vldHiBits),
reinterpret_cast<__ubuf__ uint16_t*>(vldLoBits),
reinterpret_cast<__ubuf__ uint16_t*>(prefBits), 2, 1, 1, 1, 8, 8, 8);
vand(reinterpret_cast<__ubuf__ uint16_t*>(vldLoBits),
reinterpret_cast<__ubuf__ uint16_t*>(vldLoBits),
reinterpret_cast<__ubuf__ uint16_t*>(loBits), 2, 1, 1, 1, 8, 8, 8);
}
pipe_barrier(PIPE_V);
set_vector_mask(0, ~uint64_t(0));
if (!twoHalves) {
set_mask_count();
set_vector_mask(0, static_cast<uint64_t>(scanLen));
vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(bufA),
reinterpret_cast<__ubuf__ uint32_t*>(tF32),
reinterpret_cast<__ubuf__ uint32_t*>(vldLoBits), 1U, 1U, 0U, 8U, 0U);
SyncVToS();
const uint32_t nV = static_cast<uint32_t>(get_rsvd_cnt());
set_mask_norm();
set_vector_mask(0, ~uint64_t(0));
if (nV > 0U) {
anyValid = true;
if (mte3Pending != nullptr && *mte3Pending) {
wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
*mte3Pending = false;
}
const uint8_t vR = static_cast<uint8_t>(AlignUpU32(nV, 64U) >> 6);
vmuls(bufA, bufA, -1.0f, vR, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vadds(bufA, bufA, static_cast<float>(static_cast<int32_t>(loSlots - 1U)), vR, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
PipeVHistCore(countsFullUb, nV, loSlots, loInit, bufA, bufB, scratch);
loInit = true;
}
} else {
uint32_t nHi = 0U;
const bool canStashHi = !hiInit;
if (canStashHi) {
if (mte3Pending != nullptr && *mte3Pending) {
wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
*mte3Pending = false;
}
set_mask_count();
set_vector_mask(0, static_cast<uint64_t>(scanLen));
vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(countsFullUb + 4096U),
reinterpret_cast<__ubuf__ uint32_t*>(tF32),
reinterpret_cast<__ubuf__ uint32_t*>(vldHiBits), 1U, 1U, 0U, 8U, 0U);
SyncVToS();
nHi = static_cast<uint32_t>(get_rsvd_cnt());
set_mask_norm();
set_vector_mask(0, ~uint64_t(0));
}
set_mask_count();
set_vector_mask(0, static_cast<uint64_t>(scanLen));
vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(bufA),
reinterpret_cast<__ubuf__ uint32_t*>(tF32),
reinterpret_cast<__ubuf__ uint32_t*>(vldLoBits), 1U, 1U, 0U, 8U, 0U);
SyncVToS();
const uint32_t nLo = static_cast<uint32_t>(get_rsvd_cnt());
set_mask_norm();
set_vector_mask(0, ~uint64_t(0));
if (nLo > 0U) {
anyValid = true;
if (mte3Pending != nullptr && *mte3Pending) {
wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
*mte3Pending = false;
}
const uint8_t loR = static_cast<uint8_t>(AlignUpU32(nLo, 64U) >> 6);
vmuls(bufA, bufA, -1.0f, loR, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vadds(bufA, bufA, 4095.0f, loR, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
PipeVHistCore(countsFullUb, nLo, 4096U, loInit, bufA, bufB, scratch);
loInit = true;
}
if (canStashHi) {
if (nHi > 0U) {
anyValid = true;
const uint8_t hiR = static_cast<uint8_t>(AlignUpU32(nHi, 64U) >> 6);
vmuls(bufA, reinterpret_cast<__ubuf__ float*>(countsFullUb + 4096U), -1.0f, hiR, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vadds(bufA, bufA, static_cast<float>(static_cast<int32_t>(hiSlots - 1U + 4096U)), hiR, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
PipeVHistCore(countsFullUb + 4096U, nHi, hiSlots, hiInit, bufA, bufB, scratch);
hiInit = true;
}
} else {
if (nLo > 0U) {
SyncVToMTE2();
RawLoad1D<int32_t>(tI32, tRowGm + base, cLen * 4U);
SyncMTE2ToV();
vconv_s322f32(tF32, tI32, static_cast<uint8_t>(prefWords), 1, 1, 8, 8);
pipe_barrier(PIPE_V);
}
set_mask_count();
set_vector_mask(0, static_cast<uint64_t>(scanLen));
vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(bufA),
reinterpret_cast<__ubuf__ uint32_t*>(tF32),
reinterpret_cast<__ubuf__ uint32_t*>(vldHiBits), 1U, 1U, 0U, 8U, 0U);
SyncVToS();
nHi = static_cast<uint32_t>(get_rsvd_cnt());
set_mask_norm();
set_vector_mask(0, ~uint64_t(0));
if (nHi > 0U) {
anyValid = true;
const uint8_t hiR = static_cast<uint8_t>(AlignUpU32(nHi, 64U) >> 6);
vmuls(bufA, bufA, -1.0f, hiR, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vadds(bufA, bufA, static_cast<float>(static_cast<int32_t>(hiSlots - 1U + 4096U)), hiR, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
PipeVHistCore(countsFullUb + 4096U, nHi, hiSlots, hiInit, bufA, bufB, scratch);
hiInit = true;
}
}
}
SyncVToMTE2();
}
if (mte3Pending != nullptr && *mte3Pending) {
wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
*mte3Pending = false;
}
if (!loInit) { VecDupI32(countsFullUb, 0, loSlots); pipe_barrier(PIPE_V); }
if (twoHalves && !hiInit) { VecDupI32(countsFullUb + 4096U, 0, hiSlots); pipe_barrier(PIPE_V); }
return anyValid;
}
template <typename T, bool EnableSort = false>
__aicore__ inline float EvalResidentWide(
const __gm__ T* xRowGm, uint32_t C32,
uint32_t cStart, uint32_t cEnd,
const UbScanRes& scan,
const uint16_t* stackLbl,
uint32_t tStart, uint32_t tEnd,
__ubuf__ int32_t* countsFullUb,
__ubuf__ float* plusUb,
__ubuf__ float* acc0Ub, __ubuf__ float* acc1Ub,
__ubuf__ float* t0Ub, __ubuf__ float* t1Ub, __ubuf__ float* t2Ub, __ubuf__ float* t3Ub,
__ubuf__ float* workUb)
{
if (cStart >= cEnd || scan.validCount == 0U || scan.uniqueCount >= C32 || tStart >= tEnd) {
return 0.0f;
}
if constexpr (EnableSort) {
if ((scan.overflow || (C32 <= 4096U && C32 >= 96U && scan.uniqueCount >= 56U)) &&
cStart == 0U && cEnd == C32 && C32 <= 8192U &&
tStart == 0U && tEnd == scan.uniqueCount) {
return EvalSortedRow<T>(xRowGm, C32, countsFullUb);
}
}
float sBuf[MML_TGT_BATCH];
float wBuf[MML_TGT_BATCH];
float totalSum = 0.0f;
float totalCorr = 0.0f;
if (!scan.overflow) {
const uint32_t nTgt = tEnd - tStart;
const uint32_t pre0 = MinU32(8U, nTgt);
for (uint32_t i = 0U; i < pre0; ++i) {
PreloadGmPtr(xRowGm + stackLbl[tStart + i]);
}
for (uint32_t i = 0U; i < nTgt; ++i) {
if (i + 8U < nTgt) {
PreloadGmPtr(xRowGm + stackLbl[tStart + i + 8U]);
}
const uint32_t lbl = static_cast<uint32_t>(stackLbl[tStart + i]);
sBuf[i] = -LoadScalarX<T>(xRowGm, static_cast<int64_t>(lbl));
wBuf[i] = scan.hasDup ? static_cast<float>(countsFullUb[lbl]) : 1.0f;
}
for (uint32_t s = cStart; s < cEnd; s += MML_STRIPE_CAP) {
const uint32_t len = MinU32(MML_STRIPE_CAP, cEnd - s);
const uint32_t lenAl = AlignUpU32(len, 64U);
LoadXStripeToPlus<T>(plusUb, reinterpret_cast<__ubuf__ T*>(t3Ub), xRowGm + s, len, lenAl);
VecDupF32(acc0Ub, 0.0f, lenAl);
VecDupF32(acc1Ub, 0.0f, lenAl);
pipe_barrier(PIPE_V);
if (!scan.hasDup) {
VecAccumulate4WayStack<true>(plusUb, acc0Ub, acc1Ub, t0Ub, t1Ub, t2Ub, t3Ub,
sBuf, wBuf, nTgt, lenAl);
} else {
VecAccumulate4WayStack<false>(plusUb, acc0Ub, acc1Ub, t0Ub, t1Ub, t2Ub, t3Ub,
sBuf, wBuf, nTgt, lenAl);
}
VecBuildMaskAndMulAcc(acc0Ub, acc1Ub, t2Ub, countsFullUb + s, len, lenAl);
const float stSum = VecReduceSumStripe(workUb, acc0Ub, lenAl);
KahanAdd(totalSum, totalCorr, stSum);
}
return totalSum;
}
const uint32_t nSubTgt = tEnd - tStart;
if (nSubTgt <= 1024U) {
__ubuf__ float* sCacheUb = UbPtr<float>(131072U);
__ubuf__ float* wCacheUb = UbPtr<float>(135168U);
uint16_t lblTmp[1024];
uint32_t seenIdx = 0U;
uint32_t outIdx = 0U;
uint32_t l = 0U;
for (; l + 8U <= C32 && seenIdx < tEnd; l += 8U) {
const int32_t c0 = countsFullUb[l + 0U], c1 = countsFullUb[l + 1U];
const int32_t c2 = countsFullUb[l + 2U], c3 = countsFullUb[l + 3U];
const int32_t c4 = countsFullUb[l + 4U], c5 = countsFullUb[l + 5U];
const int32_t c6 = countsFullUb[l + 6U], c7 = countsFullUb[l + 7U];
const int32_t cs[8] = {c0, c1, c2, c3, c4, c5, c6, c7};
for (uint32_t j = 0U; j < 8U && seenIdx < tEnd; ++j) {
if (cs[j] > 0) {
if (seenIdx >= tStart) {
lblTmp[outIdx] = static_cast<uint16_t>(l + j);
wCacheUb[outIdx] = static_cast<float>(cs[j]);
++outIdx;
}
++seenIdx;
}
}
}
for (; l < C32 && seenIdx < tEnd; ++l) {
const int32_t cnt = countsFullUb[l];
if (cnt > 0) {
if (seenIdx >= tStart) {
lblTmp[outIdx] = static_cast<uint16_t>(l);
wCacheUb[outIdx] = static_cast<float>(cnt);
++outIdx;
}
++seenIdx;
}
}
const uint32_t pre0 = MinU32(8U, outIdx);
for (uint32_t i = 0U; i < pre0; ++i) {
PreloadGmPtr(xRowGm + lblTmp[i]);
}
for (uint32_t i = 0U; i < outIdx; ++i) {
if (i + 8U < outIdx) {
PreloadGmPtr(xRowGm + lblTmp[i + 8U]);
}
sCacheUb[i] = -LoadScalarX<T>(xRowGm, static_cast<int64_t>(lblTmp[i]));
}
for (uint32_t s = cStart; s < cEnd; s += MML_STRIPE_CAP) {
const uint32_t len = MinU32(MML_STRIPE_CAP, cEnd - s);
const uint32_t lenAl = AlignUpU32(len, 64U);
LoadXStripeToPlus<T>(plusUb, reinterpret_cast<__ubuf__ T*>(t3Ub), xRowGm + s, len, lenAl);
VecDupF32(acc0Ub, 0.0f, lenAl);
VecDupF32(acc1Ub, 0.0f, lenAl);
pipe_barrier(PIPE_V);
for (uint32_t off = 0U; off < outIdx; off += MML_TGT_BATCH) {
const uint32_t cur = MinU32(MML_TGT_BATCH, outIdx - off);
uint32_t q = 0U;
for (; q + 4U <= cur; q += 4U) {
const float s0 = sCacheUb[off + q + 0U], s1 = sCacheUb[off + q + 1U];
const float s2 = sCacheUb[off + q + 2U], s3 = sCacheUb[off + q + 3U];
const float w0 = wCacheUb[off + q + 0U], w1 = wCacheUb[off + q + 1U];
const float w2 = wCacheUb[off + q + 2U], w3 = wCacheUb[off + q + 3U];
sBuf[q + 0U] = s0; sBuf[q + 1U] = s1; sBuf[q + 2U] = s2; sBuf[q + 3U] = s3;
wBuf[q + 0U] = w0; wBuf[q + 1U] = w1; wBuf[q + 2U] = w2; wBuf[q + 3U] = w3;
}
for (; q < cur; ++q) { sBuf[q] = sCacheUb[off + q]; wBuf[q] = wCacheUb[off + q]; }
VecAccumulate4WayStack<false>(plusUb, acc0Ub, acc1Ub, t0Ub, t1Ub, t2Ub, t3Ub,
sBuf, wBuf, cur, lenAl);
}
VecBuildMaskAndMulAcc(acc0Ub, acc1Ub, t2Ub, countsFullUb + s, len, lenAl);
const float stSum = VecReduceSumStripe(workUb, acc0Ub, lenAl);
KahanAdd(totalSum, totalCorr, stSum);
}
return totalSum;
}
for (uint32_t s = cStart; s < cEnd; s += MML_STRIPE_CAP) {
const uint32_t len = MinU32(MML_STRIPE_CAP, cEnd - s);
const uint32_t lenAl = AlignUpU32(len, 64U);
LoadXStripeToPlus<T>(plusUb, reinterpret_cast<__ubuf__ T*>(t3Ub), xRowGm + s, len, lenAl);
VecDupF32(acc0Ub, 0.0f, lenAl);
VecDupF32(acc1Ub, 0.0f, lenAl);
pipe_barrier(PIPE_V);
uint32_t seenIdx = 0U;
uint32_t chunkN = 0U;
for (uint32_t l = 0U; l < C32; ++l) {
const int32_t cnt = countsFullUb[l];
if (cnt <= 0) continue;
if (seenIdx >= tStart && seenIdx < tEnd) {
sBuf[chunkN] = -LoadScalarX<T>(xRowGm, static_cast<int64_t>(l));
wBuf[chunkN] = static_cast<float>(cnt);
++chunkN;
if (chunkN == MML_TGT_BATCH) {
VecAccumulate4WayStack<false>(plusUb, acc0Ub, acc1Ub, t0Ub, t1Ub, t2Ub, t3Ub,
sBuf, wBuf, chunkN, lenAl);
chunkN = 0U;
}
}
++seenIdx;
if (seenIdx >= tEnd) break;
}
if (chunkN > 0U) {
VecAccumulate4WayStack<false>(plusUb, acc0Ub, acc1Ub, t0Ub, t1Ub, t2Ub, t3Ub,
sBuf, wBuf, chunkN, lenAl);
}
VecBuildMaskAndMulAcc(acc0Ub, acc1Ub, t2Ub, countsFullUb + s, len, lenAl);
const float stSum = VecReduceSumStripe(workUb, acc0Ub, lenAl);
KahanAdd(totalSum, totalCorr, stSum);
}
return totalSum;
}
static __attribute__((noinline)) __aicore__ void StoreBatchCountsSeamSlowNoInline(
__gm__ int32_t* cGm, __ubuf__ int32_t* countsUb,
int64_t r0, uint32_t B, uint32_t C, uint32_t rowStride,
uint32_t ubGapBlksC, bool fromPipeV, int64_t rBeg, int64_t rEnd,
__ubuf__ int32_t* shiftRowUb, __ubuf__ int32_t* seamTmpUb)
{
const int64_t c64 = static_cast<int64_t>(C);
const int64_t blkGmStart = rBeg * c64;
const int64_t blkGmEnd   = rEnd * c64;
const uint32_t headCnt   = static_cast<uint32_t>(AlignUpI64(blkGmStart, 8) - blkGmStart);
const uint32_t tailCnt   = static_cast<uint32_t>(blkGmEnd - (blkGmEnd & ~7LL));
const bool isFirst = (r0 == rBeg) && (headCnt > 0U);
const bool isLast  = (r0 + static_cast<int64_t>(B) == rEnd) && (tailCnt > 0U);
if (!isFirst && !isLast) {
if (fromPipeV) SyncVToMTE3();
else SyncSToMTE3();
if (B == 1U) RawStore1D<int32_t>(cGm + r0 * c64, countsUb, C * 4U);
else RawStore2D<int32_t>(cGm + r0 * c64, countsUb, static_cast<uint16_t>(B), C * 4U, ubGapBlksC);
return;
}
if (fromPipeV) SyncVToS();
if (B == 1U) {
if (isFirst) {
for (uint32_t i = 0U; i < headCnt; ++i) seamTmpUb[i] = countsUb[i];
}
if (isLast) {
const uint32_t tailOff = C - tailCnt;
for (uint32_t i = 0U; i < tailCnt; ++i) seamTmpUb[8U + i] = countsUb[tailOff + i];
}
const uint32_t rowStart = isFirst ? headCnt : 0U;
const uint32_t rowEnd   = C - (isLast ? tailCnt : 0U);
const uint32_t storeLen = rowEnd - rowStart;
if (rowStart > 0U) {
uint32_t i = 0U;
for (; i + 8U <= storeLen; i += 8U) {
const int32_t v0 = countsUb[rowStart + i + 0U];
const int32_t v1 = countsUb[rowStart + i + 1U];
const int32_t v2 = countsUb[rowStart + i + 2U];
const int32_t v3 = countsUb[rowStart + i + 3U];
const int32_t v4 = countsUb[rowStart + i + 4U];
const int32_t v5 = countsUb[rowStart + i + 5U];
const int32_t v6 = countsUb[rowStart + i + 6U];
const int32_t v7 = countsUb[rowStart + i + 7U];
shiftRowUb[i + 0U] = v0; shiftRowUb[i + 1U] = v1;
shiftRowUb[i + 2U] = v2; shiftRowUb[i + 3U] = v3;
shiftRowUb[i + 4U] = v4; shiftRowUb[i + 5U] = v5;
shiftRowUb[i + 6U] = v6; shiftRowUb[i + 7U] = v7;
}
for (; i < storeLen; ++i) shiftRowUb[i] = countsUb[rowStart + i];
SyncSToMTE3();
RawStore1D<int32_t>(cGm + r0 * c64 + static_cast<int64_t>(rowStart), shiftRowUb, storeLen * 4U);
} else {
SyncSToMTE3();
RawStore1D<int32_t>(cGm + r0 * c64, countsUb, storeLen * 4U);
}
return;
}
if (isFirst) {
for (uint32_t i = 0U; i < headCnt; ++i) seamTmpUb[i] = countsUb[i];
const uint32_t storeLen0 = C - headCnt;
uint32_t i = 0U;
for (; i + 8U <= storeLen0; i += 8U) {
const int32_t v0 = countsUb[headCnt + i + 0U];
const int32_t v1 = countsUb[headCnt + i + 1U];
const int32_t v2 = countsUb[headCnt + i + 2U];
const int32_t v3 = countsUb[headCnt + i + 3U];
const int32_t v4 = countsUb[headCnt + i + 4U];
const int32_t v5 = countsUb[headCnt + i + 5U];
const int32_t v6 = countsUb[headCnt + i + 6U];
const int32_t v7 = countsUb[headCnt + i + 7U];
shiftRowUb[i + 0U] = v0; shiftRowUb[i + 1U] = v1;
shiftRowUb[i + 2U] = v2; shiftRowUb[i + 3U] = v3;
shiftRowUb[i + 4U] = v4; shiftRowUb[i + 5U] = v5;
shiftRowUb[i + 6U] = v6; shiftRowUb[i + 7U] = v7;
}
for (; i < storeLen0; ++i) shiftRowUb[i] = countsUb[headCnt + i];
}
if (isLast) {
const uint32_t lastOff = (B - 1U) * rowStride + (C - tailCnt);
for (uint32_t i = 0U; i < tailCnt; ++i) seamTmpUb[8U + i] = countsUb[lastOff + i];
}
SyncSToMTE3();
bool issued = false;
if (isFirst) {
RawStore1D<int32_t>(cGm + r0 * c64 + static_cast<int64_t>(headCnt), shiftRowUb, (C - headCnt) * 4U);
issued = true;
}
const uint32_t midBeg = isFirst ? 1U : 0U;
const uint32_t midEnd = isLast ? (B - 1U) : B;
const uint32_t midCnt = midEnd - midBeg;
if (midCnt > 0U) {
if (issued) pipe_barrier(PIPE_MTE3);
if (midCnt == 1U) {
RawStore1D<int32_t>(cGm + (r0 + static_cast<int64_t>(midBeg)) * c64,
countsUb + midBeg * rowStride, C * 4U);
} else {
RawStore2D<int32_t>(cGm + (r0 + static_cast<int64_t>(midBeg)) * c64,
countsUb + midBeg * rowStride, static_cast<uint16_t>(midCnt), C * 4U, ubGapBlksC);
}
issued = true;
}
if (isLast) {
if (issued) pipe_barrier(PIPE_MTE3);
RawStore1D<int32_t>(cGm + (r0 + static_cast<int64_t>(B - 1U)) * c64,
countsUb + (B - 1U) * rowStride, (C - tailCnt) * 4U);
}
}
template <bool FromPipeV>
__aicore__ inline void StoreBatchCountsSeamSafe(
__gm__ int32_t* cGm, __ubuf__ int32_t* countsUb,
int64_t r0, uint32_t B, uint32_t C, uint32_t rowStride,
uint32_t cStoreStride, bool needSeam, int64_t rBeg, int64_t rEnd,
__ubuf__ int32_t* shiftRowUb, __ubuf__ int32_t* seamTmpUb)
{
const uint32_t effC = (cStoreStride != 0U) ? cStoreStride : C;
const uint32_t lenBytesC = effC * 4U;
const uint32_t lenBlksC = (lenBytesC + 31U) >> 5;
const uint32_t rowBlksC = (rowStride * 4U) >> 5;
const uint32_t ubGapBlksC = rowBlksC - lenBlksC;
if (__builtin_expect(needSeam, 0)) {
StoreBatchCountsSeamSlowNoInline(cGm, countsUb, r0, B, C, rowStride, ubGapBlksC,
FromPipeV, rBeg, rEnd, shiftRowUb, seamTmpUb);
return;
}
if constexpr (FromPipeV) SyncVToMTE3();
else SyncSToMTE3();
if (B == 1U) RawStore1D<int32_t>(cGm + r0 * static_cast<int64_t>(effC), countsUb, lenBytesC);
else RawStore2D<int32_t>(cGm + r0 * static_cast<int64_t>(effC), countsUb,
static_cast<uint16_t>(B), lenBytesC, ubGapBlksC);
}
static __attribute__((noinline)) __aicore__ void ScanAndEvalSortedBatchNoInline(
const __gm__ int32_t* tGm, __gm__ int32_t* cGm,
__ubuf__ float* xRawF32Ub, __ubuf__ int32_t* countsUb,
__ubuf__ int32_t* tTileUb, __ubuf__ float* workUb,
uint16_t* localCnt, uint16_t* touched, int64_t r0, uint32_t B, uint32_t C, int64_t K,
uint32_t rowStride, float invC, bool allTPreloaded, uint32_t cStoreStride = 0U,
bool needSeam = false, int64_t rBeg = 0, int64_t rEnd = 0,
__ubuf__ int32_t* shiftRowUb = nullptr, __ubuf__ int32_t* seamTmpUb = nullptr)
{
(void)tTileUb;
(void)touched;
__ubuf__ int16_t* cnt16Ub   = UbPtr<int16_t>(32768U);
__ubuf__ float*   cntF32Tmp = UbPtr<float>(49152U);
__ubuf__ int32_t* cntAddTmp = UbPtr<int32_t>(65536U);
const uint32_t nQ = rowStride >> 2;
uint64_t* lc64 = reinterpret_cast<uint64_t*>(localCnt);
if (K <= 32767) {
const uint32_t k32 = static_cast<uint32_t>(K);
if (!allTPreloaded && B >= 2U) {
PreloadGmBounded(tGm + (r0 + 1) * K, MinU32(k32 * 4U, 256U));
}
uint64_t batchOr = 0ULL;
for (uint32_t r = 0U; r < B; ++r) {
const __gm__ int32_t* tRowGm = tGm + (r0 + static_cast<int64_t>(r)) * K;
if (!allTPreloaded && (r + 2U < B)) {
PreloadGmBounded(tRowGm + 2 * K, MinU32(k32 * 4U, 256U));
}
uint32_t p = 0U;
if ((reinterpret_cast<uint64_t>(tRowGm) & 7ULL) == 0ULL) {
const __gm__ uint64_t* t64 = reinterpret_cast<const __gm__ uint64_t*>(tRowGm);
const uint32_t nPairs = k32 >> 1;
uint32_t q = 0U;
for (; q + 4U <= nPairs; q += 4U) {
if (((q & 7U) == 0U) && (q + 32U < nPairs)) PreloadGmPtr(t64 + q + 32U);
const uint64_t v0 = t64[q + 0U];
const uint64_t v1 = t64[q + 1U];
const uint64_t v2 = t64[q + 2U];
const uint64_t v3 = t64[q + 3U];
if (((v0 | v1 | v2 | v3) & 0x8000000080000000ULL) != 0ULL) break;
const uint32_t u0 = static_cast<uint32_t>(v0);
const uint32_t u1 = static_cast<uint32_t>(v0 >> 32);
const uint32_t u2 = static_cast<uint32_t>(v1);
const uint32_t u3 = static_cast<uint32_t>(v1 >> 32);
const uint32_t u4 = static_cast<uint32_t>(v2);
const uint32_t u5 = static_cast<uint32_t>(v2 >> 32);
const uint32_t u6 = static_cast<uint32_t>(v3);
const uint32_t u7 = static_cast<uint32_t>(v3 >> 32);
++localCnt[(u0 < C) ? u0 : 1024U];
++localCnt[(u1 < C) ? u1 : 1024U];
++localCnt[(u2 < C) ? u2 : 1024U];
++localCnt[(u3 < C) ? u3 : 1024U];
++localCnt[(u4 < C) ? u4 : 1024U];
++localCnt[(u5 < C) ? u5 : 1024U];
++localCnt[(u6 < C) ? u6 : 1024U];
++localCnt[(u7 < C) ? u7 : 1024U];
}
p = q << 1;
} else {
for (; p + 4U <= k32; p += 4U) {
if (((p & 15U) == 0U) && (p + 64U < k32)) PreloadGmPtr(tRowGm + p + 64U);
const int32_t l0 = tRowGm[p + 0U];
const int32_t l1 = tRowGm[p + 1U];
const int32_t l2 = tRowGm[p + 2U];
const int32_t l3 = tRowGm[p + 3U];
if ((l0 | l1 | l2 | l3) < 0) break;
const uint32_t u0 = static_cast<uint32_t>(l0);
const uint32_t u1 = static_cast<uint32_t>(l1);
const uint32_t u2 = static_cast<uint32_t>(l2);
const uint32_t u3 = static_cast<uint32_t>(l3);
++localCnt[(u0 < C) ? u0 : 1024U];
++localCnt[(u1 < C) ? u1 : 1024U];
++localCnt[(u2 < C) ? u2 : 1024U];
++localCnt[(u3 < C) ? u3 : 1024U];
}
}
for (; p < k32; ++p) {
const int32_t lbl = tRowGm[p];
if (lbl < 0) break;
const uint32_t uLbl = static_cast<uint32_t>(lbl);
if (uLbl < C) ++localCnt[uLbl];
}
__ubuf__ uint64_t* dst64 = reinterpret_cast<__ubuf__ uint64_t*>(cnt16Ub + r * rowStride);
if (r + 1U < B) {
uint32_t q = 0U;
for (; q + 4U <= nQ; q += 4U) {
const uint64_t a0 = lc64[q + 0U]; lc64[q + 0U] = 0ULL;
const uint64_t a1 = lc64[q + 1U]; lc64[q + 1U] = 0ULL;
const uint64_t a2 = lc64[q + 2U]; lc64[q + 2U] = 0ULL;
const uint64_t a3 = lc64[q + 3U]; lc64[q + 3U] = 0ULL;
batchOr |= a0 | a1 | a2 | a3;
dst64[q + 0U] = a0; dst64[q + 1U] = a1;
dst64[q + 2U] = a2; dst64[q + 3U] = a3;
}
for (; q < nQ; ++q) { const uint64_t a0 = lc64[q]; batchOr |= a0; dst64[q] = a0; lc64[q] = 0ULL; }
} else {
uint32_t q = 0U;
for (; q + 4U <= nQ; q += 4U) {
const uint64_t a0 = lc64[q + 0U], a1 = lc64[q + 1U], a2 = lc64[q + 2U], a3 = lc64[q + 3U];
batchOr |= a0 | a1 | a2 | a3;
dst64[q + 0U] = a0; dst64[q + 1U] = a1;
dst64[q + 2U] = a2; dst64[q + 3U] = a3;
}
for (; q < nQ; ++q) { const uint64_t a0 = lc64[q]; batchOr |= a0; dst64[q] = a0; }
}
}
if (batchOr == 0ULL) {
StoreBatchCountsSeamSafe<true>(cGm, countsUb, r0, B, C, rowStride, cStoreStride,
needSeam, rBeg, rEnd, shiftRowUb, seamTmpUb);
for (uint32_t r = 0U; r < B; ++r) workUb[r] = 0.0f;
return;
}
SyncSToV();
set_mask_norm();
set_vector_mask(0, ~uint64_t(0));
const uint8_t allReps = static_cast<uint8_t>((B * rowStride) >> 6);
vconv_s162f32(cntF32Tmp, cnt16Ub, allReps, 1, 1, 8, 4);
pipe_barrier(PIPE_V);
vconv_f322s32r(countsUb, cntF32Tmp, allReps, 1, 1, 8, 8);
StoreBatchCountsSeamSafe<true>(cGm, countsUb, r0, B, C, rowStride, cStoreStride,
needSeam, rBeg, rEnd, shiftRowUb, seamTmpUb);
pipe_barrier(PIPE_V);
EvalSortedBatchUb(xRawF32Ub, countsUb, B, C, rowStride, invC, workUb);
return;
}
const uint8_t rowReps = static_cast<uint8_t>(rowStride >> 6);
__ubuf__ uint64_t* dst64 = reinterpret_cast<__ubuf__ uint64_t*>(cnt16Ub);
for (uint32_t r = 0U; r < B; ++r) {
__ubuf__ int32_t* cntR = countsUb + r * rowStride;
const __gm__ int32_t* tRowGm = tGm + (r0 + static_cast<int64_t>(r)) * K;
bool stp = false;
for (int64_t base = 0; base < K && !stp; base += 28000) {
const uint32_t cLen = static_cast<uint32_t>(MinI64(28000, K - base));
const __gm__ int32_t* tBase = tRowGm + base;
PreloadGmBounded(tBase, MinU32(cLen * 4U, 256U));
uint32_t p = 0U;
if ((reinterpret_cast<uint64_t>(tBase) & 7ULL) == 0ULL) {
const __gm__ uint64_t* t64 = reinterpret_cast<const __gm__ uint64_t*>(tBase);
const uint32_t nPairs = cLen >> 1;
uint32_t q = 0U;
for (; q + 4U <= nPairs; q += 4U) {
if (((q & 7U) == 0U) && (q + 32U < nPairs)) PreloadGmPtr(t64 + q + 32U);
const uint64_t v0 = t64[q + 0U];
const uint64_t v1 = t64[q + 1U];
const uint64_t v2 = t64[q + 2U];
const uint64_t v3 = t64[q + 3U];
if (((v0 | v1 | v2 | v3) & 0x8000000080000000ULL) != 0ULL) break;
const uint32_t u0 = static_cast<uint32_t>(v0);
const uint32_t u1 = static_cast<uint32_t>(v0 >> 32);
const uint32_t u2 = static_cast<uint32_t>(v1);
const uint32_t u3 = static_cast<uint32_t>(v1 >> 32);
const uint32_t u4 = static_cast<uint32_t>(v2);
const uint32_t u5 = static_cast<uint32_t>(v2 >> 32);
const uint32_t u6 = static_cast<uint32_t>(v3);
const uint32_t u7 = static_cast<uint32_t>(v3 >> 32);
++localCnt[(u0 < C) ? u0 : 1024U];
++localCnt[(u1 < C) ? u1 : 1024U];
++localCnt[(u2 < C) ? u2 : 1024U];
++localCnt[(u3 < C) ? u3 : 1024U];
++localCnt[(u4 < C) ? u4 : 1024U];
++localCnt[(u5 < C) ? u5 : 1024U];
++localCnt[(u6 < C) ? u6 : 1024U];
++localCnt[(u7 < C) ? u7 : 1024U];
}
p = q << 1;
}
for (; p < cLen; ++p) {
const int32_t lbl = tBase[p];
if (lbl < 0) { stp = true; break; }
const uint32_t uLbl = static_cast<uint32_t>(lbl);
if (uLbl < C) ++localCnt[uLbl];
}
uint32_t q = 0U;
for (; q + 4U <= nQ; q += 4U) {
const uint64_t a0 = lc64[q + 0U]; lc64[q + 0U] = 0ULL;
const uint64_t a1 = lc64[q + 1U]; lc64[q + 1U] = 0ULL;
const uint64_t a2 = lc64[q + 2U]; lc64[q + 2U] = 0ULL;
const uint64_t a3 = lc64[q + 3U]; lc64[q + 3U] = 0ULL;
dst64[q + 0U] = a0; dst64[q + 1U] = a1;
dst64[q + 2U] = a2; dst64[q + 3U] = a3;
}
for (; q < nQ; ++q) { dst64[q] = lc64[q]; lc64[q] = 0ULL; }
SyncSToV();
set_mask_norm();
set_vector_mask(0, ~uint64_t(0));
vconv_s162f32(cntF32Tmp, cnt16Ub, rowReps, 1, 1, 8, 4);
pipe_barrier(PIPE_V);
vconv_f322s32r(cntAddTmp, cntF32Tmp, rowReps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vadd(cntR, cntR, cntAddTmp, rowReps, 1, 1, 1, 8, 8, 8);
SyncVToS();
}
}
StoreBatchCountsSeamSafe<true>(cGm, countsUb, r0, B, C, rowStride, cStoreStride,
needSeam, rBeg, rEnd, shiftRowUb, seamTmpUb);
pipe_barrier(PIPE_V);
EvalSortedBatchUb(xRawF32Ub, countsUb, B, C, rowStride, invC, workUb);
}
template <typename T>
static __attribute__((noinline)) __aicore__ void PipeVHistAndEvalBatchNoInline(
const __gm__ T* xGm, const __gm__ int32_t* tGm, __gm__ int32_t* cGm,
int64_t r0, uint32_t B, uint32_t C, uint32_t K32, uint32_t rowStride, float invC,
__ubuf__ float* outRowLossUb, uint32_t cStoreStride,
bool needSeam, int64_t rBeg, int64_t rEnd,
__ubuf__ int32_t* shiftRowUb, __ubuf__ int32_t* seamTmpUb)
{
__ubuf__ int32_t* countsUb  = UbPtr<int32_t>(0U);
__ubuf__ float*   xRawF32Ub = UbPtr<float>(16384U);
__ubuf__ float*   bufA      = UbPtr<float>(32768U);
__ubuf__ float*   bufB      = UbPtr<float>(98304U);
__ubuf__ float*   scratch   = UbPtr<float>(163840U);
const uint32_t totalAl = B * rowStride;
const uint32_t kAl64 = AlignUpU32(K32, 64U);
const uint32_t totalT = B * kAl64;
const uint32_t kBlks = kAl64 >> 6;
const uint8_t  tReps = static_cast<uint8_t>(totalT >> 6);
const uint32_t lenBytesX = C * static_cast<uint32_t>(sizeof(T));
const uint32_t lenBlksX = (lenBytesX + 31U) >> 5;
const uint32_t rowBlksX = (rowStride * static_cast<uint32_t>(sizeof(T))) >> 5;
const uint32_t ubGapBlksX = rowBlksX - lenBlksX;
const uint32_t lenBytesT = K32 * 4U;
const uint32_t lenBlksT = (lenBytesT + 31U) >> 5;
const uint32_t rowBlksT = kAl64 >> 3;
const uint32_t ubGapBlksT = rowBlksT - lenBlksT;
__ubuf__ int32_t* tI32Ub = reinterpret_cast<__ubuf__ int32_t*>(bufB);
__ubuf__ float*   tF32Ub = bufB + 4096U;
__ubuf__ T*       xStage = reinterpret_cast<__ubuf__ T*>(bufB + 8192U);
SyncSToMTE2();
if constexpr (std::is_same<T, float>::value) {
if (C < rowStride) { VecDupF32(xRawF32Ub, 0.0f, totalAl); }
SyncVToMTE2();
if (B == 1U) RawLoad1D<float>(xRawF32Ub, xGm + r0 * static_cast<int64_t>(C), lenBytesX);
else RawLoad2D<float>(xRawF32Ub, xGm + r0 * static_cast<int64_t>(C),
static_cast<uint16_t>(B), lenBytesX, ubGapBlksX);
} else {
if (C < rowStride) {
VecDupI32(reinterpret_cast<__ubuf__ int32_t*>(xStage), 0, AlignUpU32(totalAl >> 1, 64U));
}
SyncVToMTE2();
if (B == 1U) RawLoad1D<T>(xStage, xGm + r0 * static_cast<int64_t>(C), lenBytesX);
else RawLoad2D<T>(xStage, xGm + r0 * static_cast<int64_t>(C),
static_cast<uint16_t>(B), lenBytesX, ubGapBlksX);
}
if (B == 1U) RawLoad1D<int32_t>(tI32Ub, tGm + r0 * static_cast<int64_t>(K32), lenBytesT);
else RawLoad2D<int32_t>(tI32Ub, tGm + r0 * static_cast<int64_t>(K32),
static_cast<uint16_t>(B), lenBytesT, ubGapBlksT);
SyncMTE2ToV();
set_mask_norm();
set_vector_mask(0, ~uint64_t(0));
if constexpr (!std::is_same<T, float>::value) {
VecConvToF32<T>(xRawF32Ub, xStage, totalAl);
}
vconv_s322f32(tF32Ub, tI32Ub, tReps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
__ubuf__ uint8_t* negBits = reinterpret_cast<__ubuf__ uint8_t*>(bufB + 12288U);
__ubuf__ uint8_t* ltCBits = reinterpret_cast<__ubuf__ uint8_t*>(bufB + 12544U);
__ubuf__ uint8_t* vldBits = reinterpret_cast<__ubuf__ uint8_t*>(bufB + 12800U);
vcmpvs_lt(negBits, tF32Ub, 0.0f, tReps, 1, 1, 8, 8);
vcmpvs_lt(ltCBits, tF32Ub, static_cast<float>(static_cast<int32_t>(C)), tReps, 1, 1, 8, 8);
SyncVToS();
__ubuf__ uint64_t* neg64  = reinterpret_cast<__ubuf__ uint64_t*>(negBits);
__ubuf__ uint64_t* pref64 = reinterpret_cast<__ubuf__ uint64_t*>(vldBits);
const uint32_t kTail = K32 & 63U;
const uint64_t kTailMask = (kTail == 0U) ? ~uint64_t(0) : ((1ULL << kTail) - 1ULL);
uint64_t anyPref = 0ULL;
for (uint32_t r = 0U; r < B; ++r) {
const uint32_t wBase = r * kBlks;
bool rowStop = false;
for (uint32_t b = 0U; b < kBlks; ++b) {
if (rowStop) { pref64[wBase + b] = 0ULL; continue; }
const uint64_t wMask = (b + 1U == kBlks) ? kTailMask : ~uint64_t(0);
const uint64_t nw = neg64[wBase + b];
const uint64_t nb = nw | (~wMask);
uint64_t pref = wMask;
if (nb != 0ULL) {
pref = ((nb & (~nb + 1ULL)) - 1ULL) & wMask;
if ((nw & wMask) != 0ULL) rowStop = true;
}
pref64[wBase + b] = pref;
anyPref |= pref;
}
}
if (anyPref == 0ULL) {
SyncSToV();
VecDupI32(countsUb, 0, totalAl);
StoreBatchCountsSeamSafe<true>(cGm, countsUb, r0, B, C, rowStride, cStoreStride,
needSeam, rBeg, rEnd, shiftRowUb, seamTmpUb);
for (uint32_t r = 0U; r < B; ++r) outRowLossUb[r] = 0.0f;
return;
}
SyncSToV();
set_vector_mask(~uint64_t(0), ~uint64_t(0));
vand(reinterpret_cast<__ubuf__ uint16_t*>(vldBits),
reinterpret_cast<__ubuf__ uint16_t*>(vldBits),
reinterpret_cast<__ubuf__ uint16_t*>(ltCBits), 2, 1, 1, 1, 8, 8, 8);
set_vector_mask(0, ~uint64_t(0));
vmuls(tF32Ub, tF32Ub, -1.0f, tReps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
const uint8_t kBlks8 = static_cast<uint8_t>(kBlks);
for (uint32_t r = 0U; r < B; ++r) {
float rb = static_cast<float>(static_cast<int32_t>(totalAl - 1U - r * rowStride));
vadds(tF32Ub + r * kAl64, tF32Ub + r * kAl64, rb, kBlks8, 1, 1, 8, 8);
}
pipe_barrier(PIPE_V);
set_mask_count();
set_vector_mask(0, static_cast<uint64_t>(totalT));
vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(bufA),
reinterpret_cast<__ubuf__ uint32_t*>(tF32Ub),
reinterpret_cast<__ubuf__ uint32_t*>(vldBits), 1U, 1U, 0U, 8U, 0U);
SyncVToS();
const uint32_t nValid = static_cast<uint32_t>(get_rsvd_cnt());
set_mask_norm();
set_vector_mask(0, ~uint64_t(0));
if (nValid == 0U) {
VecDupI32(countsUb, 0, totalAl);
StoreBatchCountsSeamSafe<true>(cGm, countsUb, r0, B, C, rowStride, cStoreStride,
needSeam, rBeg, rEnd, shiftRowUb, seamTmpUb);
for (uint32_t r = 0U; r < B; ++r) outRowLossUb[r] = 0.0f;
return;
}
PipeVHistCore(countsUb, nValid, totalAl, false, bufA, bufB, scratch);
if (cStoreStride == 0U && !needSeam && rowStride == 64U && C < 64U && B > 1U) {
SyncVToS();
__ubuf__ uint32_t* packMaskUb = reinterpret_cast<__ubuf__ uint32_t*>(scratch);
reinterpret_cast<__ubuf__ uint64_t*>(packMaskUb)[0] = (uint64_t(1) << C) - 1ULL;
SyncSToV();
set_mask_count();
set_vector_mask(0, 64ULL);
vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(bufA),
reinterpret_cast<__ubuf__ uint32_t*>(countsUb),
packMaskUb, static_cast<uint16_t>(B), 1U, 0U, 8U, 0U);
set_mask_norm();
set_vector_mask(0, ~uint64_t(0));
SyncVToMTE3();
RawStore1D<int32_t>(cGm + r0 * static_cast<int64_t>(C),
reinterpret_cast<__ubuf__ int32_t*>(bufA), B * C * 4U);
SyncMTE3ToV();
} else {
StoreBatchCountsSeamSafe<true>(cGm, countsUb, r0, B, C, rowStride, cStoreStride,
needSeam, rBeg, rEnd, shiftRowUb, seamTmpUb);
pipe_barrier(PIPE_V);
}
EvalSortedBatchUb(xRawF32Ub, countsUb, B, C, rowStride, invC, outRowLossUb);
}
template <typename T, bool EnableSort = false, bool EnableBatchSort = false>
__aicore__ inline void ProcessRowBatchFast(
const __gm__ T* xGm, const __gm__ int32_t* tGm,
__gm__ int32_t* cGm,
int64_t r0, uint32_t B, uint32_t C, int64_t K,
uint32_t rowStride, float invC,
bool writeYDirect, __ubuf__ T* yBatchUb, __ubuf__ float* yF32OutUb,
float& kahanSum, float& kahanCorr, bool doKahan, uint32_t cStoreStride = 0U,
bool needSeam = false, int64_t rBeg = 0, int64_t rEnd = 0,
__ubuf__ int32_t* shiftRowUb = nullptr, __ubuf__ int32_t* seamTmpUb = nullptr)
{
if constexpr (EnableSort && EnableBatchSort) {
const uint32_t kAl64 = (K > 0 && K <= 4096) ? AlignUpU32(static_cast<uint32_t>(K), 64U) : 0U;
const uint32_t maxTot = (B * rowStride >= B * kAl64) ? (B * rowStride) : (B * kAl64);
if (C >= 2U && C <= 1024U && K >= 16 && K <= 4096 &&
B * rowStride <= 4096U && B * kAl64 <= 4096U &&
((C >= 65U && (B * rowStride) >= 768U) || (C <= 64U && B >= 8U && maxTot >= 2048U)) &&
(tGm[r0 * K + 8] >= 0 || (B > 1U && tGm[(r0 + static_cast<int64_t>(B >> 1)) * K + 8] >= 0))) {
__ubuf__ float* lossOutUb = UbPtr<float>(155648U);
PipeVHistAndEvalBatchNoInline<T>(
xGm, tGm, cGm, r0, B, C, static_cast<uint32_t>(K), rowStride, invC,
lossOutUb, cStoreStride, needSeam, rBeg, rEnd, shiftRowUb, seamTmpUb);
if (doKahan && !writeYDirect && yF32OutUb == nullptr) {
SyncSToV();
set_mask_norm();
const uint64_t bMask = (B >= 64U) ? ~uint64_t(0) : ((1ULL << B) - 1ULL);
set_vector_mask(0, bMask);
vcadd(lossOutUb, lossOutUb, 1, 1, 1, 8, 0);
set_vector_mask(0, ~uint64_t(0));
SyncVToS();
KahanAdd(kahanSum, kahanCorr, lossOutUb[0]);
} else {
for (uint32_t r = 0U; r < B; ++r) {
const float rowLoss = lossOutUb[r];
if (writeYDirect) StoreScalarYUb<T>(yBatchUb, r, rowLoss);
else if (yF32OutUb != nullptr) yF32OutUb[r] = rowLoss;
if (doKahan) KahanAdd(kahanSum, kahanCorr, rowLoss);
}
}
SyncMTE3ToV();
return;
}
}
__ubuf__ int32_t* countsUb  = UbPtr<int32_t>(0U);
__ubuf__ float*   xRawF32Ub = UbPtr<float>(16384U);
__ubuf__ float*   plusUb    = UbPtr<float>(32768U);
__ubuf__ float*   acc0Ub    = UbPtr<float>(49152U);
__ubuf__ float*   acc1Ub    = UbPtr<float>(65536U);
__ubuf__ float*   t0Ub      = UbPtr<float>(81920U);
__ubuf__ float*   t1Ub      = UbPtr<float>(86016U);
__ubuf__ float*   t2Ub      = UbPtr<float>(90112U);
__ubuf__ float*   t3Ub      = UbPtr<float>(94208U);
__ubuf__ float*   maskUb    = t0Ub;
__ubuf__ int32_t* tTileUb   = UbPtr<int32_t>(98304U);
__ubuf__ float*   workUb    = UbPtr<float>(106496U);
const uint32_t totalAl = B * rowStride;
const uint32_t lenBytesX = C * static_cast<uint32_t>(sizeof(T));
const uint32_t lenBlksX = (lenBytesX + 31U) >> 5;
const uint32_t rowBlksX = (rowStride * static_cast<uint32_t>(sizeof(T))) >> 5;
const uint32_t ubGapBlksX = rowBlksX - lenBlksX;
if (K > 0) {
const uint64_t tBatchBytes = static_cast<uint64_t>(B) * static_cast<uint64_t>(K) * 4ULL;
PreloadGmBounded(tGm + r0 * K, static_cast<uint32_t>(tBatchBytes < 1024ULL ? tBatchBytes : 1024ULL));
}
VecDupI32(countsUb, 0, totalAl);
VecDupF32(acc0Ub, 0.0f, totalAl);
VecDupF32(acc1Ub, 0.0f, totalAl);
if constexpr (std::is_same<T, float>::value) {
if (C < rowStride) VecDupF32(xRawF32Ub, 0.0f, totalAl);
} else {
if (C < rowStride) VecDupI32(reinterpret_cast<__ubuf__ int32_t*>(t0Ub), 0, AlignUpU32(totalAl >> 1, 64U));
}
SyncVToMTE2();
if constexpr (std::is_same<T, float>::value) {
if (B == 1U) RawLoad1D<float>(xRawF32Ub, xGm + r0 * static_cast<int64_t>(C), lenBytesX);
else RawLoad2D<float>(xRawF32Ub, xGm + r0 * static_cast<int64_t>(C),
static_cast<uint16_t>(B), lenBytesX, ubGapBlksX);
SyncMTE2ToV();
} else {
__ubuf__ T* xStage = reinterpret_cast<__ubuf__ T*>(t0Ub);
if (B == 1U) RawLoad1D<T>(xStage, xGm + r0 * static_cast<int64_t>(C), lenBytesX);
else RawLoad2D<T>(xStage, xGm + r0 * static_cast<int64_t>(C),
static_cast<uint16_t>(B), lenBytesX, ubGapBlksX);
SyncMTE2ToV();
VecConvToF32<T>(xRawF32Ub, xStage, totalAl);
pipe_barrier(PIPE_V);
}
VecAddsF32(plusUb, xRawF32Ub, 1.0f, totalAl);
alignas(8) uint16_t localCnt[1025];
uint16_t touched[1024];
uint16_t batchLbl[MML_TGT_BATCH];
const bool useL1Cnt = (K > 0 && K <= 65535);
if (useL1Cnt) {
ZeroU16Fast(localCnt, rowStride);
}
SyncVToS();
uint16_t stackLbl[MML_TGT_BATCH];
float sBuf[MML_TGT_BATCH];
float wBuf[MML_TGT_BATCH];
const bool allTPreloaded = (K > 0 && static_cast<uint64_t>(B) * static_cast<uint64_t>(K) <= 256ULL);
if constexpr (EnableSort && EnableBatchSort) {
if (K >= 24 && ((B >= 2U && C >= 64U) || (B == 1U && C >= 65U))) {
const uint32_t sortThresh = (C <= 64U) ? 20U : ((C <= 128U) ? 32U : 48U);
const __gm__ int32_t* t0Gm = tGm + r0 * K;
bool row0Dense = (K >= static_cast<int64_t>(sortThresh));
if (row0Dense) {
uint32_t q = 0U;
for (; q + 4U <= sortThresh; q += 4U) {
if ((t0Gm[q] | t0Gm[q+1U] | t0Gm[q+2U] | t0Gm[q+3U]) < 0) { row0Dense = false; break; }
}
for (; row0Dense && q < sortThresh; ++q) {
if (t0Gm[q] < 0) { row0Dense = false; break; }
}
}
if (row0Dense) {
if (!useL1Cnt) ZeroU16Fast(localCnt, rowStride);
ScanAndEvalSortedBatchNoInline(
tGm, cGm, xRawF32Ub, countsUb, tTileUb, workUb,
localCnt, touched, r0, B, C, K, rowStride, invC, allTPreloaded, cStoreStride,
needSeam, rBeg, rEnd, shiftRowUb, seamTmpUb);
for (uint32_t r = 0U; r < B; ++r) {
const float rowLoss = workUb[r];
if (writeYDirect) StoreScalarYUb<T>(yBatchUb, r, rowLoss);
else if (yF32OutUb != nullptr) yF32OutUb[r] = rowLoss;
if (doKahan) KahanAdd(kahanSum, kahanCorr, rowLoss);
}
SyncMTE3ToV();
return;
}
}
}
bool anyValid = false;
bool hasSortedRows = false;
float sortedRowLoss[32];
if constexpr (EnableSort) {
if (C >= 65U) {
for (uint32_t i = 0U; i < B; ++i) sortedRowLoss[i] = 0.0f;
}
}
if (useL1Cnt && !allTPreloaded) {
const uint32_t preRows = MinU32(B, 4U);
for (uint32_t pr = 0U; pr < preRows; ++pr) {
PreloadGmPtr(tGm + (r0 + static_cast<int64_t>(pr)) * K);
}
}
for (uint32_t r = 0U; r < B; ++r) {
__ubuf__ int32_t* cntR  = countsUb  + r * rowStride;
__ubuf__ float*   rawR  = xRawF32Ub + r * rowStride;
__ubuf__ float*   plusR = plusUb    + r * rowStride;
__ubuf__ float*   acc0R = acc0Ub    + r * rowStride;
__ubuf__ float*   acc1R = acc1Ub    + r * rowStride;
const __gm__ int32_t* tRowGm = tGm + (r0 + static_cast<int64_t>(r)) * K;
if (useL1Cnt) {
const uint32_t k32 = static_cast<uint32_t>(K);
if (!allTPreloaded) {
if (r + 4U < B) PreloadGmPtr(tRowGm + 4 * K);
if (r + 1U < B && k32 > 16U) PreloadGmBounded(tRowGm + K, MinU32(k32 * 4U, 256U));
}
if (k32 <= 64U) {
uint32_t nTouched = 0U;
uint32_t chunkN = 0U;
for (uint32_t p = 0U; p < k32; ++p) {
const int32_t lbl = tRowGm[p];
if (lbl < 0) break;
const uint32_t uLbl = static_cast<uint32_t>(lbl);
if (uLbl < C) {
const uint16_t prev = localCnt[uLbl];
if (prev == 0U) touched[nTouched++] = static_cast<uint16_t>(uLbl);
const uint16_t nextCnt = static_cast<uint16_t>(prev + 1U);
localCnt[uLbl] = nextCnt;
cntR[uLbl] = static_cast<int32_t>(nextCnt);
batchLbl[chunkN++] = static_cast<uint16_t>(uLbl);
}
}
if (chunkN > 0U && nTouched < C) {
anyValid = true;
uint32_t q = 0U;
for (; q + 4U <= chunkN; q += 4U) {
const float x0 = rawR[batchLbl[q + 0U]];
const float x1 = rawR[batchLbl[q + 1U]];
const float x2 = rawR[batchLbl[q + 2U]];
const float x3 = rawR[batchLbl[q + 3U]];
sBuf[q + 0U] = -x0;
sBuf[q + 1U] = -x1;
sBuf[q + 2U] = -x2;
sBuf[q + 3U] = -x3;
}
for (; q < chunkN; ++q) sBuf[q] = -rawR[batchLbl[q]];
VecAccumulate4WayStack<true>(plusR, acc0R, acc1R, t0Ub, t1Ub, t2Ub, t3Ub,
sBuf, wBuf, chunkN, rowStride);
}
if (r + 1U < B) {
for (uint32_t i = 0U; i < nTouched; ++i) localCnt[touched[i]] = 0U;
}
} else if (K <= static_cast<int64_t>(C)) {
uint32_t validCount = 0U;
uint32_t nTouched = 0U;
uint32_t chunkN = 0U;
bool usedSort = false;
for (uint32_t p = 0U; p < k32; ++p) {
if (((p & 15U) == 0U) && (p + 64U < k32)) {
PreloadGmPtr(tRowGm + p + 64U);
}
const int32_t lbl = tRowGm[p];
if (lbl < 0) break;
const uint32_t uLbl = static_cast<uint32_t>(lbl);
if (uLbl < C) {
++validCount;
const uint16_t prev = localCnt[uLbl];
if (prev == 0U) touched[nTouched++] = static_cast<uint16_t>(uLbl);
const uint16_t nextCnt = static_cast<uint16_t>(prev + 1U);
localCnt[uLbl] = nextCnt;
cntR[uLbl] = static_cast<int32_t>(nextCnt);
if (!usedSort) {
batchLbl[chunkN++] = static_cast<uint16_t>(uLbl);
if (chunkN == MML_TGT_BATCH) {
if constexpr (EnableSort) {
if (C >= 65U && validCount == MML_TGT_BATCH) {
usedSort = true;
chunkN = 0U;
continue;
}
}
uint32_t q = 0U;
for (; q + 4U <= chunkN; q += 4U) {
const float x0 = rawR[batchLbl[q + 0U]];
const float x1 = rawR[batchLbl[q + 1U]];
const float x2 = rawR[batchLbl[q + 2U]];
const float x3 = rawR[batchLbl[q + 3U]];
sBuf[q + 0U] = -x0; sBuf[q + 1U] = -x1;
sBuf[q + 2U] = -x2; sBuf[q + 3U] = -x3;
}
for (; q < chunkN; ++q) sBuf[q] = -rawR[batchLbl[q]];
VecAccumulate4WayStack<true>(plusR, acc0R, acc1R, t0Ub, t1Ub, t2Ub, t3Ub,
sBuf, wBuf, chunkN, rowStride);
chunkN = 0U;
}
}
}
}
if constexpr (EnableSort) {
if (usedSort || (C >= 65U && validCount >= 56U && validCount < MML_TGT_BATCH)) {
if (nTouched < C) {
const float rSum = EvalSortedRowFromUbSmall(rawR, cntR, C, rowStride);
sortedRowLoss[r] = rSum * invC;
hasSortedRows = true;
}
if (r + 1U < B) {
for (uint32_t i = 0U; i < nTouched; ++i) localCnt[touched[i]] = 0U;
}
continue;
}
}
if (validCount > 0U && nTouched < C) {
anyValid = true;
if (chunkN > 0U) {
uint32_t q = 0U;
for (; q + 4U <= chunkN; q += 4U) {
const float x0 = rawR[batchLbl[q + 0U]];
const float x1 = rawR[batchLbl[q + 1U]];
const float x2 = rawR[batchLbl[q + 2U]];
const float x3 = rawR[batchLbl[q + 3U]];
sBuf[q + 0U] = -x0; sBuf[q + 1U] = -x1;
sBuf[q + 2U] = -x2; sBuf[q + 3U] = -x3;
}
for (; q < chunkN; ++q) sBuf[q] = -rawR[batchLbl[q]];
VecAccumulate4WayStack<true>(plusR, acc0R, acc1R, t0Ub, t1Ub, t2Ub, t3Ub,
sBuf, wBuf, chunkN, rowStride);
}
}
if (r + 1U < B) {
for (uint32_t i = 0U; i < nTouched; ++i) localCnt[touched[i]] = 0U;
}
} else {
uint32_t validCount = 0U;
uint32_t nTouched = 0U;
PreloadGmBounded(tRowGm, MinU32(k32 * 4U, 256U));
for (uint32_t p = 0U; p < k32; ++p) {
if (((p & 15U) == 0U) && (p + 64U < k32)) {
PreloadGmPtr(tRowGm + p + 64U);
}
const int32_t lbl = tRowGm[p];
if (lbl < 0) break;
const uint32_t uLbl = static_cast<uint32_t>(lbl);
if (uLbl < C) {
++validCount;
const uint16_t prev = localCnt[uLbl];
if (prev == 0U) touched[nTouched++] = static_cast<uint16_t>(uLbl);
localCnt[uLbl] = static_cast<uint16_t>(prev + 1U);
}
}
for (uint32_t i = 0U; i < nTouched; ++i) {
const uint32_t u = touched[i];
cntR[u] = static_cast<int32_t>(localCnt[u]);
}
if (nTouched > 0U && nTouched < C) {
bool wantSort = false;
if constexpr (EnableSort) {
if ((C >= 512U && nTouched >= 32U) ||
(C >= 256U && nTouched >= 48U) ||
(C >= 65U && nTouched >= 48U)) {
wantSort = true;
}
}
if constexpr (EnableSort) {
if (wantSort) {
const float rSum = EvalSortedRowFromUbSmall(rawR, cntR, C, rowStride);
sortedRowLoss[r] = rSum * invC;
hasSortedRows = true;
if (r + 1U < B) {
for (uint32_t i = 0U; i < nTouched; ++i) localCnt[touched[i]] = 0U;
}
continue;
}
}
anyValid = true;
for (uint32_t off = 0U; off < nTouched; off += MML_TGT_BATCH) {
const uint32_t cur = MinU32(MML_TGT_BATCH, nTouched - off);
uint32_t q = 0U;
for (; q + 4U <= cur; q += 4U) {
const uint32_t l0 = touched[off + q + 0U], l1 = touched[off + q + 1U];
const uint32_t l2 = touched[off + q + 2U], l3 = touched[off + q + 3U];
const float x0 = rawR[l0], x1 = rawR[l1], x2 = rawR[l2], x3 = rawR[l3];
sBuf[q + 0U] = -x0; sBuf[q + 1U] = -x1; sBuf[q + 2U] = -x2; sBuf[q + 3U] = -x3;
wBuf[q + 0U] = static_cast<float>(static_cast<int32_t>(localCnt[l0]));
wBuf[q + 1U] = static_cast<float>(static_cast<int32_t>(localCnt[l1]));
wBuf[q + 2U] = static_cast<float>(static_cast<int32_t>(localCnt[l2]));
wBuf[q + 3U] = static_cast<float>(static_cast<int32_t>(localCnt[l3]));
}
for (; q < cur; ++q) {
const uint32_t l0 = touched[off + q];
sBuf[q] = -rawR[l0];
wBuf[q] = static_cast<float>(static_cast<int32_t>(localCnt[l0]));
}
VecAccumulate4WayStack<false>(plusR, acc0R, acc1R, t0Ub, t1Ub, t2Ub, t3Ub,
sBuf, wBuf, cur, rowStride);
}
}
if (r + 1U < B) {
for (uint32_t i = 0U; i < nTouched; ++i) localCnt[touched[i]] = 0U;
}
}
} else if (K > 0) {
uint32_t validCount = 0U;
uint32_t uniqueCount = 0U;
bool hasDup = false;
bool overflow = false;
const uint32_t fastLen = static_cast<uint32_t>(MinI64(K, 2048));
PreloadGmBounded(tRowGm, MinU32(fastLen * 4U, 256U));
bool stop = false;
for (uint32_t p = 0U; p < fastLen; ++p) {
if (((p & 15U) == 0U) && (p + 64U < fastLen)) {
PreloadGmPtr(tRowGm + p + 64U);
}
const int32_t lbl = tRowGm[p];
if (lbl < 0) { stop = true; break; }
const uint32_t uLbl = static_cast<uint32_t>(lbl);
if (uLbl < C) {
++validCount;
const int32_t prev = cntR[uLbl];
if (prev == 0) {
if (uniqueCount < MML_TGT_BATCH) {
stackLbl[uniqueCount] = static_cast<uint16_t>(uLbl);
sBuf[uniqueCount] = -rawR[uLbl];
} else {
overflow = true;
}
++uniqueCount;
} else {
hasDup = true;
}
cntR[uLbl] = prev + 1;
}
}
if (!stop && K > 2048) {
for (int64_t p = 2048; p < K && !stop; p += MML_TGT_TILE) {
const uint32_t sz = static_cast<uint32_t>(MinI64(MML_TGT_TILE, K - p));
RawLoad1D<int32_t>(tTileUb, tRowGm + p, sz * 4U);
SyncMTE2ToS();
for (uint32_t i = 0U; i < sz; ++i) {
const int32_t lbl = tTileUb[i];
if (lbl < 0) { stop = true; break; }
const uint32_t uLbl = static_cast<uint32_t>(lbl);
if (uLbl < C) {
++validCount;
const int32_t prev = cntR[uLbl];
if (prev == 0) {
if (uniqueCount < MML_TGT_BATCH) {
stackLbl[uniqueCount] = static_cast<uint16_t>(uLbl);
sBuf[uniqueCount] = -rawR[uLbl];
} else {
overflow = true;
}
++uniqueCount;
} else {
hasDup = true;
}
cntR[uLbl] = prev + 1;
}
}
SyncSToMTE2();
}
}
if (validCount > 0U && uniqueCount < C) {
if (!overflow) {
anyValid = true;
if (!hasDup) {
VecAccumulate4WayStack<true>(plusR, acc0R, acc1R, t0Ub, t1Ub, t2Ub, t3Ub,
sBuf, wBuf, uniqueCount, rowStride);
} else {
for (uint32_t i = 0U; i < uniqueCount; ++i) {
wBuf[i] = static_cast<float>(cntR[stackLbl[i]]);
}
VecAccumulate4WayStack<false>(plusR, acc0R, acc1R, t0Ub, t1Ub, t2Ub, t3Ub,
sBuf, wBuf, uniqueCount, rowStride);
}
} else {
anyValid = true;
uint32_t chunkN = 0U;
for (uint32_t l = 0U; l < C; ++l) {
const int32_t cnt = cntR[l];
if (cnt > 0) {
sBuf[chunkN] = -rawR[l];
wBuf[chunkN] = static_cast<float>(cnt);
++chunkN;
if (chunkN == MML_TGT_BATCH) {
VecAccumulate4WayStack<false>(plusR, acc0R, acc1R, t0Ub, t1Ub, t2Ub, t3Ub,
sBuf, wBuf, chunkN, rowStride);
chunkN = 0U;
}
}
}
if (chunkN > 0U) {
VecAccumulate4WayStack<false>(plusR, acc0R, acc1R, t0Ub, t1Ub, t2Ub, t3Ub,
sBuf, wBuf, chunkN, rowStride);
}
}
}
}
}
StoreBatchCountsSeamSafe<false>(cGm, countsUb, r0, B, C, rowStride, cStoreStride,
needSeam, rBeg, rEnd, shiftRowUb, seamTmpUb);
if (anyValid) {
SyncSToV();
const uint8_t totalReps = static_cast<uint8_t>(totalAl >> 6);
set_mask_norm();
set_vector_mask(0, ~uint64_t(0));
vadd(acc0Ub, acc0Ub, acc1Ub, totalReps, 1, 1, 1, 8, 8, 8);
vconv_s322f32(maskUb, countsUb, totalReps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vmins(maskUb, maskUb, 1.0f, totalReps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vmuls(maskUb, maskUb, -1.0f, totalReps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vadds(maskUb, maskUb, 1.0f, totalReps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
if (C < rowStride) {
const uint32_t blkStart = rowStride - 64U;
const uint32_t inBlk = C - blkStart;
set_vector_mask(0, (~uint64_t(0)) << inBlk);
vector_dup(maskUb + blkStart, 0.0f, static_cast<uint8_t>(B), 1, 1,
static_cast<uint8_t>(rowStride >> 3), 8);
pipe_barrier(PIPE_V);
set_vector_mask(0, ~uint64_t(0));
}
vmul(acc0Ub, acc0Ub, maskUb, totalReps, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
vcadd(workUb, acc0Ub, totalReps, 1, 1, 8, 0);
SyncVToS();
const uint32_t blksPerRow = rowStride >> 6;
if (blksPerRow == 1U) {
for (uint32_t r = 0U; r < B; ++r) {
float rowLoss = workUb[r] * invC;
if constexpr (EnableSort) { if (hasSortedRows) rowLoss += sortedRowLoss[r]; }
if (writeYDirect) StoreScalarYUb<T>(yBatchUb, r, rowLoss);
else if (yF32OutUb != nullptr) yF32OutUb[r] = rowLoss;
if (doKahan) KahanAdd(kahanSum, kahanCorr, rowLoss);
}
} else {
for (uint32_t r = 0U; r < B; ++r) {
const uint32_t base = r * blksPerRow;
float rAcc = 0.0f;
for (uint32_t k = 0U; k < blksPerRow; ++k) rAcc += workUb[base + k];
float rowLoss = rAcc * invC;
if constexpr (EnableSort) {
if (hasSortedRows) rowLoss += sortedRowLoss[r];
}
if (writeYDirect) StoreScalarYUb<T>(yBatchUb, r, rowLoss);
else if (yF32OutUb != nullptr) yF32OutUb[r] = rowLoss;
if (doKahan) KahanAdd(kahanSum, kahanCorr, rowLoss);
}
}
} else if (hasSortedRows) {
if constexpr (EnableSort) {
for (uint32_t r = 0U; r < B; ++r) {
const float rowLoss = sortedRowLoss[r];
if (writeYDirect) StoreScalarYUb<T>(yBatchUb, r, rowLoss);
else if (yF32OutUb != nullptr) yF32OutUb[r] = rowLoss;
if (doKahan) KahanAdd(kahanSum, kahanCorr, rowLoss);
}
}
} else {
if (writeYDirect) {
for (uint32_t r = 0U; r < B; ++r) StoreScalarYUb<T>(yBatchUb, r, 0.0f);
} else if (yF32OutUb != nullptr) {
for (uint32_t r = 0U; r < B; ++r) yF32OutUb[r] = 0.0f;
}
}
SyncMTE3ToV();
}
template <typename T>
__aicore__ inline void RunAivTiny1RowC64(
GM_ADDR xAddr, GM_ADDR tAddr, GM_ADDR yAddr, GM_ADDR cAddr,
const __gm__ MultilabelMarginLossTilingData* td)
{
const uint32_t C = td->classes32;
const uint32_t K = td->targetW32;
float invC = td->invC;
const __gm__ T* xGm = reinterpret_cast<const __gm__ T*>(xAddr);
const __gm__ int32_t* tGm = reinterpret_cast<const __gm__ int32_t*>(tAddr);
__gm__ T* yGm = reinterpret_cast<__gm__ T*>(yAddr);
__gm__ int32_t* cGm = reinterpret_cast<__gm__ int32_t*>(cAddr);
__ubuf__ float*   xRawUb      = UbPtr<float>(0U);
__ubuf__ float*   plusUb      = UbPtr<float>(256U);
__ubuf__ int32_t* tI32Ub      = UbPtr<int32_t>(512U);
__ubuf__ float*   tF32Ub      = UbPtr<float>(768U);
__ubuf__ T*       xStage16    = UbPtr<T>(1024U);
__ubuf__ float*   classIdxUb  = UbPtr<float>(1280U);
__ubuf__ float*   oneVecUb    = UbPtr<float>(1536U);
__ubuf__ float*   cmpMaskUb   = UbPtr<float>(1792U);
__ubuf__ uint8_t* negBitsUb   = UbPtr<uint8_t>(2048U);
__ubuf__ uint8_t* ltCBitsUb   = UbPtr<uint8_t>(2112U);
__ubuf__ uint8_t* validBitsUb = UbPtr<uint8_t>(2176U);
__ubuf__ float*   workUb      = UbPtr<float>(2240U);
__ubuf__ T*       yOutUb      = UbPtr<T>(2496U);
__ubuf__ float*   tF32Clean   = UbPtr<float>(2752U);
__ubuf__ float*   tOffF32Ub   = UbPtr<float>(3008U);
__ubuf__ float*   tScoresUb   = UbPtr<float>(3264U);
__ubuf__ float*   tValidF32Ub = UbPtr<float>(3520U);
__ubuf__ uint8_t* eqBitsAll   = UbPtr<uint8_t>(3840U);
__ubuf__ float*   tLblBrc     = UbPtr<float>(4352U);
__ubuf__ float*   sVecBrc     = UbPtr<float>(6400U);
__ubuf__ float*   vldBrc      = UbPtr<float>(8448U);
__ubuf__ float*   tmpAll      = UbPtr<float>(10496U);
__ubuf__ float*   oneHotAll   = UbPtr<float>(26880U);
__ubuf__ int32_t* mask252Ub   = UbPtr<int32_t>(43264U);
__ubuf__ uint8_t* nonTgtBitsUb= UbPtr<uint8_t>(43520U);
const uint32_t lenBytesC = C * 4U;
if (__builtin_expect(K == 0U, 0)) {
RunTinyColdZero<T>(yGm, cGm, C, static_cast<uint32_t>(sizeof(T)), 1U);
return;
}
if constexpr (std::is_same<T, float>::value) {
RawLoad1D<float>(xRawUb, xGm, lenBytesC);
} else {
RawLoad1D<T>(xStage16, xGm, C * 2U);
}
RawLoad1D<int32_t>(tI32Ub, tGm, K * 4U);
set_mask_norm();
set_vector_mask(0, ~uint64_t(0));
vector_dup(oneVecUb, 1.0f, 1, 1, 1, 8, 8);
vector_dup(cmpMaskUb, 0.0f, 1, 1, 1, 8, 8);
vector_dup(classIdxUb, 1.0f, 1, 1, 1, 8, 8);
vector_dup(mask252Ub, 252, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_cmpmask(cmpMaskUb);
set_vector_mask(0, 0xAAAAAAAAAAAAAAAAULL); vadds(classIdxUb, classIdxUb, 1.0f, 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
set_vector_mask(0, 0xCCCCCCCCCCCCCCCCULL); vadds(classIdxUb, classIdxUb, 2.0f, 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
set_vector_mask(0, 0xF0F0F0F0F0F0F0F0ULL); vadds(classIdxUb, classIdxUb, 4.0f, 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
set_vector_mask(0, 0xFF00FF00FF00FF00ULL); vadds(classIdxUb, classIdxUb, 8.0f, 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
if (C > 16U) { set_vector_mask(0, 0xFFFF0000FFFF0000ULL); vadds(classIdxUb, classIdxUb, 16.0f, 1, 1, 1, 8, 8); pipe_barrier(PIPE_V); }
if (C > 32U) { set_vector_mask(0, 0xFFFFFFFF00000000ULL); vadds(classIdxUb, classIdxUb, 32.0f, 1, 1, 1, 8, 8); pipe_barrier(PIPE_V); }
SyncMTE2ToV();
set_vector_mask(0, ~uint64_t(0));
if constexpr (!std::is_same<T, float>::value) {
if constexpr (std::is_same<T, half>::value) vconv_f162f32(xRawUb, xStage16, 1, 1, 1, 8, 4);
else vconv_bf162f32(xRawUb, xStage16, 1, 1, 1, 8, 4);
pipe_barrier(PIPE_V);
}
__ubuf__ uint32_t* tOffU32 = reinterpret_cast<__ubuf__ uint32_t*>(tOffF32Ub);
vconv_s322f32(tF32Ub, tI32Ub, 1, 1, 1, 8, 8);
vadds(plusUb, xRawUb, 1.0f, 1, 1, 1, 8, 8);
vshl(tOffU32, reinterpret_cast<__ubuf__ uint32_t*>(tI32Ub), 2U, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vcmpvs_lt(negBitsUb, tF32Ub, 0.0f, 1, 1, 1, 8, 8);
vcmpvs_lt(ltCBitsUb, tF32Ub, static_cast<float>(static_cast<int32_t>(C)), 1, 1, 1, 8, 8);
vadds(tF32Clean, tF32Ub, 1.0f, 1, 1, 1, 8, 8);
set_flag(PIPE_V, PIPE_S, EVENT_ID0);
set_vector_mask(~uint64_t(0), ~uint64_t(0));
vand(reinterpret_cast<__ubuf__ uint16_t*>(tOffU32),
reinterpret_cast<__ubuf__ uint16_t*>(tOffU32),
reinterpret_cast<__ubuf__ uint16_t*>(mask252Ub), 1, 1, 1, 1, 8, 8, 8);
set_vector_mask(0, ~uint64_t(0));
pipe_barrier(PIPE_V);
vgather(reinterpret_cast<__ubuf__ uint32_t*>(tScoresUb),
tOffU32,
static_cast<uint32_t>(reinterpret_cast<uint64_t>(xRawUb)), 8U, 1U);
pipe_barrier(PIPE_V);
wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
const uint64_t kMask = (K >= 64U) ? ~uint64_t(0) : ((uint64_t(1) << K) - 1ULL);
const uint64_t neg = reinterpret_cast<__ubuf__ uint64_t*>(negBitsUb)[0] | (~kMask);
const uint64_t ltC = reinterpret_cast<__ubuf__ uint64_t*>(ltCBitsUb)[0] & kMask;
const uint64_t pref = (neg == 0ULL) ? ~uint64_t(0) : ((neg & (~neg + 1ULL)) - 1ULL);
const uint64_t vmask = pref & ltC;
if (__builtin_expect(vmask == 0ULL, 0)) {
RunTinyColdZero<T>(yGm, cGm, C, static_cast<uint32_t>(sizeof(T)), 1U);
return;
}
const uint32_t maxP = 64U - static_cast<uint32_t>(__builtin_clzll(vmask));
const uint64_t fullMaxPMask = (maxP == 64U) ? ~uint64_t(0) : ((uint64_t(1) << maxP) - 1ULL);
const bool needVldMask = (vmask != fullMaxPMask);
const uint8_t brcR = static_cast<uint8_t>((maxP + 7U) >> 3);
const uint8_t maxP8 = static_cast<uint8_t>(maxP);
if (__builtin_expect(!needVldMask, 1)) {
vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(sVecBrc),
reinterpret_cast<__ubuf__ uint32_t*>(tScoresUb), 1, 8, brcR);
vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(tLblBrc),
reinterpret_cast<__ubuf__ uint32_t*>(tF32Clean), 1, 8, brcR);
pipe_barrier(PIPE_V);
vsubrelu(tmpAll, plusUb, sVecBrc, maxP8, 1, 1, 0, 8, 0, 1);
vcmpv_eq(eqBitsAll, classIdxUb, tLblBrc, maxP8, 1, 1, 0, 8, 0, 1);
pipe_barrier(PIPE_V);
} else {
reinterpret_cast<__ubuf__ uint64_t*>(validBitsUb)[0] = vmask;
SyncSToV();
vsel(tF32Ub, tF32Clean, validBitsUb, 1, 1, 1, 1, 8, 8, 8, 1);
vsel(tValidF32Ub, oneVecUb, validBitsUb, 1, 1, 1, 1, 8, 0, 8, 1);
vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(sVecBrc),
reinterpret_cast<__ubuf__ uint32_t*>(tScoresUb), 1, 8, brcR);
pipe_barrier(PIPE_V);
vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(tLblBrc),
reinterpret_cast<__ubuf__ uint32_t*>(tF32Ub), 1, 8, brcR);
vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(vldBrc),
reinterpret_cast<__ubuf__ uint32_t*>(tValidF32Ub), 1, 8, brcR);
vsubrelu(tmpAll, plusUb, sVecBrc, maxP8, 1, 1, 0, 8, 0, 1);
pipe_barrier(PIPE_V);
vcmpv_eq(eqBitsAll, classIdxUb, tLblBrc, maxP8, 1, 1, 0, 8, 0, 1);
vmul(tmpAll, tmpAll, vldBrc, maxP8, 1, 1, 0, 8, 8, 1);
pipe_barrier(PIPE_V);
}
vsel(oneHotAll, oneVecUb, eqBitsAll, maxP8, 1, 1, 1, 8, 0, 8, 1);
pipe_barrier(PIPE_V);
uint32_t cur = maxP;
while (cur > 1U) {
const uint32_t half = cur >> 1;
const uint32_t s1 = (cur - half) << 6;
vadd(oneHotAll, oneHotAll, oneHotAll + s1, static_cast<uint8_t>(half), 1, 1, 1, 8, 8, 8);
vadd(tmpAll, tmpAll, tmpAll + s1, static_cast<uint8_t>(half), 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
cur -= half;
}
vconv_f322s32r(tI32Ub, oneHotAll, 1, 1, 1, 8, 8);
vcmpvs_eq(nonTgtBitsUb, oneHotAll, 0.0f, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vsel(tmpAll, tmpAll, nonTgtBitsUb, 1, 1, 1, 1, 8, 8, 8, 1);
SyncVToMTE3();
RawStore1D<int32_t>(cGm, tI32Ub, lenBytesC);
pipe_barrier(PIPE_V);
const uint64_t cMask = (C == 64U) ? ~uint64_t(0) : ((uint64_t(1) << C) - 1ULL);
set_vector_mask(0, cMask);
vcadd(workUb, tmpAll, 1, 1, 1, 8, 0);
pipe_barrier(PIPE_V);
set_vector_mask(0, 1ULL);
if constexpr (std::is_same<T, float>::value) {
vmuls(reinterpret_cast<__ubuf__ float*>(yOutUb), workUb, invC, 1, 1, 1, 8, 8);
} else {
vmuls(workUb, workUb, invC, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
if constexpr (std::is_same<T, half>::value) vconv_f322f16(yOutUb, workUb, 1, 1, 1, 4, 8);
else vconv_f322bf16r(yOutUb, workUb, 1, 1, 1, 4, 8);
}
SyncVToMTE3();
RawStore1D<T>(yGm, yOutUb, static_cast<uint32_t>(sizeof(T)));
set_vector_mask(~uint64_t(0), ~uint64_t(0));
pipe_barrier(PIPE_ALL);
}
template <typename T>
__aicore__ inline void RunAivTinyC16(
GM_ADDR xAddr, GM_ADDR tAddr, GM_ADDR yAddr, GM_ADDR cAddr,
const __gm__ MultilabelMarginLossTilingData* td)
{
const uint32_t reduction = td->meta0 & 3U;
const uint32_t B = td->rows32;
const uint32_t C = td->classes32;
const uint32_t K = td->targetW32;
float invC = td->invC;
const float invScale = td->invScale;
const __gm__ T* xGm = reinterpret_cast<const __gm__ T*>(xAddr);
const __gm__ int32_t* tGm = reinterpret_cast<const __gm__ int32_t*>(tAddr);
__gm__ T* yGm = reinterpret_cast<__gm__ T*>(yAddr);
__gm__ int32_t* cGm = reinterpret_cast<__gm__ int32_t*>(cAddr);
__ubuf__ float*    xRawUb      = UbPtr<float>(0U);
__ubuf__ float*    plusUb      = UbPtr<float>(1024U);
__ubuf__ int32_t*  tI32Ub      = UbPtr<int32_t>(2048U);
__ubuf__ float*    tF32Ub      = UbPtr<float>(3072U);
__ubuf__ T*        xStage16    = UbPtr<T>(4096U);
__ubuf__ float*    xContigF32  = UbPtr<float>(4608U);
__ubuf__ int32_t*  tContigI32  = UbPtr<int32_t>(5632U);
__ubuf__ float*    classIdxUb  = UbPtr<float>(6656U);
__ubuf__ float*    rowBaseUb   = UbPtr<float>(6912U);
__ubuf__ float*    oneVecUb    = UbPtr<float>(7936U);
__ubuf__ float*    cmpMaskUb   = UbPtr<float>(8192U);
__ubuf__ uint8_t*  negBitsUb   = UbPtr<uint8_t>(8448U);
__ubuf__ uint8_t*  ltCBitsUb   = UbPtr<uint8_t>(8512U);
__ubuf__ uint8_t*  validBitsUb = UbPtr<uint8_t>(8576U);
__ubuf__ uint32_t* packMaskUb  = UbPtr<uint32_t>(8640U);
__ubuf__ float*    workUb      = UbPtr<float>(8704U);
__ubuf__ float*    rowSumUb    = UbPtr<float>(8960U);
__ubuf__ T*        yOutUb      = UbPtr<T>(9216U);
__ubuf__ float*    tF32Clean   = UbPtr<float>(9472U);
__ubuf__ float*    tOffF32Ub   = UbPtr<float>(10496U);
__ubuf__ float*    tScoresUb   = UbPtr<float>(11520U);
__ubuf__ float*    tValidF32Ub = UbPtr<float>(12544U);
__ubuf__ int32_t*  unpackXOff  = UbPtr<int32_t>(13568U);
__ubuf__ int32_t*  unpackTOff  = UbPtr<int32_t>(14592U);
__ubuf__ float*    transF32Ub  = UbPtr<float>(15616U);
__ubuf__ int32_t*  transI32Ub  = reinterpret_cast<__ubuf__ int32_t*>(transF32Ub);
__ubuf__ float*    colLblUb    = UbPtr<float>(17664U);
__ubuf__ float*    colScoreUb  = UbPtr<float>(19712U);
__ubuf__ float*    colVldUb    = UbPtr<float>(21760U);
__ubuf__ uint8_t*  eqBitsAll   = UbPtr<uint8_t>(23808U);
__ubuf__ float*    tLblBrc     = UbPtr<float>(24320U);
__ubuf__ float*    sVecBrc     = UbPtr<float>(40704U);
__ubuf__ float*    vldBrc      = UbPtr<float>(57088U);
__ubuf__ float*    tmpAll      = UbPtr<float>(73472U);
__ubuf__ float*    oneHotAll   = UbPtr<float>(89856U);
__ubuf__ int32_t*  packedCntUb = UbPtr<int32_t>(106240U);
__ubuf__ int32_t*  rowBaseI32  = UbPtr<int32_t>(107264U);
__ubuf__ int32_t*  mask60Ub    = UbPtr<int32_t>(108288U);
__ubuf__ uint8_t*  nonTgtBitsUb= UbPtr<uint8_t>(108544U);
const uint32_t totalC = B * C;
const uint32_t yBytes = (reduction == 0U ? B : 1U) * static_cast<uint32_t>(sizeof(T));
const uint32_t b4Al = (B <= 8U) ? 2U : 4U;
const uint8_t  b4R  = static_cast<uint8_t>(b4Al);
if (__builtin_expect(K == 0U, 0)) {
RunTinyColdZero<T>(yGm, cGm, totalC, yBytes, b4Al);
return;
}
const bool needUnpackX = (C != 16U);
const bool needUnpackT = (K != 16U);
if constexpr (std::is_same<T, float>::value) {
RawLoad1D<float>(needUnpackX ? xContigF32 : xRawUb, xGm, totalC * 4U);
} else {
RawLoad1D<T>(xStage16, xGm, totalC * 2U);
}
RawLoad1D<int32_t>(needUnpackT ? tContigI32 : tI32Ub, tGm, B * K * 4U);
set_mask_norm();
set_vector_mask(0, ~uint64_t(0));
vector_dup(oneVecUb, 1.0f, 1, 1, 1, 8, 8);
vector_dup(cmpMaskUb, 0.0f, 1, 1, 1, 8, 8);
vector_dup(mask60Ub, 60, 1, 1, 1, 8, 8);
vector_dup(classIdxUb, 1.0f, 1, 1, 1, 8, 8);
vector_dup(rowBaseUb, 0.0f, 1, 1, 1, 8, 8);
vector_dup(transF32Ub, 0.0f, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_cmpmask(cmpMaskUb);
set_vector_mask(0, 0xAAAAAAAAAAAAAAAAULL);
vadds(classIdxUb, classIdxUb, 1.0f, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(0, 0xCCCCCCCCCCCCCCCCULL);
vadds(classIdxUb, classIdxUb, 2.0f, 1, 1, 1, 8, 8);
vadds(transF32Ub, transF32Ub, 64.0f, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(0, 0xF0F0F0F0F0F0F0F0ULL);
vadds(classIdxUb, classIdxUb, 4.0f, 1, 1, 1, 8, 8);
vadds(transF32Ub, transF32Ub, 128.0f, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(0, 0xFF00FF00FF00FF00ULL);
vadds(classIdxUb, classIdxUb, 8.0f, 1, 1, 1, 8, 8);
vadds(transF32Ub, transF32Ub, 256.0f, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(0, 0xFFFF0000FFFF0000ULL);
vadds(rowBaseUb, rowBaseUb, 64.0f, 1, 1, 1, 8, 8);
vadds(transF32Ub, transF32Ub, (b4Al == 2U) ? 4.0f : 512.0f, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(0, 0xFFFFFFFF00000000ULL);
vadds(rowBaseUb, rowBaseUb, 128.0f, 1, 1, 1, 8, 8);
vadds(transF32Ub, transF32Ub, (b4Al == 2U) ? 8.0f : 4.0f, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(0, ~uint64_t(0));
vadds(rowBaseUb + 64U, rowBaseUb, 256.0f, 1, 1, 1, 8, 8);
if (b4Al == 2U) {
vadds(transF32Ub + 64U,  transF32Ub, 16.0f, 1, 1, 1, 8, 8);
vadds(transF32Ub + 128U, transF32Ub, 32.0f, 1, 1, 1, 8, 8);
vadds(transF32Ub + 192U, transF32Ub, 48.0f, 1, 1, 1, 8, 8);
} else {
vadds(rowBaseUb + 128U, rowBaseUb, 512.0f, 1, 1, 1, 8, 8);
vadds(rowBaseUb + 192U, rowBaseUb, 768.0f, 1, 1, 1, 8, 8);
vadds(transF32Ub + 64U, transF32Ub, 8.0f, 1, 1, 1, 8, 8);
}
if (needUnpackX || needUnpackT) vmuls(workUb, classIdxUb, 4.0f, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
if (needUnpackX || needUnpackT) { vadds(workUb, workUb, -4.0f, 1, 1, 1, 8, 8); pipe_barrier(PIPE_V); }
if (b4Al == 4U) {
vadds(transF32Ub + 128U, transF32Ub, 16.0f, 2, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vadds(transF32Ub + 256U, transF32Ub, 32.0f, 4, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
}
vconv_f322s32r(transI32Ub, transF32Ub, static_cast<uint8_t>(b4Al * 2U), 1, 1, 8, 8);
vconv_f322s32r(rowBaseI32, rowBaseUb, b4R, 1, 1, 8, 8);
const uint64_t cMask16 = (C == 16U) ? 0xFFFFULL : ((1ULL << C) - 1ULL);
const uint64_t cMask16x4 = cMask16 * 0x0001000100010001ULL;
if (needUnpackX) {
float cRatio = static_cast<float>(static_cast<int32_t>(C)) * 0.0625f;
vmuls(tOffF32Ub, rowBaseUb, cRatio, b4R, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vadd(tOffF32Ub, tOffF32Ub, workUb, b4R, 1, 1, 1, 8, 8, 0);
pipe_barrier(PIPE_V);
vmins(tOffF32Ub, tOffF32Ub, static_cast<float>(static_cast<int32_t>((totalC - 1U) * 4U)), b4R, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vconv_f322s32r(unpackXOff, tOffF32Ub, b4R, 1, 1, 8, 8);
}
if (needUnpackT && !(needUnpackX && K == C)) {
float kRatio = static_cast<float>(static_cast<int32_t>(K)) * 0.0625f;
vmuls(tF32Clean, rowBaseUb, kRatio, b4R, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vadd(tF32Clean, tF32Clean, workUb, b4R, 1, 1, 1, 8, 8, 0);
pipe_barrier(PIPE_V);
vmins(tF32Clean, tF32Clean, static_cast<float>(static_cast<int32_t>((B * K - 1U) * 4U)), b4R, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vconv_f322s32r(unpackTOff, tF32Clean, b4R, 1, 1, 8, 8);
}
pipe_barrier(PIPE_V);
SyncMTE2ToV();
set_vector_mask(0, ~uint64_t(0));
if constexpr (!std::is_same<T, float>::value) {
const uint8_t cReps = static_cast<uint8_t>((totalC + 63U) >> 6);
__ubuf__ float* convDst = needUnpackX ? xContigF32 : xRawUb;
if constexpr (std::is_same<T, half>::value) vconv_f162f32(convDst, xStage16, cReps, 1, 1, 8, 4);
else vconv_bf162f32(convDst, xStage16, cReps, 1, 1, 8, 4);
pipe_barrier(PIPE_V);
}
if (needUnpackX) {
vgather(reinterpret_cast<__ubuf__ uint32_t*>(xRawUb),
reinterpret_cast<__ubuf__ uint32_t*>(unpackXOff),
static_cast<uint32_t>(reinterpret_cast<uint64_t>(xContigF32)), 8U, b4R);
}
if (needUnpackT) {
__ubuf__ int32_t* tOffSrc = (needUnpackX && K == C) ? unpackXOff : unpackTOff;
vgather(reinterpret_cast<__ubuf__ uint32_t*>(tI32Ub),
reinterpret_cast<__ubuf__ uint32_t*>(tOffSrc),
static_cast<uint32_t>(reinterpret_cast<uint64_t>(tContigI32)), 8U, b4R);
}
if (needUnpackX || needUnpackT) pipe_barrier(PIPE_V);
__ubuf__ uint32_t* tOffU32 = reinterpret_cast<__ubuf__ uint32_t*>(tOffF32Ub);
vconv_s322f32(tF32Ub, tI32Ub, b4R, 1, 1, 8, 8);
vadds(plusUb, xRawUb, 1.0f, b4R, 1, 1, 8, 8);
vshl(tOffU32, reinterpret_cast<__ubuf__ uint32_t*>(tI32Ub), 2U, b4R, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vcmpvs_lt(negBitsUb, tF32Ub, 0.0f, b4R, 1, 1, 8, 8);
vcmpvs_lt(ltCBitsUb, tF32Ub, static_cast<float>(static_cast<int32_t>(C)), b4R, 1, 1, 8, 8);
set_flag(PIPE_V, PIPE_S, EVENT_ID0);
set_vector_mask(~uint64_t(0), ~uint64_t(0));
vand(reinterpret_cast<__ubuf__ uint16_t*>(tOffU32),
reinterpret_cast<__ubuf__ uint16_t*>(tOffU32),
reinterpret_cast<__ubuf__ uint16_t*>(mask60Ub), b4R, 1, 1, 1, 8, 8, 0);
pipe_barrier(PIPE_V);
vor(reinterpret_cast<__ubuf__ uint16_t*>(tOffU32),
reinterpret_cast<__ubuf__ uint16_t*>(tOffU32),
reinterpret_cast<__ubuf__ uint16_t*>(rowBaseI32), b4R, 1, 1, 1, 8, 8, 8);
set_vector_mask(0, ~uint64_t(0));
vadds(tF32Ub, tF32Ub, 1.0f, b4R, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vgather(reinterpret_cast<__ubuf__ uint32_t*>(tScoresUb),
tOffU32,
static_cast<uint32_t>(reinterpret_cast<uint64_t>(xRawUb)), 8U, b4R);
pipe_barrier(PIPE_V);
wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
__ubuf__ uint64_t* neg64 = reinterpret_cast<__ubuf__ uint64_t*>(negBitsUb);
__ubuf__ uint64_t* ltC64 = reinterpret_cast<__ubuf__ uint64_t*>(ltCBitsUb);
__ubuf__ uint64_t* vld64 = reinterpret_cast<__ubuf__ uint64_t*>(validBitsUb);
const uint64_t kMask16 = (K >= 16U) ? 0xFFFFULL : ((1ULL << K) - 1ULL);
const uint64_t kRep16  = kMask16 * 0x0001000100010001ULL;
uint64_t vldArr[4];
uint64_t fold16 = 0ULL;
for (uint32_t g = 0U; g < b4Al; ++g) {
const uint32_t r0 = g << 2;
const uint32_t rem = (B > r0) ? MinU32(4U, B - r0) : 0U;
const uint64_t gMask = (rem == 4U) ? ~uint64_t(0) : ((rem == 0U) ? 0ULL : ((1ULL << (rem << 4)) - 1ULL));
const uint64_t kr = kRep16 & gMask;
uint64_t m = neg64[g] | (~kr);
m |= (m << 1) & 0xFFFEFFFEFFFEFFFEULL;
m |= (m << 2) & 0xFFFCFFFCFFFCFFFCULL;
m |= (m << 4) & 0xFFF0FFF0FFF0FFF0ULL;
m |= (m << 8) & 0xFF00FF00FF00FF00ULL;
const uint64_t vm = (~m) & ltC64[g] & kr;
vldArr[g] = vm;
fold16 |= vm;
}
fold16 |= (fold16 >> 32);
fold16 |= (fold16 >> 16);
const uint32_t anyCol16 = static_cast<uint32_t>(fold16 & 0xFFFFULL);
if (__builtin_expect(anyCol16 == 0U, 0)) {
RunTinyColdZero<T>(yGm, cGm, totalC, yBytes, b4Al);
return;
}
const uint32_t maxP = 32U - static_cast<uint32_t>(__builtin_clz(anyCol16));
const uint64_t fullMaxP16 = (maxP == 16U) ? 0xFFFFULL : ((1ULL << maxP) - 1ULL);
const uint64_t fullMaxP64 = fullMaxP16 * 0x0001000100010001ULL;
bool needVldMask = false;
for (uint32_t g = 0U; g < b4Al; ++g) {
const uint32_t r0 = g << 2;
const uint32_t rem = (B > r0) ? MinU32(4U, B - r0) : 0U;
const uint64_t gMask = (rem == 4U) ? ~uint64_t(0) : ((rem == 0U) ? 0ULL : ((1ULL << (rem << 4)) - 1ULL));
if (vldArr[g] != (fullMaxP64 & gMask)) needVldMask = true;
}
if (C < 16U) {
reinterpret_cast<__ubuf__ uint64_t*>(packMaskUb)[0] = cMask16x4;
}
const uint32_t totVecs = maxP * b4Al;
const uint8_t  totVecs8 = static_cast<uint8_t>(totVecs);
const uint8_t  gathR = static_cast<uint8_t>((totVecs * 8U + 63U) >> 6);
const uint8_t  pRepStride = static_cast<uint8_t>(b4Al * 8U);
const uint8_t  maxP8 = static_cast<uint8_t>(maxP);
set_vector_mask(0, ~uint64_t(0));
__ubuf__ float* lblSrc = tF32Ub;
if (needVldMask) {
for (uint32_t g = 0U; g < b4Al; ++g) vld64[g] = vldArr[g];
SyncSToV();
vsel(tF32Clean, tF32Ub, validBitsUb, b4R, 1, 1, 1, 8, 8, 8, 1);
vsel(tValidF32Ub, oneVecUb, validBitsUb, b4R, 1, 1, 1, 8, 0, 8, 1);
lblSrc = tF32Clean;
vgather(reinterpret_cast<__ubuf__ uint32_t*>(colScoreUb),
reinterpret_cast<__ubuf__ uint32_t*>(transI32Ub),
static_cast<uint32_t>(reinterpret_cast<uint64_t>(tScoresUb)), 8U, gathR);
pipe_barrier(PIPE_V);
vgather(reinterpret_cast<__ubuf__ uint32_t*>(colLblUb),
reinterpret_cast<__ubuf__ uint32_t*>(transI32Ub),
static_cast<uint32_t>(reinterpret_cast<uint64_t>(lblSrc)), 8U, gathR);
vgather(reinterpret_cast<__ubuf__ uint32_t*>(colVldUb),
reinterpret_cast<__ubuf__ uint32_t*>(transI32Ub),
static_cast<uint32_t>(reinterpret_cast<uint64_t>(tValidF32Ub)), 8U, gathR);
vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(sVecBrc),
reinterpret_cast<__ubuf__ uint32_t*>(colScoreUb), 1, 8, totVecs8);
pipe_barrier(PIPE_V);
} else {
vgather(reinterpret_cast<__ubuf__ uint32_t*>(colScoreUb),
reinterpret_cast<__ubuf__ uint32_t*>(transI32Ub),
static_cast<uint32_t>(reinterpret_cast<uint64_t>(tScoresUb)), 8U, gathR);
vgather(reinterpret_cast<__ubuf__ uint32_t*>(colLblUb),
reinterpret_cast<__ubuf__ uint32_t*>(transI32Ub),
static_cast<uint32_t>(reinterpret_cast<uint64_t>(lblSrc)), 8U, gathR);
pipe_barrier(PIPE_V);
vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(sVecBrc),
reinterpret_cast<__ubuf__ uint32_t*>(colScoreUb), 1, 8, totVecs8);
if (C < 16U) SyncSToV();
pipe_barrier(PIPE_V);
}
vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(tLblBrc),
reinterpret_cast<__ubuf__ uint32_t*>(colLblUb), 1, 8, totVecs8);
if (needVldMask) {
vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(vldBrc),
reinterpret_cast<__ubuf__ uint32_t*>(colVldUb), 1, 8, totVecs8);
}
for (uint32_t g = 0U; g < b4Al; ++g) {
vsubrelu(tmpAll + (g << 6), plusUb + (g << 6), sVecBrc + (g << 6),
maxP8, 1, 1, 1, pRepStride, 0, pRepStride);
}
pipe_barrier(PIPE_V);
vcmpv_eq(eqBitsAll, classIdxUb, tLblBrc, totVecs8, 1, 1, 1, 8, 0, 8);
if (needVldMask) {
vmul(tmpAll, tmpAll, vldBrc, totVecs8, 1, 1, 1, 8, 8, 8);
}
pipe_barrier(PIPE_V);
vsel(oneHotAll, oneVecUb, eqBitsAll, totVecs8, 1, 1, 1, 8, 0, 8, 1);
pipe_barrier(PIPE_V);
uint32_t cp = maxP;
while (cp > 1U) {
const uint32_t half = cp >> 1;
const uint32_t s1 = ((cp - half) * b4Al) << 6;
const uint8_t hReps = static_cast<uint8_t>(half * b4Al);
vadd(oneHotAll, oneHotAll, oneHotAll + s1, hReps, 1, 1, 1, 8, 8, 8);
vadd(tmpAll, tmpAll, tmpAll + s1, hReps, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
cp -= half;
}
vconv_f322s32r(tI32Ub, oneHotAll, b4R, 1, 1, 8, 8);
vcmpvs_eq(nonTgtBitsUb, oneHotAll, 0.0f, b4R, 1, 1, 8, 8);
vector_dup(workUb, 0.0f, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
if (C < 16U) {
set_mask_count();
set_vector_mask(0, 64ULL);
vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(packedCntUb),
reinterpret_cast<__ubuf__ uint32_t*>(tI32Ub),
packMaskUb, static_cast<uint16_t>(b4Al), 1U, 0U, 8U, 0U);
set_mask_norm();
set_vector_mask(0, ~uint64_t(0));
SyncVToMTE3();
RawStore1D<int32_t>(cGm, packedCntUb, totalC * 4U);
} else {
SyncVToMTE3();
RawStore1D<int32_t>(cGm, tI32Ub, totalC * 4U);
}
vsel(tmpAll, tmpAll, nonTgtBitsUb, b4R, 1, 1, 1, 8, 8, 8, 1);
pipe_barrier(PIPE_V);
set_vector_mask(0, cMask16x4);
float sc = invC;
if (reduction != 0U && (B & 3U) == 0U) {
vcadd(rowSumUb, tmpAll, b4R, 1, 1, 8, 0);
pipe_barrier(PIPE_V);
if (b4Al > 1U) {
set_vector_mask(0, (1ULL << b4Al) - 1ULL);
vcadd(rowSumUb, rowSumUb, 1, 1, 1, 8, 0);
pipe_barrier(PIPE_V);
}
set_vector_mask(0, 1ULL);
sc = invScale;
} else {
vcgadd(workUb, tmpAll, b4R, 1, 1, 8);
pipe_barrier(PIPE_V);
set_vector_mask(0, (1ULL << (b4Al * 8U)) - 1ULL);
vcpadd(rowSumUb, workUb, 1, 1, 1, 8);
pipe_barrier(PIPE_V);
const uint64_t bMask = (1ULL << B) - 1ULL;
set_vector_mask(0, bMask);
if (reduction != 0U) {
vcadd(rowSumUb, rowSumUb, 1, 1, 1, 8, 0);
pipe_barrier(PIPE_V);
set_vector_mask(0, 1ULL);
sc = invScale;
}
}
if constexpr (std::is_same<T, float>::value) {
vmuls(reinterpret_cast<__ubuf__ float*>(yOutUb), rowSumUb, sc, 1, 1, 1, 8, 8);
} else {
vmuls(rowSumUb, rowSumUb, sc, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
if constexpr (std::is_same<T, half>::value) vconv_f322f16(yOutUb, rowSumUb, 1, 1, 1, 4, 8);
else vconv_f322bf16r(yOutUb, rowSumUb, 1, 1, 1, 4, 8);
}
SyncVToMTE3();
RawStore1D<T>(yGm, yOutUb, yBytes);
set_vector_mask(~uint64_t(0), ~uint64_t(0));
pipe_barrier(PIPE_ALL);
}
template <typename T>
__aicore__ inline void RunAivTinyC32(
GM_ADDR xAddr, GM_ADDR tAddr, GM_ADDR yAddr, GM_ADDR cAddr,
const __gm__ MultilabelMarginLossTilingData* td)
{
const uint32_t reduction = td->meta0 & 3U;
const uint32_t B = td->rows32;
const uint32_t C = td->classes32;
const uint32_t K = td->targetW32;
float invC = td->invC;
const float invScale = td->invScale;
const __gm__ T* xGm = reinterpret_cast<const __gm__ T*>(xAddr);
const __gm__ int32_t* tGm = reinterpret_cast<const __gm__ int32_t*>(tAddr);
__gm__ T* yGm = reinterpret_cast<__gm__ T*>(yAddr);
__gm__ int32_t* cGm = reinterpret_cast<__gm__ int32_t*>(cAddr);
__ubuf__ float*    xRawUb      = UbPtr<float>(0U);
__ubuf__ float*    plusUb      = UbPtr<float>(2048U);
__ubuf__ int32_t*  tI32Ub      = UbPtr<int32_t>(4096U);
__ubuf__ float*    tF32Ub      = UbPtr<float>(6144U);
__ubuf__ float*    countsF32Ub = UbPtr<float>(8192U);
__ubuf__ float*    acc0Ub      = UbPtr<float>(10240U);
__ubuf__ T*        xStage16    = UbPtr<T>(12288U);
__ubuf__ float*    xContigF32  = UbPtr<float>(13312U);
__ubuf__ int32_t*  tContigI32  = UbPtr<int32_t>(15360U);
__ubuf__ float*    classIdxUb  = UbPtr<float>(17408U);
__ubuf__ float*    rowBaseUb   = UbPtr<float>(17664U);
__ubuf__ float*    oneVecUb    = UbPtr<float>(19712U);
__ubuf__ float*    cmpMaskUb   = UbPtr<float>(19968U);
__ubuf__ uint8_t*  negBitsUb   = UbPtr<uint8_t>(20224U);
__ubuf__ uint8_t*  ltCBitsUb   = UbPtr<uint8_t>(20288U);
__ubuf__ uint8_t*  validBitsUb = UbPtr<uint8_t>(20352U);
__ubuf__ uint32_t* packMaskUb  = UbPtr<uint32_t>(20416U);
__ubuf__ float*    workUb      = UbPtr<float>(20480U);
__ubuf__ float*    rowSumUb    = UbPtr<float>(20736U);
__ubuf__ T*        yOutUb      = UbPtr<T>(20992U);
__ubuf__ float*    tF32Clean   = UbPtr<float>(21248U);
__ubuf__ float*    tOffF32Ub   = UbPtr<float>(23296U);
__ubuf__ float*    tScoresUb   = UbPtr<float>(25344U);
__ubuf__ float*    tValidF32Ub = UbPtr<float>(27392U);
__ubuf__ int32_t*  unpackXOff  = UbPtr<int32_t>(29440U);
__ubuf__ int32_t*  unpackTOff  = UbPtr<int32_t>(31488U);
__ubuf__ float*    transF32Ub  = UbPtr<float>(33536U);
__ubuf__ int32_t*  transI32Ub  = reinterpret_cast<__ubuf__ int32_t*>(transF32Ub);
__ubuf__ float*    colLblUb    = UbPtr<float>(41728U);
__ubuf__ float*    colScoreUb  = UbPtr<float>(45824U);
__ubuf__ float*    colVldUb    = UbPtr<float>(49920U);
__ubuf__ uint8_t*  eqBitsAll   = UbPtr<uint8_t>(54016U);
__ubuf__ float*    brcTmp      = UbPtr<float>(55040U);
__ubuf__ float*    tmpAll      = UbPtr<float>(87808U);
__ubuf__ float*    oneHotAll   = UbPtr<float>(120576U);
__ubuf__ int32_t*  rowBaseI32  = UbPtr<int32_t>(153344U);
__ubuf__ int32_t*  mask124Ub   = UbPtr<int32_t>(155392U);
__ubuf__ uint8_t*  nonTgtBitsUb= UbPtr<uint8_t>(155648U);
__ubuf__ int32_t*  packedCntUb = reinterpret_cast<__ubuf__ int32_t*>(brcTmp);
const uint32_t totalC = B * C;
const uint32_t yBytes = (reduction == 0U ? B : 1U) * static_cast<uint32_t>(sizeof(T));
const uint32_t b2Al   = (B + 1U) >> 1;
const uint32_t b2Pow  = (B <= 4U) ? 2U : ((B <= 8U) ? 4U : 8U);
const uint8_t  b2R    = static_cast<uint8_t>(b2Al);
const uint8_t  b2PowR = static_cast<uint8_t>(b2Pow);
if (__builtin_expect(K == 0U, 0)) {
RunTinyColdZero<T>(yGm, cGm, totalC, yBytes, b2Al);
return;
}
const bool needUnpackX = (C != 32U);
const bool needUnpackT = (K != 32U);
if constexpr (std::is_same<T, float>::value) {
RawLoad1D<float>(needUnpackX ? xContigF32 : xRawUb, xGm, totalC * 4U);
} else {
RawLoad1D<T>(xStage16, xGm, totalC * 2U);
}
RawLoad1D<int32_t>(needUnpackT ? tContigI32 : tI32Ub, tGm, B * K * 4U);
set_mask_norm();
set_vector_mask(0, ~uint64_t(0));
vector_dup(oneVecUb, 1.0f, 1, 1, 1, 8, 8);
vector_dup(cmpMaskUb, 0.0f, 1, 1, 1, 8, 8);
vector_dup(mask124Ub, 124, 1, 1, 1, 8, 8);
vector_dup(classIdxUb, 1.0f, 1, 1, 1, 8, 8);
vector_dup(rowBaseUb, 0.0f, 1, 1, 1, 8, 8);
vector_dup(transF32Ub, 0.0f, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_cmpmask(cmpMaskUb);
set_vector_mask(0, 0xAAAAAAAAAAAAAAAAULL);
vadds(classIdxUb, classIdxUb, 1.0f, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(0, 0xCCCCCCCCCCCCCCCCULL);
vadds(classIdxUb, classIdxUb, 2.0f, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(0, 0xF0F0F0F0F0F0F0F0ULL);
vadds(classIdxUb, classIdxUb, 4.0f, 1, 1, 1, 8, 8);
vadds(transF32Ub, transF32Ub, 128.0f, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(0, 0xFF00FF00FF00FF00ULL);
vadds(classIdxUb, classIdxUb, 8.0f, 1, 1, 1, 8, 8);
vadds(transF32Ub, transF32Ub, 256.0f, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(0, 0xFFFF0000FFFF0000ULL);
vadds(classIdxUb, classIdxUb, 16.0f, 1, 1, 1, 8, 8);
vadds(transF32Ub, transF32Ub, (b2Pow == 2U) ? 4.0f : 512.0f, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(0, 0xFFFFFFFF00000000ULL);
vadds(rowBaseUb, rowBaseUb, 128.0f, 1, 1, 1, 8, 8);
vadds(transF32Ub, transF32Ub, (b2Pow == 8U) ? 1024.0f : ((b2Pow == 4U) ? 4.0f : 8.0f), 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(0, ~uint64_t(0));
float tStep0 = (b2Pow == 8U) ? 4.0f : ((b2Pow == 4U) ? 8.0f : 16.0f);
vadds(rowBaseUb + 64U, rowBaseUb, 256.0f, 1, 1, 1, 8, 8);
vadds(transF32Ub + 64U, transF32Ub, tStep0, 1, 1, 1, 8, 8);
if (needUnpackX || needUnpackT) vmuls(workUb, classIdxUb, 4.0f, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
if (needUnpackX || needUnpackT) { vadds(workUb, workUb, -4.0f, 1, 1, 1, 8, 8); pipe_barrier(PIPE_V); }
if (b2Pow >= 4U) vadds(rowBaseUb + 128U, rowBaseUb, 512.0f, 2, 1, 1, 8, 8);
vadds(transF32Ub + 128U, transF32Ub, tStep0 * 2.0f, 2, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
if (b2Pow >= 8U) vadds(rowBaseUb + 256U, rowBaseUb, 1024.0f, 4, 1, 1, 8, 8);
vadds(transF32Ub + 256U, transF32Ub, tStep0 * 4.0f, 4, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
if (b2Pow >= 4U) {
vadds(transF32Ub + 512U, transF32Ub, tStep0 * 8.0f, 8, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
}
if (b2Pow >= 8U) {
vadds(transF32Ub + 1024U, transF32Ub, tStep0 * 16.0f, 16, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
}
vconv_f322s32r(transI32Ub, transF32Ub, static_cast<uint8_t>(b2Pow * 4U), 1, 1, 8, 8);
vconv_f322s32r(rowBaseI32, rowBaseUb, b2R, 1, 1, 8, 8);
if (needUnpackX) {
float cRatio = static_cast<float>(static_cast<int32_t>(C)) * 0.03125f;
vmuls(tOffF32Ub, rowBaseUb, cRatio, b2R, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vadd(tOffF32Ub, tOffF32Ub, workUb, b2R, 1, 1, 1, 8, 8, 0);
pipe_barrier(PIPE_V);
vmins(tOffF32Ub, tOffF32Ub, static_cast<float>(static_cast<int32_t>((totalC - 1U) * 4U)), b2R, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vconv_f322s32r(unpackXOff, tOffF32Ub, b2R, 1, 1, 8, 8);
}
if (needUnpackT && !(needUnpackX && K == C)) {
float kRatio = static_cast<float>(static_cast<int32_t>(K)) * 0.03125f;
vmuls(tF32Clean, rowBaseUb, kRatio, b2R, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vadd(tF32Clean, tF32Clean, workUb, b2R, 1, 1, 1, 8, 8, 0);
pipe_barrier(PIPE_V);
vmins(tF32Clean, tF32Clean, static_cast<float>(static_cast<int32_t>((B * K - 1U) * 4U)), b2R, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vconv_f322s32r(unpackTOff, tF32Clean, b2R, 1, 1, 8, 8);
}
pipe_barrier(PIPE_V);
SyncMTE2ToV();
set_vector_mask(0, ~uint64_t(0));
if constexpr (!std::is_same<T, float>::value) {
const uint8_t cReps = static_cast<uint8_t>((totalC + 63U) >> 6);
__ubuf__ float* convDst = needUnpackX ? xContigF32 : xRawUb;
if constexpr (std::is_same<T, half>::value) vconv_f162f32(convDst, xStage16, cReps, 1, 1, 8, 4);
else vconv_bf162f32(convDst, xStage16, cReps, 1, 1, 8, 4);
pipe_barrier(PIPE_V);
}
if (needUnpackX) {
vgather(reinterpret_cast<__ubuf__ uint32_t*>(xRawUb),
reinterpret_cast<__ubuf__ uint32_t*>(unpackXOff),
static_cast<uint32_t>(reinterpret_cast<uint64_t>(xContigF32)), 8U, b2R);
}
if (needUnpackT) {
__ubuf__ int32_t* tOffSrc = (needUnpackX && K == C) ? unpackXOff : unpackTOff;
vgather(reinterpret_cast<__ubuf__ uint32_t*>(tI32Ub),
reinterpret_cast<__ubuf__ uint32_t*>(tOffSrc),
static_cast<uint32_t>(reinterpret_cast<uint64_t>(tContigI32)), 8U, b2R);
}
if (needUnpackX || needUnpackT) pipe_barrier(PIPE_V);
__ubuf__ uint32_t* tOffU32 = reinterpret_cast<__ubuf__ uint32_t*>(tOffF32Ub);
vconv_s322f32(tF32Ub, tI32Ub, b2R, 1, 1, 8, 8);
vadds(plusUb, xRawUb, 1.0f, b2R, 1, 1, 8, 8);
vshl(tOffU32, reinterpret_cast<__ubuf__ uint32_t*>(tI32Ub), 2U, b2R, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vcmpvs_lt(negBitsUb, tF32Ub, 0.0f, b2R, 1, 1, 8, 8);
vcmpvs_lt(ltCBitsUb, tF32Ub, static_cast<float>(static_cast<int32_t>(C)), b2R, 1, 1, 8, 8);
set_flag(PIPE_V, PIPE_S, EVENT_ID0);
set_vector_mask(~uint64_t(0), ~uint64_t(0));
vand(reinterpret_cast<__ubuf__ uint16_t*>(tOffU32),
reinterpret_cast<__ubuf__ uint16_t*>(tOffU32),
reinterpret_cast<__ubuf__ uint16_t*>(mask124Ub), b2R, 1, 1, 1, 8, 8, 0);
pipe_barrier(PIPE_V);
vor(reinterpret_cast<__ubuf__ uint16_t*>(tOffU32),
reinterpret_cast<__ubuf__ uint16_t*>(tOffU32),
reinterpret_cast<__ubuf__ uint16_t*>(rowBaseI32), b2R, 1, 1, 1, 8, 8, 8);
set_vector_mask(0, ~uint64_t(0));
vadds(tF32Ub, tF32Ub, 1.0f, b2R, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vgather(reinterpret_cast<__ubuf__ uint32_t*>(tScoresUb),
tOffU32,
static_cast<uint32_t>(reinterpret_cast<uint64_t>(xRawUb)), 8U, b2R);
pipe_barrier(PIPE_V);
wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
__ubuf__ uint64_t* neg64 = reinterpret_cast<__ubuf__ uint64_t*>(negBitsUb);
__ubuf__ uint64_t* ltC64 = reinterpret_cast<__ubuf__ uint64_t*>(ltCBitsUb);
__ubuf__ uint64_t* vld64 = reinterpret_cast<__ubuf__ uint64_t*>(validBitsUb);
const uint64_t kMask32 = (K >= 32U) ? 0xFFFFFFFFULL : ((1ULL << K) - 1ULL);
const uint64_t kRep32  = kMask32 | (kMask32 << 32);
uint64_t vldArr[8];
uint64_t fold32 = 0ULL;
for (uint32_t g = 0U; g < b2Pow; ++g) {
const uint32_t r0 = g << 1;
const uint32_t rem = (B > r0) ? MinU32(2U, B - r0) : 0U;
const uint64_t gMask = (rem == 2U) ? ~uint64_t(0) : ((rem == 1U) ? 0xFFFFFFFFULL : 0ULL);
const uint64_t kr = kRep32 & gMask;
uint64_t m = neg64[g] | (~kr);
m |= (m << 1)  & 0xFFFFFFFEFFFFFFFEULL;
m |= (m << 2)  & 0xFFFFFFFCFFFFFFFCULL;
m |= (m << 4)  & 0xFFFFFFF0FFFFFFF0ULL;
m |= (m << 8)  & 0xFFFFFF00FFFFFF00ULL;
m |= (m << 16) & 0xFFFF0000FFFF0000ULL;
const uint64_t vm = (~m) & ltC64[g] & kr;
vldArr[g] = vm;
fold32 |= vm;
}
fold32 |= (fold32 >> 32);
const uint32_t anyCol32 = static_cast<uint32_t>(fold32 & 0xFFFFFFFFULL);
if (__builtin_expect(anyCol32 == 0U, 0)) {
RunTinyColdZero<T>(yGm, cGm, totalC, yBytes, b2Al);
return;
}
const uint32_t maxP = 32U - static_cast<uint32_t>(__builtin_clz(anyCol32));
const uint64_t fullMaxP32 = (maxP == 32U) ? 0xFFFFFFFFULL : ((1ULL << maxP) - 1ULL);
const uint64_t fullMaxP64 = fullMaxP32 | (fullMaxP32 << 32);
bool needVldMask = false;
for (uint32_t g = 0U; g < b2Pow; ++g) {
const uint32_t r0 = g << 1;
const uint32_t rem = (B > r0) ? MinU32(2U, B - r0) : 0U;
const uint64_t gMask = (rem == 2U) ? ~uint64_t(0) : ((rem == 1U) ? 0xFFFFFFFFULL : 0ULL);
if (vldArr[g] != (fullMaxP64 & gMask)) needVldMask = true;
}
const uint64_t cMask32 = (C == 32U) ? 0xFFFFFFFFULL : ((1ULL << C) - 1ULL);
const uint64_t cMask32x2 = cMask32 | (cMask32 << 32);
if (C < 32U) {
reinterpret_cast<__ubuf__ uint64_t*>(packMaskUb)[0] = cMask32x2;
}
set_vector_mask(0, ~uint64_t(0));
__ubuf__ float* lblSrc32 = tF32Ub;
if (needVldMask) {
for (uint32_t g = 0U; g < b2Pow; ++g) vld64[g] = vldArr[g];
SyncSToV();
vsel(tF32Clean, tF32Ub, validBitsUb, b2PowR, 1, 1, 1, 8, 8, 8, 1);
vsel(tValidF32Ub, oneVecUb, validBitsUb, b2PowR, 1, 1, 1, 8, 0, 8, 1);
lblSrc32 = tF32Clean;
pipe_barrier(PIPE_V);
}
const uint32_t pStep = (b2Pow == 8U) ? 16U : 32U;
const uint8_t pRepStride = static_cast<uint8_t>(b2Pow * 8U);
__ubuf__ float* finalCntF32 = countsF32Ub;
__ubuf__ float* finalAccF32 = acc0Ub;
bool firstChunk = true;
for (uint32_t p0 = 0U; p0 < maxP; p0 += pStep) {
const uint32_t curP = MinU32(pStep, maxP - p0);
const uint8_t curP8 = static_cast<uint8_t>(curP);
const uint32_t chVecs = curP * b2Pow;
const uint8_t chVecs8 = static_cast<uint8_t>(chVecs);
const uint8_t gathR = static_cast<uint8_t>((chVecs * 8U + 63U) >> 6);
__ubuf__ int32_t* tOffPtr = transI32Ub + p0 * b2Pow * 8U;
vgather(reinterpret_cast<__ubuf__ uint32_t*>(colLblUb),
reinterpret_cast<__ubuf__ uint32_t*>(tOffPtr),
static_cast<uint32_t>(reinterpret_cast<uint64_t>(lblSrc32)), 8U, gathR);
vgather(reinterpret_cast<__ubuf__ uint32_t*>(colScoreUb),
reinterpret_cast<__ubuf__ uint32_t*>(tOffPtr),
static_cast<uint32_t>(reinterpret_cast<uint64_t>(tScoresUb)), 8U, gathR);
if (needVldMask) {
vgather(reinterpret_cast<__ubuf__ uint32_t*>(colVldUb),
reinterpret_cast<__ubuf__ uint32_t*>(tOffPtr),
static_cast<uint32_t>(reinterpret_cast<uint64_t>(tValidF32Ub)), 8U, gathR);
}
pipe_barrier(PIPE_V);
vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(brcTmp),
reinterpret_cast<__ubuf__ uint32_t*>(colLblUb), 1, 8, chVecs8);
pipe_barrier(PIPE_V);
vcmpv_eq(eqBitsAll, classIdxUb, brcTmp, chVecs8, 1, 1, 1, 8, 0, 8);
pipe_barrier(PIPE_V);
vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(brcTmp),
reinterpret_cast<__ubuf__ uint32_t*>(colScoreUb), 1, 8, chVecs8);
vsel(oneHotAll, oneVecUb, eqBitsAll, chVecs8, 1, 1, 1, 8, 0, 8, 1);
pipe_barrier(PIPE_V);
for (uint32_t g = 0U; g < b2Al; ++g) {
vsubrelu(tmpAll + (g << 6), plusUb + (g << 6), brcTmp + (g << 6),
curP8, 1, 1, 1, pRepStride, 0, pRepStride);
}
pipe_barrier(PIPE_V);
if (needVldMask) {
vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(brcTmp),
reinterpret_cast<__ubuf__ uint32_t*>(colVldUb), 1, 8, chVecs8);
pipe_barrier(PIPE_V);
vmul(tmpAll, tmpAll, brcTmp, chVecs8, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
}
uint32_t cp = curP;
while (cp > 1U) {
const uint32_t half = cp >> 1;
const uint32_t s1 = ((cp - half) * b2Pow) << 6;
const uint8_t hReps = static_cast<uint8_t>(half * b2Pow);
vadd(oneHotAll, oneHotAll, oneHotAll + s1, hReps, 1, 1, 1, 8, 8, 8);
vadd(tmpAll, tmpAll, tmpAll + s1, hReps, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
cp -= half;
}
if (firstChunk) {
if (p0 + curP >= maxP) {
finalCntF32 = oneHotAll;
finalAccF32 = tmpAll;
} else {
vadds(countsF32Ub, oneHotAll, 0.0f, b2R, 1, 1, 8, 8);
vadds(acc0Ub, tmpAll, 0.0f, b2R, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
}
firstChunk = false;
} else {
vadd(countsF32Ub, countsF32Ub, oneHotAll, b2R, 1, 1, 1, 8, 8, 8);
vadd(acc0Ub, acc0Ub, tmpAll, b2R, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
}
}
vconv_f322s32r(tI32Ub, finalCntF32, b2R, 1, 1, 8, 8);
vcmpvs_eq(nonTgtBitsUb, finalCntF32, 0.0f, b2R, 1, 1, 8, 8);
vector_dup(workUb, 0.0f, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
if (C < 32U) {
if (!needVldMask) SyncSToV();
set_mask_count();
set_vector_mask(0, 64ULL);
vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(packedCntUb),
reinterpret_cast<__ubuf__ uint32_t*>(tI32Ub),
packMaskUb, static_cast<uint16_t>(b2Al), 1U, 0U, 8U, 0U);
set_mask_norm();
set_vector_mask(0, ~uint64_t(0));
SyncVToMTE3();
RawStore1D<int32_t>(cGm, packedCntUb, totalC * 4U);
} else {
SyncVToMTE3();
RawStore1D<int32_t>(cGm, tI32Ub, totalC * 4U);
}
vsel(finalAccF32, finalAccF32, nonTgtBitsUb, b2R, 1, 1, 1, 8, 8, 8, 1);
pipe_barrier(PIPE_V);
set_vector_mask(0, cMask32x2);
float sc = invC;
if (reduction != 0U && (B & 1U) == 0U) {
vcadd(workUb, finalAccF32, b2R, 1, 1, 8, 0);
pipe_barrier(PIPE_V);
if (b2Al > 1U) {
set_vector_mask(0, (1ULL << b2Al) - 1ULL);
vcadd(workUb, workUb, 1, 1, 1, 8, 0);
pipe_barrier(PIPE_V);
}
set_vector_mask(0, 1ULL);
sc = invScale;
} else {
vcgadd(workUb, finalAccF32, b2R, 1, 1, 8);
pipe_barrier(PIPE_V);
const uint64_t m8 = (b2Al >= 8U) ? ~uint64_t(0) : ((1ULL << (b2Al * 8U)) - 1ULL);
set_vector_mask(0, m8);
vcpadd(rowSumUb, workUb, 1, 1, 1, 8);
pipe_barrier(PIPE_V);
set_vector_mask(0, (1ULL << (b2Al * 4U)) - 1ULL);
vcpadd(workUb, rowSumUb, 1, 1, 1, 8);
pipe_barrier(PIPE_V);
const uint64_t bMask = (1ULL << B) - 1ULL;
set_vector_mask(0, bMask);
if (reduction != 0U) {
vcadd(workUb, workUb, 1, 1, 1, 8, 0);
pipe_barrier(PIPE_V);
set_vector_mask(0, 1ULL);
sc = invScale;
}
}
if constexpr (std::is_same<T, float>::value) {
vmuls(reinterpret_cast<__ubuf__ float*>(yOutUb), workUb, sc, 1, 1, 1, 8, 8);
} else {
vmuls(workUb, workUb, sc, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
if constexpr (std::is_same<T, half>::value) vconv_f322f16(yOutUb, workUb, 1, 1, 1, 4, 8);
else vconv_f322bf16r(yOutUb, workUb, 1, 1, 1, 4, 8);
}
SyncVToMTE3();
RawStore1D<T>(yGm, yOutUb, yBytes);
set_vector_mask(~uint64_t(0), ~uint64_t(0));
pipe_barrier(PIPE_ALL);
}
template <typename T>
__aicore__ inline void ProcessTinyC64VecV3(
const __gm__ T* xGm, const __gm__ int32_t* tGm, __gm__ int32_t* cGm,
int64_t r0, uint32_t B, uint32_t C, uint32_t K, uint32_t reduction,
float invC, float invScale, __ubuf__ T* yOutUb)
{
__ubuf__ float*    xRawF32Ub    = UbPtr<float>(0U);
__ubuf__ float*    plusUb       = UbPtr<float>(4096U);
__ubuf__ int32_t*  tI32Ub       = UbPtr<int32_t>(8192U);
__ubuf__ float*    tF32Ub       = UbPtr<float>(12288U);
__ubuf__ float*    countsF32Ub  = UbPtr<float>(16384U);
__ubuf__ float*    acc0Ub       = UbPtr<float>(20480U);
__ubuf__ T*        xStage16     = UbPtr<T>(24576U);
__ubuf__ float*    classIdxUb   = UbPtr<float>(26624U);
__ubuf__ float*    oneVecUb     = UbPtr<float>(26880U);
__ubuf__ float*    cmpMaskUb    = UbPtr<float>(27136U);
__ubuf__ uint8_t*  negBitsUb    = UbPtr<uint8_t>(27392U);
__ubuf__ uint8_t*  ltCBitsUb    = UbPtr<uint8_t>(27648U);
__ubuf__ uint8_t*  validBitsUb  = UbPtr<uint8_t>(27904U);
__ubuf__ float*    workUb       = UbPtr<float>(28160U);
__ubuf__ float*    tF32Clean    = UbPtr<float>(28672U);
__ubuf__ float*    tOffF32Ub    = UbPtr<float>(32768U);
__ubuf__ float*    tScoresUb    = UbPtr<float>(36864U);
__ubuf__ float*    tValidF32Ub  = UbPtr<float>(40960U);
__ubuf__ uint8_t*  eqBitsAll    = UbPtr<uint8_t>(45056U);
__ubuf__ float*    tLblBrc      = UbPtr<float>(46592U);
__ubuf__ float*    sVecBrc      = UbPtr<float>(52736U);
__ubuf__ float*    vldBrc       = UbPtr<float>(58880U);
__ubuf__ float*    transF32Ub   = UbPtr<float>(65024U);
__ubuf__ float*    colLblUb     = UbPtr<float>(65792U);
__ubuf__ float*    colScoreUb   = UbPtr<float>(66560U);
__ubuf__ float*    colVldUb     = UbPtr<float>(67328U);
__ubuf__ float*    tmpAll       = UbPtr<float>(68096U);
__ubuf__ float*    oneHotAll    = UbPtr<float>(117248U);
__ubuf__ uint32_t* packMaskUb   = UbPtr<uint32_t>(166400U);
__ubuf__ int32_t*  mask252Ub    = UbPtr<int32_t>(166656U);
__ubuf__ uint8_t*  nonTgtBitsUb = UbPtr<uint8_t>(166912U);
const uint8_t bReps = static_cast<uint8_t>(B);
const uint32_t lenBytesC = C * 4U;
const uint32_t lenBlksC = (lenBytesC + 31U) >> 5;
const uint32_t ubGapBlksC = 8U - lenBlksC;
if (K == 0U) {
set_mask_norm();
set_vector_mask(0, ~uint64_t(0));
vector_dup(reinterpret_cast<__ubuf__ int32_t*>(countsF32Ub), 0, bReps, 1, 1, 8, 8);
vector_dup(reinterpret_cast<__ubuf__ int32_t*>(yOutUb), 0, 1, 1, 1, 8, 8);
SyncVToMTE3();
RawStore2D<int32_t>(cGm + r0 * static_cast<int64_t>(C), reinterpret_cast<__ubuf__ int32_t*>(countsF32Ub),
static_cast<uint16_t>(B), lenBytesC, ubGapBlksC);
return;
}
const uint32_t lenBytesX = C * static_cast<uint32_t>(sizeof(T));
const uint32_t lenBytesT = K * 4U;
const bool xUnaligned2D = ((lenBytesX & 31U) != 0U);
const bool tUnaligned2D = ((lenBytesT & 31U) != 0U);
const bool cUnalignedStore = ((lenBytesC & 31U) != 0U) && (C < 64U);
__ubuf__ float*   xContigF32 = countsF32Ub;
__ubuf__ int32_t* tContigI32 = reinterpret_cast<__ubuf__ int32_t*>(acc0Ub);
__ubuf__ int32_t* unpackXOff = reinterpret_cast<__ubuf__ int32_t*>(tOffF32Ub);
__ubuf__ int32_t* unpackTOff = reinterpret_cast<__ubuf__ int32_t*>(tScoresUb);
if constexpr (std::is_same<T, float>::value) {
if (xUnaligned2D) {
RawLoad1D<float>(xContigF32, xGm + r0 * static_cast<int64_t>(C), B * lenBytesX);
} else {
const uint32_t ubGapX = 8U - (lenBytesX >> 5);
RawLoad2D<float>(xRawF32Ub, xGm + r0 * static_cast<int64_t>(C), static_cast<uint16_t>(B), lenBytesX, ubGapX);
}
} else {
if (xUnaligned2D) {
RawLoad1D<T>(xStage16, xGm + r0 * static_cast<int64_t>(C), B * lenBytesX);
} else {
const uint32_t ubGapX = 4U - (lenBytesX >> 5);
RawLoad2D<T>(xStage16, xGm + r0 * static_cast<int64_t>(C), static_cast<uint16_t>(B), lenBytesX, ubGapX);
}
}
if (tUnaligned2D) {
RawLoad1D<int32_t>(tContigI32, tGm + r0 * static_cast<int64_t>(K), B * lenBytesT);
} else {
const uint32_t ubGapT = 8U - (lenBytesT >> 5);
RawLoad2D<int32_t>(tI32Ub, tGm + r0 * static_cast<int64_t>(K), static_cast<uint16_t>(B), lenBytesT, ubGapT);
}
const uint32_t bAl8 = (B <= 8U) ? 8U : 16U;
const uint32_t bAl8Shift = (B <= 8U) ? 3U : 4U;
const uint32_t pStepCap = 192U >> bAl8Shift;
const uint32_t tVecs = (pStepCap * bAl8) >> 6;
const uint8_t  tVecs8 = static_cast<uint8_t>(tVecs);
set_mask_norm();
set_vector_mask(0, ~uint64_t(0));
vector_dup(oneVecUb, 1.0f, 1, 1, 1, 8, 8);
vector_dup(cmpMaskUb, 0.0f, 1, 1, 1, 8, 8);
vector_dup(mask252Ub, 252, 1, 1, 1, 8, 8);
vector_dup(classIdxUb, 1.0f, 1, 1, 1, 8, 8);
vector_dup(transF32Ub, 0.0f, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_cmpmask(cmpMaskUb);
set_vector_mask(0, 0xAAAAAAAAAAAAAAAAULL);
vadds(classIdxUb, classIdxUb, 1.0f, 1, 1, 1, 8, 8);
vadds(transF32Ub, transF32Ub, 256.0f, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(0, 0xCCCCCCCCCCCCCCCCULL);
vadds(classIdxUb, classIdxUb, 2.0f, 1, 1, 1, 8, 8);
vadds(transF32Ub, transF32Ub, 512.0f, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(0, 0xF0F0F0F0F0F0F0F0ULL);
vadds(classIdxUb, classIdxUb, 4.0f, 1, 1, 1, 8, 8);
vadds(transF32Ub, transF32Ub, 1024.0f, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(0, 0xFF00FF00FF00FF00ULL);
vadds(classIdxUb, classIdxUb, 8.0f, 1, 1, 1, 8, 8);
vadds(transF32Ub, transF32Ub, (bAl8 == 8U) ? 4.0f : 2048.0f, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(0, 0xFFFF0000FFFF0000ULL);
vadds(classIdxUb, classIdxUb, 16.0f, 1, 1, 1, 8, 8);
vadds(transF32Ub, transF32Ub, (bAl8 == 8U) ? 8.0f : 4.0f, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(0, 0xFFFFFFFF00000000ULL);
vadds(classIdxUb, classIdxUb, 32.0f, 1, 1, 1, 8, 8);
vadds(transF32Ub, transF32Ub, (bAl8 == 8U) ? 16.0f : 8.0f, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(0, ~uint64_t(0));
float vStep = (bAl8 == 8U) ? 32.0f : 16.0f;
vadds(transF32Ub + 64U,  transF32Ub, vStep,        1, 1, 1, 8, 8);
vadds(transF32Ub + 128U, transF32Ub, vStep * 2.0f, 1, 1, 1, 8, 8);
if (xUnaligned2D || tUnaligned2D) vmuls(workUb, classIdxUb, 4.0f, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
if (xUnaligned2D || tUnaligned2D) { vadds(workUb, workUb, -4.0f, 1, 1, 1, 8, 8); pipe_barrier(PIPE_V); }
if (xUnaligned2D) {
float maxOffX = static_cast<float>(static_cast<int32_t>((B * C - 1U) * 4U));
for (uint32_t r = 0U; r < B; ++r) {
vadds(tF32Clean + (r << 6), workUb, static_cast<float>(static_cast<int32_t>(r * C * 4U)), 1, 1, 1, 8, 8);
}
pipe_barrier(PIPE_V);
vmins(tF32Clean, tF32Clean, maxOffX, bReps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vconv_f322s32r(unpackXOff, tF32Clean, bReps, 1, 1, 8, 8);
}
if (tUnaligned2D && !(xUnaligned2D && K == C)) {
float maxOffT = static_cast<float>(static_cast<int32_t>((B * K - 1U) * 4U));
for (uint32_t r = 0U; r < B; ++r) {
vadds(tValidF32Ub + (r << 6), workUb, static_cast<float>(static_cast<int32_t>(r * K * 4U)), 1, 1, 1, 8, 8);
}
pipe_barrier(PIPE_V);
vmins(tValidF32Ub, tValidF32Ub, maxOffT, bReps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vconv_f322s32r(unpackTOff, tValidF32Ub, bReps, 1, 1, 8, 8);
}
if (xUnaligned2D || tUnaligned2D) pipe_barrier(PIPE_V);
SyncMTE2ToV();
if constexpr (!std::is_same<T, float>::value) {
const uint8_t cReps = xUnaligned2D ? static_cast<uint8_t>((B * C + 63U) >> 6) : bReps;
__ubuf__ float* convDst = xUnaligned2D ? xContigF32 : xRawF32Ub;
if constexpr (std::is_same<T, half>::value) vconv_f162f32(convDst, xStage16, cReps, 1, 1, 8, 4);
else vconv_bf162f32(convDst, xStage16, cReps, 1, 1, 8, 4);
pipe_barrier(PIPE_V);
}
if (xUnaligned2D) {
vgather(reinterpret_cast<__ubuf__ uint32_t*>(xRawF32Ub),
reinterpret_cast<__ubuf__ uint32_t*>(unpackXOff),
static_cast<uint32_t>(reinterpret_cast<uint64_t>(xContigF32)), 8U, bReps);
}
if (tUnaligned2D) {
__ubuf__ int32_t* tOffSrc = (xUnaligned2D && K == C) ? unpackXOff : unpackTOff;
vgather(reinterpret_cast<__ubuf__ uint32_t*>(tI32Ub),
reinterpret_cast<__ubuf__ uint32_t*>(tOffSrc),
static_cast<uint32_t>(reinterpret_cast<uint64_t>(tContigI32)), 8U, bReps);
}
if (xUnaligned2D || tUnaligned2D) pipe_barrier(PIPE_V);
__ubuf__ uint32_t* tOffU32 = reinterpret_cast<__ubuf__ uint32_t*>(tOffF32Ub);
__ubuf__ int32_t*  tOffI32 = reinterpret_cast<__ubuf__ int32_t*>(tOffF32Ub);
vconv_s322f32(tF32Ub, tI32Ub, bReps, 1, 1, 8, 8);
vadds(plusUb, xRawF32Ub, 1.0f, bReps, 1, 1, 8, 8);
vshl(tOffU32, reinterpret_cast<__ubuf__ uint32_t*>(tI32Ub), 2U, bReps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vcmpvs_lt(negBitsUb, tF32Ub, 0.0f, bReps, 1, 1, 8, 8);
vcmpvs_lt(ltCBitsUb, tF32Ub, static_cast<float>(static_cast<int32_t>(C)), bReps, 1, 1, 8, 8);
set_flag(PIPE_V, PIPE_S, EVENT_ID0);
set_vector_mask(~uint64_t(0), ~uint64_t(0));
vand(reinterpret_cast<__ubuf__ uint16_t*>(tOffU32),
reinterpret_cast<__ubuf__ uint16_t*>(tOffU32),
reinterpret_cast<__ubuf__ uint16_t*>(mask252Ub), bReps, 1, 1, 1, 8, 8, 0);
set_vector_mask(0, ~uint64_t(0));
pipe_barrier(PIPE_V);
vadds(tF32Ub, tF32Ub, 1.0f, bReps, 1, 1, 8, 8);
for (uint32_t r = 1U; r < B; ++r) {
vadds(tOffI32 + (r << 6), tOffI32 + (r << 6), static_cast<int32_t>(r * 256U), 1, 1, 1, 8, 8);
}
pipe_barrier(PIPE_V);
vgather(reinterpret_cast<__ubuf__ uint32_t*>(tScoresUb),
tOffU32,
static_cast<uint32_t>(reinterpret_cast<uint64_t>(xRawF32Ub)), 8U, bReps);
pipe_barrier(PIPE_V);
wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
__ubuf__ uint64_t* neg64 = reinterpret_cast<__ubuf__ uint64_t*>(negBitsUb);
__ubuf__ uint64_t* ltC64 = reinterpret_cast<__ubuf__ uint64_t*>(ltCBitsUb);
__ubuf__ uint64_t* vld64 = reinterpret_cast<__ubuf__ uint64_t*>(validBitsUb);
const uint64_t kMask = (K >= 64U) ? ~uint64_t(0) : ((uint64_t(1) << K) - 1ULL);
uint64_t vldArr[16];
uint32_t maxP = 0U;
for (uint32_t r = 0U; r < B; ++r) {
const uint64_t neg = neg64[r] | (~kMask);
const uint64_t pref = (neg == 0ULL) ? ~uint64_t(0) : ((neg & (~neg + 1ULL)) - 1ULL);
const uint64_t vm = pref & ltC64[r] & kMask;
vldArr[r] = vm;
if (vm != 0ULL) {
const uint32_t lp = 64U - static_cast<uint32_t>(__builtin_clzll(vm));
if (lp > maxP) maxP = lp;
}
}
if (maxP == 0U) {
set_vector_mask(0, ~uint64_t(0));
vector_dup(reinterpret_cast<__ubuf__ int32_t*>(countsF32Ub), 0, bReps, 1, 1, 8, 8);
vector_dup(reinterpret_cast<__ubuf__ int32_t*>(yOutUb), 0, 1, 1, 1, 8, 8);
SyncVToMTE3();
RawStore2D<int32_t>(cGm + r0 * static_cast<int64_t>(C), reinterpret_cast<__ubuf__ int32_t*>(countsF32Ub),
static_cast<uint16_t>(B), lenBytesC, ubGapBlksC);
return;
}
const uint64_t fullMaxPMask = (maxP == 64U) ? ~uint64_t(0) : ((uint64_t(1) << maxP) - 1ULL);
const uint64_t cMask = (C == 64U) ? ~uint64_t(0) : ((uint64_t(1) << C) - 1ULL);
bool needVldMask = false;
for (uint32_t r = 0U; r < B; ++r) {
if (vldArr[r] != fullMaxPMask) needVldMask = true;
}
if (cUnalignedStore) {
reinterpret_cast<__ubuf__ uint64_t*>(packMaskUb)[0] = cMask;
}
set_vector_mask(0, ~uint64_t(0));
const uint8_t bAl8R = static_cast<uint8_t>(bAl8);
__ubuf__ float* lblSrc64 = tF32Ub;
if (needVldMask) {
for (uint32_t r = 0U; r < B; ++r) vld64[r] = vldArr[r];
for (uint32_t r = B; r < bAl8; ++r) vld64[r] = 0ULL;
SyncSToV();
vsel(tF32Clean, tF32Ub, validBitsUb, bAl8R, 1, 1, 1, 8, 8, 8, 1);
vsel(tValidF32Ub, oneVecUb, validBitsUb, bAl8R, 1, 1, 1, 8, 0, 8, 1);
lblSrc64 = tF32Clean;
pipe_barrier(PIPE_V);
}
__ubuf__ float* finalCntF32 = countsF32Ub;
__ubuf__ float* finalAccF32 = acc0Ub;
bool firstChunk = true;
__ubuf__ int32_t* transI32Ub = reinterpret_cast<__ubuf__ int32_t*>(tOffF32Ub);
for (uint32_t p0 = 0U; p0 < maxP; p0 += pStepCap) {
const uint32_t curP = MinU32(pStepCap, maxP - p0);
const uint32_t chN = curP * bAl8;
const uint8_t chN8 = static_cast<uint8_t>(chN);
const uint8_t chGathR = static_cast<uint8_t>((chN + 63U) >> 6);
const uint8_t chBrcR = static_cast<uint8_t>(chN >> 3);
if (p0 == 0U) {
vconv_f322s32r(transI32Ub, transF32Ub, chGathR, 1, 1, 8, 8);
} else {
vadds(transF32Ub, transF32Ub, static_cast<float>(static_cast<int32_t>(pStepCap * 4U)), tVecs8, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vconv_f322s32r(transI32Ub, transF32Ub, chGathR, 1, 1, 8, 8);
}
pipe_barrier(PIPE_V);
vgather(reinterpret_cast<__ubuf__ uint32_t*>(colLblUb),
reinterpret_cast<__ubuf__ uint32_t*>(transI32Ub),
static_cast<uint32_t>(reinterpret_cast<uint64_t>(lblSrc64)), 8U, chGathR);
vgather(reinterpret_cast<__ubuf__ uint32_t*>(colScoreUb),
reinterpret_cast<__ubuf__ uint32_t*>(transI32Ub),
static_cast<uint32_t>(reinterpret_cast<uint64_t>(tScoresUb)), 8U, chGathR);
if (needVldMask) {
vgather(reinterpret_cast<__ubuf__ uint32_t*>(colVldUb),
reinterpret_cast<__ubuf__ uint32_t*>(transI32Ub),
static_cast<uint32_t>(reinterpret_cast<uint64_t>(tValidF32Ub)), 8U, chGathR);
}
pipe_barrier(PIPE_V);
vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(tLblBrc),
reinterpret_cast<__ubuf__ uint32_t*>(colLblUb), 1, 8, chBrcR);
vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(sVecBrc),
reinterpret_cast<__ubuf__ uint32_t*>(colScoreUb), 1, 8, chBrcR);
if (needVldMask) {
vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(vldBrc),
reinterpret_cast<__ubuf__ uint32_t*>(colVldUb), 1, 8, chBrcR);
}
pipe_barrier(PIPE_V);
vcmpv_eq(eqBitsAll, classIdxUb, tLblBrc, chN8, 1, 1, 0, 8, 0, 1);
const uint8_t curP8 = static_cast<uint8_t>(curP);
const uint8_t dstRS = static_cast<uint8_t>(bAl8 * 8U);
const uint8_t src1RS = static_cast<uint8_t>(bAl8);
for (uint32_t r = 0U; r < B; ++r) {
vsubrelu(tmpAll + (r << 6), plusUb + (r << 6), sVecBrc + (r << 3),
curP8, 1, 1, 0, dstRS, 0, src1RS);
}
pipe_barrier(PIPE_V);
vsel(oneHotAll, oneVecUb, eqBitsAll, chN8, 1, 1, 1, 8, 0, 8, 1);
if (needVldMask) {
vmul(tmpAll, tmpAll, vldBrc, chN8, 1, 1, 0, 8, 8, 1);
}
pipe_barrier(PIPE_V);
uint32_t cp = curP;
while (cp > 1U) {
const uint32_t half = cp >> 1;
const uint32_t s1 = ((cp - half) * bAl8) << 6;
const uint8_t hReps = static_cast<uint8_t>(half * bAl8);
vadd(oneHotAll, oneHotAll, oneHotAll + s1, hReps, 1, 1, 1, 8, 8, 8);
vadd(tmpAll, tmpAll, tmpAll + s1, hReps, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
cp -= half;
}
if (firstChunk) {
if (p0 + curP >= maxP) {
finalCntF32 = oneHotAll;
finalAccF32 = tmpAll;
} else {
vadds(countsF32Ub, oneHotAll, 0.0f, bReps, 1, 1, 8, 8);
vadds(acc0Ub, tmpAll, 0.0f, bReps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
}
firstChunk = false;
} else {
vadd(countsF32Ub, countsF32Ub, oneHotAll, bReps, 1, 1, 1, 8, 8, 8);
vadd(acc0Ub, acc0Ub, tmpAll, bReps, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
}
}
__ubuf__ int32_t* countsI32Ub = tI32Ub;
vconv_f322s32r(countsI32Ub, finalCntF32, bReps, 1, 1, 8, 8);
vcmpvs_eq(nonTgtBitsUb, finalCntF32, 0.0f, bReps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
if (cUnalignedStore) {
if (!needVldMask) SyncSToV();
set_mask_count();
set_vector_mask(0, 64ULL);
vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(tOffF32Ub),
reinterpret_cast<__ubuf__ uint32_t*>(countsI32Ub),
packMaskUb, static_cast<uint16_t>(B), 1U, 0U, 8U, 0U);
set_mask_norm();
set_vector_mask(0, ~uint64_t(0));
SyncVToMTE3();
RawStore1D<int32_t>(cGm + r0 * static_cast<int64_t>(C),
reinterpret_cast<__ubuf__ int32_t*>(tOffF32Ub), B * lenBytesC);
} else {
SyncVToMTE3();
RawStore2D<int32_t>(cGm + r0 * static_cast<int64_t>(C), countsI32Ub,
static_cast<uint16_t>(B), lenBytesC, ubGapBlksC);
}
vsel(finalAccF32, finalAccF32, nonTgtBitsUb, bReps, 1, 1, 1, 8, 8, 8, 1);
pipe_barrier(PIPE_V);
set_vector_mask(0, cMask);
vcadd(workUb, finalAccF32, bReps, 1, 1, 8, 0);
pipe_barrier(PIPE_V);
const uint64_t bMask = (uint64_t(1) << B) - 1ULL;
set_vector_mask(0, bMask);
float scale = invC;
if (reduction != 0U) {
vcadd(workUb, workUb, 1, 1, 1, 8, 0);
pipe_barrier(PIPE_V);
set_vector_mask(0, 1ULL);
scale = invScale;
}
if constexpr (std::is_same<T, float>::value) {
vmuls(reinterpret_cast<__ubuf__ float*>(yOutUb), workUb, scale, 1, 1, 1, 8, 8);
} else {
vmuls(workUb, workUb, scale, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
if constexpr (std::is_same<T, half>::value) vconv_f322f16(yOutUb, workUb, 1, 1, 1, 4, 8);
else vconv_f322bf16r(yOutUb, workUb, 1, 1, 1, 4, 8);
}
}
template <typename T, bool WriteYDirect>
static __attribute__((noinline)) __aicore__ void ProcessBatchC64PipeV(
const __gm__ T* xGm, const __gm__ int32_t* tGm, __gm__ int32_t* cGm,
__gm__ T* yGm, __gm__ float* wsFloatOutGm,
int64_t rBeg, int64_t rEnd, uint32_t C, uint32_t K, uint32_t reduction,
float invC, float* outSum, float* outCorr, uint32_t cStoreStride = 0U)
{
if (rBeg >= rEnd) return;
__ubuf__ float*    xRawF32Ub     = UbPtr<float>(0U);
__ubuf__ float*    plusUb        = UbPtr<float>(4096U);
__ubuf__ int32_t*  tI32Ub        = UbPtr<int32_t>(8192U);
__ubuf__ float*    tF32Ub        = UbPtr<float>(12288U);
__ubuf__ float*    countsF32Ub   = UbPtr<float>(16384U);
__ubuf__ float*    acc0Ub        = UbPtr<float>(20480U);
__ubuf__ T*        xStage16      = UbPtr<T>(24576U);
__ubuf__ float*    classIdxUb    = UbPtr<float>(26624U);
__ubuf__ float*    oneVecUb      = UbPtr<float>(26880U);
__ubuf__ float*    cmpMaskUb     = UbPtr<float>(27136U);
__ubuf__ uint8_t*  negBitsUb     = UbPtr<uint8_t>(27392U);
__ubuf__ uint8_t*  ltCBitsUb     = UbPtr<uint8_t>(27648U);
__ubuf__ uint8_t*  validBitsUb   = UbPtr<uint8_t>(27904U);
__ubuf__ float*    workUb        = UbPtr<float>(28160U);
__ubuf__ float*    tF32Clean     = UbPtr<float>(28672U);
__ubuf__ float*    tOffF32Ub     = UbPtr<float>(32768U);
__ubuf__ float*    tScoresUb     = UbPtr<float>(36864U);
__ubuf__ float*    tValidF32Ub   = UbPtr<float>(40960U);
__ubuf__ uint8_t*  eqBitsAll     = UbPtr<uint8_t>(45056U);
__ubuf__ float*    tLblBrc       = UbPtr<float>(46592U);
__ubuf__ float*    sVecBrc       = UbPtr<float>(52736U);
__ubuf__ float*    vldBrc        = UbPtr<float>(58880U);
__ubuf__ int32_t*  transI32Work  = UbPtr<int32_t>(65024U);
__ubuf__ float*    colLblUb      = UbPtr<float>(65792U);
__ubuf__ float*    colScoreUb    = UbPtr<float>(66560U);
__ubuf__ float*    colVldUb      = UbPtr<float>(67328U);
__ubuf__ float*    tmpAll        = UbPtr<float>(68096U);
__ubuf__ float*    oneHotAll     = UbPtr<float>(117248U);
__ubuf__ float*    yOutF32Ub     = UbPtr<float>(166400U);
__ubuf__ T*        yOutTUb       = UbPtr<T>(166656U);
__ubuf__ uint32_t* packMaskUb    = UbPtr<uint32_t>(166912U);
__ubuf__ int32_t*  unpackXOff    = UbPtr<int32_t>(167168U);
__ubuf__ int32_t*  unpackTOff    = UbPtr<int32_t>(171264U);
__ubuf__ float*    xContigF32    = UbPtr<float>(175360U);
__ubuf__ int32_t*  tContigI32    = UbPtr<int32_t>(179456U);
__ubuf__ float*    transF32Init  = UbPtr<float>(183552U);
__ubuf__ int32_t*  transI32Init  = reinterpret_cast<__ubuf__ int32_t*>(transF32Init);
const uint32_t totalRows = static_cast<uint32_t>(rEnd - rBeg);
const uint32_t bAl8 = (totalRows <= 8U) ? 8U : 16U;
const uint32_t maxB = (totalRows < 16U) ? totalRows : 16U;
const uint32_t lenBytesX = C * static_cast<uint32_t>(sizeof(T));
const uint32_t lenBytesT = K * 4U;
const bool xUnaligned2D = ((lenBytesX & 31U) != 0U);
const bool tUnaligned2D = (K > 0U) && ((lenBytesT & 31U) != 0U);
const uint32_t effC = (cStoreStride != 0U) ? cStoreStride : C;
const uint32_t lenBytesStoreC = effC * 4U;
const uint32_t lenBlksStoreC = (lenBytesStoreC + 31U) >> 5;
const uint32_t ubGapBlksStoreC = 8U - lenBlksStoreC;
const uint64_t cMask = (C == 64U) ? ~uint64_t(0) : ((uint64_t(1) << C) - 1ULL);
if (cStoreStride == 0U && C < 64U) {
reinterpret_cast<__ubuf__ uint64_t*>(packMaskUb)[0] = cMask;
SyncSToV();
}
set_mask_norm();
set_vector_mask(0, ~uint64_t(0));
vector_dup(oneVecUb, 1.0f, 1, 1, 1, 8, 8);
vector_dup(classIdxUb, 0.0f, 1, 1, 1, 8, 8);
vector_dup(transF32Init, 0.0f, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(0, 0xAAAAAAAAAAAAAAAAULL);
vadds(classIdxUb, classIdxUb, 1.0f, 1, 1, 1, 8, 8);
vadds(transF32Init, transF32Init, 256.0f, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(0, 0xCCCCCCCCCCCCCCCCULL);
vadds(classIdxUb, classIdxUb, 2.0f, 1, 1, 1, 8, 8);
vadds(transF32Init, transF32Init, 512.0f, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(0, 0xF0F0F0F0F0F0F0F0ULL);
vadds(classIdxUb, classIdxUb, 4.0f, 1, 1, 1, 8, 8);
vadds(transF32Init, transF32Init, 1024.0f, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(0, 0xFF00FF00FF00FF00ULL);
vadds(classIdxUb, classIdxUb, 8.0f, 1, 1, 1, 8, 8);
vadds(transF32Init, transF32Init, (bAl8 == 8U) ? 4.0f : 2048.0f, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(0, 0xFFFF0000FFFF0000ULL);
vadds(classIdxUb, classIdxUb, 16.0f, 1, 1, 1, 8, 8);
vadds(transF32Init, transF32Init, (bAl8 == 8U) ? 8.0f : 4.0f, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(0, 0xFFFFFFFF00000000ULL);
vadds(classIdxUb, classIdxUb, 32.0f, 1, 1, 1, 8, 8);
vadds(transF32Init, transF32Init, (bAl8 == 8U) ? 16.0f : 8.0f, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(0, ~uint64_t(0));
vadds(transF32Init + 64U, transF32Init, (bAl8 == 8U) ? 32.0f : 16.0f, 1, 1, 1, 8, 8);
vadds(transF32Init + 128U, transF32Init, (bAl8 == 8U) ? 64.0f : 32.0f, 1, 1, 1, 8, 8);
if (xUnaligned2D || tUnaligned2D) vmuls(workUb, classIdxUb, 4.0f, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vconv_f322s32r(transI32Init, transF32Init, 3, 1, 1, 8, 8);
if (maxB > 1U && (xUnaligned2D || tUnaligned2D)) {
const uint8_t mReps = static_cast<uint8_t>(maxB);
if (xUnaligned2D) {
const uint32_t cByteStep = C * 4U;
for (uint32_t r = 0U; r < maxB; ++r) {
vadds(countsF32Ub + (r << 6), workUb,
static_cast<float>(static_cast<int32_t>(r * cByteStep)), 1, 1, 1, 8, 8);
}
pipe_barrier(PIPE_V);
if (C < 64U) {
set_vector_mask(0, (~uint64_t(0)) << C);
vector_dup(countsF32Ub, 0.0f, mReps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(0, ~uint64_t(0));
}
vconv_f322s32r(unpackXOff, countsF32Ub, mReps, 1, 1, 8, 8);
}
if (tUnaligned2D && !(xUnaligned2D && K == C)) {
const uint32_t kByteStep = K * 4U;
for (uint32_t r = 0U; r < maxB; ++r) {
vadds(acc0Ub + (r << 6), workUb,
static_cast<float>(static_cast<int32_t>(r * kByteStep)), 1, 1, 1, 8, 8);
}
pipe_barrier(PIPE_V);
if (K < 64U) {
set_vector_mask(0, (~uint64_t(0)) << K);
vector_dup(acc0Ub, 0.0f, mReps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(0, ~uint64_t(0));
}
vconv_f322s32r(unpackTOff, acc0Ub, mReps, 1, 1, 8, 8);
}
pipe_barrier(PIPE_V);
}
int64_t localOff = 0;
for (int64_t r0 = rBeg; r0 < rEnd; r0 += 16) {
const uint32_t B = static_cast<uint32_t>(MinI64(16, rEnd - r0));
const uint8_t bReps = static_cast<uint8_t>(B);
const bool useUnpackX = (B > 1U) && xUnaligned2D;
const bool useUnpackT = (B > 1U) && tUnaligned2D;
if (K == 0U) {
set_vector_mask(0, ~uint64_t(0));
vector_dup(tI32Ub, 0, bReps, 1, 1, 8, 8);
if constexpr (WriteYDirect) vector_dup(reinterpret_cast<__ubuf__ int32_t*>(yOutTUb), 0, 1, 1, 1, 8, 8);
else if (reduction == 0U) vector_dup(yOutF32Ub, 0.0f, 1, 1, 1, 8, 8);
SyncVToMTE3();
if (B == 1U) RawStore1D<int32_t>(cGm + r0 * static_cast<int64_t>(effC), tI32Ub, lenBytesStoreC);
else RawStore2D<int32_t>(cGm + r0 * static_cast<int64_t>(effC), tI32Ub,
static_cast<uint16_t>(B), lenBytesStoreC, ubGapBlksStoreC);
if constexpr (WriteYDirect) RawStore1D<T>(yGm + r0, yOutTUb, B * static_cast<uint32_t>(sizeof(T)));
else if (reduction == 0U) RawStore1D<float>(wsFloatOutGm + localOff, yOutF32Ub, B * 4U);
localOff += static_cast<int64_t>(B);
if (r0 + static_cast<int64_t>(B) < rEnd) { SyncMTE3ToV(); }
continue;
}
if constexpr (std::is_same<T, float>::value) {
if (B == 1U) RawLoad1D<float>(xRawF32Ub, xGm + r0 * static_cast<int64_t>(C), lenBytesX);
else if (useUnpackX) RawLoad1D<float>(xContigF32, xGm + r0 * static_cast<int64_t>(C), B * lenBytesX);
else RawLoad2D<float>(xRawF32Ub, xGm + r0 * static_cast<int64_t>(C),
static_cast<uint16_t>(B), lenBytesX, 8U - (lenBytesX >> 5));
} else {
if (B == 1U) RawLoad1D<T>(xStage16, xGm + r0 * static_cast<int64_t>(C), lenBytesX);
else if (useUnpackX) RawLoad1D<T>(xStage16, xGm + r0 * static_cast<int64_t>(C), B * lenBytesX);
else RawLoad2D<T>(xStage16, xGm + r0 * static_cast<int64_t>(C),
static_cast<uint16_t>(B), lenBytesX, 4U - (lenBytesX >> 5));
}
if (B == 1U) RawLoad1D<int32_t>(tI32Ub, tGm + r0 * static_cast<int64_t>(K), lenBytesT);
else if (useUnpackT) RawLoad1D<int32_t>(tContigI32, tGm + r0 * static_cast<int64_t>(K), B * lenBytesT);
else RawLoad2D<int32_t>(tI32Ub, tGm + r0 * static_cast<int64_t>(K),
static_cast<uint16_t>(B), lenBytesT, 8U - (lenBytesT >> 5));
set_vector_mask(0, ~uint64_t(0));
vector_dup(cmpMaskUb, -1.0f, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_cmpmask(cmpMaskUb);
SyncMTE2ToV();
if constexpr (!std::is_same<T, float>::value) {
if (useUnpackX) {
const uint8_t cReps = static_cast<uint8_t>((B * C + 63U) >> 6);
if constexpr (std::is_same<T, half>::value) vconv_f162f32(xContigF32, xStage16, cReps, 1, 1, 8, 4);
else vconv_bf162f32(xContigF32, xStage16, cReps, 1, 1, 8, 4);
pipe_barrier(PIPE_V);
vgather(reinterpret_cast<__ubuf__ uint32_t*>(xRawF32Ub),
reinterpret_cast<__ubuf__ uint32_t*>(unpackXOff),
static_cast<uint32_t>(reinterpret_cast<uint64_t>(xContigF32)), 8U, bReps);
} else {
if constexpr (std::is_same<T, half>::value) vconv_f162f32(xRawF32Ub, xStage16, bReps, 1, 1, 8, 4);
else vconv_bf162f32(xRawF32Ub, xStage16, bReps, 1, 1, 8, 4);
}
} else if (useUnpackX) {
vgather(reinterpret_cast<__ubuf__ uint32_t*>(xRawF32Ub),
reinterpret_cast<__ubuf__ uint32_t*>(unpackXOff),
static_cast<uint32_t>(reinterpret_cast<uint64_t>(xContigF32)), 8U, bReps);
}
if (useUnpackT) {
__ubuf__ int32_t* tOffSrc = (useUnpackX && K == C) ? unpackXOff : unpackTOff;
vgather(reinterpret_cast<__ubuf__ uint32_t*>(tI32Ub),
reinterpret_cast<__ubuf__ uint32_t*>(tOffSrc),
static_cast<uint32_t>(reinterpret_cast<uint64_t>(tContigI32)), 8U, bReps);
}
if (useUnpackX || useUnpackT || !std::is_same<T, float>::value) pipe_barrier(PIPE_V);
if (K < 64U) {
set_vector_mask(0, (~uint64_t(0)) << K);
vector_dup(tI32Ub, -1, bReps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(0, ~uint64_t(0));
}
vconv_s322f32(tF32Ub, tI32Ub, bReps, 1, 1, 8, 8);
vadds(plusUb, xRawF32Ub, 1.0f, bReps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vcmpvs_lt(negBitsUb, tF32Ub, 0.0f, bReps, 1, 1, 8, 8);
vcmpvs_lt(ltCBitsUb, tF32Ub, static_cast<float>(static_cast<int32_t>(C)), bReps, 1, 1, 8, 8);
SyncVToS();
__ubuf__ uint64_t* neg64 = reinterpret_cast<__ubuf__ uint64_t*>(negBitsUb);
__ubuf__ uint64_t* ltC64 = reinterpret_cast<__ubuf__ uint64_t*>(ltCBitsUb);
__ubuf__ uint64_t* vld64 = reinterpret_cast<__ubuf__ uint64_t*>(validBitsUb);
uint32_t maxP = 0U;
uint64_t vmaskArr[16];
for (uint32_t r = 0U; r < B; ++r) {
const uint64_t neg = neg64[r];
const uint64_t pref = (neg == 0ULL) ? ~uint64_t(0) : ((neg & (~neg + 1ULL)) - 1ULL);
const uint64_t vmask = pref & ltC64[r];
vld64[r] = vmask;
vmaskArr[r] = vmask;
if (vmask != 0ULL) {
const uint32_t lp = 64U - static_cast<uint32_t>(__builtin_clzll(vmask));
if (lp > maxP) maxP = lp;
}
}
if (maxP == 0U) {
set_vector_mask(0, ~uint64_t(0));
vector_dup(tI32Ub, 0, bReps, 1, 1, 8, 8);
if constexpr (WriteYDirect) vector_dup(reinterpret_cast<__ubuf__ int32_t*>(yOutTUb), 0, 1, 1, 1, 8, 8);
else if (reduction == 0U) vector_dup(yOutF32Ub, 0.0f, 1, 1, 1, 8, 8);
SyncVToMTE3();
if (B == 1U) RawStore1D<int32_t>(cGm + r0 * static_cast<int64_t>(effC), tI32Ub, lenBytesStoreC);
else RawStore2D<int32_t>(cGm + r0 * static_cast<int64_t>(effC), tI32Ub,
static_cast<uint16_t>(B), lenBytesStoreC, ubGapBlksStoreC);
if constexpr (WriteYDirect) RawStore1D<T>(yGm + r0, yOutTUb, B * static_cast<uint32_t>(sizeof(T)));
else if (reduction == 0U) RawStore1D<float>(wsFloatOutGm + localOff, yOutF32Ub, B * 4U);
localOff += static_cast<int64_t>(B);
if (r0 + static_cast<int64_t>(B) < rEnd) { SyncMTE3ToV(); SyncVToMTE2(); set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0); wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0); }
continue;
}
const uint64_t fullMaxPMask = (maxP == 64U) ? ~uint64_t(0) : ((uint64_t(1) << maxP) - 1ULL);
bool needVldMask = false;
for (uint32_t r = 0U; r < B; ++r) {
if (vmaskArr[r] != fullMaxPMask) { needVldMask = true; break; }
}
SyncSToV();
set_vector_mask(0, ~uint64_t(0));
vsel(tF32Clean, tF32Ub, validBitsUb, bReps, 1, 1, 1, 8, 8, 8, 1);
vector_dup(cmpMaskUb, 0.0f, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_cmpmask(cmpMaskUb);
vrelu(tOffF32Ub, tF32Clean, bReps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
if (needVldMask) {
vsel(tValidF32Ub, oneVecUb, validBitsUb, bReps, 1, 1, 1, 8, 0, 8, 1);
}
vmuls(tOffF32Ub, tOffF32Ub, 4.0f, bReps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
for (uint32_t r = 1U; r < B; ++r) {
vadds(tOffF32Ub + (r << 6), tOffF32Ub + (r << 6),
static_cast<float>(static_cast<int32_t>(r << 8)), 1, 1, 1, 8, 8);
}
if (B > 1U) pipe_barrier(PIPE_V);
vconv_f322s32r(tI32Ub, tOffF32Ub, bReps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vgather(reinterpret_cast<__ubuf__ uint32_t*>(tScoresUb),
reinterpret_cast<__ubuf__ uint32_t*>(tI32Ub),
static_cast<uint32_t>(reinterpret_cast<uint64_t>(xRawF32Ub)), 8U, bReps);
pipe_barrier(PIPE_V);
__ubuf__ float* finalCntF32 = countsF32Ub;
__ubuf__ float* finalAccF32 = acc0Ub;
if (B == 1U) {
const uint8_t brcR = static_cast<uint8_t>((maxP + 7U) >> 3);
const uint8_t maxP8 = static_cast<uint8_t>(maxP);
vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(tLblBrc),
reinterpret_cast<__ubuf__ uint32_t*>(tF32Clean), 1, 8, brcR);
vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(sVecBrc),
reinterpret_cast<__ubuf__ uint32_t*>(tScoresUb), 1, 8, brcR);
if (needVldMask) {
vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(vldBrc),
reinterpret_cast<__ubuf__ uint32_t*>(tValidF32Ub), 1, 8, brcR);
}
pipe_barrier(PIPE_V);
vcmpv_eq(eqBitsAll, classIdxUb, tLblBrc, maxP8, 1, 1, 0, 8, 0, 1);
vsubrelu(tmpAll, plusUb, sVecBrc, maxP8, 1, 1, 0, 8, 0, 1);
pipe_barrier(PIPE_V);
vsel(oneHotAll, oneVecUb, eqBitsAll, maxP8, 1, 1, 1, 8, 0, 8, 1);
if (needVldMask) {
vmul(tmpAll, tmpAll, vldBrc, maxP8, 1, 1, 0, 8, 8, 1);
}
pipe_barrier(PIPE_V);
uint32_t cur = maxP;
while (cur > 1U) {
const uint32_t half = cur >> 1;
const uint32_t s1 = (cur - half) << 6;
vadd(oneHotAll, oneHotAll, oneHotAll + s1, static_cast<uint8_t>(half), 1, 1, 1, 8, 8, 8);
vadd(tmpAll, tmpAll, tmpAll + s1, static_cast<uint8_t>(half), 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
cur -= half;
}
finalCntF32 = oneHotAll;
finalAccF32 = tmpAll;
} else {
const uint32_t maxChunkP = (bAl8 == 8U) ? 24U : 12U;
bool firstChunk = true;
for (uint32_t p0 = 0U; p0 < maxP; p0 += maxChunkP) {
const uint32_t curP = MinU32(maxChunkP, maxP - p0);
const uint32_t chN = curP * bAl8;
const uint8_t chGathR = static_cast<uint8_t>((chN + 63U) >> 6);
const uint8_t chBrcR  = static_cast<uint8_t>(chN >> 3);
const uint8_t chN8    = static_cast<uint8_t>(chN);
__ubuf__ int32_t* tOffPtr = transI32Init;
if (p0 > 0U) {
vadds(transI32Work, transI32Init, static_cast<int32_t>(p0 * 4U), 3, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
tOffPtr = transI32Work;
}
vgather(reinterpret_cast<__ubuf__ uint32_t*>(colLblUb),
reinterpret_cast<__ubuf__ uint32_t*>(tOffPtr),
static_cast<uint32_t>(reinterpret_cast<uint64_t>(tF32Clean)), 8U, chGathR);
vgather(reinterpret_cast<__ubuf__ uint32_t*>(colScoreUb),
reinterpret_cast<__ubuf__ uint32_t*>(tOffPtr),
static_cast<uint32_t>(reinterpret_cast<uint64_t>(tScoresUb)), 8U, chGathR);
if (needVldMask) {
vgather(reinterpret_cast<__ubuf__ uint32_t*>(colVldUb),
reinterpret_cast<__ubuf__ uint32_t*>(tOffPtr),
static_cast<uint32_t>(reinterpret_cast<uint64_t>(tValidF32Ub)), 8U, chGathR);
}
pipe_barrier(PIPE_V);
vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(tLblBrc),
reinterpret_cast<__ubuf__ uint32_t*>(colLblUb), 1, 8, chBrcR);
vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(sVecBrc),
reinterpret_cast<__ubuf__ uint32_t*>(colScoreUb), 1, 8, chBrcR);
if (needVldMask) {
vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(vldBrc),
reinterpret_cast<__ubuf__ uint32_t*>(colVldUb), 1, 8, chBrcR);
}
pipe_barrier(PIPE_V);
vcmpv_eq(eqBitsAll, classIdxUb, tLblBrc, chN8, 1, 1, 0, 8, 0, 1);
for (uint32_t p = 0U; p < curP; ++p) {
const uint32_t pBase = p * bAl8;
vsubrelu(tmpAll + (pBase << 6), plusUb, sVecBrc + (pBase << 3),
bReps, 1, 1, 0, 8, 8, 1);
}
pipe_barrier(PIPE_V);
vsel(oneHotAll, oneVecUb, eqBitsAll, chN8, 1, 1, 1, 8, 0, 8, 1);
if (needVldMask) {
vmul(tmpAll, tmpAll, vldBrc, chN8, 1, 1, 0, 8, 8, 1);
}
pipe_barrier(PIPE_V);
uint32_t cp = curP;
while (cp > 1U) {
const uint32_t half = cp >> 1;
const uint32_t s1 = ((cp - half) * bAl8) << 6;
const uint8_t hReps = static_cast<uint8_t>(half * bAl8);
vadd(oneHotAll, oneHotAll, oneHotAll + s1, hReps, 1, 1, 1, 8, 8, 8);
vadd(tmpAll, tmpAll, tmpAll + s1, hReps, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
cp -= half;
}
if (firstChunk) {
if (p0 + curP >= maxP) {
finalCntF32 = oneHotAll;
finalAccF32 = tmpAll;
} else {
vadds(countsF32Ub, oneHotAll, 0.0f, bReps, 1, 1, 8, 8);
vadds(acc0Ub, tmpAll, 0.0f, bReps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
}
firstChunk = false;
} else {
vadd(countsF32Ub, countsF32Ub, oneHotAll, bReps, 1, 1, 1, 8, 8, 8);
vadd(acc0Ub, acc0Ub, tmpAll, bReps, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
}
}
}
vconv_f322s32r(tI32Ub, finalCntF32, bReps, 1, 1, 8, 8);
vcmpvs_eq(negBitsUb, finalCntF32, 0.0f, bReps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
if (cStoreStride == 0U && C < 64U && B > 1U) {
set_mask_count();
set_vector_mask(0, 64ULL);
vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(tOffF32Ub),
reinterpret_cast<__ubuf__ uint32_t*>(tI32Ub),
packMaskUb, static_cast<uint16_t>(B), 1U, 0U, 8U, 0U);
set_mask_norm();
set_vector_mask(0, ~uint64_t(0));
SyncVToMTE3();
RawStore1D<int32_t>(cGm + r0 * static_cast<int64_t>(C),
reinterpret_cast<__ubuf__ int32_t*>(tOffF32Ub), B * C * 4U);
} else {
SyncVToMTE3();
if (B == 1U) RawStore1D<int32_t>(cGm + r0 * static_cast<int64_t>(effC), tI32Ub, lenBytesStoreC);
else RawStore2D<int32_t>(cGm + r0 * static_cast<int64_t>(effC), tI32Ub,
static_cast<uint16_t>(B), lenBytesStoreC, ubGapBlksStoreC);
}
vsel(finalAccF32, finalAccF32, negBitsUb, bReps, 1, 1, 1, 8, 8, 8, 1);
pipe_barrier(PIPE_V);
set_vector_mask(0, cMask);
vcadd(workUb, finalAccF32, bReps, 1, 1, 8, 0);
pipe_barrier(PIPE_V);
const uint64_t bMask = (uint64_t(1) << B) - 1ULL;
set_vector_mask(0, bMask);
if constexpr (WriteYDirect) {
if constexpr (std::is_same<T, float>::value) {
vmuls(reinterpret_cast<__ubuf__ float*>(yOutTUb), workUb, invC, 1, 1, 1, 8, 8);
} else {
vmuls(workUb, workUb, invC, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
if constexpr (std::is_same<T, half>::value) vconv_f322f16(yOutTUb, workUb, 1, 1, 1, 4, 8);
else vconv_f322bf16r(yOutTUb, workUb, 1, 1, 1, 4, 8);
}
SyncVToMTE3();
RawStore1D<T>(yGm + r0, yOutTUb, B * static_cast<uint32_t>(sizeof(T)));
} else if (reduction == 0U) {
vmuls(yOutF32Ub, workUb, invC, 1, 1, 1, 8, 8);
SyncVToMTE3();
RawStore1D<float>(wsFloatOutGm + localOff, yOutF32Ub, B * 4U);
} else {
vmuls(workUb, workUb, invC, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vcadd(workUb, workUb, 1, 1, 1, 8, 0);
SyncVToS();
KahanAdd(*outSum, *outCorr, workUb[0]);
}
localOff += static_cast<int64_t>(B);
if (r0 + static_cast<int64_t>(B) < rEnd) {
SyncMTE3ToV();
SyncVToMTE2();
set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
}
}
if constexpr (WriteYDirect) {
set_vector_mask(~uint64_t(0), ~uint64_t(0));
pipe_barrier(PIPE_ALL);
} else {
SyncMTE3ToV();
}
}
template <typename T, bool WriteYDirect = false>
static __attribute__((noinline)) __aicore__ void ProcessBatchC8PipeV(
const __gm__ T* xGm, const __gm__ int32_t* tGm, __gm__ int32_t* cGm,
__gm__ T* yGm, __gm__ float* wsFloatOutGm,
int64_t rBeg, int64_t rEnd, uint32_t C, uint32_t K, uint32_t reduction,
float invC, float* outSum, float* outCorr)
{
if (rBeg >= rEnd) return;
__ubuf__ float*    xRawUb      = UbPtr<float>(0U);
__ubuf__ float*    plusUb      = UbPtr<float>(4096U);
__ubuf__ int32_t*  tI32Ub      = UbPtr<int32_t>(8192U);
__ubuf__ float*    tF32Ub      = UbPtr<float>(12288U);
__ubuf__ T*        xStage16    = UbPtr<T>(16384U);
__ubuf__ float*    xContigF32  = UbPtr<float>(18432U);
__ubuf__ int32_t*  tContigI32  = UbPtr<int32_t>(22528U);
__ubuf__ float*    tF32Clean   = UbPtr<float>(26624U);
__ubuf__ float*    tOffF32Ub   = UbPtr<float>(30720U);
__ubuf__ float*    tScoresUb   = UbPtr<float>(34816U);
__ubuf__ float*    tValidF32Ub = UbPtr<float>(38912U);
__ubuf__ int32_t*  unpackXOff  = UbPtr<int32_t>(43008U);
__ubuf__ int32_t*  unpackTOff  = UbPtr<int32_t>(47104U);
__ubuf__ float*    rowBaseUb   = UbPtr<float>(51200U);
__ubuf__ float*    transF32Ub  = UbPtr<float>(55296U);
__ubuf__ int32_t*  transI32Ub  = reinterpret_cast<__ubuf__ int32_t*>(transF32Ub);
__ubuf__ float*    colLblUb    = UbPtr<float>(59392U);
__ubuf__ float*    colScoreUb  = UbPtr<float>(63488U);
__ubuf__ float*    colVldUb    = UbPtr<float>(67584U);
__ubuf__ float*    classIdxUb  = UbPtr<float>(71680U);
__ubuf__ float*    oneVecUb    = UbPtr<float>(71936U);
__ubuf__ float*    cmpMaskUb   = UbPtr<float>(72192U);
__ubuf__ float*    fourVecUb   = UbPtr<float>(72448U);
__ubuf__ uint8_t*  negBitsUb   = UbPtr<uint8_t>(72704U);
__ubuf__ uint8_t*  ltCBitsUb   = UbPtr<uint8_t>(72960U);
__ubuf__ uint8_t*  validBitsUb = UbPtr<uint8_t>(73216U);
__ubuf__ uint32_t* packMaskUb  = UbPtr<uint32_t>(73472U);
__ubuf__ float*    workUb      = UbPtr<float>(73536U);
__ubuf__ T*        yOutTUb     = UbPtr<T>(74048U);
__ubuf__ uint8_t*  eqBitsAll   = UbPtr<uint8_t>(74560U);
__ubuf__ float*    brcTmp      = UbPtr<float>(75776U);
__ubuf__ float*    tmpAll      = UbPtr<float>(108544U);
__ubuf__ float*    oneHotAll   = UbPtr<float>(141312U);
__ubuf__ int32_t*  packedCntUb = reinterpret_cast<__ubuf__ int32_t*>(brcTmp);
const uint32_t totalRows = static_cast<uint32_t>(rEnd - rBeg);
const uint32_t b8Cap = (totalRows <= 64U) ? 8U : 16U;
const uint32_t maxBatch = b8Cap << 3;
const uint8_t  b8CapR = static_cast<uint8_t>(b8Cap);
const uint8_t  pRepStride = static_cast<uint8_t>(b8Cap << 3);
const uint32_t vecsPerP = b8Cap >> 3;
const bool needUnpackX = (C != 8U);
const bool needUnpackT = (K > 0U) && (K != 8U);
const uint64_t cMask8 = (C == 8U) ? 0xFFULL : ((1ULL << C) - 1ULL);
const uint64_t cMask8x8 = cMask8 * 0x0101010101010101ULL;
const uint32_t kMask8U = (K >= 8U) ? 0xFFU : ((1U << K) - 1U);
set_mask_norm();
set_vector_mask(0, ~uint64_t(0));
vector_dup(oneVecUb, 1.0f, 1, 1, 1, 8, 8);
vector_dup(cmpMaskUb, 0.0f, 1, 1, 1, 8, 8);
vector_dup(fourVecUb, 4.0f, 1, 1, 1, 8, 8);
vector_dup(classIdxUb, 1.0f, 1, 1, 1, 8, 8);
vector_dup(rowBaseUb, 0.0f, 1, 1, 1, 8, 8);
vector_dup(transF32Ub, 0.0f, 1, 1, 1, 8, 8);
if (C < 8U) {
reinterpret_cast<__ubuf__ uint64_t*>(packMaskUb)[0] = cMask8x8;
SyncSToV();
}
pipe_barrier(PIPE_V);
set_cmpmask(cmpMaskUb);
set_vector_mask(0, 0xAAAAAAAAAAAAAAAAULL);
vadds(classIdxUb, classIdxUb, 1.0f, 1, 1, 1, 8, 8);
vadds(transF32Ub, transF32Ub, 32.0f, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(0, 0xCCCCCCCCCCCCCCCCULL);
vadds(classIdxUb, classIdxUb, 2.0f, 1, 1, 1, 8, 8);
vadds(transF32Ub, transF32Ub, 64.0f, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(0, 0xF0F0F0F0F0F0F0F0ULL);
vadds(classIdxUb, classIdxUb, 4.0f, 1, 1, 1, 8, 8);
vadds(transF32Ub, transF32Ub, 128.0f, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(0, 0xFF00FF00FF00FF00ULL);
vadds(rowBaseUb, rowBaseUb, 32.0f, 1, 1, 1, 8, 8);
vadds(transF32Ub, transF32Ub, 256.0f, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(0, 0xFFFF0000FFFF0000ULL);
vadds(rowBaseUb, rowBaseUb, 64.0f, 1, 1, 1, 8, 8);
vadds(transF32Ub, transF32Ub, 512.0f, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(0, 0xFFFFFFFF00000000ULL);
vadds(rowBaseUb, rowBaseUb, 128.0f, 1, 1, 1, 8, 8);
vadds(transF32Ub, transF32Ub, 1024.0f, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(0, ~uint64_t(0));
for (uint32_t span = 1U; span < b8Cap; span <<= 1) {
vadds(rowBaseUb + (span << 6), rowBaseUb, static_cast<float>(static_cast<int32_t>(span * 256U)),
static_cast<uint8_t>(span), 1, 1, 8, 8);
pipe_barrier(PIPE_V);
}
if (b8Cap == 16U) {
vadds(transF32Ub + 64U, transF32Ub, 2048.0f, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
}
for (uint32_t p = 1U; p < 8U; ++p) {
vadds(transF32Ub + p * maxBatch, transF32Ub, static_cast<float>(static_cast<int32_t>(p * 4U)),
static_cast<uint8_t>(vecsPerP), 1, 1, 8, 8);
}
if (needUnpackX || needUnpackT) {
vmuls(workUb, classIdxUb, 4.0f, 1, 1, 1, 8, 8);
}
pipe_barrier(PIPE_V);
vconv_f322s32r(transI32Ub, transF32Ub, static_cast<uint8_t>(8U * vecsPerP), 1, 1, 8, 8);
if (needUnpackX || needUnpackT) {
vadds(workUb, workUb, -4.0f, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
if (needUnpackX) {
float cRatio = static_cast<float>(static_cast<int32_t>(C)) * 0.125f;
vmuls(tOffF32Ub, rowBaseUb, cRatio, b8CapR, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vadd(tOffF32Ub, tOffF32Ub, workUb, b8CapR, 1, 1, 1, 8, 8, 0);
pipe_barrier(PIPE_V);
vmins(tOffF32Ub, tOffF32Ub, static_cast<float>(static_cast<int32_t>((maxBatch * C - 1U) * 4U)),
b8CapR, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vconv_f322s32r(unpackXOff, tOffF32Ub, b8CapR, 1, 1, 8, 8);
}
if (needUnpackT && !(needUnpackX && K == C)) {
float kRatio = static_cast<float>(static_cast<int32_t>(K)) * 0.125f;
vmuls(tF32Clean, rowBaseUb, kRatio, b8CapR, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vadd(tF32Clean, tF32Clean, workUb, b8CapR, 1, 1, 1, 8, 8, 0);
pipe_barrier(PIPE_V);
vmins(tF32Clean, tF32Clean, static_cast<float>(static_cast<int32_t>((maxBatch * K - 1U) * 4U)),
b8CapR, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vconv_f322s32r(unpackTOff, tF32Clean, b8CapR, 1, 1, 8, 8);
}
pipe_barrier(PIPE_V);
}
int64_t localOff = 0;
for (int64_t r0 = rBeg; r0 < rEnd; r0 += static_cast<int64_t>(maxBatch)) {
const uint32_t B = static_cast<uint32_t>(MinI64(static_cast<int64_t>(maxBatch), rEnd - r0));
const uint32_t b8 = (B + 7U) >> 3;
const uint8_t  b8R = static_cast<uint8_t>(b8);
const uint32_t totalC = B * C;
if (K == 0U) {
set_vector_mask(0, ~uint64_t(0));
vector_dup(packedCntUb, 0, b8R, 1, 1, 8, 8);
if constexpr (WriteYDirect) vector_dup(reinterpret_cast<__ubuf__ int32_t*>(yOutTUb), 0, 2, 1, 1, 8, 8);
else if (reduction == 0U) vector_dup(workUb, 0.0f, 2, 1, 1, 8, 8);
SyncVToMTE3();
RawStore1D<int32_t>(cGm + r0 * static_cast<int64_t>(C), packedCntUb, totalC * 4U);
if constexpr (WriteYDirect) RawStore1D<T>(yGm + r0, yOutTUb, B * static_cast<uint32_t>(sizeof(T)));
else if (reduction == 0U) RawStore1D<float>(wsFloatOutGm + localOff, workUb, B * 4U);
localOff += static_cast<int64_t>(B);
if (r0 + static_cast<int64_t>(B) < rEnd) SyncMTE3ToV();
continue;
}
if constexpr (std::is_same<T, float>::value) {
RawLoad1D<float>(needUnpackX ? xContigF32 : xRawUb, xGm + r0 * static_cast<int64_t>(C), totalC * 4U);
} else {
RawLoad1D<T>(xStage16, xGm + r0 * static_cast<int64_t>(C), totalC * 2U);
}
RawLoad1D<int32_t>(needUnpackT ? tContigI32 : tI32Ub, tGm + r0 * static_cast<int64_t>(K), B * K * 4U);
SyncMTE2ToV();
set_vector_mask(0, ~uint64_t(0));
if constexpr (!std::is_same<T, float>::value) {
const uint8_t cReps = static_cast<uint8_t>((totalC + 63U) >> 6);
__ubuf__ float* convDst = needUnpackX ? xContigF32 : xRawUb;
if constexpr (std::is_same<T, half>::value) vconv_f162f32(convDst, xStage16, cReps, 1, 1, 8, 4);
else vconv_bf162f32(convDst, xStage16, cReps, 1, 1, 8, 4);
pipe_barrier(PIPE_V);
}
if (needUnpackX) {
vgather(reinterpret_cast<__ubuf__ uint32_t*>(xRawUb),
reinterpret_cast<__ubuf__ uint32_t*>(unpackXOff),
static_cast<uint32_t>(reinterpret_cast<uint64_t>(xContigF32)), 8U, b8R);
}
if (needUnpackT) {
__ubuf__ int32_t* tOffSrc = (needUnpackX && K == C) ? unpackXOff : unpackTOff;
vgather(reinterpret_cast<__ubuf__ uint32_t*>(tI32Ub),
reinterpret_cast<__ubuf__ uint32_t*>(tOffSrc),
static_cast<uint32_t>(reinterpret_cast<uint64_t>(tContigI32)), 8U, b8R);
}
if (needUnpackX || needUnpackT) pipe_barrier(PIPE_V);
vconv_s322f32(tF32Ub, tI32Ub, b8R, 1, 1, 8, 8);
vadds(plusUb, xRawUb, 1.0f, b8R, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vcmpvs_lt(negBitsUb, tF32Ub, 0.0f, b8R, 1, 1, 8, 8);
vcmpvs_lt(ltCBitsUb, tF32Ub, static_cast<float>(static_cast<int32_t>(C)), b8R, 1, 1, 8, 8);
vrelu(tOffF32Ub, tF32Ub, b8R, 1, 1, 8, 8);
set_flag(PIPE_V, PIPE_S, EVENT_ID0);
pipe_barrier(PIPE_V);
vmins(tOffF32Ub, tOffF32Ub, static_cast<float>(static_cast<int32_t>(C - 1U)), b8R, 1, 1, 8, 8);
vadds(tF32Ub, tF32Ub, 1.0f, b8R, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vmadd(tOffF32Ub, fourVecUb, rowBaseUb, b8R, 1, 1, 1, 8, 0, 8);
pipe_barrier(PIPE_V);
vconv_f322s32r(tI32Ub, tOffF32Ub, b8R, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vgather(reinterpret_cast<__ubuf__ uint32_t*>(tScoresUb),
reinterpret_cast<__ubuf__ uint32_t*>(tI32Ub),
static_cast<uint32_t>(reinterpret_cast<uint64_t>(xRawUb)), 8U, b8R);
pipe_barrier(PIPE_V);
wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
__ubuf__ uint64_t* neg64 = reinterpret_cast<__ubuf__ uint64_t*>(negBitsUb);
__ubuf__ uint64_t* ltC64 = reinterpret_cast<__ubuf__ uint64_t*>(ltCBitsUb);
__ubuf__ uint64_t* vld64 = reinterpret_cast<__ubuf__ uint64_t*>(validBitsUb);
uint64_t negBuf[16];
uint64_t ltCBuf[16];
{
uint32_t g = 0U;
for (; g + 4U <= b8; g += 4U) {
const uint64_t n0 = neg64[g+0U], n1 = neg64[g+1U], n2 = neg64[g+2U], n3 = neg64[g+3U];
const uint64_t l0 = ltC64[g+0U], l1 = ltC64[g+1U], l2 = ltC64[g+2U], l3 = ltC64[g+3U];
negBuf[g+0U]=n0; negBuf[g+1U]=n1; negBuf[g+2U]=n2; negBuf[g+3U]=n3;
ltCBuf[g+0U]=l0; ltCBuf[g+1U]=l1; ltCBuf[g+2U]=l2; ltCBuf[g+3U]=l3;
}
for (; g < b8; ++g) { negBuf[g] = neg64[g]; ltCBuf[g] = ltC64[g]; }
}
uint64_t vldArr[16];
const uint64_t kMask8x8 = static_cast<uint64_t>(kMask8U) * 0x0101010101010101ULL;
const uint64_t notKMask8x8 = ~kMask8x8;
const uint64_t tailRowMask = ((B & 7U) != 0U) ? ((uint64_t(1) << ((B & 7U) << 3)) - 1ULL) : ~uint64_t(0);
uint64_t allVm = 0ULL;
for (uint32_t g = 0U; g < b8; ++g) {
uint64_t m = negBuf[g] | notKMask8x8;
m |= (m << 1) & 0xFEFEFEFEFEFEFEFEULL;
m |= (m << 2) & 0xFCFCFCFCFCFCFCFCULL;
m |= (m << 4) & 0xF0F0F0F0F0F0F0F0ULL;
uint64_t vm64 = (~m) & ltCBuf[g] & kMask8x8;
if (g + 1U == b8) vm64 &= tailRowMask;
vldArr[g] = vm64;
allVm |= vm64;
}
for (uint32_t g = b8; g < b8Cap; ++g) vldArr[g] = 0ULL;
allVm |= (allVm >> 32);
allVm |= (allVm >> 16);
allVm |= (allVm >> 8);
const uint32_t anySlot = static_cast<uint32_t>(allVm & 0xFFULL);
const uint32_t maxP = (anySlot == 0U) ? 0U : (32U - static_cast<uint32_t>(__builtin_clz(anySlot)));
if (maxP == 0U) {
set_vector_mask(0, ~uint64_t(0));
vector_dup(packedCntUb, 0, b8R, 1, 1, 8, 8);
if constexpr (WriteYDirect) vector_dup(reinterpret_cast<__ubuf__ int32_t*>(yOutTUb), 0, 2, 1, 1, 8, 8);
else if (reduction == 0U) vector_dup(workUb, 0.0f, 2, 1, 1, 8, 8);
SyncVToMTE3();
RawStore1D<int32_t>(cGm + r0 * static_cast<int64_t>(C), packedCntUb, totalC * 4U);
if constexpr (WriteYDirect) RawStore1D<T>(yGm + r0, yOutTUb, B * static_cast<uint32_t>(sizeof(T)));
else if (reduction == 0U) RawStore1D<float>(wsFloatOutGm + localOff, workUb, B * 4U);
localOff += static_cast<int64_t>(B);
if (r0 + static_cast<int64_t>(B) < rEnd) {
SyncMTE3ToV();
SyncVToMTE2();
set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
}
continue;
}
const uint64_t fullMaxP8 = (maxP == 8U) ? 0xFFULL : ((1ULL << maxP) - 1ULL);
const uint64_t fullMaxP64 = fullMaxP8 * 0x0101010101010101ULL;
bool needVldMask = (B < maxBatch);
for (uint32_t g = 0U; g < b8Cap; ++g) {
vld64[g] = vldArr[g];
if (vldArr[g] != fullMaxP64) needVldMask = true;
}
const uint32_t totVecs = maxP * b8Cap;
const uint8_t  totVecs8 = static_cast<uint8_t>(totVecs);
const uint8_t  gathR = static_cast<uint8_t>(maxP * vecsPerP);
const uint8_t  maxP8 = static_cast<uint8_t>(maxP);
SyncSToV();
set_vector_mask(0, ~uint64_t(0));
vsel(tF32Clean, tF32Ub, validBitsUb, b8R, 1, 1, 1, 8, 8, 8, 1);
if (needVldMask) vsel(tValidF32Ub, oneVecUb, validBitsUb, b8R, 1, 1, 1, 8, 0, 8, 1);
vgather(reinterpret_cast<__ubuf__ uint32_t*>(colScoreUb),
reinterpret_cast<__ubuf__ uint32_t*>(transI32Ub),
static_cast<uint32_t>(reinterpret_cast<uint64_t>(tScoresUb)), 8U, gathR);
pipe_barrier(PIPE_V);
vgather(reinterpret_cast<__ubuf__ uint32_t*>(colLblUb),
reinterpret_cast<__ubuf__ uint32_t*>(transI32Ub),
static_cast<uint32_t>(reinterpret_cast<uint64_t>(tF32Clean)), 8U, gathR);
if (needVldMask) {
vgather(reinterpret_cast<__ubuf__ uint32_t*>(colVldUb),
reinterpret_cast<__ubuf__ uint32_t*>(transI32Ub),
static_cast<uint32_t>(reinterpret_cast<uint64_t>(tValidF32Ub)), 8U, gathR);
}
vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(brcTmp),
reinterpret_cast<__ubuf__ uint32_t*>(colScoreUb), 1, 8, totVecs8);
pipe_barrier(PIPE_V);
for (uint32_t g = 0U; g < b8; ++g) {
vsubrelu(tmpAll + (g << 6), plusUb + (g << 6), brcTmp + (g << 6),
maxP8, 1, 1, 1, pRepStride, 0, pRepStride);
}
pipe_barrier(PIPE_V);
vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(brcTmp),
reinterpret_cast<__ubuf__ uint32_t*>(colLblUb), 1, 8, totVecs8);
pipe_barrier(PIPE_V);
vcmpv_eq(eqBitsAll, classIdxUb, brcTmp, totVecs8, 1, 1, 1, 8, 0, 8);
pipe_barrier(PIPE_V);
vsel(oneHotAll, oneVecUb, eqBitsAll, totVecs8, 1, 1, 1, 8, 0, 8, 1);
if (needVldMask) {
vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(brcTmp),
reinterpret_cast<__ubuf__ uint32_t*>(colVldUb), 1, 8, totVecs8);
pipe_barrier(PIPE_V);
vmul(tmpAll, tmpAll, brcTmp, totVecs8, 1, 1, 1, 8, 8, 8);
}
pipe_barrier(PIPE_V);
uint32_t cp = maxP;
while (cp > 1U) {
const uint32_t half = cp >> 1;
const uint32_t s1 = ((cp - half) * b8Cap) << 6;
const uint8_t hReps = static_cast<uint8_t>(half * b8Cap);
vadd(oneHotAll, oneHotAll, oneHotAll + s1, hReps, 1, 1, 1, 8, 8, 8);
vadd(tmpAll, tmpAll, tmpAll + s1, hReps, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
cp -= half;
}
vconv_f322s32r(tI32Ub, oneHotAll, b8R, 1, 1, 8, 8);
vcmpvs_eq(negBitsUb, oneHotAll, 0.0f, b8R, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
if (C < 8U) {
set_mask_count();
set_vector_mask(0, 64ULL);
vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(packedCntUb),
reinterpret_cast<__ubuf__ uint32_t*>(tI32Ub),
packMaskUb, static_cast<uint16_t>(b8), 1U, 0U, 8U, 0U);
set_mask_norm();
set_vector_mask(0, ~uint64_t(0));
SyncVToMTE3();
RawStore1D<int32_t>(cGm + r0 * static_cast<int64_t>(C), packedCntUb, totalC * 4U);
} else {
SyncVToMTE3();
RawStore1D<int32_t>(cGm + r0 * static_cast<int64_t>(C), tI32Ub, totalC * 4U);
}
vsel(tmpAll, tmpAll, negBitsUb, b8R, 1, 1, 1, 8, 8, 8, 1);
pipe_barrier(PIPE_V);
set_vector_mask(0, cMask8x8);
vcgadd(workUb, tmpAll, b8R, 1, 1, 8);
pipe_barrier(PIPE_V);
const uint8_t yVecs = (B > 64U) ? 2U : 1U;
set_vector_mask(0, ~uint64_t(0));
if constexpr (WriteYDirect) {
if constexpr (std::is_same<T, float>::value) {
vmuls(reinterpret_cast<__ubuf__ float*>(yOutTUb), workUb, invC, yVecs, 1, 1, 8, 8);
} else {
vmuls(workUb, workUb, invC, yVecs, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
if constexpr (std::is_same<T, half>::value) vconv_f322f16(yOutTUb, workUb, yVecs, 1, 1, 4, 8);
else vconv_f322bf16r(yOutTUb, workUb, yVecs, 1, 1, 4, 8);
}
SyncVToMTE3();
RawStore1D<T>(yGm + r0, yOutTUb, B * static_cast<uint32_t>(sizeof(T)));
} else if (reduction == 0U) {
vmuls(workUb, workUb, invC, yVecs, 1, 1, 8, 8);
SyncVToMTE3();
RawStore1D<float>(wsFloatOutGm + localOff, workUb, B * 4U);
} else {
vmuls(workUb, workUb, invC, yVecs, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
if (B <= 64U) {
const uint64_t bm0 = (B == 64U) ? ~uint64_t(0) : ((uint64_t(1) << B) - 1ULL);
set_vector_mask(0, bm0);
vcadd(workUb, workUb, 1, 1, 1, 8, 0);
} else {
if (B < 128U) {
const uint64_t bm1 = (uint64_t(1) << (B - 64U)) - 1ULL;
set_vector_mask(0, ~bm1);
vector_dup(workUb + 64U, 0.0f, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(0, ~uint64_t(0));
}
vadd(workUb, workUb, workUb + 64U, 1, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
vcadd(workUb, workUb, 1, 1, 1, 8, 0);
}
SyncVToS();
KahanAdd(*outSum, *outCorr, workUb[0]);
}
localOff += static_cast<int64_t>(B);
if (r0 + static_cast<int64_t>(B) < rEnd) {
SyncMTE3ToV();
SyncVToMTE2();
set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
}
}
if constexpr (WriteYDirect) {
set_vector_mask(~uint64_t(0), ~uint64_t(0));
pipe_barrier(PIPE_ALL);
} else {
SyncMTE3ToV();
}
}
template <typename T, bool WriteYDirect, uint32_t RowW>
static __attribute__((noinline)) __aicore__ void ProcessBatchSmallCPipeV(
const __gm__ T* xGm, const __gm__ int32_t* tGm, __gm__ int32_t* cGm,
__gm__ T* yGm, __gm__ float* wsFloatOutGm,
int64_t rBeg, int64_t rEnd, uint32_t C, uint32_t K, uint32_t reduction,
float invC, float* outSum, float* outCorr)
{
if (rBeg >= rEnd) return;
static_assert(RowW == 16U || RowW == 32U, "RowW must be 16 or 32");
constexpr uint32_t kRowsPerVec = 64U / RowW;
__ubuf__ float*    xRawUb       = UbPtr<float>(0U);
__ubuf__ float*    plusUb       = UbPtr<float>(4096U);
__ubuf__ int32_t*  tI32Ub       = UbPtr<int32_t>(8192U);
__ubuf__ float*    tF32Ub       = UbPtr<float>(12288U);
__ubuf__ float*    countsF32Ub  = UbPtr<float>(16384U);
__ubuf__ float*    acc0Ub       = UbPtr<float>(20480U);
__ubuf__ T*        xStage16     = UbPtr<T>(24576U);
__ubuf__ float*    tF32Clean    = UbPtr<float>(26624U);
__ubuf__ float*    tOffF32Ub    = UbPtr<float>(30720U);
__ubuf__ float*    tScoresUb    = UbPtr<float>(34816U);
__ubuf__ float*    tValidF32Ub  = UbPtr<float>(38912U);
__ubuf__ int32_t*  unpackXOff   = UbPtr<int32_t>(43008U);
__ubuf__ int32_t*  unpackTOff   = UbPtr<int32_t>(47104U);
__ubuf__ float*    rowBaseUb    = UbPtr<float>(51200U);
__ubuf__ float*    transF32Init = UbPtr<float>(55296U);
__ubuf__ int32_t*  transI32Init = reinterpret_cast<__ubuf__ int32_t*>(transF32Init);
__ubuf__ int32_t*  transI32Work = reinterpret_cast<__ubuf__ int32_t*>(tOffF32Ub);
__ubuf__ float*    colLblUb     = UbPtr<float>(59392U);
__ubuf__ float*    colScoreUb   = UbPtr<float>(63488U);
__ubuf__ float*    colVldUb     = UbPtr<float>(67584U);
__ubuf__ float*    classIdxUb   = UbPtr<float>(71680U);
__ubuf__ float*    oneVecUb     = UbPtr<float>(71936U);
__ubuf__ float*    cmpMaskUb    = UbPtr<float>(72192U);
__ubuf__ float*    fourVecUb    = UbPtr<float>(72448U);
__ubuf__ uint8_t*  negBitsUb    = UbPtr<uint8_t>(72704U);
__ubuf__ uint8_t*  ltCBitsUb    = UbPtr<uint8_t>(72960U);
__ubuf__ uint8_t*  validBitsUb  = UbPtr<uint8_t>(73216U);
__ubuf__ uint32_t* packMaskUb   = UbPtr<uint32_t>(73472U);
__ubuf__ float*    workUb       = UbPtr<float>(73536U);
__ubuf__ float*    rowSumUb     = UbPtr<float>(74048U);
__ubuf__ T*        yOutTUb      = UbPtr<T>(74560U);
__ubuf__ uint8_t*  eqBitsAll    = UbPtr<uint8_t>(75072U);
__ubuf__ float*    brcTmp       = UbPtr<float>(77824U);
__ubuf__ float*    tmpAll       = UbPtr<float>(110592U);
__ubuf__ float*    oneHotAll    = UbPtr<float>(143360U);
__ubuf__ float*    xContigF32   = brcTmp;
__ubuf__ int32_t*  tContigI32   = reinterpret_cast<__ubuf__ int32_t*>(brcTmp + 1024U);
__ubuf__ int32_t*  packedCntUb  = reinterpret_cast<__ubuf__ int32_t*>(brcTmp);
const uint32_t totalRows = static_cast<uint32_t>(rEnd - rBeg);
const uint32_t bCap = (totalRows <= (8U * kRowsPerVec)) ? 8U : 16U;
const uint32_t maxBatch = bCap * kRowsPerVec;
const uint32_t maxChunkP = (bCap == 8U) ? 16U : 8U;
const uint8_t  bCapR = static_cast<uint8_t>(bCap);
const uint8_t  pRepStride = static_cast<uint8_t>(bCap << 3);
const uint32_t vecsPerP = bCap >> 3;
const bool needUnpackX = (C != RowW);
const bool needUnpackT = (K > 0U) && (K != RowW);
const uint64_t cRowMask = (C == RowW) ? ((RowW == 16U) ? 0xFFFFULL : 0xFFFFFFFFULL) : ((uint64_t(1) << C) - 1ULL);
const uint64_t cMaskVec = (RowW == 16U) ? (cRowMask * 0x0001000100010001ULL) : (cRowMask | (cRowMask << 32));
const uint64_t kRowMask = (K >= RowW) ? ((RowW == 16U) ? 0xFFFFULL : 0xFFFFFFFFULL) : ((uint64_t(1) << K) - 1ULL);
const uint64_t kMaskVec = (RowW == 16U) ? (kRowMask * 0x0001000100010001ULL) : (kRowMask | (kRowMask << 32));
set_mask_norm();
set_vector_mask(0, ~uint64_t(0));
vector_dup(oneVecUb, 1.0f, 1, 1, 1, 8, 8);
vector_dup(cmpMaskUb, 0.0f, 1, 1, 1, 8, 8);
vector_dup(fourVecUb, 4.0f, 1, 1, 1, 8, 8);
vector_dup(classIdxUb, 1.0f, 1, 1, 1, 8, 8);
vector_dup(rowBaseUb, 0.0f, 1, 1, 1, 8, 8);
vector_dup(transF32Init, 0.0f, 1, 1, 1, 8, 8);
if (C < RowW) {
reinterpret_cast<__ubuf__ uint64_t*>(packMaskUb)[0] = cMaskVec;
SyncSToV();
}
pipe_barrier(PIPE_V);
set_cmpmask(cmpMaskUb);
set_vector_mask(0, 0xAAAAAAAAAAAAAAAAULL);
vadds(classIdxUb, classIdxUb, 1.0f, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(0, 0xCCCCCCCCCCCCCCCCULL);
vadds(classIdxUb, classIdxUb, 2.0f, 1, 1, 1, 8, 8);
if constexpr (RowW == 16U) vadds(transF32Init, transF32Init, 64.0f, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(0, 0xF0F0F0F0F0F0F0F0ULL);
vadds(classIdxUb, classIdxUb, 4.0f, 1, 1, 1, 8, 8);
vadds(transF32Init, transF32Init, 128.0f, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(0, 0xFF00FF00FF00FF00ULL);
vadds(classIdxUb, classIdxUb, 8.0f, 1, 1, 1, 8, 8);
vadds(transF32Init, transF32Init, 256.0f, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(0, 0xFFFF0000FFFF0000ULL);
if constexpr (RowW == 32U) vadds(classIdxUb, classIdxUb, 16.0f, 1, 1, 1, 8, 8);
else vadds(rowBaseUb, rowBaseUb, 64.0f, 1, 1, 1, 8, 8);
vadds(transF32Init, transF32Init, 512.0f, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(0, 0xFFFFFFFF00000000ULL);
vadds(rowBaseUb, rowBaseUb, 128.0f, 1, 1, 1, 8, 8);
vadds(transF32Init, transF32Init, 1024.0f, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(0, ~uint64_t(0));
for (uint32_t span = 1U; span < bCap; span <<= 1) {
vadds(rowBaseUb + (span << 6), rowBaseUb, static_cast<float>(static_cast<int32_t>(span * 256U)),
static_cast<uint8_t>(span), 1, 1, 8, 8);
pipe_barrier(PIPE_V);
}
if (bCap == 16U) {
vadds(transF32Init + 64U, transF32Init, 2048.0f, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
}
const uint32_t tStepP = vecsPerP << 6;
for (uint32_t p = 1U; p < maxChunkP; ++p) {
vadds(transF32Init + p * tStepP, transF32Init, static_cast<float>(static_cast<int32_t>(p * 4U)),
static_cast<uint8_t>(vecsPerP), 1, 1, 8, 8);
}
if (needUnpackX || needUnpackT) {
vmuls(workUb, classIdxUb, 4.0f, 1, 1, 1, 8, 8);
}
pipe_barrier(PIPE_V);
vconv_f322s32r(transI32Init, transF32Init, static_cast<uint8_t>(maxChunkP * vecsPerP), 1, 1, 8, 8);
if (needUnpackX || needUnpackT) {
vadds(workUb, workUb, -4.0f, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
const float invRowW = (RowW == 16U) ? 0.0625f : 0.03125f;
if (needUnpackX) {
float cRatio = static_cast<float>(static_cast<int32_t>(C)) * invRowW;
vmuls(tOffF32Ub, rowBaseUb, cRatio, bCapR, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vadd(tOffF32Ub, tOffF32Ub, workUb, bCapR, 1, 1, 1, 8, 8, 0);
pipe_barrier(PIPE_V);
vmins(tOffF32Ub, tOffF32Ub, static_cast<float>(static_cast<int32_t>((maxBatch * C - 1U) * 4U)),
bCapR, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vconv_f322s32r(unpackXOff, tOffF32Ub, bCapR, 1, 1, 8, 8);
}
if (needUnpackT && !(needUnpackX && K == C)) {
float kRatio = static_cast<float>(static_cast<int32_t>(K)) * invRowW;
vmuls(tF32Clean, rowBaseUb, kRatio, bCapR, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vadd(tF32Clean, tF32Clean, workUb, bCapR, 1, 1, 1, 8, 8, 0);
pipe_barrier(PIPE_V);
vmins(tF32Clean, tF32Clean, static_cast<float>(static_cast<int32_t>((maxBatch * K - 1U) * 4U)),
bCapR, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vconv_f322s32r(unpackTOff, tF32Clean, bCapR, 1, 1, 8, 8);
}
pipe_barrier(PIPE_V);
}
int64_t localOff = 0;
for (int64_t r0 = rBeg; r0 < rEnd; r0 += static_cast<int64_t>(maxBatch)) {
const uint32_t B = static_cast<uint32_t>(MinI64(static_cast<int64_t>(maxBatch), rEnd - r0));
const uint32_t bVecs = (B + kRowsPerVec - 1U) / kRowsPerVec;
const uint8_t  bVecsR = static_cast<uint8_t>(bVecs);
const uint32_t totalC = B * C;
if (K == 0U) {
set_vector_mask(0, ~uint64_t(0));
vector_dup(packedCntUb, 0, bVecsR, 1, 1, 8, 8);
if constexpr (WriteYDirect) vector_dup(reinterpret_cast<__ubuf__ int32_t*>(yOutTUb), 0, 1, 1, 1, 8, 8);
else if (reduction == 0U) vector_dup(rowSumUb, 0.0f, 1, 1, 1, 8, 8);
SyncVToMTE3();
RawStore1D<int32_t>(cGm + r0 * static_cast<int64_t>(C), packedCntUb, totalC * 4U);
if constexpr (WriteYDirect) RawStore1D<T>(yGm + r0, yOutTUb, B * static_cast<uint32_t>(sizeof(T)));
else if (reduction == 0U) RawStore1D<float>(wsFloatOutGm + localOff, rowSumUb, B * 4U);
localOff += static_cast<int64_t>(B);
if (r0 + static_cast<int64_t>(B) < rEnd) SyncMTE3ToV();
continue;
}
if constexpr (std::is_same<T, float>::value) {
RawLoad1D<float>(needUnpackX ? xContigF32 : xRawUb, xGm + r0 * static_cast<int64_t>(C), totalC * 4U);
} else {
RawLoad1D<T>(xStage16, xGm + r0 * static_cast<int64_t>(C), totalC * 2U);
}
RawLoad1D<int32_t>(needUnpackT ? tContigI32 : tI32Ub, tGm + r0 * static_cast<int64_t>(K), B * K * 4U);
SyncMTE2ToV();
set_vector_mask(0, ~uint64_t(0));
if constexpr (!std::is_same<T, float>::value) {
const uint8_t cReps = static_cast<uint8_t>((totalC + 63U) >> 6);
__ubuf__ float* convDst = needUnpackX ? xContigF32 : xRawUb;
if constexpr (std::is_same<T, half>::value) vconv_f162f32(convDst, xStage16, cReps, 1, 1, 8, 4);
else vconv_bf162f32(convDst, xStage16, cReps, 1, 1, 8, 4);
pipe_barrier(PIPE_V);
}
if (needUnpackX) {
vgather(reinterpret_cast<__ubuf__ uint32_t*>(xRawUb),
reinterpret_cast<__ubuf__ uint32_t*>(unpackXOff),
static_cast<uint32_t>(reinterpret_cast<uint64_t>(xContigF32)), 8U, bVecsR);
}
if (needUnpackT) {
__ubuf__ int32_t* tOffSrc = (needUnpackX && K == C) ? unpackXOff : unpackTOff;
vgather(reinterpret_cast<__ubuf__ uint32_t*>(tI32Ub),
reinterpret_cast<__ubuf__ uint32_t*>(tOffSrc),
static_cast<uint32_t>(reinterpret_cast<uint64_t>(tContigI32)), 8U, bVecsR);
}
if (needUnpackX || needUnpackT) pipe_barrier(PIPE_V);
vconv_s322f32(tF32Ub, tI32Ub, bVecsR, 1, 1, 8, 8);
vadds(plusUb, xRawUb, 1.0f, bVecsR, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vcmpvs_lt(negBitsUb, tF32Ub, 0.0f, bVecsR, 1, 1, 8, 8);
vcmpvs_lt(ltCBitsUb, tF32Ub, static_cast<float>(static_cast<int32_t>(C)), bVecsR, 1, 1, 8, 8);
vrelu(tOffF32Ub, tF32Ub, bVecsR, 1, 1, 8, 8);
set_flag(PIPE_V, PIPE_S, EVENT_ID0);
pipe_barrier(PIPE_V);
vmins(tOffF32Ub, tOffF32Ub, static_cast<float>(static_cast<int32_t>(C - 1U)), bVecsR, 1, 1, 8, 8);
vadds(tF32Ub, tF32Ub, 1.0f, bVecsR, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vmadd(tOffF32Ub, fourVecUb, rowBaseUb, bVecsR, 1, 1, 1, 8, 0, 8);
pipe_barrier(PIPE_V);
vconv_f322s32r(tI32Ub, tOffF32Ub, bVecsR, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vgather(reinterpret_cast<__ubuf__ uint32_t*>(tScoresUb),
reinterpret_cast<__ubuf__ uint32_t*>(tI32Ub),
static_cast<uint32_t>(reinterpret_cast<uint64_t>(xRawUb)), 8U, bVecsR);
pipe_barrier(PIPE_V);
wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
__ubuf__ uint64_t* neg64 = reinterpret_cast<__ubuf__ uint64_t*>(negBitsUb);
__ubuf__ uint64_t* ltC64 = reinterpret_cast<__ubuf__ uint64_t*>(ltCBitsUb);
__ubuf__ uint64_t* vld64 = reinterpret_cast<__ubuf__ uint64_t*>(validBitsUb);
uint64_t negBuf[16];
uint64_t ltCBuf[16];
for (uint32_t g = 0U; g < bVecs; ++g) { negBuf[g] = neg64[g]; ltCBuf[g] = ltC64[g]; }
uint64_t vldArr[16];
const uint64_t notKMaskVec = ~kMaskVec;
const uint32_t tailR = B & (kRowsPerVec - 1U);
const uint64_t tailRowMask = (tailR != 0U) ? ((uint64_t(1) << (tailR * RowW)) - 1ULL) : ~uint64_t(0);
uint64_t allVm = 0ULL;
for (uint32_t g = 0U; g < bVecs; ++g) {
uint64_t m = negBuf[g] | notKMaskVec;
uint64_t vm64;
if constexpr (RowW == 16U) {
m |= (m << 1) & 0xFFFEFFFEFFFEFFFEULL;
m |= (m << 2) & 0xFFFCFFFCFFFCFFFCULL;
m |= (m << 4) & 0xFFF0FFF0FFF0FFF0ULL;
m |= (m << 8) & 0xFF00FF00FF00FF00ULL;
vm64 = (~m) & ltCBuf[g] & kMaskVec;
} else {
const uint32_t lo = static_cast<uint32_t>(m);
const uint32_t hi = static_cast<uint32_t>(m >> 32);
const uint32_t pLo = (lo == 0U) ? ~0U : ((lo & (~lo + 1U)) - 1U);
const uint32_t pHi = (hi == 0U) ? ~0U : ((hi & (~hi + 1U)) - 1U);
vm64 = ((static_cast<uint64_t>(pHi) << 32) | static_cast<uint64_t>(pLo)) & ltCBuf[g] & kMaskVec;
}
if (g + 1U == bVecs) vm64 &= tailRowMask;
vldArr[g] = vm64;
allVm |= vm64;
}
for (uint32_t g = bVecs; g < bCap; ++g) vldArr[g] = 0ULL;
uint32_t anySlot;
if constexpr (RowW == 16U) {
allVm |= (allVm >> 32);
allVm |= (allVm >> 16);
anySlot = static_cast<uint32_t>(allVm & 0xFFFFULL);
} else {
allVm |= (allVm >> 32);
anySlot = static_cast<uint32_t>(allVm & 0xFFFFFFFFULL);
}
const uint32_t maxP = (anySlot == 0U) ? 0U : (32U - static_cast<uint32_t>(__builtin_clz(anySlot)));
if (maxP == 0U) {
set_vector_mask(0, ~uint64_t(0));
vector_dup(packedCntUb, 0, bVecsR, 1, 1, 8, 8);
if constexpr (WriteYDirect) vector_dup(reinterpret_cast<__ubuf__ int32_t*>(yOutTUb), 0, 1, 1, 1, 8, 8);
else if (reduction == 0U) vector_dup(rowSumUb, 0.0f, 1, 1, 1, 8, 8);
SyncVToMTE3();
RawStore1D<int32_t>(cGm + r0 * static_cast<int64_t>(C), packedCntUb, totalC * 4U);
if constexpr (WriteYDirect) RawStore1D<T>(yGm + r0, yOutTUb, B * static_cast<uint32_t>(sizeof(T)));
else if (reduction == 0U) RawStore1D<float>(wsFloatOutGm + localOff, rowSumUb, B * 4U);
localOff += static_cast<int64_t>(B);
if (r0 + static_cast<int64_t>(B) < rEnd) {
SyncMTE3ToV();
SyncVToMTE2();
set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
}
continue;
}
const uint64_t fullMaxPRow = (maxP >= RowW) ? ((RowW == 16U) ? 0xFFFFULL : 0xFFFFFFFFULL) : ((uint64_t(1) << maxP) - 1ULL);
const uint64_t fullMaxPVec = (RowW == 16U) ? (fullMaxPRow * 0x0001000100010001ULL) : (fullMaxPRow | (fullMaxPRow << 32));
bool needVldMask = (B < maxBatch);
for (uint32_t g = 0U; g < bCap; ++g) {
vld64[g] = vldArr[g];
if (vldArr[g] != fullMaxPVec) needVldMask = true;
}
SyncSToV();
set_vector_mask(0, ~uint64_t(0));
vsel(tF32Clean, tF32Ub, validBitsUb, bVecsR, 1, 1, 1, 8, 8, 8, 1);
if (needVldMask) vsel(tValidF32Ub, oneVecUb, validBitsUb, bVecsR, 1, 1, 1, 8, 0, 8, 1);
pipe_barrier(PIPE_V);
__ubuf__ float* finalCntF32 = countsF32Ub;
__ubuf__ float* finalAccF32 = acc0Ub;
bool firstChunk = true;
for (uint32_t p0 = 0U; p0 < maxP; p0 += maxChunkP) {
const uint32_t curP = MinU32(maxChunkP, maxP - p0);
const uint32_t chVecs = curP * bCap;
const uint8_t  chVecs8 = static_cast<uint8_t>(chVecs);
const uint8_t  chGathR = static_cast<uint8_t>(curP * vecsPerP);
const uint8_t  curP8 = static_cast<uint8_t>(curP);
__ubuf__ int32_t* tOffPtr = transI32Init;
if (p0 > 0U) {
vadds(transI32Work, transI32Init, static_cast<int32_t>(p0 * 4U), chGathR, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
tOffPtr = transI32Work;
}
vgather(reinterpret_cast<__ubuf__ uint32_t*>(colScoreUb),
reinterpret_cast<__ubuf__ uint32_t*>(tOffPtr),
static_cast<uint32_t>(reinterpret_cast<uint64_t>(tScoresUb)), 8U, chGathR);
vgather(reinterpret_cast<__ubuf__ uint32_t*>(colLblUb),
reinterpret_cast<__ubuf__ uint32_t*>(tOffPtr),
static_cast<uint32_t>(reinterpret_cast<uint64_t>(tF32Clean)), 8U, chGathR);
if (needVldMask) {
vgather(reinterpret_cast<__ubuf__ uint32_t*>(colVldUb),
reinterpret_cast<__ubuf__ uint32_t*>(tOffPtr),
static_cast<uint32_t>(reinterpret_cast<uint64_t>(tValidF32Ub)), 8U, chGathR);
}
pipe_barrier(PIPE_V);
vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(brcTmp),
reinterpret_cast<__ubuf__ uint32_t*>(colScoreUb), 1, 8, chVecs8);
pipe_barrier(PIPE_V);
for (uint32_t g = 0U; g < bVecs; ++g) {
vsubrelu(tmpAll + (g << 6), plusUb + (g << 6), brcTmp + (g << 6),
curP8, 1, 1, 1, pRepStride, 0, pRepStride);
}
pipe_barrier(PIPE_V);
vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(brcTmp),
reinterpret_cast<__ubuf__ uint32_t*>(colLblUb), 1, 8, chVecs8);
pipe_barrier(PIPE_V);
vcmpv_eq(eqBitsAll, classIdxUb, brcTmp, chVecs8, 1, 1, 1, 8, 0, 8);
pipe_barrier(PIPE_V);
vsel(oneHotAll, oneVecUb, eqBitsAll, chVecs8, 1, 1, 1, 8, 0, 8, 1);
if (needVldMask) {
vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(brcTmp),
reinterpret_cast<__ubuf__ uint32_t*>(colVldUb), 1, 8, chVecs8);
pipe_barrier(PIPE_V);
vmul(tmpAll, tmpAll, brcTmp, chVecs8, 1, 1, 1, 8, 8, 8);
}
pipe_barrier(PIPE_V);
uint32_t cp = curP;
while (cp > 1U) {
const uint32_t half = cp >> 1;
const uint32_t s1 = ((cp - half) * bCap) << 6;
const uint8_t hReps = static_cast<uint8_t>(half * bCap);
vadd(oneHotAll, oneHotAll, oneHotAll + s1, hReps, 1, 1, 1, 8, 8, 8);
vadd(tmpAll, tmpAll, tmpAll + s1, hReps, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
cp -= half;
}
if (firstChunk) {
if (p0 + curP >= maxP) {
finalCntF32 = oneHotAll;
finalAccF32 = tmpAll;
} else {
vadds(countsF32Ub, oneHotAll, 0.0f, bVecsR, 1, 1, 8, 8);
vadds(acc0Ub, tmpAll, 0.0f, bVecsR, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
}
firstChunk = false;
} else {
vadd(countsF32Ub, countsF32Ub, oneHotAll, bVecsR, 1, 1, 1, 8, 8, 8);
vadd(acc0Ub, acc0Ub, tmpAll, bVecsR, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
}
}
vconv_f322s32r(tI32Ub, finalCntF32, bVecsR, 1, 1, 8, 8);
vcmpvs_eq(negBitsUb, finalCntF32, 0.0f, bVecsR, 1, 1, 8, 8);
vector_dup(workUb, 0.0f, 2, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
if (C < RowW) {
set_mask_count();
set_vector_mask(0, 64ULL);
vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(packedCntUb),
reinterpret_cast<__ubuf__ uint32_t*>(tI32Ub),
packMaskUb, static_cast<uint16_t>(bVecs), 1U, 0U, 8U, 0U);
set_mask_norm();
set_vector_mask(0, ~uint64_t(0));
SyncVToMTE3();
RawStore1D<int32_t>(cGm + r0 * static_cast<int64_t>(C), packedCntUb, totalC * 4U);
} else {
SyncVToMTE3();
RawStore1D<int32_t>(cGm + r0 * static_cast<int64_t>(C), tI32Ub, totalC * 4U);
}
vsel(finalAccF32, finalAccF32, negBitsUb, bVecsR, 1, 1, 1, 8, 8, 8, 1);
pipe_barrier(PIPE_V);
set_vector_mask(0, cMaskVec);
if (!WriteYDirect && reduction != 0U && tailR == 0U) {
vcadd(workUb, finalAccF32, bVecsR, 1, 1, 8, 0);
pipe_barrier(PIPE_V);
set_vector_mask(0, (uint64_t(1) << bVecs) - 1ULL);
vcadd(workUb, workUb, 1, 1, 1, 8, 0);
pipe_barrier(PIPE_V);
set_vector_mask(0, 1ULL);
vmuls(workUb, workUb, invC, 1, 1, 1, 8, 8);
SyncVToS();
KahanAdd(*outSum, *outCorr, workUb[0]);
} else {
vcgadd(workUb, finalAccF32, bVecsR, 1, 1, 8);
pipe_barrier(PIPE_V);
set_vector_mask(0, ~uint64_t(0));
vcpadd(rowSumUb, workUb, 1, 1, 1, 8);
if (bVecs > 8U) vcpadd(rowSumUb + 32U, workUb + 64U, 1, 1, 1, 8);
pipe_barrier(PIPE_V);
__ubuf__ float* rSumFinal = rowSumUb;
if constexpr (RowW == 32U) {
vcpadd(workUb, rowSumUb, 1, 1, 1, 8);
pipe_barrier(PIPE_V);
rSumFinal = workUb;
}
const uint64_t bMask = (B >= 64U) ? ~uint64_t(0) : ((uint64_t(1) << B) - 1ULL);
set_vector_mask(0, bMask);
if constexpr (WriteYDirect) {
if constexpr (std::is_same<T, float>::value) {
vmuls(reinterpret_cast<__ubuf__ float*>(yOutTUb), rSumFinal, invC, 1, 1, 1, 8, 8);
} else {
vmuls(rSumFinal, rSumFinal, invC, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
if constexpr (std::is_same<T, half>::value) vconv_f322f16(yOutTUb, rSumFinal, 1, 1, 1, 4, 8);
else vconv_f322bf16r(yOutTUb, rSumFinal, 1, 1, 1, 4, 8);
}
SyncVToMTE3();
RawStore1D<T>(yGm + r0, yOutTUb, B * static_cast<uint32_t>(sizeof(T)));
} else if (reduction == 0U) {
vmuls(rSumFinal, rSumFinal, invC, 1, 1, 1, 8, 8);
SyncVToMTE3();
RawStore1D<float>(wsFloatOutGm + localOff, rSumFinal, B * 4U);
} else {
vmuls(rSumFinal, rSumFinal, invC, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vcadd(rSumFinal, rSumFinal, 1, 1, 1, 8, 0);
SyncVToS();
KahanAdd(*outSum, *outCorr, rSumFinal[0]);
}
}
localOff += static_cast<int64_t>(B);
if (r0 + static_cast<int64_t>(B) < rEnd) {
SyncMTE3ToV();
SyncVToMTE2();
set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
}
}
if constexpr (WriteYDirect) {
set_vector_mask(~uint64_t(0), ~uint64_t(0));
pipe_barrier(PIPE_ALL);
} else {
SyncMTE3ToV();
}
}
template <typename T, bool WriteYDirect>
static __attribute__((noinline)) __aicore__ void RunBatchC64SortedPipeV(
const __gm__ T* xGm, const __gm__ int32_t* tGm, __gm__ int32_t* cGm,
__gm__ T* yGm, __gm__ float* wsFloatOutGm,
int64_t rBeg, int64_t rEnd, uint32_t C, uint32_t K, uint32_t reduction,
float invC, float* outSum, float* outCorr)
{
__ubuf__ int32_t*  countsUb      = UbPtr<int32_t>(0U);
__ubuf__ float*    dummyProp     = UbPtr<float>(8192U);
__ubuf__ uint8_t*  negBits       = UbPtr<uint8_t>(8704U);
__ubuf__ uint8_t*  ltCBits       = UbPtr<uint8_t>(8960U);
__ubuf__ uint8_t*  vldBits       = UbPtr<uint8_t>(9216U);
__ubuf__ float*    cmpMaskUb     = UbPtr<float>(9472U);
__ubuf__ uint32_t* packMaskUb    = UbPtr<uint32_t>(9728U);
__ubuf__ float*    xRawF32Ub     = UbPtr<float>(16384U);
__ubuf__ int32_t*  tI32Ub        = UbPtr<int32_t>(32768U);
__ubuf__ float*    tF32Ub        = UbPtr<float>(40960U);
__ubuf__ T*        xStage16      = UbPtr<T>(49152U);
__ubuf__ float*    tPropA        = UbPtr<float>(53248U);
__ubuf__ float*    tPropB        = UbPtr<float>(69632U);
__ubuf__ float*    mergedProp    = UbPtr<float>(102400U);
__ubuf__ float*    isDummyF32    = tPropB;
__ubuf__ uint8_t*  dummyMaskBits = UbPtr<uint8_t>(135168U);
__ubuf__ float*    posF32Ub      = reinterpret_cast<__ubuf__ float*>(tI32Ub);
__ubuf__ float*    prevPosF32Ub  = tF32Ub;
__ubuf__ float*    ramp128Ub     = UbPtr<float>(139264U);
__ubuf__ int32_t*  prevOffUb     = UbPtr<int32_t>(155648U);
__ubuf__ uint32_t* zeroPayUb     = UbPtr<uint32_t>(163840U);
__ubuf__ float*    lossOutUb     = UbPtr<float>(172032U);
__ubuf__ T*        yOutTUb       = UbPtr<T>(172288U);
const uint32_t lenBytesX = C * static_cast<uint32_t>(sizeof(T));
const uint32_t lenBlksX  = (lenBytesX + 31U) >> 5;
const uint32_t rowBlksX  = (64U * static_cast<uint32_t>(sizeof(T))) >> 5;
const uint32_t ubGapBlksX = rowBlksX - lenBlksX;
const uint32_t lenBytesT = K * 4U;
const uint32_t lenBlksT  = (lenBytesT + 31U) >> 5;
const uint32_t ubGapBlksT = 8U - lenBlksT;
const uint64_t kTailMask = (K >= 64U) ? ~uint64_t(0) : ((uint64_t(1) << K) - 1ULL);
set_mask_norm();
set_vector_mask(0, ~uint64_t(0));
vector_dup(cmpMaskUb, -1.0f, 1, 1, 1, 8, 8);
vector_dup(reinterpret_cast<__ubuf__ int32_t*>(zeroPayUb), 0, 32, 1, 1, 8, 8);
vector_dup(ramp128Ub, 0.0f, 1, 1, 1, 8, 8);
if (C < 64U) {
reinterpret_cast<__ubuf__ uint64_t*>(packMaskUb)[0] = (uint64_t(1) << C) - 1ULL;
SyncSToV();
}
pipe_barrier(PIPE_V);
set_vector_mask(0, 0xAAAAAAAAAAAAAAAAULL); vadds(ramp128Ub, ramp128Ub, 1.0f, 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
set_vector_mask(0, 0xCCCCCCCCCCCCCCCCULL); vadds(ramp128Ub, ramp128Ub, 2.0f, 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
set_vector_mask(0, 0xF0F0F0F0F0F0F0F0ULL); vadds(ramp128Ub, ramp128Ub, 4.0f, 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
set_vector_mask(0, 0xFF00FF00FF00FF00ULL); vadds(ramp128Ub, ramp128Ub, 8.0f, 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
set_vector_mask(0, 0xFFFF0000FFFF0000ULL); vadds(ramp128Ub, ramp128Ub, 16.0f, 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
set_vector_mask(0, 0xFFFFFFFF00000000ULL); vadds(ramp128Ub, ramp128Ub, 32.0f, 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
set_vector_mask(0, ~uint64_t(0));
__ubuf__ float* dummyKeyTmp = tF32Ub;
__ubuf__ float* dummyPayTmp = tF32Ub + 64U;
vmuls(dummyKeyTmp, ramp128Ub, -1.0f, 1, 1, 1, 8, 8);
vector_dup(dummyPayTmp, 1.0f, 1, 1, 1, 8, 8);
vadds(tF32Ub + 128U, ramp128Ub, -1.0f, 1, 1, 1, 8, 8);
vadds(ramp128Ub + 64U, ramp128Ub, 64.0f, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vadds(dummyKeyTmp, dummyKeyTmp, 63.25f, 1, 1, 1, 8, 8);
vrelu(tF32Ub + 128U, tF32Ub + 128U, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vbitsort(dummyProp, dummyKeyTmp, reinterpret_cast<__ubuf__ uint32_t*>(dummyPayTmp), 2);
vmuls(tF32Ub + 128U, tF32Ub + 128U, 4.0f, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vconv_f322s32r(prevOffUb, tF32Ub + 128U, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
for (uint32_t span = 1U; span < 32U; span <<= 1) {
vadds(ramp128Ub + (span << 7), ramp128Ub, 0.0f, static_cast<uint8_t>(span << 1), 1, 1, 8, 8);
vadds(prevOffUb + (span << 6), prevOffUb, static_cast<int32_t>(span * 256U), static_cast<uint8_t>(span), 1, 1, 8, 8);
pipe_barrier(PIPE_V);
}
int64_t localOff = 0;
for (int64_t r0 = rBeg; r0 < rEnd; r0 += 32) {
const uint32_t B = static_cast<uint32_t>(MinI64(32, rEnd - r0));
const uint8_t  bReps = static_cast<uint8_t>(B);
const uint32_t totalAl = B << 6;
if constexpr (std::is_same<T, float>::value) {
if (C < 64U) VecDupF32(xRawF32Ub, 0.0f, totalAl);
SyncVToMTE2();
if (B == 1U) RawLoad1D<float>(xRawF32Ub, xGm + r0 * static_cast<int64_t>(C), lenBytesX);
else RawLoad2D<float>(xRawF32Ub, xGm + r0 * static_cast<int64_t>(C),
static_cast<uint16_t>(B), lenBytesX, ubGapBlksX);
} else {
if (C < 64U) VecDupI32(reinterpret_cast<__ubuf__ int32_t*>(xStage16), 0, AlignUpU32(totalAl >> 1, 64U));
SyncVToMTE2();
if (B == 1U) RawLoad1D<T>(xStage16, xGm + r0 * static_cast<int64_t>(C), lenBytesX);
else RawLoad2D<T>(xStage16, xGm + r0 * static_cast<int64_t>(C),
static_cast<uint16_t>(B), lenBytesX, ubGapBlksX);
}
if (B == 1U) RawLoad1D<int32_t>(tI32Ub, tGm + r0 * static_cast<int64_t>(K), lenBytesT);
else RawLoad2D<int32_t>(tI32Ub, tGm + r0 * static_cast<int64_t>(K),
static_cast<uint16_t>(B), lenBytesT, ubGapBlksT);
SyncMTE2ToV();
set_mask_norm();
set_vector_mask(0, ~uint64_t(0));
if constexpr (!std::is_same<T, float>::value) {
VecConvToF32<T>(xRawF32Ub, xStage16, totalAl);
}
vconv_s322f32(tF32Ub, tI32Ub, bReps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vcmpvs_lt(negBits, tF32Ub, 0.0f, bReps, 1, 1, 8, 8);
vcmpvs_lt(ltCBits, tF32Ub, static_cast<float>(static_cast<int32_t>(C)), bReps, 1, 1, 8, 8);
vmuls(tF32Ub, tF32Ub, -1.0f, bReps, 1, 1, 8, 8);
set_flag(PIPE_V, PIPE_S, EVENT_ID0);
pipe_barrier(PIPE_V);
vadds(tF32Ub, tF32Ub, 63.5f, bReps, 1, 1, 8, 8);
set_cmpmask(cmpMaskUb);
wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
__ubuf__ uint64_t* neg64  = reinterpret_cast<__ubuf__ uint64_t*>(negBits);
__ubuf__ uint64_t* pref64 = reinterpret_cast<__ubuf__ uint64_t*>(vldBits);
uint64_t anyPref = 0ULL;
uint32_t r = 0U;
for (; r + 4U <= B; r += 4U) {
const uint64_t n0 = neg64[r+0U] | (~kTailMask), n1 = neg64[r+1U] | (~kTailMask);
const uint64_t n2 = neg64[r+2U] | (~kTailMask), n3 = neg64[r+3U] | (~kTailMask);
const uint64_t p0 = (n0 == 0ULL) ? kTailMask : (((n0 & (~n0 + 1ULL)) - 1ULL) & kTailMask);
const uint64_t p1 = (n1 == 0ULL) ? kTailMask : (((n1 & (~n1 + 1ULL)) - 1ULL) & kTailMask);
const uint64_t p2 = (n2 == 0ULL) ? kTailMask : (((n2 & (~n2 + 1ULL)) - 1ULL) & kTailMask);
const uint64_t p3 = (n3 == 0ULL) ? kTailMask : (((n3 & (~n3 + 1ULL)) - 1ULL) & kTailMask);
pref64[r+0U] = p0; pref64[r+1U] = p1; pref64[r+2U] = p2; pref64[r+3U] = p3;
anyPref |= p0 | p1 | p2 | p3;
}
for (; r < B; ++r) {
const uint64_t n0 = neg64[r] | (~kTailMask);
const uint64_t p0 = (n0 == 0ULL) ? kTailMask : (((n0 & (~n0 + 1ULL)) - 1ULL) & kTailMask);
pref64[r] = p0;
anyPref |= p0;
}
if (anyPref == 0ULL) {
SyncSToV();
VecDupI32(countsUb, 0, totalAl);
SyncVToMTE3();
RawStore1D<int32_t>(cGm + r0 * static_cast<int64_t>(C), countsUb, B * C * 4U);
if constexpr (WriteYDirect) {
vector_dup(reinterpret_cast<__ubuf__ int32_t*>(yOutTUb), 0, 1, 1, 1, 8, 8);
SyncVToMTE3();
RawStore1D<T>(yGm + r0, yOutTUb, B * static_cast<uint32_t>(sizeof(T)));
} else if (reduction == 0U) {
vector_dup(lossOutUb, 0.0f, 1, 1, 1, 8, 8);
SyncVToMTE3();
RawStore1D<float>(wsFloatOutGm + localOff, lossOutUb, B * 4U);
}
localOff += static_cast<int64_t>(B);
if (r0 + static_cast<int64_t>(B) < rEnd) {
SyncMTE3ToV();
SyncVToMTE2();
set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
}
continue;
}
SyncSToV();
set_vector_mask(~uint64_t(0), ~uint64_t(0));
vand(reinterpret_cast<__ubuf__ uint16_t*>(vldBits),
reinterpret_cast<__ubuf__ uint16_t*>(vldBits),
reinterpret_cast<__ubuf__ uint16_t*>(ltCBits), 1, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(0, ~uint64_t(0));
vsel(tF32Ub, tF32Ub, vldBits, bReps, 1, 1, 1, 8, 8, 8, 1);
pipe_barrier(PIPE_V);
vbitsort(tPropA, tF32Ub, zeroPayUb, static_cast<uint8_t>(B << 1));
pipe_barrier(PIPE_V);
{
set_vector_mask(~uint64_t(0), ~uint64_t(0));
__ubuf__ uint16_t* dst16 = reinterpret_cast<__ubuf__ uint16_t*>(tPropB);
__ubuf__ uint16_t* src16 = reinterpret_cast<__ubuf__ uint16_t*>(tPropA);
__ubuf__ uint16_t* dum16 = reinterpret_cast<__ubuf__ uint16_t*>(dummyProp);
vor(dst16 + 0U,   src16 + 0U,   src16 + 0U,   bReps, 1, 1, 1, 32, 16, 16);
vor(dst16 + 128U, src16 + 128U, src16 + 128U, bReps, 1, 1, 1, 32, 16, 16);
vor(dst16 + 256U, dum16 + 0U,   dum16 + 0U,   bReps, 1, 1, 1, 32, 0,  0);
vor(dst16 + 384U, dum16 + 128U, dum16 + 128U, bReps, 1, 1, 1, 32, 0,  0);
set_vector_mask(0, ~uint64_t(0));
pipe_barrier(PIPE_V);
const uint64_t src32x4 = 32ULL | (32ULL << 16) | (32ULL << 32) | (32ULL << 48);
const uint64_t cfg4    = static_cast<uint64_t>(B) | (0xFULL << 8);
__ubuf__ float* addr[4] = {tPropB, tPropB + 64U, tPropB + 128U, tPropB + 192U};
vmrgsort4(mergedProp, addr, src32x4, cfg4);
}
pipe_barrier(PIPE_V);
set_mask_count();
set_vector_mask(0, static_cast<uint64_t>(B) << 8);
vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(isDummyF32),
reinterpret_cast<__ubuf__ uint32_t*>(mergedProp),
reinterpret_cast<__ubuf__ uint32_t*>(mergedProp), 1U, 1U, 2U, 8U, 1U);
pipe_barrier(PIPE_V);
set_mask_norm();
set_vector_mask(0, ~uint64_t(0));
vcmpvs_gt(dummyMaskBits, isDummyF32, 0.5f, static_cast<uint8_t>(B << 1), 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_mask_count();
set_vector_mask(0, static_cast<uint64_t>(B) << 7);
vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(posF32Ub),
reinterpret_cast<__ubuf__ uint32_t*>(ramp128Ub),
reinterpret_cast<__ubuf__ uint32_t*>(dummyMaskBits), 1U, 1U, 0U, 8U, 0U);
pipe_barrier(PIPE_V);
set_mask_norm();
set_vector_mask(0, ~uint64_t(0));
vgather(reinterpret_cast<__ubuf__ uint32_t*>(prevPosF32Ub),
reinterpret_cast<__ubuf__ uint32_t*>(prevOffUb),
static_cast<uint32_t>(reinterpret_cast<uint64_t>(posF32Ub)), 8U, bReps);
pipe_barrier(PIPE_V);
set_vector_mask(0, 1ULL);
vector_dup(prevPosF32Ub, -1.0f, bReps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(0, ~uint64_t(0));
vsub(posF32Ub, posF32Ub, prevPosF32Ub, bReps, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
vadds(posF32Ub, posF32Ub, -1.0f, bReps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vconv_f322s32r(countsUb, posF32Ub, bReps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
if (C < 64U && B > 1U) {
set_mask_count();
set_vector_mask(0, 64ULL);
vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(tPropA),
reinterpret_cast<__ubuf__ uint32_t*>(countsUb),
packMaskUb, static_cast<uint16_t>(B), 1U, 0U, 8U, 0U);
set_mask_norm();
set_vector_mask(0, ~uint64_t(0));
SyncVToMTE3();
RawStore1D<int32_t>(cGm + r0 * static_cast<int64_t>(C),
reinterpret_cast<__ubuf__ int32_t*>(tPropA), B * C * 4U);
SyncMTE3ToV();
} else {
SyncVToMTE3();
if (B == 1U) RawStore1D<int32_t>(cGm + r0 * static_cast<int64_t>(C), countsUb, C * 4U);
else RawStore1D<int32_t>(cGm + r0 * static_cast<int64_t>(C), countsUb, B * 256U);
SyncMTE3ToV();
}
EvalSortedBatchUb(xRawF32Ub, countsUb, B, C, 64U, invC, lossOutUb);
SyncSToV();
set_mask_norm();
if constexpr (WriteYDirect) {
if constexpr (std::is_same<T, float>::value) {
SyncVToMTE3();
RawStore1D<T>(yGm + r0, reinterpret_cast<__ubuf__ T*>(lossOutUb), B * 4U);
} else {
set_vector_mask(0, ~uint64_t(0));
if constexpr (std::is_same<T, half>::value) vconv_f322f16(yOutTUb, lossOutUb, 1, 1, 1, 4, 8);
else vconv_f322bf16r(yOutTUb, lossOutUb, 1, 1, 1, 4, 8);
SyncVToMTE3();
RawStore1D<T>(yGm + r0, yOutTUb, B * 2U);
}
} else if (reduction == 0U) {
SyncVToMTE3();
RawStore1D<float>(wsFloatOutGm + localOff, lossOutUb, B * 4U);
} else {
const uint64_t bMask = (uint64_t(1) << B) - 1ULL;
set_vector_mask(0, bMask);
vcadd(lossOutUb, lossOutUb, 1, 1, 1, 8, 0);
set_vector_mask(0, ~uint64_t(0));
SyncVToS();
KahanAdd(*outSum, *outCorr, lossOutUb[0]);
}
localOff += static_cast<int64_t>(B);
if (r0 + static_cast<int64_t>(B) < rEnd) {
SyncMTE3ToV();
SyncVToMTE2();
set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
}
}
if constexpr (WriteYDirect) {
set_vector_mask(~uint64_t(0), ~uint64_t(0));
pipe_barrier(PIPE_ALL);
} else {
SyncMTE3ToV();
}
}
template <typename T, bool WriteYDirect = true>
static __attribute__((noinline)) __aicore__ void ProcessRowsNarrowC4(
const __gm__ T* xGm, const __gm__ int32_t* tGm, __gm__ int32_t* cGm, __gm__ T* yGm,
int64_t rBeg, int64_t rEnd, uint32_t batchCap, uint32_t C, uint32_t K, float invC,
float* outSum = nullptr, float* outCorr = nullptr)
{
__ubuf__ int32_t* countsUb = UbPtr<int32_t>(0U);
__ubuf__ int32_t* tUb      = UbPtr<int32_t>(8192U);
__ubuf__ float*   xF32Ub   = UbPtr<float>(16384U);
__ubuf__ T*       xStage16 = UbPtr<T>(24576U);
__ubuf__ T*       yBatchUb = UbPtr<T>(28672U);
if (C == 1U) {
if (K == 1U) {
set_mask_norm();
set_vector_mask(0, ~uint64_t(0));
VecDupI32(reinterpret_cast<__ubuf__ int32_t*>(yBatchUb), 0, 256U);
SyncVToMTE3();
for (int64_t r0 = rBeg; r0 < rEnd; r0 += static_cast<int64_t>(batchCap)) {
const uint32_t curB = static_cast<uint32_t>(MinI64(static_cast<int64_t>(batchCap), rEnd - r0));
const uint32_t bAl64 = AlignUpU32(curB, 64U);
const uint8_t reps = static_cast<uint8_t>(bAl64 >> 6);
RawLoad1D<int32_t>(tUb, tGm + r0, curB * 4U);
SyncMTE2ToV();
vconv_s322f32(xF32Ub, tUb, reps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vabs(xF32Ub, xF32Ub, reps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vmins(xF32Ub, xF32Ub, 1.0f, reps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vmuls(xF32Ub, xF32Ub, -1.0f, reps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vadds(xF32Ub, xF32Ub, 1.0f, reps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vconv_f322s32r(countsUb, xF32Ub, reps, 1, 1, 8, 8);
SyncVToMTE3();
RawStore1D<int32_t>(cGm + r0, countsUb, curB * 4U);
if constexpr (WriteYDirect) { RawStore1D<T>(yGm + r0, yBatchUb, curB * static_cast<uint32_t>(sizeof(T))); }
if (r0 + static_cast<int64_t>(curB) < rEnd) {
SyncMTE3ToV();
SyncVToMTE2();
}
}
pipe_barrier(PIPE_ALL);
return;
}
VecDupI32(reinterpret_cast<__ubuf__ int32_t*>(yBatchUb), 0, 256U);
SyncVToMTE3();
for (int64_t r0 = rBeg; r0 < rEnd; r0 += static_cast<int64_t>(batchCap)) {
const uint32_t curB = static_cast<uint32_t>(MinI64(static_cast<int64_t>(batchCap), rEnd - r0));
const __gm__ int32_t* tBase = tGm + r0 * static_cast<int64_t>(K);
if (K > 0U) PreloadGmBounded(tBase, MinU32(curB * K * 4U, 1024U));
for (uint32_t r = 0U; r < curB; ++r) {
int32_t c0 = 0;
const __gm__ int32_t* tR = tBase + r * K;
for (uint32_t p = 0U; p < K; ++p) {
const int32_t lbl = tR[p];
if (lbl < 0) break;
if (lbl == 0) ++c0;
}
countsUb[r] = c0;
}
SyncSToMTE3();
RawStore1D<int32_t>(cGm + r0, countsUb, curB * 4U);
if constexpr (WriteYDirect) { RawStore1D<T>(yGm + r0, yBatchUb, curB * static_cast<uint32_t>(sizeof(T))); }
SyncMTE3ToS();
}
pipe_barrier(PIPE_ALL);
return;
}
float xL1[512];
int32_t cnt[4];
float tgtScore[4];
float tgtWeight[4];
uint8_t tgtIdx[4];
for (int64_t r0 = rBeg; r0 < rEnd; r0 += static_cast<int64_t>(batchCap)) {
const uint32_t curB = static_cast<uint32_t>(MinI64(static_cast<int64_t>(batchCap), rEnd - r0));
const uint32_t totalC = curB * C;
const __gm__ int32_t* tBase = tGm + r0 * static_cast<int64_t>(K);
if (K > 0U) PreloadGmBounded(tBase, MinU32(curB * K * 4U, 1024U));
if constexpr (std::is_same<T, float>::value) {
RawLoad1D<float>(xF32Ub, xGm + r0 * static_cast<int64_t>(C), totalC * 4U);
SyncMTE2ToS();
} else {
const uint32_t totalAl = AlignUpU32(totalC, 64U);
RawLoad1D<T>(xStage16, xGm + r0 * static_cast<int64_t>(C), totalC * 2U);
SyncMTE2ToV();
VecConvToF32<T>(xF32Ub, xStage16, totalAl);
SyncVToS();
}
{
uint32_t i = 0U;
for (; i + 8U <= totalC; i += 8U) {
const float v0 = xF32Ub[i+0U], v1 = xF32Ub[i+1U], v2 = xF32Ub[i+2U], v3 = xF32Ub[i+3U];
const float v4 = xF32Ub[i+4U], v5 = xF32Ub[i+5U], v6 = xF32Ub[i+6U], v7 = xF32Ub[i+7U];
xL1[i+0U]=v0; xL1[i+1U]=v1; xL1[i+2U]=v2; xL1[i+3U]=v3;
xL1[i+4U]=v4; xL1[i+5U]=v5; xL1[i+6U]=v6; xL1[i+7U]=v7;
}
for (; i < totalC; ++i) xL1[i] = xF32Ub[i];
}
for (uint32_t r = 0U; r < curB; ++r) {
const uint32_t rowOffC = r * C;
const __gm__ int32_t* tR = tBase + r * K;
cnt[0] = 0; cnt[1] = 0; cnt[2] = 0; cnt[3] = 0;
uint32_t uniq = 0U;
bool hasDup = false;
for (uint32_t p = 0U; p < K; ++p) {
const int32_t lbl = tR[p];
if (lbl < 0) break;
const uint32_t uLbl = static_cast<uint32_t>(lbl);
if (uLbl < C) {
const int32_t prev = cnt[uLbl];
if (prev == 0) tgtIdx[uniq++] = static_cast<uint8_t>(uLbl);
else hasDup = true;
cnt[uLbl] = prev + 1;
}
}
__ubuf__ int32_t* cntUbR = countsUb + rowOffC;
for (uint32_t j = 0U; j < C; ++j) cntUbR[j] = cnt[j];
float loss = 0.0f;
if (uniq > 0U && uniq < C) {
const float* xr = xL1 + rowOffC;
for (uint32_t i = 0U; i < uniq; ++i) {
const uint32_t l = tgtIdx[i];
tgtScore[i] = xr[l];
if (hasDup) tgtWeight[i] = static_cast<float>(cnt[l]);
}
float rowAcc = 0.0f;
if (!hasDup) {
for (uint32_t j = 0U; j < C; ++j) {
if (cnt[j] == 0) {
const float xjp1 = xr[j] + 1.0f;
float s = 0.0f;
for (uint32_t i = 0U; i < uniq; ++i) {
const float d = xjp1 - tgtScore[i];
s += (d > 0.0f) ? d : 0.0f;
}
rowAcc += s;
}
}
} else {
for (uint32_t j = 0U; j < C; ++j) {
if (cnt[j] == 0) {
const float xjp1 = xr[j] + 1.0f;
float s = 0.0f;
for (uint32_t i = 0U; i < uniq; ++i) {
const float d = xjp1 - tgtScore[i];
s += (d > 0.0f) ? (d * tgtWeight[i]) : 0.0f;
}
rowAcc += s;
}
}
}
loss = rowAcc * invC;
}
if constexpr (WriteYDirect) { StoreScalarYUb<T>(yBatchUb, r, loss); }
else { KahanAdd(*outSum, *outCorr, loss); }
}
SyncSToMTE3();
RawStore1D<int32_t>(cGm + r0 * static_cast<int64_t>(C), countsUb, totalC * 4U);
if constexpr (WriteYDirect) { RawStore1D<T>(yGm + r0, yBatchUb, curB * static_cast<uint32_t>(sizeof(T))); }
SyncMTE3ToS();
if (r0 + static_cast<int64_t>(curB) < rEnd) {
SyncSToMTE2();
if constexpr (!std::is_same<T, float>::value) SyncVToMTE2();
}
}
pipe_barrier(PIPE_ALL);
}
template <typename T>
__aicore__ inline void RunMicro(
GM_ADDR xAddr, GM_ADDR tAddr, GM_ADDR yAddr, GM_ADDR cAddr,
const __gm__ MultilabelMarginLossTilingData* td)
{
const uint32_t meta0 = td->meta0;
const uint32_t reduction = meta0 & 3U;
const uint32_t subMode = (meta0 >> 2) & 0xFU;
__gm__ T* yGm = reinterpret_cast<__gm__ T*>(yAddr);
if (__builtin_expect(subMode == 0U, 0)) {
RunMicroColdEmptyN<T>(yGm, reduction);
return;
}
const uint32_t N = td->rows32;
const uint32_t C = td->classes32;
const uint32_t K = td->targetW32;
float invC = td->invC;
const float invScale = td->invScale;
const uint32_t totalC = N * C;
const uint32_t yBytes = (reduction == 0U ? N : 1U) * static_cast<uint32_t>(sizeof(T));
const __gm__ T* xGm = reinterpret_cast<const __gm__ T*>(xAddr);
const __gm__ int32_t* tGm = reinterpret_cast<const __gm__ int32_t*>(tAddr);
__gm__ int32_t* cGm = reinterpret_cast<__gm__ int32_t*>(cAddr);
__ubuf__ float*    xRawUb      = UbPtr<float>(0U);
__ubuf__ float*    plusVec     = UbPtr<float>(256U);
__ubuf__ int32_t*  tI32Ub      = UbPtr<int32_t>(512U);
__ubuf__ float*    tF32Ub      = UbPtr<float>(768U);
__ubuf__ T*        xStage16    = UbPtr<T>(1024U);
__ubuf__ float*    classIdxUb  = UbPtr<float>(1280U);
__ubuf__ int32_t*  rowBaseI32  = UbPtr<int32_t>(1536U);
__ubuf__ float*    transF32Ub  = UbPtr<float>(1792U);
__ubuf__ int32_t*  transI32Ub  = reinterpret_cast<__ubuf__ int32_t*>(transF32Ub);
__ubuf__ float*    oneVecUb    = UbPtr<float>(2048U);
__ubuf__ float*    cmpMaskUb   = UbPtr<float>(2304U);
__ubuf__ uint8_t*  negBitsUb   = UbPtr<uint8_t>(2560U);
__ubuf__ uint8_t*  ltCBitsUb   = UbPtr<uint8_t>(2624U);
__ubuf__ uint8_t*  validBitsUb = UbPtr<uint8_t>(2688U);
__ubuf__ uint32_t* packMaskUb  = UbPtr<uint32_t>(2752U);
__ubuf__ float*    tF32Clean   = UbPtr<float>(2816U);
__ubuf__ float*    tOffF32Ub   = UbPtr<float>(3072U);
__ubuf__ float*    tScoresUb   = UbPtr<float>(3328U);
__ubuf__ float*    tValidF32Ub = UbPtr<float>(3584U);
__ubuf__ float*    colLblUb    = UbPtr<float>(3840U);
__ubuf__ float*    colScoreUb  = UbPtr<float>(4096U);
__ubuf__ float*    colVldUb    = UbPtr<float>(4352U);
__ubuf__ uint8_t*  eqBitsAll   = UbPtr<uint8_t>(4608U);
__ubuf__ float*    tLblBrc     = UbPtr<float>(4864U);
__ubuf__ float*    sVecBrc     = UbPtr<float>(6912U);
__ubuf__ float*    vldBrc      = UbPtr<float>(8960U);
__ubuf__ float*    tmpAll      = UbPtr<float>(11008U);
__ubuf__ float*    oneHotAll   = UbPtr<float>(13056U);
__ubuf__ int32_t*  packedCntUb = UbPtr<int32_t>(15104U);
__ubuf__ float*    rowSumUb    = UbPtr<float>(15360U);
__ubuf__ T*        yOutUb      = UbPtr<T>(15616U);
__ubuf__ int32_t*  mask28Ub    = UbPtr<int32_t>(15872U);
__ubuf__ uint8_t*  nonTgtBitsUb= UbPtr<uint8_t>(16128U);
if (__builtin_expect(K == 0U, 0)) {
RunTinyColdZero<T>(yGm, cGm, totalC, yBytes, 1U);
return;
}
if constexpr (std::is_same<T, float>::value) {
if (C == 8U) {
RawLoad1D<float>(xRawUb, xGm, totalC * 4U);
} else {
copy_gm_to_ubuf_align_b32(reinterpret_cast<__ubuf__ uint32_t*>(xRawUb),
const_cast<__gm__ uint32_t*>(reinterpret_cast<const __gm__ uint32_t*>(xGm)),
0, static_cast<uint16_t>(N), C * 4U, 0, 0, 0, 0);
}
} else {
if (C == 8U) {
RawLoad1D<T>(xStage16, xGm, totalC * 2U);
} else {
copy_gm_to_ubuf_align_b16(reinterpret_cast<__ubuf__ uint16_t*>(xStage16),
const_cast<__gm__ uint16_t*>(reinterpret_cast<const __gm__ uint16_t*>(xGm)),
0, static_cast<uint16_t>(N), C * 2U, 0, 0, 0, 0);
}
}
if (K == 8U) {
RawLoad1D<int32_t>(tI32Ub, tGm, N * 32U);
} else {
copy_gm_to_ubuf_align_b32(reinterpret_cast<__ubuf__ uint32_t*>(tI32Ub),
const_cast<__gm__ uint32_t*>(reinterpret_cast<const __gm__ uint32_t*>(tGm)),
0, static_cast<uint16_t>(N), K * 4U, 0, 0, 0, 0);
}
__ubuf__ int32_t* row4I32 = reinterpret_cast<__ubuf__ int32_t*>(tValidF32Ub);
set_mask_norm();
set_vector_mask(0, ~uint64_t(0));
vector_dup(oneVecUb, 1.0f, 1, 1, 1, 8, 8);
vector_dup(cmpMaskUb, 0.0f, 1, 1, 1, 8, 8);
vector_dup(mask28Ub, 28, 1, 1, 1, 8, 8);
vector_dup(classIdxUb, 0.0f, 1, 1, 1, 8, 8);
vector_dup(rowBaseI32, 0, 1, 1, 1, 8, 8);
vector_dup(transI32Ub, 0, 1, 1, 1, 8, 8);
vector_dup(row4I32, 0, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_cmpmask(cmpMaskUb);
set_vector_mask(0, 0xAAAAAAAAAAAAAAAAULL); vadds(classIdxUb, classIdxUb, 1.0f, 1, 1, 1, 8, 8); vadds(transI32Ub, transI32Ub, 32, 1, 1, 1, 8, 8);
set_vector_mask(0, 0xFF00FF00FF00FF00ULL); vadds(rowBaseI32, rowBaseI32, 32, 1, 1, 1, 8, 8); vadds(row4I32, row4I32, 4, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(0, 0xCCCCCCCCCCCCCCCCULL); vadds(classIdxUb, classIdxUb, 2.0f, 1, 1, 1, 8, 8); vadds(transI32Ub, transI32Ub, 64, 1, 1, 1, 8, 8);
set_vector_mask(0, 0xFFFF0000FFFF0000ULL); vadds(rowBaseI32, rowBaseI32, 64, 1, 1, 1, 8, 8); vadds(row4I32, row4I32, 8, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(0, 0xF0F0F0F0F0F0F0F0ULL); vadds(classIdxUb, classIdxUb, 4.0f, 1, 1, 1, 8, 8); vadds(transI32Ub, transI32Ub, 128, 1, 1, 1, 8, 8);
set_vector_mask(0, 0xFFFFFFFF00000000ULL); vadds(rowBaseI32, rowBaseI32, 128, 1, 1, 1, 8, 8); vadds(row4I32, row4I32, 16, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(0, ~uint64_t(0));
vadd(transI32Ub, transI32Ub, row4I32, 1, 1, 1, 1, 8, 8, 8);
SyncMTE2ToV();
if constexpr (!std::is_same<T, float>::value) {
if (C == 8U) {
if constexpr (std::is_same<T, half>::value) vconv_f162f32(xRawUb, xStage16, 1, 1, 1, 8, 4);
else vconv_bf162f32(xRawUb, xStage16, 1, 1, 1, 8, 4);
} else {
const uint64_t cRowM = (uint64_t(1) << C) - 1ULL;
set_vector_mask(0, cRowM);
if constexpr (std::is_same<T, half>::value)
vconv_f162f32(xRawUb, xStage16, static_cast<uint8_t>(N), 1, 1, 1, 1);
else
vconv_bf162f32(xRawUb, xStage16, static_cast<uint8_t>(N), 1, 1, 1, 1);
set_vector_mask(0, ~uint64_t(0));
}
pipe_barrier(PIPE_V);
}
__ubuf__ uint32_t* tOffU32 = reinterpret_cast<__ubuf__ uint32_t*>(tOffF32Ub);
vconv_s322f32(tF32Ub, tI32Ub, 1, 1, 1, 8, 8);
vadds(plusVec, xRawUb, 1.0f, 1, 1, 1, 8, 8);
vshl(tOffU32, reinterpret_cast<__ubuf__ uint32_t*>(tI32Ub), 2U, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vcmpvs_lt(negBitsUb, tF32Ub, 0.0f, 1, 1, 1, 8, 8);
vcmpvs_lt(ltCBitsUb, tF32Ub, static_cast<float>(static_cast<int32_t>(C)), 1, 1, 1, 8, 8);
set_flag(PIPE_V, PIPE_S, EVENT_ID0);
vgather(reinterpret_cast<__ubuf__ uint32_t*>(colLblUb),
reinterpret_cast<__ubuf__ uint32_t*>(transI32Ub),
static_cast<uint32_t>(reinterpret_cast<uint64_t>(tF32Ub)), 8U, 1U);
set_vector_mask(~uint64_t(0), ~uint64_t(0));
vand(reinterpret_cast<__ubuf__ uint16_t*>(tOffU32),
reinterpret_cast<__ubuf__ uint16_t*>(tOffU32),
reinterpret_cast<__ubuf__ uint16_t*>(mask28Ub), 1, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
vor(reinterpret_cast<__ubuf__ uint16_t*>(tOffU32),
reinterpret_cast<__ubuf__ uint16_t*>(tOffU32),
reinterpret_cast<__ubuf__ uint16_t*>(rowBaseI32), 1, 1, 1, 1, 8, 8, 8);
set_vector_mask(0, ~uint64_t(0));
pipe_barrier(PIPE_V);
vgather(reinterpret_cast<__ubuf__ uint32_t*>(tScoresUb),
tOffU32,
static_cast<uint32_t>(reinterpret_cast<uint64_t>(xRawUb)), 8U, 1U);
pipe_barrier(PIPE_V);
vgather(reinterpret_cast<__ubuf__ uint32_t*>(colScoreUb),
reinterpret_cast<__ubuf__ uint32_t*>(transI32Ub),
static_cast<uint32_t>(reinterpret_cast<uint64_t>(tScoresUb)), 8U, 1U);
pipe_barrier(PIPE_V);
wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
const uint64_t negAll = reinterpret_cast<__ubuf__ uint64_t*>(negBitsUb)[0];
const uint64_t ltCAll = reinterpret_cast<__ubuf__ uint64_t*>(ltCBitsUb)[0];
const uint64_t kMask8 = (K >= 8U) ? 0xFFULL : ((1ULL << K) - 1ULL);
const uint64_t n8Mask = (N >= 8U) ? ~uint64_t(0) : ((1ULL << (N * 8U)) - 1ULL);
const uint64_t kRep   = (kMask8 * 0x0101010101010101ULL) & n8Mask;
uint64_t swM = negAll | (~kRep);
swM |= (swM << 1) & 0xFEFEFEFEFEFEFEFEULL;
swM |= (swM << 2) & 0xFCFCFCFCFCFCFCFCULL;
swM |= (swM << 4) & 0xF0F0F0F0F0F0F0F0ULL;
const uint64_t vldAll = (~swM) & ltCAll & kRep;
uint64_t fold8 = vldAll | (vldAll >> 32);
fold8 |= (fold8 >> 16);
fold8 |= (fold8 >> 8);
const uint32_t anyCol8 = static_cast<uint32_t>(fold8 & 0xFFULL);
if (__builtin_expect(anyCol8 == 0U, 0)) {
RunTinyColdZero<T>(yGm, cGm, totalC, yBytes, 1U);
return;
}
const uint32_t maxP = 32U - static_cast<uint32_t>(__builtin_clz(anyCol8));
const uint64_t rowBits = (C == 8U) ? 0xFFULL : ((uint64_t(1) << C) - 1ULL);
const uint64_t keepMask = (rowBits * 0x0101010101010101ULL) & n8Mask;
if (C < 8U) reinterpret_cast<__ubuf__ uint64_t*>(packMaskUb)[0] = keepMask;
const uint64_t fullMaxPMask = (((maxP == 8U) ? 0xFFULL : ((uint64_t(1) << maxP) - 1ULL)) * 0x0101010101010101ULL) & n8Mask;
const bool needVldMask = (vldAll != fullMaxPMask);
const uint8_t maxP8 = static_cast<uint8_t>(maxP);
__ubuf__ uint64_t* vldMaskAll = reinterpret_cast<__ubuf__ uint64_t*>(validBitsUb);
if (needVldMask) {
uint64_t xt = vldAll;
uint64_t dt = (xt ^ (xt >> 7)) & 0x00AA00AA00AA00AAULL;
xt = xt ^ dt ^ (dt << 7);
dt = (xt ^ (xt >> 14)) & 0x0000CCCC0000CCCCULL;
xt = xt ^ dt ^ (dt << 14);
dt = (xt ^ (xt >> 28)) & 0x00000000F0F0F0F0ULL;
xt = xt ^ dt ^ (dt << 28);
for (uint32_t p = 0U; p < maxP; ++p) {
const uint64_t b = (xt >> (p << 3)) & 0xFFULL;
const uint64_t y = (b * 0x0101010101010101ULL) & 0x8040201008040201ULL;
const uint64_t lo = ((y + 0x00406070787C7E7FULL) & 0x8080808080808080ULL) >> 7;
vldMaskAll[p] = lo * 0xFFULL;
}
}
set_vector_mask(0, ~uint64_t(0));
vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(sVecBrc),
reinterpret_cast<__ubuf__ uint32_t*>(colScoreUb), 1, 8, maxP8);
vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(tLblBrc),
reinterpret_cast<__ubuf__ uint32_t*>(colLblUb), 1, 8, maxP8);
pipe_barrier(PIPE_V);
vsubrelu(tmpAll, plusVec, sVecBrc, maxP8, 1, 1, 1, 8, 0, 8);
vcmpv_eq(eqBitsAll, classIdxUb, tLblBrc, maxP8, 1, 1, 1, 8, 0, 8);
pipe_barrier(PIPE_V);
if (needVldMask) {
SyncSToV();
vsel(tmpAll, tmpAll, validBitsUb, maxP8, 1, 1, 1, 8, 8, 8, 1);
set_vector_mask(0, (uint64_t(1) << (maxP << 2)) - 1ULL);
vand(reinterpret_cast<__ubuf__ uint16_t*>(eqBitsAll),
reinterpret_cast<__ubuf__ uint16_t*>(eqBitsAll),
reinterpret_cast<__ubuf__ uint16_t*>(validBitsUb), 1, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(0, ~uint64_t(0));
}
vsel(oneHotAll, oneVecUb, eqBitsAll, maxP8, 1, 1, 1, 8, 0, 8, 1);
pipe_barrier(PIPE_V);
uint32_t cur = maxP;
while (cur > 1U) {
const uint32_t half = cur >> 1;
const uint32_t s1 = (cur - half) << 6;
vadd(oneHotAll, oneHotAll, oneHotAll + s1, static_cast<uint8_t>(half), 1, 1, 1, 8, 8, 8);
vadd(tmpAll, tmpAll, tmpAll + s1, static_cast<uint8_t>(half), 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
cur -= half;
}
vconv_f322s32r(tI32Ub, oneHotAll, 1, 1, 1, 8, 8);
vcmpvs_eq(nonTgtBitsUb, oneHotAll, 0.0f, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vsel(tmpAll, tmpAll, nonTgtBitsUb, 1, 1, 1, 1, 8, 8, 8, 1);
if (C < 8U) {
if (!needVldMask) SyncSToV();
set_mask_count();
set_vector_mask(0, 64ULL);
vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(packedCntUb),
reinterpret_cast<__ubuf__ uint32_t*>(tI32Ub),
packMaskUb, 1U, 1U, 0U, 8U, 0U);
set_mask_norm();
SyncVToMTE3();
RawStore1D<int32_t>(cGm, packedCntUb, totalC * 4U);
} else {
SyncVToMTE3();
RawStore1D<int32_t>(cGm, tI32Ub, totalC * 4U);
}
pipe_barrier(PIPE_V);
set_vector_mask(0, keepMask);
float sc = invC;
if (reduction != 0U) {
vcadd(rowSumUb, tmpAll, 1, 1, 1, 8, 0);
pipe_barrier(PIPE_V);
set_vector_mask(0, 1ULL);
sc = invScale;
} else {
vcgadd(rowSumUb, tmpAll, 1, 1, 1, 8);
pipe_barrier(PIPE_V);
set_vector_mask(0, (1ULL << N) - 1ULL);
}
if constexpr (std::is_same<T, float>::value) {
vmuls(reinterpret_cast<__ubuf__ float*>(yOutUb), rowSumUb, sc, 1, 1, 1, 8, 8);
} else {
vmuls(rowSumUb, rowSumUb, sc, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
if constexpr (std::is_same<T, half>::value) vconv_f322f16(yOutUb, rowSumUb, 1, 1, 1, 4, 8);
else vconv_f322bf16r(yOutUb, rowSumUb, 1, 1, 1, 4, 8);
}
SyncVToMTE3();
RawStore1D<T>(yGm, yOutUb, yBytes);
set_vector_mask(~uint64_t(0), ~uint64_t(0));
pipe_barrier(PIPE_ALL);
}
template <typename T>
__aicore__ inline void RunAivTinyC64(
GM_ADDR xAddr, GM_ADDR tAddr, GM_ADDR yAddr, GM_ADDR cAddr,
const __gm__ MultilabelMarginLossTilingData* td)
{
const uint32_t meta0 = td->meta0;
const uint32_t reduction = meta0 & 3U;
const uint32_t N = td->rows32;
const uint32_t C32 = td->classes32;
const uint32_t K32 = td->targetW32;
const float invC = td->invC;
const __gm__ T* xGm = reinterpret_cast<const __gm__ T*>(xAddr);
const __gm__ int32_t* tGm = reinterpret_cast<const __gm__ int32_t*>(tAddr);
__gm__ T* yGm = reinterpret_cast<__gm__ T*>(yAddr);
__gm__ int32_t* cGm = reinterpret_cast<__gm__ int32_t*>(cAddr);
__ubuf__ T* yBatchUb = UbPtr<T>(28416U);
ProcessTinyC64VecV3<T>(
xGm, tGm, cGm, 0, N, C32, K32, reduction, invC, td->invScale, yBatchUb);
const uint32_t yBytes = (reduction == 0U ? N : 1U) * static_cast<uint32_t>(sizeof(T));
SyncVToMTE3();
RawStore1D<T>(yGm, yBatchUb, yBytes);
set_vector_mask(~uint64_t(0), ~uint64_t(0));
pipe_barrier(PIPE_ALL);
}
template <typename T>
__aicore__ inline void RunAivTiny1RowC256(
const __gm__ T* xGm, const __gm__ int32_t* tGm, __gm__ T* yGm, __gm__ int32_t* cGm,
uint32_t C, uint32_t K, float invC)
{
const uint32_t cVecs = (C + 63U) >> 6;
const uint32_t kVecs = (K + 63U) >> 6;
const uint8_t  cReps = static_cast<uint8_t>(cVecs);
const uint8_t  kReps = static_cast<uint8_t>(kVecs);
const uint32_t lenBytesC = C * 4U;
__ubuf__ float*   xRawUb      = UbPtr<float>(0U);
__ubuf__ float*   plusUb      = UbPtr<float>(1024U);
__ubuf__ int32_t* tI32Ub      = UbPtr<int32_t>(2048U);
__ubuf__ float*   tF32Ub      = UbPtr<float>(3072U);
__ubuf__ T*       xStage16    = UbPtr<T>(4096U);
__ubuf__ float*   classIdxUb  = UbPtr<float>(4608U);
__ubuf__ float*   oneVecUb    = UbPtr<float>(5632U);
__ubuf__ float*   cmpMaskUb   = UbPtr<float>(5888U);
__ubuf__ uint8_t* negBitsUb   = UbPtr<uint8_t>(6144U);
__ubuf__ uint8_t* ltCBitsUb   = UbPtr<uint8_t>(6208U);
__ubuf__ uint8_t* validBitsUb = UbPtr<uint8_t>(6272U);
__ubuf__ float*   workUb      = UbPtr<float>(6336U);
__ubuf__ T*       yOutUb      = UbPtr<T>(6592U);
__ubuf__ float*   countsF32Ub = UbPtr<float>(6912U);
__ubuf__ float*   acc0Ub      = UbPtr<float>(7936U);
__ubuf__ float*   tF32Clean   = UbPtr<float>(8960U);
__ubuf__ float*   tOffF32Ub   = UbPtr<float>(9984U);
__ubuf__ float*   tScoresUb   = UbPtr<float>(11008U);
__ubuf__ float*   tValidF32Ub = UbPtr<float>(12032U);
__ubuf__ uint8_t* eqBitsAll   = UbPtr<uint8_t>(13056U);
__ubuf__ float*   tLblBrc     = UbPtr<float>(15104U);
__ubuf__ float*   sVecBrc     = UbPtr<float>(18176U);
__ubuf__ float*   vldBrc      = UbPtr<float>(21248U);
__ubuf__ float*   tmpAll      = UbPtr<float>(24576U);
__ubuf__ float*   oneHotAll   = UbPtr<float>(73728U);
if (K == 0U) {
set_mask_norm();
set_vector_mask(0, ~uint64_t(0));
vector_dup(tI32Ub, 0, cReps, 1, 1, 8, 8);
vector_dup(reinterpret_cast<__ubuf__ int32_t*>(yOutUb), 0, 1, 1, 1, 8, 8);
SyncVToMTE3();
RawStore1D<int32_t>(cGm, tI32Ub, lenBytesC);
RawStore1D<T>(yGm, yOutUb, static_cast<uint32_t>(sizeof(T)));
pipe_barrier(PIPE_ALL);
return;
}
if constexpr (std::is_same<T, float>::value) {
RawLoad1D<float>(xRawUb, xGm, lenBytesC);
} else {
RawLoad1D<T>(xStage16, xGm, C * 2U);
}
RawLoad1D<int32_t>(tI32Ub, tGm, K * 4U);
set_mask_norm();
set_vector_mask(0, ~uint64_t(0));
vector_dup(oneVecUb, 1.0f, 1, 1, 1, 8, 8);
vector_dup(cmpMaskUb, 0.0f, 1, 1, 1, 8, 8);
vector_dup(classIdxUb, 0.0f, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_cmpmask(cmpMaskUb);
set_vector_mask(0, 0xAAAAAAAAAAAAAAAAULL); vadds(classIdxUb, classIdxUb, 1.0f, 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
set_vector_mask(0, 0xCCCCCCCCCCCCCCCCULL); vadds(classIdxUb, classIdxUb, 2.0f, 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
set_vector_mask(0, 0xF0F0F0F0F0F0F0F0ULL); vadds(classIdxUb, classIdxUb, 4.0f, 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
set_vector_mask(0, 0xFF00FF00FF00FF00ULL); vadds(classIdxUb, classIdxUb, 8.0f, 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
set_vector_mask(0, 0xFFFF0000FFFF0000ULL); vadds(classIdxUb, classIdxUb, 16.0f, 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
set_vector_mask(0, 0xFFFFFFFF00000000ULL); vadds(classIdxUb, classIdxUb, 32.0f, 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
set_vector_mask(0, ~uint64_t(0));
vadds(classIdxUb + 64U, classIdxUb, 64.0f, 1, 1, 1, 8, 8);
if (cVecs >= 3U) vadds(classIdxUb + 128U, classIdxUb, 128.0f, 1, 1, 1, 8, 8);
if (cVecs >= 4U) vadds(classIdxUb + 192U, classIdxUb, 192.0f, 1, 1, 1, 8, 8);
SyncMTE2ToV();
if constexpr (!std::is_same<T, float>::value) {
if constexpr (std::is_same<T, half>::value) vconv_f162f32(xRawUb, xStage16, cReps, 1, 1, 8, 4);
else vconv_bf162f32(xRawUb, xStage16, cReps, 1, 1, 8, 4);
pipe_barrier(PIPE_V);
}
vconv_s322f32(tF32Ub, tI32Ub, kReps, 1, 1, 8, 8);
vadds(plusUb, xRawUb, 1.0f, cReps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vcmpvs_lt(negBitsUb, tF32Ub, 0.0f, kReps, 1, 1, 8, 8);
vcmpvs_lt(ltCBitsUb, tF32Ub, static_cast<float>(static_cast<int32_t>(C)), kReps, 1, 1, 8, 8);
SyncVToS();
__ubuf__ uint64_t* neg64 = reinterpret_cast<__ubuf__ uint64_t*>(negBitsUb);
__ubuf__ uint64_t* ltC64 = reinterpret_cast<__ubuf__ uint64_t*>(ltCBitsUb);
__ubuf__ uint64_t* vld64 = reinterpret_cast<__ubuf__ uint64_t*>(validBitsUb);
uint64_t vldArr[4] = {0ULL, 0ULL, 0ULL, 0ULL};
uint32_t maxP = 0U;
bool stopped = false;
for (uint32_t v = 0U; v < kVecs; ++v) {
if (stopped) { vldArr[v] = 0ULL; continue; }
const uint32_t remK = K - (v << 6);
const uint64_t kMask = (remK >= 64U) ? ~uint64_t(0) : ((uint64_t(1) << remK) - 1ULL);
const uint64_t neg = neg64[v] | (~kMask);
const uint64_t pref = (neg == 0ULL) ? ~uint64_t(0) : ((neg & (~neg + 1ULL)) - 1ULL);
if (neg != 0ULL) stopped = true;
const uint64_t vm = pref & ltC64[v] & kMask;
vldArr[v] = vm;
if (vm != 0ULL) {
maxP = (v << 6) + (64U - static_cast<uint32_t>(__builtin_clzll(vm)));
}
}
if (maxP == 0U) {
set_vector_mask(0, ~uint64_t(0));
vector_dup(tI32Ub, 0, cReps, 1, 1, 8, 8);
vector_dup(reinterpret_cast<__ubuf__ int32_t*>(yOutUb), 0, 1, 1, 1, 8, 8);
SyncVToMTE3();
RawStore1D<int32_t>(cGm, tI32Ub, lenBytesC);
RawStore1D<T>(yGm, yOutUb, static_cast<uint32_t>(sizeof(T)));
pipe_barrier(PIPE_ALL);
return;
}
const uint32_t actKVecs = (maxP + 63U) >> 6;
const uint8_t  actKReps = static_cast<uint8_t>(actKVecs);
bool needVldMask = false;
for (uint32_t v = 0U; v < actKVecs; ++v) {
vld64[v] = vldArr[v];
const uint32_t remP = maxP - (v << 6);
const uint64_t fullM = (remP >= 64U) ? ~uint64_t(0) : ((uint64_t(1) << remP) - 1ULL);
if (vldArr[v] != fullM) needVldMask = true;
}
__ubuf__ float* tCleanSrc = tF32Ub;
if (!needVldMask) {
vmuls(tOffF32Ub, tF32Ub, 4.0f, actKReps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vconv_f322s32r(tI32Ub, tOffF32Ub, actKReps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vmins(tI32Ub, tI32Ub, static_cast<int32_t>((C - 1U) * 4U), actKReps, 1, 1, 8, 8, false, false);
pipe_barrier(PIPE_V);
vmaxs(tI32Ub, tI32Ub, 0, actKReps, 1, 1, 8, 8, false, false);
pipe_barrier(PIPE_V);
vgather(reinterpret_cast<__ubuf__ uint32_t*>(tScoresUb),
reinterpret_cast<__ubuf__ uint32_t*>(tI32Ub),
static_cast<uint32_t>(reinterpret_cast<uint64_t>(xRawUb)), 8U, actKReps);
pipe_barrier(PIPE_V);
} else {
tCleanSrc = tF32Clean;
SyncSToV();
set_vector_mask(0, ~uint64_t(0));
vector_dup(cmpMaskUb, -1.0f, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_cmpmask(cmpMaskUb);
vsel(tF32Clean, tF32Ub, validBitsUb, actKReps, 1, 1, 1, 8, 8, 8, 1);
vector_dup(cmpMaskUb, 0.0f, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_cmpmask(cmpMaskUb);
vrelu(tOffF32Ub, tF32Clean, actKReps, 1, 1, 8, 8);
vsel(tValidF32Ub, oneVecUb, validBitsUb, actKReps, 1, 1, 1, 8, 0, 8, 1);
pipe_barrier(PIPE_V);
vmuls(tOffF32Ub, tOffF32Ub, 4.0f, actKReps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vconv_f322s32r(tI32Ub, tOffF32Ub, actKReps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vgather(reinterpret_cast<__ubuf__ uint32_t*>(tScoresUb),
reinterpret_cast<__ubuf__ uint32_t*>(tI32Ub),
static_cast<uint32_t>(reinterpret_cast<uint64_t>(xRawUb)), 8U, actKReps);
pipe_barrier(PIPE_V);
}
const uint32_t pStep = (cVecs == 2U) ? 96U : ((cVecs == 3U) ? 64U : 48U);
bool firstChunk = true;
for (uint32_t p0 = 0U; p0 < maxP; p0 += pStep) {
const uint32_t curP = MinU32(pStep, maxP - p0);
const uint8_t curP8 = static_cast<uint8_t>(curP);
const uint8_t brcR = static_cast<uint8_t>((curP + 7U) >> 3);
const uint32_t eqStrideB = AlignUpU32(curP * 8U, 32U);
vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(tLblBrc),
reinterpret_cast<__ubuf__ uint32_t*>(tCleanSrc + p0), 1, 8, brcR);
vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(sVecBrc),
reinterpret_cast<__ubuf__ uint32_t*>(tScoresUb + p0), 1, 8, brcR);
if (needVldMask) {
vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(vldBrc),
reinterpret_cast<__ubuf__ uint32_t*>(tValidF32Ub + p0), 1, 8, brcR);
}
pipe_barrier(PIPE_V);
for (uint32_t c = 0U; c < cVecs; ++c) {
vcmpv_eq(eqBitsAll + c * eqStrideB, classIdxUb + (c << 6), tLblBrc, curP8, 1, 1, 0, 8, 0, 1);
vsub(tmpAll + ((c * curP) << 6), plusUb + (c << 6), sVecBrc, curP8, 1, 1, 0, 8, 0, 1);
}
pipe_barrier(PIPE_V);
for (uint32_t c = 0U; c < cVecs; ++c) {
vsel(oneHotAll + ((c * curP) << 6), oneVecUb, eqBitsAll + c * eqStrideB, curP8, 1, 1, 1, 8, 0, 8, 1);
}
vrelu(tmpAll, tmpAll, static_cast<uint8_t>(cVecs * curP), 1, 1, 8, 8);
pipe_barrier(PIPE_V);
if (needVldMask) {
for (uint32_t c = 0U; c < cVecs; ++c) {
vmul(tmpAll + ((c * curP) << 6), tmpAll + ((c * curP) << 6), vldBrc, curP8, 1, 1, 0, 8, 8, 1);
}
pipe_barrier(PIPE_V);
}
uint32_t cp = curP;
while (cp > 1U) {
const uint32_t half = cp >> 1;
const uint32_t s1 = (cp - half) << 6;
const uint8_t h8 = static_cast<uint8_t>(half);
for (uint32_t c = 0U; c < cVecs; ++c) {
const uint32_t cBase = (c * curP) << 6;
vadd(oneHotAll + cBase, oneHotAll + cBase, oneHotAll + cBase + s1, h8, 1, 1, 1, 8, 8, 8);
vadd(tmpAll + cBase, tmpAll + cBase, tmpAll + cBase + s1, h8, 1, 1, 1, 8, 8, 8);
}
pipe_barrier(PIPE_V);
cp -= half;
}
if (firstChunk) {
for (uint32_t c = 0U; c < cVecs; ++c) {
const uint32_t cBase = (c * curP) << 6;
vadds(countsF32Ub + (c << 6), oneHotAll + cBase, 0.0f, 1, 1, 1, 8, 8);
vadds(acc0Ub + (c << 6), tmpAll + cBase, 0.0f, 1, 1, 1, 8, 8);
}
pipe_barrier(PIPE_V);
firstChunk = false;
} else {
for (uint32_t c = 0U; c < cVecs; ++c) {
const uint32_t cBase = (c * curP) << 6;
vadd(countsF32Ub + (c << 6), countsF32Ub + (c << 6), oneHotAll + cBase, 1, 1, 1, 1, 8, 8, 8);
vadd(acc0Ub + (c << 6), acc0Ub + (c << 6), tmpAll + cBase, 1, 1, 1, 1, 8, 8, 8);
}
pipe_barrier(PIPE_V);
}
}
vconv_f322s32r(tI32Ub, countsF32Ub, cReps, 1, 1, 8, 8);
vcmpvs_eq(negBitsUb, countsF32Ub, 0.0f, cReps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
SyncVToMTE3();
RawStore1D<int32_t>(cGm, tI32Ub, lenBytesC);
vsel(acc0Ub, acc0Ub, negBitsUb, cReps, 1, 1, 1, 8, 8, 8, 1);
pipe_barrier(PIPE_V);
const uint32_t tailLen = C - ((cVecs - 1U) << 6);
if (tailLen < 64U) {
set_vector_mask(0, (~uint64_t(0)) << tailLen);
vector_dup(acc0Ub + ((cVecs - 1U) << 6), 0.0f, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(0, ~uint64_t(0));
}
vcadd(workUb, acc0Ub, cReps, 1, 1, 8, 0);
pipe_barrier(PIPE_V);
set_vector_mask(0, (1ULL << cVecs) - 1ULL);
vcadd(workUb, workUb, 1, 1, 1, 8, 0);
pipe_barrier(PIPE_V);
set_vector_mask(0, 1ULL);
if constexpr (std::is_same<T, float>::value) {
vmuls(reinterpret_cast<__ubuf__ float*>(yOutUb), workUb, invC, 1, 1, 1, 8, 8);
} else {
vmuls(workUb, workUb, invC, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
if constexpr (std::is_same<T, half>::value) vconv_f322f16(yOutUb, workUb, 1, 1, 1, 4, 8);
else vconv_f322bf16r(yOutUb, workUb, 1, 1, 1, 4, 8);
}
SyncVToMTE3();
RawStore1D<T>(yGm, yOutUb, static_cast<uint32_t>(sizeof(T)));
pipe_barrier(PIPE_ALL);
}
template <typename T>
static __attribute__((noinline)) __aicore__ void RunSingleRowWideCore(
const __gm__ T* xGm, const __gm__ int32_t* tGm, __gm__ T* yGm, __gm__ int32_t* cGm,
uint32_t C32, int64_t K, float invC)
{
const uint32_t cAl64 = AlignUpU32(C32, 64U);
__ubuf__ int32_t* countsFullUb = UbPtr<int32_t>(0U);
__ubuf__ float*   plusUb       = UbPtr<float>(65536U);
__ubuf__ float*   acc0Ub       = UbPtr<float>(73728U);
__ubuf__ float*   acc1Ub       = UbPtr<float>(81920U);
__ubuf__ float*   t0Ub         = UbPtr<float>(90112U);
__ubuf__ float*   t1Ub         = UbPtr<float>(98304U);
__ubuf__ float*   t2Ub         = UbPtr<float>(106496U);
__ubuf__ float*   t3Ub         = UbPtr<float>(114688U);
__ubuf__ int32_t* tTileUb      = UbPtr<int32_t>(122880U);
__ubuf__ float*   workUb       = UbPtr<float>(139264U);
__ubuf__ T*       yOutUb       = UbPtr<T>(180224U);
const uint32_t sortProbe = (C32 <= 256U) ? 40U : ((C32 <= 1024U) ? 64U : ((C32 <= 4096U) ? 112U : 180U));
float rowSum = 0.0f;
if (C32 >= 64U && C32 <= 8192U && IsRowDenseProbe(tGm, K, sortProbe)) {
alignas(8) uint16_t localCnt[8193];
bool zeroed = false;
const bool hasValid = ScanDenseToUbSortOnly(tGm, K, C32, cAl64, countsFullUb, tTileUb, localCnt, &zeroed);
if (hasValid) {
rowSum = EvalSortedRow<T>(xGm, C32, countsFullUb);
}
SyncVToMTE3();
SyncSToMTE3();
RawStore1D<int32_t>(cGm, countsFullUb, C32 * 4U);
} else {
uint16_t stackLbl[MML_TGT_BATCH];
VecDupI32(countsFullUb, 0, cAl64);
SyncVToS();
const UbScanRes scan = ScanTargetsToUbCounts(tGm, K, C32, countsFullUb, stackLbl, tTileUb);
rowSum = EvalResidentWide<T, true>(
xGm, C32, 0U, C32, scan, stackLbl, 0U, scan.uniqueCount,
countsFullUb, plusUb, acc0Ub, acc1Ub, t0Ub, t1Ub, t2Ub, t3Ub, workUb);
SyncSToMTE3();
RawStore1D<int32_t>(cGm, countsFullUb, C32 * 4U);
}
StoreScalarYUb<T>(yOutUb, 0U, rowSum * invC);
SyncSToMTE3();
RawStore1D<T>(yGm, yOutUb, static_cast<uint32_t>(sizeof(T)));
pipe_barrier(PIPE_ALL);
}
template <typename T>
__aicore__ inline void RunAivTinyWide(
GM_ADDR xAddr, GM_ADDR tAddr, GM_ADDR yAddr, GM_ADDR cAddr,
const __gm__ MultilabelMarginLossTilingData* td)
{
const uint32_t meta0 = td->meta0;
const uint32_t reduction = meta0 & 3U;
const uint32_t N = td->rows32;
const uint32_t C32 = td->classes32;
const uint32_t K32 = td->targetW32;
const float invC = td->invC;
const __gm__ T* xGm = reinterpret_cast<const __gm__ T*>(xAddr);
const __gm__ int32_t* tGm = reinterpret_cast<const __gm__ int32_t*>(tAddr);
__gm__ T* yGm = reinterpret_cast<__gm__ T*>(yAddr);
__gm__ int32_t* cGm = reinterpret_cast<__gm__ int32_t*>(cAddr);
if (N == 1U) {
if (C32 > 64U && C32 <= 256U && K32 <= 256U && td->targetW64 <= 256) {
RunAivTiny1RowC256<T>(xGm, tGm, yGm, cGm, C32, K32, invC);
return;
}
RunSingleRowWideCore<T>(xGm, tGm, yGm, cGm, C32, td->targetW64, invC);
return;
}
const uint32_t batchB = td->paramA;
const uint32_t rowStride = td->paramB;
__ubuf__ T* yBatchUb = UbPtr<T>(114688U);
float sum = 0.0f, corr = 0.0f;
ProcessRowBatchFast<T, true, true>(
xGm, tGm, cGm, 0, batchB, C32, td->targetW64, rowStride, invC,
(reduction == 0U), yBatchUb, nullptr, sum, corr, (reduction != 0U));
if (reduction != 0U) {
if (reduction == 1U && N > 1U) sum *= td->invN;
StoreScalarYUb<T>(yBatchUb, 0U, sum);
}
const uint32_t yBytes = (reduction == 0U ? N : 1U) * static_cast<uint32_t>(sizeof(T));
SyncSToMTE3();
RawStore1D<T>(yGm, yBatchUb, yBytes);
pipe_barrier(PIPE_ALL);
}
template <typename T>
static __attribute__((noinline)) __aicore__ void RunAivMultiWide(
const __gm__ T* xGm, const __gm__ int32_t* tGm, __gm__ T* yGm, __gm__ int32_t* cGm,
const __gm__ MultilabelMarginLossTilingData* td,
int64_t rBeg, int64_t rEnd, uint32_t reduction, uint32_t C32, uint32_t cAl64, int64_t C, int64_t K, float invC)
{
__ubuf__ int32_t* countsFullUb = UbPtr<int32_t>(0U);
__ubuf__ float*   plusUb       = UbPtr<float>(65536U);
__ubuf__ float*   acc0Ub       = UbPtr<float>(73728U);
__ubuf__ float*   acc1Ub       = UbPtr<float>(81920U);
__ubuf__ float*   t0Ub         = UbPtr<float>(90112U);
__ubuf__ float*   t1Ub         = UbPtr<float>(98304U);
__ubuf__ float*   t2Ub         = UbPtr<float>(106496U);
__ubuf__ float*   t3Ub         = UbPtr<float>(114688U);
__ubuf__ int32_t* tTileUb      = UbPtr<int32_t>(122880U);
__ubuf__ float*   workUb       = UbPtr<float>(139264U);
__ubuf__ T*       yOutUb       = UbPtr<T>(180224U);
uint16_t stackLbl[MML_TGT_BATCH];
alignas(8) uint16_t persistCnt[8193];
bool persistZeroed = false;
uint16_t* persistPtr = (C32 <= 8192U && K > 64 && K <= 65535) ? persistCnt : nullptr;
float sum = 0.0f, corr = 0.0f;
uint32_t yBufCnt = 0U;
int64_t yBufStart = rBeg;
const uint32_t sortProbe = (C32 <= 256U) ? 40U : ((C32 <= 1024U) ? 64U : ((C32 <= 4096U) ? 112U : 180U));
const bool canFastDense = (C32 >= 64U && C32 <= 8192U && K > static_cast<int64_t>(sortProbe));
bool mte3CountsPending = false;
bool nextPrescanned = false;
for (int64_t r = rBeg; r < rEnd; ++r) {
const __gm__ int32_t* tRowR = tGm + r * K;
float rowSum = 0.0f;
if (canFastDense && IsRowDenseProbe(tRowR, K, sortProbe)) {
const bool hasValid = ScanDenseToUbSortOnly(tRowR, K, C32, cAl64, countsFullUb, tTileUb, persistCnt, &persistZeroed,
&mte3CountsPending, false);
if (hasValid) {
rowSum = EvalSortedRow<T>(xGm + r * C, C32, countsFullUb);
}
SyncVToMTE3();
SyncSToMTE3();
RawStore1D<int32_t>(cGm + r * C, countsFullUb, C32 * 4U);
set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
mte3CountsPending = true;
} else {
if (mte3CountsPending) {
wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
mte3CountsPending = false;
}
VecDupI32(countsFullUb, 0, cAl64);
SyncVToS();
const UbScanRes scan = ScanTargetsToUbCounts(
tRowR, K, C32, countsFullUb, stackLbl, tTileUb, persistPtr, &persistZeroed);
const bool sortMutatesTail = (C32 < cAl64) && (C32 <= 8192U) &&
(scan.overflow || (C32 <= 4096U && C32 >= 96U && scan.uniqueCount >= 56U));
if (!sortMutatesTail) {
SyncSToMTE3();
RawStore1D<int32_t>(cGm + r * C, countsFullUb, C32 * 4U);
}
rowSum = EvalResidentWide<T, true>(
xGm + r * C, C32, 0U, C32, scan, stackLbl, 0U, scan.uniqueCount,
countsFullUb, plusUb, acc0Ub, acc1Ub, t0Ub, t1Ub, t2Ub, t3Ub, workUb);
if (sortMutatesTail) {
SyncSToMTE3();
RawStore1D<int32_t>(cGm + r * C, countsFullUb, C32 * 4U);
}
SyncMTE3ToV();
}
const float loss = rowSum * invC;
if (reduction == 0U) {
StoreScalarYUb<T>(yOutUb, yBufCnt++, loss);
if (yBufCnt == 256U || r + 1 == rEnd) {
SyncSToMTE3();
RawStore1D<T>(yGm + yBufStart, yOutUb, yBufCnt * static_cast<uint32_t>(sizeof(T)));
SyncMTE3ToS();
yBufStart = r + 1;
yBufCnt = 0U;
}
} else {
KahanAdd(sum, corr, loss);
}
}
if (mte3CountsPending) {
wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
mte3CountsPending = false;
}
if (reduction != 0U) {
if (reduction == 1U) sum *= td->invN;
StoreScalarYUb<T>(yOutUb, 0U, sum);
SyncSToMTE3();
RawStore1D<T>(yGm, yOutUb, static_cast<uint32_t>(sizeof(T)));
}
pipe_barrier(PIPE_ALL);
}
template <typename T>
__aicore__ inline void RunAivMulti(
GM_ADDR xAddr, GM_ADDR tAddr, GM_ADDR yAddr, GM_ADDR cAddr,
const __gm__ MultilabelMarginLossTilingData* td)
{
const uint32_t meta0 = td->meta0;
const uint32_t reduction = meta0 & 3U;
const uint32_t subMode = (meta0 >> 2) & 0xFU;
const uint32_t r32 = td->rows32;
const uint32_t C32 = td->classes32;
const uint32_t k32 = td->targetW32;
const int64_t N = (r32 != 0U) ? static_cast<int64_t>(r32) : td->rows64;
const int64_t C = static_cast<int64_t>(C32);
const int64_t K = (k32 != 0U) ? static_cast<int64_t>(k32) : td->targetW64;
const uint32_t cAl64 = AlignUpU32(C32, 64U);
const float invC = td->invC;
const __gm__ T* xGm = reinterpret_cast<const __gm__ T*>(xAddr);
const __gm__ int32_t* tGm = reinterpret_cast<const __gm__ int32_t*>(tAddr);
__gm__ T* yGm = reinterpret_cast<__gm__ T*>(yAddr);
__gm__ int32_t* cGm = reinterpret_cast<__gm__ int32_t*>(cAddr);
int64_t rBeg = 0;
int64_t rEnd = N;
if (subMode == 0U) {
const int64_t blk = static_cast<int64_t>(GetBlockIdx());
const int64_t rowsPerBlk = static_cast<int64_t>(td->paramB);
rBeg = blk * rowsPerBlk;
rEnd = MinI64(N, rBeg + rowsPerBlk);
if (rBeg >= rEnd) return;
const uint32_t rowBatchB = td->paramA;
if (C32 == 1U && K <= 64 && rowBatchB >= 1U) {
ProcessRowsNarrowC4<T>(xGm, tGm, cGm, yGm, rBeg, rEnd, rowBatchB, C32, static_cast<uint32_t>(K), invC);
return;
}
if (C32 >= 2U && C32 <= 8U && K <= 8) {
ProcessBatchC8PipeV<T, true>(
xGm, tGm, cGm, yGm, nullptr, rBeg, rEnd, C32, static_cast<uint32_t>(K),
0U, invC, nullptr, nullptr);
return;
}
if (C32 >= 2U && C32 <= 16U && K <= 16) {
ProcessBatchSmallCPipeV<T, true, 16U>(
xGm, tGm, cGm, yGm, nullptr, rBeg, rEnd, C32, static_cast<uint32_t>(K),
0U, invC, nullptr, nullptr);
return;
}
if (C32 >= 2U && C32 <= 32U && K <= 32) {
ProcessBatchSmallCPipeV<T, true, 32U>(
xGm, tGm, cGm, yGm, nullptr, rBeg, rEnd, C32, static_cast<uint32_t>(K),
0U, invC, nullptr, nullptr);
return;
}
if (C32 >= 2U && C32 <= 64U && K >= 30 && K <= 64 && (rEnd - rBeg) >= 16 &&
(tGm[rBeg * K + 27] >= 0 || tGm[((rBeg + rEnd) >> 1) * K + 27] >= 0)) {
RunBatchC64SortedPipeV<T, true>(
xGm, tGm, cGm, yGm, nullptr, rBeg, rEnd, C32, static_cast<uint32_t>(K),
0U, invC, nullptr, nullptr);
return;
}
if (C32 >= 2U && C32 <= 64U && K <= 64) {
ProcessBatchC64PipeV<T, true>(
xGm, tGm, cGm, yGm, nullptr, rBeg, rEnd, C32, static_cast<uint32_t>(K),
0U, invC, nullptr, nullptr, 0U);
return;
}
if (C32 <= 1024U && rowBatchB >= 1U) {
const uint32_t rowStride = AlignUpU32(C32, 64U);
__ubuf__ T* yBatchUb = UbPtr<T>(114688U);
float dummySum = 0.0f, dummyCorr = 0.0f;
for (int64_t r0 = rBeg; r0 < rEnd; r0 += static_cast<int64_t>(rowBatchB)) {
const uint32_t curB = static_cast<uint32_t>(MinI64(static_cast<int64_t>(rowBatchB), rEnd - r0));
ProcessRowBatchFast<T, true, true>(
xGm, tGm, cGm, r0, curB, C32, K, rowStride, invC,
true, yBatchUb, nullptr, dummySum, dummyCorr, false);
SyncSToMTE3();
RawStore1D<T>(yGm + r0, yBatchUb, curB * static_cast<uint32_t>(sizeof(T)));
SyncMTE3ToS();
}
pipe_barrier(PIPE_ALL);
return;
}
}
RunAivMultiWide<T>(xGm, tGm, yGm, cGm, td, rBeg, rEnd, reduction, C32, cAl64, C, K, invC);
}
template <typename T>
static __attribute__((noinline)) __aicore__ void RunMixRowParWide(
const __gm__ T* xGm, const __gm__ int32_t* tGm, __gm__ int32_t* cGm,
__gm__ float* wsFloatGm, __gm__ int32_t* wsSeamGm,
const __gm__ MultilabelMarginLossTilingData* td,
int64_t rBeg, int64_t rEnd, uint32_t blk, uint32_t reduction, bool needSeam, bool fastPack,
uint32_t C32, uint32_t cAl64, int64_t C, int64_t K, int64_t slotFloats,
float& blkSum, float& blkCorr)
{
__ubuf__ int32_t* countsFullUb = UbPtr<int32_t>(0U);
__ubuf__ float*   plusUb       = UbPtr<float>(65536U);
__ubuf__ float*   acc0Ub       = UbPtr<float>(73728U);
__ubuf__ float*   acc1Ub       = UbPtr<float>(81920U);
__ubuf__ float*   t0Ub         = UbPtr<float>(90112U);
__ubuf__ float*   t1Ub         = UbPtr<float>(98304U);
__ubuf__ float*   t2Ub         = UbPtr<float>(106496U);
__ubuf__ float*   t3Ub         = UbPtr<float>(114688U);
__ubuf__ int32_t* tTileUb      = UbPtr<int32_t>(122880U);
__ubuf__ float*   workUb       = UbPtr<float>(139264U);
__ubuf__ float*   yF32RowUb    = UbPtr<float>(180224U);
__ubuf__ int32_t* seamTmpUb    = UbPtr<int32_t>(184320U);
uint16_t stackLbl[MML_TGT_BATCH];
alignas(8) uint16_t persistCnt[8193];
bool persistZeroed = false;
uint16_t* persistPtr = (C32 <= 8192U && K > 64 && K <= 65535) ? persistCnt : nullptr;
const float invC = td->invC;
uint32_t localIdx = 0U;
int64_t flushedOff = 0;
const uint32_t sortProbe = (C32 <= 256U) ? 40U : ((C32 <= 1024U) ? 64U : ((C32 <= 4096U) ? 112U : 180U));
const bool canFastDense = (C32 >= 64U && C32 <= 8192U && K > static_cast<int64_t>(sortProbe));
const int64_t blkGmStart = rBeg * C;
const int64_t blkGmEnd   = rEnd * C;
const uint32_t headCnt   = needSeam ? static_cast<uint32_t>(AlignUpI64(blkGmStart, 8) - blkGmStart) : 0U;
const uint32_t tailCnt   = needSeam ? static_cast<uint32_t>(blkGmEnd - (blkGmEnd & ~7LL)) : 0U;
bool mte3CountsPending = false;
bool nextPrescanned = false;
for (int64_t r = rBeg; r < rEnd; ++r) {
const __gm__ int32_t* tRowR = tGm + r * K;
float rowSum = 0.0f;
if (canFastDense && IsRowDenseProbe(tRowR, K, sortProbe)) {
const bool hasValid = ScanDenseToUbSortOnly(tRowR, K, C32, cAl64, countsFullUb, tTileUb, persistCnt, &persistZeroed,
&mte3CountsPending, false);
if (hasValid) {
rowSum = EvalSortedRow<T>(xGm + r * C, C32, countsFullUb);
}
SyncVToS();
SyncVToMTE3();
} else {
if (mte3CountsPending) {
wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
mte3CountsPending = false;
}
VecDupI32(countsFullUb, 0, cAl64);
SyncVToS();
const UbScanRes scan = ScanTargetsToUbCounts(
tRowR, K, C32, countsFullUb, stackLbl, tTileUb, persistPtr, &persistZeroed);
rowSum = EvalResidentWide<T, true>(
xGm + r * C, C32, 0U, C32, scan, stackLbl, 0U, scan.uniqueCount,
countsFullUb, plusUb, acc0Ub, acc1Ub, t0Ub, t1Ub, t2Ub, t3Ub, workUb);
}
if (fastPack) {
const uint32_t cAl8 = AlignUpU32(C32, 8U);
SyncSToMTE3();
RawStore1D<int32_t>(wsSeamGm + r * static_cast<int64_t>(cAl8), countsFullUb, cAl8 * 4U);
set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
mte3CountsPending = true;
} else if (!needSeam) {
SyncSToMTE3();
RawStore1D<int32_t>(cGm + r * C, countsFullUb, C32 * 4U);
set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
mte3CountsPending = true;
} else {
const bool isFirst = (r == rBeg) && (headCnt > 0U);
const bool isLast  = (r + 1 == rEnd) && (tailCnt > 0U);
if (isFirst) {
for (uint32_t i = 0U; i < headCnt; ++i) seamTmpUb[i] = countsFullUb[i];
}
if (isLast) {
const uint32_t tailOff = C32 - tailCnt;
for (uint32_t i = 0U; i < tailCnt; ++i) seamTmpUb[8U + i] = countsFullUb[tailOff + i];
}
const uint32_t rowStart = isFirst ? headCnt : 0U;
const uint32_t rowEnd   = C32 - (isLast ? tailCnt : 0U);
const uint32_t storeLen = rowEnd - rowStart;
if (rowStart > 0U) {
uint32_t i = 0U;
for (; i + 8U <= storeLen; i += 8U) {
const int32_t v0 = countsFullUb[i + rowStart + 0U];
const int32_t v1 = countsFullUb[i + rowStart + 1U];
const int32_t v2 = countsFullUb[i + rowStart + 2U];
const int32_t v3 = countsFullUb[i + rowStart + 3U];
const int32_t v4 = countsFullUb[i + rowStart + 4U];
const int32_t v5 = countsFullUb[i + rowStart + 5U];
const int32_t v6 = countsFullUb[i + rowStart + 6U];
const int32_t v7 = countsFullUb[i + rowStart + 7U];
countsFullUb[i + 0U] = v0; countsFullUb[i + 1U] = v1;
countsFullUb[i + 2U] = v2; countsFullUb[i + 3U] = v3;
countsFullUb[i + 4U] = v4; countsFullUb[i + 5U] = v5;
countsFullUb[i + 6U] = v6; countsFullUb[i + 7U] = v7;
}
for (; i < storeLen; ++i) countsFullUb[i] = countsFullUb[i + rowStart];
}
SyncSToMTE3();
RawStore1D<int32_t>(cGm + r * C + static_cast<int64_t>(rowStart), countsFullUb, storeLen * 4U);
set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
mte3CountsPending = true;
}
const float loss = rowSum * invC;
if (reduction == 0U) {
yF32RowUb[localIdx++] = loss;
if (localIdx == 1024U) {
SyncSToMTE3();
RawStore1D<float>(wsFloatGm + static_cast<int64_t>(blk) * slotFloats + flushedOff,
yF32RowUb, localIdx * 4U);
SyncMTE3ToS();
flushedOff += static_cast<int64_t>(localIdx);
localIdx = 0U;
}
} else {
KahanAdd(blkSum, blkCorr, loss);
}
}
if (mte3CountsPending) {
wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
mte3CountsPending = false;
}
if (needSeam) {
seamTmpUb[7]  = static_cast<int32_t>(headCnt);
seamTmpUb[15] = static_cast<int32_t>(tailCnt);
SyncSToMTE3();
RawStore1D<int32_t>(wsSeamGm + static_cast<int64_t>(blk) * 16, seamTmpUb, 64U);
}
if (reduction == 0U && localIdx > 0U) {
SyncSToMTE3();
RawStore1D<float>(wsFloatGm + static_cast<int64_t>(blk) * slotFloats + flushedOff,
yF32RowUb, localIdx * 4U);
}
}
template <typename T>
static __attribute__((noinline)) __aicore__ void RunMixSubMode2(
const __gm__ T* xGm, const __gm__ int32_t* tGm, __gm__ T* yGm, __gm__ int32_t* cGm,
GM_ADDR userWs, __gm__ float* wsFloatGm, const __gm__ MultilabelMarginLossTilingData* td,
uint32_t meta0, uint32_t blk, uint32_t C32, uint32_t cAl64, int64_t C, int64_t K)
{
const uint32_t reduction = meta0 & 3U;
const uint32_t blocks = td->blockDim;
const uint32_t N32 = td->rows32;
const uint32_t P = td->paramA;
const uint32_t sliceAl = td->paramB;
const uint32_t row = blk / P;
const uint32_t part = blk % P;
const bool cAligned8 = ((meta0 >> 6) & 1U) != 0U;
const uint32_t cAl8 = AlignUpU32(C32, 8U);
__gm__ int64_t* wsI64Gm = reinterpret_cast<__gm__ int64_t*>(userWs);
const uint32_t lossWsBytes2 = AlignUpU32(blocks * 32U, 32U);
const uint32_t phaseSlots2 = blocks + 1U;
__gm__ uint32_t* wsSyncBase2 = reinterpret_cast<__gm__ uint32_t*>(userWs + lossWsBytes2);
__gm__ uint32_t* wsSyncP1 = wsSyncBase2;
__gm__ uint32_t* wsSyncP2 = wsSyncBase2 + phaseSlots2 * 8U;
__gm__ uint32_t* wsSyncP3 = wsSyncBase2 + 2U * phaseSlots2 * 8U;
const uint32_t syncWsBytes2 = 3U * phaseSlots2 * 32U;
__gm__ int32_t* cWorkGm = cAligned8
? cGm
: reinterpret_cast<__gm__ int32_t*>(userWs + lossWsBytes2 + syncWsBytes2);
__gm__ int32_t* cRowWorkGm = cWorkGm + static_cast<int64_t>(row) * static_cast<int64_t>(cAl8);
const __gm__ T* xRowGm = xGm + static_cast<int64_t>(row) * C;
const __gm__ int32_t* tRowGm = tGm + static_cast<int64_t>(row) * K;
const uint64_t tokLo = td->pad2;
const uint64_t tokHi = td->pad3;
__ubuf__ int32_t* countsUb = UbPtr<int32_t>(0U);
__ubuf__ float*   plusUb   = UbPtr<float>(32768U);
__ubuf__ float*   acc0Ub   = UbPtr<float>(65536U);
__ubuf__ float*   acc1Ub   = UbPtr<float>(98304U);
__ubuf__ float*   t0Ub     = UbPtr<float>(131072U);
__ubuf__ float*   t1Ub     = UbPtr<float>(139264U);
__ubuf__ float*   t2Ub     = UbPtr<float>(147456U);
__ubuf__ float*   t3Ub     = UbPtr<float>(155648U);
__ubuf__ int32_t* tTileUb  = UbPtr<int32_t>(163840U);
__ubuf__ float*   workUb   = UbPtr<float>(172032U);
__ubuf__ int64_t* wsI64Ub  = UbPtr<int64_t>(172288U);
const uint32_t cStart = part * sliceAl;
const uint32_t cEnd = (cStart < cAl8) ? MinU32(cAl8, cStart + sliceAl) : cStart;
if (cStart < cEnd) {
const uint32_t zLen = cEnd - cStart;
VecDupI32(countsUb, 0, AlignUpU32(zLen, 64U));
SyncVToMTE3();
RawStore1D<int32_t>(cRowWorkGm + cStart, countsUb, zLen * 4U);
}
const int64_t kBeg = (K * static_cast<int64_t>(part)) / static_cast<int64_t>(P);
const int64_t kEnd = (K * static_cast<int64_t>(part + 1U)) / static_cast<int64_t>(P);
const int64_t foundNeg = FindFirstNegL1D(tRowGm, kBeg, kEnd);
const int64_t localNeg = (foundNeg < kEnd) ? foundNeg : K;
wsI64Ub[0] = localNeg;
SyncSToMTE3();
RawStore1D<int64_t>(wsI64Gm + blk * 4U, wsI64Ub, 32U);
SoftBarrierPhase(wsSyncP1, UbPtr<uint32_t>(0U), blk, blocks, tokLo ^ 0x11111111ULL, tokHi);
RawLoad1D<int64_t>(wsI64Ub, wsI64Gm + static_cast<int64_t>(row * P) * 4, P * 32U);
SyncMTE2ToS();
int64_t prefixEnd = K;
for (uint32_t b = 0U; b < P; ++b) {
const int64_t v = wsI64Ub[b * 4U];
if (v < prefixEnd) prefixEnd = v;
}
if (N32 == 1U && prefixEnd == 0) {
if (SoftFanInCore0(wsSyncP3, wsSyncBase2, 3U * phaseSlots2,
UbPtr<uint32_t>(163840U), blk, blocks, tokLo ^ 0x33333333ULL, tokHi)) {
if (!cAligned8) {
VecDupI32(countsUb, 0, cAl64);
SyncVToMTE3();
RawStore1D<int32_t>(cGm, countsUb, C32 * 4U);
}
__ubuf__ T* yOutUb = reinterpret_cast<__ubuf__ T*>(t0Ub);
StoreScalarYUb<T>(yOutUb, 0U, 0.0f);
SyncSToMTE3();
RawStore1D<T>(yGm, yOutUb, static_cast<uint32_t>(sizeof(T)));
pipe_barrier(PIPE_ALL);
}
return;
}
const int64_t pBeg = (prefixEnd * static_cast<int64_t>(part)) / static_cast<int64_t>(P);
const int64_t pEnd = (prefixEnd * static_cast<int64_t>(part + 1U)) / static_cast<int64_t>(P);
const bool useSortMode = (N32 > 1U) || ((C32 <= 8192U) && (prefixEnd > static_cast<int64_t>(P) * 32LL || (C32 <= 256U && prefixEnd >= 256)));
if (useSortMode) {
if (pBeg < pEnd) {
const int64_t mySpan = pEnd - pBeg;
VecDupI32(countsUb, 0, cAl64);
SyncVToS();
if (mySpan <= static_cast<int64_t>(cAl64 >> 2)) {
const __gm__ int32_t* tBase = tRowGm + pBeg;
const uint32_t cLen = static_cast<uint32_t>(mySpan);
PreloadGmBounded(tBase, MinU32(cLen * 4U, 256U));
uint32_t localValid = 0U;
for (uint32_t p = 0U; p < cLen; ++p) {
if (((p & 15U) == 0U) && (p + 64U < cLen)) PreloadGmPtr(tBase + p + 64U);
const uint32_t u = static_cast<uint32_t>(tBase[p]);
if (u < C32) {
countsUb[u] += 1;
++localValid;
}
}
if (localValid > 0U) {
SyncSToMTE3();
set_atomic_s32();
set_atomic_add();
copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(cRowWorkGm),
reinterpret_cast<__ubuf__ void*>(countsUb),
0, 1, static_cast<uint16_t>((cAl8 * 4U) >> 5), 0, 0);
pipe_barrier(PIPE_MTE3);
set_atomic_none();
}
} else {
alignas(8) uint16_t localCnt[8193];
ZeroU16Fast(localCnt, cAl64);
localCnt[C32] = 0U;
__ubuf__ int16_t* cnt16Ub  = UbPtr<int16_t>(32768U);
__ubuf__ float*   cntF32Ub = UbPtr<float>(65536U);
__ubuf__ int32_t* cntAddUb = UbPtr<int32_t>(98304U);
__ubuf__ uint64_t* dst64   = reinterpret_cast<__ubuf__ uint64_t*>(cnt16Ub);
uint64_t* src64            = reinterpret_cast<uint64_t*>(localCnt);
const uint32_t nQ = cAl64 >> 2;
const uint8_t allReps = static_cast<uint8_t>(cAl64 >> 6);
for (int64_t base = pBeg; base < pEnd; base += 28000) {
const uint32_t cLen = static_cast<uint32_t>(MinI64(28000, pEnd - base));
const __gm__ int32_t* tBase = tRowGm + base;
PreloadGmBounded(tBase, MinU32(cLen * 4U, 256U));
uint32_t p = 0U;
if ((reinterpret_cast<uint64_t>(tBase) & 7ULL) == 0ULL) {
const __gm__ uint64_t* t64 = reinterpret_cast<const __gm__ uint64_t*>(tBase);
const uint32_t nPairs = cLen >> 1;
uint32_t q = 0U;
for (; q + 4U <= nPairs; q += 4U) {
if (((q & 7U) == 0U) && (q + 32U < nPairs)) PreloadGmPtr(t64 + q + 32U);
const uint64_t v0 = t64[q + 0U];
const uint64_t v1 = t64[q + 1U];
const uint64_t v2 = t64[q + 2U];
const uint64_t v3 = t64[q + 3U];
const uint32_t u0 = static_cast<uint32_t>(v0);
const uint32_t u1 = static_cast<uint32_t>(v0 >> 32);
const uint32_t u2 = static_cast<uint32_t>(v1);
const uint32_t u3 = static_cast<uint32_t>(v1 >> 32);
const uint32_t u4 = static_cast<uint32_t>(v2);
const uint32_t u5 = static_cast<uint32_t>(v2 >> 32);
const uint32_t u6 = static_cast<uint32_t>(v3);
const uint32_t u7 = static_cast<uint32_t>(v3 >> 32);
++localCnt[(u0 < C32) ? u0 : C32];
++localCnt[(u1 < C32) ? u1 : C32];
++localCnt[(u2 < C32) ? u2 : C32];
++localCnt[(u3 < C32) ? u3 : C32];
++localCnt[(u4 < C32) ? u4 : C32];
++localCnt[(u5 < C32) ? u5 : C32];
++localCnt[(u6 < C32) ? u6 : C32];
++localCnt[(u7 < C32) ? u7 : C32];
}
p = q << 1;
}
for (; p < cLen; ++p) {
const uint32_t u = static_cast<uint32_t>(tBase[p]);
if (u < C32) ++localCnt[u];
}
localCnt[C32] = 0U;
uint32_t q = 0U;
for (; q + 4U <= nQ; q += 4U) {
const uint64_t v0 = src64[q + 0U]; src64[q + 0U] = 0ULL;
const uint64_t v1 = src64[q + 1U]; src64[q + 1U] = 0ULL;
const uint64_t v2 = src64[q + 2U]; src64[q + 2U] = 0ULL;
const uint64_t v3 = src64[q + 3U]; src64[q + 3U] = 0ULL;
dst64[q + 0U] = v0; dst64[q + 1U] = v1; dst64[q + 2U] = v2; dst64[q + 3U] = v3;
}
for (; q < nQ; ++q) { dst64[q] = src64[q]; src64[q] = 0ULL; }
SyncSToV();
set_mask_norm();
set_vector_mask(0, ~uint64_t(0));
vconv_s162f32(cntF32Ub, cnt16Ub, allReps, 1, 1, 8, 4);
pipe_barrier(PIPE_V);
if (base == pBeg && mySpan <= 28000) {
vconv_f322s32r(countsUb, cntF32Ub, allReps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
} else {
vconv_f322s32r(cntAddUb, cntF32Ub, allReps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vadd(countsUb, countsUb, cntAddUb, allReps, 1, 1, 1, 8, 8, 8);
SyncVToS();
}
}
SyncVToMTE3();
SyncSToMTE3();
set_atomic_s32();
set_atomic_add();
copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(cRowWorkGm),
reinterpret_cast<__ubuf__ void*>(countsUb),
0, 1, static_cast<uint16_t>((cAl8 * 4U) >> 5), 0, 0);
pipe_barrier(PIPE_MTE3);
set_atomic_none();
}
}
SoftBarrierPhase(wsSyncP2, UbPtr<uint32_t>(163840U), blk, blocks, tokLo ^ 0x22222222ULL, tokHi);
if (part == 0U) {
float rLoss = 0.0f;
if (prefixEnd > 0) {
if (C32 < cAl64) {
VecDupI32(countsUb, 0, cAl64);
SyncVToMTE2();
}
RawLoad1D<int32_t>(countsUb, cRowWorkGm, C32 * 4U);
if (N32 == 1U && !cAligned8) {
set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
RawStore1D<int32_t>(cGm, countsUb, C32 * 4U);
SyncMTE3ToV();
} else {
SyncMTE2ToV();
}
const float rowSum = EvalSortedRow<T>(xRowGm, C32, countsUb);
rLoss = rowSum * td->invC;
}
if (N32 == 1U) {
__ubuf__ T* yOutUb = reinterpret_cast<__ubuf__ T*>(t0Ub);
StoreScalarYUb<T>(yOutUb, 0U, rLoss);
SyncSToMTE3();
RawStore1D<T>(yGm, yOutUb, static_cast<uint32_t>(sizeof(T)));
} else {
__ubuf__ float* rLossUb = UbPtr<float>(180224U);
rLossUb[0] = rLoss;
SyncSToMTE3();
RawStore1D<float>(wsFloatGm + row * 8U, rLossUb, 32U);
}
}
if (SoftFanInCore0(wsSyncP3, wsSyncBase2, 3U * phaseSlots2,
UbPtr<uint32_t>(163840U), blk, blocks, tokLo ^ 0x33333333ULL, tokHi)) {
if (N32 > 1U) {
if (!cAligned8) {
__ubuf__ int32_t* packUb = UbPtr<int32_t>(98304U);
RawLoad1D<int32_t>(packUb, cWorkGm, N32 * cAl8 * 4U);
set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
RawStore2D<int32_t>(cGm, packUb, static_cast<uint16_t>(N32), C32 * 4U, 0U);
}
__ubuf__ float* wsReadUb = UbPtr<float>(0U);
__ubuf__ T* yOutUb = UbPtr<T>(8192U);
RawLoad1D<float>(wsReadUb, wsFloatGm, N32 * 32U);
SyncMTE2ToS();
float totalSum = 0.0f, totalCorr = 0.0f;
for (uint32_t r = 0U; r < N32; ++r) {
const float rl = wsReadUb[r * 8U];
if (reduction == 0U) StoreScalarYUb<T>(yOutUb, r, rl);
else KahanAdd(totalSum, totalCorr, rl);
}
if (reduction != 0U) {
if (reduction == 1U) totalSum *= td->invN;
StoreScalarYUb<T>(yOutUb, 0U, totalSum);
}
const uint32_t yBytes = (reduction == 0U ? N32 : 1U) * static_cast<uint32_t>(sizeof(T));
SyncSToMTE3();
RawStore1D<T>(yGm, yOutUb, yBytes);
}
}
pipe_barrier(PIPE_ALL);
return;
}
VecDupI32(countsUb, 0, cAl64);
if constexpr (std::is_same<T, float>::value) {
if (C32 < cAl64) VecDupF32(plusUb, 0.0f, cAl64);
SyncVToMTE2();
RawLoad1D<float>(plusUb, xGm, C32 * 4U);
SyncMTE2ToV();
} else {
if (C32 < cAl64) {
VecDupI32(reinterpret_cast<__ubuf__ int32_t*>(acc0Ub), 0, AlignUpU32(cAl64 >> 1, 64U));
}
SyncVToMTE2();
RawLoad1D<T>(reinterpret_cast<__ubuf__ T*>(acc0Ub), xGm, C32 * 2U);
SyncMTE2ToV();
VecConvToF32<T>(plusUb, reinterpret_cast<__ubuf__ T*>(acc0Ub), cAl64);
pipe_barrier(PIPE_V);
}
VecDupF32(acc0Ub, 0.0f, cAl64);
VecDupF32(acc1Ub, 0.0f, cAl64);
SyncVToS();
float sBuf[MML_TGT_BATCH];
float wBuf[MML_TGT_BATCH];
uint32_t localValid = 0U;
uint32_t cachedScores = 0U;
bool scoresInStack = true;
for (int64_t p = pBeg; p < pEnd; p += MML_TGT_TILE) {
const uint32_t sz = static_cast<uint32_t>(MinI64(MML_TGT_TILE, pEnd - p));
RawLoad1D<int32_t>(tTileUb, tGm + p, sz * 4U);
SyncMTE2ToS();
for (uint32_t i = 0U; i < sz; ++i) {
const uint32_t uLbl = static_cast<uint32_t>(tTileUb[i]);
if (uLbl < C32) {
countsUb[uLbl] += 1;
++localValid;
if (cachedScores < MML_TGT_BATCH) {
sBuf[cachedScores++] = -plusUb[uLbl];
} else {
scoresInStack = false;
}
}
}
SyncSToMTE2();
}
if (localValid > 0U) {
SyncSToMTE3();
set_atomic_s32();
set_atomic_add();
copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(cWorkGm),
reinterpret_cast<__ubuf__ void*>(countsUb),
0, 1, static_cast<uint16_t>((cAl8 * 4U) >> 5), 0, 0);
pipe_barrier(PIPE_MTE3);
set_atomic_none();
}
if (localValid > 0U) {
SyncSToV();
VecAddsF32(plusUb, plusUb, 1.0f, cAl64);
pipe_barrier(PIPE_V);
if (scoresInStack) {
for (uint32_t s = 0U; s < C32; s += MML_STRIPE_CAP) {
const uint32_t lenAl = AlignUpU32(MinU32(MML_STRIPE_CAP, C32 - s), 64U);
VecAccumulate4WayStack<true>(plusUb + s, acc0Ub + s, acc1Ub + s,
t0Ub, t1Ub, t2Ub, t3Ub,
sBuf, wBuf, cachedScores, lenAl);
}
} else {
for (int64_t p = pBeg; p < pEnd; p += MML_TGT_TILE) {
const uint32_t sz = static_cast<uint32_t>(MinI64(MML_TGT_TILE, pEnd - p));
RawLoad1D<int32_t>(tTileUb, tGm + p, sz * 4U);
SyncMTE2ToS();
uint32_t chunkN = 0U;
for (uint32_t i = 0U; i < sz; ++i) {
const uint32_t uLbl = static_cast<uint32_t>(tTileUb[i]);
if (uLbl < C32) {
sBuf[chunkN++] = -LoadScalarX<T>(xGm, static_cast<int64_t>(uLbl));
if (chunkN == MML_TGT_BATCH) {
for (uint32_t s = 0U; s < C32; s += MML_STRIPE_CAP) {
const uint32_t lenAl = AlignUpU32(MinU32(MML_STRIPE_CAP, C32 - s), 64U);
VecAccumulate4WayStack<true>(plusUb + s, acc0Ub + s, acc1Ub + s,
t0Ub, t1Ub, t2Ub, t3Ub,
sBuf, wBuf, chunkN, lenAl);
}
chunkN = 0U;
}
}
}
if (chunkN > 0U) {
for (uint32_t s = 0U; s < C32; s += MML_STRIPE_CAP) {
const uint32_t lenAl = AlignUpU32(MinU32(MML_STRIPE_CAP, C32 - s), 64U);
VecAccumulate4WayStack<true>(plusUb + s, acc0Ub + s, acc1Ub + s,
t0Ub, t1Ub, t2Ub, t3Ub,
sBuf, wBuf, chunkN, lenAl);
}
}
SyncSToMTE2();
}
}
}
SoftBarrierPhase(wsSyncP2, UbPtr<uint32_t>(0U), blk, P, tokLo ^ 0x22222222ULL, tokHi);
float partialSum = 0.0f;
float partialCorr = 0.0f;
const bool needCopyC = (!cAligned8 && blk == 0U);
if (localValid > 0U || needCopyC) {
RawLoad1D<int32_t>(countsUb, cWorkGm, C32 * 4U);
if (needCopyC) {
set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
RawStore1D<int32_t>(cGm, countsUb, C32 * 4U);
}
if (localValid > 0U) {
SyncMTE2ToV();
for (uint32_t s = 0U; s < C32; s += MML_STRIPE_CAP) {
const uint32_t len = MinU32(MML_STRIPE_CAP, C32 - s);
const uint32_t lenAl = AlignUpU32(len, 64U);
VecBuildMaskAndMulAcc(acc0Ub + s, acc1Ub + s, t2Ub, countsUb + s, len, lenAl);
const float stSum = VecReduceSumStripe(workUb, acc0Ub + s, lenAl);
KahanAdd(partialSum, partialCorr, stSum);
}
}
}
workUb[0] = partialSum;
SyncSToMTE3();
RawStore1D<float>(wsFloatGm + blk * 8U, workUb, 32U);
if (SoftFanInCore0(wsSyncP3, wsSyncBase2, 3U * phaseSlots2,
UbPtr<uint32_t>(163840U), blk, P, tokLo ^ 0x33333333ULL, tokHi)) {
__ubuf__ float* wsF32Ub = reinterpret_cast<__ubuf__ float*>(wsI64Ub);
RawLoad1D<float>(wsF32Ub, wsFloatGm, P * 32U);
SyncMTE2ToS();
float totalSum = 0.0f, totalCorr = 0.0f;
for (uint32_t b = 0U; b < P; ++b) KahanAdd(totalSum, totalCorr, wsF32Ub[b * 8U]);
const float loss = totalSum / static_cast<float>(static_cast<int32_t>(C));
__ubuf__ T* yOutUb = reinterpret_cast<__ubuf__ T*>(t0Ub);
StoreScalarYUb<T>(yOutUb, 0U, loss);
SyncSToMTE3();
RawStore1D<T>(yGm, yOutUb, static_cast<uint32_t>(sizeof(T)));
pipe_barrier(PIPE_ALL);
}
}
template <typename T>
static __attribute__((noinline)) __aicore__ void RunMixSubMode1(
const __gm__ T* xGm, const __gm__ int32_t* tGm, __gm__ T* yGm, __gm__ int32_t* cGm,
GM_ADDR userWs, __gm__ float* wsFloatGm, const __gm__ MultilabelMarginLossTilingData* td,
uint32_t reduction, bool needSeam, uint32_t blocks, uint32_t blk,
int64_t N, int64_t C, int64_t K, uint32_t C32, uint32_t cAl64)
{
const uint32_t P = td->paramA;
const uint32_t sliceAl = td->paramB;
const uint32_t row = blk / P;
const uint32_t part = blk % P;
const uint32_t cStart = part * sliceAl;
const uint32_t cEnd = (cStart < C32) ? MinU32(C32, cStart + sliceAl) : cStart;
const uint32_t lossWsBytes = AlignUpU32(blocks * 32U, 32U);
__gm__ int32_t* wsSeamGm = reinterpret_cast<__gm__ int32_t*>(userWs + lossWsBytes);
__ubuf__ int32_t* countsFullUb = UbPtr<int32_t>(0U);
__ubuf__ float*   plusUb       = UbPtr<float>(65536U);
__ubuf__ float*   acc0Ub       = UbPtr<float>(73728U);
__ubuf__ float*   acc1Ub       = UbPtr<float>(81920U);
__ubuf__ float*   t0Ub         = UbPtr<float>(90112U);
__ubuf__ float*   t1Ub         = UbPtr<float>(98304U);
__ubuf__ float*   t2Ub         = UbPtr<float>(106496U);
__ubuf__ float*   t3Ub         = UbPtr<float>(114688U);
__ubuf__ int32_t* tTileUb      = UbPtr<int32_t>(122880U);
__ubuf__ float*   workUb       = UbPtr<float>(139264U);
__ubuf__ int32_t* seamTmpUb    = UbPtr<int32_t>(139520U);
uint16_t stackLbl[MML_TGT_BATCH];
const __gm__ int32_t* tRow2d = tGm + static_cast<int64_t>(row) * K;
const uint32_t sortProbe1 = (C32 <= 4096U) ? 112U : 180U;
float partialSum = 0.0f;
bool fullRowStored = false;
if (C32 <= 8192U && IsRowDenseProbe(tRow2d, K, sortProbe1)) {
if (!needSeam) {
if (part == 0U) {
alignas(8) uint16_t localCnt1[8193];
bool z1 = false;
const bool hv1 = ScanDenseToUbSortOnly(tRow2d, K, C32, cAl64, countsFullUb, tTileUb, localCnt1, &z1);
if (hv1) {
partialSum = EvalSortedRow<T>(xGm + static_cast<int64_t>(row) * C, C32, countsFullUb);
}
SyncVToMTE3();
RawStore1D<int32_t>(cGm + static_cast<int64_t>(row) * C, countsFullUb, C32 * 4U);
}
fullRowStored = true;
} else {
const bool hv1 = ScanDenseToUbSortOnly(tRow2d, K, C32, cAl64, countsFullUb, tTileUb, nullptr, nullptr);
if (part == 0U && hv1) {
partialSum = EvalSortedRow<T>(xGm + static_cast<int64_t>(row) * C, C32, countsFullUb);
}
SyncVToS();
SyncVToMTE3();
}
} else {
VecDupI32(countsFullUb, 0, cAl64);
SyncVToS();
const uint32_t denseProbe2d = (C32 >= 1024U) ? ((C32 >> 1) - 1U) : 0U;
const UbScanRes scan = (C32 >= 1024U && C32 <= 8192U && K <= 65535 &&
IsRowDenseProbe(tRow2d, K, denseProbe2d))
? ScanTargetsDenseSingleRow(tRow2d, K, C32, countsFullUb, stackLbl, tTileUb)
: ScanTargetsToUbCounts(tRow2d, K, C32, countsFullUb, stackLbl, tTileUb);
if (scan.validCount > 0U && scan.uniqueCount < C32) {
const bool useClassSplit = (!scan.overflow) && (scan.uniqueCount <= 96U) && (C32 >= 1024U);
if (useClassSplit) {
partialSum = EvalResidentWide<T>(
xGm + static_cast<int64_t>(row) * C, C32, cStart, cEnd,
scan, stackLbl, 0U, scan.uniqueCount,
countsFullUb, plusUb, acc0Ub, acc1Ub, t0Ub, t1Ub, t2Ub, t3Ub, workUb);
} else if (scan.overflow && C32 <= 8192U && scan.uniqueCount > 128U * P) {
if (part == 0U) {
partialSum = EvalSortedRow<T>(xGm + static_cast<int64_t>(row) * C, C32, countsFullUb);
}
} else {
const uint32_t U = scan.uniqueCount;
const uint32_t tStart = (U * part) / P;
const uint32_t tEnd = (U * (part + 1U)) / P;
partialSum = EvalResidentWide<T>(
xGm + static_cast<int64_t>(row) * C, C32, 0U, C32,
scan, stackLbl, tStart, tEnd,
countsFullUb, plusUb, acc0Ub, acc1Ub, t0Ub, t1Ub, t2Ub, t3Ub, workUb);
}
}
}
if (!fullRowStored) {
if (!needSeam) {
const uint32_t sliceCnt = (cStart < cEnd) ? (cEnd - cStart) : 0U;
StoreCountsSeamSafe(
cGm, countsFullUb + cStart,
static_cast<int64_t>(row) * C + static_cast<int64_t>(cStart),
sliceCnt, false, wsSeamGm + blk * 16U, seamTmpUb, 0U);
} else {
const int64_t rowGmStart = static_cast<int64_t>(row) * C;
const int64_t rowGmEnd = rowGmStart + C;
const int64_t gStart = (part == 0U)
? rowGmStart
: MinI64(rowGmEnd, AlignUpI64(rowGmStart + static_cast<int64_t>(part) * sliceAl, 8));
const int64_t gEnd = (part + 1U == P)
? rowGmEnd
: MinI64(rowGmEnd, AlignUpI64(rowGmStart + static_cast<int64_t>(part + 1U) * sliceAl, 8));
const uint32_t sliceCnt = (gStart < gEnd) ? static_cast<uint32_t>(gEnd - gStart) : 0U;
const uint32_t ubOff = static_cast<uint32_t>(gStart - rowGmStart);
StoreCountsSeamSafe(
cGm, countsFullUb + (ubOff & ~7U),
gStart, sliceCnt, true, wsSeamGm + blk * 16U, seamTmpUb, (ubOff & 7U));
}
}
workUb[0] = partialSum;
SyncSToMTE3();
RawStore1D<float>(wsFloatGm + blk * 8U, workUb, 32U);
const uint32_t seamWsBytes1 = needSeam ? (blocks * 64U) : 0U;
__gm__ uint32_t* wsSync1 = reinterpret_cast<__gm__ uint32_t*>(userWs + lossWsBytes + seamWsBytes1);
if (SoftFanInCore0(wsSync1, wsSync1, blocks, UbPtr<uint32_t>(163840U), blk, blocks, td->pad2, td->pad3)) {
if (needSeam) {
__ubuf__ int32_t* allSeamsUb = UbPtr<int32_t>(0U);
__ubuf__ int32_t* stageUb = UbPtr<int32_t>(8192U);
RawLoad1D<int32_t>(allSeamsUb, wsSeamGm, blocks * 64U);
SyncMTE2ToS();
int64_t starts[64];
int64_t ends[64];
bool allGe8 = true;
for (uint32_t b = 0U; b < blocks; ++b) {
const uint32_t br = b / P;
const uint32_t bp = b % P;
const int64_t rGmS = static_cast<int64_t>(br) * C;
const int64_t rGmE = rGmS + C;
const int64_t gs = (bp == 0U)
? rGmS
: MinI64(rGmE, AlignUpI64(rGmS + static_cast<int64_t>(bp) * sliceAl, 8));
const int64_t ge = (bp + 1U == P)
? rGmE
: MinI64(rGmE, AlignUpI64(rGmS + static_cast<int64_t>(bp + 1U) * sliceAl, 8));
if (gs >= ge) {
starts[b] = 0;
ends[b] = 0;
} else {
if (ge - gs < 8) allGe8 = false;
starts[b] = gs;
ends[b] = ge;
}
}
StitchSeamsBatchCore0(cGm, allSeamsUb, blocks, starts, ends, allGe8, stageUb);
}
__ubuf__ float* wsReadUb = UbPtr<float>(0U);
__ubuf__ T* yOutUb = UbPtr<T>(8192U);
RawLoad1D<float>(wsReadUb, wsFloatGm, blocks * 32U);
SyncMTE2ToS();
const float invC = 1.0f / static_cast<float>(static_cast<int32_t>(C));
float totalSum = 0.0f, totalCorr = 0.0f;
float rSum = 0.0f, rCorr = 0.0f;
uint32_t curR = 0U, curP = 0U;
for (uint32_t b = 0U; b < blocks; ++b) {
KahanAdd(rSum, rCorr, wsReadUb[b * 8U]);
++curP;
if (curP == P) {
const float rLoss = rSum * invC;
if (reduction == 0U) StoreScalarYUb<T>(yOutUb, curR, rLoss);
else KahanAdd(totalSum, totalCorr, rLoss);
rSum = 0.0f;
rCorr = 0.0f;
curP = 0U;
++curR;
}
}
if (reduction != 0U) {
if (reduction == 1U) totalSum /= static_cast<float>(static_cast<int32_t>(N));
StoreScalarYUb<T>(yOutUb, 0U, totalSum);
}
const uint32_t yBytes = (reduction == 0U ? static_cast<uint32_t>(N) : 1U) *
static_cast<uint32_t>(sizeof(T));
SyncSToMTE3();
RawStore1D<T>(yGm, yOutUb, yBytes);
pipe_barrier(PIPE_ALL);
}
}
template <typename T>
static __attribute__((noinline)) __aicore__ void FlushMixYNoneCore0(
__gm__ T* yGm, const __gm__ float* wsFloatGm,
uint32_t blocks, int64_t rowsPerBlk, int64_t slotFloats, int64_t N)
{
__ubuf__ float* wsReadUb = UbPtr<float>(0U);
__ubuf__ T* yOutUb = UbPtr<T>(65536U);
const int64_t totalWsFloats = static_cast<int64_t>(blocks) * slotFloats;
const int64_t totalWsBytes = totalWsFloats * 4;
constexpr int64_t alignElemsY = (sizeof(T) == 4) ? 8 : 16;
if (totalWsBytes <= 65536) {
RawLoad1D<float>(wsReadUb, wsFloatGm, static_cast<uint32_t>(totalWsBytes));
if (rowsPerBlk >= alignElemsY) {
__ubuf__ T* srcYUb = nullptr;
if constexpr (std::is_same<T, float>::value) {
srcYUb = wsReadUb;
set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
} else {
SyncMTE2ToV();
const uint32_t convAl = AlignUpU32(static_cast<uint32_t>(totalWsFloats), 64U);
set_mask_norm();
set_vector_mask(0, ~uint64_t(0));
uint32_t off = 0U;
uint32_t reps = convAl >> 6;
while (reps > 0U) {
const uint32_t r = reps > 255U ? 255U : reps;
if constexpr (std::is_same<T, half>::value) {
vconv_f322f16(yOutUb + off, wsReadUb + off, static_cast<uint8_t>(r), 1, 1, 4, 8);
} else {
vconv_f322bf16r(yOutUb + off, wsReadUb + off, static_cast<uint8_t>(r), 1, 1, 4, 8);
}
off += r << 6;
reps -= r;
}
SyncVToMTE3();
srcYUb = yOutUb;
}
for (uint32_t b = 0U; b < blocks; b += 2U) {
const int64_t brBeg = static_cast<int64_t>(b) * rowsPerBlk;
const int64_t brEnd = MinI64(N, brBeg + rowsPerBlk);
if (brBeg >= brEnd) break;
const uint32_t cnt = static_cast<uint32_t>(brEnd - brBeg);
RawStore1D<T>(yGm + brBeg, srcYUb + b * static_cast<uint32_t>(slotFloats),
cnt * static_cast<uint32_t>(sizeof(T)));
}
pipe_barrier(PIPE_MTE3);
for (uint32_t b = 1U; b < blocks; b += 2U) {
const int64_t brBeg = static_cast<int64_t>(b) * rowsPerBlk;
const int64_t brEnd = MinI64(N, brBeg + rowsPerBlk);
if (brBeg >= brEnd) break;
const uint32_t cnt = static_cast<uint32_t>(brEnd - brBeg);
RawStore1D<T>(yGm + brBeg, srcYUb + b * static_cast<uint32_t>(slotFloats),
cnt * static_cast<uint32_t>(sizeof(T)));
}
} else {
SyncMTE2ToS();
for (uint32_t b = 0U; b < blocks; ++b) {
const int64_t brBeg = static_cast<int64_t>(b) * rowsPerBlk;
const int64_t brEnd = MinI64(N, brBeg + rowsPerBlk);
if (brBeg >= brEnd) continue;
const uint32_t cnt = static_cast<uint32_t>(brEnd - brBeg);
const uint32_t baseSlot = b * static_cast<uint32_t>(slotFloats);
for (uint32_t i = 0U; i < cnt; ++i) {
StoreScalarYUb<T>(yOutUb, static_cast<uint32_t>(brBeg) + i, wsReadUb[baseSlot + i]);
}
}
SyncSToMTE3();
RawStore1D<T>(yGm, yOutUb, static_cast<uint32_t>(N) * static_cast<uint32_t>(sizeof(T)));
}
} else {
for (uint32_t b = 0U; b < blocks; ++b) {
const int64_t brBeg = static_cast<int64_t>(b) * rowsPerBlk;
const int64_t brEnd = MinI64(N, brBeg + rowsPerBlk);
if (brBeg >= brEnd) continue;
const int64_t cnt = brEnd - brBeg;
for (int64_t off = 0; off < cnt; off += 4096) {
const uint32_t cur = static_cast<uint32_t>(MinI64(4096, cnt - off));
RawLoad1D<float>(wsReadUb, wsFloatGm + static_cast<int64_t>(b) * slotFloats + off, cur * 4U);
if constexpr (std::is_same<T, float>::value) {
set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
RawStore1D<float>(yGm + brBeg + off, wsReadUb, cur * 4U);
set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
} else {
SyncMTE2ToV();
const uint8_t reps = static_cast<uint8_t>(AlignUpU32(cur, 64U) >> 6);
set_mask_norm();
set_vector_mask(0, ~uint64_t(0));
if constexpr (std::is_same<T, half>::value) {
vconv_f322f16(yOutUb, wsReadUb, reps, 1, 1, 4, 8);
} else {
vconv_f322bf16r(yOutUb, wsReadUb, reps, 1, 1, 4, 8);
}
SyncVToMTE3();
RawStore1D<T>(yGm + brBeg + off, yOutUb, cur * 2U);
SyncMTE3ToV();
SyncVToMTE2();
}
}
}
}
}
template <typename T>
__aicore__ inline void RunMixReduce(
GM_ADDR xAddr, GM_ADDR tAddr, GM_ADDR yAddr, GM_ADDR cAddr, GM_ADDR workspace,
const __gm__ MultilabelMarginLossTilingData* td)
{
const uint32_t meta0 = td->meta0;
const uint32_t reduction = meta0 & 3U;
const uint32_t subMode = (meta0 >> 2) & 0xFU;
const bool needSeam = ((meta0 >> 7) & 1U) != 0U;
const uint32_t blocks = td->blockDim;
const uint32_t blk = static_cast<uint32_t>(GetBlockIdx());
const uint32_t r32 = td->rows32;
const uint32_t C32 = td->classes32;
const uint32_t k32 = td->targetW32;
const int64_t N = (r32 != 0U) ? static_cast<int64_t>(r32) : td->rows64;
const int64_t C = static_cast<int64_t>(C32);
const int64_t K = (k32 != 0U) ? static_cast<int64_t>(k32) : td->targetW64;
const uint32_t cAl64 = AlignUpU32(C32, 64U);
const __gm__ T* xGm = reinterpret_cast<const __gm__ T*>(xAddr);
const __gm__ int32_t* tGm = reinterpret_cast<const __gm__ int32_t*>(tAddr);
__gm__ T* yGm = reinterpret_cast<__gm__ T*>(yAddr);
__gm__ int32_t* cGm = reinterpret_cast<__gm__ int32_t*>(cAddr);
GM_ADDR userWs = GetUserWorkspace(workspace);
__gm__ float* wsFloatGm = reinterpret_cast<__gm__ float*>(userWs);
if (subMode == 2U) {
RunMixSubMode2<T>(xGm, tGm, yGm, cGm, userWs, wsFloatGm, td, meta0, blk, C32, cAl64, C, K);
return;
}
if (subMode == 1U) {
RunMixSubMode1<T>(xGm, tGm, yGm, cGm, userWs, wsFloatGm, td,
reduction, needSeam, blocks, blk, N, C, K, C32, cAl64);
return;
}
const bool fastPack = ((meta0 >> 8) & 1U) != 0U;
const uint32_t cAl8 = AlignUpU32(C32, 8U);
const uint32_t rowBatchB = td->paramA;
const int64_t rowsPerBlk = static_cast<int64_t>(td->paramB);
const int64_t rBeg = static_cast<int64_t>(blk) * rowsPerBlk;
const int64_t rEnd = MinI64(N, rBeg + rowsPerBlk);
const int64_t slotFloats = (reduction == 0U) ? AlignUpI64(rowsPerBlk, 16) : 8;
const int64_t lossWsBytes = AlignUpI64(static_cast<int64_t>(blocks) * slotFloats * 4, 32);
__gm__ int32_t* wsSeamGm = reinterpret_cast<__gm__ int32_t*>(userWs + lossWsBytes);
float blkSum = 0.0f, blkCorr = 0.0f;
if (rBeg < rEnd) {
if (C32 == 1U && K <= 64 && !needSeam && !fastPack && reduction != 0U && rowBatchB >= 1U) {
ProcessRowsNarrowC4<T, false>(
xGm, tGm, cGm, yGm, rBeg, rEnd, rowBatchB, C32, static_cast<uint32_t>(K),
td->invC, &blkSum, &blkCorr);
} else if (C32 >= 2U && C32 <= 8U && K <= 8 && !needSeam && !fastPack) {
ProcessBatchC8PipeV<T, false>(
xGm, tGm, cGm, nullptr, wsFloatGm + static_cast<int64_t>(blk) * slotFloats,
rBeg, rEnd, C32, static_cast<uint32_t>(K), reduction, td->invC,
&blkSum, &blkCorr);
} else if (C32 >= 2U && C32 <= 16U && K <= 16 && !needSeam && !fastPack) {
ProcessBatchSmallCPipeV<T, false, 16U>(
xGm, tGm, cGm, nullptr, wsFloatGm + static_cast<int64_t>(blk) * slotFloats,
rBeg, rEnd, C32, static_cast<uint32_t>(K), reduction, td->invC,
&blkSum, &blkCorr);
} else if (C32 >= 2U && C32 <= 32U && K <= 32 && !needSeam && !fastPack) {
ProcessBatchSmallCPipeV<T, false, 32U>(
xGm, tGm, cGm, nullptr, wsFloatGm + static_cast<int64_t>(blk) * slotFloats,
rBeg, rEnd, C32, static_cast<uint32_t>(K), reduction, td->invC,
&blkSum, &blkCorr);
} else if (C32 >= 2U && C32 <= 64U && K >= 30 && K <= 64 && !needSeam && !fastPack &&
(rEnd - rBeg) >= 16 &&
(tGm[rBeg * K + 27] >= 0 || tGm[((rBeg + rEnd) >> 1) * K + 27] >= 0)) {
RunBatchC64SortedPipeV<T, false>(
xGm, tGm, cGm, nullptr, wsFloatGm + static_cast<int64_t>(blk) * slotFloats,
rBeg, rEnd, C32, static_cast<uint32_t>(K), reduction, td->invC,
&blkSum, &blkCorr);
} else if (C32 >= 2U && C32 <= 64U && K <= 64 && !needSeam) {
__gm__ int32_t* cBatchDst = fastPack ? wsSeamGm : cGm;
const uint32_t cBatchStride = fastPack ? cAl8 : 0U;
ProcessBatchC64PipeV<T, false>(
xGm, tGm, cBatchDst, nullptr, wsFloatGm + static_cast<int64_t>(blk) * slotFloats,
rBeg, rEnd, C32, static_cast<uint32_t>(K), reduction, td->invC,
&blkSum, &blkCorr, cBatchStride);
} else if (C32 <= 1024U && rowBatchB >= 1U) {
const uint32_t rowStride = AlignUpU32(C32, 64U);
__ubuf__ float* yF32BatchUb = UbPtr<float>(114688U);
__ubuf__ int32_t* shiftRowUb = UbPtr<int32_t>(172032U);
__ubuf__ int32_t* seamTmpUb  = UbPtr<int32_t>(176128U);
__gm__ int32_t* cBatchDst = fastPack ? wsSeamGm : cGm;
const uint32_t cBatchStride = fastPack ? cAl8 : 0U;
int64_t localOff = 0;
for (int64_t r0 = rBeg; r0 < rEnd; r0 += static_cast<int64_t>(rowBatchB)) {
const uint32_t curB = static_cast<uint32_t>(MinI64(static_cast<int64_t>(rowBatchB), rEnd - r0));
ProcessRowBatchFast<T, true, true>(
xGm, tGm, cBatchDst, r0, curB, C32, K, rowStride, td->invC,
false, nullptr, (reduction == 0U ? yF32BatchUb : nullptr),
blkSum, blkCorr, (reduction != 0U), cBatchStride,
needSeam, rBeg, rEnd, shiftRowUb, seamTmpUb);
if (reduction == 0U) {
SyncSToMTE3();
RawStore1D<float>(wsFloatGm + static_cast<int64_t>(blk) * slotFloats + localOff,
yF32BatchUb, curB * 4U);
SyncMTE3ToS();
localOff += static_cast<int64_t>(curB);
}
}
if (needSeam) {
const int64_t blkGmStart = rBeg * C;
const int64_t blkGmEnd   = rEnd * C;
seamTmpUb[7]  = static_cast<int32_t>(AlignUpI64(blkGmStart, 8) - blkGmStart);
seamTmpUb[15] = static_cast<int32_t>(blkGmEnd - (blkGmEnd & ~7LL));
SyncSToMTE3();
RawStore1D<int32_t>(wsSeamGm + static_cast<int64_t>(blk) * 16, seamTmpUb, 64U);
}
} else {
RunMixRowParWide<T>(xGm, tGm, cGm, wsFloatGm, wsSeamGm, td,
rBeg, rEnd, blk, reduction, needSeam, fastPack,
C32, cAl64, C, K, slotFloats, blkSum, blkCorr);
}
}
const int64_t seamWsBytes0 = fastPack ? AlignUpI64(N * static_cast<int64_t>(cAl8) * 4, 32)
: (needSeam ? (static_cast<int64_t>(blocks) * 64) : 0);
__gm__ uint32_t* wsSync0 = reinterpret_cast<__gm__ uint32_t*>(userWs + lossWsBytes + seamWsBytes0);
if (reduction != 0U && !fastPack && !needSeam) {
SoftFanInSumAndStoreY<T>(
wsSync0, yGm, UbPtr<uint32_t>(163840U), UbPtr<uint32_t>(166400U), UbPtr<T>(168960U),
blk, blocks, td->pad2, blkSum, reduction, td->invN);
return;
}
if (reduction != 0U) {
__ubuf__ float* partialUb = UbPtr<float>(139264U);
partialUb[0] = blkSum;
SyncSToMTE3();
RawStore1D<float>(wsFloatGm + static_cast<int64_t>(blk) * 8, partialUb, 32U);
}
if (SoftFanInCore0(wsSync0, wsSync0, blocks, UbPtr<uint32_t>(163840U), blk, blocks, td->pad2, td->pad3)) {
if (fastPack) {
__ubuf__ int32_t* packUb = UbPtr<int32_t>(98304U);
RawLoad1D<int32_t>(packUb, wsSeamGm, static_cast<uint32_t>(N) * cAl8 * 4U);
set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
RawStore2D<int32_t>(cGm, packUb, static_cast<uint16_t>(N), C32 * 4U, 0U);
} else if (needSeam) {
__ubuf__ int32_t* allSeamsUb = UbPtr<int32_t>(0U);
__ubuf__ int32_t* stageUb = UbPtr<int32_t>(8192U);
RawLoad1D<int32_t>(allSeamsUb, wsSeamGm, blocks * 64U);
SyncMTE2ToS();
int64_t starts[64], ends[64];
for (uint32_t b = 0U; b < blocks; ++b) {
const int64_t brBeg = static_cast<int64_t>(b) * rowsPerBlk;
const int64_t brEnd = MinI64(N, brBeg + rowsPerBlk);
if (brBeg < brEnd) {
starts[b] = brBeg * C;
ends[b]   = brEnd * C;
} else {
starts[b] = 0;
ends[b]   = 0;
}
}
StitchSeamsBatchCore0(cGm, allSeamsUb, blocks, starts, ends, true, stageUb);
SyncSToMTE2();
}
if (reduction == 0U) {
FlushMixYNoneCore0<T>(yGm, wsFloatGm, blocks, rowsPerBlk, slotFloats, N);
} else {
__ubuf__ float* wsReadUb = UbPtr<float>(0U);
__ubuf__ T* yOutUb = UbPtr<T>(65536U);
RawLoad1D<float>(wsReadUb, wsFloatGm, blocks * 32U);
SyncMTE2ToS();
float totalSum = 0.0f, totalCorr = 0.0f;
for (uint32_t b = 0U; b < blocks; ++b) KahanAdd(totalSum, totalCorr, wsReadUb[b * 8U]);
if (reduction == 1U) totalSum /= static_cast<float>(static_cast<int32_t>(N));
StoreScalarYUb<T>(yOutUb, 0U, totalSum);
SyncSToMTE3();
RawStore1D<T>(yGm, yOutUb, static_cast<uint32_t>(sizeof(T)));
}
set_vector_mask(~uint64_t(0), ~uint64_t(0));
pipe_barrier(PIPE_ALL);
}
}
struct AbelMonoid {
float N;
float W;
float kMax;
float kMin;
float sNW;
float sN;
float sW;
float hasAny;
};
__aicore__ inline AbelMonoid CombineAbelMonoid(const AbelMonoid& A, const AbelMonoid& B)
{
if (A.hasAny == 0.0f) return B;
if (B.hasAny == 0.0f) return A;
float gap = A.kMin - B.kMax;
if (gap < 0.0f) gap = 0.0f;
float spanA = A.kMax - A.kMin;
if (spanA < 0.0f) spanA = 0.0f;
float spanB = B.kMax - B.kMin;
if (spanB < 0.0f) spanB = 0.0f;
AbelMonoid R;
R.N = A.N + B.N;
R.W = A.W + B.W;
R.kMax = A.kMax;
R.kMin = B.kMin;
R.sN = A.sN + B.sN + A.N * (gap + spanB);
R.sW = A.sW + B.sW + B.W * (spanA + gap);
R.sNW = A.sNW + B.sNW + B.W * A.sN + A.N * B.sW + (A.N * B.W) * gap;
R.hasAny = 1.0f;
return R;
}
static __attribute__((noinline)) __aicore__ void BuildOffRamp4096(__ubuf__ int32_t* offUb)
{
set_mask_norm();
set_vector_mask(0, ~uint64_t(0));
__ubuf__ float* offF32 = reinterpret_cast<__ubuf__ float*>(offUb);
vector_dup(offF32, 0.0f, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(0, 0xAAAAAAAAAAAAAAAAULL); vadds(offF32, offF32, 4.0f, 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
set_vector_mask(0, 0xCCCCCCCCCCCCCCCCULL); vadds(offF32, offF32, 8.0f, 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
set_vector_mask(0, 0xF0F0F0F0F0F0F0F0ULL); vadds(offF32, offF32, 16.0f, 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
set_vector_mask(0, 0xFF00FF00FF00FF00ULL); vadds(offF32, offF32, 32.0f, 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
set_vector_mask(0, 0xFFFF0000FFFF0000ULL); vadds(offF32, offF32, 64.0f, 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
set_vector_mask(0, 0xFFFFFFFF00000000ULL); vadds(offF32, offF32, 128.0f, 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
set_vector_mask(0, ~uint64_t(0));
vconv_f322s32r(offUb, offF32, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
for (uint32_t span = 64U; span < 4096U; span <<= 1) {
vadds(offUb + span, offUb, static_cast<int32_t>(span * 4U), static_cast<uint8_t>(span >> 6), 1, 1, 8, 8);
pipe_barrier(PIPE_V);
}
}
static __attribute__((noinline)) __aicore__ AbelMonoid EvalSortedCoreMonoid(
__ubuf__ float* keysUb, __ubuf__ int32_t* cntUb, uint32_t mAl64,
__ubuf__ float* bufA, __ubuf__ float* bufB,
__ubuf__ int32_t* offUb, __ubuf__ int32_t* offShift,
__ubuf__ float* isNonUb, __ubuf__ float* tmpChunkUb, __ubuf__ float* workUb)
{
__ubuf__ uint32_t* u32Cnt = reinterpret_cast<__ubuf__ uint32_t*>(cntUb);
const uint32_t initRuns = mAl64 >> 5;
vbitsort(bufA, keysUb, u32Cnt, static_cast<uint8_t>(initRuns));
pipe_barrier(PIPE_V);
__ubuf__ float* curSrc = bufA;
__ubuf__ float* curDst = bufB;
uint32_t numRuns = initRuns;
uint32_t runLen = 32U;
uint32_t lastLen = 32U;
while (numRuns > 1U) {
const uint32_t fullGroups = numRuns >> 2;
const uint32_t remRuns = numRuns & 3U;
const uint32_t uniformGroups = (remRuns == 0U && lastLen != runLen) ? (fullGroups - 1U) : fullGroups;
const uint32_t stepF = runLen * 2U;
if (uniformGroups > 0U) {
__ubuf__ float* addr[4] = {curSrc, curSrc + stepF, curSrc + 2U * stepF, curSrc + 3U * stepF};
const uint64_t r64 = static_cast<uint64_t>(runLen);
const uint64_t src1 = r64 | (r64 << 16) | (r64 << 32) | (r64 << 48);
const uint64_t cfg = static_cast<uint64_t>(uniformGroups) | (0xFULL << 8);
vmrgsort4(curDst, addr, src1, cfg);
}
if (remRuns == 0U && lastLen != runLen) {
const uint32_t baseF = uniformGroups * 4U * stepF;
__ubuf__ float* addr[4] = {curSrc + baseF, curSrc + baseF + stepF,
curSrc + baseF + 2U * stepF, curSrc + baseF + 3U * stepF};
const uint64_t r64 = static_cast<uint64_t>(runLen);
const uint64_t src1 = r64 | (r64 << 16) | (r64 << 32) | (static_cast<uint64_t>(lastLen) << 48);
const uint64_t cfg = 1ULL | (0xFULL << 8);
vmrgsort4(curDst + baseF, addr, src1, cfg);
} else if (remRuns >= 2U) {
const uint32_t baseF = fullGroups * 4U * stepF;
__ubuf__ float* addr[4] = {
curSrc + baseF, curSrc + baseF + stepF,
curSrc + baseF + (remRuns >= 3U ? 2U * stepF : 0U), curSrc + baseF};
const uint64_t r64 = static_cast<uint64_t>(runLen);
const uint64_t l64 = static_cast<uint64_t>(lastLen);
const uint64_t src1 = (remRuns == 2U)
? (r64 | (l64 << 16)) : (r64 | (r64 << 16) | (l64 << 32));
const uint64_t cfg = 1ULL | ((remRuns == 2U ? 0x3ULL : 0x7ULL) << 8);
vmrgsort4(curDst + baseF, addr, src1, cfg);
} else if (remRuns == 1U) {
const uint32_t baseF = fullGroups * 4U * stepF;
VecCopyBitsU16(reinterpret_cast<__ubuf__ uint16_t*>(curDst + baseF),
reinterpret_cast<__ubuf__ uint16_t*>(curSrc + baseF), lastLen);
}
pipe_barrier(PIPE_V);
if (remRuns == 0U) { lastLen = 3U * runLen + lastLen; numRuns = fullGroups; }
else { lastLen = (remRuns - 1U) * runLen + lastLen; numRuns = fullGroups + 1U; }
runLen <<= 2;
__ubuf__ float* tmpPtr = curSrc; curSrc = curDst; curDst = tmpPtr;
}
__ubuf__ float* kArr = curDst;
__ubuf__ int32_t* wArrI32 = reinterpret_cast<__ubuf__ int32_t*>(curDst + mAl64);
__ubuf__ float* wF32 = curDst + mAl64;
__ubuf__ uint32_t* srcU32 = reinterpret_cast<__ubuf__ uint32_t*>(curSrc);
set_mask_count();
set_vector_mask(0, static_cast<uint64_t>(mAl64) * 2ULL);
vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(kArr), srcU32, srcU32, 1U, 1U, 1U, 8U, 1U);
vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(wArrI32), srcU32, srcU32, 1U, 1U, 2U, 8U, 1U);
pipe_barrier(PIPE_V);
set_mask_norm();
set_vector_mask(0, ~uint64_t(0));
SyncVToS();
const float kMaxVal = kArr[0];
const float kMinVal = kArr[mAl64 - 1U];
const uint8_t allReps = static_cast<uint8_t>(mAl64 >> 6);
const uint32_t numBlks = static_cast<uint32_t>(allReps);
vadds(offShift, offUb, 4, allReps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vmins(offShift, offShift, static_cast<int32_t>((mAl64 - 1U) * 4U), allReps, 1, 1, 8, 8, false, false);
pipe_barrier(PIPE_V);
vgather(reinterpret_cast<__ubuf__ uint32_t*>(tmpChunkUb),
reinterpret_cast<__ubuf__ uint32_t*>(offShift),
static_cast<uint32_t>(reinterpret_cast<uint64_t>(kArr)), 8U, allReps);
pipe_barrier(PIPE_V);
vsubrelu(kArr, kArr, tmpChunkUb, allReps, 1, 1, 1, 8, 8, 8);
vconv_s322f32(isNonUb, wArrI32, allReps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vrelu(wF32, isNonUb, allReps, 1, 1, 8, 8);
vabs(isNonUb, isNonUb, allReps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vmins(isNonUb, isNonUb, 1.0f, allReps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vmuls(isNonUb, isNonUb, -1.0f, allReps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vadds(isNonUb, isNonUb, 1.0f, allReps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
constexpr uint32_t kShifts[3] = {1U, 2U, 4U};
constexpr uint64_t kMasks[3] = {~uint64_t(0x1ULL), ~uint64_t(0x3ULL), ~uint64_t(0xFULL)};
for (uint32_t st = 0U; st < 3U; ++st) {
set_vector_mask(0, ~uint64_t(0));
vadds(offShift, offUb, -static_cast<int32_t>(kShifts[st] * 4U), allReps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vmaxs(offShift, offShift, 0, allReps, 1, 1, 8, 8, false, false);
pipe_barrier(PIPE_V);
set_vector_mask(0, kMasks[st]);
vgather(reinterpret_cast<__ubuf__ uint32_t*>(tmpChunkUb),
reinterpret_cast<__ubuf__ uint32_t*>(offShift),
static_cast<uint32_t>(reinterpret_cast<uint64_t>(isNonUb)), 8U, allReps);
pipe_barrier(PIPE_V);
vadd(isNonUb, isNonUb, tmpChunkUb, allReps, 1, 1, 1, 8, 8, 8);
vgather(reinterpret_cast<__ubuf__ uint32_t*>(tmpChunkUb),
reinterpret_cast<__ubuf__ uint32_t*>(offShift),
static_cast<uint32_t>(reinterpret_cast<uint64_t>(wF32)), 8U, allReps);
pipe_barrier(PIPE_V);
vadd(wF32, wF32, tmpChunkUb, allReps, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
}
set_vector_mask(0, (1ULL << 56) - 1ULL);
vadd(tmpChunkUb + 8U, isNonUb + 8U, isNonUb, allReps, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
vadds(isNonUb + 8U, tmpChunkUb + 8U, 0.0f, allReps, 1, 1, 8, 8);
vadd(tmpChunkUb + 8U, wF32 + 8U, wF32, allReps, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
vadds(wF32 + 8U, tmpChunkUb + 8U, 0.0f, allReps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(0, (1ULL << 48) - 1ULL);
vadd(tmpChunkUb + 16U, isNonUb + 16U, isNonUb, allReps, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
vadds(isNonUb + 16U, tmpChunkUb + 16U, 0.0f, allReps, 1, 1, 8, 8);
vadd(tmpChunkUb + 16U, wF32 + 16U, wF32, allReps, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
vadds(wF32 + 16U, tmpChunkUb + 16U, 0.0f, allReps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(0, (1ULL << 32) - 1ULL);
vadd(isNonUb + 32U, isNonUb + 32U, isNonUb, allReps, 1, 1, 1, 8, 8, 8);
vadd(wF32 + 32U, wF32 + 32U, wF32, allReps, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(0, ~uint64_t(0));
SyncVToS();
__ubuf__ float* nCarryUb  = workUb;
__ubuf__ float* wRemUb    = workUb + 64U;
float runN = 0.0f, runW = 0.0f;
float wPrefArr[64];
float nbArr[64], wbArr[64];
{
uint32_t b = 0U;
for (; b + 4U <= numBlks; b += 4U) {
const float n0 = isNonUb[(b+0U)*64U+63U], n1 = isNonUb[(b+1U)*64U+63U];
const float n2 = isNonUb[(b+2U)*64U+63U], n3 = isNonUb[(b+3U)*64U+63U];
const float w0 = wF32[(b+0U)*64U+63U], w1 = wF32[(b+1U)*64U+63U];
const float w2 = wF32[(b+2U)*64U+63U], w3 = wF32[(b+3U)*64U+63U];
nbArr[b+0U]=n0; nbArr[b+1U]=n1; nbArr[b+2U]=n2; nbArr[b+3U]=n3;
wbArr[b+0U]=w0; wbArr[b+1U]=w1; wbArr[b+2U]=w2; wbArr[b+3U]=w3;
}
for (; b < numBlks; ++b) { nbArr[b] = isNonUb[b*64U+63U]; wbArr[b] = wF32[b*64U+63U]; }
}
for (uint32_t b = 0U; b < numBlks; ++b) {
nCarryUb[b] = runN; runN += nbArr[b];
wPrefArr[b] = runW; runW += wbArr[b];
}
const float totalN = runN;
const float totalW = runW;
for (uint32_t b = 0U; b < numBlks; ++b) {
wRemUb[b] = totalW - wPrefArr[b];
}
SyncSToV();
__ubuf__ float* bcastBuf = reinterpret_cast<__ubuf__ float*>(offShift);
const uint8_t brcReps = static_cast<uint8_t>((numBlks + 7U) >> 3);
vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(bcastBuf),
reinterpret_cast<__ubuf__ uint32_t*>(nCarryUb), 1, 8, brcReps);
pipe_barrier(PIPE_V);
vadd(isNonUb, isNonUb, bcastBuf, allReps, 1, 1, 0, 8, 8, 1);
pipe_barrier(PIPE_V);
vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(bcastBuf),
reinterpret_cast<__ubuf__ uint32_t*>(wRemUb), 1, 8, brcReps);
pipe_barrier(PIPE_V);
vsub(wF32, bcastBuf, wF32, allReps, 1, 0, 1, 8, 1, 8);
pipe_barrier(PIPE_V);
vmul(tmpChunkUb, kArr, isNonUb, allReps, 1, 1, 1, 8, 8, 8);
vmul(kArr, kArr, wF32, allReps, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
vcadd(workUb + 0U, tmpChunkUb, allReps, 1, 1, 8, 0);
vcadd(workUb + 64U, kArr, allReps, 1, 1, 8, 0);
vmul(tmpChunkUb, tmpChunkUb, wF32, allReps, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
vcadd(workUb + 128U, tmpChunkUb, allReps, 1, 1, 8, 0);
pipe_barrier(PIPE_V);
const uint64_t bm = (numBlks >= 64U) ? ~uint64_t(0) : ((uint64_t(1) << numBlks) - 1ULL);
set_vector_mask(0, bm);
vcadd(workUb + 192U, workUb + 0U, 1, 1, 1, 8, 0);
vcadd(workUb + 200U, workUb + 64U, 1, 1, 1, 8, 0);
vcadd(workUb + 208U, workUb + 128U, 1, 1, 1, 8, 0);
SyncVToS();
set_vector_mask(0, ~uint64_t(0));
AbelMonoid res;
res.N = totalN;
res.W = totalW;
res.kMax = kMaxVal;
res.kMin = kMinVal;
res.sN = workUb[192U];
res.sW = workUb[200U];
res.sNW = workUb[208U];
res.hasAny = 1.0f;
return res;
}
template <typename T>
__aicore__ inline void LoadKeyAndCntStripe(
const __gm__ T* xRowGm, const __gm__ int32_t* cRowGm, uint32_t C32,
uint32_t s, uint32_t len, uint32_t lenAl,
__ubuf__ float* xStripeUb, __ubuf__ int32_t* cStripeUb,
__ubuf__ T* xStage16Ub, __ubuf__ float* tmpMaskUb,
const int32_t* headPatch, uint32_t headCnt,
const int32_t* tailPatch, uint32_t tailCnt)
{
const uint8_t reps = static_cast<uint8_t>(lenAl >> 6);
SyncVToMTE2();
if constexpr (std::is_same<T, float>::value) {
RawLoad1D<float>(xStripeUb, xRowGm + s, len * 4U);
} else {
RawLoad1D<T>(xStage16Ub, xRowGm + s, len * 2U);
}
RawLoad1D<int32_t>(cStripeUb, cRowGm + s, len * 4U);
if ((s == 0U && headCnt > 0U) || (s + len == C32 && tailCnt > 0U)) {
SyncMTE2ToS();
if (s == 0U && headCnt > 0U) {
for (uint32_t i = 0U; i < headCnt; ++i) cStripeUb[i] = headPatch[i];
}
if (s + len == C32 && tailCnt > 0U) {
const uint32_t base = len - tailCnt;
for (uint32_t i = 0U; i < tailCnt; ++i) cStripeUb[base + i] = tailPatch[i];
}
SyncSToV();
SyncMTE2ToV();
} else {
SyncMTE2ToV();
}
set_mask_norm();
set_vector_mask(0, ~uint64_t(0));
if constexpr (!std::is_same<T, float>::value) {
VecConvToF32<T>(xStripeUb, xStage16Ub, lenAl);
}
vconv_s322f32(tmpMaskUb, cStripeUb, reps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vmins(tmpMaskUb, tmpMaskUb, 1.0f, reps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vmuls(tmpMaskUb, tmpMaskUb, -1.0f, reps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vadds(tmpMaskUb, tmpMaskUb, 1.0f, reps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vadd(xStripeUb, xStripeUb, tmpMaskUb, reps, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
}
template <typename T>
static __attribute__((noinline)) __aicore__ AbelMonoid EvalIntervalAbel(
const __gm__ T* xRowGm, const __gm__ int32_t* cRowGm, uint32_t C32,
float initLo, float initHi, bool initHasLo, bool initHasHi,
bool offPrebuilt,
const int32_t* headPatch = nullptr, uint32_t headCnt = 0U,
const int32_t* tailPatch = nullptr, uint32_t tailCnt = 0U)
{
__ubuf__ float*    bufKeys    = UbPtr<float>(0U);
__ubuf__ int32_t*  bufCnt     = UbPtr<int32_t>(16384U);
__ubuf__ float*    bufA       = UbPtr<float>(32768U);
__ubuf__ float*    bufB       = UbPtr<float>(65536U);
__ubuf__ int32_t*  offUb      = UbPtr<int32_t>(98304U);
__ubuf__ int32_t*  offShift   = UbPtr<int32_t>(114688U);
__ubuf__ float*    isNonUb    = UbPtr<float>(131072U);
__ubuf__ float*    tmpChunkUb = UbPtr<float>(147456U);
__ubuf__ float*    xStripeUb  = UbPtr<float>(163840U);
__ubuf__ int32_t*  cStripeUb  = UbPtr<int32_t>(172032U);
__ubuf__ uint8_t*  m0BitsUb   = UbPtr<uint8_t>(180224U);
__ubuf__ uint8_t*  m1BitsUb   = UbPtr<uint8_t>(180480U);
__ubuf__ float*    workUb     = UbPtr<float>(180736U);
__ubuf__ T*        xStage16Ub = UbPtr<T>(181760U);
if (initHasLo && initHasHi && initLo >= initHi) {
return AbelMonoid{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
}
if (!offPrebuilt) {
BuildOffRamp4096(offUb);
}
struct RangeTask { float lo; float hi; bool hasLo; bool hasHi; };
RangeTask stack[32];
uint32_t sp = 0U;
stack[sp++] = RangeTask{initLo, initHi, initHasLo, initHasHi};
AbelMonoid acc{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
__ubuf__ uint64_t* m0U64 = reinterpret_cast<__ubuf__ uint64_t*>(m0BitsUb);
while (sp > 0U) {
RangeTask cur = stack[--sp];
uint32_t outCount = 0U;
float firstKey = 0.0f;
bool hasFirst = false;
bool overflow = false;
for (uint32_t s = 0U; s < C32; s += 2048U) {
const uint32_t len = MinU32(2048U, C32 - s);
const uint32_t lenAl = AlignUpU32(len, 64U);
const uint8_t reps = static_cast<uint8_t>(lenAl >> 6);
LoadKeyAndCntStripe<T>(xRowGm, cRowGm, C32, s, len, lenAl,
xStripeUb, cStripeUb, xStage16Ub, tmpChunkUb,
headPatch, headCnt, tailPatch, tailCnt);
if (cur.hasLo && cur.hasHi) {
vcmpvs_ge(m0BitsUb, xStripeUb, cur.lo, reps, 1, 1, 8, 8);
vcmpvs_lt(m1BitsUb, xStripeUb, cur.hi, reps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(~uint64_t(0), ~uint64_t(0));
vand(reinterpret_cast<__ubuf__ uint16_t*>(m0BitsUb),
reinterpret_cast<__ubuf__ uint16_t*>(m0BitsUb),
reinterpret_cast<__ubuf__ uint16_t*>(m1BitsUb), 1, 1, 1, 1, 8, 8, 8);
set_vector_mask(0, ~uint64_t(0));
SyncVToS();
} else if (cur.hasLo) {
vcmpvs_ge(m0BitsUb, xStripeUb, cur.lo, reps, 1, 1, 8, 8);
SyncVToS();
} else if (cur.hasHi) {
vcmpvs_lt(m0BitsUb, xStripeUb, cur.hi, reps, 1, 1, 8, 8);
SyncVToS();
} else {
for (uint32_t w = 0U; w < static_cast<uint32_t>(reps); ++w) m0U64[w] = ~uint64_t(0);
}
if (len < lenAl) {
const uint32_t wTail = len >> 6;
const uint32_t bTail = len & 63U;
if (bTail > 0U) m0U64[wTail] &= ((uint64_t(1) << bTail) - 1ULL);
for (uint32_t w = wTail + (bTail > 0U ? 1U : 0U); w < static_cast<uint32_t>(reps); ++w) {
m0U64[w] = 0ULL;
}
}
uint32_t matched = 0U;
{
const uint32_t nW = static_cast<uint32_t>(reps);
uint32_t w = 0U;
for (; w + 8U <= nW; w += 8U) {
const uint64_t a0 = m0U64[w+0U], a1 = m0U64[w+1U], a2 = m0U64[w+2U], a3 = m0U64[w+3U];
const uint64_t a4 = m0U64[w+4U], a5 = m0U64[w+5U], a6 = m0U64[w+6U], a7 = m0U64[w+7U];
matched += static_cast<uint32_t>(__builtin_popcountll(a0) + __builtin_popcountll(a1) +
__builtin_popcountll(a2) + __builtin_popcountll(a3) +
__builtin_popcountll(a4) + __builtin_popcountll(a5) +
__builtin_popcountll(a6) + __builtin_popcountll(a7));
}
for (; w < nW; ++w) matched += static_cast<uint32_t>(__builtin_popcountll(m0U64[w]));
}
if (matched == 0U) continue;
const uint32_t nextAl8 = (outCount + matched + 7U) & ~7U;
if (nextAl8 > 4096U) {
overflow = true;
break;
}
SyncSToV();
set_mask_count();
set_vector_mask(0, static_cast<uint64_t>(lenAl));
vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(bufKeys + outCount),
reinterpret_cast<__ubuf__ uint32_t*>(xStripeUb),
reinterpret_cast<__ubuf__ uint32_t*>(m0BitsUb), 1U, 1U, 0U, 8U, 8U);
vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(bufCnt + outCount),
reinterpret_cast<__ubuf__ uint32_t*>(cStripeUb),
reinterpret_cast<__ubuf__ uint32_t*>(m0BitsUb), 1U, 1U, 0U, 8U, 8U);
pipe_barrier(PIPE_V);
set_mask_norm();
set_vector_mask(0, ~uint64_t(0));
if (!hasFirst || (outCount + matched < nextAl8)) {
SyncVToS();
if (!hasFirst) {
firstKey = bufKeys[outCount];
hasFirst = true;
}
for (uint32_t q = outCount + matched; q < nextAl8; ++q) {
bufKeys[q] = firstKey;
bufCnt[q] = -1;
}
}
outCount = nextAl8;
}
if (!overflow) {
if (outCount == 0U) continue;
const uint32_t mAl64 = AlignUpU32(outCount, 64U);
if (outCount < mAl64) {
SyncVToS();
for (uint32_t q = outCount; q < mAl64; ++q) {
bufKeys[q] = firstKey;
bufCnt[q] = -1;
}
}
SyncSToV();
const AbelMonoid sub = EvalSortedCoreMonoid(
bufKeys, bufCnt, mAl64, bufA, bufB, offUb, offShift, isNonUb, tmpChunkUb, workUb);
acc = CombineAbelMonoid(acc, sub);
} else {
float minK = 0.0f, maxK = 0.0f;
bool gotMM = false;
float sumN = 0.0f, sumW = 0.0f;
for (uint32_t s = 0U; s < C32; s += 2048U) {
const uint32_t len = MinU32(2048U, C32 - s);
const uint32_t lenAl = AlignUpU32(len, 64U);
const uint8_t reps = static_cast<uint8_t>(lenAl >> 6);
LoadKeyAndCntStripe<T>(xRowGm, cRowGm, C32, s, len, lenAl,
xStripeUb, cStripeUb, xStage16Ub, tmpChunkUb,
headPatch, headCnt, tailPatch, tailCnt);
if (cur.hasLo && cur.hasHi) {
vcmpvs_ge(m0BitsUb, xStripeUb, cur.lo, reps, 1, 1, 8, 8);
vcmpvs_lt(m1BitsUb, xStripeUb, cur.hi, reps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(~uint64_t(0), ~uint64_t(0));
vand(reinterpret_cast<__ubuf__ uint16_t*>(m0BitsUb),
reinterpret_cast<__ubuf__ uint16_t*>(m0BitsUb),
reinterpret_cast<__ubuf__ uint16_t*>(m1BitsUb), 1, 1, 1, 1, 8, 8, 8);
set_vector_mask(0, ~uint64_t(0));
SyncVToS();
} else if (cur.hasLo) {
vcmpvs_ge(m0BitsUb, xStripeUb, cur.lo, reps, 1, 1, 8, 8);
SyncVToS();
} else if (cur.hasHi) {
vcmpvs_lt(m0BitsUb, xStripeUb, cur.hi, reps, 1, 1, 8, 8);
SyncVToS();
} else {
for (uint32_t w = 0U; w < static_cast<uint32_t>(reps); ++w) m0U64[w] = ~uint64_t(0);
}
if (len < lenAl) {
const uint32_t wTail = len >> 6;
const uint32_t bTail = len & 63U;
if (bTail > 0U) m0U64[wTail] &= ((uint64_t(1) << bTail) - 1ULL);
for (uint32_t w = wTail + (bTail > 0U ? 1U : 0U); w < static_cast<uint32_t>(reps); ++w) {
m0U64[w] = 0ULL;
}
}
uint32_t matched = 0U;
{
const uint32_t nW = static_cast<uint32_t>(reps);
uint32_t w = 0U;
for (; w + 8U <= nW; w += 8U) {
const uint64_t a0 = m0U64[w+0U], a1 = m0U64[w+1U], a2 = m0U64[w+2U], a3 = m0U64[w+3U];
const uint64_t a4 = m0U64[w+4U], a5 = m0U64[w+5U], a6 = m0U64[w+6U], a7 = m0U64[w+7U];
matched += static_cast<uint32_t>(__builtin_popcountll(a0) + __builtin_popcountll(a1) +
__builtin_popcountll(a2) + __builtin_popcountll(a3) +
__builtin_popcountll(a4) + __builtin_popcountll(a5) +
__builtin_popcountll(a6) + __builtin_popcountll(a7));
}
for (; w < nW; ++w) matched += static_cast<uint32_t>(__builtin_popcountll(m0U64[w]));
}
if (matched == 0U) continue;
SyncSToV();
set_mask_count();
set_vector_mask(0, static_cast<uint64_t>(lenAl));
vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(bufKeys),
reinterpret_cast<__ubuf__ uint32_t*>(xStripeUb),
reinterpret_cast<__ubuf__ uint32_t*>(m0BitsUb), 1U, 1U, 0U, 8U, 8U);
vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(bufCnt),
reinterpret_cast<__ubuf__ uint32_t*>(cStripeUb),
reinterpret_cast<__ubuf__ uint32_t*>(m0BitsUb), 1U, 1U, 0U, 8U, 8U);
pipe_barrier(PIPE_V);
set_mask_norm();
set_vector_mask(0, ~uint64_t(0));
SyncVToS();
const float f0 = bufKeys[0];
const uint32_t mAl = AlignUpU32(matched, 64U);
for (uint32_t q = matched; q < mAl; ++q) {
bufKeys[q] = f0;
bufCnt[q] = -1;
}
SyncSToV();
const uint8_t mReps = static_cast<uint8_t>(mAl >> 6);
vcmax(workUb + 0U, bufKeys, mReps, 1, 1, 8, Order_t::ONLY_VALUE);
vcmin(workUb + 64U, bufKeys, mReps, 1, 1, 8, Order_t::ONLY_VALUE);
vconv_s322f32(isNonUb, bufCnt, mReps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vrelu(tmpChunkUb, isNonUb, mReps, 1, 1, 8, 8);
vabs(isNonUb, isNonUb, mReps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vmins(isNonUb, isNonUb, 1.0f, mReps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vmuls(isNonUb, isNonUb, -1.0f, mReps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vadds(isNonUb, isNonUb, 1.0f, mReps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vcadd(workUb + 128U, isNonUb, mReps, 1, 1, 8, 0);
vcadd(workUb + 192U, tmpChunkUb, mReps, 1, 1, 8, 0);
SyncVToS();
for (uint32_t b = 0U; b < static_cast<uint32_t>(mReps); ++b) {
const float bmx = workUb[b];
const float bmn = workUb[64U + b];
if (!gotMM) { maxK = bmx; minK = bmn; gotMM = true; }
else { if (bmx > maxK) maxK = bmx; if (bmn < minK) minK = bmn; }
sumN += workUb[128U + b];
sumW += workUb[192U + b];
}
}
if (!gotMM) continue;
if (maxK <= minK || sp + 2U > 32U) {
acc = CombineAbelMonoid(acc, AbelMonoid{sumN, sumW, maxK, minK, 0.0f, 0.0f, 0.0f, 1.0f});
} else {
float mid = minK + 0.5f * (maxK - minK);
if (mid <= minK || mid >= maxK) mid = maxK;
stack[sp++] = RangeTask{cur.lo, mid, cur.hasLo, true};
stack[sp++] = RangeTask{mid, cur.hi, true, cur.hasHi};
}
}
}
return acc;
}
static __attribute__((noinline)) __aicore__ void SortFloatSamplesDesc(
__ubuf__ float* sampUb, uint32_t nSamp,
__ubuf__ int32_t* dummyIdxUb, __ubuf__ float* bufA, __ubuf__ float* bufB)
{
const uint32_t nAl32 = AlignUpU32(nSamp, 32U);
if (nSamp < nAl32) {
for (uint32_t i = nSamp; i < nAl32; ++i) sampUb[i] = -3.4028234e38f;
}
SyncSToV();
set_mask_norm();
set_vector_mask(0, ~uint64_t(0));
const uint32_t initRuns = nAl32 >> 5;
vbitsort(bufA, sampUb, reinterpret_cast<__ubuf__ uint32_t*>(dummyIdxUb), static_cast<uint8_t>(initRuns));
pipe_barrier(PIPE_V);
__ubuf__ float* curSrc = bufA;
__ubuf__ float* curDst = bufB;
uint32_t numRuns = initRuns;
uint32_t runLen = 32U;
uint32_t lastLen = 32U;
while (numRuns > 1U) {
const uint32_t fullGroups = numRuns >> 2;
const uint32_t remRuns = numRuns & 3U;
const uint32_t uniformGroups = (remRuns == 0U && lastLen != runLen) ? (fullGroups - 1U) : fullGroups;
const uint32_t stepF = runLen * 2U;
if (uniformGroups > 0U) {
__ubuf__ float* addr[4] = {curSrc, curSrc + stepF, curSrc + 2U * stepF, curSrc + 3U * stepF};
const uint64_t r64 = static_cast<uint64_t>(runLen);
const uint64_t src1 = r64 | (r64 << 16) | (r64 << 32) | (r64 << 48);
const uint64_t cfg = static_cast<uint64_t>(uniformGroups) | (0xFULL << 8);
vmrgsort4(curDst, addr, src1, cfg);
}
if (remRuns == 0U && lastLen != runLen) {
const uint32_t baseF = uniformGroups * 4U * stepF;
__ubuf__ float* addr[4] = {curSrc + baseF, curSrc + baseF + stepF,
curSrc + baseF + 2U * stepF, curSrc + baseF + 3U * stepF};
const uint64_t r64 = static_cast<uint64_t>(runLen);
const uint64_t src1 = r64 | (r64 << 16) | (r64 << 32) | (static_cast<uint64_t>(lastLen) << 48);
const uint64_t cfg = 1ULL | (0xFULL << 8);
vmrgsort4(curDst + baseF, addr, src1, cfg);
} else if (remRuns >= 2U) {
const uint32_t baseF = fullGroups * 4U * stepF;
__ubuf__ float* addr[4] = {
curSrc + baseF, curSrc + baseF + stepF,
curSrc + baseF + (remRuns >= 3U ? 2U * stepF : 0U), curSrc + baseF};
const uint64_t r64 = static_cast<uint64_t>(runLen);
const uint64_t l64 = static_cast<uint64_t>(lastLen);
const uint64_t src1 = (remRuns == 2U)
? (r64 | (l64 << 16)) : (r64 | (r64 << 16) | (l64 << 32));
const uint64_t cfg = 1ULL | ((remRuns == 2U ? 0x3ULL : 0x7ULL) << 8);
vmrgsort4(curDst + baseF, addr, src1, cfg);
} else if (remRuns == 1U) {
const uint32_t baseF = fullGroups * 4U * stepF;
VecCopyBitsU16(reinterpret_cast<__ubuf__ uint16_t*>(curDst + baseF),
reinterpret_cast<__ubuf__ uint16_t*>(curSrc + baseF), lastLen);
}
pipe_barrier(PIPE_V);
if (remRuns == 0U) { lastLen = 3U * runLen + lastLen; numRuns = fullGroups; }
else { lastLen = (remRuns - 1U) * runLen + lastLen; numRuns = fullGroups + 1U; }
runLen <<= 2;
__ubuf__ float* tmp = curSrc; curSrc = curDst; curDst = tmp;
}
set_mask_count();
set_vector_mask(0, static_cast<uint64_t>(nAl32) * 2ULL);
vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(sampUb),
reinterpret_cast<__ubuf__ uint32_t*>(curSrc),
reinterpret_cast<__ubuf__ uint32_t*>(curSrc), 1U, 1U, 1U, 8U, 1U);
set_mask_norm();
set_vector_mask(0, ~uint64_t(0));
SyncVToS();
}
static __aicore__ inline void FlushLocalCntU16ToUb(
uint16_t* localCnt, uint32_t tileAl,
__ubuf__ int16_t* cnt16Ub, __ubuf__ float* cntF32Ub,
__ubuf__ int32_t* cntAddI32, __ubuf__ int32_t* countsTileUb)
{
__ubuf__ uint64_t* dst64 = reinterpret_cast<__ubuf__ uint64_t*>(cnt16Ub);
uint64_t* src64 = reinterpret_cast<uint64_t*>(localCnt);
const uint32_t nQ = tileAl >> 2;
uint32_t q = 0U;
for (; q + 4U <= nQ; q += 4U) {
const uint64_t v0 = src64[q + 0U]; src64[q + 0U] = 0ULL;
const uint64_t v1 = src64[q + 1U]; src64[q + 1U] = 0ULL;
const uint64_t v2 = src64[q + 2U]; src64[q + 2U] = 0ULL;
const uint64_t v3 = src64[q + 3U]; src64[q + 3U] = 0ULL;
dst64[q + 0U] = v0; dst64[q + 1U] = v1; dst64[q + 2U] = v2; dst64[q + 3U] = v3;
}
for (; q < nQ; ++q) { dst64[q] = src64[q]; src64[q] = 0ULL; }
SyncSToV();
set_mask_norm();
set_vector_mask(0, ~uint64_t(0));
const uint8_t reps = static_cast<uint8_t>(tileAl >> 6);
vconv_s162f32(cntF32Ub, cnt16Ub, reps, 1, 1, 8, 4);
pipe_barrier(PIPE_V);
vconv_f322s32r(cntAddI32, cntF32Ub, reps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vadd(countsTileUb, countsTileUb, cntAddI32, reps, 1, 1, 1, 8, 8, 8);
SyncVToS();
}
static __attribute__((noinline)) __aicore__ void BuildCountsTileFast(
const __gm__ int32_t* tRowGm, int64_t prefixEnd,
uint32_t cTileBase, uint32_t tileLen, bool usePipeVFilter,
__ubuf__ int32_t* countsTileUb, uint16_t* localCnt)
{
const uint32_t tileAl = AlignUpU32(tileLen, 64U);
if (prefixEnd <= 0) {
VecDupI32(countsTileUb, 0, tileAl);
SyncVToS();
SyncVToMTE3();
return;
}
if (prefixEnd >= 64 && tileLen <= 8192U && (static_cast<uint64_t>(cTileBase) + tileAl) <= 16777216ULL) {
__ubuf__ float*   bufA      = UbPtr<float>(32768U);
__ubuf__ float*   bufB      = UbPtr<float>(98304U);
__ubuf__ float*   scratch   = UbPtr<float>(164864U);
__ubuf__ uint8_t* geBits    = UbPtr<uint8_t>(173056U);
__ubuf__ uint8_t* ltBits    = UbPtr<uint8_t>(173568U);
__ubuf__ uint8_t* loBits    = UbPtr<uint8_t>(174080U);
__ubuf__ uint8_t* vldLoBits = UbPtr<uint8_t>(174592U);
__ubuf__ uint8_t* vldHiBits = UbPtr<uint8_t>(175104U);
__ubuf__ uint8_t* tmpBits   = UbPtr<uint8_t>(175616U);
const uint32_t cTileEnd = cTileBase + tileLen;
const bool twoHalves = (tileLen > 4096U);
const uint32_t loSlots = twoHalves ? 4096U : tileAl;
const uint32_t hiSlots = twoHalves ? (tileAl - 4096U) : 0U;
float fLo  = static_cast<float>(static_cast<int32_t>(cTileBase));
float fHi  = static_cast<float>(static_cast<int32_t>(cTileEnd));
float fMid = static_cast<float>(static_cast<int32_t>(cTileBase + 4096U));
float fLoBase = static_cast<float>(static_cast<int32_t>(cTileBase + loSlots - 1U));
float fHiBase = static_cast<float>(static_cast<int32_t>(cTileBase + 4096U + hiSlots - 1U));
bool loInit = false;
bool hiInit = false;
SyncVToMTE2();
for (int64_t p = 0; p < prefixEnd; p += 4096) {
const uint32_t sz = static_cast<uint32_t>(MinI64(4096, prefixEnd - p));
const uint32_t szAl = AlignUpU32(sz, 64U);
const uint8_t  reps = static_cast<uint8_t>(szAl >> 6);
__ubuf__ int32_t* tI32 = reinterpret_cast<__ubuf__ int32_t*>(bufB);
__ubuf__ float*   tF32 = bufB + 4096U;
RawLoad1D<int32_t>(tI32, tRowGm + p, sz * 4U);
SyncMTE2ToV();
set_mask_norm();
set_vector_mask(0, ~uint64_t(0));
vconv_s322f32(tF32, tI32, reps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vcmpvs_ge(geBits, tF32, fLo, reps, 1, 1, 8, 8);
vcmpvs_lt(ltBits, tF32, fHi, reps, 1, 1, 8, 8);
if (twoHalves) {
vcmpvs_lt(loBits, tF32, fMid, reps, 1, 1, 8, 8);
}
pipe_barrier(PIPE_V);
set_vector_mask(~uint64_t(0), ~uint64_t(0));
vand(reinterpret_cast<__ubuf__ uint16_t*>(vldLoBits),
reinterpret_cast<__ubuf__ uint16_t*>(geBits),
reinterpret_cast<__ubuf__ uint16_t*>(ltBits), 2, 1, 1, 1, 8, 8, 8);
if (twoHalves) {
vnot(reinterpret_cast<__ubuf__ uint16_t*>(tmpBits),
reinterpret_cast<__ubuf__ uint16_t*>(loBits), 2, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vand(reinterpret_cast<__ubuf__ uint16_t*>(vldHiBits),
reinterpret_cast<__ubuf__ uint16_t*>(vldLoBits),
reinterpret_cast<__ubuf__ uint16_t*>(tmpBits), 2, 1, 1, 1, 8, 8, 8);
vand(reinterpret_cast<__ubuf__ uint16_t*>(vldLoBits),
reinterpret_cast<__ubuf__ uint16_t*>(vldLoBits),
reinterpret_cast<__ubuf__ uint16_t*>(loBits), 2, 1, 1, 1, 8, 8, 8);
}
pipe_barrier(PIPE_V);
set_vector_mask(0, ~uint64_t(0));
if (!twoHalves) {
set_mask_count();
set_vector_mask(0, static_cast<uint64_t>(sz));
vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(bufA),
reinterpret_cast<__ubuf__ uint32_t*>(tF32),
reinterpret_cast<__ubuf__ uint32_t*>(vldLoBits), 1U, 1U, 0U, 8U, 0U);
SyncVToS();
const uint32_t nV = static_cast<uint32_t>(get_rsvd_cnt());
set_mask_norm();
set_vector_mask(0, ~uint64_t(0));
if (nV > 0U) {
const uint8_t vR = static_cast<uint8_t>(AlignUpU32(nV, 64U) >> 6);
vmuls(bufA, bufA, -1.0f, vR, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vadds(bufA, bufA, fLoBase, vR, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
PipeVHistCore(countsTileUb, nV, loSlots, loInit, bufA, bufB, scratch);
loInit = true;
}
} else {
uint32_t nHi = 0U;
const bool canStashHi = !hiInit;
if (canStashHi) {
set_mask_count();
set_vector_mask(0, static_cast<uint64_t>(sz));
vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(countsTileUb + 4096U),
reinterpret_cast<__ubuf__ uint32_t*>(tF32),
reinterpret_cast<__ubuf__ uint32_t*>(vldHiBits), 1U, 1U, 0U, 8U, 0U);
SyncVToS();
nHi = static_cast<uint32_t>(get_rsvd_cnt());
set_mask_norm();
set_vector_mask(0, ~uint64_t(0));
}
set_mask_count();
set_vector_mask(0, static_cast<uint64_t>(sz));
vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(bufA),
reinterpret_cast<__ubuf__ uint32_t*>(tF32),
reinterpret_cast<__ubuf__ uint32_t*>(vldLoBits), 1U, 1U, 0U, 8U, 0U);
SyncVToS();
const uint32_t nLo = static_cast<uint32_t>(get_rsvd_cnt());
set_mask_norm();
set_vector_mask(0, ~uint64_t(0));
if (nLo > 0U) {
const uint8_t loR = static_cast<uint8_t>(AlignUpU32(nLo, 64U) >> 6);
vmuls(bufA, bufA, -1.0f, loR, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vadds(bufA, bufA, fLoBase, loR, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
PipeVHistCore(countsTileUb, nLo, 4096U, loInit, bufA, bufB, scratch);
loInit = true;
}
if (canStashHi) {
if (nHi > 0U) {
const uint8_t hiR = static_cast<uint8_t>(AlignUpU32(nHi, 64U) >> 6);
vmuls(bufA, reinterpret_cast<__ubuf__ float*>(countsTileUb + 4096U), -1.0f, hiR, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vadds(bufA, bufA, fHiBase, hiR, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
PipeVHistCore(countsTileUb + 4096U, nHi, hiSlots, hiInit, bufA, bufB, scratch);
hiInit = true;
}
} else {
if (nLo > 0U) {
SyncVToMTE2();
RawLoad1D<int32_t>(tI32, tRowGm + p, sz * 4U);
SyncMTE2ToV();
vconv_s322f32(tF32, tI32, reps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
}
set_mask_count();
set_vector_mask(0, static_cast<uint64_t>(sz));
vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(bufA),
reinterpret_cast<__ubuf__ uint32_t*>(tF32),
reinterpret_cast<__ubuf__ uint32_t*>(vldHiBits), 1U, 1U, 0U, 8U, 0U);
SyncVToS();
nHi = static_cast<uint32_t>(get_rsvd_cnt());
set_mask_norm();
set_vector_mask(0, ~uint64_t(0));
if (nHi > 0U) {
const uint8_t hiR = static_cast<uint8_t>(AlignUpU32(nHi, 64U) >> 6);
vmuls(bufA, bufA, -1.0f, hiR, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vadds(bufA, bufA, fHiBase, hiR, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
PipeVHistCore(countsTileUb + 4096U, nHi, hiSlots, hiInit, bufA, bufB, scratch);
hiInit = true;
}
}
}
SyncVToMTE2();
}
if (!loInit) { VecDupI32(countsTileUb, 0, loSlots); pipe_barrier(PIPE_V); }
if (twoHalves && !hiInit) { VecDupI32(countsTileUb + 4096U, 0, hiSlots); pipe_barrier(PIPE_V); }
SyncVToS();
SyncVToMTE3();
return;
}
VecDupI32(countsTileUb, 0, tileAl);
ZeroU16Fast(localCnt, tileAl);
const uint32_t cTileEnd = cTileBase + tileLen;
__ubuf__ int32_t*  tTileUb    = UbPtr<int32_t>(32768U);
__ubuf__ float*    tF32Ub     = UbPtr<float>(40960U);
__ubuf__ int32_t*  filtUb     = UbPtr<int32_t>(49152U);
__ubuf__ uint8_t*  m0BitsUb   = UbPtr<uint8_t>(57344U);
__ubuf__ uint8_t*  m1BitsUb   = UbPtr<uint8_t>(57600U);
__ubuf__ int16_t*  cnt16Ub    = UbPtr<int16_t>(65536U);
__ubuf__ float*    cntF32Ub   = UbPtr<float>(81920U);
__ubuf__ int32_t*  cntAddI32  = UbPtr<int32_t>(114688U);
uint32_t sinceFlush = 0U;
if (usePipeVFilter) {
float fLo = static_cast<float>(static_cast<int32_t>(cTileBase));
float fHi = static_cast<float>(static_cast<int32_t>(cTileEnd));
__ubuf__ uint64_t* m0U64 = reinterpret_cast<__ubuf__ uint64_t*>(m0BitsUb);
for (int64_t p = 0; p < prefixEnd; p += 2048) {
const uint32_t sz = static_cast<uint32_t>(MinI64(2048, prefixEnd - p));
const uint32_t szAl = AlignUpU32(sz, 64U);
const uint8_t reps = static_cast<uint8_t>(szAl >> 6);
RawLoad1D<int32_t>(tTileUb, tRowGm + p, sz * 4U);
SyncMTE2ToV();
set_mask_norm();
set_vector_mask(0, ~uint64_t(0));
vconv_s322f32(tF32Ub, tTileUb, reps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vcmpvs_ge(m0BitsUb, tF32Ub, fLo, reps, 1, 1, 8, 8);
vcmpvs_lt(m1BitsUb, tF32Ub, fHi, reps, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(~uint64_t(0), ~uint64_t(0));
vand(reinterpret_cast<__ubuf__ uint16_t*>(m0BitsUb),
reinterpret_cast<__ubuf__ uint16_t*>(m0BitsUb),
reinterpret_cast<__ubuf__ uint16_t*>(m1BitsUb), 1, 1, 1, 1, 8, 8, 8);
set_vector_mask(0, ~uint64_t(0));
SyncVToS();
if (sz < szAl) {
const uint32_t wTail = sz >> 6;
const uint32_t bTail = sz & 63U;
if (bTail > 0U) m0U64[wTail] &= ((uint64_t(1) << bTail) - 1ULL);
for (uint32_t w = wTail + (bTail > 0U ? 1U : 0U); w < static_cast<uint32_t>(reps); ++w) {
m0U64[w] = 0ULL;
}
}
uint32_t matched = 0U;
{
const uint32_t nW = static_cast<uint32_t>(reps);
uint32_t w = 0U;
for (; w + 8U <= nW; w += 8U) {
const uint64_t a0 = m0U64[w+0U], a1 = m0U64[w+1U], a2 = m0U64[w+2U], a3 = m0U64[w+3U];
const uint64_t a4 = m0U64[w+4U], a5 = m0U64[w+5U], a6 = m0U64[w+6U], a7 = m0U64[w+7U];
matched += static_cast<uint32_t>(__builtin_popcountll(a0) + __builtin_popcountll(a1) +
__builtin_popcountll(a2) + __builtin_popcountll(a3) +
__builtin_popcountll(a4) + __builtin_popcountll(a5) +
__builtin_popcountll(a6) + __builtin_popcountll(a7));
}
for (; w < nW; ++w) matched += static_cast<uint32_t>(__builtin_popcountll(m0U64[w]));
}
if (matched > 0U) {
SyncSToV();
set_mask_count();
set_vector_mask(0, static_cast<uint64_t>(szAl));
vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(filtUb),
reinterpret_cast<__ubuf__ uint32_t*>(tTileUb),
reinterpret_cast<__ubuf__ uint32_t*>(m0BitsUb), 1U, 1U, 0U, 8U, 8U);
set_mask_norm();
set_vector_mask(0, ~uint64_t(0));
SyncVToS();
uint32_t q = 0U;
for (; q + 8U <= matched; q += 8U) {
const uint32_t a0 = static_cast<uint32_t>(filtUb[q+0U]) - cTileBase;
const uint32_t a1 = static_cast<uint32_t>(filtUb[q+1U]) - cTileBase;
const uint32_t a2 = static_cast<uint32_t>(filtUb[q+2U]) - cTileBase;
const uint32_t a3 = static_cast<uint32_t>(filtUb[q+3U]) - cTileBase;
const uint32_t a4 = static_cast<uint32_t>(filtUb[q+4U]) - cTileBase;
const uint32_t a5 = static_cast<uint32_t>(filtUb[q+5U]) - cTileBase;
const uint32_t a6 = static_cast<uint32_t>(filtUb[q+6U]) - cTileBase;
const uint32_t a7 = static_cast<uint32_t>(filtUb[q+7U]) - cTileBase;
++localCnt[a0]; ++localCnt[a1]; ++localCnt[a2]; ++localCnt[a3];
++localCnt[a4]; ++localCnt[a5]; ++localCnt[a6]; ++localCnt[a7];
}
for (; q < matched; ++q) {
++localCnt[static_cast<uint32_t>(filtUb[q]) - cTileBase];
}
sinceFlush += matched;
if (sinceFlush >= 28000U) {
FlushLocalCntU16ToUb(localCnt, tileAl, cnt16Ub, cntF32Ub, cntAddI32, countsTileUb);
sinceFlush = 0U;
}
}
SyncVToMTE2();
SyncSToMTE2();
}
} else {
const bool al8 = ((reinterpret_cast<uint64_t>(tRowGm) & 7ULL) == 0ULL);
for (int64_t chunk = 0; chunk < prefixEnd; chunk += 28000) {
const int64_t cEnd = MinI64(prefixEnd, chunk + 28000);
const uint32_t cLen = static_cast<uint32_t>(cEnd - chunk);
const __gm__ int32_t* tBase = tRowGm + chunk;
PreloadGmBounded(tBase, MinU32(cLen * 4U, 256U));
uint32_t p = 0U;
if (al8) {
const __gm__ uint64_t* t64 = reinterpret_cast<const __gm__ uint64_t*>(tBase);
for (; p + 8U <= cLen; p += 8U) {
if (((p & 15U) == 0U) && (p + 64U < cLen)) PreloadGmPtr(tBase + p + 64U);
const uint64_t q0 = t64[(p >> 1) + 0U];
const uint64_t q1 = t64[(p >> 1) + 1U];
const uint64_t q2 = t64[(p >> 1) + 2U];
const uint64_t q3 = t64[(p >> 1) + 3U];
const uint32_t u0 = static_cast<uint32_t>(q0) - cTileBase;
const uint32_t u1 = static_cast<uint32_t>(q0 >> 32) - cTileBase;
const uint32_t u2 = static_cast<uint32_t>(q1) - cTileBase;
const uint32_t u3 = static_cast<uint32_t>(q1 >> 32) - cTileBase;
const uint32_t u4 = static_cast<uint32_t>(q2) - cTileBase;
const uint32_t u5 = static_cast<uint32_t>(q2 >> 32) - cTileBase;
const uint32_t u6 = static_cast<uint32_t>(q3) - cTileBase;
const uint32_t u7 = static_cast<uint32_t>(q3 >> 32) - cTileBase;
++localCnt[(u0 < tileLen) ? u0 : 8192U];
++localCnt[(u1 < tileLen) ? u1 : 8192U];
++localCnt[(u2 < tileLen) ? u2 : 8192U];
++localCnt[(u3 < tileLen) ? u3 : 8192U];
++localCnt[(u4 < tileLen) ? u4 : 8192U];
++localCnt[(u5 < tileLen) ? u5 : 8192U];
++localCnt[(u6 < tileLen) ? u6 : 8192U];
++localCnt[(u7 < tileLen) ? u7 : 8192U];
}
}
for (; p < cLen; ++p) {
const uint32_t u = static_cast<uint32_t>(tBase[p]) - cTileBase;
if (u < tileLen) ++localCnt[u];
}
localCnt[8192U] = 0U;
sinceFlush += cLen;
if (sinceFlush >= 28000U) {
FlushLocalCntU16ToUb(localCnt, tileAl, cnt16Ub, cntF32Ub, cntAddI32, countsTileUb);
sinceFlush = 0U;
}
}
}
if (sinceFlush > 0U) {
FlushLocalCntU16ToUb(localCnt, tileAl, cnt16Ub, cntF32Ub, cntAddI32, countsTileUb);
}
SyncVToS();
}
template <typename T>
__aicore__ inline void EvalStreamHugeStripe(
const __gm__ T* xRowGm, const __gm__ int32_t* tRowGm,
int64_t C, int64_t prefixEnd, uint32_t validCount,
int64_t cTileBase, uint32_t tileLen,
float* sBuf, float* wBuf,
__ubuf__ int32_t* countsTileUb,
__ubuf__ float* plusUb, __ubuf__ float* acc0Ub, __ubuf__ float* acc1Ub,
__ubuf__ float* t0Ub, __ubuf__ float* t1Ub, __ubuf__ float* t2Ub, __ubuf__ float* t3Ub,
__ubuf__ int32_t* tTileUb, __ubuf__ float* workUb, __ubuf__ float* tScoreUb,
float& sumAcc, float& sumCorr)
{
for (uint32_t s = 0U; s < tileLen; s += MML_STRIPE_CAP) {
const uint32_t len = MinU32(MML_STRIPE_CAP, tileLen - s);
const uint32_t lenAl = AlignUpU32(len, 64U);
LoadXStripeToPlus<T>(plusUb, reinterpret_cast<__ubuf__ T*>(t3Ub),
xRowGm + cTileBase + static_cast<int64_t>(s), len, lenAl);
VecDupF32(acc0Ub, 0.0f, lenAl);
VecDupF32(acc1Ub, 0.0f, lenAl);
pipe_barrier(PIPE_V);
if (validCount <= MML_TGT_BATCH) {
VecAccumulate4WayStack<true>(plusUb, acc0Ub, acc1Ub, t0Ub, t1Ub, t2Ub, t3Ub,
sBuf, wBuf, validCount, lenAl);
} else if (validCount <= 8192U) {
for (uint32_t off = 0U; off < validCount; off += MML_TGT_BATCH) {
const uint32_t cur = MinU32(MML_TGT_BATCH, validCount - off);
uint32_t q = 0U;
for (; q + 4U <= cur; q += 4U) {
const float sc0 = tScoreUb[off + q + 0U];
const float sc1 = tScoreUb[off + q + 1U];
const float sc2 = tScoreUb[off + q + 2U];
const float sc3 = tScoreUb[off + q + 3U];
sBuf[q + 0U] = sc0;
sBuf[q + 1U] = sc1;
sBuf[q + 2U] = sc2;
sBuf[q + 3U] = sc3;
}
for (; q < cur; ++q) sBuf[q] = tScoreUb[off + q];
VecAccumulate4WayStack<true>(plusUb, acc0Ub, acc1Ub, t0Ub, t1Ub, t2Ub, t3Ub,
sBuf, wBuf, cur, lenAl);
}
} else {
for (int64_t p = 0; p < prefixEnd; p += MML_TGT_TILE) {
const uint32_t sz = static_cast<uint32_t>(MinI64(MML_TGT_TILE, prefixEnd - p));
RawLoad1D<int32_t>(tTileUb, tRowGm + p, sz * 4U);
SyncMTE2ToS();
uint32_t chunkN = 0U;
for (uint32_t i = 0U; i < sz; ++i) {
const int64_t lbl = static_cast<int64_t>(tTileUb[i]);
if (lbl >= 0 && lbl < C) {
sBuf[chunkN++] = -LoadScalarX<T>(xRowGm, lbl);
if (chunkN == MML_TGT_BATCH) {
VecAccumulate4WayStack<true>(plusUb, acc0Ub, acc1Ub, t0Ub, t1Ub, t2Ub, t3Ub,
sBuf, wBuf, chunkN, lenAl);
chunkN = 0U;
}
}
}
if (chunkN > 0U) {
VecAccumulate4WayStack<true>(plusUb, acc0Ub, acc1Ub, t0Ub, t1Ub, t2Ub, t3Ub,
sBuf, wBuf, chunkN, lenAl);
}
SyncSToMTE2();
}
}
VecBuildMaskAndMulAcc(acc0Ub, acc1Ub, t2Ub, countsTileUb + s, len, lenAl);
const float stSum = VecReduceSumStripe(workUb, acc0Ub, lenAl);
KahanAdd(sumAcc, sumCorr, stSum);
}
}
template <typename T>
__aicore__ inline void FlushLblChunkToScoreUb(
const __gm__ T* xRowGm, const int32_t* lblChunk, uint32_t n,
__ubuf__ float* tScoreUb, float* sBuf, uint32_t& validCount)
{
const uint32_t pre0 = MinU32(8U, n);
for (uint32_t q = 0U; q < pre0; ++q) {
PreloadGmPtr(xRowGm + static_cast<int64_t>(lblChunk[q]));
}
for (uint32_t q = 0U; q < n; ++q) {
if (q + 8U < n) {
PreloadGmPtr(xRowGm + static_cast<int64_t>(lblChunk[q + 8U]));
}
if (validCount < 8192U) {
const float sc = -LoadScalarX<T>(xRowGm, static_cast<int64_t>(lblChunk[q]));
tScoreUb[validCount] = sc;
if (validCount < MML_TGT_BATCH) sBuf[validCount] = sc;
}
++validCount;
}
}
template <typename T>
static __attribute__((noinline)) __aicore__ void RunStreamHugeSubMode2Sorted(
const __gm__ T* xGm, const __gm__ int32_t* tGm, __gm__ T* yGm, __gm__ int32_t* cGm,
GM_ADDR userWs, const __gm__ MultilabelMarginLossTilingData* td,
uint32_t reduction, bool needSeam, uint32_t blocks, uint32_t blk,
int64_t N, int64_t C, int64_t K)
{
const uint32_t P = td->paramA;
const int64_t sliceAl = static_cast<int64_t>(td->paramB);
const uint32_t row = blk / P;
const uint32_t part = blk % P;
const uint32_t C32 = static_cast<uint32_t>(C);
const int64_t tileCap = static_cast<int64_t>(td->tileCap);
__gm__ float* wsFloatGm = reinterpret_cast<__gm__ float*>(userWs);
__gm__ int64_t* wsI64Gm = reinterpret_cast<__gm__ int64_t*>(userWs);
const uint32_t lossWsBytes = AlignUpU32(blocks * 32U, 32U);
const uint32_t seamWsBytes = needSeam ? (blocks * 64U) : 0U;
const uint32_t sampleWsBytes = AlignUpU32(blocks * 64U, 32U);
__gm__ int32_t* wsSeamGm = reinterpret_cast<__gm__ int32_t*>(userWs + lossWsBytes);
__gm__ float* wsSampleGm = reinterpret_cast<__gm__ float*>(userWs + lossWsBytes + seamWsBytes);
const uint32_t phaseSlots = blocks + 1U;
__gm__ uint32_t* wsSyncBase = reinterpret_cast<__gm__ uint32_t*>(userWs + lossWsBytes + seamWsBytes + sampleWsBytes);
__gm__ uint32_t* wsSyncP1 = wsSyncBase;
__gm__ uint32_t* wsSyncP2 = wsSyncBase + phaseSlots * 8U;
__gm__ uint32_t* wsSyncP3 = wsSyncBase + 2U * phaseSlots * 8U;
__gm__ uint32_t* wsSyncP4 = wsSyncBase + 3U * phaseSlots * 8U;
const uint64_t tokLo = td->pad2;
const uint64_t tokHi = td->pad3;
const int64_t rowGmStart = static_cast<int64_t>(row) * C;
const int64_t rowGmEnd = rowGmStart + C;
const int64_t gStart = (part == 0U)
? rowGmStart
: MinI64(rowGmEnd, AlignUpI64(rowGmStart + static_cast<int64_t>(part) * sliceAl, 8));
const int64_t gEnd = (part + 1U == P)
? rowGmEnd
: MinI64(rowGmEnd, AlignUpI64(rowGmStart + static_cast<int64_t>(part + 1U) * sliceAl, 8));
const int64_t myLen = (gStart < gEnd) ? (gEnd - gStart) : 0;
const __gm__ T* xRowGm = xGm + rowGmStart;
const __gm__ int32_t* tRowGm = tGm + static_cast<int64_t>(row) * K;
const int64_t kBeg = (K * static_cast<int64_t>(part)) / static_cast<int64_t>(P);
const int64_t kEnd = (K * static_cast<int64_t>(part + 1U)) / static_cast<int64_t>(P);
const int64_t foundNeg = FindFirstNegL1D(tRowGm, kBeg, kEnd);
const int64_t localNeg = (foundNeg < kEnd) ? foundNeg : K;
__ubuf__ int64_t* negUb = UbPtr<int64_t>(163840U);
negUb[0] = localNeg;
SyncSToMTE3();
RawStore1D<int64_t>(wsI64Gm + blk * 4U, negUb, 32U);
SoftBarrierPhase(wsSyncP1, UbPtr<uint32_t>(172032U), blk, blocks, tokLo ^ 0x11111111ULL, tokHi);
RawLoad1D<int64_t>(negUb, wsI64Gm + static_cast<int64_t>(row * P) * 4, P * 32U);
SyncMTE2ToS();
int64_t prefixEnd = K;
for (uint32_t q = 0U; q < P; ++q) {
const int64_t v = negUb[q * 4U];
if (v < prefixEnd) prefixEnd = v;
}
__ubuf__ int32_t* countsTileUb = UbPtr<int32_t>(0U);
__ubuf__ int32_t* seamTmpUb    = UbPtr<int32_t>(163840U);
__ubuf__ float*   sampOutUb    = UbPtr<float>(164096U);
alignas(8) uint16_t localCnt[8193];
const bool usePipeVFilter = (P >= 4U);
if (myLen == 0) {
if (needSeam) {
StoreCountsSeamSafe(cGm, countsTileUb, gStart, 0U, true, wsSeamGm + blk * 16U, seamTmpUb, 0U);
}
const float fallbackK = LoadScalarX<T>(xRowGm, 0);
for (uint32_t q = 0U; q < 16U; ++q) sampOutUb[q] = fallbackK;
} else if (myLen <= tileCap) {
const uint32_t tileLen = static_cast<uint32_t>(myLen);
const uint32_t myCStart = static_cast<uint32_t>(gStart - rowGmStart);
BuildCountsTileFast(tRowGm, prefixEnd, myCStart, tileLen, usePipeVFilter, countsTileUb, localCnt);
for (uint32_t q = 0U; q < 16U; ++q) {
const uint32_t off = (q * tileLen) >> 4;
const int32_t cj = countsTileUb[off];
const float xj = LoadScalarX<T>(xRowGm, static_cast<int64_t>(myCStart + off));
sampOutUb[q] = (cj == 0) ? (xj + 1.0f) : xj;
}
StoreCountsSeamSafe(cGm, countsTileUb, gStart, tileLen, needSeam, wsSeamGm + blk * 16U, seamTmpUb, 0U);
} else {
int32_t blkHeadBuf[8] = {0, 0, 0, 0, 0, 0, 0, 0};
int32_t blkTailBuf[8] = {0, 0, 0, 0, 0, 0, 0, 0};
const int64_t alStart = AlignUpI64(gStart, 8);
const int64_t alEnd = gEnd & ~7LL;
const uint32_t blkHeadCnt = needSeam ? static_cast<uint32_t>(alStart - gStart) : 0U;
const uint32_t blkTailCnt = needSeam ? static_cast<uint32_t>(gEnd - alEnd) : 0U;
uint32_t sampWritten = 0U;
int64_t curGm = gStart;
while (curGm < gEnd) {
const int64_t tileEnd = (needSeam && curGm == gStart && blkHeadCnt > 0U)
? MinI64(gEnd, alStart + tileCap - 8)
: MinI64(gEnd, curGm + tileCap);
const uint32_t tileLen = static_cast<uint32_t>(tileEnd - curGm);
const uint32_t cTileBase = static_cast<uint32_t>(curGm - rowGmStart);
BuildCountsTileFast(tRowGm, prefixEnd, cTileBase, tileLen, usePipeVFilter, countsTileUb, localCnt);
while (sampWritten < 16U) {
const int64_t sPos = gStart + ((static_cast<int64_t>(sampWritten) * myLen) >> 4);
if (sPos >= tileEnd) break;
const uint32_t off = static_cast<uint32_t>(sPos - curGm);
const int32_t cj = countsTileUb[off];
const float xj = LoadScalarX<T>(xRowGm, static_cast<int64_t>(cTileBase + off));
sampOutUb[sampWritten++] = (cj == 0) ? (xj + 1.0f) : xj;
}
if (!needSeam) {
SyncSToMTE3();
RawStore1D<int32_t>(cGm + curGm, countsTileUb, tileLen * 4U);
SyncMTE3ToS();
SyncMTE3ToV();
} else {
uint32_t dropHead = 0U, dropTail = 0U;
if (curGm == gStart && blkHeadCnt > 0U) {
for (uint32_t i = 0U; i < blkHeadCnt; ++i) blkHeadBuf[i] = countsTileUb[i];
dropHead = blkHeadCnt;
}
if (tileEnd == gEnd && blkTailCnt > 0U) {
for (uint32_t i = 0U; i < blkTailCnt; ++i) blkTailBuf[i] = countsTileUb[tileLen - blkTailCnt + i];
dropTail = blkTailCnt;
}
const uint32_t wLen = tileLen - dropHead - dropTail;
if (wLen > 0U) {
if (dropHead > 0U) {
uint32_t i = 0U;
for (; i + 8U <= wLen; i += 8U) {
const int32_t v0 = countsTileUb[i + dropHead + 0U], v1 = countsTileUb[i + dropHead + 1U];
const int32_t v2 = countsTileUb[i + dropHead + 2U], v3 = countsTileUb[i + dropHead + 3U];
const int32_t v4 = countsTileUb[i + dropHead + 4U], v5 = countsTileUb[i + dropHead + 5U];
const int32_t v6 = countsTileUb[i + dropHead + 6U], v7 = countsTileUb[i + dropHead + 7U];
countsTileUb[i+0U]=v0; countsTileUb[i+1U]=v1; countsTileUb[i+2U]=v2; countsTileUb[i+3U]=v3;
countsTileUb[i+4U]=v4; countsTileUb[i+5U]=v5; countsTileUb[i+6U]=v6; countsTileUb[i+7U]=v7;
}
for (; i < wLen; ++i) countsTileUb[i] = countsTileUb[i + dropHead];
}
SyncSToMTE3();
RawStore1D<int32_t>(cGm + curGm + static_cast<int64_t>(dropHead), countsTileUb, wLen * 4U);
SyncMTE3ToS();
SyncMTE3ToV();
}
}
curGm = tileEnd;
}
if (needSeam) {
for (uint32_t i = 0U; i < blkHeadCnt; ++i) seamTmpUb[i] = blkHeadBuf[i];
for (uint32_t i = 0U; i < blkTailCnt; ++i) seamTmpUb[8U + i] = blkTailBuf[i];
seamTmpUb[7] = static_cast<int32_t>(blkHeadCnt);
seamTmpUb[15] = static_cast<int32_t>(blkTailCnt);
SyncSToMTE3();
RawStore1D<int32_t>(wsSeamGm + blk * 16U, seamTmpUb, 64U);
SyncMTE3ToS();
}
}
SyncSToMTE3();
RawStore1D<float>(wsSampleGm + blk * 16U, sampOutUb, 64U);
SoftBarrierPhase(wsSyncP2, UbPtr<uint32_t>(172032U), blk, blocks, tokLo ^ 0x22222222ULL, tokHi);
if (blk == 0U && needSeam) {
__ubuf__ int32_t* allSeamsUb = UbPtr<int32_t>(0U);
__ubuf__ int32_t* stageUb = UbPtr<int32_t>(8192U);
RawLoad1D<int32_t>(allSeamsUb, wsSeamGm, blocks * 64U);
SyncMTE2ToS();
int64_t starts[64];
int64_t ends[64];
bool allGe8 = true;
for (uint32_t b = 0U; b < blocks; ++b) {
const uint32_t br = b / P;
const uint32_t bp = b % P;
const int64_t rGmS = static_cast<int64_t>(br) * C;
const int64_t rGmE = rGmS + C;
const int64_t gs = (bp == 0U)
? rGmS
: MinI64(rGmE, AlignUpI64(rGmS + static_cast<int64_t>(bp) * sliceAl, 8));
const int64_t ge = (bp + 1U == P)
? rGmE
: MinI64(rGmE, AlignUpI64(rGmS + static_cast<int64_t>(bp + 1U) * sliceAl, 8));
if (gs >= ge) { starts[b] = 0; ends[b] = 0; }
else { if (ge - gs < 8) allGe8 = false; starts[b] = gs; ends[b] = ge; }
}
StitchSeamsBatchCore0(cGm, allSeamsUb, blocks, starts, ends, allGe8, stageUb);
}
if (part == 0U) {
const uint32_t nSamp = P * 16U;
__ubuf__ float* sampUb = UbPtr<float>(16384U);
__ubuf__ int32_t* dummyIdx = UbPtr<int32_t>(24576U);
__ubuf__ float* bufA = UbPtr<float>(32768U);
__ubuf__ float* bufB = UbPtr<float>(65536U);
__ubuf__ float* pivOutUb = UbPtr<float>(98304U);
RawLoad1D<float>(sampUb, wsSampleGm + row * P * 16U, nSamp * 4U);
SyncMTE2ToS();
SortFloatSamplesDesc(sampUb, nSamp, dummyIdx, bufA, bufB);
for (uint32_t q = 0U; q + 1U < P; ++q) {
pivOutUb[q] = sampUb[((q + 1U) * nSamp) / P];
}
SyncSToMTE3();
RawStore1D<float>(wsSampleGm + row * P * 16U, pivOutUb, AlignUpU32((P - 1U) * 4U, 32U));
}
SoftBarrierPhase(wsSyncP3, UbPtr<uint32_t>(172032U), blk, blocks, tokLo ^ 0x33333333ULL, tokHi);
AbelMonoid myMonoid{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
if (prefixEnd > 0) {
__ubuf__ float* pivUb = UbPtr<float>(180736U);
RawLoad1D<float>(pivUb, wsSampleGm + row * P * 16U, AlignUpU32((P - 1U) * 4U, 32U));
SyncMTE2ToS();
const bool hasHi = (part > 0U);
const bool hasLo = (part + 1U < P);
const float hiVal = hasHi ? pivUb[part - 1U] : 0.0f;
const float loVal = hasLo ? pivUb[part] : 0.0f;
myMonoid = EvalIntervalAbel<T>(xRowGm, cGm + rowGmStart, C32, loVal, hiVal, hasLo, hasHi, false);
}
__ubuf__ float* monOutUb = UbPtr<float>(180736U);
monOutUb[0] = myMonoid.N;
monOutUb[1] = myMonoid.W;
monOutUb[2] = myMonoid.kMax;
monOutUb[3] = myMonoid.kMin;
monOutUb[4] = myMonoid.sNW;
monOutUb[5] = myMonoid.sN;
monOutUb[6] = myMonoid.sW;
monOutUb[7] = myMonoid.hasAny;
SyncSToMTE3();
RawStore1D<float>(wsFloatGm + blk * 8U, monOutUb, 32U);
if (SoftFanInCore0(wsSyncP4, wsSyncBase, 4U * phaseSlots, UbPtr<uint32_t>(163840U), blk, blocks, tokLo ^ 0x44444444ULL, tokHi)) {
__ubuf__ float* wsReadUb = UbPtr<float>(0U);
__ubuf__ T* yOutCore0Ub = UbPtr<T>(8192U);
RawLoad1D<float>(wsReadUb, wsFloatGm, blocks * 32U);
SyncMTE2ToS();
const float invC = 1.0f / static_cast<float>(C);
float totalSum = 0.0f, totalCorr = 0.0f;
for (uint32_t r = 0U; r < static_cast<uint32_t>(N); ++r) {
AbelMonoid acc{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
for (uint32_t q = 0U; q < P; ++q) {
const uint32_t off = (r * P + q) * 8U;
AbelMonoid m;
m.N = wsReadUb[off + 0U];
m.W = wsReadUb[off + 1U];
m.kMax = wsReadUb[off + 2U];
m.kMin = wsReadUb[off + 3U];
m.sNW = wsReadUb[off + 4U];
m.sN = wsReadUb[off + 5U];
m.sW = wsReadUb[off + 6U];
m.hasAny = wsReadUb[off + 7U];
acc = CombineAbelMonoid(acc, m);
}
const float rLoss = acc.sNW * invC;
if (reduction == 0U) StoreScalarYUb<T>(yOutCore0Ub, r, rLoss);
else KahanAdd(totalSum, totalCorr, rLoss);
}
if (reduction != 0U) {
if (reduction == 1U) totalSum /= static_cast<float>(static_cast<int32_t>(N));
StoreScalarYUb<T>(yOutCore0Ub, 0U, totalSum);
}
const uint32_t yBytes = (reduction == 0U ? static_cast<uint32_t>(N) : 1U) *
static_cast<uint32_t>(sizeof(T));
SyncSToMTE3();
RawStore1D<T>(yGm, yOutCore0Ub, yBytes);
pipe_barrier(PIPE_ALL);
}
}
template <typename T>
static __attribute__((noinline)) __aicore__ float EvalStreamHugeRowSorted(
const __gm__ T* xRowGm, const __gm__ int32_t* tRowGm, __gm__ int32_t* cGm,
int64_t r, int64_t C, int64_t K, int64_t tileCap, bool needSeam,
__gm__ int32_t* wsSeamGm, uint16_t* localCnt)
{
const uint32_t C32 = static_cast<uint32_t>(C);
const int64_t prefixEnd = FindFirstNegL1D(tRowGm, 0, K);
__ubuf__ int32_t* countsTileUb = UbPtr<int32_t>(0U);
__ubuf__ int32_t* seamTmpUb    = UbPtr<int32_t>(163840U);
__ubuf__ float*   sampUb       = UbPtr<float>(164096U);
int32_t rowHeadBuf[8] = {0, 0, 0, 0, 0, 0, 0, 0};
int32_t rowTailBuf[8] = {0, 0, 0, 0, 0, 0, 0, 0};
const int64_t rowGmStart = r * C;
const int64_t rowGmEnd = (r + 1) * C;
const int64_t rowAlStart = AlignUpI64(rowGmStart, 8);
const int64_t rowAlEnd = rowGmEnd & ~7LL;
const uint32_t rowHeadCnt = needSeam ? static_cast<uint32_t>(rowAlStart - rowGmStart) : 0U;
const uint32_t rowTailCnt = needSeam ? static_cast<uint32_t>(rowGmEnd - rowAlEnd) : 0U;
uint32_t sampWritten = 0U;
int64_t curGm = rowGmStart;
while (curGm < rowGmEnd) {
const int64_t tileEnd = (needSeam && curGm == rowGmStart && rowHeadCnt > 0U)
? MinI64(rowGmEnd, rowAlStart + tileCap - 8)
: MinI64(rowGmEnd, curGm + tileCap);
const uint32_t tileLen = static_cast<uint32_t>(tileEnd - curGm);
const uint32_t cTileBase = static_cast<uint32_t>(curGm - rowGmStart);
BuildCountsTileFast(tRowGm, prefixEnd, cTileBase, tileLen, false, countsTileUb, localCnt);
if (prefixEnd > 0) {
while (sampWritten < 128U) {
const int64_t sPos = rowGmStart + ((static_cast<int64_t>(sampWritten) * C) >> 7);
if (sPos >= tileEnd) break;
const uint32_t off = static_cast<uint32_t>(sPos - curGm);
const int32_t cj = countsTileUb[off];
const float xj = LoadScalarX<T>(xRowGm, static_cast<int64_t>(cTileBase + off));
sampUb[sampWritten++] = (cj == 0) ? (xj + 1.0f) : xj;
}
}
if (!needSeam) {
SyncSToMTE3();
RawStore1D<int32_t>(cGm + curGm, countsTileUb, tileLen * 4U);
SyncMTE3ToS();
SyncMTE3ToV();
} else {
uint32_t dropHead = 0U, dropTail = 0U;
if (curGm == rowGmStart && rowHeadCnt > 0U) {
for (uint32_t i = 0U; i < rowHeadCnt; ++i) rowHeadBuf[i] = countsTileUb[i];
dropHead = rowHeadCnt;
}
if (tileEnd == rowGmEnd && rowTailCnt > 0U) {
for (uint32_t i = 0U; i < rowTailCnt; ++i) rowTailBuf[i] = countsTileUb[tileLen - rowTailCnt + i];
dropTail = rowTailCnt;
}
const uint32_t wLen = tileLen - dropHead - dropTail;
if (wLen > 0U) {
if (dropHead > 0U) {
uint32_t i = 0U;
for (; i + 8U <= wLen; i += 8U) {
const int32_t v0 = countsTileUb[i + dropHead + 0U], v1 = countsTileUb[i + dropHead + 1U];
const int32_t v2 = countsTileUb[i + dropHead + 2U], v3 = countsTileUb[i + dropHead + 3U];
const int32_t v4 = countsTileUb[i + dropHead + 4U], v5 = countsTileUb[i + dropHead + 5U];
const int32_t v6 = countsTileUb[i + dropHead + 6U], v7 = countsTileUb[i + dropHead + 7U];
countsTileUb[i+0U]=v0; countsTileUb[i+1U]=v1; countsTileUb[i+2U]=v2; countsTileUb[i+3U]=v3;
countsTileUb[i+4U]=v4; countsTileUb[i+5U]=v5; countsTileUb[i+6U]=v6; countsTileUb[i+7U]=v7;
}
for (; i < wLen; ++i) countsTileUb[i] = countsTileUb[i + dropHead];
}
SyncSToMTE3();
RawStore1D<int32_t>(cGm + curGm + static_cast<int64_t>(dropHead), countsTileUb, wLen * 4U);
SyncMTE3ToS();
SyncMTE3ToV();
}
}
curGm = tileEnd;
}
if (needSeam) {
for (uint32_t i = 0U; i < rowHeadCnt; ++i) seamTmpUb[i] = rowHeadBuf[i];
for (uint32_t i = 0U; i < rowTailCnt; ++i) seamTmpUb[8U + i] = rowTailBuf[i];
seamTmpUb[7] = static_cast<int32_t>(rowHeadCnt);
seamTmpUb[15] = static_cast<int32_t>(rowTailCnt);
SyncSToMTE3();
RawStore1D<int32_t>(wsSeamGm + r * 16, seamTmpUb, 64U);
SyncMTE3ToS();
}
if (prefixEnd == 0) return 0.0f;
pipe_barrier(PIPE_ALL);
SortFloatSamplesDesc(sampUb, 128U, UbPtr<int32_t>(24576U), UbPtr<float>(32768U), UbPtr<float>(65536U));
uint32_t nBkt = (C32 + 3071U) / 3072U;
if (nBkt < 3U) nBkt = 3U;
if (nBkt > 16U) nBkt = 16U;
float piv[16];
for (uint32_t q = 0U; q + 1U < nBkt; ++q) {
piv[q] = sampUb[((q + 1U) * 128U) / nBkt];
}
BuildOffRamp4096(UbPtr<int32_t>(98304U));
AbelMonoid acc{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
for (uint32_t b = 0U; b < nBkt; ++b) {
const bool hasHi = (b > 0U);
const bool hasLo = (b + 1U < nBkt);
const float hiVal = hasHi ? piv[b - 1U] : 0.0f;
const float loVal = hasLo ? piv[b] : 0.0f;
const AbelMonoid sub = EvalIntervalAbel<T>(
xRowGm, cGm + rowGmStart, C32, loVal, hiVal, hasLo, hasHi, true,
needSeam ? rowHeadBuf : nullptr, rowHeadCnt,
needSeam ? rowTailBuf : nullptr, rowTailCnt);
acc = CombineAbelMonoid(acc, sub);
}
return acc.sNW;
}
template <typename T>
__aicore__ inline void RunStreamHuge(
GM_ADDR xAddr, GM_ADDR tAddr, GM_ADDR yAddr, GM_ADDR cAddr, GM_ADDR workspace,
const __gm__ MultilabelMarginLossTilingData* td)
{
const uint32_t meta0 = td->meta0;
const uint32_t reduction = meta0 & 3U;
const uint32_t subMode = (meta0 >> 2) & 0xFU;
const bool multiCore = (subMode != 0U);
const bool needSeam = ((meta0 >> 7) & 1U) != 0U;
const uint32_t blocks = td->blockDim;
const uint32_t blk = static_cast<uint32_t>(GetBlockIdx());
const int64_t N = td->rows64;
const int64_t C = td->classes64;
const int64_t K = td->targetW64;
const int64_t tileCap = static_cast<int64_t>(td->tileCap);
const __gm__ T* xGm = reinterpret_cast<const __gm__ T*>(xAddr);
const __gm__ int32_t* tGm = reinterpret_cast<const __gm__ int32_t*>(tAddr);
__gm__ T* yGm = reinterpret_cast<__gm__ T*>(yAddr);
__gm__ int32_t* cGm = reinterpret_cast<__gm__ int32_t*>(cAddr);
if (subMode == 2U) {
const uint32_t P = td->paramA;
const uint32_t denseProbe = (P >= 8U) ? 128U : 64U;
bool anyDenseRow = false;
if (C <= 8000000LL) {
for (int64_t rr = 0; rr < N; ++rr) {
if (IsRowDenseProbe(tGm + rr * K, K, denseProbe)) { anyDenseRow = true; break; }
}
}
if (anyDenseRow) {
GM_ADDR userWs = GetUserWorkspace(workspace);
RunStreamHugeSubMode2Sorted<T>(xGm, tGm, yGm, cGm, userWs, td,
reduction, needSeam, blocks, blk, N, C, K);
return;
}
__ubuf__ int32_t* countsTileUb = UbPtr<int32_t>(0U);
__ubuf__ float*   plusUb       = UbPtr<float>(32768U);
__ubuf__ float*   acc0Ub       = UbPtr<float>(40960U);
__ubuf__ float*   acc1Ub       = UbPtr<float>(49152U);
__ubuf__ float*   t0Ub         = UbPtr<float>(57344U);
__ubuf__ float*   t1Ub         = UbPtr<float>(65536U);
__ubuf__ float*   t2Ub         = UbPtr<float>(73728U);
__ubuf__ float*   t3Ub         = UbPtr<float>(81920U);
__ubuf__ int32_t* tTileUb      = UbPtr<int32_t>(90112U);
__ubuf__ float*   workUb       = UbPtr<float>(98304U);
__ubuf__ int32_t* seamTmpUb    = UbPtr<int32_t>(98560U);
__ubuf__ int32_t* tLblUb       = UbPtr<int32_t>(106496U);
__ubuf__ float*   tScoreUb     = UbPtr<float>(139264U);
float sBuf[MML_TGT_BATCH];
float wBuf[MML_TGT_BATCH];
const int64_t sliceAl = static_cast<int64_t>(td->paramB);
const uint32_t row = blk / P;
const uint32_t part = blk % P;
GM_ADDR userWs = GetUserWorkspace(workspace);
__gm__ float* wsFloatGm = reinterpret_cast<__gm__ float*>(userWs);
const uint32_t lossWsBytes = AlignUpU32(blocks * 32U, 32U);
const uint32_t seamWsBytesSh2 = needSeam ? (blocks * 64U) : 0U;
const uint32_t sampleWsBytesSh2 = AlignUpU32(blocks * 64U, 32U);
__gm__ int32_t* wsSeamGm = reinterpret_cast<__gm__ int32_t*>(userWs + lossWsBytes);
const int64_t rowGmStart = static_cast<int64_t>(row) * C;
const int64_t rowGmEnd = rowGmStart + C;
const int64_t gStart = (part == 0U)
? rowGmStart
: MinI64(rowGmEnd, AlignUpI64(rowGmStart + static_cast<int64_t>(part) * sliceAl, 8));
const int64_t gEnd = (part + 1U == P)
? rowGmEnd
: MinI64(rowGmEnd, AlignUpI64(rowGmStart + static_cast<int64_t>(part + 1U) * sliceAl, 8));
const int64_t myLen = (gStart < gEnd) ? (gEnd - gStart) : 0;
float partialSum = 0.0f;
float partialCorr = 0.0f;
if (myLen == 0) {
if (needSeam) {
StoreCountsSeamSafe(cGm, countsTileUb, gStart, 0U, true, wsSeamGm + blk * 16U, seamTmpUb, 0U);
}
} else {
const __gm__ T* xRowGm = xGm + rowGmStart;
const __gm__ int32_t* tRowGm = tGm + static_cast<int64_t>(row) * K;
const int64_t myCStart = gStart - rowGmStart;
const int64_t myCEnd = gEnd - rowGmStart;
if (myLen <= tileCap) {
const uint32_t tileLen = static_cast<uint32_t>(myLen);
const uint32_t tileAl = AlignUpU32(tileLen, 64U);
VecDupI32(countsTileUb, 0, tileAl);
SyncVToS();
int64_t prefixEnd = 0;
uint32_t validCount = 0U;
int32_t lblChunk[128];
uint32_t chunkLen = 0U;
const uint32_t kFast = static_cast<uint32_t>(MinI64(K, 2048));
PreloadGmBounded(tRowGm, MinU32(kFast * 4U, 256U));
bool stop = false;
for (uint32_t p = 0U; p < kFast; ++p) {
if (((p & 15U) == 0U) && (p + 64U < kFast)) PreloadGmPtr(tRowGm + p + 64U);
const int32_t lbl = tRowGm[p];
if (lbl < 0) { prefixEnd = static_cast<int64_t>(p); stop = true; break; }
const int64_t lbl64 = static_cast<int64_t>(lbl);
if (lbl64 < C) {
if (lbl64 >= myCStart && lbl64 < myCEnd) countsTileUb[lbl64 - myCStart] += 1;
if (validCount + chunkLen < 8192U) {
lblChunk[chunkLen++] = lbl;
if (chunkLen == 128U) {
FlushLblChunkToScoreUb<T>(xRowGm, lblChunk, chunkLen, tScoreUb, sBuf, validCount);
chunkLen = 0U;
}
} else {
++validCount;
}
}
}
if (chunkLen > 0U) {
FlushLblChunkToScoreUb<T>(xRowGm, lblChunk, chunkLen, tScoreUb, sBuf, validCount);
chunkLen = 0U;
}
if (!stop) prefixEnd = kFast;
if (!stop && K > 2048) {
for (int64_t p = 2048; p < K; p += MML_TGT_TILE) {
const uint32_t sz = static_cast<uint32_t>(MinI64(MML_TGT_TILE, K - p));
RawLoad1D<int32_t>(tTileUb, tRowGm + p, sz * 4U);
SyncMTE2ToS();
for (uint32_t i = 0U; i < sz; ++i) {
const int32_t lbl = tTileUb[i];
if (lbl < 0) { prefixEnd = p + static_cast<int64_t>(i); stop = true; break; }
const int64_t lbl64 = static_cast<int64_t>(lbl);
if (lbl64 < C) {
if (lbl64 >= myCStart && lbl64 < myCEnd) countsTileUb[lbl64 - myCStart] += 1;
if (validCount + chunkLen < 8192U) {
lblChunk[chunkLen++] = lbl;
if (chunkLen == 128U) {
FlushLblChunkToScoreUb<T>(xRowGm, lblChunk, chunkLen, tScoreUb, sBuf, validCount);
chunkLen = 0U;
}
} else {
++validCount;
}
}
}
if (chunkLen > 0U) {
FlushLblChunkToScoreUb<T>(xRowGm, lblChunk, chunkLen, tScoreUb, sBuf, validCount);
chunkLen = 0U;
}
SyncSToMTE2();
if (stop) break;
prefixEnd = p + static_cast<int64_t>(sz);
}
}
if (validCount > 0U) {
SyncSToV();
EvalStreamHugeStripe<T>(
xRowGm, tRowGm, C, prefixEnd, validCount, myCStart, tileLen,
sBuf, wBuf, countsTileUb, plusUb, acc0Ub, acc1Ub,
t0Ub, t1Ub, t2Ub, t3Ub, tTileUb, workUb, tScoreUb,
partialSum, partialCorr);
}
StoreCountsSeamSafe(cGm, countsTileUb, gStart, tileLen,
needSeam, wsSeamGm + blk * 16U, seamTmpUb, 0U);
} else {
int64_t prefixEnd = 0;
uint32_t validCount = 0U;
for (int64_t p = 0; p < K; p += MML_TGT_TILE) {
const uint32_t sz = static_cast<uint32_t>(MinI64(MML_TGT_TILE, K - p));
RawLoad1D<int32_t>(tTileUb, tRowGm + p, sz * 4U);
SyncMTE2ToS();
bool stop = false;
for (uint32_t i = 0U; i < sz; ++i) {
const int32_t lbl = tTileUb[i];
if (lbl < 0) { prefixEnd = p + static_cast<int64_t>(i); stop = true; break; }
const int64_t lbl64 = static_cast<int64_t>(lbl);
if (lbl64 < C) {
if (validCount < 8192U) {
const float sc = -LoadScalarX<T>(xRowGm, lbl64);
tLblUb[validCount] = lbl;
tScoreUb[validCount] = sc;
if (validCount < MML_TGT_BATCH) sBuf[validCount] = sc;
}
++validCount;
}
}
SyncSToMTE2();
if (stop) break;
prefixEnd = p + static_cast<int64_t>(sz);
}
int32_t blkHeadBuf[8] = {0, 0, 0, 0, 0, 0, 0, 0};
int32_t blkTailBuf[8] = {0, 0, 0, 0, 0, 0, 0, 0};
const int64_t alStart = AlignUpI64(gStart, 8);
const int64_t alEnd = gEnd & ~7LL;
const uint32_t blkHeadCnt = needSeam ? static_cast<uint32_t>(alStart - gStart) : 0U;
const uint32_t blkTailCnt = needSeam ? static_cast<uint32_t>(gEnd - alEnd) : 0U;
int64_t curGm = gStart;
while (curGm < gEnd) {
const int64_t tileEnd = (needSeam && curGm == gStart && blkHeadCnt > 0U)
? MinI64(gEnd, alStart + tileCap - 8)
: MinI64(gEnd, curGm + tileCap);
const uint32_t tileLen = static_cast<uint32_t>(tileEnd - curGm);
const uint32_t tileAl = AlignUpU32(tileLen, 64U);
const int64_t cTileBase = curGm - rowGmStart;
VecDupI32(countsTileUb, 0, tileAl);
SyncVToS();
if (validCount > 0U) {
if (validCount <= 8192U) {
for (uint32_t i = 0U; i < validCount; ++i) {
const int64_t lbl64 = static_cast<int64_t>(tLblUb[i]);
if (lbl64 >= cTileBase && lbl64 < cTileBase + static_cast<int64_t>(tileLen)) {
countsTileUb[lbl64 - cTileBase] += 1;
}
}
} else {
for (int64_t p = 0; p < prefixEnd; p += MML_TGT_TILE) {
const uint32_t sz = static_cast<uint32_t>(MinI64(MML_TGT_TILE, prefixEnd - p));
RawLoad1D<int32_t>(tTileUb, tRowGm + p, sz * 4U);
SyncMTE2ToS();
for (uint32_t i = 0U; i < sz; ++i) {
const int64_t lbl64 = static_cast<int64_t>(tTileUb[i]);
if (lbl64 >= cTileBase && lbl64 < cTileBase + static_cast<int64_t>(tileLen)) {
countsTileUb[lbl64 - cTileBase] += 1;
}
}
SyncSToMTE2();
}
}
SyncSToV();
EvalStreamHugeStripe<T>(
xRowGm, tRowGm, C, prefixEnd, validCount, cTileBase, tileLen,
sBuf, wBuf, countsTileUb, plusUb, acc0Ub, acc1Ub,
t0Ub, t1Ub, t2Ub, t3Ub, tTileUb, workUb, tScoreUb,
partialSum, partialCorr);
}
if (!needSeam) {
SyncSToMTE3();
RawStore1D<int32_t>(cGm + curGm, countsTileUb, tileLen * 4U);
SyncMTE3ToS();
SyncMTE3ToV();
} else {
uint32_t dropHead = 0U, dropTail = 0U;
if (curGm == gStart && blkHeadCnt > 0U) {
for (uint32_t i = 0U; i < blkHeadCnt; ++i) blkHeadBuf[i] = countsTileUb[i];
dropHead = blkHeadCnt;
}
if (tileEnd == gEnd && blkTailCnt > 0U) {
for (uint32_t i = 0U; i < blkTailCnt; ++i) {
blkTailBuf[i] = countsTileUb[tileLen - blkTailCnt + i];
}
dropTail = blkTailCnt;
}
const uint32_t wLen = tileLen - dropHead - dropTail;
if (wLen > 0U) {
if (dropHead > 0U) {
uint32_t i = 0U;
for (; i + 8U <= wLen; i += 8U) {
const int32_t v0 = countsTileUb[i + dropHead + 0U], v1 = countsTileUb[i + dropHead + 1U];
const int32_t v2 = countsTileUb[i + dropHead + 2U], v3 = countsTileUb[i + dropHead + 3U];
const int32_t v4 = countsTileUb[i + dropHead + 4U], v5 = countsTileUb[i + dropHead + 5U];
const int32_t v6 = countsTileUb[i + dropHead + 6U], v7 = countsTileUb[i + dropHead + 7U];
countsTileUb[i+0U]=v0; countsTileUb[i+1U]=v1; countsTileUb[i+2U]=v2; countsTileUb[i+3U]=v3;
countsTileUb[i+4U]=v4; countsTileUb[i+5U]=v5; countsTileUb[i+6U]=v6; countsTileUb[i+7U]=v7;
}
for (; i < wLen; ++i) countsTileUb[i] = countsTileUb[i + dropHead];
}
SyncSToMTE3();
RawStore1D<int32_t>(cGm + curGm + static_cast<int64_t>(dropHead), countsTileUb, wLen * 4U);
SyncMTE3ToS();
SyncMTE3ToV();
}
}
curGm = tileEnd;
}
if (needSeam) {
for (uint32_t i = 0U; i < blkHeadCnt; ++i) seamTmpUb[i] = blkHeadBuf[i];
for (uint32_t i = 0U; i < blkTailCnt; ++i) seamTmpUb[8U + i] = blkTailBuf[i];
seamTmpUb[7] = static_cast<int32_t>(blkHeadCnt);
seamTmpUb[15] = static_cast<int32_t>(blkTailCnt);
SyncSToMTE3();
RawStore1D<int32_t>(wsSeamGm + blk * 16U, seamTmpUb, 64U);
SyncMTE3ToS();
}
}
}
workUb[0] = partialSum;
SyncSToMTE3();
RawStore1D<float>(wsFloatGm + blk * 8U, workUb, 32U);
__gm__ uint32_t* wsSyncBaseSh2 = reinterpret_cast<__gm__ uint32_t*>(
userWs + lossWsBytes + seamWsBytesSh2 + sampleWsBytesSh2);
if (SoftFanInCore0(wsSyncBaseSh2, wsSyncBaseSh2, blocks,
UbPtr<uint32_t>(163840U), blk, blocks, td->pad2, td->pad3)) {
if (needSeam) {
__ubuf__ int32_t* allSeamsUb = UbPtr<int32_t>(0U);
__ubuf__ int32_t* stageUb = UbPtr<int32_t>(8192U);
RawLoad1D<int32_t>(allSeamsUb, wsSeamGm, blocks * 64U);
SyncMTE2ToS();
int64_t starts[64];
int64_t ends[64];
bool allGe8 = true;
for (uint32_t b = 0U; b < blocks; ++b) {
const uint32_t br = b / P;
const uint32_t bp = b % P;
const int64_t rGmS = static_cast<int64_t>(br) * C;
const int64_t rGmE = rGmS + C;
const int64_t gs = (bp == 0U)
? rGmS
: MinI64(rGmE, AlignUpI64(rGmS + static_cast<int64_t>(bp) * sliceAl, 8));
const int64_t ge = (bp + 1U == P)
? rGmE
: MinI64(rGmE, AlignUpI64(rGmS + static_cast<int64_t>(bp + 1U) * sliceAl, 8));
if (gs >= ge) { starts[b] = 0; ends[b] = 0; }
else { if (ge - gs < 8) allGe8 = false; starts[b] = gs; ends[b] = ge; }
}
StitchSeamsBatchCore0(cGm, allSeamsUb, blocks, starts, ends, allGe8, stageUb);
}
__ubuf__ float* wsReadUb = UbPtr<float>(0U);
__ubuf__ T* yOutCore0Ub = UbPtr<T>(8192U);
RawLoad1D<float>(wsReadUb, wsFloatGm, blocks * 32U);
SyncMTE2ToS();
const float invC = 1.0f / static_cast<float>(C);
float totalSum = 0.0f, totalCorr = 0.0f;
float rSum = 0.0f, rCorr = 0.0f;
uint32_t curR = 0U, curP = 0U;
for (uint32_t b = 0U; b < blocks; ++b) {
KahanAdd(rSum, rCorr, wsReadUb[b * 8U]);
++curP;
if (curP == P) {
const float rLoss = rSum * invC;
if (reduction == 0U) StoreScalarYUb<T>(yOutCore0Ub, curR, rLoss);
else KahanAdd(totalSum, totalCorr, rLoss);
rSum = 0.0f;
rCorr = 0.0f;
curP = 0U;
++curR;
}
}
if (reduction != 0U) {
if (reduction == 1U) totalSum /= static_cast<float>(static_cast<int32_t>(N));
StoreScalarYUb<T>(yOutCore0Ub, 0U, totalSum);
}
const uint32_t yBytes = (reduction == 0U ? static_cast<uint32_t>(N) : 1U) *
static_cast<uint32_t>(sizeof(T));
SyncSToMTE3();
RawStore1D<T>(yGm, yOutCore0Ub, yBytes);
pipe_barrier(PIPE_ALL);
}
return;
}
__ubuf__ int32_t* countsTileUb = UbPtr<int32_t>(0U);
__ubuf__ float*   plusUb       = UbPtr<float>(32768U);
__ubuf__ float*   acc0Ub       = UbPtr<float>(40960U);
__ubuf__ float*   acc1Ub       = UbPtr<float>(49152U);
__ubuf__ float*   t0Ub         = UbPtr<float>(57344U);
__ubuf__ float*   t1Ub         = UbPtr<float>(65536U);
__ubuf__ float*   t2Ub         = UbPtr<float>(73728U);
__ubuf__ float*   t3Ub         = UbPtr<float>(81920U);
__ubuf__ int32_t* tTileUb      = UbPtr<int32_t>(90112U);
__ubuf__ float*   workUb       = UbPtr<float>(98304U);
__ubuf__ int32_t* seamTmpUb    = UbPtr<int32_t>(98560U);
__ubuf__ T*       yOutUb       = UbPtr<T>(98816U);
__ubuf__ int32_t* tLblUb       = UbPtr<int32_t>(106496U);
__ubuf__ float*   tScoreUb     = UbPtr<float>(139264U);
float sBuf[MML_TGT_BATCH];
float wBuf[MML_TGT_BATCH];
const int64_t rowsPerBlk = static_cast<int64_t>(td->paramB);
const int64_t rBeg = static_cast<int64_t>(blk) * rowsPerBlk;
const int64_t rEnd = MinI64(N, rBeg + rowsPerBlk);
GM_ADDR userWs = multiCore ? GetUserWorkspace(workspace) : nullptr;
__gm__ float* wsFloatGm = reinterpret_cast<__gm__ float*>(userWs);
const int64_t slotFloats = (reduction == 0U) ? AlignUpI64(rowsPerBlk, 8) : 8;
const int64_t lossWsBytes = AlignUpI64(static_cast<int64_t>(blocks) * slotFloats * 4, 32);
__gm__ int32_t* wsSeamGm = multiCore ? reinterpret_cast<__gm__ int32_t*>(userWs + lossWsBytes) : nullptr;
float blkSum = 0.0f, blkCorr = 0.0f;
const float invC = 1.0f / static_cast<float>(C);
alignas(8) uint16_t rowLocalCnt[8193];
for (int64_t r = rBeg; r < rEnd; ++r) {
const __gm__ T* xRowGm = xGm + r * C;
const __gm__ int32_t* tRowGm = tGm + r * K;
float rowSum = 0.0f, rowCorr = 0.0f;
if (C <= 8000000LL && IsRowDenseProbe(tRowGm, K, 96U)) {
rowSum = EvalStreamHugeRowSorted<T>(xRowGm, tRowGm, cGm, r, C, K, tileCap, needSeam, wsSeamGm, rowLocalCnt);
} else {
int64_t prefixEnd = 0;
uint32_t validCount = 0U;
for (int64_t p = 0; p < K; p += MML_TGT_TILE) {
const uint32_t sz = static_cast<uint32_t>(MinI64(MML_TGT_TILE, K - p));
RawLoad1D<int32_t>(tTileUb, tRowGm + p, sz * 4U);
SyncMTE2ToS();
bool stop = false;
for (uint32_t i = 0U; i < sz; ++i) {
const int32_t lbl = tTileUb[i];
if (lbl < 0) { prefixEnd = p + static_cast<int64_t>(i); stop = true; break; }
const int64_t lbl64 = static_cast<int64_t>(lbl);
if (lbl64 < C) {
if (validCount < 8192U) {
const float sc = -LoadScalarX<T>(xRowGm, lbl64);
tLblUb[validCount] = lbl;
tScoreUb[validCount] = sc;
if (validCount < MML_TGT_BATCH) sBuf[validCount] = sc;
}
++validCount;
}
}
SyncSToMTE2();
if (stop) break;
prefixEnd = p + static_cast<int64_t>(sz);
}
int32_t rowHeadBuf[8] = {0, 0, 0, 0, 0, 0, 0, 0};
int32_t rowTailBuf[8] = {0, 0, 0, 0, 0, 0, 0, 0};
const int64_t rowGmStart = r * C;
const int64_t rowGmEnd = (r + 1) * C;
const int64_t rowAlStart = AlignUpI64(rowGmStart, 8);
const int64_t rowAlEnd = rowGmEnd & ~7LL;
const uint32_t rowHeadCnt = needSeam ? static_cast<uint32_t>(rowAlStart - rowGmStart) : 0U;
const uint32_t rowTailCnt = needSeam ? static_cast<uint32_t>(rowGmEnd - rowAlEnd) : 0U;
int64_t curGm = rowGmStart;
while (curGm < rowGmEnd) {
const int64_t tileEnd = (needSeam && curGm == rowGmStart && rowHeadCnt > 0U)
? MinI64(rowGmEnd, rowAlStart + tileCap - 8)
: MinI64(rowGmEnd, curGm + tileCap);
const uint32_t tileLen = static_cast<uint32_t>(tileEnd - curGm);
const uint32_t tileAl = AlignUpU32(tileLen, 64U);
const int64_t cStart = curGm - rowGmStart;
VecDupI32(countsTileUb, 0, tileAl);
SyncVToS();
if (validCount > 0U) {
if (validCount <= 8192U) {
for (uint32_t i = 0U; i < validCount; ++i) {
const int64_t lbl64 = static_cast<int64_t>(tLblUb[i]);
if (lbl64 >= cStart && lbl64 < cStart + static_cast<int64_t>(tileLen)) {
countsTileUb[lbl64 - cStart] += 1;
}
}
} else {
for (int64_t p = 0; p < prefixEnd; p += MML_TGT_TILE) {
const uint32_t sz = static_cast<uint32_t>(MinI64(MML_TGT_TILE, prefixEnd - p));
RawLoad1D<int32_t>(tTileUb, tRowGm + p, sz * 4U);
SyncMTE2ToS();
for (uint32_t i = 0U; i < sz; ++i) {
const int64_t lbl64 = static_cast<int64_t>(tTileUb[i]);
if (lbl64 >= cStart && lbl64 < cStart + static_cast<int64_t>(tileLen)) {
countsTileUb[lbl64 - cStart] += 1;
}
}
SyncSToMTE2();
}
}
SyncSToV();
EvalStreamHugeStripe<T>(
xRowGm, tRowGm, C, prefixEnd, validCount, cStart, tileLen,
sBuf, wBuf, countsTileUb, plusUb, acc0Ub, acc1Ub,
t0Ub, t1Ub, t2Ub, t3Ub, tTileUb, workUb, tScoreUb,
rowSum, rowCorr);
}
if (!needSeam) {
SyncSToMTE3();
RawStore1D<int32_t>(cGm + curGm, countsTileUb, tileLen * 4U);
SyncMTE3ToS();
SyncMTE3ToV();
} else {
uint32_t dropHead = 0U, dropTail = 0U;
if (curGm == rowGmStart && rowHeadCnt > 0U) {
for (uint32_t i = 0U; i < rowHeadCnt; ++i) rowHeadBuf[i] = countsTileUb[i];
dropHead = rowHeadCnt;
}
if (tileEnd == rowGmEnd && rowTailCnt > 0U) {
for (uint32_t i = 0U; i < rowTailCnt; ++i) rowTailBuf[i] = countsTileUb[tileLen - rowTailCnt + i];
dropTail = rowTailCnt;
}
const uint32_t wLen = tileLen - dropHead - dropTail;
if (wLen > 0U) {
if (dropHead > 0U) {
uint32_t i = 0U;
for (; i + 8U <= wLen; i += 8U) {
const int32_t v0 = countsTileUb[i + dropHead + 0U], v1 = countsTileUb[i + dropHead + 1U];
const int32_t v2 = countsTileUb[i + dropHead + 2U], v3 = countsTileUb[i + dropHead + 3U];
const int32_t v4 = countsTileUb[i + dropHead + 4U], v5 = countsTileUb[i + dropHead + 5U];
const int32_t v6 = countsTileUb[i + dropHead + 6U], v7 = countsTileUb[i + dropHead + 7U];
countsTileUb[i+0U]=v0; countsTileUb[i+1U]=v1; countsTileUb[i+2U]=v2; countsTileUb[i+3U]=v3;
countsTileUb[i+4U]=v4; countsTileUb[i+5U]=v5; countsTileUb[i+6U]=v6; countsTileUb[i+7U]=v7;
}
for (; i < wLen; ++i) countsTileUb[i] = countsTileUb[i + dropHead];
}
SyncSToMTE3();
RawStore1D<int32_t>(cGm + curGm + static_cast<int64_t>(dropHead), countsTileUb, wLen * 4U);
SyncMTE3ToS();
SyncMTE3ToV();
}
}
curGm = tileEnd;
}
if (needSeam) {
for (uint32_t i = 0U; i < rowHeadCnt; ++i) seamTmpUb[i] = rowHeadBuf[i];
for (uint32_t i = 0U; i < rowTailCnt; ++i) seamTmpUb[8U + i] = rowTailBuf[i];
seamTmpUb[7] = static_cast<int32_t>(rowHeadCnt);
seamTmpUb[15] = static_cast<int32_t>(rowTailCnt);
SyncSToMTE3();
RawStore1D<int32_t>(wsSeamGm + r * 16, seamTmpUb, 64U);
SyncMTE3ToS();
}
}
const float loss = rowSum * invC;
if (!multiCore) {
if (reduction == 0U) {
StoreScalarYUb<T>(yOutUb, 0U, loss);
SyncSToMTE3();
RawStore1D<T>(yGm + r, yOutUb, static_cast<uint32_t>(sizeof(T)));
SyncMTE3ToS();
SyncMTE3ToV();
} else {
KahanAdd(blkSum, blkCorr, loss);
}
} else {
if (reduction == 0U) {
workUb[0] = loss;
SyncSToMTE3();
RawStore1D<float>(wsFloatGm + static_cast<int64_t>(blk) * slotFloats + (r - rBeg), workUb, 4U);
SyncMTE3ToS();
} else {
KahanAdd(blkSum, blkCorr, loss);
}
}
}
if (!multiCore) {
if (reduction != 0U) {
if (reduction == 1U) blkSum /= static_cast<float>(static_cast<int32_t>(N));
StoreScalarYUb<T>(yOutUb, 0U, blkSum);
SyncSToMTE3();
RawStore1D<T>(yGm, yOutUb, static_cast<uint32_t>(sizeof(T)));
}
pipe_barrier(PIPE_ALL);
return;
}
if (reduction != 0U) {
workUb[0] = blkSum;
SyncSToMTE3();
RawStore1D<float>(wsFloatGm + static_cast<int64_t>(blk) * 8, workUb, 32U);
}
const int64_t seamWsBytesSh1 = needSeam ? (N * 64) : 0;
__gm__ uint32_t* wsSyncSh1 = reinterpret_cast<__gm__ uint32_t*>(userWs + lossWsBytes + seamWsBytesSh1);
if (SoftFanInCore0(wsSyncSh1, wsSyncSh1, blocks, UbPtr<uint32_t>(163840U), blk, blocks, td->pad2, td->pad3)) {
if (needSeam) {
__ubuf__ int32_t* allSeamsUb = UbPtr<int32_t>(0U);
__ubuf__ int32_t* stageUb = UbPtr<int32_t>(16384U);
int64_t starts[64], ends[64];
for (int64_t r0 = 0; r0 < N; r0 += 64) {
const uint32_t curR = static_cast<uint32_t>(MinI64(64, N - r0));
RawLoad1D<int32_t>(allSeamsUb, wsSeamGm + r0 * 16, curR * 64U);
SyncMTE2ToS();
for (uint32_t i = 0U; i < curR; ++i) {
const int64_t r = r0 + static_cast<int64_t>(i);
starts[i] = r * C;
ends[i] = (r + 1) * C;
}
StitchSeamsBatchCore0(cGm, allSeamsUb, curR, starts, ends, (C >= 8), stageUb);
SyncSToMTE2();
}
}
__ubuf__ float* wsReadUb = UbPtr<float>(0U);
__ubuf__ T* yOutCore0Ub = UbPtr<T>(65536U);
if (reduction == 0U) {
for (uint32_t b = 0U; b < blocks; ++b) {
const int64_t brBeg = static_cast<int64_t>(b) * rowsPerBlk;
const int64_t brEnd = MinI64(N, brBeg + rowsPerBlk);
if (brBeg >= brEnd) continue;
const int64_t cnt = brEnd - brBeg;
for (int64_t off = 0; off < cnt; off += 1024) {
const uint32_t cur = static_cast<uint32_t>(MinI64(1024, cnt - off));
RawLoad1D<float>(wsReadUb, wsFloatGm + static_cast<int64_t>(b) * slotFloats + off, cur * 4U);
SyncMTE2ToS();
for (uint32_t i = 0U; i < cur; ++i) StoreScalarYUb<T>(yOutCore0Ub, i, wsReadUb[i]);
SyncSToMTE3();
RawStore1D<T>(yGm + brBeg + off, yOutCore0Ub, cur * static_cast<uint32_t>(sizeof(T)));
SyncMTE3ToS();
}
}
} else {
RawLoad1D<float>(wsReadUb, wsFloatGm, blocks * 32U);
SyncMTE2ToS();
float totalSum = 0.0f, totalCorr = 0.0f;
for (uint32_t b = 0U; b < blocks; ++b) KahanAdd(totalSum, totalCorr, wsReadUb[b * 8U]);
if (reduction == 1U) totalSum /= static_cast<float>(static_cast<int32_t>(N));
StoreScalarYUb<T>(yOutCore0Ub, 0U, totalSum);
SyncSToMTE3();
RawStore1D<T>(yGm, yOutCore0Ub, static_cast<uint32_t>(sizeof(T)));
}
pipe_barrier(PIPE_ALL);
}
}
}
#endif
