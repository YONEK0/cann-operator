#include <cstdint>
/*!
 * \file confusion_transpose_d_tiling_data.h
 * \brief ConfusionTransposeD tiling data（纯 POD，Host/Device 共用）
 *
 * 语义（与平台 reference.py 一致）：
 *   transpose_first=true : y = reshape(permute(x, perm), shape)
 *   transpose_first=false: y = permute(reshape(x, shape), perm)
 * 两种顺序在物理上都归约为：对「有效输入形状」做一次 perm 转置，输出连续行主序缓冲；
 * 额外的 reshape 是纯元数据重解释（tf=true 时作用于输出，tf=false 时作用于输入）。
 *
 * 归约后 rank 为「合并同序相邻维 + 去掉 1 维」后的维数（1..8）。
 * perm 表示：输出第 k 轴 ← 输入第 perm[k] 轴（均在归约后坐标系下）。
 *
 * 模式：
 *   0 COPY   ：恒等布局，纯连续搬运
 *   1 N_LAST ：perm[rank-1]==rank-1，输出行在输入侧仍连续（逐行搬）
 *   2 CUT    ：一般排列，按「输出尾轴来源轴 a」把张量切成 Left 个 (La × Sa) 矩阵，
 *              片上 TransDataTo5HD 或 32-bit Gather 分块转置后按列写回
 *   4 PACKED ：将输入前缀子空间打包为输出连续尾部
 *   5 BLOCK_ROW：保留不足 96 字节的非对齐连续尾部，按小块转置
 * schMode=1 使用小张量索引表，schMode=2 使用小张量单核拷贝。
 */
#ifndef _CONFUSIONTRANSPOSED_TILING_DATA_H_
#define _CONFUSIONTRANSPOSED_TILING_DATA_H_

constexpr int32_t CTD_MAX_DIM = 8;
constexpr uint32_t CTD_SMALL_MAX_ELEMS = 512;
constexpr uint32_t CTD_SEED_MAX_WORDS = 3072;

struct ConfusionTransposeDNLastTilingData {
    int64_t totalElems;
    int64_t rowLen;
    int64_t rowsPerCore;
    int64_t tailCores;
    int64_t ubElem;
    int64_t rowShape[CTD_MAX_DIM - 1];
    int64_t rowStride[CTD_MAX_DIM - 1];
    uint32_t rank;
    uint32_t buffers;
};
static_assert(sizeof(ConfusionTransposeDNLastTilingData) == 160, "N_LAST tiling header layout");

struct ConfusionTransposeDNarrowTilingData {
    int64_t totalElems;
    int64_t la;
    int64_t sa;
    int64_t tileRows;
    int64_t tileCols;
    int64_t inputPitch;
    int64_t rowTiles;
    int64_t colTiles;
    int64_t tilesPerCore;
    int64_t tailCores;
    int64_t blockDim;
    uint32_t inputBuffers;
    uint32_t outputBuffers;
};
static_assert(sizeof(ConfusionTransposeDNarrowTilingData) == 96, "narrow tiling header layout");

struct ConfusionTransposeDMatrixTilingData {
    int64_t totalElems;
    int64_t cutLa;
    int64_t cutSa;
    int64_t cutTileRows;
    int64_t cutTileCols;
    int64_t cutTileColsAlign;
    int64_t cutTileRowsAlign;
    int64_t cutRowTiles;
    int64_t cutColTiles;
    int64_t cutTilesPerCore;
    int64_t tailCores;
    uint32_t cutInputBuffers;
    uint32_t cutOutputBuffers;
};
static_assert(sizeof(ConfusionTransposeDMatrixTilingData) == 96, "matrix tiling header layout");

struct ConfusionTransposeDPackedTilingData {
    int64_t totalElems;
    int64_t cutLa;
    int64_t cutSa;
    int64_t cutTileCols;
    int64_t cutTileColsAlign;
    int64_t cutColTiles;
    int64_t cutTilesPerCore;
    int64_t tailCores;
    int64_t inShape[CTD_MAX_DIM - 2];
    int64_t cutRestMul[CTD_MAX_DIM - 2];
    uint32_t rank;
    uint32_t packedRepeatCount;
    uint32_t packedRepeatRows;
    uint32_t cutInputBuffers;
    uint32_t cutOutputBuffers;
    uint32_t reserved;
};
static_assert(sizeof(ConfusionTransposeDPackedTilingData) == 184, "packed tiling header layout");

struct ConfusionTransposeDSmallTilingData {
    uint32_t totalElems;
    uint32_t unitCount;
    uint32_t reserved[6];
    uint32_t offsets[CTD_SMALL_MAX_ELEMS * 2];
};

struct ConfusionTransposeDTilingData {
    int64_t totalElems = 0;            // 有效元素数（归约前后一致）
    int64_t rank = 1;                  // 归约后维数
    int64_t inShape[CTD_MAX_DIM] = {0};
    int64_t outShape[CTD_MAX_DIM] = {0};
    int64_t perm[CTD_MAX_DIM] = {0};   // out axis k <- in axis perm[k]
    int64_t inStride[CTD_MAX_DIM] = {0};  // 归约后输入元素步长（行主序）
    int64_t mode = 0;
    int64_t rows = 1;                  // 输出行数（outShape[0..rank-2] 之积）
    int64_t rowLen = 0;                // 行内元素数（outShape[rank-1]）
    int64_t blockDim = 1;
    int64_t rowsPerCore = 0;           // N_LAST 的行切分
    int64_t tailCores = 0;
    int64_t elemPerCore = 0;           // COPY 的元素切分
    int64_t ubElem = 0;                // COPY/N_LAST 单次 UB 元素数
    // ---- CUT 模式参数 ----
    int64_t cutAxis = 0;               // a: input axis moved into the output row
    int64_t cutLeft = 1;               // prod(inShape[0..a-1])
    int64_t cutLa = 1;                 // inShape[a]（矩阵行数）
    int64_t cutSa = 1;                 // 矩阵列数 = prod(inShape[a+1..])
    int64_t cutTileRows = 16;          // rt：每个 tile 的矩阵行数（对齐 16/32）
    int64_t cutTileRowsAlign = 16;     // rAlign：UB 输出行跨度（元素）
    int64_t cutTileCols = 16;          // valid input columns per tile, including row payload
    int64_t cutTileColsAlign = 16;     // input UB row pitch, including padding
    int64_t cutRowTiles = 1;           // ceil(La / rt)
    int64_t cutColTiles = 1;           // ceil(Sa / ct)
    int64_t cutTotalTiles = 1;         // Left * rowTiles * colTiles
    int64_t cutTilesPerCore = 0;
    int64_t cutRestAxis[CTD_MAX_DIM] = {0};   // 除 a 外的输入轴（升序）
    int64_t cutRestMul[CTD_MAX_DIM] = {0};    // 该轴在输出侧的步长（outStride[inv[d]]）
    int64_t cutRestCount = 0;
    uint32_t cutInputBuffers = 1;
    uint32_t cutOutputBuffers = 1;
    uint32_t packedRepeatCount = 0;
    uint32_t packedRepeatRows = 0;
};

constexpr uint32_t CTD_SEED_PAD_WORDS = (32 - sizeof(ConfusionTransposeDTilingData) % 32) / 4;
constexpr uint32_t CTD_SEED_OFFSET = sizeof(ConfusionTransposeDTilingData) + CTD_SEED_PAD_WORDS * 4;
struct ConfusionTransposeDSeedTilingData {
    ConfusionTransposeDTilingData base;
    uint32_t padding[CTD_SEED_PAD_WORDS];
    uint32_t offsets[CTD_SEED_MAX_WORDS];
};
#endif

#ifdef CTD_HOST_ONLY
/*!
 * \file confusion_transpose_d_shape.h
 * \brief ConfusionTransposeD 契约解析（Host 共用：InferShape 与 Tiling）
 *
 * 语义（与平台 samples/reference.py 的 torch 实现一致）：
 *   tf=true : y = reshape(permute(x, perm), shape)   -> 物理转置 x（按其原形状）
 *   tf=false: y = permute(reshape(x, shape), perm)   -> 先按 shape 重解释输入，再物理转置
 *
 * 本文件只做「契约 → 有效转置问题」的解析与校验，不涉及芯片细节：
 *   有效输入形状 baseShape、有效输出形状 outShape[k] = baseShape[perm[k]]、
 *   最终输出形状 finalShape（tf=true 时即 shape 属性；tf=false 时即 outShape）。
 *
 * 容错口径（D08 §2「只补影响实现的契约缺口」）：
 *   - shape 属性允许最多一个 -1（按元素总数反推），其余维必须 >= 0；
 *   - 存在 0 维时 total==0，调用方按空张量直接成功返回，不做数据搬运；
 *   - 负轴先按 rank 归一化，perm 必须是 [0, rank) 的严格置换；
 *   - rank 上限 8（与 CANN 9.1.0 官方 Ascend C tiling 的 MAX_DIM_ND 一致）。
 */
#ifndef _CONFUSIONTRANSPOSED_SHAPE_H_
#define _CONFUSIONTRANSPOSED_SHAPE_H_

#include <cstdint>
#include <string>
#include <vector>
#include <limits>

namespace ctd {

constexpr int32_t kMaxDim = 8;

struct Problem {
    int64_t baseShape[kMaxDim] = {0};    // 有效输入形状（tf=false 时为 shape 属性）
    int64_t outShape[kMaxDim] = {0};     // 有效输出形状（转置结果）
    int64_t perm[kMaxDim] = {0};         // out axis k <- base axis perm[k]
    int64_t finalShape[kMaxDim] = {0};   // 最终输出张量形状
    int64_t inStride[kMaxDim] = {0};     // 输入元素步长（行主序）
    int64_t baseRank = 0;
    int64_t permRank = 0;
    int64_t finalRank = 0;
    int64_t total = 0;
};

inline bool ProductOf(const int64_t* dims, int64_t n, int64_t& out) {
    int64_t p = 1;
    for (int64_t i = 0; i < n; ++i) {
        if (dims[i] < 0) {
            return false;
        }
        if (dims[i] != 0 && p > std::numeric_limits<int64_t>::max() / dims[i]) {
            return false;
        }
        p *= dims[i];
    }
    out = p;
    return true;
}

// 解析 shape 属性（允许最多一个 -1），已知总元素数 totalRef 用于反推。
inline bool ResolveShapeAttr(const int64_t* attr, int64_t n, int64_t totalRef,
                             int64_t* out, std::string& err) {
    if (n > kMaxDim) {
        err = "shape rank exceeds 8";
        return false;
    }
    int64_t negIdx = -1;
    int64_t known = 1;
    for (int64_t i = 0; i < n; ++i) {
        if (attr[i] == -1) {
            if (negIdx >= 0) {
                err = "shape attr has more than one -1";
                return false;
            }
            negIdx = i;
        } else if (attr[i] < -1) {
            err = "shape attr has value < -1";
            return false;
        } else {
            if (attr[i] != 0 && known > std::numeric_limits<int64_t>::max() / attr[i]) {
                err = "shape attr product overflow";
                return false;
            }
            known *= attr[i];
        }
        out[i] = attr[i];
    }
    if (negIdx >= 0) {
        if (known == 0) {
            err = "cannot infer -1 with zero known dims";
            return false;
        }
        if (totalRef % known != 0) {
            err = "shape attr -1 inference not integral";
            return false;
        }
        out[negIdx] = totalRef / known;
    }
    int64_t prod = 1;
    if (!ProductOf(out, n, prod)) {
        err = "resolved shape product overflow";
        return false;
    }
    if (prod != totalRef) {
        err = "shape attr element count mismatch";
        return false;
    }
    return true;
}

// 完整解析：xShape/perm/shape 属性 + transpose_first -> Problem
inline bool Resolve(const int64_t* xShape, int64_t xRank,
                    const int64_t* permAttr, int64_t permLen,
                    const int64_t* shapeAttr, int64_t shapeLen,
                    bool transposeFirst, Problem& p, std::string& err) {
    if (xRank > kMaxDim) {
        err = "x rank exceeds 8";
        return false;
    }
    int64_t totalX = 1;
    if (!ProductOf(xShape, xRank, totalX)) {
        err = "x shape invalid or overflow";
        return false;
    }
    if (transposeFirst) {
        // perm 作用于 x 原形状；shape 属性给出最终输出形状
        if (permLen != xRank) {
            err = "perm size must equal x rank when transpose_first=true";
            return false;
        }
        for (int64_t i = 0; i < xRank; ++i) {
            p.baseShape[i] = xShape[i];
        }
        p.baseRank = xRank;
        if (!ResolveShapeAttr(shapeAttr, shapeLen, totalX, p.finalShape, err)) {
            return false;
        }
        p.finalRank = shapeLen;
    } else {
        // shape 属性是 reshape 目标（= 有效输入形状），输出形状由 perm 决定
        if (permLen != shapeLen) {
            err = "perm size must equal shape attr size when transpose_first=false";
            return false;
        }
        if (!ResolveShapeAttr(shapeAttr, shapeLen, totalX, p.baseShape, err)) {
            return false;
        }
        p.baseRank = shapeLen;
    }
    p.permRank = permLen;
    if (permLen > kMaxDim) {
        err = "perm size exceeds 8";
        return false;
    }
    // perm 严格置换校验
    bool seen[kMaxDim] = {false};
    for (int64_t i = 0; i < permLen; ++i) {
        int64_t v = permAttr[i];
        if (v < 0 && v >= -permLen) {
            v += permLen;
        }
        if (v < 0 || v >= permLen) {
            err = "perm value out of range";
            return false;
        }
        if (seen[v]) {
            err = "perm has duplicate value";
            return false;
        }
        seen[v] = true;
        p.perm[i] = v;
    }
    // 有效输出形状
    for (int64_t k = 0; k < permLen; ++k) {
        p.outShape[k] = p.baseShape[p.perm[k]];
    }
    if (!transposeFirst) {
        for (int64_t k = 0; k < permLen; ++k) {
            p.finalShape[k] = p.outShape[k];
        }
        p.finalRank = permLen;
    }
    // 输入元素步长
    if (p.baseRank > 0 && totalX != 0) {
        p.inStride[p.baseRank - 1] = 1;
        for (int64_t i = p.baseRank - 2; i >= 0; --i) {
            p.inStride[i] = p.inStride[i + 1] * p.baseShape[i + 1];
        }
    }
    p.total = totalX;
    return true;
}

// 归约：去 1 维 + 合并「输入相邻且输出也相邻」的维。结果写入 rIn/rOut/rPerm。
inline void Reduce(const Problem& p, int64_t& rRank, int64_t* rIn, int64_t* rOut, int64_t* rPerm) {
    std::vector<int64_t> s;
    std::vector<int64_t> perm;  // 输出顺序的输入轴下标
    // 1) 去掉 size==1 的维（输入与输出同步删除）
    {
        int64_t idxMap[kMaxDim];
        int64_t kept = 0;
        for (int64_t i = 0; i < p.baseRank; ++i) {
            if (p.baseShape[i] == 1) {
                idxMap[i] = -1;
            } else {
                idxMap[i] = kept;
                s.push_back(p.baseShape[i]);
                ++kept;
            }
        }
        for (int64_t k = 0; k < p.permRank; ++k) {
            int64_t src = p.perm[k];
            if (p.baseShape[src] == 1) {
                continue;
            }
            perm.push_back(idxMap[src]);
        }
    }
    if (s.empty()) {
        // 全 1 维（或标量）：单元素拷贝
        rRank = 1;
        rIn[0] = 1;
        rOut[0] = 1;
        rPerm[0] = 0;
        return;
    }
    // 2) 合并同序相邻维
    bool changed = true;
    while (changed && s.size() > 1) {
        changed = false;
        int64_t r = static_cast<int64_t>(s.size());
        int64_t outPos[kMaxDim];
        for (int64_t k = 0; k < r; ++k) {
            outPos[perm[k]] = k;
        }
        for (int64_t d = 0; d + 1 < r; ++d) {
            if (outPos[d + 1] == outPos[d] + 1) {
                int64_t p0 = outPos[d];
                s[d] = s[d] * s[d + 1];
                s.erase(s.begin() + d + 1);
                perm.erase(perm.begin() + p0 + 1);
                for (auto& v : perm) {
                    if (v > d + 1) {
                        --v;
                    }
                }
                changed = true;
                break;
            }
        }
    }
    rRank = static_cast<int64_t>(s.size());
    for (int64_t i = 0; i < rRank; ++i) {
        rIn[i] = s[i];
        rPerm[i] = perm[i];
        rOut[i] = s[perm[i]];
    }
}

}  // namespace ctd
#endif

#endif
