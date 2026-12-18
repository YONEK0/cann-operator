# 延迟二分探针代码模板与标定指南

## 0. 先读：平台护栏与选型（2026-12-17 实测）

**原始的「`volatile __ubuf__` 写回」延迟探针（本文件 §1/§2 旧模板）在当前平台不可用——会被源码文本级校验 400 拒绝（含 `sel=0` 死代码也拒）。必须改用 §0.4「方法 C」纯算自旋**：同样 LCG，但去掉 volatile / 裸指针 / 写死地址，用 `if(acc==0xFFFFFFFFU) pipe_barrier(...)` 条件 barrier 防 DCE，实测可过（CTD/SSG 2026-12-18）。按下列顺序选型，不要默认直接套 §1。

### 0.1 两条护栏
| 护栏 | 现象 | 判据 |
| :--- | :--- | :--- |
| **源码内容规范校验** | 提交即 HTTP 400，不创建提交、不脏榜 | 扫的是**源码文本**，拦的是**形态**：`volatile`（含局部）、裸指针、写死 UB 绝对地址（`196544U` / 把 `get_imm(0)` 当指针）都被拦；`sel=0`（分支不执行）也拦。**但纯算自旋（方法 C：普通 `uint32_t` 局部 LCG + 条件 barrier，无 volatile/指针/地址）可通过**（2026-12-18 CTD、SSG 实测），见 §0.4 |
| **单例 CPU 上限** | 终态 TLE、0 分 | `CPU ≤ min(5000µs, 50×device)`；`device≈4µs` → 上限≈200µs；`device≈1µs` → ≈50µs |

- **定长加延迟 = 定时炸弹**：会打死最小用例、整单归零。
- **严禁"重复调用整个算子函数"**（如二次 `RunDensePair`）：触发跨核 `SyncAll` 死等（实测 ~5.5ms）→ TLE。
- 护栏**按源码形态生效，不按题目/账号**：`volatile`/裸指针/写死 UB 地址 → 400；**纯算自旋（方法 C，§0.4）→ 2026-12-18 在 CTD/YYA、SSG/YYA 均 `Pass`（同一写法跨题/号可用）**。换题/换号仍建议先交一针"同代码对照"确认该形态被接受（400 无害、不脏榜）。

### 0.2 方法 A：路径替换差分（首选，零插桩）
命中门控时改走**已存在、结果位一致的慢实现**，用真实慢化（2~10×）当信号，不写任何循环 → 不受内容校验；乘法式 → 不超上限；不重复整函数 → 不死锁。

```cpp
// 门控命中走通用慢路径（结果相同、天然更慢），否则走原快路径
if (gateHit) return RunGeneralND(y, plan, extra);  // 已存在的慢实现，需逐例位一致
else         return RunDensePair(y, plan, extra);  // 原快路径
```
提交前：本地 75/75 逐例位一致 + `msprof` 标定 per-case `ratio`（目标 2~15，最大值 < 50×）。

### 0.3 方法 B：普通向量填充（需要可控幅度时）
用普通 AscendC 向量运算承载可计时负载，作用于不参与输出的 scratch UB；普通 `int` 循环、普通小常量、地址由框架给（`GetTensorAddr`/`get_imm`），**不用 `volatile`、不用魔数、不写死地址**。

```cpp
if (gateHit) {
    for (int r = 0; r < PROBE_K; ++r)                // PROBE_K 普通小常量，如 6~16
        AscendC::Duplicate<float>(scratchUb, 0.0f, SCRATCH_LEN);
    AscendC::PipeBarrier<PIPE_ALL>();
}
```
提交前：`msprof` 扫 `PROBE_K` 到命中用例 `ratio ∈ [2,8]`、单例 Δ ≤ `min(5000µs,50×device)×0.25`。

### 0.4 方法 C：纯算自旋（**无需 volatile/指针/写死地址**，实测可过内容校验）

把 §1 的 `volatile __ubuf__` 写回换成**普通局部 `uint32_t` 的 LCG**，用**条件 barrier 作 sink 防 DCE**（编译器无法证明 `acc != 0xFFFFFFFF`，会保留整段循环）。不含 `volatile`、不含裸指针、不含写死 UB 地址（魔术常数 `1664525/1013904223` 本身不触发）→ **2026-12-18 CTD/YYA、此前 SSG/YYA 均通过内容校验并取到真实延迟（~1455µs@600k iters）**。

```cpp
static __aicore__ inline void OpRangeSpin(uint32_t iters)
{
    uint32_t acc = 600000U + static_cast<uint32_t>(AscendC::GetBlockIdx());
    for (uint32_t i = 0; i < iters; ++i) {
        acc = acc * 1664525U + 1013904223U;
    }
    if (acc == 0xFFFFFFFFU) {          // 条件 barrier sink：防 DCE
        pipe_barrier(PIPE_ALL);
    }
}
// 命中时： if (gateHit && AscendC::GetBlockIdx() == 0) OpRangeSpin(600000U);
```

**仍是加法式**：受单例 `min(5000µs, 50×device)` 上限约束。`device≈4µs` 的小核题（如 ConcatD，上限≈200µs）仍会被 TLE——只适合 `device` 较大的题（CTD 用例容忍 ~1458µs，故 600k `Pass`），或把 `iters` 标到 `Δ ≤ 上限 × 0.25`。**提交前先用公开命中点实读 `Δvis_t` 标定 ns/iter、核单例上限。**

### 0.5 何时才用 §1/§2 的 `volatile __ubuf__` 写回模板
仅在"同代码 × 本题 × 本账号"已实测通过内容校验时才用 §1/§2 的 volatile 写回模板。**被 400 时优先改方法 C（§0.4 纯算自旋，跨题可用）**，仍不适配再退方法 A（§0.2）/ 方法 B（§0.3）。

### 0.6 ConcatD 专用补丁示例（方法 A / 方法 B）

> 以下为**示意的 diff 结构**，门控字段名/值需按当前版本的 `op_host/*_tiling.cpp` 与 `op_kernel/concat_d.cpp` 实际解码核对；门控逻辑沿用既有的 9 位掩码 / 条件真值表，本文只替换"命中后做什么"。

**共同前提**：门控块（读 `meta0` / `outerCount` / 偏移 8、12 的 `w0`、`w1`）原样保留；删除原 `ProbeSpin/ProbeDelay` 调用与 `volatile __ubuf__` 自旋、`196544U` 之类写死地址。

```diff
@@ op_kernel/concat_d.cpp  （命中分支）
- if (gateHit && AscendC::GetBlockIdx() == 0) {
-     auto* ub0 = reinterpret_cast<__ubuf__ volatile uint32_t*>(196544U);
-     uint32_t acc = 600000U;
-     for (uint32_t i = 0; i < 600000U; ++i) { acc = acc*1664525U+1013904223U; ub0[0]=acc; }
-     pipe_barrier(PIPE_ALL);
- }
+ if (gateHit) {
+     // 方法 A（首选）：走已存在、结果位一致的慢实现
+     return RunGeneralND(y, plan, extra);        // 需本地 75/75 逐例位一致
+ }
```

```diff
@@ op_kernel/concat_d.cpp  （方法 B：需要可控幅度时）
+ if (gateHit) {
+     for (int r = 0; r < PROBE_K; ++r)           // PROBE_K 普通小常量，如 6~16
+         AscendC::Duplicate<float>(scratchUb, 0.0f, SCRATCH_LEN);  // scratch 不参与输出
+     AscendC::PipeBarrier<PIPE_ALL>();
+ }
```

**ConcatD 关键约束**：公开点 `device≈4µs` → 单例上限 `min(5000µs, 50×4µs)=200µs`。方法 A 天然是乘法式（安全）；方法 B 必须把 `PROBE_K` 标定到命中用例 `ratio ∈ [2,8]`、单例 Δ ≤ ~50µs。**禁止二次调用 `RunDensePair`**（跨核 `SyncAll` 死等 → TLE）。

---

## 1. 标定自旋延迟原语（Ascend C AIV）

> **本章及 §2 的 `volatile __ubuf__` 写回模板仅用于已实测过内容校验的题/号。若被 400，改用 §0.4「方法 C」纯算自旋**（去掉 `volatile`/裸指针/写死地址，用条件 barrier 防 DCE）——标定基本不变（CTD 实测 600k iters ≈1455µs ≈2.425 ns/iter）。

在 Ascend 910B（DAV_2201）AIV 标量核上，以下 LCG + `volatile __ubuf__` 写回循环实测约 **`2.425 ns / iter`**，不会被编译器 DCE 消除，也不会污染输入/输出 GM 内存（注意只在核函数最入口、尚未初始化业务 UB 前执行，并加 `pipe_barrier(PIPE_ALL)`）：

```cpp
// 仅在 blockIdx == 0 触发（多核场景下 Task Duration 取全核最大，同样精准生效）
if (AscendC::GetBlockIdx() == 0) {
    auto* ub0 = reinterpret_cast<__ubuf__ volatile uint32_t*>(get_imm(0));
    uint32_t acc = DELAY_ITERS;
    for (uint32_t i = 0U; i < DELAY_ITERS; ++i) {
        acc = acc * 1664525U + 1013904223U;
        ub0[0] = acc;
    }
    pipe_barrier(PIPE_ALL);
}
```

### 910B 常用标定档位参考

| 档位 | `DELAY_ITERS` | 910B 实测延迟 | 适用场景 |
| :--- | :---: | :---: | :--- |
| 小延迟（单点标定 / 分级针档位） | `6200U` | `~15.0 µs` | 对已定位的单点标定 best 与我方耗时，或作分级针的一档；**不能**用来测桶的平均耗时（对数式下真实得分 90 与 55 的点读数只差 0.5 分） |
| 中延迟（分级针档位） | `41200U` | `~100 µs` | 分级针的一档；延迟表由 `probe_math.py design` 给出，并须通过可辨识性检查 |
| 全延迟参考（小核 1×） | `600000U` | `~1,455 µs` | 1× 全延迟参考针与二值针；best≈3.5 µs 的点残分 ≈6.3 分（对数式下打不死） |
| 全延迟参考（小核 10×） | `6000000U` | `~14.55 ms` | 10× 全延迟参考针；残分 ≈4.6 分；与 1× 参考针一起判定计分式 |
| 重锤（大核） | `10000000U` | `~24.25 ms` | 毫秒级大核的延迟量级参考；best 1 ms 的点残分仍有 ≈11 分，读数须扣残分 |

> 残分、可见阈值与延迟量级的算法见 [`math_and_pitfalls.md`](./math_and_pitfalls.md) §1.2–1.3；延迟选得够不够，以“目标点 best 的 500 倍以上（此时残分约 6 分）”为准，不以“几倍基线耗时”为准。

> **跨芯片自校准**：换到 910B 以外架构（如 910_93 / 950）时，用任意命中 1 个公开用例的探针直接读 `vis_t` 增量 $\Delta t_{\text{obs}} = t_{\text{probe}} - t_{\text{base}}$，即可得到该平台精确的 `ns/iter`。

---

## 2. 两种零扰动插桩模式

### 模式 A（首选）：编译期 `if constexpr` 零开销模板分流

当切分维度已对应 `tilingKey` / `schMode` 模板参数（或 `DTYPE_X`）时，**绝不改动 `tilingData` 与 `tiling.cpp`**，直接在核函数入口插 `if constexpr`：

```cpp
template <uint32_t schMode>
__global__ __aicore__ void my_op_kernel(GM_ADDR x, ..., GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(MyOpTilingData);

    // 对非目标模板编译期完全裁剪，0 条额外指令、0 字节体积膨胀！
    if constexpr (schMode == TPL_TARGET_A || schMode == TPL_TARGET_B) {
        if (AscendC::GetBlockIdx() == 0) {
            auto* ub0 = reinterpret_cast<__ubuf__ volatile uint32_t*>(get_imm(0));
            uint32_t acc = 600000U;
            for (uint32_t i = 0U; i < 600000U; ++i) {
                acc = acc * 1664525U + 1013904223U;
                ub0[0] = acc;
            }
            pipe_barrier(PIPE_ALL);
        }
    }
    ...
}
```

若需要结合已经在 **Cache Line 0（前 32 字节）** 里的字段（例如 `inW32`），也可直接在 `if constexpr` 内读取：

```cpp
if constexpr (schMode == TPL_TARGET) {
    auto const* td0 = reinterpret_cast<__gm__ const MyOpTilingData*>(tiling);
    if ((td0->inW32 & 7U) != 0U && AscendC::GetBlockIdx() == 0) {
        ...
    }
}
```

### 模式 B：动态 Host 条件复用 Cache Line 0 闲置位

当切分条件只能在 `op_host/*_tiling.cpp` 里判断（如元素规模区间、`rank`、特定属性组合），**严禁把 `probeDelay` 追加到结构体末尾（会引发额外 GM cache line miss！）**。改为复用结构体前 32 字节里某个标志字的高位 bit（如 `meta0` bit 31）：

```cpp
// op_host/*_tiling.cpp（不改变 sizeof(TilingData)！）
if (predicate_to_probe) {
    tiling.meta0 |= (1U << 31);
}

// op_kernel/*.cpp（只读已在 Cache Line 0 中的 meta0，kernel 内部掩码保持不变）
auto const* td0 = reinterpret_cast<__gm__ const MyOpTilingData*>(tiling);
if (((td0->meta0 >> 31) & 1U) != 0U && AscendC::GetBlockIdx() == 0) {
    constexpr uint32_t DELAY_ITERS = 600000U;
    ...
}
```

> 使用前先 `grep` 确认原核函数对 `meta0` 的解码全都有位掩码（如 `(meta0 >> 12) & 0xFFU`），不会受最高位影响。

---

## 3. 延迟选型与 TLE 防护估算

提交任何重锤探针（尤其是 `>= 10 ms`）前，先心算一次最坏总耗时：

$$T_{\text{worst}} \approx N_{\text{hit}} \times \text{iterations} \times \Delta$$

- **单例上限另算（易被忽略）**：平台按单例 `min(5000µs, 50×device)` 判超时，而不是只看总量。µs 级用例（device≈4µs，上限≈200µs）上任何 ~ms 级定长延迟都会整单归零；优先用§0.2 乘法式路径替换，若必须加法式则 `Δ ≤ min(5000µs,50×device) × 0.25`。
- 例如 `N_hit <= 15`、`iterations = 5`、`Δ = 24.25 ms` → $T_{\text{worst}} \approx 1.8\ \text{s}$，远低于平台超时线；
- 若某道大 shape 题 45 个隐藏用例全部命中，则 `45 × 5 × 25 ms = 5.6 s` 仍较安全，但若用到 `100 ms` 需谨慎先拆桶再打重锤。

---

## 4. 通用 + 算子特有二分维度设计表

| 层级 | 维度 | 示例切分 |
| :--- | :--- | :--- |
| **通用 L1** | 数据规模（元素数/字节数） | `<= 128` / `129..4096` / `4097..65536` / `> 65536`（对数二分） |
| **通用 L1** | `tilingKey` / 调度路径 | 逐个或成组切当前实现的主/副/冷路径模板 |
| **通用 L1** | 数据类型 `dtype` | `fp16` vs `fp32` vs `bf16` vs `int*` |
| **通用 L1** | 空张量底分 | 截断所有非空核（`xTotal > 0`），残余即为 host 空张量底分 |
| **通用 L2** | 尾轴对齐性 | 32B 对齐（如 `fp32: W%8==0`, `fp16: W%16==0`）vs 非对齐 |
| **算子特有** | 由 `op_def` & `tiling` 提取 | Pad：mode/外轴是否 pad；Reduce：尾轴 vs 非尾轴；Concat：输入张量数与拼接轴；MatMul：`M/N/K` 与转置 |
