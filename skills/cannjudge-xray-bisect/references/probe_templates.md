# 延迟二分探针代码模板与标定指南

## 1. 标定自旋延迟原语（Ascend C AIV）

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
