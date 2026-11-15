# MultilabelMarginLoss

本目录归档 MultilabelMarginLoss 算子的 **V59（R31）历史最高分候选**，来源为竞赛工程中冻结的七个算子源码文件。它按算子名独立存放，便于同一仓库继续收录其他算子。

## 提交记录

- 平台状态：Pass
- 提交 ID：`1324899`
- 提交对象：`6af7b02d6bd0f9be378d35f0`
- 记录分数：`36.21`
- 记录名次：`148`
- 榜单快照：2026-11-14 08:56:48（Asia/Shanghai）
- 提交对象及 L1–L4 文件核验：匹配

这是本地保存且完成提交对象绑定核验的历史最高记录。榜单采用最新提交绑定；这条历史成绩不表示当前榜单仍绑定 V59。后续已核实的 V127 提交（ID `1349570`）在 2026-11-15 18:00:34（Asia/Shanghai）的快照为 Pass、34.34 分、177/344。快照不代表之后实时榜单状态。

## 本地执行者自验记录

R31 记录包括 41 项普通输入、16 组 A/B/A 对照（48 份 Task），以及最终源码的 6 个普通预检输入和 18 项 memcheck/initcheck/racecheck 工具检查。此处是执行者自验记录，不是独立验收，也不代表覆盖全部隐藏输入或完整官方输入域。

## 源文件指纹

平台结果摘录见 [evidence/platform-result.json](evidence/platform-result.json)，逐文件清单见 [MANIFEST.json](MANIFEST.json)。

以下 SHA-256 与冻结候选及平台提交记录一致：

| 文件 | SHA-256 |
|---|---|
| `op_host/multilabel_margin_loss_def.cpp` | `a24cf1d7b0d7194474466732f00224b3500dec659bf517d22f4c813ccd0eacfa` |
| `op_host/multilabel_margin_loss_infershape.cpp` | `8c436eaf1a93e4bbade115df2748d42dfc1f94881c31d12068d4de84f3d52e91` |
| `op_host/multilabel_margin_loss_tiling.cpp` | `abc4f73b2892b8b0f1e799042f918dde42e29f95163c2c8da2befa8fb910dd30` |
| `op_kernel/multilabel_margin_loss.cpp` | `75e92fc9d418e3b555107f02505710ca83e517debd15893f9a2ed62ffc7a23a7` |
| `op_kernel/multilabel_margin_loss.h` | `ebcce28ea302d3c2b31b45b90604f58610ab1cb2e8172e58430d9f74b2e04047` |
| `op_kernel/multilabel_margin_loss_tiling_data.h` | `ca7f91054d6d85b66edd9fae282deae2c3c1b068aa583daa8ba415a7298bfcfb` |
| `op_kernel/multilabel_margin_loss_tiling_key.h` | `69a208e5f6352bb6ca400f15c11e687e360f0e48206f15c0dfc4b5e0732ef487` |

本目录仅包含上述算子源码和本记录，不包含完整竞赛构建工程。
