# CANN Operators

按算子名称分目录保存实现及对应的版本、文件指纹和评测记录。

| 算子 | 版本 | 已归档平台成绩 | 说明 |
|---|---|---:|---|
| [ConcatD](ConcatD/README.md) | J98r1 | 55.60 | 已归档并绑定实际提交的历史成绩 |
| [ConfusionTransposeD](ConfusionTransposeD/README.md) | v81 r9 | 69.58 | 历史最高单次记录；同码复提有波动，详见算子目录 |
| [CTCLossV2](CTCLossV2/README.md) | V129 | 55.50 | 保存快照中的最高单次分；末次 V129 快照为 53.89 / 第 35 名 |
| [LayerNormV3](LayerNormV3/README.md) | BQ | 51.77 | 已确认候选中的最高历史成绩；同版本后续快照为 51.53 |
| [MultilabelMarginLoss](MultilabelMarginLoss/README.md) | V59 (R31) | 36.21 | 历史最高分已绑定提交；不是当前榜单绑定版本 |
| [PadV3Grad](PadV3Grad/README.md) | V81 | 37.74 | 平台绑定快照第 50/328 名；记录见算子目录 |

新增算子使用独立的算子名称目录；各目录内保留原工程的 Host / Kernel 相对路径。
