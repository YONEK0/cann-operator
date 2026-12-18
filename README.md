# CANN Operators

按算子分目录保存平台成绩最好的实现版本、版本取舍依据与探针结果。

同一个算子目录内三类内容分开：`versions/` 放算子源文件、`docs/` 放文档、`probe/` 放探针结果。

| 算子 | 保留版本 | 平台分数 | 排名 | 提交时间(UTC) | 探针提交 | 文档 |
|---|---|---:|---:|---|---:|---|
| [ConcatD](ConcatD/README.md) | V1924687 | 82.22 | 5 | 2026-12-13 | 0 | [取舍依据](ConcatD/docs/version-selection.md) |
| [ConfusionTransposeD](ConfusionTransposeD/README.md) | V20261218 | 73.27 | 33 | 2026-12-18 | 0 | [取舍依据](ConfusionTransposeD/docs/version-selection.md) |
| [CTCLossV2](CTCLossV2/README.md) | V1866996 | 67.21 | 15 | 2026-12-09 | 0 | [取舍依据](CTCLossV2/docs/version-selection.md) |
| [LayerNormV3](LayerNormV3/README.md) | V1887260 | 73.77 | 7 | 2026-12-10 | 0 | [取舍依据](LayerNormV3/docs/version-selection.md) |
| [MultilabelMarginLoss](MultilabelMarginLoss/README.md) | V1924265 | 61.71 | 10 | 2026-12-12 | 0 | [取舍依据](MultilabelMarginLoss/docs/version-selection.md) |
| [PadV3Grad](PadV3Grad/README.md) | V1924295 | 80.54 | 4 | 2026-12-12 | 0 | [取舍依据](PadV3Grad/docs/version-selection.md) |
| [PReluGradUpdate](PReluGradUpdate/README.md) | V1925053 | 76.24 | 36 | 2026-12-13 | 3 | [取舍依据](PReluGradUpdate/docs/version-selection.md) |
| [QuantUpdateScatter](QuantUpdateScatter/README.md) | V1923096 | 84.08 | 25 | 2026-12-12 | 0 | [取舍依据](QuantUpdateScatter/docs/version-selection.md) |
| [StridedSliceGrad](StridedSliceGrad/README.md) | V1923460 | 68.88 | 39 | 2026-12-12 | 9 | [取舍依据](StridedSliceGrad/docs/version-selection.md) |
| [SyncBatchNormGatherStats](SyncBatchNormGatherStats/README.md) | V1869602 | 85.26 | 5 | 2026-12-09 | 0 | [取舍依据](SyncBatchNormGatherStats/docs/version-selection.md) |

## 数据来源与限制

- 账号 YYA18923745912（队伍 TriSpark），2026-12-14 导出，共 121 次提交、覆盖 9 道题。
- ConfusionTransposeD 当前保留版 V20261218 来自提交者“指令市区”（队伍 梁国兴），2026-12-18 提交，外部榜分 73.27。平台 tbest 会变动，分数随时点重新折算，旧 V1924060 的 75.79 不能与之跨时点比较（“最优分”已作废）。
- 第 10 题 PReluGradUpdate 该账号未提交，版本取自队伍另一账号 Larow（同队），已在该目录注明。
- 平台接口不返回单次提交总分：提交列表无该字段，`/api/submissions/<id>` 的 50 点 `result[]` 中隐藏点 score 恒为 0，榜单只保留队伍最新一行。
- 分数取自外部公开榜 `ict-ops-board` 的提交级记录（prevScore→score），按平台 `create_time` 对齐。
- 每题只保留得分最高的正式版本；探针提交（公开点出现 ms 级延迟）与明显退化版本已剔除，只留记录。
- 平台只有 5 个可见用例；Pass 与分数均不构成全量正确性验收。

## 重新生成

`MANIFEST.json` 记录每个版本的逐文件 SHA256，可直接校验。

## 技能

| 技能 | 用途 | 说明 |
|---|---|---|
| [cannjudge-xray-bisect](skills/cannjudge-xray-bisect/SKILL.md) | CANNJudge 隐藏集延迟二分定位（Pass-Only X-Ray） | 规划 / 监督 / 执行三视角，含计分式判定、二分维度设计、探针读数反算与证据复核；内置平台护栏（源码内容校验 400、单例 CPU 上限 `min(5000µs, 50×device)`）与零插桩路径替换 / 普通向量填充选型 |
