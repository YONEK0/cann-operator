# ConfusionTransposeD

当前保留版本：**V20261218**（外部榜 73.27 分，第 33 名，2026-12-18 提交；提交者“指令市区”，队伍 梁国兴）。
既有版本 **V1924060**（75.79 分 / 第 31 名，2026-12-12，账号 YYA18923745912 / 队伍 TriSpark）保留于 `versions/V1924060/` 作对照。

> 分数来自外部公开榜的提交级记录，绑定平台提交号与时点。平台 tbest 会变动，同码分数随时间重新折算；不同时点分数不可直接比较，历史“最优分”随 tbest 折算而作废。

## 目录

```text
ConfusionTransposeD/
├── README.md                     ← 本文件（文档）
├── versions/
│   ├── V20261218/                 ← 当前保留版（round20 冻结候选 Z；40 文件，含七件）
│   │   ├── op_host/  op_kernel/  MANIFEST.json  platform-result.json
│   └── V1924060/                  ← 既有版本（对照）
├── docs/version-selection.md      ← 版本取舍依据与提交分数
└── probe/probe-results.json       ← 该题探针记录
```

## 平台记录（当前保留 V20261218）

| 项目 | 值 |
|---|---|
| 算子 | ConfusionTransposeD |
| 版本 | V20261218 |
| 提交号 | 未取得（跨账号不可查，置空） |
| 提交对象 ID | 未取得（置空） |
| 提交时间 | 2026-12-18 12:14:28 UTC |
| 平台整体状态 | Pass |
| 得分 | 73.27 |
| 当次排名 | 33 |

## 文件与使用

源文件位于 `versions/V20261218/`，保持 `op_host/`、`op_kernel/` 相对路径，可直接替换到算子工程对应目录。逐文件字节数与 SHA256 见该目录 `MANIFEST.json`。

## 说明

- 平台只公开 5 个可见用例，其余 45 个隐藏点不公开；平台整体 Pass 只代表该次提交通过，不代表全量正确性验收。
- V20261218（Z）相对 V1924060：`def` / `infershape` / `tiling_data` 三件一致；`tiling.cpp` / `concat_d.cpp` / `concat_d.h` / `tiling_key.h` 四件不同。
