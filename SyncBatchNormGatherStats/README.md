# SyncBatchNormGatherStats

平台历史最高分观测对应的版本：**V1869602**（85.26 分，第 5 名）。

分数来自外部公开榜的提交级记录，绑定平台提交号，非当前实时排名，也不代表在所有输入上稳定最优。

## 目录

```text
SyncBatchNormGatherStats/
├── README.md            ← 本文件（文档）
├── versions/V1869602/     ← 该版本完整工程（40 个文件，含七文件）
│   ├── op_host/
│   ├── op_kernel/
│   ├── MANIFEST.json
│   └── platform-result.json
├── docs/version-selection.md   ← 版本取舍依据与全部提交分数
└── probe/probe-results.json    ← 该题探针提交记录
```

## 平台记录

| 项目 | 值 |
|---|---|
| 算子 | SyncBatchNormGatherStats |
| 版本 | V1869602 |
| 提交号 | 1869602 |
| 提交对象 ID | `6b19a8c885ad43bbe06cda13` |
| 提交时间 | 2026-12-09 19:15:21 UTC |
| 平台整体状态 | Pass |
| 得分 | 85.26 |
| 当次排名 | 5 |

## 文件与使用

源文件位于 `versions/V1869602/`，保持原工程的 `op_host/`、`op_kernel/` 相对路径，可直接替换到算子工程对应目录。逐文件字节数与 SHA256 见该目录 `MANIFEST.json`。

## 说明

- 本目录只放该题得分最高的正式版本；低分候选与探针提交不在此目录。
- 平台只公开 5 个可见用例，其余 45 个隐藏点的输入、耗时与精度不公开。
- 平台整体 Pass 只代表该次提交通过，不代表全量正确性验收。
