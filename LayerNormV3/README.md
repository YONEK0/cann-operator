# LayerNormV3 — BQ

本目录将 LayerNormV3 与仓库中的其他算子分开保存，包含已确认平台成绩最高的 BQ 源码快照。

## 平台记录

| 项目 | 归档值 |
|---|---|
| 候选版本 | BQ |
| 最高已记录得分 | 51.77 |
| 最高分提交 | 1324157 / `6af785686bd0f9be374542ad` |
| 最高分榜单快照 | 46/340，2026-11-14 05:56:28.040，Asia/Shanghai |
| 最近确认的同版本提交 | 1330239 / `6af7eeff6bd0f9be3743be22` |
| 最近确认的榜单快照 | Pass，51.53 分，45/343，2026-11-14 13:27:04.554，Asia/Shanghai |
| 源码一致性 | 七个源码文件的字节数和 SHA256 与冻结候选一致；两条提测记录均绑定到对应提交对象 |

分数和名次是各自快照时的历史记录。证据摘录见 [platform-results.json](evidence/platform-results.json)，源码清单见 [MANIFEST.json](MANIFEST.json)。原始结果记录保存在开发工作区的 `docs/ict-first-five/development/deliverables/LayerNormV3/ar-opt-20261114/continuous-20261114/`。

## 文件与使用

```text
LayerNormV3/
├── op_host/
├── op_kernel/
├── MANIFEST.json
└── evidence/
    └── platform-results.json
```

这里仅包含比赛允许替换的七个 Host / Kernel 源文件，不含原工程的构建脚本、只读模板或 SDK，不是独立构建工程。按原相对路径将 `op_host/` 与 `op_kernel/` 中的文件放入 LayerNormV3 比赛工程。