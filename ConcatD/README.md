# ConcatD — J98r1

本目录保存平台历史最高分观测对应的 J98r1 七文件实现。选择依据是已归档、能够绑定实际提交的比赛结果；较新的本地候选尚未证明超过该平台成绩。

## 平台记录

| 项目 | 归档值 |
|---|---|
| 算子 | ConcatD |
| 版本 | J98r1 |
| 提交号 | 1324670 |
| 提交对象 ID | `6af7a3336bd0f9be37764651` |
| 平台整体状态 | Pass |
| 得分 | 55.60 |
| 当次排名 | 198 |
| 榜单快照时间 | 2026-11-14 08:00:15.481，Asia/Shanghai |
| 内容一致性 | 原记录 L1–L4 均为 matched；本次导出七文件字节数及 SHA256 全部匹配 |

记录见 [平台结果摘录](evidence/platform-result.json)。其中保留提交身份、可见点结果、榜单绑定和原始本地记录的 SHA256；省略本地绝对路径及账号、操作者元数据。

以上为历史单次观测，排名不代表当前实时排名，也不证明所有输入上的稳定优劣。平台整体返回 Pass；5 个可见点均为 Pass、精度比均为 1。其余 45 个隐藏点的输入、逐点耗时和精度结果不公开，不能据此声称掌握全部隐藏覆盖。

## 文件与使用

```text
ConcatD/
├── op_host/
│   ├── concat_d_def.cpp
│   ├── concat_d_infershape.cpp
│   └── concat_d_tiling.cpp
├── op_kernel/
│   ├── concat_d.cpp
│   ├── concat_d.h
│   ├── concat_d_tiling_data.h
│   └── concat_d_tiling_key.h
├── MANIFEST.json
└── evidence/
    └── platform-result.json
```

将 `op_host/`、`op_kernel/` 内的七个文件按原相对路径覆盖到 ConcatD 比赛原始空工程中，使用该工程原有的构建入口。此目录仅交付允许替换的七个源码文件，不包含原始工程的 CMake、构建脚本或 SDK，因此不是独立构建工程。

[MANIFEST.json](MANIFEST.json) 记录七文件的字节数和 SHA256，与提交 1324670 的冻结 LF 源码一致。本次发布复用原有平台证据，未重新编译、运行设备测试或再次比赛提测。
