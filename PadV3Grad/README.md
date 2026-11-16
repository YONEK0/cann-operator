# PadV3Grad — V81

本目录归档平台单次成绩最高且与实际提交绑定的 V81 候选，只包含赛题允许替换的七个源文件、SHA256 清单和结果依据。

## 平台记录

| 项目 | 归档值 |
|---|---|
| 候选版本 | V81 |
| 提交号 | 1340265 |
| 提交对象 ID | 6af899fc6bd0f9be37897d09 |
| 平台整体状态 | Pass |
| 得分 | 37.74 |
| 当次排名 | 第 50/328 名 |
| 榜单快照时间 | 2026-11-15 01:31:40.281，Asia/Shanghai |
| 内容一致性 | 提交回收记录 L1–L4 均为 matched；七个可编辑文件 SHA256 与冻结候选一致 |

结果摘录见 [平台结果记录](evidence/platform-result.json)，七个文件的字节数和 SHA256 见 [MANIFEST.json](MANIFEST.json)。榜单名次是提交时的历史快照，不代表当前实时排名。

平台整体返回 Pass，五个可见点均 Pass。其余 45 个隐藏点仅显示 Hidden，未公开逐点输入、耗时或精度，不能据此声称完整掌握隐藏覆盖。

## 文件与使用

PadV3Grad/
- op_host/：pad_v3_grad_def.cpp、pad_v3_grad_infershape.cpp、pad_v3_grad_tiling.cpp
- op_kernel/：pad_v3_grad.cpp、pad_v3_grad.h、pad_v3_grad_tiling_data.h、pad_v3_grad_tiling_key.h
- MANIFEST.json：七文件字节数及 SHA256
- evidence/platform-result.json：脱敏后的平台结果摘录

将七个源文件按上述相对路径复制到 PadV3Grad 原始工程中；CMake、构建脚本、样例及测试继续使用原工程文件。本目录只归档可替换源文件，不是独立构建工程。本次未重新编译或运行设备测试。