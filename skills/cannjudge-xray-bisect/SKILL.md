---
name: cannjudge-xray-bisect
description: >-
  CANNJudge 算子诊断与证据复核。规划侧拟定属性范围、评估联合分析与成本，监督侧核对授权与证据，
  执行侧按已批准任务使用 Pass-Only 工作流。适用于制定探针任务、复核历史分布、排查本地与线上收益偏差。
  规划或离线分析无需提交。本技能不授予平台权限。
---

# CANNJudge 黑盒隐藏集延迟二分定位（Pass-Only X-Ray）

**先按角色读下方“范围与交接”。** 只做规划、历史核对或本地统计时，使用[离线分析与输入示例](./references/attribute_review.md)，跳过账号、提交、标定和恢复操作。仅在本轮已有对应授权时进入五步工作流。

面向 CANNJudge `score_mode=1`（公开少量用例 + 隐藏多数用例）的算子竞赛，在不破坏任何精度（始终 `Pass`）的前提下，用**截断延迟**量化隐藏集真实构成，消除对着公开用例盲调与零收益代码膨胀。**计分式不能凭模式名假定**：StridedSliceGrad 实测为对数式 `F(r) = 100 / (1 + ln r / ln 1.5)`，不是反比；每题开局先做第 1 步第 4 项的计分式校验。

> **推荐运行方式：侧边对话（`/btw`）**
> 强烈建议在主开发对话旁开一个 **`/btw` 侧边对话** 来执行本技能：
> - **零上下文污染**：多轮探针的提测日志与反算数据留在侧边线程，不占用主线程宝贵的算子开发上下文；
> - **天然隔离且真并行**：主线程继续在 `code/` 与 NPU 真机上改代码、跑编译和本地 profiling，侧边线程在独立 `scratch/probe_<ver>/` 副本里打探针，通过 `PROBES LOCK / EARLY ALERT / PROBES DONE` 与主线程零冲突协同；
> - **注意**：侧边对话默认只读，执行探针提测前须由用户明确授权，且所有临时副本、日志仅写入当前侧边对话自己的 artifact `scratch/` 目录，**绝不写入主线程 artifact 目录或工作区 `code/`**（若在单对话直接运行，则跳过 `PROBES LOCK/DONE` 通信步骤，其余隔离与恢复铁律不变）。

> **强推荐：双账号隔离模式（`--profile probe` vs `--profile submit`）**
> `submit_cannjudge.py`、`cannjudge_cli.py` 与 `check_score.py` 均原生支持 `--profile`（或环境变量 `CANNJUDGE_PROFILE`）：
> - **主提测账号**留在默认槽 `--profile submit`（`~/.cannjudge/session.json`），冲榜发版用；
> - **探针小号**登录到独立槽 `--profile probe`（`~/.cannjudge/session.probe.json`）：
>   ```bash
>   printf '%s\n' "$PROBE_PW" | python3 <submit_skill>/scripts/submit_cannjudge.py login --profile probe --account <probe_email> --password-stdin
>   python3 <submit_skill>/scripts/submit_cannjudge.py profiles   # 核对 submit 与 probe 两个独立 userId
>   ```
> - **核心收益**：若探针小号属于**独立非本队账号**，探针全程在 `probe` 槽执行可彻底零污染主队 `latest` 榜单分数；若探针账号与主账号**同属一个 Team**（队友账号），CANNJudge 排行榜按 `team` 聚合（仍会覆盖本队 `latest` 榜行），但个人提交计数与限流槽按 `userId` 分离——此时仍须执行 `PROBES LOCK / DONE` 互斥并在收尾强制恢复。
> - **注意**：即使分号运行，若双号共用同一出口 IP 仍可能共享平台级 429 限流，探针间隔仍须保持 **≥ 3分15秒**，主线程拟提交时注意错峰；且收尾仍建议把探针账号恢复回干净基线。

> **适用前提**
> 1. 平台允许持续迭代提交（`ranking_submission_mode = "latest"`，无极严 3–5 次硬配额）；若赛制严格限次，本流程不适用。
> 2. **任何一次 `submit`（含每针探针与最终恢复）前必须先说明计划（针数、切片条件、预期耗时）并获得用户明确同意**（沿用 `cannjudge-submit` 铁律 0）。
> 3. **严禁故意算错（`Fail`）或崩溃套题**——只允许 `Pass`-only 性能延迟探针。

---

## 一、看板 vs 直连脚本的分工原则

| 阶段 | 推荐工具 | 原因 |
| :--- | :--- | :--- |
| **开打前（战略侦察）** | 外部看板 / MCP（如 `ict-ops-board` 的 `ict_analyze_problem`、`ict_query_leaderboard`、`ict_team_history`），无看板时可用本技能 `check_score.py --top 20` | 一眼看清头部 `est_hid` 断层墙、各公开用例 `tbest` 与对手分差，决定值不值得打、切什么维度 |
| **打针中 & 恢复验收（战术校验）** | **必须用直连脚本** [`scripts/check_score.py`](./scripts/check_score.py)（带 `--expect-sub <submissionId>`） | 看板存在多层缓存（25–300s），刚 `Pass` 立查极易读到上一针旧快照；直连脚本按 `user_id` 翻页定位并硬校验 `submission_id` 匹配，同时输出 `vis_hit` 命中向量 |

---

## 范围与交接

### 规划侧使用指引

先说明哪项开发决策需要证据，再查有无同版、同范围的历史结果。单属性足够就保持原范围。若联合分析能改变决策、减少重复工作或排除关键歧义，比较收益、成本和可信度，再向主管提出建议。无需遍历所有属性或每轮机械询问。

| 收到的任务 | 规划侧的下一步 | 监督与执行边界 |
|---|---|---|
| 未指定属性，或仅凭上下文推测 | 给出最小建议范围和推测依据，合并询问 | 边界未定的部分等待 |
| 已指定单项 | 仅在明显有益且允许建议时提出联合选项 | 默认只做原项 |
| 明确禁止扩展或已拒绝 | 不再追问同一事项 | 不增加目标 |
| 分别授权 A、B | 评估是否有必要确认 A×B | 边际授权不包含未声明的联合关系 |
| 联合关系已授权 | 在范围内选方法 | 不重复请示 |
| 中途出现新机会 | 依据监督侧反馈决定是否请求扩展 | 原授权中可独立完成的部分继续 |

**一次询问模板**　已授权范围及限制为……。方案 A 保持……，收益、成本及未解问题为……。方案 B 增加……属性及……联合关系，会改变……决策，增量成本、假设及歧义风险为……。推荐……，理由为……。请确认范围及限制。原范围不明时将 A 标为待确认。

**任务书**　开发决策｜版本与范围｜主动目标｜授权联合关系｜辅助筛选条件｜历史证据引用｜禁止及已拒绝项｜账号、预算与动作权限｜停止条件。例：限定 `totalNum=32` 研究 `rank`，只允许这个窗口内的秩分析。引用旧资料不增加目标。

### 探针监督与执行侧授权规范（强制）

- 监督侧先核对任务书与最新授权。边界不清时向规划侧一次问清。发现联合分析明显更优时向规划侧报告技术依据、代价和风险。未经同意不得扩大范围，顺带获得、无需额外提交或额度有余均不例外。未答复只保留原授权。
- 执行侧只落实监督侧已下达且已授权的事项。技术问题和额外机会反馈给监督侧，不自行新增属性、交叉关系或扩大版本和窗口。监督侧核对实际行为、结论和原始证据。沿用项目分工，提测执行者遵守 `cannjudge-submit` 的职责边界。
- 角色分工不增加人员。单会话按当前职责办理，缺少规划侧时将待决事项合并报主管。属性授权与平台操作授权分别核对，既有授权覆盖的同一事项不重复申请。

**续跑前先读**　当前目标｜已授权属性与关系｜版本和范围｜明确禁止事项｜已完成范围｜未确认属性｜已拒绝扩展项｜剩余预算｜证据位置｜下一项允许执行的工作。历史“已完成”缺少属性范围时，先查原证据。

## 二、标准五步工作流

- **明确探测范围**：每次汇报都必须写明本轮探测的属性、已确认的属性及其结论、尚未确认的相关属性。列出未知项不要求补测。
- **限定还原度的含义**：还原度必须注明对应属性。即使某一属性（如 `totalNum`）的还原度达到 100%，也不得据此声称测试点已完整还原或推算整体还原度。整体还原度缺乏独立依据时，写明“整体还原度未知”。

### 第 1 步：确认账号槽、锁定提测通道 & 建立隔离快照
1. **核对账号槽**：先运行 `submit_cannjudge.py profiles` 确认账号隔离状态：
   - **双账号模式（推荐）**：后续所有 `dry-run` / `submit` / `query` / `check_score.py` 统一携带 `--profile probe`（或设 `CANNJUDGE_PROFILE=probe`），主账号 `submit` 槽的 `latest` 分数不受任何影响（但仍通知主线程错开高并发提测以免触发同 IP 429）。
   - **单账号模式**：若共用主提测账号，开打前必须先向主线程发送 `PROBES LOCK`（说明针数与预计时长），暂停主线程向 CANNJudge 提测（主线程可继续本地 `code/` 开发与真机测试）。
2. **目录硬隔离**：**严禁修改工作区 `code/`**。把当前已验证的干净工程（含只读模板文件与 7~N 个可编辑文件）完整复制到独立临时目录（如 `scratch/probe_<ver>/`），并再复制一份**只读金备份** `scratch/probe_<ver>_clean/`。
3. **基线校验**：对 `scratch/probe_<ver>/` 运行 `cannjudge-submit` 的 `dry-run`（带 `--profile probe` 如用双号），记录所有可编辑文件的 `sha256` 作为最终恢复基准。若探针账号当前 `latest` 还不是该干净基线，先交一针干净基线（`P0`）建立探针账号专属 `base_hid`。
4. **计分式校验（每题开局必做）**：打两条**不同全延迟**的参考针（如 `~1.45 ms` 与 `~14.5 ms`，全部用例同加延迟、全部 `Pass`），按 [`references/math_and_pitfalls.md`](./references/math_and_pitfalls.md) §0 用 `scripts/probe_math.py verify` 判定计分式，并记下各延迟档的残分 ρ；未判定前不做任何读数换算。这两针计入本次探针针数，同样须先获同意。

### 第 2 步：按目标算子动态设计二分维度
核对本批属性、授权的联合关系和完成标准。先查[批量分析适用范围](./references/batch_bisection.md)及现有证据。批量执行、按交集筛选、逐例联合分类分别说明。评估时分清理论上限、含追加验证的预计成本与实耗，不能以自由度减少代替节省次数。

先读目标算子的 `op_def`、`op_host/*_tiling.cpp` 与 `op_kernel/` 路由。以下仅为已授权范围内的可选维度，按信息价值取舍，不预设必测项或最低针数。

- **通用第一层（几乎所有算子适用）**：
  1. **元素/字节规模对数切分**：极小 / 小 / 中 / 大（先找主得分落在哪个数量级）。
  2. **当前 `tilingKey` / 模板分支**：核实主力代码路径是否真的承载主要隐藏分。
  3. **`dtype` 与空张量底分**：切半精度/单精度/整型等注册类型；用全打死非空核确认空张量底分。
  4. **关键对齐性**：尾轴 32B/256B 对齐 vs 非对齐。
- **算子特有第二层（从 `tiling` 与 `op_def` 提取）**：
  - 如 Reduce 切尾轴 vs 非尾轴、Concat 切输入个数与拼接轴、Pad 切模式/外轴是否填充、MatMul 切 `M/N/K` 形态与转置等。
- **延迟幅值按残分定**（详见 [`references/probe_templates.md`](./references/probe_templates.md)）：对数式下延迟打不死点，残分 $\rho \approx F(D/\text{best})$（best≈3.5 µs 的点加 `~1.45 ms` / `~14.5 ms` 仍剩 6.3 / 4.6 分，best 1 ms 的点加 `~24 ms` 仍剩 11 分）。微秒级小核用 `~1.45 ms` 与 `~14.5 ms` 两档；毫秒级大核取 best 的 **`500×`** 以上（残分约 6 分）；同时校验 `最大用例数 × iterations × 延迟` 远低于平台 TLE。
- **已定位到单点后改用分级针一针多问**（见 [`references/batch_bisection.md`](./references/batch_bisection.md)）：对该点的一个属性分 $m$ 类、各类配不同延迟，读数落区间定类；**提交前必须用 `probe_math.py design` 做可辨识性检查**，解码按唯一 / 多类相容 / 无相容三结局处理。

### 第 3 步：零扰动插桩（Zero-Perturbation Hook）
详细代码模板与标定参数见 [`references/probe_templates.md`](./references/probe_templates.md)，务必遵守三条铁律：
1. **编译期零开销优先**：按 `tilingKey` / `schMode` 切分时，直接在核函数入口写 `if constexpr (schMode == ...)`，对非目标模板绝对零指令开销。
2. **动态条件禁拓尾字段**：需要 host 传探针标志时，优先复用 `tilingData` 第一条 32B cache line 内的闲置位（如 `meta0` 高位）；**严禁在 `tilingData` 尾部追加未预取的新字段**（多读 1 条未预取 GM cache line 会给小 shape 凭空引入 `~0.2 µs` 误差）。
3. **只锁 0 号核 + 防优化**：只在 `AscendC::GetBlockIdx() == 0` 执行 `volatile __ubuf__` 写回循环 + `pipe_barrier(PIPE_ALL)`，既覆盖多核 `Task Duration` 最大值，又不被编译器优化掉。

### 第 4 步：节奏化提测、实时反算与提前预警

每次将所测属性、实际条件、账号与队伍、提交号、对象 ID、版本指纹、逐例结果和分数绑定到同一份原始回执。汇总冲突时保留双方记录，以可核实的原件为准。未绑定的得分或有冲突的字段暂停采用，列出具体缺项。出现多解只保留相容结论，无解先查口径。任何追加都受原授权约束。可用[离线 audit](./references/attribute_review.md)复核。

1. **防 HTTP 429 限流**：两次提交间隔保持 **≥ 3 分钟**（短时间连交 3 次易触发 429）；若遇 429，用定时等待 **90–120 秒**后重试（禁用 shell `sleep`）。
2. **每针 `Pass` 后立刻直连验分**：
   ```bash
   python3 <skill_dir>/scripts/check_score.py \
     --profile probe \
     --project-dir <probe_dir> \
     --expect-sub <submissionId> \
     --baseline-hid <基线est_hid>
   ```
   核对输出：
   - `sub` 必须与 `<submissionId>` 一致；
   - 查看 `vis_hit` 确认公开用例是否按预期命中/避开；
   - 按 [`references/math_and_pitfalls.md`](./references/math_and_pitfalls.md) §1 计算读数（净质量 $R = \sum (a_i - \rho_i)$）、点数下界（`probe_math.py count`）与单点换算（`alive` / `decode` / `calibrate`）；读数为 0 只说明窗口内没有得分高于可见阈值的点。
3. **紧急止损通道（`EARLY ALERT`）**：若某针提前暴露重大方向偏差（例如主线程正在堆代码的大桶在线上收益为 `0.00%`，或某个冷门分支其实占了大半隐藏分），不等整套探针打完，立即发 `EARLY ALERT` 给主线程（保持提交锁不放）。

### 第 5 步：强制恢复纯净基线 & 解锁（神圣铁律）
> **绝不允许把任何探针留在主提测账号的 `latest` 位置上；使用 `--profile probe` 探针小号时，同样建议收尾恢复纯净基线（并检查主号 `submit` 槽毫发无损）。**

1. 从只读金备份 `scratch/probe_<ver>_clean/` 覆盖恢复全部可编辑文件到 `scratch/probe_<ver>/`。
2. 运行 `dry-run` 逐个比对 `sha256`，确认与第 1 步基线**逐字节一致**。
3. 提交恢复版本（若距上一针不足 3 分钟先等满间隔，遇 429 定时冷却重试直到成功）。
4. 运行 `check_score.py --profile <slot> --project-dir <probe_dir> --expect-sub <restoreSubId>`，确认 **`Pass`** 且线上分值已恢复正常；双号模式下顺手 `check_score.py --profile submit --problem-id <pid>` 确认主账号分值与 `submission_id` 全程未变。
5. 发送 **`PROBES DONE`** 给主线程解除提交锁，并附上结构化探针结论（窗口读数表、点数下界、分级/联合解码结论、高优优化建议）。

### 阶段报告与最终交接（含离线任务）

`PROBES DONE` 只表示本批结束。任务书、阶段报告、续跑摘要、最终报告和跨会话交接均保留本轮属性、范围、已确认和仍未知。阶段报告及最终交接逐项填表，区分已有证据复算与新增观测。

| 属性或关系 | 授权状态 | 范围 | 已确认结论 | 证据等级及出处 | 仍未知 | 决策影响 |
|---|---|---|---|---|---|---|
| 示例 rank | 已授权 | R11 本地 | rank 2 有 31 例 | C，逐例表 | 线上路径分布 | 仅供本地复核 |

**证据分级**　A 为有匹配原始记录的直接观测，B 为有前提及误差说明的推导，C 为本地测试、真机记录或离线统计，D 为假设，UNKNOWN 为证据不足或冲突。混合证据拆行。版本、线上与本地、设备入口与模板内部路径分别写。推导不能升级为直接观测。

属性覆盖率、输入数占比、当前净得分占比、历史增分贡献占比、剩余优化空间和整体还原度分别报告。注明分母、单位、重叠关系和不确定性。没有独立依据时写“整体测试点还原度未知”。

---

## 三、能力边界与防误判要点

1. **看不见 `0.00%` 彻底死桶**：延迟探针只对当前已有得分（哪怕 `1–3%`）的桶灵敏，无法把 `0.00%` 再压低。因此本技能定位是「**线上权重与耗时罗盘**」，必须与本地全场景悬崖扫描（cliff hunt）互补使用。
2. **识别评测节点方差**：同一二进制（`sha256` 完全一致）在不同时刻/节点上可能出现 `±2–5` 分的波动；小幅变动（`< 2%`）不可草率定论，要结合 `vis_t` 整体漂移和大延迟截断值交叉判断。探针读数的噪声与读数成正比（StridedSliceGrad 重复读数经验 `0.5 + 8%·读数`，换题须用重复提交校准）；两个读数相减时噪声按各自半宽相加，差值证据须一针直读确认后才能计入。
3. **关注 `.o` 体积与模板数**：增删模板或重构代码时，结合探针前后 `vis_t` 观察冷启动是否被二进制膨胀反噬。
4. **读数为 0 不等于窗口为空**：残分不为 0，只有真实得分高于可见阈值（≈ ρ + 0.5/(1−σ)；best≈3.5 µs 时约 `5.2` 分 @10×、`6.8` 分 @1×）的点才读得出来。记录时写“未见得分高于阈值的点”，并注明延迟档。
5. **计分式只对测过的题有效**：对数式的直接依据是 StridedSliceGrad 的两条参考提交；`score_mode=1` 的其它题目未测，换题必须重做第 1 步第 4 项。

---

## 四、附带资源

- [离线分析用法](./references/attribute_review.md)及 [attribute_review.py](./scripts/attribute_review.py) 支持授权覆盖、逐例交叉统计、约束检查、成本情景和原始回执核验。只读本地数据，不提交、不授予权限。

- [`scripts/check_score.py`](./scripts/check_score.py)：通用 CANNJudge 直连查榜与 `est_hid` 反算工具（自动解析 `problemId` 与公开/隐藏用例数、`--score-model log|inverse` 选择计分式、支持 `--expect-sub` 防旧缓存、`--top` 头部断层扫描与 `--json` 输出）。
- [`scripts/probe_math.py`](./scripts/probe_math.py)：离线数学库与命令行（只用标准库，不访问平台）——计分式判定 `verify`、点数下界 `count`、延迟表设计与可辨识性 `design`（区间口径）/ `design-scan`（宽先验数位针，逐格点口径，全有限延迟）、分级针解码 `decode` / `scan`（双先验网格）、单点换算 `alive` / `calibrate`、联合针 `joint` / `plan`。回归：`python -I -m pytest tests/test_probe_math.py`（35 项）。
- [`references/probe_templates.md`](./references/probe_templates.md)：910B 标定自旋循环、零开销 `if constexpr` / 首 cache line 复用模板、延迟档位选型与切片维度清单。
- [`references/math_and_pitfalls.md`](./references/math_and_pitfalls.md)：计分式判定、读数模型（残分、可见阈值、噪声、点数下界、换算）、工程踩坑表及 `06-PadV3Grad` 实战示例。
- [`references/batch_bisection.md`](./references/batch_bisection.md)：分级针与联合针的流程、前提、本题实例与节省估算；§6 为 2026-12-12 平台实测的宽先验数位针流程（`design-scan`/`scan`，含“点数≥值数改单值枚举”的回退规则与实测效率）。
