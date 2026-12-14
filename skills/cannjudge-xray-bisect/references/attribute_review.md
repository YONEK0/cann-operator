# 属性授权与证据离线复核

[工作流与角色边界](../SKILL.md) · [批量分析](batch_bisection.md) · [统计口径](math_and_pitfalls.md) · [工具源码](../scripts/attribute_review.py)

仅对已有证据、公开数据或获准本地样本使用。命令不会查询平台、写入输入、代替授权或触发执行。规划者负责确认目标与联合关系，监督侧按同一边界选择输入列和筛选条件。工具检查显式提供的记录，无法认证口头授权、证明来源真实或解释未记录的观察。

## 输入与退出状态

从仓库根目录使用 PowerShell，在 ZCode 中将第一行改为对应安装目录。示例文件名代表你已准备好的本地数据。每个子命令均接受 `--format markdown`（默认，简写 `md`）或 `--format json`，向标准输出打印。使用 UTF-8，允许 BOM。CSV 需要表头，JSON 记录可用数组或 `{"records":[...]}`。拒绝重复键、缺列和格式错误。

```powershell
$tool = '.codex/skills/cannjudge-xray-bisect/scripts/attribute_review.py'
python -I -B $tool --help
```

| 退出码 | 含义 | 下一步 |
|---|---|---|
| 0 | 所给记录通过所选检查 | 仍需报告未测项和假设 |
| 1 | 需要复核，结果包含 issues | 保留原始证据，暂停采用受影响结论 |
| 2 | 文件、参数或记录结构无效 | 根据标准错误修正输入 |

### coverage · 授权与证据表

```powershell
python -I -B $tool coverage ledger.csv --allow rank --allow elemBytes --deny shape
```

```csv
attribute,scope,grade,kind,binding,source,conclusion,unknown,decision
rank,R11 本地,C,local,,mechanisms.csv,rank 2 有 31 例,线上构成,仅用于本地核对
elemBytes,R11 线上,UNKNOWN,unknown,,,,逐点字节宽,暂不推断
shape,R11 线上,UNKNOWN,unknown,,,,未授权,不补测
```

- `--allow`、`--deny` 逐项重复，值来自已确认任务书。用乘号写联合目标，如 `--allow 'rank×elemBytes'`。顺序不改变组合。A、B 两项与 A×B 分别登记。禁止项也适用于包含它的更大组合。禁止 A×B 会阻止 A×B×C，单独的 A 和 B 仍按各自授权处理。筛选条件和历史引用写在范围、来源中。
- 记录以属性、范围、等级区分。同一等级有多份来源时合并引用，冲突先列 UNKNOWN。每行填写 `attribute,scope,grade,unknown,decision`。没有待解项可写“本范围无”。未授权项可以只列未知。已授权项无记录时会提示补齐记录，不要求补测。
- A 必须有 `kind=direct` 及 `binding=matched`，B 必填 `assumptions,error`。其余类型若填 `kind`，按 B/derived、C/local、D/hypothesis、UNKNOWN/unknown 对应。A 至 D 均需 `source,conclusion`，D 只显示在假设栏。UNKNOWN 的结论留空。冲突或未绑定的受影响字段按 UNKNOWN 处理。若提供 `binding`，除 `matched` 外的非空值（含 audit 的 `review`）均暂停采用该结论。独立可核实的其他字段另列。
- `overall_restoration` 始终为 UNKNOWN。工具不会从属性表计算整体还原率。

### cross-tab · 已知逐例联合分布

```powershell
$d = 'docs/ict-first-five/development/deliverables/D14'
python -I -B $tool cross-tab "$d/round11/b11_full_f/mechanisms.csv" --where rank=2 --by negative_step nonunit_step --slice-steps --format json
```

每行一个样本，默认唯一列 `case`，可用 `--id` 指定。用 `--where 列=值` 过滤，可对不同列重复。仅对 `--by` 明列且获准的属性统计。不要把输入标识、批次或方向当作新增属性。重复样本需先选定批次及方向。缺失类别用明确的 UNKNOWN 表示，不能把缺失自动并到“否”。

普通表直接指定一列或多列。`--slice-steps` 只用于已有 SSG 逐例记录。读取逗号分隔的 `step` 和以斜线分隔的 `masks`（起始、结束、省略、新增、缩轴），跳过后三类掩码标记的轴。按是否存在负步长、是否存在绝对值大于 1 的步长分别得 0 或 1。两属性可重叠。R11 示例应得到 31 例，按 00、01、10、11 排列为 7、11、4、9。

`cells` 是非空组合与频率，`marginals` 是各属性边际。`observed_product` 是样本里各列不同值数的乘积，`max_bits_observed_domains` 仅基于这些取值。`entropy_bits` 是联合频数的经验熵。空格不代表不可达。结果仅作 C 级离线统计。

### constraints · 约束与不闭合

```powershell
python -I -B $tool constraints margins.json --format json
```

边际表 JSON 示例为 `{"rows":[1289.05,1462.28],"columns":[330,1306.35,701.10,436.19]}`。等价 CSV 每行填写 `axis,name,total`，axis 为 row 或 column，同一轴标签唯一。可选 `version,scope,unit,denominator` 只要提供就逐行检查一致性。JSON 需调用者先确认相同口径。不会重分配差异或猜测缺失类别。

上例 R14 的 `rank` 为系数秩 5，`structural_dof` 为 3，`difference` 为行总减列总 −22.31。精确约束不相容时 `dof` 为空，返回 1。是否可用误差解释需要独立证据。

一般小型线性约束输入 `{"matrix":[[1,1],[2,2]],"rhs":[3,6]}`。系数支持整数、十进制数和分数字符串。用有理数消元检查系数秩、增广秩和线性自由度，不估计未知输入、不检查整数或非负可行性。自由度减少不等于节省观测次数。

### cost · 同范围成本情景

```powershell
python -I -B $tool cost example.json
```

```json
{
  "unit": "离线批次",
  "baseline": 2, "initial": 1, "fixed": 0,
  "basis": "assumed", "scenarios": [{"p": 0.2, "extra": 2}]
}
```

上述假设情景无追加时最多节省 50%，预计 1.4 批、节省 30%，最坏 3 批，实耗未知。也可传单行 CSV，scenarios 列按 CSV 规则引用 JSON 数组。所有比率均使用 0–1 的比例单位，节省为负表示超支。

- 原方案总成本 `baseline` 必须为正。新方案的 `initial`、`fixed` 必填，使用相同单位。每个情景的 `extra` 含全部追加成本，`p` 为互斥概率，和不超过 1。剩余概率无追加。只有明确无需追加时才传空数组。
- 没有频率依据时省略 `scenarios`，或用 `basis=assumed` 明确是假设。历史情景用 `basis=historical` 并提供 `source`。同码极差不能代替概率。没有实耗时不填 `actual`。有实耗后另报实际节省和 `actual − expected`。
- 可选三项真值计数 `correct,ambiguous,wrong` 须同时提供。可选 `entropy,conditional_entropy` 以比特为单位，工具优先按实耗计算每单位信息增益，否则用正的预计成本并标明来源。

### audit · 原始证据对照

```powershell
python -I -B $tool audit summary.csv --reference raw.json --format json
$r = 'output/ssg-probe-20261209/r14'
python -I -B $tool audit "$r/joint-raw.json" --archive $r --time-tolerance 0.005
```

普通模式双方均为记录表，含 `key,submission_id,object_id,sha256,score`。key 是两侧稳定相同的记录名，sha256 为同一对象、同一算法所得的 64 位十六进制摘要。原始证据另需 `ranking_object_id` 匹配该对象。双方可用 JSON 数组字段 `times` 提供按相同公开案例 ID 顺序排列的耗时。逐项绝对容差默认 0，需注明修改精度的理由。

归档模式读取历史 `{记录名: {sub, obj, score, times}}` 的 JSON 和对应的 `<记录名>-submit/raw/`。核对 l1、l4 的逐文件 SHA-256 和最后一次轮询可编辑文件正文，按对象 ID 与提交号核对历史轮询的分数。多份已通过的轮询按案例 ID 检查耗时冲突。不会用别的提交的最新榜单行补分。旧汇总仅有位置数组时按原始公开顺序核对，不能证明未记录的案例 ID 对齐。

R14 汇总耗时精确到 0.01 µs，示例允许半个末位。应返回 1，列出 5 个编号差异、6 条在该归档内找不到匹配榜单行的分数及 psN 耗时差异。三类有重叠。后续独立补证须另列来源与版本，不回写旧汇总。脚本只检查指定文件，未通过检查的结论不能仅凭该记录认定为直接观测。
