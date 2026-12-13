# 失败轨迹分析（12 步 vs 16 步）

本文件由 `scripts/build_failure_markdown.py` 从两份冻结的失败分析 JSON 重新计算生成：
`failure_analysis.json`（12 步）与 `failure_analysis16.json`（16 步）。所有数字均为脚本重算值，
并与 JSON 内的汇总字段逐项交叉核对（不一致会中止生成）；不存在手填数字或手选案例。

**输入来源（JSON 内记录）：**

| 预算 | 模型 | 评估文件 | evaluation.json SHA256 | 成功 | 失败 |
|---|---|---|---|---:|---:|
| 12 步 | rl_78 | `outputs/rl_evaluation/2026-12-12_025237_evaluation/evaluation.json` | `a2021a6451b085432d6f846604b8f5e2d31974e322aff3fdca2a76f457cdedf3` | 116 | 34 |
| 12 步 | A | `outputs/rl_evaluation/2026-12-12_040230_evaluation/evaluation.json` | `ed31379c7e33055b282a6e79455993101199df214cd4d21df744c361a34f8c4c` | 119 | 31 |
| 12 步 | B | `outputs/rl_evaluation/2026-12-12_050819_evaluation/evaluation.json` | `7593562183c307b91aaf33834edeae9880d072c6764a9da76d5818f7d563c943` | 120 | 30 |
| 16 步 | rl_78 | `runs/final_sprint/eval16/2026-12-12_173353_evaluation/evaluation.json` | `46af8de3432293ca9853a7c0d0ad6a54f3aae2b61da0fe34fa2bc7c9671705e9` | 122 | 28 |
| 16 步 | A | `runs/final_sprint/eval16/2026-12-12_175139_evaluation/evaluation.json` | `96bf862828cdf85ec69426221460481f8daf8727d175ba89173c0610fffd02ad` | 118 | 32 |
| 16 步 | B | `runs/final_sprint/eval16/2026-12-12_180825_evaluation/evaluation.json` | `3cbb9c10f0ba53262216cfd9dbeacb29bf32a12e501aad9f52ea914eb196458d` | 123 | 27 |

## 1. 12 步失败总量

- 失败轨迹：**95/450**（成功 355/450）。
- 分模型失败数：Baseline 34（成功 116）、A 31（成功 119）、B 30（成功 120）。
- 难度分布：L0 0、L1 36、L2 59。
- 预算耗尽：95/95（每条失败轨迹都等于预算上限）。

## 2. 16 步失败总量

- 失败轨迹：**87/450**（成功 363/450）。
- 分模型失败数：Baseline 28（成功 122）、A 32（成功 118）、B 27（成功 123）。
- 难度分布：L0 0、L1 36、L2 51。
- 预算耗尽：87/87。

## 3. 失败类别统计

`primary_category` 取该轨迹首个匹配的错误类型；`error_type_episodes` 按轨迹计次，一条轨迹可命中多个类型，
因此各类型计数之和可大于失败轨迹数。

| 指标 | 12 步 | 16 步 |
|---|---:|---:|
| primary_category | resource_shortage: 95 | resource_shortage: 87 |
| error_type_episodes: resource_shortage | 95 | 87 |
| error_type_episodes: tool_tier_or_equipment | 43 | 35 |
| error_type_episodes: invalid_target_or_recipe | 11 | 16 |
| 执行无效（execution_invalid）轨迹 | 95 | 87 |
| Schema 无效轨迹 | 0 | 0 |
| 无正库存增量轨迹 | 0 | 0 |

## 4. 循环统计（代理口径）

- 循环标签轨迹数：12 步 **4** → 16 步 **19**。
- 分模型：12 步 Baseline 0 / A 1 / B 3；16 步 Baseline 5 / A 6 / B 8。
- 定义（分析脚本实现）：动作序列中相邻两个相同的 2 步或 3 步动作块；允许相同动作填满一个动作块，
  也允许期间出现正库存增量。该标签是**代理口径**，不等同于严格意义上的"死循环"。

## 5. 连续重复与报错重试统计

| 指标 | 12 步 | 16 步 |
|---|---:|---:|
| 含重复调用轨迹（repeated_call） | 95 | 87 |
| 连续重复轨迹（相邻两步动作完全相同） | 25 | 37 |
| 报错后原样重试轨迹 | 24 | 36 |

分模型（连续重复 / 报错重试）：12 步 Baseline 7/7、A 9/8、B 9/9；16 步 Baseline 10/10、A 15/14、B 12/12。

动作以规范形式比较：工具名 + 参数（JSON 键排序）完全一致才计为重复。

## 6. 首次错误步数

- 首错步中位数（Baseline / A / B）：12 步 3 / 2 / 2.5；16 步 3 / 2 / 2。
- 首错步 ≤2 的早期错误轨迹：12 步 45，16 步 42；分模型 12 步 Baseline 13 / A 17 / B 15，16 步 Baseline 10 / A 17 / B 15。
- 首错步缺失的记录：12 步 0，16 步 0。

## 7. 典型失败案例（JSON 代表性案例原样引用）

代表性案例由分析脚本以确定性规则选取（每个 primary_category 下按模型与 task_id 排序取前 3 条），
不是人工挑选。完整轨迹可在上表所列 evaluation.json 中按 task_id 定位复核。

**12 步**

| 模型 | task_id | 难度 | 步数 | 首错步 | 错误（前 3 条） | 重复调用数 | 循环标签 |
|---|---|---|---:|---:|---|---:|---|
| A | `valid_main_A_coal_L1_002` | L1 | 12 | 5 | Insufficient oak_planks；Need pickaxe level 1 for coal；Insufficient oak_log | 4 | 否 |
| A | `valid_main_A_cobblestone_L1_002` | L1 | 12 | 1 | Need pickaxe level 1 for cobblestone；Insufficient oak_log；Insufficient oak_planks | 3 | 否 |
| A | `valid_main_A_raw_iron_L1_002` | L1 | 12 | 4 | Insufficient raw_iron in container；Need pickaxe level 2 for raw_iron；Insufficient cobblestone | 4 | 否 |

**16 步**

| 模型 | task_id | 难度 | 步数 | 首错步 | 错误（前 3 条） | 重复调用数 | 循环标签 |
|---|---|---|---:|---:|---|---:|---|
| A | `valid_main_A_coal_L1_002` | L1 | 16 | 5 | Insufficient oak_planks；Need pickaxe level 1 for coal；Insufficient oak_log | 7 | 否 |
| A | `valid_main_A_cobblestone_L1_002` | L1 | 16 | 1 | Need pickaxe level 1 for cobblestone；Insufficient oak_log；Insufficient oak_planks | 7 | 否 |
| A | `valid_main_A_raw_iron_L1_002` | L1 | 16 | 4 | Insufficient raw_iron in container；Need pickaxe level 2 for raw_iron；Insufficient cobblestone | 7 | 否 |

## 8. 12 步与 16 步对比

| 指标 | 12 步 | 16 步 |
|---|---:|---:|
| 失败轨迹 | 95 | 87 |
| L1 失败 | 36 | 36 |
| L2 失败 | 59 | 51 |
| 预算耗尽占失败 | 95 | 87 |
| 循环（代理口径） | 4 | 19 |
| 连续重复 | 25 | 37 |
| 报错后原样重试 | 24 | 36 |
| 首错步 ≤2 | 45 | 42 |

- 失败总量下降（95 → 87），L1 失败数不变（36），L2 由 59 降至 51；两种预算下所有失败轨迹均耗尽预算。
- 在失败样本内部，循环、连续重复与报错重试的轨迹数随预算延长而增加（4→19、25→37、24→36）；
  该对比针对"仍失败"的轨迹，不能外推到全部轨迹或全部任务。

## 9. 统计口径与局限

- 数据基础：三套 12 步主评估与三套 16 步主评估（各 3 × 150 条轨迹）；失败数为逐轨迹判定，分母为 450。
- 标签均由原始 `history`/`infos` 派生（两份 JSON 生成时已断言 evaluation.json 的 SHA256）：
  重复 = 同名同参数调用再次出现；连续重复 = 相邻两步完全相同；报错重试 = 前一步报错后原样重复；
  循环 = 相邻 2/3 步动作块重复两遍（代理口径，定义见第 4 节）；早期错误 = 首错步 ≤2；
  预算耗尽 = 步数等于预算上限；`primary_category` 取首个错误类型，`error_type_episodes` 多标签计数。
- 循环标签允许相同动作块与正库存增量，属保守观测而非严格循环判定；更严格定义（至少两个不同动作且窗口无正库存增量）的敏感性见独立审计报告，本文件不重复该口径。
- 本文件仅覆盖主评估（每条件一次评估）；代表性案例为确定性规则抽取的少量样本，不构成案例全集。
- 本文件为只读派生文档：重新生成命令为 `python scripts/build_failure_markdown.py`，
  输入 JSON 的任何变动或汇总字段不一致都会使生成失败。
