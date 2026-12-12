# 实验登记表（EXPERIMENT_REGISTRY）

> 更新时间：2026-12-12 20:40 +0800
> 关联 commit：`fix/supervisor-reliability-audit` 分支修复提交（冻结起点 73fe8d9）；正式实验原始 commit 7bb1b83 + 工作区 supervisor 补丁（记录保留，不改写）
> 负责人：Qoder（登记）；Codex（审查核验）

通用条件：Base Qwen3-0.6B（rev `c1899de289a04d12100db370d81485cdf75e47ca`）；LoRA r=8 q/k/v/o（2,293,760 可训练参数）；RLOO G=4；lr 1e-5；weight_decay 0.0；clip 1.0；KL β=0.01；max_steps 12；seed 42；bf16；RTX 4070 Ti SUPER。评估协议：valid150 全量、greedy、instruction_variant 0、`stratified_subset(seed=43)`；Test 250 隔离。

## 1. 实验清单

| ID | 实验 | 开始时间 | 状态 | 配置 | 关键产物 / 哈希 |
|---|---|---|---|---|---|
| E0 | 烟测（真实 RLOO，隔离副本） | 2026-12-12 02:28 前后 | DONE | 4 主组；真实 optimizer.step；恢复等价性 max_abs_diff 3.1e-05 | `outputs/rl_smoke/` |
| E1 | 基线评估（rl_78，未训练） | 2026-12-12 02:52:37 | DONE | `configs/rl_evaluate.json`；指令变体 0 | `outputs/rl_evaluation/2026-12-12_025237_evaluation`；116/150（77.3%），L0 30/30、L1 46/60、L2 40/60 |
| E2 | A 组正式训练（Conditional Recovery） | 2026-12-12 03:07:42 | DONE | `configs/rl_handoff.json`；recovery pool fraction 0.5；初始 Actor `models/rl_78`，Reference `models/sft_warmup`；100 主组 | `outputs/rl_handoff/2026-12-12_030747`；97 optimizer step；checkpoint_100 `18949034f80e42cd316ea51cbe33f571c01a212cc226adfda3d63f038531f643` |
| E3 | A 组训练后评估 | 2026-12-12 04:02:30 | DONE | 同 E1 协议 | `outputs/rl_evaluation/2026-12-12_040230_evaluation`；119/150（79.3%），+7 转成功 / −4 转失败 |
| E4 | B 组正式训练（Adaptive Curriculum） | 2026-12-12 04:16:31 | DONE | `configs/rl_handoff_curriculum.json`；hard/bridge/uniform 5/3/2；初始 Actor/Reference 同 E2；100 主组 | `outputs/rl_handoff_curriculum/2026-12-12_041638`；94 optimizer step；checkpoint_100 `a0312030f446ad9f19991a3f35e96b73c337596e146c4886781c853af340b023` |
| E5 | B 组训练后评估 | 2026-12-12 05:08:19 | DONE | 同 E1 协议 | `outputs/rl_evaluation/2026-12-12_050819_evaluation`；120/150（80.0%），+7 转成功 / −3 转失败 |

历史对照（非本窗口运行）：rl_78 于 RTX 4090 曾记录 117/150（L2 41/60）；本机复评 116/150（L2 40/60），净差 1 个场景。本窗口归档不含历史逐任务预测，且无受控对照，差异原因未证实；作为历史对照保留，不覆盖历史结果。报告 Rev2 已删除“bf16 kernel 归因”表述（见桌面报告修订记录）。

勘误（Rev2，2026-12-12）：本表与正式报告的 `weight_decay` 早期误记为 0.01；实际配置、`config_used.json`、`run_context.json` 与 `checkpoint_100/training_state.pt`（AdamW param_groups）均为 **0.0**。原始 Rev1 报告已单独留档（`Minecraft-Agent-Final-Experiment-Report-Rev1-ORIGINAL.md`，SHA256 `7ee11e5e…`）；训练日志未改动。

## 2. 训练预算与结果对照

| 指标 | A（Recovery） | B（Curriculum） |
|---|---|---|
| 主组完成 / 目标 | 100/100 | 100/100 |
| optimizer step（零优势组跳过） | 97 | 94 |
| 训练墙钟（supervisor 总时长） | 53 分 41 秒 | 51 分 25 秒 |
| 训练内 success（前 10 → 末 10 组） | 77.5% → 75.0% | 65.0% → 77.5% |
| 训练内 reward（前 10 → 末 10 组） | 0.602 → 0.484 | 0.431 → 0.620 |
| loss 均值 / 梯度范数均值 | 0.0092 / 0.462 | 0.0167 / 0.468 |
| 训练生成 token / 峰值显存 | 90,857 / 2.63 GB | 89,883 / 2.64 GB |
| 周期 valid30（update 50 / 100；监控，另存 best 副本） | 22/30、21/30 | 21/30、23/30 |
| valid150 训练后 | 119/150 | 120/150 |

## 3. 数据与隔离

- 冻结数据：train 1000 / valid 150 / test 250；manifest SHA256 全量校验通过；scenario-group 不跨 split 泄漏。
- Recovery v2 pool：`data/datasets/recovery_v2`，SHA256 `87d3fdc282a7b37ab75bfc43c5cba8e2e6eb4be10540ead0b21c4e8cc4bbf4f8`。
- Curriculum v2 pool：`data/datasets/rl_curriculum_v2`，SHA256 `491fa6590bdfd52fbe46043da1ca6755e19592a52bc9d9f2da7d2fe0f30b5c44`。
- 隔离协议 composition-holdout-v1；pool 记录逐条重放校验。
- Test 250：本窗口未触碰，后续使用需用户明确批准。

## 4. 产物目录索引

| 内容 | 路径 |
|---|---|
| A 训练 run | `outputs/rl_handoff/2026-12-12_030747`（checkpoint_10…100、best_50、validation_50/100.json） |
| B 训练 run | `outputs/rl_handoff_curriculum/2026-12-12_041638`（checkpoint_10…100、best_50、best_100、validation_50/100.json） |
| Supervisor 控制目录 | `outputs/supervisor/handoff_A_2026-12-12_030742`、`outputs/supervisor/handoff_B_2026-12-12_041631` |
| 评估（基线/A/B） | `outputs/rl_evaluation/2026-12-12_025237_evaluation`、`_040230_evaluation`、`_050819_evaluation` |
| 分析输出 | `outputs/analysis_A`、`outputs/analysis_B`、`outputs/failure_analysis_AB.json` |
| 修复后独立复算 | `outputs/audit/recompute/analysis_A.json`、`analysis_B.json`、`evaluation_recheck.json` |
| 桌面交付 | `Minecraft-Agent-Final-Experiment-Report.md`（Rev2）、`Minecraft-Agent-Final-Experiment-Report-Rev1-ORIGINAL.md`、`Minecraft-Agent-Final-Experiment-Evidence.zip`（原始，未改动） |

## 5. 复现命令（参考，勿在未授权时重跑）

```bash
# 训练（示例：A 组；B 组替换 --name/--config）
PYTHONUTF8=1 C:\Users\pc\AppData\Local\venvs\minecraft-agent-local\Scripts\python.exe scripts/train_supervisor.py --name handoff_A --config configs/rl_handoff.json --checkpoint-every 10

# 评估（基线：配置内 actor=rl_78，不带 --adapter）
PYTHONUTF8=1 C:\Users\pc\AppData\Local\venvs\minecraft-agent-local\Scripts\python.exe scripts/evaluate_rl.py --config configs/rl_evaluate.json --split valid --instruction-variant 0 --limit 0

# 评估（A/B：--adapter 指向各自 checkpoint_100）
PYTHONUTF8=1 C:\Users\pc\AppData\Local\venvs\minecraft-agent-local\Scripts\python.exe scripts/evaluate_rl.py --config configs/rl_evaluate.json --adapter outputs/rl_handoff/<A_run>/checkpoint_100 --split valid --instruction-variant 0 --limit 0
PYTHONUTF8=1 C:\Users\pc\AppData\Local\venvs\minecraft-agent-local\Scripts\python.exe scripts/evaluate_rl.py --config configs/rl_evaluate.json --adapter outputs/rl_handoff_curriculum/<B_run>/checkpoint_100 --split valid --instruction-variant 0 --limit 0

# 只读复算（不调用模型）
PYTHONUTF8=1 C:\Users\pc\AppData\Local\venvs\minecraft-agent-local\Scripts\python.exe scripts/recheck_evaluations.py --baseline <baseline/evaluation.json> --post A=<A/evaluation.json> --post B=<B/evaluation.json> --expected baseline=116 --expected A=119 --expected B=120 --out outputs/audit/recompute/evaluation_recheck.json
```

运行前需设置：`MC_REMOTE_HOSTNAME`、`HF_HOME=C:\Users\pc\AppData\Local\venvs\minecraft-agent-local-hf`、`HF_HUB_OFFLINE=1`（supervisor 已内置默认值）。
