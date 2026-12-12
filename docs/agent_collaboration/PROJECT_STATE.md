# 项目状态（PROJECT_STATE）

> 更新时间：2026-12-12 21:10 +0800
> 关联 commit：`fix/supervisor-reliability-audit`（冻结 73fe8d9；修复 9363800、d7b320c、f831164、8c80bf8；文档提交本文件所在 commit）
> 负责人：Qoder（Lead Developer / Experiment Executor）

## 1. 项目概况

Minecraft Agent 紧急实验执行（仓库：`C:\Users\pc\Desktop\minecraft-agent-main-lf-5f3f195`）。Qwen3-0.6B + LoRA（r=8, q/k/v/o）episodic RLOO（G=4）。正式三阶段实验（烟测、Supervisor、A/B 研究）已冻结；Codex 独立审查结论为 FAIL（B1–B8）。本轮按用户指令完成全部修复与文档更正，未启动训练、未修改正式模型、未改变算法与历史结果，等待 Codex 复审。

## 2. 正式实验结果摘要（历史产物，未改动）

| 指标 | 基线 rl_78 | A：Conditional Recovery | B：Adaptive Curriculum |
|---|---|---|---|
| valid150 Task Success | 116/150（77.3%） | 119/150（79.3%） | 120/150（80.0%） |
| execution valid | 70.2% | 66.2% | 67.6% |
| 训练主组 | — | 100/100 | 100/100 |
| optimizer step | — | 97 | 94 |
| 最终 checkpoint | — | checkpoint_100 (`18949034…`) | checkpoint_100 (`a0312030…`) |

结论口径（Rev2）：两臂任务成功率点估计高于同机基线，但执行成功率低于基线；A/B 相差 1 场景（SE≈±3.3pp）不具统计显著性；单 seed、单机预算，不构成长期定论；Test 250 未触碰。

交付物：
- 报告 Rev2：`C:\Users\pc\Desktop\Minecraft-Agent-Final-Experiment-Report.md`
- 报告 Rev1 原文：`C:\Users\pc\Desktop\Minecraft-Agent-Final-Experiment-Report-Rev1-ORIGINAL.md`（SHA256 `7ee11e5e…`）
- 原始证据包：`C:\Users\pc\Desktop\Minecraft-Agent-Final-Experiment-Evidence.zip`（未改动，SHA256 `223cdee9…`）
- 修复报告 / 证据：`Minecraft-Agent-Supervisor-Fix-Report.md` / `Minecraft-Agent-Supervisor-Fix-Evidence.zip`

## 3. Git 状态

- 分支：`fix/supervisor-reliability-audit`（本地，未 push，未合并 main）
- 冻结起点：73fe8d9（正式运行 supervisor d3a08052… 与 analyzer 747a3833…）
- 修复提交：
  - 9363800 checkpoint 原子发布/严格校验 + training 组后处理顺序
  - d7b320c supervisor metrics tail、checkpoint 接线、退出/暂停状态机、身份溯源
  - f831164 analyzer lineage + recheck_evaluations.py
  - 8c80bf8 31 项回归测试
  - 本目录文档更正提交
- `outputs/` 仍被 `.gitignore` 忽略；审计与复算产物保留在 `outputs/audit/`。
- 正式实验 `run_context.json` 的历史 `git_commit=7bb1b83`、`git_dirty=true` 事实保留，未改写。

## 4. 受保护资产（本轮复核哈希未变化）

| 资产 | SHA256 |
|---|---|
| models/rl_78 | `3d785b054c7719a011626463575b5255b11e6c1d8a7be2a928d6a05c2899d049` |
| models/sft_warmup | `968b7966d31691b0a6d4aff231bff5a26383deb70c8788df3f1dd377aedaff1d` |
| tasks | `0348ae3722b16753ed16aa2f4d879ca2082865858b6fa32abef4fd87d961a4c7` |
| recipes | `1a5274e77e91602cbfbc72eed6c020ed074e73f13452f5422d846fc9e24d2c7d` |
| Recovery v2 pool | `87d3fdc282a7b37ab75bfc43c5cba8e2e6eb4be10540ead0b21c4e8cc4bbf4f8` |
| Curriculum v2 pool | `491fa6590bdfd52fbe46043da1ca6755e19592a52bc9d9f2da7d2fe0f30b5c44` |
| A checkpoint_100 adapter | `18949034f80e42cd316ea51cbe33f571c01a212cc226adfda3d63f038531f643` |
| B checkpoint_100 / best_100 adapter | `a0312030f446ad9f19991a3f35e96b73c337596e146c4886781c853af340b023` |
| 三份 evaluation.json | `a2021a64…` / `ed31379c…` / `75935621…` |

## 5. 测试与验证状态

- Python：`PYTHONUTF8=1 … -m unittest discover -s tests` → Ran 145 tests, OK（exit 0）
- Mineflayer：`npm.cmd test` → executor unit checks passed（exit 0）
- 数据隔离审计：`audit_isolated_pools.py`、`audit_success_semantics.py` → exit 0
- 评估复核：`recheck_evaluations.py` → 116/119/120，任务集/顺序一致，exit 0
- 分析复算：新 analyzer → `status=ok`，与归档 A/B 数字一致
- 复现证据：`outputs/audit/fix_repro/repro_results.json`（B1–B6 旧/新对照）
- 环境注意：不设置 `PYTHONUTF8=1` 时 Windows GBK locale 下部分测试读取失败（环境问题）。

## 6. 多 Agent 协作

| 角色 | 承担者 | 职责 |
|---|---|---|
| Lead Developer / Experiment Executor | Qoder | 开发、GPU 执行、代码/测试、Git 提交、维护交接 |
| Independent Code Reviewer / QA | Codex | 独立审查代码、算法/实验实现、测试覆盖、缺陷与验收 |
| Technical Lead / Research Advisor | ChatGPT | 技术路线与实验设计建议 |

协作文件（本目录）：PROJECT_STATE.md、TASK_BOARD.md、QODER_HANDOFF.md、CODEX_REVIEW.md、DECISION_LOG.md、EXPERIMENT_REGISTRY.md、CODEX_REREVIEW_REQUEST.md。

规则：同一工作区单写者；重要修改独立分支；禁止强制覆盖对方修改；禁止未经确认合并 main；每次修改前检查 git status；保留历史实验资产，不覆盖 rl_78、sft_warmup、A/B Checkpoint 与数据池。

## 7. 下一步

1. Codex 按 `CODEX_REREVIEW_REQUEST.md` 复审 B1–B8 修复与文档更正，结论写入 `CODEX_REVIEW.md`。
2. 复审通过且用户确认后，方可讨论合并 main 或后续实验（多 seed、Test 250、延长训练）；当前均禁止。
3. 本轮不启动训练、不修改算法；旧 checkpoint 无 manifest、无 GPU/run 互斥、掉电/磁盘边界未验收等事项已在交接中如实列出。
