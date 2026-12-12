# 任务看板（TASK_BOARD）

> 更新时间：2026-12-12 21:10 +0800
> 关联 commit：`fix/supervisor-reliability-audit`（修复提交 9363800、d7b320c、f831164、8c80bf8；文档提交本文件所在 commit）
> 负责人：Qoder（维护）；Codex（复审）

状态说明：TODO / IN_PROGRESS / BLOCKED / DONE。任务完成后由 Qoder 更新，并在 DECISION_LOG.md 记录关键决策。

| ID | 任务 | 状态 | 负责人 | 关联 commit / 产物 | 备注 |
|---|---|---|---|---|---|
| T1 | 真实 RLOO 训练烟测（隔离副本） | DONE | Qoder | `outputs/rl_smoke/` | 真实 optimizer.step、断点保存与恢复 |
| T2 | Training Supervisor 实现与验收 | DONE | Qoder | 7bb1b83；`outputs/supervisor/*` | 历史验收；已知缺陷见 CODEX_REVIEW.md |
| T3 | A/B 正式实验（A=Recovery，B=Curriculum） | DONE | Qoder | 7bb1b83 + 工作区修复；A/B run 目录 | 各 100/100 主组；97/94 次 optimizer step |
| T4 | valid150 训练前后评估（基线/A/B） | DONE | Qoder | 三个 evaluation 目录 | 116 / 119 / 120；Test 250 未触碰 |
| T5 | 正式实验报告 + 证据包（桌面交付） | DONE | Qoder | 报告 Rev2 + Rev1 原文 + 原始 ZIP | Rev2 勘误 weight_decay/归因/表述；ZIP 未改动 |
| T6 | 多 Agent 协作治理建立 | DONE | Qoder | 本目录协作文件 | 均含更新时间/关联 commit/负责人 |
| T7 | 实验后 Git 状态审计 | DONE | Qoder | QODER_HANDOFF.md / 证据包 | 冻结提交 73fe8d9 保留正式运行代码 |
| T8 | Codex 独立审查（首轮） | DONE | Codex | `CODEX_REVIEW.md` | 结论 FAIL；B1–B8 |
| T9 | 受控提交拆分 | DONE | Qoder | 9363800、d7b320c、f831164、8c80bf8、文档提交 | 按用户指令在独立分支拆分；未合并 main |
| T10 | 后续实验（多 seed / Test 250 / 延长训练） | BLOCKED | Qoder | — | 需用户明确批准；Test 250 保持隔离 |
| T11 | 修复 B1–B8（supervisor/training/analyzer/文档） | DONE | Qoder | 上述修复提交；Fix Report / Fix Evidence ZIP | 每缺陷含原始复现、修复复现、回归测试 |
| T12 | Codex 复审（修复后） | TODO | Codex | `CODEX_REREVIEW_REQUEST.md` → `CODEX_REVIEW.md` | 复审通过前不合并 main |
| T13 | 受保护资产与 450 条轨迹复核 | DONE | Qoder | `outputs/audit/recompute/`、`outputs/audit/fix_repro/` | 哈希全部匹配；116/119/120 可复算 |

依赖关系：T11 → T12；T12 通过且用户确认后，方可讨论 T10 或合并 main。T9 已完成，不再阻塞。
