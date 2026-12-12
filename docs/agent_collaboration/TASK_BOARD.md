# 任务看板（TASK_BOARD）

> 更新时间：2026-12-12 16:45 +0800
> 关联 commit：`fix/supervisor-recovery-integrity`（F1 da60340、F3 a33cea2、F4 fd26efd、F2 e6a02b6、F5 0df1b39、R4 5001c2e、测试 4a435ca；文档提交本文件所在 commit）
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
| T14 | 第二轮 Codex FAIL 修复（F1–F5、R1–R4） | DONE | Qoder | da60340、a33cea2、fd26efd、e6a02b6、0df1b39、5001c2e | 统一恢复准入、恢复终态、严格 manifest、dirty 识别、lineage、覆盖保护 |
| T15 | 26 项负向测试 + 状态机终态测试 | DONE | Qoder | 4a435ca、c86cfb1 | 70 项 supervisor 测试全过；全套 184 项；含 R2 合法零步 |
| T16 | 冻结/修复后原始缺陷复现 | DONE | Qoder | `outputs/audit/recovery_fix/fix_repro/` | F1–F5 同场景对照；未启动训练 |
| T17 | 第三轮修复报告与证据包 | DONE | Qoder | 桌面 Recovery Fix Report / Evidence ZIP | 提交、日志、哈希、diff 与复现结果 |

依赖关系：T11 → T12；T12 通过且用户确认后，方可讨论 T10 或合并 main。T14–T17 完成，等待 Codex 第三轮审查。T9 已完成，不再阻塞。
