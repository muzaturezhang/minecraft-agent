# 决策日志（DECISION_LOG）

> 更新时间：2026-12-12 16:45 +0800
> 关联 commit：`fix/supervisor-recovery-integrity`（第二轮修复 da60340…4a435ca）；原始实验 commit 7bb1b83 与历史记录保留
> 负责人：Qoder（记录）；重大决策需用户确认

| ID | 时间 | 决策 | 理由 / 背景 | 决策人 | 关联记录 |
|---|---|---|---|---|---|
| D-001 | 2026-12-11 | 正式实验保持历史算法与超参数不变（RLOO G=4、lr 1e-5、clip 1.0、KL β=0.01、max_steps 12、seed 42、bf16） | 用户约束：“保持原定算法和超参数，任何必要的实验变更必须明确记录，不得静默调整” | 用户（约束）/ Qoder（执行） | 报告 §4.1 |
| D-002 | 2026-12-12 | `checkpoint_every_updates` 由 50 调整为 10（supervisor `--checkpoint-every 10`） | 短窗口内最大化断点安全性；不影响算法、超参、评估 | Qoder（经用户授权范围内） | `config_override_diff.json`；报告 §4.3 |
| D-003 | 2026-12-12 | 新增组边界暂停协议与独立 Training Supervisor | 满足“supervisor 脱离会话独立运行、可控暂停/恢复”要求；工程功能，不改变训练动力学 | Qoder | 7bb1b83；报告 §4.3 |
| D-004 | 2026-12-12 | 基线采用同机（RTX 4070 Ti SUPER）复评 116/150，历史 4090 的 117/150 仅作对照 | 两次数值净差 1 个场景；本窗口无历史逐任务预测与受控对照，差异原因未证实（Rev2 更正：不再归因 bf16 kernel）；同机基线保证训练前后可比 | Qoder | 报告 §7.1（Rev2） |
| D-005 | 2026-12-12 | 正式 A/B 运行使用 supervisor 工作区修复版（readline/tell），未提交 | 修复验收中发现的 `tell()` 缺陷；run_context 如实记录 `git_dirty=true`，证据包保存补丁与代码副本 | Qoder | 验证包 `evidence/code/`；QODER_HANDOFF.md §5 |
| D-006 | 2026-12-12 | 本轮不直接提交全部工作区修改；采用受控拆分提交（supervisor 修复 / 分析脚本 / 协作文档），待 Codex 审查与用户确认后执行 | 用户指令：“不要直接提交全部工作区修改”；保护已冻结实验的可追溯性 | 用户（指令）/ Qoder（方案） | QODER_HANDOFF.md §9 |
| D-007 | 2026-12-12 | 建立 Qoder/Codex/ChatGPT 三角色协作治理；同一工作区单写者、重要修改独立分支、禁止强制覆盖、禁止未经确认合并 main、修改前检查 git status、保留历史实验资产 | 用户多 Agent 协作要求；防止双写冲突与资产破坏 | 用户 | 本目录六文件；PROJECT_STATE.md §6 |
| D-008 | 2026-12-12 | 证据包排除模型权重、tokenizer 大文件、凭据与 SSH 私钥；仅含补丁、日志、指标与哈希 | 用户约束：“不要包含模型权重本身、账号凭据或 SSH 私钥” | 用户 / Qoder | 报告 §12；ZIP 核验（219 文件，约 1.16 MB） |
| D-009 | 2026-12-12 | Test 250 保持严格隔离，未用于任何训练/评估/调参 | 用户约束：“Test 250 继续严格隔离”；解锁需用户明确批准 | 用户 / Qoder | 报告 §11 |
| D-010 | 2026-12-12 | 周期 valid30 不作为超参数/算法/奖励的自动调参信号；训练代码按监控验证另存 `best_<U>` 参考副本；完成判定与恢复以周期 checkpoint 为准，最终报告数字来自 `checkpoint_100` | 用户约束：“不得将验证集成绩作为训练期间的自动调参信号”；Rev2 更正早期“不参与 checkpoint 选择”的笼统表述（代码与 best_50/best_100 实例表明会保存 best 副本） | 用户 / Qoder | 报告 §4.2、§4.4、§11（Rev2）；training.py 周期验证逻辑 |
| D-011 | 2026-12-12 | 正式报告 Rev2 勘误：`weight_decay` 0.01→0.0；删除未证实的 bf16 归因；将“未损害基线”改为“任务成功率点估计上升、执行成功率下降”；澄清 best 副本与最终评估关系 | Codex 审查 B7/B8；配置/优化器实测 0.0；保留 Rev1 原文（SHA256 `7ee11e5e…`）与原 Evidence ZIP，不改训练日志 | 用户（修复指令）/ Qoder | 桌面报告修订记录；EXPERIMENT_REGISTRY 勘误段 |
| D-012 | 2026-12-12 | 在独立分支 `fix/supervisor-reliability-audit` 按缺陷拆分提交修复 Codex B1–B8：metrics 增量解析、checkpoint 原子发布/严格校验、退出与暂停状态机、暂停组后处理顺序、analyzer lineage、supervisor 身份溯源、回归测试 | 用户指令：修复全部未通过项、保护实验资产、独立分支拆分提交、不合并 main、不启动训练；冻结起点 73fe8d9 保留正式运行代码副本 | 用户（指令）/ Qoder（执行） | 本目录 QODER_HANDOFF.md；Minecraft-Agent-Supervisor-Fix-Report.md |
| D-013 | 2026-12-12 | 在独立分支 `fix/supervisor-recovery-integrity` 修复第二轮 F1–F5/R1–R4：所有恢复入口统一 `admit_resume` + 私有快照；恢复终态按完整计划覆盖；`run_complete.json` 严格 schema 与全身份哈希；未跟踪 dirty 识别；零行恢复 lineage 回滚；recheck 覆盖保护 | 第二轮 Codex 审查仍 FAIL；用户要求只修恢复安全与终态、每缺陷独立复现/测试、禁止训练与合并 main | 用户（指令）/ Qoder（执行） | QODER_HANDOFF.md；Minecraft-Agent-Supervisor-Recovery-Fix-Report.md |

## 待决事项

| ID | 事项 | 等待方 | 备注 |
|---|---|---|---|
| P-001 | Codex 对第二轮修复（F1–F5/R1–R4）的复审 | Codex | 复审请求见 QODER_HANDOFF.md 与 Minecraft-Agent-Supervisor-Recovery-Fix-Report.md |
| P-002 | 提交拆分方案 | 已完成 | 用户已指示：独立分支按缺陷拆分提交（D-012），不合并 main |
| P-003 | supervisor/analyzer 回归测试 | 已完成 | `tests/test_supervisor_reliability.py`，31 项；全套 145 项通过 |
| P-004 | 后续实验（多 seed / Test 250 / 延长训练） | 用户 | 需明确批准；当前禁止 |
