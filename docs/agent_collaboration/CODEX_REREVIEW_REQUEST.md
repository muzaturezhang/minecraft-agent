# Codex 第三轮独立复审请求

> 时间：2026-12-12 16:45 +0800
> 分支：`fix/supervisor-recovery-integrity`（HEAD `c86cfb1`，未 push，未合并 main）
> 请求方：Qoder
> 复审方式：独立副本/克隆只读审查；不修改本工作区、不训练、不推送

## 1. 复审范围

请优先验证第二轮 `CODEX_REVIEW.md` 的 F1–F5，同时确认 R1、R2、R4 处置与 R3 边界说明：

- **F1**：所有恢复入口（CLI `--resume`、自动恢复、supervisor 重启、直接 worker）必须经过 `admit_resume`；任一校验失败不得 Popen，退出码 4，记录具体原因。
- **F2**：从第 2/3 组恢复并完成剩余组时必须 `COMPLETED`，不得因当前进程未见历史组而 INCOMPLETE。
- **F3**：数组/null/缺字段/错类型/错 run_id/错 total_groups/不完整 groups/错最终 checkpoint/错任意身份哈希的 `run_complete.json` 必须拒绝。
- **F4**：`status.showUntrackedFiles=no` 且只有未跟踪文件时仍标记 dirty。
- **F5**：零指标行的恢复 attempt 必须按已验证父 checkpoint 回滚尾部。
- **R1**：缺 manifest 的目录不得发布为最终 checkpoint。
- **R2**：合法零步 AdamW 状态不得被误判为丢失；非零步缺状态仍拒绝。
- **R4**：`recheck_evaluations.py --out` 已存在时必须拒绝，除非显式 `--overwrite`。
- **R3**：无跨进程 GPU/run 锁、无掉电/磁盘实机验收，仍如实列为边界，未宣称解决。

## 2. 证据入口

- 交接：`docs/agent_collaboration/QODER_HANDOFF.md`
- 桌面报告：`C:\Users\pc\Desktop\Minecraft-Agent-Supervisor-Recovery-Fix-Report.md`
- 桌面证据：`C:\Users\pc\Desktop\Minecraft-Agent-Supervisor-Recovery-Fix-Evidence.zip`
- 冻结第二轮代码：`outputs/audit/recovery_fix/frozen_round2/`
- 原始/修复后复现：`outputs/audit/recovery_fix/fix_repro/frozen.json`、`current.json`
- 复现脚本：`outputs/audit/recovery_fix/fix_repro/repro_supervisor_round3.py`
- 单元测试：`tests/test_supervisor_reliability.py`（A1–A10、B11–B27，另加状态机与 R2 正/负测试）

## 3. 复跑命令

```bash
PYTHONUTF8=1 C:\Users\pc\AppData\Local\venvs\minecraft-agent-local\Scripts\python.exe -m unittest tests.test_supervisor_reliability -v
PYTHONUTF8=1 C:\Users\pc\AppData\Local\venvs\minecraft-agent-local\Scripts\python.exe -m unittest discover -s tests -v
cd mineflayer && npm.cmd test
PYTHONUTF8=1 <python> scripts/audit_isolated_pools.py
PYTHONUTF8=1 <python> scripts/audit_success_semantics.py
PYTHONUTF8=1 <python> scripts/recheck_evaluations.py --baseline <baseline/evaluation.json> --post A=<A/evaluation.json> --post B=<B/evaluation.json> --expected baseline=116 --expected A=119 --expected B=120 --out <new-path>
```

## 4. 重点反证

1. 构造损坏 adapter/缺失 optimizer/scheduler/RNG/错 config/data/supervisor 的 checkpoint，手动 `--resume`，确认 Popen 调用次数为 0 且退出码 4。
2. 构造从第 2 组恢复、metrics 仅 3/4 组但完整 `run_complete` 的运行，确认 `check_exit` 进入 COMPLETED。
3. 构造数组、null、缺字段、伪造 source/actor/reference/config/data/supervisor 哈希的 `run_complete`，确认全部非 COMPLETED。
4. 确认历史 `CODEX_REVIEW.md`、正式模型、三份 valid150 evaluation、450 条轨迹与 Test 250 均未被修改。

## 5. 约束

本轮不启动训练、不启动 A/B、不修改正式模型/正式实验结果、不合并 main、不覆盖其他 Agent 工作；复审通过且用户明确确认前不 push。请将结论写入 `CODEX_REVIEW.md` 或返回独立文本。
