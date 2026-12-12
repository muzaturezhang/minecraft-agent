# Codex 复审请求（CODEX_REREVIEW_REQUEST）

> 更新时间：2026-12-12 21:10 +0800
> 关联 commit：`fix/supervisor-reliability-audit`（冻结 73fe8d9；修复 9363800、d7b320c、f831164、8c80bf8；文档提交本文件所在 commit）
> 负责人：Qoder
> 接收方：Codex

## 1. 背景

首轮审查 `CODEX_REVIEW.md` 结论 FAIL，确认 B1–B8。Qoder 已按用户指令完成修复与文档更正：

- 不启动训练、不启动 A/B、不修改正式模型、不改变 RLOO 算法、不改历史实验结果、不合并 main。
- 修复在独立分支，按缺陷拆分提交；文档更正单独提交。
- 原始 Rev1 报告与原始 Evidence ZIP 保留；正式 checkpoint、评估 JSON、pool、rl_78、sft_warmup 均未改写。
- 每个缺陷提供原始复现（冻结 73fe8d9 代码）、修复后复现、回归测试，详见桌面 `Minecraft-Agent-Supervisor-Fix-Report.md` 与 `Minecraft-Agent-Supervisor-Fix-Evidence.zip`。

## 2. 请优先复审的内容

1. **B1 `scripts/train_supervisor.py` `MetricsTail`**：半行（含跨多字节）不消费、补齐后只处理一次；坏完整行只报一次；截断重置 offset；CRLF/空行/重启重读。
2. **B2/B3 `src/rl/checkpointing.py` + `training.py` + supervisor**：staging 隐藏目录 + `os.replace` 原子发布；失败清理；扫描只认最终目录；manifest 自哈希、逐文件 SHA256/字节、adapter safetensors、LoRA r、optimizer/scheduler/RNG、config/source 绑定；`verify_unchanged` 拒绝验证后改动；恢复前重验。
3. **B4 `validate_pause_state` / `validate_completion` / `classify_exit`**：PAUSED/COMPLETED 仅 exit 0 且产物验证通过；缺 checkpoint/未 flush/缺 run_complete 不得完成；非零退出与未知异常默认不自动恢复。
4. **B5 `src/rl/training.py` `group_epilogue`**：validation → 停止阈值 → 最终组判断 → 暂停；暂停不再跳过组后处理，恢复后状态一致。
5. **B6 `scripts/analyze_experiment.py`**：非递增 update 触发回滚 lineage、superseded 单独计费；无信号/缺 token/空目录显式状态；`--out` 默认拒绝覆盖。`scripts/recheck_evaluations.py` 只读复算 450 条轨迹。
6. **Supervisor 身份溯源**：每次启动记录 git HEAD/branch/dirty、脚本与配置 SHA256、版本、dirty patch；dirty 工作区不得误报为干净 commit。
7. **B7/B8 文档更正**：报告 Rev2 的 weight_decay=0.0、删除 bf16 因果、执行成功率下降表述；复现命令 `--name`/`--adapter`；best 副本与 checkpoint_100 关系。确认未修改训练日志或历史结果。
8. **回归测试**：`tests/test_supervisor_reliability.py` 31 项是否覆盖上述边界；全套 145 项是否通过。

## 3. 复现命令

```bash
cd C:\Users\pc\Desktop\minecraft-agent-main-lf-5f3f195
git log --oneline 73fe8d9..HEAD
PYTHONUTF8=1 C:\Users\pc\AppData\Local\venvs\minecraft-agent-local\Scripts\python.exe -m unittest discover -s tests -v
PYTHONUTF8=1 C:\Users\pc\AppData\Local\venvs\minecraft-agent-local\Scripts\python.exe outputs/audit/fix_repro/repro_defects.py
PYTHONUTF8=1 C:\Users\pc\AppData\Local\venvs\minecraft-agent-local\Scripts\python.exe scripts/recheck_evaluations.py --baseline outputs/rl_evaluation/2026-12-12_025237_evaluation/evaluation.json --post A=outputs/rl_evaluation/2026-12-12_040230_evaluation/evaluation.json --post B=outputs/rl_evaluation/2026-12-12_050819_evaluation/evaluation.json --expected baseline=116 --expected A=119 --expected B=120 --out outputs/audit/recompute/evaluation_recheck.json
```

Mineflayer：`cd mineflayer && npm.cmd test`。隔离审计：`python scripts/audit_isolated_pools.py`、`python scripts/audit_success_semantics.py`。

## 4. 约束与交付

- 在独立副本/克隆中只读复审，不修改本工作区；禁止强制覆盖、禁止未经确认合并 main。
- 结论写入 `CODEX_REVIEW.md`（或返回文本由 Qoder 落盘），请明确列出：仍存在的缺陷、可接受的剩余风险、是否允许进入合并/后续实验讨论。
- 若判定某项未修复，请给出最小复现（命令 + 输入 + 期望/实际），Qoder 将按新证据继续修复，不以测试通过代替行为验证。

## 5. 已知剩余边界（请评估是否接受）

- 本窗口正式 checkpoint 为旧格式，无 manifest；严格 manifest 校验仅适用于新产生的 checkpoint。旧 checkpoint 已做只读结构核验，未改写。
- 未实现跨进程 GPU/run 互斥锁；本轮不启动训练。
- 掉电写盘、磁盘不足、Windows 长跑、监控重启重附着未做实机验收。
- 暂停恢复等价的 3.1e-05 历史数字仍缺独立对照收据，报告未改写。
