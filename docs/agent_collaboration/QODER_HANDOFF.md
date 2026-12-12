# Qoder 交接文档（QODER_HANDOFF）

> 更新时间：2026-12-12 21:10 +0800
> 关联 commit：`fix/supervisor-reliability-audit` 分支（冻结 73fe8d9；修复 9363800、d7b320c、f831164、8c80bf8）
> 负责人：Qoder（Lead Developer / Experiment Executor）
> 接收方：Codex（Independent Code Reviewer / QA）

## 1. 任务目标与结论

本轮按用户指令处理 `CODEX_REVIEW.md` 的全部 FAIL 项（B1–B8），保护正式实验资产，准备复审：

- 不启动训练、不启动 A/B、不修改正式模型、不改变 RLOO 算法、不改历史实验结果、不合并 main。
- 所有修复在独立分支 `fix/supervisor-reliability-audit`，按缺陷拆分提交；文档更正单独提交。
- 每个缺陷提供：原始复现（冻结 73fe8d9 代码）、修复后复现、对应回归测试。
- 详细证据见桌面 `Minecraft-Agent-Supervisor-Fix-Report.md` 与 `Minecraft-Agent-Supervisor-Fix-Evidence.zip`。

状态：**修复完成，等待 Codex 复审**。原始 `CODEX_REVIEW.md` 未改动，作为审查记录保留。

## 2. 分支与提交

| 项 | 值 |
|---|---|
| 分支 | `fix/supervisor-reliability-audit`（本地，未 push，未合并 main） |
| 冻结起点 | 73fe8d9 "Freeze formal A/B run code (7bb1b83 + experiment-only patch)" |
| 9363800 | checkpoint 原子发布 + 严格校验；training 组后处理顺序（B2/B3/B5） |
| d7b320c | supervisor metrics tail、checkpoint 接线、退出/暂停状态机、身份溯源（B1–B4） |
| f831164 | analyzer lineage/缺测状态 + recheck_evaluations.py（B6） |
| 8c80bf8 | 31 项回归测试 |
| 文档提交 | 本目录协作文档（B7/B8 更正与状态更新） |

冻结提交内容：正式运行工作区版本 `scripts/train_supervisor.py`（SHA256 `d3a08052…`）与 `scripts/analyze_experiment.py`（SHA256 `747a3833…`）。原始实验 commit 7bb1b83 与 `git_dirty=true` 事实保留，不改写。

## 3. 缺陷修复对照

| 缺陷 | 修复 | 关键文件 | 测试 / 复现 |
|---|---|---|---|
| B1 半行永久丢失 | `MetricsTail` 只消费换行结尾记录；半行不推进 offset；坏行只报一次；截断重置并告警 | `scripts/train_supervisor.py` | `MetricsTailTests`；repro B1：旧实现丢 update 2，新实现恢复 |
| B2 checkpoint 发布竞态 | 隐藏 staging 目录写完、校验必需文件后 `os.replace` 原子发布；失败清理；扫描只认最终目录 | `src/rl/checkpointing.py`、`src/rl/training.py` | `CheckpointLifecycleTests`；repro B2：旧扫描接受写一半目录并暂停，新实现失败不产生最终目录 |
| B3 校验过松 | 必需文件、manifest 自哈希、逐文件 SHA256/字节、adapter safetensors、LoRA r、training_state 键、优化器/调度器/RNG、config/source 哈希；恢复前重验字节 | `src/rl/checkpointing.py`、`scripts/train_supervisor.py` | `CheckpointVerificationTests`；repro B3：旧校验 `valid=true` 接受文本 adapter，新校验拒绝 |
| B4 终态误判 | `validate_pause_state` / `validate_completion` / `classify_exit`：PAUSED/COMPLETED 仅 exit 0 且产物验证通过；否则 FAILED/INCOMPLETE；未知异常默认不自动恢复 | `scripts/train_supervisor.py` | `ExitSemanticsTests`；repro B4：旧实现 exit 1+marker→PAUSED、exit 0 无产物→COMPLETED；新实现 FAILED/INCOMPLETE |
| B5 暂停跳过组后处理 | `group_epilogue`：验证 → 停止阈值 → 最终组判断 → 暂停；暂停不再跳过 validation/best/阈值 | `src/rl/training.py` | `GroupEpilogueTests`；frozen 源码行号对照 |
| B6 分析回滚/缺测/覆盖 | `load_metrics` 按 update 回滚 lineage，superseded 单独计费；无信号/缺 token/空 run 显式状态；`--out` 默认拒绝覆盖 | `scripts/analyze_experiment.py`、`scripts/recheck_evaluations.py` | `AnalyzerLineageTests`；repro B6：旧 loss 251.75，新 2.5 |
| B7 报告 weight_decay 与归因 | 报告 Rev2：0.01→0.0；删除 bf16 因果；改“未损害基线”表述；保留 Rev1 原文 | 桌面报告、`EXPERIMENT_REGISTRY.md`、`DECISION_LOG.md` D-004/D-010 | 报告修订记录；配置/优化器只读复核 |
| B8 复现命令与 best 表述 | 复现命令补 `--name`、`--adapter`；澄清 best 副本与 checkpoint_100 最终评估关系 | `EXPERIMENT_REGISTRY.md` §5、`DECISION_LOG.md` D-010 | 见文档 diff |

## 4. Supervisor 身份溯源（新增）

每次 supervisor 启动写 `supervisor_identity.json`：git HEAD/branch/dirty、supervisor 脚本 SHA256、config 与 config_used SHA256、Python/PyTorch/CUDA 版本、平台/主机、启动时间；dirty 时保存 `workspace_changes.patch` 及 SHA256、未跟踪文件清单，并把 SHA256 写入状态与最终摘要。dirty 工作区不会被误报为干净 commit。

## 5. 受保护资产（本轮只读复核，全部未变）

| 资产 | SHA256 |
|---|---|
| models/rl_78 adapter | `3d785b054c7719a011626463575b5255b11e6c1d8a7be2a928d6a05c2899d049` |
| models/sft_warmup adapter | `968b7966d31691b0a6d4aff231bff5a26383deb70c8788df3f1dd377aedaff1d` |
| A checkpoint_100 adapter | `18949034f80e42cd316ea51cbe33f571c01a212cc226adfda3d63f038531f643` |
| B checkpoint_100 / best_100 adapter | `a0312030f446ad9f19991a3f35e96b73c337596e146c4886781c853af340b023` |
| Recovery v2 pool | `87d3fdc282a7b37ab75bfc43c5cba8e2e6eb4be10540ead0b21c4e8cc4bbf4f8` |
| Curriculum v2 pool | `491fa6590bdfd52fbe46043da1ca6755e19592a52bc9d9f2da7d2fe0f30b5c44` |
| tasks / recipes | `0348ae37…` / `1a5274e7…` |
| 三份 valid150 evaluation.json | `a2021a64…` / `ed31379c…` / `75935621…` |
| 原始报告 Rev1 / 原始 Evidence ZIP | `7ee11e5e…` / `223cdee9…` |

Formal checkpoint 结构复核：update 100，adapter 9,204,512 bytes，r=8，224 个优化器张量状态，step 97/94，config 与 AdamW param_groups `weight_decay=0.0`；旧格式无 `checkpoint_manifest.json`，严格 manifest 校验仅适用于新产生的 checkpoint，旧 checkpoint 仅做只读结构核验，未改写。

## 6. 测试与验证（本轮实测）

| 检查 | 结果 |
|---|---|
| `PYTHONUTF8=1 python -m unittest discover -s tests -v` | 145 tests OK（原有 114 + 新增 31），exit 0 |
| Mineflayer `npm.cmd test` | executor unit checks passed，exit 0 |
| `scripts/audit_isolated_pools.py` | exit 0；持久化隔离零命中 |
| `scripts/audit_success_semantics.py` | exit 0；1,400 参考路线与 v2 前缀通过 |
| `scripts/recheck_evaluations.py` | exit 0；116/119/120，任务集与 run_context 顺序一致 |
| 新 analyzer 复算 A/B | exit 0；`status=ok`，superseded 0，与归档分析逐字段一致 |
| `outputs/audit/fix_repro/repro_defects.py` | exit 0；B1–B6 旧/新行为对照已存档 |

日志位于 `outputs/audit/fix_repro/logs/`，复算 JSON 位于 `outputs/audit/recompute/`，复现结果位于 `outputs/audit/fix_repro/repro_results.json`。

## 7. 已知边界与未覆盖项（不隐瞒）

1. 旧 checkpoint（本窗口正式产物）无 manifest，无法事后获得写入时的绑定摘要；新格式从下一次训练起生效。本轮未启动训练，未生成新格式正式 checkpoint。
2. 未实现跨进程 GPU/run 互斥锁；单写者与单实例仍靠运行规程保证。本轮不启动训练，此项留待后续。
3. 掉电写盘、磁盘不足、原生 Windows 长跑、监控重启重附着未做实机验收；本轮只增加代码路径与测试，不宣称已验收。
4. 暂停恢复等价性历史 3.1e-05 仍缺独立对照收据；报告保留原记录，未改写。
5. 在线组合暴露（训练期探索遇到保留组合）继续在实验登记与报告中如实保留。

## 8. 复审请求

请 Codex 在本分支只读复审：优先验证 B1–B4 的状态机与校验、B5 的组后处理顺序、B6 的 lineage 与缺测语义，并确认文档更正未改变实验结论。复审提示词见 `CODEX_REREVIEW_REQUEST.md`，逐项证据索引见桌面 Fix Report。审查方式：独立副本/克隆只读，不修改本工作区；结论写入 `CODEX_REVIEW.md` 或返回文本。
