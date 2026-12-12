# Qoder 交接文档（QODER_HANDOFF）

> 更新时间：2026-12-12 16:45 +0800
> 分支：`fix/supervisor-recovery-integrity`（本地，未 push，未合并 main）
> 负责人：Qoder（Lead Developer / Experiment Executor）
> 接收方：Codex（Independent Code Reviewer / QA）

## 1. 本轮目标与结论

按第二轮 `CODEX_REVIEW.md` 的 F1–F5、R1–R4 要求，只修复 supervisor 手动恢复安全与终态判定，不新增业务功能、不训练、不改正式资产：

- **F1**：CLI `--resume`、自动恢复、supervisor 重启恢复、直接 worker 恢复全部经过统一 `admit_resume`，任一校验失败在 Popen 前拒绝。
- **F2**：恢复运行按完整实验计划判断终态；从第 2 组恢复并完成 2/3/4 组时进入 `COMPLETED`。
- **F3**：`run_complete.json` 严格 schema + 全身份哈希交叉核验；数组、null、缺字段、错哈希均不能 COMPLETED。
- **F4**：`status.showUntrackedFiles=no` 下仍能识别仅未跟踪文件的 dirty 工作区。
- **F5**：零指标行的恢复 attempt 以验证过的父 checkpoint update 回滚 lineage，不再把被丢弃的尾部计入实验。

状态：**代码修复与测试完成，等待 Codex 第三轮独立审查**。本轮未启动训练、未启动 A/B、未修改正式模型或正式实验结果。

## 2. 分支与提交

| 项 | 值 |
|---|---|
| 起点 | `744b76e` Record second-round independent review |
| F1 | `da60340` fix: gate every resume through verified checkpoint admission |
| F3 | `a33cea2` fix: require a strict run_complete terminal manifest |
| F4 | `fd26efd` fix: detect untracked-only dirty workspaces in supervisor identity |
| F2 | `e6a02b6` fix: judge resumed terminal state against the full experiment plan |
| F5 | `0df1b39` fix: rewind analyzer lineage at a verified resume checkpoint |
| R4 | `5001c2e` fix: refuse implicit overwrite of evaluation recheck output |
| 测试 | `4a435ca` test: cover recovery denial and terminal-state integrity；`c86cfb1` test: accept legitimate zero-step optimizer state（R2） |
| 文档 | 本文件所在提交 |

每个修复独立提交；测试提交只新增断言与夹具，未删除原测试、未降低原断言。

## 3. 关键代码身份

| 文件 | HEAD SHA256 |
|---|---|
| `scripts/train_supervisor.py` | `b1638f06fdb50357bb1cdf7b676cafbf11b2997d46bee30af07f59687383ab85` |
| `src/rl/checkpointing.py` | `35c4ee26be8bc60ce4f26a0c45a965f9f4e2949a489816f2f7d58826eec23c8c` |
| `src/rl/training.py` | `7e2c847c87581b1fbcbc38ebcd2dcfd04f73b13bf81198d31571e43736196fb3` |
| `scripts/analyze_experiment.py` | `a84806c68ff464da26e4d3b7ad0e6da392f45fba10be488832691287e42b419c` |
| `scripts/recheck_evaluations.py` | `406a5735dd2677398c5de14ca87493ebfd9dd45b98948b11ae3b7a772a45a945` |
| `tests/test_supervisor_reliability.py` | `d1830e0749e107da01c63e03cf4c6a3862de1415a110f943c9169b7e172c30dc` |

冻结第二轮代码（复现原始缺陷用）：`outputs/audit/recovery_fix/frozen_round2/`，supervisor `52183165…`，checkpointing `e939019b…`。

## 4. 原始缺陷复现 / 修复后复现

统一脚本：`outputs/audit/recovery_fix/fix_repro/repro_supervisor_round3.py`，结果 `frozen.json` / `current.json`。冻结代码与当前代码使用同一场景，全部为临时合成资产，`subprocess.Popen` 在 F1 中被记录器替换，未启动训练。

| 缺陷 | 冻结代码结果 | 当前代码结果 |
|---|---|---|
| F1 手动恢复损坏 adapter | Popen 调用 1 次，`--resume` 直接传损坏目录，state=`RUNNING`，未拒绝 | Popen 调用 **0** 次，state=`FAILED`，`recovery_rejected=true`，exit code **4** |
| F2 从第 2 组恢复到第 4 组 | `completed=false`，错误 `supervisor did not observe updates [1, 2]`（会 INCOMPLETE） | `completed=true`；B11b 直接走 `check_exit` 后 state=`COMPLETED`，exit code 0 |
| F3 `run_complete.json` 为数组 | `completed=true` | `completed=false`，`root must be a JSON object` |
| F3 `source_sha256` 被伪造 | `completed=true` | `completed=false`，`source hash differs from running assets` |
| F4 仅未跟踪文件 + `showUntrackedFiles=no` | `git_dirty=false`，未记录未跟踪文件 | `git_dirty=true`，`untracked_files=[untracked-only.txt]` |
| F5 子 run 零指标行、从 checkpoint_3 恢复 | 接受 4 行，尾部未回滚 | 接受 3 行，回滚 1 行/4 秒，resume_update=3 |

F1 的统一入口覆盖：manual CLI、automatic crash recovery、restart scan→spawn、direct `train_rl.py --resume`；校验顺序为路径/manifest/必需文件/adapter SHA/optimizer/scheduler/RNG/global step/config/data/source/actor/reference/supervisor，再建私有快照并二次核验，最后才 Popen。快照路径传给子进程，原始 checkpoint 之后被替换也不影响已准入状态。

## 5. 终态与状态机

- 覆盖率 = 已验证历史前缀 ∪ 当前 attempt 实际观测组；恢复会显式丢弃父 update 之后的尾部。
- 终态必须同时满足：完整计划组覆盖、最终 checkpoint 存在且通过身份/哈希校验、metrics/rollouts 行集合精确、`run_complete.json` 严格有效、`run_id` 一致。
- `COMPLETED`/`INCOMPLETE`/`FAILED` 均由审计状态机 `set_state` 记录；进程 exit 0 本身不等于实验完成。
- `PAUSED→RUNNING` 必须显式用户授权；验证失败不能进入 `RECOVERY_READY`；损坏终态 manifest 只能 INCOMPLETE/FAILED。

## 6. R1–R4 处置

| 风险 | 处置 |
|---|---|
| R1 发布缺 manifest 目录 | `publish_checkpoint` 在更名前验证 manifest；新增 `test_publish_without_manifest_is_rejected`，缺 manifest 不产生最终目录 |
| R2 零步 AdamW 被误判丢失 | 用显式 `optimizer_steps` 区分合法零步与丢失状态；新增 `test_legitimate_zero_step_optimizer_state_is_accepted`，非零步缺失仍拒绝 |
| R3 无跨进程 GPU/run 锁、无掉电/磁盘实机验收 | 本轮不伪称已解决；仍列为已知边界（§8） |
| R4 `--out` 可静默覆盖 | `recheck_evaluations.py` 要求显式 `--overwrite`；新增覆盖拒绝测试 |

## 7. 测试与回归（HEAD 实测）

| 检查 | 命令 | 结果 |
|---|---|---|
| supervisor 可靠性 | `python -m unittest tests.test_supervisor_reliability -v` | **70 tests OK**，exit 0 |
| Python 全量 | `python -m unittest discover -s tests -v` | **184 tests OK**，25.283s，exit 0 |
| Mineflayer | `cd mineflayer && npm.cmd test` | executor unit checks passed，exit 0 |
| v2 隔离 | `python scripts/audit_isolated_pools.py` | exit 0；持久化隔离 0 命中 |
| 成功语义 | `python scripts/audit_success_semantics.py` | exit 0；1,400 scenes、1,375/1,375/2,712 前缀通过 |
| 450 轨迹复算 | `recheck_evaluations.py --baseline … --post A=… --post B=…` | 116/119/120，任务集/顺序一致，exit 0 |
| P0 祖先 | `git merge-base --is-ancestor e807104/87a03b2/d3b3f6b HEAD` | 均为祖先，exit 0 |
| 空白检查 | `git diff --check` | 无输出，exit 0 |

负向测试共 26 项（A1–A10、B11–B27）均要求显式拒绝；A10 与 F1 复现均验证 Popen 调用次数为 0。另新增 B11b/B17b 直接检查 `check_exit` 的 `COMPLETED`/`INCOMPLETE` 状态迁移。

## 8. 受保护资产（只读复核，未变化）

| 资产 | SHA256 |
|---|---|
| models/rl_78 adapter | `3d785b054c7719a011626463575b5255b11e6c1d8a7be2a928d6a05c2899d049` |
| models/sft_warmup adapter | `968b7966d31691b0a6d4aff231bff5a26383deb70c8788df3f1dd377aedaff1d` |
| A checkpoint_100 adapter | `18949034f80e42cd316ea51cbe33f571c01a212cc226adfda3d63f038531f643` |
| B checkpoint_100 adapter | `a0312030f446ad9f19991a3f35e96b73c337596e146c4886781c853af340b023` |
| Recovery v2 pool | `87d3fdc282a7b37ab75bfc43c5cba8e2e6eb4be10540ead0b21c4e8cc4bbf4f8` |
| Curriculum v2 pool | `491fa6590bdfd52fbe46043da1ca6755e19592a52bc9d9f2da7d2fe0f30b5c44` |
| tasks / recipes | `0348ae37…a4c7` / `1a5274e7…2c7d` |
| 三份 valid150 evaluation.json | `a2021a64…edf3` / `ed31379c…8c4c` / `75935621…c943` |
| 原始 Evidence ZIP | `223cdee9b5174097db9f83028a714de526e4cbf28a0f5ca673ccd6e34abc34b0` |

完整哈希见 `outputs/audit/recovery_fix/fix_repro/protected_assets_sha256.txt`。

## 9. 已知边界与未覆盖项（不隐瞒）

1. 未在 GPU 上启动真实训练；F1 的“不启动子进程”通过 Popen 记录器/断言验证，不是实机长跑验收。
2. 新严格 manifest 仅适用于新产生的 checkpoint；历史正式 checkpoint 无 manifest，未改写、未重新标注完成状态。
3. 掉电、磁盘耗尽、原生 Windows 长跑、监控重启重附着未做故障注入。
4. 跨进程 GPU/run 互斥仍靠单写者运行规程，代码未新增锁。
5. 本轮只修 supervisor 恢复/终态与分析 lineage，未改变 RLOO 算法、超参数、正式实验结果或 Test 250 隔离。

## 10. 交付物与下一步

- 桌面报告：`Minecraft-Agent-Supervisor-Recovery-Fix-Report.md`
- 桌面证据：`Minecraft-Agent-Supervisor-Recovery-Fix-Evidence.zip`
- 仓库证据：`outputs/audit/recovery_fix/fix_repro/`（冻结/当前复现、测试日志、审计日志、受保护哈希、提交 diff）
- 下一步：Codex 只读复审 F1–F5、R1–R4；复审通过且用户明确确认前，不 push、不合并 main、不训练。

最终约束沿用用户指令：本轮不启动训练、不启动 A/B、不修改正式模型与正式实验结果、不合并 main、不覆盖其他 Agent 工作；完成后停止，等待 Codex 第三轮独立审查。
