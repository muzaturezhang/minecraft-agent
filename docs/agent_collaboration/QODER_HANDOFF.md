# Qoder 交接文档（QODER_HANDOFF）

> 更新时间：2026-12-13（Final Research Release 1.0 收尾；历史轮次内容保留于第 1–10 节；Release 1.0 Targeted Correction 见第 12 节）
> 最新分支：`release/final-release-1.0-corrections`（本地，未 push，未合并 main；Release 1.0 的提交保留在 `release/final-release-1.0`）
> 历史分支：`fix/supervisor-recovery-integrity`（第 1–9 节）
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

## 11. Final Research Release 1.0（2026-12-13）

### 11.1 结论与范围

- 以独立审计（2026-12-13，**PASS WITH WARNINGS**）为最终依据，将阶段 A 成果整理为可复现的研究发布；本轮**未新增训练、未新增 A/B、未修改模型权重、奖励函数、历史实验结果与 Test 250，未继续重构 Supervisor**。
- Supervisor 状态保持 **EXPERIMENTAL — NOT APPROVED FOR UNATTENDED RECOVERY**；本阶段所有新增训练均为人工监督的顺序执行，未使用自动恢复。
- 关键数字保持审计口径：12 步主评估 Baseline/A/B = 116/119/120；16 步主/重复 = 122/121、118/119、123/124；三 seed 12 步均值 A 121.0（SD 2.291）、B 119.333（SD 2.466441→2.47）；A−B 配对均差 +1.667 个任务，95% 描述性 t 区间 [−9.19, +12.52]；**不声称统计显著优势**。

### 11.2 最终 Git 状态（本地，未 push）

- 起点：`exp/final-improvement-sprint` @ `1a8d3d8`（预注册 `af6b6b7` 与脚本 `1a8d3d8` 保留）。
- 发布分支：`release/final-release-1.0`（自 `1a8d3d8` 创建）。
- 提交：
  - `f12e79d` release: add final sprint pipeline, repeat configs and protocol addendum
  - `feb1dbf` release: record final sprint analysis, run logs and training records
  - 本文件所在提交（HEAD）：QODER_HANDOFF 更新
- 保留为未跟踪、未提交：`runs/final_sprint/eval*/…/evaluation.json`（17 份新评估 JSON，含在发布证据 ZIP 与桌面发布包中）、checkpoint 权重（`*.safetensors`、`*.pt`）、`rollouts.jsonl`、`runs/final_sprint/smoke_*` 与 gitignored 的 `outputs/`。
- `docs/agent_collaboration/CODEX_REVIEW.md` 的既有修改非本轮产生，未提交、未触碰。
- 未覆盖 main、未删除旧分支、未强制推送、未修改历史实验提交。

### 11.3 桌面交付物与 SHA256

> 以下为 Release 轮记录；Targeted Correction 后的最终交付物与哈希见第 12.3 节。

发布目录：`C:\Users\pc\Desktop\Minecraft-Agent-Final-Release-1.0\`（149 个文件；`audit/SHA256_MANIFEST.txt` 覆盖除自身外 148 个文件，`sha256sum -c` 全部通过）。

| 交付物 | 大小/条目 | SHA256 |
|---|---|---|
| `Minecraft-Agent-Final-Research-Report.md` | 466 行 | `4f24b04a77c27633de9424b3bea528cfc522ab3d6f0318a86d654d428de2c712` |
| `Minecraft-Agent-Final-Release-Evidence.zip` | 1,925,777 B / 230 条目 | `5ef1925cb7435dd0951863de15afb1d1f30c38845fa6a765f230595bdc78f296` |
| 发布目录 SHA256 清单 | 148 行 | `a407fd008644ad65fbfebcb42bcaaba7b409a5ac0930dd98538ad24725283215` |
| 发布目录 `README.md` | — | `e69eb82f8dd8bdf4a20aea177ef58f15c175f715c2f221ca65c11ddd7c1a08ec` |
| `Minecraft-Agent-Final-Independent-Audit.md` | 审计报告 | `f966c3da595b2ad082263ec12bdf25feef4c6a483a55b3dd974ff9e75ab25d77` |
| `Minecraft-Agent-Final-Independent-Audit-Evidence.zip` | 500,903 B | `eadadcd6fbb44f236a242a9813eafa295724d973e01e1ad68fbaab7b7601df1a` |
| `Minecraft-Agent-Final-Improvement-Evidence.zip`（历史） | 1,208,794 B | `c3f48751e5d427b806e04c02f8f8722cf371c333f81da651986122eaab70bb18` |
| `Minecraft-Agent-Final-Improvement-Report.md`（历史） | — | `1a43992ea8f0785a582cc06b7d48ee8276a0770d387a26be160e9ea5a0f68f8c` |

`Minecraft-Agent-Final-Release-SHA256.txt`（桌面）包含上述八项；`sha256sum -c` 全部通过。ZIP 解压后内部 `SHA256SUMS.txt` 229 项全部通过（不含自身），含 20 份评估、四份原始训练日志、代码快照与 `git_info.txt`；无模型权重或凭据。

### 11.4 验证结果（发布前）

- 20 份评估逐份复算成功数与报告一致；全部发布 JSON 可解析；发布清单 148/148 通过。
- 冻结资产复核：`rl_78`、`sft_warmup`、A/B seed42 checkpoint、Recovery/Curriculum 池、tasks/recipes 哈希全部未变；`data/` 工作区干净。
- 报告与文档：18 节齐全；27 次翻转、95→87 失败、4→19 循环、25→37 连续重复、Baseline 新增成功步数 14/14/13/8/12/14 均与审计一致；非确定性根因表述为"未完全解释"；Supervisor 标记存在于 README、报告、Limitations 与 Supervisor_Status。
- 历史事实已记录：原 Improvement Evidence ZIP 缺四份原始 `train.log`（本发布已包含并与审计副本逐字节一致）。

### 11.5 下一步

等待 Codex 最终复审；复审通过且用户明确确认前，不 push、不合并 main、不启动新训练。补充重复协议的 Git 跟踪强度弱于主计划（审计已披露），如需补强可在复审后单独提交或注明。

---

## 12. Release 1.0 Targeted Correction（2026-12-13）

### 12.1 范围与结论

- 依据 `docs/agent_collaboration/FINAL_RELEASE_REVIEW.md`（第二轮复审，结论 FAIL）对 Release 1.0 做最小范围修订：只修正事实表述与证据包缺失，**不重新训练、不重新评估、不修改任何历史实验结果、模型权重、数据池与 Test 250**。
- 修订覆盖：Baseline 16 步表述（6 条新增成功中仅 2 条在 12 步内完成）、valid150 构成（150 个唯一任务/场景组；1 主指令 + 2 语言变体，评估用变体 0）、四条同前缀轨迹归因（预算截断 vs 未定位分叉）、新增 `failures.md`（由两份失败 JSON 重算）、optimizer 步数 92–100、池单位（890 键/1,375 前缀；1,400/2,712）、27 次翻转引用、0–3 任务波动、"事后归档"表述、审计包 16 JSON + 3 CSV。
- 逐项前后对比与数据来源见桌面 `Minecraft-Agent-Final-Release-1.0-Correction-Report.md`。

### 12.2 Git（本地，未 push）

- 修订分支：`release/final-release-1.0-corrections`（自 `release/final-release-1.0` @ `ce23976` 创建；`f12e79d`/`feb1dbf`/`ce23976` 三次 Release 提交完整保留）。
- 提交：
  - `6284d62` release: add failure markdown report generated from frozen failure JSONs（新增 `scripts/build_failure_markdown.py` 与 `runs/final_sprint/analysis/failures.md`）
  - 本文件所在提交：QODER_HANDOFF 更新（修订记录）
- `docs/agent_collaboration/CODEX_REVIEW.md` 的既有未提交修改非本轮产生，未提交、未触碰（diff 145 行；文件 SHA256 `7c1b11f317cfa01922c6beada18bfd5457ee23134ed94e8499c0e3deba9dd3e2`；备份保留于原临时目录）。
- 未修改 main（`5f3f195`）、未推送、未强制推送、未合并、未删除分支。

### 12.3 最终交付物与 SHA256（修订后）

| 交付物 | 大小/条目 | SHA256 |
|---|---|---|
| `Minecraft-Agent-Final-Research-Report.md` | 466 行 | `d013de5535bd7a1cb8dc022e12bfb05bedac221febec6ebbbd7fa6c5617d48d5` |
| `Minecraft-Agent-Final-Release-Evidence.zip` | 1,936,124 B / 232 条目 | `d62390fc4e13159d7503daeca2e8c084462f76dc87fdbef9c6b89542d9ccf251` |
| 发布目录 SHA256 清单 | 149 行 | `4b1e7a7caf0eee6b60d1529544e3acf167b5dd45b0ce2f0dcd53be235abc67f9` |
| 发布目录 `README.md` | — | `e8f19307e3839a136f768983175c3850dba84a0aae1f91ff97232a196e984e1c` |
| `evaluations/failure_analysis/failures.md` | 7,377 B | `3d2d39e1d06cbbe0687848a0c0b52dc53db7ee823d57aa825b7a92a946bdc2ea` |
| `Minecraft-Agent-Final-Independent-Audit.md`（不变） | 审计报告 | `f966c3da595b2ad082263ec12bdf25feef4c6a483a55b3dd974ff9e75ab25d77` |
| `Minecraft-Agent-Final-Independent-Audit-Evidence.zip`（不变） | 500,903 B | `eadadcd6fbb44f236a242a9813eafa295724d973e01e1ad68fbaab7b7601df1a` |
| `Minecraft-Agent-Final-Improvement-*`（历史，不变） | — | `c3f48751…bb18` / `1a43992e…f8c` |

桌面 `Minecraft-Agent-Final-Release-SHA256.txt` 包含上述八项，`sha256sum -c` 全部通过。ZIP 解压后内部 `SHA256SUMS.txt` 231 项全部通过（不含自身）；`git_info.txt` 记录打包时分支 `release/final-release-1.0-corrections`、HEAD `6284d62`。

### 12.4 验证结果（修订后）

- 发布清单 149/149 OK；ZIP CRC OK、解压可完整提取、内部 `SHA256SUMS.txt` 231/231 OK；`failures.md` 已在 ZIP 内；无模型权重、优化器状态或凭据。
- 报告双副本逐字节一致（`d013de55…`，466 行，18 节结构未变）；README/Methodology/Limitations/Evidence_Inventory/Reproduction_Guide/training_summary 的受影响表述已统一修订。
- 冻结资产 17/17 未变（模型、池、tasks/recipes、Test 250、三份历史评估）；20 份评估 JSON 与全部训练记录未改动。
- `failures.md` 全部数字由 `failure_analysis.json` / `failure_analysis16.json` 重算并交叉断言（95→87、L1 36→36 / L2 59→51、4→19、25→37、24→36、首错中位 3/2/2.5→3/2/2），生成脚本为 `scripts/build_failure_markdown.py`。
- 本轮未启动训练、推理或 A/B 实验；未覆盖 `CODEX_REVIEW.md`。

### 12.5 下一步

- 等待 Codex 最终复审；复审通过且用户明确确认前，不 push、不合并 main、不启动新训练。
