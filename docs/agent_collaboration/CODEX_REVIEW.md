# Minecraft Agent 独立审查记录

审查人 Codex。审查日期 2026-12-12（Asia/Shanghai）。审查提交 7bb1b83e1eb53e9fb9e6bc4fd917406eb865e2a0，所在分支 fix/rl-p0-3-success-semantics。正式实验版本另含未提交的 Supervisor 补丁。

## Review Summary

**FAIL。暂缓 Supervisor 以可无人值守、可验证恢复的状态验收。** 复现了指标半行永久丢失、Checkpoint 发布竞态、无效配对被接受、终态误判和恢复后分析使用旧数据等问题。两次正式运行各只有一个 attempt，均正常退出，相关异常路径没有发生。两臂原始产物和 valid150 成绩保留为现有实验记录。

已读取 PROJECT_STATE.md、TASK_BOARD.md、QODER_HANDOFF.md 和 EXPERIMENT_REGISTRY.md，并审阅 DECISION_LOG.md。发现补充交接材料是在第一次文件检查之后落地的。本轮以补齐后实测文件为准，仅写本审查记录。所有复现均使用临时数据、已有记录或 CPU 回放。

## Verified Changes

### Git 和正式实验代码

- HEAD 相对 d3b3f6b 仅增加 Qoder 的提交 7bb1b83。diff 为新增 configs/rl_smoke_local.json、scripts/train_supervisor.py，以及 src/rl/training.py 的 token 统计和暂停逻辑。P0-1 e807104、P0-2 87a03b2、P0-3 d3b3f6b 的祖先检查均退出 0。GitHub origin 上查询到的分支为 main，指向 5f3f195。相对 origin/main 为远端独有 0、本地独有 5。git diff --check 通过。
- 共享工作区无暂存修改。scripts/train_supervisor.py 已修改，scripts/analyze_experiment.py 与六份协作文档未跟踪。实验归档的 git_status.txt 比当前少六份协作文档，符合实验完成后补材料的时序。
- 证据包 Minecraft-Agent-Final-Experiment-Evidence.zip 的 220 个条目 CRC 正常，manifest 列出自身以外的 219 个条目。12 条资产 SHA256 均与本地文件实算匹配。包内未发现权重、常见私钥文件或已扫描的凭据标记。资产哈希清单用于核对相应本地资产。
- ZIP 的两份补丁与当前 git diff d3b3f6b..HEAD、git diff HEAD 逐字节相同。分别以 SHA256 dc6b30f5f6b76b0282fa85c293e37d2006244cd789383a1c1b85355d5775032e 和 96fcfa8e702f81296488675e55cdb8b9eb352dae5abbd087936b4b452f82dfa2 保存。在独立临时目录取 d3b3f6b 源文件并逐份执行 git apply --check 和 git apply。显式使用 core.autocrlf=false、core.eol=lf 后，复建的训练代码、烟测配置及 Supervisor 文件均与当前逐字节相同。两份补丁不包含未跟踪的分析脚本。ZIP 的分析脚本副本独立保存，也与当前逐字节相同。
- ZIP 与工作区 Supervisor 的 SHA256 为 d3a080528d8a9314f4e9e7862af1be4849336120248f88305ecae85775d4a9ca，分析脚本为 747a3833a452fa378efc06418ac28d712420227935e38fd5bb65ffaffeb747ac。A/B 的 run_context.json 均记录 commit 7bb1b83 与 git_dirty=true，各自记录的 23 个源码或数据哈希及 config_used.json 哈希全部与本地匹配。三份评估上下文列出的哈希也全部匹配。仓库 HEAD 单独检出时仍会触发 Supervisor 的已提交版 tell() 错误。正式实验能正确采集 100 条更新，运行行为与保存的工作区版一致。Supervisor 自身当次启动的文件哈希未在运行时固定，见 Missing Evidence。

### P0 修复、模型与数据

- P0-1 角色选择与权重校验代码保留，两臂上下文记录相同的 rl_78 和 sft_warmup 起点。重新计算两个权重文件 SHA256，分别为 3d785b054c7719a011626463575b5255b11e6c1d8a7be2a928d6a05c2899d049 和 968b7966d31691b0a6d4aff231bff5a26383deb70c8788df3f1dd377aedaff1d。正式两臂 checkpoint_100 的权重独立复算，分别为 18949034f80e42cd316ea51cbe33f571c01a212cc226adfda3d63f038531f643 和 a0312030f446ad9f19991a3f35e96b73c337596e146c4886781c853af340b023，与各自评估上下文一致。B 的 best_100 权重与最终 checkpoint 同哈希。
- P0-2 的独立扫描和 P0-3 的成功语义审计均通过。冻结 8 个文件、两个 v2 Pool 的哈希一致。1,400 条参考路线通过。Recovery 与 Curriculum 的 1,375 条错误前缀各通过，2,712 条 Bridge 前缀通过。两种组合口径的持久化前缀命中均为 0。
- A/B 已记录的训练任务、候选训练任务和开发验证任务与 Test 250 ID 的交集均为 0。三次最终评估的任务 ID 均精确匹配冻结 valid150，顺序与各自 run_context 一致。Test 250 仅在离线冻结资产检查、参考路线和保留组合定义中读取，本轮无 Test 250 模型评估。
- 正式训练的 rollouts.jsonl 显示，允许的在线探索确实遇到保留组合。全调用口径下，有非零 objective 步的主组命中 A 52 次、B 64 次，局部分支 A/B 各 20 次，按日志事件计数。仅成功调用口径分别为主组 51/58、局部分支 19/29。B 的持久化事件有 107 次接受、18 次重复、4 次因保留组合被拒。独立从 B checkpoint_100 的课程快照回放 1,457 条错误前缀，其中 100 条来自 current_policy_success，全部为训练场景，两种口径均零命中。此项支持持久化隔离，在线模型暴露应在实验报告中如实列出。依据 src/rl/isolation.py:90、两臂 rollouts.jsonl、B checkpoint_100/training_state.pt。

### 正式结果复核

独立按逐任务记录计数，并使用当前规则回放了 450 条预测轨迹。任务成败、奖励、动作历史与执行信息均无差异。仅处理已有预测产物。

| 项目 | 本机基线 | A（Recovery） | B（Curriculum） |
|---|---:|---:|---:|
| valid150 成功 | 116/150 | 119/150 | 120/150 |
| L0 / L1 / L2 成功数 | 30 / 46 / 40 | 30 / 48 / 41 | 30 / 50 / 40 |
| Schema 合法 | 1,044/1,044 | 1,038/1,038 | 1,035/1,035 |
| 执行成功 | 733/1,044（70.21%） | 687/1,038（66.18%） | 700/1,035（67.63%） |
| 评估生成 token | 20,764 | 20,513 | 20,638 |
| 主组 / 主组 episode | — | 100 / 400 | 100 / 400 |
| AdamW step | — | 97 | 94 |
| 训练采样动作数 / 生成 token | — | 4,608 / 90,857 | 4,515 / 89,883 |

正式训练的组号均按 1 至 100 连续出现。两个正式 checkpoint 的 AdamW 状态各包含 224 个参数，参数步计数分别为 97 和 94，和 signal_group 统计相符。A/B 的有效配置相对于各自交接文件只覆盖了 checkpoint_every_updates 50→10，score/grad 批量均为 1。各自只有一个 attempt，无暂停、自动恢复或失败退出。三次最终评估均为 valid、greedy 路径、无 ablation、variant 0、seed 42、12 步，共用基座/tokenizer 与 Reference。核查文件见 outputs/rl_handoff/2026-12-12_030747、outputs/rl_handoff_curriculum/2026-12-12_041638、outputs/supervisor/handoff_A_2026-12-12_030742、outputs/supervisor/handoff_B_2026-12-12_041631，以及 outputs/rl_evaluation 下 025237、040230、050819 三个目录。

A 相对基线 7 个转成功、4 个转失败。B 为 7 个转成功、3 个转失败。B 对 A 为 6 个转成功、5 个转失败。按共同 task_id 的双侧 exact McNemar 检验，三组 p 值依次为 0.549、0.344、1.000。仅说明这批任务的配对结果，单 seed 无法估计训练重复性。执行成功率在两臂都下降，“未损害基线”宜改为“本次任务成功率点估计上升，执行成功率下降”。同为 100 主组的预算可比，token、动作数与参数更新次数不同，没有固定资源比较证据。

## Confirmed Bugs

| 编号 | 严重度与路径 | 复现和影响 |
|---|---|---|
| B1 | Major，scripts/train_supervisor.py:199–219 | 在同一 metrics.jsonl 分两次写入一条 JSON。第一次只写前半，调用 parse_metrics，补后半和换行，再调用。工作区版两轮共读取 0 条，偏移走到文件尾 29。代码在确认换行前前移，消费未提交半行。完整 CRLF 记录和空行的读法正常。HEAD 版还会在一条完整行上抛 OSError: telling position disabled by next() call，该错误已在工作区版修掉。 |
| B2 | Major，scripts/train_supervisor.py:245–263、src/rl/training.py:157–167 | 临时创建 checkpoint_10 空目录后调用 scan_checkpoints，触发 invalid checkpoint 暂停。补齐文件再扫描仍被 checkpoints_seen 忽略。训练端先建最终目录，再写 adapter 和状态，监控可看到正常的中间状态。锁定版本可因正常写入触发误停并错过可恢复快照。 |
| B3 | Blocker，scripts/train_supervisor.py:265–294、315–331 | 在临时目录用无效文本作为 adapter_model.safetensors 和 adapter_config.json，另存仅有 update、optimizer、python_rng 的 Torch payload，verify_checkpoint 实际返回 valid=true。再将路径加入历史候选、移除 adapter，latest_resume_checkpoint 仍选中它。当前校验没有验证 safetensors、完整状态或文件配对，也没有在恢复前重验。 |
| B4 | Major，scripts/train_supervisor.py:364–390、392–454 | 用假 child 返回 1，并提供空 pause_state.json，结果为 PAUSED。假 child 返回 0，仅观察到末组且无最终 Checkpoint，结果为 COMPLETED。代码用 marker 存在或最大观察组号代替连续性和提交证明。非零退出也没有区分可重试故障与训练自身的停止判定。 |
| B5 | Major，src/rl/training.py:267–299 | 在周期验证组 U（例如 50）预放暂停请求，按当前分支顺序会在写 pause marker 后直接返回，跳过该组 validation、best 更新及停止阈值检查。恢复从 U+1 开始，不会补 U 的组后处理。若 U 已达到停止阈值，暂停优先还会把应当停止的状态保存为可继续。现有烟测证明暂停与恢复可发生，未证明上述边界等价。 |
| B6 | Major，scripts/analyze_experiment.py:23–58、74–81 | 旧 attempt 覆盖组 1–3，实际从组 2 恢复，新 attempt 覆盖 3–4。旧/新组 3 loss 分别为 1000/3。分析输出 loss 序列为 1、2、1000、4，错误选用被回滚阶段。现有 acceptD2 日志确有组 3 重算。无信号组的样本中，signal-only 均值回退为全体均值 0.0。缺少生成 token 字段的旧评估也默认为 0，无法识别缺测。两臂本次单 attempt 和完整字段，已发布核心数字可独立重算。 |
| B7 | Major，桌面 Minecraft-Agent-Final-Experiment-Report.md §4.1、§7.1；docs/agent_collaboration/EXPERIMENT_REGISTRY.md §1 | 正式报告记 weight_decay=0.01。两配置、实际运行 config_used.json、run_context 和 checkpoint_100 的配置及优化器均提供 0.0 的核对路径，实测配置值为 0.0。历史 117 和本机 116 实际有 3 个转失败、2 个转成功，全在 L2。现有记录只能证明差异，无法单独识别 BF16 kernel 的因果作用。 |
| B8 | Minor，docs/agent_collaboration/EXPERIMENT_REGISTRY.md §5、scripts/train_supervisor.py:460；docs/agent_collaboration/DECISION_LOG.md D-010、src/rl/training.py:282–292 | 训练复现示例漏必需的 --name。评估示例未给 A/B 的 --adapter。D-010 写周期验证不参与 checkpoint 选择，但代码和 best_50/best_100 实例表明该验证选择 best 副本。最终 valid150 确认使用各自 checkpoint_100。 |

## Potential Risks

- **独占与监督丢失。** scripts/train_supervisor.py:333–356、392–454 未实现按 GPU 或 run 的互斥。创建新进程组后，Supervisor 退出或重启期间，没有已确认的独占锁和工作进程心跳。异常分支发出暂停请求后不等待有效应答。恢复默认可自动尝试，暂停超时可能持续循环，或者在允许 terminate 时转入自动恢复。长时间无指标只依赖一个计时器，较慢验证、磁盘写入或设备挂起难以区分。现有完整单次运行证明基本可用，连续 24 小时、系统重启和旧进程孤儿场景缺证据。
- **保护和覆盖。** scripts/train_supervisor.py:33–40、109、305–313、443–445 仅定时哈希六个启动时存在的文件。清单未覆盖 adapter_config、冻结样本文件和数据 manifest。路径消失会使计算哈希抛错。应将异常显式传入状态机。现有正式运行未发现资产改写。scripts/analyze_experiment.py:139–140 的 --out 使用 write_text，可覆盖已有路径。应限制到显式的报告输出位置并默认拒绝覆盖。
- **历史完整性。** Adapter、训练状态及本次最终评估的本地匹配坐实当前记录。证据包明确排除权重和训练状态，异机重评或续训还需保留可读且有配对 SHA256 的原始 Checkpoint。CRC 和 12 条资产哈希未提供全部 ZIP 成员的逐条 SHA256。
- **边界与体量。** metrics 文件被截断后会继续使用旧偏移，静默丢失新开头，在临时文件已复现。当前原始训练文件单写且未见截断。状态文件用直接覆盖写，监督日志和 checkpoint 没有持久化预算检查。长跑前应对磁盘不足和掉电提交单独验收。

## Test Results

| 检查 | 结果 |
|---|---|
| 隔离 Python 3.11，PYTHONUTF8=1，python -m unittest discover -s tests -v | 114 项通过，23.965 秒。原有 P0-1、P0-2、P0-3 测试均在套件内。 |
| mineflayer 目录 npm.cmd test | 退出 0，executor unit checks passed。 |
| python scripts/audit_isolated_pools.py 与 python scripts/audit_success_semantics.py | 均完成。独立持久化扫描零命中，1,400 参考路线及两套 v2 前缀通过。 |
| 对现有 valid150 产物做规则回放，不调用模型 | 450/450 与记录一致。 |
| 临时目录和假 worker 复现 | 观察到 B1、B2、B3、B4、B6 的实际错误行为。B5 是代码顺序和恢复入口的确定性证据。 |
| 运行证据的烟测 | acceptD2 日志记录 checkpoint_2 自动续跑、组 3 重做和组 4 暂停。实际 checkpoint_pause_4 的 224 项 AdamW 步数均为 4，后续烟测目录的 checkpoint_8 均为 8。没有重新启动任何训练。 |

7bb1b83 与工作区补丁没有新增测试文件。114 项通过不覆盖新监督程序的时序、状态机和分析边界。PYTHONUTF8=1 可以作为本次 Windows 已验收的调用前置。交接提到默认 locale 的 8 项失败未在本轮另跑一遍。

## Missing Evidence

- 两个正式 run_context 的源码清单包含训练实现，未包含 scripts/train_supervisor.py 的启动哈希。正式输出在行为上支持补丁版本，归档能复建与当前相同的代码。精确证明当时启动的 Supervisor 字节仍需当时采集的源码清单。
- 尚缺监控进程重新附着、重复启动锁、掉电写盘、磁盘不足、原生 Windows 长运行和故障后状态保持的验收日志。GPU 暂停恢复的烟测不能代替这些路径。
- 未找到足以独立验证烟测恢复等价性 max_abs_diff 3.1e-05 的比较命令、明确的配对输入哈希及逐张量对照收据。本轮确认了暂停和恢复资产及 AdamW 步数。
- 缺少能将历史与本机生成差异归因于单一 GPU kernel 的受控对照，以及多 seed 复现实验。当前归档记录可作为单次固定主组预算的观察。
- 证据包只有实验资产哈希清单及文件列表。后续包应另有逐文件 SHA256 清单，期望包含监督程序、有效配置、原始指标和评估轨迹，以及 Checkpoint 配对摘要。

## Required Fixes

1. **B1，scripts/train_supervisor.py:199–219。** 用临时 UTF-8 文件依次写完整 CRLF、跨多字节半行、补写余下字节、坏 JSON 和截断来验收。只有收齐换行的记录才推进 offset，每个完整合法组只处理一次。完整坏行记录诊断，截断进入明确异常或重读逻辑。重新启动监控后可核对同一运行的已消费组。
2. **B2/B3，src/rl/training.py:157–167 与 scripts/train_supervisor.py:245–331。** 测试写入中、完整、损坏、混配和验证后被替换这五类 Checkpoint。用独立的提交标记或同卷发布协议区分暂存和已提交。匹配组号、配置、源码/数据、Adapter、优化器、RNG 及课程状态。恢复时重新计算绑定摘要，拒绝已验证后发生的任何改变。
3. **B4/B5，scripts/train_supervisor.py:364–454 与 src/rl/training.py:267–299。** 用假 child 模拟缺组、退出 1 加 marker、最后组缺 Checkpoint、异常停止与超时。只有验证过且配对的终态产物才能宣布完成或暂停。默认阻止异常类型不明时自动恢复。再用桩对象在周期验证和停止阈值两处触发暂停，验证恢复后的状态、验证轮次及 best 选择与完整路径一致。参数和奖励逻辑由原代码决定。
4. **B6，scripts/analyze_experiment.py:23–81。** 读取 resume_from 和 Checkpoint 组号重建 lineage，排除回滚后重算前的旧数据。记录所有 attempt 的额外计算成本。无信号、缺 token、空目录有独立状态。用上述组 3 loss 例子验证结果来自恢复链，另验证此次单 attempt 的归档数字原样可重算。
5. **B7/B8，正式报告和协作文档。** 保留原始报告与 ZIP。可以出勘误版或追加勘误，明确 weight_decay=0.0、历史差异原因未证实、best 与最终评估的关系，以及复现命令的 --name 和 --adapter。以已有有效配置、AdamW 状态、日志和 eval run_context 为验收依据。
6. **提交和运行证据。** 拆分 Supervisor 与训练控制、分析工具、协作文档三类提交。先加入上述回归测试。建议另有从 7bb1b83 精确恢复实验补丁的冻结标识，再在后续提交修复新问题。保留历史 git_dirty=true 事实。新实例启动前可核验脚本哈希、配置和锁。提交和分支操作由 Qoder 经用户确认后执行。

## Optional Improvements

- 用显式 UTF-8 文件编码消除 Windows locale 差异。加入仅用假 worker 的 Windows 测试入口，让异常路径在无需 GPU 时可执行。
- 优先记录阶段心跳、已提交组、每次恢复的回滚范围，按 run_id 和 attempt_id 汇总。将每步生成和 GPU 整卡指标的缺测作为有效状态，保留源记录。
- 将此批 valid150 的逐场景配对效应和在线组合暴露写入正式实验登记。后续扩展需要另行固定 seed 和资源预算。

## Final Verdict

**FAIL。** 数据与模型保护、P0 修复、正式 A/B 原始结果以及补丁归档均有独立核验。Supervisor 的真伪 Checkpoint 校验、状态机、解析和恢复链分析需要 Qoder 修复后重审。历史产物保持所记录的单次实验结论。本轮未启动训练、写入 Checkpoint、提交或合并分支。等待 Qoder 处理审查意见。


## 第二轮独立复审（2026-12-12，Asia/Shanghai）

审查分支 fix/supervisor-reliability-audit，审查 HEAD bd867a10b60c068f357b021e92820f55549eb8dc。用 73fe8d9 重现正式实验时的修复前行为，同时用 7bb1b83 验证最初的 tell() 异常。下面记录本轮结论，上方保留第一轮原文。

**最终判定 FAIL。** 原有半行漏读、正常写入竞态和缺最终 Checkpoint 的误完结已通过对应复测。手动恢复仍绕过 Checkpoint 校验，有效手动续跑会误报 INCOMPLETE，非法终态收据仍可被判 COMPLETED。正式实验资产和已发布成绩独立复核通过。本轮未启动训练或生成模型轨迹，涉及 worker 启动的测试均拦截实际 Popen。

### 原始缺陷与修复后复现

| 缺陷 | 修复前实测 | 修复后实测 | 判定 |
|---|---|---|---|
| B1 指标半行，scripts/train_supervisor.py:83–129 | 7bb1b83 的文本迭代和 tell 抛 OSError。73fe8d9 用 CRLF 写 update 1，随后把含汉字的 update 2 截在 UTF-8 字符中间，用两轮读取补齐，最后只收到了 update 1。 | 同一份二进制输入先返回 1，补齐后准确返回 2 和原汉字。完整坏行只报一次，第三次读取无重复。缩短文件后读出新组并报告 metrics_truncated。 | **PASS** |
| B2 发布竞态，src/rl/checkpointing.py:76–95 与 src/rl/training.py:175–186 | 扫描先看见空 checkpoint_10，产生暂停请求。补齐后同目录不再验证。 | 用实际 publisher 和 watcher 在 writer 写前、写完并发布前各扫描一次，候选均为空。重命名后观察到唯一且可验证的 checkpoint_10。漏写文件的 writer 失败后没有最终目录或残留 staging。本轮额外发现通用 publisher 仍可发布缺 manifest 的目录，见风险 R1。 | **原始竞态 PASS** |
| B3 权重损坏及重新核验，src/rl/checkpointing.py:107–256 与 scripts/train_supervisor.py:566–613 | 文本替代 safetensors 与 adapter_config 后旧校验仍返回 valid=true。添加到候选后再移除权重，旧恢复选择器照常返回它。 | 新校验拒绝文本权重、错误 JSON 和缺文件。自动恢复候选在权重删掉后返回 None。手动 --resume 对已被同一校验器明确拒绝的新格式 Checkpoint 仍调用 Popen，见 F1。 | **FAIL** |
| B4 终态，scripts/train_supervisor.py:209–281、624–679 | 假子进程 0 退出、只观察末组、无最终目录时是 COMPLETED。退出 1 加空 pause_state.json 时是 PAUSED。 | 对照分别变为 INCOMPLETE 和 FAILED。追加测试发现真实恢复起点被遗漏，以及数组或来源不一致的 run_complete.json 仍可报 COMPLETED，见 F2、F3。 | **原始输入 PASS，终态整体 FAIL** |
| B5 暂停顺序，src/rl/training.py:95–109、323–330 | 提取冻结版组循环的暂停分支，以桩函数在 update 50 执行。先写暂停 Checkpoint，随后返回，周期验证和阈值所在语句位于返回路径之后。 | 同一组号使用现有 group_epilogue，事件顺序为 validation/best、threshold、pause。阈值桩抛异常时未调用暂停桩。最后一组不接受暂停的测试通过。 | **PASS** |
| B6 回滚分析，scripts/analyze_experiment.py:30–97 | 旧组 3 loss=1000，新组 3 loss=3。冻版先到先留，均值 251.75。无信号均值为 0，旧评估缺 token 字段汇总为 0。 | 同样输入复算为 2.5，superseded_rows=1，无信号和缺 token 均为 null。已存在的 --out 默认拒绝覆盖。恢复 attempt 零条日志时，仍会把已回滚组算作有效组，见 F5。 | **原始输入 PASS，恢复链仍需补齐** |
| B7 报告与实际配置 | 保存的 Rev1 写 weight_decay=0.01，并把 117→116 归因于 BF16 kernel。 | Rev2 更正为 0.0，撤回单因果归因，注明执行成功率下降。两臂有效配置、运行上下文、checkpoint_100 保存的配置和 AdamW param_groups 均独立读得 0.0。 | **PASS** |
| B8 复现参数和 best 口径 | 第一轮复现示例漏 --name 和 A/B --adapter，旧决策记录把验证写成不选 Checkpoint。 | 核对 argparse 和实验登记，现已包含必要参数，并区分验证所选 best 副本和最终 checkpoint_100 评估。命令示例可再整理为能直接粘贴到本机 PowerShell 的语法。 | **PASS** |

### 阻塞项与验收标准

**F1 / Blocker。手动恢复未接入统一完整性校验。** scripts/train_supervisor.py:592–613、683–688 直接将用户给定 --resume 放进 worker argv。src/rl/training.py:130–142 的直接入口验证 config 与源码/数据哈希，随后交给 Policy，未验 manifest 及权重绑定。src/rl/core.py:126–142 在显式且不同于配置 Actor 的路径将预期权重哈希置空。

复现是在临时目录使用正式 A 的 checkpoint_10 的 224 个 AdamW 状态，设置当前源码清单并保留有效配置，复制 Adapter，写入新格式 manifest。然后仅在临时目录换成可读的 sft_warmup 权重。verify_checkpoint 返回 valid=false，报 adapter_model.safetensors sha256 differs from manifest。拦截 subprocess.Popen 后调用 Supervisor.spawn_child(resume_dir=该目录)，观察到 Popen 已收到 --resume。独立调用实际 adapter_identities，Actor 的 expected_adapter_sha256 为 None，Actor 和 Reference 的实际内容哈希相同。无 manifest 版本也被转发。本轮没有实际启动 Python worker 或模型。缺文件最终会触发路径读取错误，仍缺少启动前统一拒绝。

验收需在 Supervisor 手动入口、自动入口和 worker 的直接 --resume 入口公用同一校验路径，拒绝缺文件、缺 manifest、权重替换和配对不匹配。受信旧格式若需支持，应设独立显式用法并要求已有外部配对摘要。已拒绝的输入不得触及 Popen 或 Policy 初始化。补上真实 argv 的假进程测试。

**F2 / Major。正常手动续跑可能永远无法完成。** scripts/train_supervisor.py:264–267 要求当前 Supervisor 曾观察到从 1 到 target 的全部组，:392 初始为空，:688 传入旧 Checkpoint 时未建立此前已提交范围。src/rl/training.py 的恢复起点是 checkpoint.update+1。

复现是从 update 2 恢复，临时目录含有效 checkpoint_4、完整的 update 3、4 两份日志和合法 run_complete.json，给实际 check_exit 一个退出码为 0 的假子进程与已观察集合 {3,4}。结果是 INCOMPLETE。仅将集合换成 {1,2,3,4} 即为 COMPLETED。验收应只从已验证的父运行和 Checkpoint 推导覆盖前缀，再校验 3、4 的有序连续日志；还应拒绝身份不明的父级及缺组。自动恢复覆盖也应排除被回滚的旧尾段。

**F3 / Major。终态收据校验存在绕过。** scripts/train_supervisor.py:230–245 只在 source_sha256 为 str 时保留该字段，但实际 Checkpoint 与 src/rl/training.py:341 保存的 source_sha256 是字典。另外 run_complete.json 能被解析为非对象时，没有进入字段校验，也不记错误。

复现使用上一个有效终态目录，补足观测范围 {1,2,3,4}，退出码 0。将 run_complete.json 的 source_sha256 换成不一致的字典，仍是 COMPLETED。再将整个 run_complete.json 写成数组 []，仍是 COMPLETED。验收需要拒绝任何非对象、缺字段、错误组号或与有效 Checkpoint 不一致的配置、来源。对实际生产字典格式和存在但无效的 marker 加端到端状态机断言。

**F4 / Minor。只含未跟踪文件的 dirty 状态受用户 Git 配置影响。** scripts/train_supervisor.py:294–331 用 git status --porcelain，未明确传 --untracked-files=all，仅在 status 非空时获取未跟踪清单。

实际在临时 Git 仓库测试 clean、纯未跟踪、跟踪及未跟踪混合三类，均正确，且读取 Supervisor 构造阶段落盘的哈希可逐字节独立复算。再仅保留 new.txt 并设 status.showUntrackedFiles=no，记录 git_dirty=false、清单为空。git status --porcelain --untracked-files=all 显示该文件。验收须固定 untracked 策略并验证该用例。归档补丁应记录 git diff 的返回状态。历史正式运行仅有 dirty 标记，无法追补当时 Supervisor 文件 SHA256。

**F5 / Major。分析尚未以真实恢复父级为依据。** scripts/analyze_experiment.py:30–49 只用首次非递增 update 识别回滚，未读取 resume_from 及 checkpoint 组号。

复现是旧运行有 1、2、3，新目录 run_context.json 指向 checkpoint_2，但没有记录完整组。analysis 仍返回 1、2、3，组 3 未被标为回滚计算。验收应以已验证的父 checkpoint 决定生效范围，即使后继 attempt 没有生成下一条指标，也把旧组 3 从该续跑链的有效统计剔除并单独记录成本。当前两臂各一个 attempt，官方数字不受这个用例影响。

### 新增测试与回归

- 按隔离 Python 执行 PYTHONUTF8=1 的 python -m unittest discover -s tests -v，**145/145 PASS，23.992 秒**。Git diff 证明原 114 项源码未被修改，新增 31 项全部在 tests/test_supervisor_reliability.py。新增测试实际执行了指标半行和多字节、staging 发布、损坏及缺失文件、退出分类、Epilogue 回调、分析和身份记录。
- 测试断言覆盖的是正常的 helper 路径。Checkpoint 样本为简化 Adapter 与优化器 payload，终态样本的 source_sha256 用字符串而生产用字典。退出分类多用纯函数与从 1 开始的完整日志。缺少手动恢复调用链、有效的手动续跑至目标、生产形状的错误 marker、Git 隐藏未跟踪和零记录的后继运行。本轮的额外临时复现覆盖这些差异。
- Mineflayer 的 npm.cmd test 通过。独立运行 scripts/audit_isolated_pools.py 与 scripts/audit_success_semantics.py，1,400 条冻结路线通过。Recovery 与 Curriculum 错误前缀各 1,375 条、Bridge 2,712 条均通过，全调用与成功调用口径的保留组合命中均为 0。原 P0-1、P0-2、P0-3 对应测试均通过。本轮没有新 GPU 训练证据。F1 是监督恢复入口新增协议未封口，配置起点的 P0-1 路径仍通过回归。
- 基线、A、B 已存预测共 450 条用当前规则逐步回放，任务成功、奖励、执行信息和动作历史均无偏差。成功数仍为 116/119/120，执行成功为 733/1,044、687/1,038、700/1,035。recheck_evaluations.py 以临时路径运行退出 0，分析脚本也从正式训练指标重算出 100/100 组、97/94 次 optimizer step 和 90,857/89,883 token。

### Git 与正式实验资产完整性

- 审查开始时工作区干净。73fe8d9 冻结实验原运行版本，后续提交为 9363800、d7b320c、f831164、8c80bf8、bd867a1。P0-1 e807104、P0-2 87a03b2、P0-3 d3b3f6b 均是祖先。远端 main 为 5f3f195，分支相对它为远端独有 0、本地独有 11。scripts、src 与 tests 范围的 git diff --check 通过。提交范围全检曾报旧版审查记录末行换行；本轮只写同一审查文件。
- 从 Git blob 独立计算 73fe8d9 的 Supervisor 和分析器摘要为 d3a080528d8a9314f4e9e7862af1be4849336120248f88305ecae85775d4a9ca 与 747a3833a452fa378efc06418ac28d712420227935e38fd5bb65ffaffeb747ac，和原实验 ZIP 中的文件逐字节相同。原正式 run_context 仍为 commit 7bb1b83、git_dirty=true。
- 原正式 ZIP 实算 SHA256 为 223cdee9b5174097db9f83028a714de526e4cbf28a0f5ca673ccd6e34abc34b0，220 项 CRC 正常。12 个清单资产哈希和训练前收据的 16 个受保护文件全部匹配。将该 ZIP 中正式训练、监督和评估资料的 173 个成员逐字节比对本地，差异为 0。原报告 Rev1 副本与原包内文档逐字节相同。修复证据 ZIP CRC 与其成员 SHA256 清单通过。
- 正式 A、B 的 checkpoint_100 Adapter 仍为 18949034f80e42cd316ea51cbe33f571c01a212cc226adfda3d63f038531f643、a0312030f446ad9f19991a3f35e96b73c337596e146c4886781c853af340b023。两个 training_state.pt 可只读加载，实算摘要为 213376a7a2eb4a0cb85f259731dcee0969b63544460f8d8e23c0e6f952fdc466、68c4619334c8801ae8aa739133f9c0cbaf1d5042c22575db9da0aec55f6c023f。原包不含训练状态文件及其旧摘要，所以这些新算摘要只能作为现状收据。两个历史 Checkpoint 保留原格式。
- 两个基座适配器、两份池、冻结 Test 250 的实际摘要均核对通过。历史确定性回放所需的冻结输入也未变化。

### 剩余风险与交接

- R1，src/rl/checkpointing.py:76–95。正常训练 writer 会写 manifest，同卷更名可防正常写入竞态。通用 publish_checkpoint 只检查三个必需文件是否存在。以只生成三文件的假 writer 实测，仍发布最终目录，随后 verifier 报缺 manifest。应把 manifest 成功校验纳入提交条件。目录更名未验证掉电后持久性。
- R2，src/rl/checkpointing.py:193–196。AdamW 在第一次更新前可合法为空。用正式 A 的配置及快照结构，在临时副本模拟 checkpoint_10 的 zero_signal=10 与空 optimizer.state，验证器拒绝。A 的 stop 阈值是 20，10 组无信号本应继续至阈值或另有授权的暂停。应依据显式优化器步计数区分零步和丢失状态。
- R3，尚无跨进程 GPU/run 独占锁和 Windows 实机重启附着、磁盘不足、掉电或 24 小时测试。当前判定只针对能用重复输入验证的代码、日志和资产。未知退出的默认自动恢复配置仍需与故障策略同时审查。
- R4，Rev2 对历史 117→116 的因果勘误正确，但本地仓库 results/rl_78_validation.json 确实可读取历史逐任务轨迹。可在以后的报告中引用该文件，注明第一轮独立对比为 3 个转失败、2 个转成功。轨迹本身无法确认硬件因果。另，新增只读复算工具 scripts/recheck_evaluations.py:147 允许 --out 直接覆盖文件，本轮输出限制在临时目录。

**FAIL。** 优先修复 F1 至 F3，并将 F4、F5 加入同轮回归。保留正式资产及冻结提交，修复后以新旧同输入和假 worker 重审。仅追加此审查报告，未修改 Qoder 修复代码、提交、推送或训练。
