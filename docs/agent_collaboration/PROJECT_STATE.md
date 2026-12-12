# 项目状态（PROJECT_STATE）

> 更新时间：2026-12-12 16:45 +0800
> 分支：`fix/supervisor-recovery-integrity`（HEAD `c86cfb1`，文档提交待）
> 负责人：Qoder（Lead Developer / Experiment Executor）

## 1. 项目概况

Minecraft Agent 紧急实验执行（Qwen3-0.6B + LoRA r=8 + episodic RLOO G=4）。正式基线/A/B 实验与 450 条 valid150 轨迹已冻结。第二轮 Codex 审查仍为 FAIL（F1–F5、R1–R4）；本轮只修复 supervisor 手动恢复安全与终态判定，未启动训练、未修改正式模型/结果、未合并 main。

## 2. 正式实验结果（历史产物，未改动）

| 指标 | 基线 rl_78 | A：Conditional Recovery | B：Adaptive Curriculum |
|---|---|---|---|
| valid150 Task Success | 116/150（77.3%） | 119/150（79.3%） | 120/150（80.0%） |
| execution valid | 70.2% | 66.2% | 67.6% |
| 训练主组 | — | 100/100 | 100/100 |
| optimizer step | — | 97 | 94 |
| 最终 checkpoint | — | checkpoint_100 (`18949034…`) | checkpoint_100 (`a0312030…`) |

结论：A/B 任务成功率点估计高于同机基线，但执行成功率低于基线；A/B 相差 1 场景不具统计显著性；单 seed、单机预算，不构成长期定论；Test 250 未触碰。

## 3. Git 与提交

- 分支：`fix/supervisor-recovery-integrity`（本地，未 push，未合并 main）
- 起点：`744b76e`
- 修复：`da60340` F1 统一恢复准入 + 状态机基础；`a33cea2` F3 严格终态 manifest；`fd26efd` F4 dirty 识别；`e6a02b6` F2 恢复终态；`0df1b39` F5 analyzer lineage；`5001c2e` R4 拒绝覆盖
- 测试：`4a435ca` 26 项负向 + 状态机测试；`c86cfb1` R2 合法零优化器步
- 文档：本文件所在提交
- `outputs/` 仍被忽略；复现/日志/哈希保留在 `outputs/audit/recovery_fix/fix_repro/`

## 4. 受保护资产（本轮复核未变化）

| 资产 | SHA256 |
|---|---|
| models/rl_78 | `3d785b054c7719a011626463575b5255b11e6c1d8a7be2a928d6a05c2899d049` |
| models/sft_warmup | `968b7966d31691b0a6d4aff231bff5a26383deb70c8788df3f1dd377aedaff1d` |
| A checkpoint_100 adapter | `18949034f80e42cd316ea51cbe33f571c01a212cc226adfda3d63f038531f643` |
| B checkpoint_100 adapter | `a0312030f446ad9f19991a3f35e96b73c337596e146c4886781c853af340b023` |
| Recovery v2 pool | `87d3fdc282a7b37ab75bfc43c5cba8e2e6eb4be10540ead0b21c4e8cc4bbf4f8` |
| Curriculum v2 pool | `491fa6590bdfd52fbe46043da1ca6755e19592a52bc9d9f2da7d2fe0f30b5c44` |
| tasks / recipes | `0348ae3722b16753ed16aa2f4d879ca2082865858b6fa32abef4fd87d961a4c7` / `1a5274e77e91602cbfbc72eed6c020ed074e73f13452f5422d846fc9e24d2c7d` |
| valid150 evaluations | `a2021a64…` / `ed31379c…` / `75935621…` |
| 原始 Evidence ZIP | `223cdee9b5174097db9f83028a714de526e4cbf28a0f5ca673ccd6e34abc34b0` |

## 5. 测试与验证（HEAD 实测）

- supervisor 可靠性：70 tests OK
- Python 全量：184 tests OK
- Mineflayer：executor unit checks passed
- v2 隔离审计 / 成功语义审计：exit 0
- 450 条 valid150 复算：116/119/120，任务集与顺序一致，exit 0
- 原始缺陷复现（冻结第二轮代码）与修复后复现：全部存档，F1 Popen 0 次、F2 COMPLETED、F3 拒绝伪造、F4 dirty=true、F5 回滚 1 行
- P0-1/P0-2/P0-3 commit 均为 HEAD 祖先

## 6. 多 Agent 协作

| 角色 | 承担者 | 职责 |
|---|---|---|
| Lead Developer / Experiment Executor | Qoder | 开发、GPU 执行、代码/测试、Git 提交、维护交接 |
| Independent Code Reviewer / QA | Codex | 独立审查代码、算法/实验实现、测试覆盖、缺陷与验收 |
| Technical Lead / Research Advisor | ChatGPT | 技术路线与实验设计建议 |

规则：同一工作区单写者；重要修改独立分支；禁止强制覆盖；禁止未经确认合并 main；每次修改前检查 git status；保留历史实验资产。

## 7. 下一步

1. Codex 只读复审 F1–F5、R1–R4（`QODER_HANDOFF.md` 与桌面 Fix Report）。
2. 复审通过且用户显式确认后，才讨论 push、合并 main 或后续实验。
3. 当前禁止训练、A/B、修改正式模型/结果与 Test 250。
