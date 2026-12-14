# Minecraft Agent — Final Research Release 1.0

本目录提供已通过独立复审的修订版结果。验收结论为 **PASS WITH WARNINGS**，建议冻结这一版本。实验在固定的 150 个规则环境验证任务上运行。

| 模型 | 12 步主评估 / 重复 | 16 步主评估 / 重复 |
|---|---:|---:|
| Baseline | 116/150 · 118/150 | 122/150 · 121/150 |
| A · Conditional Recovery | 119/150 · 118/150 | 118/150 · 119/150 |
| B · Adaptive Curriculum | 120/150 · 121/150 | 123/150 · 124/150 |

Baseline 两次跨预算比较平均净增 **4.5 个任务**。在 12 步多 seed 对照中，每个 checkpoint 的两次评估先取均值，再按三个训练 seed 配对。A−B 平均差为 **+1.67 个任务**，95% 描述性区间为 **[−9.19, +12.52]**。现有结果不足以确立任一机制的统计显著优势。

## 查看和下载

- [最终研究报告](Minecraft-Agent-Final-Research-Report.md)
- [完整证据 ZIP](Minecraft-Agent-Final-Release-Evidence.zip)
- [独立实验审计报告](Minecraft-Agent-Final-Independent-Audit.md)
- [六份最终 LoRA 权重和加载说明](adapters/README.md)
- [发布文件 SHA256 校验清单](SHA256SUMS.txt)

证据 ZIP 包含 20 份原始评估 JSON、运行上下文、训练摘要与日志、失败分析和内部 SHA256 清单。最终复审核对了 231 项 ZIP 内部哈希及 27 项冻结资产。复审以代码提交 `53490ce1453f2b96148f32094605e1a842db4fc4` 为起点。

## 复算说明

- 从证据 ZIP 获取全部 20 份原始评估。将它们按 manifest 映射到临时目录后，统计脚本可复算出与发布副本逐字节一致的结果。
- 在临时副本运行 16 步失败分析脚本。现有脚本使用固定输出路径，`--out` 参数不会改变该路径。
- 失败分析中的主类别采用全轨迹错误的固定优先级。首次错误步和对应错误由原始轨迹单独核对。

Supervisor 状态为 **EXPERIMENTAL — NOT APPROVED FOR UNATTENDED RECOVERY**。

