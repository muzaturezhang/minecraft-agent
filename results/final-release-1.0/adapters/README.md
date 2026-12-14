# Final Research Release 1.0 · A/B 训练权重

这里提供六个已评估的最终 LoRA 适配器。每个目录包含原始 `adapter_model.safetensors` 和 `adapter_config.json`。

| 条件 | 训练 seed 42 | 训练 seed 123 | 训练 seed 456 |
|---|---|---|---|
| A · Conditional Recovery | [A_seed42](A_seed42/) | [A_seed123](A_seed123/) | [A_seed456](A_seed456/) |
| B · Adaptive Curriculum | [B_seed42](B_seed42/) | [B_seed123](B_seed123/) | [B_seed456](B_seed456/) |

[适配器 SHA256 清单](SHA256SUMS.txt)同时覆盖权重和配置。权重摘要已与[独立实验审计](../Minecraft-Agent-Final-Independent-Audit.md)的 checkpoint 记录核对。

## 加载

使用基座 `Qwen/Qwen3-0.6B`，模型和 tokenizer revision 均固定为 `c1899de289a04d12100db370d81485cdf75e47ca`。下载目标目录中的两个文件并保存在同一目录，使用 PEFT 加载。例如：

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base_id = "Qwen/Qwen3-0.6B"
revision = "c1899de289a04d12100db370d81485cdf75e47ca"
adapter = "results/final-release-1.0/adapters/A_seed42"

tokenizer = AutoTokenizer.from_pretrained(base_id, revision=revision)
base = AutoModelForCausalLM.from_pretrained(base_id, revision=revision)
model = PeftModel.from_pretrained(base, adapter).eval()
```

这六份适配器用于推理或评估。继续训练所需的优化器状态和训练状态保存在原实验环境。历次评估轨迹及运行配置可在[发布证据 ZIP](../Minecraft-Agent-Final-Release-Evidence.zip)中查看。

