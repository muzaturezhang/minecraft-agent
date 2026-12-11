# 从78%模型开始下一阶段训练

更新：2026-12-10。接手者可以在新GPU服务器上开始新阶段，无需重跑SFT及此前RL阶段。

## 已有模型和结果

| 文件或目录 | 用途 |
| --- | --- |
| `models/rl_78/` | 下一阶段的actor起点：Qwen3-0.6B的rank-8 LoRA适配器 |
| `models/sft_warmup/` | 固定KL参考策略，训练期间保持不变 |
| `models/manifest.json` | 各阶段权重哈希、基座版本和验证成绩 |
| `data/datasets/multistep_v1/` | 原始1,000 train / 150 valid / 250 test及配方 |
| `data/datasets/recovery_v2/pool.json` | 通过保留组合隔离的错误起点 |
| `data/datasets/rl_curriculum_v2/pool.json` | 600 个额外训练场景、2,712 个 Bridge 前缀和经过隔离的错误起点 |
| `configs/rl_handoff.json` | 从78%开始，现有条件恢复算法续训100组的对照配置 |
| `configs/rl_handoff_curriculum.json` | 从同78%开始，难例课程100组试验配置 |

固定基座：`Qwen/Qwen3-0.6B`，revision `c1899de289a04d12100db370d81485cdf75e47ca`。适配器必须配合该基座加载，不能单独作为完整模型使用。

2026-12-10重新读取本地权重，SHA256与发布记录一致：

| 权重 | adapter_model.safetensors SHA256 |
| --- | --- |
| 78% actor | `3d785b054c7719a011626463575b5255b11e6c1d8a7be2a928d6a05c2899d049` |
| SFT reference | `968b7966d31691b0a6d4aff231bff5a26383deb70c8788df3f1dd377aedaff1d` |

78%指固定150个规则环境验证场景完成117个：L0=30/30，L1=46/60，L2=41/60；greedy、每任务最多12次调用、中文表达variant 0。JSON结构合法率100%。这些结果属于规则环境；Minecraft后端另有9个参考场景、16次真实游戏调用测试。

上一轮条件恢复与原逐步方法从同76%权重继续，结果分别117/150、115/150，差2个任务。新实验以最终78%权重为共同起点，重新设置优化器和seed。GitHub提供适配器，不依赖旧服务器的优化器或绝对路径。11月23日后续难例课程的最新权重和完整评价未备份，当前没有可报告的新成绩。

## 在新服务器配置环境

在指定Linux/CUDA服务器执行：

```bash
git clone https://github.com/muzaturezhang/minecraft-agent.git
cd minecraft-agent
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r configs/requirements_rl.txt
mkdir -p tmp
hostname
pwd
which python
nvidia-smi
export MC_REMOTE_HOSTNAME="$(hostname)"
export MC_RL_PYTHON="$(pwd)/.venv/bin/python"
export MC_SCORE_BATCH_SIZE=1
export MC_GRAD_BATCH_SIZE=1
```

上述CUDA wheel对应之前验证过的CUDA12.6环境；新服务器应提供兼容驱动。固定依赖为Torch2.6.0、Transformers4.51.3、PEFT0.15.2、Accelerate1.6.0、Safetensors0.5.3。基座和tokenizer首次使用时从Hugging Face下载指定revision。

现有训练代码将整个模型放在单张CUDA卡上，之前使用24GB RTX4090。先确认GPU没有其他人的任务。当前入口没有实现分布式训练，多张卡不会自动参与；需要多卡时应先适配并验证，不能直接以torchrun启动多个同目录训练进程。

## 核验并重测78%起点

```bash
python - <<'PY'
import hashlib
from pathlib import Path
expected = {
 'models/rl_78/adapter_model.safetensors': '3d785b054c7719a011626463575b5255b11e6c1d8a7be2a928d6a05c2899d049',
 'models/sft_warmup/adapter_model.safetensors': '968b7966d31691b0a6d4aff231bff5a26383deb70c8788df3f1dd377aedaff1d',
}
for name, wanted in expected.items():
    actual = hashlib.sha256(Path(name).read_bytes()).hexdigest()
    assert actual == wanted, (name, actual)
    print('OK', name)
PY

python scripts/preflight_rl.py --config configs/rl_handoff.json --remote --model-smoke > tmp/handoff_preflight.json
export CFG="$(python -c 'import json; print(json.load(open("tmp/handoff_preflight.json"))["resolved_config"])')"
python scripts/evaluate_rl.py --config "$CFG" --adapter models/rl_78 --split valid --limit 0
```

两份交接配置用 `actor_adapter`、`reference_adapter` 选择角色，并用各自的 `*_adapter_sha256` 固定权重。更换适配器时同时更新路径和预期 SHA256。真实 GPU 预检核对已挂载的张量、Actor 生成和梯度、Reference 打分及权重恒定。烟测只在内存中更新一次 Actor。完整重测应以 117/150 为对照，出现偏差时先核对基座 revision、权重、精度、tokenizer、数据哈希、12 步预算、greedy 与 variant 0。`evaluate_rl.py` 默认使用配置指定的 Actor。用 `--adapter` 评测其他 checkpoint，用 `--base-model` 评测原基座。

旧配置的 `initial_adapter` 仍可指定 Reference，Actor 起点需用 `actor_adapter` 明确填写。PEFT 0.15.2 加载 BF16 基座上的 Reference 时会先经过 BF16 转换。预检按精确转换后的值核对这类张量，再比较烟测前后的内存张量 SHA256。磁盘权重仍按原始文件 SHA256 校验。

## 先做100组小实验

A 对照沿用条件恢复，在 1,000 个训练场景中选 500 个错误起点候选场景。前 100 个主组按 seed 洗牌后的固定顺序取样，实际错误起点数受新版池影响。B 沿用难例课程，100 组内 Bridge 的阶段固定为 1。其抽样权重会随实际训练表现更新。两组都从 78% 权重新建优化器，主组 G=4，局部分支产生额外调用。

v2 逐条回放并筛选已发布的 v1，原始 rollout 与 metrics 只保留了来源哈希。两个池的 `manifest.json` 记录父级 SHA256、隔离协议及拒绝明细。加载和预检都会核对来源、池哈希并重新回放前缀。正式运行的 `rollouts.jsonl` 记录实际抽样来源、主组和局部分支的组合命中、参与 objective 的动作以及尝试持久化的结果。普通在线探索允许自然产生保留组合，日志可用来核查暴露，冻结数据隔离的结论仅覆盖数据与持久化前缀。

制作后使用任务按工具实例的来源计分。制作只增加新实例，已手持的旧工具不会被自动替换。用 `equip_item` 装备该类型时优先选最新制作的实例，未指定工具的采集优先使用已手持的同类实例。制作数量与使用新工具采到的资源数量分别核验。Recovery 从初始场景重放成功动作和失败尝试，重新建立工具来源。v2 格式与哈希保持兼容。可用 `python scripts/audit_success_semantics.py` 复核冻结路线和 v2 前缀，本次不重测已发布模型成绩。

先完成A；随后对B独立预检，使用B的resolved_config启动另一个运行：

```bash
export RUN_ID="$(TZ=Asia/Shanghai date +%Y-%m-%d_%H%M%S)"
python scripts/run_rl_stage.py --config "$CFG" --output "outputs/handoff_control/$RUN_ID"
```

`run_rl_stage.py`先做4组真实更新检查，核对梯度和权重发生变化，然后从配置中的78%actor重新开始正式100组，结束后自动完整valid150。运行目录和日志位置写入控制目录`state.json`。长时间任务建议放入tmux，断开SSH后继续运行。

B配置的预检命令：

```bash
python scripts/preflight_rl.py --config configs/rl_handoff_curriculum.json --remote --model-smoke > tmp/curriculum_preflight.json
export CFG="$(python -c 'import json; print(json.load(open("tmp/curriculum_preflight.json"))["resolved_config"])')"
export RUN_ID="$(TZ=Asia/Shanghai date +%Y-%m-%d_%H%M%S)"
python scripts/run_rl_stage.py --config "$CFG" --output "outputs/handoff_curriculum/$RUN_ID"
```

实际调用/token数随路线长度和分支数量变化，记录两臂总成本，不将同100主组称为严格等算力。先看完整成功率、逐任务新增成功/退步、L2与重复失败，再决定训练量。测试集250用于最终评价；开发期间使用valid。

## 潜在训练方向

### 1. 难例与短接续课程：已有代码，先试这一项

已知33个失败验证任务中30个包含重复失败。重点训练材料数量、批量配方、缺工具和燃料不足等能力。代码已有`src/rl/curriculum.py`及上述B配置，按训练反馈调整抽样，混合难例、短接续与普通场景。训练来源保持train，验证任务只用于能力类型诊断。

### 2. 单步进展辅助目标：需要实现过程标注和loss

当前每步已有调用/无效/重复失败成本；缺少“补齐目标材料、解除工具前提”的正向过程信号。先用配方和前后状态判断进展，例如缺煤时取到煤为有效，材料足够后重复采集没有新进展。评价兼容从箱子取物等不同有效路线，并检查材料转换、过量采集和循环刷分。

候选是保留任务loss，加`L_process=-sum(w_t*log pi(a_t|prompt_t))`，w_t是停止梯度的有符号进展标签，辅助权重先试0.1。这是额外规则过程监督，不等价于原RLOO；最终仍按原任务完成率评价。两臂对照时先冻结课程抽样，只改变过程项。

相关工作：[AgentPRM](https://arxiv.org/html/2511.08325v1)包含TextCraft任务，学习未来成功可能性与逐步进展；其Qwen2.5-0.5B、8x8搜索设置中TextCraft为32.9，PVM26.8、ORM27.8，不能与本项目greedy分数直接比较。论文另在3B/PPO下测试RL；作者主页链接AgentGym-RL，独立PRM模块未核实可直接复用。[Rewarding Progress/PAV](https://arxiv.org/html/2410.08146v1)使用另一prover策略产生过程优势，数学任务Gemma2B/9B实验报告较ORM-RL超过7个百分点；其结果尚未验证能迁移Minecraft，本次未找到可核实的完整官方训练入口。

### 3. 状态价值估计器与GAE：需要增加critic

critic读取目标、状态、完整历史和剩余预算，预测未来回报。以`delta_t=r_t+gamma*V(next)-V(current)`及GAE计算逐步advantage，增加价值拟合loss。先在训练轨迹上检查价值预测误差，再单独与现有方法比较，记录额外显存和采样开销。GAE原论文是连续控制，不是0.6B工具调用效果保证；参考[论文](https://arxiv.org/html/1506.02438v6)与[Stable-Baselines3实现](https://github.com/DLR-RM/stable-baselines3/blob/master/stable_baselines3/common/buffers.py)。

势函数奖励另需注意：`F=gamma*Phi(next)-Phi(current)`在终态和折扣条件正确时保持最优策略；但gamma=1、终态Phi=0时整段求和只剩起点常数，同起点整段RLOO中会抵消。接入前检查实际逐步梯度，而不是仅看新增reward数值。[原论文](https://people.eecs.berkeley.edu/~russell/papers/icml99-shaping.pdf)

## 每次正式实验保存什么

记录Git commit及dirty状态、实际配置、seed、数据和actor/reference哈希、环境/设备、训练组数、调用/token/耗时、checkpoint及逐任务验证结果。训练输出已有`run_context.json`、`metrics.jsonl`、checkpoint及控制`state.json`。每50组保存checkpoint后，将权重、配置和指标同步到服务器以外的存储；结束时核对SHA256。对外发布模型权重与必要结果，优化器/RNG文件另作私有续训备份。

截至本次交接，已在本地验证两份权重哈希及配置/软件检查；新服务器的GPU加载、重测和新阶段训练由接手者按上述步骤执行。
