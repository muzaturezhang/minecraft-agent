# RL policy training and evaluation

The policy is Qwen3-0.6B at revision `c1899de289a04d12100db370d81485cdf75e47ca`, with rank-8 LoRA (alpha 16, dropout 0, q/k/v/o projections). A 160-update supervised warm-up established the JSON interface. Subsequent stages use fresh-policy REINFORCE Leave-One-Out groups of four, one optimizer update per group, AdamW learning rate 1e-5 and seed 42.

Input: Chinese instruction, current inventory/world state, execution history and shared recipes. The rule environment checks task completion after each action. Rewards: +1 completion, -0.01 per call, -0.05 invalid execution/schema, another -0.05 repeated failure. A sampled KL penalty (coefficient 0.01) uses the fixed warm-up adapter. The 12-call budget includes replayed prefixes. Different successful routes receive completion rewards.

Stepwise credit uses future returns. Conditional recovery compares continuations with identical full prompt tokens and remaining budget. Train-only prefixes preserve the original goal and initial state. Only newly generated calls enter the policy loss. See `src/rl/stepwise.py`, `recovery.py`, and `curriculum.py`.

## Published adapters

| Adapter | Completed / valid150 | Success |
| --- | ---: | ---: |
| `models/sft_warmup` | 53 | 35.33% |
| `models/rl_400` | 70 | 46.67% |
| `models/rl_64` | 96 | 64.00% |
| `models/rl_70` | 106 | 70.67% |
| `models/rl_76` | 114 | 76.00% |
| `models/rl_78` | 117 | 78.00% |
| `models/rl_control` | 115 | 76.67% |

All scores use the same 150 validation scenarios, greedy decoding and 12 calls in the bounded rule environment. Conditional recovery and ordinary continuation start from the same 76% model, differing by two final successes. Sequential stages add training budget. The 250-case test split remains reserved. Mineflayer reference checks are separate from these model scores.

`results/` contains complete validation episodes. `models/manifest.json` records adapter SHA256 and the pinned base revision. Base weights and tokenizer load from Hugging Face. Published checkpoints are adapters for inference or initialization of a new stage; development optimizer/RNG snapshots remain separate.

## Install and evaluate

Use Python 3.11 and a CUDA GPU. The measured stack used PyTorch 2.6.0+cu126, Transformers 4.51.3 and PEFT 0.15.2 on one RTX4090 24GB. Install a suitable CUDA PyTorch wheel, then `configs/requirements_rl.txt` in a virtual environment. Run from the repository root:

```bash
export MC_REMOTE_HOSTNAME="$(hostname)"
python scripts/evaluate_rl.py --config configs/rl_evaluate.json --adapter models/rl_78 --split valid --limit 0
```

Outputs use a fresh `outputs/rl_evaluation/` run directory. The model uses the frozen tasks/recipes and pinned base tokenizer. Explicit hostname and repository-root checks guard model execution.

## Train and check

```bash
python -m unittest discover -s tests -p 'test_rl_environment.py' -v
python -m unittest discover -s tests -p 'test_adaptive_curriculum.py' -v
export MC_REMOTE_HOSTNAME="$(hostname)"
python scripts/train_rl.py --config configs/rl_curriculum.json
```

The adaptive pool adds 600 independent train scenes to the original 1000, with 2712 verified intermediate prefixes. Every ten updates use five adaptive hard-example groups, three progressively longer continuations, and two original-training-set retention groups. Repeated adaptive sampling differs from exhaustive coverage. Its final evaluation has not been verified.

`build_rl_curriculum.py --metrics <train_metrics.jsonl>` rebuilds from train-only metrics, enforcing semantic and reserved action-composition isolation. Pool metadata keeps source hashes. Public configs use repository-relative adapter paths. Development checkpoint configs used deployment-specific paths; exact optimizer-state resume requires matching provenance. New stages initialize a new optimizer.

`run_rl_stage.py` performs a four-group GPU check, configured training and full validation. `check_rl_early.py` gates an owned run at a verified checkpoint, runs full validation and keeps training paused. The latter validates PID, parent process, configuration and project root.

References: [RLOO](https://arxiv.org/abs/2402.14740), [Qwen3](https://huggingface.co/Qwen/Qwen3-0.6B), [Mineflayer](https://github.com/PrismarineJS/mineflayer).
