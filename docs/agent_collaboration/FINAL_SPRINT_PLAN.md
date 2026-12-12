# Final Improvement Sprint — Pre-registered Plan

- Date: 2026-12-12 (Asia/Shanghai)
- Branch: `exp/final-improvement-sprint`
- Base commit: `a8df6678e0d8b89b6de3f1efd0c537b0eb3090a9`
- Deadline: 2026-12-15
- Status at registration: no 16-step evaluation and no new-seed training has been started.

## 1. Scope and frozen assets

This sprint only adds independent evaluations and training runs. It does not change the
RLOO algorithm, reward function, hyperparameters, dataset versions, Recovery v2 or
Curriculum v2. The following remain frozen and must not be overwritten:

- `models/rl_78`, `models/sft_warmup`
- A final checkpoint: `outputs/rl_handoff/2026-12-12_030747/checkpoint_100`
- B final checkpoint: `outputs/rl_handoff_curriculum/2026-12-12_041638/checkpoint_100`
- `data/datasets/recovery_v2/`, `data/datasets/rl_curriculum_v2/`, Test 250
- the 450 formal trajectories and the three original valid150 `evaluation.json` files
- the original final experiment report and Evidence ZIP

All sprint output goes under `runs/final_sprint/`.

## 2. Seeds and pre-registration

The original A/B training used seed `42`. A repository-wide search of configs,
`results/` and archived experiment contexts found no other training seed. Two
new, previously unused seeds are selected before any run:

- `seed=123`
- `seed=456`

Selection is not based on any validation result. A and B use the same pair of
seed numbers and the same 100-group budget. The original seed-42 results remain
part of every summary; they are never replaced by a new seed.

## 3. Experiment 1 — 16-step action-budget evaluation

Evaluate the same three frozen adapters on the complete valid150 split:

| Model | Adapter | Recorded adapter SHA256 |
|---|---|---|
| Baseline | `models/rl_78` | `3d785b054c7719a011626463575b5255b11e6c1d8a7be2a928d6a05c2899d049` |
| A | `outputs/rl_handoff/2026-12-12_030747/checkpoint_100` | `18949034f80e42cd316ea51cbe33f571c01a212cc226adfda3d63f038531f643` |
| B | `outputs/rl_handoff_curriculum/2026-12-12_041638/checkpoint_100` | `a0312030f446ad9f19991a3f35e96b73c337596e146c4886781c853af340b023` |

Config `configs/final_sprint/eval16.json` is copied from the exact config recorded
by the formal 12-step baseline evaluation. Field-level diff against that config is
exactly: `max_steps 12 -> 16`, `output_root -> runs/final_sprint/eval16`. All other
fields (model revision, tasks, recipes, instruction variant, decoding, seed,
tool/environment settings) are unchanged.

Protocol:

- complete valid150, no task filtering, same task file and order
  (`tasks.json` SHA256 `0348ae3722b16753ed16aa2f4d879ca2082865858b6fa32abef4fd87d961a4c7`)
- recipe catalog SHA256 `1a5274e77e91602cbfbc72eed6c020ed074e73f13452f5422d846fc9e24d2c7d`
- greedy decoding, `instruction_variant=0`, unchanged generation parameters
- three sequential evaluations in the order baseline, A, B
- verify each adapter SHA256 immediately before its evaluation
- keep the original 12-step JSONs untouched

For every run archive `evaluation.json`, `run_context.json`, stdout/stderr log and
the adapter hash. Report Task Success Rate, JSON Validity, Execution Success,
L0/L1/L2 success, mean actions, and the list of tasks that exhausted 12 steps in
the original run but finish within 16 steps.

## 4. Experiment 2 — A/B multi-seed training

### Configs

The configs are cloned from the exact `config.json` snapshots of the formal A/B
runs, not from a later edited config. The only changed fields are `seed` and
`output_root`:

- `configs/final_sprint/A_seed_123.json`, `configs/final_sprint/A_seed_456.json`
- `configs/final_sprint/B_seed_123.json`, `configs/final_sprint/B_seed_456.json`

A keeps Recovery v2 (`recovery_pool_sha256=87d3fdc2...`, fraction 0.5,
`recovery_local`). B keeps Curriculum v2 (`adaptive_curriculum_sha256=491fa659...`,
no recovery pool). Both start from `models/rl_78`; reference is fixed to
`models/sft_warmup`. Both train 100 groups with the original RLOO, reward,
learning rate, KL, LoRA, max_steps=12 and checkpoint cadence.

### Run order and directories

Sequential, manual supervision only:

1. `runs/final_sprint/A_seed_123/`
2. `runs/final_sprint/B_seed_123/`
3. `runs/final_sprint/A_seed_456/`
4. `runs/final_sprint/B_seed_456/`

If time is insufficient, the completed first A/B seed pair has priority over
starting a second pair. A run is never shortened or modified to fit the deadline.

### Execution and safety

- Direct `scripts/train_rl.py`; no supervisor, no `--resume`, no automatic restart.
- Before each run: verify no compute process on the GPU, at least 15 GiB free disk,
  frozen adapter/data hashes, and that the target output root is new.
- After each run: verify metrics rows `1..100`, final `checkpoint_100` manifest and
  adapter SHA256, `run_complete.json`, and archive the log/config snapshot.
- On any exception or nonzero exit: stop the sequence, keep the run directory and
  log, record the failure, and do not silently change parameters or restart.
- No PAUSE_REQUESTED path is used. No automatic recovery is used or tested as a
  production feature in this sprint.

### New-seed evaluation

Evaluate each completed run's `checkpoint_100` on the same complete valid150 at
12 steps, using the formal evaluation protocol and task order. Verify the final
checkpoint hash immediately before evaluation. These are independent extensions;
they do not override the original A/B results.

## 5. Experiment 3 — 450 formal-trajectory failure analysis

Read only the three original 12-step `evaluation.json` files. Classify failures by:
budget exhaustion, repeated/invalid tool calls, planning failure, state-tracking
error, premature invalid action, and L1/L2 complexity. Report counts and a small
set of representative task IDs. Do not modify trajectories or infer causes beyond
the recorded history.

## 6. Statistics

For the original seed 42 plus new seeds 123 and 456, report every seed (never only
the best): success count/rate, mean, sample standard deviation, and a two-sided
95% t confidence interval over seeds (n=3, t critical 4.303). A/B comparisons are
paired by task at the same seed and also summarized across seeds. Report L0/L1/L2,
training success curves, wall-clock time, optimizer steps and generated tokens.
No “statistically significant” claim is made unless the corresponding test supports
it; with three seeds the interval is descriptive and will be labelled as such.

## 7. Deliverables

- `Minecraft-Agent-Final-Improvement-Report.md`
- `Minecraft-Agent-Final-Improvement-Evidence.zip` (no model weights, credentials
  or SSH keys)
- per-run `evaluation.json`, `run_context.json`, `config.json`, logs, checkpoint
  hashes, `run_complete.json`
- failure-analysis tables and representative cases
- Git evidence and protected-asset hash verification

## 8. Config fingerprints

The SHA256 values below are recorded before any run. They make the registered
configs immutable evidence; changing any config after this point would change the
fingerprint and must be reported as a deviation.

```text
d9c73e9b973e211d035fdd88fc1a51c9146eaff7ce939b23fd355b450bd36209  A_seed_123.json
64286729000c5f2ff4b2f697eb2f5ef1eb08925bca0a63432c3379520edea464  A_seed_456.json
9cd384c579573624eb52c5096dc0fb91a1ac7bdd61bbb4f6e360d9071b3de266  B_seed_123.json
0c0ddfaadf950ceb3f8a566ee91c7ae9ef5ad3e6e0f3bf0a150bfb5cbbbedf22  B_seed_456.json
5cdfa0082feea40da2d809be468183ab60746a121b98bcae83afae27d53bfe45  eval16.json
```

### Addendum (before any new-seed result)

`configs/final_sprint/eval12.json` is the exact formal 12-step evaluation
config with only `output_root -> runs/final_sprint/eval12` changed. It is used
for the post-training evaluations of the new seeds. No new-seed training or
evaluation result existed when it was added.

```text
bb4cb0248d1447880881b0b6c34dc48e994e355362f83e40190b88f45d3f9c11  eval12.json
```
