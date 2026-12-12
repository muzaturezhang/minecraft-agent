# Final Sprint — Reproducibility Addendum

- Date: 2026-12-12 (Asia/Shanghai), after the first 16-step evaluation pass
- Branch: `exp/final-improvement-sprint`
- Scope: evaluation replication only; no training parameter, reward, RLOO, data,
  task, or decoding change

## Observed issue

The 16-step extension exposed task-level outcome changes on inputs that were
identical up to the divergence step. Example: A's
`valid_main_C_iron_pickaxe_L2_003` succeeded at step 9 in the frozen 12-step run
and failed in the 16-step run; the first four action/state records are exactly
equal, and the action differs at step 5. A repeat of the frozen baseline 12-step
condition produced 118/150 versus the frozen 116/150, with 3 gains and 1 loss.

Greedy decoding is therefore not bit-reproducible across processes on this
GPU/software stack. The frozen 12-step numbers remain the formal historical
results; the repeats are supplementary noise estimates and do not replace them.

## Added protocol (before new-seed results exist)

- Re-run the frozen baseline, A and B at 12 steps once and at 16 steps once,
  using `eval12_repeat.json` / `eval16_repeat.json`. These configs differ from
  the registered configs only in `output_root`.
- Report every replicate. Do not choose the best replicate as the result.
- For each completed new-seed checkpoint, run the 12-step valid150 evaluation
  twice in independent directories and report both values and their mean.
- No prompt, decoding, task, budget or model change is made in response to any
  observed result.

## Config fingerprints

```text
093ea988e200c94a06efe09a9ed21872b149d2120ffd51c59034f103ae4775dd  eval12_repeat.json
c01568b35e08a1d6e9fdeaabfb45d842e655fa6a2265273eac977ecd9ba7776d  eval16_repeat.json
```
