#!/usr/bin/env bash
# Run after SSH login, in the remote project root and activated Python env.
set -euo pipefail
mode="${1:-help}"
if [[ "$mode" == "help" ]]; then
  echo 'Usage: bash scripts/run_rl.sh {preflight|warmup|smoke|train|baseline} [configuration.json]'
  echo 'Set MC_REMOTE_HOSTNAME to the verified remote hostname and activate the Python environment first.'
  exit 0
fi
: "${MC_REMOTE_HOSTNAME:?Set this to the verified remote server hostname}"
python_bin="${MC_RL_PYTHON:-python3}"
cfg="${2:-configs/rl_rloo.json}"
case "$mode" in
  preflight) "$python_bin" scripts/preflight_rl.py --config "$cfg" --remote --model-smoke ;;
  warmup) "$python_bin" scripts/warmup_rl.py --config "$cfg" ;;
  smoke) "$python_bin" scripts/train_rl.py --config "$cfg" --updates 2 ;;
  train) "$python_bin" scripts/train_rl.py --config "$cfg" ;;
  baseline) "$python_bin" scripts/evaluate_rl.py --config "$cfg" --base-model --split valid --limit 30 ;;
  *) echo "Unknown mode: $mode" >&2; exit 2 ;;
esac
