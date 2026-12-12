#!/usr/bin/env python3
"""Aggregate final-sprint evaluations and training runs from an explicit manifest.

The manifest is a JSON list of records:
  {"label": "...", "role": "baseline|A|B", "seed": 42,
   "evals12": ["path/to/evaluation.json", ...],
   "evals16": ["path/to/evaluation.json", ...],   # optional
   "train": "path/to/training/run_dir"}           # optional
A legacy single "eval12"/"eval16" path is accepted as a one-element list.

All seeds and all replicates are reported; seed-level statistics use the mean
of the replicates for that seed. No seed or replicate is selected as "the"
result.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
T_CRIT_95 = {2: 12.706, 3: 4.303, 4: 3.182}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_eval(path):
    payload = json.loads((ROOT / path).read_text(encoding='utf-8'))
    return payload['metrics'], payload['episodes']


def eval_paths(record, key):
    paths = record.get(key)
    if paths is None:
        single = record.get(key[:-1])
        paths = [single] if single else []
    return list(paths)


def summary_ci(values):
    values = [float(v) for v in values]
    result = {
        'n': len(values),
        'values': values,
        'mean': statistics.mean(values) if values else None,
        'std_sample': statistics.stdev(values) if len(values) > 1 else None,
    }
    if len(values) > 1:
        half = T_CRIT_95[len(values)] * result['std_sample'] / math.sqrt(len(values))
        result['ci95_t'] = [result['mean'] - half, result['mean'] + half]
    else:
        result['ci95_t'] = None
    return result


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(b, c) + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def summarize_eval(path):
    metrics, episodes = load_eval(path)
    return {
        'path': path,
        'sha256': sha256(ROOT / path),
        'scenarios': len(episodes),
        'success_count': sum(e['success'] for e in episodes),
        'success_rate': metrics['success_rate'],
        'mean_steps': metrics['mean_steps'],
        'mean_reward': metrics['mean_reward'],
        'schema_valid_rate': metrics['schema_valid_rate'],
        'execution_valid_rate': metrics['execution_valid_rate'],
        'by_difficulty': {
            level: {
                'scenarios': row['scenarios'],
                'success_count': round(row['success_rate'] * row['scenarios']),
                'success_rate': row['success_rate'],
                'mean_steps': row['mean_steps'],
            }
            for level, row in metrics['by_difficulty'].items()
        },
        'episodes': episodes,
    }


def mean_field(replicates, field, digits=4):
    return round(statistics.mean(r[field] for r in replicates), digits)


def evaluate_entry(record):
    replicates12 = [summarize_eval(p) for p in eval_paths(record, 'evals12')]
    if not replicates12:
        raise SystemExit(f"{record['label']}: no eval12 replicates in manifest")
    primary = replicates12[0]
    result = {
        'label': record['label'],
        'role': record['role'],
        'seed': record['seed'],
        'eval12_path': primary['path'],
        'eval12_sha256': primary['sha256'],
        'scenarios': primary['scenarios'],
        'success_count': primary['success_count'],
        'success_rate': primary['success_rate'],
        'mean_steps': primary['mean_steps'],
        'schema_valid_rate': primary['schema_valid_rate'],
        'execution_valid_rate': primary['execution_valid_rate'],
        'by_difficulty': primary['by_difficulty'],
        'eval12_replicates': [{k: v for k, v in r.items() if k != 'episodes'}
                              for r in replicates12],
        'success_counts_12': [r['success_count'] for r in replicates12],
        'success_count_12_mean': statistics.mean(r['success_count'] for r in replicates12),
        'success_rate_12_mean': round(statistics.mean(r['success_rate'] for r in replicates12), 4),
        'mean_steps_12_mean': mean_field(replicates12, 'mean_steps'),
        'schema_valid_rate_12_mean': mean_field(replicates12, 'schema_valid_rate'),
        'execution_valid_rate_12_mean': mean_field(replicates12, 'execution_valid_rate'),
        'episodes': primary['episodes'],
    }
    if len(replicates12) > 1:
        first = {e['task_id']: e['success'] for e in replicates12[0]['episodes']}
        second = {e['task_id']: e['success'] for e in replicates12[1]['episodes']}
        flipped = sorted(t for t in first if first[t] != second[t])
        result['replicate_task_flips'] = {
            'count': len(flipped),
            'first_replicate_only_success': sorted(t for t in flipped if first[t]),
            'second_replicate_only_success': sorted(t for t in flipped if second[t]),
        }
    paths16 = eval_paths(record, 'evals16')
    if paths16:
        replicates16 = [summarize_eval(p) for p in paths16]
        m16 = replicates16[0]
        result.update({
            'eval16_path': m16['path'],
            'eval16_sha256': m16['sha256'],
            'success_count16': m16['success_count'],
            'success_rate16': m16['success_rate'],
            'mean_steps16': m16['mean_steps'],
            'schema_valid_rate16': m16['schema_valid_rate'],
            'execution_valid_rate16': m16['execution_valid_rate'],
            'by_difficulty16': m16['by_difficulty'],
            'eval16_replicates': [{k: v for k, v in r.items() if k != 'episodes'}
                                  for r in replicates16],
            'success_counts_16': [r['success_count'] for r in replicates16],
            'success_count_16_mean': statistics.mean(r['success_count'] for r in replicates16),
            'success_rate_16_mean': round(statistics.mean(r['success_rate'] for r in replicates16), 4),
            'mean_steps_16_mean': mean_field(replicates16, 'mean_steps'),
            'replicates': {'eval12': replicates12, 'eval16': replicates16},
        })
    else:
        result['replicates'] = {'eval12': replicates12}
    if record.get('train'):
        train = ROOT / record['train']
        metrics_rows = [json.loads(line) for line in
                        (train / 'metrics.jsonl').read_text(encoding='utf-8').splitlines()]
        complete = json.loads((train / 'run_complete.json').read_text(encoding='utf-8'))
        post = json.loads((train.parent / 'postcheck.json').read_text(encoding='utf-8')) \
            if (train.parent / 'postcheck.json').is_file() else {}
        first = metrics_rows[:10]
        last = metrics_rows[-10:]
        result['training'] = {
            'run_dir': str(train.relative_to(ROOT)),
            'metrics_rows': len(metrics_rows),
            'optimizer_steps': complete.get('optimizer_steps'),
            'generated_tokens': sum(r.get('generated_tokens', 0) for r in metrics_rows),
            'wall_seconds_sum': sum(r.get('seconds', 0) for r in metrics_rows),
            'signal_groups': sum(bool(r.get('signal_group')) for r in metrics_rows),
            'train_success_rate_mean': statistics.mean(r['success_rate'] for r in metrics_rows),
            'train_success_rate_first10': statistics.mean(r['success_rate'] for r in first),
            'train_success_rate_last10': statistics.mean(r['success_rate'] for r in last),
            'train_mean_steps_mean': statistics.mean(r['mean_steps'] for r in metrics_rows),
            'final_checkpoint': complete.get('final_checkpoint'),
            'final_adapter_sha256': post.get('final_adapter_sha256'),
            'final_manifest_sha256': post.get('final_manifest_sha256'),
            'checkpoint_valid': post.get('checkpoint_valid'),
            'run_id': complete.get('run_id'),
        }
    return result


def strip_episodes(entry):
    return {k: v for k, v in entry.items() if k not in ('episodes', 'replicates')}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--out', default='runs/final_sprint/analysis/statistics.json')
    args = parser.parse_args()
    records = json.loads((ROOT / args.manifest).read_text(encoding='utf-8'))
    entries = [evaluate_entry(r) for r in records]
    groups = {}
    for role in ('baseline', 'A', 'B'):
        selected = [e for e in entries if e['role'] == role]
        if not selected:
            continue
        groups[role] = {
            'seeds': [e['seed'] for e in selected],
            'success_counts_12_by_seed': {e['seed']: e['success_counts_12'] for e in selected},
            'success_count_12_mean_by_seed': {e['seed']: e['success_count_12_mean']
                                              for e in selected},
            'success_rate_12_mean_by_seed': {e['seed']: e['success_rate_12_mean']
                                             for e in selected},
            'success_rate_summary': summary_ci([e['success_rate_12_mean'] for e in selected]),
            'mean_steps_by_seed': {e['seed']: e['mean_steps_12_mean'] for e in selected},
            'mean_steps_summary': summary_ci([e['mean_steps_12_mean'] for e in selected]),
            'execution_valid_rate_by_seed': {e['seed']: e['execution_valid_rate_12_mean']
                                             for e in selected},
            'difficulty': {
                level: {
                    'success_counts': {e['seed']: e['by_difficulty'][level]['success_count']
                                       for e in selected},
                    'success_rate_summary': summary_ci(
                        [e['by_difficulty'][level]['success_rate'] for e in selected]),
                }
                for level in ('L0', 'L1', 'L2')
            },
        }
        if role != 'baseline':
            groups[role]['training'] = {
                e['seed']: e.get('training') for e in selected
            }
        sixteen = [e for e in selected if 'success_rate_16_mean' in e]
        if sixteen:
            groups[role]['success_counts_16_by_seed'] = {
                e['seed']: e['success_counts_16'] for e in sixteen}
            groups[role]['success_rate_16_mean_by_seed'] = {
                e['seed']: e['success_rate_16_mean'] for e in sixteen}
            groups[role]['success_rate_16_summary'] = summary_ci(
                [e['success_rate_16_mean'] for e in sixteen])

    ab = []
    for seed in sorted({e['seed'] for e in entries if e['role'] == 'A'} &
                       {e['seed'] for e in entries if e['role'] == 'B'}):
        a = next(e for e in entries if e['role'] == 'A' and e['seed'] == seed)
        b = next(e for e in entries if e['role'] == 'B' and e['seed'] == seed)
        if len(a['replicates']['eval12']) != len(b['replicates']['eval12']):
            raise SystemExit(f'seed {seed}: A/B replicate counts differ')
        replicate_tables = []
        for index, (ra, rb) in enumerate(zip(a['replicates']['eval12'],
                                             b['replicates']['eval12'])):
            at = {e['task_id']: e['success'] for e in ra['episodes']}
            bt = {e['task_id']: e['success'] for e in rb['episodes']}
            if set(at) != set(bt):
                raise SystemExit(f'seed {seed} replicate {index}: A/B task sets differ')
            table = {'both_success': 0, 'A_only': 0, 'B_only': 0, 'both_fail': 0}
            for task in sorted(at):
                key = ('both_success' if at[task] and bt[task] else
                       'A_only' if at[task] else 'B_only' if bt[task] else 'both_fail')
                table[key] += 1
            replicate_tables.append({
                'replicate': index,
                'A_success': ra['success_count'],
                'B_success': rb['success_count'],
                'A_minus_B_success': ra['success_count'] - rb['success_count'],
                'A_minus_B_rate': (ra['success_count'] - rb['success_count']) / len(at),
                'discordant_table': table,
                'mcnemar_exact_p_two_sided': mcnemar_exact(table['A_only'], table['B_only']),
            })
        ab.append({
            'seed': seed,
            'A_success_replicate_mean': a['success_count_12_mean'],
            'B_success_replicate_mean': b['success_count_12_mean'],
            'A_minus_B_success_replicate_mean':
                a['success_count_12_mean'] - b['success_count_12_mean'],
            'A_minus_B_rate_replicate_mean':
                (a['success_count_12_mean'] - b['success_count_12_mean']) / a['scenarios'],
            'per_replicate': replicate_tables,
        })
    paired_diffs = [row['A_minus_B_rate_replicate_mean'] for row in ab]
    result = {
        'manifest': args.manifest,
        'manifest_sha256': sha256(ROOT / args.manifest),
        'entries': [strip_episodes(e) for e in entries],
        'groups': groups,
        'ab_paired_by_seed': ab,
        'ab_paired_rate_difference_summary': summary_ci(paired_diffs),
        'notes': [
            'All seeds and all replicates are reported; no best-seed or best-replicate selection.',
            'Original seed 42 has two 12-step and two 16-step replicates; new seeds have two '
            '12-step replicates each.',
            'Seed-level values are the mean over within-seed replicates; replicate spread is '
            'reported per seed via eval12_replicates.',
            't intervals are descriptive with n=3 seeds, t=4.303.',
            'McNemar exact p is reported per seed and replicate; it is not evidence of a '
            'seed-level effect.',
            'Tasks are reused across models and seeds, so pooled task-level tests are not '
            'independent.',
        ],
    }
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({role: groups[role]['success_rate_summary'] for role in groups}, indent=2))
    print('AB', json.dumps(ab, ensure_ascii=False, indent=2))
    print('wrote', out)


if __name__ == '__main__':
    main()
