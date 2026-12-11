#!/usr/bin/env python3
"""Build witnessed recovery prefixes from train rollouts and train-only rules."""
import argparse
import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from rl.recovery import build_pool,fingerprint
from rl.core import digest
from rl.pool_artifacts import RECOVERY_VERSION, read_json, source_entry, write_pool

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tasks', default='data/datasets/multistep_v1/tasks.json')
    parser.add_argument('--catalog', default='data/datasets/multistep_v1/recipe_catalog.json')
    parser.add_argument('--rollouts', required=True)
    parser.add_argument('--output', default='data/datasets/recovery_v2/pool.json')
    args = parser.parse_args()
    tasks, catalog = read_json(args.tasks), read_json(args.catalog)
    rejections = []
    with Path(args.rollouts).open(encoding='utf-8') as handle:
        records, rejected = build_pool(tasks, catalog, (json.loads(line) for line in handle),
                                       rejections=rejections)
    counts = {key: sum(r['source'] == key for rows in records.values() for r in rows)
              for key in ('model_success', 'reference_error_injection')}
    statistics = {'eligible_scenes': len(records), 'prefixes': sum(map(len, records.values())),
                  'sources': counts, 'rejected_source_prefixes': rejected}
    payload = {'tasks_sha256': digest(args.tasks), 'catalog_sha256': fingerprint(catalog), 'max_steps': 12,
               'records': records, 'source_rollouts_sha256': digest(args.rollouts), 'statistics': statistics}
    write_pool(args.output, RECOVERY_VERSION, payload,
               [source_entry(args.tasks), source_entry(args.catalog), source_entry(args.rollouts, required=False)],
               {'method': 'rebuild_from_rollouts', 'max_steps': 12, 'max_prefix': 6},
               {**statistics, 'rejections': rejections})
    print(json.dumps(statistics))


if __name__ == '__main__':
    main()
