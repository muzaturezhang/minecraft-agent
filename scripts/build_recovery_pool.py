#!/usr/bin/env python3
"""Build witnessed recovery prefixes from train rollouts and train-only rules."""
import argparse,hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from rl.recovery import build_pool,fingerprint

def main():
 p=argparse.ArgumentParser();p.add_argument('--tasks',default='data/datasets/multistep_v1/tasks.json');p.add_argument('--catalog',default='data/datasets/multistep_v1/recipe_catalog.json');p.add_argument('--rollouts',required=True);p.add_argument('--output',default='data/datasets/recovery_v1/pool.json');args=p.parse_args()
 output=Path(args.output)
 if output.exists():raise ValueError('Choose a fresh recovery dataset path')
 tasks=json.loads(Path(args.tasks).read_text());catalog=json.loads(Path(args.catalog).read_text())
 with Path(args.rollouts).open() as handle:
  records,rejected=build_pool(tasks,catalog,(json.loads(line) for line in handle))
 counts={k:sum(r['source']==k for rows in records.values() for r in rows) for k in ('model_success','reference_error_injection')}
 payload={'tasks_sha256':hashlib.sha256(Path(args.tasks).read_bytes()).hexdigest(),'catalog_sha256':fingerprint(catalog),'max_steps':12,'records':records,'source_rollouts_sha256':hashlib.sha256(Path(args.rollouts).read_bytes()).hexdigest(),'statistics':{'eligible_scenes':len(records),'prefixes':sum(map(len,records.values())),'sources':counts,'rejected_source_prefixes':rejected}}
 output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(payload,ensure_ascii=False,indent=2));print(json.dumps(payload['statistics']),flush=True)
if __name__=='__main__':main()
