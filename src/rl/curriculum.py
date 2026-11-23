"""Train-only adaptive sampling and reachable, progressively longer starts."""
import copy
import json
from pathlib import Path

from .core import digest
from .environment import ToolEnvironment
from .recovery import history_calls, restore, validated_record


class AdaptiveCurriculum:
    def __init__(self, scenes, catalog, cfg, saved=None):
        data = json.loads(Path(cfg['adaptive_curriculum_path']).read_text())
        if data['tasks_sha256'] != digest(cfg['tasks_path']):
            raise ValueError('Curriculum task version mismatch')
        if data['recipes_sha256'] != digest(cfg['recipes_path']) or data['max_steps'] != cfg['max_steps']:
            raise ValueError('Curriculum rules/budget mismatch')
        self.original = list(scenes)
        self.scenes = {s['task_id']: s for s in scenes}
        for scene in data['extra_scenes']:
            if scene['split'] != 'train' or scene['task_id'] in self.scenes:
                raise ValueError('Augmentation must contain distinct train scenarios')
            self.scenes[scene['task_id']] = scene
        self.catalog, self.cfg = catalog, cfg
        self.bridges = data['bridges']
        self.errors = copy.deepcopy(data['recovery_records'])
        self.stats, self.last = {}, {}
        for tid, p in data['historical_success'].items():
            if tid not in self.scenes:
                raise ValueError('Curriculum prior contains non-training scenario')
            self.stats[tid + ':full'] = [1 + 2 * p, 4.0]
        for records in (self.bridges, self.errors):
            for tid, rows in records.items():
                if tid not in self.scenes:
                    raise ValueError('Curriculum prefix contains non-training scenario')
                for record in rows:
                    restore(ToolEnvironment(catalog, cfg['max_steps'], cfg['rewards']),
                            self.scenes[tid], self.scenes[tid]['instruction'], record)
        self.bridge_ids = sorted(self.bridges)
        if not self.bridge_ids:
            raise ValueError('Curriculum needs reachable bridge starts')
        if saved:
            self.stats, self.last, self.errors = saved['stats'], saved['last'], saved['errors']

    def snapshot(self):
        return {'stats': self.stats, 'last': self.last, 'errors': self.errors}

    def probability(self, tid, bucket='full'):
        success, total = self.stats.get(tid + ':' + bucket, [1.0, 2.0])
        return success / total

    def choose(self, update, rng):
        # Every ten updates contain five frontier, three bridge, two retention groups.
        mode = ('hard', 'bridge', 'hard', 'uniform', 'bridge',
                'hard', 'bridge', 'hard', 'uniform', 'hard')[(update - 1) % 10]
        record, stage = None, 0
        if mode == 'uniform':
            scene = rng.choice(self.original)
        else:
            ids = sorted(self.scenes) if mode == 'hard' else self.bridge_ids
            weights = []
            for tid in ids:
                p = self.probability(tid)
                age = min(2.0, max(0, update - self.last.get(tid, 0)) / 200)
                target = self.scenes[tid]['goal']['item']
                focus = 2.0 if target in {'crafting_table', 'furnace', 'iron_ingot', 'cooked_beef', 'iron_pickaxe'} else 1.0
                potential = .05 + p * (1 - p) if mode == 'hard' else .05 + 1 - p
                weights.append(focus * potential * (1 + age))
            tid = rng.choices(ids, weights=weights, k=1)[0]
            scene = self.scenes[tid]
            if mode == 'bridge':
                stage = 1 if update <= 300 else 2 if update <= 600 else 3
                records = self.bridges[tid]
                exact = [r for r in records if r['witness_steps'] == stage]
                record = rng.choice(exact or [min(records, key=lambda r: r['witness_steps'])])
                errors = [r for r in self.errors.get(tid, []) if r['witness_steps'] <= stage]
                if errors and rng.random() < .5:
                    record = rng.choice(errors)
        bucket = 'full' if record is None else ('error' if record.get('kind') != 'reference_bridge' else f"bridge_{record['witness_steps']}")
        metadata = {'mode': mode, 'bucket': bucket, 'stage': stage,
                    'estimated_success_before': self.probability(scene['task_id'], bucket),
                    'augmented': scene['task_id'].startswith('train_curriculum_')}
        self.last[scene['task_id']] = update
        return scene, copy.deepcopy(record), metadata

    def observe(self, scene, group, metadata):
        key = scene['task_id'] + ':' + metadata['bucket']
        success, total = self.stats.get(key, [1.0, 2.0])
        # Finite memory lets the curriculum follow the changing current policy.
        if total > 32:
            success *= .8
            total *= .8
        self.stats[key] = [success + sum(e['success'] for e in group), total + len(group)]
        for episode in group:
            if not episode['success']:
                continue
            history = episode['history']
            error = next((i for i, h in enumerate(history) if h['status'] == 'error'), None)
            if error is None or error + 1 > self.cfg.get('branch_max_prefix', 6):
                continue
            calls = history_calls(history)
            try:
                record = validated_record(scene, self.catalog, calls[:error + 1], calls[error + 1:],
                                          self.cfg['max_steps'], 'current_policy_success', history[:error + 1])
            except (ValueError, KeyError, TypeError):
                continue
            rows = self.errors.setdefault(scene['task_id'], [])
            if not any(r['history_sha256'] == record['history_sha256'] for r in rows):
                rows.append(record)
                del rows[:-3]
