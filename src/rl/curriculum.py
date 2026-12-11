"""Train-only adaptive sampling and reachable, progressively longer starts."""
import copy

from .core import ROOT, digest
from .isolation import IsolationViolation
from .pool_artifacts import CURRICULUM_VERSION, isolation_for, read_pool
from .recovery import history_calls, validate_pool_records, validated_record


class AdaptiveCurriculum:
    def __init__(self, scenes, catalog, cfg, saved=None, isolation=None):
        data, self.manifest = read_pool(cfg['adaptive_curriculum_path'], CURRICULUM_VERSION,
                                       cfg.get('adaptive_curriculum_sha256'))
        self.isolation = isolation or isolation_for(cfg)
        if data['tasks_sha256'] != digest(ROOT / cfg['tasks_path']):
            raise ValueError('Curriculum task version mismatch')
        if data['recipes_sha256'] != digest(ROOT / cfg['recipes_path']) or data['max_steps'] != cfg['max_steps']:
            raise ValueError('Curriculum rules/budget mismatch')
        self.original = list(scenes)
        self.scenes = {s['task_id']: s for s in scenes}
        self.isolation.check_extra_scenes(data['extra_scenes'])
        for scene in data['extra_scenes']:
            if scene['split'] != 'train' or scene['task_id'] in self.scenes:
                raise ValueError('Augmentation must contain distinct train scenarios')
            self.scenes[scene['task_id']] = scene
        self.catalog, self.cfg = catalog, cfg
        self.bridges = validate_pool_records(data['bridges'], self.scenes, catalog, cfg, self.isolation, bridge=True)
        self.errors = validate_pool_records(data['recovery_records'], self.scenes, catalog, cfg, self.isolation)
        self.stats, self.last = {}, {}
        for tid, p in data['historical_success'].items():
            if tid not in self.isolation.train_ids or tid not in self.scenes or not 0 <= p <= 1:
                raise ValueError('Curriculum prior contains non-training scenario')
            self.stats[tid + ':full'] = [1 + 2 * p, 4.0]
        self.bridge_ids = sorted(self.bridges)
        if not self.bridge_ids:
            raise ValueError('Curriculum needs reachable bridge starts')
        if saved:
            self.stats, self.last = saved['stats'], saved['last']
            self.errors = validate_pool_records(saved['errors'], self.scenes, catalog, cfg, self.isolation)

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
        tid = scene['task_id']
        if scene['split'] != 'train' or tid not in self.scenes:
            raise IsolationViolation(tid, 'current_policy_success', 'non_train')
        scene = self.scenes[tid]
        key = scene['task_id'] + ':' + metadata['bucket']
        success, total = self.stats.get(key, [1.0, 2.0])
        # Finite memory lets the curriculum follow the changing current policy.
        if total > 32:
            success *= .8
            total *= .8
        self.stats[key] = [success + sum(e['success'] for e in group), total + len(group)]
        events = []
        for index, episode in enumerate(group):
            if not episode['success']:
                continue
            history = episode['history']
            error = next((i for i, h in enumerate(history) if h['status'] == 'error'), None)
            if error is None or error + 1 > self.cfg.get('branch_max_prefix', 6):
                continue
            event = {'episode': index, 'task_id': tid, 'source': 'current_policy_success',
                     'prefix_steps': error + 1}
            try:
                calls = history_calls(history)
                record = validated_record(scene, self.catalog, calls[:error + 1], calls[error + 1:],
                                          self.cfg['max_steps'], event['source'], history[:error + 1],
                                          isolation=self.isolation)
            except IsolationViolation as exc:
                events.append({**event, **exc.details, 'status': 'rejected'})
                continue
            except (ValueError, KeyError, TypeError) as exc:
                events.append({**event, 'status': 'rejected', 'reason': 'invalid_replay', 'error': str(exc)})
                continue
            rows = self.errors.setdefault(tid, [])
            event['history_sha256'] = record['history_sha256']
            if not any(r['history_sha256'] == record['history_sha256'] for r in rows):
                rows.append(record)
                events.append({**event, 'status': 'accepted',
                               'evicted_history_sha256': [row['history_sha256'] for row in rows[:-3]]})
                del rows[:-3]
            else:
                events.append({**event, 'status': 'duplicate'})
        return events
