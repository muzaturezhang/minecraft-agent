"""Composition holdout checks for persisted prefixes and observation-only rollout audits."""

import json

from dataset.scenario_generator import fingerprint, segments, signature

PROTOCOL = 'composition-holdout-v1'


class IsolationViolation(ValueError):
    def __init__(self, task_id, source, reason, matches=None):
        self.details = {'task_id': task_id, 'source': source, 'reason': reason}
        if matches is not None:
            self.details['matches'] = matches
        counts = '' if matches is None else f' (all={len(matches["all"])}, success={len(matches["success"])})'
        super().__init__(f'{source} {task_id}: {reason}{counts}')


class CompositionIsolation:
    def __init__(self, tasks, generation=None):
        self.reserved = {s['metadata']['composition_signature'] for s in tasks
                         if s['split'] == 'test' and s['metadata']['test_partition'] == 'composition'}
        self.lengths = sorted({len(json.loads(sig)) for sig in self.reserved})
        self.train_ids = {s['task_id'] for s in tasks if s['split'] == 'train'}
        self.train_signatures = {s['metadata']['composition_signature'] for s in tasks if s['split'] == 'train'}
        self.task_ids = {s['task_id'] for s in tasks}
        self.fingerprints = {fingerprint(s['goal'], s['initial_state']) for s in tasks}
        self.generation = generation

    def matches(self, history):
        """Return each occurrence with one-based indices into the original history."""
        parsed = [(i, row) for i, row in enumerate(history, 1) if row['tool_call'] is not None]
        views = {'all': parsed, 'success': [(i, row) for i, row in parsed if row['status'] == 'success']}
        found = {}
        for name, rows in views.items():
            actions = json.loads(signature([{'call': row['tool_call']} for _, row in rows]))
            matches = []
            for size in self.lengths:
                for start in range(len(rows) - size + 1):
                    stop = start + size
                    sig = json.dumps(actions[start:stop], sort_keys=True, separators=(',', ':'))
                    if sig in self.reserved:
                        matches.append({'signature': sig, 'history_steps': [i for i, _ in rows[start:stop]]})
            found[name] = matches
        return found

    def check_prefix(self, scene, source, history):
        if scene['split'] != 'train':
            raise IsolationViolation(scene['task_id'], source, 'non_train')
        matches = self.matches(history)
        if any(matches.values()):
            raise IsolationViolation(scene['task_id'], source, 'reserved_composition', matches)

    def check_extra_scenes(self, scenes):
        ids, seen = set(self.task_ids), set(self.fingerprints)
        heldout = set(self.generation['heldout_targets'])
        for scene in scenes:
            tid = scene['task_id']
            meta = scene['metadata']
            if scene['split'] != 'train' or meta['test_partition'] is not None:
                raise IsolationViolation(tid, 'augmentation', 'non_train')
            fp = fingerprint(scene['goal'], scene['initial_state'])
            if tid in ids or fp in seen:
                raise IsolationViolation(tid, 'augmentation', 'duplicate_scene')
            if fp != scene['scenario_group'] or fp != meta['semantic_fingerprint'] or 'steps' in scene:
                raise IsolationViolation(tid, 'augmentation', 'invalid_scene_metadata')
            sig = meta['composition_signature']
            if segments(sig) & self.reserved:
                raise IsolationViolation(tid, 'augmentation', 'reserved_composition')
            length = len(json.loads(sig))
            low, high = self.generation['difficulty_reference_steps'][meta['difficulty']]
            if meta['difficulty'] not in ('L1', 'L2') or sig not in self.train_signatures or not low <= length <= high:
                raise IsolationViolation(tid, 'augmentation', 'out_of_scope_reference_plan')
            if heldout & quoted_strings([scene['goal'], scene['initial_state'], json.loads(sig)]):
                raise IsolationViolation(tid, 'augmentation', 'heldout_target')
            ids.add(tid)
            seen.add(fp)


def quoted_strings(value):
    if isinstance(value, str):
        return {value}
    if isinstance(value, dict):
        return set(value).union(*(quoted_strings(v) for v in value.values()))
    if isinstance(value, list):
        return set().union(*(quoted_strings(v) for v in value))
    return set()


def rollout_exposure(isolation, main, local, objective, persistence):
    """Audit generated and inherited history without changing any objective weights."""
    weights = {id(turn): weight for turn, weight in objective}
    result = {'persistence': persistence}
    for label, episodes in (('main', main), ('local', local)):
        result[label] = []
        for index, episode in enumerate(episodes):
            inherited = len(episode['history']) - len(episode['turns'])
            for view, hits in isolation.matches(episode['history']).items():
                for hit in hits:
                    generated = [step for step in hit['history_steps'] if step > inherited]
                    included = [step for step in generated if id(episode['turns'][step - inherited - 1]) in weights]
                    nonzero = [step for step in included if weights[id(episode['turns'][step - inherited - 1])] != 0]
                    scope = 'generated' if generated == hit['history_steps'] else 'crosses_prefix' if generated else 'inherited'
                    result[label].append({**hit, 'view': view, 'episode': index, 'inherited_steps': inherited,
                                          'generated_steps': generated, 'objective_steps': included,
                                          'nonzero_objective_steps': nonzero, 'scope': scope})
    return result
