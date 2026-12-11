"""Train-only error-prefix construction and replay with the original goal/budget."""
import copy
import hashlib
import random

from .core import ROOT, digest
from .environment import ToolEnvironment, compact
from .isolation import CompositionIsolation, IsolationViolation
from .pool_artifacts import RECOVERY_VERSION, isolation_for, read_pool


def fingerprint(value):
    return hashlib.sha256(compact(value).encode()).hexdigest()


def history_calls(history):
    calls=[]
    for entry in history:
        raw=entry.get('raw_output')
        if raw is None:
            if entry.get('tool_call') is None:
                raise ValueError('Missing replayable call')
            raw=compact(entry['tool_call'])
        calls.append({'raw':raw,'truncated':entry.get('error')=='Output hit the generation limit without ending'})
    return calls


def restore(env, scene, instruction, record=None):
    env.reset(scene,instruction)
    if record is not None:
        if scene['split']!='train' or record['task_id']!=scene['task_id']:
            raise ValueError('Recovery prefixes belong to the same train scenario')
        calls=record['calls']
        if not calls or len(calls)>=env.max_steps:
            raise ValueError('Prefix leaves no action budget')
        for call in calls:
            env.step(call['raw'],call.get('truncated',False))
            if env.done:
                raise ValueError('Prefix already ends the episode')
        if record.get('kind') == 'reference_bridge':
            if record.get('source') != 'train_reference_prefix' or any(h['status'] != 'success' for h in env.history):
                raise ValueError('Bridge prefix must contain successful reachable train calls')
        elif env.history[-1]['status']!='error':
            raise ValueError('Recovery prefix must end with a real error')
        if fingerprint(env.state)!=record['state_sha256'] or fingerprint(env.history)!=record['history_sha256']:
            raise ValueError('Recovery replay differs from recorded state/history')
        # Only sampled continuation rewards enter this training episode's return.
        env.total_reward=0.0
    return env.observe()


def validate_pool_records(records, scenes, catalog, cfg, isolation, *, bridge=False, rejections=None):
    """Replay every record; only explicit offline derivation may filter overlap."""
    verified = {}
    for task_id, rows in records.items():
        if task_id not in scenes or scenes[task_id]['split'] != 'train':
            raise ValueError(f'Pool contains a non-training scenario: {task_id}')
        scene = scenes[task_id]
        if not rows:
            raise ValueError(f'Empty pool entry: {task_id}')
        for index, record in enumerate(rows):
            env = ToolEnvironment(catalog, cfg['max_steps'], cfg['rewards'])
            restore(env, scene, scene['instruction'], record)
            is_bridge = record.get('kind') == 'reference_bridge'
            witness_steps = record['witness_steps']
            if (is_bridge != bridge or type(witness_steps) is not int or witness_steps < 1
                    or len(env.history) + witness_steps > env.max_steps
                    or (bridge and witness_steps > 3)):
                raise ValueError(f'Invalid pool prefix kind or witness budget: {task_id}')
            try:
                isolation.check_prefix(scene, record['source'], env.history)
            except IsolationViolation as exc:
                if rejections is None:
                    raise
                rejections.append({**exc.details, 'record_index': index,
                                   'history_sha256': record['history_sha256']})
            else:
                verified.setdefault(task_id, []).append(record)
    return verified


def validated_record(scene,catalog,prefix,witness,max_steps,source,expected_history=None,*,isolation=None):
    if scene['split'] != 'train':
        raise IsolationViolation(scene['task_id'], source, 'non_train')
    if not witness or len(prefix) + len(witness) > max_steps:
        raise ValueError('Witness does not fit the remaining action budget')
    env=ToolEnvironment(catalog,max_steps)
    env.reset(scene)
    for call in prefix:
        env.step(call['raw'],call.get('truncated',False))
        if env.done:raise ValueError('Prefix terminates episode')
    if not prefix or env.history[-1]['status']!='error':raise ValueError('Expected an error prefix')
    if expected_history is not None and env.history!=expected_history:raise ValueError('Source history replay mismatch')
    if isolation is not None:
        isolation.check_prefix(scene, source, env.history)
    record={'task_id':scene['task_id'],'calls':copy.deepcopy(prefix),'source':source,
            'state_sha256':fingerprint(env.state),'history_sha256':fingerprint(env.history),
            'witness_steps':len(witness)}
    for call in witness:
        if env.done:break
        env.step(call['raw'],call.get('truncated',False))
    if not env.success:raise ValueError('Witness does not complete original goal within budget')
    return record


def build_pool(tasks,catalog,rollouts,max_steps=12,max_prefix=6,*,rejections=None):
    scenes={s['task_id']:s for s in tasks if s['split']=='train'}
    isolation = CompositionIsolation(tasks)
    records={};seen=set();rejected=0
    def reject(task_id, source, exc):
        nonlocal rejected
        rejected += 1
        if rejections is not None:
            details = exc.details if isinstance(exc, IsolationViolation) else {
                'task_id': task_id, 'source': source, 'reason': 'invalid_replay', 'error': str(exc)}
            rejections.append(details)
    def add(record):
        key=(record['task_id'],fingerprint(record['calls']))
        if key not in seen:
            records.setdefault(record['task_id'],[]).append(record);seen.add(key)
    for row in rollouts:
        if row['task_id'] not in scenes:
            raise ValueError(f"Rollout source contains a non-training scenario: {row['task_id']}")
        scene=scenes[row['task_id']]
        for episode in row['episodes']:
            if not episode['success'] or len(records.get(scene['task_id'],[]))>=3:continue
            history=episode['history']
            index=next((i for i,h in enumerate(history) if h['status']=='error'),None)
            if index is None or index+1>max_prefix:continue
            try:
                calls=history_calls(history)
                add(validated_record(scene,catalog,calls[:index+1],calls[index+1:],max_steps,
                                     'model_success',history[:index+1],isolation=isolation))
            except (ValueError,KeyError,TypeError) as exc:
                reject(scene['task_id'], 'model_success', exc)
    # Add recoverable prerequisite errors from train references where real examples are absent.
    for scene in scenes.values():
        if records.get(scene['task_id']):continue
        route=[{'raw':compact({'name':step['tool'],'arguments':step['args']}),'truncated':False} for step in scene['steps']]
        found=False
        for depth in range(min(len(route),max_prefix)):
            for future in range(len(route)-1,depth-1,-1):
                try:
                    record=validated_record(scene,catalog,route[:depth]+[route[future]],route[depth:],
                                            max_steps,'reference_error_injection',isolation=isolation)
                    add(record);found=True;break
                except IsolationViolation as exc:
                    reject(scene['task_id'], 'reference_error_injection', exc)
                except (ValueError,KeyError,TypeError):pass
            if found:break
    return records,rejected


class RecoveryPool:
    def __init__(self,path,scenes,catalog,cfg,isolation=None):
        data, self.manifest = read_pool(path, RECOVERY_VERSION, cfg.get('recovery_pool_sha256'))
        expected={s['task_id']:s for s in scenes}
        if data['tasks_sha256']!=digest(ROOT / cfg['tasks_path']):
            raise ValueError('Recovery task data version mismatch')
        if data['catalog_sha256']!=fingerprint(catalog) or data['max_steps']!=cfg['max_steps']:
            raise ValueError('Recovery rules/budget mismatch')
        self.records=validate_pool_records(data['records'], expected, catalog, cfg, isolation or isolation_for(cfg))
        eligible=sorted(self.records)
        random.Random(cfg['seed']+911).shuffle(eligible)
        self.selected=set(eligible[:min(round(len(scenes)*cfg.get('recovery_fraction',.5)),len(eligible))])
        self.seed=cfg['seed']

    def choose(self,scene,update):
        if scene['task_id'] not in self.selected:return None
        return random.Random(self.seed+update).choice(self.records[scene['task_id']])
