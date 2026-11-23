"""Train-only error-prefix construction and replay with the original goal/budget."""
import copy
import hashlib
import json
import random
from pathlib import Path

from .environment import ToolEnvironment, compact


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


def validated_record(scene,catalog,prefix,witness,max_steps,source,expected_history=None):
    env=ToolEnvironment(catalog,max_steps)
    env.reset(scene)
    for call in prefix:
        env.step(call['raw'],call.get('truncated',False))
        if env.done:raise ValueError('Prefix terminates episode')
    if not prefix or env.history[-1]['status']!='error':raise ValueError('Expected an error prefix')
    if expected_history is not None and env.history!=expected_history:raise ValueError('Source history replay mismatch')
    record={'task_id':scene['task_id'],'calls':copy.deepcopy(prefix),'source':source,
            'state_sha256':fingerprint(env.state),'history_sha256':fingerprint(env.history),
            'witness_steps':len(witness)}
    for call in witness:
        if env.done:break
        env.step(call['raw'],call.get('truncated',False))
    if not env.success:raise ValueError('Witness does not complete original goal within budget')
    return record


def build_pool(tasks,catalog,rollouts,max_steps=12,max_prefix=6):
    scenes={s['task_id']:s for s in tasks if s['split']=='train'}
    records={};seen=set();rejected=0
    def add(record):
        key=(record['task_id'],fingerprint(record['calls']))
        if key not in seen:
            records.setdefault(record['task_id'],[]).append(record);seen.add(key)
    for row in rollouts:
        if row['task_id'] not in scenes:raise ValueError('Rollout source contains non-training scenario')
        scene=scenes[row['task_id']]
        for episode in row['episodes']:
            if not episode['success'] or len(records.get(scene['task_id'],[]))>=3:continue
            history=episode['history']
            index=next((i for i,h in enumerate(history) if h['status']=='error'),None)
            if index is None or index+1>max_prefix:continue
            try:
                calls=history_calls(history)
                add(validated_record(scene,catalog,calls[:index+1],calls[index+1:],max_steps,
                                     'model_success',history[:index+1]))
            except (ValueError,KeyError,TypeError):rejected+=1
    # Add recoverable prerequisite errors from train references where real examples are absent.
    for scene in scenes.values():
        if records.get(scene['task_id']):continue
        route=[{'raw':compact({'name':step['tool'],'arguments':step['args']}),'truncated':False} for step in scene['steps']]
        found=False
        for depth in range(min(len(route),max_prefix)):
            for future in range(len(route)-1,depth-1,-1):
                try:
                    record=validated_record(scene,catalog,route[:depth]+[route[future]],route[depth:],
                                            max_steps,'reference_error_injection')
                    add(record);found=True;break
                except (ValueError,KeyError,TypeError):pass
            if found:break
    return records,rejected


class RecoveryPool:
    def __init__(self,path,scenes,catalog,cfg):
        data=json.loads(Path(path).read_text())
        expected={s['task_id']:s for s in scenes}
        if data['tasks_sha256']!=hashlib.sha256(Path(cfg['tasks_path']).read_bytes()).hexdigest():
            raise ValueError('Recovery task data version mismatch')
        if data['catalog_sha256']!=fingerprint(catalog) or data['max_steps']!=cfg['max_steps']:
            raise ValueError('Recovery rules/budget mismatch')
        self.records=data['records']
        if set(self.records)-set(expected):raise ValueError('Recovery pool contains non-training scenarios')
        for task_id,records in self.records.items():
            for record in records:restore(ToolEnvironment(catalog,cfg['max_steps'],cfg['rewards']),expected[task_id],expected[task_id]['instruction'],record)
        eligible=sorted(self.records)
        random.Random(cfg['seed']+911).shuffle(eligible)
        self.selected=set(eligible[:min(round(len(scenes)*cfg.get('recovery_fraction',.5)),len(eligible))])
        self.seed=cfg['seed']

    def choose(self,scene,update):
        if scene['task_id'] not in self.selected:return None
        return random.Random(self.seed+update).choice(self.records[scene['task_id']])
