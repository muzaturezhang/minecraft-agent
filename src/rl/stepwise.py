"""Causal return-to-go and fixed-history branch comparisons for tool policies."""
import copy
import math
import os

from .batching import length_batches

from .core import advantages
from .environment import messages
from .recovery import fingerprint


def credit(group, policy, cfg, stepwise=True):
    """Other independent trajectories supply an action-independent LOO baseline."""
    totals, kls, returns = [], [], []
    flat=[turn for episode in group for turn in episode['turns']]
    batch_size=int(os.environ.get('MC_SCORE_BATCH_SIZE','1'))
    if cfg['kl_beta'] and batch_size>1:
        for chunk in length_batches(flat,batch_size):
            turns=[turn for _,turn in chunk]
            current=policy.log_prob_sums(turns).tolist()
            reference=policy.log_prob_sums(turns,reference=True).tolist()
            for turn,old,ref in zip(turns,current,reference):turn['_batched_kl']=old-ref
    for episode in group:
        costs = []
        for turn in episode['turns']:
            if cfg['kl_beta']:
                kl = turn.pop('_batched_kl') if batch_size>1 else (
                    policy.log_prob_sum(turn).item()-policy.log_prob_sum(turn, reference=True).item())
            else:kl=0.0
            turn['sampled_log_ratio'] = kl
            turn['regularized_reward'] = turn['environment_reward'] - cfg['kl_beta'] * kl
            costs.append(kl)
        future, values = 0.0, []
        for turn in reversed(episode['turns']):
            future = turn['regularized_reward'] + future
            values.append(future)
        values.reverse()
        for turn, value in zip(episode['turns'], values):
            turn['return_to_go'] = value
        totals.append(values[0]); kls.append(sum(costs)); returns.append(values)
    if not all(math.isfinite(x) for values in returns for x in values):
        raise FloatingPointError('Nonfinite turn return')
    episode_adv = advantages(totals)
    coefficients = []
    for i, values in enumerate(returns):
        baseline = (sum(totals) - totals[i]) / (len(totals) - 1)
        coefficients.append([value - baseline for value in values] if stepwise
                            else [episode_adv[i]] * len(values))
    if cfg.get('credit_assignment')=='recovery_local':
        buckets={}
        for i,episode in enumerate(group):
            for j,turn in enumerate(episode['turns']):
                key=(tuple(turn['prompt_ids']),turn['remaining_steps'])
                buckets.setdefault(key,[]).append((i,j,turn))
        for bucket in buckets.values():
            local_adv=advantages([turn['return_to_go'] for _,_,turn in bucket]) if len(bucket)>1 else None
            for k,(i,j,turn) in enumerate(bucket):
                turn['conditional_group_size']=len(bucket)
                if local_adv is not None:coefficients[i][j]=local_adv[k]
    return coefficients, totals, kls


def branch_group(policy, group, cfg, rng):
    """Clone the configured pre/post-error env with original initial state and budget."""
    candidates = [turn['_branch_env'] for episode in group for turn in episode['turns']
                  if '_branch_env' in turn]
    if not candidates:
        return [], None
    anchor = rng.choice(candidates)
    envs = [copy.deepcopy(anchor) for _ in range(cfg['group_size'])]
    for env in envs:
        env.total_reward = 0.0
    episodes = [{'turns': [], 'infos': []} for _ in envs]
    observation = anchor.observe()
    identity = fingerprint({'observation': observation, 'remaining_steps': cfg['max_steps']-len(anchor.history)})
    while any(not env.done for env in envs):
        active = [i for i, env in enumerate(envs) if not env.done]
        prompts = [messages(envs[i].observe()) for i in active]
        turns = policy.sample_batch(prompts)
        if len(turns) != len(active):
            raise ValueError('Branch batch size mismatch')
        for i, turn in zip(active, turns):
            turn['remaining_steps']=cfg['max_steps']-len(envs[i].history)
            _, reward, _, info = envs[i].step(turn['raw'], turn['truncated'])
            turn['environment_reward'] = reward
            episodes[i]['turns'].append(turn); episodes[i]['infos'].append(info)
    for episode, env in zip(episodes, envs):
        episode.update(reward=env.total_reward, success=env.success,
                       steps=len(episode['turns']), history=env.history)
    return episodes, {'prompt_state_sha256': identity, 'prefix_steps': len(anchor.history),
                      'remaining_steps': cfg['max_steps']-len(anchor.history),
                      'first_actions': [e['turns'][0]['raw'] for e in episodes],
                      'last_history_status':anchor.history[-1]['status'] if anchor.history else None,
                      'mode':cfg.get('credit_assignment','stepwise_branch')}
