"""Completion masks and length-bucketed microbatches for equivalent RL losses."""

def score_batch_inputs(turns, pad_token):
    if not turns or any(not t['prompt_ids'] or not t['completion_ids'] for t in turns):
        raise ValueError('Scoring needs nonempty prompts/completions')
    width=max(len(t['prompt_ids'])+len(t['completion_ids']) for t in turns)
    outputs=max(len(t['completion_ids']) for t in turns)
    return {'input_ids':[t['prompt_ids']+t['completion_ids']+
                         [pad_token]*(width-len(t['prompt_ids'])-len(t['completion_ids'])) for t in turns],
            'attention_mask':[[1]*(len(t['prompt_ids'])+len(t['completion_ids']))+
                              [0]*(width-len(t['prompt_ids'])-len(t['completion_ids'])) for t in turns],
            'prediction_positions':[[len(t['prompt_ids'])-1+j if j<len(t['completion_ids']) else 0
                                     for j in range(outputs)] for t in turns],
            'targets':[t['completion_ids']+[pad_token]*(outputs-len(t['completion_ids'])) for t in turns],
            'completion_mask':[[1]*len(t['completion_ids'])+[0]*(outputs-len(t['completion_ids'])) for t in turns]}


def length_batches(items, size, turn_of=lambda item:item):
    if type(size) is not int or size<1:raise ValueError('Microbatch size must be a positive integer')
    if size==1:return [[pair] for pair in enumerate(items)]
    # Stable indices let callers restore the original episode/turn ordering.
    ordered=sorted(enumerate(items),key=lambda pair:len(turn_of(pair[1])['prompt_ids'])+len(turn_of(pair[1])['completion_ids']))
    return [ordered[i:i+size] for i in range(0,len(ordered),size)]


def objective_items(group, coefficients, local, local_coefficients, branch_weight, shared_local=False):
    result=[]
    for episode,values in zip(group,coefficients):
        result.extend((turn,a) for turn,a in zip(episode['turns'],values))
    for episode,values in zip(local,local_coefficients):
        if shared_local:
            result.extend((turn,branch_weight*a) for turn,a in zip(episode['turns'],values)
                          if turn.get('conditional_group_size',0)>1)
        else:result.append((episode['turns'][0],branch_weight*values[0]))
    return result
