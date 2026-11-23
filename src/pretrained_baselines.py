"""Pretrained tool-policy inference against the frozen Minecraft rule environment."""
from __future__ import annotations

import copy
import json
import re
import time

from rl.environment import TOOLS, compact, messages, parse_call


def strict_json(raw):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f'Duplicate JSON key: {key}')
            result[key] = value
        return result
    return json.loads(raw, object_pairs_hook=unique,
                      parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))


def normalize_call(raw, interface):
    """Unwrap one native function call, preserving the model's argument values."""
    if interface == 'plain_json':
        return compact(parse_call(raw))
    if interface != 'native_tools':
        raise ValueError('Unknown interface')
    raw = raw.strip()
    match = re.fullmatch(r'<tool_call>\s*(.*?)\s*</tool_call>', raw, re.S)
    value = strict_json(match.group(1) if match else raw)
    if isinstance(value, dict) and set(value) == {'tool_calls'}:
        value = value['tool_calls']
    if isinstance(value, list):
        if len(value) != 1:
            raise ValueError('Each decision must contain exactly one call')
        value = value[0]
    if isinstance(value, dict) and 'function' in value:
        if set(value) - {'function', 'id', 'type'}:
            raise ValueError('Unexpected tool-call envelope fields')
        value = value['function']
    if not isinstance(value, dict) or set(value) != {'name', 'arguments'}:
        raise ValueError('Expected a function name and arguments')
    if isinstance(value['arguments'], str):
        value['arguments'] = strict_json(value['arguments'])
    return compact(parse_call(compact(value)))


def tool_definitions():
    descriptions = {
        'collect_resource': '采集指定数量资源；内部自动移动及选择工具，显式tool要求先装备。',
        'retrieve_items': '从已知箱子取出指定物品和数量。',
        'craft_item': '按给出的配方制作至少count个物品，允许整批多产出。',
        'smelt_item': '熔炼count个输入物品，消耗指定燃料。',
        'equip_item': '将背包物品装备到hand。',
    }
    result = []
    for name, (required, optional) in TOOLS.items():
        properties = {}
        for key, kind in {**required, **optional}.items():
            properties[key] = {'type': 'integer' if kind is int else 'string'}
            if key == 'count':
                properties[key].update(minimum=1, maximum=64)
        result.append({'type': 'function', 'function': {
            'name': name, 'description': descriptions[name],
            'parameters': {'type': 'object', 'properties': properties,
                           'required': list(required), 'additionalProperties': False}}})
    return result


def environment_input(raw, interface, truncated=False):
    """Keep plain-JSON feedback identical to the original policy environment."""
    if interface == 'plain_json' or truncated:
        return raw, None
    try:
        return normalize_call(raw, interface), None
    except (ValueError, TypeError) as exc:
        error = str(exc)
        return compact({'baseline_parse_error': error, 'raw_output': raw}), error


def baseline_messages(observation, interface, tool_format='openai'):
    turns = messages(observation)
    if interface == 'native_tools':
        turns = copy.deepcopy(turns)
        turns[0]['content'] = turns[0]['content'].replace(
            '只输出一个JSON对象，格式为{"name":"工具名","arguments":{参数}}，不要解释或代码块。',
            '每轮通过工具接口返回一个函数调用。')
        if tool_format == 'flat':
            turns[0]['content'] += '使用只含一个调用的JSON数组返回，元素包含name和arguments。'
    elif interface != 'plain_json':
        raise ValueError('Unknown interface')
    return turns


def summarize(records):
    if not records:
        raise ValueError('No episodes to summarize')
    result = summarize_base(records)
    for field, label in [('difficulty', 'by_difficulty'), ('test_partition', 'by_partition')]:
        groups = {}
        for key in sorted({row[field] for row in records}, key=str):
            group = [row for row in records if row[field] == key]
            metrics = summarize_base(group)
            groups[str(key)] = metrics
        result[label] = groups
    return result


def summarize_base(records):
    infos = [i for row in records for i in row['infos']]
    return {'scenarios': len(records),
            'success_rate': sum(row['success'] for row in records) / len(records),
            'mean_steps': sum(row['steps'] for row in records) / len(records),
            'mean_reward': sum(row['reward'] for row in records) / len(records),
            'schema_valid_rate': sum(i['schema_valid'] for i in infos) / len(infos),
            'execution_valid_rate': sum(i['execution_valid'] for i in infos) / len(infos)}


class PretrainedPolicy:
    def __init__(self, cfg, interface='plain_json', device='cuda:0', trace_path=None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch, self.cfg, self.interface = torch, cfg, interface
        self.device, self.trace_path, self.scene_id = device, trace_path, None
        if not device.startswith('cuda:') or not torch.cuda.is_available():
            raise RuntimeError('Use a verified remote CUDA device')
        torch.cuda.set_device(device)
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError('The frozen baseline configuration requires BF16 support')
        self.tokenizer = AutoTokenizer.from_pretrained(cfg['model_name'], revision=cfg['model_revision'])
        self.model = AutoModelForCausalLM.from_pretrained(
            cfg['model_name'], revision=cfg['model_revision'], torch_dtype=torch.bfloat16,
            attn_implementation='sdpa', trust_remote_code=False).to(device).eval()
        self.model.requires_grad_(False)
        if self.model.config.model_type != cfg['expected_model_type']:
            raise ValueError('Unexpected pretrained model architecture')
        self.resolved_revision = getattr(self.model.config, '_commit_hash', None)
        if self.resolved_revision != cfg['model_revision']:
            raise ValueError('Loaded model revision does not match the frozen baseline config')
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

    def sample(self, observation, greedy=True):
        return self.sample_batch([observation], [self.scene_id])[0]

    def sample_batch(self, observations, scene_ids):
        torch = self.torch
        tool_format = self.cfg.get('native_tool_format', 'openai')
        tools = tool_definitions()
        if tool_format == 'flat':
            tools = [tool['function'] for tool in tools]
        kwargs = {'tools': tools} if self.interface == 'native_tools' else {}
        prompts = [self.tokenizer.apply_chat_template(
            baseline_messages(obs, self.interface, tool_format), tokenize=True,
            add_generation_prompt=True, enable_thinking=False, **kwargs) for obs in observations]
        if not prompts or len(prompts) != len(scene_ids):
            raise ValueError('Supply one scene ID per nonempty observation batch')
        width = max(map(len, prompts))
        if width > self.cfg['generation']['max_prompt_tokens']:
            raise RuntimeError(f'Prompt length {width} exceeds the declared context budget')
        ids = torch.tensor([[self.tokenizer.pad_token_id] * (width-len(p)) + p for p in prompts], device=self.device)
        mask = torch.tensor([[0] * (width-len(p)) + [1] * len(p) for p in prompts], device=self.device)
        generation = copy.deepcopy(self.model.generation_config)
        generation.do_sample = False
        generation.max_new_tokens = self.cfg['generation']['max_new_tokens']
        generation.temperature, generation.top_p, generation.top_k = 1.0, 1.0, 50
        generation.repetition_penalty, generation.num_beams = 1.0, 1
        generation.pad_token_id = self.tokenizer.pad_token_id
        tick = time.monotonic()
        with torch.inference_mode():
            output = self.model.generate(input_ids=ids, attention_mask=mask,
                generation_config=generation, use_model_defaults=False, use_cache=True,
                temperature=1.0, top_p=1.0, top_k=50)
        eos = generation.eos_token_id
        eos = {eos} if isinstance(eos, int) else set(eos or [])
        results = []
        for index, (prompt, scene_id) in enumerate(zip(prompts, scene_ids)):
            completion = output[index, width:].tolist()
            ending = next((i for i, token in enumerate(completion) if token in eos), None)
            truncated = ending is None
            if ending is not None:
                completion = completion[:ending+1]
            raw = self.tokenizer.decode(completion, skip_special_tokens=True)
            normalized, error = environment_input(raw, self.interface, truncated)
            if self.trace_path:
                with self.trace_path.open('a') as handle:
                    handle.write(json.dumps({'task_id': scene_id, 'interface': self.interface,
                        'raw_output': raw, 'environment_input': normalized, 'parse_error': error,
                        'truncated': truncated, 'prompt_tokens': len(prompt),
                        'completion_tokens': len(completion), 'batch_size': len(prompts),
                        'batch_seconds': time.monotonic() - tick}, ensure_ascii=False) + '\n')
            results.append({'raw': normalized, 'truncated': truncated})
        return results
