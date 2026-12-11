"""CPU-only interactive rules. No reference action is consulted by step()."""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path

from dataset.world_model import SimulationError, ToolProvenance, execute, is_complete

TOOLS = {
    'collect_resource': ({'resource': str, 'count': int}, {'tool': str}),
    'retrieve_items': ({'container': str, 'item': str, 'count': int}, {}),
    'craft_item': ({'item': str, 'count': int}, {}),
    'smelt_item': ({'input': str, 'count': int}, {'fuel': str}),
    'equip_item': ({'item': str}, {'slot': str}),
}
STATE_FIELDS = ('inventory', 'position', 'resources', 'containers', 'known_targets',
                'capabilities', 'equipment', 'boundary', 'progress')


def compact(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'))


def parse_call(raw):
    """Strict JSON and bounded interface validation; no best-effort repairs."""
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f'Duplicate JSON key: {key}')
            result[key] = value
        return result
    call = json.loads(raw, object_pairs_hook=unique,
                      parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
    if not isinstance(call, dict) or set(call) != {'name', 'arguments'}:
        raise ValueError('Return exactly name and arguments')
    name, args = call['name'], call['arguments']
    if not isinstance(name, str) or name not in TOOLS or not isinstance(args, dict):
        raise ValueError('Unsupported tool or invalid arguments object')
    required, optional = TOOLS[name]
    if not required.keys() <= args.keys() or args.keys() - (required.keys() | optional.keys()):
        raise ValueError('Missing or unknown arguments')
    for key, value in args.items():
        expected = required.get(key, optional.get(key))
        if type(value) is not expected:
            raise ValueError(f'Invalid type for {key}')
        if expected is str and (not value or len(value) > 80):
            raise ValueError(f'Invalid value for {key}')
    if 'count' in args and not 1 <= args['count'] <= 64:
        raise ValueError('count must be between 1 and 64')
    if name == 'equip_item' and args.get('slot', 'hand') != 'hand':
        raise ValueError('Only hand equipment is supported')
    return call


def load_scenarios(path, split):
    if split not in {'train', 'valid', 'test'}:
        raise ValueError('split must be train, valid or test')
    tasks = json.loads(Path(path).read_text())
    # Strip reference calls/deltas before the trainer receives any scene.
    return [{key: copy.deepcopy(task[key]) for key in
             ('task_id', 'scenario_group', 'split', 'goal', 'initial_state', 'instruction',
              'language_variants', 'metadata')}
            for task in tasks if task['split'] == split]


class ToolEnvironment:
    def __init__(self, catalog, max_steps=12, rewards=None):
        if max_steps < 1:
            raise ValueError('max_steps must be positive')
        self.catalog, self.max_steps = catalog, max_steps
        self.rewards = {'success': 1.0, 'step_cost': 0.01, 'invalid_cost': 0.05,
                        'repeat_failure_cost': 0.05, **(rewards or {})}
        self.done = True

    def reset(self, scenario, instruction=None):
        self.goal = copy.deepcopy(scenario['goal'])  # evaluator only
        self.initial = copy.deepcopy(scenario['initial_state'])
        self.state = copy.deepcopy(self.initial)
        self.provenance = ToolProvenance.from_state(self.initial)
        self.instruction = instruction or scenario['instruction']
        self.history, self.failed_calls = [], set()
        self.total_reward, self.success, self.done = 0.0, False, False
        if is_complete(self.goal, self.initial, self.state, provenance=self.provenance):
            raise ValueError('Scene is already complete before any action')
        return self.observe()

    def observe(self):
        return {'instruction': self.instruction,
                'state': {k: copy.deepcopy(self.state[k]) for k in STATE_FIELDS if k in self.state},
                'history': copy.deepcopy(self.history), 'recipe_knowledge': copy.deepcopy(self.catalog)}

    def _capacity(self, state):
        slots = sum(n if item.endswith(('_pickaxe', '_axe', '_shovel', '_hoe'))
                    else math.ceil(n / 64) for item, n in state['inventory'].items())
        if slots > 36:
            raise SimulationError('Inventory capacity exceeded')

    def step(self, raw, truncated=False):
        if self.done:
            raise RuntimeError('Call reset before stepping a finished episode')
        reward = -self.rewards['step_cost']
        call, events, error, schema_valid = None, [], None, False
        key = raw.strip()
        before = self.state
        try:
            if truncated:
                raise ValueError('Output hit the generation limit without ending')
            call = parse_call(raw)
            schema_valid, key = True, compact(call)
            after, executed_events = execute(before, call, self.catalog, provenance=self.provenance)
            self._capacity(after)
        except (ValueError, KeyError, TypeError, OverflowError) as exc:
            error = str(exc)[:240]
            reward -= self.rewards['invalid_cost']
            if key in self.failed_calls:
                reward -= self.rewards['repeat_failure_cost']
            self.failed_calls.add(key)
        else:
            self.provenance.record_success(before, after, executed_events)
            self.state, events = after, executed_events
        self.success = is_complete(self.goal, self.initial, self.state, provenance=self.provenance)
        if self.success:
            reward += self.rewards['success']
        entry = {'tool_call': call, 'status': 'error' if error else 'success', 'events': events}
        if error:
            entry['error'] = error
            entry['raw_output'] = raw[:512]
        changes = {k: self.state['inventory'].get(k, 0) - before['inventory'].get(k, 0)
                   for k in self.state['inventory'].keys() | before['inventory'].keys()}
        entry['inventory_delta'] = {k: v for k, v in changes.items() if v}
        self.history.append(entry)
        self.done = self.success or len(self.history) >= self.max_steps
        self.total_reward += reward
        return self.observe(), reward, self.done, {
            'success': self.success, 'schema_valid': schema_valid, 'execution_valid': not bool(error),
            'error': error, 'reason': 'success' if self.success else 'budget' if self.done else 'continue'}


def system_prompt():
    public_tools = {name: {'required': {k: v.__name__ for k, v in required.items()},
                          'optional': {k: v.__name__ for k, v in optional.items()}}
                    for name, (required, optional) in TOOLS.items()}
    descriptions = {
        'collect_resource': '从state.resources对应资源采集count个并放入背包。',
        'retrieve_items': '从state.containers指定箱子取出item物品count个。',
        'craft_item': '按craft_recipes消耗背包材料，制作至少count个item。',
        'smelt_item': '按smelt_recipes熔炼count个input并消耗fuel，得到其output。',
        'equip_item': '把背包里的item装备到hand。',
    }
    for name in public_tools:
        public_tools[name]['description'] = descriptions[name]
    names = {'oak_log': '橡木原木', 'oak_planks': '橡木木板', 'stick': '木棍', 'coal': '煤',
             'cobblestone': '圆石', 'raw_iron': '粗铁', 'iron_ingot': '铁锭',
             'crafting_table': '工作台', 'furnace': '熔炉', 'torch': '火把',
             'wooden_pickaxe': '木镐', 'stone_pickaxe': '石镐', 'iron_pickaxe': '铁镐',
             'wooden_axe': '木斧', 'stone_axe': '石斧', 'iron_axe': '铁斧',
             'wooden_shovel': '木锹', 'stone_shovel': '石锹', 'iron_shovel': '铁锹',
             'iron_hoe': '铁锄', 'raw_beef': '生牛肉', 'cooked_beef': '熟牛肉'}
    return ('你是Minecraft任务助手。根据中文目标、当前状态、历史和配方选择下一步。'
            '只输出一个JSON对象，格式为{"name":"工具名","arguments":{参数}}，不要解释或代码块。'
            'name必须是下面列出的五个工具名之一，不能把物品名当成工具名。'
            'resource和item使用状态或配方里的英文ID；共享物品名称：' + compact(names) + '。'
            'count表示希望新获得/制作的数量，制作允许按配方批量多产出，count范围1到64。'
            'smelt_item的count表示输入数量；燃料消耗按提供的配方计算。'
            '普通采集内部自动移动并选择工具；显式tool要求先装备该工具。'
            '所有箱子内容均为本场景已知观测。设施由capabilities给出。'
            '只支持手持装备，不支持额外搜索、战斗和建造。失败后根据原因调整操作。'
            '工具接口：' + compact(public_tools))


def messages(observation, ablation='none'):
    data = copy.deepcopy(observation)
    if ablation == 'no_history':
        data['history'] = []
    elif ablation == 'no_state':
        data['state'] = {}
    elif ablation != 'none':
        raise ValueError('Unknown ablation')
    # Put the player's actual instruction last, after the shared knowledge and
    # observations, so recipe examples cannot displace it through recency.
    ordered = {k: data[k] for k in ('recipe_knowledge', 'state', 'history', 'instruction')}
    return [{'role': 'system', 'content': system_prompt()},
            {'role': 'user', 'content': json.dumps(ordered, ensure_ascii=False, separators=(',', ':'))}]
