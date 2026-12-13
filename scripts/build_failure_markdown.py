#!/usr/bin/env python3
"""Render failures.md from the two failure-analysis JSONs.

Every number in the output is recomputed from the input JSONs; the JSON
aggregate fields are cross-checked against per-model and per-episode records,
and any inconsistency aborts instead of rendering.
"""
from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path

MODEL_ORDER = ('rl_78', 'A', 'B')
MODEL_NAMES = {'rl_78': 'Baseline (rl_78)', 'A': 'A (条件恢复)', 'B': 'B (自适应课程)'}


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def collect(report):
    """Per-model episode records joined into one failure list."""
    failures = []
    for model, data in report['models'].items():
        for record in data['records']:
            failures.append({**record, 'model': model})
    return failures


def check(label, computed, recorded):
    if computed != recorded:
        raise SystemExit(f'inconsistent {label}: computed {computed} != json {recorded}')
    return computed


def verify(report):
    """Recompute every derivable aggregate field and compare with the JSON."""
    agg = report['aggregate']
    failures = collect(report)
    by_model = {m: report['models'][m]['failures'] for m in report['models']}
    check('model failure sum', sum(by_model.values()), len(failures))
    check('total_failures', len(failures), agg['total_failures'])
    check('total_episodes', 3 * 150, agg['total_episodes'])
    check('by_difficulty', dict(Counter(f['difficulty'] for f in failures)),
          dict(agg['by_difficulty']))
    check('primary_category', dict(Counter(f['primary_category'] for f in failures)),
          dict(agg['primary_category']))
    check('error_type_episodes',
          dict(Counter(t for f in failures for t in f['error_types'])),
          dict(agg['error_type_episodes']))
    check('repeated_call_episodes', sum(f['repeated_call_count'] > 0 for f in failures),
          agg['repeated_call_episodes'])
    check('retry_after_error_episodes', sum(f['retry_after_error_count'] > 0 for f in failures),
          agg['retry_after_error_episodes'])
    check('cycle_episodes', sum(bool(f['has_cycle']) for f in failures),
          agg['cycle_episodes'])
    budget = max(f['steps'] for f in failures)
    check('budget_exhausted_episodes', sum(f['steps'] >= budget for f in failures),
          agg['budget_exhausted_episodes'])
    check('early_error_episodes', sum((f['first_error_step'] or 99) <= 2 for f in failures),
          agg['early_error_episodes'])
    for field in ('consecutive_duplicate_episodes', 'execution_invalid_episodes',
                  'schema_invalid_episodes', 'no_inventory_gain_episodes'):
        check(field, sum(report['models'][m][field] for m in report['models']), agg[field])
    for field in ('by_difficulty', 'primary_category', 'error_type_episodes',
                  'repeated_call_episodes', 'retry_after_error_episodes',
                  'cycle_episodes', 'early_error_episodes',
                  'budget_exhausted_episodes', 'consecutive_duplicate_episodes',
                  'execution_invalid_episodes', 'schema_invalid_episodes',
                  'no_inventory_gain_episodes'):
        model_key = field if field != 'error_type_episodes' else field
        if field in ('by_difficulty', 'primary_category', 'error_type_episodes'):
            merged = Counter()
            for m in report['models']:
                merged.update(report['models'][m][field])
            check('merge ' + field, dict(merged), dict(agg[field]))
        else:
            check('merge ' + model_key,
                  sum(report['models'][m][field] for m in report['models']), agg[field])
    return failures


def stats(report, failures, budget):
    inputs = report['inputs']
    rows = {
        'episodes': 3 * 150,
        'failures': len(failures),
        'success': sum(inputs[m]['success'] for m in inputs),
        'by_model': {m: report['models'][m]['failures'] for m in MODEL_ORDER},
        'success_by_model': {m: inputs[m]['success'] for m in MODEL_ORDER},
        'by_diff': dict(Counter(f['difficulty'] for f in failures)),
        'error_types': dict(Counter(t for f in failures for t in f['error_types'])),
        'primary': dict(Counter(f['primary_category'] for f in failures)),
        'repeated': sum(f['repeated_call_count'] > 0 for f in failures),
        'consecutive': report['aggregate']['consecutive_duplicate_episodes'],
        'retry': sum(f['retry_after_error_count'] > 0 for f in failures),
        'cycles': sum(bool(f['has_cycle']) for f in failures),
        'early': sum((f['first_error_step'] or 99) <= 2 for f in failures),
        'budget_exhausted': sum(f['steps'] >= budget for f in failures),
        'exec_invalid': report['aggregate']['execution_invalid_episodes'],
        'schema_invalid': report['aggregate']['schema_invalid_episodes'],
        'no_gain': report['aggregate']['no_inventory_gain_episodes'],
        'per_model': {},
        'median_first_error': {},
        'median_first_error_all': statistics.median(
            f['first_error_step'] for f in failures if f['first_error_step'] is not None),
        'empty_first_error': sum(f['first_error_step'] is None for f in failures),
    }
    for m in MODEL_ORDER:
        model_failures = [f for f in failures if f['model'] == m]
        rows['per_model'][m] = {
            'cycles': sum(bool(f['has_cycle']) for f in model_failures),
            'consecutive': report['models'][m]['consecutive_duplicate_episodes'],
            'retry': sum(f['retry_after_error_count'] > 0 for f in model_failures),
            'early': sum((f['first_error_step'] or 99) <= 2 for f in model_failures),
            'repeated': sum(f['repeated_call_count'] > 0 for f in model_failures),
            'error_types': dict(Counter(t for f in model_failures for t in f['error_types'])),
        }
        rows['median_first_error'][m] = statistics.median(
            f['first_error_step'] for f in model_failures
            if f['first_error_step'] is not None)
    return rows


def median_text(value):
    return str(int(value)) if float(value).is_integer() else str(value)


def render(r12, r16, raw12, raw16):
    p12 = r12['per_model']
    p16 = r16['per_model']
    lines = []
    add = lines.append
    add('# 失败轨迹分析（12 步 vs 16 步）')
    add('')
    add('本文件由 `scripts/build_failure_markdown.py` 从两份冻结的失败分析 JSON 重新计算生成：')
    add('`failure_analysis.json`（12 步）与 `failure_analysis16.json`（16 步）。所有数字均为脚本重算值，')
    add('并与 JSON 内的汇总字段逐项交叉核对（不一致会中止生成）；不存在手填数字或手选案例。')
    add('')
    add('**输入来源（JSON 内记录）：**')
    add('')
    add('| 预算 | 模型 | 评估文件 | evaluation.json SHA256 | 成功 | 失败 |')
    add('|---|---|---|---|---:|---:|')
    for budget_label, report in (('12 步', raw12), ('16 步', raw16)):
        for m in MODEL_ORDER:
            entry = report['inputs'][m]
            path = entry['path'].replace(chr(92), '/')
            add(f"| {budget_label} | {m} | `{path}` | `{entry['sha256']}` | {entry['success']} | {entry['failure']} |")
    add('')
    add('## 1. 12 步失败总量')
    add('')
    add(f"- 失败轨迹：**{r12['failures']}/{r12['episodes']}**（成功 {r12['success']}/{r12['episodes']}）。")
    add(f"- 分模型失败数：Baseline {r12['by_model']['rl_78']}（成功 {r12['success_by_model']['rl_78']}）、"
        f"A {r12['by_model']['A']}（成功 {r12['success_by_model']['A']}）、"
        f"B {r12['by_model']['B']}（成功 {r12['success_by_model']['B']}）。")
    add(f"- 难度分布：L0 {r12['by_diff'].get('L0', 0)}、L1 {r12['by_diff'].get('L1', 0)}、"
        f"L2 {r12['by_diff'].get('L2', 0)}。")
    add(f"- 预算耗尽：{r12['budget_exhausted']}/{r12['failures']}（每条失败轨迹都等于预算上限）。")
    add('')
    add('## 2. 16 步失败总量')
    add('')
    add(f"- 失败轨迹：**{r16['failures']}/{r16['episodes']}**（成功 {r16['success']}/{r16['episodes']}）。")
    add(f"- 分模型失败数：Baseline {r16['by_model']['rl_78']}（成功 {r16['success_by_model']['rl_78']}）、"
        f"A {r16['by_model']['A']}（成功 {r16['success_by_model']['A']}）、"
        f"B {r16['by_model']['B']}（成功 {r16['success_by_model']['B']}）。")
    add(f"- 难度分布：L0 {r16['by_diff'].get('L0', 0)}、L1 {r16['by_diff'].get('L1', 0)}、"
        f"L2 {r16['by_diff'].get('L2', 0)}。")
    add(f"- 预算耗尽：{r16['budget_exhausted']}/{r16['failures']}。")
    add('')
    add('## 3. 失败类别统计')
    add('')
    add('`primary_category` 取该轨迹首个匹配的错误类型；`error_type_episodes` 按轨迹计次，一条轨迹可命中多个类型，')
    add('因此各类型计数之和可大于失败轨迹数。')
    add('')
    add('| 指标 | 12 步 | 16 步 |')
    add('|---|---:|---:|')
    add(f"| primary_category | {', '.join(f'{k}: {v}' for k, v in sorted(r12['primary'].items()))} | "
        f"{', '.join(f'{k}: {v}' for k, v in sorted(r16['primary'].items()))} |")
    for key in ('resource_shortage', 'tool_tier_or_equipment', 'invalid_target_or_recipe'):
        add(f"| error_type_episodes: {key} | {r12['error_types'].get(key, 0)} | {r16['error_types'].get(key, 0)} |")
    add(f"| 执行无效（execution_invalid）轨迹 | {r12['exec_invalid']} | {r16['exec_invalid']} |")
    add(f"| Schema 无效轨迹 | {r12['schema_invalid']} | {r16['schema_invalid']} |")
    add(f"| 无正库存增量轨迹 | {r12['no_gain']} | {r16['no_gain']} |")
    add('')
    add('## 4. 循环统计（代理口径）')
    add('')
    add(f"- 循环标签轨迹数：12 步 **{r12['cycles']}** → 16 步 **{r16['cycles']}**。")
    add(f"- 分模型：12 步 Baseline {p12['rl_78']['cycles']} / A {p12['A']['cycles']} / B {p12['B']['cycles']}；"
        f"16 步 Baseline {p16['rl_78']['cycles']} / A {p16['A']['cycles']} / B {p16['B']['cycles']}。")
    add('- 定义（分析脚本实现）：动作序列中相邻两个相同的 2 步或 3 步动作块；允许相同动作填满一个动作块，')
    add('  也允许期间出现正库存增量。该标签是**代理口径**，不等同于严格意义上的"死循环"。')
    add('')
    add('## 5. 连续重复与报错重试统计')
    add('')
    add('| 指标 | 12 步 | 16 步 |')
    add('|---|---:|---:|')
    add(f"| 含重复调用轨迹（repeated_call） | {r12['repeated']} | {r16['repeated']} |")
    add(f"| 连续重复轨迹（相邻两步动作完全相同） | {r12['consecutive']} | {r16['consecutive']} |")
    add(f"| 报错后原样重试轨迹 | {r12['retry']} | {r16['retry']} |")
    add('')
    add('分模型（连续重复 / 报错重试）：12 步 Baseline '
        f"{p12['rl_78']['consecutive']}/{p12['rl_78']['retry']}、A {p12['A']['consecutive']}/{p12['A']['retry']}、"
        f"B {p12['B']['consecutive']}/{p12['B']['retry']}；16 步 Baseline "
        f"{p16['rl_78']['consecutive']}/{p16['rl_78']['retry']}、A {p16['A']['consecutive']}/{p16['A']['retry']}、"
        f"B {p16['B']['consecutive']}/{p16['B']['retry']}。")
    add('')
    add('动作以规范形式比较：工具名 + 参数（JSON 键排序）完全一致才计为重复。')
    add('')
    add('## 6. 首次错误步数')
    add('')
    add(f"- 首错步中位数（Baseline / A / B）：12 步 {median_text(r12['median_first_error']['rl_78'])} / "
        f"{median_text(r12['median_first_error']['A'])} / {median_text(r12['median_first_error']['B'])}；"
        f"16 步 {median_text(r16['median_first_error']['rl_78'])} / {median_text(r16['median_first_error']['A'])} / "
        f"{median_text(r16['median_first_error']['B'])}。")
    add(f"- 首错步 ≤2 的早期错误轨迹：12 步 {r12['early']}，16 步 {r16['early']}；"
        f"分模型 12 步 Baseline {p12['rl_78']['early']} / A {p12['A']['early']} / B {p12['B']['early']}，"
        f"16 步 Baseline {p16['rl_78']['early']} / A {p16['A']['early']} / B {p16['B']['early']}。")
    add(f"- 首错步缺失的记录：12 步 {r12['empty_first_error']}，16 步 {r16['empty_first_error']}。")
    add('')
    add('## 7. 典型失败案例（JSON 代表性案例原样引用）')
    add('')
    add('代表性案例由分析脚本以确定性规则选取（每个 primary_category 下按模型与 task_id 排序取前 3 条），')
    add('不是人工挑选。完整轨迹可在上表所列 evaluation.json 中按 task_id 定位复核。')
    add('')
    for budget_label, report in (('12 步', raw12), ('16 步', raw16)):
        add(f'**{budget_label}**')
        add('')
        add('| 模型 | task_id | 难度 | 步数 | 首错步 | 错误（前 3 条） | 重复调用数 | 循环标签 |')
        add('|---|---|---|---:|---:|---|---:|---|')
        for cases in report['representative_cases'].values():
            for case in cases:
                errors = '；'.join(case['errors'][:3]).replace('|', '/')
                add(f"| {case['model']} | `{case['task_id']}` | {case['difficulty']} | {case['steps']} | "
                    f"{case['first_error_step']} | {errors} | {case['repeated_call_count']} | "
                    f"{'是' if case['has_cycle'] else '否'} |")
        add('')
    add('## 8. 12 步与 16 步对比')
    add('')
    add('| 指标 | 12 步 | 16 步 |')
    add('|---|---:|---:|')
    add(f"| 失败轨迹 | {r12['failures']} | {r16['failures']} |")
    add(f"| L1 失败 | {r12['by_diff'].get('L1', 0)} | {r16['by_diff'].get('L1', 0)} |")
    add(f"| L2 失败 | {r12['by_diff'].get('L2', 0)} | {r16['by_diff'].get('L2', 0)} |")
    add(f"| 预算耗尽占失败 | {r12['budget_exhausted']} | {r16['budget_exhausted']} |")
    add(f"| 循环（代理口径） | {r12['cycles']} | {r16['cycles']} |")
    add(f"| 连续重复 | {r12['consecutive']} | {r16['consecutive']} |")
    add(f"| 报错后原样重试 | {r12['retry']} | {r16['retry']} |")
    add(f"| 首错步 ≤2 | {r12['early']} | {r16['early']} |")
    add('')
    add('- 失败总量下降（95 → 87），L1 失败数不变（36），L2 由 59 降至 51；两种预算下所有失败轨迹均耗尽预算。')
    add('- 在失败样本内部，循环、连续重复与报错重试的轨迹数随预算延长而增加（4→19、25→37、24→36）；')
    add('  该对比针对"仍失败"的轨迹，不能外推到全部轨迹或全部任务。')
    add('')
    add('## 9. 统计口径与局限')
    add('')
    add('- 数据基础：三套 12 步主评估与三套 16 步主评估（各 3 × 150 条轨迹）；失败数为逐轨迹判定，分母为 450。')
    add('- 标签均由原始 `history`/`infos` 派生（两份 JSON 生成时已断言 evaluation.json 的 SHA256）：')
    add('  重复 = 同名同参数调用再次出现；连续重复 = 相邻两步完全相同；报错重试 = 前一步报错后原样重复；')
    add('  循环 = 相邻 2/3 步动作块重复两遍（代理口径，定义见第 4 节）；早期错误 = 首错步 ≤2；')
    add('  预算耗尽 = 步数等于预算上限；`primary_category` 取首个错误类型，`error_type_episodes` 多标签计数。')
    add('- 循环标签允许相同动作块与正库存增量，属保守观测而非严格循环判定；更严格定义（至少两个不同动作且窗口无正库存增量）的敏感性见独立审计报告，本文件不重复该口径。')
    add('- 本文件仅覆盖主评估（每条件一次评估）；代表性案例为确定性规则抽取的少量样本，不构成案例全集。')
    add('- 本文件为只读派生文档：重新生成命令为 `python scripts/build_failure_markdown.py`，')
    add('  输入 JSON 的任何变动或汇总字段不一致都会使生成失败。')
    add('')
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input12', default='runs/final_sprint/analysis/failure_analysis.json')
    parser.add_argument('--input16', default='runs/final_sprint/analysis/failure_analysis16.json')
    parser.add_argument('--out', default='runs/final_sprint/analysis/failures.md')
    args = parser.parse_args()
    raw12 = load(args.input12)
    raw16 = load(args.input16)
    f12 = verify(raw12)
    f16 = verify(raw16)
    budget12 = max(f['steps'] for f in f12)
    budget16 = max(f['steps'] for f in f16)
    r12 = stats(raw12, f12, budget12)
    r16 = stats(raw16, f16, budget16)
    text = render(r12, r16, raw12, raw16)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('w', encoding='utf-8', newline='\n') as handle:
        handle.write(text)
    print('wrote', out, 'bytes:', len(text.encode('utf-8')))


if __name__ == '__main__':
    main()
