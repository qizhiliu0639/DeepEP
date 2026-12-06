#!/usr/bin/env python3
"""Summarize validated EP16SM1 captures without importing Torch or device code."""
import argparse
from collections import Counter
import csv
import importlib.util
import json
from pathlib import Path
import re

PARSER_PATH = Path(__file__).resolve().parents[2] / 'deep_ep/utils/ep16_smooth_profile_parse.py'
_spec = importlib.util.spec_from_file_location('ep16_smooth_summary_parser', PARSER_PATH)
parser = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(parser)

NOTES = [
    'Observed captures only; no assumption that all 16 ranks or requested iterations are present.',
    'All durations are within-core differences. No comparison of absolute clocks across cores/ranks.',
    'Microseconds use each capture frequency assumption, not clock calibration or aligned kernel latency.',
    'Accumulated/nested spans can overlap; do not sum them into a critical path or interpret issue time as DMA busy time.',
    'SourceReuseTicks covers all sender Acquire calls, including source, relay and drain, and includes empty checks.',
    'ReceiverReuseTicks likewise includes empty Acquire checks and final drain.',
    'Byte counters exclude route/count/flag-poll/epoch/profile traffic.',
]


def distribution(values):
    values = [v for v in values if v is not None]
    return dict(observations=len(values), mean=sum(values)/len(values) if values else None,
                max=max(values) if values else None)


def summarize(root, output_dir):
    root, output_dir = Path(root), Path(output_dir)
    if not root.is_dir():
        raise ValueError(f'Capture root is not a directory: {root}')
    captures, identities, rows = [], set(), []
    bs = None
    run_identity = None
    for path in sorted(root.rglob('*.json')):
        if path.name == 'raw.json' or path.name.endswith('.raw.json'):
            continue
        saved = json.loads(path.read_text())
        if not isinstance(saved, dict) or saved.get('format') != parser.FORMAT:
            continue
        if 'raw' not in saved or not ('records' in saved or isinstance(saved.get('report'), dict)):
            raise ValueError(f'{path}: matching-format sample lacks raw/report')
        if 'frequency_hz' not in saved:
            raise ValueError(f'{path}: missing capture frequency assumption')
        report = parser.parse_records(saved['raw'], saved.get('operation', 'dispatch'), saved['frequency_hz'])
        meta = saved.get('metadata', {})
        match = re.fullmatch(r'sample_(\d+)\.json', path.name)
        sample = meta.get('iteration', int(match[1]) if match else None)
        if type(sample) is not int or sample < 0:
            raise ValueError(f'{path}: missing/invalid sample iteration identity')
        if match and sample != int(match[1]):
            raise ValueError(f'{path}: filename/metadata sample identity differs')
        rank = report['rank']
        if 'rank' in meta and (type(meta['rank']) is not int or meta['rank'] != rank):
            raise ValueError(f'{path}: metadata/raw rank identity differs')
        key = (rank, sample)
        if key in identities:
            raise ValueError(f'{path}: duplicate rank/sample {key}')
        identities.add(key)
        if bs is not None and bs != report['bs']:
            raise ValueError(f'{path}: mixed BS captures')
        bs = report['bs']
        run = (meta.get('run_id'), meta.get('case_id'), meta.get('route'))
        if run_identity is not None and run != run_identity:
            raise ValueError(f'{path}: mixed run/case/route captures')
        run_identity = run
        captures.append(dict(rank=rank, sample=sample, file=str(path.relative_to(root)),
                             frequency_hz=saved['frequency_hz'], longest_local_core=report['longest_local_core']))
        for record in report['records']:
            row = dict(rank=rank, sample=sample, core=record['core'], role=record['role'], frequency_hz=saved['frequency_hz'])
            row.update({f'{name}_ticks': value for name, value in record['durations_ticks'].items()})
            row.update({f'{name}_us': value for name, value in record['durations_us'].items()})
            row.update(record['stats'])
            rows.append(row)
    if not captures:
        raise ValueError('No EP16SM1 report samples found')
    duration_keys = [key for key in rows[0] if key.endswith(('_ticks', '_us'))]
    roles = {}
    for role in parser.ROLES:
        group = [row for row in rows if row['role'] == role]
        counters = {key: sum(row[key] for row in group) for key in parser.STATS}
        count = counters['OutputRows']
        ratios = {f'{name}_per_output_row': counters[name]/count if count else None
                  for name in ('QuantTicks', 'ProbeTicks', 'PrepareTicks', 'ReceiverLoadTicks', 'OutputIssueTicks', 'ProbeCalls', 'ProbeTasks')}
        roles[role] = dict(core_observations=len(group),
                          spans={key: distribution([row[key] for row in group]) for key in duration_keys},
                          accumulated_ticks={key: distribution([row[key] for row in group]) for key in parser.STATS if key.endswith('Ticks')},
                          counters_total=counters, ratios=ratios)
    ranks = sorted({capture['rank'] for capture in captures})
    samples = sorted({capture['sample'] for capture in captures})
    longest = Counter(capture['longest_local_core'] for capture in captures)
    summary = dict(format='ep16-smooth-profile-summary-v1', bs=bs, capture_count=len(captures), core_observations=len(rows),
                   observed_ranks=ranks, observed_rank_count=len(ranks), observed_samples=samples,
                   observed_sample_count=len(samples), missing_ranks=sorted(set(range(16))-set(ranks)),
                   samples_per_rank={str(rank): sorted(c['sample'] for c in captures if c['rank']==rank) for rank in ranks},
                   captures=captures, roles=roles, longest_local_core_distribution={str(k): v for k,v in sorted(longest.items())}, notes=NOTES)
    output_dir.mkdir(parents=True, exist_ok=False)
    with (output_dir/'cores.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)
    (output_dir/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    lines = [f'# Compact Smooth BS{bs} stage profile', '',
             f'Observed {len(captures)} captures / {len(rows)} core records; ranks {ranks}; samples {samples}.', '',
             '| Role | Core records | Mean local duration (us) | Max local duration (us) | Output rows |',
             '|---|---:|---:|---:|---:|']
    for role, data in roles.items():
        duration = data['spans']['local_duration_us']
        fmt = lambda value: 'unavailable' if value is None else f'{value:.3f}'
        lines.append(f"| {role} | {data['core_observations']} | {fmt(duration['mean'])} | {fmt(duration['max'])} | {data['counters_total']['OutputRows']} |")
    lines += ['', *['- '+note for note in NOTES]]
    (output_dir/'summary.md').write_text('\n'.join(lines)+'\n')
    return summary


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root', required=True, type=Path)
    cli.add_argument('--output-dir', required=True, type=Path)
    args = cli.parse_args()
    summarize(args.root, args.output_dir)


if __name__ == '__main__':
    main()
