#!/usr/bin/env python3
"""Summarize HR evaluation episode NPZ files without loading pickle objects.

Run with no arguments to scan this script's directory. --csv and --json write
optional reports. Aggregate rates use complete episodes with that field present;
each rate reports its denominator. The reset sample is excluded from step means.
The value 99 means no measured TTC / nearby vehicle and is excluded from minima
and observed-distance means. A collision rate counts episodes, not events.
Detailed done_info is intentionally omitted: it is pickled and HR's multi-env
collector can associate it with the wrong episode.
"""
import argparse
import csv
import json
from pathlib import Path
import sys
from zipfile import BadZipFile

import numpy as np


def episode(path):
    with np.load(path, allow_pickle=False) as data:
        if 'reward' not in data:
            raise ValueError('missing reward')
        reward = np.asarray(data['reward'])
        if reward.ndim != 1 or len(reward) < 2 or not np.isfinite(reward).all():
            raise ValueError('reward must contain a finite initial sample and at least one step')
        n = len(reward)

        def vector(name):
            if name not in data:
                return None
            arr = np.asarray(data[name])
            if arr.shape != (n,) or arr.dtype.kind not in 'biuf' or not np.isfinite(arr).all():
                raise ValueError(f'{name} must be a finite numeric vector of length {n}')
            return arr

        first, last = vector('is_first'), vector('is_last')
        complete = bool(first is not None and last is not None and first[0] and last[-1]
                        and np.count_nonzero(first) == 1 and np.count_nonzero(last) == 1)
        success, collision, terminal = vector('success'), vector('collision'), vector('is_terminal')
        row = {'file': path.name, 'complete': complete, 'steps': n - 1,
               'return': float(reward.sum()),
               'success': int(bool(success[-1])) if success is not None else None,
               'collision': int(np.any(collision[1:] > 0)) if collision is not None else None,
               'terminal': int(bool(terminal[-1])) if complete and terminal is not None else None}
        for name in ('actor_count_15m', 'interaction_flag'):
            arr = vector(name)
            row[name + '_mean'] = float(arr[1:].mean()) if arr is not None else None
        distance = vector('nearest_vehicle_distance')
        observed = distance[1:][distance[1:] < 99] if distance is not None else np.array([])
        row['nearest_vehicle_distance_observed_mean'] = float(observed.mean()) if len(observed) else None
        ttc = vector('min_ttc')
        valid_ttc = ttc[1:][ttc[1:] < 99] if ttc is not None else np.array([])
        row['min_ttc_seconds'] = float(valid_ttc.min()) if len(valid_ttc) else None
        return row


def summary(rows):
    complete = [r for r in rows if r['complete']]
    out = {'files_read': len(rows), 'complete_episodes': len(complete),
           'incomplete_episodes': len(rows) - len(complete)}
    for key in ('steps', 'return'):
        values = [r[key] for r in complete]
        for stat, function in (('std', np.std), ('min', np.min), ('max', np.max)):
            out[key + '_' + stat] = float(function(values)) if values else None
    for key, label in (('steps', 'steps_mean'), ('return', 'return_mean'),
                       ('success', 'success_rate'), ('collision', 'collision_episode_rate'),
                       ('terminal', 'terminal_episode_rate'),
                       ('actor_count_15m_mean', 'actor_count_15m_episode_mean'),
                       ('nearest_vehicle_distance_observed_mean', 'nearest_vehicle_distance_observed_episode_mean'),
                       ('interaction_flag_mean', 'interaction_step_fraction_episode_mean')):
        values = [r[key] for r in complete if r[key] is not None]
        out[label] = float(np.mean(values)) if values else None
        out[label + '_denominator'] = len(values)
        if key in ('success', 'collision', 'terminal'):
            out[label + '_count'] = int(sum(values))
    out['min_ttc_seconds'] = min((r['min_ttc_seconds'] for r in complete
                                  if r['min_ttc_seconds'] is not None), default=None)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', nargs='?', type=Path, default='/home/syk/workspace/HR/outputs/HR/eval_eps')
    parser.add_argument('--csv', type=Path, help='write aggregate statistics as one CSV row')
    parser.add_argument('--json', type=Path, help='write aggregate statistics as JSON')
    args = parser.parse_args()
    if not args.directory.is_dir():
        parser.error(f'not a directory: {args.directory}')
    paths = sorted(args.directory.glob('*.npz'))
    if not paths:
        parser.error(f'no .npz files in {args.directory}')
    rows, errors = [], []
    for path in paths:
        try:
            rows.append(episode(path))
        except (OSError, ValueError, KeyError, EOFError, BadZipFile) as exc:
            errors.append({'file': path.name, 'error': str(exc)})
    report = summary(rows)
    report['files_failed'] = len(errors)
    for error in errors:
        print(f"Cannot read {error['file']}: {error['error']}", file=sys.stderr)
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    if args.csv:
        with args.csv.open('w', newline='', encoding='utf-8-sig') as file:
            writer = csv.DictWriter(file, fieldnames=report.keys())
            writer.writeheader()
            writer.writerow(report)
    if args.json:
        args.json.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    return 1 if errors else 0


if __name__ == '__main__':
    sys.exit(main())
