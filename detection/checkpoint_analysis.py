"""Summarize checkpoint stability from saved training telemetry."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np


def load_telemetry(path: str | Path) -> list[dict]:
	path = Path(path)
	if path.suffix.lower() == '.jsonl':
		rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
	elif path.suffix.lower() == '.json':
		obj = json.loads(path.read_text(encoding='utf-8'))
		rows = obj if isinstance(obj, list) else obj.get('records')
	elif path.suffix.lower() == '.csv':
		with path.open(newline='', encoding='utf-8') as f:
			rows = list(csv.DictReader(f))
	else:
		raise ValueError('telemetry must be JSON, JSONL, or CSV')
	if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
		raise ValueError('telemetry must contain a list of metric records')
	return rows


def checkpoint_stability(records: Sequence[dict], tolerances: Mapping[str, float], *,
						 window: int = 5, step_key: str = 'step') -> dict:
	"""Find the first window where all selected metrics stay within tolerance.

	Tolerances are absolute. A stable window indicates flat selected metrics but
	does not prove convergence.
	"""
	if window < 2 or not tolerances:
		raise ValueError('window must be >=2 and tolerances must name at least one metric')
	try:
		tolerances = {str(k): float(v) for k, v in tolerances.items()}
	except (TypeError, ValueError) as exc:
		raise ValueError('metric tolerances must be numeric') from exc
	if any(not np.isfinite(v) or v < 0 for v in tolerances.values()):
		raise ValueError('all metric tolerances must be finite and nonnegative')
	try:
		rows = sorted(records, key=lambda r: float(r[step_key]))
		steps = [float(r[step_key]) for r in rows]
	except (KeyError, TypeError, ValueError) as exc:
		raise ValueError(f'each record must contain numeric step field {step_key!r}') from exc
	if not np.isfinite(steps).all():
		raise ValueError('checkpoint steps must be finite')
	if len(set(steps)) != len(steps):
		raise ValueError(f'{step_key} values must be unique')
	for metric in tolerances:
		if any(metric not in row for row in rows):
			raise ValueError(f'telemetry is missing selected metric {metric!r}')
		try:
			values = np.asarray([float(row[metric]) for row in rows])
		except (TypeError, ValueError) as exc:
			raise ValueError(f'metric {metric!r} must be numeric') from exc
		if not np.isfinite(values).all():
			raise ValueError(f'metric {metric!r} contains non-finite values')
	if len(rows) < window:
		return {'stable': False, 'stable_start_step': None, 'window': window,
				'n_checkpoints': len(rows), 'metric_tolerances': dict(tolerances), 'windows': []}
	windows = []
	stable_start = None
	for start in range(len(rows) - window + 1):
		metric_ranges = {m: float(np.ptp([float(r[m]) for r in rows[start:start + window]]))
						 for m in tolerances}
		ok = all(metric_ranges[m] <= tolerances[m] for m in tolerances)
		windows.append({'start_step': steps[start], 'end_step': steps[start + window - 1],
						'ranges': metric_ranges, 'stable': bool(ok)})
		if ok and stable_start is None:
			stable_start = start
	return {'stable': stable_start is not None,
			'stable_start_step': steps[stable_start] if stable_start is not None else None,
			'window': window, 'n_checkpoints': len(rows), 'metric_tolerances': dict(tolerances),
			'windows': windows,
			'note': 'Flat selected telemetry is evidence of stability, not proof that all training behavior converged.'}


def compare_seed_stability(records: Sequence[dict], tolerances: Mapping[str, float], *,
						  window: int = 5, seed_key: str = 'seed', step_key: str = 'step') -> dict:
	seeds = {}
	for seed in sorted({row.get(seed_key) for row in records}, key=str):
		if seed is None:
			raise ValueError(f'telemetry is missing seed field {seed_key!r}')
		seed_rows = [row for row in records if row.get(seed_key) == seed]
		seeds[str(seed)] = checkpoint_stability(seed_rows, tolerances, window=window, step_key=step_key)
	starts = [r['stable_start_step'] for r in seeds.values() if r['stable_start_step'] is not None]
	return {'seeds': seeds, 'n_seeds': len(seeds), 'n_stable_seeds': len(starts),
			'stable_start_step_range': [min(starts), max(starts)] if starts else None,
			'note': 'Compare runs with matched training settings and prompt sets.'}
