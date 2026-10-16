"""Validate the fitted transformation families on synthetic data."""
from __future__ import annotations

import numpy as np

from .models import fit_map, evaluate_map


def validate_known_transforms(activations, cfg=None, noise_rel: float = 0.01,
							 target_drift: float = 0.3, seed: int = 0) -> dict:
	"""Fit known maps using the input feature dimension and activation scale.

	The synthetic design uses at most 32 features and enough rows to fit each map.
	``activations`` provides the feature dimension and scale; its prompt pairing is
	not used.
	"""
	X0 = np.asarray(activations, dtype=np.float64)
	if X0.ndim != 2 or min(X0.shape) < 1 or not np.isfinite(X0).all():
		raise ValueError('activations must be a finite, non-empty [n, d] matrix')
	if noise_rel < 0 or target_drift <= 0:
		raise ValueError('noise_rel must be nonnegative and target_drift must be positive')
	if not np.isfinite(noise_rel) or not np.isfinite(target_drift):
		raise ValueError('noise_rel and target_drift must be finite')
	if cfg is not None:
		seed = int(cfg.seed)
	# Limit the feature dimension to keep the check practical.
	d = min(X0.shape[1], 32)
	n = max(256, 8 * d)
	rng = np.random.default_rng(seed)
	scale = float(np.sqrt(np.mean(X0[:, :d] ** 2)))
	if not np.isfinite(scale) or scale <= 0:
		scale = 1.0
	X = rng.normal(size=(n, d)) * scale
	Q, _ = np.linalg.qr(rng.normal(size=(d, d)))
	# Use a full-rank stretch with a known inverse.
	A = np.eye(d) + np.diag(np.linspace(0.15, 0.45, d))
	b = np.full(d, target_drift * scale / np.sqrt(d))
	P = np.eye(d)[rng.permutation(d)]
	truths = {
		'identity': (X.copy(), 'translation'),
		'translation': (X + b, 'translation'),
		'orthogonal': (X @ Q, 'orthogonal'),
		'rigid': (X @ Q + b, 'rigid'),
		'affine': (X @ A + b, 'affine'),
		'permutation': (X @ P, 'orthogonal'),
	}
	results = {}
	threshold = max(noise_rel, 1e-8)
	for name, (Y, kind) in truths.items():
		cut = int(0.7 * n)
		fit = fit_map(kind, X[:cut], Y[:cut], ridge=0.0)
		metrics = evaluate_map(fit, X[cut:], Y[cut:])
		error = float(np.linalg.norm(fit.apply(X[cut:]) - Y[cut:]) /
					  max(np.linalg.norm(Y[cut:]), 1e-12))
		results[name] = {'fit_family': kind, 'relative_error': error,
						 'passed': bool(np.isfinite(error) and error <= threshold),
						 'metrics': metrics}
	return {'passed': all(v['passed'] for v in results.values()), 'feature_dimension_tested': d,
			'n_samples': n, 'relative_error_tolerance': threshold,
			'cases': results,
			'note': 'Synthetic algorithm checks only; does not validate experimental pairing, thresholds, or probe recovery.'}


def format_validation(result: dict) -> str:
	lines = [f"synthetic validation: {'PASS' if result['passed'] else 'FAIL'} "
			 f"(d={result['feature_dimension_tested']}, n={result['n_samples']})"]
	for name, row in result['cases'].items():
		lines.append(f"  {name:12s} rel_error={row['relative_error']:.3g} "
					 f"passed={row['passed']}")
	lines.append(result['note'])
	return '\n'.join(lines)
