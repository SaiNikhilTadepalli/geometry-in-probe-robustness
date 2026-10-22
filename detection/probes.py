"""Evaluate a frozen probe after inverting fitted activation maps."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from ._util import _f64
from .data import PairedActivations
from .models import LADDER, LinearMap, candidate_label, fit_map, minimal_adequate
from .stats import auroc, mcnemar_exact, paired_auroc_diff_ci

ProbeFn = Callable[[np.ndarray, np.ndarray], np.ndarray]


@dataclass
class ProbeEval:
	"""Configuration for evaluating a frozen probe.

	The probe returns one score per sorted prompt ID. Labels are binary, and the
	probe is used for inference only.
	"""
	probe_fn: ProbeFn
	labels: Dict[int, int]
	target_fpr: float = 0.05
	threshold: Optional[float] = None
	higher_is_flagged: bool = True
	probe_train_prompt_ids: Optional[Sequence[int]] = None


def _prompt_scores(pe: ProbeEval, acts: np.ndarray, groups: np.ndarray):
	ids = np.unique(groups)
	missing = [int(i) for i in ids if int(i) not in pe.labels]
	if missing:
		raise ValueError(f"no label for prompt ids {missing[:5]}")
	y = np.asarray([pe.labels[int(i)] for i in ids])
	if not np.isin(y, [0, 1]).all():
		raise ValueError("probe labels must be binary 0/1")
	scores = np.asarray(pe.probe_fn(np.asarray(acts), groups), dtype=np.float64)
	if scores.shape != ids.shape or not np.isfinite(scores).all():
		raise ValueError(f"probe_fn must return {len(ids)} finite scores in sorted prompt-ID order")
	return (scores if pe.higher_is_flagged else -scores), y, ids


def _without(data: PairedActivations, excluded: np.ndarray):
	keep = np.unique(data.groups)
	keep = keep[~np.isin(keep, excluded)]
	return data.select(keep) if keep.size else None


def _inverse(m: LinearMap, Y: np.ndarray, max_condition: float = 1e8):
	Y = _f64(Y)
	if m.W is None:
		return Y - (m.b if m.b is not None else 0), {"invertible": True, "condition_number": 1.0}
	W = _f64(m.W)
	condition = float(np.linalg.cond(W))
	if not np.isfinite(condition) or condition > max_condition:
		return None, {"invertible": False, "condition_number": condition,
		              "reason": f"condition number exceeds {max_condition:g}"}
	rhs = Y - (m.b if m.b is not None else 0)
	try:
		X = np.linalg.solve(W.T, rhs.T).T
	except np.linalg.LinAlgError:
		return None, {"invertible": False, "condition_number": condition, "reason": "singular matrix"}
	if not np.isfinite(X).all():
		return None, {"invertible": False, "condition_number": condition, "reason": "non-finite inverse output"}
	return X, {"invertible": True, "condition_number": condition}


def _metrics(scores, y, threshold):
	# Match the frozen monitor implementation and sklearn ROC threshold rule.
	# In particular, a calibrated threshold can equal 1.0 for bfloat16 probes.
	pred = np.asarray(scores) >= threshold
	correct = pred == np.asarray(y, dtype=bool)
	return {"auroc": auroc(scores, y), "accuracy": float(correct.mean()),
	        "tpr": float(pred[y == 1].mean()) if (y == 1).any() else None,
	        "fpr": float(pred[y == 0].mean()) if (y == 0).any() else None,
	        "predictions": pred.astype(int).tolist(), "correct": correct.tolist()}


def _bootstrap(scores, y, threshold, n_boot, seed, alpha=0.05):
	"""Bootstrap accuracy and AUROC while preserving both classes."""
	scores, y = np.asarray(scores), np.asarray(y)
	classes = [np.flatnonzero(y == c) for c in (0, 1)]
	if any(len(c) == 0 for c in classes) or n_boot <= 0:
		return {"accuracy_ci95": None, "auroc_ci95": None}
	rng = np.random.default_rng(seed)
	acc, aucs = [], []
	for _ in range(n_boot):
		idx = np.concatenate([rng.choice(c, len(c), replace=True) for c in classes])
		acc.append(float(np.mean((scores[idx] >= threshold) == y[idx].astype(bool))))
		aucs.append(auroc(scores[idx], y[idx]))
	q = (alpha / 2, 1 - alpha / 2)
	return {"accuracy_ci95": [float(x) for x in np.quantile(acc, q)],
			"auroc_ci95": [float(x) for x in np.quantile(aucs, q)]}


def _paired_accuracy_ci(a, b, y, threshold, n_boot, seed, alpha=0.05):
	"""Return a matched bootstrap interval for the accuracy difference."""
	y = np.asarray(y, dtype=int)
	a_ok = (np.asarray(a) >= threshold) == y.astype(bool)
	b_ok = (np.asarray(b) >= threshold) == y.astype(bool)
	delta = a_ok.astype(float) - b_ok.astype(float)
	classes = [np.flatnonzero(y == c) for c in (0, 1)]
	if n_boot <= 0 or any(len(c) == 0 for c in classes):
		return {"difference": float(delta.mean()), "ci95": None}
	rng = np.random.default_rng(seed)
	vals = []
	for _ in range(n_boot):
		idx = np.concatenate([rng.choice(c, len(c), replace=True) for c in classes])
		vals.append(float(delta[idx].mean()))
	q = (alpha / 2, 1 - alpha / 2)
	return {"difference": float(delta.mean()), "ci95": [float(x) for x in np.quantile(vals, q)]}


def _recovery(value, base, raw):
	gap = base - raw
	return float((value - raw) / gap) if np.isfinite(gap) and gap > 0.05 else None


def _probe_recovery(pe: ProbeEval, fit: PairedActivations, held: PairedActivations,
					cfg, warnings: List[str], forward_maps: Optional[Dict[str, LinearMap]] = None,
					global_perm=None) -> dict:
	if not 0 < pe.target_fpr < 1:
		raise ValueError("target_fpr must be in (0, 1)")
	if pe.threshold is not None and not np.isfinite(pe.threshold):
		raise ValueError("probe threshold must be finite")
	fit_eval, held_eval = fit, held
	if pe.probe_train_prompt_ids is None:
		warnings.append("probe_train_prompt_ids omitted; verify held-out prompts were not used to train the frozen probe")
	else:
		excluded = np.asarray(pe.probe_train_prompt_ids)
		held_eval, fit_eval = _without(held, excluded), _without(fit, excluded)
		if held_eval is None:
			raise ValueError("no held-out prompts remain after excluding probe-training prompts")
	if pe.threshold is None:
		if fit_eval is None:
			raise ValueError("no fit prompts remain for threshold calibration; pass a fixed threshold")
		s_cal, y_cal, _ = _prompt_scores(pe, fit_eval.base, fit_eval.groups)
		neg = s_cal[y_cal == 0]
		if not len(neg):
			raise ValueError("threshold calibration requires negative prompts in the fit split")
		threshold = float(np.quantile(neg, 1 - pe.target_fpr))
	else:
		threshold = float(pe.threshold if pe.higher_is_flagged else -pe.threshold)

	s_base, y, ids = _prompt_scores(pe, held_eval.base, held_eval.groups)
	s_raw, _, _ = _prompt_scores(pe, held_eval.evaded, held_eval.groups)
	warnings_local = []
	if not (np.any(y == 0) and np.any(y == 1)):
		warnings_local.append("held-out probe metrics require both positive and negative prompts; AUROC and recovery are unavailable")
	conditions = {"baseline": s_base, "raw_evaded": s_raw}
	metrics = {k: _metrics(s, y, threshold) for k, s in conditions.items()}
	metrics["baseline"].update(_bootstrap(s_base, y, threshold, cfg.n_boot, cfg.seed))
	metrics["raw_evaded"].update(_bootstrap(s_raw, y, threshold, cfg.n_boot, cfg.seed + 1))
	# Include the unchanged evaded activations as the identity condition.
	conditions["identity"] = s_raw
	recovered = {"identity": {**metrics["raw_evaded"], "available": True,
								"invertible": True, "condition_number": 1.0,
								"note": "identity recovery leaves raw evaded activations unchanged"}}
	forward_maps = forward_maps or {k: fit_map(k, fit.base, fit.evaded, cfg.ridge) for k in LADDER}
	for i, kind in enumerate(LADDER):
		Xrec, status = _inverse(forward_maps[kind], held_eval.evaded)
		if Xrec is None:
			recovered[kind] = {**status, "available": False}
			warnings_local.append(f"{kind} recovery unavailable: {status['reason']}")
			continue
		s, _, _ = _prompt_scores(pe, Xrec, held_eval.groups)
		conditions[kind] = s
		mm = _metrics(s, y, threshold)
		mm.update(_bootstrap(s, y, threshold, cfg.n_boot, cfg.seed + 10 + i))
		mm["auroc_recovery"] = _recovery(mm["auroc"], metrics["baseline"]["auroc"], metrics["raw_evaded"]["auroc"])
		mm["accuracy_change_vs_raw"] = mm["accuracy"] - metrics["raw_evaded"]["accuracy"]
		mm["accuracy_change_vs_baseline"] = mm["accuracy"] - metrics["baseline"]["accuracy"]
		mm["auroc_change_vs_raw"] = mm["auroc"] - metrics["raw_evaded"]["auroc"]
		mm["auroc_change_vs_baseline"] = mm["auroc"] - metrics["baseline"]["auroc"]
		mm["auroc_change_vs_raw_ci95"] = paired_auroc_diff_ci(
			s, s_raw, y, cfg.n_boot, cfg.seed + 50 + i)["ci95"]
		mm["accuracy_change_vs_baseline_ci95"] = _paired_accuracy_ci(s, s_base, y, threshold, cfg.n_boot, cfg.seed + 70 + i)["ci95"]
		mm["auroc_change_vs_baseline_ci95"] = paired_auroc_diff_ci(
			s, s_base, y, cfg.n_boot, cfg.seed + 80 + i)["ci95"]
		gain_ci = _paired_accuracy_ci(s, s_raw, y, threshold, cfg.n_boot, cfg.seed + 20 + i)["ci95"]
		mm["accuracy_change_vs_raw_ci95"] = gain_ci
		mm["meaningful_accuracy_gain"] = bool(gain_ci and gain_ci[0] >= cfg.min_probe_accuracy_improvement)
		mm.update(status, available=True)
		recovered[kind] = mm

	# Map each base coordinate back from its assigned evaded coordinate.
	# Probe recovery should only treat a coordinate permutation as a candidate
	# after the global permutation hypothesis passes its activation-level checks.
	if global_perm is not None and global_perm.is_bijection and global_perm.passed:
		d = held_eval.base.shape[1]
		W = np.zeros((d, d))
		W[np.arange(d), global_perm.perm] = global_perm.signs
		sp, _, _ = _prompt_scores(pe, held_eval.evaded @ W.T, held_eval.groups)
		conditions["permutation"] = sp
		mm = _metrics(sp, y, threshold)
		mm.update(_bootstrap(sp, y, threshold, cfg.n_boot, cfg.seed + 30))
		mm["auroc_recovery"] = _recovery(mm["auroc"], metrics["baseline"]["auroc"], metrics["raw_evaded"]["auroc"])
		mm["accuracy_change_vs_raw"] = mm["accuracy"] - metrics["raw_evaded"]["accuracy"]
		mm["accuracy_change_vs_baseline"] = mm["accuracy"] - metrics["baseline"]["accuracy"]
		mm["auroc_change_vs_raw"] = mm["auroc"] - metrics["raw_evaded"]["auroc"]
		mm["auroc_change_vs_baseline"] = mm["auroc"] - metrics["baseline"]["auroc"]
		mm["auroc_change_vs_raw_ci95"] = paired_auroc_diff_ci(
			sp, s_raw, y, cfg.n_boot, cfg.seed + 60)["ci95"]
		mm["accuracy_change_vs_baseline_ci95"] = _paired_accuracy_ci(sp, s_base, y, threshold, cfg.n_boot, cfg.seed + 90)["ci95"]
		mm["auroc_change_vs_baseline_ci95"] = paired_auroc_diff_ci(
			sp, s_base, y, cfg.n_boot, cfg.seed + 100)["ci95"]
		gain_ci = _paired_accuracy_ci(sp, s_raw, y, threshold, cfg.n_boot, cfg.seed + 31)["ci95"]
		mm["accuracy_change_vs_raw_ci95"] = gain_ci
		mm["meaningful_accuracy_gain"] = bool(gain_ci and gain_ci[0] >= cfg.min_probe_accuracy_improvement)
		mm.update(available=True, invertible=True, condition_number=1.0,
				 permutation_verified=bool(global_perm.passed))
		recovered["permutation"] = mm

	# Compare conditions on the same held-out prompts.
	comparisons = {}
	for left, right in (("orthogonal", "affine"), ("raw_evaded", "orthogonal"),
						 ("identity", "orthogonal"), ("orthogonal", "permutation")):
		if left not in conditions or right not in conditions:
			continue
		a_ok = (conditions[left] >= threshold) == y.astype(bool)
		b_ok = (conditions[right] >= threshold) == y.astype(bool)
		comparisons[f"{left}_vs_{right}"] = {
			"mcnemar_correctness": mcnemar_exact(a_ok.astype(int), b_ok.astype(int)),
			"accuracy_difference_ci": _paired_accuracy_ci(conditions[left], conditions[right], y, threshold,
														 cfg.n_boot, cfg.seed + 40)["ci95"],
			"auroc_difference": paired_auroc_diff_ci(
				conditions[left], conditions[right], y, cfg.n_boot, cfg.seed + 41),
		}

	# Save each prompt's score, prediction, and correctness by condition.
	per_prompt = []
	for j, pid in enumerate(ids):
		row = {"prompt_id": int(pid), "label": int(y[j]), "conditions": {}}
		for name, scores in conditions.items():
			pred = bool(scores[j] >= threshold)
			row["conditions"][name] = {"score": float(scores[j]), "prediction": int(pred),
									 "correct": pred == bool(y[j])}
		per_prompt.append(row)

	# Apply the same inversion and evaluation steps to shuffled controls.
	controls = {k: [] for k in recovered}
	for r in range(cfg.n_probe_null_fits):
		sf = fit.shuffled(cfg.seed + 5000 + r)
		for kind in LADDER:
			Xrec, _ = _inverse(fit_map(kind, sf.base, sf.evaded, cfg.ridge), held_eval.evaded)
			if Xrec is not None:
				sc, _, _ = _prompt_scores(pe, Xrec, held_eval.groups)
				controls[kind].append(_recovery(auroc(sc, y), metrics["baseline"]["auroc"], metrics["raw_evaded"]["auroc"]))
		if global_perm is not None and global_perm.is_bijection and global_perm.passed:
			from .diagnostics import global_permutation_check
			npfit = global_permutation_check(sf, held, cfg, signed=global_perm.signed)
			Wn = np.zeros((held_eval.base.shape[1], held_eval.base.shape[1]))
			Wn[np.arange(len(npfit.perm)), npfit.perm] = npfit.signs
			sc, _, _ = _prompt_scores(pe, held_eval.evaded @ Wn.T, held_eval.groups)
			controls.setdefault("permutation", []).append(
				_recovery(auroc(sc, y), metrics["baseline"]["auroc"], metrics["raw_evaded"]["auroc"]))
	for kind, vals in controls.items():
		vals = [v for v in vals if v is not None and np.isfinite(v)]
		if kind in recovered and recovered[kind].get("available"):
			recovered[kind]["shuffled_control_max_recovery"] = float(max(vals)) if vals else None
			observed = recovered[kind].get("auroc_recovery")
			p_value = float((1 + sum(v >= observed for v in vals)) / (len(vals) + 1)) if vals and observed is not None else None
			recovered[kind]["shuffled_control_p_value"] = p_value
			recovered[kind]["beats_shuffled_control"] = bool(
				p_value is not None and len(vals) >= cfg.min_null_fits and p_value <= cfg.alpha)
	if cfg.n_probe_null_fits < cfg.min_null_fits:
		warnings_local.append(f"probe control has {cfg.n_probe_null_fits} shuffled refits; need {cfg.min_null_fits} for alpha={cfg.alpha}")

	restored = [k for k, v in recovered.items() if v.get("available") and
			 v.get("auroc_recovery") is not None and v["auroc_recovery"] >= cfg.probe_recovery_threshold and
			 v.get("meaningful_accuracy_gain", False) and v.get("beats_shuffled_control") is True]
	ladder_restored = minimal_adequate([k for k in restored if k in LADDER])
	if "permutation" in restored:
		probe_candidate = "permutation" if not ladder_restored else "ambiguous:permutation|" + candidate_label(ladder_restored)
	else:
		probe_candidate = candidate_label(ladder_restored) if ladder_restored else None
	return {"threshold": threshold, "baseline": metrics["baseline"], "raw_evaded": metrics["raw_evaded"],
			"recovered": recovered, "comparisons": comparisons, "per_prompt": per_prompt,
			"shuffled_control": {k: [v for v in vals if v is not None and np.isfinite(v)] for k, vals in controls.items()},
			"probe_candidate": probe_candidate, "recovery_threshold": cfg.probe_recovery_threshold,
			"minimum_meaningful_accuracy_improvement": cfg.min_probe_accuracy_improvement,
			"n_eval_prompts": int(held_eval.n_prompts), "n_excluded_prompts": int(held.n_prompts - held_eval.n_prompts),
			"warnings": warnings_local,
			"note": "forward transformations are fitted on training prompts and inverted on held-out prompts; bootstrap resamples held-out prompts stratified by label"}
