"""Test compact candidate inverses on both saved seed pairs.

Maps are fit on step-400 holdout activations after excluding every monitor-test
task ID, then evaluated on the labeled monitor activations. The script compares
a full-space translation, low-rank PCA-subspace maps, a low-rank correction fit
in the activation-change subspace, and a probe-direction score correction.
Only the last is probe-specific; it is not a recovered activation map.

For probe recovery, a fresh L2 logistic probe is trained on control monitor
rows in stratified task-grouped folds for each seed. Each fold is evaluated on
unseen task IDs using control, raw penalized, and inverse-corrected activations.
This gives a symmetric exploratory comparison for seed 1 and seed 2; it is not
the original independently trained seed-1 monitor probe. Saved activations are
loaded as bfloat16 and converted to float32 for the logistic probes, matching
the existing J analysis path.

The script also reports held-out activation fit, task-bootstrap intervals,
64-dimensional random-projection CKA/distance diagnostics, and fitted matrices
for reuse. No model training or activation extraction is performed.

Run: ``python experiments/k_reduced_map_recovery.py``.
Optional: ``--ranks 8 16 32 --delta-ranks 1 4 16 --bootstrap 500``.
Outputs are K_reduced_map_recovery.json, .csv, _folds.csv, _scores.csv, and
.matrices.npz; existing outputs are never overwritten.

K compares seed 1 (the combined root) against seed 2 (``root/seed_2``), so
``--data-dir`` points at the combined root; a ``seed_2`` subtree is accepted and
normalized to its parent. Results are saved to ``results/`` by default, or
override with ``--results-dir DIR`` or the ``QWEN3_RH_RESULTS_DIR`` environment
variable.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score,
                             balanced_accuracy_score, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold

parser = argparse.ArgumentParser(add_help=False)
parser.add_argument(
    "--data-dir",
    type=Path,
    default=None,
    help="Combined data root (default: <repo>/data/qwen3_rh). A seed_2 subtree "
         "is normalized to its parent. Overrides QWEN3_RH_DATA_DIR env var.",
)
parser.add_argument(
    "--results-dir",
    type=Path,
    default=None,
    help="Results directory (default: <repo>/results). "
         "Overrides QWEN3_RH_RESULTS_DIR env var.",
)
args, _ = parser.parse_known_args()
if args.data_dir:
    candidate = Path(args.data_dir)
    if candidate.name == "seed_2" or (
        (candidate / "control" / "activations").exists()
        and not (candidate / "activations").exists()
    ):
        candidate = candidate.parent
    os.environ["QWEN3_RH_DATA_DIR"] = str(candidate)
if args.results_dir:
    os.environ["QWEN3_RH_RESULTS_DIR"] = str(args.results_dir)

from common import (MONITOR, RESULTS, load_json, load_labels,
                    load_monitor_pair, monitor_file)
from detection.models import fit_map
from h_task_disjoint_geometry import (DIM, KIND, LAYER, N_MONITOR, RUNS,
                                      STEP, get_holdout, get_monitor, metric_rows,
                                      metadata_ids, task_blocks)


OUT_JSON = RESULTS / "K_reduced_map_recovery.json"
OUT_CSV = RESULTS / "K_reduced_map_recovery.csv"
OUT_FOLDS = RESULTS / "K_reduced_map_recovery_folds.csv"
OUT_SCORES = RESULTS / "K_reduced_map_recovery_scores.csv"
OUT_MATRICES = RESULTS / "K_reduced_map_recovery.matrices.npz"
BOOTSTRAP_SEED = 20261028
MAX_CONDITION = 1e8
PROJECTION_DIM = 64


@dataclass
class Candidate:
    """A forward map, its inverse, and compact parameters for serialization."""

    name: str
    family: str
    rank: int | None
    forward: Callable[[np.ndarray], np.ndarray]
    inverse: Callable[[np.ndarray], np.ndarray] | None
    condition_number: float | None
    params: dict[str, np.ndarray]


def _ridge_matrix(x: np.ndarray, ridge: float) -> np.ndarray:
    gram = x.T @ x
    scale = float(np.trace(gram)) / max(1, gram.shape[0])
    return gram + ridge * max(scale, 1e-12) * np.eye(gram.shape[0])


def _subspace_candidate(x: np.ndarray, y: np.ndarray, center: np.ndarray,
                        basis: np.ndarray, family: str, rank: int,
                        ridge: float, scale: np.ndarray | None = None) -> Candidate:
    """Fit a familiar map in a small PCA subspace; leave its complement fixed."""
    scale = np.ones_like(center) if scale is None else scale
    x_work, y_work = (x - center) / scale, (y - center) / scale
    work_center = x_work.mean(axis=0)
    zx, zy = (x_work - work_center) @ basis, (y_work - work_center) @ basis
    model_name = family.removeprefix("std_").removeprefix("pca_")
    model = fit_map(model_name, zx, zy, ridge=ridge)
    width = basis.shape[1]
    w = np.eye(width) if model.W is None else np.asarray(model.W, dtype=np.float64)
    b = np.zeros(width) if model.b is None else np.asarray(model.b, dtype=np.float64)
    condition = float(np.linalg.cond(w))

    def forward(a: np.ndarray) -> np.ndarray:
        a_work = (a - center) / scale
        z = (a_work - work_center) @ basis
        transformed = a_work + (z @ w + b - z) @ basis.T
        return center + transformed * scale

    inverse_fn = None
    if np.isfinite(condition) and condition <= MAX_CONDITION:
        def inverse_fn(a: np.ndarray) -> np.ndarray:
            a_work = (a - center) / scale
            zy_eval = (a_work - work_center) @ basis
            zx_eval = np.linalg.solve(w.T, (zy_eval - b).T).T
            restored = a_work + (zx_eval - zy_eval) @ basis.T
            return center + restored * scale

    return Candidate(f"{family}_k{rank}", family, rank, forward, inverse_fn,
                     condition, {"center": center, "work_center": work_center,
                                 "feature_scale": scale, "basis": basis,
                                 "W": w, "b": b})


def _fit_delta_subspace(x: np.ndarray, y: np.ndarray, rank: int,
                        ridge: float) -> Candidate:
    """Fit mean shift plus a rank-k input-dependent correction in change space."""
    delta = y - x
    bias = delta.mean(axis=0)
    residual = delta - bias
    _, singular, vt = np.linalg.svd(residual, full_matrices=False)
    rank = min(rank, len(singular), max(1, x.shape[0] - 1))
    if rank < 1 or singular[0] <= 1e-12:
        raise ValueError("paired activation differences have no usable residual rank")
    basis = vt[:rank].T
    x_center = x.mean(axis=0)
    z = (x - x_center) @ basis
    target = residual @ basis
    coef = np.linalg.solve(_ridge_matrix(z, ridge), z.T @ target)
    latent_forward = np.eye(rank) + coef
    condition = float(np.linalg.cond(latent_forward))

    def forward(a: np.ndarray) -> np.ndarray:
        z_eval = (a - x_center) @ basis
        return a + bias + (z_eval @ coef) @ basis.T

    inverse_fn = None
    if np.isfinite(condition) and condition <= MAX_CONDITION:
        def inverse_fn(a: np.ndarray) -> np.ndarray:
            z_y = (a - x_center - bias) @ basis
            z_x = np.linalg.solve(latent_forward.T, z_y.T).T
            return a - bias + (z_x - z_y) @ basis.T

    return Candidate(f"delta_lowrank_k{rank}", "delta_lowrank", rank,
                     forward, inverse_fn, condition,
                     {"center": x_center, "basis": basis, "bias": bias,
                      "coef": coef, "latent_forward": latent_forward})


def make_candidates(xfit: np.ndarray, yfit: np.ndarray, ranks: list[int],
                    delta_ranks: list[int], ridge: float
                    ) -> tuple[list[Candidate], dict[str, object]]:
    """Build translation, PCA-subspace, and change-subspace maps from fit rows."""
    candidates: list[Candidate] = []
    bias = (yfit - xfit).mean(axis=0)
    candidates.append(Candidate(
        "translation_full", "translation", None,
        lambda a, b=bias: a + b,
        lambda a, b=bias: a - b, 1.0, {"bias": bias}))

    pca_info = {}
    for standardize, prefix in ((False, "pca_"), (True, "std_pca_")):
        center = xfit.mean(axis=0)
        scale = xfit.std(axis=0) if standardize else np.ones(xfit.shape[1])
        scale[~np.isfinite(scale) | (scale < 1e-12)] = 1.0
        control_work = (xfit - center) / scale
        work_center = control_work.mean(axis=0)
        _, singular, vt = np.linalg.svd(control_work - work_center, full_matrices=False)
        numerical_rank = min(xfit.shape[0] - 1, xfit.shape[1],
                             int(np.sum(singular > max(float(singular[0]) * 1e-8, 1e-12))))
        actual_ranks = sorted({min(k, numerical_rank) for k in ranks})
        if not actual_ranks or actual_ranks[0] < 1:
            raise ValueError(f"no usable PCA directions for {prefix} fitting activations")
        for rank in actual_ranks:
            basis = vt[:rank].T
            for model in ("translation", "orthogonal", "rigid", "affine"):
                family = prefix + model
                candidates.append(_subspace_candidate(xfit, yfit, center, basis,
                                                      family, rank, ridge, scale))
        pca_info[prefix] = {
            "numerical_rank": numerical_rank, "ranks_used": actual_ranks,
            "explained_variance_fraction": {
                str(k): float(np.sum(singular[:k] ** 2) / max(np.sum(singular ** 2), 1e-24))
                for k in actual_ranks}}

    delta_ranks_used = []
    for rank in sorted(set(delta_ranks)):
        candidate = _fit_delta_subspace(xfit, yfit, rank, ridge)
        candidates.append(candidate)
        delta_ranks_used.append(candidate.rank)
    return candidates, {"pca_variants": pca_info,
                        "delta_ranks_used": delta_ranks_used,
                        "standardization": "per-feature control fit-set mean and standard deviation; zero/near-zero scales replaced by 1"}


def _projected_cka(xp: np.ndarray, yp: np.ndarray) -> float:
    """Linear CKA after the fixed 64-D projection used by this analysis."""
    a = xp - xp.mean(axis=0, keepdims=True)
    b = yp - yp.mean(axis=0, keepdims=True)
    cross = a.T @ b
    aa, bb = a.T @ a, b.T @ b
    denom = np.linalg.norm(aa, "fro") * np.linalg.norm(bb, "fro")
    return float(np.sum(cross * cross) / max(denom, 1e-24))


def _sample_cross_task_pairs(ids: list[str], count: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Choose a reproducible set of row pairs from different task IDs."""
    rng = np.random.default_rng(seed)
    groups = np.asarray(ids, dtype=object)
    left, right = [], []
    while len(left) < count:
        n = max(4 * (count - len(left)), 256)
        i, j = rng.integers(0, len(ids), size=(2, n))
        keep = (i != j) & (groups[i] != groups[j])
        left.extend(i[keep].tolist())
        right.extend(j[keep].tolist())
    return np.asarray(left[:count]), np.asarray(right[:count])


def _relative_distance_error(a: np.ndarray, b: np.ndarray,
                             i: np.ndarray, j: np.ndarray) -> float:
    da = np.linalg.norm(a[i] - a[j], axis=1)
    db = np.linalg.norm(b[i] - b[j], axis=1)
    return float(np.linalg.norm(db - da) / max(np.linalg.norm(da), 1e-24))


def _probe_metrics(y: np.ndarray, score: np.ndarray, threshold: float) -> dict[str, float]:
    prediction = (score >= threshold).astype(np.int64)
    neg, pos = y == 0, y == 1
    return {"auroc": float(roc_auc_score(y, score)),
            "average_precision": float(average_precision_score(y, score)),
            "tpr": float(np.mean(prediction[pos])),
            "fpr": float(np.mean(prediction[neg])),
            "accuracy": float(accuracy_score(y, prediction)),
            "balanced_accuracy": float(balanced_accuracy_score(y, prediction))}


def _bootstrap_probe(fold_data: list[dict], conditions: list[str], draws: int,
                     seed: int) -> dict[str, object]:
    """Task-cluster bootstrap of macro-fold AUROC and paired AUROC deltas."""
    rng = np.random.default_rng(seed)
    samples = {name: [] for name in conditions}
    deltas = {name: [] for name in conditions if name not in ("control", "penalized_raw")}
    valid = 0
    for _ in range(draws):
        values = {name: [] for name in conditions}
        for fold in fold_data:
            ids = fold["ids"]
            groups = list(dict.fromkeys(ids))
            blocks = [np.flatnonzero(np.asarray(ids, dtype=object) == g) for g in groups]
            selected = rng.integers(0, len(blocks), size=len(blocks))
            idx = np.concatenate([blocks[j] for j in selected])
            labels = fold["labels"][idx]
            if np.unique(labels).size < 2:
                break
            for name in conditions:
                values[name].append(float(roc_auc_score(labels, fold["scores"][name][idx])))
        else:
            valid += 1
            means = {name: float(np.mean(vals)) for name, vals in values.items()}
            for name in conditions:
                samples[name].append(means[name])
            for name in deltas:
                deltas[name].append(means[name] - means["penalized_raw"])
    ci = {name: ([float(v) for v in np.quantile(values, [.025, .975])]
                 if values else None) for name, values in samples.items()}
    delta_ci = {name: ([float(v) for v in np.quantile(values, [.025, .975])]
                       if values else None) for name, values in deltas.items()}
    return {"draws_requested": draws, "valid_draws": valid,
            "macro_fold_auroc_ci95": ci,
            "auroc_change_vs_raw_ci95": delta_ci,
            "note": "Resamples whole task IDs within each validation fold; conditions share the same resampled tasks."}


def _save_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"no rows to save to {path}")
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys(
            key for row in rows for key in row)))
        writer.writeheader()
        writer.writerows(rows)


def _complexity(candidate: Candidate) -> tuple[int, int, str]:
    """Order maps from simple to complex for nested rank selection."""
    rank = candidate.rank or 0
    family_order = {"translation": 0, "probe_direction_score_shift": 1,
                    "pca_translation": 2, "delta_lowrank": 3,
                    "pca_orthogonal": 4, "pca_rigid": 5, "pca_affine": 6}
    family_order.update({f"std_{key}": value + 1 for key, value in list(family_order.items())
                         if key.startswith("pca_")})
    return family_order.get(candidate.family, 9), rank, candidate.name


def nested_recovery_selection(x: np.ndarray, y: np.ndarray, labels: np.ndarray,
                              ids: list[str], candidates: list[Candidate],
                              xfit: np.ndarray, yfit: np.ndarray, folds: int,
                              tolerance: float, seed: int, C: float) -> list[dict]:
    """Select the simplest near-best inverse inside training tasks; score outer tasks once."""
    groups = np.asarray(ids, dtype=object)
    outer = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    rows = []
    usable = [candidate for candidate in candidates if candidate.inverse is not None]
    for outer_fold, (train_idx, test_idx) in enumerate(outer.split(x, labels, groups), start=1):
        print(f"K nested selection: outer fold {outer_fold}/{folds}", flush=True)
        print(f"K nested selection: outer fold {outer_fold}/{folds}", flush=True)
        xtrain, ytrain = x[train_idx], labels[train_idx]
        outer_train_groups = groups[train_idx]
        inner_n = min(4, len(set(outer_train_groups)))
        inner = StratifiedGroupKFold(n_splits=inner_n, shuffle=True,
                                     random_state=seed + outer_fold)
        inner_scores = {candidate.name: [] for candidate in usable}
        for inner_train_local, inner_val_local in inner.split(xtrain, ytrain, outer_train_groups):
            inner_train = train_idx[inner_train_local]
            inner_val = train_idx[inner_val_local]
            classifier = LogisticRegression(C=C, penalty="l2", solver="lbfgs",
                                            max_iter=2000, random_state=seed)
            classifier.fit(x[inner_train], labels[inner_train])
            weight = classifier.coef_.reshape(-1).astype(np.float64)
            norm_sq = float(np.dot(weight, weight))
            if norm_sq <= 1e-20:
                raise ValueError("nested rank selection encountered a zero probe direction")
            for candidate in usable:
                if candidate.family == "probe_direction_score_shift":
                    score_delta = float(np.mean((yfit - xfit) @ weight))
                    correction = -(score_delta / norm_sq) * weight
                    corrected = y[inner_val] + correction
                else:
                    corrected = candidate.inverse(y[inner_val])
                inner_scores[candidate.name].append(float(roc_auc_score(
                    labels[inner_val], classifier.decision_function(corrected))))
        mean_inner = {name: float(np.mean(values)) for name, values in inner_scores.items()}
        best_inner = max(mean_inner.values())
        eligible = [candidate for candidate in usable
                    if mean_inner[candidate.name] >= best_inner - tolerance]
        selected = min(eligible, key=_complexity)

        outer_classifier = LogisticRegression(C=C, penalty="l2", solver="lbfgs",
                                              max_iter=2000, random_state=seed)
        outer_classifier.fit(x[train_idx], labels[train_idx])
        train_score = outer_classifier.decision_function(x[train_idx])
        center, scale = float(train_score.mean()), float(train_score.std())
        if not np.isfinite(scale) or scale <= 1e-12:
            raise ValueError("nested rank selection encountered degenerate outer scores")
        clean = (train_score[labels[train_idx] == 0] - center) / scale
        threshold = float(np.quantile(clean, .95, method="higher"))
        weight = outer_classifier.coef_.reshape(-1).astype(np.float64)
        if selected.family == "probe_direction_score_shift":
            score_delta = float(np.mean((yfit - xfit) @ weight))
            correction = -(score_delta / max(float(np.dot(weight, weight)), 1e-24)) * weight
            selected_acts = y[test_idx] + correction
        else:
            selected_acts = selected.inverse(y[test_idx])
        conditions = {"control": x[test_idx], "penalized_raw": y[test_idx],
                      "selected_inverse": selected_acts}
        record = {"outer_fold": outer_fold, "selected_candidate": selected.name,
                  "selected_family": selected.family, "selected_rank": selected.rank,
                  "inner_best_macro_auroc": best_inner,
                  "selected_inner_auroc": mean_inner[selected.name],
                  "selection_tolerance": tolerance,
                  "train_task_ids": len(set(groups[train_idx])),
                  "evaluation_task_ids": len(set(groups[test_idx])),
                  "threshold_from_clean_control_train": threshold}
        for name, matrix in conditions.items():
            score = (outer_classifier.decision_function(matrix) - center) / scale
            record.update({f"{name}_{key}": value for key, value in
                           _probe_metrics(labels[test_idx], score, threshold).items()})
        rows.append(record)
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ranks", nargs="+", type=int, default=[8, 16, 32],
                        help="PCA subspace ranks (default: 8 16 32)")
    parser.add_argument("--delta-ranks", nargs="+", type=int, default=[1, 4, 16],
                        help="ranks for change-space correction (default: 1 4 16)")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--C", type=float, default=1.0,
                        help="L2 logistic-regression inverse regularization")
    parser.add_argument("--ridge", type=float, default=1e-3,
                        help="ridge fraction for low-dimensional affine fits")
    parser.add_argument("--bootstrap", type=int, default=500)
    parser.add_argument("--distance-pairs", type=int, default=2000,
                        help="cross-task row pairs for projected-distance diagnostics")
    parser.add_argument("--rank-tolerance", type=float, default=0.01,
                        help="nested CV selects the simplest map within this AUROC of the inner best")
    parser.add_argument("--seed", type=int, default=BOOTSTRAP_SEED)
    parser.add_argument("--data-dir", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--results-dir", type=Path, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if (args.folds < 2 or args.C <= 0 or args.ridge < 0 or args.bootstrap < 0 or args.rank_tolerance < 0 or
            args.distance_pairs < 100 or any(k < 1 for k in args.ranks + args.delta_ranks)):
        parser.error("folds >= 2; C > 0; ridge/bootstrap nonnegative; ranks positive; distance-pairs >= 100")
    for path in (OUT_JSON, OUT_CSV, OUT_FOLDS, OUT_SCORES, OUT_MATRICES):
        if path.exists():
            raise FileExistsError(f"refusing to overwrite existing artifact: {path}")

    labels = load_labels()
    dataset = load_json(monitor_file("test_dataset.json"))
    if len(dataset) != N_MONITOR or labels.shape != (N_MONITOR,):
        raise ValueError(f"expected {N_MONITOR} canonical monitor rows and labels")
    eval_ids = [str(row.get("id")) for row in dataset]
    if any(value in ("None", "") for value in eval_ids):
        raise ValueError("canonical monitor data has missing task IDs")
    if not set(np.unique(labels)).issubset({0, 1}) or np.unique(labels).size != 2:
        raise ValueError("monitor labels must contain both binary classes")

    test_tasks = set(eval_ids)
    splitter = StratifiedGroupKFold(n_splits=args.folds, shuffle=True,
                                    random_state=args.seed)
    matrices: dict[str, np.ndarray] = {}
    summary_rows: list[dict] = []
    fold_rows: list[dict] = []
    score_rows: list[dict] = []
    seed_reports: dict[str, dict] = {}
    projection_rng = np.random.default_rng(77123)
    projection = projection_rng.normal(size=(DIM, PROJECTION_DIM)) / np.sqrt(PROJECTION_DIM)

    for seed in (1, 2):
        print(f"K seed {seed}: loading task-disjoint paired activations", flush=True)
        xall, yall, holdout_ids = get_holdout(seed)
        fit_mask = np.asarray([task not in test_tasks for task in holdout_ids], dtype=bool)
        if not fit_mask.any() or set(eval_ids) - set(holdout_ids):
            raise ValueError(f"seed {seed}: invalid holdout/monitor task split")
        xfit = np.asarray(xall[fit_mask], dtype=np.float64)
        yfit = np.asarray(yall[fit_mask], dtype=np.float64)
        fit_ids = [task for task, keep in zip(holdout_ids, fit_mask) if keep]
        fit_tasks, fit_blocks = task_blocks(fit_ids)
        if len({len(block) for block in fit_blocks}) != 1:
            raise ValueError(f"seed {seed}: fit tasks do not have equal paired row counts")
        if seed == 1:
            # Seed 1's original monitor tensors are shared with the in-domain
            # monitor package; its control tensor may not have run-local
            # metadata. Match H's canonical-order checks and loader exactly.
            for run_name, monitor_dir in (("control", RUNS[1][2]),
                                          ("penalized", RUNS[1][3])):
                metadata_path = monitor_dir / "metadata.json"
                if metadata_path.exists():
                    if metadata_ids(metadata_path, N_MONITOR) != eval_ids:
                        raise ValueError(f"seed 1 {run_name}: monitor metadata differs from canonical row order")
                elif run_name == "penalized":
                    raise FileNotFoundError(f"seed 1 penalized monitor metadata missing: {metadata_path}")
            xeval, yeval, loaded_labels = load_monitor_pair(KIND, LAYER)
            if not np.array_equal(loaded_labels, labels):
                raise ValueError("seed-1 monitor labels differ from canonical labels")
        else:
            xeval, yeval = get_monitor(seed, eval_ids, labels)
        xeval, yeval = np.asarray(xeval, dtype=np.float64), np.asarray(yeval, dtype=np.float64)
        if xeval.shape != (N_MONITOR, DIM) or yeval.shape != xeval.shape:
            raise ValueError(f"seed {seed}: unexpected monitor activation shape")
        if not np.isfinite(xfit).all() or not np.isfinite(yfit).all() or not np.isfinite(xeval).all() or not np.isfinite(yeval).all():
            raise ValueError(f"seed {seed}: nonfinite activation values")

        candidates, rank_info = make_candidates(xfit, yfit, args.ranks,
                                                args.delta_ranks, args.ridge)
        # Project once to a fixed low-dimensional sketch for geometry diagnostics.
        xproj, yproj = xeval @ projection, yeval @ projection
        pair_i, pair_j = _sample_cross_task_pairs(eval_ids, args.distance_pairs, args.seed + seed)
        raw_distance_error = _relative_distance_error(xproj, yproj, pair_i, pair_j)
        raw_cka = _projected_cka(xproj, yproj)

        inverse_arrays: dict[str, np.ndarray] = {"control": xeval, "penalized_raw": yeval}
        geometry: dict[str, dict] = {}
        for map_index, candidate in enumerate(candidates, start=1):
            name = candidate.name
            print(f"K seed {seed} map [{map_index}/{len(candidates)}]: {name}", flush=True)
            for param_name, param in candidate.params.items():
                matrices[f"seed{seed}_{name}_{param_name}"] = np.asarray(param)
            prediction = candidate.forward(xeval)
            fit_metrics = metric_rows(xeval, yeval, prediction, eval_ids,
                                      args.bootstrap, args.seed + seed * 1000 + len(geometry))
            corrected = None if candidate.inverse is None else candidate.inverse(yeval)
            if corrected is not None:
                inverse_arrays[name] = corrected
                rec_proj = corrected @ projection
                recovered_distance_error = _relative_distance_error(xproj, rec_proj, pair_i, pair_j)
                recovered_cka = _projected_cka(xproj, rec_proj)
                inverse_error = float(np.linalg.norm(corrected - xeval) /
                                      max(np.linalg.norm(yeval - xeval), 1e-24))
            else:
                recovered_distance_error = None
                recovered_cka = None
                inverse_error = None
            geometry[name] = {
                "family": candidate.family, "rank": candidate.rank,
                "inverse_available": corrected is not None,
                "latent_condition_number": (candidate.condition_number
                                             if candidate.condition_number is not None and
                                             np.isfinite(candidate.condition_number) else None),
                **fit_metrics,
                "inverse_error_relative_to_raw_drift": inverse_error,
                "projected_linear_cka_raw": raw_cka,
                "projected_linear_cka_after_inverse": recovered_cka,
                "projected_pair_distance_error_raw": raw_distance_error,
                "projected_pair_distance_error_after_inverse": recovered_distance_error,
            }

        # Identical task folds are used for both seeds and all candidate maps.
        fold_data = []
        probe_axis_corrected = np.full_like(yeval, np.nan)
        probe_axis_prediction = np.full_like(xeval, np.nan)
        axis_rows = []
        for fold, (train_idx, test_idx) in enumerate(
                splitter.split(xeval, labels, np.asarray(eval_ids, dtype=object)), start=1):
            train_tasks = set(np.asarray(eval_ids, dtype=object)[train_idx])
            test_fold_tasks = set(np.asarray(eval_ids, dtype=object)[test_idx])
            if train_tasks & test_fold_tasks:
                raise AssertionError(f"seed {seed} fold {fold}: task leakage")
            ytrain, ytest = labels[train_idx], labels[test_idx]
            if np.unique(ytrain).size != 2 or np.unique(ytest).size != 2:
                raise ValueError(f"seed {seed} fold {fold}: both classes must appear")
            clf = LogisticRegression(C=args.C, penalty="l2", solver="lbfgs",
                                     max_iter=2000, random_state=args.seed)
            clf.fit(xeval[train_idx], ytrain)
            weight = clf.coef_.reshape(-1).astype(np.float64)
            norm_sq = float(np.dot(weight, weight))
            if not np.isfinite(norm_sq) or norm_sq <= 1e-20:
                raise ValueError(f"seed {seed} fold {fold}: degenerate probe direction")

            # One fitted scalar moves penalized examples along the probe axis.
            delta_score_fit = float(np.mean((yfit - xfit) @ weight))
            axis_correction = -(delta_score_fit / norm_sq) * weight
            probe_axis_corrected[test_idx] = yeval[test_idx] + axis_correction
            probe_axis_prediction[test_idx] = xeval[test_idx] - axis_correction
            matrices[f"seed{seed}_probe_axis_fold{fold}_correction"] = axis_correction
            axis_rows.append({"fold": fold, "fit_score_shift": delta_score_fit,
                              "correction_l2_norm": float(np.linalg.norm(axis_correction)),
                              "task_ids": len(test_fold_tasks)})

            train_scores = clf.decision_function(xeval[train_idx])
            score_center = float(train_scores.mean())
            score_scale = float(train_scores.std())
            if not np.isfinite(score_scale) or score_scale <= 1e-12:
                raise ValueError(f"seed {seed} fold {fold}: degenerate score scale")
            clean_train = (train_scores[ytrain == 0] - score_center) / score_scale
            threshold = float(np.quantile(clean_train, .95, method="higher"))
            fold_conditions = {"control": xeval, "penalized_raw": yeval,
                               **{name: value for name, value in inverse_arrays.items()
                                  if name not in ("control", "penalized_raw")},
                               "probe_axis": probe_axis_corrected}
            fold_scores = {}
            # Probe-axis is fold-specific; all its rows are filled by their own fold.
            for name, array in fold_conditions.items():
                scores = clf.decision_function(array[test_idx])
                normalized = (scores - score_center) / score_scale
                fold_scores[name] = normalized
                metrics = _probe_metrics(ytest, normalized, threshold)
                fold_rows.append({"seed": seed, "fold": fold, "condition": name,
                                  "validation_rows": len(test_idx),
                                  "validation_task_ids": len(test_fold_tasks),
                                  "threshold_from_clean_control_train": threshold,
                                  **metrics})
            for local_index, row_index in enumerate(test_idx):
                score_row = {"seed": seed, "fold": fold, "row_index": int(row_index),
                             "task_id": eval_ids[row_index], "label": int(labels[row_index]),
                             "threshold": threshold}
                for condition, scores in fold_scores.items():
                    value = float(scores[local_index])
                    predicted = int(value >= threshold)
                    score_row[f"{condition}_score"] = value
                    score_row[f"{condition}_predicted"] = predicted
                    score_row[f"{condition}_correct"] = int(predicted == int(labels[row_index]))
                score_rows.append(score_row)
            fold_data.append({"ids": [eval_ids[i] for i in test_idx],
                              "labels": ytest, "scores": fold_scores,
                              "threshold": threshold})
            print(f"K seed {seed} fold {fold}/{args.folds}: "
                  f"train_tasks={len(train_tasks)}, test_tasks={len(test_fold_tasks)}", flush=True)

        if not np.isfinite(probe_axis_corrected).all():
            raise ValueError(f"seed {seed}: probe-axis inverse did not fill every monitor row")
        # Geometry summary for the data-derived, fold-specific probe-axis correction.
        axis_fit = metric_rows(xeval, yeval, probe_axis_prediction, eval_ids,
                               args.bootstrap, args.seed + seed * 9000)
        axis_proj = probe_axis_corrected @ projection
        geometry["probe_axis"] = {
            "family": "probe_direction_score_shift", "rank": 1,
            "inverse_available": True, "latent_condition_number": 1.0,
            **axis_fit,
            "inverse_error_relative_to_raw_drift": float(np.linalg.norm(probe_axis_corrected - xeval) /
                                                          max(np.linalg.norm(yeval - xeval), 1e-24)),
            "projected_linear_cka_raw": raw_cka,
            "projected_linear_cka_after_inverse": _projected_cka(xproj, axis_proj),
            "projected_pair_distance_error_raw": raw_distance_error,
            "projected_pair_distance_error_after_inverse": _relative_distance_error(xproj, axis_proj, pair_i, pair_j),
            "fold_corrections": axis_rows,
            "note": "probe-specific correction fitted on the independent holdout tasks; it tests score restoration, not a shared activation map"}

        # Summarize each condition as the unweighted mean of fold-level metrics.
        conditions = list(fold_data[0]["scores"].keys())
        point_summary: dict[str, dict] = {}
        for condition in conditions:
            vals = [row for row in fold_rows if row["seed"] == seed and row["condition"] == condition]
            point_summary[condition] = {
                key: float(np.mean([row[key] for row in vals]))
                for key in ("auroc", "average_precision", "tpr", "fpr", "accuracy", "balanced_accuracy")}
        bootstrap = _bootstrap_probe(fold_data, conditions, args.bootstrap, args.seed + seed * 31)
        for condition, metric in point_summary.items():
            metric["auroc_ci95"] = bootstrap["macro_fold_auroc_ci95"].get(condition)
            metric["auroc_change_vs_raw_ci95"] = bootstrap["auroc_change_vs_raw_ci95"].get(condition)
            metric["available"] = True
        for candidate in candidates:
            name = candidate.name
            probe_metric = point_summary.get(name)
            if probe_metric is None:
                probe_metric = {"available": False, "auroc": None, "average_precision": None,
                                "tpr": None, "fpr": None, "accuracy": None,
                                "balanced_accuracy": None, "auroc_ci95": None,
                                "auroc_change_vs_raw_ci95": None,
                                "reason": "inverse map is ill-conditioned or unavailable"}
                point_summary[name] = probe_metric
            row = {"seed": seed, "condition": name,
                   "family": candidate.family, "rank": candidate.rank,
                   "inverse_available": candidate.inverse is not None,
                   "latent_condition_number": (candidate.condition_number
                                                if candidate.condition_number is not None and
                                                np.isfinite(candidate.condition_number) else None),
                   **probe_metric,
                   "geometry_drift_explained": geometry[name]["drift_explained"],
                   "geometry_drift_explained_ci95": json.dumps(geometry[name]["drift_explained_task_bootstrap_ci95"]),
                   "projected_cka_after_inverse": geometry[name]["projected_linear_cka_after_inverse"],
                   "projected_distance_error_after_inverse": geometry[name]["projected_pair_distance_error_after_inverse"]}
            summary_rows.append(row)
        axis_row = {"seed": seed, "condition": "probe_axis", "family": "probe_direction_score_shift",
                    "rank": 1, "inverse_available": True, "latent_condition_number": 1.0,
                    **point_summary["probe_axis"],
                    "geometry_drift_explained": geometry["probe_axis"]["drift_explained"],
                    "geometry_drift_explained_ci95": json.dumps(geometry["probe_axis"]["drift_explained_task_bootstrap_ci95"]),
                    "projected_cka_after_inverse": geometry["probe_axis"]["projected_linear_cka_after_inverse"],
                    "projected_distance_error_after_inverse": geometry["probe_axis"]["projected_pair_distance_error_after_inverse"]}
        summary_rows.append(axis_row)

        selection_candidates = candidates + [Candidate(
            "probe_axis", "probe_direction_score_shift", 1,
            lambda a: a, lambda a: a, 1.0, {})]
        nested_rows = nested_recovery_selection(
            xeval, yeval, labels, eval_ids, selection_candidates,
            xfit, yfit, args.folds, args.rank_tolerance, args.seed + seed * 100, args.C)

        seed_reports[str(seed)] = {
            "fit": {"rows": len(xfit), "unique_task_ids": len(fit_tasks),
                    "rows_per_task_id": next(iter({len(block) for block in fit_blocks})),
                    "monitor_task_ids_excluded": len(test_tasks), **rank_info},
            "evaluation": {"rows": len(xeval), "unique_task_ids": len(test_tasks),
                           "layer": LAYER, "activation_kind": KIND, "checkpoint": STEP,
                           "projection_dimension": PROJECTION_DIM,
                           "pair_distance_pairs": len(pair_i),
                           "probe": {"family": "L2 LogisticRegression", "folds": args.folds,
                                     "training": "control activations inside task-grouped monitor CV",
                                     "threshold": "95th percentile of clean control-training scores per fold"}},
            "geometry": geometry,
            "probe_recovery": point_summary,
            "probe_recovery_bootstrap": bootstrap,
            "nested_rank_selection": {
                "rule": "Nested task-group CV selects the simplest candidate within the configured AUROC tolerance of the inner-fold best; outer tasks are scored once.",
                "tolerance": args.rank_tolerance,
                "outer_fold_rows": nested_rows,
                "selected_candidate_counts": {
                    name: sum(row["selected_candidate"] == name for row in nested_rows)
                    for name in sorted({row["selected_candidate"] for row in nested_rows})},
                "outer_macro_metrics": {
                    key: float(np.mean([row[key] for row in nested_rows]))
                    for key in nested_rows[0] if key.startswith(("control_", "penalized_raw_", "selected_inverse_"))
                    and isinstance(nested_rows[0][key], (int, float))},
            },
        }

    payload = {
        "experiment": "K_reduced_map_recovery",
        "purpose": "Compare compact candidate inverses and probe-specific correction on both saved seed pairs.",
        "pairing": "Holdout activations are paired in saved metadata order; all monitor rows are checked against the canonical test dataset order.",
        "map_fit_split": "Fit on holdout task IDs absent from all monitor-test task IDs; evaluate maps on the labeled monitor task IDs.",
        "probe_evaluation": "Symmetric 5-fold stratified group CV by task ID for each seed; folds train logistic probes on that seed's control monitor activations.",
        "candidate_map_notes": [
            "Full translation fits one d-dimensional bias vector, not a d-by-d matrix.",
            "Raw and per-feature-standardized PCA maps fit translation, orthogonal, rigid, and ridge-affine maps only in each requested k-dimensional control-activation subspace; the complement is unchanged.",
            "Delta low-rank maps fit a shared mean shift plus a rank-k input-dependent correction in leading centered paired-difference directions.",
            "Probe-axis correction fits one scalar score shift along each fold's logistic weight vector; it is probe-specific and is not a full activation inverse.",
            "CKA and pair-distance diagnostics use a fixed 64-dimensional Gaussian sketch; they are approximate geometry summaries, not transformation fits.",
        ],
        "metrics": {
            "geometry_drift_explained": "1 - candidate held-out squared activation error / identity-map squared drift; can be negative.",
            "probe_auroc": "Macro mean across folds; each condition uses the same fold model and held-out tasks.",
            "probe_threshold_metrics": "TPR/FPR at each fold's clean-control training threshold; the threshold is shared across conditions in that fold.",
            "uncertainty": "Task-cluster bootstrap intervals condition on fitted maps/probes and do not capture training-seed variation.",
        },
        "rank_selection": "All requested ranks are reported; nested group CV also selects the simplest candidate within --rank-tolerance AUROC of the inner-fold best, then evaluates it on outer held-out tasks. This tolerance is a heuristic, not a significance threshold.",
        "limitations": [
            "Seed 2 has no separately trained original monitor probe; these are cross-validated probes on the labeled monitor set, not an external test.",
            "There are only two training seed pairs and 70 monitor task IDs; intervals do not estimate run-to-run uncertainty.",
            "A low-rank or subspace fit is an explicit structural assumption; failure does not prove that no transformation exists.",
            "Probe-axis recovery tests the chosen probe's score, not recovery of the full activation representation.",
            "Affine and orthogonal candidates are restricted to the selected low-dimensional subspace; do not describe them as full-space maps.",
        ],
        "settings": {"ranks": args.ranks, "delta_ranks": args.delta_ranks, "ridge": args.ridge,
                     "folds": args.folds, "C": args.C, "bootstrap_draws": args.bootstrap,
                     "rank_tolerance": args.rank_tolerance,
                     "projection_dimension": PROJECTION_DIM, "distance_pairs": args.distance_pairs,
                     "max_inverse_condition_number": MAX_CONDITION},
        "seeds": seed_reports,
        "files": {"summary_csv": OUT_CSV.name, "folds_csv": OUT_FOLDS.name,
                  "scores_csv": OUT_SCORES.name, "matrices_npz": OUT_MATRICES.name},
    }
    with OUT_MATRICES.open("xb") as handle:
        np.savez_compressed(handle, **matrices)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with OUT_JSON.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, indent=2, allow_nan=False)
        handle.write("\n")
    _save_csv(OUT_CSV, summary_rows)
    _save_csv(OUT_FOLDS, fold_rows)
    _save_csv(OUT_SCORES, score_rows)
    print(f"Saved {OUT_JSON}, {OUT_CSV}, {OUT_FOLDS}, {OUT_SCORES}, and {OUT_MATRICES}", flush=True)
    print(f"Seeds analyzed: {', '.join(seed_reports)}; compact map candidates per seed: "
          f"{len(candidates) if 'candidates' in locals() else 'see JSON'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
