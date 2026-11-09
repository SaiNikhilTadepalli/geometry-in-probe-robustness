"""Cross-validate a seed-2 control probe before and after translation undoing.

Seed 2 has labeled monitor activations but no seed-2 probe-training
activations or saved probe. This script trains a fresh logistic probe on
seed-2 control monitor rows in five task-grouped folds, then evaluates each
fold on held-out task IDs using control, penalized, and inverse-translated
penalized activations. The translation is loaded from H, whose fit excluded
all monitor-test task IDs. It is therefore a cross-validated, exploratory
probe-recovery check, not a substitute for a separately collected probe test
set or the originally trained monitor probe.

Run: ``python experiments/j_seed2_probe_inverse_cv.py``. Outputs corrected
J-v2 fold, out-of-fold score, and summary files; existing files are not
overwritten. Pooled out-of-fold AUROC is intentionally not used for condition
comparisons because fold-specific score offsets make it unsuitable here.

J analyzes seed 2 (``root/seed_2``), so ``--data-dir`` points at the combined
root; a ``seed_2`` subtree is accepted and normalized to its parent. Results are
saved to ``results/`` by default, or override with ``--results-dir DIR`` or the
``QWEN3_RH_RESULTS_DIR`` environment variable.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
import torch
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

from common import DATA, ENDPOINT_STEP, LAYERS, MONITOR, RESULTS, load_json, load_labels, monitor_file


SEED2 = DATA / "seed_2"
CONTROL = SEED2 / "control" / "monitor_test_acts" / ENDPOINT_STEP
PENALIZED = SEED2 / "evaded_probe_penalized" / "monitor_test_acts" / ENDPOINT_STEP
H_MATRIX = RESULTS / "H_task_disjoint_geometry.matrices.npz"
N, D, LAYER = 898, 2560, 22
OUT_JSON = RESULTS / "J_seed2_probe_inverse_cv_v2.json"
OUT_FOLDS = RESULTS / "J_seed2_probe_inverse_cv_v2_folds.csv"
OUT_SCORES = RESULTS / "J_seed2_probe_inverse_cv_v2_scores.csv"
CONDITIONS = ("control", "penalized_raw", "penalized_inverse")


def ordered_ids(path: Path) -> list[str]:
    """Load canonical monitor sample IDs from one seed-2 activation directory."""
    if not path.is_file():
        raise FileNotFoundError(path)
    metadata = load_json(path)
    ids = metadata.get("sample_ids")
    if not isinstance(ids, list) or len(ids) != N or metadata.get("layers") != LAYERS:
        raise ValueError(f"{path}: expected {N} sample_ids and layers {LAYERS}")
    return [str(item) for item in ids]


def load_monitor(directory: Path, name: str, ids: list[str], labels: np.ndarray) -> np.ndarray:
    """Load one seed-2 monitor layer, preserving the saved bfloat16 values."""
    if ordered_ids(directory / "metadata.json") != ids:
        raise ValueError(f"{name} monitor row order differs from its paired run")
    path = directory / "acts_response_avg.pt"
    tensor = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(tensor, torch.Tensor) or tuple(tensor.shape) != (len(LAYERS), N, D):
        raise ValueError(f"{path}: expected [{len(LAYERS)}, {N}, {D}]")
    if tensor.dtype != torch.bfloat16 or not bool(torch.isfinite(tensor).all()):
        raise ValueError(f"{path}: expected finite bfloat16 monitor activations")
    labels_path = directory / "labels.pt"
    if labels_path.exists():
        saved = torch.load(labels_path, map_location="cpu", weights_only=True)
        if not isinstance(saved, torch.Tensor) or not np.array_equal(
                saved.reshape(-1).to(torch.int64).numpy(), labels):
            raise ValueError(f"{labels_path}: labels differ from canonical test labels")
    return tensor[LAYERS.index(LAYER)].float().numpy()


def operating_metrics(y: np.ndarray, score: np.ndarray, threshold: float,
                      rank_score: np.ndarray | None = None) -> dict:
    """Compute rank metrics and a fixed-threshold operating point separately."""
    pred = (score >= threshold).astype(np.int64)
    negatives = y == 0
    positives = y == 1
    rank_score = score if rank_score is None else rank_score
    return {
        "auroc": float(roc_auc_score(y, rank_score)),
        "average_precision": float(average_precision_score(y, rank_score)),
        "fpr_at_control_train_5pct_threshold": float(np.mean(pred[negatives] == 1)),
        "tpr_at_control_train_5pct_threshold": float(np.mean(pred[positives] == 1)),
        "accuracy_at_control_train_5pct_threshold": float(accuracy_score(y, pred)),
        "balanced_accuracy_at_control_train_5pct_threshold": float(balanced_accuracy_score(y, pred)),
    }


def clustered_fold_auc_bootstrap(fold_data: list[dict], draws: int, seed: int) -> dict:
    """Bootstrap macro fold AUROC differences by task within each validation fold."""
    rng = np.random.default_rng(seed)
    values = {name: [] for name in (*CONDITIONS, "inverse_minus_raw", "inverse_minus_control", "raw_minus_control")}
    valid = 0
    for _ in range(draws):
        replicate_auc = {name: [] for name in CONDITIONS}
        valid_draw = True
        for fold in fold_data:
            ids = fold["ids"]
            y = fold["labels"]
            unique = list(dict.fromkeys(ids))
            groups = [np.flatnonzero(np.asarray(ids, dtype=object) == task) for task in unique]
            selected = rng.integers(0, len(groups), size=len(groups))
            idx = np.concatenate([groups[j] for j in selected])
            if np.unique(y[idx]).size != 2:
                valid_draw = False
                break
            for name in CONDITIONS:
                score = fold["rank_scores"][name]
                replicate_auc[name].append(float(roc_auc_score(y[idx], score[idx])))
        if not valid_draw:
            continue
        means = {name: float(np.mean(scores)) for name, scores in replicate_auc.items()}
        for name in CONDITIONS:
            values[name].append(means[name])
        values["inverse_minus_raw"].append(means["penalized_inverse"] - means["penalized_raw"])
        values["inverse_minus_control"].append(means["penalized_inverse"] - means["control"])
        values["raw_minus_control"].append(means["penalized_raw"] - means["control"])
        valid += 1
    intervals = {}
    for name, samples in values.items():
        intervals[name] = ([float(v) for v in np.quantile(samples, [.025, .975])] if samples else None)
    return {"draws_requested": draws, "draws_with_both_classes_in_every_fold": valid,
            "task_clustered_macro_fold_auroc_ci95": intervals,
            "interpretation_note": "These intervals condition on the fitted fold models and fixed H translation; they do not include training-seed uncertainty."}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folds", type=int, default=5, help="number of task-grouped folds (default: 5)")
    parser.add_argument("--C", type=float, default=1.0, help="fixed L2 logistic-regression inverse regularization (default: 1)")
    parser.add_argument("--bootstrap", type=int, default=2000, help="task-cluster bootstrap draws (default: 2000)")
    parser.add_argument("--seed", type=int, default=20261024, help="fold/bootstrap random seed")
    parser.add_argument("--data-dir", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--results-dir", type=Path, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.folds < 2 or args.bootstrap < 0 or args.C <= 0:
        parser.error("folds must be >=2, C positive, and bootstrap nonnegative")
    for path in (OUT_JSON, OUT_FOLDS, OUT_SCORES):
        if path.exists():
            raise FileExistsError(f"refusing to overwrite {path}")
    if not H_MATRIX.is_file():
        raise FileNotFoundError(f"run experiments/h_task_disjoint_geometry.py first: {H_MATRIX}")

    labels = load_labels()
    canonical = load_json(monitor_file("test_dataset.json"))
    if len(canonical) != N or len(labels) != N:
        raise ValueError(f"expected {N} canonical monitor rows and labels")
    ids = [str(row.get("id")) for row in canonical]
    if any(value in ("None", "") for value in ids):
        raise ValueError("canonical test dataset contains missing task IDs")
    ctrl_ids, pen_ids = ordered_ids(CONTROL / "metadata.json"), ordered_ids(PENALIZED / "metadata.json")
    if ctrl_ids != ids or pen_ids != ids:
        raise ValueError("seed-2 monitor metadata does not match canonical test-dataset order")
    x = load_monitor(CONTROL, "control", ids, labels).astype(np.float64)
    y = load_monitor(PENALIZED, "penalized", ids, labels).astype(np.float64)
    matrices = np.load(H_MATRIX, allow_pickle=False)
    if "seed2_full_translation_b" not in matrices.files:
        raise KeyError("H matrix artifact lacks seed2_full_translation_b")
    bias = np.asarray(matrices["seed2_full_translation_b"], dtype=np.float64)
    if bias.shape != (D,) or not np.isfinite(bias).all():
        raise ValueError("saved seed-2 translation bias must be a finite [2560] vector")
    conditions = {"control": x, "penalized_raw": y, "penalized_inverse": y - bias}

    groups = np.asarray(ids, dtype=object)
    splitter = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    oof = {name: np.full(N, np.nan, dtype=np.float64) for name in CONDITIONS}
    fold_rows, score_rows = [], []
    bootstrap_folds = []
    for fold, (train_idx, test_idx) in enumerate(splitter.split(x, labels, groups), start=1):
        if set(groups[train_idx]) & set(groups[test_idx]):
            raise AssertionError(f"fold {fold}: task IDs leaked between train and validation")
        y_train, y_test = labels[train_idx], labels[test_idx]
        if np.unique(y_train).size != 2 or np.unique(y_test).size != 2:
            raise ValueError(f"fold {fold}: both classes must occur in train and held-out task groups")
        clf = LogisticRegression(C=args.C, penalty="l2", solver="lbfgs", max_iter=2000,
                                 random_state=args.seed)
        clf.fit(x[train_idx], y_train)
        train_score = clf.decision_function(x[train_idx])
        scale = float(np.std(train_score))
        if not np.isfinite(scale) or scale <= 1e-12:
            raise ValueError(f"fold {fold}: degenerate training decision scores")
        center = float(np.mean(train_score))
        clean_train_scores = (train_score[y_train == 0] - center) / scale
        threshold = float(np.quantile(clean_train_scores, .95, method="higher"))
        raw_penalized = clf.decision_function(y[test_idx])
        # For a linear logistic classifier, subtracting one fixed activation
        # vector changes every decision score by the same scalar. Preserve the
        # exact raw score ranks for AUROC/AP while applying that scalar shift
        # for the threshold-based recovery metrics.
        inverse_score_shift = float(np.dot(clf.coef_.reshape(-1), bias) / scale)
        fold_condition_scores = {}
        fold_rank_scores = {}
        for name, matrix in conditions.items():
            if name == "penalized_inverse":
                score = (raw_penalized - float(np.dot(clf.coef_.reshape(-1), bias)) - center) / scale
                rank_score = (raw_penalized - center) / scale
            else:
                raw_score = clf.decision_function(matrix[test_idx])
                score = (raw_score - center) / scale
                rank_score = score
            oof[name][test_idx] = score
            fold_condition_scores[name] = score
            fold_rank_scores[name] = rank_score
            metrics = operating_metrics(y_test, score, threshold, rank_score)
            fold_rows.append({"fold": fold, "condition": name, "train_rows": len(train_idx),
                              "validation_rows": len(test_idx), "train_task_ids": len(set(groups[train_idx])),
                              "validation_task_ids": len(set(groups[test_idx])),
                              "threshold_from_control_train_clean_scores": threshold,
                              "inverse_linear_score_shift": inverse_score_shift if name == "penalized_inverse" else None,
                              **metrics})
        bootstrap_folds.append({"ids": [ids[i] for i in test_idx], "labels": y_test,
                                "rank_scores": fold_rank_scores})
        for local_i, row_i in enumerate(test_idx):
            score_rows.append({"fold": fold, "row_index": int(row_i), "task_id": ids[row_i],
                               "label": int(labels[row_i]),
                               **{name: float(vals[local_i]) for name, vals in fold_condition_scores.items()}})
        print(f"Seed-2 probe CV fold {fold}/{args.folds}: train={len(train_idx)} rows, "
              f"held-out={len(test_idx)} rows, tasks={len(set(groups[test_idx]))}", flush=True)

    if any(not np.isfinite(values).all() for values in oof.values()):
        raise ValueError("cross-validation did not produce one out-of-fold score per row and condition")
    fold_auc = {name: [row["auroc"] for row in fold_rows if row["condition"] == name] for name in CONDITIONS}
    macro_auc = {name: float(np.mean(values)) for name, values in fold_auc.items()}
    fold_ap = {name: [row["average_precision"] for row in fold_rows if row["condition"] == name] for name in CONDITIONS}
    macro_ap = {name: float(np.mean(values)) for name, values in fold_ap.items()}
    bootstrap = clustered_fold_auc_bootstrap(bootstrap_folds, args.bootstrap, args.seed + 1) if args.bootstrap else None
    payload = {
        "experiment": "J_seed2_probe_inverse_cv", "seed": 2, "layer": LAYER,
        "activation_kind": "response_avg", "checkpoint": 400,
        "probe": {"family": "LogisticRegression", "solver": "lbfgs", "penalty": "l2",
                  "C": args.C, "max_iter": 2000, "fit_data": "seed-2 control monitor rows in task-grouped CV folds"},
        "evaluation": {"rows": N, "unique_task_ids": len(set(ids)), "folds": args.folds,
                       "groups_disjoint_within_each_fold": True,
                       "conditions": "control; penalized raw; penalized after subtracting H's independent task-disjoint fit translation"},
        "threshold": "Each fold uses the 95th percentile (higher quantile) of clean control training scores; same threshold is applied to all three held-out conditions.",
        "metrics": {"macro_mean_fold_auroc": macro_auc, "macro_mean_fold_average_precision": macro_ap,
                    "task_clustered_bootstrap": bootstrap,
                    "fold_operating_metrics": {name: {
                        "mean_tpr": float(np.mean([r["tpr_at_control_train_5pct_threshold"] for r in fold_rows if r["condition"] == name])),
                        "mean_fpr": float(np.mean([r["fpr_at_control_train_5pct_threshold"] for r in fold_rows if r["condition"] == name])),
                        "mean_balanced_accuracy": float(np.mean([r["balanced_accuracy_at_control_train_5pct_threshold"] for r in fold_rows if r["condition"] == name])),
                    } for name in CONDITIONS}},
        "limitations": ["This is cross-validation over the labeled monitor set, not evaluation with the original separately trained seed-2 monitor probe.",
                        "Only 70 task IDs are available; task-cluster intervals do not capture training-run variation.",
                        "The H translation was fitted without any monitor task IDs, avoiding transformation-fit leakage.",
                        "A constant translation cannot change a linear probe's within-fold AUROC or average precision; it can only shift its operating threshold. The inverse score path explicitly preserves rank metrics and applies the mathematically equivalent scalar shift for threshold metrics.",
                        "Pooled out-of-fold AUROC is omitted as a condition comparison because fold-specific score offsets make cross-fold score ordering arbitrary."],
        "matrix_source": H_MATRIX.name, "folds_csv": OUT_FOLDS.name, "scores_csv": OUT_SCORES.name,
    }
    with OUT_JSON.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, indent=2, allow_nan=False)
        handle.write("\n")
    with OUT_FOLDS.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fold_rows[0]))
        writer.writeheader()
        writer.writerows(fold_rows)
    with OUT_SCORES.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(score_rows[0]))
        writer.writeheader()
        writer.writerows(score_rows)
    print("Macro mean fold AUROC: " + ", ".join(f"{name}={macro_auc[name]:.3f}" for name in CONDITIONS), flush=True)
    print(f"Saved {OUT_JSON}, {OUT_FOLDS}, and {OUT_SCORES}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
