"""Evaluate seed-matched activation maps on task IDs excluded from fitting.

For each seed, fit maps from step-400 layer-22 response-average holdout
activations after excluding every task ID used by the canonical monitor test
set. Evaluate the fitted maps on that run's monitor activations. Since 2,560
features exceed the number of fitting rows, rotation and affine candidates are
fit only in top-PC subspaces of the control fit activations; the complement is
left unchanged. A full-space translation is included as a low-variance
baseline. Task bootstrap intervals and task-block shuffled-pair controls are
reported. This is geometry-only and does not need a seed-2-trained probe.

Run: ``python experiments/h_task_disjoint_geometry.py``. Outputs are
H_task_disjoint_geometry.json/.csv/.matrices.npz and are never overwritten.

H compares seed 1 (the combined root) against seed 2 (``root/seed_2``), so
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
from pathlib import Path

import numpy as np
import torch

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

from common import (CTRL, CTRL_TEST, DATA, ENDPOINT_STEP, LAYERS, LIGHT, MONITOR, PEN,
                    RESULTS, activation_path, load_json, load_labels, load_monitor_pair,
                    load_tensor, monitor_file, write_csv, write_json)
from detection.models import fit_map


SEED2 = DATA / "seed_2"
RUNS = {
    1: (CTRL, PEN, CTRL_TEST, DATA / "evaded_probe_penalized" / "monitor_test_acts" / ENDPOINT_STEP),
    2: (SEED2 / "control" / "activations",
        SEED2 / "evaded_probe_penalized" / "activations",
        SEED2 / "control" / "monitor_test_acts" / ENDPOINT_STEP,
        SEED2 / "evaded_probe_penalized" / "monitor_test_acts" / ENDPOINT_STEP),
}
LAYER, KIND, STEP = 22, "response_avg", 400
N_HOLDOUT, N_MONITOR, DIM = 704, 898, 2560
DEFAULT_RANKS = (32, 64, 128, 256)
MAPS = ("translation", "orthogonal", "rigid", "affine")
OUT = RESULTS / "H_task_disjoint_geometry"


def metadata_ids(path: Path, expected: int) -> list[str]:
    """Read ordered IDs and layer metadata, failing on missing or malformed data."""
    if not path.is_file():
        raise FileNotFoundError(path)
    meta = load_json(path)
    ids = meta.get("sample_ids")
    if not isinstance(ids, list) or len(ids) != expected:
        raise ValueError(f"{path}: expected {expected} ordered sample_ids")
    if meta.get("layers") != LAYERS:
        raise ValueError(f"{path}: layers metadata must be {LAYERS}")
    if any(value is None or str(value) == "" for value in ids):
        raise ValueError(f"{path}: sample_ids may not be empty")
    return [str(value) for value in ids]


def get_holdout(seed: int) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Load internally aligned control/penalized holdout arrays for a seed."""
    ctrl_dir, pen_dir, _, _ = RUNS[seed]
    ids_c = metadata_ids(ctrl_dir / "metadata.json", N_HOLDOUT)
    ids_p = metadata_ids(pen_dir / "metadata.json", N_HOLDOUT)
    if ids_c != ids_p:
        raise ValueError(f"seed {seed}: paired holdout sample ID order differs")
    index = LAYERS.index(LAYER)
    x_all = load_tensor(activation_path(ctrl_dir, STEP, KIND))
    y_all = load_tensor(activation_path(pen_dir, STEP, KIND))
    expected = (len(LAYERS), N_HOLDOUT, DIM)
    if x_all.shape != expected or y_all.shape != expected:
        raise ValueError(f"seed {seed}: expected paired tensors shaped {expected}, got {x_all.shape}, {y_all.shape}")
    return x_all[index], y_all[index], ids_c


def get_monitor(seed: int, canonical_ids: list[str], labels: np.ndarray
                ) -> tuple[np.ndarray, np.ndarray]:
    """Load monitor activations preserving bfloat16 values until float conversion."""
    _, _, cdir, pdir = RUNS[seed]
    index = LAYERS.index(LAYER)
    arrays = []
    for name, directory in (("control", cdir), ("penalized", pdir)):
        ids = metadata_ids(directory / "metadata.json", N_MONITOR)
        if ids != canonical_ids:
            raise ValueError(f"seed {seed} {name}: monitor IDs differ from canonical dataset order")
        path = directory / f"acts_{KIND}.pt"
        tensor = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(tensor, torch.Tensor) or tuple(tensor.shape) != (len(LAYERS), N_MONITOR, DIM):
            raise ValueError(f"{path}: expected tensor [{len(LAYERS)}, {N_MONITOR}, {DIM}]")
        if tensor.dtype != torch.bfloat16:
            raise ValueError(f"{path}: expected saved bfloat16 precision, got {tensor.dtype}")
        if not bool(torch.isfinite(tensor).all()):
            raise ValueError(f"{path}: contains NaN or infinity")
        label_path = directory / "labels.pt"
        if label_path.exists():
            saved = torch.load(label_path, map_location="cpu", weights_only=True)
            if not isinstance(saved, torch.Tensor) or not np.array_equal(
                    saved.reshape(-1).to(torch.int64).numpy(), labels):
                raise ValueError(f"{label_path}: labels/order differ from canonical test labels")
        arrays.append(tensor[index].float().numpy())
    return arrays[0], arrays[1]


def task_blocks(ids: list[str]) -> tuple[list[str], list[np.ndarray]]:
    """Return task IDs and row indices relative to the provided row sequence."""
    unique = list(dict.fromkeys(ids))
    blocks = [np.flatnonzero(np.asarray(ids, dtype=object) == task) for task in unique]
    sizes = {len(block) for block in blocks}
    if not unique or 0 in sizes:
        raise ValueError("task grouping is empty or malformed")
    return unique, blocks


def metric_rows(x: np.ndarray, y: np.ndarray, pred: np.ndarray, ids: list[str],
                n_boot: int, seed: int) -> dict:
    """Compute full-space errors and a cluster bootstrap CI for drift explained."""
    err = np.sum((y - pred) ** 2, axis=1, dtype=np.float64)
    identity = np.sum((y - x) ** 2, axis=1, dtype=np.float64)
    total, drift = float(err.sum()), float(identity.sum())
    tss = float(np.sum((y - y.mean(axis=0)) ** 2, dtype=np.float64))
    result = {"r2": float(1 - total / max(tss, 1e-24)),
              "drift_explained": float(1 - total / max(drift, 1e-24)),
              "residual_rmse_per_coordinate": float(np.sqrt(total / (len(y) * y.shape[1]))),
              "drift_explained_task_bootstrap_ci95": None}
    unique, blocks = task_blocks(ids)
    if n_boot and len(unique) >= 2:
        map_sums = np.asarray([err[b].sum() for b in blocks], dtype=np.float64)
        id_sums = np.asarray([identity[b].sum() for b in blocks], dtype=np.float64)
        rng = np.random.default_rng(seed)
        draw = rng.integers(0, len(unique), size=(n_boot, len(unique)))
        values = 1 - map_sums[draw].sum(1) / np.maximum(id_sums[draw].sum(1), 1e-24)
        result["drift_explained_task_bootstrap_ci95"] = [float(v) for v in np.quantile(values, [.025, .975])]
    return result


def evaluate_subspace(xfit, yfit, xeval, yeval, center, basis, test_ids,
                      ridge, bootstrap, seed):
    """Fit all map families in one PC space; evaluate as full-space corrections."""
    zx, zy = (xfit - center) @ basis, (yfit - center) @ basis
    ze = (xeval - center) @ basis
    records, maps = [], {}
    for name in MAPS:
        model = fit_map(name, zx, zy, ridge=ridge)
        pred = xeval + (model.apply(ze) - ze) @ basis.T
        record = {"map": name, **metric_rows(xeval, yeval, pred, test_ids, bootstrap, seed)}
        record["latent_map_condition_number"] = None if model.W is None else float(np.linalg.cond(model.W))
        records.append(record)
        maps[name + "_W"] = np.eye(basis.shape[1]) if model.W is None else model.W
        maps[name + "_b"] = np.zeros(basis.shape[1]) if model.b is None else model.b
    return records, maps


def permute_task_blocks(yfit: np.ndarray, blocks: list[np.ndarray], rng) -> np.ndarray:
    """Shuffle paired penalized task blocks as units, retaining within-task order."""
    if len({len(block) for block in blocks}) != 1:
        raise ValueError("task-block shuffle requires the same row count for every fit task")
    out = yfit.copy()
    order = rng.permutation(len(blocks))
    for target, source in enumerate(order):
        out[blocks[target]] = yfit[blocks[source]]
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ranks", nargs="+", type=int, default=list(DEFAULT_RANKS))
    parser.add_argument("--null-refits", type=int, default=19,
                        help="task-block permutation refits; default 19 gives p-value resolution 0.05")
    parser.add_argument("--bootstrap", type=int, default=1000,
                        help="task-cluster bootstrap draws for the 70 held-out task IDs")
    parser.add_argument("--ridge", type=float, default=LIGHT.ridge)
    parser.add_argument("--data-dir", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--results-dir", type=Path, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if not args.ranks or any(k < 1 for k in args.ranks) or args.null_refits < 0 or args.bootstrap < 0 or args.ridge < 0:
        parser.error("ranks must be positive and null-refits, bootstrap, ridge must be nonnegative")
    outputs = [OUT.with_suffix(".json"), OUT.with_suffix(".csv"), OUT.with_suffix(".matrices.npz")]
    if any(path.exists() for path in outputs):
        raise FileExistsError(f"H outputs already exist; move/archive them before rerunning: {outputs}")

    labels = load_labels()
    dataset = load_json(monitor_file("test_dataset.json"))
    if len(dataset) != N_MONITOR:
        raise ValueError(f"canonical test dataset must have {N_MONITOR} rows")
    test_ids = [str(row.get("id")) for row in dataset]
    if any(value in ("None", "") for value in test_ids):
        raise ValueError("canonical test dataset has missing task IDs")
    test_tasks = set(test_ids)
    if len(labels) != len(test_ids):
        raise ValueError("canonical labels and test rows are not aligned")

    rows, seed_reports, matrices = [], {}, {}
    for seed in (1, 2):
        print(f"H seed {seed}: loading and validating paired activations", flush=True)
        xall, yall, holdout_ids = get_holdout(seed)
        fit_mask = np.asarray([task not in test_tasks for task in holdout_ids], dtype=bool)
        fit_ids = [task for task, keep in zip(holdout_ids, fit_mask) if keep]
        fit_tasks, fit_blocks = task_blocks(fit_ids)
        fit_sizes = {len(block) for block in fit_blocks}
        if len(fit_sizes) != 1:
            raise ValueError(f"seed {seed}: fit task IDs have unequal row counts {sorted(fit_sizes)}")
        if not set(holdout_ids).issuperset(test_tasks):
            raise ValueError(f"seed {seed}: some monitor task IDs are absent from holdout metadata")
        xfit, yfit = xall[fit_mask], yall[fit_mask]
        _, _, cdir, pdir = RUNS[seed]
        for run_name, monitor_dir in (("control", cdir), ("penalized", pdir)):
            metadata_path = monitor_dir / "metadata.json"
            # The original shared seed-1 control monitor tensors predate
            # run-local metadata. Their canonical ordering is the row order of
            # monitors/in_domain_step_400/test_dataset.json. If metadata is
            # supplied, validate it; seed-2 runs require explicit metadata.
            if metadata_path.exists():
                if metadata_ids(metadata_path, N_MONITOR) != test_ids:
                    raise ValueError(f"seed {seed} {run_name}: monitor metadata differs from canonical row order")
            elif seed != 1 or run_name != "control":
                raise FileNotFoundError(f"seed {seed} {run_name}: required monitor metadata missing: {metadata_path}")
        if seed == 1:
            xeval, yeval, loaded_labels = load_monitor_pair(KIND, LAYER)
            if not np.array_equal(loaded_labels, labels):
                raise ValueError("seed-1 monitor labels differ from canonical labels")
        else:
            xeval, yeval = get_monitor(seed, test_ids, labels)
        eval_tasks = len(set(test_ids))
        print(f"H seed {seed}: fitting on {len(fit_tasks)} disjoint tasks/{len(xfit)} rows; "
              f"testing on {eval_tasks} tasks/{len(xeval)} rows", flush=True)

        # Full-space translation is identifiable without estimating a dense map.
        trans = fit_map("translation", xfit, yfit, ridge=args.ridge)
        base_record = {"seed": seed, "subspace_rank": "full", "map": "translation",
                       "fit_rows": len(xfit), "fit_tasks": len(fit_tasks),
                       "evaluation_rows": len(xeval), "evaluation_tasks": eval_tasks,
                       **metric_rows(xeval, yeval, trans.apply(xeval), test_ids, args.bootstrap, 9100 + seed)}
        base_record["latent_map_condition_number"] = 1.0
        seed_rows = [base_record]
        matrices[f"seed{seed}_full_translation_b"] = trans.b

        # PCA is trained only on control fit rows. Thin SVD avoids a 2560x2560 covariance eigensolve.
        center = xfit.mean(axis=0)
        _, singular, vt = np.linalg.svd(xfit - center, full_matrices=False)
        # Centering imposes one exact linear dependency, so the rank cannot
        # exceed n_fit - 1 even when float32 source values leave tiny residuals.
        rank_cap = min(xfit.shape[0] - 1, xfit.shape[1])
        numerical_rank = min(rank_cap, int(np.sum(
            singular > max(float(singular[0]) * 1e-8, 1e-12))))
        ranks = sorted({min(k, numerical_rank) for k in args.ranks})
        if not ranks or ranks[0] < 1:
            raise ValueError(f"seed {seed}: no usable PCA directions")
        maxrank = max(ranks)
        basis_max = vt[:maxrank].T
        matrices[f"seed{seed}_center"] = center
        matrices[f"seed{seed}_basis"] = basis_max
        rank_info = {str(k): {"last_singular_value": float(singular[k - 1]),
                              "explained_variance_fraction": float(np.sum(singular[:k] ** 2) / np.sum(singular ** 2))}
                      for k in ranks}
        for k in ranks:
            basis = basis_max[:, :k]
            fitted, saved = evaluate_subspace(xfit, yfit, xeval, yeval, center, basis,
                                              test_ids, args.ridge, args.bootstrap, 9200 + seed * 100 + k)
            for record in fitted:
                record.update(seed=seed, subspace_rank=k, fit_rows=len(xfit), fit_tasks=len(fit_tasks),
                              evaluation_rows=len(xeval), evaluation_tasks=eval_tasks)
                seed_rows.append(record)
                matrices[f"seed{seed}_k{k}_{record['map']}_W"] = saved[record["map"] + "_W"]
                matrices[f"seed{seed}_k{k}_{record['map']}_b"] = saved[record["map"] + "_b"]
            print(f"H seed {seed}: fitted/evaluated rank {k}", flush=True)

        null_best = []
        null_scores = {(k, name): [] for k in ranks for name in MAPS}
        null_scores[("full", "translation")] = []
        if args.null_refits:
            rng = np.random.default_rng(8100 + seed)
            for iteration in range(args.null_refits):
                yshuf = permute_task_blocks(yfit, fit_blocks, rng)
                # Include the full-space translation in the same selection
                # adjustment as the PCA-subspace candidates.
                shuffled_translation = fit_map("translation", xfit, yshuf, ridge=args.ridge)
                translation_score = metric_rows(
                    xeval, yeval, shuffled_translation.apply(xeval), test_ids, 0, 0
                )["drift_explained"]
                null_scores[("full", "translation")].append(float(translation_score))
                scores = [float(translation_score)]
                for k in ranks:
                    basis = basis_max[:, :k]
                    fitted, _ = evaluate_subspace(xfit, yshuf, xeval, yeval, center, basis,
                                                  test_ids, args.ridge, 0, seed=0)
                    for record in fitted:
                        score = float(record["drift_explained"])
                        null_scores[(k, record["map"])].append(score)
                        scores.append(score)
                null_best.append(max(scores))
                print(f"H seed {seed}: task-block null {iteration + 1}/{args.null_refits}", flush=True)
        best_observed = max(float(record["drift_explained"]) for record in seed_rows)
        adjusted_p = (1 + sum(value >= best_observed for value in null_best)) / (len(null_best) + 1) if null_best else None
        for record in seed_rows:
            record["map_rank_shuffle_p_value"] = None
            null_key = (record["subspace_rank"], record["map"])
            if null_key in null_scores:
                values = null_scores[null_key]
                if values:
                    record["map_rank_shuffle_p_value"] = float(
                        (1 + sum(value >= record["drift_explained"] for value in values)) / (len(values) + 1))
            record["selection_adjusted_best_shuffle_p_value"] = float(adjusted_p) if adjusted_p is not None else None
            rows.append(record)
        seed_reports[str(seed)] = {
            "fit": {"rows": len(xfit), "unique_task_ids": len(fit_tasks), "rows_per_task_id": next(iter(fit_sizes)),
                    "excluded_monitor_task_rows": int((~fit_mask).sum()), "excluded_monitor_task_ids": len(test_tasks),
                    "holdout_unique_task_ids": len(set(holdout_ids)), "pca_numerical_rank": numerical_rank,
                    "pca_rank_details": rank_info},
            "evaluation": {"rows": len(xeval), "unique_task_ids": eval_tasks,
                           "relative_drift": float(np.linalg.norm(yeval - xeval) / max(np.linalg.norm(xeval), 1e-12))},
            "selection_adjusted_shuffle": {"n_refits": len(null_best),
                "minimum_resolvable_p": 1 / (len(null_best) + 1) if null_best else None,
                "observed_best_drift_explained": best_observed, "p_value": adjusted_p,
                "tested_map_rank_models_per_refit": 1 + len(ranks) * len(MAPS)},
        }
        print(f"H seed {seed}: done; best drift explained={best_observed:.4f}; adjusted p={adjusted_p}", flush=True)

    payload = {"experiment": "H_task_disjoint_geometry", "analysis_version": "v1",
        "layer": LAYER, "activation_kind": KIND, "step": STEP,
        "fit_rule": "fit on holdout rows whose task IDs are absent from all canonical monitor-test task IDs",
        "evaluation_rule": "evaluate on each seed's aligned 898-row monitor set (70 task IDs)",
        "subspace_map_definition": "For z=(x-center)V, fit zhat=zW+b; apply xhat=x+(zhat-z)V.T, leaving the complement unchanged.",
        "uncertainty": "Task-ID cluster bootstrap over monitor tasks; does not estimate training-seed variation.",
        "permutation_null": "Penalized fit task blocks are reassigned as units; the selection-adjusted p-value compares the best observed drift-explained score with the best score across every shuffled candidate, including full-space translation. Because shuffling preserves the penalized mean, this null cannot distinguish a global translation from its shuffled counterpart; p=1 for a translation-dominated result is uninformative about translation itself and should be read as no evidence for additional pair-specific geometry beyond the preserved mean shift.",
        "limitations": ["Only 70 monitor task IDs are available for evaluation.",
                        "The PCA ranks are prespecified, but testing several ranks can still invite selection; use the adjusted null and report the full curve.",
                        "No probe recovery is computed; seed-2 has no seed-2-trained probe."],
        "ranks_requested": args.ranks, "ridge": args.ridge, "bootstrap_draws": args.bootstrap,
        "null_refits": args.null_refits, "seeds": seed_reports, "rows": rows,
        "matrix_file": OUT.with_suffix(".matrices.npz").name}
    # Write matrices first, with exclusive creation; helper writers also refuse overwrite.
    with outputs[2].open("xb") as handle:
        np.savez_compressed(handle, **matrices)
    write_json(outputs[0], payload)
    write_csv(outputs[1], rows)
    print(f"Saved {outputs[0]}, {outputs[1]}, and {outputs[2]}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
