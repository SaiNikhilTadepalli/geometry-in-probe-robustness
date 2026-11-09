"""Audit and evaluate task-disjoint translation inverses from experiment H.

The script independently refits the full-space translation on the same
task-disjoint holdout rows used by H, verifies the saved bias, checks paired
step-0 activations, and measures whether subtracting the fitted bias from
penalized monitor activations reduces their distance to control. Evaluation is
on the 70 monitor task IDs excluded from fitting. No labels or probe are used.

Run: ``python experiments/i_translation_inverse_audit.py``. It reads existing
H matrices and writes new I-prefixed audit artifacts without overwriting.

I compares seed 1 (the combined root) against seed 2 (``root/seed_2``), so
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

from common import (CTRL, CTRL_TEST, DATA, ENDPOINT_STEP, LAYERS, MONITOR, PEN, RESULTS,
                    activation_path, load_json, load_labels,
                    load_monitor_pair, load_tensor, monitor_file)


SEED2 = DATA / "seed_2"
RUNS = {
    1: (CTRL, PEN,
        CTRL_TEST,
        DATA / "evaded_probe_penalized" / "monitor_test_acts" / ENDPOINT_STEP),
    2: (SEED2 / "control" / "activations",
        SEED2 / "evaded_probe_penalized" / "activations",
        SEED2 / "control" / "monitor_test_acts" / ENDPOINT_STEP,
        SEED2 / "evaded_probe_penalized" / "monitor_test_acts" / ENDPOINT_STEP),
}
LAYER_INDEX, KIND, STEP, DIM, N_HOLDOUT, N_TEST = LAYERS.index(22), "response_avg", 400, 2560, 704, 898
H_MATRIX = RESULTS / "H_task_disjoint_geometry.matrices.npz"
OUT_JSON = RESULTS / "I_translation_inverse_audit.json"
OUT_CSV = RESULTS / "I_translation_inverse_audit.csv"
OUT_NPZ = RESULTS / "I_translation_inverse_audit.matrices.npz"


def read_ids(path: Path, n: int) -> list[str]:
    """Read ordered row IDs and check the saved layer contract."""
    if not path.is_file():
        raise FileNotFoundError(path)
    data = load_json(path)
    ids = data.get("sample_ids")
    if not isinstance(ids, list) or len(ids) != n or data.get("layers") != LAYERS:
        raise ValueError(f"{path}: expected {n} sample IDs and layers {LAYERS}")
    return [str(item) for item in ids]


def paired_monitor(seed: int, ids: list[str], labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Load correctly ordered monitor arrays, retaining source bfloat16 precision."""
    if seed == 1:
        x, y, saved_labels = load_monitor_pair(KIND, 22)
        if not np.array_equal(saved_labels, labels):
            raise ValueError("seed-1 monitor labels disagree with canonical labels")
        pen_dir = RUNS[seed][3]
        meta_path = pen_dir / "metadata.json"
        if meta_path.exists() and read_ids(meta_path, N_TEST) != ids:
            raise ValueError("seed-1 penalized monitor IDs differ from canonical test order")
        return x, y
    _, _, cdir, pdir = RUNS[seed]
    out = []
    for name, folder in (("control", cdir), ("penalized", pdir)):
        saved_ids = read_ids(folder / "metadata.json", N_TEST)
        if saved_ids != ids:
            raise ValueError(f"seed-2 {name} monitor IDs differ from canonical test order")
        path = folder / f"acts_{KIND}.pt"
        tensor = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(tensor, torch.Tensor) or tuple(tensor.shape) != (len(LAYERS), N_TEST, DIM):
            raise ValueError(f"{path}: expected [{len(LAYERS)}, {N_TEST}, {DIM}] tensor")
        if tensor.dtype != torch.bfloat16 or not bool(torch.isfinite(tensor).all()):
            raise ValueError(f"{path}: expected finite bfloat16 activations")
        label_path = folder / "labels.pt"
        if label_path.exists():
            stored = torch.load(label_path, map_location="cpu", weights_only=True)
            if not isinstance(stored, torch.Tensor) or not np.array_equal(
                    stored.reshape(-1).to(torch.int64).numpy(), labels):
                raise ValueError(f"{label_path}: labels differ from canonical labels")
        out.append(tensor[LAYER_INDEX].float().numpy())
    return out[0], out[1]


def task_bootstrap_ci(row_error: np.ndarray, row_drift: np.ndarray,
                      ids: list[str], draws: int, seed: int) -> list[float] | None:
    """Compute drift-removed confidence bounds by resampling whole task IDs."""
    if draws <= 0:
        return None
    unique = list(dict.fromkeys(ids))
    groups = [np.flatnonzero(np.asarray(ids, dtype=object) == task) for task in unique]
    err_sums = np.asarray([row_error[g].sum() for g in groups], dtype=np.float64)
    drift_sums = np.asarray([row_drift[g].sum() for g in groups], dtype=np.float64)
    rng = np.random.default_rng(seed)
    sample = rng.integers(0, len(unique), (draws, len(unique)))
    score = 1 - err_sums[sample].sum(1) / np.maximum(drift_sums[sample].sum(1), 1e-24)
    return [float(x) for x in np.quantile(score, [.025, .975])]


def compare_bias(x: np.ndarray, y: np.ndarray, bias: np.ndarray,
                 ids: list[str], n_boot: int, seed: int) -> dict:
    """Compare raw drift with the same held-out translation and its inverse."""
    delta = y - x
    mean_delta = delta.mean(axis=0, dtype=np.float64)
    bias64 = np.asarray(bias, dtype=np.float64)
    raw_sq = np.sum(delta.astype(np.float64) ** 2, axis=1)
    corrected = delta.astype(np.float64) - bias64
    corrected_sq = np.sum(corrected ** 2, axis=1)
    raw_total, corrected_total = float(raw_sq.sum()), float(corrected_sq.sum())
    fit_norm = float(np.linalg.norm(bias64))
    eval_mean_norm = float(np.linalg.norm(mean_delta))
    denom = fit_norm * eval_mean_norm
    cos = float(np.dot(bias64, mean_delta) / denom) if denom > 1e-24 else None
    constant_fraction = float(np.dot(mean_delta, mean_delta) / max(raw_total / len(delta), 1e-24))
    row_norm_x = np.linalg.norm(x.astype(np.float64), axis=1)
    row_norm_y = np.linalg.norm(y.astype(np.float64), axis=1)
    return {
        "rows": int(len(x)), "task_ids": len(set(ids)),
        "raw_relative_drift_norm": float(np.linalg.norm(delta) / max(np.linalg.norm(x), 1e-24)),
        "raw_drift_energy": raw_total,
        "translation_drift_explained": float(1 - corrected_total / max(raw_total, 1e-24)),
        "translation_drift_explained_task_bootstrap_ci95": task_bootstrap_ci(
            corrected_sq, raw_sq, ids, n_boot, seed),
        "fit_bias_l2_norm": fit_norm,
        "monitor_mean_displacement_l2_norm": eval_mean_norm,
        "fit_bias_to_monitor_mean_norm_ratio": float(fit_norm / max(eval_mean_norm, 1e-24)),
        "fit_bias_monitor_mean_cosine": cos,
        "monitor_mean_displacement_energy_fraction": constant_fraction,
        "monitor_mean_residual_after_inverse_l2_norm": float(np.linalg.norm(mean_delta - bias64)),
        "control_mean_row_norm": float(row_norm_x.mean()),
        "penalized_mean_row_norm": float(row_norm_y.mean()),
        "control_feature_std_l2": float(np.linalg.norm(x.astype(np.float64).std(axis=0))),
        "penalized_feature_std_l2": float(np.linalg.norm(y.astype(np.float64).std(axis=0))),
    }


def main() -> int:
    for path in (H_MATRIX, OUT_JSON, OUT_CSV, OUT_NPZ):
        if path.exists() and path != H_MATRIX:
            raise FileExistsError(f"audit output already exists: {path}")
    if not H_MATRIX.is_file():
        raise FileNotFoundError(f"run experiments/h_task_disjoint_geometry.py first: {H_MATRIX}")
    labels = load_labels()
    dataset = load_json(monitor_file("test_dataset.json"))
    if len(dataset) != N_TEST:
        raise ValueError(f"canonical monitor dataset must contain {N_TEST} rows")
    test_ids = [str(row.get("id")) for row in dataset]
    if len(labels) != len(test_ids) or any(i in ("None", "") for i in test_ids):
        raise ValueError("canonical test IDs and labels are malformed or misaligned")
    test_tasks = set(test_ids)
    matrices = np.load(H_MATRIX, allow_pickle=False)
    rows, report, saved = [], {}, {}
    for seed in (1, 2):
        ctrl_dir, pen_dir, _, _ = RUNS[seed]
        ids_x, ids_y = read_ids(ctrl_dir / "metadata.json", N_HOLDOUT), read_ids(pen_dir / "metadata.json", N_HOLDOUT)
        if ids_x != ids_y:
            raise ValueError(f"seed {seed}: holdout pair IDs differ")
        xall = load_tensor(activation_path(ctrl_dir, STEP, KIND))[LAYER_INDEX]
        yall = load_tensor(activation_path(pen_dir, STEP, KIND))[LAYER_INDEX]
        if xall.shape != (N_HOLDOUT, DIM) or yall.shape != xall.shape:
            raise ValueError(f"seed {seed}: holdout activation shapes are unexpected")
        keep = np.asarray([sample_id not in test_tasks for sample_id in ids_x])
        if not keep.any() or set(test_tasks) - set(ids_x):
            raise ValueError(f"seed {seed}: invalid or empty task-disjoint holdout split")
        xfit, yfit = xall[keep].astype(np.float64), yall[keep].astype(np.float64)
        fit_bias = (yfit - xfit).mean(axis=0)
        key = f"seed{seed}_full_translation_b"
        if key not in matrices.files:
            raise KeyError(f"H matrix archive lacks {key}")
        stored_bias = np.asarray(matrices[key], dtype=np.float64)
        if stored_bias.shape != (DIM,) or not np.isfinite(stored_bias).all():
            raise ValueError(f"{key} must be a finite vector of length {DIM}")
        if not np.allclose(stored_bias, fit_bias, rtol=2e-5, atol=2e-7):
            raise ValueError(f"seed {seed}: saved H translation differs from independent task-disjoint refit")

        # Paired step-0 activations should represent the same base checkpoint.
        x0 = load_tensor(activation_path(ctrl_dir, 0, KIND))[LAYER_INDEX]
        y0 = load_tensor(activation_path(pen_dir, 0, KIND))[LAYER_INDEX]
        step0_delta = y0.astype(np.float64) - x0.astype(np.float64)
        step0 = {"relative_paired_drift": float(np.linalg.norm(step0_delta) /
                                                   max(np.linalg.norm(x0), 1e-24)),
                 "mean_displacement_l2_norm": float(np.linalg.norm(step0_delta.mean(axis=0))),
                 "max_absolute_coordinate_difference": float(np.max(np.abs(step0_delta)))}

        xeval, yeval = paired_monitor(seed, test_ids, labels)
        metrics = compare_bias(xeval, yeval, stored_bias, test_ids, 2000, 9500 + seed)
        eval_mean = (yeval.astype(np.float64) - xeval.astype(np.float64)).mean(axis=0)
        metrics["independent_fit_bias_max_abs_difference"] = float(np.max(np.abs(fit_bias - stored_bias)))
        metrics["fit_bias_to_eval_mean_cosine"] = metrics["fit_bias_monitor_mean_cosine"]
        metrics["fit_bias_directional_projection_fraction"] = float(
            np.dot(fit_bias, eval_mean) / max(np.dot(eval_mean, eval_mean), 1e-24))
        metrics["step0_pairing"] = step0
        report[str(seed)] = metrics
        rows.append({"seed": seed, **{k: v for k, v in metrics.items() if not isinstance(v, (dict, list))}})
        saved[f"seed{seed}_task_disjoint_fit_bias"] = stored_bias
        saved[f"seed{seed}_monitor_mean_displacement"] = eval_mean
        print(f"Seed {seed}: translation removes {metrics['translation_drift_explained']:.3%} of monitor drift; "
              f"fit/eval mean cosine={metrics['fit_bias_monitor_mean_cosine']}", flush=True)

    payload = {
        "experiment": "I_translation_inverse_audit",
        "source": "H task-disjoint full-space translation; independently refit and checked against saved matrix",
        "evaluation": "seed-specific monitor activations, with task IDs excluded from fitting",
        "inverse": "subtract the fitted control-to-penalized translation vector from penalized activations",
        "bootstrap": "2,000 resamples of whole monitor task IDs; intervals describe task variation, not training-seed variation",
        "step0_check_note": "A non-negligible paired step-0 difference indicates the two runs did not start from identical saved activations and needs investigation.",
        "seeds": report,
        "artifacts": {"matrix_file": OUT_NPZ.name, "csv_file": OUT_CSV.name},
    }
    with OUT_NPZ.open("xb") as handle:
        np.savez_compressed(handle, **saved)
    with OUT_JSON.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, indent=2, allow_nan=False)
        handle.write("\n")
    with OUT_CSV.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {OUT_JSON}, {OUT_CSV}, and {OUT_NPZ}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
