"""Make a small, interpretation-first figure set for the experiment write-up.

The figures answer the project's two central questions:
1. Do compact candidate maps predict held-out paired activation drift?
2. Does applying their inverses restore a probe's detection performance?

The script reuses Experiment K's saved metrics and matrices. It additionally
summarizes out-of-fold probe margins and label-stratified movement in the first
two control-PCA directions. The PCA basis is fitted on the non-monitor holdout
tasks used for map fitting, then applied to the labeled monitor examples. It
does not refit maps, train probes, or read model checkpoints.

Run from the repository root:
    python experiments/plot_blog_evidence.py

Outputs are written to ``<results>/plots/blog_evidence``. These are explanatory
figures from the existing two-seed data, not new independent evidence.

Inputs are resolved from ``--data-dir`` (combined root, default
``<repo>/data/qwen3_rh``) and ``--results-dir`` (default ``<repo>/results``), or
the ``QWEN3_RH_DATA_DIR`` / ``QWEN3_RH_RESULTS_DIR`` environment variables. A
``seed_2`` subtree passed to ``--data-dir`` is normalized to its parent.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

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

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA

from common import MONITOR, RESULTS, load_json, load_labels
from h_task_disjoint_geometry import N_MONITOR, get_holdout, get_monitor
from plot_probe_boundary_geometry import inverse_map


ROOT = Path(__file__).resolve().parents[1]
K_JSON = RESULTS / "K_reduced_map_recovery.json"
K_MATRICES = RESULTS / "K_reduced_map_recovery.matrices.npz"
K_SCORES = RESULTS / "K_reduced_map_recovery_scores.csv"
OUT = RESULTS / "plots" / "blog_evidence"
MAPS = ("translation_full", "pca_orthogonal_k16", "pca_affine_k16",
        "delta_lowrank_k16")
RECOVERY = ("control", "penalized_raw", "translation_full",
            "pca_affine_k16", "delta_lowrank_k16")
COLORS = {"translation_full": "#277DA1", "pca_orthogonal_k16": "#F9C74F",
          "pca_affine_k16": "#9B5DE5", "delta_lowrank_k16": "#F94144",
          "penalized_raw": "#C44E52", "control": "#264653"}
LABEL_NAMES = {0: "clean", 1: "hacked"}
BOOTSTRAP_DRAWS = 2000


def load_inputs() -> tuple[dict, np.lib.npyio.NpzFile, np.ndarray,
                           list[dict[str, str]], list[str]]:
    for path in (K_JSON, K_MATRICES, K_SCORES):
        if not path.is_file():
            raise FileNotFoundError(f"missing {path}; run Experiment K first")
    report = json.loads(K_JSON.read_text(encoding="utf-8"))
    matrices = np.load(K_MATRICES, allow_pickle=False)
    labels = load_labels()
    rows = load_json(MONITOR / "test_dataset.json")
    ids = [str(row.get("id")) for row in rows]
    if len(ids) != N_MONITOR or labels.shape != (N_MONITOR,):
        matrices.close()
        raise ValueError("canonical monitor IDs or labels do not match K's expected rows")
    if any(value in ("None", "") for value in ids):
        matrices.close()
        raise ValueError("canonical monitor dataset contains a missing task ID")
    return report, matrices, labels, rows, ids


def save(fig: plt.Figure, stem: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=(0, .07, 1, .91))
    fig.savefig(OUT / f"{stem}.png", dpi=220, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_map_fit(report: dict) -> None:
    """Show a few interpretable model families instead of the full rank sweep."""
    names = list(MAPS)
    labels = ["translation", "orthogonal k=16", "affine k=16", "low-rank change k=16"]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.6), sharey=True)
    for ax, seed in zip(axes, ("1", "2")):
        geometry = report["seeds"][seed]["geometry"]
        xs, values, lower, upper = [], [], [], []
        colors = []
        for i, name in enumerate(names):
            row = geometry[name]
            value = float(row["drift_explained"])
            ci = row.get("drift_explained_task_bootstrap_ci95")
            lo, hi = (float(ci[0]), float(ci[1])) if ci else (value, value)
            xs.append(i); values.append(value)
            lower.append(max(0.0, value - lo)); upper.append(max(0.0, hi - value))
            colors.append(COLORS[name])
        ax.errorbar(xs, values, yerr=np.asarray([lower, upper]), fmt="none",
                    ecolor="#333333", capsize=4, linewidth=1.2)
        ax.scatter(xs, values, c=colors, s=75, zorder=3)
        ax.axhline(0, color="#333333", linestyle="--", linewidth=1,
                   label="no-change baseline")
        ax.set_xticks(xs, labels, rotation=28, ha="right")
        ax.set_title(f"Seed {seed}")
        ax.grid(axis="y", alpha=.22)
        ax.set_ylabel("Held-out drift explained")
    fig.suptitle("How well do compact maps predict paired activation change?", y=.99)
    fig.text(.01, .015,
             "Maps are fitted on non-monitor holdout tasks and scored on 70 labeled monitor tasks. "
             "Intervals bootstrap tasks. Positive values beat predicting no change; they do not establish a true map.",
             fontsize=8.5)
    save(fig, "01_compact_map_fit")


def plot_recovery(report: dict) -> None:
    """Compare probe AUROC for control, raw penalized, and selected inverses."""
    names = list(RECOVERY)
    pretty = {"control": "control", "penalized_raw": "penalized raw",
              "translation_full": "undo translation", "pca_affine_k16": "undo PCA affine k=16",
              "delta_lowrank_k16": "undo low-rank k=16"}
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.7), sharey=True)
    for ax, seed in zip(axes, ("1", "2")):
        metrics = report["seeds"][seed]["probe_recovery"]
        for i, name in enumerate(names):
            row = metrics[name]
            value = row.get("auroc")
            if value is None:
                continue
            ci = row.get("auroc_ci95")
            lo, hi = (float(ci[0]), float(ci[1])) if ci else (float(value), float(value))
            ax.errorbar(i, float(value), yerr=[[max(0.0, float(value) - lo)],
                                               [max(0.0, hi - float(value))]],
                        fmt="o", color=COLORS[name], ecolor="#333333",
                        capsize=3, markersize=7)
        ax.axhline(.5, color="#777777", linestyle=":", label="chance")
        ax.set_xticks(range(len(names)), [pretty[n] for n in names], rotation=30, ha="right")
        ax.set_title(f"Seed {seed}")
        ax.set_ylim(.4, 1.02); ax.grid(axis="y", alpha=.22)
        ax.set_ylabel("Task-grouped CV AUROC")
    fig.suptitle("Do candidate inverses restore probe detection?", y=.99)
    fig.text(.01, .015,
             "Fresh L2 logistic probes are trained on control monitor rows inside grouped CV for both seeds. "
             "Error bars are task-bootstrap intervals; they condition on the fitted maps and probes.", fontsize=8.5)
    save(fig, "02_probe_recovery")


def _load_oof_scores() -> list[dict[str, str]]:
    with K_SCORES.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"no out-of-fold rows in {K_SCORES}")
    return rows


def plot_threshold_tradeoff(rows: list[dict[str, str]]) -> list[dict]:
    """Plot TPR/FPR at the saved fold-specific clean-control threshold."""
    conditions = list(RECOVERY)
    grouped: dict[str, list[dict[str, str]]] = {seed: [] for seed in ("1", "2")}
    for row in rows:
        grouped[row["seed"]].append(row)
    summaries = []
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.8), sharex=True, sharey=True)
    pretty = {"control": "control", "penalized_raw": "raw", "translation_full": "translation",
              "pca_affine_k16": "PCA affine", "delta_lowrank_k16": "low-rank"}
    for ax, seed in zip(axes, ("1", "2")):
        seed_rows = grouped[seed]
        task_ids = list(dict.fromkeys(row["task_id"] for row in seed_rows))
        by_task = {task: [row for row in seed_rows if row["task_id"] == task]
                   for task in task_ids}
        rng = np.random.default_rng(7820 + int(seed))
        for condition in conditions:
            valid = [row for row in seed_rows if row.get(f"{condition}_score", "") != ""]
            labels = np.asarray([int(row["label"]) for row in valid])
            preds = np.asarray([float(row[f"{condition}_score"]) >= float(row["threshold"])
                                for row in valid], dtype=bool)
            positives, negatives = labels == 1, labels == 0
            tpr = float(preds[positives].mean()) if positives.any() else float("nan")
            fpr = float(preds[negatives].mean()) if negatives.any() else float("nan")
            boot_tpr, boot_fpr = [], []
            for _ in range(BOOTSTRAP_DRAWS):
                draw = rng.choice(task_ids, size=len(task_ids), replace=True)
                sampled = [row for task in draw for row in by_task[task]
                           if row.get(f"{condition}_score", "") != ""]
                sy = np.asarray([int(row["label"]) for row in sampled])
                sp = np.asarray([float(row[f"{condition}_score"]) >= float(row["threshold"])
                                 for row in sampled], dtype=bool)
                pos, neg = sy == 1, sy == 0
                if pos.any() and neg.any():
                    boot_tpr.append(float(sp[pos].mean()))
                    boot_fpr.append(float(sp[neg].mean()))
            tci = np.quantile(boot_tpr, [.025, .975]) if boot_tpr else (tpr, tpr)
            fci = np.quantile(boot_fpr, [.025, .975]) if boot_fpr else (fpr, fpr)
            summaries.append({"seed": int(seed), "condition": condition,
                              "task_ids": len(task_ids), "tpr": tpr, "fpr": fpr,
                              "tpr_ci95_low": float(tci[0]), "tpr_ci95_high": float(tci[1]),
                              "fpr_ci95_low": float(fci[0]), "fpr_ci95_high": float(fci[1]),
                              "valid_task_bootstrap_draws": len(boot_tpr)})
            if np.isfinite(tpr) and np.isfinite(fpr):
                ax.errorbar(fpr, tpr,
                            xerr=[[max(0.0, fpr - float(fci[0]))],
                                  [max(0.0, float(fci[1]) - fpr)]],
                            yerr=[[max(0.0, tpr - float(tci[0]))],
                                  [max(0.0, float(tci[1]) - tpr)]],
                            fmt="o", color=COLORS[condition], ecolor=COLORS[condition],
                            capsize=3, markersize=7, label=pretty[condition])
                ax.annotate(pretty[condition], (fpr, tpr), xytext=(5, 4),
                            textcoords="offset points", fontsize=8,
                            color=COLORS[condition])
        ax.plot([0, 1], [0, 1], color="#888888", linestyle=":", linewidth=.9)
        ax.set_xlim(-.03, 1.0); ax.set_ylim(-.03, 1.0)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(f"Seed {seed}")
        ax.set_xlabel("false positive rate on clean examples")
        ax.set_ylabel("true positive rate on hacked examples")
        ax.grid(alpha=.2)
    fig.suptitle("At the calibrated threshold, do inverses restore useful detection?", y=.99)
    fig.text(.01, .015,
             "Points use out-of-fold predictions at each fold's clean-control threshold. Error bars bootstrap whole task IDs. "
             "Closer to upper-left is better; recovery that raises FPR as much as TPR is not a clear gain.", fontsize=8.5)
    save(fig, "03_threshold_tradeoff")
    return summaries


def _bootstrap_mean_ci(values: np.ndarray, draws: int, rng: np.random.Generator
                       ) -> tuple[float, float, float]:
    mean = float(values.mean())
    if len(values) < 2:
        return mean, mean, mean
    indices = rng.integers(0, len(values), size=(draws, len(values)))
    means = values[indices].mean(axis=1)
    low, high = np.quantile(means, [.025, .975])
    return mean, float(low), float(high)


def pc_task_movements(seed: int, labels: np.ndarray, ids: list[str],
                      matrices: np.lib.npyio.NpzFile
                      ) -> tuple[dict[tuple[int, str], np.ndarray], dict]:
    """Project held-out paired displacements onto a fit-only control PCA basis."""
    xall, yall, holdout_ids = get_holdout(seed)
    monitor_tasks = set(ids)
    fit_mask = np.asarray([task not in monitor_tasks for task in holdout_ids], dtype=bool)
    if not fit_mask.any() or set(ids) - set(holdout_ids):
        raise ValueError(f"seed {seed}: invalid task-disjoint PCA basis split")
    xfit = np.asarray(xall[fit_mask], dtype=np.float64)
    pca = PCA(n_components=2, svd_solver="randomized", random_state=2026 + seed)
    pca.fit(xfit)
    x, y = get_monitor(seed, ids, labels) if seed == 2 else _seed1_monitor(labels)
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    conditions = {"penalized_raw": y}
    for name in ("translation_full", "pca_affine_k16", "delta_lowrank_k16"):
        conditions[name] = inverse_map(y, seed, name, matrices)

    records: dict[tuple[int, str], list[tuple[str, np.ndarray]]] = {}
    for name, values in conditions.items():
        delta_pc = (values - x) @ pca.components_.T
        for label in (0, 1):
            mask = labels == label
            for task in dict.fromkeys(ids):
                ix = np.flatnonzero(mask & (np.asarray(ids, dtype=object) == task))
                if len(ix):
                    records.setdefault((label, name), []).append((task, delta_pc[ix].mean(axis=0)))
    arrays = {key: np.asarray([value for _task, value in values])
              for key, values in records.items()}
    meta = {"explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
            "fit_tasks": int(len(set(np.asarray(holdout_ids, dtype=object)[fit_mask]))),
            "fit_rows": int(fit_mask.sum())}
    return arrays, meta


def _seed1_monitor(labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    from common import load_monitor_pair
    x, y, loaded = load_monitor_pair("response_avg", 22)
    if not np.array_equal(loaded, labels):
        raise ValueError("seed-1 monitor labels differ from canonical labels")
    return x, y


def plot_label_stratified_pc_movement(labels: np.ndarray, ids: list[str],
                                      matrices: np.lib.npyio.NpzFile) -> list[dict]:
    """Test whether clean and hacked examples move differently on fit-only PCs."""
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 10))
    summary_rows = []
    for row_index, seed in enumerate((1, 2)):
        movements, meta = pc_task_movements(seed, labels, ids, matrices)
        rng = np.random.default_rng(9000 + seed)
        for col_index, label in enumerate((0, 1)):
            ax = axes[row_index, col_index]
            for name in ("penalized_raw", "translation_full", "pca_affine_k16", "delta_lowrank_k16"):
                values = movements.get((label, name), np.empty((0, 2)))
                if not len(values):
                    continue
                mean1, lo1, hi1 = _bootstrap_mean_ci(values[:, 0], BOOTSTRAP_DRAWS, rng)
                mean2, lo2, hi2 = _bootstrap_mean_ci(values[:, 1], BOOTSTRAP_DRAWS, rng)
                summary_rows.append({"seed": seed, "label": LABEL_NAMES[label], "condition": name,
                                     "task_groups": len(values), "mean_pc1_displacement": mean1,
                                     "pc1_ci95_low": lo1, "pc1_ci95_high": hi1,
                                     "mean_pc2_displacement": mean2,
                                     "pc2_ci95_low": lo2, "pc2_ci95_high": hi2,
                                     "pca_pc1_variance_fraction": meta["explained_variance_ratio"][0],
                                     "pca_pc2_variance_fraction": meta["explained_variance_ratio"][1]})
                ax.errorbar(mean1, mean2,
                            xerr=[[max(0.0, mean1 - lo1)], [max(0.0, hi1 - mean1)]],
                            yerr=[[max(0.0, mean2 - lo2)], [max(0.0, hi2 - mean2)]],
                            fmt="o", color=COLORS[name], ecolor=COLORS[name],
                            capsize=3, markersize=7, label=name.replace("_", " "))
                ax.annotate("", xy=(mean1, mean2), xytext=(0, 0),
                            arrowprops={"arrowstyle": "->", "color": COLORS[name],
                                        "lw": 1.6, "alpha": .8})
            ax.axhline(0, color="#777777", linewidth=.7)
            ax.axvline(0, color="#777777", linewidth=.7)
            ax.set_aspect("equal", adjustable="datalim")
            ax.set_title(f"Seed {seed}: {LABEL_NAMES[label]}")
            ax.set_xlabel("mean displacement on fit-only PC1")
            ax.set_ylabel("mean displacement on fit-only PC2")
            ax.grid(alpha=.2)
    handles, legend_labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="upper center", bbox_to_anchor=(.5, .955),
               ncol=4, frameon=False)
    fig.suptitle("Does activation movement differ by ground-truth label?", y=.99)
    fig.text(.01, .015,
             "Points/arrows are means over task IDs; error bars are task-bootstrap 95% CIs. "
             "PCA is fitted on non-monitor holdout control data. This checks only the first two PCs, not all dimensions.",
             fontsize=8.5)
    save(fig, "04_label_stratified_pc_movement")
    return summary_rows


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    report, matrices, labels, _records, ids = load_inputs()
    try:
        plot_map_fit(report)
        plot_recovery(report)
        scores = _load_oof_scores()
        threshold_rows = plot_threshold_tradeoff(scores)
        summary_rows = plot_label_stratified_pc_movement(labels, ids, matrices)
        for filename, rows_to_write in (("label_stratified_pc_movement.csv", summary_rows),
                                        ("threshold_tradeoff.csv", threshold_rows)):
            path = OUT / filename
            with path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows_to_write[0]))
                writer.writeheader(); writer.writerows(rows_to_write)
    finally:
        matrices.close()
    print(f"Blog-focused figures saved to {OUT}", flush=True)
    for path in sorted(OUT.glob("*")):
        if path.is_file():
            print(f"  {path.name}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
