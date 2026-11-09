"""Create presentation-ready plots for H task-disjoint geometry and I/J audits.

This script reads saved H/I/J artifacts only. It does not refit maps or probes.
It validates the linear-translation AUROC invariance reported by corrected J
before plotting, uses task-clustered confidence intervals where available, and
adds captions that state the key design limits. It writes PNG and PDF versions
to ``<results>/plots/hij_analysis``; rerunning replaces only these plot files.

Run: ``python experiments/plot_hij_results.py``.

Inputs are resolved from ``--results-dir`` (default ``<repo>/results``) or the
``QWEN3_RH_RESULTS_DIR`` environment variable; ``--data-dir`` is accepted for
consistency with the experiment scripts.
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


ROOT = Path(__file__).resolve().parents[1]
RESULTS = Path(os.environ.get("QWEN3_RH_RESULTS_DIR", ROOT / "results"))
OUT = RESULTS / "plots" / "hij_analysis"
H_CSV = RESULTS / "H_task_disjoint_geometry.csv"
I_JSON = RESULTS / "I_translation_inverse_audit.json"
J_JSON = RESULTS / "J_seed2_probe_inverse_cv_v2.json"
J_FOLDS = RESULTS / "J_seed2_probe_inverse_cv_v2_folds.csv"
MODEL_COLORS = {"translation": "#2878B5", "orthogonal": "#E07A1F",
                "rigid": "#3A923A", "affine": "#9B59A6"}
CONDITION_COLORS = {"control": "#4C566A", "penalized_raw": "#C44E52",
                    "penalized_inverse": "#2A9D8F"}


def read_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"required result artifact missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"required result artifact missing: {path}")
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def parse_ci(value: str) -> tuple[float, float] | None:
    if not value:
        return None
    try:
        lo, hi = json.loads(value)
        return float(lo), float(hi)
    except (ValueError, TypeError, json.JSONDecodeError):
        return None


def save_figure(fig: plt.Figure, stem: str) -> None:
    fig.tight_layout(rect=(0, .08, 1, .94))
    fig.savefig(OUT / f"{stem}.png", dpi=220, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_h_geometry() -> None:
    """Plot task-disjoint held-out drift explained over candidate model ranks."""
    rows = read_csv(H_CSV)
    colors = MODEL_COLORS
    ranks = (32, 64, 128, 256)
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.1), sharex=True, sharey=True)
    for ax, seed in zip(axes, (1, 2)):
        selected = [row for row in rows if row.get("seed") == str(seed)]
        if not selected:
            raise ValueError(f"H results have no rows for seed {seed}")
        for model, color in colors.items():
            points = [row for row in selected if row.get("map") == model and row.get("subspace_rank", "").isdigit()]
            points.sort(key=lambda row: int(row["subspace_rank"]))
            if not points:
                continue
            x = np.asarray([int(row["subspace_rank"]) for row in points], dtype=float)
            y = np.asarray([float(row["drift_explained"]) for row in points])
            intervals = [parse_ci(row.get("drift_explained_task_bootstrap_ci95", "")) for row in points]
            low = np.asarray([v - ci[0] if ci else 0 for v, ci in zip(y, intervals)])
            high = np.asarray([ci[1] - v if ci else 0 for v, ci in zip(y, intervals)])
            ax.errorbar(x, y, yerr=np.vstack([low, high]), color=color, marker="o",
                        linewidth=1.8, capsize=3, label=model.capitalize())
        full = next((row for row in selected if row.get("subspace_rank") == "full"
                     and row.get("map") == "translation"), None)
        if full is not None:
            value = float(full["drift_explained"])
            interval = parse_ci(full.get("drift_explained_task_bootstrap_ci95", ""))
            err = None if interval is None else np.asarray([[value - interval[0]], [interval[1] - value]])
            ax.errorbar([320], [value], yerr=err, color="#111111", marker="D", markersize=7,
                        linewidth=0, capsize=4, label="Full-space translation")
            ax.annotate(f"{value:.1%}", (320, value), xytext=(5, 5), textcoords="offset points", fontsize=9)
        ax.axhline(0, color="#555555", linestyle="--", linewidth=1, label="Identity baseline" if seed == 1 else None)
        ax.set_title(f"Seed {seed}")
        ax.set_xlabel("PCA subspace rank (full-space translation shown separately)")
        ax.set_xticks([32, 64, 128, 256, 320], ["32", "64", "128", "256", "Full\ntranslation"])
        ax.set_xlim(20, 350)
        ax.grid(axis="y", alpha=.22)
    axes[0].set_ylabel("Held-out activation drift explained")
    axes[0].set_ylim(-.06, 1.02)
    handles, labels = axes[1].get_legend_handles_labels()
    # Include model-family entries from the first panel and full-space baseline.
    h0, l0 = axes[0].get_legend_handles_labels()
    by_label = dict(zip(l0 + labels, h0 + handles))
    fig.legend(by_label.values(), by_label.keys(), loc="upper center", ncol=5,
               frameon=False, bbox_to_anchor=(.5, 1.015))
    fig.suptitle("Task-disjoint transformation fit on unseen monitor tasks", y=1.09, fontsize=14)
    fig.text(.01, .015,
             "Fit: 282 holdout tasks after excluding all monitor-test task IDs. Evaluation: 70 tasks. "
             "Subspace maps modify only the stated PCA coordinates; full-space translation is fitted separately. "
             "Bars show task-cluster bootstrap 95% CIs; one run pair per seed.", fontsize=8.5)
    save_figure(fig, "H_task_disjoint_geometry")


def plot_i_translation_audit() -> None:
    """Show held-out inverse effectiveness and alignment of fitted/test shifts."""
    report = read_json(I_JSON).get("seeds", {})
    seeds = ("1", "2")
    if any(seed not in report for seed in seeds):
        raise ValueError("I audit must include both seeds")
    labels = ["Seed 1", "Seed 2"]
    drift = [report[s]["translation_drift_explained"] for s in seeds]
    intervals = [report[s]["translation_drift_explained_task_bootstrap_ci95"] for s in seeds]
    low = [v - ci[0] for v, ci in zip(drift, intervals)]
    high = [ci[1] - v for v, ci in zip(drift, intervals)]
    x = np.arange(2)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.7))
    axes[0].bar(x, drift, color=["#4C78A8", "#F58518"], width=.58)
    axes[0].errorbar(x, drift, yerr=np.asarray([low, high]), fmt="none", ecolor="#222222", capsize=5)
    axes[0].set_xticks(x, labels)
    axes[0].set_ylim(0, 1.04)
    axes[0].set_ylabel("Monitor drift explained by fitted translation")
    axes[0].set_title("Held-out inverse effect")
    axes[0].grid(axis="y", alpha=.2)
    for xx, value in zip(x, drift):
        axes[0].text(xx, value + .035, f"{value:.1%}", ha="center", fontsize=10)

    cosine = [report[s]["fit_bias_monitor_mean_cosine"] for s in seeds]
    energy = [report[s]["monitor_mean_displacement_energy_fraction"] for s in seeds]
    width = .34
    axes[1].bar(x - width / 2, cosine, width, color="#54A24B", label="Fit/evaluation mean cosine")
    axes[1].bar(x + width / 2, energy, width, color="#B279A2", label="Evaluation mean-shift energy fraction")
    axes[1].set_xticks(x, labels)
    axes[1].set_ylim(0, 1.08)
    axes[1].set_ylabel("Alignment / fraction")
    axes[1].set_title("Does the fit shift match the held-out shift?")
    axes[1].legend(frameon=False, fontsize=8)
    axes[1].grid(axis="y", alpha=.2)
    for xx, a, b in zip(x, cosine, energy):
        axes[1].text(xx - width / 2, a + .025, f"{a:.3f}", ha="center", fontsize=8)
        axes[1].text(xx + width / 2, b + .025, f"{b:.1%}", ha="center", fontsize=8)
    fig.suptitle("Independent audit of the task-disjoint translation inverse", y=1.04, fontsize=13)
    fig.text(.01, .015,
             "The bias was independently refit and matched H's saved vector. Within each seed, paired step-0 "
             "activations were identical. CIs resample the 70 evaluation task IDs; they do not capture seed variation.",
             fontsize=8.5)
    save_figure(fig, "I_translation_inverse_audit")


def plot_j_probe_cv() -> None:
    """Plot rank-based detection separately from fixed-threshold recovery."""
    report = read_json(J_JSON)
    folds = read_csv(J_FOLDS)
    metrics = report["metrics"]
    conditions = ("control", "penalized_raw", "penalized_inverse")
    aucs = metrics["macro_mean_fold_auroc"]
    intervals = metrics["task_clustered_bootstrap"]["task_clustered_macro_fold_auroc_ci95"]
    operating = metrics["fold_operating_metrics"]
    # The corrected analysis must respect the exact rank invariance of a
    # constant translation passed through a linear classifier.
    if not np.isclose(aucs["penalized_raw"], aucs["penalized_inverse"], atol=1e-12):
        raise ValueError("J AUROC check failed: pure translation changed within-fold linear-probe AUROC")
    raw_rows = [r for r in folds if r["condition"] == "penalized_raw"]
    inv_rows = [r for r in folds if r["condition"] == "penalized_inverse"]
    for raw, inv in zip(sorted(raw_rows, key=lambda r: int(r["fold"])),
                         sorted(inv_rows, key=lambda r: int(r["fold"]))):
        if raw["fold"] != inv["fold"] or not np.isclose(float(raw["auroc"]), float(inv["auroc"]), atol=1e-12):
            raise ValueError("J fold table violates translation invariance")

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.8))
    # Use two x positions for raw and inverse so exact overlap is visible.
    positions = {"control": 0, "penalized_raw": 1 - .08, "penalized_inverse": 1 + .08}
    for condition in conditions:
        value = aucs[condition]
        lo, hi = intervals[condition]
        axes[0].errorbar(positions[condition], value,
                         yerr=[[value - lo], [hi - value]], fmt="o",
                         color=CONDITION_COLORS[condition], markersize=7,
                         capsize=4, label=condition.replace("_", " "))
    axes[0].axhline(.5, color="#555555", linestyle="--", linewidth=1, label="Chance")
    axes[0].set_xticks([0, 1], ["Control", "Penalized\nraw / inverse"])
    axes[0].set_xlim(-.5, 1.5)
    axes[0].set_ylim(.45, .82)
    axes[0].set_ylabel("Macro mean fold AUROC")
    axes[0].set_title("Rank-based detection")
    axes[0].text(1, aucs["penalized_raw"] + .018, "Raw and inverse AUROC are identical\nfor a linear probe + translation",
                 ha="center", fontsize=8)
    axes[0].grid(axis="y", alpha=.2)

    x = np.arange(3)
    tpr = [operating[c]["mean_tpr"] for c in conditions]
    fpr = [operating[c]["mean_fpr"] for c in conditions]
    axes[1].plot(x, tpr, color="#2A9D8F", marker="o", linewidth=2, label="TPR")
    axes[1].plot(x, fpr, color="#C44E52", marker="s", linewidth=2, label="FPR")
    axes[1].axhline(.05, color="#555555", linestyle="--", linewidth=1,
                    label="5% clean-training calibration target")
    axes[1].set_xticks(x, ["Control", "Penalized\nraw", "Penalized\ninverse"])
    axes[1].set_ylim(0, .32)
    axes[1].set_ylabel("Mean held-out rate")
    axes[1].set_title("Operating point at fold-specific threshold")
    axes[1].legend(frameon=False, fontsize=8)
    axes[1].grid(axis="y", alpha=.2)
    fig.suptitle("Seed-2 linear probe: translation changes calibration, not ranking", y=1.04, fontsize=13)
    fig.text(.01, .015,
             "Five task-grouped folds over 70 monitor tasks; the probe is trained on seed-2 control rows per fold. "
             "Threshold is set at 5% FPR on clean training rows, then measured on held-out tasks. "
             "Exploratory CV, not an independent external test or the original trained monitor probe.", fontsize=8.3)
    save_figure(fig, "J_seed2_probe_inverse_cv")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    plot_h_geometry()
    plot_i_translation_audit()
    plot_j_probe_cv()
    print(f"Saved H/I/J presentation plots to {OUT}")
    for path in sorted(OUT.glob("*")):
        if path.is_file():
            print(f"  {path.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
