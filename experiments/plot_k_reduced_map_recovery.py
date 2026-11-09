"""Plot saved K compact-map fit and probe-recovery results.

Reads ``K_reduced_map_recovery.json`` only. It does not load tensors, refit
maps, retrain probes, or overwrite experiment outputs. Writes PNG/PDF figures
under ``<results>/plots/k_reduced_map_recovery``.

Run after ``python experiments/k_reduced_map_recovery.py``:
``python experiments/plot_k_reduced_map_recovery.py``.

Inputs are resolved from ``--results-dir`` (default ``<repo>/results``) or the
``QWEN3_RH_RESULTS_DIR`` environment variable; ``--data-dir`` is accepted for
consistency with the experiment scripts.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

parser = argparse.ArgumentParser(add_help=False)
parser.add_argument(
    "--data-dir",
    type=Path,
    default=None,
    help="Combined data root (accepted for consistency; not read by this plot).",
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
    os.environ["QWEN3_RH_DATA_DIR"] = str(args.data_dir)
if args.results_dir:
    os.environ["QWEN3_RH_RESULTS_DIR"] = str(args.results_dir)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RESULTS = Path(os.environ.get("QWEN3_RH_RESULTS_DIR", ROOT / "results"))
SOURCE = RESULTS / "K_reduced_map_recovery.json"
OUT = RESULTS / "plots" / "k_reduced_map_recovery"
COLORS = {"translation": "#277DA1", "pca_translation": "#43AA8B",
          "pca_orthogonal": "#F9C74F", "pca_rigid": "#F9844A",
          "pca_affine": "#9B5DE5", "delta_lowrank": "#F94144",
          "probe_direction_score_shift": "#577590",
          "std_pca_translation": "#168AAD", "std_pca_orthogonal": "#D4A017",
          "std_pca_rigid": "#D95D39", "std_pca_affine": "#6A4C93"}


def read_results() -> dict:
    if not SOURCE.is_file():
        raise FileNotFoundError(f"run experiments/k_reduced_map_recovery.py first: {SOURCE}")
    return json.loads(SOURCE.read_text(encoding="utf-8"))


def label(name: str) -> str:
    return (name.replace("pca_", "PC ").replace("delta_lowrank", "delta LR")
            .replace("translation_full", "full translation")
            .replace("probe_axis", "probe axis").replace("_orthogonal", " orth")
            .replace("_translation", " trans").replace("_rigid", " rigid")
            .replace("_affine", " affine").replace("_k", " k=").replace("_", " "))


def save(fig: plt.Figure, stem: str) -> None:
    fig.tight_layout(rect=(0, .08, 1, .94))
    fig.savefig(OUT / f"{stem}.png", dpi=220, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_geometry(report: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15, 7), sharey=True)
    for ax, seed in zip(axes, ("1", "2")):
        geometry = report["seeds"][seed]["geometry"]
        names = list(geometry)
        vals, lows, highs, colors = [], [], [], []
        for name in names:
            row = geometry[name]
            value = row.get("drift_explained")
            ci = row.get("drift_explained_task_bootstrap_ci95")
            if value is None:
                value = np.nan
            vals.append(float(value))
            if ci:
                lows.append(float(value) - float(ci[0]))
                highs.append(float(ci[1]) - float(value))
            else:
                lows.append(0.0); highs.append(0.0)
            colors.append(COLORS.get(row.get("family", ""), "#777777"))
        x = np.arange(len(names))
        ax.errorbar(x, vals, yerr=np.asarray([lows, highs]), fmt="none", ecolor="#333333",
                    capsize=2, linewidth=1)
        ax.scatter(x, vals, c=colors, s=45, zorder=3)
        ax.axhline(0, color="#444444", linestyle="--", linewidth=1, label="identity baseline")
        ax.set_xticks(x, [label(name) for name in names], rotation=75, ha="right", fontsize=8)
        ax.set_title(f"Seed {seed}")
        ax.set_ylabel("Held-out drift explained")
        finite_values = [value for value in vals if np.isfinite(value)]
        low = min([-0.05] + [value for value in finite_values if value < 0])
        high = max([0.8] + [value for value in finite_values if value > 0.8])
        ax.set_ylim(low - .08, high + .08)
        ax.grid(axis="y", alpha=.22)
    handles = [plt.Line2D([0], [0], marker="o", linestyle="", color=color, label=family.replace("_", " "))
               for family, color in COLORS.items()]
    handles.append(plt.Line2D([0], [0], color="#444444", linestyle="--", label="identity baseline"))
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(.5, 1.02))
    fig.suptitle("K — Compact candidate maps: held-out activation fit", y=1.07, fontsize=14)
    fig.text(.01, .015,
             "Map fits use non-monitor holdout tasks; evaluation uses 70 monitor tasks. "
             "Raw/standardized PCA and delta fits act only in the stated subspace; intervals resample tasks, not training runs.",
             fontsize=8.5)
    save(fig, "K1_geometry_fit")


def plot_probe_recovery(report: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(16, 8), sharey=True)
    for ax, seed in zip(axes, ("1", "2")):
        metrics = report["seeds"][seed]["probe_recovery"]
        names = [name for name, row in metrics.items() if row.get("auroc") is not None]
        vals, lows, highs, colors = [], [], [], []
        for name in names:
            row = metrics[name]
            value = float(row["auroc"])
            ci = row.get("auroc_ci95")
            vals.append(value)
            if ci:
                lows.append(max(0.0, value - float(ci[0])))
                highs.append(max(0.0, float(ci[1]) - value))
            else:
                lows.append(0.0); highs.append(0.0)
            if name == "control":
                colors.append("#264653")
            elif name == "penalized_raw":
                colors.append("#C44E52")
            else:
                family = report["seeds"][seed]["geometry"].get(name, {}).get("family", "")
                colors.append(COLORS.get(family, "#577590"))
        x = np.arange(len(names))
        ax.errorbar(x, vals, yerr=np.asarray([lows, highs]), fmt="none", ecolor="#333333",
                    capsize=2, linewidth=1)
        ax.scatter(x, vals, c=colors, s=48, zorder=3)
        if "control" in metrics:
            ax.axhline(metrics["control"]["auroc"], color="#264653", linestyle="--",
                       linewidth=1, label="control AUROC")
        if "penalized_raw" in metrics:
            ax.axhline(metrics["penalized_raw"]["auroc"], color="#C44E52", linestyle=":",
                       linewidth=1, label="raw penalized AUROC")
        ax.axhline(.5, color="#777777", linestyle="-.", linewidth=.9, label="chance")
        ax.set_xticks(x, [label(name) for name in names], rotation=75, ha="right", fontsize=8)
        ax.set_title(f"Seed {seed}")
        ax.set_ylabel("Macro mean fold AUROC")
        ax.set_ylim(.35, 1.02)
        ax.grid(axis="y", alpha=.22)
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle("K — Probe performance after compact inverse corrections", y=1.02, fontsize=14)
    fig.text(.01, .015,
             "Error bars are task-cluster bootstrap intervals. Each seed uses probes trained on its control "
             "monitor rows within grouped CV; this is exploratory CV, not an independent external test.",
             fontsize=8.5)
    save(fig, "K2_probe_recovery")


def plot_nested_selection(report: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2))
    for ax, seed in zip(axes, ("1", "2")):
        seed_report = report["seeds"][seed]
        nested = seed_report["nested_rank_selection"]
        counts = nested["selected_candidate_counts"]
        names = list(counts)
        y = np.arange(len(names))
        colors = [COLORS.get(seed_report["geometry"].get(name, {}).get("family", ""), "#777777")
                  for name in names]
        ax.barh(y, [counts[name] for name in names], color=colors)
        ax.set_yticks(y, [label(name) for name in names], fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel("Outer folds selecting candidate")
        ax.set_title(f"Seed {seed}")
        ax.set_xlim(0, report["settings"]["folds"])
        ax.grid(axis="x", alpha=.2)
    fig.suptitle("K — Nested CV heuristic: simplest near-best inverse", y=1.02, fontsize=14)
    fig.text(.01, .015,
             f"Selection uses inner task-group folds; the chosen candidate is scored on outer held-out tasks. "
             f"Near-best tolerance is {report['settings']['rank_tolerance']:.3f} AUROC (heuristic, not significance). "
             "Only five outer folds by default; selection counts are descriptive.", fontsize=8.5)
    save(fig, "K3_nested_rank_selection")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    report = read_results()
    plot_geometry(report)
    plot_probe_recovery(report)
    plot_nested_selection(report)
    print(f"Saved K plots to {OUT}")
    for path in sorted(OUT.glob("*")):
        if path.is_file():
            print(f"  {path.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
