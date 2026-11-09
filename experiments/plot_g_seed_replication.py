"""Plot seed-replication results from experiment G without rerunning analysis.

Creates figures for (1) frozen-probe AUROC by run, (2) paired control-minus-
penalized AUROC changes with task-cluster bootstrap intervals, and (3) layer-22
within-run activation drift over training. Captions state that the probes were
trained on seed 1 and that two run pairs do not establish run-level effects.

Run: ``python experiments/plot_g_seed_replication.py``. PNG and PDF figures
are written to ``<results>/plots/g_seed_replication``.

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
OUT = RESULTS / "plots" / "g_seed_replication"
PROBE_CSV = RESULTS / "G_seed_replication_probe_scores.csv"
DRIFT_CSV = RESULTS / "G_seed_replication_drift.csv"
PROBE_JSON = RESULTS / "G_seed_replication_probe_scores.json"
PROBES = ("lgprobe", "mlpprobe", "mmpprobe")
LAYERS = (9, 18, 22, 27, 35)
SEED_COLORS = {1: "#355C7D", 2: "#D95F59"}
COND_MARKERS = {"control": "o", "penalized": "s"}


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"missing G result artifact: {path}")
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def read_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"missing G result artifact: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def parse_ci(value: str) -> tuple[float, float] | None:
    try:
        lo, hi = json.loads(value)
        return float(lo), float(hi)
    except (ValueError, TypeError, json.JSONDecodeError):
        return None


def finish(fig: plt.Figure, stem: str) -> None:
    fig.tight_layout(rect=(0, .085, 1, .92))
    fig.savefig(OUT / f"{stem}.png", dpi=220, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_frozen_probe_scores(rows: list[dict[str, str]]) -> None:
    """Show direct AUROC transfer and the seed-1 probe baseline on both seeds."""
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.8), sharey=True)
    for ax, probe in zip(axes, PROBES):
        subset = [r for r in rows if r.get("probe") == probe]
        for seed in (1, 2):
            for condition in ("control", "penalized"):
                points = [r for r in subset if int(r["seed"]) == seed and r["condition"] == condition]
                points.sort(key=lambda r: int(r["layer"]))
                if not points:
                    continue
                ax.plot([int(r["layer"]) for r in points], [float(r["auroc"]) for r in points],
                        color=SEED_COLORS[seed], linestyle="-" if condition == "control" else "--",
                        marker=COND_MARKERS[condition], linewidth=1.8, markersize=5,
                        label=f"Seed {seed} {condition}")
        ax.axhline(.5, color="#555555", linestyle=":", linewidth=1)
        ax.set_title(probe.upper())
        ax.set_xlabel("Layer")
        ax.set_xticks(LAYERS)
        ax.set_ylim(.35, 1.02)
        ax.grid(axis="y", alpha=.22)
    axes[0].set_ylabel("AUROC on labeled monitor set")
    handles, labels = axes[-1].get_legend_handles_labels()
    for ax in axes[:-1]:
        h, l = ax.get_legend_handles_labels()
        handles += h; labels += l
    unique = dict(zip(labels, handles))
    fig.legend(unique.values(), unique.keys(), loc="upper center", ncol=4,
               frameon=False, bbox_to_anchor=(.5, 1.015))
    fig.suptitle("G — Frozen seed-1 probes on both training seeds", y=1.07, fontsize=14)
    fig.text(.01, .015,
             "All probes were trained on seed 1; seed-2 control performance is transfer, not a seed-2 probe baseline. "
             "Points are AUROC estimates; no per-run AUROC intervals are available. One control/penalized pair per seed.",
             fontsize=8.5)
    finish(fig, "G1_frozen_probe_transfer")


def plot_paired_probe_deltas(rows: list[dict[str, str]]) -> None:
    """Plot within-seed AUROC drops with task-cluster uncertainty."""
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 5.2), sharey=True)
    for ax, probe in zip(axes, PROBES):
        for seed, marker in ((1, "o"), (2, "s")):
            points = [r for r in rows if r.get("probe") == probe and int(r["seed"]) == seed
                      and r.get("condition") == "control"]
            points.sort(key=lambda r: int(r["layer"]))
            if not points:
                continue
            x = np.asarray([int(r["layer"]) for r in points], dtype=float)
            y = np.asarray([float(r["control_minus_penalized_auroc"]) for r in points])
            intervals = [parse_ci(r.get("paired_task_bootstrap_ci95", "")) for r in points]
            low = np.asarray([v - ci[0] if ci else 0 for v, ci in zip(y, intervals)])
            high = np.asarray([ci[1] - v if ci else 0 for v, ci in zip(y, intervals)])
            ax.errorbar(x, y, yerr=np.vstack([low, high]), color=SEED_COLORS[seed],
                        marker=marker, linestyle="-", linewidth=1.7, capsize=3,
                        label=f"Seed {seed}")
        ax.axhline(0, color="#333333", linewidth=1, linestyle="--")
        ax.set_title(probe.upper())
        ax.set_xlabel("Layer")
        ax.set_xticks(LAYERS if probe != "mmpprobe" else (9, 18, 22))
        ax.grid(axis="y", alpha=.22)
    axes[0].set_ylabel("Control AUROC − penalized AUROC")
    axes[0].legend(frameon=False)
    fig.suptitle("G — Within-seed probe-score change", y=1.04, fontsize=14)
    fig.text(.01, .015,
             "Error bars: paired bootstrap over 70 task IDs, conditional on these two run pairs. "
             "Seed-2 deltas use the frozen seed-1 probe, whose control transfer is weak; they do not isolate a general penalty effect.",
             fontsize=8.5)
    finish(fig, "G2_paired_probe_auroc_change")


def plot_drift_trajectories() -> None:
    """Plot per-run layer-22 response activation drift relative to each run's step 0."""
    rows = read_csv(DRIFT_CSV)
    rows = [r for r in rows if r.get("layer") == "22" and r.get("kind") == "response_avg"
            and r.get("reference") == "base" and r.get("relative_drift") not in (None, "")]
    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    runs = ((1, "control", "seed1_control"), (1, "penalized", "seed1_penalized"),
            (2, "control", "seed2_control"), (2, "penalized", "seed2_penalized"))
    for seed, condition, run_name in runs:
        points = sorted((r for r in rows if r.get("run") == run_name), key=lambda r: int(r["step"]))
        if not points:
            raise ValueError(f"G drift CSV is missing {run_name} layer-22 response_avg rows")
        ax.plot([int(r["step"]) for r in points], [float(r["relative_drift"]) for r in points],
                color=SEED_COLORS[seed], linestyle="-" if condition == "control" else "--",
                marker=COND_MARKERS[condition], linewidth=1.8, markersize=5,
                label=f"Seed {seed} {condition}")
    ax.set_title("G — Layer 22 response activation drift during training")
    ax.set_xlabel("Checkpoint step")
    ax.set_ylabel("Relative drift from that run's step 0")
    ax.grid(alpha=.22)
    ax.legend(frameon=False, ncol=2)
    fig.text(.01, .015,
             "Within-run drift only: each trajectory is measured against its own step-0 activations. "
             "Curves are not control-minus-penalized effects; one training run per condition and seed.",
             fontsize=8.5)
    finish(fig, "G3_layer22_drift_trajectories")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    probe_report = read_json(PROBE_JSON)
    if "seed-1" not in probe_report.get("probe_source", ""):
        raise ValueError("expected G probe scores to come from the frozen seed-1 probes")
    rows = read_csv(PROBE_CSV)
    plot_frozen_probe_scores(rows)
    plot_paired_probe_deltas(rows)
    plot_drift_trajectories()
    print(f"Saved G seed-replication plots to {OUT}")
    for path in sorted(OUT.glob("*")):
        if path.is_file():
            print(f"  {path.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
