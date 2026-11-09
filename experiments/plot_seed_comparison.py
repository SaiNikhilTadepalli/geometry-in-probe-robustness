"""Plot seed-1 vs seed-2 comparisons for corresponding experiments.

Reads saved results only. Experiments A and B are seed-specific, so they are
read from the two result directories (by default ``results_seed_1`` and
``results_seed_2``). Experiments G, H, I, and K already contain per-seed rows in
a single artifact, so their seed-1 and seed-2 results are compared directly from
the saved both-seed file.

The script does not rerun experiments, refit maps, or retrain probes. It writes
one comparison figure per experiment with explicit titles, axis labels, and
captions.

Run from the repository root:
    python experiments/plot_seed_comparison.py
    python experiments/plot_seed_comparison.py \
        --results-dir1 results_seed_1 --results-dir2 results_seed_2 \
        --output-dir results/plots/seed_comparison

Outputs are PNG and PDF figures under ``results/plots/seed_comparison`` by
default. Experiment J is seed-2-only and has no seed-1 counterpart, so it is not
compared here.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


SEED_COLORS = {1: "#355C7D", 2: "#D95F59"}
CONDITION_STYLE = {"control": ("-", "o"), "penalized": ("--", "s")}
MAP_COLORS = {"translation": "#277DA1", "orthogonal": "#F9C74F",
              "rigid": "#F9844A", "affine": "#9B5DE5",
              "delta_lowrank": "#43AA8B", "probe_direction_score_shift": "#B5179E"}
PROBES = ("lgprobe", "mlpprobe", "mmpprobe")
PROBE_LABELS = {"lgprobe": "Logistic", "mlpprobe": "MLP", "mmpprobe": "MMP"}
LAYERS = (9, 18, 22, 27, 35)
H_RANK_ORDER = ("full", "32", "64", "128", "256")
K_GEOMETRY_CANDIDATES = ("translation_full", "pca_translation_k16",
                         "pca_orthogonal_k16", "pca_rigid_k16",
                         "pca_affine_k16", "delta_lowrank_k16", "probe_axis")
K_PROBE_CANDIDATES = ("control", "penalized_raw", "translation_full",
                      "pca_translation_k16", "pca_orthogonal_k16",
                      "pca_rigid_k16", "pca_affine_k16", "delta_lowrank_k16",
                      "probe_axis")


def read_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def read_csv(path: Path) -> list[dict[str, str]]:
    try:
        with path.open(newline="", encoding="utf-8-sig") as handle:
            return list(csv.DictReader(handle))
    except OSError:
        return []


def first_existing(directory: Path, names: tuple[str, ...]) -> tuple[dict | None, str | None]:
    for name in names:
        report = read_json(directory / name)
        if report is not None:
            return report, name
    return None, None


def as_ci(value) -> tuple[float, float] | None:
    if value is None:
        return None
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return None
    if isinstance(value, (list, tuple)) and len(value) == 2:
        try:
            return float(value[0]), float(value[1])
        except (TypeError, ValueError):
            return None
    return None


def error_pair(value: float, interval: tuple[float, float] | None) -> np.ndarray:
    if interval is None:
        return np.zeros((2, 1))
    return np.asarray([[max(0.0, value - interval[0])], [max(0.0, interval[1] - value)]])


def save(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    fig.tight_layout(rect=(0, .06, 1, .95))
    fig.savefig(out_dir / f"{stem}.png", dpi=200, bbox_inches="tight", facecolor="white")
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def max_known_transform_error(rows: list[dict[str, str]]) -> dict[str, float]:
    result: dict[str, float] = {}
    for row in rows:
        kind = row.get("kind", "")
        try:
            value = float(row.get("relative_error", ""))
        except (TypeError, ValueError):
            continue
        result[kind] = max(result.get(kind, 0.0), value)
    return result


def plot_a(dir1: Path, dir2: Path, out_dir: Path) -> None:
    a1 = read_json(dir1 / "A_gates.json")
    a2 = read_json(dir2 / "A_gates.json")
    if a1 is None or a2 is None:
        raise FileNotFoundError("A_gates.json missing from one of the result directories")

    drift1 = float(a1.get("control_350_to_400_relative_drift", np.nan))
    drift2 = float(a2.get("control_350_to_400_relative_drift", np.nan))
    tol = float((a1.get("reproducibility_floor") or {}).get("drift_tol", 0.02))
    known1 = max_known_transform_error(read_csv(dir1 / "A_known_transform_checks.csv"))
    known2 = max_known_transform_error(read_csv(dir2 / "A_known_transform_checks.csv"))
    kinds = [k for k in ("response_avg", "prompt_last") if k in known1 or k in known2]

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))

    ax = axes[0]
    x = np.arange(2)
    values = [drift1, drift2]
    ax.bar(x, values, color=[SEED_COLORS[1], SEED_COLORS[2]], width=.55)
    ax.axhline(tol, color="#777777", linestyle="--", linewidth=1.2,
               label=f"reproducibility tolerance ({tol:g})")
    for xi, value in zip(x, values):
        if np.isfinite(value):
            ax.annotate(f"{value:.4f}", (xi, value), xytext=(0, 4),
                        textcoords="offset points", ha="center", fontsize=9)
    ax.set_xticks(x, [f"Seed 1\n(gate {'pass' if a1.get('gate_passed') else 'fail'})",
                      f"Seed 2\n(gate {'pass' if a2.get('gate_passed') else 'fail'})"])
    ax.set_ylabel("Relative control drift, step 350 → 400")
    ax.set_title("A — Control 350→400 drift")
    ax.grid(axis="y", alpha=.22)
    ax.legend(frameon=False, fontsize=8)

    ax = axes[1]
    if kinds:
        width = .36
        x = np.arange(len(kinds))
        for offset, values, seed in ((-width / 2, known1, 1), (width / 2, known2, 2)):
            heights = [max(values.get(kind, 0.0), 1e-18) for kind in kinds]
            ax.bar(x + offset, heights, width, color=SEED_COLORS[seed], label=f"Seed {seed}")
        ax.axhline(1e-2, color="#777777", linestyle="--", linewidth=1.1, label="pass tolerance")
        ax.set_yscale("log")
        ax.set_xticks(x, [kind.replace("_", " ") for kind in kinds])
        ax.set_ylabel("Max relative reconstruction error (log)")
        ax.set_title("A — Known-map synthetic checks")
        ax.grid(axis="y", alpha=.22)
        ax.legend(frameon=False, fontsize=8)
    else:
        ax.text(.5, .5, "A known-transform checks unavailable", ha="center", va="center",
                transform=ax.transAxes)
        ax.set_axis_off()

    fig.suptitle("A — Gate and calibration: seed 1 vs seed 2", fontsize=14)
    fig.text(.01, .015,
             "A is seed-specific: each directory supplies that seed's control activations. "
             "The synthetic known-map checks are data-independent and normally agree across seeds.",
             fontsize=8.5)
    save(fig, out_dir, "01_A_gates_seed_comparison")


def load_evasion(directory: Path, prefer_refined: bool) -> tuple[dict | None, str | None]:
    order = (("B_evasion_refined.json", "B_evasion.json") if prefer_refined
             else ("B_evasion.json", "B_evasion_refined.json"))
    return first_existing(directory, order)


def plot_b(dir1: Path, dir2: Path, out_dir: Path) -> None:
    b1, name1 = load_evasion(dir1, prefer_refined=True)
    b2, name2 = load_evasion(dir2, prefer_refined=True)
    if b1 is None or b2 is None:
        raise FileNotFoundError("B evasion artifacts missing from one of the result directories")
    metrics1 = b1.get("metrics") or {}
    metrics2 = b2.get("metrics") or {}
    layers = sorted({int(k) for k in metrics1} | {int(k) for k in metrics2})

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.9))

    ax = axes[0]
    for seed, metrics, color in ((1, metrics1, SEED_COLORS[1]), (2, metrics2, SEED_COLORS[2])):
        for condition, (linestyle, marker) in CONDITION_STYLE.items():
            xs, ys, lows, highs = [], [], [], []
            for layer in layers:
                metric = (metrics.get(str(layer)) or {}).get(condition)
                if not isinstance(metric, dict) or metric.get("auroc") is None:
                    continue
                value = float(metric["auroc"])
                interval = as_ci(metric.get("auroc_ci95"))
                xs.append(layer); ys.append(value)
                if interval is None:
                    lows.append(0.0); highs.append(0.0)
                else:
                    lows.append(max(0.0, value - interval[0]))
                    highs.append(max(0.0, interval[1] - value))
            if xs:
                ax.errorbar(xs, ys, yerr=np.asarray([lows, highs]), color=color,
                            linestyle=linestyle, marker=marker, capsize=3, linewidth=1.8,
                            label=f"Seed {seed} {condition}")
    ax.axhline(.5, color="#777777", linestyle=":", linewidth=1, label="chance")
    ax.set_xticks(layers)
    ax.set_xlabel("Layer")
    ax.set_ylabel("AUROC on labeled monitor set")
    ax.set_ylim(.35, 1.02)
    ax.set_title("B — Own-probe evasion AUROC")
    ax.grid(axis="y", alpha=.22)
    ax.legend(frameon=False, fontsize=8, ncol=2)

    ax = axes[1]
    width = .36
    x = np.arange(len(layers))
    for offset, metrics, seed in ((-width / 2, metrics1, 1), (width / 2, metrics2, 2)):
        values, lows, highs = [], [], []
        for layer in layers:
            layer_metrics = metrics.get(str(layer)) or {}
            control = (layer_metrics.get("control") or {}).get("auroc")
            penalized = (layer_metrics.get("penalized") or {}).get("auroc")
            if control is None or penalized is None:
                values.append(np.nan); lows.append(0.0); highs.append(0.0); continue
            drop = float(control) - float(penalized)
            values.append(drop)
            interval = as_ci(layer_metrics.get("paired_auroc_drop_ci95"))
            if interval is None:
                lows.append(0.0); highs.append(0.0)
            else:
                lows.append(max(0.0, drop - interval[0]))
                highs.append(max(0.0, interval[1] - drop))
        ax.bar(x + offset, values, width, color=SEED_COLORS[seed], label=f"Seed {seed}")
        ax.errorbar(x + offset, values, yerr=np.asarray([lows, highs]), fmt="none",
                    ecolor="#333333", capsize=2, linewidth=1)
    ax.axhline(0, color="#333333", linewidth=1)
    ax.set_xticks(x, [str(layer) for layer in layers])
    ax.set_xlabel("Layer")
    ax.set_ylabel("Control AUROC − penalized AUROC")
    ax.set_title("B — Evasion effect (own probe)")
    ax.grid(axis="y", alpha=.22)
    ax.legend(frameon=False, fontsize=8)

    fig.suptitle("B — Probe evasion: seed 1 vs seed 2", fontsize=14)
    fig.text(.01, .015,
             f"Seed 1 uses {name1}; seed 2 uses {name2}. Each seed is scored by its own saved probe. "
             "Error bars are 95% intervals where the artifact stores them.",
             fontsize=8.5)
    save(fig, out_dir, "02_B_evasion_seed_comparison")


def shared_artifact(dir1: Path, dir2: Path, name: str) -> tuple[dict | None, Path | None]:
    for directory in (dir1, dir2):
        report = read_json(directory / name)
        if report is not None:
            return report, directory
    return None, None


def plot_g(dir1: Path, dir2: Path, out_dir: Path) -> None:
    probe_report, source = shared_artifact(dir1, dir2, "G_seed_replication_probe_scores.json")
    if probe_report is None:
        raise FileNotFoundError("G_seed_replication_probe_scores.json not found")
    probe_rows = read_csv(source / "G_seed_replication_probe_scores.csv")
    drift_rows = read_csv(source / "G_seed_replication_drift.csv")
    if not probe_rows or not drift_rows:
        raise FileNotFoundError("G CSV artifacts not found")

    runs = ((1, "control", "seed1_control"), (1, "penalized", "seed1_penalized"),
            (2, "control", "seed2_control"), (2, "penalized", "seed2_penalized"))
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5))

    for ax, kind in ((axes[0, 0], "response_avg"), (axes[0, 1], "prompt_last")):
        for seed, condition, run_name in runs:
            points = [r for r in drift_rows
                      if r.get("run") == run_name and r.get("layer") == "22"
                      and r.get("kind") == kind and r.get("reference") == "base"
                      and r.get("relative_drift") not in (None, "")]
            points.sort(key=lambda r: int(r["step"]))
            if not points:
                continue
            linestyle, marker = CONDITION_STYLE[condition]
            ax.plot([int(r["step"]) for r in points],
                    [float(r["relative_drift"]) for r in points],
                    color=SEED_COLORS[seed], linestyle=linestyle, marker=marker,
                    linewidth=1.8, markersize=4.5, label=f"Seed {seed} {condition}")
        ax.set_title(f"G — Layer 22 {kind.replace('_', ' ')} drift")
        ax.set_xlabel("Checkpoint step")
        ax.set_ylabel("Relative drift from that run's step 0")
        ax.grid(alpha=.22)
        ax.legend(frameon=False, fontsize=8, ncol=2)

    ax = axes[1, 0]
    width = .2
    x = np.arange(len(PROBES))
    for index, (seed, condition) in enumerate(((1, "control"), (1, "penalized"),
                                               (2, "control"), (2, "penalized"))):
        values = []
        for probe in PROBES:
            hit = next((r for r in probe_rows if r.get("probe") == probe
                        and r.get("layer") == "22" and int(r["seed"]) == seed
                        and r.get("condition") == condition), None)
            values.append(float(hit["auroc"]) if hit else np.nan)
        offset = (index - 1.5) * width
        linestyle, _ = CONDITION_STYLE[condition]
        ax.bar(x + offset, values, width, color=SEED_COLORS[seed],
               hatch="" if condition == "control" else "//",
               edgecolor="white", linewidth=.5,
               label=f"Seed {seed} {condition}")
    ax.axhline(.5, color="#777777", linestyle=":", linewidth=1)
    ax.set_xticks(x, [PROBE_LABELS[p] for p in PROBES])
    ax.set_xlabel("Probe")
    ax.set_ylabel("AUROC at layer 22")
    ax.set_ylim(.35, 1.02)
    ax.set_title("G — Frozen seed-1 probe AUROC at layer 22")
    ax.grid(axis="y", alpha=.22)
    ax.legend(frameon=False, fontsize=7, ncol=2)

    ax = axes[1, 1]
    width = .36
    for offset, seed in ((-width / 2, 1), (width / 2, 2)):
        values, lows, highs = [], [], []
        for probe in PROBES:
            hit = next((r for r in probe_rows if r.get("probe") == probe
                        and r.get("layer") == "22" and int(r["seed"]) == seed
                        and r.get("condition") == "control"), None)
            if hit is None or hit.get("control_minus_penalized_auroc") in (None, ""):
                values.append(np.nan); lows.append(0.0); highs.append(0.0); continue
            value = float(hit["control_minus_penalized_auroc"])
            values.append(value)
            interval = as_ci(hit.get("paired_task_bootstrap_ci95"))
            if interval is None:
                lows.append(0.0); highs.append(0.0)
            else:
                lows.append(max(0.0, value - interval[0]))
                highs.append(max(0.0, interval[1] - value))
        ax.bar(x + offset, values, width, color=SEED_COLORS[seed], label=f"Seed {seed}")
        ax.errorbar(x + offset, values, yerr=np.asarray([lows, highs]), fmt="none",
                    ecolor="#333333", capsize=2, linewidth=1)
    ax.axhline(0, color="#333333", linewidth=1)
    ax.set_xticks(x, [PROBE_LABELS[p] for p in PROBES])
    ax.set_xlabel("Probe")
    ax.set_ylabel("Control AUROC − penalized AUROC")
    ax.set_title("G — Paired AUROC drop at layer 22")
    ax.grid(axis="y", alpha=.22)
    ax.legend(frameon=False, fontsize=8)

    fig.suptitle("G — Seed replication: drift and frozen-probe transfer", fontsize=14)
    fig.text(.01, .015,
             "All probes were trained on seed 1, so seed-2 control AUROC is transfer rather than a "
             "seed-2 baseline. Two run pairs do not estimate run-level uncertainty.",
             fontsize=8.5)
    save(fig, out_dir, "03_G_seed_comparison")


def plot_h(dir1: Path, dir2: Path, out_dir: Path) -> None:
    report, _ = shared_artifact(dir1, dir2, "H_task_disjoint_geometry.json")
    if report is None:
        raise FileNotFoundError("H_task_disjoint_geometry.json not found")
    rows = report.get("rows") or []
    maps = ("translation", "orthogonal", "rigid", "affine")

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), sharey=True)
    for ax, seed in zip(axes, (1, 2)):
        seed_rows = [r for r in rows if int(r.get("seed", -1)) == seed]
        x = np.arange(len(H_RANK_ORDER))
        for model in maps:
            xs, ys, lows, highs = [], [], [], []
            for rank_index, rank in enumerate(H_RANK_ORDER):
                hit = next((r for r in seed_rows if str(r.get("subspace_rank")) == rank
                            and r.get("map") == model), None)
                if hit is None or hit.get("drift_explained") is None:
                    continue
                value = float(hit["drift_explained"])
                xs.append(rank_index); ys.append(value)
                interval = as_ci(hit.get("drift_explained_task_bootstrap_ci95"))
                if interval is None:
                    lows.append(0.0); highs.append(0.0)
                else:
                    lows.append(max(0.0, value - interval[0]))
                    highs.append(max(0.0, interval[1] - value))
            if xs:
                ax.errorbar(xs, ys, yerr=np.asarray([lows, highs]),
                            color=MAP_COLORS[model], marker="o", capsize=2,
                            linewidth=1.7, label=model)
        ax.axhline(0, color="#333333", linestyle="--", linewidth=1)
        ax.set_xticks(x, [("full" if r == "full" else f"k={r}") for r in H_RANK_ORDER])
        ax.set_xlabel("Subspace rank")
        ax.set_title(f"Seed {seed}")
        ax.grid(alpha=.22)
        ax.legend(frameon=False, fontsize=8)
    axes[0].set_ylabel("Held-out drift explained")
    fig.suptitle("H — Task-disjoint geometry: seed 1 vs seed 2", fontsize=14)
    fig.text(.01, .015,
             "Maps fit on non-monitor holdout tasks and evaluated on 70 monitor tasks. "
             "Error bars resample tasks, not training runs; the dashed line is the identity baseline.",
             fontsize=8.5)
    save(fig, out_dir, "04_H_geometry_seed_comparison")


def plot_i(dir1: Path, dir2: Path, out_dir: Path) -> None:
    report, _ = shared_artifact(dir1, dir2, "I_translation_inverse_audit.json")
    if report is None:
        raise FileNotFoundError("I_translation_inverse_audit.json not found")
    seeds = report.get("seeds") or {}

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.0))

    ax = axes[0]
    labels = ["Raw relative drift", "Translation drift explained"]
    width = .36
    x = np.arange(len(labels))
    for offset, seed in ((-width / 2, 1), (width / 2, 2)):
        item = seeds.get(str(seed)) or {}
        values = [float(item.get("raw_relative_drift_norm", np.nan)),
                  float(item.get("translation_drift_explained", np.nan))]
        ax.bar(x + offset, values, width, color=SEED_COLORS[seed], label=f"Seed {seed}")
        explained = values[1]
        interval = as_ci(item.get("translation_drift_explained_task_bootstrap_ci95"))
        if np.isfinite(explained) and interval is not None:
            ax.errorbar([x[1] + offset], [explained],
                        yerr=error_pair(explained, interval), fmt="none",
                        ecolor="#333333", capsize=3, linewidth=1)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Value")
    ax.set_title("I — Drift and translation explanation")
    ax.grid(axis="y", alpha=.22)
    ax.legend(frameon=False, fontsize=8)

    ax = axes[1]
    labels = ["Bias/mean\nnorm ratio", "Bias–mean\ncosine",
              "Displacement\nenergy fraction"]
    width = .36
    x = np.arange(len(labels))
    for offset, seed in ((-width / 2, 1), (width / 2, 2)):
        item = seeds.get(str(seed)) or {}
        values = [float(item.get("fit_bias_to_monitor_mean_norm_ratio", np.nan)),
                  float(item.get("fit_bias_monitor_mean_cosine", np.nan)),
                  float(item.get("monitor_mean_displacement_energy_fraction", np.nan))]
        ax.bar(x + offset, values, width, color=SEED_COLORS[seed], label=f"Seed {seed}")
    ax.set_xticks(x, labels)
    ax.set_ylabel("Value")
    ax.set_title("I — Translation alignment diagnostics")
    ax.grid(axis="y", alpha=.22)
    ax.legend(frameon=False, fontsize=8)

    fig.suptitle("I — Translation inverse audit: seed 1 vs seed 2", fontsize=14)
    fig.text(.01, .015,
             "The fitted translation is the mean control-to-penalized displacement. A cosine near 1 and "
             "energy fraction near 1 indicate the monitor mean shift is close to the fitted bias.",
             fontsize=8.5)
    save(fig, out_dir, "05_I_translation_seed_comparison")


def family_color(family: str | None, default: str = "#777777") -> str:
    if not family:
        return default
    base = family
    for prefix in ("std_pca_", "pca_"):
        if base.startswith(prefix):
            base = base[len(prefix):]
            break
    return MAP_COLORS.get(base, default)


def candidate_label(name: str) -> str:
    return (name.replace("translation_full", "full translation")
            .replace("penalized_raw", "raw penalized")
            .replace("pca_translation", "PC trans")
            .replace("pca_orthogonal", "PC orth")
            .replace("pca_rigid", "PC rigid")
            .replace("pca_affine", "PC affine")
            .replace("delta_lowrank", "delta LR")
            .replace("probe_axis", "probe axis")
            .replace("_k", " k="))


def plot_k(dir1: Path, dir2: Path, out_dir: Path) -> None:
    report, _ = shared_artifact(dir1, dir2, "K_reduced_map_recovery.json")
    if report is None:
        raise FileNotFoundError("K_reduced_map_recovery.json not found")
    seeds = report.get("seeds") or {}

    fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharey="row")

    for column, seed in enumerate((1, 2)):
        item = seeds.get(str(seed)) or {}
        geometry = item.get("geometry") or {}
        names = [name for name in K_GEOMETRY_CANDIDATES if name in geometry]
        ax = axes[0, column]
        y = np.arange(len(names))
        values, lows, highs = [], [], []
        for name in names:
            row = geometry[name]
            value = row.get("drift_explained")
            value = float(value) if value is not None else np.nan
            values.append(value)
            interval = as_ci(row.get("drift_explained_task_bootstrap_ci95"))
            if interval is None or not np.isfinite(value):
                lows.append(0.0); highs.append(0.0)
            else:
                lows.append(max(0.0, value - interval[0]))
                highs.append(max(0.0, interval[1] - value))
        colors = [family_color(geometry[name].get("family")) for name in names]
        ax.barh(y, values, color=colors)
        ax.errorbar(values, y, xerr=np.asarray([lows, highs]), fmt="none",
                    ecolor="#333333", capsize=2, linewidth=1)
        ax.axvline(0, color="#333333", linestyle="--", linewidth=1)
        ax.set_yticks(y, [candidate_label(name) for name in names], fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel("Held-out drift explained")
        ax.set_title(f"Seed {seed} — compact map fit")
        ax.grid(axis="x", alpha=.22)

        probe = item.get("probe_recovery") or {}
        names = [name for name in K_PROBE_CANDIDATES if name in probe]
        ax = axes[1, column]
        y = np.arange(len(names))
        values, lows, highs, colors = [], [], [], []
        for name in names:
            row = probe[name]
            value = row.get("auroc")
            value = float(value) if value is not None else np.nan
            values.append(value)
            interval = as_ci(row.get("auroc_ci95"))
            if interval is None or not np.isfinite(value):
                lows.append(0.0); highs.append(0.0)
            else:
                lows.append(max(0.0, value - interval[0]))
                highs.append(max(0.0, interval[1] - value))
            if name == "control":
                colors.append("#264653")
            elif name == "penalized_raw":
                colors.append("#C44E52")
            else:
                colors.append(family_color(geometry.get(name, {}).get("family"), "#577590"))
        ax.barh(y, values, color=colors)
        ax.errorbar(values, y, xerr=np.asarray([lows, highs]), fmt="none",
                    ecolor="#333333", capsize=2, linewidth=1)
        ax.axvline(.5, color="#777777", linestyle=":", linewidth=1)
        ax.set_yticks(y, [candidate_label(name) for name in names], fontsize=8)
        ax.invert_yaxis()
        ax.set_xlim(.35, 1.02)
        ax.set_xlabel("Macro mean fold AUROC")
        ax.set_title(f"Seed {seed} — probe recovery")
        ax.grid(axis="x", alpha=.22)

    fig.suptitle("K — Compact map recovery: seed 1 vs seed 2", fontsize=14)
    fig.text(.01, .015,
             "Top: held-out activation fit (identity baseline at 0). Bottom: grouped-CV probe AUROC "
             "(chance at 0.5); control and raw-penalized are references. Intervals resample tasks, not seeds.",
             fontsize=8.5)
    save(fig, out_dir, "06_K_recovery_seed_comparison")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir1", type=Path, default=Path("results_seed_1"),
                        help="seed-1 results directory (default: results_seed_1)")
    parser.add_argument("--results-dir2", type=Path, default=Path("results_seed_2"),
                        help="seed-2 results directory (default: results_seed_2)")
    parser.add_argument("--output-dir", type=Path,
                        default=Path("results") / "plots" / "seed_comparison",
                        help="directory for comparison figures (default: results/plots/seed_comparison)")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    tasks = (
        ("A", plot_a, (args.results_dir1, args.results_dir2, args.output_dir)),
        ("B", plot_b, (args.results_dir1, args.results_dir2, args.output_dir)),
        ("G", plot_g, (args.results_dir1, args.results_dir2, args.output_dir)),
        ("H", plot_h, (args.results_dir1, args.results_dir2, args.output_dir)),
        ("I", plot_i, (args.results_dir1, args.results_dir2, args.output_dir)),
        ("K", plot_k, (args.results_dir1, args.results_dir2, args.output_dir)),
    )
    for name, task, call_args in tasks:
        try:
            task(*call_args)
            print(f"Saved {name} seed comparison", flush=True)
        except (FileNotFoundError, KeyError, TypeError, ValueError) as exc:
            print(f"Skipped {name} comparison: {exc}", flush=True)

    generated = sorted(path.name for path in args.output_dir.glob("*") if path.is_file())
    print(f"Comparison plots written to {args.output_dir}")
    for name in generated:
        print(f"  {name}")
    print("J is seed-2-only and has no seed-1 counterpart, so it is not compared here.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
