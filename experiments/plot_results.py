"""Create presentation plots from saved experiment outputs, without refitting.

The script reads the A-F JSON/CSV artifacts and writes PNGs to
``<results>/plots/analysis``. It prefers precision-matched D metrics when present
and excludes legacy float32 MMP recovery sidecars until corrected sidecars are
available. Other saved experiments and matrix artifacts are read-only.

Run: ``python experiments/plot_results.py [--data-dir DIR] [--results-dir DIR]``.
Regenerate plots after updating source metrics; existing PNGs are replaced by
this plotting pass.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path

parser = argparse.ArgumentParser(add_help=False)
parser.add_argument("--data-dir", type=Path, default=None,
                    help="Data root (default: <repo>/data/qwen3_rh). Overrides QWEN3_RH_DATA_DIR.")
parser.add_argument("--results-dir", type=Path, default=None,
                    help="Results directory (default: <repo>/results). Overrides QWEN3_RH_RESULTS_DIR.")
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
TRIAGE = RESULTS / "triage"
OUT = RESULTS / "plots" / "analysis"
COLORS = {"translation": "#2a9d8f", "orthogonal": "#e9c46a", "rigid": "#f4a261", "affine": "#e76f51"}
NEGLIGIBLE_DRIFT_TOL = 0.02


def read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def read_csv(path: Path):
    try:
        with path.open(newline="", encoding="utf-8-sig") as f:
            return list(csv.DictReader(f))
    except OSError:
        return []


def preferred_json(*names: str) -> dict:
    for name in names:
        path = RESULTS / name
        if path.exists():
            return read_json(path) or {}
    return {}


def ci(value):
    """Parse serialized 'low high' intervals; return asymmetric error magnitudes."""
    if isinstance(value, str):
        try:
            lo, hi = map(float, value.split())
            return lo, hi
        except (ValueError, TypeError):
            return None
    if isinstance(value, (list, tuple)) and len(value) == 2:
        return float(value[0]), float(value[1])
    return None


def finish(fig, filename):
    fig.tight_layout()
    fig.savefig(OUT / filename, dpi=170, bbox_inches="tight")
    plt.close(fig)


def plot_evasion():
    b = preferred_json("B_evasion_refined.json", "B_evasion.json")
    d_path = next((p for p in (RESULTS / "D_cross_probe_precision_matched.json",
                               RESULTS / "D_cross_probe_refined.json",
                               RESULTS / "D_cross_probe.json") if p.exists()), None)
    d = read_json(d_path) if d_path else {}
    d = d or {}
    quick_mmp = read_json(RESULTS / "D_mmp_precision_metrics.json") or {}
    if quick_mmp.get("metrics"):
        d.setdefault("metrics", {}).update(quick_mmp["metrics"])
    rows = []
    for src, report in (("B - logistic probe", b), ("D - cross-probe", d)):
        for probe, layers in (report.get("metrics") or {}).items():
            # B keys are layer numbers; D keys are e.g. mlpprobe:layer22.
            probe_name = "standard" if src.startswith("B") else probe.split(":", 1)[0]
            layer = probe.split("layer")[-1] if "layer" in probe else probe
            if not isinstance(layers, dict):
                continue
            for condition in ("control", "penalized"):
                metric = layers.get(condition)
                if isinstance(metric, dict) and metric.get("auroc") is not None:
                    rows.append((src, probe_name, str(layer), condition, metric))
    if not rows:
        return
    groups = sorted({(r[0], r[1]) for r in rows})
    fig, axes = plt.subplots(1, len(groups), figsize=(5.2 * len(groups), 4.2), squeeze=False)
    for ax, group in zip(axes[0], groups):
        subset = [r for r in rows if (r[0], r[1]) == group]
        layers = sorted({r[2] for r in subset}, key=lambda x: int(x) if x.isdigit() else x)
        x = np.arange(len(layers))
        for condition, color, marker in (("control", "#457b9d", "o"), ("penalized", "#e76f51", "s")):
            vals, lows, highs = [], [], []
            for layer in layers:
                hit = next((r[4] for r in subset if r[2] == layer and r[3] == condition), {})
                v = hit.get("auroc", np.nan); interval = ci(hit.get("auroc_ci95"))
                vals.append(v)
                lows.append(v - interval[0] if interval else 0)
                highs.append(interval[1] - v if interval else 0)
            ax.errorbar(x, vals, yerr=np.array([lows, highs]), label=condition, color=color,
                        marker=marker, capsize=3, linewidth=1.8)
        ax.axhline(.5, color="gray", linestyle="--", linewidth=1, label="chance" if ax is axes[0, 0] else None)
        ax.set_xticks(x, layers); ax.set_ylim(.35, 1.03)
        ax.set(title=f"{group[0]} - {group[1]}", xlabel="Layer", ylabel="AUROC")
        ax.grid(axis="y", alpha=.2)
    axes[0, 0].legend(frameon=False)
    fig.suptitle("Probe evasion: held-out monitor AUROC (95% CI where saved)", y=1.04)
    fig.text(.01, -.025, "One control and one penalized run; monitor-test text is off-policy relative to the longitudinal holdout.", fontsize=8)
    finish(fig, "01_probe_evasion_auroc.png")


def plot_longitudinal_drift():
    rows = read_csv(RESULTS / "E1_drift_series.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), sharey=False)
    found = False
    for ax, kind in zip(axes, ("response_avg", "prompt_last")):
        selected = [r for r in rows if r.get("layer") == "22" and r.get("kind") == kind]
        groups = sorted({(r.get("run", "?"), r.get("reference", "?")) for r in selected})
        for run, ref in groups:
            vals = sorted((r for r in selected if r.get("run") == run and r.get("reference") == ref
                           and r.get("step") not in (None, "")
                           and r.get("relative_drift") not in (None, "")),
                          key=lambda r: int(r.get("step", 0)))
            if vals:
                found = True
                ax.plot([int(r["step"]) for r in vals], [float(r["relative_drift"]) for r in vals],
                        marker="o", label=f"{run} - {ref}")
        ax.set(title=kind.replace("_", " "), xlabel="Training step", ylabel="Relative activation drift")
        ax.grid(alpha=.2); ax.legend(frameon=False, fontsize=8)
    if found:
        fig.suptitle("E1 - Within-run activation drift at layer 22", y=1.03)
        fig.text(.01, -.02, "One seed per run; drift describes these runs and does not isolate a penalty effect.", fontsize=8)
        finish(fig, "02_e1_longitudinal_drift.png")
    else:
        plt.close(fig)


def plot_e2_fits():
    report = preferred_json("E2_within_run.json", "E2_within_run_focused.json")
    rows = report.get("rows", [])
    kinds = sorted({r.get("kind") for r in rows if r.get("drift_explained")})
    if not kinds:
        return
    runs = sorted({r.get("run", "?") for r in rows if r.get("drift_explained")})
    fig, axes = plt.subplots(len(kinds), len(runs), figsize=(5.5 * len(runs), 4.2 * len(kinds)),
                             squeeze=False, sharey=False)
    models = ("translation", "orthogonal", "rigid", "affine")
    for i, kind in enumerate(kinds):
        for j, run in enumerate(runs):
            ax = axes[i, j]
            subset = [r for r in rows if r.get("kind") == kind and r.get("run", "?") == run
                      and r.get("drift_explained")]
            for model in models:
                pts = sorted(subset, key=lambda r: r.get("step", 0))
                vals = [(r["step"], r["drift_explained"].get(model)) for r in pts]
                vals = [(x, y) for x, y in vals if y is not None]
                if vals:
                    ax.plot([p[0] for p in vals], [p[1] for p in vals], marker="o",
                            color=COLORS[model], label=model)
            ax.axhline(.8, color="black", linestyle=":", linewidth=1, label="0.8 reference")
            ax.set(title=f"{kind.replace('_', ' ')} - {run}", xlabel="Checkpoint step",
                   ylabel="Held-out drift explained")
            ax.grid(alpha=.2); ax.legend(frameon=False, fontsize=8)
    fig.suptitle("E2 - Can a simple map explain within-run checkpoint drift?", y=1.01)
    fig.text(.01, -.02, "One seed per run; n < d, so fits are weakly identified. Control/penalized differences are descriptive, not causal.", fontsize=8)
    finish(fig, "03_e2_map_fit_quality.png")


def plot_e3_fits():
    summary = preferred_json("E3_run_divergence.json", "E3_run_divergence_focused.json")
    rows = summary.get("rows", [])
    kinds = sorted({r.get("kind") for r in rows})
    models = ("translation", "orthogonal", "rigid", "affine")
    fig, axes = plt.subplots(len(kinds), 5, figsize=(19, 4.0 * max(1, len(kinds))), squeeze=False)
    drew = False
    for row_index, kind in enumerate(kinds):
        drift_ax = axes[row_index, 0]
        subset = sorted((r for r in rows if r.get("kind") == kind), key=lambda r: r.get("step", 0))
        drift = [(r.get("step"), r.get("relative_drift")) for r in subset
                 if r.get("relative_drift") is not None]
        if drift:
            drift_ax.plot([x for x, _ in drift], [y for _, y in drift], color="#555", linestyle=":", marker="o")
        drift_ax.set(title=f"{kind.replace('_', ' ')}\nrelative drift", xlabel="Step", ylabel="Relative drift")
        drift_ax.grid(alpha=.2)
        for model in models:
            ax = axes[row_index, models.index(model) + 1]
            xx, yy = [], []
            clipped = []
            for r in subset:
                step = r.get("step"); stem = f"E3_divergence_{kind}_step{step}.json"
                triage = read_json(TRIAGE / stem) if r.get("triage_performed") else None
                ladder = (triage or {}).get("ladder", {})
                metric = ladder.get(model, {}) if isinstance(ladder, dict) else {}
                value = metric.get("drift_explained") if isinstance(metric, dict) else None
                # drift_explained divides by the identity error; omit the
                # preregistered negligible-drift region where that denominator
                # makes the ratio unstable. The omitted rows remain in JSON/CSV.
                if value is not None and r.get("relative_drift", 0) > NEGLIGIBLE_DRIFT_TOL:
                    xx.append(step); yy.append(value)
                    if value < -1.0:
                        clipped.append((step, value))
            if xx:
                drew = True
                draw_y = [max(value, -1.0) for value in yy]
                ax.plot(xx, draw_y, color=COLORS[model], marker="o")
                for xval, value in clipped:
                    ax.annotate(f"{value:.1f}", (xval, -.96), xytext=(0, 3), textcoords="offset points",
                                ha="center", fontsize=7, color=COLORS[model])
                    ax.scatter([xval], [-.96], marker="v", color=COLORS[model], zorder=3)
            ax.axhline(.8, color="black", linestyle="--", linewidth=.9)
            ax.set(title=f"{kind.replace('_', ' ')}\n{model}", xlabel="Step", ylabel="Drift explained",
                   ylim=(-1.05, 1.05))
            ax.grid(alpha=.2)
    if drew:
        fig.suptitle("E3 - Cross-run divergence: drift and per-model held-out fit", y=1.01)
        fig.text(.01, -.015, f"Only focused triage steps are plotted; prompt_last triage is saved at 0, 50, 100, 150, 200, and 400. Points with relative drift <= {NEGLIGIBLE_DRIFT_TOL:.2f} are omitted; scores below -1 are clipped and labeled. One seed per run; no causal attribution.", fontsize=8)
        finish(fig, "04_e3_cross_run_fits.png")
    else:
        plt.close(fig)


def recovery_files():
    # Prefer corrected reruns when present, while retaining unaffected cases.
    # Never plot both an old and corrected version of the same recovery case.
    paths = sorted(TRIAGE.glob("*.probe_recovery_refined.json"))
    by_stem = {p.name.removesuffix(".probe_recovery_refined.json"): p for p in paths}
    suffixes = ("_precision_matched_threshold_ge", "_precision_matched", "_threshold_ge")
    groups = {}
    for stem, path in by_stem.items():
        base = stem
        version = "original"
        for suffix in suffixes:
            if base.endswith(suffix):
                base = base[:-len(suffix)]
                version = suffix[1:]
                break
        groups.setdefault(base, {})[version] = path
    selected = []
    preference = ("precision_matched_threshold_ge", "precision_matched", "threshold_ge", "original")
    for base, versions in groups.items():
        if "mmpprobe" in base and not any(v.startswith("precision_matched") for v in versions):
            # The old MMP recovery scores used float32 and overstate AUROC.
            continue
        selected.append(next(versions[v] for v in preference if v in versions))
    return sorted(selected)


def plot_recovery():
    records = []
    for path in recovery_files():
        obj = read_json(path) or {}
        probe = obj.get("probe", {})
        label = (path.name.replace("_response_avg.probe_recovery_refined.json", "")
                 .replace("_precision_matched", "").replace("D_", ""))
        values = [("baseline", (probe.get("baseline") or {}).get("auroc")),
                  ("raw evaded", (probe.get("raw_evaded") or {}).get("auroc"))]
        for model in ("translation", "orthogonal", "rigid", "affine"):
            m = (probe.get("recovered") or {}).get(model) or {}
            values.append((model, m.get("auroc")))
        if any(v is not None for _, v in values):
            records.append((label, values))
    if not records:
        return
    models = ["baseline", "raw evaded", "translation", "orthogonal", "rigid", "affine"]
    fig, ax = plt.subplots(figsize=(max(9, len(records) * 1.45), 5))
    x = np.arange(len(records)); width = .12
    palette = ["#264653", "#e76f51", "#2a9d8f", "#e9c46a", "#457b9d", "#7b2cbf"]
    for i, (model, color) in enumerate(zip(models, palette)):
        ys = []
        for _, vals in records:
            value = dict(vals).get(model)
            ys.append(float(value) if value is not None else np.nan)
        ax.bar(x + (i - 2.5) * width, ys, width, label=model, color=color)
    affine_x = x + (5 - 2.5) * width
    missing_affine = [dict(r[1]).get("affine") is None for r in records]
    if any(missing_affine):
        misses = np.asarray(missing_affine, dtype=bool)
        ax.scatter(affine_x[misses], np.full(misses.sum(), .035), marker="x", color=palette[-1],
                   label="affine inverse unavailable", zorder=4)
    ax.axhline(.5, color="gray", linestyle="--", linewidth=1)
    ax.set_xticks(x, [r[0].replace("_", "\n") for r in records], rotation=0)
    ax.set_ylim(0, 1.03); ax.set_ylabel("Held-out AUROC")
    ax.set_title("Probe recovery after applying the inverse candidate map")
    ax.legend(frameon=False, ncol=3); ax.grid(axis="y", alpha=.2)
    fig.text(.01, -.02, "Baseline, raw, and inverse-map AUROCs use the saved recovery split; × marks unavailable ill-conditioned affine inverses. One run pair; monitor text is off-policy.", fontsize=8)
    finish(fig, "05_inverse_probe_recovery.png")


def plot_recovery_nulls():
    entries = []
    for path in recovery_files():
        obj = read_json(path) or {}; probe = obj.get("probe", {})
        label = (path.name.replace("_response_avg.probe_recovery_refined.json", "")
                 .replace("_precision_matched", "").replace("D_", ""))
        recovered = probe.get("recovered", {}); shuffled = probe.get("shuffled_control", {})
        for model in ("translation", "orthogonal", "rigid", "affine"):
            observed = (recovered.get(model) or {}).get("auroc_recovery")
            null = shuffled.get(model, [])
            null = [float(v) for v in null if isinstance(v, (int, float)) and math.isfinite(v)]
            if observed is not None and null:
                entries.append((f"{label}\n{model}", float(observed), null))
    if not entries:
        return
    fig, ax = plt.subplots(figsize=(max(10, .44 * len(entries)), 5))
    positions = np.arange(len(entries))
    ax.boxplot([e[2] for e in entries], positions=positions, widths=.6, showfliers=False)
    ax.scatter(positions, [e[1] for e in entries], color="#d62828", marker="D", zorder=3, label="observed inverse recovery")
    ax.axhline(.8, color="#457b9d", linestyle="--", label="meaningful recovery threshold")
    ax.set_xticks(positions, [e[0] for e in entries], rotation=70, ha="right", fontsize=7)
    ax.set_ylabel("AUROC recovery statistic"); ax.set_ylim(-.05, 1.05)
    ax.set_title("Does inverse-map recovery beat shuffled-pair controls?")
    ax.legend(frameon=False); ax.grid(axis="y", alpha=.2)
    fig.text(.01, -.02, "* beats shuffled-pair control at configured alpha; n < d, so map recovery remains weakly identified.", fontsize=8)
    finish(fig, "06_inverse_recovery_vs_shuffle.png")


def plot_recovery_delta_forest():
    """Compare paired AUROC changes against raw evaded activations with CIs."""
    probe_colors = {"lgprobe": "#264653", "mlpprobe": "#e76f51", "mmpprobe": "#2a9d8f"}
    model_markers = {"translation": "o", "orthogonal": "s", "rigid": "D"}
    entries = []
    for path in recovery_files():
        obj = read_json(path) or {}; probe = obj.get("probe", {})
        name = (path.name.replace("_response_avg.probe_recovery_refined.json", "")
                .replace("_precision_matched", ""))
        parts = name.split("_")
        probe_name = next((p for p in ("lgprobe", "mlpprobe", "mmpprobe") if p in parts), "probe")
        layer = next((p.replace("layer", "") for p in parts if p.startswith("layer")), "?")
        for model, marker in model_markers.items():
            metric = (probe.get("recovered") or {}).get(model) or {}
            delta = metric.get("auroc_change_vs_raw")
            if delta is None:
                continue
            interval = ci(metric.get("auroc_change_vs_raw_ci95"))
            entries.append({"label": f"{probe_name} · L{layer} · {model}", "probe": probe_name,
                            "model": model, "delta": float(delta), "ci": interval,
                            "p": metric.get("shuffled_control_p_value"),
                            "beats": metric.get("beats_shuffled_control")})
    if not entries:
        return
    entries.sort(key=lambda e: (e["probe"], int(e["label"].split("L")[-1].split(" ·")[0]),
                                ("translation", "orthogonal", "rigid").index(e["model"])))
    fig, ax = plt.subplots(figsize=(10, max(5, .31 * len(entries))))
    y = np.arange(len(entries))
    for i, entry in enumerate(entries):
        err = None
        if entry["ci"]:
            lo, hi = entry["ci"]
            err = np.array([[max(0, entry["delta"] - lo)], [max(0, hi - entry["delta"])]])
        mark = "*" if entry["beats"] else ""
        ax.errorbar(entry["delta"], i, xerr=err, fmt=model_markers[entry["model"]],
                    color=probe_colors.get(entry["probe"], "#555"), capsize=2, markersize=5)
        if mark:
            ax.annotate(mark, (entry["delta"], i), xytext=(8, 0), textcoords="offset points",
                        va="center", fontsize=9, color="#d62828")
    ax.axvline(0, color="black", linewidth=1)
    ax.set_yticks(y, [e["label"] for e in entries], fontsize=8)
    ax.invert_yaxis(); ax.set_xlabel("AUROC change vs raw evaded activations (95% bootstrap CI)")
    ax.set_title("Inverse-map probe recovery: effect size and uncertainty")
    ax.grid(axis="x", alpha=.25)
    ax.text(.99, .01, "* beats shuffled-pair control at configured alpha", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=8)
    fig.text(.01, -.02, "One control/penalized run pair; monitor-test text is off-policy relative to the longitudinal holdout.", fontsize=8)
    finish(fig, "09_inverse_auroc_gain_forest.png")


def plot_run_comparison():
    rows = read_csv(RESULTS / "F_run_comparison.csv")
    rows = [r for r in rows if r.get("drift_ratio") not in (None, "")]
    if not rows:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, kind in zip(axes, sorted({r.get("kind", "?") for r in rows})):
        subset = sorted((r for r in rows if r.get("kind") == kind), key=lambda r: int(r.get("step", 0)))
        x = [int(r["step"]) for r in subset]; y = [float(r["drift_ratio"]) for r in subset]
        ax.plot(x, y, marker="o", color="#6a4c93")
        for r, xx, yy in zip(subset, x, y):
            if str(r.get("same_verdict", "")).lower() == "false":
                ax.annotate("verdict differs", (xx, yy), xytext=(3, 6), textcoords="offset points", fontsize=7)
        ax.axhline(1, color="gray", linestyle="--", label="equal drift")
        ax.set(title=kind.replace("_", " "), xlabel="Checkpoint step", ylabel="Penalized / control drift")
        ax.grid(alpha=.2); ax.legend(frameon=False)
    fig.suptitle("F - Run comparison (one control seed; descriptive only)", y=1.03)
    finish(fig, "07_run_comparison_drift_ratio.png")


def plot_known_transform():
    rows = read_csv(RESULTS / "A_known_transform_checks.csv")
    if not rows:
        return
    if any(r.get("relative_error") in (None, "") for r in rows):
        return
    kinds = [kind for kind in ("response_avg", "prompt_last")
             if any(r.get("kind") == kind for r in rows)]
    fig, axes = plt.subplots(1, len(kinds), figsize=(6 * len(kinds), 4.5), squeeze=False)
    floor, tolerance = 1e-18, 1e-2
    for ax, kind in zip(axes[0], kinds):
        subset = [r for r in rows if r.get("kind") == kind]
        names = [r.get("case", "?") for r in subset]
        errors = [max(float(r["relative_error"]), floor) for r in subset]
        bars = ax.bar(np.arange(len(names)), errors, color="#457b9d")
        ax.axhline(tolerance, color="#e76f51", linestyle="--", label="pass tolerance")
        ax.set_yscale("log"); ax.set_xticks(np.arange(len(names)), names, rotation=40, ha="right")
        ax.set(title=kind.replace("_", " "), ylabel="Relative reconstruction error")
        for bar, row in zip(bars, subset):
            if float(row["relative_error"]) == 0:
                ax.annotate("0", (bar.get_x() + bar.get_width() / 2, floor),
                            xytext=(0, 4), textcoords="offset points", ha="center", fontsize=8)
        ax.grid(axis="y", alpha=.2); ax.legend(frameon=False)
    fig.suptitle("A - Known-map synthetic calibration checks")
    fig.text(.01, -.03, "Synthetic algorithm checks at d <= 32; this does not validate high-dimensional fits on model activations.", fontsize=8)
    finish(fig, "08_known_transform_calibration.png")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tasks = (plot_evasion, plot_longitudinal_drift, plot_e2_fits, plot_e3_fits,
             plot_recovery, plot_recovery_nulls, plot_recovery_delta_forest,
             plot_run_comparison, plot_known_transform)
    for task in tasks:
        try:
            task()
        except (KeyError, TypeError, ValueError, IndexError) as exc:
            print(f"Skipped {task.__name__}: artifact schema issue: {exc}")
    generated = sorted(p.name for p in OUT.glob("*.png"))
    print(f"Plots written to {OUT}")
    for name in generated:
        print(f"  {name}")
    refined = recovery_files()
    print(f"Refined probe-recovery artifacts found: {len(refined)}")
    if len(refined) < 6:
        print("Recovery plots are partial: missing follow-up cases are left out, not treated as zero.")
    print("This script reads saved results only; it does not rerun experiments or alter source artifacts.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
