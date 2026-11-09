"""Run experiment E: trace within-run drift and matched-step run divergence.

E1 measures checkpoint drift against the base and previous checkpoint for both
runs, both activation summaries, and all five layers. E2 fits maps at layer 22
for selected checkpoints within each run. E3 compares control and penalized
activations at matching steps, reporting drift at every checkpoint and fitting
maps only at the configured steps. Default mode is the focused schedule; pass
``--full`` to use the larger original E2/E3 fit schedule. The fits are
high-dimensional and may be slow; saved completed reports are reused.

Run: ``python experiments/e_longitudinal.py`` or add ``--full``.
Outputs: E1/E2/E3 JSON and CSV files, triage reports/matrices, and E1 drift
plots. A single seed per run makes cross-run differences descriptive only.

Inputs default to ``data/qwen3_rh`` and results to ``results/``; override with
``--data-dir DIR`` / ``--results-dir DIR`` or the ``QWEN3_RH_DATA_DIR`` /
``QWEN3_RH_RESULTS_DIR`` environment variables.
"""
from __future__ import annotations
import argparse
import os
from pathlib import Path

parser = argparse.ArgumentParser(add_help=False)
parser.add_argument(
    "--data-dir",
    type=Path,
    default=None,
    help="Root data directory (default: <repo>/data/qwen3_rh). "
         "Overrides QWEN3_RH_DATA_DIR env var.",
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

from common import *  # noqa: F401,F403
from detection.diagnostics import relative_drift


STEPS = [0, 50, 100, 150, 200, 250, 300, 350, 400]
E2_FULL_STEPS = [100, 200, 400]
E2_FOCUSED_STEPS = [200, 400]
# All response_avg triages are already complete. For prompt_last, check the
# divergence onset, the step-150 response_avg transition, and mid/late states.
E3_FOCUSED_STEPS = {"response_avg": STEPS,
                    "prompt_last": [0, 50, 100, 150, 200, 400]}


def save_plot(series: dict, kind: str, reference: str) -> None:
    path = RESULTS / "plots" / f"E_drift_{kind}_{reference}.png"
    if path.exists():
        return
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, run_name in zip(axes, ("control", "penalized")):
        for layer in LAYERS:
            rows = series[run_name][str(layer)][kind][reference]
            xs = [r["step"] for r in rows if r["relative_drift"] is not None]
            ys = [r["relative_drift"] for r in rows if r["relative_drift"] is not None]
            ax.plot(xs, ys, marker="o", label=f"layer {layer}")
        ax.set(title=run_name, xlabel="Training step")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Relative activation drift")
    axes[1].legend(ncol=2, fontsize=8)
    fig.suptitle(f"{kind}: drift relative to {reference}")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160); plt.close(fig)


def e1_series() -> dict:
    out = RESULTS / "E1_drift_series.json"
    if out.exists():
        series = load_json(out)["series"]
    else:
        runs = {"control": DumpRun(CTRL), "penalized": DumpRun(PEN)}
        series = {}
        for run_name, run in runs.items():
            if run.steps("response_avg") != STEPS:
                raise ValueError(f"{run_name} checkpoints differ from expected steps {STEPS}")
            series[run_name] = {}
            for layer in LAYERS:
                series[run_name][str(layer)] = {}
                for kind in ("response_avg", "prompt_last"):
                    series[run_name][str(layer)][kind] = {}
                    for reference in ("base", "previous"):
                        result = checkpoint_drift_series(run, layer, kind, reference)
                        plateau = plateau_start([row["relative_drift"] for row in result], k=3, tol=0.02)
                        series[run_name][str(layer)][kind][reference] = result
                        series[run_name][str(layer)][kind][reference + "_plateau"] = (
                            None if plateau is None else result[plateau]["step"])
        payload = {"experiment": "E1_longitudinal_drift", "series": series,
                   "plateau_rule": {"k": 3, "tol": 0.02}, "versions": versions()}
        write_json(out, payload)
    rows = []
    for run_name in series:
        for layer in LAYERS:
            for kind in ("response_avg", "prompt_last"):
                for reference in ("base", "previous"):
                    plateau_key = reference + "_plateau"
                    for row in series[run_name][str(layer)][kind][reference]:
                        rows.append({"run": run_name, "layer": layer, "kind": kind,
                                     "reference": reference, "step": row["step"],
                                     "relative_drift": row["relative_drift"],
                                     "plateau_start_step": series[run_name][str(layer)][kind][plateau_key]})
    write_csv(RESULTS / "E1_drift_series.csv", rows)
    for kind in ("response_avg", "prompt_last"):
        for reference in ("base", "previous"):
            save_plot(series, kind, reference)
    return series


def e2_within_run(full: bool = False) -> list[dict]:
    steps = E2_FULL_STEPS if full else E2_FOCUSED_STEPS
    suffix = "" if full else "_focused"
    path = RESULTS / f"E2_within_run{suffix}.json"
    if path.exists():
        rows = load_json(path)["rows"]
    else:
        rows = []
        cases = 2 * 2 * len(steps)
        case_index = 0
        for run_name, run_dir in (("control", CTRL), ("penalized", PEN)):
            for kind in ("response_avg", "prompt_last"):
                for step in steps:
                    case_index += 1
                    print(f"E2 [{case_index}/{cases}]: {run_name}, {kind}, step {step}", flush=True)
                    pairs = load_dump_pair(run_dir, run_dir, layer=22, kind=kind,
                                           base_step=0, evaded_step=step)
                    rep = save_triage(f"E2_{run_name}_{kind}_step{step}", pairs)
                    rows.append({"run": run_name, "layer": 22, "kind": kind, "step": step,
                                 "verdict": rep["verdict"], "supported": rep["supported"],
                                 "candidate": rep["candidate"], "relative_drift": rep["relative_drift"],
                                 "drift_explained": {m: rep.get("ladder", {}).get(m, {}).get("drift_explained")
                                                     for m in TRIAGE_KINDS}})
        write_json(path, {"experiment": "E2_within_run", "analysis_version": "focused_v1" if not full else "full_v1",
                          "triage_steps": steps,
                          "note": ("Focused mode retains steps 200 and 400; step 100 is covered by E1 drift series."
                                   if not full else "Full original schedule: steps 100, 200, and 400."),
                          "rows": rows, "versions": versions()})
    write_csv(RESULTS / f"E2_within_run{suffix}.csv", rows)
    return rows


def e3_divergence(full: bool = False) -> list[dict]:
    triage_steps = {kind: STEPS for kind in ("response_avg", "prompt_last")} if full else E3_FOCUSED_STEPS
    suffix = "" if full else "_focused"
    path = RESULTS / f"E3_run_divergence{suffix}.json"
    if path.exists():
        rows = load_json(path)["rows"]
    else:
        rows = []
        ctrl_run, pen_run = DumpRun(CTRL), DumpRun(PEN)
        cases = len(STEPS) * 2
        case_index = 0
        for kind in ("response_avg", "prompt_last"):
            for step in STEPS:
                case_index += 1
                print(f"E3 [{case_index}/{cases}]: {kind}, matched step {step}", flush=True)
                pairs = load_dump_pair(ctrl_run, pen_run, layer=22, kind=kind,
                                       base_step=step, evaded_step=step)
                if pairs.meta.get("reordered") is not False:
                    raise AssertionError(f"expected row order to match at step {step}, got {pairs.meta.get('reordered')}")
                if pairs.meta.get("token_ids_verified") is not False:
                    raise AssertionError("holdout dump format is expected not to save token IDs")
                drift = relative_drift(pairs)
                rep = None
                if step in triage_steps[kind]:
                    rep = save_triage(f"E3_divergence_{kind}_step{step}", pairs)
                rows.append({"kind": kind, "layer": 22, "step": step,
                             "reordered": pairs.meta["reordered"],
                             "token_ids_verified": pairs.meta["token_ids_verified"],
                             "relative_drift": drift,
                             "triage_performed": rep is not None,
                             "verdict": rep["verdict"] if rep else None,
                             "supported": rep["supported"] if rep else None,
                             "candidate": rep["candidate"] if rep else None})
        write_json(path, {"experiment": "E3_run_divergence", "analysis_version": "focused_v1" if not full else "full_v1",
                          "triage_steps": triage_steps, "rows": rows, "versions": versions(),
                          "alignment_note": "sample IDs match in order; token IDs are not present in this dump format",
                          "note": ("Relative drift is reported at every checkpoint; focused mode reuses completed response_avg triages and checks prompt_last at selected onset, transition, mid, and final steps."
                                   if not full else "Full original schedule: full triage at every checkpoint." )})
    write_csv(RESULTS / f"E3_run_divergence{suffix}.csv", rows)
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true",
                        help="run the original full triage schedule at every planned E2/E3 checkpoint")
    parser.add_argument("--data-dir", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--results-dir", type=Path, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()
    ensure_data(); assert_holdout_alignment()
    e1_series()
    e2_within_run(full=args.full)
    e3_divergence(full=args.full)
    print("E longitudinal experiment outputs saved.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
