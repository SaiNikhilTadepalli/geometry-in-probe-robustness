"""Run experiment F: compare matched-step geometry from experiment E2.

For layer 22, response-average and prompt-last activations, and the E2
checkpoints (100, 200, and 400 in the full schedule; 200 and 400 in the focused
schedule), compares penalized and control within-run maps. Reports relative-drift
ratios, verdict agreement, and per-family drift explained. Requires E2 triage
reports at the matched cases (six for the full schedule, four for the focused
schedule) and does not refit maps. Because there is only one control seed, these
differences cannot separate penalty effects from run-to-run variation.

Run: ``python experiments/f_run_comparison.py``.
Outputs: ``<results>/F_run_comparison.json/.csv``; existing reports are preserved.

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


def report_namespace(stem: str) -> SimpleNamespace:
    path = RESULTS / "triage" / f"{stem}.json"
    if not path.exists():
        raise FileNotFoundError(f"E.2 triage output missing: {path}")
    return SimpleNamespace(**load_json(path))


def main() -> int:
    e2_path = next((RESULTS / name for name in (
        "E2_within_run.json", "E2_within_run_focused.json"
    ) if (RESULTS / name).exists()), None)
    if e2_path is None:
        raise FileNotFoundError("run experiment E before F")
    e2 = load_json(e2_path)["rows"]
    results, rows = [], []
    for kind in ("response_avg", "prompt_last"):
        steps = sorted({int(row["step"]) for row in e2 if row.get("kind") == kind})
        for step in steps:
            pen = report_namespace(f"E2_penalized_{kind}_step{step}")
            ctrl = report_namespace(f"E2_control_{kind}_step{step}")
            comp = control_comparison(pen, ctrl)
            result = {"layer": 22, "kind": kind, "step": step, **comp}
            results.append(result)
            rows.append({"layer": 22, "kind": kind, "step": step,
                         "drift_ratio": comp["drift_ratio"], "same_verdict": comp["same_verdict"],
                         "matched_training_step_gap": comp["matched_training_step_gap"],
                         **{f"{m}_run_drift_explained": comp["drift_explained"][m]["run"]
                            for m in comp["drift_explained"]},
                         **{f"{m}_control_drift_explained": comp["drift_explained"][m]["control"]
                            for m in comp["drift_explained"]}})
    out = RESULTS / "F_run_comparison.json"
    if not out.exists():
        write_json(out, {"experiment": "F_run_comparison", "comparisons": results,
                         "limitation": "one control seed; observed differences are confounded with run-to-run variation",
                         "source_rows_from_E2": len(e2), "versions": versions()})
    write_csv(RESULTS / "F_run_comparison.csv", rows)
    print("One control seed: differences remain confounded with run-to-run variation.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
