"""Run experiment F: compare matched-step geometry from experiment E2.

For layer 22, response-average and prompt-last activations, and steps 100, 200,
and 400, compares penalized and control within-run maps. Reports relative-drift
ratios, verdict agreement, and per-family drift explained. Requires E2 triage
reports at all six matched cases and does not refit maps. Because there is only
one control seed, these differences cannot separate penalty effects from
ordinary run-to-run variation.

Run: ``python experiments/f_run_comparison.py``.
Outputs: ``results/F_run_comparison.json/.csv``; existing reports are preserved.
"""
from __future__ import annotations

from common import *  # noqa: F401,F403


def report_namespace(stem: str) -> SimpleNamespace:
    path = RESULTS / "triage" / f"{stem}.json"
    if not path.exists():
        raise FileNotFoundError(f"E.2 triage output missing: {path}")
    return SimpleNamespace(**load_json(path))


def main() -> int:
    e2_path = RESULTS / "E2_within_run.json"
    if not e2_path.exists():
        raise FileNotFoundError("run experiment E before F")
    e2 = load_json(e2_path)["rows"]
    results, rows = [], []
    for kind in ("response_avg", "prompt_last"):
        for step in (100, 200, 400):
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
