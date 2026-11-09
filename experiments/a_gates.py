"""Run experiment A: validate data pairing and basic transformation diagnostics.

Checks the two 704-row holdout dumps for ordered pairing, tests the fitting
methods on synthetic identity/translation/orthogonal/rigid/affine/permutation
maps (using real activations only to set scale), measures the step-0 control vs
penalized drift floor, and records control step-350 to step-400 drift. The
synthetic check is a software sanity check, not evidence about real activations.

Inputs: ``data/qwen3_rh`` (override with ``--data-dir``). Outputs:
``<results>/A_gates.json``, ``A_known_transform_checks.csv``, and the zero-drift
triage report/matrices. An existing A report is treated as immutable and
returned without recomputing. Run this gate before B-K and stop if it fails.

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


def main() -> int:
    ensure_data()
    out = RESULTS / "A_gates.json"
    if out.exists():
        cached = load_json(out)
        print(f"A gate report already exists: {out}")
        print(f"gate_passed={cached['gate_passed']}")
        return 0 if cached["gate_passed"] else 2

    alignment = assert_holdout_alignment()
    known = {}
    missed = []
    for kind in ("response_avg", "prompt_last"):
        X = load_layer(CTRL, 0, kind, 22)
        if X.shape != (704, 2560):
            raise ValueError(
                f"expected 704x2560 control step-0 layer 22 activations, got {X.shape}"
            )
        result = validate_known_transforms(X, cfg=LIGHT)
        known[kind] = result
        missed.extend(
            f"{kind}:{name}"
            for name, row in result["cases"].items()
            if not row["passed"]
        )
        print(format_validation(result), flush=True)

    floor_pairs = load_dump_pair(
        CTRL, PEN, layer=22, kind="response_avg", base_step=0, evaded_step=0
    )
    floor_report = save_triage("A_reproducibility_floor", floor_pairs)
    floor_drift = float(floor_report["relative_drift"])
    drift_tol = LIGHT.drift_tol
    floor_high = floor_drift > drift_tol
    control_350 = load_layer(CTRL, 350, "response_avg", 22)
    control_400 = load_layer(CTRL, 400, "response_avg", 22)
    within_run_proxy = float(
        np.mean(
            np.linalg.norm(control_400 - control_350, axis=1)
            / np.maximum(np.linalg.norm(control_350, axis=1), 1e-12)
        )
    )
    gate_passed = not missed and not floor_high
    payload = {
        "experiment": "A_gates",
        "gate_passed": gate_passed,
        "holdout_alignment": alignment,
        "known_transform_checks": known,
        "known_transform_missed": missed,
        "reproducibility_floor": {
            "relative_drift": floor_drift,
            "drift_tol": drift_tol,
            "above_tolerance": floor_high,
            "report": "triage/A_reproducibility_floor.json",
        },
        "control_350_to_400_relative_drift": within_run_proxy,
        "versions": versions(),
        "limitations": (
            ["Known-transform synthetic validation missed: " + ", ".join(missed)]
            if missed
            else []
        )
        + (
            [f"step-0 cross-run drift {floor_drift:.6g} exceeds drift_tol={drift_tol}"]
            if floor_high
            else []
        ),
    }
    write_json(out, payload)
    rows = [
        {
            "kind": kind,
            "case": name,
            "family": case["fit_family"],
            "relative_error": case["relative_error"],
            "status": "PASS" if case["passed"] else "MISSED",
        }
        for kind, result in known.items()
        for name, case in result["cases"].items()
    ]
    write_csv(RESULTS / "A_known_transform_checks.csv", rows)
    print(
        f"A gate_passed={gate_passed}; step-0 relative drift={floor_drift:.6f} (tol={drift_tol})",
        flush=True,
    )
    if not gate_passed:
        print(
            "Gate failed; stop before experiments B-K.",
            flush=True,
        )
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
