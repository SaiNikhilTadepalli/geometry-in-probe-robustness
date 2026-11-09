"""Run the focused layer-22 logistic-probe recovery using cached D geometry.

The cached D layer-22 geometry maps use the same paired monitor activations and
are probe-independent, so this computes the LG recovery and shuffled controls
without refitting the 2,560-dimensional maps. It uses the frozen logistic
probe, fit-calibrated threshold, and probe-training overlap exclusion. Existing
summary artifacts are left unchanged.

Run: ``python experiments/c_lg_probe_recovery_layer22.py [--data-dir DIR] [--results-dir DIR]``
Outputs: ``<results>/C_lg_probe_recovery_layer22.json/.csv`` and a named probe
recovery sidecar under ``<results>/triage``.
"""
from __future__ import annotations

import argparse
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

from common import *  # noqa: F401,F403


def main() -> int:
    ensure_data()
    layer, kind = 22, "response_avg"
    geometry_stem = "D_mlpprobe_layer22_response_avg"
    recovery_stem = "C_lgprobe_layer22_response_avg"
    triage_dir = RESULTS / "triage"
    summary_json = RESULTS / "C_lg_probe_recovery_layer22.json"
    summary_csv = RESULTS / "C_lg_probe_recovery_layer22.csv"

    if summary_json.exists() and summary_csv.exists():
        print("LG layer-22 recovery summary already exists; leaving it unchanged.", flush=True)
        return 0
    if summary_json.exists() != summary_csv.exists():
        raise FileExistsError("partial LG recovery summary exists; inspect it before rerunning")

    for path in (triage_dir / f"{geometry_stem}.json",
                 triage_dir / f"{geometry_stem}.matrices.npz"):
        if not path.exists():
            raise FileNotFoundError(f"required cached D geometry artifact is missing: {path}")

    print("LG layer 22 response_avg: loading saved paired activations and fit-calibrated probe", flush=True)
    split = assert_train_test_disjoint()
    labels = load_labels()
    ctrl, pen, pair_labels = load_monitor_pair(kind, layer)
    if not np.array_equal(labels, pair_labels):
        raise ValueError("monitor activation labels do not match the validated label file")
    pairs = PairedActivations(ctrl, pen, np.arange(len(labels), dtype=np.int64), {
        "dataset": "in_domain_step_400/test_dataset.json", "kind": kind,
        "layer": layer, "base_run": "control@400", "evaded_run": "probe_penalized@400",
        "pairing": "898 ordered monitor-test rows; penalized metadata matches test_dataset order; control order follows repository provenance",
        "geometry_reuse": geometry_stem,
    })
    clf = load_lg_probe()[layer]
    threshold = fit_thresholds("lgprobe")[layer]
    ev = ProbeEval(
        lambda acts, groups: clf.predict_proba(acts)[:, list(clf.classes_).index(1)],
        {i: int(v) for i, v in enumerate(labels)}, threshold=threshold,
        target_fpr=0.05, higher_is_flagged=True,
        probe_train_prompt_ids=split["exact_text_overlap_positions"],
    )

    report = recover_probe_from_cached_triage(
        geometry_stem, pairs, ev, PROBE_RECOVERY,
        recovery_stem=f"{recovery_stem}_threshold_ge")
    probe = report.get("probe") or {}
    recovered = probe.get("recovered") or {}
    result = {
        "experiment": "C_lg_probe_recovery_layer22",
        "kind": kind, "layer": layer,
        "geometry_source": geometry_stem,
        "probe": "frozen layer-22 logistic probe; threshold from fit summary",
        "monitor_split": split,
        "geometry_verdict": report.get("verdict"),
        "geometry_candidate": report.get("candidate"),
        "geometry_supported": report.get("supported"),
        "relative_drift": report.get("relative_drift"),
        "probe_candidate": probe.get("probe_candidate"),
        "n_eval_prompts": probe.get("n_eval_prompts"),
        "baseline_auroc": (probe.get("baseline") or {}).get("auroc"),
        "raw_evaded_auroc": (probe.get("raw_evaded") or {}).get("auroc"),
        "recovered": {
            name: {key: metrics.get(key) for key in (
                "available", "auroc", "auroc_recovery", "auroc_ci95",
                "accuracy_change_vs_raw", "condition_number",
                "shuffled_control_p_value", "beats_shuffled_control",
                "meaningful_accuracy_gain") if key in metrics}
            for name, metrics in recovered.items()
        },
        "recovery_artifact": f"{recovery_stem}_threshold_ge.probe_recovery_refined.json",
        "interpretation_note": (
            "Geometry maps are reused from D because the paired activations and geometry configuration match; "
            "only logistic-probe recovery and its shuffled controls are computed here."
        ),
    }
    write_json(summary_json, result)
    row = {"probe": "lgprobe", "layer": layer, "kind": kind,
           "geometry_source": geometry_stem,
           "geometry_candidate": result["geometry_candidate"],
           "probe_candidate": result["probe_candidate"],
           "baseline_auroc": result["baseline_auroc"],
           "raw_evaded_auroc": result["raw_evaded_auroc"]}
    for model, metrics in result["recovered"].items():
        for key in ("auroc", "auroc_recovery", "beats_shuffled_control", "shuffled_control_p_value"):
            row[f"{model}_{key}"] = metrics.get(key)
    write_csv(summary_csv, [row])
    print(f"Saved LG probe recovery summary: {summary_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
