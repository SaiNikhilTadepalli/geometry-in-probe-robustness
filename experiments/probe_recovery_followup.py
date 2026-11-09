"""Run focused layer-22 inverse-map recovery for LG, MLP, and MMP probes.

Uses the same response-average control/penalized monitor-test pairs and saved
layer-22 geometry maps to compare all three frozen probes. No probes are fit.
The script performs probe-recovery evaluations and shuffled-pair null refits;
it does not rerun A-F or refit geometry when the cached maps are available.

Run: ``python experiments/probe_recovery_followup.py [--data-dir DIR] [--results-dir DIR]``.
Outputs: ``<results>/probe_recovery_followup_layer22.json/.csv`` and named
recovery sidecars under ``<results>/triage``.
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


def make_lg_eval(lg, labels: np.ndarray, threshold: float, overlap: list[int]) -> ProbeEval:
    return ProbeEval(lambda acts, groups: lg.predict_proba(acts)[:, list(lg.classes_).index(1)],
                     {i: int(v) for i, v in enumerate(labels)}, threshold=threshold,
                     target_fpr=0.05, higher_is_flagged=True,
                     probe_train_prompt_ids=overlap)


def monitor_pairs(kind: str, layer: int):
    ctrl, pen, labels = load_monitor_pair(kind, layer)
    pairs = PairedActivations(ctrl, pen, np.arange(len(labels), dtype=np.int64), {
        "dataset": "in_domain_step_400/test_dataset.json", "kind": kind,
        "layer": layer, "base_run": "control@400", "evaded_run": "probe_penalized@400",
        "pairing": "both have 898 rows; penalized metadata IDs match test_dataset order; control row order follows repository provenance (control test activations have no separate metadata)",
    })
    return pairs, labels


def compact_probe(report: dict) -> dict:
    probe = report.get("probe") or {}
    recovered = {}
    for name, metrics in probe.get("recovered", {}).items():
        recovered[name] = {key: metrics.get(key) for key in (
            "available", "auroc", "auroc_recovery", "accuracy_change_vs_raw",
            "auroc_change_vs_raw", "condition_number", "shuffled_control_p_value",
            "beats_shuffled_control", "meaningful_accuracy_gain") if key in metrics}
    return {"probe_candidate": probe.get("probe_candidate"),
            "baseline": probe.get("baseline"), "raw_evaded": probe.get("raw_evaded"),
            "recovered": recovered,
            "n_eval_prompts": probe.get("n_eval_prompts"),
            "warnings": probe.get("warnings", [])}


def c_case() -> dict:
    kind, layer = "response_avg", 22
    print("Focused C: loading LG probe and layer-22 response_avg monitor activations", flush=True)
    alignment = assert_holdout_alignment()
    split = assert_train_test_disjoint()
    labels = load_labels()
    pairs, _ = monitor_pairs(kind, layer)
    lg = load_lg_probe()[layer]
    ev = make_lg_eval(lg, labels, fit_thresholds("lgprobe")[layer],
                      split["exact_text_overlap_positions"])
    geometry_stem = "D_mlpprobe_layer22_response_avg"
    report = recover_probe_from_cached_triage(
        geometry_stem, pairs, ev, PROBE_RECOVERY,
        recovery_stem="C_lgprobe_layer22_response_avg_threshold_ge")

    cka_path = RESULTS / "triage" / "C_probe19_response_avg_layer22.metrics.json"
    if cka_path.exists():
        cka = load_json(cka_path)["linear_cka"]
    else:
        _, held = pairs.split(PROBE_RECOVERY.heldout_frac, PROBE_RECOVERY.seed)
        cka = linear_cka_with_bootstrap(held.base, held.evaded, n_boot=200, seed=7022)
        write_json(cka_path, {"kind": kind, "layer": layer, "linear_cka": cka})
    return {"kind": kind, "layer": layer, "holdout_alignment": alignment,
            "monitor_split": split, "triage_stem": geometry_stem,
            "verdict": report.get("verdict"), "candidate": report.get("candidate"),
            "supported": report.get("supported"),
            "relative_drift": report.get("relative_drift"),
            "ladder": report.get("ladder"), "linear_cka": cka,
            "probe_recovery": compact_probe(report)}


def d_case(probe_name: str) -> dict:
    layer, kind = 22, "response_avg"
    print(f"Focused D: {probe_name}, layer 22; reusing saved geometry when available", flush=True)
    split = assert_train_test_disjoint()
    labels = load_labels()
    pairs, _ = monitor_pairs(kind, layer)
    probe = load_probe_class(probe_name)
    threshold = fit_thresholds(probe_name)[layer]
    score_dtype = torch.bfloat16 if probe_name == "mmpprobe" else torch.float32
    score_fn = project_probe_scores(probe, layer, input_dtype=score_dtype)
    ev = ProbeEval(score_fn, {i: int(v) for i, v in enumerate(labels)}, threshold=threshold,
                   target_fpr=0.05,
                   probe_train_prompt_ids=split["exact_text_overlap_positions"])

    cached_stem = f"D_{probe_name}_layer{layer}_response_avg"
    cache_json = RESULTS / "triage" / f"{cached_stem}.json"
    cache_matrices = RESULTS / "triage" / f"{cached_stem}.matrices.npz"
    if cache_json.exists() and cache_matrices.exists():
        report = recover_probe_from_cached_triage(
            cached_stem, pairs, ev, PROBE_RECOVERY,
            recovery_stem=f"{cached_stem}_precision_matched_threshold_ge")
    else:
        report = save_triage(f"D_probe19_{probe_name}_layer{layer}_response_avg",
                             pairs, ev, config=PROBE_RECOVERY)
    return {"probe": probe_name, "layer": layer, "kind": kind,
            "triage_stem": cached_stem if cache_json.exists() and cache_matrices.exists()
            else f"D_probe19_{probe_name}_layer{layer}_response_avg",
            "verdict": report.get("verdict"), "candidate": report.get("candidate"),
            "supported": report.get("supported"),
            "relative_drift": report.get("relative_drift"),
            "ladder": report.get("ladder"),
            "probe_recovery": compact_probe(report)}


def main() -> int:
    ensure_data()
    output = {"experiment": "focused_probe_recovery_followup",
              "analysis_version": "focused_v1",
              "purpose": ("Test whether inverse candidate maps restore three frozen probes: "
                          "C LG at response_avg/layer22 and D MLP/MMP at response_avg/layer22."),
              "triage_config": PROBE_RECOVERY.__dict__,
              "interpretation": ("C and D reuse existing fitted maps because the paired activations and "
                                 "geometry configuration match. Probe recovery uses 19 shuffled-pair "
                                 "refits; permutation recovery is evaluated only when the activation-level "
                                 "permutation check passed."),
              "C_LG_layer22": c_case(),
              "D_layer22": {name: d_case(name) for name in ("mlpprobe", "mmpprobe")},
              "versions": versions()}
    path = RESULTS / "probe_recovery_followup_layer22.json"
    write_json(path, output)
    rows = []
    for key, result in (("lgprobe", output["C_LG_layer22"]),
                        *output["D_layer22"].items()):
        row = {"probe": key, "layer": result["layer"], "kind": result["kind"],
               "candidate": result["candidate"], "verdict": result["verdict"],
               "probe_candidate": result["probe_recovery"]["probe_candidate"]}
        for model, metrics in result["probe_recovery"]["recovered"].items():
            row[f"{model}_auroc"] = metrics.get("auroc")
            row[f"{model}_auroc_recovery"] = metrics.get("auroc_recovery")
            row[f"{model}_beats_shuffled_control"] = metrics.get("beats_shuffled_control")
        rows.append(row)
    write_csv(RESULTS / "probe_recovery_followup_layer22.csv", rows)
    print("Focused probe-recovery follow-up saved.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
