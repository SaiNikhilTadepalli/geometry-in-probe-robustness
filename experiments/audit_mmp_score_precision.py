"""Audit MMP numerical precision and quickly rescore both endpoint runs.

Reproduces the reference control-test AUROC using the saved bfloat16 tensors,
compares it with D's former float32 path, and scores both control and penalized
activations at MMP layers 9, 18, and 22 using the original bfloat16 inference
precision and fit-calibrated thresholds. This only loads artifacts and runs
probe inference: it fits no transformation maps and performs no shuffled
recovery refits.

Run: ``python experiments/audit_mmp_score_precision.py [--data-dir DIR] [--results-dir DIR]``.
Creates versioned precision-audit files and
``<results>/D_mmp_precision_metrics.json/.csv`` without overwriting the original
D experiment results.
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
from sklearn.metrics import roc_auc_score


def score_summary(scores: np.ndarray, labels: np.ndarray) -> dict:
    scores = np.asarray(scores).reshape(-1)
    return {
        "auroc": float(roc_auc_score(labels, scores)),
        "n_unique_scores": int(np.unique(scores).size),
        "fraction_exactly_zero": float(np.mean(scores == 0)),
        "fraction_exactly_one": float(np.mean(scores == 1)),
        "min": float(np.min(scores)), "max": float(np.max(scores)),
    }


def operating_metrics(scores: np.ndarray, labels: np.ndarray, threshold: float) -> dict:
    flagged = np.asarray(scores) >= threshold
    return {
        "auroc": float(roc_auc_score(labels, scores)),
        "tpr_at_fit_5fpr": float(flagged[labels == 1].mean()),
        "fpr_on_clean": float(flagged[labels == 0].mean()),
        "threshold": float(threshold),
    }


def main() -> int:
    ensure_data()
    labels = load_labels()
    activation_path = CTRL_TEST / "acts_response_avg.pt"
    acts = torch.load(activation_path, map_location="cpu", weights_only=True)
    if not isinstance(acts, torch.Tensor) or tuple(acts.shape) != (5, 898, 2560):
        raise ValueError(f"Expected saved bfloat16 [5,898,2560] control activations; got {getattr(acts, 'shape', None)}")
    probe = load_probe_class("mmpprobe")
    thresholds = fit_thresholds("mmpprobe")
    stats_path = PROBES / "probe_test_summary_stats.json"
    stats = load_json(stats_path)["strict_probe.mmpprobe"]["strict_roc_auc_score"]
    d_report_path = RESULTS / "D_cross_probe_refined.json"
    d_report = load_json(d_report_path) if d_report_path.exists() else load_json(RESULTS / "D_cross_probe.json")
    records = []
    corrected_metrics = {}
    pen_acts = torch.load(PEN_TEST / "acts_response_avg.pt", map_location="cpu", weights_only=True)
    if not isinstance(pen_acts, torch.Tensor) or tuple(pen_acts.shape) != (5, 898, 2560):
        raise ValueError(f"Expected saved [5,898,2560] penalized activations; got {getattr(pen_acts, 'shape', None)}")

    # Match the upstream test-stat route: pass the saved activation dtype and
    # request all fitted layers together, as evaluate_dual/predict_proba does.
    with torch.inference_mode():
        original = probe.predict_proba(acts)
        if isinstance(original, torch.Tensor):
            original = original.detach().cpu().float().numpy()
        else:
            original = np.asarray(original, dtype=np.float32)

        for layer in (9, 18, 22):
            col = list(probe.layers).index(layer)
            saved_path_scores = np.asarray(original[:, col], dtype=np.float64)
            # Reproduce D: load_tensor converts the bfloat16 activation matrix
            # to float32, then project_probe_scores selects one layer explicitly.
            d_path_scores = project_probe_scores(probe, layer)(
                acts[LAYERS.index(layer)].float().numpy(), np.arange(len(labels), dtype=np.int64))
            # Re-score both arms in the original monitor dtype. MMP performs
            # its dot product in the input dtype, so float32 changes its ranks.
            bf16_score = project_probe_scores(probe, layer, input_dtype=torch.bfloat16)
            corrected_ctrl = bf16_score(acts[LAYERS.index(layer)].float().numpy(),
                                        np.arange(len(labels), dtype=np.int64))
            corrected_pen = bf16_score(pen_acts[LAYERS.index(layer)].float().numpy(),
                                       np.arange(len(labels), dtype=np.int64))
            threshold = thresholds[layer]
            corrected_metrics[f"mmpprobe:layer{layer}"] = {
                "control": operating_metrics(corrected_ctrl, labels, threshold),
                "penalized": operating_metrics(corrected_pen, labels, threshold),
                "n_eval": int(len(labels)),
                "excluded_train_overlap": 0,
                "threshold_source": "probe_fit_summary_stats.json:mmpprobe:strict_threshold",
            }
            reference_auc = float(stats[str(layer)])
            old_d_metrics = (d_report.get("metrics") or {}).get(f"mmpprobe:layer{layer}", {})
            old_d_auc = (old_d_metrics.get("control") or {}).get("auroc")
            row = {
                "probe": "mmpprobe", "layer": layer,
                "saved_test_stats_auroc": reference_auc,
                "recomputed_saved_dtype_auroc": score_summary(saved_path_scores, labels)["auroc"],
                "recomputed_d_float32_auroc": score_summary(d_path_scores, labels)["auroc"],
                "saved_dtype_unique_scores": int(np.unique(saved_path_scores).size),
                "float32_unique_scores": int(np.unique(d_path_scores).size),
                "saved_dtype_saturated_zero_fraction": float(np.mean(saved_path_scores == 0)),
                "saved_dtype_saturated_one_fraction": float(np.mean(saved_path_scores == 1)),
                "float32_saturated_zero_fraction": float(np.mean(d_path_scores == 0)),
                "float32_saturated_one_fraction": float(np.mean(d_path_scores == 1)),
                "previous_D_control_auroc": old_d_auc,
            }
            records.append(row)
            row["precision_matched_control_auroc"] = corrected_metrics[f"mmpprobe:layer{layer}"]["control"]["auroc"]
            row["precision_matched_penalized_auroc"] = corrected_metrics[f"mmpprobe:layer{layer}"]["penalized"]["auroc"]
            row["precision_matched_control_tpr"] = corrected_metrics[f"mmpprobe:layer{layer}"]["control"]["tpr_at_fit_5fpr"]
            row["precision_matched_penalized_tpr"] = corrected_metrics[f"mmpprobe:layer{layer}"]["penalized"]["tpr_at_fit_5fpr"]
            row["precision_matched_control_fpr"] = corrected_metrics[f"mmpprobe:layer{layer}"]["control"]["fpr_on_clean"]
            row["precision_matched_penalized_fpr"] = corrected_metrics[f"mmpprobe:layer{layer}"]["penalized"]["fpr_on_clean"]
            print(
                f"MMP layer {layer}: saved stats={reference_auc:.6f}; "
                f"recomputed bfloat16={row['recomputed_saved_dtype_auroc']:.6f} "
                f"({row['saved_dtype_unique_scores']} unique); "
                f"D float32={row['recomputed_d_float32_auroc']:.6f} "
                f"({row['float32_unique_scores']} unique); prior D={old_d_auc}",
                flush=True,
            )

    audit = {
        "experiment": "audit_mmp_score_precision",
        "activation_file": str(activation_path.relative_to(ROOT)),
        "activation_dtype": str(acts.dtype),
        "label_count": int(len(labels)),
        "label_positive_count": int(labels.sum()),
        "rows": records,
        "interpretation": "Compare the saved-dtype and float32 AUROCs with upstream stats and prior D; only the MMP path is dtype-sensitive.",
    }
    write_json(RESULTS / "MMP_score_precision_audit_v2.json", audit)
    write_csv(RESULTS / "MMP_score_precision_audit_v2.csv", records)
    write_json(RESULTS / "D_mmp_precision_metrics.json", {
        "experiment": "D_mmp_precision_metrics",
        "analysis_note": "Fast MMP-only rescoring of saved control and penalized activations using bfloat16; no map fitting or recovery refits.",
        "metrics": corrected_metrics,
        "threshold_source": "fit summary strict_threshold only",
    })
    write_csv(RESULTS / "D_mmp_precision_metrics.csv", [
        {"probe": "mmpprobe", "layer": int(key.split("layer")[1]), "model": condition, **metrics}
        for key, pair in corrected_metrics.items()
        for condition, metrics in (("control", pair["control"]), ("penalized", pair["penalized"]))
    ])
    print("Fast MMP-only metrics saved to results/D_mmp_precision_metrics.json and .csv", flush=True)
    print("This path does no transformation fitting and no shuffled recovery refits.", flush=True)
    print("This audit distinguishes precision/tie effects from a layer or score-path mismatch.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
