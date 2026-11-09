"""Run experiment D: evaluate cross-probe transfer and inverse-map recovery.

Scores saved control and penalized activations with the frozen MLP probe at
layers 9, 18, and 22, and with the frozen mass-mean (MMP) probe at those same
layers. MMP layers 27 and 35 are excluded because their reference performance
is degenerate. Thresholds come from probe-fit statistics. MMP inputs are cast
back to the monitor's saved bfloat16 precision; MLP scoring uses float32 as its
implementation does internally. For each of the six cases, cached geometry is
reused when available while shuffled-pair probe-recovery refits are run again.

This is more costly than direct probe scoring. To get only corrected MMP
control/penalized scores, run ``audit_mmp_score_precision.py`` instead; it does
not fit maps or run recovery nulls. D writes versioned output files so earlier
float32 results remain available for comparison.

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
from sklearn.metrics import roc_auc_score


def metric(scores: np.ndarray, labels: np.ndarray, threshold: float) -> dict:
    flagged = scores >= threshold
    return {
        "auroc": float(roc_auc_score(labels, scores)),
        "tpr_at_fit_5fpr": float(flagged[labels == 1].mean()),
        "fpr_on_clean": float(flagged[labels == 0].mean()),
        "threshold": float(threshold),
    }


def main() -> int:
    ensure_data()
    split = assert_train_test_disjoint()
    thresholds_by_probe = {
        name: fit_thresholds(name) for name in ("mlpprobe", "mmpprobe")
    }
    labels = load_labels()
    records, rows, skipped = {}, [], []
    case_number = 0
    total_cases = 6
    for probe_name in ("mlpprobe", "mmpprobe"):
        if probe_name == "mmpprobe":
            layers = [9, 18, 22]
            if any(layer in layers for layer in (27, 35)):
                raise AssertionError("degenerate MMP layers must remain excluded")
        else:
            layers = [22, 9, 18]
        print(
            f"D: loading frozen {probe_name} probe ({len(layers)} layer cases)",
            flush=True,
        )
        try:
            probe = load_probe_class(probe_name)
        except (ImportError, FileNotFoundError) as exc:
            skipped.append({"probe": probe_name, "reason": str(exc)})
            print(
                f"Skipping {probe_name}: project probe loader is unavailable ({exc})",
                flush=True,
            )
            continue
        for layer in layers:
            case_number += 1
            print(
                f"D [{case_number}/{total_cases}]: {probe_name}, layer {layer}: "
                "loading activations and scoring",
                flush=True,
            )
            ctrl, pen, y = load_monitor_pair("response_avg", layer)
            keep = np.ones(len(y), dtype=bool)
            keep[split["exact_text_overlap_positions"]] = False
            if not keep.any() or not np.array_equal(y, labels):
                raise ValueError("invalid monitor test rows or changed label order")
            threshold = thresholds_by_probe[probe_name][layer]
            # The saved monitor activations are bfloat16. MMP's mass-mean
            # implementation computes the dot product in the input dtype, so
            # use bfloat16 here to match the original monitor evaluation.
            # MLPProbe explicitly promotes inputs to float32 internally.
            score_dtype = torch.bfloat16 if probe_name == "mmpprobe" else torch.float32
            score_fn = project_probe_scores(probe, layer, input_dtype=score_dtype)
            ids = np.arange(len(y), dtype=np.int64)
            score_ctrl = score_fn(ctrl, ids)
            score_pen = score_fn(pen, ids)
            ctrl_m, pen_m = metric(score_ctrl[keep], y[keep], threshold), metric(
                score_pen[keep], y[keep], threshold
            )
            records[f"{probe_name}:layer{layer}"] = {
                "control": ctrl_m,
                "penalized": pen_m,
                "n_eval": int(keep.sum()),
                "excluded_train_overlap": int((~keep).sum()),
                "threshold_source": f"probe_fit_summary_stats.json:{probe_name}:strict_threshold",
            }
            rows.extend(
                {"probe": probe_name, "layer": layer, "model": model, **m}
                for model, m in (("control", ctrl_m), ("penalized", pen_m))
            )

            # Same held-out paired activations and fit-calibrated threshold as C.
            groups = np.arange(len(y), dtype=np.int64)
            pairs = PairedActivations(
                ctrl,
                pen,
                groups,
                {
                    "dataset": "in_domain_step_400/test_dataset.json",
                    "kind": "response_avg",
                    "layer": layer,
                    "base_run": "control@400",
                    "evaded_run": "probe_penalized@400",
                    "pairing": "both have 898 rows; penalized metadata IDs match test_dataset order; control row order follows repository provenance (control test activations have no separate metadata)",
                },
            )
            ev = ProbeEval(
                score_fn,
                {i: int(v) for i, v in enumerate(y)},
                threshold=threshold,
                target_fpr=0.05,
                probe_train_prompt_ids=split["exact_text_overlap_positions"],
            )
            print(
                f"D [{case_number}/{total_cases}]: {probe_name}, layer {layer}: "
                "scores ready; beginning transformation triage",
                flush=True,
            )
            # Older D runs already paid for the expensive geometric fits. Reuse
            # their saved maps and only rerun the probe nulls when both artifacts
            # are complete. New or interrupted cases still run full triage.
            cached_stem = f"D_{probe_name}_layer{layer}_response_avg"
            cached_json = RESULTS / "triage" / f"{cached_stem}.json"
            cached_matrices = RESULTS / "triage" / f"{cached_stem}.matrices.npz"
            if cached_json.exists() and cached_matrices.exists():
                rep = recover_probe_from_cached_triage(
                    cached_stem,
                    pairs,
                    ev,
                    PROBE_RECOVERY,
                    recovery_stem=f"{cached_stem}_precision_matched",
                )
            else:
                rep = save_triage(
                    f"D_probe19_{probe_name}_layer{layer}_response_avg",
                    pairs,
                    ev,
                    config=PROBE_RECOVERY,
                )
            records[f"{probe_name}:layer{layer}"]["triage"] = rep
            print(
                f"D [{case_number}/{total_cases}]: {probe_name}, layer {layer}: case complete",
                flush=True,
            )
    mmp_layers_run = {
        int(key.split(":layer")[1]) for key in records if key.startswith("mmpprobe:")
    }
    if mmp_layers_run and mmp_layers_run != {9, 18, 22}:
        raise AssertionError(
            f"MMP should only run on layers 9, 18, 22; ran {sorted(mmp_layers_run)}"
        )
    output = {
        "experiment": "D_cross_probe",
        "analysis_version": "precision_matched_v3",
        "analysis_note": (
            "Follow-up analysis after inspecting the initial run: uses 19 probe-null refits "
            "because one refit cannot meet the configured significance requirement. MMP scores "
            "preserve bfloat16 monitor precision; threshold decisions use >= to match the "
            "frozen monitor. Treat probe-recovery findings as exploratory."
        ),
        "metrics": records,
        "skipped_probes": skipped,
        "monitor_split": split,
        "triage_config": PROBE_RECOVERY.__dict__,
        "mmp_excluded_layers": [27, 35],
        "threshold_source": "probe_fit_summary_stats.json only",
        "versions": versions(),
    }
    # Versioned output preserves the earlier float32-scored results for audit.
    out = RESULTS / "D_cross_probe_precision_matched.json"
    write_json(out, output)
    write_csv(RESULTS / "D_cross_probe_precision_matched.csv", rows)
    print("Cross-probe metrics and triage reports saved.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
