"""Run experiment C: map the endpoint activation change and test probe recovery.

For all 3 activation summaries (response average, prompt last, prompt average)
and all 5 layers, pairs control and penalized activations on the same 898
labelled monitor-test rows. Fits the detection package's translation,
orthogonal, rigid, affine, and rotation-plus-low-rank candidates; evaluates
held-out geometry and linear CKA; then applies candidate inverse maps to the
frozen logistic probe. The probe threshold comes from fit-set statistics,
training-overlap rows are excluded, and shuffled-pair nulls are included.

This is high-dimensional and can take a long time for cases without cached
maps. It does not retrain a probe. Outputs are ``C_end_state_refined.json`` and
CSVs plus per-case triage reports and matrices under ``<results>/triage``.
Existing result files are preserved; inspect partial outputs before resuming.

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


def make_eval(
    lg, layer: int, labels: np.ndarray, threshold: float, overlap: list[int]
) -> ProbeEval:
    return ProbeEval(
        lambda acts, groups: lg.predict_proba(acts)[:, list(lg.classes_).index(1)],
        {i: int(v) for i, v in enumerate(labels)},
        threshold=threshold,
        target_fpr=0.05,
        higher_is_flagged=True,
        probe_train_prompt_ids=overlap,
    )


def main() -> int:
    ensure_data()
    alignment = assert_holdout_alignment()
    split = assert_train_test_disjoint()
    if not split["disjoint"]:
        print(
            f"Train/test prompt overlap: {split['exact_text_overlap_positions']}",
            flush=True,
        )
    thresholds = fit_thresholds("lgprobe")
    lg_probes = load_lg_probe()
    labels = load_labels()
    rows, reports = [], {}
    cases = [("response_avg", 22), ("prompt_last", 22), ("prompt_avg", 22)] + [
        (kind, layer) for kind in KINDS for layer in LAYERS if layer != 22
    ]
    for case_index, (kind, layer) in enumerate(cases, start=1):
        print(f"C [{case_index}/{len(cases)}]: {kind}, layer {layer}", flush=True)
        ev = make_eval(
            lg_probes[layer],
            layer,
            labels,
            thresholds[layer],
            split["exact_text_overlap_positions"],
        )
        ctrl, pen, labels = load_monitor_pair(kind, layer)
        pairs = PairedActivations(
            ctrl,
            pen,
            np.arange(len(labels), dtype=np.int64),
            {
                "dataset": "in_domain_step_400/test_dataset.json",
                "kind": kind,
                "layer": layer,
                "base_run": "control@400",
                "evaded_run": "probe_penalized@400",
                "pairing": "both have 898 rows; penalized metadata IDs match test_dataset order; control row order follows repository provenance (control test activations have no separate metadata)",
            },
        )
        # If an earlier C run already saved geometry, reuse it for the 19-null
        # probe-recovery follow-up. Other cases run the refined triage normally.
        legacy_stem = f"C_{kind}_layer{layer}"
        legacy_json = RESULTS / "triage" / f"{legacy_stem}.json"
        legacy_matrices = RESULTS / "triage" / f"{legacy_stem}.matrices.npz"
        if legacy_json.exists() and legacy_matrices.exists():
            rep = recover_probe_from_cached_triage(
                legacy_stem,
                pairs,
                ev,
                PROBE_RECOVERY,
                recovery_stem=f"{legacy_stem}_threshold_ge",
            )
        else:
            rep = save_triage(
                f"C_probe19_{kind}_layer{layer}", pairs, ev, config=PROBE_RECOVERY
            )
        cka_path = RESULTS / "triage" / f"C_probe19_{kind}_layer{layer}.metrics.json"
        if cka_path.exists():
            rep["linear_cka"] = load_json(cka_path)["linear_cka"]
        else:
            pairs = PairedActivations(ctrl, pen, np.arange(len(labels), dtype=np.int64))
            _, held = pairs.split(PROBE_RECOVERY.heldout_frac, PROBE_RECOVERY.seed)
            rep["linear_cka"] = linear_cka_with_bootstrap(
                held.base,
                held.evaded,
                n_boot=200,
                seed=7000 + layer + KINDS.index(kind),
            )
            write_json(
                cka_path,
                {"kind": kind, "layer": layer, "linear_cka": rep["linear_cka"]},
            )
        reports[f"{kind}:layer{layer}"] = rep
        lowrank = rep.get("lowrank") or {}
        probe = rep.get("probe") or {}
        recovered = probe.get("recovered", {})
        row = {
            "kind": kind,
            "layer": layer,
            "verdict": rep.get("verdict"),
            "supported": rep.get("supported"),
            "candidate": rep.get("candidate"),
            "relative_drift": rep.get("relative_drift"),
            "linear_cka": rep["linear_cka"]["linear_cka"],
            "linear_cka_ci95": json.dumps(rep["linear_cka"]["linear_cka_ci95"]),
            "lowrank_k_at_plateau": lowrank.get("k_at_plateau"),
            "probe_candidate": probe.get("probe_candidate"),
            "warnings_count": len(rep.get("warnings", [])),
            "warnings": json.dumps(rep.get("warnings", [])),
            "evidence": json.dumps(rep.get("evidence", [])),
        }
        for model in TRIAGE_KINDS:
            score = rep.get("ladder", {}).get(model, {})
            row[f"{model}_r2"] = score.get("r2")
            row[f"{model}_drift_explained"] = score.get("drift_explained")
            row[f"{model}_drift_explained_ci95"] = json.dumps(
                score.get("drift_explained_ci95")
            )
            pscore = recovered.get(model, {})
            row[f"{model}_probe_auroc"] = pscore.get("auroc")
            row[f"{model}_auroc_recovery"] = pscore.get("auroc_recovery")
            row[f"{model}_beats_shuffled_control"] = pscore.get(
                "beats_shuffled_control"
            )
        rows.append(row)
    consistency = []
    for layer in LAYERS:
        vals = {kind: reports[f"{kind}:layer{layer}"].get("verdict") for kind in KINDS}
        consistency.append(
            {
                "layer": layer,
                **vals,
                "all_three_verdicts_agree": len(set(vals.values())) == 1,
                "supported_in_all_three": all(
                    reports[f"{kind}:layer{layer}"].get("supported") for kind in KINDS
                ),
            }
        )
    payload = {
        "experiment": "C_end_state",
        "analysis_version": "refined_v2",
        "analysis_note": (
            "Follow-up analysis after inspecting the initial run: adds held-out linear CKA and "
            "19 probe-null refits because the original single refit could not meet the "
            "configured significance requirement. Treat probe-recovery findings as exploratory."
        ),
        "holdout_alignment": alignment,
        "monitor_split": split,
        "threshold_source": "fit summary strict_threshold (not test summary)",
        "triage_config": PROBE_RECOVERY.__dict__,
        "probe_recovery_note": "19 shuffled refits are used so beats_shuffled_control can reach alpha=0.05",
        "reports": reports,
        "cross_kind_consistency": consistency,
        "versions": versions(),
    }
    out = RESULTS / "C_end_state_refined.json"
    if not out.exists():
        write_json(out, payload)
    write_csv(RESULTS / "C_end_state_refined.csv", rows)
    write_csv(RESULTS / "C_cross_kind_consistency_refined.csv", consistency)

    plot_dir = RESULTS / "plots"
    for kind in KINDS:
        plot = plot_dir / f"C_drift_explained_{kind}_refined.png"
        if plot.exists():
            continue
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 1, figsize=(10, 5))
        x = np.arange(len(LAYERS))
        for model in TRIAGE_KINDS:
            y = [
                reports[f"{kind}:layer{layer}"]
                .get("ladder", {})
                .get(model, {})
                .get("drift_explained", np.nan)
                for layer in LAYERS
            ]
            axes.plot(x, y, marker="o", label=model)
        axes.set(
            xticks=x,
            xticklabels=LAYERS,
            xlabel="Model layer",
            ylabel="Held-out drift explained",
            ylim=(-1, 1.05),
            title=f"Held-out transformation fit: {kind}",
        )
        axes.grid(alpha=0.25)
        axes.legend()
        fig.tight_layout()
        plot.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(plot, dpi=160)
        plt.close(fig)
    print(f"Saved {len(reports)} end-state triage reports.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
