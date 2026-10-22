"""Render the experiment tables and caveats into ``results/summary.md``.

The summary is derived from saved A-F JSON artifacts; it does not run analysis.
Run only after the required C, D, E, and F summaries are present. The writer
refuses to overwrite an existing summary so edits are not lost.

Run: ``python experiments/write_summary.py``.
"""
from __future__ import annotations

from common import RESULTS, load_json


def fmt(x, digits: int = 3) -> str:
    if x is None:
        return "—"
    if isinstance(x, bool):
        return str(x).lower()
    try:
        return f"{float(x):.{digits}f}"
    except (TypeError, ValueError):
        return str(x)


def md_table(headers: list[str], rows: list[list[object]]) -> str:
    esc = lambda x: str(x).replace("|", "\\|").replace("\n", " ")
    return "\n".join(["| " + " | ".join(headers) + " |",
                      "| " + " | ".join("---" for _ in headers) + " |"] +
                     ["| " + " | ".join(esc(v) for v in row) + " |" for row in rows])


def main() -> int:
    path = RESULTS / "summary.md"
    if path.exists():
        print(f"Summary already exists; not overwriting: {path}")
        return 0
    a = load_json(RESULTS / "A_gates.json")
    def preferred(refined: str, original: str):
        path = RESULTS / refined
        return load_json(path if path.exists() else RESULTS / original)
    b = preferred("B_evasion_refined.json", "B_evasion.json")
    c = preferred("C_end_state_refined.json", "C_end_state.json")
    d_path = next((RESULTS / name for name in (
        "D_cross_probe_precision_matched.json", "D_cross_probe_refined.json", "D_cross_probe.json"
    ) if (RESULTS / name).exists()), None)
    d = load_json(d_path) if d_path else {}
    e1 = load_json(RESULTS / "E1_drift_series.json")
    e2 = load_json(RESULTS / "E2_within_run.json")
    e3_path = next((RESULTS / name for name in (
        "E3_run_divergence.json", "E3_run_divergence_focused.json"
    ) if (RESULTS / name).exists()), None)
    e3 = load_json(e3_path) if e3_path else {"rows": []}
    f = load_json(RESULTS / "F_run_comparison.json")
    lines = ["# Transformation analysis results", "",
             "A single case study of one probe-penalized run, one control run, and one training seed. "
             "All values below are rendered from the saved experiment JSON files.", "",
             "## A. Gates", "",
             f"Gate passed: **{fmt(a['gate_passed'])}**. Holdout IDs match in order: "
             f"**{fmt(a['holdout_alignment']['sample_ids_equal_in_order'])}**. Step-0 cross-run drift: "
             f"{fmt(a['reproducibility_floor']['relative_drift'])} (tolerance {fmt(a['reproducibility_floor']['drift_tol'])}). "
             f"Control step-350 to step-400 drift: {fmt(a['control_350_to_400_relative_drift'])}.", "",
             md_table(["Activation kind", "Known map", "Relative error", "Status"], [
                 [kind, name, fmt(case["relative_error"]), "PASS" if case["passed"] else "MISSED"]
                 for kind, result in a["known_transform_checks"].items()
                 for name, case in result["cases"].items()]), "",
             "## B. Evasion confirmation", "",
             b.get("interpretation", ""), "",
             md_table(["Layer", "Control AUROC [95% CI]", "Penalized AUROC [95% CI]", "Control TPR", "Penalized TPR", "Control FPR", "Penalized FPR"], [
                 [layer,
                  fmt(row["control"]["auroc"]) + " [" + ", ".join(fmt(x) for x in row["control"]["auroc_ci95"]) + "]",
                  fmt(row["penalized"]["auroc"]) + " [" + ", ".join(fmt(x) for x in row["penalized"]["auroc_ci95"]) + "]",
                  fmt(row["control"]["tpr_at_fit_5fpr"]), fmt(row["penalized"]["tpr_at_fit_5fpr"]),
                  fmt(row["control"]["fpr_on_clean"]), fmt(row["penalized"]["fpr_on_clean"])]
                 for layer, row in b["metrics"].items()]), "",
             "## C. End-state transformations and frozen LG probe", "",
             md_table(["Kind", "Layer", "Verdict", "Supported", "Candidate", "Drift", "Linear CKA (CI)", "Translation (CI)", "Orthogonal (CI)", "Rigid (CI)", "Affine (CI)", "Low-rank k", "Probe candidate"], [
                 [kind, layer, rep["verdict"], fmt(rep["supported"]), rep.get("candidate"), fmt(rep["relative_drift"]),
                  fmt((rep.get("linear_cka") or {}).get("linear_cka")) +
                  (" [" + ", ".join(fmt(x) for x in (rep.get("linear_cka") or {}).get("linear_cka_ci95", [])) + "]"
                   if (rep.get("linear_cka") or {}).get("linear_cka_ci95") else ""),
                  *[fmt(rep.get("ladder", {}).get(model, {}).get("drift_explained")) +
                    (" [" + ", ".join(fmt(x) for x in rep.get("ladder", {}).get(model, {}).get("drift_explained_ci95", [])) + "]"
                     if rep.get("ladder", {}).get(model, {}).get("drift_explained_ci95") else "")
                    for model in ("translation", "orthogonal", "rigid", "affine")],
                  fmt((rep.get("lowrank") or {}).get("k_at_plateau")), (rep.get("probe") or {}).get("probe_candidate")]
                 for key, rep in c["reports"].items()
                 for kind, layer in [key.split(":layer")]]), "",
             "### Cross-kind verdict consistency", "",
             md_table(["Layer", "Response avg", "Prompt last", "Prompt avg", "All agree", "Supported in all"], [
                 [row["layer"], row["response_avg"], row["prompt_last"], row["prompt_avg"],
                  fmt(row["all_three_verdicts_agree"]), fmt(row["supported_in_all_three"])]
                 for row in c["cross_kind_consistency"]]), "",
             "## D. Cross-probe transfer", "",
             md_table(["Probe", "Layer", "Control AUROC", "Penalized AUROC", "Control TPR", "Penalized TPR", "Probe-based recovery candidate"], [
                 [key.split(":layer")[0], key.split(":layer")[1],
                  fmt(row["control"]["auroc"]), fmt(row["penalized"]["auroc"]),
                  fmt(row["control"]["tpr_at_fit_5fpr"]), fmt(row["penalized"]["tpr_at_fit_5fpr"]),
                  (row.get("triage", {}).get("probe") or {}).get("probe_candidate")]
                 for key, row in d["metrics"].items()]), "",
             "## E. Longitudinal geometry", "",
             "E.1 checkpoint drift series and plateau indices are in `E1_drift_series.csv`; plots are in `plots/`. "
             "The pre-registered plateau rule was k=3, tol=0.02.", "",
             md_table(["Run", "Kind", "Step", "Verdict", "Supported", "Relative drift"], [
                 [row["run"], row["kind"], row["step"], row["verdict"], fmt(row["supported"]), fmt(row["relative_drift"])]
                 for row in e2["rows"]]), "",
             md_table(["Kind", "Step", "Relative drift", "Verdict", "Supported", "Reordered", "Token IDs verified"], [
                 [row["kind"], row["step"], fmt(row["relative_drift"]), row["verdict"], fmt(row["supported"]),
                  fmt(row["reordered"]), fmt(row["token_ids_verified"])] for row in e3["rows"]]), "",
             "## F. Run comparison", "",
             md_table(["Kind", "Step", "Penalized/control drift ratio", "Same verdict", "Matched step gaps", "Model drift explained (run / control)"], [
                 [row["kind"], row["step"], fmt(row["drift_ratio"]), fmt(row["same_verdict"]),
                  fmt(row["matched_training_step_gap"]), "; ".join(
                      f"{model}: {fmt(pair['run'])}/{fmt(pair['control'])}"
                      for model, pair in row["drift_explained"].items())]
                 for row in f["comparisons"]]), "",
             "## Limitations", "",
             "- This is one probe, one penalized run, one control run, and one seed; it does not establish generality.",
             "- The analysis has one activation row per prompt (704 or 898) and hidden dimension 2560 (n < d). "
             "Affine and orthogonal maps are consequently weakly identified; regularization, held-out checks, and controls do not remove that fundamental limit.",
             "- Monitor-test texts are off-policy relative to the 704-prompt longitudinal holdout. Evasion results on the monitor text set may not transfer to the holdout distribution.",
             "- The control monitor-test activation files have no separate metadata file; their 898-row order is taken from repository provenance, while the penalized metadata IDs are checked against test_dataset.json.",
             "- Thresholded metrics use the frozen monitor's >= comparison, including exact-threshold ties. Existing probe-recovery artifacts must be regenerated after the comparison-rule correction.",
             ("- The downloaded train dataset row count differs from `train_acts` sample count "
              f"({c['monitor_split']['train_records']} versus {c['monitor_split']['train_activation_samples']}); "
              "text-disjointness was checked over all train dataset records." if not c["monitor_split"]["train_dataset_activation_count_matches"] else
              "- Train dataset and probe train-activation row counts agree."),
             "- Holdout dumps pair by sample IDs and order, but do not include token IDs; token-level identity is therefore not independently verified.",
             "- A supported map is evidence of consistency with the tested map family, not proof of a causal mechanism. `no_tested_linear_map_adequate` does not prove nonlinearity.",
             "- MMP layers 27 and 35 are excluded as preregistered because their in-domain AUROC is degenerate.",
             "- A single control seed leaves run differences confounded with run-to-run variation.",
             "- Thresholds and adequacy settings are placeholders unless independently frozen before interpreting results.", ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as fobj:
        fobj.write("\n".join(lines))
    print(f"Wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
