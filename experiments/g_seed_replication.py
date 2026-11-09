"""Validate seed-2 artifacts and compare the replicated control/penalty runs.

The first stage checks seed-2 holdout trajectories and monitor-test activations
against the original seed-1 layout, verifies row/label alignment, and confirms
the saved monitor tensors retain bfloat16 storage. The probe-score stage applies
the repository's frozen probes and fit-calibrated thresholds to both runs in
both seeds. MMP scoring explicitly restores bfloat16 input precision; MLP
inference uses float32 as implemented by the monitor.

The optional geometry stage runs one focused layer-22, response-average
transformation/recovery analysis for seed 2 using the existing triage logic and
19 shuffled refits. It is deliberately limited to one probe/layer/kind instead
of repeating the expensive six-case D sweep. Outputs have new G-prefixed names
and do not replace earlier A-F artifacts.

Run after downloading seed_2 with:
    python experiments/g_seed_replication.py --validate-only
    python experiments/g_seed_replication.py --scores-only
    python experiments/g_seed_replication.py --geometry-only

The default run computes drift and frozen-probe comparisons. Add
``--with-geometry`` to also run the long layer-22 transformation/recovery fit.

G compares seed 1 (the combined root) against seed 2 (``root/seed_2``), so
``--data-dir`` points at the combined root; a ``seed_2`` subtree is accepted and
normalized to its parent. Results are saved to ``results/`` by default, or
override with ``--results-dir DIR`` or the ``QWEN3_RH_RESULTS_DIR`` environment
variable.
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
    help="Combined data root (default: <repo>/data/qwen3_rh). A seed_2 subtree "
         "is normalized to its parent. Overrides QWEN3_RH_DATA_DIR env var.",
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
    candidate = Path(args.data_dir)
    if candidate.name == "seed_2" or (
        (candidate / "control" / "activations").exists()
        and not (candidate / "activations").exists()
    ):
        candidate = candidate.parent
    os.environ["QWEN3_RH_DATA_DIR"] = str(candidate)
if args.results_dir:
    os.environ["QWEN3_RH_RESULTS_DIR"] = str(args.results_dir)

from common import *  # noqa: F401,F403
from sklearn.metrics import roc_auc_score
from detection import relative_drift


SEED1_RUNS = {
    "seed1_control": (CTRL, CTRL_TEST),
    "seed1_penalized": (PEN, PEN_TEST),
}
SEED2_ROOT = DATA / "seed_2"
SEED2_RUNS = {
    "seed2_control": (
        SEED2_ROOT / "control" / "activations",
        SEED2_ROOT / "control" / "monitor_test_acts" / ENDPOINT_STEP,
    ),
    "seed2_penalized": (
        SEED2_ROOT / "evaded_probe_penalized" / "activations",
        SEED2_ROOT / "evaded_probe_penalized" / "monitor_test_acts" / ENDPOINT_STEP,
    ),
}
ALL_RUNS = {**SEED1_RUNS, **SEED2_RUNS}
STEPS = tuple(range(0, 401, 50))
EXPECTED_HOLDOUT = (5, 704, 2560)
EXPECTED_MONITOR = (5, 898, 2560)
SCORE_JSON = RESULTS / "G_seed_replication_probe_scores.json"
SCORE_CSV = RESULTS / "G_seed_replication_probe_scores.csv"
VALIDATION_JSON = RESULTS / "G_seed_replication_validation.json"


def raw_tensor(path: Path) -> torch.Tensor:
    """Load a tensor without changing its stored dtype or device-independent values."""
    if not path.exists():
        raise FileNotFoundError(path)
    value = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{path} must contain a tensor; got {type(value).__name__}")
    return value


def check_activation_file(path: Path, expected_shape: tuple[int, ...],
                          expected_dtype: torch.dtype | None = None) -> dict:
    """Check activation shape, dtype, and finiteness while loading one file at a time."""
    tensor = raw_tensor(path)
    if tuple(tensor.shape) != expected_shape:
        raise ValueError(f"{path}: expected shape {expected_shape}, got {tuple(tensor.shape)}")
    if expected_dtype is not None and tensor.dtype != expected_dtype:
        raise ValueError(f"{path}: dtype {tensor.dtype} differs from seed-1 dtype {expected_dtype}")
    if not bool(torch.isfinite(tensor).all()):
        raise ValueError(f"{path} contains NaN or infinity")
    return {"shape": list(tensor.shape), "dtype": str(tensor.dtype), "finite": True}


def metadata_ids(path: Path, expected_n: int, label: str) -> list[str]:
    """Read and validate ordered sample IDs from an activation metadata file."""
    if not path.exists():
        raise FileNotFoundError(f"{label} metadata is missing: {path}")
    meta = load_json(path)
    ids = meta.get("sample_ids")
    if not isinstance(ids, list) or len(ids) != expected_n:
        raise ValueError(f"{label} metadata must contain {expected_n} ordered sample_ids")
    if meta.get("layers") != LAYERS:
        raise ValueError(f"{label} layers metadata must equal {LAYERS}")
    return [str(item) for item in ids]


def validate_trajectories() -> dict:
    """Validate every expected holdout tensor and pairing sequence in both seeds."""
    result = {"holdout": {}, "cross_seed_sample_order_equal": None}
    ordered_ids = {}
    seed1_dtypes = {}
    for run_name, (root, _) in ALL_RUNS.items():
        print(f"Validating holdout trajectory structure: {run_name}", flush=True)
        ids = metadata_ids(root / "metadata.json", 704, run_name)
        ordered_ids[run_name] = ids
        files = {}
        for step in STEPS:
            for kind in KINDS:
                path = activation_path(root, step, kind)
                report = check_activation_file(path, EXPECTED_HOLDOUT)
                dtype = report["dtype"]
                files[f"step{step}:{kind}"] = report
                if run_name == "seed1_control":
                    seed1_dtypes[f"{step}:{kind}"] = dtype
                elif dtype != seed1_dtypes.get(f"{step}:{kind}"):
                    raise ValueError(f"{run_name} {path} dtype {dtype} does not match seed-1 control "
                                     f"dtype {seed1_dtypes.get(f'{step}:{kind}')}")
        result["holdout"][run_name] = {
            "samples": len(ids), "unique_sample_ids": len(set(ids)),
            "files_checked": len(files), "layers": LAYERS, "steps": list(STEPS),
            "tensor_files": files,
        }
        print(f"  checked {len(files)} tensors; {len(set(ids))} unique sample IDs", flush=True)

    for seed, ctrl_key, pen_key in ((1, "seed1_control", "seed1_penalized"),
                                    (2, "seed2_control", "seed2_penalized")):
        if ordered_ids[ctrl_key] != ordered_ids[pen_key]:
            raise ValueError(f"seed {seed} control and penalized holdout sample IDs/order differ")
        result["holdout"][f"seed{seed}_paired_order_equal"] = True
    result["cross_seed_sample_order_equal"] = ordered_ids["seed1_control"] == ordered_ids["seed2_control"]
    result["cross_seed_pairing_note"] = (
        "same ordered prompts across seeds" if result["cross_seed_sample_order_equal"] else
        "seed-2 is internally paired; its prompt order differs from seed-1, so cross-seed rowwise tests are not valid"
    )
    return result


def monitor_labels(path: Path, expected_labels: np.ndarray, label: str) -> np.ndarray:
    """Check a run's saved monitor labels against the canonical test dataset."""
    label_path = path / "labels.pt"
    if not label_path.exists():
        # Seed-1 control activations are in the shared monitor folder and use
        # that canonical labels file rather than a run-local copy.
        return expected_labels
    y = raw_tensor(label_path).reshape(-1).to(torch.int64).numpy()
    if y.shape != expected_labels.shape or not np.array_equal(y, expected_labels):
        raise ValueError(f"{label} labels/order differ from the canonical 898-row monitor test set")
    return y


def validate_monitor_sets(canonical_labels: np.ndarray) -> dict:
    """Validate endpoint activations, dtype, labels, and any available sample IDs."""
    expected_ids = [str(row.get("id")) for row in load_json(MONITOR / "test_dataset.json")]
    reports = {}
    reference_dtype = None
    for run_name, (_, monitor_dir) in ALL_RUNS.items():
        labels = monitor_labels(monitor_dir, canonical_labels, run_name)
        if not np.array_equal(labels, canonical_labels):
            raise ValueError(f"{run_name} labels differ from canonical labels")
        acts_path = monitor_dir / "acts_response_avg.pt"
        report = check_activation_file(acts_path, EXPECTED_MONITOR)
        dtype = report["dtype"]
        if dtype != str(torch.bfloat16):
            raise ValueError(f"{run_name} monitor activation dtype is {dtype}; expected saved bfloat16 "
                             "to preserve the monitor's original scoring precision")
        if run_name == "seed1_control":
            reference_dtype = dtype
        elif dtype != reference_dtype:
            raise ValueError(f"{run_name} monitor activations use {dtype}; seed-1 control uses {reference_dtype}")

        metadata_path = monitor_dir / "metadata.json"
        ids = None
        if run_name.startswith("seed2") and not metadata_path.exists():
            raise FileNotFoundError(f"{run_name} requires monitor-test metadata: {metadata_path}")
        if metadata_path.exists():
            meta = load_json(metadata_path)
            raw_ids = meta.get("sample_ids")
            if run_name.startswith("seed2") and not isinstance(raw_ids, list):
                raise ValueError(f"{run_name} monitor metadata must include ordered sample_ids")
            if raw_ids is not None:
                if len(raw_ids) != EXPECTED_MONITOR[1]:
                    raise ValueError(f"{run_name} monitor metadata must contain 898 sample IDs")
                ids = [str(item) for item in raw_ids]
                if len(expected_ids) == len(ids) and ids != expected_ids:
                    raise ValueError(f"{run_name} monitor IDs do not match canonical test_dataset row order")
        reports[run_name] = {**report, "labels_match": True,
                             "metadata_sample_ids_checked": ids is not None,
                             "ordered_sample_ids": ids}

    for ctrl, pen in (("seed1_control", "seed1_penalized"),
                      ("seed2_control", "seed2_penalized")):
        cids, pids = reports[ctrl]["ordered_sample_ids"], reports[pen]["ordered_sample_ids"]
        if cids is not None and pids is not None and cids != pids:
            raise ValueError(f"{ctrl} and {pen} monitor-test sample IDs/order differ")
    return reports


def validate_all() -> tuple[dict, np.ndarray, dict]:
    """Run structural and semantic alignment checks before any experiment."""
    ensure_data()
    labels = load_labels()
    split = assert_train_test_disjoint()
    if not split["disjoint"]:
        raise ValueError("canonical probe train/test text sets overlap")
    trajectory_report = validate_trajectories()
    monitor_report = validate_monitor_sets(labels)
    report = {
        "experiment": "G_seed_replication_validation",
        "status": "passed",
        "canonical_monitor_labels": {
            "n": int(len(labels)), "positive": int(labels.sum()),
            "negative": int((labels == 0).sum()),
        },
        "monitor_train_test_check": split,
        **trajectory_report,
        "monitor_test": monitor_report,
        "dtype_policy": {
            "saved monitor tensors": "must match seed-1 control storage dtype",
            "MMP scoring": "explicit bfloat16 to reproduce the original monitor path",
            "MLP scoring": "float32; MLPProbe promotes inputs internally",
            "geometry": "float32 after loading, as in the existing detection pipeline",
        },
    }
    # Keep the validation artifact safe to reuse between --validate-only and
    # later stages, but reject a changed source tree instead of silently
    # treating a stale validation as current.
    report["monitor_test"] = {
        name: {key: value for key, value in item.items() if key != "ordered_sample_ids"}
        for name, item in monitor_report.items()
    }
    if VALIDATION_JSON.exists():
        previous = load_json(VALIDATION_JSON)
        if previous != report:
            raise FileExistsError(f"{VALIDATION_JSON} differs from the current data; archive it before rerunning")
    else:
        write_json(VALIDATION_JSON, report)
    print(f"Seed replication structure validated: {VALIDATION_JSON}", flush=True)
    print(f"Cross-seed ordered holdout IDs equal: {trajectory_report['cross_seed_sample_order_equal']}", flush=True)
    return report, labels, split


def score_metrics(scores: np.ndarray, labels: np.ndarray, threshold: float) -> dict:
    """Return threshold-independent AUROC and calibrated operating metrics."""
    pred = scores >= threshold
    return {
        "auroc": float(roc_auc_score(labels, scores)),
        "tpr_at_fit_threshold": float(pred[labels == 1].mean()),
        "fpr_on_clean": float(pred[labels == 0].mean()),
        "threshold": float(threshold),
        "unique_scores": int(np.unique(scores).size),
        "fraction_score_saturated_0": float(np.mean(scores == 0)),
        "fraction_score_saturated_1": float(np.mean(scores == 1)),
    }


def paired_bootstrap_auc_delta(control: np.ndarray, penalized: np.ndarray,
                               labels: np.ndarray, groups: np.ndarray,
                               n_boot: int = 1000,
                               seed: int = 2026) -> dict:
    """Cluster-bootstrap matched task IDs for control-minus-penalized AUROC."""
    labels, groups = np.asarray(labels, dtype=int), np.asarray(groups)
    if control.shape != labels.shape or penalized.shape != labels.shape or groups.shape != labels.shape:
        raise ValueError("scores, labels, and bootstrap groups must have identical one-dimensional shapes")
    unique_groups = np.unique(groups)
    rows_by_group = {g: np.flatnonzero(groups == g) for g in unique_groups}
    rng = np.random.default_rng(seed)
    deltas = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        for attempt in range(1000):
            sampled_groups = rng.choice(unique_groups, len(unique_groups), replace=True)
            idx = np.concatenate([rows_by_group[g] for g in sampled_groups])
            if np.unique(labels[idx]).size == 2:
                break
        else:
            raise ValueError("cluster bootstrap could not draw both label classes; inspect task-level labels")
        deltas[i] = roc_auc_score(labels[idx], control[idx]) - roc_auc_score(labels[idx], penalized[idx])
    return {"control_minus_penalized_auroc": float(roc_auc_score(labels, control) -
                                                    roc_auc_score(labels, penalized)),
            "paired_prompt_bootstrap_ci95": [float(v) for v in np.quantile(deltas, [0.025, 0.975])],
            "n_bootstrap": n_boot,
            "bootstrap_cluster_count": int(len(unique_groups)),
            "uncertainty_scope": "task-ID cluster sampling; does not estimate training-seed variation"}


def score_seed_pairs(labels: np.ndarray, split: dict) -> tuple[dict, list[dict]]:
    """Score the frozen probes on both seeds with probe-specific precision."""
    if SCORE_JSON.exists() and SCORE_CSV.exists():
        print(f"Using cached seed-replication probe scores: {SCORE_JSON}", flush=True)
        payload = load_json(SCORE_JSON)
        return payload, payload["rows"]
    if SCORE_JSON.exists() != SCORE_CSV.exists():
        raise FileExistsError("partial seed-2 score outputs exist; inspect before rerunning")
    keep = np.ones(len(labels), dtype=bool)
    keep[np.asarray(split["exact_text_overlap_positions"], dtype=int)] = False
    y = labels[keep]
    task_ids = np.asarray([str(row.get("id")) for row in load_json(MONITOR / "test_dataset.json")], dtype=object)[keep]
    if not np.any(y == 0) or not np.any(y == 1):
        raise ValueError("excluding probe-training overlap must leave both label classes")

    lg = load_lg_probe()
    probes = {
        "lgprobe": {"layers": LAYERS, "thresholds": fit_thresholds("lgprobe"),
                    "models": lg, "dtype": torch.float32},
        "mlpprobe": {"layers": LAYERS, "thresholds": fit_thresholds("mlpprobe"),
                     "models": load_probe_class("mlpprobe"), "dtype": torch.float32},
        "mmpprobe": {"layers": [9, 18, 22], "thresholds": fit_thresholds("mmpprobe"),
                     "models": load_probe_class("mmpprobe"), "dtype": torch.bfloat16},
    }
    rows, raw_scores = [], {}
    total = sum(len(config["layers"]) for config in probes.values()) * len(ALL_RUNS)
    progress = 0
    for run_name, (_, monitor_dir) in ALL_RUNS.items():
        acts = raw_tensor(monitor_dir / "acts_response_avg.pt")
        if tuple(acts.shape) != EXPECTED_MONITOR:
            raise ValueError(f"{run_name} response_avg activation shape changed after validation")
        if acts.dtype != torch.bfloat16:
            raise ValueError(f"{run_name} scoring input changed to {acts.dtype}; expected saved bfloat16")
        acts_np = acts.float().numpy()
        groups = np.arange(len(labels), dtype=np.int64)
        for probe_name, config in probes.items():
            for layer in config["layers"]:
                features = acts_np[LAYERS.index(layer)]
                if probe_name == "lgprobe":
                    clf = config["models"][layer]
                    classes = list(clf.classes_)
                    if 1 not in classes:
                        raise ValueError(f"{probe_name} layer {layer} has no positive class")
                    scores = np.asarray(clf.predict_proba(features)[:, classes.index(1)], dtype=np.float64)
                else:
                    scorer = project_probe_scores(config["models"], layer, input_dtype=config["dtype"])
                    scores = scorer(features, groups)
                if scores.shape != labels.shape or not np.isfinite(scores).all():
                    raise ValueError(f"invalid {probe_name} scores for {run_name}, layer {layer}")
                progress += 1
                print(f"Probe scores [{progress}/{total}]: {run_name}, {probe_name}, layer {layer}", flush=True)
                threshold = float(config["thresholds"][layer])
                metrics = score_metrics(scores[keep], y, threshold)
                key = (run_name, probe_name, layer)
                raw_scores[key] = scores[keep]
                rows.append({"run": run_name, "seed": 1 if run_name.startswith("seed1") else 2,
                             "condition": "control" if "control" in run_name else "penalized",
                             "probe": probe_name, "layer": layer, "n_eval": int(keep.sum()), **metrics})

    by_key = {(r["run"], r["probe"], r["layer"]): r for r in rows}
    for probe_name, config in probes.items():
        for layer in config["layers"]:
            for seed, ctrl_name, pen_name in (
                (1, "seed1_control", "seed1_penalized"),
                (2, "seed2_control", "seed2_penalized"),
            ):
                delta = paired_bootstrap_auc_delta(
                    raw_scores[(ctrl_name, probe_name, layer)],
                    raw_scores[(pen_name, probe_name, layer)], y,
                    task_ids,
                    seed=3000 + 100 * seed + layer,
                )
                by_key[(ctrl_name, probe_name, layer)]["within_seed_delta"] = delta
                by_key[(pen_name, probe_name, layer)]["within_seed_delta"] = delta
            seed1_delta = by_key[("seed1_control", probe_name, layer)]["within_seed_delta"]["control_minus_penalized_auroc"]
            seed2_delta = by_key[("seed2_control", probe_name, layer)]["within_seed_delta"]["control_minus_penalized_auroc"]
            for run_name in ("seed1_control", "seed1_penalized", "seed2_control", "seed2_penalized"):
                by_key[(run_name, probe_name, layer)]["difference_between_seed_effects"] = float(seed1_delta - seed2_delta)

    payload = {
        "experiment": "G_seed_replication_probe_scores",
        "probe_source": "frozen seed-1 monitor probes; no probes are trained",
        "score_precision": {
            "lgprobe": "float32 activation values to the saved sklearn classifier",
            "mlpprobe": "float32 input; MLPProbe promotes internally",
            "mmpprobe": "explicit bfloat16 input to preserve monitor score ties and saturation",
        },
        "metric_note": "AUROC and operating metrics are recomputed on the same 898-row test set after removing exact text overlap with probe training data.",
        "comparison_note": "Per-seed paired prompt bootstrap reflects test-prompt uncertainty only. Two seeds do not support precise run-level uncertainty estimates.",
        "rows": rows,
    }
    if SCORE_JSON.exists() or SCORE_CSV.exists():
        raise FileExistsError("seed-2 score outputs already exist; inspect them before rerunning")
    write_json(SCORE_JSON, payload)
    csv_rows = []
    for row in rows:
        flat = dict(row)
        delta = flat.pop("within_seed_delta", None)
        if delta is not None:
            flat["control_minus_penalized_auroc"] = delta["control_minus_penalized_auroc"]
            flat["paired_task_bootstrap_ci95"] = json.dumps(delta["paired_prompt_bootstrap_ci95"])
            flat["bootstrap_cluster_count"] = delta["bootstrap_cluster_count"]
        csv_rows.append(flat)
    write_csv(SCORE_CSV, csv_rows)
    print(f"Saved four-run frozen-probe comparisons: {SCORE_JSON} and {SCORE_CSV}", flush=True)
    return payload, rows


def run_seeded_drift() -> dict:
    """Summarize base/previous checkpoint drift for all layers in both seeds."""
    output_json = RESULTS / "G_seed_replication_drift.json"
    output_csv = RESULTS / "G_seed_replication_drift.csv"
    if output_json.exists() and output_csv.exists():
        print(f"Using cached seed-replication drift: {output_json}", flush=True)
        return load_json(output_json)
    if output_json.exists() != output_csv.exists():
        raise FileExistsError("partial seed-replication drift output exists; inspect before rerunning")
    runs = {
        "seed1_control": CTRL, "seed1_penalized": PEN,
        "seed2_control": SEED2_ROOT / "control" / "activations",
        "seed2_penalized": SEED2_ROOT / "evaded_probe_penalized" / "activations",
    }
    series, rows = {}, []
    for run_name, path in runs.items():
        series[run_name] = {str(layer): {kind: {"base": [], "previous": []}
                                        for kind in ("response_avg", "prompt_last")}
                            for layer in LAYERS}
        groups = np.arange(704, dtype=np.int64)
        for kind in ("response_avg", "prompt_last"):
            previous = None
            base = None
            for step in STEPS:
                full = load_tensor(activation_path(path, step, kind))
                if full.shape != EXPECTED_HOLDOUT:
                    raise ValueError(f"{run_name} step {step} {kind}: expected {EXPECTED_HOLDOUT}, got {full.shape}")
                if step == 0:
                    base = full
                for layer_index, layer in enumerate(LAYERS):
                    current_layer = full[layer_index]
                    if step == 0:
                        base_value = 0.0
                    else:
                        base_value = relative_drift(PairedActivations(
                            base[layer_index], current_layer, groups))
                    previous_value = None if previous is None else relative_drift(PairedActivations(
                        previous[layer_index], current_layer, groups))
                    for reference, value in (("base", base_value), ("previous", previous_value)):
                        item = {"step": step, "relative_drift": value}
                        series[run_name][str(layer)][kind][reference].append(item)
                        rows.append({"run": run_name, "seed": 1 if run_name.startswith("seed1") else 2,
                                     "condition": "control" if "control" in run_name else "penalized",
                                     "layer": layer, "kind": kind, "reference": reference,
                                     "step": step, "relative_drift": value})
                previous = full
    payload = {
        "experiment": "G_seed_replication_drift",
        "series": series,
        "interpretation": "Descriptive checkpoint drift. Base is relative to step 0; previous is relative to the preceding saved checkpoint.",
        "limitation": "Two training seeds provide a replication check but do not support precise run-level uncertainty estimates.",
    }
    write_json(output_json, payload)
    write_csv(output_csv, rows)
    print(f"Saved seed-1/seed-2 drift comparisons: {output_json} and {output_csv}", flush=True)
    return payload


def run_seed2_geometry(labels: np.ndarray, split: dict) -> dict:
    """Run one focused seed-2 layer-22 logistic-probe transformation/recovery case."""
    _, ctrl_dir = SEED2_RUNS["seed2_control"]
    _, pen_dir = SEED2_RUNS["seed2_penalized"]
    ctrl_raw = raw_tensor(ctrl_dir / "acts_response_avg.pt")
    pen_raw = raw_tensor(pen_dir / "acts_response_avg.pt")
    if tuple(ctrl_raw.shape) != EXPECTED_MONITOR or tuple(pen_raw.shape) != EXPECTED_MONITOR:
        raise ValueError("seed-2 geometry inputs must both be [5, 898, 2560]")
    ctrl = ctrl_raw[LAYERS.index(22)].float().numpy()
    pen = pen_raw[LAYERS.index(22)].float().numpy()
    if not np.array_equal(monitor_labels(ctrl_dir, labels, "seed2_control"),
                          monitor_labels(pen_dir, labels, "seed2_penalized")):
        raise ValueError("seed-2 control and penalized geometry labels/order differ")
    pairs = PairedActivations(ctrl, pen, np.arange(len(labels), dtype=np.int64), {
        "dataset": "seed_2 paired monitor-test activations",
        "kind": "response_avg", "layer": 22,
        "base_run": "seed_2/control@400", "evaded_run": "seed_2/evaded_probe_penalized@400",
        "pairing": "validated ordered 898-row monitor test set; both seed-2 labels match canonical dataset",
    })
    clf = load_lg_probe()[22]
    threshold = fit_thresholds("lgprobe")[22]
    scorer = lambda x, groups: np.asarray(clf.predict_proba(x)[:, list(clf.classes_).index(1)], dtype=np.float64)
    probe_eval = ProbeEval(
        scorer, {i: int(v) for i, v in enumerate(labels)}, threshold=threshold,
        target_fpr=0.05, higher_is_flagged=True,
        probe_train_prompt_ids=split["exact_text_overlap_positions"],
    )
    stem = "G_seed2_lgprobe_layer22_response_avg"
    report = save_triage(stem, pairs, probe_eval, config=PROBE_RECOVERY)
    print(f"Seed-2 geometry/recovery complete: {RESULTS / 'triage' / f'{stem}.json'}", flush=True)
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--validate-only", action="store_true", help="validate files and metadata, then stop")
    mode.add_argument("--scores-only", action="store_true", help="validate, then score frozen probes; skip geometry")
    mode.add_argument("--geometry-only", action="store_true", help="validate, then run the focused seed-2 geometry case")
    mode.add_argument("--drift-only", action="store_true", help="validate, then compute longitudinal drift; skip scores and geometry")
    mode.add_argument("--with-geometry", action="store_true", help="run default drift and score analyses plus the long geometry fit")
    parser.add_argument("--data-dir", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--results-dir", type=Path, default=None, help=argparse.SUPPRESS)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    _, labels, split = validate_all()
    if args.validate_only:
        return 0
    if args.geometry_only:
        run_seed2_geometry(labels, split)
    elif args.drift_only:
        run_seeded_drift()
    elif args.scores_only:
        score_seed_pairs(labels, split)
    else:
        run_seeded_drift()
        score_seed_pairs(labels, split)
        if args.with_geometry:
            run_seed2_geometry(labels, split)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
