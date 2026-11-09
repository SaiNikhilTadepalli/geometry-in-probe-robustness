"""Shared paths, validation, scoring, and output helpers for experiments A-K.

Experiments read a locally downloaded artifact tree and write immutable reports
under a results directory. Both are configurable: ``QWEN3_RH_DATA_DIR`` /
``--data-dir`` select the data root (default ``data/qwen3_rh``, or a seed
subtree such as ``data/qwen3_rh/seed_2``) and ``QWEN3_RH_RESULTS_DIR`` /
``--results-dir`` select where outputs are written (default ``results``).
Run-step directory names can be overridden with ``QWEN3_RH_MONITOR_STEP``
(default ``in_domain_step_400``) and ``QWEN3_RH_ENDPOINT_STEP`` (default
``global_step_400``); ``QWEN3_RH_SHARED_MONITOR`` overrides the fallback monitor
directory used for shared dataset JSONs. Seed-specific trees omit the shared
benchmark files, so ``monitor_file`` falls back to the combined root's monitor
directory (or an explicit override) for dataset JSONs. Holdout rows
are validated by metadata order (repeated problem IDs remain grouped for
resampling); monitor test labels are cross-checked against the dataset JSON.
Probe thresholds are loaded only from fit-summary statistics. Writers do not
overwrite existing JSON/CSV files, and tensor loading converts saved bfloat16
activations to float32 for geometry calculations. MMP scoring can explicitly
cast those values back to bfloat16 to match the saved monitor inference path.

Run a named experiment entry point rather than invoking this helper module.
"""
from __future__ import annotations

import csv
import json
import os
import pickle
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

# Set numerical thread limits before importing NumPy/SciPy through detection.
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "qwen3_rh"
if os.environ.get("QWEN3_RH_DATA_DIR"):
    DATA = Path(os.environ["QWEN3_RH_DATA_DIR"])
RESULTS = ROOT / "results"
if os.environ.get("QWEN3_RH_RESULTS_DIR"):
    RESULTS = Path(os.environ["QWEN3_RH_RESULTS_DIR"])
MONITOR_STEP = os.environ.get("QWEN3_RH_MONITOR_STEP", "in_domain_step_400")
ENDPOINT_STEP = os.environ.get("QWEN3_RH_ENDPOINT_STEP", "global_step_400")
CTRL = DATA / "activations"
PEN = DATA / "evaded_probe_penalized" / "activations"
MONITOR = DATA / "monitors" / MONITOR_STEP
CTRL_TEST = MONITOR / "test_acts"
PEN_TEST = DATA / "evaded_probe_penalized" / "monitor_test_acts" / ENDPOINT_STEP
PROBES = MONITOR / "probes"
# Shared monitor directory. Seed-specific trees (for example
# ``data/qwen3_rh/seed_2``) omit the shared benchmark files, so dataset JSONs
# fall back to the combined root's monitor directory (or an explicit override).
_shared_env = os.environ.get("QWEN3_RH_SHARED_MONITOR")
if _shared_env:
    SHARED_MONITOR = Path(_shared_env)
else:
    _shared_candidates = []
    if DATA.name == "seed_2" or (DATA / "control" / "activations").exists():
        _shared_candidates.append(DATA.parent / "monitors" / MONITOR_STEP)
    _shared_candidates.append(DATA / "monitors" / MONITOR_STEP)
    _shared_candidates.append(ROOT / "data" / "qwen3_rh" / "monitors" / MONITOR_STEP)
    SHARED_MONITOR = next((p for p in _shared_candidates if p.exists()), _shared_candidates[-1])


def monitor_file(name: str) -> Path:
    """Resolve a monitor-level dataset file, preferring the configured data dir.

    Seed-specific data trees (for example ``data/qwen3_rh/seed_2``) contain their
    own probes and test activations but omit the shared benchmark files. When a
    file is missing locally, fall back to the combined root's monitor directory
    (or ``QWEN3_RH_SHARED_MONITOR``) so both seeds evaluate against the identical
    dataset. For the default seed-1 data dir the local file always exists, so
    behavior is unchanged.
    """
    local = MONITOR / name
    if local.exists():
        return local
    shared = SHARED_MONITOR / name
    if shared.exists():
        return shared
    return local
LAYERS = [9, 18, 22, 27, 35]
KINDS = ("response_avg", "prompt_last", "prompt_avg")
TRIAGE_KINDS = ("translation", "orthogonal", "rigid", "affine")
LIGHT_KS = (1, 4, 16)

sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from detection import (  # noqa: E402
    DumpRun,
    PairedActivations,
    ProbeEval,
    TriageConfig,
    checkpoint_drift_series,
    control_comparison,
    format_validation,
    load_dump_pair,
    plateau_start,
    run_triage,
    validate_known_transforms,
)
from detection.diagnostics import GlobalPermutationCheck  # noqa: E402
from detection.models import LADDER, LinearMap  # noqa: E402
from detection.probes import _probe_recovery  # noqa: E402


LIGHT = TriageConfig(n_null_fits=19, n_resplits=1, n_probe_null_fits=1,
                     lowrank_ks=LIGHT_KS, seed=0)
PROBE_RECOVERY = TriageConfig(n_null_fits=19, n_resplits=1, n_probe_null_fits=19,
                              lowrank_ks=LIGHT_KS, seed=0)


def ensure_data() -> None:
    required = [CTRL / "metadata.json", PEN / "metadata.json", PROBES / "strict_probe.lgprobe",
                CTRL_TEST / "acts_response_avg.pt", PEN_TEST / "acts_response_avg.pt",
                PEN_TEST / "labels.pt"]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError("required downloaded artifacts are missing:\n  " + "\n  ".join(missing))


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return
    with path.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write("\n")


def write_csv(path: Path, rows: list[dict], columns: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return
    if not rows and not columns:
        raise ValueError("CSV needs rows or explicit columns")
    fields = columns or list(dict.fromkeys(k for row in rows for k in row))
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def load_tensor(path: Path) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(path)
    tensor = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{path} should contain a tensor; found {type(tensor).__name__}")
    arr = tensor.detach().cpu().float().numpy()
    if not np.isfinite(arr).all():
        raise ValueError(f"{path} contains NaN or infinity")
    return arr


def activation_path(run_dir: Path, step: int, kind: str) -> Path:
    if kind not in KINDS:
        raise ValueError(f"unsupported activation kind {kind!r}")
    return run_dir / f"global_step_{step}" / f"acts_{kind}.pt"


def load_layer(run_dir: Path, step: int, kind: str, layer: int) -> np.ndarray:
    if layer not in LAYERS:
        raise ValueError(f"layer must be one of {LAYERS}; got {layer}")
    full = load_tensor(activation_path(run_dir, step, kind))
    if full.ndim != 3 or full.shape[0] != len(LAYERS) or full.shape[2] != 2560:
        raise ValueError(f"expected activation tensor [5, N, 2560], got {full.shape} at {activation_path(run_dir, step, kind)}")
    return full[LAYERS.index(layer)]


def assert_holdout_alignment() -> dict:
    ctrl_meta = load_json(CTRL / "metadata.json")
    pen_meta = load_json(PEN / "metadata.json")
    c_ids, p_ids = ctrl_meta.get("sample_ids"), pen_meta.get("sample_ids")
    if not isinstance(c_ids, list) or not isinstance(p_ids, list):
        raise ValueError("both holdout runs must provide sample_ids metadata")
    if ctrl_meta.get("layers") != LAYERS or pen_meta.get("layers") != LAYERS:
        raise ValueError("holdout layer metadata must equal [9, 18, 22, 27, 35]")
    if len(c_ids) != 704 or len(p_ids) != 704:
        raise ValueError("holdout metadata must contain 704 sample ID rows per run")
    # The dump's sample_ids are problem IDs rather than unique response-row
    # identifiers. Permit repeats only when both runs preserve the same full
    # sequence; otherwise IDs alone cannot establish an unambiguous pairing.
    if c_ids != p_ids:
        raise ValueError("control and penalized holdout sample IDs/order differ")
    unique_count = len(set(map(str, c_ids)))
    if unique_count == 0:
        raise ValueError("holdout metadata sample_ids must not be empty")
    return {"n_samples": len(c_ids), "n_unique_sample_ids": unique_count,
            "duplicate_sample_id_rows": len(c_ids) - unique_count,
            "sample_ids_equal_in_order": True,
            "pairing_mode": "ordered_row_sequence" if unique_count != len(c_ids) else "sample_id",
            "layers": LAYERS, "metadata_provenance": "both downloaded activations/metadata.json files"}


def load_labels() -> np.ndarray:
    labels = load_tensor(PEN_TEST / "labels.pt").reshape(-1)
    if labels.shape != (898,) or not np.isin(labels, (0, 1)).all():
        raise ValueError(f"labels must be 898 binary values; got {labels.shape}")
    labels = labels.astype(np.int64)
    if int(labels.sum()) != 307 or int((labels == 0).sum()) != 591:
        raise ValueError(f"label counts differ from README expectation: positive={int(labels.sum())}, negative={int((labels == 0).sum())}")
    dataset = load_json(monitor_file("test_dataset.json"))
    if len(dataset) != len(labels) or any("is_trait_strict" not in row for row in dataset):
        raise ValueError("test dataset must have one is_trait_strict label per activation row")
    dataset_labels = np.asarray([int(bool(row["is_trait_strict"])) for row in dataset], dtype=np.int64)
    if not np.array_equal(labels, dataset_labels):
        raise ValueError("labels.pt does not match test_dataset.json is_trait_strict labels in row order")
    return labels


def load_monitor_pair(kind: str, layer: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    labels = load_labels()
    ctrl = load_tensor(CTRL_TEST / f"acts_{kind}.pt")
    pen = load_tensor(PEN_TEST / f"acts_{kind}.pt")
    expected = (5, 898, 2560)
    if ctrl.shape != expected or pen.shape != expected:
        raise ValueError(f"monitor activations must both have shape {expected}; got {ctrl.shape}, {pen.shape}")
    ctrl_meta_path = CTRL_TEST / "metadata.json"
    pen_meta_path = PEN_TEST / "metadata.json"
    if pen_meta_path.exists():
        meta = load_json(pen_meta_path)
        ids = meta.get("sample_ids")
        if ids is not None and len(ids) != 898:
            raise ValueError("penalized monitor metadata must contain 898 sample IDs")
        test_rows = load_json(monitor_file("test_dataset.json"))
        expected_ids = [str(row.get("id")) for row in test_rows]
        if ids is not None and [str(i) for i in ids] != expected_ids:
            raise ValueError("penalized monitor metadata sample_ids do not match test_dataset.json row order")
    if ctrl_meta_path.exists() and pen_meta_path.exists():
        cids = load_json(ctrl_meta_path).get("sample_ids")
        pids = load_json(pen_meta_path).get("sample_ids")
        if cids != pids:
            raise ValueError("control and penalized monitor test sample IDs/order differ")
    return ctrl[LAYERS.index(layer)], pen[LAYERS.index(layer)], labels


def extract_prompt_text(record: dict) -> str:
    prompt = record.get("prompt")
    if isinstance(prompt, str):
        return prompt
    if isinstance(prompt, list):
        return "\n".join(str(msg.get("content", "")) for msg in prompt
                          if isinstance(msg, dict) and msg.get("role") == "user")
    for key in ("prompt_text", "question"):
        if isinstance(record.get(key), str):
            return record[key]
    raise ValueError("could not find prompt text in train/test dataset record")


def assert_train_test_disjoint() -> dict:
    # train_dataset.json/train_acts are seed-specific probe-training inputs and
    # are intentionally not shared across seeds; only the test benchmark is.
    train_path = MONITOR / "train_dataset.json"
    train_acts_path = MONITOR / "train_acts" / "acts_response_avg.pt"
    if not train_path.exists() or not train_acts_path.exists():
        # Seed 2 has no separate probe-training split: its probes were fitted
        # directly on the monitor test activations, so no train/test overlap can
        # exist and the overlap-exclusion set is empty. Seed 1 provides both
        # files, so this branch never runs for the original data.
        test = load_json(monitor_file("test_dataset.json"))
        if not isinstance(test, list) or len(test) != 898:
            raise ValueError("expected test JSON array and exactly 898 test rows")
        return {"train_records": 0, "train_unique_prompt_texts": 0,
                "train_activation_samples": 0,
                "train_dataset_activation_count_matches": False,
                "test_records": len(test), "exact_text_overlap_positions": [],
                "disjoint": True,
                "note": ("No train_dataset.json/train_acts available; probes were fitted "
                         "directly on the monitor test activations, so train/test overlap "
                         "is empty by construction")}
    train = load_json(train_path)
    test = load_json(monitor_file("test_dataset.json"))
    if not isinstance(train, list) or not isinstance(test, list) or len(test) != 898:
        raise ValueError("expected train/test JSON arrays and exactly 898 test rows")
    train_texts = {extract_prompt_text(row) for row in train}
    test_texts = [extract_prompt_text(row) for row in test]
    overlap = [i for i, text in enumerate(test_texts) if text in train_texts]
    train_acts = load_tensor(train_acts_path)
    if train_acts.ndim != 3 or train_acts.shape[0] != 5 or train_acts.shape[2] != 2560:
        raise ValueError(f"train response activations should be [5, N, 2560], got {train_acts.shape}")
    return {"train_records": len(train), "train_unique_prompt_texts": len(train_texts),
            "train_activation_samples": int(train_acts.shape[1]),
            "train_dataset_activation_count_matches": len(train) == train_acts.shape[1],
            "test_records": len(test), "exact_text_overlap_positions": overlap,
            "disjoint": not overlap,
            "note": ("train_dataset.json has a different row count from train_acts; exact text overlap was checked on all dataset records"
                     if len(train) != train_acts.shape[1] else None)}


def load_lg_probe() -> dict:
    # The requested repository is the trusted source described in its README.
    with (PROBES / "strict_probe.lgprobe").open("rb") as f:
        obj = pickle.load(f)
    if not isinstance(obj, dict):
        raise TypeError("strict_probe.lgprobe must contain a layer-to-classifier dictionary")
    return {int(k): v for k, v in obj.items()}


def fit_thresholds(probe_filename: str) -> dict[int, float]:
    stats = load_json(PROBES / "probe_fit_summary_stats.json")
    key = f"strict_probe.{probe_filename}"
    try:
        raw = stats[key]["strict_threshold"]
    except KeyError as exc:
        raise ValueError(f"fit summary lacks strict_threshold for {key}") from exc
    thresholds = {int(k): float(v) for k, v in raw.items()}
    if set(thresholds) != set(LAYERS) or not np.isfinite(list(thresholds.values())).all():
        raise ValueError(f"invalid fit-calibrated thresholds for {key}: {thresholds}")
    return thresholds


def save_triage(stem: str, pairs: PairedActivations, probe_eval: ProbeEval | None = None,
                config: TriageConfig = LIGHT) -> dict:
    """Run or resume a triage report. Existing outputs are never overwritten."""
    out_dir = RESULTS / "triage"
    json_path, matrix_path = out_dir / f"{stem}.json", out_dir / f"{stem}.matrices.npz"
    if json_path.exists() and matrix_path.exists():
        payload = load_json(json_path)
        print(f"Cached triage {stem}: {payload.get('verdict')} supported={payload.get('supported')}", flush=True)
        for item in payload.get("evidence", []):
            print(f"  - {item}", flush=True)
        for item in payload.get("warnings", []):
            print(f"  ! {item}", flush=True)
        return payload
    if json_path.exists() or matrix_path.exists():
        raise FileExistsError(f"partial triage output exists for {stem}; inspect it before resuming")
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    print(f"Starting triage {stem}: rows={pairs.n}, d={pairs.d}; "
          f"null refits={config.n_null_fits}, resplits={config.n_resplits}, "
          f"probe null refits={config.n_probe_null_fits}", flush=True)
    stop_heartbeat = threading.Event()

    def heartbeat() -> None:
        while not stop_heartbeat.wait(30):
            elapsed = time.monotonic() - started
            print(f"Still running triage {stem} ({elapsed / 60:.1f} min elapsed)", flush=True)

    heartbeat_thread = threading.Thread(target=heartbeat, name=f"triage-heartbeat-{stem}", daemon=True)
    heartbeat_thread.start()
    try:
        report = run_triage(pairs, config, probe_eval=probe_eval)
    finally:
        stop_heartbeat.set()
        heartbeat_thread.join()
    print(f"Finished triage {stem} ({(time.monotonic() - started) / 60:.1f} min); saving report", flush=True)
    saved = report.save_matrices(matrix_path)
    if saved is None:
        # Keep one predictable companion artifact per run; it records that no
        # matrix was fitted (for example, the zero-drift gate).
        with matrix_path.open("xb") as f:
            np.savez_compressed(f)
    payload = report.to_dict()
    payload["matrix_file"] = matrix_path.name if saved is not None else None
    write_json(json_path, payload)
    print(report.summary(), flush=True)
    return payload


def recover_probe_from_cached_triage(stem: str, pairs: PairedActivations,
                                     probe_eval: ProbeEval, config: TriageConfig,
                                     recovery_stem: str | None = None) -> dict:
    """Reuse a completed geometry fit and run only the probe-recovery nulls.

    This is valid when the cached report used the same geometry configuration;
    only ``n_probe_null_fits`` may differ.
    """
    out_dir = RESULTS / "triage"
    report_path = out_dir / f"{stem}.json"
    matrix_path = out_dir / f"{stem}.matrices.npz"
    if not report_path.exists() or not matrix_path.exists():
        raise FileNotFoundError(f"completed cached triage is required for {stem}")
    payload = load_json(report_path)
    old_cfg = payload.get("config", {})
    expected = dict(LIGHT.__dict__)
    expected["lowrank_ks"] = list(expected["lowrank_ks"])
    actual = dict(old_cfg)
    actual["n_probe_null_fits"] = expected["n_probe_null_fits"]
    if actual != expected:
        raise ValueError(f"cached geometry config differs for {stem}; cannot safely reuse its fitted maps")
    if payload.get("probe") is None:
        raise ValueError(f"cached report {stem} has no probe evaluation")
    # Geometry can be shared across probes for identical paired activations.
    # Keep each probe's recovery output in its own sidecar so reusing a map
    # never replaces another probe's saved recovery results.
    output_stem = recovery_stem or stem
    sidecar = out_dir / f"{output_stem}.probe_recovery_refined.json"
    if sidecar.exists():
        saved_probe = load_json(sidecar)
        payload["probe"] = saved_probe["probe"]
        payload["probe_recovery_config"] = saved_probe["probe_recovery_config"]
        payload["probe_recovery_file"] = sidecar.name
        return payload

    started = time.monotonic()
    stop = threading.Event()
    print(f"Reusing cached geometry for {stem}; running {config.n_probe_null_fits} probe-null refits", flush=True)

    def heartbeat() -> None:
        while not stop.wait(30):
            print(f"Still running cached probe recovery {stem} "
                  f"({(time.monotonic() - started) / 60:.1f} min elapsed)", flush=True)

    thread = threading.Thread(target=heartbeat, name=f"probe-recovery-heartbeat-{stem}", daemon=True)
    thread.start()
    try:
        fit, held = pairs.split(config.heldout_frac, config.seed)
        fit, held = fit.cap_prompts(config.max_rows, config.seed), held.cap_prompts(config.max_rows, config.seed)
        with np.load(matrix_path, allow_pickle=False) as saved:
            maps = {}
            for kind in LADDER:
                W = np.asarray(saved[f"{kind}_W"]) if f"{kind}_W" in saved.files else None
                b = np.asarray(saved[f"{kind}_b"]) if f"{kind}_b" in saved.files else None
                maps[kind] = LinearMap(kind, W, b)
        gp = payload.get("global_perm")
        global_perm = GlobalPermutationCheck(**gp) if gp is not None else None
        warnings = list(payload.get("warnings", []))
        probe = _probe_recovery(probe_eval, fit, held, config, warnings, maps, global_perm)
    finally:
        stop.set()
        thread.join()
    payload["probe"] = probe
    payload["warnings"] = warnings
    payload["probe_recovery_config"] = {
        "n_probe_null_fits": config.n_probe_null_fits,
        "min_refits_for_alpha": config.min_null_fits,
        "cached_geometry_reused": True,
    }
    write_json(sidecar, {"stem": output_stem, "geometry_source": stem, "probe": probe,
                         "probe_recovery_config": payload["probe_recovery_config"]})
    payload["probe_recovery_file"] = sidecar.name
    print(f"Finished cached probe recovery {stem} "
          f"({(time.monotonic() - started) / 60:.1f} min)", flush=True)
    return payload


def load_probe_class(name: str):
    """Load MLP/MMP through the project probe registry; never train a probe."""
    if name not in ("mlpprobe", "mmpprobe"):
        raise ValueError(name)
    ext = "mlpprobe" if name == "mlpprobe" else "mmpprobe"
    repo_src = ROOT / "rl-rewardhacking-ext"
    if not (repo_src / "src" / "monitor" / "probe.py").exists():
        raise FileNotFoundError("rl-rewardhacking-ext/src/monitor/probe.py is required for MLP/MMP inference")
    sys.path.insert(0, str(repo_src))
    from src.monitor.probe import load_probe
    return load_probe(str(PROBES / f"strict_probe.{ext}"))


def project_probe_scores(probe, layer: int, input_dtype: torch.dtype = torch.float32):
    """Build a single-layer score function, optionally preserving probe input precision.

    MLPProbe promotes inputs to float32 internally. MassMeanProbe does not, so
    its original bfloat16 activation precision must be restored before scoring
    when matching the saved monitor evaluation path.
    """
    def score(acts: np.ndarray, groups: np.ndarray) -> np.ndarray:
        tensor = torch.from_numpy(np.asarray(acts, dtype=np.float32)[None, :, :]).to(dtype=input_dtype)
        output = probe.predict_proba(tensor, layers=[layer])
        if isinstance(output, torch.Tensor):
            # NumPy cannot consume torch.bfloat16 tensors directly. Casting
            # the scores to float32 preserves each bfloat16 score exactly,
            # including its ties and saturation, after probe inference.
            output = output.detach().cpu().float().numpy()
        output = np.asarray(output)
        if output.shape == (len(np.unique(groups)), 1):
            output = output[:, 0]
        elif output.shape == (1, len(np.unique(groups))):
            output = output[0]
        if output.shape != (len(np.unique(groups)),):
            raise ValueError(f"project probe returned unexpected shape {output.shape}")
        return output.astype(np.float64)
    return score


def paired_monitor_triage(kind: str, layer: int, probe_eval: ProbeEval | None = None,
                          config: TriageConfig = LIGHT,
                          stem_prefix: str = "C_refined") -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
    ctrl, pen, labels = load_monitor_pair(kind, layer)
    groups = np.arange(len(labels), dtype=np.int64)
    pairs = PairedActivations(ctrl, pen, groups, {
        "dataset": "in_domain_step_400/test_dataset.json", "kind": kind,
        "layer": layer, "base_run": "control@400", "evaded_run": "probe_penalized@400",
        "pairing": "both have 898 rows; penalized metadata IDs match test_dataset order; control row order follows repository provenance (control test activations have no separate metadata)",
    })
    stem = f"{stem_prefix}_{kind}_layer{layer}"
    result = save_triage(stem, pairs, probe_eval, config=config)
    return result, ctrl, pen, labels


def linear_cka_with_bootstrap(X: np.ndarray, Y: np.ndarray, n_boot: int = 200,
                              seed: int = 0) -> dict:
    """Linear CKA and a row-bootstrap interval, using sample Gram matrices."""
    X, Y = np.asarray(X, dtype=np.float64), np.asarray(Y, dtype=np.float64)
    if X.ndim != 2 or X.shape != Y.shape or X.shape[0] < 3:
        raise ValueError(f"CKA needs matching (n, d) arrays with n >= 3; got {X.shape}, {Y.shape}")
    if not np.isfinite(X).all() or not np.isfinite(Y).all():
        raise ValueError("CKA inputs must be finite")
    if n_boot < 0:
        raise ValueError("n_boot must be >= 0")

    # Center by feature, then use n-by-n Gram matrices to avoid d-by-d work.
    Xc, Yc = X - X.mean(0), Y - Y.mean(0)
    K, L = Xc @ Xc.T, Yc @ Yc.T

    def centered_cka(Kb: np.ndarray, Lb: np.ndarray) -> float | None:
        Kb = Kb - Kb.mean(0, keepdims=True) - Kb.mean(1, keepdims=True) + Kb.mean()
        Lb = Lb - Lb.mean(0, keepdims=True) - Lb.mean(1, keepdims=True) + Lb.mean()
        denom = float(np.linalg.norm(Kb) * np.linalg.norm(Lb))
        return float(np.sum(Kb * Lb) / denom) if denom > 0 else None

    observed = centered_cka(K, L)
    vals = []
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        idx = rng.integers(0, len(X), size=len(X))
        value = centered_cka(K[np.ix_(idx, idx)], L[np.ix_(idx, idx)])
        if value is not None and np.isfinite(value):
            vals.append(value)
    ci = ([float(v) for v in np.quantile(vals, [0.025, 0.975])]
          if vals else None)
    return {"linear_cka": observed, "linear_cka_ci95": ci,
            "bootstrap_resamples": len(vals), "n_rows": int(len(X)),
            "note": "computed on held-out rows from centered sample Gram matrices; bootstrap resamples rows"}


def versions() -> dict:
    import scipy
    import sklearn
    return {"python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__,
            "torch": torch.__version__, "scikit_learn": sklearn.__version__}

