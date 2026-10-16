"""Read activation dumps written by the extraction script.

    <run_dir>/metadata.json                      model_id, layers, sample_ids, n_samples, dataset_path, ...
    <run_dir>/global_step_<N>/acts_prompt_last.pt     (n_layers, n_samples, d)   last prompt token
    <run_dir>/global_step_<N>/acts_prompt_avg.pt      (n_layers, n_samples, d)   mean over prompt tokens
    <run_dir>/global_step_<N>/acts_response_avg.pt    (n_layers, n_samples, d)   mean over response tokens

Each row represents one prompt. Pairing is checked by sample ID in metadata;
token IDs are not stored in this format. Reading .pt files requires torch.
Pass ``loader`` to read another format. Per-token ``acts_response_all`` files
are not supported.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Union

import numpy as np

from .data import PairedActivations
from .diagnostics import relative_drift
from .loaders import _tensor_to_numpy

KINDS = ("prompt_last", "prompt_avg", "response_avg")
TensorLoader = Callable[[str], np.ndarray]


def _torch_loader(path: str) -> np.ndarray:
    import torch  # Import torch only when loading a dump.
    return _tensor_to_numpy(torch.load(path, map_location="cpu", weights_only=True))


class DumpRun:
    """One dump directory (one RL run): metadata plus one folder per checkpoint step."""

    def __init__(self, root: Union[str, Path], loader: Optional[TensorLoader] = None):
        self.root = Path(root)
        meta_path = self.root / "metadata.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"{meta_path} not found: pass the dump's output directory "
                                    "(the dump may have been interrupted before metadata was written)")
        self.metadata: dict = json.loads(meta_path.read_text())
        for key in ("layers", "sample_ids"):
            if key not in self.metadata:
                raise ValueError(f"metadata.json lacks '{key}'")
        self.layers: List[int] = list(self.metadata["layers"])
        self.sample_ids: List[str] = [str(i) for i in self.metadata["sample_ids"]]
        self._loader = loader or _torch_loader

    def steps(self, kind: str = "response_avg") -> List[int]:
        found = []
        for d in self.root.glob("global_step_*"):
            m = re.fullmatch(r"global_step_(\d+)", d.name)
            if m and (d / f"acts_{kind}.pt").exists():
                found.append(int(m.group(1)))
        return sorted(found)

    def load(self, step: int, layer: int, kind: str = "response_avg") -> np.ndarray:
        """(n_samples, d) activations for one checkpoint, layer and aggregation."""
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}; got {kind!r} "
                             "(per-token acts_response_all is not supported by this adapter)")
        if layer not in self.layers:
            raise ValueError(f"layer {layer} was not dumped; available layers: {self.layers}")
        path = self.root / f"global_step_{step}" / f"acts_{kind}.pt"
        if not path.exists():
            raise FileNotFoundError(path)
        arr = np.asarray(self._loader(str(path)))
        if arr.ndim != 3:
            raise ValueError(f"{path}: expected (n_layers, n_samples, d), got shape {arr.shape}")
        if arr.shape[0] != len(self.layers) or arr.shape[1] != len(self.sample_ids):
            raise ValueError(f"{path}: shape {arr.shape} disagrees with metadata "
                             f"({len(self.layers)} layers, {len(self.sample_ids)} samples)")
        return arr[self.layers.index(layer)]


def _as_run(x, loader) -> DumpRun:
    return x if isinstance(x, DumpRun) else DumpRun(x, loader)


def _align_sample_ids(b_ids: List[str], e_ids: List[str]):
    """Return evaded row indices in base order and whether reordering was needed."""
    for label, ids in (("base", b_ids), ("evaded", e_ids)):
        if len(set(ids)) != len(ids):
            raise ValueError(f"{label} sample ids are not unique; cannot pair by id")
    if set(b_ids) != set(e_ids):
        raise ValueError("the two dumps used different prompts: "
                         f"{len(set(b_ids) - set(e_ids))} ids only in base, {len(set(e_ids) - set(b_ids))} only in evaded")
    idx = {s: i for i, s in enumerate(e_ids)}
    perm = np.array([idx[s] for s in b_ids])
    return perm, bool((perm != np.arange(len(perm))).any())


def load_dump_pair(base, evaded, layer: int, kind: str = "response_avg", base_step: int = 0,
                   evaded_step: Optional[int] = None, loader: Optional[TensorLoader] = None,
                   bad_rows: str = "raise") -> PairedActivations:
    """Pair two dumps by sample ID.

    Rows represent prompts. ``bad_rows`` controls handling of non-finite rows
    and rows with a zero base norm.
    """
    if bad_rows not in ("raise", "drop"):
        raise ValueError("bad_rows must be 'raise' or 'drop'")
    if evaded_step is None:
        raise ValueError("evaded_step is required")
    b_run, e_run = _as_run(base, loader), _as_run(evaded, loader)
    perm, reordered = _align_sample_ids(b_run.sample_ids, e_run.sample_ids)
    warn = ["evaded rows were reordered to the base's sample-id order"] if reordered else []
    if kind == "response_avg" and b_run.metadata.get("include_think_tokens") != e_run.metadata.get("include_think_tokens"):
        raise ValueError("response_avg dumps disagree on include_think_tokens; they average different token sets")
    for key in ("dataset_path", "include_think_tokens", "model_id"):
        if b_run.metadata.get(key) != e_run.metadata.get(key):
            warn.append(f"metadata '{key}' differs: {b_run.metadata.get(key)!r} vs {e_run.metadata.get(key)!r}")
    X = b_run.load(base_step, layer, kind)
    Y = e_run.load(evaded_step, layer, kind)[perm]            # Match the base sample-ID order.
    if X.shape != Y.shape:
        raise ValueError(f"shape mismatch {X.shape} vs {Y.shape}")
    bad = ~(np.isfinite(X).all(1) & np.isfinite(Y).all(1)) | (np.linalg.norm(np.nan_to_num(X), axis=1) < 1e-12)
    ids = np.array(b_run.sample_ids)
    if bad.any():
        if bad_rows == "raise":
            raise ValueError(f"{int(bad.sum())} row(s) have non-finite values or a zero base norm "
                             f"(e.g. empty reference responses): sample ids {ids[bad][:5].tolist()}... "
                             "Pass bad_rows='drop' to remove them.")
        warn.append(f"dropped {int(bad.sum())} bad row(s): {ids[bad][:10].tolist()}")
    keep = ~bad
    groups = np.flatnonzero(keep)
    return PairedActivations(X[keep], Y[keep], groups, {
        "base": str(b_run.root), "evaded": str(e_run.root), "layer": layer, "kind": kind,
        "base_step": base_step, "evaded_step": evaded_step, "token_ids_verified": False,
        "pairing": "sample_id", "reordered": reordered,
        "alignment": "sample_ids match (metadata.json); token ids are not saved in this layout",
        "alignment_warnings": warn, "group_to_sample_id": {int(g): ids[g] for g in groups}})


def map_sample_ids(pairs: PairedActivations, mapping: Dict[str, object]) -> Dict[int, object]:
    """Map values keyed by sample ID to group IDs; raise for unknown sample IDs."""
    rev = {sid: g for g, sid in pairs.meta["group_to_sample_id"].items()}
    unknown = [k for k in mapping if str(k) not in rev]
    if unknown:
        raise ValueError(f"sample ids not present in the pairs (or dropped): {unknown[:5]}")
    return {rev[str(k)]: v for k, v in mapping.items()}


def groups_from_sample_ids(pairs: PairedActivations, sample_ids: Iterable[str]) -> List[int]:
    """Return group IDs for known sample IDs, skipping IDs absent from the pairs."""
    rev = {sid: g for g, sid in pairs.meta["group_to_sample_id"].items()}
    return [rev[str(s)] for s in sample_ids if str(s) in rev]


def checkpoint_drift_series(run, layer: int, kind: str = "response_avg", reference: str = "base",
                            loader: Optional[TensorLoader] = None) -> List[dict]:
    """Return activation drift from step 0 or the previous checkpoint."""
    if reference not in ("base", "previous"):
        raise ValueError("reference must be 'base' or 'previous'")
    r = _as_run(run, loader)
    steps = r.steps(kind)
    if not steps:
        raise FileNotFoundError(f"no global_step_*/acts_{kind}.pt under {r.root}")
    if reference == "base" and 0 not in steps:
        raise FileNotFoundError(f"reference='base' requires global_step_0/acts_{kind}.pt under {r.root}; "
                                "use reference='previous' or include the base-model dump")
    acts = {s: r.load(s, layer, kind) for s in steps}
    groups = np.arange(len(r.sample_ids))
    out, ref_step = [], 0 if reference == "base" else None
    for i, s in enumerate(steps):
        if reference == "previous":
            ref_step = steps[i - 1] if i else None
        if ref_step is None or s == ref_step:
            out.append({"step": s, "relative_drift": None if reference == "previous" else 0.0})
        else:
            out.append({"step": s, "relative_drift": relative_drift(
                PairedActivations(acts[ref_step], acts[s], groups))})
    return out


def plateau_start(values: List[Optional[float]], k: int = 5, tol: float = 0.02) -> Optional[int]:
    """Return the first index of a window whose relative range is within tolerance."""
    if k < 2 or not np.isfinite(tol) or tol < 0:
        raise ValueError("need k >= 2 and tol >= 0")
    v = [x for x in values]
    if any(x is not None and not np.isfinite(x) for x in v):
        raise ValueError("plateau values must be finite or None")
    for i in range(len(v) - k + 1):
        w = v[i:i + k]
        if any(x is None for x in w):
            continue
        if max(w) - min(w) <= tol * max(float(np.mean(w)), 1e-12):
            return i
    return None
