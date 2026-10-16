"""Load activation files and verify paired inputs.

The optional file convention is one file per run, step, and layer, containing
  acts (N, T, d)   mask (N, T) bool   input_ids (N, T)   [prompt_ids (N,) optional]
Construct ``PairedActivations`` directly for other layouts.
"""
from __future__ import annotations

import numpy as np

from .data import PairedActivations


def _tensor_to_numpy(t) -> np.ndarray:
    """Convert a torch tensor to NumPy, converting bfloat16 values to float32."""
    t = t.detach().cpu()
    return t.float().numpy() if t.is_floating_point() else t.numpy()


def load_activation_file(path: str) -> dict:
    path = str(path)
    suffix = path.lower()
    if suffix.endswith(".npz"):
        with np.load(path, allow_pickle=False) as z:
            return {k: z[k] for k in z.files}
    if suffix.endswith(".pt"):
        import torch  # Import torch only when loading a .pt file.
        o = torch.load(path, map_location="cpu", weights_only=True)
        if hasattr(o, "is_floating_point"):               # Handle a bare tensor.
            return {"tensor": _tensor_to_numpy(o)}
        return {k: (_tensor_to_numpy(v) if hasattr(v, "is_floating_point") else v) for k, v in o.items()}
    if suffix.endswith(".safetensors"):
        from safetensors.numpy import load_file  # Import safetensors only when needed.
        return load_file(path)
    raise ValueError(f"unsupported extension: {path}")


def load_pairs(base_path: str, evaded_path: str, require_token_ids: bool = True) -> PairedActivations:
    """Load and validate paired activations from two files.

    Token IDs are compared at valid positions when present. Set
    ``require_token_ids`` to false to allow files without token IDs.
    """
    a, b = load_activation_file(base_path), load_activation_file(evaded_path)
    for k in ("acts", "mask"):
        if k not in a or k not in b:
            raise ValueError(f"both files must contain '{k}'")
    if a["acts"].shape != b["acts"].shape:
        raise ValueError(f"activation shapes differ: {a['acts'].shape} vs {b['acts'].shape}")
    raw_mask = np.asarray(a["mask"])
    if raw_mask.dtype.kind not in "biu" or not np.isin(raw_mask, (0, 1)).all():
        raise ValueError("mask must contain only boolean/0/1 values")
    mask = raw_mask.astype(bool)
    for label, obj in (("base", a), ("evaded", b)):
        other_mask = np.asarray(obj["mask"])
        if other_mask.shape != mask.shape:
            raise ValueError(f"{label} mask shape {np.asarray(obj['mask']).shape} does not match activations")
        if other_mask.dtype.kind not in "biu" or not np.isin(other_mask, (0, 1)).all():
            raise ValueError(f"{label} mask must contain only boolean/0/1 values")
        if "input_ids" in obj and np.asarray(obj["input_ids"]).shape != mask.shape:
            raise ValueError(f"{label} input_ids shape does not match its mask")
    if not np.array_equal(mask, np.asarray(b["mask"]).astype(bool)):
        raise ValueError("base/evaded masks differ")
    verified = False
    if "input_ids" in a and "input_ids" in b:
        if not np.array_equal(np.asarray(a["input_ids"])[mask], np.asarray(b["input_ids"])[mask]):
            raise ValueError("base/evaded input token ids differ at valid positions: "
                             "the same tokens were NOT fed to both checkpoints")
        verified = True
    elif require_token_ids:
        raise ValueError("'input_ids' missing: cannot verify both checkpoints saw the same tokens "
                         "(masks alone do not establish this). Save input_ids, or pass require_token_ids=False.")
    ids_a, ids_b = a.get("prompt_ids"), b.get("prompt_ids")
    if (ids_a is None) != (ids_b is None):
        raise ValueError("prompt_ids present in only one file")
    if ids_a is not None:
        ids_a, ids_b = np.asarray(ids_a), np.asarray(ids_b)
        if ids_a.shape != (mask.shape[0],) or ids_b.shape != ids_a.shape:
            raise ValueError("prompt_ids must have shape (n_prompts,) in both files")
        if len(np.unique(ids_a)) != len(ids_a) or len(np.unique(ids_b)) != len(ids_b):
            raise ValueError("prompt_ids must be unique within each file")
        if not np.array_equal(ids_a, ids_b):
            raise ValueError("prompt_ids differ between base and evaded files (ordering mismatch?)")
    return PairedActivations.from_padded(a["acts"], b["acts"], mask, ids_a,
                                         {"base": base_path, "evaded": evaded_path,
                                          "token_ids_verified": verified})
