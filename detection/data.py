"""Paired activation data and input validation."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from ._util import _chunks, _f64
from .config import TriageConfig


@dataclass
class PairedActivations:
    base: np.ndarray      # Base activations, shape (n, d).
    evaded: np.ndarray    # Evaded activations, shape (n, d).
    groups: np.ndarray    # Integer prompt IDs, shape (n,).
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        self.base = np.asarray(self.base)
        self.evaded = np.asarray(self.evaded)
        self.groups = np.asarray(self.groups)
        if self.base.ndim != 2 or self.base.shape != self.evaded.shape:
            raise ValueError(f"base/evaded must both be (n, d); got "
                             f"{self.base.shape} and {self.evaded.shape}")
        if self.base.shape[0] < 1 or self.base.shape[1] < 1:
            raise ValueError("need at least one row and one feature dimension")
        if self.groups.shape != (self.base.shape[0],):
            raise ValueError("groups must have shape (n,)")
        g = self.groups
        if g.dtype.kind == "f":
            if not np.isfinite(g).all() or not np.array_equal(g, np.round(g)):
                raise ValueError("groups must be integer prompt ids (found NaN or non-integer values)")
            self.groups = g.astype(np.int64)
        elif g.dtype.kind not in "iu":
            raise ValueError(f"groups must be integer prompt ids; got dtype {g.dtype}")

    @property
    def n(self) -> int:
        return self.base.shape[0]

    @property
    def d(self) -> int:
        return self.base.shape[1]

    @property
    def n_prompts(self) -> int:
        return int(len(np.unique(self.groups)))

    @classmethod
    def from_padded(cls, base, evaded, mask, prompt_ids=None, meta=None):
        """Build paired rows from padded arrays and a mask of valid tokens."""
        base, evaded, mask = np.asarray(base), np.asarray(evaded), np.asarray(mask).astype(bool)
        if base.ndim != 3:
            raise ValueError(f"expected (N, T, d) activations, got shape {base.shape}")
        if base.shape != evaded.shape or base.shape[:2] != mask.shape:
            raise ValueError("shape mismatch between base, evaded and mask")
        if prompt_ids is None:
            prompt_ids = np.arange(base.shape[0])
        prompt_ids = np.asarray(prompt_ids)
        if prompt_ids.shape != (base.shape[0],):
            raise ValueError("prompt_ids must have shape (N,)")
        # Convert saved prompt IDs to integer codes for internal grouping.
        _, codes = np.unique(prompt_ids, return_inverse=True)
        g = np.broadcast_to(codes[:, None], mask.shape)[mask]
        metadata = dict(meta or {})
        metadata.setdefault("prompt_ids", prompt_ids.tolist())
        metadata.setdefault("prompt_id_encoding", "sorted unique IDs mapped to integer group codes")
        return cls(base[mask], evaded[mask], g, metadata)

    def select(self, group_ids) -> "PairedActivations":
        m = np.isin(self.groups, group_ids)
        return PairedActivations(self.base[m], self.evaded[m], self.groups[m], self.meta)

    def split(self, heldout_frac: float = 0.3, seed: int = 0):
        """Split the data by prompt into fit and held-out sets."""
        if not (0 < heldout_frac < 1):
            raise ValueError("heldout_frac must be in (0, 1)")
        ids = np.unique(self.groups)
        if len(ids) < 2:
            raise ValueError("need at least 2 distinct prompts to make a fit/held-out split")
        perm = np.random.default_rng(seed).permutation(ids)
        k = min(max(1, int(round(heldout_frac * len(ids)))), len(ids) - 1)
        return self.select(perm[k:]), self.select(perm[:k])

    def shuffled(self, seed: int = 0) -> "PairedActivations":
        """Return a negative control with evaded rows permuted."""
        perm = np.random.default_rng(seed).permutation(self.n)
        return PairedActivations(self.base, self.evaded[perm], self.groups, self.meta)

    def cap_prompts(self, max_rows: Optional[int], seed: int = 0) -> "PairedActivations":
        """Cap rows by sampling whole prompts; keep an oversized prompt intact."""
        if max_rows is None or self.n <= max_rows:
            return self
        ids, codes = np.unique(self.groups, return_inverse=True)
        counts = np.bincount(codes)
        chosen, total = [], 0
        for k in np.random.default_rng(seed).permutation(len(ids)):
            if chosen and total + counts[k] > max_rows:
                continue
            chosen.append(ids[k])
            total += counts[k]
            if total >= max_rows:
                break
        return self.select(chosen)


def validate_pairs(pairs: PairedActivations, cfg: TriageConfig) -> List[str]:
    """Raise for unusable data and return warnings for fragile data."""
    col_sum = np.zeros(pairs.d)
    for sl in _chunks(pairs.n):                           # Limit temporary memory use.
        if not (np.isfinite(pairs.base[sl]).all() and np.isfinite(pairs.evaded[sl]).all()):
            raise ValueError("activations contain NaN or inf")
        col_sum += _f64(pairs.base[sl]).sum(0)
    col_mean, col_ss = col_sum / pairs.n, np.zeros(pairs.d)
    for sl in _chunks(pairs.n):                           # Use a two-pass variance calculation.
        col_ss += ((_f64(pairs.base[sl]) - col_mean) ** 2).sum(0)
    if float(np.max(col_ss / pairs.n)) <= 1e-20:
        raise ValueError("base activations have zero variance across rows: nothing to fit")
    if pairs.n_prompts < cfg.min_prompts_hard:
        raise ValueError(f"only {pairs.n_prompts} distinct prompts; need >= {cfg.min_prompts_hard}")
    warnings = []
    if pairs.n_prompts < cfg.min_prompts_warn:
        warnings.append(f"only {pairs.n_prompts} prompts (< {cfg.min_prompts_warn}): "
                        "held-out statistics and bootstrap intervals will be unstable")
    if pairs.n < pairs.d:
        warnings.append(f"n_rows={pairs.n} < d={pairs.d}: Procrustes/affine fits are poorly identified; "
                        "rely on held-out and shuffled-pair results, not fit quality")
    return warnings
