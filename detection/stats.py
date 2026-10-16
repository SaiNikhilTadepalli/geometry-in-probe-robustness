"""Statistical helpers for bootstrap intervals, ranks, AUROC, and McNemar tests."""
from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np

from ._util import _f64


def group_bootstrap_ci(values: np.ndarray, groups: np.ndarray, n_boot: int,
                       seed: int = 0, alpha: float = 0.05) -> Tuple[float, float]:
    """Return a confidence interval for the mean, resampling prompts."""
    values, groups = np.asarray(values, dtype=float), np.asarray(groups)
    if values.size == 0 or values.shape != groups.shape:
        raise ValueError("values and groups must be non-empty and aligned")
    _, codes = np.unique(groups, return_inverse=True)
    k = codes.max() + 1
    sums = np.bincount(codes, weights=values, minlength=k)
    counts = np.bincount(codes, minlength=k).astype(float)
    idx = np.random.default_rng(seed).integers(0, k, size=(n_boot, k))
    est = sums[idx].sum(1) / counts[idx].sum(1)
    return float(np.quantile(est, alpha / 2)), float(np.quantile(est, 1 - alpha / 2))


def effective_rank(M: np.ndarray, energy: float = 0.9) -> Dict[str, float]:
    """Summarize the fitted deviation from identity using its singular values.

    When n < d, compare the estimated rank with the shuffled-pair result.
    """
    s = np.linalg.svd(_f64(M), compute_uv=False)
    e = s ** 2
    if e.sum() <= 1e-24:
        return {"rank_at_energy": 0, "stable_rank": 0.0, "top_singular": 0.0}
    cum = np.cumsum(e) / e.sum()
    return {"rank_at_energy": int(np.searchsorted(cum, energy) + 1),
            "stable_rank": float(e.sum() / e.max()), "top_singular": float(s[0])}


def _rankdata(a: np.ndarray) -> np.ndarray:
    _, inv, counts = np.unique(a, return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - (counts - 1) / 2.0)[inv]


def auroc(scores: np.ndarray, y: np.ndarray) -> float:
    pos, neg = y == 1, y == 0
    npos, nneg = int(pos.sum()), int(neg.sum())
    if npos == 0 or nneg == 0:
        return float("nan")
    r = _rankdata(scores)
    return float((r[pos].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def paired_auroc_diff_ci(scores_a: np.ndarray, scores_b: np.ndarray, y: np.ndarray,
                         n_boot: int = 1000, seed: int = 0,
                         alpha: float = 0.05) -> Dict[str, object]:
    """Return a paired, stratified bootstrap interval for AUROC(a) - AUROC(b)."""
    scores_a, scores_b, y = np.asarray(scores_a), np.asarray(scores_b), np.asarray(y)
    if scores_a.ndim != 1 or scores_a.shape != scores_b.shape or scores_a.shape != y.shape:
        raise ValueError("scores_a, scores_b, and y must be aligned one-dimensional arrays")
    if not np.isin(y, [0, 1]).all():
        raise ValueError("y must contain only binary labels 0/1")
    if not np.isfinite(scores_a).all() or not np.isfinite(scores_b).all():
        raise ValueError("scores must contain only finite values")
    if n_boot < 0:
        raise ValueError("n_boot must be nonnegative")
    if not np.isfinite(alpha) or not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")

    classes = [np.flatnonzero(y == c) for c in (0, 1)]
    if any(len(c) == 0 for c in classes):
        return {"difference": None, "ci95": None}
    difference = auroc(scores_a, y) - auroc(scores_b, y)
    if n_boot == 0:
        return {"difference": difference, "ci95": None}

    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(c, len(c), replace=True) for c in classes])
        values.append(auroc(scores_a[idx], y[idx]) - auroc(scores_b[idx], y[idx]))
    q = (alpha / 2, 1 - alpha / 2)
    return {"difference": float(difference),
            "ci95": [float(x) for x in np.quantile(values, q)]}


def mcnemar_exact(detected_a: np.ndarray, detected_b: np.ndarray) -> Dict[str, float]:
    """Run an exact McNemar test on paired prompt detections.

    Prompts may be dependent because one global map acts on all of them.
    """
    b = int(((detected_a == 1) & (detected_b == 0)).sum())
    c = int(((detected_a == 0) & (detected_b == 1)).sum())
    n, k = b + c, min(b, c)
    if n == 0:
        return {"only_a": b, "only_b": c, "p_value": 1.0}
    return {"only_a": b, "only_b": c,
            "p_value": float(min(1.0, 2 * sum(math.comb(n, t) for t in range(k + 1)) / 2 ** n))}


def paired_tpr_diff_ci(detected_a, detected_b, n_boot=1000, seed=0, alpha=0.05):
    """Return a prompt-level bootstrap interval for the paired TPR difference."""
    d = np.asarray(detected_a, float) - np.asarray(detected_b, float)
    if d.size == 0:
        return float("nan"), (float("nan"), float("nan"))
    est = d[np.random.default_rng(seed).integers(0, len(d), size=(n_boot, len(d)))].mean(1)
    return float(d.mean()), (float(np.quantile(est, alpha / 2)), float(np.quantile(est, 1 - alpha / 2)))
