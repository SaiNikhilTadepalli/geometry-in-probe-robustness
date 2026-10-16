"""Fit candidate maps and evaluate their held-out performance."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from ._util import _f64
from .config import TriageConfig
from .data import PairedActivations
from .stats import effective_rank


LADDER = ["translation", "orthogonal", "rigid", "affine"]   # Candidate map families.


CONTAINS = {"translation": set(), "orthogonal": set(),
            "rigid": {"translation", "orthogonal"},
            "affine": {"translation", "orthogonal", "rigid"}}


def minimal_adequate(adequate: List[str]) -> List[str]:
    """Return the minimal adequate models in the containment order."""
    return [k for k in LADDER if k in adequate and not (CONTAINS[k] & set(adequate))]


def candidate_label(minimal: List[str]) -> str:
    return minimal[0] if len(minimal) == 1 else "ambiguous:" + "|".join(sorted(minimal))


def fit_conditioning(X: np.ndarray) -> Dict[str, float]:
    """Return the numerical rank and condition number of centered fit data."""
    Xc = _f64(X) - _f64(X).mean(0)
    ev = np.linalg.eigvalsh(Xc.T @ Xc)[::-1]
    tol = ev[0] * max(Xc.shape) * np.finfo(np.float64).eps
    r = int((ev > tol).sum())
    return {"d": int(Xc.shape[1]), "numerical_rank": r,
            "covariance_condition_number": float(ev[0] / ev[r - 1]) if r > 0 else float("inf")}


@dataclass
class LinearMap:
    kind: str
    W: Optional[np.ndarray] = None
    b: Optional[np.ndarray] = None

    def apply(self, X: np.ndarray) -> np.ndarray:
        out = _f64(X)
        if self.W is not None:
            out = out @ self.W
        if self.b is not None:
            out = out + self.b
        return out


def _ridge_solve(G: np.ndarray, XtY: np.ndarray, ridge: float, Xc=None, Yc=None) -> np.ndarray:
    """Solve the ridge system, falling back to least squares when needed."""
    try:
        if ridge > 0:
            return np.linalg.solve(G + ridge * np.trace(G) / G.shape[0] * np.eye(G.shape[0]), XtY)
    except np.linalg.LinAlgError:
        pass
    if Xc is None:
        raise np.linalg.LinAlgError("singular system and no data supplied for the lstsq fallback")
    return np.linalg.lstsq(Xc, Yc, rcond=None)[0]


def _procrustes(Xc: np.ndarray, Yc: np.ndarray) -> np.ndarray:
    """Return the orthogonal map minimizing ``||Yc - Xc R||_F``."""
    U, _, Vt = np.linalg.svd(Xc.T @ Yc)
    return U @ Vt


def fit_map(kind: str, X: np.ndarray, Y: np.ndarray, ridge: float = 1e-3) -> LinearMap:
    """Fit the requested map family from X to Y."""
    if ridge < 0:
        raise ValueError("ridge must be >= 0")
    X, Y = _f64(X), _f64(Y)
    mx, my = X.mean(0), Y.mean(0)
    if kind == "identity":
        return LinearMap(kind)
    if kind == "translation":
        return LinearMap(kind, None, my - mx)
    if kind in ("orthogonal", "rigid"):
        Xc, Yc = (X - mx, Y - my) if kind == "rigid" else (X, Y)
        R = _procrustes(Xc, Yc)                        # Orthogonal Procrustes allows reflections.
        return LinearMap(kind, R, (my - mx @ R) if kind == "rigid" else None)
    if kind == "affine":
        Xc, Yc = X - mx, Y - my
        G = Xc.T @ Xc
        if float(np.trace(G)) <= 1e-20 * max(1.0, float((X ** 2).sum())):
            raise ValueError("degenerate fit data: zero variance across rows, affine fit is undefined")
        A = _ridge_solve(G, Xc.T @ Yc, ridge, Xc, Yc)
        return LinearMap(kind, A, my - mx @ A)
    raise ValueError(f"unknown kind {kind!r}")


def evaluate_map(m: LinearMap, X: np.ndarray, Y: np.ndarray) -> Dict[str, float]:
    """Return held-out R-squared and the fraction of drift removed."""
    X, Y = _f64(X), _f64(Y)
    sse = float(((Y - m.apply(X)) ** 2).sum())
    tss = float(((Y - Y.mean(0)) ** 2).sum())
    sse_id = float(((Y - X) ** 2).sum())
    return {"r2": 1 - sse / max(tss, 1e-24), "drift_explained": 1 - sse / max(sse_id, 1e-24)}


def evaluate_map_with_ci(m: LinearMap, X: np.ndarray, Y: np.ndarray, groups: np.ndarray,
                         n_boot: int = 200, seed: int = 0, alpha: float = 0.05) -> Dict[str, object]:
    """Evaluate a fixed map and bootstrap held-out metrics by prompt."""
    X, Y, groups = _f64(X), _f64(Y), np.asarray(groups)
    P = m.apply(X)
    _, codes = np.unique(groups, return_inverse=True)
    G = int(codes.max()) + 1
    n_g = np.bincount(codes, minlength=G).astype(float)
    sse_g = np.bincount(codes, weights=((Y - P) ** 2).sum(1), minlength=G)
    sse_id_g = np.bincount(codes, weights=((Y - X) ** 2).sum(1), minlength=G)
    ssq_g = np.bincount(codes, weights=(Y ** 2).sum(1), minlength=G)
    order = np.argsort(codes, kind="stable")
    starts = np.concatenate([[0], np.cumsum(n_g)[:-1]]).astype(int)
    sum_g = np.add.reduceat(Y[order], starts, axis=0)                 # Per-prompt sums.

    def stats(w):                                                      # Prompt weights, shape (B, G).
        n, sse, sse_id, ssq = w @ n_g, w @ sse_g, w @ sse_id_g, w @ ssq_g
        tss = ssq - ((w @ sum_g) ** 2).sum(1) / n
        return 1 - sse / np.maximum(tss, 1e-24), 1 - sse / np.maximum(sse_id, 1e-24)
    r2, de = (float(v[0]) for v in stats(np.ones((1, G))))
    rng = np.random.default_rng(seed)
    w = np.zeros((n_boot, G))
    np.add.at(w, (np.repeat(np.arange(n_boot), G), rng.integers(0, G, n_boot * G)), 1.0)
    r2_b, de_b = stats(w)
    q = (alpha / 2, 1 - alpha / 2)
    return {"r2": r2, "drift_explained": de,
            "r2_ci95": (float(np.quantile(r2_b, q[0])), float(np.quantile(r2_b, q[1]))),
            "drift_explained_ci95": (float(np.quantile(de_b, q[0])), float(np.quantile(de_b, q[1])))}


def relu_commutation_error(W: np.ndarray, X: np.ndarray) -> float:
    """Return the empirical ReLU commutation error on the supplied activations."""
    X = _f64(X)
    lhs, rhs = np.maximum(X @ W, 0.0), np.maximum(X, 0.0) @ W
    return float(np.linalg.norm(lhs - rhs) / max(np.linalg.norm(lhs), 1e-12))


def permutation_likeness(W: np.ndarray) -> float:
    """Return a score that is 1 for signed permutations and lower for dense rotations."""
    return float((np.abs(W).max(1) / np.maximum(np.linalg.norm(W, axis=1), 1e-12)).mean())


def per_prompt_errors(maps: Dict[str, "LinearMap"], held: PairedActivations) -> Dict[str, Dict[int, float]]:
    """Return held-out relative reconstruction error for each prompt."""
    Xh, Yh = _f64(held.base), _f64(held.evaded)
    ids, codes = np.unique(held.groups, return_inverse=True)
    denom, counts = np.maximum(np.linalg.norm(Yh, axis=1), 1e-12), np.bincount(codes)
    return {kind: {int(g): float(v) for g, v in zip(
        ids, np.bincount(codes, weights=np.linalg.norm(m.apply(Xh) - Yh, axis=1) / denom) / counts)}
        for kind, m in maps.items()}


def _score_ladder(fit: PairedActivations, held: PairedActivations, cfg: TriageConfig,
                  rank_kinds: Tuple[str, ...] = (), extras: bool = False,
                  maps_out: Optional[Dict[str, "LinearMap"]] = None) -> Dict[str, dict]:
    Xf, Yf, Xh, Yh = _f64(fit.base), _f64(fit.evaded), _f64(held.base), _f64(held.evaded)
    eye = np.eye(fit.d) if (rank_kinds or extras) else None
    def score(m):
        if extras and cfg.n_boot > 0:       # Add bootstrap intervals for the main split.
            return evaluate_map_with_ci(m, Xh, Yh, held.groups, cfg.n_boot, cfg.seed, cfg.alpha)
        return evaluate_map(m, Xh, Yh)
    out = {"identity": score(LinearMap("identity"))}
    for kind in LADDER:
        m = fit_map(kind, Xf, Yf, cfg.ridge)
        if maps_out is not None:
            maps_out[kind] = m
        row = score(m)
        if m.W is not None and (extras or kind in rank_kinds):
            row.update(effective_rank(m.W - eye, cfg.rank_energy))
        if extras:
            if kind in ("orthogonal", "rigid"):
                row["relu_commutation_error"] = relu_commutation_error(m.W, Xh)
                row["relu_commutes_within_tolerance"] = bool(
                    row["relu_commutation_error"] <= cfg.comm_tol)
                row["permutation_likeness"] = permutation_likeness(m.W)
            if m.b is not None:
                row["bias_norm_rel"] = float(np.linalg.norm(m.b) / max(np.linalg.norm(Yh.mean(0)), 1e-12))
        out[kind] = row
    return out


def _candidate(ladder: Dict[str, dict], cfg: TriageConfig):
    """Apply the quality gates and return minimal adequate models."""
    de = {k: ladder[k]["drift_explained"] for k in LADDER}
    best_kind = max(de, key=de.get)
    best, best_r2 = de[best_kind], ladder[best_kind]["r2"]
    if best < cfg.min_drift_explained:
        return None, best_kind, best, best_r2
    # Each adequate model must pass both quality gates.
    adequate = [k for k in LADDER if de[k] >= best - cfg.adequacy_margin
                and de[k] >= cfg.min_drift_explained and ladder[k]["r2"] >= cfg.min_r2]
    if not adequate:
        return None, best_kind, best, best_r2
    return minimal_adequate(adequate), best_kind, best, best_r2


def fit_rotation_plus_lowrank(X: np.ndarray, Y: np.ndarray, ks, ridge: float = 1e-3,
                              refit_rotation: bool = True) -> Dict[int, LinearMap]:
    """Fit maps of the form ``y = x (R + B_k) + b`` for each rank in ``ks``.

    ``R`` is orthogonal and ``B_k`` has rank at most k. The fitting procedure is
    heuristic: it fits a rotation, reduces the residual rank, then optionally
    refits the rotation.
    """
    if ridge < 0:
        raise ValueError("ridge must be >= 0")
    X, Y = _f64(X), _f64(Y)
    d = X.shape[1]
    ks = sorted({int(k) for k in ks})
    if any(k < 1 or k > d for k in ks):
        raise ValueError(f"each k must be in [1, d={d}]")
    mx, my = X.mean(0), Y.mean(0)
    Xc, Yc = X - mx, Y - my
    G = Xc.T @ Xc
    if float(np.trace(G)) <= 1e-20 * max(1.0, float((X ** 2).sum())):
        raise ValueError("degenerate fit data: zero variance across rows")
    R0 = _procrustes(Xc, Yc)
    B = _ridge_solve(G, Xc.T @ (Yc - Xc @ R0), ridge, Xc, Yc - Xc @ R0)
    _, evecs = np.linalg.eigh(B.T @ G @ B)              # Equivalent to (Xc B).T @ (Xc B).
    Q = evecs[:, ::-1]                                  # Sort eigenvectors by descending value.
    out: Dict[int, LinearMap] = {}
    for k in ks:
        Bk = B @ Q[:, :k] @ Q[:, :k].T
        R = _procrustes(Xc, Yc - Xc @ Bk) if refit_rotation else R0
        W = R + Bk
        out[k] = LinearMap(f"rotation+lowrank{k}", W, my - mx @ W)
    return out


def lowrank_sweep(fit: PairedActivations, held: PairedActivations, cfg: TriageConfig,
                  ladder: Dict[str, dict]) -> dict:
    """Evaluate held-out drift as the non-rotational rank increases.

    Rank 0 is the rigid fit. The reference is the best sweep or affine result.
    ``k_at_plateau`` is the smallest rank that reaches the configured fraction
    of the gain over the rigid fit, or 0 if no correction is needed.
    """
    ks = [k for k in cfg.lowrank_ks if 1 <= k < fit.d]
    if not ks:
        return {}
    maps = fit_rotation_plus_lowrank(fit.base, fit.evaded, ks, cfg.ridge)
    Xh, Yh = _f64(held.base), _f64(held.evaded)
    rows = {0: {key: ladder["rigid"][key] for key in ("r2", "drift_explained", "drift_explained_ci95")
                if key in ladder["rigid"]}}
    for k, m in maps.items():
        rows[k] = (evaluate_map_with_ci(m, Xh, Yh, held.groups, cfg.n_boot, cfg.seed, cfg.alpha)
                   if cfg.n_boot > 0 else evaluate_map(m, Xh, Yh))
    ref = max([r["drift_explained"] for r in rows.values()] + [ladder["affine"]["drift_explained"]])
    de0 = rows[0]["drift_explained"]
    gain = ref - de0
    gain_by_k = {k: float((rows[k]["drift_explained"] - de0) / gain) if gain > 1e-12 else 1.0 for k in rows}
    if gain <= cfg.adequacy_margin:
        plateau = 0
    else:
        plateau = next((k for k in sorted(rows) if gain_by_k[k] >= cfg.lowrank_gain_fraction), None)
    return {"rows": rows, "reference_drift_explained": float(ref), "gain_fraction_by_k": gain_by_k,
            "k_at_plateau": plateau,
            "note": "k = rank of the correction beyond a rotation; heuristic fit (rotation, reduced-rank "
                    "regression of the residual, rotation refit), not a joint optimum"}
