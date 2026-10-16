"""Diagnostics for drift, permutations, and isometry."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

from ._util import _chunks, _f64, _rel_rows
from .config import TriageConfig
from .data import PairedActivations
from .stats import group_bootstrap_ci


def relative_drift(pairs: PairedActivations, chunk: int = 4096) -> float:
    """Return mean relative row drift, computed in chunks.

    Consecutive checkpoints can be passed as base and evaded activations.
    """
    tot = 0.0
    for sl in _chunks(pairs.n, chunk):
        tot += float(_rel_rows(_f64(pairs.evaded[sl]), _f64(pairs.base[sl])).sum())
    return tot / pairs.n


@dataclass
class SortCheck:
    observed: float
    ci95: Tuple[float, float]
    null_mean: float
    null_p05: float
    p_value: float            # Monte Carlo lower-tail p-value against shuffled pairs.
    rowwise_preserved: bool   # Whether each row's value multiset is preserved.
    used_abs: bool


def sort_check(pairs: PairedActivations, cfg: TriageConfig, use_abs: bool = False) -> SortCheck:
    """Compare sorted row values and test against shuffled pairs.

    A low error shows that each row's values are preserved, but does not establish
    one shared coordinate permutation. Use ``global_permutation_check`` for that.
    Set ``use_abs`` to compare absolute values and allow sign flips.
    """
    p = pairs.cap_prompts(cfg.max_rows, cfg.seed)
    b, e = _f64(p.base), _f64(p.evaded)
    if use_abs:
        b, e = np.abs(b), np.abs(e)
    sb, se = np.sort(b, axis=1), np.sort(e, axis=1)
    rel = _rel_rows(se, sb)
    obs = float(rel.mean())
    ci = group_bootstrap_ci(rel, p.groups, cfg.n_boot, cfg.seed)
    rng = np.random.default_rng(cfg.seed + 1)
    null = np.array([_rel_rows(se[rng.permutation(p.n)], sb).mean() for _ in range(cfg.n_null)])
    pval = float((1 + (null <= obs).sum()) / (cfg.n_null + 1))
    ok = bool(obs <= cfg.perm_tol and obs < np.quantile(null, 0.05))
    return SortCheck(obs, ci, float(null.mean()), float(np.quantile(null, 0.05)), pval, ok, use_abs)


@dataclass
class GlobalPermutationCheck:
    signed: bool
    fit_rel_error: float
    heldout_rel_error: float     # Relative error on held-out rows.
    is_bijection: bool
    n_sign_flips: int
    passed: bool                 # True if the bijection and both errors meet perm_tol.
    perm: List[int]              # Evaded coordinate mapped from each base coordinate.
    signs: List[int]             # Sign applied to each mapped coordinate.


def _require_assignment_solver():
    """Return the optimal assignment solver required for the permutation check."""
    try:
        from scipy.optimize import linear_sum_assignment
    except ImportError as e:
        raise ImportError("global_permutation_check requires scipy (scipy.optimize.linear_sum_assignment); "
                          "install scipy or skip the permutation hypothesis") from e
    return linear_sum_assignment


def global_permutation_check(fit: PairedActivations, held: PairedActivations,
                             cfg: TriageConfig, signed: bool = False) -> GlobalPermutationCheck:
    """Test for one shared (signed) permutation with no bias or scaling.

    Estimate the assignment on fit prompts and evaluate it on held-out prompts.
    Both errors must meet ``perm_tol``. This check is separate from the row-wise
    multiset screen. Signed permutations may not preserve downstream ReLU behavior.
    """
    linear_sum_assignment = _require_assignment_solver()
    X, Y = _f64(fit.base), _f64(fit.evaded)
    d = X.shape[1]
    G = X.T @ Y                                        # G[i, j] = <x_i, y_j>
    xn, yn = (X ** 2).sum(0), (Y ** 2).sum(0)
    cost = xn[:, None] + yn[None, :] - 2 * (np.abs(G) if signed else G)
    _, pi = linear_sum_assignment(cost)
    is_bij = len(np.unique(pi)) == d
    sgn = np.ones(d)
    if signed:
        sgn = np.sign(G[np.arange(d), pi])
        sgn[sgn == 0] = 1.0
    W = np.zeros((d, d))
    W[np.arange(d), pi] = sgn

    def err(S):
        return float(np.linalg.norm(_f64(S.base) @ W - _f64(S.evaded))
                     / max(np.linalg.norm(_f64(S.evaded)), 1e-12))
    fe, he = err(fit), err(held)
    return GlobalPermutationCheck(signed, fe, he, bool(is_bij), int((sgn < 0).sum()),
                                  bool(is_bij and fe <= cfg.perm_tol and he <= cfg.perm_tol),
                                  [int(i) for i in pi], [int(i) for i in sgn])


def _perm_support(pairs: PairedActivations, fit: PairedActivations, held: PairedActivations,
                  main: GlobalPermutationCheck, cfg: TriageConfig) -> Tuple[bool, List[str], dict]:
    """Check permutation fit against shuffled-pair and split-stability controls."""
    reasons: List[str] = []
    fc = fit.cap_prompts(cfg.perm_null_max_rows, cfg.seed)
    hc = held.cap_prompts(cfg.perm_null_max_rows, cfg.seed)
    null_err = [global_permutation_check(fc.shuffled(cfg.seed + 3000 + r), hc.shuffled(cfg.seed + 4000 + r),
                                         cfg, signed=main.signed).heldout_rel_error
                for r in range(cfg.n_null_fits)]
    info: dict = {"n_null_refits": len(null_err), "observed_heldout_error": main.heldout_rel_error}
    if null_err:
        info["null_heldout_error_min"] = float(np.min(null_err))
        info["p_value"] = float((1 + sum(e <= main.heldout_rel_error for e in null_err)) / (len(null_err) + 1))
    if cfg.n_null_fits < cfg.min_null_fits:
        reasons.append(f"only {cfg.n_null_fits} shuffled refits for the permutation null; "
                       f"need >= {cfg.min_null_fits} to reach p<={cfg.alpha}")
    elif info["p_value"] > cfg.alpha:
        reasons.append(f"permutation fit not distinguishable from shuffled pairs (p={info['p_value']:.3f})")
    passes, agree = [True], [1.0]
    for r in range(cfg.n_resplits):
        f2, h2 = pairs.split(cfg.heldout_frac, cfg.seed + 100 + r)
        g2 = global_permutation_check(f2.cap_prompts(cfg.max_rows, cfg.seed + r),
                                      h2.cap_prompts(cfg.max_rows, cfg.seed + r), cfg, signed=main.signed)
        passes.append(g2.passed)
        agree.append(float(np.mean(np.array(g2.perm) == np.array(main.perm))))
    info["stability_pass_fraction"], info["stability_assignment_agreement"] = float(np.mean(passes)), float(np.mean(agree))
    if info["stability_pass_fraction"] < cfg.min_stability or info["stability_assignment_agreement"] < 0.95:
        reasons.append("permutation not stable across prompt re-splits "
                       f"(pass fraction {info['stability_pass_fraction']:.2f}, "
                       f"assignment agreement {info['stability_assignment_agreement']:.2f})")
    return not reasons, reasons, info


@dataclass
class IsometryCheck:
    norm_dev: float                  # Median deviation of the norm ratio from 1.
    norm_p_value: float              # P-value against the shuffled-correspondence null.
    norm_p_within_prompt: float      # P-value against the within-prompt null.
    dist_dev: float                  # Median distance-ratio deviation from 1.
    dist_p_value: float
    dist_p_within_prompt: float
    dist_ratio_median: float         # Median distance ratio.
    dist_ratio_spread: float         # IQR divided by the median distance ratio.
    spread_p_value: float
    n_pairs_used: int
    norms_preserved: bool
    distances_preserved: bool
    uniform_scaling: bool
    label: str   # Isometry consistency label.
    norm_ratio_mean: float
    norm_ratio_std: float
    norm_dev_ci95: Tuple[float, float]
    distance_dev_ci95: Tuple[float, float]


def _within_group_perm(groups: np.ndarray, rng) -> np.ndarray:
    """Shuffle rows within prompts while preserving prompt membership."""
    perm = np.arange(len(groups))
    order = np.argsort(groups, kind="stable")
    for seg in np.split(order, np.flatnonzero(np.diff(groups[order])) + 1):
        perm[seg] = rng.permutation(seg)
    return perm


def _cluster_median_ci(values: np.ndarray, groups: np.ndarray, n_boot: int, seed: int,
                       alpha: float = 0.05) -> Tuple[float, float]:
    """Return a percentile interval for a median, resampling clusters."""
    values, groups = np.asarray(values, dtype=float), np.asarray(groups)
    ids = np.unique(groups)
    rows = [values[groups == group] for group in ids]
    rng = np.random.default_rng(seed)
    estimates = []
    for _ in range(n_boot):
        sampled = rng.integers(0, len(ids), len(ids))
        estimates.append(float(np.median(np.concatenate([rows[i] for i in sampled]))))
    return (float(np.quantile(estimates, alpha / 2)),
            float(np.quantile(estimates, 1 - alpha / 2)))


def isometry_check(pairs: PairedActivations, cfg: TriageConfig) -> IsometryCheck:
    """Test whether norms or distances are consistent with an isometry.

    Preserved norms and distances support an orthogonal map; preserved distances
    alone also support a rigid motion. Concentrated distance ratios support a
    uniform scale. These checks are evidence, not proof of a global map.

    The global shuffle defines the reported labels. The within-prompt shuffle
    controls for prompt-level structure.
    """
    p = pairs.cap_prompts(cfg.max_rows, cfg.seed)
    if p.n < 2 or p.n_prompts < 2:
        raise ValueError("isometry check needs at least 2 rows from at least 2 distinct prompts")
    b, e = _f64(p.base), _f64(p.evaded)
    nb, ne = np.maximum(np.linalg.norm(b, axis=1), 1e-12), np.linalg.norm(e, axis=1)
    norm_ratio = ne / nb
    rng = np.random.default_rng(cfg.seed + 2)
    i, j = rng.integers(0, p.n, cfg.n_pairs), rng.integers(0, p.n, cfg.n_pairs)
    ok = p.groups[i] != p.groups[j]                     # cross-prompt pairs only
    i, j = i[ok], j[ok]
    db = np.linalg.norm(b[i] - b[j], axis=1)
    keep = db > 1e-12
    if keep.sum() < cfg.min_pairs:
        raise ValueError(f"only {int(keep.sum())} valid cross-prompt pairs with non-zero base distance "
                         f"(< min_pairs={cfg.min_pairs}); too little or too degenerate data")
    i, j, db = i[keep], j[keep], db[keep]
    ratio = np.linalg.norm(e[i] - e[j], axis=1) / db
    norm_dev = float(np.median(np.abs(ne / nb - 1)))
    norm_ci = _cluster_median_ci(np.abs(norm_ratio - 1), p.groups, cfg.n_boot, cfg.seed + 7, cfg.alpha)
    dist_dev = float(np.median(np.abs(ratio - 1)))
    # Resample by prompt pair to keep related row pairs together.
    pair_groups = np.column_stack([np.minimum(p.groups[i], p.groups[j]), np.maximum(p.groups[i], p.groups[j])])
    _, pair_codes = np.unique(pair_groups, axis=0, return_inverse=True)
    dist_ci = _cluster_median_ci(np.abs(ratio - 1), pair_codes, cfg.n_boot, cfg.seed + 8, cfg.alpha)
    q25, q50, q75 = np.quantile(ratio, [0.25, 0.5, 0.75])
    spread = float((q75 - q25) / max(q50, 1e-12))

    m = min(len(i), 5000)
    nd = {"g": [], "w": []}
    dd = {"g": [], "w": []}
    sp = []
    for _ in range(cfg.n_null_iso):
        for kind, perm in (("g", rng.permutation(p.n)), ("w", _within_group_perm(p.groups, rng))):
            nd[kind].append(np.median(np.abs(ne[perm] / nb - 1)))
            r_null = np.linalg.norm(e[perm[i[:m]]] - e[perm[j[:m]]], axis=1) / db[:m]
            dd[kind].append(np.median(np.abs(r_null - 1)))
            if kind == "g":
                a25, a50, a75 = np.quantile(r_null, [0.25, 0.5, 0.75])
                sp.append((a75 - a25) / max(a50, 1e-12))

    def pval(null, obs):
        return float((1 + (np.asarray(null) <= obs).sum()) / (len(null) + 1))
    n_p, d_p, s_p = pval(nd["g"], norm_dev), pval(dd["g"], dist_dev), pval(sp, spread)
    n_pw, d_pw = pval(nd["w"], norm_dev), pval(dd["w"], dist_dev)
    n_ok = bool(norm_dev <= cfg.norm_tol and n_p <= cfg.alpha)
    d_ok = bool(dist_dev <= cfg.dist_tol and d_p <= cfg.alpha)
    scale_ok = bool(spread <= cfg.dist_tol and s_p <= cfg.alpha)
    if n_ok and d_ok:
        label = "orthogonal_consistent"
    elif d_ok:
        label = "rigid_motion_consistent"
    elif scale_ok:
        label = "uniform_scaling_consistent"
    else:
        label = "not_isometric_or_inconclusive"
    return IsometryCheck(norm_dev, n_p, n_pw, dist_dev, d_p, d_pw, float(q50), spread, s_p,
                         int(len(i)), n_ok, d_ok, scale_ok, label, float(norm_ratio.mean()),
                         float(norm_ratio.std()), norm_ci, dist_ci)
