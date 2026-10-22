"""Collect diagnostics and determine the transformation verdict."""
from __future__ import annotations

import platform
from dataclasses import asdict, dataclass, fields
from typing import Dict, List, Optional

import numpy as np

from .config import TriageConfig
from .data import PairedActivations, validate_pairs
from .diagnostics import (GlobalPermutationCheck, IsometryCheck, SortCheck, _perm_support,
                          global_permutation_check, isometry_check, relative_drift, sort_check)
from .models import (LADDER, LinearMap, _candidate, _score_ladder, candidate_label, fit_conditioning,
                     lowrank_sweep, per_prompt_errors)
from .probes import ProbeEval, _probe_recovery


@dataclass
class TriageReport:
    n_rows: int
    d: int
    n_prompts: int
    relative_drift: float
    ridge: float
    conditioning: dict
    sort: Optional[SortCheck]
    sort_abs: Optional[SortCheck]
    global_perm: Optional[GlobalPermutationCheck]
    perm_support: Optional[dict]
    isometry: Optional[IsometryCheck]
    ladder: Dict[str, dict]
    lowrank: dict
    maps: dict            # Training-split maps; excluded from JSON.
    per_prompt: dict      # Held-out relative error by prompt and model.
    null: dict
    stability: dict
    probe: Optional[dict]
    candidate: Optional[str]     # Best-fitting candidate, even if unsupported.
    supported: bool
    verdict: str
    evidence: List[str]
    warnings: List[str]
    inputs: dict          # Input provenance and alignment details.
    software: dict
    config: dict          # Configuration used for the analysis.

    def to_dict(self) -> dict:
        d = {f.name: getattr(self, f.name) for f in fields(self) if f.name != "maps"}
        return _json_clean(d)

    def save_matrices(self, path):
        """Save training-split maps and permutation vectors as a compressed NPZ file."""
        arrays = {}
        for kind, m in self.maps.items():
            if m.W is not None:
                arrays[f"{kind}_W"] = np.asarray(m.W, dtype=np.float32)
            if m.b is not None:
                arrays[f"{kind}_b"] = np.asarray(m.b, dtype=np.float32)
        if self.global_perm is not None:
            p = np.asarray(self.global_perm.perm)
            arrays["permutation_vector"], arrays["inverse_permutation_vector"] = p, np.argsort(p)
            arrays["permutation_signs"] = np.asarray(self.global_perm.signs, dtype=np.int8)
        if not arrays:
            return None                                   # No maps were fitted.
        np.savez_compressed(path, **arrays)
        return path

    def summary(self) -> str:
        L = [f"rows={self.n_rows} prompts={self.n_prompts} d={self.d} "
             f"relative_drift={self.relative_drift:.4f} ridge={self.ridge}"]
        if self.conditioning:
            L.append(f"fit covariance: rank {self.conditioning['numerical_rank']}/{self.conditioning['d']}, "
                     f"condition number {self.conditioning['covariance_condition_number']:.2e}")
        if self.sort:
            L.append(f"rowwise multiset screen (descriptive only): plain={self.sort.rowwise_preserved} "
                     f"(obs={self.sort.observed:.4f}), abs={self.sort_abs.rowwise_preserved}")
        if self.global_perm:
            g = self.global_perm
            L.append(f"global {'signed ' if g.signed else ''}permutation: fit_err={g.fit_rel_error:.4f} "
                     f"heldout_err={g.heldout_rel_error:.4f} passed={g.passed}")
        if self.isometry:
            i = self.isometry
            L.append(f"isometry: {i.label} (norm_dev={i.norm_dev:.4f} p={i.norm_p_value:.3f}/{i.norm_p_within_prompt:.3f}, "
                     f"dist_dev={i.dist_dev:.4f} p={i.dist_p_value:.3f}/{i.dist_p_within_prompt:.3f}; "
                     "p shown as shuffled/within-prompt)")
        for k, v in self.ladder.items():
            ci = v.get("drift_explained_ci95")
            L.append(f"  {k:12s} r2={v['r2']:.4f} drift_explained={v['drift_explained']:.4f}"
                     + (f" [{ci[0]:.3f}, {ci[1]:.3f}]" if ci else "")
                     + (f" rank@energy={v['rank_at_energy']}" if "rank_at_energy" in v else ""))
        if self.lowrank:
            rows = self.lowrank["rows"]
            L.append("  rotation + rank-k correction, held-out drift_explained: "
                     + ", ".join(f"k={k}:{rows[k]['drift_explained']:.3f}" for k in sorted(rows))
                     + f"  (plateau at k={self.lowrank['k_at_plateau']})")
        if self.probe:
            p = self.probe
            # _probe_recovery names these conditions baseline and raw_evaded.
            # Keep summary formatting aligned with the serialized report schema.
            L.append(f"probe: base AUROC={p['baseline']['auroc']:.3f}, "
                     f"evaded={p['raw_evaded']['auroc']:.3f}, "
                     f"probe-based candidate={p['probe_candidate']} "
                     f"({p['n_eval_prompts']} evaluation prompts)")
        L.append(f"VERDICT: {self.verdict}" + ("" if self.supported or self.candidate is None
                                              else f"  (candidate: {self.candidate})"))
        L += [f"  - {e}" for e in self.evidence]
        L += [f"  ! {w}" for w in self.warnings]
        return "\n".join(L)


def _json_clean(value):
    """Convert report data to JSON-safe values."""
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, np.ndarray):
        return _json_clean(value.tolist())
    if isinstance(value, dict):
        return {str(k): _json_clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_clean(v) for v in value]
    if hasattr(value, "__dict__"):
        return _json_clean(vars(value))
    return value


def _software() -> dict:
    try:
        import scipy
        sp = scipy.__version__
    except ImportError:
        sp = None
    return {"python": platform.python_version(), "numpy": np.__version__, "scipy": sp}


def run_triage(pairs: PairedActivations, cfg: Optional[TriageConfig] = None,
               probe_eval: Optional[ProbeEval] = None) -> TriageReport:
    cfg = cfg or TriageConfig()
    warnings = validate_pairs(pairs, cfg)
    evidence: List[str] = []
    drift = relative_drift(pairs)

    def done(verdict, **kw):
        base = dict(n_rows=pairs.n, d=pairs.d, n_prompts=pairs.n_prompts, relative_drift=drift,
                    ridge=cfg.ridge, conditioning={}, sort=None, sort_abs=None, global_perm=None,
                    perm_support=None, isometry=None, ladder={}, lowrank={}, maps={}, per_prompt={}, null={},
                    stability={}, probe=None, candidate=None, supported=False, verdict=verdict,
                    evidence=evidence, warnings=warnings, inputs=pairs.meta, software=_software(),
                    config=asdict(cfg))
        base.update(kw)
        return TriageReport(**base)

    if drift <= cfg.drift_tol:
        evidence.append(f"relative drift {drift:.4f} <= {cfg.drift_tol}: nothing to explain")
        return done("negligible_drift", supported=True)

    # Descriptive diagnostics.
    s_plain = sort_check(pairs, cfg, use_abs=False)
    s_abs = sort_check(pairs, cfg, use_abs=True)
    iso = isometry_check(pairs, cfg)
    fit, held = pairs.split(cfg.heldout_frac, cfg.seed)
    fit, held = fit.cap_prompts(cfg.max_rows, cfg.seed), held.cap_prompts(cfg.max_rows, cfg.seed)
    cond = fit_conditioning(fit.base)
    if cond["numerical_rank"] < pairs.d:
        warnings.append(f"fit covariance has numerical rank {cond['numerical_rank']} < d={pairs.d}: "
                        "the affine fit is identified only through the ridge term")
    elif cond["covariance_condition_number"] > 1e10:
        warnings.append(f"fit covariance is ill-conditioned (condition number "
                        f"{cond['covariance_condition_number']:.1e})")
    common = dict(sort=s_plain, sort_abs=s_abs, isometry=iso, conditioning=cond)

    # Test a global permutation independently of the row-wise screen.
    gperm, perm_info = None, None
    permutation_supported = False
    try:
        gperm = global_permutation_check(fit, held, cfg, signed=False)
        if not gperm.passed:
            g_signed = global_permutation_check(fit, held, cfg, signed=True)
            if g_signed.passed:
                gperm = g_signed
    except ImportError as e:
        warnings.append(f"global permutation check skipped, permutation NOT verified: {e}")
        if s_plain.rowwise_preserved or s_abs.rowwise_preserved:
            evidence.append("rowwise multiset preserved, but without scipy no single global permutation "
                            "could be verified")
    if gperm is not None and gperm.passed:
        label = "signed_permutation" if gperm.signed else "permutation"
        ok, reasons, perm_info = _perm_support(pairs, fit, held, gperm, cfg)
        if ok:
            permutation_supported = True
            evidence.append(f"one shared {'signed ' if gperm.signed else ''}permutation fits fit and held-out "
                            f"prompts (rel. errors {gperm.fit_rel_error:.4f} / {gperm.heldout_rel_error:.4f}), "
                            f"beats the shuffled-pair null (p={perm_info.get('p_value', float('nan')):.3f}) "
                            "and is stable across prompt re-splits")
            if gperm.signed:
                evidence.append("note: ReLU does not commute with sign flips")
            # Continue with map and probe analyses.
        evidence += [f"{label} candidate NOT SUPPORTED: {r}" for r in reasons]
    elif gperm is not None and (s_plain.rowwise_preserved or s_abs.rowwise_preserved):
        evidence.append("rowwise multiset preserved but NO single global permutation passes the fit and "
                        "held-out checks (per-token / heterogeneous reordering, ties, or noise)")
    common.update(global_perm=gperm, perm_support=perm_info)

    # Fit and compare candidate maps.
    maps: dict = {}
    ladder = _score_ladder(fit, held, cfg, extras=True, maps_out=maps)
    if "affine" in maps and "orthogonal" in maps:
        A, R = maps["affine"].W, maps["orthogonal"].W
        d_aff = np.linalg.svd(A - np.eye(pairs.d), compute_uv=False)
        d_rot = np.linalg.svd(A - R, compute_uv=False)

        def spectrum(values):
            top = float(values[0]) if values.size else 0.0
            return {"singular_values": values.tolist(),
                    "effective_rank_1e-3": int(np.sum(values > 1e-3 * top)) if top else 0,
                    "frobenius_norm": float(np.linalg.norm(values))}

        ladder["affine"]["deviation_from_identity"] = spectrum(d_aff)
        ladder["affine"]["difference_from_orthogonal"] = spectrum(d_rot)
        ladder["affine"]["decomposition_note"] = "A-R is descriptive and is not a unique causal decomposition."
    per_prompt = per_prompt_errors({"identity": LinearMap("identity"), **maps}, held)
    minimal, best_kind, best, best_r2 = _candidate(ladder, cfg)
    lowrank = lowrank_sweep(fit, held, cfg, ladder) if cfg.lowrank_ks else {}

    # Compare against a selection-adjusted shuffled-pair null.
    null_runs, null_best, null_aff_rank = [], [], []
    for r in range(cfg.n_null_fits):
        sf, sh = fit.shuffled(cfg.seed + 1000 + r), held.shuffled(cfg.seed + 2000 + r)
        lad = _score_ladder(sf, sh, cfg, rank_kinds=("affine",))
        null_runs.append({k: lad[k]["drift_explained"] for k in LADDER})
        null_best.append(max(null_runs[-1].values()))
        null_aff_rank.append(lad["affine"]["rank_at_energy"])
    null = {"n_refits": cfg.n_null_fits, "min_refits_for_alpha": cfg.min_null_fits}
    if null_best:
        null["per_model_drift_explained"] = {
            k: {"mean": float(np.mean([r[k] for r in null_runs])),
                "p95": float(np.quantile([r[k] for r in null_runs], 0.95)),
                "max": float(np.max([r[k] for r in null_runs]))} for k in LADDER}
        null["best_over_models"] = {"mean": float(np.mean(null_best)), "max": float(np.max(null_best))}
        null["selection_adjusted_p"] = float((1 + sum(nb >= best for nb in null_best)) / (len(null_best) + 1))
        null["affine_rank_at_energy_null_mean"] = float(np.mean(null_aff_rank))

    # Check stability across prompt splits.
    cands = [None if minimal is None else tuple(minimal)]
    for r in range(cfg.n_resplits):
        f2, h2 = pairs.split(cfg.heldout_frac, cfg.seed + 100 + r)
        lad2 = _score_ladder(f2.cap_prompts(cfg.max_rows, cfg.seed + r),
                             h2.cap_prompts(cfg.max_rows, cfg.seed + r), cfg)
        m2 = _candidate(lad2, cfg)[0]
        cands.append(None if m2 is None else tuple(m2))
    agree = float(np.mean([c == cands[0] for c in cands]))
    stability = {"n_splits": len(cands), "agreement": agree,
                 "candidates": [None if c is None else candidate_label(list(c)) for c in cands]}

    probe_res = _probe_recovery(probe_eval, fit, held, cfg, warnings, maps, gperm) if probe_eval else None
    evidence.append(f"isometry: {iso.label}")
    if probe_res is not None:
        pc = probe_res["probe_candidate"]
        recon = None if minimal is None else candidate_label(minimal)
        evidence.append(f"probe-based candidate (simplest map whose undoing restores the probe AND beats "
                        f"the shuffled-pair control): {pc}")
        if pc != recon:
            evidence.append(f"NOTE: probe-based candidate ({pc}) differs from reconstruction-based "
                            f"candidate ({recon}); probe accuracy can recover without full activation recovery "
                            "and vice versa")
    if iso.label in ("orthogonal_consistent", "rigid_motion_consistent"):
        weak = [n for n, ok_ in (("norms", iso.norm_p_within_prompt <= cfg.alpha or not iso.norms_preserved),
                                 ("distances", iso.dist_p_within_prompt <= cfg.alpha)) if not ok_]
        if weak:
            evidence.append(f"note: preserved {' and '.join(weak)} do not beat the within-prompt shuffle "
                            "control; prompt-level structure alone may explain the apparent preservation")
    if "relu_commutation_error" in ladder["orthogonal"]:
        evidence.append("orthogonal fit: relu_commutation_error="
                        f"{ladder['orthogonal']['relu_commutation_error']:.3f}, permutation_likeness="
                        f"{ladder['orthogonal']['permutation_likeness']:.3f} (empirical, on these activations only)")
    if lowrank:
        p_ = lowrank["k_at_plateau"]
        evidence.append("rotation + low-rank sweep: "
                        + ("no k within the margin of the best reference" if p_ is None else
                           "a plain rigid map is already within the margin (no correction needed)" if p_ == 0 else
                           f"the benefit of the correction saturates at rank {p_} beyond a rotation "
                           f"(>= {cfg.lowrank_gain_fraction:.0%} of the gain over a rigid fit)"))
    kw = dict(ladder=ladder, lowrank=lowrank, maps=maps, per_prompt=per_prompt, null=null, stability=stability, probe=probe_res, **common)
    if minimal is None:
        if permutation_supported:
            verdict = "signed_permutation" if gperm.signed else "permutation"
            return done(verdict, candidate=verdict, supported=True, **kw)
        evidence.append(f"best model ({best_kind}): drift_explained={best:.3f} (need >={cfg.min_drift_explained}), "
                        f"r2={best_r2:.3f} (need >={cfg.min_r2})")
        evidence.append("these tested maps did not fit; this can also reflect too little data, poor "
                        "conditioning, heterogeneous transforms, or fit/held-out distribution shift")
        return done("no_tested_linear_map_adequate", **kw)
    candidate = ("signed_permutation" if gperm.signed else "permutation") if permutation_supported else candidate_label(minimal)
    evidence.append(f"minimal adequate model(s): {minimal} (best drift_explained={best:.3f}, "
                    f"margin={cfg.adequacy_margin}); translation and orthogonal are incomparable")
    reasons = []
    if cfg.n_null_fits < cfg.min_null_fits:
        reasons.append(f"only {cfg.n_null_fits} shuffled refits; need >= {cfg.min_null_fits} to reach p<={cfg.alpha}")
    elif null["selection_adjusted_p"] > cfg.alpha:
        reasons.append(f"not distinguishable from shuffled pairs (selection-adjusted p="
                       f"{null['selection_adjusted_p']:.3f})")
    if agree < cfg.min_stability:
        reasons.append(f"candidate unstable across prompt re-splits (agreement {agree:.2f} < {cfg.min_stability})")
    if len(minimal) > 1 and not permutation_supported:
        reasons.append("ambiguous: multiple incomparable models are adequate")
    supported = permutation_supported or not reasons
    if not permutation_supported:
        evidence += [f"NOT SUPPORTED: {r}" for r in reasons]
    return done(candidate if supported else "inconclusive", candidate=candidate, supported=supported, **kw)


def control_comparison(report: TriageReport, control: TriageReport) -> dict:
    """Compare a probe-penalty run with a control run at a matched step gap.

    Returns the measured quantities without classifying the drift as probe-specific.
    """
    shared = [k for k in LADDER if k in report.ladder and k in control.ladder]
    def step_gap(r):
        inp = r.inputs or {}
        b, e = inp.get("base_step"), inp.get("evaded_step")
        return int(e) - int(b) if isinstance(b, (int, np.integer)) and isinstance(e, (int, np.integer)) else None
    run_gap, control_gap = step_gap(report), step_gap(control)
    return {"drift": report.relative_drift, "control_drift": control.relative_drift,
            "drift_ratio": report.relative_drift / max(control.relative_drift, 1e-12),
            "training_step_gap": run_gap, "control_training_step_gap": control_gap,
            "matched_training_step_gap": run_gap is not None and run_gap == control_gap,
            "verdict": report.verdict, "control_verdict": control.verdict,
            "candidate": report.candidate, "control_candidate": control.candidate,
            "same_verdict": report.verdict == control.verdict,
            "drift_explained": {k: {"run": report.ladder[k]["drift_explained"],
                                    "control": control.ladder[k]["drift_explained"]} for k in shared},
            "note": "check matched_training_step_gap before interpreting this comparison; "
                    "if the control shows a similar drift magnitude AND the same transformation, "
                    "the effect is not specific to the probe penalty"}
