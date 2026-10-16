"""Analysis settings. Set tolerance values before analyzing results."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass
class TriageConfig:
    seed: int = 0
    heldout_frac: float = 0.3
    max_rows: Optional[int] = 20000      # Row cap, applied by sampling whole prompts.
    drift_tol: float = 0.02              # Drift below this value is treated as negligible.
    perm_tol: float = 0.02               # Maximum relative error for permutation checks.
    norm_tol: float = 0.02               # Tolerance for the norm ratio.
    dist_tol: float = 0.02               # Tolerance for the distance ratio.
    comm_tol: float = 0.05               # ReLU commutation tolerance (informational).
    ridge: float = 1e-3                  # Affine ridge fraction of the mean eigenvalue.
    adequacy_margin: float = 0.05        # Allowed difference from the best drift explained.
    min_drift_explained: float = 0.8     # Minimum drift explained by the best model.
    min_r2: float = 0.8                  # Minimum absolute held-out R-squared.
    rank_energy: float = 0.9
    alpha: float = 0.05                  # Significance level for null comparisons.
    n_null: int = 200                    # Shuffled-pair replicates for the sort check.
    n_null_iso: int = 50                 # Shuffled-pair replicates for the isometry check.
    n_boot: int = 200                    # Prompt-level bootstrap replicates.
    n_pairs: int = 20000                 # Random row pairs for the distance check.
    min_pairs: int = 50                  # Minimum cross-prompt pairs for the isometry check.
    n_null_fits: int = 20                # Shuffled refits; 19 are needed for p <= 0.05.
    n_resplits: int = 2                  # Additional prompt splits for stability checks.
    min_stability: float = 0.67          # Minimum fraction of splits agreeing on a candidate.
    min_prompts_hard: int = 4            # Minimum number of distinct prompts.
    min_prompts_warn: int = 30           # Warn below this count; held-out results may be unstable.
    perm_null_max_rows: int = 5000       # Row cap for permutation null refits.
    probe_recovery_threshold: float = 0.8  # Minimum normalized AUROC recovery.
    min_probe_accuracy_improvement: float = 0.10  # Minimum accuracy gain over raw evaded activations.
    n_probe_null_fits: int = 20          # Shuffled refits for the probe null comparison.
    lowrank_ks: Tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64)  # Ranks to test; () disables the sweep.
    lowrank_gain_fraction: float = 0.95  # Fraction of the gain needed to reach the plateau.

    def __post_init__(self):
        integer_fields = ("seed", "n_null", "n_null_iso", "n_boot", "n_pairs", "min_pairs",
                          "n_null_fits", "n_resplits", "min_prompts_hard", "min_prompts_warn",
                          "perm_null_max_rows", "n_probe_null_fits")
        if any(not isinstance(getattr(self, name), int) for name in integer_fields):
            raise ValueError("seed and count settings must be integers")
        if self.max_rows is not None and not isinstance(self.max_rows, int):
            raise ValueError("max_rows must be an integer or None")
        if not math.isfinite(self.heldout_frac) or not (0 < self.heldout_frac < 1):
            raise ValueError("heldout_frac must be in (0, 1)")
        if not math.isfinite(self.ridge) or self.ridge < 0:
            raise ValueError("ridge must be >= 0")
        if not math.isfinite(self.alpha) or not (0 < self.alpha < 1):
            raise ValueError("alpha must be in (0, 1)")
        if self.max_rows is not None and self.max_rows < 2:
            raise ValueError("max_rows must be >= 2 or None")
        if self.n_null_fits < 0 or self.n_resplits < 0:
            raise ValueError("n_null_fits and n_resplits must be >= 0")
        for name in ("n_boot", "n_null", "n_null_iso", "n_pairs", "min_pairs", "min_prompts_hard"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be >= 1")
        if not (0 <= self.min_stability <= 1):
            raise ValueError("min_stability must be in [0, 1]")
        for name in ("drift_tol", "perm_tol", "norm_tol", "dist_tol", "comm_tol", "adequacy_margin"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f"{name} must be >= 0")
        for name in ("min_drift_explained", "min_r2", "min_stability", "probe_recovery_threshold",
                     "min_probe_accuracy_improvement", "lowrank_gain_fraction"):
            if not math.isfinite(getattr(self, name)) or not (0 <= getattr(self, name) <= 1):
                raise ValueError(f"{name} must be finite and in [0, 1]")
        if not (0 < self.rank_energy <= 1):
            raise ValueError("rank_energy must be in (0, 1]")
        if self.perm_null_max_rows < 2:
            raise ValueError("perm_null_max_rows must be >= 2")
        if self.lowrank_gain_fraction == 0:
            raise ValueError("lowrank_gain_fraction must be in (0, 1]")
        if self.n_probe_null_fits < 0:
            raise ValueError("n_probe_null_fits must be >= 0")
        if any((not isinstance(k, int)) or k < 1 for k in self.lowrank_ks):
            raise ValueError("lowrank_ks must be positive integers")

    @property
    def min_null_fits(self) -> int:
        return math.ceil(1 / self.alpha) - 1
