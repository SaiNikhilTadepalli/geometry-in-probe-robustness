"""Compare paired activations with candidate global linear transformations.

Inputs are aligned activations from one layer, with one row per token or prompt
and an integer prompt ID per row. Resampling and row caps operate on whole
prompts. Maps use the row-vector convention ``y = x @ W + b``.

The tested families are translation, orthogonal, rigid, and affine maps.
Translation and orthogonal maps are incomparable, so a result may be ambiguous.
The transformation is assumed to be shared across all rows.

An optional probe receives activations and prompt IDs and returns one score per
prompt in sorted ID order. Rows retain their order within each prompt. Higher
scores indicate a positive prediction by default.

The loader verifies token IDs when they are available. Reports separate
diagnostics from the verdict, which requires adequate held-out fit, a
shuffled-pair comparison, and stability across prompt splits. Default
tolerances are placeholders and should be set before analyzing results.
"""
from __future__ import annotations

__version__ = "0.4.0"

from ._util import _chunks, _f64, _rel_rows  # noqa: F401  (private; re-exported for tests)
from .config import TriageConfig
from .checkpoint_analysis import checkpoint_stability, compare_seed_stability, load_telemetry
from .data import PairedActivations, validate_pairs
from .diagnostics import (  # noqa: F401
    GlobalPermutationCheck, IsometryCheck, SortCheck, _perm_support,
                          global_permutation_check, isometry_check, relative_drift, sort_check)
from .dumpformat import (DumpRun, checkpoint_drift_series, groups_from_sample_ids, load_dump_pair,
                         map_sample_ids, plateau_start)
from .loaders import load_activation_file, load_pairs
from .models import (  # noqa: F401
    CONTAINS, LADDER, LinearMap, _candidate, _score_ladder, candidate_label,
                     evaluate_map, evaluate_map_with_ci, per_prompt_errors, fit_conditioning, fit_map,
                     fit_rotation_plus_lowrank, lowrank_sweep, minimal_adequate,
                     permutation_likeness, relu_commutation_error)
from .probes import ProbeEval, ProbeFn, _probe_recovery  # noqa: F401
from .stats import (auroc, effective_rank, group_bootstrap_ci, mcnemar_exact,
                    paired_auroc_diff_ci, paired_tpr_diff_ci)
from .triage import TriageReport, control_comparison, run_triage
from .validation import format_validation, validate_known_transforms

__all__ = [
    "TriageConfig", "PairedActivations", "validate_pairs", "run_triage", "TriageReport",
    "control_comparison", "ProbeEval", "ProbeFn", "load_pairs", "load_activation_file",
    "sort_check", "global_permutation_check", "isometry_check", "relative_drift",
    "fit_map", "evaluate_map", "evaluate_map_with_ci", "fit_rotation_plus_lowrank", "lowrank_sweep", "LinearMap", "LADDER", "CONTAINS", "minimal_adequate",
    "candidate_label", "fit_conditioning", "effective_rank", "auroc", "mcnemar_exact",
    "paired_tpr_diff_ci", "paired_auroc_diff_ci", "group_bootstrap_ci", "DumpRun", "load_dump_pair", "map_sample_ids",
    "groups_from_sample_ids", "checkpoint_drift_series", "plateau_start", "validate_known_transforms",
    "format_validation", "relu_commutation_error", "permutation_likeness",
    "checkpoint_stability", "compare_seed_stability", "load_telemetry",
]
