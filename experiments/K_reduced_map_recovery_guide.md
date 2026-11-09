# Experiment K: compact map and probe recovery

This experiment compares candidate corrections for the step-400, layer-22,
`response_avg` activations in both saved seed pairs. It loads existing local
activations only; it does not load model checkpoints, extract activations, or
train the language model.

## Run it

From the repository root, with the project environment active and the Hugging
Face artifacts already downloaded under `data/qwen3_rh`:

```powershell
python experiments/k_reduced_map_recovery.py
python experiments/plot_k_reduced_map_recovery.py
```

Both commands accept `--data-dir` and `--results-dir`; paths below use the
defaults.

The first command refuses to overwrite any existing K output. To try another
configuration, move or rename the existing K output files first. For a smaller
quick pass, for example:

```powershell
python experiments/k_reduced_map_recovery.py --ranks 8 16 --delta-ranks 1 4 --bootstrap 100
```

The default ranks are 8, 16, and 32; change them only before the first run (or
after archiving its outputs). The nested rank-selection step adds computation
because it compares candidates inside grouped cross-validation. Runtime depends
on CPU/BLAS performance; the script prints progress by seed, map, and fold.

## Data split and pairing

For each seed, it pairs the saved control and penalized holdout tensors by
their ordered metadata IDs. It excludes every holdout task ID that appears in
the labeled monitor set, then fits the activation maps on the remaining tasks.
The fitted maps are evaluated on the labeled monitor activations. Seed 1 uses
the existing shared monitor loader and canonical dataset order; seed 2 uses
its run-local monitor metadata and labels. The probe evaluation uses task-
grouped stratified folds so rows from one task do not occur in both the
training and validation part of a fold.

## Candidate corrections

- **Full translation:** one 2,560-value bias vector; it does not fit a dense
  2,560 by 2,560 matrix.
- **Raw PCA-subspace maps:** translation, orthogonal, rigid, and ridge-affine
  fits at each requested rank. Each fit changes activations only in the first
  *k* control-PCA directions and leaves the orthogonal complement unchanged.
- **Standardized PCA-subspace maps:** the same four map families after scaling
  each feature by its standard deviation measured on the map-fitting control
  rows. The fitted map is converted back to the original activation scale.
  This checks whether a few high-variance coordinates dominate the raw PCA
  results; it is a separate model assumption, not a correction to the raw
  results.
- **Low-rank change correction:** a mean shift plus a rank-*k* input-dependent
  correction in leading directions of the paired activation differences.
- **Probe-axis correction:** one scalar shift along the fold's logistic-probe
  weight vector, estimated from the independent map-fitting holdout split. It
  tests whether that probe's score can be restored and is not a general
  activation inverse.

Each candidate is evaluated for held-out activation drift explained and for
probe AUROC and threshold metrics after applying its inverse where defined.
The probe is a fresh L2 logistic regression trained on that seed's control
monitor rows inside task-grouped cross-validation. Its threshold is the
95th-percentile score among clean control training rows in that fold and is
shared by the control, raw penalized, and corrected conditions.

The script also reports task-cluster bootstrap intervals, linear CKA and
pairwise distances after a fixed 64-dimensional random projection, and a
nested selection analysis. Nested selection chooses the simplest candidate
within the configured AUROC tolerance of the inner-fold best and evaluates
that choice on outer held-out tasks. The default tolerance of 0.01 AUROC is a
heuristic, not a statistical-significance cutoff.

## Outputs

The analysis writes these files under `<results>/`:

- `K_reduced_map_recovery.json`: settings, validation metadata, per-seed
  summaries, uncertainty, and caveats.
- `K_reduced_map_recovery.csv`: one row per seed and candidate correction.
- `K_reduced_map_recovery_folds.csv`: fold-level probe metrics.
- `K_reduced_map_recovery_scores.csv`: per-row scores and predictions.
- `K_reduced_map_recovery.matrices.npz`: fitted compact map parameters and
  fold-specific probe-axis corrections.

The plotting command writes PNG and PDF versions of geometry fit, probe
recovery, and nested candidate-selection figures under
`<results>/plots/k_reduced_map_recovery/`.

## How to read it

Positive held-out drift explained means the candidate predicts the paired
control-to-penalized activation change better than leaving the control
activation unchanged; negative values mean worse than that identity baseline.
Probe recovery is a separate question: an inverse may improve the selected
probe's detection performance without reconstructing the activation vector,
or vice versa. Treat results as exploratory: there are 70 monitor task IDs,
only two run seeds, and the seed-2 probes are cross-validated probes rather
than probes trained independently during that run. Bootstrap intervals
condition on the fitted map and probe and do not measure run-to-run variation.
