# Probe-boundary and activation geometry visualizations

`plot_probe_boundary_geometry.py` reads the local step-400 monitor activations
and the fitted inverse-map parameters from Experiment K. It creates a shared
PCA view, paired signed-margin plots, normal/tangent displacement plots, and
PCA views after projecting activations onto a linear probe's threshold
hyperplane. It can also create a joint UMAP view if the optional `umap-learn`
package is installed.

From the repository root:

```powershell
python experiments/plot_probe_boundary_geometry.py
```

The script accepts `--data-dir` and `--results-dir`; paths below use the defaults.

This makes seed 1's decision-boundary plots using the saved layer-22 strict
logistic probe and its fit-calibrated threshold. Seed 2's shared PCA view is
also generated, but its boundary plots are skipped until a seed-2 probe is
provided. Once available, run:

```powershell
python experiments/plot_probe_boundary_geometry.py `
  --seed2-probe path\to\seed2\strict_probe.lgprobe `
  --seed2-threshold SCORE_THRESHOLD
```

Use the threshold calibrated on clean seed-2 probe-training examples. This is
the raw `decision_function` score threshold, not an AUROC cutoff. To make a
joint UMAP view as well as PCA:

```powershell
python experiments/plot_probe_boundary_geometry.py --embedding both
```

UMAP is supplementary. Its joint layout is useful for visual inspection of
local neighborhoods, but the drawn distances and cluster sizes should not be
treated as measurements in the original activation space. PCA is the primary
view because all conditions share axes fitted once on control activations.

Outputs are PNG and PDF files under
`<results>/plots/probe_boundary_geometry/`:

- `seed*_pca_paired_activations`: shared 2D PCA coordinates, with the control
  row and each corrected/penalized row connected for a sample of examples.
- `seed*_probe_margin_changes`: each example's control margin versus its
  penalized or inverse-corrected margin. Zero marks the calibrated threshold.
- `seed*_probe_normal_tangent_drift`: paired activation change along the
  probe's normal direction versus its remaining tangent magnitude.
- `seed*_boundary_tangent_pca`: examples projected onto the probe threshold
  hyperplane and shown in a shared tangent PCA basis.
- Optional `seed*_umap_paired_activations`: joint UMAP embedding across the
  compared conditions.

The margin and normal/tangent views add per-example information that K's
aggregate AUROC and geometry summaries do not show: which examples move
toward/across the probe threshold, whether that movement follows the probe
direction or lies tangent to its boundary, and whether a candidate inverse
changes those patterns. They do not provide new independent observations or
make the current two-seed evidence statistically stronger. Treat PCA/UMAP as
visual summaries; use the paired margin values and uncertainty estimates for
claims.
