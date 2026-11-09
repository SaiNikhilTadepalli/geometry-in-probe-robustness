# Interactive 3D activation views

Run the script after Experiment K has produced its saved maps:

```powershell
python experiments/plot_activation_3d.py
```

The script accepts `--data-dir` and `--results-dir`; paths below use the defaults.

It writes standalone interactive HTML under
`<results>/plots/activation_3d/`. Open an HTML file in a browser, drag to rotate,
scroll to zoom, and click legend entries to hide/show a condition. It needs
Plotly, which is optional and not used by the core experiments:

```powershell
python -m pip install plotly
```

The script creates a shared 3D PCA plot for both seeds. PCA is fitted once to
the control monitor activations and the same three components are used for
control, raw penalized, and inverse-corrected activations. Point color is the
ground-truth label (blue clean, red hacked); marker shape identifies the
condition. Thin lines show a reproducible subsample of paired rows.

Seed 1 also gets a probe-boundary plot using its saved layer-22 logistic probe
and calibrated threshold. Seed 2 gets this plot after its probe is available:

```powershell
python experiments/plot_activation_3d.py `
  --seed2-probe path\to\strict_probe.lgprobe `
  --seed2-threshold SCORE_THRESHOLD
```

In the probe-boundary view, the x coordinate is the exact signed distance to
the calibrated threshold hyperplane, so the gray x=0 plane is the decision
threshold. The other two coordinates are PCA summaries of directions tangent
to that boundary. This is the more targeted view for asking whether examples
move across the probe boundary, or move in other activation directions.

The standard 3D activation PCA view is useful for exploring pair movements and
local clusters, but it keeps only three dimensions. The boundary view keeps
the probe margin exactly and summarizes only two tangent directions. Neither
view replaces K's held-out fit, CKA, paired-margin, or uncertainty metrics.
