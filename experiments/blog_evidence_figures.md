# Blog evidence figures

`plot_blog_evidence.py` creates a compact figure set that tests simple
transformation hypotheses on held-out paired activations, then asks whether
their inverse restore probe detection. It reads the existing K report, matrices,
score rows, and local activation files. It does not rerun map fitting or probe
training.

From the repository root, after Experiment K has completed:

```powershell
python experiments/plot_blog_evidence.py
```

The script accepts `--data-dir` and `--results-dir`; paths below use the
defaults.

The script writes PNG/PDF files and two summary CSVs to
`<results>/plots/blog_evidence/`:

1. **01 compact map fit:** full translation, rank-16 orthogonal and affine
   subspace maps, and the rank-16 low-rank change correction. It compares
   held-out drift explained between seeds, with task-bootstrap intervals.
2. **02 probe recovery:** control, raw penalized, and three inverse-corrected
   conditions. It shows task-grouped cross-validated AUROC and task-bootstrap
   intervals.
3. **03 threshold tradeoff:** true positive rate versus false positive rate
   at each fold's clean-control threshold. This makes recall gains that come
   with an increase in false alarms visible.
4. **04 label-stratified PC movement:** mean paired movement for clean and
   hacked monitor examples in the first two control-PC directions. The PCA
   basis is fitted on non-monitor holdout control tasks, and uncertainty is
   bootstrapped over monitor task IDs. This directly checks whether the
   apparent label-specific clusters in the exploratory PCA/3D plots reflect
   a consistent shift in those two projected directions.

The companion CSVs contain the task-bootstrap PC displacement summaries and
threshold tradeoff summaries used by figures 03 and 04.

## Intended interpretation

The figures should support a cautious result: candidate maps explain very
different amounts of activation drift across the two seeds, while inverse
recovery is limited and can trade recall for false positives. Label-stratified
PC movement checks whether the visually noticed class split is present in a
fit-independent 2D projection. It does not establish a label-dependent
transformation in the full 2,560-dimensional activation space.

These figures reuse the existing two-seed monitor data. The bootstrap
intervals quantify task variation conditional on the runs and fitted models;
they do not estimate training-run variation. They are write-up aids, not new
independent evidence or proof of a unique transformation.
