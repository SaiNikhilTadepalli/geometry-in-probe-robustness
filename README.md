# Geometry in probe robustness

*Produced as part of the October cohort of the [Mercial Research Fellowship](https://mercial.uk/fellowship.html).*

This repository is a small activation-forensics toolkit for a Qwen3-4B model that was trained with reinforcement learning on a reward-hacking task. There are two training runs: a control run and a run that was penalized with a linear probe on layer 22. The analysis asks the question: when the penalized model evades the probe, can the change in its activations be described by a simple global transformation?

The code compares the control and penalized runs at matching steps. It tests permutation, rotation/reflection, translation, affine, and low-rank maps, then checks whether applying the inverse of each map restores a frozen probe's scores. A second seed is included for replication. This is a single case study: one probe, one control run, and one penalized run, repeated for a second seed. It is not a general claim about how models evade probes.

## Repository layout

| Path | What it is |
|---|---|
| `experiments/` | Analysis and plotting scripts. |
| `scripts/` | The downloader for the saved artifacts. |
| `detection/` | Local analysis library used by the experiments (triage, transformation maps, probes, statistics). |
| `rl-rewardhacking-ext/` | Git submodule with the original training and probe code. |
| `requirements.txt` | Python dependencies. |

## Setup

The project was run with Python 3.11.

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
source .venv/bin/activate     # macOS/Linux
python -m pip install -r requirements.txt
```

The MLP and MMP probe code lives in the `rl-rewardhacking-ext` submodule. Initialize it before running experiments that use those probes:

```bash
git submodule update --init --recursive
```

If the Hugging Face repository needs authentication, create a `.env` file in the repository root with:

```
HF_TOKEN=your_token_here
```

## Download the data

```bash
python scripts/download_hf_analysis_data.py
```

By default the files are saved to `data/qwen3_rh`. The download includes activations, labels, probes, monitor data, statistics, logs, and configuration files. Adapter weights are excluded because the analysis only uses saved activations.

Optional arguments:

- `--local-dir PATH` saves to a different directory.
- `--revision NAME` downloads a different branch, tag, or commit.
- `--repo-id ID` uses a different Hugging Face repository.

## Run the experiments

Every A–K experiment script takes `--data-dir` and `--results-dir`:

```bash
python experiments/a_gates.py --data-dir data/qwen3_rh --results-dir results_seed_1
```

- Seed 1 uses `--data-dir data/qwen3_rh`.
- Seed 2 uses `--data-dir data/qwen3_rh/seed_2`.
- Experiments A–F are seed-specific.
- Experiments G–K read the combined root and analyze both seeds together.

For example, to run experiment B on seed 2:

```bash
python experiments/b_evasion.py --data-dir data/qwen3_rh/seed_2 --results-dir results_seed_2
```

G–K produce artifacts that contain both seeds. You can write them to either results directory.

Run A first. If A fails, stop and fix the data before running anything else. Most experiment scripts reuse existing reports instead of recomputing them, so reruns are safe and resumable. Experiments C, D, and E can take a long time; run them in the background if needed. There is no single run-all script, so run the steps in order.

Typical order:

1. `a_gates.py`
2. `b_evasion.py`
3. `c_end_state.py` (slow)
4. `d_cross_probe.py` (slow)
5. `e_longitudinal.py` (slow; add `--full` for the larger schedule)
6. `f_run_comparison.py` (needs the E2 outputs; `--full` provides all six matched cases)
7. `g_seed_replication.py`, `h_task_disjoint_geometry.py`, `i_translation_inverse_audit.py`, `j_seed2_probe_inverse_cv.py`, `k_reduced_map_recovery.py`

## What each experiment script does

- `a_gates.py` checks that the data lines up, tests the fitting code on synthetic transformations, and measures the drift floor. Run it first.
- `b_evasion.py` scores the linear probe on control and penalized activations at five layers and applies the layer-22 evasion rule.
- `c_end_state.py` fits the transformation candidates on endpoint pairs and tests whether the inverse maps restore the probe. This is the slowest script.
- `d_cross_probe.py` repeats the scoring and recovery checks for the MLP and MMP probes.
- `e_longitudinal.py` measures drift over training and compares the two runs at matching steps. Use `--full` for the larger fit schedule.
- `f_run_comparison.py` compares the within-run maps from E2.
- `g_seed_replication.py` checks the seed-2 artifacts and scores the frozen probes on both seeds. It can also run a focused seed-2 geometry check.
- `h_task_disjoint_geometry.py` fits maps on tasks that are not in the monitor test set, then evaluates them on the monitor tasks.
- `i_translation_inverse_audit.py` audits the translation inverse from H.
- `j_seed2_probe_inverse_cv.py` trains a cross-validated seed-2 probe and tests it before and after undoing the translation.
- `k_reduced_map_recovery.py` tests compact inverse candidates and probe recovery on both seeds.

Additional scripts:

- `c_lg_probe_recovery_layer22.py` runs the focused layer-22 logistic-probe recovery from cached geometry.
- `probe_recovery_followup.py` runs layer-22 recovery for the LG, MLP, and MMP probes.
- `audit_mmp_score_precision.py` checks the MMP scoring precision and writes corrected MMP metrics.
- `write_summary.py` builds `<results>/summary.md` from the saved A–F outputs. It accepts `--data-dir` and `--results-dir`; if C results are absent, the summary notes that section as unavailable.
- `common.py` contains shared paths, validation, scoring, and output helpers. It is not run directly.

Experiment and plotting scripts accept `--data-dir` and `--results-dir`; the seed-comparison plot uses `--results-dir1` and `--results-dir2` instead. They default to `data/qwen3_rh` and `results/`. You can also set `QWEN3_RH_DATA_DIR` and `QWEN3_RH_RESULTS_DIR`. Advanced overrides: `QWEN3_RH_MONITOR_STEP`, `QWEN3_RH_ENDPOINT_STEP`, and `QWEN3_RH_SHARED_MONITOR` change the run-step folder names and the shared benchmark location.

## Plotting scripts

The plotting scripts only read saved artifacts. They do not refit maps or probes.

```bash
# Seed-1 vs seed-2 comparison
python experiments/plot_seed_comparison.py --results-dir1 results_seed_1 --results-dir2 results_seed_2

# H, I, and J figures
python experiments/plot_hij_results.py --results-dir results_seed_1

# G figures
python experiments/plot_g_seed_replication.py --results-dir results_seed_1

# K figures
python experiments/plot_k_reduced_map_recovery.py --results-dir results_seed_1

# Four summary figures for the write-up
python experiments/plot_blog_evidence.py --data-dir data/qwen3_rh --results-dir results_seed_1

# PCA and UMAP views around the probe boundary
python experiments/plot_probe_boundary_geometry.py --data-dir data/qwen3_rh --results-dir results_seed_1

# Interactive 3D views (HTML)
python experiments/plot_activation_3d.py --data-dir data/qwen3_rh --results-dir results_seed_1
```

`plot_seed_comparison.py` writes to `results/plots/seed_comparison/` and compares A, B, G, H, I, and K; J is seed-2-only and is not compared. The other scripts write into the `plots/` folder inside the results directory you pass.

`plot_results.py` makes the A–F summary plots. It accepts `--data-dir` and `--results-dir`, reads from `<results>/`, and writes to `<results>/plots/analysis/`. It also needs the precision-matched D and MMP metrics, so it only works after those files exist.

## Notes

- Each comparison uses one probe, one control run, and one penalized run.
- The monitor text is off-policy for the penalized model.

