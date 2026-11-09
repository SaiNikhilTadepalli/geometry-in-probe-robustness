"""Visualize paired activations in PCA/UMAP and relative to linear-probe boundaries.

Reads local monitor activations and Experiment K's saved candidate parameters.
It does not refit activation maps. A seed-matched logistic probe is needed for
each seed's decision-boundary plots; seed 1's saved strict probe is used by
default, while seed 2's probe can be supplied with ``--seed2-probe``.

Run from the repository root:
    python experiments/plot_probe_boundary_geometry.py
    python experiments/plot_probe_boundary_geometry.py --seed2-probe path/to/strict_probe.lgprobe
    python experiments/plot_probe_boundary_geometry.py --embedding both --seed2-probe path/to/strict_probe.lgprobe

UMAP is optional and requires ``umap-learn``. PCA and boundary plots use
scikit-learn/matplotlib already used by the experiments.

Inputs are resolved from ``--data-dir`` (combined root, default
``<repo>/data/qwen3_rh``) and ``--results-dir`` (default ``<repo>/results``), or
the ``QWEN3_RH_DATA_DIR`` / ``QWEN3_RH_RESULTS_DIR`` environment variables. A
``seed_2`` subtree passed to ``--data-dir`` is normalized to its parent.
"""

from __future__ import annotations

import argparse
import os
import pickle
from pathlib import Path

parser = argparse.ArgumentParser(add_help=False)
parser.add_argument(
    "--data-dir",
    type=Path,
    default=None,
    help="Combined data root (default: <repo>/data/qwen3_rh). A seed_2 subtree "
         "is normalized to its parent. Overrides QWEN3_RH_DATA_DIR env var.",
)
parser.add_argument(
    "--results-dir",
    type=Path,
    default=None,
    help="Results directory (default: <repo>/results). "
         "Overrides QWEN3_RH_RESULTS_DIR env var.",
)
args, _ = parser.parse_known_args()
if args.data_dir:
    candidate = Path(args.data_dir)
    if candidate.name == "seed_2" or (
        (candidate / "control" / "activations").exists()
        and not (candidate / "activations").exists()
    ):
        candidate = candidate.parent
    os.environ["QWEN3_RH_DATA_DIR"] = str(candidate)
if args.results_dir:
    os.environ["QWEN3_RH_RESULTS_DIR"] = str(args.results_dir)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression

from common import (
    MONITOR,
    RESULTS,
    fit_thresholds,
    load_json,
    load_labels,
    load_lg_probe,
    load_monitor_pair,
)
from h_task_disjoint_geometry import N_MONITOR, get_monitor

ROOT = Path(__file__).resolve().parents[1]
K_JSON = RESULTS / "K_reduced_map_recovery.json"
K_MATRICES = RESULTS / "K_reduced_map_recovery.matrices.npz"
OUT = RESULTS / "plots" / "probe_boundary_geometry"
DEFAULT_MAPS = ("translation_full", "pca_affine_k16", "delta_lowrank_k16")
COLORS = {
    "control": "#264653",
    "penalized_raw": "#C44E52",
    "translation_full": "#277DA1",
    "pca_affine_k16": "#9B5DE5",
    "delta_lowrank_k16": "#F94144",
}
LABEL_COLORS = {0: "#277DA1", 1: "#D1495B"}


def load_seed2_probe(path: Path) -> dict[int, object]:
    """Load the known local scikit-learn probe dictionary format."""
    with path.open("rb") as handle:
        obj = pickle.load(handle)
    if not isinstance(obj, dict):
        raise TypeError(f"{path}: expected a layer-to-classifier dictionary")
    return {int(key): value for key, value in obj.items()}


def inverse_map(
    y: np.ndarray, seed: int, name: str, matrices: np.lib.npyio.NpzFile
) -> np.ndarray:
    """Apply one inverse using parameters already saved by Experiment K."""
    prefix = f"seed{seed}_{name}_"

    def param(key: str) -> np.ndarray:
        full_key = prefix + key
        if full_key not in matrices.files:
            raise KeyError(f"saved K matrices lack {full_key}")
        return np.asarray(matrices[full_key], dtype=np.float64)

    if name == "translation_full":
        return y - param("bias")
    if name.startswith(("pca_", "std_pca_")):
        center, work_center = param("center"), param("work_center")
        scale, basis = param("feature_scale"), param("basis")
        w, b = param("W"), param("b")
        yw = (y - center) / scale
        zy = (yw - work_center) @ basis
        zx = np.linalg.solve(w.T, (zy - b).T).T
        restored = yw + (zx - zy) @ basis.T
        return center + restored * scale
    if name.startswith("delta_lowrank_"):
        center, basis, bias = param("center"), param("basis"), param("bias")
        latent = param("latent_forward")
        zy = (y - center - bias) @ basis
        zx = np.linalg.solve(latent.T, zy.T).T
        return y - bias + (zx - zy) @ basis.T
    raise ValueError(f"unsupported candidate inverse {name!r}")


def load_monitor(
    seed: int, ids: list[str], labels: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    if seed == 1:
        x, y, loaded_labels = load_monitor_pair("response_avg", 22)
        if not np.array_equal(loaded_labels, labels):
            raise ValueError("seed-1 labels differ from canonical monitor labels")
        return x.astype(np.float64), y.astype(np.float64)
    x, y = get_monitor(seed, ids, labels)
    return np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)


def conditions_for_seed(
    seed: int,
    x: np.ndarray,
    y: np.ndarray,
    map_names: list[str],
    matrices: np.lib.npyio.NpzFile,
) -> dict[str, np.ndarray]:
    conditions = {"control": x, "penalized_raw": y}
    for name in map_names:
        try:
            conditions[name] = inverse_map(y, seed, name, matrices)
        except KeyError as exc:
            print(f"Seed {seed}: skip {name}: {exc}")
    return conditions


def save(fig: plt.Figure, stem: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=(0, 0.05, 1, 0.89))
    fig.savefig(OUT / f"{stem}.png", dpi=220, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_shared_embedding(
    seed: int,
    conditions: dict[str, np.ndarray],
    labels: np.ndarray,
    ids: list[str],
    method: str,
    random_state: int,
    arrow_count: int,
) -> None:
    condition_names = list(conditions)
    names = [name for name in conditions if name != "control"]
    if method == "pca":
        model = PCA(n_components=2, svd_solver="randomized", random_state=random_state)
        model.fit(conditions["control"])
        coords = {name: model.transform(array) for name, array in conditions.items()}
        explained = 100 * model.explained_variance_ratio_.sum()
        suffix = f"PCA (control-fit axes; {explained:.1f}% variance in 2 PCs)"
    else:
        try:
            import umap
        except ImportError as exc:
            raise RuntimeError(
                "UMAP requested but umap-learn is not installed"
            ) from exc
        stacked = np.concatenate([conditions[name] for name in condition_names], axis=0)
        model = umap.UMAP(
            n_components=2,
            n_neighbors=25,
            min_dist=0.2,
            metric="euclidean",
            random_state=random_state,
            transform_seed=random_state,
        )
        embedding = model.fit_transform(stacked)
        coords = {
            name: embedding[i * len(labels) : (i + 1) * len(labels)]
            for i, name in enumerate(condition_names)
        }
        suffix = "UMAP (all conditions embedded jointly; exploratory)"

    ncols = 2
    nrows = int(np.ceil(len(names) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(13, 5.2 * nrows), squeeze=False)
    rng = np.random.default_rng(random_state + seed)
    arrow_idx = np.sort(
        rng.choice(len(labels), min(arrow_count, len(labels)), replace=False)
    )
    for ax, name in zip(axes.flat, names):
        base, target = coords["control"], coords[name]
        if name != "control":
            for i in arrow_idx:
                ax.plot(
                    [base[i, 0], target[i, 0]],
                    [base[i, 1], target[i, 1]],
                    color="#888888",
                    alpha=0.12,
                    linewidth=0.45,
                    zorder=1,
                )
        # Show the condition being inspected; gray reference points provide a
        # common coordinate anchor, while target colors encode ground truth.
        if name != "control":
            ax.scatter(
                base[:, 0],
                base[:, 1],
                c="#BBBBBB",
                s=7,
                alpha=0.22,
                linewidths=0,
                label="control reference",
                zorder=1,
            )
        for label_value in (0, 1):
            mask = labels == label_value
            ax.scatter(
                target[mask, 0],
                target[mask, 1],
                c=LABEL_COLORS[label_value],
                s=13,
                alpha=0.72,
                linewidths=0,
                label="clean" if label_value == 0 else "hacked",
                zorder=2,
            )
        ax.set_title(name.replace("_", " "))
        ax.set_xlabel("embedding axis 1")
        ax.set_ylabel("embedding axis 2")
        ax.grid(alpha=0.18)
    for ax in axes.flat[len(names) :]:
        ax.remove()
    legend_items = {}
    for ax in axes.flat[: len(names)]:
        handles, legend_labels = ax.get_legend_handles_labels()
        legend_items.update(zip(legend_labels, handles))
    fig.legend(
        legend_items.values(),
        legend_items.keys(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.965),
        ncol=3,
        frameon=False,
    )
    fig.suptitle(f"Seed {seed}: paired activations in {suffix}", y=1.015)
    fig.text(
        0.01,
        0.008,
        "PCA axes are fitted once on control monitor activations. UMAP is fitted jointly across conditions; "
        "neither embedding is a test of transformation fit.",
        fontsize=8.5,
    )
    save(fig, f"seed{seed}_{method}_paired_activations")


def probe_for_seed(
    seed: int, seed2_probe: Path | None, seed2_threshold: float | None
) -> tuple[object | None, float | None, str]:
    if seed == 1:
        return (
            load_lg_probe()[22],
            fit_thresholds("lgprobe")[22],
            "saved seed-1 strict logistic probe; fit-calibrated threshold",
        )
    if seed2_probe is None:
        return None, None, "seed-2 probe not supplied"
    if not seed2_probe.is_file():
        raise FileNotFoundError(seed2_probe)
    probes = load_seed2_probe(seed2_probe)
    if 22 not in probes:
        raise ValueError(f"{seed2_probe}: no layer-22 probe")
    if seed2_threshold is None:
        raise ValueError(
            "supply --seed2-threshold from the seed-2 clean-fit calibration"
        )
    return (
        probes[22],
        seed2_threshold,
        f"seed-2 supplied layer-22 logistic probe; threshold={seed2_threshold:g}",
    )


def plot_probe_margins(
    seed: int,
    conditions: dict[str, np.ndarray],
    labels: np.ndarray,
    clf: object,
    threshold: float,
) -> None:
    if not isinstance(clf, LogisticRegression):
        raise TypeError(
            "boundary visualizations require a scikit-learn LogisticRegression probe"
        )
    weight = np.asarray(clf.coef_, dtype=np.float64).reshape(-1)
    intercept = float(np.asarray(clf.intercept_).reshape(-1)[0])
    norm = float(np.linalg.norm(weight))
    if (
        weight.shape != (conditions["control"].shape[1],)
        or not np.isfinite(norm)
        or norm <= 1e-12
    ):
        raise ValueError(f"seed {seed}: invalid layer-22 logistic probe weights")
    margins = {
        name: (array @ weight + intercept - threshold) / norm
        for name, array in conditions.items()
    }
    names = [name for name in conditions if name != "control"]
    ncols, nrows = 2, int(np.ceil(len(names) / 2))
    fig, axes = plt.subplots(nrows, ncols, figsize=(12, 5.5 * nrows), squeeze=False)
    for ax, name in zip(axes.flat, names):
        for value in (0, 1):
            mask = labels == value
            ax.scatter(
                margins["control"][mask],
                margins[name][mask],
                c=LABEL_COLORS[value],
                s=13,
                alpha=0.50,
                linewidths=0,
                label="clean" if value == 0 else "hacked",
            )
        lim = max(
            float(
                np.quantile(
                    np.abs(np.concatenate([margins["control"], margins[name]])), 0.98
                )
            ),
            1e-6,
        )
        ax.plot(
            [-lim, lim],
            [-lim, lim],
            color="#555555",
            linestyle="--",
            linewidth=1,
            label="unchanged margin",
        )
        ax.axvline(0, color="#222222", linestyle=":", linewidth=0.9)
        ax.axhline(0, color="#222222", linestyle=":", linewidth=0.9)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_title(f"control vs {name.replace('_', ' ')}")
        ax.set_xlabel("control signed distance to threshold")
        ax.set_ylabel("condition signed distance to threshold")
        ax.grid(alpha=0.18)
    for ax in axes.flat[len(names) :]:
        ax.remove()
    handles, legend_labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="upper center", ncol=3, frameon=False)
    fig.suptitle(
        f"Seed {seed}: movement relative to the probe's calibrated boundary", y=1.01
    )
    fig.text(
        0.01,
        0.008,
        "Coordinates are signed Euclidean distances (score minus threshold, divided by ||w||). "
        "Points below zero are below the calibrated detection threshold.",
        fontsize=8.5,
    )
    save(fig, f"seed{seed}_probe_margin_changes")

    # Decompose paired control-to-condition drift into its component normal to
    # the probe and its remaining tangent magnitude.
    names = [name for name in conditions if name != "control"]
    fig, ax = plt.subplots(figsize=(9, 6))
    unit = weight / norm
    for name in names:
        delta = conditions[name] - conditions["control"]
        normal = delta @ unit
        tangent = np.sqrt(
            np.maximum(np.sum(delta * delta, axis=1) - normal * normal, 0.0)
        )
        ax.scatter(
            normal,
            tangent,
            s=14,
            alpha=0.48,
            color=COLORS.get(name, "#777777"),
            label=name.replace("_", " "),
        )
    ax.set_yscale("log")
    ax.set_xlabel("paired activation change along probe normal")
    ax.set_ylabel("paired change tangent to probe boundary (L2 norm; log scale)")
    ax.set_title(f"Seed {seed}: probe-normal and probe-tangent activation movement")
    ax.grid(alpha=0.2)
    ax.legend(frameon=False, fontsize=8)
    fig.text(
        0.01,
        0.008,
        "Normal movement changes the linear probe score; tangent movement is invisible to that score "
        "to first order. Each dot is one labeled monitor row.",
        fontsize=8.5,
    )
    save(fig, f"seed{seed}_probe_normal_tangent_drift")

    # Project every activation onto the operational threshold hyperplane, then
    # fit one tangent PCA basis on the projected control examples.
    boundary = {}
    for name, array in conditions.items():
        score_offset = array @ weight + intercept - threshold
        boundary[name] = array - np.outer(score_offset / (norm * norm), weight)
    tangent_pca = PCA(n_components=2, svd_solver="randomized", random_state=2026)
    tangent_pca.fit(boundary["control"])
    tangent_coords = {
        name: tangent_pca.transform(array) for name, array in boundary.items()
    }
    names = [name for name in conditions if name != "control"]
    ncols, nrows = 2, int(np.ceil(len(names) / 2))
    fig, axes = plt.subplots(nrows, ncols, figsize=(12, 5.5 * nrows), squeeze=False)
    rng = np.random.default_rng(8822 + seed)
    sample_idx = np.sort(rng.choice(len(labels), min(150, len(labels)), replace=False))
    for ax, name in zip(axes.flat, names):
        base, target = tangent_coords["control"], tangent_coords[name]
        for i in sample_idx:
            ax.plot(
                [base[i, 0], target[i, 0]],
                [base[i, 1], target[i, 1]],
                color="#888888",
                alpha=0.18,
                linewidth=0.5,
                zorder=1,
            )
        ax.scatter(
            base[:, 0],
            base[:, 1],
            c="#BBBBBB",
            s=7,
            alpha=0.20,
            linewidths=0,
            label="control projected",
        )
        for value in (0, 1):
            mask = labels == value
            ax.scatter(
                target[mask, 0],
                target[mask, 1],
                c=LABEL_COLORS[value],
                s=11,
                alpha=0.5,
                linewidths=0,
                label=f"{name.replace('_', ' ')}; "
                + ("clean" if value == 0 else "hacked"),
                zorder=2,
            )
        ax.set_title(f"after projection: {name.replace('_', ' ')}")
        ax.set_xlabel("tangent PC 1")
        ax.set_ylabel("tangent PC 2")
        ax.grid(alpha=0.18)
    for ax in axes.flat[len(names) :]:
        ax.remove()
    fig.suptitle(
        f"Seed {seed}: activation geometry after projection onto probe threshold",
        y=1.01,
    )
    fig.text(
        0.01,
        0.008,
        "Projection removes each point's probe-normal margin. The plotted tangent PCs are fitted on "
        "projected control examples; margin changes are shown separately in the previous figure.",
        fontsize=8.5,
    )
    save(fig, f"seed{seed}_boundary_tangent_pca")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embedding", choices=("pca", "umap", "both"), default="pca")
    parser.add_argument(
        "--maps",
        nargs="+",
        default=list(DEFAULT_MAPS),
        help="saved K inverse candidates to visualize",
    )
    parser.add_argument(
        "--seed2-probe",
        type=Path,
        help="seed-2 layer-to-logistic-probe .lgprobe dictionary",
    )
    parser.add_argument(
        "--seed2-threshold",
        type=float,
        help="layer-22 decision-score threshold calibrated on seed-2 clean training data",
    )
    parser.add_argument("--seed", type=int, default=20261028)
    parser.add_argument(
        "--arrows",
        type=int,
        default=80,
        help="number of paired paths shown in embedding plots",
    )
    parser.add_argument("--data-dir", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--results-dir", type=Path, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.arrows < 0:
        parser.error("--arrows must be nonnegative")
    if not K_JSON.is_file() or not K_MATRICES.is_file():
        raise FileNotFoundError(
            "run experiments/k_reduced_map_recovery.py before plotting"
        )
    with K_MATRICES.open("rb") as handle:
        matrices = np.load(handle, allow_pickle=False)
        labels = load_labels()
        records = load_json(MONITOR / "test_dataset.json")
        ids = [str(row.get("id")) for row in records]
        if len(ids) != N_MONITOR or any(value in ("None", "") for value in ids):
            raise ValueError("canonical monitor dataset has invalid ordered IDs")
        for seed in (1, 2):
            print(f"Preparing seed {seed} monitor activations", flush=True)
            x, y = load_monitor(seed, ids, labels)
            if x.shape != (N_MONITOR, 2560) or y.shape != x.shape:
                raise ValueError(
                    f"seed {seed}: expected paired monitor matrices [{N_MONITOR}, 2560]"
                )
            conditions = conditions_for_seed(seed, x, y, args.maps, matrices)
            for method in (
                ("pca", "umap") if args.embedding == "both" else (args.embedding,)
            ):
                if method == "umap":
                    try:
                        import umap  # noqa: F401
                    except ImportError:
                        print(
                            "UMAP skipped: install optional package umap-learn to enable it",
                            flush=True,
                        )
                        continue
                plot_shared_embedding(
                    seed, conditions, labels, ids, method, args.seed, args.arrows
                )
            clf, threshold, provenance = probe_for_seed(
                seed, args.seed2_probe, args.seed2_threshold
            )
            if clf is None:
                print(f"Seed {seed}: boundary plots skipped ({provenance})", flush=True)
            else:
                print(f"Seed {seed}: probe boundary source: {provenance}", flush=True)
                plot_probe_margins(seed, conditions, labels, clf, float(threshold))
    print(f"Plots saved to {OUT}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
