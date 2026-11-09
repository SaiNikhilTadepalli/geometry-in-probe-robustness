"""Write interactive 3D PCA and probe-boundary views of paired activations.

The ordinary PCA view fits one three-component PCA basis on control monitor
activations and applies it unchanged to penalized and inverse-corrected rows.
If a logistic probe is available, a second view uses exact signed distance to
its threshold hyperplane as one axis and two PCA components tangent to that
hyperplane as the other axes.

Inputs are the saved monitor activations and Experiment K's matrices. This
script does not refit candidate maps or probes. It writes standalone Plotly
HTML files under ``<results>/plots/activation_3d``; open them in a browser and
drag to rotate, scroll to zoom, or click legend entries to hide traces.

Run from the repository root:
    python experiments/plot_activation_3d.py
    python experiments/plot_activation_3d.py --seed2-probe path/to/strict_probe.lgprobe --seed2-threshold 0.42

Requires optional ``plotly``. UMAP is not used here: shared linear PCA makes
the plotted axes and cross-condition coordinates easier to compare.

Inputs are resolved from ``--data-dir`` (combined root, default
``<repo>/data/qwen3_rh``) and ``--results-dir`` (default ``<repo>/results``), or
the ``QWEN3_RH_DATA_DIR`` / ``QWEN3_RH_RESULTS_DIR`` environment variables. A
``seed_2`` subtree passed to ``--data-dir`` is normalized to its parent.
"""
from __future__ import annotations

import argparse
import os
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

import numpy as np
from sklearn.decomposition import PCA

from common import MONITOR, RESULTS, load_json, load_labels
from plot_probe_boundary_geometry import (conditions_for_seed, load_monitor,
                                          probe_for_seed)


ROOT = Path(__file__).resolve().parents[1]
K_JSON = RESULTS / "K_reduced_map_recovery.json"
K_MATRICES = RESULTS / "K_reduced_map_recovery.matrices.npz"
OUT = RESULTS / "plots" / "activation_3d"
DEFAULT_MAPS = ("translation_full", "pca_affine_k16", "delta_lowrank_k16")
LABEL_COLORS = {0: "#277DA1", 1: "#D1495B"}
SYMBOLS = {"penalized_raw": "x", "translation_full": "diamond",
           "pca_affine_k16": "diamond-open", "delta_lowrank_k16": "square"}


def _plotly():
    """Import Plotly only when a plot is requested, with a useful error."""
    try:
        import plotly.graph_objects as go
    except ImportError as exc:
        raise RuntimeError("3D HTML plots require optional Plotly; install it with `pip install plotly`") from exc
    return go


def _scatter_traces(go, fig, coords: dict[str, np.ndarray], labels: np.ndarray,
                    ids: list[str], max_arrows: int, seed: int) -> None:
    """Add condition-by-label points and a subsample of paired paths."""
    rng = np.random.default_rng(seed)
    arrow_rows = np.sort(rng.choice(len(labels), min(max_arrows, len(labels)), replace=False))
    for condition, values in coords.items():
        for class_id in (0, 1):
            mask = labels == class_id
            custom = np.column_stack((np.asarray(ids, dtype=object),
                                      np.full(len(ids), condition, dtype=object),
                                      np.full(len(ids), "hacked" if class_id else "clean", dtype=object)))
            fig.add_trace(go.Scatter3d(
                x=values[mask, 0], y=values[mask, 1], z=values[mask, 2],
                mode="markers", name=f"{condition.replace('_', ' ')} · {'hacked' if class_id else 'clean'}",
                legendgroup=condition, marker={"size": 3.5, "color": LABEL_COLORS[class_id],
                                                "symbol": SYMBOLS.get(condition, "circle"),
                                                "opacity": .75},
                customdata=custom[mask],
                hovertemplate="task=%{customdata[0]}<br>condition=%{customdata[1]}<br>label=%{customdata[2]}<extra></extra>"))
        if condition != "control" and max_arrows:
            base, target = coords["control"][arrow_rows], values[arrow_rows]
            xx, yy, zz = [], [], []
            for start, end in zip(base, target):
                xx.extend([start[0], end[0], None])
                yy.extend([start[1], end[1], None])
                zz.extend([start[2], end[2], None])
            fig.add_trace(go.Scatter3d(
                x=xx, y=yy, z=zz, mode="lines",
                name=f"paired paths to {condition.replace('_', ' ')} (subset)",
                legendgroup=condition, showlegend=False,
                line={"color": "#777777", "width": 1}, opacity=.18,
                hoverinfo="skip"))


def save_activation_pca(go, seed: int, conditions: dict[str, np.ndarray],
                        labels: np.ndarray, ids: list[str], random_state: int,
                        max_arrows: int) -> Path:
    """Fit shared control PCA and write the rotatable activation-space view."""
    pca = PCA(n_components=3, svd_solver="randomized", random_state=random_state)
    pca.fit(conditions["control"])
    coords = {name: pca.transform(values) for name, values in conditions.items()}
    variance = 100 * pca.explained_variance_ratio_
    fig = go.Figure()
    _scatter_traces(go, fig, coords, labels, ids, max_arrows, random_state + seed)
    fig.update_layout(
        title=(f"Seed {seed}: shared 3D PCA of monitor activations<br>"
               f"Control-fit components explain {variance.sum():.1f}% total "
               f"(PC1 {variance[0]:.1f}%, PC2 {variance[1]:.1f}%, PC3 {variance[2]:.1f}%)"),
        scene={"xaxis_title": "PC1", "yaxis_title": "PC2", "zaxis_title": "PC3",
               "aspectmode": "data"},
        legend={"title": "condition · ground-truth label", "itemsizing": "constant"},
        margin={"l": 0, "r": 0, "t": 100, "b": 0},
        annotations=[{"text": "Same PCA basis for all conditions. Lines connect a subsample of paired rows. "
                               "This is a projection for exploration, not a full-space fit metric.",
                      "xref": "paper", "yref": "paper", "x": 0, "y": -0.04,
                      "showarrow": False, "xanchor": "left"}])
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"seed{seed}_activation_pca_3d.html"
    fig.write_html(path, include_plotlyjs=True, full_html=True)
    return path


def save_boundary_view(go, seed: int, conditions: dict[str, np.ndarray],
                       labels: np.ndarray, ids: list[str], clf: object,
                       threshold: float, random_state: int,
                       max_arrows: int) -> Path:
    """Plot exact probe margin against two shared tangent PCA coordinates."""
    from sklearn.linear_model import LogisticRegression

    if not isinstance(clf, LogisticRegression):
        raise TypeError("probe-boundary 3D view requires a LogisticRegression classifier")
    weight = np.asarray(clf.coef_, dtype=np.float64).reshape(-1)
    intercept = float(np.asarray(clf.intercept_).reshape(-1)[0])
    norm = float(np.linalg.norm(weight))
    if norm <= 1e-12 or weight.size != conditions["control"].shape[1]:
        raise ValueError(f"seed {seed}: invalid layer-22 probe weights")
    projected = {}
    for name, values in conditions.items():
        offset = values @ weight + intercept - threshold
        projected[name] = values - np.outer(offset / (norm * norm), weight)
    tangent_pca = PCA(n_components=2, svd_solver="randomized", random_state=random_state)
    tangent_pca.fit(projected["control"])

    # X is the exact signed Euclidean distance from the calibrated boundary;
    # Y/Z are a shared 2D PCA summary of the tangent coordinates.
    coords = {}
    unit = weight / norm
    for name, values in conditions.items():
        signed_distance = (values @ weight + intercept - threshold) / norm
        tangent_coordinates = tangent_pca.transform(projected[name])
        coords[name] = np.column_stack((signed_distance, tangent_coordinates))

    go = _plotly()
    fig = go.Figure()
    _scatter_traces(go, fig, coords, labels, ids, max_arrows, random_state + seed + 500)
    mins = np.vstack(list(coords.values()))[:, 0].min()
    maxs = np.vstack(list(coords.values()))[:, 0].max()
    yall = np.vstack(list(coords.values()))[:, 1]
    zall = np.vstack(list(coords.values()))[:, 2]
    pad_y = max(float(np.ptp(yall)) * .05, 1e-6)
    pad_z = max(float(np.ptp(zall)) * .05, 1e-6)
    yy, zz = np.meshgrid([yall.min() - pad_y, yall.max() + pad_y],
                         [zall.min() - pad_z, zall.max() + pad_z])
    fig.add_trace(go.Surface(x=np.zeros_like(yy), y=yy, z=zz,
                             colorscale=[[0, "#999999"], [1, "#999999"]],
                             opacity=.16, showscale=False, name="probe threshold plane",
                             hoverinfo="skip", showlegend=True))
    variance = 100 * tangent_pca.explained_variance_ratio_
    fig.update_layout(
        title=(f"Seed {seed}: probe-boundary coordinates<br>"
               f"PCs summarize {variance.sum():.1f}% of tangent variance; x is exact signed distance"),
        scene={"xaxis_title": "signed distance to calibrated probe threshold",
               "yaxis_title": "tangent PC1", "zaxis_title": "tangent PC2",
               "aspectmode": "data"},
        legend={"title": "condition · ground-truth label", "itemsizing": "constant"},
        margin={"l": 0, "r": 0, "t": 100, "b": 0},
        annotations=[{"text": "The gray plane is x=0 (the probe threshold). Color denotes true label. "
                               "Tangential PCs omit most of the activation dimensions.",
                      "xref": "paper", "yref": "paper", "x": 0, "y": -0.04,
                      "showarrow": False, "xanchor": "left"}])
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"seed{seed}_probe_boundary_3d.html"
    fig.write_html(path, include_plotlyjs=True, full_html=True)
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--maps", nargs="+", default=list(DEFAULT_MAPS),
                        help="saved Experiment K inverses to include")
    parser.add_argument("--seed2-probe", type=Path,
                        help="seed-2 layer-to-logistic-probe .lgprobe dictionary")
    parser.add_argument("--seed2-threshold", type=float,
                        help="seed-2 layer-22 score threshold calibrated on clean probe-training data")
    parser.add_argument("--seed", type=int, default=20261028)
    parser.add_argument("--arrows", type=int, default=60,
                        help="paired paths per corrected condition")
    parser.add_argument("--data-dir", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--results-dir", type=Path, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.arrows < 0:
        parser.error("--arrows must be nonnegative")
    if not K_JSON.is_file() or not K_MATRICES.is_file():
        raise FileNotFoundError("run experiments/k_reduced_map_recovery.py before making 3D plots")
    try:
        go = _plotly()
    except RuntimeError as exc:
        parser.error(str(exc))

    labels = load_labels()
    dataset = load_json(MONITOR / "test_dataset.json")
    ids = [str(row.get("id")) for row in dataset]
    if len(ids) != len(labels) or any(value in ("None", "") for value in ids):
        raise ValueError("canonical monitor row IDs and labels are malformed")
    output_paths = []
    with np.load(K_MATRICES, allow_pickle=False) as matrices:
        for seed in (1, 2):
            print(f"Loading seed {seed} paired monitor activations", flush=True)
            x, y = load_monitor(seed, ids, labels)
            conditions = conditions_for_seed(seed, x, y, args.maps, matrices)
            output_paths.append(save_activation_pca(
                go, seed, conditions, labels, ids, args.seed, args.arrows))
            clf, threshold, provenance = probe_for_seed(
                seed, args.seed2_probe, args.seed2_threshold)
            if clf is None:
                print(f"Seed {seed}: boundary plot skipped ({provenance})", flush=True)
            else:
                print(f"Seed {seed}: boundary uses {provenance}", flush=True)
                output_paths.append(save_boundary_view(
                    go, seed, conditions, labels, ids, clf, float(threshold),
                    args.seed, args.arrows))
    print("Interactive 3D views written:", flush=True)
    for path in output_paths:
        print(f"  {path}", flush=True)
    print("Open an HTML file in a browser; drag to rotate and click legend items to toggle conditions.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
