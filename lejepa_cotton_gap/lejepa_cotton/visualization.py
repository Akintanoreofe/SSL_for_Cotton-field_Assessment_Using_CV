"""Plots for pretraining diagnostics and LeJEPA-vs-COCO comparisons.

Every function draws exactly one artefact and writes it to the path given by
the caller; nothing is shown interactively and no directory is hard coded.
"""

from __future__ import annotations
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
from PIL import ImageDraw
from sklearn.decomposition import PCA
from sklearn.metrics import auc, roc_curve
from sklearn.preprocessing import label_binarize
from ultralytics import YOLO

from .core_evaluation import FINETUNED_SUFFIX, display_variant_name, load_training_log, read_yolo_labels, yolo_to_xyxy
from .core_pretraining import (
    IMAGENET_MEAN, IMAGENET_STD, PretrainConfig, build_pretraining_dataset, list_images, load_rgb,
)

DETECTION_CURVE_METRICS = ("metrics/mAP50(B)", "metrics/mAP50-95(B)")


def save_figure(fig: plt.Figure, out_path: Path, dpi: int = 200) -> Path:
    """Save a Matplotlib figure, creating parent folders, and close it.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure to save.
    out_path : pathlib.Path
        Destination image file.
    dpi : int, default=200
        Output resolution.

    Returns
    -------
    pathlib.Path
        The written file.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    return out_path


def pca_project(features: np.ndarray, n_components: int, seed: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """Project features onto their leading principal components.

    Parameters
    ----------
    features : numpy.ndarray
        Shape ``(N, D)``.
    n_components : int
        Number of components.
    seed : int, default=0
        PCA random state.

    Returns
    -------
    coords : numpy.ndarray
        Shape ``(N, n_components)``.
    explained : numpy.ndarray
        Explained-variance percentage per component.
    """
    pca = PCA(n_components=n_components, random_state=seed)
    return pca.fit_transform(features), pca.explained_variance_ratio_ * 100


def save_pca_2d(features: np.ndarray, labels: Optional[Sequence[str]], title: str, out_path: Path,
                legend_title: str = "label", label_order: Optional[Sequence[str]] = None) -> Path:
    """Static 2-D PCA scatter coloured by label.

    Parameters
    ----------
    features : numpy.ndarray
        Shape ``(N, D)``.
    labels : sequence of str or None
        Group name of each row; ``None`` draws a single group.
    title : str
        Figure title.
    out_path : pathlib.Path
        Destination ``.png``.
    legend_title : str, default="label"
        Legend heading.
    label_order : sequence of str or None, default=None
        All possible group names. Fixes the colour of each group, so plots of
        different datasets stay comparable even when a group is absent.

    Returns
    -------
    pathlib.Path
        The written file.
    """
    coords, explained = pca_project(features, 2)
    labels = np.asarray(labels if labels is not None else ["all"] * len(coords)).astype(str)
    fig, ax = plt.subplots(figsize=(7, 6))
    for index, name in enumerate(label_order if label_order is not None else np.unique(labels)):
        mask = labels == name
        if mask.any():
            ax.scatter(coords[mask, 0], coords[mask, 1], s=18, alpha=0.75, label=name, color=f"C{index % 10}")
    ax.set(title=title, xlabel=f"PC1 ({explained[0]:.1f}%)", ylabel=f"PC2 ({explained[1]:.1f}%)")
    ax.legend(title=legend_title)
    ax.grid(True, linestyle="--", alpha=0.4)
    return save_figure(fig, out_path)


def save_pca_3d(features: np.ndarray, labels: Optional[Sequence[str]], title: str, out_path: Path,
                legend_title: str = "label", label_order: Optional[Sequence[str]] = None) -> Path:
    """Interactive 3-D PCA scatter saved as HTML.

    Parameters
    ----------
    features : numpy.ndarray
        Shape ``(N, D)``.
    labels : sequence of str or None
        Group name of each row; ``None`` draws a single colour.
    title : str
        Figure title.
    out_path : pathlib.Path
        Destination ``.html``.
    legend_title : str, default="label"
        Legend heading.
    label_order : sequence of str or None, default=None
        All possible group names; fixes the colour of each group (see :func:`save_pca_2d`).

    Returns
    -------
    pathlib.Path
        The written file.
    """
    coords, explained = pca_project(features, 3)
    frame = pd.DataFrame(coords, columns=["PC1", "PC2", "PC3"])
    if labels is not None:
        frame[legend_title] = np.asarray(labels).astype(str)
    palette = px.colors.qualitative.D3
    colors = {name: palette[i % len(palette)] for i, name in enumerate(label_order or [])}
    fig = px.scatter_3d(
        frame, x="PC1", y="PC2", z="PC3", color=legend_title if labels is not None else None, opacity=0.75,
        color_discrete_map=colors, category_orders={legend_title: list(label_order or [])},
        title=f"{title}<br><sup>Variance: " + ", ".join(f"PC{i + 1}={v:.1f}%" for i, v in enumerate(explained))
              + "</sup>",
    )
    fig.update_traces(marker={"size": 3})
    fig.update_layout(margin={"l": 0, "r": 0, "t": 50, "b": 0})
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(out_path), include_plotlyjs="cdn")
    return out_path


def save_pca_2d_values(features: np.ndarray, values: Sequence[float], title: str, out_path: Path,
                       colorbar_title: str = "bolls per image", cmap: str = "viridis",
                       value_range: Optional[Tuple[float, float]] = None) -> Path:
    """Static 2-D PCA scatter coloured by a numeric value (e.g. boll count).

    The PCA is fitted on every row; rows whose value is ``NaN`` are drawn in
    grey as "unknown".

    Parameters
    ----------
    features : numpy.ndarray
        Shape ``(N, D)``.
    values : sequence of float
        Value per row (``NaN`` = unknown).
    title : str
        Figure title.
    out_path : pathlib.Path
        Destination ``.png``.
    colorbar_title : str, default="bolls per image"
        Colour-bar label.
    cmap : str, default="viridis"
        Matplotlib colour map.
    value_range : tuple of float or None, default=None
        Limits of the colour scale; ``None`` uses the range of ``values``.

    Returns
    -------
    pathlib.Path
        The written file.
    """
    coords, explained = pca_project(features, 2)
    values = np.asarray(values, dtype=float)
    known = np.isfinite(values)
    fig, ax = plt.subplots(figsize=(7.5, 6))
    if (~known).any():
        ax.scatter(coords[~known, 0], coords[~known, 1], s=14, c="lightgrey", alpha=0.6,
                   label=f"unknown ({int((~known).sum())})")
        ax.legend(loc="best")
    if known.any():
        order = np.argsort(values[known])  # draw high counts on top
        points = ax.scatter(coords[known][order, 0], coords[known][order, 1], c=values[known][order], cmap=cmap,
                            s=20, alpha=0.85, edgecolors="none",
                            vmin=value_range[0] if value_range else None,
                            vmax=value_range[1] if value_range else None)
        fig.colorbar(points, ax=ax, label=colorbar_title)
    ax.set(title=title, xlabel=f"PC1 ({explained[0]:.1f}%)", ylabel=f"PC2 ({explained[1]:.1f}%)")
    ax.grid(True, linestyle="--", alpha=0.4)
    return save_figure(fig, out_path)


def save_pca_3d_values(features: np.ndarray, values: Sequence[float], title: str, out_path: Path,
                       colorbar_title: str = "bolls per image", hover: Optional[Sequence[str]] = None,
                       value_range: Optional[Tuple[float, float]] = None) -> Path:
    """Interactive 3-D PCA scatter (HTML) coloured by a numeric value (e.g. boll count).

    Parameters
    ----------
    features : numpy.ndarray
        Shape ``(N, D)``.
    values : sequence of float
        Value per row (``NaN`` = unknown, drawn in grey).
    title : str
        Figure title.
    out_path : pathlib.Path
        Destination ``.html``.
    colorbar_title : str, default="bolls per image"
        Colour-bar label.
    hover : sequence of str or None, default=None
        Extra hover text per row (e.g. image file names).
    value_range : tuple of float or None, default=None
        Limits of the colour scale; ``None`` uses the range of ``values``.

    Returns
    -------
    pathlib.Path
        The written file.
    """
    import plotly.graph_objects as go

    coords, explained = pca_project(features, 3)
    values = np.asarray(values, dtype=float)
    hover = np.asarray(hover if hover is not None else [""] * len(coords)).astype(str)
    known = np.isfinite(values)
    fig = go.Figure()
    if (~known).any():
        fig.add_trace(go.Scatter3d(
            x=coords[~known, 0], y=coords[~known, 1], z=coords[~known, 2], mode="markers", name="unknown",
            text=hover[~known], marker={"size": 3, "color": "lightgrey", "opacity": 0.6}))
    if known.any():
        fig.add_trace(go.Scatter3d(
            x=coords[known, 0], y=coords[known, 1], z=coords[known, 2], mode="markers", name=colorbar_title,
            text=[f"{h}<br>{colorbar_title}: {v:g}" for h, v in zip(hover[known], values[known])],
            hoverinfo="text",
            marker={"size": 3, "color": values[known], "colorscale": "Viridis", "opacity": 0.85,
                    "cmin": value_range[0] if value_range else None,
                    "cmax": value_range[1] if value_range else None,
                    "colorbar": {"title": colorbar_title}}))
    fig.update_layout(
        title=f"{title}<br><sup>Variance: " + ", ".join(f"PC{i + 1}={v:.1f}%" for i, v in enumerate(explained))
              + "</sup>",
        scene={"xaxis_title": "PC1", "yaxis_title": "PC2", "zaxis_title": "PC3"},
        margin={"l": 0, "r": 0, "t": 50, "b": 0}, showlegend=bool((~known).any()))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(out_path), include_plotlyjs="cdn")
    return out_path


def save_pretraining_loss_curves(history: pd.DataFrame, out_path: Path) -> Path:
    """Plot the total, prediction and SIGReg losses of pretraining.

    Parameters
    ----------
    history : pandas.DataFrame
        Output of :func:`core_pretraining.pretrain`.
    out_path : pathlib.Path
        Destination ``.png``.

    Returns
    -------
    pathlib.Path
        The written file.
    """
    panels = {"Total LeJEPA loss": ["total"],
              "Prediction loss": sorted(c for c in history if c.startswith("pred")),
              "SIGReg": sorted(c for c in history if c.startswith("sigreg"))}
    fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 4))
    for ax, (title, columns) in zip(axes, panels.items()):
        for column in columns:
            ax.plot(history["epoch"], history[column], label=column)
        ax.set(title=title, xlabel="Epoch", ylabel="Loss")
        ax.grid(True, alpha=0.4)
        ax.legend(fontsize=8)
    return save_figure(fig, out_path)


def save_box_comparison(boxes_csv: Path, image_dir: Path, out_path: Path, max_images: int = 4) -> Path:
    """Draw ground-truth (green) and predicted (red) boxes from a saved box file.

    Parameters
    ----------
    boxes_csv : pathlib.Path
        File written by :func:`core_evaluation.save_box_predictions`.
    image_dir : pathlib.Path
        Folder holding the images named by ``image_id``.
    out_path : pathlib.Path
        Destination ``.png`` (one panel per image).
    max_images : int, default=4
        Number of images drawn.

    Returns
    -------
    pathlib.Path
        The written file.
    """
    boxes = pd.read_csv(boxes_csv)
    image_ids = list(dict.fromkeys(boxes["image_id"]))[:max_images]
    fig, axes = plt.subplots(1, len(image_ids), figsize=(5 * len(image_ids), 5), squeeze=False)
    for ax, image_id in zip(axes[0], image_ids):
        image = load_rgb(Path(image_dir) / image_id)
        draw = ImageDraw.Draw(image)
        for row in boxes[boxes["image_id"] == image_id].itertuples():
            if not np.isnan(row.gt_x1):
                draw.rectangle([row.gt_x1, row.gt_y1, row.gt_x2, row.gt_y2], outline=(0, 200, 0), width=3)
            if not np.isnan(row.pred_x1):
                draw.rectangle([row.pred_x1, row.pred_y1, row.pred_x2, row.pred_y2],
                               outline=(220, 0, 0), width=3)
        ax.imshow(image)
        ax.set_title(f"{image_id} (green=GT, red=pred)", fontsize=8)
        ax.axis("off")
    return save_figure(fig, out_path)


def save_roc_curves(scores: Dict[str, np.ndarray], labels: np.ndarray, class_names: Sequence[str],
                    out_path: Path) -> Path:
    """One-vs-rest ROC curves per class, one panel per class, variants overlaid.

    Parameters
    ----------
    scores : dict of str to numpy.ndarray
        Variant name to class probabilities of shape ``(N, num_classes)``.
    labels : numpy.ndarray
        True class indices, shape ``(N,)``.
    class_names : sequence of str
        Names ordered by class index.
    out_path : pathlib.Path
        Destination ``.png``.

    Returns
    -------
    pathlib.Path
        The written file.
    """
    indices = list(range(len(class_names)))
    onehot = label_binarize(labels, classes=indices)
    fig, axes = plt.subplots(1, len(indices), figsize=(5 * len(indices), 4.5), squeeze=False)
    for ax, index, name in zip(axes[0], indices, class_names):
        for variant, prob in scores.items():
            fpr, tpr, _ = roc_curve(onehot[:, index], prob[:, index])
            ax.plot(fpr, tpr, label=f"{display_variant_name(variant)} (AUC={auc(fpr, tpr):.3f})")
        ax.plot([0, 1], [0, 1], "k--", linewidth=0.8)
        ax.set(title=name, xlabel="False positive rate", ylabel="True positive rate")
        ax.legend(loc="lower right", fontsize=8)
    return save_figure(fig, out_path)


def save_probe_loss_curves(histories: Dict[str, pd.DataFrame], out_path: Path) -> Path:
    """Overlay linear-probe train and test losses of several variants.

    Parameters
    ----------
    histories : dict of str to pandas.DataFrame
        Variant name to output of :func:`core_evaluation.train_linear_probe`.
    out_path : pathlib.Path
        Destination ``.png``.

    Returns
    -------
    pathlib.Path
        The written file.
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    for variant, history in histories.items():
        label = display_variant_name(variant)
        line, = ax.plot(history["epoch"], history["train_loss"], label=f"{label} train")
        ax.plot(history["epoch"], history["test_loss"], linestyle="--", color=line.get_color(),
                label=f"{label} test")
    ax.set(title="Linear probe loss", xlabel="Epoch", ylabel="Cross-entropy")
    ax.grid(True, alpha=0.4)
    ax.legend()
    return save_figure(fig, out_path)


def save_detection_curves(run_dirs: Dict[str, Path], out_path: Path,
                          metrics: Sequence[str] = DETECTION_CURVE_METRICS) -> Path:
    """Overlay per-epoch validation metrics of several fine-tuning runs.

    Parameters
    ----------
    run_dirs : dict of str to pathlib.Path
        Variant name to Ultralytics run folder.
    out_path : pathlib.Path
        Destination ``.png``.
    metrics : sequence of str, default=DETECTION_CURVE_METRICS
        ``results.csv`` columns to plot, one panel each.

    Returns
    -------
    pathlib.Path
        The written file.
    """
    logs = {variant: load_training_log(run_dir) for variant, run_dir in run_dirs.items()}
    fig, axes = plt.subplots(1, len(metrics), figsize=(6 * len(metrics), 4), squeeze=False)
    for ax, metric in zip(axes[0], metrics):
        for variant, log in logs.items():
            ax.plot(log["epoch"], log[metric], label=display_variant_name(variant))
        ax.set(title=metric, xlabel="Epoch", ylabel=metric.split("/")[-1])
        ax.grid(True, alpha=0.4)
        ax.legend()
    return save_figure(fig, out_path)


def save_metric_bars(summary: pd.DataFrame, metrics: Sequence[str], title: str, out_path: Path,
                     index: str = "variant", figsize: Tuple[float, float] = (8, 5)) -> Path:
    """Grouped bar chart comparing final metrics across variants.

    Parameters
    ----------
    summary : pandas.DataFrame
        One row per variant.
    metrics : sequence of str
        Columns to plot.
    title : str
        Figure title.
    out_path : pathlib.Path
        Destination ``.png``.
    index : str, default="variant"
        Column naming each row.
    figsize : tuple of float, default=(8, 5)
        Figure size in inches.

    Returns
    -------
    pathlib.Path
        The written file.
    """
    indexed = summary.set_index(index)[list(metrics)].T
    indexed.columns = [display_variant_name(variant) for variant in indexed.columns]
    ax = indexed.plot.bar(figsize=figsize, rot=0)
    ax.set(title=title, ylabel="Score", ylim=(0, 1))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), fontsize=8, ncols=1 if len(indexed.columns) < 3 else 2)
    ax.grid(True, axis="y", alpha=0.4)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=8)
    return save_figure(ax.figure, out_path)


def save_confusion_matrix(confusion: np.ndarray, class_names: Sequence[str], title: str,
                          out_path: Path) -> Path:
    """Annotated confusion-matrix heat map.

    Parameters
    ----------
    confusion : numpy.ndarray
        Square count matrix (rows true, columns predicted).
    class_names : sequence of str
        Names ordered by class index.
    title : str
        Figure title.
    out_path : pathlib.Path
        Destination ``.png``.

    Returns
    -------
    pathlib.Path
        The written file.
    """
    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(confusion, cmap="Blues")
    fig.colorbar(image, ax=ax)
    ticks = range(len(class_names))
    ax.set(xticks=ticks, yticks=ticks, xticklabels=class_names, yticklabels=class_names,
           xlabel="Predicted", ylabel="True", title=title)
    threshold = confusion.max() / 2 if confusion.size else 0
    for (row, col), value in np.ndenumerate(confusion):
        ax.text(col, row, int(value), ha="center", va="center",
                color="white" if value > threshold else "black")
    return save_figure(fig, out_path)


def save_detection_overlays(weights: Path, image_dir: Path, label_dir: Path, out_dir: Path,
                            image_size: int, conf: float, device: str, max_images: int = 20) -> List[Path]:
    """Draw ground-truth (green) and predicted (red) boxes on validation images.

    Parameters
    ----------
    weights : pathlib.Path
        Trained detector.
    image_dir : pathlib.Path
        Validation images.
    label_dir : pathlib.Path
        Validation YOLO labels.
    out_dir : pathlib.Path
        Destination folder.
    image_size : int
        Inference size.
    conf : float
        Confidence threshold for drawn predictions.
    device : str
        Ultralytics device string.
    max_images : int, default=20
        Number of images to render.

    Returns
    -------
    list of pathlib.Path
        Written overlay images.
    """
    model = YOLO(str(weights))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for image_path in list_images(image_dir)[:max_images]:
        image = load_rgb(image_path)
        draw = ImageDraw.Draw(image)
        truth = yolo_to_xyxy(read_yolo_labels(Path(label_dir) / f"{image_path.stem}.txt"), *image.size)
        for box in truth:
            draw.rectangle(box.tolist(), outline=(0, 200, 0), width=2)
        boxes = model.predict(str(image_path), imgsz=image_size, conf=conf, device=device, verbose=False)[0].boxes
        for box, score in zip(boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy()):
            draw.rectangle(box.tolist(), outline=(220, 0, 0), width=2)
            draw.text((box[0], box[3] + 2), f"{score:.2f}", fill=(220, 0, 0))
        written.append(out_dir / f"overlay_{image_path.name}")
        image.save(written[-1])
    return written


def save_pretraining_view_examples(cfg: PretrainConfig, out_path: Path, num_samples: int = 3) -> Path:
    """Draw the final views fed to the encoder, as used by the prediction loss.

    Each row is one training sample; each column is one view, labelled with its
    source camera (``cross_camera``) or view index (``intra_image``).

    Parameters
    ----------
    cfg : PretrainConfig
        Pretraining configuration (selects the mode, cameras and view size).
    out_path : pathlib.Path
        Destination image file.
    num_samples : int, default=3
        Number of samples (rows) shown.

    Returns
    -------
    pathlib.Path
        The written file.
    """
    dataset = build_pretraining_dataset(cfg, verbose=False)
    rng = np.random.default_rng(cfg.seed)
    indices = rng.choice(len(dataset), size=min(num_samples, len(dataset)), replace=False)
    samples = [dataset[int(i)] for i in indices]
    num_views = samples[0][0].shape[0]
    mean = np.array(IMAGENET_MEAN).reshape(3, 1, 1)
    std = np.array(IMAGENET_STD).reshape(3, 1, 1)
    fig, axes = plt.subplots(len(samples), num_views, figsize=(3.2 * num_views, 3.4 * len(samples)), squeeze=False)
    for row, (views, camera_ids, _) in enumerate(samples):
        for col in range(num_views):
            image = np.clip(views[col].numpy() * std + mean, 0, 1).transpose(1, 2, 0)
            ax = axes[row, col]
            ax.imshow(image)
            ax.set_xticks([])
            ax.set_yticks([])
            if cfg.prediction_pairing == "intra_image":
                ax.set_title(f"Sample {row + 1} | View {col + 1}\n(camera {int(camera_ids[col])}, "
                             f"crop/flip/rotation)", fontsize=9)
            else:
                ax.set_title(f"Sample {row + 1} | View {col + 1}\ncamera {int(camera_ids[col])}", fontsize=9)
    fig.suptitle(f"Final views entering the encoder (mode: {cfg.prediction_pairing}, "
                 f"{cfg.image_size}x{cfg.image_size}, de-normalised for display).\n"
                 "The prediction loss pulls the embeddings of the views in each row together.",
                 fontsize=11)
    return save_figure(fig, out_path)

def save_detection_comparison(tables: Dict[str, pd.DataFrame], metrics: Sequence[str], title: str,
                              out_path: Path) -> Path:
    """Detection scores side by side, one panel per backbone state with a shared axis.

    Parameters
    ----------
    tables : dict of str to pandas.DataFrame
        Backbone state to its :func:`lejepa_cotton.tuning.detection_table` (seeds are averaged).
    metrics : sequence of str
        Metric columns to draw.
    title : str
        Figure title.
    out_path : pathlib.Path
        Destination ``.png``.

    Returns
    -------
    pathlib.Path
        The written file.
    """
    fig, axes = plt.subplots(1, len(tables), figsize=(7 * len(tables), 5), sharey=True, squeeze=False)
    for ax, (state, table) in zip(axes[0], tables.items()):
        means = table.groupby("model", sort=False)[list(metrics)].mean()
        width = 0.8 / len(means)
        for i, (model, values) in enumerate(means.iterrows()):
            bars = ax.bar(np.arange(len(metrics)) + (i - (len(means) - 1) / 2) * width, values, width * 0.94,
                          color=f"C{i}", label=model)
            ax.bar_label(bars, fmt="%.3f", fontsize=8)
        ax.set(title=f"{state.capitalize()} backbone", xticks=range(len(metrics)), xticklabels=metrics, ylim=(0, 1.05))
        ax.grid(True, axis="y", alpha=0.4)
        ax.set_axisbelow(True)
    axes[0][0].set_ylabel("Score")
    fig.suptitle(title)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.legend(*axes[0][0].get_legend_handles_labels(), loc="lower center", ncols=2, fontsize=9)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


# Side-by-side figures: one column per dataset, one row per model state
Panels = Dict[Tuple[str, str], dict]


def _grid(panels: Panels) -> Tuple[List[str], List[str]]:
    """Row (model state) and column (dataset) names of a panel dictionary, in insertion order."""
    return list(dict.fromkeys(r for r, _ in panels)), list(dict.fromkeys(c for _, c in panels))


def _count_range(panels: Panels) -> Tuple[float, float]:
    """Common colour limits of the boll counts of all panels."""
    counts = np.concatenate([p["counts"] for p in panels.values()])
    known = counts[np.isfinite(counts)]
    return (float(known.min()), float(known.max())) if known.size else (0.0, 1.0)


def save_metric_comparison(summary: pd.DataFrame, conditions: Sequence[str], metrics: Sequence[str],
                           out_path: Path) -> Path:
    """Bar charts of the per-dataset scores, one panel per dataset with a shared axis.

    Parameters
    ----------
    summary : pandas.DataFrame
        One row per model with ``variant`` and ``<metric>_<condition>`` columns.
    conditions : sequence of str
        Dataset names (columns of the figure).
    metrics : sequence of str
        Metric names.
    out_path : pathlib.Path
        Destination ``.png``.

    Returns
    -------
    pathlib.Path
        The written file.
    """
    models = list(summary["variant"])
    colors = plt.get_cmap("tab20").colors  # pairs: dark = frozen, light = fine-tuned
    bases = list(dict.fromkeys(m.removesuffix(FINETUNED_SUFFIX) for m in models))
    fig, axes = plt.subplots(1, len(conditions), figsize=(6.5 * len(conditions), 5), sharey=True, squeeze=False)
    width = 0.8 / len(models)
    for ax, condition in zip(axes[0], conditions):
        for i, model in enumerate(models):
            values = [float(summary.loc[summary["variant"] == model, f"{m}_{condition}"].iloc[0]) for m in metrics]
            tuned = model.endswith(FINETUNED_SUFFIX)
            label = display_variant_name(model) + ("" if tuned else " (frozen)")
            bars = ax.bar(np.arange(len(metrics)) + (i - (len(models) - 1) / 2) * width, values, width * 0.94,
                          color=colors[2 * bases.index(model.removesuffix(FINETUNED_SUFFIX)) + tuned], label=label)
            ax.bar_label(bars, fmt="%.3f", fontsize=8)
        ax.set(title=f"{condition.capitalize()} dataset", xticks=range(len(metrics)), xticklabels=metrics, ylim=(0, 1.05))
        ax.grid(True, axis="y", alpha=0.4)
        ax.set_axisbelow(True)
    axes[0][0].set_ylabel("Score")
    fig.suptitle("Plot-status classification")
    handles, labels = axes[0][0].get_legend_handles_labels()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.legend(handles, labels, loc="lower center", ncols=2, fontsize=9)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def save_confusion_comparison(panels: Panels, class_names: Sequence[str], title: str, out_path: Path) -> Path:
    """Confusion matrices side by side, coloured by the share of each true class.

    Parameters
    ----------
    panels : dict
        ``(model state, dataset)`` to a dictionary holding ``confusion`` (rows true, columns predicted).
    class_names : sequence of str
        Names ordered by class index.
    title : str
        Figure title.
    out_path : pathlib.Path
        Destination ``.png``.

    Returns
    -------
    pathlib.Path
        The written file.
    """
    rows, columns = _grid(panels)
    fig, axes = plt.subplots(len(rows), len(columns), figsize=(5.5 * len(columns), 4.6 * len(rows)), squeeze=False)
    for (row, column), panel in panels.items():
        ax, confusion = axes[rows.index(row)][columns.index(column)], panel["confusion"]
        share = confusion / np.clip(confusion.sum(axis=1, keepdims=True), 1, None)
        ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
        ticks = range(len(class_names))
        ax.set(xticks=ticks, yticks=ticks, xticklabels=class_names, yticklabels=class_names, xlabel="Predicted",
               ylabel="True", title=f"{column} | {row}\naccuracy {np.trace(confusion) / max(confusion.sum(), 1):.3f}")
        for (i, j), value in np.ndenumerate(confusion):
            ax.text(j, i, f"{int(value)}\n{share[i, j]:.0%}", ha="center", va="center",
                    color="white" if share[i, j] > 0.5 else "black")
    fig.suptitle(title)
    return save_figure(fig, out_path, dpi=150)


def save_pca_comparison(panels: Panels, class_names: Sequence[str], title: str, out_path: Path,
                        by_count: bool = False) -> Path:
    """2-D PCA scatters side by side, coloured by plot status or boll count.

    The PCA is fitted separately in every panel; colours mean the same in all panels.

    Parameters
    ----------
    panels : dict
        ``(model state, dataset)`` to ``features``, ``names`` (class per row) and ``counts``.
    class_names : sequence of str
        Names ordered by class index.
    title : str
        Figure title.
    out_path : pathlib.Path
        Destination ``.png``.
    by_count : bool, default=False
        Colour by boll count instead of plot status.

    Returns
    -------
    pathlib.Path
        The written file.
    """
    rows, columns = _grid(panels)
    low, high = _count_range(panels)
    fig, axes = plt.subplots(len(rows), len(columns), figsize=(6 * len(columns), 5 * len(rows)), squeeze=False,
                             layout="constrained")
    points = None
    for (row, column), panel in panels.items():
        ax = axes[rows.index(row)][columns.index(column)]
        coords, explained = pca_project(panel["features"], 2)
        if by_count:
            known = np.isfinite(panel["counts"])
            ax.scatter(*coords[~known].T, s=14, c="lightgrey")
            points = ax.scatter(*coords[known].T, s=20, c=panel["counts"][known], cmap="viridis", vmin=low, vmax=high)
        else:
            for i, name in enumerate(class_names):
                ax.scatter(*coords[panel["names"] == name].T, s=20, alpha=0.75, color=f"C{i % 10}", label=name)
        ax.set(title=f"{column} | {row} (n={len(coords)})", xlabel=f"PC1 ({explained[0]:.1f}%)",
               ylabel=f"PC2 ({explained[1]:.1f}%)")
        ax.grid(True, linestyle="--", alpha=0.4)
    if by_count:
        fig.colorbar(points, ax=axes, label="bolls per image", shrink=0.7)
    else:
        fig.legend(*axes[0][0].get_legend_handles_labels(), loc="outside lower center", ncols=len(class_names),
                   title="plot status")
    fig.suptitle(title)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def save_pca_comparison_3d(panels: Panels, class_names: Sequence[str], title: str, out_path: Path) -> Path:
    """Interactive 3-D PCA scatters side by side, with buttons to colour by plot status or boll count.

    Parameters
    ----------
    panels : dict
        ``(model state, dataset)`` to ``features``, ``names``, ``counts`` and ``hover``.
    class_names : sequence of str
        Names ordered by class index.
    title : str
        Figure title.
    out_path : pathlib.Path
        Destination ``.html``; a ``.json`` with the same stem is written for display in a notebook.

    Returns
    -------
    pathlib.Path
        The written HTML file.
    """
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    rows, columns = _grid(panels)
    low, high = _count_range(panels)
    palette = px.colors.qualitative.D3
    fig = make_subplots(
        rows=len(rows), cols=len(columns), specs=[[{"type": "scene"}] * len(columns)] * len(rows),
        subplot_titles=[f"{column} | {row}" for row in rows for column in columns],
        horizontal_spacing=0.02, vertical_spacing=0.06)
    status_traces, first = [], True
    for (row, column), panel in panels.items():
        coords, explained = pca_project(panel["features"], 3)
        place = {"row": rows.index(row) + 1, "col": columns.index(column) + 1}
        # Plain lists keep the figure readable by older plotly.js versions bundled with notebook viewers.
        text = [f"{h}<br>{n}<br>bolls: {c:g}" for h, n, c in zip(panel["hover"], panel["names"], panel["counts"])]
        for i, name in enumerate(class_names):
            chosen = np.flatnonzero(panel["names"] == name)
            x, y, z = coords[chosen].T.tolist()
            fig.add_trace(go.Scatter3d(
                x=x, y=y, z=z, mode="markers", name=name, legendgroup=name, showlegend=first,
                text=[text[k] for k in chosen], hoverinfo="text",
                marker={"size": 3, "color": palette[i % len(palette)], "opacity": 0.8}), **place)
            status_traces.append(True)
        x, y, z = coords.T.tolist()
        fig.add_trace(go.Scatter3d(
            x=x, y=y, z=z, mode="markers", showlegend=False, visible=False, text=text, hoverinfo="text",
            marker={"size": 3, "opacity": 0.85, "colorscale": "Viridis", "cmin": low, "cmax": high,
                    "color": [float(c) if np.isfinite(c) else None for c in panel["counts"]],
                    "showscale": first, "colorbar": {"title": "bolls per image", "len": 0.6}}), **place)
        status_traces.append(False)
        fig.update_scenes(xaxis_title=f"PC1 ({explained[0]:.0f}%)", yaxis_title=f"PC2 ({explained[1]:.0f}%)",
                          zaxis_title=f"PC3 ({explained[2]:.0f}%)",
                          camera_eye={"x": 1.6, "y": 1.6, "z": 1.2}, **place)
        first = False
    fig.update_layout(
        title=title, height=80 + 480 * len(rows), margin={"l": 0, "r": 0, "t": 130, "b": 0},
        legend={"title": "plot status", "itemsizing": "constant"},
        updatemenus=[{"type": "buttons", "direction": "right", "x": 1, "xanchor": "right", "y": 1.05,
                      "yanchor": "bottom", "buttons": [
                          {"label": "Plot status", "method": "update", "args": [{"visible": status_traces}]},
                          {"label": "Boll count", "method": "update",
                           "args": [{"visible": [not s for s in status_traces]}]}]}])
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(out_path), include_plotlyjs="cdn")
    fig.write_json(str(out_path.with_suffix(".json")))
    return out_path
