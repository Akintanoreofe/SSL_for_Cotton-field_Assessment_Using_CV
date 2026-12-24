"""End-to-end runners that wire pretraining, evaluation and visualization.

These functions are the only place where the three core modules meet. They
decide *which* artefacts to write, always inside the ``output_dir`` supplied
through the configuration objects. Notebooks and scripts should only build
configurations and call these runners.
"""

from __future__ import annotations

from functools import partial
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
import plotly.io
import torch
from torch.utils.data import DataLoader

from .core_evaluation import (
    BackboneEmbedder,
    CountedImageDataset,
    DetectionEvalConfig,
    FINETUNED_SUFFIX,
    ProbeEvalConfig,
    build_probe_loaders,
    build_backbone_for_variant,
    classification_summary,
    detection_init_weights,
    detection_split_counts,
    detector_boll_counts,
    coco_state_dict,
    display_variant_name,
    extract_embeddings,
    finetune_detector,
    fit_probe_variant,
    save_box_predictions,
    prepare_detection_split,
    subset_metadata,
    ultralytics_device,
    validate_detector,
)
from .core_pretraining import (
    PretrainConfig,
    YOLOv8MultiScaleBackbone,
    build_eval_transform,
    YOLOv8GAPEncoder,
    build_pretraining_loader,
    pretrain,
    read_pretrain_config,
    save_encoder,
    select_device,
)
from .visualization import (
    save_confusion_comparison,
    save_confusion_matrix,
    save_detection_curves,
    save_detection_overlays,
    save_metric_bars,
    save_metric_comparison,
    save_pca_2d,
    save_pca_2d_values,
    save_pca_3d,
    save_pca_3d_values,
    save_pca_comparison,
    save_pca_comparison_3d,
    save_pretraining_loss_curves,
    save_probe_loss_curves,
)

DETECTION_METRICS = ("precision", "recall", "mAP50", "mAP50-95", "mAP75")
PROBE_METRICS = ("accuracy", "macro_f1")
COCO_MODEL_NAME = "coco_backbone"


def default_pca_epochs(epochs: int) -> Set[int]:
    """Return no PCA epochs by default to avoid slowing down pretraining.

    Parameters
    ----------
    epochs : int
        Total number of pretraining epochs.

    Returns
    -------
    set of int
        Empty set; pass ``pca_epochs`` to :func:`run_pretraining` to opt in.
    """
    return set()


def log_pretraining_pca(epoch: int, encoder: YOLOv8GAPEncoder, loader: DataLoader, *,
                        epochs_to_log: Set[int], out_dir: Path, max_batches: int) -> Optional[Path]:
    """Epoch callback saving a 3-D PCA of GAP embeddings coloured by camera.

    Well-mixed camera colours indicate that the embedding is invariant to the
    viewpoint, which is what the cross-camera prediction loss encourages.

    Parameters
    ----------
    epoch : int
        Zero-based epoch just finished.
    encoder : YOLOv8GAPEncoder
        Encoder being trained.
    loader : torch.utils.data.DataLoader
        Pretraining loader yielding ``(views, camera_ids, image_ids)``.
    epochs_to_log : set of int
        Zero-based epochs to visualise.
    out_dir : pathlib.Path
        Destination folder for the HTML files.
    max_batches : int
        Batches used to build the embedding cloud.

    Returns
    -------
    pathlib.Path or None
        Written HTML file, or ``None`` when ``epoch`` is not logged.
    """
    if epoch not in epochs_to_log:
        return None
    features, cameras = extract_embeddings(encoder, loader, max_batches)
    return save_pca_3d(features, [f"cam{c}" for c in cameras],
                       f"LeJEPA embeddings - epoch {epoch + 1}",
                       Path(out_dir) / f"pca_epoch_{epoch + 1:03d}.html", legend_title="camera")


def run_pretraining(cfg: PretrainConfig, pca_epochs: Optional[Iterable[int]] = None,
                    pca_max_batches: int = 60,
                    checkpoint_path: Optional[Path] = None) -> Tuple[Path, pd.DataFrame]:
    """Pretrain, then save the checkpoint, loss history and plots.

    Parameters
    ----------
    cfg : PretrainConfig
        Pretraining configuration.
    pca_epochs : iterable of int or None, default=None
        Zero-based epochs to visualise; defaults to first, middle and last.
    pca_max_batches : int, default=60
        Batches used per PCA snapshot.
    checkpoint_path : pathlib.Path or None, default=None
        Destination of the checkpoint; defaults to ``cfg.checkpoint_path``.

    Returns
    -------
    checkpoint : pathlib.Path
        Saved encoder checkpoint.
    history : pandas.DataFrame
        Per-epoch loss components; per-step prediction/SIGReg/total losses are
        written to ``step_losses.csv``.
    """
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    plots_dir = cfg.output_dir / "plots"
    epochs_to_log = set(pca_epochs) if pca_epochs is not None else default_pca_epochs(cfg.epochs)
    callback = partial(log_pretraining_pca, epochs_to_log=epochs_to_log, out_dir=plots_dir / "pca_3d",
                       max_batches=pca_max_batches)
    step_log: list = []
    encoder, history = pretrain(cfg, build_pretraining_loader(cfg), on_epoch_end=callback, step_log=step_log)

    checkpoint = save_encoder(encoder, checkpoint_path or cfg.checkpoint_path, cfg)
    history.to_csv(cfg.output_dir / "loss_history.csv", index=False)
    pd.DataFrame(step_log).to_csv(cfg.output_dir / "step_losses.csv", index=False)
    save_pretraining_loss_curves(history, plots_dir / "loss_curves.png")
    print(f"Checkpoint: {checkpoint}")
    return checkpoint, history


def check_checkpoint_image_size(checkpoint: Path, image_size: int) -> None:
    """Ensure a backbone was pretrained at the detection image size.

    Parameters
    ----------
    checkpoint : pathlib.Path
        Encoder checkpoint.
    image_size : int
        Detection image size.

    Raises
    ------
    ValueError
        If the checkpoint records a different pretraining size.
    """
    pretrained = read_pretrain_config(checkpoint).get("image_size")
    if pretrained is not None and pretrained != image_size:
        raise ValueError(f"{checkpoint} was pretrained at image_size={pretrained} but detection uses "
                         f"{image_size}; use the same size for both.")


def evaluate_model(name: str, init_weights: str, audit_variant: str, data_yaml: Path,
                   cfg: DetectionEvalConfig, device: str, coco_state: Dict[str, torch.Tensor],
                   max_overlays: int = 20, reuse_existing: bool = False) -> Tuple[dict, Path]:
    """Fine-tune one model, validate it and save overlays and box files.

    Parameters
    ----------
    name : str
        Model name; used for the run folder and ``eval/boxes_<name>.csv``.
    init_weights : str
        Starting weights from :func:`detection_init_weights`.
    audit_variant : str
        Variant whose initialisation is audited (e.g. ``"lejepa"``).
    data_yaml : pathlib.Path
        Ultralytics dataset file.
    cfg : DetectionEvalConfig
        Detection settings.
    device : str
        Ultralytics device string.
    coco_state : dict
        COCO state dictionary for the initialisation audit.
    max_overlays : int, default=20
        Validation images rendered with boxes.
    reuse_existing : bool, default=False
        Skip fine-tuning when a completed run of this name exists.

    Returns
    -------
    row : dict
        ``variant`` (the model name), metrics and COCO-share audit values.
    run_dir : pathlib.Path
        Run folder.
    """
    run_dir = cfg.runs_dir / name
    done_marker = run_dir / "finetune_done.txt"
    init_report: Dict[str, float] = {}
    if reuse_existing and done_marker.exists() and (run_dir / "weights" / "best.pt").exists():
        print(f"[{name}] reusing completed fine-tuning in {run_dir}")
    else:
        run_dir, init_report = finetune_detector(init_weights, data_yaml, cfg, name, device, coco_state,
                                                 audit_variant)
        done_marker.write_text("done\n")
    best = run_dir / "weights" / "best.pt"
    row = {"variant": name, **validate_detector(best, data_yaml, cfg, name, device), **init_report}
    val_images, val_labels = cfg.split_dir / "images" / "val", cfg.split_dir / "labels" / "val"
    save_detection_overlays(best, val_images, val_labels, cfg.output_dir / "overlays" / name,
                            cfg.image_size, cfg.conf, device, max_overlays)
    save_box_predictions(best, val_images, val_labels, cfg.eval_dir / f"boxes_{name}.csv", cfg.image_size,
                         cfg.conf, device)
    return row, run_dir


def run_detection_evaluation(cfg: DetectionEvalConfig, max_overlays: int = 20) -> pd.DataFrame:
    """Fine-tune one detector per variant on the same split and compare them.

    Parameters
    ----------
    cfg : DetectionEvalConfig
        Detection evaluation configuration.
    max_overlays : int, default=20
        Validation images rendered with boxes per variant.

    Returns
    -------
    pandas.DataFrame
        One row per variant with precision, recall, mAP50 and mAP50-95, plus
        the share of backbone, neck and head tensors identical to COCO at the
        start of training (``coco_share_*``).
    """
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    device = ultralytics_device(select_device(cfg.device))
    data_yaml = prepare_detection_split(cfg.source_dir, cfg.split_dir, cfg.class_names,
                                        cfg.val_ratio, cfg.max_train_images, cfg.seed, cfg.split_by,
                                        cfg.test_ratio)
    rows, run_dirs = [], {}
    coco_state = coco_state_dict(cfg.weights)
    for variant in cfg.variants:
        init_weights = detection_init_weights(variant, cfg.weights, cfg.init_dir)
        row, run_dirs[variant] = evaluate_model(variant, init_weights, variant, data_yaml, cfg, device,
                                                coco_state, max_overlays)
        rows.append(row)

    summary = pd.DataFrame(rows)
    summary.to_csv(cfg.output_dir / "detection_summary.csv", index=False)
    save_detection_curves(run_dirs, cfg.output_dir / "plots" / "detection_curves.png")
    save_metric_bars(summary, DETECTION_METRICS, "Cotton boll detection: LeJEPA vs COCO",
                     cfg.output_dir / "plots" / "detection_metrics.png")
    run_detection_pca(cfg, finetuned_weights={v: d / "weights" / "best.pt" for v, d in run_dirs.items()})
    return summary


def finetuned_detector_weights(cfg: DetectionEvalConfig) -> Dict[str, Path]:
    """Find fine-tuned detectors in ``cfg.runs_dir``.

    Picks up runs named after a variant (:func:`run_detection_evaluation`) and
    the final runs of :func:`lejepa_cotton.tuning.retrain_best`
    (``final_<arm>_seed<k>``); tuning trials are ignored.

    Parameters
    ----------
    cfg : DetectionEvalConfig
        Detection configuration.

    Returns
    -------
    dict of str to pathlib.Path
        Run name to ``weights/best.pt``.
    """
    if not cfg.runs_dir.exists():
        return {}
    found = {}
    for run_dir in sorted(cfg.runs_dir.iterdir()):
        best = run_dir / "weights" / "best.pt"
        if best.exists() and (run_dir.name in cfg.variants or run_dir.name.startswith("final_")):
            found[run_dir.name] = best
    return found


def save_count_pca(features: np.ndarray, counts: np.ndarray, title: str, plots_dir: Path, stem: str,
                   hover: Optional[List[str]] = None,
                   value_range: Optional[Tuple[float, float]] = None) -> Tuple[Path, Path]:
    """Write the 2-D (PNG) and 3-D (HTML) PCA plots coloured by boll count.

    Parameters
    ----------
    features : numpy.ndarray
        Embeddings ``(N, D)``.
    counts : numpy.ndarray
        Boll count per row (``NaN`` = unknown).
    title : str
        Plot title.
    plots_dir : pathlib.Path
        Destination folder.
    stem : str
        File stem; files are ``pca2d_bolls_<stem>.png`` and ``pca3d_bolls_<stem>.html``.
    hover : list of str or None, default=None
        Hover text for the 3-D plot.
    value_range : tuple of float or None, default=None
        Limits of the colour scale; ``None`` uses the range of ``counts``.

    Returns
    -------
    tuple of pathlib.Path
        The 2-D and 3-D files.
    """
    return (save_pca_2d_values(features, counts, title, Path(plots_dir) / f"pca2d_bolls_{stem}.png",
                               value_range=value_range),
            save_pca_3d_values(features, counts, title, Path(plots_dir) / f"pca3d_bolls_{stem}.html", hover=hover,
                               value_range=value_range))


MIN_PCA_SAMPLES = 4  # a 3-D PCA needs more than three points


def save_condition_pca(features: np.ndarray, names: Sequence[str], counts: np.ndarray, conditions: np.ndarray,
                       cfg: ProbeEvalConfig, variant: str, plots_dir: Path, hover: Sequence[str]) -> None:
    """Write separate PCA plots for every dataset (e.g. foliated and defoliated).

    The PCA is fitted on the images of one dataset only, so its components
    describe the variation inside that dataset instead of the difference
    between datasets, which dominates a pooled PCA. Class colours and the
    boll-count colour scale are the same for every dataset.

    Parameters
    ----------
    features : numpy.ndarray
        Test embeddings ``(N, D)`` of all datasets.
    names : sequence of str
        Plot-status class per row.
    counts : numpy.ndarray
        Boll count per row (``NaN`` = unknown).
    conditions : numpy.ndarray
        Dataset (condition) name per row.
    cfg : ProbeEvalConfig
        Probe configuration (class names).
    variant : str
        Backbone variant.
    plots_dir : pathlib.Path
        Destination folder; files are ``pca2d_<variant>_<condition>.png``,
        ``pca2d_bolls_<variant>_<condition>.png`` and the 3-D HTML versions.
    hover : sequence of str
        Hover text per row for the 3-D plots.
    """
    names, hover = np.asarray(names), np.asarray(hover)
    known = counts[np.isfinite(counts)]
    value_range = (float(known.min()), float(known.max())) if known.size else None
    for condition in dict.fromkeys(conditions):
        mask = conditions == condition
        if mask.sum() < MIN_PCA_SAMPLES:
            print(f"[{variant}] {condition}: only {int(mask.sum())} test images, PCA skipped.")
            continue
        title = f"{display_variant_name(variant)}\n{condition} dataset: GAP features (test, n={int(mask.sum())})"
        for save, stem, suffix in ((save_pca_2d, "pca2d", "png"), (save_pca_3d, "pca3d", "html")):
            save(features[mask], names[mask], title, plots_dir / f"{stem}_{variant}_{condition}.{suffix}",
                 legend_title="plot status", label_order=cfg.class_names)
        if np.isfinite(counts[mask]).any():
            save_count_pca(features[mask], counts[mask], f"{title} by boll count", plots_dir,
                           f"{variant}_{condition}", list(hover[mask]), value_range)


def probe_condition_plots(cfg: ProbeEvalConfig) -> Dict[str, List[Path]]:
    """Result and PCA figures of :func:`run_probe_evaluation`, grouped by dataset.

    Parameters
    ----------
    cfg : ProbeEvalConfig
        Probe configuration already evaluated.

    Returns
    -------
    dict of str to list of pathlib.Path
        For each dataset (e.g. ``"foliated"``, ``"defoliated"``) its existing
        PNG files: metric bars, then per variant the confusion matrix, the PCA
        by plot status and the PCA by boll count. Empty with a single dataset.
    """
    conditions = [source.condition for source in cfg.sources]
    if len(conditions) < 2:
        return {}
    plots_dir = cfg.output_dir / "plots"
    figures = {}
    for condition in conditions:
        names = [f"probe_metrics_{condition}.png"]
        for stem in ("confusion", "pca2d", "pca2d_bolls"):
            names += [f"{stem}_{variant}_{condition}.png" for variant in cfg.models]
        figures[condition] = [plots_dir / name for name in names if (plots_dir / name).exists()]
    return figures


def run_detection_pca(cfg: DetectionEvalConfig, split: Optional[str] = None,
                      finetuned_weights: Optional[Dict[str, Path]] = None, include_pretrained: bool = True,
                      batch_size: int = 16) -> Dict[str, Tuple[Path, Path]]:
    """PCA of backbone GAP features on detection images, coloured by ground-truth boll count.

    For every variant the pretrained backbone (before fine-tuning) is plotted
    and, for every fine-tuned detector found, its backbone after fine-tuning.
    Counts are the number of label boxes per image.

    Parameters
    ----------
    cfg : DetectionEvalConfig
        Detection configuration; the split must already exist in ``cfg.split_dir``.
    split : str or None, default=None
        Split to embed; ``None`` uses ``"test"`` when it exists, else ``"val"``.
    finetuned_weights : dict of str to pathlib.Path or None, default=None
        Run name to fine-tuned ``best.pt``; ``None`` uses :func:`finetuned_detector_weights`.
    include_pretrained : bool, default=True
        Also plot the backbones before fine-tuning.
    batch_size : int, default=16
        Images per forward pass.

    Returns
    -------
    dict of str to tuple of pathlib.Path
        Plot name to its 2-D PNG and 3-D HTML files (in ``<output_dir>/plots/pca_bolls/``).
    """
    if split is None:
        split = "test" if (cfg.split_dir / "images" / "test").exists() else "val"
    images, counts = detection_split_counts(cfg.split_dir, split)
    if not images:
        raise FileNotFoundError(f"No images in {cfg.split_dir / 'images' / split}; prepare the split first.")
    loader = DataLoader(CountedImageDataset(images, counts, build_eval_transform(cfg.image_size)),
                        batch_size=batch_size, shuffle=False, num_workers=0)
    device = select_device(cfg.device)
    backbones: Dict[str, Tuple[str, object]] = {}
    if include_pretrained:
        for variant in cfg.variants:
            backbones[f"{variant}_pretrained"] = (f"{display_variant_name(variant)} backbone before fine-tuning",
                                                  lambda v=variant: build_backbone_for_variant(v, cfg.weights))
    weights = finetuned_detector_weights(cfg) if finetuned_weights is None else finetuned_weights
    for name, path in weights.items():
        if Path(path).exists():
            backbones[f"{name}_finetuned"] = (f"{name} backbone after fine-tuning",
                                              lambda p=path: YOLOv8MultiScaleBackbone(str(p)))
    plots_dir = cfg.output_dir / "plots" / "pca_bolls"
    hover = [p.name for p in images]
    written = {}
    print(f"Detection PCA on {len(images)} {split} images (bolls per image: {counts.min():.0f}-{counts.max():.0f}, "
          f"mean {counts.mean():.1f})")
    for name, (title, build) in backbones.items():
        embedder = BackboneEmbedder(build()).to(device)
        features, values = extract_embeddings(embedder, loader)
        written[name] = save_count_pca(features, values, f"{title} ({split} split)", plots_dir, name, hover)
        del embedder
    return written


def run_probe_evaluation(cfg: ProbeEvalConfig) -> pd.DataFrame:
    """Score a linear probe on the GAP features of every model and compare them.

    Models are the pretrained backbones (``cfg.variants``) and, when
    ``cfg.finetuned_weights`` is given, the same backbones after fine-tuning
    on boll detection. Linear heads are trained once and then reused.

    Parameters
    ----------
    cfg : ProbeEvalConfig
        Linear-probe configuration.

    Returns
    -------
    pandas.DataFrame
        One row per model with accuracy and macro F1. With several datasets
        one probe is trained on the pooled data; scores, confusion matrices
        and PCA plots are written for each dataset as well as for the pool
        (see :func:`probe_condition_plots`), and side-by-side figures of the
        datasets are saved (see :func:`probe_comparison_plots` and
        :func:`probe_comparison_3d`).
    """
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    device = select_device(cfg.device)
    plots_dir = cfg.output_dir / "plots"
    train_loader, test_loader = build_probe_loaders(cfg)
    meta = subset_metadata(test_loader)
    conditions = meta["conditions"]
    condition_names = [source.condition for source in cfg.sources if source.condition in conditions]
    counts, count_source = resolve_probe_counts(cfg, meta)
    pd.DataFrame({"image": meta["paths"], "condition": conditions, "boll_count": counts}).to_csv(
        cfg.output_dir / "probe_test_images.csv", index=False)
    hover = [f"{Path(p).name} ({c})" for p, c in zip(meta["paths"], conditions)]
    rows, histories, results = [], {}, {}
    for variant in cfg.models:
        probe, histories[variant] = fit_probe_variant(variant, cfg, train_loader, test_loader)
        features, labels = extract_embeddings(probe, test_loader)
        with torch.no_grad():
            predictions = probe.classifier(torch.as_tensor(features, device=device)).argmax(dim=1).cpu().numpy()
        results[variant] = {"features": features, "labels": labels, "predictions": predictions}
        summary = classification_summary(labels, predictions, cfg.class_names)
        print(f"\n[{variant}] linear probe on test split\n{summary['report']}")
        row = {"variant": variant, "accuracy": summary["accuracy"], "macro_f1": summary["macro_f1"]}
        display_name = display_variant_name(variant)
        if len(condition_names) > 1:
            for condition in condition_names:
                mask = conditions == condition
                part = classification_summary(labels[mask], predictions[mask], cfg.class_names)
                row.update({f"accuracy_{condition}": part["accuracy"], f"macro_f1_{condition}": part["macro_f1"]})
                print(f"[{variant}] {condition}: accuracy {part['accuracy']:.4f}, macro F1 {part['macro_f1']:.4f} "
                      f"({int(mask.sum())} test images)")
                save_confusion_matrix(part["confusion"], cfg.class_names,
                                      f"{display_name}\n{condition} dataset: confusion matrix",
                                      plots_dir / f"confusion_{variant}_{condition}.png")
        rows.append(row)

        histories[variant].to_csv(cfg.output_dir / f"probe_history_{variant}.csv", index=False)
        save_confusion_matrix(summary["confusion"], cfg.class_names, f"{display_name}\nconfusion matrix",
                              plots_dir / f"confusion_{variant}.png")
        names = [cfg.class_names[i] for i in labels]
        save_pca_2d(features, names, f"{display_name}: GAP features (test)", plots_dir / f"pca2d_{variant}.png",
                    legend_title="plot status")
        save_pca_3d(features, names, f"{display_name}: GAP features (test)", plots_dir / f"pca3d_{variant}.html",
                    legend_title="plot status")
        if len(condition_names) > 1:
            save_condition_pca(features, names, counts, conditions, cfg, variant, plots_dir, hover)
            save_pca_2d(features, conditions, f"{display_name}: GAP features by condition (test)",
                        plots_dir / f"pca2d_condition_{variant}.png", legend_title="condition")
            save_pca_3d(features, conditions, f"{display_name}: GAP features by condition (test)",
                        plots_dir / f"pca3d_condition_{variant}.html", legend_title="condition")
        if np.isfinite(counts).any():
            save_count_pca(features, counts, f"{display_name}: GAP features by boll count (test; {count_source})",
                           plots_dir, variant, hover)

    summary_frame = pd.DataFrame(rows)
    summary_frame.to_csv(cfg.output_dir / "probe_summary.csv", index=False)
    save_probe_loss_curves(histories, plots_dir / "probe_loss_curves.png")
    save_metric_bars(summary_frame, PROBE_METRICS, "Plot-status linear probe: LeJEPA vs COCO",
                     plots_dir / "probe_metrics.png")
    if len(condition_names) > 1:
        for condition in condition_names:
            columns = {f"{metric}_{condition}": metric for metric in PROBE_METRICS}
            save_metric_bars(summary_frame[["variant", *columns]].rename(columns=columns), PROBE_METRICS,
                             f"Plot-status linear probe on the {condition} dataset: LeJEPA vs COCO",
                             plots_dir / f"probe_metrics_{condition}.png")
        save_probe_comparison(cfg, summary_frame, results, conditions, counts, hover)
    return summary_frame


def _states(cfg: ProbeEvalConfig, variant: str) -> Dict[str, str]:
    """Row label to model name for one backbone: pretrained (frozen) and, when saved, fine-tuned."""
    states = {"frozen (pretrained)": variant}
    if variant + FINETUNED_SUFFIX in cfg.models:
        states["fine-tuned"] = variant + FINETUNED_SUFFIX
    return states


def save_probe_comparison(cfg: ProbeEvalConfig, summary: pd.DataFrame, results: Dict[str, dict],
                          conditions: np.ndarray, counts: np.ndarray, hover: Sequence[str]) -> None:
    """Write the figures that put the datasets side by side.

    Every figure has one column per dataset. Per backbone, the rows are the
    frozen pretrained backbone and the backbone after fine-tuning. The PCA of
    each panel is fitted on that panel's images, so cluster separation can be
    compared between panels but axis positions cannot.

    Parameters
    ----------
    cfg : ProbeEvalConfig
        Probe configuration.
    summary : pandas.DataFrame
        Output table of :func:`run_probe_evaluation`.
    results : dict of str to dict
        Model name to test ``features``, ``labels`` and ``predictions``.
    conditions : numpy.ndarray
        Dataset (condition) name per test image.
    counts : numpy.ndarray
        Boll count per test image (``NaN`` = unknown).
    hover : sequence of str
        Hover text per test image for the 3-D plots.
    """
    plots_dir, hover = cfg.output_dir / "plots", np.asarray(hover)
    columns = [source.condition for source in cfg.sources if source.condition in conditions]
    save_metric_comparison(summary, columns, PROBE_METRICS, plots_dir / "compare_metrics.png")
    for variant in cfg.variants:
        panels = {}
        for state, model in _states(cfg, variant).items():
            result = results[model]
            for condition in columns:
                mask = conditions == condition
                panels[state, condition] = {
                    "features": result["features"][mask], "counts": counts[mask], "hover": hover[mask],
                    "names": np.asarray(cfg.class_names)[result["labels"][mask]],
                    "confusion": classification_summary(result["labels"][mask], result["predictions"][mask],
                                                        cfg.class_names)["confusion"]}
        title = display_variant_name(variant)
        save_confusion_comparison(panels, cfg.class_names, f"{title}: confusion matrices",
                                  plots_dir / f"compare_confusion_{variant}.png")
        if min(len(p["features"]) for p in panels.values()) < MIN_PCA_SAMPLES:
            print(f"[{variant}] too few test images in a dataset, side-by-side PCA skipped.")
            continue
        save_pca_comparison(panels, cfg.class_names, f"{title}: PCA by plot status",
                            plots_dir / f"compare_pca2d_{variant}.png")
        if np.isfinite(counts).any():
            save_pca_comparison(panels, cfg.class_names, f"{title}: PCA by boll count",
                                plots_dir / f"compare_pca2d_bolls_{variant}.png", by_count=True)
        save_pca_comparison_3d(panels, cfg.class_names, f"{title}: 3-D PCA",
                               plots_dir / f"compare_pca3d_{variant}.html")


def probe_comparison_plots(cfg: ProbeEvalConfig) -> List[Path]:
    """Existing side-by-side PNG figures of :func:`run_probe_evaluation`, in display order."""
    names = ["compare_metrics.png"] + [f"compare_{stem}_{variant}.png" for variant in cfg.variants
                                       for stem in ("confusion", "pca2d", "pca2d_bolls")]
    return [path for path in (cfg.output_dir / "plots" / name for name in names) if path.exists()]


def probe_comparison_3d(cfg: ProbeEvalConfig) -> Dict[str, "plotly.graph_objects.Figure"]:
    """Load the side-by-side interactive 3-D PCA figures, e.g. to ``show()`` them in a notebook.

    Parameters
    ----------
    cfg : ProbeEvalConfig
        Probe configuration already evaluated.

    Returns
    -------
    dict of str to plotly.graph_objects.Figure
        Variant name to its figure.
    """
    paths = {variant: cfg.output_dir / "plots" / f"compare_pca3d_{variant}.json" for variant in cfg.variants}
    return {variant: plotly.io.read_json(path) for variant, path in paths.items() if path.exists()}


def resolve_probe_counts(cfg: ProbeEvalConfig, meta: Dict[str, np.ndarray]) -> Tuple[np.ndarray, str]:
    """Boll count of every probe test image, for the boll-count PCA.

    Counts from the annotation file or a YOLO label file are used first;
    images still without a count are counted with ``cfg.count_weights``
    (a fine-tuned detector) when that file exists.

    Parameters
    ----------
    cfg : ProbeEvalConfig
        Probe configuration.
    meta : dict
        Output of :func:`subset_metadata` for the test loader.

    Returns
    -------
    counts : numpy.ndarray
        Count per test image (``NaN`` where still unknown).
    source : str
        Short description of where the counts came from, used in plot titles.
    """
    counts = meta["boll_counts"].copy()
    missing = ~np.isfinite(counts)
    sources = ["annotated"] if (~missing).any() else []
    if missing.any():
        weights = cfg.count_weights
        if weights is not None and weights.exists():
            print(f"Counting bolls in {int(missing.sum())} probe test images with {weights}")
            counts[missing] = detector_boll_counts(weights, [Path(p) for p in meta["paths"][missing]],
                                                   cfg.image_size, cfg.count_conf,
                                                   ultralytics_device(select_device(cfg.device)))
            sources.append(f"predicted by {weights.parent.parent.name}")
        else:
            reason = f"{weights} does not exist yet" if weights is not None else "count_weights is not set"
            print(f"WARNING: {int(missing.sum())} probe test images have no boll count and {reason}; "
                  "they are drawn grey in the boll-count PCA (skipped if no image has a count).")
    return counts, " + ".join(sources) or "no counts"


def run_all(pretrain_cfg: PretrainConfig, detection_cfg: Optional[DetectionEvalConfig] = None,
            probe_cfg: Optional[ProbeEvalConfig] = None) -> Dict[str, object]:
    """Pretrain, then run every evaluation that has a configuration.

    The LeJEPA checkpoint path of each evaluation configuration is pointed at
    the checkpoint that was just trained.

    Parameters
    ----------
    pretrain_cfg : PretrainConfig
        Pretraining configuration.
    detection_cfg : DetectionEvalConfig or None, default=None
        Detection evaluation; skipped when ``None``.
    probe_cfg : ProbeEvalConfig or None, default=None
        Linear-probe evaluation; skipped when ``None``.

    Returns
    -------
    dict
        ``checkpoint``, ``history`` and, when run, ``detection`` and
        ``probe`` summaries. When both evaluations run and ``probe_cfg.count_weights``
        is unset, the fine-tuned LeJEPA detector counts bolls for the probe's
        boll-count PCA.
    """
    checkpoint, history = run_pretraining(pretrain_cfg)
    results: Dict[str, object] = {"checkpoint": checkpoint, "history": history}
    if probe_cfg is not None and detection_cfg is not None and probe_cfg.count_weights is None:
        # Count bolls in unlabelled plot-status images with the fine-tuned LeJEPA detector.
        probe_cfg.count_weights = detection_cfg.runs_dir / "lejepa" / "weights" / "best.pt"
    for key, cfg, runner in (("detection", detection_cfg, run_detection_evaluation),
                             ("probe", probe_cfg, run_probe_evaluation)):
        if cfg is not None:
            cfg.weights.lejepa_checkpoint = checkpoint
            results[key] = runner(cfg)
    return results

def run_probe_roc(cfg: ProbeEvalConfig) -> Path:
    """Refit the linear probes and plot one-vs-rest ROC curves on the test split.

    The probe head is cheap to train and is not saved by
    :func:`run_probe_evaluation`, so it is refitted with the same seed and
    split; the backbones are loaded from ``cfg.weights``.

    Parameters
    ----------
    cfg : ProbeEvalConfig
        Linear-probe configuration (``variants`` selects the models).

    Returns
    -------
    pathlib.Path
        The written ROC figure.
    """
    from .visualization import save_roc_curves

    device = select_device(cfg.device)
    train_loader, test_loader = build_probe_loaders(cfg)
    scores = {}
    for variant in cfg.variants:
        probe, _ = fit_probe_variant(variant, cfg, train_loader, test_loader)
        probe.eval()
        probs, labels = [], []
        with torch.no_grad():
            for images, targets in test_loader:
                probs.append(torch.softmax(probe(images.to(device)), dim=1).cpu().numpy())
                labels.append(targets.numpy())
        scores[variant] = np.concatenate(probs)
    return save_roc_curves(scores, np.concatenate(labels), cfg.class_names,
                           cfg.output_dir / "plots" / "roc_curves.png")
