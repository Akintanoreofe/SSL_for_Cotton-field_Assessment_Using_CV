"""Downstream evaluation of LeJEPA-pretrained vs COCO-pretrained YOLOv8 backbones.

Two protocols are provided, both parameterised by a *variant* name:

``"lejepa_backbone"``
    Backbone from a LeJEPA checkpoint, with neck transfer controlled by its
    saved pretraining configuration; the Detect head remains random.
``"coco"``
    Official ``yolov8n.pt`` COCO weights (backbone, neck and head).
``"coco_backbone"``
    COCO backbone only; neck and head random. This is the like-for-like
    control for ``"lejepa"`` in detection.
``"scratch"``
    Empty ``yolov8n.yaml`` weights (lower bound).

1. **Detection fine-tuning** of an Ultralytics YOLOv8 detector on labelled
   cotton-boll images, reported as precision, recall, mAP50 and mAP50-95.
2. **Linear probing** of frozen, globally average-pooled backbone features on
   the plot-status classification task.

No directory is hard coded; every path comes from the configuration objects.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import time
from collections import Counter
from copy import deepcopy
from functools import partial
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from torch.utils.data import DataLoader, Dataset, Subset
from ultralytics import YOLO
from ultralytics.utils.tal import TaskAlignedAssigner

from .core_pretraining import (
    EMPTY_MODEL_CFG,
    YOLOv8MultiScaleBackbone,
    build_eval_transform,
    export_backbone_to_yolo,
    list_images,
    load_backbone,
    read_pretrain_config,
    load_rgb,
    select_device,
    validate_image_size,
    subsample,
)

VARIANTS = ("lejepa", "coco", "coco_backbone", "scratch")
VARIANT_DISPLAY_NAMES = {
    "lejepa": "Cotton Field–Pretrained LeJEPA Backbone",
    "coco": "COCO-Pretrained Backbone (full model)",
    "coco_backbone": "COCO-Pretrained Backbone",
    "scratch": "Scratch Backbone",
    "lejepa_finetuned": "LeJEPA Backbone, Fine-Tuned on Boll Detection",
    "coco_finetuned": "COCO Backbone, Fine-Tuned on Boll Detection",
}
FINETUNED_SUFFIX = "_finetuned"
BACKBONE_LAYERS = 10  # YOLOv8 layers 0-9; the neck and Detect head follow


def display_variant_name(variant: str) -> str:
    """Return a human-readable backbone label for a comparison variant."""
    return VARIANT_DISPLAY_NAMES.get(variant, variant)


# Weight sources shared by both protocols
@dataclass
class WeightSources:
    """Where each variant's initial weights come from.

    Parameters
    ----------
    lejepa_checkpoint : str or pathlib.Path
        Encoder checkpoint written by :func:`core_pretraining.save_encoder`.
    model_cfg : str, default="yolov8n.yaml"
        Empty-weight architecture definition.
    coco_weights : str, default="yolov8n.pt"
        Ultralytics COCO checkpoint (downloaded automatically if missing).
        Set this to a local ``.pt`` path to use a previously downloaded
        checkpoint or to work offline.
    """

    lejepa_checkpoint: Path
    model_cfg: str = EMPTY_MODEL_CFG
    coco_weights: str = "yolov8n.pt"

    def __post_init__(self) -> None:
        self.lejepa_checkpoint = Path(self.lejepa_checkpoint)


def validate_variant(variant: str) -> str:
    """Check that a variant name is supported.

    Parameters
    ----------
    variant : str
        Candidate name.

    Returns
    -------
    str
        The same name.

    Raises
    ------
    ValueError
        If the name is not in :data:`VARIANTS`.
    """
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant '{variant}'. Choose from {VARIANTS}.")
    return variant


def build_backbone_for_variant(variant: str, sources: WeightSources) -> YOLOv8MultiScaleBackbone:
    """Instantiate the multi-scale backbone of a variant.

    Parameters
    ----------
    variant : str
        One of :data:`VARIANTS`.
    sources : WeightSources
        Weight locations.

    Returns
    -------
    YOLOv8MultiScaleBackbone
        Backbone initialised according to ``variant``.
    """
    validate_variant(variant)
    if variant == "lejepa":
        return load_backbone(sources.lejepa_checkpoint)
    if variant == "scratch":
        return YOLOv8MultiScaleBackbone(sources.model_cfg)
    return YOLOv8MultiScaleBackbone(str(sources.coco_weights))


def run_assigner_on_cpu() -> None:
    """Run the Ultralytics task-aligned assigner on the CPU (idempotent).

    Masked indexing in the assigner returns inconsistent sizes on Apple MPS
    ("shape mismatch: value tensor ... cannot be broadcast"), so its inputs are
    moved to the CPU and the targets moved back; the network stays on the GPU.
    """
    if getattr(TaskAlignedAssigner.forward, "_cpu_patched", False):
        return
    original = TaskAlignedAssigner.forward

    def forward(self, pd_scores, pd_bboxes, anc_points, gt_labels, gt_bboxes, mask_gt):
        device = pd_scores.device
        outputs = original(self, *(t.cpu() for t in (pd_scores, pd_bboxes, anc_points, gt_labels,
                                                      gt_bboxes, mask_gt)))
        return tuple(t.to(device) for t in outputs)

    forward._cpu_patched = True
    TaskAlignedAssigner.forward = forward


def ultralytics_device(device: torch.device) -> str:
    """Translate a torch device into the string Ultralytics expects.

    Parameters
    ----------
    device : torch.device
        Torch device.

    Returns
    -------
    str
        ``"cpu"``, ``"mps"`` or a CUDA index such as ``"0"``.
    """
    if device.type == "cuda":
        return str(device.index or 0)
    return device.type


# Detection: labels and dataset split
def read_yolo_labels(path: Path) -> np.ndarray:
    """Read a YOLO text label file.

    Parameters
    ----------
    path : pathlib.Path
        ``.txt`` file with ``class xc yc w h`` rows (normalised).

    Returns
    -------
    numpy.ndarray
        Shape ``(n, 5)``; empty when the file is missing or blank.
    """
    path = Path(path)
    if not path.exists():
        return np.zeros((0, 5), dtype=np.float32)
    rows = [line.split()[:5] for line in path.read_text().splitlines() if len(line.split()) >= 5]
    return np.asarray(rows, dtype=np.float32).reshape(-1, 5)


def write_yolo_labels(labels: np.ndarray, path: Path) -> Path:
    """Write labels in YOLO text format.

    Parameters
    ----------
    labels : numpy.ndarray
        Shape ``(n, 5)`` rows of ``class xc yc w h``.
    path : pathlib.Path
        Destination file.

    Returns
    -------
    pathlib.Path
        The written file.
    """
    lines = [f"{int(c)} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}" for c, xc, yc, w, h in labels]
    Path(path).write_text("\n".join(lines) + ("\n" if lines else ""))
    return Path(path)


def yolo_to_xyxy(labels: np.ndarray, width: int, height: int) -> np.ndarray:
    """Convert normalised YOLO boxes to pixel corner coordinates.

    Parameters
    ----------
    labels : numpy.ndarray
        Shape ``(n, 5)`` rows of ``class xc yc w h``.
    width : int
        Image width in pixels.
    height : int
        Image height in pixels.

    Returns
    -------
    numpy.ndarray
        Shape ``(n, 4)`` rows of ``x1 y1 x2 y2``.
    """
    xc, yc, w, h = labels[:, 1] * width, labels[:, 2] * height, labels[:, 3] * width, labels[:, 4] * height
    return np.stack([xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2], axis=1)


def find_label_file(image_path: Path, unique_label_index: Dict[str, Path]) -> Optional[Path]:
    """Locate the YOLO label file that belongs to an image.

    Three layouts are recognised, in this order:

    1. Ultralytics/Roboflow convention: the last ``images`` folder in the
       image path is replaced by ``labels`` (e.g. ``014/images/a.jpg`` ->
       ``014/labels/a.txt`` or ``train/images/a.jpg`` -> ``train/labels/a.txt``).
    2. A ``.txt`` file next to the image with the same stem.
    3. A ``.txt`` file with the same stem elsewhere in the dataset, used only
       when that stem is unique so labels are never borrowed from another
       sub-dataset.

    Parameters
    ----------
    image_path : pathlib.Path
        Image file.
    unique_label_index : dict of str to pathlib.Path
        Map from file stem to label path for ``.txt`` stems that occur once
        in the dataset.

    Returns
    -------
    pathlib.Path or None
        The label file, or ``None`` if no candidate exists.
    """
    parts = image_path.parts
    if "images" in parts:
        cut = len(parts) - 1 - parts[::-1].index("images")
        candidate = Path(*parts[:cut], "labels", *parts[cut + 1:]).with_suffix(".txt")
        if candidate.exists():
            return candidate
    sibling = image_path.with_suffix(".txt")
    if sibling.exists():
        return sibling
    return unique_label_index.get(image_path.stem)


def file_digest(path: Path, chunk_size: int = 1 << 20) -> str:
    """MD5 digest of a file's bytes, used to detect duplicate images.

    Parameters
    ----------
    path : pathlib.Path
        File to hash.
    chunk_size : int, default=1048576
        Bytes read per chunk.

    Returns
    -------
    str
        Hexadecimal digest.
    """
    digest = hashlib.md5()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def find_labeled_pairs(source_dir: Path) -> List[Tuple[Path, Path]]:
    """Pair every unique image in a dataset with its non-empty YOLO label file.

    The dataset is searched recursively, so a folder of sub-datasets (e.g.
    ``014/images`` + ``014/labels``, ``ssl_active_1/images`` + ...), a single
    ``images/`` + ``labels/`` folder, or a flat folder all work. Stray ``.txt``
    files such as split lists (``014.txt``) are ignored because no image
    matches them. Byte-identical images that appear in several sub-datasets
    are kept once, so the same image can never land in both train and
    validation.

    Parameters
    ----------
    source_dir : pathlib.Path
        Root of the labelled detection dataset.

    Returns
    -------
    list of tuple of pathlib.Path
        ``(image_path, label_path)`` pairs, one per unique image.

    Raises
    ------
    RuntimeError
        If no image has a non-empty label file; the message reports what was
        found.
    """
    source_dir = Path(source_dir)
    images = list_images(source_dir)
    stems = Counter(path.stem for path in source_dir.rglob("*.txt"))
    unique_index = {p.stem: p for p in source_dir.rglob("*.txt") if stems[p.stem] == 1}
    matched = [(img, find_label_file(img, unique_index)) for img in images]
    matched = [(img, lbl) for img, lbl in matched if lbl is not None]
    labelled = [(img, lbl) for img, lbl in matched if len(read_yolo_labels(lbl))]
    if not labelled:
        raise RuntimeError(
            f"No labelled images found in {source_dir}: {len(images)} images, "
            f"{sum(stems.values())} .txt files, {len(matched)} images with a matching label file, "
            f"{len(matched) - len(labelled)} of them empty. Labels must be YOLO text files (class xc yc w h) "
            f"stored in a 'labels' folder next to the 'images' folder, or next to the image."
        )
    seen, pairs = set(), []
    for img, lbl in labelled:
        key = file_digest(img)
        if key not in seen:
            seen.add(key)
            pairs.append((img, lbl))
    print(f"Detection data: {len(images)} images | {len(labelled)} with boxes | "
          f"{len(labelled) - len(pairs)} duplicates removed | {len(pairs)} unique labelled images.")
    return pairs


def unique_stem(image_path: Path, source_dir: Path) -> str:
    """File stem that stays unique when images from sub-folders are merged.

    Parameters
    ----------
    image_path : pathlib.Path
        Image inside ``source_dir``.
    source_dir : pathlib.Path
        Dataset root.

    Returns
    -------
    str
        Relative folders (without ``images``) and the stem joined by ``__``,
        e.g. ``014__IMG_0001`` for ``014/images/IMG_0001.jpg``.
    """
    relative = image_path.relative_to(source_dir)
    folders = [part for part in relative.parts[:-1] if part != "images"]
    return "__".join([*folders, relative.stem])


def copy_pairs(pairs: Sequence[Tuple[Path, Path]], source_dir: Path, image_dir: Path, label_dir: Path,
               single_class: bool) -> None:
    """Copy image/label pairs into a split folder under collision-free names.

    Parameters
    ----------
    pairs : sequence of tuple of pathlib.Path
        ``(image_path, label_path)`` pairs.
    source_dir : pathlib.Path
        Dataset root, used to build unique names with :func:`unique_stem`.
    image_dir : pathlib.Path
        Destination image folder.
    label_dir : pathlib.Path
        Destination label folder.
    single_class : bool
        Rewrite every class id to ``0``.
    """
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    for image_path, label_path in pairs:
        stem = unique_stem(image_path, source_dir)
        shutil.copy2(image_path, image_dir / f"{stem}{image_path.suffix.lower()}")
        labels = read_yolo_labels(label_path)
        if single_class:
            labels[:, 0] = 0
        write_yolo_labels(labels, label_dir / f"{stem}.txt")


def top_level_folder(image_path: Path, source_dir: Path) -> str:
    """Name of the first folder below ``source_dir`` that contains an image.

    Parameters
    ----------
    image_path : pathlib.Path
        Image inside ``source_dir``.
    source_dir : pathlib.Path
        Dataset root.

    Returns
    -------
    str
        Top-level sub-folder name, or ``"."`` for images directly in the root.
    """
    relative = image_path.relative_to(source_dir)
    return relative.parts[0] if len(relative.parts) > 1 else "."


def split_pairs(pairs: List[Tuple[Path, Path]], source_dir: Path, val_ratio: float, seed: int,
                split_by: str = "image") -> Tuple[list, list]:
    """Split pairs into train and validation sets.

    Parameters
    ----------
    pairs : list of tuple of pathlib.Path
        ``(image_path, label_path)`` pairs.
    source_dir : pathlib.Path
        Dataset root.
    val_ratio : float
        Validation fraction (of images, or of folders when ``split_by="folder"``).
    seed : int
        Random seed.
    split_by : {"image", "folder"}, default="image"
        ``"image"`` splits images at random. ``"folder"`` keeps every
        top-level sub-folder (sequence) entirely in train or in validation,
        which prevents near-identical neighbouring frames from leaking across
        the split.

    Returns
    -------
    train_pairs, val_pairs : list
        The two subsets.
    """
    if split_by == "image":
        return train_test_split(pairs, test_size=val_ratio, random_state=seed)
    if split_by != "folder":
        raise ValueError("split_by must be 'image' or 'folder'.")
    groups = [top_level_folder(img, source_dir) for img, _ in pairs]
    splitter = GroupShuffleSplit(n_splits=1, test_size=val_ratio, random_state=seed)
    train_idx, val_idx = next(splitter.split(pairs, groups=groups))
    print("Validation folders:", sorted({groups[i] for i in val_idx}))
    return [pairs[i] for i in train_idx], [pairs[i] for i in val_idx]


def prepare_detection_split(
    source_dir: Path,
    split_dir: Path,
    class_names: Sequence[str],
    val_ratio: float = 0.2,
    max_train_images: Optional[int] = 200,
    seed: int = 42,
    split_by: str = "image",
    test_ratio: float = 0.0,
) -> Path:
    """Create a fresh train/val(/test) split and its Ultralytics ``dataset.yaml``.

    Parameters
    ----------
    source_dir : pathlib.Path
        Labelled detection dataset (any layout accepted by
        :func:`find_labeled_pairs`).
    split_dir : pathlib.Path
        Output folder (deleted and recreated). Keep it outside ``source_dir``.
    class_names : sequence of str
        Class names; a single name forces every label to class ``0``.
    val_ratio : float, default=0.2
        Validation fraction.
    max_train_images : int or None, default=200
        Number of training images kept after splitting (low-label regime);
        ``None`` keeps them all. The validation split is never reduced, so
        every training-set size is scored on the same images.
    seed : int, default=42
        Seed for subsetting and splitting.
    split_by : {"image", "folder"}, default="image"
        Split strategy, see :func:`split_pairs`.
    test_ratio : float, default=0.0
        Fraction of the data held out as a test split (never used for tuning).
        ``val_ratio`` and ``test_ratio`` are both fractions of the full data.

    Returns
    -------
    pathlib.Path
        Path of the written ``dataset.yaml``.
    """
    source_dir, split_dir = Path(source_dir), Path(split_dir)
    if split_dir.resolve().is_relative_to(source_dir.resolve()):
        raise ValueError("output_dir must be outside the detection dataset folder.")
    if split_dir.exists():
        shutil.rmtree(split_dir)
    pairs = find_labeled_pairs(source_dir)
    test_pairs: list = []
    if test_ratio > 0:
        if val_ratio + test_ratio >= 1:
            raise ValueError("val_ratio and test_ratio must leave data for training.")
        pairs, test_pairs = split_pairs(pairs, source_dir, test_ratio, seed, split_by)
        val_ratio = val_ratio / (1.0 - test_ratio)
    train_pairs, val_pairs = split_pairs(pairs, source_dir, val_ratio, seed, split_by)
    available = len(train_pairs)
    train_pairs = subsample(train_pairs, max_train_images, seed)
    print(f"Training images: {len(train_pairs)} of {available} available")
    single_class = len(class_names) == 1
    splits = [("train", train_pairs), ("val", val_pairs)] + ([("test", test_pairs)] if test_pairs else [])
    for name, subset in splits:
        copy_pairs(subset, source_dir, split_dir / "images" / name, split_dir / "labels" / name, single_class)
    print(f"Detection split: {len(train_pairs)} train | {len(val_pairs)} val -> {split_dir}")

    yaml_path = split_dir / "dataset.yaml"
    yaml_path.write_text(yaml.safe_dump({
        "path": str(split_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        **({"test": "images/test"} if test_pairs else {}),
        "names": dict(enumerate(class_names)),
    }))
    return yaml_path


# Detection: fine-tuning and validation
@dataclass
class DetectionEvalConfig:
    """Settings for comparing variants by detector fine-tuning.

    Parameters
    ----------
    source_dir : str or pathlib.Path
        Labelled detection dataset (``images/`` and ``labels/``).
    output_dir : str or pathlib.Path
        Folder for the split, initial weights, runs and plots.
    weights : WeightSources
        Initial-weight locations.
    class_names : tuple of str, default=("cotton_boll",)
        Detection classes.
    variants : tuple of str, default=("lejepa", "coco_backbone")
        Variants to fine-tune and compare. The default pair differs only in
        the backbone (neck and head start from random weights in both); add
        ``"coco"`` for the fully COCO-pretrained reference.
    val_ratio : float, default=0.2
        Validation fraction.
    test_ratio : float, default=0.0
        Held-out test fraction (used only by final reporting, never tuning).
    max_train_images : int or None, default=200
        Training images used for fine-tuning, drawn after the split so the
        validation set stays fixed; ``None`` uses all of them.
    split_by : {"image", "folder"}, default="image"
        ``"image"`` splits images at random; ``"folder"`` keeps each top-level
        sub-folder (sequence) wholly in train or validation.
    image_size : int, default=640
        Training and validation image size (multiple of 32). Use the same
        value as the pretraining ``image_size``.
    batch_size : int, default=16
        Batch size.
    epochs : int, default=40
        Fine-tuning epochs.
    optimizer : str, default="AdamW"
        Ultralytics optimiser name.
    lr0 : float, default=0.002
        Initial learning rate.
    warmup_epochs : int, default=5
        Learning-rate warmup epochs.
    cos_lr : bool, default=True
        Use cosine learning-rate decay.
    lrf : float, default=0.01
        Final learning-rate fraction.
    weight_decay : float, default=1e-4
        Weight decay.
    freeze : int or None, default=None
        Number of leading layers to freeze (``10`` freezes the backbone).
    freeze_backbone_epochs : int, default=0
        Freeze the backbone for this many initial epochs, then unfreeze it.
    backbone_lr_mult : float, default=1.0
        Multiplier applied to the backbone learning rate.
    close_mosaic : int, default=15
        Epochs at the end without mosaic augmentation.
    patience : int, default=50
        Early-stopping patience.
    plots : bool, default=False
        Save Ultralytics training plots.
    workers : int, default=0
        Data-loading workers.
    amp : bool, default=False
        Mixed precision (disabled for MPS/CPU stability).
    conf : float, default=0.25
        Confidence threshold for overlay visualisations only.
    seed : int, default=42
        Seed for splitting and training.
    device : str or None, default=None
        Torch device string; ``None`` selects automatically.
    val_conf : float, default=0.01
        Confidence threshold for the per-epoch validation during training. The
        Ultralytics default (0.001) floods NMS with candidates, which is very
        slow on MPS and trips the NMS time limit (dropping detections).
        Final :func:`validate_detector` scoring keeps the default.
    train_overrides : dict, default={}
        Extra keyword arguments forwarded to ``YOLO.train``.
    """

    source_dir: Path
    output_dir: Path
    weights: WeightSources
    class_names: Tuple[str, ...] = ("cotton_boll",)
    variants: Tuple[str, ...] = ("lejepa", "coco_backbone")
    val_ratio: float = 0.2
    test_ratio: float = 0.0
    max_train_images: Optional[int] = 200
    split_by: str = "image"
    image_size: int = 640
    batch_size: int = 16
    epochs: int = 40
    optimizer: str = "AdamW"
    lr0: float = 0.002
    lrf: float = 0.01
    warmup_epochs: int = 5
    cos_lr: bool = True
    weight_decay: float = 1e-4
    freeze: Optional[int] = None
    freeze_backbone_epochs: int = 0
    backbone_lr_mult: float = 1.0
    close_mosaic: int = 15
    patience: int = 50
    plots: bool = False
    workers: int = 0
    amp: bool = False
    conf: float = 0.25
    seed: int = 42
    device: Optional[str] = None
    val_conf: float = 0.01
    train_overrides: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.source_dir = Path(self.source_dir)
        self.output_dir = Path(self.output_dir)
        self.variants = tuple(validate_variant(v) for v in self.variants)
        validate_image_size(self.image_size)
        if not 0 <= self.freeze_backbone_epochs <= self.epochs or self.backbone_lr_mult <= 0:
            raise ValueError("freeze_backbone_epochs must be in [0, epochs] and backbone_lr_mult must be positive.")

    @property
    def split_dir(self) -> Path:
        """pathlib.Path : Folder of the generated train/val split."""
        return self.output_dir / "split_dataset"

    @property
    def runs_dir(self) -> Path:
        """pathlib.Path : Ultralytics ``project`` folder."""
        return self.output_dir / "runs"

    @property
    def init_dir(self) -> Path:
        """pathlib.Path : Folder of exported initial checkpoints."""
        return self.output_dir / "init_weights"

    @property
    def eval_dir(self) -> Path:
        """pathlib.Path : Folder of per-model predicted-vs-truth box files."""
        return self.output_dir / "eval"


def ensure_detection_split(cfg: DetectionEvalConfig) -> Path:
    """Return the ``dataset.yaml`` of the detection split, creating the split only if it is missing.

    An existing split is kept because saved detectors were trained on its
    training images; a different split could put those images in the test set.

    Parameters
    ----------
    cfg : DetectionEvalConfig
        Detection configuration.

    Returns
    -------
    pathlib.Path
        Path of ``dataset.yaml``.
    """
    data_yaml = cfg.split_dir / "dataset.yaml"
    needed = ("train", "val", "test") if cfg.test_ratio > 0 else ("train", "val")
    if data_yaml.exists() and all((cfg.split_dir / "images" / s).is_dir() for s in needed):
        print(f"Using the existing detection split in {cfg.split_dir}")
        return data_yaml
    return prepare_detection_split(cfg.source_dir, cfg.split_dir, cfg.class_names, cfg.val_ratio,
                                   cfg.max_train_images, cfg.seed, cfg.split_by, cfg.test_ratio)


def detection_init_weights(variant: str, sources: WeightSources, export_dir: Path,
                           name: Optional[str] = None) -> str:
    """Return the weights ``YOLO(...)`` should start from for a variant.

    Parameters
    ----------
    variant : str
        One of :data:`VARIANTS`.
    sources : WeightSources
        Weight locations.
    export_dir : pathlib.Path
        Folder where backbone-only checkpoints are written.
    name : str or None, default=None
        File-name stem of the exported checkpoint; defaults to ``variant``.
        Distinct names let several checkpoints of one variant coexist.

    Returns
    -------
    str
        A ``.yaml`` definition or a ``.pt`` checkpoint path.
    """
    validate_variant(variant)
    if variant == "coco":
        return str(sources.coco_weights)
    if variant == "scratch":
        return str(sources.model_cfg)
    backbone = build_backbone_for_variant(variant, sources)
    pretrain_cfg = read_pretrain_config(sources.lejepa_checkpoint)
    transfer = pretrain_cfg.get("transfer", "backbone")
    init_path = export_backbone_to_yolo(
        backbone, Path(export_dir) / f"{name or variant}_init.pt", sources.model_cfg, transfer=transfer
    )
    transferred_layers = 10 if transfer == "backbone" else len(backbone.layers)
    max_diff = verify_backbone_transfer(init_path, backbone, transferred_layers)
    if max_diff != 0.0:
        raise RuntimeError(f"Backbone transfer for '{variant}' failed: max |difference| = {max_diff:.3e}")
    print(f"[{name or variant}] layers 0-{transferred_layers - 1} verified in {init_path}")
    return str(init_path)


def verify_backbone_transfer(init_weights: Path, backbone: YOLOv8MultiScaleBackbone,
                             num_layers: Optional[int] = None) -> float:
    """Measure how exactly a detector checkpoint reproduces a backbone.

    Every tensor of ``backbone`` (weights, biases and BatchNorm statistics)
    is compared with the matching tensor of the detector loaded from
    ``init_weights``.

    Parameters
    ----------
    init_weights : pathlib.Path
        Ultralytics checkpoint written by
        :func:`core_pretraining.export_backbone_to_yolo`.
    backbone : YOLOv8MultiScaleBackbone
        Backbone that should have been transferred.

    Returns
    -------
    float
        Largest absolute element-wise difference; ``0.0`` means an exact copy.

    Raises
    ------
    KeyError
        If the two state dictionaries do not have the same keys.
    """
    num_layers = num_layers or len(backbone.layers)
    source = nn.ModuleList(list(backbone.layers[:num_layers])).state_dict()
    detector = YOLO(str(init_weights)).model
    target = nn.ModuleList(list(detector.model[:num_layers])).state_dict()
    if source.keys() != target.keys():
        raise KeyError("Backbone and detector layer keys differ.")
    return max(float((source[k].float().cpu() - target[k].float().cpu()).abs().max()) for k in source)


DETECTOR_PARTS = ("backbone", "neck", "head")
EXPECTED_COCO_SHARE = {
    "lejepa": {"backbone": 0.0, "neck": 0.0, "head": 0.0},
    "scratch": {"backbone": 0.0, "neck": 0.0, "head": 0.0},
    "coco_backbone": {"backbone": 1.0, "neck": 0.0, "head": 0.0},
}


def coco_state_dict(sources: WeightSources) -> Dict[str, torch.Tensor]:
    """Load the COCO ``DetectionModel`` weights used as the audit reference.

    Parameters
    ----------
    sources : WeightSources
        Weight locations; ``sources.coco_weights`` is loaded.

    Returns
    -------
    dict of str to torch.Tensor
        CPU copy of the COCO detector state dictionary.
    """
    try:
        model = YOLO(str(sources.coco_weights))
    except ConnectionError as exc:
        raise ConnectionError(
            f"Could not load COCO weights {sources.coco_weights!r}; Ultralytics could not download them. "
            "Download yolov8n.pt manually and pass its local path as "
            "WeightSources(..., coco_weights='/path/to/yolov8n.pt') to run without network access."
        ) from exc
    return {k: v.detach().cpu().clone() for k, v in model.model.state_dict().items()}


def detector_part(layer_index: int, num_layers: int, backbone_layers: int = 10) -> str:
    """Name the detector part that a layer index belongs to.

    Parameters
    ----------
    layer_index : int
        Index of the layer in ``DetectionModel.model``.
    num_layers : int
        Total number of layers; the last one is the Detect head.
    backbone_layers : int, default=10
        Number of leading backbone layers.

    Returns
    -------
    str
        ``"backbone"``, ``"neck"`` or ``"head"``.
    """
    if layer_index < backbone_layers:
        return "backbone"
    return "head" if layer_index == num_layers - 1 else "neck"


def coco_share_by_part(model: nn.Module, coco_state: Dict[str, torch.Tensor]) -> Dict[str, float]:
    """Fraction of trainable tensors in each detector part identical to COCO.

    Only trainable parameters with the same name and shape in both models are
    compared. Fixed buffers and the non-trainable DFL projection (identical in
    every YOLOv8 model by construction) are ignored, as are head tensors whose
    shape changed because the number of classes differs.

    Parameters
    ----------
    model : torch.nn.Module
        Ultralytics ``DetectionModel`` to inspect.
    coco_state : dict of str to torch.Tensor
        State dictionary of the COCO ``DetectionModel``.

    Returns
    -------
    dict of str to float
        Share of compared tensors equal to COCO, per part (``nan`` if none).
    """
    num_layers = len(model.model)
    equal = {part: 0 for part in DETECTOR_PARTS}
    total = {part: 0 for part in DETECTOR_PARTS}
    for name, param in model.named_parameters():
        reference = coco_state.get(name)
        if ".dfl." in name or reference is None or reference.shape != param.shape:
            continue
        part = detector_part(int(name.split(".")[1]), num_layers)
        total[part] += 1
        equal[part] += int(torch.equal(param.detach().float().cpu(), reference.float().cpu()))
    return {part: equal[part] / total[part] if total[part] else float("nan") for part in DETECTOR_PARTS}


def check_initialisation(variant: str, shares: Dict[str, float]) -> None:
    """Fail if a variant does not start from the weights it claims to.

    Parameters
    ----------
    variant : str
        One of :data:`VARIANTS`.
    shares : dict of str to float
        Output of :func:`coco_share_by_part`.

    Raises
    ------
    RuntimeError
        If, for example, the neck or head of ``"lejepa"`` or
        ``"coco_backbone"`` contains COCO weights.
    """
    expected = EXPECTED_COCO_SHARE.get(variant)
    if expected is None:
        return
    wrong = {part: shares[part] for part, value in expected.items() if shares[part] != value}
    if wrong:
        raise RuntimeError(f"Variant '{variant}' starts from unexpected weights: share identical to "
                           f"COCO {wrong}, expected {expected}.")


def record_initialisation(trainer, *, variant: str, coco_state: Dict[str, torch.Tensor],
                          report: Dict[str, float]) -> None:
    """Ultralytics ``on_train_start`` callback that audits the model being trained.

    It inspects ``trainer.model`` - the network Ultralytics actually
    optimises - so any weight loading done inside Ultralytics is caught.

    Parameters
    ----------
    trainer : ultralytics.engine.trainer.BaseTrainer
        Trainer passed by Ultralytics.
    variant : str
        Variant being trained.
    coco_state : dict of str to torch.Tensor
        State dictionary of the COCO ``DetectionModel``.
    report : dict
        Filled in place with ``coco_share_<part>`` entries.

    Raises
    ------
    RuntimeError
        Propagated from :func:`check_initialisation`, stopping training.
    """
    model = trainer.model.module if hasattr(trainer.model, "module") else trainer.model
    shares = coco_share_by_part(model, coco_state)
    report.update({f"coco_share_{part}": value for part, value in shares.items()})
    print(f"[{variant}] share of tensors identical to COCO: "
          + ", ".join(f"{part}={value:.2f}" for part, value in shares.items()))
    check_initialisation(variant, shares)


def set_backbone_lr_multiplier(trainer, multiplier: float) -> None:
    model = trainer.model.module if hasattr(trainer.model, "module") else trainer.model
    backbone_ids = {id(param) for layer in model.model[:10] for param in layer.parameters()}
    optimizer = trainer.optimizer
    for group in list(optimizer.param_groups):
        backbone, other = [], []
        for param in group["params"]:
            (backbone if id(param) in backbone_ids else other).append(param)
        if not backbone:
            continue
        if other:
            group["params"] = other
            backbone_group = {key: value for key, value in group.items() if key != "params"}
            backbone_group["params"] = backbone
            optimizer.add_param_group(backbone_group)
            group = optimizer.param_groups[-1]
        group["lr"] *= multiplier
        if "initial_lr" in group:
            group["initial_lr"] *= multiplier
    scheduler = getattr(trainer, "scheduler", None)
    if scheduler is not None and hasattr(scheduler, "base_lrs"):
        scheduler.base_lrs = [group.get("initial_lr", group["lr"]) for group in optimizer.param_groups]
        if hasattr(scheduler, "lr_lambdas") and scheduler.lr_lambdas:
            scheduler.lr_lambdas.extend([scheduler.lr_lambdas[-1]] *
                                        (len(optimizer.param_groups) - len(scheduler.lr_lambdas)))


def apply_backbone_freeze_warmup(trainer, freeze_epochs: int) -> None:
    model = trainer.model.module if hasattr(trainer.model, "module") else trainer.model
    frozen = int(trainer.epoch) < freeze_epochs
    for layer in model.model[:10]:
        layer.requires_grad_(not frozen)
        if frozen:
            layer.eval()


# Ultralytics stores checkpoints in half precision, which clips larger magnitudes (e.g. BatchNorm variances).
FP16_MAX = float(torch.finfo(torch.float16).max)  # 65504


def clipped_values(state: Dict[str, torch.Tensor], at_limit: bool = False) -> Dict[str, int]:
    """Count the values per tensor that half precision cannot hold.

    Parameters
    ----------
    state : dict of str to torch.Tensor
        State dictionary.
    at_limit : bool, default=False
        Also count values equal to the limit, i.e. those already clipped in a saved checkpoint.

    Returns
    -------
    dict of str to int
        Only tensors with at least one such value.
    """
    counts = {}
    for name, tensor in state.items():
        if tensor.is_floating_point():
            size = tensor.detach().float().abs()
            count = int((size >= FP16_MAX if at_limit else size > FP16_MAX).sum())
            if count:
                counts[name] = count
    return counts


def remember_unclipped_values(trainer, store: Dict[str, Dict[str, torch.Tensor]]) -> None:
    """Keep the tensors that were clipped when Ultralytics just saved ``last.pt`` / ``best.pt``."""
    state = trainer.ema.ema.state_dict()
    values = {name: state[name].detach().cpu().float().clone() for name in clipped_values(state)}
    store["last.pt"] = values
    if trainer.best_fitness == trainer.fitness:  # the same condition under which best.pt is written
        store["best.pt"] = values


def write_full_precision(weights: Path, values: Dict[str, torch.Tensor], output: Optional[Path] = None) -> Path:
    """Save a checkpoint in full precision with some of its tensors replaced.

    Parameters
    ----------
    weights : pathlib.Path
        Ultralytics checkpoint.
    values : dict of str to torch.Tensor
        Tensors to put back, by name in the detector state dictionary.
    output : pathlib.Path or None, default=None
        Destination; ``None`` replaces ``weights``.

    Returns
    -------
    pathlib.Path
        The written file.
    """
    weights = Path(weights)
    output = Path(output or weights)
    checkpoint = torch.load(weights, map_location="cpu", weights_only=False)
    model = checkpoint["model"].float()
    state = model.state_dict()
    with torch.no_grad():
        for name, value in values.items():
            state[name].copy_(value)
    temporary = output.with_name(output.name + ".tmp")
    torch.save({**checkpoint, "model": model}, temporary)
    temporary.replace(output)
    return output


def restore_frozen_backbone(weights: Path, variant: str, sources: WeightSources) -> Path:
    """Undo half-precision clipping in the backbone of a frozen-backbone detector.

    A frozen backbone equals the pretrained one, so its clipped values can be
    restored exactly. Call this only after the backbone was confirmed frozen.

    Parameters
    ----------
    weights : pathlib.Path
        Detector checkpoint; it is never modified.
    variant : str
        Variant whose pretrained backbone is copied back.
    sources : WeightSources
        Location of the pretrained weights.

    Returns
    -------
    pathlib.Path
        ``best_exact_backbone.pt`` next to ``weights``, or ``weights`` itself
        when nothing was clipped or the pretrained weights are unavailable.
    """
    source = sources.lejepa_checkpoint if variant == "lejepa" else sources.coco_weights
    if not Path(source).is_file():
        return Path(weights)
    reference = nn.ModuleList(list(build_backbone_for_variant(variant, sources).layers[:BACKBONE_LAYERS])).state_dict()
    current = YOLO(str(weights)).model.state_dict()
    lost = [name for name in clipped_values(reference)
            if not torch.equal(reference[name].cpu().float(), current[f"model.{name}"].cpu().float())]
    if not lost:
        return Path(weights)
    output = write_full_precision(weights, {f"model.{name}": tensor for name, tensor in reference.items()},
                                  Path(weights).with_name("best_exact_backbone.pt"))
    print(f"{weights}: half-precision storage had clipped {len(lost)} backbone tensors; "
          f"the exact pretrained backbone is restored in {output.name}.")
    return output


def keep_backbone_in_eval(trainer) -> None:
    """Keep frozen BatchNorm statistics fixed; ``freeze`` alone stops only the gradients in some versions."""
    model = trainer.model.module if hasattr(trainer.model, "module") else trainer.model
    for layer in model.model[:BACKBONE_LAYERS]:
        layer.eval()


def backbone_tensors_changed(weights: Path, variant: str, sources: WeightSources) -> Optional[Tuple[int, int]]:
    """Compare the backbone of a detector with the pretrained backbone it should start from.

    Parameters
    ----------
    weights : pathlib.Path
        Detector checkpoint.
    variant : str
        Variant whose pretrained backbone is the reference.
    sources : WeightSources
        Location of the pretrained weights.

    Returns
    -------
    tuple of int or None
        ``(changed, total)`` tensors: weights and BatchNorm statistics of the
        first ten layers. ``0`` changed means the backbone was frozen. ``None``
        when the pretrained weights are not available for comparison. Values
        clipped by half-precision storage do not count as a change.
    """
    source = sources.lejepa_checkpoint if variant == "lejepa" else sources.coco_weights
    if not Path(source).is_file():
        return None
    reference = nn.ModuleList(list(build_backbone_for_variant(variant, sources).layers[:BACKBONE_LAYERS])).state_dict()
    current = nn.ModuleList(list(YOLO(str(weights)).model.model[:BACKBONE_LAYERS])).state_dict()
    names = [name for name, tensor in reference.items() if tensor.is_floating_point()]
    changed = 0
    for name in names:
        expected, actual = reference[name].cpu().float(), current[name].cpu().float()
        if expected.shape != actual.shape:
            changed += 1
            continue
        # Checkpoints are stored in half precision: allow its rounding error and its largest value.
        expected, actual = expected.clamp(-FP16_MAX, FP16_MAX), actual.clamp(-FP16_MAX, FP16_MAX)
        tolerance = 2e-3 * max(float(expected.abs().max()), 1e-4)
        changed += not float((expected - actual).abs().max()) <= tolerance  # NaN counts as changed
    return changed, len(names)


def finetune_detector(init_weights: str, data_yaml: Path, cfg: DetectionEvalConfig,
                      run_name: str, device: str,
                      coco_state: Optional[Dict[str, torch.Tensor]] = None,
                      audit_variant: Optional[str] = None,
                      epoch_callback: Optional[Callable[[int, Dict[str, float]], None]] = None,
                      final_metrics: Optional[Dict[str, float]] = None
                      ) -> Tuple[Path, Dict[str, float]]:
    """Fine-tune a YOLOv8 detector, auditing its starting weights.

    When ``coco_state`` is given, the model Ultralytics trains is compared
    with COCO at the start of training (:func:`record_initialisation`), and
    training stops if the neck or head of a backbone-only variant is not
    random.

    Parameters
    ----------
    init_weights : str
        Starting weights from :func:`detection_init_weights`.
    data_yaml : pathlib.Path
        Ultralytics dataset file.
    cfg : DetectionEvalConfig
        Training settings.
    run_name : str
        Run folder name inside ``cfg.runs_dir``.
    device : str
        Ultralytics device string.
    coco_state : dict of str to torch.Tensor or None, default=None
        COCO ``DetectionModel`` state dictionary used for the audit.
    audit_variant : str or None, default=None
        Variant whose expected initialisation is checked; defaults to
        ``run_name``.

    epoch_callback : callable or None, default=None
        Called as ``epoch_callback(epoch, metrics)`` after each epoch's
        validation (``metrics`` is the Ultralytics metrics dictionary); it may
        raise to stop training (used for pruning).

    final_metrics : dict or None, default=None
        Filled in place with the trainer's final validation of ``best.pt`` (Ultralytics
        metric keys), so callers can reuse it instead of validating again.

    Returns
    -------
    run_dir : pathlib.Path
        The run folder (contains ``weights/best.pt`` and ``results.csv``).
    init_report : dict of str to float
        Share of tensors identical to COCO per part (empty without audit).
    """
    if str(device) == "mps":
        run_assigner_on_cpu()
    model = YOLO(init_weights)
    init_report: Dict[str, float] = {}
    if cfg.backbone_lr_mult != 1.0:
        model.add_callback("on_train_start", partial(set_backbone_lr_multiplier,
                                                     multiplier=cfg.backbone_lr_mult))
    if cfg.freeze is not None and cfg.freeze >= BACKBONE_LAYERS:
        model.add_callback("on_train_batch_start", keep_backbone_in_eval)
    if cfg.freeze_backbone_epochs:
        model.add_callback("on_train_epoch_start", partial(apply_backbone_freeze_warmup,
                                                            freeze_epochs=cfg.freeze_backbone_epochs))
    unclipped: Dict[str, Dict[str, torch.Tensor]] = {}
    model.add_callback("on_model_save", partial(remember_unclipped_values, store=unclipped))
    if epoch_callback is not None:
        model.add_callback("on_fit_epoch_end",
                           lambda trainer: epoch_callback(int(trainer.epoch), dict(trainer.metrics)))
    if coco_state is not None:
        model.add_callback("on_train_start", partial(record_initialisation, variant=audit_variant or run_name,
                                                     coco_state=coco_state, report=init_report))
    train_options = {"warmup_epochs": cfg.warmup_epochs, "cos_lr": cfg.cos_lr, "conf": cfg.val_conf,
                     **cfg.train_overrides}
    model.train(
        data=str(data_yaml), epochs=cfg.epochs, imgsz=cfg.image_size, batch=cfg.batch_size,
        device=device, optimizer=cfg.optimizer, lr0=cfg.lr0, lrf=cfg.lrf,
        weight_decay=cfg.weight_decay, freeze=cfg.freeze, close_mosaic=cfg.close_mosaic,
        patience=cfg.patience, workers=cfg.workers, amp=cfg.amp, seed=cfg.seed,
        project=str(cfg.runs_dir), name=run_name, exist_ok=True, plots=cfg.plots, val=True,
        **train_options,
    )
    if final_metrics is not None:
        final_metrics.update(model.trainer.metrics)
    run_dir = Path(model.trainer.save_dir)
    for file_name, values in unclipped.items():
        if values and (run_dir / "weights" / file_name).is_file():
            write_full_precision(run_dir / "weights" / file_name, values)
            print(f"[{run_name}] {file_name} saved in full precision ({len(values)} tensors exceed the "
                  f"half-precision limit of {FP16_MAX:.0f}).")
    return run_dir, init_report


def validate_detector(weights: Path, data_yaml: Path, cfg: DetectionEvalConfig,
                      run_name: str, device: str, split: str = "val", conf: Optional[float] = None,
                      max_det: Optional[int] = None) -> Dict[str, float]:
    """Compute detection metrics on the validation (or test) split.

    The default low confidence threshold of Ultralytics is kept so mAP is
    integrated over the full precision-recall curve.

    Parameters
    ----------
    weights : pathlib.Path
        Trained detector (``best.pt``).
    data_yaml : pathlib.Path
        Ultralytics dataset file.
    cfg : DetectionEvalConfig
        Evaluation settings.
    run_name : str
        Name of the validation output folder.
    device : str
        Ultralytics device string.
    split : {"train", "val", "test"}, default="val"
        Split to score.
    conf, max_det : float or int or None, default=None
        ``None`` keeps the Ultralytics defaults (conf=0.001, max_det=300), i.e. standard final eval.

    Returns
    -------
    dict of str to float
        ``precision``, ``recall``, ``f1``, ``mAP50``, ``mAP50-95`` and ``mAP75``.
    """
    extra = {k: v for k, v in (("conf", conf), ("max_det", max_det)) if v is not None}
    metrics = YOLO(str(weights)).val(
        data=str(data_yaml), imgsz=cfg.image_size, batch=cfg.batch_size, device=device,
        split=split, plots=False, project=str(cfg.runs_dir), name=f"{run_name}_{split}", exist_ok=True,
        **extra,
    )
    box = metrics.box
    precision, recall = float(box.mp), float(box.mr)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    return {"precision": precision, "recall": recall, "f1": f1,
            "mAP50": float(box.map50), "mAP50-95": float(box.map),
            "mAP75": float(box.all_ap[:, 5].mean()) if getattr(box, "all_ap", None) is not None else float("nan")}


BOX_COLUMNS = ("image_id", "status", "class", "confidence", "iou",
               "gt_x1", "gt_y1", "gt_x2", "gt_y2", "pred_x1", "pred_y1", "pred_x2", "pred_y2")


def pairwise_iou(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Intersection over union of every pair of boxes.

    Parameters
    ----------
    boxes_a : numpy.ndarray
        Shape ``(n, 4)`` rows of ``x1 y1 x2 y2``.
    boxes_b : numpy.ndarray
        Shape ``(m, 4)`` rows of ``x1 y1 x2 y2``.

    Returns
    -------
    numpy.ndarray
        Shape ``(n, m)`` IoU matrix.
    """
    top_left = np.maximum(boxes_a[:, None, :2], boxes_b[None, :, :2])
    bottom_right = np.minimum(boxes_a[:, None, 2:], boxes_b[None, :, 2:])
    inter = np.clip(bottom_right - top_left, 0, None).prod(axis=2)
    area_a = (boxes_a[:, 2:] - boxes_a[:, :2]).prod(axis=1)
    area_b = (boxes_b[:, 2:] - boxes_b[:, :2]).prod(axis=1)
    union = area_a[:, None] + area_b[None, :] - inter
    return np.divide(inter, union, out=np.zeros_like(inter, dtype=float), where=union > 0)


def match_boxes(gt_boxes: np.ndarray, gt_classes: np.ndarray, pred_boxes: np.ndarray,
                pred_classes: np.ndarray, scores: np.ndarray,
                iou_threshold: float = 0.5) -> List[dict]:
    """Greedily match predictions to ground truth, highest confidence first.

    A prediction matches the unmatched same-class ground-truth box of highest
    IoU if that IoU reaches ``iou_threshold``.

    Parameters
    ----------
    gt_boxes : numpy.ndarray
        Shape ``(g, 4)`` pixel ``x1 y1 x2 y2``.
    gt_classes : numpy.ndarray
        Shape ``(g,)`` class ids.
    pred_boxes : numpy.ndarray
        Shape ``(p, 4)`` pixel ``x1 y1 x2 y2``.
    pred_classes : numpy.ndarray
        Shape ``(p,)`` class ids.
    scores : numpy.ndarray
        Shape ``(p,)`` confidences.
    iou_threshold : float, default=0.5
        Minimum IoU of a match.

    Returns
    -------
    list of dict
        One record per matched pair (``TP``), unmatched prediction (``FP``)
        or unmatched ground truth (``FN``); keys are :data:`BOX_COLUMNS`
        without ``image_id``.
    """
    ious = pairwise_iou(gt_boxes, pred_boxes) if len(gt_boxes) and len(pred_boxes) else np.zeros((len(gt_boxes), len(pred_boxes)))
    taken, records = set(), []
    for p in np.argsort(-scores):
        candidates = [(ious[g, p], g) for g in range(len(gt_boxes))
                      if g not in taken and gt_classes[g] == pred_classes[p]]
        best_iou, best_gt = max(candidates, default=(0.0, None))
        pred = dict(zip(("pred_x1", "pred_y1", "pred_x2", "pred_y2"), map(float, pred_boxes[p])))
        if best_gt is not None and best_iou >= iou_threshold:
            taken.add(best_gt)
            gt = dict(zip(("gt_x1", "gt_y1", "gt_x2", "gt_y2"), map(float, gt_boxes[best_gt])))
            records.append({"status": "TP", "class": int(pred_classes[p]), "confidence": float(scores[p]),
                            "iou": float(best_iou), **gt, **pred})
        else:
            records.append({"status": "FP", "class": int(pred_classes[p]), "confidence": float(scores[p]),
                            "iou": np.nan, **pred})
    for g in range(len(gt_boxes)):
        if g not in taken:
            records.append({"status": "FN", "class": int(gt_classes[g]), "confidence": np.nan, "iou": np.nan,
                            **dict(zip(("gt_x1", "gt_y1", "gt_x2", "gt_y2"), map(float, gt_boxes[g])))})
    return records


def save_box_predictions(weights: Path, image_dir: Path, label_dir: Path, out_path: Path, image_size: int,
                         conf: float, device: str, iou_threshold: float = 0.5) -> Path:
    """Save predicted and ground-truth boxes of every image of a split.

    Images with neither boxes nor predictions get one row with status
    ``"EMPTY"`` so every image id appears in the file.

    Parameters
    ----------
    weights : pathlib.Path
        Trained detector (``best.pt``).
    image_dir : pathlib.Path
        Images of the evaluation split.
    label_dir : pathlib.Path
        YOLO labels of the split.
    out_path : pathlib.Path
        Destination ``.csv`` with :data:`BOX_COLUMNS`; boxes are pixel
        ``x1 y1 x2 y2``, ``image_id`` is the image file name.
    image_size : int
        Inference size.
    conf : float
        Confidence threshold of the saved predictions.
    device : str
        Ultralytics device string.
    iou_threshold : float, default=0.5
        Minimum IoU for a TP match.

    Returns
    -------
    pathlib.Path
        The written file.
    """
    model = YOLO(str(weights))
    rows = []
    for image_path in list_images(image_dir):
        width, height = load_rgb(image_path).size
        labels = read_yolo_labels(Path(label_dir) / f"{image_path.stem}.txt")
        result = model.predict(str(image_path), imgsz=image_size, conf=conf, device=device, verbose=False)[0]
        boxes = result.boxes
        records = match_boxes(yolo_to_xyxy(labels, width, height), labels[:, 0].astype(int),
                              boxes.xyxy.cpu().numpy().reshape(-1, 4), boxes.cls.cpu().numpy().astype(int),
                              boxes.conf.cpu().numpy(), iou_threshold)
        rows.extend({"image_id": image_path.name, **record}
                    for record in records or [{"status": "EMPTY"}])
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).reindex(columns=list(BOX_COLUMNS)).to_csv(out_path, index=False)
    return out_path


def load_training_log(run_dir: Path) -> pd.DataFrame:
    """Read an Ultralytics ``results.csv`` with clean column names.

    Parameters
    ----------
    run_dir : pathlib.Path
        Run folder returned by :func:`finetune_detector`.

    Returns
    -------
    pandas.DataFrame
        Per-epoch training log.
    """
    log = pd.read_csv(Path(run_dir) / "results.csv")
    log.columns = [c.strip() for c in log.columns]
    return log


# Linear probe: data
ANNOTATION_NAME_KEYS = ("file_name", "filename", "image", "image_name", "name", "path")
ANNOTATION_LABEL_KEYS = ("label", "status", "class", "category", "plot_status")


def normalize_label(text: str) -> str:
    """Canonical form of a class name for tolerant matching.

    Parameters
    ----------
    text : str
        Raw label such as ``"In Plot"`` or ``"between-plots"``.

    Returns
    -------
    str
        Lower-case label with spaces and hyphens replaced by underscores.
    """
    return str(text).strip().lower().replace(" ", "_").replace("-", "_")


def find_annotation_file(image_dir: Path) -> Path:
    """Find the JSON annotation file inside a classification dataset folder.

    Parameters
    ----------
    image_dir : pathlib.Path
        Dataset folder.

    Returns
    -------
    pathlib.Path
        ``annotations.json`` if present, otherwise the only ``.json`` file.

    Raises
    ------
    FileNotFoundError
        If no JSON file, or several without an ``annotations.json``, exist.
    """
    candidates = sorted(Path(image_dir).rglob("*.json"))
    preferred = [p for p in candidates if p.name.lower() == "annotations.json"]
    if preferred:
        return preferred[0]
    if len(candidates) == 1:
        return candidates[0]
    raise FileNotFoundError(f"Expected one JSON annotation file in {image_dir}, found {len(candidates)}: "
                            f"{[p.name for p in candidates]}. Set annotation_path explicitly.")


def first_present(record: dict, keys: Sequence[str]) -> Optional[str]:
    """Return the value of the first key of ``keys`` present in ``record``.

    Parameters
    ----------
    record : dict
        Annotation record.
    keys : sequence of str
        Candidate keys in priority order.

    Returns
    -------
    str or None
        The value, or ``None`` if no key is present.
    """
    return next((record[k] for k in keys if k in record), None)


def load_label_annotations(annotation_path: Path) -> Dict[str, str]:
    """Read image-level labels from a JSON file.

    Supported shapes: ``{"img.jpg": "in_plot"}``, ``{"img.jpg": {"label":
    "in_plot"}}`` and ``[{"file_name": "img.jpg", "label": "in_plot"}, ...]``
    (see :data:`ANNOTATION_NAME_KEYS` and :data:`ANNOTATION_LABEL_KEYS`).

    Parameters
    ----------
    annotation_path : pathlib.Path
        JSON annotation file.

    Returns
    -------
    dict of str to str
        Image file name (without folders) to raw label.

    Raises
    ------
    ValueError
        If the JSON structure is not recognised.
    """
    data = json.loads(Path(annotation_path).read_text())
    if isinstance(data, dict):
        records = [(name, value if not isinstance(value, dict) else first_present(value, ANNOTATION_LABEL_KEYS))
                   for name, value in data.items()]
    elif isinstance(data, list) and all(isinstance(r, dict) for r in data):
        records = [(first_present(r, ANNOTATION_NAME_KEYS), first_present(r, ANNOTATION_LABEL_KEYS)) for r in data]
    else:
        raise ValueError(f"Unrecognised annotation structure in {annotation_path}")
    return {Path(str(name)).name: str(label) for name, label in records if name is not None and label is not None}


BOLL_COUNT_KEYS = ("boll_count", "num_bolls", "n_bolls", "bolls", "count")


def load_count_annotations(annotation_path: Path) -> Dict[str, int]:
    """Read optional per-image boll counts from a JSON annotation file.

    Counts are taken from record keys listed in :data:`BOLL_COUNT_KEYS`
    (e.g. ``{"img.jpg": {"label": "in_plot", "boll_count": 12}}`` or
    ``[{"file_name": "img.jpg", "label": "in_plot", "num_bolls": 12}]``).
    Records without a count are skipped.

    Parameters
    ----------
    annotation_path : pathlib.Path
        JSON annotation file.

    Returns
    -------
    dict of str to int
        Image file name (without folders) to boll count.
    """
    data = json.loads(Path(annotation_path).read_text())
    if isinstance(data, dict):
        records = [(name, first_present(value, BOLL_COUNT_KEYS)) for name, value in data.items()
                   if isinstance(value, dict)]
    elif isinstance(data, list):
        records = [(first_present(r, ANNOTATION_NAME_KEYS), first_present(r, BOLL_COUNT_KEYS))
                   for r in data if isinstance(r, dict)]
    else:
        return {}
    counts = {}
    for name, value in records:
        try:
            if name is not None and value is not None:
                counts[Path(str(name)).name] = int(value)
        except (TypeError, ValueError):
            continue
    return counts


def count_label_boxes(label_path: Path) -> int:
    """Number of objects in a YOLO label file (one non-empty line per box).

    Parameters
    ----------
    label_path : pathlib.Path
        YOLO ``.txt`` label file.

    Returns
    -------
    int
        Box count.
    """
    return sum(1 for line in Path(label_path).read_text().splitlines() if line.strip())


def label_file_counts(image_paths: Sequence[Path], search_dir: Path) -> Dict[Path, int]:
    """Boll counts from YOLO label files that share an image's file stem.

    Parameters
    ----------
    image_paths : sequence of pathlib.Path
        Images to count.
    search_dir : pathlib.Path
        Folder searched recursively for ``.txt`` label files.

    Returns
    -------
    dict of pathlib.Path to int
        Count for every image whose stem matches exactly one label file.
    """
    by_stem: Dict[str, List[Path]] = {}
    for path in Path(search_dir).rglob("*.txt"):
        by_stem.setdefault(path.stem, []).append(path)
    return {image: count_label_boxes(by_stem[image.stem][0]) for image in image_paths
            if len(by_stem.get(image.stem, [])) == 1}


class PlotStatusDataset(Dataset):
    """Images with one class label each, read from a JSON annotation file.

    Every sample also carries a ``condition`` (e.g. ``"foliated"`` or
    ``"defoliated"``) and, when known, a boll count (``NaN`` otherwise). Counts
    come from a count field in the annotation file (:data:`BOLL_COUNT_KEYS`) or,
    failing that, from a YOLO label file with the same stem inside
    ``image_dir``.

    Parameters
    ----------
    image_dir : pathlib.Path
        Folder searched recursively for images.
    annotation_path : pathlib.Path or None
        JSON annotation file; ``None`` uses :func:`find_annotation_file`.
    label_mapping : dict of str to int
        Class name to class index (matched with :func:`normalize_label`).
    transform : callable
        Transform applied to each PIL image.
    condition : str, default="all"
        Name of the field condition this dataset represents.
    """

    def __init__(self, image_dir: Path, annotation_path: Optional[Path], label_mapping: Dict[str, int],
                 transform, condition: str = "all") -> None:
        image_dir = Path(image_dir)
        annotation_path = Path(annotation_path) if annotation_path else find_annotation_file(image_dir)
        annotations = {name: normalize_label(label) for name, label in load_label_annotations(annotation_path).items()}
        mapping = {normalize_label(name): index for name, index in label_mapping.items()}
        images = list_images(image_dir)
        self.transform = transform
        self.samples = [(path, mapping[annotations[path.name]]) for path in images
                        if annotations.get(path.name) in mapping]
        if not self.samples:
            raise RuntimeError(
                f"No annotated images found: {len(images)} images in {image_dir}, {len(annotations)} "
                f"annotations in {annotation_path.name}, labels found {sorted(set(annotations.values()))}, "
                f"expected {sorted(mapping)}.")
        self.conditions = [str(condition)] * len(self.samples)
        json_counts = load_count_annotations(annotation_path)
        paths = [path for path, _ in self.samples]
        txt_counts = label_file_counts([p for p in paths if p.name not in json_counts], image_dir)
        self.boll_counts = [float(json_counts[p.name]) if p.name in json_counts
                            else float(txt_counts.get(p, np.nan)) for p in paths]
        known = int(np.isfinite(self.boll_counts).sum())
        print(f"Plot status data [{condition}]: {len(self.samples)} labelled images of {len(images)} "
              f"(annotations: {annotation_path.name}), class counts {dict(Counter(self.targets))}, "
              f"boll counts known for {known}.")

    @property
    def targets(self) -> List[int]:
        """list of int : Class index of every sample."""
        return [label for _, label in self.samples]

    def __len__(self) -> int:
        """Return the number of annotated images.

        Returns
        -------
        int
            Dataset length.
        """
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        """Load one image and its class index.

        Parameters
        ----------
        idx : int
            Sample index.

        Returns
        -------
        image : torch.Tensor
            Transformed image of shape ``(3, H, W)``.
        label : int
            Class index.
        """
        path, label = self.samples[idx]
        return self.transform(load_rgb(path)), label


@dataclass
class ProbeDatasetSpec:
    """One plot-status dataset and the field condition it represents.

    Parameters
    ----------
    condition : str
        Condition name, e.g. ``"foliated"`` or ``"defoliated"``.
    image_dir : str or pathlib.Path
        Folder with the images (searched recursively).
    annotation_path : str, pathlib.Path or None, default=None
        JSON annotation file; ``None`` finds it inside ``image_dir``.
    """

    condition: str
    image_dir: Path
    annotation_path: Optional[Path] = None

    def __post_init__(self) -> None:
        self.condition = str(self.condition)
        self.image_dir = Path(self.image_dir)
        self.annotation_path = Path(self.annotation_path) if self.annotation_path else None


class MultiSourcePlotStatusDataset(Dataset):
    """Several :class:`PlotStatusDataset` folders (one per condition) as one dataset.

    Parameters
    ----------
    specs : sequence of ProbeDatasetSpec
        Datasets to combine; condition names must be unique.
    label_mapping : dict of str to int
        Class name to class index, shared by every dataset.
    transform : callable
        Transform applied to each PIL image.
    """

    def __init__(self, specs: Sequence[ProbeDatasetSpec], label_mapping: Dict[str, int], transform) -> None:
        names = [spec.condition for spec in specs]
        if not names or len(set(names)) != len(names):
            raise ValueError(f"Expected one dataset per unique condition, got {names}.")
        self.parts = [PlotStatusDataset(spec.image_dir, spec.annotation_path, label_mapping, transform,
                                        condition=spec.condition) for spec in specs]
        self.transform = transform
        self.samples = [s for part in self.parts for s in part.samples]
        self.conditions = [c for part in self.parts for c in part.conditions]
        self.boll_counts = [n for part in self.parts for n in part.boll_counts]
        if len(self.parts) > 1:
            print(f"Combined plot status data: {len(self.samples)} images, "
                  f"per condition {dict(Counter(self.conditions))}.")

    @property
    def targets(self) -> List[int]:
        """list of int : Class index of every sample."""
        return [label for _, label in self.samples]

    @property
    def condition_names(self) -> List[str]:
        """list of str : Condition names in dataset order."""
        return [part.conditions[0] for part in self.parts]

    def __len__(self) -> int:
        """Return the number of annotated images over all conditions."""
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        """Load one image and its class index (see :meth:`PlotStatusDataset.__getitem__`)."""
        path, label = self.samples[idx]
        return self.transform(load_rgb(path)), label


def subset_metadata(loader: DataLoader) -> Dict[str, np.ndarray]:
    """Paths, conditions and boll counts of the samples behind a probe loader, in loader order.

    Parameters
    ----------
    loader : torch.utils.data.DataLoader
        Unshuffled loader over a ``Subset`` of a plot-status dataset (or the dataset itself).

    Returns
    -------
    dict of str to numpy.ndarray
        ``paths``, ``conditions`` and ``boll_counts`` (``NaN`` where unknown).
    """
    dataset = loader.dataset
    indices = list(dataset.indices) if isinstance(dataset, Subset) else list(range(len(dataset)))
    base = dataset.dataset if isinstance(dataset, Subset) else dataset
    conditions = getattr(base, "conditions", ["all"] * len(base))
    counts = getattr(base, "boll_counts", [np.nan] * len(base))
    return {
        "paths": np.asarray([str(base.samples[i][0]) for i in indices]),
        "conditions": np.asarray([conditions[i] for i in indices]),
        "boll_counts": np.asarray([counts[i] for i in indices], dtype=float),
    }


def detector_boll_counts(weights: Path, image_paths: Sequence[Path], image_size: int, conf: float = 0.25,
                         device: Optional[str] = None, batch: int = 16, max_det: int = 1000) -> np.ndarray:
    """Count bolls per image with a fine-tuned detector.

    Parameters
    ----------
    weights : pathlib.Path
        Ultralytics detector weights (e.g. the fine-tuned LeJEPA ``best.pt``).
    image_paths : sequence of pathlib.Path
        Images to count.
    image_size : int
        Inference size.
    conf : float, default=0.25
        Confidence threshold.
    device : str or None, default=None
        Ultralytics device string; ``None`` selects automatically.
    batch : int, default=16
        Images per prediction call.
    max_det : int, default=1000
        Maximum detections per image.

    Returns
    -------
    numpy.ndarray
        Predicted box count per image.
    """
    model = YOLO(str(weights))
    device = device or ultralytics_device(select_device(None))
    counts: List[float] = []
    paths = [str(p) for p in image_paths]
    for start in range(0, len(paths), batch):
        results = model.predict(paths[start:start + batch], imgsz=image_size, conf=conf, device=device,
                                max_det=max_det, verbose=False)
        counts.extend(float(len(r.boxes)) for r in results)
    return np.asarray(counts, dtype=float)


def stratify_keys(targets: np.ndarray, conditions: np.ndarray) -> np.ndarray:
    """Stratification key for probe splits: class x condition when every stratum allows it.

    Parameters
    ----------
    targets : numpy.ndarray
        Class index per sample.
    conditions : numpy.ndarray
        Condition name per sample.

    Returns
    -------
    numpy.ndarray
        ``"<class>|<condition>"`` keys if every combination has at least two
        samples, otherwise the class indices.
    """
    keys = np.asarray([f"{t}|{c}" for t, c in zip(targets, conditions)])
    if len(set(conditions)) > 1 and min(Counter(keys).values()) >= 2:
        return keys
    return np.asarray(targets)


def normalize_dataset_specs(datasets) -> List[ProbeDatasetSpec]:
    """Convert the accepted ``datasets`` forms into :class:`ProbeDatasetSpec` objects.

    Parameters
    ----------
    datasets : dict, sequence of ProbeDatasetSpec or sequence of tuple
        ``{condition: dir}``, ``{condition: (dir, annotation)}``, specs or
        ``(condition, dir[, annotation])`` tuples.

    Returns
    -------
    list of ProbeDatasetSpec
        One spec per condition.
    """
    items = datasets.items() if isinstance(datasets, dict) else datasets
    specs = []
    for item in items:
        if isinstance(item, ProbeDatasetSpec):
            specs.append(item)
            continue
        condition, value = item[0], item[1:]
        if len(value) == 1 and isinstance(value[0], (tuple, list)):
            value = tuple(value[0])
        specs.append(ProbeDatasetSpec(condition, *value))
    return specs


@dataclass
class ProbeEvalConfig:
    """Settings for comparing variants with a frozen-backbone linear probe.

    Use either ``image_dir`` (one dataset) or ``datasets`` (one dataset per
    field condition, e.g. foliated and defoliated, which are pooled for the
    probe and also scored separately). :func:`lejepa_cotton.prompts.prompt_classification_datasets`
    asks for the two folders interactively.

    Parameters
    ----------
    image_dir : str, pathlib.Path or None
        Folder with plot-status images (searched recursively); ignored when
        ``datasets`` is given.
    output_dir : str or pathlib.Path
        Folder for histories, metrics and plots (required).
    weights : WeightSources
        Initial-weight locations (required).
    annotation_path : str, pathlib.Path or None, default=None
        JSON annotation file; ``None`` finds it inside ``image_dir``.
    datasets : sequence of ProbeDatasetSpec, dict or tuple, or None, default=None
        Datasets per condition. Accepts :class:`ProbeDatasetSpec` objects,
        ``{"foliated": dir, "defoliated": dir}`` or ``(condition, dir[, annotation])`` tuples.
    count_weights : str, pathlib.Path or None, default=None
        Detector weights used to count bolls for the boll-count PCA when an
        image has no count in its annotations or YOLO label file; skipped
        (with a warning) when the file does not exist yet.
    count_conf : float, default=0.25
        Confidence threshold for those detector counts.
    finetuned_weights : dict of str to path, default={}
        Variant to fine-tuned detector (``best.pt``). Its backbone is probed as
        an extra model ``<variant>_finetuned`` next to the pretrained one, to
        compare the features before and after fine-tuning on boll detection.
        Files that do not exist are skipped.
    reuse_heads : bool, default=True
        Load a linear head saved in ``<output_dir>/heads`` instead of training
        it again, as long as backbone, images and settings are unchanged.
    label_mapping : dict of str to int
        String label to class index.
    variants : tuple of str, default=("lejepa", "coco")
        Variants to probe.
    scales : tuple of str, default=("P3", "P4", "P5")
        Scales whose GAP vectors are concatenated as probe input.
    image_size : int, default=256
        Input image size.
    batch_size : int, default=16
        Batch size.
    epochs : int, default=50
        Probe training epochs (LeJEPA and any non-COCO variant).
    coco_epochs : int or None, default=10
        Epochs for the COCO variant, which converges faster; ``None`` uses
        ``epochs``.
    log_every : int, default=1
        Print losses every this many epochs (0 disables epoch logging).
    lr : float, default=0.017711616697652244
        Adam learning rate.
    weight_decay : float, default=1.009744159203988e-06
        Adam weight decay.
    dropout : float, default=0.3
        Dropout before the linear layer.
    test_ratio : float, default=0.5
        Stratified test fraction.
    max_train_images : int or None, default=200
        Training images for the probe, drawn with stratification after the
        split so the test set stays fixed; ``None`` uses all of them.
    num_workers : int, default=0
        DataLoader workers.
    seed : int, default=48
        Seed for splitting and training.
    device : str or None, default=None
        Torch device string; ``None`` selects automatically.
    """

    image_dir: Optional[Path] = None
    output_dir: Optional[Path] = None
    weights: Optional[WeightSources] = None
    annotation_path: Optional[Path] = None
    datasets: Optional[Sequence[ProbeDatasetSpec]] = None
    count_weights: Optional[Path] = None
    count_conf: float = 0.25
    finetuned_weights: Dict[str, Path] = field(default_factory=dict)
    reuse_heads: bool = True
    label_mapping: Dict[str, int] = field(
        default_factory=lambda: {"headland": 0, "between_plots": 1, "in_plot": 2})
    variants: Tuple[str, ...] = ("lejepa", "coco")
    scales: Tuple[str, ...] = ("P3", "P4", "P5")
    image_size: int = 256
    batch_size: int = 16
    epochs: int = 50
    coco_epochs: Optional[int] = 10
    log_every: int = 1
    lr: float = 0.017711616697652244
    weight_decay: float = 1.009744159203988e-06
    dropout: float = 0.3
    test_ratio: float = 0.5
    max_train_images: Optional[int] = 200
    num_workers: int = 0
    seed: int = 48
    device: Optional[str] = None

    def __post_init__(self) -> None:
        if self.output_dir is None or self.weights is None:
            raise ValueError("ProbeEvalConfig needs output_dir and weights.")
        self.datasets = normalize_dataset_specs(self.datasets) if self.datasets else None
        if self.datasets is None and self.image_dir is None:
            raise ValueError("Give image_dir or datasets (e.g. foliated and defoliated folders).")
        self.image_dir = Path(self.image_dir) if self.image_dir is not None else None
        self.annotation_path = Path(self.annotation_path) if self.annotation_path else None
        self.count_weights = Path(self.count_weights) if self.count_weights else None
        self.output_dir = Path(self.output_dir)
        self.variants = tuple(validate_variant(v) for v in self.variants)
        self.finetuned_weights = {v: Path(p) for v, p in self.finetuned_weights.items() if p is not None}
        unknown = set(self.finetuned_weights) - set(self.variants)
        if unknown:
            raise ValueError(f"finetuned_weights has {sorted(unknown)}, which are not in variants {self.variants}.")

    @property
    def models(self) -> Tuple[str, ...]:
        """tuple of str : Every probed model: each variant, followed by its fine-tuned version when saved."""
        names = []
        for variant in self.variants:
            names.append(variant)
            if variant in self.finetuned_weights and self.finetuned_weights[variant].is_file():
                names.append(variant + FINETUNED_SUFFIX)
        return tuple(names)

    @property
    def sources(self) -> List[ProbeDatasetSpec]:
        """list of ProbeDatasetSpec : Datasets to load (``image_dir`` becomes a single ``"all"`` source)."""
        if self.datasets:
            return list(self.datasets)
        return [ProbeDatasetSpec("all", self.image_dir, self.annotation_path)]

    @property
    def class_names(self) -> List[str]:
        """list of str : Class names ordered by index."""
        return sorted(self.label_mapping, key=self.label_mapping.get)

    def epochs_for(self, variant: str) -> int:
        """int : Probe epochs of a variant (``coco_epochs`` for COCO variants)."""
        if variant.startswith("coco") and self.coco_epochs is not None:
            return self.coco_epochs
        return self.epochs


def build_probe_loaders(cfg: ProbeEvalConfig) -> Tuple[DataLoader, DataLoader]:
    """Load the plot-status dataset(s), split, and cap the training set.

    With several datasets (e.g. foliated and defoliated) the images are pooled
    and the splits are stratified by class and condition. The test split is fixed by ``cfg.test_ratio`` and ``cfg.seed``; the
    training split is then reduced to ``cfg.max_train_images`` with the class
    proportions preserved.

    Parameters
    ----------
    cfg : ProbeEvalConfig
        Probe configuration.

    Returns
    -------
    train_loader : torch.utils.data.DataLoader
        Shuffled training loader.
    test_loader : torch.utils.data.DataLoader
        Ordered test loader.
    """
    dataset = MultiSourcePlotStatusDataset(cfg.sources, cfg.label_mapping, build_eval_transform(cfg.image_size))
    targets = np.asarray(dataset.targets)
    conditions = np.asarray(dataset.conditions)
    train_idx, test_idx = train_test_split(np.arange(len(dataset)), test_size=cfg.test_ratio,
                                           stratify=stratify_keys(targets, conditions), random_state=cfg.seed)
    available = len(train_idx)
    if cfg.max_train_images is not None and available > cfg.max_train_images:
        train_idx, _ = train_test_split(train_idx, train_size=cfg.max_train_images,
                                        stratify=stratify_keys(targets[train_idx], conditions[train_idx]),
                                        random_state=cfg.seed)
    print(f"Probe split: {len(train_idx)} train (of {available} available) | {len(test_idx)} test")
    if len(dataset.parts) > 1:
        print(f"  train per condition {dict(Counter(conditions[train_idx]))} | "
              f"test per condition {dict(Counter(conditions[test_idx]))}")
    train_loader = DataLoader(Subset(dataset, train_idx), batch_size=cfg.batch_size, shuffle=True,
                              num_workers=cfg.num_workers)
    test_loader = DataLoader(Subset(dataset, test_idx), batch_size=cfg.batch_size, shuffle=False,
                             num_workers=cfg.num_workers)
    return train_loader, test_loader


# Linear probe: model and training
class LinearProbe(nn.Module):
    """Frozen backbone, multi-scale GAP features, dropout and a linear layer.

    Parameters
    ----------
    backbone : YOLOv8MultiScaleBackbone
        Backbone to freeze.
    num_classes : int
        Number of output classes.
    dropout : float, default=0.3
        Dropout probability before the classifier.
    scales : sequence of str, default=("P3", "P4", "P5")
        Scales whose pooled vectors are concatenated.
    """

    def __init__(self, backbone: YOLOv8MultiScaleBackbone, num_classes: int, dropout: float = 0.3,
                 scales: Sequence[str] = ("P3", "P4", "P5")) -> None:
        super().__init__()
        self.backbone = backbone.requires_grad_(False)
        self.scales = tuple(scales)
        channels = backbone.out_channels()
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(sum(channels[s] for s in self.scales), num_classes)

    def train(self, mode: bool = True) -> "LinearProbe":
        """Set training mode while keeping the frozen backbone in eval mode.

        Parameters
        ----------
        mode : bool, default=True
            Training flag for the probe head.

        Returns
        -------
        LinearProbe
            ``self``.
        """
        super().train(mode)
        self.backbone.eval()
        return self

    def embed(self, images: torch.Tensor) -> torch.Tensor:
        """Concatenated GAP features of the selected scales.

        Parameters
        ----------
        images : torch.Tensor
            Shape ``(N, 3, H, W)``.

        Returns
        -------
        torch.Tensor
            Shape ``(N, sum_of_channels)``.
        """
        pooled = self.backbone.forward_pooled(images)
        return torch.cat([pooled[s] for s in self.scales], dim=1)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Class logits.

        Parameters
        ----------
        images : torch.Tensor
            Shape ``(N, 3, H, W)``.

        Returns
        -------
        torch.Tensor
            Shape ``(N, num_classes)``.
        """
        return self.classifier(self.dropout(self.embed(images)))


def train_probe_epoch(probe: LinearProbe, loader: DataLoader, optimizer: torch.optim.Optimizer,
                      device: torch.device) -> float:
    """Train the probe head for one epoch.

    Parameters
    ----------
    probe : LinearProbe
        Model with a frozen backbone.
    loader : torch.utils.data.DataLoader
        Training data.
    optimizer : torch.optim.Optimizer
        Optimiser over the head parameters.
    device : torch.device
        Compute device.

    Returns
    -------
    float
        Mean cross-entropy over the epoch.
    """
    probe.train()
    criterion = nn.CrossEntropyLoss()
    total, count = 0.0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        loss = criterion(probe(images), labels)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        total += float(loss.detach().cpu()) * len(labels)
        count += len(labels)
    return total / max(1, count)


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: torch.device) -> Tuple[np.ndarray, np.ndarray, float]:
    """Predict classes and compute the mean cross-entropy.

    Parameters
    ----------
    model : torch.nn.Module
        Classifier returning logits.
    loader : torch.utils.data.DataLoader
        Evaluation data.
    device : torch.device
        Compute device.

    Returns
    -------
    predictions : numpy.ndarray
        Predicted class indices.
    labels : numpy.ndarray
        True class indices.
    loss : float
        Mean cross-entropy.
    """
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    preds, labels, total = [], [], 0.0
    for images, targets in loader:
        logits = model(images.to(device))
        total += float(criterion(logits, targets.to(device)).cpu())
        preds.append(logits.argmax(dim=1).cpu().numpy())
        labels.append(targets.numpy())
    labels_arr = np.concatenate(labels)
    return np.concatenate(preds), labels_arr, total / max(1, len(labels_arr))


def train_linear_probe(probe: LinearProbe, train_loader: DataLoader, test_loader: DataLoader,
                       cfg: ProbeEvalConfig, device: torch.device, variant: str = "") -> pd.DataFrame:
    """Train a probe and restore the weights with the lowest test loss.

    The backbone is frozen and the images are not augmented, so the pooled
    features are extracted once and only the linear head is trained on them.

    Parameters
    ----------
    probe : LinearProbe
        Probe on ``device``.
    train_loader : torch.utils.data.DataLoader
        Training data.
    test_loader : torch.utils.data.DataLoader
        Held-out data used for monitoring and model selection.
    cfg : ProbeEvalConfig
        Probe configuration.
    device : torch.device
        Compute device.
    variant : str, default=""
        Variant name; selects the epoch budget and labels the log lines.

    Returns
    -------
    pandas.DataFrame
        Columns ``epoch``, ``train_loss`` and ``test_loss``.
    """
    epochs = cfg.epochs_for(variant) if variant else cfg.epochs
    tag = f"[{variant}] " if variant else ""
    started = time.time()
    train_x, train_y = extract_embeddings(probe, train_loader)
    test_x, test_y = extract_embeddings(probe, test_loader)
    print(f"{tag}extracted features: {len(train_y)} train, {len(test_y)} test "
          f"({time.time() - started:.1f}s); training head for {epochs} epochs", flush=True)
    train_x, test_x = torch.as_tensor(train_x, device=device), torch.as_tensor(test_x, device=device)
    train_y, test_y = torch.as_tensor(train_y, device=device), torch.as_tensor(test_y, device=device)
    optimizer = torch.optim.Adam(probe.classifier.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    criterion = nn.CrossEntropyLoss()
    generator = torch.Generator().manual_seed(cfg.seed)
    best_loss, best_state, records = float("inf"), None, []
    for epoch in range(epochs):
        probe.train()
        total = 0.0
        for index in torch.randperm(len(train_y), generator=generator).split(cfg.batch_size):
            index = index.to(device)
            loss = criterion(probe.classifier(probe.dropout(train_x[index])), train_y[index])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += float(loss.detach().cpu()) * len(index)
        train_loss = total / max(1, len(train_y))
        probe.eval()
        with torch.no_grad():
            logits = probe.classifier(test_x)
            test_loss = float(criterion(logits, test_y).cpu())
            test_acc = float((logits.argmax(dim=1) == test_y).float().mean().cpu())
        records.append({"epoch": epoch + 1, "train_loss": train_loss, "test_loss": test_loss})
        if test_loss < best_loss:
            best_loss, best_state = test_loss, deepcopy(probe.state_dict())
        if cfg.log_every and ((epoch + 1) % cfg.log_every == 0 or epoch + 1 == epochs):
            print(f"{tag}epoch {epoch + 1}/{epochs} train_loss={train_loss:.4f} "
                  f"test_loss={test_loss:.4f} test_acc={test_acc:.4f} best_loss={best_loss:.4f}", flush=True)
    probe.load_state_dict(best_state)
    print(f"{tag}done in {time.time() - started:.1f}s (best test_loss={best_loss:.4f})", flush=True)
    return pd.DataFrame(records)


def probe_fingerprint(probe: LinearProbe, variant: str, cfg: ProbeEvalConfig, train_loader: DataLoader,
                      test_loader: DataLoader) -> str:
    """Digest of everything that determines a trained head: backbone, images, labels and settings.

    Image folders may move; file names, sizes, labels and conditions must stay the same.
    """
    digest = hashlib.md5()
    for name, tensor in probe.backbone.state_dict().items():
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    settings = [cfg.epochs_for(variant), cfg.lr, cfg.weight_decay, cfg.dropout, cfg.batch_size, cfg.image_size,
                cfg.seed, list(cfg.scales), sorted(cfg.label_mapping.items())]
    for loader in (train_loader, test_loader):  # the test images select the best epoch
        base, indices = loader.dataset.dataset, loader.dataset.indices
        settings.append([(base.conditions[i], base.samples[i][0].name, base.samples[i][0].stat().st_size,
                          int(base.samples[i][1])) for i in indices])
    digest.update(json.dumps(settings).encode())
    return digest.hexdigest()


def fit_probe_variant(variant: str, cfg: ProbeEvalConfig, train_loader: DataLoader,
                      test_loader: DataLoader) -> Tuple[LinearProbe, pd.DataFrame]:
    """Load the saved linear probe of a model, or train and save it the first time.

    Only the linear head is stored, in ``<output_dir>/heads/<variant>.pt``. It
    is reused while :func:`probe_fingerprint` is unchanged.

    Parameters
    ----------
    variant : str
        One of ``cfg.models``: a name of :data:`VARIANTS`, or
        ``<variant>_finetuned`` for the backbone of a fine-tuned detector.
    cfg : ProbeEvalConfig
        Probe configuration.
    train_loader : torch.utils.data.DataLoader
        Training data.
    test_loader : torch.utils.data.DataLoader
        Test data.

    Returns
    -------
    probe : LinearProbe
        Trained probe (best test-loss weights).
    history : pandas.DataFrame
        Per-epoch losses.
    """
    torch.manual_seed(cfg.seed)
    device = select_device(cfg.device)
    if variant.endswith(FINETUNED_SUFFIX):
        backbone = YOLOv8MultiScaleBackbone(str(cfg.finetuned_weights[variant[:-len(FINETUNED_SUFFIX)]]))
    else:
        backbone = build_backbone_for_variant(variant, cfg.weights)
    probe = LinearProbe(backbone, len(cfg.label_mapping), cfg.dropout, cfg.scales).to(device)
    head_path = cfg.output_dir / "heads" / f"{variant}.pt"
    fingerprint = probe_fingerprint(probe, variant, cfg, train_loader, test_loader)
    if cfg.reuse_heads and head_path.is_file():
        saved = torch.load(head_path, map_location="cpu", weights_only=True)
        if saved["fingerprint"] == fingerprint:
            probe.classifier.load_state_dict(saved["head"])
            print(f"[{variant}] using saved linear head {head_path} (no training)")
            return probe.eval(), pd.DataFrame(saved["history"])
        print(f"[{variant}] backbone, images or settings changed since the head was saved; training it again.")
    history = train_linear_probe(probe, train_loader, test_loader, cfg, device, variant)
    head_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"head": {k: v.detach().cpu() for k, v in probe.classifier.state_dict().items()},
                "history": history.to_dict("list"), "fingerprint": fingerprint}, head_path)
    return probe, history


def classification_summary(labels: np.ndarray, predictions: np.ndarray,
                           class_names: Sequence[str]) -> Dict[str, object]:
    """Accuracy, macro F1, text report and confusion matrix.

    Parameters
    ----------
    labels : numpy.ndarray
        True class indices.
    predictions : numpy.ndarray
        Predicted class indices.
    class_names : sequence of str
        Names ordered by class index.

    Returns
    -------
    dict
        Keys ``accuracy``, ``macro_f1``, ``report`` and ``confusion``.
    """
    indices = list(range(len(class_names)))
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": float(f1_score(labels, predictions, average="macro", labels=indices, zero_division=0)),
        "report": classification_report(labels, predictions, labels=indices, target_names=list(class_names),
                                        digits=4, zero_division=0),
        "confusion": confusion_matrix(labels, predictions, labels=indices),
    }


# Embeddings (shared by pretraining diagnostics and probing)
@torch.no_grad()
def extract_embeddings(model: nn.Module, loader: DataLoader,
                       max_batches: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Collect ``model.embed`` outputs and labels from a loader.

    Multi-view batches of shape ``(B, V, 3, H, W)`` are flattened so every
    view becomes one embedding, with its per-view label (e.g. camera id).

    Parameters
    ----------
    model : torch.nn.Module
        Module exposing ``embed(images) -> (N, D)``.
    loader : torch.utils.data.DataLoader
        Yields ``(images, labels)``.
    max_batches : int or None, default=None
        Stop after this many batches.

    Returns
    -------
    features : numpy.ndarray
        Shape ``(N, D)``.
    labels : numpy.ndarray
        Shape ``(N,)``.
    """
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    features, labels = [], []
    for index, batch in enumerate(loader):
        if max_batches is not None and index >= max_batches:
            break
        images, targets = batch[:2]
        if images.dim() == 5:
            images, targets = images.flatten(0, 1), targets.flatten()
        features.append(model.embed(images.to(device)).cpu().numpy())
        labels.append(np.asarray(targets))
    model.train(was_training)
    return np.concatenate(features), np.concatenate(labels)

class BackboneEmbedder(nn.Module):
    """Frozen backbone exposing ``embed`` = concatenated GAP vectors of selected scales.

    Parameters
    ----------
    backbone : YOLOv8MultiScaleBackbone
        Backbone to embed with (kept in eval mode, no gradients).
    scales : sequence of str, default=("P3", "P4", "P5")
        Scales whose pooled vectors are concatenated.
    """

    def __init__(self, backbone: YOLOv8MultiScaleBackbone, scales: Sequence[str] = ("P3", "P4", "P5")) -> None:
        super().__init__()
        self.backbone = backbone.requires_grad_(False)
        self.scales = tuple(scales)
        self.eval()

    def train(self, mode: bool = True) -> "BackboneEmbedder":
        """Keep the backbone (BatchNorm statistics) in eval mode whatever ``mode`` is."""
        super().train(mode)
        self.backbone.eval()
        return self

    @torch.no_grad()
    def embed(self, images: torch.Tensor) -> torch.Tensor:
        """Concatenated GAP features of shape ``(N, sum_of_channels)``."""
        pooled = self.backbone.forward_pooled(images)
        return torch.cat([pooled[s] for s in self.scales], dim=1)


class CountedImageDataset(Dataset):
    """Images paired with a numeric value (e.g. boll count) for embedding plots.

    Parameters
    ----------
    image_paths : sequence of pathlib.Path
        Images.
    values : sequence of float
        One value per image.
    transform : callable
        Transform applied to each PIL image.
    """

    def __init__(self, image_paths: Sequence[Path], values: Sequence[float], transform) -> None:
        if len(image_paths) != len(values):
            raise ValueError("image_paths and values must have the same length.")
        self.image_paths = [Path(p) for p in image_paths]
        self.values = [float(v) for v in values]
        self.transform = transform

    def __len__(self) -> int:
        """Return the number of images."""
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, float]:
        """Load one image and its value."""
        return self.transform(load_rgb(self.image_paths[idx])), self.values[idx]


def detection_split_counts(split_dir: Path, split: str) -> Tuple[List[Path], np.ndarray]:
    """Images of a prepared detection split and their ground-truth boll counts.

    Parameters
    ----------
    split_dir : pathlib.Path
        Folder written by :func:`prepare_detection_split`.
    split : str
        ``"train"``, ``"val"`` or ``"test"``.

    Returns
    -------
    image_paths : list of pathlib.Path
        Images of the split.
    counts : numpy.ndarray
        Number of label boxes per image (0 when the label file is missing).
    """
    image_dir, label_dir = Path(split_dir) / "images" / split, Path(split_dir) / "labels" / split
    images = list_images(image_dir)
    counts = [count_label_boxes(label_dir / f"{p.stem}.txt") if (label_dir / f"{p.stem}.txt").exists() else 0
              for p in images]
    return images, np.asarray(counts, dtype=float)
