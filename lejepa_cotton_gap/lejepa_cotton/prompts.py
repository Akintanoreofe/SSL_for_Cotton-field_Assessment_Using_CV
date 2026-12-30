"""Interactive prompts for dataset locations (works in a terminal and in Jupyter).

The plot-status probe pools two datasets: foliated plots and defoliated plots.
:func:`prompt_classification_datasets` asks for each folder (and optionally its
annotation file), checks it, and returns specs for ``ProbeEvalConfig(datasets=...)``.
:func:`prompt_saved_detectors` finds the fine-tuned YOLO detectors that are
already saved and asks for the ones it cannot find.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Union

from .core_evaluation import DetectionEvalConfig, ProbeDatasetSpec, find_annotation_file
from .core_pretraining import list_images
from .tuning import (
    FROZEN,
    TUNING_ARMS,
    TuningConfig,
    check_backbone_state,
    check_saved_detector,
    final_run_names,
    find_saved_detectors,
)

PathLike = Union[str, Path]
DEFAULT_CONDITIONS = ("foliated", "defoliated")


def clean_path(text: str) -> Optional[Path]:
    """Turn typed or pasted text into a path.

    Strips surrounding quotes (added when a folder is dragged into a terminal
    or copied with "Copy as Pathname"), unescapes ``"\\ "`` and expands ``~``.

    Parameters
    ----------
    text : str
        User input.

    Returns
    -------
    pathlib.Path or None
        The path, or ``None`` for empty input.
    """
    text = str(text).strip().strip("'\"").strip().replace("\\ ", " ")
    return Path(text).expanduser() if text else None


def check_dataset_folder(image_dir: Path, annotation_path: Optional[Path] = None) -> Path:
    """Validate a plot-status dataset folder and return its annotation file.

    Parameters
    ----------
    image_dir : pathlib.Path
        Folder with images.
    annotation_path : pathlib.Path or None, default=None
        Annotation JSON; ``None`` looks for one inside ``image_dir``.

    Returns
    -------
    pathlib.Path
        The annotation file.

    Raises
    ------
    FileNotFoundError
        If the folder, its images or the annotation file are missing.
    """
    if not image_dir.is_dir():
        raise FileNotFoundError(f"Not a folder: {image_dir}")
    if not list_images(image_dir):
        raise FileNotFoundError(f"No images found in {image_dir}")
    if annotation_path is not None:
        if not annotation_path.is_file():
            raise FileNotFoundError(f"Annotation file not found: {annotation_path}")
        return annotation_path
    return find_annotation_file(image_dir)


def prompt_classification_datasets(
    defaults: Optional[Dict[str, Optional[PathLike]]] = None,
    conditions: Sequence[str] = DEFAULT_CONDITIONS,
    input_fn: Callable[[str], str] = input,
    max_attempts: int = 5,
) -> List[ProbeDatasetSpec]:
    """Ask for the foliated and defoliated plot-status datasets.

    For every condition the user is asked for the dataset folder; a condition
    whose folder is already given in ``defaults`` (and valid) is not asked
    again. When the folder holds no single ``annotations.json`` / ``.json``
    file, the user is asked for the annotation file as well.

    Parameters
    ----------
    defaults : dict of str to path or None, default=None
        Known folders per condition, e.g. ``{"foliated": FOLIATED_DIR}``;
        ``None`` values are prompted for.
    conditions : sequence of str, default=("foliated", "defoliated")
        Conditions to ask for, in order.
    input_fn : callable, default=input
        Prompt function (replaceable for tests).
    max_attempts : int, default=5
        Invalid answers allowed per question before giving up.

    Returns
    -------
    list of ProbeDatasetSpec
        One spec per condition, ready for ``ProbeEvalConfig(datasets=...)``.

    Raises
    ------
    RuntimeError
        If a condition still has no valid folder after ``max_attempts``.
    """
    defaults = defaults or {}
    specs = []
    for condition in conditions:
        image_dir = clean_path(defaults[condition]) if defaults.get(condition) else None
        annotation_path: Optional[Path] = None
        for attempt in range(max_attempts + 1):
            if image_dir is None:
                if attempt == max_attempts:
                    raise RuntimeError(f"No valid {condition} dataset folder after {max_attempts} attempts.")
                image_dir = clean_path(input_fn(f"Path to the {condition.upper()} plot-status dataset folder: "))
                if image_dir is None:
                    print(f"  A {condition} dataset folder is required.")
                    continue
            try:
                annotation_path = check_dataset_folder(image_dir, annotation_path)
                break
            except FileNotFoundError as error:
                print(f"  {error}")
                if image_dir.is_dir() and list_images(image_dir):
                    annotation_path = clean_path(input_fn(
                        f"Path to the {condition} annotation JSON file (Enter to choose another folder): "))
                    if annotation_path is None:
                        image_dir = None
                else:
                    image_dir, annotation_path = None, None
        else:
            raise RuntimeError(f"No valid {condition} dataset after {max_attempts} attempts.")
        print(f"  {condition}: {image_dir} (annotations: {annotation_path.name})")
        specs.append(ProbeDatasetSpec(condition, image_dir, annotation_path))
    return specs


ARM_LABELS = {"lejepa_init": "LeJEPA", "coco_init": "COCO-backbone"}


def prompt_saved_detectors(
    cfg: DetectionEvalConfig,
    tcfg: TuningConfig = TuningConfig(),
    defaults: Optional[Dict[str, Optional[PathLike]]] = None,
    input_fn: Callable[[str], str] = input,
    max_attempts: int = 5,
    train_missing: bool = False,
) -> Dict[str, Path]:
    """Find the saved frozen- and fine-tuned-backbone detectors, asking for any that is missing.

    Order per model: the path given in ``defaults``, then the runs saved in
    ``cfg.runs_dir`` (:func:`lejepa_cotton.tuning.find_saved_detectors`), then
    a prompt. A model is only left for training when the user types ``train``.

    Parameters
    ----------
    cfg : DetectionEvalConfig
        Detection configuration.
    tcfg : TuningConfig
        Supplies the final-training seeds.
    defaults : dict of str to path or None, default=None
        Known detectors for the first seed. Keys are ``"lejepa_init"`` and
        ``"coco_init"`` (fine-tuned backbone), ``"lejepa_init_frozen"`` and
        ``"coco_init_frozen"`` (frozen backbone).
    input_fn : callable, default=input
        Prompt function (replaceable for tests).
    max_attempts : int, default=5
        Invalid answers allowed per model before giving up.
    train_missing : bool, default=False
        Leave models that are not found for training instead of asking, so the
        notebook runs from top to bottom. A wrong path in ``defaults`` is still asked about.

    Returns
    -------
    dict of str to pathlib.Path
        Run name to detector file, ready for ``retrain_best(weights=...)``.
        Runs the user chose to train are left out.

    Raises
    ------
    ValueError
        If ``defaults`` names an unknown arm.
    RuntimeError
        If a model is still missing after ``max_attempts``.
    """
    defaults = defaults or {}
    known = [*TUNING_ARMS, *(f"{arm}_frozen" for arm in TUNING_ARMS)]
    if set(defaults) - set(known):
        raise ValueError(f"Unknown detectors {sorted(set(defaults) - set(known))}; expected {known}.")
    saved = find_saved_detectors(cfg, tcfg)
    chosen: Dict[str, Path] = {}
    for name, (arm, seed, backbone) in final_run_names(tcfg).items():
        key = f"{arm}_frozen" if backbone == FROZEN else arm
        default = defaults.get(key) if seed == tcfg.seeds[0] else None
        if default is None and name in saved:
            chosen[name] = saved[name]
            continue
        path = clean_path(default) if default is not None else None
        if path is None and train_missing:
            print(f"[{name}] not found in {cfg.runs_dir}: will be trained.")
            continue
        for attempt in range(max_attempts + 1):
            if path is None:
                if attempt == max_attempts:
                    raise RuntimeError(f"No saved model for {name} after {max_attempts} attempts.")
                answer = input_fn(f"No saved {ARM_LABELS[arm]} detector with a {backbone} backbone ({name}). "
                                  "Path to its best.pt, or type 'train' to train it: ")
                if str(answer).strip().lower() == "train":
                    print(f"[{name}] will be trained.")
                    break
                path = clean_path(answer)
                if path is None:
                    continue
            try:
                finished, description = check_saved_detector(path, cfg)
                evidence = check_backbone_state(path, cfg, arm, backbone)
            except (FileNotFoundError, ValueError) as error:
                print(f"  {error}")
                path = None
                continue
            if not finished:
                print(f"WARNING: training of {path} was interrupted; its scores may be too low.")
            print(f"[{name}] using {path} ({description}; backbone: {evidence})")
            chosen[name] = path
            break
    return chosen
