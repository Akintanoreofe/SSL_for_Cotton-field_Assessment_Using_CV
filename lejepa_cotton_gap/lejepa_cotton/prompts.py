"""Interactive prompts for dataset locations (works in a terminal and in Jupyter).

The plot-status probe pools two datasets: foliated plots and defoliated plots.
:func:`prompt_classification_datasets` asks for each folder (and optionally its
annotation file), checks it, and returns specs for ``ProbeEvalConfig(datasets=...)``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Union

from .core_evaluation import ProbeDatasetSpec, find_annotation_file
from .core_pretraining import list_images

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
