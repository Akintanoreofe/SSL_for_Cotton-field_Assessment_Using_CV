"""Optuna hyper-parameter tuning of the LeJEPA arm and final training of both arms.

Only the LeJEPA-init arm is tuned (pruned Optuna study, 100 trials of 10 epochs,
scored on the *validation* split by mAP50-95). The best configuration is saved
and logged, then reused unchanged to train the LeJEPA-init and the COCO-init
backbones for 30 epochs with the same pipeline. Studies live in an SQLite file
so runs can resume.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import time
from collections import Counter
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
from ultralytics import YOLO

from .core_evaluation import (
    BACKBONE_LAYERS,
    DetectionEvalConfig,
    backbone_tensors_changed,
    clipped_values,
    coco_state_dict,
    detection_init_weights,
    display_variant_name,
    ensure_detection_split,
    finetune_detector,
    prepare_detection_split,
    restore_frozen_backbone,
    ultralytics_device,
    validate_detector,
)
from .core_pretraining import select_device
from .nms_tuning import max_boxes_per_image, tuning_nms

# arm name -> detection variant (neck and head are random in both arms)
TUNING_ARMS: Dict[str, str] = {"lejepa_init": "lejepa", "coco_init": "coco_backbone"}
TUNED_ARMS: Tuple[str, ...] = ("lejepa_init",)  # only the LeJEPA backbone is searched
# Downstream detection is reported for both states of the pretrained backbone.
FROZEN, FINETUNED = "frozen", "fine-tuned"
BACKBONE_STATES: Dict[str, str] = {
    FROZEN: "backbone kept at its pretrained weights, only neck and head trained",
    FINETUNED: "backbone trained together with neck and head",
}
VAL_METRIC_KEY = "metrics/mAP50-95(B)"

# Tuning-time validation settings (identical in every trial; NOT the paper's final-eval settings)
# conf=0.001 / conf=0.01 flood NMS with low-score boxes (very slow on MPS, trips the NMS time limit and
# silently drops detections). A higher threshold is used only to rank trials.
TUNING_VAL_CONF = 0.05
TUNING_MAX_DET = 300           # raised per dataset if any val image has more than ~250 GT boxes
TUNING_MAX_NMS = 3000          # candidates per image fed to NMS (Ultralytics default 30000); only settable by patch
# Time limit per NMS call is 2 + max_time_img * batch seconds; make it huge so it never truncates tuning results.
TUNING_NMS_MAX_TIME_IMG = float("inf")  # no time limit, so "NMS time limit exceeded" can never truncate results
TUNING_NMS_ON_CPU = True       # one CPU transfer per batch avoids slow per-image NMS ops on MPS (mid-epoch stalls)
# Final (paper) evaluation: standard COCO-style settings
FINAL_EVAL_CONF = 0.001

# Recommended configuration for small labelled sets (~200 images) with a pretrained backbone
# and random neck/head: AdamW with a moderate rate, a short backbone freeze so the random
# head settles first, a damped backbone rate, and full mosaic with light mixup.
RECOMMENDED_PARAMS: Dict[str, object] = {
    "lr0": 2e-3, "lrf": 0.05, "weight_decay": 5e-4, "optimizer": "AdamW", "warmup_epochs": 5,
    "freeze_backbone_epochs": 5, "backbone_lr_mult": 0.5, "mosaic": 1.0, "close_mosaic": 15, "mixup": 0.1,
}


@dataclass
class TuningConfig:
    """Settings shared by both arms.

    Parameters
    ----------
    n_trials : int, default=30
        Finished trials (complete, pruned or failed) of the LeJEPA study.
    prune_percentile : float, default=33
        Percentile threshold used by the pruning algorithm.
    proxy_epochs : int, default=10
        Epochs per tuning trial.
    final_epochs : int, default=30
        Epochs of the final training (COCO arm, and LeJEPA arm unless overridden).
    lejepa_final_epochs : int, optional
        Final-training epochs of the LeJEPA arm; defaults to ``final_epochs``.
    seeds : tuple of int, default=(0,)
        Final-training seeds.
    sampler_seed : int, default=42
        Seed of the TPE sampler (same for both arms).
    n_startup_trials, n_warmup_steps : int
        Percentile-pruner settings.
    skip_tuning : bool, default=False
        Bypass the Optuna search: :func:`run_tuning` only prepares the split and the
        retraining functions use ``fixed_params`` for both arms.
    fixed_params : dict, default=RECOMMENDED_PARAMS
        Parameters used when ``skip_tuning`` is True (same keys as :func:`suggest_params`).
    backbones : tuple of str, default=("frozen", "fine-tuned")
        Backbone states evaluated on detection (keys of :data:`BACKBONE_STATES`).
    """

    n_trials: int = 30
    proxy_epochs: int = 10
    final_epochs: int = 30
    lejepa_final_epochs: Optional[int] = None
    seeds: Tuple[int, ...] = (0,)
    sampler_seed: int = 42
    prune_percentile: float = 33
    n_startup_trials: int = 4
    n_warmup_steps: int = 5
    skip_tuning: bool = False
    fixed_params: Dict[str, object] = field(default_factory=lambda: dict(RECOMMENDED_PARAMS))
    backbones: Tuple[str, ...] = (FROZEN, FINETUNED)

    def __post_init__(self) -> None:
        if not self.backbones or set(self.backbones) - set(BACKBONE_STATES):
            raise ValueError(f"backbones must be chosen from {list(BACKBONE_STATES)}, got {self.backbones}.")


# Bump when the search space changes: Optuna cannot resume a study whose categorical choices differ.
# v3: search space unchanged, but eval settings changed (conf/max_det/NMS), so v2 trials are not comparable.
SEARCH_SPACE_VERSION = "v3"


def suggest_params(trial: optuna.Trial) -> Dict[str, object]:
    """Draw one configuration from the search space (same for every arm)."""
    return {
        "lr0": trial.suggest_float("lr0", 1e-4, 1e-2, log=True),
        "lrf": trial.suggest_float("lrf", 0.01, 0.2),
        "weight_decay": trial.suggest_float("weight_decay", 1e-5, 1e-3, log=True),
        "optimizer": trial.suggest_categorical("optimizer", ["SGD", "AdamW"]),
        "warmup_epochs": trial.suggest_int("warmup_epochs", 0, 3),
        "freeze_backbone_epochs": trial.suggest_categorical("freeze_backbone_epochs", [0, 2, 5, 8]),
        "backbone_lr_mult": trial.suggest_float("backbone_lr_mult", 0.1, 1.0),
        "mosaic": trial.suggest_float("mosaic", 0.0, 1.0),
        "close_mosaic": trial.suggest_categorical("close_mosaic", [0, 3, 5]),
        "mixup": trial.suggest_float("mixup", 0.0, 0.2),
    }


def apply_params(cfg: DetectionEvalConfig, params: Dict[str, object], epochs: int,
                 seed: Optional[int] = None) -> DetectionEvalConfig:
    """Copy a detection config with tuned parameters applied."""
    overrides = {**cfg.train_overrides, "mosaic": params["mosaic"], "mixup": params["mixup"]}
    return replace(
        cfg, epochs=epochs, seed=cfg.seed if seed is None else seed, lr0=params["lr0"], lrf=params["lrf"],
        warmup_epochs=int(params["warmup_epochs"]),
        weight_decay=params["weight_decay"], optimizer=params["optimizer"],
        freeze_backbone_epochs=min(int(params["freeze_backbone_epochs"]), epochs),
        backbone_lr_mult=params["backbone_lr_mult"], close_mosaic=int(params["close_mosaic"]),
        train_overrides=overrides,
    )


def study_storage(cfg: DetectionEvalConfig) -> str:
    """SQLite URL holding the durable, resumable Optuna studies."""
    folder = cfg.output_dir / "optuna"
    folder.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{(folder / 'studies.db').resolve()}"


def save_study_progress(cfg: DetectionEvalConfig, study: optuna.Study) -> Path:
    """Atomically export trial progress for inspection; SQLite remains the resume source."""
    path = cfg.output_dir / "optuna" / f"{study.study_name}_progress.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "study_name": study.study_name,
        "trials": [
            {
                "number": trial.number,
                "state": trial.state.name,
                "value": trial.value,
                "params": trial.params,
                "user_attrs": trial.user_attrs,
                "intermediate_values": trial.intermediate_values,
            }
            for trial in study.get_trials(deepcopy=False)
        ],
    }
    temporary_path = path.with_suffix(".json.tmp")
    temporary_path.write_text(json.dumps(record, indent=2, allow_nan=True))
    temporary_path.replace(path)
    return path


def load_study(cfg: DetectionEvalConfig, arm: str, tcfg: TuningConfig) -> optuna.Study:
    """Create or resume the persisted study of an arm (TPE + percentile pruner)."""
    return optuna.create_study(
        study_name=f"{arm}_{SEARCH_SPACE_VERSION}", storage=study_storage(cfg), direction="maximize", load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=tcfg.sampler_seed),
        pruner=optuna.pruners.PercentilePruner(
            percentile=tcfg.prune_percentile,
            n_startup_trials=tcfg.n_startup_trials,
            n_warmup_steps=tcfg.n_warmup_steps,
        ),
    )


def _init_weights(cfg: DetectionEvalConfig, arm: str) -> str:
    return detection_init_weights(TUNING_ARMS[arm], cfg.weights, cfg.init_dir, f"tune_{arm}")


def final_workers(cfg: DetectionEvalConfig) -> int:
    """Data-loading workers for final training so mosaic/augmentation does not starve the GPU."""
    return max(cfg.workers, min(8, (os.cpu_count() or 2) - 1))


def tuning_max_det(cfg: DetectionEvalConfig) -> int:
    """``TUNING_MAX_DET``, raised (with 20% headroom) when a val image has >250 GT boxes so recall is not capped."""
    worst = max_boxes_per_image(cfg.split_dir / "labels" / "val")
    if worst <= 250:
        return TUNING_MAX_DET
    return max(TUNING_MAX_DET, int(math.ceil(worst * 1.2 / 50) * 50))


def tune_arm(cfg: DetectionEvalConfig, data_yaml: Path, arm: str, tcfg: TuningConfig,
             device: str, coco_state=None) -> optuna.Study:
    """Run (or resume) the proxy search of one arm; objective is val mAP50-95."""
    study = load_study(cfg, arm, tcfg)
    progress_path = save_study_progress(cfg, study)
    print(f"Resuming {study.study_name}; durable study: {study_storage(cfg)}, "
          f"progress snapshot: {progress_path}", flush=True)
    done = [t for t in study.trials if t.state.is_finished()]
    remaining = tcfg.n_trials - len(done)
    if remaining <= 0:
        return study
    init = _init_weights(cfg, arm)
    max_det = tuning_max_det(cfg)

    def objective(trial: optuna.Trial) -> float:
        trial_cfg = apply_params(cfg, suggest_params(trial), tcfg.proxy_epochs)
        # Same low-candidate validation settings for per-epoch val and the final val of best.pt.
        trial_cfg = replace(trial_cfg, val_conf=TUNING_VAL_CONF,
                            train_overrides={**trial_cfg.train_overrides, "max_det": max_det})

        def report(epoch: int, metrics: Dict[str, float]) -> None:
            if epoch >= trial_cfg.epochs:  # the trainer's final val of best.pt fires one step past the last epoch
                return
            value = metrics.get(VAL_METRIC_KEY)
            if value is None or not np.isfinite(value):
                return
            trial.report(float(value), epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

        name = f"tune_{arm}_trial{trial.number:03d}"
        print(f"\nStarting trial #{trial.number:03d} "
              f"({trial.number + 1} of {tcfg.n_trials}): {name}", flush=True)
        final: Dict[str, float] = {}
        try:
            # Scoped NMS patch: generous time limit + candidate cap; counts timeouts over all val passes of the trial.
            with tuning_nms(TUNING_MAX_NMS, TUNING_NMS_MAX_TIME_IMG, TUNING_NMS_ON_CPU) as timeouts:
                try:
                    run_dir, _ = finetune_detector(init, data_yaml, trial_cfg, name, device, coco_state,
                                                   TUNING_ARMS[arm], epoch_callback=report, final_metrics=final)
                finally:
                    trial.set_user_attr("nms_timeouts", timeouts.count)
                    trial.set_user_attr("had_nms_timeout", timeouts.count > 0)
                    trial.set_user_attr("val_conf", TUNING_VAL_CONF)
                    trial.set_user_attr("val_max_det", max_det)
                    if timeouts.count:
                        print(f"WARNING: trial {trial.number} had {timeouts.count} NMS timeout(s); metrics truncated.")
        except RuntimeError as error:
            # Diverged (NaN) predictions or MPS masked-assignment bugs break the TAL assigner.
            if "shape mismatch" not in str(error):
                raise
            print(f"Trial {trial.number} pruned: assigner shape mismatch ({error}). "
                  "If this repeats, set DetectionEvalConfig.device='cpu' or lower lr0.")
            raise optuna.TrialPruned() from error
        # The trainer already validated best.pt on the val split with the identical settings
        # (conf, iou, max_det, imgsz, batch), so reuse it instead of running another val pass.
        value = final.get(VAL_METRIC_KEY)
        if value is None or not np.isfinite(value):
            with tuning_nms(TUNING_MAX_NMS, TUNING_NMS_MAX_TIME_IMG, TUNING_NMS_ON_CPU):
                value = validate_detector(run_dir / "weights" / "best.pt", data_yaml, trial_cfg, name, device,
                                          split="val", conf=TUNING_VAL_CONF, max_det=max_det)["mAP50-95"]
        return float(value)

    def save_progress(study: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
        save_study_progress(cfg, study)

    study.optimize(objective, n_trials=remaining, callbacks=[save_progress])
    return study


def benchmark_val_pass(weights: Path, data_yaml: Path, cfg: DetectionEvalConfig, device: str,
                       include_baseline: bool = False) -> pd.DataFrame:
    """Time one val pass of ``weights`` under old/new settings and print a before/after table.

    ``baseline`` (conf=0.001, stock NMS limits) can take over an hour on MPS, hence opt-in.
    Also compares NMS on MPS vs one CPU transfer per batch. Speeds are Ultralytics per-image ms.
    """
    max_det = tuning_max_det(cfg)
    runs = [("tuned conf=%.2f, NMS on device" % TUNING_VAL_CONF, TUNING_VAL_CONF, True, False),
            ("tuned conf=%.2f, NMS on CPU" % TUNING_VAL_CONF, TUNING_VAL_CONF, True, True)]
    if include_baseline:
        runs.insert(0, ("baseline conf=0.001, stock limits", 0.001, False, False))
    rows = []
    for label, conf, patched, on_cpu in runs:
        start = time.time()
        with tuning_nms(TUNING_MAX_NMS, TUNING_NMS_MAX_TIME_IMG, on_cpu) if patched else tuning_nms(
                30000, 0.05, False) as timeouts:
            m = YOLO(str(weights)).val(data=str(data_yaml), imgsz=cfg.image_size, batch=cfg.batch_size,
                                       device=device, split="val", plots=False, conf=conf, max_det=max_det,
                                       project=str(cfg.runs_dir), name="benchmark_val", exist_ok=True)
        rows.append({"setting": label, "postprocess_ms_img": m.speed["postprocess"],
                     "inference_ms_img": m.speed["inference"], "wall_s": time.time() - start,
                     "nms_timeouts": timeouts.count, "mAP50-95": float(m.box.map)})
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    return table


def evaluation_split(cfg: DetectionEvalConfig) -> str:
    """Designated evaluation split: ``"test"`` when held out, else ``"val"``."""
    return "test" if cfg.test_ratio > 0 else "val"


def best_params_path(cfg: DetectionEvalConfig) -> Path:
    """JSON file holding the best LeJEPA hyper-parameters."""
    return cfg.output_dir / "optuna" / "best_params_lejepa.json"


def save_best_params(cfg: DetectionEvalConfig, study: optuna.Study) -> Path:
    """Write the best LeJEPA configuration to JSON and log it."""
    path = best_params_path(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    states = dict(Counter(t.state.name for t in study.trials))
    record = {"best_value_val_mAP50-95": study.best_value, "best_trial": study.best_trial.number,
              "params": study.best_params, "trials": states}
    path.write_text(json.dumps(record, indent=2))
    print(f"Best LeJEPA configuration (val mAP50-95 = {study.best_value:.4f}, "
          f"trial {study.best_trial.number}; trials: {states}) saved to {path}")
    for key, value in study.best_params.items():
        print(f"    {key}: {value}")
    return path


def run_tuning(cfg: DetectionEvalConfig, tcfg: TuningConfig = TuningConfig()) -> Dict[str, optuna.Study]:
    """Tune the LeJEPA arm only and save its best configuration.

    ``cfg.weights.lejepa_checkpoint`` must point at the pretrained encoder and
    ``cfg.test_ratio`` must be positive so a test split is held out.
    """
    if cfg.test_ratio <= 0:
        raise ValueError("Set DetectionEvalConfig.test_ratio > 0 so tuning never touches the test split.")
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    device = ultralytics_device(select_device(cfg.device))
    data_yaml = prepare_detection_split(cfg.source_dir, cfg.split_dir, cfg.class_names, cfg.val_ratio,
                                        cfg.max_train_images, cfg.seed, cfg.split_by, cfg.test_ratio)
    if tcfg.skip_tuning:
        print("skip_tuning=True: using fixed hyper-parameters, no Optuna search.")
        return {}
    coco_state = coco_state_dict(cfg.weights)
    studies = {arm: tune_arm(cfg, data_yaml, arm, tcfg, device, coco_state) for arm in TUNED_ARMS}
    for study in studies.values():
        save_best_params(cfg, study)
    return studies


def best_params(cfg: DetectionEvalConfig, tcfg: TuningConfig,
                studies: Optional[Dict[str, optuna.Study]] = None) -> Dict[str, object]:
    """Parameters shared by both final arms: the fixed set when tuning is skipped, else the LeJEPA best."""
    if tcfg.skip_tuning:
        return tcfg.fixed_params
    if studies and "lejepa_init" in studies:
        return studies["lejepa_init"].best_params
    path = best_params_path(cfg)
    if path.exists():
        return json.loads(path.read_text())["params"]
    return load_study(cfg, "lejepa_init", tcfg).best_params


def final_run_name(arm: str, seed: int, backbone: str = FINETUNED) -> str:
    """Folder name of a final run inside ``cfg.runs_dir``."""
    return f"final_{arm}_frozen_seed{seed}" if backbone == FROZEN else f"final_{arm}_seed{seed}"


def final_run_names(tcfg: TuningConfig) -> Dict[str, Tuple[str, int, str]]:
    """Every final run needed for the comparison: run name to ``(arm, seed, backbone state)``."""
    return {final_run_name(arm, seed, backbone): (arm, seed, backbone)
            for backbone in tcfg.backbones for arm in TUNING_ARMS for seed in tcfg.seeds}


def check_backbone_state(weights: Path, cfg: DetectionEvalConfig, arm: str, backbone: str) -> str:
    """Confirm that a detector's backbone really is frozen or fine-tuned.

    The backbone is compared with the pretrained one. Without the pretrained
    weights, the ``freeze`` setting stored in the checkpoint decides.

    Returns
    -------
    str
        Evidence shown in the result tables, e.g. ``"0 of 135 tensors changed"``.

    Raises
    ------
    ValueError
        If a detector labelled frozen has a changed backbone. The opposite
        case only prints a warning, so saved fine-tuned models stay usable.
    """
    comparison = backbone_tensors_changed(weights, TUNING_ARMS[arm], cfg.weights)
    if comparison is None:
        freeze = ((YOLO(str(weights)).ckpt or {}).get("train_args") or {}).get("freeze")
        frozen = isinstance(freeze, int) and freeze >= BACKBONE_LAYERS
        evidence = f"trained with freeze={freeze}"
    else:
        frozen = comparison[0] == 0
        evidence = f"{comparison[0]} of {comparison[1]} tensors changed"
    if backbone == FROZEN and not frozen:
        raise ValueError(f"{weights} has a {FINETUNED} backbone ({evidence} from the pretrained "
                         f"{display_variant_name(TUNING_ARMS[arm])}), expected a {FROZEN} one.")
    if backbone == FINETUNED and frozen:
        print(f"WARNING: {weights} is evaluated as {FINETUNED}, but its backbone equals the pretrained one "
              f"({evidence}). It was trained frozen, or its best epoch fell inside the backbone-freeze warm-up.")
    return evidence


def exact_detector(weights: Path, cfg: DetectionEvalConfig, arm: str, backbone: str) -> Path:
    """Return the file to score, undoing half-precision clipping where that is possible.

    A frozen backbone is restored from the pretrained weights. The clipped
    values of a fine-tuned one are not stored anywhere, so it is only reported.
    """
    if backbone == FROZEN:
        check_backbone_state(weights, cfg, arm, backbone)
        return restore_frozen_backbone(weights, TUNING_ARMS[arm], cfg.weights)
    state = YOLO(str(weights)).model.state_dict()
    clipped = {name: count for name, count in clipped_values(state, at_limit=True).items()
               if name.endswith("running_var")}
    if clipped and not clipped_values(state):  # values above the limit mean it was saved in full precision
        print(f"NOTE: {weights} was saved in half precision, which clipped {sum(clipped.values())} BatchNorm "
              f"variances ({', '.join(clipped)}). It is scored as saved; new trainings keep the exact values.")
    return Path(weights)


def reusable_run(cfg: DetectionEvalConfig, name: str, arm: str, backbone: str) -> Optional[Path]:
    """``best.pt`` of a finished final run with the expected backbone state, else ``None``."""
    weights = cfg.runs_dir / name / "weights" / "best.pt"
    try:
        finished, _ = check_saved_detector(weights, cfg)
        check_backbone_state(weights, cfg, arm, backbone)
    except (FileNotFoundError, ValueError):
        return None
    return weights if finished else None


def find_frozen_runs(cfg: DetectionEvalConfig, arm: str) -> List[str]:
    """Run folders of any name whose detector kept the pretrained backbone of ``arm``, newest first.

    Tuning trials and the final runs, which have fixed names, are left out.
    """
    matches = []
    for weights in cfg.runs_dir.glob("*/weights/best.pt"):
        folder = weights.parents[1].name
        if folder.startswith(("tune_", "final_")):
            continue
        try:
            comparison = backbone_tensors_changed(weights, TUNING_ARMS[arm], cfg.weights)
        except Exception as error:  # unreadable file or another architecture
            print(f"[{folder}] not checked for a frozen backbone: {error}")
            continue
        if comparison is not None and comparison[0] == 0:
            matches.append((weights.stat().st_mtime, folder))
    return [folder for _, folder in sorted(matches, reverse=True)]


def check_saved_detector(weights: Path, cfg: DetectionEvalConfig) -> Tuple[bool, str]:
    """Check that a ``.pt`` file is a detector fine-tuned for the classes of ``cfg``.

    Parameters
    ----------
    weights : pathlib.Path
        Ultralytics checkpoint.
    cfg : DetectionEvalConfig
        Detection configuration (classes and image size).

    Returns
    -------
    finished : bool
        ``False`` when the checkpoint comes from a training run that was interrupted.
    description : str
        Training epochs and image size, for logging.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    ValueError
        If it is not a detector trained on these classes, e.g. the stock COCO
        ``yolov8n.pt`` or an exported initialisation with a random head.
    """
    weights = Path(weights)
    if not weights.is_file():
        raise FileNotFoundError(f"File not found: {weights}")
    try:
        model = YOLO(str(weights))
        classes, checkpoint = model.names, model.ckpt or {}
    except Exception as error:
        raise ValueError(f"{weights} is not a readable YOLO detector ({error}).") from error
    if len(classes) != len(cfg.class_names):
        raise ValueError(f"{weights} predicts {len(classes)} classes, expected {len(cfg.class_names)} "
                         f"{cfg.class_names}. Give the detector fine-tuned on cotton bolls (best.pt), "
                         "not the initial weights.")
    if checkpoint.get("epoch") is None:
        raise ValueError(f"{weights} holds initial weights that were never fine-tuned.")
    train_args = checkpoint.get("train_args") or {}
    size = train_args.get("imgsz")
    if size is not None and size != cfg.image_size:
        print(f"WARNING: {weights} was trained at image size {size} but is evaluated at {cfg.image_size}.")
    # Ultralytics sets epoch to -1 when training ends; interrupted runs keep the epoch number.
    finished = int(checkpoint["epoch"]) == -1
    return finished, f"{train_args.get('epochs', '?')} epochs, image size {size or '?'}"


def find_saved_detectors(cfg: DetectionEvalConfig, tcfg: TuningConfig = TuningConfig()) -> Dict[str, Path]:
    """Find the fine-tuned detectors that are already saved in ``cfg.runs_dir``.

    Frozen-backbone detectors are in ``final_<arm>_frozen_seed<k>`` and
    fine-tuned ones in ``final_<arm>_seed<k>``. For a fine-tuned detector of the
    first seed the fallback is the run of :func:`lejepa_cotton.pipeline.run_detection_evaluation`
    named after the variant (``lejepa``, ``coco_backbone``); for a frozen one it
    is any run whose backbone equals the pretrained one. Nothing is trained
    or deleted, and unfinished runs are reported but not used.

    Parameters
    ----------
    cfg : DetectionEvalConfig
        Detection configuration.
    tcfg : TuningConfig
        Supplies the final-training seeds.

    Returns
    -------
    dict of str to pathlib.Path
        Final run name to ``best.pt``; missing runs are left out.
    """
    found: Dict[str, Path] = {}
    for name, (arm, seed, backbone) in final_run_names(tcfg).items():
        folders = [name]
        if seed == tcfg.seeds[0] and not (cfg.runs_dir / name / "weights" / "best.pt").is_file():
            folders += find_frozen_runs(cfg, arm) if backbone == FROZEN else [TUNING_ARMS[arm]]
        for folder in folders:
            weights = cfg.runs_dir / folder / "weights" / "best.pt"
            if not weights.is_file():
                continue
            try:
                finished, description = check_saved_detector(weights, cfg)
                evidence = check_backbone_state(weights, cfg, arm, backbone)
            except ValueError as error:
                print(f"[{name}] ignored: {error}")
                continue
            if not finished:
                print(f"[{name}] ignored: training of {weights} was interrupted.")
                continue
            print(f"[{name}] found saved {backbone}-backbone model {weights} "
                  f"({description}; backbone: {evidence})")
            found[name] = weights
            break
    return found


def warn_if_not_comparable(cfg: DetectionEvalConfig, weights: Dict[str, Path]) -> None:
    """Warn when saved detectors were not all produced by :func:`retrain_best` in this output folder."""
    other = {name: path for name, path in weights.items()
             if Path(path).resolve() != (cfg.runs_dir / name / "weights" / "best.pt").resolve()}
    if other:
        print("WARNING: these models do not come from the final-training step: "
              + ", ".join(f"{name} = {path}" for name, path in other.items())
              + ".\n  Check that they were trained on the training images of this split (otherwise the evaluation "
                "scores are inflated) and with the same settings as the model they are compared with.")


def score_detector(weights: Path, data_yaml: Path, cfg: DetectionEvalConfig, arm: str, seed: int,
                   device: str, backbone: str = FINETUNED) -> List[dict]:
    """Score one detector on the evaluation split and, as a diagnostic, on the training split."""
    name = final_run_name(arm, seed, backbone)
    evidence = check_backbone_state(weights, cfg, arm, backbone)
    print(f"\n=== DETECTION | {backbone.upper()} BACKBONE | {display_variant_name(TUNING_ARMS[arm])} ===\n"
          f"{BACKBONE_STATES[backbone]} ({evidence})", flush=True)
    # conf=0.001 floods NMS; without the patched time limit Ultralytics silently drops detections.
    with tuning_nms(TUNING_MAX_NMS, TUNING_NMS_MAX_TIME_IMG, TUNING_NMS_ON_CPU) as timeouts:
        rows = [{"backbone": backbone, "arm": arm, "seed": seed, "split": label,
                 **validate_detector(weights, data_yaml, cfg, name, device, split=split,
                                     conf=FINAL_EVAL_CONF, max_det=tuning_max_det(cfg)),
                 "backbone_check": evidence, "weights": str(weights)}
                for label, split in (("eval", evaluation_split(cfg)), ("train", "train"))]
    if timeouts.count:
        print(f"WARNING: {name} had {timeouts.count} NMS timeout(s) during final scoring.")
    return rows


def retrain_best(cfg: DetectionEvalConfig, tcfg: TuningConfig = TuningConfig(),
                 studies: Optional[Dict[str, optuna.Study]] = None,
                 reuse_existing: bool = False,
                 weights: Optional[Dict[str, Path]] = None) -> pd.DataFrame:
    """Score both arms with a frozen and a fine-tuned backbone, training only missing detectors.

    For ``"frozen"`` the pretrained backbone (weights and BatchNorm statistics)
    stays fixed and only the neck and head are trained; for ``"fine-tuned"``
    everything is trained. All other settings are identical.

    Saved detectors are evaluated as they are: they are never retrained or
    deleted. An arm without one is trained for ``final_epochs`` with the best
    LeJEPA hyper-parameters; the LeJEPA-init and COCO-init backbones use the
    identical pipeline and parameters. Each model is scored on the evaluation
    split (the test split when ``cfg.test_ratio > 0``, else validation), the
    primary benchmark, and on the training split as a diagnostic.

    Parameters
    ----------
    cfg : DetectionEvalConfig
        Detection configuration.
    tcfg : TuningConfig
        Final-training epochs and seeds.
    studies : dict or None, default=None
        Output of :func:`run_tuning`; only needed for arms that are trained.
    reuse_existing : bool, default=False
        Look for saved detectors with :func:`find_saved_detectors`. With
        ``False`` and no ``weights``, both arms are retrained.
    weights : dict of str to pathlib.Path or None, default=None
        Saved detectors to evaluate (run name to ``.pt``), as returned by
        :func:`lejepa_cotton.prompts.prompt_saved_detectors`. Takes precedence
        over ``reuse_existing``; runs left out are trained, unless they were
        finished since ``weights`` was collected (e.g. when a cell is run again).

    Returns
    -------
    pandas.DataFrame
        One row per backbone state, arm, seed and split (``"eval"`` or ``"train"``) with
        precision, recall, F1, mAP50, mAP50-95, mAP75 and the ``weights`` file
        that was scored, and ``backbone_check``, the comparison with the
        pretrained backbone; also saved to ``<output_dir>/optuna/final_runs.csv``
        and ``final_summary.csv`` (evaluation split, mean ± std per arm).
    """
    keep_finished = weights is not None
    if weights is None:
        weights = find_saved_detectors(cfg, tcfg) if reuse_existing else {}
    runs_needed = final_run_names(tcfg)
    unknown = set(weights) - set(runs_needed)
    if unknown:
        raise ValueError(f"Unknown run names {sorted(unknown)}; expected {list(runs_needed)}.")
    for name, path in weights.items():
        arm, _, backbone = runs_needed[name]
        check_saved_detector(path, cfg)
        check_backbone_state(path, cfg, arm, backbone)
    if keep_finished:
        weights = dict(weights)
        for name, (arm, _, backbone) in runs_needed.items():
            finished_run = reusable_run(cfg, name, arm, backbone) if name not in weights else None
            if finished_run is not None:
                print(f"[{name}] already trained: using {finished_run}")
                weights[name] = finished_run
    warn_if_not_comparable(cfg, weights)
    device = ultralytics_device(select_device(cfg.device))
    folder = cfg.output_dir / "optuna"
    folder.mkdir(parents=True, exist_ok=True)
    data_yaml = ensure_detection_split(cfg)
    arm_epochs = {"lejepa_init": tcfg.lejepa_final_epochs or tcfg.final_epochs, "coco_init": tcfg.final_epochs}
    to_train = [name for name in runs_needed if name not in weights]
    if to_train:
        coco_state = coco_state_dict(cfg.weights)
        try:
            params = best_params(cfg, tcfg, studies)
        except ValueError:  # no finished study, e.g. when only external detectors were supplied
            params = tcfg.fixed_params
            print("No tuning results found; using TuningConfig.fixed_params.")
        print(f"Final training of {to_train} (epochs {arm_epochs}) with: {params}")
    rows = []
    for name, (arm, seed, backbone) in runs_needed.items():
        if name in weights:
            best = exact_detector(Path(weights[name]), cfg, arm, backbone)
            print(f"[{name}] evaluating saved model {best} (no training)", flush=True)
            rows.extend(score_detector(best, data_yaml, cfg, arm, seed, device, backbone))
            continue
        run_cfg = apply_params(cfg, params, arm_epochs[arm], seed)
        if backbone == FROZEN:
            run_cfg = replace(run_cfg, freeze=BACKBONE_LAYERS, freeze_backbone_epochs=0, backbone_lr_mult=1.0)
        init = _init_weights(cfg, arm)
        shutil.rmtree(cfg.runs_dir / name, ignore_errors=True)
        train_cfg = replace(run_cfg, val_conf=TUNING_VAL_CONF, workers=final_workers(run_cfg),
                            train_overrides={**run_cfg.train_overrides, "max_det": tuning_max_det(cfg),
                                             "cache": "ram"})
        print(f"[{name}] training {arm_epochs[arm]} epochs from {init} ({BACKBONE_STATES[backbone]})", flush=True)
        with tuning_nms(TUNING_MAX_NMS, TUNING_NMS_MAX_TIME_IMG, TUNING_NMS_ON_CPU) as timeouts:
            run_dir, _ = finetune_detector(init, data_yaml, train_cfg, name, device, coco_state,
                                           TUNING_ARMS[arm])
        if timeouts.count:
            print(f"WARNING: {name} had {timeouts.count} NMS timeout(s) during training validation.")
        rows.extend(score_detector(run_dir / "weights" / "best.pt", data_yaml, run_cfg, arm, seed, device,
                                   backbone))
    runs = pd.DataFrame(rows)
    runs.to_csv(folder / "final_runs.csv", index=False)
    summary_table(runs[runs["split"] == "eval"]).to_csv(folder / "final_summary.csv")
    return runs


def select_backbone(runs: pd.DataFrame, backbone: str) -> pd.DataFrame:
    """Rows of one backbone state; tables saved before the frozen evaluation hold only fine-tuned runs."""
    if "backbone" in runs:
        return runs[runs["backbone"] == backbone]
    return runs if backbone == FINETUNED else runs.iloc[:0]


def scored_weights(runs: pd.DataFrame, backbone: str = FINETUNED) -> Dict[str, Path]:
    """Run name to the detector file scored by :func:`retrain_best`, for one backbone state."""
    unique = select_backbone(runs, backbone).drop_duplicates(["arm", "seed"])
    return {final_run_name(row.arm, row.seed, backbone): Path(row.weights) for row in unique.itertuples()}


def detection_table(runs: pd.DataFrame, backbone: str) -> pd.DataFrame:
    """Evaluation-split detection scores of one backbone state, one readable row per model and seed.

    Parameters
    ----------
    runs : pandas.DataFrame
        Output of :func:`retrain_best`.
    backbone : {"frozen", "fine-tuned"}
        Backbone state to show.

    Returns
    -------
    pandas.DataFrame
        Model, backbone state, metrics and the check against the pretrained backbone.
    """
    rows = select_backbone(runs, backbone)
    rows = rows[rows["split"] == "eval"]
    table = rows[["precision", "recall", "f1", "mAP50", "mAP50-95"]].round(4)
    table.insert(0, "seed", rows["seed"])
    table.insert(0, "backbone", backbone)
    table.insert(0, "model", [display_variant_name(TUNING_ARMS[arm]) for arm in rows["arm"]])
    if "backbone_check" in rows:
        table["backbone vs pretrained"] = rows["backbone_check"]
    return table.reset_index(drop=True)


def summary_table(runs: pd.DataFrame) -> pd.DataFrame:
    """Mean ± std (sample std over seeds) of the detection metrics per backbone state and arm."""
    metrics = [m for m in ("precision", "recall", "f1", "mAP50", "mAP50-95") if m in runs]
    grouped = runs.groupby(["backbone", "arm"] if "backbone" in runs else "arm")[metrics]
    table = grouped.mean().add_suffix("_mean").join(grouped.std(ddof=1).add_suffix("_std"))
    for metric in metrics:
        table[metric] = [f"{m:.4f} ± {s:.4f}" for m, s in
                         zip(table[f"{metric}_mean"], table[f"{metric}_std"].fillna(0.0))]
    return table


def print_best_params(studies: Dict[str, optuna.Study], tcfg: Optional[TuningConfig] = None) -> None:
    """Print best value and parameters of every arm (or the fixed set when tuning is skipped)."""
    if not studies:
        print("No studies (tuning skipped); fixed parameters:")
        for key, value in (tcfg or TuningConfig()).fixed_params.items():
            print(f"    {key}: {value}")
        return
    for arm, study in studies.items():
        print(f"[{arm}] best val mAP50-95 = {study.best_value:.4f} (trial {study.best_trial.number})")
        for key, value in study.best_params.items():
            print(f"    {key}: {value}")


def plot_optimization_history(studies: Dict[str, optuna.Study], out_path: Optional[Path] = None):
    """Plot trial values and running best per arm."""
    if not studies:
        print("No studies to plot (tuning skipped).")
        return None
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for arm, study in studies.items():
        trials = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
        values = [t.value for t in trials]
        label = display_variant_name(TUNING_ARMS[arm])
        line, = ax.plot([t.number for t in trials], values, "o", alpha=0.5, label=f"{label} trials")
        ax.plot([t.number for t in trials], np.maximum.accumulate(values) if values else [],
                color=line.get_color(), label=f"{label} best so far")
    ax.set(xlabel="Trial", ylabel="Val mAP50-95", title="Optuna optimisation history")
    ax.grid(True, alpha=0.4)
    ax.legend(fontsize=8)
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=200, bbox_inches="tight")
    return fig
