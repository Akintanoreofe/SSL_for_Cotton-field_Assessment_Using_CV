"""BatchNorm variances above the half-precision limit must not break or distort the detection evaluation."""

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from lejepa_cotton import (
    DetectionEvalConfig, TuningConfig, WeightSources, prompt_saved_detectors, retrain_best, scored_weights, tuning,
)
from lejepa_cotton.core_evaluation import FP16_MAX, clipped_values
from lejepa_cotton.core_pretraining import YOLOv8GAPEncoder, save_encoder
from ultralytics import YOLO

FROZEN = "final_lejepa_init_frozen_seed0"
FINETUNED = "final_lejepa_init_seed0"
LAYER = "8.cv2.bn.running_var"


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    source = tmp_path / "det"
    (source / "images").mkdir(parents=True)
    (source / "labels").mkdir()
    rng = np.random.default_rng(0)
    for i in range(12):
        Image.fromarray(rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)).save(source / "images" / f"im{i}.jpg")
        (source / "labels" / f"im{i}.txt").write_text("0 0.5 0.5 0.4 0.4\n")
    encoder = YOLOv8GAPEncoder()
    encoder.backbone.layers.state_dict()[LAYER][:5] = 1.0e5
    save_encoder(encoder, tmp_path / "encoder.pth")
    stock = YOLO("yolov8n.yaml")
    stock.save(tmp_path / "coco.pt")
    monkeypatch.setattr(tuning, "TUNING_ARMS", {"lejepa_init": "lejepa"})
    monkeypatch.setattr("lejepa_cotton.prompts.TUNING_ARMS", {"lejepa_init": "lejepa"})
    monkeypatch.setattr("lejepa_cotton.core_evaluation.check_initialisation", lambda *a: None)
    return DetectionEvalConfig(source_dir=source, output_dir=tmp_path / "out", image_size=64, batch_size=4,
                               weights=WeightSources(tmp_path / "encoder.pth", coco_weights=str(tmp_path / "coco.pt")),
                               val_ratio=0.25, test_ratio=0.25, device="cpu")


@pytest.fixture
def tcfg():
    return TuningConfig(skip_tuning=True, final_epochs=1, fixed_params={
        **TuningConfig().fixed_params, "freeze_backbone_epochs": 0, "warmup_epochs": 0, "close_mosaic": 0})


def variances(path):
    return YOLO(str(path)).model.state_dict()[f"model.{LAYER}"]


def clip(path):
    """Rewrite a checkpoint the way Ultralytics stores it."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    checkpoint["model"].half()
    for tensor in checkpoint["model"].state_dict().values():
        if tensor.is_floating_point():
            torch.nan_to_num_(tensor)
    torch.save(checkpoint, path)


def test_pipeline_runs_in_order_and_again(cfg, tcfg, monkeypatch, capsys):
    saved = prompt_saved_detectors(cfg, tcfg, train_missing=True, input_fn=lambda _: pytest.fail("should not ask"))
    assert saved == {}
    runs = retrain_best(cfg, tcfg, weights=saved)
    frozen, tuned = (cfg.runs_dir / name / "weights" / "best.pt" for name in (FROZEN, FINETUNED))
    assert set(runs.loc[runs["backbone"] == "frozen", "backbone_check"]) == {"0 of 135 tensors changed"}
    # new checkpoints keep the exact values
    assert torch.all(variances(frozen)[:5] == 1.0e5)
    assert clipped_values(YOLO(str(tuned)).model.state_dict())

    # running the cell again with the old, empty dictionary neither retrains nor deletes anything
    monkeypatch.setattr(tuning, "finetune_detector", lambda *a, **k: pytest.fail("must not train"))
    before = frozen.read_bytes()
    retrain_best(cfg, tcfg, weights=saved)
    assert frozen.read_bytes() == before and saved == {}

    # checkpoints saved by the earlier version are clipped
    for path in (frozen, tuned):
        clip(path)
    before = frozen.read_bytes()
    assert float(variances(frozen).max()) == FP16_MAX
    capsys.readouterr()
    found = prompt_saved_detectors(cfg, tcfg, input_fn=lambda _: pytest.fail("should not ask"))
    assert found == {FROZEN: frozen, FINETUNED: tuned}
    scored = scored_weights(retrain_best(cfg, tcfg, weights=found), "frozen")[FROZEN]
    assert Path(scored).name == "best_exact_backbone.pt" and frozen.read_bytes() == before
    assert torch.all(variances(scored)[:5] == 1.0e5)
    clipped, exact = (YOLO(str(p)).model.state_dict() for p in (frozen, scored))
    assert all(torch.equal(clipped[k], exact[k]) for k in exact if int(k.split(".")[1]) >= 10)
    assert "NOTE" in capsys.readouterr().out

    # a backbone that really was trained is still rejected
    with pytest.raises(ValueError, match="has a fine-tuned backbone"):
        retrain_best(cfg, tcfg, weights={**found, FROZEN: tuned})
