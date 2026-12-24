"""Tests for evaluating saved detectors without training and for the per-dataset probe plots."""

import numpy as np
import pytest
import torch
from PIL import Image
from ultralytics import YOLO

from lejepa_cotton import (
    DetectionEvalConfig,
    TuningConfig,
    WeightSources,
    find_saved_detectors,
    probe_condition_plots,
    ProbeEvalConfig,
    prompt_saved_detectors,
    retrain_best,
    run_final_report,
    run_probe_evaluation,
    scored_weights,
    tuning,
)
from test_conditions_and_count_pca import make_plot_status_dataset

FINETUNED_ONLY = TuningConfig(backbones=("fine-tuned",))
NAMES = {"final_lejepa_init_seed0", "final_coco_init_seed0"}


@pytest.fixture
def cfg(tmp_path):
    source = tmp_path / "det"
    (source / "images").mkdir(parents=True)
    (source / "labels").mkdir()
    rng = np.random.default_rng(0)
    for i in range(12):
        Image.fromarray(rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)).save(source / "images" / f"im{i}.jpg")
        (source / "labels" / f"im{i}.txt").write_text("0 0.5 0.5 0.4 0.4\n0 0.55 0.5 0.4 0.4\n")
    return DetectionEvalConfig(source_dir=source, output_dir=tmp_path / "out", weights=WeightSources(tmp_path / "x"),
                               image_size=64, batch_size=4, val_ratio=0.25, test_ratio=0.25, device="cpu")


def save_detector(path, epoch=-1, classes=1):
    """Write a random detector with the metadata of a trained Ultralytics checkpoint."""
    path.parent.mkdir(parents=True, exist_ok=True)
    model = YOLO("yolov8n.yaml").model if classes == 80 else None
    if model is None:
        from ultralytics.nn.tasks import DetectionModel
        model = DetectionModel("yolov8n.yaml", nc=classes, verbose=False)
    checkpoint = {"model": model, "train_args": {"epochs": 50, "imgsz": 64, "task": "detect"}}
    if epoch is not None:
        checkpoint["epoch"] = epoch
    torch.save(checkpoint, path)
    return path


def run_path(cfg, folder):
    return cfg.runs_dir / folder / "weights" / "best.pt"


def test_saved_runs_are_found_without_prompting(cfg):
    save_detector(run_path(cfg, "final_lejepa_init_seed0"))
    save_detector(run_path(cfg, "lejepa"))
    save_detector(run_path(cfg, "coco_backbone"))
    found = prompt_saved_detectors(cfg, FINETUNED_ONLY, input_fn=lambda _: pytest.fail("should not ask"))
    assert found == {"final_lejepa_init_seed0": run_path(cfg, "final_lejepa_init_seed0"),
                     "final_coco_init_seed0": run_path(cfg, "coco_backbone")}


def test_unusable_runs_are_not_picked_up(cfg, capsys):
    save_detector(run_path(cfg, "final_lejepa_init_seed0"), epoch=3)
    save_detector(run_path(cfg, "final_coco_init_seed0"), classes=80)
    assert find_saved_detectors(cfg) == {}
    out = capsys.readouterr().out
    assert "was interrupted" in out and "80 classes" in out


def test_prompt_rejects_initial_weights_then_accepts_path_or_train(cfg, tmp_path):
    initial = save_detector(tmp_path / "init.pt", epoch=None)
    stock = save_detector(tmp_path / "yolov8n.pt", classes=80)
    good = save_detector(tmp_path / "my models" / "best.pt")
    answers = iter([str(tmp_path / "nope.pt"), str(initial), str(stock), f'"{good}"', " Train "])
    assert prompt_saved_detectors(cfg, FINETUNED_ONLY, input_fn=lambda _: next(answers)) == {"final_lejepa_init_seed0": good}
    chosen = prompt_saved_detectors(cfg, FINETUNED_ONLY, defaults={"lejepa_init": good, "coco_init": good},
                                    input_fn=lambda _: pytest.fail("should not ask"))
    assert set(chosen) == NAMES


def test_saved_models_are_scored_and_never_trained_or_deleted(cfg, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(tuning, "finetune_detector", lambda *a, **k: pytest.fail("must not train"))
    lejepa = save_detector(run_path(cfg, "final_lejepa_init_seed0"))
    coco = save_detector(tmp_path / "elsewhere" / "best.pt")
    before = lejepa.read_bytes()
    weights = {"final_lejepa_init_seed0": lejepa, "final_coco_init_seed0": coco}
    runs = retrain_best(cfg, FINETUNED_ONLY, weights=weights)
    split_time = (cfg.split_dir / "dataset.yaml").stat().st_mtime_ns
    assert len(runs) == 4 and scored_weights(runs) == weights
    assert lejepa.read_bytes() == before
    assert "do not come from the final-training step" in capsys.readouterr().out
    assert "no training log" in run_final_report(cfg, runs)
    retrain_best(cfg, FINETUNED_ONLY, weights=weights)
    assert (cfg.split_dir / "dataset.yaml").stat().st_mtime_ns == split_time


def test_only_the_missing_arm_is_trained(cfg, monkeypatch):
    kept = save_detector(run_path(cfg, "final_lejepa_init_seed0"))
    trained = []

    def fake_training(init, data_yaml, run_cfg, name, *args, **kwargs):
        trained.append(name)
        return save_detector(run_path(cfg, name)).parents[1], {}

    monkeypatch.setattr(tuning, "finetune_detector", fake_training)
    monkeypatch.setattr(tuning, "coco_state_dict", lambda _: {})
    monkeypatch.setattr(tuning, "_init_weights", lambda *_: "init.pt")
    retrain_best(cfg, TuningConfig(skip_tuning=True, backbones=("fine-tuned",)), reuse_existing=True)
    assert trained == ["final_coco_init_seed0"] and kept.exists()


def test_probe_writes_result_and_pca_plots_for_each_dataset(tmp_path):
    datasets = {c: make_plot_status_dataset(tmp_path / c, c, seed=i) for i, c in enumerate(("foliated", "defoliated"))}
    cfg = ProbeEvalConfig(output_dir=tmp_path / "out", weights=WeightSources(tmp_path / "none.pth"),
                          datasets=datasets, variants=("scratch",), image_size=64, epochs=1, log_every=0, device="cpu")
    run_probe_evaluation(cfg)
    figures = probe_condition_plots(cfg)
    assert list(figures) == ["foliated", "defoliated"]
    for condition, paths in figures.items():
        assert [p.name for p in paths] == [f"probe_metrics_{condition}.png", f"confusion_scratch_{condition}.png",
                                           f"pca2d_scratch_{condition}.png", f"pca2d_bolls_scratch_{condition}.png"]
        assert (cfg.output_dir / "plots" / f"pca3d_bolls_scratch_{condition}.html").exists()


def test_heads_are_reused_and_finetuned_backbones_compared_side_by_side(tmp_path, monkeypatch, capsys):
    from lejepa_cotton import core_evaluation, probe_comparison_3d, probe_comparison_plots

    datasets = {c: make_plot_status_dataset(tmp_path / c, c, seed=i) for i, c in enumerate(("foliated", "defoliated"))}
    stock = save_detector(tmp_path / "yolov8n.pt", classes=80)
    detector = save_detector(tmp_path / "best.pt")

    def make(**changes):
        options = dict(output_dir=tmp_path / "out", datasets=datasets, variants=("coco",), image_size=64, epochs=2,
                       coco_epochs=2, log_every=0, device="cpu", finetuned_weights={"coco": detector},
                       weights=WeightSources(tmp_path / "none.pth", coco_weights=str(stock)))
        return ProbeEvalConfig(**{**options, **changes})

    trained = []
    original = core_evaluation.train_linear_probe
    monkeypatch.setattr(core_evaluation, "train_linear_probe", lambda *a: trained.append(a[-1]) or original(*a))
    first = run_probe_evaluation(make())
    assert trained == ["coco", "coco_finetuned"] == list(first["variant"])
    second = run_probe_evaluation(make())
    assert len(trained) == 2 and first.equals(second)          # loaded, same scores
    save_detector(detector)                                    # a different fine-tuned model
    run_probe_evaluation(make())
    assert trained[2:] == ["coco_finetuned"]
    run_probe_evaluation(make(lr=0.001))
    assert len(trained) == 5
    assert [p.name for p in probe_comparison_plots(make())] == [
        "compare_metrics.png", "compare_confusion_coco.png", "compare_pca2d_coco.png", "compare_pca2d_bolls_coco.png"]
    figure = probe_comparison_3d(make())["coco"]
    assert [a.text for a in figure.layout.annotations] == [
        "foliated | frozen (pretrained)", "defoliated | frozen (pretrained)",
        "foliated | fine-tuned", "defoliated | fine-tuned"]
    assert make(finetuned_weights={"coco": tmp_path / "missing.pt"}).models == ("coco",)


def test_detection_is_reported_for_frozen_and_finetuned_backbones(cfg, tmp_path):
    """Real one-epoch trainings: the labels must match what happened to the backbone."""
    from dataclasses import replace

    from lejepa_cotton import detection_table

    stock = YOLO("yolov8n.yaml")
    with torch.no_grad():
        for parameter in stock.model.parameters():
            parameter.add_(torch.randn_like(parameter) * 0.01)
    stock.save(tmp_path / "stock.pt")
    cfg = replace(cfg, weights=WeightSources(tmp_path / "stock.pt", coco_weights=str(tmp_path / "stock.pt")))
    # both arms start from the same backbone here; the LeJEPA loader needs its own checkpoint format
    from lejepa_cotton import core_evaluation
    from lejepa_cotton.core_pretraining import YOLOv8MultiScaleBackbone
    patch = pytest.MonkeyPatch()
    patch.setattr(core_evaluation, "load_backbone", lambda path: YOLOv8MultiScaleBackbone(str(path)))
    patch.setattr(core_evaluation, "read_pretrain_config", lambda path: {})
    patch.setattr(core_evaluation, "check_initialisation", lambda *a: None)
    tcfg = TuningConfig(skip_tuning=True, final_epochs=1, fixed_params={
        **TuningConfig().fixed_params, "freeze_backbone_epochs": 0, "warmup_epochs": 0, "close_mosaic": 0})
    try:
        runs = retrain_best(cfg, tcfg)
        frozen, tuned = detection_table(runs, "frozen"), detection_table(runs, "fine-tuned")
        assert set(frozen["backbone"]) == {"frozen"} and len(frozen) == len(tuned) == 2
        assert all(text.startswith("0 of ") for text in frozen["backbone vs pretrained"])
        assert not any(text.startswith("0 of ") for text in tuned["backbone vs pretrained"])
        saved = find_saved_detectors(cfg, tcfg)
        assert len(saved) == 4
        with pytest.raises(ValueError, match="has a fine-tuned backbone"):
            retrain_best(cfg, tcfg, weights={**saved, "final_lejepa_init_frozen_seed0": saved["final_lejepa_init_seed0"]})
        # a frozen run saved under another name is recognised by its backbone, never a fine-tuned one
        (cfg.runs_dir / "final_lejepa_init_frozen_seed0").rename(cfg.runs_dir / "my_frozen_run")
        found = find_saved_detectors(cfg, tcfg)
        assert found["final_lejepa_init_frozen_seed0"] == run_path(cfg, "my_frozen_run")
        (cfg.runs_dir / "my_frozen_run").rename(cfg.runs_dir / "final_lejepa_init_frozen_seed0")
        report = run_final_report(cfg, runs, tcfg)
        assert "Result: FROZEN backbone" in report and "Result: FINE-TUNED backbone" in report
        assert "Frozen backbone: LeJEPA vs COCO" in report or "skipped" in report
    finally:
        patch.undo()
