"""Tests for the foliated/defoliated probe datasets and the boll-count PCA plots."""

import json

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from lejepa_cotton import (
    MultiSourcePlotStatusDataset,
    ProbeDatasetSpec,
    ProbeEvalConfig,
    WeightSources,
    prompt_classification_datasets,
    run_detection_pca,
    run_probe_evaluation,
)
from lejepa_cotton.core_evaluation import (
    DetectionEvalConfig,
    build_probe_loaders,
    load_count_annotations,
    prepare_detection_split,
    stratify_keys,
    subset_metadata,
)
from lejepa_cotton.prompts import clean_path
from lejepa_cotton.visualization import save_pca_2d_values, save_pca_3d_values

CLASSES = ("headland", "between_plots", "in_plot")


def make_plot_status_dataset(root, condition, per_class=6, counts="json", seed=0):
    """Write tiny random images plus annotations.json (and optionally YOLO label files)."""
    rng = np.random.default_rng(seed)
    root.mkdir(parents=True)
    records = []
    for c, label in enumerate(CLASSES):
        for i in range(per_class):
            name = f"{condition}_{label}_{i}.jpg"
            pixels = rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)
            Image.fromarray(pixels).save(root / name)
            record = {"file_name": name, "label": label}
            n = c * 3 + i
            if counts == "json":
                record["boll_count"] = n
            elif counts == "txt":
                (root / f"{condition}_{label}_{i}.txt").write_text("0 0.5 0.5 0.1 0.1\n" * n)
            records.append(record)
    (root / "annotations.json").write_text(json.dumps(records))
    return root


def test_clean_path_handles_quotes_and_escaped_spaces(tmp_path):
    assert clean_path(f"'{tmp_path}/my data'") == tmp_path / "my data"
    assert clean_path(f"{tmp_path}/my\\ data ") == tmp_path / "my data"
    assert clean_path("   ") is None


def test_prompt_asks_for_both_datasets_and_retries_bad_paths(tmp_path, capsys):
    foliated = make_plot_status_dataset(tmp_path / "Foliated plots", "foliated")
    defoliated = make_plot_status_dataset(tmp_path / "defoliated", "defoliated")
    answers = iter(["", str(tmp_path / "missing"), f'"{foliated}"', str(defoliated)])
    asked = []

    def fake_input(prompt):
        asked.append(prompt)
        return next(answers)

    specs = prompt_classification_datasets(input_fn=fake_input)
    assert [s.condition for s in specs] == ["foliated", "defoliated"]
    assert specs[0].image_dir == foliated and specs[1].annotation_path == defoliated / "annotations.json"
    assert sum("the FOLIATED" in p for p in asked) == 3 and sum("the DEFOLIATED" in p for p in asked) == 1


def test_prompt_skips_known_folder_and_asks_for_missing_annotation(tmp_path):
    foliated = make_plot_status_dataset(tmp_path / "f", "foliated")
    defoliated = make_plot_status_dataset(tmp_path / "d", "defoliated")
    labels = defoliated / "annotations.json"
    moved = tmp_path / "labels_elsewhere.json"
    labels.rename(moved)
    (defoliated / "a.json").write_text("{}")
    (defoliated / "b.json").write_text("{}")
    answers = iter([str(defoliated), str(moved)])
    specs = prompt_classification_datasets({"foliated": foliated}, input_fn=lambda _: next(answers))
    assert specs[0].image_dir == foliated
    assert specs[1].annotation_path == moved


def test_counts_from_json_and_label_files_and_conditions(tmp_path):
    foliated = make_plot_status_dataset(tmp_path / "f", "foliated", counts="json")
    defoliated = make_plot_status_dataset(tmp_path / "d", "defoliated", counts="txt")
    nocounts = make_plot_status_dataset(tmp_path / "n", "other", counts=None)
    assert load_count_annotations(foliated / "annotations.json")["foliated_in_plot_2.jpg"] == 8
    mapping = {name: i for i, name in enumerate(CLASSES)}
    data = MultiSourcePlotStatusDataset(
        [ProbeDatasetSpec("foliated", foliated), ProbeDatasetSpec("defoliated", defoliated),
         ProbeDatasetSpec("other", nocounts)], mapping, transform=lambda image: image)
    counts = dict(zip([p.name for p, _ in data.samples], data.boll_counts))
    assert counts["foliated_in_plot_2.jpg"] == 8
    assert counts["defoliated_between_plots_1.jpg"] == 4
    assert np.isnan(counts["other_headland_0.jpg"])
    assert data.condition_names == ["foliated", "defoliated", "other"]
    with pytest.raises(ValueError):
        MultiSourcePlotStatusDataset([ProbeDatasetSpec("a", foliated), ProbeDatasetSpec("a", defoliated)],
                                     mapping, transform=None)


def test_probe_split_is_stratified_by_condition(tmp_path):
    specs = {"foliated": make_plot_status_dataset(tmp_path / "f", "foliated", per_class=8),
             "defoliated": make_plot_status_dataset(tmp_path / "d", "defoliated", per_class=4, seed=1)}
    cfg = ProbeEvalConfig(output_dir=tmp_path / "out", weights=WeightSources(tmp_path / "none.pth"),
                          datasets=specs, image_size=64, max_train_images=None)
    train_loader, test_loader = build_probe_loaders(cfg)
    train, test = subset_metadata(train_loader), subset_metadata(test_loader)
    assert sorted(set(test["conditions"])) == ["defoliated", "foliated"]
    assert (test["conditions"] == "defoliated").sum() == 6 and (train["conditions"] == "foliated").sum() == 12
    assert not set(train["paths"]) & set(test["paths"])
    # Falls back to class-only stratification when a class x condition cell is too small.
    assert list(stratify_keys(np.array([0, 0, 1, 1]), np.array(["a", "b", "a", "a"]))) == [0, 0, 1, 1]


def test_probe_config_needs_a_dataset(tmp_path):
    with pytest.raises(ValueError):
        ProbeEvalConfig(output_dir=tmp_path, weights=WeightSources(tmp_path / "x.pth"))
    cfg = ProbeEvalConfig(tmp_path / "images", tmp_path / "out", WeightSources(tmp_path / "x.pth"))
    assert [s.condition for s in cfg.sources] == ["all"]


def test_value_pca_plots_handle_unknown_counts(tmp_path):
    features = np.random.default_rng(0).normal(size=(30, 8))
    counts = np.arange(30, dtype=float)
    counts[:5] = np.nan
    assert save_pca_2d_values(features, counts, "t", tmp_path / "a.png").stat().st_size > 0
    html = save_pca_3d_values(features, counts, "t", tmp_path / "a.html", hover=[f"img{i}" for i in range(30)])
    assert "bolls per image" in html.read_text()


def test_probe_evaluation_with_two_conditions_writes_count_pca(tmp_path):
    specs = [ProbeDatasetSpec("foliated", make_plot_status_dataset(tmp_path / "f", "foliated")),
             ProbeDatasetSpec("defoliated", make_plot_status_dataset(tmp_path / "d", "defoliated", counts="txt"))]
    cfg = ProbeEvalConfig(output_dir=tmp_path / "out", weights=WeightSources(tmp_path / "none.pth"),
                          datasets=specs, variants=("scratch",), image_size=64, epochs=1, batch_size=8,
                          log_every=0, device="cpu", count_weights=tmp_path / "not_trained_yet.pt")
    summary = run_probe_evaluation(cfg)
    assert {"accuracy_foliated", "macro_f1_defoliated"} <= set(summary.columns)
    plots = cfg.output_dir / "plots"
    for name in ("pca2d_bolls_scratch.png", "pca3d_bolls_scratch.html", "pca2d_condition_scratch.png",
                 "confusion_scratch_defoliated.png"):
        assert (plots / name).exists(), name
    table = pd.read_csv(cfg.output_dir / "probe_test_images.csv")
    assert table["boll_count"].notna().all() and set(table["condition"]) == {"foliated", "defoliated"}


def test_detection_pca_colours_by_ground_truth_counts(tmp_path):
    from ultralytics import YOLO

    source = tmp_path / "det"
    (source / "images").mkdir(parents=True)
    (source / "labels").mkdir()
    rng = np.random.default_rng(0)
    for i in range(10):
        Image.fromarray(rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)).save(source / "images" / f"im{i}.jpg")
        (source / "labels" / f"im{i}.txt").write_text("0 0.5 0.5 0.2 0.2\n" * (i + 1))
    cfg = DetectionEvalConfig(source_dir=source, output_dir=tmp_path / "out", weights=WeightSources(tmp_path / "x"),
                              variants=("scratch",), image_size=64, val_ratio=0.4, max_train_images=None,
                              device="cpu")
    prepare_detection_split(cfg.source_dir, cfg.split_dir, cfg.class_names, cfg.val_ratio, None, cfg.seed)
    best = cfg.runs_dir / "scratch" / "weights" / "best.pt"
    best.parent.mkdir(parents=True)
    YOLO("yolov8n.yaml").save(str(best))
    written = run_detection_pca(cfg, batch_size=4)
    assert set(written) == {"scratch_pretrained", "scratch_finetuned"}
    for png, html in written.values():
        assert png.exists() and html.exists()
