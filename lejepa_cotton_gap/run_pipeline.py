"""Run LeJEPA pretraining, evaluation and visualization.

Edit the paths below, then run ``python run_pipeline.py``. This script only
builds configurations and calls package functions; all logic lives in
``lejepa_cotton``.
"""

from pathlib import Path

from lejepa_cotton import (
    DetectionEvalConfig, PretrainConfig, ProbeEvalConfig, WeightSources, prompt_classification_datasets, run_all,
)

# ---- Paths (the only place directories are defined) ------------------------
MULTI_CAMERA_ROOT = Path("/Users/akintanoreofeoluwa/Downloads/LeJEPA _pretrainining_multi_camera_boll/mars_multi_camera_boll")
DETECTION_DATA = Path("image_dataset")
# Plot-status datasets: None = ask for the folder when the script starts.
FOLIATED_DIR = None
DEFOLIATED_DIR = None
OUTPUT_ROOT = Path("outputs")

if __name__ == "__main__":
    pretrain_cfg = PretrainConfig(
        image_root=MULTI_CAMERA_ROOT,
        output_dir=OUTPUT_ROOT / "pretraining",
        cameras=(1, 2, 4),          # 2nd, 3rd and 5th physical cameras (0-indexed)
        max_samples=16_667,         # synchronised triplets -> ~50k images
        image_size=640,
        batch_size=16,
        epochs=100,
    )
    weights = WeightSources(lejepa_checkpoint=pretrain_cfg.checkpoint_path)

    detection_cfg = DetectionEvalConfig(
        source_dir=DETECTION_DATA,
        output_dir=OUTPUT_ROOT / "detection",
        weights=weights,
        variants=("lejepa", "coco"),
        image_size=640,
        epochs=40,
        device="cpu",
    )
    probe_cfg = ProbeEvalConfig(
        datasets=prompt_classification_datasets({"foliated": FOLIATED_DIR, "defoliated": DEFOLIATED_DIR}),
        output_dir=OUTPUT_ROOT / "plot_status_probe",
        weights=weights,
        variants=("lejepa", "coco"),
    )

    results = run_all(pretrain_cfg, detection_cfg, probe_cfg)
    print(results["detection"].to_string(index=False))
    print(results["probe"].to_string(index=False))
