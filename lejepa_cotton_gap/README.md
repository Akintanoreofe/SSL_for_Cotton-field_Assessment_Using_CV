# lejepa-cotton

**LeJEPA** self-supervised pretraining for cotton-boll detection with **YOLOv8n**. The current default uses learnable GeM pooling and pretrains the PAN-FPN neck with a P3-only loss; GAP/backbone-only pretraining remains available for reproducing the legacy pipeline.

For a short repository overview and quick start, see the [root README](../README.md).

## Repository layout

```
lejepa_cotton_gap/
├── setup.py
├── README.md
├── run_pipeline.py                  # script: configs + calls only
├── notebooks/
│   └── run_gap_lejepa_pipeline.ipynb  # notebook: configs + calls only
└── lejepa_cotton/
    ├── __init__.py
    ├── core_pretraining.py          # data, encoder, loss, training, checkpoints
    ├── core_evaluation.py           # detection fine-tuning + linear probe
    ├── visualization.py             # every plot
    ├── pipeline.py                  # runners that wire the three modules together
    └── prompts.py                   # finds saved detectors, asks for missing paths
```

Each module has one job, and shared helpers are defined once and imported. For example, `load_rgb`, `list_images` and `build_eval_transform` live in `core_pretraining`. `read_yolo_labels` and `extract_embeddings` live in `core_evaluation`. No core module contains a hard-coded directory: paths only enter through the config dataclasses, which are filled in by the notebook or `run_pipeline.py`.

## Installation

**From GitHub (works in a VS Code "GitHub remote repository" workspace):**

```bash
python -m pip install "git+https://github.com/Akintanoreofe/SSL_for_Cotton-field_Assessment_Using_CV.git#subdirectory=lejepa_cotton_gap"
```

Restart the Jupyter kernel after installing or updating the package.

**From a local clone (recommended while developing):**

```bash
git clone https://github.com/Akintanoreofe/SSL_for_Cotton-field_Assessment_Using_CV.git
cd SSL_for_Cotton-field_Assessment_Using_CV/lejepa_cotton_gap
python -m pip install -e .
```

Python ≥ 3.9, PyTorch ≥ 2.0, torchvision ≥ 0.16, Ultralytics ≥ 8.1.

**Paths:** use absolute paths in the notebook. A Jupyter kernel launched from a virtual workspace starts in `/`, which is read-only on macOS.

## Method

**Data.** Files are named `clip<n>_cam<k>_frame<m>.jpg`. `discover_camera_groups` groups images that share the same `clip` and `frame` and keeps only frames seen by *all* requested cameras. The default cameras are `(1, 2, 4)`, which are the 2nd, 3rd and 5th physical cameras. One training sample is one synchronised frame, and its views are the camera images, each augmented independently. `views_per_camera > 1` adds extra augmentations per camera.

**Encoder.** The model is randomly initialised from `yolov8n.yaml`. `pretrain_neck=True` manually executes the YOLO graph through the neck and captures the Detect module's P3/P4/P5 inputs; `False` captures the legacy backbone stages. Each selected scale has a separate projector. Pooling can use GAP or GeM (`p` fixed at 3 by default; `learnable_p=True` learns it, clamped to [1, 6]); GeM clamps activations to `1e-6` before exponentiation.

**Objective** (weighted sum across enabled scales):

- *Intra-image prediction loss* (default): each view is regressed toward the mean embedding of the same source image's global views. Optional `prediction_pairing="cross_camera"` retains the previous synchronized-camera objective.
- *SIGReg*: a sliced Epps–Pulley test pushes the global embedding distribution toward an isotropic Gaussian, which prevents collapse. The standard LeJEPA objective is used by default; local SIGReg is disabled.
- *Optional local path* (`use_local_sigreg=True`): a 1×1-conv projector on P3 gives per-location tokens; SIGReg is applied to `tokens_per_batch` (4096) randomly sampled tokens, weighted by `local_sigreg_weight`. No prediction loss is applied to tokens.
- By default, `loss = Σ_s scale_weight_s · ((1 − λ)·prediction_s + λ·SIGReg_s)`, with the single weight `SIGREG_LAMBDA = 0.05` (defined once in `core_pretraining`; no sweep). The optional local SIGReg term is added only when `use_local_sigreg=True`.
- Per-step prediction / SIGReg / total losses are written to `step_losses.csv`; `log_every_n_steps` also prints them. Zero-weight scales are skipped entirely; SIGReg is evaluated over the full set of view embeddings at every active scale.

**Pretraining augmentation.** The intra-image path samples two global crops (`global_scale=(0.4, 1.0)`) and applies independent flips and optional rotations. Rotation uses bilinear interpolation and reflect padding (default maximum ±15°, probability 0.5). `local_scale=(0.05, 0.25)` is exposed for crop configuration. No pixel-based salience heuristic or hand-crafted spatial prior is used.

**How the losses are computed.** At each active feature scale, the projector produces embeddings with shape `(batch, views, projection_dim)`. The data loader returns a source-image group id for every view, and the prediction loss asserts groups are not mixed. Intra-image targets are the mean embeddings of an image's global views; the optional cross-camera objective uses the mean from other cameras in the same synchronized frame.

SIGReg projects the batch onto random unit directions, compares the empirical characteristic function with a standard normal, and integrates the squared discrepancy over a fixed range. The reported component losses are detached from autograd; the combined training loss remains differentiable. By default, training shows a per-batch progress bar for each epoch and prints epoch-averaged losses and learned GeM exponents once per epoch (`verbose=True`). Set `verbose=False` to disable progress output. Per-step GeM logging and activation grids are disabled (`log_every_n_steps=0`, `debug_every_n_steps=0`); set either interval to a positive value to opt into that diagnostic. Optional PCA snapshots can be enabled by passing selected zero-based epoch indices as `pca_epochs` to `run_pretraining`; none are generated by default.

**Export.** `transfer="backbone"` exports layers 0–9; `transfer="backbone+neck"` exports layers 0–21. The Detect head remains random. Export reports matched, missing and unexpected keys and writes a real Ultralytics `.pt` checkpoint so fine-tuning does not discard the pretraining weights.

## Evaluation variants

| variant | backbone | neck + head |
|---|---|---|
| `lejepa` | configured LeJEPA transfer (`backbone` by default) | random Detect head; neck random for backbone-only transfer |
| `coco` | COCO `yolov8n.pt` | COCO |
| `coco_backbone` | COCO | random (like-for-like control for `lejepa`) |
| `scratch` | random (`yolov8n.yaml`) | random |

The default comparison is `("lejepa", "coco")`. In detection, `coco` also brings a pretrained neck and head, so add `coco_backbone` when you want a comparison that isolates the backbone.

1. **Detection fine-tuning** (`run_detection_evaluation`). The pipeline builds one reproducible train/val split, fine-tunes every variant with identical hyper-parameters, and reports precision, recall, AP50, AP50-95 and AP75. Validation uses Ultralytics' default low confidence threshold so that AP is computed over the whole precision–recall curve. The `conf` setting only affects the drawn overlays.
2. **Linear probe** (`run_probe_evaluation`). The backbone is frozen, and its BatchNorm layers are kept in eval mode. A linear layer is trained on the concatenated P3/P4/P5 GAP vectors using a stratified split, and the pipeline reports accuracy, macro-F1 and a confusion matrix. Model selection uses the lowest test loss, which mirrors the original protocol. Use a separate validation split if you need an unbiased estimate.

   The probe takes two datasets, **foliated** and **defoliated** plots (`ProbeEvalConfig(datasets=...)`). They are pooled, split with stratification by class and condition, and scored overall and per condition (`accuracy_<condition>`, `macro_f1_<condition>` in `probe_summary.csv`, plus `probe_metrics_<condition>.png` and `confusion_<variant>_<condition>.png`). Each dataset also gets its own PCA, fitted on that dataset only: `pca2d_<variant>_<condition>.png` (plot status) and `pca2d_bolls_<variant>_<condition>.png` (boll count), with 3-D HTML versions. `probe_condition_plots(cfg)` lists these figures per dataset. Side-by-side versions (one column per dataset) are written as `compare_*.png` and `compare_pca3d_<variant>.html`; `probe_comparison_plots(cfg)` lists the PNGs and `probe_comparison_3d(cfg)` returns the interactive 3-D figures for a notebook. `prompt_classification_datasets()` asks for both folders when the notebook or `run_pipeline.py` starts; set `FOLIATED_DIR` / `DEFOLIATED_DIR` to skip the prompt. A single `image_dir` still works.
   Pass `finetuned_weights={"lejepa": ".../best.pt", "coco": ".../best.pt"}` to also probe the backbones of the fine-tuned detectors (`lejepa_finetuned`, `coco_finetuned`) next to the frozen pretrained ones. Linear heads are saved in `<output_dir>/heads/` and reused while the backbone, images and settings are unchanged; set `reuse_heads=False` to retrain them.
3. **PCA coloured by boll count.** Both tasks write a 2-D PCA (`pca2d_bolls_*.png`) and an interactive 3-D PCA (`pca3d_bolls_*.html`) of the backbone GAP features, coloured by the number of bolls in each image (images without a count appear in grey).
   - *Detection* (`run_detection_pca`, also run at the end of `run_detection_evaluation`): uses the held-out test split (or validation), counts = labelled boxes. It plots each variant's backbone before fine-tuning and each fine-tuned detector in `runs/` after fine-tuning.
   - *Classification*: uses the probe test images. Counts come from a count field in the annotations (`boll_count`, `num_bolls`, `n_bolls`, `bolls` or `count`), else from a YOLO label `.txt` with the image's name, else from the fine-tuned detector given as `count_weights` (in `run_all` the fine-tuned LeJEPA detector is used by default). The counts used are saved in `probe_test_images.csv`. The probe also writes `pca*_condition_*` plots coloured by foliated/defoliated.

## Usage

**Notebook.** Open `notebooks/run_gap_lejepa_pipeline.ipynb`, edit the *Paths* cell, and run the cells top to bottom.

**Script.** Edit the paths at the top of `run_pipeline.py`, then run:

```bash
python run_pipeline.py
```

**Python API:**

```python
from lejepa_cotton import PretrainConfig, WeightSources, DetectionEvalConfig, run_pretraining, run_detection_evaluation

pre = PretrainConfig(image_root="path/to/mars_multi_camera_boll", output_dir="outputs/pretraining", max_samples=16_667)
ckpt, history = run_pretraining(pre)

det = DetectionEvalConfig(source_dir="path/to/image_dataset", output_dir="outputs/detection",
                          weights=WeightSources(lejepa_checkpoint=ckpt), variants=("lejepa", "coco"))
summary = run_detection_evaluation(det)
```

Ultralytics downloads the default `yolov8n.pt` COCO checkpoint when needed. If that download is unavailable, download the checkpoint separately and pass its local path with `WeightSources(lejepa_checkpoint=ckpt, coco_weights="path/to/yolov8n.pt")`. The notebook exposes the same setting as `COCO_WEIGHTS`.

## Pretraining configuration examples

The dataclasses below expose the same options used in the notebook. The first example reproduces the legacy GAP/backbone/cross-camera behavior; the second is the GeM + neck + P3 default.

```python
from lejepa_cotton import GeMConfig, PretrainConfig, RotationConfig

# Legacy GAP, backbone-only, no rotation.
legacy = PretrainConfig(
    image_root="path/to/images", output_dir="outputs/legacy",
    pooling="gap", pretrain_neck=False,
    scale_weights={"p3": 1 / 3, "p4": 1 / 3, "p5": 1 / 3},
    prediction_pairing="cross_camera", rotation=RotationConfig(enabled=False),
    transfer="backbone",
)

# New default: fixed-p GeM, neck attached, P3-only loss.
modern = PretrainConfig(
    image_root="path/to/images", output_dir="outputs/gem_neck",
    pooling="gem", gem=GeMConfig(p_init=3.0, p_min=1.0, p_max=6.0, learnable_p=False),
    pretrain_neck=True, scale_weights={"p3": 1.0, "p4": 0.0, "p5": 0.0},
    transfer="backbone", prediction_pairing="intra_image",
    rotation=RotationConfig(enabled=True, max_deg=15, p=0.5),
    global_scale=(0.4, 1.0), local_scale=(0.05, 0.25),
)
```

Set `transfer="backbone+neck"` to export the pretrained PAN-FPN layers as well. `DetectionEvalConfig` provides `freeze_backbone_epochs` (default 0) and `backbone_lr_mult` (default 1.0); these settings are applied to every compared initialization. Fine-tuning defaults use five warmup epochs, cosine LR decay, 50-epoch early-stopping patience, and disable training plots. The notebook uses `image_size=512` for both pretraining and detection (batch size 8 for detection); if you change the image size, pretrain a checkpoint at that same size. Detection metrics include AP50, AP50-95 and AP75.

For video inference from a fine-tuned detector:

```bash
python -m lejepa_cotton.predict_video --weights outputs/detection/runs/lejepa/weights/best.pt \
  --video path/to/cotton_field.mp4 --out-dir outputs/video
```

## Pretraining options and Optuna tuning

`PretrainConfig` options: `epochs=100`, `image_size=640` (multiple of 32, shared with detection), `pooling="gem"` or `"gap"`, `prediction_pairing="intra_image"` (default) or `"cross_camera"`, `use_local_sigreg=False` (default; enables the optional local SIGReg path when set to `True`), `local_sigreg_weight`, `tokens_per_batch`, `pool_cameras=(1, 2, 5, 6)`. The legacy `pred_loss_mode` argument remains a compatibility alias.

```python
from lejepa_cotton import (PretrainConfig, DetectionEvalConfig, WeightSources, TuningConfig,
                           run_pretraining, run_tuning, retrain_best, print_best_params,
                           plot_optimization_history, summary_table, run_final_report)

pre = PretrainConfig(image_root="path/to/mars_multi_camera_boll", output_dir="outputs/pretraining")
run_pretraining(pre)

det = DetectionEvalConfig(source_dir="path/to/image_dataset", output_dir="outputs/detection",
                          weights=WeightSources(lejepa_checkpoint=pre.checkpoint_path,
                                                coco_weights="yolov8n.pt"),
                          val_ratio=0.2, test_ratio=0.2)
tcfg = TuningConfig()                      # 100 pruned trials x 10 epochs, LeJEPA backbone only
studies = run_tuning(det, tcfg)            # TPE + percentile pruner, val mAP50-95; resumable (SQLite)
print_best_params(studies); plot_optimization_history(studies)   # best params also in optuna/best_params_lejepa.json
runs = retrain_best(det, tcfg, studies)    # LeJEPA and COCO backbones, 30 epochs, best LeJEPA params
print(summary_table(runs[runs["split"] == "eval"]))   # evaluation (test) split = primary benchmark
run_final_report(det, runs, tcfg)          # overlap/occlusion comparison + train-vs-eval diagnostics
```

**Frozen and fine-tuned backbones.** Detection is reported for both states (`TuningConfig.backbones`). *Frozen* keeps the pretrained backbone, including its BatchNorm statistics, and trains only the neck and head (`final_<arm>_frozen_seed<k>`); *fine-tuned* trains everything (`final_<arm>_seed<k>`). Each detector's backbone is compared with the pretrained one before scoring, and a model labelled frozen whose backbone changed is rejected. `detection_table(runs, "frozen")` and `detection_table(runs, "fine-tuned")` give the results.

**Half-precision checkpoints.** Ultralytics saves checkpoints in half precision, which clips values above 65504; LeJEPA BatchNorm variances can exceed this. The backbone check ignores clipping, a frozen backbone is restored exactly from the pretrained weights (`best_exact_backbone.pt`, the original file is kept), and new trainings write affected checkpoints in full precision. The lost values of a fine-tuned model saved earlier cannot be recovered; it is scored as saved and a note is printed.

**Evaluating saved models without training.** `prompt_saved_detectors` looks for finished detectors in `detection/runs/` (the names above; otherwise `lejepa` / `coco_backbone` for fine-tuned models, and any run with an unchanged backbone for frozen ones) and asks for the path of any it cannot find; type `train` to train that one instead. `retrain_best(..., weights=saved)` scores the saved models as they are and never retrains or deletes them. With `prompt_saved_detectors(..., train_missing=True)` missing models are trained without asking. An existing `split_dataset/` is kept so the test images stay the ones held out during training.

```python
from lejepa_cotton import prompt_saved_detectors
saved = prompt_saved_detectors(det, tcfg)          # or pass {"lejepa_init": "path/best.pt", "lejepa_init_frozen": None, ...}
runs = retrain_best(det, tcfg, weights=saved)      # no tuning or training when all models are saved
```

Only the LeJEPA-init arm is tuned (search space: lr0, lrf, weight_decay, optimizer, warmup_epochs, backbone freeze epochs, backbone LR multiplier, mosaic, close_mosaic, mixup). Studies are stored in `detection/optuna/studies.db` and the best configuration in `detection/optuna/best_params_lejepa.json`; the test split is only read by `retrain_best`. The final 30-epoch training of both backbones uses that configuration, so the comparison differs only in the pretrained backbone. The evaluation (test) split is the primary benchmark; the training split is scored only for diagnostics (precision, recall, F1, mAP50, mAP50-95).

`run_final_report` writes to `detection/analysis/`: `overlap_comparison.md` (metrics on evaluation images with overlapping or heavily occluded boxes, recall on occluded boxes, per-image wins, `overlap_examples.png` with predictions and per-image metrics, and a summary of where LeJEPA helps or not), `training_diagnostics.md` (train vs evaluation metrics, loss curves, annotation statistics and a rule-based underfitting/overfitting/data/annotation/optimisation reading) and the combined `final_report.md`. Overlap is defined by `OverlapConfig` (IoU >= 0.3 between boxes, or a box >= 50% covered). `run_detection_evaluation` still fine-tunes the variants with default settings and writes `eval/boxes_<variant>.csv`. The notebook `notebooks/run_gap_lejepa_pipeline.ipynb` runs this whole flow.

## Outputs

```
outputs/
├── pretraining/
│   ├── gap_lejepa_yolov8n.pth         # encoder weights + rebuild args + config
│   ├── loss_history.csv
│   └── plots/{loss_curves.png, pca_3d/pca_epoch_XXX.html}   # PCA coloured by camera
├── detection/
│   ├── split_dataset/  init_weights/  runs/<variant>/
│   ├── detection_summary.csv
│   ├── overlays/<variant>/            # green = GT, red = prediction
│   └── plots/{detection_metrics.png, detection_curves.png,
│              pca_bolls/{pca2d_bolls_<run>.png, pca3d_bolls_<run>.html}}
└── plot_status_probe/
    ├── probe_summary.csv, probe_history_<variant>.csv, probe_test_images.csv
    └── plots/{probe_metrics.png, probe_loss_curves.png, confusion_*.png, pca2d_*.png, pca3d_*.html,
               pca2d_bolls_*.png, pca3d_bolls_*.html, pca2d_condition_*.png, pca3d_condition_*.html,
               *_<variant>_<condition>.{png,html}, probe_metrics_<condition>.png}   # one set per dataset
```

## Data expectations

- **Pretraining:** a folder (searched recursively) of multi-camera JPEGs named `clip<n>_cam<k>_frame<m>.jpg`. Images with the same `clip` and `frame` are assumed to be synchronised. Change `filename_pattern` if your naming differs; it must keep the named groups `clip`, `cam` and `frame`.
- **Detection:** YOLO text labels (`class xc yc w h`). Any of these layouts works, searched recursively:
  - a folder of sub-datasets, each with `images/` and `labels/` (e.g. `014/images`, `014/labels`, `ssl_active_1/...`);
  - a single `images/` + `labels/` pair;
  - labels next to their images.

  Images without boxes are skipped. Byte-identical images that appear in several sub-datasets are kept once. Split files are renamed `<subfolder>__<name>` so equal file names from different sub-datasets never overwrite each other. Stray list files (`014.txt`) and `.yaml` files in the root are ignored. Set `split_by="folder"` to keep each sub-dataset wholly in train or validation. Keep `output_dir` outside the dataset folder.
- **Plot status:** two folders, one with foliated and one with defoliated plots, each holding images and a JSON annotation file. Each folder's annotation file is found automatically (`annotations.json` if present, otherwise the only `.json`). Accepted shapes: `{"img.jpg": "in_plot"}`, `{"img.jpg": {"label": "in_plot"}}`, or a list of `{"file_name": ..., "label": ...}` records. Labels are matched case-insensitively, with spaces or hyphens treated as underscores. To supply boll counts for the PCA, add a `boll_count` field to each record or put YOLO label files with the same names in the folder.

Run `find_labeled_pairs(DETECTION_DATA)` and `PlotStatusDataset(FOLIATED_DIR, None, label_mapping, transform=None)` (and the same for `DEFOLIATED_DIR`) to check both datasets in seconds before training.