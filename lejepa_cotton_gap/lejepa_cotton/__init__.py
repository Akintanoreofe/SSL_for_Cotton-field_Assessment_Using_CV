"""lejepa_cotton: GAP LeJEPA pretraining of YOLOv8 for cotton imagery.

Modules
-------
core_pretraining
    Multi-camera data, empty-weight YOLOv8 GAP encoder, SIGReg, both
    prediction losses (cross-camera and intra-image), single-weight SIGReg,
    training loop, checkpoint I/O and export to Ultralytics.
core_evaluation
    Detection fine-tuning and frozen-backbone linear probing that compare the
    LeJEPA backbone against COCO weights.
visualization
    Loss curves, PCA embeddings, confusion matrices, metric bars and
    detection overlays.
pipeline
    Runners that combine the three modules end to end.
prompts
    Interactive prompts for the foliated and defoliated plot-status datasets
    and for saved YOLO detectors.
"""

from .core_evaluation import (
    VARIANTS,
    DetectionEvalConfig,
    LinearProbe,
    MultiSourcePlotStatusDataset,
    ProbeDatasetSpec,
    ProbeEvalConfig,
    WeightSources,
    build_backbone_for_variant,
    classification_summary,
    PlotStatusDataset,
    extract_embeddings,
    find_labeled_pairs,
    prepare_detection_split,
    verify_backbone_transfer,
)
from .core_pretraining import (
    GeM,
    GeMConfig,
    PretrainConfig,
    RandomRotationReflect,
    RotationConfig,
    SIGReg,
    YOLOv8GAPEncoder,
    YOLOv8MultiScaleBackbone,
    build_geometric_views,
    assert_image_groups,
    cross_camera_prediction_loss,
    discover_camera_groups,
    intra_image_prediction_loss,
    global_average_pool,
    lejepa_loss,
    export_backbone_to_yolo,
    load_backbone,
    load_encoder,
    pretrain,
    save_encoder,
    select_device,
)
from .analysis import OverlapConfig, overlap_comparison, run_final_report, training_diagnostics
from .pipeline import (
    run_all,
    run_detection_evaluation,
    run_detection_pca,
    run_pretraining,
    run_probe_evaluation,
    run_probe_roc,
    probe_comparison_3d,
    probe_comparison_plots,
    probe_condition_plots,
)
from .predict_video import predict_video
from .prompts import prompt_classification_datasets, prompt_saved_detectors
from .tuning import (
    RECOMMENDED_PARAMS,
    TuningConfig,
    best_params_path,
    detection_table,
    final_run_names,
    find_saved_detectors,
    plot_optimization_history,
    print_best_params,
    retrain_best,
    run_tuning,
    scored_weights,
    summary_table,
)

__version__ = "0.1.0"

__all__ = [
    "OverlapConfig",
    "overlap_comparison",
    "run_final_report",
    "training_diagnostics",
    "VARIANTS",
    "DetectionEvalConfig",
    "GeM",
    "GeMConfig",
    "LinearProbe",
    "PretrainConfig",
    "MultiSourcePlotStatusDataset",
    "ProbeDatasetSpec",
    "ProbeEvalConfig",
    "prompt_classification_datasets",
    "prompt_saved_detectors",
    "probe_comparison_3d",
    "probe_comparison_plots",
    "probe_condition_plots",
    "best_params_path",
    "detection_table",
    "final_run_names",
    "find_saved_detectors",
    "scored_weights",
    "run_detection_pca",
    "RandomRotationReflect",
    "RotationConfig",
    "SIGReg",
    "WeightSources",
    "YOLOv8GAPEncoder",
    "YOLOv8MultiScaleBackbone",
    "build_backbone_for_variant",
    "classification_summary",
    "build_geometric_views",
    "assert_image_groups",
    "cross_camera_prediction_loss",
    "intra_image_prediction_loss",
    "global_average_pool",
    "lejepa_loss",
    "RECOMMENDED_PARAMS",
    "TuningConfig",
    "plot_optimization_history",
    "print_best_params",
    "retrain_best",
    "run_tuning",
    "summary_table",
    "discover_camera_groups",
    "export_backbone_to_yolo",
    "PlotStatusDataset",
    "extract_embeddings",
    "find_labeled_pairs",
    "load_backbone",
    "load_encoder",
    "prepare_detection_split",
    "pretrain",
    "run_all",
    "run_detection_evaluation",
    "run_pretraining",
    "run_probe_evaluation",
    "run_probe_roc",
    "save_encoder",
    "select_device",
    "verify_backbone_transfer",
    "predict_video",
    "__version__",
]