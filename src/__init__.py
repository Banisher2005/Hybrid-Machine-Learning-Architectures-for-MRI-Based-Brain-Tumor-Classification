"""Modular pipeline package for MRI-based brain tumor classification (BR35H & SARTAJ).

Uses lazy attribute resolution so importing lightweight submodules (e.g., ``src.data``
or ``src.evaluation``) does not eagerly load TensorFlow until deep learning symbols
are requested.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any, Dict, Tuple

_EXPORTS: Dict[str, Tuple[str, str]] = {
    # src.data
    "DatasetAudit": ("src.data", "DatasetAudit"),
    "DatasetSplit": ("src.data", "DatasetSplit"),
    "ExternalDataset": ("src.data", "ExternalDataset"),
    "compute_file_md5": ("src.data", "compute_file_md5"),
    "compute_dhash64": ("src.data", "compute_dhash64"),
    "compute_canonical_dhash64": ("src.data", "compute_canonical_dhash64"),
    "hamming_distance64": ("src.data", "hamming_distance64"),
    "cluster_duplicate_groups": ("src.data", "cluster_duplicate_groups"),
    "discover_dataset_dir": ("src.data", "discover_dataset_dir"),
    "discover_external_sartaj_dir": ("src.data", "discover_external_sartaj_dir"),
    "load_dataset": ("src.data", "load_dataset"),
    "load_external_sartaj": ("src.data", "load_external_sartaj"),
    # src.models
    "BackbonePreprocess": ("src.models", "BackbonePreprocess"),
    "TrainedDLModel": ("src.models", "TrainedDLModel"),
    "build_mri_augmentation": ("src.models", "build_mri_augmentation"),
    "build_custom_cnn": ("src.models", "build_custom_cnn"),
    "build_vgg16": ("src.models", "build_vgg16"),
    "build_resnet50": ("src.models", "build_resnet50"),
    "build_mobilenet_v2": ("src.models", "build_mobilenet_v2"),
    "build_efficientnet_b0": ("src.models", "build_efficientnet_b0"),
    "unfreeze_backbone_except_bn": ("src.models", "unfreeze_backbone_except_bn"),
    "train_custom_cnn": ("src.models", "train_custom_cnn"),
    "train_transfer_model_two_phase": ("src.models", "train_transfer_model_two_phase"),
    "train_vgg16_two_phase": ("src.models", "train_vgg16_two_phase"),
    "train_resnet50_two_phase": ("src.models", "train_resnet50_two_phase"),
    "train_mobilenetv2_two_phase": ("src.models", "train_mobilenetv2_two_phase"),
    "train_efficientnet_two_phase": ("src.models", "train_efficientnet_two_phase"),
    # src.hybrid
    "TrainedHybridModel": ("src.hybrid", "TrainedHybridModel"),
    "HybridPipelineResult": ("src.hybrid", "HybridPipelineResult"),
    "CVSummary": ("src.hybrid", "CVSummary"),
    "External4ClassResult": ("src.hybrid", "External4ClassResult"),
    "build_feature_extractor": ("src.hybrid", "build_feature_extractor"),
    "extract_deep_features": ("src.hybrid", "extract_deep_features"),
    "scale_features": ("src.hybrid", "scale_features"),
    "predict_hybrid_on_images": ("src.hybrid", "predict_hybrid_on_images"),
    "train_random_forest": ("src.hybrid", "train_random_forest"),
    "train_svm": ("src.hybrid", "train_svm"),
    "run_hybrid_pipeline": ("src.hybrid", "run_hybrid_pipeline"),
    "run_hybrid_cross_validation": ("src.hybrid", "run_hybrid_cross_validation"),
    "evaluate_external_4class_transfer": ("src.hybrid", "evaluate_external_4class_transfer"),
    # src.evaluation
    "ModelEvaluation": ("src.evaluation", "ModelEvaluation"),
    "EfficiencyProfile": ("src.evaluation", "EfficiencyProfile"),
    "McNemarResult": ("src.evaluation", "McNemarResult"),
    "profile_dl_model": ("src.evaluation", "profile_dl_model"),
    "profile_hybrid_model": ("src.evaluation", "profile_hybrid_model"),
    "compute_mcnemar_exact": ("src.evaluation", "compute_mcnemar_exact"),
    "compute_mcnemar_matrix": ("src.evaluation", "compute_mcnemar_matrix"),
    "compute_bootstrap_ci": ("src.evaluation", "compute_bootstrap_ci"),
    "evaluate_model": ("src.evaluation", "evaluate_model"),
    "plot_sample_mri_grid": ("src.evaluation", "plot_sample_mri_grid"),
    "plot_confusion_matrix": ("src.evaluation", "plot_confusion_matrix"),
    "plot_roc_curve": ("src.evaluation", "plot_roc_curve"),
    "plot_combined_roc_curves": ("src.evaluation", "plot_combined_roc_curves"),
    "plot_accuracy_vs_time": ("src.evaluation", "plot_accuracy_vs_time"),
    "plot_training_history": ("src.evaluation", "plot_training_history"),
    "plot_efficiency_pareto": ("src.evaluation", "plot_efficiency_pareto"),
    "plot_cv_comparison": ("src.evaluation", "plot_cv_comparison"),
    "generate_all_figures": ("src.evaluation", "generate_all_figures"),
    "save_metrics_summary": ("src.evaluation", "save_metrics_summary"),
    "save_review_artifacts": ("src.evaluation", "save_review_artifacts"),
}

__all__ = list(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        module_name, attr_name = _EXPORTS[name]
        module = import_module(module_name)
        return getattr(module, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
