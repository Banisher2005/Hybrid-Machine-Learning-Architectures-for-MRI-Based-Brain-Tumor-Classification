"""Modular pipeline package for MRI-based brain tumor classification (BR35H — Iteration 2).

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
    "discover_dataset_dir": ("src.data", "discover_dataset_dir"),
    "pad_to_square_and_resize": ("src.data", "pad_to_square_and_resize"),
    "compute_dhash_bytes": ("src.data", "compute_dhash_bytes"),
    "compute_phash_bytes": ("src.data", "compute_phash_bytes"),
    "compute_zscored_thumbnail": ("src.data", "compute_zscored_thumbnail"),
    "compute_duplicate_groups": ("src.data", "compute_duplicate_groups"),
    "create_inner_val_split": ("src.data", "create_inner_val_split"),
    "load_dataset": ("src.data", "load_dataset"),
    # src.models
    "TrainedDLModel": ("src.models", "TrainedDLModel"),
    "configure_mixed_precision": ("src.models", "configure_mixed_precision"),
    "build_augmentation_block": ("src.models", "build_augmentation_block"),
    "build_custom_cnn": ("src.models", "build_custom_cnn"),
    "build_efficientnet_b0": ("src.models", "build_efficientnet_b0"),
    "build_densenet121": ("src.models", "build_densenet121"),
    "unfreeze_backbone_except_bn": ("src.models", "unfreeze_backbone_except_bn"),
    "train_custom_cnn": ("src.models", "train_custom_cnn"),
    "train_efficientnet_two_phase": ("src.models", "train_efficientnet_two_phase"),
    "train_densenet_two_phase": ("src.models", "train_densenet_two_phase"),
    # src.hybrid
    "TrainedHybridModel": ("src.hybrid", "TrainedHybridModel"),
    "CalibratedSoftVotingEnsemble": ("src.hybrid", "CalibratedSoftVotingEnsemble"),
    "HybridPipelineResult": ("src.hybrid", "HybridPipelineResult"),
    "build_feature_extractor": ("src.hybrid", "build_feature_extractor"),
    "extract_deep_features_tta": ("src.hybrid", "extract_deep_features_tta"),
    "extract_deep_features": ("src.hybrid", "extract_deep_features"),
    "extract_dual_backbone_features": ("src.hybrid", "extract_dual_backbone_features"),
    "build_group_cv_splits": ("src.hybrid", "build_group_cv_splits"),
    "run_dual_hybrid_pipeline": ("src.hybrid", "run_dual_hybrid_pipeline"),
    "run_thumbnail_1nn_baseline": ("src.hybrid", "run_thumbnail_1nn_baseline"),
    "run_metadata_rf_baseline": ("src.hybrid", "run_metadata_rf_baseline"),
    "scale_features": ("src.hybrid", "scale_features"),
    "train_random_forest": ("src.hybrid", "train_random_forest"),
    "train_svm": ("src.hybrid", "train_svm"),
    # src.explainability
    "find_last_conv_layer": ("src.explainability", "find_last_conv_layer"),
    "compute_gradcam": ("src.explainability", "compute_gradcam"),
    "compute_brain_mask": ("src.explainability", "compute_brain_mask"),
    "compute_cam_in_brain_ratio": ("src.explainability", "compute_cam_in_brain_ratio"),
    "select_explainability_cases": ("src.explainability", "select_explainability_cases"),
    "evaluate_gradcam_suite": ("src.explainability", "evaluate_gradcam_suite"),
    # src.evaluation
    "ModelEvaluation": ("src.evaluation", "ModelEvaluation"),
    "compute_wilson_ci": ("src.evaluation", "compute_wilson_ci"),
    "compute_brier_score": ("src.evaluation", "compute_brier_score"),
    "compute_ece": ("src.evaluation", "compute_ece"),
    "compute_bootstrap_ci": ("src.evaluation", "compute_bootstrap_ci"),
    "exact_mcnemar_test": ("src.evaluation", "exact_mcnemar_test"),
    "paired_bootstrap_delta_ci": ("src.evaluation", "paired_bootstrap_delta_ci"),
    "evaluate_stratified_subsets": ("src.evaluation", "evaluate_stratified_subsets"),
    "evaluate_model": ("src.evaluation", "evaluate_model"),
    "build_generalization_gap_table": ("src.evaluation", "build_generalization_gap_table"),
    "plot_sample_mri_grid": ("src.evaluation", "plot_sample_mri_grid"),
    "plot_confusion_matrix": ("src.evaluation", "plot_confusion_matrix"),
    "plot_roc_curve": ("src.evaluation", "plot_roc_curve"),
    "plot_combined_roc_curves": ("src.evaluation", "plot_combined_roc_curves"),
    "plot_accuracy_vs_time": ("src.evaluation", "plot_accuracy_vs_time"),
    "plot_training_history": ("src.evaluation", "plot_training_history"),
    "plot_reliability_diagram": ("src.evaluation", "plot_reliability_diagram"),
    "plot_generalization_gap": ("src.evaluation", "plot_generalization_gap"),
    "generate_all_figures": ("src.evaluation", "generate_all_figures"),
    "save_metrics_summary": ("src.evaluation", "save_metrics_summary"),
}

__all__ = list(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        module_name, attr_name = _EXPORTS[name]
        module = import_module(module_name)
        return getattr(module, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
