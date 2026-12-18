"""Modular pipeline package for MRI-based brain tumor classification (BR35H).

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
    "load_dataset": ("src.data", "load_dataset"),
    # src.models
    "TrainedDLModel": ("src.models", "TrainedDLModel"),
    "build_custom_cnn": ("src.models", "build_custom_cnn"),
    "build_efficientnet_b0": ("src.models", "build_efficientnet_b0"),
    "unfreeze_backbone_except_bn": ("src.models", "unfreeze_backbone_except_bn"),
    "train_custom_cnn": ("src.models", "train_custom_cnn"),
    "train_efficientnet_two_phase": ("src.models", "train_efficientnet_two_phase"),
    # src.hybrid
    "TrainedHybridModel": ("src.hybrid", "TrainedHybridModel"),
    "HybridPipelineResult": ("src.hybrid", "HybridPipelineResult"),
    "build_feature_extractor": ("src.hybrid", "build_feature_extractor"),
    "extract_deep_features": ("src.hybrid", "extract_deep_features"),
    "scale_features": ("src.hybrid", "scale_features"),
    "train_random_forest": ("src.hybrid", "train_random_forest"),
    "train_svm": ("src.hybrid", "train_svm"),
    "run_hybrid_pipeline": ("src.hybrid", "run_hybrid_pipeline"),
    # src.evaluation
    "ModelEvaluation": ("src.evaluation", "ModelEvaluation"),
    "compute_bootstrap_ci": ("src.evaluation", "compute_bootstrap_ci"),
    "evaluate_model": ("src.evaluation", "evaluate_model"),
    "plot_sample_mri_grid": ("src.evaluation", "plot_sample_mri_grid"),
    "plot_confusion_matrix": ("src.evaluation", "plot_confusion_matrix"),
    "plot_roc_curve": ("src.evaluation", "plot_roc_curve"),
    "plot_combined_roc_curves": ("src.evaluation", "plot_combined_roc_curves"),
    "plot_accuracy_vs_time": ("src.evaluation", "plot_accuracy_vs_time"),
    "plot_training_history": ("src.evaluation", "plot_training_history"),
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
