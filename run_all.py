#!/usr/bin/env python3
"""End-to-end experimental orchestrator for BR35H MRI Brain Tumor Classification.

Reproduces all four comparative architectures from:
    "A Comparative Evaluation of Deep Learning and Hybrid Machine Learning
    Architectures for MRI-Based Brain Tumor Classification"

Pipeline Stages:
    1. Dataset discovery, integrity audit, RGB 224x224 [0, 255] float32 loading,
       and strict stratified 80/20 train/test split (seed=42).
    2. Model 1 — Custom CNN Baseline (internal Rescaling(1/255), 4 conv blocks).
    3. Model 2 — EfficientNetB0 Two-Phase Transfer Learning (raw [0, 255] inputs,
       frozen BatchNormalization layers during Phase 2 fine-tuning).
    4. Models 3 & 4 — 1280-D deep feature extraction -> train-only StandardScaler
       -> Random Forest (100 trees) and SVM (RBF kernel, Proposed Optimal).
    5. Clinical evaluation with 95% bootstrap CIs, 300 DPI publication figures,
       and CSV/JSON metric summaries.
"""

from __future__ import annotations

import argparse
import gc
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

# Ensure repository root is importable regardless of current working directory
_REPO_ROOT = Path(__file__).resolve().parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from config import (
    DEFAULT_SEED,
    PipelineConfig,
    configure_gpu,
    default_output_dir,
    set_global_seeds,
)

logger = logging.getLogger(__name__)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments for the experimental pipeline."""
    parser = argparse.ArgumentParser(
        description=(
            "Comparative Evaluation of Deep Learning and Hybrid ML Architectures "
            "for MRI-Based Brain Tumor Classification (BR35H)"
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Path to BR35H dataset directory (containing no/ and yes/) or .zip archive. "
        "If omitted, auto-discovers /kaggle/input -> ./Dataset -> ./Dataset.zip.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory for metrics and 300 DPI figures "
        "(defaults to /kaggle/working/results on Kaggle or ./results locally).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=30,
        help="Maximum training epochs for Model 1 (Custom CNN Baseline).",
    )
    parser.add_argument(
        "--phase1-epochs",
        type=int,
        default=10,
        help="Phase 1 epochs (frozen backbone) for Model 2 (EfficientNetB0).",
    )
    parser.add_argument(
        "--phase2-epochs",
        type=int,
        default=15,
        help="Phase 2 fine-tuning epochs (unfrozen backbone, BN frozen) for Model 2.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Mini-batch size for deep learning training and feature extraction.",
    )
    parser.add_argument(
        "--max-samples-per-class",
        type=int,
        default=None,
        help="Optional cap on images loaded per class (for quick debugging).",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run a fast end-to-end verification pass (20 images/class, 1 epoch/phase, "
        "50 bootstrap resamples).",
    )
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Initialize EfficientNetB0 with weights=None instead of ImageNet weights "
        "(enables completely offline smoke testing).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Global random seed for Python, NumPy, TensorFlow, and scikit-learn.",
    )
    parser.add_argument(
        "--save-models",
        action="store_true",
        help="Persist trained Keras (.keras) and scikit-learn (.joblib) artifacts to output-dir/models.",
    )
    parser.add_argument(
        "--verbose",
        type=int,
        choices=(0, 1, 2),
        default=1,
        help="Keras fit verbosity level (0=silent, 1=progress bar, 2=one line/epoch).",
    )
    return parser.parse_args(argv)


def build_config_from_args(args: argparse.Namespace) -> PipelineConfig:
    """Convert parsed CLI arguments into a validated ``PipelineConfig``."""
    output_dir = args.output_dir if args.output_dir is not None else default_output_dir()

    cnn_epochs = args.epochs
    phase1_epochs = args.phase1_epochs
    phase2_epochs = args.phase2_epochs
    batch_size = args.batch_size
    max_samples = args.max_samples_per_class
    n_bootstrap = 1000

    if args.smoke_test:
        max_samples = max_samples if max_samples is not None else 20
        cnn_epochs = min(cnn_epochs, 1)
        phase1_epochs = min(phase1_epochs, 1)
        phase2_epochs = min(phase2_epochs, 1)
        batch_size = min(batch_size, 8)
        n_bootstrap = 50

    return PipelineConfig(
        data_dir=args.data_dir,
        output_dir=output_dir,
        seed=args.seed,
        max_samples_per_class=max_samples,
        smoke_test=args.smoke_test,
        batch_size=batch_size,
        cnn_epochs=cnn_epochs,
        phase1_epochs=phase1_epochs,
        phase2_epochs=phase2_epochs,
        use_pretrained_weights=not args.no_pretrained,
        n_bootstrap=n_bootstrap,
        save_models=args.save_models,
    )


def _configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def run_pipeline(config: PipelineConfig, verbose: int = 1) -> Dict[str, Any]:
    """Execute the complete 4-model experimental pipeline and save all artifacts."""
    import pandas as pd

    from src.data import load_dataset
    from src.evaluation import (
        ModelEvaluation,
        evaluate_model,
        generate_all_figures,
        save_metrics_summary,
    )
    from src.hybrid import run_hybrid_pipeline
    from src.models import train_custom_cnn, train_efficientnet_two_phase

    pipeline_start = time.perf_counter()
    config.ensure_output_dirs()
    set_global_seeds(config.seed)
    gpus = configure_gpu()

    logger.info("=" * 72)
    logger.info("BR35H Brain Tumor Classification — Full Comparative Pipeline")
    logger.info("Seed=%d | Output=%s | SmokeTest=%s | Pretrained=%s",
                config.seed, config.output_dir, config.smoke_test, config.use_pretrained_weights)
    logger.info("=" * 72)

    # Stage 1: Dataset discovery, audit, loading ([0, 255] float32 RGB), stratified split
    dataset = load_dataset(
        data_dir=config.data_dir,
        image_size=config.image_size,
        test_size=config.test_size,
        seed=config.seed,
        max_samples_per_class=config.max_samples_per_class,
    )

    # Stage 2: Model 1 — Custom CNN Baseline
    cnn_result = train_custom_cnn(
        X_train=dataset.X_train,
        y_train=dataset.y_train,
        X_test=dataset.X_test,
        y_test=dataset.y_test,
        epochs=config.cnn_epochs,
        batch_size=config.batch_size,
        learning_rate=config.cnn_learning_rate,
        early_stopping_patience=config.early_stopping_patience,
        reduce_lr_patience=config.reduce_lr_patience,
        reduce_lr_factor=config.reduce_lr_factor,
        min_lr=config.min_lr,
        verbose=verbose,
    )

    # Stage 3: Model 2 — EfficientNetB0 Two-Phase Transfer Learning
    effnet_result = train_efficientnet_two_phase(
        X_train=dataset.X_train,
        y_train=dataset.y_train,
        X_test=dataset.X_test,
        y_test=dataset.y_test,
        phase1_epochs=config.phase1_epochs,
        phase2_epochs=config.phase2_epochs,
        batch_size=config.batch_size,
        phase1_lr=config.phase1_learning_rate,
        phase2_lr=config.phase2_learning_rate,
        weights=config.efficientnet_weights,
        feature_layer_name=config.feature_layer_name,
        early_stopping_patience=config.early_stopping_patience,
        reduce_lr_patience=config.reduce_lr_patience,
        reduce_lr_factor=config.reduce_lr_factor,
        min_lr=config.min_lr,
        verbose=verbose,
    )

    # Stage 4: Models 3 & 4 — Deep Features (1280-D) -> StandardScaler -> RF & SVM
    hybrid_results = run_hybrid_pipeline(
        efficientnet_model=effnet_result.model,
        X_train=dataset.X_train,
        y_train=dataset.y_train,
        X_test=dataset.X_test,
        layer_name=config.feature_layer_name,
        batch_size=config.batch_size,
        rf_n_estimators=config.rf_n_estimators,
        rf_n_jobs=config.rf_n_jobs,
        svm_kernel=config.svm_kernel,
        svm_c=config.svm_c,
        seed=config.seed,
    )

    # Optionally save trained models
    if config.save_models:
        import joblib

        cnn_result.model.save(config.models_dir / "custom_cnn.keras")
        effnet_result.model.save(config.models_dir / "efficientnet_b0.keras")
        joblib.dump(hybrid_results.scaler, config.models_dir / "deep_feature_scaler.joblib")
        joblib.dump(
            hybrid_results.rf_result.classifier,
            config.models_dir / "hybrid_random_forest.joblib",
        )
        joblib.dump(
            hybrid_results.svm_result.classifier,
            config.models_dir / "hybrid_svm.joblib",
        )
        logger.info("Saved trained model artifacts to %s", config.models_dir)

    # Stage 5: Clinical evaluation + 95% bootstrap CIs + 300 DPI figures + CSV/JSON
    evaluations: List[ModelEvaluation] = [
        evaluate_model(
            model_name=cnn_result.name,
            y_true=dataset.y_test,
            y_pred=cnn_result.y_pred,
            y_prob=cnn_result.y_prob,
            train_time_seconds=cnn_result.train_time_seconds,
            n_bootstrap=config.n_bootstrap,
            confidence_level=config.confidence_level,
            seed=config.seed,
        ),
        evaluate_model(
            model_name=effnet_result.name,
            y_true=dataset.y_test,
            y_pred=effnet_result.y_pred,
            y_prob=effnet_result.y_prob,
            train_time_seconds=effnet_result.train_time_seconds,
            n_bootstrap=config.n_bootstrap,
            confidence_level=config.confidence_level,
            seed=config.seed,
        ),
        evaluate_model(
            model_name=hybrid_results.rf_result.name,
            y_true=dataset.y_test,
            y_pred=hybrid_results.rf_result.y_pred,
            y_prob=hybrid_results.rf_result.y_prob,
            train_time_seconds=hybrid_results.rf_result.train_time_seconds,
            n_bootstrap=config.n_bootstrap,
            confidence_level=config.confidence_level,
            seed=config.seed,
        ),
        evaluate_model(
            model_name=hybrid_results.svm_result.name,
            y_true=dataset.y_test,
            y_pred=hybrid_results.svm_result.y_pred,
            y_prob=hybrid_results.svm_result.y_prob,
            train_time_seconds=hybrid_results.svm_result.train_time_seconds,
            n_bootstrap=config.n_bootstrap,
            confidence_level=config.confidence_level,
            seed=config.seed,
        ),
    ]

    figures = generate_all_figures(
        evaluations=evaluations,
        X_sample=dataset.X_train,
        y_sample=dataset.y_train,
        figures_dir=config.figures_dir,
        histories={
            cnn_result.name: (cnn_result.history, None),
            effnet_result.name: (effnet_result.history, effnet_result.phase_split_epoch),
        },
        dpi=config.figure_dpi,
        seed=config.seed,
    )

    total_wall_time = time.perf_counter() - pipeline_start
    csv_path, json_path = save_metrics_summary(
        evaluations=evaluations,
        output_dir=config.output_dir,
        audit=dataset.audit.to_dict(),
        extra_metadata={
            "seed": config.seed,
            "smoke_test": config.smoke_test,
            "use_pretrained_weights": config.use_pretrained_weights,
            "gpus_detected": gpus,
            "feature_dim": hybrid_results.feature_dim,
            "feature_extraction_time_seconds": hybrid_results.extraction_time_seconds,
            "total_pipeline_wall_time_seconds": float(total_wall_time),
            "cnn_metadata": cnn_result.metadata,
            "efficientnet_metadata": effnet_result.metadata,
            "figures": {k: str(v) for k, v in figures.items()},
        },
    )

    # Print formatted comparative summary table
    summary_df = pd.DataFrame([ev.to_flat_dict() for ev in evaluations])
    display_cols = [
        "Model",
        "Accuracy (%)",
        "Precision",
        "Recall (Sensitivity)",
        "Specificity",
        "F1-Score",
        "ROC-AUC",
        "Training Time (s)",
    ]
    print("\n" + "=" * 96)
    print("COMPARATIVE EVALUATION SUMMARY (BR35H Brain Tumor Classification)")
    print("=" * 96)
    print(summary_df[display_cols].to_string(index=False))
    print("=" * 96)
    print(f"Metrics CSV : {csv_path}")
    print(f"Metrics JSON: {json_path}")
    print(f"Figures Dir : {config.figures_dir} ({len(figures)} figures saved at {config.figure_dpi} DPI)")
    print(f"Total Wall  : {total_wall_time:.2f}s")
    print("=" * 96 + "\n")

    gc.collect()
    return {
        "evaluations": evaluations,
        "csv_path": csv_path,
        "json_path": json_path,
        "figures": figures,
        "audit": dataset.audit,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry point."""
    _configure_logging()
    args = parse_args(argv)
    config = build_config_from_args(args)
    run_pipeline(config, verbose=args.verbose)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
