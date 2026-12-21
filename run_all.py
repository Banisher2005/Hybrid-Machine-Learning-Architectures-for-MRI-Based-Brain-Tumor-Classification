#!/usr/bin/env python3
"""End-to-end experimental orchestrator for the Iteration 1 Peer-Review Revision.

Executes the complete 7-model comparative benchmark on a strict 70/10/20 split:
    1. BR35H duplicate/leakage audit (MD5 + canonical 64-bit dHash) & strict
       70% Train / 10% Validation / 20% Locked Test split (seed=42).
    2. All 5 Deep Learning models (Custom CNN 4-block, VGG16, ResNet50, MobileNetV2,
       EfficientNetB0) trained strictly with (X_val, y_val) for callbacks.
    3. Models 6 & 7: EfficientNetB0 1280-D deep features + train-only StandardScaler
       + Random Forest (100 trees) and RBF-SVM.
    4. End-to-end efficiency, latency (BS=1 & BS=32), disk size, and peak memory profiling.
    5. 5-Fold Stratified CV & 5-Fold Group-Disjoint CV (Mean ± SD).
    6. Exact McNemar's statistical tests (Hybrid SVM vs. every other model).
    7. Optional external SARTAJ validation (binary zero-shot + 4-class transfer with
       cross-dataset MD5 + dHash deduplication).
    8. Unified CSV/JSON/300-DPI figure exports into ``results_review/``.
"""

from __future__ import annotations

import argparse
import gc
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

# Ensure repository root is importable regardless of current working directory
_REPO_ROOT = Path(__file__).resolve().parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from config import (
    DEFAULT_SEED,
    MODEL_NAME_HYBRID_SVM,
    PipelineConfig,
    configure_gpu,
    configure_mixed_precision,
    default_output_dir,
    set_global_seeds,
)

logger = logging.getLogger(__name__)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments for the peer-review experimental pipeline."""
    parser = argparse.ArgumentParser(
        description=(
            "Iteration 1 Peer-Review Revision — 7-Model Comparative Evaluation for "
            "MRI-Based Brain Tumor Classification (BR35H + External SARTAJ)"
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--data-dir", type=Path, default=None, help="BR35H dataset path or .zip.")
    parser.add_argument(
        "--external-data-dir",
        type=Path,
        default=None,
        help="Optional external SARTAJ 4-class MRI dataset directory.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory (default: /kaggle/working/results_review or ./results_review).",
    )
    parser.add_argument("--epochs", type=int, default=20, help="Max epochs for Custom CNN.")
    parser.add_argument("--phase1-epochs", type=int, default=8, help="Phase 1 epochs (EffNetB0).")
    parser.add_argument("--phase2-epochs", type=int, default=12, help="Phase 2 epochs (EffNetB0).")
    parser.add_argument("--batch-size", type=int, default=32, help="Mini-batch size.")
    parser.add_argument("--max-samples-per-class", type=int, default=None, help="Cap per class.")
    parser.add_argument("--smoke-test", action="store_true", help="Fast end-to-end verification.")
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Use weights=None for all backbones (offline smoke testing).",
    )
    parser.add_argument(
        "--mixed-precision",
        action="store_true",
        help="Enable mixed_float16 on GPU (automatically stays float32 on CPU).",
    )
    parser.add_argument("--no-augmentation", action="store_true", help="Disable MRI augmentation.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Global random seed.")
    parser.add_argument("--save-models", action="store_true", help="Save .keras & .joblib models.")
    parser.add_argument("--verbose", type=int, choices=(0, 1, 2), default=1, help="Keras verbosity.")
    return parser.parse_args(argv)


def build_config_from_args(args: argparse.Namespace) -> PipelineConfig:
    """Convert parsed CLI arguments into a validated ``PipelineConfig``."""
    output_dir = args.output_dir if args.output_dir is not None else default_output_dir()

    cnn_epochs = args.epochs
    p1_epochs = args.phase1_epochs
    p2_epochs = args.phase2_epochs
    vgg_p1, vgg_p2 = 5, 10
    res_p1, res_p2 = 5, 10
    mob_p1, mob_p2 = 5, 10
    batch_size = args.batch_size
    max_samples = args.max_samples_per_class
    n_bootstrap = 1000

    if args.smoke_test:
        max_samples = max_samples if max_samples is not None else 20
        cnn_epochs = min(cnn_epochs, 1)
        p1_epochs = min(p1_epochs, 1)
        p2_epochs = min(p2_epochs, 1)
        vgg_p1, vgg_p2 = 1, 1
        res_p1, res_p2 = 1, 1
        mob_p1, mob_p2 = 1, 1
        batch_size = min(batch_size, 8)
        n_bootstrap = 50

    return PipelineConfig(
        data_dir=args.data_dir,
        external_data_dir=args.external_data_dir,
        output_dir=output_dir,
        seed=args.seed,
        max_samples_per_class=max_samples,
        smoke_test=args.smoke_test,
        batch_size=batch_size,
        use_augmentation=not args.no_augmentation,
        use_mixed_precision=args.mixed_precision,
        cnn_epochs=cnn_epochs,
        vgg16_phase1_epochs=vgg_p1,
        vgg16_phase2_epochs=vgg_p2,
        resnet50_phase1_epochs=res_p1,
        resnet50_phase2_epochs=res_p2,
        mobilenetv2_phase1_epochs=mob_p1,
        mobilenetv2_phase2_epochs=mob_p2,
        phase1_epochs=p1_epochs,
        phase2_epochs=p2_epochs,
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
    """Execute the full 7-model peer-review experimental suite and export artifacts."""
    import pandas as pd

    from src.data import load_dataset, load_external_sartaj
    from src.evaluation import (
        EfficiencyProfile,
        ModelEvaluation,
        compute_mcnemar_matrix,
        evaluate_model,
        generate_all_figures,
        profile_dl_model,
        profile_hybrid_model,
        save_review_artifacts,
    )
    from src.hybrid import (
        evaluate_external_4class_transfer,
        predict_hybrid_on_images,
        run_hybrid_cross_validation,
        run_hybrid_pipeline,
    )
    from src.models import (
        train_custom_cnn,
        train_efficientnet_two_phase,
        train_mobilenetv2_two_phase,
        train_resnet50_two_phase,
        train_vgg16_two_phase,
    )

    pipeline_start = time.perf_counter()
    config.ensure_output_dirs()
    set_global_seeds(config.seed)
    gpus = configure_gpu()
    precision_policy = configure_mixed_precision(config.use_mixed_precision)

    logger.info("=" * 76)
    logger.info("BR35H Peer-Review Revision — 7-Model Comparative Pipeline")
    logger.info(
        "Seed=%d | Output=%s | Smoke=%s | Pretrained=%s | Policy=%s",
        config.seed,
        config.output_dir,
        config.smoke_test,
        config.use_pretrained_weights,
        precision_policy,
    )
    logger.info("=" * 76)

    # 1. BR35H Duplicate Audit & Strict 70/10/20 Split
    dataset = load_dataset(
        data_dir=config.data_dir,
        image_size=config.image_size,
        val_size=config.val_size,
        test_size=config.test_size,
        seed=config.seed,
        dhash_hamming_threshold=config.dhash_hamming_threshold,
        max_samples_per_class=config.max_samples_per_class,
    )

    # 2. Train all 5 End-to-End Deep Learning Models (strictly using X_val, y_val!)
    dl_results = [
        train_custom_cnn(
            X_train=dataset.X_train,
            y_train=dataset.y_train,
            X_val=dataset.X_val,
            y_val=dataset.y_val,
            X_test=dataset.X_test,
            epochs=config.cnn_epochs,
            batch_size=config.batch_size,
            learning_rate=config.cnn_learning_rate,
            use_augmentation=config.use_augmentation,
            early_stopping_patience=config.early_stopping_patience,
            reduce_lr_patience=config.reduce_lr_patience,
            reduce_lr_factor=config.reduce_lr_factor,
            min_lr=config.min_lr,
            verbose=verbose,
        ),
        train_vgg16_two_phase(
            X_train=dataset.X_train,
            y_train=dataset.y_train,
            X_val=dataset.X_val,
            y_val=dataset.y_val,
            X_test=dataset.X_test,
            phase1_epochs=config.vgg16_phase1_epochs,
            phase2_epochs=config.vgg16_phase2_epochs,
            batch_size=config.batch_size,
            phase1_lr=config.phase1_learning_rate,
            phase2_lr=config.phase2_learning_rate,
            weights=config.backbone_weights,
            use_augmentation=config.use_augmentation,
            early_stopping_patience=config.early_stopping_patience,
            reduce_lr_patience=config.reduce_lr_patience,
            reduce_lr_factor=config.reduce_lr_factor,
            min_lr=config.min_lr,
            verbose=verbose,
        ),
        train_resnet50_two_phase(
            X_train=dataset.X_train,
            y_train=dataset.y_train,
            X_val=dataset.X_val,
            y_val=dataset.y_val,
            X_test=dataset.X_test,
            phase1_epochs=config.resnet50_phase1_epochs,
            phase2_epochs=config.resnet50_phase2_epochs,
            batch_size=config.batch_size,
            phase1_lr=config.phase1_learning_rate,
            phase2_lr=config.phase2_learning_rate,
            weights=config.backbone_weights,
            use_augmentation=config.use_augmentation,
            early_stopping_patience=config.early_stopping_patience,
            reduce_lr_patience=config.reduce_lr_patience,
            reduce_lr_factor=config.reduce_lr_factor,
            min_lr=config.min_lr,
            verbose=verbose,
        ),
        train_mobilenetv2_two_phase(
            X_train=dataset.X_train,
            y_train=dataset.y_train,
            X_val=dataset.X_val,
            y_val=dataset.y_val,
            X_test=dataset.X_test,
            phase1_epochs=config.mobilenetv2_phase1_epochs,
            phase2_epochs=config.mobilenetv2_phase2_epochs,
            batch_size=config.batch_size,
            phase1_lr=config.phase1_learning_rate,
            phase2_lr=config.phase2_learning_rate,
            weights=config.backbone_weights,
            use_augmentation=config.use_augmentation,
            early_stopping_patience=config.early_stopping_patience,
            reduce_lr_patience=config.reduce_lr_patience,
            reduce_lr_factor=config.reduce_lr_factor,
            min_lr=config.min_lr,
            verbose=verbose,
        ),
        train_efficientnet_two_phase(
            X_train=dataset.X_train,
            y_train=dataset.y_train,
            X_val=dataset.X_val,
            y_val=dataset.y_val,
            X_test=dataset.X_test,
            phase1_epochs=config.phase1_epochs,
            phase2_epochs=config.phase2_epochs,
            batch_size=config.batch_size,
            phase1_lr=config.phase1_learning_rate,
            phase2_lr=config.phase2_learning_rate,
            weights=config.backbone_weights,
            feature_layer_name=config.feature_layer_name,
            use_augmentation=config.use_augmentation,
            early_stopping_patience=config.early_stopping_patience,
            reduce_lr_patience=config.reduce_lr_patience,
            reduce_lr_factor=config.reduce_lr_factor,
            min_lr=config.min_lr,
            verbose=verbose,
        ),
    ]
    effnet_result = dl_results[-1]

    # 3. Models 6 & 7 — Hybrid Deep Features (EffNetB0 1280-D) + RF & RBF-SVM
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

    # 4. Efficiency, Latency, Model Size & Memory Profiling for ALL 7 Models
    n_bs1 = 3 if config.smoke_test else 8
    profiles: List[EfficiencyProfile] = [
        profile_dl_model(
            model_name=res.name,
            model=res.model,
            X_sample=dataset.X_test,
            backbone_train_s=res.train_time_seconds,
            n_bs1_runs=n_bs1,
            batch_size=config.batch_size,
        )
        for res in dl_results
    ]
    for h_res in (hybrid_results.rf_result, hybrid_results.svm_result):
        profiles.append(
            profile_hybrid_model(
                model_name=h_res.name,
                feature_extractor=hybrid_results.feature_extractor,
                scaler=hybrid_results.scaler,
                classifier=h_res.classifier,
                X_sample=dataset.X_test,
                backbone_train_s=effnet_result.train_time_seconds,
                feat_extract_train_s=hybrid_results.feat_extract_train_s,
                feat_extract_test_s=hybrid_results.feat_extract_test_s,
                classifier_fit_s=h_res.train_time_seconds,
                n_bs1_runs=n_bs1,
                batch_size=config.batch_size,
            )
        )

    # 5. Clinical Evaluation (95% Bootstrap CIs) & Exact McNemar's Test Matrix
    evaluations: List[ModelEvaluation] = []
    predictions_by_model: Dict[str, np.ndarray] = {}

    for res in dl_results:
        evaluations.append(
            evaluate_model(
                model_name=res.name,
                y_true=dataset.y_test,
                y_pred=res.y_pred,
                y_prob=res.y_prob,
                train_time_seconds=res.train_time_seconds,
                n_bootstrap=config.n_bootstrap,
                confidence_level=config.confidence_level,
                seed=config.seed,
            )
        )
        predictions_by_model[res.name] = res.y_pred

    for h_res, prof in zip(
        (hybrid_results.rf_result, hybrid_results.svm_result),
        profiles[-2:],
    ):
        evaluations.append(
            evaluate_model(
                model_name=h_res.name,
                y_true=dataset.y_test,
                y_pred=h_res.y_pred,
                y_prob=h_res.y_prob,
                train_time_seconds=prof.total_e2e_train_s,
                n_bootstrap=config.n_bootstrap,
                confidence_level=config.confidence_level,
                seed=config.seed,
            )
        )
        predictions_by_model[h_res.name] = h_res.y_pred

    mcnemar_results = compute_mcnemar_matrix(
        y_true=dataset.y_test,
        predictions_by_model=predictions_by_model,
        reference_model=MODEL_NAME_HYBRID_SVM,
    )

    # 6. 5-Fold Stratified CV & 5-Fold Group-Disjoint CV on EfficientNetB0 Deep Features
    X_all_cv_feats = np.concatenate(
        [hybrid_results.X_train_features, hybrid_results.X_test_features], axis=0
    )
    y_all_cv = np.concatenate([dataset.y_train, dataset.y_test], axis=0)
    groups_all_cv = np.concatenate([dataset.groups_train, dataset.groups_test], axis=0)
    cv_summaries = run_hybrid_cross_validation(
        X_features=X_all_cv_feats,
        y=y_all_cv,
        groups=groups_all_cv,
        n_splits=config.cv_folds,
        seed=config.seed,
        rf_n_estimators=config.rf_n_estimators,
        rf_n_jobs=config.rf_n_jobs,
        svm_kernel=config.svm_kernel,
        svm_c=config.svm_c,
    )

    # 7. Optional External SARTAJ Validation (Binary Zero-Shot + 4-Class Transfer)
    external_binary_evals: Optional[List[ModelEvaluation]] = None
    external_4class_results: Optional[List[Any]] = None
    external_audit: Optional[Dict[str, Any]] = None

    try:
        ext = load_external_sartaj(
            external_dir=config.external_data_dir,
            reference_md5s=dataset.md5_hashes,
            reference_dhashes=dataset.canonical_dhashes,
            dhash_threshold=config.dhash_hamming_threshold,
            image_size=config.image_size,
            max_samples_per_class=config.max_samples_per_class,
        )
        external_audit = ext.to_audit_dict()
        X_ext_eval = ext.X_test if len(ext.X_test) > 0 else ext.X_all
        y_ext_bin = ext.y_test_binary if len(ext.X_test) > 0 else ext.y_all_binary

        if len(X_ext_eval) > 0:
            external_binary_evals = []
            for res in dl_results:
                prob = res.model.predict(X_ext_eval, batch_size=config.batch_size, verbose=0).reshape(-1)
                pred = (prob >= 0.5).astype(np.int32)
                external_binary_evals.append(
                    evaluate_model(
                        model_name=res.name,
                        y_true=y_ext_bin,
                        y_pred=pred,
                        y_prob=prob,
                        train_time_seconds=0.0,
                        n_bootstrap=config.n_bootstrap,
                        confidence_level=config.confidence_level,
                        seed=config.seed,
                    )
                )
            for h_res in (hybrid_results.rf_result, hybrid_results.svm_result):
                pred, prob = predict_hybrid_on_images(
                    hybrid_results.feature_extractor,
                    hybrid_results.scaler,
                    h_res.classifier,
                    X_ext_eval,
                    batch_size=config.batch_size,
                )
                external_binary_evals.append(
                    evaluate_model(
                        model_name=h_res.name,
                        y_true=y_ext_bin,
                        y_pred=pred,
                        y_prob=prob,
                        train_time_seconds=0.0,
                        n_bootstrap=config.n_bootstrap,
                        confidence_level=config.confidence_level,
                        seed=config.seed,
                    )
                )

        if len(ext.X_train) > 0 and len(ext.X_test) > 0:
            external_4class_results = evaluate_external_4class_transfer(
                feature_extractor=hybrid_results.feature_extractor,
                X_ext_train=ext.X_train,
                y_ext_train_4class=ext.y_train_4class,
                X_ext_test=ext.X_test,
                y_ext_test_4class=ext.y_test_4class,
                batch_size=config.batch_size,
                rf_n_estimators=config.rf_n_estimators,
                rf_n_jobs=config.rf_n_jobs,
                svm_kernel=config.svm_kernel,
                svm_c=config.svm_c,
                seed=config.seed,
            )
    except FileNotFoundError:
        logger.info("External SARTAJ dataset not found; skipping external validation stage.")

    # Optional model persistence
    if config.save_models:
        import joblib

        for res in dl_results:
            slug = res.name.lower().replace(" ", "_")
            res.model.save(config.models_dir / f"{slug}.keras")
        joblib.dump(hybrid_results.scaler, config.models_dir / "deep_feature_scaler.joblib")
        joblib.dump(hybrid_results.rf_result.classifier, config.models_dir / "hybrid_rf.joblib")
        joblib.dump(hybrid_results.svm_result.classifier, config.models_dir / "hybrid_svm.joblib")

    # 8. 300-DPI Figures & Unified results_review/ Exports
    histories = {res.name: (res.history, res.phase_split_epoch) for res in dl_results}
    figures = generate_all_figures(
        evaluations=evaluations,
        X_sample=dataset.X_train,
        y_sample=dataset.y_train,
        figures_dir=config.figures_dir,
        histories=histories,
        profiles=profiles,
        cv_summaries=cv_summaries,
        dpi=config.figure_dpi,
        seed=config.seed,
    )

    total_wall_time = time.perf_counter() - pipeline_start
    artifacts = save_review_artifacts(
        output_dir=config.output_dir,
        evaluations=evaluations,
        profiles=profiles,
        mcnemar_results=mcnemar_results,
        cv_summaries=cv_summaries,
        audit=dataset.audit.to_dict(),
        hyperparameters=config.to_hyperparameters_dict(),
        external_binary=external_binary_evals,
        external_4class=external_4class_results,
        extra_metadata={
            "seed": config.seed,
            "smoke_test": config.smoke_test,
            "precision_policy": precision_policy,
            "gpus_detected": gpus,
            "feature_dim": hybrid_results.feature_dim,
            "external_audit": external_audit,
            "total_pipeline_wall_time_seconds": float(total_wall_time),
            "figures": {k: str(v) for k, v in figures.items()},
        },
    )

    summary_df = pd.DataFrame([ev.to_flat_dict() for ev in evaluations])
    print("\n" + "=" * 100)
    print("PEER-REVIEW REVISION — 7-MODEL SAME-SPLIT COMPARATIVE EVALUATION (BR35H)")
    print("=" * 100)
    print(summary_df.to_string(index=False))
    print("=" * 100)
    print(f"Artifacts Dir: {config.output_dir} | Total Wall: {total_wall_time:.2f}s")
    print("=" * 100 + "\n")

    gc.collect()
    return {
        "evaluations": evaluations,
        "profiles": profiles,
        "mcnemar_results": mcnemar_results,
        "cv_summaries": cv_summaries,
        "external_binary": external_binary_evals,
        "external_4class": external_4class_results,
        "artifacts": artifacts,
        "figures": figures,
        "audit": dataset.audit,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    _configure_logging()
    args = parse_args(argv)
    config = build_config_from_args(args)
    run_pipeline(config, verbose=args.verbose)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
