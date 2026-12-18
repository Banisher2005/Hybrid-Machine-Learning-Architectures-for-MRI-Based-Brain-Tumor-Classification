#!/usr/bin/env python3
"""End-to-end Iteration 2 experimental orchestrator for BR35H MRI Brain Tumor Classification.

Implements the leak-free, anti-overfitting Iteration 2 framework:
    1. Aspect-preserving zero-pad-to-square 224x224 [0, 255] float32 loading +
       exact MD5 / 64-bit dHash / 64-bit DCT pHash / 64x64 thumbnail / H-flip
       duplicate clustering (Union-Find).
    2. Dual Evaluation Protocols:
       - Protocol A (``--protocol a``): Locked seed=42 stratified 80/20 split with
         contamination-stratified reporting (clean-strict, clean-nearflip, contaminated).
       - Protocol B (``--protocol b``): Group-disjoint StratifiedGroupKFold(5) fold 0
         on canonical near+hflip duplicate clusters (zero train/test group overlap).
       - Both (``--protocol both``, default): Runs Protocol A then Protocol B and writes
         a unified cross-protocol comparison table.
    3. Zero Test-Set Leakage: All DL models train strictly on inner-train / inner-val
       (carved from X_train via StratifiedGroupKFold(7)); all hybrid pipelines tune
       strictly via 5-fold Group CV on X_train only.
    4. Dual-Backbone Deep Learning (Custom CNN, EfficientNetB0, DenseNet121) +
       2-View TTA (2,304-D fused embeddings) + 6 leak-free hybrid pipelines +
       2 shortcut baselines (64x64 thumbnail 1-NN, metadata-only RF).
    5. Clinical safety diagnostics: Wilson & bootstrap 95% CIs, Brier Score, 15-bin ECE,
       Reliability Diagram, Generalization Gap audit, Grad-CAM + CAM-in-Brain ratio,
       and optional exact McNemar + paired bootstrap comparison against Iteration 1.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import sys
import time
from dataclasses import replace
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
    configure_mixed_precision,
    default_output_dir,
    set_global_seeds,
)

logger = logging.getLogger(__name__)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments for the Iteration 2 experimental pipeline."""
    parser = argparse.ArgumentParser(
        description=(
            "Iteration 2 Leak-Free, Anti-Overfitting Dual-Backbone Hybrid ML Pipeline "
            "for MRI-Based Brain Tumor Classification (BR35H)"
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--protocol",
        type=str,
        choices=("both", "a", "b"),
        default="both",
        help="Evaluation protocol: 'a' (locked seed=42 + contamination masks), "
        "'b' (group-disjoint near+hflip split), or 'both'.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Path to BR35H dataset directory (no/ and yes/) or .zip archive. "
        "If omitted, auto-discovers /kaggle/input -> ./Dataset -> ./Dataset.zip.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory for metrics and 300 DPI figures "
        "(defaults to /kaggle/working/results_iter2 on Kaggle or ./results_iter2 locally).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=20,
        help="Maximum training epochs for Model 1 (Custom CNN Baseline).",
    )
    parser.add_argument(
        "--effnet-phase1-epochs",
        type=int,
        default=5,
        help="Phase 1 epochs (frozen backbone) for EfficientNetB0.",
    )
    parser.add_argument(
        "--effnet-phase2-epochs",
        type=int,
        default=12,
        help="Phase 2 fine-tuning epochs (partial unfreeze, BN frozen) for EfficientNetB0.",
    )
    parser.add_argument(
        "--densenet-phase1-epochs",
        type=int,
        default=4,
        help="Phase 1 epochs (frozen backbone) for DenseNet121.",
    )
    parser.add_argument(
        "--densenet-phase2-epochs",
        type=int,
        default=10,
        help="Phase 2 fine-tuning epochs (partial unfreeze, BN frozen) for DenseNet121.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Mini-batch size for deep learning training and TTA feature extraction.",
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
        help="Run a fast end-to-end verification pass (24 images/class, 1 epoch/phase, "
        "50 bootstrap resamples, reduced CV/RF grids).",
    )
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Initialize EfficientNetB0 and DenseNet121 with weights=None "
        "(enables completely offline smoke testing).",
    )
    parser.add_argument(
        "--no-mixed-precision",
        action="store_true",
        help="Force float32 even when a GPU is available.",
    )
    parser.add_argument(
        "--no-gradcam",
        action="store_true",
        help="Skip Grad-CAM explainability overlay generation.",
    )
    parser.add_argument(
        "--iter1-predictions",
        type=Path,
        default=None,
        help="Optional path to Iteration 1 test predictions CSV (columns: filename, y_pred, y_prob) "
        "for exact McNemar & paired bootstrap significance tests on Protocol A.",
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
    eff_p1 = args.effnet_phase1_epochs
    eff_p2 = args.effnet_phase2_epochs
    dense_p1 = args.densenet_phase1_epochs
    dense_p2 = args.densenet_phase2_epochs
    batch_size = args.batch_size
    max_samples = args.max_samples_per_class
    n_bootstrap = 2000

    if args.smoke_test:
        max_samples = max_samples if max_samples is not None else 24
        cnn_epochs = min(cnn_epochs, 1)
        eff_p1 = min(eff_p1, 1)
        eff_p2 = min(eff_p2, 1)
        dense_p1 = min(dense_p1, 1)
        dense_p2 = min(dense_p2, 1)
        batch_size = min(batch_size, 8)
        n_bootstrap = 50

    return PipelineConfig(
        data_dir=args.data_dir,
        output_dir=output_dir,
        iter1_predictions_path=args.iter1_predictions,
        protocol=args.protocol,
        seed=args.seed,
        max_samples_per_class=max_samples,
        smoke_test=args.smoke_test,
        batch_size=batch_size,
        use_mixed_precision=not args.no_mixed_precision,
        cnn_epochs=cnn_epochs,
        effnet_phase1_epochs=eff_p1,
        effnet_phase2_epochs=eff_p2,
        densenet_phase1_epochs=dense_p1,
        densenet_phase2_epochs=dense_p2,
        use_pretrained_weights=not args.no_pretrained,
        run_gradcam=not args.no_gradcam,
        n_bootstrap=n_bootstrap,
        save_models=args.save_models,
    )


def _configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def _slugify_col(name: str) -> str:
    import re

    return re.sub(r"[^a-zA-Z0-9]+", "_", name.strip().lower()).strip("_")


def _compare_with_iter1(
    iter1_csv: Path,
    test_paths: Sequence[str],
    y_test: Any,
    iter2_pred: Any,
    iter2_prob: Any,
    n_bootstrap: int,
    seed: int,
) -> Optional[Dict[str, Any]]:
    """Run exact McNemar & paired bootstrap delta CI against Iteration 1 predictions."""
    import numpy as np
    import pandas as pd
    from sklearn.metrics import accuracy_score, roc_auc_score

    from src.evaluation import exact_mcnemar_test, paired_bootstrap_delta_ci

    if not iter1_csv.is_file():
        logger.warning("Iteration 1 predictions file not found: %s", iter1_csv)
        return None

    df1 = pd.read_csv(iter1_csv)
    if "filename" not in df1.columns or "y_pred" not in df1.columns:
        logger.warning(
            "Iteration 1 predictions CSV missing required columns ('filename', 'y_pred'): %s",
            iter1_csv,
        )
        return None

    df2 = pd.DataFrame(
        {
            "filename": [Path(p).name for p in test_paths],
            "y_true": np.asarray(y_test, dtype=np.int32),
            "y_pred_iter2": np.asarray(iter2_pred, dtype=np.int32),
            "y_prob_iter2": np.asarray(iter2_prob, dtype=np.float64),
        }
    )
    merged = df2.merge(df1, on="filename", how="inner", suffixes=("", "_iter1"))
    if len(merged) == 0:
        logger.warning("No matching filenames between Iteration 2 test set and %s", iter1_csv)
        return None

    y_t = merged["y_true"].to_numpy(dtype=np.int32)
    p1_pred = merged["y_pred"].to_numpy(dtype=np.int32)
    p2_pred = merged["y_pred_iter2"].to_numpy(dtype=np.int32)

    result: Dict[str, Any] = {
        "matched_samples": int(len(merged)),
        "mcnemar": exact_mcnemar_test(y_t, p1_pred, p2_pred),
        "delta_accuracy_ci95": paired_bootstrap_delta_ci(
            y_t,
            p1_pred,
            p2_pred,
            metric_fn=accuracy_score,
            n_bootstrap=n_bootstrap,
            seed=seed,
        ),
    }
    if "y_prob" in merged.columns and len(np.unique(y_t)) >= 2:
        p1_prob = merged["y_prob"].to_numpy(dtype=np.float64)
        p2_prob = merged["y_prob_iter2"].to_numpy(dtype=np.float64)
        result["delta_roc_auc_ci95"] = paired_bootstrap_delta_ci(
            y_t,
            p1_prob,
            p2_prob,
            metric_fn=roc_auc_score,
            n_bootstrap=n_bootstrap,
            seed=seed + 1,
        )
    return result


def run_single_protocol(
    config: PipelineConfig,
    protocol: str,
    verbose: int = 1,
) -> Dict[str, Any]:
    """Execute the complete Iteration 2 pipeline for one protocol ('a' or 'b')."""
    import numpy as np
    import pandas as pd
    from sklearn.metrics import accuracy_score
    from tensorflow import keras

    from src.data import load_dataset
    from src.evaluation import (
        ModelEvaluation,
        evaluate_model,
        generate_all_figures,
        save_metrics_summary,
    )
    from src.explainability import evaluate_gradcam_suite
    from src.hybrid import (
        build_group_cv_splits,
        run_dual_hybrid_pipeline,
        run_metadata_rf_baseline,
        run_thumbnail_1nn_baseline,
    )
    from src.models import (
        train_custom_cnn,
        train_densenet_two_phase,
        train_efficientnet_two_phase,
    )

    proto_dir = config.output_dir / f"protocol_{protocol}"
    proto_cfg = replace(config, output_dir=proto_dir, protocol=protocol)
    proto_cfg.ensure_output_dirs()
    set_global_seeds(proto_cfg.seed)

    t_start = time.perf_counter()
    logger.info("=" * 78)
    logger.info(
        "BR35H MRI Iteration 2 — Protocol %s | Output=%s | SmokeTest=%s | Pretrained=%s",
        protocol.upper(),
        proto_cfg.output_dir,
        proto_cfg.smoke_test,
        proto_cfg.use_pretrained_weights,
    )
    logger.info("=" * 78)

    # Stage 1: Load dataset with aspect-preserving pad, duplicate audit, & inner-val split
    dataset = load_dataset(
        data_dir=proto_cfg.data_dir,
        image_size=proto_cfg.image_size,
        test_size=proto_cfg.test_size,
        seed=proto_cfg.seed,
        protocol=protocol,
        inner_val_splits=proto_cfg.inner_val_splits,
        max_samples_per_class=proto_cfg.max_samples_per_class,
    )

    stratified_masks = {
        "clean_strict": dataset.test_clean_strict,
        "clean_nearflip": dataset.test_clean_nearflip,
        "contaminated": dataset.test_contaminated,
    }

    # Stage 2: Shortcut baselines (64x64 Thumbnail 1-NN + Metadata-Only RF)
    cv_splits_base = build_group_cv_splits(
        y_train=dataset.y_train,
        groups_train=dataset.groups_train,
        n_splits=min(proto_cfg.cv_folds, 3) if proto_cfg.smoke_test else proto_cfg.cv_folds,
        seed=proto_cfg.seed,
    )
    thumb_1nn = run_thumbnail_1nn_baseline(
        thumbnails_train=dataset.thumbnails_train,
        y_train=dataset.y_train,
        thumbnails_test=dataset.thumbnails_test,
        cv_splits=cv_splits_base,
        seed=proto_cfg.seed,
    )
    meta_rf = run_metadata_rf_baseline(
        metadata_train=dataset.metadata_train,
        y_train=dataset.y_train,
        metadata_test=dataset.metadata_test,
        cv_splits=cv_splits_base,
        n_estimators=50 if proto_cfg.smoke_test else 200,
        seed=proto_cfg.seed,
    )

    # Stage 3: Deep learning models (strictly inner-train / inner-val; ZERO test leakage!)
    X_in_tr, y_in_tr = dataset.X_inner_train, dataset.y_inner_train
    X_in_val, y_in_val = dataset.X_inner_val, dataset.y_inner_val

    cnn_result = train_custom_cnn(
        X_train=X_in_tr,
        y_train=y_in_tr,
        X_val=X_in_val,
        y_val=y_in_val,
        X_test=dataset.X_test,
        y_test=dataset.y_test,
        epochs=proto_cfg.cnn_epochs,
        batch_size=proto_cfg.batch_size,
        learning_rate=proto_cfg.cnn_learning_rate,
        weight_decay=proto_cfg.weight_decay,
        l2_reg=proto_cfg.l2_reg,
        label_smoothing=proto_cfg.label_smoothing,
        early_stopping_patience=proto_cfg.early_stopping_patience,
        reduce_lr_patience=proto_cfg.reduce_lr_patience,
        reduce_lr_factor=proto_cfg.reduce_lr_factor,
        min_lr=proto_cfg.min_lr,
        verbose=verbose,
    )

    effnet_result = train_efficientnet_two_phase(
        X_train=X_in_tr,
        y_train=y_in_tr,
        X_val=X_in_val,
        y_val=y_in_val,
        X_test=dataset.X_test,
        y_test=dataset.y_test,
        phase1_epochs=proto_cfg.effnet_phase1_epochs,
        phase2_epochs=proto_cfg.effnet_phase2_epochs,
        batch_size=proto_cfg.batch_size,
        phase1_lr=proto_cfg.effnet_phase1_lr,
        phase2_lr=proto_cfg.effnet_phase2_lr,
        unfreeze_from=proto_cfg.effnet_unfreeze_from,
        weights=proto_cfg.efficientnet_weights,
        feature_layer_name=proto_cfg.feature_layer_name,
        weight_decay=proto_cfg.weight_decay,
        label_smoothing=proto_cfg.label_smoothing,
        l2_reg=proto_cfg.l2_reg,
        early_stopping_patience=proto_cfg.early_stopping_patience,
        reduce_lr_patience=proto_cfg.reduce_lr_patience,
        reduce_lr_factor=proto_cfg.reduce_lr_factor,
        min_lr=proto_cfg.min_lr,
        verbose=verbose,
    )

    densenet_result = train_densenet_two_phase(
        X_train=X_in_tr,
        y_train=y_in_tr,
        X_val=X_in_val,
        y_val=y_in_val,
        X_test=dataset.X_test,
        y_test=dataset.y_test,
        phase1_epochs=proto_cfg.densenet_phase1_epochs,
        phase2_epochs=proto_cfg.densenet_phase2_epochs,
        batch_size=proto_cfg.batch_size,
        phase1_lr=proto_cfg.densenet_phase1_lr,
        phase2_lr=proto_cfg.densenet_phase2_lr,
        unfreeze_from=proto_cfg.densenet_unfreeze_from,
        weights=proto_cfg.densenet_weights,
        feature_layer_name=proto_cfg.feature_layer_name,
        weight_decay=proto_cfg.weight_decay,
        label_smoothing=proto_cfg.label_smoothing,
        l2_reg=proto_cfg.l2_reg,
        early_stopping_patience=proto_cfg.early_stopping_patience,
        reduce_lr_patience=proto_cfg.reduce_lr_patience,
        reduce_lr_factor=proto_cfg.reduce_lr_factor,
        min_lr=proto_cfg.min_lr,
        verbose=verbose,
    )

    # Stage 4: Dual-Backbone 2-View TTA + 6 Leak-Free Hybrid Models (Group 5-Fold CV on X_train)
    hybrid_results = run_dual_hybrid_pipeline(
        effnet_model=effnet_result.model,
        densenet_model=densenet_result.model,
        X_train=dataset.X_train,
        y_train=dataset.y_train,
        X_test=dataset.X_test,
        groups_train=dataset.groups_train,
        layer_name=proto_cfg.feature_layer_name,
        batch_size=proto_cfg.batch_size,
        use_tta=proto_cfg.use_tta,
        cv_folds=proto_cfg.cv_folds,
        pca_variance=proto_cfg.pca_variance,
        rf_n_estimators=proto_cfg.rf_n_estimators,
        rf_n_jobs=proto_cfg.rf_n_jobs,
        seed=proto_cfg.seed,
        smoke_test=proto_cfg.smoke_test,
    )

    # Stage 5: Grad-CAM Explainability & CAM-in-Brain Parenchyma Audit
    gradcam_summary: Optional[Dict[str, Any]] = None
    if proto_cfg.run_gradcam:
        gradcam_summary = evaluate_gradcam_suite(
            effnet_model=effnet_result.model,
            densenet_model=densenet_result.model,
            X_test=dataset.X_test,
            y_test=dataset.y_test,
            y_pred=hybrid_results.ensemble.y_pred,
            y_prob=hybrid_results.ensemble.y_prob,
            paths_test=dataset.paths_test,
            save_path=proto_cfg.figures_dir / "gradcam_explainability_panel.png",
            max_errors=proto_cfg.gradcam_max_errors,
            dpi=proto_cfg.figure_dpi,
        )

    # Optionally save trained models
    if proto_cfg.save_models:
        import joblib

        cnn_result.model.save(proto_cfg.models_dir / "custom_cnn.keras")
        effnet_result.model.save(proto_cfg.models_dir / "efficientnet_b0.keras")
        densenet_result.model.save(proto_cfg.models_dir / "densenet121.keras")
        for hm in hybrid_results.models:
            joblib.dump(hm.classifier, proto_cfg.models_dir / f"{_slugify_col(hm.name)}.joblib")
        logger.info("Saved trained model artifacts to %s", proto_cfg.models_dir)

    # Stage 6: Comprehensive clinical, calibration, generalization, & stratified evaluation
    evaluations: List[ModelEvaluation] = []
    model_probs: Dict[str, np.ndarray] = {}
    pred_table: Dict[str, Any] = {
        "filename": [Path(p).name for p in dataset.paths_test],
        "y_true": dataset.y_test.astype(np.int32),
        "clean_strict": dataset.test_clean_strict.astype(bool),
        "clean_nearflip": dataset.test_clean_nearflip.astype(bool),
        "contaminated": dataset.test_contaminated.astype(bool),
    }

    for dl_res in (cnn_result, effnet_result, densenet_result):
        tr_acc = (
            float(accuracy_score(y_in_tr, dl_res.y_train_pred))
            if dl_res.y_train_pred is not None
            else None
        )
        val_acc = (
            float(accuracy_score(y_in_val, dl_res.y_val_pred))
            if dl_res.y_val_pred is not None
            else None
        )
        ev = evaluate_model(
            model_name=dl_res.name,
            y_true=dataset.y_test,
            y_pred=dl_res.y_pred,
            y_prob=dl_res.y_prob,
            train_time_seconds=dl_res.train_time_seconds,
            n_bootstrap=proto_cfg.n_bootstrap,
            confidence_level=proto_cfg.confidence_level,
            n_ece_bins=proto_cfg.n_ece_bins,
            seed=proto_cfg.seed,
            train_accuracy=tr_acc,
            inner_val_accuracy=val_acc,
            stratified_masks=stratified_masks,
        )
        evaluations.append(ev)
        model_probs[dl_res.name] = dl_res.y_prob
        slug = _slugify_col(dl_res.name)
        pred_table[f"pred_{slug}"] = dl_res.y_pred
        pred_table[f"prob_{slug}"] = dl_res.y_prob

    for hyb_res in (*hybrid_results.models, thumb_1nn, meta_rf):
        tr_acc = (
            float(accuracy_score(dataset.y_train, hyb_res.y_train_pred))
            if hyb_res.y_train_pred is not None
            else None
        )
        ev = evaluate_model(
            model_name=hyb_res.name,
            y_true=dataset.y_test,
            y_pred=hyb_res.y_pred,
            y_prob=hyb_res.y_prob,
            train_time_seconds=hyb_res.train_time_seconds,
            n_bootstrap=proto_cfg.n_bootstrap,
            confidence_level=proto_cfg.confidence_level,
            n_ece_bins=proto_cfg.n_ece_bins,
            seed=proto_cfg.seed,
            train_accuracy=tr_acc,
            oof_accuracy=hyb_res.oof_accuracy,
            oof_roc_auc=hyb_res.oof_roc_auc,
            stratified_masks=stratified_masks,
        )
        evaluations.append(ev)
        # Keep reliability diagram clean by plotting core models (skip 1-NN binary probs)
        if hyb_res is not thumb_1nn and hyb_res is not meta_rf:
            model_probs[hyb_res.name] = hyb_res.y_prob
        slug = _slugify_col(hyb_res.name)
        pred_table[f"pred_{slug}"] = hyb_res.y_pred
        pred_table[f"prob_{slug}"] = hyb_res.y_prob

    # Save test predictions CSV for reproducibility & significance testing
    preds_csv = proto_cfg.output_dir / "test_predictions.csv"
    pd.DataFrame(pred_table).to_csv(preds_csv, index=False)

    # Optional significance comparison vs Iteration 1 on Protocol A
    iter1_significance: Optional[Dict[str, Any]] = None
    if protocol == "a" and proto_cfg.iter1_predictions_path is not None:
        iter1_significance = _compare_with_iter1(
            iter1_csv=proto_cfg.iter1_predictions_path,
            test_paths=dataset.paths_test,
            y_test=dataset.y_test,
            iter2_pred=hybrid_results.ensemble.y_pred,
            iter2_prob=hybrid_results.ensemble.y_prob,
            n_bootstrap=proto_cfg.n_bootstrap,
            seed=proto_cfg.seed,
        )

    figures = generate_all_figures(
        evaluations=evaluations,
        X_sample=dataset.X_train,
        y_sample=dataset.y_train,
        figures_dir=proto_cfg.figures_dir,
        histories={
            cnn_result.name: (cnn_result.history, None),
            effnet_result.name: (effnet_result.history, effnet_result.phase_split_epoch),
            densenet_result.name: (densenet_result.history, densenet_result.phase_split_epoch),
        },
        model_probs=model_probs,
        y_test=dataset.y_test,
        n_ece_bins=proto_cfg.n_ece_bins,
        dpi=proto_cfg.figure_dpi,
        seed=proto_cfg.seed,
    )
    if gradcam_summary and "panel_path" in gradcam_summary:
        figures["gradcam_explainability_panel"] = Path(gradcam_summary["panel_path"])

    wall_time = time.perf_counter() - t_start
    csv_path, json_path = save_metrics_summary(
        evaluations=evaluations,
        output_dir=proto_cfg.output_dir,
        audit=dataset.audit.to_dict(),
        extra_metadata={
            "protocol": protocol,
            "seed": proto_cfg.seed,
            "smoke_test": proto_cfg.smoke_test,
            "use_pretrained_weights": proto_cfg.use_pretrained_weights,
            "use_tta": proto_cfg.use_tta,
            "effnet_feature_dim": hybrid_results.effnet_feature_dim,
            "densenet_feature_dim": hybrid_results.densenet_feature_dim,
            "fused_feature_dim": hybrid_results.fused_feature_dim,
            "feature_extraction_time_seconds": hybrid_results.extraction_time_seconds,
            "cv_splits_count": hybrid_results.cv_splits_count,
            "hybrid_best_params": {hm.name: hm.best_params for hm in hybrid_results.models},
            "gradcam_summary": gradcam_summary,
            "iter1_significance": iter1_significance,
            "test_predictions_csv": str(preds_csv),
            "protocol_wall_time_seconds": float(wall_time),
            "cnn_metadata": cnn_result.metadata,
            "efficientnet_metadata": effnet_result.metadata,
            "densenet_metadata": densenet_result.metadata,
            "figures": {k: str(v) for k, v in figures.items()},
        },
    )

    summary_df = pd.DataFrame([ev.to_flat_dict() for ev in evaluations])
    display_cols = [
        "Model",
        "Accuracy (%)",
        "Group OOF Acc (%)",
        "F1-Score",
        "ROC-AUC",
        "Brier Score",
        "ECE (15-bin)",
        "Training Time (s)",
    ]
    print("\n" + "=" * 108)
    print(f"ITERATION 2 SUMMARY — PROTOCOL {protocol.upper()} (BR35H Brain Tumor Classification)")
    print("=" * 108)
    print(summary_df[display_cols].to_string(index=False))
    print("=" * 108)
    print(f"Metrics CSV : {csv_path}")
    print(f"Metrics JSON: {json_path}")
    print(f"Figures Dir : {proto_cfg.figures_dir} ({len(figures)} figures at {proto_cfg.figure_dpi} DPI)")
    print(f"Wall Time   : {wall_time:.2f}s")
    print("=" * 108 + "\n")

    # Release Keras session & tensors before next protocol
    keras.backend.clear_session()
    del dataset, cnn_result, effnet_result, densenet_result, hybrid_results
    gc.collect()

    return {
        "protocol": protocol,
        "evaluations": evaluations,
        "csv_path": csv_path,
        "json_path": json_path,
        "predictions_csv": preds_csv,
        "figures": figures,
        "gradcam_summary": gradcam_summary,
        "wall_time_seconds": float(wall_time),
    }


def run_pipeline(config: PipelineConfig, verbose: int = 1) -> Dict[str, Any]:
    """Execute the Iteration 2 pipeline across requested protocol(s): 'a', 'b', or 'both'."""
    import pandas as pd

    pipeline_start = time.perf_counter()
    config.output_dir.mkdir(parents=True, exist_ok=True)
    set_global_seeds(config.seed)
    gpus = configure_gpu()
    policy = configure_mixed_precision(enable=config.use_mixed_precision)

    protocols = ["a", "b"] if config.protocol == "both" else [config.protocol]
    results_by_protocol: Dict[str, Dict[str, Any]] = {}

    for proto in protocols:
        results_by_protocol[proto] = run_single_protocol(config, protocol=proto, verbose=verbose)

    # Write combined cross-protocol summary table at root output_dir
    combined_rows: List[Dict[str, Any]] = []
    for proto, res in results_by_protocol.items():
        for ev in res["evaluations"]:
            row = ev.to_flat_dict()
            row["Protocol"] = proto.upper()
            combined_rows.append(row)

    combined_csv = config.output_dir / "cross_protocol_summary.csv"
    combined_json = config.output_dir / "cross_protocol_summary.json"
    pd.DataFrame(combined_rows).to_csv(combined_csv, index=False)

    total_wall = time.perf_counter() - pipeline_start
    with combined_json.open("w", encoding="utf-8") as fh:
        json.dump(
            {
                "protocols_run": [p.upper() for p in protocols],
                "gpus_detected": gpus,
                "mixed_precision_policy": policy,
                "total_wall_time_seconds": float(total_wall),
                "results": {
                    proto: {
                        "csv_path": str(res["csv_path"]),
                        "json_path": str(res["json_path"]),
                        "predictions_csv": str(res["predictions_csv"]),
                        "wall_time_seconds": res["wall_time_seconds"],
                    }
                    for proto, res in results_by_protocol.items()
                },
            },
            fh,
            indent=2,
        )

    logger.info(
        "Iteration 2 pipeline complete in %.2fs. Cross-protocol summary: %s",
        total_wall,
        combined_csv,
    )
    return {
        "protocols": results_by_protocol,
        "combined_csv": combined_csv,
        "combined_json": combined_json,
        "total_wall_time_seconds": float(total_wall),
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
