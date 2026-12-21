"""Clinical evaluation metrics, efficiency profiling, exact McNemar tests, and 300 DPI figures.

Produces:
    - Full diagnostic metrics with 95% bootstrap confidence intervals.
    - Complete End-to-End Efficiency, Latency, Model Size, and Memory Profiling:
      ``backbone_train_s``, ``feat_extract_train_s``, ``feat_extract_test_s``,
      ``classifier_fit_s``, ``total_e2e_train_s``, ``inference_ms_per_img_bs1``,
      ``inference_ms_per_img_bs32``, ``total_params``, ``trainable_params``,
      ``classifier_complexity``, ``disk_size_mb``, and ``peak_memory_mb``.
    - Exact McNemar's test (``scipy.stats.binomtest``) pairwise matrix.
    - Publication-grade 300 DPI figures and unified ``results_review/`` exports
      (CSV + JSON + ``hyperparameters.json`` + ``duplicate_audit.json``).
"""

from __future__ import annotations

import json
import logging
import re
import tempfile
import time
import tracemalloc
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import binomtest
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from config import CLASS_NAMES, DEFAULT_SEED, MODEL_NAME_HYBRID_SVM

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Dataclasses: Clinical Evaluation, Efficiency Profile, Exact McNemar Test
# ---------------------------------------------------------------------------


@dataclass
class ModelEvaluation:
    """Comprehensive diagnostic and computational evaluation for one model."""

    model_name: str
    accuracy: float
    accuracy_pct: float
    precision: float
    recall: float
    specificity: float
    f1_score: float
    roc_auc: float
    accuracy_ci_low: float
    accuracy_ci_high: float
    auc_ci_low: float
    auc_ci_high: float
    train_time_seconds: float
    tn: int
    fp: int
    fn: int
    tp: int
    cm: np.ndarray
    fpr: np.ndarray
    tpr: np.ndarray

    def to_flat_dict(self) -> Dict[str, Any]:
        return {
            "Model": self.model_name,
            "Accuracy (%)": round(self.accuracy_pct, 2),
            "Accuracy_CI95_Low (%)": round(self.accuracy_ci_low * 100.0, 2),
            "Accuracy_CI95_High (%)": round(self.accuracy_ci_high * 100.0, 2),
            "Precision": round(self.precision, 4),
            "Recall (Sensitivity)": round(self.recall, 4),
            "Specificity": round(self.specificity, 4),
            "F1-Score": round(self.f1_score, 4),
            "ROC-AUC": round(self.roc_auc, 4),
            "AUC_CI95_Low": round(self.auc_ci_low, 4),
            "AUC_CI95_High": round(self.auc_ci_high, 4),
            "Training Time (s)": round(self.train_time_seconds, 2),
            "TN": self.tn,
            "FP": self.fp,
            "FN": self.fn,
            "TP": self.tp,
        }

    def to_nested_dict(self) -> Dict[str, Any]:
        return {
            "model_name": self.model_name,
            "accuracy": float(self.accuracy),
            "accuracy_pct": float(self.accuracy_pct),
            "accuracy_ci95": [float(self.accuracy_ci_low), float(self.accuracy_ci_high)],
            "precision": float(self.precision),
            "recall_sensitivity": float(self.recall),
            "specificity": float(self.specificity),
            "f1_score": float(self.f1_score),
            "roc_auc": float(self.roc_auc),
            "roc_auc_ci95": [float(self.auc_ci_low), float(self.auc_ci_high)],
            "train_time_seconds": float(self.train_time_seconds),
            "confusion_matrix": {
                "tn": int(self.tn),
                "fp": int(self.fp),
                "fn": int(self.fn),
                "tp": int(self.tp),
                "matrix": self.cm.tolist(),
            },
        }


@dataclass
class EfficiencyProfile:
    """Complete end-to-end training, inference latency, size, and memory profile."""

    model_name: str
    backbone_train_s: float
    feat_extract_train_s: float
    feat_extract_test_s: float
    classifier_fit_s: float
    total_e2e_train_s: float
    inference_ms_per_img_bs1: float
    inference_ms_per_img_bs32: float
    total_params: int
    trainable_params: int
    classifier_complexity: str
    disk_size_mb: float
    peak_memory_mb: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "Model": self.model_name,
            "backbone_train_s": round(self.backbone_train_s, 3),
            "feat_extract_train_s": round(self.feat_extract_train_s, 3),
            "feat_extract_test_s": round(self.feat_extract_test_s, 3),
            "classifier_fit_s": round(self.classifier_fit_s, 3),
            "total_e2e_train_s": round(self.total_e2e_train_s, 3),
            "inference_ms_per_img_bs1": round(self.inference_ms_per_img_bs1, 3),
            "inference_ms_per_img_bs32": round(self.inference_ms_per_img_bs32, 3),
            "total_params": int(self.total_params),
            "trainable_params": int(self.trainable_params),
            "classifier_complexity": self.classifier_complexity,
            "disk_size_mb": round(self.disk_size_mb, 3),
            "peak_memory_mb": round(self.peak_memory_mb, 2),
        }


@dataclass
class McNemarResult:
    """Exact binomial McNemar's test comparing two paired models on identical test samples."""

    reference_model: str
    compared_model: str
    b: int  # reference correct, compared wrong
    c: int  # reference wrong, compared correct
    n_discordant: int
    p_value: float
    significant_005: bool

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _slugify(name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", name.strip().lower()).strip("_")
    return slug or "model"


# ---------------------------------------------------------------------------
# Efficiency, Latency, Disk Size & Peak Memory Profiling
# ---------------------------------------------------------------------------


def _get_peak_memory_mb() -> float:
    """Measure process RSS (via psutil if installed) + optional TF GPU peak memory (MB)."""
    ram_mb = 0.0
    try:
        import psutil

        ram_mb = psutil.Process().memory_info().rss / (1024.0 * 1024.0)
    except Exception:
        if tracemalloc.is_tracing():
            _, peak = tracemalloc.get_traced_memory()
            ram_mb = peak / (1024.0 * 1024.0)

    gpu_mb = 0.0
    try:
        import tensorflow as tf

        gpus = tf.config.list_physical_devices("GPU")
        if gpus:
            info = tf.config.experimental.get_memory_info("GPU:0")
            gpu_mb = float(info.get("peak", 0)) / (1024.0 * 1024.0)
    except Exception:
        pass

    return float(max(ram_mb, gpu_mb))


def _count_keras_params(model: Any) -> Tuple[int, int]:
    """Return ``(total_params, trainable_params)`` for a Keras model."""
    total = int(model.count_params())
    trainable = int(sum(int(np.prod(w.shape)) for w in model.trainable_weights))
    return total, trainable


def _measure_keras_disk_mb(model: Any) -> float:
    """Serialize Keras model to a temporary ``.keras`` file and return size in MB."""
    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "model.keras"
        model.save(path)
        return float(path.stat().st_size / (1024.0 * 1024.0))


def _measure_joblib_disk_mb(*objects: Any) -> float:
    """Serialize sklearn/joblib objects to temporary ``.joblib`` files and return total MB."""
    total_bytes = 0
    with tempfile.TemporaryDirectory() as tmpdir:
        for idx, obj in enumerate(objects):
            path = Path(tmpdir) / f"obj_{idx}.joblib"
            joblib.dump(obj, path)
            total_bytes += path.stat().st_size
    return float(total_bytes / (1024.0 * 1024.0))


def _describe_classifier_complexity(classifier: Any) -> str:
    """Human-readable complexity string for SVM or Random Forest classifiers."""
    if hasattr(classifier, "support_vectors_"):
        n_sv = int(len(classifier.support_vectors_))
        return f"{n_sv} support vectors"
    if hasattr(classifier, "estimators_"):
        n_trees = len(classifier.estimators_)
        n_nodes = sum(int(est.tree_.node_count) for est in classifier.estimators_)
        return f"{n_trees} trees / {n_nodes} nodes"
    return type(classifier).__name__


def profile_dl_model(
    model_name: str,
    model: Any,
    X_sample: np.ndarray,
    backbone_train_s: float,
    n_bs1_runs: int = 8,
    batch_size: int = 32,
) -> EfficiencyProfile:
    """Profile an end-to-end deep learning model (latency BS=1 & BS=32, params, disk, memory)."""
    total_params, trainable_params = _count_keras_params(model)
    disk_mb = _measure_keras_disk_mb(model)

    # Warmup
    single_img = X_sample[:1]
    _ = model.predict(single_img, batch_size=1, verbose=0)

    # BS=1 latency (ms/img)
    n_runs = max(1, min(n_bs1_runs, len(X_sample)))
    t0 = time.perf_counter()
    for i in range(n_runs):
        _ = model.predict(X_sample[i : i + 1], batch_size=1, verbose=0)
    bs1_ms = 1000.0 * (time.perf_counter() - t0) / n_runs

    # BS=32 latency (ms/img)
    batch_slice = X_sample[: min(batch_size, len(X_sample))]
    t1 = time.perf_counter()
    _ = model.predict(batch_slice, batch_size=batch_size, verbose=0)
    bs32_ms = 1000.0 * (time.perf_counter() - t1) / max(1, len(batch_slice))

    peak_mem = _get_peak_memory_mb()

    return EfficiencyProfile(
        model_name=model_name,
        backbone_train_s=float(backbone_train_s),
        feat_extract_train_s=0.0,
        feat_extract_test_s=0.0,
        classifier_fit_s=0.0,
        total_e2e_train_s=float(backbone_train_s),
        inference_ms_per_img_bs1=float(bs1_ms),
        inference_ms_per_img_bs32=float(bs32_ms),
        total_params=total_params,
        trainable_params=trainable_params,
        classifier_complexity="N/A (End-to-End)",
        disk_size_mb=disk_mb,
        peak_memory_mb=peak_mem,
    )


def profile_hybrid_model(
    model_name: str,
    feature_extractor: Any,
    scaler: Any,
    classifier: Any,
    X_sample: np.ndarray,
    backbone_train_s: float,
    feat_extract_train_s: float,
    feat_extract_test_s: float,
    classifier_fit_s: float,
    n_bs1_runs: int = 8,
    batch_size: int = 32,
) -> EfficiencyProfile:
    """Profile a hybrid model end-to-end (extractor + scaler + classifier)."""
    total_params, trainable_params = _count_keras_params(feature_extractor)
    disk_mb = _measure_keras_disk_mb(feature_extractor) + _measure_joblib_disk_mb(
        scaler, classifier
    )
    complexity = _describe_classifier_complexity(classifier)

    # Warmup end-to-end
    f0 = feature_extractor.predict(X_sample[:1], batch_size=1, verbose=0)
    _ = classifier.predict_proba(scaler.transform(f0))

    # BS=1 end-to-end latency (ms/img)
    n_runs = max(1, min(n_bs1_runs, len(X_sample)))
    t0 = time.perf_counter()
    for i in range(n_runs):
        feat = feature_extractor.predict(X_sample[i : i + 1], batch_size=1, verbose=0)
        _ = classifier.predict_proba(scaler.transform(feat))
    bs1_ms = 1000.0 * (time.perf_counter() - t0) / n_runs

    # BS=32 end-to-end latency (ms/img)
    batch_slice = X_sample[: min(batch_size, len(X_sample))]
    t1 = time.perf_counter()
    feats = feature_extractor.predict(batch_slice, batch_size=batch_size, verbose=0)
    _ = classifier.predict_proba(scaler.transform(feats))
    bs32_ms = 1000.0 * (time.perf_counter() - t1) / max(1, len(batch_slice))

    peak_mem = _get_peak_memory_mb()
    total_e2e_train = float(backbone_train_s + feat_extract_train_s + classifier_fit_s)

    return EfficiencyProfile(
        model_name=model_name,
        backbone_train_s=float(backbone_train_s),
        feat_extract_train_s=float(feat_extract_train_s),
        feat_extract_test_s=float(feat_extract_test_s),
        classifier_fit_s=float(classifier_fit_s),
        total_e2e_train_s=total_e2e_train,
        inference_ms_per_img_bs1=float(bs1_ms),
        inference_ms_per_img_bs32=float(bs32_ms),
        total_params=total_params,
        trainable_params=trainable_params,
        classifier_complexity=complexity,
        disk_size_mb=float(disk_mb),
        peak_memory_mb=peak_mem,
    )


# ---------------------------------------------------------------------------
# Exact McNemar's Test (scipy.stats.binomtest)
# ---------------------------------------------------------------------------


def compute_mcnemar_exact(
    y_true: np.ndarray,
    y_pred_ref: np.ndarray,
    y_pred_other: np.ndarray,
    ref_name: str,
    other_name: str,
) -> McNemarResult:
    """Compute exact two-sided McNemar's test using ``scipy.stats.binomtest``."""
    yt = np.asarray(y_true, dtype=np.int32).reshape(-1)
    pr = np.asarray(y_pred_ref, dtype=np.int32).reshape(-1)
    po = np.asarray(y_pred_other, dtype=np.int32).reshape(-1)

    ref_correct = pr == yt
    other_correct = po == yt

    b = int(np.sum(ref_correct & (~other_correct)))
    c = int(np.sum((~ref_correct) & other_correct))
    n_disc = b + c

    if n_disc == 0:
        p_val = 1.0
    else:
        p_val = float(binomtest(k=min(b, c), n=n_disc, p=0.5, alternative="two-sided").pvalue)

    return McNemarResult(
        reference_model=ref_name,
        compared_model=other_name,
        b=b,
        c=c,
        n_discordant=n_disc,
        p_value=p_val,
        significant_005=bool(p_val < 0.05),
    )


def compute_mcnemar_matrix(
    y_true: np.ndarray,
    predictions_by_model: Dict[str, np.ndarray],
    reference_model: str = MODEL_NAME_HYBRID_SVM,
) -> List[McNemarResult]:
    """Compare *reference_model* against every other model via exact McNemar's test."""
    if reference_model not in predictions_by_model:
        raise KeyError(f"Reference model {reference_model!r} not in predictions_by_model.")

    y_pred_ref = predictions_by_model[reference_model]
    results: List[McNemarResult] = []
    for other_name, y_pred_other in predictions_by_model.items():
        if other_name == reference_model:
            continue
        res = compute_mcnemar_exact(
            y_true=y_true,
            y_pred_ref=y_pred_ref,
            y_pred_other=y_pred_other,
            ref_name=reference_model,
            other_name=other_name,
        )
        logger.info(
            "[McNemar] %s vs %s: b=%d, c=%d, p=%.6f (sig@0.05=%s)",
            reference_model,
            other_name,
            res.b,
            res.c,
            res.p_value,
            res.significant_005,
        )
        results.append(res)
    return results


# ---------------------------------------------------------------------------
# Bootstrap CIs & Diagnostic Evaluation
# ---------------------------------------------------------------------------


def compute_bootstrap_ci(
    y_true: np.ndarray,
    y_estimate: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_bootstrap: int = 1000,
    confidence_level: float = 0.95,
    seed: int = DEFAULT_SEED,
) -> Tuple[float, float]:
    """Compute percentile bootstrap confidence intervals for a binary classification metric."""
    y_true_arr = np.asarray(y_true)
    y_est_arr = np.asarray(y_estimate)
    n_samples = len(y_true_arr)

    if n_samples == 0 or len(np.unique(y_true_arr)) < 2:
        point = float(metric_fn(y_true_arr, y_est_arr)) if n_samples > 0 else float("nan")
        return point, point

    rng = np.random.default_rng(seed)
    scores: List[float] = []

    for _ in range(max(1, n_bootstrap)):
        indices = rng.integers(0, n_samples, size=n_samples)
        y_t_sample = y_true_arr[indices]
        if len(np.unique(y_t_sample)) < 2:
            continue
        try:
            score = float(metric_fn(y_t_sample, y_est_arr[indices]))
        except ValueError:
            continue
        if np.isfinite(score):
            scores.append(score)

    if not scores:
        point = float(metric_fn(y_true_arr, y_est_arr))
        return point, point

    alpha = 1.0 - confidence_level
    ci_low = float(np.percentile(scores, 100.0 * (alpha / 2.0)))
    ci_high = float(np.percentile(scores, 100.0 * (1.0 - alpha / 2.0)))
    return ci_low, ci_high


def evaluate_model(
    model_name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    train_time_seconds: float,
    n_bootstrap: int = 1000,
    confidence_level: float = 0.95,
    seed: int = DEFAULT_SEED,
) -> ModelEvaluation:
    """Compute full clinical metrics, ROC curve coordinates, and 95% bootstrap CIs."""
    y_true_arr = np.asarray(y_true, dtype=np.int32).reshape(-1)
    y_pred_arr = np.asarray(y_pred, dtype=np.int32).reshape(-1)
    y_prob_arr = np.asarray(y_prob, dtype=np.float64).reshape(-1)

    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    acc = float(accuracy_score(y_true_arr, y_pred_arr))
    prec = float(precision_score(y_true_arr, y_pred_arr, zero_division=0))
    rec = float(recall_score(y_true_arr, y_pred_arr, zero_division=0))
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    f1 = float(f1_score(y_true_arr, y_pred_arr, zero_division=0))

    if len(np.unique(y_true_arr)) >= 2:
        auc_val = float(roc_auc_score(y_true_arr, y_prob_arr))
        fpr, tpr, _ = roc_curve(y_true_arr, y_prob_arr)
    else:
        auc_val = float("nan")
        fpr = np.array([0.0, 1.0], dtype=np.float64)
        tpr = np.array([0.0, 1.0], dtype=np.float64)

    acc_ci_low, acc_ci_high = compute_bootstrap_ci(
        y_true_arr,
        y_pred_arr,
        metric_fn=accuracy_score,
        n_bootstrap=n_bootstrap,
        confidence_level=confidence_level,
        seed=seed,
    )

    if np.isfinite(auc_val):
        auc_ci_low, auc_ci_high = compute_bootstrap_ci(
            y_true_arr,
            y_prob_arr,
            metric_fn=roc_auc_score,
            n_bootstrap=n_bootstrap,
            confidence_level=confidence_level,
            seed=seed + 1,
        )
    else:
        auc_ci_low, auc_ci_high = float("nan"), float("nan")

    evaluation = ModelEvaluation(
        model_name=model_name,
        accuracy=acc,
        accuracy_pct=acc * 100.0,
        precision=prec,
        recall=rec,
        specificity=spec,
        f1_score=f1,
        roc_auc=auc_val,
        accuracy_ci_low=acc_ci_low,
        accuracy_ci_high=acc_ci_high,
        auc_ci_low=auc_ci_low,
        auc_ci_high=auc_ci_high,
        train_time_seconds=float(train_time_seconds),
        tn=tn,
        fp=fp,
        fn=fn,
        tp=tp,
        cm=cm,
        fpr=fpr,
        tpr=tpr,
    )

    logger.info(
        "[%s] Acc=%.2f%% (95%% CI: %.2f%%-%.2f%%) | Prec=%.4f | Rec=%.4f | Spec=%.4f | "
        "F1=%.4f | AUC=%.4f | Time=%.2fs",
        model_name,
        evaluation.accuracy_pct,
        evaluation.accuracy_ci_low * 100.0,
        evaluation.accuracy_ci_high * 100.0,
        evaluation.precision,
        evaluation.recall,
        evaluation.specificity,
        evaluation.f1_score,
        evaluation.roc_auc,
        evaluation.train_time_seconds,
    )
    return evaluation


# ---------------------------------------------------------------------------
# 300 DPI Publication Figures
# ---------------------------------------------------------------------------


def plot_sample_mri_grid(
    X: np.ndarray,
    y: np.ndarray,
    save_path: Union[str, Path],
    samples_per_class: int = 4,
    class_names: Tuple[str, str] = CLASS_NAMES,
    dpi: int = 300,
    seed: int = DEFAULT_SEED,
) -> Path:
    """Plot a 2-row grid of representative Healthy (row 0) and Tumor (row 1) MRI scans."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    y_arr = np.asarray(y, dtype=np.int32).reshape(-1)
    healthy_idx = np.where(y_arr == 0)[0]
    tumor_idx = np.where(y_arr == 1)[0]

    n_cols = max(1, min(samples_per_class, len(healthy_idx), len(tumor_idx)))
    chosen_healthy = rng.choice(healthy_idx, size=n_cols, replace=False)
    chosen_tumor = rng.choice(tumor_idx, size=n_cols, replace=False)

    fig, axes = plt.subplots(2, n_cols, figsize=(3.2 * n_cols, 6.6))
    if n_cols == 1:
        axes = np.asarray(axes).reshape(2, 1)

    for row_idx, (indices, label_text) in enumerate(
        [(chosen_healthy, f"{class_names[0]} (no)"), (chosen_tumor, f"{class_names[1]} (yes)")]
    ):
        for col_idx, sample_idx in enumerate(indices):
            ax = axes[row_idx, col_idx]
            img = X[sample_idx]
            display_img = (
                np.clip(img * 255.0, 0, 255).astype(np.uint8)
                if img.max() <= 1.0
                else np.clip(img, 0, 255).astype(np.uint8)
            )
            ax.imshow(display_img)
            ax.set_title(f"{label_text} #{col_idx + 1}", fontsize=11, fontweight="bold")
            ax.axis("off")

    fig.suptitle(
        "BR35H Brain MRI Dataset: Representative Healthy vs. Tumor Scans",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return save_path


def plot_confusion_matrix(
    evaluation: ModelEvaluation,
    save_path: Union[str, Path],
    class_names: Tuple[str, str] = CLASS_NAMES,
    dpi: int = 300,
) -> Path:
    """Plot a publication-grade confusion matrix using ``Blues`` colormap."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    cm = evaluation.cm
    total = int(cm.sum())
    annot_labels = np.empty_like(cm, dtype=object)
    for r in range(cm.shape[0]):
        for c in range(cm.shape[1]):
            pct = (100.0 * cm[r, c] / total) if total > 0 else 0.0
            annot_labels[r, c] = f"{cm[r, c]}\n({pct:.1f}%)"

    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    sns.heatmap(
        cm,
        annot=annot_labels,
        fmt="",
        cmap="Blues",
        cbar=True,
        square=True,
        xticklabels=list(class_names),
        yticklabels=list(class_names),
        annot_kws={"size": 13, "weight": "bold"},
        linewidths=0.8,
        linecolor="#d0d7de",
        ax=ax,
    )
    ax.set_xlabel("Predicted Diagnosis", fontsize=12, fontweight="bold", labelpad=8)
    ax.set_ylabel("True Diagnosis", fontsize=12, fontweight="bold", labelpad=8)
    ax.set_title(
        f"Confusion Matrix — {evaluation.model_name}\n"
        f"(Accuracy: {evaluation.accuracy_pct:.2f}% | F1: {evaluation.f1_score:.4f})",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax.tick_params(axis="both", labelsize=11)

    plt.tight_layout()
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return save_path


def plot_roc_curve(
    evaluation: ModelEvaluation,
    save_path: Union[str, Path],
    dpi: int = 300,
) -> Path:
    """Plot an individual model ROC curve."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    ax.plot(
        evaluation.fpr,
        evaluation.tpr,
        color="darkorange",
        lw=2.5,
        label=f"ROC Curve (AUC = {evaluation.roc_auc:.4f})",
    )
    ax.plot(
        [0.0, 1.0],
        [0.0, 1.0],
        color="navy",
        lw=1.8,
        linestyle="--",
        label="Random Classifier (AUC = 0.5000)",
    )
    ax.set_xlim([-0.01, 1.01])
    ax.set_ylim([-0.01, 1.03])
    ax.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=12, fontweight="bold")
    ax.set_ylabel("True Positive Rate (Sensitivity)", fontsize=12, fontweight="bold")
    ax.set_title(f"ROC Curve — {evaluation.model_name}", fontsize=13, fontweight="bold", pad=10)
    ax.legend(loc="lower right", fontsize=10.5, frameon=True)
    ax.grid(True, linestyle=":", alpha=0.5)

    plt.tight_layout()
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return save_path


def plot_combined_roc_curves(
    evaluations: Sequence[ModelEvaluation],
    save_path: Union[str, Path],
    dpi: int = 300,
) -> Path:
    """Plot an overlaid ROC curve comparison across all evaluated models."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    palette = ["#1f77b4", "#8c564b", "#e377c2", "#17becf", "#2ca02c", "#9467bd", "#ff7f0e"]
    line_styles = ["-", "--", "-.", ":", "-", "--", "-"]

    fig, ax = plt.subplots(figsize=(8.0, 6.4))
    for idx, ev in enumerate(evaluations):
        ax.plot(
            ev.fpr,
            ev.tpr,
            color=palette[idx % len(palette)],
            linestyle=line_styles[idx % len(line_styles)],
            lw=2.2,
            label=f"{ev.model_name} (AUC = {ev.roc_auc:.4f})",
        )

    ax.plot(
        [0.0, 1.0],
        [0.0, 1.0],
        color="navy",
        lw=1.5,
        linestyle="--",
        label="Random Chance (AUC = 0.5000)",
    )
    ax.set_xlim([-0.01, 1.01])
    ax.set_ylim([-0.01, 1.03])
    ax.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=12, fontweight="bold")
    ax.set_ylabel("True Positive Rate (Sensitivity)", fontsize=12, fontweight="bold")
    ax.set_title(
        "Same-Split Comparative ROC Curves (7 Deep Learning & Hybrid Architectures)",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax.legend(loc="lower right", fontsize=9.8, frameon=True)
    ax.grid(True, linestyle=":", alpha=0.5)

    plt.tight_layout()
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return save_path


def plot_accuracy_vs_time(
    evaluations: Sequence[ModelEvaluation],
    save_path: Union[str, Path],
    dpi: int = 300,
) -> Path:
    """Plot dual-axis Accuracy (%) bars vs. End-to-End Training Time (Seconds)."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    names = [ev.model_name for ev in evaluations]
    accuracies = [ev.accuracy_pct for ev in evaluations]
    times = [ev.train_time_seconds for ev in evaluations]
    x_pos = np.arange(len(names))

    fig, ax1 = plt.subplots(figsize=(10.5, 5.8))
    bar_color = "#2e8b57"
    bars = ax1.bar(
        x_pos,
        accuracies,
        width=0.52,
        color=bar_color,
        alpha=0.85,
        edgecolor="#1e5c3a",
        linewidth=1.1,
        label="Classification Accuracy (%)",
        zorder=2,
    )
    ax1.set_ylabel("Classification Accuracy (%)", color=bar_color, fontsize=12, fontweight="bold")
    ax1.tick_params(axis="y", labelcolor=bar_color, labelsize=11)
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(names, fontsize=10, fontweight="bold", rotation=18, ha="right")
    min_acc = min(accuracies) if accuracies else 0.0
    ax1.set_ylim(max(0.0, min(80.0, min_acc - 5.0)), 103.0)
    ax1.grid(axis="y", linestyle=":", alpha=0.5, zorder=1)

    for bar, acc_val in zip(bars, accuracies):
        ax1.annotate(
            f"{acc_val:.2f}%",
            xy=(bar.get_x() + bar.get_width() / 2.0, acc_val),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
            color="#1b4d32",
        )

    ax2 = ax1.twinx()
    line_color = "#d62728"
    line = ax2.plot(
        x_pos,
        times,
        color=line_color,
        marker="o",
        markersize=7,
        linewidth=2.2,
        linestyle="--",
        label="End-to-End Training Time (s)",
        zorder=4,
    )
    ax2.set_ylabel("End-to-End Training Time (s)", color=line_color, fontsize=12, fontweight="bold")
    ax2.tick_params(axis="y", labelcolor=line_color, labelsize=11)
    max_time = max(times) if times else 1.0
    ax2.set_ylim(0.0, max(1.0, max_time * 1.18))

    ax1.set_title(
        "Same-Split Accuracy (%) vs. End-to-End Training Time (s)",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )
    handles = [bars] + line
    ax1.legend(handles, [h.get_label() for h in handles], loc="upper right", fontsize=10)

    plt.tight_layout()
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return save_path


def plot_training_history(
    history: Dict[str, List[float]],
    model_name: str,
    save_path: Union[str, Path],
    phase_split_epoch: Optional[int] = None,
    dpi: int = 300,
) -> Path:
    """Plot training/validation accuracy and loss curves."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    loss = history.get("loss", [])
    val_loss = history.get("val_loss", [])
    acc = history.get("accuracy", [])
    val_acc = history.get("val_accuracy", [])
    epochs = list(range(1, len(loss) + 1))

    fig, (ax_acc, ax_loss) = plt.subplots(1, 2, figsize=(11.5, 4.6))
    if acc:
        ax_acc.plot(epochs, acc, label="Train Accuracy", lw=2.0, color="#1f77b4")
    if val_acc:
        ax_acc.plot(epochs, val_acc, label="Val Accuracy", lw=2.0, color="#ff7f0e")
    ax_acc.set_title(f"{model_name} — Accuracy", fontsize=12, fontweight="bold")
    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylabel("Accuracy")
    ax_acc.grid(True, linestyle=":", alpha=0.5)

    if loss:
        ax_loss.plot(epochs, loss, label="Train Loss", lw=2.0, color="#1f77b4")
    if val_loss:
        ax_loss.plot(epochs, val_loss, label="Val Loss", lw=2.0, color="#ff7f0e")
    ax_loss.set_title(f"{model_name} — Binary Cross-Entropy Loss", fontsize=12, fontweight="bold")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Loss")
    ax_loss.grid(True, linestyle=":", alpha=0.5)

    if phase_split_epoch is not None and 0 < phase_split_epoch < len(epochs):
        for ax in (ax_acc, ax_loss):
            ax.axvline(
                x=phase_split_epoch + 0.5,
                color="crimson",
                linestyle="--",
                lw=1.5,
                label="Phase 2 Fine-Tuning",
            )

    ax_acc.legend(loc="lower right", fontsize=9.5)
    ax_loss.legend(loc="upper right", fontsize=9.5)
    plt.tight_layout()
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return save_path


def plot_efficiency_pareto(
    evaluations: Sequence[ModelEvaluation],
    profiles: Sequence[EfficiencyProfile],
    save_path: Union[str, Path],
    dpi: int = 300,
) -> Path:
    """Plot Accuracy vs Single-Image Inference Latency (bubble size = Disk Size MB)."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    eval_map = {ev.model_name: ev for ev in evaluations}
    fig, ax = plt.subplots(figsize=(8.2, 5.8))

    for prof in profiles:
        ev = eval_map.get(prof.model_name)
        if ev is None:
            continue
        size = max(60.0, prof.disk_size_mb * 10.0)
        ax.scatter(
            prof.inference_ms_per_img_bs1,
            ev.accuracy_pct,
            s=size,
            alpha=0.75,
            edgecolors="black",
            linewidths=1.0,
        )
        ax.annotate(
            f"{prof.model_name}\n({prof.disk_size_mb:.1f} MB)",
            (prof.inference_ms_per_img_bs1, ev.accuracy_pct),
            xytext=(6, 4),
            textcoords="offset points",
            fontsize=9,
            fontweight="bold",
        )

    ax.set_xlabel("Single-Image Inference Latency (ms/img, BS=1)", fontsize=11.5, fontweight="bold")
    ax.set_ylabel("Locked Test Accuracy (%)", fontsize=11.5, fontweight="bold")
    ax.set_title(
        "Deployment Pareto: Accuracy vs. Latency & Disk Footprint",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax.grid(True, linestyle=":", alpha=0.5)
    plt.tight_layout()
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return save_path


def plot_cv_comparison(
    cv_summaries: Sequence[Any],
    save_path: Union[str, Path],
    dpi: int = 300,
) -> Path:
    """Plot 5-Fold Stratified vs. Group-Disjoint CV Accuracy (Mean ± SD)."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    labels = [f"{s.model_name}\n({s.cv_strategy})" for s in cv_summaries]
    means = [s.accuracy_mean * 100.0 for s in cv_summaries]
    stds = [s.accuracy_std * 100.0 for s in cv_summaries]
    x = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    colors = ["#1f77b4" if "Group" not in s.cv_strategy else "#ff7f0e" for s in cv_summaries]
    ax.bar(x, means, yerr=stds, capsize=6, color=colors, alpha=0.85, edgecolor="black")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5, fontweight="bold")
    ax.set_ylabel("5-Fold CV Accuracy (% ± SD)", fontsize=11.5, fontweight="bold")
    ax.set_title(
        "5-Fold Stratified vs. Group-Disjoint Cross-Validation",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax.set_ylim(0.0, 105.0)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    plt.tight_layout()
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return save_path


def generate_all_figures(
    evaluations: Sequence[ModelEvaluation],
    X_sample: np.ndarray,
    y_sample: np.ndarray,
    figures_dir: Union[str, Path],
    histories: Optional[Dict[str, Tuple[Dict[str, List[float]], Optional[int]]]] = None,
    profiles: Optional[Sequence[EfficiencyProfile]] = None,
    cv_summaries: Optional[Sequence[Any]] = None,
    dpi: int = 300,
    seed: int = DEFAULT_SEED,
) -> Dict[str, Path]:
    """Generate and save the full publication figure suite (300 DPI) into *figures_dir*."""
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    saved: Dict[str, Path] = {}

    saved["sample_mri_grid"] = plot_sample_mri_grid(
        X_sample,
        y_sample,
        save_path=figures_dir / "sample_mri_grid.png",
        dpi=dpi,
        seed=seed,
    )

    for ev in evaluations:
        slug = _slugify(ev.model_name)
        saved[f"cm_{slug}"] = plot_confusion_matrix(
            ev, save_path=figures_dir / f"cm_{slug}.png", dpi=dpi
        )
        saved[f"roc_{slug}"] = plot_roc_curve(
            ev, save_path=figures_dir / f"roc_{slug}.png", dpi=dpi
        )

    saved["roc_comparison_all_models"] = plot_combined_roc_curves(
        evaluations,
        save_path=figures_dir / "roc_comparison_all_models.png",
        dpi=dpi,
    )
    saved["accuracy_vs_compute_time"] = plot_accuracy_vs_time(
        evaluations,
        save_path=figures_dir / "accuracy_vs_compute_time.png",
        dpi=dpi,
    )

    if profiles:
        saved["efficiency_latency_size_pareto"] = plot_efficiency_pareto(
            evaluations=evaluations,
            profiles=profiles,
            save_path=figures_dir / "efficiency_latency_size_pareto.png",
            dpi=dpi,
        )

    if cv_summaries:
        saved["cv_5fold_stratified_vs_group"] = plot_cv_comparison(
            cv_summaries=cv_summaries,
            save_path=figures_dir / "cv_5fold_stratified_vs_group.png",
            dpi=dpi,
        )

    if histories:
        for model_name, (hist_dict, split_epoch) in histories.items():
            if hist_dict and hist_dict.get("loss"):
                slug = _slugify(model_name)
                saved[f"history_{slug}"] = plot_training_history(
                    history=hist_dict,
                    model_name=model_name,
                    save_path=figures_dir / f"history_{slug}.png",
                    phase_split_epoch=split_epoch,
                    dpi=dpi,
                )

    logger.info("Saved %d publication figures (%d DPI) to %s", len(saved), dpi, figures_dir)
    return saved


# ---------------------------------------------------------------------------
# Unified Artifact Persistence (results_review/)
# ---------------------------------------------------------------------------


def save_metrics_summary(
    evaluations: Sequence[ModelEvaluation],
    output_dir: Union[str, Path],
    audit: Optional[Dict[str, Any]] = None,
    extra_metadata: Optional[Dict[str, Any]] = None,
) -> Tuple[Path, Path]:
    """Save ``metrics_summary.csv`` and ``metrics_summary.json`` into *output_dir*."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = output_dir / "metrics_summary.csv"
    json_path = output_dir / "metrics_summary.json"

    df = pd.DataFrame([ev.to_flat_dict() for ev in evaluations])
    df.to_csv(csv_path, index=False)

    payload: Dict[str, Any] = {
        "models": [ev.to_nested_dict() for ev in evaluations],
    }
    if audit is not None:
        payload["dataset_audit"] = audit
    if extra_metadata is not None:
        payload["metadata"] = extra_metadata

    with json_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    logger.info("Saved metrics summaries to %s and %s", csv_path, json_path)
    return csv_path, json_path


def save_review_artifacts(
    output_dir: Union[str, Path],
    evaluations: Sequence[ModelEvaluation],
    profiles: Sequence[EfficiencyProfile],
    mcnemar_results: Sequence[McNemarResult],
    cv_summaries: Sequence[Any],
    audit: Dict[str, Any],
    hyperparameters: Dict[str, Any],
    external_binary: Optional[Sequence[ModelEvaluation]] = None,
    external_4class: Optional[Sequence[Any]] = None,
    extra_metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Path]:
    """Export all unified peer-review CSV & JSON artifacts into *output_dir* (``results_review/``)."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    saved: Dict[str, Path] = {}

    csv_path, json_path = save_metrics_summary(
        evaluations=evaluations,
        output_dir=out,
        audit=audit,
        extra_metadata=extra_metadata,
    )
    saved["metrics_csv"] = csv_path
    saved["metrics_json"] = json_path

    # Efficiency profiling
    eff_csv = out / "efficiency_profiling.csv"
    eff_json = out / "efficiency_profiling.json"
    eff_rows = [p.to_dict() for p in profiles]
    pd.DataFrame(eff_rows).to_csv(eff_csv, index=False)
    eff_json.write_text(json.dumps(eff_rows, indent=2), encoding="utf-8")
    saved["efficiency_csv"] = eff_csv
    saved["efficiency_json"] = eff_json

    # Exact McNemar's test matrix
    mcn_csv = out / "mcnemar_tests.csv"
    mcn_json = out / "mcnemar_tests.json"
    mcn_rows = [m.to_dict() for m in mcnemar_results]
    pd.DataFrame(mcn_rows).to_csv(mcn_csv, index=False)
    mcn_json.write_text(json.dumps(mcn_rows, indent=2), encoding="utf-8")
    saved["mcnemar_csv"] = mcn_csv
    saved["mcnemar_json"] = mcn_json

    # 5-Fold Stratified & Group-Disjoint CV
    cv_csv = out / "cv_5fold_summary.csv"
    cv_json = out / "cv_5fold_summary.json"
    cv_rows = [c.to_flat_dict() for c in cv_summaries]
    pd.DataFrame(cv_rows).to_csv(cv_csv, index=False)
    cv_json.write_text(json.dumps(cv_rows, indent=2), encoding="utf-8")
    saved["cv_csv"] = cv_csv
    saved["cv_json"] = cv_json

    # Duplicate audit & Hyperparameters
    audit_json = out / "duplicate_audit.json"
    audit_json.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    saved["duplicate_audit_json"] = audit_json

    hp_json = out / "hyperparameters.json"
    hp_json.write_text(json.dumps(hyperparameters, indent=2), encoding="utf-8")
    saved["hyperparameters_json"] = hp_json

    # Optional external validation tables
    if external_binary:
        ext_bin_csv = out / "external_validation_binary.csv"
        pd.DataFrame([ev.to_flat_dict() for ev in external_binary]).to_csv(ext_bin_csv, index=False)
        saved["external_binary_csv"] = ext_bin_csv

    if external_4class:
        ext_4c_csv = out / "external_validation_4class.csv"
        pd.DataFrame([r.to_flat_dict() for r in external_4class]).to_csv(ext_4c_csv, index=False)
        saved["external_4class_csv"] = ext_4c_csv

    logger.info("Saved %d unified peer-review artifact files to %s", len(saved), out)
    return saved
