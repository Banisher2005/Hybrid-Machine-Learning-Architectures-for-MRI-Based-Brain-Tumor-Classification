"""Clinical evaluation metrics, calibration, significance testing, and 300 DPI figures.

Iteration 2 additions:
    - Wilson 95% binomial confidence intervals (``compute_wilson_ci``)
    - Probabilistic calibration: Brier Score (``compute_brier_score``), 15-bin Expected
      Calibration Error (``compute_ece``), and Reliability Diagram (``plot_reliability_diagram``)
    - Overfitting diagnostics: Generalization Gap table & chart (Train vs Group 5-Fold
      OOF CV vs Inner-Val vs Locked Test Accuracy)
    - Contamination-stratified reporting on ``test_clean_strict``, ``test_clean_nearflip``,
      and ``test_contaminated`` subsets with Wilson 95% CIs
    - Statistical significance vs Iteration 1: exact McNemar's test (``scipy.stats.binomtest``)
      and paired bootstrap delta CI (``paired_bootstrap_delta_ci``) on ΔAcc and ΔAUC
"""

from __future__ import annotations

import json
import logging
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import binomtest, norm
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from config import CLASS_NAMES, DEFAULT_SEED

logger = logging.getLogger(__name__)


@dataclass
class ModelEvaluation:
    """Comprehensive diagnostic, calibration, and generalization evaluation for one model."""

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
    wilson_ci_low: float = 0.0
    wilson_ci_high: float = 0.0
    brier_score: float = float("nan")
    ece: float = float("nan")
    train_accuracy: Optional[float] = None
    oof_accuracy: Optional[float] = None
    oof_roc_auc: Optional[float] = None
    inner_val_accuracy: Optional[float] = None
    stratified: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    def to_flat_dict(self) -> Dict[str, Any]:
        """Return a flat dictionary suitable for tabular CSV export."""
        row: Dict[str, Any] = {
            "Model": self.model_name,
            "Accuracy (%)": round(self.accuracy_pct, 2),
            "Wilson_CI95_Low (%)": round(self.wilson_ci_low * 100.0, 2),
            "Wilson_CI95_High (%)": round(self.wilson_ci_high * 100.0, 2),
            "Accuracy_CI95_Low (%)": round(self.accuracy_ci_low * 100.0, 2),
            "Accuracy_CI95_High (%)": round(self.accuracy_ci_high * 100.0, 2),
            "Precision": round(self.precision, 4),
            "Recall (Sensitivity)": round(self.recall, 4),
            "Specificity": round(self.specificity, 4),
            "F1-Score": round(self.f1_score, 4),
            "ROC-AUC": round(self.roc_auc, 4) if np.isfinite(self.roc_auc) else None,
            "AUC_CI95_Low": round(self.auc_ci_low, 4) if np.isfinite(self.auc_ci_low) else None,
            "AUC_CI95_High": round(self.auc_ci_high, 4) if np.isfinite(self.auc_ci_high) else None,
            "Brier Score": round(self.brier_score, 4) if np.isfinite(self.brier_score) else None,
            "ECE (15-bin)": round(self.ece, 4) if np.isfinite(self.ece) else None,
            "Train Acc (%)": round(self.train_accuracy * 100.0, 2)
            if self.train_accuracy is not None
            else None,
            "Group OOF Acc (%)": round(self.oof_accuracy * 100.0, 2)
            if self.oof_accuracy is not None
            else None,
            "Group OOF AUC": round(self.oof_roc_auc, 4)
            if self.oof_roc_auc is not None and np.isfinite(self.oof_roc_auc)
            else None,
            "Inner-Val Acc (%)": round(self.inner_val_accuracy * 100.0, 2)
            if self.inner_val_accuracy is not None
            else None,
            "Training Time (s)": round(self.train_time_seconds, 2),
            "TN": self.tn,
            "FP": self.fp,
            "FN": self.fn,
            "TP": self.tp,
        }
        return row

    def to_nested_dict(self) -> Dict[str, Any]:
        """Return a rich JSON-serializable dictionary."""
        return {
            "model_name": self.model_name,
            "accuracy": float(self.accuracy),
            "accuracy_pct": float(self.accuracy_pct),
            "wilson_ci95": [float(self.wilson_ci_low), float(self.wilson_ci_high)],
            "accuracy_ci95": [float(self.accuracy_ci_low), float(self.accuracy_ci_high)],
            "precision": float(self.precision),
            "recall_sensitivity": float(self.recall),
            "specificity": float(self.specificity),
            "f1_score": float(self.f1_score),
            "roc_auc": float(self.roc_auc) if np.isfinite(self.roc_auc) else None,
            "roc_auc_ci95": [
                float(self.auc_ci_low) if np.isfinite(self.auc_ci_low) else None,
                float(self.auc_ci_high) if np.isfinite(self.auc_ci_high) else None,
            ],
            "brier_score": float(self.brier_score) if np.isfinite(self.brier_score) else None,
            "ece": float(self.ece) if np.isfinite(self.ece) else None,
            "train_accuracy": float(self.train_accuracy) if self.train_accuracy is not None else None,
            "oof_accuracy": float(self.oof_accuracy) if self.oof_accuracy is not None else None,
            "oof_roc_auc": (
                float(self.oof_roc_auc)
                if self.oof_roc_auc is not None and np.isfinite(self.oof_roc_auc)
                else None
            ),
            "inner_val_accuracy": (
                float(self.inner_val_accuracy) if self.inner_val_accuracy is not None else None
            ),
            "train_time_seconds": float(self.train_time_seconds),
            "confusion_matrix": {
                "tn": int(self.tn),
                "fp": int(self.fp),
                "fn": int(self.fn),
                "tp": int(self.tp),
                "matrix": self.cm.tolist(),
            },
            "stratified": self.stratified,
        }


def _slugify(name: str) -> str:
    """Convert a model display name into a filesystem-safe lowercase slug."""
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", name.strip().lower()).strip("_")
    return slug or "model"


def compute_wilson_ci(
    n_correct: int,
    n_total: int,
    confidence_level: float = 0.95,
) -> Tuple[float, float]:
    """Compute Wilson score confidence interval for a binomial proportion."""
    if n_total <= 0:
        return float("nan"), float("nan")
    z = float(norm.ppf(1.0 - (1.0 - confidence_level) / 2.0))
    p = float(n_correct) / float(n_total)
    denom = 1.0 + (z * z) / n_total
    center = (p + (z * z) / (2.0 * n_total)) / denom
    half_width = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n_total)) / n_total)) / denom
    return max(0.0, center - half_width), min(1.0, center + half_width)


def compute_brier_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Compute Brier score (mean squared probability error; lower is better)."""
    y_t = np.asarray(y_true, dtype=np.int32).reshape(-1)
    y_p = np.clip(np.asarray(y_prob, dtype=np.float64).reshape(-1), 0.0, 1.0)
    if len(y_t) == 0:
        return float("nan")
    return float(brier_score_loss(y_t, y_p))


def compute_ece(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 15,
) -> Tuple[float, Dict[str, Any]]:
    """Compute Expected Calibration Error (ECE) over *n_bins* equal-width probability bins.

    Returns:
        ``(ece_value, bin_stats)`` where ``bin_stats`` contains bin edges, accuracies,
        confidences, and sample counts for plotting reliability diagrams.
    """
    y_t = np.asarray(y_true, dtype=np.int32).reshape(-1)
    y_p = np.clip(np.asarray(y_prob, dtype=np.float64).reshape(-1), 0.0, 1.0)
    n = len(y_t)
    if n == 0:
        return float("nan"), {"edges": [], "accuracies": [], "confidences": [], "counts": []}

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bin_accs: List[float] = []
    bin_confs: List[float] = []
    bin_counts: List[int] = []

    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        if b == n_bins - 1:
            mask = (y_p >= lo) & (y_p <= hi)
        else:
            mask = (y_p >= lo) & (y_p < hi)
        cnt = int(mask.sum())
        bin_counts.append(cnt)
        if cnt > 0:
            acc_b = float(y_t[mask].mean())
            conf_b = float(y_p[mask].mean())
            bin_accs.append(acc_b)
            bin_confs.append(conf_b)
            ece += (cnt / n) * abs(acc_b - conf_b)
        else:
            bin_accs.append(float("nan"))
            bin_confs.append(float("nan"))

    return float(ece), {
        "edges": edges.tolist(),
        "accuracies": bin_accs,
        "confidences": bin_confs,
        "counts": bin_counts,
    }


def compute_bootstrap_ci(
    y_true: np.ndarray,
    y_estimate: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_bootstrap: int = 2000,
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


def exact_mcnemar_test(
    y_true: np.ndarray,
    y_pred_a: np.ndarray,
    y_pred_b: np.ndarray,
) -> Dict[str, Any]:
    """Perform an exact two-sided McNemar's test via ``scipy.stats.binomtest``.

    Compares model B against baseline model A on identical test samples:
        - ``n01``: A wrong, B correct (improvements)
        - ``n10``: A correct, B wrong (regressions)
    """
    y_t = np.asarray(y_true, dtype=np.int32).reshape(-1)
    a_ok = np.asarray(y_pred_a, dtype=np.int32).reshape(-1) == y_t
    b_ok = np.asarray(y_pred_b, dtype=np.int32).reshape(-1) == y_t

    n11 = int(np.sum(a_ok & b_ok))
    n00 = int(np.sum((~a_ok) & (~b_ok)))
    n01 = int(np.sum((~a_ok) & b_ok))  # B wins
    n10 = int(np.sum(a_ok & (~b_ok)))  # A wins
    discordant = n01 + n10

    if discordant == 0:
        p_value = 1.0
    else:
        res = binomtest(k=min(n01, n10), n=discordant, p=0.5, alternative="two-sided")
        p_value = float(res.pvalue)

    return {
        "n_samples": int(len(y_t)),
        "both_correct": n11,
        "both_wrong": n00,
        "b_correct_a_wrong": n01,
        "a_correct_b_wrong": n10,
        "discordant": discordant,
        "p_value": p_value,
        "significant_0_05": bool(p_value < 0.05),
    }


def paired_bootstrap_delta_ci(
    y_true: np.ndarray,
    est_a: np.ndarray,
    est_b: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_bootstrap: int = 2000,
    confidence_level: float = 0.95,
    seed: int = DEFAULT_SEED,
) -> Dict[str, float]:
    """Compute paired bootstrap 95% CI for ``metric(B) - metric(A)`` on identical test samples."""
    y_t = np.asarray(y_true)
    a_arr = np.asarray(est_a)
    b_arr = np.asarray(est_b)
    n = len(y_t)

    point_a = float(metric_fn(y_t, a_arr)) if n > 0 else float("nan")
    point_b = float(metric_fn(y_t, b_arr)) if n > 0 else float("nan")
    delta_point = point_b - point_a

    if n == 0 or len(np.unique(y_t)) < 2:
        return {
            "metric_a": point_a,
            "metric_b": point_b,
            "delta_b_minus_a": delta_point,
            "ci_low": delta_point,
            "ci_high": delta_point,
        }

    rng = np.random.default_rng(seed)
    deltas: List[float] = []
    for _ in range(max(1, n_bootstrap)):
        idx = rng.integers(0, n, size=n)
        yt_s = y_t[idx]
        if len(np.unique(yt_s)) < 2:
            continue
        try:
            d = float(metric_fn(yt_s, b_arr[idx])) - float(metric_fn(yt_s, a_arr[idx]))
        except ValueError:
            continue
        if np.isfinite(d):
            deltas.append(d)

    if not deltas:
        return {
            "metric_a": point_a,
            "metric_b": point_b,
            "delta_b_minus_a": delta_point,
            "ci_low": delta_point,
            "ci_high": delta_point,
        }

    alpha = 1.0 - confidence_level
    return {
        "metric_a": point_a,
        "metric_b": point_b,
        "delta_b_minus_a": delta_point,
        "ci_low": float(np.percentile(deltas, 100.0 * (alpha / 2.0))),
        "ci_high": float(np.percentile(deltas, 100.0 * (1.0 - alpha / 2.0))),
    }


def evaluate_stratified_subsets(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    masks: Dict[str, np.ndarray],
    confidence_level: float = 0.95,
) -> Dict[str, Dict[str, Any]]:
    """Evaluate accuracy, Wilson 95% CI, and ROC-AUC on contamination-stratified test subsets."""
    y_t = np.asarray(y_true, dtype=np.int32).reshape(-1)
    y_p = np.asarray(y_pred, dtype=np.int32).reshape(-1)
    probs = np.asarray(y_prob, dtype=np.float64).reshape(-1)

    results: Dict[str, Dict[str, Any]] = {}
    for subset_name, mask in masks.items():
        m = np.asarray(mask, dtype=bool).reshape(-1)
        n_sub = int(m.sum())
        if n_sub == 0:
            results[subset_name] = {
                "n": 0,
                "n_correct": 0,
                "accuracy": None,
                "accuracy_pct": None,
                "wilson_ci95": [None, None],
                "roc_auc": None,
            }
            continue
        yt_s = y_t[m]
        yp_s = y_p[m]
        pr_s = probs[m]
        n_corr = int(np.sum(yt_s == yp_s))
        acc = float(n_corr / n_sub)
        w_lo, w_hi = compute_wilson_ci(n_corr, n_sub, confidence_level=confidence_level)
        auc_s = float(roc_auc_score(yt_s, pr_s)) if len(np.unique(yt_s)) >= 2 else None
        results[subset_name] = {
            "n": n_sub,
            "n_correct": n_corr,
            "accuracy": acc,
            "accuracy_pct": round(acc * 100.0, 2),
            "wilson_ci95": [round(w_lo, 4), round(w_hi, 4)],
            "roc_auc": round(auc_s, 4) if auc_s is not None else None,
        }
    return results


def evaluate_model(
    model_name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    train_time_seconds: float,
    n_bootstrap: int = 2000,
    confidence_level: float = 0.95,
    n_ece_bins: int = 15,
    seed: int = DEFAULT_SEED,
    train_accuracy: Optional[float] = None,
    oof_accuracy: Optional[float] = None,
    oof_roc_auc: Optional[float] = None,
    inner_val_accuracy: Optional[float] = None,
    stratified_masks: Optional[Dict[str, np.ndarray]] = None,
) -> ModelEvaluation:
    """Compute full clinical metrics, calibration (Brier/ECE), Wilson & bootstrap CIs."""
    y_true_arr = np.asarray(y_true, dtype=np.int32).reshape(-1)
    y_pred_arr = np.asarray(y_pred, dtype=np.int32).reshape(-1)
    y_prob_arr = np.clip(np.asarray(y_prob, dtype=np.float64).reshape(-1), 0.0, 1.0)

    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    n_total = len(y_true_arr)
    n_correct = int(np.sum(y_true_arr == y_pred_arr))
    acc = float(accuracy_score(y_true_arr, y_pred_arr)) if n_total > 0 else 0.0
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

    wilson_low, wilson_high = compute_wilson_ci(
        n_correct, n_total, confidence_level=confidence_level
    )
    brier = compute_brier_score(y_true_arr, y_prob_arr)
    ece, _ = compute_ece(y_true_arr, y_prob_arr, n_bins=n_ece_bins)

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

    stratified = (
        evaluate_stratified_subsets(
            y_true_arr,
            y_pred_arr,
            y_prob_arr,
            masks=stratified_masks,
            confidence_level=confidence_level,
        )
        if stratified_masks
        else {}
    )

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
        wilson_ci_low=wilson_low,
        wilson_ci_high=wilson_high,
        brier_score=brier,
        ece=ece,
        train_accuracy=train_accuracy,
        oof_accuracy=oof_accuracy,
        oof_roc_auc=oof_roc_auc,
        inner_val_accuracy=inner_val_accuracy,
        stratified=stratified,
    )

    logger.info(
        "[%s] Acc=%.2f%% (Wilson 95%%: %.2f%%-%.2f%%) | F1=%.4f | AUC=%.4f | "
        "Brier=%.4f | ECE=%.4f | Time=%.2fs",
        model_name,
        evaluation.accuracy_pct,
        evaluation.wilson_ci_low * 100.0,
        evaluation.wilson_ci_high * 100.0,
        evaluation.f1_score,
        evaluation.roc_auc,
        evaluation.brier_score,
        evaluation.ece,
        evaluation.train_time_seconds,
    )
    return evaluation


def build_generalization_gap_table(evaluations: Sequence[ModelEvaluation]) -> pd.DataFrame:
    """Build a DataFrame comparing Train, Group 5-Fold OOF CV, Inner-Val, and Test accuracy."""
    rows: List[Dict[str, Any]] = []
    for ev in evaluations:
        train_pct = round(ev.train_accuracy * 100.0, 2) if ev.train_accuracy is not None else np.nan
        oof_pct = round(ev.oof_accuracy * 100.0, 2) if ev.oof_accuracy is not None else np.nan
        val_pct = (
            round(ev.inner_val_accuracy * 100.0, 2)
            if ev.inner_val_accuracy is not None
            else np.nan
        )
        test_pct = round(ev.accuracy_pct, 2)
        gap_train_test = (
            round(train_pct - test_pct, 2) if np.isfinite(train_pct) else np.nan
        )
        row: Dict[str, Any] = {
            "Model": ev.model_name,
            "Train Acc (%)": train_pct,
            "Group OOF CV Acc (%)": oof_pct,
            "Inner-Val Acc (%)": val_pct,
            "Test Acc (%)": test_pct,
            "Train-Test Gap (pp)": gap_train_test,
            "Wilson 95% CI": f"[{ev.wilson_ci_low * 100:.1f}%, {ev.wilson_ci_high * 100:.1f}%]",
            "Brier": round(ev.brier_score, 4) if np.isfinite(ev.brier_score) else np.nan,
            "ECE": round(ev.ece, 4) if np.isfinite(ev.ece) else np.nan,
        }
        for sub_name, sub_stats in ev.stratified.items():
            row[f"{sub_name} Acc (%)"] = sub_stats.get("accuracy_pct")
        rows.append(row)
    return pd.DataFrame(rows)


def plot_sample_mri_grid(
    X: np.ndarray,
    y: np.ndarray,
    save_path: Union[str, Path],
    samples_per_class: int = 4,
    class_names: Tuple[str, str] = CLASS_NAMES,
    dpi: int = 300,
    seed: int = DEFAULT_SEED,
) -> Path:
    """Plot a 2-row grid of representative aspect-preserved Healthy vs Tumor MRI scans."""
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
        "BR35H Brain MRI Dataset: Aspect-Preserved Representative Scans",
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
    """Plot a publication-grade confusion matrix using navy ``Blues`` colormap."""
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
        fontsize=12.5,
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
    """Plot an individual model ROC curve (orange line, navy dashed diagonal)."""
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

    palette = [
        "#1f77b4",
        "#2ca02c",
        "#9467bd",
        "#ff7f0e",
        "#d62728",
        "#17becf",
        "#8c564b",
        "#e377c2",
        "#bcbd22",
        "#7f7f7f",
        "#000000",
    ]
    line_styles = ["-", "--", "-.", ":", "-", "--", "-.", ":", "-", "--", "-."]

    fig, ax = plt.subplots(figsize=(8.6, 6.6))
    for idx, ev in enumerate(evaluations):
        color = palette[idx % len(palette)]
        ls = line_styles[idx % len(line_styles)]
        auc_str = f"{ev.roc_auc:.4f}" if np.isfinite(ev.roc_auc) else "N/A"
        ax.plot(
            ev.fpr,
            ev.tpr,
            color=color,
            linestyle=ls,
            lw=2.1,
            label=f"{ev.model_name} (AUC = {auc_str})",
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
        "Comparative ROC Curves Across Iteration 2 Architectures",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax.legend(loc="lower right", fontsize=8.8, frameon=True)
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
    """Plot dual-axis Accuracy (%) bars vs. Compute Time (Seconds) red dashed line."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    names = [ev.model_name for ev in evaluations]
    accuracies = [ev.accuracy_pct for ev in evaluations]
    times = [ev.train_time_seconds for ev in evaluations]
    x_pos = np.arange(len(names))

    fig_w = max(9.5, 1.35 * len(names))
    fig, ax1 = plt.subplots(figsize=(fig_w, 6.0))

    bar_color = "#2e8b57"
    bars = ax1.bar(
        x_pos,
        accuracies,
        width=0.54,
        color=bar_color,
        alpha=0.85,
        edgecolor="#1e5c3a",
        linewidth=1.0,
        label="Classification Accuracy (%)",
        zorder=2,
    )
    ax1.set_ylabel("Classification Accuracy (%)", color=bar_color, fontsize=12, fontweight="bold")
    ax1.tick_params(axis="y", labelcolor=bar_color, labelsize=10.5)
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(
        names,
        fontsize=9.5,
        fontweight="bold",
        rotation=25 if len(names) > 4 else 0,
        ha="right" if len(names) > 4 else "center",
    )
    min_acc = min(accuracies) if accuracies else 0.0
    y1_low = max(0.0, min(80.0, min_acc - 8.0))
    ax1.set_ylim(y1_low, 104.0)
    ax1.grid(axis="y", linestyle=":", alpha=0.5, zorder=1)

    for bar, acc_val in zip(bars, accuracies):
        ax1.annotate(
            f"{acc_val:.1f}%",
            xy=(bar.get_x() + bar.get_width() / 2.0, acc_val),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9.2,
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
        label="Compute Time (Seconds)",
        zorder=4,
    )
    ax2.set_ylabel("Compute Time (Seconds)", color=line_color, fontsize=12, fontweight="bold")
    ax2.tick_params(axis="y", labelcolor=line_color, labelsize=10.5)
    max_time = max(times) if times else 1.0
    ax2.set_ylim(0.0, max(1.0, max_time * 1.22))

    for x_val, t_val in zip(x_pos, times):
        ax2.annotate(
            f"{t_val:.1f}s",
            xy=(x_val, t_val),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
            color=line_color,
            bbox={
                "boxstyle": "round,pad=0.18",
                "facecolor": "white",
                "edgecolor": line_color,
                "alpha": 0.85,
            },
        )

    ax1.set_title(
        "Classification Accuracy (%) vs. Training Compute Time (Seconds)",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )

    handles = [bars] + line
    labels = [h.get_label() for h in handles]
    ax1.legend(handles, labels, loc="upper right", fontsize=10, frameon=True)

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
    """Plot training vs inner-validation accuracy and loss curves."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    loss = history.get("loss", [])
    val_loss = history.get("val_loss", [])
    acc = history.get("accuracy", [])
    val_acc = history.get("val_accuracy", [])
    epochs = list(range(1, len(loss) + 1))

    fig, (ax_acc, ax_loss) = plt.subplots(1, 2, figsize=(11.5, 4.6))

    if acc:
        ax_acc.plot(epochs, acc, label="Inner-Train Accuracy", lw=2.0, color="#1f77b4")
    if val_acc:
        ax_acc.plot(epochs, val_acc, label="Inner-Val Accuracy", lw=2.0, color="#ff7f0e")
    ax_acc.set_title(f"{model_name} — Accuracy", fontsize=12, fontweight="bold")
    ax_acc.set_xlabel("Epoch", fontsize=11)
    ax_acc.set_ylabel("Accuracy", fontsize=11)
    ax_acc.grid(True, linestyle=":", alpha=0.5)

    if loss:
        ax_loss.plot(epochs, loss, label="Inner-Train Loss", lw=2.0, color="#1f77b4")
    if val_loss:
        ax_loss.plot(epochs, val_loss, label="Inner-Val Loss", lw=2.0, color="#ff7f0e")
    ax_loss.set_title(f"{model_name} — Label-Smoothed BCE Loss", fontsize=12, fontweight="bold")
    ax_loss.set_xlabel("Epoch", fontsize=11)
    ax_loss.set_ylabel("Loss", fontsize=11)
    ax_loss.grid(True, linestyle=":", alpha=0.5)

    if phase_split_epoch is not None and 0 < phase_split_epoch < len(epochs):
        for ax in (ax_acc, ax_loss):
            ax.axvline(
                x=phase_split_epoch + 0.5,
                color="crimson",
                linestyle="--",
                lw=1.5,
                label="Phase 2 Partial Unfreeze",
            )

    ax_acc.legend(loc="lower right", fontsize=9.5)
    ax_loss.legend(loc="upper right", fontsize=9.5)

    plt.tight_layout()
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return save_path


def plot_reliability_diagram(
    model_probs: Dict[str, np.ndarray],
    y_true: np.ndarray,
    save_path: Union[str, Path],
    n_bins: int = 15,
    dpi: int = 300,
) -> Path:
    """Plot a multi-model Reliability Diagram with 15-bin ECE and Brier scores."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    palette = [
        "#1f77b4",
        "#ff7f0e",
        "#2ca02c",
        "#d62728",
        "#9467bd",
        "#17becf",
        "#8c564b",
        "#e377c2",
    ]
    markers = ["o", "s", "^", "D", "v", "P", "X", "*"]

    fig, ax = plt.subplots(figsize=(7.6, 6.2))
    ax.plot([0.0, 1.0], [0.0, 1.0], linestyle="--", color="black", lw=1.5, label="Perfect Calibration")

    for idx, (name, probs) in enumerate(model_probs.items()):
        ece, stats = compute_ece(y_true, probs, n_bins=n_bins)
        brier = compute_brier_score(y_true, probs)
        confs = np.asarray(stats["confidences"], dtype=np.float64)
        accs = np.asarray(stats["accuracies"], dtype=np.float64)
        valid = np.isfinite(confs) & np.isfinite(accs)
        if np.any(valid):
            ax.plot(
                confs[valid],
                accs[valid],
                marker=markers[idx % len(markers)],
                markersize=5.5,
                lw=1.9,
                color=palette[idx % len(palette)],
                label=f"{name} (ECE={ece:.3f}, Brier={brier:.3f})",
            )

    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.02])
    ax.set_xlabel("Mean Predicted Probability", fontsize=12, fontweight="bold")
    ax.set_ylabel("Observed Fraction of Positives", fontsize=12, fontweight="bold")
    ax.set_title(
        f"Reliability Diagram ({n_bins} Equal-Width Bins)",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax.legend(loc="lower right", fontsize=8.5, frameon=True)
    ax.grid(True, linestyle=":", alpha=0.5)

    plt.tight_layout()
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return save_path


def plot_generalization_gap(
    gap_df: pd.DataFrame,
    save_path: Union[str, Path],
    dpi: int = 300,
) -> Path:
    """Plot Train vs Group 5-Fold OOF CV (or Inner-Val) vs Locked Test Accuracy."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    models = gap_df["Model"].tolist()
    x = np.arange(len(models))
    width = 0.25

    train_vals = gap_df["Train Acc (%)"].fillna(0.0).to_numpy(dtype=np.float64)
    # Use Group OOF CV if present, else fall back to Inner-Val Acc for DL models
    cv_series = gap_df["Group OOF CV Acc (%)"].combine_first(gap_df["Inner-Val Acc (%)"])
    cv_vals = cv_series.fillna(0.0).to_numpy(dtype=np.float64)
    test_vals = gap_df["Test Acc (%)"].fillna(0.0).to_numpy(dtype=np.float64)

    fig_w = max(9.8, 1.35 * len(models))
    fig, ax = plt.subplots(figsize=(fig_w, 5.8))

    b1 = ax.bar(x - width, train_vals, width, label="Train Acc (%)", color="#4c78a8", alpha=0.9)
    b2 = ax.bar(
        x,
        cv_vals,
        width,
        label="Group OOF CV / Inner-Val Acc (%)",
        color="#f58518",
        alpha=0.9,
    )
    b3 = ax.bar(x + width, test_vals, width, label="Locked Test Acc (%)", color="#54a24b", alpha=0.9)

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            if h > 0:
                ax.annotate(
                    f"{h:.1f}",
                    xy=(bar.get_x() + bar.get_width() / 2.0, h),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=7.8,
                    fontweight="bold",
                )

    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=9.2, fontweight="bold", rotation=25, ha="right")
    all_vals = np.concatenate([train_vals, cv_vals, test_vals])
    pos_vals = all_vals[all_vals > 0]
    y_lo = max(0.0, float(pos_vals.min()) - 10.0) if len(pos_vals) > 0 else 0.0
    ax.set_ylim(min(y_lo, 70.0), 106.0)
    ax.set_ylabel("Accuracy (%)", fontsize=12, fontweight="bold")
    ax.set_title(
        "Overfitting & Generalization Gap Audit: Train vs. Group CV / Inner-Val vs. Locked Test",
        fontsize=12.8,
        fontweight="bold",
        pad=12,
    )
    ax.legend(loc="lower right", fontsize=9.5, frameon=True)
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
    model_probs: Optional[Dict[str, np.ndarray]] = None,
    y_test: Optional[np.ndarray] = None,
    n_ece_bins: int = 15,
    dpi: int = 300,
    seed: int = DEFAULT_SEED,
) -> Dict[str, Path]:
    """Generate and save the full Iteration 2 300-DPI publication figure suite."""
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

    gap_df = build_generalization_gap_table(evaluations)
    saved["generalization_gap"] = plot_generalization_gap(
        gap_df,
        save_path=figures_dir / "generalization_gap.png",
        dpi=dpi,
    )

    if model_probs and y_test is not None:
        saved["reliability_diagram"] = plot_reliability_diagram(
            model_probs=model_probs,
            y_true=y_test,
            save_path=figures_dir / "reliability_diagram.png",
            n_bins=n_ece_bins,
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


def save_metrics_summary(
    evaluations: Sequence[ModelEvaluation],
    output_dir: Union[str, Path],
    audit: Optional[Dict[str, Any]] = None,
    extra_metadata: Optional[Dict[str, Any]] = None,
) -> Tuple[Path, Path]:
    """Save ``metrics_summary.csv``, ``generalization_gap.csv``, and ``metrics_summary.json``."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = output_dir / "metrics_summary.csv"
    gap_csv_path = output_dir / "generalization_gap.csv"
    json_path = output_dir / "metrics_summary.json"

    df = pd.DataFrame([ev.to_flat_dict() for ev in evaluations])
    df.to_csv(csv_path, index=False)

    gap_df = build_generalization_gap_table(evaluations)
    gap_df.to_csv(gap_csv_path, index=False)

    payload: Dict[str, Any] = {
        "models": [ev.to_nested_dict() for ev in evaluations],
    }
    if audit is not None:
        payload["dataset_audit"] = audit
    if extra_metadata is not None:
        payload["metadata"] = extra_metadata

    with json_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    logger.info("Saved metrics summaries to %s, %s, and %s", csv_path, gap_csv_path, json_path)
    return csv_path, json_path
