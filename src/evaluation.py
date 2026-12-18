"""Clinical evaluation metrics, bootstrap confidence intervals, and 300 DPI figures.

Produces:
    - Full diagnostic metrics: Accuracy, Precision, Recall (Sensitivity), Specificity,
      F1-Score, ROC-AUC, 95% bootstrap confidence intervals for Accuracy and ROC-AUC,
      confusion matrix counts, and training/compute times.
    - Publication-grade 300 DPI figures saved to ``results/figures/``:
        * Sample MRI grid (Healthy vs Tumor)
        * Individual Confusion Matrices (``Blues`` cmap, Healthy/Tumor labels)
        * Individual ROC Curves (orange curve, navy dashed diagonal, 4-decimal AUC)
        * Combined ROC Curve comparison across all 4 models
        * Dual-axis Classification Accuracy (%) vs Compute Time (Seconds) chart
        * Training/Validation learning curves for deep learning models
    - Machine-readable summaries: ``metrics_summary.csv`` and ``metrics_summary.json``.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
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
        """Return a flat dictionary suitable for tabular CSV export."""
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
        """Return a rich JSON-serializable dictionary."""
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


def _slugify(name: str) -> str:
    """Convert a model display name into a filesystem-safe lowercase slug."""
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", name.strip().lower()).strip("_")
    return slug or "model"


def compute_bootstrap_ci(
    y_true: np.ndarray,
    y_estimate: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_bootstrap: int = 1000,
    confidence_level: float = 0.95,
    seed: int = DEFAULT_SEED,
) -> Tuple[float, float]:
    """Compute percentile bootstrap confidence intervals for a binary classification metric.

    Skips degenerate resamples containing only a single class (important for ROC-AUC).
    """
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
        "F1=%.4f | AUC=%.4f (95%% CI: %.4f-%.4f) | Time=%.2fs",
        model_name,
        evaluation.accuracy_pct,
        evaluation.accuracy_ci_low * 100.0,
        evaluation.accuracy_ci_high * 100.0,
        evaluation.precision,
        evaluation.recall,
        evaluation.specificity,
        evaluation.f1_score,
        evaluation.roc_auc,
        evaluation.auc_ci_low,
        evaluation.auc_ci_high,
        evaluation.train_time_seconds,
    )
    return evaluation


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
            if img.max() <= 1.0:
                display_img = np.clip(img * 255.0, 0, 255).astype(np.uint8)
            else:
                display_img = np.clip(img, 0, 255).astype(np.uint8)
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

    palette = ["#1f77b4", "#2ca02c", "#9467bd", "#ff7f0e", "#d62728"]
    line_styles = ["-", "--", "-.", "-", ":"]

    fig, ax = plt.subplots(figsize=(7.6, 6.2))
    for idx, ev in enumerate(evaluations):
        color = palette[idx % len(palette)]
        ls = line_styles[idx % len(line_styles)]
        ax.plot(
            ev.fpr,
            ev.tpr,
            color=color,
            linestyle=ls,
            lw=2.4,
            label=f"{ev.model_name} (AUC = {ev.roc_auc:.4f})",
        )

    ax.plot(
        [0.0, 1.0],
        [0.0, 1.0],
        color="navy",
        lw=1.6,
        linestyle="--",
        label="Random Chance (AUC = 0.5000)",
    )
    ax.set_xlim([-0.01, 1.01])
    ax.set_ylim([-0.01, 1.03])
    ax.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=12, fontweight="bold")
    ax.set_ylabel("True Positive Rate (Sensitivity)", fontsize=12, fontweight="bold")
    ax.set_title(
        "Comparative ROC Curves Across Deep Learning & Hybrid Architectures",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax.legend(loc="lower right", fontsize=10.5, frameon=True)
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

    fig, ax1 = plt.subplots(figsize=(9.2, 5.8))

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
    ax1.set_xticklabels(names, fontsize=11, fontweight="bold")
    min_acc = min(accuracies) if accuracies else 0.0
    y1_low = max(0.0, min(85.0, min_acc - 5.0))
    ax1.set_ylim(y1_low, 102.5)
    ax1.grid(axis="y", linestyle=":", alpha=0.5, zorder=1)

    for bar, acc_val in zip(bars, accuracies):
        ax1.annotate(
            f"{acc_val:.2f}%",
            xy=(bar.get_x() + bar.get_width() / 2.0, acc_val),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=10.5,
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
        markersize=8,
        linewidth=2.4,
        linestyle="--",
        label="Compute Time (Seconds)",
        zorder=4,
    )
    ax2.set_ylabel("Compute Time (Seconds)", color=line_color, fontsize=12, fontweight="bold")
    ax2.tick_params(axis="y", labelcolor=line_color, labelsize=11)
    max_time = max(times) if times else 1.0
    ax2.set_ylim(0.0, max(1.0, max_time * 1.18))

    for x_val, t_val in zip(x_pos, times):
        ax2.annotate(
            f"{t_val:.2f}s",
            xy=(x_val, t_val),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
            color=line_color,
            bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "edgecolor": line_color, "alpha": 0.85},
        )

    ax1.set_title(
        "Classification Accuracy (%) vs. Training Compute Time (Seconds)",
        fontsize=13.5,
        fontweight="bold",
        pad=14,
    )

    handles = [bars] + line
    labels = [h.get_label() for h in handles]
    ax1.legend(handles, labels, loc="upper right", fontsize=10.5, frameon=True)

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
    """Plot training/validation accuracy and loss curves (with optional Phase 1/2 divider)."""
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
    ax_acc.set_xlabel("Epoch", fontsize=11)
    ax_acc.set_ylabel("Accuracy", fontsize=11)
    ax_acc.grid(True, linestyle=":", alpha=0.5)

    if loss:
        ax_loss.plot(epochs, loss, label="Train Loss", lw=2.0, color="#1f77b4")
    if val_loss:
        ax_loss.plot(epochs, val_loss, label="Val Loss", lw=2.0, color="#ff7f0e")
    ax_loss.set_title(f"{model_name} — Binary Cross-Entropy Loss", fontsize=12, fontweight="bold")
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
                label="Phase 2 Fine-Tuning",
            )

    ax_acc.legend(loc="lower right", fontsize=9.5)
    ax_loss.legend(loc="upper right", fontsize=9.5)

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
    dpi: int = 300,
    seed: int = DEFAULT_SEED,
) -> Dict[str, Path]:
    """Generate and save the full publication figure suite into *figures_dir*."""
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

    logger.info("Saved %d publication figures (300 DPI) to %s", len(saved), figures_dir)
    return saved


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
