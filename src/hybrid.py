"""Hybrid deep feature extraction + classical ML classifiers, 5-fold CV, and 4-class transfer.

Implements Models 6 and 7 plus peer-review cross-validation & external transfer:
    - Model 6: Deep Features (EfficientNetB0 1280-D) + Random Forest (100 trees, train-only StandardScaler).
    - Model 7: Deep Features (EfficientNetB0 1280-D) + RBF-SVM (probability=True, train-only StandardScaler).
    - 5-Fold Stratified CV AND 5-Fold Group-Disjoint CV (``StratifiedGroupKFold`` on BR35H
      duplicate groups), reporting Mean ± SD for Accuracy, Precision, Recall, Specificity, F1, ROC-AUC.
    - External 4-Class Transfer on SARTAJ (``Training/`` -> ``Testing/``).
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from config import DEFAULT_SEED, MODEL_NAME_HYBRID_RF, MODEL_NAME_HYBRID_SVM, SARTAJ_CLASS_NAMES

if TYPE_CHECKING:
    from tensorflow import keras

logger = logging.getLogger(__name__)


@dataclass
class TrainedHybridModel:
    """Container for a trained classical ML classifier on deep MRI embeddings."""

    name: str
    classifier: Any
    train_time_seconds: float
    y_prob: np.ndarray
    y_pred: np.ndarray


@dataclass
class HybridPipelineResult:
    """Outputs of the full hybrid feature-extraction + RF/SVM pipeline."""

    feature_extractor: keras.Model
    scaler: StandardScaler
    feature_dim: int
    feat_extract_train_s: float
    feat_extract_test_s: float
    extraction_time_seconds: float
    X_train_features: np.ndarray
    X_test_features: np.ndarray
    rf_result: TrainedHybridModel
    svm_result: TrainedHybridModel


@dataclass
class CVSummary:
    """5-Fold cross-validation Mean ± SD summary for a hybrid classifier."""

    model_name: str
    cv_strategy: str
    n_splits: int
    accuracy_mean: float
    accuracy_std: float
    precision_mean: float
    precision_std: float
    recall_mean: float
    recall_std: float
    specificity_mean: float
    specificity_std: float
    f1_mean: float
    f1_std: float
    roc_auc_mean: float
    roc_auc_std: float
    fold_metrics: List[Dict[str, float]] = field(default_factory=list)

    def to_flat_dict(self) -> Dict[str, Any]:
        return {
            "Model": self.model_name,
            "CV_Strategy": self.cv_strategy,
            "Folds": self.n_splits,
            "Accuracy_Mean (%)": round(self.accuracy_mean * 100.0, 2),
            "Accuracy_SD (%)": round(self.accuracy_std * 100.0, 2),
            "Precision_Mean": round(self.precision_mean, 4),
            "Precision_SD": round(self.precision_std, 4),
            "Recall_Mean": round(self.recall_mean, 4),
            "Recall_SD": round(self.recall_std, 4),
            "Specificity_Mean": round(self.specificity_mean, 4),
            "Specificity_SD": round(self.specificity_std, 4),
            "F1_Mean": round(self.f1_mean, 4),
            "F1_SD": round(self.f1_std, 4),
            "ROC_AUC_Mean": round(self.roc_auc_mean, 4),
            "ROC_AUC_SD": round(self.roc_auc_std, 4),
        }


@dataclass
class External4ClassResult:
    """External 4-class transfer evaluation result on SARTAJ Training -> Testing."""

    model_name: str
    accuracy: float
    accuracy_pct: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    weighted_f1: float
    roc_auc_ovr: float
    fit_time_s: float
    cm: np.ndarray
    per_class_report: Dict[str, Any]

    def to_flat_dict(self) -> Dict[str, Any]:
        return {
            "Model": self.model_name,
            "Accuracy (%)": round(self.accuracy_pct, 2),
            "Macro_Precision": round(self.macro_precision, 4),
            "Macro_Recall": round(self.macro_recall, 4),
            "Macro_F1": round(self.macro_f1, 4),
            "Weighted_F1": round(self.weighted_f1, 4),
            "ROC_AUC_OvR": round(self.roc_auc_ovr, 4) if np.isfinite(self.roc_auc_ovr) else None,
            "Fit_Time_s": round(self.fit_time_s, 3),
        }


def build_feature_extractor(
    efficientnet_model: keras.Model,
    layer_name: str = "deep_features",
) -> keras.Model:
    """Truncate a fine-tuned Functional EfficientNetB0 model at *layer_name*."""
    feature_layer = efficientnet_model.get_layer(layer_name)
    from tensorflow import keras

    extractor = keras.Model(
        inputs=efficientnet_model.input,
        outputs=feature_layer.output,
        name="EfficientNetB0_FeatureExtractor",
    )
    return extractor


def extract_deep_features(
    feature_extractor: keras.Model,
    X_train: np.ndarray,
    X_test: np.ndarray,
    batch_size: int = 32,
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """Extract deep feature vectors for train and test sets with separate timing.

    Returns:
        ``(X_train_features, X_test_features, feat_extract_train_s, feat_extract_test_s)``.
    """
    t0 = time.perf_counter()
    X_train_features = np.asarray(
        feature_extractor.predict(X_train, batch_size=batch_size, verbose=0),
        dtype=np.float32,
    )
    feat_extract_train_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    X_test_features = np.asarray(
        feature_extractor.predict(X_test, batch_size=batch_size, verbose=0),
        dtype=np.float32,
    )
    feat_extract_test_s = time.perf_counter() - t1

    if X_train_features.ndim != 2 or X_test_features.ndim != 2:
        raise ValueError(
            "Expected 2D deep feature arrays (N, D), got shapes "
            f"{X_train_features.shape} and {X_test_features.shape}."
        )

    logger.info(
        "Extracted deep features: train=%s (%.2fs), test=%s (%.2fs)",
        X_train_features.shape,
        feat_extract_train_s,
        X_test_features.shape,
        feat_extract_test_s,
    )
    return (
        X_train_features,
        X_test_features,
        float(feat_extract_train_s),
        float(feat_extract_test_s),
    )


def scale_features(
    X_train_features: np.ndarray,
    X_test_features: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, StandardScaler]:
    """Fit ``StandardScaler`` ONLY on training features, then transform train and test."""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_features)
    X_test_scaled = scaler.transform(X_test_features)
    return X_train_scaled, X_test_scaled, scaler


def _positive_class_probabilities(classifier: Any, X: np.ndarray) -> np.ndarray:
    """Return 1D probability scores for the positive class (Tumor = 1)."""
    proba = classifier.predict_proba(X)
    classes = list(getattr(classifier, "classes_", [0, 1]))
    if 1 in classes:
        pos_idx = classes.index(1)
        return np.asarray(proba[:, pos_idx], dtype=np.float64)
    return np.zeros(len(X), dtype=np.float64)


def predict_hybrid_on_images(
    feature_extractor: keras.Model,
    scaler: StandardScaler,
    classifier: Any,
    X_images: np.ndarray,
    batch_size: int = 32,
) -> Tuple[np.ndarray, np.ndarray]:
    """End-to-end hybrid prediction from raw ``[0, 255]`` MRI images."""
    feats = np.asarray(
        feature_extractor.predict(X_images, batch_size=batch_size, verbose=0),
        dtype=np.float32,
    )
    feats_scaled = scaler.transform(feats)
    y_prob = _positive_class_probabilities(classifier, feats_scaled)
    y_pred = np.asarray(classifier.predict(feats_scaled), dtype=np.int32)
    return y_pred, y_prob


def train_random_forest(
    X_train_scaled: np.ndarray,
    y_train: np.ndarray,
    X_test_scaled: np.ndarray,
    n_estimators: int = 100,
    random_state: int = DEFAULT_SEED,
    n_jobs: int = -1,
) -> TrainedHybridModel:
    """Train Model 6: Deep Features + Random Forest classifier."""
    clf = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=random_state,
        n_jobs=n_jobs,
    )

    logger.info(
        "Training %s (n_estimators=%d, random_state=%d)...",
        MODEL_NAME_HYBRID_RF,
        n_estimators,
        random_state,
    )
    start_time = time.perf_counter()
    clf.fit(X_train_scaled, y_train)
    train_time = time.perf_counter() - start_time

    y_prob = _positive_class_probabilities(clf, X_test_scaled)
    y_pred = np.asarray(clf.predict(X_test_scaled), dtype=np.int32)

    logger.info("%s fit completed in %.3fs.", MODEL_NAME_HYBRID_RF, train_time)
    return TrainedHybridModel(
        name=MODEL_NAME_HYBRID_RF,
        classifier=clf,
        train_time_seconds=float(train_time),
        y_prob=y_prob,
        y_pred=y_pred,
    )


def train_svm(
    X_train_scaled: np.ndarray,
    y_train: np.ndarray,
    X_test_scaled: np.ndarray,
    kernel: str = "rbf",
    C: float = 1.0,
    random_state: int = DEFAULT_SEED,
) -> TrainedHybridModel:
    """Train Model 7: Deep Features + RBF-SVM classifier."""
    clf = SVC(
        kernel=kernel,
        C=C,
        probability=True,
        random_state=random_state,
    )

    logger.info(
        "Training %s (kernel='%s', C=%.2f, probability=True, random_state=%d)...",
        MODEL_NAME_HYBRID_SVM,
        kernel,
        C,
        random_state,
    )
    start_time = time.perf_counter()
    clf.fit(X_train_scaled, y_train)
    train_time = time.perf_counter() - start_time

    y_prob = _positive_class_probabilities(clf, X_test_scaled)
    y_pred = np.asarray(clf.predict(X_test_scaled), dtype=np.int32)

    logger.info("%s fit completed in %.3fs.", MODEL_NAME_HYBRID_SVM, train_time)
    return TrainedHybridModel(
        name=MODEL_NAME_HYBRID_SVM,
        classifier=clf,
        train_time_seconds=float(train_time),
        y_prob=y_prob,
        y_pred=y_pred,
    )


def run_hybrid_pipeline(
    efficientnet_model: keras.Model,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    layer_name: str = "deep_features",
    batch_size: int = 32,
    rf_n_estimators: int = 100,
    rf_n_jobs: int = -1,
    svm_kernel: str = "rbf",
    svm_c: float = 1.0,
    seed: int = DEFAULT_SEED,
) -> HybridPipelineResult:
    """Execute deep feature extraction, train-only scaling, Random Forest, and SVM training."""
    extractor = build_feature_extractor(efficientnet_model, layer_name=layer_name)
    X_train_feat, X_test_feat, feat_train_s, feat_test_s = extract_deep_features(
        extractor, X_train, X_test, batch_size=batch_size
    )
    X_train_scaled, X_test_scaled, scaler = scale_features(X_train_feat, X_test_feat)

    rf_result = train_random_forest(
        X_train_scaled=X_train_scaled,
        y_train=y_train,
        X_test_scaled=X_test_scaled,
        n_estimators=rf_n_estimators,
        random_state=seed,
        n_jobs=rf_n_jobs,
    )
    svm_result = train_svm(
        X_train_scaled=X_train_scaled,
        y_train=y_train,
        X_test_scaled=X_test_scaled,
        kernel=svm_kernel,
        C=svm_c,
        random_state=seed,
    )

    return HybridPipelineResult(
        feature_extractor=extractor,
        scaler=scaler,
        feature_dim=int(X_train_feat.shape[1]),
        feat_extract_train_s=feat_train_s,
        feat_extract_test_s=feat_test_s,
        extraction_time_seconds=float(feat_train_s + feat_test_s),
        X_train_features=X_train_feat,
        X_test_features=X_test_feat,
        rf_result=rf_result,
        svm_result=svm_result,
    )


# ---------------------------------------------------------------------------
# 5-Fold Stratified CV & 5-Fold Group-Disjoint CV (Mean ± SD)
# ---------------------------------------------------------------------------


def _evaluate_cv_folds(
    X_features: np.ndarray,
    y: np.ndarray,
    splits: List[Tuple[np.ndarray, np.ndarray]],
    model_name: str,
    cv_strategy: str,
    clf_factory: Any,
) -> CVSummary:
    """Run leak-free CV (fitting StandardScaler inside each fold) and aggregate Mean ± SD."""
    fold_metrics: List[Dict[str, float]] = []

    for fold_idx, (tr_idx, va_idx) in enumerate(splits):
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_features[tr_idx])
        X_va = scaler.transform(X_features[va_idx])
        y_tr = y[tr_idx]
        y_va = y[va_idx]

        clf = clf_factory()
        clf.fit(X_tr, y_tr)
        y_pred = np.asarray(clf.predict(X_va), dtype=np.int32)
        y_prob = _positive_class_probabilities(clf, X_va)

        cm = confusion_matrix(y_va, y_pred, labels=[0, 1])
        tn, fp = int(cm[0, 0]), int(cm[0, 1])
        spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
        auc = float(roc_auc_score(y_va, y_prob)) if len(np.unique(y_va)) >= 2 else float("nan")

        fold_metrics.append(
            {
                "fold": float(fold_idx + 1),
                "accuracy": float(accuracy_score(y_va, y_pred)),
                "precision": float(precision_score(y_va, y_pred, zero_division=0)),
                "recall": float(recall_score(y_va, y_pred, zero_division=0)),
                "specificity": spec,
                "f1": float(f1_score(y_va, y_pred, zero_division=0)),
                "roc_auc": auc,
            }
        )

    def _mean_std(key: str) -> Tuple[float, float]:
        vals = [m[key] for m in fold_metrics if np.isfinite(m[key])]
        if not vals:
            return float("nan"), float("nan")
        ddof = 1 if len(vals) > 1 else 0
        return float(np.mean(vals)), float(np.std(vals, ddof=ddof))

    acc_m, acc_s = _mean_std("accuracy")
    prec_m, prec_s = _mean_std("precision")
    rec_m, rec_s = _mean_std("recall")
    spec_m, spec_s = _mean_std("specificity")
    f1_m, f1_s = _mean_std("f1")
    auc_m, auc_s = _mean_std("roc_auc")

    summary = CVSummary(
        model_name=model_name,
        cv_strategy=cv_strategy,
        n_splits=len(splits),
        accuracy_mean=acc_m,
        accuracy_std=acc_s,
        precision_mean=prec_m,
        precision_std=prec_s,
        recall_mean=rec_m,
        recall_std=rec_s,
        specificity_mean=spec_m,
        specificity_std=spec_s,
        f1_mean=f1_m,
        f1_std=f1_s,
        roc_auc_mean=auc_m,
        roc_auc_std=auc_s,
        fold_metrics=fold_metrics,
    )
    logger.info(
        "[CV %s | %s] Acc=%.2f%%±%.2f%% | F1=%.4f±%.4f | AUC=%.4f±%.4f",
        cv_strategy,
        model_name,
        acc_m * 100.0,
        acc_s * 100.0,
        f1_m,
        f1_s,
        auc_m,
        auc_s,
    )
    return summary


def run_hybrid_cross_validation(
    X_features: np.ndarray,
    y: np.ndarray,
    groups: Optional[np.ndarray] = None,
    n_splits: int = 5,
    seed: int = DEFAULT_SEED,
    rf_n_estimators: int = 100,
    rf_n_jobs: int = -1,
    svm_kernel: str = "rbf",
    svm_c: float = 1.0,
) -> List[CVSummary]:
    """Run 5-Fold Stratified CV AND 5-Fold Group-Disjoint CV on deep features for RF & SVM."""
    y_arr = np.asarray(y, dtype=np.int32).reshape(-1)
    min_class_count = int(min(np.sum(y_arr == 0), np.sum(y_arr == 1)))
    eff_splits = max(2, min(n_splits, min_class_count))

    skf = StratifiedKFold(n_splits=eff_splits, shuffle=True, random_state=seed)
    stratified_splits = list(skf.split(X_features, y_arr))

    factories = [
        (
            MODEL_NAME_HYBRID_RF,
            lambda: RandomForestClassifier(
                n_estimators=rf_n_estimators, random_state=seed, n_jobs=rf_n_jobs
            ),
        ),
        (
            MODEL_NAME_HYBRID_SVM,
            lambda: SVC(kernel=svm_kernel, C=svm_c, probability=True, random_state=seed),
        ),
    ]

    results: List[CVSummary] = []
    for model_name, factory in factories:
        results.append(
            _evaluate_cv_folds(
                X_features=X_features,
                y=y_arr,
                splits=stratified_splits,
                model_name=model_name,
                cv_strategy="StratifiedKFold",
                clf_factory=factory,
            )
        )

    if groups is not None:
        groups_arr = np.asarray(groups).reshape(-1)
        n_unique_groups = len(np.unique(groups_arr))
        grp_splits_k = min(eff_splits, n_unique_groups)
        if grp_splits_k >= 2:
            sgkf = StratifiedGroupKFold(n_splits=grp_splits_k, shuffle=True, random_state=seed)
            group_splits = list(sgkf.split(X_features, y_arr, groups=groups_arr))
            for model_name, factory in factories:
                results.append(
                    _evaluate_cv_folds(
                        X_features=X_features,
                        y=y_arr,
                        splits=group_splits,
                        model_name=model_name,
                        cv_strategy="StratifiedGroupKFold",
                        clf_factory=factory,
                    )
                )

    return results


# ---------------------------------------------------------------------------
# External 4-Class Transfer Helper (SARTAJ Training/ -> Testing/)
# ---------------------------------------------------------------------------


def evaluate_external_4class_transfer(
    feature_extractor: keras.Model,
    X_ext_train: np.ndarray,
    y_ext_train_4class: np.ndarray,
    X_ext_test: np.ndarray,
    y_ext_test_4class: np.ndarray,
    batch_size: int = 32,
    rf_n_estimators: int = 100,
    rf_n_jobs: int = -1,
    svm_kernel: str = "rbf",
    svm_c: float = 1.0,
    seed: int = DEFAULT_SEED,
    class_names: Tuple[str, ...] = SARTAJ_CLASS_NAMES,
) -> List[External4ClassResult]:
    """Evaluate BR35H-fine-tuned EfficientNetB0 features + RF/SVM on 4-class SARTAJ."""
    X_tr_feat, X_te_feat, _, _ = extract_deep_features(
        feature_extractor, X_ext_train, X_ext_test, batch_size=batch_size
    )
    X_tr_scaled, X_te_scaled, _ = scale_features(X_tr_feat, X_te_feat)

    classifiers = [
        (
            f"{MODEL_NAME_HYBRID_RF} (4-Class SARTAJ)",
            RandomForestClassifier(
                n_estimators=rf_n_estimators, random_state=seed, n_jobs=rf_n_jobs
            ),
        ),
        (
            f"{MODEL_NAME_HYBRID_SVM} (4-Class SARTAJ)",
            SVC(kernel=svm_kernel, C=svm_c, probability=True, random_state=seed),
        ),
    ]

    results: List[External4ClassResult] = []
    labels_all = list(range(len(class_names)))

    for name, clf in classifiers:
        t0 = time.perf_counter()
        clf.fit(X_tr_scaled, y_ext_train_4class)
        fit_s = time.perf_counter() - t0

        y_pred = np.asarray(clf.predict(X_te_scaled), dtype=np.int32)
        y_proba = clf.predict_proba(X_te_scaled)

        acc = float(accuracy_score(y_ext_test_4class, y_pred))
        m_prec = float(precision_score(y_ext_test_4class, y_pred, average="macro", zero_division=0))
        m_rec = float(recall_score(y_ext_test_4class, y_pred, average="macro", zero_division=0))
        m_f1 = float(f1_score(y_ext_test_4class, y_pred, average="macro", zero_division=0))
        w_f1 = float(f1_score(y_ext_test_4class, y_pred, average="weighted", zero_division=0))

        try:
            if len(np.unique(y_ext_test_4class)) == len(clf.classes_):
                auc_ovr = float(
                    roc_auc_score(y_ext_test_4class, y_proba, multi_class="ovr", average="macro")
                )
            else:
                auc_ovr = float("nan")
        except ValueError:
            auc_ovr = float("nan")

        cm = confusion_matrix(y_ext_test_4class, y_pred, labels=labels_all)
        report = classification_report(
            y_ext_test_4class,
            y_pred,
            labels=labels_all,
            target_names=list(class_names),
            output_dict=True,
            zero_division=0,
        )

        res = External4ClassResult(
            model_name=name,
            accuracy=acc,
            accuracy_pct=acc * 100.0,
            macro_precision=m_prec,
            macro_recall=m_rec,
            macro_f1=m_f1,
            weighted_f1=w_f1,
            roc_auc_ovr=auc_ovr,
            fit_time_s=float(fit_s),
            cm=cm,
            per_class_report=report,
        )
        logger.info(
            "[External 4-Class | %s] Acc=%.2f%% | Macro-F1=%.4f | OvR-AUC=%.4f",
            name,
            res.accuracy_pct,
            res.macro_f1,
            res.roc_auc_ovr if np.isfinite(res.roc_auc_ovr) else -1.0,
        )
        results.append(res)

    return results
