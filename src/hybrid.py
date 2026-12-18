"""Iteration 2 dual-backbone 2-View TTA feature extraction, leak-free hybrid pipelines, and shortcut baselines.

Key methodological invariants:
    1. **2-View TTA Feature Extraction**: Averages GAP embeddings over original and
       horizontally flipped MRI scans (``0.5 * (f(x) + f(hflip(x)))`` cast to ``float32``).
       Concatenates EfficientNetB0 (1280-D) + DenseNet121 (1024-D) = **2,304-D** fused
       embeddings.
    2. **Group-Aware 5-Fold CV**: Precomputes ``StratifiedGroupKFold(n_splits=5)`` splits
       on ``X_train`` ONLY (with graceful fallback on tiny smoke datasets). All scalers,
       PCA projections, hyperparameter searches, and probability calibrators run strictly
       inside ``sklearn.pipeline.Pipeline`` with ``cv=cv_splits`` (zero test leakage).
    3. **6 Leak-Free Hybrid Models** (grids ordered strong -> weak regularization):
       - ``EffB0-TTA + RBF-SVM`` (``StandardScaler -> PCA(0.95) -> SVC(rbf)``)
       - ``DenseNet121-TTA + RBF-SVM`` (``StandardScaler -> PCA(0.95) -> SVC(rbf)``)
       - ``Fused (2304-D) + L2 LogReg`` (``StandardScaler -> LogisticRegression``)
       - ``Fused (2304-D) + Regularized RF`` (``RandomForestClassifier``)
       - ``Fused (2304-D) + RBF-SVM`` (``StandardScaler -> PCA(0.95) -> SVC(rbf)``)
       - ``Calibrated Soft-Voting Ensemble`` (Platt-calibrated Fused SVM + LogReg + RF)
    4. **Shortcut Baselines**: 64x64 thumbnail 1-NN and non-pixel metadata-only RF to
       quantify dataset memorization / metadata shortcuts vs genuine visual learning.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from config import (
    DEFAULT_SEED,
    MODEL_NAME_DENSE_SVM,
    MODEL_NAME_EFF_SVM,
    MODEL_NAME_ENSEMBLE,
    MODEL_NAME_FUSED_LR,
    MODEL_NAME_FUSED_RF,
    MODEL_NAME_FUSED_SVM,
    MODEL_NAME_HYBRID_RF,
    MODEL_NAME_HYBRID_SVM,
    MODEL_NAME_METADATA_RF,
    MODEL_NAME_THUMBNAIL_1NN,
)

if TYPE_CHECKING:
    from tensorflow import keras

logger = logging.getLogger(__name__)

METADATA_FEATURE_COLS: Tuple[str, ...] = (
    "orig_h",
    "orig_w",
    "aspect_ratio",
    "area",
    "file_size",
    "mean_intensity",
)


@dataclass
class TrainedHybridModel:
    """Container for a trained classical ML pipeline with Train, Group OOF CV, and Test outputs."""

    name: str
    classifier: Any
    train_time_seconds: float
    y_prob: np.ndarray
    y_pred: np.ndarray
    y_train_prob: Optional[np.ndarray] = None
    y_train_pred: Optional[np.ndarray] = None
    y_oof_prob: Optional[np.ndarray] = None
    y_oof_pred: Optional[np.ndarray] = None
    oof_accuracy: Optional[float] = None
    oof_roc_auc: Optional[float] = None
    best_params: Dict[str, Any] = field(default_factory=dict)
    cv_best_score: Optional[float] = None


@dataclass
class CalibratedSoftVotingEnsemble:
    """Equal-weight soft-voting ensemble of Platt-calibrated classifiers."""

    estimators: Dict[str, CalibratedClassifierCV]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        probs = [_positive_class_probabilities(clf, X) for clf in self.estimators.values()]
        mean_pos = np.mean(probs, axis=0)
        return np.column_stack([1.0 - mean_pos, mean_pos])

    def predict(self, X: np.ndarray) -> np.ndarray:
        pos = self.predict_proba(X)[:, 1]
        return (pos >= 0.5).astype(np.int32)

    @property
    def classes_(self) -> np.ndarray:
        return np.array([0, 1], dtype=np.int32)


@dataclass
class HybridPipelineResult:
    """Outputs of the complete Iteration 2 dual-backbone TTA hybrid ML suite."""

    effnet_extractor: keras.Model
    densenet_extractor: keras.Model
    effnet_feature_dim: int
    densenet_feature_dim: int
    fused_feature_dim: int
    extraction_time_seconds: float
    cv_splits_count: int
    models: List[TrainedHybridModel]
    eff_svm: TrainedHybridModel
    dense_svm: TrainedHybridModel
    fused_lr: TrainedHybridModel
    fused_rf: TrainedHybridModel
    fused_svm: TrainedHybridModel
    ensemble: TrainedHybridModel


def _positive_class_probabilities(classifier: Any, X: np.ndarray) -> np.ndarray:
    """Return 1D probability scores for the positive class (Tumor = 1)."""
    proba = classifier.predict_proba(X)
    classes = list(getattr(classifier, "classes_", [0, 1]))
    if 1 in classes:
        pos_idx = classes.index(1)
        return np.asarray(proba[:, pos_idx], dtype=np.float64)
    return np.zeros(len(X), dtype=np.float64)


def build_feature_extractor(
    model: keras.Model,
    layer_name: str = "deep_features",
    extractor_name: Optional[str] = None,
) -> keras.Model:
    """Truncate a fine-tuned Functional model at *layer_name* (e.g., ``deep_features``)."""
    from tensorflow import keras

    feature_layer = model.get_layer(layer_name)
    name = extractor_name or f"{model.name}_FeatureExtractor"
    return keras.Model(inputs=model.input, outputs=feature_layer.output, name=name)


def extract_deep_features_tta(
    feature_extractor: keras.Model,
    X: np.ndarray,
    batch_size: int = 32,
    use_tta: bool = True,
) -> np.ndarray:
    """Extract 2-View TTA deep features: ``0.5 * (f(x) + f(hflip(x)))`` cast to ``float32``."""
    feat_orig = np.asarray(
        feature_extractor.predict(X, batch_size=batch_size, verbose=0),
        dtype=np.float32,
    )
    if not use_tta:
        return feat_orig

    X_flip = X[:, :, ::-1, :]
    feat_flip = np.asarray(
        feature_extractor.predict(X_flip, batch_size=batch_size, verbose=0),
        dtype=np.float32,
    )
    return (0.5 * (feat_orig + feat_flip)).astype(np.float32, copy=False)


def extract_deep_features(
    feature_extractor: keras.Model,
    X_train: np.ndarray,
    X_test: np.ndarray,
    batch_size: int = 32,
    use_tta: bool = True,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Extract deep feature vectors (with optional 2-View TTA) for train and test sets."""
    start_time = time.perf_counter()
    X_train_features = extract_deep_features_tta(
        feature_extractor, X_train, batch_size=batch_size, use_tta=use_tta
    )
    X_test_features = extract_deep_features_tta(
        feature_extractor, X_test, batch_size=batch_size, use_tta=use_tta
    )
    extraction_time = time.perf_counter() - start_time

    if X_train_features.ndim != 2 or X_test_features.ndim != 2:
        raise ValueError(
            "Expected 2D deep feature arrays (N, D), got shapes "
            f"{X_train_features.shape} and {X_test_features.shape}."
        )

    logger.info(
        "Extracted deep features (tta=%s) in %.2fs: train=%s, test=%s",
        use_tta,
        extraction_time,
        X_train_features.shape,
        X_test_features.shape,
    )
    return X_train_features, X_test_features, float(extraction_time)


def extract_dual_backbone_features(
    effnet_model: keras.Model,
    densenet_model: keras.Model,
    X_train: np.ndarray,
    X_test: np.ndarray,
    layer_name: str = "deep_features",
    batch_size: int = 32,
    use_tta: bool = True,
) -> Tuple[
    keras.Model,
    keras.Model,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    float,
]:
    """Extract 2-View TTA embeddings for EfficientNetB0 (1280-D), DenseNet121 (1024-D), and Fused (2304-D)."""
    eff_ext = build_feature_extractor(
        effnet_model, layer_name=layer_name, extractor_name="EfficientNetB0_FeatureExtractor"
    )
    dense_ext = build_feature_extractor(
        densenet_model, layer_name=layer_name, extractor_name="DenseNet121_FeatureExtractor"
    )

    t0 = time.perf_counter()
    eff_tr = extract_deep_features_tta(eff_ext, X_train, batch_size=batch_size, use_tta=use_tta)
    eff_te = extract_deep_features_tta(eff_ext, X_test, batch_size=batch_size, use_tta=use_tta)
    dense_tr = extract_deep_features_tta(dense_ext, X_train, batch_size=batch_size, use_tta=use_tta)
    dense_te = extract_deep_features_tta(dense_ext, X_test, batch_size=batch_size, use_tta=use_tta)
    fused_tr = np.concatenate([eff_tr, dense_tr], axis=1).astype(np.float32, copy=False)
    fused_te = np.concatenate([eff_te, dense_te], axis=1).astype(np.float32, copy=False)
    elapsed = time.perf_counter() - t0

    logger.info(
        "Dual-backbone 2-View TTA extraction done in %.2fs: EffB0=%s, DenseNet121=%s, Fused=%s",
        elapsed,
        eff_tr.shape,
        dense_tr.shape,
        fused_tr.shape,
    )
    return eff_ext, dense_ext, eff_tr, eff_te, dense_tr, dense_te, fused_tr, fused_te, float(elapsed)


def build_group_cv_splits(
    y_train: np.ndarray,
    groups_train: Optional[np.ndarray] = None,
    n_splits: int = 5,
    seed: int = DEFAULT_SEED,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Precompute group-aware stratified CV splits on ``X_train`` ONLY.

    Uses ``StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)`` when
    sufficient distinct groups exist per class, falling back gracefully to fewer folds
    or ``StratifiedKFold`` on tiny smoke-test datasets.
    """
    n_samples = len(y_train)
    _, class_counts = np.unique(y_train, return_counts=True)
    min_class_count = int(class_counts.min()) if len(class_counts) > 0 else 0

    if groups_train is not None and len(groups_train) == n_samples:
        unique_groups = np.unique(groups_train)
        max_k = min(n_splits, len(unique_groups), min_class_count)
        for k in range(max_k, 1, -1):
            try:
                sgkf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
                splits = list(sgkf.split(np.zeros(n_samples), y_train, groups_train))
                valid = all(
                    len(np.unique(y_train[tr])) >= 2 and len(np.unique(y_train[va])) >= 2
                    for tr, va in splits
                )
                if valid:
                    return splits
            except ValueError:
                continue

    fallback_k = max(2, min(n_splits, min_class_count))
    logger.warning(
        "Insufficient distinct groups for %d-fold StratifiedGroupKFold; "
        "falling back to StratifiedKFold(n_splits=%d).",
        n_splits,
        fallback_k,
    )
    skf = StratifiedKFold(n_splits=fallback_k, shuffle=True, random_state=seed)
    return list(skf.split(np.zeros(n_samples), y_train))


def _compute_oof_predictions(
    estimator: Any,
    X_train: np.ndarray,
    y_train: np.ndarray,
    cv_splits: Sequence[Tuple[np.ndarray, np.ndarray]],
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """Compute leak-free out-of-fold probabilities and metrics across *cv_splits*."""
    oof_prob = np.zeros(len(y_train), dtype=np.float64)
    for tr_idx, va_idx in cv_splits:
        fold_est = clone(estimator)
        fold_est.fit(X_train[tr_idx], y_train[tr_idx])
        oof_prob[va_idx] = _positive_class_probabilities(fold_est, X_train[va_idx])
    oof_pred = (oof_prob >= 0.5).astype(np.int32)
    oof_acc = float(accuracy_score(y_train, oof_pred))
    oof_auc = (
        float(roc_auc_score(y_train, oof_prob)) if len(np.unique(y_train)) >= 2 else float("nan")
    )
    return oof_prob, oof_pred, oof_acc, oof_auc


def _fit_grid_svm_pipeline(
    model_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    cv_splits: Sequence[Tuple[np.ndarray, np.ndarray]],
    pca_variance: float = 0.95,
    seed: int = DEFAULT_SEED,
    smoke_test: bool = False,
) -> TrainedHybridModel:
    """Tune ``StandardScaler -> PCA(0.95) -> SVC(rbf)`` via group CV (strong -> weak reg)."""
    search_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=pca_variance, svd_solver="full", random_state=seed)),
            ("svc", SVC(kernel="rbf", probability=False, random_state=seed)),
        ]
    )
    param_grid = (
        {"svc__C": [0.1, 1.0], "svc__gamma": ["scale"]}
        if smoke_test
        else {"svc__C": [0.1, 1.0, 10.0], "svc__gamma": [1e-4, 1e-3, "scale"]}
    )

    t0 = time.perf_counter()
    gs = GridSearchCV(
        estimator=search_pipe,
        param_grid=param_grid,
        scoring="roc_auc",
        cv=cv_splits,
        n_jobs=-1,
        refit=False,
    )
    gs.fit(X_train, y_train)
    best_params = dict(gs.best_params_)
    cv_best_score = float(gs.best_score_)

    # Refit best pipeline with probability=True on full X_train
    best_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=pca_variance, svd_solver="full", random_state=seed)),
            (
                "svc",
                SVC(
                    kernel="rbf",
                    C=best_params["svc__C"],
                    gamma=best_params["svc__gamma"],
                    probability=True,
                    random_state=seed,
                ),
            ),
        ]
    )
    oof_prob, oof_pred, oof_acc, oof_auc = _compute_oof_predictions(
        best_pipe, X_train, y_train, cv_splits
    )
    best_pipe.fit(X_train, y_train)
    train_time = time.perf_counter() - t0

    y_train_prob = _positive_class_probabilities(best_pipe, X_train)
    y_train_pred = (y_train_prob >= 0.5).astype(np.int32)
    y_prob = _positive_class_probabilities(best_pipe, X_test)
    y_pred = (y_prob >= 0.5).astype(np.int32)

    logger.info(
        "[%s] Best params=%s | Group OOF Acc=%.2f%% | OOF AUC=%.4f | Time=%.2fs",
        model_name,
        best_params,
        oof_acc * 100.0,
        oof_auc,
        train_time,
    )
    return TrainedHybridModel(
        name=model_name,
        classifier=best_pipe,
        train_time_seconds=float(train_time),
        y_prob=y_prob,
        y_pred=y_pred,
        y_train_prob=y_train_prob,
        y_train_pred=y_train_pred,
        y_oof_prob=oof_prob,
        y_oof_pred=oof_pred,
        oof_accuracy=oof_acc,
        oof_roc_auc=oof_auc,
        best_params=best_params,
        cv_best_score=cv_best_score,
    )


def _fit_grid_logreg_pipeline(
    model_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    cv_splits: Sequence[Tuple[np.ndarray, np.ndarray]],
    seed: int = DEFAULT_SEED,
    smoke_test: bool = False,
) -> TrainedHybridModel:
    """Tune ``StandardScaler -> LogisticRegression(L2, max_iter=5000)`` via group CV."""
    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("lr", LogisticRegression(max_iter=5000, random_state=seed)),
        ]
    )
    param_grid = (
        {"lr__C": [1e-2, 1.0]}
        if smoke_test
        else {"lr__C": [1e-3, 1e-2, 1e-1, 1.0]}
    )

    t0 = time.perf_counter()
    gs = GridSearchCV(
        estimator=pipe,
        param_grid=param_grid,
        scoring="roc_auc",
        cv=cv_splits,
        n_jobs=-1,
        refit=True,
    )
    gs.fit(X_train, y_train)
    best_pipe = gs.best_estimator_
    best_params = dict(gs.best_params_)
    cv_best_score = float(gs.best_score_)

    oof_prob, oof_pred, oof_acc, oof_auc = _compute_oof_predictions(
        best_pipe, X_train, y_train, cv_splits
    )
    train_time = time.perf_counter() - t0

    y_train_prob = _positive_class_probabilities(best_pipe, X_train)
    y_train_pred = (y_train_prob >= 0.5).astype(np.int32)
    y_prob = _positive_class_probabilities(best_pipe, X_test)
    y_pred = (y_prob >= 0.5).astype(np.int32)

    logger.info(
        "[%s] Best params=%s | Group OOF Acc=%.2f%% | OOF AUC=%.4f | Time=%.2fs",
        model_name,
        best_params,
        oof_acc * 100.0,
        oof_auc,
        train_time,
    )
    return TrainedHybridModel(
        name=model_name,
        classifier=best_pipe,
        train_time_seconds=float(train_time),
        y_prob=y_prob,
        y_pred=y_pred,
        y_train_prob=y_train_prob,
        y_train_pred=y_train_pred,
        y_oof_prob=oof_prob,
        y_oof_pred=oof_pred,
        oof_accuracy=oof_acc,
        oof_roc_auc=oof_auc,
        best_params=best_params,
        cv_best_score=cv_best_score,
    )


def _fit_grid_rf_pipeline(
    model_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    cv_splits: Sequence[Tuple[np.ndarray, np.ndarray]],
    n_estimators: int = 300,
    seed: int = DEFAULT_SEED,
    n_jobs: int = -1,
    smoke_test: bool = False,
) -> TrainedHybridModel:
    """Tune regularized ``RandomForestClassifier`` via group CV (strong -> weak reg)."""
    n_trees = min(n_estimators, 50) if smoke_test else n_estimators
    pipe = Pipeline(
        [
            (
                "rf",
                RandomForestClassifier(
                    n_estimators=n_trees,
                    max_features="sqrt",
                    random_state=seed,
                    n_jobs=n_jobs,
                ),
            )
        ]
    )
    param_grid = (
        {"rf__max_depth": [6, None], "rf__min_samples_leaf": [2]}
        if smoke_test
        else {"rf__max_depth": [6, 12, None], "rf__min_samples_leaf": [5, 2]}
    )

    t0 = time.perf_counter()
    gs = GridSearchCV(
        estimator=pipe,
        param_grid=param_grid,
        scoring="roc_auc",
        cv=cv_splits,
        n_jobs=-1,
        refit=True,
    )
    gs.fit(X_train, y_train)
    best_pipe = gs.best_estimator_
    best_params = dict(gs.best_params_)
    cv_best_score = float(gs.best_score_)

    oof_prob, oof_pred, oof_acc, oof_auc = _compute_oof_predictions(
        best_pipe, X_train, y_train, cv_splits
    )
    train_time = time.perf_counter() - t0

    y_train_prob = _positive_class_probabilities(best_pipe, X_train)
    y_train_pred = (y_train_prob >= 0.5).astype(np.int32)
    y_prob = _positive_class_probabilities(best_pipe, X_test)
    y_pred = (y_prob >= 0.5).astype(np.int32)

    logger.info(
        "[%s] Best params=%s | Group OOF Acc=%.2f%% | OOF AUC=%.4f | Time=%.2fs",
        model_name,
        best_params,
        oof_acc * 100.0,
        oof_auc,
        train_time,
    )
    return TrainedHybridModel(
        name=model_name,
        classifier=best_pipe,
        train_time_seconds=float(train_time),
        y_prob=y_prob,
        y_pred=y_pred,
        y_train_prob=y_train_prob,
        y_train_pred=y_train_pred,
        y_oof_prob=oof_prob,
        y_oof_pred=oof_pred,
        oof_accuracy=oof_acc,
        oof_roc_auc=oof_auc,
        best_params=best_params,
        cv_best_score=cv_best_score,
    )


def _fit_calibrated_soft_voting_ensemble(
    fused_svm: TrainedHybridModel,
    fused_lr: TrainedHybridModel,
    fused_rf: TrainedHybridModel,
    X_fused_train: np.ndarray,
    y_train: np.ndarray,
    X_fused_test: np.ndarray,
    cv_splits: Sequence[Tuple[np.ndarray, np.ndarray]],
) -> TrainedHybridModel:
    """Wrap best Fused SVM, LogReg, and RF in Platt ``CalibratedClassifierCV(cv=cv_splits)``."""
    t0 = time.perf_counter()
    calibrated_estimators: Dict[str, CalibratedClassifierCV] = {}
    base_models = {
        "fused_svm": fused_svm.classifier,
        "fused_lr": fused_lr.classifier,
        "fused_rf": fused_rf.classifier,
    }
    for key, base_est in base_models.items():
        cal = CalibratedClassifierCV(
            estimator=clone(base_est),
            method="sigmoid",
            cv=cv_splits,
        )
        cal.fit(X_fused_train, y_train)
        calibrated_estimators[key] = cal

    ensemble = CalibratedSoftVotingEnsemble(estimators=calibrated_estimators)
    train_time = time.perf_counter() - t0

    y_train_prob = _positive_class_probabilities(ensemble, X_fused_train)
    y_train_pred = (y_train_prob >= 0.5).astype(np.int32)
    y_prob = _positive_class_probabilities(ensemble, X_fused_test)
    y_pred = (y_prob >= 0.5).astype(np.int32)

    # Strictly out-of-fold ensemble probabilities averaged across base models' group OOF CV
    oof_prob = (
        np.asarray(fused_svm.y_oof_prob, dtype=np.float64)
        + np.asarray(fused_lr.y_oof_prob, dtype=np.float64)
        + np.asarray(fused_rf.y_oof_prob, dtype=np.float64)
    ) / 3.0
    oof_pred = (oof_prob >= 0.5).astype(np.int32)
    oof_acc = float(accuracy_score(y_train, oof_pred))
    oof_auc = (
        float(roc_auc_score(y_train, oof_prob)) if len(np.unique(y_train)) >= 2 else float("nan")
    )

    logger.info(
        "[%s] Group OOF Acc=%.2f%% | OOF AUC=%.4f | Time=%.2fs",
        MODEL_NAME_ENSEMBLE,
        oof_acc * 100.0,
        oof_auc,
        train_time,
    )
    return TrainedHybridModel(
        name=MODEL_NAME_ENSEMBLE,
        classifier=ensemble,
        train_time_seconds=float(train_time),
        y_prob=y_prob,
        y_pred=y_pred,
        y_train_prob=y_train_prob,
        y_train_pred=y_train_pred,
        y_oof_prob=oof_prob,
        y_oof_pred=oof_pred,
        oof_accuracy=oof_acc,
        oof_roc_auc=oof_auc,
        best_params={"calibration": "sigmoid", "weights": "equal(svm,lr,rf)"},
        cv_best_score=oof_auc,
    )


def run_dual_hybrid_pipeline(
    effnet_model: keras.Model,
    densenet_model: keras.Model,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    groups_train: Optional[np.ndarray] = None,
    layer_name: str = "deep_features",
    batch_size: int = 32,
    use_tta: bool = True,
    cv_folds: int = 5,
    pca_variance: float = 0.95,
    rf_n_estimators: int = 300,
    rf_n_jobs: int = -1,
    seed: int = DEFAULT_SEED,
    smoke_test: bool = False,
) -> HybridPipelineResult:
    """Execute the complete Iteration 2 dual-backbone 2-View TTA + 6 hybrid model suite."""
    (
        eff_ext,
        dense_ext,
        eff_tr,
        eff_te,
        dense_tr,
        dense_te,
        fused_tr,
        fused_te,
        extraction_time,
    ) = extract_dual_backbone_features(
        effnet_model=effnet_model,
        densenet_model=densenet_model,
        X_train=X_train,
        X_test=X_test,
        layer_name=layer_name,
        batch_size=batch_size,
        use_tta=use_tta,
    )

    cv_splits = build_group_cv_splits(
        y_train=y_train,
        groups_train=groups_train,
        n_splits=min(cv_folds, 3) if smoke_test else cv_folds,
        seed=seed,
    )

    eff_svm = _fit_grid_svm_pipeline(
        model_name=MODEL_NAME_EFF_SVM,
        X_train=eff_tr,
        y_train=y_train,
        X_test=eff_te,
        cv_splits=cv_splits,
        pca_variance=pca_variance,
        seed=seed,
        smoke_test=smoke_test,
    )
    dense_svm = _fit_grid_svm_pipeline(
        model_name=MODEL_NAME_DENSE_SVM,
        X_train=dense_tr,
        y_train=y_train,
        X_test=dense_te,
        cv_splits=cv_splits,
        pca_variance=pca_variance,
        seed=seed,
        smoke_test=smoke_test,
    )
    fused_lr = _fit_grid_logreg_pipeline(
        model_name=MODEL_NAME_FUSED_LR,
        X_train=fused_tr,
        y_train=y_train,
        X_test=fused_te,
        cv_splits=cv_splits,
        seed=seed,
        smoke_test=smoke_test,
    )
    fused_rf = _fit_grid_rf_pipeline(
        model_name=MODEL_NAME_FUSED_RF,
        X_train=fused_tr,
        y_train=y_train,
        X_test=fused_te,
        cv_splits=cv_splits,
        n_estimators=rf_n_estimators,
        seed=seed,
        n_jobs=rf_n_jobs,
        smoke_test=smoke_test,
    )
    fused_svm = _fit_grid_svm_pipeline(
        model_name=MODEL_NAME_FUSED_SVM,
        X_train=fused_tr,
        y_train=y_train,
        X_test=fused_te,
        cv_splits=cv_splits,
        pca_variance=pca_variance,
        seed=seed,
        smoke_test=smoke_test,
    )
    ensemble = _fit_calibrated_soft_voting_ensemble(
        fused_svm=fused_svm,
        fused_lr=fused_lr,
        fused_rf=fused_rf,
        X_fused_train=fused_tr,
        y_train=y_train,
        X_fused_test=fused_te,
        cv_splits=cv_splits,
    )

    models = [eff_svm, dense_svm, fused_lr, fused_rf, fused_svm, ensemble]
    return HybridPipelineResult(
        effnet_extractor=eff_ext,
        densenet_extractor=dense_ext,
        effnet_feature_dim=int(eff_tr.shape[1]),
        densenet_feature_dim=int(dense_tr.shape[1]),
        fused_feature_dim=int(fused_tr.shape[1]),
        extraction_time_seconds=extraction_time,
        cv_splits_count=len(cv_splits),
        models=models,
        eff_svm=eff_svm,
        dense_svm=dense_svm,
        fused_lr=fused_lr,
        fused_rf=fused_rf,
        fused_svm=fused_svm,
        ensemble=ensemble,
    )


def run_thumbnail_1nn_baseline(
    thumbnails_train: np.ndarray,
    y_train: np.ndarray,
    thumbnails_test: np.ndarray,
    groups_train: Optional[np.ndarray] = None,
    cv_splits: Optional[Sequence[Tuple[np.ndarray, np.ndarray]]] = None,
    seed: int = DEFAULT_SEED,
) -> TrainedHybridModel:
    """Zero-learning 1-NN cosine baseline on 64x64 z-scored thumbnails (near-duplicate detector)."""
    clf = KNeighborsClassifier(n_neighbors=1, metric="cosine", n_jobs=-1)
    splits = (
        list(cv_splits)
        if cv_splits is not None
        else build_group_cv_splits(y_train=y_train, groups_train=groups_train, n_splits=5, seed=seed)
    )

    t0 = time.perf_counter()
    oof_prob, oof_pred, oof_acc, oof_auc = _compute_oof_predictions(
        clf, thumbnails_train, y_train, splits
    )
    clf.fit(thumbnails_train, y_train)
    train_time = time.perf_counter() - t0

    y_train_prob = _positive_class_probabilities(clf, thumbnails_train)
    y_train_pred = (y_train_prob >= 0.5).astype(np.int32)
    y_prob = _positive_class_probabilities(clf, thumbnails_test)
    y_pred = (y_prob >= 0.5).astype(np.int32)

    logger.info(
        "[%s] Group OOF Acc=%.2f%% | Test Acc=%.2f%% (shortcut diagnostic)",
        MODEL_NAME_THUMBNAIL_1NN,
        oof_acc * 100.0,
        float(accuracy_score(y_train, y_train_pred)) * 100.0 if len(y_pred) == 0 else 0.0,
    )
    return TrainedHybridModel(
        name=MODEL_NAME_THUMBNAIL_1NN,
        classifier=clf,
        train_time_seconds=float(train_time),
        y_prob=y_prob,
        y_pred=y_pred,
        y_train_prob=y_train_prob,
        y_train_pred=y_train_pred,
        y_oof_prob=oof_prob,
        y_oof_pred=oof_pred,
        oof_accuracy=oof_acc,
        oof_roc_auc=oof_auc,
        best_params={"n_neighbors": 1, "metric": "cosine"},
        cv_best_score=oof_auc,
    )


def run_metadata_rf_baseline(
    metadata_train: pd.DataFrame,
    y_train: np.ndarray,
    metadata_test: pd.DataFrame,
    groups_train: Optional[np.ndarray] = None,
    cv_splits: Optional[Sequence[Tuple[np.ndarray, np.ndarray]]] = None,
    feature_cols: Sequence[str] = METADATA_FEATURE_COLS,
    n_estimators: int = 200,
    seed: int = DEFAULT_SEED,
) -> TrainedHybridModel:
    """Non-pixel metadata-only RF baseline (H, W, aspect, area, file_size, mean_intensity)."""
    cols = [c for c in feature_cols if c in metadata_train.columns and c in metadata_test.columns]
    if not cols:
        raise ValueError(
            f"None of metadata feature columns {list(feature_cols)} found in metadata DataFrame."
        )

    X_meta_tr = metadata_train[cols].to_numpy(dtype=np.float32)
    X_meta_te = metadata_test[cols].to_numpy(dtype=np.float32)
    splits = (
        list(cv_splits)
        if cv_splits is not None
        else build_group_cv_splits(y_train=y_train, groups_train=groups_train, n_splits=5, seed=seed)
    )

    clf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=10,
        min_samples_leaf=2,
        random_state=seed,
        n_jobs=-1,
    )

    t0 = time.perf_counter()
    oof_prob, oof_pred, oof_acc, oof_auc = _compute_oof_predictions(
        clf, X_meta_tr, y_train, splits
    )
    clf.fit(X_meta_tr, y_train)
    train_time = time.perf_counter() - t0

    y_train_prob = _positive_class_probabilities(clf, X_meta_tr)
    y_train_pred = (y_train_prob >= 0.5).astype(np.int32)
    y_prob = _positive_class_probabilities(clf, X_meta_te)
    y_pred = (y_prob >= 0.5).astype(np.int32)

    return TrainedHybridModel(
        name=MODEL_NAME_METADATA_RF,
        classifier=clf,
        train_time_seconds=float(train_time),
        y_prob=y_prob,
        y_pred=y_pred,
        y_train_prob=y_train_prob,
        y_train_pred=y_train_pred,
        y_oof_prob=oof_prob,
        y_oof_pred=oof_pred,
        oof_accuracy=oof_acc,
        oof_roc_auc=oof_auc,
        best_params={"features": cols, "n_estimators": n_estimators},
        cv_best_score=oof_auc,
    )


# ---------------------------------------------------------------------------
# Legacy Iteration 1 helpers retained for backward compatibility
# ---------------------------------------------------------------------------


def scale_features(
    X_train_features: np.ndarray,
    X_test_features: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, StandardScaler]:
    """Fit ``StandardScaler`` ONLY on training features, then transform train and test."""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_features)
    X_test_scaled = scaler.transform(X_test_features)
    return X_train_scaled, X_test_scaled, scaler


def train_random_forest(
    X_train_scaled: np.ndarray,
    y_train: np.ndarray,
    X_test_scaled: np.ndarray,
    n_estimators: int = 100,
    random_state: int = DEFAULT_SEED,
    n_jobs: int = -1,
) -> TrainedHybridModel:
    """Legacy single-backbone Random Forest helper."""
    clf = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=random_state,
        n_jobs=n_jobs,
    )
    start_time = time.perf_counter()
    clf.fit(X_train_scaled, y_train)
    train_time = time.perf_counter() - start_time
    y_prob = _positive_class_probabilities(clf, X_test_scaled)
    y_pred = np.asarray(clf.predict(X_test_scaled), dtype=np.int32)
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
    """Legacy single-backbone SVM helper."""
    clf = SVC(kernel=kernel, C=C, probability=True, random_state=random_state)
    start_time = time.perf_counter()
    clf.fit(X_train_scaled, y_train)
    train_time = time.perf_counter() - start_time
    y_prob = _positive_class_probabilities(clf, X_test_scaled)
    y_pred = np.asarray(clf.predict(X_test_scaled), dtype=np.int32)
    return TrainedHybridModel(
        name=MODEL_NAME_HYBRID_SVM,
        classifier=clf,
        train_time_seconds=float(train_time),
        y_prob=y_prob,
        y_pred=y_pred,
    )
