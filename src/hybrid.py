"""Hybrid deep feature extraction + classical ML classifiers (Random Forest & SVM).

Implements Models 3 and 4 from Paper Section II.C:
    1. Truncate the fine-tuned EfficientNetB0 model at its ``deep_features``
       (``GlobalAveragePooling2D``) layer to extract 1280-D feature embeddings.
    2. Strict featurization ordering: fit ``StandardScaler`` ONLY on training deep
       features, then transform both train and test embeddings (zero data leakage).
    3. Model 3 — Deep Features + Random Forest (``n_estimators=100, random_state=42``).
    4. Model 4 — Deep Features + SVM (Proposed Optimal; ``kernel='rbf', probability=True``).
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Tuple

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from config import DEFAULT_SEED, MODEL_NAME_HYBRID_RF, MODEL_NAME_HYBRID_SVM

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
    extraction_time_seconds: float
    rf_result: TrainedHybridModel
    svm_result: TrainedHybridModel


def build_feature_extractor(
    efficientnet_model: keras.Model,
    layer_name: str = "deep_features",
) -> keras.Model:
    """Truncate a fine-tuned Functional EfficientNetB0 model at *layer_name*.

    Args:
        efficientnet_model: Trained Keras Functional model containing *layer_name*.
        layer_name: Name of the ``GlobalAveragePooling2D`` feature layer
            (default ``'deep_features'``, producing 1280-D embeddings).

    Returns:
        Keras Functional model mapping ``(224, 224, 3)`` RGB inputs to 1280-D vectors.
    """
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
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Extract deep feature vectors for both training and test MRI sets.

    Returns:
        ``(X_train_features, X_test_features, extraction_time_seconds)``.
    """
    start_time = time.perf_counter()
    X_train_features = np.asarray(
        feature_extractor.predict(X_train, batch_size=batch_size, verbose=0),
        dtype=np.float32,
    )
    X_test_features = np.asarray(
        feature_extractor.predict(X_test, batch_size=batch_size, verbose=0),
        dtype=np.float32,
    )
    extraction_time = time.perf_counter() - start_time

    if X_train_features.ndim != 2 or X_test_features.ndim != 2:
        raise ValueError(
            "Expected 2D deep feature arrays (N, D), got shapes "
            f"{X_train_features.shape} and {X_test_features.shape}."
        )

    logger.info(
        "Extracted deep features in %.2fs: train=%s, test=%s",
        extraction_time,
        X_train_features.shape,
        X_test_features.shape,
    )
    return X_train_features, X_test_features, float(extraction_time)


def scale_features(
    X_train_features: np.ndarray,
    X_test_features: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, StandardScaler]:
    """Fit ``StandardScaler`` ONLY on training features, then transform train and test.

    Enforces strict featurization ordering to guarantee zero train-test data leakage.
    """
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


def train_random_forest(
    X_train_scaled: np.ndarray,
    y_train: np.ndarray,
    X_test_scaled: np.ndarray,
    n_estimators: int = 100,
    random_state: int = DEFAULT_SEED,
    n_jobs: int = -1,
) -> TrainedHybridModel:
    """Train Model 3: Deep Features + Random Forest classifier."""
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
    """Train Model 4: Deep Features + SVM (Proposed Optimal Architecture)."""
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
    """Execute end-to-end deep feature extraction, scaling, Random Forest, and SVM training."""
    extractor = build_feature_extractor(efficientnet_model, layer_name=layer_name)
    X_train_feat, X_test_feat, extraction_time = extract_deep_features(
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
        extraction_time_seconds=extraction_time,
        rf_result=rf_result,
        svm_result=svm_result,
    )
