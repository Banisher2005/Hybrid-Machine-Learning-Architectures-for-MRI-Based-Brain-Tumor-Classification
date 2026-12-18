"""Deep learning architectures for MRI-based brain tumor classification.

Implements the two end-to-end neural networks specified in Paper Section II:
    - Model 1: Custom CNN Baseline (trained from scratch with internal ``Rescaling(1/255)``).
    - Model 2: EfficientNetB0 Transfer Learning (two-phase fine-tuning operating on
      raw ``[0, 255]`` float32 RGB tensors, keeping all ``BatchNormalization`` layers
      frozen during Phase 2 fine-tuning).

Built exclusively with the Keras Functional API for full Keras 3 / TF 2.15+ compatibility.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from config import INPUT_SHAPE, MODEL_NAME_CNN, MODEL_NAME_EFFNET

logger = logging.getLogger(__name__)


@dataclass
class TrainedDLModel:
    """Container for a trained Keras model, its predictions, timing, and history."""

    name: str
    model: keras.Model
    history: Dict[str, List[float]]
    train_time_seconds: float
    y_prob: np.ndarray
    y_pred: np.ndarray
    phase_split_epoch: Optional[int] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


def _serialize_history(history_dict: Dict[str, List[Any]]) -> Dict[str, List[float]]:
    """Convert Keras history values to plain Python floats for JSON serialization."""
    return {key: [float(v) for v in values] for key, values in history_dict.items()}


def _merge_histories(
    h1: Dict[str, List[float]],
    h2: Dict[str, List[float]],
) -> Dict[str, List[float]]:
    """Concatenate two phase history dictionaries on shared metric keys."""
    if not h2:
        return dict(h1)
    if not h1:
        return dict(h2)
    merged: Dict[str, List[float]] = {}
    for key in sorted(set(h1.keys()) | set(h2.keys())):
        merged[key] = list(h1.get(key, [])) + list(h2.get(key, []))
    return merged


def _build_training_callbacks(
    early_stopping_patience: int = 5,
    reduce_lr_patience: int = 2,
    reduce_lr_factor: float = 0.5,
    min_lr: float = 1e-6,
    verbose: int = 1,
) -> List[keras.callbacks.Callback]:
    """Create the standard EarlyStopping and ReduceLROnPlateau callbacks."""
    return [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=early_stopping_patience,
            restore_best_weights=True,
            verbose=verbose,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=reduce_lr_factor,
            patience=reduce_lr_patience,
            min_lr=min_lr,
            verbose=verbose,
        ),
    ]


def build_custom_cnn(
    input_shape: Tuple[int, int, int] = INPUT_SHAPE,
    learning_rate: float = 1e-3,
) -> keras.Model:
    """Construct and compile Model 1: Custom 4-block CNN Baseline.

    Architecture (Paper Section II.A & II.B):
        - Input ``(224, 224, 3)`` in ``[0, 255]``
        - Internal ``Rescaling(1.0 / 255.0)``
        - 4 sequential blocks: ``Conv2D(3x3, same, relu) -> BatchNormalization -> MaxPooling2D(2, 2)``
          with filter widths ``32, 64, 128, 256``
        - ``GlobalAveragePooling2D`` -> ``Dense(128, relu)`` -> ``Dropout(0.5)`` -> ``Dense(1, sigmoid)``
    """
    inputs = keras.Input(shape=input_shape, name="mri_input")
    x = layers.Rescaling(1.0 / 255.0, name="rescale_0_1")(inputs)

    for block_idx, filters in enumerate((32, 64, 128, 256), start=1):
        x = layers.Conv2D(
            filters=filters,
            kernel_size=(3, 3),
            padding="same",
            activation="relu",
            name=f"block{block_idx}_conv",
        )(x)
        x = layers.BatchNormalization(name=f"block{block_idx}_bn")(x)
        x = layers.MaxPooling2D(pool_size=(2, 2), name=f"block{block_idx}_pool")(x)

    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = layers.Dense(128, activation="relu", name="fc_128")(x)
    x = layers.Dropout(0.5, name="dropout")(x)
    outputs = layers.Dense(1, activation="sigmoid", name="output")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="Custom_CNN_Baseline")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def train_custom_cnn(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    epochs: int = 30,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    early_stopping_patience: int = 5,
    reduce_lr_patience: int = 2,
    reduce_lr_factor: float = 0.5,
    min_lr: float = 1e-6,
    verbose: int = 1,
) -> TrainedDLModel:
    """Train Model 1 (Custom CNN Baseline) and evaluate on ``X_test``."""
    if float(np.max(X_train)) <= 1.0:
        logger.warning(
            "X_train maximum is %.4f <= 1.0, but Custom CNN includes an internal "
            "Rescaling(1/255) layer expecting [0, 255] float32 inputs.",
            float(np.max(X_train)),
        )

    input_shape = tuple(X_train.shape[1:])
    model = build_custom_cnn(input_shape=input_shape, learning_rate=learning_rate)
    callbacks = _build_training_callbacks(
        early_stopping_patience=early_stopping_patience,
        reduce_lr_patience=reduce_lr_patience,
        reduce_lr_factor=reduce_lr_factor,
        min_lr=min_lr,
        verbose=verbose,
    )

    logger.info(
        "Training %s (epochs=%d, batch_size=%d, lr=%.1e)...",
        MODEL_NAME_CNN,
        epochs,
        batch_size,
        learning_rate,
    )
    start_time = time.perf_counter()
    hist_obj = model.fit(
        X_train,
        y_train,
        validation_data=(X_test, y_test),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=verbose,
    )
    train_time = time.perf_counter() - start_time

    y_prob = model.predict(X_test, batch_size=batch_size, verbose=0).reshape(-1)
    y_pred = (y_prob >= 0.5).astype(np.int32)

    history = _serialize_history(hist_obj.history)
    logger.info(
        "%s finished in %.2fs (%d epochs completed).",
        MODEL_NAME_CNN,
        train_time,
        len(history.get("loss", [])),
    )

    return TrainedDLModel(
        name=MODEL_NAME_CNN,
        model=model,
        history=history,
        train_time_seconds=float(train_time),
        y_prob=y_prob,
        y_pred=y_pred,
        metadata={
            "learning_rate": learning_rate,
            "epochs_requested": epochs,
            "epochs_completed": len(history.get("loss", [])),
            "batch_size": batch_size,
        },
    )


def build_efficientnet_b0(
    input_shape: Tuple[int, int, int] = INPUT_SHAPE,
    weights: Optional[str] = "imagenet",
    feature_layer_name: str = "deep_features",
) -> Tuple[keras.Model, keras.Model]:
    """Construct Model 2: Functional-API EfficientNetB0 transfer learning network.

    Inputs MUST remain raw ``[0, 255]`` float32 RGB images so EfficientNetB0's
    built-in preprocessing layers operate as intended (Paper Section II.A).

    Args:
        input_shape: Input tensor shape ``(224, 224, 3)``.
        weights: ``'imagenet'`` for pretrained weights or ``None`` for offline smoke tests.
        feature_layer_name: Name of the ``GlobalAveragePooling2D`` layer (1280-D features).

    Returns:
        ``(model, eff_base)`` tuple so Phase 2 unfreezing directly references the backbone
        without fragile layer-index assumptions.
    """
    inputs = keras.Input(shape=input_shape, name="mri_input")
    eff_base = keras.applications.EfficientNetB0(
        weights=weights,
        include_top=False,
        input_shape=input_shape,
    )
    eff_base.trainable = False

    x = eff_base(inputs, training=False)
    x = layers.GlobalAveragePooling2D(name=feature_layer_name)(x)
    x = layers.Dense(128, activation="relu", name="head_dense")(x)
    x = layers.Dropout(0.5, name="head_dropout")(x)
    outputs = layers.Dense(1, activation="sigmoid", name="output")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="EfficientNetB0_Transfer")
    return model, eff_base


def unfreeze_backbone_except_bn(backbone: keras.Model) -> Tuple[int, int]:
    """Unfreeze *backbone* while keeping every ``BatchNormalization`` layer frozen.

    Keeping BatchNormalization statistics frozen during fine-tuning prevents
    destructive covariate shifts on small medical imaging batches (Paper Section II.B).

    Returns:
        ``(trainable_layer_count, frozen_bn_count)``.
    """
    backbone.trainable = True
    trainable_count = 0
    frozen_bn_count = 0

    for layer in backbone.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False
            frozen_bn_count += 1
        else:
            layer.trainable = True
            trainable_count += 1

    return trainable_count, frozen_bn_count


def train_efficientnet_two_phase(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    phase1_epochs: int = 10,
    phase2_epochs: int = 15,
    batch_size: int = 32,
    phase1_lr: float = 1e-3,
    phase2_lr: float = 1e-5,
    weights: Optional[str] = "imagenet",
    feature_layer_name: str = "deep_features",
    early_stopping_patience: int = 5,
    reduce_lr_patience: int = 2,
    reduce_lr_factor: float = 0.5,
    min_lr: float = 1e-6,
    verbose: int = 1,
) -> TrainedDLModel:
    """Train Model 2 (EfficientNetB0) using two-phase transfer learning.

    Phase 1: Freeze EfficientNetB0 backbone, train classification head (``lr=1e-3``).
    Phase 2: Unfreeze EfficientNetB0 backbone EXCEPT all ``BatchNormalization`` layers,
             recompile at ``lr=1e-5``, and fine-tune with ``EarlyStopping`` +
             ``ReduceLROnPlateau``.
    """
    if float(np.max(X_train)) <= 1.0:
        logger.warning(
            "X_train maximum is %.4f <= 1.0. EfficientNetB0 expects raw [0, 255] float32 "
            "RGB pixels for its internal rescaling/normalization layers.",
            float(np.max(X_train)),
        )

    input_shape = tuple(X_train.shape[1:])
    model, eff_base = build_efficientnet_b0(
        input_shape=input_shape,
        weights=weights,
        feature_layer_name=feature_layer_name,
    )

    # Phase 1: Frozen backbone feature-extraction head training
    eff_base.trainable = False
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=phase1_lr),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )

    logger.info(
        "%s Phase 1 (backbone frozen): epochs=%d, batch_size=%d, lr=%.1e, weights=%s",
        MODEL_NAME_EFFNET,
        phase1_epochs,
        batch_size,
        phase1_lr,
        weights,
    )
    p1_start = time.perf_counter()
    hist_p1_obj = model.fit(
        X_train,
        y_train,
        validation_data=(X_test, y_test),
        epochs=phase1_epochs,
        batch_size=batch_size,
        verbose=verbose,
    )
    phase1_time = time.perf_counter() - p1_start
    hist_p1 = _serialize_history(hist_p1_obj.history)
    phase_split_epoch = len(hist_p1.get("loss", []))

    # Phase 2: Fine-tuning with BatchNormalization layers strictly frozen
    hist_p2: Dict[str, List[float]] = {}
    phase2_time = 0.0
    trainable_layers = 0
    frozen_bn_layers = 0

    if phase2_epochs > 0:
        trainable_layers, frozen_bn_layers = unfreeze_backbone_except_bn(eff_base)
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=phase2_lr),
            loss="binary_crossentropy",
            metrics=["accuracy"],
        )
        callbacks_p2 = _build_training_callbacks(
            early_stopping_patience=early_stopping_patience,
            reduce_lr_patience=reduce_lr_patience,
            reduce_lr_factor=reduce_lr_factor,
            min_lr=min_lr,
            verbose=verbose,
        )

        logger.info(
            "%s Phase 2 (fine-tuning; %d trainable layers, %d BN layers frozen): "
            "epochs=%d, batch_size=%d, lr=%.1e",
            MODEL_NAME_EFFNET,
            trainable_layers,
            frozen_bn_layers,
            phase2_epochs,
            batch_size,
            phase2_lr,
        )
        p2_start = time.perf_counter()
        hist_p2_obj = model.fit(
            X_train,
            y_train,
            validation_data=(X_test, y_test),
            epochs=phase2_epochs,
            batch_size=batch_size,
            callbacks=callbacks_p2,
            verbose=verbose,
        )
        phase2_time = time.perf_counter() - p2_start
        hist_p2 = _serialize_history(hist_p2_obj.history)

    total_train_time = phase1_time + phase2_time
    merged_history = _merge_histories(hist_p1, hist_p2)

    y_prob = model.predict(X_test, batch_size=batch_size, verbose=0).reshape(-1)
    y_pred = (y_prob >= 0.5).astype(np.int32)

    logger.info(
        "%s finished in %.2fs total (Phase 1: %.2fs, Phase 2: %.2fs).",
        MODEL_NAME_EFFNET,
        total_train_time,
        phase1_time,
        phase2_time,
    )

    return TrainedDLModel(
        name=MODEL_NAME_EFFNET,
        model=model,
        history=merged_history,
        train_time_seconds=float(total_train_time),
        y_prob=y_prob,
        y_pred=y_pred,
        phase_split_epoch=phase_split_epoch,
        metadata={
            "weights": weights,
            "phase1_epochs_requested": phase1_epochs,
            "phase1_epochs_completed": phase_split_epoch,
            "phase1_lr": phase1_lr,
            "phase1_time_seconds": float(phase1_time),
            "phase2_epochs_requested": phase2_epochs,
            "phase2_epochs_completed": len(hist_p2.get("loss", [])),
            "phase2_lr": phase2_lr,
            "phase2_time_seconds": float(phase2_time),
            "phase2_trainable_backbone_layers": trainable_layers,
            "phase2_frozen_bn_layers": frozen_bn_layers,
            "batch_size": batch_size,
        },
    )
