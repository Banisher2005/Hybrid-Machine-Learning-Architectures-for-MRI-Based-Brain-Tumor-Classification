"""Anti-overfitting deep learning architectures for Iteration 2 BR35H MRI classification.

Implements three end-to-end neural networks operating on raw ``[0, 255]`` float32 RGB
aspect-preserved MRI tensors, trained strictly on inner-train / inner-val splits with
zero test-set leakage:
    - Model 1: Custom CNN Baseline (training-only augmentation + internal ``Rescaling(1/255)``
      + 4 Conv-BN-MaxPool blocks + regularized head).
    - Model 2: EfficientNetB0 Two-Phase Transfer Learning (1280-D features, built-in
      preprocessing, Phase 2 partial unfreeze from ``block5a_`` onward with all BN frozen).
    - Model 3: DenseNet121 Two-Phase Transfer Learning (1024-D features, Keras-3 serializable
      internal ``Rescaling(1/255)`` + ImageNet ``Normalization``, Phase 2 partial unfreeze
      from ``conv5_`` onward with all BN frozen).

Anti-overfitting & stability controls:
    - Training-only Keras augmentation (``RandomFlip``, ``RandomRotation``, ``RandomZoom``,
      ``RandomContrast``) active strictly when ``training=True``.
    - Shared regularized head: ``GAP('deep_features') -> Dropout(0.3) -> Dense(128, relu, l2)
      -> Dropout(0.5) -> Dense(1, sigmoid, l2, dtype='float32')``.
    - ``BinaryCrossentropy(label_smoothing=0.05)`` + ``AdamW(weight_decay=1e-4)``.
    - Optional ``mixed_float16`` policy (auto-enabled on GPU, float32 on CPU).
"""

from __future__ import annotations

import inspect
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from config import (
    INPUT_SHAPE,
    MODEL_NAME_CNN,
    MODEL_NAME_DENSENET,
    MODEL_NAME_EFFNET,
    configure_mixed_precision,
)

logger = logging.getLogger(__name__)

# ImageNet channel statistics for DenseNet121 (matches keras.applications.densenet.preprocess_input)
_IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
_IMAGENET_VARIANCE: Tuple[float, float, float] = (0.229**2, 0.224**2, 0.225**2)


@dataclass
class TrainedDLModel:
    """Container for a trained Keras model, train/val/test predictions, timing, and history."""

    name: str
    model: keras.Model
    history: Dict[str, List[float]]
    train_time_seconds: float
    y_prob: np.ndarray
    y_pred: np.ndarray
    y_train_prob: Optional[np.ndarray] = None
    y_train_pred: Optional[np.ndarray] = None
    y_val_prob: Optional[np.ndarray] = None
    y_val_pred: Optional[np.ndarray] = None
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


def _build_optimizer(learning_rate: float, weight_decay: float = 1e-4) -> keras.optimizers.Optimizer:
    """Create ``AdamW(learning_rate, weight_decay)`` with safe fallback to ``Adam``."""
    if hasattr(keras.optimizers, "AdamW"):
        return keras.optimizers.AdamW(learning_rate=learning_rate, weight_decay=weight_decay)
    logger.warning("keras.optimizers.AdamW not available; falling back to Adam.")
    return keras.optimizers.Adam(learning_rate=learning_rate)


def _build_loss(label_smoothing: float = 0.05) -> keras.losses.Loss:
    """Create label-smoothed ``BinaryCrossentropy`` loss."""
    return keras.losses.BinaryCrossentropy(label_smoothing=label_smoothing)


def _build_training_callbacks(
    early_stopping_patience: int = 3,
    reduce_lr_patience: int = 2,
    reduce_lr_factor: float = 0.5,
    min_lr: float = 1e-6,
    verbose: int = 1,
) -> List[keras.callbacks.Callback]:
    """Create ``EarlyStopping`` and ``ReduceLROnPlateau`` callbacks monitoring inner ``val_loss``."""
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


def build_augmentation_block(name: str = "mri_augmentation") -> keras.Sequential:
    """Build a training-only Keras augmentation pipeline for raw ``[0, 255]`` MRI tensors.

    Layers are automatically active ONLY when ``training=True`` and act as identity
    during validation, testing, TTA feature extraction, and Grad-CAM.
    """
    contrast_kwargs: Dict[str, Any] = {"factor": 0.1, "name": f"{name}_contrast"}
    try:
        sig = inspect.signature(layers.RandomContrast.__init__)
        if "value_range" in sig.parameters:
            contrast_kwargs["value_range"] = (0, 255)
    except (TypeError, ValueError):
        pass

    return keras.Sequential(
        [
            layers.RandomFlip("horizontal", name=f"{name}_hflip"),
            layers.RandomRotation(
                0.05,
                fill_mode="constant",
                fill_value=0.0,
                name=f"{name}_rot",
            ),
            layers.RandomZoom(
                0.08,
                fill_mode="constant",
                fill_value=0.0,
                name=f"{name}_zoom",
            ),
            layers.RandomContrast(**contrast_kwargs),
        ],
        name=name,
    )


def _build_regularized_head(
    x: tf.Tensor,
    feature_layer_name: str = "deep_features",
    l2_reg: float = 1e-4,
) -> tf.Tensor:
    """Shared anti-overfitting classification head with float32 sigmoid output."""
    reg = keras.regularizers.l2(l2_reg) if l2_reg and l2_reg > 0 else None
    x = layers.GlobalAveragePooling2D(name=feature_layer_name)(x)
    x = layers.Dropout(0.3, name="head_dropout_1")(x)
    x = layers.Dense(128, activation="relu", kernel_regularizer=reg, name="head_dense")(x)
    x = layers.Dropout(0.5, name="head_dropout_2")(x)
    outputs = layers.Dense(
        1,
        activation="sigmoid",
        kernel_regularizer=reg,
        dtype="float32",
        name="output",
    )(x)
    return outputs


def build_custom_cnn(
    input_shape: Tuple[int, int, int] = INPUT_SHAPE,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
    l2_reg: float = 1e-4,
    label_smoothing: float = 0.05,
    feature_layer_name: str = "deep_features",
    use_augmentation: bool = True,
) -> keras.Model:
    """Construct and compile Model 1: Regularized 4-block Custom CNN Baseline."""
    inputs = keras.Input(shape=input_shape, name="mri_input")
    x = inputs
    if use_augmentation:
        x = build_augmentation_block(name="cnn_augmentation")(x)
    x = layers.Rescaling(1.0 / 255.0, name="rescale_0_1")(x)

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

    outputs = _build_regularized_head(x, feature_layer_name=feature_layer_name, l2_reg=l2_reg)

    model = keras.Model(inputs=inputs, outputs=outputs, name="Custom_CNN_Baseline")
    model.compile(
        optimizer=_build_optimizer(learning_rate=learning_rate, weight_decay=weight_decay),
        loss=_build_loss(label_smoothing=label_smoothing),
        metrics=["accuracy"],
    )
    return model


def train_custom_cnn(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    epochs: int = 20,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
    l2_reg: float = 1e-4,
    label_smoothing: float = 0.05,
    early_stopping_patience: int = 3,
    reduce_lr_patience: int = 2,
    reduce_lr_factor: float = 0.5,
    min_lr: float = 1e-6,
    verbose: int = 1,
) -> TrainedDLModel:
    """Train Model 1 (Custom CNN) strictly on ``(X_train, X_val)``, then evaluate on ``X_test``."""
    if float(np.max(X_train)) <= 1.0:
        logger.warning(
            "X_train maximum is %.4f <= 1.0, but Custom CNN includes an internal "
            "Rescaling(1/255) layer expecting [0, 255] float32 inputs.",
            float(np.max(X_train)),
        )

    input_shape = tuple(X_train.shape[1:])
    model = build_custom_cnn(
        input_shape=input_shape,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        l2_reg=l2_reg,
        label_smoothing=label_smoothing,
    )
    callbacks = _build_training_callbacks(
        early_stopping_patience=early_stopping_patience,
        reduce_lr_patience=reduce_lr_patience,
        reduce_lr_factor=reduce_lr_factor,
        min_lr=min_lr,
        verbose=verbose,
    )

    logger.info(
        "Training %s (epochs=%d, batch_size=%d, lr=%.1e, train=%d, inner_val=%d)...",
        MODEL_NAME_CNN,
        epochs,
        batch_size,
        learning_rate,
        len(y_train),
        len(y_val),
    )
    start_time = time.perf_counter()
    hist_obj = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=verbose,
    )
    train_time = time.perf_counter() - start_time

    y_train_prob = model.predict(X_train, batch_size=batch_size, verbose=0).reshape(-1).astype(np.float64)
    y_train_pred = (y_train_prob >= 0.5).astype(np.int32)
    y_val_prob = model.predict(X_val, batch_size=batch_size, verbose=0).reshape(-1).astype(np.float64)
    y_val_pred = (y_val_prob >= 0.5).astype(np.int32)
    y_prob = model.predict(X_test, batch_size=batch_size, verbose=0).reshape(-1).astype(np.float64)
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
        y_train_prob=y_train_prob,
        y_train_pred=y_train_pred,
        y_val_prob=y_val_prob,
        y_val_pred=y_val_pred,
        metadata={
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "label_smoothing": label_smoothing,
            "l2_reg": l2_reg,
            "epochs_requested": epochs,
            "epochs_completed": len(history.get("loss", [])),
            "batch_size": batch_size,
        },
    )


def build_efficientnet_b0(
    input_shape: Tuple[int, int, int] = INPUT_SHAPE,
    weights: Optional[str] = "imagenet",
    feature_layer_name: str = "deep_features",
    l2_reg: float = 1e-4,
    use_augmentation: bool = True,
) -> Tuple[keras.Model, keras.Model]:
    """Construct Model 2: Functional-API EfficientNetB0 (1280-D) with anti-overfitting head.

    Inputs MUST remain raw ``[0, 255]`` float32 RGB tensors for EfficientNetB0's built-in
    preprocessing. Returns ``(model, eff_base)``.
    """
    inputs = keras.Input(shape=input_shape, name="mri_input")
    x = inputs
    if use_augmentation:
        x = build_augmentation_block(name="effnet_augmentation")(x)

    eff_base = keras.applications.EfficientNetB0(
        weights=weights,
        include_top=False,
        input_shape=input_shape,
    )
    eff_base.trainable = False

    x = eff_base(x, training=False)
    outputs = _build_regularized_head(x, feature_layer_name=feature_layer_name, l2_reg=l2_reg)

    model = keras.Model(inputs=inputs, outputs=outputs, name="EfficientNetB0_Transfer")
    return model, eff_base


def build_densenet121(
    input_shape: Tuple[int, int, int] = INPUT_SHAPE,
    weights: Optional[str] = "imagenet",
    feature_layer_name: str = "deep_features",
    l2_reg: float = 1e-4,
    use_augmentation: bool = True,
) -> Tuple[keras.Model, keras.Model]:
    """Construct Model 3: Functional-API DenseNet121 (1024-D) with Keras-3 serializable preprocessing.

    Applies internal ``Rescaling(1/255)`` + ``Normalization(mean=[0.485, 0.456, 0.406],
    variance=[0.229**2, 0.224**2, 0.225**2])`` directly on raw ``[0, 255]`` RGB inputs
    without any ``Lambda`` layer. Returns ``(model, dense_base)``.
    """
    inputs = keras.Input(shape=input_shape, name="mri_input")
    x = inputs
    if use_augmentation:
        x = build_augmentation_block(name="densenet_augmentation")(x)

    x = layers.Rescaling(1.0 / 255.0, name="densenet_rescale")(x)
    x = layers.Normalization(
        mean=_IMAGENET_MEAN,
        variance=_IMAGENET_VARIANCE,
        name="densenet_imagenet_norm",
    )(x)

    dense_base = keras.applications.DenseNet121(
        weights=weights,
        include_top=False,
        input_shape=input_shape,
    )
    dense_base.trainable = False

    x = dense_base(x, training=False)
    outputs = _build_regularized_head(x, feature_layer_name=feature_layer_name, l2_reg=l2_reg)

    model = keras.Model(inputs=inputs, outputs=outputs, name="DenseNet121_Transfer")
    return model, dense_base


def unfreeze_backbone_except_bn(
    backbone: keras.Model,
    unfreeze_from: Optional[str] = None,
) -> Tuple[int, int]:
    """Partially or fully unfreeze *backbone* while keeping ALL ``BatchNormalization`` layers frozen.

    Args:
        backbone: Pretrained Keras backbone model (e.g., EfficientNetB0 or DenseNet121).
        unfreeze_from: Optional layer-name prefix (e.g., ``'block5a_'`` or ``'conv5_'``).
            All layers strictly before the first layer matching *unfreeze_from* remain
            frozen; layers from that point onward are unfrozen EXCEPT ``BatchNormalization``.
            If ``None``, all non-BN layers are unfrozen.

    Returns:
        ``(trainable_layer_count, frozen_bn_count)``.
    """
    backbone.trainable = True
    trainable_count = 0
    frozen_bn_count = 0

    found_anchor = unfreeze_from is None
    if unfreeze_from is not None:
        # Verify anchor exists; if not, warn and fall back to full non-BN unfreeze
        if not any(layer.name.startswith(unfreeze_from) for layer in backbone.layers):
            logger.warning(
                "Anchor prefix '%s' not found in backbone '%s'; unfreezing all non-BN layers.",
                unfreeze_from,
                backbone.name,
            )
            found_anchor = True

    for layer in backbone.layers:
        if not found_anchor and unfreeze_from is not None and layer.name.startswith(unfreeze_from):
            found_anchor = True

        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False
            frozen_bn_count += 1
        elif found_anchor:
            layer.trainable = True
            trainable_count += 1
        else:
            layer.trainable = False

    return trainable_count, frozen_bn_count


def _train_backbone_two_phase(
    model_name: str,
    model: keras.Model,
    backbone: keras.Model,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    phase1_epochs: int,
    phase2_epochs: int,
    batch_size: int,
    phase1_lr: float,
    phase2_lr: float,
    unfreeze_from: Optional[str],
    weights: Optional[str],
    weight_decay: float,
    label_smoothing: float,
    l2_reg: float,
    early_stopping_patience: int,
    reduce_lr_patience: int,
    reduce_lr_factor: float,
    min_lr: float,
    verbose: int,
) -> TrainedDLModel:
    """Shared leak-free two-phase transfer learning loop for EfficientNetB0 and DenseNet121."""
    if float(np.max(X_train)) <= 1.0:
        logger.warning(
            "X_train maximum is %.4f <= 1.0. %s expects raw [0, 255] float32 RGB inputs.",
            float(np.max(X_train)),
            model_name,
        )

    # Phase 1: Frozen backbone head warm-up on inner-train / inner-val
    backbone.trainable = False
    model.compile(
        optimizer=_build_optimizer(learning_rate=phase1_lr, weight_decay=weight_decay),
        loss=_build_loss(label_smoothing=label_smoothing),
        metrics=["accuracy"],
    )

    logger.info(
        "%s Phase 1 (backbone frozen): epochs=%d, batch_size=%d, lr=%.1e, weights=%s, "
        "train=%d, inner_val=%d",
        model_name,
        phase1_epochs,
        batch_size,
        phase1_lr,
        weights,
        len(y_train),
        len(y_val),
    )
    p1_start = time.perf_counter()
    hist_p1_obj = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=phase1_epochs,
        batch_size=batch_size,
        verbose=verbose,
    )
    phase1_time = time.perf_counter() - p1_start
    hist_p1 = _serialize_history(hist_p1_obj.history)
    phase_split_epoch = len(hist_p1.get("loss", []))

    # Phase 2: Partial unfreeze with ALL BatchNormalization layers frozen
    hist_p2: Dict[str, List[float]] = {}
    phase2_time = 0.0
    trainable_layers = 0
    frozen_bn_layers = 0

    if phase2_epochs > 0:
        trainable_layers, frozen_bn_layers = unfreeze_backbone_except_bn(
            backbone,
            unfreeze_from=unfreeze_from,
        )
        model.compile(
            optimizer=_build_optimizer(learning_rate=phase2_lr, weight_decay=weight_decay),
            loss=_build_loss(label_smoothing=label_smoothing),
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
            "%s Phase 2 (partial unfreeze from '%s'; %d trainable layers, %d BN frozen): "
            "epochs=%d, batch_size=%d, lr=%.1e",
            model_name,
            unfreeze_from,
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
            validation_data=(X_val, y_val),
            epochs=phase2_epochs,
            batch_size=batch_size,
            callbacks=callbacks_p2,
            verbose=verbose,
        )
        phase2_time = time.perf_counter() - p2_start
        hist_p2 = _serialize_history(hist_p2_obj.history)

    total_train_time = phase1_time + phase2_time
    merged_history = _merge_histories(hist_p1, hist_p2)

    y_train_prob = model.predict(X_train, batch_size=batch_size, verbose=0).reshape(-1).astype(np.float64)
    y_train_pred = (y_train_prob >= 0.5).astype(np.int32)
    y_val_prob = model.predict(X_val, batch_size=batch_size, verbose=0).reshape(-1).astype(np.float64)
    y_val_pred = (y_val_prob >= 0.5).astype(np.int32)
    y_prob = model.predict(X_test, batch_size=batch_size, verbose=0).reshape(-1).astype(np.float64)
    y_pred = (y_prob >= 0.5).astype(np.int32)

    logger.info(
        "%s finished in %.2fs total (Phase 1: %.2fs, Phase 2: %.2fs).",
        model_name,
        total_train_time,
        phase1_time,
        phase2_time,
    )

    return TrainedDLModel(
        name=model_name,
        model=model,
        history=merged_history,
        train_time_seconds=float(total_train_time),
        y_prob=y_prob,
        y_pred=y_pred,
        y_train_prob=y_train_prob,
        y_train_pred=y_train_pred,
        y_val_prob=y_val_prob,
        y_val_pred=y_val_pred,
        phase_split_epoch=phase_split_epoch,
        metadata={
            "weights": weights,
            "unfreeze_from": unfreeze_from,
            "weight_decay": weight_decay,
            "label_smoothing": label_smoothing,
            "l2_reg": l2_reg,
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


def train_efficientnet_two_phase(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    phase1_epochs: int = 5,
    phase2_epochs: int = 12,
    batch_size: int = 32,
    phase1_lr: float = 1e-3,
    phase2_lr: float = 3e-5,
    unfreeze_from: Optional[str] = "block5a_",
    weights: Optional[str] = "imagenet",
    feature_layer_name: str = "deep_features",
    weight_decay: float = 1e-4,
    label_smoothing: float = 0.05,
    l2_reg: float = 1e-4,
    early_stopping_patience: int = 3,
    reduce_lr_patience: int = 2,
    reduce_lr_factor: float = 0.5,
    min_lr: float = 1e-6,
    verbose: int = 1,
) -> TrainedDLModel:
    """Train Model 2 (EfficientNetB0) using leak-free two-phase transfer learning."""
    input_shape = tuple(X_train.shape[1:])
    model, eff_base = build_efficientnet_b0(
        input_shape=input_shape,
        weights=weights,
        feature_layer_name=feature_layer_name,
        l2_reg=l2_reg,
    )
    return _train_backbone_two_phase(
        model_name=MODEL_NAME_EFFNET,
        model=model,
        backbone=eff_base,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        phase1_epochs=phase1_epochs,
        phase2_epochs=phase2_epochs,
        batch_size=batch_size,
        phase1_lr=phase1_lr,
        phase2_lr=phase2_lr,
        unfreeze_from=unfreeze_from,
        weights=weights,
        weight_decay=weight_decay,
        label_smoothing=label_smoothing,
        l2_reg=l2_reg,
        early_stopping_patience=early_stopping_patience,
        reduce_lr_patience=reduce_lr_patience,
        reduce_lr_factor=reduce_lr_factor,
        min_lr=min_lr,
        verbose=verbose,
    )


def train_densenet_two_phase(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    phase1_epochs: int = 4,
    phase2_epochs: int = 10,
    batch_size: int = 32,
    phase1_lr: float = 1e-3,
    phase2_lr: float = 3e-5,
    unfreeze_from: Optional[str] = "conv5_",
    weights: Optional[str] = "imagenet",
    feature_layer_name: str = "deep_features",
    weight_decay: float = 1e-4,
    label_smoothing: float = 0.05,
    l2_reg: float = 1e-4,
    early_stopping_patience: int = 3,
    reduce_lr_patience: int = 2,
    reduce_lr_factor: float = 0.5,
    min_lr: float = 1e-6,
    verbose: int = 1,
) -> TrainedDLModel:
    """Train Model 3 (DenseNet121) using leak-free two-phase transfer learning."""
    input_shape = tuple(X_train.shape[1:])
    model, dense_base = build_densenet121(
        input_shape=input_shape,
        weights=weights,
        feature_layer_name=feature_layer_name,
        l2_reg=l2_reg,
    )
    return _train_backbone_two_phase(
        model_name=MODEL_NAME_DENSENET,
        model=model,
        backbone=dense_base,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        phase1_epochs=phase1_epochs,
        phase2_epochs=phase2_epochs,
        batch_size=batch_size,
        phase1_lr=phase1_lr,
        phase2_lr=phase2_lr,
        unfreeze_from=unfreeze_from,
        weights=weights,
        weight_decay=weight_decay,
        label_smoothing=label_smoothing,
        l2_reg=l2_reg,
        early_stopping_patience=early_stopping_patience,
        reduce_lr_patience=reduce_lr_patience,
        reduce_lr_factor=reduce_lr_factor,
        min_lr=min_lr,
        verbose=verbose,
    )


__all__ = [
    "TrainedDLModel",
    "configure_mixed_precision",
    "build_augmentation_block",
    "build_custom_cnn",
    "build_efficientnet_b0",
    "build_densenet121",
    "unfreeze_backbone_except_bn",
    "train_custom_cnn",
    "train_efficientnet_two_phase",
    "train_densenet_two_phase",
]
