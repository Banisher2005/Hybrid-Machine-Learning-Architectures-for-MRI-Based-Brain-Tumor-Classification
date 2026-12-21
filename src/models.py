"""Deep learning architectures for MRI-based brain tumor classification.

Implements all 5 same-split end-to-end neural networks for the Iteration 1
Peer-Review Revision:
    1. Custom CNN Baseline (4 convolutional blocks: 32->64->128->256)
    2. VGG16 (two-phase transfer learning; P2 unfreezes ``block5_*``, BN frozen)
    3. ResNet50 (two-phase transfer learning; P2 unfreezes ``conv5_*``, BN frozen)
    4. MobileNetV2 (two-phase transfer learning; P2 unfreezes last 30 layers, BN frozen)
    5. EfficientNetB0 (two-phase transfer learning; P2 unfreezes all non-BN layers)

Design invariants:
    - Raw ``float32 [0, 255]`` RGB inputs globally; each model applies its own
      Keras-3-serializable ``BackbonePreprocess`` layer (NO ``Lambda`` layers).
    - Documented Fig. 1 MRI-safe data augmentation (``RandomFlip("horizontal")``,
      ``RandomRotation(0.05)``, ``RandomZoom(0.08)``) active ONLY during ``training=True``.
    - Final output ``Dense(1, activation="sigmoid", dtype="float32")`` for full
      ``mixed_float16`` GPU compatibility.
    - Strict validation separation: ``X_val, y_val`` are passed to ``model.fit`` /
      ``EarlyStopping`` / ``ReduceLROnPlateau``; ``X_test`` is NEVER touched during training.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from config import (
    INPUT_SHAPE,
    MODEL_NAME_CNN,
    MODEL_NAME_EFFNET,
    MODEL_NAME_MOBILENETV2,
    MODEL_NAME_RESNET50,
    MODEL_NAME_VGG16,
)

logger = logging.getLogger(__name__)


@keras.utils.register_keras_serializable(package="mri_hybrid")
class BackbonePreprocess(layers.Layer):
    """Keras-3-serializable internal backbone preprocessing layer (no Lambda).

    Expects raw ``[0, 255]`` RGB inputs and applies the exact canonical
    preprocessing expected by each architecture:
        - ``"custom_cnn"``: scale to ``[0, 1]`` (``x / 255.0``)
        - ``"vgg16"`` / ``"resnet50"``: RGB -> BGR minus ImageNet BGR mean
          ``[103.939, 116.779, 123.68]`` (exact Caffe/Keras ImageNet preprocessing)
        - ``"mobilenetv2"``: scale to ``[-1, 1]`` (``x / 127.5 - 1.0``)
        - ``"efficientnet_b0"``: identity (EfficientNetB0 preprocesses ``[0, 255]`` internally)
    """

    def __init__(self, backbone_name: str, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.backbone_name = str(backbone_name).lower()

    def call(self, inputs: Any) -> Any:
        x = keras.ops.cast(inputs, self.compute_dtype)
        if self.backbone_name == "custom_cnn":
            return x * (1.0 / 255.0)
        if self.backbone_name in ("vgg16", "resnet50"):
            bgr = keras.ops.flip(x, axis=-1)
            mean = keras.ops.convert_to_tensor(
                [103.939, 116.779, 123.68], dtype=self.compute_dtype
            )
            return bgr - mean
        if self.backbone_name == "mobilenetv2":
            return (x * (1.0 / 127.5)) - 1.0
        if self.backbone_name == "efficientnet_b0":
            return x
        raise ValueError(f"Unsupported backbone_name for BackbonePreprocess: {self.backbone_name!r}")

    def get_config(self) -> Dict[str, Any]:
        config = super().get_config()
        config.update({"backbone_name": self.backbone_name})
        return config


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


def build_mri_augmentation(name: str = "mri_augmentation") -> keras.Sequential:
    """Build MRI-safe training-only augmentation block matching Fig. 1.

    Applies mild horizontal flip, ±5% rotation, and ±8% zoom strictly when
    ``training=True`` (automatically bypassed during validation and inference).
    """
    return keras.Sequential(
        [
            layers.RandomFlip("horizontal", name="aug_hflip"),
            layers.RandomRotation(0.05, name="aug_rot"),
            layers.RandomZoom(0.08, name="aug_zoom"),
        ],
        name=name,
    )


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
    early_stopping_patience: int = 4,
    reduce_lr_patience: int = 2,
    reduce_lr_factor: float = 0.5,
    min_lr: float = 1e-6,
    verbose: int = 1,
) -> List[keras.callbacks.Callback]:
    """Create standard EarlyStopping and ReduceLROnPlateau monitoring ``val_loss``."""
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


# ---------------------------------------------------------------------------
# Model Builders (All 5 End-to-End Deep Learning Architectures)
# ---------------------------------------------------------------------------


def build_custom_cnn(
    input_shape: Tuple[int, int, int] = INPUT_SHAPE,
    learning_rate: float = 1e-3,
    use_augmentation: bool = True,
) -> keras.Model:
    """Construct and compile Model 1: Custom 4-Conv-Block CNN Baseline.

    Architecture:
        - Input ``(224, 224, 3)`` in ``[0, 255]``
        - Optional training-only MRI augmentation
        - Internal ``Rescaling(1.0 / 255.0)``
        - 4 sequential blocks: ``Conv2D(3x3, same, relu) -> BN -> MaxPool(2, 2)``
          with filter widths ``32, 64, 128, 256``
        - ``GAP -> Dense(128, relu) -> Dropout(0.5) -> Dense(1, sigmoid, dtype='float32')``
    """
    inputs = keras.Input(shape=input_shape, name="mri_input")
    x = build_mri_augmentation()(inputs) if use_augmentation else inputs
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

    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = layers.Dense(128, activation="relu", name="fc_128")(x)
    x = layers.Dropout(0.5, name="dropout")(x)
    outputs = layers.Dense(1, activation="sigmoid", dtype="float32", name="output")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="Custom_CNN_Baseline")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def _build_transfer_model(
    backbone_cls: Any,
    backbone_key: str,
    model_name: str,
    input_shape: Tuple[int, int, int] = INPUT_SHAPE,
    weights: Optional[str] = "imagenet",
    feature_layer_name: str = "deep_features",
    use_augmentation: bool = True,
) -> Tuple[keras.Model, keras.Model]:
    """Generic Functional-API transfer learning builder with serializable preprocessing."""
    inputs = keras.Input(shape=input_shape, name="mri_input")
    x = build_mri_augmentation()(inputs) if use_augmentation else inputs
    x = BackbonePreprocess(backbone_key, name=f"{backbone_key}_preprocess")(x)

    base = backbone_cls(
        weights=weights,
        include_top=False,
        input_shape=input_shape,
    )
    base.trainable = False

    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D(name=feature_layer_name)(x)
    x = layers.Dense(128, activation="relu", name="head_dense")(x)
    x = layers.Dropout(0.5, name="head_dropout")(x)
    outputs = layers.Dense(1, activation="sigmoid", dtype="float32", name="output")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name=model_name)
    return model, base


def build_vgg16(
    input_shape: Tuple[int, int, int] = INPUT_SHAPE,
    weights: Optional[str] = "imagenet",
    feature_layer_name: str = "deep_features",
    use_augmentation: bool = True,
) -> Tuple[keras.Model, keras.Model]:
    """Construct Model 2: VGG16 transfer learning network."""
    return _build_transfer_model(
        backbone_cls=keras.applications.VGG16,
        backbone_key="vgg16",
        model_name="VGG16_Transfer",
        input_shape=input_shape,
        weights=weights,
        feature_layer_name=feature_layer_name,
        use_augmentation=use_augmentation,
    )


def build_resnet50(
    input_shape: Tuple[int, int, int] = INPUT_SHAPE,
    weights: Optional[str] = "imagenet",
    feature_layer_name: str = "deep_features",
    use_augmentation: bool = True,
) -> Tuple[keras.Model, keras.Model]:
    """Construct Model 3: ResNet50 transfer learning network."""
    return _build_transfer_model(
        backbone_cls=keras.applications.ResNet50,
        backbone_key="resnet50",
        model_name="ResNet50_Transfer",
        input_shape=input_shape,
        weights=weights,
        feature_layer_name=feature_layer_name,
        use_augmentation=use_augmentation,
    )


def build_mobilenet_v2(
    input_shape: Tuple[int, int, int] = INPUT_SHAPE,
    weights: Optional[str] = "imagenet",
    feature_layer_name: str = "deep_features",
    use_augmentation: bool = True,
) -> Tuple[keras.Model, keras.Model]:
    """Construct Model 4: MobileNetV2 transfer learning network."""
    return _build_transfer_model(
        backbone_cls=keras.applications.MobileNetV2,
        backbone_key="mobilenetv2",
        model_name="MobileNetV2_Transfer",
        input_shape=input_shape,
        weights=weights,
        feature_layer_name=feature_layer_name,
        use_augmentation=use_augmentation,
    )


def build_efficientnet_b0(
    input_shape: Tuple[int, int, int] = INPUT_SHAPE,
    weights: Optional[str] = "imagenet",
    feature_layer_name: str = "deep_features",
    use_augmentation: bool = True,
) -> Tuple[keras.Model, keras.Model]:
    """Construct Model 5: EfficientNetB0 transfer learning network."""
    return _build_transfer_model(
        backbone_cls=keras.applications.EfficientNetB0,
        backbone_key="efficientnet_b0",
        model_name="EfficientNetB0_Transfer",
        input_shape=input_shape,
        weights=weights,
        feature_layer_name=feature_layer_name,
        use_augmentation=use_augmentation,
    )


# ---------------------------------------------------------------------------
# Phase 2 Unfreezing Helper
# ---------------------------------------------------------------------------


def unfreeze_backbone_except_bn(
    backbone: keras.Model,
    unfreeze_prefix: Optional[str] = None,
    unfreeze_last_n: Optional[int] = None,
) -> Tuple[int, int]:
    """Unfreeze *backbone* (all, prefix-matched, or last-N layers) while keeping ALL BN frozen.

    Args:
        backbone: Keras backbone model.
        unfreeze_prefix: If set (e.g. ``"block5_"`` or ``"conv5_"``), only layers whose
            name starts with this prefix are unfrozen.
        unfreeze_last_n: If set (e.g. ``30`` for MobileNetV2), only the last *N* layers
            are eligible to be unfrozen.

    Returns:
        ``(trainable_layer_count, frozen_bn_count)``.
    """
    backbone.trainable = True
    all_layers = backbone.layers
    cutoff_idx = max(0, len(all_layers) - unfreeze_last_n) if unfreeze_last_n is not None else 0

    trainable_count = 0
    frozen_bn_count = 0

    for idx, layer in enumerate(all_layers):
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False
            frozen_bn_count += 1
            continue

        eligible = True
        if unfreeze_prefix is not None and not layer.name.startswith(unfreeze_prefix):
            eligible = False
        if unfreeze_last_n is not None and idx < cutoff_idx:
            eligible = False

        layer.trainable = eligible
        if eligible:
            trainable_count += 1

    return trainable_count, frozen_bn_count


# ---------------------------------------------------------------------------
# Trainers (Strictly Using X_val/y_val for Validation; X_test Locked for Predict)
# ---------------------------------------------------------------------------


def train_custom_cnn(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    epochs: int = 20,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    use_augmentation: bool = True,
    early_stopping_patience: int = 4,
    reduce_lr_patience: int = 2,
    reduce_lr_factor: float = 0.5,
    min_lr: float = 1e-6,
    verbose: int = 1,
) -> TrainedDLModel:
    """Train Model 1 (Custom CNN) using ``(X_val, y_val)`` for callbacks, then predict ``X_test``."""
    if float(np.max(X_train)) <= 1.0:
        logger.warning(
            "X_train max is %.4f <= 1.0, but Custom CNN expects raw [0, 255] float32 inputs.",
            float(np.max(X_train)),
        )

    input_shape = tuple(X_train.shape[1:])
    model = build_custom_cnn(
        input_shape=input_shape,
        learning_rate=learning_rate,
        use_augmentation=use_augmentation,
    )
    callbacks = _build_training_callbacks(
        early_stopping_patience=early_stopping_patience,
        reduce_lr_patience=reduce_lr_patience,
        reduce_lr_factor=reduce_lr_factor,
        min_lr=min_lr,
        verbose=verbose,
    )

    logger.info(
        "Training %s (epochs=%d, batch_size=%d, lr=%.1e, aug=%s)...",
        MODEL_NAME_CNN,
        epochs,
        batch_size,
        learning_rate,
        use_augmentation,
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

    y_prob = model.predict(X_test, batch_size=batch_size, verbose=0).reshape(-1)
    y_pred = (y_prob >= 0.5).astype(np.int32)
    history = _serialize_history(hist_obj.history)

    logger.info(
        "%s finished in %.2fs (%d epochs).",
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
            "use_augmentation": use_augmentation,
        },
    )


def train_transfer_model_two_phase(
    model_name: str,
    builder_fn: Callable[..., Tuple[keras.Model, keras.Model]],
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    phase1_epochs: int = 5,
    phase2_epochs: int = 10,
    batch_size: int = 32,
    phase1_lr: float = 1e-3,
    phase2_lr: float = 1e-5,
    weights: Optional[str] = "imagenet",
    feature_layer_name: str = "deep_features",
    use_augmentation: bool = True,
    unfreeze_prefix: Optional[str] = None,
    unfreeze_last_n: Optional[int] = None,
    early_stopping_patience: int = 4,
    reduce_lr_patience: int = 2,
    reduce_lr_factor: float = 0.5,
    min_lr: float = 1e-6,
    verbose: int = 1,
) -> TrainedDLModel:
    """Two-phase transfer learning trainer strictly validating on ``(X_val, y_val)``."""
    input_shape = tuple(X_train.shape[1:])
    model, base = builder_fn(
        input_shape=input_shape,
        weights=weights,
        feature_layer_name=feature_layer_name,
        use_augmentation=use_augmentation,
    )

    # Phase 1: Frozen backbone
    base.trainable = False
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=phase1_lr),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )

    logger.info(
        "%s Phase 1 (frozen base): epochs=%d, batch_size=%d, lr=%.1e, weights=%s",
        model_name,
        phase1_epochs,
        batch_size,
        phase1_lr,
        weights,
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

    # Phase 2: Fine-tuning with ALL BatchNormalization layers frozen
    hist_p2: Dict[str, List[float]] = {}
    phase2_time = 0.0
    trainable_layers = 0
    frozen_bn_layers = 0

    if phase2_epochs > 0:
        trainable_layers, frozen_bn_layers = unfreeze_backbone_except_bn(
            base,
            unfreeze_prefix=unfreeze_prefix,
            unfreeze_last_n=unfreeze_last_n,
        )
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
            "%s Phase 2 (fine-tune; %d trainable, %d BN frozen): epochs=%d, lr=%.1e",
            model_name,
            trainable_layers,
            frozen_bn_layers,
            phase2_epochs,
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

    y_prob = model.predict(X_test, batch_size=batch_size, verbose=0).reshape(-1)
    y_pred = (y_prob >= 0.5).astype(np.int32)

    logger.info(
        "%s finished in %.2fs total (P1: %.2fs, P2: %.2fs).",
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
        phase_split_epoch=phase_split_epoch,
        metadata={
            "weights": weights,
            "use_augmentation": use_augmentation,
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


def train_vgg16_two_phase(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    phase1_epochs: int = 5,
    phase2_epochs: int = 10,
    batch_size: int = 32,
    phase1_lr: float = 1e-3,
    phase2_lr: float = 1e-5,
    weights: Optional[str] = "imagenet",
    use_augmentation: bool = True,
    early_stopping_patience: int = 4,
    reduce_lr_patience: int = 2,
    reduce_lr_factor: float = 0.5,
    min_lr: float = 1e-6,
    verbose: int = 1,
) -> TrainedDLModel:
    """Train Model 2 (VGG16) with P2 unfreezing ``block5_*``."""
    return train_transfer_model_two_phase(
        model_name=MODEL_NAME_VGG16,
        builder_fn=build_vgg16,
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
        weights=weights,
        use_augmentation=use_augmentation,
        unfreeze_prefix="block5_",
        early_stopping_patience=early_stopping_patience,
        reduce_lr_patience=reduce_lr_patience,
        reduce_lr_factor=reduce_lr_factor,
        min_lr=min_lr,
        verbose=verbose,
    )


def train_resnet50_two_phase(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    phase1_epochs: int = 5,
    phase2_epochs: int = 10,
    batch_size: int = 32,
    phase1_lr: float = 1e-3,
    phase2_lr: float = 1e-5,
    weights: Optional[str] = "imagenet",
    use_augmentation: bool = True,
    early_stopping_patience: int = 4,
    reduce_lr_patience: int = 2,
    reduce_lr_factor: float = 0.5,
    min_lr: float = 1e-6,
    verbose: int = 1,
) -> TrainedDLModel:
    """Train Model 3 (ResNet50) with P2 unfreezing ``conv5_*`` (all BN frozen)."""
    return train_transfer_model_two_phase(
        model_name=MODEL_NAME_RESNET50,
        builder_fn=build_resnet50,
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
        weights=weights,
        use_augmentation=use_augmentation,
        unfreeze_prefix="conv5_",
        early_stopping_patience=early_stopping_patience,
        reduce_lr_patience=reduce_lr_patience,
        reduce_lr_factor=reduce_lr_factor,
        min_lr=min_lr,
        verbose=verbose,
    )


def train_mobilenetv2_two_phase(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    phase1_epochs: int = 5,
    phase2_epochs: int = 10,
    batch_size: int = 32,
    phase1_lr: float = 1e-3,
    phase2_lr: float = 1e-5,
    weights: Optional[str] = "imagenet",
    use_augmentation: bool = True,
    early_stopping_patience: int = 4,
    reduce_lr_patience: int = 2,
    reduce_lr_factor: float = 0.5,
    min_lr: float = 1e-6,
    verbose: int = 1,
) -> TrainedDLModel:
    """Train Model 4 (MobileNetV2) with P2 unfreezing last 30 layers (all BN frozen)."""
    return train_transfer_model_two_phase(
        model_name=MODEL_NAME_MOBILENETV2,
        builder_fn=build_mobilenet_v2,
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
        weights=weights,
        use_augmentation=use_augmentation,
        unfreeze_last_n=30,
        early_stopping_patience=early_stopping_patience,
        reduce_lr_patience=reduce_lr_patience,
        reduce_lr_factor=reduce_lr_factor,
        min_lr=min_lr,
        verbose=verbose,
    )


def train_efficientnet_two_phase(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    phase1_epochs: int = 8,
    phase2_epochs: int = 12,
    batch_size: int = 32,
    phase1_lr: float = 1e-3,
    phase2_lr: float = 1e-5,
    weights: Optional[str] = "imagenet",
    feature_layer_name: str = "deep_features",
    use_augmentation: bool = True,
    early_stopping_patience: int = 4,
    reduce_lr_patience: int = 2,
    reduce_lr_factor: float = 0.5,
    min_lr: float = 1e-6,
    verbose: int = 1,
) -> TrainedDLModel:
    """Train Model 5 (EfficientNetB0) with P2 unfreezing all non-BN layers."""
    return train_transfer_model_two_phase(
        model_name=MODEL_NAME_EFFNET,
        builder_fn=build_efficientnet_b0,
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
        weights=weights,
        feature_layer_name=feature_layer_name,
        use_augmentation=use_augmentation,
        early_stopping_patience=early_stopping_patience,
        reduce_lr_patience=reduce_lr_patience,
        reduce_lr_factor=reduce_lr_factor,
        min_lr=min_lr,
        verbose=verbose,
    )
