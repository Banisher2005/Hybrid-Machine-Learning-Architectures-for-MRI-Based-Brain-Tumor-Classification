"""Central configuration and reproducibility utilities for the BR35H MRI pipeline.

Supports the Iteration 1 Peer-Review Revision experimental suite:
    - Strict 70% Train / 10% Validation / 20% Locked Test split (seed=42)
    - BR35H duplicate & leakage audit (MD5 + canonical 64-bit dHash)
    - 7 same-split comparative architectures (Custom CNN, VGG16, ResNet50,
      MobileNetV2, EfficientNetB0, Deep Features + RF, Deep Features + SVM)
    - 5-Fold Stratified & Group-Disjoint Cross-Validation
    - External SARTAJ dataset validation (binary zero-shot + 4-class transfer)
    - End-to-end efficiency, latency, model size, and memory profiling
"""

from __future__ import annotations

import logging
import os
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# Reproducibility & dataset constants
DEFAULT_SEED: int = 42
IMAGE_SIZE: Tuple[int, int] = (224, 224)
INPUT_SHAPE: Tuple[int, int, int] = (224, 224, 3)

# Strict 70/10/20 stratified split ratios
TRAIN_SIZE: float = 0.70
VAL_SIZE: float = 0.10
TEST_SIZE: float = 0.20

CLASS_NAMES: Tuple[str, str] = ("Healthy", "Tumor")
CLASS_DIR_MAP: Dict[str, int] = {"no": 0, "yes": 1}
IMAGE_EXTENSIONS: Tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")

# External SARTAJ 4-class dataset constants
SARTAJ_CLASS_NAMES: Tuple[str, ...] = (
    "no_tumor",
    "glioma_tumor",
    "meningioma_tumor",
    "pituitary_tumor",
)
SARTAJ_CLASS_MAP: Dict[str, int] = {
    "no_tumor": 0,
    "glioma_tumor": 1,
    "meningioma_tumor": 2,
    "pituitary_tumor": 3,
}

# Default dataset discovery paths
KAGGLE_INPUT_ROOT: Path = Path("/kaggle/input")
KAGGLE_WORKING_ROOT: Path = Path("/kaggle/working")
DEFAULT_LOCAL_DATA_DIR: Path = Path("./Dataset")
DEFAULT_LOCAL_ZIP_PATH: Path = Path("./Dataset.zip")
DEFAULT_LOCAL_EXTERNAL_DIR: Path = Path("./ExternalDataset")

# Canonical model display names (7 Same-Split Comparative Architectures)
MODEL_NAME_CNN: str = "Custom CNN"
MODEL_NAME_VGG16: str = "VGG16"
MODEL_NAME_RESNET50: str = "ResNet50"
MODEL_NAME_MOBILENETV2: str = "MobileNetV2"
MODEL_NAME_EFFNET: str = "EfficientNetB0"
MODEL_NAME_HYBRID_RF: str = "Deep Features + RF"
MODEL_NAME_HYBRID_SVM: str = "Deep Features + SVM"

ALL_MODEL_NAMES: Tuple[str, ...] = (
    MODEL_NAME_CNN,
    MODEL_NAME_VGG16,
    MODEL_NAME_RESNET50,
    MODEL_NAME_MOBILENETV2,
    MODEL_NAME_EFFNET,
    MODEL_NAME_HYBRID_RF,
    MODEL_NAME_HYBRID_SVM,
)


def is_kaggle_environment() -> bool:
    """Return True when running inside a Kaggle kernel environment."""
    return KAGGLE_INPUT_ROOT.exists() and KAGGLE_WORKING_ROOT.exists()


def default_output_dir() -> Path:
    """Return the default peer-review results directory for Kaggle or local execution."""
    if is_kaggle_environment():
        return KAGGLE_WORKING_ROOT / "results_review"
    return Path("./results_review")


@dataclass
class PipelineConfig:
    """Configuration container for the full 7-model peer-review experimental pipeline."""

    # Paths
    data_dir: Optional[Path] = None
    external_data_dir: Optional[Path] = None
    output_dir: Path = field(default_factory=default_output_dir)

    # Reproducibility & Data
    seed: int = DEFAULT_SEED
    image_size: Tuple[int, int] = IMAGE_SIZE
    val_size: float = VAL_SIZE
    test_size: float = TEST_SIZE
    dhash_hamming_threshold: int = 4
    max_samples_per_class: Optional[int] = None
    smoke_test: bool = False

    # Shared DL training settings
    batch_size: int = 32
    use_augmentation: bool = True
    use_mixed_precision: bool = False
    early_stopping_patience: int = 4
    reduce_lr_patience: int = 2
    reduce_lr_factor: float = 0.5
    min_lr: float = 1e-6

    # Model 1: Custom CNN Baseline (4 Conv blocks: 32->64->128->256)
    cnn_epochs: int = 20
    cnn_learning_rate: float = 1e-3

    # Transfer Learning Backbones (VGG16, ResNet50, MobileNetV2, EfficientNetB0)
    use_pretrained_weights: bool = True
    vgg16_phase1_epochs: int = 5
    vgg16_phase2_epochs: int = 10
    resnet50_phase1_epochs: int = 5
    resnet50_phase2_epochs: int = 10
    mobilenetv2_phase1_epochs: int = 5
    mobilenetv2_phase2_epochs: int = 10
    phase1_epochs: int = 8
    phase1_learning_rate: float = 1e-3
    phase2_epochs: int = 12
    phase2_learning_rate: float = 1e-5
    feature_layer_name: str = "deep_features"

    # Models 6 & 7: Hybrid ML classifiers on EfficientNetB0 1280-D deep features
    rf_n_estimators: int = 100
    rf_n_jobs: int = -1
    svm_kernel: str = "rbf"
    svm_c: float = 1.0

    # Cross-validation & Evaluation
    cv_folds: int = 5
    n_bootstrap: int = 1000
    confidence_level: float = 0.95
    figure_dpi: int = 300
    save_models: bool = False

    def __post_init__(self) -> None:
        if self.data_dir is not None and not isinstance(self.data_dir, Path):
            self.data_dir = Path(self.data_dir)
        if self.external_data_dir is not None and not isinstance(self.external_data_dir, Path):
            self.external_data_dir = Path(self.external_data_dir)
        if not isinstance(self.output_dir, Path):
            self.output_dir = Path(self.output_dir)

    @property
    def input_shape(self) -> Tuple[int, int, int]:
        return (self.image_size[0], self.image_size[1], 3)

    @property
    def figures_dir(self) -> Path:
        return self.output_dir / "figures"

    @property
    def models_dir(self) -> Path:
        return self.output_dir / "models"

    @property
    def backbone_weights(self) -> Optional[str]:
        return "imagenet" if self.use_pretrained_weights else None

    @property
    def efficientnet_weights(self) -> Optional[str]:
        return self.backbone_weights

    def ensure_output_dirs(self) -> None:
        """Create output, figures, and optional models directories if needed."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.figures_dir.mkdir(parents=True, exist_ok=True)
        if self.save_models:
            self.models_dir.mkdir(parents=True, exist_ok=True)

    def to_hyperparameters_dict(self) -> Dict[str, Any]:
        """Export complete experimental hyperparameters for reproducibility JSON."""
        return {
            "seed": self.seed,
            "image_size": list(self.image_size),
            "split_ratios": {
                "train": round(1.0 - self.val_size - self.test_size, 4),
                "val": self.val_size,
                "test": self.test_size,
            },
            "dhash_hamming_threshold": self.dhash_hamming_threshold,
            "augmentation": {
                "enabled": self.use_augmentation,
                "training_only": True,
                "random_flip": "horizontal",
                "random_rotation": 0.05,
                "random_zoom": 0.08,
            },
            "training": {
                "batch_size": self.batch_size,
                "optimizer": "Adam",
                "loss": "binary_crossentropy",
                "mixed_precision_requested": self.use_mixed_precision,
                "early_stopping_monitor": "val_loss",
                "early_stopping_patience": self.early_stopping_patience,
                "early_stopping_restore_best_weights": True,
                "reduce_lr_monitor": "val_loss",
                "reduce_lr_patience": self.reduce_lr_patience,
                "reduce_lr_factor": self.reduce_lr_factor,
                "min_lr": self.min_lr,
            },
            "models": {
                MODEL_NAME_CNN: {
                    "conv_blocks": [32, 64, 128, 256],
                    "kernel_size": [3, 3],
                    "head": "GAP -> Dense(128, relu) -> Dropout(0.5) -> Dense(1, sigmoid)",
                    "epochs": self.cnn_epochs,
                    "learning_rate": self.cnn_learning_rate,
                },
                MODEL_NAME_VGG16: {
                    "weights": self.backbone_weights,
                    "phase1_epochs": self.vgg16_phase1_epochs,
                    "phase1_lr": self.phase1_learning_rate,
                    "phase2_epochs": self.vgg16_phase2_epochs,
                    "phase2_lr": self.phase2_learning_rate,
                    "phase2_unfreeze": "block5_* (BN frozen)",
                },
                MODEL_NAME_RESNET50: {
                    "weights": self.backbone_weights,
                    "phase1_epochs": self.resnet50_phase1_epochs,
                    "phase1_lr": self.phase1_learning_rate,
                    "phase2_epochs": self.resnet50_phase2_epochs,
                    "phase2_lr": self.phase2_learning_rate,
                    "phase2_unfreeze": "conv5_* (BN frozen)",
                },
                MODEL_NAME_MOBILENETV2: {
                    "weights": self.backbone_weights,
                    "phase1_epochs": self.mobilenetv2_phase1_epochs,
                    "phase1_lr": self.phase1_learning_rate,
                    "phase2_epochs": self.mobilenetv2_phase2_epochs,
                    "phase2_lr": self.phase2_learning_rate,
                    "phase2_unfreeze": "last_30_layers (BN frozen)",
                },
                MODEL_NAME_EFFNET: {
                    "weights": self.backbone_weights,
                    "phase1_epochs": self.phase1_epochs,
                    "phase1_lr": self.phase1_learning_rate,
                    "phase2_epochs": self.phase2_epochs,
                    "phase2_lr": self.phase2_learning_rate,
                    "phase2_unfreeze": "all_non_bn_layers (BN frozen)",
                    "feature_layer_name": self.feature_layer_name,
                },
                MODEL_NAME_HYBRID_RF: {
                    "feature_extractor": MODEL_NAME_EFFNET,
                    "scaler": "StandardScaler (train-only)",
                    "n_estimators": self.rf_n_estimators,
                    "random_state": self.seed,
                },
                MODEL_NAME_HYBRID_SVM: {
                    "feature_extractor": MODEL_NAME_EFFNET,
                    "scaler": "StandardScaler (train-only)",
                    "kernel": self.svm_kernel,
                    "C": self.svm_c,
                    "probability": True,
                    "random_state": self.seed,
                },
            },
            "evaluation": {
                "cv_folds": self.cv_folds,
                "n_bootstrap": self.n_bootstrap,
                "confidence_level": self.confidence_level,
                "mcnemar_test": "exact_binomial (scipy.stats.binomtest)",
                "figure_dpi": self.figure_dpi,
            },
        }


def set_global_seeds(seed: int = DEFAULT_SEED) -> None:
    """Seed Python, NumPy, and TensorFlow RNGs for reproducible experiments."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)

    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        logger.debug("NumPy not installed; skipped NumPy RNG seeding.")

    try:
        import tensorflow as tf

        tf.random.set_seed(seed)
        if hasattr(tf.keras.utils, "set_random_seed"):
            tf.keras.utils.set_random_seed(seed)
    except ImportError:
        logger.debug("TensorFlow not installed; skipped TensorFlow RNG seeding.")


def configure_gpu() -> List[str]:
    """Enable GPU memory growth when TensorFlow detects physical GPUs.

    Returns:
        List of detected GPU device names (empty list if running on CPU).
    """
    try:
        import tensorflow as tf
    except ImportError:
        logger.debug("TensorFlow not installed; skipped GPU configuration.")
        return []

    gpus = tf.config.list_physical_devices("GPU")
    if not gpus:
        logger.info("No GPU detected; running on CPU.")
        return []

    gpu_names: List[str] = []
    for gpu in gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
            gpu_names.append(gpu.name)
        except RuntimeError as exc:
            logger.warning("Could not set memory growth for %s: %s", gpu.name, exc)
    logger.info("Configured %d GPU(s) with memory growth: %s", len(gpus), gpu_names)
    return gpu_names


def configure_mixed_precision(enable: bool = True) -> str:
    """Enable ``mixed_float16`` policy on GPU when requested; otherwise keep ``float32``."""
    try:
        import tensorflow as tf
    except ImportError:
        return "float32"

    gpus = tf.config.list_physical_devices("GPU")
    if enable and gpus:
        tf.keras.mixed_precision.set_global_policy("mixed_float16")
        logger.info("Enabled mixed_float16 precision on GPU.")
        return "mixed_float16"

    tf.keras.mixed_precision.set_global_policy("float32")
    return "float32"
