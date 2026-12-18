"""Central configuration and reproducibility utilities for the BR35H MRI pipeline.

Implements the Iteration 2 leak-free, anti-overfitting experimental framework:
    - Dual evaluation protocols: Protocol A (locked seed=42 80/20 + contamination
      stratification) and Protocol B (group-disjoint StratifiedGroupKFold on
      canonical near+hflip duplicate clusters).
    - Zero test-set leakage: inner validation carved strictly from X_train via
      StratifiedGroupKFold(7); X_test is never touched during training or tuning.
    - Dual-backbone deep feature extraction (EfficientNetB0 + DenseNet121) with
      2-View TTA (2,304-D fused embeddings) and group 5-fold CV hybrid pipelines.
"""

from __future__ import annotations

import logging
import os
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Tuple

logger = logging.getLogger(__name__)

# Reproducibility & dataset constants
DEFAULT_SEED: int = 42
IMAGE_SIZE: Tuple[int, int] = (224, 224)
INPUT_SHAPE: Tuple[int, int, int] = (224, 224, 3)
TEST_SIZE: float = 0.20

CLASS_NAMES: Tuple[str, str] = ("Healthy", "Tumor")
CLASS_DIR_MAP: Dict[str, int] = {"no": 0, "yes": 1}
IMAGE_EXTENSIONS: Tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")

# Default dataset discovery paths
KAGGLE_INPUT_ROOT: Path = Path("/kaggle/input")
KAGGLE_WORKING_ROOT: Path = Path("/kaggle/working")
DEFAULT_LOCAL_DATA_DIR: Path = Path("./Dataset")
DEFAULT_LOCAL_ZIP_PATH: Path = Path("./Dataset.zip")

# Canonical model display names (Iteration 2 + legacy aliases)
MODEL_NAME_CNN: str = "Custom CNN"
MODEL_NAME_EFFNET: str = "EfficientNetB0"
MODEL_NAME_DENSENET: str = "DenseNet121"
MODEL_NAME_EFF_SVM: str = "EffB0-TTA + RBF-SVM"
MODEL_NAME_DENSE_SVM: str = "DenseNet121-TTA + RBF-SVM"
MODEL_NAME_FUSED_LR: str = "Fused (2304-D) + L2 LogReg"
MODEL_NAME_FUSED_RF: str = "Fused (2304-D) + Regularized RF"
MODEL_NAME_FUSED_SVM: str = "Fused (2304-D) + RBF-SVM"
MODEL_NAME_ENSEMBLE: str = "Calibrated Soft-Voting Ensemble"
MODEL_NAME_THUMBNAIL_1NN: str = "Baseline: 64x64 Thumbnail 1-NN"
MODEL_NAME_METADATA_RF: str = "Baseline: Metadata-Only RF"

# Legacy Iteration 1 aliases kept for backward compatibility
MODEL_NAME_HYBRID_RF: str = "Deep Features + RF"
MODEL_NAME_HYBRID_SVM: str = "Deep Features + SVM"


def is_kaggle_environment() -> bool:
    """Return True when running inside a Kaggle kernel environment."""
    return KAGGLE_INPUT_ROOT.exists() and KAGGLE_WORKING_ROOT.exists()


def default_output_dir() -> Path:
    """Return the default Iteration 2 results directory for Kaggle or local execution."""
    if is_kaggle_environment():
        return KAGGLE_WORKING_ROOT / "results_iter2"
    return Path("./results_iter2")


@dataclass
class PipelineConfig:
    """Configuration container for the Iteration 2 experimental pipeline."""

    # Paths
    data_dir: Optional[Path] = None
    output_dir: Path = field(default_factory=default_output_dir)
    iter1_predictions_path: Optional[Path] = None

    # Protocol & Data
    protocol: str = "both"  # "a", "b", or "both"
    seed: int = DEFAULT_SEED
    image_size: Tuple[int, int] = IMAGE_SIZE
    test_size: float = TEST_SIZE
    inner_val_splits: int = 7
    cv_folds: int = 5
    max_samples_per_class: Optional[int] = None
    smoke_test: bool = False

    # Shared DL training & anti-overfitting settings
    batch_size: int = 32
    use_mixed_precision: bool = True
    label_smoothing: float = 0.05
    weight_decay: float = 1e-4
    l2_reg: float = 1e-4
    early_stopping_patience: int = 3
    reduce_lr_patience: int = 2
    reduce_lr_factor: float = 0.5
    min_lr: float = 1e-6

    # Model 1: Custom CNN Baseline
    cnn_epochs: int = 20
    cnn_learning_rate: float = 1e-3

    # Model 2: EfficientNetB0 Two-Phase Transfer Learning
    use_pretrained_weights: bool = True
    effnet_phase1_epochs: int = 5
    effnet_phase1_lr: float = 1e-3
    effnet_phase2_epochs: int = 12
    effnet_phase2_lr: float = 3e-5
    effnet_unfreeze_from: str = "block5a_"

    # Model 3: DenseNet121 Two-Phase Transfer Learning
    densenet_phase1_epochs: int = 4
    densenet_phase1_lr: float = 1e-3
    densenet_phase2_epochs: int = 10
    densenet_phase2_lr: float = 3e-5
    densenet_unfreeze_from: str = "conv5_"

    feature_layer_name: str = "deep_features"

    # Hybrid ML settings
    use_tta: bool = True
    pca_variance: float = 0.95
    rf_n_estimators: int = 300
    rf_n_jobs: int = -1

    # Explainability (Grad-CAM)
    run_gradcam: bool = True
    gradcam_max_errors: int = 8

    # Evaluation & plotting
    n_bootstrap: int = 2000
    confidence_level: float = 0.95
    n_ece_bins: int = 15
    figure_dpi: int = 300
    save_models: bool = False

    def __post_init__(self) -> None:
        if self.data_dir is not None and not isinstance(self.data_dir, Path):
            self.data_dir = Path(self.data_dir)
        if not isinstance(self.output_dir, Path):
            self.output_dir = Path(self.output_dir)
        if self.iter1_predictions_path is not None and not isinstance(
            self.iter1_predictions_path, Path
        ):
            self.iter1_predictions_path = Path(self.iter1_predictions_path)
        self.protocol = self.protocol.lower().strip()
        if self.protocol not in {"a", "b", "both"}:
            raise ValueError(
                f"Invalid protocol '{self.protocol}'. Expected one of 'a', 'b', or 'both'."
            )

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
    def efficientnet_weights(self) -> Optional[str]:
        return "imagenet" if self.use_pretrained_weights else None

    @property
    def densenet_weights(self) -> Optional[str]:
        return "imagenet" if self.use_pretrained_weights else None

    # Legacy property aliases for backward compatibility
    @property
    def phase1_epochs(self) -> int:
        return self.effnet_phase1_epochs

    @property
    def phase2_epochs(self) -> int:
        return self.effnet_phase2_epochs

    @property
    def phase1_learning_rate(self) -> float:
        return self.effnet_phase1_lr

    @property
    def phase2_learning_rate(self) -> float:
        return self.effnet_phase2_lr

    def ensure_output_dirs(self) -> None:
        """Create output and figure directories if they do not exist."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.figures_dir.mkdir(parents=True, exist_ok=True)
        if self.save_models:
            self.models_dir.mkdir(parents=True, exist_ok=True)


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


def configure_gpu() -> list[str]:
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

    gpu_names: list[str] = []
    for gpu in gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
            gpu_names.append(gpu.name)
        except RuntimeError as exc:
            logger.warning("Could not set memory growth for %s: %s", gpu.name, exc)
    logger.info("Configured %d GPU(s) with memory growth: %s", len(gpus), gpu_names)
    return gpu_names


def configure_mixed_precision(enable: bool = True) -> str:
    """Configure TensorFlow mixed precision policy (auto-enabled on GPU, float32 on CPU).

    Returns:
        Active Keras dtype policy name (``'mixed_float16'`` or ``'float32'``).
    """
    try:
        import tensorflow as tf
        from tensorflow.keras import mixed_precision
    except ImportError:
        logger.debug("TensorFlow not installed; skipped mixed precision configuration.")
        return "float32"

    gpus = tf.config.list_physical_devices("GPU")
    if enable and gpus:
        policy_name = "mixed_float16"
    else:
        policy_name = "float32"

    mixed_precision.set_global_policy(policy_name)
    logger.info(
        "Mixed precision policy set to '%s' (enable=%s, gpus=%d).",
        policy_name,
        enable,
        len(gpus),
    )
    return policy_name
