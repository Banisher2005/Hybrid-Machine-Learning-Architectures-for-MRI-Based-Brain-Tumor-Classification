"""Central configuration and reproducibility utilities for the BR35H MRI pipeline.

Implements the exact experimental defaults from:
    "A Comparative Evaluation of Deep Learning and Hybrid Machine Learning
    Architectures for MRI-Based Brain Tumor Classification"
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

# Canonical model display names (matching Paper Table I)
MODEL_NAME_CNN: str = "Custom CNN"
MODEL_NAME_EFFNET: str = "EfficientNetB0"
MODEL_NAME_HYBRID_RF: str = "Deep Features + RF"
MODEL_NAME_HYBRID_SVM: str = "Deep Features + SVM"


def is_kaggle_environment() -> bool:
    """Return True when running inside a Kaggle kernel environment."""
    return KAGGLE_INPUT_ROOT.exists() and KAGGLE_WORKING_ROOT.exists()


def default_output_dir() -> Path:
    """Return the default results directory for Kaggle or local execution."""
    if is_kaggle_environment():
        return KAGGLE_WORKING_ROOT / "results"
    return Path("./results")


@dataclass
class PipelineConfig:
    """Configuration container for the full experimental pipeline."""

    # Paths
    data_dir: Optional[Path] = None
    output_dir: Path = field(default_factory=default_output_dir)

    # Reproducibility & Data
    seed: int = DEFAULT_SEED
    image_size: Tuple[int, int] = IMAGE_SIZE
    test_size: float = TEST_SIZE
    max_samples_per_class: Optional[int] = None
    smoke_test: bool = False

    # Shared DL training settings
    batch_size: int = 32
    early_stopping_patience: int = 5
    reduce_lr_patience: int = 2
    reduce_lr_factor: float = 0.5
    min_lr: float = 1e-6

    # Model 1: Custom CNN Baseline
    cnn_epochs: int = 30
    cnn_learning_rate: float = 1e-3

    # Model 2: EfficientNetB0 Two-Phase Transfer Learning
    use_pretrained_weights: bool = True
    phase1_epochs: int = 10
    phase1_learning_rate: float = 1e-3
    phase2_epochs: int = 15
    phase2_learning_rate: float = 1e-5
    feature_layer_name: str = "deep_features"

    # Models 3 & 4: Hybrid ML classifiers
    rf_n_estimators: int = 100
    rf_n_jobs: int = -1
    svm_kernel: str = "rbf"
    svm_c: float = 1.0

    # Evaluation & plotting
    n_bootstrap: int = 1000
    confidence_level: float = 0.95
    figure_dpi: int = 300
    save_models: bool = False

    def __post_init__(self) -> None:
        if self.data_dir is not None and not isinstance(self.data_dir, Path):
            self.data_dir = Path(self.data_dir)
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
    def efficientnet_weights(self) -> Optional[str]:
        return "imagenet" if self.use_pretrained_weights else None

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
