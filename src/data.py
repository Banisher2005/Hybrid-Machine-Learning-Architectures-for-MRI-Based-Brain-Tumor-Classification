"""BR35H MRI dataset discovery, integrity auditing, preprocessing, and splitting.

Key methodological invariants (Paper Section II.A):
    1. Images are loaded as RGB and resized to 224x224 as ``float32`` in ``[0, 255]``.
       Global ``/ 255.0`` normalization is intentionally NOT applied here so that
       EfficientNetB0 uses its native internal preprocessing while the Custom CNN
       applies its own internal ``Rescaling(1.0 / 255.0)`` layer.
    2. A strict stratified 80/20 train/test split (``random_state=42``) is performed
       before any feature scaling or model fitting, and raw intermediate arrays are
       freed immediately to conserve memory.
"""

from __future__ import annotations

import gc
import logging
import zipfile
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
from sklearn.model_selection import train_test_split

from config import (
    CLASS_DIR_MAP,
    DEFAULT_LOCAL_DATA_DIR,
    DEFAULT_LOCAL_ZIP_PATH,
    DEFAULT_SEED,
    IMAGE_EXTENSIONS,
    IMAGE_SIZE,
    KAGGLE_INPUT_ROOT,
    TEST_SIZE,
)

logger = logging.getLogger(__name__)


@dataclass
class DatasetAudit:
    """Integrity and composition audit collected while loading BR35H MRI scans."""

    dataset_dir: str
    class_counts_raw: Dict[str, int] = field(default_factory=dict)
    class_counts_loaded: Dict[str, int] = field(default_factory=dict)
    skipped_non_image: int = 0
    corrupt_or_unreadable: int = 0
    corrupt_files: List[str] = field(default_factory=list)
    min_width: int = 0
    max_width: int = 0
    min_height: int = 0
    max_height: int = 0
    channel_counts: Dict[int, int] = field(default_factory=dict)
    total_loaded: int = 0
    train_samples: int = 0
    test_samples: int = 0
    max_samples_per_class: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        """Serialize audit report to a JSON-compatible dictionary."""
        data = asdict(self)
        data["channel_counts"] = {str(k): v for k, v in self.channel_counts.items()}
        return data


@dataclass
class DatasetSplit:
    """Stratified train/test MRI tensors (float32 in [0, 255]) and audit metadata."""

    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    paths_train: List[str]
    paths_test: List[str]
    audit: DatasetAudit


def _has_image_files(directory: Path) -> bool:
    """Return True if *directory* contains at least one supported image file."""
    try:
        for entry in directory.iterdir():
            if entry.is_file() and entry.suffix.lower() in IMAGE_EXTENSIONS:
                return True
    except OSError:
        return False
    return False


def _resolve_class_subdirs(parent: Path) -> Optional[Dict[str, Path]]:
    """Return ``{'no': Path, 'yes': Path}`` if *parent* contains both class folders."""
    if not parent.is_dir():
        return None

    exact_no = parent / "no"
    exact_yes = parent / "yes"
    if exact_no.is_dir() and exact_yes.is_dir():
        if _has_image_files(exact_no) and _has_image_files(exact_yes):
            return {"no": exact_no, "yes": exact_yes}

    # Case-insensitive fallback (e.g., No/Yes or NO/YES)
    try:
        subdirs = {entry.name.lower(): entry for entry in parent.iterdir() if entry.is_dir()}
    except OSError:
        return None

    if "no" in subdirs and "yes" in subdirs:
        if _has_image_files(subdirs["no"]) and _has_image_files(subdirs["yes"]):
            return {"no": subdirs["no"], "yes": subdirs["yes"]}

    return None


def _find_binary_dataset_root(root: Path, max_depth: int = 5) -> Optional[Path]:
    """Breadth-first search under *root* for a directory with sibling ``no/`` and ``yes/``."""
    if not root.exists() or not root.is_dir():
        return None

    queue: deque[Tuple[Path, int]] = deque([(root, 0)])
    visited: set[Path] = set()

    while queue:
        current, depth = queue.popleft()
        try:
            resolved = current.resolve()
        except OSError:
            continue
        if resolved in visited:
            continue
        visited.add(resolved)

        if _resolve_class_subdirs(current) is not None:
            return current

        if depth >= max_depth:
            continue

        try:
            children = sorted(
                (entry for entry in current.iterdir() if entry.is_dir()),
                key=lambda p: p.name.lower(),
            )
        except OSError:
            continue

        for child in children:
            queue.append((child, depth + 1))

    return None


def _safe_extract_zip(zip_path: Path, extract_dir: Path) -> None:
    """Safely extract *zip_path* into *extract_dir*, guarding against Zip Slip."""
    extract_dir.mkdir(parents=True, exist_ok=True)
    extract_root = extract_dir.resolve()

    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            target_path = (extract_dir / member.filename).resolve()
            if not target_path.is_relative_to(extract_root):
                raise ValueError(
                    f"Unsafe zip member path detected in {zip_path}: {member.filename}"
                )
        logger.info("Extracting %s -> %s ...", zip_path, extract_dir)
        zf.extractall(extract_dir)


def discover_dataset_dir(
    data_dir: Optional[Union[str, Path]] = None,
    kaggle_input_root: Path = KAGGLE_INPUT_ROOT,
    local_data_dir: Path = DEFAULT_LOCAL_DATA_DIR,
    local_zip_path: Path = DEFAULT_LOCAL_ZIP_PATH,
) -> Path:
    """Discover the BR35H dataset directory containing sibling ``no/`` and ``yes/`` folders.

    Discovery priority order:
        1. Explicit ``data_dir`` path (directory or ``.zip`` archive).
        2. Recursive search under ``/kaggle/input`` (supports
           ``ahmedhamada0/brain-tumor-detection`` and directory layout variants).
        3. Local ``./Dataset`` directory.
        4. Auto-unzip local ``./Dataset.zip`` into ``./Dataset`` if present.

    Raises:
        FileNotFoundError: If no valid directory with ``no/`` and ``yes/`` images is found.
    """
    searched: List[str] = []

    # 1. Explicit CLI/config path
    if data_dir is not None:
        explicit_path = Path(data_dir)
        searched.append(f"explicit path: {explicit_path}")
        if explicit_path.is_file() and explicit_path.suffix.lower() == ".zip":
            extract_target = explicit_path.with_suffix("")
            found = _find_binary_dataset_root(extract_target)
            if found is None:
                _safe_extract_zip(explicit_path, extract_target)
                found = _find_binary_dataset_root(extract_target)
            if found is not None:
                logger.info("Discovered dataset from explicit zip at: %s", found)
                return found
        elif explicit_path.is_dir():
            found = _find_binary_dataset_root(explicit_path)
            if found is not None:
                logger.info("Discovered dataset at explicit path: %s", found)
                return found

        raise FileNotFoundError(
            f"Explicit dataset path '{explicit_path}' does not contain valid sibling "
            f"'no/' and 'yes/' image directories."
        )

    # 2. Kaggle input directory recursive search
    searched.append(f"Kaggle input root: {kaggle_input_root}")
    if kaggle_input_root.exists():
        found = _find_binary_dataset_root(kaggle_input_root)
        if found is not None:
            logger.info("Discovered BR35H dataset under Kaggle input: %s", found)
            return found

    # 3. Local ./Dataset directory
    searched.append(f"local dataset dir: {local_data_dir}")
    if local_data_dir.exists():
        found = _find_binary_dataset_root(local_data_dir)
        if found is not None:
            logger.info("Discovered BR35H dataset at local directory: %s", found)
            return found

    # 4. Auto-unzip ./Dataset.zip if present
    searched.append(f"local archive: {local_zip_path}")
    if local_zip_path.is_file():
        _safe_extract_zip(local_zip_path, local_data_dir)
        found = _find_binary_dataset_root(local_data_dir)
        if found is not None:
            logger.info("Discovered BR35H dataset after extracting %s: %s", local_zip_path, found)
            return found

    raise FileNotFoundError(
        "Could not locate BR35H MRI dataset containing sibling 'no/' and 'yes/' image folders.\n"
        f"Searched: {', '.join(searched)}\n"
        "On Kaggle: attach dataset 'ahmedhamada0/brain-tumor-detection'.\n"
        "Locally: place 'no/' and 'yes/' under './Dataset' (or provide './Dataset.zip' or --data-dir)."
    )


def _read_image_rgb(path: Path) -> Tuple[Optional[np.ndarray], Optional[Tuple[int, int, int]]]:
    """Read an image safely across platforms and convert to 3-channel RGB.

    Returns:
        ``(rgb_image, (orig_height, orig_width, orig_channels))`` or ``(None, None)``
        if the file is missing, empty, or corrupt/unreadable.
    """
    try:
        if not path.is_file() or path.stat().st_size == 0:
            return None, None
        raw_bytes = np.fromfile(str(path), dtype=np.uint8)
        if raw_bytes.size == 0:
            return None, None
        img = cv2.imdecode(raw_bytes, cv2.IMREAD_UNCHANGED)
    except OSError:
        return None, None

    if img is None or img.size == 0:
        return None, None

    if img.ndim == 2:
        orig_h, orig_w = img.shape
        orig_c = 1
        rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    elif img.ndim == 3 and img.shape[2] == 3:
        orig_h, orig_w, orig_c = img.shape
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    elif img.ndim == 3 and img.shape[2] == 4:
        orig_h, orig_w, orig_c = img.shape
        rgb = cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
    else:
        return None, None

    return rgb, (int(orig_h), int(orig_w), int(orig_c))


def load_dataset(
    data_dir: Optional[Union[str, Path]] = None,
    image_size: Tuple[int, int] = IMAGE_SIZE,
    test_size: float = TEST_SIZE,
    seed: int = DEFAULT_SEED,
    max_samples_per_class: Optional[int] = None,
    kaggle_input_root: Path = KAGGLE_INPUT_ROOT,
    local_data_dir: Path = DEFAULT_LOCAL_DATA_DIR,
    local_zip_path: Path = DEFAULT_LOCAL_ZIP_PATH,
) -> DatasetSplit:
    """Discover, audit, load, resize, and stratify-split the BR35H MRI dataset.

    Images are converted to RGB, resized to ``image_size`` (default 224x224), and
    stored as ``float32`` in ``[0, 255]`` without global ``/255`` scaling.

    Args:
        data_dir: Optional explicit dataset path (directory or ``.zip``).
        image_size: Target ``(height, width)`` tuple (default ``(224, 224)``).
        test_size: Fraction allocated to the stratified test split (default ``0.20``).
        seed: Random seed for stratified splitting (default ``42``).
        max_samples_per_class: Optional cap per class (e.g., for fast smoke tests).
        kaggle_input_root: Kaggle input mount path (overrideable in tests).
        local_data_dir: Default local dataset directory (overrideable in tests).
        local_zip_path: Default local dataset archive path (overrideable in tests).

    Returns:
        ``DatasetSplit`` with ``X_train``, ``X_test`` (float32 in ``[0, 255]``),
        ``y_train``, ``y_test`` (int32), split file paths, and ``DatasetAudit``.
    """
    dataset_root = discover_dataset_dir(
        data_dir=data_dir,
        kaggle_input_root=kaggle_input_root,
        local_data_dir=local_data_dir,
        local_zip_path=local_zip_path,
    )
    class_dirs = _resolve_class_subdirs(dataset_root)
    if class_dirs is None:
        raise FileNotFoundError(
            f"Resolved dataset directory '{dataset_root}' no longer contains 'no/' and 'yes/'."
        )

    audit = DatasetAudit(
        dataset_dir=str(dataset_root),
        max_samples_per_class=max_samples_per_class,
    )

    images: List[np.ndarray] = []
    labels: List[int] = []
    file_paths: List[str] = []
    heights: List[int] = []
    widths: List[int] = []

    target_h, target_w = image_size

    for class_key, label in CLASS_DIR_MAP.items():
        class_folder = class_dirs[class_key]
        all_entries = sorted(class_folder.iterdir(), key=lambda p: p.name.lower())
        image_files: List[Path] = []
        for entry in all_entries:
            if not entry.is_file():
                continue
            if entry.suffix.lower() not in IMAGE_EXTENSIONS:
                audit.skipped_non_image += 1
                continue
            image_files.append(entry)

        audit.class_counts_raw[class_key] = len(image_files)
        loaded_for_class = 0

        for img_path in image_files:
            if max_samples_per_class is not None and loaded_for_class >= max_samples_per_class:
                break

            rgb, orig_shape = _read_image_rgb(img_path)
            if rgb is None or orig_shape is None:
                audit.corrupt_or_unreadable += 1
                audit.corrupt_files.append(str(img_path))
                logger.warning("Skipping corrupt or unreadable image: %s", img_path)
                continue

            orig_h, orig_w, orig_c = orig_shape
            heights.append(orig_h)
            widths.append(orig_w)
            audit.channel_counts[orig_c] = audit.channel_counts.get(orig_c, 0) + 1

            resized = cv2.resize(rgb, (target_w, target_h), interpolation=cv2.INTER_AREA)
            images.append(resized.astype(np.float32, copy=False))
            labels.append(label)
            file_paths.append(str(img_path))
            loaded_for_class += 1

        audit.class_counts_loaded[class_key] = loaded_for_class

    audit.total_loaded = len(images)
    if heights and widths:
        audit.min_height = min(heights)
        audit.max_height = max(heights)
        audit.min_width = min(widths)
        audit.max_width = max(widths)

    logger.info(
        "Dataset audit [%s]: raw=%s, loaded=%s (total=%d), corrupt/unreadable=%d, "
        "skipped_non_image=%d, orig_H=[%d..%d], orig_W=[%d..%d], channels=%s",
        dataset_root,
        audit.class_counts_raw,
        audit.class_counts_loaded,
        audit.total_loaded,
        audit.corrupt_or_unreadable,
        audit.skipped_non_image,
        audit.min_height,
        audit.max_height,
        audit.min_width,
        audit.max_width,
        audit.channel_counts,
    )

    for class_key in CLASS_DIR_MAP:
        if audit.class_counts_loaded.get(class_key, 0) < 2:
            raise ValueError(
                f"Insufficient valid images in class '{class_key}' "
                f"(loaded={audit.class_counts_loaded.get(class_key, 0)}; need at least 2 "
                "for stratified train/test splitting)."
            )

    # Assemble float32 tensors in [0, 255] — intentionally NO /255.0 division
    X = np.stack(images, axis=0).astype(np.float32, copy=False)
    y = np.asarray(labels, dtype=np.int32)

    del images, labels
    gc.collect()

    X_train, X_test, y_train, y_test, paths_train, paths_test = train_test_split(
        X,
        y,
        file_paths,
        test_size=test_size,
        random_state=seed,
        stratify=y,
    )

    # Immediately release raw unsplit arrays to reduce peak RAM usage
    del X, y, file_paths
    gc.collect()

    audit.train_samples = int(len(y_train))
    audit.test_samples = int(len(y_test))

    logger.info(
        "Stratified split complete (seed=%d, test_size=%.2f): "
        "X_train=%s (min=%.1f, max=%.1f, dtype=%s), X_test=%s",
        seed,
        test_size,
        X_train.shape,
        float(X_train.min()),
        float(X_train.max()),
        X_train.dtype,
        X_test.shape,
    )

    return DatasetSplit(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        paths_train=list(paths_train),
        paths_test=list(paths_test),
        audit=audit,
    )
