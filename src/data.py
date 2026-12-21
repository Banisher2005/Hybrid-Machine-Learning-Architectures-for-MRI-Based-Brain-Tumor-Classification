"""BR35H & External SARTAJ MRI dataset discovery, duplicate auditing, and splitting.

Key methodological invariants:
    1. Images are loaded as RGB and resized to 224x224 as ``float32`` in ``[0, 255]``.
       Global ``/ 255.0`` normalization is intentionally NOT applied here so every
       backbone applies its own Keras-3-serializable internal preprocessing layer.
    2. Duplicate & Leakage Audit across BR35H computes exact MD5 hashes plus 64-bit
       canonical horizontal-flip-invariant dHash groups (Union-Find clustering),
       reporting ``n_exact_md5_pairs``, ``n_near_hflip_groups``, ``unique_scan_units``,
       and ``test_contaminated_pct``.
    3. Strict stratified **70% Train / 10% Validation / 20% Locked Test** split
       (``seed=42``). ``X_test`` is strictly locked and NEVER passed to
       ``EarlyStopping`` or ``ReduceLROnPlateau``.
    4. External SARTAJ dataset loader (``discover_external_sartaj_dir``,
       ``load_external_sartaj``) performs cross-dataset MD5 + canonical dHash
       deduplication against BR35H so zero overlapping images leak into external
       evaluation, returning both binary (no_tumor vs tumor) and 4-class labels.
"""

from __future__ import annotations

import gc
import hashlib
import logging
import zipfile
from collections import defaultdict, deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

import cv2
import numpy as np
from sklearn.model_selection import train_test_split

from config import (
    CLASS_DIR_MAP,
    DEFAULT_LOCAL_DATA_DIR,
    DEFAULT_LOCAL_EXTERNAL_DIR,
    DEFAULT_LOCAL_ZIP_PATH,
    DEFAULT_SEED,
    IMAGE_EXTENSIONS,
    IMAGE_SIZE,
    KAGGLE_INPUT_ROOT,
    SARTAJ_CLASS_MAP,
    SARTAJ_CLASS_NAMES,
    TEST_SIZE,
    VAL_SIZE,
)

logger = logging.getLogger(__name__)


@dataclass
class DatasetAudit:
    """Integrity, composition, and duplicate/leakage audit for BR35H MRI scans."""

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
    val_samples: int = 0
    test_samples: int = 0
    max_samples_per_class: Optional[int] = None
    # Duplicate / leakage audit fields
    dhash_hamming_threshold: int = 4
    n_exact_md5_pairs: int = 0
    n_exact_md5_groups: int = 0
    n_near_hflip_groups: int = 0
    unique_scan_units: int = 0
    test_contaminated_count: int = 0
    test_contaminated_pct: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        """Serialize audit report to a JSON-compatible dictionary."""
        data = asdict(self)
        data["channel_counts"] = {str(k): v for k, v in self.channel_counts.items()}
        return data


@dataclass
class DatasetSplit:
    """Strict 70/10/20 stratified train/val/test MRI tensors (float32 in [0, 255])."""

    X_train: np.ndarray
    X_val: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    paths_train: List[str]
    paths_val: List[str]
    paths_test: List[str]
    groups_train: np.ndarray
    groups_val: np.ndarray
    groups_test: np.ndarray
    md5_hashes: Set[str]
    canonical_dhashes: np.ndarray
    audit: DatasetAudit


@dataclass
class ExternalDataset:
    """Deduplicated external SARTAJ MRI dataset (binary + 4-class labels)."""

    dataset_dir: str
    class_names: Tuple[str, ...]
    X_train: np.ndarray
    y_train_binary: np.ndarray
    y_train_4class: np.ndarray
    paths_train: List[str]
    X_test: np.ndarray
    y_test_binary: np.ndarray
    y_test_4class: np.ndarray
    paths_test: List[str]
    n_total_raw: int
    n_removed_md5: int
    n_removed_dhash: int
    n_total_clean: int

    @property
    def X_all(self) -> np.ndarray:
        if len(self.X_train) > 0 and len(self.X_test) > 0:
            return np.concatenate([self.X_train, self.X_test], axis=0)
        return self.X_test if len(self.X_test) > 0 else self.X_train

    @property
    def y_all_binary(self) -> np.ndarray:
        if len(self.y_train_binary) > 0 and len(self.y_test_binary) > 0:
            return np.concatenate([self.y_train_binary, self.y_test_binary], axis=0)
        return self.y_test_binary if len(self.y_test_binary) > 0 else self.y_train_binary

    @property
    def y_all_4class(self) -> np.ndarray:
        if len(self.y_train_4class) > 0 and len(self.y_test_4class) > 0:
            return np.concatenate([self.y_train_4class, self.y_test_4class], axis=0)
        return self.y_test_4class if len(self.y_test_4class) > 0 else self.y_train_4class

    def to_audit_dict(self) -> Dict[str, Any]:
        return {
            "dataset_dir": self.dataset_dir,
            "class_names": list(self.class_names),
            "n_total_raw": int(self.n_total_raw),
            "n_removed_md5": int(self.n_removed_md5),
            "n_removed_dhash": int(self.n_removed_dhash),
            "n_total_clean": int(self.n_total_clean),
            "train_samples": int(len(self.y_train_4class)),
            "test_samples": int(len(self.y_test_4class)),
        }


# ---------------------------------------------------------------------------
# Perceptual Hashing & Duplicate Group Clustering
# ---------------------------------------------------------------------------


def compute_file_md5(path: Path) -> str:
    """Compute hex MD5 digest of raw file bytes."""
    h = hashlib.md5()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_dhash64(rgb: np.ndarray, hash_size: int = 8) -> int:
    """Compute a 64-bit horizontal difference hash (dHash) from an RGB image."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) if rgb.ndim == 3 else rgb
    resized = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    bits = diff.reshape(-1)
    val = 0
    for bit in bits:
        val = (val << 1) | int(bit)
    return val


def compute_canonical_dhash64(rgb: np.ndarray, hash_size: int = 8) -> int:
    """Compute horizontal-flip-invariant canonical 64-bit dHash."""
    h_orig = compute_dhash64(rgb, hash_size=hash_size)
    h_flip = compute_dhash64(cv2.flip(rgb, 1), hash_size=hash_size)
    return h_orig if h_orig <= h_flip else h_flip


def hamming_distance64(a: int, b: int) -> int:
    """Return Hamming distance between two 64-bit integer hashes."""
    return (int(a) ^ int(b)).bit_count()


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def cluster_duplicate_groups(
    md5_list: Sequence[str],
    canonical_dhashes: Sequence[int],
    hamming_threshold: int = 4,
) -> Tuple[np.ndarray, Dict[str, int]]:
    """Cluster images into canonical duplicate groups via MD5 + canonical dHash.

    Two images are linked if they share an exact MD5 hash OR if their canonical
    horizontal-flip-invariant 64-bit dHash Hamming distance is ``<= hamming_threshold``.

    Returns:
        ``(group_ids, stats_dict)`` where ``group_ids`` is an ``int32`` array of
        compact group IDs ``0..unique_scan_units-1``.
    """
    n = len(md5_list)
    if n == 0:
        return np.zeros(0, dtype=np.int32), {
            "n_exact_md5_pairs": 0,
            "n_exact_md5_groups": 0,
            "n_near_hflip_groups": 0,
            "unique_scan_units": 0,
        }

    uf = _UnionFind(n)

    # 1. Exact MD5 grouping
    md5_buckets: Dict[str, List[int]] = defaultdict(list)
    for idx, digest in enumerate(md5_list):
        md5_buckets[digest].append(idx)

    n_exact_md5_pairs = 0
    n_exact_md5_groups = 0
    for indices in md5_buckets.values():
        k = len(indices)
        if k > 1:
            n_exact_md5_groups += 1
            n_exact_md5_pairs += k * (k - 1) // 2
            first = indices[0]
            for other in indices[1:]:
                uf.union(first, other)

    # 2. Near-duplicate + horizontal-flip canonical dHash grouping
    # Use vectorized uint64 XOR + popcount lookup table for fast O(N^2) on N <= 5000
    dhash_arr = np.asarray(canonical_dhashes, dtype=np.uint64)
    popcount_lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)

    # First merge exact canonical dHash matches in O(N)
    dhash_buckets: Dict[int, List[int]] = defaultdict(list)
    for idx, dh in enumerate(canonical_dhashes):
        dhash_buckets[int(dh)].append(idx)
    for indices in dhash_buckets.values():
        if len(indices) > 1:
            first = indices[0]
            for other in indices[1:]:
                uf.union(first, other)

    if hamming_threshold > 0 and n > 1:
        # Compare unique dHash representatives to avoid redundant work
        unique_hashes = np.array(list(dhash_buckets.keys()), dtype=np.uint64)
        rep_indices = [dhash_buckets[int(h)][0] for h in unique_hashes]
        m = len(unique_hashes)
        for i in range(m - 1):
            xor_vals = np.bitwise_xor(unique_hashes[i], unique_hashes[i + 1 :])
            # Sum popcount over 8 bytes of uint64
            bytes_view = xor_vals.view(np.uint8).reshape(-1, 8)
            dists = popcount_lut[bytes_view].sum(axis=1)
            matches = np.nonzero(dists <= hamming_threshold)[0]
            for rel_j in matches:
                uf.union(rep_indices[i], rep_indices[i + 1 + int(rel_j)])

    # Compact group IDs
    root_to_gid: Dict[int, int] = {}
    group_sizes: Dict[int, int] = defaultdict(int)
    group_ids = np.empty(n, dtype=np.int32)
    for idx in range(n):
        root = uf.find(idx)
        if root not in root_to_gid:
            root_to_gid[root] = len(root_to_gid)
        gid = root_to_gid[root]
        group_ids[idx] = gid
        group_sizes[gid] += 1

    unique_scan_units = len(root_to_gid)
    n_near_hflip_groups = sum(1 for sz in group_sizes.values() if sz > 1)

    return group_ids, {
        "n_exact_md5_pairs": int(n_exact_md5_pairs),
        "n_exact_md5_groups": int(n_exact_md5_groups),
        "n_near_hflip_groups": int(n_near_hflip_groups),
        "unique_scan_units": int(unique_scan_units),
    }


def _is_dhash_duplicate(
    query_dhash: int,
    reference_dhashes: np.ndarray,
    hamming_threshold: int = 4,
) -> bool:
    """Return True if *query_dhash* is within *hamming_threshold* of any reference hash."""
    if reference_dhashes.size == 0:
        return False
    xor_vals = np.bitwise_xor(np.uint64(query_dhash), reference_dhashes)
    popcount_lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    bytes_view = xor_vals.view(np.uint8).reshape(-1, 8)
    dists = popcount_lut[bytes_view].sum(axis=1)
    return bool(np.any(dists <= hamming_threshold))


# ---------------------------------------------------------------------------
# Dataset Directory Discovery
# ---------------------------------------------------------------------------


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

    try:
        subdirs = {entry.name.lower(): entry for entry in parent.iterdir() if entry.is_dir()}
    except OSError:
        return None

    if "no" in subdirs and "yes" in subdirs:
        if _has_image_files(subdirs["no"]) and _has_image_files(subdirs["yes"]):
            return {"no": subdirs["no"], "yes": subdirs["yes"]}

    return None


def _resolve_sartaj_4class_subdirs(parent: Path) -> Optional[Dict[str, Path]]:
    """Return mapping of SARTAJ 4-class folders if *parent* contains all 4 classes."""
    if not parent.is_dir():
        return None
    try:
        subdirs = {entry.name.lower(): entry for entry in parent.iterdir() if entry.is_dir()}
    except OSError:
        return None

    if all(cls_name in subdirs for cls_name in SARTAJ_CLASS_NAMES):
        if all(_has_image_files(subdirs[cls_name]) for cls_name in SARTAJ_CLASS_NAMES):
            return {cls_name: subdirs[cls_name] for cls_name in SARTAJ_CLASS_NAMES}
    return None


def _is_sartaj_root(parent: Path) -> bool:
    """Return True if *parent* contains Testing/ (or Training/) with SARTAJ 4 classes."""
    if not parent.is_dir():
        return False
    try:
        subdirs = {entry.name.lower(): entry for entry in parent.iterdir() if entry.is_dir()}
    except OSError:
        return False

    if "testing" in subdirs and _resolve_sartaj_4class_subdirs(subdirs["testing"]) is not None:
        return True
    if "training" in subdirs and _resolve_sartaj_4class_subdirs(subdirs["training"]) is not None:
        return True
    if _resolve_sartaj_4class_subdirs(parent) is not None:
        return True
    return False


def _find_binary_dataset_root(root: Path, max_depth: int = 5) -> Optional[Path]:
    """Breadth-first search under *root* for a directory with sibling ``no/`` and ``yes/``."""
    if not root.exists() or not root.is_dir():
        return None

    queue: deque[Tuple[Path, int]] = deque([(root, 0)])
    visited: Set[Path] = set()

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


def _find_sartaj_dataset_root(root: Path, max_depth: int = 5) -> Optional[Path]:
    """Breadth-first search under *root* for a SARTAJ 4-class MRI directory."""
    if not root.exists() or not root.is_dir():
        return None

    queue: deque[Tuple[Path, int]] = deque([(root, 0)])
    visited: Set[Path] = set()

    while queue:
        current, depth = queue.popleft()
        try:
            resolved = current.resolve()
        except OSError:
            continue
        if resolved in visited:
            continue
        visited.add(resolved)

        if _is_sartaj_root(current):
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
    """Discover the BR35H dataset directory containing sibling ``no/`` and ``yes/`` folders."""
    searched: List[str] = []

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

    searched.append(f"Kaggle input root: {kaggle_input_root}")
    if kaggle_input_root.exists():
        found = _find_binary_dataset_root(kaggle_input_root)
        if found is not None:
            logger.info("Discovered BR35H dataset under Kaggle input: %s", found)
            return found

    searched.append(f"local dataset dir: {local_data_dir}")
    if local_data_dir.exists():
        found = _find_binary_dataset_root(local_data_dir)
        if found is not None:
            logger.info("Discovered BR35H dataset at local directory: %s", found)
            return found

    searched.append(f"local archive: {local_zip_path}")
    if local_zip_path.is_file():
        _safe_extract_zip(local_zip_path, local_data_dir)
        found = _find_binary_dataset_root(local_data_dir)
        if found is not None:
            logger.info("Discovered BR35H dataset after extracting %s: %s", local_zip_path, found)
            return found

    raise FileNotFoundError(
        "Could not locate BR35H MRI dataset containing sibling 'no/' and 'yes/' image folders.\n"
        f"Searched: {', '.join(searched)}"
    )


def discover_external_sartaj_dir(
    external_dir: Optional[Union[str, Path]] = None,
    kaggle_input_root: Path = KAGGLE_INPUT_ROOT,
    local_external_dir: Path = DEFAULT_LOCAL_EXTERNAL_DIR,
) -> Path:
    """Discover the external SARTAJ 4-class MRI dataset directory."""
    searched: List[str] = []

    if external_dir is not None:
        explicit_path = Path(external_dir)
        searched.append(f"explicit path: {explicit_path}")
        if explicit_path.is_dir():
            found = _find_sartaj_dataset_root(explicit_path)
            if found is not None:
                logger.info("Discovered external SARTAJ dataset at: %s", found)
                return found
        raise FileNotFoundError(
            f"Explicit external SARTAJ path '{explicit_path}' does not contain valid "
            f"SARTAJ 4-class MRI folders ({', '.join(SARTAJ_CLASS_NAMES)})."
        )

    searched.append(f"Kaggle input root: {kaggle_input_root}")
    if kaggle_input_root.exists():
        found = _find_sartaj_dataset_root(kaggle_input_root)
        if found is not None:
            logger.info("Discovered external SARTAJ dataset under Kaggle input: %s", found)
            return found

    searched.append(f"local external dir: {local_external_dir}")
    if local_external_dir.exists():
        found = _find_sartaj_dataset_root(local_external_dir)
        if found is not None:
            logger.info("Discovered external SARTAJ dataset at: %s", found)
            return found

    raise FileNotFoundError(
        "Could not locate external SARTAJ MRI dataset "
        "(sartajbhuvaji/brain-tumor-classification-mri).\n"
        f"Searched: {', '.join(searched)}"
    )


# ---------------------------------------------------------------------------
# Image I/O and Loaders
# ---------------------------------------------------------------------------


def _read_image_rgb(path: Path) -> Tuple[Optional[np.ndarray], Optional[Tuple[int, int, int]]]:
    """Read an image safely across platforms and convert to 3-channel RGB."""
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
    val_size: float = VAL_SIZE,
    test_size: float = TEST_SIZE,
    seed: int = DEFAULT_SEED,
    dhash_hamming_threshold: int = 4,
    max_samples_per_class: Optional[int] = None,
    kaggle_input_root: Path = KAGGLE_INPUT_ROOT,
    local_data_dir: Path = DEFAULT_LOCAL_DATA_DIR,
    local_zip_path: Path = DEFAULT_LOCAL_ZIP_PATH,
) -> DatasetSplit:
    """Discover, audit (incl. MD5 + canonical dHash duplicates), and split BR35H (70/10/20).

    Images are stored as ``float32`` in ``[0, 255]`` without global ``/255`` scaling.
    ``X_test`` is strictly locked and separated from both ``X_train`` and ``X_val``.
    """
    if val_size <= 0.0 or test_size <= 0.0 or (val_size + test_size) >= 1.0:
        raise ValueError(
            f"Invalid split ratios: val_size={val_size}, test_size={test_size}. "
            "Both must be > 0 and sum to < 1."
        )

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
        dhash_hamming_threshold=dhash_hamming_threshold,
    )

    images: List[np.ndarray] = []
    labels: List[int] = []
    file_paths: List[str] = []
    md5_list: List[str] = []
    dhash_list: List[int] = []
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

            md5_list.append(compute_file_md5(img_path))
            dhash_list.append(compute_canonical_dhash64(rgb))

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

    for class_key in CLASS_DIR_MAP:
        if audit.class_counts_loaded.get(class_key, 0) < 4:
            raise ValueError(
                f"Insufficient valid images in class '{class_key}' "
                f"(loaded={audit.class_counts_loaded.get(class_key, 0)}; need at least 4 "
                "for stratified 70/10/20 train/val/test splitting)."
            )

    # Duplicate / leakage audit via MD5 + canonical horizontal-flip-invariant dHash
    group_ids, dup_stats = cluster_duplicate_groups(
        md5_list=md5_list,
        canonical_dhashes=dhash_list,
        hamming_threshold=dhash_hamming_threshold,
    )
    audit.n_exact_md5_pairs = dup_stats["n_exact_md5_pairs"]
    audit.n_exact_md5_groups = dup_stats["n_exact_md5_groups"]
    audit.n_near_hflip_groups = dup_stats["n_near_hflip_groups"]
    audit.unique_scan_units = dup_stats["unique_scan_units"]

    X = np.stack(images, axis=0).astype(np.float32, copy=False)
    y = np.asarray(labels, dtype=np.int32)
    canonical_dhashes = np.asarray(dhash_list, dtype=np.uint64)
    md5_set = set(md5_list)

    del images, labels
    gc.collect()

    # Stage 1: Stratified 80% Train+Val / 20% Locked Test
    indices = np.arange(len(y))
    idx_trainval, idx_test = train_test_split(
        indices,
        test_size=test_size,
        random_state=seed,
        stratify=y,
    )

    # Stage 2: Stratified 70% Train / 10% Validation from remaining 80%
    val_relative = val_size / (1.0 - test_size)
    idx_train, idx_val = train_test_split(
        idx_trainval,
        test_size=val_relative,
        random_state=seed,
        stratify=y[idx_trainval],
    )

    X_train, y_train = X[idx_train], y[idx_train]
    X_val, y_val = X[idx_val], y[idx_val]
    X_test, y_test = X[idx_test], y[idx_test]

    paths_train = [file_paths[i] for i in idx_train]
    paths_val = [file_paths[i] for i in idx_val]
    paths_test = [file_paths[i] for i in idx_test]

    groups_train = group_ids[idx_train]
    groups_val = group_ids[idx_val]
    groups_test = group_ids[idx_test]

    # Release raw unsplit tensor immediately
    del X, y, file_paths
    gc.collect()

    # Measure cross-split duplicate group contamination in the locked test set
    trainval_group_set = set(groups_train.tolist()) | set(groups_val.tolist())
    test_contaminated = sum(1 for g in groups_test.tolist() if g in trainval_group_set)
    audit.test_contaminated_count = int(test_contaminated)
    audit.test_contaminated_pct = (
        round(100.0 * test_contaminated / len(groups_test), 2) if len(groups_test) > 0 else 0.0
    )

    audit.train_samples = int(len(y_train))
    audit.val_samples = int(len(y_val))
    audit.test_samples = int(len(y_test))

    logger.info(
        "BR35H Audit [%s]: total=%d | split=%d/%d/%d (70/10/20) | "
        "exact_md5_pairs=%d | near_hflip_groups=%d | unique_scan_units=%d | "
        "test_contaminated=%d (%.2f%%)",
        dataset_root,
        audit.total_loaded,
        audit.train_samples,
        audit.val_samples,
        audit.test_samples,
        audit.n_exact_md5_pairs,
        audit.n_near_hflip_groups,
        audit.unique_scan_units,
        audit.test_contaminated_count,
        audit.test_contaminated_pct,
    )

    return DatasetSplit(
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
        paths_train=paths_train,
        paths_val=paths_val,
        paths_test=paths_test,
        groups_train=groups_train,
        groups_val=groups_val,
        groups_test=groups_test,
        md5_hashes=md5_set,
        canonical_dhashes=canonical_dhashes,
        audit=audit,
    )


def _load_sartaj_split_folder(
    split_dir: Path,
    image_size: Tuple[int, int],
    reference_md5s: Set[str],
    reference_dhashes: np.ndarray,
    dhash_threshold: int,
    max_samples_per_class: Optional[int],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str], int, int, int]:
    """Load one SARTAJ split folder (Training or Testing) with cross-dataset dedup."""
    class_dirs = _resolve_sartaj_4class_subdirs(split_dir)
    if class_dirs is None:
        empty_x = np.zeros((0, image_size[0], image_size[1], 3), dtype=np.float32)
        empty_y = np.zeros(0, dtype=np.int32)
        return empty_x, empty_y, empty_y, [], 0, 0, 0

    images: List[np.ndarray] = []
    y_bin: List[int] = []
    y_4c: List[int] = []
    paths: List[str] = []
    n_raw = 0
    n_rem_md5 = 0
    n_rem_dhash = 0
    target_h, target_w = image_size

    for cls_name in SARTAJ_CLASS_NAMES:
        cls_id = SARTAJ_CLASS_MAP[cls_name]
        bin_label = 0 if cls_name == "no_tumor" else 1
        folder = class_dirs[cls_name]
        entries = sorted(
            (p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS),
            key=lambda p: p.name.lower(),
        )
        loaded_cls = 0
        for img_path in entries:
            if max_samples_per_class is not None and loaded_cls >= max_samples_per_class:
                break
            rgb, _ = _read_image_rgb(img_path)
            if rgb is None:
                continue
            n_raw += 1

            md5_hex = compute_file_md5(img_path)
            if md5_hex in reference_md5s:
                n_rem_md5 += 1
                continue

            cdhash = compute_canonical_dhash64(rgb)
            if _is_dhash_duplicate(cdhash, reference_dhashes, hamming_threshold=dhash_threshold):
                n_rem_dhash += 1
                continue

            resized = cv2.resize(rgb, (target_w, target_h), interpolation=cv2.INTER_AREA)
            images.append(resized.astype(np.float32, copy=False))
            y_bin.append(bin_label)
            y_4c.append(cls_id)
            paths.append(str(img_path))
            loaded_cls += 1

    if images:
        X = np.stack(images, axis=0).astype(np.float32, copy=False)
    else:
        X = np.zeros((0, target_h, target_w, 3), dtype=np.float32)
    return (
        X,
        np.asarray(y_bin, dtype=np.int32),
        np.asarray(y_4c, dtype=np.int32),
        paths,
        n_raw,
        n_rem_md5,
        n_rem_dhash,
    )


def load_external_sartaj(
    external_dir: Optional[Union[str, Path]] = None,
    reference_md5s: Optional[Iterable[str]] = None,
    reference_dhashes: Optional[Sequence[int]] = None,
    dhash_threshold: int = 4,
    image_size: Tuple[int, int] = IMAGE_SIZE,
    max_samples_per_class: Optional[int] = None,
    kaggle_input_root: Path = KAGGLE_INPUT_ROOT,
    local_external_dir: Path = DEFAULT_LOCAL_EXTERNAL_DIR,
) -> ExternalDataset:
    """Load external SARTAJ MRI dataset with cross-dataset MD5 + dHash deduplication.

    Drops any image whose MD5 matches ``reference_md5s`` OR whose canonical 64-bit
    dHash is within ``dhash_threshold`` of ``reference_dhashes`` (BR35H), ensuring
    zero cross-dataset leakage.
    """
    root = discover_external_sartaj_dir(
        external_dir=external_dir,
        kaggle_input_root=kaggle_input_root,
        local_external_dir=local_external_dir,
    )

    ref_md5_set: Set[str] = set(reference_md5s) if reference_md5s is not None else set()
    ref_dhash_arr = (
        np.asarray(list(reference_dhashes), dtype=np.uint64)
        if reference_dhashes is not None
        else np.zeros(0, dtype=np.uint64)
    )

    subdirs = {entry.name.lower(): entry for entry in root.iterdir() if entry.is_dir()}

    if "training" in subdirs or "testing" in subdirs:
        if "training" in subdirs:
            X_tr, yb_tr, y4_tr, p_tr, raw_tr, md5_tr, dh_tr = _load_sartaj_split_folder(
                subdirs["training"],
                image_size,
                ref_md5_set,
                ref_dhash_arr,
                dhash_threshold,
                max_samples_per_class,
            )
        else:
            X_tr = np.zeros((0, image_size[0], image_size[1], 3), dtype=np.float32)
            yb_tr = np.zeros(0, dtype=np.int32)
            y4_tr = np.zeros(0, dtype=np.int32)
            p_tr, raw_tr, md5_tr, dh_tr = [], 0, 0, 0

        if "testing" in subdirs:
            X_te, yb_te, y4_te, p_te, raw_te, md5_te, dh_te = _load_sartaj_split_folder(
                subdirs["testing"],
                image_size,
                ref_md5_set,
                ref_dhash_arr,
                dhash_threshold,
                max_samples_per_class,
            )
        else:
            X_te = np.zeros((0, image_size[0], image_size[1], 3), dtype=np.float32)
            yb_te = np.zeros(0, dtype=np.int32)
            y4_te = np.zeros(0, dtype=np.int32)
            p_te, raw_te, md5_te, dh_te = [], 0, 0, 0
    else:
        # Flat 4-class directory fallback -> put into test split
        X_tr = np.zeros((0, image_size[0], image_size[1], 3), dtype=np.float32)
        yb_tr = np.zeros(0, dtype=np.int32)
        y4_tr = np.zeros(0, dtype=np.int32)
        p_tr, raw_tr, md5_tr, dh_tr = [], 0, 0, 0
        X_te, yb_te, y4_te, p_te, raw_te, md5_te, dh_te = _load_sartaj_split_folder(
            root,
            image_size,
            ref_md5_set,
            ref_dhash_arr,
            dhash_threshold,
            max_samples_per_class,
        )

    n_total_raw = raw_tr + raw_te
    n_removed_md5 = md5_tr + md5_te
    n_removed_dhash = dh_tr + dh_te
    n_total_clean = int(len(y4_tr) + len(y4_te))

    logger.info(
        "External SARTAJ [%s]: raw=%d | removed_md5=%d | removed_dhash=%d | "
        "clean=%d (train=%d, test=%d)",
        root,
        n_total_raw,
        n_removed_md5,
        n_removed_dhash,
        n_total_clean,
        len(y4_tr),
        len(y4_te),
    )

    return ExternalDataset(
        dataset_dir=str(root),
        class_names=SARTAJ_CLASS_NAMES,
        X_train=X_tr,
        y_train_binary=yb_tr,
        y_train_4class=y4_tr,
        paths_train=p_tr,
        X_test=X_te,
        y_test_binary=yb_te,
        y_test_4class=y4_te,
        paths_test=p_te,
        n_total_raw=n_total_raw,
        n_removed_md5=n_removed_md5,
        n_removed_dhash=n_removed_dhash,
        n_total_clean=n_total_clean,
    )
