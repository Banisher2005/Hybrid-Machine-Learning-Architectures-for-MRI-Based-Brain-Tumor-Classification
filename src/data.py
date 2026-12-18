"""BR35H MRI dataset discovery, duplicate auditing, aspect-preserving preprocessing, and splitting.

Iteration 2 methodological invariants:
    1. **Aspect-Preserving Zero-Pad-to-Square**: Each image is symmetrically zero-padded
       to a square before ``cv2.INTER_AREA`` resizing to ``224x224`` as ``float32`` in
       ``[0, 255]``. This eliminates the aspect-ratio metadata shortcut while preserving
       raw pixel scale for EfficientNetB0 (built-in preprocessing), DenseNet121 (internal
       ImageNet normalization), and Custom CNN (internal ``Rescaling(1/255)``).
    2. **Perceptual & Canonical H-Flip Duplicate Audit**: Computes exact MD5, 64-bit dHash,
       64-bit DCT pHash (``cv2.dct``), 64x64 z-scored thumbnail Pearson correlation, and
       horizontal-flip canonical hashes, grouping images via Union-Find into ``strict``,
       ``near``, and ``near_hflip`` clusters.
    3. **Dual Evaluation Protocols**:
       - Protocol A (``protocol="a"``): Locked ``seed=42`` stratified 80/20 split (2400/600)
         plus boolean test masks (``test_clean_strict``, ``test_clean_nearflip``,
         ``test_contaminated``) for contamination-stratified reporting.
       - Protocol B (``protocol="b"``): Group-disjoint ``StratifiedGroupKFold(n_splits=5)``
         fold 0 on ``near_hflip`` groups (zero cluster overlap between train and test).
    4. **Zero Test-Set Leakage Inner Validation**: Carves ~15% inner validation split from
       ``X_train`` ONLY via ``StratifiedGroupKFold(n_splits=7)`` fold 0 (with graceful
       fallback on tiny smoke datasets). ``X_test`` is never exposed to training callbacks.
"""

from __future__ import annotations

import gc
import hashlib
import logging
import os
import zipfile
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, train_test_split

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

# Lookup table for fast vectorized popcount on uint8 arrays (0..255)
_POPCOUNT_LUT: np.ndarray = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


class _UnionFind:
    """Path-compressed Union-Find (disjoint-set) structure for duplicate clustering."""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:
            nxt = self.parent[x]
            self.parent[x] = root
            x = nxt
        return root

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1

    def group_ids(self) -> np.ndarray:
        """Return contiguous integer group IDs ``0..K-1`` for all elements."""
        root_to_gid: Dict[int, int] = {}
        ids = np.empty(len(self.parent), dtype=np.int32)
        for i in range(len(self.parent)):
            r = self.find(i)
            if r not in root_to_gid:
                root_to_gid[r] = len(root_to_gid)
            ids[i] = root_to_gid[r]
        return ids


@dataclass
class DatasetAudit:
    """Integrity, metadata, and duplicate-leakage audit for BR35H MRI scans."""

    dataset_dir: str
    protocol: str = "a"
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
    inner_train_samples: int = 0
    inner_val_samples: int = 0
    max_samples_per_class: Optional[int] = None
    # Duplicate / near-duplicate audit fields
    exact_md5_pairs: int = 0
    strict_pairs: int = 0
    strict_groups: int = 0
    near_pairs: int = 0
    near_groups: int = 0
    near_hflip_pairs: int = 0
    near_hflip_groups: int = 0
    effective_unique_units: int = 0
    cross_class_strict_pairs: int = 0
    cross_class_near_hflip_pairs: int = 0
    cross_split_strict_pairs: int = 0
    cross_split_near_hflip_pairs: int = 0
    test_clean_strict_count: int = 0
    test_clean_nearflip_count: int = 0
    test_contaminated_count: int = 0
    train_test_group_overlap: int = 0

    def to_dict(self) -> Dict[str, Any]:
        """Serialize audit report to a JSON-compatible dictionary."""
        data = asdict(self)
        data["channel_counts"] = {str(k): v for k, v in self.channel_counts.items()}
        return data


@dataclass
class DatasetSplit:
    """Train/test MRI tensors (float32 in [0, 255]), inner-val indices, groups, and metadata."""

    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    paths_train: List[str]
    paths_test: List[str]
    audit: DatasetAudit
    protocol: str = "a"
    groups_train: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.int32))
    groups_test: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.int32))
    strict_groups_train: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.int32))
    strict_groups_test: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.int32))
    inner_train_idx: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.int64))
    inner_val_idx: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.int64))
    test_clean_strict: np.ndarray = field(default_factory=lambda: np.array([], dtype=bool))
    test_clean_nearflip: np.ndarray = field(default_factory=lambda: np.array([], dtype=bool))
    test_contaminated: np.ndarray = field(default_factory=lambda: np.array([], dtype=bool))
    metadata_train: Optional[pd.DataFrame] = None
    metadata_test: Optional[pd.DataFrame] = None
    thumbnails_train: Optional[np.ndarray] = None
    thumbnails_test: Optional[np.ndarray] = None

    @property
    def X_inner_train(self) -> np.ndarray:
        return self.X_train[self.inner_train_idx]

    @property
    def y_inner_train(self) -> np.ndarray:
        return self.y_train[self.inner_train_idx]

    @property
    def X_inner_val(self) -> np.ndarray:
        return self.X_train[self.inner_val_idx]

    @property
    def y_inner_val(self) -> np.ndarray:
        return self.y_train[self.inner_val_idx]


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
        2. Recursive search under ``/kaggle/input``.
        3. Local ``./Dataset`` directory.
        4. Auto-unzip local ``./Dataset.zip`` into ``./Dataset`` if present.
    """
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
        f"Searched: {', '.join(searched)}\n"
        "On Kaggle: attach dataset 'ahmedhamada0/brain-tumor-detection'.\n"
        "Locally: place 'no/' and 'yes/' under './Dataset' (or provide './Dataset.zip' or --data-dir)."
    )


def pad_to_square_and_resize(
    rgb: np.ndarray,
    image_size: Tuple[int, int] = IMAGE_SIZE,
) -> np.ndarray:
    """Symmetrically zero-pad an RGB image to a square, then resize via ``cv2.INTER_AREA``.

    Eliminates aspect-ratio distortion (and associated class metadata shortcuts) while
    preserving raw ``[0, 255]`` float32 intensity values.
    """
    h, w = rgb.shape[:2]
    side = max(h, w)
    if h != w:
        top = (side - h) // 2
        bottom = side - h - top
        left = (side - w) // 2
        right = side - w - left
        squared = cv2.copyMakeBorder(
            rgb,
            top,
            bottom,
            left,
            right,
            borderType=cv2.BORDER_CONSTANT,
            value=(0, 0, 0),
        )
    else:
        squared = rgb

    target_h, target_w = image_size
    resized = cv2.resize(squared, (target_w, target_h), interpolation=cv2.INTER_AREA)
    return resized.astype(np.float32, copy=False)


def compute_dhash_bytes(gray: np.ndarray) -> np.ndarray:
    """Compute a 64-bit difference hash (dHash) packed into 8 uint8 bytes."""
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    diff = (small[:, 1:] > small[:, :-1]).astype(np.uint8).reshape(64)
    return np.packbits(diff)


def compute_phash_bytes(gray: np.ndarray) -> np.ndarray:
    """Compute a 64-bit DCT perceptual hash (pHash) via ``cv2.dct`` packed into 8 uint8 bytes."""
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    dct = cv2.dct(small)
    top_left = dct[:8, :8]
    # Use median of the 63 AC coefficients (excluding DC component [0, 0])
    ac = top_left.reshape(-1)[1:]
    med = float(np.median(ac))
    bits = (top_left.reshape(64) > med).astype(np.uint8)
    return np.packbits(bits)


def compute_zscored_thumbnail(gray: np.ndarray, size: int = 64) -> np.ndarray:
    """Return a unit-L2-norm zero-mean ``size x size`` float32 thumbnail vector."""
    thumb = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32).reshape(-1)
    thumb -= float(thumb.mean())
    norm = float(np.linalg.norm(thumb))
    if norm > 1e-8:
        thumb /= norm
    return thumb


def _decode_and_extract_single(
    args: Tuple[Path, int, Tuple[int, int]],
) -> Optional[Dict[str, Any]]:
    """Decode one image file and compute padded 224x224 tensor, hashes, thumbnail, and metadata."""
    path, label, image_size = args
    try:
        if not path.is_file():
            return None
        file_size = int(path.stat().st_size)
        if file_size == 0:
            return None
        raw_bytes = path.read_bytes()
        if not raw_bytes:
            return None
        md5_hex = hashlib.md5(raw_bytes).hexdigest()
        buf = np.frombuffer(raw_bytes, dtype=np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
    except OSError:
        return None

    if img is None or img.size == 0:
        return None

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
        return None

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray_flip = cv2.flip(gray, 1)

    dhash = compute_dhash_bytes(gray)
    phash = compute_phash_bytes(gray)
    dhash_flip = compute_dhash_bytes(gray_flip)
    phash_flip = compute_phash_bytes(gray_flip)
    thumb = compute_zscored_thumbnail(gray, size=64)

    padded_tensor = pad_to_square_and_resize(rgb, image_size=image_size)
    mean_intensity = float(gray.mean())
    std_intensity = float(gray.std())

    return {
        "tensor": padded_tensor,
        "label": int(label),
        "path": str(path),
        "filename": path.name,
        "orig_h": int(orig_h),
        "orig_w": int(orig_w),
        "orig_channels": int(orig_c),
        "aspect_ratio": float(orig_w / max(1, orig_h)),
        "area": int(orig_h * orig_w),
        "file_size": file_size,
        "mean_intensity": mean_intensity,
        "std_intensity": std_intensity,
        "md5": md5_hex,
        "dhash": dhash,
        "phash": phash,
        "dhash_flip": dhash_flip,
        "phash_flip": phash_flip,
        "thumb": thumb,
    }


def compute_duplicate_groups(
    md5_list: Sequence[str],
    dhashes: np.ndarray,
    phashes: np.ndarray,
    dhashes_flip: np.ndarray,
    phashes_flip: np.ndarray,
    thumbnails: np.ndarray,
    labels: np.ndarray,
    block_size: int = 512,
) -> Dict[str, Any]:
    """Build ``strict``, ``near``, and ``near_hflip`` duplicate clusters via Union-Find.

    Criteria (from BR35H perceptual audit):
        - ``strict``: exact MD5 OR (``dH <= 2`` AND ``pH <= 4`` AND ``corr >= 0.95``)
        - ``near``: ``strict`` OR (``dH <= 6`` AND ``pH <= 10`` AND ``corr >= 0.90``)
        - ``near_hflip``: ``near`` OR (``dH_hflip <= 6`` AND ``pH_hflip <= 10``)
    """
    n = len(md5_list)
    uf_strict = _UnionFind(n)
    uf_near = _UnionFind(n)
    uf_near_hflip = _UnionFind(n)

    exact_md5_pairs = 0
    strict_pairs = 0
    near_pairs = 0
    near_hflip_pairs = 0
    cross_class_strict_pairs = 0
    cross_class_near_hflip_pairs = 0

    # Exact MD5 grouping
    md5_buckets: Dict[str, List[int]] = {}
    for idx, h in enumerate(md5_list):
        md5_buckets.setdefault(h, []).append(idx)
    for idxs in md5_buckets.values():
        k = len(idxs)
        if k > 1:
            exact_md5_pairs += k * (k - 1) // 2
            first = idxs[0]
            for other in idxs[1:]:
                uf_strict.union(first, other)
                uf_near.union(first, other)
                uf_near_hflip.union(first, other)

    # Vectorized block-wise perceptual comparison (upper triangle only)
    for i0 in range(0, n, block_size):
        i1 = min(n, i0 + block_size)
        b_len = i1 - i0

        dh = _POPCOUNT_LUT[
            np.bitwise_xor(dhashes[i0:i1, None, :], dhashes[None, i0:, :])
        ].sum(axis=2)
        ph = _POPCOUNT_LUT[
            np.bitwise_xor(phashes[i0:i1, None, :], phashes[None, i0:, :])
        ].sum(axis=2)
        corr = thumbnails[i0:i1] @ thumbnails[i0:].T

        dh_f = _POPCOUNT_LUT[
            np.bitwise_xor(dhashes[i0:i1, None, :], dhashes_flip[None, i0:, :])
        ].sum(axis=2)
        ph_f = _POPCOUNT_LUT[
            np.bitwise_xor(phashes[i0:i1, None, :], phashes_flip[None, i0:, :])
        ].sum(axis=2)

        # Mask to strictly upper triangle (global j > global i)
        row_idx = np.arange(i0, i1)[:, None]
        col_idx = np.arange(i0, n)[None, :]
        upper = col_idx > row_idx

        is_strict = upper & (dh <= 2) & (ph <= 4) & (corr >= 0.95)
        is_near = upper & (is_strict | ((dh <= 6) & (ph <= 10) & (corr >= 0.90)))
        is_near_hflip = upper & (is_near | ((dh_f <= 6) & (ph_f <= 10)))

        # Record counts and union pairs
        s_rows, s_cols = np.where(is_strict)
        strict_pairs += int(len(s_rows))
        for r_loc, c_loc in zip(s_rows, s_cols):
            gi, gj = int(i0 + r_loc), int(i0 + c_loc)
            uf_strict.union(gi, gj)
            if labels[gi] != labels[gj]:
                cross_class_strict_pairs += 1

        n_rows, n_cols = np.where(is_near)
        near_pairs += int(len(n_rows))
        for r_loc, c_loc in zip(n_rows, n_cols):
            uf_near.union(int(i0 + r_loc), int(i0 + c_loc))

        nh_rows, nh_cols = np.where(is_near_hflip)
        near_hflip_pairs += int(len(nh_rows))
        for r_loc, c_loc in zip(nh_rows, nh_cols):
            gi, gj = int(i0 + r_loc), int(i0 + c_loc)
            uf_near_hflip.union(gi, gj)
            if labels[gi] != labels[gj]:
                cross_class_near_hflip_pairs += 1

        # Explicitly free block temporaries
        del dh, ph, corr, dh_f, ph_f, is_strict, is_near, is_near_hflip

    strict_ids = uf_strict.group_ids()
    near_ids = uf_near.group_ids()
    near_hflip_ids = uf_near_hflip.group_ids()

    # Count multi-image groups vs total unique units
    def _count_multi_groups(gids: np.ndarray) -> int:
        _, counts = np.unique(gids, return_counts=True)
        return int(np.sum(counts > 1))

    return {
        "strict_groups": strict_ids,
        "near_groups": near_ids,
        "near_hflip_groups": near_hflip_ids,
        "exact_md5_pairs": exact_md5_pairs,
        "strict_pairs": strict_pairs,
        "strict_multi_groups": _count_multi_groups(strict_ids),
        "near_pairs": near_pairs,
        "near_multi_groups": _count_multi_groups(near_ids),
        "near_hflip_pairs": near_hflip_pairs,
        "near_hflip_multi_groups": _count_multi_groups(near_hflip_ids),
        "effective_unique_units": int(len(np.unique(near_hflip_ids))),
        "cross_class_strict_pairs": cross_class_strict_pairs,
        "cross_class_near_hflip_pairs": cross_class_near_hflip_pairs,
    }


def create_inner_val_split(
    y_train: np.ndarray,
    groups_train: np.ndarray,
    n_splits: int = 7,
    seed: int = DEFAULT_SEED,
) -> Tuple[np.ndarray, np.ndarray]:
    """Carve a ~15% group-disjoint inner validation split strictly from ``X_train``.

    Uses ``StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=seed)`` fold 0
    when sufficient distinct groups exist per class, with a graceful fallback to fewer
    splits or ``StratifiedKFold`` for tiny smoke-test datasets.
    """
    n_samples = len(y_train)
    unique_groups = np.unique(groups_train)
    _, class_counts = np.unique(y_train, return_counts=True)
    min_class_count = int(class_counts.min()) if len(class_counts) > 0 else 0

    # Try StratifiedGroupKFold with descending n_splits
    max_group_splits = min(n_splits, len(unique_groups), min_class_count)
    for k in range(max_group_splits, 1, -1):
        try:
            sgkf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
            for tr_idx, val_idx in sgkf.split(np.zeros(n_samples), y_train, groups_train):
                if (
                    len(tr_idx) > 0
                    and len(val_idx) > 0
                    and len(np.unique(y_train[tr_idx])) >= 2
                    and len(np.unique(y_train[val_idx])) >= 2
                ):
                    return np.asarray(tr_idx, dtype=np.int64), np.asarray(val_idx, dtype=np.int64)
        except ValueError:
            continue

    # Fallback: StratifiedKFold (for tiny synthetic datasets with very few groups)
    fallback_k = max(2, min(n_splits, min_class_count))
    logger.warning(
        "Insufficient distinct groups for StratifiedGroupKFold inner val; "
        "falling back to StratifiedKFold(n_splits=%d).",
        fallback_k,
    )
    skf = StratifiedKFold(n_splits=fallback_k, shuffle=True, random_state=seed)
    tr_idx, val_idx = next(skf.split(np.zeros(n_samples), y_train))
    return np.asarray(tr_idx, dtype=np.int64), np.asarray(val_idx, dtype=np.int64)


def _split_indices_protocol_b(
    y: np.ndarray,
    groups: np.ndarray,
    n_splits: int = 5,
    seed: int = DEFAULT_SEED,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute Protocol B group-disjoint train/test indices via ``StratifiedGroupKFold`` fold 0."""
    n_samples = len(y)
    unique_groups = np.unique(groups)
    _, class_counts = np.unique(y, return_counts=True)
    min_class_count = int(class_counts.min()) if len(class_counts) > 0 else 0

    max_k = min(n_splits, len(unique_groups), min_class_count)
    for k in range(max_k, 1, -1):
        try:
            sgkf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
            for tr_idx, te_idx in sgkf.split(np.zeros(n_samples), y, groups):
                if (
                    len(tr_idx) > 0
                    and len(te_idx) > 0
                    and len(np.unique(y[tr_idx])) >= 2
                    and len(np.unique(y[te_idx])) >= 2
                ):
                    return np.asarray(tr_idx, dtype=np.int64), np.asarray(te_idx, dtype=np.int64)
        except ValueError:
            continue

    logger.warning(
        "Insufficient distinct groups for Protocol B StratifiedGroupKFold; "
        "falling back to StratifiedKFold."
    )
    skf = StratifiedKFold(n_splits=max(2, min(n_splits, min_class_count)), shuffle=True, random_state=seed)
    tr_idx, te_idx = next(skf.split(np.zeros(n_samples), y))
    return np.asarray(tr_idx, dtype=np.int64), np.asarray(te_idx, dtype=np.int64)


def load_dataset(
    data_dir: Optional[Union[str, Path]] = None,
    image_size: Tuple[int, int] = IMAGE_SIZE,
    test_size: float = TEST_SIZE,
    seed: int = DEFAULT_SEED,
    protocol: str = "a",
    inner_val_splits: int = 7,
    max_samples_per_class: Optional[int] = None,
    num_workers: Optional[int] = None,
    kaggle_input_root: Path = KAGGLE_INPUT_ROOT,
    local_data_dir: Path = DEFAULT_LOCAL_DATA_DIR,
    local_zip_path: Path = DEFAULT_LOCAL_ZIP_PATH,
) -> DatasetSplit:
    """Discover, audit, aspect-preserve load, duplicate-cluster, and split BR35H MRI data.

    Args:
        data_dir: Optional explicit dataset path (directory or ``.zip``).
        image_size: Target ``(height, width)`` tuple (default ``(224, 224)``).
        test_size: Test fraction for Protocol A (default ``0.20``).
        seed: Global random seed (default ``42``).
        protocol: ``"a"`` (locked stratified 80/20 + contamination masks) or
            ``"b"`` (group-disjoint ``StratifiedGroupKFold(5)`` fold 0 on ``near_hflip``).
        inner_val_splits: Number of folds for inner validation split from ``X_train`` (default ``7``).
        max_samples_per_class: Optional cap per class (e.g., for fast smoke tests).
        num_workers: Thread pool worker count for parallel decoding.
        kaggle_input_root: Kaggle input mount path (overrideable in tests).
        local_data_dir: Default local dataset directory (overrideable in tests).
        local_zip_path: Default local dataset archive path (overrideable in tests).

    Returns:
        ``DatasetSplit`` containing raw ``[0, 255]`` float32 tensors, group IDs,
        inner validation indices, contamination masks, metadata DataFrames, and audit.
    """
    protocol = protocol.lower().strip()
    if protocol not in {"a", "b"}:
        raise ValueError(f"Unsupported protocol '{protocol}'. Expected 'a' or 'b'.")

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
        protocol=protocol,
        max_samples_per_class=max_samples_per_class,
    )

    # Collect deterministic sorted file tasks per class
    tasks: List[Tuple[Path, int, Tuple[int, int]]] = []
    class_file_lists: Dict[str, List[Path]] = {}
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
        if max_samples_per_class is not None:
            # Cap candidate pool slightly above target only if corrupt files exist;
            # keep simple deterministic slice for speed when clean
            selected = image_files[:max_samples_per_class]
        else:
            selected = image_files
        class_file_lists[class_key] = selected
        for img_path in selected:
            tasks.append((img_path, label, image_size))

    # Parallel decode preserving deterministic task order
    workers = num_workers if num_workers is not None else min(8, (os.cpu_count() or 2) + 2)
    with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        decoded_results = list(executor.map(_decode_and_extract_single, tasks))

    tensors: List[np.ndarray] = []
    labels_list: List[int] = []
    file_paths: List[str] = []
    md5_list: List[str] = []
    dhash_list: List[np.ndarray] = []
    phash_list: List[np.ndarray] = []
    dhash_flip_list: List[np.ndarray] = []
    phash_flip_list: List[np.ndarray] = []
    thumb_list: List[np.ndarray] = []
    meta_rows: List[Dict[str, Any]] = []
    heights: List[int] = []
    widths: List[int] = []
    loaded_per_label: Dict[int, int] = {0: 0, 1: 0}

    for (img_path, label, _), res in zip(tasks, decoded_results):
        if res is None:
            audit.corrupt_or_unreadable += 1
            audit.corrupt_files.append(str(img_path))
            logger.warning("Skipping corrupt or unreadable image: %s", img_path)
            continue

        tensors.append(res["tensor"])
        labels_list.append(res["label"])
        file_paths.append(res["path"])
        md5_list.append(res["md5"])
        dhash_list.append(res["dhash"])
        phash_list.append(res["phash"])
        dhash_flip_list.append(res["dhash_flip"])
        phash_flip_list.append(res["phash_flip"])
        thumb_list.append(res["thumb"])
        heights.append(res["orig_h"])
        widths.append(res["orig_w"])
        orig_c = res["orig_channels"]
        audit.channel_counts[orig_c] = audit.channel_counts.get(orig_c, 0) + 1
        loaded_per_label[res["label"]] = loaded_per_label.get(res["label"], 0) + 1
        meta_rows.append(
            {
                "filename": res["filename"],
                "filepath": res["path"],
                "label": res["label"],
                "orig_h": res["orig_h"],
                "orig_w": res["orig_w"],
                "orig_channels": orig_c,
                "aspect_ratio": res["aspect_ratio"],
                "area": res["area"],
                "file_size": res["file_size"],
                "mean_intensity": res["mean_intensity"],
                "std_intensity": res["std_intensity"],
                "md5": res["md5"],
            }
        )

    for class_key, label in CLASS_DIR_MAP.items():
        audit.class_counts_loaded[class_key] = loaded_per_label.get(label, 0)

    audit.total_loaded = len(tensors)
    if heights and widths:
        audit.min_height = min(heights)
        audit.max_height = max(heights)
        audit.min_width = min(widths)
        audit.max_width = max(widths)

    for class_key in CLASS_DIR_MAP:
        if audit.class_counts_loaded.get(class_key, 0) < 2:
            raise ValueError(
                f"Insufficient valid images in class '{class_key}' "
                f"(loaded={audit.class_counts_loaded.get(class_key, 0)}; need at least 2)."
            )

    X = np.stack(tensors, axis=0).astype(np.float32, copy=False)
    y = np.asarray(labels_list, dtype=np.int32)
    dhashes = np.stack(dhash_list, axis=0)
    phashes = np.stack(phash_list, axis=0)
    dhashes_flip = np.stack(dhash_flip_list, axis=0)
    phashes_flip = np.stack(phash_flip_list, axis=0)
    thumbnails = np.stack(thumb_list, axis=0).astype(np.float32, copy=False)

    del tensors, labels_list, dhash_list, phash_list, dhash_flip_list, phash_flip_list, thumb_list
    gc.collect()

    # Duplicate / near-duplicate clustering
    dup_info = compute_duplicate_groups(
        md5_list=md5_list,
        dhashes=dhashes,
        phashes=phashes,
        dhashes_flip=dhashes_flip,
        phashes_flip=phashes_flip,
        thumbnails=thumbnails,
        labels=y,
    )
    strict_groups = dup_info["strict_groups"]
    near_groups = dup_info["near_groups"]
    near_hflip_groups = dup_info["near_hflip_groups"]

    audit.exact_md5_pairs = dup_info["exact_md5_pairs"]
    audit.strict_pairs = dup_info["strict_pairs"]
    audit.strict_groups = dup_info["strict_multi_groups"]
    audit.near_pairs = dup_info["near_pairs"]
    audit.near_groups = dup_info["near_multi_groups"]
    audit.near_hflip_pairs = dup_info["near_hflip_pairs"]
    audit.near_hflip_groups = dup_info["near_hflip_multi_groups"]
    audit.effective_unique_units = dup_info["effective_unique_units"]
    audit.cross_class_strict_pairs = dup_info["cross_class_strict_pairs"]
    audit.cross_class_near_hflip_pairs = dup_info["cross_class_near_hflip_pairs"]

    meta_df = pd.DataFrame(meta_rows)
    meta_df["strict_group"] = strict_groups
    meta_df["near_group"] = near_groups
    meta_df["near_hflip_group"] = near_hflip_groups

    # Split according to protocol
    all_indices = np.arange(len(y), dtype=np.int64)
    if protocol == "a":
        train_idx, test_idx = train_test_split(
            all_indices,
            test_size=test_size,
            random_state=seed,
            stratify=y,
        )
    else:
        train_idx, test_idx = _split_indices_protocol_b(
            y=y,
            groups=near_hflip_groups,
            n_splits=5,
            seed=seed,
        )

    X_train = X[train_idx]
    X_test = X[test_idx]
    y_train = y[train_idx]
    y_test = y[test_idx]
    paths_train = [file_paths[i] for i in train_idx]
    paths_test = [file_paths[i] for i in test_idx]
    groups_train = near_hflip_groups[train_idx]
    groups_test = near_hflip_groups[test_idx]
    strict_groups_train = strict_groups[train_idx]
    strict_groups_test = strict_groups[test_idx]
    metadata_train = meta_df.iloc[train_idx].reset_index(drop=True)
    metadata_test = meta_df.iloc[test_idx].reset_index(drop=True)
    thumbnails_train = thumbnails[train_idx]
    thumbnails_test = thumbnails[test_idx]

    del X, y, thumbnails, dhashes, phashes, dhashes_flip, phashes_flip
    gc.collect()

    # Compute test contamination masks & overlap audit
    train_strict_set = set(strict_groups_train.tolist())
    train_nearflip_set = set(groups_train.tolist())

    test_clean_strict = np.array(
        [g not in train_strict_set for g in strict_groups_test], dtype=bool
    )
    test_clean_nearflip = np.array(
        [g not in train_nearflip_set for g in groups_test], dtype=bool
    )
    test_contaminated = ~test_clean_nearflip

    overlap_groups = train_nearflip_set.intersection(set(groups_test.tolist()))
    audit.train_test_group_overlap = int(len(overlap_groups))
    audit.test_clean_strict_count = int(test_clean_strict.sum())
    audit.test_clean_nearflip_count = int(test_clean_nearflip.sum())
    audit.test_contaminated_count = int(test_contaminated.sum())

    # Cross-split group pair counts (approximate via group membership)
    train_strict_counts = pd.Series(strict_groups_train).value_counts().to_dict()
    test_strict_counts = pd.Series(strict_groups_test).value_counts().to_dict()
    audit.cross_split_strict_pairs = int(
        sum(
            train_strict_counts[g] * test_strict_counts[g]
            for g in set(train_strict_counts).intersection(test_strict_counts)
        )
    )
    train_nh_counts = pd.Series(groups_train).value_counts().to_dict()
    test_nh_counts = pd.Series(groups_test).value_counts().to_dict()
    audit.cross_split_near_hflip_pairs = int(
        sum(
            train_nh_counts[g] * test_nh_counts[g]
            for g in set(train_nh_counts).intersection(test_nh_counts)
        )
    )

    # Zero-leakage inner validation carved from X_train ONLY
    inner_train_idx, inner_val_idx = create_inner_val_split(
        y_train=y_train,
        groups_train=groups_train,
        n_splits=inner_val_splits,
        seed=seed,
    )

    audit.train_samples = int(len(y_train))
    audit.test_samples = int(len(y_test))
    audit.inner_train_samples = int(len(inner_train_idx))
    audit.inner_val_samples = int(len(inner_val_idx))

    logger.info(
        "Dataset loaded [protocol=%s]: total=%d (unique_units=%d), train=%d (inner_tr=%d, "
        "inner_val=%d), test=%d | clean_strict=%d, clean_nearflip=%d, contaminated=%d, "
        "group_overlap=%d",
        protocol.upper(),
        audit.total_loaded,
        audit.effective_unique_units,
        audit.train_samples,
        audit.inner_train_samples,
        audit.inner_val_samples,
        audit.test_samples,
        audit.test_clean_strict_count,
        audit.test_clean_nearflip_count,
        audit.test_contaminated_count,
        audit.train_test_group_overlap,
    )

    return DatasetSplit(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        paths_train=paths_train,
        paths_test=paths_test,
        audit=audit,
        protocol=protocol,
        groups_train=groups_train,
        groups_test=groups_test,
        strict_groups_train=strict_groups_train,
        strict_groups_test=strict_groups_test,
        inner_train_idx=inner_train_idx,
        inner_val_idx=inner_val_idx,
        test_clean_strict=test_clean_strict,
        test_clean_nearflip=test_clean_nearflip,
        test_contaminated=test_contaminated,
        metadata_train=metadata_train,
        metadata_test=metadata_test,
        thumbnails_train=thumbnails_train,
        thumbnails_test=thumbnails_test,
    )
