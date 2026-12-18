"""Automated verification and test suite for the Iteration 2 BR35H MRI pipeline.

Covers ALL Iteration 2 leak-free, anti-overfitting guarantees:
    1. Dataset discovery, corrupt-image auditing, aspect-preserving zero-pad-to-square
       224x224 float32 [0, 255] preprocessing, MD5/dHash/pHash/hflip duplicate grouping,
       Protocol A contamination masks, Protocol B zero-overlap StratifiedGroupKFold,
       and zero-leakage inner validation (`src/data.py`).
    2. Static AST checks + runtime TensorFlow/Keras 3 dual-backbone verification:
       Custom CNN, EfficientNetB0 (1280-D), DenseNet121 (1024-D), training-only
       augmentation, partial Phase 2 unfreezing (`block5a_` / `conv5_`) with ALL
       BatchNormalization layers strictly frozen (`src/models.py`).
    3. 2-View TTA feature extraction, 2,304-D dual-backbone fusion, 6 leak-free
       `sklearn.pipeline.Pipeline` hybrid models tuned strictly with Group CV on
       X_train, and shortcut baselines (64x64 thumbnail 1-NN & metadata-only RF)
       (`src/hybrid.py`).
    4. Wilson 95% CIs, Brier Score, 15-bin ECE, exact McNemar's test, paired
       bootstrap delta CIs, Generalization Gap table, and Grad-CAM + CAM-in-brain
       ratio (`src/evaluation.py`, `src/explainability.py`).
    5. CLI argument parsing and full end-to-end offline smoke test
       (`run_all.py --smoke-test --no-pretrained --protocol both`).
    6. Iteration 2 Kaggle notebook (`notebooks/brain_tumor_hybrid_iteration2_kaggle.ipynb`)
       nbformat 4.5, AST parse, Markdown-after-code invariant, and
       `notebooks/kernel-metadata.json` schema validation.

Compatible with both ``pytest`` and ``python -m unittest``.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from typing import Tuple

# Ensure repository root is importable regardless of working directory
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

HAS_NUMPY = importlib.util.find_spec("numpy") is not None
HAS_CV2 = importlib.util.find_spec("cv2") is not None
HAS_SKLEARN = importlib.util.find_spec("sklearn") is not None
HAS_SCIPY = importlib.util.find_spec("scipy") is not None
HAS_MATPLOTLIB = importlib.util.find_spec("matplotlib") is not None
HAS_SEABORN = importlib.util.find_spec("seaborn") is not None
HAS_PANDAS = importlib.util.find_spec("pandas") is not None
HAS_TF = importlib.util.find_spec("tensorflow") is not None
HAS_NBFORMAT = importlib.util.find_spec("nbformat") is not None

HAS_DATA_STACK = HAS_NUMPY and HAS_CV2 and HAS_SKLEARN and HAS_PANDAS
HAS_EVAL_STACK = (
    HAS_NUMPY and HAS_SKLEARN and HAS_SCIPY and HAS_MATPLOTLIB and HAS_SEABORN and HAS_PANDAS
)

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _create_synthetic_mri_dataset(
    root_dir: Path,
    n_unique_per_class: int = 16,
    n_exact_dups_per_class: int = 0,
    n_hflip_dups_per_class: int = 0,
    include_corrupt: bool = False,
    include_non_image: bool = False,
    mixed_channels: bool = True,
    case_variant: bool = False,
    seed: int = 42,
) -> Tuple[Path, Path]:
    """Create a synthetic BR35H-like binary MRI dataset on disk.

    Each unique scan has distinct internal anatomical circles so perceptual hashes
    separate distinct scans while detecting injected exact and horizontal-flip duplicates.
    """
    import cv2
    import numpy as np

    no_name = "No" if case_variant else "no"
    yes_name = "Yes" if case_variant else "yes"
    no_dir = root_dir / no_name
    yes_dir = root_dir / yes_name
    no_dir.mkdir(parents=True, exist_ok=True)
    yes_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)

    for cls_name, cdir, is_tumor in [("no", no_dir, False), ("yes", yes_dir, True)]:
        written = []
        for idx in range(n_unique_per_class):
            h = 128 + (idx % 3) * 32 + (32 if is_tumor else 0)
            w = 160 + ((idx + 1) % 3) * 32
            img = rng.integers(8, 30, size=(h, w), dtype=np.uint8)
            cx = w // 2 + int(rng.integers(-6, 7))
            cy = h // 2 + int(rng.integers(-6, 7))
            rx = max(28, w // 3 + int(rng.integers(-6, 7)))
            ry = max(28, h // 3 + int(rng.integers(-6, 7)))
            cv2.ellipse(img, (cx, cy), (rx, ry), int(rng.integers(-15, 16)), 0, 360, 125, -1)

            # Distinct internal structures per scan so distinct scans stay in separate groups
            for _ in range(4):
                px = cx + int(rng.integers(-rx // 2, rx // 2))
                py = cy + int(rng.integers(-ry // 2, ry // 2))
                rad = int(rng.integers(5, 14))
                val = int(rng.integers(45, 175))
                cv2.circle(img, (px, py), rad, val, -1)

            if is_tumor:
                tx = cx + int(rng.integers(-rx // 3, rx // 3))
                ty = cy + int(rng.integers(-ry // 3, ry // 3))
                cv2.circle(img, (tx, ty), max(9, min(rx, ry) // 3), 245, -1)

            if mixed_channels and idx % 3 == 1:
                out_img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
                ext = ".jpg"
            elif mixed_channels and idx % 3 == 2:
                out_img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGRA)
                ext = ".png"
            else:
                out_img = img
                ext = ".png"

            out_path = cdir / f"{cls_name}_{idx:03d}{ext}"
            if not cv2.imwrite(str(out_path), out_img):
                raise RuntimeError(f"Failed to write synthetic MRI image: {out_path}")
            written.append((out_path, out_img))

        for d_idx in range(min(n_exact_dups_per_class, len(written))):
            src_path, _ = written[d_idx]
            dst_path = cdir / f"{cls_name}_exactdup_{d_idx:02d}{src_path.suffix}"
            dst_path.write_bytes(src_path.read_bytes())

        for f_idx in range(min(n_hflip_dups_per_class, len(written))):
            src_idx = (n_exact_dups_per_class + f_idx) % len(written)
            src_path, src_img = written[src_idx]
            flipped = cv2.flip(src_img, 1)
            dst_path = cdir / f"{cls_name}_hflipdup_{f_idx:02d}.png"
            if not cv2.imwrite(str(dst_path), flipped):
                raise RuntimeError(f"Failed to write hflip duplicate: {dst_path}")

    if include_corrupt:
        (no_dir / "corrupt_garbage.jpg").write_bytes(b"NOT_A_VALID_JPEG_HEADER_12345")
        (yes_dir / "corrupt_empty.png").write_bytes(b"")

    if include_non_image:
        (no_dir / "notes.txt").write_text("metadata file to ignore", encoding="utf-8")
        (yes_dir / "README.md").write_text("# ignore me", encoding="utf-8")

    return no_dir, yes_dir


# =============================================================================
# 1. Dataset Discovery, Aspect-Preserving Pad, Duplicate Audit & Dual Protocols
# =============================================================================
@unittest.skipUnless(HAS_DATA_STACK, "Requires numpy, opencv-python, pandas, and scikit-learn")
class TestIteration2DataPipeline(unittest.TestCase):
    """Verify Iteration 2 data preprocessing, duplicate grouping, and dual protocols."""

    def test_discover_directory_priority_and_zip_slip_guard(self) -> None:
        from src.data import discover_dataset_dir

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            nested = tmp_path / "wrapper" / "br35h"
            _create_synthetic_mri_dataset(nested, n_unique_per_class=2, case_variant=True)
            self.assertEqual(discover_dataset_dir(data_dir=tmp_path).resolve(), nested.resolve())

            # Zip Slip traversal must be rejected
            bad_zip = tmp_path / "malicious.zip"
            with zipfile.ZipFile(bad_zip, "w") as zf:
                zf.writestr("../evil.txt", "escape attempt")
            with self.assertRaises(ValueError):
                discover_dataset_dir(data_dir=bad_zip)

    def test_aspect_preserving_zero_pad_to_square_preserves_geometry(self) -> None:
        import numpy as np

        from src.data import pad_to_square_and_resize

        # Tall rectangular image (100x200) filled with constant 200 -> horizontal zero borders
        rect = np.full((100, 200, 3), 200, dtype=np.uint8)
        out = pad_to_square_and_resize(rect, image_size=(224, 224))

        self.assertEqual(out.shape, (224, 224, 3))
        self.assertEqual(out.dtype, np.float32)
        self.assertGreater(float(out.max()), 1.0)
        self.assertLessEqual(float(out.max()), 255.0)
        self.assertGreaterEqual(float(out.min()), 0.0)

        # Top and bottom ~25% must be zero-padded borders; center band must be ~200
        self.assertAlmostEqual(float(out[:45, :, :].max()), 0.0, places=3)
        self.assertAlmostEqual(float(out[-45:, :, :].max()), 0.0, places=3)
        self.assertAlmostEqual(float(out[112, 112, 0]), 200.0, delta=2.0)

    def test_duplicate_grouping_detects_exact_and_hflip_duplicates(self) -> None:
        import numpy as np

        from src.data import load_dataset

        with tempfile.TemporaryDirectory() as tmp:
            ds_dir = Path(tmp) / "br35h_dups"
            _create_synthetic_mri_dataset(
                ds_dir,
                n_unique_per_class=16,
                n_exact_dups_per_class=2,
                n_hflip_dups_per_class=2,
                include_corrupt=True,
                include_non_image=True,
                mixed_channels=True,
            )

            split_a = load_dataset(data_dir=ds_dir, protocol="a", seed=42)

            # Corrupt & non-image audit
            self.assertEqual(split_a.audit.corrupt_or_unreadable, 2)
            self.assertEqual(split_a.audit.skipped_non_image, 2)
            self.assertEqual(split_a.audit.total_loaded, 40)

            # Exact MD5 + H-flip near-duplicate detection
            self.assertGreaterEqual(split_a.audit.exact_md5_pairs, 4)
            self.assertGreaterEqual(split_a.audit.near_hflip_pairs, 8)
            self.assertLess(split_a.audit.effective_unique_units, split_a.audit.total_loaded)

            # Exact tensor shapes and raw [0, 255] float32 range
            self.assertEqual(split_a.X_train.shape[1:], (224, 224, 3))
            self.assertEqual(split_a.X_test.shape[1:], (224, 224, 3))
            self.assertEqual(split_a.X_train.dtype, np.float32)
            self.assertEqual(split_a.X_test.dtype, np.float32)
            self.assertGreater(float(split_a.X_train.max()), 1.0)
            self.assertLessEqual(float(split_a.X_train.max()), 255.0)

            # Protocol A contamination masks must partition test set cleanly
            n_test = len(split_a.y_test)
            self.assertEqual(len(split_a.test_clean_strict), n_test)
            self.assertEqual(len(split_a.test_clean_nearflip), n_test)
            self.assertEqual(len(split_a.test_contaminated), n_test)
            np.testing.assert_array_equal(
                split_a.test_clean_nearflip, ~split_a.test_contaminated
            )

            # Metadata & 64x64 thumbnails available for shortcut baselines
            self.assertIsNotNone(split_a.metadata_train)
            self.assertIsNotNone(split_a.metadata_test)
            self.assertEqual(len(split_a.metadata_train), len(split_a.y_train))
            self.assertEqual(split_a.thumbnails_train.shape, (len(split_a.y_train), 4096))
            self.assertEqual(split_a.thumbnails_test.shape, (n_test, 4096))

    def test_protocol_b_zero_group_overlap_and_zero_leakage_inner_val(self) -> None:
        from src.data import load_dataset

        with tempfile.TemporaryDirectory() as tmp:
            ds_dir = Path(tmp) / "br35h_proto_b"
            _create_synthetic_mri_dataset(
                ds_dir,
                n_unique_per_class=20,
                n_exact_dups_per_class=2,
                n_hflip_dups_per_class=2,
                mixed_channels=False,
            )

            split_b = load_dataset(data_dir=ds_dir, protocol="b", seed=42)

            # CRITICAL: Protocol B must have EXACT ZERO group overlap between train & test
            train_groups = set(split_b.groups_train.tolist())
            test_groups = set(split_b.groups_test.tolist())
            self.assertEqual(len(train_groups & test_groups), 0)
            self.assertEqual(split_b.audit.train_test_group_overlap, 0)

            # Zero filepath overlap between train and test
            self.assertEqual(len(set(split_b.paths_train) & set(split_b.paths_test)), 0)

            # CRITICAL: Inner validation carved strictly from X_train (zero overlap with test or inner_train)
            inner_tr_set = set(split_b.inner_train_idx.tolist())
            inner_val_set = set(split_b.inner_val_idx.tolist())
            self.assertEqual(len(inner_tr_set & inner_val_set), 0)
            self.assertEqual(len(inner_tr_set) + len(inner_val_set), len(split_b.y_train))
            self.assertGreater(len(inner_val_set), 0)
            self.assertEqual(split_b.X_inner_train.shape[0], len(inner_tr_set))
            self.assertEqual(split_b.X_inner_val.shape[0], len(inner_val_set))

            inner_val_paths = {split_b.paths_train[i] for i in split_b.inner_val_idx}
            self.assertEqual(len(inner_val_paths & set(split_b.paths_test)), 0)


# =============================================================================
# 2. Static AST + Runtime TensorFlow/Keras 3 Dual-Backbone Verification
# =============================================================================
class TestModelsStaticAST(unittest.TestCase):
    """Static AST checks on src/models.py (always run, even without TensorFlow)."""

    def test_models_module_defines_iteration2_constructs(self) -> None:
        models_path = REPO_ROOT / "src" / "models.py"
        self.assertTrue(models_path.is_file(), "src/models.py is missing")
        source = models_path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(models_path))

        defined_funcs = {
            node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)
        }
        for expected in (
            "build_augmentation_block",
            "build_custom_cnn",
            "train_custom_cnn",
            "build_efficientnet_b0",
            "build_densenet121",
            "unfreeze_backbone_except_bn",
            "train_efficientnet_two_phase",
            "train_densenet_two_phase",
        ):
            self.assertIn(expected, defined_funcs)

        for token in (
            "RandomFlip",
            "RandomRotation",
            "RandomZoom",
            "RandomContrast",
            "EfficientNetB0",
            "DenseNet121",
            "Normalization",
            "BinaryCrossentropy",
            "label_smoothing",
            "AdamW",
            "deep_features",
            "layer.trainable = False",
            'dtype="float32"',
        ):
            self.assertIn(token, source, f"Expected token '{token}' in src/models.py")


@unittest.skipUnless(HAS_TF and HAS_NUMPY, "Requires TensorFlow and NumPy")
class TestDualBackbonesRuntimeTF(unittest.TestCase):
    """Runtime Keras 3 dual-backbone, BN-freeze, and 2-View TTA verification."""

    def test_efficientnet_and_densenet_partial_unfreeze_bn_frozen_and_2304d_tta(self) -> None:
        import numpy as np
        from tensorflow import keras
        from tensorflow.keras import layers

        from src.hybrid import extract_dual_backbone_features
        from src.models import (
            build_custom_cnn,
            build_densenet121,
            build_efficientnet_b0,
            unfreeze_backbone_except_bn,
        )

        keras.backend.clear_session()

        # 1. Custom CNN
        cnn = build_custom_cnn(input_shape=(224, 224, 3))
        self.assertEqual(tuple(cnn.output_shape), (None, 1))

        # 2. EfficientNetB0 (1280-D) + partial Phase 2 unfreeze from 'block5a_'
        eff_model, eff_base = build_efficientnet_b0(
            input_shape=(224, 224, 3), weights=None, feature_layer_name="deep_features"
        )
        self.assertFalse(eff_base.trainable)
        self.assertEqual(tuple(eff_model.get_layer("deep_features").output.shape), (None, 1280))

        eff_trainable, eff_frozen_bn = unfreeze_backbone_except_bn(eff_base, unfreeze_from="block5a_")
        self.assertGreater(eff_trainable, 0)
        self.assertGreater(eff_frozen_bn, 0)
        eff_bns = [l for l in eff_base.layers if isinstance(l, layers.BatchNormalization)]
        self.assertEqual(len(eff_bns), eff_frozen_bn)
        self.assertTrue(all(not bn.trainable for bn in eff_bns))
        # Early layers before block5a_ must remain frozen
        stem_conv = next(l for l in eff_base.layers if l.name.startswith("stem_conv"))
        self.assertFalse(stem_conv.trainable)
        top_conv = next(l for l in reversed(eff_base.layers) if isinstance(l, layers.Conv2D))
        self.assertTrue(top_conv.trainable)

        # 3. DenseNet121 (1024-D) + partial Phase 2 unfreeze from 'conv5_'
        dense_model, dense_base = build_densenet121(
            input_shape=(224, 224, 3), weights=None, feature_layer_name="deep_features"
        )
        self.assertFalse(dense_base.trainable)
        self.assertEqual(tuple(dense_model.get_layer("deep_features").output.shape), (None, 1024))

        dense_trainable, dense_frozen_bn = unfreeze_backbone_except_bn(
            dense_base, unfreeze_from="conv5_"
        )
        self.assertGreater(dense_trainable, 0)
        self.assertGreater(dense_frozen_bn, 0)
        dense_bns = [l for l in dense_base.layers if isinstance(l, layers.BatchNormalization)]
        self.assertEqual(len(dense_bns), dense_frozen_bn)
        self.assertTrue(all(not bn.trainable for bn in dense_bns))
        early_dense_conv = next(l for l in dense_base.layers if isinstance(l, layers.Conv2D))
        self.assertFalse(early_dense_conv.trainable)
        late_dense_conv = next(
            l for l in reversed(dense_base.layers) if isinstance(l, layers.Conv2D)
        )
        self.assertTrue(late_dense_conv.trainable)

        # 4. 2-View TTA dual-backbone extraction -> exact (N, 2304) float32 fused embeddings
        rng = np.random.default_rng(7)
        X_tr = rng.uniform(0.0, 255.0, size=(4, 224, 224, 3)).astype(np.float32)
        X_te = rng.uniform(0.0, 255.0, size=(2, 224, 224, 3)).astype(np.float32)

        _, _, eff_tr, eff_te, dense_tr, dense_te, fused_tr, fused_te, _ = (
            extract_dual_backbone_features(
                eff_model, dense_model, X_tr, X_te, batch_size=2, use_tta=True
            )
        )
        self.assertEqual(eff_tr.shape, (4, 1280))
        self.assertEqual(eff_te.shape, (2, 1280))
        self.assertEqual(dense_tr.shape, (4, 1024))
        self.assertEqual(dense_te.shape, (2, 1024))
        self.assertEqual(fused_tr.shape, (4, 2304))
        self.assertEqual(fused_te.shape, (2, 2304))
        self.assertEqual(fused_tr.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(fused_tr)))
        self.assertTrue(np.all(np.isfinite(fused_te)))

        keras.backend.clear_session()


# =============================================================================
# 3. 6 Leak-Free Hybrid Pipelines, Shortcut Baselines, Calibration & Grad-CAM
# =============================================================================
@unittest.skipUnless(HAS_EVAL_STACK, "Requires numpy, sklearn, scipy, matplotlib, seaborn, pandas")
class TestHybridCalibrationStatsAndGradCAM(unittest.TestCase):
    """Verify hybrid pipelines, shortcut baselines, Brier/ECE, McNemar, and Grad-CAM."""

    def test_six_hybrid_pipelines_and_shortcut_baselines(self) -> None:
        import numpy as np
        import pandas as pd
        from sklearn.pipeline import Pipeline

        from src.hybrid import (
            CalibratedSoftVotingEnsemble,
            _fit_calibrated_soft_voting_ensemble,
            _fit_grid_logreg_pipeline,
            _fit_grid_rf_pipeline,
            _fit_grid_svm_pipeline,
            build_group_cv_splits,
            run_metadata_rf_baseline,
            run_thumbnail_1nn_baseline,
        )

        rng = np.random.default_rng(42)
        n_tr, n_te = 40, 12
        y_tr = np.array([0] * 20 + [1] * 20, dtype=np.int32)
        y_te = np.array([0] * 6 + [1] * 6, dtype=np.int32)
        groups_tr = np.arange(n_tr, dtype=np.int32)

        eff_tr = np.vstack([rng.normal(-1.0, 0.5, (20, 64)), rng.normal(1.0, 0.5, (20, 64))]).astype(np.float32)
        eff_te = np.vstack([rng.normal(-1.0, 0.5, (6, 64)), rng.normal(1.0, 0.5, (6, 64))]).astype(np.float32)
        dense_tr = np.vstack([rng.normal(-0.8, 0.5, (20, 48)), rng.normal(0.8, 0.5, (20, 48))]).astype(np.float32)
        dense_te = np.vstack([rng.normal(-0.8, 0.5, (6, 48)), rng.normal(0.8, 0.5, (6, 48))]).astype(np.float32)
        fused_tr = np.concatenate([eff_tr, dense_tr], axis=1)
        fused_te = np.concatenate([eff_te, dense_te], axis=1)

        cv_splits = build_group_cv_splits(y_tr, groups_train=groups_tr, n_splits=5, seed=42)
        self.assertEqual(len(cv_splits), 5)

        eff_svm = _fit_grid_svm_pipeline("EffSVM", eff_tr, y_tr, eff_te, cv_splits, smoke_test=True)
        dense_svm = _fit_grid_svm_pipeline("DenseSVM", dense_tr, y_tr, dense_te, cv_splits, smoke_test=True)
        fused_lr = _fit_grid_logreg_pipeline("FusedLR", fused_tr, y_tr, fused_te, cv_splits, smoke_test=True)
        fused_rf = _fit_grid_rf_pipeline("FusedRF", fused_tr, y_tr, fused_te, cv_splits, n_estimators=20, n_jobs=1, smoke_test=True)
        fused_svm = _fit_grid_svm_pipeline("FusedSVM", fused_tr, y_tr, fused_te, cv_splits, smoke_test=True)
        ensemble = _fit_calibrated_soft_voting_ensemble(
            fused_svm, fused_lr, fused_rf, fused_tr, y_tr, fused_te, cv_splits
        )

        for hm in (eff_svm, dense_svm, fused_lr, fused_rf, fused_svm):
            self.assertIsInstance(hm.classifier, Pipeline)
        self.assertIsInstance(ensemble.classifier, CalibratedSoftVotingEnsemble)

        for hm in (eff_svm, dense_svm, fused_lr, fused_rf, fused_svm, ensemble):
            self.assertEqual(hm.y_prob.shape, (n_te,))
            self.assertTrue(np.all(np.isfinite(hm.y_prob)))
            self.assertTrue(np.all((hm.y_prob >= 0.0) & (hm.y_prob <= 1.0)))
            self.assertIsNotNone(hm.oof_accuracy)
            self.assertTrue(np.isfinite(hm.oof_accuracy))

        # Shortcut baselines
        thumb_tr = np.vstack([rng.normal(-1.0, 0.3, (20, 64)), rng.normal(1.0, 0.3, (20, 64))]).astype(np.float32)
        thumb_te = np.vstack([rng.normal(-1.0, 0.3, (6, 64)), rng.normal(1.0, 0.3, (6, 64))]).astype(np.float32)
        thumb_res = run_thumbnail_1nn_baseline(thumb_tr, y_tr, thumb_te, cv_splits=cv_splits)
        self.assertEqual(thumb_res.y_pred.shape, (n_te,))
        self.assertTrue(np.all(np.isfinite(thumb_res.y_prob)))

        meta_tr = pd.DataFrame({
            "orig_h": rng.integers(180, 360, size=n_tr),
            "orig_w": rng.integers(180, 360, size=n_tr),
            "aspect_ratio": rng.uniform(0.8, 1.2, size=n_tr),
            "area": rng.integers(32400, 129600, size=n_tr),
            "file_size": rng.integers(8000, 35000, size=n_tr),
            "mean_intensity": rng.uniform(40.0, 120.0, size=n_tr),
        })
        meta_te = meta_tr.iloc[:n_te].copy()
        meta_res = run_metadata_rf_baseline(
            meta_tr, y_tr, meta_te, cv_splits=cv_splits, n_estimators=20
        )
        self.assertEqual(meta_res.y_pred.shape, (n_te,))
        self.assertTrue(np.all(np.isfinite(meta_res.y_prob)))

    def test_brier_ece_wilson_mcnemar_and_paired_bootstrap(self) -> None:
        import numpy as np
        from sklearn.metrics import accuracy_score

        from src.evaluation import (
            compute_brier_score,
            compute_ece,
            compute_wilson_ci,
            exact_mcnemar_test,
            paired_bootstrap_delta_ci,
        )

        y_true = np.array([0] * 15 + [1] * 15, dtype=np.int32)
        y_prob_a = np.concatenate([np.full(15, 0.15), np.full(15, 0.85)])
        y_pred_a = (y_prob_a >= 0.5).astype(np.int32)
        y_pred_b = y_pred_a.copy()
        y_pred_b[0] = 1
        y_pred_b[1] = 1

        lo, hi = compute_wilson_ci(27, 30)
        self.assertTrue(0.0 <= lo <= 0.9 <= hi <= 1.0)

        brier = compute_brier_score(y_true, y_prob_a)
        ece, ece_bins = compute_ece(y_true, y_prob_a, n_bins=15)
        self.assertTrue(np.isfinite(brier) and 0.0 <= brier <= 1.0)
        self.assertTrue(np.isfinite(ece) and 0.0 <= ece <= 1.0)
        self.assertIn("edges", ece_bins)

        mcn = exact_mcnemar_test(y_true, y_pred_a, y_pred_b)
        self.assertIn("p_value", mcn)
        self.assertTrue(0.0 <= mcn["p_value"] <= 1.0)

        delta = paired_bootstrap_delta_ci(
            y_true, y_pred_a, y_pred_b, accuracy_score, n_bootstrap=100, seed=42
        )
        self.assertTrue(np.isfinite(delta["delta_b_minus_a"]))
        self.assertLessEqual(delta["ci_low"], delta["ci_high"])

    @unittest.skipUnless(HAS_TF and HAS_CV2, "Requires TensorFlow and OpenCV for Grad-CAM")
    def test_gradcam_and_cam_in_brain_ratio(self) -> None:
        import cv2
        import numpy as np
        from tensorflow import keras

        from src.explainability import (
            compute_brain_mask,
            compute_cam_in_brain_ratio,
            compute_gradcam,
        )
        from src.models import build_densenet121, build_efficientnet_b0

        keras.backend.clear_session()
        eff_model, _ = build_efficientnet_b0(weights=None)
        dense_model, _ = build_densenet121(weights=None)

        # Synthetic MRI with clear brain ellipse on dark background
        img = np.zeros((224, 224, 3), dtype=np.float32)
        cv2.ellipse(img, (112, 112), (70, 80), 0, 0, 360, (140, 140, 140), -1)
        cv2.circle(img, (125, 100), 18, (245, 245, 245), -1)

        mask = compute_brain_mask(img)
        self.assertEqual(mask.shape, (224, 224))
        self.assertGreater(int(mask.sum()), 1000)

        for model in (eff_model, dense_model):
            heatmap = compute_gradcam(model, img)
            self.assertEqual(heatmap.shape, (224, 224))
            self.assertTrue(np.all(np.isfinite(heatmap)))
            self.assertGreaterEqual(float(heatmap.min()), 0.0)
            self.assertLessEqual(float(heatmap.max()), 1.0)

            ratio = compute_cam_in_brain_ratio(heatmap, mask)
            self.assertTrue(np.isfinite(ratio))
            self.assertTrue(0.0 <= ratio <= 1.0)

        keras.backend.clear_session()


# =============================================================================
# 4. CLI Parsing & Full End-to-End Offline Smoke Test (run_all.py --protocol both)
# =============================================================================
class TestRunAllIteration2Smoke(unittest.TestCase):
    """Verify run_all.py CLI parsing and full end-to-end --protocol both smoke run."""

    def test_cli_parse_args_and_smoke_config(self) -> None:
        from run_all import build_config_from_args, parse_args

        args = parse_args(
            ["--smoke-test", "--no-pretrained", "--protocol", "both", "--seed", "123", "--save-models"]
        )
        cfg = build_config_from_args(args)
        self.assertTrue(cfg.smoke_test)
        self.assertFalse(cfg.use_pretrained_weights)
        self.assertEqual(cfg.protocol, "both")
        self.assertEqual(cfg.cnn_epochs, 1)
        self.assertEqual(cfg.effnet_phase1_epochs, 1)
        self.assertEqual(cfg.effnet_phase2_epochs, 1)
        self.assertEqual(cfg.densenet_phase1_epochs, 1)
        self.assertEqual(cfg.densenet_phase2_epochs, 1)
        self.assertEqual(cfg.seed, 123)
        self.assertTrue(cfg.save_models)

    @unittest.skipUnless(
        HAS_TF and HAS_DATA_STACK and HAS_EVAL_STACK,
        "Full end-to-end smoke test requires TensorFlow + full ML stack",
    )
    def test_end_to_end_smoke_pipeline_protocol_both(self) -> None:
        import pandas as pd

        from config import PipelineConfig
        from run_all import run_pipeline

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            tmp_path = Path(tmp)
            ds_dir = tmp_path / "synthetic_br35h"
            out_dir = tmp_path / "results_iter2"
            _create_synthetic_mri_dataset(
                ds_dir,
                n_unique_per_class=16,
                n_exact_dups_per_class=2,
                n_hflip_dups_per_class=2,
                include_corrupt=True,
                mixed_channels=True,
            )

            cfg = PipelineConfig(
                data_dir=ds_dir,
                output_dir=out_dir,
                protocol="both",
                seed=42,
                smoke_test=True,
                batch_size=8,
                use_mixed_precision=False,
                cnn_epochs=1,
                effnet_phase1_epochs=1,
                effnet_phase2_epochs=1,
                densenet_phase1_epochs=1,
                densenet_phase2_epochs=1,
                use_pretrained_weights=False,
                rf_n_estimators=20,
                rf_n_jobs=1,
                n_bootstrap=20,
                figure_dpi=100,
                run_gradcam=True,
                save_models=False,
            )

            result = run_pipeline(cfg, verbose=0)

            self.assertIn("a", result["protocols"])
            self.assertIn("b", result["protocols"])
            self.assertTrue(result["combined_csv"].is_file())
            self.assertTrue(result["combined_json"].is_file())

            combined_df = pd.read_csv(result["combined_csv"])
            # 3 DL + 6 Hybrid + 2 Shortcut baselines = 11 models per protocol -> 22 rows total
            self.assertEqual(len(combined_df), 22)

            for proto in ("a", "b"):
                p_res = result["protocols"][proto]
                self.assertEqual(len(p_res["evaluations"]), 11)
                self.assertTrue(p_res["csv_path"].is_file())
                self.assertTrue(p_res["json_path"].is_file())
                self.assertTrue(p_res["predictions_csv"].is_file())

                payload = json.loads(p_res["json_path"].read_text(encoding="utf-8"))
                self.assertEqual(payload["metadata"]["effnet_feature_dim"], 1280)
                self.assertEqual(payload["metadata"]["densenet_feature_dim"], 1024)
                self.assertEqual(payload["metadata"]["fused_feature_dim"], 2304)
                if proto == "b":
                    self.assertEqual(payload["dataset_audit"]["train_test_group_overlap"], 0)
                self.assertIsNotNone(p_res["gradcam_summary"])


# =============================================================================
# 5. Iteration 2 Kaggle Notebook & Kernel Metadata Validation
# =============================================================================
class TestIteration2NotebookAndMetadata(unittest.TestCase):
    """Validate notebooks/brain_tumor_hybrid_iteration2_kaggle.ipynb and kernel-metadata.json."""

    NB_PATH = REPO_ROOT / "notebooks" / "brain_tumor_hybrid_iteration2_kaggle.ipynb"
    META_PATH = REPO_ROOT / "notebooks" / "kernel-metadata.json"

    def test_notebook_valid_nbformat_45(self) -> None:
        self.assertTrue(self.NB_PATH.is_file(), "Iteration 2 Kaggle notebook file missing")
        raw = json.loads(self.NB_PATH.read_text(encoding="utf-8"))
        self.assertEqual(raw.get("nbformat"), 4)
        self.assertGreaterEqual(raw.get("nbformat_minor", 0), 5)
        self.assertIsInstance(raw.get("cells"), list)
        self.assertGreaterEqual(len(raw["cells"]), 18)

        if HAS_NBFORMAT:
            import nbformat

            nb = nbformat.read(str(self.NB_PATH), as_version=4)
            nbformat.validate(nb)

    def test_notebook_code_cells_ast_parse_and_followed_by_markdown(self) -> None:
        raw = json.loads(self.NB_PATH.read_text(encoding="utf-8"))
        cells = raw["cells"]

        code_sources = []
        for idx, cell in enumerate(cells):
            cell_type = cell.get("cell_type")
            src = (
                "".join(cell.get("source", []))
                if isinstance(cell.get("source"), list)
                else str(cell.get("source", ""))
            )
            if cell_type == "code":
                self.assertTrue(src.strip(), f"Code cell {idx} is empty")
                ast.parse(src, filename=f"cell_{idx}.py")
                code_sources.append(src)

                # Every code cell MUST be followed by a Markdown analysis cell
                self.assertLess(
                    idx + 1,
                    len(cells),
                    f"Code cell {idx} is the last cell (not followed by a Markdown analysis cell)",
                )
                next_cell = cells[idx + 1]
                self.assertEqual(
                    next_cell.get("cell_type"),
                    "markdown",
                    f"Code cell {idx} is followed by '{next_cell.get('cell_type')}' instead of 'markdown'",
                )
                next_src = (
                    "".join(next_cell.get("source", []))
                    if isinstance(next_cell.get("source"), list)
                    else str(next_cell.get("source", ""))
                )
                self.assertGreater(
                    len(next_src.strip()), 50, f"Markdown analysis cell {idx + 1} is too short"
                )

        self.assertGreaterEqual(len(code_sources), 8)
        full_code = "\n\n".join(code_sources)
        ast.parse(full_code, filename="full_iter2_notebook.py")

        required_snippets = [
            "ITER2_SMOKE_TEST",
            "results_iter2",
            "StratifiedGroupKFold",
            "EfficientNetB0",
            "DenseNet121",
            "BatchNormalization",
            "CalibratedClassifierCV",
            "Pipeline",
            "brier_score_loss",
            "binomtest",
            "GradientTape",
        ]
        for snippet in required_snippets:
            self.assertIn(snippet, full_code, f"Iteration 2 notebook missing snippet: {snippet}")

    def test_kernel_metadata_json_points_to_iteration2(self) -> None:
        self.assertTrue(self.META_PATH.is_file(), "notebooks/kernel-metadata.json missing")
        meta = json.loads(self.META_PATH.read_text(encoding="utf-8"))

        self.assertEqual(meta.get("id"), "banisher/hybrid-ml-mri-brain-tumor-iteration2")
        self.assertEqual(meta.get("code_file"), "brain_tumor_hybrid_iteration2_kaggle.ipynb")
        self.assertEqual(meta.get("language"), "python")
        self.assertEqual(meta.get("kernel_type"), "notebook")
        self.assertIs(meta.get("enable_gpu"), True)
        self.assertIs(meta.get("enable_internet"), True)
        self.assertIn("ahmedhamada0/brain-tumor-detection", meta.get("dataset_sources", []))
        self.assertTrue((self.META_PATH.parent / meta["code_file"]).is_file())


if __name__ == "__main__":
    unittest.main(verbosity=2)
