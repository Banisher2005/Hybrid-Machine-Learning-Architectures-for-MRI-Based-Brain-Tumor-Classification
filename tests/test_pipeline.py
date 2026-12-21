"""Automated verification and test suite for the BR35H MRI Brain Tumor pipeline
(Iteration 1 Peer-Review Revision).

Covers:
    1. BR35H dataset discovery, corrupt-image auditing, MD5/dHash duplicate &
       leakage audit, raw [0, 255] float32 RGB loading, and strict 70/10/20
       Train/Val/Test split with zero overlap (`src/data.py`).
    2. External SARTAJ loader + cross-dataset MD5/dHash deduplication confirming
       overlapping images are dropped (`src/data.py`).
    3. All 7 models (Custom CNN 4-block, VGG16, ResNet50, MobileNetV2,
       EfficientNetB0, Hybrid RF, Hybrid SVM) building cleanly with
       `weights=None` in Keras 3, BN frozen in Phase 2, and leak-free
       StandardScaler featurization (`src/models.py`, `src/hybrid.py`).
    4. Efficiency profiling fields (`backbone_train_s`, `feat_extract_train_s`,
       `classifier_fit_s`, `total_e2e_train_s`, `inference_ms_per_img_bs1`,
       `total_params`, `disk_size_mb`, `peak_memory_mb`), clinical metrics,
       95% bootstrap CIs, and Exact McNemar's test (`src/evaluation.py`).
    5. 5-Fold Stratified CV & Group-Disjoint CV mean±SD (`src/hybrid.py`).
    6. Kaggle notebook (`notebooks/brain_tumor_hybrid_kaggle.ipynb`) nbformat 4.5,
       `ast.parse` on all code cells, Markdown after every code cell, and
       `notebooks/kernel-metadata.json` attaching both BR35H and SARTAJ datasets.

Compatible with both ``pytest`` and ``python -m unittest``.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import shutil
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

HAS_DATA_STACK = HAS_NUMPY and HAS_CV2 and HAS_SKLEARN
HAS_EVAL_STACK = (
    HAS_NUMPY and HAS_SKLEARN and HAS_SCIPY and HAS_MATPLOTLIB and HAS_SEABORN and HAS_PANDAS
)

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _create_synthetic_mri_dataset(
    root_dir: Path,
    n_per_class: int = 20,
    include_corrupt: bool = False,
    include_non_image: bool = False,
    include_duplicates: bool = False,
    mixed_channels: bool = True,
    case_variant: bool = False,
) -> Tuple[Path, Path]:
    """Create a synthetic BR35H-like binary MRI dataset on disk."""
    import cv2
    import numpy as np

    no_name = "No" if case_variant else "no"
    yes_name = "Yes" if case_variant else "yes"
    no_dir = root_dir / no_name
    yes_dir = root_dir / yes_name
    no_dir.mkdir(parents=True, exist_ok=True)
    yes_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(42)

    for idx in range(n_per_class):
        h = 96 + (idx % 3) * 32
        w = 96 + ((idx + 1) % 3) * 32

        healthy = rng.integers(10, 60, size=(h, w), dtype=np.uint8)
        cv2.ellipse(healthy, (w // 2, h // 2), (w // 3, h // 3), 0, 0, 360, 120, -1)

        tumor = rng.integers(10, 60, size=(h, w), dtype=np.uint8)
        cv2.ellipse(tumor, (w // 2, h // 2), (w // 3, h // 3), 0, 0, 360, 120, -1)
        cv2.circle(tumor, (w // 2 + 8, h // 2 - 6), max(6, min(h, w) // 8), 245, -1)

        if mixed_channels and idx % 3 == 1:
            healthy_img = cv2.cvtColor(healthy, cv2.COLOR_GRAY2BGR)
            tumor_img = cv2.cvtColor(tumor, cv2.COLOR_GRAY2BGR)
            ext = ".jpg"
        elif mixed_channels and idx % 3 == 2:
            healthy_img = cv2.cvtColor(healthy, cv2.COLOR_GRAY2BGRA)
            tumor_img = cv2.cvtColor(tumor, cv2.COLOR_GRAY2BGRA)
            ext = ".png"
        else:
            healthy_img = healthy
            tumor_img = tumor
            ext = ".png"

        ok_no = cv2.imwrite(str(no_dir / f"no_{idx:03d}{ext}"), healthy_img)
        ok_yes = cv2.imwrite(str(yes_dir / f"yes_{idx:03d}{ext}"), tumor_img)
        if not (ok_no and ok_yes):
            raise RuntimeError("Failed to write synthetic MRI test image.")

    if include_duplicates and n_per_class >= 2:
        # Exact MD5 duplicate of no_000
        src_no = next(no_dir.glob("no_000.*"))
        shutil.copyfile(src_no, no_dir / f"no_dup_exact{src_no.suffix}")
        # Horizontal-flip near-duplicate of yes_000
        src_yes = next(yes_dir.glob("yes_000.*"))
        img = cv2.imread(str(src_yes), cv2.IMREAD_UNCHANGED)
        cv2.imwrite(str(yes_dir / "yes_dup_hflip.png"), cv2.flip(img, 1))

    if include_corrupt:
        (no_dir / "corrupt_garbage.jpg").write_bytes(b"NOT_A_VALID_JPEG_HEADER_12345")
        (yes_dir / "corrupt_empty.png").write_bytes(b"")

    if include_non_image:
        (no_dir / "notes.txt").write_text("metadata file to ignore", encoding="utf-8")
        (yes_dir / "README.md").write_text("# ignore me", encoding="utf-8")

    return no_dir, yes_dir


def _create_synthetic_sartaj_dataset(
    root_dir: Path,
    n_per_class: int = 4,
    copy_overlap_from: Path | None = None,
) -> Path:
    """Create a synthetic SARTAJ 4-class MRI dataset on disk."""
    import cv2
    import numpy as np

    rng = np.random.default_rng(123)
    classes = ["no_tumor", "glioma_tumor", "meningioma_tumor", "pituitary_tumor"]
    for split_name in ("Training", "Testing"):
        for cls_idx, cls_name in enumerate(classes):
            cdir = root_dir / split_name / cls_name
            cdir.mkdir(parents=True, exist_ok=True)
            for i in range(n_per_class):
                img = rng.integers(15, 55, size=(128, 128), dtype=np.uint8)
                cv2.ellipse(img, (64, 64), (42, 42), 0, 0, 360, 110 + cls_idx * 15, -1)
                if cls_name != "no_tumor":
                    cv2.circle(img, (55 + cls_idx * 6, 55 + i * 2), 12, 240, -1)
                cv2.imwrite(str(cdir / f"{cls_name}_{split_name}_{i:02d}.png"), img)

    if copy_overlap_from is not None:
        # Copy 1 exact file from BR35H 'no' and 1 h-flipped file from BR35H 'yes'
        src_no = next((copy_overlap_from / "no").glob("no_000.*"))
        shutil.copyfile(src_no, root_dir / "Testing" / "no_tumor" / f"overlap_exact{src_no.suffix}")

        src_yes = next((copy_overlap_from / "yes").glob("yes_000.*"))
        img = cv2.imread(str(src_yes), cv2.IMREAD_UNCHANGED)
        cv2.imwrite(
            str(root_dir / "Testing" / "glioma_tumor" / "overlap_hflip.png"),
            cv2.flip(img, 1),
        )

    return root_dir


# =============================================================================
# 1. BR35H Duplicate/Leakage Audit & Strict 70/10/20 Train/Val/Test Split
# =============================================================================
@unittest.skipUnless(HAS_DATA_STACK, "Requires numpy, opencv-python, and scikit-learn")
class TestDataPipelineAndDuplicateAudit(unittest.TestCase):
    """Verify BR35H discovery, duplicate/leakage audit, and strict 70/10/20 split."""

    def test_discover_explicit_directory_and_case_insensitive(self) -> None:
        from src.data import discover_dataset_dir

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            nested = tmp_path / "wrapper" / "br35h"
            _create_synthetic_mri_dataset(nested, n_per_class=3, case_variant=True)

            found = discover_dataset_dir(data_dir=tmp_path)
            self.assertEqual(found.resolve(), nested.resolve())

    def test_zip_slip_guard_rejects_traversal(self) -> None:
        from src.data import discover_dataset_dir

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            bad_zip = tmp_path / "malicious.zip"
            with zipfile.ZipFile(bad_zip, "w") as zf:
                zf.writestr("../evil.txt", "escape attempt")

            with self.assertRaises(ValueError):
                discover_dataset_dir(data_dir=bad_zip)

    def test_br35h_duplicate_audit_and_strict_70_10_20_split(self) -> None:
        import numpy as np

        from src.data import load_dataset

        with tempfile.TemporaryDirectory() as tmp:
            ds_dir = Path(tmp) / "br35h"
            _create_synthetic_mri_dataset(
                ds_dir,
                n_per_class=20,
                include_corrupt=True,
                include_non_image=True,
                include_duplicates=True,
                mixed_channels=True,
            )

            split = load_dataset(
                data_dir=ds_dir,
                image_size=(224, 224),
                val_size=0.10,
                test_size=0.20,
                seed=42,
            )

            # Audit integrity: 40 base + 2 duplicates = 42 loaded, 2 corrupt, 2 non-image
            self.assertEqual(split.audit.corrupt_or_unreadable, 2)
            self.assertEqual(split.audit.skipped_non_image, 2)
            self.assertEqual(split.audit.total_loaded, 42)
            self.assertGreaterEqual(split.audit.n_exact_md5_groups, 1)
            self.assertGreaterEqual(split.audit.n_near_hflip_groups, 1)
            self.assertLess(split.audit.unique_scan_units, split.audit.total_loaded)

            # Strict 70/10/20 split sizes sum to total_loaded
            n_tr = len(split.y_train)
            n_va = len(split.y_val)
            n_te = len(split.y_test)
            self.assertEqual(n_tr + n_va + n_te, 42)
            self.assertEqual(split.audit.train_samples, n_tr)
            self.assertEqual(split.audit.val_samples, n_va)
            self.assertEqual(split.audit.test_samples, n_te)

            # Zero filepath overlap across train / val / test
            s_tr = set(split.paths_train)
            s_va = set(split.paths_val)
            s_te = set(split.paths_test)
            self.assertEqual(len(s_tr & s_va), 0)
            self.assertEqual(len(s_tr & s_te), 0)
            self.assertEqual(len(s_va & s_te), 0)

            # Shapes, float32 dtype, raw [0, 255] preserved
            self.assertEqual(split.X_train.shape, (n_tr, 224, 224, 3))
            self.assertEqual(split.X_val.shape, (n_va, 224, 224, 3))
            self.assertEqual(split.X_test.shape, (n_te, 224, 224, 3))
            self.assertEqual(split.X_train.dtype, np.float32)
            self.assertGreater(float(split.X_train.max()), 1.0)
            self.assertLessEqual(float(split.X_train.max()), 255.0)

            # Group IDs & hashes populated (41 unique MD5s for 42 images with 1 exact duplicate)
            self.assertEqual(len(split.groups_train), n_tr)
            self.assertEqual(len(split.groups_val), n_va)
            self.assertEqual(len(split.groups_test), n_te)
            self.assertEqual(len(split.md5_hashes), 41)
            self.assertGreater(len(split.canonical_dhashes), 0)


# =============================================================================
# 2. External SARTAJ Loader + Cross-Dataset MD5/dHash Deduplication
# =============================================================================
@unittest.skipUnless(HAS_DATA_STACK, "Requires numpy, opencv-python, and scikit-learn")
class TestExternalSartajDeduplication(unittest.TestCase):
    """Verify SARTAJ loader and cross-dataset MD5/dHash deduplication."""

    def test_sartaj_loader_drops_exact_and_hflip_overlaps(self) -> None:
        from src.data import load_dataset, load_external_sartaj

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            br35h_dir = tmp_path / "br35h"
            sartaj_dir = tmp_path / "sartaj"

            _create_synthetic_mri_dataset(br35h_dir, n_per_class=10)
            _create_synthetic_sartaj_dataset(
                sartaj_dir, n_per_class=3, copy_overlap_from=br35h_dir
            )

            br_split = load_dataset(data_dir=br35h_dir, image_size=(224, 224), seed=42)

            ext = load_external_sartaj(
                external_dir=sartaj_dir,
                image_size=(224, 224),
                reference_md5s=br_split.md5_hashes,
                reference_dhashes=br_split.canonical_dhashes,
                dhash_threshold=4,
            )

            # 2 splits * 4 classes * 3 images = 24 unique + 2 overlapping = 26 raw
            self.assertEqual(ext.n_total_raw, 26)
            self.assertGreaterEqual(ext.n_removed_md5, 1)
            self.assertGreaterEqual(ext.n_removed_dhash, 1)
            self.assertEqual(
                ext.n_total_clean,
                ext.n_total_raw - ext.n_removed_md5 - ext.n_removed_dhash,
            )
            self.assertEqual(ext.X_all.shape[0], ext.n_total_clean)
            self.assertEqual(ext.X_all.shape[1:], (224, 224, 3))
            self.assertEqual(len(ext.y_all_binary), ext.n_total_clean)
            self.assertEqual(len(ext.y_all_4class), ext.n_total_clean)
            self.assertTrue(set(ext.y_all_binary.tolist()).issubset({0, 1}))
            self.assertTrue(set(ext.y_all_4class.tolist()).issubset({0, 1, 2, 3}))


# =============================================================================
# 3. All 7 Models Build Cleanly with weights=None in Keras 3 + Hybrid ML
# =============================================================================
@unittest.skipUnless(HAS_TF and HAS_NUMPY and HAS_SKLEARN, "Requires TF, NumPy, scikit-learn")
class TestAllSevenModelsKeras3(unittest.TestCase):
    """Verify all 7 models build cleanly with weights=None in Keras 3."""

    def test_all_five_dl_models_build_and_predict_with_weights_none(self) -> None:
        import numpy as np
        from tensorflow import keras
        from tensorflow.keras import layers

        from src.models import (
            build_custom_cnn,
            build_efficientnet_b0,
            build_mobilenet_v2,
            build_resnet50,
            build_vgg16,
            unfreeze_backbone_except_bn,
        )

        dummy = np.random.default_rng(0).uniform(0.0, 255.0, size=(2, 224, 224, 3)).astype(np.float32)

        # 1. Custom CNN (4-block 32->64->128->256)
        keras.backend.clear_session()
        cnn = build_custom_cnn(input_shape=(224, 224, 3))
        conv_filters = [l.filters for l in cnn.layers if isinstance(l, layers.Conv2D)]
        self.assertEqual(conv_filters, [32, 64, 128, 256])
        preds = cnn.predict(dummy, verbose=0)
        self.assertEqual(preds.shape, (2, 1))
        self.assertTrue(np.all(np.isfinite(preds)))

        # 2-5. Transfer Learning Backbones (VGG16, ResNet50, MobileNetV2, EfficientNetB0)
        builders = [
            ("VGG16", build_vgg16),
            ("ResNet50", build_resnet50),
            ("MobileNetV2", build_mobilenet_v2),
            ("EfficientNetB0", build_efficientnet_b0),
        ]
        for name, fn in builders:
            keras.backend.clear_session()
            model, backbone = fn(input_shape=(224, 224, 3), weights=None)
            self.assertIsInstance(model, keras.Model, f"{name} not a keras.Model")
            self.assertEqual(tuple(model.input_shape), (None, 224, 224, 3))
            self.assertEqual(tuple(model.output_shape), (None, 1))
            # No Lambda layers (Keras 3 serialization safety)
            lambda_layers = [l for l in model.layers if isinstance(l, layers.Lambda)]
            self.assertEqual(len(lambda_layers), 0, f"{name} contains unsafe Lambda layer")

            # Phase 1 frozen -> Phase 2 unfreeze except BN
            self.assertFalse(backbone.trainable)
            trainable_cnt, frozen_bn_cnt = unfreeze_backbone_except_bn(backbone)
            self.assertGreater(trainable_cnt, 0)
            bn_layers = [l for l in backbone.layers if isinstance(l, layers.BatchNormalization)]
            self.assertEqual(len(bn_layers), frozen_bn_cnt)
            self.assertTrue(all(not bn.trainable for bn in bn_layers))

            out = model.predict(dummy, verbose=0)
            self.assertEqual(out.shape, (2, 1))
            self.assertTrue(np.all(np.isfinite(out)))

    def test_hybrid_rf_and_svm_build_scale_and_predict(self) -> None:
        import numpy as np

        from src.hybrid import scale_features, train_random_forest, train_svm

        rng = np.random.default_rng(42)
        X_tr = np.vstack([
            rng.normal(-1.0, 0.5, size=(30, 1280)),
            rng.normal(+1.0, 0.5, size=(30, 1280)),
        ]).astype(np.float32)
        y_tr = np.array([0] * 30 + [1] * 30, dtype=np.int32)
        X_te = np.vstack([
            rng.normal(-1.0, 0.5, size=(10, 1280)),
            rng.normal(+1.0, 0.5, size=(10, 1280)),
        ]).astype(np.float32)
        y_te = np.array([0] * 10 + [1] * 10, dtype=np.int32)

        X_tr_s, X_te_s, scaler = scale_features(X_tr, X_te)
        self.assertLess(abs(float(X_tr_s.mean())), 1e-4)

        rf = train_random_forest(X_tr_s, y_tr, X_te_s, n_estimators=50, random_state=42, n_jobs=1)
        svm = train_svm(X_tr_s, y_tr, X_te_s, kernel="rbf", random_state=42)

        for res in (rf, svm):
            self.assertEqual(res.y_pred.shape, y_te.shape)
            self.assertEqual(res.y_prob.shape, y_te.shape)
            self.assertGreaterEqual(float((res.y_pred == y_te).mean()), 0.90)


# =============================================================================
# 4. Efficiency Profiling Fields & Exact McNemar's Test
# =============================================================================
@unittest.skipUnless(HAS_TF and HAS_EVAL_STACK, "Requires TF + evaluation stack")
class TestEfficiencyProfilingAndMcNemar(unittest.TestCase):
    """Verify EfficiencyProfile fields and Exact McNemar's test."""

    def test_efficiency_profiling_fields_dl_and_hybrid(self) -> None:
        import numpy as np
        from tensorflow import keras

        from src.evaluation import EfficiencyProfile, profile_dl_model, profile_hybrid_model
        from src.hybrid import build_feature_extractor, scale_features, train_svm
        from src.models import build_custom_cnn, build_efficientnet_b0

        X_sample = np.random.default_rng(7).uniform(0.0, 255.0, size=(8, 224, 224, 3)).astype(np.float32)

        keras.backend.clear_session()
        cnn = build_custom_cnn(input_shape=(224, 224, 3))
        dl_prof = profile_dl_model(
            model_name="Custom CNN",
            model=cnn,
            X_sample=X_sample,
            backbone_train_s=12.5,
            n_bs1_runs=2,
        )
        self.assertIsInstance(dl_prof, EfficiencyProfile)
        required_fields = (
            "backbone_train_s",
            "feat_extract_train_s",
            "classifier_fit_s",
            "total_e2e_train_s",
            "inference_ms_per_img_bs1",
            "total_params",
            "disk_size_mb",
            "peak_memory_mb",
        )
        dl_dict = dl_prof.to_dict()
        for f in required_fields:
            self.assertTrue(hasattr(dl_prof, f), f"Missing attribute {f}")
            self.assertIn(f, dl_dict, f"Missing dict key {f}")
        self.assertAlmostEqual(dl_prof.total_e2e_train_s, 12.5, places=4)
        self.assertGreater(dl_prof.inference_ms_per_img_bs1, 0.0)
        self.assertGreater(dl_prof.total_params, 0)
        self.assertGreater(dl_prof.disk_size_mb, 0.0)
        self.assertGreaterEqual(dl_prof.peak_memory_mb, 0.0)

        # Hybrid profiling
        keras.backend.clear_session()
        eff, _ = build_efficientnet_b0(input_shape=(224, 224, 3), weights=None)
        extractor = build_feature_extractor(eff, layer_name="deep_features")
        feats = extractor.predict(X_sample, verbose=0)
        y_dummy = np.array([0, 1, 0, 1, 0, 1, 0, 1], dtype=np.int32)
        feats_s, _, scaler = scale_features(feats, feats)
        svm_res = train_svm(feats_s, y_dummy, feats_s, random_state=42)

        hyb_prof = profile_hybrid_model(
            model_name="Deep Features + SVM",
            feature_extractor=extractor,
            scaler=scaler,
            classifier=svm_res.classifier,
            X_sample=X_sample,
            backbone_train_s=100.0,
            feat_extract_train_s=5.0,
            feat_extract_test_s=1.0,
            classifier_fit_s=0.5,
            n_bs1_runs=2,
        )
        for f in required_fields:
            self.assertTrue(hasattr(hyb_prof, f), f"Hybrid missing attribute {f}")
        self.assertAlmostEqual(hyb_prof.total_e2e_train_s, 105.5, places=4)
        self.assertGreater(hyb_prof.inference_ms_per_img_bs1, 0.0)
        self.assertGreater(hyb_prof.disk_size_mb, 0.0)

    def test_exact_mcnemar_test(self) -> None:
        import numpy as np

        from src.evaluation import compute_mcnemar_exact, compute_mcnemar_matrix

        y_true = np.array([0] * 10 + [1] * 10, dtype=np.int32)
        pred_a = y_true.copy()
        # Model B makes 6 errors where Model A is correct (n10=6, n01=0)
        pred_b = y_true.copy()
        pred_b[:6] = 1

        res = compute_mcnemar_exact(y_true, pred_a, pred_b, "Model A", "Model B")
        self.assertEqual(res.b, 6)
        self.assertEqual(res.c, 0)
        self.assertLess(res.p_value, 0.05)
        self.assertTrue(res.significant_005)

        matrix = compute_mcnemar_matrix(
            y_true=y_true,
            predictions_by_model={"Model A": pred_a, "Model B": pred_b},
            reference_model="Model A",
        )
        self.assertEqual(len(matrix), 1)
        self.assertEqual(matrix[0].b, 6)


# =============================================================================
# 5. 5-Fold Stratified CV & Group-Disjoint CV (mean ± SD)
# =============================================================================
@unittest.skipUnless(HAS_NUMPY and HAS_SKLEARN, "Requires numpy and scikit-learn")
class TestFiveFoldCrossValidation(unittest.TestCase):
    """Verify 5-Fold Stratified CV and Group-Disjoint CV mean±SD."""

    def test_stratified_and_group_disjoint_5fold_cv(self) -> None:
        import numpy as np

        from src.hybrid import CVSummary, run_hybrid_cross_validation

        rng = np.random.default_rng(42)
        # 50 samples (25 per class), 25 distinct scan groups (2 samples/group)
        X0 = rng.normal(-1.0, 0.6, size=(25, 64)).astype(np.float32)
        X1 = rng.normal(+1.0, 0.6, size=(25, 64)).astype(np.float32)
        X = np.vstack([X0, X1])
        y = np.array([0] * 25 + [1] * 25, dtype=np.int32)
        groups = np.array([i // 2 for i in range(25)] + [100 + i // 2 for i in range(25)], dtype=np.int32)

        summaries = run_hybrid_cross_validation(
            X_features=X,
            y=y,
            groups=groups,
            n_splits=5,
            rf_n_estimators=20,
            rf_n_jobs=1,
            seed=42,
        )

        # Should include both Stratified and Group-Disjoint CV schemes
        strategies = {s.cv_strategy for s in summaries}
        self.assertGreaterEqual(len(strategies), 2)
        for s in summaries:
            self.assertIsInstance(s, CVSummary)
            self.assertEqual(s.n_splits, 5)
            self.assertEqual(len(s.fold_metrics), 5)
            self.assertGreaterEqual(s.accuracy_mean, 0.0)
            self.assertLessEqual(s.accuracy_mean, 1.0)
            self.assertGreaterEqual(s.accuracy_std, 0.0)
            self.assertGreaterEqual(s.roc_auc_mean, 0.0)
            self.assertLessEqual(s.roc_auc_mean, 1.0)


# =============================================================================
# 6. Kaggle Notebook (nbformat 4.5, AST, Markdown-after-code) & Metadata
# =============================================================================
class TestKaggleNotebookAndMetadata(unittest.TestCase):
    """Validate notebooks/brain_tumor_hybrid_kaggle.ipynb and kernel-metadata.json."""

    NB_PATH = REPO_ROOT / "notebooks" / "brain_tumor_hybrid_kaggle.ipynb"
    META_PATH = REPO_ROOT / "notebooks" / "kernel-metadata.json"

    def test_notebook_valid_json_and_nbformat_4_5(self) -> None:
        self.assertTrue(self.NB_PATH.is_file(), "Kaggle notebook file missing")
        raw = json.loads(self.NB_PATH.read_text(encoding="utf-8"))
        self.assertEqual(raw.get("nbformat"), 4)
        self.assertEqual(raw.get("nbformat_minor"), 5)
        self.assertIsInstance(raw.get("cells"), list)
        self.assertGreater(len(raw["cells"]), 10)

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

                self.assertLess(
                    idx + 1,
                    len(cells),
                    f"Code cell {idx} is the last cell (not followed by Markdown)",
                )
                next_cell = cells[idx + 1]
                self.assertEqual(
                    next_cell.get("cell_type"),
                    "markdown",
                    f"Code cell {idx} followed by '{next_cell.get('cell_type')}' instead of 'markdown'",
                )

        self.assertGreaterEqual(len(code_sources), 9)
        full_code = "\n\n".join(code_sources)
        ast.parse(full_code, filename="full_notebook.py")

        for snippet in (
            "ITER1_REV_SMOKE",
            "VGG16",
            "ResNet50",
            "MobileNetV2",
            "EfficientNetB0",
            "RandomForestClassifier",
            "SVC(",
            "binomtest",
            "StratifiedGroupKFold",
            "results_review",
        ):
            self.assertIn(snippet, full_code, f"Notebook missing required snippet: {snippet}")

    def test_kernel_metadata_attaches_both_datasets(self) -> None:
        self.assertTrue(self.META_PATH.is_file(), "notebooks/kernel-metadata.json missing")
        meta = json.loads(self.META_PATH.read_text(encoding="utf-8"))
        self.assertEqual(meta.get("code_file"), "brain_tumor_hybrid_kaggle.ipynb")
        self.assertTrue(meta.get("enable_gpu"))
        ds = meta.get("dataset_sources", [])
        self.assertIn("ahmedhamada0/brain-tumor-detection", ds)
        self.assertIn("sartajbhuvaji/brain-tumor-classification-mri", ds)


if __name__ == "__main__":
    unittest.main()
