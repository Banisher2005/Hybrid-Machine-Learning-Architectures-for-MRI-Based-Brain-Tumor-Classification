"""Automated verification and test suite for the BR35H MRI Brain Tumor pipeline.

Covers:
    1. Dataset discovery, corrupt-image auditing, raw [0, 255] float32 RGB loading,
       stratified 80/20 splitting, and zero train/test overlap (`src/data.py`).
    2. Static AST checks + runtime TensorFlow/Keras architecture verification for
       Model 1 (Custom CNN) and Model 2 (Two-Phase EfficientNetB0 with frozen
       BatchNormalization layers during Phase 2) (`src/models.py`).
    3. Leak-free StandardScaler featurization ordering and Hybrid Random Forest /
       RBF-SVM training (`src/hybrid.py`).
    4. Clinical metrics, 95% bootstrap confidence intervals, 300 DPI figure generation,
       and CSV/JSON exports (`src/evaluation.py`).
    5. CLI argument parsing and full end-to-end offline smoke test (`run_all.py`).
    6. Kaggle notebook (`notebooks/brain_tumor_hybrid_kaggle.ipynb`) nbformat, AST,
       cell-ordering, and `notebooks/kernel-metadata.json` verification.
    7. Documentation consistency audit (`README.md` and `REPRODUCE.md` paths & CLI flags).

Compatible with both ``pytest`` and ``python -m unittest``.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import re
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
HAS_MATPLOTLIB = importlib.util.find_spec("matplotlib") is not None
HAS_SEABORN = importlib.util.find_spec("seaborn") is not None
HAS_PANDAS = importlib.util.find_spec("pandas") is not None
HAS_TF = importlib.util.find_spec("tensorflow") is not None
HAS_NBFORMAT = importlib.util.find_spec("nbformat") is not None

HAS_DATA_STACK = HAS_NUMPY and HAS_CV2 and HAS_SKLEARN
HAS_EVAL_STACK = HAS_NUMPY and HAS_SKLEARN and HAS_MATPLOTLIB and HAS_SEABORN and HAS_PANDAS

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _create_synthetic_mri_dataset(
    root_dir: Path,
    n_per_class: int = 10,
    include_corrupt: bool = False,
    include_non_image: bool = False,
    mixed_channels: bool = True,
    case_variant: bool = False,
) -> Tuple[Path, Path]:
    """Create a synthetic BR35H-like binary MRI dataset on disk.

    Generates distinct visual patterns for Healthy (dark center) vs. Tumor (bright
    focal lesion) scans with pixel values spanning [0, 255].
    """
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

        # Healthy scan: smooth elliptical brain silhouette without bright focal mass
        healthy = rng.integers(10, 60, size=(h, w), dtype=np.uint8)
        cv2.ellipse(healthy, (w // 2, h // 2), (w // 3, h // 3), 0, 0, 360, 120, -1)

        # Tumor scan: brain silhouette + high-intensity focal lesion
        tumor = rng.integers(10, 60, size=(h, w), dtype=np.uint8)
        cv2.ellipse(tumor, (w // 2, h // 2), (w // 3, h // 3), 0, 0, 360, 120, -1)
        cv2.circle(tumor, (w // 2 + 8, h // 2 - 6), max(6, min(h, w) // 8), 245, -1)

        if mixed_channels and idx % 3 == 1:
            # 3-channel RGB/BGR image
            healthy_img = cv2.cvtColor(healthy, cv2.COLOR_GRAY2BGR)
            tumor_img = cv2.cvtColor(tumor, cv2.COLOR_GRAY2BGR)
            ext = ".jpg"
        elif mixed_channels and idx % 3 == 2:
            # 4-channel BGRA PNG
            healthy_img = cv2.cvtColor(healthy, cv2.COLOR_GRAY2BGRA)
            tumor_img = cv2.cvtColor(tumor, cv2.COLOR_GRAY2BGRA)
            ext = ".png"
        else:
            # 1-channel grayscale PNG
            healthy_img = healthy
            tumor_img = tumor
            ext = ".png"

        ok_no = cv2.imwrite(str(no_dir / f"no_{idx:03d}{ext}"), healthy_img)
        ok_yes = cv2.imwrite(str(yes_dir / f"yes_{idx:03d}{ext}"), tumor_img)
        if not (ok_no and ok_yes):
            raise RuntimeError("Failed to write synthetic MRI test image.")

    if include_corrupt:
        # Unreadable garbage bytes with valid image extension
        (no_dir / "corrupt_garbage.jpg").write_bytes(b"NOT_A_VALID_JPEG_HEADER_12345")
        # Zero-byte empty file with valid image extension
        (yes_dir / "corrupt_empty.png").write_bytes(b"")

    if include_non_image:
        (no_dir / "notes.txt").write_text("metadata file to ignore", encoding="utf-8")
        (yes_dir / "README.md").write_text("# ignore me", encoding="utf-8")

    return no_dir, yes_dir


# =============================================================================
# 1. Dataset Discovery, Auditing, Loading & Splitting Tests
# =============================================================================
@unittest.skipUnless(HAS_DATA_STACK, "Requires numpy, opencv-python, and scikit-learn")
class TestDataPipeline(unittest.TestCase):
    """Verify BR35H dataset discovery, corrupt handling, [0,255] float32, and split."""

    def test_discover_explicit_directory_and_case_insensitive(self) -> None:
        from src.data import discover_dataset_dir

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            nested = tmp_path / "wrapper" / "br35h"
            _create_synthetic_mri_dataset(nested, n_per_class=3, case_variant=True)

            found = discover_dataset_dir(data_dir=tmp_path)
            self.assertEqual(found.resolve(), nested.resolve())

    def test_discover_kaggle_input_priority_over_local(self) -> None:
        from src.data import discover_dataset_dir

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            kaggle_root = tmp_path / "kaggle_input"
            kaggle_ds = kaggle_root / "brain-tumor-detection"
            local_ds = tmp_path / "Dataset"
            _create_synthetic_mri_dataset(kaggle_ds, n_per_class=2)
            _create_synthetic_mri_dataset(local_ds, n_per_class=2)

            found = discover_dataset_dir(
                data_dir=None,
                kaggle_input_root=kaggle_root,
                local_data_dir=local_ds,
                local_zip_path=tmp_path / "missing.zip",
            )
            self.assertEqual(found.resolve(), kaggle_ds.resolve())

    def test_discover_local_dir_and_zip_fallback(self) -> None:
        from src.data import discover_dataset_dir

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src_ds = tmp_path / "source_ds"
            _create_synthetic_mri_dataset(src_ds, n_per_class=2)

            zip_path = tmp_path / "Dataset.zip"
            with zipfile.ZipFile(zip_path, "w") as zf:
                for p in src_ds.rglob("*"):
                    if p.is_file():
                        zf.write(p, arcname=p.relative_to(src_ds))

            extract_target = tmp_path / "Dataset_auto"
            found = discover_dataset_dir(
                data_dir=None,
                kaggle_input_root=tmp_path / "no_kaggle",
                local_data_dir=extract_target,
                local_zip_path=zip_path,
            )
            self.assertTrue((found / "no").is_dir())
            self.assertTrue((found / "yes").is_dir())

    def test_discover_missing_raises_file_not_found(self) -> None:
        from src.data import discover_dataset_dir

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                discover_dataset_dir(
                    data_dir=None,
                    kaggle_input_root=tmp_path / "absent_kaggle",
                    local_data_dir=tmp_path / "absent_local",
                    local_zip_path=tmp_path / "absent.zip",
                )

    def test_zip_slip_guard_rejects_traversal(self) -> None:
        from src.data import discover_dataset_dir

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            bad_zip = tmp_path / "malicious.zip"
            with zipfile.ZipFile(bad_zip, "w") as zf:
                zf.writestr("../evil.txt", "escape attempt")

            with self.assertRaises(ValueError):
                discover_dataset_dir(data_dir=bad_zip)

    def test_load_dataset_invariants_corrupt_audit_and_stratified_split(self) -> None:
        import numpy as np

        from src.data import load_dataset

        with tempfile.TemporaryDirectory() as tmp:
            ds_dir = Path(tmp) / "br35h"
            _create_synthetic_mri_dataset(
                ds_dir,
                n_per_class=15,
                include_corrupt=True,
                include_non_image=True,
                mixed_channels=True,
            )

            split = load_dataset(data_dir=ds_dir, image_size=(224, 224), test_size=0.20, seed=42)

            # Audit integrity checks
            self.assertEqual(split.audit.corrupt_or_unreadable, 2)
            self.assertEqual(len(split.audit.corrupt_files), 2)
            self.assertEqual(split.audit.skipped_non_image, 2)
            self.assertEqual(split.audit.total_loaded, 30)
            self.assertEqual(split.audit.class_counts_loaded, {"no": 15, "yes": 15})
            self.assertEqual(split.audit.train_samples, 24)
            self.assertEqual(split.audit.test_samples, 6)

            # Exact tensor shapes and float32 dtype
            self.assertEqual(split.X_train.shape, (24, 224, 224, 3))
            self.assertEqual(split.X_test.shape, (6, 224, 224, 3))
            self.assertEqual(split.X_train.dtype, np.float32)
            self.assertEqual(split.X_test.dtype, np.float32)
            self.assertEqual(split.y_train.dtype, np.int32)
            self.assertEqual(split.y_test.dtype, np.int32)

            # CRITICAL preprocessing invariant: raw [0, 255] preserved (NOT divided by 255!)
            self.assertGreater(float(split.X_train.max()), 1.0)
            self.assertGreater(float(split.X_test.max()), 1.0)
            self.assertGreaterEqual(float(split.X_train.min()), 0.0)
            self.assertLessEqual(float(split.X_train.max()), 255.0)
            self.assertGreaterEqual(float(split.X_test.min()), 0.0)
            self.assertLessEqual(float(split.X_test.max()), 255.0)

            # Exact 80/20 stratification preserved (12/12 train, 3/3 test)
            self.assertEqual(int((split.y_train == 0).sum()), 12)
            self.assertEqual(int((split.y_train == 1).sum()), 12)
            self.assertEqual(int((split.y_test == 0).sum()), 3)
            self.assertEqual(int((split.y_test == 1).sum()), 3)

            # Zero train/test filepath overlap
            overlap = set(split.paths_train).intersection(set(split.paths_test))
            self.assertEqual(len(overlap), 0)
            self.assertEqual(len(set(split.paths_train)) + len(set(split.paths_test)), 30)

            # Deterministic split with seed=42
            split_repeat = load_dataset(data_dir=ds_dir, image_size=(224, 224), test_size=0.20, seed=42)
            self.assertEqual(split.paths_train, split_repeat.paths_train)
            self.assertEqual(split.paths_test, split_repeat.paths_test)

    def test_max_samples_per_class_cap(self) -> None:
        from src.data import load_dataset

        with tempfile.TemporaryDirectory() as tmp:
            ds_dir = Path(tmp) / "br35h"
            _create_synthetic_mri_dataset(ds_dir, n_per_class=12)

            split = load_dataset(data_dir=ds_dir, max_samples_per_class=5, test_size=0.20, seed=42)
            self.assertEqual(split.audit.total_loaded, 10)
            self.assertEqual(split.audit.class_counts_loaded, {"no": 5, "yes": 5})
            self.assertEqual(len(split.y_train), 8)
            self.assertEqual(len(split.y_test), 2)


# =============================================================================
# 2. Static AST + Runtime TensorFlow/Keras Architecture Verification
# =============================================================================
class TestModelsStaticAST(unittest.TestCase):
    """Static AST checks on src/models.py (always run, even without TensorFlow)."""

    def test_models_module_parses_and_defines_required_constructs(self) -> None:
        models_path = REPO_ROOT / "src" / "models.py"
        self.assertTrue(models_path.is_file(), "src/models.py is missing")
        source = models_path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(models_path))

        defined_funcs = {
            node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)
        }
        for expected in (
            "build_custom_cnn",
            "train_custom_cnn",
            "build_efficientnet_b0",
            "unfreeze_backbone_except_bn",
            "train_efficientnet_two_phase",
        ):
            self.assertIn(expected, defined_funcs)

        # Verify key architectural layers & fine-tuning safeguards appear in source
        for token in (
            "Rescaling",
            "Conv2D",
            "BatchNormalization",
            "MaxPooling2D",
            "GlobalAveragePooling2D",
            "Dropout",
            "EfficientNetB0",
            "EarlyStopping",
            "ReduceLROnPlateau",
            "deep_features",
            "layer.trainable = False",
        ):
            self.assertIn(token, source, f"Expected token '{token}' in src/models.py")


@unittest.skipUnless(HAS_TF and HAS_NUMPY, "Requires TensorFlow and NumPy")
class TestModelsRuntimeTF(unittest.TestCase):
    """Runtime Keras/TensorFlow architecture and fine-tuning verification."""

    def test_custom_cnn_architecture_and_forward_pass(self) -> None:
        import numpy as np
        from tensorflow import keras
        from tensorflow.keras import layers

        from src.models import build_custom_cnn

        keras.backend.clear_session()
        model = build_custom_cnn(input_shape=(224, 224, 3), learning_rate=1e-3)

        self.assertIsInstance(model, keras.Model)
        self.assertEqual(tuple(model.input_shape), (None, 224, 224, 3))
        self.assertEqual(tuple(model.output_shape), (None, 1))

        rescaling_layers = [l for l in model.layers if isinstance(l, layers.Rescaling)]
        conv_layers = [l for l in model.layers if isinstance(l, layers.Conv2D)]
        bn_layers = [l for l in model.layers if isinstance(l, layers.BatchNormalization)]
        pool_layers = [l for l in model.layers if isinstance(l, layers.MaxPooling2D)]
        gap_layers = [l for l in model.layers if isinstance(l, layers.GlobalAveragePooling2D)]
        dropout_layers = [l for l in model.layers if isinstance(l, layers.Dropout)]
        dense_layers = [l for l in model.layers if isinstance(l, layers.Dense)]

        self.assertEqual(len(rescaling_layers), 1)
        self.assertAlmostEqual(float(rescaling_layers[0].scale), 1.0 / 255.0, places=6)
        self.assertEqual([c.filters for c in conv_layers], [32, 64, 128, 256])
        self.assertTrue(all(c.kernel_size == (3, 3) and c.padding == "same" for c in conv_layers))
        self.assertEqual(len(bn_layers), 4)
        self.assertEqual(len(pool_layers), 4)
        self.assertEqual(len(gap_layers), 1)
        self.assertEqual(len(dropout_layers), 1)
        self.assertAlmostEqual(float(dropout_layers[0].rate), 0.5, places=6)
        self.assertEqual([d.units for d in dense_layers], [128, 1])

        # Forward pass on raw [0, 255] float32 batch
        dummy = np.random.default_rng(0).uniform(0.0, 255.0, size=(2, 224, 224, 3)).astype(np.float32)
        preds = model.predict(dummy, verbose=0)
        self.assertEqual(preds.shape, (2, 1))
        self.assertTrue(np.all(np.isfinite(preds)))
        self.assertTrue(np.all((preds >= 0.0) & (preds <= 1.0)))

    def test_efficientnet_functional_api_deep_features_and_phase2_bn_freeze(self) -> None:
        import numpy as np
        from tensorflow import keras
        from tensorflow.keras import layers

        from src.hybrid import build_feature_extractor
        from src.models import build_efficientnet_b0, unfreeze_backbone_except_bn

        keras.backend.clear_session()
        model, eff_base = build_efficientnet_b0(
            input_shape=(224, 224, 3),
            weights=None,
            feature_layer_name="deep_features",
        )

        # Functional API (not Sequential) with 1280-D deep_features GAP layer
        self.assertIsInstance(model, keras.Model)
        self.assertNotIsInstance(model, keras.Sequential)
        self.assertEqual(tuple(model.input_shape), (None, 224, 224, 3))
        self.assertEqual(tuple(model.output_shape), (None, 1))

        gap_layer = model.get_layer("deep_features")
        self.assertIsInstance(gap_layer, layers.GlobalAveragePooling2D)
        self.assertEqual(tuple(gap_layer.output.shape), (None, 1280))

        # Phase 1: entire backbone frozen
        self.assertFalse(eff_base.trainable)

        # Phase 2: unfreeze conv/non-BN layers while keeping ALL BatchNormalization layers frozen
        trainable_count, frozen_bn_count = unfreeze_backbone_except_bn(eff_base)
        self.assertTrue(eff_base.trainable)
        self.assertGreater(trainable_count, 0)
        self.assertGreater(frozen_bn_count, 0)

        bn_in_backbone = [l for l in eff_base.layers if isinstance(l, layers.BatchNormalization)]
        conv_in_backbone = [l for l in eff_base.layers if isinstance(l, layers.Conv2D)]
        self.assertEqual(len(bn_in_backbone), frozen_bn_count)
        self.assertTrue(all(not bn.trainable for bn in bn_in_backbone))
        self.assertTrue(all(conv.trainable for conv in conv_in_backbone))

        # Verify Keras 3-safe feature extraction produces exact (N, 1280) embeddings
        extractor = build_feature_extractor(model, layer_name="deep_features")
        dummy = np.random.default_rng(1).uniform(0.0, 255.0, size=(3, 224, 224, 3)).astype(np.float32)
        feats = extractor.predict(dummy, verbose=0)
        self.assertEqual(feats.shape, (3, 1280))
        self.assertTrue(np.all(np.isfinite(feats)))

        # Verify Phase 2 training updates Conv2D weights while BN parameters stay frozen
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=1e-3),
            loss="binary_crossentropy",
            metrics=["accuracy"],
        )
        sample_bn = bn_in_backbone[0]
        bn_weights_before = [w.copy() for w in sample_bn.get_weights()]
        target_conv = conv_in_backbone[-1]
        conv_weights_before = [w.copy() for w in target_conv.get_weights()]

        y_dummy = np.array([0, 1, 0], dtype=np.int32)
        model.fit(dummy, y_dummy, epochs=1, batch_size=3, verbose=0)

        bn_weights_after = sample_bn.get_weights()
        for wb, wa in zip(bn_weights_before, bn_weights_after):
            np.testing.assert_allclose(wb, wa, atol=0.0, rtol=0.0)

        conv_weights_after = target_conv.get_weights()
        any_conv_changed = any(
            not np.allclose(wb, wa, atol=1e-12) for wb, wa in zip(conv_weights_before, conv_weights_after)
        )
        self.assertTrue(any_conv_changed, "Expected unfrozen Conv2D weights to update in Phase 2")


# =============================================================================
# 3. Hybrid ML (StandardScaler Leak-Free Ordering, Random Forest, RBF-SVM)
# =============================================================================
@unittest.skipUnless(HAS_NUMPY and HAS_SKLEARN, "Requires numpy and scikit-learn")
class TestHybridML(unittest.TestCase):
    """Verify leak-free StandardScaler ordering and RF/SVM hybrid classifiers."""

    def test_scale_features_fits_strictly_on_train_only(self) -> None:
        import numpy as np

        from src.hybrid import scale_features

        rng = np.random.default_rng(42)
        X_train_feat = rng.normal(loc=5.0, scale=2.0, size=(80, 1280)).astype(np.float32)
        # Deliberately shift test distribution far away; scaler must NOT see it!
        X_test_feat = rng.normal(loc=500.0, scale=10.0, size=(20, 1280)).astype(np.float32)

        X_tr_s, X_te_s, scaler = scale_features(X_train_feat, X_test_feat)

        np.testing.assert_allclose(scaler.mean_, X_train_feat.mean(axis=0), rtol=1e-5, atol=1e-5)
        self.assertLess(abs(float(X_tr_s.mean())), 1e-4)
        self.assertAlmostEqual(float(X_tr_s.std()), 1.0, places=2)
        # If scaler had leaked test stats, test mean would be near 0 instead of ~247.5
        self.assertGreater(float(X_te_s.mean()), 100.0)

    def test_random_forest_and_svm_hybrid_classifiers(self) -> None:
        import numpy as np

        from src.hybrid import scale_features, train_random_forest, train_svm

        rng = np.random.default_rng(42)
        # Separable 1280-D synthetic embeddings
        X_tr_0 = rng.normal(loc=-1.0, scale=0.5, size=(40, 1280))
        X_tr_1 = rng.normal(loc=+1.0, scale=0.5, size=(40, 1280))
        X_te_0 = rng.normal(loc=-1.0, scale=0.5, size=(10, 1280))
        X_te_1 = rng.normal(loc=+1.0, scale=0.5, size=(10, 1280))

        X_train = np.vstack([X_tr_0, X_tr_1]).astype(np.float32)
        y_train = np.array([0] * 40 + [1] * 40, dtype=np.int32)
        X_test = np.vstack([X_te_0, X_te_1]).astype(np.float32)
        y_test = np.array([0] * 10 + [1] * 10, dtype=np.int32)

        X_tr_s, X_te_s, _ = scale_features(X_train, X_test)

        rf = train_random_forest(X_tr_s, y_train, X_te_s, n_estimators=100, random_state=42, n_jobs=1)
        svm = train_svm(X_tr_s, y_train, X_te_s, kernel="rbf", random_state=42)

        for res in (rf, svm):
            self.assertEqual(res.y_pred.shape, y_test.shape)
            self.assertEqual(res.y_prob.shape, y_test.shape)
            self.assertTrue(np.all((res.y_prob >= 0.0) & (res.y_prob <= 1.0)))
            self.assertGreaterEqual(res.train_time_seconds, 0.0)
            self.assertGreaterEqual(float((res.y_pred == y_test).mean()), 0.95)

        self.assertEqual(rf.classifier.n_estimators, 100)
        self.assertEqual(svm.classifier.kernel, "rbf")
        self.assertTrue(svm.classifier.probability)


# =============================================================================
# 4. Evaluation Metrics, Bootstrap CIs & Publication Figure Generation
# =============================================================================
@unittest.skipUnless(HAS_EVAL_STACK, "Requires numpy, sklearn, matplotlib, seaborn, and pandas")
class TestEvaluationAndFigures(unittest.TestCase):
    """Verify clinical metrics, 95% bootstrap CIs, figures, and CSV/JSON exports."""

    def test_evaluate_model_metrics_and_bootstrap_cis(self) -> None:
        import numpy as np

        from src.evaluation import evaluate_model

        # 10 Healthy (0), 10 Tumor (1): 1 FP, 2 FN -> TN=9, FP=1, FN=2, TP=8
        y_true = np.array([0] * 10 + [1] * 10, dtype=np.int32)
        y_pred = np.array([0] * 9 + [1] + [0] * 2 + [1] * 8, dtype=np.int32)
        y_prob = np.array(
            [0.05, 0.08, 0.10, 0.12, 0.15, 0.18, 0.20, 0.22, 0.30, 0.65]
            + [0.40, 0.45, 0.70, 0.75, 0.80, 0.85, 0.88, 0.92, 0.95, 0.99],
            dtype=np.float64,
        )

        ev = evaluate_model(
            model_name="Deep Features + SVM",
            y_true=y_true,
            y_pred=y_pred,
            y_prob=y_prob,
            train_time_seconds=1.10,
            n_bootstrap=200,
            confidence_level=0.95,
            seed=42,
        )

        self.assertEqual((ev.tn, ev.fp, ev.fn, ev.tp), (9, 1, 2, 8))
        self.assertAlmostEqual(ev.accuracy, 17 / 20, places=6)
        self.assertAlmostEqual(ev.accuracy_pct, 85.0, places=6)
        self.assertAlmostEqual(ev.precision, 8 / 9, places=6)
        self.assertAlmostEqual(ev.recall, 8 / 10, places=6)
        self.assertAlmostEqual(ev.specificity, 9 / 10, places=6)
        self.assertAlmostEqual(ev.f1_score, 2 * (8 / 9) * 0.8 / ((8 / 9) + 0.8), places=6)
        self.assertGreater(ev.roc_auc, 0.90)
        self.assertLessEqual(ev.accuracy_ci_low, ev.accuracy)
        self.assertLessEqual(ev.accuracy, ev.accuracy_ci_high)
        self.assertLessEqual(ev.auc_ci_low, ev.roc_auc)
        self.assertLessEqual(ev.roc_auc, ev.auc_ci_high)

    def test_generate_all_figures_and_save_metrics_summary(self) -> None:
        import numpy as np
        import pandas as pd

        from src.evaluation import evaluate_model, generate_all_figures, save_metrics_summary

        rng = np.random.default_rng(42)
        y_true = np.array([0] * 10 + [1] * 10, dtype=np.int32)
        X_sample = rng.uniform(0.0, 255.0, size=(20, 224, 224, 3)).astype(np.float32)

        evals = []
        for name, t_sec, noise in [
            ("Custom CNN", 190.64, 0.15),
            ("EfficientNetB0", 350.0, 0.08),
            ("Deep Features + RF", 6.66, 0.10),
            ("Deep Features + SVM", 1.10, 0.05),
        ]:
            probs = np.clip(y_true * 0.85 + 0.07 + rng.normal(0, noise, size=len(y_true)), 0.01, 0.99)
            preds = (probs >= 0.5).astype(np.int32)
            evals.append(evaluate_model(name, y_true, preds, probs, t_sec, n_bootstrap=50, seed=42))

        histories = {
            "Custom CNN": (
                {"loss": [0.6, 0.4], "val_loss": [0.55, 0.38], "accuracy": [0.7, 0.85], "val_accuracy": [0.72, 0.86]},
                None,
            ),
            "EfficientNetB0": (
                {"loss": [0.5, 0.3, 0.2], "val_loss": [0.48, 0.28, 0.19], "accuracy": [0.75, 0.90, 0.95], "val_accuracy": [0.78, 0.92, 0.96]},
                1,
            ),
        }

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            fig_dir = out_dir / "figures"

            saved_figs = generate_all_figures(
                evaluations=evals,
                X_sample=X_sample,
                y_sample=y_true,
                figures_dir=fig_dir,
                histories=histories,
                dpi=100,
                seed=42,
            )

            expected_keys = {
                "sample_mri_grid",
                "cm_custom_cnn",
                "roc_custom_cnn",
                "cm_efficientnetb0",
                "roc_efficientnetb0",
                "cm_deep_features_rf",
                "roc_deep_features_rf",
                "cm_deep_features_svm",
                "roc_deep_features_svm",
                "roc_comparison_all_models",
                "accuracy_vs_compute_time",
                "history_custom_cnn",
                "history_efficientnetb0",
            }
            self.assertEqual(set(saved_figs.keys()), expected_keys)
            for key, path in saved_figs.items():
                self.assertTrue(path.is_file(), f"Missing figure for {key}: {path}")
                raw = path.read_bytes()
                self.assertTrue(raw.startswith(PNG_SIGNATURE), f"Invalid PNG header for {path}")
                self.assertGreater(len(raw), 1000)

            csv_path, json_path = save_metrics_summary(evals, out_dir, audit={"total_loaded": 20})
            self.assertTrue(csv_path.is_file())
            self.assertTrue(json_path.is_file())

            df = pd.read_csv(csv_path)
            self.assertEqual(len(df), 4)
            self.assertIn("Accuracy (%)", df.columns)
            self.assertIn("ROC-AUC", df.columns)

            payload = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual(len(payload["models"]), 4)
            self.assertEqual(payload["dataset_audit"]["total_loaded"], 20)


# =============================================================================
# 5. CLI Parsing & Full End-to-End Offline Smoke Test (run_all.py)
# =============================================================================
class TestRunAllCLIAndSmoke(unittest.TestCase):
    """Verify run_all.py CLI parsing and full end-to-end offline smoke run."""

    def test_cli_parse_args_and_smoke_config(self) -> None:
        from run_all import build_config_from_args, parse_args

        args = parse_args(["--smoke-test", "--no-pretrained", "--seed", "123", "--save-models"])
        cfg = build_config_from_args(args)
        self.assertTrue(cfg.smoke_test)
        self.assertFalse(cfg.use_pretrained_weights)
        self.assertIsNone(cfg.efficientnet_weights)
        self.assertEqual(cfg.cnn_epochs, 1)
        self.assertEqual(cfg.phase1_epochs, 1)
        self.assertEqual(cfg.phase2_epochs, 1)
        self.assertEqual(cfg.max_samples_per_class, 20)
        self.assertEqual(cfg.n_bootstrap, 50)
        self.assertEqual(cfg.seed, 123)
        self.assertTrue(cfg.save_models)

    @unittest.skipUnless(
        HAS_TF and HAS_DATA_STACK and HAS_EVAL_STACK,
        "Full end-to-end smoke test requires TensorFlow + full ML stack",
    )
    def test_end_to_end_smoke_pipeline_synthetic_dataset(self) -> None:
        import pandas as pd

        from config import PipelineConfig
        from run_all import run_pipeline

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ds_dir = tmp_path / "synthetic_br35h"
            out_dir = tmp_path / "results"
            _create_synthetic_mri_dataset(ds_dir, n_per_class=10, include_corrupt=True)

            cfg = PipelineConfig(
                data_dir=ds_dir,
                output_dir=out_dir,
                seed=42,
                max_samples_per_class=10,
                smoke_test=True,
                batch_size=8,
                cnn_epochs=1,
                phase1_epochs=1,
                phase2_epochs=1,
                use_pretrained_weights=False,
                rf_n_estimators=20,
                rf_n_jobs=1,
                n_bootstrap=20,
                figure_dpi=100,
                save_models=True,
            )

            result = run_pipeline(cfg, verbose=0)

            self.assertEqual(len(result["evaluations"]), 4)
            self.assertTrue(result["csv_path"].is_file())
            self.assertTrue(result["json_path"].is_file())

            df = pd.read_csv(result["csv_path"])
            self.assertEqual(len(df), 4)

            payload = json.loads(result["json_path"].read_text(encoding="utf-8"))
            self.assertEqual(payload["metadata"]["feature_dim"], 1280)
            self.assertEqual(payload["dataset_audit"]["corrupt_or_unreadable"], 2)
            self.assertEqual(payload["dataset_audit"]["total_loaded"], 20)

            # Verify saved figures & model artifacts
            self.assertGreaterEqual(len(result["figures"]), 13)
            for fig_path in result["figures"].values():
                self.assertTrue(Path(fig_path).is_file())

            for model_file in (
                "custom_cnn.keras",
                "efficientnet_b0.keras",
                "deep_feature_scaler.joblib",
                "hybrid_random_forest.joblib",
                "hybrid_svm.joblib",
            ):
                self.assertTrue(
                    (out_dir / "models" / model_file).is_file(),
                    f"Missing saved model artifact: {model_file}",
                )


# =============================================================================
# 6. Kaggle Notebook & Kernel Metadata Validation
# =============================================================================
class TestKaggleNotebookAndMetadata(unittest.TestCase):
    """Validate notebooks/brain_tumor_hybrid_kaggle.ipynb and kernel-metadata.json."""

    NB_PATH = REPO_ROOT / "notebooks" / "brain_tumor_hybrid_kaggle.ipynb"
    META_PATH = REPO_ROOT / "notebooks" / "kernel-metadata.json"

    def test_notebook_valid_json_and_nbformat(self) -> None:
        self.assertTrue(self.NB_PATH.is_file(), "Kaggle notebook file missing")
        raw = json.loads(self.NB_PATH.read_text(encoding="utf-8"))
        self.assertEqual(raw.get("nbformat"), 4)
        self.assertGreaterEqual(raw.get("nbformat_minor", 0), 4)
        self.assertIsInstance(raw.get("cells"), list)
        self.assertGreater(len(raw["cells"]), 10)

        if HAS_NBFORMAT:
            import nbformat

            nb = nbformat.read(str(self.NB_PATH), as_version=4)
            nbformat.validate(nb)

    def test_notebook_code_cells_parse_and_followed_by_markdown(self) -> None:
        raw = json.loads(self.NB_PATH.read_text(encoding="utf-8"))
        cells = raw["cells"]

        code_sources = []
        for idx, cell in enumerate(cells):
            cell_type = cell.get("cell_type")
            src = "".join(cell.get("source", [])) if isinstance(cell.get("source"), list) else str(cell.get("source", ""))
            if cell_type == "code":
                self.assertTrue(src.strip(), f"Code cell {idx} is empty")
                # Must parse cleanly as Python AST
                ast.parse(src, filename=f"cell_{idx}.py")
                code_sources.append(src)

                # ml-best-practices: every code cell MUST be followed by a Markdown analysis cell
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
                self.assertGreater(len(next_src.strip()), 50, f"Markdown analysis cell {idx + 1} is too short")

        self.assertGreaterEqual(len(code_sources), 10)
        # Concatenated notebook code must also parse cleanly
        full_code = "\n\n".join(code_sources)
        ast.parse(full_code, filename="full_notebook.py")

        # Verify mandatory Kaggle & paper invariants in notebook code
        required_snippets = [
            "/kaggle/input",
            "/kaggle/working/results",
            "Rescaling(1.0 / 255.0",
            "EfficientNetB0",
            "deep_features",
            "BatchNormalization",
            "layer.trainable = False",
            "StandardScaler",
            "fit_transform",
            "RandomForestClassifier",
            "SVC(",
            "probability=True",
            "bootstrap",
            "confusion_matrix",
            "roc_curve",
            "twinx",
        ]
        for snippet in required_snippets:
            self.assertIn(snippet, full_code, f"Notebook missing required snippet: {snippet}")

    def test_kernel_metadata_json_valid(self) -> None:
        self.assertTrue(self.META_PATH.is_file(), "notebooks/kernel-metadata.json missing")
        meta = json.loads(self.META_PATH.read_text(encoding="utf-8"))

        self.assertEqual(meta.get("code_file"), "brain_tumor_hybrid_kaggle.ipynb")
        self.assertEqual(meta.get("language"), "python")
        self.assertEqual(meta.get("kernel_type"), "notebook")
        self.assertIs(meta.get("enable_gpu"), True)
        self.assertIs(meta.get("enable_internet"), True)
        self.assertIn("ahmedhamada0/brain-tumor-detection", meta.get("dataset_sources", []))
        self.assertTrue((self.META_PATH.parent / meta["code_file"]).is_file())


# =============================================================================
# 7. Documentation Consistency Check (README.md & REPRODUCE.md)
# =============================================================================
class TestDocumentationConsistency(unittest.TestCase):
    """Verify every referenced repository file path and run_all.py CLI flag exists."""

    README_PATH = REPO_ROOT / "README.md"
    REPRODUCE_PATH = REPO_ROOT / "REPRODUCE.md"

    def test_docs_exist_and_contain_key_paper_benchmarks(self) -> None:
        self.assertTrue(self.README_PATH.is_file(), "README.md missing")
        self.assertTrue(self.REPRODUCE_PATH.is_file(), "REPRODUCE.md missing")

        readme = self.README_PATH.read_text(encoding="utf-8")
        reproduce = self.REPRODUCE_PATH.read_text(encoding="utf-8")

        for metric in ("99.00%", "96.67%", "98.60%", "98.33%", "1.10", "6.66", "190.64", "ahmedhamada0/brain-tumor-detection"):
            self.assertIn(metric, readme, f"README.md missing benchmark value/reference: {metric}")

        for token in ("ahmedhamada0/brain-tumor-detection", "/kaggle/working/results", "kernel-metadata.json", "StandardScaler"):
            self.assertIn(token, reproduce, f"REPRODUCE.md missing expected guidance: {token}")

    def test_referenced_repo_paths_exist(self) -> None:
        # Static repository files explicitly referenced in README.md and REPRODUCE.md
        expected_repo_files = [
            "README.md",
            "REPRODUCE.md",
            "requirements.txt",
            "config.py",
            "run_all.py",
            ".gitignore",
            "src/__init__.py",
            "src/data.py",
            "src/models.py",
            "src/hybrid.py",
            "src/evaluation.py",
            "notebooks/brain_tumor_hybrid_kaggle.ipynb",
            "notebooks/kernel-metadata.json",
            "tests/test_pipeline.py",
        ]
        for rel_path in expected_repo_files:
            self.assertTrue((REPO_ROOT / rel_path).is_file(), f"Missing repo file: {rel_path}")

        # Also extract any inline-code repo paths referenced in both docs and confirm they exist
        path_pattern = re.compile(
            r"`((?:src|notebooks|tests)/[A-Za-z0-9_.\-/]+\.(?:py|ipynb|json)|(?:README|REPRODUCE)\.md|requirements\.txt|config\.py|run_all\.py|\.gitignore)`"
        )
        for doc_path in (self.README_PATH, self.REPRODUCE_PATH):
            text = doc_path.read_text(encoding="utf-8")
            for match in path_pattern.findall(text):
                self.assertTrue(
                    (REPO_ROOT / match).is_file(),
                    f"Path `{match}` referenced in {doc_path.name} does not exist in repo",
                )

    def test_referenced_run_all_cli_flags_exist(self) -> None:
        # Inspect run_all.py's ArgumentParser flags via AST (works without heavy imports)
        run_all_src = (REPO_ROOT / "run_all.py").read_text(encoding="utf-8")
        defined_flags = set(re.findall(r'"(--[a-z0-9-]+)"', run_all_src))
        self.assertGreater(len(defined_flags), 5, "Failed to extract CLI flags from run_all.py")

        # Extract all `--flag` CLI references mentioned in README.md and REPRODUCE.md
        # (preceded by whitespace or backtick so shields.io URLs like `scikit--learn-1.x` don't match;
        # excluding third-party CLI flags like `kaggle ... --unzip` or `pip ... --upgrade`)
        ignore_non_run_all_flags = {"--unzip", "--upgrade", "--help"}
        flag_pattern = re.compile(r"(?:(?<=[\s`])|^)(--[a-z][a-z0-9-]*)")

        for doc_path in (self.README_PATH, self.REPRODUCE_PATH):
            text = doc_path.read_text(encoding="utf-8")
            doc_flags = set(flag_pattern.findall(text)) - ignore_non_run_all_flags
            unknown = doc_flags - defined_flags
            self.assertEqual(
                unknown,
                set(),
                f"{doc_path.name} references CLI flags not defined in run_all.py: {sorted(unknown)}",
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
