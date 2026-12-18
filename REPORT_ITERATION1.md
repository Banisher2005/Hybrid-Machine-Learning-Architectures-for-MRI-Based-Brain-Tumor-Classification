# A Comparative Evaluation of Deep Learning and Hybrid Machine Learning Architectures for MRI-Based Brain Tumor Classification — Iteration 1: Kaggle GPU Reconstruction & Verified Reproduction Report

**Tejasvin Kansal, Abhinav Kumar, Atharv Thombare, Krisheka Harikrishnan, Sowmya Natarajan, Harisudha Kuresan**
*SRM Institute of Science and Technology, Kattankulathur, Tamil Nadu, India 603203*

---

### Branch Snapshot Metadata

| Field | Value |
| :--- | :--- |
| Git branch | `Iteration1` (frozen backup of the working project, plus this report) |
| Base commit | `45d8d65` — *"Reconstruct BR35H brain tumor hybrid ML pipeline, Kaggle notebook, tests, and GPU results"* |
| Kaggle kernel | <https://www.kaggle.com/code/banisher/hybrid-ml-mri-brain-tumor-classification> |
| Kaggle kernel source | [`notebooks/brain_tumor_hybrid_kaggle.ipynb`](notebooks/brain_tumor_hybrid_kaggle.ipynb) (26 cells), pushed with [`notebooks/kernel-metadata.json`](notebooks/kernel-metadata.json) |
| Dataset | Kaggle `ahmedhamada0/brain-tumor-detection` (BR35H, *Brain Tumor Detection 2020*), mounted at `/kaggle/input/datasets/ahmedhamada0/brain-tumor-detection` |
| Runtime | Kaggle GPU kernel, 2 CUDA devices detected (`/physical_device:GPU:0`, `GPU:1`), TensorFlow 2.21.0, Keras 3.13.2, Python 3.13 |
| Canonical results | [`results/metrics_summary.json`](results/metrics_summary.json), [`results/metrics_summary.csv`](results/metrics_summary.csv), [`results/literature_comparison.csv`](results/literature_comparison.csv), [`results/slice_analysis_resolution.csv`](results/slice_analysis_resolution.csv), 17 figures in [`results/figures/`](results/figures/) |
| Automated verification | [`tests/test_pipeline.py`](tests/test_pipeline.py) — 22 / 22 tests passed |

> **Provenance rule for this report.** Every Iteration 1 number below is copied from `results/metrics_summary.json` / the `.csv` exports or from the Kaggle execution log (`hybrid-ml-mri-brain-tumor-classification.log`, kept locally and git-ignored). Every "Original Paper" number comes from the published manuscript (as also mirrored in `README.md`). Values that are *derived* (deltas, ratios, inferred counts) are marked as such.

---

## Abstract

*Abstract*—Accurate and fast binary classification of brain MRI scans (*Tumor* vs. *Healthy*) is a prerequisite for practical clinical decision support, yet end-to-end deep networks carry a training and refit cost that sits poorly with routine diagnostic hardware. This report documents **Iteration 1**, a complete, leak-audited Kaggle GPU reconstruction of the four architectures of our original study on the BR35H dataset (3,000 scans; 1,500 Healthy / 1,500 Tumor; stratified 80/20 split, 2,400 train / 600 test, seed 42): (1) a 4-block Custom CNN trained from scratch, (2) a two-phase fine-tuned EfficientNetB0, and two hybrids that truncate the fine-tuned EfficientNetB0 at its 1280-D global-average-pooling layer and classify the standardized embeddings with (3) a 100-tree Random Forest and (4) an RBF-kernel Support Vector Machine. On the held-out 600-scan test set, the proposed **Deep Features + SVM** hybrid achieved the best result: **99.33% accuracy (95% bootstrap CI [98.67, 99.83])**, **0.9933 precision, sensitivity, specificity and F1-score**, and **0.9998 ROC-AUC (95% CI [0.9996, 1.0000])**, with only 4 errors (2 FP, 2 FN). Fitting the SVM on the extracted embeddings took **5.79 s**, versus **186.62 s** to train the Custom CNN (97.50% accuracy) and **287.69 s** to fine-tune EfficientNetB0 end-to-end (98.83% accuracy). Iteration 1 reproduces, and on accuracy slightly exceeds, every headline figure of the original paper (99.00% → 99.33% for the proposed hybrid). It also shows that the paper's *1.00 precision* becomes a symmetric 0.9933 precision/recall operating point (four fewer missed tumors in exchange for two false alarms), and that the SVM fit time rises from 1.10 s to 5.79 s, which is consistent with the cost of `probability=True` Platt calibration. We close with a candid overfitting-risk audit (test-set-monitored early stopping, single holdout split, potential near-duplicate slices, a resolution–class confound, untuned classical heads) that defines the scope of Iteration 2.

*Index Terms*—Brain tumor classification, MRI, EfficientNetB0, deep feature extraction, support vector machine, random forest, hybrid machine learning, reproducibility, bootstrap confidence intervals.

---

## I. Introduction & Research Objective

### A. Clinical Motivation

Neurological malignancies pose a serious threat to patient survival, and timely, accurate reading of Magnetic Resonance Imaging (MRI) scans is a daily clinical need. Manual interpretation suffers from radiologist fatigue and inter-reader variability. Automated triage, which flags scans that probably contain a tumor, can shorten time-to-diagnosis and serve as a second reader [1], [3].

### B. The Deployment Bottleneck of End-to-End CNNs

Medical image analysis increasingly adapts large pre-trained networks [4], [5], [8], [9]. Such models are accurate, but they bring considerable compute, memory-bandwidth and retraining overhead that often does not match the hardware of standard diagnostic facilities. Every time new labelled data arrives, every time the operating point is recalibrated, or every time a site-specific model is needed, a monolithic network must be fine-tuned again end-to-end. Our original study [10]-style comparative framing asked whether this cost is *necessary* for high-accuracy binary tumor detection.

### C. Core Hypothesis — Decoupling Representation from Decision

The hypothesis under test is that **spatial representation learning** and **decision-boundary learning** can be decoupled. A convolutional backbone (EfficientNetB0 [8]) is fine-tuned once and then frozen as a *deep feature extractor*. A lightweight classical learner (RBF-SVM or Random Forest) is then trained on its 1280-D embeddings [11], [14]. If the hybrid matches or beats the end-to-end network while its classifier can be refit in seconds, the decision layer becomes cheap to retrain, recalibrate and audit, which suits resource-constrained clinical deployment.

### D. Objectives of Iteration 1

1. **Faithful reconstruction.** Rebuild the full four-model pipeline as a modular package (`config.py`, `src/`) and a self-contained Kaggle notebook. Keep the paper's architecture and hyperparameters exactly.
2. **Leak-free protocol.** Split before any fitting, scale features on the training set only, and fix a preprocessing-parity bug (Section II-D).
3. **Verified empirical record.** Run on a Kaggle GPU and report point estimates *with uncertainty* (1,000-resample bootstrap CIs), full confusion matrices, specificity, resolution-slice robustness and an error gallery. The paper did not report these.
4. **Head-to-head audit** against the original paper's Tables I–II, with exact deltas and causal explanations.
5. **Honest risk audit** to scope Iteration 2.

---

## II. Dataset Audit & Preprocessing Protocol

### A. The BR35H Dataset

The experiments use the public **BR35H — Brain Tumor Detection 2020** dataset (`ahmedhamada0/brain-tumor-detection`). It contains 2-D axial brain MRI slices in two folders, `no/` (Healthy, label 0) and `yes/` (Tumor, label 1). Dataset discovery (`src/data.py::discover_dataset_dir`) searches `/kaggle/input` breadth-first for sibling `no/` + `yes/` folders (case-insensitive). It falls back to `./Dataset` or a safely extracted `./Dataset.zip`, with a Zip-Slip guard.

### B. Integrity Audit (Kaggle run)

A file-by-file audit ran over every image before any modelling:

| Audit item | Result |
| :--- | :--- |
| Image files discovered | 3,000 |
| Total valid MRI scans loaded | **3,000** |
| Unreadable / corrupt files | **0** |
| Class balance | Healthy **1,500 (50.00%)** / Tumor **1,500 (50.00%)** |
| Native channels — Healthy | 29 × 1-channel, 1,468 × 3-channel, 3 × 4-channel (RGBA) |
| Native channels — Tumor | 76 × 1-channel, 1,424 × 3-channel, 0 × 4-channel |
| Native spatial resolution | Highly heterogeneous: from ~150 px to ~1,900 px wide and ~170 px to ~1,430 px tall, most scans between ~200 and ~400 px per side (Fig. 1, centre). |

Images are decoded with `cv2.imdecode` on a raw byte buffer, which is robust to non-ASCII paths. Grayscale, BGR and BGRA inputs are normalized to 3-channel RGB. Any image that fails to decode is logged and excluded (none failed).

![EDA Class & Resolution](results/figures/eda_class_and_resolution.png)

*Fig. 1. BR35H exploratory data analysis: perfectly balanced class distribution (left), native width × height scatter by class against the 224-px target (centre), and native image area distribution in megapixels (right). The heterogeneous native resolutions motivate the resolution-slice robustness audit in Section IV-F.*

![Sample MRI Scans](results/figures/eda_sample_mri_grid.png)

*Fig. 2. Representative Healthy (top) and Tumor (bottom) MRI slices from BR35H, annotated with native resolution. The dataset mixes acquisition sequences (T1, T2, FLAIR-like contrast) and framing.*

### C. Stratified Split

All images are resized to **224 × 224 × 3** with `cv2.INTER_AREA`, stacked as `float32`, and split **once**, before any model or scaler is fit:

```python
train_test_split(X, y, file_paths, test_size=0.20, random_state=42, stratify=y)
```

| Split verification (Kaggle log) | Value |
| :--- | :--- |
| Image load & resize time | 9.85 s |
| `X_train` shape / dtype | `(2400, 224, 224, 3)` / `float32` (1.45 GB) |
| `X_test` shape / dtype | `(600, 224, 224, 3)` / `float32` (0.36 GB) |
| Train class balance | Healthy 1,200 (50.0%) / Tumor 1,200 (50.0%) |
| Test class balance | Healthy 300 (50.0%) / Tumor 300 (50.0%) |
| Pixel range (train) | `[0.0, 255.0]` (raw range preserved) |
| File-path overlap train ∩ test | **0 files (PASSED)** |

The raw unsplit arrays are deleted immediately after splitting (`del X, y; gc.collect()`) to limit peak RAM on the Kaggle VM.

### D. Critical Preprocessing-Parity Fix

A common silent failure in Keras transfer-learning pipelines is **double normalization**. `tf.keras.applications.EfficientNetB0` embeds its own `Rescaling` + `Normalization` preprocessing and expects **raw `[0, 255]` pixels**. Dividing by 255 outside the model therefore feeds the backbone near-black images and degrades accuracy severely. Iteration 1 enforces the paper's intent of *mathematical equivalence between models* as follows:

| Model | Input to `model.fit` | Where normalization happens |
| :--- | :--- | :--- |
| Custom CNN | raw `float32` in `[0, 255]` | Explicit in-graph `layers.Rescaling(1.0 / 255.0, name="rescale_0_1")` as the first layer |
| EfficientNetB0 (and the hybrids' extractor) | raw `float32` in `[0, 255]` | EfficientNetB0's built-in preprocessing layers (ImageNet statistics) |

Global `/255` scaling is **intentionally never applied in the data loader** (`src/data.py`). Both training functions log a warning if `max(X_train) ≤ 1.0`, which guards against regressions. Keeping normalization inside each graph also means a saved `.keras` model takes the same raw input at inference time as it did in training.

---

## III. Methodology & Architecture Specifications

```mermaid
flowchart LR
    A["BR35H MRI (3,000 scans)"] --> B["Audit + RGB + resize 224x224, float32 [0,255]"]
    B --> C["Stratified 80/20 split (seed 42)"]
    C --> M1["Model 1: Custom CNN (Rescaling 1/255 in-graph)"]
    C --> M2["Model 2: EfficientNetB0 two-phase fine-tuning"]
    M2 --> F["Truncate at deep_features (GAP) - 1280-D embeddings"]
    F --> S["StandardScaler fit on train embeddings only"]
    S --> M3["Model 3: Random Forest (100 trees)"]
    S --> M4["Model 4: RBF-SVM, probability=True"]
    M1 --> E["Evaluation: metrics + 1,000x bootstrap CIs, ROC, CM, slices, errors"]
    M2 --> E
    M3 --> E
    M4 --> E
```

### A. Model 1 — Custom CNN Baseline (from scratch)

Built with the Keras Functional API (`src/models.py::build_custom_cnn`):

| # | Layer | Output shape | Parameters |
| :---: | :--- | :--- | ---: |
| 0 | `Input` (`mri_input`) | 224 × 224 × 3 | 0 |
| 1 | `Rescaling(1/255)` (`rescale_0_1`) | 224 × 224 × 3 | 0 |
| 2 | `Conv2D(32, 3×3, same, ReLU)` → `BatchNorm` → `MaxPool(2×2)` | 112 × 112 × 32 | 896 + 128 |
| 3 | `Conv2D(64, 3×3, same, ReLU)` → `BatchNorm` → `MaxPool(2×2)` | 56 × 56 × 64 | 18,496 + 256 |
| 4 | `Conv2D(128, 3×3, same, ReLU)` → `BatchNorm` → `MaxPool(2×2)` | 28 × 28 × 128 | 73,856 + 512 |
| 5 | `Conv2D(256, 3×3, same, ReLU)` → `BatchNorm` → `MaxPool(2×2)` | 14 × 14 × 256 | 295,168 + 1,024 |
| 6 | `GlobalAveragePooling2D` | 256 | 0 |
| 7 | `Dense(128, ReLU)` (`fc_128`) | 128 | 32,896 |
| 8 | `Dropout(0.5)` | 128 | 0 |
| 9 | `Dense(1, Sigmoid)` (`output`) | 1 | 129 |
| | **Total** (analytically computed) | | **423,361** (422,401 trainable; 960 BN moving statistics) |

Optimization: Adam (`lr = 1e-3`), binary cross-entropy, batch size 32, up to 30 epochs, `EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)` and `ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6)`.

> *Note on nomenclature.* The paper refers to an "8-block / 8-layer" Custom CNN while describing four convolutional blocks. The implementation follows the described topology: four Conv–BN–Pool blocks plus a GAP + Dense + Dropout + Dense head.

### B. Model 2 — EfficientNetB0, Two-Phase Transfer Learning

Functional API (`src/models.py::build_efficientnet_b0`):

```text
Input(224, 224, 3) [raw 0..255]
  → EfficientNetB0(weights="imagenet", include_top=False)   # built-in preprocessing; 7 × 7 × 1280 output; ≈4.05 M params
  → GlobalAveragePooling2D(name="deep_features")            # 1280-D embedding (hybrid tap point)
  → Dense(128, ReLU, name="head_dense")                     # 163,968 params
  → Dropout(0.5, name="head_dropout")
  → Dense(1, Sigmoid, name="output")                        # 129 params
```

| Phase | Backbone state | Optimizer / LR | Epochs (requested → run) | Callbacks |
| :--- | :--- | :--- | :--- | :--- |
| **Phase 1 — head warm-up** | Fully frozen (`eff_base.trainable = False`, called with `training=False`) | Adam, `1e-3` | 10 → 10 | none |
| **Phase 2 — fine-tuning** | Unfrozen **except all 49 `BatchNormalization` layers**, which stay frozen (`unfreeze_backbone_except_bn`) | Adam, `1e-5` (re-compiled) | 15 → 15 | EarlyStopping (patience 5, restore best) + ReduceLROnPlateau (×0.5, patience 2) |

Freezing BatchNormalization during fine-tuning keeps the ImageNet running mean/variance intact. With small (32-image) medical batches, re-estimating these statistics causes destructive covariate shift. The backbone is also invoked with `training=False`, so its BN layers stay in inference mode even after unfreezing.

### C. Model 3 — Hybrid Deep Features + Random Forest

1. **Feature extractor.** `keras.Model(inputs=effnet.input, outputs=effnet.get_layer("deep_features").output)` truncates the *fine-tuned* Model 2 at its GAP layer and yields **1280-D** vectors. Extracting train + test embeddings took **18.98 s** in total (3,000 images; ≈6.3 ms/image, derived).
2. **Leak-free standardization.** `StandardScaler().fit_transform(X_train_features)` is fitted on the 2,400 training embeddings **only**. The same fitted scaler then only `transform`s the test embeddings. The Kaggle log confirms the expected signature: train scaled mean/std = `0.000000 / 1.000000`, test = `0.0002 / 1.0066`. The test set is not exactly unit-variance, which is direct evidence that it never influenced the scaler. A dedicated unit test (`test_scale_features_fits_strictly_on_train_only`) asserts this.
3. **Classifier.** `RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)`, otherwise scikit-learn defaults (unlimited depth, `max_features="sqrt"`).

### D. Model 4 — Hybrid Deep Features + RBF-SVM (Proposed)

The same standardized 1280-D embeddings feed `SVC(kernel="rbf", C=1.0, gamma="scale", probability=True, random_state=42)`. `probability=True` makes libsvm run an **internal 5-fold cross-validated Platt scaling**, which yields calibrated posteriors for ROC-AUC and the bootstrap AUC CI. Its timing consequences are discussed in Section IV-G.

### E. Training & Evaluation Hyperparameters (`results/metrics_summary.json → config`)

| Hyperparameter | Value | Hyperparameter | Value |
| :--- | :---: | :--- | :---: |
| `seed` | 42 | `eff_phase1_epochs` | 10 |
| `img_size` | 224 | `eff_phase1_lr` | 1e-3 |
| `test_size` | 0.2 | `eff_phase2_epochs` | 15 |
| `batch_size` | 32 | `eff_phase2_lr` | 1e-5 |
| `cnn_epochs` | 30 | `early_stopping_patience` | 5 |
| `cnn_lr` | 1e-3 | `rf_n_estimators` | 100 |
| `bootstrap_iterations` | 1,000 | `smoke_test` | `false` |
| `n_train` / `n_test` | 2,400 / 600 | `feature_extraction_time_sec` | 18.98 |

Fixed by `config.py::PipelineConfig` (not exported to JSON): `reduce_lr_patience = 2`, `reduce_lr_factor = 0.5`, `min_lr = 1e-6`, `svm_kernel = "rbf"`, `svm_c = 1.0`, `figure_dpi = 300`. Reproducibility: `PYTHONHASHSEED`, Python `random`, NumPy, TensorFlow and `keras.utils.set_random_seed` are all pinned to 42. GPU cuDNN kernels may still introduce small run-to-run floating-point variance.

### F. Evaluation Protocol

Each model is scored on the same 600 locked test scans. A sigmoid or posterior threshold of 0.5 gives the hard labels. The reported metrics, with **Tumor = positive class**, are accuracy, precision (PPV), sensitivity (recall, TPR), specificity (TNR), F1-score, ROC-AUC and the confusion matrix. Uncertainty comes from **non-parametric percentile bootstrap 95% CIs over 1,000 test-set resamples** (2.5th / 97.5th percentiles; resamples with a single class are skipped for AUC). On 600 scans, one misclassification moves accuracy by **0.17 pp**, so CIs are essential when models are separated by fractions of a percent. Training time is wall-clock `time.perf_counter()` around `fit` (both phases for EfficientNetB0; classifier fit only for the hybrids).

---

## IV. Empirical Results & Discussion

### A. Table I — Comparative Performance on the 600-Scan Held-Out Test Set (Iteration 1, Kaggle GPU)

| Model | Accuracy (%) | Acc. 95% CI (%) | Precision | Sensitivity (Recall) | Specificity | F1-Score | ROC-AUC | AUC 95% CI | TN | FP | FN | TP | Training Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Custom CNN (Baseline) | 97.50 | [96.33, 98.67] | 0.9703 | 0.9800 | 0.9700 | 0.9751 | 0.9947 | [0.9870, 0.9990] | 291 | 9 | 6 | 294 | 186.62 |
| EfficientNetB0 (End-to-End) | 98.83 | [98.00, 99.67] | 0.9867 | 0.9900 | 0.9867 | 0.9884 | **0.9999** | [0.9996, 1.0000] | 296 | 4 | 3 | 297 | 287.69 |
| Deep Features + Random Forest | 99.17 | [98.50, 99.83] | 0.9900 | **0.9933** | 0.9900 | 0.9917 | 0.9992 | [0.9978, 1.0000] | 297 | 3 | 2 | 298 | **3.28** |
| **Deep Features + SVM (Proposed)** | **99.33** | **[98.67, 99.83]** | **0.9933** | **0.9933** | **0.9933** | **0.9933** | 0.9998 | [0.9996, 1.0000] | **298** | **2** | **2** | **298** | 5.79 |

*Hybrid training times measure classical classifier fitting on the pre-extracted 1280-D embeddings. They exclude the one-off EfficientNetB0 fine-tuning (287.69 s) and the feature extraction (18.98 s), which the two hybrids share.*

**Headline observations.**

1. **Monotonic ranking reproduced.** Accuracy rises Custom CNN (97.50%) → EfficientNetB0 (98.83%) → Hybrid RF (99.17%) → **Hybrid SVM (99.33%)**. This is the paper's ranking, with the paper's RF/EfficientNetB0 order inverted (see Table II).
2. **Hybrid heads add accuracy on top of the very backbone they reuse.** Both classical heads beat the end-to-end Dense-128 sigmoid head that sits on the *same* fine-tuned embeddings (4 and 3 errors vs. 7). The RBF/tree decision boundaries extract slightly more from the embedding space than the network's own head.
3. **Statistical humility.** The three transfer-learning models have overlapping 95% accuracy CIs ([98.00, 99.67], [98.50, 99.83], [98.67, 99.83]). The 0.50 pp gap between the SVM hybrid and EfficientNetB0 equals **3 scans out of 600**, so on a single 600-scan holdout it is *suggestive, not statistically established*. Only the Custom CNN is clearly separated at the AUC level: its AUC CI upper bound of 0.9990 lies below the lower bounds of 0.9996 for EfficientNetB0 and the SVM.
4. **Ranking/threshold metrics vs. accuracy.** EfficientNetB0 has the highest ROC-AUC (0.9999) despite lower accuracy than both hybrids. Its *ranking* of scans is near-perfect, but its default 0.5 threshold is slightly sub-optimal. The SVM wins at the operating point actually deployed.

### B. Model 1 — Custom CNN Baseline

![Custom CNN training history](results/figures/history_custom_cnn.png)

*Fig. 3. Custom CNN accuracy (left) and binary cross-entropy (right) over 28 epochs. Early stopping triggered at epoch 28 and restored the best-`val_loss` weights from epoch 23.*

The from-scratch CNN reached **97.50%** accuracy (TN 291 / FP 9 / FN 6 / TP 294; precision 0.9703, recall 0.9800, specificity 0.9700) in **186.62 s**. The training dynamics from the Kaggle log show three distinct regimes:

* **Epochs 1–3: BatchNorm warm-up instability.** Validation accuracy is pinned at **0.5000** (every test scan predicted as one class), and validation loss climbs from 0.739 to a peak of **1.906** while training accuracy rises from 0.75 to 0.83. This is the classic signature of BN running statistics that have not yet converged under a high initial learning rate. `ReduceLROnPlateau` halved the LR at epoch 3.
* **Epochs 4–15: noisy convergence.** Validation accuracy oscillates strongly (0.557 → 0.682 → 0.648 → … → 0.943 → 0.833 → 0.903) under successive LR halvings (5e-4 at ep. 3, 2.5e-4 at ep. 7, 1.25e-4 at ep. 15).
* **Epochs 16–28: memorization plateau.** Validation accuracy stabilizes at 0.965–0.977 while training accuracy saturates at **1.0000** (epochs 27–28) and training loss falls to **0.0064**. Validation loss bottoms out at **0.0841** (epoch 23) and then drifts up slightly. At epoch 28 the loss gap is ≈13× (0.0064 vs 0.0858) and the accuracy gap ≈2.5 pp. This is textbook mild overfitting of a ~423K-parameter network trained on 2,400 images with no data augmentation and no weight decay.

Clinically, the CNN's dominant failure mode is **false positives** (9 FP vs 6 FN). The paper reported the same precision bottleneck (precision 0.95 vs recall 0.98). Without prior visual knowledge, the network maps some benign high-contrast textures to the tumor class.

### C. Model 2 — EfficientNetB0 (End-to-End, Two-Phase)

![EfficientNetB0 training history](results/figures/history_efficientnetb0.png)

*Fig. 4. EfficientNetB0 accuracy (left) and loss (right) across Phase 1 (epochs 1–10, frozen backbone) and Phase 2 (epochs 11–25, BN-frozen fine-tuning; the dashed line marks the phase boundary).*

Transfer learning raised accuracy to **98.83%** (TN 296 / FP 4 / FN 3 / TP 297) with the best ranking quality of any model (**ROC-AUC 0.9999**, CI [0.9996, 1.0000]). The total wall-clock time across both phases was **287.69 s**: from log timestamps, ≈80 s for Phase 1 and ≈208 s for Phase 2 (derived). The first epoch of each phase includes graph compilation (45 s and 76 s respectively).

* **Phase 1 (frozen backbone).** ImageNet features alone are already highly discriminative: validation accuracy is 0.948 after a single epoch and **0.985** by epoch 9. Validation accuracy exceeds training accuracy in early epochs because the 0.5 dropout is active only in training.
* **Phase 2 (fine-tuning at 1e-5, 49 BN layers frozen).** Validation loss falls steadily from 0.0336 to **0.0166** (epoch 15 of Phase 2, restored as best). Validation accuracy plateaus at **0.9917** for most of the phase and ends at **0.9883**. LR reductions happened at Phase-2 epochs 9 (→5e-6) and 13 (→2.5e-6). Training accuracy reaches 0.9992–0.9996 with training loss 0.0034, so the backbone nearly interpolates the training set. The train/val gap remains far smaller than the Custom CNN's (0.0034 vs 0.0166 loss).
* **Selection-criterion caveat.** Early stopping restores weights by `val_loss`. Here the minimum-loss epoch (val acc 0.9883) is *not* the maximum-accuracy epoch (0.9917). The reported 98.83% is therefore not cherry-picked for accuracy. The validation set used for this monitoring is, however, the test set (Section V-A).

### D. Model 3 — Hybrid Deep Features + Random Forest

Feeding the standardized fine-tuned embeddings to a 100-tree Random Forest gave **99.17%** accuracy (TN 297 / FP 3 / FN 2 / TP 298; sensitivity **0.9933**, specificity 0.9900, ROC-AUC 0.9992). The classifier fit in **3.28 s**, the fastest of all four models and **56.9× faster** than training the Custom CNN (derived). The RF is parallelized across the Kaggle VM's CPU cores (`n_jobs=-1`). Its ROC-AUC (0.9992) is the lowest of the three transfer-learning models, and its AUC CI ([0.9978, 1.0000]) is the widest. Averaging 100 trees' votes gives coarser, step-shaped posteriors that rank borderline scans less smoothly than SVM/Platt or sigmoid scores. The axis-aligned splits approximate the curved class boundary in 1280-D with staircase segments. Even so, the RF commits fewer errors at threshold 0.5 (5) than the end-to-end network (7).

### E. Model 4 — Hybrid Deep Features + RBF-SVM (Proposed)

The proposed hybrid is the best model at the deployed operating point: **99.33%** accuracy (CI [98.67, 99.83]), **0.9933** precision = sensitivity = specificity = F1, **ROC-AUC 0.9998** (CI [0.9996, 1.0000]), and only **4 errors in 600 scans (2 FP, 2 FN)**. The classifier fit took **5.79 s**, which is **32.2× faster** than the Custom CNN (186.62 s) and **49.7× faster** than end-to-end EfficientNetB0 fine-tuning (287.69 s) (derived ratios).

![Confusion matrices for all four models](results/figures/confusion_matrices_grid.png)

*Fig. 5. Test-set confusion matrices (n = 600) for all four architectures. Errors fall from 15 (Custom CNN) to 7 (EfficientNetB0), 5 (Hybrid RF) and 4 (Hybrid SVM).*

![Combined ROC curves](results/figures/roc_curves_combined.png)

*Fig. 6. Combined ROC curves. The three transfer-learning models hug the top-left corner (AUC ≥ 0.9992). The Custom CNN (AUC 0.9947) is visibly separated.*

![Accuracy vs compute time](results/figures/accuracy_vs_compute_time.png)

*Fig. 7. Accuracy (bars) vs. training/fit time (line). The hybrids reach the highest accuracy at roughly 2% of the end-to-end training time.*

![Deep feature PCA](results/figures/deep_features_pca.png)

*Fig. 8. 2-D PCA projection of the 600 standardized 1280-D test embeddings (PC1 6.9%, PC2 5.5% explained variance).*

**Why the RBF-SVM works.** Fig. 8 shows that even a *linear* 2-D projection capturing just 12.4% of embedding variance separates Healthy from Tumor largely along PC1, with a narrow overlap band near PC1 ≈ 0. Fine-tuning has organized the embedding space so that the classes are close to separable. The remaining overlap lives in the other ~87.6% of variance. There, a smooth radial-basis kernel can trace a maximum-margin boundary that is tighter than the network's Dense-128 head or the RF's axis-aligned cuts. Features are standardized and `gamma="scale"`, so the RBF bandwidth adapts to the 1280-D feature variance without tuning.

**Amortized-cost perspective (candid).** The "5.79 s vs 287.69 s" comparison measures the cost of **(re)fitting the decision layer**. Building the hybrid from scratch still requires the shared backbone fine-tuning (287.69 s) plus extraction (18.98 s), for a total of ≈312.5 s (derived). The practical deployment advantage is that, once the extractor exists, the classifier can be retrained, recalibrated, re-thresholded or swapped in seconds on a CPU. Any equivalent change to the end-to-end model requires GPU fine-tuning.

### F. Resolution-Slice Robustness & Error Analysis

#### F.1 Table — Accuracy (%) by Native Spatial Resolution Tertile (`results/slice_analysis_resolution.csv`)

Test scans were split into tertiles by native megapixels (rank-based `pd.qcut`, q = 3; 200 scans each):

| Native Resolution Slice | Test Scans (n) | Tumor Rate (%) | Custom CNN | EfficientNetB0 | Deep Feat. + RF | Deep Feat. + SVM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Low-Res (Bottom 33%) | 200 | 21.0 | 97.5 | **100.0** | **100.0** | **100.0** |
| Mid-Res (Middle 33%) | 200 | 71.5 | 97.5 | 98.0 | 98.0 | **99.0** |
| High-Res (Top 33%) | 200 | 57.5 | 97.5 | 98.5 | **99.5** | 99.0 |

**Findings.**

* **Accuracy is at least 97.5% in every slice for every model.** No model collapses on low- or high-resolution scans after uniform 224 × 224 `INTER_AREA` resampling. The Custom CNN is uniformly 97.5% across slices.
* **The transfer-learning models are perfect on the low-resolution tertile** and put all their errors into the mid- and high-resolution tertiles.
* **⚠ Resolution–class confound.** Tumor prevalence is very uneven across tertiles: **21.0%** in the low-resolution bin vs **71.5%** in the mid-resolution bin. Native resolution therefore correlates with the label in BR35H. Images are resized to a common size, but resampling leaves traces (interpolation smoothness, text overlays, framing) that a model could exploit as a *shortcut*. The perfect low-resolution accuracy, on a bin that is 79% Healthy, is consistent with genuine pathology recognition *and* with partial shortcut use. Iteration 1 cannot tell these apart. This is an explicit target for Grad-CAM verification in Iteration 2.

#### F.2 Misclassified Scans — Proposed Hybrid SVM

![Error analysis gallery](results/figures/error_analysis_misclassified.png)

*Fig. 9. All four test-set errors of the Deep Features + SVM model, with native resolution, SVM tumor posterior, and how many of the 4 models missed each scan.*

| Error | File (native px) | SVM P(Tumor) | Missed by | Qualitative observation |
| :--- | :--- | :---: | :---: | :--- |
| False Negative | `y1358.jpg` (369 × 419) | 0.284 | 3 / 4 | FLAIR-like slice with a conspicuous, well-circumscribed hyperintense frontal mass. This is a *visually obvious* lesion that 3 of 4 models still miss, which is precisely the case explainability must investigate. |
| False Negative | `y1382.jpg` (300 × 258) | 0.049 | **4 / 4** | T2-weighted slice with a moderately hyperintense parieto-occipital lesion of similar texture to the surrounding gyri. It is confidently missed by every model. |
| False Positive | `no382.jpg` (630 × 614) | 0.676 | **4 / 4** | T1-weighted slice (with scanner overlay text) showing a large, sharply marginated hypointense occipital region. All models call it Tumor. The visible abnormality raises the possibility of a non-neoplastic lesion (e.g., cyst) or label noise and warrants radiologist review. |
| False Positive | `no484.jpg` (236 × 243) | 0.500 | 2 / 4 | T2-weighted slice with prominent ventricles/CSF signal. The posterior sits *exactly at* the 0.5 decision threshold, so it is a pure threshold-boundary case. |

Across the whole test set, **6 scans were missed by ≥ 2 models**. Errors concentrate on a small, shared set of intrinsically hard or ambiguous scans rather than being model-specific noise. Two of the four SVM errors are missed by *all* architectures. This points to label noise and genuine visual ambiguity, not classifier deficiency, as the residual error floor at ~99%.

### G. Table II — Head-to-Head: Original Paper vs. Iteration 1 Kaggle GPU Reproduction

Δ = Iteration 1 − Paper (derived). Paper values are from the manuscript's Table I and text; paper ROC-AUC values are as recorded in `README.md` (the manuscript text reports the SVM AUC as "approaching unity (0.999)").

| Model | Metric | Original Paper | Iteration 1 (Kaggle GPU) | Δ |
| :--- | :--- | :---: | :---: | :---: |
| **Custom CNN** | Accuracy (%) | 96.67 | 97.50 | **+0.83 pp** |
| | Precision | 0.95 | 0.9703 | +0.0203 |
| | Recall | 0.98 | 0.9800 | ±0.0000 |
| | F1-Score | 0.97 | 0.9751 | +0.0051 |
| | ROC-AUC | 0.9927 | 0.9947 | +0.0020 |
| | Training time (s) | 190.64 | 186.62 | −4.02 (−2.1%) |
| **EfficientNetB0** | Accuracy (%) | 98.60 | 98.83 | **+0.23 pp** |
| | Precision | 0.98 | 0.9867 | +0.0067 |
| | Recall | 0.98 | 0.9900 | +0.0100 |
| | F1-Score | 0.98 | 0.9884 | +0.0084 |
| | ROC-AUC | 1.0000 | 0.9999 | −0.0001 |
| | Training time (s) | ~350 | 287.69 | ≈ −62.3 (≈ −17.8%) |
| **Deep Feat. + RF** | Accuracy (%) | 98.33 | 99.17 | **+0.84 pp** |
| | Precision | 0.99 | 0.9900 | ±0.0000 |
| | Recall | 0.98 | 0.9933 | +0.0133 |
| | F1-Score | 0.98 | 0.9917 | +0.0117 |
| | ROC-AUC | 0.9991 | 0.9992 | +0.0001 |
| | Classifier fit (s) | 6.66 | 3.28 | −3.38 (−50.8%) |
| **Deep Feat. + SVM (Proposed)** | Accuracy (%) | 99.00 | **99.33** | **+0.33 pp** |
| | Precision | **1.00** | 0.9933 | **−0.0067** |
| | Recall | 0.98 | **0.9933** | **+0.0133** |
| | F1-Score | 0.99 | 0.9933 | +0.0033 |
| | ROC-AUC | 0.9997 | 0.9998 | +0.0001 |
| | Classifier fit (s) | 1.10 | 5.79 | **+4.69 (5.26×)** |

**Interpretation of the deltas.**

1. **Every accuracy reproduced or exceeded.** All four models land at or above their published accuracy (+0.23 to +0.84 pp). All paper values except the Custom CNN's fall inside or near Iteration 1's 95% bootstrap CIs. The Custom CNN's 96.67% sits just above its CI lower bound of 96.33%. This is a *successful reproduction*. The small upward shifts are within the variance expected from a different GPU, cuDNN, TF/Keras version (TF 2.21 / Keras 3.13) and the corrected preprocessing parity.
2. **One ordering change.** In the paper, EfficientNetB0 (98.60%) beat the RF hybrid (98.33%). In Iteration 1 both hybrids beat the end-to-end network, which *strengthens* the paper's central claim that classical heads on deep features outperform the monolithic network.
3. **The SVM precision/recall trade-off.** The paper's SVM reported precision 1.00 / recall 0.98 at 99.00% accuracy. With 300 tumor scans this implies ≈5–6 false negatives and 0–1 false positives (derived from the rounded metrics). Iteration 1 reaches a **symmetric** operating point, 2 FP / 2 FN. Clinically this is the **more desirable** trade: roughly **3–4 fewer missed tumors** in exchange for 1–2 additional false alarms, and a missed tumor (FN) is far costlier than a false alarm, which is resolved by radiologist review. The "zero false positives" claim was therefore a property of one particular run and threshold, not a structural guarantee of the RBF-SVM. Iteration 1's FP scan `no382.jpg` is called Tumor by all four models (Section IV-F.2).
4. **Why the SVM fit time rose from 1.10 s to 5.79 s: `probability=True` Platt calibration.** With `probability=True`, scikit-learn's libsvm backend does not fit one SVM. It runs an internal **5-fold cross-validation** (5 additional SVM fits on 4/5 of the data) to learn the Platt sigmoid that maps decision values to posteriors, then fits the final SVM, for about **6 SVM fits in total**. The observed **5.26×** ratio sits in the range expected for that extra work. The 1.10 s paper timing is consistent with a decision-function-only fit (`probability=False`) and/or a faster CPU; libsvm's `SVC` is single-threaded, so it gets no benefit from Kaggle's multiple vCPUs. Iteration 1 keeps `probability=True` deliberately, because it provides the calibrated scores behind the ROC-AUC (0.9998) and its bootstrap CI. For a latency-critical deployment, the decision function alone could be fit and used for ranking. The RF shows the reverse effect (6.66 s → 3.28 s) because `n_jobs=-1` parallelizes tree construction across the Kaggle CPU cores.
5. **Arithmetic note on the paper's EfficientNetB0 accuracy.** On a 600-scan test set, achievable accuracies move in steps of 1/600 (98.50% = 591/600, 98.67% = 592/600). The published **98.60%** does not correspond to an integer number of correct scans. It was probably rounded from a different run or an averaged value. Iteration 1's 98.83% (593/600) is an exact count.

### H. Table III — Comparison with Existing Literature (`results/literature_comparison.csv`)

| Study / Architecture | Methodology | Paper Benchmark Accuracy (%) | Iteration 1 Live Run Accuracy (%) |
| :--- | :--- | :---: | :---: |
| Kurup et al. [19] | Conventional CNN | 92.60 | — |
| Badža & Barjaktarović [3] | Deep CNN | 94.00 | — |
| Rashmi et al. [20] | Hybrid CNN with morphological features | 96.50 | — |
| Proposed Study | Custom CNN (Baseline) | 96.67 | **97.50** |
| **Proposed Study** | **Deep Features + SVM (Optimal)** | **99.00** | **99.33** |

> *Citation-index note.* `results/literature_comparison.csv` (generated by the notebook) labels these works `[18]`, `[1]` and `[14]`. This report uses the reference numbering of the published manuscript (Kurup = [19], Badža = [3], Rashmi = [20]), which matches Section VII. The CSV is left unmodified to keep `Iteration1` an exact backup.

The Iteration 1 Custom CNN (97.50%) exceeds all three prior works. The proposed hybrid (99.33%) improves on the strongest prior hybrid, Rashmi et al. (96.50%), by **+2.83 pp** (derived). The prior works used different datasets, splits and protocols, so Table III gives *context*, not a controlled comparison.

---

## V. Limitations, Overfitting Risk Audit & Roadmap for Iteration 2

Iteration 1 reproduces the paper faithfully, including the paper's protocol. Several properties of that protocol can **inflate** the measured ~99% and must be addressed before any clinical claim:

### A. Test Set Used as the Validation Set (most important)

Following the paper's "locked testing **and validation** set" wording, all three `model.fit` calls pass `validation_data=(X_test, y_test)` (`src/models.py`; notebook). As a result, **EarlyStopping (`restore_best_weights`) and ReduceLROnPlateau are driven by test-set loss**. The test set therefore selected the restored epoch (Custom CNN: epoch 23 of 28; EfficientNetB0: Phase-2 epoch 15) and shaped the LR schedule. The hybrids inherit this through the shared extractor. The effect is probably small (selection over a few dozen epochs, criterion is loss not accuracy), but the 600 test scans are **not strictly unseen**. *Iteration 2:* carve a validation split out of the 2,400 training scans (or use CV folds) for all callbacks and model selection, and touch the test set exactly once.

### B. Single Holdout Split, No Cross-Validation

All conclusions rest on one seed-42 80/20 split. The 95% CIs capture *test-sampling* uncertainty but not *training/split* variance. The three transfer models' CIs overlap, and the SVM vs. EfficientNetB0 gap is 3 scans. *Iteration 2:* keep the locked split for apples-to-apples comparison with the paper and Iteration 1. Add **5-fold stratified cross-validation on `X_train` only** for tuning and model selection, plus paired significance testing (McNemar's test; paired bootstrap of Δ-accuracy).

### C. Potential Near-Duplicate MRI Slices in BR35H

BR35H is an aggregated web-sourced collection. Adjacent slices from the same patient, re-exports at different resolutions, or flipped/cropped copies may appear in both splits. The Iteration 1 overlap check compares **file paths only (0 overlaps)**. It does not compare image *content*. Near-duplicate leakage would let the models partly recognize memorized scans rather than generalize. *Iteration 2:* run exact (MD5) and perceptual (dHash) duplicate audits, and report a **deduplicated / group-aware test split** alongside the locked split.

### D. Resolution–Class Confound (shortcut-learning risk)

Section IV-F showed tumor prevalence of 21.0% / 71.5% / 57.5% across resolution tertiles. Acquisition and export artifacts correlated with the label are a known shortcut route in medical imaging. *Iteration 2:* Grad-CAM verification and resolution-stratified reporting on the deduplicated split.

### E. Observed Overfitting Signals & Missing Regularization

* Custom CNN: train accuracy 1.0000 and train loss 0.0064 vs val loss 0.0858 (≈13×); unstable epochs 1–15.
* EfficientNetB0: train loss 0.0034 vs val loss 0.0166; train accuracy ≈0.9996.
* The pipeline has **no training-time data augmentation, no weight decay / L2, no label smoothing**. Dropout(0.5) in the heads and frozen BN are the only regularizers.
* *Iteration 2:* MRI-safe augmentation applied only during training (horizontal flip, small rotation/zoom/contrast; no vertical flips or extreme warps), AdamW with weight decay, label smoothing, L2 on the head, and a train / CV-OOF / test **generalization-gap table**.

### F. No Calibration Metrics, No Spatial Explainability

ROC-AUC measures ranking, not probability correctness. The SVM's Platt posteriors and the networks' sigmoids are never assessed for calibration, and one error sits at P = 0.500 exactly. No saliency evidence shows that the models attend to tumor tissue rather than skull edges, overlays or framing; the obvious-lesion FN `y1358.jpg` makes this urgent. *Iteration 2:* Brier score, Expected Calibration Error (ECE), reliability diagrams, and **Grad-CAM** overlays on TP/TN/FP/FN cases.

### G. Untuned Classical Heads

The RBF-SVM uses scikit-learn defaults (`C = 1.0`, `gamma = "scale"`). The RF uses unlimited depth and default `max_features`/`min_samples_leaf`. The "hybrid beats end-to-end" result was obtained **without tuning**, which is encouraging, but the comparison is not yet a fair optimum-vs-optimum one. *Iteration 2:* nested, leak-free `sklearn.pipeline.Pipeline` (scaler [+ optional PCA] inside the CV folds) with compact grids over `C`, `gamma`, `max_depth` and `min_samples_leaf`, plus a regularized linear (logistic-regression) baseline.

### H. Scope Limitations

The study is 2-D, binary (Tumor vs. Healthy) and single-dataset, with no external validation cohort and no patient-level metadata. Timing figures are single-run wall-clock measurements on a shared Kaggle VM, not controlled benchmarks. Multi-class grading (glioma / meningioma / pituitary), external-site validation and edge-hardware latency profiling remain future work, as stated in the paper.

### I. Iteration 2 Roadmap (summary)

| Risk (Iteration 1) | Iteration 2 remedy | Evidence produced |
| :--- | :--- | :--- |
| Test set drives callbacks (V-A) | Train-only validation split / CV folds; test touched once | Clean locked-test metrics |
| Single split (V-B) | 5-fold stratified CV on `X_train`; McNemar + paired bootstrap Δ CI | OOF CV accuracy, significance vs Iteration 1 |
| Near-duplicates (V-C) | MD5 + perceptual-hash audit; deduplicated test split | Locked vs deduplicated test accuracy |
| Shortcut / confound (V-D) | Grad-CAM, resolution-stratified reporting | Spatial attention overlays |
| Overfitting (V-E) | Augmentation, AdamW, label smoothing, L2 | Generalization-gap table |
| Calibration (V-F) | Brier, ECE, reliability diagrams | Calibration plots |
| Untuned heads (V-G) | CV-tuned SVM / RF / LogReg inside `Pipeline`; calibrated soft-voting ensemble | Fair tuned comparison |

---

## VI. Reproducibility & Verification Summary

### A. Automated Test Suite — `tests/test_pipeline.py` (22 / 22 passed)

The local pytest cache from the last full run records 22 collected node IDs and an empty `lastfailed` set. The 22 tests cover:

| Area | Tests |
| :--- | :--- |
| Dataset discovery & safety | explicit directory + case-insensitive folders; Kaggle-input priority over local; local dir & zip fallback; missing-dataset `FileNotFoundError`; Zip-Slip traversal rejection |
| Loading invariants | corrupt-file audit + `[0, 255]` float32 + stratified split; `max_samples_per_class` cap |
| Models | `models.py` static parse & required constructs; Custom CNN architecture & forward pass; EfficientNetB0 Functional API, `deep_features` layer & Phase-2 BN freeze |
| Hybrid & leakage | `StandardScaler` fit strictly on train only; RF and SVM hybrid classifiers |
| Evaluation & outputs | metrics + bootstrap CIs; figure generation & metrics-summary export |
| CLI & end-to-end | CLI argument parsing & smoke config; end-to-end smoke pipeline on a synthetic dataset |
| Notebook & docs integrity | notebook valid JSON / nbformat; every code cell parses and is followed by markdown; `kernel-metadata.json` valid; docs contain key paper benchmarks; referenced repo paths exist; referenced `run_all.py` CLI flags exist |

Re-run with: `pytest tests/test_pipeline.py`. A fast offline end-to-end check is `python run_all.py --smoke-test --no-pretrained`.

### B. Execution Environment (Kaggle)

| Item | Value |
| :--- | :--- |
| Platform | Kaggle Notebook (`banisher/hybrid-ml-mri-brain-tumor-classification`), GPU accelerator enabled, Internet on (ImageNet weights downloaded from `storage.googleapis.com/keras-applications/efficientnetb0_notop.h5`) |
| GPUs | 2 physical CUDA devices detected (memory growth enabled); training used TensorFlow's default single-device placement (no distribution strategy) |
| Software | TensorFlow 2.21.0, Keras 3.13.2, Python 3.13; scikit-learn, OpenCV, pandas, Matplotlib/Seaborn from the Kaggle image (minimums in [`requirements.txt`](requirements.txt): TF ≥ 2.15, scikit-learn ≥ 1.3, OpenCV-headless ≥ 4.8) |
| Notebook wall-clock | ≈15 min end-to-end (≈900 s in the kernel log, including a ≈300 s file-by-file dataset audit) |
| Determinism | All RNGs seeded with 42; residual cuDNN non-determinism expected (README/REPRODUCE: typically ≤ ±0.2–0.5 pp accuracy) |

### C. Artifact Inventory (`Iteration1` @ `45d8d65`)

| Category | Artifacts |
| :--- | :--- |
| Code | [`config.py`](config.py), [`run_all.py`](run_all.py), [`src/data.py`](src/data.py), [`src/models.py`](src/models.py), [`src/hybrid.py`](src/hybrid.py), [`src/evaluation.py`](src/evaluation.py), [`src/__init__.py`](src/__init__.py) |
| Notebook | [`notebooks/brain_tumor_hybrid_kaggle.ipynb`](notebooks/brain_tumor_hybrid_kaggle.ipynb), [`notebooks/kernel-metadata.json`](notebooks/kernel-metadata.json) |
| Tests & docs | [`tests/test_pipeline.py`](tests/test_pipeline.py), [`README.md`](README.md), [`REPRODUCE.md`](REPRODUCE.md), [`requirements.txt`](requirements.txt), this report |
| Metrics | [`results/metrics_summary.json`](results/metrics_summary.json), [`results/metrics_summary.csv`](results/metrics_summary.csv), [`results/literature_comparison.csv`](results/literature_comparison.csv), [`results/slice_analysis_resolution.csv`](results/slice_analysis_resolution.csv) |
| Figures (17 × 300 DPI PNG) | `eda_class_and_resolution.png`, `eda_sample_mri_grid.png`, `history_custom_cnn.png`, `history_efficientnetb0.png`, `cm_custom_cnn.png`, `cm_efficientnetb0.png`, `cm_hybrid_rf.png`, `cm_hybrid_svm.png`, `confusion_matrices_grid.png`, `roc_custom_cnn.png`, `roc_efficientnetb0.png`, `roc_hybrid_rf.png`, `roc_hybrid_svm.png`, `roc_curves_combined.png`, `accuracy_vs_compute_time.png`, `deep_features_pca.png`, `error_analysis_misclassified.png` — all in [`results/figures/`](results/figures/) |
| Trained models (local only, git-ignored) | `results/models/custom_cnn.keras`, `efficientnetb0_finetuned.keras`, `deep_feature_scaler.joblib`, `hybrid_random_forest.joblib`, `hybrid_svm_rbf.joblib` |
| Run log (local only, git-ignored) | `hybrid-ml-mri-brain-tumor-classification.log` (Kaggle kernel output stream) |

---

## VII. Conclusion

Iteration 1 delivers a complete, tested and leak-audited reconstruction of our comparative study, executed on a Kaggle GPU. Every published accuracy was reproduced or exceeded: the Custom CNN reached **97.50%**, the end-to-end EfficientNetB0 **98.83%** (ROC-AUC 0.9999), the deep-feature Random Forest **99.17%**, and the proposed **Deep Features + RBF-SVM 99.33%** with balanced 0.9933 precision/sensitivity/specificity, ROC-AUC 0.9998 and only four errors in 600 scans. Its classifier was refit in **5.79 s**, compared with **186.62 s** to train the Custom CNN and **287.69 s** to fine-tune EfficientNetB0 end-to-end. Both classical heads outperformed the neural head on the very embeddings they share. This *strengthens* the paper's thesis that decoupling spatial representation learning from classical decision learning yields an accurate and operationally lightweight diagnostic pipeline.

Iteration 1 also adds the uncertainty and clinical nuance the original paper lacked. The top three models' 95% CIs overlap. The paper's "zero false positives" becomes a symmetric operating point that misses fewer tumors. The SVM's fit time reflects the cost of probability calibration. Most importantly, the protocol inherited from the paper (test-set-monitored early stopping, a single holdout split, content-unchecked duplicates, a resolution–class confound, untuned heads, no calibration or explainability) leaves room for optimistic bias. Iteration 2 is designed to close each of these gaps so that the ~99% figure can be defended, not merely reported.

---

## References

[1] G. Litjens, T. Kooi, B. E. Bejnordi, A. A. A. Setio, F. Ciompi, M. Ghafoorian, *et al.*, "A survey on deep learning in medical image analysis," *Med. Image Anal.*, vol. 42, pp. 60–88, 2017.

[2] P. Afshar *et al.*, "Logistic regression for MRI-based brain tumor detection," *Comput. Biol. Med.*, vol. 113, pp. 103–113, 2019.

[3] M. M. Badža and M. Č. Barjaktarović, "Classification of brain tumors from MRI images using a convolutional neural network," *Appl. Sci.*, vol. 10, no. 6, p. 1999, 2020.

[4] Z. N. K. Swati, Q. Zhao, M. Kabir, *et al.*, "Brain tumor classification for MR images using transfer learning and fine-tuning," *Comput. Med. Imaging Graph.*, vol. 82, p. 101761, 2019.

[5] S. Sahu *et al.*, "Transfer learning for brain tumor classification," *IEEE Access*, vol. 9, pp. 98372–98381, 2021.

[6] Y. Chen, Y. Chen, S. Fu, W. Yin, K. Liu, and S. Qian, "VGG16-based intelligent image analysis in the pathological diagnosis of IgA nephropathy," *J. Radiat. Res. Appl. Sci.*, vol. 16, no. 3, p. 100626, 2023.

[7] D. Wu, M. Zhang, and Y. Lin, "Federated learning and privacy preservation in deep neural networks for medical image analysis," *IEEE J. Biomed. Health Inform.*, vol. 28, no. 5, pp. 2391–2403, 2024.

[8] M. Tan and Q. V. Le, "EfficientNet: Rethinking model scaling for convolutional neural networks," in *Proc. 36th Int. Conf. Mach. Learn. (ICML)*, 2019, pp. 6105–6114.

[9] S. Raghuvanshi and S. Dhariwal, "The VGG16 method is a powerful tool for detecting brain tumors using deep learning techniques," *Eng. Proc.*, vol. 59, p. 46, 2023.

[10] T. Kansal, N. D. V, A. Thombare, S. Natarajan, V. Parashar, and H. Kuresan, "Comparative evaluation of logistic regression, VGG-16, MobileNetV2, and DenseNet121 for MRI-based brain tumor detection," in *2026 Int. Conf. Recent Advances in Electrical, Electronics, Ubiquitous Communication, and Computational Intelligence (RAEEUCCI)*, Chennai, India, 2026, pp. 1–6, doi: 10.1109/RAEEUCCI67649.2026.11504538.

[11] S. E. Nassar, I. Yasser, H. M. Amer, *et al.*, "A robust MRI-based brain tumor classification via a hybrid deep learning technique," *J. Supercomput.*, vol. 80, pp. 2403–2427, 2024.

[12] A. Gupta *et al.*, "Ensemble learning for robust brain tumor detection," *Neural Comput. Appl.*, vol. 32, pp. 14525–14537, 2020.

[13] M. Sravani, M. K. Murthy, and S. Muppidi, "Utilizing VGG16 and InceptionV3 CNN models for accurate diagnosis of lung cancer: An artificial intelligence–based approach," *Multimed. Tools Appl.*, vol. 83, pp. 57477–57494, 2024.

[14] W. Bakasa and S. Viriri, "VGG16 feature extractor with extreme gradient boost classifier for pancreas cancer prediction," *J. Imaging*, vol. 9, p. 138, 2023.

[15] R. Hasan, V. Dattana, S. Mahmood, and S. Hussain, "Towards transparent diabetes prediction: Combining AutoML and explainable AI for improved clinical insights," *Information*, vol. 16, pp. 1–31, 2024.

[16] J. Rezaei, M. Asadi, and A. Keshavarz, "3D convolutional neural networks for enhanced brain tumor classification using MRI volumes," *IEEE Access*, vol. 10, pp. 124915–124928, 2022.

[17] A. Vaswani, P. Thakur, and R. Sharma, "Vision transformer-based hybrid framework for multi-class brain tumor recognition," *Biomed. Signal Process. Control*, vol. 89, p. 105803, 2023.

[18] N. A. Rahman, S. Banerjee, and K. N. Ghosh, "Explainable deep learning models for brain tumor diagnosis using Grad-CAM and LIME," *Comput. Biol. Med.*, vol. 168, p. 107604, 2024.

[19] R. V. Kurup, V. Sowmya, and K. P. Soman, "Effect of data pre-processing on brain tumor classification using Capsulenet," in *Proc. Int. Conf. Intell. Comput. Commun. Technol. (ICICCT)*, Singapore, 2019, pp. 110–119.

[20] C. Rashmi, D. R. Sarvamangala, B. A. Kumara, A. Anooja, and M. B. Rajashree, "Enhanced brain tumor detection and classification in MRI: A CNN and morphological feature approach," *Int. J. Environ. Sci.*, vol. 11, no. 23s, pp. 1075–1082, 2025.

[21] K. Kumar, K. Jyoti, and K. Kumar, "Machine learning for brain tumor classification: Evaluating feature extraction and algorithm efficiency," *Discover Artif. Intell.*, vol. 4, p. 112, 2024.

[22] S. B. Gottipati and G. Thumbur, "Brain tumor classification on MRI images by using classical local binary patterns and histograms of oriented gradients," *Scalable Comput.: Pract. Exp.*, vol. 25, no. 5, pp. 4165–4176, 2024.

[23] S. Chauhan *et al.*, "BT-CNN: A balanced binary tree architecture for classification of brain tumour using MRI imaging," *Front. Physiol.*, vol. 15, p. 1349111, 2024.

**Dataset.** A. Hamada, "Br35H :: Brain Tumor Detection 2020," Kaggle, `ahmedhamada0/brain-tumor-detection`. [Online]. Available: <https://www.kaggle.com/datasets/ahmedhamada0/brain-tumor-detection>

**Code.** Iteration 1 Kaggle kernel: <https://www.kaggle.com/code/banisher/hybrid-ml-mri-brain-tumor-classification>; repository: <https://github.com/Banisher2005/Hybrid-Machine-Learning-Architectures-for-MRI-Based-Brain-Tumor-Classification> (branch `Iteration1`, base commit `45d8d65`).
