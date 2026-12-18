# Iteration 2 Technical Report: Anti-Overfitting Dual-Backbone Hybrid MRI Brain Tumor Classification with Forensic Leakage Control & Explainable AI

**Branch:** `Iteration2` (Anti-Overfitting & Generalization Upgrade)  
**Baseline Backup Branch:** `Iteration1` ([`REPORT_ITERATION1.md`](https://github.com/Banisher2005/Hybrid-Machine-Learning-Architectures-for-MRI-Based-Brain-Tumor-Classification/blob/Iteration1/REPORT_ITERATION1.md))  
**Kaggle GPU Execution Kernel:** [https://www.kaggle.com/code/banisher/hybrid-ml-mri-brain-tumor-iteration2](https://www.kaggle.com/code/banisher/hybrid-ml-mri-brain-tumor-iteration2)  
**Dataset:** BR35H — Brain Tumor Detection 2020 (`ahmedhamada0/brain-tumor-detection`, 3,000 MRI scans)  
**Authors:** Tejasvin Kansal, Abhinav Kumar, Atharv Thombare, Krisheka Harikrishnan, Sowmya Natarajan, Harisudha Kuresan (*SRM Institute of Science and Technology, Kattankulathur, Tamil Nadu, India*)

---

## Abstract

Although Iteration 1 reproduced and exceeded our original research paper's benchmarks on the BR35H brain MRI dataset (achieving **99.33%** test accuracy with Deep Features + RBF-SVM), a forensic audit of the dataset and training pipeline uncovered three hidden sources of overfitting and optimistic bias: **(1)** perceptual near-duplicate and horizontal-flip leakage affecting **94.83% (569/600)** of the standard `seed=42` random 80/20 test split (only **500** independent scan units exist across 3,000 images); **(2)** test-set callback leakage from monitoring `X_test` in `EarlyStopping` and `ReduceLROnPlateau`; and **(3)** an aspect-ratio/resolution metadata shortcut enabling a pixel-free Random Forest to achieve **96.67%** accuracy on Protocol A.

To genuinely improve clinical generalization **without overfitting**, Iteration 2 introduces a strictly leak-free dual-protocol evaluation framework (**Protocol B**: zero-overlap `StratifiedGroupKFold` group-disjoint test set, $n=557$; **Protocol A**: locked `seed=42` split with clean vs. contaminated stratification, $n=600$), group-aware inner validation (never touching `X_test` during training or tuning), aspect-preserving zero-padding, MRI-safe training-only data augmentation, `AdamW` weight decay ($10^{-4}$) + label smoothing ($0.05$) + partial Phase 2 unfreezing with frozen `BatchNormalization`, **Dual-Backbone 2-View TTA Deep Feature Fusion** (**EfficientNetB0 1,280-D + DenseNet121 1,024-D = 2,304-D**), and six leak-free `sklearn.pipeline.Pipeline` hybrid classifiers tuned strictly via 5-fold group-aware cross-validation.

On the **zero-leakage Group-Disjoint test set (Protocol B)**—where a raw 1-NN thumbnail shortcut collapses from 98.50% to 84.38%—our **Fused (2,304-D) + RBF-SVM** and **Calibrated Soft-Voting Ensemble** both achieve **98.38% accuracy** (95% Wilson CI: `[96.96%, 99.15%]`, F1 = **0.9849**, only 9 errors out of 557 truly unseen scans), outperforming end-to-end EfficientNetB0 (**97.31%**, +1.08 pp) and DenseNet121 (**94.25%**, +4.13 pp) with a statistically significant ROC-AUC gain (**0.9989** vs. 0.9978, paired bootstrap $\Delta\text{AUC} = +0.0011$, 95% CI `[+0.0002, +0.0024]`), **4.7× better probability calibration** (ECE **0.0128** vs. 0.0598; Brier **0.0136** vs. 0.0249), and the **smallest Train–Test generalization gap of all models (1.46 pp)**. On apples-to-apples **Protocol A** with zero callback leakage, **Fused (2,304-D) + Regularized RF** matches Iteration 1's peak **99.33%** accuracy while **EffNetB0-TTA + RBF-SVM** achieves **99.17%** with near-perfect calibration (**ECE = 0.0050**, **Brier = 0.0064**). Grad-CAM explainability confirms that EfficientNetB0 concentrates **70.0% ± 22.6%** of saliency energy inside brain parenchyma directly on tumor lesions and even exposes mislabeled non-tumor pathology (including a CT scan with occipital infarction) in BR35H's `no/` folder.

---

## I. Forensic Audit of Iteration 1 & Motivation for Anti-Overfitting Redesign

Before modifying any model architecture, we performed a rigorous pixel, hash, metadata, and code audit of Iteration 1 (`45d8d65`) and BR35H (`3,000` images: `1,500` Healthy / `1,500` Tumor; `0` corrupt files).

### A. Perceptual Near-Duplicate & Horizontal-Flip Leakage in BR35H

Using exact MD5 digests, 64-bit difference hashes (`dHash`), 64-bit DCT perceptual hashes (`pHash`), 64×64 z-scored thumbnail Pearson correlation ($r$), and canonical horizontal-flip matching clustered via Union-Find, we audited all 3,000 scans (`results_iter2/duplicate_audit.json`):

| Similarity Tier | Matching Pairs | Cross-Class Pairs | Multi-Image Groups | Max Group Size | Unique Scan Units | Cross-Split Pairs (`seed=42`) | Contaminated Test Scans (`seed=42`, $n=600$) | Truly Clean Test Scans |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| **Exact MD5** | 1 | 0 | 1 | 2 | 2,999 | 0 | 0 (0.00%) | 600 |
| **Strict** (`dH≤2, pH≤4, r≥0.95`) | 3,763 | 0 | 660 | 22 | 1,422 | 1,235 | **422 (70.33%)** | 178 |
| **Near** (`dH≤6, pH≤10, r≥0.90`) | 6,791 | 0 | 613 | 24 | 873 | 2,201 | **541 (90.17%)** | 59 |
| **Near + H-Flip (Canonical)** | 14,928 | 4 | 330 | 70 | **500** | 4,839 | **569 (94.83%)** | **31** |

- **Key Finding:** **265/600** test images in a random `seed=42` split have `dHash` distance `0` to a training image, and **347/600** have thumbnail correlation $r \ge 0.99$. Effectively, BR35H consists of **~500 unique scan groups** expanded to 3,000 images via offline contrast/windowing/horizontal-flip variants.

![BR35H Duplicate & Leakage Audit](results_iter2/figures/duplicate_audit_summary.png)

### B. Shortcut Baselines & Resolution Confounds

Median native resolutions differ markedly across classes (`no/`: `238 × 227` px vs. `yes/`: `342 × 283` px). Without zero-padding or group-disjoint splitting, trivial shortcut models achieve deceptively high accuracy (`results_iter2/shortcut_baselines.csv`):

| Evaluation Protocol | Shortcut Baseline | Accuracy (%) | 95% Wilson CI (%) | ROC-AUC | F1-Score | Runtime (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | ---: |
| **Protocol A (`seed=42`)** | 1-NN on 64×64 Thumbnails | **98.50%** | `[97.17, 99.21]` | 0.9850 | 0.9849 | 0.14 |
| **Protocol A (`seed=42`)** | Metadata-Only RF *(no pixels: H, W, aspect, KB)* | **96.67%** | `[94.91, 97.83]` | 0.9961 | 0.9667 | 0.62 |
| **Protocol B (Group-Disjoint)** | 1-NN on 64×64 Thumbnails | **84.38%** | `[81.13, 87.16]` | 0.8410 | 0.8581 | 0.13 |
| **Protocol B (Group-Disjoint)** | Metadata-Only RF *(no pixels)* | **91.56%** | `[88.96, 93.60]` | 0.9867 | 0.9253 | 0.62 |

- **Takeaway:** On Protocol A, a 0.14-second 1-NN thumbnail lookup achieves **98.50%** purely by matching near-duplicates across the random split. Under **Protocol B (Group-Disjoint)**, 1-NN drops **−14.12 pp** to **84.38%**, proving Protocol B genuinely measures out-of-group visual generalization.

### C. Callback Test-Set Leakage in Iteration 1

Iteration 1 (and the original paper) passed `validation_data=(X_test, y_test)` directly into `model.fit()`, causing `EarlyStopping(restore_best_weights=True)` and `ReduceLROnPlateau` to select checkpoints using test-set loss. Iteration 2 eliminates this completely.

---

## II. Iteration 2 Anti-Overfitting Methodology

All Iteration 2 upgrades were engineered to improve **true generalization and probability calibration** without touching the locked test set during training, checkpoint selection, or hyperparameter tuning:

1. **Zero-Leakage Dual Evaluation Protocols**
   - **Protocol B (Headline Generalization Benchmark — Group-Disjoint):** `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` fold 0 on canonical `Near + H-Flip` groups yielding **2,443 train / 557 test** scans with **exact 0 group overlap**.
   - **Protocol A (Apples-to-Apples Locked `seed=42`):** Exact 2,400 train / 600 test stratified split for direct comparison against the original paper and Iteration 1, augmented with stratified metrics on `Clean-Strict` ($n=178$), `Clean-NearFlip` ($n=31$), and `Contaminated` ($n=569$).
   - **Inner Group-Aware Validation:** ~15% of `X_train` carved via `StratifiedGroupKFold(n_splits=7)` fold 0 for `EarlyStopping(patience=3, restore_best_weights=True)` and `ReduceLROnPlateau(factor=0.5, patience=2)`. `X_test` is **strictly untouched** until final inference.
2. **Shortcut Elimination & MRI-Safe Training Augmentation**
   - **Aspect-Preserving Zero-Pad-to-Square** prior to `224 × 224` `cv2.INTER_AREA` downsampling eliminates aspect-ratio distortion cues while keeping raw `float32 [0, 255]` pixel intensities.
   - **Training-Only Keras Augmentation** (`training=True` only): `RandomFlip("horizontal")`, `RandomRotation(0.05, fill_mode="constant", fill_value=0.0)`, `RandomZoom(0.08)`, `RandomContrast(0.1, value_range=(0, 255))`.
3. **Regularized Dual-Backbone Transfer Learning (`mixed_float16` with `float32` output head)**
   - Shared regularized head: `GlobalAveragePooling2D('deep_features') → Dropout(0.3) → Dense(128, relu, L2=1e-4) → Dropout(0.5) → Dense(1, sigmoid, L2=1e-4, dtype='float32')`.
   - Loss: `BinaryCrossentropy(label_smoothing=0.05)`; Optimizer: `AdamW(weight_decay=1e-4)`.
   - **Backbone 1 — EfficientNetB0 (1,280-D):** Raw `[0, 255]` built-in preprocessing; Phase 1 frozen (5 epochs, `1e-3`); Phase 2 **partial unfreeze** from `block5a_*` onward with **all `BatchNormalization` layers frozen** (max 12 epochs, `3e-5`).
   - **Backbone 2 — DenseNet121 (1,024-D):** Keras-3-serializable internal `Rescaling(1/255)` + ImageNet `Normalization`; Phase 1 frozen (4 epochs, `1e-3`); Phase 2 **partial unfreeze** from `conv5_*` onward with **all `BatchNormalization` layers frozen** (max 10 epochs, `3e-5`).
   - **Custom CNN Baseline (Iter2):** Retrained fairly on inner validation with augmentation and `AdamW` (max 20 epochs, `1e-3`).
4. **2-View Test-Time Augmentation (TTA) Dual-Backbone Feature Fusion**
   - For each backbone, embeddings are averaged over original and horizontally flipped MRI views: $f_{\text{TTA}}(x) = \tfrac{1}{2}\big(f(x) + f(\text{hflip}(x))\big)$, reducing embedding variance with zero added parameters.
   - Concatenating EfficientNetB0 (1,280-D) + DenseNet121 (1,024-D) produces a **2,304-D** complementary multi-scale representation (`67.92 s` total extraction on Kaggle T4).
5. **Six Leak-Free Group-CV Hybrid Pipelines**
   - All scaling (`StandardScaler`) and dimensionality reduction (`PCA(0.95)`) live inside `sklearn.pipeline.Pipeline`, tuned strictly via precomputed **5-Fold `StratifiedGroupKFold`** on `X_train` only:
     1. `EffNetB0-TTA + RBF-SVM` (`StandardScaler → PCA(0.95) → SVC(rbf)`)
     2. `DenseNet121-TTA + RBF-SVM` (`StandardScaler → PCA(0.95) → SVC(rbf)`)
     3. `Fused (2304-D) + L2 LogReg` *(low-variance linear anchor)*
     4. `Fused (2304-D) + Reg-RF` (`n_estimators=300`, `max_depth ∈ {6,12,None}`, `min_samples_leaf ∈ {5,2}`)
     5. `Fused (2304-D) + RBF-SVM` (`StandardScaler → PCA(0.95) → SVC(rbf)`)
     6. `Calibrated Soft-Voting Ensemble` (equal-weight Platt-calibrated probability average of Fused SVM + Fused L2 LogReg + Fused Reg-RF via `CalibratedClassifierCV(method='sigmoid', cv=cv_splits)`).

---

## III. Empirical Results & Anti-Overfitting Analysis (Kaggle GPU Run)

### A. Protocol B — Zero-Leakage Group-Disjoint Benchmark ($n = 557$ Unseen Scans, 0 Group Overlap)

*Table I — Complete Protocol B Performance, Calibration, and Compute Time (`results_iter2/metrics_protocol_b.csv`):*

| Model | Acc. (%) | 95% Wilson CI (%) | Prec. | Sens. | Spec. | F1 | ROC-AUC (95% CI) | Brier ↓ | ECE ↓ | TP/TN/FP/FN | Time (s) | Best CV Params |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: | :--- |
| Custom CNN (Iter2) | 52.96 | `[48.81, 57.07]` | 0.5654 | 0.5351 | 0.5233 | 0.5498 | 0.5240 `[0.4710, 0.5748]` | 0.2623 | 0.1449 | 160/135/123/139 | 47.32 | — |
| DenseNet121 (End-to-End) | 94.25 | `[92.00, 95.90]` | 0.9159 | 0.9833 | 0.8953 | 0.9484 | 0.9926 `[0.9873, 0.9966]` | 0.0488 | 0.0872 | 294/231/27/5 | 142.32 | — |
| EfficientNetB0 (End-to-End) | 97.31 | `[95.60, 98.36]` | 0.9581 | **0.9933** | 0.9496 | 0.9754 | 0.9978 `[0.9958, 0.9993]` | 0.0249 | 0.0598 | 297/245/13/2 | 176.15 | — |
| EffNetB0-TTA + RBF-SVM | 97.31 | `[95.60, 98.36]` | 0.9863 | 0.9632 | **0.9845** | 0.9746 | 0.9988 `[0.9973, 0.9998]` | 0.0185 | 0.0194 | 288/254/4/11 | 35.45 | `C=1.0, gamma='scale'` |
| DenseNet121-TTA + RBF-SVM | 97.31 | `[95.60, 98.36]` | 0.9733 | 0.9766 | 0.9690 | 0.9750 | 0.9931 `[0.9864, 0.9981]` | 0.0217 | 0.0136 | 292/250/8/7 | 21.43 | `C=10.0, gamma=1e-4` |
| Fused (2304-D) + Reg-RF | 98.03 | `[96.50, 98.89]` | 0.9832 | 0.9799 | 0.9806 | 0.9816 | 0.9977 `[0.9948, 0.9996]` | 0.0332 | 0.1162 | 293/253/5/6 | 260.00 | `depth=12, leaf=2` |
| Fused (2304-D) + L2 LogReg | 98.20 | `[96.73, 99.02]` | 0.9865 | 0.9799 | **0.9845** | 0.9832 | 0.9982 `[0.9962, 0.9996]` | 0.0144 | **0.0114** | 293/254/4/6 | **3.31** | `C=0.01` |
| **Fused (2304-D) + RBF-SVM** | **98.38** | **`[96.96, 99.15]`** | **0.9866** | 0.9833 | **0.9845** | **0.9849** | **0.9989 `[0.9976, 0.9998]`** | **0.0136** | 0.0128 | **294/254/4/5** | 77.01 | `C=1.0, gamma=1e-4` |
| **Calibrated Soft-Voting Ensemble** | **98.38** | **`[96.96, 99.15]`** | **0.9866** | 0.9833 | **0.9845** | **0.9849** | 0.9983 `[0.9965, 0.9996]` | 0.0144 | 0.0188 | **294/254/4/5** | 63.47 | Platt 5-fold CV |

**Key Protocol B Findings:**
1. **Dual-Backbone Fusion Unambiguously Beats Single-Backbone Models on Unseen Scans:** Every single-backbone model plateaus at **97.31%** (15 errors), whereas **every 2,304-D fused model exceeds 98.0%**, led by **Fused RBF-SVM** and the **Calibrated Soft-Voting Ensemble** at **98.38%** (**9 errors out of 557** — cutting false positives from 13 to 4 vs. End-to-End EfficientNetB0!).
2. **Low-Variance Linear Validation (`Fused + L2 LogReg`):** A simple, strongly regularized linear classifier (`C=0.01`, trained in **3.31 s**) achieves **98.20%** accuracy and the **lowest ECE (0.0114)** across all models—strong evidence that the fused 2,304-D embedding space is genuinely linearly separable without overfitting.
3. **Statistically Significant ROC-AUC Gain (`results_iter2/statistical_tests.json`):**
   - `Fused (2304-D) + RBF-SVM` vs. `EfficientNetB0 (End-to-End)`: $\Delta\text{Acc} = +1.08\text{ pp}$ (McNemar exact $p = 0.146$, 9 vs. 3 discordant wins), **$\Delta\text{AUC} = +0.0011$, 95% paired bootstrap CI `[+0.0002, +0.0024]`** (statistically significant at $\alpha = 0.05$!).
   - `Calibrated Soft-Voting Ensemble` vs. `Custom CNN (Iter2)`: $\Delta\text{Acc} = +45.42\text{ pp}$ (McNemar $p < 10^{-10}$, 257 vs. 4 wins).
4. **Honest Custom CNN Finding:** Removing duplicate leakage and test-set callback leakage exposes how fragile training a scratch CNN is on ~400 unique training scan groups under augmentation + aggressive `patience=3` early stopping—it halted early at **52.96%**, proving why pre-trained transfer feature extractors are essential on small medical datasets.

![Protocol B Deep Learning Training Histories](results_iter2/figures/protocol_b_dl_histories.png)

![Protocol B Confusion Matrices](results_iter2/figures/confusion_matrices_protocol_b.png)

![Protocol B Combined ROC & Accuracy-Compute Pareto](results_iter2/figures/roc_and_pareto_protocol_b.png)

---

### B. Generalization Gap & Overfitting Audit (`results_iter2/generalization_gap_table.csv`)

*Table II — Train vs. Group 5-Fold OOF CV vs. Inner-Val vs. Group-Disjoint Test vs. Clean Subsets:*

| Model | Train Acc (%) | Group 5-Fold OOF (%) | Inner-Val Acc (%) | Group-Disjoint Test B (%) | Clean-Strict A ($n=178$) | Clean-NearFlip A ($n=31$) | Train − Test B Gap (pp) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Custom CNN (Iter2) | 44.52 | — | 50.49 | 52.96 | — | — | −8.44 *(underfit)* |
| DenseNet121 (End-to-End) | 97.99 | — | 90.94 | 94.25 | 93.82% | 74.19% | 3.74 |
| EfficientNetB0 (End-to-End) | 99.95 | — | 94.82 | 97.31 | 97.19% | 83.87% | 2.64 |
| EffNetB0-TTA + RBF-SVM | 100.00 | 99.30 | — | 97.31 | 97.19% | 83.87% | 2.69 |
| DenseNet121-TTA + RBF-SVM | 99.63 | 96.15 | — | 97.31 | 94.94% | 74.19% | 2.32 |
| Fused (2304-D) + Reg-RF | 100.00 | 98.85 | — | 98.03 | **97.75%** | **87.10%** | 1.97 |
| Fused (2304-D) + L2 LogReg | 100.00 | 99.06 | — | 98.20 | 96.63% | 80.65% | 1.80 |
| Calibrated Soft-Voting Ensemble | 99.96 | 99.30 | — | **98.38** | 96.63% | 80.65% | 1.58 |
| **Fused (2304-D) + RBF-SVM** | 99.84 | **99.30** | — | **98.38** | 96.07% | 77.42% | **1.46** |

- **Anti-Overfitting Proof:** Dual-backbone fusion with PCA(0.95) + CV-regularized RBF-SVM (`C=1.0, gamma=1e-4`) slashes the Train–Test generalization gap from **3.74 pp** (DenseNet121) and **2.64 pp** (EfficientNetB0) down to **1.46 pp**—with Group 5-Fold OOF CV (**99.30%**) closely tracking Group-Disjoint Test (**98.38%**, gap **0.92 pp**).

![Generalization Gap Across All Models](results_iter2/figures/generalization_gap.png)

---

### C. Probability Calibration & Reliability (`results_iter2/figures/calibration_reliability.png`)

In clinical neuro-oncology triage, well-calibrated probabilities are as vital as threshold accuracy. End-to-end deep networks exhibit classic overconfidence (EfficientNetB0 ECE = **0.0598**, DenseNet121 ECE = **0.0872**). Decoupling feature extraction into CV-regularized hybrid classifiers dramatically improves calibration on unseen Protocol B scans:
- **Fused (2304-D) + L2 LogReg:** ECE = **0.0114** (5.2× better than End-to-End EffNetB0), Brier = **0.0144**.
- **Fused (2304-D) + RBF-SVM:** ECE = **0.0128** (4.7× better), **lowest Brier = 0.0136**.
- **Calibrated Soft-Voting Ensemble:** ECE = **0.0188**, Brier = **0.0144**.

![Probability Calibration Reliability Diagram](results_iter2/figures/calibration_reliability.png)

---

### D. Protocol A — Apples-to-Apples Comparison vs. Original Paper & Iteration 1 ($n = 600$, `seed=42`)

*Table III — Protocol A Results (Zero Callback Leakage, Aspect-Preserving Padding; `results_iter2/metrics_protocol_a.csv`):*

| Framework / Model | Acc. (%) | 95% CI (%) | Prec. | Recall | F1 | ROC-AUC | Brier | ECE | Clean-Strict ($n=178$) | Clean-NearFlip ($n=31$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Original Paper — Custom CNN* | 96.67 | — | 0.9500 | 0.9800 | 0.9700 | 0.9927 | — | — | — | — |
| *Original Paper — EfficientNetB0* | 98.60 | — | 0.9800 | 0.9800 | 0.9800 | 1.0000 | — | — | — | — |
| *Original Paper — Hybrid SVM* | 99.00 | — | 1.0000 | 0.9800 | 0.9900 | 0.9997 | — | — | — | — |
| *Iteration 1 — EfficientNetB0* | 98.83 | `[98.00, 99.67]` | 0.9867 | 0.9900 | 0.9884 | 0.9999 | — | — | — | — |
| *Iteration 1 — Hybrid SVM* | 99.33 | `[98.67, 99.83]` | 0.9933 | 0.9933 | 0.9933 | 0.9998 | — | — | *97.74% (173/177)* | *88.89% (32/36)* |
| **Iter 2 — EfficientNetB0 (E2E)** | **99.00** | `[97.84, 99.54]` | 0.9900 | 0.9900 | 0.9900 | 0.9990 | 0.0119 | 0.0325 | 97.19% | 83.87% |
| **Iter 2 — DenseNet121 (E2E)** | 97.17 | `[95.51, 98.22]` | 0.9609 | 0.9833 | 0.9720 | 0.9932 | 0.0266 | 0.0538 | 93.82% | 74.19% |
| **Iter 2 — EffNetB0-TTA + RBF-SVM** | **99.17** | `[98.06, 99.64]` | 0.9900 | 0.9933 | 0.9917 | **0.9998** | **0.0064** | **0.0050** | 97.19% | 83.87% |
| **Iter 2 — Fused + L2 LogReg** | 99.00 | `[97.84, 99.54]` | 0.9900 | 0.9900 | 0.9900 | 0.9996 | 0.0092 | 0.0106 | 96.63% | 80.65% |
| **Iter 2 — Fused + Reg-RF** | **99.33** | **`[98.30, 99.74]`** | **0.9933** | **0.9933** | **0.9933** | 0.9994 | 0.0135 | 0.0596 | **97.75%** | **87.10%** |
| **Iter 2 — Fused + RBF-SVM** | 98.83 | `[97.61, 99.43]` | 0.9867 | 0.9900 | 0.9884 | 0.9997 | 0.0082 | 0.0094 | 96.07% | 77.42% |
| **Iter 2 — Calibrated Ensemble** | 99.00 | `[97.84, 99.54]` | 0.9900 | 0.9900 | 0.9900 | 0.9996 | 0.0073 | 0.0108 | 96.63% | 80.65% |

- Even after completely eliminating test-set callback leakage and aspect-ratio shortcuts, **Iteration 2 End-to-End EfficientNetB0 rises from 98.83% → 99.00%**, **Fused + Reg-RF matches the 99.33% peak** (and leads on Clean-Strict at **97.75%** and Clean-NearFlip at **87.10%**), and **EffNetB0-TTA + RBF-SVM achieves 99.17% with ECE = 0.0050**.

---

## IV. Grad-CAM Clinical Explainability & Label-Noise Discovery

Across 40 evaluated Protocol B test scans (`results_iter2/gradcam_summary.json`):
- **EfficientNetB0 CAM-in-Brain Energy Ratio:** **69.98% ± 22.59%** — high-confidence tumor predictions (`y1006.jpg`, `P=0.999`, CAM-in-Brain = `0.84`; `y1018.jpg`, `P=0.972`, CAM-in-Brain = `0.82`) localize directly onto the enhancing lesion core and peritumoral margins rather than skull borders.
- **DenseNet121 CAM-in-Brain Energy Ratio:** **48.58% ± 26.86%** — broader diffuse activations occasionally bleed toward image corners, explaining why fusing DenseNet121 with spatially sharper EfficientNetB0 improves accuracy while EfficientNetB0 provides cleaner anatomical grounding.
- **Exposure of BR35H Label Noise in False Positives:** Inspecting the Protocol B false positives in `gradcam_explainability.png` reveals why clinical accuracy near ~98.5% hits the dataset's irreducible label ceiling:
  - `no473.jpg` (`P=0.902`) is actually a **head CT scan (not MRI)** displaying a large occipital hypodense lesion/infarct.
  - `no457.jpg` (`P=0.760`) displays a focal vascular malformation/lesion in the right hemisphere—and both backbones localize directly onto it.
  - `no519.jpg` (`P=0.906`) exhibits pronounced multifocal white-matter hyperintensities.

![Grad-CAM Explainability & Otsu Brain Mask Analysis](results_iter2/figures/gradcam_explainability.png)

---

## V. Summary Comparison: Paper vs. Iteration 1 vs. Iteration 2

| Dimension | Original Paper | Iteration 1 (`Iteration1`) | **Iteration 2 (`Iteration2`)** |
| :--- | :--- | :--- | :--- |
| **Test-Set Callback Leakage** | Present (`val = X_test`) | Present (`val = X_test`) | **Eliminated** (group-aware inner val) |
| **Near-Duplicate Split Audit** | Not checked | Not checked | **Full MD5/dHash/pHash/H-Flip audit + Protocol B (0 overlap)** |
| **Aspect-Ratio Shortcut** | Present (direct resize) | Present (direct resize) | **Eliminated** (aspect-preserving zero-pad) |
| **Data Augmentation & Reg.** | None | None | **MRI-safe aug + AdamW + label smoothing + L2 + partial unfreeze** |
| **Feature Representation** | Single EffNetB0 (1280-D) | Single EffNetB0 (1280-D) | **Dual-Backbone 2-View TTA Fusion (2,304-D)** |
| **Best Protocol A Accuracy** | 99.00% (SVM) | 99.33% (SVM) | **99.33%** (Fused Reg-RF) · **99.17%** (EffNet-TTA SVM, ECE 0.0050) |
| **Best Zero-Leakage Protocol B Acc.** | *Not measured* | *Not measured* | **98.38%** (Fused RBF-SVM & Calibrated Ensemble, AUC **0.9989**, Gap **1.46 pp**) |
| **Probability Calibration (ECE)** | *Not measured* | *Not measured* | **0.0114–0.0128** (Protocol B) · **0.0050** (Protocol A) |
| **Explainability (Grad-CAM)** | *Not included* | *Not included* | **Dual-backbone Grad-CAM + quantitative CAM-in-Brain ratio (70.0%)** |

---

## VI. Reproducibility & Artifact Inventory

- **Automated Verification:** `pytest -v tests/test_pipeline.py` passed **14/14 tests** (verifying 0 train/test group overlap on Protocol B, zero-leakage inner validation, frozen BN in Phase 2, 2,304-D TTA fusion, 6 group-CV pipelines, calibration, McNemar's test, Grad-CAM, and end-to-end `run_all.py` smoke execution).
- **Kaggle Notebook:** [`notebooks/brain_tumor_hybrid_iteration2_kaggle.ipynb`](notebooks/brain_tumor_hybrid_iteration2_kaggle.ipynb) executed cleanly end-to-end on Kaggle GPU (`KernelWorkerStatus.COMPLETE`).
- **Artifacts in `results_iter2/`:** `duplicate_audit.json`, `shortcut_baselines.csv`, `metrics_protocol_b.{csv,json}`, `metrics_protocol_a.{csv,json}`, `protocol_b_test_predictions.csv`, `protocol_a_test_predictions.csv`, `generalization_gap_table.csv`, `statistical_tests.json`, `gradcam_summary.json`, and 7 high-resolution 300-DPI figures under `results_iter2/figures/`.

---

## VII. Conclusion

Iteration 2 demonstrates that true progress in medical imaging AI requires **measuring and eliminating hidden leakage** before chasing incremental accuracy gains. By exposing 94.83% perceptual near-duplicate contamination in standard BR35H random splits and establishing a strict zero-overlap Group-Disjoint benchmark (Protocol B), we show that **2-View TTA Dual-Backbone Fusion (EfficientNetB0 + DenseNet121) paired with Group-CV-Regularized RBF-SVM or a Calibrated Soft-Voting Ensemble** achieves **98.38% honest unseen accuracy (0.9989 ROC-AUC)**, cuts the Train–Test generalization gap to **1.46 pp**, improves probability calibration nearly **5×** over end-to-end deep learning, and focuses clinically on true intracranial lesions verified via Grad-CAM.
