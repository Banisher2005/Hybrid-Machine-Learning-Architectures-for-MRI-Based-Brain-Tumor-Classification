# Manuscript Revision Guide (`Iteration1` Peer-Review Revision)

This guide maps every peer-review issue in your current manuscript (`A_Comparative_Evaluation_of_Deep_Learning_and_Hybrid_Machine_Learning_Architectures_for_MRI_Based_Brain_Tumor_Classification (1).pdf`) to:
1. What the updated **code & Kaggle GPU run (`results_review/`)** automatically generates for you, and
2. The **exact text, table, figure, and reference edits** you must make in Word / Overleaf.

---

## 1. Master Checklist: Code/Kaggle vs. Paper-Only Edits

### A. Handled Automatically by Code & Kaggle Run (`results_review/`)
Once you run the updated notebook (`notebooks/brain_tumor_hybrid_kaggle.ipynb`) on Kaggle GPU, copy the generated numbers, tables, and 300-DPI figures from `results_review/` into your manuscript:

- [ ] **BR35H Duplicate & Leakage Audit**: Exact MD5 + 64-bit dHash + horizontal-flip duplicate detection (`n_exact_md5_pairs`, `n_near_hflip_groups`, `unique_scan_units`, `test_contaminated_pct`).
- [ ] **Strict 70/10/20 Train/Val/Test Split (`seed=42`)**: 2,100 train / 300 validation / 600 locked test; `X_test` is never passed to `EarlyStopping` or `ReduceLROnPlateau`.
- [ ] **MRI-Safe Training-Only Augmentation**: `RandomFlip("horizontal")`, `RandomRotation(±5%)`, `RandomZoom(±8%)` applied strictly when `training=True`.
- [ ] **7-Model Same-Split Benchmark**: Custom CNN (4 conv blocks), VGG16, ResNet50, MobileNetV2, EfficientNetB0 (end-to-end), Deep Features + Random Forest, and Deep Features + RBF-SVM evaluated on the exact same 600-image test set.
- [ ] **5-Fold Cross-Validation (`mean ± SD`)**: Both 5-Fold Stratified CV and 5-Fold `StratifiedGroupKFold` (zero duplicate-group overlap between folds) reporting Accuracy, Precision, Recall, Specificity, F1, and ROC-AUC.
- [ ] **Exact McNemar's Statistical Significance Tests**: Pairwise `binomtest` matrix `(b, c, p_value)` comparing Hybrid SVM against all 6 other models.
- [ ] **End-to-End Efficiency & Resource Profiling**: `backbone_train_s`, `feat_extract_train_s`, `feat_extract_test_s`, `classifier_fit_s`, `total_e2e_train_s`, `inference_ms_per_img_bs1`, `inference_ms_per_img_bs32`, `total_params`, `trainable_params`, classifier complexity (`n_support_vectors` / `n_tree_nodes`), `disk_size_mb` (`.keras` + `.joblib`), and `peak_memory_mb`.
- [ ] **External Cross-Dataset Generalization (SARTAJ)**: Deduplicated against BR35H (0 MD5/dHash overlap), evaluated in both binary (`no_tumor` vs. tumor) and 4-class (`no_tumor`, `glioma`, `meningioma`, `pituitary`) transfer settings.
- [ ] **Unified Figures & `results_review/hyperparameters.json`**: Mathematically synchronized confusion matrices, ROC curves (4-decimal AUC), and complete hyperparameter dump.

### B. Paper-Only Edits (You Must Edit in Word / Overleaf)
- [ ] Fix all **numerical, architectural, and timing inconsistencies** listed in Section 2.
- [ ] Redraw **Fig. 1** (fix `"Data Augmentataion"` typo, show `70% Train / 10% Val / 20% Test`, and move Augmentation strictly inside the Training branch).
- [ ] Replace **Table I** and **Figs. 3–10** with the unified `results_review/` outputs (and remove duplicate `Table. I.` / `Table. II.` inline captions).
- [ ] Restructure **Table II** (Section 3 below) to avoid invalid cross-dataset accuracy claims (and fix the mislabeling of Kurup et al. `[18]`).
- [ ] Apply all **Tone-Down Rewrites** (Section 4 below) to remove unsupported superlatives.
- [ ] Remove/replace **4 off-topic citations** (`[3]`, `[8]`, `[9]`, `[10]`) and audit the remaining references (Section 5 below).
- [ ] Paste the new **Hyperparameters & Reproducibility** and **Limitations & Future Work** subsections (Section 6 below).
- [ ] Fix minor copy-editing typos spotted in the PDF:
  - **Page 1 (Authors)**: `"Abhinav kumar"` → `"Abhinav Kumar"`; `"Krisheka.h@gmail.com"` → `"krisheka.h@gmail.com"` (if lowercase preferred).
  - **Page 2 (Sec. II, below Fig. 1)**: `"Fig. 1. represents"` → `"Fig. 1 represents"`; `"Yes” or “No’"` → `"“Yes” or “No”"`.
  - **Page 3 (Sec. II.B top)**: Remove stray spaces in `"dynamic learning rate . Early Stopping callback ( patience of 5 epochs ) ... achieved ."`.
  - **Page 3 (Sec. II.C)**: `"EfficientNet This uses compound scaling"` → `"EfficientNet uses compound scaling"`; `"from ImageNet 5 ."` → `"from ImageNet."`.
  - **Page 4 (Sec. III.C)**: `"6.66 seconds.."` → `"6.66 seconds."`; `"prevented the model to achieve"` → `"prevented the model from achieving"`.
  - **Page 5 (Tables I & II)**: Remove the duplicate non-IEEE captions (`"Table. I. Comparative Performance Metrics..."` above Table I and `"Table. II. Represents the Accuracy comparison..."` below Table II); keep only standard IEEE `TABLE I` / `TABLE II` headers.

---

## 2. Inconsistencies to Fix (Exact Locations in Your Current Paper)

### 2.1 Custom CNN: "8-block" vs. "4 convolutional blocks" vs. "8-layer"
* **Where in PDF**:
  * **Section II.B (Page 2)**: *"a deep, **8-block** Custom CNN was designed... There are **4 convolutional blocks** in the network."* (Direct self-contradiction in consecutive sentences.)
  * **Section III.A (Page 3)**: *"The **8-layer** Custom CNN was trained from scratch..."*
* **Exact Corrected Wording (use consistently in Abstract, Sec. II.B, Sec. III.A, and Tables)**:
  > *"To establish a from-scratch baseline, we designed a lightweight Custom CNN comprising **4 convolutional blocks (`32 → 64 → 128 → 256` filters)**—each with a `3 × 3` Conv2D layer (`padding="same"`, ReLU), Batch Normalization, and `2 × 2` Max-Pooling—followed by Global Average Pooling (GAP), a 128-unit dense layer (ReLU), 50% dropout, and a sigmoid output neuron."*

### 2.2 EfficientNetB0 Accuracy (`98.60%`) vs. Confusion Matrix (`99.67%`) & Hybrid RF/SVM Rounding
* **Where in PDF**:
  * **Section III.B (Page 3) & Table I (Page 5)**: Report EfficientNetB0 `Acc. = 98.60%`, `Prec. = 0.98`, `Recall = 0.98`, `F1 = 0.98`. Note that `98.60%` is mathematically impossible on a 600-image test set (`591/600 = 98.50%`, `592/600 = 98.67%`).
  * **Fig. 5 (Page 4)**: Shows `TN = 299, FP = 1, FN = 1, TP = 299`, which equals `598 / 600 = 99.67%` accuracy (`Prec = 0.9967`, `Recall = 0.9967`, `F1 = 0.9967`)!
  * **Fig. 7 (Page 4) vs. Table I (Page 5)**: Hybrid RF confusion matrix has `TN = 295, FP = 5, FN = 5, TP = 295` → `Prec = 295/300 = 0.9833` (`0.98`), yet Table I reports `Prec. = 0.99`.
  * **Fig. 9 (Page 5) vs. Section III.D (Page 5)**: Hybrid SVM confusion matrix has `TN = 299, FP = 1, FN = 5, TP = 295` (`FP = 1`, `Prec = 295/296 = 0.9966`), yet Section III.D claims *"a perfect precision score of 1.00... complete removal of false-positive diagnoses in the validation subset"* (and also calls the test set the *"validation subset"*).
* **How to Fix**:
  * **Replace ALL tables, inline metrics, and confusion matrices simultaneously** from the single unified `results_review/` output (`metrics_summary.csv` and `cm_*.png`), where every figure and table cell is computed from the exact same prediction array on the locked 600-image test set.
  * Never claim "zero false positives" unless `FP = 0` in the actual confusion matrix; report exact counts `(TN, FP, FN, TP)` or 4-decimal precision when near 1.00.
  * Replace *"locked testing and validation set"* (Sec. II.A) and *"validation subset"* (Sec. III.D) with **"locked 20% test set"** (separate from the 10% validation set used for early stopping).

### 2.3 ROC-AUC Discrepancies Across Text and Figures
* **Where in PDF**:
  * **Section III.D & Fig. 10 caption (Page 5)**: Text says *"AUC approaching unity (`0.999`)"*, while the legend inside **Fig. 10** displays `AUC = 0.9997`.
  * **Fig. 6 (Page 4)**: Displays `AUC = 1.0000` for EfficientNetB0, which clashes with Table I's `98.60%` accuracy.
  * **Fig. 4 (`0.9927`) and Fig. 8 (`0.9991`)**: Values appear in figure legends but are omitted from Section III.A, III.C, and Table I.
* **How to Fix**:
  * Add an **AUC** column to Table I and **standardize all ROC-AUC values to 4 decimal places** (`0.XXXX`) across the Abstract, Section III text, Table I, and ROC figure legends directly from `results_review/`.

### 2.4 "Training Time" vs. "Classification Time" vs. End-to-End Time & Inference Latency
* **Where in PDF**:
  * **Abstract (Page 1)**: *"The time for classification was `1.10` seconds against `190.64` seconds for the Custom CNN."*
  * **Section III.C (Page 4)**: *"compressed the necessary classification training time significantly to only `6.66` seconds."*
  * **Section III.D (Page 5)**: *"achieved in a training time of only `1.10` seconds."*
  * **Section IV Conclusion (Page 6)**: *"a classification latency of `1.10` seconds."*
* **Why Reviewers Flag This**:
  1. `1.10 s` is **only `svm.fit()`** on pre-extracted features—it omits the **~350 s** EfficientNetB0 fine-tuning and feature-extraction pass, so comparing `1.10 s` to Custom CNN's `190.64 s` full training time is an apples-to-oranges comparison.
  2. Calling `1.10 s` *"time for classification"* or *"classification latency"* makes it sound like per-image inference latency rather than training/fitting time.
* **Exact Corrected Phrasing (populate `<values>` from `results_review/efficiency_profile.csv`)**:
  * **In Abstract**:
    > *"On the locked BR35H test set, the EfficientNetB0 + RBF-SVM hybrid achieved `<Acc>%` accuracy (`AUC = <AUC>`). While total end-to-end training required `<total_e2e_train_s> s` (`<backbone_train_s> s` backbone fine-tuning + `<feat_extract_train_s> s` feature extraction + `<classifier_fit_s> s` SVM fitting) compared with `<cnn_train_s> s` for the Custom CNN, decoupling feature extraction from classification enabled rapid classifier retraining (`<classifier_fit_s> s`) and low single-image inference latency (`<inf_ms_bs1> ms/image`, batch size 1)."*
  * **In Section III.E (Efficiency Table)**: Always report all five timing components explicitly:
    1. **Backbone Training Time (`s`)**
    2. **Feature Extraction Time (`s`, train & test)**
    3. **Classifier Fit Time (`s`)**
    4. **Total End-to-End Training Time (`s`)**
    5. **Per-Image Inference Latency (`ms/image` at `BS=1` and `BS=32`)**, plus **Total Parameters**, **Disk Size (`MB`, `.keras` + `.joblib`)**, and **Peak Memory (`MB`)**.

### 2.5 Fig. 1 Typo, Split Ordering Flaw, and Missing Augmentation Description
* **Where in PDF**:
  * **Fig. 1 (Page 2)**: Contains the spelling typo **`"Data Augmentataion"`**, places augmentation **before** the `Training (80%) / Testing (20%)` split (implying data leakage into the test set), and omits the validation set.
  * **Section II.A (Page 2)**: Never describes any data augmentation parameters despite Fig. 1 showing an augmentation block.
* **How to Fix**:
  1. **Redraw Fig. 1** with: `Input BR35H Dataset (3,000 MRI scans)` → `Duplicate Audit & Stratified Split (70% Train / 10% Val / 20% Locked Test)` → `MRI-Safe Data Augmentation (Train Only)` → `7 Evaluated Models (Custom CNN, VGG16, ResNet50, MobileNetV2, EfficientNetB0, Hybrid RF, Hybrid SVM)` → `Locked Test Evaluation + 5-Fold CV + External SARTAJ Validation`.
  2. **Add this exact paragraph to Section II.A**:
     > *"To improve generalization without introducing anatomically implausible distortions, MRI-safe online data augmentation was applied strictly to the training split (`training=True` only; validation and test images were never augmented). Specifically, each training batch passed through a Keras preprocessing block comprising random horizontal flipping (`RandomFlip("horizontal")`), mild in-plane rotation (`RandomRotation(±5%)`, i.e., `±18°`), and slight scale jitter (`RandomZoom(±8%)`)."*

---

## 3. Table II (Cross-Study Comparison) Fix

### Why Reviewers Object to Current Table II
Your current Table II compares your BR35H accuracy (`99.00%`) directly against Kurup et al. `[18]` (`92.60%`), Badža et al. `[1]` (`94.00%`), and Rashmi et al. `[14]` (`96.50%`), claiming your pipeline *"outperforms previous stand-alone architectures"*. Reviewers reject this because:
1. Those studies used **different datasets, class counts, train/test splits, and preprocessing pipelines** (e.g., Badža et al. `[1]` evaluated 3-class Figshare CE-MRI, not binary BR35H).
2. Table II also mislabels **Kurup et al. `[18]`** as *"Conventional CNN"*, whereas `[18]`'s title in Section V is **CapsuleNet**.

### Recommended Fix (Choose Option A, or Combine A + B)
* **Option A (Strongly Recommended — Primary Comparison Table)**:
  Replace Table II's primary comparative role with the new **Same-Split 7-Model Benchmark Table** generated in `results_review/` (comparing **Custom CNN, VGG16, ResNet50, MobileNetV2, EfficientNetB0, Deep Features + RF, and Deep Features + SVM** on the exact same 70/10/20 BR35H split, with Accuracy, Precision, Recall, Specificity, F1, ROC-AUC, 5-Fold CV `mean ± SD`, exact McNemar `p`-values, end-to-end training time, and `ms/image` latency).
* **Option B (If You Retain Literature Context as Table III)**:
  1. Retitle it explicitly as: **`TABLE III: INDICATIVE LITERATURE CONTEXT (NON-COMPARABLE DATASETS, CLASSES, AND SPLITS)`**.
  2. Add columns for **Dataset**, **Task (Binary vs. Multi-Class)**, and **Split Protocol**.
  3. Fix Kurup et al. `[18]` method from `"Conventional CNN"` to `"CapsuleNet"`.
  4. Replace the superiority claims in Section III.F with:
     > *"Table III summarizes representative prior studies for contextual reference only; because these works differ in dataset composition, class taxonomy, and split protocols, direct numerical ranking against our BR35H results is not claimed. Controlled head-to-head comparisons are instead established in Table I across all seven architectures evaluated on identical splits."*

---

## 4. Tone-Down Rewrites (Exact Before → After Table)

Every overstated claim below was extracted verbatim from your PDF. Replace each with the neutral, peer-review-ready IEEE phrasing on the right:

| Location in PDF | Original Overstated Phrase (Remove) | Peer-Review-Ready IEEE Rewrite (Use Instead) |
| :--- | :--- | :--- |
| **Sec. III.D (p. 4)** | *"was the **definitive optimal architecture** in the comparative study, with an **unparalleled overall accuracy** of 99%."* | *"achieved the highest overall test accuracy (`<Acc>%`) among the evaluated architectures on the BR35H benchmark."* |
| **Sec. III.D (p. 5)** | *"obtained a **perfect precision score of 1.00** for the tumor class. This metric corresponds to the **complete removal of false-positive diagnoses** in the validation subset."* | *"achieved a tumor-class precision of `<Prec>` (`FP = <FP>` on the 600-image locked test set), indicating a low false-positive rate under the evaluated split."* |
| **Fig. 9 caption (p. 5)** | *"highlighting the **flawless precision (1.00)** achieved for positive tumor detection."* | *"showing the test-set class distribution (`TN = <TN>`, `FP = <FP>`, `FN = <FN>`, `TP = <TP>`) for the hybrid SVM classifier."* |
| **Sec. III.D (p. 5)** | *"This **state-of-the-art diagnostic reliability** was achieved in a training time of only 1.10 seconds."* | *"The SVM classifier fitted the extracted feature vectors in `<classifier_fit_s> s` (following `<backbone_train_s> s` of backbone fine-tuning and `<feat_extract_train_s> s` of feature extraction)."* |
| **Sec. III.D (p. 5)** | *"ROC analysis explicitly confirms the **mathematical superiority** of this pipeline, with an Area Under the Curve approaching unity (0.999)."* | *"ROC analysis indicates strong threshold-independent separability on the locked test set (`AUC = <AUC>`)."* |
| **Sec. III.D (p. 5)** | *"This near-perfect AUC **mathematically proves** that the SVM’s Radial Basis Function (RBF) kernel was able to successfully map the extracted deep features into a **perfectly distinct** maximum-margin hyperplane, making it the **most clinically viable** and computational resource-efficient diagnostic framework evaluated."* | *"This high AUC indicates that the RBF-kernel SVM effectively separates the extracted deep feature embeddings on this dataset, offering a favorable trade-off between classification accuracy and downstream classifier retraining speed; prospective clinical validation remains necessary before clinical deployment."* |
| **Fig. 10 caption (p. 5)** | *"The near-unity AUC (0.999) **mathematically proves the optimal separation** of extracted spatial features..."* | *"ROC curve for the EfficientNetB0 + RBF-SVM hybrid pipeline on the locked BR35H test set (`AUC = <AUC>`)."* |
| **Sec. IV (p. 5–6)** | *"demonstrates the **superiority** of hybrid feature-extraction pipelines over monolithic deep learning in neuro-oncology."* | *"demonstrates that decoupling EfficientNetB0 feature extraction from classical RBF-SVM classification achieves competitive or improved accuracy relative to end-to-end baselines on BR35H while enabling fast classifier retraining."* |

---

## 5. Irrelevant Citations Audit (Section V References)

Audit of all **18 references** in your PDF:

| Ref | Topic in PDF | Verdict | Action |
| :--- | :--- | :--- | :--- |
| **`[1]`** | Badža & Barjaktarović (2020) — Brain tumor MRI CNN | **Keep** | On-topic. Note in Table III that it uses 3-class Figshare MRI. |
| **`[2]`** | Sahu et al. (2021) — Transfer learning for brain tumor classification | **Keep** | On-topic. Verify exact DOI/page numbers before camera-ready. |
| **`[3]`** | Chen et al. (2023) — **IgA nephropathy (kidney pathology)** | **REMOVE** | Off-topic (renal histopathology, not brain MRI). Remove `[3]` from Sec. I citations. |
| **`[4]`** | Wu et al. (2024) — Federated learning in medical imaging | **Optional Remove** | Federated learning is not used in this paper; consider removing to keep Sec. I focused. |
| **`[5]`** | Raghuvanshi & Dhariwal (2023) — VGG16 for brain tumors | **Keep** | On-topic. |
| **`[6]`** | Kansal et al. (2026) — Authors' prior RAEEUCCI brain MRI paper | **Keep** | On-topic prior work; ensure neutral third-person phrasing. |
| **`[7]`** | Nassar et al. (2024) — Hybrid deep learning for MRI brain tumors | **Keep** | Directly on-topic. |
| **`[8]`** | Sravani et al. (2024) — **Lung cancer** (VGG16/InceptionV3) | **REMOVE** | Off-topic (lung cancer, not brain MRI). Remove `[8]` from Sec. I. |
| **`[9]`** | Bakasa & Viriri (2023) — **Pancreas cancer** (VGG16 + XGBoost) | **REMOVE** | Off-topic (pancreatic cancer, not brain MRI). Replace with a brain-MRI hybrid deep-feature + SVM/RF reference (e.g., Kang et al., *IEEE Access*, 2021). |
| **`[10]`** | Hasan et al. (2024) — **Diabetes prediction** (AutoML + XAI) | **REMOVE** | Off-topic (tabular diabetes, not MRI). Remove `[10]` from Sec. I. |
| **`[11]`** | Rezaei et al. (2022) — 3D CNNs for brain tumor MRI volumes | **Keep** | On-topic (also supports your 2D vs. 3D limitation). Verify DOI. |
| **`[12]`** | Vaswani, Thakur, & Sharma (2023) — ViT hybrid for brain tumors | **Verify / Keep** | On-topic, **but verify exact author names and DOI on ScienceDirect** before submission. |
| **`[13]`** | Rahman et al. (2024) — XAI (Grad-CAM, LIME) for brain tumors | **Verify / Keep** | On-topic; verify exact DOI on ScienceDirect before submission. |
| **`[14]`** | Rashmi et al. (2025) — Brain tumor MRI (CNN + morphological) | **Keep** | On-topic. |
| **`[15]`** | Kumar et al. (2024) — ML for brain tumor classification | **Keep** | On-topic. |
| **`[16]`** | Gottipati & Thumbur (2024) — Brain tumor MRI (LBP + HOG) | **Keep** | On-topic. |
| **`[17]`** | Chauhan et al. (2024) — BT-CNN for brain tumour MRI | **Keep** | On-topic. |
| **`[18]`** | Kurup et al. (2019) — Brain tumor MRI (**CapsuleNet**) | **Keep (Fix Table II)** | On-topic, but correct Table II label from `"Conventional CNN"` to `"CapsuleNet"`. |

**Suggested replacement citations** (after removing `[3]`, `[8]`, `[9]`, `[10]`):
- **EfficientNet paper**: M. Tan and Q. Le, *"EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks,"* in *Proc. ICML*, 2019, pp. 6105–6114. (Essential since EfficientNetB0 is your core backbone!)
- **Hybrid deep features + SVM/ML for brain MRI**: J. Kang, Z. Ullah, and J. Gwak, *"MRI-Based Brain Tumor Classification Using Ensemble of Deep Features and Machine Learning Classifiers,"* *Sensors*, vol. 21, no. 6, p. 2222, 2021.
- **BR35H / SARTAJ dataset citations**: Cite the Kaggle dataset sources (`ahmedhamada0/brain-tumor-detection` for BR35H and `sartajbhuvaji/brain-tumor-classification-mri` for SARTAJ) explicitly in Section V.

---

## 6. Ready-to-Paste New Paper Sections

### 6.1 Subsection II.E: Hyperparameters, Training Protocol, and Reproducibility
*(Paste at the end of Section II — fill bracketed `<values>` from `results_review/hyperparameters.json`.)*

> **E. Hyperparameters, Training Protocol, and Reproducibility**
>
> All experiments were executed with a fixed global random seed (`seed = 42`) across NumPy, TensorFlow/Keras, and scikit-learn to ensure deterministic data partitioning and reproducible training. The BR35H dataset (3,000 images: 1,500 tumor, 1,500 non-tumor) was partitioned via stratified sampling into 70% training (`n = 2,100`), 10% validation (`n = 300`), and 20% locked test (`n = 600`) subsets. Model selection, early stopping, and learning-rate scheduling monitored validation loss exclusively; the locked test set was never accessed during training or hyperparameter tuning.
>
> All input scans were resized to `224 × 224 × 3` (`float32`, `[0, 255]`). Training batches underwent MRI-safe online augmentation (`RandomFlip("horizontal")`, `RandomRotation(±5%)`, `RandomZoom(±8%)`) active only during training. The 4-block Custom CNN (`32 → 64 → 128 → 256` filters, `3 × 3` kernels, Batch Normalization, `2 × 2` Max-Pooling, GAP, `Dense(128, ReLU)`, `Dropout(0.5)`, `Dense(1, sigmoid)`) applied internal `1/255` rescaling and was trained with Adam (`lr = 1e-3`, batch size `32`, max `30` epochs, `EarlyStopping(patience=5, restore_best_weights=True)`, `ReduceLROnPlateau(factor=0.5, patience=3)`).
>
> All four ImageNet transfer-learning backbones (VGG16, ResNet50, MobileNetV2, and EfficientNetB0) used their native internal preprocessing and a uniform classification head (`GAP → Dense(128, ReLU) → Dropout(0.5) → Dense(1, sigmoid)`), trained via a two-phase protocol: Phase 1 froze the convolutional base (`10` epochs, Adam `lr = 1e-3`), and Phase 2 unfroze the top convolutional layers while keeping all `BatchNormalization` layers frozen (`15` epochs, Adam `lr = 1e-5`, `EarlyStopping(patience=5)`). For the hybrid pipelines, 1,280-dimensional GAP embeddings from the fine-tuned EfficientNetB0 backbone were standardized using a training-set-only `StandardScaler` and classified by (i) a Random Forest (`n_estimators = 100`, `random_state = 42`) and (ii) an RBF-kernel SVM (`C = 1.0`, `gamma = "scale"`, `probability = True`, `random_state = 42`). Five-fold stratified cross-validation and five-fold duplicate-group-disjoint cross-validation (`StratifiedGroupKFold`) were conducted alongside exact pairwise McNemar's tests (`scipy.stats.binomtest`). Complete software versions, hardware specifications, and hyperparameter configurations are archived in `results_review/hyperparameters.json`.

---

### 6.2 Subsection III.G (or IV.A): Limitations and Future Work
*(Paste before Section IV Conclusion, or as the final subsection of Section III.)*

> **Limitations and Future Work**
>
> Several methodological and clinical limitations must be considered when interpreting these results:
>
> 1. **Dataset Near-Duplicate Structure (BR35H)**: Our cryptographic and perceptual hashing audit (`MD5` + 64-bit `dHash` including horizontal flips) revealed exact and near-duplicate scans within BR35H (`<n_exact_md5_pairs>` exact pairs; `<n_near_hflip_groups>` near-duplicate/flip clusters; `<unique_scan_units>` unique scan units). Under standard stratified splitting, near-duplicate leakage can inflate apparent test accuracy. While our 5-fold group-disjoint cross-validation (`StratifiedGroupKFold`, zero group overlap) quantifies performance without duplicate leakage, future benchmarks should rely on patient-ID-verified clinical cohorts.
> 2. **2D Pre-Selected Slices vs. 3D Volumetric DICOM Data**: BR35H provides 2D JPEG/PNG slices lacking patient identifiers, scanner metadata, and multi-sequence MRI context (T1, T1ce, T2, FLAIR). Real-world neuro-oncology workflows operate on 3D volumetric DICOM/NIfTI studies where 3D or multi-slice architectures are required to capture full lesion extent.
> 3. **Binary Detection vs. Multi-Class Tumor Grading**: The primary BR35H task is binary (tumor vs. no tumor). Although our external SARTAJ transfer experiment evaluates 4-class discrimination (glioma, meningioma, pituitary, no tumor), clinical triage ultimately requires fine-grained tumor subtyping, WHO grading, and pixel-level segmentation.
> 4. **External Domain Shift**: Cross-dataset evaluation on deduplicated SARTAJ scans reflects realistic domain shift across acquisition protocols, contrast distributions, and slice orientations; accuracy drops relative to in-domain BR35H testing highlight the need for domain adaptation and multi-center training.
> 5. **End-to-End Footprint and Clinical Deployment**: Although fitting the hybrid SVM classifier takes `<classifier_fit_s> s`, inference still requires executing the EfficientNetB0 feature extractor (`<total_params>` parameters, `<disk_size_mb> MB` combined `.keras` + `.joblib` footprint, `<inf_ms_bs1> ms/image` at batch size 1). Thus, the hybrid design primarily accelerates classifier retraining and modular experimentation rather than eliminating neural network compute at inference time.
> 6. **No Prospective Clinical Validation**: This study is a retrospective computational benchmark on public datasets and has not undergone prospective multi-center clinical validation, radiologist reader studies, or regulatory review (e.g., FDA/CE). Future work will extend this framework to multi-modal 3D MRI cohorts (e.g., BraTS), post-hoc probability calibration, Grad-CAM explainability validation with neuroradiologists, and quantized edge deployment.
