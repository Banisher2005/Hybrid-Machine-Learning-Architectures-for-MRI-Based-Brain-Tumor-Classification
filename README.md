# Hybrid Machine Learning Architectures for MRI-Based Brain Tumor Classification

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![TensorFlow / Keras](https://img.shields.io/badge/TensorFlow-2.x%20%2F%20Keras-FF6F00.svg)](https://www.tensorflow.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-F7931E.svg)](https://scikit-learn.org/)
[![Dataset: BR35H](https://img.shields.io/badge/Dataset-BR35H%20MRI-20BEFF.svg)](https://www.kaggle.com/datasets/ahmedhamada0/brain-tumor-detection)

> **Branch Notice (`Iteration2` — Anti-Overfitting & Generalization Upgrade)**  
> - **Iteration 1 Baseline Backup:** Branch [`Iteration1`](https://github.com/Banisher2005/Hybrid-Machine-Learning-Architectures-for-MRI-Based-Brain-Tumor-Classification/tree/Iteration1) preserves the exact original reproduction + IEEE report (`REPORT_ITERATION1.md`).  
> - **Iteration 2 Full Report:** See [`REPORT_ITERATION2.md`](REPORT_ITERATION2.md) for the BR35H near-duplicate leakage audit (94.83% contamination in random splits), zero-leakage **Protocol B (Group-Disjoint)** benchmark (**98.38% accuracy**, **0.9989 ROC-AUC**, **1.46 pp** Train–Test gap, **0.0128 ECE**), **Protocol A** (**99.33%** Fused Reg-RF / **99.17%** EffNetB0-TTA SVM with **0.0050 ECE**), and **Grad-CAM** clinical explainability.  
> - **Kaggle GPU Kernel (Iteration 2):** [banisher/hybrid-ml-mri-brain-tumor-iteration2](https://www.kaggle.com/code/banisher/hybrid-ml-mri-brain-tumor-iteration2) (`notebooks/brain_tumor_hybrid_iteration2_kaggle.ipynb`).

Official code repository for the research paper:

> **A Comparative Evaluation of Deep Learning and Hybrid Machine Learning Architectures for MRI-Based Brain Tumor Classification**  
> Tejasvin Kansal, Abhinav Kumar, Atharv Thombare, Krisheka Harikrishnan, Sowmya Natarajan, Harisudha Kuresan  
> *SRM Institute of Science and Technology, Kattankulathur, Tamil Nadu, India*

---

## Overview & Key Findings

Accurate, fast, and reliable binary classification of brain MRI scans (*Tumor* vs. *Healthy*) is critical for clinical decision support. This repository provides both a **modular Python pipeline** (`run_all.py` + `src/`) and a **self-contained Kaggle GPU notebook** (`notebooks/brain_tumor_hybrid_kaggle.ipynb`) reproducing all four architectures evaluated in our study on the **BR35H Brain Tumor Detection 2020** dataset (3,000 scans; 1,500 Tumor / 1,500 Healthy; stratified 80/20 split).

### Key Takeaways

- **Highest Accuracy & Zero False Positives**: The proposed **Deep Features + SVM (RBF)** hybrid achieves **99.00% test accuracy**, **1.00 precision**, **0.98 recall**, **0.99 F1-score**, and **0.9997 ROC-AUC** on the held-out 600-image test set.
- **Dramatic Classifier Speedup**: Once 1280-D deep features are extracted from the fine-tuned EfficientNetB0 backbone, fitting the RBF-SVM classifier takes just **1.10 s** (and Random Forest **6.66 s**), compared to **190.64 s** for training the Custom CNN baseline from scratch and **~350 s** for end-to-end two-phase EfficientNetB0 fine-tuning.
- **Leak-Free Experimental Protocol**: Dataset splitting (`stratify=y`, `random_state=42`) strictly precedes feature scaling; `StandardScaler` is fit exclusively on the training embeddings and applied to the test embeddings.

---

## Architecture & Methodology

All 3,000 grayscale MRI scans are converted to 3-channel RGB, resized to `224 × 224`, and stored as `float32` tensors in the raw `[0, 255]` intensity range before a stratified 80/20 split (`2,400` train / `600` test).

> **Critical Preprocessing Distinction**  
> Global division by `255.0` is intentionally **not** performed during dataset loading:
> - **Custom CNN Baseline** performs pixel normalization internally via an explicit `Rescaling(1.0 / 255.0)` layer inside the model.
> - **EfficientNetB0** receives raw `[0, 255]` `float32` images directly because `tf.keras.applications.EfficientNetB0` includes its own built-in preprocessing layers. Scaling inputs to `[0, 1]` externally causes double-normalization and severe accuracy degradation.

### Evaluated Models

1. **Model 1 — Custom CNN (Baseline, From Scratch)**
   - Internal `Rescaling(1.0 / 255.0)` → 4 sequential blocks of `Conv2D(3×3, same, ReLU) → BatchNormalization → MaxPooling2D(2×2)` with filter widths `32 → 64 → 128 → 256` → `GlobalAveragePooling2D` → `Dense(128, ReLU)` → `Dropout(0.5)` → `Dense(1, Sigmoid)`.
   - Trained with Adam (`lr=1e-3`), binary cross-entropy, `ReduceLROnPlateau`, and `EarlyStopping(patience=5, restore_best_weights=True)`.

2. **Model 2 — EfficientNetB0 (End-to-End, Two-Phase Transfer Learning)**
   - Built with the Keras Functional API: `Input((224, 224, 3))` → `EfficientNetB0(weights='imagenet', include_top=False)` → `GlobalAveragePooling2D(name='deep_features')` → `Dense(128, ReLU)` → `Dropout(0.5)` → `Dense(1, Sigmoid)`.
   - **Phase 1 (Head Warm-up)**: Freeze the EfficientNetB0 backbone and train the classification head with Adam (`lr=1e-3`).
   - **Phase 2 (Fine-Tuning)**: Unfreeze the backbone while keeping all `BatchNormalization` layers frozen (`layer.trainable = False`) to preserve ImageNet running statistics, then fine-tune with a low learning rate (`lr=1e-5`), `ReduceLROnPlateau`, and `EarlyStopping`.

3. **Model 3 — Deep Features + Random Forest (Hybrid)**
   - Truncate the fine-tuned EfficientNetB0 at the `deep_features` (`GlobalAveragePooling2D`) layer to extract **1280-D** feature vectors.
   - Standardize features via `StandardScaler` (fit on `X_train_features` only) → `RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)`.

4. **Model 4 — Deep Features + SVM (Proposed Optimal Hybrid)**
   - Same leak-free standardized **1280-D** deep embeddings → `SVC(kernel='rbf', probability=True, random_state=42)`.

---

## Benchmark Results

### Table I — Comparative Performance Metrics (Tumor Class)

| Model | Architecture Type | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Training Time |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Custom CNN | Baseline (From Scratch) | 96.67% | 0.95 | 0.98 | 0.97 | 0.9927 | 190.64 s |
| EfficientNetB0 | End-to-End (2-Phase Fine-Tuning) | 98.60% | 0.98 | 0.98 | 0.98 | 1.0000 | ~350 s |
| Deep Features + Random Forest | Hybrid (100 Estimators) | 98.33% | 0.99 | 0.98 | 0.98 | 0.9991 | 6.66 s |
| **Deep Features + SVM (Proposed)** | **Hybrid (RBF Kernel)** | **99.00%** | **1.00** | **0.98** | **0.99** | **0.9997** | **1.10 s** |

*Note: Training times for the hybrid classifiers (6.66 s and 1.10 s) measure classical classifier fitting on the extracted 1280-D deep feature embeddings; EfficientNetB0 fine-tuning (~350 s) is performed once to produce the shared feature extractor.*

### Table II — Comparison with Existing Literature

| Study | Methodology | Accuracy |
| :--- | :--- | :---: |
| Kurup et al. [18] | Conventional CNN | 92.60% |
| Badža et al. [1] | Deep CNN | 94.00% |
| Rashmi et al. [14] | Hybrid CNN with morphological features | 96.50% |
| Proposed Study (Baseline) | Custom CNN | 96.67% |
| **Proposed Study (Optimal)** | **Deep Features + SVM (RBF)** | **99.00%** |

---

## Repository Structure

```text
Hybrid-Machine-Learning-Architectures-for-MRI-Based-Brain-Tumor-Classification/
├── README.md                                  # Project overview, benchmarks, and quickstart
├── REPRODUCE.md                               # Detailed Kaggle & local reproduction guide
├── requirements.txt                           # Python dependencies
├── config.py                                  # Centralized hyperparameters, seeds, and paths
├── run_all.py                                 # End-to-end CLI pipeline orchestrator
├── .gitignore                                 # Ignore rules for datasets, caches, and outputs
├── src/
│   ├── __init__.py                            # Package exports
│   ├── data.py                                # BR35H auto-discovery, audit, loading, stratified split
│   ├── models.py                              # Custom CNN & two-phase EfficientNetB0 models
│   ├── hybrid.py                              # 1280-D feature extraction, StandardScaler, RF & SVM
│   └── evaluation.py                          # Metrics, 95% bootstrap CIs, and 300 DPI figures
├── notebooks/
│   ├── brain_tumor_hybrid_kaggle.ipynb        # Self-contained Kaggle GPU notebook
│   └── kernel-metadata.json                   # Kaggle CLI push configuration template
└── tests/
    └── test_pipeline.py                       # Automated unit, static, and smoke tests
```

---

## Quickstart on Kaggle (Recommended)

The notebook `notebooks/brain_tumor_hybrid_kaggle.ipynb` is completely self-contained (no manual `.py` uploads required), auto-discovers the BR35H dataset under `/kaggle/input`, and writes all metrics and 300 DPI figures to `/kaggle/working/results/`.

### Option A — Direct Upload via Kaggle Web UI

1. Create a new Notebook on [Kaggle](https://www.kaggle.com/code) and choose **File → Import Notebook**, then upload `notebooks/brain_tumor_hybrid_kaggle.ipynb`.
2. Click **Add Input** and attach the BR35H dataset: `ahmedhamada0/brain-tumor-detection`.
3. Under **Notebook Options**:
   - **Accelerator**: `GPU T4 x2` (or `GPU P100`)
   - **Internet**: `On` *(required to download ImageNet weights for EfficientNetB0)*
4. Click **Run All**.

### Option B — Push via Kaggle CLI

1. Install and authenticate the Kaggle CLI (`pip install kaggle`, place `kaggle.json` in `~/.kaggle/`).
2. Edit `notebooks/kernel-metadata.json` and replace `YOUR_KAGGLE_USERNAME` in the `"id"` field with your Kaggle username.
3. Push the kernel directly:

```bash
kaggle kernels push -p notebooks
```

For full troubleshooting, expected runtime, and output artifact details, see [REPRODUCE.md](REPRODUCE.md).

---

## Quickstart Locally

### 1. Clone & Install Dependencies

```bash
git clone https://github.com/Banisher2005/Hybrid-Machine-Learning-Architectures-for-MRI-Based-Brain-Tumor-Classification.git
cd Hybrid-Machine-Learning-Architectures-for-MRI-Based-Brain-Tumor-Classification
pip install -r requirements.txt
```

### 2. Prepare the BR35H Dataset

Download `ahmedhamada0/brain-tumor-detection` from Kaggle and place the `no/` and `yes/` folders under `./Dataset/` (or pass `--data-dir /path/to/dataset`):

```bash
kaggle datasets download -d ahmedhamada0/brain-tumor-detection -p ./Dataset --unzip
```

### 3. Run the Full Benchmark Pipeline

```bash
python run_all.py
```

Custom options are available via CLI flags (`--data-dir`, `--output-dir`, `--epochs`, `--phase1-epochs`, `--phase2-epochs`, `--batch-size`, `--max-samples-per-class`, `--seed`, `--save-models`, `--verbose`):

```bash
python run_all.py --data-dir ./Dataset --output-dir ./results --epochs 30 --phase1-epochs 10 --phase2-epochs 15 --batch-size 32 --save-models
```

### 4. Fast Smoke Test (Verification Run)

To quickly validate the pipeline end-to-end on a small subset (20 images/class, 1 epoch/phase, 50 bootstrap resamples) without downloading ImageNet weights:

```bash
python run_all.py --smoke-test --no-pretrained
```

To run the automated test suite:

```bash
pytest tests/test_pipeline.py
```

---

## Citation

If you find this code or methodology useful in your research, please cite our paper:

```bibtex
@inproceedings{kansal2025comparative,
  title     = {A Comparative Evaluation of Deep Learning and Hybrid Machine Learning Architectures for MRI-Based Brain Tumor Classification},
  author    = {Kansal, Tejasvin and Kumar, Abhinav and Thombare, Atharv and Harikrishnan, Krisheka and Natarajan, Sowmya and Kuresan, Harisudha},
  institution = {SRM Institute of Science and Technology, Kattankulathur, Tamil Nadu, India},
  year      = {2025},
  url       = {https://github.com/Banisher2005/Hybrid-Machine-Learning-Architectures-for-MRI-Based-Brain-Tumor-Classification}
}
```
