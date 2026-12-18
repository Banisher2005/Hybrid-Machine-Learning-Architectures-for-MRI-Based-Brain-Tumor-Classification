# Reproduction Guide

This guide provides step-by-step instructions to reproduce the experiments, benchmark tables, and 300 DPI publication figures from:

> **A Comparative Evaluation of Deep Learning and Hybrid Machine Learning Architectures for MRI-Based Brain Tumor Classification**  
> *Tejasvin Kansal, Abhinav Kumar, Atharv Thombare, Krisheka Harikrishnan, Sowmya Natarajan, Harisudha Kuresan*

---

## 1. Reproducing on Kaggle (Recommended)

Running on Kaggle provides a clean, GPU-accelerated environment with direct access to the BR35H dataset and zero local setup.

### Prerequisites
- A verified [Kaggle](https://www.kaggle.com/) account (phone verification is required to enable GPU accelerators and internet access).

### Step-by-Step Instructions (Web UI)

1. **Import the Self-Contained Notebook**
   - Go to [kaggle.com/code](https://www.kaggle.com/code) and click **+ New Notebook**.
   - Select **File → Import Notebook** and upload `notebooks/brain_tumor_hybrid_kaggle.ipynb`.

2. **Attach the BR35H Dataset**
   - In the right-hand **Input** panel, click **+ Add Input**.
   - Search for `ahmedhamada0/brain-tumor-detection` (*Br35H :: Brain Tumor Detection 2020*) and add it.
   - The notebook automatically searches `/kaggle/input` recursively for sibling `no/` and `yes/` folders—no path edits are required.

3. **Configure Hardware & Network Settings**
   - Open **Session Options** (right panel):
     - **Accelerator**: Select **GPU T4 x2** or **GPU P100**.
     - **Internet**: Toggle **On** *(required for Keras to download `EfficientNetB0` ImageNet weights)*.
     - **Persistence**: Optional (select **Files only** if you want `/kaggle/working/results/` preserved across sessions).

4. **Execute End-to-End**
   - Click **Run All** (or **Save Version → Save & Run All (Commit)** to generate a versioned run with downloadable outputs).

### Step-by-Step Instructions (Kaggle CLI)

1. Install and configure the Kaggle CLI:
   ```bash
   pip install kaggle
   ```
   Place your Kaggle API token at `~/.kaggle/kaggle.json` (Linux/macOS) or `%USERPROFILE%\.kaggle\kaggle.json` (Windows).

2. Open `notebooks/kernel-metadata.json` and update `"id"` with your Kaggle username:
   ```json
   "id": "YOUR_KAGGLE_USERNAME/hybrid-ml-mri-brain-tumor-classification"
   ```
   Verify that `"enable_gpu": true`, `"enable_internet": true`, `"code_file": "brain_tumor_hybrid_kaggle.ipynb"`, and `"dataset_sources": ["ahmedhamada0/brain-tumor-detection"]` are set.

3. Push and run on Kaggle:
   ```bash
   kaggle kernels push -p notebooks
   ```

### Expected Runtime on Kaggle GPU (T4 / P100)

| Stage | Approximate Runtime (GPU T4 / P100) |
| :--- | :--- |
| Dataset discovery, audit, loading & stratified split (3,000 MRI scans) | ~10 – 25 s |
| Model 1 — Custom CNN baseline (from scratch) | ~2 – 3.5 min |
| Model 2 — EfficientNetB0 (Phase 1 warm-up + Phase 2 fine-tuning) | ~5 – 6.5 min |
| 1280-D Deep Feature Extraction (train + test) | ~5 – 10 s |
| Model 3 — Random Forest (100 estimators) | ~5 – 8 s |
| Model 4 — SVM (RBF kernel, `probability=True`) | ~1 – 3 s |
| Evaluation, 95% bootstrap CIs, error analysis & 300 DPI plots | ~15 – 30 s |
| **Total End-to-End Runtime** | **~8 – 12 min** |

### Output Artifacts on Kaggle

All generated outputs from `notebooks/brain_tumor_hybrid_kaggle.ipynb` are saved under `/kaggle/working/results/` (or `./results/` if run locally):
- **Metrics & Tables**: `metrics_summary.csv`, `metrics_summary.json`, `literature_comparison.csv`, and `slice_analysis_resolution.csv` (Accuracy, Precision, Recall/Sensitivity, Specificity, F1-Score, ROC-AUC, 95% bootstrap confidence intervals, dataset audit summary, and wall-clock training times).
- **Publication Figures (300 DPI)** under `/kaggle/working/results/figures/`:
  - `eda_sample_mri_grid.png` and `eda_class_and_resolution.png` — Representative *Healthy* vs. *Tumor* scans and EDA class/resolution audit
  - `cm_*.png` and `confusion_matrices_grid.png` — Individual and 4-panel Confusion Matrices (`Blues` colormap, `Healthy` / `Tumor` labels)
  - `roc_*.png` and `roc_curves_combined.png` — Individual ROC curves and overlaid 4-model ROC comparison
  - `accuracy_vs_compute_time.png` — Dual-axis Classification Accuracy (%) vs. Compute Time (Seconds) chart
  - `history_custom_cnn.png` and `history_efficientnetb0.png` — Training/validation accuracy and loss curves
  - `deep_features_pca.png` and `error_analysis_misclassified.png` — Deep embedding visualization and FP/FN misclassified scan inspection
- **Saved Models** under `/kaggle/working/results/models/`: `custom_cnn.keras`, `efficientnetb0_finetuned.keras`, `deep_feature_scaler.joblib`, `hybrid_random_forest.joblib`, and `hybrid_svm_rbf.joblib`.

---

## 2. Reproducing Locally

### System Requirements
- **Python**: 3.10 or newer
- **Hardware**: CUDA-enabled NVIDIA GPU (8 GB+ VRAM recommended) for full training. CPU-only execution works for `--smoke-test` and unit tests, though full CNN + EfficientNetB0 training on CPU will be significantly slower.

### Step 1: Clone the Repository & Create a Virtual Environment

```bash
git clone https://github.com/Banisher2005/Hybrid-Machine-Learning-Architectures-for-MRI-Based-Brain-Tumor-Classification.git
cd Hybrid-Machine-Learning-Architectures-for-MRI-Based-Brain-Tumor-Classification

python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1

pip install --upgrade pip
pip install -r requirements.txt
```

### Step 2: Download the BR35H Dataset

**Option A — Kaggle CLI:**
```bash
kaggle datasets download -d ahmedhamada0/brain-tumor-detection -p ./Dataset --unzip
```

**Option B — Manual Download:**
1. Download the archive from [Kaggle: Br35H :: Brain Tumor Detection 2020](https://www.kaggle.com/datasets/ahmedhamada0/brain-tumor-detection).
2. Either extract it into `./Dataset/` so that `./Dataset/no/` and `./Dataset/yes/` exist, or place the zip archive as `./Dataset.zip` (auto-extracted by `src/data.py`).

### Step 3: Run the Pipeline

#### Full Reproduction Run
```bash
python run_all.py --data-dir ./Dataset --output-dir ./results
```

This writes `metrics_summary.csv` and `metrics_summary.json` to `./results/`, 300 DPI figures (`sample_mri_grid.png`, `cm_*.png`, `roc_*.png`, `roc_comparison_all_models.png`, `accuracy_vs_compute_time.png`, and `history_*.png`) to `./results/figures/`, and—when `--save-models` is passed—model artifacts (`custom_cnn.keras`, `efficientnet_b0.keras`, `deep_feature_scaler.joblib`, `hybrid_random_forest.joblib`, `hybrid_svm.joblib`) to `./results/models/`.

#### Available CLI Flags (`run_all.py`)

| Flag | Default | Description |
| :--- | :---: | :--- |
| `--data-dir` | Auto-discover | Explicit path to the BR35H dataset directory (containing `no/` and `yes/`) or `.zip` archive. If omitted, searches `/kaggle/input` → `./Dataset` → `./Dataset.zip`. |
| `--output-dir` | Auto | Directory where metrics and figures are written (`/kaggle/working/results` on Kaggle or `./results` locally). |
| `--epochs` | `30` | Maximum training epochs for Model 1 (Custom CNN baseline). |
| `--phase1-epochs` | `10` | Phase 1 epochs (frozen backbone head warm-up) for Model 2 (EfficientNetB0). |
| `--phase2-epochs` | `15` | Phase 2 fine-tuning epochs (unfrozen backbone with frozen `BatchNormalization`) for Model 2. |
| `--batch-size` | `32` | Mini-batch size for TensorFlow training and feature extraction. |
| `--max-samples-per-class` | `None` | Optional cap on images loaded per class for quick debugging. |
| `--smoke-test` | `False` | Runs a fast end-to-end verification pass (20 images/class, 1 epoch/phase, batch size 8, 50 bootstrap resamples). |
| `--no-pretrained` | `False` | Initializes EfficientNetB0 with `weights=None` for completely offline testing without downloading ImageNet weights. |
| `--seed` | `42` | Global random seed for Python, NumPy, TensorFlow, and scikit-learn. |
| `--save-models` | `False` | Saves trained Keras (`.keras`) and scikit-learn (`.joblib`) artifacts to `<output-dir>/models/`. |
| `--verbose` | `1` | Keras `fit()` verbosity level (`0`=silent, `1`=progress bar, `2`=one line/epoch). |

#### Fast Offline Smoke Test
```bash
python run_all.py --smoke-test --no-pretrained
```

#### Automated Verification Suite
```bash
pytest tests/test_pipeline.py
```

---

## 3. Reproducibility & Methodological Notes

To guarantee experimental rigor and prevent subtle implementation bugs, the pipeline enforces the following invariants:

1. **Global Seed Control (`SEED = 42`)**
   - Random seeds are fixed at `42` across Python (`random`), NumPy (`np.random`), TensorFlow (`tf.random`), the stratified `train_test_split`, `RandomForestClassifier`, and `SVC`.

2. **Strict Stratified Split & Zero Data Leakage**
   - The 3,000 BR35H scans (1,500 `no` / 1,500 `yes`) undergo a single stratified 80/20 split (`test_size=0.20, random_state=42, stratify=y`) before any model training or feature transformation.
   - In the hybrid stage (`src/hybrid.py`), `StandardScaler` is fit **strictly on `X_train_features`** (`scaler.fit_transform(X_train_features)`) and then applied to test features (`scaler.transform(X_test_features)`). Test set statistics never influence scaling or classifier training.

3. **Preprocessing Parity Across Architectures**
   - Images are loaded as RGB (`224 × 224 × 3`, `float32`) in `[0, 255]`.
   - `Custom CNN` normalizes inputs via an internal `Rescaling(1.0 / 255.0)` layer.
   - `EfficientNetB0` receives raw `[0, 255]` tensors directly so its internal ImageNet preprocessing operates accurately.
   - During Phase 2 fine-tuning, all `BatchNormalization` layers inside EfficientNetB0 remain frozen (`layer.trainable = False`) to prevent running-mean/variance drift on small batches.

4. **Hardware & GPU Nondeterminism Caveats**
   - Even with fixed random seeds, exact floating-point reproducibility on GPUs can vary slightly across CUDA/cuDNN versions, TensorFlow/Keras releases, and GPU architectures (e.g., T4 vs. P100 vs. RTX series) due to nondeterministic GPU reduction kernels.
   - Expect minor variance (typically within `±0.2% – 0.5%` accuracy and comparable ROC-AUC) relative to the published Table I numbers, while the relative ranking—with **Deep Features + SVM (RBF)** achieving the highest accuracy and fastest classifier training time—remains consistent.
   - Because `SVC(probability=True)` uses internal 5-fold cross-validation (Platt scaling) to calibrate ROC-AUC probabilities, minor ROC-AUC variations on the order of `1e-4` are normal across scikit-learn versions.
