This is a comprehensive, technical documentation package for the **Pathology Detection** repository. It is written for developers and researchers who need to understand the internal mechanics, extend the functionality, or replicate the results.

---

# **Technical Documentation: 3D Dental Pathology Detection**

## **1. System Architecture Overview**

This system implements an unsupervised anomaly detection pipeline for 3D volumetric medical data (CBCT/MRI). It relies on **Generative Reconstruction**: the model is trained only on healthy anatomy and fails to reconstruct anomalous (pathological) regions, making them detectable via residual error maps.

### **Core Components**

1. **Data Ingestion**: 3D volume loading, dynamic bit-depth normalization, and strict patient-level splitting to prevent leakage.
2. **Generative Models**:
* **Diffusion (DDPM)**: Uses a 3D U-Net with Simplex/Matern noise injection for structurally coherent noise.
* **VAE**: A 3D Variational Autoencoder with spatial latents.


3. **Training Engine**: Built on PyTorch Lightning, managing EMA (Exponential Moving Average) weights and distributed training.
4. **Inference Engine**: Automates optimal noise level selection (), Monte Carlo uncertainty estimation, and voxel-wise anomaly mapping.

---

## **2. Directory Structure & Code Map**

### **Root Directory**

* `pyproject.toml`: Build system configuration (setuptools).
* `.gitignore`: Git exclusion rules.

### **`scripts/` (Entry Points)**

* `train_diffusion.py`: Main entry point for training DDPM. Handles dataset instantiation and Lightning Trainer setup.
* `train_vae.py`: Training script for the VAE baseline, including ELBO/SSIM loss logic.
* `inference_diffusion.py`: Performs restoration-based anomaly detection. Loads checkpoints, calculates , and saves error maps.
* `compute_metrics.py`: Advanced metric calculation (FID) using a custom DINOv3 volume encoder for 2.5D feature extraction.
* `snr_analysis.py`, `prepare_data.py`: Aux utilities for data analysis.

### **`src/pathology/` (Core Library)**

#### **`config/`**

* `defaults.py`: Centralized argument parsing. Defines distinct parsers for training (`get_train_parser`) and inference (`get_inference_parser`) to strictly separate concerns.

#### **`data/`**

* `dataset.py`: **Critical**. Implements `ToothNPYDataset`. Handles:
* **Normalization**: Detects 12-bit vs 16-bit range automatically.
* **Stratification**: `groupwise_split_by_cbct` ensures all teeth from one patient stay in the same split.


* `mri_data.py`: Loaders for NIfTI/MRI data.
* `transforms.py`: Monai-based 3D augmentations (Affine, Flip, Gaussian Noise).
* `data_utils.py`: `parse_batch` standardizes unpacking tuples `(vol, mask, id, info)` across healthy/pathological datasets.

#### **`models/`**

* `diffusion.py`: `GaussianDiffusion` class. Implements `q_sample` (add noise), `p_sample` (denoise), and `ddim_sample` (accelerated inference).
* **Conditioning**: Uses `UNet3D_Eps` with FiLM layers for time and tooth ID embeddings.


* `vae.py`: `VAE3D` with spatial latent dimensions () to preserve localization info.
* `ema.py`: `EMA` class. Maintains a shadow copy of model weights, updated via linear interpolation (`lerp_`) for stable validation.
* `cnn.py`: Standard 3D baselines (ResNet3D, DenseNet121) for supervised comparison.

#### **`engine/`**

* `trainer_diffusion.py`: PyTorch Lightning module.
* **Training Step**: Computes MSE between predicted noise  and actual noise .
* **Validation Step**: Swaps standard weights for EMA weights to compute loss, then swaps back.


* `callbacks.py`: `AnomalyEvaluationCallback`. Periodically halts training to run a full anomaly detection pass (finding optimal ) on the validation set.

#### **`utils/` (Math & Logic)**

* `anomaly.py`: **The Inference Brain**.
* `ReconstructionErrorAnalyzer`: Computes anomaly maps via MSE/SSIM + Gaussian Smoothing.
* `UncertaintyEstimator`: Runs Monte Carlo sampling (multiple reconstruction passes) to estimate epistemic uncertainty.
* `find_optimal_t_star`: Optimizes the noise level to maximize separation (Cohen's d) between healthy and pathological scores.


* `simplex_noise.py`: Generates 3D Simplex noise (raw, fractal, or gaussianized) to simulate tissue texture better than Gaussian noise. Includes `Cached`, `Async`, and `OnTheFly` generators.
* `matern_noise.py`: FFT-based generation of Matern-correlated noise, providing control over roughness/smoothness.
* `schedulers.py`: Beta schedules for VAE (Cyclic Annealing).

---

## **3. Detailed Workflow & Data Flow**

### **A. Data Pipeline (`src/pathology/data/dataset.py`)**

1. **Input**: NPY files (`VolID_NXX.npy`).
2. **Loading**: Checks bit-depth. If `max > 4095`, assumes 16-bit (norm by 65535); else 12-bit (norm by 4095). Maps to `[-1, 1]`.
3. **Splitting Logic**:
* **Healthy**: Uses `groupwise_split_by_cbct`. All volumes from `Patient_X` go to *either* Train, Val, or Test.
* **Pathological**: Explicitly excludes any `Patient_X` found in the Healthy Train/Val splits.


4. **Output**: Dictionary `{'volume': ..., 'mask': ...}` converted to Tensor.

### **B. Training Loop (Diffusion)**

1. **Initialization**: `scripts/train_diffusion.py` initializes `GaussianDiffusion` with specific noise config (e.g., `simplex_raw`).
2. **Forward Pass (`q_sample`)**:
* Samples time .
* Generates noise  using `AsyncSimplexNoise` or `MaternNoise`.
* Corrupts input : .


3. **Reverse Pass (Model)**:
* `UNet3D_Eps` receives  and  (and optional `tooth_id`).
* Predicts .


4. **Loss**: `diffusion_loss` computes MSE(). Supports mask weighting to prioritize tooth region over background.
5. **EMA**: `trainer_diffusion.py` updates EMA weights at batch end.

### **C. Inference & Anomaly Detection Algorithm**

Located in `inference_diffusion.py` and `src/pathology/utils/anomaly.py`.

1. **Selection of **:
* Iterates over candidate  values (e.g., 100, 200, ...).
* For each , reconstructs a subset of Healthy and Pathological validation data.
* Computes Anomaly Scores.
* Selects  that maximizes **Cohen's d** (statistical separation) between Healthy and Pathological distributions.


2. **Restoration**:
* Input  (potentially pathological).
* Add noise to : .
* Denoise using DDIM: .


3. **Error Mapping**:
* Compute voxel-wise difference: .
* Apply 3D Gaussian Smoothing () to reduce noise.


4. **Uncertainty (Optional)**:
* Repeat restoration  times with different noise samples at .
* Uncertainty map = Pixel-wise Standard Deviation of reconstructions.


5. **Scoring**:
* Aggregate map (Mean/Max/Percentile) to get a scalar anomaly score.
* Compare against threshold calibrated on Healthy Validation data (e.g., 95th percentile).



---

## **4. Configuration & Parameters**

Configuration is handled via `argparse` in `src/pathology/config/defaults.py`.

### **Critical Arguments**

| Argument | Default | Description |
| --- | --- | --- |
| `--noise_type` | `gaussian` | Type of noise for diffusion: `gaussian`, `simplex_raw`, `simplex_fbm`, `matern`. |
| `--shape` | `(64, 64, 32)` | Input volume dimensions (H, W, D). |
| `--diffusion_steps` | `1000` | Total steps () for diffusion. |
| `--anomaly_metric` | `combined` | Metric for error map: `mse`, `mae`, `ssim`, or `combined` (MAE+SSIM). |
| `--target_fpr` | `0.05` | Target False Positive Rate for threshold calibration. |
| `--octaves` | `6` | Complexity of Simplex noise (higher = more fine-grained texture). |
| `--use_mask_weighting` | `False` | If True, loss is weighted higher inside the tooth mask during training. |

---

## **5. How to Extend**

### **Adding a New Noise Type**

1. Define the generator in a new file under `src/pathology/utils/`.
2. Register the noise type in `GaussianDiffusion.__init__` in `src/pathology/models/diffusion.py`.
3. Add arguments to `src/pathology/config/defaults.py` if needed.

### **Adding a New Anomaly Metric**

1. Modify `ReconstructionErrorAnalyzer` in `src/pathology/utils/anomaly.py`.
2. Add a new method (e.g., `_compute_lpips`) and register it in `compute_error_map`.

### **Customizing the U-Net**

1. Modify `UNet3D_Eps` in `src/pathology/models/diffusion.py`.
2. To add Attention at different resolutions, modify the `self.downX` and `self.mid` definitions.

---

## **6. Troubleshooting & Notes**

* **Memory Issues**: Simplex noise generation can be memory-intensive. Use `--noise_type simplex_raw` with `AsyncSimplexNoise` (default in code) to offload generation to CPU threads.
* **Data Leakage**: The system prints a warning "WARNING: CBCT overlap detected!" if patient IDs overlap between splits. **Do not ignore this**.
* **NaN Losses**: If using mixed precision (`--amp`), ensure your data is strictly in `[-1, 1]`. Outliers in medical data can cause gradient explosions.
* **Missing Assets**: You must provide `teeth_cbct.json` and `folder_structure.json` in `data/`. These map filenames to patient metadata.