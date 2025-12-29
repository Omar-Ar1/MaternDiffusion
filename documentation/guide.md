This documentation package provides a comprehensive guide to the **Pathology Detection** repository. It is designed to help new contributors, researchers, and developers understand the architecture, data flow, and usage of this 3D Anomaly Detection system.

---

# Project Documentation: 3D Dental Pathology Detection via Diffusion Models

## 1. Project Overview

This repository implements a **3D Anomaly Detection System** specifically designed for dental pathologies (e.g., caries, lesions) using Volumetric Data (CBCT/MRI).

**Core Methodology:**
The system primarily utilizes **Denoising Diffusion Probabilistic Models (DDPM)** trained solely on *healthy* tooth volumes. During inference, the model attempts to reconstruct input volumes. Since the model has only learned the distribution of healthy anatomy, it fails to accurately reconstruct pathological features. The difference (residual) between the input and the reconstruction highlights the anomaly.

**Key Features:**

* **3D Diffusion & VAE Architectures:** Specialized 3D U-Nets and VAEs for volumetric data.
* **Advanced Noise Schedulers:** Support for Gaussian, Matern, and Simplex noise (efficient for 3D textures).
* **Robust Evaluation:** Automated threshold calibration, uncertainty estimation via Monte Carlo sampling, and voxel-wise anomaly mapping.
* **Medical Data Handling:** Patient-level stratification to prevent data leakage and support for sparse pathological datasets.

---

## 2. Directory Structure & Architecture

The codebase is organized into a modular structure separating configuration, data, modeling, and execution logic.

### `src/pathology/`

The core library of the project.

* **`config/`**: Centralized configuration management.
* `defaults.py`: Defines command-line arguments for training (e.g., learning rate, epochs) and inference (e.g., thresholds, `t*`). It separates `get_train_parser` and `get_inference_parser` to ensure clean argument handling.


* **`data/`**: Data loading and preprocessing.
* `dataset.py`: Contains `ToothNPYDataset`. It handles loading `.npy` volumes, dynamic normalization (12-bit vs 16-bit support), and crucial patient-level splitting to ensure valid validation.
* `mri_data.py`: Loaders for MRI datasets (NIfTI/NPY), supporting slice selection strategies.


* **`models/`**: Neural network architectures.
* `diffusion.py`: Implements `GaussianDiffusion` logic, including `q_sample` (forward noise) and `p_sample`/`ddim_sample` (reverse denoising).
* `vae.py`: A 3D Variational Autoencoder implementation with spatial latent representations.
* `cnn.py`: Baselines including ResNet3D, DenseNet3D, and EfficientNet3D.


* **`engine/`**: PyTorch Lightning training logic.
* `trainer_diffusion.py`: The `DiffusionSystem` class defines the training step (MSE loss between predicted and actual noise), validation visualization, and EMA (Exponential Moving Average) weight handling.


* **`utils/`**: Helper functions.
* `anomaly.py`: The "brain" of the inference phase. Handles reconstruction error calculation (MSE/SSIM), smoothing, and uncertainty mapping.



### `scripts/`

Executable entry points for the workflow.

* `train_diffusion.py`: Main training script for the diffusion model.
* `inference_diffusion.py`: Script for loading checkpoints, finding the optimal noise level, and generating anomaly scores.
* `train_vae.py`: Training script for the VAE baseline.
* `compute_metrics.py`: Standalone metric calculation.

---

## 3. Data Pipeline & Logic

The system relies on a specific data format and directory structure.

### Expected Input Format

* **Format:** `.npy` (NumPy arrays).
* **Naming Convention:** `VolumeID_NXX.npy` (where `VolumeID` is the patient/scan ID and `XX` is the tooth number).
* **Folder Structure:**
```text
data_root/
├── volume1_N11.npy
├── volume1_N12.npy
└── ...
mask_root/
├── volume1_N11_mask.npy
└── ...

```



### Preprocessing Flow (`dataset.py`)

1. **Loading:** Volumes are loaded and cast to float.
2. **Dynamic Normalization:** The code detects if the volume is 12-bit (max 4095) or 16-bit and normalizes it to the range `[-1, 1]`.
3. **Splitting:**
* **Healthy Data:** Split into Train/Val/Test. Crucially, the split is **group-wise by CBCT ID**. This means all teeth from "Patient A" go into *only* one split to avoid data leakage.
* **Pathological Data:** Split into Val/Test. It explicitly excludes patients present in the Healthy Train/Val sets to ensure the model is tested on unseen individuals.



---

## 4. Model Architecture: 3D Diffusion

### The Network (`UNet3D_Eps`)

The backbone is a 3D U-Net that predicts the noise  added to the image.

* **Conditioning:** Time embeddings (sinusoidal) and optional Tooth ID embeddings (using FDI notation factors: type, jaw, side) are injected via FiLM (Feature-wise Linear Modulation) layers.
* **Attention:** Includes Flash Attention blocks in the bottleneck and lower decoder stages for global context.

### The Diffusion Process (`GaussianDiffusion`)

* **Forward Process ():** Adds noise to the healthy image.
* *Noise Types:* Supports standard Gaussian, but also **Simplex** and **Matern** noise. These correlated noise types better simulate the biological texture of teeth/tissues in 3D, making the denoising task more representative of real anomaly correction.


* **Reverse Process ():** The network predicts the noise. The system uses **DDIM sampling** (Denoising Diffusion Implicit Models) for faster deterministic sampling during inference.

---

## 5. Workflow Guide

### Phase 1: Training (Healthy Data Only)

To train the model to learn the distribution of healthy teeth.

**Command:**

```bash
python scripts/train_diffusion.py \
  --data_root ./data/teeth_volume \
  --mask_root ./data/teeth_masks \
  --save_dir runs/my_experiment \
  --noise_type simplex_fbm \
  --batch_size 16

```

**Process:**

1. Initializes `ToothNPYDataset` (Healthy=True).
2. Wraps `UNet3D_Eps` in `DiffusionSystem`.
3. Trains using MSE loss between predicted noise and added noise.
4. Saves checkpoints based on Validation EMA Loss.

### Phase 2: Inference & Anomaly Detection

To detect pathologies in new data.

**Command:**

```bash
python scripts/inference_diffusion.py \
  --checkpoint runs/my_experiment/checkpoints/last.ckpt \
  --output_dir results/ \
  --t_star 250

```

**The Logic ( Strategy):**
The standard diffusion anomaly detection pipeline implemented here is:

1. **Corrupt:** Take an input volume  (potentially pathological). Add noise up to timestep  (a hyperparameter, e.g., 250/1000).
2. **Denoise:** Use the model to reverse the process from  back to .
3. **Compare:** If the tooth was healthy, it will persist as is. If pathological, it will look "healed" (healthy), creating a large difference map.

### Phase 3: Evaluation

Calculated automatically in `inference_diffusion.py` or via `compute_metrics.py`.

* **Metrics:** AUROC, AUPRC, Sensitivity, Specificity.
* **Thresholding:** The system automatically calibrates the decision threshold using the *Healthy Validation* set (e.g., setting threshold at 95th percentile of healthy reconstruction errors).
* **Visuals:** Generates slices showing Input, Reconstruction, Error Map, and Uncertainty Map.

---

## 6. Key Utility: `anomaly.py`

This module is critical for interpreting results.

* **`ReconstructionErrorAnalyzer`**:
* Computes the "Anomaly Map".
* Supports `mse`, `mae`, or `combined` (MAE + Structural Similarity Index SSIM).
* Applies a 3D Gaussian smoothing kernel to the error map to reduce noise and highlight contiguous anomaly regions.


* **`UncertaintyEstimator`**:
* Since diffusion is stochastic, we can sample multiple times.
* High variance between samples often correlates with anomalies or out-of-distribution data. This script runs Monte Carlo sampling to generate an uncertainty map alongside the error map.



---

## 7. Notes on Missing Assets

To run this code, you must provide:

1. **Data:** The code expects specific JSON metadata files (`teeth_cbct.json`, `folder_structure.json`) and the `.npy` volume directories.
2. **Checkpoints:** No pre-trained `.ckpt` files are included. You must train a model from scratch using Phase 1.

## 8. Best Practices for Extensions

* **Adding New Noise Types:** Modify `src/pathology/models/diffusion.py`. Add the generator logic in `__init__` and handle the sampling in `_get_noise`.
* **Changing Anomaly Metric:** Edit `ReconstructionErrorAnalyzer` in `src/pathology/utils/anomaly.py`. Currently, it supports combining pixel-wise error with SSIM. You could add perceptual loss (LPIPS) here.
* **New Data Modalities:** Create a new dataset class in `src/pathology/data/` similar to `ToothNPYDataset`, ensuring you handle the 3D normalization and splitting correctly.
