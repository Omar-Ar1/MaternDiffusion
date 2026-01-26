# **3.D. Pathology Detection: Project Guide & Documentation**

This comprehensive guide provides an overview of the system architecture, core modules, and workflows for 3D/2D medical anomaly detection.

---

## **1. System Architecture**

The system follows a **Generative Reconstruction** paradigm for unsupervised anomaly detection:
- **Phase 1: Normality Modeling**: A generative model (Diffusion or VAE) is trained exclusively on "healthy" or "normal" anatomical volumes/slices.
- **Phase 2: Restoration**: During inference, a potentially pathological input is partially corrupted (noise) and سپس restored by the model. The model "fixes" the anomalies because it only knows how to reconstruct healthy tissue.
- **Phase 3: Localization**: The residual difference (residual = input - restoration) highlights anomalies, which are then mapped to voxel-wise scores.

### **Core Components**
- **Models**:
    - **Diffusion (DDPM)**: 3D/2D U-Nets with FiLM conditioning. Supports Simplex and Matern noise for better medical texture modeling.
    - **VAE**: 3D/2D Variational Autoencoder with spatial latents and SSIM-enhanced loss.
- **Data Engine**: A unified factory-based system for Tooth CBCT (3D), MRI Brain (2D), and MVTec-style FakeData (2D).
- **Inference Engine**: Automates threshold calibration, optimal noise level selection, and localized metric calculation.

---

## **2. Repository Structure & Modules**

### **`scripts/` (Unified Entry Points)**
- **[run_train.py](file:///c:/Users/arbio/OneDrive/Bureau/centrale%20supelec/MVA/3D_Pathology_Detection/scripts/run_train.py)**: The single entry point for training.
    - Usage: `python scripts/run_train.py --dataset [tooth/mri/fakedata] --model [diffusion/vae]`
- **[run_inference.py](file:///c:/Users/arbio/OneDrive/Bureau/centrale%20supelec/MVA/3D_Pathology_Detection/scripts/run_inference.py)**: The single entry point for evaluation.
    - Performs threshold calibration, metric calculation, and visualization.

### **`src/pathology/` (Core Library)**

#### **`config/`**
- **[defaults.py](file:///c:/Users/arbio/OneDrive/Bureau/centrale%20supelec/MVA/3D_Pathology_Detection/src/pathology/config/defaults.py)**: Centralized `argparse` definitions. Automatically adjusts spatial dimensions and shapes based on the selected dataset.

#### **`data/`**
- **[datamodule.py](file:///c:/Users/arbio/OneDrive/Bureau/centrale%20supelec/MVA/3D_Pathology_Detection/src/pathology/data/datamodule.py)**: `PathologyDataModule` (PyTorch Lightning) handles all loading, splitting, and augmentation for all datasets.
- **[dataset.py](file:///c:/Users/arbio/OneDrive/Bureau/centrale%20supelec/MVA/3D_Pathology_Detection/src/pathology/data/dataset.py)**: Contains specific dataset implementations (`ToothNPYDataset`, `AnomalousMRIDataset`).
- **[data_utils.py](file:///c:/Users/arbio/OneDrive/Bureau/centrale%20supelec/MVA/3D_Pathology_Detection/src/pathology/utils/data_utils.py)**: `parse_batch` standardizes data unpacking.

#### **`models/`**
- **[diffusion.py](file:///c:/Users/arbio/OneDrive/Bureau/centrale%20supelec/MVA/3D_Pathology_Detection/src/pathology/models/diffusion.py)**: `GaussianDiffusion` logic and U-Net architectures (2D/3D).
- **[vae.py](file:///c:/Users/arbio/OneDrive/Bureau/centrale%20supelec/MVA/3D_Pathology_Detection/src/pathology/models/vae.py)**: VAE implementations.

#### **`engine/`**
- **[trainer_diffusion.py](file:///c:/Users/arbio/OneDrive/Bureau/centrale%20supelec/MVA/3D_Pathology_Detection/src/pathology/engine/trainer_diffusion.py)**: Lightning system for Diffusion.
- **[trainer_vae.py](file:///c:/Users/arbio/OneDrive/Bureau/centrale%20supelec/MVA/3D_Pathology_Detection/src/pathology/engine/trainer_vae.py)**: Lightning system for VAE.

#### **`utils/`**
- **[anomaly.py](file:///c:/Users/arbio/OneDrive/Bureau/centrale%20supelec/MVA/3D_Pathology_Detection/src/pathology/utils/anomaly.py)**: **The Brain**. Contains logic for:
    - Error map computation (MSE, SSIM, Combined).
    - Threshold calibration (Target FPR).
    - **Metrics**: Sample-level (AUROC/AUPRC) and **Voxel-level** (Dice, IoU, Precision, Recall).
- **[factory.py](file:///c:/Users/arbio/OneDrive/Bureau/centrale%20supelec/MVA/3D_Pathology_Detection/src/pathology/factory.py)**: `ModelFactory` and `DataFactory` decouple configuration from instantiation.

---

## **3. Detailed Workflows**

### **A. Training Workflow**
1. **Config Selection**: Choose dataset and model.
2. **Factory Instantiation**: `DataFactory` builds the `PathologyDataModule`; `ModelFactory` builds the specified architecture.
3. **Lightning Setup**: The appropriate `LightningModule` (`DiffusionSystem` or `VAESystem`) is initialized.
4. **EMA Weights**: For Diffusion, EMA weights are maintained for stable evaluation.
5. **Periodic Eval**: `AnomalyEvaluationCallback` runs mini-inference every N steps to track separation quality.

### **B. Inference Workflow**
1. **Calibration**: Collects reconstruction scores on a "healthy" validation subset to set a threshold at a target FPR (e.g., 5%).
2. **Scoring**: For pathological samples, computes error maps.
3. **Detection**:
    - **Sample Level**: Aggregate scores (Mean/Max) to decide "Healthy" vs "Pathological".
    - **Voxel Level**: Binarize the error map using the threshold to generate an anomaly mask.
4. **Validation**: 
    - If Ground Truth (GT) masks are available (MRI/FakeData), computes **Dice, IoU, Precision, and Recall**.
5. **Visualization**: Saves comparative plots (Input | Recon | Map | Uncertainty).

---

## **4. Configuration Guide**

### **Global Parameters**
| Flag | Default | Description |
| --- | --- | --- |
| `--dataset` | `tooth` | Choice of `tooth`, `mri`, `fakedata`. |
| `--model` | `diffusion` | Choice of `diffusion`, `vae`. |
| `--base` | `64` | Base channel width of the networks. |

### **Diffusion Parameters**
| Flag | Default | Description |
| --- | --- | --- |
| `--noise_type` | `gaussian` | Type of noise: `gaussian`, `simplex_raw`, `matern`. |
| `--diffusion_steps` | `1000` | Total timesteps in the diffusion schedule. |
| `--ema_decay` | `0.9999` | Exponential Moving Average decay rate. |

### **VAE Parameters**
| Flag | Default | Description |
| --- | --- | --- |
| `--beta` | `1.0` | KL Divergence weighting (Beta-VAE). |
| `--vae_mode` | `huber` | Recon loss type: `huber`, `elastic`, `charbonnier`. |
| `--ssim_weight` | `0.5` | Weight for the SSIM loss component. |

---

## **5. How to Navigate & Extend**

- **To add a new Model**: Implement it in `src/pathology/models/` and register it in `ModelFactory` ([factory.py](file:///c:/Users/arbio/OneDrive/Bureau/centrale%20supelec/MVA/3D_Pathology_Detection/src/pathology/factory.py)).
- **To add a new Dataset**: Implement the `Dataset` class and update `PathologyDataModule` ([datamodule.py](file:///c:/Users/arbio/OneDrive/Bureau/centrale%20supelec/MVA/3D_Pathology_Detection/src/pathology/data/datamodule.py)).
- **To modify Metrics**: Edit `PathologyDetectionEvaluator` in `src/pathology/utils/anomaly.py`.

---

## **6. Troubleshooting**

- **Memory/VRAM**: 3D Diffusion is expensive. Reduce `--batch_size` or use `--shape` to downsample volumes.
- **Pathology Masks**: For voxel-level metrics, Ensure your dataset class returns a `'mask'` field in the batch.
- **Normalization**: If reconstructions look like noise, check that `parse_batch` and your dataset are both using the standard `[-1, 1]` range.