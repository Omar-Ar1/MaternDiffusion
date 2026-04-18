# MaternDiffusion — Theoretically Grounded Diffusion for Medical Anomaly Detection

## Overview

**MaternDiffusion** is a research codebase for unsupervised anomaly detection using Diffusion Models, applied to medical imaging:
- **Dental CBCT scans** (3D tooth volumes)
- **Brain MRI volumes** (2D slice-based detection)

### Motivation & Key Contribution

Prior work such as [AnoDDPM](https://openaccess.thecvf.com/content/CVPR2022W/NTIRE/papers/Wyatt_AnoDDPM_Anomaly_Detection_With_Denoising_Diffusion_Probabilistic_Models_Using_Simplex_CVPRW_2022_paper.pdf) explored spatially correlated noise (Simplex noise) as a heuristic replacement for Gaussian noise in the diffusion forward process, intending to better preserve large-scale anatomical structure.

The key innovation of this repository is to move **beyond this heuristic** towards a **theoretically grounded** approach: replacing Gaussian noise with **Matérn-correlated Gaussian noise**, whose covariance structure is formally defined by a spectral density derived from the Matérn kernel. This provides principled control over the smoothness (ν) and correlation length (ρ) of the noise, enabling diffusion processes better matched to the spatial statistics of healthy anatomy.

---

## Project Structure

```
MaternDiffusion/
├── scripts/
│   ├── run_train.py             # Training entry point
│   ├── run_inference.py         # Evaluation & anomaly scoring
│   └── run_inference_grid.py    # Publication-quality multi-noise figure generator
│
├── src/pathology/
│   ├── config/
│   │   └── defaults.py          # All argparse definitions (train + inference)
│   ├── data/
│   │   ├── dataset.py           # ToothNPYDataset, MRIDataset, AnomalousMRIDataset
│   │   ├── mri_data.py          # MRI-specific loading and preprocessing
│   │   ├── fakedataset.py       # MVTecAD dataset integration
│   │   └── datamodule.py        # PathologyDataModule (PyTorch Lightning)
│   ├── models/
│   │   ├── diffusion.py         # GaussianDiffusion + UNet2D_Eps / UNet3D_Eps
│   │   ├── vae.py               # VAE2D / VAE3D
│   │   └── common.py            # Shared building blocks
│   ├── engine/
│   │   ├── trainer_diffusion.py # DiffusionSystem (Lightning module)
│   │   ├── trainer_vae.py       # VAESystem (Lightning module)
│   │   └── callbacks.py         # AnomalyEvaluationCallback
│   ├── utils/
│   │   ├── matern_noise.py      # Fourier-based Matérn noise generator
│   │   ├── simplex_noise.py     # Simplex / Simplex-FBM noise (baseline)
│   │   ├── anomaly.py           # Evaluation: AUROC, AUPRC, Dice, IoU, patient-wise
│   │   └── gen_noise.py         # Noise dispatch utilities
│   ├── losses.py                # Diffusion loss, VAE loss (Huber/Elastic/Charbonnier)
│   └── factory.py               # ModelFactory, DataFactory
│
├── documentation/
│   └── guide.md                 # Detailed architecture & workflow guide
│
├── requirements.freeze.txt      # Full pip dependency freeze
├── conda.explicit.txt           # Exact conda package list
└── pyproject.toml               # Package definition (pip install -e .)
```

---

## Installation

> **Requirements**: Python 3.10, CUDA-capable GPU, Conda.

```bash
# 1. Create a base conda environment with Python + system dependencies
conda create -n materndiff python=3.10 -y
conda activate materndiff

# 2. Install all pinned pip dependencies
pip install -r requirements.freeze.txt

# 3. Install the local package so imports resolve from anywhere
pip install -e .
```

> If you need to exactly replicate the full conda environment (including system libraries), use:
> ```bash
> conda install --file conda.explicit.txt
> ```

---

## Quick Start

### 1. Training

Training is launched via `scripts/run_train.py`. All hyperparameters are defined in `src/pathology/config/defaults.py`.

The framework automatically:
- Derives an experiment name from `--dataset`, `--model`, `--noise_type`, and `--seed`
- Creates output directories under `--exp_root` for checkpoints, plots, and TensorBoard logs
- Resumes training automatically if a `last.ckpt` checkpoint exists

#### Matérn Noise (core contribution)

```bash
python scripts/run_train.py \
    --dataset mri \
    --model diffusion \
    --noise_type matern \
    --length_scale 10.0 10.0 \
    --smoothness 1.0 \
    --batch_size 16 \
    --epochs 400 \
    --amp
```

#### Stochastic Matérn (randomized ν and ρ per batch)

```bash
python scripts/run_train.py \
    --dataset mri \
    --model diffusion \
    --noise_type matern \
    --matern_stochastic \
    --matern_rho_range 1.0 10.0 \
    --matern_nu_range 0.5 3.0 \
    --batch_size 16 \
    --epochs 400 \
    --amp
```

#### Gaussian baseline

```bash
python scripts/run_train.py \
    --dataset mri \
    --model diffusion \
    --noise_type gaussian \
    --batch_size 16 \
    --epochs 400 \
    --amp
```

#### VAE baseline

```bash
python scripts/run_train.py \
    --dataset mri \
    --model vae \
    --beta 1.0 \
    --vae_mode huber \
    --batch_size 16 \
    --epochs 400
```

**Key training flags:**

| Flag | Description |
|---|---|
| `--noise_type` | `gaussian`, `matern`, `simplex_raw`, `simplex_fbm` (and gauss variants) |
| `--length_scale` | Matérn correlation length ρ. Give 1 value (isotropic) or N values (anisotropic) |
| `--smoothness` | Matérn smoothness ν (0.5 = exponential, 1.5 = once-diff., ∞ = Gaussian) |
| `--matern_stochastic` | Randomly samples ν and ρ each batch for a more robust model |
| `--use_mahalanobis_loss` | Whitened noise loss: accounts for inter-pixel correlations in the training objective |
| `--ddp` | Multi-GPU training via DistributedDataParallel |
| `--amp` | Mixed precision (bf16 by default) |
| `--exp_root` | Root directory for all experiment outputs (default: `./experiments`) |

---

### 2. Inference & Evaluation

Inference is run via `scripts/run_inference.py`. It requires a checkpoint and performs:
1. **Threshold calibration** on healthy validation data (at a target FPR of 5%)
2. **Anomaly scoring** on pathological test data via reconstruction errors
3. **Metric computation**: AUROC, AUPRC, Dice, IoU, Precision, Recall (sample- and voxel-level)
4. **Patient-wise metrics**: mean/std/variance of anomaly scores across patients

```bash
python scripts/run_inference.py \
    --dataset mri \
    --model diffusion \
    --noise_type matern \
    --length_scale 10.0 10.0 \
    --smoothness 1.0 \
    --checkpoint ./experiments/mri_diffusion_matern_seed42/checkpoints/best.ckpt \
    --output_dir ./inference_results \
    --t_star 350
```

**Key inference flags:**

| Flag | Description |
|---|---|
| `--checkpoint` | **(Required)** Path to `.ckpt` or `.pt` model weights |
| `--t_star` | Manual override for the optimal noise timestep. If not set, defaults are used |
| `--use_uncertainty` | Enables Monte Carlo uncertainty estimation |
| `--gif` | Generates animated GIFs of the forward/backward diffusion trajectory |
| `--anomaly_metric` | Error metric: `mse`, `l1`, `ssim`, or `combined` (default) |

Results are saved as `inference_results.json` in `--output_dir`.

---

### 3. Comparative Visualizations (Grid Figures)

`scripts/run_inference_grid.py` generates a publication-ready figure comparing multiple noise types side-by-side on the same pathological samples.

Each row group in the figure corresponds to one noise type, with columns:
`x₀` (input) | `x_t` (noised) | `x̂₀` (reconstruction) | `E_sq` (error map) | `E_seg` (segmentation) | `GT` (ground truth)

```bash
python scripts/run_inference_grid.py \
    --pathology_root ./data/Tumour_Processed \
    --output_path ./output/inference_grid.png \
    --sample_mode top_dice \
    --n_samples 3 \
    --dpi 300
```

Noise type / checkpoint / t* configurations are defined in `DEFAULT_NOISE_CONFIGS` inside the script, or can be overridden via `--noise_configs_json`.

**Sample selection modes:**

| Mode | Description |
|---|---|
| `top_dice` | Exhaustively scans all slices across all patients and picks those with highest Dice |
| `worst_dice` | Like `top_dice` but picks the worst-performing slices |
| `fixed` | Use explicitly specified `--patient_ids` |
| `random` | Random patient + slice selection |

---

## Configuration Reference

All parameters are documented in `src/pathology/config/defaults.py`. Below is a quick summary of the most important groups.

### Matérn Noise Parameters

| Flag | Default | Description |
|---|---|---|
| `--noise_type` | `gaussian` | Forward diffusion noise type |
| `--length_scale` | `[5.0]` | Correlation length ρ (one or N values) |
| `--smoothness` | `1.5` | Smoothness ν of the Matérn kernel |
| `--noise_scale` | `1.0` | Global amplitude scaling |
| `--matern_stochastic` | `False` | Randomize ν and ρ per batch |
| `--matern_rho_range` | `[1.0, 10.0]` | Min/max ρ for stochastic mode |
| `--matern_nu_range` | `[0.5, 3.0]` | Min/max ν for stochastic mode |

### Model Architecture

| Flag | Default | Description |
|---|---|---|
| `--base` | `64` | Base channel width of the U-Net |
| `--time_dim` | `256` | Dimensionality of the timestep embedding |
| `--diffusion_steps` | `1000` | Total diffusion timesteps |
| `--beta_schedule` | `cosine` | Noise schedule type |

---

## Detailed Documentation

See [`documentation/guide.md`](documentation/guide.md) for:
- Full system architecture walkthrough (how training, inference, and localization workflows connect)
- Module-level descriptions for all components
- Guidance on extending the codebase with new models or datasets
- Troubleshooting tips (VRAM, normalization, mask fields)
