# MaternDiffusion — Architecture & Developer Guide

---

## 1. Research Paradigm

This project implements **unsupervised anomaly detection via generative reconstruction**. The core assumption is:

> *A model trained exclusively on healthy data will reconstruct healthy tissue well, but fail to reconstruct pathological regions—creating a detectable reconstruction error.*

The full pipeline operates in three phases:

1. **Normality Modeling**: Train a generative model (Diffusion or VAE) on healthy-only scans, so it learns the distribution of normal anatomy.
2. **Restoration (Inference)**: At test time, a potentially pathological input is partially corrupted to timestep `t*` and then denoised back to `t=0`. The model restores anomalous regions toward the learned healthy manifold.
3. **Localization**: The pixelwise squared error between the input `x₀` and reconstruction `x̂₀` forms a spatial anomaly map. Thresholding this map yields a binary segmentation mask.

### Why Matérn Noise?

Standard DDPM uses i.i.d. Gaussian noise, which is spectrally white—it equally destroys information at all spatial scales. When we partially denoise from timestep `t*`, we expect the model to repair pathological content; however, white noise also destroys structural context that the model needs to reconstruct correctly.

AnoDDPM (Wyatt et al., 2022) proposed Simplex noise as a heuristic-based alternative with spatial correlation, showing improved sensitivity. **This work replaces the heuristic with Matérn-correlated Gaussian noise**, which has a formal spectral density:

```
S(f) = C(ν, ρ, d) · (2ν/ρ² + 4π²‖f‖²)^(−ν − d/2)
```

where:
- **ν (smoothness)**: controls the spectral slope (how fast high frequencies are damped). ν = 0.5 gives exponential decay; ν → ∞ approaches Gaussian (smooth) noise.
- **ρ (length scale)**: controls the spatial correlation range. Large ρ = smooth, large-scale patterns.

This is implemented via an **efficient FFT-based spectral filter**: white Gaussian noise is generated and multiplied by the square root of the target PSD in Fourier space, then transformed back to the spatial domain.

---

## 2. Codebase Architecture

### High-Level Flow

```
run_train.py / run_inference.py
        │
        ▼
  config/defaults.py         ← all hyperparameters live here
        │
        ├── DataFactory  ──►  PathologyDataModule  ──►  Dataset Implementations
        │
        └── ModelFactory ──►  GaussianDiffusion  (wraps UNet)
                          └►  VAE2D / VAE3D
                               │
                     DiffusionSystem / VAESystem   (Lightning modules)
                               │
                          pl.Trainer
```

### Factory Pattern

All model and data creation flows through `src/pathology/factory.py`:

```python
model = ModelFactory.create_model(config)        # builds architecture from config
model = ModelFactory.load_from_checkpoint(...)   # loads weights, handles EMA
dm    = DataFactory.create_datamodule(config)    # builds PathologyDataModule
```

`ModelFactory.load_from_checkpoint` handles: Lightning vs. manual checkpoint formats, `model.` / `diffusion.` key prefix stripping, and EMA weight priority (EMA weights are preferred for inference when available).

---

## 3. Module Reference

### `src/pathology/config/defaults.py`

The single source of truth for all configuration. Two parsers are defined:

- `get_train_parser()` — extends base parser with training-specific flags (epochs, LR, EMA, gradient logging, etc.)
- `get_inference_parser()` — extends base parser with inference-specific flags (checkpoint path, t*, uncertainty, GIF generation, etc.)

Called via `get_cfg(mode="train")` or `get_cfg(mode="inference")`.

**Auto-adjustments**: When `--dataset mri` is set, `--dim` is automatically set to 2 and `--shape` defaults to `[256, 256]`. You do not need to pass `--dim 2` manually for MRI.

**Experiment naming**: Unless `--exp_name` is explicitly set, the system derives a name automatically: `{dataset}_{model}_{noise_type}_seed{seed}`. Special variants append `_stochastic` or `_whitened` suffixes.

---

### `src/pathology/utils/matern_noise.py` — The Core Contribution

Two implementations are provided:

#### `MaternNoise` (primary — used in training/inference)

FFT-based generator for 2D or 3D Matérn-correlated noise.

```python
MaternNoise(
    shape=(256, 256),       # spatial shape of output
    length_scale=[10.0],    # ρ — isotropic, or [ρ_H, ρ_W] for anisotropic
    smoothness=1.0,         # ν
    device="cuda",
    use_exact_formula=True  # uses theoretical Matérn PSD; False = simplified power law
)
noise = generator.sample(batch_size=16)  # returns (B, H, W) tensor
```

**Spectral construction (step by step)**:
1. Build frequency grids matching `torch.fft.rfftn` output layout (rfftfreq on last dim, fftfreq on others)
2. Compute the anisotropic spectral term: `Σᵢ (2π·fᵢ)²`
3. Apply the spectral density formula to get PSD(k)
4. Compute amplitude: `A(k) = √PSD(k)`
5. Zero the DC term for zero-mean output
6. RMS-normalize `A(k)` to produce unit-variance output by default
7. At sample time: generate white Gaussian noise → rFFT → multiply by `A(k)` → irFFT

**Stochastic mode**: During training with `--matern_stochastic`, ρ and ν are sampled per-element in the batch as `torch.Tensor` vectors, passed through `MaternNoise.sample(length_scale=rho, smoothness=nu)` which rebuilds the amplitude spectrum dynamically, enabling a single model to generalize across noise parameter settings.

#### `MaternNoiseBis` (alternative formulation — simplified PSD)

Uses the simplified form `(1 + ‖2π·ρ·f‖²)^(−ν − d/2)` without the normalization constant. Energy-normalized per sample. Useful for comparison experiments.

---

### `src/pathology/utils/simplex_noise.py` — Baseline Noise

Provides `AsyncSimplexNoise`, a multi-threaded generator that pre-generates Simplex FBM noise in a background queue, avoiding the GPU stall that would occur if noise were generated synchronously per batch. Supports:
- `simplex_raw` — raw Simplex noise
- `simplex_fbm` — fractional Brownian motion (octaves + lacunarity + gain)
- `*_gauss` variants — blend with Gaussian noise

---

### `src/pathology/models/diffusion.py`

#### `GaussianDiffusion`

The central model class. Wraps a U-Net and the noise generator. Key methods:

| Method | Description |
|---|---|
| `q_sample(x0, t, **kwargs)` | Forward process: `x_t = √ᾱ_t · x0 + √(1−ᾱ_t) · ε` |
| `ddim_sample(shape, device, x_t, start_t, ddim_steps)` | Fast DDIM reverse sampling from `t*` → 0 |
| `predict_x0_from_eps(x_t, t, eps)` | Reconstructs `x̂₀` from epsilon prediction |
| `get_amplitude_spectrum(**kwargs)` | Returns `A(k)` for the Mahalanobis loss computation |
| `q_sample_trajectory(...)` | Forward trajectory for GIF generation |
| `ddim_sample_trajectory(...)` | Reverse trajectory for GIF generation |

The noise schedule uses the **cosine beta schedule** (Nichol & Dhariwal, 2021) by default, which avoids the sharp transitions near `t=0` present in the linear schedule.

#### `UNet2D_Eps` / `UNet3D_Eps`

4-level U-Nets with:
- **Sinusoidal time embedding** → MLP → produces a conditioning vector
- **FiLM conditioning** (Feature-wise Linear Modulation) in every `ResBlock`: each residual block is modulated by `(scale, shift)` predicted from the time embedding
- **Mid-bottleneck attention** (`FlashAttnBlock2D` / `FlashAttnBlock3D`)
- **Zero-initialized residual norms and FiLM layers**: ensures the network starts as an identity mapping, improving early training stability
- **`MaternParameterEmbedding`** (3D U-Net only): when stochastic Matérn is active, ρ and ν are embedded and added to the conditioning vector, making the model parameter-aware

> **Note**: The 2D U-Net (`UNet2D_Eps`) currently has the Matérn parameter embedding commented out. The stochastic conditioning path is fully wired in the 3D variant and the training loss, but the 2D network ignores `rho`/`nu` in its forward pass.

---

### `src/pathology/engine/trainer_diffusion.py` — `DiffusionSystem`

The PyTorch Lightning module managing the full training loop.

**Optimizer**: AdamW with a two-phase schedule:
- Linear warmup for `min(10, epochs/5)` epochs
- Cosine annealing for the remainder, down to `1e-6`

**EMA**: Exponential Moving Average weights are maintained via `EMA` (from `src/pathology/models/ema.py`) with decay `0.9999`. During validation, EMA weights are swapped in to compute `val/loss_ema` alongside the raw weight loss `val/loss_raw`. EMA weights are saved in checkpoints under the `ema_shadow` key and are preferred by `ModelFactory.load_from_checkpoint` for inference.

**Checkpoint compatibility**: `on_load_checkpoint` handles mismatches between compiled (`_orig_mod.` prefix) and non-compiled checkpoints automatically.

**Loss — standard MSE**:
```
L = E[‖ε_θ(x_t, t) − ε‖²]
```

**Loss — Mahalanobis (whitened, `--use_mahalanobis_loss`)**:
```
L = E[‖FFT(ε_θ − ε) / A(k)‖²]
```
This divides the error in Fourier space by the amplitude spectrum of the Matérn noise, effectively whitening the residual. This balances the training signal across all spatial frequencies—without it, MSE gives disproportionate weight to low-frequency errors (which dominate the MSE in smooth Matérn noise).

**TensorBoard logging** (enabled at every `--log_every` step):
- `train/loss`, `val/loss_raw`, `val/loss_ema`
- `matern/avg_rho`, `matern/avg_nu` (stochastic mode)
- `matern/mse_rho_small/mid/large` — MSE broken down by ρ bucket
- `spectral_whitening/{mse|mahalanobis}/raw_*` — per-frequency-band error energy
- `spectral_whitening/{mse|mahalanobis}/flatness_logstd` — spectral balance metric (lower = more uniform training signal across frequencies)
- `grad_norm/{layer}` — per-layer gradient norms (`--log_gradients`)
- Weight/gradient histograms (`--log_histograms`)
- Reconstruction images in TensorBoard (`recon/1_x0`, `recon/2_x0_hat`, `recon/3_diff`)

---

### `src/pathology/utils/anomaly.py` — Evaluation Engine

The anomaly evaluation pipeline. Key steps:

1. **Error map computation**: `E(x, x̂) = (x − x̂)²` optionally combined with SSIM error.
2. **Threshold calibration**: Collect anomaly scores on healthy validation data; set threshold at the target FPR percentile (default 5%).
3. **Scoring strategy**: Aggregate pixel-wise errors to a sample-level score via `mean` or `max`.
4. **Metrics computed**:
   - Sample-level: AUROC, AUPRC
   - Voxel-level: Dice, IoU, Precision, Recall (requires GT masks)
   - Patient-wise: mean, std, variance of anomaly score; patient AUROC; mean/std Dice per patient

---

### `src/pathology/data/`

#### `MRIDataset` (healthy training data)
Loads 2D axial slices from the NFBS skull-stripped MRI dataset. Random slice sampling during training (`random_slice=True`); fixed central slices during validation.

#### `AnomalousMRIDataset` (pathological evaluation data)
Loads the Tumour Processed dataset. Returns a full stack of slices per patient `(N_slices, 1, H, W)` alongside the corresponding GT mask stack `(N_slices, 1, H, W)` and the patient ID string. The `slice_selection="iterateKnown"` mode only returns slices that have non-zero GT mask content.

#### `ToothNPYDataset` (3D CBCT)
Loads 3D `.npy` tooth volumes with corresponding masks. Supports `split` (`train`/`val`/`test`) and `healthy` (`True`/`False`) flags to build both the normality training set and the pathology evaluation set from the same underlying data.

#### `PathologyDataModule`
The unified Lightning DataModule. Calls the correct dataset class based on `config.dataset`. Applies MONAI augmentations during training:
- **Geometric**: random affine (rotation ±0.15 rad, scale ±10%), random flip
- **Intensity**: random Gaussian noise (std=0.05), contrast adjustment, intensity scaling/shifting

---

### `src/pathology/losses.py`

**Diffusion loss** (`diffusion_loss`): standard epsilon-MSE with optional foreground/background mask weighting (controlled by `--use_mask_weighting`, `--mask_weight`, `--bg_weight`).

**VAE loss** (`vae_loss`): composite loss with:
- Reconstruction term: Huber, elastic (α·L1 + (1−α)·L2), or Charbonnier
- Optional gradient loss (finite differences, promotes edge sharpness)
- Optional SSIM loss
- KL divergence with capacity annealing: `β · |C_t − KL|` where `C_t` starts at 0 and can be annealed

---

## 4. Experiment Output Structure

After training, outputs are organized under `--exp_root/{exp_name}/`:

```
experiments/mri_diffusion_matern_seed42/
├── config.json                  ← full config snapshot (for reproducibility)
├── checkpoints/
│   ├── best-diffusion-mri-epoch=XX-val_loss=X.XXXX.ckpt
│   ├── periodic-diffusion-mri-epoch=0199.ckpt
│   ├── periodic-diffusion-mri-epoch=0399.ckpt
│   └── last.ckpt                ← used for automatic resume
├── plots/                       ← validation reconstruction images
└── logs/                        ← TensorBoard event files
```

Inference outputs go to `--output_dir`:
```
inference_results/
├── inference_results.json       ← all metrics (AUROC, AUPRC, Dice, patient-wise)
├── plots/                       ← input / recon / error map visualizations
└── gifs/                        ← diffusion trajectory GIFs (if --gif)
```

---

## 5. Data Requirements

### MRI (Brain)

- **Healthy training data**: [NFBS Skull-Stripped MRI Dataset](http://preprocessed-connectomes-project.org/NFB_skullstripped/)
  - Expected path: `--mri_root ./data/mri_dataset/NFBS_Dataset`
  - The datamodule auto-derives the pathology path as `Tumour_Processed` in the same parent directory

- **Pathology evaluation data**: Pre-processed brain tumor MRI
  - Expected path: `./data/mri_dataset/Tumour_Processed`
  - Structure: `raw_cleaned/` for images, `mask/` for GT binary masks

### Tooth CBCT

- Volume `.npy` files with associated masks
- `--data_root`, `--mask_root`, `--meta_data` (JSON), `--structure_path` (JSON), `--splits_dir`

### FakeData (MVTecAD)

- Standard MVTecAD directory layout (`train/good/`, `test/anomaly_class/`, `ground_truth/`)
- `--leather_root` (uses `getattr` with a hardcoded fallback)

---

## 6. Extending the Codebase

### Adding a New Noise Type

1. Implement a generator class in `src/pathology/utils/` with a `.sample(batch_size)` method returning `(B, *shape)`.
2. Add a new branch in `GaussianDiffusion.__init__` and `reset_noise()` in `diffusion.py`.
3. Register the noise type string in `defaults.py` under `--noise_type choices`.

### Adding a New Dataset

1. Implement a PyTorch `Dataset` in `src/pathology/data/`.
2. Add a new branch in `PathologyDataModule.setup()` in `datamodule.py`.
3. Add the dataset name to `--dataset choices` in `defaults.py`.

### Adding a New Model Architecture

1. Implement the model in `src/pathology/models/`.
2. Export it from `src/pathology/models/__init__.py`.
3. Add a new branch in `ModelFactory.create_model()` in `factory.py`.
4. If it needs a new training loop, create a new Lightning system in `src/pathology/engine/` following the `DiffusionSystem` pattern.

---

## 7. Troubleshooting

| Symptom | Likely Cause | Fix |
|---|---|---|
| `CUDA out of memory` | 3D volumes + large batch | Reduce `--batch_size`; use `--accum_steps` for effective larger batch |
| `Reconstruction looks like noise` | Normalization mismatch | Ensure dataset returns values in `[-1, 1]` and `parse_batch` is consistent |
| Low AUROC / Dice | `t*` is wrong | Try `--t_star` values in steps of 50 between 100–500; monitor reconstruction quality |
| Poor low-frequency reconstruction with Matérn | MSE spectral bias | Add `--use_mahalanobis_loss` to balance frequency weighting during training |
| Checkpoint key mismatch on load | torch.compile prefix | `on_load_checkpoint` handles `_orig_mod.` strip automatically; if loading manually, use `ModelFactory.load_from_checkpoint` |
| Simplex noise stall | Async queue underflow | Increase `--queue_size` or reduce `--batch_size` relative to `--noise_batch_size` |