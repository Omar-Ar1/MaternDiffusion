import torch
from torch.fft import fftn
import matplotlib.pyplot as plt
import numpy as np
import math
from typing import Optional
import sys, os
from pathlib import Path

current_dir = Path.cwd()
if current_dir.name == "notebooks":
    sys.path.append(str(current_dir.parent))
else:
    sys.path.append(str(current_dir))
from src.pathology.utils.matern_noise import MaternNoise3D
from src.pathology.utils.simplex_noise import generate_single_noise
from src.pathology.data.dataset import ToothNPYDataset

# ---------------------------
# 1. Compute dataset PSD C_i
# ---------------------------
def compute_dataset_psd(dataloader, device="cuda"):
    psd_sum = None
    count = 0

    for x0, mask, _ in dataloader:
        x0 = x0 * mask    # apply mask
        x0 = x0.to(device).float()          # [B, 1, D, H, W]
        y = fftn(x0, dim=list(range(2, x0.ndim)))
        power = (y.abs() ** 2)              # magnitude squared

        if psd_sum is None:
            psd_sum = power.sum(dim=0)
        else:
            psd_sum += power.sum(dim=0)

        count += x0.size(0)

    C = psd_sum / count                     # dataset PSD
    return C                                # shape: [1, D, H, W]

# ---------------------------
# 2. Compute PSD of Noise Dist
# ---------------------------
def compute_noise_psd(noise_generator, shape, device="cuda", n_batches=10, seed=0):
    psd_sum = None
    count = 0

    for _ in range(n_batches):
        eps = noise_generator(shape, seed=seed).to(device)
        y = fftn(eps, dim=list(range(1, eps.ndim)))
        power = (y.abs() ** 2)

        if psd_sum is None:
            psd_sum = power
        else:
            psd_sum += power

        count += 1

    Σ = psd_sum / count
    return Σ                                # PSD of noise

# ---------------------------
# 3. Radial frequency averaging for plots
# ---------------------------

def radial_average_3d(psd):
    psd = psd.squeeze().cpu().numpy()       # [D,H,W]

    D, H, W = psd.shape
    z, y, x = np.indices((D, H, W))
    center = np.array([D//2, H//2, W//2])
    r = np.sqrt(((z - center[0])**2 +
                 (y - center[1])**2 +
                 (x - center[2])**2))

    r = r.astype(np.int32)
    max_r = r.max()

    radial_sum = np.bincount(r.ravel(), weights=psd.ravel())
    radial_count = np.bincount(r.ravel())

    radial_profile = radial_sum / (radial_count + 1e-10)
    freqs = np.arange(len(radial_profile))

    return freqs, radial_profile

# ---------------------------
# 4. Compute SNR curves for each noise for all timesteps
# ---------------------------
def compute_snr_over_timesteps(C, noise_psd, alphas_cumprod, timesteps):
    snr_dict = {}

    for t in timesteps:
        alpha_bar = alphas_cumprod[t].item()

        signal_psd = alpha_bar * C
        noise_scaled = (1 - alpha_bar) * noise_psd

        snr = signal_psd / (noise_scaled + 1e-10)

        snr_dict[t] = snr

    return snr_dict

# ---------------------------
# 5. Full analysis pipeline for all noise types
# ---------------------------
def analyze_snr_all_noises(
    dataloader,
    alphas_cumprod,
    timesteps,
    volume_shape,
    device="cuda"
):

    C = compute_dataset_psd(dataloader, device)
    generate_matern_noise = MaternNoise3D(
        shape=volume_shape,
        length_scale=10.0,
        smoothness=1.5,
        device="cuda"
    )
    noise_generators = {
        "Gaussian": lambda shape, seed: torch.randn(shape, device=device, seed=seed),
        "Gaussianized Simplex": lambda shape, seed: generate_single_noise(
                *shape, simplex_variant="simplex_fbm_gauss", seed=seed
            ),
        "Matern": lambda shape, seed: generate_matern_noise.sample(
                seed=seed
            )
    }

    results = {}

    for i, (noise_name, generator) in enumerate(noise_generators.items()):
        print(f"\nComputing PSD for noise: {noise_name}")

        noise_psd = compute_noise_psd(
            noise_generator=generator,
            shape=volume_shape,
            device=device,
            n_batches=100,
            seed=i,
        )

        snr_dict = compute_snr_over_timesteps(C, noise_psd, alphas_cumprod, timesteps)
        results[noise_name] = snr_dict
    return C, results

# ---------------------------
# 6. Plotting SNR curves (Gaussian vs Simplex vs Matern)
# ---------------------------
def plot_snr_results(results, timesteps):
    for t in timesteps:
        plt.figure(figsize=(10,7))
        plt.title(f"SNR comparison at timestep {t}")
        plt.xlabel("Frequency radius")
        plt.ylabel("SNR")
        plt.grid(True, which="both")

        for noise_name, snr_dict in results.items():
            freqs, snr_profile = radial_average_3d(snr_dict[t])
            plt.loglog(freqs, snr_profile, label=noise_name)
    
        
        plt.legend()
        plt.savefig(f"./output/plots/snr_timestep_{t}.png", dpi=300)
        plt.show()

# ---------------------------
# 7. Helper functions for diffusion process
# ---------------------------
def _extract(a: torch.Tensor, t: torch.Tensor, x_shape):
    """Extract coefficients at specified timesteps."""
    a = a.to(t.device)
    out = a.gather(-1, t.long())
    while len(out.shape) < len(x_shape):
        out = out.unsqueeze(-1)
    return out

def _cosine_beta_schedule(timesteps, s=0.008):
  """Cosine schedule from Improved DDPM."""
  steps = timesteps + 1
  x = torch.linspace(0, timesteps, steps)
  alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
  alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
  betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
  return torch.clip(betas, 0.0001, 0.9999)

def q_sample(x0: torch.Tensor, t: torch.Tensor, noise: Optional[torch.Tensor] = None):
    """
    Forward diffusion: add noise to x0.

    MODIFIED: Use efficient noise generation.
    """
    if noise is None:
      noise = torch.randn_like(x0)

    sqrt_alpha_bar = _extract(sqrt_alphas_cumprod, t, x0.shape)
    sqrt_one_minus_alpha_bar = _extract(sqrt_one_minus_alphas_cumprod, t, x0.shape)

    x_t = sqrt_alpha_bar * x0 + sqrt_one_minus_alpha_bar * noise
    return x_t, noise, sqrt_one_minus_alpha_bar

if __name__ == "__main__":
    print('Starting SNR analysis...')
    timesteps = [1, 200, 400, 800, 999]
    device = "cuda"
    train_dataset = ToothNPYDataset(
        './data/teeth_volume', './data/teeth_mask', 
        shape=(64, 64, 32), 
        split='train', 
        val_ratio=0.15,
        test_ratio=0.15,
        healthy=True 
    )
    batch_size = 32
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=4
    )

    betas = _cosine_beta_schedule(1000)   #torch.linspace(1e-4, 0.02, 1000)

    alphas = 1.0 - betas
    alphas_cumprod = torch.cumprod(alphas, dim=0)
    alphas_cumprod_prev = torch.cat([torch.tensor([1.0]), alphas_cumprod[:-1]])

    sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
    sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - alphas_cumprod)
    sqrt_recip_alphas = torch.sqrt(1.0 / alphas)

    C, results = analyze_snr_all_noises(
        dataloader=train_loader,  
        alphas_cumprod=alphas_cumprod,
        timesteps=timesteps,
        volume_shape=(64, 64, 32),
        device=device
    )

    plot_snr_results(results, timesteps)
