import os
import sys
import math
import json
import argparse
import torch
import torch.fft as fft
import matplotlib.pyplot as plt
import numpy as np
from typing import Optional, Dict, List

# Add project root to path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from src.pathology.factory import DataFactory
from src.pathology.config.defaults import get_cfg
from src.pathology.utils import MaternNoise, AsyncSimplexNoise

# Set publication style
plt.style.use('seaborn-v0_8-paper')
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 12,
    "axes.labelsize": 14,
    "axes.titlesize": 16,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 10,
    "figure.titlesize": 18,
    "savefig.dpi": 300,
    "savefig.bbox": 'tight',
})

# Professional Color Palette
COLORS = ["#2E4053", "#E74C3C", "#27AE60", "#F39C12", "#8E44AD"]

# ============================================================
# 1. Utilities: standardize + radial PSD (Unified with optimize_noise.py)
# ============================================================

def radial_average_psd_numpy(psd_shifted: np.ndarray, bin_count: int = None):
    """Radial average of an N-D PSD using true FFT frequencies."""
    psd_shifted = np.squeeze(psd_shifted) # Remove any size-1 dims (channels/batch)
    shape = psd_shifted.shape
    freq_axes = [np.fft.fftshift(np.fft.fftfreq(n, d=1.0)) for n in shape]
    grids = np.meshgrid(*freq_axes, indexing="ij")
    k = np.sqrt(sum(g**2 for g in grids))
    
    k_max = k.max()
    if bin_count is None:
        bin_count = max(16, min(shape) // 2)
        
    bin_edges = np.linspace(0.0, k_max, bin_count + 1)
    bin_idx = np.digitize(k.ravel(), bin_edges) - 1
    bin_idx = np.clip(bin_idx, 0, bin_count - 1)
    
    psd_flat = psd_shifted.ravel()
    tbin = np.bincount(bin_idx, weights=psd_flat, minlength=bin_count)
    nr = np.bincount(bin_idx, minlength=bin_count)
    radial = tbin / np.maximum(nr, 1)
    
    # Calculate Std Dev per bin
    tbin_sq = np.bincount(bin_idx, weights=psd_flat**2, minlength=bin_count)
    mom2 = tbin_sq / np.maximum(nr, 1)
    std = np.sqrt(np.maximum(mom2 - radial**2, 0))
    
    k_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    return k_centers, radial, std

# ============================================================
# 2. PSD Computation
# ============================================================

def compute_dataset_psd(dataloader, dim, max_samples=128, device="cuda"):
    """Compute average PSD of the dataset."""
    psd_accum = 0.0
    count = 0
    spatial_dims = None
    
    print(f"Computing Dataset PSD (max {max_samples} samples)...")
    for batch in dataloader:
        x = batch[0].to(device).float()
        
        if spatial_dims is None:
            spatial_dims = tuple(range(x.ndim - dim, x.ndim))
        
        # Standardize per sample for spectral shape focus
        x = (x - x.mean(dim=spatial_dims, keepdim=True)) / (x.std(dim=spatial_dims, keepdim=True) + 1e-8)
        
        y = fft.fftn(x, dim=spatial_dims)
        y = fft.fftshift(y, dim=spatial_dims)
        psd_accum += (y.abs() ** 2).mean(dim=0)
        
        count += 1
        if count * dataloader.batch_size >= max_samples:
            break
            
    return psd_accum / count

def compute_noise_psd(noise_generator, shape, n_batches=20, device="cuda"):
    """Compute average PSD of a noise generator."""
    psd_accum = 0.0
    
    for i in range(n_batches):
        eps = noise_generator(shape).to(device).float()
        
        # Standardize to ensure unit variance comparison
        eps = (eps - eps.mean()) / (eps.std() + 1e-8)
        
        spatial_dims = tuple(range(eps.ndim - len(shape), eps.ndim))
        y = fft.fftn(eps, dim=spatial_dims)
        y = fft.fftshift(y, dim=spatial_dims)
        psd_accum += (y.abs() ** 2).mean(dim=0)
        
    return psd_accum / n_batches

# ============================================================
# 3. Diffusion Schedule Helpers
# ============================================================

def get_schedule(timesteps=1000, device="cuda"):
    """Reconstruct the cosine schedule."""
    s = 0.008
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = (alphas_cumprod / alphas_cumprod[0]).to(device)
    return alphas_cumprod

# ============================================================
# 4. Main Analysis
# ============================================================

def main():
    # 1. Script-specific Parser
    parser = argparse.ArgumentParser(description="Analyze Signal-to-Noise Ratio (SNR) across frequencies.")
    parser.add_argument("--optimized_params", type=str, help="Path to optimized_params.json from optimize_noise.py")
    parser.add_argument("--out_dir", type=str, default="./metrics/snr")
    parser.add_argument("--gif", action="store_true", help="Generate an animated GIF of SNR evolution")
    parser.add_argument("--gif_steps", type=int, default=20, help="Number of frames in the GIF")
    
    script_args, remaining = parser.parse_known_args()
    cfg = get_cfg(args_list=remaining)
    
    os.makedirs(script_args.out_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    datamodule = DataFactory.create_datamodule(cfg)
    datamodule.setup()
    loader = datamodule.train_dataloader()
    
    SHAPE = cfg.shape 
    DIM = cfg.dim
    
    # 2. Compute Signal PSD
    C = compute_dataset_psd(loader, DIM, device=device)
    
    # 3. Setup Noise Generators
    noises = {
        "Gaussian (IID)": lambda s: torch.randn((1, 1, *s), device=device)
    }
    
    simplex = AsyncSimplexNoise(shape=SHAPE, batch_size=1, noise="simplex_fbm_gauss", device=device)
    noises["Simplex (FBM)"] = lambda s: simplex.sample(batch_size=1)
    
    if script_args.optimized_params and os.path.exists(script_args.optimized_params):
        with open(script_args.optimized_params, 'r') as f:
            params = json.load(f)
        print(f"Loading optimized Matern params from {script_args.optimized_params}")
        matern_opt = MaternNoise(shape=SHAPE, length_scale=params['rhos'], smoothness=params['nu'], device=device)
        noises[f"Matern (Opt: ρ={params['rhos'][0]:.1f}, ν={params['nu']:.1f})"] = lambda s: matern_opt.sample()
    else:
        matern_def = MaternNoise(shape=SHAPE, length_scale=5.0, smoothness=1.5, device=device)
        noises["Matern (Fixed: ρ=5.0, ν=1.5)"] = lambda s: matern_def.sample()

    # 4. Compute Noise PSDs
    noise_psds = {}
    for name, gen in noises.items():
        print(f"Computing PSD for {name}...")
        noise_psds[name] = compute_noise_psd(gen, SHAPE, device=device)

    # 5. Extract Schedule
    alphas_cumprod = get_schedule(device=device)
    
    if script_args.gif:
        eval_timesteps = np.linspace(1, 999, script_args.gif_steps, dtype=int).tolist()
        print(f"Preparing GIF frames for {len(eval_timesteps)} timesteps...")
    else:
        eval_timesteps = [1, 250, 500, 750, 999]

    # 6. Plotting
    # Plot 1: PSD Comparison
    plt.figure(figsize=(10, 7))
    k, p_sig, std_sig = radial_average_psd_numpy(C.cpu().numpy())
    plt.loglog(k, p_sig, color=COLORS[0], linestyle='-', linewidth=2.5, label=r"$\mathbf{Signal \ (Data)}$")
    plt.fill_between(k, np.maximum(p_sig - std_sig*0.1, 1e-12), p_sig + std_sig*0.1, color=COLORS[0], alpha=0.15)
    
    for i, (name, n_psd) in enumerate(noise_psds.items()):
        _, p_n, _ = radial_average_psd_numpy(n_psd.cpu().numpy(), bin_count=len(k))
        plt.loglog(k, p_n, color=COLORS[(i+1)%len(COLORS)], linestyle='--', alpha=0.9, linewidth=1.8, label=name)
        
    plt.title(f"Spectral Density Comparison - {cfg.dataset.upper()}", pad=20)
    plt.xlabel(r"Spatial Frequency $|k|$")
    plt.ylabel(r"Power Spectral Density $P(|k|)$")
    plt.legend(frameon=True, facecolor='white', framealpha=0.9)
    plt.grid(True, which="both", alpha=0.4, linestyle=':')
    
    # Save with high DPI for publication
    psd_filename = os.path.join(script_args.out_dir, f"psd_comparison_{cfg.dataset}.png")
    plt.savefig(psd_filename, dpi=300)
    plt.close()

    # Plot 2: SNR Over Timesteps / GIF
    frames = []
    
    # We need fixed limits for GIF stability
    # Pre-calculate min/max for noise levels to set y-limits
    y_min, y_max = 1e-5, 1e7

    for t in eval_timesteps:
        plt.figure(figsize=(10, 7))
        alpha_bar = alphas_cumprod[t]
        
        for i, (name, n_psd) in enumerate(noise_psds.items()):
            snr_vol = (alpha_bar * C) / ((1 - alpha_bar) * n_psd + 1e-12)
            k_snr, p_snr, std_snr = radial_average_psd_numpy(snr_vol.cpu().numpy(), bin_count=len(k))
            
            c = COLORS[(i+1)%len(COLORS)]
            plt.loglog(k_snr, p_snr, color=c, linewidth=2, label=name)
            plt.fill_between(k_snr, np.maximum(p_snr - std_snr*0.1, 1e-10), p_snr + std_snr*0.1, alpha=0.1, color=c)

        plt.title(f"SNR Profile at Timestep $t={t}$ ({cfg.dataset.upper()})", pad=20)
        plt.xlabel(r"Spatial Frequency $|k|$")
        plt.ylabel(r"SNR($|k|$)")
        plt.ylim(y_min, y_max)
        plt.axhline(1.0, color='#E74C3C', linestyle='-.', alpha=0.7, label=r"SNR$=1$ (Threshold)")
        plt.legend(loc='upper right', frameon=True, facecolor='white', framealpha=0.9)
        plt.grid(True, which="both", alpha=0.4, linestyle=':')
        
        if script_args.gif:
            import io
            from PIL import Image
            buf = io.BytesIO()
            plt.savefig(buf, format='png', dpi=100)
            buf.seek(0)
            frames.append(Image.open(buf))
            print(f"Captured frame for t={t}")
        else:
            plt.savefig(os.path.join(script_args.out_dir, f"snr_t{t}_{cfg.dataset}.png"))
        plt.close()

    if script_args.gif and frames:
        gif_path = os.path.join(script_args.out_dir, f"snr_evolution_{cfg.dataset}.gif")
        frames[0].save(gif_path, save_all=True, append_images=frames[1:], duration=150, loop=0)
        print(f"SNR Animation saved to {gif_path}")

    print(f"\nAnalysis complete. Results in {script_args.out_dir}")

if __name__ == "__main__":
    main()
