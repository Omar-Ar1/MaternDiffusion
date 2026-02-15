import os
import sys
import math
import json
import argparse
import torch
import torch.fft as fft
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import io
from typing import Optional, Dict, List

# Add project root to path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from src.pathology.factory import DataFactory
from src.pathology.config.defaults import get_cfg
# Ensure MaternNoise is importable or paste the class definition here if standalone
from src.pathology.utils import MaternNoise, AsyncSimplexNoise

# ============================================================
# PUBLICATION-QUALITY STYLE CONFIGURATION
# ============================================================

plt.style.use('seaborn-v0_8-whitegrid')

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 11,
    "axes.labelsize": 13,
    "axes.titlesize": 14,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 10,
    "figure.titlesize": 16,
    "lines.linewidth": 2.0,
    "axes.linewidth": 1.2,
    "grid.linewidth": 0.6,
    "grid.alpha": 0.3,
    "grid.linestyle": ':',
    "savefig.dpi": 300,
    "mathtext.fontset": "cm",
})

COLORS = {
    "signal": "#1f77b4",      # Blue
    "gaussian": "#ff7f0e",    # Orange
    "simplex": "#2ca02c",     # Green
    "matern": "#d62728",      # Red
    "threshold": "#7f7f7f",   # Gray
}

# ============================================================
# UTILITIES
# ============================================================

def radial_average_psd_numpy(psd_shifted: np.ndarray, bin_count: int = None):
    """
    Radial average of an N-D PSD.
    Returns: k_centers, mean_power, std_dev, sem
    """
    psd_shifted = np.squeeze(psd_shifted)
    shape = psd_shifted.shape
    freq_axes = [np.fft.fftshift(np.fft.fftfreq(n, d=1.0)) for n in shape]
    grids = np.meshgrid(*freq_axes, indexing="ij")
    k = np.sqrt(sum(g**2 for g in grids))
    
    k_max = k.max()
    if bin_count is None:
        bin_count = max(32, min(shape) // 2)
        
    bin_edges = np.linspace(0.0, k_max, bin_count + 1)
    bin_idx = np.digitize(k.ravel(), bin_edges) - 1
    bin_idx = np.clip(bin_idx, 0, bin_count - 1)
    
    psd_flat = psd_shifted.ravel()
    
    # Compute stats per bin
    tbin = np.bincount(bin_idx, weights=psd_flat, minlength=bin_count)
    nr = np.bincount(bin_idx, minlength=bin_count)
    radial_mean = tbin / np.maximum(nr, 1)
    
    tbin_sq = np.bincount(bin_idx, weights=psd_flat**2, minlength=bin_count)
    mom2 = tbin_sq / np.maximum(nr, 1)
    radial_std = np.sqrt(np.maximum(mom2 - radial_mean**2, 0))
    radial_sem = radial_std / np.sqrt(np.maximum(nr, 1))
    
    k_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    return k_centers, radial_mean, radial_std, radial_sem

def compute_dataset_psd_with_variance(dataloader, dim, max_samples=128, device="cuda"):
    """
    Compute PSD statistics of dataset.
    Normalizes by 1/N^2 so PSD area approx equals variance.
    """
    psd_samples = []
    spatial_dims = None
    
    print(f"Computing Dataset PSD (max {max_samples} samples)...")
    count = 0
    
    for batch in dataloader:
        x = batch[0].to(device).float()
        
        if spatial_dims is None:
            spatial_dims = tuple(range(x.ndim - dim, x.ndim))
            N_pixels = np.prod([x.shape[d] for d in spatial_dims])
        
        # Standardize per sample (Var -> 1)
        mean = x.mean(dim=spatial_dims, keepdim=True)
        std = x.std(dim=spatial_dims, keepdim=True)
        x = (x - mean) / (std + 1e-8)
        
        # FFT
        y = fft.fftn(x, dim=spatial_dims)
        y = fft.fftshift(y, dim=spatial_dims)
        
        # Power Spectrum
        power = (y.abs() ** 2)
        
        # Normalization: Divide by N^2 ensures Parseval energy matches spatial variance
        power = power / (N_pixels**2)
        
        # Average over batch dimension for this iteration
        psd_batch_mean = power.mean(dim=0)
        psd_samples.append(psd_batch_mean.cpu())
        
        count += 1
        if count * dataloader.batch_size >= max_samples:
            break
    
    psd_stack = torch.stack(psd_samples)
    psd_mean = psd_stack.mean(dim=0)
    psd_std = psd_stack.std(dim=0)
    
    return psd_mean, psd_std

def compute_noise_psd_with_variance(noise_generator, shape, n_batches=50, device="cuda"):
    """
    Compute PSD statistics of noise generator.
    """
    psd_samples = []
    N_pixels = np.prod(shape)
    
    print(f"  Computing {n_batches} batches for variance estimation...")
    for i in range(n_batches):
        eps = noise_generator(shape).to(device).float()
        
        # Standardize (Enforce unit variance)
        eps = (eps - eps.mean()) / (eps.std() + 1e-8)
        
        spatial_dims = tuple(range(eps.ndim - len(shape), eps.ndim))
        y = fft.fftn(eps, dim=spatial_dims)
        y = fft.fftshift(y, dim=spatial_dims)
        
        power = (y.abs() ** 2)
        power = power / (N_pixels**2)  # Normalize
        
        psd_batch_mean = power.mean(dim=0)
        psd_samples.append(psd_batch_mean.cpu())
    
    psd_stack = torch.stack(psd_samples)
    psd_mean = psd_stack.mean(dim=0)
    psd_std = psd_stack.std(dim=0)
    
    return psd_mean, psd_std

# ============================================================
# DIFFUSION SCHEDULE
# ============================================================

def get_schedule(timesteps=1000, device="cuda"):
    s = 0.008
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = (alphas_cumprod / alphas_cumprod[0]).to(device)
    return alphas_cumprod

# ============================================================
# PLOTTING
# ============================================================

def plot_psd_comparison(k, signal_data, noise_data, cfg, out_dir):
    p_sig, std_sig = signal_data
    fig, ax = plt.subplots(figsize=(8, 6))
    
    ax.loglog(k, p_sig, color=COLORS["signal"], label=r"$\mathbf{Signal}$ (Data)", linewidth=2.5)
    ax.fill_between(k, np.maximum(p_sig - std_sig, 1e-12), p_sig + std_sig, 
                    color=COLORS["signal"], alpha=0.15)
    
    linestyles = ['--', '-.', ':']
    for idx, (name, (p_n, std_n)) in enumerate(noise_data.items()):
        if "Gaussian" in name: c = COLORS["gaussian"]
        elif "Simplex" in name: c = COLORS["simplex"]
        else: c = COLORS["matern"]
        ls = linestyles[idx % 3]
        
        ax.loglog(k, p_n, color=c, linestyle=ls, label=name, linewidth=2.0, alpha=0.9)
        ax.fill_between(k, np.maximum(p_n - std_n, 1e-12), p_n + std_n, color=c, alpha=0.1)
    
    ax.set_xlabel(r"Spatial Frequency $|k|$")
    ax.set_ylabel(r"Power Spectral Density $P(|k|)$")
    ax.set_title(f"Spectral Density Comparison – {cfg.dataset.upper()}")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    plt.tight_layout()
    
    plt.savefig(os.path.join(out_dir, f"psd_comparison_{cfg.dataset}.png"), dpi=300)
    plt.close()

def plot_snr_timestep(t, k, alpha_bar, signal_psd, noise_data, cfg, out_dir, 
                     y_limits=None, save_for_gif=False, device="cuda"):
    p_sig, std_sig = signal_psd
    
    # Convert numpy stats to tensors for calculation
    C = torch.from_numpy(p_sig).float().to(device)
    C_std = torch.from_numpy(std_sig).float().to(device)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    for idx, (name, (p_n, std_n)) in enumerate(noise_data.items()):
        N = torch.from_numpy(p_n).float().to(device)
        N_std = torch.from_numpy(std_n).float().to(device)
        
        # SNR Calculation
        # SNR = (alpha_bar * Signal) / ((1 - alpha_bar) * Noise)
        num = alpha_bar * C
        den = (1 - alpha_bar) * N + 1e-12
        snr = num / den
        
        # Uncertainty Propagation
        # dSNR/dC = alpha / den
        # dSNR/dN = -SNR / N
        var_C = (alpha_bar / den * C_std)**2
        var_N = (snr / (N + 1e-12) * N_std)**2
        snr_std = torch.sqrt(var_C + var_N)
        
        snr_np = snr.cpu().numpy()
        std_np = snr_std.cpu().numpy()
        
        if "Gaussian" in name: c = COLORS["gaussian"]
        elif "Simplex" in name: c = COLORS["simplex"]
        else: c = COLORS["matern"]
        ls = ['--', '-.', ':'][idx % 3]
        
        ax.loglog(k, snr_np, color=c, linestyle=ls, label=name, linewidth=2.0)
        ax.fill_between(k, np.maximum(snr_np - std_np, 1e-10), snr_np + std_np, color=c, alpha=0.1)
    
    ax.axhline(1.0, color=COLORS["threshold"], linestyle='-.', label=r"$\mathrm{SNR}=1$")
    
    ax.set_xlabel(r"Spatial Frequency $|k|$")
    ax.set_ylabel(r"Signal-to-Noise Ratio SNR$(|k|)$")
    ax.set_title(f"SNR Profile at Timestep $t={t}$ ({cfg.dataset.upper()})")
    if y_limits: ax.set_ylim(y_limits)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc='upper right')
    plt.tight_layout()
    
    if save_for_gif:
        buf = io.BytesIO()
        plt.savefig(buf, format='png', dpi=100)
        buf.seek(0)
        img = Image.open(buf).copy()
        buf.close()
        plt.close()
        return img
    else:
        plt.savefig(os.path.join(out_dir, f"snr_t{t}_{cfg.dataset}.png"), dpi=300)
        plt.close()

# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--optimized_params", type=str)
    parser.add_argument("--out_dir", type=str, default="./metrics/snr_latest")
    parser.add_argument("--gif", action="store_true")
    parser.add_argument("--n_noise_batches", type=int, default=150)
    script_args, remaining = parser.parse_known_args()
    
    cfg = get_cfg(args_list=remaining)
    os.makedirs(script_args.out_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    print(f"Dataset: {cfg.dataset} | Device: {device}")
    
    # Setup Data
    datamodule = DataFactory.create_datamodule(cfg)
    datamodule.setup()
    loader = datamodule.train_dataloader()
    SHAPE = tuple(cfg.shape)
    
    # 1. Compute Signal PSD
    C_mean, C_std = compute_dataset_psd_with_variance(loader, cfg.dim, device=device)
    k, p_sig, std_sig, _ = radial_average_psd_numpy(C_mean.cpu().numpy())
    _, p_sig_std, _, _ = radial_average_psd_numpy(C_std.cpu().numpy(), bin_count=len(k))
    
    # 2. Setup Generators
    noises = {}
    noises["Gaussian (IID)"] = lambda s: torch.randn((50, 1, *s), device=device)
    
    try:
        # Check for Simplex
        simplex = AsyncSimplexNoise(shape=SHAPE, batch_size=50, device=device)
        noises["Simplex (FBM)"] = lambda s: simplex.sample(batch_size=50)
    except:
        print("Warning: Simplex noise not available, skipping.")

    # Matern Setup
    rho_val, nu_val = 25.0, 1.0
    if script_args.optimized_params:
        with open(script_args.optimized_params) as f: p = json.load(f)
        # Handle list vs scalar rho
        rho_val = p['rhos'] if isinstance(p['rhos'], list) else [p['rhos']] * len(SHAPE)
        nu_val = p['nu']
        print(f"Loaded Optimized Matérn: ρ={rho_val}, ν={nu_val}")
    
    matern = MaternNoise(shape=SHAPE, length_scale=rho_val, smoothness=nu_val, device=device)
    noises[f"Matérn"] = lambda s: matern.sample(batch_size=50)
    
    # 3. Compute Noise PSDs
    noise_radial = {}
    for name, gen in noises.items():
        print(f"Processing {name}...")
        n_mean, n_std = compute_noise_psd_with_variance(gen, SHAPE, script_args.n_noise_batches, device)
        _, p_n, _, _ = radial_average_psd_numpy(n_mean.cpu().numpy(), bin_count=len(k))
        _, p_n_std, _, _ = radial_average_psd_numpy(n_std.cpu().numpy(), bin_count=len(k))
        noise_radial[name] = (p_n, p_n_std)
        
    # 4. Plots
    plot_psd_comparison(k, (p_sig, p_sig_std), noise_radial, cfg, script_args.out_dir)
    
    alphas = get_schedule(device=device)
    timesteps = np.linspace(1, 999, 25, dtype=int) if script_args.gif else [1, 100, 500, 900]
    
    frames = []
    for t in timesteps:
        f = plot_snr_timestep(t, k, alphas[t], (p_sig, p_sig_std), noise_radial, 
                              cfg, script_args.out_dir, y_limits=(1e-3, 1e5),
                              save_for_gif=script_args.gif, device=device)
        if f: frames.append(f)
        
    if frames:
        frames[0].save(os.path.join(script_args.out_dir, f"snr.gif"), save_all=True, append_images=frames[1:], duration=200, loop=0)

if __name__ == "__main__":
    main()