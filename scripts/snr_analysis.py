print('Importing libraries...')
import torch
print('Loaded torch')
from torch.fft import fftn
import matplotlib.pyplot as plt
import numpy as np
import math
from typing import Optional
import sys, os
from pathlib import Path
print('Importing custom modules...')
sys.path.append("/gpfs/workdir/arbiom/3D_Pathology_Detection")
print('System Path added...')
from src.pathology.utils.matern_noise import MaternNoise
from src.pathology.utils.simplex_noise import AsyncSimplexNoise, generate_single_noise
from src.pathology.data import ToothNPYDataset, MVTecADDataset
print('Project Modules Imported')
import torch.fft as fft

# ---------------------------
# 1. Compute dataset PSD C_i
# ---------------------------
def compute_dataset_psd(dataloader, device="cuda"):
    psd_sum = None
    count = 0

    for batch in dataloader:
        x0 = batch[0]
        mask = batch[1]
        x0 = x0.to(device).float()
        
        # 1. Compute FFT
        y = fft.fftn(x0, dim=list(range(2, x0.ndim)))
        
        # 2. SHIFT DC to center so it aligns with radial_average assumption
        y = fft.fftshift(y, dim=list(range(2, x0.ndim)))
        
        power = (y.abs() ** 2)

        if psd_sum is None:
            psd_sum = power.sum(dim=0)
        else:
            psd_sum += power.sum(dim=0)

        count += x0.size(0)

    C = psd_sum / count
    return C

# ---------------------------
# 2. Compute PSD of Noise Dist
# ---------------------------
def compute_noise_psd(noise_generator, shape, device="cuda", n_batches=10, seed=0):
    psd_sum = None
    count = 0

    for i in range(n_batches):
        # Generate noise
        eps = noise_generator(shape, seed=seed+i).to(device)
        
        # 3. NORMALIZE spatial variance to 1.0 for fair comparison
        # (This ensures "color" is the only variable, not "loudness")
        #eps = (eps - eps.mean()) / (eps.std() + 1e-8)

        # 4. FFT and Shift
        y = fft.fftn(eps, dim=list(range(1, eps.ndim)))
        y = fft.fftshift(y, dim=list(range(1, eps.ndim)))
        
        power = (y.abs() ** 2)

        if psd_sum is None:
            psd_sum = power
        else:
            psd_sum += power

        count += 1

    Σ = psd_sum / count
    return Σ
# ---------------------------
# 3. Radial frequency averaging for plots
# ---------------------------
def radial_average_3d(psd):
    psd = psd.squeeze().cpu().numpy()       # [D,H,W]
    
    if len(psd.shape) == 3:
        D, H, W = psd.shape
        center = np.array([D//2, H//2, W//2])
        
        # Generate grid of indices
        z, y, x = np.indices((D, H, W))
        
        # Calculate radius from center
        r = np.sqrt(((z - center[0])**2 + 
                    (y - center[1])**2 + 
                    (x - center[2])**2))
    else:
        H, W = psd.shape
        center = np.array([H//2, W//2])
        
        # Generate grid of indices
        y, x = np.indices((H, W))
        
        # Calculate radius from center
        r = np.sqrt(((y - center[0])**2 + 
                    (x - center[1])**2))       
    
    r = r.astype(np.int32)
    
    # 1. Sum of values (for Mean)
    radial_sum = np.bincount(r.ravel(), weights=psd.ravel())
    
    # 2. Sum of squared values (for Variance)
    radial_sum_sq = np.bincount(r.ravel(), weights=(psd.ravel() ** 2))
    
    # 3. Count of pixels in each bin
    radial_count = np.bincount(r.ravel())
    
    # Avoid division by zero
    radial_count = np.maximum(radial_count, 1) 
    
    # Compute Mean
    mean_profile = radial_sum / radial_count
    
    # Compute Variance = E[x^2] - (E[x])^2
    mom2 = radial_sum_sq / radial_count
    var_profile = mom2 - (mean_profile ** 2)
    std_profile = np.sqrt(np.maximum(var_profile, 0)) # clip negative float errors
    
    freqs = np.arange(len(mean_profile))
    
    return freqs, mean_profile, std_profile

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
    # 1. Compute Signal PSD
    C = compute_dataset_psd(dataloader, device)
    
    # Setup Generators (As before...)
    simplex = AsyncSimplexNoise(shape=volume_shape, batch_size=1, noise="simplex_fbm_gauss", device=device)
    generate_matern_noise_0 = MaternNoise(shape=volume_shape, length_scale=1.0, smoothness=0.05, device=device)
    generate_matern_noise_1 = MaternNoise(shape=volume_shape, length_scale=10.0, smoothness=0.1, device=device)
    generate_matern_noise_2 = MaternNoise(shape=volume_shape, length_scale=20.0, smoothness=1.5, device=device)
    #generate_matern_noise_3 = MaternNoise(shape=volume_shape, length_scale=25.0, smoothness=1.5, device=device)
    #generate_matern_noise_4 = MaternNoise(shape=volume_shape, length_scale=5.0, smoothness=1.5, device=device)
    #generate_matern_noise_5 = MaternNoise(shape=volume_shape, length_scale=25.0, smoothness=1.5, device=device)
    #generate_matern_noise_6 = MaternNoise(shape=volume_shape, length_scale=10.0, smoothness=5.0, device=device)

    noise_generators = {
        "Gaussian": lambda shape, seed: torch.randn(shape, device=device),
        "Gaussianized Simplex": lambda shape, seed: simplex.sample(batch_size=1),
        #"Simplex FBM": lambda shape, seed: generate_single_noise(*shape, simplex_variant="simplex_fbm", seed=seed),
        "Matern (d=1.0, nu=0.05)": lambda shape, seed: generate_matern_noise_0.sample(seed=seed),
        "Matern (d=10.0, nu=0.1)": lambda shape, seed: generate_matern_noise_1.sample(seed=seed),
        "Matern (d=20.0, nu=1.5)": lambda shape, seed: generate_matern_noise_2.sample(seed=seed),
        #"Matern (d=25.0, nu=1.5)": lambda shape, seed: generate_matern_noise_3.sample(seed=seed),
        #"Matern (d=5.0, nu=1.5)": lambda shape, seed: generate_matern_noise_4.sample(seed=seed),
        #"Matern (d=5.0, nu=6.0)": lambda shape, seed: generate_matern_noise_5.sample(seed=seed),
        #"Matern (d=10.0, nu=5.0)": lambda shape, seed: generate_matern_noise_6.sample(seed=seed),
    }

    snr_results = {}
    noise_psd_results = {} # NEW: Store raw PSDs

    for i, (noise_name, generator) in enumerate(noise_generators.items()):
        print(f"\nComputing PSD for noise: {noise_name}")

        # Compute Noise PSD
        noise_psd = compute_noise_psd(
            noise_generator=generator,
            shape=volume_shape,
            device=device,
            n_batches=100, # Higher is better for smooth curves
            seed=i,
        )
        
        # Store Raw Noise PSD
        noise_psd_results[noise_name] = noise_psd

        # Compute SNR
        snr_dict = compute_snr_over_timesteps(C, noise_psd, alphas_cumprod, timesteps)
        snr_results[noise_name] = snr_dict
        
    return C, snr_results, noise_psd_results

# ---------------------------
# 6. Plotting SNR curves (Gaussian vs Simplex vs Matern)
# ---------------------------
def plot_snr_results(results, timesteps):
    for t in timesteps:
        plt.figure(figsize=(10, 7))
        plt.title(f"SNR Comparison at Timestep {t}")
        plt.xlabel("Frequency Radius (k)")
        plt.ylabel("SNR (Signal / Noise)")
        plt.grid(True, which="both", alpha=0.3)

        for noise_name, snr_dict in results.items():
            # Get mean and std for the 3D SNR volume
            freqs, mu, sigma = radial_average_3d(snr_dict[t])
            
            # Log-Log Plot
            line, = plt.loglog(freqs, mu, label=noise_name)
            
            # Add Shading (Std Dev)
            # We clip the lower bound at small epsilon for log plot safety
            lower_bound = np.maximum(mu - sigma, 1e-10) 
            upper_bound = mu + sigma
            
            plt.fill_between(freqs, lower_bound, upper_bound, color=line.get_color(), alpha=0.2)
        
        plt.legend()
        plt.tight_layout()
        plt.savefig(f"./output/plots/Leather_Dataset/spectral_properties/snr/snr_timestep_{t}.png", dpi=300)
        plt.show()

# ---------------------------
# 7. Raw PSD Comparison (Signal vs Noise Types)
# ---------------------------
def plot_psd_comparison(signal_psd, noise_psd_dict):
    plt.figure(figsize=(10, 7))
    plt.title("Power Spectral Density: Signal vs Noises")
    plt.xlabel("Frequency Radius (k)")
    plt.ylabel("Power Spectrum Magnitude")
    plt.grid(True, which="both", alpha=0.3)
    
    # 1. Plot Signal (Dataset)
    freqs, mu, sigma = radial_average_3d(signal_psd)
    plt.loglog(freqs, mu, label="Dataset Signal (Teeth)", color='black', linewidth=2)
    plt.fill_between(freqs, mu - sigma, mu + sigma, color='black', alpha=0.1)

    # 2. Plot Each Noise
    for name, psd in noise_psd_dict.items():
        freqs, mu, sigma = radial_average_3d(psd)
        
        # Plot mean line
        line, = plt.loglog(freqs, mu, label=f"Noise: {name}")
        
        # Plot shaded std region
        plt.fill_between(freqs, mu - sigma, mu + sigma, color=line.get_color(), alpha=0.2)

    plt.legend()
    plt.savefig("./output/plots/Leather_Dataset/spectral_properties/snr/psd_comparison.png", dpi=300)
    plt.show()

# ---------------------------
# 8. Helper functions for diffusion process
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
    print("Starting SNR analysis...", flush=True)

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
    train_dataset = MVTecADDataset(root_dir="./data/leather_dataset/leather", shape=(256, 256), split="train")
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

    C, snr_results, noise_psds = analyze_snr_all_noises(
            dataloader=train_loader,  
            alphas_cumprod=alphas_cumprod,
            timesteps=timesteps,
            volume_shape=(256, 256),
            device=device
        )
    
    # 1. Plot Raw PSDs (Signal vs Noises)
    plot_psd_comparison(C, noise_psds)

    # 2. Plot SNR curves with Shading
    plot_snr_results(snr_results, timesteps)
