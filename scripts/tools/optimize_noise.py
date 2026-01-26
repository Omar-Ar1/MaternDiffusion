import os
import sys
import math
import json
import argparse
import numpy as np
import torch
import torch.fft as fft
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from typing import List, Tuple

# Add project root to path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from src.pathology.factory import DataFactory
from src.pathology.config.defaults import get_cfg

# ============================================================
# 0) Utilities: standardize + radial PSD
# ============================================================

def standardize_spatial(x: torch.Tensor, spatial_dims, eps=1e-8):
    """Enforce mean=0 and std=1 in spatial domain."""
    mean = x.mean(dim=spatial_dims, keepdim=True)
    x = x - mean
    std = x.std(dim=spatial_dims, keepdim=True)
    x = x / (std + eps)
    return x

def compute_psd(x: torch.Tensor, spatial_dims: tuple):
    """Compute PSD of a batch of standardized samples."""
    # Standardize (mean=0, std=1) per sample
    x = standardize_spatial(x, spatial_dims)
    
    # FFT over spatial dims
    y = fft.fftn(x, dim=spatial_dims)
    y = fft.fftshift(y, dim=spatial_dims)
    power = (y.abs() ** 2)
    
    # Reduce batch + channel if present
    reduce_dims = tuple(range(0, x.ndim - len(spatial_dims)))
    return power.mean(dim=reduce_dims)

def radial_average_psd_numpy(psd_shifted: np.ndarray, bin_count: int = None):
    """Radial average of an N-D PSD using true FFT frequencies."""
    shape = psd_shifted.shape
    dim = len(shape)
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
    
    k_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    return k_centers, radial

# ============================================================
# 1) Theoretical Matern PSD (Anisotropic)
# ============================================================

def matern_theoretical_psd(shape: tuple, rhos: List[float], nu: float, device="cpu"):
    """
    Computes the theoretical PSD of Matern noise on a discrete grid.
    rhos: list of length scales [rho_d, rho_h, rho_w] or [rho]
    """
    dim = len(shape)
    if len(rhos) == 1:
        rhos = [rhos[0]] * dim
        
    freq_axes = [torch.fft.fftfreq(n, d=1.0, device=device) for n in shape]
    grids = torch.meshgrid(*freq_axes, indexing="ij")
    
    # Anisotropic spectral term: 4 * pi^2 * sum( (rho_i * k_i)^2 )
    spectral_term = 0.0
    for i, (grid, r) in enumerate(zip(grids, rhos)):
        spectral_term += (2 * math.pi * r * grid)**2
        
    # PSD proportional to (1 + spectral_term)^-(nu + dim/2)
    S0 = (1.0 + spectral_term).pow(-(nu + dim / 2.0))
    
    # Remove DC component (Enforce zero mean)
    dc_idx = (0,) * dim
    S0[dc_idx] = 0.0
    
    # Scale to match unit variance: E|FFT|^2 = N^2 * S0 / sum(S0)
    N = int(np.prod(shape))
    denom = float(S0.sum().item()) + 1e-12
    P_unshifted = (N ** 2) * (S0 / denom)
    
    spatial_dims = tuple(range(len(shape)))
    return fft.fftshift(P_unshifted, dim=spatial_dims)

# ============================================================
# 2) Optimization Logic
# ============================================================

def optimize_noise_params(target_psd: torch.Tensor, initial_rho: float = 5.0, initial_nu: float = 1.5, 
                         anisotropic: bool = True, weight_low_mid: bool = True):
    """
    Fits rhos and nu by matching the radial PSD profile.
    """
    shape = target_psd.shape
    device = target_psd.device
    
    # 1. Compute Data Radial Profile
    print(f"Computing radial profile for target PSD...")
    k_data, p_data = radial_average_psd_numpy(target_psd.cpu().numpy())
    
    # Filter out DC and extremely high frequencies where log(0) might happen
    valid_mask = (k_data > 0) & (p_data > 1e-12)
    k_fit = k_data[valid_mask]
    p_fit_log = np.log(p_data[valid_mask])
    
    # Weights for radial profile
    if weight_low_mid:
        weights = 1.0 / (1.0 + np.exp(10 * (k_fit - 0.25)))
        weights = np.maximum(weights, 0.1)
    else:
        weights = np.ones_like(k_fit)

    def objective(params):
        if anisotropic:
            rhos = np.exp(params[:len(shape)])
            nu = np.exp(params[-1])
        else:
            rhos = [np.exp(params[0])] * len(shape)
            nu = np.exp(params[1])
            
        # Compute theoretical PSD and its radial average
        th_psd_vol = matern_theoretical_psd(shape, rhos, nu, device=device)
        _, p_th = radial_average_psd_numpy(th_psd_vol.cpu().numpy(), bin_count=len(k_data))
        
        p_th_valid = p_th[valid_mask]
        p_th_log = np.log(p_th_valid + 1e-12)
        
        # Mean Squared Error on Log-PSD
        loss = np.mean(weights * (p_fit_log - p_th_log)**2)
        return float(loss)

    # Initial guess
    if anisotropic:
        x0 = [math.log(initial_rho)] * len(shape) + [math.log(initial_nu)]
        bounds = [(math.log(0.1), math.log(200.0))] * len(shape) + [(math.log(0.1), math.log(10.0))]
    else:
        x0 = [math.log(initial_rho), math.log(initial_nu)]
        bounds = [(math.log(0.1), math.log(200.0)), (math.log(0.1), math.log(10.0))]

    print(f"Initial Loss (Radial): {objective(x0):.6f}")
    
    # Test sensitivity
    x_test = [v + 0.01 for v in x0]
    print(f"Sensitivity Check (Loss at x0+0.01): {objective(x_test):.6f}")

    print(f"Starting optimization (anisotropic={anisotropic}, method=L-BFGS-B)...")
    res = minimize(objective, x0=x0, bounds=bounds, method="L-BFGS-B", 
                   options={'eps': 1e-3, 'ftol': 1e-9})
    
    print(f"Final Loss: {res.fun:.6f}")
    
    if anisotropic:
        final_rhos = [float(r) for r in np.exp(res.x[:len(shape)])]
        final_nu = float(np.exp(res.x[-1]))
    else:
        final_rhos = [float(np.exp(res.x[0]))] * len(shape)
        final_nu = float(np.exp(res.x[1]))
        
    return final_rhos, final_nu, res

# ============================================================
# 3) Entry Point
# ============================================================

def main():

    # 1. Load Data
    cfg = get_cfg()

    os.makedirs(cfg.out_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Initializing DataModule for {cfg.dataset}...")
    datamodule = DataFactory.create_datamodule(cfg)
    datamodule.setup()
    loader = datamodule.train_dataloader()

    # 2. Compute Dataset Average PSD
    print(f"Loading up to {cfg.max_samples} samples...")
    psd_accum = 0.0
    count = 0
    spatial_dims = None
    
    for batch in loader:
        # Standard healthy loader returns (volume, mask, tooth_id)
        x = batch[0]
        
        if count == 0:
            print(f"Input batch shape: {x.shape}")
            print(f"Input value range: [{x.min():.3f}, {x.max():.3f}]")
            if x.abs().max() < 1e-6:
                print("WARNING: Input data seems to be all zeros!")
            
            spatial_dims = tuple(range(x.ndim - cfg.dim, x.ndim))
            SHAPE = x.shape[-cfg.dim:]
            
        psd_accum += compute_psd(x, spatial_dims)
        count += 1
        if count * cfg.batch_size >= cfg.max_samples:
            break
            
    if count == 0:
        print("ERROR: No data loaded. Check your dataset paths.")
        return

    avg_psd = psd_accum / count
    avg_psd = avg_psd.to(device)

    # 3. Optimize
    # Use config values as starting point if available
    init_rho = cfg.length_scale[0] if len(cfg.length_scale) > 0 else 5.0
    init_nu = cfg.smoothness
    
    final_rhos, final_nu, res = optimize_noise_params(
        avg_psd, 
        initial_rho=init_rho,
        initial_nu=init_nu,
        anisotropic=cfg.anisotropic, 
        weight_low_mid=not cfg.no_weighting
    )

    # 4. Results & Export
    print("\n" + "="*50)
    print("OPTIMIZATION COMPLETED")
    print(f"Dataset: {cfg.dataset.upper()}")
    print(f"Shape: {SHAPE}")
    print(f"Final Rho(s): {[round(r, 4) for r in final_rhos]}")
    print(f"Final Nu: {round(final_nu, 4)}")
    print(f"Success: {res.success}, Message: {res.message}")
    print("="*50)

    # Export configuration
    results = {
        "dataset": cfg.dataset,
        "rhos": final_rhos,
        "nu": final_nu,
        "anisotropic": cfg.anisotropic,
        "recommended_command": f"--noise_type matern --length_scale {' '.join([str(round(r, 4)) for r in final_rhos])} --smoothness {round(final_nu, 4)}"
    }
    
    results_path = os.path.join(cfg.out_dir, f"matern_params_{cfg.dataset}.json")
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=4)
        
    print(f"\nResults saved to {results_path}")
    print(f"Use these flags in run_train.py:\n{results['recommended_command']}")

    # 5. Plot Comparison
    k_data, p_data = radial_average_psd_numpy(avg_psd.cpu().numpy())
    th_psd_vol = matern_theoretical_psd(SHAPE, final_rhos, final_nu)
    k_th, p_th = radial_average_psd_numpy(th_psd_vol.cpu().numpy())
    
    plt.figure(figsize=(10, 6))
    plt.loglog(k_data[k_data>0], p_data[k_data>0], 'k-', label='Data PSD')
    plt.loglog(k_th[k_th>0], p_th[k_th>0], 'r--', label=f'Fitted Matern (nu={final_nu:.2f})')
    plt.title(f"Spectral Profile Matching - {cfg.dataset.upper()}")
    plt.xlabel("Frequency |k|")
    plt.ylabel("Power")
    plt.legend()
    plt.grid(True, which="both", alpha=0.3)
    
    plot_path = os.path.join(cfg.out_dir, f"psd_matching_{cfg.dataset}.png")
    plt.savefig(plot_path)
    print(f"Comparison plot saved to {plot_path}")

if __name__ == "__main__":
    main()
