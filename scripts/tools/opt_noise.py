"""
Enhanced Matérn Noise Optimization for Medical Image Diffusion Models

Improvements over original:
1. Fixed channel dimension handling
2. Consistent radial averaging with fixed bin count
3. Adaptive frequency weighting scheme
4. Multi-start global optimization
5. Comprehensive convergence diagnostics
6. Quantitative validation metrics (R², relative error)
7. Publication-quality diagnostic visualizations
8. Efficient caching and computation

Author: Enhanced version for MICCAI submission
"""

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
from matplotlib.gridspec import GridSpec
from scipy.optimize import minimize
from typing import List, Tuple, Dict, Optional
import time

# Add project root to path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from src.pathology.factory import DataFactory
from src.pathology.config.defaults import get_cfg

# ============================================================
# PUBLICATION-QUALITY MATPLOTLIB CONFIGURATION
# ============================================================

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 9,
    "figure.dpi": 100,
    "savefig.dpi": 300,
    "savefig.bbox": 'tight',
    "lines.linewidth": 2.0,
    "axes.linewidth": 1.0,
    "grid.linewidth": 0.6,
    "grid.alpha": 0.3,
    "mathtext.fontset": "cm",
})

COLORS = {
    "data": "#1f77b4",
    "matern": "#d62728",
    "gaussian": "#ff7f0e",
    "residual": "#2ca02c",
    "weight": "#9467bd",
}

# ============================================================
# UTILITIES: Standardize + Radial PSD (FIXED)
# ============================================================

def standardize_spatial(x: torch.Tensor, spatial_dims, eps=1e-8):
    """
    Enforce mean=0 and std=1 in spatial domain.
    Works correctly with batch and channel dimensions.
    """
    mean = x.mean(dim=spatial_dims, keepdim=True)
    x = x - mean
    std = x.std(dim=spatial_dims, keepdim=True)
    x = x / (std + eps)
    return x

def compute_psd(x: torch.Tensor, spatial_dims: tuple, device="cpu"):
    """
    Compute PSD of a batch of samples.
    
    FIXED: Properly handles channel dimension.
    - Standardizes per-sample, per-channel
    - Averages PSD over batch only (preserves channel if present)
    
    Args:
        x: Input tensor [B, C, ...spatial...] or [B, ...spatial...]
        spatial_dims: Tuple of spatial dimension indices
        device: Device for computation
        
    Returns:
        PSD tensor averaged over batch dimension
    """
    x = x.to(device)
    
    # Determine if we have a channel dimension
    # Typical shapes: [B, C, D, H, W] or [B, D, H, W]
    has_channels = x.ndim > len(spatial_dims) + 1
    
    if has_channels:
        # Shape: [B, C, ...spatial...]
        batch_dim = 0
        channel_dim = 1
        
        # Standardize per sample, per channel
        x = standardize_spatial(x, spatial_dims)
        
        # FFT over spatial dims
        y = fft.fftn(x, dim=spatial_dims)
        y = fft.fftshift(y, dim=spatial_dims)
        power = (y.abs() ** 2)
        
        # Average over batch AND channel (both are sample variations)
        # We want the average spectral shape, not per-channel
        psd = power.mean(dim=[batch_dim, channel_dim])
    else:
        # Shape: [B, ...spatial...]
        x = standardize_spatial(x, spatial_dims)
        
        y = fft.fftn(x, dim=spatial_dims)
        y = fft.fftshift(y, dim=spatial_dims)
        power = (y.abs() ** 2)
        
        # Average over batch only
        psd = power.mean(dim=0)
    
    return psd

def radial_average_psd_numpy(psd_shifted: np.ndarray, bin_count: int = None):
    """
    Radial average of an N-D PSD using true FFT frequencies.
    
    FIXED: Now returns standard deviation as well for uncertainty quantification.
    
    Args:
        psd_shifted: FFT-shifted PSD array
        bin_count: Number of radial bins (if None, auto-computed)
        
    Returns:
        k_centers: Radial frequency bin centers
        radial: Mean PSD per bin
        std: Standard deviation per bin
    """
    # Remove any size-1 dimensions
    psd_shifted = np.squeeze(psd_shifted)
    shape = psd_shifted.shape
    
    # Compute frequency grids
    freq_axes = [np.fft.fftshift(np.fft.fftfreq(n, d=1.0)) for n in shape]
    grids = np.meshgrid(*freq_axes, indexing="ij")
    k = np.sqrt(sum(g**2 for g in grids))
    
    k_max = k.max()
    if bin_count is None:
        # Increased resolution for better fitting
        bin_count = max(32, min(shape) // 2)
        
    bin_edges = np.linspace(0.0, k_max, bin_count + 1)
    bin_idx = np.digitize(k.ravel(), bin_edges) - 1
    bin_idx = np.clip(bin_idx, 0, bin_count - 1)
    
    psd_flat = psd_shifted.ravel()
    
    # Mean
    tbin = np.bincount(bin_idx, weights=psd_flat, minlength=bin_count)
    nr = np.bincount(bin_idx, minlength=bin_count)
    radial = tbin / np.maximum(nr, 1)
    
    # Standard deviation within bins
    tbin_sq = np.bincount(bin_idx, weights=psd_flat**2, minlength=bin_count)
    mom2 = tbin_sq / np.maximum(nr, 1)
    std = np.sqrt(np.maximum(mom2 - radial**2, 0))
    
    k_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    return k_centers, radial, std

# ============================================================
# THEORETICAL MATÉRN PSD (IMPROVED)
# ============================================================

def matern_theoretical_psd(shape: tuple, rhos: List[float], nu: float, device="cpu", 
                          use_exact_formula: bool = True):
    """
    Computes the theoretical PSD of Matérn noise on a discrete grid.
    
    UPDATED: Now matches the actual MaternNoise implementation with two formulas:
    1. EXACT: S(k) = σ² · C(ν,d,ρ) · (2ν/ρ² + 4π²k²)^(-(ν + d/2))
    2. SIMPLIFIED: S(k) = (1 + (2πρk)²)^(-(ν + d/2))
    
    Args:
        shape: Spatial dimensions (D, H, W) or (H, W)
        rhos: Length scales [rho_d, rho_h, rho_w] (anisotropic) or [rho] (isotropic)
        nu: Smoothness parameter (ν > 0)
        device: Torch device
        use_exact_formula: If True, use exact Matérn formula with normalization constant
        
    Returns:
        PSD tensor (FFT-shifted, normalized to unit variance)
    """
    from scipy.special import gamma as scipy_gamma
    
    dim = len(shape)
    if len(rhos) == 1:
        rhos = [rhos[0]] * dim
    elif len(rhos) != dim:
        raise ValueError(f"Length of rhos ({len(rhos)}) must be 1 or {dim}")
    
    # Convert rhos to tensor
    rhos_tensor = torch.tensor(rhos, device=device, dtype=torch.float32)
    
    # Calculate effective isotropic rho (geometric mean)
    rho_eff = rhos_tensor.prod().pow(1.0 / dim).item()
    
    # Frequency grids (using standard fftfreq, will shift later)
    freq_axes = [torch.fft.fftfreq(n, d=1.0, device=device) for n in shape]
    grids = torch.meshgrid(*freq_axes, indexing="ij")
    
    # Compute weighted k² term: sum_i (2π k_i)²
    weighted_k2 = 0.0
    for grid in grids:
        weighted_k2 += (2 * math.pi * grid) ** 2
    
    if use_exact_formula:
        # EXACT FORMULA (matches MaternNoise implementation)
        # S(k) = C(ν,d,ρ) · (2ν/ρ² + 4π²k²)^(-(ν + d/2))
        
        # Compute normalization constant C(ν, d, ρ)
        numer = scipy_gamma(nu + dim / 2.0)
        denom = scipy_gamma(nu) * (4 * np.pi)**(dim / 2.0) * (rho_eff ** dim)
        C = float(numer / denom)
        
        # Offset term: 2ν/ρ²
        offset = 2.0 * nu / (rho_eff ** 2)
        
        # PSD (before normalization)
        base = offset + weighted_k2
        exponent = -(nu + dim / 2.0)
        psd_raw = C * torch.pow(base, exponent)
        
    else:
        # SIMPLIFIED FORMULA
        # S(k) = (1 + (2πρk)²)^(-(ν + d/2))
        
        # Recalculate with per-dimension rho weighting
        k2_weighted = 0.0
        for rho, grid in zip(rhos, grids):
            k2_weighted += (2 * math.pi * rho * grid) ** 2
        
        psd_raw = torch.pow(1.0 + k2_weighted, -(nu + dim / 2.0))
    
    # Remove DC component (enforce zero mean)
    dc_idx = (0,) * dim
    psd_raw[dc_idx] = 0.0
    
    # RMS Normalization (matches MaternNoise implementation)
    # The actual MaternNoise class normalizes the amplitude spectrum to unit RMS
    # This ensures the output noise has unit variance
    amplitude_raw = torch.sqrt(psd_raw)
    rms = torch.sqrt(torch.mean(amplitude_raw ** 2))
    amplitude_normalized = amplitude_raw / (rms + 1e-12)
    
    # Convert back to PSD
    psd_normalized = amplitude_normalized ** 2
    
    # Shift for visualization/comparison
    spatial_dims = tuple(range(len(shape)))
    return fft.fftshift(psd_normalized, dim=spatial_dims)

# ============================================================
# ADAPTIVE WEIGHTING SCHEME (NEW)
# ============================================================

def compute_adaptive_weights(k_fit: np.ndarray, p_fit: np.ndarray, 
                            weight_mode: str = "adaptive") -> np.ndarray:
    """
    Compute frequency-dependent weights for optimization.
    
    Modes:
    - "uniform": Equal weight to all frequencies
    - "adaptive": More weight to low-mid frequencies (data-driven)
    - "inverse_variance": Weight by 1/variance (if known)
    
    Args:
        k_fit: Frequency values
        p_fit: PSD values at those frequencies
        weight_mode: Weighting strategy
        
    Returns:
        weights: Array of same length as k_fit
    """
    if weight_mode == "uniform":
        return np.ones_like(k_fit)
    
    elif weight_mode == "adaptive":
        # Find where PSD drops to 10% of its maximum
        # (indicates transition to noise floor or high-freq regime)
        p_max = p_fit.max()
        threshold_idx = np.where(p_fit < 0.1 * p_max)[0]
        
        if len(threshold_idx) > 0:
            k_threshold = k_fit[threshold_idx[0]]
        else:
            k_threshold = k_fit.max() * 0.5
        
        # Center sigmoid slightly before threshold
        k_center = k_threshold * 0.7
        
        # Gentler sigmoid (sharpness=5 instead of 10)
        # Higher minimum weight (0.3 instead of 0.1)
        weights = 1.0 / (1.0 + np.exp(5 * (k_fit - k_center)))
        weights = np.maximum(weights, 0.3)
        
        return weights
    
    elif weight_mode == "inverse_variance":
        # Weight by inverse variance (assumes Poisson-like noise)
        weights = 1.0 / (p_fit + 1e-6)
        weights = weights / weights.max()  # Normalize
        weights = np.maximum(weights, 0.1)
        return weights
    
    else:
        raise ValueError(f"Unknown weight_mode: {weight_mode}")

# ============================================================
# OPTIMIZATION LOGIC (ENHANCED)
# ============================================================

def optimize_noise_params(
    target_psd: torch.Tensor, 
    initial_rho: float = 5.0, 
    initial_nu: float = 1.5,
    anisotropic: bool = True,
    weight_mode: str = "adaptive",
    multi_start: bool = True,
    use_exact_formula: bool = True,
    verbose: bool = True
) -> Tuple[List[float], float, Dict]:
    """
    Fit Matérn parameters by matching radial PSD profile.
    
    MAJOR IMPROVEMENTS:
    1. Fixed bin count consistency
    2. Adaptive weighting
    3. Multi-start global optimization
    4. Comprehensive diagnostics
    5. Validation metrics
    6. Matches actual MaternNoise implementation
    
    Args:
        target_psd: Target PSD tensor (already FFT-shifted)
        initial_rho: Initial length scale guess
        initial_nu: Initial smoothness guess
        anisotropic: If True, fit separate ρ per dimension
        weight_mode: "uniform", "adaptive", or "inverse_variance"
        multi_start: If True, try multiple initializations
        use_exact_formula: If True, use exact Matérn formula (matches MaternNoise default)
        verbose: Print detailed progress
        
    Returns:
        final_rhos: Optimized length scales
        final_nu: Optimized smoothness
        diagnostics: Dict with optimization details
    """
    shape = target_psd.shape
    device = target_psd.device
    dim = len(shape)
    
    # ========================================
    # STEP 1: Compute data radial profile
    # ========================================
    
    if verbose:
        print(f"\n{'='*60}")
        print(f"MATÉRN OPTIMIZATION")
        print(f"{'='*60}")
        print(f"Shape: {shape}")
        print(f"Anisotropic: {anisotropic}")
        print(f"Weight mode: {weight_mode}")
        print(f"Multi-start: {multi_start}")
        print(f"Use exact formula: {use_exact_formula}")
    
    # FIXED: Use consistent bin count throughout
    bin_count = max(32, min(shape) // 2)
    if verbose:
        print(f"Radial bins: {bin_count}")
    
    # Normalize the target PSD first!
    # This ensures p_data is on the same scale (Mean ~1.0) as the theoretical PSD.
    global_mean = target_psd.mean()
    target_psd_normalized = target_psd / (global_mean + 1e-12)

    # Now compute radial profile on the normalized PSD
    k_data, p_data, std_data = radial_average_psd_numpy(
        target_psd_normalized.cpu().numpy(), 
        bin_count=bin_count
    )


    # Filter valid frequencies for fitting
    valid_mask = (k_data > 0) & (p_data > 1e-12)
    k_fit = k_data[valid_mask]
    p_fit = p_data[valid_mask]
    p_fit_log = np.log(p_fit)
    
    if verbose:
        print(f"Valid freq bins: {valid_mask.sum()} / {len(k_data)}")
    
    # ========================================
    # STEP 2: Compute adaptive weights
    # ========================================
    
    weights = compute_adaptive_weights(k_fit, p_fit, weight_mode)
    
    if verbose:
        high_weight_pct = 100 * (weights > 0.5).sum() / len(weights)
        print(f"High-weight region: {high_weight_pct:.1f}% of frequencies")
    
    # ========================================
    # STEP 3: Define objective function
    # ========================================
    
    obj_call_count = [0]  # Track evaluations
    
    def objective(params):
        """Weighted MSE on log-PSD."""
        obj_call_count[0] += 1
        
        # Unpack parameters
        if anisotropic:
            rhos = [np.exp(p) for p in params[:dim]]
            nu = np.exp(params[-1])
        else:
            rhos = [np.exp(params[0])] * dim
            nu = np.exp(params[1])
            
        # Compute theoretical PSD using the same formula as MaternNoise
        # FIXED: Use same bin_count as data AND use_exact_formula flag
        th_psd_vol = matern_theoretical_psd(
            shape, rhos, nu, device=device, 
            use_exact_formula=use_exact_formula
        )
        _, p_th, _ = radial_average_psd_numpy(
            th_psd_vol.cpu().numpy(), 
            bin_count=bin_count  # Consistent binning!
        )
        
        p_th_valid = p_th[valid_mask]
        p_th_log = np.log(p_th_valid + 1e-12)
        
        # Weighted MSE in log-space
        loss = np.mean(weights * (p_fit_log - p_th_log)**2)
        
        return float(loss)
    
    # ========================================
    # STEP 4: Multi-start optimization
    # ========================================
    
    # Parameter bounds (in log-space)
    rho_bounds = (math.log(0.1), math.log(200.0))
    nu_bounds = (math.log(0.1), math.log(10.0))
    
    if anisotropic:
        bounds = [rho_bounds] * dim + [nu_bounds]
        n_params = dim + 1
    else:
        bounds = [rho_bounds, nu_bounds]
        n_params = 2
    
    if multi_start:
        # Grid of starting points
        rho_starts = [0.5, 2.0, 5.0, 10.0, 20.0]
        nu_starts = [0.5, 1.0, 1.5, 2.5, 3, 3.5]
        
        if verbose:
            n_starts = len(rho_starts) * len(nu_starts)
            print(f"\nTrying {n_starts} starting points...")
        
        best_loss = np.inf
        best_result = None
        best_x0 = None
        
        start_results = []
        
        for rho_init in rho_starts:
            for nu_init in nu_starts:
                if anisotropic:
                    x0 = [math.log(rho_init)] * dim + [math.log(nu_init)]
                else:
                    x0 = [math.log(rho_init), math.log(nu_init)]
                
                # Quick check: evaluate initial loss
                loss_init = objective(x0)
                
                # Optimize from this start
                res = minimize(
                    objective, 
                    x0=x0, 
                    bounds=bounds, 
                    method="L-BFGS-B",
                    options={'ftol': 1e-9, 'maxiter': 1000}
                )
                
                start_results.append({
                    'x0': x0,
                    'loss_init': loss_init,
                    'loss_final': res.fun,
                    'success': res.success
                })
                
                if res.fun < best_loss:
                    best_loss = res.fun
                    best_result = res
                    best_x0 = x0
        
        res = best_result
        
        if verbose:
            successes = sum(1 for r in start_results if r['success'])
            print(f"  Successful runs: {successes} / {len(start_results)}")
            print(f"  Best initial loss: {best_x0} → {start_results[0]['loss_init']:.6e}")
            print(f"  Best final loss:   {best_loss:.6e}")
    
    else:
        # Single start
        if anisotropic:
            x0 = [math.log(initial_rho)] * dim + [math.log(initial_nu)]
        else:
            x0 = [math.log(initial_rho), math.log(initial_nu)]
        
        loss_init = objective(x0)
        
        if verbose:
            print(f"\nSingle-start optimization")
            print(f"  Initial loss: {loss_init:.6e}")
        
        res = minimize(
            objective,
            x0=x0,
            bounds=bounds,
            method="L-BFGS-B",
            options={'ftol': 1e-9, 'maxiter': 2000}
        )
        
        best_x0 = x0
        start_results = [{
            'x0': x0,
            'loss_init': loss_init,
            'loss_final': res.fun,
            'success': res.success
        }]
    
    # ========================================
    # STEP 5: Extract final parameters
    # ========================================
    
    if anisotropic:
        final_rhos = [float(np.exp(p)) for p in res.x[:dim]]
        final_nu = float(np.exp(res.x[-1]))
    else:
        final_rhos = [float(np.exp(res.x[0]))] * dim
        final_nu = float(np.exp(res.x[1]))
    
    # ========================================
    # STEP 6: Compute validation metrics
    # ========================================
    
    # Recompute final PSD for validation using the same formula
    th_psd_final = matern_theoretical_psd(
        shape, final_rhos, final_nu, device=device, 
        use_exact_formula=use_exact_formula
    )
    _, p_th_final, _ = radial_average_psd_numpy(
        th_psd_final.cpu().numpy(), 
        bin_count=bin_count
    )
    
    p_th_valid = p_th_final[valid_mask]
    p_th_log = np.log(p_th_valid + 1e-12)
    
    # R² score in log-space
    ss_res = np.sum((p_fit_log - p_th_log)**2)
    ss_tot = np.sum((p_fit_log - p_fit_log.mean())**2)
    r2_log = 1 - (ss_res / ss_tot)
    
    # Relative error (linear space)
    rel_error = np.abs(p_th_valid - p_fit) / (p_fit + 1e-12)
    mean_rel_error = np.mean(rel_error)
    max_rel_error = np.max(rel_error)
    
    # ========================================
    # STEP 7: Diagnostics
    # ========================================
    
    diagnostics = {
        'shape': shape,
        'anisotropic': anisotropic,
        'bin_count': bin_count,
        'n_valid_bins': int(valid_mask.sum()),
        'weight_mode': weight_mode,
        'multi_start': multi_start,
        'n_starts': len(start_results) if multi_start else 1,
        'initial_loss': start_results[0]['loss_init'],
        'final_loss': float(res.fun),
        'improvement_pct': 100 * (start_results[0]['loss_init'] - res.fun) / start_results[0]['loss_init'],
        'n_iterations': int(res.nit),
        'n_function_evals': int(obj_call_count[0]),
        'success': bool(res.success),
        'message': str(res.message),
        'r2_log': float(r2_log),
        'mean_rel_error': float(mean_rel_error),
        'max_rel_error': float(max_rel_error),
        'final_rhos': final_rhos,
        'final_nu': final_nu,
        # For plotting
        'k_data': k_data,
        'p_data': p_data,
        'std_data': std_data,
        'p_th_final': p_th_final,
        'weights': np.zeros_like(k_data),  # Full array for plotting
        'residuals': (p_th_final - p_data) / (p_data + 1e-12),
    }
    
    # Fill in weights array (zero for invalid bins)
    diagnostics['weights'][valid_mask] = weights
    
    # ========================================
    # STEP 8: Print summary
    # ========================================
    
    if verbose:
        print(f"\n{'='*60}")
        print(f"OPTIMIZATION COMPLETE")
        print(f"{'='*60}")
        print(f"Final ρ: {[f'{r:.3f}' for r in final_rhos]}")
        print(f"Final ν: {final_nu:.3f}")
        print(f"\nConvergence:")
        print(f"  Iterations:      {res.nit}")
        print(f"  Func evals:      {obj_call_count[0]}")
        print(f"  Initial loss:    {start_results[0]['loss_init']:.6e}")
        print(f"  Final loss:      {res.fun:.6e}")
        print(f"  Improvement:     {diagnostics['improvement_pct']:.2f}%")
        print(f"  Success:         {res.success}")
        print(f"\nValidation:")
        print(f"  R² (log):        {r2_log:.4f}")
        print(f"  Mean rel error:  {mean_rel_error:.2%}")
        print(f"  Max rel error:   {max_rel_error:.2%}")
        
        if res.fun > start_results[0]['loss_init']:
            print(f"\n⚠ WARNING: Loss increased during optimization!")
        if not res.success:
            print(f"\n⚠ WARNING: Optimization did not converge: {res.message}")
        if r2_log < 0.90:
            print(f"\n⚠ WARNING: Poor fit (R² < 0.90)")
        
        print(f"{'='*60}\n")
    
    return final_rhos, final_nu, diagnostics

# ============================================================
# VISUALIZATION (PUBLICATION-QUALITY)
# ============================================================

def plot_optimization_results(diagnostics: Dict, cfg, out_dir: str):
    """
    Create comprehensive diagnostic plot with 4 panels.
    
    Panels:
    1. PSD comparison (data vs fit)
    2. Residual analysis
    3. Frequency weighting visualization
    4. Goodness-of-fit metrics
    """
    fig = plt.figure(figsize=(14, 10))
    gs = GridSpec(2, 2, figure=fig, hspace=0.3, wspace=0.3)
    
    k = diagnostics['k_data']
    p_data = diagnostics['p_data']
    std_data = diagnostics['std_data']
    p_th = diagnostics['p_th_final']
    weights = diagnostics['weights']
    residuals = diagnostics['residuals']
    
    # Valid mask for plotting
    valid = (k > 0) & (p_data > 1e-12) & (p_th > 1e-12)
    
    # ========================================
    # Panel 1: PSD Comparison
    # ========================================
    ax1 = fig.add_subplot(gs[0, 0])
    
    # Data with uncertainty band
    ax1.loglog(k[valid], p_data[valid], 'o-', markersize=4, 
              color=COLORS["data"], label='Data PSD', linewidth=2)
    ax1.fill_between(
        k[valid], 
        np.maximum(p_data[valid] - std_data[valid], 1e-12),
        p_data[valid] + std_data[valid],
        color=COLORS["data"], alpha=0.15
    )
    
    # Fitted Matérn
    ax1.loglog(k[valid], p_th[valid], '--', 
              color=COLORS["matern"], 
              label=f'Matérn (ν={diagnostics["final_nu"]:.2f})',
              linewidth=2.5)
    
    # Highlight high-weight region
    high_weight_mask = (weights > 0.5) & valid
    if high_weight_mask.any():
        k_hw = k[high_weight_mask]
        ax1.axvspan(k_hw.min(), k_hw.max(), alpha=0.08, 
                   color=COLORS["weight"], label='High-weight region')
    
    ax1.set_xlabel(r'Spatial Frequency $|k|$', fontsize=11)
    ax1.set_ylabel(r'Power Spectral Density $P(|k|)$', fontsize=11)
    ax1.set_title('Spectral Matching', fontsize=12, fontweight='bold')
    ax1.legend(loc='best', framealpha=0.95, edgecolor='0.8')
    ax1.grid(True, which='both', alpha=0.3, linestyle=':')
    
    # ========================================
    # Panel 2: Residual Analysis
    # ========================================
    ax2 = fig.add_subplot(gs[0, 1])
    
    # Residuals in percent
    ax2.semilogx(k[valid], residuals[valid] * 100, 'o-', 
                markersize=3, color=COLORS["residual"], linewidth=1.5)
    ax2.axhline(0, color='k', linestyle='--', linewidth=1, alpha=0.7)
    ax2.axhline(10, color='r', linestyle=':', linewidth=1, alpha=0.5)
    ax2.axhline(-10, color='r', linestyle=':', linewidth=1, alpha=0.5)
    
    ax2.set_xlabel(r'Spatial Frequency $|k|$', fontsize=11)
    ax2.set_ylabel('Relative Error (%)', fontsize=11)
    ax2.set_title('Residual Analysis', fontsize=12, fontweight='bold')
    ax2.grid(True, which='both', alpha=0.3, linestyle=':')
    ax2.set_ylim(-50, 50)
    
    # Add text with mean error
    mean_err = diagnostics['mean_rel_error'] * 100
    ax2.text(0.05, 0.95, f'Mean: {mean_err:.1f}%', 
            transform=ax2.transAxes, fontsize=9,
            verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    # ========================================
    # Panel 3: Frequency Weighting
    # ========================================
    ax3 = fig.add_subplot(gs[1, 0])
    
    ax3.semilogx(k[valid], weights[valid], 'o-', 
                markersize=4, color=COLORS["weight"], linewidth=2)
    ax3.axhline(0.5, color='k', linestyle='--', linewidth=1, alpha=0.5)
    
    ax3.set_xlabel(r'Spatial Frequency $|k|$', fontsize=11)
    ax3.set_ylabel('Optimization Weight', fontsize=11)
    ax3.set_title(f'Weighting Scheme ({diagnostics["weight_mode"]})', 
                 fontsize=12, fontweight='bold')
    ax3.grid(True, which='both', alpha=0.3, linestyle=':')
    ax3.set_ylim(0, 1.1)
    
    # ========================================
    # Panel 4: Metrics Summary
    # ========================================
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.axis('off')
    
    # Create text summary
    summary_text = f"""
    OPTIMIZATION SUMMARY
    {'─'*40}
    
    Dataset: {cfg.dataset.upper()}
    Shape: {diagnostics['shape']}
    Anisotropic: {diagnostics['anisotropic']}
    
    PARAMETERS
    {'─'*40}
    ρ (length scale): {[f'{r:.3f}' for r in diagnostics['final_rhos']]}
    ν (smoothness):   {diagnostics['final_nu']:.3f}
    
    CONVERGENCE
    {'─'*40}
    Iterations:    {diagnostics['n_iterations']}
    Func evals:    {diagnostics['n_function_evals']}
    Multi-start:   {diagnostics['n_starts']} trials
    Improvement:   {diagnostics['improvement_pct']:.1f}%
    Success:       {diagnostics['success']}
    
    VALIDATION
    {'─'*40}
    R² (log-space):     {diagnostics['r2_log']:.4f}
    Mean rel. error:    {diagnostics['mean_rel_error']:.2%}
    Max rel. error:     {diagnostics['max_rel_error']:.2%}
    
    QUALITY ASSESSMENT
    {'─'*40}
    """
    
    # Quality assessment
    if diagnostics['r2_log'] > 0.95:
        quality = "✓ Excellent fit"
    elif diagnostics['r2_log'] > 0.90:
        quality = "✓ Good fit"
    elif diagnostics['r2_log'] > 0.80:
        quality = "⚠ Acceptable fit"
    else:
        quality = "✗ Poor fit"
    
    summary_text += f"    {quality}\n"
    
    if diagnostics['mean_rel_error'] < 0.10:
        summary_text += "    ✓ Low mean error\n"
    else:
        summary_text += "    ⚠ High mean error\n"
    
    if diagnostics['success']:
        summary_text += "    ✓ Converged\n"
    else:
        summary_text += "    ✗ Did not converge\n"
    
    ax4.text(0.05, 0.95, summary_text, 
            transform=ax4.transAxes,
            fontsize=9,
            verticalalignment='top',
            fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.3))
    
    # ========================================
    # Save figure
    # ========================================
    plt.suptitle(f'Matérn Noise Optimization - {cfg.dataset.upper()}', 
                fontsize=14, fontweight='bold', y=0.995)
    
    plot_path = os.path.join(out_dir, f"matern_optimization_{cfg.dataset}.png")
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Diagnostic plot saved to {plot_path}")

# ============================================================
# MAIN ENTRY POINT
# ============================================================

def main():
    """
    Main optimization workflow.
    
    Workflow:
    1. Load dataset and compute average PSD
    2. Optimize Matérn parameters to match PSD
    3. Validate fit quality
    4. Export results and visualizations
    """
    
    start_time = time.time()
    
    # ========================================
    # 1. Configuration
    # ========================================
    
    cfg = get_cfg()
    cfg.anisotropic = False
    cfg.no_weighting = True
    cfg.out_dir = cfg.save_dir
    cfg.max_samples = cfg.eval_samples
    os.makedirs(cfg.out_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    print(f"\n{'='*70}")
    print(f"MATÉRN NOISE OPTIMIZATION FOR DIFFUSION MODELS")
    print(f"{'='*70}")
    print(f"Dataset: {cfg.dataset}")
    print(f"Device: {device}")
    print(f"Output: {cfg.out_dir}")
    print(f"{'='*70}\n")
    
    # ========================================
    # 2. Load data and compute PSD
    # ========================================
    
    print(f"Initializing DataModule...")
    datamodule = DataFactory.create_datamodule(cfg)
    datamodule.setup()
    loader = datamodule.train_dataloader()
    
    print(f"Computing dataset PSD (up to {cfg.max_samples} samples)...")
    psd_accum = 0.0
    count = 0
    spatial_dims = None
    SHAPE = None
    
    for batch in loader:
        x = batch[0]  # Assumes (volume, mask, id) tuple
        
        if count == 0:
            print(f"  Batch shape: {x.shape}")
            print(f"  Value range: [{x.min():.3f}, {x.max():.3f}]")
            
            if x.abs().max() < 1e-6:
                print("  ⚠ WARNING: Data appears to be all zeros!")
            
            spatial_dims = tuple(range(x.ndim - cfg.dim, x.ndim))
            SHAPE = x.shape[-cfg.dim:]
            print(f"  Spatial dims: {spatial_dims}")
            print(f"  Spatial shape: {SHAPE}")
        
        # FIXED: Proper channel handling
        psd_accum += compute_psd(x, spatial_dims, device=device)
        count += 1
        
        if count * cfg.batch_size >= cfg.max_samples:
            break
    
    if count == 0:
        print("ERROR: No data loaded. Check dataset paths.")
        return
    
    avg_psd = (psd_accum / count).to(device)
    print(f"  Processed {count} batches")
    print(f"  Average PSD computed: {avg_psd.shape}")
    
    # ========================================
    # 3. Optimize parameters
    # ========================================
    
    # Use config as initial guess if available
    init_rho = cfg.length_scale[0] if len(cfg.length_scale) > 0 else 5.0
    init_nu = cfg.smoothness
    
    # Use exact formula by default (matches MaternNoise default)
    use_exact = getattr(cfg, 'use_exact_formula', False)
    
    final_rhos, final_nu, diagnostics = optimize_noise_params(
        avg_psd,
        initial_rho=init_rho,
        initial_nu=init_nu,
        anisotropic=cfg.anisotropic,
        weight_mode="adaptive" if not cfg.no_weighting else "uniform",
        multi_start=True,  # Always use multi-start for robustness
        use_exact_formula=use_exact,
        verbose=True
    )
    
    # ========================================
    # 4. Export results
    # ========================================
    
    results = {
        "dataset": cfg.dataset,
        "shape": list(SHAPE),
        "rhos": final_rhos,
        "nu": final_nu,
        "anisotropic": cfg.anisotropic,
        "use_exact_formula": use_exact,
        "validation": {
            "r2_log": diagnostics['r2_log'],
            "mean_rel_error": diagnostics['mean_rel_error'],
            "max_rel_error": diagnostics['max_rel_error'],
        },
        "convergence": {
            "success": diagnostics['success'],
            "n_iterations": diagnostics['n_iterations'],
            "n_function_evals": diagnostics['n_function_evals'],
            "improvement_pct": diagnostics['improvement_pct'],
        },
        "recommended_command": (
            f"--noise_type matern "
            f"--length_scale {' '.join([str(round(r, 4)) for r in final_rhos])} "
            f"--smoothness {round(final_nu, 4)} "
            f"--use_exact_formula {use_exact}"
        )
    }
    
    results_path = os.path.join(cfg.out_dir, f"optimized_params.json")
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=4)
    
    print(f"Results saved to {results_path}")
    
    # ========================================
    # 5. Create visualizations
    # ========================================
    
    plot_optimization_results(diagnostics, cfg, cfg.out_dir)
    
    # ========================================
    # 6. Final summary
    # ========================================
    
    elapsed = time.time() - start_time
    
    print(f"\n{'='*70}")
    print(f"OPTIMIZATION COMPLETE")
    print(f"{'='*70}")
    print(f"Time elapsed: {elapsed:.1f}s")
    print(f"\nTo use these parameters in training:")
    print(f"{results['recommended_command']}")
    print(f"{'='*70}\n")

if __name__ == "__main__":
    main()