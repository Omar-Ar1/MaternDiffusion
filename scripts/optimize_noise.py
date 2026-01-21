import os
import sys
import math
import numpy as np
import torch
import torch.fft as fft

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy.optimize import minimize

# ---------------------------
# Imports (Adjust path if needed)
# ---------------------------
sys.path.append("/gpfs/workdir/arbiom/3D_Pathology_Detection")
from src.pathology.data import ToothNPYDataset, MVTecADDataset
#from src.pathology.utils.simplex_noise import AsyncSimplexNoise, generate_single_noise
# ============================================================
# 0) Utilities: standardize + radial PSD in *true frequency* bins
# ============================================================
def standardize_spatial(x: torch.Tensor, spatial_dims, eps=1e-8):
    """
    Enforce mean=0 and std=1 in spatial domain (per sample, per channel).
    This is the fairness condition you requested for ALL noises + dataset samples.
    """
    mean = x.mean(dim=spatial_dims, keepdim=True)
    x = x - mean
    std = x.std(dim=spatial_dims, keepdim=True)
    x = x / (std + eps)
    return x

def radial_average_psd_numpy(psd_shifted: np.ndarray, bin_count: int = None):
    """
    Radial average of an N-D PSD using *true FFT frequencies* (cycles/voxel).
    Expects psd_shifted is already fftshift'ed and purely spatial (no batch/channel).
    Returns:
        k_centers: radial frequency bin centers (cycles/voxel)
        radial_profile: mean PSD in each radial bin
    """
    shape = psd_shifted.shape
    dim = len(shape)

    # Frequency coordinates per axis (cycles/voxel), shifted to match fftshift'ed PSD
    freq_axes = [np.fft.fftshift(np.fft.fftfreq(n, d=1.0)) for n in shape]
    grids = np.meshgrid(*freq_axes, indexing="ij")
    k = np.sqrt(sum(g**2 for g in grids))  # |f| in cycles/voxel

    k_max = k.max()
    if bin_count is None:
        # Reasonable default: ~Nyquist resolution along the smallest axis
        bin_count = max(16, min(shape) // 2)

    # Uniform bins in frequency magnitude
    bin_edges = np.linspace(0.0, k_max, bin_count + 1)
    bin_idx = np.digitize(k.ravel(), bin_edges) - 1
    bin_idx = np.clip(bin_idx, 0, bin_count - 1)

    psd_flat = psd_shifted.ravel()
    tbin = np.bincount(bin_idx, weights=psd_flat, minlength=bin_count)
    nr = np.bincount(bin_idx, minlength=bin_count)
    radial = tbin / np.maximum(nr, 1)

    k_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    return k_centers, radial

def batch_mean_psd_profile(x: torch.Tensor, dim: int, device="cuda", bin_count=None):
    """
    Compute mean radial PSD profile for a batch tensor x.
    Handles shapes:
      - [B, *spatial] or
      - [B, C, *spatial]
    PSD units match your original code: power = |FFTN(x)|^2 (no 1/N scaling).
    """
    x = x.to(device).float()

    # Identify spatial dims (last `dim` dims)
    spatial_dims = tuple(range(x.ndim - dim, x.ndim))

    # Standardize (mean=0, std=1) per sample, per channel
    x = standardize_spatial(x, spatial_dims)

    # FFT over spatial dims
    y = fft.fftn(x, dim=spatial_dims)
    y = fft.fftshift(y, dim=spatial_dims)
    power = (y.abs() ** 2)

    # Reduce batch + channel if present => purely spatial PSD
    # If x is [B, C, ...], reduce dims (0,1); if [B, ...], reduce dim (0)
    reduce_dims = tuple(range(0, x.ndim - dim))
    psd = power.mean(dim=reduce_dims)  # average over batch/channel

    k_centers, radial = radial_average_psd_numpy(psd.detach().cpu().numpy(), bin_count=bin_count)
    return k_centers, radial

# ============================================================
# 1) Dataset PSD profile (same normalization fairness)
# ============================================================
def get_dataset_radial_profile(dataloader, dim: int, device="cuda", bin_count=None, max_batches=None):
    """
    Computes 1D radial PSD profile of the dataset.
    Enforces mean=0, std=1 in spatial domain per sample for fair spectral comparison.
    """
    print("Computing dataset PSD (mean=0, std=1 per sample)...", flush=True)
    k_accum = None
    p_accum = None
    n = 0

    for i, batch in enumerate(dataloader):
        if max_batches is not None and i >= max_batches:
            break

        x0 = batch[0] if isinstance(batch, (list, tuple)) else batch
        k, p = batch_mean_psd_profile(x0, dim=dim, device=device, bin_count=bin_count)

        if k_accum is None:
            k_accum = k
            p_accum = p
        else:
            # same binning => same k
            p_accum += p
        n += 1

    p_mean = p_accum / max(n, 1)
    return k_accum, p_mean

# ============================================================
# 2) Matern-correlated Gaussian: discrete FFT-grid PSD (no arbitrary scaling)
# ============================================================
def matern_shape_on_fftgrid(shape, rho: float, nu: float, device="cpu"):
    """
    Returns Matern spectral SHAPE S0(f) on the *unshifted* FFT grid (fftfreq order),
    in terms of frequency magnitude in cycles/voxel:
        S0(f) = (alpha + (2π|f|)^2)^(-(nu + d/2)),  alpha = 2*nu/rho^2
    """
    dim = len(shape)
    freq_axes = [torch.fft.fftfreq(n, d=1.0, device=device) for n in shape]  # unshifted
    grids = torch.meshgrid(*freq_axes, indexing="ij")
    k2 = torch.zeros(shape, device=device)
    for g in grids:
        k2 = k2 + g**2
    # (2π|f|)^2
    omega2 = (2.0 * math.pi) ** 2 * k2

    alpha = 2.0 * nu / (rho ** 2)
    S0 = (alpha + omega2).pow(-(nu + dim / 2.0))

    # Enforce zero-mean (DC=0) to match spatial mean subtraction
    dc_index = (0,) * dim
    S0[dc_index] = 0.0
    return S0

def matern_theoretical_power_radial(shape, rho: float, nu: float, device="cpu", bin_count=None):
    """
    Theoretical expected power spectrum in the SAME units as your measurement:
        power = |FFTN(x)|^2   (torch default FFT scaling)

    Construction:
    - Take Matern S0 on the discrete FFT grid
    - Normalize so that after spatial standardization (mean=0, std=1),
      the expected power matches the unit-variance condition.

    Resulting expected power (discrete, mean-removed):
        E|X[k]|^2  ∝  S0[k], with global factor fixed (no free A).
    """
    S0 = matern_shape_on_fftgrid(shape, rho=rho, nu=nu, device=device)

    # Global scaling to match unit variance under torch FFT convention.
    # For white noise (after mean removal + std=1), expected |FFT|^2 is ~ constant ~ N (slightly adjusted by DC removal).
    # Under the linear filter view, the normalized expected power is:
    #   P[k] = N^2 * S0[k] / sum(S0)
    N = int(np.prod(shape))
    denom = float(S0.sum().detach().cpu().item()) + 1e-12
    P_unshifted = (N ** 2) * (S0 / denom)

    # Shift to match radial averaging code
    spatial_dims = tuple(range(len(shape)))
    P_shifted = fft.fftshift(P_unshifted, dim=spatial_dims).detach().cpu().numpy()

    k_centers, radial = radial_average_psd_numpy(P_shifted, bin_count=bin_count)
    return k_centers, radial

def sample_matern_noise(shape, rho: float, nu: float, device="cuda"):
    """
    Generate Matern-correlated Gaussian noise by filtering white noise in frequency domain,
    then standardize in spatial domain to mean=0, std=1.
    """
    dim = len(shape)
    w = torch.randn(*shape, device=device)

    # Unshifted FFT
    W = fft.fftn(w, dim=tuple(range(dim)))

    # Filter amplitude sqrt(S0)
    S0 = matern_shape_on_fftgrid(shape, rho=rho, nu=nu, device=device)
    H = torch.sqrt(torch.clamp(S0, min=0.0))

    X = W * H
    x = fft.ifftn(X, dim=tuple(range(dim))).real

    # Standardize to mean=0, std=1 (your fairness requirement)
    spatial_dims = tuple(range(0, dim))
    x = standardize_spatial(x, spatial_dims)
    return x

def sample_gaussian_noise(shape, device="cuda"):
    x = torch.randn(*shape, device=device)
    spatial_dims = tuple(range(len(shape)))
    x = standardize_spatial(x, spatial_dims)
    return x

# Optional simplex: plug your generator here and then standardize_spatial(...)
def sample_simplex_noise(shape, device="cuda"):
    """
    TODO: Replace with your actual simplex noise generator.
    Keep the standardization step for fairness.
    """
    dim = len(shape)
    #simplex = AsyncSimplexNoise(shape=shape, batch_size=1, noise="simplex_fbm_gauss", device=device)
    #spatial_dims = tuple(range(0, dim))
    #x = standardize_spatial(simplex, spatial_dims)

    pass

def get_noise_radial_profile(noise_sampler_fn, shape, dim, device="cuda", n_samples=64, bin_count=None, batch_size=8):
    """
    Empirical radial PSD of demonstrated noise, enforcing mean=0,std=1 already inside sampler.
    """
    k_accum = None
    p_accum = None
    n_batches = int(math.ceil(n_samples / batch_size))

    for _ in range(n_batches):
        cur_bs = min(batch_size, n_samples)
        n_samples -= cur_bs

        # Build batch tensor [B, *spatial]
        xs = []
        for _ in range(cur_bs):
            xs.append(noise_sampler_fn())
        x = torch.stack(xs, dim=0)  # [B, *spatial]

        k, p = batch_mean_psd_profile(x, dim=dim, device=device, bin_count=bin_count)
        if k_accum is None:
            k_accum = k
            p_accum = p
        else:
            p_accum += p

    p_mean = p_accum / max(n_batches, 1)
    return k_accum, p_mean

# ============================================================
# 3) Fit rho, nu WITHOUT amplitude (since you enforce unit variance)
# ============================================================
def fit_matern_params_to_profile(k_data, p_data, shape, dim, bin_count=None):
    """
    Fit (rho, nu) by minimizing log-MSE between dataset radial PSD and theoretical Matern power radial PSD.
    No amplitude parameter.
    """
    eps = 1e-12
    log_p_data = np.log(p_data + eps)

    def objective(theta):
        log_rho, log_nu = theta
        rho = float(np.exp(log_rho))
        nu = float(np.exp(log_nu))

        k_th, p_th = matern_theoretical_power_radial(shape, rho=rho, nu=nu, device="cpu", bin_count=bin_count)

        # Same binning => k_th should match k_data (numerically)
        # Still, align by interpolation to be safe.
        p_interp = np.interp(k_data, k_th, p_th)
        log_p_th = np.log(p_interp + eps)
        return float(np.mean((log_p_data - log_p_th) ** 2))

    # Bounds (log-space)
    b_rho = (math.log(0.1), math.log(200.0))
    b_nu = (math.log(0.05), math.log(10.0))

    x0 = np.array([math.log(10.0), math.log(0.5)], dtype=np.float64)
    res = minimize(objective, x0=x0, bounds=[b_rho, b_nu], method="L-BFGS-B")

    rho_hat = float(np.exp(res.x[0]))
    nu_hat = float(np.exp(res.x[1]))
    return rho_hat, nu_hat, res

# ============================================================
# Main
# ============================================================
if __name__ == "__main__":
    # --- CONFIG ---
    DATASET_TYPE = "Teeth"  # or "Leather"
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    if DATASET_TYPE == "Teeth":
        dataset = ToothNPYDataset(
            "./data/teeth_volume", "./data/teeth_mask",
            shape=(64, 64, 32), split="train", healthy=True
        )
        DIM = 3
        SHAPE = (64, 64, 32)
    else:
        dataset = MVTecADDataset(root_dir="./data/leather_dataset/leather", shape=(256, 256), split="train")
        DIM = 2
        SHAPE = (256, 256)

    loader = torch.utils.data.DataLoader(dataset, batch_size=16, shuffle=True, num_workers=4)

    # Control radial binning resolution (keep consistent across dataset + noises + theory)
    BIN_COUNT = 64

    # 1) Dataset PSD (mean=0,std=1 per sample)
    k_data, p_data = get_dataset_radial_profile(loader, dim=DIM, device=DEVICE, bin_count=BIN_COUNT, max_batches=None)

    # Skip DC bin (very close to 0); keep all others
    mask = k_data > 0
    k_fit = k_data[mask]
    p_fit = p_data[mask]

    # 2) Fit Matern params (rho, nu) WITHOUT amplitude
    rho_hat, nu_hat, res = fit_matern_params_to_profile(
        k_fit, p_fit, shape=SHAPE, dim=DIM, bin_count=BIN_COUNT
    )

    print("\n" + "=" * 50)
    print(f"FITTED MATERN (unit-variance, no amplitude)")
    print(f"Dataset: {DATASET_TYPE}  | dim={DIM} | shape={SHAPE}")
    print(f"rho = {rho_hat:.6f}")
    print(f"nu  = {nu_hat:.6f}")
    print(f"final objective = {res.fun:.6e} | success={res.success}")
    print("=" * 50 + "\n")

    # 3) Theoretical Matern power radial (discrete grid, correct units)
    k_th, p_th = matern_theoretical_power_radial(SHAPE, rho=rho_hat, nu=nu_hat, device="cpu", bin_count=BIN_COUNT)

    # 4) Empirical noise PSDs (all mean=0, std=1 in spatial domain)
    k_g, p_g = get_noise_radial_profile(
        noise_sampler_fn=lambda: sample_gaussian_noise(SHAPE, device=DEVICE),
        shape=SHAPE, dim=DIM, device=DEVICE, n_samples=64, bin_count=BIN_COUNT, batch_size=8
    )
    k_m, p_m = get_noise_radial_profile(
        noise_sampler_fn=lambda: sample_matern_noise(SHAPE, rho=rho_hat, nu=nu_hat, device=DEVICE),
        shape=SHAPE, dim=DIM, device=DEVICE, n_samples=64, bin_count=BIN_COUNT, batch_size=8
    )

    # 5) Plot
    plt.figure(figsize=(10, 6))
    plt.loglog(k_data[mask], p_data[mask], "k-", linewidth=2, alpha=0.6, label="Dataset PSD (standardized)")
    plt.loglog(k_th[mask], p_th[mask], "r--", linewidth=2, label=f"Theory Matern (rho={rho_hat:.2f}, nu={nu_hat:.2f})")
    plt.loglog(k_g[mask], p_g[mask], "-", linewidth=2, label="Gaussian noise PSD (std=1)")
    plt.loglog(k_m[mask], p_m[mask], "-", linewidth=2, label="Matern noise PSD (std=1)")

    plt.title(f"PSD Comparison in True FFT Frequency Units ({DATASET_TYPE})")
    plt.xlabel("Radial frequency |f| (cycles/voxel)")
    plt.ylabel("Power = |FFT(x)|^2")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend()

    out = f"./psd_compare_{DATASET_TYPE}.png"
    plt.savefig(out, dpi=200, bbox_inches="tight")
    print(f"Plot saved to {out}")
