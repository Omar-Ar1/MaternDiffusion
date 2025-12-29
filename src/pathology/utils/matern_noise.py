# --------------------------------------------
# Matern Kernel
#---------------------------------------------
import torch
import torch.nn as nn
import math
import torch.nn.functional as F
import numpy as np
from scipy.special import kv, gamma
import torch.fft


class MaternNoise(nn.Module):
    """
    Fourier-based generator for 2D or 3D Matérn-correlated Gaussian noise.
    
    Uses Spectral Representation Method (FFT) for O(N log N) performance, 
    making it orders of magnitude faster than spatial convolution for large kernels.
    """

    def __init__(
        self,
        shape: tuple,
        length_scale: float,
        smoothness: float,
        device: str = "cuda",
    ):
        """
        Args:
            shape (tuple): (H, W) for 2D or (D, H, W) for 3D.
            length_scale (float): The length scale parameter (rho).
            smoothness (float): The smoothness parameter (nu).
            device (str): Device for sampling.
        """
        super().__init__()
        self.shape = shape
        self.dim = len(shape)
        self.length_scale = length_scale
        self.smoothness = smoothness
        
        if self.dim not in [2, 3]:
            raise ValueError(f"Shape must be 2D or 3D, got {self.dim}D: {shape}")

        # Precompute the Amplitude Spectrum (sqrt of Power Spectral Density)
        # We register it as a buffer so it saves/loads with the model and moves to device automatically.
        psd_root = self._build_amplitude_spectrum()
        self.register_buffer("amplitude_spectrum", psd_root.to(device))

    def _build_amplitude_spectrum(self):
        """
        Constructs the Amplitude Spectrum A(k) such that:
        Noise_fft = White_fft * A(k)
        """
        # 1. Generate Frequency Coordinates
        # We use rfftfreq for the last dimension to match PyTorch's rfftn/irfftn format
        coords = []
        for i, s in enumerate(self.shape):
            if i == self.dim - 1:
                # Last dim gets rfftfreq (0 to 0.5)
                freq = torch.fft.rfftfreq(s)
            else:
                # Other dims get fftfreq (0 to 0.5 then -0.5 to 0)
                freq = torch.fft.fftfreq(s)
            coords.append(freq)
            
        # 2. Create Grid (k_x, k_y, k_z)
        # We use 'ij' indexing to match spatial dimensions
        freq_grids = torch.meshgrid(*coords, indexing='ij')
        
        # 3. Compute Squared Magnitude of Wave Vector |k|^2
        # k2 = k_x^2 + k_y^2 + ...
        k2 = sum(grid**2 for grid in freq_grids)
        
        # 4. Compute Matern Power Spectral Density (PSD)
        # S(k) ~ (2v/l^2 + 4pi^2|k|^2)^-(v + d/2)
        
        nu = self.smoothness
        rho = self.length_scale
        d = self.dim
        
        # The constant term controlling the "knee" of the spectrum
        # alpha = 2*nu / rho^2
        alpha = 2 * nu / (rho ** 2)
        
        # The frequency term
        # The factor 4*pi^2 is because standard fftfreq is in cycles/unit
        spectral_term = 4 * (math.pi**2) * k2
        
        # PSD
        psd = torch.pow(alpha + spectral_term, -(nu + d / 2.0))
        
        # We need Amplitude (sqrt of PSD) to scale the white noise variance
        amplitude = torch.sqrt(psd)
        
        # Normalize amplitude so the total energy is roughly 1 (optional, but helps stability)
        amplitude /= torch.sqrt((amplitude**2).sum())
        
        return amplitude.float()

    @torch.no_grad()
    def sample(self, batch_size: int = 1, seed: int = None, scale_factor: float = 0.2):
        """
        Generate a batch of Matérn noise using FFT.
        
        Returns:
            torch.Tensor: Shape (batch_size, *shape)
        """
        if seed is not None:
            torch.manual_seed(seed)
            
        # 1. Generate White Noise in Spatial Domain
        # We generate spatial white noise and FFT it. This ensures the 
        # complex symmetry is perfectly preserved for the inverse transform.
        # Shape: (Batch, *SpatialDims) -> No channel dim needed for FFT
        white_shape = (batch_size, ) + self.shape
        white = torch.randn(white_shape, device=self.amplitude_spectrum.device)
        
        # 2. Forward FFT (Real -> Complex)
        # rfftn is more efficient for real-valued inputs
        white_freq = torch.fft.rfftn(white, dim=tuple(range(1, 1 + self.dim)))
        
        # 3. Apply Spectral Filter
        # Multiply by precomputed Matern Amplitude
        # (Broadcasting handles the batch dimension automatically)
        colored_freq = white_freq * self.amplitude_spectrum
        
        # 4. Inverse FFT (Complex -> Real)
        noise = torch.fft.irfftn(colored_freq, s=self.shape, dim=tuple(range(1, 1 + self.dim)))
        
        # 5. Per-Sample Normalization
        # Calculate mean/std over spatial dims (1, 2, ...) preserving batch (0)
        spatial_dims = list(range(1, 1 + self.dim))
        
        mean = noise.mean(dim=spatial_dims, keepdim=True)
        std = noise.std(dim=spatial_dims, keepdim=True)
        
        noise = (noise - mean) / (std + 1e-8)
        
        return noise * scale_factor

class ConvMaternNoise(nn.Module):
    """
    Efficient generator for 2D or 3D Matérn-correlated Gaussian noise.
    Supports batch generation.
    """

    def __init__(
        self,
        shape: tuple,
        length_scale: float,
        smoothness: float,
        device: str = "cuda",
    ):
        """
        Args:
            shape (tuple): (H, W) for 2D or (D, H, W) for 3D.
            length_scale (float): The length scale parameter (rho).
            smoothness (float): The smoothness parameter (nu).
            device (str): Device for sampling.
        """
        super().__init__()
        self.shape = shape
        self.dim = len(shape)
        self.device = device
        self.length_scale = length_scale
        self.smoothness = smoothness

        if self.dim not in [2, 3]:
            raise ValueError(f"Shape must be 2D or 3D, got {self.dim}D: {shape}")

        # Build kernel on CPU using Scipy, then move to GPU
        self.register_buffer("kernel", self._build_kernel())

        # Reshape for convolution: (out_channels, in_channels, *spatial_dims)
        view_shape = (1, 1) + self.shape
        self.kernel = self.kernel.view(view_shape)

    def _build_kernel(self):
        # 1. Dynamic coordinate generation
        coords = [np.arange(-s // 2, s - s // 2) for s in self.shape]
        grids = np.meshgrid(*coords, indexing='ij')
        
        # 2. Euclidean distance
        dist_sq = sum(g**2 for g in grids)
        r = np.sqrt(dist_sq)
        r[r == 0] = 1e-8
        
        # 3. Matern Formula
        sqrt_2nu = np.sqrt(2 * self.smoothness)
        scaled_r = sqrt_2nu * r / self.length_scale
        con = (2 ** (1.0 - self.smoothness)) / gamma(self.smoothness)
        
        mat_kernel = con * (scaled_r ** self.smoothness) * kv(self.smoothness, scaled_r)
        
        # Fix center and normalize
        center_idx = tuple(s // 2 for s in self.shape)
        mat_kernel[center_idx] = 1.0
        mat_kernel /= mat_kernel.sum()
        
        return torch.from_numpy(mat_kernel).float()

    @torch.no_grad()
    def sample(self, batch_size: int = 1, seed: int = None):
        """
        Generate a batch of Matérn noise.
        
        Returns:
            torch.Tensor: Shape (batch_size, *shape)
        """
        if seed is not None:
            torch.manual_seed(seed)
            
        # 1. Generate White Noise Batch
        # Shape: (Batch, Channel=1, *SpatialDims)
        white_shape = (batch_size, 1) + self.shape
        device = self.kernel.device
        white = torch.randn(white_shape, device=device)
        
        # 2. Convolve
        if self.dim == 2:
            noise = F.conv2d(white, self.kernel, padding="same")
        else:
            noise = F.conv3d(white, self.kernel, padding="same")
            
        # 3. Per-Sample Normalization
        # We must calculate mean/std over the spatial dimensions ONLY, keeping Batch dim.
        # Spatial dims are 2, 3 (for 2D) or 2, 3, 4 (for 3D)
        spatial_dims = list(range(2, 2 + self.dim))
        
        mean = noise.mean(dim=spatial_dims, keepdim=True)
        std = noise.std(dim=spatial_dims, keepdim=True)
        
        noise = (noise - mean) / (std + 1e-8)
        
        # Remove the channel dimension (dim 1) to return (Batch, *Shape)
        return noise.squeeze(1)

class MaternNoise3D_Bis:
    """
    Efficient generator for 3D Matérn-correlated Gaussian noise.

    The Matérn kernel is computed *once* for given parameters and reused.
    """

    def __init__(
        self,
        shape: tuple,
        length_scale: float,
        smoothness: float,
        device: str = "cuda",
    ):
        """
        Args:
            shape (tuple): Noise volume shape (D, H, W).
            length_scale (float): Matérn length scale parameter (rho).
            smoothness (float): Matérn smoothness parameter (nu).
            device (str): Device for kernel + sampling.
        """
        self.shape = shape
        self.device = device
        self.length_scale = length_scale
        self.smoothness = smoothness

        # Precompute kernel
        self.kernel = self._build_kernel().to(device)

        # Reshape kernel for conv3d: (out_channels=1, in_channels=1, D, H, W)
        self.kernel = self.kernel.unsqueeze(0).unsqueeze(0)

    def _build_kernel(self):
        """
        Builds the static Matérn kernel once.
        """

        D, H, W = self.shape
        kernel = matern_kernel_3d(
            (D, H, W),
            self.length_scale,
            self.smoothness,
            device=self.device
        )

        # normalize kernel so convolution behaves as expected
        kernel = kernel / kernel.sum()

        return kernel

    @torch.no_grad()
    def sample(self, seed: int = None):
        """
        Generate one Matérn-correlated Gaussian noise sample.

        Args:
            seed (int): Optional RNG seed.

        Returns:
            torch.Tensor of shape (D, H, W)
        """

        if seed is not None:
            torch.manual_seed(seed)

        D, H, W = self.shape

        # white noise
        white = torch.randn(1, 1, D, H, W, device=self.device)

        # correlated noise via conv3d
        noise = F.conv3d(white, self.kernel, padding="same")

        noise = noise.squeeze(0).squeeze(0)
        noise = (noise - noise.mean()) / (noise.std() + 1e-8)

        return noise

def matern_kernel_3d(size: tuple, length_scale: float, smoothness: float = 1.5, device: str = "cuda"):
    """
    Calculates a 3D Matérn kernel.

    Args:
        size (tuple): Dimensions of the kernel (D, H, W).
        length_scale (float): The length scale parameter (ρ).
        smoothness (float): The smoothness parameter (ν).
        device (str): The device to create tensors on (e.g., 'cuda' or 'cpu').

    Returns:
        torch.Tensor: A centered 3D Matérn kernel of shape `size`.
    """
    D, H, W = size

    # 1. Create 1D coordinate tensors
    d_coords = torch.arange(-D // 2, D - D // 2, dtype=torch.float32, device=device)
    h_coords = torch.arange(-H // 2, H - H // 2, dtype=torch.float32, device=device)
    w_coords = torch.arange(-W // 2, W - W // 2, dtype=torch.float32, device=device)

    # 2. Create 3D grid
    D_grid, H_grid, W_grid = torch.meshgrid(d_coords, h_coords, w_coords, indexing='ij')

    # 3. Calculate Euclidean distance r from the center
    r = torch.sqrt(D_grid**2 + H_grid**2 + W_grid**2)

    # Initialize kernel with zeros
    kernel = torch.zeros_like(r)

    # Handle the special case where r is zero (at the center)
    # The Matérn kernel is defined as 1 for r=0
    kernel[r == 0] = 1.0

    # For r > 0, compute the Matérn kernel using the formula
    # K(r) = (2^(1-ν) / Γ(ν)) * ((√2ν * r / ρ)^ν) * K_ν(√2ν * r / ρ)
    non_zero_r_mask = (r > 0)
    r_non_zero = r[non_zero_r_mask]

    if r_non_zero.numel() > 0:
        # r_scaled = r / ρ
        r_scaled = r_non_zero / length_scale

        # term1 = (√2ν * r / ρ)
        term1_exponent = math.sqrt(2 * smoothness) * r_scaled

        # K_ν(√2ν * r / ρ) -- Modified Bessel function of the second kind
        bessel_term = torch.special.modified_bessel_k1(term1_exponent)

        # ((√2ν * r / ρ)^ν)
        power_term = torch.pow(term1_exponent, smoothness)

        # (2^(1-ν) / Γ(ν))
        gamma_term = torch.exp(torch.special.gammaln(torch.tensor(smoothness)))
        constant_factor = (2**(1 - smoothness)) / gamma_term

        kernel[non_zero_r_mask] = constant_factor * power_term * bessel_term

    # Normalize the kernel so its sum is 1
    kernel /= kernel.sum()

    return kernel