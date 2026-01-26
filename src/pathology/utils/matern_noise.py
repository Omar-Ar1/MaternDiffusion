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
from typing import Union


class MaternNoise(nn.Module):
    """
    Fourier-based generator for 2D or 3D Matérn-correlated Gaussian noise.
    Supports Isotropic or Anisotropic length scales.
    """

    def __init__(
        self,
        shape: tuple,
        length_scale: Union[float, list, tuple],
        smoothness: float,
        device: str = "cuda",
    ):
        super().__init__()
        self.shape = shape
        self.dim = len(shape)
        self.smoothness = smoothness
        
        # Handle Anisotropy: Convert length_scale to a tensor matching dimensions
        if isinstance(length_scale, (list, tuple)):
            if len(length_scale) == 1:
                self.rho = [length_scale[0]] * self.dim
            elif len(length_scale) == self.dim:
                self.rho = list(length_scale)
            else:
                raise ValueError(f"length_scale list must have length 1 or {self.dim}, got {len(length_scale)}")
        else:
            self.rho = [length_scale] * self.dim
            
        print(f"[MaternNoise] Initialized {self.dim}D with length_scales: {self.rho}")

        # Precompute the Amplitude Spectrum
        psd_root = self._build_amplitude_spectrum()
        self.register_buffer("amplitude_spectrum", psd_root.to(device))

    def _build_amplitude_spectrum(self):
        """Constructs the Amplitude Spectrum A(k) supporting anisotropy."""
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
        
        # 3. Compute Anisotropic Spectral Term
        # Anisotropic spectral term: 4 * pi^2 * sum( (rho_i * k_i)^2 )
        # This effectively stretches the kernel in spatial space by rho_i
        spectral_term = 0.0
        for i, (grid, r) in enumerate(zip(freq_grids, self.rho)):
            spectral_term += (2 * math.pi * r * grid)**2
            
        # 4. Compute Matern Power Spectral Density (PSD)
        # PSD formula: S(k) \propto (1 + (2*pi*rho*k)^2)^-(nu + d/2)
        nu = self.smoothness
        d = self.dim
        
        # Note: In the revised anisotropic form, alpha term is handled by coordinate scaling
        psd = torch.pow(1.0 + spectral_term, -(nu + d / 2.0))
        
        # We need Amplitude (sqrt of PSD) to scale the white noise variance
        amplitude = torch.sqrt(psd)
        
        # Energy Normalization
        amplitude /= torch.sqrt((amplitude**2).sum())
        
        return amplitude.float()

    @torch.no_grad()
    def sample(self, batch_size: int = 1, seed: int = None, scale_factor: float = 1.0):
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
        white_shape = (batch_size, ) + tuple(self.shape)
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