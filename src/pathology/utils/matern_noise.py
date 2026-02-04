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

    def _build_amplitude_spectrum(self, rho=None, smoothness=None):
        """Constructs the Amplitude Spectrum A(k) supporting anisotropy and batch-wise params."""
        rho = rho if rho is not None else self.rho
        nu = smoothness if smoothness is not None else self.smoothness
        
        # 1. Generate Frequency Coordinates
        coords = []
        for i, s in enumerate(self.shape):
            if i == self.dim - 1:
                freq = torch.fft.rfftfreq(s)
            else:
                freq = torch.fft.fftfreq(s)
            coords.append(freq)
            
        # 2. Create Grid (k_x, k_y, k_z)
        freq_grids = torch.meshgrid(*coords, indexing='ij')
        
        # 3. Determine Target Device
        # Prefer the device of the input tensors if available
        device = "cpu"
        if torch.is_tensor(nu): device = nu.device
        elif isinstance(rho, list) and torch.is_tensor(rho[0]): device = rho[0].device
        elif hasattr(self, "amplitude_spectrum"): device = self.amplitude_spectrum.device
        
        # 4. Compute Anisotropic Spectral Term
        spectral_term = 0.0
        for i, (grid, r) in enumerate(zip(freq_grids, rho)):
            g = grid.to(device)
            if torch.is_tensor(r):
                # Reshape (batch,) -> (batch, 1, 1, ...) for broadcasting over spatial grid
                r = r.view(-1, *([1] * self.dim))
            spectral_term += (2 * math.pi * r * g)**2
            
        # 5. Compute Matern Power Spectral Density (PSD)
        d = self.dim
        if torch.is_tensor(nu):
            nu = nu.view(-1, *([1] * self.dim))
            
        psd = torch.pow(1.0 + spectral_term, -(nu + d / 2.0))
        
        # 6. Compute Amplitude (sqrt of PSD)
        amplitude = torch.sqrt(psd)
        
        # 7. Energy Normalization (Per-Sample if batch exists)
        # If batch exists, amplitude has shape (B, S1, S2, ...)
        # Otherwise it has shape (S1, S2, ...)
        sum_dims = list(range(1, amplitude.ndim)) if amplitude.ndim > self.dim else list(range(amplitude.ndim))
        energy = torch.sqrt((amplitude**2).sum(dim=sum_dims, keepdim=True))
        amplitude /= (energy + 1e-8)
        
        return amplitude.float()

    @torch.no_grad()
    def sample(self, batch_size: int = 1, seed: int = None, scale_factor: float = 1.0, 
               length_scale: Union[float, list, tuple] = None, smoothness: float = None):
        """
        Generate a batch of Matérn noise using FFT.
        
        Args:
            length_scale: Dynamic override for rho.
            smoothness: Dynamic override for nu.
        """
        if seed is not None:
            torch.manual_seed(seed)
            
        # 0. Handle Dynamic Amplitude Spectrum
        if length_scale is not None or smoothness is not None:
            # Convert length_scale to list if provided
            if length_scale is not None:
                if isinstance(length_scale, (list, tuple)):
                    rho = list(length_scale) if len(length_scale) == self.dim else [length_scale[0]] * self.dim
                else:
                    rho = [length_scale] * self.dim
            else:
                rho = self.rho
            
            amp_spec = self._build_amplitude_spectrum(rho=rho, smoothness=smoothness).to(self.amplitude_spectrum.device)
        else:
            amp_spec = self.amplitude_spectrum

        # 1. Generate White Noise in Spatial Domain
        white_shape = (batch_size, ) + self.shape
        white = torch.randn(white_shape, device=amp_spec.device)
        
        # 2. Forward FFT
        white_freq = torch.fft.rfftn(white, dim=tuple(range(1, 1 + self.dim)))
        
        # 3. Apply Spectral Filter
        colored_freq = white_freq * amp_spec
        
        # 4. Inverse FFT
        noise = torch.fft.irfftn(colored_freq, s=self.shape, dim=tuple(range(1, 1 + self.dim)))
        
        # 5. Per-Sample Normalization
        spatial_dims = list(range(1, 1 + self.dim))
        mean = noise.mean(dim=spatial_dims, keepdim=True)
        std = noise.std(dim=spatial_dims, keepdim=True)
        noise = (noise - mean) / (std + 1e-8)
        
        return noise * scale_factor