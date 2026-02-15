# --------------------------------------------
# Matern Kernel
#---------------------------------------------
import torch
import torch.nn as nn
import math
import torch.nn.functional as F
import numpy as np
from scipy.special import kv
from scipy.special import gamma as scipy_gamma
import torch.fft
from typing import Union
import torch.fft as fft

class MaternNoise(nn.Module):
    """
    Fourier-based generator for 2D or 3D Matérn-correlated Gaussian noise.
    
    Includes two spectral formulations:
      1. EXACT: Uses the theoretical Matérn spectral density with Gamma constants.
      2. SIMPLIFIED: Uses the shape (1 + ||k||^2)^(-exp) without constants.
      
    Both are normalized to produce unit variance (sigma=1.0) by default.
    """

    def __init__(
        self,
        shape: tuple,
        length_scale: Union[float, list, tuple],
        smoothness: float,
        device: str = "cuda",
        sigma: float = 1.0,
        use_exact_formula: bool = True,
    ):
        super().__init__()
        self.shape = shape
        self.dim = len(shape)
        self.smoothness = smoothness
        self.sigma = sigma
        self.use_exact_formula = use_exact_formula
        
        # Handle Anisotropy
        if isinstance(length_scale, (list, tuple)):
            if len(length_scale) == 1:
                self.rho = [length_scale[0]] * self.dim
            elif len(length_scale) == self.dim:
                self.rho = list(length_scale)
            else:
                raise ValueError(f"length_scale must be length 1 or {self.dim}")
        else:
            self.rho = [length_scale] * self.dim

        # Precompute the Amplitude Spectrum
        # We build it immediately on the correct device
        amp_spec = self._build_amplitude_spectrum(device=device)
        self.register_buffer("amplitude_spectrum", amp_spec.to(device))


        formula_name = "EXACT Matérn" if use_exact_formula else "Simplified"
        print(f"[MaternNoise] Initialized {self.dim}D ({formula_name})")
        print(f"  Rho: {self.rho}, Nu: {self.smoothness}, Sigma: {self.sigma}")

    def _compute_normalization_constant(self, nu, rho_eff, d):
        """
        Computes C(ν,d,ρ) for the Exact Matérn formula.
        """
        # Convert to floats for scipy
        if torch.is_tensor(nu): nu = nu.item()
        if torch.is_tensor(rho_eff): rho_eff = rho_eff.item()
        
        numer = scipy_gamma(nu + d / 2.0)
        denom = scipy_gamma(nu) * (4 * np.pi)**(d / 2.0) * (rho_eff**d)
        return float(numer / denom)

    def _build_amplitude_spectrum(self, rho=None, smoothness=None, device="cpu"):
        """
        Constructs the Amplitude Spectrum A(k).
        """
        rho = rho if rho is not None else self.rho
        nu = smoothness if smoothness is not None else self.smoothness
        d = self.dim

        # ---------------------------------------------------------------------
        # 1. Generate Frequency Grids (Unshifted)
        # ---------------------------------------------------------------------
        # We must match torch.fft.rfftn output exactly:
        # - Last dim: rfftfreq (0 -> 0.5)
        # - Other dims: fftfreq (0 -> 0.5 -> -0.5)
        coords = []
        for i, s in enumerate(self.shape):
            if i == self.dim - 1:
                freq = fft.rfftfreq(s, device=device)
            else:
                freq = fft.fftfreq(s, device=device)
            coords.append(freq)
            
        freq_grids = torch.meshgrid(*coords, indexing='ij')

        # ---------------------------------------------------------------------
        # 2. Compute Weighted ||k||^2
        # ---------------------------------------------------------------------
        # We calculate (2 * pi * rho * k)^2 for each dimension
        weighted_k2 = 0.0
        rho_tensor = torch.tensor(rho, device=device)
        
        # Calculate effective isotropic rho for the Exact constant calculation
        rho_eff = rho_tensor.prod()**(1.0/d)

        for i, grid in enumerate(freq_grids):
            # For exact formula, the 2pi factor is inside the square in standard definitions
            # or handled by the constant. Let's use the standard definition:
            # S(f) ~ (alpha^2 + 4pi^2 f^2)^(-nu - d/2)
            # Here we use the form that matches the screenshot roughly:
            # base = ( 2nu/rho^2 + 4pi^2 k^2 )
            
            k_sq_component = (grid ** 2)
            
            # If using "Exact" as per screenshot (Definition section):
            # The definition uses unscaled distance 'd'. The Fourier transform 
            # introduces 2*pi factors.
            # Let's stick to a robust frequency definition:
            weighted_k2 += (2 * np.pi * grid) ** 2

        # ---------------------------------------------------------------------
        # 3. Compute PSD (Spectral Density)
        # ---------------------------------------------------------------------
        if self.use_exact_formula:
            # --- EXACT FORMULA FROM SCREENSHOT ---
            # S(f) = sigma^2 * C * (2nu/rho^2 + 4pi^2 f^2)^-(nu + d/2)
            
            C = self._compute_normalization_constant(nu, rho_eff, d)
            
            # The offset term 2nu/rho^2
            # For anisotropic, we approximate using the geometric mean rho
            offset = 2.0 * nu / (rho_eff ** 2)
            
            # Calculate PSD
            # Note: We do NOT multiply by sigma^2 here yet, we do that at the end
            base = offset + weighted_k2
            exponent = -(nu + d / 2.0)
            psd = C * torch.pow(base, exponent)
            
        else:
            # --- SIMPLIFIED FORMULA ---
            # S(f) = (1 + (2*pi*rho*f)^2)^-(nu + d/2)
            # This is the "standard" Matern filter often used in procedural generation
            
            # Recalculate k2 specifically weighted by rho per dimension for this form
            k2_simplified = 0.0
            for i, (r, grid) in enumerate(zip(rho, freq_grids)):
                 k2_simplified += (2 * np.pi * r * grid) ** 2
            
            psd = torch.pow(1.0 + k2_simplified, -(nu + d / 2.0))

        # ---------------------------------------------------------------------
        # 4. Zero out DC Component (optional, for zero mean)
        # ---------------------------------------------------------------------
        psd[(0,) * self.dim] = 0.0

        # ---------------------------------------------------------------------
        # 5. Convert to Amplitude
        # ---------------------------------------------------------------------
        amplitude = torch.sqrt(psd)

        # ---------------------------------------------------------------------
        # 6. RMS Normalization (The Fix for Variance Explosion)
        # ---------------------------------------------------------------------
        # We want the output noise to have variance = sigma^2.
        # This means the spectral filter itself should preserve energy (gain = 1).
        # We calculate the empirical RMS of the filter and divide by it.
        
        # For RFFT, we must account for the fact that frequencies are symmetric.
        # But a simple mean of the squared amplitude tensor is a sufficient 
        # approximation for normalization if we just want unit variance output.
        
        rms = torch.sqrt(torch.mean(amplitude**2))
        amplitude = amplitude / (rms)
        
        # Apply target sigma
        amplitude = amplitude * self.sigma

        return amplitude

    @torch.no_grad()
    def sample(self, batch_size=1, seed=None, scale_factor=1, length_scale=1, smoothness=1):
        if seed is not None:
            torch.manual_seed(seed)

        # 1. Generate White Noise (Standard Normal, var=1)
        # Shape: (B, H, W, D)
        white_noise = torch.randn((batch_size,) + self.shape, 
                                device=self.amplitude_spectrum.device)

        # 2. Forward FFT (RFFT)
        # Dim: we transform all spatial dimensions (1, 2, 3...)
        spatial_dims = tuple(range(1, 1 + self.dim))
        white_freq = fft.rfftn(white_noise, dim=spatial_dims)

        # 3. Apply Spectral Filter
        # amplitude_spectrum has shape (H, W, D//2 + 1)
        # white_freq has shape       (B, H, W, D//2 + 1)
        # Broadcasting handles the batch dim automatically
        colored_freq = white_freq * self.amplitude_spectrum

        # 4. Inverse FFT
        noise = fft.irfftn(colored_freq, s=self.shape, dim=spatial_dims)
        current_mean = noise.mean(dim=(-3,-2,-1), keepdim=True)
        current_std = noise.std(dim=(-3,-2,-1), keepdim=True)

        # Standardize to exactly Mean=0, Std=1 for THIS specific sample
        #noise = (noise - current_mean) / (current_std + 1e-8)
        return noise

    def compare_formulas(self):
        """
        Returns the raw PSDs of both formulas (WITHOUT the final RMS normalization)
        to compare their theoretical shapes.
        """
        device = self.amplitude_spectrum.device
        
        # Helper to get RAW psd (un-normalized)
        def get_raw_psd(exact):
            original = self.use_exact_formula
            self.use_exact_formula = exact
            # Temporarily bypass normalization in _build_amplitude_spectrum
            # by copying code or just manually calculating here.
            # For simplicity, we assume _build_amplitude_spectrum is called
            # but we reverse the normalization if possible, OR we just
            # implement the math directly here for comparison.
            
            amp = self._build_amplitude_spectrum(device=device)
            # Note: The function above currently normalizes. 
            # To compare formulas truly, we should look at the ratio of the 
            # mathematical definitions, not the normalized results (which are identical).
            
            # Let's reconstruct the RAW values locally:
            rho = self.rho
            nu = self.smoothness
            d = self.dim
            coords = []
            for i, s in enumerate(self.shape):
                if i == self.dim - 1: freq = fft.rfftfreq(s, device=device)
                else: freq = fft.fftfreq(s, device=device)
                coords.append(freq)
            freq_grids = torch.meshgrid(*coords, indexing='ij')
            
            weighted_k2 = 0.0
            rho_eff = np.prod(rho)**(1.0/d)
            for grid in freq_grids: weighted_k2 += (2 * np.pi * grid)**2
            
            if exact:
                C = self._compute_normalization_constant(nu, rho_eff, d)
                offset = 2.0 * nu / (rho_eff**2)
                raw_psd = C * torch.pow(offset + weighted_k2, -(nu + d/2.0))
            else:
                k2_simp = 0.0
                for r, g in zip(rho, freq_grids): k2_simp += (2*np.pi*r*g)**2
                raw_psd = torch.pow(1.0 + k2_simp, -(nu + d/2.0))
                
            self.use_exact_formula = original
            return raw_psd

        psd_exact = get_raw_psd(True)
        psd_simple = get_raw_psd(False)
        
        ratio = psd_exact / (psd_simple + 1e-12)
        
        return {
            "psd_exact": psd_exact,
            "psd_simple": psd_simple,
            "ratio": ratio,
            "ratio_mean": ratio.mean().item()
        }



class MaternNoiseBis(nn.Module):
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