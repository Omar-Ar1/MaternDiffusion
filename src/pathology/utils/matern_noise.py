# --------------------------------------------
# Matern Kernel
#---------------------------------------------
import torch
import math
import torch.nn.functional as F

def matern_kernel_3d(size: tuple, length_scale: float, smoothness: float = 1.5, device: str = "cuda") -> torch.Tensor:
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

import torch
import torch.nn.functional as F


class MaternNoise3D:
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
