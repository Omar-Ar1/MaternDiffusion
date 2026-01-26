
from typing import Tuple, Optional, List
import torch
import torch.nn.functional as F
import numpy as np
from monai.config.type_definitions import KeysCollection, NdarrayOrTensor
from monai.transforms import RandomizableTransform

class RandGabor3D(RandomizableTransform):
    """
    GPU-native random 3D Gabor filtering for dict data.
    Applies to image keys only; label/mask keys are left untouched.
    Supports (D,H,W), (C,D,H,W), (B,C,D,H,W).
    """
    def __init__(
        self,
        keys: List = ["image"],
        allow_missing_keys: bool = False,
        prob: float = 0.3,
        sigma_range: Tuple[float, float] = (1.5, 3.5),
        lambda_range: Tuple[float, float] = (3.0, 8.0),
        theta_range: Tuple[float, float] = (0.0, np.pi),   # azimuth
        phi_range:   Tuple[float, float] = (0.0, np.pi),   # elevation
        gamma_range: Tuple[float, float] = (0.8, 1.2),     # aspect ratio (y,z)
        psi_range:   Tuple[float, float] = (0.0, 2*np.pi), # phase
        kernel_size: int = 15,
        normalize: Optional[str] = "l1",                   # {"l1","l2",None}
    ):

        super().__init__(prob=prob)
        if kernel_size % 2 == 0:
            raise ValueError("kernel_size must be odd.")
        self.keys   = keys
        self.sigma_range  = sigma_range
        self.lambda_range = lambda_range
        self.theta_range  = theta_range
        self.phi_range    = phi_range
        self.gamma_range  = gamma_range
        self.psi_range    = psi_range
        self.kernel_size  = kernel_size
        self.normalize    = normalize

        # storage for per-call sampled params
        self._p = None

    def randomize(self) -> None:
        self._do_transform = self.R.random() < self.prob
        if self._do_transform:
            self._p = dict(
                sigma = self.R.uniform(*self.sigma_range),
                lambd = self.R.uniform(*self.lambda_range),
                theta = self.R.uniform(*self.theta_range),
                phi   = self.R.uniform(*self.phi_range),
                gamma = self.R.uniform(*self.gamma_range),
                psi   = self.R.uniform(*self.psi_range),
            )

    @staticmethod
    def _meshgrid_3d(k: int, device, dtype):
        ax = torch.arange(-(k // 2), (k // 2) + 1, device=device, dtype=dtype)
        x, y, z = torch.meshgrid(ax, ax, ax, indexing="ij")
        return x, y, z

    def _gabor_kernel_torch(self, device, dtype):
        k = self.kernel_size
        x, y, z = self._meshgrid_3d(k, device, torch.float32)  # compute in fp32 for stability
        p = self._p
        ct, st = torch.cos(torch.tensor(p["theta"], device=device)), torch.sin(torch.tensor(p["theta"], device=device))
        cp, sp = torch.cos(torch.tensor(p["phi"],   device=device)), torch.sin(torch.tensor(p["phi"],   device=device))
        gamma  = torch.tensor(p["gamma"], device=device)
        sigma2 = torch.tensor(p["sigma"], device=device) ** 2
        lambd  = torch.tensor(p["lambd"], device=device)
        psi    = torch.tensor(p["psi"],   device=device)

        # z-rotation (theta)
        x1 = x * ct + y * st
        y1 = -x * st + y * ct
        z1 = z

        # elevation around x' (phi)
        y2 =  y1 * cp + z1 * sp
        z2 = -y1 * sp + z1 * cp
        x2 = x1

        gauss   = torch.exp(-(x2**2 + (gamma**2) * y2**2 + (gamma**2) * z2**2) / (2.0 * sigma2))
        carrier = torch.cos(2.0 * torch.pi * x2 / lambd + psi)
        gabor   = gauss * carrier

        # zero-mean then optional norm
        gabor = gabor - gabor.mean()
        if self.normalize == "l1":
            s = gabor.abs().sum()
            gabor = gabor / (s + 1e-12)
        elif self.normalize == "l2":
            s = torch.sqrt((gabor**2).sum())
            gabor = gabor / (s + 1e-12)

        return gabor.to(dtype=dtype)  # cast to input dtype (fp16/bf16 ok)

    def _apply_gabor(self, x: NdarrayOrTensor):
        if not isinstance(x, torch.Tensor):
            x = torch.as_tensor(x)

        # ensure float for filtering
        if not torch.is_floating_point(x):
            x = x.float()

        # put kernel on same device/dtype as input
        device, dtype = x.device, x.dtype
        k = self.kernel_size
        pad = k // 2
        ker = self._gabor_kernel_torch(device=device, dtype=dtype)  # (k,k,k)
        # weight shape for grouped conv: (C,1,k,k,k), one same kernel per channel
        def conv_nd(inp: torch.Tensor) -> torch.Tensor:
            # inp: (B,C,D,H,W)
            B, C, D, H, W = inp.shape
            w = ker.view(1, 1, k, k, k).expand(C, 1, k, k, k)  # groups=C
            # reflect-pad to mimic SciPy's 'reflect'
            inp = F.pad(inp, (pad, pad, pad, pad, pad, pad), mode="reflect")
            out = F.conv3d(inp, w, bias=None, stride=1, padding=0, groups=C)
            return out

        # unify to 5D
        orig_ndim = x.ndim
        if orig_ndim == 3:          # (D,H,W) -> (1,1,D,H,W)
            x5 = x.unsqueeze(0).unsqueeze(0)
        elif orig_ndim == 4:        # (C,D,H,W) -> (1,C,D,H,W)
            x5 = x.unsqueeze(0)
        elif orig_ndim == 5:        # (B,C,D,H,W)
            x5 = x
        else:
            raise ValueError(f"Unsupported input dim {orig_ndim}; expected 3D/4D/5D.")

        # grouped conv over channels
        y5 = conv_nd(x5)

        # restore original shape
        if orig_ndim == 3:
            y = y5.squeeze(0).squeeze(0)
        elif orig_ndim == 4:
            y = y5.squeeze(0)
        else:
            y = y5
        return y

    def __call__(self, data):
        self.randomize()
        if not self._do_transform:
            return data
        
        for key in self.keys:
            data[key] = self._apply_gabor(data[key])
        return data