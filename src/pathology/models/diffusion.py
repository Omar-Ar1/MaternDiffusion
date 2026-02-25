import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional
from torch.nn.attention import SDPBackend, sdpa_kernel
import numpy as np
import argparse

from .common import *
from ..utils import MaternNoise


# =============================================================
# Gaussian Diffusion (DDPM)
# =============================================================

class GaussianDiffusion(nn.Module):
    """Modified DDPM with efficient Simplex noise support."""
    
    def __init__(
        self, 
        model: nn.Module, 
        args:  argparse.Namespace,      
        device: str = 'cuda'                
    ):
        super().__init__()
        self.model = model
        self.timesteps = getattr(args, "diffusion_steps", 1000)
        self.beta_schedule = getattr(args, "beta_schedule", "cosine")
        self.device = device

        # Beta schedule
        if self.beta_schedule == 'cosine':
            self.betas = self._cosine_beta_schedule(self.timesteps)
        else:
            self.betas = torch.linspace(1e-4, 0.02, self.timesteps)
        
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.alphas_cumprod_prev = torch.cat([torch.tensor([1.0]), self.alphas_cumprod[:-1]])
        
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)
        self.sqrt_recip_alphas = torch.sqrt(1.0 / self.alphas)
        
        self.posterior_variance = (
            self.betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        )
        self.posterior_log_variance_clipped = torch.log(
            torch.cat([self.posterior_variance[1:2], self.posterior_variance[1:]])
        )
        
        # ============ Initialize Noise Generator (Simplex / Gaussian) ============
        self.noise_type = getattr(args, 'noise_type', 'gaussian')
        self.noise_args = getattr(args, "noise_config", {})

        if self.noise_type in ["simplex_raw", "simplex_raw_gauss", "simplex_fbm", "simplex_fbm_gauss"]:
            from ..utils import AsyncSimplexNoise
            print("[GaussianDiffusion] Initializing AsyncSimplexNoise...")
            self.noise_generator = AsyncSimplexNoise(
                noise=self.noise_type,
                shape=self.noise_args.get('shape', (64, 64, 32)),
                batch_size=self.noise_args.get('noise_batch_size', 8),
                queue_size=self.noise_args.get('queue_size', 1), #64
                octaves=self.noise_args.get('octaves', 6),
                lacunarity=self.noise_args.get('lacunarity', 2.0),
                gain=self.noise_args.get('gain', 0.5),
                base_freq=self.noise_args.get('base_freq', 1/64),
                device=device,
                seed_offset=self.noise_args.get('seed_offset', 0),
                num_workers=self.noise_args.get('num_workers', 2)
            )
        
        elif self.noise_type == 'gaussian':
            print("[GaussianDiffusion] Using standard Gaussian noise")
            self.noise_generator = None
        elif self.noise_type == 'matern':
            print("[GaussianDiffusion] Using Gaussian noise with Matern Covariance")
            self.noise_generator = MaternNoise(
                shape=tuple(self.noise_args.get('shape', (64, 64, 32))),
                smoothness=self.noise_args.get('smoothness', 1.5),
                length_scale=self.noise_args.get('length_scale', [5.0]),
                device=device,
            )
        else:
            raise ValueError(f"Unknown noise_type: {self.noise_type}")
    
    def reset_noise(self):
        # ============ Initialize Noise Generator (Simplex / Gaussian) ============
        if self.noise_type in ["simplex_raw", "simplex_raw_gauss", "simplex_fbm", "simplex_fbm_gauss"]:
            from ..utils import AsyncSimplexNoise
            print("[GaussianDiffusion] Initializing AsyncSimplexNoise...")
            self.noise_generator = AsyncSimplexNoise(
                noise=self.noise_type,
                shape=self.noise_args.get('shape', (64, 64, 32)),
                batch_size=self.noise_args.get('noise_batch_size', 8),
                queue_size=self.noise_args.get('queue_size', 1), # 64
                octaves=self.noise_args.get('octaves', 6),
                lacunarity=self.noise_args.get('lacunarity', 2.0),
                gain=self.noise_args.get('gain', 0.5),
                base_freq=self.noise_args.get('base_freq', 1/64),
                device=self.device,
                seed_offset=self.noise_args.get('seed_offset', 0),
                num_workers=self.noise_args.get('num_workers', 2)
            )
        
        elif self.noise_type == 'gaussian':
            print("[GaussianDiffusion] Using standard Gaussian noise")
            self.noise_generator = None
        elif self.noise_type == 'matern':
            print("[GaussianDiffusion] Using Gaussian noise with Matern Covariance")
            self.noise_generator = MaternNoise(
                shape=tuple(self.noise_args.get('shape', (64, 64, 32))),
                smoothness=self.noise_args.get('smoothness', 1.5),
                length_scale=self.noise_args.get('length_scale', [5.0]),
                device=self.device,
            )
        else:
            raise ValueError(f"Unknown noise_type: {self.noise_type}")  
    @staticmethod
    def _cosine_beta_schedule(timesteps, s=0.008):
        """Cosine schedule from Improved DDPM."""
        steps = timesteps + 1
        x = torch.linspace(0, timesteps, steps)
        alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        return torch.clip(betas, 0.0001, 0.9999)
    
    def _extract(self, a: torch.Tensor, t: torch.Tensor, x_shape):
        """Extract coefficients at specified timesteps."""
        a = a.to(t.device)
        out = a.gather(-1, t.long())
        while len(out.shape) < len(x_shape):
            out = out.unsqueeze(-1)
        return out
    
    def _get_noise(self, x0: torch.Tensor, **kwargs) -> torch.Tensor:
        """
        Get noise matching x0 shape.
        
        NEW: Uses efficient Simplex generator or falls back to Gaussian.
        """
        if self.noise_generator is None:
            # Standard Gaussian
            return torch.randn_like(x0)
        else:
            # Simplex noise
            if len(x0.shape) == 5:
                B, C, D, H, W = x0.shape
            else:
                B, C, H, W = x0.shape
            
            # Get noise from generator (B, D, H, W)
            noise_scale = self.noise_args.get('noise_scale', 1.0)
            
            # --- HYPER-MODEL: Stochastic Noise Sampling ---
            rho = kwargs.get('rho', None)
            nu = kwargs.get('nu', None)
            
            if "simplex" in self.noise_type:
                if self.noise_args['noise_batch_size'] != B:
                    self.noise_args['noise_batch_size'] = B
                    self.reset_noise()
                noise = self.noise_generator.sample(
                    batch_size=B,
                )
            else:
                noise = self.noise_generator.sample(
                    batch_size=B, 
                    scale_factor=noise_scale,
                    length_scale=rho,
                    smoothness=nu
                )
            
            # Add channel dimension if needed
            if C > 1:
                if len(x0.shape) == 5:
                    noise = noise.unsqueeze(1).expand(-1, C, -1, -1, -1)
                else:
                    noise = noise.unsqueeze(1).expand(-1, C, -1, -1)
            else:
                noise = noise.unsqueeze(1)
            
            return noise
    
    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: Optional[torch.Tensor] = None, **kwargs):
        """
        Forward diffusion: add noise to x0.
        
        MODIFIED: Use efficient noise generation.
        """
        if noise is None:
            noise = self._get_noise(x0, **kwargs)
        
        sqrt_alpha_bar = self._extract(self.sqrt_alphas_cumprod, t, x0.shape)
        sqrt_one_minus_alpha_bar = self._extract(self.sqrt_one_minus_alphas_cumprod, t, x0.shape)
        
        x_t = sqrt_alpha_bar * x0 + sqrt_one_minus_alpha_bar * noise
        return x_t, noise
    
    def q_sample_trajectory(self, x0: torch.Tensor, steps: int = 10, max_t: Optional[int] = None):
        """Returns forward trajectory (B, steps, C, D, H, W) up to max_t."""
        traj = []
        max_t = max_t if max_t is not None else (self.timesteps - 1)
        indices = np.linspace(0, max_t, steps, dtype=int)
        for i in indices:
            t = torch.full((x0.shape[0],), i, device=x0.device, dtype=torch.long)
            xt, _ = self.q_sample(x0, t)
            traj.append(xt.unsqueeze(1))
        return torch.cat(traj, dim=1)
    
    def predict_x0_from_eps(self, x_t, t, eps):
        """Predict x0 from epsilon prediction."""
        sqrt_alpha_bar = self._extract(self.sqrt_alphas_cumprod, t, x_t.shape)
        sqrt_one_minus_alpha_bar = self._extract(self.sqrt_one_minus_alphas_cumprod, t, x_t.shape)
        return (x_t - sqrt_one_minus_alpha_bar * eps) / sqrt_alpha_bar
    
    def p_mean_variance(self, x_t, t, tooth_id=None, clip_denoised=True, **kwargs):
        """Compute mean and variance for reverse process."""
        eps_pred = self.model(x_t, t, tooth_id, **kwargs)
        x0_pred = self.predict_x0_from_eps(x_t, t, eps_pred)
        
        if clip_denoised:
            x0_pred = x0_pred.clamp(-1.0, 1.0)
        
        sqrt_alpha_bar_prev = self._extract(
            torch.sqrt(self.alphas_cumprod_prev), t, x_t.shape
        )
        sqrt_one_minus_alpha_bar_prev = self._extract(
            torch.sqrt(1.0 - self.alphas_cumprod_prev), t, x_t.shape
        )
        
        model_mean = (
            sqrt_alpha_bar_prev * x0_pred +
            sqrt_one_minus_alpha_bar_prev * eps_pred
        )
        
        posterior_var = self._extract(self.posterior_variance, t, x_t.shape)
        
        return model_mean, posterior_var, x0_pred
    
    @torch.no_grad()
    def p_sample(self, x_t, tooth_id, t, **kwargs):
        """Single reverse diffusion step."""
        model_mean, model_var, _ = self.p_mean_variance(x_t, t, tooth_id, clip_denoised=True, **kwargs)
        
        # Use same noise type for sampling
        noise = self._get_noise(x_t, **kwargs)
        
        # No noise when t == 0
        nonzero_mask = ((t != 0).float().view(-1, *([1] * (len(x_t.shape) - 1))))
        
        return model_mean + nonzero_mask * torch.sqrt(model_var) * noise

    def get_amplitude_spectrum(self, **kwargs):
        """Returns the amplitude spectrum A(k) used for whitening."""
        if self.noise_type != 'matern':
            return None
        
        rho = kwargs.get('rho', None)
        nu = kwargs.get('nu', None)
        
        if rho is not None or nu is not None:
            # Convert length_scale to list if provided
            if rho is not None:
                if isinstance(rho, (list, tuple)):
                    rho_list = list(rho) if len(rho) == self.noise_generator.dim else [rho[0]] * self.noise_generator.dim
                else:
                    rho_list = [rho] * self.noise_generator.dim
            else:
                rho_list = self.noise_generator.rho
            
            return self.noise_generator._build_amplitude_spectrum(rho=rho_list, smoothness=nu)
        else:
            return self.noise_generator.amplitude_spectrum
     
    @torch.no_grad()
    def sample(self, shape, device, tooth_id=None, x_t=None, start_t=None, **kwargs):
        """Full sampling from noise or partial denoising."""
        if x_t is None:
            # Generate initial noise
            x_t = self._get_noise(torch.zeros(shape, device=device), **kwargs)
        
        if start_t is None:
            start_t = self.timesteps - 1
        
        for i in reversed(range(0, start_t + 1)):
            t = torch.full((shape[0],), i, device=device, dtype=torch.long)
            x_t = self.p_sample(x_t, tooth_id, t, **kwargs)
        
        return x_t.clamp(-1.0, 1.0)

    @torch.no_grad()
    def p_sample_trajectory(self, shape, device, tooth_id=None, xt=None, steps=20, **kwargs):
        """Returns reverse trajectory (B, steps, C, D, H, W)"""
        if xt is None:
            xt = self._get_noise(torch.zeros(shape, device=device), **kwargs)
        
        traj = [xt.unsqueeze(1)]
        indices = np.linspace(0, self.timesteps-1, steps, dtype=int)[::-1]
        
        # Calculate steps between indices
        for i in range(len(indices)-1):
            curr_t = indices[i]
            next_t = indices[i+1]
            # Denoise for (curr_t - next_t) steps
            for t_idx in reversed(range(next_t + 1, curr_t + 1)):
                t_tensor = torch.full((shape[0],), t_idx, device=device, dtype=torch.long)
                xt = self.p_sample(xt, tooth_id, t_tensor)
            traj.append(xt.unsqueeze(1))
            
        return torch.cat(traj, dim=1)
    
    
    @torch.no_grad()
    def ddim_sample_trajectory(self, shape, device, x_t=None, tooth_id=None, start_t=None, 
                                ddim_steps=20, eta=0.00, **kwargs):
        """Returns reverse trajectory using DDIM logic (B, steps, C, D, H, W)"""
        if start_t is None:
            start_t = self.timesteps - 1
        
        if x_t is None:
            x_t = self._get_noise(torch.zeros(shape, device=device), **kwargs)
        
        # Create timestep schedule
        c = start_t // ddim_steps
        ddim_timesteps = np.asarray(list(range(0, start_t + 1, c))) + 1
        ddim_timesteps[-1] = start_t
        
        traj = [x_t.unsqueeze(1)]

        for i in reversed(range(len(ddim_timesteps))):
            t_curr = ddim_timesteps[i]
            t_prev = ddim_timesteps[i - 1] if i > 0 else 0
            
            t_tensor = torch.full((shape[0],), t_curr, device=device, dtype=torch.long)
            
            eps = self.model(x_t, t_tensor, tooth_id)
            x0_pred = self.predict_x0_from_eps(x_t, t_tensor, eps).clamp(-1.0, 1.0)
            
            alpha_bar_curr = self.alphas_cumprod[t_curr]
            alpha_bar_prev = self.alphas_cumprod[t_prev] if t_prev > 0 else torch.tensor(1.0)

            sigma = eta * torch.sqrt(
                (1 - alpha_bar_prev) / (1 - alpha_bar_curr) *
                (1 - alpha_bar_curr / alpha_bar_prev)
            )
            
            mean_pred = (
                torch.sqrt(alpha_bar_prev) * x0_pred +
                torch.sqrt(1 - alpha_bar_prev - sigma ** 2) * eps
            )
            
            if t_prev > 0:
                noise = self._get_noise(x_t, **kwargs)
            else:
                noise = 0
            
            x_t = mean_pred + sigma * noise
            traj.append(x_t.unsqueeze(1))
        
        return torch.cat(traj, dim=1)
    
    @torch.no_grad()
    def ddim_sample(self, shape, device, x_t=None, tooth_id=None, start_t=None, 
                    ddim_steps=50, eta=0.00, score_field=False, **kwargs):
        """DDIM sampling for faster generation."""
        if start_t is None:
            start_t = self.timesteps - 1
        
        if x_t is None:
            x_t = self._get_noise(torch.zeros(shape, device=device), **kwargs)
        
        # Create timestep schedule
        c = start_t // ddim_steps
        ddim_timesteps = np.asarray(list(range(0, start_t + 1, c))) + 1
        ddim_timesteps[-1] = start_t
        scores = []

        for i in reversed(range(len(ddim_timesteps))):
            t_curr = ddim_timesteps[i]
            t_prev = ddim_timesteps[i - 1] if i > 0 else 0
            
            t_tensor = torch.full((shape[0],), t_curr, device=device, dtype=torch.long)
            
            eps = self.model(x_t, t_tensor, tooth_id)
            x0_pred = self.predict_x0_from_eps(x_t, t_tensor, eps).clamp(-1.0, 1.0)
            
            alpha_bar_curr = self.alphas_cumprod[t_curr]
            alpha_bar_prev = self.alphas_cumprod[t_prev] if t_prev > 0 else torch.tensor(1.0)

            if score_field:
                if i == 0 or i == len(ddim_timesteps) // 2:
                    scores.append(-eps / torch.sqrt(1 - alpha_bar_curr))

            sigma = eta * torch.sqrt(
                (1 - alpha_bar_prev) / (1 - alpha_bar_curr) *
                (1 - alpha_bar_curr / alpha_bar_prev)
            )
            
            mean_pred = (
                torch.sqrt(alpha_bar_prev) * x0_pred +
                torch.sqrt(1 - alpha_bar_prev - sigma ** 2) * eps
            )
            
            if t_prev > 0:
                noise = self._get_noise(x_t, **kwargs)
            else:
                noise = 0
            
            x_t = mean_pred + sigma * noise
        
        if score_field:
            return x_t.clamp(-1.0, 1.0), scores
        
        return x_t.clamp(-1.0, 1.0)
    
    def cleanup(self):
        """Clean up resources (e.g., async threads)."""
        if hasattr(self.noise_generator, 'stop'):
            self.noise_generator.stop()




# =============================================================
# 3D U-Net Denoising Network
# =============================================================
class UNet3D_Eps(nn.Module):
    """3D U-Net for epsilon prediction with tooth ID conditioning."""
    def __init__(self, in_ch=1, base=64, ch_mult=(1, 2, 4, 4), mid_attn=True, time_dim=256):
        super().__init__()
        self.time_dim = time_dim
        
        # Conditioning: time + optional tooth ID
        self.time_mlp = nn.Sequential(
            nn.Linear(time_dim, time_dim * 4),
            nn.SiLU(),
            nn.Linear(time_dim * 4, time_dim)
        )
        self.label_emb = FactorEmbConcat(d_out=time_dim)
        # Hyper-Model: Noise parameter embedding
        self.matern_emb = MaternParameterEmbedding(cond_dim=time_dim)
        
        channels = [base * m for m in ch_mult]
        
        # Encoder
        self.in_conv = nn.Conv3d(in_ch, channels[0], 3, padding=1)
        self.down1 = nn.ModuleList([ResBlock3D(channels[0], channels[0], time_dim) for _ in range(2)])
        self.down2 = nn.ModuleList([ResBlock3D(channels[0], channels[1], time_dim)] + 
                                    [ResBlock3D(channels[1], channels[1], time_dim)])
        
        self.down3 = nn.ModuleList([ResBlock3D(channels[1], channels[2], time_dim)] +  
                                    [ResBlock3D(channels[2], channels[2], time_dim)]) #, FlashAttnBlock3D(channels[2], num_heads=4)
        
        self.down4 = nn.ModuleList([ResBlock3D(channels[2], channels[3], time_dim)] +  
                                    [ResBlock3D(channels[3], channels[3], time_dim)]) #, FlashAttnBlock3D(channels[3], num_heads=4)
        self.pool = nn.AvgPool3d(2)
        
        # Bottleneck with attention
        self.mid = nn.ModuleList([
            ResBlock3D(channels[3], channels[3], time_dim),
            FlashAttnBlock3D(channels[3], num_heads=4) if mid_attn else nn.Identity(),
            ResBlock3D(channels[3], channels[3], time_dim)
        ])
        
        # Decoder
        self.up4 = nn.ModuleList([ResBlock3D(channels[3] + channels[3], channels[3], time_dim),
                                   ResBlock3D(channels[3], channels[3], time_dim)])
        self.up3 = nn.ModuleList([ResBlock3D(channels[3] + channels[2], channels[2], time_dim),
                                   ResBlock3D(channels[2], channels[2], time_dim)])
        self.up2 = nn.ModuleList([ResBlock3D(channels[2] + channels[1], channels[1], time_dim),
                                   ResBlock3D(channels[1], channels[1], time_dim)])
        self.up1 = nn.ModuleList([ResBlock3D(channels[1] + channels[0], channels[0], time_dim),
                                   ResBlock3D(channels[0], channels[0], time_dim)])
        
        # Output
        self.out = nn.Sequential(
            nn.GroupNorm(min(8, channels[0]), channels[0]),
            nn.SiLU(),
            nn.Conv3d(channels[0], in_ch, 3, padding=1)
        )
    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        """Handle missing matern_emb keys for backward compatibility."""
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                     missing_keys, unexpected_keys, error_msgs)
        
        matern_prefix = prefix + 'matern_emb.'
        if not any(k.startswith(matern_prefix) for k in state_dict.keys()):
            # If we are loading an old checkpoint, it won't have matern_emb
            # Remove those from missing_keys to allow strict=True loading
            for i in range(len(missing_keys) - 1, -1, -1):
                if missing_keys[i].startswith(matern_prefix):
                    missing_keys.pop(i)


    def get_conditioning(self, t: torch.Tensor, tooth_id: Optional[torch.Tensor], 
                         rho: Optional[torch.Tensor] = None, nu: Optional[torch.Tensor] = None):
        """Combine time, optional tooth ID, and optional Matern parameter embeddings."""
        te = sinusoidal_time_embedding(t, self.time_dim)
        te = self.time_mlp(te)
        
        cond = te
        if tooth_id is not None:
            type_id, jaw_id, side_id, idx_id = fdi_to_factors(tooth_id)
            cond = cond + self.label_emb(type_id, jaw_id, side_id, idx_id)
            
        if rho is not None and nu is not None:
            cond = cond + self.matern_emb(rho, nu)
            
        return cond

    def forward(self, x, t: torch.Tensor, tooth_id: Optional[torch.Tensor] = None,
                rho: Optional[torch.Tensor] = None, nu: Optional[torch.Tensor] = None):
        cond = self.get_conditioning(t, tooth_id, rho, nu)
        # Encoder
        h0 = self.in_conv(x)
        h1 = h0
        for block in self.down1:
            h1 = block(h1, cond)  if isinstance(block, ResBlock3D) else block(h1)
        
        h2 = self.pool(h1)
        for block in self.down2:
            h2 = block(h2, cond)  if isinstance(block, ResBlock3D) else block(h2)
        
        h3 = self.pool(h2)
        for block in self.down3:
            h3 = block(h3, cond)  if isinstance(block, ResBlock3D) else block(h3)
        
        h4 = self.pool(h3)
        for block in self.down4:
            h4 = block(h4, cond)  if isinstance(block, ResBlock3D) else block(h4)
        
        # Bottleneck
        h = self.pool(h4)
        for block in self.mid:
            h = block(h, cond)  if isinstance(block, ResBlock3D) else block(h)

        
        # Decoder with skip connections
        h = F.interpolate(h, size=h4.shape[2:], mode='trilinear', align_corners=False)
        h = torch.cat([h, F.dropout3d(h4, p=0.0, training=self.training)], dim=1)
        for block in self.up4:
            h = block(h, cond)
        
        h = F.interpolate(h, size=h3.shape[2:], mode='trilinear', align_corners=False)
        h = torch.cat([h, F.dropout3d(h3, p=0.0, training=self.training)], dim=1)
        for block in self.up3:
            h = block(h, cond)
        
        h = F.interpolate(h, size=h2.shape[2:], mode='trilinear', align_corners=False)
        h = torch.cat([h, F.dropout3d(h2, p=0.0, training=self.training)], dim=1)
        for block in self.up2:
            h = block(h, cond)
        
        h = F.interpolate(h, size=h1.shape[2:], mode='trilinear', align_corners=False)
        h = torch.cat([h, F.dropout3d(h1, p=0.0, training=self.training)], dim=1)
        for block in self.up1:
            h = block(h, cond)
        return self.out(h)


# =============================================================
# Residual Convolutional block
# =============================================================
class ResBlock3D(nn.Module):
    """Residual block with FiLM conditioning."""
    def __init__(self, c_in, c_out, cond_dim):
        super().__init__()
        self.conv1 = nn.Conv3d(c_in, c_out, 3, padding=1)
        self.conv2 = nn.Conv3d(c_out, c_out, 3, padding=1)
        # INCREASED GROUPS TO 32
        self.norm1 = nn.GroupNorm(min(8, c_out), c_out)
        self.norm2 = nn.GroupNorm(min(8, c_out), c_out)
        self.act = nn.SiLU()
        
        # FiLM: scale and shift from conditioning
        self.film = nn.Linear(cond_dim, c_out * 2)
        self.skip = (nn.Conv3d(c_in, c_out, 1) if c_in != c_out else nn.Identity())

        # --- ZERO INIT RESIDUAL ---
        # Initializing the final norm to zero forces the residual block to 
        # behave as an identity at start, which is a powerful vanishing grad mitigation.
        nn.init.zeros_(self.norm2.weight)
        nn.init.zeros_(self.norm2.bias)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

    def forward(self, x, cond):
        h = self.norm1(self.conv1(x))
        
        # Apply FiLM modulation
        scale, shift = self.film(cond).chunk(2, dim=1)
        scale = scale[..., None, None, None]
        shift = shift[..., None, None, None]
        h = h * (1 + scale) + shift
        
        h = self.act(h)
        h = self.norm2(self.conv2(h))
        h = self.act(h)
        return h + self.skip(x)
    

# =============================================================
# 2D U-Net Denoising Network
# =============================================================
class UNet2D_Eps(nn.Module):
    """2D U-Net for epsilon prediction with tooth ID conditioning."""
    def __init__(self, in_ch=1, base=64, ch_mult=(1, 2, 4, 4), mid_attn=True, time_dim=256):
        super().__init__()
        self.time_dim = time_dim
        
        # Conditioning: time + optional tooth ID
        self.time_mlp = nn.Sequential(
            nn.Linear(time_dim, time_dim * 4),
            nn.SiLU(),
            nn.Linear(time_dim * 4, time_dim)
        )
        # Hyper-Model: Noise parameter embedding
        #self.matern_emb = MaternParameterEmbedding(cond_dim=time_dim)
        
        channels = [base * m for m in ch_mult]
        
        # Encoder
        self.in_conv = nn.Conv2d(in_ch, channels[0], 3, padding=1)
        self.down1 = nn.ModuleList([ResBlock2D(channels[0], channels[0], time_dim) for _ in range(2)])
        self.down2 = nn.ModuleList([ResBlock2D(channels[0], channels[1], time_dim)] + 
                                   [ResBlock2D(channels[1], channels[1], time_dim)])
        
        self.down3 = nn.ModuleList([ResBlock2D(channels[1], channels[2], time_dim)] +  
                                   [ResBlock2D(channels[2], channels[2], time_dim)]) #, FlashAttnBlock2D...
        
        self.down4 = nn.ModuleList([ResBlock2D(channels[2], channels[3], time_dim)] +  
                                   [ResBlock2D(channels[3], channels[3], time_dim)]) #, FlashAttnBlock2D...
        self.pool = nn.AvgPool2d(2)
        
        # Bottleneck with attention
        # Note: If mid_attn is True, you will need a 2D equivalent of FlashAttnBlock3D
        self.mid = nn.ModuleList([
            ResBlock2D(channels[3], channels[3], time_dim),
            FlashAttnBlock2D(channels[3], num_heads=4) if mid_attn else nn.Identity(), 
            ResBlock2D(channels[3], channels[3], time_dim)
        ])
        
        # Decoder
        self.up4 = nn.ModuleList([ResBlock2D(channels[3] + channels[3], channels[3], time_dim),
                                  ResBlock2D(channels[3], channels[3], time_dim)])
        self.up3 = nn.ModuleList([ResBlock2D(channels[3] + channels[2], channels[2], time_dim),
                                  ResBlock2D(channels[2], channels[2], time_dim)])
        self.up2 = nn.ModuleList([ResBlock2D(channels[2] + channels[1], channels[1], time_dim),
                                  ResBlock2D(channels[1], channels[1], time_dim)])
        self.up1 = nn.ModuleList([ResBlock2D(channels[1] + channels[0], channels[0], time_dim),
                                  ResBlock2D(channels[0], channels[0], time_dim)])
        
        # Output
        self.out = nn.Sequential(
            nn.GroupNorm(min(8, channels[0]), channels[0]),
            nn.SiLU(),
            nn.Conv2d(channels[0], in_ch, 3, padding=1)
        )
    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        """Handle missing matern_emb keys for backward compatibility."""
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                     missing_keys, unexpected_keys, error_msgs)
        
        matern_prefix = prefix + 'matern_emb.'
        if not any(k.startswith(matern_prefix) for k in state_dict.keys()):
            # If we are loading an old checkpoint, it won't have matern_emb
            # Remove those from missing_keys to allow strict=True loading
            for i in range(len(missing_keys) - 1, -1, -1):
                if missing_keys[i].startswith(matern_prefix):
                    missing_keys.pop(i)


    def get_conditioning(self, t: torch.Tensor, rho: Optional[torch.Tensor] = None, nu: Optional[torch.Tensor] = None):
        """Combine time and optional Matern parameter embeddings."""
        te = sinusoidal_time_embedding(t, self.time_dim)
        te = self.time_mlp(te)
        
        cond = te
        #if rho is not None and nu is not None:
        #    cond = cond + self.matern_emb(rho, nu)
            
        return cond

    def forward(self, x, t: torch.Tensor, tooth_id: Optional[torch.Tensor] = None,
                rho: Optional[torch.Tensor] = None, nu: Optional[torch.Tensor] = None):
        cond = self.get_conditioning(t, rho, nu)
        # Encoder
        h0 = self.in_conv(x)
        h1 = h0
        for block in self.down1:
            h1 = block(h1, cond)  if isinstance(block, ResBlock2D) else block(h1)
        
        h2 = self.pool(h1)
        for block in self.down2:
            h2 = block(h2, cond)  if isinstance(block, ResBlock2D) else block(h2)
        
        h3 = self.pool(h2)
        for block in self.down3:
            h3 = block(h3, cond)  if isinstance(block, ResBlock2D) else block(h3)
        
        h4 = self.pool(h3)
        for block in self.down4:
            h4 = block(h4, cond)  if isinstance(block, ResBlock2D) else block(h4)
        
        # Bottleneck
        h = self.pool(h4)
        for block in self.mid:
            h = block(h, cond)  if isinstance(block, ResBlock2D) else block(h)

        
        # Decoder with skip connections
        # CHANGED: mode='trilinear' -> 'bilinear'
        h = F.interpolate(h, size=h4.shape[2:], mode='bilinear', align_corners=False)
        # CHANGED: dropout3d -> dropout2d
        h = torch.cat([h, F.dropout2d(h4, p=0.0, training=self.training)], dim=1)
        for block in self.up4:
            h = block(h, cond)
        
        h = F.interpolate(h, size=h3.shape[2:], mode='bilinear', align_corners=False)
        h = torch.cat([h, F.dropout2d(h3, p=0.0, training=self.training)], dim=1)
        for block in self.up3:
            h = block(h, cond)
        
        h = F.interpolate(h, size=h2.shape[2:], mode='bilinear', align_corners=False)
        h = torch.cat([h, F.dropout2d(h2, p=0.0, training=self.training)], dim=1)
        for block in self.up2:
            h = block(h, cond)
        
        h = F.interpolate(h, size=h1.shape[2:], mode='bilinear', align_corners=False)
        h = torch.cat([h, F.dropout2d(h1, p=0.0, training=self.training)], dim=1)
        for block in self.up1:
            h = block(h, cond)
        return self.out(h)


# =============================================================
# Residual Convolutional block (2D)
# =============================================================
class ResBlock2D(nn.Module):
    """Residual block with FiLM conditioning for 2D inputs."""
    def __init__(self, c_in, c_out, cond_dim):
        super().__init__()
        # CHANGED: Conv3d -> Conv2d
        self.conv1 = nn.Conv2d(c_in, c_out, 3, padding=1)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, padding=1)
        # INCREASED GROUPS TO 32
        self.norm1 = nn.GroupNorm(min(8, c_out), c_out)
        self.norm2 = nn.GroupNorm(min(8, c_out), c_out)
        self.act = nn.SiLU()
        
        # FiLM: scale and shift from conditioning
        self.film = nn.Linear(cond_dim, c_out * 2)
        # CHANGED: Conv3d -> Conv2d
        self.skip = (nn.Conv2d(c_in, c_out, 1) if c_in != c_out else nn.Identity())

        # --- ZERO INIT RESIDUAL ---
        nn.init.zeros_(self.norm2.weight)
        nn.init.zeros_(self.norm2.bias)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

    def forward(self, x, cond):
        h = self.norm1(self.conv1(x))
        
        # Apply FiLM modulation
        scale, shift = self.film(cond).chunk(2, dim=1)
        # CHANGED: Reshape for 2D (B, C, H, W) -> [..., None, None]
        # Previous 3D version was [..., None, None, None]
        scale = scale[..., None, None]
        shift = shift[..., None, None]
        h = h * (1 + scale) + shift
        
        h = self.act(h)
        h = self.norm2(self.conv2(h))
        h = self.act(h)
        return h + self.skip(x)