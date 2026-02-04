import  os
import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F
from .common import *



# ---------------------------
# VAE3D Model (deep, residual)
# ---------------------------
class VAE3D(nn.Module):
    """
    3D VAE with SPATIAL latent representation for better anomaly detection.
    
    Key changes:
    - Latent is now (B, Z, D', H', W') instead of (B, Z)
    - KL divergence computed per spatial location, then summed
    - Better preservation of spatial information for localized anomalies
    """
    def __init__(self, z_dim=128, in_channels=1, base=32,
                 input_shape=(64,64,32), label_dim=64):
        super().__init__()
        self.in_channels = in_channels
        self.z_dim = z_dim
        self.label_dim = label_dim

        # ----- Encoder
        self.enc_head = nn.Sequential(
            nn.Conv3d(in_channels, base, 3, padding=1, bias=False),
            ResBlock3D(base, base),
        )
        self.film_enc = FilmHead(self.label_dim, base)
        #self.attention_down1 = FlashAttnBlock3D(base)
        self.down1 = Down3D(base, base*2)    # -> 2B
        self.down2 = Down3D(base*2, base*4)  # -> 4B
        self.attention_down3 = FlashAttnBlock3D(base * 4)
        self.down3 = Down3D(base*4, base*8)  # -> 8B
        self.enc_tail = ResBlock3D(base*8, base*8) 
        self.attention_tail = FlashAttnBlock3D(base*8)

        # infer feature shape (C=8B, d=D/8 etc.)
        with torch.no_grad():
            dummy = torch.zeros(1, in_channels, *input_shape)
            _, _, _, h = self._enc_forward(dummy, torch.zeros(1, self.label_dim))
        C = h.shape[1]                       # 8B
        self._feat_shape = h.shape[1:]       # (8B, d/8, h/8, w/8)
        self._latent_spatial_shape = (h.shape[2], h.shape[3], h.shape[4])  # (d/8, h/8, w/8)

        # ----- posterior heads: NOW PRODUCE SPATIAL LATENTS
        # Instead of pooling, we keep the spatial dimensions
        self.mu_head     = nn.Conv3d(C, z_dim, kernel_size=1, bias=True)
        self.logvar_head = nn.Conv3d(C, z_dim, kernel_size=1, bias=True)

        # ----- label emb + per-stage FiLM
        self.id_emb = FactorEmbConcat(d_out=self.label_dim)
        self.film0  = FilmHead(self.label_dim, C)        # 8B
        self.film1  = FilmHead(self.label_dim, base*4)   # 4B
        self.film2  = FilmHead(self.label_dim, base*2)   # 2B
        self.film3  = FilmHead(self.label_dim, base)     # B

        # ----- Decoder: takes spatial latent directly
        # Convert latent channels (Z) back to feature channels (8B)
        self.latent_to_features = nn.Conv3d(z_dim, C, kernel_size=1, bias=True)
        
        self.up0 = ResBlock3D(C, C)                      # 8B (no upsample here)
        self.up1 = Up3D(C, base*4)                       # 8B -> 4B
        self.up2 = Up3D(base*4, base*2)                  # 4B -> 2B
        self.attention_up2 = FlashAttnBlock3D(base*2)
        self.up3 = Up3D(base*2, base)                    # 2B -> B
        
        self.dec_out = nn.Sequential(
            ResBlock3D(base, base),
            nn.Conv3d(base, in_channels, 3, padding=1, bias=True),
            nn.Tanh()
        )

    def _enc_forward(self, x, e):
        h1 = self.film_enc(self.enc_head(x), e)            # B
        h2 = self.down1(h1)               # 2B
        h3 = self.down2(h2)               # 4B
        h4 = self.down3(self.attention_down3(h3))          # 8B
        h4 = self.attention_tail(self.enc_tail(h4))
        return h1, h2, h3, h4

    def encode(self, x, e):
        """
        Returns spatial latent distributions.
        mu, logvar: (B, Z, D', H', W') where D'=D/8, H'=H/8, W'=W/8
        """
        _, _, _, h4 = self._enc_forward(x, e)
        mu_map     = self.mu_head(h4)       # (B, Z, d/8, h/8, w/8)
        logvar_map = self.logvar_head(h4)   # (B, Z, d/8, h/8, w/8)
        return mu_map, logvar_map

    def reparam(self, mu, logvar):
        """
        Reparameterization trick for spatial latents.
        mu, logvar: (B, Z, D', H', W')
        returns: (B, Z, D', H', W')
        """
        std = (0.5 * logvar).exp()
        eps = torch.randn_like(std)
        return mu + std * eps

    def decode(self, z_spatial, e):
        """
        Decode from spatial latent.
        z_spatial: (B, Z, D', H', W')
        """

        # Convert latent to feature channels
        h = self.latent_to_features(z_spatial)  # (B, 8B, D', H', W')

        # Decode with FiLM conditioning
        h = self.film0(self.up0(h), e)   # 8B
        h = self.film1(self.up1(h), e)   # 4B
        h = self.film2(self.up2(h), e)   # 2B
        h, entropy_map = self.attention_up2(h)
        #h = self.film3(self.up3(h), e)   # B
        h = self.film3(self.up3(h), e)
        x_hat = self.dec_out(h)
        return x_hat, entropy_map

    def kl_divergence(self, mu, logvar):
        """
        Compute KL divergence for spatial latent.
        
        KL(q(z|x) || p(z)) where p(z) = N(0, I) for each spatial location
        
        mu, logvar: (B, Z, D', H', W')
        returns: scalar
        
        Formula: -0.5 * sum(1 + log(σ²) - μ² - σ²)
        We sum over ALL dimensions (batch, channels, spatial)
        """
        kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
        return kl

    def forward(self, x, tooth_id):
        """
        Forward pass.
        
        x: (B, C, D, H, W)
        tooth_id: (B,) tooth identifiers
        
        returns: 
            x_hat: (B, C, D, H, W) reconstruction
            mu: (B, Z, D', H', W') latent mean
            logvar: (B, Z, D', H', W') latent log-variance
        """
        type_id, jaw_id, side_id, idx_id = fdi_to_factors(tooth_id)
        self.e = self.id_emb(type_id, jaw_id, side_id, idx_id)   # (B, label_dim)

        mu, logvar = self.encode(x, self.e)
        z = self.reparam(mu, logvar.clamp(-10, 10))
        x_hat, entropy_map= self.decode(z, self.e)
        return x_hat, mu, logvar, entropy_map


class ResBlock3D(nn.Module):
    def __init__(self, c, c_out=None, groups=32, dropout=0.0):
        super().__init__()
        c_out = c if c_out is None else c_out

        self.proj = nn.Identity() if c_out == c else nn.Conv3d(c, c_out, 1)
        self.block = nn.Sequential(
            nn.GroupNorm(min(groups, c), c),
            nn.SiLU(),
            nn.Conv3d(c, c_out, 3, padding=1, bias=False),
            # ZERO INIT ON THE LAST NORM OF THE BLOCK
            nn.GroupNorm(min(groups, c_out), c_out),
            nn.SiLU(),
            nn.Dropout3d(p=dropout),
            nn.Conv3d(c_out, c_out, 3, padding=1, bias=False),
        )
        
        # --- ZERO INIT RESIDUAL TRICK ---
        # Initialize the second GroupNorm weights to 0 so the block starts as identity
        nn.init.zeros_(self.block[3].weight)
        nn.init.zeros_(self.block[3].bias)
    def forward(self, x):
        return self.proj(x) + self.block(x)

class Down3D(nn.Module):
    def __init__(self, c_in, c_out):
        super().__init__()
        self.block = nn.Sequential(
            ResBlock3D(c_in, c_out, dropout=0.2),
            ResBlock3D(c_out, c_out),
            nn.Conv3d(c_out, c_out, 4, stride=2, padding=1),
        )
    def forward(self, x): return self.block(x)


class Up3D(nn.Module):
    def __init__(self, c_in, c_out, groups=8, dropout=0.4):
        super().__init__()
        self.conv_in = nn.Conv3d(c_in, c_out, kernel_size=3, padding=1)
        self.block   = nn.Sequential(
            ResBlock3D(c_out, c_out, groups=groups, dropout=dropout),
            ResBlock3D(c_out, c_out, groups=groups, dropout=dropout),
        )

    def forward(self, x):
        # 8³→16³→32³→64³ (trilinear is best for 3D, avoids checkerboards)
        x = F.interpolate(x, scale_factor=2, mode='trilinear', align_corners=False)
        x = self.conv_in(x)
        x = self.block(x)
        return x

# ---------------------------
# VAE2D Model (Unconditional)
# ---------------------------
class VAE2D(nn.Module):
    """
    2D VAE with SPATIAL latent representation.
    Unconditional version for Brain MRI (no labels required).
    
    Structure:
    - Input (B, C, H, W) -> Encoder -> Spatial Latent (B, Z, H', W') -> Decoder -> Output
    """
    def __init__(self, z_dim=128, in_channels=1, base=32, 
                 input_shape=(256, 256)):
        super().__init__()
        self.in_channels = in_channels
        self.z_dim = z_dim

        # ----- Encoder
        self.enc_head = nn.Sequential(
            nn.Conv2d(in_channels, base, 3, padding=1, bias=False),
            ResBlock2D(base, base),
        )
        # (Removed FilmHead here)
        
        self.down1 = Down2D(base, base*2)    # -> 2B
        self.down2 = Down2D(base*2, base*4)  # -> 4B
        self.attention_down3 = FlashAttnBlock2D(base * 4)
        self.down3 = Down2D(base*4, base*8)  # -> 8B
        self.enc_tail = ResBlock2D(base*8, base*8) 
        self.attention_tail = FlashAttnBlock2D(base*8)

        # infer feature shape
        with torch.no_grad():
            dummy = torch.zeros(1, in_channels, *input_shape)
            _, _, _, h = self._enc_forward(dummy)
        
        C = h.shape[1]                       # 8B
        self._feat_shape = h.shape[1:]       # (8B, h/8, w/8)
        self._latent_spatial_shape = (h.shape[2], h.shape[3])

        # ----- posterior heads
        self.mu_head     = nn.Conv2d(C, z_dim, kernel_size=1, bias=True)
        self.logvar_head = nn.Conv2d(C, z_dim, kernel_size=1, bias=True)

        # (Removed id_emb and all FilmHeads)

        # ----- Decoder
        self.latent_to_features = nn.Conv2d(z_dim, C, kernel_size=1, bias=True)
        
        self.up0 = ResBlock2D(C, C)          # 8B
        self.up1 = Up2D(C, base*4)           # 8B -> 4B
        self.up2 = Up2D(base*4, base*2)      # 4B -> 2B
        self.attention_up2 = FlashAttnBlock2D(base*2)
        self.up3 = Up2D(base*2, base)        # 2B -> B
        
        self.dec_out = nn.Sequential(
            ResBlock2D(base, base),
            nn.Conv2d(base, in_channels, 3, padding=1, bias=True),
            nn.Tanh() # Assumes input is normalized to [-1, 1]
        )

    def _enc_forward(self, x):
        h1 = self.enc_head(x)             # B
        h2 = self.down1(h1)               # 2B
        h3 = self.down2(h2)               # 4B
        h4 = self.down3(self.attention_down3(h3)) # 8B
        h4 = self.attention_tail(self.enc_tail(h4))
        return h1, h2, h3, h4

    def encode(self, x):
        """
        Returns spatial latent distributions.
        mu, logvar: (B, Z, H', W')
        """
        _, _, _, h4 = self._enc_forward(x)
        mu_map = self.mu_head(h4)
        logvar_map = self.logvar_head(h4)
        return mu_map, logvar_map

    def reparam(self, mu, logvar):
        std = (0.5 * logvar).exp()
        eps = torch.randn_like(std)
        return mu + std * eps

    def decode(self, z_spatial):
        """
        Decode from spatial latent.
        """
        # Convert latent to feature channels
        h = self.latent_to_features(z_spatial)  # (B, 8B, H', W')

        # Decode (No FiLM, just ResBlocks and Upsampling)
        h = self.up0(h)    # 8B
        h = self.up1(h)    # 4B
        h = self.up2(h)    # 2B
        h = self.attention_up2(h)
        h = self.up3(h)    # B
        
        x_hat = self.dec_out(h)
        return x_hat

    def kl_divergence(self, mu, logvar):
        """
        Standard KL divergence sum
        """
        kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
        return kl

    def forward(self, x, e=None):
        """
        Forward pass (No tooth_id needed).
        x: (B, C, H, W)
        """
        mu, logvar = self.encode(x)
        z = self.reparam(mu, logvar.clamp(-10, 10))
        x_hat = self.decode(z)
        return x_hat, mu, logvar



class ResBlock2D(nn.Module):
    def __init__(self, c, c_out=None, groups=32, dropout=0.0):
        super().__init__()
        c_out = c if c_out is None else c_out

        self.proj = nn.Identity() if c_out == c else nn.Conv2d(c, c_out, 1)
        self.block = nn.Sequential(
            nn.GroupNorm(min(groups, c), c),
            nn.SiLU(),
            nn.Conv2d(c, c_out, 3, padding=1, bias=False),
            # ZERO INIT ON THE LAST NORM OF THE BLOCK
            nn.GroupNorm(min(groups, c_out), c_out),
            nn.SiLU(),
            nn.Dropout2d(p=dropout),
            nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
        )
        
        # --- ZERO INIT RESIDUAL TRICK ---
        # Initialize the second GroupNorm weights to 0 so the block starts as identity
        nn.init.zeros_(self.block[3].weight)
        nn.init.zeros_(self.block[3].bias)
    def forward(self, x):
        return self.proj(x) + self.block(x)

class Down2D(nn.Module):
    def __init__(self, c_in, c_out):
        super().__init__()
        self.block = nn.Sequential(
            ResBlock2D(c_in, c_out, dropout=0.2),
            ResBlock2D(c_out, c_out),
            nn.Conv2d(c_out, c_out, 4, stride=2, padding=1),
        )
    def forward(self, x): return self.block(x)


class Up2D(nn.Module):
    def __init__(self, c_in, c_out, groups=8, dropout=0.4):
        super().__init__()
        self.conv_in = nn.Conv2d(c_in, c_out, kernel_size=3, padding=1)
        self.block   = nn.Sequential(
            ResBlock2D(c_out, c_out, groups=groups, dropout=dropout),
            ResBlock2D(c_out, c_out, groups=groups, dropout=dropout),
        )

    def forward(self, x):
        # Bilinear is standard for 2D
        x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
        x = self.conv_in(x)
        x = self.block(x)
        return x