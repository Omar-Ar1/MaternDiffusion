import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional
from torch.nn.attention import SDPBackend, sdpa_kernel


# =============================================================
# Time & Conditioning Embeddings
# =============================================================

def sinusoidal_time_embedding(timesteps: torch.Tensor, dim: int, max_period: int = 10000):
    """Standard DDPM positional encoding for timesteps."""
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(0, half, device=timesteps.device, dtype=torch.float32) / half)
    args = timesteps.float().unsqueeze(1) * freqs.unsqueeze(0)
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb

def fdi_to_factors(fdi):  # fdi: (B,) int tensor with values like 11..48
    """
    Transformer the FDI number to facts: Tooth Type (Incisor, Canine, etc), Jaw Type (Mandibular, Maxillary), Quandrant, Index (Betwee 1 and 9)
    """
    quad = (fdi // 10)        # 1..4
    idx  = (fdi % 10)         # 1..8

    # jaw: 0=maxillary (quads 1,2), 1=mandibular (3,4)
    jaw  = ((quad >= 3).long())

    # side: 0=right (quads 1,4), 1=left (2,3)
    side = torch.where((quad==1)|(quad==4), torch.zeros_like(quad), torch.ones_like(quad))

    # type by index in quadrant
    # 1-2 incisors, 3 canine, 4-5 premolars, 6-8 molars
    type_id = torch.empty_like(idx)
    type_id = torch.where(idx<=2, torch.zeros_like(idx), idx)         # 0 for incisors
    type_id = torch.where(idx==3, torch.ones_like(idx), type_id)      # 1 for canine
    type_id = torch.where((idx>=4)&(idx<=5), torch.full_like(idx,2), type_id)  # 2 premolar
    type_id = torch.where(idx>=6, torch.full_like(idx,3), type_id)             # 3 molar

    return type_id.long(), jaw.long(), side.long(), idx.long()  # idx remains 1..8


class FactorEmbConcat(nn.Module):
    """
    Embed the  Factors extracted from the tooth ID into a high dimensional vector
    """
    def __init__(self, d_type=16, d_jaw=8, d_side=8, d_idx=16, d_out=64):
        super().__init__()
        self.e_type = nn.Embedding(4, d_type)
        self.e_jaw  = nn.Embedding(2, d_jaw)
        self.e_side = nn.Embedding(2, d_side)
        self.e_idx  = nn.Embedding(8, d_idx)
        self.proj   = nn.Linear(d_type+d_jaw+d_side+d_idx, d_out)
        #self.null   = nn.Parameter(torch.zeros(d_out))

    def forward(self, type_id, jaw_id, side_id, idx_id, use_null=False):
        parts = [ self.e_type(type_id),
                  self.e_jaw(jaw_id),
                  self.e_side(side_id),
                  self.e_idx(idx_id-1) ]
        e = self.proj(torch.cat(parts, dim=-1))
        #if use_null:
        #    e = e*0 + self.null
        return e       


class MaternParameterEmbedding(nn.Module):
    """
    Embeds Matern noise parameters (rho, nu) into the conditioning space using 
    sinusoidal encodings for high-frequency resolution of continuous parameters.
    """
    def __init__(self, cond_dim: int, emb_dim: int = 32):
        super().__init__()
        self.emb_dim = emb_dim
        # MLP to mix the sinusoidal embeddings and project to conditioning space
        self.mlp = nn.Sequential(
            nn.Linear(emb_dim * 2, cond_dim * 2),
            nn.SiLU(),
            nn.Linear(cond_dim * 2, cond_dim)
        )
        
    def forward(self, rho: torch.Tensor, nu: torch.Tensor):
        # rho: (B,) or (B, D) float, nu: (B,) float
        if rho.dim() == 2:
            # For anisotropic scales, we use the mean as the primary scale for embedding
            # Optimization: One could also embed each dim independently if needed.
            rho = rho.mean(dim=1)
            
        # 1. Apply sinusoidal encoding to each parameter
        # We use the existing sinusoidal_time_embedding function
        rho_emb = sinusoidal_time_embedding(rho, self.emb_dim)
        nu_emb = sinusoidal_time_embedding(nu, self.emb_dim)
        
        # 2. Concatenate and project
        x = torch.cat([rho_emb, nu_emb], dim=-1) # (B, 2 * emb_dim)
        return self.mlp(x)

# =============================================================
# Flash Attention block
# =============================================================

class FlashAttnBlock3D(nn.Module):
    """
    3D Self-Attention block using PyTorch SDPA (Flash Attention when available).
    - Works on CUDA with fp16/bf16/fp32 (Flash is used when the kernel supports it).
    - Falls back to mem-efficient or math kernels when Flash isn't available.
    """
    def __init__(self, channels: int, num_heads: int = 4):
        super().__init__()
        assert channels % num_heads == 0, "channels must be divisible by num_heads"
        self.channels = channels
        self.num_heads = num_heads
        self.head_dim = channels // num_heads

        self.norm = nn.GroupNorm(num_groups=min(32, channels), num_channels=channels, eps=1e-6, affine=True)
        # 1x1x1 conv acts like a pointwise linear over channels
        self.qkv = nn.Conv3d(channels, channels * 3, kernel_size=1, bias=True)
        self.proj = nn.Conv3d(channels, channels, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, C, D, H, W)
        returns: (B, C, D, H, W)
        """
        b, c, d, h, w = x.shape
        L = d * h * w  # sequence length

        # Pre-norm
        x_norm = self.norm(x)  # (B, C, D, H, W)

        # Project to QKV
        qkv = self.qkv(x_norm)  # (B, 3C, D, H, W)

        # Reshape to (B, 3, heads, L, head_dim)
        qkv = qkv.view(b, 3, self.num_heads, self.head_dim, L).permute(0, 1, 2, 4, 3).contiguous()
        # q, k, v: (B, heads, L, head_dim)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]

        # Use fused SDPA; Flash kernel is enabled when possible on CUDA
        # (no need to scale manually; SDPA handles scaling internally)
        # We explicitly enable all kernels; PyTorch will pick the best available.
        try:
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                attn_out = F.scaled_dot_product_attention(
                    q, k, v,
                    attn_mask=None,       # add one if you need masking
                    dropout_p=0.0,        # set >0.0 only during training if desired
                    is_causal=False
                )  # (B, heads, L, head_dim)
        except Exception as e:
            # Optionally re-raise if you want to propagate to logger or SLURM diagnostics
            attn_out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False
            )

        # Merge heads back: (B, L, C)
        attn_out = attn_out.transpose(1, 2).reshape(b, L, c)
        # Restore 3D shape: (B, C, D, H, W)
        attn_out = attn_out.transpose(1, 2).reshape(b, c, d, h, w)

        # Final projection + residual
        return x + self.proj(attn_out)
    
class FlashAttnBlock3D_bis(nn.Module):
    """
    3D Self-Attention block (FlashAttention + optional attention entropy output).
    Efficiently computes per-voxel attention entropy without storing the full
    attention matrix. Compatible with CUDA FP16/BF16/FP32.
    """
    def __init__(self, channels: int, num_heads: int = 4):
        super().__init__()
        assert channels % num_heads == 0, "channels must be divisible by num_heads"
        self.channels = channels
        self.num_heads = num_heads
        self.head_dim = channels // num_heads

        self.norm = nn.GroupNorm(num_groups=min(32, channels), num_channels=channels, eps=1e-6, affine=True)
        self.qkv = nn.Conv3d(channels, 3 * channels, kernel_size=1, bias=True)
        self.proj = nn.Conv3d(channels, channels, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor, return_entropy: bool = False):
        """
        Args:
            x: (B, C, D, H, W)
            return_entropy: if True, also returns per-voxel attention entropy map.
        Returns:
            out: (B, C, D, H, W)
            entropy_map (optional): (B, 1, D, H, W)
        """
        b, c, d, h, w = x.shape
        L = d * h * w

        # Pre-normalization
        x_norm = self.norm(x)

        # Project to QKV and reshape to (B, heads, L, dim)
        qkv = self.qkv(x_norm).view(b, 3, self.num_heads, self.head_dim, L)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]  # (B, heads, dim, L)
        q, k, v = q.permute(0, 1, 3, 2), k.permute(0, 1, 3, 2), v.permute(0, 1, 3, 2)

        # Compute attention output using FlashAttention
        try:
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                attn_out = F.scaled_dot_product_attention(
                    q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False
                )
        except Exception:
            attn_out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)

        # Optional entropy computation (on the fly)
        entropy_map = None
        if return_entropy:
            with torch.no_grad():
                # Compute raw scores and normalized weights (FlashAttention-style)
                scores = torch.einsum("bhld,bhmd->bhlm", q, k) / math.sqrt(self.head_dim)
                weights = F.softmax(scores, dim=-1)
                del scores
                # Compute attention entropy per query token
                entropy = -(weights * (weights.clamp_min(1e-9)).log()).sum(dim=-1)  # (B, heads, L)
                del weights
                entropy_map = entropy.mean(dim=1).view(b, 1, d, h, w)  # average over heads
                del entropy
                # Normalize for visualization [0,1]
                entropy_map = (entropy_map - entropy_map.min()) / (entropy_map.max() - entropy_map.min() + 1e-8)

        # Merge heads and restore 3D structure
        attn_out = attn_out.transpose(2, 3).reshape(b, self.channels, d, h, w)

        out = x + self.proj(attn_out)

        if return_entropy:
            return out, entropy_map
        return out
    
class FlashAttnBlock2D(nn.Module):
    """
    2D Self-Attention block using PyTorch SDPA (Flash Attention when available).
    - Works on CUDA with fp16/bf16/fp32 (Flash is used when the kernel supports it).
    - Falls back to mem-efficient or math kernels when Flash isn't available.
    """
    def __init__(self, channels: int, num_heads: int = 4):
        super().__init__()
        assert channels % num_heads == 0, "channels must be divisible by num_heads"
        self.channels = channels
        self.num_heads = num_heads
        self.head_dim = channels // num_heads

        self.norm = nn.GroupNorm(num_groups=min(32, channels), num_channels=channels, eps=1e-6, affine=True)
        # 1x1 conv acts like a pointwise linear over channels
        # CHANGED: Conv3d -> Conv2d
        self.qkv = nn.Conv2d(channels, channels * 3, kernel_size=1, bias=True)
        self.proj = nn.Conv2d(channels, channels, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, C, H, W)
        returns: (B, C, H, W)
        """
        # CHANGED: Unpacking 4D shape instead of 5D
        b, c, h, w = x.shape
        L = h * w  # sequence length

        # Pre-norm
        x_norm = self.norm(x)  # (B, C, H, W)

        # Project to QKV
        qkv = self.qkv(x_norm)  # (B, 3C, H, W)

        # Reshape to (B, 3, heads, L, head_dim)
        # We flatten H and W into L. Since they are the last two dimensions, 
        # .view() handles this correctly.
        qkv = qkv.view(b, 3, self.num_heads, self.head_dim, L).permute(0, 1, 2, 4, 3).contiguous()
        # q, k, v: (B, heads, L, head_dim)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]

        # Use fused SDPA; Flash kernel is enabled when possible on CUDA
        try:
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                attn_out = F.scaled_dot_product_attention(
                    q, k, v,
                    attn_mask=None,       # add one if you need masking
                    dropout_p=0.0,        # set >0.0 only during training if desired
                    is_causal=False
                )  # (B, heads, L, head_dim)
        except Exception as e:
            # Fallback for systems without Flash Attention support
            attn_out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False
            )

        # Merge heads back: (B, L, C)
        attn_out = attn_out.transpose(1, 2).reshape(b, L, c)
        
        # Restore 2D shape: (B, C, H, W)
        # CHANGED: Reshaping to (b, c, h, w) instead of (b, c, d, h, w)
        attn_out = attn_out.transpose(1, 2).reshape(b, c, h, w)

        # Final projection + residual
        return x + self.proj(attn_out)
# =============================================================
# CBAM block
# =============================================================

class CBAM3D(nn.Module):
    def __init__(self, channels, reduction=16, kernel_size=7):
        super().__init__()
        # Channel attention
        self.mlp = nn.Sequential(
            nn.Linear(channels, channels // reduction),
            nn.ReLU(),
            nn.Linear(channels // reduction, channels)
        )
        # Spatial attention
        self.conv = nn.Conv3d(2, 1, kernel_size, padding=kernel_size//2)
        
    def forward(self, x):
        B, C, D, H, W = x.shape
        # Channel attention
        avg = x.mean(dim=(2,3,4))           # (B,C)
        mx  = x.amax(dim=(2,3,4))           # (B,C)
        ca  = torch.sigmoid(self.mlp(avg) + self.mlp(mx)).view(B,C,1,1,1)
        x   = x * ca
        # Spatial attention
        avg = x.mean(dim=1, keepdim=True)   # (B,1,D,H,W)
        mx  = x.amax(dim=1, keepdim=True) # (B,1,D,H,W)
        sa  = torch.sigmoid(self.conv(torch.cat([avg,mx],dim=1)))
        return x * sa

# =============================================================
# Film Adapter Block
# =============================================================

class FilmHead(nn.Module):
    def __init__(self, label_dim: int, C_out: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(label_dim, max(128, C_out*2)),
            nn.SiLU(),
            nn.Linear(max(128, C_out*2), 2*C_out)
        )
        # --- ZERO INIT TRICK ---
        # Initialize final projection to zero so that gamma=0 and beta=0 initially.
        # Combined with (1 + gamma) in forward, this ensures the block acts as 
        # an IDENTITY transform at start, allowing gradients to flow unimpeded.
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, h, e):
        # h: (B, C, D, H, W), e: (B, label_dim)
        gamma, beta = self.mlp(e).chunk(2, dim=-1)   # (B, C), (B, C)
        
        # Reshape for broadcasting
        ndims = h.ndim - 2 # 3 for 3D, 2 for 2D
        for _ in range(ndims):
            gamma = gamma.unsqueeze(-1)
            beta = beta.unsqueeze(-1)
            
        # Refined formula: (1 + gamma) * h + beta
        return (1.0 + gamma) * h + beta