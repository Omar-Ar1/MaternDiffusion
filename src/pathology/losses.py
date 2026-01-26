import torch
import torch.nn.functional as F
from monai.losses.ssim_loss import SSIMLoss


# ---------------------------
# Loss Functions (Diffusion, VAE)
# ---------------------------

def diffusion_loss(diffusion, x0, mask, args):
    """
    Compute pure epsilon prediction loss with optional masking.
    
    Note: We don't mix reconstruction losses here - keep it clean.
    """
    bsz = x0.size(0)
    device = x0.device
    
    # Sample random timesteps
    t = torch.randint(0, diffusion.timesteps, (bsz,), device=device)
    
    # Forward diffusion
    x_t, noise = diffusion.q_sample(x0, t)
    
    # Predict epsilon
    eps_pred = diffusion.model(x_t, t) #, tooth_id)
    
    x_hat = diffusion.predict_x0_from_eps(x_t, t, eps_pred).clamp(-1.0, 1.0)

    # Compute loss
    if mask is not None and args.use_mask_weighting:
        # Weight foreground higher
        weight = torch.where(mask > 0.5, 
                           torch.full_like(mask, args.mask_weight),
                           torch.full_like(mask, args.bg_weight))
        loss = ((eps_pred - noise) ** 2 * weight).mean()
    else:
        loss = F.mse_loss(eps_pred, noise)
    
    return loss, x_hat

def vae_loss(
    x, x_hat, 
    mu, logvar, 
    *,
    beta=1.0,             # Beta VAE
    C_t=0.0,              # Capacity Annealing for KLD
    mode="huber",         # {"elastic","huber","charbonnier"}
    alpha=0.7,            # for elastic: α·L1 + (1−α)·L2
    delta=0.02,           # Huber threshold (in [-1,1] range)
    eps=1e-3,             # Charbonnier epsilon
    use_grad=True,        # add gradient (edge) loss
    use_ssim=True,        # add SSIM loss
    ssim_module=None,
    grad_weight=0.0,     # weight of gradient loss
    ssim_weight=0.0,
    edge_aware=True,      # emphasize voxels near edges of the target
    edge_boost=2.0,       # strength of edge weighting
    spacing=(1.0,1.0,1.0),
    mask=None,             # (B,1,D,H,W) or None
    clamp_logvar=(-10, 10)
):
    """
    Returns a scalar reconstruction loss. Assumes inputs scaled to [-1,1].
    """

    # --- edge-aware weights from target gradient magnitude
    if edge_aware:
        gx, gy, gz = _finite_diff_3d(x, spacing)
        edge_mag = torch.sqrt(gx*gx + gy*gy + gz*gz + 1e-8)  # (B,1,D,H,W)
        # normalize per-batch to [0,1]
        e = edge_mag / (edge_mag.mean() + 1e-8)
        w_edge = (1.0 + edge_boost * torch.clamp(e, 0, 1))
    else:
        w_edge = torch.ones_like(x)

    # optional mask (to focus tooth only)
    if mask is not None:
        w = mask
    else:
        w = torch.ones_like(x)

    # --- base intensity loss
    if mode == "elastic": #alpha +0 => l2
        l1 = (w * (x_hat - x).abs()).mean()
        l2 = (w * (x_hat - x).pow(2)).mean()
        base = (alpha * l1 + (1.0 - alpha) * l2)

    elif mode == "huber":
        r = (x_hat - x)
        abs_r = r.abs()
        # Huber: 0.5 r^2 (|r|<=δ) + δ(|r| - 0.5δ)
        huber = torch.where(abs_r <= delta, 0.5 * r*r, delta*(abs_r - 0.5*delta))
        base = (w * huber).mean()

    elif mode == "charbonnier":
        # Charbonnier: sqrt(r^2 + eps^2) (robust L1)
        r2 = (w * (x_hat - x)).pow(2)
        base = (torch.sqrt(r2 + eps*eps)).mean()

    else:
        raise ValueError("mode must be one of {'elastic','huber','charbonnier'}")

    # --- gradient loss (encourages sharp, aligned edges)
    
    dx, dy, dz = _finite_diff_3d(x, spacing)
    dxh, dyh, dzh = _finite_diff_3d(x_hat, spacing)
    grad_loss = (w * (dxh - dx).abs()).mean() + \
                (w * (dyh - dy).abs()).mean() + \
                (w * (dzh - dz).abs()).mean()
    

    if use_grad:
        recon_loss = base + grad_weight * grad_loss
    
    ssim_loss = ssim_module(x_hat, x)
    
    if use_ssim:
        recon_loss = recon_loss + ssim_weight * ssim_loss
    
    logvar = torch.clamp(logvar, *clamp_logvar)

    kl = kl_standard_normal(mu, logvar)
    
    if len(kl.shape) > 3:
        kl = kl.mean(dim=(2, 3, 4)).mean()   
    else:
        kl = kl.mean()               # scalar

    total_loss = recon_loss + beta * torch.abs(C_t - kl) # torch.abs(C_t - kl) , torch.tensor(0.0, device=kl.device))
    psnr_val = psnr(x, x_hat, max_val=2.0)

    return total_loss, recon_loss, kl, base, ssim_loss, grad_loss, psnr_val

# ---------------------------
# Helper Functions
# ---------------------------
def kl_standard_normal(mu, logvar):
    # returns per-sample, per-dim KL (no mean/reduction)
    return 0.5 * (mu.pow(2) + logvar.exp() - logvar - 1.0)

def _finite_diff_3d(x, spacing=(1.0,1.0,1.0)):
    # x: (B,1,D,H,W). Returns dx, dy, dz with same shape as x (zero-padded).
    sx, sy, sz = spacing
    dx = F.pad(x[:, :, 1:, :, :] - x[:, :, :-1, :, :], (0,0,0,0,0,1)) / sx
    dy = F.pad(x[:, :, :, 1:, :] - x[:, :, :, :-1, :], (0,0,0,1,0,0)) / sy
    dz = F.pad(x[:, :, :, :, 1:] - x[:, :, :, :, :-1], (0,1,0,0,0,0)) / sz
    return dx, dy, dz

def _apply_mask(w, mask):
    if mask is None: 
        return w
    # expect mask in {0,1} with shape (B,1,D,H,W). Normalize weight mass to keep scale stable.
    w = w * mask
    denom = (mask.sum() + 1e-8)
    return w * (mask.numel() / denom)


def psnr(x: torch.Tensor, x_hat: torch.Tensor, max_val: float = 1.0, eps: float = 1e-8) -> torch.Tensor:
    """
    Compute PSNR (Peak Signal-to-Noise Ratio) between tensors.
    
    Args:
        x       : ground-truth tensor (B,C,D,H,W or B,C,H,W)
        x_hat   : reconstructed tensor (same shape as x)
        max_val : maximum possible value of the input (1.0 if normalized to [-1,1] or [0,1]; 
                  use 255 if uint8 images in [0,255])
        eps     : small value to avoid log(0)
    
    Returns:
        Mean PSNR over the Batch (1,) in dB
    """
    mse = torch.mean((x - x_hat) ** 2, dim=list(range(1, x.ndim)))  # mean over all non-batch dims
    psnr_vals = 20 * torch.log10(max_val / torch.sqrt(mse + eps))
    return psnr_vals.mean()


