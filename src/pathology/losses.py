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

def compute_gradients(x, spacing=None):
    """
    Computes finite difference gradients for 2D or 3D tensors.
    Returns a list of gradients [gx, gy, (gz)].
    """
    dims = x.ndim
    grads = []
    
    # 2D Input: (B, C, H, W)
    if dims == 4:
        # Gradient X (width)
        dx = torch.zeros_like(x)
        dx[..., :, :-1] = x[..., :, 1:] - x[..., :, :-1]
        grads.append(dx)
        
        # Gradient Y (height)
        dy = torch.zeros_like(x)
        dy[..., :-1, :] = x[..., 1:, :] - x[..., :-1, :]
        grads.append(dy)

    # 3D Input: (B, C, D, H, W)
    elif dims == 5:
        # Gradient X (width)
        dx = torch.zeros_like(x)
        dx[..., :, :, :-1] = x[..., :, :, 1:] - x[..., :, :, :-1]
        grads.append(dx)

        # Gradient Y (height)
        dy = torch.zeros_like(x)
        dy[..., :, :-1, :] = x[..., :, 1:, :] - x[..., :, :-1, :]
        grads.append(dy)

        # Gradient Z (depth)
        dz = torch.zeros_like(x)
        dz[..., :-1, :, :] = x[..., 1:, :, :] - x[..., :-1, :, :]
        grads.append(dz)
    
    # Apply spacing if provided
    if spacing is not None:
        # Check if spacing matches dimension count (2D vs 3D)
        # We assume spacing is ordered (pixel_dim_1, pixel_dim_2, ...)
        # If user passed 3 values but input is 2D, we just slice the first 2.
        eff_spacing = spacing[:len(grads)]
        for i, s in enumerate(eff_spacing):
            grads[i] = grads[i] / (s + 1e-8)

    return grads

def vae_loss(
    x, x_hat, 
    mu, logvar, 
    *,
    beta=1.0,             # Beta VAE
    C_t=0.0,              # Capacity Annealing for KLD
    mode="huber",         # {"elastic","huber","charbonnier"}
    alpha=0.7,            # for elastic: α·L1 + (1−α)·L2
    delta=0.02,           # Huber threshold
    eps=1e-3,             # Charbonnier epsilon
    use_grad=True,        # add gradient (edge) loss
    use_ssim=True,        # add SSIM loss
    ssim_module=None,
    grad_weight=0.0,      # weight of gradient loss
    ssim_weight=0.0,
    edge_aware=False,     # emphasize voxels near edges
    edge_boost=2.0,       # strength of edge weighting
    spacing=(1.0, 1.0, 1.0),
    mask=None,            # (B,1,...) or None
    clamp_logvar=(-10, 10)
):
    """
    Adaptive reconstruction loss for both 2D (B,C,H,W) and 3D (B,C,D,H,W).
    Assumes inputs scaled to [-1,1].
    """
    
    # --- 1. Detect Dimensions & Compute Gradients ---
    # x.ndim is 4 for 2D, 5 for 3D
    is_3d = (x.ndim == 5)
    
    # Get gradients for input (used for edge_aware weights and grad_loss)
    # Returns list: [dx, dy] or [dx, dy, dz]
    grads_x = compute_gradients(x, spacing)

    # --- 2. Edge-Aware Weights ---
    if edge_aware:
        # Sum of squares of all gradients
        mag_sq = sum([g**2 for g in grads_x])
        edge_mag = torch.sqrt(mag_sq + 1e-8)
        
        # normalize per-batch to [0,1]
        e = edge_mag / (edge_mag.mean() + 1e-8)
        w_edge = (1.0 + edge_boost * torch.clamp(e, 0, 1))
    else:
        w_edge = torch.ones_like(x)

    # --- 3. Mask Handling ---
    if mask is not None:
        w = mask * w_edge
    else:
        w = w_edge

    # --- 4. Base Intensity Loss ---
    diff = x_hat - x
    
    if mode == "elastic":
        l1 = (w * diff.abs()).mean()
        l2 = (w * diff.pow(2)).mean()
        base = (alpha * l1 + (1.0 - alpha) * l2)

    elif mode == "huber":
        abs_r = diff.abs()
        huber = torch.where(abs_r <= delta, 0.5 * diff.pow(2), delta * (abs_r - 0.5 * delta))
        base = (w * huber).mean()

    elif mode == "charbonnier":
        r2 = (w * diff).pow(2)
        base = (torch.sqrt(r2 + eps*eps)).mean()

    else:
        raise ValueError("mode must be one of {'elastic','huber','charbonnier'}")

    # --- 5. Gradient Loss ---
    grad_loss = torch.tensor(0.0, device=x.device)
    
    if use_grad:
        grads_hat = compute_gradients(x_hat, spacing)
        
        # Sum absolute differences of all gradient components (dx, dy, [dz])
        grad_diff_sum = 0
        for gx, gh in zip(grads_x, grads_hat):
            grad_diff_sum += (w * (gh - gx).abs()).mean()
            
        grad_loss = grad_diff_sum
        recon_loss = base + grad_weight * grad_loss
    else:
        recon_loss = base

    # --- 6. SSIM Loss ---
    ssim_val = torch.tensor(0.0, device=x.device)
    if use_ssim and ssim_module is not None:
        # Note: Ensure your ssim_module matches the input dimension!
        # Usually 2D SSIM expects 4D input, 3D SSIM expects 5D.
        ssim_val = ssim_module(x_hat, x)
        recon_loss = recon_loss + ssim_weight * ssim_val

    # --- 7. KL Divergence ---
    # Clamp logvar for numerical stability
    logvar = torch.clamp(logvar, *clamp_logvar)

    # Standard Normal KL: -0.5 * sum(1 + log(var) - mu^2 - var)
    kl_element = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp())
    
    # Adaptive Mean Reduction based on Dimensions
    # We want to sum over channel/spatial dims but usually we return a mean scalar per batch or total mean.
    # Your original code reduced spatial dims first, then total mean.
    
    if is_3d:
        # (B, Z, D, H, W) -> reduce D, H, W -> (B, Z) -> mean
        spatial_dims = (2, 3, 4)
    else:
        # (B, Z, H, W) -> reduce H, W -> (B, Z) -> mean
        spatial_dims = (2, 3)
        
    kl = kl_element.mean(dim=spatial_dims).mean()

    # --- 8. Total Loss & Metrics ---
    total_loss = recon_loss + beta * torch.abs(C_t - kl)
    
    # Simple PSNR for monitoring (assumes dynamic range is approx 2.0 because of [-1, 1])
    mse = F.mse_loss(x_hat, x)
    psnr_val = 10 * torch.log10((2.0 ** 2) / (mse + 1e-10))

    return total_loss, recon_loss, kl, base, ssim_val, grad_loss, psnr_val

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


