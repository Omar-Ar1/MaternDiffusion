import os
import sys
import json
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from torch.utils.data import DataLoader, TensorDataset
from torch.amp import autocast
from scipy import linalg
from PIL import Image

# Project imports
from pathology.config import get_cfg
from pathology.data import ToothNPYDataset
from pathology.models import GaussianDiffusion, UNet3D_Eps
from pathology.utils import (
    evaluate_anomaly_detection,
    sanitize_json,
    ensure_dir,
    set_seed,
    UncertaintyEstimator,
    parse_batch,
)

# Vision imports
import timm
from timm.data import resolve_data_config, create_transform

# -----------------------------------------------------------------------------
# 1. New DINOv3 Volume Encoder with 2.5D Montage & Residual Sampling
# -----------------------------------------------------------------------------

class DINOv3VolumeEncoder(nn.Module):
    """
    Wraps a DINOv3 2D ViT and turns a (B, 1, D, H, W) volume batch into
    a (B, F) feature batch by creating 2.5D Montages (Axial+Coronal+Sagittal).
    
    Strategies:
      - If 'originals' are provided: Uses Residual-Guided sampling (focuses on errors).
      - If 'originals' are None: Uses Random sampling (for reference distribution).
      - Aggregation: Uses Max Pooling (MIL) to capture anomalies strongly.
    """

    def __init__(self, model_name: str, device: torch.device, num_montages: int = 8, slice_size: int = 64):
        super().__init__()
        self.device = device
        self.num_montages = num_montages
        self.slice_size = slice_size  # Size of each sub-slice in the montage

        # Load DINOv3 backbone
        print(f"[DINOv3] Initializing backbone: {model_name}")
        self.backbone = timm.create_model(
            model_name,
            pretrained=True,
            num_classes=0,  # Return global pooled features
        ).to(device)
        self.backbone.eval()

        # Resolve transform (we will apply this to the final montage)
        # Note: We use pretrained_cfg if available, else resolve directly
        try:
            data_cfg = resolve_data_config(self.backbone.pretrained_cfg, model=self.backbone)
        except AttributeError:
            data_cfg = resolve_data_config({}, model=self.backbone)
            
        self.transform = create_transform(**data_cfg, is_training=False)

    @torch.no_grad()
    def encode_volume_batch(self, volumes: torch.Tensor, originals: torch.Tensor = None) -> torch.Tensor:
        """
        volumes:   (B, 1, D, H, W) -> The Reconstructed volumes (0-1 range)
        originals: (B, 1, D, H, W) -> [Optional] The Input Pathological volumes (0-1 range)
                                      If provided, calculating residuals for sampling.
        
        returns:   (B, F) Feature vectors
        """
        B, C, D, H, W = volumes.shape
        assert C == 1, f"Expected 1 channel, got {C}"

        feats_batch = []

        for b in range(B):
            vol = volumes[b, 0]  # (D, H, W)
            orig = originals[b, 0] if originals is not None else None

            # --- Step 1: Determine 'Interest Points' (D, H, W) ---
            points = self._get_interest_points(vol, orig, D, H, W)

            # --- Step 2: Create and Encode Montages ---
            montage_feats = []
            
            for (d_idx, h_idx, w_idx) in points:
                # Create the 2.5D image from this center point
                montage_img = self._create_montage(vol, d_idx, h_idx, w_idx)
                
                # Transform and Encode
                inp = self.transform(montage_img).unsqueeze(0).to(self.device)
                feat = self.backbone(inp) # (1, F)
                montage_feats.append(feat.squeeze(0))

            montage_feats = torch.stack(montage_feats, dim=0) # (num_montages, F)

            # --- Step 3: Aggregation (Max Pooling) ---
            # We use Max Pooling here because if *any* montage shows a pathology/artifact,
            # that feature should define the quality of the volume.
            vol_feat = torch.max(montage_feats, dim=0)[0] 
            
            feats_batch.append(vol_feat)

        return torch.stack(feats_batch, dim=0)

    def _get_interest_points(self, vol, orig, D, H, W):
        """
        Returns list of (d, h, w) tuples.
        If orig is present, finds locations of max error.
        If orig is None, returns random locations.
        """
        points = []

        if orig is not None:
            # --- Residual-Guided Strategy ---
            # Calculate difference map
            diff = torch.abs(vol - orig)
            
            # 1. Score depth slices by sum of errors
            slice_scores = diff.sum(dim=(1, 2)) # (D,)
            
            # 2. Pick top-k depth indices
            k = min(self.num_montages, D)
            _, top_d_idxs = torch.topk(slice_scores, k=k)
            
            for d_idx in top_d_idxs:
                d = d_idx.item()
                # 3. Find the (h, w) of the max error pixel within this slice
                slice_2d = diff[d]
                # Find flat index of max
                max_idx = torch.argmax(slice_2d)
                h = (max_idx // W).item()
                w = (max_idx % W).item()
                points.append((d, h, w))
                
            # Fallback if D < num_montages
            while len(points) < self.num_montages:
                 points.append((
                     np.random.randint(0, D), 
                     np.random.randint(0, H), 
                     np.random.randint(0, W)
                 ))
        else:
            # --- Random Strategy (for Reference/Healthy distribution) ---
            # We pick random points so the FID compares "Worst Case Reconstruction" 
            # vs "Average Case Real Reality".
            for _ in range(self.num_montages):
                points.append((
                    np.random.randint(0, D),
                    np.random.randint(0, H),
                    np.random.randint(0, W)
                ))
                
        return points

    def _create_montage(self, vol, d, h, w):
        """
        Extracts Axial, Coronal, and Sagittal slices centered at (d,h,w).
        Resizes them to square (self.slice_size) and stitches side-by-side.
        """
        # Extract slices (ensure they are 2D)
        # Axial: (H, W) at depth d
        axial = vol[d, :, :] 
        
        # Coronal: (D, W) at height h
        coronal = vol[:, h, :] 
        
        # Sagittal: (D, H) at width w
        sagittal = vol[:, :, w]

        # Helper to process slice -> PIL
        def process_slice(tensor_slice):
            arr = (tensor_slice.cpu().numpy() + 1) / 2.0  # Normalize to [0,1]
            # Assume roughly [0,1], clip to be safe
            arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
            img = Image.fromarray(arr, mode='L').convert("RGB")
            # Resize to fixed square
            return img.resize((self.slice_size, self.slice_size), resample=Image.BICUBIC)

        img_a = process_slice(axial)
        img_c = process_slice(coronal)
        img_s = process_slice(sagittal)

        # Create Montage Canvas: (Width = 3*size, Height = size)
        montage = Image.new("RGB", (self.slice_size * 3, self.slice_size))
        montage.paste(img_a, (0, 0))                 # Left: Axial
        montage.paste(img_c, (self.slice_size, 0))     # Middle: Coronal
        montage.paste(img_s, (self.slice_size * 2, 0)) # Right: Sagittal

        return montage


# -----------------------------------------------------------------------------
# 2. FID Calculator utilizing the new strategies
# -----------------------------------------------------------------------------

class FID3DCalculator:
    """
    FID calculator that operates on 3D volumes by encoding them with a
    DINOv3VolumeEncoder and computing the Frechet distance.
    """

    def __init__(self, volume_encoder: DINOv3VolumeEncoder, device: torch.device):
        self.encoder = volume_encoder
        self.device = device

    @staticmethod
    def _frechet_distance(mu1, sigma1, mu2, sigma2, eps=1e-6):
        mu1 = np.atleast_1d(mu1)
        mu2 = np.atleast_1d(mu2)
        sigma1 = np.atleast_2d(sigma1)
        sigma2 = np.atleast_2d(sigma2)

        assert mu1.shape == mu2.shape, "Means have different shapes"
        assert sigma1.shape == sigma2.shape, "Covariances have different shapes"

        diff = mu1 - mu2

        covmean, _ = linalg.sqrtm(sigma1.dot(sigma2), disp=False)

        if not np.isfinite(covmean).all():
            print("FID: singular product; adding eps to diagonal of covariances")
            offset = np.eye(sigma1.shape[0]) * eps
            covmean = linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))

        if np.iscomplexobj(covmean):
            if not np.allclose(np.diagonal(covmean).imag, 0, atol=1e-3):
                m = np.max(np.abs(covmean.imag))
                raise ValueError(f"Imaginary component in covmean: {m}")
            covmean = covmean.real

        tr_covmean = np.trace(covmean)

        fid = (
            diff.dot(diff)
            + np.trace(sigma1)
            + np.trace(sigma2)
            - 2.0 * tr_covmean
        )
        return float(fid)

    @torch.no_grad()
    def _get_features(self, volumes: torch.Tensor, originals: torch.Tensor = None, batch_size: int = 4) -> np.ndarray:
        """
        volumes: (N, 1, D, H, W)
        originals: Optional (N, 1, D, H, W) for residual sampling
        returns: (N, F) numpy
        """
        # Create a temp dataset to handle batching if N is large
        if originals is not None:
            dataset = TensorDataset(volumes, originals)
        else:
            dataset = TensorDataset(volumes)
            
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

        all_feats = []

        for batch in loader:
            batch_vols = batch[0].to(self.device)
            batch_orig = batch[1].to(self.device) if originals is not None else None
            
            # Pass to encoder
            feats = self.encoder.encode_volume_batch(batch_vols, originals=batch_orig)
            all_feats.append(feats.cpu().numpy())

        return np.concatenate(all_feats, axis=0)

    def compute_fid(
        self,
        real_volumes: torch.Tensor,
        fake_volumes: torch.Tensor,
        batch_size: int = 4,
    ) -> float:
        """
        real_volumes: (N, 1, D, H, W) -> The 'Target' distribution (Real Healthy).
        fake_volumes: (N, 1, D, H, W) -> The 'Generated' distribution (Reconstructed).
        
        NOTE: For the 'fake_volumes', we effectively want to know:
        "Do the parts I changed look like real tissue?"
        
        To support the Residual Strategy, we need the Original Inputs that created 
        the fake_volumes. 
        
        However, in standard FID usage (Set A vs Set B), we might not have pairs.
        In this specific implementation called by 'compute_fid_wrapper' below, 
        'real_volumes' ARE the inputs (Input Batch), and 'fake_volumes' are the Outputs.
        
        Therefore:
        1. We treat 'real_volumes' as the ORIGINALS for the fake set (to find residuals).
        2. We treat 'real_volumes' as the REFERENCE set (to build the "Real" statistics).
           But for the Reference statistics, we must use RANDOM sampling (originals=None), 
           otherwise we are biasing the ground truth to only look at specific regions.
        """
        
        # 1. Encode "Real" Distribution (The Reference)
        # Use Random Sampling (originals=None) to get a general idea of "What real tissue looks like"
        print("Encoding real volumes (Random Sampling)...")
        feat_real = self._get_features(real_volumes, originals=None, batch_size=batch_size)

        # 2. Encode "Fake" Distribution (The Reconstructions)
        # Use Residual Sampling (originals=real_volumes) to focus on "Did I heal the pathology?"
        # We assume real_volumes matches fake_volumes index-wise (which is true in your loop).
        print("Encoding reconstructed volumes (Residual-Guided Sampling)...")
        feat_fake = self._get_features(fake_volumes, originals=real_volumes, batch_size=batch_size)

        mu_real = np.mean(feat_real, axis=0)
        sigma_real = np.cov(feat_real, rowvar=False)

        mu_fake = np.mean(feat_fake, axis=0)
        sigma_fake = np.cov(feat_fake, rowvar=False)

        fid = self._frechet_distance(mu_real, sigma_real, mu_fake, sigma_fake)
        return fid


# -----------------------------------------------------------------------------
# 3. Main Execution
# -----------------------------------------------------------------------------

def load_model_from_checkpoint(checkpoint_path, device, config):
    print(f"[Inference] Loading model from {checkpoint_path}...")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    unet = UNet3D_Eps(
        in_ch=1,
        base=getattr(config, "base", 64),
        ch_mult=(1, 2, 4, 4),
        mid_attn=True,
        time_dim=256,
    ).to(device)

    diffusion = GaussianDiffusion(
        unet,
        args=config,
        device=device,
    ).to(device)

    # State Dict Loading Logic...
    if "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
        new_state_dict = {}
        for k, v in state_dict.items():
            if k.startswith("model."):
                new_state_dict[k[6:]] = v
            else:
                new_state_dict[k] = v

        if "ema_shadow" in checkpoint:
            print("[Inference] Found EMA weights. Loading EMA shadow...")
            ema_dict = checkpoint["ema_shadow"]
            model_dict = diffusion.model.state_dict()
            # Filter keys
            ema_dict = {k: v for k, v in ema_dict.items() if k in model_dict}
            model_dict.update(ema_dict)
            diffusion.model.load_state_dict(model_dict)
        else:
            print("[Inference] No EMA weights. Loading standard weights.")
            diffusion.model.load_state_dict(new_state_dict)

    elif "model_state_dict" in checkpoint:
        diffusion.model.load_state_dict(checkpoint["model_state_dict"])
        if "ema_shadow" in checkpoint:
            print("[Inference] Loading EMA weights from manual checkpoint...")
            diffusion.model.load_state_dict(checkpoint["ema_shadow"], strict=False)

    else:
        diffusion.model.load_state_dict(checkpoint)

    diffusion.model.eval()
    return diffusion

def compute_fid_wrapper(real_loader, model, fid_calculator, best_t=250, device="cuda"):
    """
    Wrapper to iterate loader, generate recons, and pass to class calculator.
    """
    # Generate reconstructions and store both real + fake volumes
    real_volumes = []
    recon_volumes = []

    print("[Inference] Generating reconstructions...")
    for batch in tqdm(real_loader, desc="Generating Reconstructions"):
        volume, mask, tooth_id, _ = parse_batch(batch, device=device)  # volume: (B,1,D,H,W)
        volume = volume.to(device)
        if tooth_id is not None:
            tooth_id = tooth_id.to(device)

        with torch.no_grad():
            with autocast(device_type="cuda", enabled=True, dtype=torch.bfloat16):
                x_recon = model.ddim_sample(
                    shape=volume.shape, 
                    x_t=volume, 
                    device=device, 
                    tooth_id=tooth_id, 
                    start_t=best_t, 
                    ddim_steps=max(1, best_t // 5)
                )

        real_volumes.append(volume.cpu())
        recon_volumes.append(x_recon.cpu())

    real_volumes = torch.cat(real_volumes, dim=0)   # (N,1,D,H,W)
    recon_volumes = torch.cat(recon_volumes, dim=0) # (N,1,D,H,W)

    print(f"[Inference] Collected {real_volumes.shape[0]} volumes pairs.")

    print("[FID] Computing 3D FID in DINOv3 feature space...")
    fid_score = fid_calculator.compute_fid(
        real_volumes=real_volumes,
        fake_volumes=recon_volumes,
        batch_size=4,
    )
    return fid_score

def main():
    args = get_cfg(mode="inference")
    set_seed()

    checkpoint_path = args.checkpoint
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Inference] Using device: {device}")

    # Data
    print("[Data] Initializing datasets...")

    healthy_test_dataset = ToothNPYDataset(
        args.data_root,
        args.mask_root,
        shape=args.shape,
        split="test",
        val_ratio=0.15,
        test_ratio=0.15,
        healthy=True,
    )

    healthy_loader = DataLoader(
        healthy_test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    pathology_dataset = ToothNPYDataset(
        args.data_root,
        args.mask_root,
        shape=args.shape,
        split="val",
        val_ratio=0.15,
        test_ratio=0.15,
        healthy=False,
    )
    pathology_loader = DataLoader(
        pathology_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    # Model
    model = load_model_from_checkpoint(checkpoint_path, device, args)

    # t*
    best_t = getattr(args, "t_star", 250)
    print(f"[Inference] Using t* = {best_t}")

    ensure_dir(args.output_dir)

    # DINOv3 encoder setup
    dinov3_model_name = "vit_base_patch16_dinov3.lvd1689m"
    # Note: num_montages=8 replaces num_slices. 
    # slice_size=224 is standard for ViT, but we create a 3x wide image.
    volume_encoder = DINOv3VolumeEncoder(
        model_name=dinov3_model_name,
        device=device,
        num_montages=8, 
        slice_size=64 
    )

    fid_calculator = FID3DCalculator(volume_encoder=volume_encoder, device=device)

    # 1. Healthy Data (Reconstruction Fidelity)
    print("\n--- Processing Healthy Data ---")
    fid_score = compute_fid_wrapper(
        real_loader=healthy_loader,
        model=model,
        fid_calculator=fid_calculator,
        device=device,
        best_t=best_t,
    )
    print(f"[FID] Healthy Data (DINOv3 2.5D Montage): {fid_score:.4f}")

    # 2. Pathological Data (Healing Fidelity)
    print("\n--- Processing Pathological Data ---")
    fid_score = compute_fid_wrapper(
        real_loader=pathology_loader,
        model=model,
        fid_calculator=fid_calculator,
        device=device,
        best_t=best_t,
    )
    print(f"[FID] Pathological Data (DINOv3 2.5D Montage): {fid_score:.4f}")

if __name__ == "__main__":
    main()