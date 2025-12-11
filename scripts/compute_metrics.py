import os, sys
import json
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from torch.utils.data import DataLoader, TensorDataset
from torch.amp import autocast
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

# Monai Imports (not used below but you had them; keep if needed elsewhere)
from monai.transforms import (
    Compose,
    RandAffineD,
    RandFlipD,
    RandGaussianNoiseD,
    RandAdjustContrastD,
    RandScaleIntensityD,
    RandShiftIntensityD,
)

from scipy import linalg

# DINOv3 / vision imports
import timm
from timm.data import resolve_model_data_config, create_transform, resolve_data_config
from PIL import Image



class DINOv3VolumeEncoder(nn.Module):
    """
    Wraps a DINOv3 2D ViT and turns a (B, 1, D, H, W) volume batch into
    a (B, F) feature batch by creating 2.5D Montages (Axial+Coronal+Sagittal).
    
    Strategies:
      - If 'originals' are provided: Uses Residual-Guided sampling (focuses on errors).
      - If 'originals' are None: Uses Random sampling (for reference distribution).
      - Aggregation: Uses Max Pooling (MIL) to capture anomalies strongly.
    """

    def __init__(self, model_name: str, device: torch.device, num_montages: int = 8, slice_size: int = 224):
        super().__init__()
        self.device = device
        self.num_montages = num_montages
        self.slice_size = slice_size  # Size of each sub-slice in the montage

        # Load DINOv3 backbone
        self.backbone = timm.create_model(
            model_name,
            pretrained=True,
            num_classes=0,  # Return global pooled features
        ).to(device)
        self.backbone.eval()

        # Resolve transform (we will apply this to the final montage)
        data_cfg = resolve_data_config(self.backbone.pretrained_cfg, model=self.backbone)
        self.transform = create_transform(**data_cfg, is_training=False)

    @torch.no_grad()
    def encode_volume_batch(self, volumes: torch.Tensor, originals: torch.Tensor = None) -> torch.Tensor:
        """
        volumes:   (B, 1, D, H, W) -> The Reconstructed volumes (0-1 range)
        originals: (B, 1, D, H, W) -> [Optional] The Input Pathological volumes (0-1 range)
        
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
            # If D is small, we might pick the same slice multiple times or all slices
            k = min(self.num_montages, D)
            _, top_d_idxs = torch.topk(slice_scores, k=k)
            
            for d_idx in top_d_idxs:
                d = d_idx.item()
                # 3. Find the (h, w) of the max error pixel within this slice
                # Flatten the 2D slice to find argmax
                slice_2d = diff[d]
                max_idx = torch.argmax(slice_2d)
                h = (max_idx // W).item()
                w = (max_idx % W).item()
                points.append((d, h, w))
                
            # If we requested more montages than we have depth slices (rare), fill with random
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
        # Extract slices (keep as float tensors for now)
        # Axial: (H, W)
        axial = vol[d, :, :] 
        
        # Coronal: (D, W) -> Transpose to (W, D) or keep? 
        # Usually medical volumes are (D, H, W). Coronal is usually (D, W).
        # We need to ensure upright orientation. Often D is 'up-down' in tensor 
        # but in viewing, D is depth. Let's just grab raw planes.
        coronal = vol[:, h, :] 
        
        # Sagittal: (D, H)
        sagittal = vol[:, :, w]

        # Helper to process slice -> PIL
        def process_slice(tensor_slice):
            arr = tensor_slice.cpu().numpy()
            # Clip and Scale
            arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
            img = Image.fromarray(arr, mode='L').convert("RGB")
            # Resize to fixed square square
            return img.resize((self.slice_size, self.slice_size), resample=Image.BICUBIC)

        img_a = process_slice(axial)
        img_c = process_slice(coronal)
        img_s = process_slice(sagittal)

        # Create Montage Canvas: (Height, Width*3)
        montage = Image.new("RGB", (self.slice_size * 3, self.slice_size))
        montage.paste(img_a, (0, 0))
        montage.paste(img_c, (self.slice_size, 0))
        montage.paste(img_s, (self.slice_size * 2, 0))

        return montage

class FID3DCalculator:
    """
    FID calculator that operates on 3D volumes by encoding them with a
    DINOv3VolumeEncoder and computing the Frechet distance between
    the feature distributions of real vs fake volumes.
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
            print(
                "FID: singular product; adding eps to diagonal of covariances for stability"
            )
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
    def _get_features(self, volumes: torch.Tensor, batch_size: int = 4) -> np.ndarray:
        """
        volumes: (N, 1, D, H, W)
        returns: (N, F) numpy
        """
        dataset = TensorDataset(volumes)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

        all_feats = []

        for (batch_vols,) in loader:
            batch_vols = batch_vols.to(self.device)
            feats = self.encoder.encode_volume_batch(batch_vols)  # (B, F)
            all_feats.append(feats.cpu().numpy())

        return np.concatenate(all_feats, axis=0)

    def compute_fid(
        self,
        real_volumes: torch.Tensor,
        fake_volumes: torch.Tensor,
        batch_size: int = 4,
    ) -> float:
        """
        real_volumes, fake_volumes: (N, 1, D, H, W)
        """
        assert (
            real_volumes.ndim == 5 and fake_volumes.ndim == 5
        ), "Expected 5D tensors (N,1,D,H,W)"

        print("Encoding real volumes with DINOv3...")
        feat_real = self._get_features(real_volumes, batch_size=batch_size)

        print("Encoding fake/reconstructed volumes with DINOv3...")
        feat_fake = self._get_features(fake_volumes, batch_size=batch_size)

        mu_real = np.mean(feat_real, axis=0)
        sigma_real = np.cov(feat_real, rowvar=False)

        mu_fake = np.mean(feat_fake, axis=0)
        sigma_fake = np.cov(feat_fake, rowvar=False)

        fid = self._frechet_distance(mu_real, sigma_real, mu_fake, sigma_fake)
        return fid


def load_model_from_checkpoint(checkpoint_path, device, config):
    """
    Rebuilds the model and loads weights from a checkpoint.
    """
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

    if "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
        new_state_dict = {}
        for k, v in state_dict.items():
            if k.startswith("model."):
                new_state_dict[k[6:]] = v
            else:
                new_state_dict[k] = v

        if "ema_shadow" in checkpoint:
            print("[Inference] Found EMA weights in checkpoint. Loading EMA shadow...")
            ema_dict = checkpoint["ema_shadow"]
            model_dict = diffusion.model.state_dict()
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

def compute_fid(real_loader, model, fid_calculator, best_t=250, device="cuda"):

    # Generate reconstructions and store both real + fake volumes
    real_volumes = []
    recon_volumes = []

    print("[Inference] Generating reconstructions on healthy test set...")
    for batch in tqdm(real_loader, desc="Generating Reconstructions"):
        volume, mask, tooth_id, _ = parse_batch(batch, device=device)  # volume: (B,1,D,H,W)
        volume = volume.to(device)
        mask = mask.to(device) if mask is not None else None
        if tooth_id is not None:
            tooth_id = tooth_id.to(device)

        with torch.no_grad():
            with autocast(device_type="cuda", enabled=True, dtype=torch.bfloat16):
                x_recon = model.ddim_sample(
                    shape=volume.shape, x_t=volume, device=device, tooth_id=tooth_id, start_t=best_t, ddim_steps=max(1, best_t // 5)
                )  # (B,1,D,H,W)

        real_volumes.append(volume.cpu())
        recon_volumes.append(x_recon.cpu())

    real_volumes = torch.cat(real_volumes, dim=0)  # (N,1,D,H,W)
    recon_volumes = torch.cat(recon_volumes, dim=0)  # (N,1,D,H,W)

    print(f"[Inference] Collected {real_volumes.shape[0]} real volumes and "
          f"{recon_volumes.shape[0]} recon volumes for FID.")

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

    # (Optional) healthy val dataset for t* search if you actually implement it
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
    print("[Inference] Loading model from {checkpoint_path}...")
    model = load_model_from_checkpoint(checkpoint_path, device, args)

    # t*
    best_t = getattr(args, "t_star", None)
    if best_t is None:
        print("[Inference] t* not found in args, defaulting to 250")
        best_t = 250
    else:
        print(f"[Inference] Using t* = {best_t}")

    ensure_dir(args.output_dir)
    args.eval_samples = getattr(args, "eval_samples", None)
    # DINOv3 encoder

    # You can switch to another DINOv3 backbone if you prefer
    dinov3_model_name = "vit_base_patch16_dinov3.lvd1689m"

    print(f"[DINOv3] Loading backbone '{dinov3_model_name}' via timm...")
    volume_encoder = DINOv3VolumeEncoder(
        model_name=dinov3_model_name,
        device=device,
        num_slices=8,  # change if you want more/fewer slices
    )

    fid_calculator = FID3DCalculator(volume_encoder=volume_encoder, device=device)


    fid_score = compute_fid(
        real_loader=healthy_loader,
        model=model,
        fid_calculator=fid_calculator,
        device=device,
        best_t=best_t,
    )

    print(f"[FID] 3D FID for Healthy Data (DINOv3, slice-averaged per volume): {fid_score:.4f}")

    fid_score = compute_fid(
        real_loader=pathology_loader,
        model=model,
        fid_calculator=fid_calculator,
        device=device,
        best_t=best_t,
    )

    print(f"[FID] 3D FID for Pathological Data (DINOv3, slice-averaged per volume): {fid_score:.4f}")

if __name__ == "__main__":
    print('Starting FID computation script...')
    main()
