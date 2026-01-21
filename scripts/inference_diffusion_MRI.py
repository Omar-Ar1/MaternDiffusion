import os, sys
import json
import torch
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from torch.utils.data import DataLoader
import torch.nn.functional as F

# Project imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.pathology.config import get_cfg
from src.pathology.data import MRIDataset, AnomalousMRIDataset
from src.pathology.models import GaussianDiffusion, UNet2D_Eps
from src.pathology.utils import (
    evaluate_anomaly_detection,
    sanitize_json,
    ensure_dir,
    set_seed,
    UncertaintyEstimator
)

from torch.amp import autocast
# Monai Imports
from monai.transforms import Compose, RandAffineD, RandFlipD, RandGaussianNoiseD, RandAdjustContrastD, RandScaleIntensityD, RandShiftIntensityD

import matplotlib.pyplot as plt

from sklearn.metrics import roc_auc_score, average_precision_score

def load_model_from_checkpoint(checkpoint_path, device, config):
    """
    Rebuilds the model and loads weights from a checkpoint.
    """
    print(f"[Inference] Loading model from {checkpoint_path}...")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    
    # Reconstruct Model Architecture
    # We use the config passed in (which should match training config ideally)
    # or defaults if not fully specified.
    unet = UNet2D_Eps(
        in_ch=1,
        base=getattr(config, 'base', 64),
        ch_mult=(1, 2, 4, 4),
        mid_attn=True,
        time_dim=256
    ).to(device)
    
    diffusion = GaussianDiffusion(
        unet,
        args=config,
        device=device
    ).to(device)

    # Load Weights
    # Check if it's a Lightning checkpoint or a raw PyTorch checkpoint
    if 'state_dict' in checkpoint:
        # Lightning checkpoint
        state_dict = checkpoint['state_dict']
        # Remove 'model.' prefix if present (since we are loading into diffusion directly)
        new_state_dict = {}
        for k, v in state_dict.items():
            if k.startswith('model.'):
                new_state_dict[k[6:]] = v
            else:
                new_state_dict[k] = v
        
        # Handle EMA if present
        if 'ema_shadow' in checkpoint:
            print("[Inference] Found EMA weights in checkpoint. Loading EMA shadow params...")
            # EMA shadow keys usually match the model keys directly
            ema_dict = checkpoint['ema_shadow']
            # If ema keys don't match model keys (e.g. missing prefix), adjust here.
            # Assuming standard implementation where shadow keys match model.state_dict() keys.
            
            # We load EMA weights directly into the model for inference
            model_dict = diffusion.model.state_dict()
            # Filter out non-matching keys just in case
            ema_dict = {k: v for k, v in ema_dict.items() if k in model_dict}
            model_dict.update(ema_dict)
            diffusion.model.load_state_dict(model_dict)
        else:
            print("[Inference] No EMA weights found. Loading standard weights.")
            diffusion.model.load_state_dict(new_state_dict)
            
    elif 'model_state_dict' in checkpoint: 
        # Raw PyTorch checkpoint (from your old manual trainer)
        diffusion.model.load_state_dict(checkpoint['model_state_dict'])
        if 'ema_shadow' in checkpoint:
             print("[Inference] Loading EMA weights from manual checkpoint...")
             diffusion.model.load_state_dict(checkpoint['ema_shadow'], strict=False)
    else:
        # Try loading directly
        diffusion.model.load_state_dict(checkpoint)

    diffusion.model.eval()
    return diffusion


# --- Metric functions ---
def compute_dice(pred_mask: torch.Tensor, gt_mask: torch.Tensor, eps=1e-6):
    """
    pred_mask: [B,H,W] binary tensor
    gt_mask:   [B,H,W] binary tensor
    """
    intersection = (pred_mask * gt_mask).sum(dim=(1,2))
    union = pred_mask.sum(dim=(1,2)) + gt_mask.sum(dim=(1,2))
    dice = (2. * intersection + eps) / (union + eps)
    return dice.mean().item()

def compute_auroc(error_maps: torch.Tensor, gt_mask: torch.Tensor):
    scores = error_maps.detach().cpu().numpy().ravel()
    labels = gt_mask.detach().cpu().numpy().astype(np.uint8).ravel()
    if labels.sum() == 0:
        return float('nan')
    return roc_auc_score(labels, scores)

def compute_auprc(error_maps: torch.Tensor, gt_mask: torch.Tensor):
    scores = error_maps.detach().cpu().numpy().ravel()
    labels = gt_mask.detach().cpu().numpy().astype(np.uint8).ravel()
    if labels.sum() == 0:
        return float('nan')
    return average_precision_score(labels, scores)

# --- Main inference ---
def main():
    # 1. Config
    args = get_cfg(mode="inference")
    set_seed()
    checkpoint_path = args.checkpoint
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ensure_dir(args.output_dir)
    print(f"[Inference] Using device: {device}")

    # 2. Data
    print("[Data] Initializing Datasets...")
    healthy_test_dataset = MRIDataset(root_dir="./data/mri_dataset/NFBS_Dataset", shape=args.shape, split="test", random_slice=False)
    #val_dataset = MRIDataset(root_dir="./data/mri_dataset/NFBS_Dataset", shape=args.shape, split="val", random_slice=False)

    pathology_test_dataset = AnomalousMRIDataset(root_dir="./data/mri_dataset/Tumour_Processed", shape=args.shape, slice_selection="iterateKnown")
    print(f"Healthy Test Size: {len(healthy_test_dataset)}")
    print(f"Pathology Test Size: {len(pathology_test_dataset)}")

    normal_loader = DataLoader(
        healthy_test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True
    )
    defect_loader = DataLoader(
        pathology_test_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True
    )

    # 3. Model
    model = load_model_from_checkpoint(checkpoint_path, device, args)

    t_star = getattr(args, 't_star', 150)


    # 4b. Inference on pathological test set
    dice_scores, aurocs, auprcs = [], [], []
    j = 0
    for x, gt_mask in defect_loader:
        print('Processing new pathological sample')
        x, gt_mask = x.squeeze(0).to(device), gt_mask.squeeze(0).to(device)
        bsz = x.size(0)

        args.noise_config['noise_batch_size'] = bsz
        model.reset_noise(args)

        t = torch.full((bsz,), t_star, device=device, dtype=torch.long)

        x_t, _ = model.q_sample(x, t)
        with autocast(device_type="cuda", enabled=True, dtype=torch.bfloat16):
            x_hat = model.ddim_sample(
                shape=x.shape, device=device, x_t=x_t,
                start_t=t_star, ddim_steps=max(1, t_star),
                score_field=False
            )

        error_maps = F.mse_loss(x_hat, x, reduction="none").squeeze(1)  # [B,H,W]

        # Threshold for Dice
        thresh = 0.5
        pred_mask = (error_maps > thresh).float()
        if j == 0:
            print("Error Maps: ", error_maps.min(), error_maps.max(), error_maps.mean())
            print('Ground Truth Mask Stats: ', gt_mask.min(), gt_mask.max(), gt_mask.mean())

        dice_scores.append(compute_dice(pred_mask.cpu(), gt_mask.squeeze(1).cpu()))
        aurocs.append(compute_auroc(error_maps.cpu(), gt_mask.squeeze(1).cpu()))
        auprcs.append(compute_auprc(error_maps.cpu(), gt_mask.squeeze(1).cpu()))
        print(f"Sample Dice: {dice_scores[-1]:.4f}, AUROC: {aurocs[-1]:.4f}, AUPRC: {auprcs[-1]:.4f}")
        print('Ended Processing new pathological sample')

        if j <= 3*bsz:
            for i in range(bsz):  # visualize a couple of samples
                fig, axs = plt.subplots(1, 4, figsize=(16, 12))

                # --- Axial plane (depth slice) ---
                axs[0].imshow(x[i,0].cpu(), cmap='gray'); axs[0].set_title("Original Axial")
                axs[1].imshow(x_hat[i,0].cpu(), cmap='gray'); axs[1].set_title("Reconstructed Axial")
                axs[2].imshow(pred_mask[i].cpu(), cmap='gray'); axs[2].set_title("Predicted Mask Axial")
                axs[3].imshow(gt_mask[i].squeeze(0).cpu(), cmap='gray'); axs[3].set_title("Ground Truth Axial")
                plt.tight_layout()
                plt.savefig(os.path.join(args.output_dir, f"inference_defect_sample_{j + i}.png"))
        j += bsz

    print('Ended Processing Pathological Samples Visualization')
    # 5. Aggregate metrics
    results = {
        "metrics": {
            "dice": float(np.nanmean(dice_scores)),
            "auroc": float(np.nanmean(aurocs)),
            "auprc": float(np.nanmean(auprcs))
        },
        "thresh": thresh
    }

    # 6. Save Results
    results_path = os.path.join(args.output_dir, "final_metrics.json")
    with open(results_path, "w") as f:
        json.dump(sanitize_json(results), f, indent=4)

    print(f"[Inference] Complete. Results saved to {results_path}")
    print(f"Dice:  {results['metrics']['dice']:.4f}")
    print(f"AUROC: {results['metrics']['auroc']:.4f}")
    print(f"AUPRC: {results['metrics']['auprc']:.4f}")

if __name__ == "__main__":
    main()

"""
    # 4. Inference on healthy test set
    j = 0
    for x, _ in normal_loader:
        x = x.to(device)
        bsz = x.size(0)
        t = torch.full((bsz,), t_star, device=device, dtype=torch.long)

        x_t, _ = model.q_sample(x, t)
        with autocast(device_type="cuda", enabled=True, dtype=torch.bfloat16):
            x_hat = model.ddim_sample(
                shape=x.shape, device=device, x_t=x_t,
                start_t=t_star, ddim_steps=max(1, t_star),
                score_field=False
            )

        error_maps = F.mse_loss(x_hat, x, reduction="none") # [B,H,W]
        print('Ended Processing Healthy Samples')
        # Visualize
        for i in range(bsz):
            fig, axs = plt.subplots(1, 3, figsize=(12, 4))
            axs[0].imshow(x[i, 0].cpu(), cmap='gray')
            axs[0].set_title("Original")
            axs[1].imshow(x_hat[i, 0].cpu(), cmap='gray')
            axs[1].set_title("Reconstructed")
            axs[2].imshow(error_maps[i, 0].cpu(), cmap='hot')
            axs[2].set_title("Error Map")

            plt.tight_layout()
            plt.savefig(os.path.join(args.output_dir, f"inference_normal_sample_{j + i}.png"))
        j += bsz

    print('Ended Processing Healthy Samples Visualization')

"""