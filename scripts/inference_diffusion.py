import os, sys
import json
import torch
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from torch.utils.data import DataLoader

# Project imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.pathology.config import get_cfg
from src.pathology.data import ToothNPYDataset
from src.pathology.models import GaussianDiffusion, UNet3D_Eps
from src.pathology.utils import (
    evaluate_anomaly_detection,
    sanitize_json,
    ensure_dir,
    set_seed,
    UncertaintyEstimator
)

# Monai Imports
from monai.transforms import Compose, RandAffineD, RandFlipD, RandGaussianNoiseD, RandAdjustContrastD, RandScaleIntensityD, RandShiftIntensityD


def load_model_from_checkpoint(checkpoint_path, device, config):
    """
    Rebuilds the model and loads weights from a checkpoint.
    """
    print(f"[Inference] Loading model from {checkpoint_path}...")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    
    # Reconstruct Model Architecture
    # We use the config passed in (which should match training config ideally)
    # or defaults if not fully specified.
    unet = UNet3D_Eps(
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

def main():
    # 1. Configuration
    # We use get_cfg but we might need to override some defaults with arguments
    # specifically for inference (like checkpoint path).
    # Ideally, save_dir/plots_dir should be set to an inference output folder.
    args = get_cfg(mode="inference")
    
    set_seed()

    checkpoint_path = args.checkpoint

    # Override plots dir for inference results 
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Inference] Using device: {device}")

    # 2. Load Data
    # We need Healthy Val/Test and Pathological Test sets
    print("[Data] Initializing Datasets...")
    
    # Healthy Test
    healthy_test_dataset = ToothNPYDataset(
        args.data_root, args.mask_root, 
        shape=args.shape, 
        split='test', 
        val_ratio=0.15,
        test_ratio=0.15,
        healthy=True 
    )
    
    # Pathological Test
    pathology_test_dataset = ToothNPYDataset(
        args.data_root, args.mask_root,
        shape=args.shape,
        split='test',
        val_ratio=0.15,
        test_ratio=0.15,
        healthy=False 
    )

    print(f"Healthy Test Size: {len(healthy_test_dataset)}")
    print(f"Pathology Test Size: {len(pathology_test_dataset)}")

    healthy_loader = DataLoader(
        healthy_test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True
    )
    
    pathology_loader = DataLoader(
        pathology_test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True
    )

    # 3. Load Model
    model = load_model_from_checkpoint(checkpoint_path, device, args)

    # 4. Optimal t* Selection
    # If t* is not provided, we can find it using a small subset of validation data
    # OR we can iterate over a range and report metrics for all.
    # Let's do a search or use a default.
    
    t_star_search_range = [100, 200, 300, 400, 500]
    print(f"[Inference] Searching for optimal t* in {t_star_search_range}...")
    
    # We need a healthy VALIDATION set for t* search to avoid overfitting to test
    # But here for inference script, we might just use the healthy test set if that's all we have,
    # or load the val set. Let's load the val set briefly.
    healthy_val_dataset = ToothNPYDataset(
        args.data_root, args.mask_root, 
        shape=args.shape, 
        split='val', 
        val_ratio=0.15, 
        test_ratio=0.15, 
        healthy=True 
    )
    healthy_val_loader = DataLoader(
        healthy_val_dataset, 
        batch_size=args.batch_size, 
        shuffle=False, 
        num_workers=args.num_workers
    )


    
    # Use a subset of pathology data for t* search to avoid peeking too much? 
    # Typically t* is hyperparameters tuning, so it should be done on Val.
    # But we only have one pathological split. Let's use the full pathology loader for search 
    # (assuming this is final evaluation).
    
    #best_t, _ = find_optimal_t_star(
    #    model, 
    #    healthy_val_loader, 
    #    pathology_loader, 
    #    device, 
    #    args, 
    #    t_range=t_star_search_range,
    #    n_samples=200 # Limit samples for speed
    #)
    
    best_t = getattr(args, 't_star', None)
    if best_t is None:
        print("Could not find optimal t*, defaulting to 250")
        best_t = 250
    else:
        print(f"[Inference] Selected optimal t* = {best_t}")

    # 5. Full Evaluation
    print(f"[Inference] Running full evaluation at t*={best_t}...")
    
    # Use args.eval_samples to control how many samples to evaluate (or None for all)
    # Create a config override if needed
    args.eval_samples = getattr(args, "eval_samples", None) # Evaluate all
    ensure_dir(args.output_dir)
    uncertainty_estimator = UncertaintyEstimator(n_samples=50)

    results = evaluate_anomaly_detection(
        model,
        healthy_val_loader,
        healthy_loader, # Healthy Test
        pathology_loader, # Pathology Test
        device,
        args,
        best_t,
        uncertainty_estimator=uncertainty_estimator if args.use_uncertainty else None
    )

    # 6. Save Results
    results_path = os.path.join(args.output_dir, "final_metrics.json")
    with open(results_path, "w") as f:
        json.dump(sanitize_json(results), f, indent=4)
    
    print(f"[Inference] Complete. Results saved to {results_path}")
    print(f"AUROC: {results['metrics']['auroc']:.4f}")
    print(f"AUPRC: {results['metrics']['auprc']:.4f}")


if __name__ == "__main__":
    main()