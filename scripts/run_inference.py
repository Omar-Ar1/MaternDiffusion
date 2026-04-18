import os, sys
import json
import torch
import numpy as np
import matplotlib.pyplot as plt
import PIL.Image as Image
import io
from tqdm import tqdm
from torch.utils.data import DataLoader

# Project Imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.pathology.config import get_cfg
from src.pathology.factory import ModelFactory, DataFactory
from src.pathology.engine import DiffusionSystem
from src.pathology.utils import (
    evaluate_anomaly_detection,
    sanitize_json,
    ensure_dir,
    set_seed,
    UncertaintyEstimator
)

def main():
    # 1. Configuration
    args = get_cfg(mode="inference")
    set_seed(args.seed)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Inference] Using device: {device}")
    ensure_dir(args.output_dir)

    # 2. Data
    print(f"[Data] Initializing {args.dataset} DataModule...")
    dm = DataFactory.create_datamodule(args)
    dm.setup()
    
    # Loaders
    healthy_val_loader = dm.val_dataloader()
    healthy_test_loader = dm.test_dataloader()
    pathology_test_loader = dm.pathology_dataloader()

    # 3. Model
    print(f"[Model] Loading {args.model} checkpoint from {args.checkpoint}...")
    model = ModelFactory.load_from_checkpoint(args, args.checkpoint, device)


    
    # 4. Optimal t* Selection
    # Default t_star if not specified
    t_star = getattr(args, 't_star', None)
    if t_star is None:
        if args.dataset == "tooth":
            # Potentially run search
            # t_star, _ = find_optimal_t_star(model, healthy_val_loader, pathology_test_loader, device, args)
            t_star = 250
        else:
            t_star = 150 # Default for MRI/FakeData
    
    print(f"[Inference] Selected t* = {t_star}")


    
    # 5. Full Evaluation
    print(f"🚀 Starting evaluation on {args.dataset}...")
    
    uncertainty_estimator = None
    if args.use_uncertainty:
        uncertainty_estimator = UncertaintyEstimator(n_samples=getattr(args, 'unc_samples', 10))

    results = evaluate_anomaly_detection(
        model,
        healthy_val_loader,
        healthy_test_loader,
        pathology_test_loader,
        device,
        args,
        t_star=t_star,
        uncertainty_estimator=uncertainty_estimator
    )

    # 6. Save Results
    results_path = os.path.join(args.output_dir, "inference_results.json")
    with open(results_path, "w") as f:
        json.dump(sanitize_json(results), f, indent=4)
    
    print(f"✅ Inference completed. Results saved in {args.output_dir}")
    metrics = results['metrics']
    print(f"Sample-level AUROC: {metrics.get('auroc', 0.0):.4f}")
    print(f"Sample-level AUPRC: {metrics.get('auprc', 0.0):.4f}")
    
    if 'voxel_metrics' in metrics:
        vm = metrics['voxel_metrics']
        print("\nVoxel-level Metrics (Localization):")
        print(f"  Mean Dice:      {vm['mean_dice']:.4f}")
        print(f"  Mean IoU:       {vm['mean_iou']:.4f}")
        print(f"  Mean Precision: {vm['mean_precision']:.4f}")
        print(f"  Mean Recall:    {vm['mean_recall']:.4f}")

    if 'pathology_breakdown' in results and results['pathology_breakdown']:
        print("\nPathology Breakdown:")
        for path, vals in results['pathology_breakdown'].items():
            print(f"  {path}: AUROC={vals['auroc']:.4f} (Count={vals['count']})")

    if 'patient_wise' in metrics:
        pw = metrics['patient_wise']
        print(f"\n{'='*50}")
        print(f"Patient-Wise Metrics ({pw['anomaly_score']['n_patients']} patients):")
        print(f"  Mean Score:      {pw['anomaly_score']['mean']:.4f} ± {pw['anomaly_score']['std']:.4f}")
        print(f"  Score Variance:  {pw['anomaly_score']['variance']:.6f}")
        print(f"  Patient AUROC:   {pw.get('patient_auroc', 'N/A')}")
        if 'voxel_metrics' in pw:
            print(f"  Voxel Dice:      {pw['voxel_metrics']['dice']['mean']:.4f} ± {pw['voxel_metrics']['dice']['std']:.4f}")
            print(f"  Dice Variance:   {pw['voxel_metrics']['dice']['variance']:.6f}")
            print(f"  Voxel AUROC:     {pw['voxel_metrics']['auroc']['mean']:.4f} ± {pw['voxel_metrics']['auroc']['std']:.4f}")
        print(f"{'='*50}")

    # 7. Animated Trajectory GIFs
    if args.gif and args.model == "diffusion":
        print(f"\n🎬 Generating Trajectory GIFs for {args.gif_samples} samples...")
        generate_diffusion_gifs(model, pathology_test_loader, device, args, t_star=t_star)


def generate_diffusion_gifs(model, dataloader, device, args, t_star=None):
    """Generates animated GIFs of forward and backward diffusion using inference settings."""
    gif_dir = os.path.join(args.output_dir, "gifs")
    os.makedirs(gif_dir, exist_ok=True)
    
    # Get a batch of samples
    batch = next(iter(dataloader))
    x0 = batch[0][:args.gif_samples].to(device)
    tooth_id = batch[2][:args.gif_samples].to(device) if len(batch) > 2 else None
    
    # Identify diffusion model (inside the system module)
    diff = model

    for b in range(x0.shape[0]):
        sample_id = f"sample_{b}"
        if tooth_id is not None:
            sample_id = f"tooth_{int(tooth_id[b])}"
            
        print(f"  Processing {sample_id}...")
        
        # 1. Generate Trajectories
        # Forward (Noising) up to t_star
        q_traj = diff.q_sample_trajectory(x0[b:b+1], steps=args.gif_steps, max_t=t_star)
        
        # Backward (Denoising) using DDIM starting from t_star
        last_noisy = q_traj[:, -1]
        p_traj = diff.ddim_sample_trajectory(
            x0[b:b+1].shape, 
            device, 
            tooth_id=tooth_id[b:b+1] if tooth_id is not None else None, 
            x_t=last_noisy, 
            start_t=t_star,
            ddim_steps=args.gif_steps
        )
        
        # 2. Visualize and Save
        frames = []
        # Combine forward and backward
        full_traj = torch.cat([q_traj, p_traj], dim=1)[0] # (2*steps + 1, C, D, H, W) or (2*steps + 1, C, H, W)
        
        for t in range(full_traj.shape[0]):
            img = full_traj[t] # (C, D, H, W) or (C, H, W)
            
            plt.figure(figsize=(10, 5))
            plt.style.use('dark_background')
            
            if img.ndim == 4: # 3D Case
                d, h, w = img.shape[1:]
                axial = img[0, d//2].cpu().numpy()
                coronal = img[0, :, h//2].cpu().numpy()
                sagittal = img[0, :, :, w//2].cpu().numpy()
                row = np.concatenate([axial, coronal, sagittal], axis=1)
            else: # 2D Case
                row = img[0].cpu().numpy()
                
            plt.imshow(row, cmap='gray', vmin=-1, vmax=1)
            
            # Label based on current phase
            if t < args.gif_steps:
                label = f"FORWARD (Noising) - Step {int(np.linspace(0, t_star, args.gif_steps)[t])}"
            else:
                # DDIM indices
                c = t_star // args.gif_steps
                ddim_indices = np.asarray(list(range(0, t_star + 1, c)))
                idx = min(t - args.gif_steps, len(ddim_indices)-1)
                rev_idx = len(ddim_indices) - 1 - idx
                curr_t = ddim_indices[rev_idx]
                label = f"BACKWARD (DDIM Denoising) - Step {curr_t}"
                
            plt.title(f"{label}", color='white', fontsize=12)
            plt.axis('off')
            plt.tight_layout()
            
            # Capture frame
            buf = io.BytesIO()
            plt.savefig(buf, format='png', dpi=300)
            buf.seek(0)
            frames.append(Image.open(buf))
            plt.close()
            
        # Save GIF
        gif_path = os.path.join(gif_dir, f"diffusion_{sample_id}.gif")
        frames[0].save(gif_path, save_all=True, append_images=frames[1:], duration=150, loop=0)
        print(f"    Saved to {gif_path}")

if __name__ == "__main__":
    main()


"""
    print(f"[Compiling inner model...]")
    # We compile the U-Net inside the GaussianDiffusion
    model.model = torch.compile(
        model.model if args.model == "diffusion" else model,
        mode='reduce-overhead',
        dynamic=True,
    )
"""