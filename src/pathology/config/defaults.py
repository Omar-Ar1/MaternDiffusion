import argparse
import os

def get_base_parser():
    """
    Defines arguments common to BOTH training and inference.
    These include data paths, model architecture, and system settings.
    """
    parser = argparse.ArgumentParser(add_help=False) # base parser

    # --- Data / IO ---
    parser.add_argument("--data_root", type=str, default="./data/teeth_volume")
    parser.add_argument("--mask_root", type=str, default="./data/teeth_masks")
    parser.add_argument("--splits_dir", type=str, default="./data/splits")
    parser.add_argument("--meta_data", type=str, default="./data/teeth_cbct.json")
    parser.add_argument("--structure_path", type=str, default="./data/folder_structure.json")
    parser.add_argument("--seed", type=int, default=42)
    
    parser.add_argument("--shape", type=int, nargs="+", default=(64, 64, 32),
                        help="Shape of the noise tensor: (H, W) for 2D or (D, H, W) for 3D")
    parser.add_argument("--num_workers", type=int, default=8)

    # --- Model Architecture (CRITICAL to match!) ---
    parser.add_argument("--base", type=int, default=64)
    parser.add_argument("--z_dim", type=int, default=256)
    
    # Diffusion Specifics
    parser.add_argument("--diffusion_steps", type=int, default=1000)
    parser.add_argument("--beta_schedule", type=str, default="cosine")
    parser.add_argument("--noise_type", type=str, choices=["matern", "gaussian", "simplex_raw", "simplex_raw_gauss", "simplex_fbm", "simplex_fbm_gauss"], default="gaussian")
    
    # Simplex Noise Parameters
    parser.add_argument("--cache_size", type=int, default=4000)
    parser.add_argument("--octaves", type=int, default=6)
    parser.add_argument("--lacunarity", type=float, default=2.0)
    parser.add_argument("--gain", type=float, default=0.5)
    parser.add_argument("--base_freq", type=float, default=1/64)
    parser.add_argument("--seed_offset", type=int, default=0)
    parser.add_argument("--noise_batch_size", type=int, default=4, help="Batch size for AsyncSimplexNoise")
    parser.add_argument("--queue_size", type=int, default=64, help="Queue size for AsyncSimplexNoise")

    # Matern Noise Parameters
    parser.add_argument("--length_scale", type=float, default=5.0, help="Correlation Length of Matern Noise")
    parser.add_argument("--smoothness", type=float, default=1.5, help="Smoothness Parameter of Matern Noise")

    # --- Distributed ---
    parser.add_argument("--ddp", action="store_true", help="Use DistributedDataParallel")
    parser.add_argument("--dist-backend", type=str, default="nccl")
    
    return parser

def get_train_parser():
    """Arguments specifically for TRAINING."""
    parent = get_base_parser()
    parser = argparse.ArgumentParser(parents=[parent], description="Training Config")
    

    # --- Training Specifics ---
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--save_dir", type=str, default="runs/train")
    parser.add_argument("--plots_dir", type=str, default="./output/plots")
    parser.add_argument("--checkpoints_dir", type=str, default="./output/checkpoints")
    parser.add_argument("--tensorboard_logs", type=str, default="./output/DDPM/tensorboard")

    # Precision / Optimization
    parser.add_argument("--amp", action="store_true")
    parser.add_argument('--precision', type=str, default='fp16', choices=['fp32', 'fp16', 'bf16'])
    parser.add_argument("--accum_steps", type=int, default=1)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--ema_decay", type=float, default=0.9999)
    parser.add_argument("--log_every", type=int, default=50)
    parser.add_argument("--ckpt_every", type=int, default=10)

    # Loss Knobs
    parser.add_argument("--use_mask_weighting", action="store_true")
    parser.add_argument("--mask_weight", type=float, default=1.0)
    parser.add_argument("--bg_weight", type=float, default=0.1)
    
    # Anomaly Detection during Training
    parser.add_argument("--find_t_star_every", type=int, default=50)
    parser.add_argument("--t_star_samples", type=int, default=200)
    parser.add_argument("--eval_samples", type=int, default=None, help="Limit samples for periodic eval")
    parser.add_argument("--anomaly_metric", type=str, default="combined", choices=["mse", "l1", "ssim", "combined"])
    parser.add_argument("--target_fpr", type=float, default=0.05)

    return parser

def get_inference_parser():
    """Arguments specifically for INFERENCE."""
    parent = get_base_parser()
    parser = argparse.ArgumentParser(parents=[parent], description="Inference Config")
    
    # --- Inference Specifics ---
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model weights (.pt or .ckpt)")
    parser.add_argument("--batch_size", type=int, default=4, help="Inference batch size")
    parser.add_argument("--output_dir", type=str, default="inference_results")
    parser.add_argument("--eval_samples", type=int, default=None, help="Limit samples for periodic eval")
    
    # Evaluation Controls
    parser.add_argument("--threshold", type=float, default=None, help="Manual threshold override")
    parser.add_argument("--use_uncertainty", action="store_true", help="Reconstruction Uncertainty Estimator Via Monte-Carlo Smapling")
    parser.add_argument("--t_star", type=int, default=None, help="Manual t* override (skips search)")
    parser.add_argument("--visualize_n", type=int, default=10)
    parser.add_argument("--save_all_predictions", action="store_true")
    parser.add_argument("--use_mask_for_scoring", action="store_true", help="Use Mask for Scoring")
    
    # Overrides for robust eval
    parser.add_argument("--anomaly_metric", type=str, default="combined")
    parser.add_argument("--target_fpr", type=float, default=0.05)
    
    return parser

# Helper to parse generically (defaults to train parser for backward compat if needed)
def get_cfg(args_list=None, mode="train"):
    if mode == "train":
        parser = get_train_parser()
    elif mode == "inference":
        parser = get_inference_parser()
    else:
        raise ValueError("Mode must be 'train' or 'inference'")
        
    args = parser.parse_args(args_list)
    
    # Post-processing: Group noise config
    args.noise_config = {
        # Simplex Parameters
        'shape': args.shape, 
        'cache_size': args.cache_size,
        'octaves': args.octaves,
        'lacunarity': args.lacunarity,
        'gain': args.gain,
        'base_freq': args.base_freq,
        'seed_offset': args.seed_offset,
        'noise_batch_size': args.noise_batch_size,
        'queue_size': args.queue_size,
        'num_workers': args.num_workers,

        # Matern Parameters
        'smoothness': args.smoothness,
        'length_scale': args.length_scale,

    }
    
    return args