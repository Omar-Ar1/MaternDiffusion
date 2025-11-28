import argparse, os

def get_args_parser():
    """
    Defines the arguments. Returns the parser object (not parsed args yet).
    This allows you to extend it or parse known/unknown args flexibly.
    """

    parser = argparse.ArgumentParser(description="3D Pathology Detection Config")
    
    # Data / Io
    parser.add_argument("--data_root", type=str, default="./data/teeth_volume")
    parser.add_argument("--mask_root", type=str, default="./data/teeth_masks")
    parser.add_argument("--splits_dir", type=str, default="./data/splits")
    parser.add_argument("--meta_data", type=str, default="./data/teeth_cbct.json")
    parser.add_argument("--structure_path", type=str, default="./data/folder_structure.json")
    parser.add_argument("--plots_dir", type=str, default="./output/plots")
    parser.add_argument("--checkpoints_dir", type=str, default="./output/checkpoints/diffusion")
    parser.add_argument("--save_dir", type=str, default="runs/vae3d")
    parser.add_argument("--shape", type=int, nargs=3, default=(64, 64, 32),
                        help="Shape of the noise volume (D, H, W)")
    
    # Simplex Noise Parameters (for both Cached and Async)
    parser.add_argument("--noise_type", type=str, choices=["gaussian", "simplex"], default="gaussian",)
    parser.add_argument("--cache_size", type=int, default=4000,
                        help="Cache size for CachedSimplexNoise")
    parser.add_argument("--octaves", type=int, default=6,
                        help="Number of octaves for simplex noise")
    parser.add_argument("--lacunarity", type=float, default=2.0,
                        help="Lacunarity factor for simplex noise")
    parser.add_argument("--gain", type=float, default=0.5,
                        help="Gain factor for simplex noise")
    parser.add_argument("--base_freq", type=float, default=1/64,
                        help="Base frequency for simplex noise")
    parser.add_argument("--seed_offset", type=int, default=0,
                        help="Seed offset for noise generation")

    # AsyncSimplexNoise specific
    parser.add_argument("--noise_batch_size", type=int, default=4,
                        help="Batch size for AsyncSimplexNoise")
    parser.add_argument("--queue_size", type=int, default=64,
                        help="Queue size for AsyncSimplexNoise")
    #parser.add_argument("--num_workers", type=int, default=2,
    #                    help="Number of worker processes for AsyncSimplexNoise")

    # Model 
    parser.add_argument("--base", type=int, default=32)
    parser.add_argument("--z_dim", type=int, default=256)

    # Training hyperparameters
    parser.add_argument("--batch_size", type=int, default=16)          # per-GPU batch
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default= 1e-4)
    parser.add_argument("--weight_decay", type=float, default= 1e-4)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument('--precision', type=str, default='fp16', choices=['fp32', 'fp16', 'bf16'])
    parser.add_argument("--accum_steps", type=int, default=1)
    parser.add_argument("--masked_loss", action="store_true")
    parser.add_argument("--use_discriminator", action="store_true")
    parser.add_argument("--ckpt_every", default=10)
    parser.add_argument("--gen_adv_weight", default=30)
    parser.add_argument("--use_mask_weighting", action="store_true", help="Use Mask Weighting in Reconstruction Loss")
    
    # Diffusion hyperparameters
    parser.add_argument("--find_t_star_every", type=int, default=400, help="Frequency (in epochs) to run t* search and anomaly eval")
    parser.add_argument("--diffusion_timesteps", type=int, default=1000, help="Number of diffusion timesteps")
    parser.add_argument("--noise_scheduler", type=str, choices=["linear", "cosine"], default="cosine")

    # VAE loss knobs
    parser.add_argument("--mode", type=str, choices=["elastic", "huber", "charbonnier"], default="elastic")
    parser.add_argument("--elastic_alpha", type=float, default=0.0)
    parser.add_argument("--huber_delta", type=float, default=0.0)
    parser.add_argument("--use_beta", action="store_true")
    parser.add_argument("--beta_scheduler", type=str, choices=["linear","cosine", "constant"], default="cosine")
    parser.add_argument("--beta_max", type=float, default=20.0)
    parser.add_argument("--beta_cycles", type=int, default=1)
    parser.add_argument("--beta_warmup_epochs", type=int, default=50)

    # VAE Capacity Aneealing
    parser.add_argument("--use_capacity", action="store_true")
    parser.add_argument("--C_max", type=float, default=60.0)
    parser.add_argument("--capacity_scheduler", type=str, choices=["linear","cosine"], default="linear")
    parser.add_argument("--capacity_cycles", type=int, default=4)
    parser.add_argument("--capacity_tail", type=float, default=0.3)

    # optional extras (pass weight 0.0 to disable compute inside the loss)
    parser.add_argument("--use_ssim", action="store_true")
    parser.add_argument("--ssim_weight", type=float, default=0.0)
    parser.add_argument("--use_grad", action="store_true")
    parser.add_argument("--grad_weight", type=float, default=0.0)
    parser.add_argument("--mask_weight", type=float, default=1.0)
    parser.add_argument("--bg_weight", type=float, default=0.1)
    parser.add_argument("--edge_aware", action="store_true")
    parser.add_argument("--edge_boost", type=float, default=0.0)
    parser.add_argument("--use_uncertainty", action="store_true")

    # Distributed / Profiling
    parser.add_argument("--ddp", action="store_true", help="Use DistributedDataParallel")
    parser.add_argument("--dist-backend", type=str, default="nccl")
    parser.add_argument("--profile", action="store_true", help="Enable lightweight profiler on rank-0")
    
    # Visualization
    parser.add_argument("--vis_every", default=50)

    # Tuning Performance
    parser.add_argument("--calibrator_mode", default='fpr', type=str, help="Mode for Threshold Calibration [fpr, youden, f1]")
    parser.add_argument("--target_fpr", default=0.05, type=float, help="Target False Positives for Threshold Calibration")
    parser.add_argument("--error_method", default="combined", type=str, help="Reconstruction Error Function for Threshold Calibration")

    return parser

def get_cfg(args_list=None):
    """
    Parses arguments. 
    args_list: Optional list of strings to parse (useful for testing or notebooks).
    """
    parser = get_args_parser()
    args = parser.parse_args(args_list)
    return args