import time
import numpy as np
import torch
from contextlib import nullcontext

import os, sys
import json
import torch
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from torch.utils.data import DataLoader

# Project imports
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)
    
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
from src.pathology.utils.data_utils import parse_batch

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

def bench_ddim_sample(
    model,
    x,            # a batch tensor on CPU initially (or already on device if you want)
    x_t,          # starting x_t tensor matching x.shape
    tooth_id,
    t_star: int,
    device: torch.device,
    *,
    iters=50,
    warmup=10,
    amp_dtype=None,   # None | torch.float16 | torch.bfloat16
):
    model.eval()

    # Move inputs once (so we benchmark compute, not transfers)
    x = x.to(device, non_blocking=True)
    x_t = x_t.to(device, non_blocking=True)
    tooth_id = tooth_id.to(device, non_blocking=True) if torch.is_tensor(tooth_id) else tooth_id

    use_cuda = (device.type == "cuda")
    if use_cuda and amp_dtype is not None:
        autocast_ctx = torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=True)
    else:
        autocast_ctx = nullcontext()

    def step():
        with torch.inference_mode():
            with autocast_ctx:
                _x_hat = model.ddim_sample(
                    shape=x.shape,
                    device=device,
                    x_t=x_t,
                    tooth_id=tooth_id,
                    start_t=t_star,
                    ddim_steps=max(1, t_star // 5),
                )
        return

    if use_cuda:
        starter = torch.cuda.Event(enable_timing=True)
        ender   = torch.cuda.Event(enable_timing=True)

        # Warmup
        for _ in range(warmup):
            step()
        torch.cuda.synchronize()

        times = []
        for _ in range(iters):
            starter.record()
            step()
            ender.record()
            torch.cuda.synchronize()
            times.append(starter.elapsed_time(ender))  # ms

        arr = np.array(times, dtype=np.float64)
    else:
        # CPU timing
        for _ in range(warmup):
            step()

        times = []
        for _ in range(iters):
            t0 = time.perf_counter()
            step()
            t1 = time.perf_counter()
            times.append((t1 - t0) * 1000.0)

        arr = np.array(times, dtype=np.float64)

    return {
        "mean_ms": float(arr.mean()),
        "p50_ms": float(np.percentile(arr, 50)),
        "p90_ms": float(np.percentile(arr, 90)),
        "p99_ms": float(np.percentile(arr, 99)),
        "iters": iters,
        "warmup": warmup,
        "ddim_steps": int(max(1, t_star // 5)),
        "t_star": int(t_star),
        "dtype": ("fp32" if amp_dtype is None else str(amp_dtype).replace("torch.", "")),
        "device": str(device),
    }

if __name__ == "__main__":

    args = get_cfg(mode="inference")


    checkpoint_path = args.checkpoint

    # Override plots dir for inference results 
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Inference] Using device: {device}")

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
    
    # Get one real batch (same tensors you use in eval)
    batch = next(iter(healthy_loader))
    x, mask, tooth_id, _ = parse_batch(batch, device=torch.device("cpu"))  # keep on CPU for now

    # Prepare x_t exactly as in your pipeline (example)
    # If you already have x_t from elsewhere, use that.
    x_t = x.clone()  # placeholder: replace with your real x_t initialization

    t_star = getattr(args, 't_star', None)

    # CPU fp32

    if torch.cuda.is_available():
        model_gpu = load_model_from_checkpoint(checkpoint_path, torch.device("cuda"), args)

        fp16_stats = bench_ddim_sample(model_gpu, x, x_t, tooth_id, t_star, torch.device("cuda"), amp_dtype=torch.bfloat16)
        print("[BENCH][GPU bf16][Before Compiling...]", fp16_stats)

        model_gpu.model = torch.compile(
            model_gpu.model,
            mode='reduce-overhead',
            dynamic=False,
        )

        bf16_stats = bench_ddim_sample(model_gpu, x, x_t, tooth_id, t_star, torch.device("cuda"), amp_dtype=torch.bfloat16)
        print("[BENCH][GPU bf16][After Compiling]", bf16_stats)
