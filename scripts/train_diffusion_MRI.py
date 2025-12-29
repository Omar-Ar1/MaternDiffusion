# =============================================
# File: train_diffusion.py
# Purpose: Train a 3D DDPM on healthy teeth for anomaly detection
# Key Features:
#  - Proper DDPM training on healthy data
#  - Automated t* (optimal noise level) search for anomaly detection
#  - Multi-tooth volume support with optional masking
#  - Comprehensive evaluation on pathological data
#  - Fixed sampling, v-prediction, and evaluation loops
# =============================================

import os, sys
import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor
from pytorch_lightning.loggers import TensorBoardLogger
from torch.utils.data import DataLoader
from pytorch_lightning.profilers import SimpleProfiler
import torch.distributed as dist
from pytorch_lightning.utilities.rank_zero import rank_zero_only

# Monai Imports
from monai.transforms import (
    Compose, RandAffineD, RandGaussianNoiseD, RandFlipD,
    RandAdjustContrastD, RandScaleIntensityD, RandShiftIntensityD
)

# Project Imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.pathology.config import get_cfg
from src.pathology.data import MRIDataset
from src.pathology.models import GaussianDiffusion, UNet2D_Eps
from src.pathology.engine import (
    DiffusionSystem,
    AnomalyEvaluationCallback,
)
from src.pathology.utils import ensure_dir, set_seed


def init_datasets(args, train_transforms):
    print("[Data] Initializing Fake Datasets...")

    train_dataset = MRIDataset(root_dir="./data/mri_dataset/NFBS_Dataset", shape=args.shape, split="train", random_slice=True)
    test_dataset = MRIDataset(root_dir="./data/mri_dataset/NFBS_Dataset", shape=args.shape, split="test", random_slice=False)
    val_dataset = MRIDataset(root_dir="./data/mri_dataset/NFBS_Dataset", shape=args.shape, split="val", random_slice=False)
    print(f"Train Size: {len(train_dataset)} | Val Size: {len(val_dataset)} | Test Size: {len(test_dataset)}")

    return train_dataset, val_dataset

def main():
    # 1. Configuration
    args = get_cfg(mode="train")
    
    pl.seed_everything(args.seed, workers=True)
    ensure_dir(args.save_dir)
    ensure_dir(args.plots_dir)
    ensure_dir(args.checkpoints_dir)
    set_seed()

    # 2. Data Transforms (Same as original code)
    geo_transforms = Compose([
        RandAffineD(
            keys=["volume"], 
            rotate_range=(0.15, 0.15), 
            scale_range=(0.1, 0.1), 
            mode=("trilinear"), 
            prob=0.5
        ),
        RandFlipD(keys=["volume"], spatial_axis=[0, 1], prob=0.3),
    ])
    
    intensity_transforms = Compose([
        RandGaussianNoiseD(keys=["volume"], prob=0.5, std=0.05),
        RandAdjustContrastD(keys=["volume"], prob=0.5, gamma=(0.7, 1.5)),
        RandScaleIntensityD(keys=["volume"], factors=0.15, prob=0.4),
        RandShiftIntensityD(keys=["volume"], offsets=0.1, prob=0.4),
    ])
    
    train_transforms = Compose([geo_transforms, intensity_transforms])

    # 3. Datasets & Loaders
    train_dataset, val_dataset = init_datasets(args, train_transforms)

    print(f"Train Size: {len(train_dataset)}")

    # Loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        pin_memory=True,
        num_workers=args.num_workers,
        persistent_workers=(args.num_workers > 0),
        prefetch_factor=4 if args.num_workers > 0 else None,
        drop_last=False
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        pin_memory=True,
        num_workers=args.num_workers,
        persistent_workers=(args.num_workers > 0),
        drop_last=False
    )
    # 4. Model Setup
    print("Fake Dataset Diffusion Model...")
    print("[Model] Initializing Diffusion Model...")
    unet = UNet2D_Eps(
        in_ch=1,
        base=getattr(args, 'base', 64),
        ch_mult=(1, 2, 4, 4),
        mid_attn=True,
        time_dim=256
    )
    
    diffusion = GaussianDiffusion(
        unet,
        args,
    )
    
    # Wrap in Lightning Module
    system = DiffusionSystem(model=diffusion, config=args)

    # 5. Callbacks
    # Checkpoint based on Val Loss
    checkpoint_callback = ModelCheckpoint(
        dirpath=args.checkpoints_dir,
        filename='ddpm-{epoch:02d}-{val_loss:.4f}',
        monitor='val/loss_ema',
        save_top_k=3,
        mode='min',
        save_last=True # Creates 'last.ckpt' for resuming
    )
    
    # Learning Rate Monitor
    lr_monitor = LearningRateMonitor(logging_interval='step')

    # 6. Trainer Setup
    # Determine precision strategy based on config
    if args.amp:
        # Use BF16 if requested, otherwise standard mixed 16
        lightning_precision = 'bf16-mixed' if args.precision == 'bf16' else '16-mixed'
    else:
        lightning_precision = '32-true'

    # logs will be saved in "lightning_logs/version_x/"
    tb_logger = TensorBoardLogger(
        save_dir=args.tensorboard_logs,   # directory to save logs
        name=f"DDPM_{args.noise_type}",             # experiment name
    )

    trainer = pl.Trainer(
        accelerator='gpu',
        devices=torch.cuda.device_count(),
        strategy='ddp' if args.ddp else 'auto', # DDP strategy ddp_find_unused_parameters_true
        precision=lightning_precision,
        max_epochs=args.epochs,
        accumulate_grad_batches=args.accum_steps,
        callbacks=[checkpoint_callback, lr_monitor],
        enable_progress_bar=True,
        log_every_n_steps=args.log_every if hasattr(args, 'log_every') else 50,
        default_root_dir=args.save_dir,
        profiler=SimpleProfiler(), 
        logger=tb_logger,
    )


    # 7. Resume Logic
    ckpt_path = None
    last_ckpt = os.path.join(args.checkpoints_dir, "last.ckpt")
    if os.path.exists(last_ckpt):
        print(f"🔄 Resuming training from: {last_ckpt}")
        ckpt_path = last_ckpt
    else:
        print("🚀 Starting new training run")

    # 8. Start Training
    trainer.fit(system, train_loader, val_loader, ckpt_path=ckpt_path)

if __name__ == "__main__":
    main()