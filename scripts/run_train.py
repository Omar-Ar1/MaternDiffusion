import os, sys
import argparse
import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.profilers import SimpleProfiler
import json

# Project Imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.pathology.config import get_cfg
from src.pathology.factory import ModelFactory, DataFactory
from src.pathology.engine import DiffusionSystem, VAESystem, AnomalyEvaluationCallback
from src.pathology.utils import ensure_dir
from pytorch_lightning.strategies import DDPStrategy
from datetime import timedelta

def main():
    # 0. Distributed / Debug / Security Settings
    os.environ["TORCH_NCCL_ASYNC_ERROR_HANDLING"] = "1"
    
    # Allow unpickling of argparse.Namespace (required for PyTorch 2.6+ security defaults)
    torch.serialization.add_safe_globals([argparse.Namespace])
    
    # 1. Configuration
    args = get_cfg(mode="train")
    pl.seed_everything(args.seed, workers=True)
    
    # 1b. Create Experiment Hierarchy
    print(f"[Exp] Organizing outputs in: {args.exp_dir}")
    ensure_dir(args.exp_dir)
    ensure_dir(args.plots_dir)
    ensure_dir(args.checkpoints_dir)
    # Tensorboard handles its own dir but we ensure it anyway
    ensure_dir(args.tensorboard_logs)

    # Save Config for Traceability
    config_path = os.path.join(args.exp_dir, "config.json")
    with open(config_path, 'w') as f:
        # Convert Namespace to dict, excluding non-serializable stuff
        cfg_dict = vars(args).copy()
        if 'noise_config' in cfg_dict:
            cfg_dict['noise_config'] = {k: (list(v) if isinstance(v, (tuple, list)) else v) 
                                       for k, v in cfg_dict['noise_config'].items()}
        json.dump(cfg_dict, f, indent=4)

    # 2. Data
    print(f"[Data] Initializing {args.dataset} DataModule...")
    dm = DataFactory.create_datamodule(args)
    dm.setup()

    # 3. Model
    print(f"[Model] Initializing {args.model} ({args.dim}D)...")
    model = ModelFactory.create_model(args)
    
    # 4. Engine
    if args.model == "diffusion":
        system = DiffusionSystem(model=model, config=args)
    elif args.model == "vae":
        system = VAESystem(model=model, config=args)
    else:
        raise ValueError(f"Unknown model type: {args.model}")
    
    # 5. Callbacks
    # 5a. Best Checkpoint (Based on Validation Loss)
    best_checkpoint_callback = ModelCheckpoint(
        dirpath=args.checkpoints_dir,
        filename=f'best-{args.model}-{args.dataset}-' + '{epoch:02d}-{val/loss:.4f}',
        monitor='val/loss_ema', # [val/loss_ema, val/loss_raw] either for diffusion
        save_top_k=1,
        mode='min',
        save_last=True
    )

    # 5b. Periodic Checkpoint (Every 200 Epochs)
    periodic_checkpoint_callback = ModelCheckpoint(
        dirpath=args.checkpoints_dir,
        filename=f'periodic-{args.model}-{args.dataset}-' + '{epoch:02d}',
        every_n_epochs=200,
        save_top_k=-1, # Keep all periodic checkpoints
    )
    
    lr_monitor = LearningRateMonitor(logging_interval='step')
    
    callbacks = [best_checkpoint_callback, periodic_checkpoint_callback, lr_monitor]
    
    # Add Anomaly Evaluation for Tooth Diffusion
    if args.model == "diffusion" and args.dataset == "tooth":
        anomaly_callback = AnomalyEvaluationCallback(
            val_loader_healthy=dm.val_dataloader(),
            val_loader_pathology=dm.pathology_dataloader(),
            config=args
        )
        # callbacks.append(anomaly_callback) # No Anomaly Evaluation for now

    # 6. Global Performance Optimizations
    torch.set_float32_matmul_precision('high') # Enable TF32 for Ampere+
    torch.backends.cudnn.benchmark = True      # Fast kernels for fixed shapes

    # Determine precision strategy
    if args.amp:
        lightning_precision = 'bf16-mixed' if args.precision == 'bf16' else '16-mixed'
    else:
        lightning_precision = '32-true'

    # Tensorboard logger now uses the centralized logs dir
    tb_logger = TensorBoardLogger(
        save_dir=os.path.dirname(args.tensorboard_logs),
        name=os.path.basename(args.tensorboard_logs),
    )

    # Determine DDP Strategy with increased timeout for Compilation
    if args.ddp:
        # Increase timeout to 1 hour to handle initial 3D compilation
        strategy = DDPStrategy(
            timeout=timedelta(seconds=3600),
            find_unused_parameters=True,
        )
    else:
        strategy = 'auto'

    trainer = pl.Trainer(
        accelerator='gpu',
        devices=torch.cuda.device_count(),
        strategy=strategy,
        precision=lightning_precision,
        max_epochs=args.epochs,
        check_val_every_n_epoch=args.val_every,
        enable_progress_bar=not args.no_progress_bar,
        accumulate_grad_batches=args.accum_steps,
        callbacks=callbacks,
        log_every_n_steps=args.log_every,
        default_root_dir=args.exp_dir,
        profiler="simple", 
        logger=tb_logger,
        benchmark=True,
    )

    # 7. Resume Logic
    ckpt_path = None
    last_ckpt = os.path.join(args.checkpoints_dir, "last.ckpt")
    if os.path.exists(last_ckpt):
        print(f"🔄 Resuming training from: {last_ckpt}")
        ckpt_path = last_ckpt

    # 8. Start Training
    trainer.fit(system, datamodule=dm, ckpt_path=ckpt_path)

if __name__ == "__main__":
    main()
