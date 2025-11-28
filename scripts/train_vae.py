#--------Standard Library ----------
import math
import os
import re
import time
from contextlib import nullcontext
from typing import Optional, Sequence, Tuple, List, Dict
import time

#---- Third-Party Libraries --------
import numpy as np
import json
import yaml
from tqdm import tqdm
from collections import defaultdict

#------ Pytorch Core -----------
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import torch.profiler
from torch.amp import autocast, GradScaler
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau
from torch.utils.data import Dataset, DataLoader, Subset
from torch.utils.data.distributed import DistributedSampler
#------- Monai(Medical Imaging Toolkit) -------
from monai.losses.ssim_loss import SSIMLoss
from monai.transforms import (
    Compose, RandAffineD, RandGaussianNoiseD, RandFlipD,
    RandAdjustContrastD, RandScaleIntensityD, 
    RandShiftIntensityD
)

#------- Project-Specific Modules -------
start_time = time.time()
from cfg import get_cfg
from dataset.tooth_dataset import ToothNPYDataset
print(f'Completed Dataset Import in {time.time() - start_time} seconds')
from losses.vae import vae_loss
print(f'Completed Loss Import in {time.time() - start_time} seconds')
from models.model_bis import SkipLatent_VAE3D, Unet_AE3D
print(f'Completed Model Imports in {time.time() - start_time} seconds')
from utils.performance import *
print(f'Completed Perf Imports in {time.time() - start_time} seconds')
from utils.plot_utils import *
print(f'Completed Plot Utils Imports in {time.time() - start_time} seconds')
from utils.anomaly_detection_utils import *
print(f'Completed Anomaly Utils Imports in {time.time() - start_time} seconds')
from utils.schedulers import *
from utils.data_utils import parse_batch
import random
print(f'Completed Imports in {time.time() - start_time} seconds')

os.environ.pop("NCCL_ASYNC_ERROR_HANDLING", None)
os.environ.setdefault("TORCH_NCCL_ASYNC_ERROR_HANDLING", "1")



def run_epoch(
    epoch: int,
    model,
    train_loader,
    device,
    args,
    *,
    train: bool,
    optimizer=None,
    scaler: GradScaler | None = None,
    lr_scheduler=None,
    ssim_module=None,
):
    """Run one epoch (train or eval on HEALTHY data only)."""
    assert (train and optimizer is not None and scaler is not None) or (not train)
    model.train(mode=train)

    devtype = device.type if hasattr(device, "type") else ("cuda" if torch.cuda.is_available() else "cpu")
    dtype_map = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}
    amp_enabled = bool(getattr(args, "amp", False))
    amp_dtype = dtype_map.get(getattr(args, "precision", "fp16"), torch.float16)

    # Accumulators
    loss_sum = torch.zeros([], device=device)
    base_sum = torch.zeros([], device=device)
    rec_sum = torch.zeros([], device=device)
    kl_sum = torch.zeros([], device=device)
    ssim_sum = torch.zeros([], device=device)
    grad_sum = torch.zeros([], device=device)
    psnr_sum = torch.zeros([], device=device)
    nsamples = 0

    if train and getattr(args, "ddp", False) and hasattr(train_loader, "sampler"):
        if hasattr(train_loader.sampler, "set_epoch"):
            train_loader.sampler.set_epoch(epoch)

    beta_eff, C_t, p = get_schedules(epoch, args)

    if train:
        optimizer.zero_grad(set_to_none=True)

    for step, batch in enumerate(train_loader):
        volume, mask, tooth_id, _ = parse_batch(batch, device, masked_loss=getattr(args, "masked_loss", True))
        bsz = volume.size(0)

        # Forward
        with autocast(device_type=devtype, enabled=amp_enabled, dtype=amp_dtype) if amp_enabled else torch.autocast("cuda", enabled=False):
            x_hat, mu, logvar = model(volume, tooth_id)

            loss_t, rec_t, kl_t, base_t, ssim_t, grad_t, psnr_t = vae_loss(
                volume, x_hat, mu, logvar,
                beta=beta_eff, C_t=C_t, mode=args.mode,
                alpha=args.elastic_alpha, delta=args.huber_delta,
                use_ssim=args.use_ssim,
                ssim_weight=(args.ssim_weight if args.use_ssim else 0.0),
                grad_weight=(args.grad_weight if args.use_grad else 0.0),
                edge_boost=(args.edge_boost if args.edge_aware else 0.0),
                mask=mask, ssim_module=ssim_module
            )
            total_loss = loss_t

        # Backward (only if train)
        if train:
            if amp_enabled:
                scaler.scale(total_loss / max(1, args.accum_steps)).backward()
            else:
                (total_loss / max(1, args.accum_steps)).backward()

            if (step + 1) % args.accum_steps == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                if amp_enabled:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                if lr_scheduler is not None:
                    lr_scheduler.step()

        # Accumulate metrics
        loss_sum += total_loss.detach() * bsz
        base_sum += base_t.detach() * bsz
        rec_sum += rec_t.detach() * bsz
        kl_sum += kl_t.detach() * bsz
        ssim_sum += ssim_t.detach() * bsz
        grad_sum += grad_t.detach() * bsz
        psnr_sum += psnr_t.detach() * bsz
        nsamples += bsz

    # DDP reduce
    if getattr(args, "ddp", False):
        for t in [loss_sum, rec_sum, base_sum, ssim_sum, grad_sum, kl_sum, psnr_sum]:
            if dist.is_available() and dist.is_initialized():
                dist.all_reduce(t, op=dist.ReduceOp.SUM)
        if dist.is_available() and dist.is_initialized():
            ns = torch.tensor([nsamples], device=device, dtype=torch.long)
            dist.all_reduce(ns, op=dist.ReduceOp.SUM)
            nsamples = int(ns.item())

    # Compute averages
    elbo = float((loss_sum / max(nsamples, 1)).item())
    base = float((base_sum / max(nsamples, 1)).item())
    recon = float((rec_sum / max(nsamples, 1)).item())
    ssim = float((ssim_sum / max(nsamples, 1)).item())
    psnr = float((psnr_sum / max(nsamples, 1)).item())
    grad = float((grad_sum / max(nsamples, 1)).item())
    kld = float((kl_sum / max(nsamples, 1)).item())

    metrics = {
        "elbo": elbo, "base": base, "kl": kld,
        "recon": recon, "ssim": ssim, "psnr": psnr, "grad": grad,
        "beta": float(beta_eff), "C_t": float(C_t),
        "nsamples": int(nsamples)
    }
    return metrics



# =====================================================================
# MAIN TRAINING LOOP
# =====================================================================

def main():
    start_time_main = time.time()
    args = get_cfg()
    
    # Setup distributed & device
    if args.ddp:
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend=args.dist_backend, init_method="env://")
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'

    set_seed()
    torch.backends.cudnn.benchmark = True
    
    if is_main_process():
        ensure_dir(args.save_dir)
        ensure_dir(args.plots_dir)
        ensure_dir(args.checkpoints_dir)

    # Enhanced data augmentation for robustness
    geo_transforms = Compose([
        RandAffineD(keys=["volume", "mask"], 
                   rotate_range=(0.15, 0.15, 0.15), 
                   scale_range=(0.1, 0.1, 0.1), 
                   mode=("trilinear", "nearest"), 
                   prob=0.5),
        RandFlipD(keys=["volume", "mask"], spatial_axis=[0, 1, 2], prob=0.3),
    ])
    
    intensity_transforms = Compose([
        RandGaussianNoiseD(keys=["volume"], prob=0.5, std=0.05),
        RandAdjustContrastD(keys=["volume"], prob=0.5, gamma=(0.7, 1.5)),
        RandScaleIntensityD(keys=["volume"], factors=0.15, prob=0.4),
        RandShiftIntensityD(keys=["volume"], offsets=0.1, prob=0.4),
    ])
    
    train_transforms = Compose([geo_transforms, intensity_transforms])

    # Data loading - HEALTHY ONLY for training
    if is_main_process():
        print("[Data] Loading HEALTHY training data...")
    
    start_time = time.time()
    train_dataset = ToothNPYDataset(
        args.data_root, args.mask_root, 
        transform=train_transforms, 
        size=args.size, 
        split='train', 
        val_ratio=0.15,
        test_ratio=0.15,
        healthy=True  # CRITICAL: Only healthy teeth
    )
    
    val_dataset = ToothNPYDataset(
        args.data_root, args.mask_root, 
        size=args.size, 
        split='val', 
        val_ratio=0.15,
        test_ratio=0.15,
        healthy=True  # CRITICAL: Only healthy teeth
    )
    test_dataset = ToothNPYDataset(
        args.data_root, args.mask_root, 
        size=args.size, 
        split='test', 
        val_ratio=0.15,
        test_ratio=0.15,
        healthy=True  # CRITICAL: Only healthy teeth
    )

    
    # Pathological test set for evaluation
    if is_main_process():
        print(f'Completed Loading Healthy Data in {time.time() - start_time} seconds')
        print("[Data] Loading PATHOLOGICAL test data...")
    
    pathology_test_dataset = ToothNPYDataset(
        args.data_root, args.mask_root,
        size=args.size,
        split='val',  # Or use a separate test split
        val_ratio=0.4,
        healthy=False  # CRITICAL: Only pathological teeth
    )
    
    # Verify no data leakage
    train_tooth_files = train_dataset.tooth_files 
    val_tooth_files = val_dataset.tooth_files
    pathology_tooth_files = pathology_test_dataset.tooth_files
    
    leaked_files = (set(train_tooth_files) & set(val_tooth_files)) | \
                   (set(train_tooth_files) & set(pathology_tooth_files)) | \
                   (set(val_tooth_files) & set(pathology_tooth_files))
    
    if is_main_process() and len(leaked_files) > 0: 
        print(f"WARNING: Data leakage detected! {len(leaked_files)} files overlap across splits:")
        print(leaked_files)
        return
    
    # Samplers and loaders
    train_sampler = DistributedSampler(train_dataset, shuffle=True) if args.ddp else None
    val_sampler = DistributedSampler(val_dataset, shuffle=False) if args.ddp else None
    test_sampler = DistributedSampler(test_dataset, shuffle=False) if args.ddp else None
    pathology_sampler = DistributedSampler(pathology_test_dataset, shuffle=False) if args.ddp else None
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        pin_memory=True,
        num_workers=args.num_workers,
        persistent_workers=(args.num_workers > 0),
        prefetch_factor=4,
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        sampler=val_sampler,
        pin_memory=True,
        num_workers=args.num_workers,
        persistent_workers=(args.num_workers > 0),
        drop_last=False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        sampler=test_sampler,
        pin_memory=True,
        num_workers=args.num_workers,
        persistent_workers=(args.num_workers > 0),
        drop_last=False
    )

    pathology_loader = DataLoader(
        pathology_test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        sampler=pathology_sampler,
        pin_memory=True,
        num_workers=args.num_workers,
        persistent_workers=(args.num_workers > 0),
        drop_last=False
    )

    if is_main_process():
        print(f'[Data] Train (Healthy): {len(train_dataset)} samples')
        print(f'[Data] Val (Healthy): {len(val_dataset)} samples')
        print(f'[Data] Test (Healthy): {len(test_dataset)} samples')
        print(f'[Data] Test (Pathological): {len(pathology_test_dataset)} samples')

    # Model - NO DISCRIMINATOR for pathology detection
    model = SkipLatent_VAE3D(
        z_dim=args.z_dim, 
        in_channels=1, 
        base=args.base, 
        input_shape=(args.size, args.size, args.size // 2)
    ).to(device)

    if is_main_process():
        total_params = sum(p.numel() for p in model.parameters())
        train_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"[Model] Total Parameters: {total_params:,}")
        print(f"[Model] Trainable Parameters: {train_params:,}")

    if args.ddp:
        #compiled_model = torch.compile(model, mode="reduce-overhead")
        model = DDP(model, device_ids=[device.index], output_device=device.index,
                    gradient_as_bucket_view=True, find_unused_parameters=False)

    # Optimizer and scheduler
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.999), 
                           weight_decay=args.weight_decay)
    opt.zero_grad(set_to_none=True)

    scaler = GradScaler(device=dev, enabled=args.amp)
    lr_scheduler = CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-6)
    ssim_module = SSIMLoss(spatial_dims=3, data_range=2.0, win_size=5).to(device)

    # Initialize pathology detection components
    error_analyzer = ReconstructionErrorAnalyzer(
        method=getattr(args, 'error_method', 'combined'),
        ssim_weight=0.3,
        percentile_agg=95
    )
    
    threshold_calibrator = ThresholdCalibrator(
        target_fpr=getattr(args, 'target_fpr', 0.05)
    )
    
    uncertainty_estimator = UncertaintyEstimator(n_samples=50) if getattr(args, 'use_uncertainty', False) else None

    best_elbo = float("inf")
    best_auroc = 0.0
    history = {}
    history['hyperparameters'] = vars(args)
    history['train'] = {}
    history['val'] = {}
    history['pathology_detection'] = {}
    history['perf'] = {}
    history['sensitivity'] = {}
    
    Δ_decode = []
    MI = defaultdict(list)
    perf =  PerfTracker(device, ddp=args.ddp)
    torch.cuda.empty_cache()
    
    # Profiler context
    if getattr(args, 'profile', False) and is_main_process():
        prof_ctx = torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
            schedule=torch.profiler.schedule(wait=1, warmup=1, active=1, repeat=1),
            record_shapes=True, profile_memory=True, with_stack=True, with_flops=True
        )
    else:
        prof_ctx = nullcontext()

    # Training loop
    with prof_ctx as prof:
        for epoch in tqdm(range(1, args.epochs + 1), desc="Training Loading"):
            epoch_start = time.time()
            
            # TRAIN on healthy data
            if args.ddp:
                train_sampler.set_epoch(epoch)
            perf.start('train')
            train_metrics = run_epoch(
                epoch, model, train_loader, device, args,
                train=True, optimizer=opt, scaler=scaler,
                lr_scheduler=lr_scheduler,
                ssim_module=ssim_module,
            )
            n_train_samples = train_metrics["nsamples"]
            train_dt_s, train_peak = perf.stop(n_train_samples)

            if is_main_process():
                if getattr(args, 'profile', False):
                    perf.add_profiler_flops(prof)
                    prof.step()

                msg = (f"[Train {epoch:03d}] ELBO={train_metrics['elbo']:.4f} | "
                      f"Recon={train_metrics['recon']:.4f} | {args.mode}={train_metrics['base']:.4f}")
                msg += f" | KL={train_metrics['kl']:.4f}"
                msg += f" | β={train_metrics['beta']:.2f} | C_t={train_metrics['C_t']:.2f}"
                print(msg)

            # EVAL on healthy validation data
            model.eval()
            perf.start("eval")
            with torch.no_grad():
                eval_metrics = run_epoch(
                    epoch, model, val_loader, device, args,
                    train=False, optimizer=None, scaler=None,
                    lr_scheduler=None,
                    ssim_module=ssim_module,
                )
            n_eval_samples = eval_metrics["nsamples"]
            eval_dt_s, eval_peak = perf.stop(n_eval_samples)

            if is_main_process():
                msg = (f"[Val   {epoch:03d}] ELBO={eval_metrics['elbo']:.4f} | "
                      f"Recon={eval_metrics['recon']:.4f} | {args.mode}={eval_metrics['base']:.4f}")
                msg += f" | KL={eval_metrics['kl']:.4f}"
                print(msg)

            # PATHOLOGY DETECTION EVALUATION (every N epochs or last epoch)
            eval_pathology_every = getattr(args, 'eval_pathology_every', 50)
            
            if is_main_process() and (epoch % eval_pathology_every == 0 or epoch == args.epochs):
                print(f"\n{'='*60}")
                print(f"RUNNING PATHOLOGY DETECTION EVALUATION (Epoch {epoch})")
                print(f"{'='*60}\n")
                
                pathology_results = evaluate_pathology_detection(
                    model=model,
                    pathology_loader=pathology_loader,
                    healthy_val_loader=val_loader,
                    healthy_test_loader=test_loader, 
                    device=device,
                    args=args,
                    error_analyzer=error_analyzer,
                    threshold_calibrator=threshold_calibrator,
                    uncertainty_estimator=uncertainty_estimator,
                    epoch=epoch
                )
                
                # Store results
                history['pathology_detection'][f'epoch_{epoch}'] = pathology_results
                
                # Track best AUROC
                current_auroc = pathology_results['metrics']['auroc']
                if current_auroc > best_auroc:
                    best_auroc = current_auroc
                    if is_main_process():
                        save_checkpoint(
                            args.checkpoints_dir, 
                            "vae_best_auroc.pt", 
                            model, opt, epoch, args, 
                            extra={
                                "best_auroc": best_auroc,
                                "pathology_results": pathology_results
                            }
                        )
                        print(f"[Checkpoint] New best AUROC: {best_auroc:.4f}")

            # Visualizations (every N epochs)
            if is_main_process() and (epoch % args.vis_every == 0 or epoch == 1):
                core = unwrap_module(model)
                volume, mask, tooth_id, _ = parse_batch(next(iter(val_loader)), device, masked_loss=True)
                
                core.eval()
                with torch.no_grad():
                    with autocast(device_type="cuda", enabled=True, dtype=torch.float16):
                        x_hat, mu, _ = core(volume, tooth_id)
                        e = core.e[:1]
                        x_0 = core.decode(torch.zeros_like(mu[:1]), e)
                    delta = (x_hat[:1] - x_0).abs().mean().item()
                    Δ_decode.append(delta)

                # Mutual information estimation
                with autocast(device_type="cuda", enabled=True, dtype=torch.float16):
                    mutual_info = est_terms(core, val_loader, n_batches=50)
                for key in mutual_info:
                    MI[key].append(mutual_info[key])
                    history['sensitivity'].setdefault(key, []).append(mutual_info[key])

                # Save reconstruction grid
                save_triptych_grid(
                    volume, recons=x_hat, masks=mask, n=min(6, volume.size(0)),
                    out_path=os.path.join(args.plots_dir, f"recon_epoch_{epoch:03d}.png"),
                    title=f"Reconstructions @ epoch {epoch}"
                )
                
                plot_sensitivity(Δ_decode, MI, args.vis_every, save_path_dir=args.plots_dir, plot_MI=True)

                # Latent traversal
                #with autocast(device_type="cuda", enabled=True, dtype=torch.float16):
                #    ranked_dims, variances = rank_latent_dims(core, val_loader, device=device)
                #    trav = latent_traversal(core, volume, tooth_id, ranked_dims, variances, 
                #                        dim_steps=4, step_std=2.0, device=device)
                #save_samples_grid(trav, 
                #                out_path=os.path.join(args.plots_dir, f"traversal_epoch_{epoch:03d}.png"),
                #                title=f"Latent traversal @ epoch {epoch}", step_std=2.0)

            # Update history
            #train_metrics.pop('kl'); train_metrics.pop('beta'); 
            #train_metrics.pop('C_t')
            #eval_metrics.pop('kl'); eval_metrics.pop('beta'); 
            #eval_metrics.pop('C_t')
            history = history_metrics(train_metrics, eval_metrics, args, history)

            perf_summary = perf.epoch_summary()
            history['perf'].setdefault('avg_train_samples_per_sec', []).append(perf_summary['avg_train_samples_per_sec'])
            history['perf'].setdefault('avg_eval_samples_per_sec', []).append(perf_summary['avg_eval_samples_per_sec'])
            history['perf'].setdefault('max_cuda_mem_MB', []).append(perf_summary['max_cuda_mem_MB'])
            history['perf'].setdefault('avg_flops_per_step', []).append(perf_summary['avg_flops_per_step'])

            # Checkpointing
            if is_main_process() and (epoch % args.ckpt_every == 0 or epoch == args.epochs):
                save_checkpoint(args.checkpoints_dir, f"vae_checkpoint.pt", model, opt, epoch, args)

            if is_main_process() and eval_metrics["elbo"] < best_elbo:
                best_elbo = eval_metrics["elbo"]
                save_checkpoint(args.checkpoints_dir, "vae_best_elbo.pt", model, opt, epoch, args, 
                              extra={"best_elbo": best_elbo})

            # Plot curves
            if is_main_process():
                plot_core_curves(history, save_path=os.path.join(args.plots_dir, "core_curves.png"))
                plot_recon_breakdown(history, save_path=os.path.join(args.plots_dir, "recon_breakdown.png"))
                plot_lr(history, save_path=os.path.join(args.plots_dir, "lr.png"))
                

            torch.cuda.empty_cache()
            
            epoch_time = time.time() - epoch_start
            if is_main_process():
                print(f"[Epoch {epoch}] Completed in {epoch_time:.2f}s\n")

            # Timeout check
            elapsed = time.time() - start_time_main
            if elapsed >= 14 * 3600 and is_main_process():
                print("[Timeout] Approaching time limit, saving and exiting...")
                # Save metrics incrementally
                with open(os.path.join(args.plots_dir, "metrics.json"), "w") as f:
                    json.dump(history, f, indent=4)
                break

        if getattr(args, 'profile', False) and is_main_process():
            print(prof.key_averages().table(sort_by="self_cuda_memory_usage", row_limit=10))

    # Final pathology detection evaluation
    if is_main_process():
        print("\n" + "="*60)
        print("FINAL PATHOLOGY DETECTION EVALUATION")
        print("="*60 + "\n")
        

        final_pathology_results = evaluate_pathology_detection(
            model=model,
            pathology_loader=pathology_loader,
            healthy_val_loader=val_loader,
            healthy_test_loader=test_loader,
            device=device,
            args=args,
            error_analyzer=error_analyzer,
            threshold_calibrator=threshold_calibrator,
            uncertainty_estimator=uncertainty_estimator,
            epoch='final'
        )
        
        history['pathology_detection']['final'] = final_pathology_results
                
        # Save final metrics
        with open(os.path.join(args.plots_dir, "metrics_final.json"), "w") as f:
            json.dump(history, f, indent=4)
        
        print("\n[Training Complete] All results saved.")

    if args.ddp and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()

if __name__ == "__main__":
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        main()