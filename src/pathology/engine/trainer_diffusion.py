import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
import numpy as np
import math 

# Assuming these imports exist in your project
from ..models import EMA
from ..utils import parse_batch

class DiffusionSystem(pl.LightningModule):
    def __init__(self, model, config):
        """
        Args:
            model: The GaussianDiffusion model instance.
            config: The configuration namespace.
        """
        super().__init__()
        self.model = model
        self.config = config
        
        self.save_hyperparameters(ignore=['model'])
        
        # Initialize EMA
        self.ema = EMA(self.model.model, decay=getattr(config, 'ema_decay', 0.9999))

    def setup(self, stage: str):
        """Handle compilation and other setup tasks after GPU pinning."""
        if getattr(self.config, 'compile', False):
            print(f"[Rank {self.global_rank}] Compiling inner model...")
            # We compile the U-Net inside the GaussianDiffusion
            self.model.model = torch.compile(
                self.model.model,
                mode=getattr(self.config, 'compile_mode', 'default'),
                dynamic=getattr(self.config, 'compile_dynamic', False)
            )

    def training_step(self, batch, batch_idx):
        if getattr(self.config, 'compile', False):
            torch.compiler.cudagraph_mark_step_begin()
            
        x0, mask, tooth_id, _, _ = parse_batch(batch, self.device)
        
        loss = self.loss(diffusion=self.model, x0=x0, tooth_id=tooth_id, mask=mask, args=self.config)
        
        # Log Learning Rate
        lr = self.trainer.optimizers[0].param_groups[0]['lr']
        self.log('train/lr', lr, on_step=True, prog_bar=True)
        self.log('train/loss', loss, on_step=True, on_epoch=True, prog_bar=True, sync_dist=True)
        
        return loss

    def on_train_batch_end(self, outputs, batch, batch_idx):
        self.ema.update()

    def on_after_backward(self):
        """Log gradient norms and histograms if enabled"""
        if self.config.log_gradients and self.global_step % self.config.log_every == 0:
            # 1. Total Global Gradient Norm
            grad_norm = 0.0
            for p in self.model.parameters():
                if p.grad is not None:
                    grad_norm += p.grad.data.norm(2).item() ** 2
            grad_norm = grad_norm ** 0.5
            self.log('grad/total_norm', grad_norm, on_step=True)

            # 2. Layer-wise Norms (Strategically selected for monitoring)
            for name, param in self.model.named_parameters():
                if param.grad is not None:
                    # Filter for critical paths:
                    # - 'time_mlp', 'label_emb', 'film': Conditioning flow
                    # - 'mid': Bottleneck stability
                    # - 'in_conv', 'down1', 'up1': Input/Output boundaries
                    # - 'out': Final residual prediction
                    targets = ['time_mlp', 'label_emb', 'film', 'mid', 'in_conv', 'down1', 'up1', 'out'] # 'matern_emb', 
                    if any(x in name for x in targets):
                        self.log(f'grad_norm/{name}', param.grad.data.norm(2), on_step=True)
                        
                        if self.config.log_histograms and self.global_step % (self.config.log_every * 10) == 0:
                            self.logger.experiment.add_histogram(f'grads/{name}', param.grad.data, self.global_step)
                            self.logger.experiment.add_histogram(f'weights/{name}', param.data, self.global_step)

    def validation_step(self, batch, batch_idx):
        if getattr(self.config, 'compile', False):
            torch.compiler.cudagraph_mark_step_begin()

        x0, mask, tooth_id, _, _ = parse_batch(batch, self.device)

        # Prepare Matern parameters for consistent validation
        kwargs_val = {}
        if self.config.matern_stochastic and self.config.noise_type == 'matern':
            rho_val = sum(self.config.matern_rho_range)/2
            nu_val = sum(self.config.matern_nu_range)/2
            rho = torch.full((x0.size(0),), rho_val, device=self.device)
            nu = torch.full((x0.size(0),), nu_val, device=self.device)
            kwargs_val = {'rho': rho, 'nu': nu}

        # 1. Calculate Raw Loss
        loss_raw = self.loss(self.model, x0, mask, tooth_id, self.config, log_metrics=False, **kwargs_val).clone()

        self.ema.store_and_copy()
        loss_ema = self.loss(diffusion=self.model, x0=x0, tooth_id=tooth_id, mask=mask, args=self.config, log_metrics=False, **kwargs_val).clone()

        if batch_idx == 0:
            self._log_visualizations(x0, tooth_id, **kwargs_val)

        self.ema.restore()
        self.log("val/loss_raw", loss_raw, on_epoch=True, sync_dist=True)
        self.log("val/loss_ema", loss_ema, on_epoch=True, sync_dist=True)
        
    def _log_visualizations(self, x0, tooth_id, **kwargs):
        t_vis = torch.full((x0.size(0),), 500, device=self.device)
        x_t, noise = self.model.q_sample(x0, t_vis, **kwargs)
        eps_pred = self.model.model(x_t, t_vis, tooth_id, **kwargs)
        x0_hat = self.model.predict_x0_from_eps(x_t, t_vis, eps_pred)
        params_tag = ""
        if 'rho' in kwargs:
            rho_val = kwargs['rho'][0].item()
            nu_val = kwargs['nu'][0].item()
            params_tag = f"_rho{rho_val:.1f}_nu{nu_val:.1f}"
        if x0.ndim == 5:
            d_idx = x0.shape[2] // 2  # Axial
            h_idx = x0.shape[3] // 2  # Coronal
            w_idx = x0.shape[4] // 2  # Sagittal

            def get_ortho_view(vol):
                vol = vol[0]  # Take first in batch
                axial = vol[:, d_idx, :, :]
                coronal = vol[:, :, h_idx, :]
                sagittal = vol[:, :, :, w_idx]
                return torch.cat([axial, coronal, sagittal], dim=2) 

            vis_x0 = get_ortho_view(x0)
            vis_hat = get_ortho_view(x0_hat)
            vis_diff = torch.abs(vis_x0 - vis_hat)

            self.logger.experiment.add_image(f"recon/1_x0_ortho{params_tag}", vis_x0.detach(), self.global_step)
            self.logger.experiment.add_image(f"recon/2_x0_hat_ortho{params_tag}", vis_hat.detach(), self.global_step)
            self.logger.experiment.add_image(f"recon/3_diff_ortho{params_tag}", vis_diff.detach(), self.global_step)

        # --- 2D Case (B, C, H, W) ---
        elif x0.ndim == 4:
            # Just take the first image in the batch
            vis_x0 = x0[0]
            vis_hat = x0_hat[0]
            vis_diff = torch.abs(vis_x0 - vis_hat)

            self.logger.experiment.add_image(f"recon/1_x0{params_tag}", vis_x0.detach(), self.global_step)
            self.logger.experiment.add_image(f"recon/2_x0_hat{params_tag}", vis_hat.detach(), self.global_step)
            self.logger.experiment.add_image(f"recon/3_diff{params_tag}", vis_diff.detach(), self.global_step)

    def configure_optimizers(self):
        optimizer = AdamW(
            self.model.parameters(), 
            lr=self.config.lr, 
            weight_decay=self.config.weight_decay
        )
        
        # 1. Linear Warmup Scheduler
        # Warmup for first 10 epochs (adjust based on total epochs)
        warmup_epochs = min(10, self.config.epochs // 5)
        warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
            optimizer, 
            start_factor=1e-3, 
            end_factor=1.0, 
            total_iters=warmup_epochs
        )
        
        # 2. Main Cosine Scheduler
        main_scheduler = CosineAnnealingLR(
            optimizer, 
            T_max=self.config.epochs - warmup_epochs, 
            eta_min=1e-6
        )
        
        # 3. Combine with SequentialLR
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[warmup_scheduler, main_scheduler],
            milestones=[warmup_epochs]
        )
        
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "epoch",
                "frequency": 1,
            },
        }

    def on_save_checkpoint(self, checkpoint):
        checkpoint['ema_shadow'] = self.ema.shadow

    def on_load_checkpoint(self, checkpoint):
        # --- HYPER-MODEL: Robust Key Mapping (Handle _orig_mod mismatch) ---
        # This mapping approach is more robust than fixed heuristics as it 
        # matches clean checkpoint keys to the actual keys of the current model.
        
        def normalize_dict(target_keys, source_dict):
            """Map source_dict keys to target_keys by stripping compilation prefixes."""
            clean_to_real = {k.replace("_orig_mod.", ""): k for k in target_keys}
            new_dict = {}
            for k, v in source_dict.items():
                clean_k = k.replace("_orig_mod.", "")
                if clean_k in clean_to_real:
                    new_dict[clean_to_real[clean_k]] = v
                else:
                    new_dict[k] = v
            return new_dict

        if 'state_dict' in checkpoint:
            checkpoint['state_dict'] = normalize_dict(self.state_dict().keys(), checkpoint['state_dict'])

        if 'ema_shadow' in checkpoint:
            # self.ema.model is the U-Net. We normalize its shadow keys.
            checkpoint['ema_shadow'] = normalize_dict(self.ema.model.state_dict().keys(), checkpoint['ema_shadow'])
            self.ema.shadow = checkpoint['ema_shadow']


    def loss(self, diffusion, x0, mask, tooth_id, args, log_metrics=True, **kwargs):
        bsz = x0.size(0)
        device = x0.device
        
        # Sample random timesteps
        t = torch.randint(0, diffusion.timesteps, (bsz,), device=device)
        
        # --- HYPER-MODEL: Stochastic Parameter Sampling ---
        if not kwargs and args.matern_stochastic and args.noise_type == 'matern':
            rho_min, rho_max = args.matern_rho_range
            nu_min, nu_max = args.matern_nu_range
            rho = torch.rand((bsz,), device=device) * (rho_max - rho_min) + rho_min
            nu = torch.rand((bsz,), device=device) * (nu_max - nu_min) + nu_min
            kwargs = {'rho': rho, 'nu': nu}
            
        x_t, noise = diffusion.q_sample(x0, t, **kwargs)
        eps_pred = diffusion.model(x_t, t, tooth_id, **kwargs)
        
        # --- FIXED: Dynamic Dimensions ---
        # If 3D (B,C,D,H,W) -> reduce over [1,2,3,4]
        # If 2D (B,C,H,W)   -> reduce over [1,2,3]
        spatial_dims = list(range(2, x0.ndim))
        
        # --- MSE Calculation ---
        if mask is not None and args.use_mask_weighting:
            weight = torch.where(mask > 0.5, 
                            torch.full_like(mask, args.mask_weight),
                            torch.full_like(mask, args.bg_weight))
            mse_elementwise = (eps_pred - noise) ** 2 * weight
            mse = mse_elementwise.mean(dim=spatial_dims) 
        else:
            mse_elementwise = F.mse_loss(eps_pred, noise, reduction='none')
            mse = mse_elementwise.mean(dim=spatial_dims)
            
        # --- MAHALANOBIS (WHITENED) LOSS ---
        if args.use_mahalanobis_loss and args.noise_type == "matern":
            # Whitened Objective: (eps - eps_pred)^T Sigma^-1 (eps - eps_pred)
            # In freq domain: Sum |FFT(err)|^2 / PSD
            # This is equivalent to predicting the whitened noise (which is standard Gaussian)
            
            err = eps_pred - noise
            # fft along spatial dims
            err_fft = torch.fft.rfftn(err, dim=spatial_dims)
            
            # Get Amplitude Spectrum A(k) = sqrt(PSD)
            amp_spec = diffusion.get_amplitude_spectrum(**kwargs).to(device)
            
            # Whitening: E_white = E_fft / A(k)
            # Re-scale such that the whitened loss has similar magnitude to standard loss
            # Standard MSE is mean(|E|^2) in spatial domain
            # By Parseval, it's roughly mean(|E_fft|^2) / N
            eps = 0.001 * amp_spec.mean()
            err_whitened = err_fft / (amp_spec + eps)
            
            # Complex magnitude squared: (real^2 + imag^2)
            mahalanobis_dist = (err_whitened.abs() ** 2).mean(dim=list(range(1, err_whitened.ndim)))
            
            # Scale adjustment: Standard Loss if noise was white would be mahalanobis_dist
            # We want the 'mahalanobis' flag to primarily RELATIVE weight frequencies.
            loss = mahalanobis_dist.mean()
            
            if log_metrics:
                self.log("train/mahalanobis_dist", loss, on_step=True, sync_dist=True)

        else:

            loss = mse.mean()

        # --- Logging ---
        if log_metrics:
            if self.global_step % self.config.log_every == 0:
                # self._log_spectral_gradients(eps_pred, noise, kwargs, spatial_dims, args)
                self._log_whitened_residual(eps_pred, noise, kwargs, spatial_dims, args)
                
            bucket = (t // 50).long() 
            
            for b in bucket.unique():
                self.log(
                    f"train/mse_t_bucket/{int(b)}",
                    mse[bucket == b].mean(),
                    on_step=True, prog_bar=False, sync_dist=True
                )

            self.log("debug/eps_mean", eps_pred.mean(), on_step=True)
            self.log("debug/eps_std", eps_pred.std(), on_step=True)
            if 'rho' in kwargs:
                self.log("matern/avg_rho", kwargs['rho'].mean(), on_step=True)
                self.log("matern/avg_nu", kwargs['nu'].mean(), on_step=True)
                rho_batch = kwargs['rho']
                mask_small = rho_batch < 3.0
                mask_large = rho_batch > 7.0
                mask_mid = (rho_batch >= 3.0) & (rho_batch <= 7.0)
                if mask_small.any(): self.log("matern/mse_rho_small", mse[mask_small].mean(), on_step=True, sync_dist=True)
                if mask_mid.any(): self.log("matern/mse_rho_mid", mse[mask_mid].mean(), on_step=True, sync_dist=True)
                if mask_large.any(): self.log("matern/mse_rho_large", mse[mask_large].mean(), on_step=True, sync_dist=True)

            raw_mse_val = F.mse_loss(eps_pred, noise).mean()
            self.log("train/raw_mse", raw_mse_val, on_step=True, sync_dist=True)

            if self.global_step % 200 == 0:
                self.logger.experiment.add_histogram("eps_hat/values", eps_pred.detach(), self.global_step)
                self.logger.experiment.add_histogram("noise/values", noise.detach(), self.global_step)

        return loss


    def _log_spectral_gradients(self, eps_pred, noise, kwargs, spatial_dims, args):
        """
        Computes and logs the magnitude of loss gradients per frequency bucket.
        This demonstrates the spectral bias of MSE vs Mahalanobis loss.
        """
        with torch.no_grad():
            err = eps_pred - noise
            # Spatial dims depend on 2D/3D (usually [1,2,3,4] or [1,2,3])
            err_fft = torch.fft.rfftn(err, dim=spatial_dims)
            # Average magnitude over batch and channels
            # err_fft is (B, C, [Spatial]) -> Average over B (dim 0) and C (dim 1)
            err_mag = err_fft.abs().mean(dim=(0, 1)) 
            
            # 1. Determine Radial Frequencies
            # We assume shape is consistent across batch
            shape = [err.shape[d] for d in spatial_dims]
            coords = []
            for i, s in enumerate(shape):
                # rfftn uses rfft on LAST dimension
                if i == len(shape) - 1:
                    freq = torch.fft.rfftfreq(s, device=err.device)
                else:
                    freq = torch.fft.fftfreq(s, device=err.device)
                coords.append(freq)
            
            grids = torch.meshgrid(*coords, indexing='ij')
            # Radial distance in frequency space
            radius = torch.stack(grids).norm(dim=0)
            
            # 2. Compute "Gradient Magnitude"
            # For MSE: |dL/dE(k)| propto |E(k)|
            # For Mahalanobis: |dL/dE(k)| propto |E(k)| / A(k)^2
            if args.use_mahalanobis_loss and args.noise_type == 'matern':
                # Note: amp_spec is sqrt(PSD). We divide by PSD = A(k)^2
                amp_spec = self.model.get_amplitude_spectrum(**kwargs).to(err.device)
                if amp_spec.ndim > len(spatial_dims):
                    amp_spec = amp_spec.mean(dim=0) # Average over batch if stochastic
                
                grad_spec = err_mag / (amp_spec**2 + 1e-8)
                prefix = "grad_spectral_balance/mahalanobis"
            else:
                grad_spec = err_mag
                prefix = "grad_spectral_balance/mse"

            # 3. Bucket by Radius
            # Max radius is ~0.5 (Nyquist)
            # Dividing into 10 buckets: 0-0.05, 0.05-0.1, ...
            max_r = radius.max().item()
            num_buckets = 5
            for i in range(num_buckets):
                r_start = (i / num_buckets) * max_r
                r_end = ((i + 1) / num_buckets) * max_r
                
                mask = (radius >= r_start) & (radius < r_end)
                if mask.any():
                    val = grad_spec[mask].mean()
                    bucket_name = ["Low", "Mid-Low", "Mid", "Mid-High", "High"][i]
                    self.log(f"{prefix}/{bucket_name}_freq", val, on_step=True)
                    
                    if i == 0: low_val = val
                    if i == 4: high_val = val
            
            # 4. Spectral Balance Metric: High / Low ratio
            # A value near 1.0 indicates perfect spectral balance (white gradient)
            # A value << 1.0 indicates low-frequency bias (typical of MSE on Matern)
            if 'low_val' in locals() and 'high_val' in locals() and low_val > 1e-8:
                self.log(f"{prefix}/balance_ratio_h_l", high_val / low_val, on_step=True)

    def _log_whitened_residual(self, eps_pred, noise, kwargs, spatial_dims, args):
        """
        Logs per-frequency *loss contributions* that directly support:
        - MSE: |E(k)|^2
        - Mahalanobis: |E(k)|^2 / S(k)  where S(k)=A(k)^2
        Also logs a flatness metric across buckets.
        """
        with torch.no_grad():
            err = eps_pred - noise
            E = torch.fft.rfftn(err, dim=spatial_dims)  # (B,C,...) complex

            # frequency grid (matches your amplitude construction: rfft on last dim)
            shape = [err.shape[d] for d in spatial_dims]
            coords = []
            for i, s in enumerate(shape):
                coords.append(torch.fft.rfftfreq(s, device=err.device) if i == len(shape)-1
                            else torch.fft.fftfreq(s, device=err.device))
            grids = torch.meshgrid(*coords, indexing='ij')
            radius = torch.stack(grids).norm(dim=0)  # (...), same as E spatial-freq shape

            # power per coefficient (mean over batch+channels)
            # IMPORTANT: use squared magnitude (energy), not abs mean
            raw = (E.abs() ** 2).mean(dim=(0, 1))  # (...)

            # exclude DC so "low" isn't dominated by a single coefficient
            dc_mask = radius > 0

            # Mahalanobis weighting if applicable
            if args.use_mahalanobis_loss and args.noise_type == "matern":
                A = self.model.get_amplitude_spectrum(**kwargs).to(err.device)

                # ensure A matches rfftn output last dim
                if A.shape[-1] != E.shape[-1]:
                    A = A[..., :E.shape[-1]]

                S = A ** 2

                white = raw / (S + 1e-12)               # |E|^2 / S  (loss contribution per mode)
                grad_energy = raw / (S + 1e-12) ** 2    # optional: |E|^2 / S^2 (gradient energy proxy)
                prefix = "spectral_whitening/mahalanobis"
            else:
                white = raw  # for MSE run, "white" equals raw; we still log under mse prefix
                grad_energy = raw
                prefix = "spectral_whitening/mse"

            # log-spaced buckets (better resolution at low frequencies)
            num_buckets = 5
            r = radius[dc_mask]
            rmin, rmax = r.min().item(), r.max().item()
            edges = torch.logspace(
                math.log10(rmin), math.log10(rmax),
                steps=num_buckets + 1, device=err.device
            )

            names = ["Low", "Mid-Low", "Mid", "Mid-High", "High"]
            vals_raw, vals_white = [], []
            for i in range(num_buckets):
                m = dc_mask & (radius >= edges[i]) & (radius < edges[i+1])
                if not m.any():
                    continue

                v_raw = raw[m].mean()
                v_white = white[m].mean()
                v_grad = grad_energy[m].mean()
                cnt = m.sum().float()

                self.log(f"{prefix}/raw_{names[i]}", v_raw, on_step=True)
                self.log(f"{prefix}/white_{names[i]}", v_white, on_step=True)
                self.log(f"{prefix}/gradE_{names[i]}", v_grad, on_step=True)   # secondary plot
                self.log(f"{prefix}/count_{names[i]}", cnt, on_step=True)

                vals_raw.append(v_raw)
                vals_white.append(v_white)

            # Flatness metrics (use log-scale to avoid domination by scale)
            if len(vals_white) >= 3:
                v = torch.stack(vals_white)
                lv = torch.log(v + 1e-12)
                self.log(f"{prefix}/flatness_logstd", lv.std(), on_step=True)          # smaller = flatter
                self.log(f"{prefix}/balance_high_low", v[-1] / (v[0] + 1e-12), on_step=True)
