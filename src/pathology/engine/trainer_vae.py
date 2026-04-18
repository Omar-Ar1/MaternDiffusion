import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from monai.losses.ssim_loss import SSIMLoss

from ..losses import vae_loss
from ..utils import parse_batch

class VAESystem(pl.LightningModule):
    def __init__(self, model, config):
        """
        PyTorch Lightning System for training VAE models.
        
        Args:
            model: The VAE model (e.g., VAE3D).
            config: Configuration object.
        """
        super().__init__()
        self.model = model
        self.config = config
        self.save_hyperparameters(ignore=['model'])
        
        # Spatial dimensions affect loss components like SSIM and visualization
        self.spatial_dims = 3 if getattr(config, 'dim', 3) == 3 else 2
        self.ssim_module = SSIMLoss(
            spatial_dims=self.spatial_dims, 
            data_range=2.0, 
            win_size=5
        )

    def setup(self, stage: str):
        """Handle compilation after GPU pinning."""
        if getattr(self.config, 'compile', False):
            print(f"[Rank {self.global_rank}] Compiling VAE model...")
            self.model = torch.compile(
                self.model,
                mode=getattr(self.config, 'compile_mode', 'default'),
                dynamic=getattr(self.config, 'compile_dynamic', False)
            )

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
                    # - 'enc_head', 'enc_tail', 'dec_out': Boundaries
                    # - 'mu_head', 'logvar_head': Latent space stability
                    # - 'film': Conditioning updates
                    targets = ['enc_head', 'enc_tail', 'dec_out', 'mu_head', 'logvar_head', 'film']
                    if any(x in name for x in targets):
                        self.log(f'grad_norm/{name}', param.grad.data.norm(2), on_step=True)
                        
                        if self.config.log_histograms and self.global_step % (self.config.log_every * 10) == 0:
                            self.logger.experiment.add_histogram(f'grads/{name}', param.grad.data, self.global_step)
                            self.logger.experiment.add_histogram(f'weights/{name}', param.data, self.global_step)

    def training_step(self, batch, batch_idx):
        if getattr(self.config, 'compile', False):
            torch.compiler.cudagraph_mark_step_begin()
            
        x, mask, tooth_id, _, _ = parse_batch(batch, self.device)
        
        # Forward Pass
        # VAE3D returns: x_hat, mu, logvar, entropy_map
        outputs = self.model(x, tooth_id)
        x_hat, mu, logvar = outputs[0], outputs[1], outputs[2]
        
        # Hyperparameters for loss
        beta = getattr(self.config, 'beta', 1.0)
        C_t = getattr(self.config, 'C_t', 0.0) # Optional latent capacity bottleneck
        
        # Loss Calculation
        total_loss, recon_loss, kl, base, ssim_l, grad_l, psnr_val = vae_loss(
            x, x_hat, mu, logvar,
            beta=beta,
            C_t=C_t,
            mode=getattr(self.config, 'vae_mode', 'huber'),
            delta=getattr(self.config, 'huber_delta', 0.02),
            use_ssim=getattr(self.config, 'use_ssim', True),
            ssim_weight=getattr(self.config, 'ssim_weight', 0.5),
            use_grad=getattr(self.config, 'use_grad', True),
            grad_weight=getattr(self.config, 'grad_weight', 0.1),
            mask=mask if getattr(self.config, 'use_mask_in_loss', True) else None,
            ssim_module=self.ssim_module
        )
        
        # Logging
        self.log('train/loss', total_loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log('train/recon_loss', recon_loss, on_step=True)
        self.log('train/kl', kl, on_step=True)
        self.log('train/psnr', psnr_val, on_step=True)
        
        # Log Learning Rate
        lr = self.trainer.optimizers[0].param_groups[0]['lr']
        self.log('train/lr', lr, on_step=True)
        
        return total_loss

    def validation_step(self, batch, batch_idx):
        x, mask, tooth_id, _, _ = parse_batch(batch, self.device)
        
        outputs = self.model(x, tooth_id)
        x_hat, mu, logvar = outputs[0], outputs[1], outputs[2]
        
        total_loss, recon_loss, kl, _, _, _, psnr_val = vae_loss(
            x, x_hat, mu, logvar,
            beta=1.0,
            C_t=0.0,
            mode=getattr(self.config, 'vae_mode', 'huber'),
            mask=mask if getattr(self.config, 'use_mask_in_loss', True) else None,
            ssim_module=self.ssim_module
        )
        
        self.log('val/loss', total_loss, on_epoch=True, prog_bar=True)
        self.log('val/recon_loss', recon_loss, on_epoch=True)
        self.log('val/kl', kl, on_epoch=True)
        self.log('val/psnr', psnr_val, on_epoch=True)

        if batch_idx == 0:
            self._log_visualizations(x, x_hat)
            
        return total_loss

    def _log_visualizations(self, x, x_hat):
        """Helper to log visualizations for both 2D and 3D data"""
        if self.logger is None:
            return

        # --- 3D Case (B, C, D, H, W) ---
        if x.ndim == 5:
            d_idx = x.shape[2] // 2  # Axial
            h_idx = x.shape[3] // 2  # Coronal
            w_idx = x.shape[4] // 2  # Sagittal

            def get_ortho_view(vol):
                vol = vol[0]  # Take first in batch
                axial = vol[:, d_idx, :, :]
                coronal = vol[:, :, h_idx, :]
                sagittal = vol[:, :, :, w_idx]
                return torch.cat([axial, coronal, sagittal], dim=2) 

            vis_x = get_ortho_view(x)
            vis_hat = get_ortho_view(x_hat)
            vis_diff = torch.abs(vis_x - vis_hat)

            self.logger.experiment.add_image("recon/1_input_ortho", vis_x, self.global_step)
            self.logger.experiment.add_image("recon/2_recon_ortho", vis_hat, self.global_step)
            self.logger.experiment.add_image("recon/3_diff_ortho", vis_diff, self.global_step)

        # --- 2D Case (B, C, H, W) ---
        elif x.ndim == 4:
            vis_x = x[0]
            vis_hat = x_hat[0]
            vis_diff = torch.abs(vis_x - vis_hat)

            self.logger.experiment.add_image("recon/1_input", vis_x, self.global_step)
            self.logger.experiment.add_image("recon/2_recon", vis_hat, self.global_step)
            self.logger.experiment.add_image("recon/3_diff", vis_diff, self.global_step)

    def configure_optimizers(self):
        optimizer = AdamW(
            self.model.parameters(), 
            lr=self.config.lr, 
            weight_decay=self.config.weight_decay
        )
        
        # 1. Linear Warmup Scheduler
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
