import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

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
        
        # Save hyperparameters to the checkpoint (excluding the model object)
        self.save_hyperparameters(ignore=['model'])
        
        # Initialize Exponential Moving Average
        # We wrap the inner model (UNet).
        self.ema = EMA(self.model.model, decay=getattr(config, 'ema_decay', 0.9999))

    def training_step(self, batch, batch_idx):
        # Lightning handles device placement automatically
        x0, mask, tooth_id, _ = parse_batch(batch, self.device)
        
        # Compute Loss
        loss = self.loss(diffusion=self.model, x0=x0, tooth_id=tooth_id, mask=mask, args=self.config)
        
        # Logging
        self.log('train/loss', loss, on_step=True, on_epoch=True, prog_bar=True, sync_dist=True)
        return loss

    def on_train_batch_end(self, outputs, batch, batch_idx):
        # Update EMA after every training step
        self.ema.update()

    def validation_step(self, batch, batch_idx):
        # Standard validation on the healthy validation set
        x0, mask, tooth_id, _ = parse_batch(batch, self.device)
        
        # We use the EMA model for validation.
        self.ema.store_and_copy()
        loss = self.loss(diffusion=self.model, x0=x0, tooth_id=tooth_id, mask=mask, args=self.config)
        self.ema.restore()

        self.log('val/loss', loss, on_epoch=True, sync_dist=True)

    def configure_optimizers(self):
        optimizer = AdamW(
            self.model.parameters(), 
            lr=self.config.lr, 
            weight_decay=self.config.weight_decay
        )
        
        scheduler = CosineAnnealingLR(
            optimizer, 
            T_max=self.config.epochs, 
            eta_min=1e-6
        )
        
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "epoch",
                "frequency": 1,
            },
        }

    # --- EMA State Handling ---
    # These hooks ensure EMA weights are saved/loaded with the checkpoint
    def on_save_checkpoint(self, checkpoint):
        checkpoint['ema_shadow'] = self.ema.shadow

    def on_load_checkpoint(self, checkpoint):
        if 'ema_shadow' in checkpoint:
            self.ema.shadow = checkpoint['ema_shadow']
            # Move shadow params to the correct device
            for k, v in self.ema.shadow.items():
                self.ema.shadow[k] = v.to(self.device)

    def loss(self, diffusion, x0, mask, tooth_id, args):
        """
        Compute pure epsilon prediction loss with optional masking.

        """
        bsz = x0.size(0)
        device = x0.device
        
        # Sample random timesteps
        t = torch.randint(0, diffusion.timesteps, (bsz,), device=device)
        
        # Forward diffusion
        x_t, noise = diffusion.q_sample(x0, t)
        
        # Predict epsilon
        eps_pred = diffusion.model(x_t, t, tooth_id)
        
        # Compute loss
        if mask is not None and args.use_mask_weighting:
            # Weight foreground higher
            weight = torch.where(mask > 0.5, 
                            torch.full_like(mask, args.mask_weight),
                            torch.full_like(mask, args.bg_weight))
            loss = ((eps_pred - noise) ** 2 * weight).mean()
        else:
            loss = F.mse_loss(eps_pred, noise)
        
        return loss










