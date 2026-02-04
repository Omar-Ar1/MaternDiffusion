from .models import UNet3D_Eps, UNet2D_Eps, GaussianDiffusion, VAE3D, VAE2D
from .data.datamodule import PathologyDataModule
import torch 

class ModelFactory:
    @staticmethod
    def create_model(config):
        if config.model == "diffusion":
            if config.dim == 3:
                unet = UNet3D_Eps(
                    in_ch=1,
                    base=config.base,
                    ch_mult=(1, 2, 4, 4),
                    mid_attn=True,
                    time_dim=config.time_dim
                )
            else:
                unet = UNet2D_Eps(
                    in_ch=1,
                    base=config.base,
                    ch_mult=(1, 2, 4, 4),
                    mid_attn=True,
                    time_dim=config.time_dim
                )
            
            diffusion = GaussianDiffusion(unet, config)
            return diffusion
        
        elif config.model == "vae":
            if config.dim == 3:
                return VAE3D(
                    in_channels=1,
                    base=config.base,
                    z_dim=config.z_dim
                )
            else:
                return VAE2D(
                    in_channels=1,
                    base=config.base,
                    z_dim=config.z_dim
                )
        
    @staticmethod
    def load_from_checkpoint(config, checkpoint_path, device):
        """Rebuilds the model and loads weights from a checkpoint."""
        print(f"[ModelFactory] Loading model from {checkpoint_path}...")
        
        # 1. Create Model Skeleton
        model = ModelFactory.create_model(config)
        model.to(device)
        
        # 2. Load Weights
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        
        state_dict = None
        ema_shadow = None
        
        if 'state_dict' in checkpoint:
            # Lightning checkpoint
            state_dict = checkpoint['state_dict']
            ema_shadow = checkpoint.get('ema_shadow')
        elif 'model_state_dict' in checkpoint:
            # Manual PyTorch checkpoint
            state_dict = checkpoint['model_state_dict']
            ema_shadow = checkpoint.get('ema_shadow')
        else:
            # Direct state dict
            state_dict = checkpoint

        # Clean state dict (remove 'model.' or 'diffusion.' prefixes if they exist)
        # DiffusionSystem wraps the model in 'self.model'
        new_state_dict = {}
        for k, v in state_dict.items():
            if k.startswith('model.'):
                new_state_dict[k[6:]] = v
            elif k.startswith('diffusion.'):
                new_state_dict[k[10:]] = v
            else:
                new_state_dict[k] = v
        
        # Prioritize EMA weights for inference if available
        if ema_shadow:
            print("[ModelFactory] Found EMA weights. Loading EMA shadow params...")
            # If it's a GaussianDiffusion wrapper, we load into model.model
            if hasattr(model, 'model'):
                target_model = model.model
            else:
                target_model = model
                
            model_dict = target_model.state_dict()
            # Clean EMA keys if needed (rare)
            ema_dict = {k: v for k, v in ema_shadow.items() if k in model_dict}
            model_dict.update(ema_dict)
            target_model.load_state_dict(model_dict)
        else:
            # Load standard weights
            # If it's a GaussianDiffusion wrapper, we load into model.model
            if hasattr(model, 'model'):
                model.model.load_state_dict(new_state_dict, strict=False)
            else:
                model.load_state_dict(new_state_dict, strict=False)
        
        model.eval()
        return model

class DataFactory:

    @staticmethod
    def create_datamodule(config):
        return PathologyDataModule(config)
