import torch.nn as nn
import torch


class EMA(nn.Module):
    """Exponential Moving Average for stable sampling."""
    def __init__(self, model: nn.Module, decay: float = 0.9999):
        super().__init__()
        self.decay = decay
        self.model = model
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self):
        """Update shadow weights with exponential moving average."""
        # Avoid state_dict() as it's slow (clones tensors)
        # Use named_parameters and named_buffers for direct access
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                # Ensure device consistency
                if self.shadow[name].device != param.device:
                    self.shadow[name] = self.shadow[name].to(param.device)
                self.shadow[name].lerp_(param.data, 1.0 - self.decay)
                
        for name, buffer in self.model.named_buffers():
            # Ensure device consistency
            if self.shadow[name].device != buffer.device:
                self.shadow[name] = self.shadow[name].to(buffer.device)
            self.shadow[name].copy_(buffer.data)

    @torch.no_grad()
    def store_and_copy(self):
        """Store current model params and load EMA weights."""
        self.backup = {name: param.data.clone() for name, param in self.model.named_parameters()}
        self.backup.update({name: buffer.data.clone() for name, buffer in self.model.named_buffers()})
        
        for name, param in self.model.named_parameters():
             # Ensure devices match before in-place copy
             if self.shadow[name].device != param.device:
                 self.shadow[name] = self.shadow[name].to(param.device)
             param.data.copy_(self.shadow[name])
        for name, buffer in self.model.named_buffers():
             # Ensure devices match before in-place copy
             if self.shadow[name].device != buffer.device:
                 self.shadow[name] = self.shadow[name].to(buffer.device)
             buffer.data.copy_(self.shadow[name])

    @torch.no_grad()
    def restore(self):
        """Restore original model weights."""
        if hasattr(self, 'backup'):
            for name, param in self.model.named_parameters():
                param.data.copy_(self.backup[name])
            for name, buffer in self.model.named_buffers():
                buffer.data.copy_(self.backup[name])
            delattr(self, 'backup')