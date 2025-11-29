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
        for k, v in self.model.state_dict().items():
            v = v.to(self.shadow[k].device)
            if v.dtype.is_floating_point:
                self.shadow[k].lerp_(v, 1.0 - self.decay)
            else:
                self.shadow[k] = v.clone()

    @torch.no_grad()
    def store_and_copy(self):
        """Store current model params and load EMA weights."""
        self.backup = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
        self.model.load_state_dict(self.shadow, strict=False)

    @torch.no_grad()
    def restore(self):
        """Restore original model weights."""
        if hasattr(self, 'backup'):
            self.model.load_state_dict(self.backup, strict=False)
            delattr(self, 'backup')