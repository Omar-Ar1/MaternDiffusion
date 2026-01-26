import numpy as np

def cosine_beta(epoch, total_epochs, warmup_epochs=10, beta_max=1.0, cycles=1):
    """Cosine annealing schedule for Beta-VAE."""
    if epoch < warmup_epochs:
        return 0.0
        
    progress = (epoch - warmup_epochs) / max(1, total_epochs - warmup_epochs)
    if cycles > 1:
        progress = (progress * cycles) % 1.0
        
    return beta_max * 0.5 * (1 - np.cos(np.pi * progress))

def capacity_schedule(epoch, total_epochs, C_max=25.0, start_frac=0.2):
    """Linear capacity increase for info-VAE."""
    start_epoch = int(total_epochs * start_frac)
    if epoch < start_epoch:
        return 0.0
    
    progress = (epoch - start_epoch) / max(1, total_epochs - start_epoch)
    return min(C_max, C_max * progress)

def get_schedules(epoch, config):
    """Helper to extract current beta/C values from config."""
    beta = cosine_beta(
        epoch, config.epochs, 
        warmup_epochs=getattr(config, 'beta_warmup_epochs', 0),
        beta_max=getattr(config, 'beta_max', 1.0)
    )
    return beta