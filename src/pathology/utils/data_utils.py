import torch

def parse_batch(batch, device, masked_loss=False):
    """
    Standardizes batch unpacking for Healthy (3 items) vs Pathological (4 items).
    Returns: volume, mask, tooth_id, info
    """
    # Move main tensors to device
    volume = batch[0].to(device, non_blocking=True)
    mask = batch[1].to(device, non_blocking=True) if batch[1] is not None else None
    tooth_id = None
    if len(batch) >= 3:
        tooth_id = batch[2].to(device, non_blocking=True) if batch[2] is not None else None
    
    # Handle extra info (pathologies) if present
    info = None
    if len(batch) == 4:
        info = batch[3] # Usually list of strings, keep on CPU
    
    return volume, mask, tooth_id, info