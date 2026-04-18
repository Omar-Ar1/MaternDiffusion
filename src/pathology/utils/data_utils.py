import torch

def parse_batch(batch, device, masked_loss=False):
    """
    Standardizes batch unpacking for Healthy (2-3 items) vs Pathological (4 items).
    Returns: volume, mask, tooth_id, info, patient_id
    """
    # Move main tensors to device
    volume = batch[0].to(device, non_blocking=True)
    mask = batch[1].to(device, non_blocking=True) if batch[1] is not None else None
    
    tooth_id = None
    patient_id = None
    info = None

    if len(batch) >= 3:
        item2 = batch[2]
        if item2 is None:
            pass  # e.g. AnomalousMRIDataset returns None for tooth_id
        elif isinstance(item2, (str, list, tuple)) and not isinstance(item2, torch.Tensor):
            # MRI healthy: item2 is the subject string (or list of strings from collation)
            patient_id = item2 if isinstance(item2, str) else item2[0]
        else:
            tooth_id = item2.to(device, non_blocking=True)
    
    # Handle extra info (pathologies or patient_id) if present
    if len(batch) == 4:
        item3 = batch[3]
        info = item3  # Usually list of strings, keep on CPU
        # For MRI anomalous, item3 is the sample_id (patient ID)
        if isinstance(item3, str):
            patient_id = item3
        elif isinstance(item3, (list, tuple)) and len(item3) > 0 and isinstance(item3[0], str):
            patient_id = item3[0]
    
    return volume, mask, tooth_id, info, patient_id