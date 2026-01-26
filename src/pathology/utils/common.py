import os
import random
import yaml
import numpy as np
import torch
import torch.distributed as dist
from pathlib import Path

def set_seed(seed: int = 42):
    """Sets seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.set_float32_matmul_precision("high")
        
def ensure_dir(path: str):
    """Creates directory if it doesn't exist."""
    Path(path).mkdir(parents=True, exist_ok=True)

def load_config(path: str = "config.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)

def is_dist():
    return dist.is_available() and dist.is_initialized()

def get_rank():
    return dist.get_rank() if is_dist() else 0

def is_main_process():
    return get_rank() == 0

def sanitize_json(obj):
    if isinstance(obj, dict): return {k: sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list): return [sanitize_json(v) for v in obj]
    if isinstance(obj, (np.integer, int)): return int(obj)
    if isinstance(obj, (np.floating, float)): return float(obj)
    if isinstance(obj, np.ndarray): return obj.tolist()
    return obj