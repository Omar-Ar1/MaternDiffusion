import time
import torch

class PerfTracker:
    """Tracks training speed and memory usage."""
    def __init__(self, device, ddp=False):
        self.device = device
        self.ddp = ddp
        self.reset()

    def reset(self):
        self.start_time = None
        
    def start(self, phase: str):
        self.phase = phase
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        self.start_time = time.perf_counter()

    def stop(self, n_samples: int = 0):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        
        duration = time.perf_counter() - self.start_time
        peak_mem = torch.cuda.max_memory_allocated() / (1024 ** 2) if torch.cuda.is_available() else 0
        
        return duration, peak_mem