import numpy as np
import torch
import threading
import queue
import time
import opensimplex
from typing import Tuple, Optional
from scipy.special import erfinv

# ============================================================================
# 1. Core Noise Generation Logic
# ============================================================================

def gaussianize_fast(field: torch.Tensor, device: str) -> torch.Tensor:
    """
    Fast rank-based Gaussianization in PyTorch.
    Transforms distribution to N(0,1) while preserving structure.
    """
    original_shape = field.shape
    flat = field.flatten()

    # Get ranks
    sorted_indices = torch.argsort(flat)
    ranks = torch.empty_like(sorted_indices, dtype=torch.float32, device=device)
    ranks[sorted_indices] = torch.arange(1, len(flat) + 1, dtype=torch.float32, device=device)

    # Map to uniform [0, 1]
    u = (ranks - 0.5) / len(flat)

    # Inverse normal CDF
    z = torch.sqrt(torch.tensor(2.0, device=device)) * torch.erfinv(2 * u - 1)
    
    return z.reshape(original_shape)

def snoise3_fractal_3d(
    D, H, W,
    feature_size=32.0,
    octaves=4,
    gamma=0.5,
    seed=0,
    device="cuda"
) -> torch.Tensor:
    """
    Generates 3D fractal Simplex noise using OpenSimplex.
    """
    # Coordinate arrays
    d_idx = np.arange(0, D, dtype=np.float32)
    h_idx = np.arange(0, H, dtype=np.float32)
    w_idx = np.arange(0, W, dtype=np.float32)

    fbm = np.zeros((D, H, W), dtype=np.float32)
    current_feature_size = feature_size
    amplitude = 1.0

    # Accumulate octaves
    for i in range(octaves):
        # New seed per octave prevents artifact stacking
        noise_generator = opensimplex.OpenSimplex(seed=seed + (i * 1000))
        
        # noise3array returns (Z, Y, X) -> (D, H, W)
        noise_layer = noise_generator.noise3array(
            x=w_idx / current_feature_size, 
            y=h_idx / current_feature_size, 
            z=d_idx / current_feature_size
        )
        
        fbm += amplitude * noise_layer
        current_feature_size /= 2.0
        amplitude *= gamma

    # Move to GPU once at the end
    tensor_fbm = torch.from_numpy(fbm).float().to(device)
    return tensor_fbm

def generate_single_noise(
    shape: Tuple[int, int, int],
    seed: int,
    variant: str = "simplex_fbm_gauss",
    device: str = "cuda"
) -> torch.Tensor:
    """
    Worker function to generate a single noise volume.
    """
    D, H, W = shape
    
    if variant == "simplex_raw": 
        noise = snoise3_fractal_3d(D, H, W, octaves=1, seed=seed, device=device)
    elif variant == "simplex_raw_gauss":
        raw = snoise3_fractal_3d(D, H, W, octaves=1, seed=seed, device=device)
        noise = gaussianize_fast(raw, device=device)
    elif variant == "simplex_fbm":
        noise = snoise3_fractal_3d(D, H, W, octaves=4, seed=seed, device=device)
    elif variant == "simplex_fbm_gauss":
        raw = snoise3_fractal_3d(D, H, W, octaves=4, seed=seed, device=device)
        noise = gaussianize_fast(raw, device=device)
    else:
        raise ValueError(f"Unknown variant: {variant}")
    
    return noise

# ============================================================================
# 2. Strategy Implementation: Cached & Async
# ============================================================================

class CachedSimplexNoise:
    """
    Strategy 1 (Recommended): Pre-computes a bank of noise volumes.
    Fastest during training, but uses more VRAM/RAM.
    """
    def __init__(
        self, 
        shape: Tuple[int, int, int], 
        cache_size: int = 100, 
        variant: str = "simplex_fbm_gauss",
        device: str = "cuda"
    ):
        self.shape = shape
        self.device = device
        self.cache_size = cache_size
        self.cache = []
        
        print(f"[Simplex] Pre-generating {cache_size} noise volumes (Shape: {shape})...")
        t0 = time.time()
        
        for i in range(cache_size):
            # We use a unique seed for every item in cache
            noise = generate_single_noise(shape, seed=i, variant=variant, device=device)
            self.cache.append(noise)
            
        print(f"[Simplex] Cache filled in {time.time() - t0:.2f}s.")

    def sample(self, batch_size: int) -> torch.Tensor:
        """Returns a batch of noise tensors randomly sampled from cache."""
        indices = torch.randint(0, self.cache_size, (batch_size,))
        batch = torch.stack([self.cache[i] for i in indices])
        return batch # Shape: (B, D, H, W)


class AsyncSimplexNoise:
    """
    Strategy 2: Background Thread.
    Good if 'cache_size' fits in memory is too small for your dataset size,
    or if you want infinite non-repeating variations.
    """
    def __init__(
        self, 
        shape: Tuple[int, int, int], 
        queue_size: int = 20, 
        variant: str = "simplex_fbm_gauss",
        device: str = "cuda"
    ):
        self.shape = shape
        self.device = device
        self.variant = variant
        self.queue = queue.Queue(maxsize=queue_size)
        self.running = True
        self.seed_counter = 0
        
        # Start background worker
        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.thread.start()
        print(f"[Simplex] Async worker started.")

    def _worker(self):
        while self.running:
            if not self.queue.full():
                # CPU generation is the bottleneck, so we do it here
                try:
                    # Generate on CPU or GPU based on preference. 
                    # Generating on CPU prevents interrupting GPU training loop, 
                    # but Gaussianization is faster on GPU.
                    noise = generate_single_noise(
                        self.shape, 
                        seed=self.seed_counter, 
                        variant=self.variant, 
                        device=self.device
                    )
                    self.queue.put(noise)
                    self.seed_counter += 1
                except Exception as e:
                    print(f"Noise gen error: {e}")
            else:
                time.sleep(0.1)

    def sample(self, batch_size: int) -> torch.Tensor:
        batch_list = []
        for _ in range(batch_size):
            # Get from queue (blocking if empty, which shouldn't happen if queue_size > batch_size)
            batch_list.append(self.queue.get())
        
        return torch.stack(batch_list)

    def __del__(self):
        self.running = False

class OnTheFlySimplexNoise:
    """
    Strategy 3: Generates noise strictly when requested.
    Slowest, but uses zero extra memory.
    """
    def __init__(self, shape, variant="simplex_fbm_gauss", device="cuda"):
        self.shape = shape
        self.variant = variant
        self.device = device
        self.seed = 0

    def sample(self, batch_size: int) -> torch.Tensor:
        batch = []
        for _ in range(batch_size):
            # Generate sequentially
            noise = generate_single_noise(self.shape, self.seed, self.variant, self.device)
            batch.append(noise)
            self.seed += 1
        return torch.stack(batch)
    
# ============================================================================
# 2. Benchmark Function
# ============================================================================

def benchmark_noise_generators(
    shape: Tuple[int, int, int] = (32, 64, 64), # Adjusted default to run faster
    batch_size: int = 4,
    num_samples: int = 20,
    device: str = 'cuda'
):
    """
    Compare performance of all strategies.
    """
    print(f"\n{'='*70}")
    print(f"Benchmarking Simplex Noise Generators")
    print(f"Shape: {shape}, Batch: {batch_size}, Total Samples: {num_samples}")
    print(f"{'='*70}\n")
    
    # ---------------------------------------------------------
    # Strategy 1: Cached
    # ---------------------------------------------------------
    print("1. CachedSimplexNoise")
    # Note: cache_size needs to be enough to not seem trivial, but small enough to init fast
    cached = CachedSimplexNoise(shape, cache_size=max(50, batch_size*2), device=device)
    
    torch.cuda.synchronize() if device == 'cuda' else None
    start = time.time()
    
    iterations = max(1, num_samples // batch_size)
    for _ in range(iterations):
        _ = cached.sample(batch_size)
        
    torch.cuda.synchronize() if device == 'cuda' else None
    cached_time = time.time() - start
    
    print(f"   Time: {cached_time:.3f}s | Speed: {num_samples/cached_time:.1f} samples/sec")

    
    # ---------------------------------------------------------
    # Strategy 2: Async
    # ---------------------------------------------------------
    print("2. AsyncSimplexNoise")
    # Map 'noise' arg from your snippet to 'variant'
    async_gen = AsyncSimplexNoise(shape=shape, queue_size=max(20, batch_size*2), variant="simplex_raw", device=device)
    
    print("   (Warming up queue...)")
    time.sleep(2.0)  # Let queue fill
    
    torch.cuda.synchronize() if device == 'cuda' else None
    start = time.time()
    
    for _ in range(iterations):
        _ = async_gen.sample(batch_size)
        
    torch.cuda.synchronize() if device == 'cuda' else None
    async_time = time.time() - start
    
    print(f"   Time: {async_time:.3f}s | Speed: {num_samples/async_time:.1f} samples/sec")
    print(f"   Queue status: {async_gen.get_queue_status()}\n")
    async_gen.stop()
    
    # ---------------------------------------------------------
    # Strategy 3: On-the-fly
    # ---------------------------------------------------------
    print("3. OnTheFlySimplexNoise")
    on_the_fly = OnTheFlySimplexNoise(shape, device=device)
    
    torch.cuda.synchronize() if device == 'cuda' else None
    start = time.time()
    
    for _ in range(iterations):
        _ = on_the_fly.sample(batch_size)
        
    torch.cuda.synchronize() if device == 'cuda' else None
    otf_time = time.time() - start
    
    print(f"   Time: {otf_time:.3f}s | Speed: {num_samples/otf_time:.1f} samples/sec\n")
    
    # ---------------------------------------------------------
    # Baseline: Pure Gaussian
    # ---------------------------------------------------------
    print("4. Baseline: torch.randn (Gaussian)")
    
    torch.cuda.synchronize() if device == 'cuda' else None
    start = time.time()
    
    for _ in range(iterations):
        _ = torch.randn(batch_size, *shape, device=device)
        
    torch.cuda.synchronize() if device == 'cuda' else None
    gaussian_time = time.time() - start
    
    print(f"   Time: {gaussian_time:.3f}s | Speed: {num_samples/gaussian_time:.1f} samples/sec\n")
    
    # ---------------------------------------------------------
    # Summary
    # ---------------------------------------------------------
    print(f"{'='*70}")
    print("Summary (Speedup factor vs On-the-fly):")
    print(f"   Cached:   {otf_time/cached_time:.1f}x faster")
    print(f"   Async:    {otf_time/async_time:.1f}x faster")
    print(f"   Gaussian: {otf_time/gaussian_time:.1f}x faster")
    print(f"{'='*70}\n")

    
if __name__ == "__main__":
    benchmark_noise_generators(
        shape=(32, 64, 64),
        batch_size=4,
        num_samples=20 
    )