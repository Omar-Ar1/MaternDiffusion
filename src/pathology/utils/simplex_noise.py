"""
Efficient 3D Simplex Noise Generation for Diffusion Models
============================================================

Three strategies provided:
1. Pre-computed Cache (Fastest, Recommended)
2. Async Background Generation (Best for long training)
3. Optimized On-the-fly (Fallback)

Usage Example:
-------------
# Strategy 1: Cache (recommended for most cases)
noise_gen = CachedSimplexNoise(
    shape=(64, 64, 32),
    cache_size=2000,
    device='cuda'
)

# Strategy 2: Async (best for very long training)
noise_gen = AsyncSimplexNoise(
    shape=(64, 64, 32),
    queue_size=50,
    device='cuda'
)

# In training loop
noise = noise_gen.sample(batch_size=4)  # Returns (B, D, H, W) on device
"""

import numpy as np
import torch
import threading
import queue
import time
from typing import Tuple, Optional, Sequence
from scipy.special import erfinv
from scipy.stats import rankdata
import noise
from fastsimplex import  noise3

# ============================================================================
# Core Noise Generation Functions (Optimized)
# ============================================================================

def snoise3_fbm_3d_vectorized_bis(
    D: int, H: int, W: int,
    octaves: int = 6,
    lacunarity: float = 2.0,
    gain: float = 0.5,
    base_freq: float = 1/64,
    seed: int = 0
) -> np.ndarray:
    """
    Generates 3D Simplex Fractional Brownian Motion (FBM) using the 'noise' library.
    This implementation is vectorized for efficiency via numpy.vectorize.

    Args:
        D (int): Depth of the 3D volume.
        H (int): Height of the 3D volume.
        W (int): Width of the 3D volume.
        octaves (int): The number of noise functions to sum. Higher values add more detail.
        lacunarity (float): The frequency multiplier between successive octaves.
        gain (float): The amplitude multiplier between successive octaves.
        base_freq (float): The starting frequency for the first octave.
        seed (int): Seed for the noise generation.

    Returns:
        np.ndarray: A (D, H, W) numpy array containing the 3D Simplex FBM noise.
    """
    # Create coordinate grids
    z_coords, y_coords, x_coords = np.mgrid[0:D, 0:H, 0:W].astype(np.float32)

    # Scale coordinates by base frequency
    x_coords *= base_freq
    y_coords *= base_freq
    z_coords *= base_freq

    # Flatten coordinates for vectorized application of the scalar noise function
    x_flat = x_coords.ravel()
    y_flat = y_coords.ravel()
    z_flat = z_coords.ravel()

    # Create a vectorized version of noise.snoise3
    vectorized_snoise3 = np.vectorize(
        lambda x_val, y_val, z_val: noise.pnoise3(
            x_val, y_val, z_val,
            octaves=octaves,
            persistence=gain,
            lacunarity=lacunarity,
            base=seed

            #base=seed # Pass the seed for reproducibility
        )
    )

    # Apply the vectorized function to the flattened coordinate arrays
    field_flat = vectorized_snoise3(x_flat, y_flat, z_flat)

    # Reshape the flattened field back to the original 3D shape
    field = field_flat.reshape(D, H, W)

    return field.astype(np.float32)

def snoise3_fbm_3d_vectorized(
    D: int, H: int, W: int,
    octaves: int = 6,
    lacunarity: float = 2.0,
    gain: float = 0.5,
    base_freq: float = 1/64,
    seed: int = 0,
    device: str = "cuda", 
) -> np.ndarray:
    """
    Generates 3D Simplex Fractional Brownian Motion (FBM) using the 'noise' library.
    This implementation is vectorized for efficiency via numpy.vectorize.

    Args:
        D (int): Depth of the 3D volume.
        H (int): Height of the 3D volume.
        W (int): Width of the 3D volume.
        octaves (int): The number of noise functions to sum. Higher values add more detail.
        lacunarity (float): The frequency multiplier between successive octaves.
        gain (float): The amplitude multiplier between successive octaves.
        base_freq (float): The starting frequency for the first octave.
        seed (int): Seed for the noise generation.

    Returns:
        np.ndarray: A (D, H, W) numpy array containing the 3D Simplex FBM noise.
    """
    # Create coordinate grids
    x = torch.linspace(-1, 1, 64)
    y = torch.linspace(-1, 1, 64)
    z = torch.linspace(-1, 1, 32)
    X, Y, Z = torch.meshgrid(x, y, z, indexing="ij")

    noise = noise3(X, Y, Z, octaves=octaves, persistence=gain, lacunarity=lacunarity, seed=seed)

    return noise

def gaussianize_fast(field: torch.Tensor, device: str = "cuda") -> torch.Tensor:
    """
    Fast rank-based Gaussianization in PyTorch.
    Transforms any distribution to approximately N(0,1) while preserving rank order.
    """
    original_shape = field.shape
    flat = field.flatten()

    # Get ranks using double argsort trick
    sorted_indices = torch.argsort(flat)
    ranks = torch.empty_like(sorted_indices, device=device, dtype=torch.float32)
    ranks[sorted_indices] = torch.arange(1, len(flat) + 1, device="cuda", dtype=torch.float32)

    # Map to uniform [0, 1]
    u = (ranks - 0.5) / len(flat)

    # Inverse normal CDF via erfinv
    z = torch.sqrt(torch.tensor(2.0)) * torch.erfinv(2 * u - 1)

    return z.reshape(original_shape)



def snoise3_raw(X, Y, Z, seed=0):
    """Raw simplex noise (1 octave)."""
    return noise3(X, Y, Z, octaves=1, persistence=1.0, lacunarity=1.0, seed=seed)

def snoise3_fractal_3d(
    D, H, W,
    feature_size=64.0, # RENAMED: Corresponds to 'frequency' in simplex.py (wavelength)
    octaves=6,
    gamma=0.8,         # Corresponds to 'persistence' in simplex.py
    seed=0,
    device="cuda"
):
    """
    Corrected 3D fractal Simplex noise matching AnoDDPM logic.
    """
    # 1. Use pixel coordinates (0 to H) instead of -1 to 1
    # This matches simplex.py: "z, y, x = [np.arange(0, end) for end in shape]"
    x_idx = torch.arange(D, device=device, dtype=torch.float32)
    y_idx = torch.arange(H, device=device, dtype=torch.float32)
    z_idx = torch.arange(W, device=device, dtype=torch.float32)

    X, Y, Z = torch.meshgrid(x_idx, y_idx, z_idx, indexing="ij")

    fbm = torch.zeros_like(X)

    # Current frequency (wavelength) starts at the base feature size
    current_feature_size = feature_size
    amplitude = 1.0

    # Manual octave summation
    for i in range(octaves):
        # Matches simplex.py logic:
        # noise += amplitude * noise3array(x / frequency, ...)

        fbm += amplitude * snoise3_raw(
            X / current_feature_size,
            Y / current_feature_size,
            Z / current_feature_size,
            seed + i
        )

        # Matches simplex.py: frequency /= 2 (so coordinates get larger, features get smaller)
        # amplitude *= persistence
        current_feature_size /= 2.0
        amplitude *= gamma

    return fbm

def generate_single_noise(
    D: int, H: int, W: int,
    seed: int,
    octaves: int = 6,
    lacunarity: float = 2.0,
    gain: float = 0.5,
    base_freq: float = 1/64,
    simplex_variant: Optional[str]="simplex_raw_gauss",
) -> torch.Tensor:
    """Generate one gaussianized Simplex noise volume."""
    if simplex_variant == "simplex_raw": 
        fbm = snoise3_fractal_3d(D,H,W,octaves=1,seed=seed)

    elif simplex_variant == "simplex_raw_gauss":
        fbm = gaussianize_fast(snoise3_fractal_3d(D,H,W,octaves=1,seed=seed))

    elif simplex_variant == "simplex_fbm":
        fbm = snoise3_fractal_3d(D,H,W,octaves=6,seed=seed)
        fbm = (fbm - fbm.mean()) / (fbm.std() + 1e-8)

    elif simplex_variant == "simplex_fbm_gauss":
        fbm = gaussianize_fast(snoise3_fractal_3d(D,H,W,octaves=6,seed=seed))
    else:
        raise ValueError('Noise Variant {noise_variant} is not defined. Please choose one amongst [gaussianized, raw, fractal]')
    
    return fbm.to("cuda")  

# ============================================================================
# Strategy 1: Pre-computed Cache (RECOMMENDED)
# ============================================================================

class CachedSimplexNoise:
    """
    Pre-generate and cache Simplex noise samples.
    
    Pros:
    - Zero overhead during training
    - Deterministic (good for reproducibility)
    - Simple to use
    
    Cons:
    - Uses GPU/CPU memory
    - Limited diversity (reuses samples)
    
    Recommended for:
    - Most training scenarios
    - When you have sufficient memory
    - When training time is critical
    """
    
    def __init__(
        self,
        shape: Tuple[int, int, int],
        cache_size: int = 2000,
        octaves: int = 6,
        lacunarity: float = 2.0,
        gain: float = 0.5,
        base_freq: float = 1/64,
        device: str = 'cuda',
        seed_offset: int = 0,
        verbose: bool = True
    ):
        """
        Args:
            shape: (D, H, W) dimensions of noise volumes
            cache_size: Number of samples to pre-generate
            device: 'cuda' or 'cpu'
            seed_offset: Starting seed for generation
            verbose: Print progress
        """
        self.shape = shape
        self.cache_size = cache_size
        self.device = torch.device(device)
        self.seed_offset = seed_offset
        
        if verbose:
            print(f"[CachedSimplexNoise] Pre-generating {cache_size} samples of shape {shape}...")
            print(f"[CachedSimplexNoise] Estimated memory: {cache_size * np.prod(shape) * 4 / 1e9:.2f} GB")
        
        start_time = time.time()
        
        # Generate all samples
        noise_list = []
        for i in range(cache_size):
            noise = generate_single_noise(
                *shape, 
                seed=seed_offset + i,
                octaves=octaves,
                lacunarity=lacunarity,
                gain=gain,
                base_freq=base_freq
            )
            noise_list.append(noise)
            
            if verbose and (i + 1) % 100 == 0:
                elapsed = time.time() - start_time
                eta = elapsed / (i + 1) * (cache_size - i - 1)
                print(f"  Progress: {i+1}/{cache_size} | Elapsed: {elapsed:.1f}s | ETA: {eta:.1f}s")
        
        # Stack and move to device
        self.cache = torch.stack(noise_list).to(self.device)
        
        if verbose:
            elapsed = time.time() - start_time
            print(f"[CachedSimplexNoise] Complete! Generated {cache_size} samples in {elapsed:.1f}s")
            print(f"[CachedSimplexNoise] Speed: {cache_size/elapsed:.2f} samples/sec")
            
            # Verify statistics
            print(f"[CachedSimplexNoise] Stats: mean={self.cache.mean():.4f}, std={self.cache.std():.4f}")
    
    def sample(self, batch_size: int) -> torch.Tensor:
        """
        Sample random cached noise.
        
        Returns:
            torch.Tensor: (batch_size, D, H, W) on self.device
        """
        indices = torch.randint(0, self.cache_size, (batch_size,), device=self.device)
        return self.cache[indices]
    
    def get_memory_usage_mb(self) -> float:
        """Return memory usage in MB."""
        return self.cache.element_size() * self.cache.nelement() / 1024**2
    
    def save(self, path: str):
        """Save cache to disk."""
        torch.save({
            'cache': self.cache.cpu(),
            'shape': self.shape,
            'cache_size': self.cache_size,
            'seed_offset': self.seed_offset
        }, path)
        print(f"[CachedSimplexNoise] Saved to {path}")
    
    @classmethod
    def load(cls, path: str, device: str = 'cuda'):
        """Load cache from disk."""
        data = torch.load(path, map_location='cpu')
        obj = cls.__new__(cls)
        obj.shape = data['shape']
        obj.cache_size = data['cache_size']
        obj.seed_offset = data['seed_offset']
        obj.device = torch.device(device)
        obj.cache = data['cache'].to(obj.device)
        print(f"[CachedSimplexNoise] Loaded from {path}")
        return obj


# ============================================================================
# Strategy 2: Async Background Generation (BEST FOR LONG TRAINING)
# ============================================================================

class AsyncSimplexNoise:
    """
    Generate Simplex noise asynchronously in background thread.
    
    Pros:
    - Zero training overhead (noise ready before needed)
    - Unlimited diversity (always generating new samples)
    - Low memory footprint
    
    Cons:
    - Slightly complex
    - Need to tune queue size
    
    Recommended for:
    - Very long training runs (100+ epochs)
    - Limited memory
    - When maximum diversity is needed
    """
    
    def __init__(
        self,
        noise: str,
        shape: Sequence[int],
        batch_size: int = 4,
        queue_size: int = 50,
        octaves: int = 6,
        lacunarity: float = 2.0,
        gain: float = 0.5,
        base_freq: float = 1/64,
        device: str = 'cuda',
        seed_offset: int = 0,
        num_workers: int = 1
    ):
        """
        Args:
            shape: (D, H, W) or (H, W) dimensions
            batch_size: Batch size to pre-generate
            queue_size: Number of batches to keep in queue
            num_workers: Number of generation threads
        """
        self.shape = shape
        self.batch_size = batch_size
        self.device = torch.device(device)
        self.octaves = octaves
        self.lacunarity = lacunarity
        self.gain = gain
        self.base_freq = base_freq
        self.noise = noise
        
        # Thread-safe queue for pre-generated batches
        self.queue = queue.Queue(maxsize=queue_size)
        self.seed_counter = seed_offset
        self.seed_lock = threading.Lock()
        
        # Control flags
        self.stop_flag = threading.Event()
        self.workers = []
        
        # Start worker threads
        for i in range(num_workers):
            worker = threading.Thread(
                target=self._generation_loop,
                daemon=True,
                name=f"SimplexWorker-{i}"
            )
            worker.start()
            self.workers.append(worker)
        
        print(f"[AsyncSimplexNoise]: {noise}")
        print(f"[AsyncSimplexNoise] Started {num_workers} worker threads")
        print(f"[AsyncSimplexNoise] Queue size: {queue_size} batches of {batch_size}")
        
        # Pre-fill queue
        print(f"[AsyncSimplexNoise] Pre-filling queue...")
        time.sleep(2)  # Give workers time to generate
        print(f"[AsyncSimplexNoise] Queue filled: {self.queue.qsize()}/{queue_size}")
    
    def _get_next_seed(self) -> int:
        """Thread-safe seed counter."""
        with self.seed_lock:
            seed = self.seed_counter
            self.seed_counter += 1
            return seed
    
    def _generation_loop(self):
        """Background thread that continuously generates noise."""
        while not self.stop_flag.is_set():
            try:
                # Don't generate if queue is full
                if self.queue.full():
                    time.sleep(0.1)
                    continue
                
                # Generate one batch
                batch = []
                for _ in range(self.batch_size):
                    seed = self._get_next_seed()
                    shape = (2, *self.shape) if len(self.shape) == 2 else self.shape
                    noise = generate_single_noise(
                        *shape,
                        seed=seed,
                        octaves=self.octaves,
                        lacunarity=self.lacunarity,
                        gain=self.gain,
                        base_freq=self.base_freq,
                        simplex_variant=self.noise,
                    )
                    batch.append(noise[0, :, :]) if len(self.shape) == 2 else batch.append(noise)
                
                batch_tensor = torch.stack(batch)
                
                # Put in queue (blocks if full)
                self.queue.put(batch_tensor, timeout=1)
                
            except queue.Full:
                continue
            except Exception as e:
                print(f"[AsyncSimplexNoise] Worker error: {e}")
                break
    
    def sample(self, batch_size: Optional[int] = None) -> torch.Tensor:
        """
        Get pre-generated noise batch.
        
        Args:
            batch_size: If None, returns full pre-generated batch.
                       If smaller, slices the batch.
        
        Returns:
            torch.Tensor: (batch_size, D, H, W) on self.device
        """
        try:
            # Get from queue (should be instant if queue is full)
            batch = self.queue.get(timeout=5)
            
            # Move to device
            batch = batch.to(self.device, non_blocking=True)
            
            # Slice if needed
            if batch_size is not None and batch_size < self.batch_size:
                batch = batch[:batch_size]
            
            return batch
            
        except queue.Empty:
            print("[AsyncSimplexNoise] WARNING: Queue empty! Generating on-the-fly (slow)")
            return self._generate_on_the_fly(batch_size or self.batch_size)
    
    def _generate_on_the_fly(self, batch_size: int) -> torch.Tensor:
        """Fallback: generate immediately if queue is empty."""
        batch = []
        for _ in range(batch_size):
            seed = self._get_next_seed()
            shape = (32, *self.shape) if len(self.shape) == 2 else self.shape
            noise = generate_single_noise(
                        *shape,
                        seed=seed,
                        octaves=self.octaves,
                        lacunarity=self.lacunarity,
                        gain=self.gain,
                        base_freq=self.base_freq,
                        simplex_variant=self.noise,
                    )
            batch.append(noise[0, :, :]) if len(self.shape) == 2 else batch.append(noise)
        return torch.stack(batch).to(self.device)
    
    def get_queue_status(self) -> dict:
        """Get queue statistics."""
        return {
            'queue_size': self.queue.qsize(),
            'queue_maxsize': self.queue.maxsize,
            'fill_percentage': 100 * self.queue.qsize() / self.queue.maxsize,
            'alive_workers': sum(w.is_alive() for w in self.workers)
        }
    
    def stop(self):
        """Stop background threads safely."""
        # Check if attribute exists in case __init__ failed
        if hasattr(self, 'stop_flag'):
            print("[AsyncSimplexNoise] Stopping workers...")
            self.stop_flag.set()
        
        if hasattr(self, 'workers'):
            for worker in self.workers:
                if worker.is_alive():
                    worker.join(timeout=2)
            print("[AsyncSimplexNoise] Workers stopped")

    def __del__(self):
        """Cleanup on destruction."""
        self.stop()


# ============================================================================
# Strategy 3: Optimized On-the-Fly (FALLBACK)
# ============================================================================

class OnTheFlySimplexNoise:
    """
    Generate noise on-demand (optimized version).
    
    Pros:
    - No memory overhead
    - Infinite diversity
    - Simple
    
    Cons:
    - Slowest option
    - Blocks training during generation
    
    Recommended for:
    - Testing/debugging
    - Very limited memory
    - Small datasets
    """
    
    def __init__(
        self,
        shape: Tuple[int, int, int],
        octaves: int = 6,
        lacunarity: float = 2.0,
        gain: float = 0.5,
        base_freq: float = 1/64,
        device: str = 'cuda',
        seed_offset: int = 0
    ):
        self.shape = shape
        self.octaves = octaves
        self.lacunarity = lacunarity
        self.gain = gain
        self.base_freq = base_freq
        self.device = torch.device(device)
        self.seed_counter = seed_offset
        
        print("[OnTheFlySimplexNoise] Initialized (will generate on-demand)")
    
    def sample(self, batch_size: int) -> torch.Tensor:
        """Generate noise on-the-fly."""
        batch = []
        for _ in range(batch_size):
            noise = generate_single_noise(
                *self.shape,
                seed=self.seed_counter,
                octaves=self.octaves,
                lacunarity=self.lacunarity,
                gain=self.gain,
                base_freq=self.base_freq
            )
            batch.append(noise)
            self.seed_counter += 1
        
        return torch.stack(batch).to(self.device)


# ============================================================================
# Utility: Benchmark & Compare
# ============================================================================

def benchmark_noise_generators(
    shape: Tuple[int, int, int] = (64, 64, 32),
    batch_size: int = 4,
    num_samples: int = 100,
    device: str = 'cuda'
):
    """
    Compare performance of all strategies.
    
    Usage:
        benchmark_noise_generators(shape=(64, 64, 32), batch_size=4, num_samples=100)
    """
    print(f"\n{'='*70}")
    print(f"Benchmarking Simplex Noise Generators")
    print(f"Shape: {shape}, Batch: {batch_size}, Samples: {num_samples}")
    print(f"{'='*70}\n")
    
    # Strategy 1: Cached
    print("1. CachedSimplexNoise")
    cached = CachedSimplexNoise(shape, cache_size=200, device=device, verbose=False)
    
    start = time.time()
    for _ in range(num_samples // batch_size):
        noise = cached.sample(batch_size)
    cached_time = time.time() - start
    print(f"   Time: {cached_time:.3f}s | Speed: {num_samples/cached_time:.1f} samples/sec")
    print(f"   Memory: {cached.get_memory_usage_mb():.1f} MB\n")
    
    # Strategy 2: Async
    print("2. AsyncSimplexNoise")
    async_gen = AsyncSimplexNoise(shape, batch_size=batch_size, queue_size=20, device=device)
    time.sleep(2)  # Let queue fill
    
    start = time.time()
    for _ in range(num_samples // batch_size):
        noise = async_gen.sample(batch_size)
    async_time = time.time() - start
    print(f"   Time: {async_time:.3f}s | Speed: {num_samples/async_time:.1f} samples/sec")
    print(f"   Queue status: {async_gen.get_queue_status()}\n")
    async_gen.stop()
    
    # Strategy 3: On-the-fly
    print("3. OnTheFlySimplexNoise")
    on_the_fly = OnTheFlySimplexNoise(shape, device=device)
    
    start = time.time()
    for _ in range(num_samples // batch_size):
        noise = on_the_fly.sample(batch_size)
    otf_time = time.time() - start
    print(f"   Time: {otf_time:.3f}s | Speed: {num_samples/otf_time:.1f} samples/sec\n")
    
    # Baseline: Pure Gaussian
    print("4. Baseline: torch.randn (Gaussian)")
    start = time.time()
    for _ in range(num_samples // batch_size):
        noise = torch.randn(batch_size, *shape, device=device)
    gaussian_time = time.time() - start
    print(f"   Time: {gaussian_time:.3f}s | Speed: {num_samples/gaussian_time:.1f} samples/sec\n")
    
    # Summary
    print(f"{'='*70}")
    print("Summary (relative to On-the-fly):")
    print(f"  Cached:   {otf_time/cached_time:.1f}x faster")
    print(f"  Async:    {otf_time/async_time:.1f}x faster")
    print(f"  Gaussian: {otf_time/gaussian_time:.1f}x faster")
    print(f"{'='*70}\n")
