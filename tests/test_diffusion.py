import unittest
import torch
import torch.nn as nn
import numpy as np
from types import SimpleNamespace

# Adjust imports to match your structure
from src.pathology.models.diffusion import GaussianDiffusion
from src.pathology.engine.system import DiffusionSystem
from src.pathology.losses import diffusion_loss

class DummyUNet(nn.Module):
    """A lightweight mock of the UNet that returns random noise of the correct shape."""
    def __init__(self):
        super().__init__()
        # Just one parameter so optimizers have something to work with
        self.dummy_param = nn.Parameter(torch.tensor(0.0))

    def forward(self, x, t, tooth_id=None):
        # Diffusion model expects output shape same as input (prediction of noise)
        return torch.randn_like(x)

class TestDiffusionLogic(unittest.TestCase):
    
    def setUp(self):
        self.device = torch.device("cpu")
        self.model = DummyUNet()
        self.timesteps = 1000
        
        # Initialize Diffusion Wrapper
        self.diffusion = GaussianDiffusion(
            model=self.model,
            timesteps=self.timesteps,
            beta_schedule='cosine'
        ).to(self.device)
        
        # Dummy Data: (Batch=2, Channel=1, D=16, H=16, W=16)
        self.x0 = torch.randn(2, 1, 16, 16, 16).to(self.device)
        self.tooth_id = torch.randint(11, 48, (2,)).to(self.device)

    def test_schedule_shape(self):
        """Test if beta/alpha schedules are generated with correct length."""
        self.assertEqual(len(self.diffusion.betas), self.timesteps)
        self.assertEqual(len(self.diffusion.alphas_cumprod), self.timesteps)
        # Cosine schedule check: alpha_bar should start near 1 and end near 0
        self.assertTrue(self.diffusion.alphas_cumprod[0] > 0.99)
        self.assertTrue(self.diffusion.alphas_cumprod[-1] < 0.01)

    def test_forward_process_shapes(self):
        """Test q_sample (adding noise)."""
        t = torch.randint(0, self.timesteps, (2,), device=self.device)
        x_t, noise = self.diffusion.q_sample(self.x0, t)
        
        self.assertEqual(x_t.shape, self.x0.shape)
        self.assertEqual(noise.shape, self.x0.shape)

    def test_forward_process_statistics(self):
        """Test if q_sample actually adds noise."""
        # Case 1: t=0 (Minimum noise) -> x_t should be very close to x0
        t_zero = torch.zeros(2, device=self.device, dtype=torch.long)
        x_t_zero, _ = self.diffusion.q_sample(self.x0, t_zero)
        # Depending on implementation, t=0 might have slight noise or 0 noise. 
        # In cosine schedule, alpha_0 is usually 1.0.
        diff = torch.abs(x_t_zero - self.x0).mean()
        self.assertLess(diff, 0.1, "t=0 should preserve structure")

        # Case 2: t=T-1 (Maximum noise) -> x_t should look like N(0,1)
        t_max = torch.full((2,), self.timesteps - 1, device=self.device, dtype=torch.long)
        x_t_max, _ = self.diffusion.q_sample(self.x0, t_max)
        
        # Mean should be close to 0, Std close to 1
        self.assertLess(abs(x_t_max.mean().item()), 0.5)
        self.assertAlmostEqual(x_t_max.std().item(), 1.0, delta=0.5)

    def test_loss_computation(self):
        """Test if the loss function runs and returns a scalar."""
        # Create a dummy config
        config = SimpleNamespace(
            use_mask_weighting=False,
            prediction_type='epsilon' # assuming this is handled inside
        )
        
        loss, x_hat = diffusion_loss(self.diffusion, self.x0, mask=None, args=config)
        
        self.assertEqual(loss.ndim, 0) # Scalar
        self.assertEqual(x_hat.shape, self.x0.shape)
        self.assertTrue(torch.isfinite(loss))

    def test_sampling_step(self):
        """Test p_sample (one reverse step)."""
        x_t = torch.randn_like(self.x0)
        t = torch.full((2,), 500, device=self.device, dtype=torch.long)
        
        x_prev = self.diffusion.p_sample(x_t, self.tooth_id, t)
        self.assertEqual(x_prev.shape, self.x0.shape)

    def test_full_sampling_loop(self):
        """Test the full ddim_sample loop."""
        # Use ddim_sample as it's faster for tests (fewer steps)
        samples = self.diffusion.ddim_sample(
            shape=self.x0.shape,
            device=self.device,
            tooth_id=self.tooth_id,
            ddim_steps=5 # Very few steps just to check code flow
        )
        self.assertEqual(samples.shape, self.x0.shape)

if __name__ == '__main__':
    unittest.main()