import pytorch_lightning as pl

# Project Imports
import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.pathology.config import get_cfg
from src.pathology.utils.common import set_seed
from src.pathology.data import ToothNPYDataset

def main():

    # 1. Configuration
    pl.seed_everything(42, workers=True)
    args = get_cfg()
    set_seed()
    
    # Train (Healthy Only)
    train_dataset = ToothNPYDataset(
        args.data_root, args.mask_root, 
        shape=args.shape, 
        split='train', 
        val_ratio=0.15,
        test_ratio=0.15,
        healthy=True 
    )
    
    # Val (Healthy)
    val_dataset = ToothNPYDataset(
        args.data_root, args.mask_root, 
        shape=args.shape, 
        split='val', 
        val_ratio=0.15,
        test_ratio=0.15,
        healthy=True 
    )
    
    # Pathology Test (for Anomaly Callback)
    pathology_test_dataset = ToothNPYDataset(
        args.data_root, args.mask_root,
        shape=args.shape,
        split='test', # Pathological uses single 'test' split
        val_ratio=0.15, # Ratios used to match exclusion hash
        test_ratio=0.15, # Ratios used to match exclusion hash
        healthy=False 
    )


if __name__ == "__main__":
    main()