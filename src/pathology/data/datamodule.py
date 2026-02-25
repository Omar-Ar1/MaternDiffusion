import pytorch_lightning as pl
from torch.utils.data import DataLoader
from monai.transforms import (
    Compose, RandAffineD, RandGaussianNoiseD, RandFlipD,
    RandAdjustContrastD, RandScaleIntensityD, RandShiftIntensityD
)
from .dataset import ToothNPYDataset
from .mri_data import MRIDataset, AnomalousMRIDataset
from .fakedataset import MVTecADDataset

class PathologyDataModule(pl.LightningDataModule):
    def __init__(self, config):
        super().__init__()
        self.cfg = config
        self.train_dataset = None
        self.val_dataset = None
        self.test_dataset = None
        self.pathology_test_dataset = None # For Tooth split evaluation

    def get_transforms(self):
        if self.cfg.dataset == "tooth":
             geo_transforms = Compose([
                RandAffineD(
                    keys=["volume", "mask"], 
                    rotate_range=(0.15, 0.15, 0.15), 
                    scale_range=(0.1, 0.1, 0.1), 
                    mode=("trilinear", "nearest"), 
                    prob=0.5
                ),
                RandFlipD(keys=["volume", "mask"], spatial_axis=[0, 1, 2], prob=0.3),
            ])
            
             intensity_transforms = Compose([
                RandGaussianNoiseD(keys=["volume"], prob=0.5, std=0.05),
                RandAdjustContrastD(keys=["volume"], prob=0.5, gamma=(0.7, 1.5)),
                RandScaleIntensityD(keys=["volume"], factors=0.15, prob=0.4),
                RandShiftIntensityD(keys=["volume"], offsets=0.1, prob=0.4),
            ])
             return Compose([geo_transforms, intensity_transforms])
        
        elif self.cfg.dataset == "mri":
            # From train_diffusion_MRI.py
            geo_transforms = Compose([
                RandAffineD(
                    keys=["volume"], 
                    rotate_range=(0.15, 0.15), 
                    scale_range=(0.1, 0.1), 
                    mode=("trilinear"), 
                    prob=0.5
                ),
                RandFlipD(keys=["volume"], spatial_axis=[0, 1], prob=0.3),
            ])
            
            intensity_transforms = Compose([
                RandGaussianNoiseD(keys=["volume"], prob=0.5, std=0.05),
                RandAdjustContrastD(keys=["volume"], prob=0.5, gamma=(0.7, 1.5)),
                RandScaleIntensityD(keys=["volume"], factors=0.15, prob=0.4),
                RandShiftIntensityD(keys=["volume"], offsets=0.1, prob=0.4),
            ])
            return Compose([geo_transforms, intensity_transforms])
        
        return None

    def setup(self, stage=None):
        transforms = self.get_transforms()

        if self.cfg.dataset == "tooth":
            self.train_dataset = ToothNPYDataset(
                self.cfg.data_root, self.cfg.mask_root,
                structure_path=self.cfg.structure_path,
                metadata_path=self.cfg.meta_data,
                transform=transforms,
                shape=self.cfg.shape,
                split='train',
                healthy=True,
                splits_dir=self.cfg.splits_dir
            )
            self.val_dataset = ToothNPYDataset(
                self.cfg.data_root, self.cfg.mask_root,
                structure_path=self.cfg.structure_path,
                metadata_path=self.cfg.meta_data,
                shape=self.cfg.shape,
                split='val',
                healthy=True,
                splits_dir=self.cfg.splits_dir
            )
            self.test_dataset = ToothNPYDataset(
                self.cfg.data_root, self.cfg.mask_root,
                structure_path=self.cfg.structure_path,
                metadata_path=self.cfg.meta_data,
                shape=self.cfg.shape,
                split='test',
                healthy=True,
                splits_dir=self.cfg.splits_dir
            )
            self.pathology_test_dataset = ToothNPYDataset(
                self.cfg.data_root, self.cfg.mask_root,
                structure_path=self.cfg.structure_path,
                metadata_path=self.cfg.meta_data,
                shape=self.cfg.shape,
                split='test',
                healthy=False,
                splits_dir=self.cfg.splits_dir
            )
        elif self.cfg.dataset == "mri":
            self.train_dataset = MRIDataset(
                root_dir=self.cfg.mri_root, 
                shape=self.cfg.shape, 
                split="train", 
                random_slice=True
            )
            self.val_dataset = MRIDataset(
                root_dir=self.cfg.mri_root, 
                shape=self.cfg.shape, 
                split="val", 
                random_slice=False
            )
            self.test_dataset = MRIDataset(
                root_dir=self.cfg.mri_root, 
                shape=self.cfg.shape, 
                split="test", 
                random_slice=False
            )
            # Pathology for MRI might need different root or params
            # Based on inference_diffusion_MRI.py:
            # pathology_test_dataset = AnomalousMRIDataset(root_dir="./data/mri_dataset/Tumour_Processed", ...)
            mri_pathology_root = self.cfg.mri_root.replace("NFBS_Dataset", "Tumour_Processed")
            self.pathology_test_dataset = AnomalousMRIDataset(
                root_dir=mri_pathology_root, 
                shape=self.cfg.shape, 
                slice_selection="iterateKnown"
            )
        elif self.cfg.dataset == "fakedata":
             # Implementation for leather/fakedataset
             leather_root = getattr(self.cfg, 'leather_root', "/gpfs/workdir/arbiom/3D_Pathology_Detection/data/leather_dataset/leather")
             self.train_dataset = MVTecADDataset(
                 root_dir=leather_root,
                 shape=self.cfg.shape,
                 split="train",
                 anomaly=False
             )
             self.val_dataset = MVTecADDataset(
                 root_dir=leather_root,
                 shape=self.cfg.shape,
                 split="test",
                 anomaly=False
             )
             self.test_dataset = MVTecADDataset(
                 root_dir=leather_root,
                 shape=self.cfg.shape,
                 split="test",
                 anomaly=False
             )
             self.pathology_test_dataset = MVTecADDataset(
                 root_dir=leather_root,
                 shape=self.cfg.shape,
                 split="test",
                 anomaly=True
             )

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.cfg.batch_size,
            shuffle=True,
            num_workers=self.cfg.num_workers,
            pin_memory=True,
            drop_last=True
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.cfg.batch_size,
            shuffle=False,
            num_workers=self.cfg.num_workers,
            pin_memory=True
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_dataset if self.test_dataset else self.val_dataset,
            batch_size=self.cfg.batch_size,
            shuffle=False,
            num_workers=self.cfg.num_workers,
            pin_memory=True
        )
    
    def pathology_dataloader(self):
        if self.pathology_test_dataset:
            # MRI AnomalousMRIDataset returns a stack of slices, 
            # so we use batch_size=1 and squeeze in the loop just like in original script
            bsz = None if self.cfg.dataset == "mri" else self.cfg.batch_size
            return DataLoader(
                self.pathology_test_dataset,
                batch_size=bsz,
                shuffle=False,
                num_workers=self.cfg.num_workers,
                pin_memory=True
            )
        return None

