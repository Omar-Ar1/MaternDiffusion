import os
from random import randint
import cv2
import nibabel as nib
import numpy as np
import torch
from matplotlib import animation
from torch.utils.data import Dataset
from torchvision import datasets, transforms
import random

class MRIDataset(Dataset):
    """Healthy MRI dataset."""

    def __init__(self, root_dir, split="train", transform=None, shape=(32, 32), random_slice=False):
        """
        Args:
            root_dir (string): Directory with all the images.
            transform (callable, optional): Optional transform to be applied
                on a sample.
        """
        self.transform = transforms.Compose(
                [transforms.ToPILImage(),
                 transforms.RandomAffine(3, translate=(0.02, 0.09)),
                 transforms.CenterCrop(235),
                 transforms.Resize(shape, transforms.InterpolationMode.BILINEAR),
                 transforms.ToTensor(),
                 transforms.Normalize((0.5), (0.5))
                 ]
                ) if not transform else transform

        self.split = split
        self.root_dir = root_dir
        self.random_slice = random_slice

        # 1. Get all valid subject directories
        all_filenames = [
            f for f in os.listdir(root_dir) 
            if os.path.isdir(os.path.join(root_dir, f))
        ]
        
        # 2. Sort and Shuffle deterministically
        # Sorting first ensures the starting list is always the same regardless of OS file system order
        all_filenames.sort() 
        
        # Use a local Random instance with a fixed seed to ensure 
        # Train/Val/Test always see the same shuffled list.
        # DO NOT rely on global np.random or random.seed() here.
        rng = random.Random(42) 
        rng.shuffle(all_filenames)

        # 3. Create Split Indices (e.g., 80% Train, 10% Val, 10% Test)
        total_files = len(all_filenames)
        split1 = int(0.8 * total_files)
        split2 = int(0.9 * total_files)

        # 4. Assign the subset of files based on the requested split
        if self.split == 'train':
            self.filenames = all_filenames[:split1]
        elif self.split == 'val':
            self.filenames = all_filenames[split1:split2]
        elif self.split == 'test':
            self.filenames = all_filenames[split2:]
        else:
            raise ValueError("split must be 'train', 'val', or 'test'")

        # --- 2. Create the "Flat" List of (Subject, Slice_Index) ---
        # This turns a list of 100 volumes into a list of ~6000 slices
        self.samples = [] 
        
        print(f"Indexing slices for {self.split} split...")
        for subject in self.filenames:
            # We define the valid range of slices here (e.g., 40 to 100)
            # If you want ALL slices, you would need to load the file shape here 
            # or assume a safe fixed range.
            valid_range = range(40, 100) 
            for slice_idx in valid_range:
                self.samples.append((subject, slice_idx))
                
        print(f"Ready: {len(self.samples)} total slices in {self.split} set.")
    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        # Retrieve the specific subject AND slice index for this sample
        subject, slice_idx = self.samples[idx]

        # print(repr(idx))
        if torch.is_tensor(idx):
            idx = idx.tolist()
        if os.path.exists(os.path.join(self.root_dir, subject, f"{subject}.npy")):
            image = np.load(os.path.join(self.root_dir, subject, f"{subject}.npy"), mmap_mode='r')
            pass
        else:
            img_name = os.path.join(
                    self.root_dir, subject, f"sub-{subject}_ses-NFB3_T1w.nii.gz"
                    )
            # random between 40 and 130
            # print(nib.load(img_name).slicer[:,90:91,:].dataobj.shape)
            img = nib.load(img_name)
            image = img.get_fdata()

            image_mean = np.mean(image)
            image_std = np.std(image)
            img_range = (image_mean - 1 * image_std, image_mean + 2 * image_std)
            image = np.clip(image, img_range[0], img_range[1])
            image = image / (img_range[1] - img_range[0])
            np.save(
                    os.path.join(self.root_dir, subject, f"{subject}.npy"), image.astype(
                            np.float32
                            )
                    )
        if self.random_slice:
            # slice_idx = randint(32, 122)
            slice_idx = randint(40, 100)
        else:
            slice_idx = 80

        image = image[:, slice_idx:slice_idx + 1, :].reshape(256, 192).astype(np.float32)

        if self.transform:
            image = self.transform(image)

        return image, torch.ones_like(image)


import os
import torch
import numpy as np
import nibabel as nib
from torch.utils.data import Dataset
from torchvision import transforms
from random import randint
import torchvision.transforms.functional as F

class SquarePad:
    """
    Pads the image with zeros (black) to make it square, preserving aspect ratio.
    """
    def __call__(self, image):
        w, h = image.size
        max_wh = max(w, h)
        hp = int((max_wh - w) / 2)
        vp = int((max_wh - h) / 2)
        padding = (hp, vp, hp, vp)
        return F.pad(image, padding, 0, 'constant')

class AnomalousMRIDataset(Dataset):
    """Anomalous MRI dataset for Testing/Inference."""

    def __init__(self, root_dir, transform=None, shape=(32, 32), slice_selection="iterateKnown", cleaned=True):
        """
        Args:
            root_dir (string): Root directory containing 'raw' or 'raw_cleaned' folders.
            slice_selection: 
                "random": randomly selects a slice from the defined tumor range.
                "iterateKnown": returns a stack of all slices containing the tumor.
                "iterateUnknown": returns the entire volume.
        """
        self.seed = 42
        random.seed(self.seed) 
        np.random.seed(self.seed) 
        torch.manual_seed(self.seed)
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            SquarePad(),
            #transforms.CenterCrop((175, 240)),
            transforms.Resize(shape, transforms.InterpolationMode.BILINEAR),
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,)), # Fixed Tuple
            transforms.RandomRotation(degrees=(-90, -90)),
        ]) if not transform else transform

        self.transform_mask = transforms.Compose([
                    transforms.ToPILImage(),
                    SquarePad(),
                    #transforms.CenterCrop((175, 240)),
                    transforms.Resize(shape, transforms.InterpolationMode.NEAREST),
                    transforms.ToTensor(), 
                    transforms.RandomRotation(degrees=(-90, -90)),
                ])
        
        self.shape = shape
        self.slice_selection = slice_selection
        self.root_dir = root_dir
        
        # Hardcoded dictionary of tumor slices (Start, End)
        self.slices_dict = {
            "17904": range(165, 205), "18428": range(177, 213), "18582": range(160, 190), 
            "18638": range(160, 212), "18675": range(140, 200), "18716": range(135, 190), 
            "18756": range(150, 205), "18863": range(130, 190), "18886": range(120, 180), 
            "18975": range(170, 194), "19015": range(158, 195), "19085": range(155, 195), 
            "19275": range(184, 213), "19277": range(158, 209), "19357": range(158, 210), 
            "19398": range(164, 200), "19567": range(160, 200), "19423": range(142, 200),
            "19628": range(147, 210), "19691": range(155, 200), "19723": range(140, 170), 
            "19849": range(150, 180)
        } 

        # Select Source Folder
        source_folder = "raw_cleaned" if cleaned else "raw"
        self.data_dir = os.path.join(root_dir, source_folder)
        self.mask_dir = os.path.join(root_dir, "mask")
        
        # Filter files that are actually in our dictionary
        self.sample_ids = [k for k in self.slices_dict.keys()]

    def __len__(self):
        return len(self.sample_ids)

    def _load_volume(self, sample_id):
        """Helper to load and normalize volume safely."""
        npy_path = os.path.join(self.data_dir, f"{sample_id}.npy")
        
        # 1. Load Data
        if os.path.exists(npy_path):
            image = np.load(npy_path)
        else:
            # Fallback to NIfTI if .npy doesn't exist (Only read, don't write!)
            # Assuming NIfTI files are in a standard location relative to root, adjust if needed
            nii_path = os.path.join(self.data_dir, f"{sample_id}.nii.gz") 
            if not os.path.exists(nii_path):
                 # Try finding it in the root if not in raw/cleaned
                 nii_path = os.path.join(self.root_dir, "raw", f"{sample_id}.nii.gz")

            img = nib.load(nii_path)
            image = img.get_fdata()
            image = np.rot90(image)

            # --- CORRECTION: Robust Normalization ---
            image_mean = np.mean(image)
            image_std = np.std(image)
            min_val = image_mean - 1 * image_std
            max_val = image_mean + 2 * image_std
            
            image = np.clip(image, min_val, max_val)
            # Math fix: (x - min) / (max - min) maps to [0, 1]
            image = (image) / (max_val - min_val)
            image = image.astype(np.float32)
            
            # NOTE: I removed np.save() to prevent race conditions during inference.
            # Pre-process your data offline if you want speed.

        return image

    def __getitem__(self, idx):
        sample_id = self.sample_ids[idx]
        image = self._load_volume(sample_id)
        
        # Load Mask (Optional, handle missing)
        mask_path = os.path.join(self.mask_dir, f"{sample_id}.npy")
        if os.path.exists(mask_path):
            img_mask = np.load(mask_path)
        else:
            img_mask = np.zeros_like(image) # Placeholder

        sample = {"filenames": sample_id}
        tumor_range = self.slices_dict[sample_id]

        # --- LOGIC BRANCHES ---

        if self.slice_selection == "random":
            # Pick ONE random slice from the tumor region
            rng = random.Random(self.seed + idx)  # deterministic per sample
            slice_idx = rng.randint(tumor_range.start, tumor_range.stop - 1)


            # Extract 2D slice: (H, W)
            slice_img = image[slice_idx, ...]
            
            # Apply Transforms
            if self.transform:
                slice_img = self.transform(slice_img) # Returns (C, H, W)

            sample["image"] = slice_img
            sample["slices"] = slice_idx

        elif self.slice_selection == "iterateKnown":
            # Return stack of ALL tumor slices
            num_slices = len(tumor_range)
            
            # Create buffers (Stack_Size, C, H, W)
            # transform returns (1, H, W), so we need to stack them
            processed_slices = []
            processed_masks = []
            
            for i in tumor_range:
                s_img = image[:, :,i]
                s_mask = img_mask[:, :, i]
                
                if self.transform:
                    s_img = self.transform(s_img)
                    s_mask = self.transform_mask(s_mask)
                
                processed_slices.append(s_img)
                processed_masks.append(s_mask)
            
            # Stack into (Batch, C, H, W)
            sample["image"] = torch.stack(processed_slices) 
            sample["mask"] = (torch.stack(processed_masks) > 0).float()
            sample["slices"] = list(tumor_range)
            return sample["image"], sample["mask"]

        elif self.slice_selection == "iterateUnknown":
            # Return stack of WHOLE VOLUME
            processed_slices = []
            
            # Limit to avoid OOM if volume is huge? 
            # For now, process all.
            for i in range(image.shape[0]):
                s_img = image[i, ...]
                if self.transform:
                    s_img = self.transform(s_img)
                processed_slices.append(s_img)

            sample["image"] = torch.stack(processed_slices)
            sample["slices"] = image.shape[0]

            return sample["image"], torch.ones_like(sample["image"])