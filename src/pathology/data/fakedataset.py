import os
import glob
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T
import numpy as np


import numpy as np
from PIL import Image

def crop_around_mask(img, gt, target_size=(256, 256)):
    """
    Crops the image and ground truth centered around the mask object.
    
    Args:
        img: PIL Image (Grayscale or RGB)
        gt: PIL Image (Grayscale/Mask)
        target_size: Tuple (H, W) - The output size of the crop
        
    Returns:
        (img_crop, gt_crop): Tuple of cropped PIL images
    """
    w, h = img.size
    Ht, Wt = target_size
    
    # 1. Validate: If image is smaller than target, we cannot crop efficiently.
    # (Optional: You could resize here, but usually this is an error state)
    if w < Wt or h < Ht:
        raise ValueError(f"Image size ({w}x{h}) is smaller than target size ({Wt}x{Ht})")

    # 2. Find the coordinates of the mask
    gt_np = np.array(gt)
    
    # We use > 0 to support masks that are binary (0/1) or 8-bit (0/255)
    ys, xs = np.where(gt_np > 0)

    # 3. Calculate Center Point (cx, cy)
    if len(xs) == 0:
        # No defect found: Crop the center of the image
        cx, cy = w // 2, h // 2
        print('No defect found, cropping center of image.')
    else:
        # Defect found: Calculate the center of the bounding box
        x_min, x_max = xs.min(), xs.max()
        y_min, y_max = ys.min(), ys.max()
        
        cx = (x_min + x_max) // 2
        cy = (y_min + y_max) // 2

    # 4. Calculate Top-Left Coordinates
    # We want the crop centered on (cx, cy)
    left = cx - Wt // 2
    top = cy - Ht // 2
    
    # 5. Clamp Coordinates (The "Sliding Window" Logic)
    # Ensure the crop window never leaves the image boundaries.
    
    # If 'left' is negative (too far left), max(0, ...) snaps it to 0.
    # If 'left' is too far right, min(..., w - Wt) snaps it to the right edge.
    left = max(0, min(left, w - Wt))
    top = max(0, min(top, h - Ht))
    
    # 6. Calculate Bottom-Right
    right = left + Wt
    bottom = top + Ht

    # 7. Crop
    return img.crop((left, top, right, bottom)), gt.crop((left, top, right, bottom))

def augment_and_save(input_dir, output_dir, crop_size=(64,64), num_crops=5):
    os.makedirs(output_dir, exist_ok=True)
    crop = T.RandomCrop(crop_size)

    image_paths = glob.glob(os.path.join(input_dir, "**", "*.png"), recursive=True)
    for img_path in image_paths:
        img = Image.open(img_path).convert("L")
        base_name = os.path.splitext(os.path.basename(img_path))[0]

        for i in range(num_crops):
            cropped = crop(img)
            save_path = os.path.join(output_dir, f"{base_name}_crop{i}.png")
            cropped.save(save_path)

    print(f"Saved augmented dataset to {output_dir}")

class MVTecADDataset(Dataset):
    def __init__(self, root_dir, split="train", shape=(64, 64), transform=None, anomaly=False):
        """ 
        Args:
            root_dir (str): Path to extracted MVTec AD category (e.g. leather).
            split (str): 'train' or 'test'.
            target_size (tuple): (H, W) to resize images.
            volume_depth (int): Number of slices to duplicate along width dimension.
            transform (callable, optional): Additional transforms.
        """
        self.root_dir = root_dir
        self.split = split
        self.target_size = (shape[0], shape[1])
        self.transform = transform
        self.anomaly = anomaly
        # Collect image paths
        if not anomaly:
            if split == "train": self.image_paths = sorted(glob.glob(os.path.join(root_dir, split, "**", "*.png"), recursive=True))
            else: self.image_paths = sorted(glob.glob(os.path.join(root_dir, split, "good", "**", "*.png"), recursive=True))
            self.gt_paths = None
        # Ground truth masks only exist for test split
        else:
            all_paths = glob.glob(os.path.join(root_dir, "test", "**", "*.png"), recursive=True)

            # Exclude anything inside test/good
            self.image_paths = sorted(
                [p for p in all_paths if "test/good" not in p]
            )
            self.gt_paths = sorted(glob.glob(os.path.join(root_dir, "ground_truth", "**", "*.png"), recursive=True))


        assert len(self.image_paths) > 0, f"No images found in {root_dir}/{split}"

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        img = Image.open(img_path).convert("L")

        if self.anomaly:
            gt_path = self.gt_paths[idx]
            gt = Image.open(gt_path).convert("L")

            # Mask-guided fixed-size crop (optional)
            img, gt = crop_around_mask(img, gt)

            # Resize
            img = T.Resize(self.target_size)(img)
            gt = T.Resize(self.target_size, interpolation=T.InterpolationMode.NEAREST)(gt)

            # Convert to tensor
            img = T.ToTensor()(img)
            gt = T.ToTensor()(gt)

            # Normalize image (not mask)
            img = T.Normalize([0.5], [0.5])(img)

            # Apply optional transform
            if self.transform:
                out = self.transform({"volume": img, "mask": gt})
                img, gt = out["volume"], out["mask"]


            return img, gt

        else:
            # No mask available → apply random crop

            crop = T.RandomCrop(self.target_size)
            img = crop(img)  # still PIL

            # Convert to tensor
            img = T.ToTensor()(img)
            img = T.Normalize([0.5], [0.5])(img)

            # Apply extra transforms if provided
            if self.transform:
                img = self.transform({"volume": img})["volume"]

            # Dummy mask of same shape
            return img, torch.ones_like(img)



if __name__ == "__main__":
    augment_and_save(
        input_dir="./data/leather_dataset/leather/train/good",
        output_dir="./data/leather_dataset/leather_augmented/train/good",
        crop_size=(256,256),
        num_crops=16,
    )