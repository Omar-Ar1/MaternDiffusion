import os
import glob
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T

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
    def __init__(self, root_dir, split="train", shape=(64, 64, 16), transform=None, anomaly=False):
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
        self.volume_depth = shape[-1]
        self.transform = transform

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
        img = Image.open(img_path).convert("L")  # Grayscale

        # Resize
        resize = T.Resize(self.target_size, interpolation=T.InterpolationMode.BILINEAR)
        img = resize(img)

        # To tensor
        img = T.ToTensor()(img)  # [C, H, W]

        # Convert to 3D volume by duplicating along depth
        # Result: [C, D, H, W]
        img_3d = img.unsqueeze(1).repeat(1, self.volume_depth, 1, 1)

        # Apply extra transforms if provided
        if self.transform:
            img_3d = self.transform({"volume": img_3d})['volume']

        # Ground truth mask (only for test split)
        if self.gt_paths:
            gt_path = self.gt_paths[idx]
            gt = Image.open(gt_path).convert("L")
            resize = T.Resize(self.target_size, interpolation=T.InterpolationMode.NEAREST)
            gt = resize(gt)
            gt = T.ToTensor()(gt)  # [1, H, W]
            gt_3d = gt.unsqueeze(1).repeat(1, self.volume_depth, 1, 1)
            return img_3d, gt
        else:
            return img_3d, torch.ones_like(img_3d)

if __name__ == "__main__":
    augment_and_save(
        input_dir="./data/leather_dataset/leather/train/good",
        output_dir="./data/leather_dataset/leather_augmented/train/good",
        crop_size=(64,64),
        num_crops=100,
    )