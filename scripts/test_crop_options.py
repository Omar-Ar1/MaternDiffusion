"""
Crop Option Visualizer (with full pipeline)
============================================
Shows what different center crops look like on axial slices (256x156),
then applies the full pipeline: crop → resize(256,256) → rotate(-90°)
so you see exactly what the model receives.
"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

DATA_DIR = "/gpfs/workdir/arbiom/3D_Pathology_Detection/data/mri_dataset/Tumour_Processed/raw_cleaned"
MASK_DIR = "/gpfs/workdir/arbiom/3D_Pathology_Detection/data/mri_dataset/Tumour_Processed/mask"
OUTPUT_DIR = "/gpfs/workdir/arbiom/MaternDiffusion/scripts/axis_inspection_output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

TUMOR_RANGES = {
    "17904": range(165, 205), "18428": range(177, 213), "18582": range(160, 190),
    "18638": range(160, 212), "18675": range(140, 200),
}

TARGET_SIZE = (256, 256)
ROTATION_DEG = -90  # matches RandomRotation(degrees=(-90, -90)) in the dataset


def apply_full_pipeline(img_2d, crop_hw, resize_hw, rotation_deg, interp=Image.BILINEAR):
    """
    Reproduce the AnomalousMRIDataset transform pipeline on a 2D numpy slice:
      1. CenterCrop(crop_hw)  — or skip if None
      2. Resize(resize_hw)
      3. Rotate(rotation_deg)
    Returns a numpy array.
    """
    pil = Image.fromarray(img_2d)
    
    # 1. Center Crop
    if crop_hw is not None:
        ch, cw = crop_hw
        w, h = pil.size  # PIL is (W, H)
        actual_ch = min(ch, h)
        actual_cw = min(cw, w)
        left = (w - actual_cw) // 2
        top = (h - actual_ch) // 2
        pil = pil.crop((left, top, left + actual_cw, top + actual_ch))
    
    # 2. Resize
    pil = pil.resize((resize_hw[1], resize_hw[0]), interp)
    
    # 3. Rotate
    pil = pil.rotate(rotation_deg, expand=False)
    
    return np.array(pil)


def visualize_crop_options(sample_id):
    volume = np.load(os.path.join(DATA_DIR, f"{sample_id}.npy"))
    mask = np.load(os.path.join(MASK_DIR, f"{sample_id}.npy"))
    
    tumor_range = TUMOR_RANGES[sample_id]
    mid_idx = (tumor_range.start + tumor_range.stop) // 2
    
    # Get an axial slice (axis 2)
    raw_slice = volume[:, :, mid_idx]
    raw_mask = (mask[:, :, mid_idx] > 0).astype(np.float32)
    
    print(f"Sample {sample_id}, slice {mid_idx}")
    print(f"  Raw slice shape: {raw_slice.shape}")
    
    # Different crop options to test
    crop_options = [
        ("No crop\n(SquarePad equiv)", None),
        ("Paper's crop\n175×240", (175, 240)),
        ("Adapted\n175×148", (175, 148)),
        ("Adapted\n175×140", (175, 140)),
        ("Conservative\n200×148", (200, 148)),
        ("Tight\n150×130", (150, 130)),
    ]
    
    fig, axes = plt.subplots(3, len(crop_options), figsize=(4 * len(crop_options), 12))
    
    for col, (label, crop) in enumerate(crop_options):
        # --- Row 0: Raw crop (no resize/rotate) ---
        if crop is None:
            cropped_raw = raw_slice
            cropped_mask_raw = raw_mask
        else:
            ch, cw = crop
            h, w = raw_slice.shape
            actual_ch, actual_cw = min(ch, h), min(cw, w)
            top = (h - actual_ch) // 2
            left = (w - actual_cw) // 2
            cropped_raw = raw_slice[top:top+actual_ch, left:left+actual_cw]
            cropped_mask_raw = raw_mask[top:top+actual_ch, left:left+actual_cw]
            if actual_ch != ch or actual_cw != cw:
                label += f"\n(clamped {actual_ch}×{actual_cw})"
        
        axes[0, col].imshow(cropped_raw, cmap='gray', aspect='auto')
        axes[0, col].set_title(f"{label}\n{cropped_raw.shape}", fontsize=9)
        axes[0, col].axis('off')
        
        # --- Row 1: Full pipeline (crop → resize 256×256 → rotate -90°) ---
        final_img = apply_full_pipeline(raw_slice, crop, TARGET_SIZE, ROTATION_DEG, Image.BILINEAR)
        final_mask = apply_full_pipeline(raw_mask, crop, TARGET_SIZE, ROTATION_DEG, Image.NEAREST)
        
        axes[1, col].imshow(final_img, cmap='gray')
        axes[1, col].set_title(f"→ resize {TARGET_SIZE} → rot {ROTATION_DEG}°\n{final_img.shape}", fontsize=9)
        axes[1, col].axis('off')
        
        # --- Row 2: Final with tumor overlay ---
        final_norm = (final_img - final_img.min()) / (final_img.max() - final_img.min() + 1e-8)
        overlay = np.stack([final_norm] * 3, axis=-1)
        mask_binary = (final_mask > 0).astype(float)
        overlay[:, :, 0] = np.where(mask_binary > 0, 1.0, overlay[:, :, 0])
        overlay[:, :, 1] = np.where(mask_binary > 0, 0.2, overlay[:, :, 1])
        overlay[:, :, 2] = np.where(mask_binary > 0, 0.2, overlay[:, :, 2])
        
        axes[2, col].imshow(overlay)
        axes[2, col].axis('off')
        
        # Tumor preservation check
        raw_tumor = np.sum(raw_mask > 0)
        crop_tumor = np.sum(final_mask > 0)
        pct = (crop_tumor / raw_tumor * 100) if raw_tumor > 0 else 100
        axes[2, col].set_title(f"+ tumor ({pct:.0f}% kept)", fontsize=9)
    
    axes[0, 0].set_ylabel("Raw Crop", fontsize=12, fontweight='bold')
    axes[1, 0].set_ylabel(f"Full Pipeline\n(256×256, rot {ROTATION_DEG}°)", fontsize=11, fontweight='bold')
    axes[2, 0].set_ylabel("+ Tumor Overlay", fontsize=12, fontweight='bold')
    
    plt.suptitle(f"Full Pipeline Comparison — Sample {sample_id}, Axial Slice {mid_idx}\n"
                 f"Raw: {raw_slice.shape}  →  Crop  →  Resize {TARGET_SIZE}  →  Rotate {ROTATION_DEG}°",
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    
    out_path = os.path.join(OUTPUT_DIR, f"crop_pipeline_{sample_id}.png")
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved to: {out_path}")


if __name__ == "__main__":
    for sid in TUMOR_RANGES:
        visualize_crop_options(sid)
    print("\nDone! Check output in:", OUTPUT_DIR)
