"""
MRI Axis Inspector
==================
This script loads a sample volume and its mask, then visualizes slices along 
all three axes to help you determine which axis corresponds to the axial plane.

For a standard T1-weighted brain MRI in RAS orientation:
  - Axis 0 (Sagittal): Left-Right slices
  - Axis 1 (Coronal) : Anterior-Posterior slices  
  - Axis 2 (Axial)   : Inferior-Superior slices (what you want)

We will also check the NIfTI header (if available) for the true orientation.
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for cluster
import matplotlib.pyplot as plt

# ─── PATHS ───────────────────────────────────────────────────────────────
DATA_DIR = "/gpfs/workdir/arbiom/3D_Pathology_Detection/data/mri_dataset/Tumour_Processed/raw_cleaned"
MASK_DIR = "/gpfs/workdir/arbiom/3D_Pathology_Detection/data/mri_dataset/Tumour_Processed/mask"
OUTPUT_DIR = "/gpfs/workdir/arbiom/MaternDiffusion/scripts/axis_inspection_output"

# Pick one sample from the dataset
SAMPLE_ID = "17904"

# The known tumor range from your AnomalousMRIDataset
TUMOR_RANGES = {
    "17904": range(165, 205), "18428": range(177, 213), "18582": range(160, 190),
    "18638": range(160, 212), "18675": range(140, 200), "18716": range(135, 190),
    "18756": range(150, 205), "18863": range(130, 190), "18886": range(120, 180),
    "18975": range(170, 194), "19015": range(158, 195), "19085": range(155, 195),
    "19275": range(184, 213), "19277": range(158, 209), "19357": range(158, 210),
    "19398": range(164, 200), "19567": range(160, 200), "19423": range(142, 200),
    "19628": range(147, 210), "19691": range(155, 200), "19723": range(140, 170),
    "19849": range(150, 180),
}

os.makedirs(OUTPUT_DIR, exist_ok=True)


def print_separator(title):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")


def analyze_volume(sample_id):
    """Load and analyze a volume + mask."""
    
    vol_path = os.path.join(DATA_DIR, f"{sample_id}.npy")
    mask_path = os.path.join(MASK_DIR, f"{sample_id}.npy")
    
    print_separator(f"Loading sample: {sample_id}")
    
    volume = np.load(vol_path)
    mask = np.load(mask_path)
    
    print(f"  Volume shape: {volume.shape}")
    print(f"  Volume dtype: {volume.dtype}")
    print(f"  Volume range: [{volume.min():.4f}, {volume.max():.4f}]")
    print(f"  Mask shape:   {mask.shape}")
    print(f"  Mask dtype:   {mask.dtype}")
    print(f"  Mask unique:  {np.unique(mask)}")
    
    return volume, mask


def find_tumor_center_per_axis(mask):
    """For each axis, find which slice index has the maximum tumor voxel count."""
    print_separator("Tumor Center Analysis (from mask)")
    
    results = {}
    axis_names = ["Axis 0 (dim 0)", "Axis 1 (dim 1)", "Axis 2 (dim 2)"]
    
    for ax in range(3):
        # Sum all voxels except along this axis
        other_axes = tuple(i for i in range(3) if i != ax)
        slice_sums = np.sum(mask > 0, axis=other_axes)
        
        nonzero_slices = np.where(slice_sums > 0)[0]
        
        if len(nonzero_slices) > 0:
            best_slice = np.argmax(slice_sums)
            results[ax] = {
                "nonzero_range": (nonzero_slices[0], nonzero_slices[-1]),
                "best_slice": best_slice,
                "max_count": slice_sums[best_slice],
                "total_slices_with_tumor": len(nonzero_slices),
            }
            print(f"\n  {axis_names[ax]}:")
            print(f"    Dimension size: {mask.shape[ax]}")
            print(f"    Tumor slices: {nonzero_slices[0]} to {nonzero_slices[-1]}")
            print(f"    Total slices with tumor: {len(nonzero_slices)}")
            print(f"    Best slice (most tumor): {best_slice} ({slice_sums[best_slice]} voxels)")
        else:
            results[ax] = None
            print(f"\n  {axis_names[ax]}: NO TUMOR FOUND along this axis")
    
    return results


def check_against_hardcoded_range(sample_id, tumor_info):
    """Compare each axis's tumor range against the hardcoded slices_dict."""
    print_separator("Comparing with AnomalousMRIDataset.slices_dict")
    
    expected_range = TUMOR_RANGES.get(sample_id)
    if expected_range is None:
        print(f"  Sample {sample_id} not in slices_dict!")
        return
    
    print(f"  Expected tumor range (from slices_dict): {expected_range.start} to {expected_range.stop}")
    
    for ax in range(3):
        info = tumor_info[ax]
        if info is not None:
            actual_start, actual_end = info["nonzero_range"]
            match = (abs(actual_start - expected_range.start) <= 5 and 
                     abs(actual_end - expected_range.stop) <= 5)
            status = "✓ MATCH" if match else "✗ MISMATCH"
            print(f"\n  Axis {ax}: actual tumor [{actual_start}, {actual_end}] "
                  f"vs expected [{expected_range.start}, {expected_range.stop}] → {status}")
        else:
            print(f"\n  Axis {ax}: No tumor found → ✗ MISMATCH")


def visualize_all_axes(volume, mask, sample_id, tumor_info):
    """
    Create a figure showing slices along each axis.
    For each axis, show 3 columns: 
      1. A mid-volume slice
      2. The slice with the most tumor
      3. The same slice from the mask
    """
    print_separator("Generating visualization")
    
    fig, axes = plt.subplots(3, 3, figsize=(15, 15))
    axis_labels = ["Axis 0 (image[i,:,:])", "Axis 1 (image[:,i,:])", "Axis 2 (image[:,:,i])"]
    col_labels = ["Mid-volume slice", "Best tumor slice", "Tumor mask"]
    
    for ax_idx in range(3):
        dim_size = volume.shape[ax_idx]
        mid_slice = dim_size // 2
        
        info = tumor_info[ax_idx]
        tumor_slice = info["best_slice"] if info else mid_slice
        
        # Get slices along the current axis
        if ax_idx == 0:
            img_mid = volume[mid_slice, :, :]
            img_tumor = volume[tumor_slice, :, :]
            mask_tumor = mask[tumor_slice, :, :]
        elif ax_idx == 1:
            img_mid = volume[:, mid_slice, :]
            img_tumor = volume[:, tumor_slice, :]
            mask_tumor = mask[:, tumor_slice, :]
        else:  # ax_idx == 2
            img_mid = volume[:, :, mid_slice]
            img_tumor = volume[:, :, tumor_slice]
            mask_tumor = mask[:, :, tumor_slice]
        
        # Plot
        axes[ax_idx, 0].imshow(img_mid.T, cmap='gray', origin='lower')
        axes[ax_idx, 0].set_title(f"{axis_labels[ax_idx]}\n{col_labels[0]} (i={mid_slice})")
        axes[ax_idx, 0].set_ylabel(f"Shape: {img_mid.shape}")
        
        axes[ax_idx, 1].imshow(img_tumor.T, cmap='gray', origin='lower')
        axes[ax_idx, 1].set_title(f"{col_labels[1]} (i={tumor_slice})")
        
        axes[ax_idx, 2].imshow(mask_tumor.T, cmap='hot', origin='lower')
        axes[ax_idx, 2].set_title(f"{col_labels[2]} (i={tumor_slice})")
    
    plt.suptitle(f"Axis Inspection for Sample {sample_id}\n"
                 f"Volume shape: {volume.shape}", fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    out_path = os.path.join(OUTPUT_DIR, f"axis_inspection_{sample_id}.png")
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved to: {out_path}")


def check_code_consistency(volume, mask, sample_id):
    """
    Directly simulate what each branch in AnomalousMRIDataset does
    and visualize the result so you can see if it looks like an axial slice.
    """
    print_separator("Simulating AnomalousMRIDataset code paths")
    
    tumor_range = TUMOR_RANGES[sample_id]
    mid_tumor = (tumor_range.start + tumor_range.stop) // 2
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Branch 1: "random" → image[slice_idx, ...]  (axis 0)
    s1 = volume[mid_tumor, ...]
    axes[0].imshow(s1.T, cmap='gray', origin='lower')
    axes[0].set_title(f'"random" branch\nimage[{mid_tumor}, ...]\nshape: {s1.shape}')
    
    # Branch 2: "iterateKnown" → image[:, :, i]  (axis 2)
    s2 = volume[:, :, mid_tumor]
    axes[1].imshow(s2.T, cmap='gray', origin='lower')
    axes[1].set_title(f'"iterateKnown" branch\nimage[:, :, {mid_tumor}]\nshape: {s2.shape}')
    
    # Branch 3: "iterateUnknown" → image[i, ...]  (axis 0)
    s3 = volume[mid_tumor, ...]
    axes[2].imshow(s3.T, cmap='gray', origin='lower')
    axes[2].set_title(f'"iterateUnknown" branch\nimage[{mid_tumor}, ...]\nshape: {s3.shape}')
    
    plt.suptitle(f"Code Branch Comparison — Sample {sample_id}\n"
                 f"Which one looks like an axial brain slice?", 
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    out_path = os.path.join(OUTPUT_DIR, f"code_branches_{sample_id}.png")
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved to: {out_path}")


def run_multiple_samples(n=3):
    """Run analysis on multiple samples for cross-validation."""
    print_separator("Multi-sample shape summary")
    
    sample_ids = list(TUMOR_RANGES.keys())[:n]
    
    for sid in sample_ids:
        vol = np.load(os.path.join(DATA_DIR, f"{sid}.npy"))
        msk = np.load(os.path.join(MASK_DIR, f"{sid}.npy"))
        print(f"  {sid}: volume={vol.shape}, mask={msk.shape}")


# ═══════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════
if __name__ == "__main__":
    
    # 1. Shape summary across multiple samples
    run_multiple_samples(n=5)
    
    # 2. Deep analysis on one sample  
    volume, mask = analyze_volume(SAMPLE_ID)
    
    # 3. Find where the tumor is along each axis
    tumor_info = find_tumor_center_per_axis(mask)
    
    # 4. Compare against hardcoded ranges
    check_against_hardcoded_range(SAMPLE_ID, tumor_info)
    
    # 5. Visual inspection — all axes
    visualize_all_axes(volume, mask, SAMPLE_ID, tumor_info)
    
    # 6. Compare what each code branch actually does
    check_code_consistency(volume, mask, SAMPLE_ID)
    
    print_separator("DONE")
    print(f"\n  Check the output images in:\n  {OUTPUT_DIR}/")
    print(f"\n  Look at 'axis_inspection_{SAMPLE_ID}.png' to see which axis shows")
    print(f"  a proper axial brain view (the 'looking down from the top' view).")
    print(f"\n  Look at 'code_branches_{SAMPLE_ID}.png' to see the inconsistency")
    print(f"  between the 'random' and 'iterateKnown' branches.\n")
