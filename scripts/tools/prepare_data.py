import os
import zipfile
import tempfile
import numpy as np
import nibabel as nib
import glob
import dicom2nifti
import SimpleITK as sitk

# --- CONFIGURATION ---
SOURCE_ROOT = "./data/mri_dataset/Tumour_Dataset"
OUTPUT_ROOT = "./data/mri_dataset/Tumour_Processed"
TARGET_MASK_PATTERN = "cleaned_c3" # <--- UPDATED TARGET
# ---------------------

def create_body_mask(data):
    """
    Creates a binary mask of the brain/head region to ignore the large black background.
    """
    # Threshold at 5% of the max intensity (ignoring pure zeros)
    if np.max(data) == 0: return np.zeros_like(data, dtype=np.uint8)
    threshold = np.percentile(data[data > 0], 95) * 0.1
    return (data > threshold).astype(np.uint8)

def apply_bias_correction(image_data, body_mask):
    """
    Applies N4 Bias Field Correction ONLY inside the body mask.
    """
    print("    -> Running N4 Bias Field Correction...")
    
    raw_img = sitk.GetImageFromArray(image_data)
    raw_img = sitk.Cast(raw_img, sitk.sitkFloat32)
    
    mask_img = sitk.GetImageFromArray(body_mask)
    mask_img = sitk.Cast(mask_img, sitk.sitkUInt8)
    
    corrector = sitk.N4BiasFieldCorrectionImageFilter()
    corrector.SetMaximumNumberOfIterations([50, 50, 50])
    
    try:
        corrected_img = corrector.Execute(raw_img, mask_img)
        return sitk.GetArrayFromImage(corrected_img)
    except RuntimeError:
        return image_data

def robust_normalize(data, body_mask):
    """
    Normalizes data using stats from the BRAIN ONLY (ignoring background).
    """
    # 1. Zero out background
    data = data * body_mask
    
    pixels = data[body_mask > 0]
    if len(pixels) == 0: return data

    # 2. Robust Scaling (Median/IQR) to handle dark grey matter
    median = np.median(pixels)
    iqr = np.percentile(pixels, 75) - np.percentile(pixels, 25)
    
    limit_min = max(0, median - 1.5 * iqr)
    limit_max = median + 2.0 * iqr
    
    if limit_max <= limit_min:
        limit_min = pixels.min()
        limit_max = pixels.max()

    data = np.clip(data, limit_min, limit_max)
    data = (data - limit_min) / (limit_max - limit_min + 1e-8)
    
    return data * body_mask

def process_patient(patient_id, patient_dir, output_dir_img, output_dir_mask):
    print(f"Processing {patient_id}...")

    # --- 1. Load Tumor Mask (Targeting cleaned_c3) ---
    mask_zip = os.path.join(patient_dir, "tissue_classes.zip")
    if not os.path.exists(mask_zip):
        print(f"  [Skipped] No tissue_classes.zip")
        return

    with tempfile.TemporaryDirectory() as temp_dir:
        with zipfile.ZipFile(mask_zip, 'r') as z:
            z.extractall(temp_dir)
        
        # UPDATED: Look for cleaned_c3*.nii
        mask_files = glob.glob(os.path.join(temp_dir, "**", f"*{TARGET_MASK_PATTERN}*.nii*"), recursive=True)
        
        if not mask_files:
            print(f"  [Error] No mask matching '{TARGET_MASK_PATTERN}' found.")
            return
            
        mask_img = nib.load(mask_files[0])
        mask_img = nib.as_closest_canonical(mask_img)
        mask_data = mask_img.get_fdata()
        
        # Binarize (assuming probabilistic map)
        mask_data = (mask_data > 0.5).astype(np.uint8)

        # --- 2. Load T1 Scan ---
        t1_zips = glob.glob(os.path.join(patient_dir, "*IR_PREP*.zip"))
        if not t1_zips:
             print("  [Error] No T1 zip.")
             return
             
        t1_extract_dir = os.path.join(temp_dir, "t1_data")
        os.makedirs(t1_extract_dir, exist_ok=True)
        with zipfile.ZipFile(t1_zips[0], 'r') as z:
            z.extractall(t1_extract_dir)
        
        candidates = glob.glob(os.path.join(t1_extract_dir, "**", "*.nii*"), recursive=True)
        # Filter out anything that looks like a mask file to be safe
        valid_candidates = [f for f in candidates if not any(x in os.path.basename(f) for x in ['c1', 'c2', 'c3', 'c4', 'c5', 'tissue', 'cleaned'])]
        
        t1_path = None
        if valid_candidates:
            t1_path = valid_candidates[0]
        else:
            # Dicom Fallback
            best_dir, max_f = None, 0
            for root, _, files in os.walk(t1_extract_dir):
                dicoms = [f for f in files if f.endswith('.dcm') or "." not in f]
                if len(dicoms) > max_f:
                    max_f = len(dicoms)
                    best_dir = root
            if best_dir:
                try:
                    conv_dir = os.path.join(t1_extract_dir, "converted")
                    os.makedirs(conv_dir, exist_ok=True)
                    dicom2nifti.convert_directory(best_dir, conv_dir, compression=True, reorient=True)
                    gen = glob.glob(os.path.join(conv_dir, "*.nii*"))
                    if gen: t1_path = gen[0]
                except: pass

        if not t1_path: return

        t1_img = nib.load(t1_path)
        t1_img = nib.as_closest_canonical(t1_img)
        t1_data = t1_img.get_fdata()

        # --- 3. Resize/Resample ---
        if t1_data.shape != mask_data.shape:
            print(f"  -> Resizing T1 to match Mask...")
            import nibabel.processing
            t1_img = nibabel.processing.resample_from_to(t1_img, mask_img, order=1)
            t1_data = t1_img.get_fdata()

        # --- 4. PRE-PROCESSING CHAIN ---
        
        # A. Create Body Mask (Ignore background padding)
        body_mask = create_body_mask(t1_data)
        
        # B. Bias Field Correction (masked)
        t1_data = apply_bias_correction(t1_data, body_mask)
        
        # C. Robust Normalization (masked)
        t1_data = robust_normalize(t1_data, body_mask)
        
        np.save(os.path.join(output_dir_img, f"{patient_id}.npy"), t1_data.astype(np.float32))
        np.save(os.path.join(output_dir_mask, f"{patient_id}.npy"), mask_data.astype(np.uint8))
        
        print(f"  [Success] Saved {patient_id}.npy")

def main():
    img_out = os.path.join(OUTPUT_ROOT, "raw_cleaned")
    mask_out = os.path.join(OUTPUT_ROOT, "mask")
    os.makedirs(img_out, exist_ok=True)
    os.makedirs(mask_out, exist_ok=True)

    patient_folders = [f for f in os.listdir(SOURCE_ROOT) if os.path.isdir(os.path.join(SOURCE_ROOT, f))]
    for pid in patient_folders:
        try:
            process_patient(pid, os.path.join(SOURCE_ROOT, pid), img_out, mask_out)
        except Exception as e:
            print(f"  [Crash] {pid}: {e}")

import matplotlib.pyplot as plt
import numpy as np
slices_dict = {
            "17904": range(165, 205), "18428": range(177, 213), "18582": range(160, 190), 
            "18638": range(160, 212), "18675": range(140, 200), "18716": range(135, 190), 
            "18756": range(150, 205), "18863": range(130, 190), "18886": range(120, 180), 
            "18975": range(170, 194), "19015": range(158, 195), "19085": range(155, 195), 
            "19275": range(184, 213), "19277": range(158, 209), "19357": range(158, 210), 
            "19398": range(164, 200), "19567": range(160, 200), "19423": range(142, 200),
            "19628": range(147, 210), "19691": range(155, 200), "19723": range(140, 170), 
            "19849": range(150, 180)
        } 

for id in slices_dict:
    brain_file = f"./data/mri_dataset/Tumour_Processed/raw_cleaned/{id}.npy"
    mask_file = f"./data/mri_dataset/Tumour_Processed/mask/{id}.npy"

    brain_data = np.load(brain_file)
    mask_data = np.load(mask_file)
    idx = np.random.choice(list(slices_dict[id]))
    plt.figure(figsize=(12, 6))
    plt.subplot(1, 2, 1)
    plt.title("Brain Scan Slice")
    plt.imshow(brain_data[:, :, idx], cmap='gray')
    plt.axis('off')
    plt.subplot(1, 2, 2)
    plt.title("Tumor Mask Slice")
    plt.imshow((mask_data[:, :, idx] > 0).astype(float), cmap='gray')
    print(f"{id}", mask_data[:, :, idx].max(), mask_data[:, :, idx].min(), np.percentile(mask_data[:, :, idx], 50))
    plt.axis('off')
    plt.savefig(f"./data/visualization_{id}.png")