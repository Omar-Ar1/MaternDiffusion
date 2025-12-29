import os
import zipfile
import tempfile
import numpy as np
import nibabel as nib
import dicom2nifti
import glob

# --- CONFIGURATION ---
SOURCE_ROOT = "./data/mri_dataset/Tumour_Dataset"
OUTPUT_ROOT = "./data/mri_dataset/Tumour_Processed"

# Order of preference. If "DES" fails, it tries "tissue_classes", etc.
CANDIDATE_KEYWORDS = ["DES", "tissue_classes", "segmentation", "mask"] 
# ---------------------

def find_valid_image_file(root_dir):
    """
    Finds a valid NIfTI or DICOM file, ignoring PDFs/TXTs.
    Returns: (path_to_file, is_nifti_bool)
    """
    valid_extensions = ('.nii', '.nii.gz', '.dcm', '.ima')
    
    for dirpath, _, filenames in os.walk(root_dir):
        if "__MACOSX" in dirpath: continue
        
        # 1. Look for NIfTI first (Best case)
        for f in filenames:
            if f.endswith(('.nii', '.nii.gz')):
                return os.path.join(dirpath, f), True
                
        # 2. Look for DICOM single file (Fallback)
        for f in filenames:
            if f.lower().endswith(valid_extensions) and not f.startswith('.'):
                return os.path.join(dirpath, f), False
                
    return None, None

def process_patient_mask(patient_id, patient_dir, output_dir):
    print(f"Processing {patient_id}...")
    
    found_success = False
    
    # Try each keyword in order (DES -> tissue_classes -> ...)
    for keyword in CANDIDATE_KEYWORDS:
        search_path = os.path.join(patient_dir, f"*{keyword}*.zip")
        candidates = glob.glob(search_path)
        
        if not candidates:
            continue # Try next keyword
            
        target_zip = candidates[0]
        print(f"  -> Trying zip: {os.path.basename(target_zip)}")
        
        with tempfile.TemporaryDirectory() as temp_dir:
            try:
                with zipfile.ZipFile(target_zip, 'r') as zip_ref:
                    zip_ref.extractall(temp_dir)
                
                # A. Check for pre-converted NIfTI or Single DICOM
                file_path, is_nifti = find_valid_image_file(temp_dir)
                
                # B. If no single file, try Directory Conversion (standard DICOM series)
                if not file_path:
                    # Find folder with most files (assuming it's a DICOM series)
                    best_dir = temp_dir
                    max_files = 0
                    for dp, _, fn in os.walk(temp_dir):
                        if "__MACOSX" in dp: continue
                        count = len([x for x in fn if not x.startswith('.')])
                        if count > max_files:
                            max_files = count
                            best_dir = dp
                    
                    if max_files > 1:
                        nifti_out = os.path.join(temp_dir, "nifti_out")
                        os.makedirs(nifti_out, exist_ok=True)
                        try:
                            dicom2nifti.convert_directory(best_dir, nifti_out, compression=True, reorient=True)
                            gen = glob.glob(os.path.join(nifti_out, "*.nii.gz"))
                            if gen:
                                file_path = gen[0]
                                is_nifti = True
                        except:
                            pass

                if not file_path:
                    print(f"     [Info] Zip {keyword} contained no valid images (likely reports/PDFs).")
                    continue # Try next keyword

                # C. Load & Save
                img = nib.load(file_path)
                img = nib.as_closest_canonical(img) # Fix orientation
                data = img.get_fdata()

                # Ensure mask is 0-1 (Binary) or Class labels
                # If data is [0, 255], map 255 -> 1
                if np.max(data) > 1:
                    data = (data > 0).astype(np.float32) # Binarize
                
                save_path = os.path.join(output_dir, f"{patient_id}.npy")
                np.save(save_path, data.astype(np.uint8))
                print(f"  [Success] Saved mask from {keyword} (Shape: {data.shape})")
                
                found_success = True
                break # Stop checking other keywords for this patient

            except Exception as e:
                print(f"     [Error] Failed processing {keyword}: {e}")
    
    if not found_success:
        print(f"  [Failure] No usable mask found for {patient_id} in {CANDIDATE_KEYWORDS}")

def main_bis():
    mask_out_dir = os.path.join(OUTPUT_ROOT, "mask")
    os.makedirs(mask_out_dir, exist_ok=True)
    
    if not os.path.exists(SOURCE_ROOT):
        print(f"Error: Source {SOURCE_ROOT} not found.")
        return

    patient_folders = [f for f in os.listdir(SOURCE_ROOT) if os.path.isdir(os.path.join(SOURCE_ROOT, f))]
    
    for pid in patient_folders:
        process_patient_mask(pid, os.path.join(SOURCE_ROOT, pid), mask_out_dir)


import os
import numpy as np
import matplotlib.pyplot as plt
from torchvision import transforms

mask_path = "./data/teeth_masks/CBCT_I23938_N22_mask.npy"
mask = np.load(mask_path)  # shape: (256, 256, 156)

print(f"Mask Shape: {mask.shape}")

print(mask.dtype, np.min(mask), np.max(mask))

mid_slice = mask.shape[0] // 2
slice_img = mask[mid_slice, :, :]  # ensure uint8 for PIL

processed_img = slice_img

plt.imshow(processed_img, cmap='gray')
plt.title(f"Axial Slice {mid_slice}")
plt.savefig("./data/tooth.png")

mask_path = "./data/teeth_volume/CBCT_I23938_N22.npy"
mask = np.load(mask_path)  # shape: (256, 256, 156)

print(f"Mask Shape: {mask.shape}")

print(mask.dtype, np.min(mask), np.max(mask))

mid_slice = mask.shape[0] // 2
slice_img = mask[mid_slice, :, :]  # ensure uint8 for PIL

processed_img = slice_img

plt.imshow(processed_img, cmap='gray')
plt.title(f"Axial Slice {mid_slice}")
plt.savefig("./data/tooth_0.png")