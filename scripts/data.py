import os
import zipfile
import shutil

# === CONFIGURATION ===
zip_path = "3D_Pathology_Detection/omar_2025_12_10.zip"  # Update with actual path
extract_dir = "3D_Pathology_Detection"         # Where to unzip
mask_dir = "3D_Pathology_Detection/data/teeth_masks"           # Destination for files with 'mask'
non_mask_dir = "3D_Pathology_Detection/data/teeth_volume"   # Destination for files without 'mask'

# === STEP 1: UNZIP THE ARCHIVE ===
with zipfile.ZipFile(zip_path, 'r') as zip_ref:
    zip_ref.extractall(extract_dir)

# === STEP 2: LOCATE THE teeth_volumes FOLDER ===
volumes_path = os.path.join(extract_dir, "omar_2025_12_10", "teeth_volumes")

# === STEP 3: CREATE DESTINATION FOLDERS IF NEEDED ===
os.makedirs(mask_dir, exist_ok=True)
os.makedirs(non_mask_dir, exist_ok=True)

# === STEP 4: SORT .NPY FILES BASED ON 'mask' IN FILENAME ===
for filename in os.listdir(volumes_path):
    if filename.endswith(".npy"):
        src = os.path.join(volumes_path, filename)
        if "mask" in filename.lower():
            dst = os.path.join(mask_dir, filename)
        else:
            dst = os.path.join(non_mask_dir, filename)
        shutil.copy2(src, dst)

print("Sorting complete.")
