import os, json, random, re
from typing import List, Tuple, Optional, Any, Set
import hashlib
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path
from collections import Counter
from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MultiLabelBinarizer
from scipy.ndimage import binary_dilation, generate_binary_structure
from skimage.morphology import ball

class ToothNPYDataset(Dataset):
    """
    Dataset for tooth CBCT volumes with stratified splitting by Patient/CBCT ID.
    
    Supports both healthy and pathological teeth:
    - Healthy: train/val/test splits (saved to JSON)
    - Pathological: train/val splits only (saved to JSON)
    """
    TRANSLATION = {
    'Image radioclaire évoquant une carie': 'Radiolucent image suggestive of dental caries',
    'Dent incluse': 'Impacted tooth',
    'LIPOE / Lésion peri apicale': 'Periapical lesion (LIPOE)',
    'Racine résiduelle': 'Residual root',
    'Perte osseuse / Parodontopathie': 'Bone loss / Periodontal disease',
    'Anomalie inconnue': 'Unknown anomaly',
    'Lésion inter-radiculaire': 'Inter-radicular lesion',
    'Dent ectopique': 'Ectopic tooth',
    'Péri-implantite': 'Peri-implantitis',
    'Tartre': 'Dental calculus (tartar)',
    'Dépassement de pâte dentaire / Corps étranger': 'Overextension of dental filling / Foreign body',
    'Résorption interne et externe': 'Internal and external resorption'
}

    def __init__(self, 
                 tooth_root: str, 
                 mask_root: str,
                 metadata_path: str = './data/teeth_cbct.json',
                 structure_path: str = './data/folder_structure.json',
                 shape: Tuple[int] = (64, 64, 32),
                 transform=None, 
                 healthy: bool = True, 
                 split: str = 'train',
                 val_ratio: float = 0.15,
                 test_ratio: float = 0.15,
                 rng_seed: int = 42,
                 splits_dir: str = './data/splits'):

        """
        Args:
            tooth_root: Path to directory containing tooth volumes (.npy)
            mask_root: Path to directory containing masks (.npy)
            size: Target size for volume resizing
            transform: Optional transform to apply
            healthy: If True, load healthy teeth; if False, load pathological teeth
            split: 'train', 'val', or 'test' (test only available for healthy)
            val_ratio: Validation split ratio
            test_ratio: Test split ratio (only for healthy teeth)
            rng_seed: Random seed for reproducibility
            splits_dir: Directory to save/load split configurations
        """
    
        self.tooth_root = Path(tooth_root)
        self.mask_root = Path(mask_root)
        self.shape = shape
        self.transform = transform
        self.healthy = healthy
        self.rng = random.Random(rng_seed)
        self.split = split
        self.splits_dir = Path(splits_dir)
        self.splits_dir.mkdir(parents=True, exist_ok=True)

        if not os.path.exists(metadata_path) or not os.path.exists(structure_path):
            raise FileNotFoundError(f"Metadata files not found.")

        with open(metadata_path, 'r') as f:
            self.teeth_dict = json.load(f)
        with open(structure_path, 'r') as f:
            filtered_data = json.load(f)
            
        self.filtered_healthy = filtered_data.get("dent_saine_native", [])
        self.healthy_treated = filtered_data.get("dent_saine_traitee", [])
        self.all_files = set(f.name for f in self.tooth_root.glob("*.npy"))
        
        if healthy:
            if split not in ['train', 'val', 'test']:
                raise ValueError(f"Invalid split '{split}' for healthy dataset. Options: train, val, test")
            self._build_healthy_dataset(val_ratio, test_ratio, rng_seed)
        else:
            if split not in ['val', 'test']:
                # For pathological data, we force 'test' as the only split identifier
                print(f"Info: Pathological data uses two splits for validation and test. Mapping '{split}' to 'test'.")
                self.split = 'test'
            self._build_pathological_dataset(val_ratio, test_ratio, rng_seed)

    def _get_split_config_hash(self, val_ratio: float, test_ratio: float, rng_seed: int, is_healthy: bool) -> str:
        """Unique hash for split configuration."""
        config_str = f"{val_ratio}_{test_ratio}_{rng_seed}_{is_healthy}"
        return hashlib.md5(config_str.encode()).hexdigest()[:8]

    def _load_or_create_splits(self, filename: str, creation_fn, *args):
        filepath = self.splits_dir / filename
        if filepath.exists():
            print(f"✓ Loading existing splits from {filepath}")
            with open(filepath, 'r') as f:
                return json.load(f)
        
        print(f"Creating new splits (saving to {filepath})...")
        splits_data = creation_fn(*args)
        with open(filepath, 'w') as f:
            json.dump(splits_data, f, indent=2)
        return splits_data

    # ------------------------------------------------------------------------
    # Healthy Logic (Train/Val/Test)
    # ------------------------------------------------------------------------
    def _build_healthy_dataset(self, val_ratio, test_ratio, rng_seed):
        h_hash = self._get_split_config_hash(val_ratio, test_ratio, rng_seed, is_healthy=True)
        split_filename = f"healthy_splits_{h_hash}.json"
        
        splits = self._load_or_create_splits(split_filename, self._create_healthy_splits, val_ratio, test_ratio, rng_seed)
        
        data = splits[self.split]
        self.tooth_files = [self.tooth_root / item['volume'] for item in data]
        self.mask_files = [self.mask_root / item['mask'] for item in data]
        self.diseases_type = None
        self._print_stats(data)

    def _create_healthy_splits(self, val_ratio, test_ratio, rng_seed):
        candidates = []
        for vol in self.filtered_healthy:
            n = vol[-2:]
            if n in ["51", "52", "53"]: continue # Exclude Dedicuous Teeth
            if f"{vol}.npy" in self.all_files:
                try:
                    arr = np.load(self.tooth_root / f"{vol}.npy", mmap_mode='r') 
                    if arr.size == 0 or 0 in arr.shape:
                        continue
                except (OSError, ValueError):
                    # File missing, corrupted, or unreadable
                    continue
                candidates.append((f"{vol}.npy", f"{vol}_mask.npy", n))

        if not candidates: raise ValueError("No healthy candidates found.")

        tooth_ids = [c[2] for c in candidates]
        
        # 1. Split Test
        train_val, test = groupwise_split_by_cbct(candidates, tooth_ids, test_size=test_ratio, random_state=rng_seed)
        
        # 2. Split Train/Val
        adj_val_ratio = val_ratio / (1.0 - test_ratio + 1e-6)
        train_ids = [x[2] for x in train_val]
        train, val = groupwise_split_by_cbct(train_val, train_ids, test_size=adj_val_ratio, random_state=rng_seed)
        
        _verify_no_cbct_overlap(train, val, test)

        return {
            'train': [{'volume': v, 'mask': m, 'tooth_id': t} for v, m, t in train],
            'val':   [{'volume': v, 'mask': m, 'tooth_id': t} for v, m, t in val],
            'test':  [{'volume': v, 'mask': m, 'tooth_id': t} for v, m, t in test],
            'config': {'val_ratio': val_ratio, 'test_ratio': test_ratio, 'seed': rng_seed}
        }

    # ------------------------------------------------------------------------
    # Pathological Logic (One Split - Filtered)
    # ------------------------------------------------------------------------
    def _build_pathological_dataset(self, val_ratio, test_ratio, rng_seed):
        # We include 'val_ratio' and 'test_ratio' in the hash even though pathological isn't split by them,
        # because we need to match the EXACT healthy configuration to know which patients to exclude.
        p_hash = self._get_split_config_hash(val_ratio, test_ratio, rng_seed, is_healthy=False)
        split_filename = f"pathological_splits_{p_hash}.json"
        
        splits = self._load_or_create_splits(
            split_filename, 
            self._create_pathological_split, 
            val_ratio, test_ratio, rng_seed
        )
        
        data = splits[self.split] # Should be 'test'
        self.tooth_files = [self.tooth_root / item['volume'] for item in data]
        self.mask_files = [self.mask_root / item['mask'] for item in data]
        self.diseases_type = [item['diseases'] for item in data]
        self._print_stats(data, has_disease=True)

    def _create_pathological_split(self, val_ratio, test_ratio, rng_seed):
        # 1. Load Exclusion List from Healthy Splits
        # We must find the *matching* healthy split file to identify patients used in training.
        h_hash = self._get_split_config_hash(val_ratio, test_ratio, rng_seed, is_healthy=True)
        healthy_json = self.splits_dir / f"healthy_splits_{h_hash}.json"
        
        excluded_cbcts_test: Set[str] = set()
        excluded_cbcts_val: Set[str] = set()
        if healthy_json.exists():
            with open(healthy_json, 'r') as f:
                h_data = json.load(f)
                # Exclude patients from TRAIN and VAL (Test patients are technically unseen by model, 
                # but usually we exclude all healthy candidates from Train/Val)
                # Requirement: "Patients not present in Train/Val splits of healthy"
                count_train = set()
                count_val = set()
                count_test = set()
                for s in ['train', 'val', 'test']:
                    for item in h_data.get(s, []):
                        cbct_id = _extract_cbct_id(item['volume'])
                        if s == 'train': count_train.add(cbct_id)
                        if s == 'val': count_val.add(cbct_id)
                        if s == 'test': count_test.add(cbct_id)
                        # Exclude patients from TRAIN + TEST for pathological validation
                        if s in ['train', 'test']: excluded_cbcts_val.add(cbct_id)
                        
                        # Exclude patients from TRAIN + VAL for pathological test
                        if s in ['train', 'val']: excluded_cbcts_test.add(cbct_id)
                        
            print(f'Found {len(count_train)} patients in Healthy Train Set')
            print(f'Found {len(count_test)} patients in Healthy Test Set')
            print(f'Found {len(count_val)} patients in Healthy Validation Set')

            print(f"Creating Pathological split. Excluded {len(excluded_cbcts_test)} patients found in Healthy Train/Val. Excluded {len(excluded_cbcts_val)} patients found in Healthy Train/Test")
        else:
            print("⚠️ Warning: Corresponding Healthy splits not found. Creating Pathological set without exclusions.")

        # 2. Collect Candidates
        candidates = {'test': [], 'val': []}
        for vol_id, vol_data in self.teeth_dict.items():
            # Filter: Strict Exclusion
            if vol_id in (excluded_cbcts_val & excluded_cbcts_test):
                continue
            
            split = 'test' if vol_id in excluded_cbcts_val else 'val'

            others = vol_data.get('others', {})
            for n, tooth_data in others.items():
                raw_diseases = tooth_data.get('diseases', [])
                if not raw_diseases: continue
                
                diseases_list = []
                for d in raw_diseases:
                    if d.get('type') == "50": continue 
                    trans = self.TRANSLATION.get(d['translation'].strip(), d['translation'].strip())
                    if trans not in diseases_list: diseases_list.append(trans)
                
                if not diseases_list: continue

                base_name = f"{vol_id}_N{n}"
                if base_name in (self.filtered_healthy): continue
                
                if f"{base_name}.npy" in self.all_files:
                    try:
                        arr = np.load(self.tooth_root / f"{base_name}.npy", mmap_mode='r') 
                        if arr.size == 0 or 0 in arr.shape:
                            continue
                    except (OSError, ValueError):
                        # File missing, corrupted, or unreadable
                        continue
                    candidates[split].append((f"{base_name}.npy", f"{base_name}_mask.npy", n, diseases_list))

        if not candidates['test']: raise ValueError("No valid test pathological teeth found after exclusion.")
        if not candidates['val']: raise ValueError("No valid validation pathological teeth found after exclusion.")
        
        # 3. Save as single 'test' split
        # We shuffle simply to mix the order, but all go into one bin.
        rng = random.Random(rng_seed)
        rng.shuffle(candidates['test'])
        rng.shuffle(candidates['val'])
        return {
            'val': [{'volume': v, 'mask': m, 'tooth_id': t, 'diseases': d} for v, m, t, d in candidates['val']],
            'test': [{'volume': v, 'mask': m, 'tooth_id': t, 'diseases': d} for v, m, t, d in candidates['test']],
            'config': {'val_ratio': val_ratio, 'test_ratio': test_ratio, 'seed': rng_seed, 'excluded_patients': len(excluded_cbcts_val) + len(excluded_cbcts_test)}
        }

    def _print_stats(self, data, has_disease=False):
        print(f"Loaded {'healthy' if self.healthy else 'pathological'} split='{self.split}': {len(data)} samples")
        ids = [x['tooth_id'] for x in data]
        print(f"Top 5 teeth: {Counter(ids).most_common(5)}")
        if has_disease:
            all_d = [d for x in data for d in x['diseases']]
            print(f"Top 5 pathologies: {Counter(all_d).most_common(5)}")

    def __len__(self):
        return len(self.tooth_files)

    def __getitem__(self, idx):
            volume_path = self.tooth_files[idx]
            mask_path = self.mask_files[idx]
            
            # Load volume
            # We load as is first to check the range, then cast to float
            v_raw = np.load(volume_path)
            v = v_raw.astype(np.float32)
            
            # --- DYNAMIC BIT DEPTH LOGIC ---
            # Determine the normalization constant based on the data range.
            # If the volume has values > 4095, it is certainly > 12-bit (likely 16-bit).
            # We default to 4095 unless the data proves otherwise.
            if v.max() > 4095:
                norm_max = 65535.0
            else:
                norm_max = 4095.0
            # -------------------------------

            tooth_id = int(volume_path.stem[-2:])
            
            try:
                mask_raw = np.load(mask_path)
                if (mask_raw == tooth_id).any():
                    mask = (mask_raw == tooth_id)
                mask = mask_raw.astype(np.float32)
                struct = generate_binary_structure(3, 1)
                mask = binary_dilation(mask, structure=struct, iterations=5).astype(np.float32)
            except Exception:
                mask = np.ones_like(v)

            if (tooth_id // 10) in [1, 2]:
                v = np.flip(v, axis=0).copy()
                mask = np.flip(mask, axis=0).copy()
                
            v_t = torch.from_numpy(v).unsqueeze(0).unsqueeze(0)
            m_t = torch.from_numpy(mask).unsqueeze(0).unsqueeze(0)

            v_t = F.interpolate(v_t, size=self.shape, mode="trilinear", align_corners=False)
            m_t = F.interpolate(m_t, size=self.shape, mode="nearest")

            # --- MODIFIED NORMALIZATION ---
            # Clamp to the dynamic max value we detected earlier
            v_t = torch.clamp(v_t, 0.0, norm_max)
            
            # Normalize to [-1, 1] using the dynamic constant
            v_t = (v_t / norm_max) * 2.0 - 1.0
            # ------------------------------
            
            sample = {'volume': v_t.squeeze(0), 'mask': m_t.squeeze(0)}
            if self.transform:
                sample = self.transform(sample)
            
            if self.healthy:
                return sample['volume'], sample['mask'], tooth_id
            else:
                return sample['volume'], sample['mask'], tooth_id, _format_ids(self.diseases_type[idx])

# ============================================================================
# Helper Functions
# ============================================================================
def _format_ids(ids: List[Any]) -> str:
    """Pretty string for a list of IDs, wrapped to avoid very long lines."""
    if ids is None or len(ids) == 0:
        return "No Pathologies"
    return ", ".join(map(str, ids)).strip()

def _extract_cbct_id(filename: str) -> str:
    """Extracts CBCT (Patient) ID from a filename like 'VolumeID_NXX.npy'."""
    # Assumes format ID_NXX.npy or ID.npy. Splitting by '_N' is robust for your naming.
    return filename.split('_N')[0]

def _create_stratification_labels(tooth_ids: List[int], disease_lists: Optional[List[List]] = None) -> np.ndarray:
    """
    Create stratification labels for multi-label pathology classification.
    
    For healthy teeth: uses tooth_id directly
    For pathological teeth: combines tooth_id with pathology signature
    
    Args:
        tooth_ids: List of tooth identifiers
        disease_lists: List of disease lists for each sample (None for healthy)
    
    Returns:
        Array of stratification labels
    """
    if disease_lists is None:
            return np.array(tooth_ids)
        
    strat_labels = []
    for tooth_id, diseases in zip(tooth_ids, disease_lists):
        disease_sig = tuple(sorted(diseases)) if diseases else ()
        strat_labels.append(f"{tooth_id}_{disease_sig}")
    
    return np.array(strat_labels)

def groupwise_split_by_cbct(data_tuples: List[Tuple], 
                            labels: List[Any], 
                            test_size: float = 0.1, 
                            random_state: int = 42) -> Tuple[List[Tuple], List[Tuple]]:
    """
    Ensures all teeth from the same CBCT (patient) stay in the same split.

    Args:
        data_tuples: list of (volume_name, mask_name, tooth_id)
        labels: list of tooth labels (for stratification)
        test_size: fraction for validation/test split
        random_state: random seed

    Returns:
        train_data, val_data
    """
    # Handle 0.0 ratio explicitly to avoid sklearn errors 
    if test_size <= 0:
        return data_tuples, []
    if test_size >= 1.0:
        return [], data_tuples
    # Extract CBCT IDs (assumes format "VolumeID_NXX")
    cbct_ids = [item[0].split('_N')[0] for item in data_tuples]
    unique_cbcts = list(set(cbct_ids))
    
    # Group samples by CBCT
    cbct_to_samples = {cbct: [] for cbct in unique_cbcts}
    for item, cbct in zip(data_tuples, cbct_ids):
        cbct_to_samples[cbct].append(item)

    # Check if we have enough patients to split
    if len(unique_cbcts) < 2 and test_size > 0:
        # Fallback for very small datasets: put everything in train
        # or handle as per requirement. Here we just return train to avoid crashes.
        return data_tuples, []

    try:
        train_cbcts, val_cbcts = train_test_split(
            unique_cbcts,
            test_size=test_size,
            random_state=random_state,
        )
    except ValueError:
        # Fallback if sklearn complains about empty train set due to rounding
        return data_tuples, []

    # Flatten back to samples
    train_data = [s for cbct in train_cbcts for s in cbct_to_samples[cbct]]
    val_data = [s for cbct in val_cbcts for s in cbct_to_samples[cbct]]

    return train_data, val_data

def _verify_no_cbct_overlap(train_tuples: List, val_tuples: List, test_tuples: Optional[List] = None) -> None:
    def extract_cbcts(tuples): return {t[0].split('_N')[0] for t in tuples}
    train_cbcts = extract_cbcts(train_tuples)
    val_cbcts = extract_cbcts(val_tuples)
    test_cbcts = extract_cbcts(test_tuples) if test_tuples else set()
    overlap = (train_cbcts & val_cbcts) | (train_cbcts & test_cbcts) | (val_cbcts & test_cbcts)
    if overlap:
        print(f"⚠️ WARNING: CBCT overlap detected! {overlap}")
    else:
        print("✅ No CBCT overlap across splits.")

