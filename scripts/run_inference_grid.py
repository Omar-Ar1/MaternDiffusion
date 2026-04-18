#!/usr/bin/env python3
"""
run_inference_grid.py
=====================
Generates a publication-quality figure grid showing anomaly detection results
across multiple noise types, each with its own optimal t*.

Layout: (N_noise_types × N_samples) rows × 6 columns
Columns: x₀ (input), x_t (noised), x̂₀ (recon), E_sq (error), E_seg (segmentation), GT

Usage:
    python scripts/run_inference_grid.py \
        --pathology_root /path/to/Tumour_Processed \
        --output_path ./output/inference_grid.png \
        --n_samples 3 \
        --sample_mode top_dice
"""

import os, sys, argparse, json
import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from torch.amp import autocast
from tqdm import tqdm

# Project imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.pathology.data.mri_data import AnomalousMRIDataset
from src.pathology.factory import ModelFactory
from src.pathology.utils.common import set_seed


# ─────────────────────────────────────────────────────────────
# 1. Configuration
# ─────────────────────────────────────────────────────────────

# Default noise configs — each entry maps to one row group in the figure
# Each noise type has its own optimal t_star
DEFAULT_NOISE_CONFIGS = [
    {
        "noise_type": "gaussian",
        "label": "Gaussian",
        "checkpoint": "output/experiments/mri_diffusion_gaussian_seed42/checkpoints/last.ckpt",
        "t_star": 450,
        "smoothness": 1.5,
        "length_scale": [5.0],
    },
    {
        "noise_type": "simplex_fbm",
        "label": "Simplex FBM",
        "checkpoint": "output/experiments/mri_diffusion_simplex_fbm_seed42/checkpoints/periodic-diffusion-mri-epoch=399.ckpt",
        "t_star": 250,
        "smoothness": 1.5,
        "length_scale": [5.0],
    },
    {
        "noise_type": "matern",
        "label": "Matérn",
        "checkpoint": "output/new/experiments/nu1.0_rho10.0/normalized_psd/mri_diffusion_matern_seed42/checkpoints/periodic-diffusion-mri-epoch=399.ckpt",
        "t_star": 350,
        "smoothness": 1.0,
        "length_scale": [10.0, 10.0],
    },
]


def parse_args():
    p = argparse.ArgumentParser(description="Inference visualisation grid")

    # Data
    p.add_argument("--pathology_root", type=str, required=True,
                   help="Root dir of the MRI pathology dataset (contains raw_cleaned/ and mask/)")
    p.add_argument("--output_path", type=str, default="./output/inference_grid.png",
                   help="Where to save the output figure")

    # Model / inference
    p.add_argument("--base", type=int, default=64)
    p.add_argument("--shape", type=int, nargs="+", default=[256, 256])
    p.add_argument("--diffusion_steps", type=int, default=1000)
    p.add_argument("--beta_schedule", type=str, default="cosine")
    p.add_argument("--time_dim", type=int, default=256)
    p.add_argument("--seed", type=int, default=42)

    # Sample selection
    p.add_argument("--n_samples", type=int, default=3,
                   help="Number of examples per noise type")
    p.add_argument("--sample_mode", type=str, default="top_dice",
                   choices=["fixed", "top_dice", "random", "worst_dice"],
                   help="How to pick which slices to display. "
                        "'fixed': use --patient_ids; "
                        "'top_dice': pick slices with highest Dice across ALL patients & slices; "
                        "'worst_dice': pick slices with worst Dice; "
                        "'random': random patient + slice.")
    p.add_argument("--patient_ids", type=str, nargs="*", default=None,
                   help="Patient IDs to use when sample_mode='fixed' (e.g. 18638 19277 18975)")
    p.add_argument("--slice_mode", type=str, default="max_error",
                   choices=["max_error", "mid", "max_tumor"],
                   help="Which slice to pick per patient (used for 'fixed' and 'random' modes): "
                        "'max_error': highest reconstruction error; "
                        "'mid': middle of tumor range; "
                        "'max_tumor': largest tumor area in GT.")

    # Noise configs (JSON override)
    p.add_argument("--noise_configs_json", type=str, default=None,
                   help="Path to a JSON file overriding DEFAULT_NOISE_CONFIGS")

    # Simplex noise params (used when loading simplex model)
    p.add_argument("--octaves", type=int, default=6)
    p.add_argument("--lacunarity", type=float, default=2.0)
    p.add_argument("--gain", type=float, default=0.5)
    p.add_argument("--base_freq", type=float, default=1/64)
    p.add_argument("--noise_batch_size", type=int, default=32)
    p.add_argument("--cache_size", type=int, default=4000)
    p.add_argument("--queue_size", type=int, default=1)
    p.add_argument("--seed_offset", type=int, default=0)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--noise_scale", type=float, default=1.0)

    # Display
    p.add_argument("--dpi", type=int, default=300)
    p.add_argument("--seg_threshold_mode", type=str, default="otsu",
                   choices=["otsu", "percentile"],
                   help="How to threshold E_sq for E_seg column")
    p.add_argument("--seg_percentile", type=float, default=95.0,
                   help="Percentile for thresholding if mode=percentile")

    return p.parse_args()


# ─────────────────────────────────────────────────────────────
# 2. Helpers
# ─────────────────────────────────────────────────────────────

def build_args_namespace(cli_args, noise_cfg):
    """Build a minimal argparse.Namespace that ModelFactory and GaussianDiffusion expect."""
    ns = argparse.Namespace(
        model="diffusion",
        dataset="mri",
        dim=2,
        base=cli_args.base,
        shape=cli_args.shape,
        time_dim=cli_args.time_dim,
        diffusion_steps=cli_args.diffusion_steps,
        beta_schedule=cli_args.beta_schedule,
        noise_type=noise_cfg["noise_type"],
        smoothness=noise_cfg.get("smoothness", 1.5),
        length_scale=noise_cfg.get("length_scale", [5.0]),
        noise_scale=cli_args.noise_scale,
        # Simplex params
        cache_size=cli_args.cache_size,
        octaves=cli_args.octaves,
        lacunarity=cli_args.lacunarity,
        gain=cli_args.gain,
        base_freq=cli_args.base_freq,
        seed_offset=cli_args.seed_offset,
        noise_batch_size=cli_args.noise_batch_size,
        queue_size=cli_args.queue_size,
        num_workers=cli_args.num_workers,
        # Matern stochastic (not used here)
        matern_stochastic=False,
    )
    # Build noise_config dict (expected by GaussianDiffusion.__init__)
    ns.noise_config = {
        'shape': ns.shape,
        'cache_size': ns.cache_size,
        'octaves': ns.octaves,
        'lacunarity': ns.lacunarity,
        'gain': ns.gain,
        'base_freq': ns.base_freq,
        'seed_offset': ns.seed_offset,
        'noise_batch_size': ns.noise_batch_size,
        'queue_size': ns.queue_size,
        'num_workers': ns.num_workers,
        'smoothness': ns.smoothness,
        'length_scale': ns.length_scale,
        'noise_scale': ns.noise_scale,
    }
    return ns


def pick_slice_idx(x_slices, mask_slices, model, device, t_star, mode="max_error"):
    """
    Given a stack of slices (N, 1, H, W) and masks, pick the best slice index
    according to `mode`.

    Returns: int (index into the stack)
    """
    if mode == "mid":
        return x_slices.shape[0] // 2

    if mode == "max_tumor":
        # Largest GT mask area
        areas = mask_slices.view(mask_slices.shape[0], -1).sum(dim=1)
        return torch.argmax(areas).item()

    if mode == "max_error":
        # Run quick inference on all slices in small batches, pick highest error
        errors = []
        bs = 16
        for start in range(0, x_slices.shape[0], bs):
            batch = x_slices[start:start+bs].to(device)
            t = torch.full((batch.shape[0],), t_star, device=device, dtype=torch.long)
            x_t, _ = model.q_sample(batch, t)
            with autocast(device_type="cuda", enabled=True, dtype=torch.bfloat16):
                x_hat = model.ddim_sample(
                    shape=batch.shape, device=device, x_t=x_t,
                    start_t=t_star, ddim_steps=max(1, t_star // 5)
                )
            err = ((batch - x_hat) ** 2).mean(dim=(1, 2, 3))
            errors.append(err.cpu())
        errors = torch.cat(errors)
        return torch.argmax(errors).item()

    raise ValueError(f"Unknown slice mode: {mode}")


def compute_dice(pred_mask, gt_mask, eps=1e-6):
    """Dice coefficient between two binary tensors."""
    pred = pred_mask.float().flatten()
    gt = gt_mask.float().flatten()
    intersection = (pred * gt).sum()
    return (2.0 * intersection + eps) / (pred.sum() + gt.sum() + eps)


@torch.no_grad()
def run_inference_single(model, x_slice, mask_slice, device, t_star, threshold_mode="otsu", seg_percentile=95.0):
    """
    Run forward noising + DDIM denoising on a single slice.

    Returns dict with: x0, x_t, x_hat, e_sq, e_seg, gt, dice
    """
    x = x_slice.unsqueeze(0).to(device)  # (1, 1, H, W)
    gt = mask_slice.unsqueeze(0).to(device)  # (1, 1, H, W)

    # Forward noise
    t = torch.full((1,), t_star, device=device, dtype=torch.long)
    x_t, _ = model.q_sample(x, t)

    # Denoise
    with autocast(device_type="cuda", enabled=True, dtype=torch.bfloat16):
        x_hat = model.ddim_sample(
            shape=x.shape, device=device, x_t=x_t,
            start_t=t_star, ddim_steps=max(1, t_star // 5)
        )

    # Error map
    e_sq = ((x - x_hat) ** 2).squeeze(0).squeeze(0)  # (H, W)

    # Segmentation via thresholding
    e_np = e_sq.cpu().numpy()
    if threshold_mode == "otsu":
        from skimage.filters import threshold_otsu
        try:
            thr = threshold_otsu(e_np)
        except ValueError:
            thr = e_np.mean()
    else:
        thr = np.percentile(e_np, seg_percentile)

    e_seg = (e_np > thr).astype(np.float32)

    gt_np = gt.squeeze().cpu().numpy()
    dice = compute_dice(
        torch.from_numpy(e_seg), torch.from_numpy((gt_np > 0).astype(np.float32))
    ).item()

    return {
        "x0":    x.squeeze().cpu().numpy(),
        "x_t":   x_t.squeeze().cpu().numpy(),
        "x_hat": x_hat.squeeze().cpu().numpy(),
        "e_sq":  e_np,
        "e_seg": e_seg,
        "gt":    gt_np,
        "dice":  dice,
    }


def select_patients_and_slices(dataset, model, device, args, t_star):
    """
    Select (patient_idx, slice_within_stack_idx) pairs based on args.sample_mode.

    For top_dice/worst_dice: Exhaustively scans ALL slices across ALL patients and
    returns the top-N (patient_idx, slice_idx) pairs ranked by Dice score.

    For fixed/random: Returns list of patient_dataset_idx (slice chosen later).
    """
    n = args.n_samples

    if args.sample_mode == "fixed":
        # Use explicitly provided patient IDs
        ids = args.patient_ids or list(dataset.sample_ids[:n])
        indices = []
        for pid in ids:
            if pid in dataset.sample_ids:
                idx = dataset.sample_ids.index(pid)
                indices.append(idx)
            else:
                print(f"[Warning] Patient {pid} not found, skipping")
        return indices[:n], None  # slice_indices determined later

    if args.sample_mode == "random":
        rng = np.random.RandomState(args.seed)
        indices = rng.choice(len(dataset), size=min(n, len(dataset)), replace=False)
        return list(indices), None  # slice_indices determined later

    if args.sample_mode in ("top_dice", "worst_dice"):
        # Exhaustively scan ALL slices across ALL patients
        print(f"[Sample Selection] Scanning ALL slices of {len(dataset)} patients to rank by Dice...")
        all_dice_entries = []  # list of (patient_idx, slice_idx, dice)

        for p_idx in tqdm(range(len(dataset)), desc="Scanning patients"):
            sample = dataset[p_idx]
            x_stack = sample[0]   # (N_slices, 1, H, W)
            m_stack = sample[1]   # (N_slices, 1, H, W)
            pid = dataset.sample_ids[p_idx]

            n_slices = x_stack.shape[0]
            for s_idx in range(n_slices):
                # Skip slices with zero GT (no tumor)
                gt_area = m_stack[s_idx].sum().item()
                if gt_area < 10:
                    continue

                result = run_inference_single(
                    model, x_stack[s_idx], m_stack[s_idx], device,
                    t_star, args.seg_threshold_mode, args.seg_percentile
                )
                all_dice_entries.append((p_idx, s_idx, result["dice"]))

            if len(all_dice_entries) % 50 == 0 and len(all_dice_entries) > 0:
                print(f"  [{pid}] Scanned {n_slices} slices, {len(all_dice_entries)} candidates so far")

        print(f"[Selection] Total slices with GT: {len(all_dice_entries)}")

        # Sort: top_dice = highest first, worst_dice = lowest first
        reverse = (args.sample_mode == "top_dice")
        all_dice_entries.sort(key=lambda x: x[2], reverse=reverse)

        # Pick top-N, but avoid duplicating the same patient
        # (unless we don't have enough unique patients)
        selected = []
        seen_patients = set()
        for entry in all_dice_entries:
            p_idx, s_idx, dice_val = entry
            pid = dataset.sample_ids[p_idx]
            if pid not in seen_patients:
                selected.append(entry)
                seen_patients.add(pid)
            if len(selected) >= n:
                break

        # If not enough unique patients, allow repeats
        if len(selected) < n:
            for entry in all_dice_entries:
                if entry not in selected:
                    selected.append(entry)
                if len(selected) >= n:
                    break

        patient_indices = [s[0] for s in selected]
        slice_indices = {s[0]: s[1] for s in selected}

        for p_idx, s_idx, dice_val in selected:
            pid = dataset.sample_ids[p_idx]
            print(f"  Patient {pid}, slice {s_idx}: Dice={dice_val:.4f}")

        return patient_indices, slice_indices

    raise ValueError(f"Unknown sample_mode: {args.sample_mode}")


# ─────────────────────────────────────────────────────────────
# 3. Plotting
# ─────────────────────────────────────────────────────────────

COL_HEADERS = [r"$x_0$", r"$x_t$", r"$\hat{x}_0$", r"$E_{sq}$", r"$E_{seg}$", "GT"]


def build_figure(all_results, noise_labels, n_samples, output_path, dpi=300):
    """
    Build the final grid figure with tight spacing within groups
    and visible gaps only between noise type groups.

    all_results: list of lists, shape [n_noise_types][n_samples] of result dicts
    noise_labels: list of str, one per noise type
    """
    n_noise = len(all_results)
    n_cols = 6

    # Figure sizing — tight cells
    cell_size = 1.8
    group_gap = 0.35   # whitespace between noise groups only
    label_pad = 0.6    # space for left labels
    header_pad = 0.4   # space for column headers at top

    fig_width = n_cols * cell_size + label_pad
    fig_height = n_noise * n_samples * cell_size + (n_noise - 1) * group_gap + header_pad

    fig = plt.figure(figsize=(fig_width, fig_height), facecolor='white')

    # Outer GridSpec: one row per noise group + spacer rows between them
    ratios = []
    for i in range(n_noise):
        ratios.append(n_samples)
        if i < n_noise - 1:
            ratios.append(group_gap / cell_size)  # spacer

    outer_gs = gridspec.GridSpec(
        len(ratios), 1,
        figure=fig,
        hspace=0.0,
        height_ratios=ratios,
        left=label_pad / fig_width,
        right=0.995,
        top=1.0 - header_pad / fig_height,
        bottom=0.005,
    )

    # Global error normalization
    all_e_sq = np.concatenate([r["e_sq"].flatten() for group in all_results for r in group])
    e_vmax = np.percentile(all_e_sq, 99)

    for g, (results, label) in enumerate(zip(all_results, noise_labels)):
        gs_idx = g * 2  # skip spacer rows
        inner_gs = gridspec.GridSpecFromSubplotSpec(
            n_samples, n_cols,
            subplot_spec=outer_gs[gs_idx],
            wspace=0.02,
            hspace=0.02,
        )

        for row_i, res in enumerate(results):
            for col_j, key in enumerate(["x0", "x_t", "x_hat", "e_sq", "e_seg", "gt"]):
                ax = fig.add_subplot(inner_gs[row_i, col_j])
                img = res[key]

                if key == "e_sq":
                    ax.imshow(img, cmap='hot', vmin=0, vmax=e_vmax,
                              interpolation='nearest', aspect='equal')
                elif key in ("e_seg", "gt"):
                    ax.imshow(img, cmap='gray', vmin=0, vmax=1,
                              interpolation='nearest', aspect='equal')
                else:
                    ax.imshow(img, cmap='gray', vmin=-1, vmax=1,
                              interpolation='nearest', aspect='equal')

                ax.set_xticks([])
                ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_visible(False)

                # Column headers on first row of first group only
                if g == 0 and row_i == 0:
                    ax.set_title(COL_HEADERS[col_j], fontsize=14, fontweight='bold', pad=4)

        # Noise family label on the left (rotated 90°), close to images
        bbox = outer_gs[gs_idx].get_position(fig)
        mid_y = (bbox.y0 + bbox.y1) / 2
        fig.text(
            label_pad / fig_width * 0.55, mid_y, label,
            fontsize=16, fontweight='bold',
            rotation=90, va='center', ha='center',
            transform=fig.transFigure,
        )

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches='tight', facecolor='white',
                pad_inches=0.02)
    print(f"✅ Figure saved to {output_path}")
    plt.close(fig)


# ─────────────────────────────────────────────────────────────
# 4. Main
# ─────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Grid Inference] Device: {device}")

    # Load noise configs
    if args.noise_configs_json:
        with open(args.noise_configs_json) as f:
            noise_configs = json.load(f)
    else:
        noise_configs = DEFAULT_NOISE_CONFIGS

    # Load dataset (shared across all noise types)
    print("[Data] Loading AnomalousMRIDataset...")
    dataset = AnomalousMRIDataset(
        root_dir=args.pathology_root,
        shape=tuple(args.shape),
        slice_selection="iterateKnown",
    )
    print(f"[Data] {len(dataset)} patients available: {dataset.sample_ids}")

    # For selection, we use the first noise config's model + its t_star
    first_cfg = noise_configs[0]
    first_t_star = first_cfg["t_star"]
    first_ns = build_args_namespace(args, first_cfg)
    first_model = ModelFactory.load_from_checkpoint(first_ns, first_cfg["checkpoint"], device)

    # Select patients (and potentially slices for top_dice/worst_dice)
    patient_indices, precomputed_slices = select_patients_and_slices(
        dataset, first_model, device, args, first_t_star
    )
    print(f"[Selection] Using patients: {[dataset.sample_ids[i] for i in patient_indices]}")

    # For fixed/random modes, pick slices using slice_mode
    if precomputed_slices is None:
        slice_indices = {}
        for p_idx in patient_indices:
            sample = dataset[p_idx]
            x_stack = sample[0]
            m_stack = sample[1]
            s_idx = pick_slice_idx(x_stack, m_stack, first_model, device, first_t_star, args.slice_mode)
            slice_indices[p_idx] = s_idx
            print(f"  Patient {dataset.sample_ids[p_idx]}: slice {s_idx}/{x_stack.shape[0]}")
    else:
        slice_indices = precomputed_slices

    # Clean up first model
    if hasattr(first_model, 'cleanup'):
        first_model.cleanup()
    del first_model
    torch.cuda.empty_cache()

    # Run inference for each noise type (each with its own t_star)
    all_results = []
    noise_labels = []

    for nc in noise_configs:
        label = nc["label"]
        t_star = nc["t_star"]
        noise_labels.append(label)
        print(f"\n{'='*60}")
        print(f"[{label}] Loading checkpoint: {nc['checkpoint']}  (t*={t_star})")
        print(f"{'='*60}")

        ns = build_args_namespace(args, nc)
        model = ModelFactory.load_from_checkpoint(ns, nc["checkpoint"], device)

        group_results = []
        for p_idx in patient_indices:
            sample = dataset[p_idx]
            x_stack = sample[0]     # (N_slices, 1, H, W)
            m_stack = sample[1]     # (N_slices, 1, H, W)
            s_idx = slice_indices[p_idx]
            pid = dataset.sample_ids[p_idx]

            result = run_inference_single(
                model, x_stack[s_idx], m_stack[s_idx], device,
                t_star, args.seg_threshold_mode, args.seg_percentile
            )
            result["patient_id"] = pid
            result["slice_idx"] = s_idx
            result["t_star"] = t_star
            group_results.append(result)
            print(f"  Patient {pid}, slice {s_idx}: Dice={result['dice']:.4f}")

        all_results.append(group_results)

        if hasattr(model, 'cleanup'):
            model.cleanup()
        del model
        torch.cuda.empty_cache()

    # Build figure
    print("\n[Plot] Building figure...")
    build_figure(all_results, noise_labels, args.n_samples, args.output_path, args.dpi)

    # Save metadata
    meta_path = args.output_path.replace(".png", "_meta.json")
    meta = {
        "sample_mode": args.sample_mode,
        "slice_mode": args.slice_mode,
        "patients": [
            {
                "id": dataset.sample_ids[p_idx],
                "slice_idx": slice_indices[p_idx],
            }
            for p_idx in patient_indices
        ],
        "noise_types": [
            {"label": nc["label"], "t_star": nc["t_star"]}
            for nc in noise_configs
        ],
        "results": {
            nc["label"]: [
                {"patient": r["patient_id"], "dice": r["dice"], "t_star": r["t_star"]}
                for r in group
            ]
            for nc, group in zip(noise_configs, all_results)
        }
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[Meta] Saved to {meta_path}")


if __name__ == "__main__":
    main()
