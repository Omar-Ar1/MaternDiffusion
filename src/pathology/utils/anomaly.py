import os
from collections import defaultdict
import torch
from torch.nn.functional import conv3d
import numpy as np
import math
import matplotlib.pyplot as plt
from monai.losses import SSIMLoss
from sklearn.metrics import (
    roc_auc_score, roc_curve, precision_recall_curve, 
    average_precision_score, confusion_matrix, f1_score
)
from torch.amp import autocast
import torch.nn.functional as F
from tqdm import tqdm

import numpy as np
from skimage.filters import threshold_otsu
from ..utils.common import is_main_process, ensure_dir
from ..utils.data_utils import parse_batch


def compute_dice(pred, target, eps=1e-6):
    """Voxel-level Dice coefficient."""
    intersection = (pred * target).sum().item()
    union = (pred.sum() + target.sum()).item()
    return (2. * intersection + eps) / (union + eps)

def compute_voxel_metrics(pred_mask, gt_mask, eps=1e-6):
    """
    Computes Dice, IoU, Precision, Recall, AUROC, and AUPRC at voxel level.
    pred_mask: anomaly map (continuous)
    gt_mask: ground truth binary mask
    """

    # Convert to numpy
    pred_np = pred_mask
    gt_np = (gt_mask > 0.5).astype(int)

    # -----------------------------
    # 1. Otsu thresholding for Dice/IoU
    # -----------------------------
    tau = 0.5 #threshold_otsu(pred_np)
    pred_bin = (pred_np > tau).astype(int)

    tp = np.logical_and(pred_bin == 1, gt_np == 1).sum()
    fp = np.logical_and(pred_bin == 1, gt_np == 0).sum()
    fn = np.logical_and(pred_bin == 0, gt_np == 1).sum()
    tn = np.logical_and(pred_bin == 0, gt_np == 0).sum()

    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    dice = (2 * tp) / (2 * tp + fp + fn + eps)
    iou = tp / (tp + fp + fn + eps)

    # -----------------------------
    # 2. AUROC + AUPRC (continuous)
    # -----------------------------
    pred_flat = pred_np.flatten()
    gt_flat = gt_np.flatten()

    # AUROC
    try:
        auroc = roc_auc_score(gt_flat, pred_flat)
    except ValueError:
        auroc = float("nan")  # happens if only one class present

    # AUPRC (Average Precision)
    try:
        auprc = average_precision_score(gt_flat, pred_flat)
    except ValueError:
        auprc = float("nan")

    return {
        'dice': float(dice),
        'iou': float(iou),
        'precision': float(precision),
        'recall': float(recall),
        'auroc': float(auroc),
        'auprc': float(auprc),
        'otsu_threshold': float(tau)
    }





# =============================================================
# 1. Reconstruction Error Logic
# =============================================================

class ReconstructionErrorAnalyzer:
    """Computes and aggregates reconstruction error maps."""
    def __init__(self, method='combined', ssim_weight=0.3, percentile_agg=95, spatial_dims=3):
        self.method = method
        self.ssim_weight = ssim_weight
        self.percentile_agg = percentile_agg
        self.spatial_dims = spatial_dims
        self.ssim_module = SSIMLoss(spatial_dims=spatial_dims, data_range=2.0, win_size=5)
        self.enable_smoothing = True           # default ON
        self.smoothing_sigma = 1.0              # in voxels
        self.smoothing_kernel_size = 5          # odd number

    def compute_error_map(self, original, reconstruction, mask=None):
        if mask is not None:
            original = original * mask
            reconstruction = reconstruction * mask

        # 1. Compute raw error map
        if self.method == 'mae':
            error_map = torch.abs(original - reconstruction)
        elif self.method == 'mse':
            error_map = (original - reconstruction) ** 2
        elif self.method == 'ssim':
            error_map = self._compute_local_ssim(original, reconstruction)
        elif self.method == 'combined':
            mae = torch.abs(original - reconstruction)
            ssim_loss = self._compute_local_ssim(original, reconstruction)
            error_map = mae + self.ssim_weight * ssim_loss
        else:
            raise ValueError(f"Unknown method: {self.method}")

        # 2. Optional Gaussian smoothing (local averaging)
        if self.enable_smoothing:
            if self.spatial_dims == 3:
                kernel = self._gaussian_kernel_3d(
                    sigma=self.smoothing_sigma,
                    kernel_size=self.smoothing_kernel_size,
                    device=error_map.device
                )
                # expected shape: (B, 1, D, H, W)
                if error_map.dim() == 3:
                    error_map = error_map.unsqueeze(0).unsqueeze(0)
                elif error_map.dim() == 4:
                    error_map = error_map.unsqueeze(1)
                error_map = F.conv3d(error_map, kernel, padding=self.smoothing_kernel_size//2)
            else: # 2D Case
                kernel = self._gaussian_kernel_2d(
                    sigma=self.smoothing_sigma,
                    kernel_size=self.smoothing_kernel_size,
                    device=error_map.device
                )
                # expected shape: (B, 1, H, W)
                if error_map.dim() == 2:
                    error_map = error_map.unsqueeze(0).unsqueeze(0)
                elif error_map.dim() == 3:
                    error_map = error_map.unsqueeze(1)
                error_map = F.conv2d(error_map, kernel, padding=self.smoothing_kernel_size//2)

        return error_map

    def _compute_local_ssim(self, x, y):
        return self.ssim_module(x, y)

    def aggregate_score(self, error_map, mask=None, method="mean"):
        """Aggregates voxel-wise errors into a scalar score per volume."""
        bsz = error_map.shape[0]
        scores = []
        for i in range(bsz):
            err = error_map[i] * (error_map[i] > 0.3).float()
            if mask is not None:
                valid_err = err[mask[i] > 0.5]
                if valid_err.numel() == 0:
                    scores.append(0.0)
                    continue
                err_flat = valid_err
            else:
                err_flat = err.flatten()

            if method == "mean":
                score = err_flat.mean()
            elif method == "max":
                score = err_flat.max()
            elif method == "percentile":
                score = torch.quantile(err_flat, self.percentile_agg / 100.0)
            else:
                raise ValueError(f"Unknown aggregation method: {method}")
            
            scores.append(score.item())
        return torch.tensor(scores, device=error_map.device)
    
    def _gaussian_kernel_3d(self, sigma, kernel_size, device):
        """
        Returns a 3D Gaussian convolution kernel of shape (1,1,K,K,K)
        """
        # Ensure odd kernel size
        assert kernel_size % 2 == 1
        
        k = kernel_size // 2
        x = torch.arange(-k, k+1, device=device)
        y = torch.arange(-k, k+1, device=device)
        z = torch.arange(-k, k+1, device=device)
        xx, yy, zz = torch.meshgrid(x, y, z, indexing="ij")
        
        kernel = torch.exp(-(xx**2 + yy**2 + zz**2) / (2*sigma**2))
        kernel = kernel / kernel.sum()
        return kernel[None, None, :, :, :]  # shape (1,1,K,K,K)

    def _gaussian_kernel_2d(self, sigma, kernel_size, device):
        """
        Returns a 2D Gaussian convolution kernel of shape (1,1,K,K)
        """
        # Ensure odd kernel size
        assert kernel_size % 2 == 1
        
        k = kernel_size // 2
        x = torch.arange(-k, k+1, device=device)
        y = torch.arange(-k, k+1, device=device)
        xx, yy = torch.meshgrid(x, y, indexing="ij")
        
        kernel = torch.exp(-(xx**2 + yy**2) / (2*sigma**2))
        kernel = kernel / kernel.sum()
        return kernel[None, None, :, :]  # shape (1,1,K,K)

# =============================================================
# 2. Threshold Calibration
# =============================================================

class ThresholdCalibrator:
    """Calibrates decision threshold using Healthy Validation data."""
    def __init__(self, mode='fpr', target_fpr=0.05):
        self.mode = mode
        self.target_fpr = target_fpr
        self.threshold = None

    def calibrate(self, scores, labels=None):
        scores_np = np.array(scores)
        
        if self.mode == 'fpr':
            # Threshold at (1 - target_fpr) quantile of healthy scores
            self.threshold = float(np.quantile(scores_np, 1.0 - self.target_fpr))
            
        elif self.mode in ['youden', 'f1']:
            if labels is None:
                raise ValueError(f"Labels required for {self.mode} calibration")
            fpr, tpr, thresholds = roc_curve(labels, scores_np)
            
            if self.mode == 'youden':
                idx = np.argmax(tpr - fpr)
            else: # f1
                f1_scores = [f1_score(labels, scores_np >= t) for t in thresholds]
                idx = np.argmax(f1_scores)
            self.threshold = float(thresholds[idx])
            
        return self.threshold

# =============================================================
# 3. Uncertainty Estimation
# =============================================================

class UncertaintyEstimator:
    """Estimates epistemic uncertainty via Monte Carlo sampling."""
    def __init__(self, n_samples=10):
        self.n_samples = n_samples
    
    def estimate(self, model, volume, tooth_id, device, t_star=None):
        model.eval()
        recons = []
        
        with torch.no_grad():
            for _ in range(self.n_samples):
                # Handle VAE (stochastic latent) vs Diffusion (stochastic noise)
                if hasattr(model, 'q_sample'): # Diffusion
                    # For diffusion, we re-sample the noise added at t*
                    t = torch.full((volume.size(0),), t_star, device=device, dtype=torch.long)
                    x_t, _ = model.q_sample(volume, t) # New noise every time
                    with autocast(device_type="cuda", enabled=True, dtype=torch.bfloat16):
                        x_hat = model.ddim_sample(volume.shape, device, x_t=x_t, tooth_id=tooth_id, start_t=t_star, ddim_steps=max(1, t_star//5))
                else: # VAE
                    # VAE forward pass samples z ~ N(mu, sigma)
                    x_hat, _, _ = model(volume, tooth_id)
                
                recons.append(x_hat)
        
        recons = torch.stack(recons, dim=0) # (N, B, C, D, H, W)
        uncertainty_map = recons.std(dim=0)
        mean_recon = recons.mean(dim=0)
        
        return uncertainty_map, mean_recon

# =============================================================
# 4. Evaluation Logic & Metrics
# =============================================================

def bootstrap_roc_curve(scores, labels, n_bootstraps=1000, seed=42):
    rng = np.random.RandomState(seed)
    fpr_grid = np.linspace(0, 1, 100)
    tpr_bootstraps = []

    for _ in range(n_bootstraps):
        indices = rng.choice(len(scores), len(scores), replace=True)
        if len(np.unique(labels[indices])) < 2:
            continue  # skip if only one class present
        fpr, tpr, _ = roc_curve(labels[indices], scores[indices])
        tpr_interp = np.interp(fpr_grid, fpr, tpr)
        tpr_bootstraps.append(tpr_interp)

    tpr_bootstraps = np.array(tpr_bootstraps)
    mean_tpr = tpr_bootstraps.mean(axis=0)
    std_tpr = tpr_bootstraps.std(axis=0)

    return fpr_grid, mean_tpr, std_tpr

def bootstrap_pr_curve(scores, labels, n_bootstraps=1000, seed=42):
    rng = np.random.RandomState(seed)
    recall_grid = np.linspace(0, 1, 100)
    precision_bootstraps = []

    for _ in range(n_bootstraps):
        indices = rng.choice(len(scores), len(scores), replace=True)
        if len(np.unique(labels[indices])) < 2:
            continue  # skip if only one class present
        precision, recall, _ = precision_recall_curve(labels[indices], scores[indices])
        precision_interp = np.interp(recall_grid, recall[::-1], precision[::-1])  # reverse for monotonicity
        precision_bootstraps.append(precision_interp)

    precision_bootstraps = np.array(precision_bootstraps)
    mean_precision = precision_bootstraps.mean(axis=0)
    std_precision = precision_bootstraps.std(axis=0)

    return recall_grid, mean_precision, std_precision

class PathologyDetectionEvaluator:
    """Comprehensive evaluation for pathology detection."""
    
    def __init__(self, save_dir=None):
        self.save_dir = save_dir
        self.results = {}
        self.voxel_results = [] # Stores per-sample voxel metrics
        
    def evaluate(self, anomaly_scores, labels, threshold=None, voxel_metrics=None):
        """
        Comprehensive evaluation of pathology detection.
        
        Args:
            anomaly_scores: (N,) array of anomaly scores
            labels: (N,) array of binary labels (0=healthy, 1=pathological)
            threshold: Optional fixed threshold
            save_curves: Whether to save ROC/PR curves
            
        Returns:
            metrics: Dictionary of evaluation metrics
        """
        scores_np = np.array(anomaly_scores)
        labels_np = np.array(labels)
        
        # ROC curve and AUROC
        fpr, tpr, thresholds_roc = roc_curve(labels_np, scores_np)
        auroc = roc_auc_score(labels_np, scores_np)
        
        # Precision-Recall curve and AUPRC
        precision, recall, thresholds_pr = precision_recall_curve(labels_np, scores_np)
        auprc = average_precision_score(labels_np, scores_np)
        
        # Find optimal threshold (Youden's J statistic)
        j_scores = tpr - fpr
        optimal_idx = np.argmax(j_scores)
        optimal_threshold = thresholds_roc[optimal_idx]
        optimal_tpr = tpr[optimal_idx]
        optimal_fpr = fpr[optimal_idx]
        
        # Use provided threshold or optimal
        if threshold is None:
            threshold = optimal_threshold
        
        # Compute confusion matrix at threshold
        predictions = (scores_np >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(labels_np, predictions).ravel()
        
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        ppv = tp / (tp + fp) if (tp + fp) > 0 else 0  # Positive Predictive Value
        npv = tn / (tn + fn) if (tn + fn) > 0 else 0  # Negative Predictive Value
        f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0
        
        fpr_grid, mean_tpr, std_tpr = bootstrap_roc_curve(scores_np, labels_np)
        recall_grid, mean_precision, std_precision = bootstrap_pr_curve(scores_np, labels_np)

        metrics = {
            'auroc': float(auroc),
            'auprc': float(auprc),
            'labels': labels_np.tolist(),
            'scores': scores_np.tolist(),
            'optimal_threshold': float(optimal_threshold),
            'threshold_used': float(threshold),
            'sensitivity': float(sensitivity),
            'specificity': float(specificity),
            'ppv': float(ppv),
            'npv': float(npv),
            'f1_score': float(f1),
            'tp': int(tp), 'fp': int(fp), 'tn': int(tn), 'fn': int(fn),
            'optimal_tpr': float(optimal_tpr),
            'optimal_fpr': float(optimal_fpr),
        }
        
        # Add aggregated voxel metrics if available
        if voxel_metrics:
            metrics['voxel_metrics'] = {
                'mean_dice': float(np.mean([m['dice'] for m in voxel_metrics])),
                'mean_iou': float(np.mean([m['iou'] for m in voxel_metrics])),
                'mean_precision': float(np.mean([m['precision'] for m in voxel_metrics])),
                'mean_recall': float(np.mean([m['recall'] for m in voxel_metrics])),
                'mean_auroc': float(np.mean([m['auroc'] for m in voxel_metrics])),
                'mean_auprc': float(np.mean([m['auprc'] for m in voxel_metrics])),
                'count': len(voxel_metrics)
            }
        
        # Save curves
        if self.save_dir:
            self._plot_roc_curve(fpr_grid, mean_tpr, auroc, optimal_fpr, optimal_tpr, std_tpr)
            self._plot_pr_curve(recall_grid, mean_precision, auprc, std_precision)
            self._plot_score_distributions(scores_np, labels_np, threshold)
        
        self.results = metrics
        return metrics
    
    def _plot_roc_curve(self, fpr, tpr, auroc, opt_fpr, opt_tpr, std_tpr):
        """Plot and save ROC curve."""
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, 'b-', linewidth=2, label=f'ROC (AUC={auroc:.3f})')
        plt.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random')
        plt.plot(opt_fpr, opt_tpr, 'ro', markersize=10, label=f'Optimal (TPR={opt_tpr:.3f}, FPR={opt_fpr:.3f})')
        plt.fill_between(fpr, tpr - std_tpr, tpr + std_tpr, color='blue', alpha=0.2, label='±1 std')
        plt.xlabel('False Positive Rate', fontsize=12)
        plt.ylabel('True Positive Rate', fontsize=12)
        plt.title('ROC Curve - Pathology Detection', fontsize=14)
        plt.legend(fontsize=10)
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, 'roc_curve.png'), dpi=150)
        plt.close()
    
    def _plot_pr_curve(self, recall, precision, auprc, std_precision):
        """Plot and save Precision-Recall curve."""
        plt.figure(figsize=(8, 6))
        plt.plot(recall, precision, 'b-', linewidth=2, label=f'PR (AUC={auprc:.3f})')
        plt.fill_between(recall, precision - std_precision, precision + std_precision, color='blue', alpha=0.2, label='±1 std')
        plt.xlabel('Recall', fontsize=12)
        plt.ylabel('Precision', fontsize=12)
        plt.title('Precision-Recall Curve', fontsize=14)
        plt.legend(fontsize=10)
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, 'pr_curve.png'), dpi=150)
        plt.close()
    
    def _plot_score_distributions(self, scores, labels, threshold):
        """Plot distribution of anomaly scores for healthy vs pathological."""

        
        healthy_scores = scores[labels == 0]
        pathological_scores = scores[labels == 1]
        
        plt.figure(figsize=(10, 6))
        plt.hist(healthy_scores, bins=50, alpha=0.6, label='Healthy', color='green', density=True)
        plt.hist(pathological_scores, bins=50, alpha=0.6, label='Pathological', color='red', density=True)
        plt.axvline(threshold, color='black', linestyle='--', linewidth=2, label=f'Threshold={threshold:.4f}')
        plt.xlabel('Anomaly Score', fontsize=12)
        plt.ylabel('Density', fontsize=12)
        plt.title('Anomaly Score Distributions', fontsize=14)
        plt.legend(fontsize=10)
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, 'score_distributions.png'), dpi=150)
        plt.close()

    def evaluate_per_pathology(self, scores, labels, pathology_names):
        """Breakdown performance by pathology type."""
        # Extract unique pathologies
        unique_paths = set()
        for p_list in pathology_names:
            if isinstance(p_list, list): unique_paths.update(p_list)
            elif isinstance(p_list, str): unique_paths.add(p_list)
            
        results = {}
        # Filter only pathological samples for breakdown
        path_indices = np.where(labels == 1)[0]
        healthy_indices = np.where(labels == 0)[0]
        healthy_scores = scores[healthy_indices]
        
        for p_name in unique_paths:
            # Find indices having this pathology
            p_idxs = [i for i in path_indices if p_name in pathology_names[i]]
            if len(p_idxs) < 5: continue # Skip rare ones
            
            p_scores = scores[p_idxs]
            
            # Compare specific pathology vs All Healthy
            curr_scores = np.concatenate([p_scores, healthy_scores])
            curr_labels = np.concatenate([np.ones(len(p_scores)), np.zeros(len(healthy_scores))])
            
            try:
                results[p_name] = {
                    'auroc': roc_auc_score(curr_labels, curr_scores),
                    'count': len(p_idxs)
                }
            except: pass
            
        return results

# =============================================================
# Core Pipelines
# =============================================================

@torch.no_grad()
def compute_anomaly_score(model, x, t_star=None, tooth_id=None, mask=None, 
                         metric='combined', return_map=False, vmax=0.0):
    """
    Unified anomaly scoring for VAE and Diffusion.
    """
    device = x.device
    score_field = None
    
    # 1. Reconstruct
    if hasattr(model, 'q_sample'): # Diffusion
        if t_star is None: raise ValueError("t_star required for diffusion")
        
        bsz = x.size(0)
        t = torch.full((bsz,), t_star, device=device, dtype=torch.long)
        
        # Noise
        x_t, _ = model.q_sample(x, t)
        
        # Denoise (Reconstruct)
        with autocast(device_type="cuda", enabled=True, dtype=torch.bfloat16):
            x_hat, score_field = model.ddim_sample(
                shape=x.shape, device=device, x_t=x_t, tooth_id=tooth_id,
                start_t=t_star, ddim_steps=max(1, t_star // 5),
                score_field=True
            )
    else: # VAE
        x_hat, _, _ = model(x, tooth_id)

    # 2. Compute Error Map
    spatial_dims = x.ndim - 2 # 3 for 3D, 2 for 2D
    analyzer = ReconstructionErrorAnalyzer(method=metric, spatial_dims=spatial_dims)
    error_map = analyzer.compute_error_map(x, x_hat, mask)
    vmax = max(vmax, torch.quantile(error_map.flatten(), 0.99).item())
    
    # 3. Aggregate Score
    score = analyzer.aggregate_score(error_map, mask)
    
    if return_map:
        return score, score_field, error_map, x_hat
    return score, vmax

@torch.no_grad()
def find_optimal_t_star(model, healthy_loader, pathology_loader, device, config,
                       t_range=None, n_samples=100):
    """Optimizes t* for Diffusion models using Cohen's d."""
    if not hasattr(model, 'q_sample'):
        print("Model is not diffusion. Skipping t* search.")
        return None, 0.0

    if t_range is None: t_range = [50, 150, 250, 350, 450, 550]
    
    best_t = None
    best_sep = -float('inf')
    
    print("Searching for optimal t*...")
    for t in t_range:
        # Get scores for healthy subset
        h_scores, _ = _collect_scores(model, healthy_loader, device, config, t, limit=n_samples)
        # Get scores for pathology subset
        p_scores, _ = _collect_scores(model, pathology_loader, device, config, t, limit=n_samples)
        
        if len(h_scores) == 0 or len(p_scores) == 0: continue

        # Compute Separation (Cohen's d)
        h_mean, h_std = np.mean(h_scores), np.std(h_scores)
        p_mean, p_std = np.mean(p_scores), np.std(p_scores)
        pooled_std = np.sqrt((h_std**2 + p_std**2) / 2) + 1e-8
        d = (p_mean - h_mean) / pooled_std
        
        if is_main_process():
            print(f"t={t}: d={d:.3f} (H_mu={h_mean:.3f}, P_mu={p_mean:.3f})")
            
        if d > best_sep:
            best_sep = d
            best_t = t
            
    return best_t, best_sep

def _collect_scores(model, loader, device, config, t_star=None, limit=None, 
                    anomaly_vmax=0.0, return_voxel_metrics=False, threshold=None):
    scores = []
    patient_ids = []
    count = 0

    voxel_metrics_list = []
    
    for batch in loader:
        if limit and count >= limit:
            break

        x, mask, tid, info, pid = parse_batch(batch, device)
        
        # Determine if we should compute voxel metrics for this batch
        # We need return_voxel_metrics=True AND a mask that isn't just a full-volume 1s/0s (heuristic)
        # For Tooth, mask is ROI. For MRI, mask is GT.
        is_pathological_gt = return_voxel_metrics and (mask is not None) and (mask.max() > 0)
        
        if is_pathological_gt:
            # Need the map for voxel metrics
            batch_scores, _, err_maps, _ = compute_anomaly_score(
                model, x, t_star=t_star, tooth_id=tid,
                mask=mask if getattr(config, 'use_mask_for_scoring', True) and config.dataset=="tooth" else None,
                metric=getattr(config, 'anomaly_metric', 'combined'),
                return_map=True,
                vmax=anomaly_vmax
            )
            
            # Compute Voxel Metrics
            # For MRI, use hard-coded 0.5. For others, use calibrated threshold.
            if not threshold:
                v_thresh = threshold if threshold is not None else batch_scores.mean().item()
            
            for i in range(len(x)):
                m_gt = mask[i].cpu().numpy()
                
                v_metrics = compute_voxel_metrics(err_maps[i, 0].cpu().numpy(), m_gt)
                voxel_metrics_list.append(v_metrics)
                
            # Update vmax for scaling
            anomaly_vmax = max(anomaly_vmax, torch.quantile(err_maps.flatten(), 0.99).item())
        else:
            batch_scores, anomaly_vmax = compute_anomaly_score(
                model, x, t_star=t_star, tooth_id=tid,
                mask=mask if getattr(config, 'use_mask_for_scoring', True) and config.dataset=="tooth" else None,
                metric=getattr(config, 'anomaly_metric', 'combined'),
                vmax=anomaly_vmax
            )

        batch_scores = batch_scores.cpu().tolist()
        scores.extend(batch_scores)
        
        # Track patient IDs for each score in this batch
        batch_pid = pid if pid else f"unknown_{count}"
        patient_ids.extend([batch_pid] * len(batch_scores))
        
        count += len(x)

    if return_voxel_metrics:
        return scores, anomaly_vmax, voxel_metrics_list, patient_ids
    return scores, anomaly_vmax, patient_ids


@torch.no_grad()
def evaluate_anomaly_detection(model, healthy_val_loader, healthy_loader, pathology_loader, device, config, 
                               t_star=None, epoch=None, uncertainty_estimator=None):
    """
    Full evaluation pipeline.
    1. Collect scores on Healthy (for calibration) and Pathology (for testing).
    2. Calibrate threshold.
    3. Compute metrics.
    4. Patient-wise aggregation.
    5. Visualize samples (with optional Uncertainty).
    """
    # 1. Collect Calibration Scores
    limit = getattr(config, 'eval_samples', None)

    h_val_scores, _, _ = _collect_scores(model, healthy_val_loader, device, config, t_star, limit)
    
    # 2. Calibrate Threshold (using Healthy scores)
    calibrator = ThresholdCalibrator(target_fpr=getattr(config, 'target_fpr', 0.05))
    threshold = calibrator.calibrate(h_val_scores)
    
    # 3. Collect Test Scores (with Voxel Metrics for Pathology)
    h_scores, anomaly_vmax, h_patient_ids = _collect_scores(model, healthy_loader, device, config, t_star, limit)
    p_scores, anomaly_vmax, p_voxel_metrics, p_patient_ids = _collect_scores(
        model, pathology_loader, device, config, t_star, limit, 
        anomaly_vmax, return_voxel_metrics=True, threshold=threshold
    )
    
    all_scores = p_scores + h_scores
    all_labels = [1]*len(p_scores) + [0]*len(h_scores)
    all_patient_ids = p_patient_ids + h_patient_ids
    
    # 4. Calculate Metrics
    save_dir = getattr(config, 'output_dir', 'plots')
    if epoch is not None: save_dir = os.path.join(save_dir, f"epoch_{epoch}")
    ensure_dir(save_dir)
    
    evaluator = PathologyDetectionEvaluator(save_dir if is_main_process() else None)
    metrics = evaluator.evaluate(all_scores, all_labels, threshold, voxel_metrics=p_voxel_metrics)
    
    # --- Patient-Wise Aggregation ---
    patient_wise = _compute_patient_wise_metrics(
        all_scores, all_labels, all_patient_ids,
        p_scores, p_patient_ids, p_voxel_metrics
    )
    metrics['patient_wise'] = patient_wise
    
    # Get Pathology Names for breakdown
    p_names = []
    score_offset = 0
    for batch in pathology_loader:
        if score_offset >= len(p_scores): break
        _, _, _, info, pid = parse_batch(batch, device)
        # Number of scores this batch produced = number of slices in the volume
        n_slices = batch[0].size(0)
        n_scores_in_batch = min(n_slices, len(p_scores) - score_offset)
        
        if info:
            if isinstance(info, str):
                # MRI: single string per patient, replicate for each slice
                p_names.extend([info] * n_scores_in_batch)
            elif isinstance(info, (list, tuple)):
                p_names.extend(list(info)[:n_scores_in_batch])
            else:
                p_names.extend([str(info)] * n_scores_in_batch)
        else:
            p_names.extend(["Unknown"] * n_scores_in_batch)
        score_offset += n_scores_in_batch
    
    path_breakdown = evaluator.evaluate_per_pathology(np.array(all_scores), np.array(all_labels), 
                                                       p_names)
    
    # 5. Visualize (Main Process Only)
    if is_main_process():
        _save_visuals(model, pathology_loader, device, config, t_star, save_dir, 
                      threshold, uncertainty_estimator, "pathology", vmax=anomaly_vmax, plot_scores=True)
        _save_visuals(model, healthy_loader, device, config, t_star, save_dir, 
                      threshold, uncertainty_estimator, "healthy", vmax=anomaly_vmax, plot_scores=True)

    return {'metrics': metrics, 'pathology_breakdown': path_breakdown}


def _compute_patient_wise_metrics(all_scores, all_labels, all_patient_ids,
                                   p_scores, p_patient_ids, p_voxel_metrics):
    """
    Computes patient-level aggregated metrics.
    
    For each patient, computes the mean anomaly score across all their slices.
    Then computes AUROC at the patient level and reports per-patient stats.
    """
    # --- 1. Group all scores by patient ---
    patient_scores = defaultdict(list)
    patient_labels = {}
    for score, label, pid in zip(all_scores, all_labels, all_patient_ids):
        patient_scores[pid].append(score)
        patient_labels[pid] = label  # constant per patient
    
    # Per-patient mean score
    per_patient = {}
    patient_mean_scores = []
    patient_mean_labels = []
    for pid, scores in patient_scores.items():
        scores_arr = np.array(scores)
        per_patient[pid] = {
            'mean_score': float(scores_arr.mean()),
            'std_score': float(scores_arr.std()),
            'n_slices': len(scores),
            'label': int(patient_labels[pid])
        }
        patient_mean_scores.append(scores_arr.mean())
        patient_mean_labels.append(patient_labels[pid])
    
    patient_mean_scores = np.array(patient_mean_scores)
    patient_mean_labels = np.array(patient_mean_labels)
    
    # Patient-level AUROC
    try:
        patient_auroc = float(roc_auc_score(patient_mean_labels, patient_mean_scores))
    except ValueError:
        patient_auroc = float('nan')
    
    result = {
        'anomaly_score': {
            'mean': float(patient_mean_scores.mean()),
            'std': float(patient_mean_scores.std()),
            'variance': float(patient_mean_scores.var()),
            'n_patients': len(per_patient),
        },
        'patient_auroc': patient_auroc,
        'per_patient': per_patient,
    }
    
    # --- 2. Group pathological voxel metrics by patient ---
    if p_voxel_metrics and p_patient_ids:
        metric_keys = ['dice', 'iou', 'precision', 'recall', 'auroc', 'auprc']
        patient_voxel = defaultdict(lambda: defaultdict(list))
        
        for vm, pid in zip(p_voxel_metrics, p_patient_ids):
            for k in metric_keys:
                patient_voxel[pid][k].append(vm[k])
        
        # Aggregate: per-patient means and cross-patient stats
        voxel_patient_wise = {}
        for k in metric_keys:
            patient_means_k = [np.mean(patient_voxel[pid][k]) for pid in patient_voxel]
            patient_means_k = np.array(patient_means_k)
            
            voxel_patient_wise[k] = {
                'mean': float(np.nanmean(patient_means_k)),
                'std': float(np.nanstd(patient_means_k)),
                'variance': float(np.nanvar(patient_means_k)),
                'per_patient': {
                    pid: {
                        'mean': float(np.nanmean(patient_voxel[pid][k])),
                        'std': float(np.nanstd(patient_voxel[pid][k])),
                        'n_slices': len(patient_voxel[pid][k])
                    }
                    for pid in patient_voxel
                }
            }
        
        result['voxel_metrics'] = voxel_patient_wise
    
    return result


def _save_visuals(model, loader, device, config, t_star, save_dir, threshold, unc_estimator, label, vmax, plot_scores=False):
    """Helper to save visualizations with optional uncertainty, masked to ROI and max-error slice."""
    try:
        count = 0

        for batch in loader:
            x, mask, tid, info, _ = parse_batch(batch, device)
            try:
                res = compute_anomaly_score(
                    model=model, 
                    x=x, 
                    t_star=t_star, 
                    tooth_id=tid,
                    mask=mask if getattr(config, 'use_mask_for_scoring', True) else None,
                    metric=getattr(config, 'anomaly_metric', 'combined'),
                    return_map=True
                )
                if len(res) == 4:
                    pathology_scores, score_fields, err_maps, x_recons = res
                else:
                    raise ValueError(f"compute_anomaly_score returned {len(res)} values instead of 4 even with return_map=True. Result: {res}")
            except Exception as e:
                print(f"[Error] Visual save failed at compute_anomaly_score: {e}")
                continue
            #if count >= 20:
            #    break
            
            for i in range(len(x)):
                score = pathology_scores[i]
                err_map = err_maps[i: i+1]
                x_recon = x_recons[i: i+1]
                
                # Diffusion specific: collect score fields along trajectory
                sf_list = []
                if score_fields is not None:
                    sf_list = [score_fields[timestep][i] for timestep in range(len(score_fields))]
                
                pred = "pathology" if score >= threshold else "healthy"
                if pred != label:
                    continue
                
                if pred == 'healthy':
                    continue

                # Removed tooth-specific filter to allow MRI/FakeData
                count += 1
                #if count >= 20:
                #    break
                # Compute Uncertainty if estimator provided
                unc_map = None
                if unc_estimator:
                    tooth = None if not tid else tid[i: i+1]
                    unc_map, _ = unc_estimator.estimate(model, x[i:i+1], tooth, device, t_star)

                # --- Masked maps ---
                mask_i = mask[i].squeeze(0) if config.dataset == 'tooth' and mask is not None else 1.0
                err_map_masked = err_map[0,0] * mask_i
                unc_map_masked = unc_map[0,0] * mask_i if unc_map is not None else None

                # --- Handle 2D vs 3D Visualization ---
                is_3d = (x.ndim == 5)
                cols = 4 if unc_map is not None else 3
                
                # MRI Special handling: Add Binary Pred and GT columns
                ds_name = str(getattr(config, 'dataset', '')).lower()
                mri_special = ('mri' in ds_name and label == 'pathology')
                if mri_special:
                    cols += 2
                    if count <= 1 and is_main_process():
                        print(f"[Debug] MRI Pathology plot: adding segmentation columns.")
                
                if is_3d:
                    mid_axial    = x.shape[2] // 2
                    mid_sagittal = x.shape[3] // 2
                    mid_coronal  = x.shape[4] // 2
                    
                    # Find max-error slice (axial)
                    axial_errors = err_map_masked.mean(dim=(1,2))
                    max_axial_idx = torch.argmax(axial_errors).item()
                    
                    rows = 4  # axial, sagittal, coronal, max-error axial
                    fig, axs = plt.subplots(rows, cols, figsize=(4*cols, 4*rows))
                else: # 2D Case
                    rows = 1
                    fig, axs = plt.subplots(rows, cols, figsize=(4*cols, 4))
                    # Ensure axs is 2D array [row, col] for consistent indexing
                    axs = axs[None, :] 

                def plot_row(ax_row, slice_in, slice_recon, slice_err, slice_unc=None, title_prefix="", 
                             bin_pred=None, gt_mask=None):
                    ax_row[0].imshow(slice_in.cpu(), cmap='gray')
                    ax_row[0].set_title(f"{title_prefix} Input"); ax_row[0].axis('off')

                    ax_row[1].imshow(slice_recon.cpu(), cmap='gray')
                    ax_row[1].set_title(f"{title_prefix} Recon"); ax_row[1].axis('off')

                    im_err = ax_row[2].imshow(slice_err.cpu(), cmap='hot',
                                              vmin=0.0, vmax=vmax)
                    ax_row[2].set_title(f"{title_prefix} Error (S={score.item():.2f})"); ax_row[2].axis('off')
                    fig.colorbar(im_err, ax=ax_row[2], fraction=0.046, pad=0.04)

                    idx = 3
                    if slice_unc is not None:
                        im_unc = ax_row[idx].imshow(slice_unc.cpu(), cmap='viridis')
                        ax_row[idx].set_title(f"{title_prefix} Uncertainty"); ax_row[idx].axis('off')
                        fig.colorbar(im_unc, ax=ax_row[idx], fraction=0.046, pad=0.04)
                        idx += 1
                    
                    if bin_pred is not None:
                        ax_row[idx].imshow(bin_pred.cpu(), cmap='gray')
                        ax_row[idx].set_title(f"{title_prefix} Binary Pred"); ax_row[idx].axis('off')
                        idx += 1
                        
                    if gt_mask is not None:
                        ax_row[idx].imshow(gt_mask.cpu(), cmap='gray')
                        ax_row[idx].set_title(f"{title_prefix} GT Mask"); ax_row[idx].axis('off')
                        idx += 1

                if is_3d:
                    # --- Axial mid ---
                    plot_row(axs[0],
                            x[i,0,mid_axial],
                            x_recon[0,0,mid_axial],
                            err_map_masked[mid_axial],
                            unc_map_masked[mid_axial] if unc_map_masked is not None else None,
                            "Axial (mid)")

                    # --- Sagittal mid ---
                    plot_row(axs[1],
                            x[i,0,:,mid_sagittal],
                            x_recon[0,0,:,mid_sagittal],
                            err_map_masked[:,mid_sagittal],
                            unc_map_masked[:,mid_sagittal] if unc_map_masked is not None else None,
                            "Sagittal (mid)")

                    # --- Coronal mid ---
                    plot_row(axs[2],
                            x[i,0,:,:,mid_coronal],
                            x_recon[0,0,:,:,mid_coronal],
                            err_map_masked[:,:,mid_coronal],
                            unc_map_masked[:,:,mid_coronal] if unc_map_masked is not None else None,
                            "Coronal (mid)")

                    # --- Max-error axial slice ---
                    plot_row(axs[3],
                            x[i,0,max_axial_idx],
                            x_recon[0,0,max_axial_idx],
                            err_map_masked[max_axial_idx],
                            unc_map_masked[max_axial_idx] if unc_map_masked is not None else None,
                            f"Axial (max error idx={max_axial_idx})")
                else:
                    # 2D Case: Just one row
                    bin_pred = None
                    if mri_special:
                        err_map_masked_np = err_map_masked.detach().cpu().numpy() if isinstance(err_map_masked, torch.Tensor) else err_map_masked
                        tau = 0.5 #threshold_otsu(err_map_masked_np)
                        bin_pred = (err_map_masked > tau).float()
                    #bin_pred = (err_map_masked > 0.5).float() if mri_special else None
                    gt_mask = mask[i, 0].float() if mri_special else None
                    
                    plot_row(axs[0],
                            x[i,0],
                            x_recon[0,0],
                            err_map_masked,
                            unc_map_masked if unc_map_masked is not None else None,
                            "2D Slice",
                            bin_pred=bin_pred,
                            gt_mask=gt_mask)

                # info is per-volume (e.g. patient ID string), not per-slice
                if info is None:
                    info_t = ""
                elif isinstance(info, str):
                    info_t = info
                elif isinstance(info, (list, tuple)) and len(info) > i:
                    info_t = info[i]
                elif isinstance(info, (list, tuple)) and len(info) > 0:
                    info_t = info[0]
                else:
                    info_t = str(info)
                plt.suptitle(f"{label.upper()} | {info_t}")
                plt.tight_layout()
                plt.savefig(os.path.join(save_dir, f"{label}_{count}.png"))
                plt.close()

                # --- Enhanced Score Field Visualization ---
                if plot_scores and len(sf_list) > 0:
                    rows = len(sf_list)
                    # We create a plot showing the magnitude and direction of the "flow"
                    fig, axs = plt.subplots(rows, 1, figsize=(8, 6*rows))
                    if rows == 1:
                        axs = [axs]
                        
                    for j, sf_vol in enumerate(sf_list):
                        # 1. Extraction of slice
                        if sf_vol.ndim == 4: # 3D
                            mid_axial = sf_vol.shape[1] // 2
                            # Average over channels if multi-channel, then take slice
                            sf_slice = sf_vol.mean(dim=0)[mid_axial].float() 
                        else: # 2D
                            sf_slice = sf_vol.mean(dim=0).float()

                        # 2. Gaussian Smoothing (Crucial for interpretability)
                        # High frequency noise in diffusion gradients makes raw quiver plots unreadable.
                        # We use a large-ish blur to reveal the "structural flow".
                        sigma = 2.0
                        k_size = 7
                        # Create 2D kernel
                        kernel_range = torch.arange(-(k_size//2), k_size//2 + 1, device=sf_slice.device)
                        yy, xx = torch.meshgrid(kernel_range, kernel_range, indexing='ij')
                        kernel = torch.exp(-(xx**2 + yy**2) / (2 * sigma**2))
                        kernel = kernel / kernel.sum()
                        
                        sf_smoothed = F.conv2d(
                            sf_slice.unsqueeze(0).unsqueeze(0), 
                            kernel.unsqueeze(0).unsqueeze(0), 
                            padding=k_size//2
                        ).squeeze()

                        # 3. Compute Spatial Gradients of the smoothed score
                        # This points toward areas where the model wants to change the intensity most.
                        grad_y = F.pad(sf_smoothed[1:, :] - sf_smoothed[:-1, :], (0, 0, 1, 0))
                        grad_x = F.pad(sf_smoothed[:, 1:] - sf_smoothed[:, :-1], (1, 0, 0, 0))

                        U = grad_x.cpu().numpy()
                        V = grad_y.cpu().numpy()
                        Mag = np.sqrt(U**2 + V**2)

                        # 4. Visualization: Magnitude Heatmap + Sparse Quiver
                        # Heatmap shows WHERE the model is active
                        im = axs[j].imshow(Mag, cmap='viridis', interpolation='bilinear')
                        fig.colorbar(im, ax=axs[j], fraction=0.046, pad=0.04)
                        
                        # Quiver shows DIRECTION (downsampled)
                        step = 8 # Larger step for clarity
                        H, W = U.shape
                        X, Y = np.meshgrid(np.arange(W), np.arange(H))
                        
                        X_ds, Y_ds = X[::step, ::step], Y[::step, ::step]
                        U_ds, V_ds = U[::step, ::step], V[::step, ::step]
                        
                        # Normalize arrows for equal length (shows pure direction)
                        M_ds = np.sqrt(U_ds**2 + V_ds**2) + 1e-8
                        axs[j].quiver(X_ds, Y_ds, U_ds/M_ds, V_ds/M_ds, 
                                     color='white', alpha=0.6, scale=20, width=0.005)
                        
                        axs[j].set_title(f"Score Drift Flow (σ={sigma}) | Step {j}")
                        axs[j].invert_yaxis()
                        axs[j].axis('off')

                    plt.suptitle(f"{label.upper()} | Enhanced Drift Analysis | {info_t}")
                    plt.tight_layout()
                    plt.savefig(os.path.join(save_dir, f"{label}_{count}_scorefields.png"), dpi=200)
                    plt.close()


    except Exception as e:
        print(f"Visual save failed: {e}")
