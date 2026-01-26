# models.py
import torch
import torch.nn as nn
from typing import Optional

def _replace_first_conv_3d(model: nn.Module, in_ch: int):
    """Patch first conv to accept in_ch != 3."""
    conv = None
    for m in model.modules():
        if isinstance(m, nn.Conv3d):
            conv = m
            break
    if conv is None or conv.in_channels == in_ch:
        return model
    new_conv = nn.Conv3d(in_ch, conv.out_channels, kernel_size=conv.kernel_size,
                         stride=conv.stride, padding=conv.padding, bias=(conv.bias is not None))
    with torch.no_grad():
        if conv.in_channels == 3 and in_ch == 1:
            # average RGB weights for grayscale
            new_conv.weight.copy_(conv.weight.sum(dim=1, keepdim=True) / 3.0)
        else:
            nn.init.kaiming_normal_(new_conv.weight, nonlinearity='relu')
        if conv.bias is not None:
            new_conv.bias.copy_(conv.bias)
    # swap
    for name, module in model.named_modules():
        for cname, child in module.named_children():
            if child is conv:
                setattr(module, cname, new_conv)
                return model
    return model

def make_model(name: str, num_classes: int = 1, in_ch: int = 1, pretrained: bool = True) -> nn.Module:
    name = name.lower()
    if name in {"r3d_18", "resnet3d"}:
        from torchvision.models.video import r3d_18, R3D_18_Weights
        weights = R3D_18_Weights.KINETICS400_V1 if pretrained else None
        model = r3d_18(weights=weights)
        model = _replace_first_conv_3d(model, in_ch)
        # replace classifier
        in_feats = model.fc.in_features
        model.fc = nn.Linear(in_feats, 1 if num_classes == 1 else num_classes)
        return model

    if name in {"mc3_18"}:
        from torchvision.models.video import mc3_18, MC3_18_Weights
        weights = MC3_18_Weights.KINETICS400_V1 if pretrained else None
        model = mc3_18(weights=weights)
        model = _replace_first_conv_3d(model, in_ch)
        in_feats = model.fc.in_features
        model.fc = nn.Linear(in_feats, 1 if num_classes == 1 else num_classes)
        return model

    if name in {"r2plus1d_18", "r2p1d"}:
        from torchvision.models.video import r2plus1d_18, R2Plus1D_18_Weights
        weights = R2Plus1D_18_Weights.KINETICS400_V1 if pretrained else None
        model = r2plus1d_18(weights=weights)
        model = _replace_first_conv_3d(model, in_ch)
        in_feats = model.fc.in_features
        model.fc = nn.Linear(in_feats, 1 if num_classes == 1 else num_classes)
        return model

    if name in {"densenet3d", "densenet121_3d"}:
        try:
            from monai.networks.nets import DenseNet121
        except Exception as e:
            raise RuntimeError("DenseNet3D requires MONAI (`pip install monai[all]`).") from e
        model = DenseNet121(spatial_dims=3, in_channels=in_ch, out_channels=(1 if num_classes==1 else num_classes))
        return model

    if name in {"efficientnet3d", "efficientnet_b0_3d"}:
        try:
            from efficientnet_pytorch_3d import EfficientNet3D
        except Exception as e:
            raise RuntimeError("EfficientNet3D requires `efficientnet_pytorch_3d`.") from e
        model = EfficientNet3D.from_name("efficientnet-b0", in_channels=in_ch, num_classes=(1 if num_classes==1 else num_classes))
        if pretrained:
            model = EfficientNet3D.from_pretrained("efficientnet-b0", in_channels=in_ch, num_classes=(1 if num_classes==1 else num_classes))
        return model

    # Fallback simple CNN
    class SimpleCNN3D(nn.Module):
        def __init__(self, in_ch=1, base=16, dropout=0.1):
            super().__init__()
            g = lambda c: nn.GroupNorm(min(8, c), c)
            self.enc = nn.Sequential(
                nn.Conv3d(in_ch, base, 3, padding=1), g(base), nn.SiLU(),
                nn.Conv3d(base, base, 3, padding=1), g(base), nn.SiLU(),
                nn.MaxPool3d(2),
                nn.Conv3d(base, base*2, 3, padding=1), g(base*2), nn.SiLU(),
                nn.Conv3d(base*2, base*2, 3, padding=1), g(base*2), nn.SiLU(),
                nn.MaxPool3d(2),
                nn.Conv3d(base*2, base*4, 3, padding=1), g(base*4), nn.SiLU(),
                nn.Conv3d(base*4, base*4, 3, padding=1), g(base*4), nn.SiLU(),
            )
            self.drop = nn.Dropout(dropout)
            self.head = nn.Linear(base*4, 1 if num_classes==1 else num_classes)
        def forward(self, x):
            h = self.enc(x).mean(dim=(2,3,4))
            return self.head(self.drop(h)).squeeze(-1)
    return SimpleCNN3D(in_ch=in_ch)

# metrics.py
import numpy as np
from typing import Callable, Dict, Tuple
from sklearn.metrics import (
    roc_auc_score, average_precision_score, f1_score,
    confusion_matrix, precision_score, recall_score, accuracy_score, roc_curve
)

def specificity_score(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0,1]).ravel()
    return tn / (tn + fp) if (tn + fp) else np.nan

def point_metrics(y_true, prob, thr: float) -> Dict[str, float]:
    y_true = np.asarray(y_true).astype(int)
    prob = np.asarray(prob).astype(float)
    y_hat = (prob >= thr).astype(int)
    out = {
        "accuracy": accuracy_score(y_true, y_hat),
        "precision": precision_score(y_true, y_hat, zero_division=0),
        "recall": recall_score(y_true, y_hat, zero_division=0),
        "f1": f1_score(y_true, y_hat, zero_division=0),
        "specificity": specificity_score(y_true, y_hat),
    }
    try: out["auroc"] = roc_auc_score(y_true, prob)
    except: out["auroc"] = np.nan
    try: out["auprc"] = average_precision_score(y_true, prob)
    except: out["auprc"] = np.nan
    tn, fp, fn, tp = confusion_matrix(y_true, y_hat, labels=[0,1]).ravel()
    out["confusion_matrix"] = [[int(tn), int(fp)], [int(fn), int(tp)]]
    return out

def bootstrap_ci(
    y_true, prob, thr: float, n_boot: int = 1000, alpha: float = 0.05, rng: np.random.Generator = np.random.default_rng(0)
) -> Dict[str, Tuple[float, float]]:
    y_true = np.asarray(y_true).astype(int)
    prob = np.asarray(prob).astype(float)
    n = len(y_true)
    metrics = ["accuracy","precision","recall","f1","specificity","auroc","auprc"]
    acc = {m: [] for m in metrics}
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        pr = prob[idx]
        pm = point_metrics(yt, pr, thr)
        for m in metrics:
            acc[m].append(pm[m])
    ci = {}
    lo = 100*alpha/2
    hi = 100*(1 - alpha/2)
    for m in metrics:
        ci[m] = (float(np.nanpercentile(acc[m], lo)), float(np.nanpercentile(acc[m], hi)))
    return ci

def calibrate_threshold_fpr(y_true, prob, fpr_target: float) -> float:
    """Pick the smallest threshold achieving FPR ≤ target on the calibration set."""
    y_true = np.asarray(y_true).astype(int)
    prob = np.asarray(prob).astype(float)
    fpr, tpr, thr = roc_curve(y_true, prob, drop_intermediate=False)
    # Note: roc_curve returns thresholds aligned with TPR/FPR; pick min thr with FPR<=target
    ok = np.where(fpr <= fpr_target)[0]
    if len(ok) == 0:
        return 1.0  # degenerate: everything negative
    j = ok[np.argmax(tpr[ok])]  # among feasible FPR, maximize TPR
    return float(thr[j])

# data_utils.py
import torch
from torch.utils.data import Dataset
from typing import Any, List, Dict

def parse_pathology_field(pstr: Any) -> List[str]:
    if pstr is None: return []
    if isinstance(pstr, (list, tuple, set)):
        items = list(pstr)
    elif isinstance(pstr, str):
        items = [s for s in pstr.split(",")]
    else:
        items = [str(pstr)]
    return [str(s).strip().lower() for s in items if str(s).strip() != ""]

class HealthyWrapper(Dataset):
    def __init__(self, base_ds: Dataset):
        self.base = base_ds
    def __len__(self): return len(self.base)
    def __getitem__(self, idx):
        item = self.base[idx]
        # expect base returns (x, mask, tooth_id, pstr) or at least x
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            x, mask = item[0], item[1]
        else:
            x, mask = item, None
        meta = {"tooth_id": None, "pathologies": [], "mask": mask}
        return x, 0, meta

class UnhealthyWrapper(Dataset):
    def __init__(self, base_ds: Dataset):
        self.base = base_ds
    def __len__(self): return len(self.base)
    def __getitem__(self, idx):
        x, mask, tooth_id, pstr = self.base[idx]
        meta = {"tooth_id": tooth_id, "pathologies": parse_pathology_field(pstr), "mask": mask}
        return x, 1, meta

def default_collate(batch):
    xs, ys, metas = [], [], []
    for x, y, meta in batch:
        x = torch.as_tensor(x, dtype=torch.float32)
        # enforce (C,D,H,W)
        if x.ndim == 3: x = x.unsqueeze(0)
        # per-sample z-score
        mean = x.mean(dim=(1,2,3), keepdim=True)
        std = x.std(dim=(1,2,3), keepdim=True).clamp_min(1e-6)
        x = (x - mean) / std
        xs.append(x)
        ys.append(int(y))
        metas.append(meta)
    x = torch.stack(xs, dim=0)
    y = torch.tensor(ys, dtype=torch.long)
    return x, y, metas

# train.py
import os, json, time, math
from pathlib import Path
from typing import Dict, List, Any

import numpy as np
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, ConcatDataset, Subset

from sklearn.model_selection import train_test_split
from dataset.tooth_dataset import ToothNPYDataset


def compute_pos_weight(loader: DataLoader, device: str) -> torch.Tensor:
    """Compute pos_weight = (#neg / #pos) from a loader's labels."""
    n_pos = 0
    n_total = 0
    for _, y, _ in loader:
        n_pos += (y == 1).sum().item()
        n_total += y.numel()
    n_neg = n_total - n_pos
    pw = (n_neg / max(1, n_pos))
    return torch.tensor([pw], device=device, dtype=torch.float32)

@torch.no_grad()
def collect_probs(model: nn.Module, loader: DataLoader, device: str) -> (np.ndarray, np.ndarray, List[List[str]]):
    model.eval()
    probs, targets, paths = [], [], []
    for x, y, meta in tqdm(loader, disable=len(loader)<5):
        x = x.to(device, non_blocking=True)
        logits = model(x)
        if logits.ndim > 1:  # (B,1)
            logits = logits.squeeze(-1)
        p = torch.sigmoid(logits).cpu().numpy()
        probs.append(p)
        targets.append(y.numpy())
        paths.extend([m.get("pathologies", []) for m in meta])
    return np.concatenate(probs), np.concatenate(targets), paths

def build_loaders(tooth_root, mask_root, batch_size=8, num_workers=4, seed=42, pathology_scarcity_ratio=1.0):
    # Base datasets
    tr_h_full = HealthyWrapper(ToothNPYDataset(tooth_root, mask_root, healthy=True, split='train'))
    tr_u_full = UnhealthyWrapper(ToothNPYDataset(tooth_root, mask_root, healthy=False, split='train'))

    va_h = HealthyWrapper(ToothNPYDataset(tooth_root, mask_root, healthy=True, split='val'))
    va_u = UnhealthyWrapper(ToothNPYDataset(tooth_root, mask_root, healthy=False, split='val'))

    te_h = HealthyWrapper(ToothNPYDataset(tooth_root, mask_root, healthy=True, split='test'))
    te_u = UnhealthyWrapper(ToothNPYDataset(tooth_root, mask_root, healthy=False, split='test'))

    # Scarcity applied to pathological train only
    if pathology_scarcity_ratio < 1.0:
        n = len(tr_u_full)
        idx = np.random.RandomState(seed).choice(n, size=max(1, int(n*pathology_scarcity_ratio)), replace=False)
        tr_u_full = Subset(tr_u_full, sorted(idx))

    train_ds = ConcatDataset([tr_h_full, tr_u_full])
    val_ds   = ConcatDataset([va_h, va_u])
    test_ds  = ConcatDataset([te_h, te_u])

    tr_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers,
                           pin_memory=True, collate_fn=default_collate)
    va_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                           pin_memory=True, collate_fn=default_collate)
    te_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                           pin_memory=True, collate_fn=default_collate)
    return tr_loader, va_loader, te_loader

def train_one_epoch(model, loader, optimizer, device, pos_weight, scaler: torch.cuda.amp.GradScaler):
    model.train()
    losses = []
    for x, y, _ in tqdm(loader, disable=len(loader)<5):
        x = x.to(device, non_blocking=True)
        y = y.to(device)
        yf = y.float()
        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=(device.startswith("cuda"))):
            logits = model(x).squeeze(-1)
            loss = F.binary_cross_entropy_with_logits(logits, yf, pos_weight=pos_weight)
        scaler.scale(loss).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        scaler.step(optimizer)
        scaler.update()
        losses.append(loss.item())
    return float(np.mean(losses)) if losses else 0.0

def main():
    import argparse
    parser = argparse.ArgumentParser("3D Tooth Pathology Detection")
    parser.add_argument("--tooth_root", required=True)
    parser.add_argument("--mask_root", required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--model", default="r3d_18", help="r3d_18|mc3_18|r2plus1d_18|densenet3d|efficientnet3d|simple")
    parser.add_argument("--in_ch", type=int, default=1)
    parser.add_argument("--pretrained", type=int, default=1)
    parser.add_argument("--fpr_target", type=float, default=0.25)
    parser.add_argument("--scarcity", type=float, default=1.0)
    parser.add_argument("--save_dir", default="results")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)

    Path(args.save_dir).mkdir(parents=True, exist_ok=True)

    tr_loader, va_loader, te_loader = build_loaders(
        args.tooth_root, args.mask_root,
        batch_size=args.batch_size, num_workers=args.num_workers,
        seed=args.seed, pathology_scarcity_ratio=args.scarcity
    )

    model = make_model(args.model, num_classes=1, in_ch=args.in_ch, pretrained=bool(args.pretrained)).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
    scaler = torch.cuda.amp.GradScaler(enabled=(args.device.startswith("cuda")))

    best_val = -np.inf
    early_stop = 20
    patience = 0
    log = {
        "hyperparams": vars(args),
        "history": [],
        "best": None,
    }

    for epoch in range(1, args.epochs+1):
        pos_weight = compute_pos_weight(tr_loader, args.device)
        tr_loss = train_one_epoch(model, tr_loader, optimizer, args.device, pos_weight, scaler)

        # Collect probs on val for threshold calibration (no leakage)
        val_prob, val_y, _ = collect_probs(model, va_loader, args.device)
        thr = calibrate_threshold_fpr(val_y, val_prob, args.fpr_target)

        # Validation metrics (point)
        val_point = point_metrics(val_y, val_prob, thr)

        score = val_point["auroc"] if not np.isnan(val_point["auroc"]) else val_point["f1"]
        improved = score > best_val
        log["history"].append({"epoch": epoch, "train_loss": tr_loss, "val": val_point, "thr": thr})

        print(f"[{epoch}/{args.epochs}] loss={tr_loss:.4f} | val AUROC={val_point['auroc']:.4f} F1={val_point['f1']:.4f} thr={thr:.3f}")

        if improved:
            best_val = score
            patience = 0
            # Snapshot for test at the end
            torch.save({"model": model.state_dict(), "epoch": epoch}, Path(args.save_dir) / "best.pt")
            log["best"] = {"epoch": epoch, "val": val_point, "thr": thr}
        else:
            patience += 1
            if patience >= early_stop:
                print("Early stopping.")
                break

    # Load best and evaluate on test with bootstrap CIs
    ckpt = torch.load(Path(args.save_dir) / "best.pt", map_location=args.device)
    model.load_state_dict(ckpt["model"])

    val_thr = log["best"]["thr"]
    test_prob, test_y, _ = collect_probs(model, te_loader, args.device)
    test_point = point_metrics(test_y, test_prob, val_thr)
    test_ci = bootstrap_ci(test_y, test_prob, val_thr, n_boot=1000, alpha=0.05)

    out = {
        "hyperparams": vars(args),
        "val_best": log["best"],
        "test_point_estimates": test_point,
        "test_95ci": test_ci,
        "threshold_source": "validation",
        "threshold_value": float(val_thr),
        "fpr_target": args.fpr_target,
        "seed": args.seed,
        "time": time.strftime("%Y-%m-%d_%H-%M-%S"),
    }
    with open(Path(args.save_dir) / "results.json", "w") as f:
        json.dump(out, f, indent=2)
    print("Saved:", Path(args.save_dir) / "results.json")

if __name__ == "__main__":
    main()
