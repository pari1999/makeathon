"""Phase 2 — Change-aware features: AEF-change[128] + S2-per-year[13] + S1[5] = 146-dim MLP.

Key architectural fixes vs the previous version:
  1. AEF: last-year embedding + (last - first) change  →  128-dim change signal
  2. S2:  per-year annual NDVI/SWIR means (not 6-yr aggregate)  →  13-dim temporal trajectory
  3. Model: wider 256→128→1 with dropout=0.3
  4. Training: early stopping (patience=5) to prevent geo-val degradation after epoch 1
  5. Threshold: swept on val tiles after training to minimise FPR
  6. time_step: 3-month rolling NDVI average before argmin (cloud-noise robust)
"""

import json
import os
import pickle
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import rasterio
import torch
import torch.nn as nn
import torch.optim as optim
from rasterio.features import geometry_mask
from rasterio.warp import Resampling, reproject
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

from submission_utils import raster_to_geojson

DATA_ROOT = Path("data/makeathon-challenge")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

INNER_TRAIN_TILES = [
    "18NWG_6_6", "18NWH_1_4", "18NWJ_8_9", "18NWM_9_4",
    "18NXH_6_8", "18NXJ_7_6",
    "47QQV_2_4",
    "48PUT_0_8", "48PWV_7_8", "48PYB_3_6", "48QVE_3_0", "48QWD_2_2",
]
VAL_TILES = [
    "18NYH_9_9",   # Amazon 18N zone
    "19NBD_4_4",   # Amazon 19N zone (different UTM)
    "47QMB_0_8",   # SE Asia 47Q zone
    "48PXC_7_7",   # SE Asia 48P zone
]
TEST_TILES = ["18NVJ_1_6", "18NYH_2_1", "33NTE_5_1", "47QMA_6_2", "48PWA_0_6"]

SCALER_PATH    = "phase2_scaler.pkl"
THRESHOLD_PATH = "phase2_threshold.txt"

YEARS  = [2020, 2021, 2022, 2023, 2024, 2025]
AEF_DIM = 128   # last-year AEF [64] + change (last - first) [64]
S2_DIM  = len(YEARS) * 2 + 1   # 13: 6 annual NDVI + 6 annual SWIR + 1 NDVI-change
S1_DIM  = 5
IN_DIM  = AEF_DIM + S2_DIM + S1_DIM   # 146


# ── Utilities ─────────────────────────────────────────────────────────────────

def _parse_s2_ym(path: Path) -> tuple[int, int]:
    m = re.search(r'_(\d{4})_(\d{1,2})\.tif$', path.name)
    return int(m.group(1)), int(m.group(2))


def _parse_s1_ym(path: Path) -> tuple[int, int]:
    m = re.search(r'_(\d{4})_(\d{1,2})_', path.name)
    return int(m.group(1)), int(m.group(2))


def align_to_target(
    arr: np.ndarray,
    src_profile: dict,
    dst_profile: dict,
    resampling: Resampling = Resampling.bilinear,
) -> np.ndarray:
    H = dst_profile["height"]
    W = dst_profile["width"]
    dest = np.zeros((arr.shape[0], H, W), dtype=np.float32)
    reproject(
        source=arr.astype(np.float32),
        destination=dest,
        src_transform=src_profile["transform"],
        src_crs=src_profile["crs"],
        dst_transform=dst_profile["transform"],
        dst_crs=dst_profile["crs"],
        resampling=resampling,
    )
    return dest


# ── AEF: last-year embedding + change ────────────────────────────────────────

def load_aef(tile_id: str, split: str = "train") -> tuple[np.ndarray, dict]:
    """Return [128, H, W]: last-year AEF[64] concatenated with (last - first)[64].

    Averaging across years (old approach) destroyed the change signal: a pixel
    deforested in year 3 of 6 looked identical to stable scrubland at the mean.
    Providing the most-recent embedding plus the temporal delta lets the model
    see both current land-cover state and the direction of change.
    """
    aef_dir = DATA_ROOT / "aef-embeddings" / split
    year_files = sorted(aef_dir.glob(f"{tile_id}_*.tiff"))
    assert year_files, f"No AEF files for {tile_id} in {split}"
    arrays, profile = [], None
    for f in year_files:
        with rasterio.open(f) as src:
            arrays.append(src.read().astype(np.float32))   # [64, H, W]
            if profile is None:
                profile = src.profile.copy()
    first  = arrays[0]           # earliest year
    last   = arrays[-1]          # most recent year
    change = last - first        # [64, H, W] — positive = land-cover increasing, negative = loss
    return np.concatenate([last, change], axis=0), profile   # [128, H, W]


# ── Label Loading ─────────────────────────────────────────────────────────────

def load_label(tile_id: str) -> tuple[np.ndarray, dict]:
    path = DATA_ROOT / "labels" / "train" / "radd" / f"radd_{tile_id}_labels.tif"
    with rasterio.open(path) as src:
        arr = src.read(1)
        profile = src.profile.copy()
    binary = ((arr >= 30000) & (arr <= 39999)).astype(np.uint8)
    return binary, profile


# ── S2: per-year annual means ─────────────────────────────────────────────────

def compute_s2_stats(tile_id: str, split: str) -> tuple[np.ndarray | None, dict | None]:
    """13 features: annual NDVI mean × 6 years, annual SWIR mean × 6 years, NDVI change.

    Per-year means preserve the temporal trajectory that deforestation creates
    (NDVI 0.8 → 0.2 over one year) rather than collapsing it to an ambiguous
    6-year average that looks like stable degraded forest.
    """
    s2_dir = DATA_ROOT / "sentinel-2" / split / f"{tile_id}__s2_l2a"
    files  = sorted(s2_dir.glob("*.tif"), key=_parse_s2_ym)
    if not files:
        return None, None

    MIN_DIM = 100
    profile = None
    year_ndvi: dict[int, list] = defaultdict(list)
    year_swir: dict[int, list] = defaultdict(list)

    for f in files:
        year, _ = _parse_s2_ym(f)
        with rasterio.open(f) as src:
            if min(src.shape) < MIN_DIM:
                continue
            if profile is None:
                profile = src.profile.copy()
            b4  = src.read(4).astype(np.float32)
            b8  = src.read(8).astype(np.float32)
            b11 = src.read(11).astype(np.float32)
        b4[b4 == 0] = b8[b8 == 0] = b11[b11 == 0] = np.nan
        year_ndvi[year].append((b8 - b4) / (b8 + b4 + 1e-6))
        year_swir[year].append(b11 / (b8 + 1e-6))

    if not year_ndvi:
        return None, None

    all_arrs = [a for arrs in year_ndvi.values() for a in arrs]
    min_h = min(a.shape[0] for a in all_arrs)
    min_w = min(a.shape[1] for a in all_arrs)
    profile.update(height=min_h, width=min_w)

    ndvi_layers, swir_layers, years_present = [], [], []
    for yr in YEARS:
        if yr in year_ndvi:
            with np.errstate(all="ignore"):
                n = np.nanmean(np.stack([a[:min_h, :min_w] for a in year_ndvi[yr]]), axis=0)
                s = np.nanmean(np.stack([a[:min_h, :min_w] for a in year_swir[yr]]), axis=0)
            years_present.append(yr)
        else:
            n = s = np.zeros((min_h, min_w), dtype=np.float32)
        ndvi_layers.append(np.nan_to_num(n, nan=0.0))
        swir_layers.append(np.nan_to_num(s, nan=0.0))

    # NDVI change: last present year minus first present year
    if len(years_present) >= 2:
        fi = YEARS.index(years_present[0])
        li = YEARS.index(years_present[-1])
        ndvi_change = ndvi_layers[li] - ndvi_layers[fi]
    else:
        ndvi_change = np.zeros((min_h, min_w), dtype=np.float32)

    features = np.stack(ndvi_layers + swir_layers + [ndvi_change], axis=0)  # [13, H, W]
    return features, profile


# ── S1: VV statistics (unchanged — early-late diff captures change) ───────────

def compute_s1_stats(tile_id: str, split: str) -> tuple[np.ndarray | None, dict | None]:
    """5 VV_dB statistics. Ascending orbit only; averages multiple acquisitions/month."""
    s1_dir = DATA_ROOT / "sentinel-1" / split / f"{tile_id}__s1_rtc"
    asc_files = sorted(s1_dir.glob("*_ascending.tif"), key=_parse_s1_ym)
    if not asc_files:
        return None, None

    MIN_DIM = 50
    monthly: dict[tuple, list] = defaultdict(list)
    profile = None
    for f in asc_files:
        ym = _parse_s1_ym(f)
        with rasterio.open(f) as src:
            if min(src.shape) < MIN_DIM:
                continue
            if profile is None:
                profile = src.profile.copy()
            arr = src.read(1).astype(np.float32)
        monthly[ym].append(arr)

    if not monthly:
        return None, None

    vv_stack = []
    for ym in sorted(monthly.keys()):
        avg = np.nanmean(monthly[ym], axis=0)
        avg[avg <= 0] = np.nan
        with np.errstate(divide="ignore", invalid="ignore"):
            vv_db = 10.0 * np.log10(avg + 1e-10)
        vv_db[~np.isfinite(vv_db)] = np.nan
        vv_stack.append(vv_db)

    if not vv_stack:
        return None, None

    if len(vv_stack) > 1:
        min_h = min(a.shape[0] for a in vv_stack)
        min_w = min(a.shape[1] for a in vv_stack)
        vv_stack = [a[:min_h, :min_w] for a in vv_stack]
        profile.update(height=min_h, width=min_w)

    vv_arr = np.stack(vv_stack)
    T      = vv_arr.shape[0]
    half   = min(6, T // 2)

    diffs      = np.diff(vv_arr, axis=0)
    drop_count = np.nansum(diffs < -3, axis=0).astype(np.float32)

    with np.errstate(all="ignore"):
        features = np.stack([
            np.nanmean(vv_arr, axis=0),
            np.nanstd( vv_arr, axis=0),
            np.nanmin( vv_arr, axis=0),
            np.nanmean(vv_arr[:half], axis=0) - np.nanmean(vv_arr[-half:], axis=0),
            drop_count,
        ], axis=0)   # [5, H, W]

    np.nan_to_num(features, copy=False, nan=0.0)
    return features, profile


# ── Combined Feature Loading ──────────────────────────────────────────────────

def load_tile_features(tile_id: str, split: str, target_profile: dict) -> np.ndarray:
    """AEF[128] + S2[13] + S1[5] all aligned to target_profile. Returns [146, H, W]."""
    H = target_profile["height"]
    W = target_profile["width"]

    aef_arr, aef_profile = load_aef(tile_id, split)
    aef_aligned = align_to_target(aef_arr, aef_profile, target_profile)

    s2_arr, s2_profile = compute_s2_stats(tile_id, split)
    if s2_arr is not None:
        s2_aligned = align_to_target(s2_arr, s2_profile, target_profile)
    else:
        print(f"    WARNING: no S2 data for {tile_id} — filling zeros")
        s2_aligned = np.zeros((S2_DIM, H, W), dtype=np.float32)

    s1_arr, s1_profile = compute_s1_stats(tile_id, split)
    if s1_arr is not None:
        s1_aligned = align_to_target(s1_arr, s1_profile, target_profile)
    else:
        print(f"    WARNING: no S1 data for {tile_id} — filling zeros")
        s1_aligned = np.zeros((S1_DIM, H, W), dtype=np.float32)

    return np.concatenate([aef_aligned, s2_aligned, s1_aligned], axis=0)  # [146, H, W]


def load_tile_for_training(tile_id: str):
    label_arr, label_profile = load_label(tile_id)
    feats_3d = load_tile_features(tile_id, "train", label_profile)
    features = feats_3d.transpose(1, 2, 0).reshape(-1, IN_DIM)
    labels   = label_arr.astype(np.float32).reshape(-1)
    valid    = ~np.isnan(features).any(axis=1)
    return features[valid], labels[valid]


# ── Dataset ───────────────────────────────────────────────────────────────────

class Phase2Dataset(Dataset):
    def __init__(self, tile_ids: list[str], label: str = "train",
                 scaler: StandardScaler | None = None,
                 fit_scaler: bool = False):
        print(f"Loading {label} tiles...")
        all_features, all_labels = [], []
        for tile_id in tile_ids:
            print(f"  {tile_id}", end=" ", flush=True)
            feat, lbl = load_tile_for_training(tile_id)
            all_features.append(feat)
            all_labels.append(lbl)
            n_pos = int(lbl.sum())
            print(f"→ {len(feat):,} px  {n_pos:,} deforested ({100*n_pos/max(len(feat),1):.1f}%)")

        feats_np  = np.concatenate(all_features)
        labels_np = np.concatenate(all_labels)

        if fit_scaler:
            self.scaler = StandardScaler()
            feats_np = self.scaler.fit_transform(feats_np)
        elif scaler is not None:
            self.scaler = scaler
            feats_np = scaler.transform(feats_np)

        self.features = torch.tensor(feats_np, dtype=torch.float32)
        self.labels   = torch.tensor(labels_np, dtype=torch.float32)
        print(f"  Total: {len(self.features):,} | "
              f"Positive: {int(self.labels.sum()):,} ({100*self.labels.mean():.2f}%)")

    def __len__(self): return len(self.features)
    def __getitem__(self, idx): return self.features[idx], self.labels[idx]


# ── Model: wider to handle richer 146-dim input ───────────────────────────────

class Phase2MLP(nn.Module):
    def __init__(self, in_dim: int = IN_DIM, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256), nn.ReLU(), nn.LayerNorm(256), nn.Dropout(dropout),
            nn.Linear(256, 128),   nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


# ── Training ──────────────────────────────────────────────────────────────────

def _sweep_threshold(probs: np.ndarray, labels: np.ndarray,
                     candidates: list[float] | None = None) -> float:
    """Return threshold maximising F1 on the given probability/label arrays."""
    if candidates is None:
        candidates = [0.3, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75]
    best_t, best_f1 = 0.5, 0.0
    for t in candidates:
        f1 = f1_score(labels, (probs > t).astype(int), zero_division=0)
        print(f"    threshold={t:.2f}  F1={f1:.4f}")
        if f1 > best_f1:
            best_f1, best_t = f1, t
    print(f"  → best threshold: {best_t:.2f}  (F1={best_f1:.4f})")
    return best_t


def train(epochs: int = 30, batch_size: int = 4096, lr: float = 1e-3, patience: int = 5):
    train_ds = Phase2Dataset(INNER_TRAIN_TILES, label="train", fit_scaler=True)
    scaler   = train_ds.scaler
    with open(SCALER_PATH, "wb") as f:
        pickle.dump(scaler, f)
    print(f"Scaler saved → {SCALER_PATH}")

    val_ds = Phase2Dataset(VAL_TILES, label="val", scaler=scaler)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=4, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size * 4, shuffle=False,
                              num_workers=4, pin_memory=True)

    n_pos      = int(train_ds.labels.sum().item())
    n_neg      = len(train_ds) - n_pos
    pos_weight = torch.tensor([n_neg / max(n_pos, 1)], dtype=torch.float32).to(DEVICE)
    print(f"\npos_weight: {pos_weight.item():.2f}  "
          f"(train {len(train_ds):,}  val {len(val_ds):,})")

    model     = Phase2MLP().to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    best_f1, best_path, no_improve = 0.0, "phase2_best.pt", 0

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        scheduler.step()

        model.eval()
        all_probs, all_labels_v = [], []
        with torch.no_grad():
            for x, y in val_loader:
                logits = model(x.to(DEVICE)).cpu().numpy()
                all_probs.extend(1 / (1 + np.exp(-logits)))
                all_labels_v.extend(y.numpy())

        probs_arr  = np.array(all_probs)
        labels_arr = np.array(all_labels_v)
        f1         = f1_score(labels_arr, (probs_arr > 0.5).astype(int), zero_division=0)
        avg_loss   = total_loss / len(train_loader)
        print(f"Epoch {epoch:02d}/{epochs}  loss={avg_loss:.4f}  geo_val_F1={f1:.4f}  "
              f"lr={scheduler.get_last_lr()[0]:.2e}")

        if f1 > best_f1:
            best_f1    = f1
            no_improve = 0
            torch.save({"state_dict": model.state_dict(),
                        "probs": probs_arr,
                        "labels": labels_arr}, best_path)
            print(f"  ✓ New best geo_val_F1={best_f1:.4f}, saved {best_path}")
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"  Early stopping at epoch {epoch} "
                      f"(no improvement for {patience} epochs)")
                break

    print(f"\nTraining done. Best geo_val F1: {best_f1:.4f}")

    # Reload best checkpoint and sweep threshold on its val predictions
    ckpt       = torch.load(best_path, map_location="cpu", weights_only=False)
    best_probs  = ckpt["probs"]
    best_labels = ckpt["labels"]
    print("\nThreshold sweep on best-checkpoint val predictions:")
    best_threshold = _sweep_threshold(best_probs, best_labels)
    with open(THRESHOLD_PATH, "w") as f:
        f.write(str(best_threshold))
    print(f"Threshold saved → {THRESHOLD_PATH}")

    # Reload clean state dict
    model.load_state_dict(ckpt["state_dict"])
    return model, best_path, best_threshold


# ── Temporal Prediction ───────────────────────────────────────────────────────

def compute_yymm_raster(tile_id: str, split: str, target_profile: dict) -> np.ndarray:
    """Per-pixel YYMM from month of steepest NDVI drop (3-month rolling average).

    Rolling average before diff suppresses single-month cloud-shadow spikes that
    previously made argmin pick cloud dates instead of deforestation dates.
    """
    H = target_profile["height"]
    W = target_profile["width"]

    s2_dir = DATA_ROOT / "sentinel-2" / split / f"{tile_id}__s2_l2a"
    files  = sorted(
        [f for f in s2_dir.glob("*.tif") if _parse_s2_ym(f)[0] >= 2020],
        key=_parse_s2_ym,
    )
    if len(files) < 2:
        return np.zeros((H, W), dtype=np.uint16)

    ndvi_stack, timestamps, native_profile = [], [], None
    for f in files:
        year, month = _parse_s2_ym(f)
        with rasterio.open(f) as src:
            if min(src.shape) < 100:
                continue
            if native_profile is None:
                native_profile = src.profile.copy()
            b4 = src.read(4).astype(np.float32)
            b8 = src.read(8).astype(np.float32)
        b4[b4 == 0] = np.nan
        b8[b8 == 0] = np.nan
        ndvi_stack.append((b8 - b4) / (b8 + b4 + 1e-6))
        timestamps.append((year % 100) * 100 + month)

    if len(ndvi_stack) < 2:
        return np.zeros((H, W), dtype=np.uint16)

    if len(ndvi_stack) > 1:
        min_h = min(a.shape[0] for a in ndvi_stack)
        min_w = min(a.shape[1] for a in ndvi_stack)
        ndvi_stack = [a[:min_h, :min_w] for a in ndvi_stack]
        native_profile.update(height=min_h, width=min_w)

    ndvi_arr   = np.stack(ndvi_stack)                            # [T, H_s2, W_s2]
    ndvi_filled = np.nan_to_num(ndvi_arr, nan=0.0)
    T          = ndvi_filled.shape[0]

    # 3-month centered rolling average — smooths cloud-shadow single-month dips
    if T >= 3:
        ndvi_smooth       = np.empty_like(ndvi_filled)
        ndvi_smooth[0]    = (ndvi_filled[0] + ndvi_filled[1]) / 2
        ndvi_smooth[-1]   = (ndvi_filled[-2] + ndvi_filled[-1]) / 2
        ndvi_smooth[1:-1] = (ndvi_filled[:-2] + ndvi_filled[1:-1] + ndvi_filled[2:]) / 3
    else:
        ndvi_smooth = ndvi_filled

    diffs    = np.diff(ndvi_smooth, axis=0)          # [T-1, H, W]
    drop_idx = np.argmin(diffs, axis=0)              # [H, W]

    ts_after    = np.array(timestamps[1:], dtype=np.uint16)
    yymm_native = ts_after[drop_idx]                 # [H, W]

    native_profile.update(count=1, dtype="uint16")
    yymm_aligned = align_to_target(
        yymm_native[np.newaxis].astype(np.float32),
        native_profile,
        target_profile,
        resampling=Resampling.nearest,
    )
    return yymm_aligned[0].astype(np.uint16)


def assign_time_step(geojson_path: str, yymm_arr: np.ndarray, raster_profile: dict) -> None:
    with open(geojson_path) as f:
        gj = json.load(f)

    transform = raster_profile["transform"]
    H, W      = yymm_arr.shape

    for feature in gj["features"]:
        try:
            mask = geometry_mask(
                [feature["geometry"]],
                transform=transform,
                invert=True,
                out_shape=(H, W),
                all_touched=True,
            )
            vals = yymm_arr[mask]
            vals = vals[vals > 0]
            if len(vals):
                uniq, cnt = np.unique(vals, return_counts=True)
                feature["properties"]["time_step"] = int(uniq[np.argmax(cnt)])
        except Exception:
            pass

    with open(geojson_path, "w") as f:
        json.dump(gj, f)


# ── Inference ─────────────────────────────────────────────────────────────────

def run_inference(model_path: str = "phase2_best.pt",
                  scaler_path: str = SCALER_PATH,
                  threshold_path: str = THRESHOLD_PATH):
    ckpt = torch.load(model_path, map_location=DEVICE, weights_only=False)
    model = Phase2MLP().to(DEVICE)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    with open(scaler_path, "rb") as f:
        scaler: StandardScaler = pickle.load(f)

    threshold = 0.5
    if os.path.exists(threshold_path):
        with open(threshold_path) as f:
            threshold = float(f.read().strip())
    print(f"Using threshold: {threshold:.2f}")

    os.makedirs("predictions", exist_ok=True)
    os.makedirs("submission",  exist_ok=True)

    for tile_id in TEST_TILES:
        print(f"\nInferring {tile_id}...")
        aef_arr, aef_profile = load_aef(tile_id, split="test")
        _, H, W = aef_arr.shape

        print("  Loading S2/S1 features...")
        s2_arr, s2_profile = compute_s2_stats(tile_id, "test")
        s2_aligned = (
            align_to_target(s2_arr, s2_profile, aef_profile)
            if s2_arr is not None
            else np.zeros((S2_DIM, H, W), dtype=np.float32)
        )

        s1_arr, s1_profile = compute_s1_stats(tile_id, "test")
        s1_aligned = (
            align_to_target(s1_arr, s1_profile, aef_profile)
            if s1_arr is not None
            else np.zeros((S1_DIM, H, W), dtype=np.float32)
        )

        feats_3d   = np.concatenate([aef_arr, s2_aligned, s1_aligned], axis=0)  # [146, H, W]
        pixels     = feats_3d.transpose(1, 2, 0).reshape(-1, IN_DIM)
        valid_mask = ~np.isnan(pixels).any(axis=1)

        probs_flat   = np.zeros(H * W, dtype=np.float32)
        valid_pixels = scaler.transform(pixels[valid_mask])
        x_valid      = torch.tensor(valid_pixels, dtype=torch.float32)
        chunk        = 200_000
        probs_list   = []
        with torch.no_grad():
            for i in range(0, len(x_valid), chunk):
                logits = model(x_valid[i:i + chunk].to(DEVICE)).cpu().numpy()
                probs_list.append(1 / (1 + np.exp(-logits)))
        probs_flat[valid_mask] = np.concatenate(probs_list)

        binary = (probs_flat > threshold).astype(np.uint8).reshape(H, W)
        n_pos  = int(binary.sum())
        print(f"  {tile_id}: {n_pos:,} deforested px ({100 * n_pos / binary.size:.2f}%)")

        pred_path   = f"predictions/{tile_id}_phase2.tif"
        out_profile = aef_profile.copy()
        out_profile.update(dtype=rasterio.uint8, count=1, nodata=0)
        with rasterio.open(pred_path, "w", **out_profile) as dst:
            dst.write(binary, 1)

        print("  Computing NDVI-drop YYMM raster...")
        yymm_arr = compute_yymm_raster(tile_id, "test", aef_profile)

        geojson_path = f"submission/{tile_id}_phase2.geojson"
        if n_pos == 0:
            print(f"  WARNING: no deforestation predicted — empty GeoJSON")
            with open(geojson_path, "w") as f:
                json.dump({"type": "FeatureCollection", "features": []}, f)
        else:
            try:
                raster_to_geojson(pred_path, geojson_path)
                assign_time_step(geojson_path, yymm_arr, aef_profile)
                with open(geojson_path) as f:
                    gj = json.load(f)
                n_ts = sum(1 for ft in gj["features"] if ft["properties"].get("time_step"))
                print(f"  Saved → {geojson_path}  "
                      f"({len(gj['features'])} polygons, {n_ts} with time_step)")
            except ValueError as e:
                print(f"  raster_to_geojson failed ({e}) — empty GeoJSON")
                with open(geojson_path, "w") as f:
                    json.dump({"type": "FeatureCollection", "features": []}, f)

    _merge_geojsons(
        [f"submission/{t}_phase2.geojson" for t in TEST_TILES],
        "submission/submission_phase2.geojson",
    )


def _merge_geojsons(paths: list[str], output: str) -> None:
    all_features = []
    for p in paths:
        if os.path.exists(p):
            with open(p) as f:
                all_features.extend(json.load(f).get("features", []))
    with open(output, "w") as f:
        json.dump({"type": "FeatureCollection", "features": all_features}, f)
    print(f"\nMerged {len(all_features)} polygons → {output}")
    print("Upload submission/submission_phase2.geojson to the leaderboard.")


# ── Entry Point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print(f"Device: {DEVICE}")
    if DEVICE.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    model, best_path, threshold = train(epochs=30)
    run_inference(best_path, threshold_path=THRESHOLD_PATH)
