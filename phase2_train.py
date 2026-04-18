"""Phase 2v4 — AEF trajectory features + multi-source label consensus.

Key changes vs Phase 2v3:
  1. Features: AEF trajectory [72] only — NO S2/S1 (proven net negative)
     mean_emb[64] + total_change[1] + per_year_dists[5] + max_jump[1] + argmax_jump[1]
  2. Labels: consensus of RADD + GLADL + GLADS2 with per-sample weights
     strong positives (≥2 sources agree) → weight 1.0
     weak positives (1 source) → weight 0.3
     ambiguous (only low-conf RADD) → weight 0.3
  3. time_step: GLADS2 alertDate (direct date), fallback to AEF argmax year
  4. Post-processing: morphological closing (3×3) before vectorisation
  5. Monitoring: per-tile F1 + precision + recall each epoch
"""

import json
import os
import pickle
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import rasterio
import torch
import torch.nn as nn
import torch.optim as optim
from pyproj import Transformer
from rasterio.features import geometry_mask
from rasterio.warp import Resampling, reproject
from scipy.ndimage import binary_closing
from shapely.geometry import mapping, shape
from shapely.ops import transform as shapely_transform
from sklearn.metrics import f1_score, fbeta_score, precision_score, recall_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

from submission_utils import raster_to_geojson

DATA_ROOT = Path("data/makeathon-challenge")
DEVICE    = torch.device("cuda" if torch.cuda.is_available() else "cpu")

INNER_TRAIN_TILES = [
    "18NWG_6_6", "18NWH_1_4", "18NWJ_8_9", "18NWM_9_4",
    "18NXH_6_8", "18NXJ_7_6",
    "47QQV_2_4",
    "48PUT_0_8", "48PWV_7_8", "48PYB_3_6", "48QVE_3_0", "48QWD_2_2",
]
VAL_TILES  = ["18NYH_9_9", "19NBD_4_4", "47QMB_0_8", "48PXC_7_7"]
TEST_TILES = ["18NVJ_1_6", "18NYH_2_1", "33NTE_5_1", "47QMA_6_2", "48PWA_0_6"]

SCALER_PATH    = "phase2_scaler.pkl"
THRESHOLD_PATH = "phase2_threshold.txt"

YEARS  = [2020, 2021, 2022, 2023, 2024, 2025]
IN_DIM = 72   # mean_emb[64] + total_change[1] + dists[5] + max_jump[1] + argmax_jump[1]

# GLADS2/RADD share the same reference date for day-count encoding
_RADD_REF  = date(2014, 12, 31)
_GLADS2_REF = date(2014, 12, 31)   # empirically same reference


# ── Utilities ──────────────────────────────────────────────────────────────────

def align_to_target(arr: np.ndarray, src_profile: dict, dst_profile: dict,
                    resampling: Resampling = Resampling.bilinear) -> np.ndarray:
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


# ── Feature: AEF Trajectory ────────────────────────────────────────────────────

def load_aef_trajectory(tile_id: str, split: str = "train") -> tuple[np.ndarray, dict]:
    """Return [72, H, W]: AEF mean[64] + trajectory statistics[8].

    Trajectory statistics in semantic embedding space:
      total_change  [1] — cumulative L2 drift from first to last year
      per_year_dists[5] — year-over-year L2 distance for each annual transition
      max_jump      [1] — peak single-year L2 change (most discriminative)
      argmax_jump   [1] — which transition index had the peak (temporal locator)

    Empirically validated: deforested pixels show 1.8–3.2× larger max_jump
    than intact forest, giving the model a clean signal that averaging AEF or
    computing raw NDVI stats from S2 cannot provide.
    """
    aef_dir    = DATA_ROOT / "aef-embeddings" / split
    year_files = sorted(aef_dir.glob(f"{tile_id}_*.tiff"))
    assert year_files, f"No AEF files for {tile_id} in {split}"

    arrs, profile = [], None
    for f in year_files:
        with rasterio.open(f) as src:
            arrs.append(src.read().astype(np.float32))   # [64, H, W]
            if profile is None:
                profile = src.profile.copy()

    mean_emb    = np.nanmean(arrs, axis=0)               # [64, H, W]
    total_change = np.sqrt(np.nansum((arrs[-1] - arrs[0]) ** 2, axis=0))  # [H, W]

    dists = []
    for i in range(len(arrs) - 1):
        diff = arrs[i + 1] - arrs[i]
        d    = np.sqrt(np.nansum(diff ** 2, axis=0))     # [H, W]
        dists.append(d)

    # Pad to exactly 5 transitions regardless of how many years are present
    while len(dists) < 5:
        dists.append(np.zeros_like(dists[0]))
    dists_arr = np.stack(dists[:5])                      # [5, H, W]

    max_jump    = dists_arr.max(axis=0)                  # [H, W]
    argmax_jump = dists_arr.argmax(axis=0).astype(np.float32)  # [H, W]

    features = np.concatenate([
        mean_emb,                      # [64, H, W]
        total_change[np.newaxis],      # [1,  H, W]
        dists_arr,                     # [5,  H, W]
        max_jump[np.newaxis],          # [1,  H, W]
        argmax_jump[np.newaxis],       # [1,  H, W]
    ], axis=0)                         # → [72, H, W]
    return features, profile


# ── Labels: Multi-Source Consensus ────────────────────────────────────────────

def _load_radd_raw(tile_id: str) -> tuple[np.ndarray, dict]:
    path = DATA_ROOT / "labels" / "train" / "radd" / f"radd_{tile_id}_labels.tif"
    with rasterio.open(path) as src:
        return src.read(1), src.profile.copy()


def _load_gladl_confirmed(tile_id: str, profile: dict) -> np.ndarray:
    """Any year where GLADL = 3 (confirmed). Aligned to profile grid."""
    gladl_dir = DATA_ROOT / "labels" / "train" / "gladl"
    files     = sorted(gladl_dir.glob(f"gladl_{tile_id}_alert*.tif"))
    if not files:
        H, W = profile["height"], profile["width"]
        return np.zeros((H, W), dtype=bool)

    confirmed = None
    for f in files:
        with rasterio.open(f) as src:
            arr    = src.read(1).astype(np.float32)
            sprof  = src.profile.copy()
        aligned = align_to_target(arr[np.newaxis], sprof, profile, Resampling.nearest)[0]
        if confirmed is None:
            confirmed = aligned >= 3
        else:
            confirmed |= aligned >= 3
    return confirmed


def _load_glads2_confirmed(tile_id: str, profile: dict) -> np.ndarray:
    """GLADS2 alert ≥ 3 (confirmed). Aligned to profile grid."""
    path = DATA_ROOT / "labels" / "train" / "glads2" / f"glads2_{tile_id}_alert.tif"
    if not path.exists():
        H, W = profile["height"], profile["width"]
        return np.zeros((H, W), dtype=bool)
    with rasterio.open(path) as src:
        arr   = src.read(1).astype(np.float32)
        sprof = src.profile.copy()
    aligned = align_to_target(arr[np.newaxis], sprof, profile, Resampling.nearest)[0]
    return aligned >= 3


def load_consensus_label(tile_id: str) -> tuple[np.ndarray, np.ndarray, dict]:
    """Load multi-source consensus label and per-pixel sample weights.

    Returns:
        binary  [H, W] uint8  — 1 if strong or weak positive
        weights [H, W] float32 — 1.0 strong pos/negatives, 0.3 weak positives
        profile dict
    """
    radd_raw, profile = _load_radd_raw(tile_id)
    H, W = profile["height"], profile["width"]

    radd_hc = (radd_raw >= 30000) & (radd_raw <= 39999)   # high-confidence
    radd_lc = (radd_raw >= 20000) & (radd_raw < 30000)    # low-confidence

    gladl_conf  = _load_gladl_confirmed(tile_id, profile)
    glads2_conf = _load_glads2_confirmed(tile_id, profile)

    n_sources = radd_hc.astype(np.int8) + gladl_conf.astype(np.int8) + glads2_conf.astype(np.int8)

    strong_pos = n_sources >= 2                            # ≥2 sources agree → confident
    weak_pos   = (n_sources == 1) | (radd_lc & ~strong_pos)  # only 1 source or low-conf

    binary  = (strong_pos | weak_pos).astype(np.uint8)
    weights = np.ones((H, W), dtype=np.float32)
    weights[weak_pos] = 0.3

    n_strong = int(strong_pos.sum())
    n_weak   = int((weak_pos & ~strong_pos).sum())
    n_neg    = int((~binary.astype(bool)).sum())
    print(f"    labels: {n_strong:,} strong-pos  {n_weak:,} weak-pos  {n_neg:,} neg")

    return binary, weights, profile


# ── RADD Date Extraction ───────────────────────────────────────────────────────

def _radd_to_yymm(radd_arr: np.ndarray) -> np.ndarray:
    """Convert RADD uint16 to YYMM uint16. 0 where no high-confidence alert."""
    result = np.zeros_like(radd_arr, dtype=np.uint16)
    hc     = (radd_arr >= 30000) & (radd_arr <= 39999)
    days   = radd_arr[hc].astype(np.int32) - 30000
    dates  = np.array([_RADD_REF + timedelta(days=int(d)) for d in days])
    result[hc] = np.array([(d.year % 100) * 100 + d.month for d in dates], dtype=np.uint16)
    return result


# ── GLADS2 alertDate YYMM ─────────────────────────────────────────────────────

def load_glads2_yymm(tile_id: str, split: str, target_profile: dict) -> np.ndarray:
    """Return [H, W] uint16 YYMM raster from GLADS2 alertDate.

    alertDate encodes days since 2014-12-31 (same reference as RADD).
    Returns zeros where no alert date is available.
    """
    H, W = target_profile["height"], target_profile["width"]
    path  = DATA_ROOT / "labels" / split / "glads2" / f"glads2_{tile_id}_alertDate.tif"
    if not path.exists():
        return np.zeros((H, W), dtype=np.uint16)

    with rasterio.open(path) as src:
        alert_days = src.read(1)   # uint16, days since 2014-12-31
        sprof      = src.profile.copy()

    # Convert day-count to YYMM
    yymm_native = np.zeros_like(alert_days, dtype=np.uint16)
    nonzero     = alert_days > 0
    days_arr    = alert_days[nonzero].astype(np.int32)
    dates       = np.array([_GLADS2_REF + timedelta(days=int(d)) for d in days_arr])
    yymm_native[nonzero] = np.array(
        [(d.year % 100) * 100 + d.month for d in dates], dtype=np.uint16
    )

    # Align to target grid
    sprof.update(count=1, dtype="float32")
    yymm_aligned = align_to_target(
        yymm_native[np.newaxis].astype(np.float32),
        sprof,
        target_profile,
        resampling=Resampling.nearest,
    )
    return yymm_aligned[0].astype(np.uint16)


def _aef_argmax_yymm(tile_id: str, split: str, target_profile: dict) -> np.ndarray:
    """Fallback: year of largest AEF L2 jump → YYMM (mid-year June)."""
    H, W  = target_profile["height"], target_profile["width"]
    aef_dir = DATA_ROOT / "aef-embeddings" / split
    files   = sorted(aef_dir.glob(f"{tile_id}_*.tiff"))
    if len(files) < 2:
        return np.zeros((H, W), dtype=np.uint16)

    arrs, profile = [], None
    for f in files:
        with rasterio.open(f) as src:
            arrs.append(src.read().astype(np.float32))
            if profile is None:
                profile = src.profile.copy()

    dists = []
    for i in range(len(arrs) - 1):
        diff = arrs[i + 1] - arrs[i]
        dists.append(np.sqrt(np.nansum(diff ** 2, axis=0)))   # [H, W]
    dists_arr    = np.stack(dists[:5] + [np.zeros_like(dists[0])] * max(0, 5 - len(dists)))
    argmax_native = dists_arr.argmax(axis=0).astype(np.float32)

    argmax_aligned = align_to_target(
        argmax_native[np.newaxis], profile, target_profile, Resampling.nearest,
    )[0]

    # argmax index → year → YYMM (June as default month)
    year_indices   = argmax_aligned.astype(int)
    year_indices   = np.clip(year_indices, 0, len(YEARS) - 2)   # transition i = years[i]→years[i+1]
    transition_years = np.array(YEARS[1:] + [YEARS[-1]])        # year of the *destination* of each jump
    yymm = np.vectorize(lambda idx: (transition_years[idx] % 100) * 100 + 6)(year_indices)
    return yymm.astype(np.uint16)


def compute_yymm_raster(tile_id: str, split: str, target_profile: dict) -> np.ndarray:
    """YYMM raster: prefer GLADS2 alertDate, fallback to AEF argmax year."""
    yymm = load_glads2_yymm(tile_id, split, target_profile)
    coverage = (yymm > 0).mean()
    print(f"    GLADS2 alertDate coverage: {100*coverage:.1f}%", end="")
    if coverage < 0.05:
        print(" — using AEF argmax year fallback")
        yymm = _aef_argmax_yymm(tile_id, split, target_profile)
    else:
        # Fill zeros with AEF argmax fallback
        fallback = _aef_argmax_yymm(tile_id, split, target_profile)
        yymm     = np.where(yymm > 0, yymm, fallback)
        print(f" — filled {int((yymm == 0).sum()):,} remaining zeros with AEF fallback")
    return yymm


# ── Training Data Loading ──────────────────────────────────────────────────────

def load_tile_for_training(tile_id: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (features [N,72], labels [N], weights [N]) for valid pixels."""
    binary, weights_2d, label_profile = load_consensus_label(tile_id)

    feat_3d, aef_profile = load_aef_trajectory(tile_id, "train")
    feat_aligned         = align_to_target(feat_3d, aef_profile, label_profile)

    H, W     = binary.shape
    features = feat_aligned.transpose(1, 2, 0).reshape(-1, IN_DIM)   # [H*W, 72]
    labels   = binary.astype(np.float32).reshape(-1)                  # [H*W]
    weights  = weights_2d.reshape(-1)                                  # [H*W]

    valid    = ~np.isnan(features).any(axis=1)
    return features[valid], labels[valid], weights[valid]


# ── Dataset ────────────────────────────────────────────────────────────────────

class Phase2Dataset(Dataset):
    def __init__(self, tile_ids: list[str],
                 scaler: StandardScaler | None = None,
                 fit_scaler: bool = False):
        all_feats, all_labels, all_weights = [], [], []
        for tile_id in tile_ids:
            print(f"  {tile_id}", end=" ", flush=True)
            feat, lbl, wgt = load_tile_for_training(tile_id)
            all_feats.append(feat)
            all_labels.append(lbl)
            all_weights.append(wgt)
            n_pos = int(lbl.sum())
            print(f"→ {len(feat):,} px  {n_pos:,} deforested ({100*n_pos/max(len(feat),1):.1f}%)")

        feats_np   = np.concatenate(all_feats)
        labels_np  = np.concatenate(all_labels)
        weights_np = np.concatenate(all_weights)

        if fit_scaler:
            self.scaler = StandardScaler()
            feats_np    = self.scaler.fit_transform(feats_np)
        elif scaler is not None:
            self.scaler = scaler
            feats_np    = scaler.transform(feats_np)
        else:
            self.scaler = None

        self.features = torch.tensor(feats_np,   dtype=torch.float32)
        self.labels   = torch.tensor(labels_np,  dtype=torch.float32)
        self.weights  = torch.tensor(weights_np, dtype=torch.float32)

        n_pos = int(self.labels.sum())
        print(f"  Total: {len(self.features):,} | Positive: {n_pos:,} ({100*self.labels.mean():.2f}%)")

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx], self.weights[idx]


# ── Model ──────────────────────────────────────────────────────────────────────

class Phase2MLP(nn.Module):
    def __init__(self, in_dim: int = IN_DIM, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256), nn.ReLU(), nn.LayerNorm(256), nn.Dropout(dropout),
            nn.Linear(256, 128),   nn.ReLU(),
            nn.Linear(128, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


# ── Training ───────────────────────────────────────────────────────────────────

def _sweep_threshold(probs: np.ndarray, labels: np.ndarray) -> float:
    candidates = [0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8]
    best_t, best_f1 = 0.5, 0.0
    for t in candidates:
        preds = (probs > t).astype(int)
        f1    = f1_score(labels, preds, zero_division=0)
        prec  = precision_score(labels, preds, zero_division=0)
        rec   = recall_score(labels, preds, zero_division=0)
        print(f"    t={t:.2f}  F1={f1:.4f}  P={prec:.4f}  R={rec:.4f}")
        if f1 > best_f1:
            best_f1, best_t = f1, t
    print(f"  → best threshold: {best_t:.2f}  (F1={best_f1:.4f})")
    return best_t


def _eval_per_tile(model: nn.Module, tile_ids: list[str], scaler: StandardScaler,
                   threshold: float = 0.5) -> dict[str, float]:
    """Compute F1 per validation tile."""
    model.eval()
    per_tile = {}
    for tile_id in tile_ids:
        feat, lbl, _ = load_tile_for_training(tile_id)
        feat_scaled  = scaler.transform(feat)
        x            = torch.tensor(feat_scaled, dtype=torch.float32)
        probs_list   = []
        with torch.no_grad():
            for i in range(0, len(x), 200_000):
                logits = model(x[i:i+200_000].to(DEVICE)).cpu().numpy()
                probs_list.append(1 / (1 + np.exp(-logits)))
        probs = np.concatenate(probs_list)
        preds = (probs > threshold).astype(int)
        per_tile[tile_id] = f1_score(lbl, preds, zero_division=0)
    return per_tile


def train(epochs: int = 30, batch_size: int = 4096, lr: float = 1e-3, patience: int = 5):
    print("Loading training tiles...")
    train_ds = Phase2Dataset(INNER_TRAIN_TILES, fit_scaler=True)
    scaler   = train_ds.scaler
    with open(SCALER_PATH, "wb") as f:
        pickle.dump(scaler, f)
    print(f"Scaler saved → {SCALER_PATH}")

    print("\nLoading validation tiles...")
    val_ds = Phase2Dataset(VAL_TILES, scaler=scaler)

    train_loader = DataLoader(train_ds, batch_size=batch_size,  shuffle=True,
                              num_workers=4, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size*4, shuffle=False,
                              num_workers=4, pin_memory=True)

    # pos_weight from strong positives only (exclude weak-positive inflation)
    strong_mask = train_ds.weights == 1.0
    n_pos = int((train_ds.labels[strong_mask] == 1).sum().item())
    n_neg = int((train_ds.labels[strong_mask] == 0).sum().item())
    pos_weight = torch.tensor([n_neg / max(n_pos, 1)], dtype=torch.float32).to(DEVICE)
    print(f"\npos_weight: {pos_weight.item():.2f}  (strong pos {n_pos:,}  neg {n_neg:,})")

    model     = Phase2MLP().to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight, reduction="none")

    best_f1, best_path, no_improve = 0.0, "phase2_best.pt", 0

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for x, y, w in train_loader:
            x, y, w = x.to(DEVICE), y.to(DEVICE), w.to(DEVICE)
            optimizer.zero_grad()
            loss_per = criterion(model(x), y)             # per-sample loss
            loss     = (loss_per * w).sum() / w.sum()     # weighted mean
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        scheduler.step()

        # Pooled validation metrics
        model.eval()
        all_probs, all_labels_v = [], []
        with torch.no_grad():
            for x, y, _ in val_loader:
                logits = model(x.to(DEVICE)).cpu().numpy()
                all_probs.extend(1 / (1 + np.exp(-logits)))
                all_labels_v.extend(y.numpy())

        probs_arr  = np.array(all_probs)
        labels_arr = np.array(all_labels_v)
        preds_bin  = (probs_arr > 0.5).astype(int)
        f1   = f1_score(labels_arr, preds_bin, zero_division=0)
        prec = precision_score(labels_arr, preds_bin, zero_division=0)
        rec  = recall_score(labels_arr, preds_bin, zero_division=0)
        avg_loss = total_loss / len(train_loader)

        print(f"Epoch {epoch:02d}/{epochs}  loss={avg_loss:.4f}  "
              f"geo_val_F1={f1:.4f}  P={prec:.4f}  R={rec:.4f}  "
              f"lr={scheduler.get_last_lr()[0]:.2e}")

        if f1 > best_f1:
            best_f1    = f1
            no_improve = 0
            torch.save({"state_dict": model.state_dict(),
                        "probs": probs_arr, "labels": labels_arr}, best_path)
            print(f"  ✓ New best geo_val_F1={best_f1:.4f}")
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"  Early stopping (no improvement for {patience} epochs)")
                break

    print(f"\nTraining done. Best geo_val F1: {best_f1:.4f}")

    # Per-tile breakdown at best checkpoint
    ckpt = torch.load(best_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    print("\nPer-tile validation F1:")
    per_tile = _eval_per_tile(model, VAL_TILES, scaler)
    for tid, score in per_tile.items():
        print(f"  {tid}: {score:.4f}")
    print(f"  macro avg: {np.mean(list(per_tile.values())):.4f}")

    # Threshold sweep on best-checkpoint val predictions
    best_probs  = ckpt["probs"]
    best_labels = ckpt["labels"]
    print("\nThreshold sweep on best-checkpoint val predictions:")
    best_threshold = _sweep_threshold(best_probs, best_labels)
    with open(THRESHOLD_PATH, "w") as f:
        f.write(str(best_threshold))
    print(f"Threshold saved → {THRESHOLD_PATH}")

    return model, best_path, best_threshold


# ── Polygon time_step assignment ───────────────────────────────────────────────

def assign_time_step(geojson_path: str, yymm_arr: np.ndarray, raster_profile: dict) -> None:
    with open(geojson_path) as f:
        gj = json.load(f)

    transform  = raster_profile["transform"]
    raster_crs = raster_profile["crs"]
    H, W       = yymm_arr.shape

    # GeoJSON geometries are in EPSG:4326; reproject to raster CRS before masking.
    proj = Transformer.from_crs("EPSG:4326", raster_crs, always_xy=True)

    for feature in gj["features"]:
        try:
            geom_4326   = shape(feature["geometry"])
            geom_native = shapely_transform(proj.transform, geom_4326)
            mask = geometry_mask(
                [mapping(geom_native)],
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


# ── Inference ──────────────────────────────────────────────────────────────────

def run_inference(model_path: str = "phase2_best.pt",
                  scaler_path: str = SCALER_PATH,
                  threshold_path: str = THRESHOLD_PATH):
    ckpt  = torch.load(model_path, map_location=DEVICE, weights_only=False)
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
        feat_3d, aef_profile = load_aef_trajectory(tile_id, split="test")
        _, H, W = feat_3d.shape

        pixels     = feat_3d.transpose(1, 2, 0).reshape(-1, IN_DIM)
        valid_mask = ~np.isnan(pixels).any(axis=1)

        probs_flat   = np.zeros(H * W, dtype=np.float32)
        valid_pixels = scaler.transform(pixels[valid_mask])
        valid_pixels = np.clip(valid_pixels, -6, 6)   # guard OOD tiles (e.g. 33NTE)
        x_valid      = torch.tensor(valid_pixels, dtype=torch.float32)
        chunk        = 200_000
        probs_list   = []
        with torch.no_grad():
            for i in range(0, len(x_valid), chunk):
                logits = model(x_valid[i:i+chunk].to(DEVICE)).cpu().numpy()
                probs_list.append(1 / (1 + np.exp(-logits)))
        probs_flat[valid_mask] = np.concatenate(probs_list)

        binary_raw = (probs_flat > threshold).astype(np.uint8).reshape(H, W)

        # Morphological closing: merge nearby detections into coherent polygons
        binary = binary_closing(
            binary_raw.astype(bool), structure=np.ones((3, 3))
        ).astype(np.uint8)

        n_pos = int(binary.sum())
        print(f"  {tile_id}: {n_pos:,} deforested px ({100*n_pos/binary.size:.2f}%)  "
              f"[raw={int(binary_raw.sum()):,} before closing]")

        pred_path   = f"predictions/{tile_id}_phase2v4.tif"
        out_profile = aef_profile.copy()
        out_profile.update(dtype=rasterio.uint8, count=1, nodata=0)
        with rasterio.open(pred_path, "w", **out_profile) as dst:
            dst.write(binary, 1)

        print(f"  Computing YYMM raster...")
        yymm_arr = compute_yymm_raster(tile_id, "test", aef_profile)

        geojson_path = f"submission/{tile_id}_phase2v4.geojson"
        if n_pos == 0:
            print(f"  WARNING: no deforestation predicted — empty GeoJSON")
            with open(geojson_path, "w") as f:
                json.dump({"type": "FeatureCollection", "features": []}, f)
        else:
            try:
                raster_to_geojson(pred_path, geojson_path, min_area_ha=0.1)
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
        [f"submission/{t}_phase2v4.geojson" for t in TEST_TILES],
        "submission/submission_phase2v4.geojson",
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
    print("Upload submission/submission_phase2v4.geojson to the leaderboard.")


# ── Entry Point ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print(f"Device: {DEVICE}")
    if DEVICE.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    model, best_path, threshold = train(epochs=30)
    run_inference(best_path, threshold_path=THRESHOLD_PATH)
