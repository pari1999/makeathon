"""Phase 1 — MLP on AEF embeddings only. Run this to get on the leaderboard."""

import json
import os
from pathlib import Path

import numpy as np
import rasterio
import torch
import torch.nn as nn
import torch.optim as optim
from rasterio.warp import Resampling, reproject
from sklearn.metrics import f1_score, classification_report
from torch.utils.data import DataLoader, Dataset, random_split

from submission_utils import raster_to_geojson

DATA_ROOT = Path("data/makeathon-challenge")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

TRAIN_TILES = [
    "18NWG_6_6", "18NWH_1_4", "18NWJ_8_9", "18NWM_9_4",
    "18NXH_6_8", "18NXJ_7_6", "18NYH_9_9", "19NBD_4_4",
    "47QMB_0_8", "47QQV_2_4", "48PUT_0_8", "48PWV_7_8",
    "48PXC_7_7", "48PYB_3_6", "48QVE_3_0", "48QWD_2_2",
]
TEST_TILES = ["18NVJ_1_6", "18NYH_2_1", "33NTE_5_1", "47QMA_6_2", "48PWA_0_6"]


# ── Data loading ──────────────────────────────────────────────────────────────

def load_aef(tile_id: str, split: str = "train") -> tuple[np.ndarray, dict]:
    """Load and average AEF embeddings across all years.
    Returns (arr [64, H, W] float32, profile).
    """
    aef_dir = DATA_ROOT / "aef-embeddings" / split
    year_files = sorted(aef_dir.glob(f"{tile_id}_*.tiff"))
    assert year_files, f"No AEF files for {tile_id} in {split}"

    arrays = []
    profile = None
    for f in year_files:
        with rasterio.open(f) as src:
            arrays.append(src.read().astype(np.float32))  # [64, H, W]
            if profile is None:
                profile = src.profile.copy()

    avg = np.nanmean(arrays, axis=0)  # [64, H, W] — NaN-safe mean
    return avg, profile


def load_label(tile_id: str) -> tuple[np.ndarray, dict]:
    """Load RADD high-confidence deforestation label (available for all 16 tiles).
    RADD encoding: 0=no alert, 2XXXX=low confidence, 3XXXX=high confidence.
    Returns binary [H, W] uint8: 1 = high-confidence deforestation.
    """
    path = DATA_ROOT / "labels" / "train" / "radd" / f"radd_{tile_id}_labels.tif"
    with rasterio.open(path) as src:
        arr = src.read(1)  # uint16
        profile = src.profile.copy()
    # High confidence: leading digit = 3, i.e. value in [30000, 39999]
    binary = ((arr >= 30000) & (arr <= 39999)).astype(np.uint8)
    return binary, profile


def align_aef_to_label(aef_arr, aef_profile, label_profile) -> np.ndarray:
    """Reproject AEF [64, H_aef, W_aef] to the label grid [64, H_lbl, W_lbl]."""
    H = label_profile["height"]
    W = label_profile["width"]
    dest = np.zeros((64, H, W), dtype=np.float32)
    reproject(
        source=aef_arr,
        destination=dest,
        src_transform=aef_profile["transform"],
        src_crs=aef_profile["crs"],
        dst_transform=label_profile["transform"],
        dst_crs=label_profile["crs"],
        resampling=Resampling.bilinear,
    )
    return dest  # [64, H_lbl, W_lbl]


def load_tile_for_training(tile_id: str):
    """Load one train tile → (features [N, 64], labels [N]) with valid pixels only."""
    aef_arr, aef_profile = load_aef(tile_id, split="train")
    label_arr, label_profile = load_label(tile_id)

    aef_aligned = align_aef_to_label(aef_arr, aef_profile, label_profile)
    # [64, H, W] → [H*W, 64]
    H, W = label_arr.shape
    features = aef_aligned.transpose(1, 2, 0).reshape(-1, 64)  # [H*W, 64]

    # label_arr is already binary (0/1) from RADD high-confidence decode
    binary_label = label_arr.astype(np.float32).reshape(-1)  # [H*W]

    # Mask: valid where AEF has no NaN
    valid_mask = ~np.isnan(features).any(axis=1)  # [H*W]

    features = features[valid_mask]
    binary_label = binary_label[valid_mask]
    return features, binary_label


# ── Dataset ───────────────────────────────────────────────────────────────────

class AEFDataset(Dataset):
    def __init__(self, tile_ids: list[str]):
        print("Loading training tiles...")
        all_features, all_labels = [], []
        for tile_id in tile_ids:
            print(f"  {tile_id}", end=" ")
            feat, lbl = load_tile_for_training(tile_id)
            all_features.append(feat)
            all_labels.append(lbl)
            n_pos = int(lbl.sum())
            print(f"→ {len(feat):,} pixels, {n_pos:,} deforested ({100*n_pos/len(feat):.1f}%)")

        self.features = torch.tensor(np.concatenate(all_features), dtype=torch.float32)
        self.labels = torch.tensor(np.concatenate(all_labels), dtype=torch.float32)
        print(f"\nTotal: {len(self.features):,} pixels | "
              f"Positive: {int(self.labels.sum()):,} ({100*self.labels.mean():.2f}%)")

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]


# ── Model ─────────────────────────────────────────────────────────────────────

class Phase1MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(64, 128), nn.ReLU(), nn.LayerNorm(128),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


# ── Training ──────────────────────────────────────────────────────────────────

def train(epochs: int = 30, batch_size: int = 4096, lr: float = 1e-3):
    dataset = AEFDataset(TRAIN_TILES)

    n_val = max(1, int(0.15 * len(dataset)))
    n_train = len(dataset) - n_val
    train_ds, val_ds = random_split(dataset, [n_train, n_val])

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size * 4, shuffle=False,
                            num_workers=4, pin_memory=True)

    # Class weighting to handle severe imbalance
    n_pos = int(dataset.labels.sum().item())
    n_neg = len(dataset) - n_pos
    pos_weight = torch.tensor([n_neg / max(n_pos, 1)], dtype=torch.float32).to(DEVICE)
    print(f"\nClass weight — pos_weight: {pos_weight.item():.2f}")

    model = Phase1MLP().to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    best_f1 = 0.0
    best_path = "phase1_best.pt"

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

        # Validation
        model.eval()
        all_preds, all_labels = [], []
        with torch.no_grad():
            for x, y in val_loader:
                logits = model(x.to(DEVICE)).cpu().numpy()
                probs = 1 / (1 + np.exp(-logits))  # sigmoid
                all_preds.extend(probs)
                all_labels.extend(y.numpy())

        preds_bin = (np.array(all_preds) > 0.5).astype(int)
        f1 = f1_score(all_labels, preds_bin, zero_division=0)
        avg_loss = total_loss / len(train_loader)

        print(f"Epoch {epoch:02d}/{epochs}  loss={avg_loss:.4f}  val_F1={f1:.4f}  "
              f"lr={scheduler.get_last_lr()[0]:.2e}")

        if f1 > best_f1:
            best_f1 = f1
            torch.save(model.state_dict(), best_path)
            print(f"  ✓ New best F1={best_f1:.4f}, saved {best_path}")

    print(f"\nTraining done. Best val F1: {best_f1:.4f}")
    return model, best_path


# ── Inference ─────────────────────────────────────────────────────────────────

def run_inference(model_path: str = "phase1_best.pt", threshold: float = 0.5):
    model = Phase1MLP().to(DEVICE)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.eval()

    os.makedirs("predictions", exist_ok=True)
    os.makedirs("submission", exist_ok=True)

    for tile_id in TEST_TILES:
        print(f"Inferring {tile_id}...")
        aef_arr, aef_profile = load_aef(tile_id, split="test")
        C, H, W = aef_arr.shape

        pixels = aef_arr.transpose(1, 2, 0).reshape(-1, 64)  # [H*W, 64]
        valid_mask = ~np.isnan(pixels).any(axis=1)

        probs_flat = np.zeros(H * W, dtype=np.float32)

        # Process in chunks
        x_valid = torch.tensor(pixels[valid_mask], dtype=torch.float32)
        chunk = 200_000
        probs_valid = []
        with torch.no_grad():
            for i in range(0, len(x_valid), chunk):
                logits = model(x_valid[i:i+chunk].to(DEVICE)).cpu().numpy()
                probs_valid.append(1 / (1 + np.exp(-logits)))
        probs_valid = np.concatenate(probs_valid)
        probs_flat[valid_mask] = probs_valid

        binary = (probs_flat > threshold).astype(np.uint8).reshape(H, W)

        # Save GeoTIFF at AEF resolution
        pred_path = f"predictions/{tile_id}.tif"
        out_profile = aef_profile.copy()
        out_profile.update(dtype=rasterio.uint8, count=1, nodata=0)
        with rasterio.open(pred_path, "w", **out_profile) as dst:
            dst.write(binary, 1)

        # Convert to GeoJSON
        geojson_path = f"submission/{tile_id}.geojson"
        n_pos = binary.sum()
        print(f"  {tile_id}: {n_pos:,} deforested pixels ({100*n_pos/binary.size:.2f}%)")

        if n_pos == 0:
            print(f"  WARNING: No deforestation predicted — writing empty GeoJSON")
            with open(geojson_path, "w") as f:
                json.dump({"type": "FeatureCollection", "features": []}, f)
        else:
            try:
                raster_to_geojson(pred_path, geojson_path)
                print(f"  Saved → {geojson_path}")
            except ValueError as e:
                print(f"  raster_to_geojson failed ({e}) — writing empty GeoJSON")
                with open(geojson_path, "w") as f:
                    json.dump({"type": "FeatureCollection", "features": []}, f)

    print(f"\nSubmission files in: submission/")
    print("Upload each .geojson to the leaderboard.")


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print(f"Device: {DEVICE}")
    if DEVICE.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    model, best_path = train(epochs=30)
    run_inference(best_path)
