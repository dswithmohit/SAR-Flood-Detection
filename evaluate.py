"""
evaluate.py — Reproducible evaluation for SAR Flood Detection

Loads the same features/labels as the training pipeline, evaluates:
  1. Random stratified pixel split (matches models/train.py)
  2. Spatial block split (hold out entire tiles)
  3. Threshold baseline (-16 dB on post-flood VV)

Saves results/metrics.json and prints a short summary table.
Uses fixed random_state=42 everywhere.
"""

from pathlib import Path
import json
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    confusion_matrix,
    classification_report,
)

RANDOM_STATE = 42
WATER_THRESHOLD_DB = -16.0
RF_PARAMS = dict(n_estimators=50, max_depth=12, random_state=RANDOM_STATE, n_jobs=-1)


def load_flattened():
    """Load the same arrays used by models/train.py."""
    data_dir = Path("data/processed")
    X = np.load(data_dir / "X_features.npy")
    y = np.load(data_dir / "y_labels.npy")
    return X, y


def load_2d_if_available():
    """
    Prefer 2D GeoTIFFs so a spatial block split is possible.
    Returns (pre, post, labels_2d, profile) or (None, None, None, None).
    """
    processed = Path("data/processed")
    raw = Path("data/raw")

    candidates = [
        (processed / "pre_flood_processed.tif", processed / "post_flood_processed.tif", processed / "flood_label_mask.tif"),
        (raw / "pre_flood.tif", raw / "post_flood.tif", None),
    ]

    try:
        import rasterio
    except ImportError:
        return None, None, None, None

    for pre_path, post_path, label_path in candidates:
        if pre_path.exists() and post_path.exists():
            with rasterio.open(pre_path) as src:
                pre = src.read(1).astype(np.float32)
                profile = src.profile
            with rasterio.open(post_path) as src:
                post = src.read(1).astype(np.float32)

            if label_path is not None and label_path.exists():
                with rasterio.open(label_path) as src:
                    labels_2d = src.read(1).astype(np.uint8)
            else:
                labels_2d = (post < WATER_THRESHOLD_DB).astype(np.uint8)

            return pre, post, labels_2d, profile

    return None, None, None, None


def build_features_from_2d(pre, post, labels_2d):
    """Mirror preprocess.py feature construction and valid-pixel mask."""
    difference = post - pre
    X_pre = pre.flatten()
    X_post = post.flatten()
    X_diff = difference.flatten()
    y = labels_2d.flatten()

    valid_mask = (
        ~np.isnan(X_pre)
        & ~np.isnan(X_post)
        & ~np.isinf(X_pre)
        & ~np.isinf(X_post)
    )

    X = np.column_stack((X_pre[valid_mask], X_post[valid_mask], X_diff[valid_mask]))
    y = y[valid_mask]
    return X, y, valid_mask, pre.shape


def spatial_block_split(shape, valid_mask, test_fraction=0.25, n_blocks=8, seed=RANDOM_STATE):
    """
    Divide the scene into an n_blocks x n_blocks grid.
    Hold out entire blocks (~test_fraction of valid pixels) for testing.
    Returns boolean train_mask and test_mask over the flattened valid pixels.
    """
    h, w = shape
    rng = np.random.default_rng(seed)

    # Block id for every pixel in the full raster
    block_h = max(1, h // n_blocks)
    block_w = max(1, w // n_blocks)
    row_ids = np.arange(h) // block_h
    col_ids = np.arange(w) // block_w
    block_id = (row_ids[:, None] * n_blocks + col_ids[None, :]).ravel()

    # Only consider valid pixels
    valid_block_ids = block_id[valid_mask]
    unique_blocks = np.unique(valid_block_ids)

    # Shuffle blocks and pick a subset for test
    rng.shuffle(unique_blocks)
    n_test_blocks = max(1, int(round(len(unique_blocks) * test_fraction)))
    test_blocks = set(unique_blocks[:n_test_blocks].tolist())

    is_test = np.array([b in test_blocks for b in valid_block_ids])
    train_idx = np.where(~is_test)[0]
    test_idx = np.where(is_test)[0]
    return train_idx, test_idx


def metrics_dict(y_true, y_pred, label="water"):
    """Precision / recall / F1 for the water class (positive label = 1)."""
    return {
        "precision_water": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall_water": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1_water": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def train_and_score(X_train, y_train, X_test, y_test):
    rf = RandomForestClassifier(**RF_PARAMS)
    rf.fit(X_train, y_train)
    pred = rf.predict(X_test)
    return metrics_dict(y_test, pred), rf


def main():
    results = {
        "random_state": RANDOM_STATE,
        "rf_params": {k: v for k, v in RF_PARAMS.items() if k != "n_jobs"},
        "water_threshold_db": WATER_THRESHOLD_DB,
    }

    print("=" * 60)
    print("SAR Flood Detection — Evaluation")
    print("=" * 60)

    # ------------------------------------------------------------------
    # Load data (prefer 2D for spatial split)
    # ------------------------------------------------------------------
    pre, post, labels_2d, _ = load_2d_if_available()

    if pre is not None:
        print("Loaded 2D GeoTIFFs (spatial split possible).")
        X, y, valid_mask, shape = build_features_from_2d(pre, post, labels_2d)
        results["source"] = "2d_geotiff"
        results["image_shape"] = list(shape)
    else:
        print("2D GeoTIFFs not found — falling back to flattened .npy files.")
        print("Spatial block split will be skipped.")
        X, y = load_flattened()
        valid_mask = None
        shape = None
        results["source"] = "flattened_npy"

    total_pixels = int(len(y))
    n_water = int(y.sum())
    n_land = total_pixels - n_water
    water_pct = 100.0 * n_water / total_pixels if total_pixels else 0.0

    print(f"\nExact pixel counts")
    print(f"  Total valid pixels : {total_pixels:,}")
    print(f"  Water pixels       : {n_water:,} ({water_pct:.4f}%)")
    print(f"  Land pixels        : {n_land:,}")

    results["pixel_counts"] = {
        "total_valid": total_pixels,
        "water": n_water,
        "land": n_land,
        "water_pct": water_pct,
    }

    # ------------------------------------------------------------------
    # 1. Random stratified pixel split (identical settings to train.py)
    # ------------------------------------------------------------------
    print("\n--- Random stratified pixel split ---")
    X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(
        X, y, test_size=0.3, train_size=0.1, random_state=RANDOM_STATE, stratify=y
    )
    print(f"  Train size : {len(y_train_r):,}")
    print(f"  Test size  : {len(y_test_r):,}")

    metrics_random, rf_random = train_and_score(X_train_r, y_train_r, X_test_r, y_test_r)
    print(classification_report(y_test_r, rf_random.predict(X_test_r), target_names=["Land", "Water"]))

    results["random_split"] = {
        "train_size": int(len(y_train_r)),
        "test_size": int(len(y_test_r)),
        "train_size_fraction": 0.1,
        "test_size_fraction": 0.3,
        "metrics": metrics_random,
        "feature_importances": {
            "Pre-Flood (VV)": float(rf_random.feature_importances_[0]),
            "Post-Flood (VV)": float(rf_random.feature_importances_[1]),
            "Difference": float(rf_random.feature_importances_[2]),
        },
    }

    # ------------------------------------------------------------------
    # 2. Spatial block split
    # ------------------------------------------------------------------
    if shape is not None and valid_mask is not None:
        print("\n--- Spatial block split ---")
        train_idx, test_idx = spatial_block_split(
            shape, valid_mask, test_fraction=0.25, n_blocks=8, seed=RANDOM_STATE
        )

        # Subsample training set for speed (keep ~same absolute size as random train)
        # while still training only on non-test blocks
        rng = np.random.default_rng(RANDOM_STATE)
        max_train = len(y_train_r)
        if len(train_idx) > max_train:
            train_idx = rng.choice(train_idx, size=max_train, replace=False)

        X_train_s = X[train_idx]
        y_train_s = y[train_idx]
        X_test_s = X[test_idx]
        y_test_s = y[test_idx]

        print(f"  Train size : {len(y_train_s):,}")
        print(f"  Test size  : {len(y_test_s):,}")

        metrics_spatial, rf_spatial = train_and_score(
            X_train_s, y_train_s, X_test_s, y_test_s
        )
        print(classification_report(y_test_s, rf_spatial.predict(X_test_s), target_names=["Land", "Water"]))

        results["spatial_split"] = {
            "train_size": int(len(y_train_s)),
            "test_size": int(len(y_test_s)),
            "n_blocks": 8,
            "test_fraction_target": 0.25,
            "metrics": metrics_spatial,
            "feature_importances": {
                "Pre-Flood (VV)": float(rf_spatial.feature_importances_[0]),
                "Post-Flood (VV)": float(rf_spatial.feature_importances_[1]),
                "Difference": float(rf_spatial.feature_importances_[2]),
            },
        }
    else:
        print("\n--- Spatial block split ---")
        print("  Skipped (2D arrays not available).")
        results["spatial_split"] = None

    # ------------------------------------------------------------------
    # 3. Threshold baseline (-16 dB on post-flood VV = feature index 1)
    # ------------------------------------------------------------------
    print("\n--- Threshold baseline (post-flood VV < -16 dB) ---")
    # Evaluate on the same random-split test set for a direct comparison
    post_test = X_test_r[:, 1]
    baseline_pred = (post_test < WATER_THRESHOLD_DB).astype(np.uint8)
    metrics_baseline = metrics_dict(y_test_r, baseline_pred)
    print(classification_report(y_test_r, baseline_pred, target_names=["Land", "Water"]))

    results["threshold_baseline"] = {
        "rule": f"post_flood_VV < {WATER_THRESHOLD_DB}",
        "evaluated_on": "random_split_test_set",
        "metrics": metrics_baseline,
    }

    # ------------------------------------------------------------------
    # Save and print summary table
    # ------------------------------------------------------------------
    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "metrics.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved → {out_path}")

    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)
    header = f"{'Method':<28} {'Prec':>7} {'Rec':>7} {'F1':>7} {'Acc':>7}"
    print(header)
    print("-" * len(header))

    def row(name, m):
        print(
            f"{name:<28} "
            f"{m['precision_water']:>7.4f} "
            f"{m['recall_water']:>7.4f} "
            f"{m['f1_water']:>7.4f} "
            f"{m['accuracy']:>7.4f}"
        )

    row("RF — random pixel split", metrics_random)
    if results["spatial_split"] is not None:
        row("RF — spatial block split", metrics_spatial)
    row("Threshold baseline (-16 dB)", metrics_baseline)
    print()


if __name__ == "__main__":
    main()
