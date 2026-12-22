"""
evaluate.py — reproducible evaluation for the SAR flood mapping pipeline.

Reports, on pixels observed on BOTH dates (see preprocess.py):
  1. RF, random stratified pixel split          (matches train.py)
  2. RF, spatial block split                    (whole tiles held out)
  3. Label-rule reproduction                    (post < threshold AND pre >= threshold)
  4. RF using only the pre-event feature        (no access to the post-event image)
  5. Majority-class predictor

IMPORTANT: the labels are themselves a threshold rule on the post/pre images, which are
model inputs. Rows 1-3 therefore measure how well a model reproduces its own labels, NOT
accuracy against independent flood reference data. Row 4 shows the model has no skill
without the post-event image. Row 3 is the label definition, not a competing method.

Everything is seeded (random_state=42). Writes results/metrics.json.
"""

from pathlib import Path
import json
import numpy as np
import rasterio
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    precision_score, recall_score, f1_score, accuracy_score, confusion_matrix,
)

RANDOM_STATE = 42
WATER_THRESHOLD_DB = -16.0
N_BLOCKS = 16            # grid of N_BLOCKS x N_BLOCKS tiles over the full raster
TEST_FRACTION = 0.25     # fraction of (valid) tiles held out
RF_PARAMS = dict(n_estimators=50, max_depth=12, random_state=RANDOM_STATE, n_jobs=-1)


def read(path):
    with rasterio.open(path) as src:
        return src.read(1)


def load_data():
    """Load the 2-D rasters written by preprocess.py and rebuild the flat feature table."""
    p = Path("data/processed")
    pre = read(p / "pre_flood_processed.tif").astype(np.float32)
    post = read(p / "post_flood_processed.tif").astype(np.float32)
    flood = read(p / "flood_label_mask.tif").astype(np.uint8)
    valid = np.load(p / "valid_mask.npy")
    X = np.column_stack((pre[valid], post[valid], (post - pre)[valid]))
    y = flood[valid]
    return X, y, valid, pre.shape


def block_ids(shape, valid, n_blocks):
    """Tile id for every valid pixel. Ids are clamped so edge strips join the last tile."""
    h, w = shape
    bh, bw = int(np.ceil(h / n_blocks)), int(np.ceil(w / n_blocks))
    rows = np.minimum(np.arange(h) // bh, n_blocks - 1)
    cols = np.minimum(np.arange(w) // bw, n_blocks - 1)
    ids = rows[:, None] * n_blocks + cols[None, :]
    return ids[valid]


def spatial_block_split(shape, valid, n_blocks=N_BLOCKS, test_fraction=TEST_FRACTION):
    ids = block_ids(shape, valid, n_blocks)
    uniq = np.unique(ids)
    rng = np.random.default_rng(RANDOM_STATE)
    rng.shuffle(uniq)
    n_test = max(1, int(round(len(uniq) * test_fraction)))
    test_blocks = uniq[:n_test]
    is_test = np.isin(ids, test_blocks)
    return np.where(~is_test)[0], np.where(is_test)[0], len(uniq), n_test


def metrics_dict(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return {
        "precision_flood": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall_flood": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1_flood": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "confusion_matrix_[[TN,FP],[FN,TP]]": cm.tolist(),
        "n_errors": int(cm[0, 1] + cm[1, 0]),
        "n_test": int(len(y_true)),
    }


def fit_predict(X_tr, y_tr, X_te, cols=None):
    cols = cols if cols is not None else slice(None)
    rf = RandomForestClassifier(**RF_PARAMS).fit(X_tr[:, cols], y_tr)
    return rf, rf.predict(X_te[:, cols])


def main():
    X, y, valid, shape = load_data()
    n_total_raster = int(np.prod(shape))
    n_valid = int(len(y))
    n_flood = int(y.sum())

    results = {
        "random_state": RANDOM_STATE,
        "rf_params": {k: v for k, v in RF_PARAMS.items() if k != "n_jobs"},
        "water_threshold_db": WATER_THRESHOLD_DB,
        "label_definition": "flood = (post_VV < thr) AND NOT (pre_VV < thr); threshold-derived, not hand-labelled",
        "raster_shape": list(shape),
        "pixel_counts": {
            "raster_total": n_total_raster,
            "valid_both_dates": n_valid,
            "valid_fraction": n_valid / n_total_raster,
            "flooded": n_flood,
            "flooded_pct_of_valid": 100.0 * n_flood / n_valid,
        },
        "caveat": "Labels are a deterministic threshold function of two model inputs; "
                  "scores measure reproduction of the rule, not accuracy against reference data.",
    }

    print("=" * 66)
    print("SAR flood mapping - evaluation")
    print("=" * 66)
    print(f"Raster pixels          : {n_total_raster:,}")
    print(f"Valid on both dates    : {n_valid:,} ({100 * n_valid / n_total_raster:.1f}%)")
    print(f"Flooded (target)       : {n_flood:,} ({100 * n_flood / n_valid:.2f}% of valid)")

    # 1. random stratified split
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.3, random_state=RANDOM_STATE, stratify=y
    )
    rf_r, pred_r = fit_predict(X_tr, y_tr, X_te)
    m_random = metrics_dict(y_te, pred_r)
    results["random_split"] = {
        "train_size": int(len(y_tr)), "test_size": int(len(y_te)), "metrics": m_random,
        "feature_importances": dict(zip(["pre_VV", "post_VV", "difference"],
                                        map(float, rf_r.feature_importances_))),
    }

    # 2. spatial block split
    tr_idx, te_idx, n_tiles, n_test_tiles = spatial_block_split(shape, valid)
    rf_s, pred_s = fit_predict(X[tr_idx], y[tr_idx], X[te_idx])
    m_spatial = metrics_dict(y[te_idx], pred_s)
    results["spatial_split"] = {
        "n_blocks_grid": N_BLOCKS, "tiles_with_valid_pixels": int(n_tiles),
        "test_tiles": int(n_test_tiles),
        "train_size": int(len(tr_idx)), "test_size": int(len(te_idx)), "metrics": m_spatial,
        "feature_importances": dict(zip(["pre_VV", "post_VV", "difference"],
                                        map(float, rf_s.feature_importances_))),
    }

    # 3. label-rule reproduction on the spatial test set
    rule_pred = ((X[te_idx, 1] < WATER_THRESHOLD_DB) & (X[te_idx, 0] >= WATER_THRESHOLD_DB)).astype(np.uint8)
    m_rule = metrics_dict(y[te_idx], rule_pred)
    results["label_rule_reproduction"] = {"evaluated_on": "spatial_test_set", "metrics": m_rule,
                                          "note": "this is the label definition, not an independent baseline"}

    # 4. RF with only the pre-event feature (no post-event information)
    _, pred_pre = fit_predict(X[tr_idx], y[tr_idx], X[te_idx], cols=[0])
    m_pre = metrics_dict(y[te_idx], pred_pre)
    results["rf_pre_only_spatial"] = {"metrics": m_pre}

    # 5. majority class
    m_major = metrics_dict(y[te_idx], np.zeros(len(te_idx), dtype=np.uint8))
    results["majority_class_spatial"] = {"metrics": m_major}

    out = Path("results")
    out.mkdir(exist_ok=True)
    with open(out / "metrics.json", "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nSpatial split: {n_test_tiles} of {n_tiles} tiles held out "
          f"({len(tr_idx):,} train / {len(te_idx):,} test pixels)")
    head = f"{'Method':<36}{'Prec':>8}{'Rec':>8}{'F1':>8}{'Errors':>9}"
    print("\n" + head + "\n" + "-" * len(head))
    for name, m in [
        ("RF - random pixel split", m_random),
        ("RF - spatial block split", m_spatial),
        ("Label rule (= definition)", m_rule),
        ("RF - pre-event feature only", m_pre),
        ("Majority class", m_major),
    ]:
        print(f"{name:<36}{m['precision_flood']:>8.4f}{m['recall_flood']:>8.4f}"
              f"{m['f1_flood']:>8.4f}{m['n_errors']:>9,}")
    print(f"\nSaved -> {out / 'metrics.json'}")
    print("Caveat: scores measure reproduction of the threshold labels, not accuracy "
          "against independent flood reference data.")


if __name__ == "__main__":
    main()
