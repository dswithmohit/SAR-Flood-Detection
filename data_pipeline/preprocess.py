"""
preprocess.py — build features and labels from the pre/post Sentinel-1 VV composites.

Input  : data/raw/pre_flood.tif, data/raw/post_flood.tif  (dB, from Google Earth Engine
         COPERNICUS/S1_GRD, which is already radiometrically calibrated and
         terrain-corrected by the GRD processing chain).
Output : data/processed/  features, labels and label masks.

Labels (threshold-derived "pseudo ground truth", NOT hand-labelled reference data):
  water_post : post-event VV  <  threshold          (all water after the event)
  water_pre  : pre-event VV   <  threshold          (permanent / seasonal water)
  flood      : water_post AND NOT water_pre         (newly inundated pixels)

The model target (y_labels.npy) is the `flood` mask, so permanent rivers and lakes
are not counted as flooding.
"""

from pathlib import Path
import numpy as np
import rasterio


def load_geotiff(file_path):
    """Load first band of a GeoTIFF as float32 and return (data, profile)."""
    with rasterio.open(file_path) as src:
        data = src.read(1).astype(np.float32)
        profile = src.profile
    return data, profile


def simple_speckle_filter(data, kernel_size=3):
    """Basic mean filter for speckle reduction (not applied by default)."""
    from scipy.ndimage import uniform_filter
    return uniform_filter(data, size=kernel_size, mode="reflect")


def make_labels(pre, post, threshold_db=-16.0):
    """Return (flood, water_post, water_pre) as uint8 masks."""
    water_post = post < threshold_db
    water_pre = pre < threshold_db
    flood = water_post & ~water_pre
    return flood.astype(np.uint8), water_post.astype(np.uint8), water_pre.astype(np.uint8)


def write_mask(path, array, profile):
    prof = profile.copy()
    prof.update(dtype="uint8", count=1, nodata=None)
    with rasterio.open(path, "w", **prof) as dst:
        dst.write(array, 1)


def create_dataset(config=None):
    config = config or {}
    data_dir = Path("data")
    pre_path = data_dir / "raw" / "pre_flood.tif"
    post_path = data_dir / "raw" / "post_flood.tif"
    threshold_db = config.get("water_threshold_db", -16.0)

    print("Starting preprocessing for SAR flood mapping...")
    if not (pre_path.exists() and post_path.exists()):
        raise FileNotFoundError(f"Raw files not found. Expected:\n{pre_path}\n{post_path}")

    pre, profile = load_geotiff(pre_path)
    post, _ = load_geotiff(post_path)
    if pre.shape != post.shape:
        raise ValueError(f"Pre/post shapes differ: {pre.shape} vs {post.shape}")

    print(f"Image shape: {pre.shape} | pre range [{np.nanmin(pre):.2f}, {np.nanmax(pre):.2f}] dB")

    if config.get("speckle_filter", False):
        pre = simple_speckle_filter(pre)
        post = simple_speckle_filter(post)

    difference = post - pre
    flood, water_post, water_pre = make_labels(pre, post, threshold_db)

    # Google Earth Engine exports masked (no-acquisition) pixels as exactly 0.0.
    # A real SAR backscatter value is never exactly 0 dB, so treat 0 as "no data".
    valid_2d = np.isfinite(pre) & np.isfinite(post) & (pre != 0) & (post != 0)
    valid = valid_2d.ravel()
    coverage = valid_2d.mean()
    print(f"Valid (both dates observed): {valid.sum():,} of {valid.size:,} pixels ({coverage*100:.1f}%)")
    if coverage < 0.5:
        print("WARNING: less than half of the area has data on both dates. "
              "Widen the acquisition windows in download_s1.py so more Sentinel-1 tracks overlap the AOI.")
    # Labels are only defined where both dates were observed.
    flood = flood * valid_2d
    water_post = water_post * valid_2d
    water_pre = water_pre * valid_2d
    X = np.column_stack((pre.ravel()[valid], post.ravel()[valid], difference.ravel()[valid]))
    y = flood.ravel()[valid]

    out = data_dir / "processed"
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "X_features.npy", X)
    np.save(out / "y_labels.npy", y)
    np.save(out / "valid_mask.npy", valid_2d)

    write_mask(out / "flood_label_mask.tif", flood, profile)
    write_mask(out / "water_post_mask.tif", water_post, profile)
    write_mask(out / "water_pre_mask.tif", water_pre, profile)

    fprof = profile.copy()
    fprof.update(dtype="float32", count=1, nodata=None)
    with rasterio.open(out / "pre_flood_processed.tif", "w", **fprof) as dst:
        dst.write(pre, 1)
    with rasterio.open(out / "post_flood_processed.tif", "w", **fprof) as dst:
        dst.write(post, 1)

    n = int(valid.sum())
    print("Preprocessing complete.")
    print(f"  Valid pixels            : {n:,}")
    print(f"  Water after event       : {int(water_post.sum()):,} ({water_post.sum()/n*100:.2f}% of valid)")
    print(f"  Water before event      : {int(water_pre.sum()):,} ({water_pre.sum()/n*100:.2f}% of valid)")
    print(f"  Newly flooded (target)  : {int(y.sum()):,} ({y.mean()*100:.2f}% of valid)")
    print(f"  Saved to                : {out}")


if __name__ == "__main__":
    create_dataset()
