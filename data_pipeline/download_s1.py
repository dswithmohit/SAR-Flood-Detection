"""
download_s1.py — download pre/post-event Sentinel-1 VV composites from Google Earth Engine.

Usage:
    python download_s1.py                      # default event preset
    python download_s1.py --event jun2024_sylhet
    EE_PROJECT=my-gcp-project python download_s1.py

COPERNICUS/S1_GRD is already radiometrically calibrated and terrain-corrected by the GRD
processing chain, and values are in dB. This script does not add further calibration.

Coverage note: a single 10-day window can contain only one Sentinel-1 track, which covered
just ~15% of the AOI in the first version of this project. The windows below are wider
(about two repeat cycles) so that adjacent tracks overlap the AOI. Check the coverage
printed by preprocess.py after downloading.
"""

import argparse
import os

import ee
import geemap

# AOI: [min_lon, min_lat, max_lon, max_lat], north-east Bangladesh (Sylhet region)
AOI_BBOX = [91.3, 24.5, 92.2, 25.3]

EVENTS = {
    # Heavy rain + upstream inflow flash floods, mainly 20-25 Aug 2024 in eastern Bangladesh.
    "aug2024_east": {
        "pre": ("2024-05-01", "2024-05-20"),
        "post": ("2024-08-20", "2024-09-02"),
    },
    # Major flooding in the Sylhet region, around 17-25 June 2024.
    "jun2024_sylhet": {
        "pre": ("2024-05-01", "2024-05-20"),
        "post": ("2024-06-19", "2024-07-02"),
    },
}
NODATA_FILL = 0   # masked pixels are exported as 0.0; preprocess.py treats exact 0 as "no data"


def initialize_gee():
    project_id = os.environ.get("EE_PROJECT", "ee-mohit-flood")
    try:
        ee.Initialize(project=project_id)
        print("GEE initialised.")
    except Exception:
        print("GEE initialisation failed; trying authentication...")
        ee.Authenticate()
        ee.Initialize(project=project_id)


def get_sar_scene(aoi, start_date, end_date):
    """Median VV composite (dB) of Sentinel-1 IW descending-pass scenes over the AOI."""
    collection = (
        ee.ImageCollection("COPERNICUS/S1_GRD")
        .filterBounds(aoi)
        .filterDate(start_date, end_date)
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
        .filter(ee.Filter.eq("orbitProperties_pass", "DESCENDING"))
    )
    n = collection.size().getInfo()
    print(f"  {start_date} to {end_date}: {n} scenes")
    if n == 0:
        raise RuntimeError("No Sentinel-1 scenes found for this window.")
    return collection.select(["VV"]).median().unmask(NODATA_FILL)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--event", choices=list(EVENTS), default="aug2024_east")
    args = parser.parse_args()
    ev = EVENTS[args.event]

    initialize_gee()
    os.makedirs("data/raw", exist_ok=True)
    aoi = ee.Geometry.Rectangle(AOI_BBOX)

    print(f"Event preset: {args.event}")
    print("Pre-event composite:")
    pre = get_sar_scene(aoi, *ev["pre"])
    print("Post-event composite:")
    post = get_sar_scene(aoi, *ev["post"])

    params = {"scale": 40, "region": aoi, "file_per_band": False}
    print("Downloading pre-event GeoTIFF...")
    geemap.ee_export_image(pre, filename="data/raw/pre_flood.tif", **params)
    print("Downloading post-event GeoTIFF...")
    geemap.ee_export_image(post, filename="data/raw/post_flood.tif", **params)
    print("Done. Next: python preprocess.py (check the printed coverage).")


if __name__ == "__main__":
    main()
