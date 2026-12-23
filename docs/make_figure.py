"""Regenerate docs/flood_map.png from data/processed (run from the repo root after preprocess.py)."""
import numpy as np
import rasterio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

p = "data/processed/"
rd = lambda f: rasterio.open(p + f).read(1)
pre, post = rd("pre_flood_processed.tif"), rd("post_flood_processed.tif")
flood, water_pre = rd("flood_label_mask.tif"), rd("water_pre_mask.tif")
valid = np.load(p + "valid_mask.npy")

fig, ax = plt.subplots(1, 3, figsize=(15, 4.8))
ax[0].imshow(pre, cmap="gray", vmin=-25, vmax=0)
ax[0].set_title("Pre-event VV (May 2024, dB)")
ax[1].imshow(np.ma.masked_where(~valid, post), cmap="gray", vmin=-25, vmax=0)
ax[1].set_title("Post-event VV (late Aug 2024, dB)\nwhite = no data")
rgb = np.ones(pre.shape + (3,)) * 0.93
rgb[valid] = [0.78, 0.78, 0.78]
rgb[water_pre == 1] = [0.12, 0.31, 0.8]
rgb[flood == 1] = [0.85, 0.15, 0.15]
ax[2].imshow(rgb)
ax[2].set_title("Water before (blue) / newly flooded (red)\ngrey = observed land")
for a in ax:
    a.axis("off")
plt.tight_layout()
plt.savefig("docs/flood_map.png", dpi=110)
print("saved docs/flood_map.png")
