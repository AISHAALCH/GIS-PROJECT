"""Study-area figure: Sentinel-2 RGB (image date annotated) + district boundary + the 299 listing points."""
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from config import LAYERS, PROCESSED, FIGS, UTM

with rasterio.open(LAYERS / "s2_rgb_20261022.tif") as src:
    rgb = src.read().transpose(1, 2, 0)
    tr = src.transform
ext = [tr.c, tr.c + tr.a * rgb.shape[1], tr.f + tr.e * rgb.shape[0], tr.f]
bnd = gpd.read_file(LAYERS / "boundary.geojson").to_crs(UTM)
pts = gpd.read_file(PROCESSED / "value_points.geojson").to_crs(UTM)

fig, ax = plt.subplots(figsize=(8, 9.5))
ax.imshow(rgb, extent=ext)
bnd.boundary.plot(ax=ax, color="yellow", lw=1.4)
pts.plot(ax=ax, color="red", markersize=8, edgecolor="white", linewidth=0.3, label=f"Satılık arsa listings (n={len(pts)})")
ax.set_title("Safranbolu (Karabük) — Sentinel-2 L2A true colour\nImage date: 22 October 2026 (tiles 36TVL/36TVM/36TWL/36TWM)")
ax.text(0.01, 0.01, "Listings collected 10–17 Dec 2026 · parcel centroids: TKGM Parsel Sorgu\nEPSG:32636 · Copernicus Sentinel-2 data 2026",
        transform=ax.transAxes, fontsize=8, color="white", va="bottom", bbox=dict(facecolor="black", alpha=0.5, lw=0))
ax.legend(loc="upper right")
ax.set_axis_off()
plt.tight_layout()
plt.savefig(FIGS / "study_area_s2_rgb.png", dpi=150)
print("saved")
