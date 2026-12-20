"""Join all features to the listing points and test spatial autocorrelation.

Output:
  data/processed/value_points.gpkg / value_points_features.shp  (points + all attributes)
  data/processed/regression_dataset.csv
  docs/figures/lisa_map.png, docs/moran.json
"""
import json
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from libpysal.weights import KNN
from esda.moran import Moran, Moran_Local
from config import PROCESSED, FIGS, ROOT, LAYERS, WGS84, UTM
from features import build_feature_table, MODEL_FEATURES

pts = gpd.read_file(PROCESSED / "value_points.geojson")
X = build_feature_table(pts)
ds = pd.concat([pts.drop(columns="geometry"), X.drop(columns=[c for c in X if c in pts.columns])], axis=1)
ds["log_unit"] = np.log10(ds["unit_tl_m2"])

# --- regression_dataset.csv (public id 'point_id' replaces ilan_no; real ilan_no kept in the private appendix)
cols = ["point_id", "latitude", "longitude", "x", "y", "unit_tl_m2", "imar", "area_m2", "fiyat_tl", "ilan_tarihi",
        "mahalle_koy"] + MODEL_FEATURES
ds[cols].rename(columns={"point_id": "ilan_no"}).to_csv(PROCESSED / "regression_dataset.csv", index=False)

g = gpd.GeoDataFrame(ds, geometry=gpd.points_from_xy(ds.longitude, ds.latitude), crs=WGS84)
g.to_file(PROCESSED / "value_points.gpkg", layer="value_points", driver="GPKG")
short, used = {}, set()
for c in g.columns:
    if c == "geometry":
        continue
    n = c.replace("built_share_", "bs_").replace("dist_", "d_")[:10]
    i = 1
    while n in used:
        n = n[:8] + f"_{i}"; i += 1
    used.add(n); short[c] = n
g.rename(columns=short).to_file(PROCESSED / "value_points_features.shp", encoding="utf-8")
print("rows", len(ds), "features", len(MODEL_FEATURES), "missing:", int(X.isna().sum().sum()))

# --- Global Moran's I and LISA on log unit price (8 nearest neighbours, row-standardised)
gu = g.to_crs(UTM)
w = KNN.from_dataframe(gu, k=8)
w.transform = "r"
y = ds["log_unit"].values
mi = Moran(y, w, permutations=999)
lisa = Moran_Local(y, w, permutations=999, seed=42)
sig = lisa.p_sim < 0.05
labels = np.array(["Not significant"] * len(y), dtype=object)
for q, name in {1: "High-High", 2: "Low-High", 3: "Low-Low", 4: "High-Low"}.items():
    labels[(lisa.q == q) & sig] = name
g["lisa"] = labels
g[["point_id", "unit_tl_m2", "lisa", "geometry"]].to_file(PROCESSED / "lisa_clusters.geojson", driver="GeoJSON")
res = {"moran_I": round(float(mi.I), 4), "expected_I": round(float(mi.EI), 4), "z": round(float(mi.z_sim), 3),
       "p_sim": float(mi.p_sim), "weights": "KNN k=8, row-standardised", "variable": "log10(unit_tl_m2)",
       "lisa_counts": pd.Series(labels).value_counts().to_dict()}
json.dump(res, open(ROOT / "docs" / "moran.json", "w"), indent=2)
print(res)

bnd = gpd.read_file(LAYERS / "boundary.geojson").to_crs(UTM)
colors = {"High-High": "#d7191c", "Low-Low": "#2c7bb6", "High-Low": "#fdae61", "Low-High": "#abd9e9",
          "Not significant": "#d9d9d9"}
fig, ax = plt.subplots(figsize=(8, 9))
bnd.boundary.plot(ax=ax, color="black", lw=0.8)
for k, c in colors.items():
    s = gu[g["lisa"] == k]
    if len(s):
        s.plot(ax=ax, color=c, markersize=22, edgecolor="k", linewidth=0.3, label=f"{k} ({len(s)})")
ax.legend(loc="lower left", fontsize=9)
ax.set_title(f"LISA clusters of land unit price (TL/m²), Safranbolu\nGlobal Moran's I = {mi.I:.3f}, "
             f"p = {mi.p_sim:.3f} (999 permutations, KNN k=8)")
ax.set_axis_off()
plt.tight_layout()
plt.savefig(FIGS / "lisa_map.png", dpi=150)
