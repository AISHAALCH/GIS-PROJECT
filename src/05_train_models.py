"""Train and compare RandomForest, XGBoost and LightGBM with hyper-parameter tuning and spatial
block cross-validation; explain the best model with SHAP; produce the land value map.

Output: models/best_model.joblib, models/model_meta.json, models/model_comparison.csv,
        docs/figures/shap_*.png, docs/figures/cv_scatter.png, docs/figures/value_map.png,
        data/processed/predicted_value_30m.tif, data/processed/price_index_30m.tif
"""
import json
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from config import PROCESSED, FIGS, MODELS, LAYERS, UTM
from features import MODEL_FEATURES
from modeling import spatial_blocks, train_and_save, predict_grid

df = pd.read_csv(PROCESSED / "regression_dataset.csv")
X = df[MODEL_FEATURES]
y_log = np.log10(df["unit_tl_m2"].values)
groups = spatial_blocks(df["x"], df["y"])
print("samples", len(df), "spatial blocks", len(np.unique(groups)))

model, meta, table, best = train_and_save(X, y_log, groups, len(df))
print("\nBEST:", meta["model"], meta["params"], meta["metrics"])

# best config of each model -> summary table
summ = table.loc[table.groupby("model")["R2_log"].idxmax()].sort_values("R2_log", ascending=False)
summ.to_csv(MODELS / "model_comparison_best.csv", index=False)
print(summ[["model", "config", "R2", "R2_log", "RMSE_TL_m2", "MAE_TL_m2"]].to_string(index=False))

# CV scatter
obs = df["unit_tl_m2"].values
fig, ax = plt.subplots(figsize=(5.5, 5.5))
ax.loglog(obs, best["cv_pred"], "o", ms=4, alpha=0.6)
lim = [obs.min() * 0.8, obs.max() * 1.2]
ax.plot(lim, lim, "k--", lw=1)
ax.set_xlabel("Observed asking price (TL/m²)")
ax.set_ylabel("Predicted, spatial CV (TL/m²)")
ax.set_title(f"{meta['model']} — spatial block CV\nR² = {meta['metrics']['R2']:.2f} (TL/m²), "
             f"R² = {meta['metrics']['R2_log']:.2f} (log)")
plt.tight_layout(); plt.savefig(FIGS / "cv_scatter.png", dpi=150); plt.close()

# SHAP
expl = shap.TreeExplainer(model)
sv = expl.shap_values(X)
plt.figure(); shap.summary_plot(sv, X, show=False, max_display=20)
plt.title(f"SHAP values — {meta['model']} (target: log10 TL/m²)"); plt.tight_layout()
plt.savefig(FIGS / "shap_summary.png", dpi=150, bbox_inches="tight"); plt.close()
plt.figure(); shap.summary_plot(sv, X, plot_type="bar", show=False, max_display=20); plt.tight_layout()
plt.savefig(FIGS / "shap_importance.png", dpi=150, bbox_inches="tight"); plt.close()
imp = pd.Series(np.abs(sv).mean(0), index=MODEL_FEATURES).sort_values(ascending=False)
imp.round(4).to_csv(MODELS / "shap_importance.csv", header=["mean_abs_shap"])
print("\nTop SHAP features:\n", imp.head(10).round(3).to_string())

# Land value map (reference parcel) + price index (study-area median = 100)
pred = predict_grid(model, out_path=PROCESSED / "predicted_value_30m.tif")
med = float(np.nanmedian(pred))
idx = pred / med * 100
with rasterio.open(PROCESSED / "predicted_value_30m.tif") as src:
    prof = src.profile
    tr = src.transform
with rasterio.open(PROCESSED / "price_index_30m.tif", "w", **prof) as dst:
    dst.write(idx.astype("float32"), 1)
json.dump({"median_tl_m2": med}, open(MODELS / "grid_stats.json", "w"))
print("grid median TL/m2:", round(med, 1))

bnd = gpd.read_file(LAYERS / "boundary.geojson").to_crs(UTM)
ext = [tr.c, tr.c + tr.a * pred.shape[1], tr.f + tr.e * pred.shape[0], tr.f]
fig, ax = plt.subplots(figsize=(8, 9.5))
im = ax.imshow(pred, extent=ext, cmap="magma_r", norm=LogNorm(vmin=np.nanpercentile(pred, 1),
                                                                vmax=np.nanpercentile(pred, 99.5)))
bnd.boundary.plot(ax=ax, color="k", lw=0.8)
gpd.GeoSeries(gpd.points_from_xy(df.x, df.y), crs=UTM).plot(ax=ax, color="cyan", markersize=3)
plt.colorbar(im, ax=ax, shrink=0.6, label="Predicted land value (TL/m²), reference parcel")
ax.set_title(f"Predicted land value, Safranbolu — {meta['model']} {meta['version']}\n"
             f"Reference parcel: 1000 m² arsa, müstakil; 30 m grid")
ax.set_axis_off(); plt.tight_layout(); plt.savefig(FIGS / "value_map.png", dpi=150); plt.close()
