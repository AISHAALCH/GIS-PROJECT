"""Model training, spatial cross-validation and grid prediction (shared by scripts and the web app)."""
import json
import datetime as dt
import numpy as np
import pandas as pd
import joblib
import rasterio
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score, mean_squared_error
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from config import MODELS, LAYERS, PROCESSED, RES
from features import MODEL_FEATURES, AD_FEATURES, RASTER_FEATURES, ad_features

BLOCK_M = 3000      # spatial CV block size (m)
N_FOLDS = 5

# reference parcel used for the land value map (the map shows the value of a standard parcel at every cell)
REFERENCE_PARCEL = {"imar": "Arsa", "area_m2": 1000, "emsal": 0.0, "gabari_m": 0.0, "hisseli": 0}

PARAM_GRID = {
    "RandomForest": [
        {"n_estimators": 300, "max_depth": None, "min_samples_leaf": 1, "max_features": 1.0},
        {"n_estimators": 500, "max_depth": 12, "min_samples_leaf": 2, "max_features": 0.5},
        {"n_estimators": 500, "max_depth": 8, "min_samples_leaf": 3, "max_features": 0.33},
    ],
    "XGBoost": [
        {"n_estimators": 300, "max_depth": 6, "learning_rate": 0.1, "subsample": 1.0, "colsample_bytree": 1.0},
        {"n_estimators": 600, "max_depth": 4, "learning_rate": 0.03, "subsample": 0.8, "colsample_bytree": 0.7},
        {"n_estimators": 800, "max_depth": 3, "learning_rate": 0.02, "subsample": 0.8, "colsample_bytree": 0.5,
         "min_child_weight": 3},
    ],
    "LightGBM": [
        {"n_estimators": 300, "num_leaves": 31, "learning_rate": 0.1, "min_child_samples": 20},
        {"n_estimators": 600, "num_leaves": 15, "learning_rate": 0.03, "min_child_samples": 10,
         "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.7},
        {"n_estimators": 800, "num_leaves": 7, "learning_rate": 0.02, "min_child_samples": 8,
         "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.5, "reg_lambda": 1.0},
    ],
}


def make_model(name, params):
    if name == "RandomForest":
        return RandomForestRegressor(random_state=42, n_jobs=-1, **params)
    if name == "XGBoost":
        return XGBRegressor(random_state=42, n_jobs=2, verbosity=0, **params)
    if name == "LightGBM":
        return LGBMRegressor(random_state=42, n_jobs=2, verbose=-1, **params)
    raise ValueError(name)


def spatial_blocks(x, y, size=BLOCK_M):
    return (np.floor(np.asarray(x) / size).astype(int) * 100000 + np.floor(np.asarray(y) / size).astype(int))


def spatial_cv(name, params, X, y_log, groups):
    """Spatial (block) CV. Model is fitted on log10(TL/m2); metrics are reported on TL/m2."""
    pred = np.zeros(len(y_log))
    for tr, te in GroupKFold(n_splits=N_FOLDS).split(X, y_log, groups):
        m = make_model(name, params).fit(X.iloc[tr], y_log[tr])
        pred[te] = m.predict(X.iloc[te])
    obs, est = 10 ** y_log, 10 ** pred
    return {"R2": float(r2_score(obs, est)), "RMSE_TL_m2": float(np.sqrt(mean_squared_error(obs, est))),
            "MAE_TL_m2": float(np.mean(np.abs(obs - est))), "R2_log": float(r2_score(y_log, pred))}, est


def compare_models(X, y_log, groups):
    rows, best = [], None
    for name, grid in PARAM_GRID.items():
        for i, p in enumerate(grid, 1):
            met, est = spatial_cv(name, p, X, y_log, groups)
            row = {"model": name, "config": i, "params": json.dumps(p), **{k: round(v, 4) for k, v in met.items()}}
            rows.append(row)
            print(f"{name:12s} cfg{i}  R2={met['R2']:.3f}  R2log={met['R2_log']:.3f}  RMSE={met['RMSE_TL_m2']:.0f}")
            if best is None or met["R2_log"] > best["metrics"]["R2_log"]:
                best = {"name": name, "params": p, "metrics": met, "cv_pred": est}
    return pd.DataFrame(rows), best


def train_and_save(X, y_log, groups, n_train, note="initial training", version=None):
    table, best = compare_models(X, y_log, groups)
    model = make_model(best["name"], best["params"]).fit(X, y_log)
    old = load_meta()
    version = version or (f"v{int(old['version'][1:]) + 1}" if old else "v1")
    meta = {"version": version, "date": dt.datetime.now().strftime("%Y-%m-%d %H:%M"), "model": best["name"],
            "params": best["params"], "metrics": {k: round(v, 4) for k, v in best["metrics"].items()},
            "n_train": int(n_train), "features": MODEL_FEATURES, "target": "log10(unit_tl_m2)",
            "cv": f"spatial block CV, {BLOCK_M / 1000:.0f} km blocks, GroupKFold({N_FOLDS})",
            "reference_parcel": REFERENCE_PARCEL, "note": note}
    joblib.dump(model, MODELS / "best_model.joblib")
    json.dump(meta, open(MODELS / "model_meta.json", "w"), indent=2, ensure_ascii=False)
    table.to_csv(MODELS / "model_comparison.csv", index=False)
    hist = MODELS / "model_history.json"
    h = json.load(open(hist)) if hist.exists() else []
    h.append({k: meta[k] for k in ("version", "date", "model", "metrics", "n_train", "note")})
    json.dump(h, open(hist, "w"), indent=2, ensure_ascii=False)
    return model, meta, table, best


def load_meta():
    p = MODELS / "model_meta.json"
    return json.load(open(p)) if p.exists() else None


def load_model():
    return joblib.load(MODELS / "best_model.joblib")


def predict_grid(model, parcel=None, out_path=None, block_rows=256):
    """Predict TL/m2 for the reference parcel on every 30 m cell of the study area."""
    parcel = parcel or REFERENCE_PARCEL
    ad = ad_features(pd.DataFrame([parcel])).iloc[0]
    with rasterio.open(LAYERS / "features.tif") as src, rasterio.open(LAYERS / "grid_mask.tif") as msk:
        h, w = src.height, src.width
        out = np.full((h, w), np.nan, dtype="float32")
        for r0 in range(0, h, block_rows):
            win = rasterio.windows.Window(0, r0, w, min(block_rows, h - r0))
            arr = src.read(window=win)                       # (bands, rows, cols)
            m = msk.read(1, window=win).astype(bool)
            if not m.any():
                continue
            feats = arr[:, m].T
            df = pd.DataFrame(feats, columns=RASTER_FEATURES)
            for k in AD_FEATURES:
                df[k] = ad[k]
            block = np.full(m.shape, np.nan, dtype="float32")
            block[m] = 10 ** model.predict(df[MODEL_FEATURES])
            out[r0:r0 + win.height] = block
        profile = src.profile.copy()
    if out_path:
        profile.update(count=1, dtype="float32", nodata=np.nan, compress="deflate", predictor=3)
        with rasterio.open(out_path, "w", **profile) as dst:
            dst.write(out, 1)
            dst.set_band_description(1, "predicted_unit_tl_m2")
    return out


def load_training_data():
    """Base dataset + any listings uploaded through the web application."""
    df = pd.read_csv(PROCESSED / "regression_dataset.csv")
    up = PROCESSED / "uploaded_listings.csv"
    if up.exists():
        u = pd.read_csv(up)
        df = pd.concat([df, u[[c for c in df.columns if c in u.columns]]], ignore_index=True)
    return df
