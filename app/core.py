"""Backend services of the decision-support web application.

Everything runs locally: the trained model, the stored feature layers (data/layers) and all processing
(prediction, scenarios, upload, retraining, map generation). No external API is called at run time.
"""
import io
import json
import sys
import threading
import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.windows import Window
from scipy import ndimage
from shapely.geometry import Point

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config import (LAYERS, PROCESSED, MODELS, UTM, WGS84, RES, PROJECT_TITLE, MEMBERS, SUPERVISOR,  # noqa: E402
                    STUDY_AREA, COURSE)
from features import (MODEL_FEATURES, RASTER_FEATURES, AD_FEATURES, IMAR_CLASSES, ad_features,  # noqa: E402
                      build_feature_table, lonlat_to_xy)
import modeling  # noqa: E402
import maps  # noqa: E402

GEN = Path(__file__).resolve().parent / "static" / "generated"
GEN.mkdir(parents=True, exist_ok=True)
FEATURES_TIF = LAYERS / "features.tif"
MASK_TIF = LAYERS / "grid_mask.tif"
LOCK = threading.Lock()

FAIR_BAND = 0.15                     # ±15 % around the predicted value = "fair"
FACILITY_LAYERS = {"park": "dist_parks", "transit": "dist_transit", "school": "dist_schools",
                   "hospital": "dist_hospitals"}
UPLOAD_LAYER_FILES = {"dist_parks": "parks", "dist_transit": "transit", "dist_schools": "schools",
                      "dist_hospitals": "hospitals", "dist_main_road": "roads_main"}

LISTING_TEMPLATE_COLS = ["latitude", "longitude", "area_m2", "fiyat_tl", "imar", "emsal", "gabari_m",
                         "hisseli", "ilan_tarihi"]
FEATURE_TEMPLATE_COLS = ["latitude", "longitude", "name"]

STATE = {}


# ----------------------------------------------------------------------------------------- utilities
def team():
    return {"title": PROJECT_TITLE, "members": MEMBERS, "supervisor": SUPERVISOR, "study_area": STUDY_AREA,
            "course": COURSE}


def value_class(ratio):
    if ratio is None or not np.isfinite(ratio):
        return "unknown"
    if ratio < 1 - FAIR_BAND:
        return "underpriced"
    if ratio > 1 + FAIR_BAND:
        return "overpriced"
    return "fair"


def grid_info():
    with rasterio.open(MASK_TIF) as m:
        return m.transform, m.shape, m.read(1).astype(bool)


def inside_study_area(lat, lon):
    tr, shape, mask = STATE["grid"]
    x, y = lonlat_to_xy([lon], [lat])
    col, row = int((x[0] - tr.c) / tr.a), int((y[0] - tr.f) / tr.e)
    return 0 <= row < shape[0] and 0 <= col < shape[1] and bool(mask[row, col])


def parcel_from(d):
    imar = d.get("imar") or "Arsa"
    if imar not in IMAR_CLASSES:
        raise ValueError(f"imar must be one of {IMAR_CLASSES}")
    area = float(d.get("area_m2") or 1000)
    if area <= 0:
        raise ValueError("area_m2 must be > 0")
    return {"imar": imar, "area_m2": area, "emsal": float(d.get("emsal") or 0),
            "gabari_m": float(d.get("gabari_m") or 0), "hisseli": int(float(d.get("hisseli") or 0))}


# ----------------------------------------------------------------------------------------- start-up
def load():
    with LOCK:
        STATE["model"] = modeling.load_model()
        STATE["meta"] = modeling.load_meta()
        STATE["grid"] = grid_info()
        STATE["boundary"] = json.load(open(LAYERS / "boundary.geojson"))
        if not (GEN / "overlays.json").exists() or not (PROCESSED / "listing_predictions.csv").exists():
            refresh_outputs(cv_pred=None)
        STATE["overlays"] = json.load(open(GEN / "overlays.json"))
        STATE["median"] = STATE["overlays"]["median_tl_m2"]


def refresh_outputs(cv_pred=None):
    """Predict the grid, write GeoTIFFs + PNG overlays and the listing predictions table."""
    model = STATE["model"]
    pred = modeling.predict_grid(model, out_path=PROCESSED / "predicted_value_30m.tif")
    med = float(np.nanmedian(pred))
    idx = pred / med * 100
    with rasterio.open(PROCESSED / "predicted_value_30m.tif") as src:
        prof, tr, crs = src.profile, src.transform, src.crs
    with rasterio.open(PROCESSED / "price_index_30m.tif", "w", **prof) as dst:
        dst.write(idx.astype("float32"), 1)
        dst.set_band_description(1, "price_index_median_100")
    ver = STATE["meta"]["version"]
    ov = {"version": ver, "median_tl_m2": med}
    ov["value"] = maps.value_png(pred, tr, crs, GEN / f"value_{ver}.png")
    ov["value"]["url"] = f"generated/value_{ver}.png"
    ov["index"] = maps.index_png(idx, tr, crs, GEN / f"index_{ver}.png")
    ov["index"]["url"] = f"generated/index_{ver}.png"
    if not (GEN / "s2_rgb.png").exists() or not (GEN / "s2_rgb.json").exists():
        json.dump(maps.rgb_png(LAYERS / "s2_rgb_20261022.tif", GEN / "s2_rgb.png"), open(GEN / "s2_rgb.json", "w"))
    ov["s2"] = json.load(open(GEN / "s2_rgb.json"))
    ov["s2"]["url"] = "generated/s2_rgb.png"
    json.dump(ov, open(GEN / "overlays.json", "w"))
    STATE["overlays"] = ov
    STATE["median"] = med

    # listing predictions: out-of-fold (spatial CV) prediction is used for the fair-price label, so a
    # listing is never judged by a model that has already seen its own price.
    df = modeling.load_training_data()
    X = training_matrix(df)
    full = 10 ** model.predict(X)
    if cv_pred is None:
        old = PROCESSED / "listing_predictions.csv"
        cv_pred = pd.read_csv(old)["pred_cv_tl_m2"].values if old.exists() and len(pd.read_csv(old)) == len(df) \
            else modeling.spatial_cv(STATE["meta"]["model"], STATE["meta"]["params"], X,
                                     np.log10(df["unit_tl_m2"].values),
                                     modeling.spatial_blocks(df["x"], df["y"]))[1]
    out = df[["ilan_no", "latitude", "longitude", "imar", "area_m2", "fiyat_tl", "unit_tl_m2", "ilan_tarihi",
              "mahalle_koy"]].copy()
    out["pred_tl_m2"] = full.round(1)
    out["pred_cv_tl_m2"] = np.round(cv_pred, 1)
    out["ratio"] = (out["unit_tl_m2"] / out["pred_cv_tl_m2"]).round(3)
    out["value_class"] = out["ratio"].map(value_class)
    out["price_index"] = (out["pred_tl_m2"] / med * 100).round(1)
    out["model_version"] = ver
    out.to_csv(PROCESSED / "listing_predictions.csv", index=False)


def training_matrix(df):
    """Rebuild the model features from lat/lon + ad columns (raster features re-sampled from the layers)."""
    base = pd.DataFrame({
        "latitude": df["latitude"], "longitude": df["longitude"], "imar": df["imar"], "area_m2": df["area_m2"],
        "emsal": df.get("emsal_f", df.get("emsal")), "gabari_m": df.get("gabari_f", df.get("gabari_m")),
        "hisseli": df.get("hisseli", 0)})
    return build_feature_table(base)


# ----------------------------------------------------------------------------------------- queries
def listings():
    df = pd.read_csv(PROCESSED / "listing_predictions.csv")
    return df.replace({np.nan: None}).to_dict(orient="records")


def predict_point(lat, lon, parcel=None):
    parcel = parcel or modeling.REFERENCE_PARCEL
    if not inside_study_area(lat, lon):
        raise ValueError("The location is outside the Safranbolu study area.")
    df = pd.DataFrame([{**parcel, "latitude": lat, "longitude": lon}])
    X = build_feature_table(df)
    if X[RASTER_FEATURES].isna().any(axis=None):
        raise ValueError("Feature layers have no data at this location.")
    p = float(10 ** STATE["model"].predict(X)[0])
    feats = X.iloc[0].to_dict()
    return {"lat": lat, "lon": lon, "parcel": parcel, "pred_tl_m2": round(p, 1),
            "pred_total_tl": round(p * parcel["area_m2"]),
            "price_index": round(p / STATE["median"] * 100, 1),
            "features": {k: round(float(v), 4) for k, v in feats.items()},
            "model_version": STATE["meta"]["version"]}


def fair_price(lat, lon, parcel, asking_total):
    r = predict_point(lat, lon, parcel)
    asking_unit = asking_total / parcel["area_m2"]
    ratio = asking_unit / r["pred_tl_m2"]
    r.update(asking_total_tl=asking_total, asking_tl_m2=round(asking_unit, 1), ratio=round(ratio, 3),
             value_class=value_class(ratio), band=FAIR_BAND,
             fair_range_tl=[round(r["pred_total_tl"] * (1 - FAIR_BAND)), round(r["pred_total_tl"] * (1 + FAIR_BAND))])
    return r


def search(budget_max=None, budget_min=None, area_min=None, area_max=None, imar=None, top=20):
    df = pd.read_csv(PROCESSED / "listing_predictions.csv")
    if budget_max:
        df = df[df.fiyat_tl <= float(budget_max)]
    if budget_min:
        df = df[df.fiyat_tl >= float(budget_min)]
    if area_min:
        df = df[df.area_m2 >= float(area_min)]
    if area_max:
        df = df[df.area_m2 <= float(area_max)]
    if imar:
        df = df[df.imar.isin(imar)]
    df = df.sort_values("ratio")            # lowest asking / predicted = best value
    return {"count": int(len(df)), "results": df.head(int(top)).replace({np.nan: None}).to_dict(orient="records")}


# ----------------------------------------------------------------------------------------- scenarios
def _window_around(lat, lon, radius_m):
    tr, shape, mask = STATE["grid"]
    x, y = lonlat_to_xy([lon], [lat])
    c, r = int((x[0] - tr.c) / tr.a), int((y[0] - tr.f) / tr.e)
    n = int(radius_m / RES)
    r0, r1 = max(r - n, 0), min(r + n + 1, shape[0])
    c0, c1 = max(c - n, 0), min(c + n + 1, shape[1])
    return Window(c0, r0, c1 - c0, r1 - r0), x[0], y[0]


def _predict_block(feat_block, m, parcel):
    ad = ad_features(pd.DataFrame([parcel])).iloc[0]
    df = pd.DataFrame(feat_block[:, m].T, columns=RASTER_FEATURES)
    for k in AD_FEATURES:
        df[k] = ad[k]
    out = np.full(m.shape, np.nan, dtype="float32")
    out[m] = 10 ** STATE["model"].predict(df[MODEL_FEATURES])
    return out


def scenario_facility(lat, lon, kind, radius_km=6.0, parcel=None):
    """Add a new park / metro-transit station / school / hospital at (lat, lon) and recompute values."""
    if kind not in FACILITY_LAYERS:
        raise ValueError(f"kind must be one of {list(FACILITY_LAYERS)}")
    if not inside_study_area(lat, lon):
        raise ValueError("The location is outside the Safranbolu study area.")
    parcel = parcel or modeling.REFERENCE_PARCEL
    band = RASTER_FEATURES.index(FACILITY_LAYERS[kind])
    win, px, py = _window_around(lat, lon, radius_km * 1000)
    with rasterio.open(FEATURES_TIF) as src:
        feats = src.read(window=win)
        wtr = src.window_transform(win)
    with rasterio.open(MASK_TIF) as msk:
        m = msk.read(1, window=win).astype(bool)
    before = _predict_block(feats, m, parcel)
    h, w = m.shape
    xs = wtr.c + (np.arange(w) + 0.5) * RES
    ys = wtr.f - (np.arange(h) + 0.5) * RES
    X, Y = np.meshgrid(xs, ys)
    new = feats.copy()
    new[band] = np.minimum(feats[band], np.hypot(X - px, Y - py))
    after = _predict_block(new, m, parcel)
    delta = (after - before) / before * 100
    ver = dt.datetime.now().strftime("%H%M%S%f")
    ov = maps.delta_png(delta, wtr, UTM, GEN / f"scenario_{ver}.png")
    ov["url"] = f"generated/scenario_{ver}.png"
    d = np.hypot(X - px, Y - py)
    stats = {}
    for rad in (500, 1000, 2000, 5000):
        sel = m & (d <= rad)
        if sel.any():
            stats[f"within_{rad}m"] = {"mean_change_pct": round(float(np.nanmean(delta[sel])), 2),
                                       "mean_before": round(float(np.nanmean(before[sel])), 1),
                                       "mean_after": round(float(np.nanmean(after[sel])), 1)}
    # affected listings
    lst = pd.read_csv(PROCESSED / "listing_predictions.csv")
    lx, ly = lonlat_to_xy(lst.longitude.values, lst.latitude.values)
    cols = ((lx - wtr.c) / RES).astype(int)
    rows = ((wtr.f - ly) / RES).astype(int)
    ok = (cols >= 0) & (cols < w) & (rows >= 0) & (rows < h)
    aff = []
    for i in np.where(ok)[0]:
        dv = delta[rows[i], cols[i]]
        if np.isfinite(dv) and abs(dv) >= 0.5:
            aff.append({"ilan_no": lst.ilan_no.iloc[i], "lat": lst.latitude.iloc[i], "lon": lst.longitude.iloc[i],
                        "change_pct": round(float(dv), 2)})
    aff.sort(key=lambda a: -abs(a["change_pct"]))
    return {"kind": kind, "lat": lat, "lon": lon, "overlay": ov, "stats": stats,
            "max_change_pct": round(float(np.nanmax(delta)), 2), "affected_listings": aff[:50],
            "n_affected": len(aff), "parcel": parcel}


def scenario_parcel(lat, lon, parcel, changes):
    """Change parcel attributes (e.g. emsal, imar, gabari) at a location and compare predictions."""
    before = predict_point(lat, lon, parcel)
    p2 = {**parcel, **{k: v for k, v in changes.items() if v not in (None, "")}}
    p2 = parcel_from(p2)
    after = predict_point(lat, lon, p2)
    return {"before": before, "after": after,
            "change_pct": round((after["pred_tl_m2"] - before["pred_tl_m2"]) / before["pred_tl_m2"] * 100, 2)}


# ----------------------------------------------------------------------------------------- upload
def _read_points(file_bytes, filename):
    name = filename.lower()
    if name.endswith((".geojson", ".json")):
        g = gpd.read_file(io.BytesIO(file_bytes))
        if g.crs is None:
            g = g.set_crs(WGS84)
        g = g.to_crs(WGS84)
        if not all(g.geometry.geom_type == "Point"):
            raise ValueError("GeoJSON must contain Point features only.")
        df = pd.DataFrame(g.drop(columns="geometry"))
        df["longitude"], df["latitude"] = g.geometry.x.values, g.geometry.y.values
        return df
    if name.endswith(".csv"):
        return pd.read_csv(io.BytesIO(file_bytes))
    raise ValueError("Upload a .csv or .geojson file.")


def _validate_coords(df, errors):
    for c in ("latitude", "longitude"):
        if c not in df:
            errors.append(f"Missing column '{c}'.")
    if errors:
        return
    for c in ("latitude", "longitude"):
        bad = pd.to_numeric(df[c], errors="coerce").isna()
        for i in df.index[bad][:10]:
            errors.append(f"Row {i + 2}: '{c}' is not a number.")
    lat, lon = pd.to_numeric(df.latitude, errors="coerce"), pd.to_numeric(df.longitude, errors="coerce")
    swapped = (lat.between(25, 45) & lon.between(36, 45)) & ~lon.between(26, 45)
    for i in df.index[(lat > 90) | (lat < -90) | (lon > 180) | (lon < -180)][:10]:
        errors.append(f"Row {i + 2}: coordinate out of WGS84 range (use decimal degrees, EPSG:4326).")
    for i in df.index[swapped][:5]:
        errors.append(f"Row {i + 2}: latitude/longitude look swapped.")
    if not errors:
        outside = [i for i in df.index if not inside_study_area(float(lat[i]), float(lon[i]))]
        for i in outside[:10]:
            errors.append(f"Row {i + 2}: point ({lat[i]:.5f}, {lon[i]:.5f}) is outside the Safranbolu study area.")


def upload_listings(file_bytes, filename):
    df = _read_points(file_bytes, filename)
    errors = []
    req = ["latitude", "longitude", "area_m2", "fiyat_tl", "imar"]
    for c in req:
        if c not in df.columns:
            errors.append(f"Missing required column '{c}'. Template columns: {', '.join(LISTING_TEMPLATE_COLS)}")
    if errors:
        return {"ok": False, "errors": errors}
    if len(df) == 0:
        return {"ok": False, "errors": ["The file has no rows."]}
    _validate_coords(df, errors)
    for c in ("area_m2", "fiyat_tl"):
        v = pd.to_numeric(df[c], errors="coerce")
        for i in df.index[v.isna() | (v <= 0)][:10]:
            errors.append(f"Row {i + 2}: '{c}' must be a positive number.")
    for i in df.index[~df.imar.isin(IMAR_CLASSES)][:10]:
        errors.append(f"Row {i + 2}: imar '{df.imar[i]}' is not valid. Use one of: {', '.join(IMAR_CLASSES)}")
    if errors:
        return {"ok": False, "errors": errors}
    df = df.copy()
    df["area_m2"], df["fiyat_tl"] = df.area_m2.astype(float), df.fiyat_tl.astype(float)
    df["unit_tl_m2"] = df.fiyat_tl / df.area_m2
    for c in ("emsal", "gabari_m", "hisseli"):
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0) if c in df else 0
    df["ilan_tarihi"] = df["ilan_tarihi"] if "ilan_tarihi" in df else dt.date.today().isoformat()
    x, y = lonlat_to_xy(df.longitude.values, df.latitude.values)
    up_path = PROCESSED / "uploaded_listings.csv"
    prev = pd.read_csv(up_path) if up_path.exists() else pd.DataFrame()
    start = len(prev) + 1
    rec = pd.DataFrame({"ilan_no": [f"U{start + i:03d}" for i in range(len(df))],
                        "latitude": df.latitude.astype(float), "longitude": df.longitude.astype(float),
                        "x": x.round(2), "y": y.round(2), "unit_tl_m2": df.unit_tl_m2, "imar": df.imar,
                        "area_m2": df.area_m2, "fiyat_tl": df.fiyat_tl, "ilan_tarihi": df.ilan_tarihi,
                        "mahalle_koy": df.get("mahalle_koy", "uploaded"),
                        "emsal_f": df.emsal, "gabari_f": df.gabari_m, "hisseli": df.hisseli.astype(int)})
    feats = training_matrix(rec)
    for c in feats.columns:
        if c not in rec:
            rec[c] = feats[c].values
    pd.concat([prev, rec], ignore_index=True).to_csv(up_path, index=False)
    return {"ok": True, "added": int(len(rec)), "total_uploaded": int(len(prev) + len(rec)),
            "message": f"{len(rec)} listings validated and stored. Press 'Retrain model' to use them."}


def upload_feature_layer(file_bytes, filename, layer):
    """Add new facility points (e.g. new parks / transit stops) and recompute that distance layer locally."""
    if layer not in UPLOAD_LAYER_FILES or layer == "dist_main_road":
        raise ValueError(f"layer must be one of {[k for k in UPLOAD_LAYER_FILES if k != 'dist_main_road']}")
    df = _read_points(file_bytes, filename)
    errors = []
    _validate_coords(df, errors)
    if errors:
        return {"ok": False, "errors": errors}
    name = UPLOAD_LAYER_FILES[layer]
    base = gpd.read_file(LAYERS / "osm" / f"{name}.gpkg")
    new = gpd.GeoDataFrame({"name": df.get("name", "uploaded").astype(str), "tag": name, "source": "upload"},
                           geometry=gpd.points_from_xy(df.longitude.astype(float), df.latitude.astype(float)),
                           crs=WGS84)
    allp = pd.concat([base, new], ignore_index=True)
    with LOCK:
        allp.to_file(LAYERS / "osm" / f"{name}.gpkg", driver="GPKG")
        band = RASTER_FEATURES.index(layer) + 1
        with rasterio.open(FEATURES_TIF, "r+") as src:
            tr, shape = src.transform, (src.height, src.width)
            from rasterio.features import rasterize
            r = rasterize([(g, 1) for g in allp.to_crs(UTM).geometry], out_shape=shape, transform=tr,
                          dtype="uint8", all_touched=True)
            dist = (ndimage.distance_transform_edt(r == 0) * RES).astype("float32")
            src.write(dist, band)
    return {"ok": True, "added": int(len(new)), "layer": layer,
            "message": f"{len(new)} points added to '{name}'. The {layer} layer was recomputed; retrain to update "
                       f"the model and maps."}


# ----------------------------------------------------------------------------------------- retrain
def retrain(note="retrained from the web application"):
    with LOCK:
        before = dict(STATE["meta"])
        df = modeling.load_training_data()
        X = training_matrix(df)
        y = np.log10(df["unit_tl_m2"].values)
        groups = modeling.spatial_blocks(df["x"], df["y"])
        model, meta, table, best = modeling.train_and_save(X, y, groups, len(df), note=note)
        STATE["model"], STATE["meta"] = model, meta
        refresh_outputs(cv_pred=best["cv_pred"])
    return {"before": {k: before[k] for k in ("version", "date", "model", "metrics", "n_train")},
            "after": {k: meta[k] for k in ("version", "date", "model", "metrics", "n_train")},
            "comparison": table.to_dict(orient="records"), "overlays": STATE["overlays"]}


def history():
    p = MODELS / "model_history.json"
    return json.load(open(p)) if p.exists() else []
