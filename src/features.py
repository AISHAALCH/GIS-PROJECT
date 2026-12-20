"""Feature engineering shared by the notebooks/scripts AND the web application backend.

Raster features are sampled locally from data/layers/features.tif, so features can be computed for
any location in the study area without calling any external service.
"""
import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from config import LAYERS, WGS84, UTM

FEATURES_TIF = LAYERS / "features.tif"
_to_utm = Transformer.from_crs(WGS84, UTM, always_xy=True)

IMAR_LEVEL = {"Tarla": 0, "Bag_Bahce": 1, "Arsa": 2, "Imarli_diger": 3, "Konut": 3,
              "Konut+Ticari": 4, "Ticari": 4, "Sanayi": 3}
IMAR_CLASSES = list(IMAR_LEVEL)

# columns of the ad itself (from the listing)
AD_FEATURES = ["imar_level", "is_konut", "is_ticari", "log_area", "emsal_f", "gabari_f", "hisseli"]


def raster_names():
    with rasterio.open(FEATURES_TIF) as src:
        return list(src.descriptions)


RASTER_FEATURES = raster_names() if FEATURES_TIF.exists() else []
MODEL_FEATURES = AD_FEATURES + RASTER_FEATURES


def lonlat_to_xy(lon, lat):
    x, y = _to_utm.transform(np.asarray(lon, float), np.asarray(lat, float))
    return np.asarray(x), np.asarray(y)


def sample_rasters(lon, lat):
    """Return a DataFrame of raster features at the given WGS84 points (NaN outside the grid)."""
    x, y = lonlat_to_xy(lon, lat)
    with rasterio.open(FEATURES_TIF) as src:
        vals = np.array(list(src.sample(list(zip(np.atleast_1d(x), np.atleast_1d(y))))), dtype="float32")
        b = src.bounds
    inside = (np.atleast_1d(x) >= b.left) & (np.atleast_1d(x) <= b.right) & \
             (np.atleast_1d(y) >= b.bottom) & (np.atleast_1d(y) <= b.top)
    vals[~inside] = np.nan
    return pd.DataFrame(vals, columns=RASTER_FEATURES)


def ad_features(df: pd.DataFrame) -> pd.DataFrame:
    """Numeric ad features from listing columns: imar, area_m2, emsal, gabari_m, hisseli."""
    imar = df["imar"].fillna("Arsa").astype(str)
    out = pd.DataFrame(index=df.index)
    out["imar_level"] = imar.map(IMAR_LEVEL).fillna(2)
    out["is_konut"] = imar.isin(["Konut", "Konut+Ticari", "Imarli_diger"]).astype(int)
    out["is_ticari"] = imar.isin(["Ticari", "Konut+Ticari", "Sanayi"]).astype(int)
    out["log_area"] = np.log10(pd.to_numeric(df["area_m2"], errors="coerce").clip(lower=1))
    out["emsal_f"] = pd.to_numeric(df.get("emsal", np.nan), errors="coerce").fillna(0.0)
    out["gabari_f"] = pd.to_numeric(df.get("gabari_m", np.nan), errors="coerce").fillna(0.0)
    out["hisseli"] = pd.to_numeric(df.get("hisseli", 0), errors="coerce").fillna(0).astype(int)
    return out


def build_feature_table(df: pd.DataFrame) -> pd.DataFrame:
    """df needs latitude, longitude, imar, area_m2 (+ optional emsal, gabari_m, hisseli)."""
    r = sample_rasters(df["longitude"].values, df["latitude"].values)
    r.index = df.index
    return pd.concat([ad_features(df), r], axis=1)[MODEL_FEATURES]
