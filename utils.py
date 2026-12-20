"""
Core data, spatial, ML, and validation utilities for the
Safranbolu Web GIS Land Parcel Valuation Decision Support System.

All computations run 100% locally without external API calls.
"""

from __future__ import annotations

import io
import json
import math
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

try:
    import geopandas as gpd  # noqa: F401

    HAS_GEOPANDAS = True
except Exception:
    HAS_GEOPANDAS = False


# ---------------------------------------------------------------------------
# Paths & Constants
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "model"

REAL_CSV_PATH = DATA_DIR / "regression_dataset.csv"
REAL_GEOJSON_PATH = DATA_DIR / "value_points.geojson"
REAL_GPKG_PATH = DATA_DIR / "value_points.gpkg"
REAL_MODEL_PATH = MODEL_DIR / "best_model.pkl"
REAL_METRICS_PATH = MODEL_DIR / "model_metrics.json"

SAFRANBOLU_CENTER = (41.2508, 32.6835)

# Geographic validation bounds covering Safranbolu district, Karabük
SAFRANBOLU_BOUNDS = {
    "lat_min": 41.15,
    "lat_max": 41.45,
    "lon_min": 32.50,
    "lon_max": 32.95,
}

# Approximate Safranbolu study-area polygon for offline vector rendering
SAFRANBOLU_STUDY_BOUNDARY: List[List[float]] = [
    [32.625, 41.205],
    [32.675, 41.198],
    [32.745, 41.202],
    [32.815, 41.215],
    [32.820, 41.255],
    [32.780, 41.292],
    [32.715, 41.298],
    [32.655, 41.288],
    [32.620, 41.255],
    [32.625, 41.205],
]

# Simplified local D755 & main collector road polyline (lon, lat) for offline context
LOCAL_MAIN_ROADS: List[Dict[str, Any]] = [
    {
        "name": "D755 Karabük–Safranbolu Main Corridor",
        "coords": [
            [32.635, 41.212],
            [32.655, 41.228],
            [32.672, 41.244],
            [32.684, 41.254],
            [32.695, 41.264],
            [32.710, 41.278],
        ],
    },
    {
        "name": "Safranbolu–Yazıköy–Yörük Connector",
        "coords": [
            [32.684, 41.254],
            [32.705, 41.246],
            [32.748, 41.236],
            [32.792, 41.224],
        ],
    },
    {
        "name": "Bağlar–Kirkille Ring Avenue",
        "coords": [
            [32.677, 41.257],
            [32.687, 41.260],
            [32.696, 41.264],
            [32.700, 41.258],
            [32.693, 41.246],
        ],
    },
]

ALLOWED_IMAR = ["Konut", "Ticari", "Tarla", "Villa"]
ALLOWED_TAPU = ["Müstakil Tapulu", "Hisseli Tapulu", "Kat İrtifaklı"]

# Strictly prohibited columns containing listing IDs, URLs, or personal contact info
FORBIDDEN_COLUMNS = {
    "url",
    "ilan_url",
    "link",
    "ilan_no",
    "listing_id",
    "phone",
    "telefon",
    "tel",
    "cep_telefonu",
    "gsm",
    "owner_name",
    "satici",
    "satici_adi",
    "email",
    "eposta",
    "e_posta",
    "kimden_tel",
}

REQUIRED_UPLOAD_COLUMNS = [
    "latitude",
    "longitude",
    "mahalle",
    "imar_durumu",
    "m2",
    "fiyat_tl",
    "kaks_emsal",
    "gabari",
]

NUMERIC_MODEL_FEATURES = [
    "latitude",
    "longitude",
    "m2",
    "kaks_emsal",
    "gabari",
    "ndvi",
    "ndbi",
    "mndwi",
    "viirs_ntl",
    "elevation_m",
    "slope_deg",
    "dist_center_m",
    "dist_main_road_m",
    "dist_park_m",
    "dist_bus_stop_m",
    "dist_school_m",
    "dist_hospital_m",
]

CATEGORICAL_MODEL_FEATURES = [
    "mahalle",
    "imar_durumu",
    "tapu_durumu",
]

ALL_MODEL_FEATURES = NUMERIC_MODEL_FEATURES + CATEGORICAL_MODEL_FEATURES

# Authentic Safranbolu neighborhoods with realistic spatial & market profiles
SAFRANBOLU_MAHALLES: List[Dict[str, Any]] = [
    {
        "name": "Yeni Mahalle",
        "lat": 41.2545,
        "lon": 32.6845,
        "spread": 0.0045,
        "elev": 485,
        "urban": 0.95,
        "base_mult": 1.38,
        "imar_weights": [0.48, 0.36, 0.04, 0.12],
    },
    {
        "name": "Barış Mahallesi",
        "lat": 41.2572,
        "lon": 32.6778,
        "spread": 0.0045,
        "elev": 505,
        "urban": 0.88,
        "base_mult": 1.25,
        "imar_weights": [0.55, 0.25, 0.05, 0.15],
    },
    {
        "name": "Esentepe Mahallesi",
        "lat": 41.2598,
        "lon": 32.6872,
        "spread": 0.0045,
        "elev": 525,
        "urban": 0.85,
        "base_mult": 1.22,
        "imar_weights": [0.58, 0.17, 0.05, 0.20],
    },
    {
        "name": "Atatürk Mahallesi",
        "lat": 41.2520,
        "lon": 32.6915,
        "spread": 0.0042,
        "elev": 470,
        "urban": 0.90,
        "base_mult": 1.28,
        "imar_weights": [0.52, 0.30, 0.05, 0.13],
    },
    {
        "name": "Emek Mahallesi",
        "lat": 41.2625,
        "lon": 32.6808,
        "spread": 0.0050,
        "elev": 540,
        "urban": 0.80,
        "base_mult": 1.15,
        "imar_weights": [0.60, 0.15, 0.08, 0.17],
    },
    {
        "name": "Bağlarbaşı Mahallesi",
        "lat": 41.2645,
        "lon": 32.6960,
        "spread": 0.0065,
        "elev": 585,
        "urban": 0.62,
        "base_mult": 1.18,
        "imar_weights": [0.35, 0.08, 0.15, 0.42],
    },
    {
        "name": "Kirkille Mahallesi",
        "lat": 41.2582,
        "lon": 32.6995,
        "spread": 0.0055,
        "elev": 555,
        "urban": 0.68,
        "base_mult": 1.12,
        "imar_weights": [0.45, 0.10, 0.12, 0.33],
    },
    {
        "name": "Çeşme Mahallesi",
        "lat": 41.2450,
        "lon": 32.6938,
        "spread": 0.0038,
        "elev": 435,
        "urban": 0.82,
        "base_mult": 1.20,
        "imar_weights": [0.45, 0.25, 0.08, 0.22],
    },
    {
        "name": "Camikebir Mahallesi",
        "lat": 41.2468,
        "lon": 32.6908,
        "spread": 0.0038,
        "elev": 445,
        "urban": 0.84,
        "base_mult": 1.24,
        "imar_weights": [0.42, 0.32, 0.06, 0.20],
    },
    {
        "name": "Bostanbükü",
        "lat": 41.2275,
        "lon": 32.6615,
        "spread": 0.0085,
        "elev": 395,
        "urban": 0.58,
        "base_mult": 0.96,
        "imar_weights": [0.42, 0.12, 0.22, 0.24],
    },
    {
        "name": "Aşağıtokatlı",
        "lat": 41.2695,
        "lon": 32.6725,
        "spread": 0.0075,
        "elev": 570,
        "urban": 0.48,
        "base_mult": 0.88,
        "imar_weights": [0.35, 0.08, 0.32, 0.25],
    },
    {
        "name": "Yazıköy",
        "lat": 41.2358,
        "lon": 32.7485,
        "spread": 0.0110,
        "elev": 475,
        "urban": 0.34,
        "base_mult": 0.72,
        "imar_weights": [0.22, 0.05, 0.53, 0.20],
    },
    {
        "name": "Yörük Köyü",
        "lat": 41.2245,
        "lon": 32.7910,
        "spread": 0.0115,
        "elev": 495,
        "urban": 0.25,
        "base_mult": 0.65,
        "imar_weights": [0.16, 0.04, 0.62, 0.18],
    },
    {
        "name": "Konarı",
        "lat": 41.2760,
        "lon": 32.7280,
        "spread": 0.0110,
        "elev": 620,
        "urban": 0.22,
        "base_mult": 0.60,
        "imar_weights": [0.15, 0.03, 0.67, 0.15],
    },
]

# Local Safranbolu reference facilities for offline OSM-equivalent distances
SAFRANBOLU_LANDMARKS: Dict[str, List[Tuple[float, float]]] = {
    "center": [(41.2545, 32.6845)],
    "main_road": [
        (41.2180, 32.6440),
        (41.2320, 32.6590),
        (41.2450, 32.6730),
        (41.2545, 32.6845),
        (41.2640, 32.6950),
        (41.2450, 32.7100),
        (41.2360, 32.7480),
        (41.2250, 32.7900),
    ],
    "park": [
        (41.2555, 32.6820),  # Ata Park
        (41.2460, 32.6960),  # Hıdırlık Tepesi
        (41.2640, 32.6920),  # Bağlar Yeşil Alan
        (41.2595, 32.6775),  # Barış Park
        (41.2300, 32.6620),  # Bostanbükü Park
        (41.2365, 32.7470),  # Yazıköy Park
    ],
    "bus_stop": [
        (41.2545, 32.6845),
        (41.2575, 32.6780),
        (41.2600, 32.6870),
        (41.2515, 32.6910),
        (41.2465, 32.6925),
        (41.2630, 32.6950),
        (41.2280, 32.6610),
        (41.2690, 32.6730),
        (41.2360, 32.7490),
        (41.2250, 32.7910),
    ],
    "school": [
        (41.2560, 32.6860),
        (41.2585, 32.6790),
        (41.2510, 32.6930),
        (41.2635, 32.6815),
        (41.2260, 32.6600),
        (41.2370, 32.7495),
        (41.2650, 32.6980),
    ],
    "hospital": [
        (41.2528, 32.6795),  # Safranbolu Devlet Hastanesi
        (41.2140, 32.6520),  # Karabük Eğitim ve Araştırma corridor
    ],
}

COLUMN_ALIASES: Dict[str, str] = {
    "lat": "latitude",
    "y": "latitude",
    "lon": "longitude",
    "lng": "longitude",
    "x": "longitude",
    "mahalle_koy": "mahalle",
    "neighborhood": "mahalle",
    "imar_durumu_reported": "imar_durumu",
    "zoning": "imar_durumu",
    "area_m2": "m2",
    "alan_m2": "m2",
    "price_tl": "fiyat_tl",
    "fiyat": "fiyat_tl",
    "unit_tl_m2": "tl_m2",
    "price_per_m2": "tl_m2",
    "emsal": "kaks_emsal",
    "kaks": "kaks_emsal",
    "far": "kaks_emsal",
    "height": "gabari",
    "deed_status": "tapu_durumu",
    "viirs": "viirs_ntl",
    "elevation": "elevation_m",
    "dem": "elevation_m",
    "slope": "slope_deg",
}


# ---------------------------------------------------------------------------
# Geospatial Helpers (100% Local)
# ---------------------------------------------------------------------------
def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute great-circle distance in meters between two WGS84 points."""
    r = 6371000.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = (
        math.sin(dphi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    )
    return 2.0 * r * math.atan2(math.sqrt(a), math.sqrt(max(1e-12, 1.0 - a)))


def min_distance_to_points(
    lat: float, lon: float, points: List[Tuple[float, float]]
) -> float:
    """Minimum distance in meters from (lat, lon) to a list of reference coordinates."""
    return min(haversine_m(lat, lon, p_lat, p_lon) for p_lat, p_lon in points)


def compute_local_accessibility(lat: float, lon: float) -> Dict[str, float]:
    """Compute local OSM-equivalent distances (meters) to Safranbolu facilities."""
    return {
        "dist_center_m": round(
            min_distance_to_points(lat, lon, SAFRANBOLU_LANDMARKS["center"]), 1
        ),
        "dist_main_road_m": round(
            min_distance_to_points(lat, lon, SAFRANBOLU_LANDMARKS["main_road"]), 1
        ),
        "dist_park_m": round(
            min_distance_to_points(lat, lon, SAFRANBOLU_LANDMARKS["park"]), 1
        ),
        "dist_bus_stop_m": round(
            min_distance_to_points(lat, lon, SAFRANBOLU_LANDMARKS["bus_stop"]), 1
        ),
        "dist_school_m": round(
            min_distance_to_points(lat, lon, SAFRANBOLU_LANDMARKS["school"]), 1
        ),
        "dist_hospital_m": round(
            min_distance_to_points(lat, lon, SAFRANBOLU_LANDMARKS["hospital"]), 1
        ),
    }


def nearest_mahalle_name(lat: float, lon: float) -> str:
    """Return the nearest Safranbolu mahalle name for a coordinate pair."""
    best = min(
        SAFRANBOLU_MAHALLES,
        key=lambda m: haversine_m(lat, lon, m["lat"], m["lon"]),
    )
    return best["name"]


def interpolate_spatial_features(
    lat: float, lon: float, reference_df: pd.DataFrame, k: int = 8
) -> Dict[str, float]:
    """IDW-interpolate remote sensing and terrain features locally from reference parcels."""
    rs_cols = ["ndvi", "ndbi", "mndwi", "viirs_ntl", "elevation_m", "slope_deg"]
    if reference_df.empty or not all(c in reference_df.columns for c in rs_cols):
        return {
            "ndvi": 0.35,
            "ndbi": 0.05,
            "mndwi": -0.18,
            "viirs_ntl": 12.0,
            "elevation_m": 495.0,
            "slope_deg": 6.5,
        }

    lats = reference_df["latitude"].to_numpy(dtype=float)
    lons = reference_df["longitude"].to_numpy(dtype=float)
    # Fast local equirectangular approximation in meters around Safranbolu (41.25 N)
    dlat = (lats - lat) * 111320.0
    dlon = (lons - lon) * 111320.0 * math.cos(math.radians(41.25))
    dists = np.sqrt(dlat**2 + dlon**2)

    k_eff = min(k, len(dists))
    idx = np.argpartition(dists, k_eff - 1)[:k_eff]
    weights = 1.0 / np.maximum(dists[idx], 25.0) ** 1.5
    weights = weights / weights.sum()

    result: Dict[str, float] = {}
    for col in rs_cols:
        vals = reference_df[col].to_numpy(dtype=float)[idx]
        result[col] = round(float(np.dot(weights, vals)), 3)
    return result


# ---------------------------------------------------------------------------
# Synthetic Demo Dataset Generator (Safranbolu, Karabük)
# ---------------------------------------------------------------------------
def generate_demo_safranbolu_data(n_samples: int = 300, seed: int = 42) -> pd.DataFrame:
    """
    Generate realistic synthetic land parcel valuation data for Safranbolu, Karabük.
    Used automatically when real data/ files are not present yet.
    """
    rng = np.random.default_rng(seed)

    mahalle_weights = np.array(
        [
            0.11,  # Yeni Mahalle
            0.09,  # Barış
            0.09,  # Esentepe
            0.08,  # Atatürk
            0.08,  # Emek
            0.09,  # Bağlarbaşı
            0.07,  # Kirkille
            0.05,  # Çeşme
            0.05,  # Camikebir
            0.09,  # Bostanbükü
            0.05,  # Aşağıtokatlı
            0.07,  # Yazıköy
            0.04,  # Yörük
            0.04,  # Konarı
        ],
        dtype=float,
    )
    mahalle_weights /= mahalle_weights.sum()

    chosen_indices = rng.choice(
        len(SAFRANBOLU_MAHALLES), size=n_samples, p=mahalle_weights
    )

    records: List[Dict[str, Any]] = []
    for idx, m_idx in enumerate(chosen_indices, start=1):
        m = SAFRANBOLU_MAHALLES[int(m_idx)]
        lat = float(
            np.clip(
                rng.normal(m["lat"], m["spread"]),
                SAFRANBOLU_BOUNDS["lat_min"] + 0.01,
                SAFRANBOLU_BOUNDS["lat_max"] - 0.01,
            )
        )
        lon = float(
            np.clip(
                rng.normal(m["lon"], m["spread"] * 1.25),
                SAFRANBOLU_BOUNDS["lon_min"] + 0.01,
                SAFRANBOLU_BOUNDS["lon_max"] - 0.01,
            )
        )

        imar = str(rng.choice(ALLOWED_IMAR, p=m["imar_weights"]))

        # Realistic parcel size, FAR (kaks_emsal), height (gabari), and deed status
        if imar == "Ticari":
            m2 = float(np.round(rng.lognormal(mean=6.35, sigma=0.45), 0))
            m2 = float(np.clip(m2, 220, 4500))
            kaks = float(np.round(rng.choice([1.5, 1.8, 2.0, 2.4, 2.8, 3.0]), 2))
            gabari = float(rng.choice([12.5, 15.5, 18.5, 21.5]))
            tapu = str(rng.choice(ALLOWED_TAPU, p=[0.78, 0.08, 0.14]))
        elif imar == "Konut":
            m2 = float(np.round(rng.lognormal(mean=6.40, sigma=0.48), 0))
            m2 = float(np.clip(m2, 250, 5000))
            kaks = float(np.round(rng.choice([0.9, 1.0, 1.2, 1.5, 1.8]), 2))
            gabari = float(rng.choice([9.5, 12.5, 15.5]))
            tapu = str(rng.choice(ALLOWED_TAPU, p=[0.74, 0.14, 0.12]))
        elif imar == "Villa":
            m2 = float(np.round(rng.lognormal(mean=6.65, sigma=0.42), 0))
            m2 = float(np.clip(m2, 350, 3500))
            kaks = float(np.round(rng.choice([0.3, 0.4, 0.5, 0.6]), 2))
            gabari = float(rng.choice([6.5, 7.5, 9.5]))
            tapu = str(rng.choice(ALLOWED_TAPU, p=[0.84, 0.10, 0.06]))
        else:  # Tarla
            m2 = float(np.round(rng.lognormal(mean=8.05, sigma=0.65), 0))
            m2 = float(np.clip(m2, 600, 25000))
            kaks = float(np.round(rng.choice([0.05, 0.10, 0.15]), 2))
            gabari = float(rng.choice([0.0, 6.5]))
            tapu = str(rng.choice(ALLOWED_TAPU, p=[0.66, 0.32, 0.02]))

        # Local OSM-equivalent distances
        acc = compute_local_accessibility(lat, lon)

        # Remote sensing & terrain features correlated with urbanity and zoning
        urban_factor = m["urban"] + (0.08 if imar in ("Ticari", "Konut") else -0.10)
        urban_factor = float(np.clip(urban_factor, 0.10, 0.98))

        ndvi = float(
            np.round(
                np.clip(
                    0.72 - 0.52 * urban_factor + rng.normal(0, 0.07), -0.05, 0.82
                ),
                3,
            )
        )
        ndbi = float(
            np.round(
                np.clip(
                    -0.28 + 0.58 * urban_factor + rng.normal(0, 0.06), -0.38, 0.48
                ),
                3,
            )
        )
        mndwi = float(
            np.round(np.clip(-0.22 + rng.normal(0, 0.08), -0.45, 0.25), 3)
        )
        viirs_ntl = float(
            np.round(
                np.clip(
                    2.5 + 34.0 * (urban_factor**1.4) + rng.normal(0, 3.0), 0.8, 45.0
                ),
                2,
            )
        )
        elevation_m = float(
            np.round(np.clip(m["elev"] + rng.normal(0, 24.0), 340, 740), 1)
        )
        slope_deg = float(
            np.round(
                np.clip(
                    3.2 + (1.0 - urban_factor) * 8.5 + rng.exponential(2.2), 0.8, 24.0
                ),
                2,
            )
        )

        # Structural fair-value land pricing formula (TL/m² calibrated to Safranbolu market)
        imar_base = {
            "Ticari": 9200.0,
            "Konut": 5600.0,
            "Villa": 4800.0,
            "Tarla": 1050.0,
        }[imar]

        # Accessibility bonuses (explicit, smooth gradients for realistic What-If response)
        center_bonus = 1600.0 * math.exp(-acc["dist_center_m"] / 2600.0)
        road_bonus = 900.0 * math.exp(-acc["dist_main_road_m"] / 1100.0)
        park_bonus = 850.0 * math.exp(-acc["dist_park_m"] / 700.0)
        bus_bonus = 950.0 * math.exp(-acc["dist_bus_stop_m"] / 650.0)
        school_bonus = 450.0 * math.exp(-acc["dist_school_m"] / 900.0)
        hospital_bonus = 350.0 * math.exp(-acc["dist_hospital_m"] / 1800.0)

        # Development rights, deed, terrain & RS contributions
        kaks_effect = 1.0 + 0.30 * kaks
        gabari_effect = 1.0 + 0.010 * gabari
        tapu_mult = {
            "Müstakil Tapulu": 1.08,
            "Kat İrtifaklı": 1.02,
            "Hisseli Tapulu": 0.84,
        }[tapu]
        area_scale = (max(m2, 200.0) / 700.0) ** (-0.10)
        terrain_mult = 1.0 - 0.007 * max(0.0, slope_deg - 4.0)
        ntl_bonus = 35.0 * viirs_ntl
        green_villa_bonus = 750.0 * ndvi if imar == "Villa" else 0.0

        true_tl_m2 = (
            (imar_base * m["base_mult"] * kaks_effect * gabari_effect)
            + center_bonus
            + road_bonus
            + park_bonus
            + bus_bonus
            + school_bonus
            + hospital_bonus
            + ntl_bonus
            + green_villa_bonus
        ) * tapu_mult * area_scale * terrain_mult

        # Realistic market noise: mostly within ±15%, with some underpriced & overpriced listings
        noise_sigma = 0.14
        market_factor = float(np.clip(rng.normal(1.0, noise_sigma), 0.62, 1.48))
        # Inject a handful of clear bargain and overpriced listings for decision support demos
        if idx % 13 == 0:
            market_factor = float(rng.uniform(0.68, 0.81))
        elif idx % 17 == 0:
            market_factor = float(rng.uniform(1.20, 1.40))

        asking_tl_m2 = float(np.round(max(450.0, true_tl_m2 * market_factor), 2))
        fiyat_tl = float(np.round(asking_tl_m2 * m2, -3))
        asking_tl_m2 = float(np.round(fiyat_tl / m2, 2))

        records.append(
            {
                "parcel_id": f"SFB-{idx:04d}",
                "latitude": round(lat, 6),
                "longitude": round(lon, 6),
                "mahalle": m["name"],
                "imar_durumu": imar,
                "m2": m2,
                "fiyat_tl": fiyat_tl,
                "tl_m2": asking_tl_m2,
                "kaks_emsal": kaks,
                "gabari": gabari,
                "tapu_durumu": tapu,
                "ndvi": ndvi,
                "ndbi": ndbi,
                "mndwi": mndwi,
                "viirs_ntl": viirs_ntl,
                "elevation_m": elevation_m,
                "slope_deg": slope_deg,
                **acc,
            }
        )

    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Schema Normalization & Plug-and-Play Loading
# ---------------------------------------------------------------------------
def normalize_dataframe_schema(
    df: pd.DataFrame, reference_df: Optional[pd.DataFrame] = None
) -> pd.DataFrame:
    """
    Normalize incoming DataFrame column names and ensure all model features exist.
    Allows real user datasets with minor naming variations to plug in seamlessly.
    """
    out = df.copy()
    rename_map = {}
    for col in out.columns:
        low = col.strip().lower()
        if low in COLUMN_ALIASES and COLUMN_ALIASES[low] not in out.columns:
            rename_map[col] = COLUMN_ALIASES[low]
        elif low != col and low in ALL_MODEL_FEATURES + [
            "parcel_id",
            "fiyat_tl",
            "tl_m2",
        ]:
            rename_map[col] = low
    if rename_map:
        out = out.rename(columns=rename_map)

    # Drop forbidden PII columns if present in any raw real dataset
    drop_pii = [c for c in out.columns if c.strip().lower() in FORBIDDEN_COLUMNS]
    if drop_pii:
        out = out.drop(columns=drop_pii)

    if "parcel_id" not in out.columns:
        out.insert(0, "parcel_id", [f"SFB-{i:04d}" for i in range(1, len(out) + 1)])

    # Ensure numeric core fields
    for col in ["latitude", "longitude", "m2", "fiyat_tl", "tl_m2", "kaks_emsal", "gabari"]:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")

    if "tl_m2" not in out.columns and {"fiyat_tl", "m2"}.issubset(out.columns):
        out["tl_m2"] = (out["fiyat_tl"] / out["m2"].replace(0, np.nan)).round(2)
    elif "fiyat_tl" not in out.columns and {"tl_m2", "m2"}.issubset(out.columns):
        out["fiyat_tl"] = (out["tl_m2"] * out["m2"]).round(0)

    # Normalize categorical fields
    if "imar_durumu" in out.columns:
        imar_lookup = {v.lower(): v for v in ALLOWED_IMAR}
        out["imar_durumu"] = (
            out["imar_durumu"]
            .astype(str)
            .str.strip()
            .apply(lambda x: imar_lookup.get(x.lower(), x))
        )
    else:
        out["imar_durumu"] = "Konut"

    if "tapu_durumu" not in out.columns:
        out["tapu_durumu"] = "Müstakil Tapulu"
    else:
        out["tapu_durumu"] = out["tapu_durumu"].fillna("Müstakil Tapulu").astype(str)

    if "mahalle" not in out.columns:
        out["mahalle"] = [
            nearest_mahalle_name(float(r.latitude), float(r.longitude))
            for r in out.itertuples()
        ]
    else:
        out["mahalle"] = out["mahalle"].fillna("Yeni Mahalle").astype(str).str.strip()

    if "kaks_emsal" not in out.columns:
        out["kaks_emsal"] = out["imar_durumu"].map(
            {"Ticari": 2.0, "Konut": 1.2, "Villa": 0.4, "Tarla": 0.05}
        ).fillna(0.8)
    else:
        out["kaks_emsal"] = out["kaks_emsal"].fillna(0.5)

    if "gabari" not in out.columns:
        out["gabari"] = out["imar_durumu"].map(
            {"Ticari": 15.5, "Konut": 12.5, "Villa": 6.5, "Tarla": 0.0}
        ).fillna(9.5)
    else:
        out["gabari"] = out["gabari"].fillna(9.5)

    # Compute missing local OSM distances
    acc_cols = [
        "dist_center_m",
        "dist_main_road_m",
        "dist_park_m",
        "dist_bus_stop_m",
        "dist_school_m",
        "dist_hospital_m",
    ]
    missing_acc = [c for c in acc_cols if c not in out.columns or out[c].isna().any()]
    if missing_acc and {"latitude", "longitude"}.issubset(out.columns):
        acc_rows = [
            compute_local_accessibility(float(r.latitude), float(r.longitude))
            for r in out.itertuples()
        ]
        acc_df = pd.DataFrame(acc_rows, index=out.index)
        for col in acc_cols:
            if col not in out.columns:
                out[col] = acc_df[col]
            else:
                out[col] = pd.to_numeric(out[col], errors="coerce").fillna(acc_df[col])

    # Interpolate missing RS / terrain features from reference data or defaults
    rs_cols = ["ndvi", "ndbi", "mndwi", "viirs_ntl", "elevation_m", "slope_deg"]
    missing_rs = [c for c in rs_cols if c not in out.columns or out[c].isna().any()]
    if missing_rs and {"latitude", "longitude"}.issubset(out.columns):
        ref = reference_df if reference_df is not None else out
        rs_rows = [
            interpolate_spatial_features(float(r.latitude), float(r.longitude), ref)
            for r in out.itertuples()
        ]
        rs_df = pd.DataFrame(rs_rows, index=out.index)
        for col in rs_cols:
            if col not in out.columns:
                out[col] = rs_df[col]
            else:
                out[col] = pd.to_numeric(out[col], errors="coerce").fillna(rs_df[col])

    return out


def read_geojson_points(content_or_path: Any) -> pd.DataFrame:
    """Read a Point GeoJSON from a file path, bytes, or string without requiring GDAL."""
    if isinstance(content_or_path, (str, Path)) and Path(content_or_path).exists():
        with open(content_or_path, "r", encoding="utf-8") as f:
            gj = json.load(f)
    elif isinstance(content_or_path, (bytes, bytearray)):
        gj = json.loads(content_or_path.decode("utf-8"))
    elif isinstance(content_or_path, str):
        gj = json.loads(content_or_path)
    else:
        gj = json.load(content_or_path)

    features = gj.get("features", [])
    rows: List[Dict[str, Any]] = []
    for feat in features:
        props = dict(feat.get("properties") or {})
        geom = feat.get("geometry") or {}
        if geom.get("type") == "Point" and len(geom.get("coordinates", [])) >= 2:
            lon, lat = geom["coordinates"][:2]
            props.setdefault("longitude", lon)
            props.setdefault("latitude", lat)
        rows.append(props)
    return pd.DataFrame(rows)


def dataframe_to_geojson(df: pd.DataFrame) -> str:
    """Serialize a parcel valuation DataFrame to a standard WGS84 FeatureCollection GeoJSON."""
    features: List[Dict[str, Any]] = []
    for rec in df.to_dict(orient="records"):
        lat = float(rec["latitude"])
        lon = float(rec["longitude"])
        clean_props: Dict[str, Any] = {}
        for k, v in rec.items():
            if isinstance(v, (np.floating, float)):
                clean_props[k] = None if math.isnan(float(v)) else round(float(v), 4)
            elif isinstance(v, (np.integer, int)):
                clean_props[k] = int(v)
            else:
                clean_props[k] = None if pd.isna(v) else str(v)
        features.append(
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [lon, lat]},
                "properties": clean_props,
            }
        )
    return json.dumps(
        {"type": "FeatureCollection", "name": "safranbolu_land_valuation", "features": features},
        ensure_ascii=False,
        indent=2,
    )


def detect_real_files() -> Dict[str, bool]:
    """Check whether real user dataset and trained model files exist in data/ and model/."""
    return {
        "csv": REAL_CSV_PATH.exists(),
        "geojson": REAL_GEOJSON_PATH.exists(),
        "gpkg": REAL_GPKG_PATH.exists(),
        "model": REAL_MODEL_PATH.exists(),
        "metrics": REAL_METRICS_PATH.exists(),
    }


# ---------------------------------------------------------------------------
# Machine Learning Training & Inference (100% Local)
# ---------------------------------------------------------------------------
def build_rf_pipeline(
    numeric_cols: List[str], categorical_cols: List[str], random_state: int = 42
) -> TransformedTargetRegressor:
    """Create a scikit-learn preprocessing + log-target Random Forest pipeline."""
    num_pipe = Pipeline(steps=[("imputer", SimpleImputer(strategy="median"))])
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_pipe, numeric_cols),
            ("cat", cat_pipe, categorical_cols),
        ],
        remainder="drop",
    )
    rf = RandomForestRegressor(
        n_estimators=180,
        max_depth=14,
        min_samples_leaf=2,
        random_state=random_state,
        n_jobs=-1,
    )
    pipe = Pipeline(steps=[("prep", preprocessor), ("rf", rf)])
    return TransformedTargetRegressor(
        regressor=pipe, func=np.log1p, inverse_func=np.expm1
    )


def train_local_model(
    df: pd.DataFrame,
    version: str = "v1.0-demo",
    random_state: int = 42,
) -> Tuple[Any, Dict[str, Any]]:
    """
    Train a local Random Forest valuation model on `df` predicting `tl_m2`.
    Returns `(fitted_model, metrics_dict)`.
    """
    train_df = df.dropna(subset=["tl_m2"]).copy()
    train_df = train_df[train_df["tl_m2"] > 0]

    num_cols = [c for c in NUMERIC_MODEL_FEATURES if c in train_df.columns]
    cat_cols = [c for c in CATEGORICAL_MODEL_FEATURES if c in train_df.columns]
    feature_cols = num_cols + cat_cols

    X = train_df[feature_cols]
    y = train_df["tl_m2"].astype(float)

    test_size = 0.2 if len(train_df) >= 25 else 0.25
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    eval_model = build_rf_pipeline(num_cols, cat_cols, random_state=random_state)
    eval_model.fit(X_train, y_train)
    y_pred_test = np.maximum(100.0, eval_model.predict(X_test))

    r2 = float(r2_score(y_test, y_pred_test))
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred_test)))
    mae = float(mean_absolute_error(y_test, y_pred_test))
    mape = float(np.mean(np.abs((y_test - y_pred_test) / np.maximum(y_test, 1.0))) * 100.0)

    # Fit final production model on all available validated data
    final_model = build_rf_pipeline(num_cols, cat_cols, random_state=random_state)
    final_model.fit(X, y)

    # Extract aggregated feature importances by original feature name
    feat_imp: Dict[str, float] = {}
    try:
        inner_pipe = final_model.regressor_
        prep = inner_pipe.named_steps["prep"]
        rf = inner_pipe.named_steps["rf"]
        transformed_names = prep.get_feature_names_out()
        raw_importances = rf.feature_importances_
        for t_name, imp in zip(transformed_names, raw_importances):
            clean = t_name.replace("num__", "").replace("cat__", "")
            # Group one-hot encoded columns back to their parent feature
            base = clean
            for c_col in cat_cols:
                if clean.startswith(f"{c_col}_"):
                    base = c_col
                    break
            feat_imp[base] = feat_imp.get(base, 0.0) + float(imp)
        feat_imp = dict(sorted(feat_imp.items(), key=lambda kv: kv[1], reverse=True))
    except Exception:
        feat_imp = {}

    metrics = {
        "model_name": "RandomForestRegressor (Local Log-Target Pipeline)",
        "model_version": version,
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "n_samples": int(len(train_df)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "r2": round(r2, 4),
        "rmse": round(rmse, 2),
        "mae": round(mae, 2),
        "mape": round(mape, 2),
        "features": feature_cols,
        "feature_importances": {k: round(v, 4) for k, v in feat_imp.items()},
    }
    return final_model, metrics


def predict_tl_m2(model: Any, df: pd.DataFrame) -> np.ndarray:
    """
    Predict unit land price (TL/m²) using either our local pipeline or
    a user-supplied pre-trained scikit-learn model/bundle in `model/best_model.pkl`.
    """
    estimator = model
    expected_features: Optional[List[str]] = None
    target_is_log = False

    if isinstance(model, dict):
        estimator = model.get("model") or model.get("pipeline") or model.get("estimator")
        expected_features = model.get("features") or model.get("feature_names")
        target_is_log = bool(model.get("target_log", False))

    if expected_features is None and hasattr(estimator, "feature_names_in_"):
        expected_features = list(estimator.feature_names_in_)

    if expected_features:
        X = pd.DataFrame(index=df.index)
        for col in expected_features:
            if col in df.columns:
                X[col] = df[col]
            else:
                X[col] = 0.0
    else:
        avail = [c for c in ALL_MODEL_FEATURES if c in df.columns]
        X = df[avail].copy()

    preds = np.asarray(estimator.predict(X), dtype=float)
    if target_is_log:
        preds = np.expm1(preds)
    return np.maximum(100.0, np.round(preds, 2))


def classify_value_index(index_val: float) -> str:
    """Assign a clear Price Index class label (study-area median = 100)."""
    if index_val < 70.0:
        return "Very Low (<70)"
    if index_val < 90.0:
        return "Low (70–90)"
    if index_val < 115.0:
        return "Medium (90–115)"
    if index_val < 145.0:
        return "High (115–145)"
    return "Very High (>145)"


def classify_fair_price(diff_pct: float, tolerance: float = 15.0) -> str:
    """Classify asking price vs predicted value using ±15% fair band."""
    if diff_pct < -tolerance:
        return "Underpriced"
    if diff_pct > tolerance:
        return "Overpriced"
    return "Fair"


def enrich_with_predictions(
    df: pd.DataFrame, model: Any
) -> Tuple[pd.DataFrame, float]:
    """
    Run model inference on all parcels and compute:
    - pred_tl_m2, pred_total_tl
    - price_index (study-area median predicted TL/m² = 100)
    - value_class
    - price_diff_pct, ask_to_pred_ratio, fair_price_status
    """
    out = df.copy()
    preds = predict_tl_m2(model, out)
    out["pred_tl_m2"] = preds
    out["pred_total_tl"] = np.round(out["pred_tl_m2"] * out["m2"], 0)

    median_pred = float(np.median(out["pred_tl_m2"]))
    median_pred = max(median_pred, 1.0)

    out["price_index"] = np.round((out["pred_tl_m2"] / median_pred) * 100.0, 1)
    out["value_class"] = out["price_index"].apply(classify_value_index)

    out["price_diff_pct"] = np.round(
        ((out["tl_m2"] - out["pred_tl_m2"]) / np.maximum(out["pred_tl_m2"], 1.0)) * 100.0,
        1,
    )
    out["ask_to_pred_ratio"] = np.round(
        out["tl_m2"] / np.maximum(out["pred_tl_m2"], 1.0), 3
    )
    out["fair_price_status"] = out["price_diff_pct"].apply(classify_fair_price)
    return out, round(median_pred, 2)


def load_initial_system() -> Dict[str, Any]:
    """
    Plug-and-play system bootstrap:
    - Checks data/regression_dataset.csv (or value_points.geojson/.gpkg)
      and model/best_model.pkl (plus model/model_metrics.json).
    - Automatically switches between 'Real Data Mode' and 'Demo Mode' with zero code changes.
    """
    status = detect_real_files()
    real_data_loaded = False
    real_model_loaded = False
    data_source_label = "Synthetic Safranbolu Demo Data (300 parcels)"

    # 1. Load dataset
    if status["csv"]:
        raw_df = pd.read_csv(REAL_CSV_PATH)
        df = normalize_dataframe_schema(raw_df)
        real_data_loaded = True
        data_source_label = f"data/{REAL_CSV_PATH.name}"
    elif status["geojson"]:
        raw_df = read_geojson_points(REAL_GEOJSON_PATH)
        df = normalize_dataframe_schema(raw_df)
        real_data_loaded = True
        data_source_label = f"data/{REAL_GEOJSON_PATH.name}"
    elif status["gpkg"] and HAS_GEOPANDAS:
        gdf = gpd.read_file(REAL_GPKG_PATH)
        if "geometry" in gdf.columns:
            if "latitude" not in gdf.columns:
                gdf["latitude"] = gdf.geometry.y
            if "longitude" not in gdf.columns:
                gdf["longitude"] = gdf.geometry.x
            gdf = pd.DataFrame(gdf.drop(columns=["geometry"]))
        df = normalize_dataframe_schema(gdf)
        real_data_loaded = True
        data_source_label = f"data/{REAL_GPKG_PATH.name}"
    else:
        df = generate_demo_safranbolu_data(n_samples=300, seed=42)

    # 2. Load or train model
    if status["model"]:
        try:
            model = joblib.load(REAL_MODEL_PATH)
            real_model_loaded = True
            if status["metrics"]:
                with open(REAL_METRICS_PATH, "r", encoding="utf-8") as f:
                    metrics = json.load(f)
                metrics.setdefault("model_version", "v1.0-real")
                metrics.setdefault(
                    "trained_at",
                    datetime.fromtimestamp(REAL_MODEL_PATH.stat().st_mtime).strftime(
                        "%Y-%m-%d %H:%M:%S"
                    ),
                )
                metrics.setdefault("n_samples", int(len(df)))
            else:
                # Compute live evaluation metrics against loaded dataset
                y_true = df["tl_m2"].astype(float)
                y_pred = predict_tl_m2(model, df)
                metrics = {
                    "model_name": type(model).__name__,
                    "model_version": "v1.0-real",
                    "trained_at": datetime.fromtimestamp(
                        REAL_MODEL_PATH.stat().st_mtime
                    ).strftime("%Y-%m-%d %H:%M:%S"),
                    "n_samples": int(len(df)),
                    "r2": round(float(r2_score(y_true, y_pred)), 4),
                    "rmse": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 2),
                    "mae": round(float(mean_absolute_error(y_true, y_pred)), 2),
                    "mape": round(
                        float(np.mean(np.abs((y_true - y_pred) / np.maximum(y_true, 1.0))) * 100.0),
                        2,
                    ),
                    "feature_importances": {},
                }
        except Exception:
            version = "v1.0-real-local" if real_data_loaded else "v1.0-demo"
            model, metrics = train_local_model(df, version=version)
    else:
        version = "v1.0-real-local" if real_data_loaded else "v1.0-demo"
        model, metrics = train_local_model(df, version=version)

    enriched_df, median_pred = enrich_with_predictions(df, model)

    if real_data_loaded and real_model_loaded:
        mode = "real"
        mode_label = "Real Data Mode"
    elif real_data_loaded and not real_model_loaded:
        mode = "real_partial"
        mode_label = "Real Data Mode (Local Fallback Model)"
    else:
        mode = "demo"
        mode_label = "Demo Mode"

    return {
        "mode": mode,
        "mode_label": mode_label,
        "data_source": data_source_label,
        "real_data_loaded": real_data_loaded,
        "real_model_loaded": real_model_loaded,
        "df": enriched_df,
        "model": model,
        "metrics": metrics,
        "median_pred_tl_m2": median_pred,
        "version_counter": 0,
        "retrain_history": [
            {
                "version": metrics.get("model_version", "v1.0"),
                "timestamp": metrics.get("trained_at", ""),
                "n_samples": int(len(enriched_df)),
                "r2": metrics.get("r2", 0.0),
                "rmse": metrics.get("rmse", 0.0),
                "mae": metrics.get("mae", 0.0),
                "note": "Initial load",
            }
        ],
    }


def predict_single_location(
    model: Any,
    reference_df: pd.DataFrame,
    median_pred_tl_m2: float,
    latitude: float,
    longitude: float,
    m2: float = 600.0,
    imar_durumu: str = "Konut",
    kaks_emsal: float = 1.2,
    gabari: float = 12.5,
    tapu_durumu: str = "Müstakil Tapulu",
    mahalle: Optional[str] = None,
    feature_overrides: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """
    Build a complete spatial feature vector locally for any coordinate/parcel
    and return predicted TL/m², total TL, Price Index, and feature breakdown.
    """
    acc = compute_local_accessibility(latitude, longitude)
    rs = interpolate_spatial_features(latitude, longitude, reference_df)
    mah = mahalle if mahalle else nearest_mahalle_name(latitude, longitude)

    row: Dict[str, Any] = {
        "latitude": float(latitude),
        "longitude": float(longitude),
        "mahalle": str(mah),
        "imar_durumu": str(imar_durumu),
        "m2": float(m2),
        "kaks_emsal": float(kaks_emsal),
        "gabari": float(gabari),
        "tapu_durumu": str(tapu_durumu),
        **rs,
        **acc,
    }
    if feature_overrides:
        row.update(feature_overrides)

    pred_tl_m2 = float(predict_tl_m2(model, pd.DataFrame([row]))[0])
    pred_total_tl = round(pred_tl_m2 * float(m2), 0)
    price_index = round((pred_tl_m2 / max(median_pred_tl_m2, 1.0)) * 100.0, 1)

    return {
        "features": row,
        "pred_tl_m2": round(pred_tl_m2, 2),
        "pred_total_tl": pred_total_tl,
        "price_index": price_index,
        "value_class": classify_value_index(price_index),
    }


# ---------------------------------------------------------------------------
# Local Vector Grid & Mahalle Polygons (Offline-Capable Thematic Layers)
# ---------------------------------------------------------------------------
def build_valuation_grid_geojson(
    df: pd.DataFrame,
    median_pred_tl_m2: float,
    cell_size_deg_lat: float = 0.0065,
    cell_size_deg_lon: float = 0.0085,
) -> Dict[str, Any]:
    """
    Build a regular polygon grid covering the Safranbolu study area with
    local IDW-interpolated TL/m² and Price Index values per cell.
    Works 100% offline with zero external APIs or GIS dependencies.
    """
    if df.empty:
        return {"type": "FeatureCollection", "features": []}

    lat_min = max(SAFRANBOLU_BOUNDS["lat_min"], float(df["latitude"].min()) - 0.006)
    lat_max = min(SAFRANBOLU_BOUNDS["lat_max"], float(df["latitude"].max()) + 0.006)
    lon_min = max(SAFRANBOLU_BOUNDS["lon_min"], float(df["longitude"].min()) - 0.008)
    lon_max = min(SAFRANBOLU_BOUNDS["lon_max"], float(df["longitude"].max()) + 0.008)

    lats = df["latitude"].to_numpy(dtype=float)
    lons = df["longitude"].to_numpy(dtype=float)
    preds = df["pred_tl_m2"].to_numpy(dtype=float)

    features: List[Dict[str, Any]] = []
    lat_edges = np.arange(lat_min, lat_max, cell_size_deg_lat)
    lon_edges = np.arange(lon_min, lon_max, cell_size_deg_lon)

    cell_id = 0
    for la in lat_edges:
        la_hi = la + cell_size_deg_lat
        c_lat = la + cell_size_deg_lat / 2.0
        for lo in lon_edges:
            lo_hi = lo + cell_size_deg_lon
            c_lon = lo + cell_size_deg_lon / 2.0

            dlat = (lats - c_lat) * 111320.0
            dlon = (lons - c_lon) * 111320.0 * math.cos(math.radians(41.25))
            dists = np.sqrt(dlat**2 + dlon**2)

            # Only render cells within 1,650 m of observed parcels for clean spatial footprint
            min_d = float(dists.min())
            if min_d > 1650.0:
                continue

            in_cell = (lats >= la) & (lats < la_hi) & (lons >= lo) & (lons < lo_hi)
            n_in_cell = int(in_cell.sum())

            if n_in_cell >= 2:
                cell_pred = float(np.median(preds[in_cell]))
            else:
                k = min(6, len(dists))
                idx = np.argpartition(dists, k - 1)[:k]
                w = 1.0 / np.maximum(dists[idx], 80.0) ** 1.6
                cell_pred = float(np.dot(w / w.sum(), preds[idx]))

            p_index = round((cell_pred / max(median_pred_tl_m2, 1.0)) * 100.0, 1)
            cell_id += 1
            features.append(
                {
                    "type": "Feature",
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": [
                            [
                                [round(float(lo), 6), round(float(la), 6)],
                                [round(float(lo_hi), 6), round(float(la), 6)],
                                [round(float(lo_hi), 6), round(float(la_hi), 6)],
                                [round(float(lo), 6), round(float(la_hi), 6)],
                                [round(float(lo), 6), round(float(la), 6)],
                            ]
                        ],
                    },
                    "properties": {
                        "cell_id": f"G-{cell_id:03d}",
                        "mahalle_near": nearest_mahalle_name(c_lat, c_lon),
                        "pred_tl_m2": round(cell_pred, 0),
                        "price_index": p_index,
                        "value_class": classify_value_index(p_index),
                        "parcel_count": n_in_cell,
                    },
                }
            )

    return {"type": "FeatureCollection", "features": features}


def build_mahalle_summary_and_geojson(
    df: pd.DataFrame, median_pred_tl_m2: float
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Aggregate valuation metrics per mahalle and build smooth local octagonal
    zone polygons around each mahalle's spatial footprint (100% offline).
    """
    if df.empty:
        return pd.DataFrame(), {"type": "FeatureCollection", "features": []}

    grp = (
        df.groupby("mahalle", as_index=False)
        .agg(
            parcel_count=("parcel_id", "count"),
            mean_lat=("latitude", "mean"),
            mean_lon=("longitude", "mean"),
            std_lat=("latitude", "std"),
            std_lon=("longitude", "std"),
            median_ask_tl_m2=("tl_m2", "median"),
            median_pred_tl_m2=("pred_tl_m2", "median"),
            mean_pred_tl_m2=("pred_tl_m2", "mean"),
            avg_m2=("m2", "mean"),
        )
        .sort_values("median_pred_tl_m2", ascending=False)
    )
    grp["price_index"] = np.round(
        (grp["median_pred_tl_m2"] / max(median_pred_tl_m2, 1.0)) * 100.0, 1
    )
    grp["value_class"] = grp["price_index"].apply(classify_value_index)

    features: List[Dict[str, Any]] = []
    for row in grp.itertuples():
        c_lat = float(row.mean_lat)
        c_lon = float(row.mean_lon)
        r_lat = float(np.clip((row.std_lat if pd.notna(row.std_lat) else 0.004) * 1.45, 0.0035, 0.011))
        r_lon = float(np.clip((row.std_lon if pd.notna(row.std_lon) else 0.005) * 1.45, 0.0045, 0.014))

        ring = []
        n_sides = 12
        for i in range(n_sides + 1):
            ang = 2.0 * math.pi * (i % n_sides) / n_sides
            ring.append(
                [
                    round(c_lon + r_lon * math.cos(ang), 6),
                    round(c_lat + r_lat * math.sin(ang), 6),
                ]
            )

        features.append(
            {
                "type": "Feature",
                "geometry": {"type": "Polygon", "coordinates": [ring]},
                "properties": {
                    "mahalle": str(row.mahalle),
                    "parcel_count": int(row.parcel_count),
                    "median_pred_tl_m2": round(float(row.median_pred_tl_m2), 0),
                    "median_ask_tl_m2": round(float(row.median_ask_tl_m2), 0),
                    "price_index": float(row.price_index),
                    "value_class": str(row.value_class),
                },
            }
        )

    summary_df = grp[
        [
            "mahalle",
            "parcel_count",
            "median_ask_tl_m2",
            "median_pred_tl_m2",
            "price_index",
            "value_class",
            "avg_m2",
        ]
    ].copy()
    for c in ["median_ask_tl_m2", "median_pred_tl_m2", "avg_m2"]:
        summary_df[c] = summary_df[c].round(1)

    return summary_df, {"type": "FeatureCollection", "features": features}


# ---------------------------------------------------------------------------
# Upload Template, Strict Validation & Retraining
# ---------------------------------------------------------------------------
def generate_upload_template_csv() -> str:
    """Return a clean downloadable CSV template with valid Safranbolu examples (no PII/URLs)."""
    sample = pd.DataFrame(
        [
            {
                "latitude": 41.2552,
                "longitude": 32.6851,
                "mahalle": "Yeni Mahalle",
                "imar_durumu": "Konut",
                "m2": 580,
                "fiyat_tl": 7830000,
                "kaks_emsal": 1.5,
                "gabari": 12.5,
                "tapu_durumu": "Müstakil Tapulu",
            },
            {
                "latitude": 41.2642,
                "longitude": 32.6958,
                "mahalle": "Bağlarbaşı Mahallesi",
                "imar_durumu": "Villa",
                "m2": 820,
                "fiyat_tl": 7790000,
                "kaks_emsal": 0.4,
                "gabari": 6.5,
                "tapu_durumu": "Müstakil Tapulu",
            },
            {
                "latitude": 41.2361,
                "longitude": 32.7492,
                "mahalle": "Yazıköy",
                "imar_durumu": "Tarla",
                "m2": 3200,
                "fiyat_tl": 4480000,
                "kaks_emsal": 0.05,
                "gabari": 0.0,
                "tapu_durumu": "Hisseli Tapulu",
            },
        ]
    )
    return sample.to_csv(index=False)


def validate_uploaded_data(
    file_name: str,
    file_bytes: bytes,
    reference_df: pd.DataFrame,
) -> Tuple[Optional[pd.DataFrame], List[str], List[str]]:
    """
    Validate uploaded CSV or GeoJSON parcel data strictly:
    - Rejects forbidden PII/scraping columns (url, ilan_no, phone, etc.)
    - Checks required columns
    - Checks numeric types & positive/sensible ranges
    - Validates allowed imar_durumu categories
    - Validates Safranbolu coordinate bounding box
    Returns `(validated_enriched_df_or_None, errors, warnings)`.
    """
    errors: List[str] = []
    warnings: List[str] = []

    ext = Path(file_name).suffix.lower()
    try:
        if ext == ".csv":
            raw_df = pd.read_csv(io.BytesIO(file_bytes))
        elif ext in (".geojson", ".json"):
            raw_df = read_geojson_points(file_bytes)
        else:
            return None, [f"Unsupported file format '{ext}'. Please upload a .csv or .geojson file."], []
    except Exception as exc:
        return None, [f"Could not parse uploaded file '{file_name}': {exc}"], []

    if raw_df.empty:
        return None, ["Uploaded file contains zero rows."], []

    # 1. Forbidden PII / listing identifier check (checked BEFORE normalization)
    lower_cols = {c.strip().lower(): c for c in raw_df.columns}
    found_forbidden = [
        orig for low, orig in lower_cols.items() if low in FORBIDDEN_COLUMNS
    ]
    if found_forbidden:
        errors.append(
            "Privacy/Policy Violation — Prohibited column(s) detected: "
            f"{', '.join(found_forbidden)}. Remove URLs, listing numbers (ilan_no), "
            "and personal phone/contact columns before uploading."
        )

    # Apply safe alias normalization (without silently dropping errors)
    df = raw_df.copy()
    rename_map = {}
    for col in df.columns:
        low = col.strip().lower()
        if low in COLUMN_ALIASES and COLUMN_ALIASES[low] not in df.columns:
            rename_map[col] = COLUMN_ALIASES[low]
        elif low != col:
            rename_map[col] = low
    if rename_map:
        df = df.rename(columns=rename_map)

    # 2. Required columns check
    missing_cols = [c for c in REQUIRED_UPLOAD_COLUMNS if c not in df.columns]
    if missing_cols:
        errors.append(
            f"Missing required column(s): {', '.join(missing_cols)}. "
            "Download the CSV template above to see the exact required structure."
        )

    if errors:
        return None, errors, warnings

    # 3. Numeric data type and range validation
    numeric_checks = [
        ("latitude", None, None, "Latitude"),
        ("longitude", None, None, "Longitude"),
        ("m2", 20.0, 500000.0, "Area (m²)"),
        ("fiyat_tl", 25000.0, 2_000_000_000.0, "Total Price (fiyat_tl)"),
        ("kaks_emsal", 0.0, 5.0, "FAR / Emsal (kaks_emsal)"),
        ("gabari", 0.0, 60.0, "Max Height (gabari)"),
    ]
    for col, vmin, vmax, label in numeric_checks:
        coerced = pd.to_numeric(df[col], errors="coerce")
        bad_mask = coerced.isna() | ~np.isfinite(coerced)
        if bad_mask.any():
            bad_rows = [int(i) + 1 for i in df.index[bad_mask][:8]]
            errors.append(
                f"Invalid or missing numeric values in '{col}' ({label}) at row(s): {bad_rows}."
            )
        else:
            df[col] = coerced
            if vmin is not None and (df[col] < vmin).any():
                bad_rows = [int(i) + 1 for i in df.index[df[col] < vmin][:8]]
                errors.append(
                    f"Out-of-range values in '{col}' (< {vmin}) at row(s): {bad_rows}."
                )
            if vmax is not None and (df[col] > vmax).any():
                bad_rows = [int(i) + 1 for i in df.index[df[col] > vmax][:8]]
                errors.append(
                    f"Out-of-range values in '{col}' (> {vmax}) at row(s): {bad_rows}."
                )

    # 4. Safranbolu coordinate bounds check
    if pd.api.types.is_numeric_dtype(df["latitude"]) and pd.api.types.is_numeric_dtype(
        df["longitude"]
    ):
        oob_mask = (
            (df["latitude"] < SAFRANBOLU_BOUNDS["lat_min"])
            | (df["latitude"] > SAFRANBOLU_BOUNDS["lat_max"])
            | (df["longitude"] < SAFRANBOLU_BOUNDS["lon_min"])
            | (df["longitude"] > SAFRANBOLU_BOUNDS["lon_max"])
        )
        if oob_mask.any():
            bad_rows = [int(i) + 1 for i in df.index[oob_mask][:8]]
            errors.append(
                f"Coordinates outside Safranbolu study area "
                f"(Lat {SAFRANBOLU_BOUNDS['lat_min']}–{SAFRANBOLU_BOUNDS['lat_max']}, "
                f"Lon {SAFRANBOLU_BOUNDS['lon_min']}–{SAFRANBOLU_BOUNDS['lon_max']}) "
                f"at row(s): {bad_rows}."
            )

    # 5. Zoning category check
    imar_lookup = {v.lower(): v for v in ALLOWED_IMAR}
    cleaned_imar = df["imar_durumu"].astype(str).str.strip()
    invalid_imar_mask = ~cleaned_imar.str.lower().isin(imar_lookup.keys())
    if invalid_imar_mask.any():
        bad_vals = sorted(cleaned_imar[invalid_imar_mask].unique().tolist())
        errors.append(
            f"Unsupported 'imar_durumu' value(s): {bad_vals}. "
            f"Allowed categories: {', '.join(ALLOWED_IMAR)}."
        )
    else:
        df["imar_durumu"] = cleaned_imar.str.lower().map(imar_lookup)

    # 6. Non-empty mahalle check
    if df["mahalle"].isna().any() or (df["mahalle"].astype(str).str.strip() == "").any():
        bad_rows = [
            int(i) + 1
            for i in df.index[
                df["mahalle"].isna() | (df["mahalle"].astype(str).str.strip() == "")
            ][:8]
        ]
        errors.append(f"Missing 'mahalle' name at row(s): {bad_rows}.")

    if errors:
        return None, errors, warnings

    # 7. Unit price sanity check
    df["tl_m2"] = (df["fiyat_tl"] / df["m2"]).round(2)
    extreme_unit = (df["tl_m2"] < 50.0) | (df["tl_m2"] > 250000.0)
    if extreme_unit.any():
        bad_rows = [int(i) + 1 for i in df.index[extreme_unit][:8]]
        errors.append(
            f"Unrealistic unit price (fiyat_tl / m2 outside 50–250,000 TL/m²) at row(s): {bad_rows}."
        )
        return None, errors, warnings

    # Warnings for optional auto-enriched columns
    if "tapu_durumu" not in df.columns:
        warnings.append(
            "'tapu_durumu' not provided — defaulted to 'Müstakil Tapulu'."
        )
    rs_missing = [
        c
        for c in ["ndvi", "ndbi", "mndwi", "viirs_ntl", "elevation_m", "slope_deg"]
        if c not in df.columns
    ]
    if rs_missing:
        warnings.append(
            "Remote sensing / terrain columns "
            f"({', '.join(rs_missing)}) were not in the upload and will be "
            "interpolated locally from neighboring Safranbolu parcels."
        )

    # Assign unique parcel IDs and enrich spatial/RS features locally
    next_id = len(reference_df) + 1
    df["parcel_id"] = [f"UPL-{next_id + i:04d}" for i in range(len(df))]
    enriched = normalize_dataframe_schema(df, reference_df=reference_df)
    return enriched, [], warnings


def retrain_with_new_data(
    state: Dict[str, Any], new_df: pd.DataFrame
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Append validated data, retrain the local ML model, regenerate predictions &
    Price Index, and return `(updated_state, comparison_summary)`.
    In Real Data Mode, persists updated artifacts with a timestamped backup.
    In Demo Mode, keeps updates cleanly in session state so real-file detection stays intact.
    """
    old_df = state["df"]
    old_metrics = state["metrics"]
    old_median = state["median_pred_tl_m2"]

    # Keep only base schema columns before concatenating
    keep_cols = [
        "parcel_id",
        "latitude",
        "longitude",
        "mahalle",
        "imar_durumu",
        "m2",
        "fiyat_tl",
        "tl_m2",
        "kaks_emsal",
        "gabari",
        "tapu_durumu",
        "ndvi",
        "ndbi",
        "mndwi",
        "viirs_ntl",
        "elevation_m",
        "slope_deg",
        "dist_center_m",
        "dist_main_road_m",
        "dist_park_m",
        "dist_bus_stop_m",
        "dist_school_m",
        "dist_hospital_m",
    ]
    base_old = old_df[[c for c in keep_cols if c in old_df.columns]].copy()
    base_new = new_df[[c for c in keep_cols if c in new_df.columns]].copy()
    combined = pd.concat([base_old, base_new], ignore_index=True)

    new_counter = int(state.get("version_counter", 0)) + 1
    suffix = "real" if state.get("real_data_loaded") else "demo"
    new_version = f"v1.{new_counter}-{suffix}"

    new_model, new_metrics = train_local_model(combined, version=new_version)
    new_enriched_df, new_median = enrich_with_predictions(combined, new_model)

    # Persist to disk ONLY if already operating in Real Data Mode
    persisted_to_disk = False
    if state.get("real_data_loaded"):
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        ts_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
        if REAL_MODEL_PATH.exists():
            shutil.copy2(REAL_MODEL_PATH, MODEL_DIR / f"best_model_backup_{ts_tag}.pkl")
        combined.to_csv(REAL_CSV_PATH, index=False)
        joblib.dump(new_model, REAL_MODEL_PATH)
        with open(REAL_METRICS_PATH, "w", encoding="utf-8") as f:
            json.dump(new_metrics, f, ensure_ascii=False, indent=2)
        persisted_to_disk = True

    history = list(state.get("retrain_history", []))
    history.append(
        {
            "version": new_version,
            "timestamp": new_metrics["trained_at"],
            "n_samples": int(len(new_enriched_df)),
            "r2": new_metrics["r2"],
            "rmse": new_metrics["rmse"],
            "mae": new_metrics["mae"],
            "note": f"Retrained with +{len(base_new)} validated parcel(s)",
        }
    )

    updated_state = dict(state)
    updated_state.update(
        {
            "df": new_enriched_df,
            "model": new_model,
            "metrics": new_metrics,
            "median_pred_tl_m2": new_median,
            "version_counter": new_counter,
            "retrain_history": history,
        }
    )

    comparison = {
        "before_version": old_metrics.get("model_version", "v1.0"),
        "after_version": new_version,
        "before_timestamp": old_metrics.get("trained_at", "—"),
        "after_timestamp": new_metrics["trained_at"],
        "before_n": int(len(old_df)),
        "after_n": int(len(new_enriched_df)),
        "added_n": int(len(base_new)),
        "before_r2": float(old_metrics.get("r2", 0.0)),
        "after_r2": float(new_metrics["r2"]),
        "before_rmse": float(old_metrics.get("rmse", 0.0)),
        "after_rmse": float(new_metrics["rmse"]),
        "before_mae": float(old_metrics.get("mae", 0.0)),
        "after_mae": float(new_metrics["mae"]),
        "before_median_tl_m2": float(old_median),
        "after_median_tl_m2": float(new_median),
        "persisted_to_disk": persisted_to_disk,
    }
    return updated_state, comparison
