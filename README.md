# A GIS and ML-Based Land Parcel Valuation System for Decision Support

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25461184.svg)](https://doi.org/10.5281/zenodo.25461184)

**Study Area:** Safranbolu, Karabük, Türkiye  
**Course:** CME434 Geographic Information Systems, Karabük University  
**Group Members:** Hala Afana (`2310213511`), Leyan Mamou (`2110213619`), Aisha Alchihabi (`2210213595`)  
**Supervisor:** Dr. Öğr. Üyesi Sohaib K. M. Abujayyab  

> **Disclaimer:** *Note: These results are for guidance only and do not constitute an official appraisal by a licensed valuation expert.*

## Live Web Application

- **Hosted Streamlit App:** https://gis-project-jzjfw3yrdcxwvchnayf9d9.streamlit.app

---

## Overview

This is a **100% standalone, interactive Web GIS Decision Support System (DSS)** built with **Python, Streamlit, and Folium/Leaflet** for land parcel valuation in **Safranbolu, Karabük, Türkiye**.

- **Zero External APIs at Runtime:** All ML inference, spatial interpolation, coordinate validation, data uploads, model retraining, and vector grid/mahalle heatmap generation run **100% locally**.
- **Offline-First Mapping:** Renders cleanly offline using local Safranbolu study-area polygons, road corridors, coordinate graticule, valuation grids, and mahalle zones. OpenStreetMap is included **only** as an optional, toggleable background layer.
- **Seamless Plug-and-Play Mode:** Automatically detects real files in `data/` and `model/`. When those files are not present yet, it launches immediately in **Demo Mode** using 300 realistic synthetic Safranbolu parcels and a locally trained Random Forest model.

---

## Project Structure

```text
GIS-PROJECT/
├── app.py                   # Main Streamlit Web GIS DSS application
├── utils.py                 # Plug-and-play loader, synthetic generator, ML pipeline, validation & GIS layers
├── requirements.txt         # Pinned dependencies for local & Streamlit Community Cloud deployment
├── README.md                # Setup, plug-and-play guide, and deployment instructions
├── data/
│   └── .gitkeep             # Drop regression_dataset.csv / value_points.geojson (.gpkg) here
└── model/
    └── .gitkeep             # Drop best_model.pkl and model_metrics.json here
```

---

## Core Features

1. **Interactive Valuation Map & Land Price Index:**
   - Regular valuation grid & mahalle choropleth heatmap showing predicted `TL/m²` and the **Land Price Index** (study-area median = **100**) with a cartographic legend.
   - Click **any coordinate** on the map or select a parcel marker to inspect predicted value, Price Index, and feature breakdown.
   - Filter by `imar_durumu` (`Konut`, `Ticari`, `Tarla`, `Villa`), Value Class, and `mahalle`.
2. **Fair-Price Check (For Buyers):**
   - Inspect an existing listing or input custom parcel parameters (`latitude`, `longitude`, `m²`, `imar_durumu`, `kaks_emsal`, `gabari`, `tapu_durumu`, asking price).
   - Classifies each parcel as **Underpriced** (`< -15%`), **Fair** (`within ±15%`), or **Overpriced** (`> +15%`) with percentage difference and a ±15% band chart.
3. **Search & Best-Value Listings:**
   - Filter by max budget (`TL`), area range (`m²`), and `imar_durumu`.
   - Ranks and highlights top deals (lowest `asking / predicted` ratio) on both the interactive map and sortable table.
4. **What-If Scenario Simulation:**
   - Adjust `kaks_emsal`, `gabari`, `imar_durumu`, `tapu_durumu`, or simulate new urban amenities (new park nearby, new public transit station, improved road access) and immediately inspect the predicted valuation and `% change` vs. baseline.
5. **Upload New Data & Retrain Model:**
   - Downloadable CSV template (excludes `url`, `ilan_no`, and personal contact info).
   - Upload CSV or GeoJSON with strict validation (schema, data types, privacy/PII rejection, and Safranbolu coordinate bounds `Lat 41.15–41.45, Lon 32.50–32.95`).
   - One-click **"Retrain Model"** appends validated parcels, retrains locally, regenerates predictions & Price Index maps, and displays a **Before vs. After R² & RMSE comparison table** with new model version and timestamp.
6. **Download Valuation Results:**
   - Export filtered results as **CSV**, GIS-ready **GeoJSON**, or a **Mahalle Price Index Summary CSV**.

---

## Running Locally

### 1. Create a virtual environment (recommended)
```bash
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Launch the Web GIS app
```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`.

---

## Switching from Demo Mode to Real Data Mode (Plug-and-Play)

No code changes are required. Simply copy your finalized dataset and model files into the exact paths below and restart (or clear cache in) Streamlit:

| File Path | Required? | Description |
| :--- | :--- | :--- |
| `data/regression_dataset.csv` | **Primary** | Cleaned Safranbolu modeling dataset (`latitude`, `longitude`, `mahalle`, `imar_durumu`, `m2`, `fiyat_tl`, `tl_m2`, `kaks_emsal`, `gabari`, `tapu_durumu`, remote sensing features `ndvi`, `ndbi`, `mndwi`, `viirs_ntl`, `elevation_m`, `slope_deg`, and OSM distances `dist_center_m`, `dist_main_road_m`, `dist_park_m`, `dist_bus_stop_m`, `dist_school_m`, `dist_hospital_m`). |
| `data/value_points.geojson` *(or `.gpkg`)* | Optional | Used automatically if `regression_dataset.csv` is absent. |
| `model/best_model.pkl` | Optional | Trained scikit-learn pipeline/estimator saved with `joblib.dump(...)`. If omitted while real data exists, the app automatically trains a local Random Forest model on your real CSV. |
| `model/model_metrics.json` | Optional | JSON metadata (`r2`, `rmse`, `mae`, `model_version`, `trained_at`). If omitted, metrics are computed locally on load. |

Once these files are placed in `data/` and `model/`, the header badge automatically switches from **DEMO MODE** to **REAL DATA MODE**.

> **Note:** Common column aliases (`area_m2` → `m2`, `mahalle_koy` → `mahalle`, `imar_durumu_reported` → `imar_durumu`, `emsal` → `kaks_emsal`, `unit_tl_m2` → `tl_m2`) are normalized automatically, and prohibited PII columns (`url`, `ilan_url`, `ilan_no`, `phone`, `telefon`) are stripped/rejected.

---

## Deploying to Streamlit Community Cloud

1. Push this repository (`app.py`, `utils.py`, `requirements.txt`, `README.md`, `data/`, `model/`) to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io), select your repository and branch, and set **Main file path** to `app.py`.
3. Click **Deploy**. The application runs standalone out-of-the-box in Demo Mode and automatically upgrades when you commit your real `data/` and `model/` files.
