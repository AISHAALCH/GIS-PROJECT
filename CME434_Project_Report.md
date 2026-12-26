# CME434 Project Report: A GIS and ML-Based Land Parcel Valuation System for Decision Support

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25461184.svg)](https://doi.org/10.5281/zenodo.25461184)

---

## Project Information

| Field | Details |
| :--- | :--- |
| **Project Title** | A GIS and ML-Based Land Parcel Valuation System for Decision Support |
| **Study Area** | Safranbolu, Karabük, Türkiye (centered at 41.2508° N, 32.6835° E) |
| **Course** | CME434 — Geographic Information Systems |
| **University & Department** | Karabük University, Department of Computer Engineering |
| **Group Members** | **Hala Afana** (`2310213511`)<br>**Leyan Mamou** (`2110213619`)<br>**Aisha Alchihabi** (`2210213595`) |
| **Supervisor** | Dr. Öğr. Üyesi Sohaib K. M. Abujayyab |
| **Live Web Application** | https://gis-project-jzjfw3yrdcxwvchnayf9d9.streamlit.app |
| **GitHub Repository** | https://github.com/AISHAALCH/GIS-PROJECT |
| **Zenodo Archival DOI** | https://doi.org/10.5281/zenodo.25461184 |

> **Disclaimer:** *Results shown in this application are for guidance only and do NOT constitute an official appraisal by a licensed valuation expert.*

---

## 1. Executive Summary

This report documents the design, engineering, verification, and cloud deployment of our standalone **Web GIS Decision Support System (DSS)** for land parcel valuation in **Safranbolu, Karabük, Türkiye**.

Developed with **Python, Streamlit, Folium/Leaflet, Altair, and scikit-learn**, the platform transforms spatial land parcel data and machine-learning valuation outputs into an interactive decision-support environment for **land buyers, appraisers, urban planners, and local municipalities**. The system runs **100% locally with zero runtime external API dependencies**, renders cleanly offline using local vector layers and valuation grids, provides a **seamless Plug-and-Play Demo/Real Data architecture**, and is publicly deployed on **Streamlit Community Cloud** with a citable **Zenodo DOI archive**.

---

## 2. System Architecture & Course Compliance

### 2.1 Standalone Backend & Offline-First Cartography
- **Zero External APIs at Runtime:** All prediction, spatial interpolation (IDW), accessibility distance calculation (Haversine), data validation, model retraining, and GeoJSON/CSV export run 100% locally. No Google Earth Engine, Google Maps API, or external web services are called at runtime.
- **Offline-Capable Interactive Mapping:** Maps initialize with `tiles=None` on a clean cartographic canvas using locally generated vector layers:
  - Safranbolu study-area boundary polygon
  - Local coordinate graticule
  - Simplified D755 Karabük–Safranbolu corridor and main local roads
  - Regular valuation grid choropleth (`268` cells) and `14` Mahalle valuation zones
  - Color-coded parcel markers and a floating **Land Price Index** legend
- **Optional Online Basemap:** OpenStreetMap is available strictly as an optional toggleable background layer in the sidebar (`OFF` by default).

### 2.2 Persistent Branding & Mandatory Disclaimer
Placed immediately after `st.set_page_config(...)` in `app.py` so it renders unconditionally on every page:
- **Persistent Sidebar:** CME434 – GIS Final Project, Karabük University (Department of Computer Engineering), Project Title, all three Group Members with student IDs, Supervisor name, module navigation, map basemap toggle, and live Active Model Status card.
- **Mandatory Disclaimer Banner (`st.warning`):** Displayed at the top of every view stating that results are for guidance only and do not constitute an official appraisal.

### 2.3 Plug-and-Play Demo Mode vs. Real Data Mode
`utils.py` checks `data/` and `model/` on startup:
- **Demo Mode (Out-of-the-Box):** When `data/regression_dataset.csv` and `model/best_model.pkl` are absent, automatically generates 300 realistic synthetic Safranbolu parcels across 14 authentic neighborhoods and trains a local Random Forest pipeline.
- **Real Data Mode:** Automatically switches when finalized files are placed in `data/` and `model/`, normalizing common column aliases (`area_m2 → m2`, `mahalle_koy → mahalle`, `imar_durumu_reported → imar_durumu`, `emsal → kaks_emsal`, `unit_tl_m2 → tl_m2`) with zero code changes.
- A persistent header status badge (`DEMO MODE` / `REAL DATA MODE`) clearly communicates the active mode on every page.

### 2.4 Architecture Flow

```mermaid
flowchart TD
    A["Local Files: data/ & model/"] --> B{"Plug-and-Play Loader (utils.py)"}
    B -->|"Real files found"| C["Real Data Mode"]
    B -->|"Files absent"| D["Demo Mode<br/>(300 Synthetic Safranbolu Parcels + Local RF)"]
    C --> E["Local ML & GIS Engine<br/>(Predictions, Price Index, Grid & Mahalle GeoJSON)"]
    D --> E
    E --> F["Streamlit + Folium Web GIS DSS (app.py)"]
    F --> M1["1. Valuation Map & Price Index"]
    F --> M2["2. Fair-Price Check (Buyers)"]
    F --> M3["3. Search & Best-Value Listings"]
    F --> M4["4. What-If Scenario Simulation"]
    F --> M5["5. Upload Data & Retrain Model"]
    F --> M6["6. Download Valuation Results"]
    M5 -->|"Validated CSV / GeoJSON"| E
```

---

## 3. Repository Structure

| Path | Role & Contents |
| :--- | :--- |
| `app.py` | Main multipage Streamlit + Folium/Leaflet Web GIS application (6 interactive decision-support modules). |
| `utils.py` | Plug-and-play data/model loader, synthetic Safranbolu generator, local ML training/inference pipeline, IDW interpolation, Haversine distances, offline grid/mahalle GeoJSON builders, strict upload validator, and retraining engine. |
| `requirements.txt` | Clean, wheel-friendly runtime dependencies for local execution and Streamlit Community Cloud (`streamlit`, `folium`, `streamlit-folium`, `branca`, `altair`, `pandas`, `numpy`, `scikit-learn`, `joblib`, `geopandas`, `shapely`, `pyogrio`). |
| `requirements-pipeline.txt` | Separated optional offline analysis/GIS pipeline dependencies (`rasterio`, `osmium`, `shap`, `libpysal`, `esda`, `lightgbm`, `xgboost`, etc.) used by `src/` and `notebooks/`. |
| `README.md` | Project documentation with Zenodo DOI badge, live Streamlit app URL, group roster, folder directory, and key spatial/ML results. |
| `data/` & `data/processed/` | Dataset directory including the team's processed Safranbolu files (`regression_dataset.csv`, `value_points.geojson/.gpkg/.shp`, `lisa_clusters.geojson`, 30 m GeoTIFFs, OSM & Sentinel-2 layers). |
| `model/` & `models/` | Model directory for `best_model.pkl` / `best_model.joblib`, `model_meta.json`, model comparisons, and SHAP importance outputs. |
| `src/`, `notebooks/`, `gee/`, `docs/` | End-to-end spatial analysis & modeling pipeline (Moran's I = `0.512`, `p = 0.001`; LightGBM spatial block CV `R²_log = 0.708`, `RMSE = 2,887 TL/m²`). |

---

## 4. Valuation Methodology & Local ML Engine

### 4.1 Feature Set
- **Spatial & Neighborhood:** `latitude`, `longitude`, `mahalle` (14 Safranbolu neighborhoods: *Yeni Mahalle, Barış, Esentepe, Atatürk, Emek, Bağlarbaşı, Kirkille, Çeşme, Camikebir, Bostanbükü, Aşağıtokatlı, Yazıköy, Yörük Köyü, Konarı*).
- **Parcel & Zoning:** `imar_durumu` (`Konut`, `Ticari`, `Tarla`, `Villa`), `m2`, `fiyat_tl`, `tl_m2`, `kaks_emsal`, `gabari`, `tapu_durumu` (`Müstakil Tapulu`, `Hisseli Tapulu`, `Kat İrtifaklı`).
- **Remote Sensing & Terrain:** `ndvi`, `ndbi`, `mndwi`, `viirs_ntl`, `elevation_m`, `slope_deg` (IDW-interpolated locally when evaluating arbitrary map clicks or minimal uploads).
- **Local Accessibility (OSM-Equivalent):** `dist_center_m`, `dist_main_road_m`, `dist_park_m`, `dist_bus_stop_m`, `dist_school_m`, `dist_hospital_m` (computed locally via Haversine distance).

### 4.2 Land Price Index & Fair-Price Evaluation
- **Land Price Index (Study-Area Median = 100):**
  $$\text{Price Index}_i = \frac{\widehat{\text{TL/m}^2}_i}{\text{Median}\left(\widehat{\text{TL/m}^2}\right)} \times 100$$
  Mapped to a 5-tier diverging cartographic scale:
  - **Very Low (`<70`):** `#2b83ba` (Blue)
  - **Low (`70–90`):** `#74add1` (Light Blue)
  - **Medium (`90–115`):** `#fdae61` (Orange)
  - **High (`115–145`):** `#f46d43` (Coral)
  - **Very High (`>145`):** `#d7191c` (Red)

- **Fair-Price Check (±15% Band):**
  $$\Delta\%_i = \frac{\text{Asking TL/m}^2_i - \widehat{\text{TL/m}^2}_i}{\widehat{\text{TL/m}^2}_i} \times 100$$
  - **Underpriced:** $\Delta\% < -15\%$ · **Fair:** $-15\% \le \Delta\% \le +15\%$ · **Overpriced:** $\Delta\% > +15\%$

### 4.3 Local Fallback ML Model & Verified Demo Baseline
- **Pipeline:** `TransformedTargetRegressor` (`log1p`/`expm1`) wrapping `ColumnTransformer` (`SimpleImputer` + `OneHotEncoder`) and `RandomForestRegressor` (`n_estimators=180`, `max_depth=14`, `min_samples_leaf=2`, `random_state=42`).
- **Verified Baseline Metrics (Demo Mode, 300 parcels):**
  - Test Set **$R^2$:** `0.8796` | **RMSE:** `3,267.8 TL/m²`
  - **Study-Area Median (Index = 100):** `12,952 TL/m²`
  - **Median TL/m² by Zoning:** Tarla `2,107` · Villa `9,703` · Konut `14,642` · Ticari `28,129`
  - **Fair-Price Breakdown:** Fair `264` · Overpriced `22` · Underpriced `14`
  - **Offline Spatial Footprint:** `268` regular grid cells and `14` mahalle valuation zone polygons

---

## 5. Interactive Web GIS Modules Implemented

1. **Valuation Map & Price Index:**
   - Interactive Folium/Leaflet map supporting **Regular Grid Heatmap**, **Mahalle Valuation Zones**, or **Both**, with parcel markers and floating Price Index legend.
   - Filters for `imar_durumu`, `value_class`, and `mahalle`.
   - Click any map coordinate for instant local ML valuation (with configurable parcel assumptions) or click/select any listing for full parcel, remote sensing, and accessibility details, plus an expandable Mahalle Price Index table.
2. **Fair-Price Check (For Buyers):**
   - Evaluates either an existing listing or custom parcel parameters (`mahalle`, coordinates, `m²`, `imar_durumu`, `kaks_emsal`, `gabari`, `tapu_durumu`, asking price).
   - Outputs a color-coded verdict banner (**Underpriced / Fair / Overpriced**), percentage difference, ±15% Fair Band Altair chart, and location mini-map.
3. **Search & Best-Value Listings:**
   - Filters parcels by max budget (`TL`), area range (`m²`), zoning, and Top-N deal count.
   - Ranks results by lowest `asking / predicted` ratio, highlighting top deals with numbered minimalist SVG map badges and an interactive ranked table.
4. **What-If Scenario Simulation:**
   - Modifies `imar_durumu`, `tapu_durumu`, `kaks_emsal`, `gabari`, and infrastructure distances (`dist_park_m`, `dist_bus_stop_m`, `dist_main_road_m`), including one-click presets for adding a **New Park Nearby (150 m)** or **Public Transit Stop (150 m)**.
   - Displays immediate Baseline vs. Simulated `TL/m²`, Total Value (`TL`), Price Index, `% change`, Altair comparison chart, and modified feature summary.
5. **Upload New Data & Retrain Model:**
   - Downloadable CSV template matching the required clean schema (strictly excluding `url`, `ilan_no`, and personal contact info).
   - Strict local validator for `.csv` and `.geojson` files enforcing:
     - **Privacy Guard:** Rejects `url`, `ilan_url`, `link`, `ilan_no`, `listing_id`, `phone`, `telefon`, `tel`, `cep_telefonu`, `gsm`, `owner_name`, `satici`, `email`, `eposta`.
     - **Schema, Type & Range Checks:** Required columns, numeric sanity, allowed `imar_durumu` values.
     - **Safranbolu Coordinate Bounds:** `Lat 41.15–41.45`, `Lon 32.50–32.95` with exact row-level error reporting.
   - **Retrain Model:** Appends validated records, retrains locally, regenerates predictions and Price Index maps across all pages, and displays a **Before vs. After comparison table** (`R²`, `RMSE`, `MAE`, dataset size, median `TL/m²`, new version, and timestamp) alongside model version history and feature importances.
6. **Download Valuation Results:**
   - Filterable export to **CSV** (`safranbolu_valuation_results.csv`), GIS-ready **GeoJSON** (`safranbolu_value_points.geojson`), and **Mahalle Price Index Summary CSV** (`safranbolu_mahalle_price_index.csv`).

---

## 6. UI/UX Refinement, QA Testing & Deployment Troubleshooting

### 6.1 Visual & Cartographic Design
- Replaced all colorful multi-hue Unicode emojis across the UI with **unified monochrome Google Material Symbols (`:material/...:`)** styled in a calm slate-teal accent (`#356070`) and custom minimalist SVG pins/numbered badges on Folium maps.
- Retained the **5-tier colorful diverging Blue → Orange → Red heatmap** on the valuation map for rapid visual differentiation of low- vs. high-value parcels.

### 6.2 Bugs Caught & Fixed
1. **What-If Slider Bounds Crash (`StreamlitAPIException`):** Parcels located `< 50 m` from a bus stop (`25.0 m`) or main road (`39.2 m`) violated the initial `min_value=50.0` slider bound. Fixed by setting `min_value=0.0`, dynamic upper bounds, and parcel-scoped widget state keys (`key=f"wi_..._{pid}"`).
2. **Streamlit 1.67 Deprecation Warnings:** Migrated all native Streamlit components (`st.dataframe`, `st.altair_chart`, `st.button`, `st.download_button`) from `use_container_width=True` to `width="stretch"`.
3. **Static Type Safety & Filter Guards:** Added `elif validated_df is not None:` checks and safe min/max clamping on budget, area, and Price Index sliders.
4. **Post-Merge Streamlit Community Cloud Outage:** A team merge (`df46307`) overwrote `README.md` (removing the Zenodo DOI badge & live URL) and `requirements.txt` (removing `streamlit`, `folium`, `streamlit-folium`, `altair`, and adding Linux-incompatible exact pins like `osmium==4.4.0`). Fixed by restoring the Zenodo badge and live URL in `README.md`, separating pipeline dependencies into `requirements-pipeline.txt`, and restoring clean Streamlit Cloud runtime pins in `requirements.txt`.

### 6.3 Automated Verification
- **Backend & Validation Suite:** Verified Demo Mode bootstrap, Price Index normalization (`median = 100`), zero external tile URLs in offline map HTML, What-If sensitivity (`15,385 → 30,041 TL/m²`), valid CSV/GeoJSON uploads, PII/out-of-bounds/invalid-zoning rejection, and local retraining (`v1.0-demo → v1.1-demo`).
- **Streamlit `AppTest`:** Passed across all 6 pages and interactive states with **zero exceptions**, **zero deprecation warnings**, and confirmed persistent sidebar branding and disclaimer visibility on every page.

---

## 7. Key Git Commit History (`main`)

| Commit | Summary |
| :--- | :--- |
| `d5751c4` | Initialize core Web GIS valuation app (`app.py`, `utils.py`, `requirements.txt`, `README.md`) |
| `5f430f6` (`v1.0.0`) | Fix What-If slider bounds, widget keys, and Streamlit 1.67 `width="stretch"` compatibility |
| `a72f11a` | Add Zenodo DOI badge (`10.5281/zenodo.25461184`) to `README.md` |
| `889d9c7` | Add live Streamlit Community Cloud URL to `README.md` |
| `401a8be` | Update UI with calm unified Material icons and custom minimalist SVG map markers |
| `df46307` | Merge team spatial data layers, notebooks, `src/` pipeline, and LightGBM modeling artifacts |
| `8c71456` | Restore Zenodo DOI badge and live Streamlit URL in `README.md` after merge |
| `82d9b47` | Fix Streamlit Cloud `requirements.txt` and separate pipeline packages into `requirements-pipeline.txt` |
| `41f5cc5` | Restore colorful 5-tier diverging heatmap palette on map while preserving calm unified UI icons |
