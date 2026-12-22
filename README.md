# A GIS and ML-Based Land Parcel Valuation System for Decision Support
### Study area: Safranbolu (Karabük), Türkiye

**Course:** CME434 Geographic Information Systems, Karabük University — Department of Computer Engineering
**Supervisor: Dr. Öğr. Üyesi Sohaib K. M. Abujayyab**

| Group member | Student number |
|---|---|
| Hala Afana | 2310213511 |
| Leyan Mamou | 2110213619 |
| Aisha Alchihabi | 2210213595 |

🌐 **Hosted system:** `https://YOUR-APP-URL` &nbsp;·&nbsp; 📦 **Zenodo DOI:** [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.XXXXXXX.svg)](https://doi.org/10.5281/zenodo.XXXXXXX)

> ⚠️ Results are guidance only and are **not an official appraisal** by a licensed valuation expert.

---

## What it does
The system estimates the land value (**TL/m²** and a **price index**, study-area median = 100) at any location in Safranbolu.
It uses 299 manually collected *Satılık Arsa / Tarla* listings, 27 features (ad details, Sentinel-2 / DEM / land cover remote
sensing, OpenStreetMap accessibility), and machine-learning models compared with spatial block cross-validation. A Flask + Leaflet
web GIS application lets land buyers, appraisers, municipalities and planners:

- click anywhere (or on a listing) to see the predicted value and the listing details
- **check whether an asking price is fair** (underpriced / fair / overpriced, ±15 %)
- search listings by budget, area and imar durumu, and see the best-value options on the map
- filter and visualise listings and predictions by imar durumu and value class
- run **scenarios**: add a new metro/transit station, park, school or hospital, or change emsal / imar / gabari, and see the value change
- view the **land price index map** (30 m grid) with a legend
- **upload** new listings (labels) and feature data (CSV / GeoJSON, template + validation with clear error messages)
- **retrain** the model with the uploaded data and see the updated maps, price index and accuracy before/after (model version and date)
- **download** the valuation results (CSV, GeoTIFF, GeoJSON)

The backend is **standalone**: the trained model, all feature layers (`data/layers/`) and all processing run on our own server.
No Google Earth Engine / Google Maps / external API is called while the application runs. The OpenStreetMap basemap is optional;
the Sentinel-2 image served by the backend works as an offline basemap.

## Results

| Model (best config) | R² (TL/m²) | R² (log TL/m²) | RMSE (TL/m²) | MAE (TL/m²) |
|---|---|---|---|---|
| **LightGBM** (num_leaves 7, lr 0.02, 800 trees) | **0.386** | **0.708** | **2,887** | **1,155** |
| XGBoost (depth 4, lr 0.03, 600 trees) | 0.340 | 0.704 | 2,993 | 1,176 |
| Random Forest (500 trees, depth 12) | 0.304 | 0.663 | 3,072 | 1,233 |

Spatial block CV: 3 km blocks, `GroupKFold(5)`, 3 hyper-parameter configurations per model (`models/model_comparison.csv`).
Models are fitted on log10(TL/m²); metrics on TL/m² are computed after back-transformation.

- **Spatial autocorrelation:** Global Moran's I = **0.512** (z = 19.6, pseudo-p = 0.001, KNN k = 8) → land prices are strongly clustered;
  LISA: 54 High-High, 60 Low-Low, 12 High-Low, 5 Low-High listings (`docs/figures/lisa_map.png`).
- **SHAP (most important):** parcel area, distance to Karabük centre, imar level, built-up share, distance to Safranbolu centre,
  distances to schools, transit and hospitals (`docs/figures/shap_summary.png`).

| Study area (Sentinel-2, 22 Oct 2026) | Land value map | LISA |
|---|---|---|
| ![](docs/figures/study_area_s2_rgb.png) | ![](docs/figures/value_map.png) | ![](docs/figures/lisa_map.png) |

## Data
- **Listings:** 300 *Satılık Arsa/Tarla* listings in Safranbolu, collected manually from publicly visible listings
  (Sahibinden, Hepsiemlak, Emlakjet and others) between **10 and 17 December 2026**; no seller names or phone numbers were recorded.
  Each parcel centroid was located on TKGM Parsel Sorgu and its area matched to the listing. 299 have coordinates.
  **Privacy:** this repository publishes only the variables the model needs (coordinates, price, m², imar, date, and the derived
  features). İlan numbers and URLs are kept in the private report appendix, not on GitHub; `ilan_no` here is an anonymous id (P001…).
- **Features:** see [`data/data_dictionary.md`](data/data_dictionary.md) for the name, unit, source, date and resolution of every column.

| Group | Features |
|---|---|
| Ad details | imar level, konut flag, ticari flag, log area, emsal, gabari, hisseli tapu |
| Remote sensing | NDVI, NDBI, MNDWI (Sentinel-2 L2A 2026-10-22), elevation, slope (Copernicus DEM 30 m), built-up / tree / cropland share (ESA WorldCover 2021), built-up share 2020 and change 2000–2020 (GHSL) |
| Accessibility (OSM) | distance to Safranbolu centre, Karabük centre, main roads, any road, schools, hospitals, parks, public transport, rivers/lakes; road density |

Google Earth Engine: [`gee/sentinel2_safranbolu.js`](gee/sentinel2_safranbolu.js) visualises the Sentinel-2 RGB image with its date
and computes the same features in GEE. The pipeline reads the same datasets from their open copies
(AWS Earth Search, Copernicus DEM / ESA WorldCover on AWS, JRC GHSL) so that the layers can be stored on the backend.

## Repository structure
```
app/                 Flask application (app.py routes, core.py backend services, templates/, static/)
src/                 pipeline: 01_prepare_listings → 02_osm_layers → 03_feature_layers → 04_regression_dataset → 05_train_models → 06_study_area_map
notebooks/           one notebook per pipeline step
gee/                 Google Earth Engine script
data/processed/      value_points.geojson/.shp/.csv/.gpkg, regression_dataset.csv, predictions, value & index GeoTIFFs
data/layers/         feature layers used by the backend (features.tif, OSM GeoPackages, Sentinel-2 RGB, boundary)
data/data_dictionary.md
models/              best_model.joblib, model_meta.json, model_comparison.csv, SHAP importance, version history
docs/figures/        maps and plots
```

## Run locally
```bash
pip install -r requirements.txt
python app/app.py            # → http://localhost:5000
```
Reproduce the analysis (needs internet for the downloads; listings file in `data/private/`):
```bash
curl -o data/raw/black_sea.osm.pbf https://download.openstreetmap.fr/extracts/europe/turkey/black_sea-latest.osm.pbf
# GHSL 2000 & 2020 tiles R5_C21 → data/raw/ghsl/  (see src/03_feature_layers.py)
cd src && python 01_prepare_listings.py && python 02_osm_layers.py && python 03_feature_layers.py \
       && python 04_regression_dataset.py && python 05_train_models.py && python 06_study_area_map.py
```

## Deployment
- **Render:** New → Blueprint → this repo (`render.yaml`), or Web Service with the start command in `Procfile`.
- **Hugging Face Spaces:** create a Docker Space and push this repo (`Dockerfile`, port 7860).

## Citation
Afana H., Mamou L., Alchihabi A. (2026). *A GIS and ML-Based Land Parcel Valuation System for Decision Support — Safranbolu.*
CME434, Karabük University. Supervisor: Dr. Öğr. Üyesi Sohaib K. M. Abujayyab. Zenodo. https://doi.org/10.5281/zenodo.XXXXXXX

Data © OpenStreetMap contributors (ODbL), Copernicus Sentinel-2 & DEM (ESA), ESA WorldCover (CC BY 4.0), JRC GHSL (CC BY 4.0).
