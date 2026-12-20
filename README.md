# A GIS and ML-Based Land Parcel Valuation System for Decision Support
### Study area: Safranbolu (Karabük), Türkiye

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25461184.svg)](https://doi.org/10.5281/zenodo.25461184)

**Live Web Application:** https://gis-project-jzjfw3yrdcxwvchnayf9d9.streamlit.app  
**Course:** CME434 Geographic Information Systems, Karabük University  
**Supervisor: Dr. Öğr. Üyesi Sohaib K. M. Abujayyab**

| Group member | Student number |
|---|---|
| Hala Afana | 2310213511 |
| Leyan Mamou | 2110213619 |
| Aisha Alchihabi | 2210213595 |

> Results are guidance only and are not an official appraisal by a licensed valuation expert.

| Folder | Contents |
|---|---|
| `data/processed/` | value_points (GeoJSON, SHP, CSV, GPKG), regression_dataset.csv, LISA clusters, predicted value & price index GeoTIFFs (30 m) |
| `data/layers/` | feature layers: features.tif, Sentinel-2 RGB 2026-10-22, OSM vectors, boundary |
| `data/data_dictionary.md` | name, unit, source, date and resolution of every column |
| `src/` | pipeline 01 → 06 (listings, OSM, raster features, dataset + Moran's I/LISA, models + SHAP + value map, study-area map) |
| `notebooks/` | one notebook per step |
| `gee/` | Google Earth Engine script (Sentinel-2 RGB with date + features) |
| `models/` | best model (LightGBM), RF / XGBoost / LightGBM comparison, SHAP importance |
| `docs/figures/` | study area, LISA map, SHAP, CV scatter, value map |

Key results: Moran's I = 0.512 (p = 0.001); best model LightGBM, spatial block CV R² = 0.708 (log), R² = 0.386, RMSE = 2,887 TL/m².
