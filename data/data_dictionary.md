# Data dictionary — `regression_dataset.csv` / `value_points.gpkg`

Study area: Safranbolu district (Karabük), OSM boundary `admin_level=6`. Grid: EPSG:32636 (WGS 84 / UTM 36N), 30 m.
One row = one land listing (parcel). 299 rows (300 collected, 1 without TKGM geometry removed).

## Identifiers, location and label

| Column | Unit | Source / description |
|---|---|---|
| `ilan_no` | – | **Anonymous public id** (P001…P299). The real İlan No and URL are kept only in the private report appendix (`data/private/value_points_private.csv`, not on GitHub) |
| `latitude`, `longitude` | decimal degrees, WGS84 | Parcel centroid read from TKGM Parsel Sorgu (parselsorgu.tkgm.gov.tr), checked 16–17 Dec 2026 |
| `x`, `y` | m, EPSG:32636 | Projected centroid |
| `unit_tl_m2` | TL/m² | **Label (target)** = `fiyat_tl / area_m2` |
| `fiyat_tl` | TL | Asking price in the listing |
| `area_m2` | m² | Parcel area in the listing (matched to the TKGM parcel area) |
| `imar` | class | İmar durumu from the listing, harmonised to: Tarla, Bag_Bahce, Arsa, Imarli_diger, Konut, Konut+Ticari, Ticari, Sanayi |
| `ilan_tarihi` | date | Date shown on the listing (or last update). Listings were collected 10–17 Dec 2026 |
| `mahalle_koy` | – | Mahalle / köy of the parcel |

## Ad-detail features (from the listing)

| Feature | Unit | Description |
|---|---|---|
| `imar_level` | ordinal 0–4 | 0 Tarla, 1 Bağ/Bahçe, 2 Arsa (unspecified), 3 İmarlı konut / other imar / sanayi, 4 ticari or konut+ticari |
| `is_konut` | 0/1 | Residential zoning (Konut, Konut+Ticari, İmarlı unspecified) |
| `is_ticari` | 0/1 | Commercial / industrial zoning |
| `log_area` | log10(m²) | Parcel area |
| `emsal_f` | ratio | Emsal (KAKS); 0 when not given (given for 25 listings) |
| `gabari_f` | m | Gabari (max height); "Serbest" coded 15.5 m; 0 when not given (given for 18 listings) |
| `hisseli` | 0/1 | Shared title (hisseli tapu) |

## Remote-sensing features (value at the listing's 30 m cell; same datasets as in GEE)

| Feature | Unit | Source | Date | Native resolution |
|---|---|---|---|---|
| `ndvi` | index | Sentinel-2 L2A (B8, B4), tiles 36TVL/36TVM/36TWL/36TWM; cloud/shadow masked with SCL; gaps filled from 2026-10-09 | 2026-10-22 | 10 m |
| `ndbi` | index | Sentinel-2 L2A (B11, B8) | 2026-10-22 | 20 m |
| `mndwi` | index | Sentinel-2 L2A (B3, B11) | 2026-10-22 | 20 m |
| `elevation` | m | Copernicus GLO-30 DEM | 2011–2015 (release 2021) | 30 m |
| `slope` | degrees | Derived from the DEM | – | 30 m |
| `built_share_wc` | fraction | ESA WorldCover v200, class 50 (built-up), mean in a 330 m window | 2021 | 10 m |
| `tree_share` | fraction | ESA WorldCover v200, class 10 (tree cover), 330 m window | 2021 | 10 m |
| `crop_share` | fraction | ESA WorldCover v200, class 40 (cropland), 330 m window | 2021 | 10 m |
| `built_share_ghsl` | fraction | GHSL GHS-BUILT-S R2023A (built surface / cell area) | 2020 | 100 m |
| `built_change` | fraction | GHSL GHS-BUILT-S 2020 minus 2000 | 2000–2020 | 100 m |

## GIS / accessibility features (OpenStreetMap extract of 20 Dec 2026, Black Sea region, openstreetmap.fr)

| Feature | Unit | Description |
|---|---|---|
| `dist_centre` | m | Euclidean distance to Safranbolu centre (OSM `place=town` node) |
| `dist_karabuk` | m | Distance to Karabük city centre (OSM `place=city` node) — the main employment centre next to the district |
| `dist_main_road` | m | Distance to motorway/trunk/primary/secondary roads |
| `dist_any_road` | m | Distance to any public road (excluding tracks/service) |
| `dist_schools` | m | Distance to school/kindergarten/college/university |
| `dist_hospitals` | m | Distance to hospital/clinic/doctors |
| `dist_parks` | m | Distance to park/garden/playground/recreation ground |
| `dist_transit` | m | Distance to bus stops/stations, railway stations and rail lines |
| `dist_water` | m | Distance to river/stream/canal or lake/reservoir shore (coast does not apply: Safranbolu is inland) |
| `road_density` | km/km² | Road length per km² in a ~1 km window |

Distances are computed on the 30 m grid with a Euclidean distance transform (`src/03_feature_layers.py`).

VIIRS night lights, suggested in the brief, were not used: the annual VIIRS composites require an Earth Observation Group / NASA login,
which the standalone backend cannot depend on. GHSL built-up share and its 2000–2020 change cover the same "urban intensity" signal.

## Output layers

| File | Description |
|---|---|
| `data/layers/features.tif` | 20-band float32 GeoTIFF with all raster features (band names = feature names) |
| `data/layers/s2_rgb_20261022.tif` | Sentinel-2 true-colour image, 22 Oct 2026 |
| `data/layers/osm/*.gpkg` | OSM vector layers (boundary, roads, schools, hospitals, parks, transit, water, places) |
| `data/processed/predicted_value_30m.tif` | Predicted TL/m² for the reference parcel (1000 m² arsa, müstakil, emsal 0) |
| `data/processed/price_index_30m.tif` | Price index (study-area median = 100) |
| `data/processed/listing_predictions.csv` | Listings with predicted value, ask/predicted ratio, value class |
| `data/processed/lisa_clusters.geojson` | LISA cluster of each listing |
