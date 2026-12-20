"""Build every raster feature layer on one common 30 m grid (EPSG:32636) covering Safranbolu.

The same layers that the course suggests computing in Google Earth Engine are read here from
the open copies of the same datasets, so the backend can store them and compute features
locally for ANY location (no GEE / Google API calls at run time):

  Sentinel-2 L2A (2026-10-22, tiles 36TVL/36TVM; gaps filled with 2026-10-09)  -> NDVI, NDBI, MNDWI, RGB
      source: Element84 Earth Search STAC (AWS open data copy of Copernicus Sentinel-2 L2A)
  Copernicus GLO-30 DEM                                                         -> elevation, slope
  ESA WorldCover 10 m 2021 v200                                                 -> built-up / tree / cropland share (330 m window)
  GHSL GHS-BUILT-S R2023A 100 m, epochs 2000 and 2020                           -> built-up share 2020, built-up change 2000-2020
  OpenStreetMap (02_osm_layers.py)                                              -> distance layers

Output: data/layers/features.tif (multi-band float32, band descriptions = feature names),
        data/layers/s2_rgb_20261022.tif (8-bit RGB for display), data/layers/grid_mask.tif
"""
import numpy as np
import geopandas as gpd
import rasterio
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.transform import from_origin
from rasterio.warp import reproject
from scipy import ndimage
from pystac_client import Client
import os
from config import LAYERS, RAW, UTM, RES, BUFFER_M, SAFRANBOLU_CENTRE, KARABUK_CENTRE, WGS84

OSM = LAYERS / "osm"
GDAL_ENV = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", AWS_NO_SIGN_REQUEST="YES",
                GDAL_HTTP_MULTIRANGE="YES", GDAL_HTTP_MERGE_CONSECUTIVE_RANGES="YES")
if os.environ.get("CURL_CA_BUNDLE"):
    GDAL_ENV["CURL_CA_BUNDLE"] = GDAL_ENV["GDAL_CURL_CA_BUNDLE"] = os.environ["CURL_CA_BUNDLE"]
S2_PRIMARY = "2026-10-22"
S2_FILL = "2026-10-09"
DEM_URL = ("https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_N41_00_E032_00_DEM/"
           "Copernicus_DSM_COG_10_N41_00_E032_00_DEM.tif")
WC_URL = ("https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/"
          "ESA_WorldCover_10m_2021_v200_N39E030_Map.tif")
GHSL = {y: RAW / "ghsl" / f"GHS_BUILT_S_E{y}_GLOBE_R2023A_54009_100_V1_0_R5_C21.tif" for y in (2000, 2020)}


def make_grid():
    bnd = gpd.read_file(OSM / "boundary.gpkg").to_crs(UTM)
    xmin, ymin, xmax, ymax = bnd.buffer(BUFFER_M).total_bounds
    xmin, ymin = np.floor(xmin / RES) * RES, np.floor(ymin / RES) * RES
    xmax, ymax = np.ceil(xmax / RES) * RES, np.ceil(ymax / RES) * RES
    w, h = int((xmax - xmin) / RES), int((ymax - ymin) / RES)
    transform = from_origin(xmin, ymax, RES, RES)
    mask = rasterize([(g, 1) for g in bnd.geometry], out_shape=(h, w), transform=transform, dtype="uint8")
    return transform, (h, w), mask, bnd


def warp(src_path, transform, shape, resampling=Resampling.bilinear, band=1, src_nodata=None):
    dst = np.full(shape, np.nan, dtype="float32")
    with rasterio.Env(**GDAL_ENV):
        with rasterio.open(src_path) as src:
            reproject(rasterio.band(src, band), dst, src_nodata=src_nodata if src_nodata is not None else src.nodata,
                      dst_transform=transform, dst_crs=UTM, dst_nodata=np.nan, resampling=resampling)
    return dst


def warp_array(arr, src_transform, src_crs, transform, shape, resampling=Resampling.average):
    dst = np.full(shape, np.nan, dtype="float32")
    reproject(arr.astype("float32"), dst, src_transform=src_transform, src_crs=src_crs, src_nodata=np.nan,
              dst_transform=transform, dst_crs=UTM, dst_nodata=np.nan, resampling=resampling)
    return dst


def sentinel2(transform, shape):
    cat = Client.open("https://earth-search.aws.element84.com/v1")
    bands = {"blue": None, "green": None, "red": None, "nir": None, "swir16": None}
    for date in (S2_PRIMARY, S2_FILL):
        items = list(cat.search(collections=["sentinel-2-l2a"], bbox=[32.55, 41.10, 33.02, 41.56],
                                datetime=date).items())
        for it in items:
            print("  S2", it.id, round(it.properties["eo:cloud_cover"], 1))
            scl = warp(it.assets["scl"].href, transform, shape, Resampling.nearest)
            good = np.isin(scl, [4, 5, 6, 7, 11])   # veg, bare, water, unclassified, snow; drops cloud/shadow
            for b in bands:
                arr = warp(it.assets[b].href, transform, shape, Resampling.bilinear)
                arr = np.where(good, arr, np.nan)
                bands[b] = arr if bands[b] is None else np.where(np.isnan(bands[b]), arr, bands[b])
    eps = 1e-6
    b = {k: v.astype("float32") for k, v in bands.items()}
    ndvi = (b["nir"] - b["red"]) / (b["nir"] + b["red"] + eps)
    ndbi = (b["swir16"] - b["nir"]) / (b["swir16"] + b["nir"] + eps)
    mndwi = (b["green"] - b["swir16"]) / (b["green"] + b["swir16"] + eps)
    rgb = np.stack([b["red"], b["green"], b["blue"]])
    return ndvi, ndbi, mndwi, rgb


def dem_layers(transform, shape):
    elev = warp(DEM_URL, transform, shape, Resampling.bilinear)
    gy, gx = np.gradient(np.nan_to_num(elev, nan=np.nanmean(elev)), RES)
    slope = np.degrees(np.arctan(np.hypot(gx, gy))).astype("float32")
    return elev, slope


def worldcover_shares(transform, shape, bnd):
    """fraction of 10 m WorldCover pixels per class inside a 330 m moving window"""
    from rasterio.windows import from_bounds
    lon0, lat0, lon1, lat1 = bnd.to_crs(WGS84).buffer(0.03).total_bounds
    with rasterio.Env(**GDAL_ENV):
        with rasterio.open(WC_URL) as src:
            win = from_bounds(lon0, lat0, lon1, lat1, src.transform)
            wc = src.read(1, window=win)
            wt = src.window_transform(win)
            crs = src.crs
    out = {}
    for name, code in (("built", 50), ("tree", 10), ("crop", 40)):
        frac30 = warp_array((wc == code).astype("float32"), wt, crs, transform, shape, Resampling.average)
        out[name] = ndimage.uniform_filter(np.nan_to_num(frac30), size=11).astype("float32")
    return out


def ghsl(transform, shape):
    res = {}
    for y, p in GHSL.items():
        a = warp(p, transform, shape, Resampling.bilinear)          # m2 built per 100 m cell
        res[y] = np.clip(a / 10000.0, 0, 1)                         # -> built share 0..1
    return res[2020], res[2020] - res[2000]


def distance_to(gdf, transform, shape):
    if len(gdf) == 0:
        return np.full(shape, 50000, "float32")
    g = gdf.to_crs(UTM).geometry
    src = rasterize([(geom, 1) for geom in g], out_shape=shape, transform=transform, dtype="uint8",
                    all_touched=True)
    return (ndimage.distance_transform_edt(src == 0) * RES).astype("float32")


def point_distance(lonlat, transform, shape):
    p = gpd.GeoSeries(gpd.points_from_xy([lonlat[0]], [lonlat[1]]), crs=WGS84).to_crs(UTM).iloc[0]
    h, w = shape
    xs = transform.c + (np.arange(w) + 0.5) * RES
    ys = transform.f - (np.arange(h) + 0.5) * RES
    X, Y = np.meshgrid(xs, ys)
    return np.hypot(X - p.x, Y - p.y).astype("float32")


def main():
    transform, shape, mask, bnd = make_grid()
    print("grid", shape, "cells in district:", int(mask.sum()))
    layers = {}

    print("Sentinel-2 ...")
    ndvi, ndbi, mndwi, rgb = sentinel2(transform, shape)
    layers.update(ndvi=ndvi, ndbi=ndbi, mndwi=mndwi)
    # 8-bit true-colour image for display (2-98 % stretch)
    lo, hi = np.nanpercentile(rgb, 2), np.nanpercentile(rgb, 98)
    rgb8 = np.nan_to_num(np.clip((rgb - lo) / (hi - lo) * 255, 0, 255)).astype("uint8")
    with rasterio.open(LAYERS / "s2_rgb_20261022.tif", "w", driver="GTiff", height=shape[0], width=shape[1],
                       count=3, dtype="uint8", crs=UTM, transform=transform, compress="deflate") as dst:
        dst.write(rgb8)

    print("DEM ...")
    layers["elevation"], layers["slope"] = dem_layers(transform, shape)
    print("WorldCover ...")
    wc = worldcover_shares(transform, shape, bnd)
    layers.update(built_share_wc=wc["built"], tree_share=wc["tree"], crop_share=wc["crop"])
    print("GHSL ...")
    layers["built_share_ghsl"], layers["built_change"] = ghsl(transform, shape)

    print("OSM distances ...")
    roads = gpd.read_file(LAYERS / "osm" / "roads.gpkg")
    layers["dist_main_road"] = distance_to(roads[roads["main"] == 1], transform, shape)
    layers["dist_any_road"] = distance_to(roads[~roads.highway.isin(["track", "service"])], transform, shape)
    for k in ("schools", "hospitals", "parks", "transit", "water"):
        layers[f"dist_{k}"] = distance_to(gpd.read_file(LAYERS / "osm" / f"{k}.gpkg"), transform, shape)
    layers["dist_centre"] = point_distance(SAFRANBOLU_CENTRE, transform, shape)
    layers["dist_karabuk"] = point_distance(KARABUK_CENTRE, transform, shape)
    # road density (km of road per km2 within ~1 km) as an extra accessibility indicator
    rmask = rasterize([(g, 1) for g in roads.to_crs(UTM).geometry], out_shape=shape, transform=transform,
                      dtype="uint8", all_touched=True).astype("float32")
    layers["road_density"] = (ndimage.uniform_filter(rmask, size=33) * RES / 1000 * (1000 / RES)).astype("float32")

    names = list(layers)
    with rasterio.open(LAYERS / "features.tif", "w", driver="GTiff", height=shape[0], width=shape[1],
                       count=len(names), dtype="float32", crs=UTM, transform=transform, compress="deflate",
                       predictor=3, tiled=True, nodata=np.nan) as dst:
        for i, n in enumerate(names, 1):
            dst.write(layers[n].astype("float32"), i)
            dst.set_band_description(i, n)
    with rasterio.open(LAYERS / "grid_mask.tif", "w", driver="GTiff", height=shape[0], width=shape[1], count=1,
                       dtype="uint8", crs=UTM, transform=transform, compress="deflate") as dst:
        dst.write(mask, 1)
    bnd.to_crs(WGS84).to_file(LAYERS / "boundary.geojson", driver="GeoJSON")
    for n in names:
        v = layers[n][mask == 1]
        print(f"  {n:18s} min {np.nanmin(v):10.3f} mean {np.nanmean(v):10.3f} max {np.nanmax(v):10.3f} nan {np.isnan(v).mean():.3f}")


if __name__ == "__main__":
    main()
