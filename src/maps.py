"""Render backend rasters to PNG overlays for Leaflet (reprojected to Web Mercator)."""
import json
import numpy as np
import rasterio
from rasterio.warp import calculate_default_transform, reproject, Resampling, transform_bounds
from PIL import Image
import matplotlib
matplotlib.use("Agg")
from matplotlib import cm
from matplotlib.colors import LogNorm, BoundaryNorm, ListedColormap

INDEX_BINS = [0, 50, 75, 90, 110, 150, 200, 400, 1e9]
INDEX_COLORS = ["#2b83ba", "#80bfab", "#c7e8ad", "#ffffbf", "#fdc980", "#f07c4a", "#d7191c", "#7a0177"]
INDEX_LABELS = ["< 50", "50–75", "75–90", "90–110", "110–150", "150–200", "200–400", "> 400"]


def to_mercator(arr, transform, crs, resampling=Resampling.nearest):
    """Warp a (bands,h,w) or (h,w) array to EPSG:3857; return array and lat/lon bounds."""
    a = arr if arr.ndim == 3 else arr[None]
    h, w = a.shape[1:]
    left, top = transform.c, transform.f
    right, bottom = left + transform.a * w, top + transform.e * h
    dt, dw, dh = calculate_default_transform(crs, "EPSG:3857", w, h, left, bottom, right, top)
    out = np.full((a.shape[0], dh, dw), np.nan, dtype="float32")
    for i in range(a.shape[0]):
        reproject(a[i].astype("float32"), out[i], src_transform=transform, src_crs=crs, src_nodata=np.nan,
                  dst_transform=dt, dst_crs="EPSG:3857", dst_nodata=np.nan, resampling=resampling)
    l, b, r, t = dt.c, dt.f + dt.e * dh, dt.c + dt.a * dw, dt.f
    w4326 = transform_bounds("EPSG:3857", "EPSG:4326", l, b, r, t)
    bounds = [[w4326[1], w4326[0]], [w4326[3], w4326[2]]]
    return (out if arr.ndim == 3 else out[0]), bounds


def save_png(rgba, path):
    Image.fromarray(rgba).save(path)


def value_png(pred, transform, crs, path, vmin=None, vmax=None, cmap="magma_r"):
    m, bounds = to_mercator(pred, transform, crs)
    vmin = vmin or float(np.nanpercentile(pred, 1))
    vmax = vmax or float(np.nanpercentile(pred, 99.5))
    norm = LogNorm(vmin=vmin, vmax=vmax)
    rgba = (matplotlib.colormaps[cmap](norm(np.clip(np.nan_to_num(m, nan=vmin), vmin, vmax))) * 255).astype("uint8")
    rgba[..., 3] = np.where(np.isnan(m), 0, 210)
    save_png(rgba, path)
    return {"bounds": bounds, "vmin": vmin, "vmax": vmax}


def index_png(idx, transform, crs, path):
    m, bounds = to_mercator(idx, transform, crs)
    cmap = ListedColormap(INDEX_COLORS)
    norm = BoundaryNorm(INDEX_BINS, cmap.N)
    rgba = (cmap(norm(np.nan_to_num(m, nan=100))) * 255).astype("uint8")
    rgba[..., 3] = np.where(np.isnan(m), 0, 200)
    save_png(rgba, path)
    return {"bounds": bounds, "bins": INDEX_BINS[:-1], "colors": INDEX_COLORS, "labels": INDEX_LABELS}


def delta_png(delta_pct, transform, crs, path, lim=20):
    m, bounds = to_mercator(delta_pct, transform, crs)
    norm = matplotlib.colors.TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim)
    rgba = (matplotlib.colormaps["RdBu_r"](norm(np.clip(np.nan_to_num(m), -lim, lim))) * 255).astype("uint8")
    rgba[..., 3] = np.where(np.isnan(m) | (np.abs(m) < 0.25), 0, 210)
    save_png(rgba, path)
    return {"bounds": bounds, "lim": lim}


def rgb_png(tif, path):
    with rasterio.open(tif) as src:
        a = src.read().astype("float32")
        a[:, (a.sum(0) == 0)] = np.nan
        m, bounds = to_mercator(a, src.transform, src.crs)
    rgba = np.zeros(m.shape[1:] + (4,), dtype="uint8")
    rgba[..., :3] = np.nan_to_num(m).transpose(1, 2, 0).astype("uint8")
    rgba[..., 3] = np.where(np.isnan(m[0]), 0, 255)
    save_png(rgba, path)
    return {"bounds": bounds}
