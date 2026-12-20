"""Clean the manually collected Safranbolu 'Satılık Arsa' listings and save the value_points layer.

Input : data/private/Safranbolu_listings_FINAL.xlsx  (sheet 'Listings'; private, not on GitHub)
Output:
  data/private/value_points_private.csv   full table incl. ilan_no + URL (report appendix only)
  data/processed/value_points.geojson/.shp/.csv   public point layer (no ilan_no / URL)
"""
import re
import numpy as np
import pandas as pd
import geopandas as gpd
from config import PRIVATE, PROCESSED, WGS84, UTM

SRC = PRIVATE / "Safranbolu_listings_FINAL.xlsx"


def imar_class(s: str) -> str:
    s = re.sub(r"\s+", " ", str(s)).strip().replace("İ", "i").lower()
    if "sanayi" in s:
        return "Sanayi"
    if "ticar" in s and "konut" in s:
        return "Konut+Ticari"
    if "ticar" in s:
        return "Ticari"
    if "konut" in s or "villa" in s:
        return "Konut"
    if "imarl" in s:
        return "Imarli_diger"
    if "bağ" in s or "bahçe" in s:
        return "Bag_Bahce"
    if "tarla" in s or "arazi" in s:
        return "Tarla"
    return "Arsa"


# ordinal development level used as a numeric feature (higher = more urban zoning)
IMAR_LEVEL = {"Tarla": 0, "Bag_Bahce": 1, "Arsa": 2, "Imarli_diger": 3, "Konut": 3,
              "Konut+Ticari": 4, "Ticari": 4, "Sanayi": 3}


def tapu_class(s) -> str:
    s = str(s).lower()
    if "hisse" in s:
        return "Hisseli"
    if "müstakil" in s or "kat mülk" in s:
        return "Mustakil"
    if s in ("nan", ""):
        return "Bilinmiyor"
    return "Diger"


def gabari_num(v):
    if pd.isna(v):
        return np.nan
    if str(v).strip().lower() == "serbest":
        return 15.5          # 'free' height: use the highest value seen in the data
    try:
        return float(str(v).replace(",", "."))
    except ValueError:
        return np.nan


def main():
    d = pd.read_excel(SRC, sheet_name="Listings")
    d["imar_raw"] = d["imar_durumu_reported"].astype(str).str.strip()
    d["imar"] = d["imar_raw"].map(imar_class)
    d["imar_level"] = d["imar"].map(IMAR_LEVEL)
    d["tapu"] = d["tapu_durumu"].map(tapu_class)
    d["hisseli"] = (d["tapu"] == "Hisseli").astype(int)
    d["kimden"] = d["kimden"].astype(str).str.strip().str.capitalize().replace({"Nan": "Bilinmiyor"})
    d["gabari_m"] = d["gabari"].map(gabari_num)
    d["emsal"] = pd.to_numeric(d["emsal"], errors="coerce")
    d["unit_tl_m2"] = d["fiyat_tl"] / d["area_m2"]           # target / label
    d["ilan_tarihi"] = pd.to_datetime(d["source_date"]).dt.strftime("%Y-%m-%d")

    n0 = len(d)
    d = d.dropna(subset=["latitude", "longitude"]).copy()
    print(f"listings: {n0}, with coordinates: {len(d)}")
    d = d.reset_index(drop=True)
    d["point_id"] = [f"P{i + 1:03d}" for i in range(len(d))]   # anonymous public id

    gdf = gpd.GeoDataFrame(d, geometry=gpd.points_from_xy(d.longitude, d.latitude), crs=WGS84)
    utm = gdf.to_crs(UTM)
    gdf["x"], gdf["y"] = utm.geometry.x.round(2), utm.geometry.y.round(2)

    private_cols = ["point_id", "ilan_no", "ilan_tarihi", "ilan_url", "source", "mahalle_koy", "ada", "parsel",
                    "imar_raw", "imar", "area_m2", "fiyat_tl", "unit_tl_m2", "emsal", "gabari", "tapu_durumu",
                    "kimden", "latitude", "longitude", "coordinate_source"]
    gdf[private_cols].to_csv(PRIVATE / "value_points_private.csv", index=False)

    public_cols = ["point_id", "ilan_tarihi", "mahalle_koy", "imar", "imar_level", "area_m2", "fiyat_tl",
                   "unit_tl_m2", "emsal", "gabari_m", "tapu", "hisseli", "kimden", "latitude", "longitude", "x", "y"]
    pub = gdf[public_cols + ["geometry"]]
    pub.to_file(PROCESSED / "value_points.geojson", driver="GeoJSON")
    pub.rename(columns={"ilan_tarihi": "ilan_tarih", "imar_level": "imar_lvl", "unit_tl_m2": "unit_tlm2",
                        "mahalle_koy": "mahalle"}).to_file(PROCESSED / "value_points.shp", encoding="utf-8")
    pub.drop(columns="geometry").to_csv(PROCESSED / "value_points.csv", index=False)
    print(pub["imar"].value_counts().to_string())
    print(pub["unit_tl_m2"].describe().round(1).to_string())
    print("dates:", pub.ilan_tarihi.min(), "->", pub.ilan_tarihi.max())


if __name__ == "__main__":
    main()
