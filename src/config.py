"""Shared paths and settings for the CME434 Safranbolu land valuation project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"            # raw downloads (not committed, re-created by scripts)
PRIVATE = DATA / "private"    # listing URLs / ilan numbers (NOT published on GitHub)
PROCESSED = DATA / "processed"
LAYERS = DATA / "layers"      # feature layers used by the backend (rasters + vectors)
MODELS = ROOT / "models"
FIGS = ROOT / "docs" / "figures"

for p in (RAW, PRIVATE, PROCESSED, LAYERS, MODELS, FIGS):
    p.mkdir(parents=True, exist_ok=True)

WGS84 = "EPSG:4326"
UTM = "EPSG:32636"            # WGS 84 / UTM zone 36N (metres)
RES = 30                      # grid resolution in metres
BUFFER_M = 1000               # buffer around the district boundary for the grid

PROJECT_TITLE = "A GIS and ML-Based Land Parcel Valuation System for Decision Support"
STUDY_AREA = "Safranbolu (Karabük), Türkiye"
COURSE = "CME434 Geographic Information Systems, Karabük University"
MEMBERS = [
    ("Hala Afana", "2310213511"),
    ("Leyan Mamou", "2110213619"),
    ("Aisha Alchihabi", "2210213595"),
]
SUPERVISOR = "Dr. Öğr. Üyesi Sohaib K. M. Abujayyab"

# Safranbolu city centre (Kent Meydanı / Çarşı) and Karabük city centre (WGS84 lon, lat)
SAFRANBOLU_CENTRE = (32.69296, 41.24567)  # OSM place=town node
KARABUK_CENTRE = (32.62312, 41.19554)     # OSM place=city node
